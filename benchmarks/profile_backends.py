#!/usr/bin/env python3
"""Time every backend on the same workload, optionally against an older revision.

    python benchmarks/profile_backends.py
    python benchmarks/profile_backends.py --baseline 3.0.0
    python benchmarks/profile_backends.py --baseline 3.0.0 --sizes 512 --solver NLSE

With ``--baseline`` the same workload runs against the working tree and
against a git worktree of that revision, both in subprocesses, alternating a
round at a time and swapping which side goes first. Measuring one side through
and then the other put the machine's drift entirely on one side: with identical
code on both sides that reported cells up to 1.19x slower, reproducibly. The
table reports, per cell, how much that cell moved between rounds of the same
code, and calls nothing a regression unless it moved by more than that.

An installed NLSE is imported before either tree, and the run then refuses to
compare: use an environment without the package ("The native library" in
``docs/contributing.md``), with ``NLSE_NATIVE_LIB_DIR`` on the working tree's
built library.

Steps are fixed rather than derived from the physics: the default step has
changed since 3.0.0, and a run that takes a different number of steps measures
a different amount of work. What is compared is the cost of one step.
"""

import argparse
import contextlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from functools import partial
from inspect import signature
from pathlib import Path
from unittest import mock

import numpy as np

# Held fixed so a cell is the same work at both revisions.
WAIST = 2.23e-3
POWER = 1.05  # W
N2 = -1.6e-9  # m^2/W
ISAT = 1e5  # W/m^2
DELTA_Z = 1e-4
# Largest grid that takes DELTA_Z unchanged at this window. The split-step
# limit is 6.19e-5 m at 1024² and the RK4 bound 4.35e-5 m at 2048² (the
# solver's own warnings), and both fall as 1/N². Past it the step shrinks
# alike, so a cell times the steps it asked for, on every revision.
STABLE_N = 512
# Per-step cost is the slope between two step counts, so everything that
# happens once per run -- FFT planning, propagator build, host-to-device
# transfers -- cancels instead of being divided by the step count. Timing a
# single run and dividing measured mostly setup on the fast backends.
STEPS_LOW = 20
STEPS_HIGH = 220
REPEATS = 5
# Repeats and rounds when comparing two revisions. Measuring one side fully
# and then the other put every bit of drift between them onto one side: with
# *identical code* on both sides this reported 3 of 6 cells more than 10%
# slower, up to 1.19x, and reproduced the direction on a second run. So the
# sides alternate instead, one round each, and swap which goes first every
# round. Both also run as subprocesses now -- measuring the working tree in
# this process and the baseline in a child compared two different process
# states as much as two revisions. REPEATS_PER_ROUND x ROUNDS is kept near
# REPEATS so the total measurement is about what it was; the extra cost is
# warmup, paid once per round per side rather than once per side.
REPEATS_PER_ROUND = 2
ROUNDS = 3

# Smallest relative slowdown (unitless) flagged as slower; chosen here, no source.
SLOWER_FLOOR = 0.10
# Relative scatter between rounds (unitless) above which the floor hides changes.
HIGH_SCATTER = 0.20
MS_PER_S = 1e3  # milliseconds per second

DEFAULT_SIZES = (128, 256, 512)
DEFAULT_METHODS = ("split_step", "RK4")


def refuse_callback(plan, symbol: str) -> bool:
    """Stand in for ``_CuFFTPlan._callback_plan``: no plan takes a callback.

    Args:
        plan (_CuFFTPlan): The plan asking.
        symbol (str): The callback it asks for.

    Returns:
        bool: False: the plan runs without the callback.
    """
    return False


def callbacks(enabled: bool) -> contextlib.AbstractContextManager:
    """Return a context in which new CUPY plans take their store callbacks, or not.

    Args:
        enabled (bool): Whether a plan built inside may fold steps into its transforms.

    Returns:
        contextlib.AbstractContextManager:
            Nothing to undo when ``enabled``; otherwise the patch of
            ``_CuFFTPlan._callback_plan`` that declines every callback.
    """
    if enabled:
        return contextlib.nullcontext()
    # Imported here: it needs CuPy, and the tests import this file without.
    from NLSE.backends.cupy_backend import _CuFFTPlan

    return mock.patch.object(_CuFFTPlan, "_callback_plan", refuse_callback)


def load_package(root: str | None):
    """Import NLSE, from ``root`` if given, and say where it came from.

    Args:
        root (str or None):
            Directory containing the ``NLSE`` package. None uses the default
            import path.

    Returns:
        module: The imported NLSE package.
    """
    if root is not None:
        sys.path.insert(0, root)
    import NLSE

    where = Path(NLSE.__file__).resolve().parent
    if root is not None and Path(root).resolve() not in where.parents:
        raise SystemExit(
            f"asked for the package in {root} but imported {where}. "
            f"Refusing to report a comparison against the wrong tree."
        )
    return NLSE


def build(nlse_module, solver_name, backend, n, alpha=0.0):
    """Return a solver of the requested kind on the requested backend.

    ``alpha`` is 0 by default because a lossless run is the case every
    revision has in common. Above 0 it selects the solved real-space step,
    which is the only way to ask this tool what that step costs.
    """
    cls = getattr(nlse_module, solver_name)
    kwargs = {
        "alpha": alpha,
        "power": POWER,
        "window": 4 * WAIST,
        "n2": N2,
        "V": None,
        "L": 1e-2,
        "NX": n,
        "Isat": ISAT,
        "backend": backend,
    }
    if not solver_name.endswith("_1d"):
        kwargs["NY"] = n
    if solver_name.startswith("CNLSE"):
        kwargs["n12"] = -1e-10
    return cls(**kwargs)


def input_field(simu, solver_name):
    """Return a Gaussian of the shape this solver expects."""
    if solver_name.endswith("_1d"):
        profile = np.exp(-(simu.X**2) / WAIST**2)
    else:
        profile = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    field = profile.astype(np.complex64)
    if solver_name.startswith("CNLSE"):
        field = np.array([field, 0.5 * field])
    return field


def step_for(simu):
    """Return a step every revision takes unchanged on this solver's grid.

    The solver lowers a step past its limits, and a cell would then time more
    steps than it asked for: 1.79 times as many for split-step at 1024². A
    revision that bounds RK4 where another does not makes the two sides
    differ as well: 4.1.0 returned NaN at 2048² where its successor took 2.56
    times the steps.
    """
    return DELTA_Z * min(1.0, (STABLE_N / simu.NX) ** 2)


def check_step_kept(simu, delta_z):
    """Raise if the solver lowered the step a run asked for.

    The run then took more steps than were asked, and every per-step figure
    from it would be too high by that ratio.
    """
    if simu._current_delta_z != delta_z:
        raise RuntimeError(
            f"the solver lowered the step from {delta_z:.3e} m to "
            f"{simu._current_delta_z:.3e} m, so the run took more steps than asked"
        )


def step_slope(
    time_run: Callable[[int], float], steps_low: int, steps_high: int, *, warm_up: bool
) -> float:
    """Return what one step costs, as the slope between two run lengths.

    Whatever a run pays once -- planning, the propagator, transfers -- is in
    both runs and cancels, rather than being divided by the step count.

    Args:
        time_run (callable):
            Takes a number of steps, runs that many and returns the seconds taken.
        steps_low (int): The two run lengths, ``steps_low < steps_high``.
        steps_high (int): The two run lengths, ``steps_low < steps_high``.
        warm_up (bool):
            Run ``steps_low`` steps once first, untimed, so that what the first
            run of a size compiles or plans falls on neither point of the line.

    Returns:
        float: Seconds per step.
    """
    if warm_up:
        time_run(steps_low)
    low = time_run(steps_low)
    high = time_run(steps_high)
    return (high - low) / (steps_high - steps_low)


def add_worktree(repo, path, commit):
    """Check ``commit`` out at ``path`` as a detached worktree of ``repo``.

    Raises:
        subprocess.CalledProcessError: git failed; its message is in ``stderr``.
    """
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(path), commit],
        check=True,
        capture_output=True,
        text=True,
    )


def remove_worktree(repo, path):
    """Remove the worktree at ``path`` of ``repo``, pruning a half-made one."""
    done = subprocess.run(
        ["git", "-C", str(repo), "worktree", "remove", "--force", str(path)],
        capture_output=True,
        text=True,
    )
    if done.returncode == 0:
        return
    subprocess.run(["git", "-C", str(repo), "worktree", "prune"], check=False)
    print(f"removed no worktree at {path}: {done.stderr.strip()}", file=sys.stderr)


def interleave(
    measure_side: Mapping[str, Callable[[], object]], rounds: int
) -> dict[str, list]:
    """Measure every side once a round, swapping which goes first each round.

    The machine drifts by more than the effects these scripts look for, and
    a side measured in one block would take all of the drift.

    Args:
        measure_side (mapping of str to callable):
            Per side, what takes one measurement of it.
        rounds (int): Measurements of each side.

    Returns:
        dict of str to list: Per side, its measurements in the order taken.
    """
    names = list(measure_side)
    taken: dict[str, list] = {name: [] for name in names}
    for round_index in range(rounds):
        order = names if round_index % 2 == 0 else names[::-1]
        for name in order:
            taken[name].append(measure_side[name]())
    return taken


def method_for(nlse_module, method):
    """Return ``method`` as this revision takes it: a member where it has Method."""
    enum = getattr(nlse_module, "Method", None)
    return method if enum is None else enum(method)


def propagate(nlse_module, simu, field, method, steps):
    """Run ``steps`` steps, however this revision wants the step given."""
    kwargs = {
        "verbose": False,
        "plot": False,
        "method": method_for(nlse_module, method),
    }
    delta_z = step_for(simu)
    if hasattr(nlse_module, "Splitting"):  # older revisions step Lie by default
        kwargs["splitting"] = nlse_module.Splitting.LIE
    if "delta_z" in signature(simu.out_field).parameters:
        kwargs["delta_z"] = delta_z
    else:  # 3.0.0 and earlier carried the step on the solver
        simu.delta_z = delta_z
    return simu.out_field(field.copy(), steps * delta_z, **kwargs)


def time_run(nlse_module, solver_name, backend, n, method, steps, field, alpha=0.0):
    """Return seconds for one whole run of ``steps`` steps."""
    simu = build(nlse_module, solver_name, backend, n, alpha)
    sync = getattr(simu._backend, "synchronize", None)
    start = time.perf_counter()
    out = propagate(nlse_module, simu, field, method, steps)
    if sync is not None:
        sync(out)
    elif simu._backend.is_device_backend and not isinstance(out, np.ndarray):
        # Older revisions have no synchronize. Pulling the result forces the
        # work; a result already on the host means it is done.
        simu._backend.to_numpy(out)
    return time.perf_counter() - start


def time_cell(nlse_module, solver_name, backend, n, method, repeats=REPEATS, alpha=0.0):
    """Return milliseconds per step, from the slope between two step counts.

    The two runs differ only in how many steps they take, so subtracting them
    removes the once-per-run cost entirely. Repeats alternate between the two
    lengths so that any drift over the measurement lands on both.
    """
    simu = build(nlse_module, solver_name, backend, n, alpha)
    field = input_field(simu, solver_name)
    for steps in (STEPS_LOW, STEPS_HIGH):  # warm plans, JIT, autotuning
        time_run(nlse_module, solver_name, backend, n, method, steps, field, alpha)

    lows, highs = [], []
    for _ in range(repeats):
        lows.append(
            time_run(
                nlse_module,
                solver_name,
                backend,
                n,
                method,
                STEPS_LOW,
                field,
                alpha,
            )
        )
        highs.append(
            time_run(
                nlse_module,
                solver_name,
                backend,
                n,
                method,
                STEPS_HIGH,
                field,
                alpha,
            )
        )

    per_step = (min(highs) - min(lows)) / (STEPS_HIGH - STEPS_LOW) * MS_PER_S
    spread = (
        (statistics.median(highs) - statistics.median(lows))
        / (STEPS_HIGH - STEPS_LOW)
        * MS_PER_S
    )
    return per_step, spread


def run(args):
    """Measure every requested cell and return the results as a dict."""
    nlse_module = load_package(args.package_root)
    from NLSE.backends import list_available_backends

    backends = args.backends or list_available_backends()
    results = {}
    for backend in backends:
        for n in args.sizes:
            for method in args.methods:
                key = f"{args.solver}/{backend}/{n}/{method}"
                try:
                    best, median = time_cell(
                        nlse_module,
                        args.solver,
                        backend,
                        n,
                        method,
                        args.repeats,
                        args.alpha,
                    )
                    results[key] = {"best": best, "median": median}
                except Exception as exc:  # a backend may not support a case
                    results[key] = {"error": f"{type(exc).__name__}: {exc}"}
                if not args.json:
                    cell = results[key]
                    shown = (
                        f"{cell['best']:8.3f} ms/step"
                        if "best" in cell
                        else cell["error"]
                    )
                    print(f"  {key:44s} {shown}", flush=True)
    return results


def measure_tree(root, args):
    """Measure every cell once against the package at ``root``, in a subprocess.

    Args:
        root (str): Directory containing the ``NLSE`` package to import.
        args (argparse.Namespace): The parsed command line, for the workload to measure.

    Returns:
        dict: The same mapping ``run`` returns.
    """
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--package-root",
        root,
        "--solver",
        args.solver,
        "--sizes",
        *[str(s) for s in args.sizes],
        "--methods",
        *args.methods,
        "--repeats",
        str(REPEATS_PER_ROUND),
        "--alpha",
        str(args.alpha),
        "--json",
        "-",
    ]
    if args.backends:
        cmd += ["--backends", *args.backends]
    env = dict(os.environ, NLSE_QUIET="1")
    # stderr passes through: it says why a side failed (the wrong tree imported)
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, env=env)
    return json.loads(out.stdout)


def announced_measure(side, root, args):
    """Print which side is measured, then measure it with measure_tree."""
    print(f"  measuring {side} ...", flush=True)
    return measure_tree(root, args)


def against_baseline(revision, args):
    """Measure the working tree and ``revision`` in alternating rounds.

    Returns:
        tuple of dict:
            Per-cell best for the working tree, the same for ``revision``, and the
            round-to-round spread of each cell, which is what says whether a
            difference means anything.
    """
    tmp = Path(tempfile.mkdtemp(prefix="nlse-baseline-"))
    worktree = tmp / "tree"
    here = str(Path(__file__).resolve().parent.parent)
    add_worktree(here, worktree, revision)
    try:
        samples = interleave(
            {
                "now": partial(announced_measure, "now", here, args),
                "old": partial(announced_measure, "old", str(worktree), args),
            },
            args.rounds,
        )
    finally:
        remove_worktree(here, worktree)
        shutil.rmtree(tmp, ignore_errors=True)

    best, noise = {}, {}
    for side in ("now", "old"):
        best[side] = {}
        for key in samples[side][0]:
            got = [r[key]["best"] for r in samples[side] if "best" in r.get(key, {})]
            if got:
                best[side][key] = min(got)
                # How much this cell moved between rounds of the *same* code.
                noise[key] = max(noise.get(key, 0.0), (max(got) - min(got)) / min(got))
    return best["now"], best["old"], noise


def compare(now, before, noise, revision):
    """Print a per-cell comparison, slowest regression first.

    A cell is only called slower or faster when it moved by more than this
    machine moved the same code between rounds. Without that the table
    reports the noise as a result.
    """
    rows = []
    for key, new in now.items():
        old = before.get(key)
        if old is None:
            continue
        rows.append((new / old, key, old, new, noise.get(key, 0.0)))
    rows.sort(reverse=True)

    print(f"\n{'cell':<40} {revision:>10} {'now':>10} {'ratio':>7} {'noise':>7}")
    print("-" * 78)
    for ratio, key, old, new, cell_noise in rows:
        floor = max(SLOWER_FLOOR, cell_noise)
        flag = ""
        if ratio > 1 + floor:
            flag = "  <-- slower"
        elif ratio < 1 - floor:
            flag = "  faster"
        print(
            f"{key:<40} {old:7.3f}ms {new:7.3f}ms "
            f"{ratio:6.2f}x {cell_noise * 100:5.1f}% {flag}"
        )

    if not rows:
        print("\nNothing comparable.")
        return
    slower = [r for r in rows if r[0] > 1 + max(SLOWER_FLOOR, r[4])]
    worst = max(r[4] for r in rows)
    print(
        f"\n{len(slower)} of {len(rows)} cells slower than {revision} by more than "
        f"this machine's own scatter."
    )
    print(
        f"Worst cell moved {worst * 100:.0f}% between rounds of identical code; "
        f"anything under that is not a result."
    )
    if worst > HIGH_SCATTER:
        print(
            "That floor is high enough to hide most changes. --rounds takes "
            "each side's best over more rounds; a quieter machine or fewer "
            "cells at once helps more."
        )


def main(argv=None):
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="git revision to compare against")
    parser.add_argument("--package-root", help="import NLSE from here (internal)")
    parser.add_argument("--solver", default="NLSE")
    parser.add_argument("--backends", nargs="*")
    parser.add_argument("--sizes", nargs="*", type=int, default=list(DEFAULT_SIZES))
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument(
        "--repeats", type=int, default=REPEATS, help="timed repeats per cell (internal)"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=ROUNDS,
        help="alternating rounds per side; raise it on a noisy machine",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="loss coefficient; above 0 measures the solved real-space step",
    )
    parser.add_argument("--json", help="write results as JSON ('-' for stdout)")
    args = parser.parse_args(argv)

    if args.baseline:
        # This process measures nothing itself: both sides go through the same
        # kind of subprocess, alternating, so that neither the process a run
        # happens in nor the order it happens in can be read as a difference
        # between the revisions.
        print(
            f"{args.solver}: slope of {STEPS_LOW} vs {STEPS_HIGH} steps, "
            f"best of {REPEATS_PER_ROUND} x {args.rounds} alternating rounds\n"
        )
        now, before, noise = against_baseline(args.baseline, args)
        if args.json and args.json != "-":
            Path(args.json).write_text(json.dumps(now, indent=2))
        compare(now, before, noise, args.baseline)
        return 0

    if not args.json:
        print(
            f"{args.solver}: slope of {STEPS_LOW} vs {STEPS_HIGH} steps, "
            f"best of {args.repeats}\n"
        )
    results = run(args)

    if args.json == "-":
        json.dump(results, sys.stdout)
        return 0
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
