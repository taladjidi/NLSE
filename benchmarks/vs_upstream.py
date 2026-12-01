#!/usr/bin/env python3
"""Time this package against the published one, Quantum-Optics-LKB/NLSE.

    uv run python benchmarks/vs_upstream.py --upstream-python PY --backend CPU
    uv run python benchmarks/vs_upstream.py --upstream-python PY --backend CL --sizes 1024
    uv run python benchmarks/vs_upstream.py --upstream-python PY --upstream-path DIR

The upstream side runs in ``--upstream-python``, an environment with what the
published package imports (numpy, scipy, numba, pyFFTW, tqdm, matplotlib;
pyopencl and pyvkfft for CL; CuPy and pyvkfft for CUPY) and without this
package installed. This side runs in the interpreter running this script.
The upstream tree is a git worktree of ``--upstream-ref``, added to this clone
for the run and removed after it, fetched from GitHub when this clone lacks
it; ``--upstream-path`` takes an existing checkout instead.

Each side is one subprocess for the whole run. Per grid and splitting, the
two take turns a round at a time, swapping which goes first every round,
because the machine drifts by more than a fixed order could be trusted with
(``docs/optimization-log.md``, "How to measure"). A round times one step
``--repeats`` times, as the slope between two run lengths, so setup cancels.

Workload: ``NLSE`` 2D, complex64, no potential, ``alpha = 0``, the field and
parameters of ``profile_backends.py`` with a fixed step of ``DELTA_Z``. Both
sides are checked to take exactly the steps asked, by a callback. Upstream's
``precision="single"`` is Lie splitting and ``"double"`` is Strang.
"""

import argparse
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
from profile_backends import (
    add_worktree,
    build,
    input_field,
    interleave,
    load_package,
    remove_worktree,
    step_slope,
)

UPSTREAM_URL = "https://github.com/Quantum-Optics-LKB/NLSE.git"
# The upstream commit the "Against upstream" tables of docs/optimization-log.md
# were measured against.
DEFAULT_UPSTREAM_REF = "b4987dedfd02848fab15b7c14f0d5b5be9261c57"
# A commit hash (7 to 40 hex digits), the only kind of ref looked up in this
# clone: a branch or tag name here names this fork's branch, not upstream's.
COMMIT_HASH = re.compile(r"[0-9a-f]{7,40}")
REPO = Path(__file__).resolve().parent.parent
# Step (m). The split-step limit is 6.19e-5 m at 1024² at this window and falls
# as 1/N² (profile_backends.py, STABLE_N), so 3.9e-6 m at 4096²: neither side
# lowers this one up to 4096².
DELTA_Z = 1e-6
# The two run lengths (steps) whose time difference is the cost of the steps
# between them; the logged tables used 10 and 60.
STEPS_LOW = 10
STEPS_HIGH = 60
# Upstream steps while z is not reached: ending half a step (fraction) short
# of `steps` steps takes exactly `steps`.
UPSTREAM_STOP_SHORT = 0.5
ROUNDS = 3  # turns of each side per cell
REPEATS = 3  # slopes per turn: ROUNDS x REPEATS = 9 per side, as logged
DEFAULT_SIZES = (1024, 2048, 4096)  # points per side, as logged
SPLITTINGS = ("lie", "strang")
MS_PER_S = 1e3
# This package's backend name to upstream's.
UPSTREAM_BACKEND = {"CPU": "CPU", "CL": "CL", "CUPY": "GPU"}
# This package's splitting to upstream's `precision` argument of out_field.
UPSTREAM_PRECISION = {"lie": "single", "strang": "double"}
SIDES = ("upstream", "ours")
# Marks a worker's answer on its stdout; the packages print there too.
REPLY_PREFIX = "vs_upstream reply: "
WORKER_EXIT_TIMEOUT = 30.0  # s a worker gets to exit once its stdin closes


def run_steps(simu, side, field, splitting, steps, callback=None):
    """Propagate ``steps`` steps of DELTA_Z the way ``side`` is asked for them.

    Args:
        simu: The solver, of either package.
        side (str): "upstream" or "ours".
        field (np.ndarray): The input field, on the host.
        splitting (str or Splitting): As ``scheme`` returns it for ``side``.
        steps (int): Number of steps.
        callback (callable, optional): Called after every step, both packages.

    Returns:
        np.ndarray: The output field. Both packages return a host array for a
        host input, so the work is done when this returns.
    """
    if side == "upstream":
        return simu.out_field(
            field,
            (steps - UPSTREAM_STOP_SHORT) * DELTA_Z,
            precision=UPSTREAM_PRECISION[splitting],
            verbose=False,
            callback=callback,
        )
    return simu.out_field(
        field,
        steps * DELTA_Z,
        delta_z=DELTA_Z,
        splitting=splitting,
        verbose=False,
        callback=callback,
    )


def time_steps(simu, side, field, splitting, steps):
    """Return the seconds one run of ``steps`` steps takes."""
    start = time.perf_counter()
    run_steps(simu, side, field, splitting, steps)
    return time.perf_counter() - start


def check_run(simu, side, field, splitting, steps):
    """Run ``steps`` steps once, checking the count taken and the output type.

    Raises:
        RuntimeError: Another number of steps was taken, or a device array came back.
    """
    taken = []
    out = run_steps(
        simu, side, field, splitting, steps, callback=lambda s, a, z, i: taken.append(i)
    )
    if len(taken) != steps:
        raise RuntimeError(f"took {len(taken)} steps where {steps} were asked")
    if not isinstance(out, np.ndarray):
        raise RuntimeError(f"returned a {type(out).__name__}, not a host array")


def prepare_cell(nlse_module, side, backend, n, splitting):
    """Build the solver of one cell, check the steps it takes, and warm it.

    Args:
        nlse_module (module): The NLSE package of ``side``.
        side (str): "upstream" or "ours".
        backend (str): This package's backend name.
        n (int): Points per side of the grid.
        splitting (str or Splitting): As ``scheme`` returns it for ``side``.

    Returns:
        tuple: The solver and its input field.

    Raises:
        RuntimeError: The solver runs another backend, takes another number of
            steps than asked, or returns a device array.
    """
    name = UPSTREAM_BACKEND[backend] if side == "upstream" else backend
    simu = build(nlse_module, "NLSE", name, n)
    if simu.backend != name:
        raise RuntimeError(f"asked for the {name} backend, got {simu.backend}")
    if side == "upstream":
        simu.delta_z = DELTA_Z  # upstream takes the step on the solver
    field = input_field(simu, "NLSE", np)
    for steps in (STEPS_LOW, STEPS_HIGH):
        check_run(simu, side, field, splitting, steps)
    # Warm both run lengths: plans, graphs and tuning may be per run length.
    time_steps(simu, side, field, splitting, STEPS_LOW)
    time_steps(simu, side, field, splitting, STEPS_HIGH)
    return simu, field


def measure(simu, side, field, splitting, repeats):
    """Return ``repeats`` costs of one step (ms), each a slope of two runs."""
    run = partial(time_steps, simu, side, field, splitting)
    return [
        step_slope(run, STEPS_LOW, STEPS_HIGH, warm_up=False) * MS_PER_S
        for _ in range(repeats)
    ]


def reply(message):
    """Send one answer to the driver, on stdout behind REPLY_PREFIX."""
    print(REPLY_PREFIX + json.dumps(message), flush=True)


def hello(nlse_module):
    """Return what the driver prints about this side's environment."""
    return {
        "root": str(Path(nlse_module.__file__).resolve().parent.parent),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "package": getattr(nlse_module, "__version__", "unknown"),
    }


def scheme(nlse_module, side, splitting):
    """Return ``splitting`` as ``side``'s out_field takes it.

    Args:
        nlse_module (module): The NLSE package of ``side``.
        side (str): "upstream" or "ours".
        splitting (str): "lie" or "strang".

    Returns:
        str or Splitting: The name for upstream, which maps it to its own
        ``precision``; the member of that name for ours.
    """
    return splitting if side == "upstream" else nlse_module.Splitting(splitting)


def serve(side, backend, root):
    """Answer the driver's requests, one JSON line each on stdin, until EOF.

    A request is ``{"n": int, "splitting": str, "repeats": int}``; the answer
    is ``{"ms": [float, ...]}``, or ``{"error": str}`` when the cell failed.
    The solver of the last cell is kept, so only a new cell builds and warms.

    Args:
        side (str): "upstream" or "ours".
        backend (str): This package's backend name.
        root (str): Directory holding the ``NLSE`` package to import.
    """
    nlse_module = load_package(root)
    reply(hello(nlse_module))
    cell, prepared = None, None
    for line in sys.stdin:
        request = json.loads(line)
        key = (request["n"], scheme(nlse_module, side, request["splitting"]))
        try:
            if key != cell:
                cell, prepared = None, None  # free the last cell's arrays first
                prepared = prepare_cell(nlse_module, side, backend, *key)
                cell = key
            simu, field = prepared
            ms = measure(simu, side, field, key[1], request["repeats"])
            reply({"ms": ms})
        except Exception as exc:  # a cell may fail on one side; the run goes on
            cell, prepared = None, None
            reply({"error": f"{type(exc).__name__}: {exc}"})


def git(repo, *args, check=True):
    """Run git in ``repo`` and return the completed process.

    Raises:
        SystemExit: ``check`` is set and git failed; git's message is kept.
    """
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if check and done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done


def resolve_upstream(ref):
    """Return the commit of upstream's ``ref``, fetched from GitHub if not here.

    Args:
        ref (str): A commit hash, or a branch or tag name of upstream.
            Fetching by hash needs all 40 digits.

    Returns:
        str: The full commit hash.
    """
    if COMMIT_HASH.fullmatch(ref):
        local = git(
            REPO, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False
        )
        if local.returncode == 0:
            return local.stdout.strip()
    git(REPO, "fetch", "--quiet", "--no-tags", "--end-of-options", UPSTREAM_URL, ref)
    return git(REPO, "rev-parse", "FETCH_HEAD^{commit}").stdout.strip()


def revision(repo):
    """Return the short commit of ``repo``, marked when it has local changes."""
    head = git(repo, "rev-parse", "--short", "HEAD", check=False)
    if head.returncode != 0:
        return "not a git checkout"
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").stdout
    return head.stdout.strip() + (" + uncommitted changes" if dirty else "")


def start_worker(python, side, backend, root, cwd):
    """Start the process that measures ``side``, importing NLSE from ``root``.

    It runs in ``cwd`` because upstream writes its FFTW wisdom file,
    ``fft.wisdom``, to the working directory.
    """
    # Upstream's deprecation warnings would bury the table; ours stay visible.
    quiet = ["-W", "ignore"] if side == "upstream" else []
    command = [
        python,
        *quiet,
        str(Path(__file__).resolve()),
        "--worker",
        side,
        "--root",
        str(root),
        "--backend",
        backend,
    ]
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=cwd,
        # Upstream tracks a .pyc that an import would rewrite in the checkout.
        env=dict(os.environ, NLSE_QUIET="1", PYTHONDONTWRITEBYTECODE="1"),
    )


def worker_died(worker, side):
    """Return the message for a worker that exited before answering."""
    return (
        f"the {side} worker exited with code {worker.wait()} before answering "
        "(its error is above)"
    )


def read_reply(worker, side):
    """Return the next answer of ``worker``; pass what else it prints to stderr.

    Raises:
        SystemExit: The worker exited first.
    """
    for line in worker.stdout:
        # A native library may have printed to fd 1 without a newline first.
        at = line.find(REPLY_PREFIX)
        if at >= 0:
            sys.stderr.write(line[:at])
            return json.loads(line[at + len(REPLY_PREFIX) :])
        sys.stderr.write(line)
    raise SystemExit(worker_died(worker, side))


def ask(worker, side, request):
    """Send ``request`` to ``worker`` and return its answer.

    Raises:
        SystemExit: The worker exited.
    """
    try:
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()
    except BrokenPipeError:
        raise SystemExit(worker_died(worker, side)) from None
    return read_reply(worker, side)


def stop_workers(workers):
    """Close every worker's input and wait for it, killing one that hangs."""
    for worker in workers.values():
        try:
            worker.stdin.close()
            worker.wait(timeout=WORKER_EXIT_TIMEOUT)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            worker.kill()
            worker.wait()


def cell_summary(taken):
    """Return the medians, ranges and speedup of one cell.

    Args:
        taken (dict of str to list of dict): Per side, its answer each round.

    Returns:
        dict: Per side its median, min and max (ms); "speedup", upstream's
        median over ours; "round_speedups", the lowest and highest of the
        same ratio taken round by round. Or {"error": str}, the first error
        of the first side that failed.
    """
    for side in SIDES:
        errors = [answer["error"] for answer in taken[side] if "error" in answer]
        if errors:
            return {"error": f"{side}: {errors[0]}"}
    pooled = {side: [ms for a in taken[side] for ms in a["ms"]] for side in SIDES}
    per_round = [
        statistics.median(up["ms"]) / statistics.median(ours["ms"])
        for up, ours in zip(taken["upstream"], taken["ours"], strict=True)
    ]
    summary = {
        side: {"median": statistics.median(ms), "min": min(ms), "max": max(ms)}
        for side, ms in pooled.items()
    }
    summary["speedup"] = summary["upstream"]["median"] / summary["ours"]["median"]
    summary["round_speedups"] = (min(per_round), max(per_round))
    return summary


def side_cell(stats):
    """Format one side's median and range (ms)."""
    return f"{stats['median']:.3g} ({stats['min']:.3g}-{stats['max']:.3g})"


def table_row(summary):
    """Format one cell as a row of the markdown table print_table writes."""
    head = f"| {summary['n']}² | {summary['splitting'].capitalize()} |"
    if "error" in summary:
        return f"{head} failed: {summary['error']} | | | |"
    low, high = summary["round_speedups"]
    return (
        f"{head} {side_cell(summary['upstream'])} | {side_cell(summary['ours'])} "
        f"| {summary['speedup']:.1f} | {low:.1f}-{high:.1f} |"
    )


def print_table(rows):
    """Print every cell as a markdown table, ms per step."""
    print(
        "\n| grid | splitting | upstream ms (range) | ours ms (range) "
        "| speedup | per round |"
    )
    print("|---|---|---|---|---|---|")
    for summary in rows:
        print(table_row(summary))


def measure_cell(workers, n, splitting, rounds, repeats):
    """Measure one grid and splitting on both sides, taking turns, and summarise."""
    request = {"n": n, "splitting": splitting, "repeats": repeats}
    taken = interleave(
        {side: partial(ask, workers[side], side, request) for side in SIDES}, rounds
    )
    summary = {"n": n, "splitting": splitting, **cell_summary(taken)}
    print(table_row(summary), flush=True)
    return summary


def print_header(args, upstream_root, hellos):
    """Print the configuration every timing in the table depends on."""
    for side, root in (("upstream", upstream_root), ("ours", REPO)):
        env = hellos[side]
        print(
            f"{side}: {revision(root)} at {env['root']}, NLSE {env['package']}, "
            f"Python {env['python']}, numpy {env['numpy']}"
        )
    print(
        f"backend {args.backend} (upstream {UPSTREAM_BACKEND[args.backend]}); "
        f"NLSE 2D complex64, step {DELTA_Z:g} m; slope of {STEPS_LOW} vs "
        f"{STEPS_HIGH} steps; median of {args.rounds} rounds x {args.repeats}, "
        "sides alternating"
    )
    print(
        f"machine: {platform.platform()}, {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} CPUs; load average {os.getloadavg()[0]:.1f}",
        flush=True,
    )


def compare(args, upstream_root, scratch):
    """Start both workers, measure every cell, and return the summaries."""
    workers = {}
    try:
        workers["upstream"] = start_worker(
            args.upstream_python, "upstream", args.backend, upstream_root, scratch
        )
        workers["ours"] = start_worker(
            sys.executable, "ours", args.backend, REPO, scratch
        )
        hellos = {side: read_reply(workers[side], side) for side in SIDES}
        print_header(args, upstream_root, hellos)
        return [
            measure_cell(workers, n, splitting, args.rounds, args.repeats)
            for n in args.sizes
            for splitting in args.splittings
        ]
    finally:
        stop_workers(workers)


def positive_int(text):
    """Parse a count that must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def upstream_ref(text):
    """Parse a git ref, refusing what git would take for an option."""
    if text.startswith("-"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a ref")
    return text


def exit_on_signal(signum, frame):
    """Turn SIGTERM or SIGHUP into SystemExit, so the worktree is removed."""
    raise SystemExit(128 + signum)


def parse_args(argv):
    """Parse the command line; the driver needs --upstream-python."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--upstream-python", help="interpreter of the upstream side")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--upstream-ref",
        default=DEFAULT_UPSTREAM_REF,
        type=upstream_ref,
        help="upstream commit, branch or tag (default: the logged commit)",
    )
    where.add_argument("--upstream-path", help="an upstream checkout to use as is")
    parser.add_argument("--backend", choices=tuple(UPSTREAM_BACKEND), default="CPU")
    parser.add_argument(
        "--sizes", nargs="+", type=positive_int, default=list(DEFAULT_SIZES)
    )
    parser.add_argument(
        "--splittings", nargs="+", choices=SPLITTINGS, default=list(SPLITTINGS)
    )
    parser.add_argument("--rounds", type=positive_int, default=ROUNDS)
    parser.add_argument("--repeats", type=positive_int, default=REPEATS)
    parser.add_argument("--worker", choices=SIDES, help=argparse.SUPPRESS)
    parser.add_argument("--root", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is None and args.upstream_python is None:
        parser.error("--upstream-python is required")
    return args


def main(argv=None):
    """Run as the driver, or as one side's worker when --worker is given."""
    args = parse_args(argv)
    if args.worker is not None:
        serve(args.worker, args.backend, args.root)
        return 0
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, exit_on_signal)
    scratch = Path(tempfile.mkdtemp(prefix="nlse-vs-upstream-"))
    worktree = None
    try:
        if args.upstream_path is None:
            worktree = scratch / "upstream"  # set first: removal covers a half add
            add_worktree(REPO, worktree, resolve_upstream(args.upstream_ref))
            upstream_root = worktree
        else:
            upstream_root = Path(args.upstream_path).expanduser().resolve()
        rows = compare(args, upstream_root, scratch)
    finally:
        if worktree is not None:
            remove_worktree(REPO, worktree)
        shutil.rmtree(scratch, ignore_errors=True)
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
