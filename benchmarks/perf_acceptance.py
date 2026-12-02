#!/usr/bin/env python3
"""T9 perf acceptance: every configuration of one backend, interleaved, median of 5.

Measure one tree (one process, one backend), then compare two trees' JSON::

    python benchmarks/perf_acceptance.py --backend MLX --baseline 8d57727
    python benchmarks/perf_acceptance.py --compare perf_MLX_7e96335.json perf_MLX_8d57727.json

The matrix and the pass criteria are T9's (``callback_native/spec.md``,
"T9. Perf acceptance"). Each repetition runs every configuration once, in an
order shuffled by a generator seeded with 0, so drift lands on all of them; the
figure per configuration is the median of the repetitions, its spread their
max/min. One repetition of a configuration is the cost of a step, as the slope
between two run lengths, as in ``profile_backends.step_slope``: what a run pays
once (planning, the propagator, transfers) cancels. The two lengths are
measured before the repetitions, so that they differ by SLOPE_SECONDS at least.

The baseline is this same script run against another tree: put that tree's
``NLSE`` first on the import path (``PYTHONPATH`` or its own venv) and name it
with ``--package-root``, which refuses a run that imported another one. Every
API the script calls is the same at ``7e96335`` and after it (``Method`` and
``Splitting`` members, ``out_field``'s keywords, ``adapt_delta_z``'s
arguments, ``DDGPE.out_field``'s ``laser_excitation``), so no branch on the
revision is needed; the script raises if one is missing.
"""

import argparse
import contextlib
import gc
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
from coupled_batch import DD_GAMMA, beam, ddgpe
from profile_backends import (
    build,
    check_step_kept,
    input_field,
    load_package,
    step_for,
)

REPETITIONS = 5  # median of 5 (T9, "Matrix")
SHUFFLE_SEED = 0  # T9, "Matrix"
DEFAULT_GRIDS = (1024, 2048, 4096)  # points per side, 2D solvers (T9)
DEFAULT_LINES = (2**20, 2**21, 2**22)  # points, NLSE_1d (T9)
SOLVERS = ("NLSE", "NLSE_1d", "CNLSE", "DDGPE")  # T9
# The longest line MLX transforms (points): mlx 0.32.0 has no Metal FFT kernel
# for 2^21 or 2^22 ("Unable to load function four_step_mem_8192_..."), and
# inside out_field the error aborts the process, so longer lines are left out.
MLX_LONGEST_LINE = 2**20
# What building an NLSE_1d line holds, in bytes per point: NLSE_1d passes no NY,
# so NLSE.__init__ keeps NY = 1024 (nlse.py:769 at 8d57727, :340 at 7e96335)
# and builds XX, YY (float32) and Kxx, Kyy (float64) of 1024 x NX
# (nlse.py:858-862): 1024 x (4 + 4 + 8 + 8) B = 24 KiB, as measured (box, CPU:
# 1.51 GiB at 2^16 points, 6.03 GiB at 2^18). 2^20 points hold 24 GiB, so the
# box (15 GiB) was killed by the OOM killer there. Lines holding more than
# MEMORY_SHARE of the machine's memory are left out, leaving the rest to the
# system, the backend and the run.
LINE_BYTES_PER_POINT = 1024 * (4 + 4 + 8 + 8)
MEMORY_SHARE = 0.5
VERBOSITIES = (False, True)  # T9
CALLBACKS = ("none", "noop")  # T9: no callback, or a no-op
# Criterion 4: adapt_delta_z (NLSE/callbacks.py:107) at these update_every,
# on NLSE Lie, quiet, at these grids and on these backends only (T9 item 4).
ADAPT_UPDATE_EVERY = (1, 10)
ADAPT_GRIDS = (1024, 4096)
ADAPT_PREFIX = "adapt"
JUDGED_UPDATE_EVERY = 1  # criterion 4 passes or fails at update_every=1 only
# The backends criteria 2 and 4 judge, and the only ones running adapt_delta_z.
GPU_CRITERIA_BACKENDS = ("MLX", "CUPY")
# Steps of the shorter run of the slope, and the first guess at the slope's:
# 200 at 2^20 points, halving per doubling of the points, never under
# MIN_SLOPE_STEPS (steps taken). A step costs about in proportion to the
# points, so every first guess is about the same work.
STEPS_LOW = 10
SLOPE_STEP_POINTS = 200 * 2**20  # steps x points
MIN_SLOPE_STEPS = 25
# Seconds the longer run lasts over the shorter one, at least. A verbose run
# redraws its bar once per chunk of steps sized to last PROGRESS_SECONDS
# (NLSE/progress.py:10, Pacer.next at :62-71), so the bar's per-chunk cost
# reaches the slope only as the chunks its two runs differ by: SLOPE_CHUNKS of
# them hold the error of a chunk at either end to a fifth of the bar's cost.
# Every configuration gets it, so a verbose one and its quiet one compare
# runs of the same length.
PROGRESS_SECONDS = 0.1  # s, NLSE/progress.py:10 at 8d57727
SLOPE_CHUNKS = 5
SLOPE_SECONDS = SLOPE_CHUNKS * PROGRESS_SECONDS
# Finding the lengths: the longer run's extra steps grow by LEAST_GROWTH to
# MOST_GROWTH times per try, aiming at SPAN_MARGIN x SLOPE_SECONDS so that a
# repetition's noise leaves it over SLOPE_SECONDS, for CALIBRATION_TRIES tries.
LEAST_GROWTH = 2
MOST_GROWTH = 100
SPAN_MARGIN = 1.2
CALIBRATION_TRIES = 6
# DDGPE's step (ps), under its cap at every grid: the solver lowers 1e-3 ps to
# 1.58e-4 / 6.83e-5 / 3.17e-5 ps at 1024² / 2048² / 4096² (coupled_batch's
# DDGPE, measured at 8d57727; 2e-5 kept at 4096² at 7e96335 too).
DDGPE_DELTA_T = 2e-5
DDGPE_FIELDS = 2  # exciton and cavity, as coupled_batch.runs stacks them
# The medium's length (m; ps for DDGPE) every solver is given: 0 is no end
# (``0 < self.L < z`` in _medium_ends, nlse.py:3671 at 8d57727, :3139 at
# 7e96335). The builders' L (1e-2 m; DDGPE's T, 1 ps) ends the medium inside
# runs lengthened to SLOPE_SECONDS, and past it _leave_medium zeroes n2, alpha
# and V and adapt_delta_z returns None, so those steps would time no medium.
NO_MEDIUM_END = 0.0
MS_PER_S = 1e3
COMPARED = ("BASE", "PATCHED")  # --compare's two reports

# Pass criteria (T9, "Pass criteria"), ms/step at 1024², 2048², 4096²; every
# figure from the spec's §1 ("Measured facts").
VERBOSE_LIMIT = 1.10  # criterion 1: verbose/quiet, the owner's "~10%"
# Criterion 2 on MLX: the prototype's lazy callback step (median) and its
# limit, the median plus its spread (callback_native/spec.md, bench_ab.py's 7
# repetitions, median [min-max]):
# - 4096²: its own most, 5.604 (spec.md:161, [5.291-5.604]);
# - 1024²: no bracket of its own (spec.md:160), so the median times the max /
#   median of the same primitive's whole run in that row, 0.140 / 0.134
#   (0.134 [0.129-0.140]);
# - 2048²: bench_ext.py's medians only (spec.md:149), so the 1024² ratio, the
#   wider of the two measured (4096²'s is 5.604 / 5.490).
PROTOTYPE_MS = {1024: 0.149, 2048: 0.637, 4096: 5.490}
SPREAD_1024 = 0.140 / 0.134
PROTOTYPE_MAX_MS = {1024: 0.149 * SPREAD_1024, 2048: 0.637 * SPREAD_1024, 4096: 5.604}
MLX_OPS_MS = {1024: 0.31, 2048: 1.663, 4096: 7.251}  # §1, sync_cb.py lazy
CUPY_CALLBACK_MS = {1024: 0.407, 2048: 1.593, 4096: 8.578}  # §1, box_cb.py
NATIVE_PARAMS_MS = {1024: 0.089, 2048: 0.110, 4096: 0.136}  # §1, fill_cost.py


class NoSlope(RuntimeError):
    """The longer run took no more steps than the shorter."""


class Config(NamedTuple):
    """One cell of the matrix.

    Attributes:
        solver (str): A name in SOLVERS.
        points (int): Points per side (2D) or of the line (NLSE_1d).
        method (str): A key of ``methods``.
        verbose (bool): ``out_field``'s ``verbose``.
        callback (str): "none", "noop", or ADAPT_PREFIX + update_every.
    """

    solver: str
    points: int
    method: str
    verbose: bool
    callback: str

    @property
    def key(self) -> str:
        """Return the configuration's name in the JSON."""
        verbosity = "verbose" if self.verbose else "quiet"
        return f"{self.solver}/{self.points}/{self.method}/{verbosity}/{self.callback}"


def noop(*args):
    """Do nothing: T9's ``lambda *a: None`` callback."""


def methods(nlse_module):
    """Return T9's methods as ``(Method, Splitting)`` of this revision, by name."""
    method, splitting = nlse_module.Method, nlse_module.Splitting
    return {
        "lie": (method.SPLIT_STEP, splitting.LIE),
        "strang": (method.SPLIT_STEP, splitting.STRANG),
        "rk4": (method.RK4, splitting.LIE),
    }


def matrix(backend, grids, lines):
    """Return every configuration T9 asks of this backend.

    DDGPE has no RK4: its ``out_field`` takes no ``method``. MLX has no line
    longer than MLX_LONGEST_LINE.
    """
    if backend == "MLX":
        lines = [points for points in lines if points <= MLX_LONGEST_LINE]
    configs = []
    for solver in SOLVERS:
        sizes = lines if solver == "NLSE_1d" else grids
        kinds = ("lie", "strang") if solver == "DDGPE" else ("lie", "strang", "rk4")
        configs += [
            Config(solver, points, method, verbose, callback)
            for points, method, verbose, callback in itertools.product(
                sizes, kinds, VERBOSITIES, CALLBACKS
            )
        ]
    if backend in GPU_CRITERIA_BACKENDS:
        configs += [
            Config("NLSE", n, "lie", False, f"{ADAPT_PREFIX}{every}")
            for n in grids
            if n in ADAPT_GRIDS
            for every in ADAPT_UPDATE_EVERY
        ]
    return configs


class Prepared(NamedTuple):
    """A solver ready to run, built outside the timed part.

    Attributes:
        simu: The solver.
        field (np.ndarray): Its input field.
        delta_z (float): Its step.
        pump (np.ndarray or None): DDGPE's pump profile; None for the others.
    """

    simu: object
    field: np.ndarray
    delta_z: float
    pump: np.ndarray | None = None


def physical_memory():
    """Return the machine's memory in bytes (Linux and macOS)."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def lines_that_fit(lines, memory):
    """Return the lines whose build holds at most MEMORY_SHARE of memory bytes."""
    return [
        points
        for points in lines
        if points * LINE_BYTES_PER_POINT <= memory * MEMORY_SHARE
    ]


def run_lengths(config):
    """Return the first guess at the two step counts the slope is taken between."""
    points = config.points if config.solver == "NLSE_1d" else config.points**2
    return STEPS_LOW, STEPS_LOW + max(MIN_SLOPE_STEPS, SLOPE_STEP_POINTS // points)


def make_solver(nlse_module, backend, config):
    """Return the solver, its input field and its step for this configuration."""
    if config.solver == "DDGPE":
        profile = beam(config.points)
        simu = ddgpe(backend, config.points, DD_GAMMA)
        simu.L = NO_MEDIUM_END
        field = np.stack([profile] * DDGPE_FIELDS)
        return Prepared(simu, field, DDGPE_DELTA_T, profile)
    simu = build(nlse_module, config.solver, backend, config.points)
    simu.L = NO_MEDIUM_END
    return Prepared(simu, input_field(simu, config.solver, np), step_for(simu))


def callback_for(nlse_module, config):
    """Return the callback, its arguments, and the list adapt_delta_z fills."""
    if config.callback == "none":
        return None, (), None
    if config.callback == "noop":
        return noop, (), None
    if config.callback.startswith(ADAPT_PREFIX):
        taken = []
        every = int(config.callback.removeprefix(ADAPT_PREFIX))
        return nlse_module.adapt_delta_z, (every, taken), taken
    raise ValueError(f"unknown callback {config.callback!r}")


def propagate(nlse_module, config, prepared, steps):
    """Run ``steps`` steps of the prepared solver's and return the steps taken.

    Raises:
        RuntimeError: The run would leave the medium, or the solver lowered a
            fixed step (``check_step_kept``).
        TypeError: The output is not on the host, so the work may be pending.
    """
    method, splitting = methods(nlse_module)[config.method]
    callback, args, taken = callback_for(nlse_module, config)
    simu, field, delta_z, pump = prepared
    if len(simu._medium_ends(steps * delta_z)) > 1:
        raise RuntimeError(f"{config.key}: {steps} steps leave the medium at L")
    common = {
        "delta_z": delta_z,
        "splitting": splitting,
        "verbose": config.verbose,
        "plot": False,
        "callback": callback,
    }
    if config.solver == "DDGPE":
        on = np.ones(steps, np.complex64)
        off = np.zeros(steps, np.complex64)
        laser = (pump, on, pump, off)
        laser_and_ours = [laser, args] if callback is not None else [laser]
        out = simu.out_field(
            field, steps * delta_z, None, callback_args=laser_and_ours, **common
        )
    else:
        out = simu.out_field(
            field, steps * delta_z, method=method, callback_args=args, **common
        )
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out_field returned {type(out).__name__}, not a host array")
    if taken is not None:
        return len(taken)
    check_step_kept(simu, delta_z)
    return steps


@contextlib.contextmanager
def collected_then_paused():
    """Collect garbage, then keep the collector off for the block, as timeit does.

    A collection can land in a timed run and free a previous solver's arrays
    there; without this, one 10-step run took 0.10 s against 0.08 s for 210.
    """
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def timed_run(nlse_module, backend, config, steps, sink):
    """Return the seconds and the steps of one run, its output sent to ``sink``."""
    prepared = make_solver(nlse_module, backend, config)
    with (
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
        collected_then_paused(),
    ):
        start = time.perf_counter()
        taken = propagate(nlse_module, config, prepared, steps)
        elapsed = time.perf_counter() - start
    return elapsed, taken


def measure_once(nlse_module, backend, config, lengths, sink):
    """Return one repetition of a configuration: both runs and the ms per step.

    Raises:
        NoSlope: The longer run took no more steps than the shorter.
    """
    low, high = lengths
    low_s, low_steps = timed_run(nlse_module, backend, config, low, sink)
    high_s, high_steps = timed_run(nlse_module, backend, config, high, sink)
    if high_steps <= low_steps:
        raise NoSlope(
            f"{config.key}: {high} steps asked took {high_steps}, no more than the "
            f"{low_steps} {low} took; no slope between them"
        )
    return {
        "low_s": low_s,
        "low_steps": low_steps,
        "high_s": high_s,
        "high_steps": high_steps,
        "ms_per_step": (high_s - low_s) / (high_steps - low_steps) * MS_PER_S,
    }


def load():
    """Return ``uptime``'s line: the machine's load before a block of runs."""
    done = subprocess.run(["uptime"], capture_output=True, text=True, check=False)
    return done.stdout.strip() or f"uptime failed: {done.stderr.strip()}"


def growth_needed(rep):
    """Return how many times the longer run's extra steps must grow, None if not.

    They must last SLOPE_SECONDS and be MIN_SLOPE_STEPS taken, at least.
    """
    span = rep["high_s"] - rep["low_s"]
    extra = rep["high_steps"] - rep["low_steps"]
    if span >= SLOPE_SECONDS and extra >= MIN_SLOPE_STEPS:
        return None
    for_time = SLOPE_SECONDS * SPAN_MARGIN / span if span > 0 else MOST_GROWTH
    wanted = max(for_time, MIN_SLOPE_STEPS / extra)
    return min(max(wanted, LEAST_GROWTH), MOST_GROWTH)


def calibrated(nlse_module, backend, config, sink):
    """Return the run lengths whose difference growth_needed accepts, as measured.

    adapt_delta_z takes fewer steps than asked, by a factor that changes with
    the grid, so the lengths come from the steps taken, not from a factor.

    Raises:
        RuntimeError: CALIBRATION_TRIES tries fell short.
    """
    low, high = run_lengths(config)
    for _ in range(CALIBRATION_TRIES):
        try:
            rep = measure_once(nlse_module, backend, config, (low, high), sink)
        except NoSlope:  # adapt_delta_z may take as few steps in both runs
            factor = MOST_GROWTH
        else:
            factor = growth_needed(rep)
        if factor is None:
            return low, high
        high = low + math.ceil((high - low) * factor)
    raise RuntimeError(
        f"{config.key}: no slope of {SLOPE_SECONDS} s and {MIN_SLOPE_STEPS} steps "
        f"in {CALIBRATION_TRIES} tries, up to {high} steps"
    )


def warm_up(nlse_module, backend, configs, sink):
    """Run each configuration once, then find its run lengths.

    The first run of a configuration compiles, plans and tunes, which belongs
    to no repetition and would lengthen the calibration's. A configuration that
    fails here is not repeated.

    Returns:
        tuple: The run lengths and the failures, each a dict by key.
    """
    lengths, failed = {}, {}
    for config in configs:
        try:
            with contextlib.suppress(NoSlope):  # compiling only: calibrated grows it
                measure_once(nlse_module, backend, config, run_lengths(config), sink)
            lengths[config.key] = calibrated(nlse_module, backend, config, sink)
        except Exception as exc:  # a backend may not support a configuration
            failed[config.key] = f"{type(exc).__name__}: {exc}"
            print(f"  warm-up {config.key}: {failed[config.key]}", flush=True)
    return lengths, failed


def summarize(entry):
    """Add the median and the spread (max/min) of an entry's repetitions."""
    times = [rep["ms_per_step"] for rep in entry["reps"] if "ms_per_step" in rep]
    complete = bool(times) and len(times) == len(entry["reps"])
    entry["median_ms"] = statistics.median(times) if complete else None
    # A slope at or under 0 is a run lost in the noise: no spread to judge by.
    entry["spread"] = max(times) / min(times) if complete and min(times) > 0 else None
    return entry


def write(path, report):
    """Write the report as JSON, summarizing every entry first."""
    for entry in report["configs"].values():
        summarize(entry)
    Path(path).write_text(json.dumps(report, indent=1))


def new_report(nlse_module, args, configs, lengths, failed):
    """Return the report's header and an empty entry per configuration."""
    entries = {
        config.key: {**config._asdict(), "steps": lengths.get(config.key), "reps": []}
        for config in configs
    }
    for key, error in failed.items():
        entries[key]["error"] = error
    return {
        "label": args.baseline,
        "backend": args.backend,
        "nlse": str(Path(nlse_module.__file__).resolve().parent),
        "repetitions": args.repetitions,
        "seed": SHUFFLE_SEED,
        "load": [],
        "configs": entries,
    }


def repeat(nlse_module, args, configs, report, sink):
    """Run every configuration once per repetition, in a seeded shuffled order."""
    rng = random.Random(SHUFFLE_SEED)
    for rep in range(args.repetitions):
        report["load"].append(load())
        print(f"repetition {rep + 1}/{args.repetitions}, {report['load'][-1]}")
        order = list(configs)
        rng.shuffle(order)
        for config in order:
            lengths = report["configs"][config.key]["steps"]
            try:
                taken = measure_once(nlse_module, args.backend, config, lengths, sink)
            except Exception as exc:  # recorded; the matrix goes on
                taken = {"error": f"{type(exc).__name__}: {exc}"}
            report["configs"][config.key]["reps"].append(taken)
            shown = taken.get("ms_per_step", taken.get("error"))
            print(f"  {config.key:<36} {shown}", flush=True)
        write(args.out, report)


def print_table(report):
    """Print median, min, max and spread per configuration."""
    print(
        f"\n{report['backend']} {report['label']}: ms/step, median of "
        f"{report['repetitions']} slopes ({report['nlse']})"
    )
    print(f"{'configuration':<36} {'median':>9} {'min':>9} {'max':>9} {'spread':>7}")
    for key, entry in sorted(report["configs"].items()):
        times = [rep["ms_per_step"] for rep in entry["reps"] if "ms_per_step" in rep]
        if entry["median_ms"] is None:
            print(f"{key:<36} {entry.get('error', 'failed repetitions'):>9}")
            continue
        print(
            f"{key:<36} {entry['median_ms']:9.3f} {min(times):9.3f} "
            f"{max(times):9.3f} {shown(entry['spread']):>7}"
        )


def measure(args):
    """Measure this backend's matrix against one tree and write the JSON."""
    nlse_module = load_package(args.package_root)
    memory = physical_memory()
    lines = lines_that_fit(args.lines, memory)
    left_out = [points for points in args.lines if points not in lines]
    print(
        f"NLSE_1d lines left out: {left_out}, over {MEMORY_SHARE} of "
        f"{memory / 2**30:.1f} GiB at {LINE_BYTES_PER_POINT} B a point",
        flush=True,
    )
    configs = matrix(args.backend, args.grids, lines)
    print(f"{len(configs)} configurations, {args.backend}, {load()}", flush=True)
    with open(os.devnull, "w") as sink:
        lengths, failed = warm_up(nlse_module, args.backend, configs, sink)
        report = new_report(nlse_module, args, configs, lengths, failed)
        report["lines_left_out"] = left_out
        kept = [config for config in configs if config.key not in failed]
        repeat(nlse_module, args, kept, report, sink)
    write(args.out, report)
    print_table(report)
    return 0


def shown(value):
    """Return a figure to three decimals, or "-" for one there is not."""
    return "-" if value is None else f"{value:.3f}"


def median_of(report, key):
    """Return a configuration's median ms/step, or None if it has none."""
    entry = report["configs"].get(key)
    return None if entry is None else entry["median_ms"]


def spread_of(base, patched, key):
    """Return the larger of the two sides' spreads (max/min), None if either has none."""
    spreads = (base["configs"][key]["spread"], patched["configs"][key]["spread"])
    return None if None in spreads else max(spreads)


def criterion_1(patched):
    """Verbose/quiet <= VERBOSE_LIMIT per configuration, on the patched tree."""
    print(f"\n1. verbose/quiet <= {VERBOSE_LIMIT} (source: the owner's '~10%')")
    worst, failures, missing = 0.0, 0, 0
    for key, entry in sorted(patched["configs"].items()):
        if not entry["verbose"]:
            continue
        verbose = entry["median_ms"]
        quiet = median_of(patched, key.replace("/verbose/", "/quiet/"))
        if verbose is None or quiet is None:
            missing += 1
            print(f"   {key:<36} missing")
            continue
        if verbose <= 0 or quiet <= 0:
            missing += 1
            print(f"   {key:<36} a median <= 0: no ratio")
            continue
        ratio = verbose / quiet
        worst = max(worst, ratio)
        if ratio > VERBOSE_LIMIT:
            failures += 1
            print(f"   {key:<36} {ratio:.3f}")
    print(f"   worst {worst:.3f}; {failures} over the limit, {missing} unjudged")
    return "FAIL" if failures or missing else "PASS"


def callback_ratios(report):
    """Print the noop/none ratio of every configuration of a report."""
    for key, entry in sorted(report["configs"].items()):
        if entry["callback"] != "noop":
            continue
        none = median_of(report, key.removesuffix("/noop") + "/none")
        if entry["median_ms"] is None or none is None:
            print(f"   {report['label']:>10} {key:<36} missing")
            continue
        print(
            f"   {report['label']:>10} {key:<36} {entry['median_ms']:8.3f} / "
            f"{none:8.3f} = {entry['median_ms'] / none:.3f}"
        )


def mlx_callback_verdict(n, ms):
    """Return whether an MLX callback step meets criterion 2 at grid n."""
    return ms <= PROTOTYPE_MAX_MS[n] and ms < MLX_OPS_MS[n]


def criterion_2(base, patched):
    """The callback's ms/step on MLX and CUPY against §1; ratios everywhere."""
    backend = patched["backend"]
    print("\n2. callback ms/step, NLSE Lie quiet noop (sources: spec §1)")
    callback_ratios(base)
    callback_ratios(patched)
    if backend not in GPU_CRITERIA_BACKENDS:
        print(f"   no pass criterion on {backend}: ratios reported only")
        return "N/A"
    passed, judged = True, 0
    for n in sorted(PROTOTYPE_MS):
        key = f"NLSE/{n}/lie/quiet/noop"
        ms = median_of(patched, key)
        if key not in patched["configs"]:
            continue
        judged += 1
        if ms is None:
            print(f"   {key}: missing")
            passed = False
            continue
        if backend == "MLX":
            ok = mlx_callback_verdict(n, ms)
            print(
                f"   {key}: {ms:.3f} vs prototype {PROTOTYPE_MS[n]}, at most "
                f"{PROTOTYPE_MAX_MS[n]:.3f} (bench_ab/bench_ext; margin "
                f"{PROTOTYPE_MAX_MS[n] - ms:+.3f}) and MLX ops {MLX_OPS_MS[n]} "
                f"(sync_cb.py; margin {MLX_OPS_MS[n] - ms:+.3f}); {base['label']} "
                f"{shown(median_of(base, key))}"
            )
        else:
            ok = ms <= CUPY_CALLBACK_MS[n]
            print(
                f"   {key}: {ms:.3f} vs today's callback {CUPY_CALLBACK_MS[n]} "
                f"(box_cb.py; margin {CUPY_CALLBACK_MS[n] - ms:+.3f}); "
                f"{base['label']} {shown(median_of(base, key))}"
            )
        passed = passed and ok
    if judged == 0:
        return "N/A"
    return "PASS" if passed else "FAIL"


def criterion_3(base, patched):
    """No configuration without a callback slower than baseline beyond its spread."""
    print("\n3. no callback: patched <= base x spread (max/min of the repetitions)")
    failures, compared, skipped = 0, 0, 0
    for key, entry in sorted(patched["configs"].items()):
        if entry["callback"] != "none":
            continue
        before, after = median_of(base, key), entry["median_ms"]
        if before is None:
            skipped += 1
            error = base["configs"].get(key, {}).get("error", "not measured")
            print(f"   {key:<36} SKIP: no baseline ({error})")
            continue
        if after is None:
            failures += 1
            print(f"   {key:<36} FAIL: no patched figure ({entry.get('error')})")
            continue
        compared += 1
        spread = spread_of(base, patched, key)
        if spread is None:
            failures += 1
            print(f"   {key:<36} a slope <= 0: spread undefined")
        elif after > before * spread:
            failures += 1
            print(f"   {key:<36} {after:.3f} > {before:.3f} x {spread:.3f}")
    print(f"   {failures} failed of {compared} compared; {skipped} skipped")
    if failures:
        return "FAIL"
    return "N/A" if compared == 0 else "PASS"


def criterion_4(base, patched):
    """adapt_delta_z every step: patched <= base x spread at each grid (Q5)."""
    print(
        "\n4. adapt_delta_z, NLSE Lie quiet: ms/step, ratio to noop, excess over "
        "noop against _native_params (§1, fill_cost.py; propagator build not "
        "measured here)"
    )
    passed, judged = True, 0
    for n, every in itertools.product(ADAPT_GRIDS, ADAPT_UPDATE_EVERY):
        key = f"NLSE/{n}/lie/quiet/{ADAPT_PREFIX}{every}"
        noop_key = f"NLSE/{n}/lie/quiet/noop"
        if key not in patched["configs"] or key not in base["configs"]:
            continue
        for report in (base, patched):
            ms, reference = median_of(report, key), median_of(report, noop_key)
            if ms is None or reference is None:
                print(f"   {report['label']:>10} {key:<36} missing")
                continue
            print(
                f"   {report['label']:>10} {key:<36} {ms:8.3f}  x{ms / reference:.3f}"
                f"  excess {ms - reference:+.3f} (_native_params "
                f"{NATIVE_PARAMS_MS[n]})"
            )
        if every != JUDGED_UPDATE_EVERY:
            continue
        judged += 1
        before, after = median_of(base, key), median_of(patched, key)
        if before is None or after is None:
            passed = False
            continue
        spread = spread_of(base, patched, key)
        ok = spread is not None and after <= before * spread
        print(
            f"   update_every=1 at {n}: {after:.3f} <= {before:.3f} x "
            f"{shown(spread)}: {ok}"
        )
        passed = passed and ok
    if judged == 0:
        return "N/A"
    return "PASS" if passed else "FAIL"


def compare(base_path, patched_path):
    """Evaluate T9's criteria 1-4 on two reports; return 1 if any fails."""
    base = json.loads(Path(base_path).read_text())
    patched = json.loads(Path(patched_path).read_text())
    if base["backend"] != patched["backend"]:
        raise SystemExit(f"{base['backend']} against {patched['backend']}")
    print(
        f"{patched['backend']}: {base['label']} ({base['nlse']}) against "
        f"{patched['label']} ({patched['nlse']}); load {base['load']} / "
        f"{patched['load']}"
    )
    verdicts = [
        criterion_1(patched),
        criterion_2(base, patched),
        criterion_3(base, patched),
        criterion_4(base, patched),
    ]
    print()
    for number, verdict in enumerate(verdicts, start=1):
        print(f"criterion {number}: {verdict}")
    return 1 if "FAIL" in verdicts else 0


def main(argv=None):
    """Measure one backend's matrix, or compare two reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", help="CPU, CL, CUPY or MLX")
    parser.add_argument("--baseline", help="label of the tree measured, e.g. 7e96335")
    parser.add_argument("--grids", nargs="+", type=int, default=list(DEFAULT_GRIDS))
    parser.add_argument("--lines", nargs="+", type=int, default=list(DEFAULT_LINES))
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--package-root", help="refuse to run if NLSE is not here")
    parser.add_argument("--out", help="JSON to write (default perf_<backend>_<label>)")
    parser.add_argument(
        "--compare", nargs=len(COMPARED), metavar=COMPARED, help="two JSON reports"
    )
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    if args.compare:
        return compare(*args.compare)
    if args.backend is None or args.baseline is None:
        parser.error("measuring needs --backend and --baseline")
    else:
        args.out = args.out or f"perf_{args.backend}_{args.baseline}.json"
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
