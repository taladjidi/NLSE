"""Measure, once per device and field shape, the fused-axis passes' fastest slots.

A thread of ``kernels/cuda_source/fused_axis.cu`` holds a few points of its
line. Few lines leave most of the GPU idle, and many threads per line, each
holding 2 to 4 points, finish a line soonest; many lines fill it, and 8 to 16
points per thread do the least work per point. Where the two meet differs by
length and device: on an RTX 3050 one line of 256 is fastest at 2 points and
of 4096 at 8, 4096 lines of 1024 at 8 (``docs/optimization-log.md``, CUDA).
So they are measured. A batch of a few long lines can also run faster on
cuFFT's path: on an RTX 3050 one line of 4096 took 11.2 us a step against
cuFFT's 10.3, eight lines 11.5 against 12.5. So for a batch of lines the
tuned step is also raced against cuFFT's, each replayed from a CUDA graph as
the solver replays it, and the faster one serves the shape. The choice is
kept in ``cuda_tuning.json`` in the cache directory for ``CACHE_LIFETIME``,
under the lock and with the helpers of ``cpu_tuning``.
``NLSE_FORCE_TUNING=1`` measures again.
"""

import functools
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from ..kernels import cupy_fused_axis as fa
from ..utils import get_cuda_tuning_cache_path, say, write_json_atomically
from . import cpu_tuning

# Points per thread the kernels are built with, the candidates measured.
SLOTS = (16, 8, 4, 2)
# What a pass runs with while another process measures, uncached: any of
# SLOTS gives the same field, only slower or faster, and so does either path.
UNTUNED = 8
# Bumped whenever a cached entry stops meaning what it meant.
CACHE_VERSION = "1"
CACHE_NAME = "CUDA tuning"
CACHE_LIFETIME = cpu_tuning.CACHE_LIFETIME
LOCK_NAME = "cuda_tuning.lock"
LABEL = "CUDA"
# Passes run before and while timing a candidate, and rounds over all of
# them, every other one in reverse order so a drifting load favours none.
WARMUP_PASSES = 2
TUNE_PASSES = 20
TUNE_ROUNDS = 2
# What the timed passes apply: the cost does not depend on the values. A run
# with a potential is timed with one of the field's shape, each line its own.
TUNE_DZ = 1.0  # m
TUNE_MEDIUM = (0.0, 1.0, 1.0)  # (alpha, g, Isat)
MS_PER_S = 1e3  # CUDA events time in milliseconds

# Shapes settled in this process, by cache directory, device, shape, axes and
# whether the run has a potential:
# measured, even uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}


def slots(shape: tuple, axes: int, backend: Any, *, potential: bool = False) -> tuple:
    """Return the fastest points per thread of a field's passes, and which path wins.

    Args:
        shape (tuple): The field's, its last ``axes`` (1 or 2) transformed.
        axes (int): Transformed axes.
        backend (CUPYBackend): Whose cuFFT step a batch of lines is raced against.
        potential (bool): Whether the run applies a potential.

    Returns:
        tuple: ``(line slots, column slots or None, serve)``, ``serve`` False
            where cuFFT's path stepped a batch of lines faster.
    """
    settled = (
        os.environ.get("NLSE_CACHE_DIR"),
        cp.cuda.Device().id,
        tuple(shape),
        axes,
        potential,
    )
    if settled in _SETTLED:
        return _SETTLED[settled]
    force = os.environ.get("NLSE_FORCE_TUNING", "0") == "1"
    path = _cache_path()
    key = _cache_key(shape, axes, potential=potential)
    cached = (
        None
        if force or path is None
        else cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    usable = _usable(cached, axes)
    if usable is None:
        return _measure_and_store(
            shape, axes, backend, path, key, settled, potential=potential
        )
    _SETTLED[settled] = usable
    return usable


def _cache_key(shape: tuple, axes: int, *, potential: bool) -> str:
    """Return what an entry is a statement about: device, shape, axes and CUDA.

    The axes tell a plane of lines from a batch of lines of the same shape;
    " V" a run with a potential, which reads it every step.
    """
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = device["name"].decode()
    runtime = cp.cuda.runtime.runtimeGetVersion()
    medium = " V" if potential else ""
    return f"{name} {'x'.join(map(str, shape))} {axes}D{medium} CUDA {runtime}"


def _cache_path() -> Path | None:
    """Return the cache file's path, or None after a warning where it cannot be made."""
    try:
        return get_cuda_tuning_cache_path()
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)
        return None


def _usable(entry: Any, axes: int) -> tuple | None:
    """Return a cached entry's slots if ``_store`` could have written it, fresh.

    Args:
        entry (Any): What the cache holds under a key.
        axes (int): Transformed axes.

    Returns:
        tuple or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    line, column, serve = entry.get("line"), entry.get("column"), entry.get("serve")
    if type(line) is not int or line not in SLOTS or type(serve) is not bool:
        return None
    if axes == fa.GRID_AXES and (type(column) is not int or column not in SLOTS):
        return None
    try:
        age = datetime.now() - datetime.fromisoformat(entry.get("timestamp", ""))
    # TypeError: not a string, or a time zone. ValueError: not a date.
    except (TypeError, ValueError):
        return None
    fresh = timedelta(0) <= age <= CACHE_LIFETIME
    return (line, column if axes == fa.GRID_AXES else None, serve) if fresh else None


def _store(path: Path, key: str, value: tuple) -> None:
    """Add an entry to the cache file, keeping the others.

    Args:
        path (Path): The cache file.
        key (str): From ``_cache_key``.
        value (tuple): From ``_measure``.
    """
    entries = cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME)
    entries[key] = {
        "line": value[0],
        "column": value[1],
        "serve": value[2],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        write_json_atomically(path, {"version": CACHE_VERSION, "entries": entries})
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)


def _measure_and_store(
    shape: tuple,
    axes: int,
    backend: Any,
    path: Path | None,
    key: str,
    settled: tuple,
    *,
    potential: bool,
) -> tuple:
    """Measure a shape under the lock, cache what it chose, and settle it.

    Args:
        shape (tuple): The field's.
        axes (int): Transformed axes.
        backend (CUPYBackend): Whose cuFFT step is raced.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): From ``_cache_key``.
        settled (tuple): What ``_SETTLED`` holds the choice under.
        potential (bool): Whether the run applies a potential.

    Returns:
        tuple: ``UNTUNED`` for each pass, served, without measuring or
            settling while another process holds the lock.
    """
    if path is None:
        best = _measured(shape, axes, backend, potential=potential)
    else:
        lock = path.with_name(LOCK_NAME)
        if not cpu_tuning._may_measure(lock, LABEL):
            say(
                "Another process is tuning the CUDA passes: this one keeps the "
                "defaults."
            )
            return (UNTUNED, UNTUNED if axes == fa.GRID_AXES else None, True)
        try:
            best = _measured(shape, axes, backend, potential=potential)
            _store(path, key, best)
        finally:
            cpu_tuning._release_lock(lock, LABEL)
    _SETTLED[settled] = best
    return best


def _measured(shape: tuple, axes: int, backend: Any, *, potential: bool) -> tuple:
    """Measure a shape, saying so before and after."""
    name = "x".join(map(str, shape))
    say(f"Tuning the CUDA fused-axis passes for {name}, once for this device...")
    field = cp.zeros(shape, cp.complex64)
    V = cp.zeros(shape, cp.float32) if potential else None
    medium = (V, *TUNE_MEDIUM)
    n = shape[-1]
    line = _fastest(field, n, functools.partial(_time_line, medium=medium))
    column = _fastest(field, shape[-2], _time_column) if axes == fa.GRID_AXES else None
    kernels = None if line is None else fa.kernels(n, line)
    # No slots built: cuFFT steps it, and _usable refuses the entry next process.
    if kernels is None or (axes == fa.GRID_AXES and column is None):
        serve = False
    else:
        # 2D is not raced: two passes against cuFFT's four won 1.6x or more at
        # every length on an RTX 3050 (docs/optimization-log.md, CUDA).
        serve = axes == fa.GRID_AXES or _beats_cufft(field, kernels, backend, medium)
    say(
        f"CUDA passes on {name}: {line} points per thread a line, {column} a "
        f"column; {'they' if serve else 'cuFFT'} step it."
    )
    return line, column, serve


def _fastest(field: Any, n: int, time_pass: Any) -> int | None:
    """Return the slots whose pass is fastest, the first on a tie.

    Args:
        field (cp.ndarray): Zeros of the field's shape, overwritten.
        n (int): The length the pass transforms.
        time_pass (callable): ``_time_line`` or ``_time_column``.

    Returns:
        int or None: One of ``SLOTS`` whose kernels fit the device; None
            where none fit or built.
    """
    built = [(e, fa.kernels(n, e)) for e in SLOTS if 1 < n // e]
    built = [(e, k) for e, k in built if k is not None]
    if not built:
        return None
    best = dict.fromkeys((e for e, _ in built), math.inf)
    for r in range(TUNE_ROUNDS):
        for e, kernels in built if r % 2 == 0 else built[::-1]:
            best[e] = min(best[e], time_pass(kernels, field))
    return min(best, key=best.__getitem__)


def _time_line(kernels: fa.FusedAxisKernels, field: Any, *, medium: tuple) -> float:
    """Return the seconds ``TUNE_PASSES`` 1D steady passes take on the field."""
    return _timed(_line_step(kernels, field, medium))


def _time_column(kernels: fa.FusedAxisKernels, field: Any) -> float:
    """Return the seconds ``TUNE_PASSES`` column passes take on the field."""
    rows = cp.ones(kernels.n, cp.complex64)
    cols = cp.ones(field.shape[-1], cp.complex64)
    return _timed(functools.partial(kernels.col_pass, field, rows, cols))


def _line_step(kernels: fa.FusedAxisKernels, field: Any, medium: tuple) -> Any:
    """Return a steady 1D step in the line pass, as run_segment launches it."""
    P = cp.ones(kernels.n, cp.complex64)
    V, *rest = medium
    flat = (None if V is None else V.reshape(-1), *rest)
    return functools.partial(
        kernels.line_pass,
        field,
        field,
        P,
        flat,
        inv=True,
        dz=TUNE_DZ,
        fwd_last=True,
    )


def _beats_cufft(
    field: Any, kernels: fa.FusedAxisKernels, backend: Any, medium: tuple
) -> bool:
    """Whether a batch of lines steps faster in the line pass than on cuFFT's path.

    cuFFT's step is the solver's for a batch of lines (``_cufft_step``). Each
    side is replayed from one graph, in alternating order over
    ``TUNE_ROUNDS``, and keeps its best.
    """
    plan = backend.build_fft(field.shape, (-1,), np.complex64)[0]
    P = cp.ones(kernels.n, cp.complex64)
    sides = (
        _line_step(kernels, field, medium),
        functools.partial(_cufft_step, field, P, plan, backend.kernels, medium),
    )
    best = [math.inf, math.inf]
    for r in range(TUNE_ROUNDS):
        for side in (0, 1) if r % 2 == 0 else (1, 0):
            best[side] = min(best[side], _timed(sides[side]))
    return best[0] < best[1]


def _cufft_step(field: Any, P: Any, plan: Any, cuda: Any, medium: tuple) -> None:
    """Step a batch of lines as the solver does on cuFFT's path.

    The forward transform, the propagator, the inverse, the nonlinear step
    (``NLSE._linear``, ``CUDAKernels.square_mod_nl_prop`` or its ``_v`` twin).
    """
    V, *rest = medium
    cuda.linear_step(field, P, plan, unnorm_ifft=True)
    if V is None:
        cuda.square_mod_nl_prop(field, TUNE_DZ, *rest)
    else:
        cuda.square_mod_nl_prop_v(field, V, TUNE_DZ, *rest)


def _timed(step: Any) -> float:
    """Return the seconds ``TUNE_PASSES`` replays of a one-step graph take.

    One step a graph, as ``CUPYBackend.execute_loop`` replays it: a graph's
    launch costs more the more kernels it holds, and that is part of a step.
    """
    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    with stream:
        step()
        stream.begin_capture()
        step()
        graph = stream.end_capture()
        for _ in range(WARMUP_PASSES):
            graph.launch(stream)
        start.record(stream)
        for _ in range(TUNE_PASSES):
            graph.launch(stream)
        stop.record(stream)
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / MS_PER_S
