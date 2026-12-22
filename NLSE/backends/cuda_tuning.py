"""Measure, once per device and field shape, the fused-axis passes' fastest slots.

A thread of ``kernels/shared_source/fused_axis.h`` holds a few points of its
line. Few lines leave most of the GPU idle, and many threads per line, each
holding 2 to 4 points, finish a line soonest; many lines fill it, and 8 to 16
points per thread do the least work per point. Where the two meet differs by
length and device: on an RTX 3050 one line of 256 is fastest at 2 points and
of 4096 at 8, 4096 lines of 1024 at 8 (``docs/optimization-log.md``, CUDA).
So they are measured, and so are the columns a col_pass block takes at the
column's slots: on an RTX 3050 a 1024 grid's columns ran in 118 us two to a
block, 134 four, a 2048 grid's in 585 us four, 674 two. A batch of a few
long lines can also run faster on cuFFT's path: on an RTX 3050 one line of
4096 took 11.2 us a step against cuFFT's 10.3, eight lines 11.5 against
12.5. So for a batch of lines the tuned step is also raced against cuFFT's,
each replayed from a CUDA graph as the solver replays it, and the faster one
serves the shape. The choice is kept in ``cuda_tuning.json`` in the cache
directory for
``tuning_cache.CACHE_LIFETIME``, under the lock and with the helpers of
``tuning_cache``.
``NLSE_FORCE_TUNING=1`` measures again.
"""

import functools
import math
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cupy as cp

from ..kernels import cupy_fused_axis as fa
from ..kernels.fused_axis import GRID_AXES, PassShape, Stepped
from ..utils import CACHE_DIR_ENV, get_cuda_tuning_cache_path, say
from . import tuning_cache
from .cupy_backend import _captured
from .steady_step import TUNE_DZ, TUNE_MEDIUM, SteadyStep

# Points per thread the kernels are built with, the candidates measured.
SLOTS = (16, 8, 4, 2)
# What a pass runs with while another process measures, uncached: any of
# SLOTS gives the same field, only slower or faster, and so does either path.
UNTUNED = 8
# Bumped whenever a cached entry stops meaning what it meant: "3" times the
# complex64 step by increment (NLSE._steps_by_increment); "4" the passes' source
# moved to shared_source/fused_axis.h.
CACHE_VERSION = "4"
CACHE_NAME = "CUDA tuning"
LOCK_NAME = "cuda_tuning.lock"
LABEL = "CUDA"
# Passes run before and while timing a candidate, and rounds over all of
# them, every other one in reverse order so a drifting load favours none.
WARMUP_PASSES = 2
TUNE_PASSES = 20
TUNE_ROUNDS = 2
MS_PER_S = 1e3  # CUDA events time in milliseconds

# Shapes settled in this process, by cache directory, device, shape, axes,
# whether the run has a potential, and what the passes step:
# measured, even uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}


def slots(
    shape: tuple,
    axes: int,
    device: Any,
    *,
    potential: bool = False,
    stepped: Stepped = Stepped.FIELD,
) -> tuple:
    """Return the fastest points per thread of a field's passes, and which path wins.

    Args:
        shape (tuple): The field's, its last ``axes`` (1 or 2) transformed.
        axes (int): Transformed axes.
        device (CuPyFusedAxis): Whose passes are timed, a batch of lines' raced
            against its backend's cuFFT step.
        potential (bool): Whether the run applies a potential.
        stepped (Stepped): What the passes step.

    Returns:
        tuple: ``(line slots, column slots or None, column tile or None,
            serve)``, ``serve`` False where cuFFT's path stepped a batch of
            lines faster.
    """
    settled = (
        os.environ.get(CACHE_DIR_ENV),
        cp.cuda.Device().id,
        tuple(shape),
        axes,
        potential,
        stepped,
    )
    if settled in _SETTLED:
        return _SETTLED[settled]
    path = tuning_cache.cache_path(get_cuda_tuning_cache_path, LABEL)
    kind = {"potential": potential, "stepped": stepped}
    key = _cache_key(shape, axes, **kind)
    cached = (
        None
        if tuning_cache.forced_tuning() or path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    usable = _usable(cached, shape, axes)
    if usable is None:
        return _measure_and_store(shape, axes, device, path, key, settled, **kind)
    _SETTLED[settled] = usable
    return usable


def _cache_key(shape: tuple, axes: int, *, potential: bool, stepped: Stepped) -> str:
    """Return what an entry is a statement about: device, shape, axes and CUDA.

    The axes tell a plane of lines from a batch of lines of the same shape;
    " V" a run with a potential, which reads it every step; ``stepped`` the passes.
    """
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = device["name"].decode()
    runtime = cp.cuda.runtime.runtimeGetVersion()
    medium = (" V" if potential else "") + stepped.value
    return f"{name} {'x'.join(map(str, shape))} {axes}D{medium} CUDA {runtime}"


def _usable(entry: Any, shape: tuple, axes: int) -> tuple | None:
    """Return a cached entry's slots if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.
        shape (tuple): The field's.
        axes (int): Transformed axes.

    Returns:
        tuple or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    line, column, serve = entry.get("line"), entry.get("column"), entry.get("serve")
    tile = entry.get("tile")
    if type(line) is not int or line not in SLOTS or type(serve) is not bool:
        return None
    grid = axes == GRID_AXES
    if grid and (type(column) is not int or column not in SLOTS):
        return None
    # A tile that no longer fits this device's limits is measured over.
    if grid and (
        type(tile) is not int or tile not in fa.column_tiles(shape[-2], column)
    ):
        return None
    if not tuning_cache.fresh(entry):
        return None
    return (line, column, tile, serve) if grid else (line, None, None, serve)


def _entry(value: tuple) -> dict:
    """Return the cache entry of a measured choice, stamped now.

    Args:
        value (tuple): ``(line, column, tile, serve)``, from ``_measured``.

    Returns:
        dict: ``line``, ``column``, ``tile``, ``serve`` and ``timestamp``.
    """
    return {
        "line": value[0],
        "column": value[1],
        "tile": value[2],
        "serve": value[3],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _measure_and_store(
    shape: tuple,
    axes: int,
    device: Any,
    path: Path | None,
    key: str,
    settled: tuple,
    *,
    potential: bool,
    stepped: Stepped,
) -> tuple:
    """Measure a shape under the lock, cache what it chose, and settle it.

    Args:
        shape (tuple): The field's.
        axes (int): Transformed axes.
        device (CuPyFusedAxis): Whose passes, and cuFFT step, are timed.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): From ``_cache_key``.
        settled (tuple): What ``_SETTLED`` holds the choice under.
        potential (bool): Whether the run applies a potential.
        stepped (Stepped): What the passes step.

    Returns:
        tuple: ``UNTUNED`` for each pass and the widest tile, served,
            without measuring or settling while another process holds the lock.
    """
    if path is None:
        best = _measured(shape, axes, device, potential=potential, stepped=stepped)
    else:
        with tuning_cache.measuring(path.with_name(LOCK_NAME), LABEL) as held:
            if not held:
                say(
                    "Another process is tuning the CUDA passes: this one keeps the "
                    "defaults."
                )
                return (UNTUNED, UNTUNED if axes == GRID_AXES else None, None, True)
            best = _measured(shape, axes, device, potential=potential, stepped=stepped)
            added = {key: _entry(best)}
            tuning_cache.store(path, added, CACHE_VERSION, CACHE_NAME, LABEL)
    _SETTLED[settled] = best
    return best


def _measured(
    shape: tuple, axes: int, device: Any, *, potential: bool, stepped: Stepped
) -> tuple:
    """Measure a shape, saying so before and after."""
    name = "x".join(map(str, shape))
    say(f"Tuning the CUDA fused-axis passes for {name}, once for this device...")
    steady = SteadyStep(device, shape, axes, potential=potential, stepped=stepped)
    n = shape[-1]
    built = _by_slots(n)
    held = {e: k for e, k in built.items() if fa.fits(PassShape(n, e, stepped.lines))}
    line = _fastest(held, steady.line)
    column = tile = None
    if axes == GRID_AXES:
        column = _fastest(_by_slots(shape[-2]), steady.column)
        tile = (
            None
            if column is None
            else _fastest(_by_tile(shape[-2], column), steady.column)
        )
    kernels = None if line is None else fa.kernels(n, line)
    # No slots built: cuFFT steps it, and _usable refuses the entry next process.
    if kernels is None or (axes == GRID_AXES and tile is None):
        serve = False
    else:
        # 2D is not raced: two passes against cuFFT's four won 1.6x or more at
        # every length on an RTX 3050 (docs/optimization-log.md, CUDA).
        serve = axes == GRID_AXES or _beats_cufft(steady, kernels, device.backend)
    say(
        f"CUDA passes on {name}: {line} points per thread a line, {column} a "
        f"column, {tile} columns a block; {'they' if serve else 'cuFFT'} step it."
    )
    return line, column, tile, serve


def _by_slots(n: int) -> dict:
    """Return the kernels of length n that fit, by ``SLOTS``, widest tile."""
    built = {e: fa.kernels(n, e) for e in SLOTS if 1 < n // e}
    return {e: k for e, k in built.items() if k is not None}


def _by_tile(n: int, slots: int) -> dict:
    """Return the kernels of length n and slots that fit, by tile."""
    built = {t: fa.kernels(n, slots, t) for t in fa.column_tiles(n, slots)}
    return {t: k for t, k in built.items() if k is not None}


def _fastest(built: dict, launch_of: Callable[[Any], Callable]) -> int | None:
    """Return the candidate whose pass is fastest, the first on a tie.

    Args:
        built (dict): Kernels by candidate, from ``_by_slots`` or ``_by_tile``.
        launch_of (Callable): ``SteadyStep.line`` or ``SteadyStep.column``.

    Returns:
        int or None: The fastest key of ``built``; None where it is empty.
    """
    if not built:
        return None
    best = dict.fromkeys(built, math.inf)
    order = [(key, launch_of(kernels)) for key, kernels in built.items()]
    for _ in range(TUNE_ROUNDS):
        for key, launch in order:
            best[key] = min(best[key], _timed(launch))
        order.reverse()
    return min(best, key=best.__getitem__)


def _beats_cufft(steady: SteadyStep, kernels: fa.FusedAxisKernels, cuda: Any) -> bool:
    """Whether a batch of lines steps faster in the line pass than on cuFFT's path.

    Each side is replayed from one graph, in alternating order over
    ``TUNE_ROUNDS``, and keeps its best.

    Args:
        steady (SteadyStep): The step, of a batch of lines.
        kernels (fa.FusedAxisKernels): The lines' passes.
        cuda (CUPYBackend): Whose cuFFT step is raced.
    """
    if steady.stepped is Stepped.FIELD:
        plan = cuda.build_fft(steady.field.shape, (-1,), cp.complex64)[0]
        P = cp.ones(kernels.n, cp.complex64)
        on_cufft = functools.partial(_cufft_step, steady, P, plan, cuda.kernels)
    else:
        on_cufft = steady.pair_on_backend()
    sides = (steady.line(kernels), on_cufft)
    best = [math.inf, math.inf]
    order = [0, 1]
    for _ in range(TUNE_ROUNDS):
        for side in order:
            best[side] = min(best[side], _timed(sides[side]))
        order.reverse()
    return best[0] < best[1]


def _cufft_step(steady: SteadyStep, P: Any, plan: Any, cuda: Any) -> None:
    """Step a batch of lines as the solver does on cuFFT's path.

    The forward transform, the increment, the inverse and the sum, the
    nonlinear step (``NLSE._linear``, ``CUDAKernels.square_mod_nl_prop`` or
    its ``_v`` twin).
    """
    cuda.linear_increment_step(steady.field, P, plan, unnorm_ifft=True)
    if steady.V is None:
        cuda.square_mod_nl_prop(steady.field, TUNE_DZ, *TUNE_MEDIUM)
    else:
        cuda.square_mod_nl_prop_v(steady.field, steady.V, TUNE_DZ, *TUNE_MEDIUM)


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
        graph = _captured(stream, step)
        for _ in range(WARMUP_PASSES):
            graph.launch(stream)
        start.record(stream)
        for _ in range(TUNE_PASSES):
            graph.launch(stream)
        stop.record(stream)
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / MS_PER_S
