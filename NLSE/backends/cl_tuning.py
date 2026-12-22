"""Measure, once per device and field shape, the OpenCL fused-axis passes' shapes.

``kernels/fused_axis.PassShape`` is what a pass can be built with: the points
a thread holds, the columns a col_pass group takes, whether a line's real and
imaginary parts cross local memory at once or in turn, and its padding. No one
of them is fastest everywhere: on an M3 Max a 4096 grid's lines ran in 1.5 ms
in turn against 2.9 at once, a 1024 grid's fastest at once
(``docs/optimization-log.md``, OpenCL). So they are measured, and the winners
raced against VkFFT's step: the faster serves the shape. The choice is kept in
``cl_tuning.json`` in the cache directory for ``tuning_cache.CACHE_LIFETIME``,
under the lock and with the helpers of ``tuning_cache``.
``NLSE_FORCE_TUNING=1`` measures again.
"""

import dataclasses
import functools
import itertools
import math
import os
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyopencl as cl

from ..kernels import cl_fused_axis
from ..kernels.fused_axis import GRID_AXES, KerrMedium, PassShape
from ..utils import CACHE_DIR_ENV, get_cl_tuning_cache_path, say
from . import fused_axis, tuning_cache
from .backend import Splitting

# Candidates: points per thread, columns per col_pass group, float planes, and
# the padding's shift (0 for none).
SLOTS = (16, 8, 4, 2)
TILES = (8, 4, 2, 1)
PLANES = (2, 1)
PAD_SHIFTS = (0, 4)
# Bumped whenever a cached entry stops meaning what it meant.
CACHE_VERSION = "1"
CACHE_NAME = "OpenCL tuning"
LOCK_NAME = "cl_tuning.lock"
LABEL = "OpenCL"
# Launches before and while timing a candidate, and rounds over all of them,
# every other one in reverse order so a drifting load favours none.
WARMUP_STEPS = 2
TUNE_STEPS = 20
TUNE_ROUNDS = 2
# The last race, against VkFFT's step: seconds a timing lasts at least, as a GPU
# just woken runs a line's step in 45 us and a busy one in 27 (M3 Max), and the
# share of VkFFT's time the passes must stay under, past the rounds' noise.
FINAL_SECONDS = 0.1
FINAL_SHARE = 0.95
# What the timed passes apply: the cost does not depend on the values.
TUNE_DZ = 1.0  # m
TUNE_MEDIUM = (0.0, 1.0, 1.0)  # (alpha, g, Isat)

# Choices settled in this process, by cache directory and key: measured, even
# uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}


@dataclasses.dataclass(frozen=True)
class Choice:
    """The passes' fastest shapes: no line's where VkFFT's step won or none built."""

    line: PassShape | None
    column: PassShape | None  # None for a batch of lines too


VKFFT = Choice(None, None)


def choice(shape: tuple, axes: int, device: Any, *, potential: bool) -> Choice | None:
    """Return a field's fastest passes, where they beat VkFFT's step.

    Args:
        shape (tuple): The field's, its last ``axes`` (1 or 2) transformed.
        axes (int): Transformed axes.
        device (OpenCLFusedAxis): Whose passes are timed.
        potential (bool): Whether the run applies a potential.

    Returns:
        Choice or None: None while another process measures: VkFFT steps then.
    """
    key = _cache_key(device.backend.queue.device, shape, axes, potential=potential)
    settled = (os.environ.get(CACHE_DIR_ENV), key)
    if settled in _SETTLED:
        return _SETTLED[settled]
    path = tuning_cache.cache_path(get_cl_tuning_cache_path, LABEL)
    cached = (
        None
        if tuning_cache.forced_tuning() or path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    best = _usable(cached, shape, axes, device.backend.queue.device)
    if best is None:
        measure = functools.partial(_measured, shape, axes, device, potential=potential)
        try:
            best = _measure_and_store(measure, path, key)
        except device.errors:
            _SETTLED[settled] = VKFFT  # this process does not measure again
            raise
    if best is not None:
        _SETTLED[settled] = best
    return best


def _cache_key(device: cl.Device, shape: tuple, axes: int, *, potential: bool) -> str:
    """Return what an entry is a statement about: device, driver, shape and axes.

    The axes tell a plane of lines from a batch of lines of the same shape;
    " V" a run with a potential, which reads it every step.
    """
    medium = " V" if potential else ""
    return (
        f"{device.platform.name} {device.name} {'x'.join(map(str, shape))} "
        f"{axes}D{medium} driver {device.driver_version}"
    )


def _usable(entry: Any, shape: tuple, axes: int, device: cl.Device) -> Choice | None:
    """Return a cached entry's choice if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.
        shape (tuple): The field's.
        axes (int): Transformed axes.
        device (cl.Device): Whose limits the shapes must be within.

    Returns:
        Choice or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict) or not {"line", "column"} <= entry.keys():
        return None
    if not tuning_cache.fresh(entry):
        return None
    if entry["line"] is None:
        return VKFFT
    line = _shape_of(entry["line"], shape[-1], (1,), device)
    grid = axes == GRID_AXES
    column = _shape_of(entry["column"], shape[-2], TILES, device) if grid else None
    if line is None or (grid and column is None):
        return None
    return Choice(line, column)


def _shape_of(values: Any, n: int, tiles: tuple, device: cl.Device) -> PassShape | None:
    """Return the shape a cached list spells if it is a candidate here, else None."""
    if not isinstance(values, list) or [type(v) for v in values] != [int] * len(
        PassShape._fields
    ):
        return None
    shape = PassShape(*values)
    known = (
        shape.n == n
        and shape.slots in SLOTS
        and shape.tile in tiles
        and shape.planes in PLANES
        and shape.pad_shift in PAD_SHIFTS
    )
    return shape if known and cl_fused_axis.fits(device, shape) else None


def _entry(best: Choice) -> dict:
    """Return the cache entry of a measured choice, stamped now."""
    return {
        "line": best.line and list(best.line),
        "column": best.column and list(best.column),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _measure_and_store(
    measure: Callable[[], Choice], path: Path | None, key: str
) -> Choice | None:
    """Measure under the lock, and cache what was chosen.

    Args:
        measure (Callable[[], Choice]): Measures.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): From ``_cache_key``.

    Returns:
        Choice or None: None without measuring while another process holds the
            lock.
    """
    if path is None:
        return measure()
    with tuning_cache.measuring(path.with_name(LOCK_NAME), LABEL) as held:
        if not held:
            say("Another process is tuning the OpenCL passes: VkFFT steps this run.")
            return None
        best = measure()
        added = {key: _entry(best)}
        tuning_cache.store(path, added, CACHE_VERSION, CACHE_NAME, LABEL)
    return best


def _measured(shape: tuple, axes: int, device: Any, *, potential: bool) -> Choice:
    """Measure a shape, saying so before and after."""
    name = "x".join(map(str, shape))
    say(f"Tuning the OpenCL fused-axis passes for {name}, once for this device...")
    backend = device.backend
    field = backend.allocate_field(shape, np.complex64)
    V = backend.allocate_real_field(shape, np.float32) if potential else None
    grid = axes == GRID_AXES
    part = backend.allocate_field(shape, np.complex64) if grid else None
    medium = KerrMedium(
        None if V is None else V.reshape(-1), np.array([TUNE_MEDIUM], np.float32)
    )
    line = _fastest(
        shape[-1],
        (1,),
        device,
        functools.partial(_line_step, device, field, part, medium),
    )
    column = (
        _fastest(
            shape[-2],
            TILES,
            device,
            functools.partial(_column_step, device, field, part),
        )
        if grid
        else None
    )
    if line is None or (grid and column is None):
        best = VKFFT
    else:
        passes = (device.built(line), column and device.built(column))
        served = Choice(line, column)
        steps = {
            served: _passes_step(device, field, part, medium, *passes),
            VKFFT: _vkfft_step(backend, field, V, axes),
        }
        times = _best_times(steps, backend.queue, FINAL_SECONDS)
        best = served if times[served] < FINAL_SHARE * times[VKFFT] else VKFFT
    say(f"OpenCL passes on {name}: {best}.")
    return best


def _fastest(
    n: int, tiles: tuple, device: Any, step_of: Callable[[Any], Callable]
) -> PassShape | None:
    """Return the fastest shape of a pass of length n, None where none runs.

    The slots, planes and padding together, each at the widest tile that runs,
    then the tile: the padding decides which planes win.

    Args:
        n (int): The length.
        tiles (tuple of int): Tiles to try, widest first.
        device (OpenCLFusedAxis): Whose passes are timed.
        step_of (Callable): Returns the launch to time, of a shape's passes.

    Raises:
        Exception: One of ``device.errors``, the last refusal, where every
            shape that fits was refused.
    """
    widest, refused = {}, []
    for slots, planes, pad in itertools.product(SLOTS, PLANES, PAD_SHIFTS):
        shapes = [PassShape(n, slots, t, planes, pad) for t in tiles]
        widest.update(itertools.islice(_running(shapes, device, step_of, refused), 1))
    if not widest:
        if refused:
            raise refused[-1]  # a failure is not a win for VkFFT
        else:
            return None
    queue = device.backend.queue
    best = _race(widest, queue)
    tiled = [best._replace(tile=t) for t in tiles]
    return _race(dict(_running(tiled, device, step_of, refused)), queue)


def _running(
    shapes: list, device: Any, step_of: Callable[[Any], Callable], refused: list
) -> Iterator[tuple[PassShape, Callable]]:
    """Yield the shapes the device runs, each with its launch, run once.

    A refused shape's error is appended to ``refused``.
    """
    for shape in shapes:
        if cl_fused_axis.fits(device.backend.queue.device, shape):
            step = step_of(device.built(shape))
            try:
                step()
                device.backend.queue.finish()  # a launch's error may show here
            except device.errors as e:
                refused.append(e)
                continue  # refused by this device: not a candidate
            yield shape, step


def _race(steps: dict, queue: cl.CommandQueue) -> Any:
    """Return the key of the fastest step."""
    if len(steps) == 1:
        return next(iter(steps))
    best = _best_times(steps, queue)
    return min(best, key=best.__getitem__)


def _best_times(steps: dict, queue: cl.CommandQueue, seconds: float = 0.0) -> dict:
    """Return each step's seconds a call in its best round.

    Args:
        steps (dict): The calls to time.
        queue (cl.CommandQueue): Where they launch.
        seconds (float): What a timing lasts at least.
    """
    best = dict.fromkeys(steps, math.inf)
    order = list(steps.items())
    for _ in range(TUNE_ROUNDS):
        for key, step in order:
            best[key] = min(best[key], _timed(step, queue, seconds))
        order.reverse()
    return best


def _timed(step: Callable, queue: cl.CommandQueue, seconds: float) -> float:
    """Return the seconds a call takes, its launch included.

    ``TUNE_STEPS`` calls, then, where they were shorter than ``seconds``, enough
    more to last that long: those are timed instead.
    """
    _seconds_of(step, queue, WARMUP_STEPS)
    each = _seconds_of(step, queue, TUNE_STEPS) / TUNE_STEPS
    calls = math.ceil(seconds / each)
    if calls > TUNE_STEPS:
        return _seconds_of(step, queue, calls) / calls
    return each


def _seconds_of(step: Callable, queue: cl.CommandQueue, calls: int) -> float:
    """Return the seconds the queue takes to run a number of calls."""
    start = time.perf_counter()
    for _ in range(calls):
        step()
    queue.finish()
    return time.perf_counter() - start


def _factors(n: int, device: Any) -> Any:
    """Return an increment's factor of length n: its values cost nothing."""
    return device.upload(np.full(n, 1 / n, np.complex64))


def _line_step(
    device: Any, field: Any, part: Any, medium: KerrMedium, line: Any
) -> Callable:
    """Return the launch of a steady step's line pass."""
    P = _factors(line.n, device)
    return functools.partial(
        line.line_pass,
        field,
        field,
        P,
        medium,
        part=part,
        W=None if part is None else P,
        fwd_first=True,
        inv=True,
        dz=TUNE_DZ,
    )


def _column_step(device: Any, field: Any, part: Any, column: Any) -> Callable:
    """Return the launch of a column pass."""
    return functools.partial(column.col_pass, field, part, _factors(column.n, device))


def _passes_step(
    device: Any, field: Any, part: Any, medium: KerrMedium, line: Any, column: Any
) -> Callable:
    """Return a steady step in the passes, as the fused-axis stepper runs it."""
    P = _factors(line.n, device)
    op = P if column is None else (_factors(column.n, device), P, P)
    return functools.partial(
        fused_axis._fused_axis_step,
        line,
        column,
        field,
        part,
        (op,),
        (TUNE_DZ,),
        medium,
    )


def _vkfft_step(backend: Any, field: Any, V: Any, axes: int) -> Callable:
    """Return a steady step as the solver takes it on VkFFT's path."""
    plan = backend.build_fft(field.shape, tuple(range(-axes, 0)), np.complex64)[0]
    increment = backend.allocate_field(field.shape[-axes:], np.complex64)
    return functools.partial(
        backend.kernels.split_step_fused,
        field,
        increment,
        V,
        TUNE_DZ,
        *TUNE_MEDIUM,
        Splitting.LIE,
        plan,
        unnorm_ifft=True,
    )
