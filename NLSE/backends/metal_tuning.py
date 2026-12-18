"""Measure, once per device and grid, the Metal step's fastest settings.

A grid is ``(ny, nx)`` for a plane, ``(1, nx)`` for a line, ``(ny, nx, nz)``
for a volume: the context's, measured at batch 1.

VkFFT's ``coalescedMemory`` decides how its Metal kernels read memory, and the
fastest differs by grid: 32 B at 1024x1024, 16 B at 2048x2048 and 8 B at
4096x4096 on an M3 Max, where its own 64 B cost 0.35 ms a step at 2048x2048
(docs/optimization-log.md, "The tuner's batch"). So it is measured, on MLX's
command buffer as a segment runs, a lone plane on its convolution where the
setting lets VkFFT make one, and kept in ``metal_tuning.json`` in the cache
directory for ``tuning_cache.CACHE_LIFETIME``, under the lock and with the
helpers of ``tuning_cache``. ``NLSE_FORCE_TUNING=1`` measures again.
"""

import ctypes
import math
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from .. import _native
from ..kernels.metal_step import (
    MetalStep,
    device_name,
    new_serial,
    raise_failed_runs,
    run_params,
    vkfft_version,
    working_set_bytes,
)
from ..utils import CACHE_DIR_ENV, get_metal_tuning_cache_path, say
from . import tuning_cache

# Bytes of VkFFT's coalescedMemory measured: its own 64 and below, the
# fastest of each grid among them.
COALESCED_BYTES = (8, 16, 32, 64)
# coalescedMemory that leaves VkFFT's own choice; used, uncached, where all fail.
VKFFT_DEFAULT = 0
# 3: measured on MLX's command buffer, without the queue depth of 2's own queue;
# 4: on a lone plane's convolution where the setting lets it run; 5: the step by
# increment, out of place, its nonlinear pass reading the increment too.
CACHE_VERSION = "5"
CACHE_NAME = "Metal tuning"
LOCK_NAME = "metal_tuning.lock"
LABEL = "Metal"
# Steps run before and while timing a candidate, and passes over all of them,
# the second in reverse order so a drifting load favours none.
WARMUP_STEPS = 2
TUNE_STEPS = 20
TUNE_PASSES = 2
# Share of the device's recommendedMaxWorkingSetSize the contexts not in use
# may hold, a memory policy: a dropped one costs a rebuild, 3 to 9 ms at 1024²
# to 4096², and the rest is left to the arrays of the solver, MLX and the user.
# 1/8 is 4.7 GiB on a 40 GB M3 Max (six 4096² Yoshida contexts of 768 MiB).
CONTEXT_SHARE = 8


class Setting(NamedTuple):
    """What a grid's context is made with."""

    coalesced_bytes: int


# Where nothing is measured: VkFFT's own.
UNTUNED = Setting(VKFFT_DEFAULT)

# Settings chosen in this process, by cache directory and ``_cache_key``:
# measured, even uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}


# The contexts kept, by thread, batch size, kind (a radial line's or not) and grid, the least recently used
# first, and their lock. One a thread: a context's last run is an MLX array, which
# MLX evaluates only in the thread that made it, and the next fill waits for it.
_contexts: OrderedDict = OrderedDict()
_contexts_lock = threading.Lock()


def tuned_step(grid: tuple, batch: int = 1, *, hankel: bool = False) -> MetalStep:
    """Return the grid's context, made with its measured setting, kept while it fits.

    Args:
        grid (tuple): The context grid, as MetalStep takes it.
        batch (int, optional): Fields a run propagates together.
        hankel (bool, optional): A radial line's context, which has no VkFFT
            setting to measure.

    Returns:
        MetalStep: Shared by every run on this grid and batch size in this
        thread while it is kept.
    """
    key = (threading.get_ident(), batch, hankel, *grid)
    with _contexts_lock:
        step = _contexts.pop(key, None)
        if step is None and hankel:
            step = MetalStep(grid, batch=batch, hankel=True)
        elif step is None:
            step = MetalStep(grid, *setting(grid), batch)
        _contexts[key] = step
        _drop_over_budget()
    return step


def _name(grid: tuple) -> str:
    """Return a grid as the cache and the messages write it: ``64x64x32``."""
    return "x".join(map(str, grid))


def trim_contexts() -> None:
    """Drop the least recent contexts while those kept exceed the budget.

    Called after a run as well, since a run's buffers are made on first use.
    """
    with _contexts_lock:
        _drop_over_budget()


def forget_contexts() -> None:
    """Drop every context kept; one still in use is freed once its user is done."""
    with _contexts_lock:
        _contexts.clear()


def _drop_over_budget() -> None:
    """Drop references, least recent first, never the last used; the lock held.

    A context is never closed here: a thread still running on it holds its
    own reference, and the context is freed with the last one.
    """
    budget = working_set_bytes() // CONTEXT_SHARE
    while (
        len(_contexts) > 1
        and sum(step.context_bytes() for step in _contexts.values()) > budget
    ):
        _contexts.popitem(last=False)


def setting(grid: tuple) -> Setting:
    """Return the grid's fastest setting, cached or measured.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.

    Returns:
        Setting: ``UNTUNED`` while another process measures it, or where every
            candidate failed, which is not cached.
    """
    path = tuning_cache.cache_path(get_metal_tuning_cache_path, LABEL)
    key = _cache_key(grid)
    settled = (os.environ.get(CACHE_DIR_ENV), key)
    if settled in _SETTLED:
        return _SETTLED[settled]
    cached = (
        None
        if tuning_cache.forced_tuning() or path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    usable = _usable(cached)
    chosen = _measure_and_store(grid, path, key) if usable is None else usable
    if chosen != UNTUNED:  # kept defaults are not a choice: asked again next time
        _SETTLED[settled] = chosen
    return chosen


def _cache_key(grid: tuple) -> str:
    """Return what an entry is a statement about: device, grid and VkFFT."""
    return f"{device_name()} {_name(grid)} VkFFT {vkfft_version()}"


def _usable(entry: Any) -> Setting | None:
    """Return a cached entry's setting if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.

    Returns:
        Setting or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    coalesced = entry.get("coalesced_bytes")
    if type(coalesced) is not int or coalesced not in COALESCED_BYTES:
        return None
    return Setting(coalesced) if tuning_cache.fresh(entry) else None


def _entry(value: Setting) -> dict:
    """Return the cache entry of a measured setting, stamped now.

    Args:
        value (Setting): From ``_measure``.

    Returns:
        dict: ``coalesced_bytes`` and ``timestamp``.
    """
    return {
        "coalesced_bytes": value.coalesced_bytes,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _measure_and_store(grid: tuple, path: Path | None, key: str) -> Setting:
    """Measure a grid under the lock, and cache what it chose.

    Args:
        grid (tuple): ``(ny, nx)`` or ``(ny, nx, nz)``.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): From ``_cache_key``.

    Returns:
        Setting: ``UNTUNED`` without measuring while another process holds the lock:
            shortcut, this process keeps it for the grid's context. ``UNTUNED``
            too, uncached, where every candidate failed.
    """
    if path is None:
        best = _measured(grid)
        return UNTUNED if best is None else best
    with tuning_cache.measuring(path.with_name(LOCK_NAME), LABEL) as held:
        if not held:
            say(
                "Another process is tuning the Metal step: this one keeps the defaults."
            )
            return UNTUNED
        best = _measured(grid)
        if best is not None:  # every candidate failed: measured again next time
            added = {key: _entry(best)}
            tuning_cache.store(path, added, CACHE_VERSION, CACHE_NAME, LABEL)
    return UNTUNED if best is None else best


def _measured(grid: tuple) -> Setting | None:
    """Measure a grid, saying so before and after; None if every candidate failed."""
    say(f"Tuning the Metal step for {_name(grid)}, once for this device...")
    best = _measure(grid)
    if best is None:
        say(f"Metal step on {_name(grid)}: every candidate failed, the defaults kept.")
    else:
        say(
            f"Metal step on {_name(grid)}: VkFFT coalescedMemory"
            f" {best.coalesced_bytes} B."
        )
    return best


def _measure(grid: tuple) -> Setting | None:
    """Return the fastest of ``COALESCED_BYTES``, best of ``TUNE_PASSES`` each.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.

    Returns:
        Setting or None:
            The smaller value on a tie; None if every ``coalescedMemory`` failed.
    """
    return _fastest(grid, [Setting(c) for c in COALESCED_BYTES])


def _fastest(grid: tuple, candidates: list) -> Setting | None:
    """Return the fastest of ``candidates``, the first on a tie; None if all fail.

    Raises:
        DeviceError: If a native run this thread issued before failed: checked
            first, so its failure is never taken for a candidate's.
    """
    raise_failed_runs(_native.load_mlx_extension())
    best = dict.fromkeys(candidates, math.inf)
    for p in range(TUNE_PASSES):
        order = candidates if p % 2 == 0 else candidates[::-1]
        for candidate in order:
            seconds = _time_candidate(grid, candidate=candidate)
            best[candidate] = min(best[candidate], seconds)
    ran = [c for c in candidates if math.isfinite(best[c])]
    return min(ran, key=best.__getitem__) if ran else None


def _time_candidate(grid: tuple, candidate: Setting) -> float:
    """Return the seconds ``TUNE_STEPS`` steps take, or inf where they fail.

    A Lie step without nonlinearity or potential, whose cost does not depend
    on the setting, on a zeroed MLX field, run as a segment's: one primitive of
    ``_nlse_mlx`` in MLX's command buffer, on the context's own propagator of
    ones. A refusal raises when the run is issued, a Metal failure when it is
    evaluated or checked (``failed_runs``).

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.
        candidate (Setting): What the context is made with.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    import mlx.core as mx  # the MLX backend's alone: imported once it tunes

    extension = _native.load_mlx_extension()
    try:
        step = MetalStep(grid, *candidate)
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    try:
        step.rows()[...] = 1
        step.columns()[...] = 1
        step.offsets()[...] = 0
        # alive while the runs copy them; one serial, as the rows stay put
        serial = new_serial()
        warmup = run_params(WARMUP_STEPS, after=(1.0,), serial=serial)
        timed = run_params(TUNE_STEPS, after=(1.0,), serial=serial)
        field = mx.zeros((1, *grid), mx.complex64)
        # each run holds the field's only reference: MLX donates its buffer
        (field,) = extension.run(field, step.handle, ctypes.addressof(warmup), [], [])
        mx.eval(field)
        start = time.perf_counter()
        (field,) = extension.run(field, step.handle, ctypes.addressof(timed), [], [])
        mx.eval(field)
        seconds = time.perf_counter() - start
        failure = extension.failed_runs()  # a failed buffer's time is not the step's
        if failure:
            raise RuntimeError(f"a command buffer failed: {failure}")
        return seconds
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    finally:
        step.close()
