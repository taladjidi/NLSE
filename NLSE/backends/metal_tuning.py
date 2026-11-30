"""Measure, once per device and grid, the Metal step's fastest settings.

A grid is ``(ny, nx)`` for a plane, ``(1, nx)`` for a line, ``(ny, nx, nz)``
for a volume: the context's, measured at batch 1.

VkFFT's ``coalescedMemory`` decides how its Metal kernels read memory, and the
fastest differs by grid: 32 B at 1024x1024, 16 B at 2048x2048 and 8 B at
4096x4096 on an M3 Max, where its own 64 B cost 0.35 ms a step at 2048x2048
(metal_proto/results/sweep_coalesced_run1.txt). The command buffers kept in
flight are measured after it, at that setting.
So they are measured, kept in ``metal_tuning.json`` in the cache directory for
``CACHE_LIFETIME``, under the lock and with the helpers of ``cpu_tuning``.
``NLSE_FORCE_TUNING=1`` measures again.
"""

import math
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

from ..kernels.metal_step import (
    METAL_QUEUE_DEPTH,
    MetalStep,
    device_name,
    run_params,
    vkfft_version,
    working_set_bytes,
)
from ..utils import get_metal_tuning_cache_path, say, write_json_atomically
from . import cpu_tuning

# Bytes of VkFFT's coalescedMemory measured: its own 64 and below, the
# fastest of each grid among them (metal_proto/results/sweep_coalesced_run1.txt).
COALESCED_BYTES = (8, 16, 32, 64)
# coalescedMemory that leaves VkFFT's own choice; used, uncached, where all fail.
VKFFT_DEFAULT = 0
# Command buffers in flight measured, up to Metal's own default (S1 timed 8 to
# 1024 within 4% at 256² to 2048²: docs/optimization-log.md, "The Metal step").
QUEUE_DEPTHS = (2, 4, 8, 16, 32, METAL_QUEUE_DEPTH)
CACHE_VERSION = "2"
CACHE_NAME = "Metal tuning"
CACHE_LIFETIME = cpu_tuning.CACHE_LIFETIME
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
    queue_depth: int


# Where nothing is measured: VkFFT's own and Metal's own.
UNTUNED = Setting(VKFFT_DEFAULT, METAL_QUEUE_DEPTH)


# The contexts kept, by batch size and grid, the least recently used first,
# and their lock.
_contexts: OrderedDict = OrderedDict()
_contexts_lock = threading.Lock()


def tuned_step(ny: int, nx: int, batch: int = 1, nz: int = 1) -> MetalStep:
    """Return the grid's context, made with its measured setting, kept while it fits.

    Args:
        ny (int): Grid; 1 for a line.
        nx (int): Grid.
        batch (int, optional): Fields a run propagates together.
        nz (int, optional): A volume's third, contiguous axis; 1 for a plane or a line.

    Returns:
        MetalStep: Shared by every run on this grid and batch size while it is kept.
    """
    # a plane is ny x nx, as the cache has always named it
    grid = (ny, nx) if nz == 1 else (ny, nx, nz)
    with _contexts_lock:
        step = _contexts.pop((batch, *grid), None)
        if step is None:
            step = _new_step(grid, setting(*grid), batch)
        _contexts[(batch, *grid)] = step
        _drop_over_budget()
    return step


def _new_step(grid: tuple, chosen: Setting, batch: int = 1) -> MetalStep:
    """Return a new context on ``grid``, ``(ny, nx)`` or ``(ny, nx, nz)``."""
    # positional, as a test standing in for MetalStep takes them
    return MetalStep(*grid[:2], *chosen, batch, math.prod(grid[2:]))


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


def setting(*grid: int) -> Setting:
    """Return the grid's fastest setting, cached or measured.

    Args:
        *grid (int): ``ny, nx`` or ``ny, nx, nz``.

    Returns:
        Setting: ``UNTUNED`` while another process measures it, or where every
            candidate failed, which is not cached.
    """
    force = os.environ.get("NLSE_FORCE_TUNING", "0") == "1"
    path = _cache_path()
    key = _cache_key(grid)
    cached = (
        None
        if force or path is None
        else cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    usable = _usable(cached)
    return _measure_and_store(grid, path, key) if usable is None else usable


def _cache_key(grid: tuple) -> str:
    """Return what an entry is a statement about: device, grid and VkFFT."""
    return f"{device_name()} {_name(grid)} VkFFT {vkfft_version()}"


def _cache_path() -> Path | None:
    """Return the cache file's path, or None after a warning where it cannot be made."""
    try:
        return get_metal_tuning_cache_path()
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)
        return None


def _usable(entry: Any) -> Setting | None:
    """Return a cached entry's setting if ``_store`` could have written it, fresh.

    Args:
        entry (Any): What the cache holds under a key.

    Returns:
        Setting or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    coalesced, depth = entry.get("coalesced_bytes"), entry.get("queue_depth")
    if type(coalesced) is not int or coalesced not in COALESCED_BYTES:
        return None
    if type(depth) is not int or depth not in QUEUE_DEPTHS:
        return None
    try:
        age = datetime.now() - datetime.fromisoformat(entry.get("timestamp", ""))
    # TypeError: not a string, or a time zone. ValueError: not a date.
    except (TypeError, ValueError):
        return None
    fresh = timedelta(0) <= age <= CACHE_LIFETIME
    return Setting(coalesced, depth) if fresh else None


def _store(path: Path, key: str, value: Setting) -> None:
    """Add an entry to the cache file, keeping the others.

    Args:
        path (Path): The cache file.
        key (str): From ``_cache_key``.
        value (int): From ``_measure``.
    """
    entries = cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME)
    entries[key] = {
        "coalesced_bytes": value.coalesced_bytes,
        "queue_depth": value.queue_depth,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        write_json_atomically(path, {"version": CACHE_VERSION, "entries": entries})
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)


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
    lock = path.with_name(LOCK_NAME)
    if not cpu_tuning._may_measure(lock, LABEL):
        say("Another process is tuning the Metal step: this one keeps the defaults.")
        return UNTUNED
    try:
        best = _measured(grid)
        if best is not None:  # every candidate failed: measured again next time
            _store(path, key, best)
    finally:
        cpu_tuning._release_lock(lock, LABEL)
    return UNTUNED if best is None else best


def _measured(grid: tuple) -> Setting | None:
    """Measure a grid, saying so before and after; None if every candidate failed."""
    say(f"Tuning the Metal step for {_name(grid)}, once for this device...")
    best = _measure(*grid)
    if best is None:
        say(f"Metal step on {_name(grid)}: every candidate failed, the defaults kept.")
    else:
        say(
            f"Metal step on {_name(grid)}: VkFFT coalescedMemory {best.coalesced_bytes}"
            f" B, {best.queue_depth} command buffers in flight."
        )
    return best


def _measure(*grid: int) -> Setting | None:
    """Return the fastest setting, best of ``TUNE_PASSES`` for each candidate.

    ``COALESCED_BYTES`` at the deepest queue first, then ``QUEUE_DEPTHS`` at
    the fastest of them.

    Args:
        *grid (int): ``ny, nx`` or ``ny, nx, nz``.

    Returns:
        Setting or None:
            The smaller value on a tie; None if every ``coalescedMemory`` failed.
    """
    deepest = QUEUE_DEPTHS[-1]
    coalesced = _fastest(grid, [Setting(c, deepest) for c in COALESCED_BYTES])
    if coalesced is None:
        return None
    depths = [Setting(coalesced.coalesced_bytes, d) for d in QUEUE_DEPTHS]
    return _fastest(grid, depths)


def _fastest(grid: tuple, candidates: list) -> Setting | None:
    """Return the fastest of ``candidates``, the first on a tie; None if all fail."""
    best = dict.fromkeys(candidates, math.inf)
    for p in range(TUNE_PASSES):
        order = candidates if p % 2 == 0 else candidates[::-1]
        for candidate in order:
            seconds = _time_candidate(*grid, candidate=candidate)
            best[candidate] = min(best[candidate], seconds)
    ran = [c for c in candidates if math.isfinite(best[c])]
    return min(ran, key=best.__getitem__) if ran else None


def _time_candidate(*grid: int, candidate: Setting) -> float:
    """Return the seconds ``TUNE_STEPS`` steps take, or inf where they fail.

    A Lie step without nonlinearity or potential, whose cost does not depend
    on the setting.

    Args:
        *grid (int): ``ny, nx`` or ``ny, nx, nz``.
        candidate (Setting): What the context is made with.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    try:
        step = _new_step(grid, candidate)
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    try:
        step.rows()[...] = 1
        step.columns()[...] = 1
        step.run(run_params(WARMUP_STEPS, after=(1.0,)))
        start = time.perf_counter()
        step.run(run_params(TUNE_STEPS, after=(1.0,)))
        return time.perf_counter() - start
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    finally:
        step.close()
