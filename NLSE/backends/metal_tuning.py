"""Measure, once per device and grid, the Metal step's fastest transform setting.

VkFFT's ``coalescedMemory`` decides how its Metal kernels read memory, and the
fastest differs by grid: 32 B at 1024x1024, 16 B at 2048x2048 and 8 B at
4096x4096 on an M3 Max, where its own 64 B cost 0.35 ms a step at 2048x2048
(metal_proto/results/sweep_coalesced_run1.txt).
So it is measured, kept in ``metal_tuning.json`` in the cache directory for
``CACHE_LIFETIME``, under the lock and with the helpers of ``cpu_tuning``.
``NLSE_FORCE_TUNING=1`` measures again.
"""

import functools
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..kernels.metal_step import MetalStep, device_name, vkfft_version
from ..utils import get_metal_tuning_cache_path, say, write_json_atomically
from . import cpu_tuning

# Bytes of VkFFT's coalescedMemory measured: its own 64 and below, the
# fastest of each grid among them (metal_proto/results/sweep_coalesced_run1.txt).
COALESCED_BYTES = (8, 16, 32, 64)
# coalescedMemory that leaves VkFFT's own choice; used, uncached, where all fail.
VKFFT_DEFAULT = 0
CACHE_VERSION = "1"
CACHE_NAME = "Metal tuning"
CACHE_LIFETIME = cpu_tuning.CACHE_LIFETIME
LOCK_NAME = "metal_tuning.lock"
LABEL = "Metal"
# Steps run before and while timing a candidate, and passes over all of them,
# the second in reverse order so a drifting load favours none.
WARMUP_STEPS = 2
TUNE_STEPS = 20
TUNE_PASSES = 2
# What a timed run takes: no nonlinearity or potential, whose cost does not
# depend on the transform's setting.
TUNE_RUN = (1.0, 0.0, 0.0, 0.0, 0.0, False)
# Grids whose context stays allocated: a 4096x4096 one holds 201 MB, its
# field's 134 MB and its potential's 67 MB.
STEPS_KEPT = 2


@functools.lru_cache(maxsize=STEPS_KEPT)
def tuned_step(ny: int, nx: int) -> MetalStep:
    """Return the grid's context, made with its measured setting, once per process.

    Parameters
    ----------
    ny, nx : int
        Grid.

    Returns
    -------
    MetalStep
        Shared by every run on this grid.
    """
    return MetalStep(ny, nx, coalesced_bytes(ny, nx))


def coalesced_bytes(ny: int, nx: int) -> int:
    """Return the grid's fastest ``coalescedMemory``, cached or measured.

    Parameters
    ----------
    ny, nx : int
        Grid.

    Returns
    -------
    int
        Bytes; ``VKFFT_DEFAULT`` while another process measures it, or
        where every candidate failed, which is not cached.
    """
    force = os.environ.get("NLSE_FORCE_TUNING", "0") == "1"
    path = _cache_path()
    key = _cache_key(ny, nx)
    cached = (
        None
        if force or path is None
        else cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    usable = _usable(cached)
    return _measure_and_store(ny, nx, path, key) if usable is None else usable


def _cache_key(ny: int, nx: int) -> str:
    """Return what an entry is a statement about: device, grid and VkFFT."""
    return f"{device_name()} {ny}x{nx} VkFFT {vkfft_version()}"


def _cache_path() -> Path | None:
    """Return the cache file's path, or None after a warning where it cannot be made."""
    try:
        return get_metal_tuning_cache_path()
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)
        return None


def _usable(entry: Any) -> int | None:
    """Return a cached entry's setting if ``_store`` could have written it, fresh.

    Parameters
    ----------
    entry : Any
        What the cache holds under a key.

    Returns
    -------
    int or None
        Bytes, or None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    value = entry.get("coalesced_bytes")
    if type(value) is not int or value not in (*COALESCED_BYTES, VKFFT_DEFAULT):
        return None
    try:
        age = datetime.now() - datetime.fromisoformat(entry.get("timestamp", ""))
    # TypeError: not a string, or a time zone. ValueError: not a date.
    except (TypeError, ValueError):
        return None
    return value if timedelta(0) <= age <= CACHE_LIFETIME else None


def _store(path: Path, key: str, value: int) -> None:
    """Add an entry to the cache file, keeping the others.

    Parameters
    ----------
    path : Path
        The cache file.
    key : str
        From ``_cache_key``.
    value : int
        From ``_measure``.
    """
    entries = cpu_tuning._read_entries(path, CACHE_VERSION, CACHE_NAME)
    entries[key] = {
        "coalesced_bytes": value,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        write_json_atomically(path, {"version": CACHE_VERSION, "entries": entries})
    except OSError as e:
        cpu_tuning._warn_unwritable(e, LABEL)


def _measure_and_store(ny: int, nx: int, path: Path | None, key: str) -> int:
    """Measure a grid under the lock, and cache what it chose.

    Parameters
    ----------
    ny, nx : int
        Grid.
    path : Path or None
        The cache file; None where it cannot be made, and nothing is cached.
    key : str
        From ``_cache_key``.

    Returns
    -------
    int
        Bytes. ``VKFFT_DEFAULT`` without measuring while another process holds
        the lock: shortcut, this process keeps it for the grid's context.
        ``VKFFT_DEFAULT`` too, uncached, where every candidate failed.
    """
    if path is None:
        best = _measured(ny, nx)
        return VKFFT_DEFAULT if best is None else best
    lock = path.with_name(LOCK_NAME)
    if not cpu_tuning._may_measure(lock, LABEL):
        say("Another process is tuning the Metal step: this one keeps VkFFT's own.")
        return VKFFT_DEFAULT
    try:
        best = _measured(ny, nx)
        if best is not None:  # every candidate failed: measured again next time
            _store(path, key, best)
    finally:
        cpu_tuning._release_lock(lock, LABEL)
    return VKFFT_DEFAULT if best is None else best


def _measured(ny: int, nx: int) -> int | None:
    """Measure a grid, saying so before and after; None if every candidate failed."""
    say(f"Tuning the Metal step for {ny}x{nx}, once for this device...")
    best = _measure(ny, nx)
    if best is None:
        say(f"Metal step on {ny}x{nx}: every candidate failed, VkFFT's own kept.")
    else:
        say(f"Metal step on {ny}x{nx}: VkFFT coalescedMemory {best} B.")
    return best


def _measure(ny: int, nx: int) -> int | None:
    """Return the fastest of ``COALESCED_BYTES``, best of ``TUNE_PASSES`` each.

    Parameters
    ----------
    ny, nx : int
        Grid.

    Returns
    -------
    int
        Bytes, the smaller on a tie; None if every one failed.
    """
    best = dict.fromkeys(COALESCED_BYTES, math.inf)
    for p in range(TUNE_PASSES):
        order = COALESCED_BYTES if p % 2 == 0 else COALESCED_BYTES[::-1]
        for coalesced in order:
            best[coalesced] = min(best[coalesced], _time_candidate(ny, nx, coalesced))
    ran = [c for c in COALESCED_BYTES if math.isfinite(best[c])]
    return min(ran, key=best.__getitem__) if ran else None


def _time_candidate(ny: int, nx: int, coalesced: int) -> float:
    """Return the seconds ``TUNE_STEPS`` steps take, or inf where they fail.

    Parameters
    ----------
    ny, nx : int
        Grid.
    coalesced : int
        Bytes of ``coalescedMemory``.

    Returns
    -------
    float
        Seconds, after ``WARMUP_STEPS``.
    """
    try:
        step = MetalStep(ny, nx, coalesced)
    except RuntimeError as e:
        say(f"Metal step on {ny}x{nx}: coalescedMemory {coalesced} B fails ({e}).")
        return math.inf
    try:
        step.rows[...] = 1
        step.columns[...] = 1
        step.run(WARMUP_STEPS, *TUNE_RUN)
        start = time.perf_counter()
        step.run(TUNE_STEPS, *TUNE_RUN)
        return time.perf_counter() - start
    except RuntimeError as e:
        say(f"Metal step on {ny}x{nx}: coalescedMemory {coalesced} B fails ({e}).")
        return math.inf
    finally:
        step.close()
