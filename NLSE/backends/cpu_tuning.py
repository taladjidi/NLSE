"""Measure, once per machine and grid, whether the CPU step should be blocked.

The blocked step (``NLSE/kernels/cpu_blocked.py``) wins or loses by how its
blocks sit in this processor's caches: on a Ryzen 3 4100 the best block was
256-512 KiB and 1 MiB lost, on an M3 Max 1 MiB was best, and at 1024x1024 it
lost to the unblocked step on the Mac at every block. So neither the block nor
whether to block is a constant, nor whether to pad the column pass's scratch
rows (``PAD_BYTES``), nor the gather's tile (``TILES``), nor which of FFTW's
row plans is fastest in the step, nor how many threads the unblocked step's
2D transforms split over.
All are measured, the first time a grid runs, as the "auto" backend is, and
kept in ``cpu_blocking.json`` in the cache directory, one entry per
processor, grid, dtype, size of the core's pool and FFTW build; the 2D
transforms' count in an entry of its own, keyed alike; the row plan in its
wisdom file
(``cpu_wisdom.row_wisdom``).

``NLSE_CPU_BLOCKING=0`` never blocks and never measures; ``NLSE_FORCE_TUNING=1``
measures again, once per grid in the process, whatever the cache holds. One
process measures at a time, through a lock file beside the cache; the others
take the unblocked step meanwhile rather than time each other's load.
"""

import ctypes
import json
import os
import platform
import re
import socket
import sys
import threading
import time
import warnings
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from ..kernels.cpu import dispatched_isa
from ..kernels.cpu_blocked import PAD_BYTES, TILES, BlockedStep
from ..utils import (
    get_blocking_cache_path,
    machine_identity,
    say,
    write_json_atomically,
)
from . import cpu_fft, cpu_wisdom

# Whether a grid no entry is cached for is measured when it first runs (True),
# or runs unblocked until tune_cpu_step measures it (False). Settable at run
# time: NLSE.backends.cpu_tuning.TUNE_ON_FIRST_RUN = False.
TUNE_ON_FIRST_RUN = True

# Bumped whenever a cached entry stops meaning what it meant; 2: the fastest
# cores' count joined the candidates, so entries measured without it go; 3: an
# entry says whether the column pass's scratch rows are padded; 4: the transforms
# moved from scipy.fft to FFTW, the row plans measured and kept in their
# wisdom file; 5: an entry names the 2D transforms' thread count; 6: the step
# runs in libnlse_cpu on its pool, an entry names the gather's tile, and the key
# the pool's size and FFTW's build.
CACHE_VERSION = "6"

# Age past which an entry is measured again, as the backend benchmark's cache.
CACHE_LIFETIME = timedelta(days=30)

# Bytes of one block, the candidates measured: around the best of the Ryzen
# 3 4100 (256-512 KiB, its L2; 1 MiB 0.58x at 4096^2 complex64) and of the M3
# Max (1 MiB), docs/optimization-log.md, "Three-pass blocked split step".
BLOCK_BYTES = (2**17, 2**18, 2**19, 2**20, 2**21)

# Thread counts measured, as divisors of the usable ones: all, and half, which
# won by 1.17-1.30x on the Ryzen 3 4100, two logical threads sharing one L2
# (same log entry).
THREAD_DIVISORS = (1, 2)

# Where macOS (12 and later) gives the logical CPUs of its fastest cores, level
# 0: 12 of 16 on an M3 Max. Measured as one more count; None elsewhere.
PERFORMANCE_CPUS_SYSCTL = b"hw.perflevel0.logicalcpu"
# The processor's name on macOS ("Apple M3 Max"), and on Linux the line of
# /proc/cpuinfo that holds it on x86 ("AMD Ryzen 3 4100 4-Core Processor").
CPU_NAME_SYSCTL = b"machdep.cpu.brand_string"
CPU_NAME_BYTES = 256  # brand strings are 48 B on x86, 13 on an M3 Max
CPUINFO = Path("/proc/cpuinfo")
CPUINFO_NAME = "model name"

# The 2D transforms' thread counts timed in the unblocked step, as shares of the
# core's pool (cpu_fft.pool_threads, the cap): all, and 3/4, 6 of 8 winning by
# 1.119x in the step at 1024x1024 complex64 on a Ryzen 3 4100 (count_gain.py,
# docs/optimization-log.md, "FFTW 3.3.11"); then the fastest cores' count.
FFT_THREAD_SHARES = ((1, 1), (3, 4))

# Rounds of each candidate, interleaved, and steps per round; the best round
# counts. From an empty cache, FFTW's planning included, 4096x4096 tunes in
# 38-65 s on an M3 Max and 148-168 s on a Ryzen 3 4100 (docs/optimization-log.md).
ROUNDS = 3
STEPS = 4

# Rounds the candidate ranked first then takes against the unblocked step,
# alternating which goes first: the best of ~30 windows against the best of 3
# read 1.13x on a loaded M3 Max (1024x1024 complex128) where blocking loses.
DUEL_ROUNDS = 5

# Fraction the padded scratch, then the blocked step, has to win by: what a
# timing here still says in another process. On an M3 Max the plain 1024x1024
# complex128 step moves from 2.45 to 2.90 ms with what the process ran before,
# and a 1.08x read there was a 10-18% loss in fresh processes.
MARGIN = 0.10

# The measured step: Kerr, lossless, unsaturated, 0.1 rad a step where |A| = 1.
TUNING_DZ = 1.0
TUNING_G = 0.1
TUNING_ALPHA = 0.0
TUNING_ISAT = np.inf

# Phase, in rad, the tuning field and propagator wind through across y and x:
# any phases of modulus 1 keep the field's norm over the steps timed.
TUNING_PHASE_Y = np.pi
TUNING_PHASE_X = 2 * np.pi

MS_PER_S = 1e3

# The lock one tuning process holds, beside the cache, and its age in s past
# which it was left by a process that died: 2.5 times the longest tuning
# measured (4096x4096 complex128 from an empty cache: 168 s on a Ryzen 3 4100).
LOCK_NAME = "cpu_blocking.lock"
LOCK_STALE_AFTER = 420.0

# Seconds before a grid another process was tuning is asked for again: the
# tuning of a 2048x2048 grid, 2.4-4.2 s on an M3 Max. Asking reads the cache
# and the lock, 33 us there.
BUSY_RETRY = 3.0

# Steps settled in this process, by cache directory, grid, dtype and threads;
# 2D transform threads tuned in it, by cache directory, grid, dtype and pool
# size; and when to ask again for the grids another process was tuning
# (time.monotonic).
_SETTLED: dict = {}
_FFT_THREADS: dict = {}
_BUSY_UNTIL: dict = {}


def _forget_settled() -> None:
    """Forget the steps settled, and the grids deferred, in this process."""
    _SETTLED.clear()
    _FFT_THREADS.clear()
    _BUSY_UNTIL.clear()


# A forked child may inherit a step a thread of the parent was inside, its
# lock held for good, and the parent's deadlines to ask again: it settles its own.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_settled)
else:
    pass  # no fork on this platform (Windows), nothing to forget


def available_threads() -> int:
    """Return the threads the blocked step may use.

    Returns
    -------
    int
        The size of the core's pool (``NLSE_CPU_THREADS``, else the CPUs this
        process may run on), which its shares run on.
    """
    return cpu_fft.pool_threads()


@cache
def _performance_threads() -> int | None:
    """Return the logical CPUs of the fastest cores, where the OS says.

    Returns
    -------
    int or None
        ``PERFORMANCE_CPUS_SYSCTL`` on macOS; None on other systems, and where
        the name is missing (macOS 11, one kind of core) or unreadable.
    """
    if sys.platform != "darwin":
        # shortcut: Linux hybrids list theirs in /sys/devices/cpu_core/cpus,
        # not read; read it once one is measured to gain from it.
        return None
    count = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(count))
    try:
        status = ctypes.CDLL(None).sysctlbyname(
            PERFORMANCE_CPUS_SYSCTL, ctypes.byref(count), ctypes.byref(size), None, 0
        )
    except (OSError, AttributeError):  # no libc to open, or no sysctlbyname in it
        return None
    return count.value if status == 0 and count.value > 0 else None


def _thread_counts(threads: int) -> list[int]:
    """Return the blocked step's thread counts measured, ``threads`` first.

    Parameters
    ----------
    threads : int
        From ``available_threads``: no count is more.

    Returns
    -------
    list of int
        Distinct: ``threads`` over each of ``THREAD_DIVISORS``, then the
        fastest cores' count where the OS gives one, each in 1..threads.
    """
    found = [threads // d for d in THREAD_DIVISORS]
    found.append(_performance_threads() or threads)
    return [count for count in dict.fromkeys(found) if 0 < count <= threads]


def _fft_thread_counts(pool: int) -> list[int]:
    """Return the 2D transforms' thread counts timed, the smallest first.

    Parameters
    ----------
    pool : int
        From ``cpu_fft.pool_threads``: no count is more.

    Returns
    -------
    list of int
        Distinct and ascending, so the smaller of two equal times wins:
        ``pool`` times each of ``FFT_THREAD_SHARES``, then the fastest
        cores' count where the OS gives one, each in 1..pool.
    """
    found = [pool * part // whole for part, whole in FFT_THREAD_SHARES]
    found.append(_performance_threads() or pool)
    return sorted({count for count in found if 0 < count <= pool})


def _sysctl_string(name: bytes) -> str | None:
    """Return macOS's string ``name``, None where it is missing or unreadable."""
    buffer = ctypes.create_string_buffer(CPU_NAME_BYTES)
    size = ctypes.c_size_t(CPU_NAME_BYTES)
    try:
        status = ctypes.CDLL(None).sysctlbyname(
            name, buffer, ctypes.byref(size), None, 0
        )
    except (OSError, AttributeError):  # no libc to open, or no sysctlbyname in it
        return None
    return buffer.value.decode(errors="replace") if status == 0 else None


def _cpuinfo_name() -> str | None:
    """Return the processor's name in /proc/cpuinfo, None where no line has it."""
    try:
        lines = CPUINFO.read_text(errors="replace").splitlines()
    except OSError:
        return None
    names = (line.split(":", 1)[1] for line in lines if line.startswith(CPUINFO_NAME))
    return next(names, None)


@cache
def _processor() -> tuple[str, str, str]:
    """Return the machine a timing is a statement about.

    Returns
    -------
    tuple of str
        OS, processor type, and the processor's name as the OS gives it, a
        run of anything but letters, digits and dots one dash
        (``Apple-M3-Max``, ``AMD-Ryzen-3-4100-4-Core-Processor``).
    """
    system, machine = machine_identity()
    if sys.platform == "darwin":
        name = _sysctl_string(CPU_NAME_SYSCTL)
    elif sys.platform.startswith("linux"):
        # shortcut: aarch64 Linux has no model name line, only CPU part numbers;
        # its machines share "unknown" unless platform.processor() names them.
        name = _cpuinfo_name()
    else:
        name = None  # Windows: platform.processor() names it
    name = name or platform.processor() or "unknown"
    return system, machine, re.sub(r"[^A-Za-z0-9.]+", "-", name).strip("-")


def _cache_key(shape: tuple, dtype: np.dtype, threads: int) -> str:
    """Return the entry a grid's measurement is kept under.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``: the pool's size.

    Returns
    -------
    str
        ``system/machine/cpu/NYxNX/dtype/threads/ISA/FFTW version``.
    """
    system, machine, cpu = _processor()
    return (
        f"{system}/{machine}/{cpu}/{shape[0]}x{shape[1]}/{dtype.name}/{threads}"
        f"/{dispatched_isa()}/{cpu_fft.version()}"
    )


def _fft_key(shape: tuple, dtype: np.dtype, pool: int) -> str:
    """Return the entry a grid's 2D transform thread count is kept under.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    pool : int
        From ``cpu_fft.pool_threads``, the cap the count was measured under.

    Returns
    -------
    str
        ``system/machine/cpu/NYxNX/dtype/fft-pool-P/FFTW version``.
    """
    system, machine, cpu = _processor()
    return (
        f"{system}/{machine}/{cpu}/{shape[0]}x{shape[1]}/{dtype.name}"
        f"/fft-pool-{pool}/{cpu_fft.version()}"
    )


def _candidates(shape: tuple, dtype: np.dtype, threads: int) -> list[tuple[int, int]]:
    """Return the ``(rows, threads)`` measured: each block size, each thread count.

    A block too large for every thread to get one is left out.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``: no candidate uses more.

    Returns
    -------
    list of tuple of int
        Distinct candidates, in order of thread count then block size.
    """
    ny, nx = shape
    found = []
    for count in _thread_counts(threads):
        for size in BLOCK_BYTES:
            rows = max(1, size // (ny * dtype.itemsize))
            if rows * count <= min(ny, nx) and (rows, count) not in found:
                found.append((rows, count))
    return found


def _tuning_problem(shape: tuple, dtype: np.dtype) -> tuple:
    """Return a field and a separable propagator to time steps on.

    Unit-modulus phases throughout: the propagator is unitary once the rows
    carry 1/N, so the field keeps its norm however many steps it takes.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    tuple
        ``(field, row_factor, column_factor, propagator)``.
    """
    ny, nx = shape
    along_y = np.exp(1j * np.linspace(0, TUNING_PHASE_Y, ny))
    along_x = np.exp(1j * np.linspace(0, TUNING_PHASE_X, nx))
    field = (along_y[:, None] * along_x[None, :]).astype(dtype)
    row_factor = (along_y / (ny * nx)).astype(dtype)
    column_factor = along_x.astype(dtype)
    propagator = row_factor[:, None] * column_factor[None, :]
    return field, row_factor, column_factor, propagator


def _fft_plans(backend: Any, shape: tuple, dtype: np.dtype, threads: int) -> list:
    """Return the plans of a grid's 2D transforms on ``threads``, planned on first use.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        Threads they split over.

    Returns
    -------
    list
        One ``CPUPlan``, as ``backend.build_fft`` returns it.
    """
    from .cpu import CPUPlan  # cpu imports this module

    return [CPUPlan(backend, shape, (-2, -1), dtype, threads)]


def _unblocked_steps(
    backend: Any, plans: list, field: np.ndarray, propagator: np.ndarray, steps: int
) -> None:
    """Take ``steps`` steps as the solver does where the blocked step declines.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    plans : list
        From ``_fft_plans``.
    field : np.ndarray
        Field, overwritten in place.
    propagator : np.ndarray
        Propagator carrying 1/N, of the field's shape.
    steps : int
        Steps to take.
    """
    kernels = backend.kernels
    # Rebound as every backend's result is; the CPU one returns the field itself.
    for _ in range(steps):
        field = backend.fft(field, plans)
        field = kernels.apply_propagator(field, propagator)
        field = backend.ifft(field, plans, normalize=False)
        field = kernels.square_mod_nl_prop(
            field, TUNING_DZ, TUNING_ALPHA, TUNING_G, TUNING_ISAT
        )


def _blocked_steps(
    step: BlockedStep,
    field: np.ndarray,
    row_factor: np.ndarray,
    column_factor: np.ndarray,
    steps: int,
) -> None:
    """Take ``steps`` blocked steps.

    Parameters
    ----------
    step : BlockedStep
        The candidate.
    field : np.ndarray
        Field, overwritten.
    row_factor : np.ndarray
        ``(NY,)``, carrying 1/N.
    column_factor : np.ndarray
        ``(NX,)``.
    steps : int
        Steps to take.
    """
    nonlinear = (TUNING_DZ, TUNING_ALPHA, TUNING_G, TUNING_ISAT)
    for _ in range(steps):
        step(field, row_factor, column_factor, None, nonlinear)


def _time_per_step(run: Any, arguments: tuple) -> float:
    """Return the seconds one step of ``run`` took, over ``STEPS`` steps.

    Parameters
    ----------
    run : callable
        ``_unblocked_steps`` or ``_blocked_steps``.
    arguments : tuple
        Their arguments but the step count.

    Returns
    -------
    float
        Wall time per step, in s.
    """
    start = time.perf_counter()
    run(*arguments, STEPS)
    return (time.perf_counter() - start) / STEPS


def _fastest(runs: list[tuple[Any, tuple]]) -> int:
    """Return the index of the run with the best of ``ROUNDS`` interleaved rounds.

    Parameters
    ----------
    runs : list of tuple
        ``(run, arguments)`` as ``_time_per_step`` takes them; not empty.

    Returns
    -------
    int
        Index of the fastest.
    """
    best = [float("inf")] * len(runs)
    for _ in range(ROUNDS):
        for i, (run, arguments) in enumerate(runs):
            best[i] = min(best[i], _time_per_step(run, arguments))
    return min(range(len(runs)), key=best.__getitem__)


def _duel(first: tuple[Any, tuple], second: tuple[Any, tuple]) -> tuple[float, float]:
    """Return the best time of each of two runs over ``DUEL_ROUNDS`` rounds.

    Both get as many windows, side by side, and take turns going first: what
    else the machine is doing weighs on both alike.

    Parameters
    ----------
    first : tuple
        ``(run, arguments)`` as ``_time_per_step`` takes them.
    second : tuple
        The other.

    Returns
    -------
    tuple of float
        Best wall time per step of each, in s.
    """
    pair = (first, second)
    best = [float("inf"), float("inf")]
    for i in range(DUEL_ROUNDS):
        for side in (0, 1) if i % 2 == 0 else (1, 0):
            best[side] = min(best[side], _time_per_step(*pair[side]))
    return best[0], best[1]


def _measure(backend: Any, shape: tuple, dtype: np.dtype, threads: int) -> dict:
    """Rank the 2D transforms' threads and the blocks, then duel the two steps.

    The unblocked step is timed on each of ``_fft_thread_counts``; the first
    block is tried on each tile, padded and on other row plans, then against
    the fastest.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``.

    Returns
    -------
    dict
        ``rows``, ``threads``, ``pad_bytes`` and ``tile`` of the step to take,
        all None for the unblocked one; ``fft_threads``, the unblocked step's
        fastest count; ``unblocked_ms`` and ``blocked_ms``, the best per-step
        times of the unblocked and blocked steps; ``timestamp``.
    """
    field, row_factor, column_factor, propagator = _tuning_problem(shape, dtype)
    counts = _fft_thread_counts(cpu_fft.pool_threads())
    plain_runs: list[tuple[Any, tuple]] = [
        (
            _unblocked_steps,
            (backend, _fft_plans(backend, shape, dtype, count), field, propagator),
        )
        for count in counts
    ]
    blocked: list[tuple[Any, tuple]] = [
        (
            _blocked_steps,
            (BlockedStep(shape, dtype, rows, count), field, row_factor, column_factor),
        )
        for rows, count in _candidates(shape, dtype, threads)
    ]
    for run, arguments in [*plain_runs, *blocked]:
        run(*arguments, 1)  # plans, compiles, starts the pools
    fastest = _fastest(plain_runs)
    unblocked, fft_threads = plain_runs[fastest], counts[fastest]
    if not blocked:
        plain = min(_time_per_step(*unblocked) for _ in range(ROUNDS))
        return _entry(None, plain, None, fft_threads)
    first = _fastest_tile(blocked[_fastest(blocked)], shape, dtype)
    first = _padded_if_faster(first, shape, dtype)
    first = _fastest_row_plans(first, shape, dtype)
    plain, best = _duel(unblocked, first)
    wins = best * (1 + MARGIN) < plain
    return _entry(first[1][0] if wins else None, plain, best, fft_threads)


def _fastest_tile(
    first: tuple[Any, tuple], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the candidate on the fastest of ``TILES``.

    Parameters
    ----------
    first : tuple
        ``(_blocked_steps, arguments)`` of the chosen step, on ``TILES[0]``.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    tuple
        ``(_blocked_steps, arguments)`` of the step on the fastest tile.
    """
    step, *problem = first[1]
    runs = [first]
    for tile in TILES:
        if tile != step.tile:
            other = BlockedStep(
                shape, dtype, step.rows, step.threads, step.pad_bytes, step.wisdom, tile
            )
            _blocked_steps(other, *problem, 1)  # touches its scratch
            runs.append((_blocked_steps, (other, *problem)))
        else:
            pass  # the candidate itself
    return runs[_fastest(runs)]


def _padded_if_faster(
    first: tuple[Any, tuple], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the candidate, on padded scratch where that wins by ``MARGIN``.

    Parameters
    ----------
    first : tuple
        ``(_blocked_steps, arguments)`` of the chosen step, unpadded.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    tuple
        ``(_blocked_steps, arguments)`` of the padded step, or ``first``.
    """
    step, *problem = first[1]
    padded = BlockedStep(
        shape, dtype, step.rows, step.threads, PAD_BYTES, step.wisdom, step.tile
    )
    _blocked_steps(padded, *problem, 1)  # touches its scratch
    second = (_blocked_steps, (padded, *problem))
    unpadded_time, padded_time = _duel(first, second)
    return second if padded_time * (1 + MARGIN) < unpadded_time else first


def _fastest_row_plans(
    first: tuple[Any, tuple], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the candidate on the fastest of ``ROW_CANDIDATES`` row plans, kept on disk.

    The others are measured from no wisdom; all are timed in the step, as the
    passes run them: a plan's time on one thread does not rank them.

    Parameters
    ----------
    first : tuple
        ``(_blocked_steps, arguments)`` of the chosen step.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    tuple
        ``(_blocked_steps, arguments)`` of the step on the fastest row plans,
        whose wisdom ``cpu_wisdom.keep_row_wisdom`` has written.
    """
    step, *problem = first[1]
    runs = [first]
    for _ in range(cpu_wisdom.ROW_CANDIDATES - 1):
        wisdom = cpu_wisdom.fresh_row_wisdom(shape, dtype)
        other = BlockedStep(
            shape, dtype, step.rows, step.threads, step.pad_bytes, wisdom, step.tile
        )
        _blocked_steps(other, *problem, 1)  # plans its rows from the wisdom
        runs.append((_blocked_steps, (other, *problem)))
    chosen = runs[_fastest(runs)]
    cpu_wisdom.keep_row_wisdom(shape, dtype, chosen[1][0].wisdom)
    return chosen


def _entry(
    chosen: BlockedStep | None, plain: float, best: float | None, fft_threads: int
) -> dict:
    """Return the cache entry of one measurement.

    Parameters
    ----------
    chosen : BlockedStep or None
        The step to take; None for the unblocked one.
    plain : float
        Best time per unblocked step, in s.
    best : float or None
        Best time per step of the fastest candidate, in s; None without one.
    fft_threads : int
        Threads of the unblocked step's 2D transforms, the fastest timed.

    Returns
    -------
    dict
        ``rows``, ``threads``, ``pad_bytes``, ``tile``, ``fft_threads``,
        ``unblocked_ms``, ``blocked_ms``, ``timestamp``.
    """
    return {
        "rows": chosen.rows if chosen else None,
        "threads": chosen.threads if chosen else None,
        "pad_bytes": chosen.pad_bytes if chosen else None,
        "tile": chosen.tile if chosen else None,
        "fft_threads": fft_threads,
        "unblocked_ms": plain * MS_PER_S,
        "blocked_ms": None if best is None else best * MS_PER_S,
        "timestamp": datetime.now().isoformat(),
    }


def _warn_unwritable(reason: object, label: str = "CPU") -> None:
    """Warn that measurements cannot be kept, so every process measures again.

    Parameters
    ----------
    reason : object
        What the cache directory raised, or why it cannot be written.
    label : str, optional
        The step tuned, ``"CPU"`` or ``"Metal"``.
    """
    warnings.warn(
        f"The {label} step's tuning cannot be cached ({reason}), so every process "
        "measures it again. Set NLSE_CACHE_DIR to a writable directory.",
        stacklevel=2,
    )


def _cache_path() -> Path | None:
    """Return the cache file's path, or None where its directory cannot be made.

    Returns
    -------
    Path or None
        ``get_blocking_cache_path()``; None after a warning.
    """
    try:
        return get_blocking_cache_path()
    except OSError as e:
        _warn_unwritable(e)
        return None


def _read_entries(
    path: Path, version: str = CACHE_VERSION, name: str = "CPU blocking"
) -> dict:
    """Return the cached entries, or none where the file is missing or unreadable.

    Parameters
    ----------
    path : Path
        The cache file.
    version : str, optional
        The ``version`` its writer records.
    name : str, optional
        What it caches, for the messages.

    Returns
    -------
    dict
        Entries by cache key.
    """
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            cache = json.load(f)
    # OSError: unreadable. ValueError: not JSON. RecursionError: nested too deep.
    except (OSError, ValueError, RecursionError) as e:
        say(f"Warning: Invalid {name} cache, ignoring it: {e}")
        return {}
    if (
        not isinstance(cache, dict)
        or cache.get("version") != version
        or not isinstance(cache.get("entries"), dict)
    ):
        say(f"{name} cache is not a record this version writes, ignoring it.")
        return {}
    return cache["entries"]


def _usable(entry: Any, shape: tuple, threads: int) -> bool:
    """Whether a cached entry is one ``_measure`` could have written, and fresh.

    Parameters
    ----------
    entry : Any
        What the cache holds under a key.
    shape : tuple
        ``(NY, NX)`` of the grid it is read for.
    threads : int
        From ``available_threads``.

    Returns
    -------
    bool
        True if its step can be built from it and run on this grid.
    """
    if not isinstance(entry, dict):
        return False
    rows, count, pad = entry.get("rows"), entry.get("threads"), entry.get("pad_bytes")
    tile = entry.get("tile")
    unblocked = rows is None and count is None and pad is None and tile is None
    blocked = (
        type(rows) is int
        and type(count) is int
        and type(pad) is int
        and type(tile) is int
        and rows > 0
        and 0 < count <= threads
        and rows * count <= min(shape)
        and pad in (0, PAD_BYTES)
        and tile in TILES
    )
    return (unblocked or blocked) and _fresh(entry)


def _fft_usable(entry: Any, pool: int) -> bool:
    """Whether a cached 2D transform count is one ``_measure`` could have kept, and fresh.

    Parameters
    ----------
    entry : Any
        What the cache holds under ``_fft_key``.
    pool : int
        From ``cpu_fft.pool_threads``.

    Returns
    -------
    bool
        True if its ``fft_threads`` is a count in 1..pool.
    """
    if not isinstance(entry, dict):
        return False
    count = entry.get("fft_threads")
    return type(count) is int and 0 < count <= pool and _fresh(entry)


def _fresh(entry: dict) -> bool:
    """Whether an entry's timestamp is a local time within ``CACHE_LIFETIME`` past."""
    try:
        age = datetime.now() - datetime.fromisoformat(entry.get("timestamp", ""))
    # TypeError: not a string, or a time zone. ValueError: not a date.
    except (TypeError, ValueError):
        return False
    return timedelta(0) <= age <= CACHE_LIFETIME


def _store(path: Path, added: dict) -> None:
    """Add entries to the cache file, keeping the others.

    Parameters
    ----------
    path : Path
        The cache file.
    added : dict
        Entries by key, from ``_stored``.
    """
    entries = _read_entries(path)
    entries.update(added)
    try:
        write_json_atomically(path, {"version": CACHE_VERSION, "entries": entries})
        say(f"CPU blocking cached to {path}")
    except OSError as e:
        _warn_unwritable(e)


def _lock_token() -> str:
    """Return what a lock made by this thread holds: host, process and thread."""
    return f"{socket.gethostname()} {os.getpid()} {threading.get_ident()}"


def _create_lock(lock: Path) -> bool:
    """Make the lock file, holding ``_lock_token``, unless it exists.

    Parameters
    ----------
    lock : Path
        The lock file.

    Returns
    -------
    bool
        True if this call made it.
    """
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as f:
        f.write(_lock_token())
    return True


def _release_lock(lock: Path, label: str = "CPU") -> None:
    """Remove the lock if it is still the one this thread made.

    A tuning that outlived ``LOCK_STALE_AFTER`` has had its lock taken over;
    removing that one would let a third process measure beside the second.

    Parameters
    ----------
    lock : Path
        The lock file.
    label : str, optional
        The step tuned, ``"CPU"`` or ``"Metal"``.
    """
    try:
        held = lock.read_text()
    except FileNotFoundError:
        return  # removed by the process that took it over, then released
    except (OSError, ValueError):
        held = None  # unreadable, so not provably ours: called from a finally
    if held == _lock_token():
        # shortcut: a takeover between the read and the unlink is lost; it
        # needs this tuning past LOCK_STALE_AFTER, then a microsecond race.
        lock.unlink(missing_ok=True)
    else:
        say(
            f"The {label} tuning lock was taken over meanwhile: leaving it to its owner."
        )


def _is_stale(lock: Path) -> bool:
    """Whether a lock file is older than ``LOCK_STALE_AFTER``, or gone.

    Parameters
    ----------
    lock : Path
        The lock file.

    Returns
    -------
    bool
        True if it may be replaced.
    """
    try:
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:
        return True  # released since it was found
    return age > LOCK_STALE_AFTER


def _may_measure(lock: Path, label: str = "CPU") -> bool:
    """Take the lock, replacing a stale one; False if another process holds it.

    Parameters
    ----------
    lock : Path
        The lock file.
    label : str, optional
        The step tuned, ``"CPU"`` or ``"Metal"``.

    Returns
    -------
    bool
        True if this process may measure: it holds the lock, or no lock can
        be made in the directory (warned), so there is no one to wait for.
    """
    try:
        if _create_lock(lock):
            return True
        if not _is_stale(lock):
            return False
        # shortcut: two processes replacing one stale lock at once can both
        # measure; it takes a tuning process killed, then a microsecond race.
        lock.unlink(missing_ok=True)
        return _create_lock(lock)
    except OSError as e:
        _warn_unwritable(e, label)
        return True


def _announce(shape: tuple, dtype: np.dtype, entry: dict) -> None:
    """Say what the measurement chose.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    entry : dict
        From ``_measure``.
    """
    grid = f"{shape[0]}x{shape[1]} {dtype.name}"
    transforms = f"2D transforms on {entry['fft_threads']} threads"
    if entry["rows"] is None:
        say(f"CPU step on {grid}: the unblocked step is fastest here, {transforms}.")
    else:
        gain = entry["unblocked_ms"] / entry["blocked_ms"]
        pad = entry["pad_bytes"]
        padded = f", scratch rows padded by {pad} B" if pad else ""
        say(
            f"CPU step on {grid}: blocks of {entry['rows']} rows on "
            f"{entry['threads']} threads{padded}, {gain:.2f}x; {transforms}."
        )


def _measured(backend: Any, shape: tuple, dtype: np.dtype, threads: int) -> dict:
    """Measure a grid, saying so before and after.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``.

    Returns
    -------
    dict
        From ``_measure``.
    """
    say(
        f"Tuning the CPU step for {shape[0]}x{shape[1]} {dtype.name}, "
        "once for this machine..."
    )
    entry = _measure(backend, shape, dtype, threads)
    _announce(shape, dtype, entry)
    return entry


def _measure_and_store(
    backend: Any, shape: tuple, dtype: np.dtype, threads: int, path: Path | None
) -> dict | None:
    """Measure a grid under the lock and cache the entry.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``.
    path : Path or None
        The cache file; None where its directory cannot be made. There, and
        where the directory cannot be written, the entry is kept for this
        process only.

    Returns
    -------
    dict or None
        The entry; None, measuring nothing, while another process measures.
    """
    if path is None:
        return _measured(backend, shape, dtype, threads)
    if not os.access(path.parent, os.W_OK):
        _warn_unwritable(f"{path.parent} is not writable")
        return _measured(backend, shape, dtype, threads)
    lock = path.with_name(LOCK_NAME)
    if not _may_measure(lock):
        return None
    try:
        entry = _measured(backend, shape, dtype, threads)
        _store(path, _stored(shape, dtype, threads, entry))
    finally:
        _release_lock(lock)
    return entry


def _stored(shape: tuple, dtype: np.dtype, threads: int, entry: dict) -> dict:
    """Return a measurement's entries by key: the step's, and the 2D transforms' count.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``.
    entry : dict
        From ``_measure``.

    Returns
    -------
    dict
        The step's entry under ``_cache_key``, ``fft_threads`` left out; the
        count and the timestamp under ``_fft_key``, for the pool it was
        measured on.
    """
    step = {name: value for name, value in entry.items() if name != "fft_threads"}
    count = {"fft_threads": entry["fft_threads"], "timestamp": entry["timestamp"]}
    return {
        _cache_key(shape, dtype, threads): step,
        _fft_key(shape, dtype, cpu_fft.pool_threads()): count,
    }


def _step_for(entry: dict | None, shape: tuple, dtype: np.dtype) -> BlockedStep | None:
    """Return the step an entry names, or None for the unblocked one.

    Parameters
    ----------
    entry : dict or None
        A usable entry, or None where there is none.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    BlockedStep or None
        The step.
    """
    if entry is None or entry["rows"] is None:
        return None
    return BlockedStep(
        shape,
        dtype,
        entry["rows"],
        entry["threads"],
        entry["pad_bytes"],
        tile=entry["tile"],
    )


def _defer(settled: tuple) -> None:
    """Leave a grid another process is tuning unsettled, to ask again later.

    Parameters
    ----------
    settled : tuple
        From ``_settled_key``.
    """
    if settled not in _BUSY_UNTIL:
        say(
            "Another process is tuning the CPU step: this one takes the "
            "unblocked step until it is done."
        )
    _BUSY_UNTIL[settled] = time.monotonic() + BUSY_RETRY


def _settled_key(shape: tuple, dtype: np.dtype, threads: int) -> tuple:
    """Return what ``_SETTLED`` holds a grid's step under, in this process.

    ``_FFT_THREADS`` holds its 2D transforms' count under the same key,
    ``threads`` the pool's size there.
    """
    # The dtype itself: its name is looked up anew, 1.2 us a call (M3 Max).
    return (os.environ.get("NLSE_CACHE_DIR"), tuple(shape), dtype, threads)


def _settle(
    backend: Any,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    force: bool,
    measure: bool,
) -> dict | None:
    """Return the grid's entry, measuring it where asked to and needed.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    threads : int
        From ``available_threads``.
    force : bool
        Measure even where the cache holds an entry.
    measure : bool
        Measure where it holds none; otherwise return None.

    Returns
    -------
    dict or None
        The entry, whose step is also remembered for the rest of the process,
        with the ``fft_threads`` its transforms run on (``fft_threads``);
        None for the unblocked step without an entry. While another process
        measures nothing is remembered, and the grid is asked for again.
    """
    settled = _settled_key(shape, dtype, threads)
    path = _cache_path()
    cached = (
        None
        if force or path is None
        else _read_entries(path).get(_cache_key(shape, dtype, threads))
    )
    if _usable(cached, shape, threads):
        entry = cached
    elif measure:
        entry = _measure_and_store(backend, shape, dtype, threads, path)
        if entry is None:
            _defer(settled)
            return None
        on_pool = _settled_key(shape, dtype, cpu_fft.pool_threads())
        _FFT_THREADS[on_pool] = entry["fft_threads"]
    else:
        entry = None
    _SETTLED[settled] = _step_for(entry, shape, dtype)
    if entry is None:
        return None
    return {**entry, "fft_threads": fft_threads(shape, dtype)}


def tune(backend: Any, shape: tuple, dtype: np.dtype, force: bool) -> dict | None:
    """Measure a grid, unless the cache holds a fresh entry for it.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.
    force : bool
        Measure even where the cache holds an entry.

    Returns
    -------
    dict or None
        The entry, as ``_measure`` documents it; None while another process
        measures, and the grid runs unblocked in this one.
    """
    return _settle(backend, shape, dtype, available_threads(), force, measure=True)


def blocked_step(backend: Any, shape: tuple, dtype: np.dtype) -> BlockedStep | None:
    """Return the blocked step for a grid, or None to take the unblocked one.

    Settled once per process per grid, from the cache or by measuring
    (``TUNE_ON_FIRST_RUN``), and looked up after that. A grid another process
    is tuning runs unblocked, and is asked for again every ``BUSY_RETRY``.

    Parameters
    ----------
    backend : Backend
        The CPU backend.
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    BlockedStep or None
        The step to take.
    """
    if os.environ.get("NLSE_CPU_BLOCKING", "1") == "0":
        return None
    threads = available_threads()
    settled = _settled_key(shape, dtype, threads)
    if settled not in _SETTLED:
        if settled in _BUSY_UNTIL and time.monotonic() < _BUSY_UNTIL[settled]:
            return None
        force = os.environ.get("NLSE_FORCE_TUNING", "0") == "1"
        _settle(backend, shape, dtype, threads, force, TUNE_ON_FIRST_RUN or force)
    return _SETTLED.get(settled)


def fft_threads(shape: tuple, dtype: np.dtype) -> int:
    """Return the threads a grid's 2D transforms split over: its entry's, else the pool's.

    Read from the entry this process settled, else from the cache; nothing is
    measured here.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        Complex dtype of the field.

    Returns
    -------
    int
        The count tuned on a pool of this size (``_fft_key``);
        ``cpu_fft.pool_threads()`` without one.
    """
    pool = cpu_fft.pool_threads()
    settled = _settled_key(shape, dtype, pool)
    if settled in _FFT_THREADS:
        return _FFT_THREADS[settled]
    path = _cache_path()
    entries = {} if path is None else _read_entries(path)
    entry = entries.get(_fft_key(shape, dtype, pool), {})
    if _fft_usable(entry, pool):
        return entry["fft_threads"]
    else:
        return pool  # no entry yet for this pool, or none usable
