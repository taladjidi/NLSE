"""Measure, once per machine and grid, whether the CPU step should be blocked.

The blocked step (``NLSE/kernels/cpu_blocked.py``) wins or loses by how its
blocks sit in this processor's caches: on a Ryzen 3 4100 the best block was
256-512 KiB and 1 MiB lost, on an M3 Max 1 MiB was best, and at 1024x1024 it
lost to the unblocked step on the Mac at every block. So neither the block nor
whether to block is a constant, nor whether to pad the column pass's scratch
rows (``PAD_BYTES``), nor the gather's tile (``TILES``), nor which of FFTW's
row plans is fastest in the step, nor whether the column pass stores past the
caches (x86-64), nor how many threads the unblocked step's 2D transforms split
over. On the power-of-two grids a ``SpectralStep`` holds
(``NLSE/kernels/cpu_spectral.py``) it takes the blocked step's place, and only
its threads are measured.
Lines (``NLSE/kernels/cpu_line.py``) are raced where a batch has fewer members than
the pool has threads: one thread a line against transforms split over all of
them. A batch of as many takes a line to a thread unmeasured.
All are measured, the first time a grid runs, and kept in
``cpu_blocking.json`` in the cache directory, one entry per processor, grid,
dtype, size of the core's pool and FFTW build; the 2D transforms' count in an
entry of its own, keyed alike; the row plan in its wisdom file
(``cpu_wisdom.row_wisdom``).

``NLSE_CPU_BLOCKING=0`` never blocks and never measures; ``NLSE_FORCE_TUNING=1``
measures again, once per grid in the process, whatever the cache holds. One
process measures at a time, through a lock file beside the cache; the others
take the unblocked step meanwhile rather than time each other's load. A
tuning whose unblocked step, timed at its start and again at its end, moved by
more than ``CONTROL_DRIFT`` was disturbed by another process: its process
takes what it chose, the cache keeps nothing, and the next process measures.
"""

import ctypes
import os
import platform
import re
import sys
import time
from datetime import datetime
from functools import cache
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from ..kernels.cpu import dispatched_isa
from ..kernels.cpu_blocked import (
    PAD_BYTES,
    STREAMED_STORES,
    TILES,
    BlockedStep,
    increment_buffer,
)
from ..kernels.cpu_line import LineStep
from ..kernels.cpu_spectral import MIN_POINTS, Program, SpectralStep, holds
from ..utils import CACHE_DIR_ENV, get_blocking_cache_path, machine_identity, say
from . import cpu_fft, cpu_wisdom, tuning_cache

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
# the pool's size and FFTW's build; 7: the column pass deals its bands round the
# shares, which moves the fastest block; 8: an entry says whether its scatter
# stores past the caches; 9: an entry is cached only where its control held
# (control_drift), so the unchecked entries before it are measured again; 10:
# complex64 steps by increment, an extra field's traffic per step; 11: the grids
# a SpectralStep holds name its threads alone.
CACHE_VERSION = "11"
# What the cache's messages call it, and the step its warnings name.
CACHE_NAME = "CPU blocking"
LABEL = "CPU"

# Axes of a batch of lines' shape here, (members, components, NX): a grid's has two.
LINE_RANK = 3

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
# 1.119x in the step at 1024x1024 complex64 on a Ryzen 3 4100
# (docs/optimization-log.md, "FFTW 3.3.11"); then the fastest cores' count.
FFT_THREAD_SHARES = ((1, 1), (3, 4))

# Rounds of each candidate, interleaved, and steps per round, more on a short line
# (_window_steps); the best round counts. From an empty cache, FFTW's planning
# included, 4096x4096 tunes in 38-65 s on an M3 Max and 148-168 s on a Ryzen 3 4100
# (docs/optimization-log.md).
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

# Fraction the unblocked step's best time on a transform count may move between
# a tuning's first ranking and its control, past which nothing is cached. M3 Max,
# 16 threads, complex64, 1024²-4096²: 12 quiet tunings moved 0.7-8.1%, 9 with two
# FFT processes at their start or end 44-121% (docs/optimization-log.md).
CONTROL_DRIFT = 0.15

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

# The lock one tuning process holds, beside the cache.
LOCK_NAME = "cpu_blocking.lock"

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

    Returns:
        int: The size of the core's pool (``NLSE_CPU_THREADS``, else the CPUs this
            process may run on), which its shares run on.
    """
    return cpu_fft.pool_threads()


@cache
def _performance_threads() -> int | None:
    """Return the logical CPUs of the fastest cores, where the OS says.

    Returns:
        int or None:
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

    Args:
        threads (int): From ``available_threads``: no count is more.

    Returns:
        list of int: Distinct: ``threads`` over each of ``THREAD_DIVISORS``, then the
            fastest cores' count where the OS gives one, each in 1..threads.
    """
    found = [threads // d for d in THREAD_DIVISORS]
    found.append(_performance_threads() or threads)
    return [count for count in dict.fromkeys(found) if 0 < count <= threads]


def _fft_thread_counts(pool: int) -> list[int]:
    """Return the 2D transforms' thread counts timed, the smallest first.

    Args:
        pool (int): From ``cpu_fft.pool_threads``: no count is more.

    Returns:
        list of int: Distinct and ascending, so the smaller of two equal times wins:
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
def processor() -> tuple[str, str, str]:
    """Return the machine a timing is a statement about.

    Returns:
        tuple of str: OS, processor type, and the processor's name as the OS gives it, a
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


def _sizes(shape: tuple) -> str:
    """Return a shape as the keys and messages write it: ``NYxNX``."""
    return "x".join(map(str, shape))


def _own_transforms(shape: tuple) -> bool:
    """Whether the library's own transforms take a grid, or a batch's lines."""
    return holds(shape[-1:] if len(shape) == LINE_RANK else shape)


def _cache_key(shape: tuple, dtype: np.dtype, threads: int) -> str:
    """Return the entry a grid's measurement is kept under.

    Args:
        shape (tuple): ``(NY, NX)``, or lines' ``(members, components, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``: the pool's size.

    Returns:
        str: ``system/machine/cpu/NYxNX/dtype/threads/ISA/FFTW version``.
    """
    system, machine, cpu = processor()
    return (
        f"{system}/{machine}/{cpu}/{_sizes(shape)}/{dtype.name}/{threads}"
        f"/{dispatched_isa()}/{cpu_fft.version()}"
    )


def _fft_key(shape: tuple, dtype: np.dtype, pool: int) -> str:
    """Return the entry a grid's 2D transform thread count is kept under.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        pool (int): From ``cpu_fft.pool_threads``, the cap the count was measured under.

    Returns:
        str: ``system/machine/cpu/NYxNX/dtype/fft-pool-P/FFTW version``.
    """
    system, machine, cpu = processor()
    return (
        f"{system}/{machine}/{cpu}/{_sizes(shape)}/{dtype.name}"
        f"/fft-pool-{pool}/{cpu_fft.version()}"
    )


def _candidates(shape: tuple, dtype: np.dtype, threads: int) -> list[tuple[int, int]]:
    """Return the ``(rows, threads)`` measured: each block size, each thread count.

    A block too large for every thread to get one is left out.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``: no candidate uses more.

    Returns:
        list of tuple of int:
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
    carry 1/N, so the field keeps its norm however many steps it takes. At
    complex64 it is ``P - 1`` and its factors three, as the solver builds them.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        tuple: ``(field, factors, propagator)``, the factors as
            ``BlockedStep`` takes them.
    """
    ny, nx = shape
    along_y = np.exp(1j * np.linspace(0, TUNING_PHASE_Y, ny))
    along_x = np.exp(1j * np.linspace(0, TUNING_PHASE_X, nx))
    field = (along_y[:, None] * along_x[None, :]).astype(dtype)
    if dtype == np.complex64:  # (r + u) s = (P - 1)/N, NLSE/solvers/propagator.py
        increment = (along_y[:, None] * along_x[None, :] - 1) / (ny * nx)
        parts = ((along_y - 1) / (ny * nx), along_x, (1 - along_x.conj()) / (ny * nx))
        factors = tuple(part.astype(dtype) for part in parts)
        return field, factors, increment.astype(dtype)
    else:
        row_factor = (along_y / (ny * nx)).astype(dtype)
        column_factor = along_x.astype(dtype)
        propagator = row_factor[:, None] * column_factor[None, :]
        return field, (row_factor, column_factor), propagator


def _line_problem(shape: tuple, dtype: np.dtype) -> tuple:
    """Return ``_tuning_problem``'s for lines, ``(members, components, NX)``.

    Returns:
        tuple: ``(field, propagator, propagator)``, the propagator one per component.
    """
    nx = shape[-1]
    along_x = np.exp(1j * np.linspace(0, TUNING_PHASE_X, nx))
    whole = along_x - 1 if dtype == np.complex64 else along_x
    field = np.broadcast_to(along_x, shape).astype(dtype, order="C")
    propagator = np.broadcast_to(whole / nx, shape[1:]).astype(dtype, order="C")
    return field, propagator, propagator


def _fft_plans(
    backend: Any,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    increment: np.ndarray | None,
) -> list:
    """Return the plans of the unblocked step's transforms, planned on first use.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``, or lines' ``(members, components, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): Threads they split over.
        increment (np.ndarray or None): complex64's increment buffer, shared.

    Returns:
        list: One ``CPUPlan``, as ``backend.build_fft`` returns it.
    """
    from .cpu import CPUPlan  # cpu imports this module

    axes = (-1,) if len(shape) == LINE_RANK else (-2, -1)
    return [CPUPlan(backend, shape, axes, dtype, threads, increment)]


def _unblocked_steps(
    backend: Any, plans: list, field: np.ndarray, propagator: np.ndarray, steps: int
) -> None:
    """Take ``steps`` steps as the solver does where the blocked step declines.

    Args:
        backend (Backend): The CPU backend.
        plans (list): From ``_fft_plans``.
        field (np.ndarray): Field, overwritten in place.
        propagator (np.ndarray): Propagator carrying 1/N, of the field's shape;
            ``P - 1`` at complex64.
        steps (int): Steps to take.
    """
    kernels = backend.kernels
    # Rebound as every backend's result is; the CPU one returns the field itself.
    for _ in range(steps):
        field = _unblocked_linear(backend, plans, field, propagator)
        field = kernels.square_mod_nl_prop(
            field, TUNING_DZ, TUNING_ALPHA, TUNING_G, TUNING_ISAT
        )


def _unblocked_linear(
    backend: Any, plans: list, field: np.ndarray, propagator: np.ndarray
) -> np.ndarray:
    """Take the solver's unblocked linear step: by increment at complex64."""
    if field.dtype == np.complex64:
        return backend.kernels.linear_increment_step(
            field, propagator, plans[0], unnorm_ifft=True
        )
    else:
        field = backend.fft(field, plans)
        field = backend.kernels.apply_propagator(field, propagator)
        return backend.ifft(field, plans, normalize=False)


def _blocked_steps(
    step: BlockedStep, field: np.ndarray, factors: tuple, steps: int
) -> None:
    """Take ``steps`` blocked steps.

    Args:
        step (BlockedStep): The candidate.
        field (np.ndarray): Field, overwritten.
        factors (tuple): From ``_tuning_problem``.
        steps (int): Steps to take.
    """
    nonlinear = (TUNING_DZ, TUNING_ALPHA, TUNING_G, TUNING_ISAT)
    for _ in range(steps):
        step(field, factors, None, nonlinear)


def _spectral_steps(
    step: SpectralStep, field: np.ndarray, factors: tuple, steps: int
) -> None:
    """Take ``steps`` steps in one run of the spectral step, as ``_blocked_steps``."""
    medium = (TUNING_ALPHA, TUNING_G, TUNING_ISAT)
    step.run(field, _tuning_program(factors), None, medium, steps)


def _line_steps(
    step: LineStep, field: np.ndarray, factor: np.ndarray, steps: int
) -> None:
    """Take ``steps`` steps in one run of the line step, as ``_blocked_steps``."""
    step.run(field, _tuning_program(factor), steps)


def _tuning_program(factors: Any) -> Program:
    """Return the measured step: a linear step of ``factors``, then the nonlinear."""
    lengths = (TUNING_DZ, 0.0)
    return Program((factors,), (lengths,), 0.0, lengths)


def _window_steps(field: np.ndarray) -> int:
    """Return the steps a round times: ``STEPS``, more on a field of few points.

    A step of a short line is microseconds, less than what a call or a woken thread
    varies by: a round covers as many points as on the smallest grid of a
    ``SpectralStep``.
    """
    return STEPS * max(1, MIN_POINTS**2 // field.size)


def _time_per_step(run: Any, arguments: tuple) -> float:
    """Return the seconds one step of ``run`` took, over ``_window_steps`` steps.

    Args:
        run (callable): ``_unblocked_steps``, ``_blocked_steps``, ``_spectral_steps`` or
            ``_line_steps``.
        arguments (tuple): Their arguments but the step count, the field the first
            array.

    Returns:
        float: Wall time per step, in s.
    """
    steps = _window_steps(next(a for a in arguments if isinstance(a, np.ndarray)))
    start = time.perf_counter()
    run(*arguments, steps)
    return (time.perf_counter() - start) / steps


def _best_times(runs: list[tuple[Any, tuple]]) -> list[float]:
    """Return each run's best of ``ROUNDS`` interleaved rounds.

    Args:
        runs (list of tuple):
            ``(run, arguments)`` as ``_time_per_step`` takes them; not empty.

    Returns:
        list of float: Best wall time per step of each run, in s.
    """
    best = [float("inf")] * len(runs)
    for _ in range(ROUNDS):
        for i, (run, arguments) in enumerate(runs):
            best[i] = min(best[i], _time_per_step(run, arguments))
    return best


def _fastest(runs: list[tuple[Any, tuple]]) -> int:
    """Return the index of the run with the best of ``ROUNDS`` interleaved rounds.

    Args:
        runs (list of tuple):
            ``(run, arguments)`` as ``_time_per_step`` takes them; not empty.

    Returns:
        int: Index of the fastest, the first of equals.
    """
    best = _best_times(runs)
    return best.index(min(best))


def _drift(start: list[float], end: list[float]) -> float:
    """Return the largest fraction a run's best time moved by between two rankings.

    Args:
        start (list of float): From ``_best_times``, at a tuning's start.
        end (list of float): From ``_best_times`` on the same runs, at its end.

    Returns:
        float: ``max(end / start, start / end) - 1`` over the runs: 0 where
            every time held, slower or faster alike.
    """
    return max(max(a / b, b / a) for a, b in zip(start, end, strict=True)) - 1


def _duel(first: tuple[Any, tuple], second: tuple[Any, tuple]) -> tuple[float, float]:
    """Return the best time of each of two runs over ``DUEL_ROUNDS`` rounds.

    Both get as many windows, side by side, and take turns going first: what
    else the machine is doing weighs on both alike.

    Args:
        first (tuple): ``(run, arguments)`` as ``_time_per_step`` takes them.
        second (tuple): The other.

    Returns:
        tuple of float: Best wall time per step of each, in s.
    """
    pair = (first, second)
    best = [float("inf"), float("inf")]
    for i in range(DUEL_ROUNDS):
        for side in (0, 1) if i % 2 == 0 else (1, 0):
            best[side] = min(best[side], _time_per_step(*pair[side]))
    return best[0], best[1]


def _measure(backend: Any, shape: tuple, dtype: np.dtype, threads: int) -> dict:
    """Rank the 2D transforms' threads and the blocks, then duel the two steps.

    The unblocked step is timed on each of ``_fft_thread_counts``. On each store
    the library has, the first block is tried on each tile and padded; the
    stores' layouts duel, and the winner, on its fastest row plans, the fastest
    unblocked step. A grid a ``SpectralStep`` holds duels its fastest thread count
    instead, and lines the line step. Then the unblocked step is ranked again, as
    the control.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``, or lines' ``(members, components, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.

    Returns:
        dict: ``rows``, ``threads``, ``pad_bytes``, ``tile`` and ``streamed`` of the
            step to take, all None for the unblocked one; ``fft_threads``, the
            unblocked step's fastest count; ``unblocked_ms`` and ``blocked_ms``,
            the best per-step times of the unblocked and blocked steps;
            ``control_drift``, from ``_drift`` on the two rankings of the
            unblocked step; ``timestamp``.
    """
    if len(shape) == LINE_RANK:
        problem, find = _line_problem, _line_candidate
        counts = [cpu_fft.pool_threads()]  # a CPUPlan's of lines
    else:
        problem = _tuning_problem
        find = _fastest_spectral if holds(shape) else _fastest_blocked
        counts = _fft_thread_counts(cpu_fft.pool_threads())
    field, factors, propagator = problem(shape, dtype)
    # One increment for all, as they run one at a time: each its own held a
    # field per candidate at once, 480 MiB at 2048^2 on an M3 Max.
    shared = increment_buffer(None, shape, dtype)
    plain_runs: list[tuple[Any, tuple]] = [
        (
            _unblocked_steps,
            (
                backend,
                _fft_plans(backend, shape, dtype, count, shared),
                field,
                propagator,
            ),
        )
        for count in counts
    ]
    for run, arguments in plain_runs:
        run(*arguments, 1)  # plans, starts the pools
    start = _best_times(plain_runs)
    fastest = start.index(min(start))
    unblocked, transform_threads = plain_runs[fastest], counts[fastest]
    first = find((field, factors), shape, dtype, threads, shared)
    if first is None:
        end = _best_times(plain_runs)
        return _entry(None, end[fastest], None, transform_threads, _drift(start, end))
    plain, best = _duel(unblocked, first)
    drift = _drift(start, _best_times(plain_runs))
    wins = best * (1 + MARGIN) < plain
    return _entry(first[1][0] if wins else None, plain, best, transform_threads, drift)


def _fastest_spectral(
    problem: tuple,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    shared: np.ndarray | None,
) -> tuple[Any, tuple]:
    """Return the spectral step on its fastest thread count, one of them 1.

    One count at a time holds its buffers, each a field and more.

    Args:
        problem (tuple): ``(field, factors)`` from ``_tuning_problem``.
        shape (tuple): ``(NY, NX)``, which ``holds`` takes.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        shared (np.ndarray or None): Unused: a ``SpectralStep`` owns its buffers.

    Returns:
        tuple: ``(_spectral_steps, arguments)`` of the step to duel.
    """
    counts = dict.fromkeys((*_thread_counts(threads), 1))
    steps = [SpectralStep(shape, dtype, count) for count in counts]
    best = [float("inf")] * len(steps)
    for _ in range(ROUNDS):
        for i, step in enumerate(steps):
            _spectral_steps(step, *problem, 1)  # maps its buffers
            seconds = _time_per_step(_spectral_steps, (step, *problem))
            best[i] = min(best[i], seconds)
            step.release()
    fastest = steps[best.index(min(best))]
    _spectral_steps(fastest, *problem, 1)
    return _spectral_steps, (fastest, *problem)


def _line_candidate(
    problem: tuple,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    shared: np.ndarray | None,
) -> tuple[Any, tuple]:
    """Return the line step of a batch, a thread to each member.

    Pairs are stepped coupled, and duel the unblocked step of as many uncoupled
    lines, which costs less than their own.

    Args:
        problem (tuple): ``(field, propagator)`` from ``_line_problem``.
        shape (tuple): ``(members, components, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        shared (np.ndarray or None): Unused: a ``LineStep`` owns its scratch.

    Returns:
        tuple: ``(_line_steps, arguments)`` of the step to duel.
    """
    members, components, nx = shape
    field, propagator = problem
    medium = (TUNING_ALPHA, TUNING_G, TUNING_ISAT)
    if components > 1:
        medium += (TUNING_G, TUNING_ISAT, 0.0)  # g12, Isat2 and no Rabi rotation
    lines = [(None, medium)] * (members * components)
    step = LineStep(nx, dtype, lines, threads, components)
    factor = step.ordered(propagator.reshape(step.shape))
    _line_steps(step, field, factor, 1)  # touches its scratch
    return _line_steps, (step, field, factor)


def _fastest_blocked(
    problem: tuple,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    shared: np.ndarray | None,
) -> tuple[Any, tuple] | None:
    """Return the fastest blocked step: its block, store, tile, pad and row plans.

    Args:
        problem (tuple): ``(field, factors)`` from ``_tuning_problem``.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        shared (np.ndarray or None): complex64's increment buffer, for all of them.

    Returns:
        tuple or None: ``(_blocked_steps, arguments)`` of the step to duel; None
            where no block gives every thread one.
    """
    candidates = _candidates(shape, dtype, threads)
    if not candidates:
        return None
    stores = (True, False) if STREAMED_STORES else (False,)
    blocked: list[list[tuple[Any, tuple]]] = [
        [
            (
                _blocked_steps,
                (
                    BlockedStep(
                        shape, dtype, rows, count, streamed=streamed, increment=shared
                    ),
                    *problem,
                ),
            )
            for rows, count in candidates
        ]
        for streamed in stores
    ]
    for run, arguments in chain.from_iterable(blocked):
        run(*arguments, 1)  # compiles, starts the pools
    layouts = [_fastest_layout(runs, shape, dtype) for runs in blocked]
    return _fastest_row_plans(_faster_store(layouts), shape, dtype)


def _fastest_layout(
    blocked: list[tuple[Any, tuple]], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the fastest block of one store on its fastest tile and pad.

    Args:
        blocked (list): ``(_blocked_steps, arguments)`` of each candidate block.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        tuple: ``(_blocked_steps, arguments)`` of the step to duel.
    """
    first = _fastest_tile(blocked[_fastest(blocked)], shape, dtype)
    return _padded_if_faster(first, shape, dtype)


def _fastest_tile(
    first: tuple[Any, tuple], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the candidate on the fastest of ``TILES``.

    Args:
        first (tuple):
            ``(_blocked_steps, arguments)`` of the chosen step, on ``TILES[0]``.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        tuple: ``(_blocked_steps, arguments)`` of the step on the fastest tile.
    """
    step, *problem = first[1]
    runs = [first]
    for tile in TILES:
        if tile != step.tile:
            other = BlockedStep(
                shape,
                dtype,
                step.rows,
                step.threads,
                step.pad_bytes,
                step.wisdom,
                tile,
                streamed=step.streamed,
                increment=step.increment,
            )
            _blocked_steps(other, *problem, 1)  # touches its scratch
            runs.append((_blocked_steps, (other, *problem)))
    return runs[_fastest(runs)]


def _padded_if_faster(
    first: tuple[Any, tuple], shape: tuple, dtype: np.dtype
) -> tuple[Any, tuple]:
    """Return the candidate, on padded scratch where that wins by ``MARGIN``.

    Args:
        first (tuple): ``(_blocked_steps, arguments)`` of the chosen step, unpadded.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        tuple: ``(_blocked_steps, arguments)`` of the padded step, or ``first``.
    """
    step, *problem = first[1]
    padded = BlockedStep(
        shape,
        dtype,
        step.rows,
        step.threads,
        PAD_BYTES,
        step.wisdom,
        step.tile,
        streamed=step.streamed,
        increment=step.increment,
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

    Args:
        first (tuple): ``(_blocked_steps, arguments)`` of the chosen step.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        tuple: ``(_blocked_steps, arguments)`` of the step on the fastest row plans,
            whose wisdom ``cpu_wisdom.keep_row_wisdom`` has written.
    """
    step, *problem = first[1]
    runs = [first]
    for _ in range(cpu_wisdom.ROW_CANDIDATES - 1):
        wisdom = cpu_wisdom.fresh_row_wisdom(shape, dtype)
        other = BlockedStep(
            shape,
            dtype,
            step.rows,
            step.threads,
            step.pad_bytes,
            wisdom,
            step.tile,
            streamed=step.streamed,
            increment=step.increment,
        )
        _blocked_steps(other, *problem, 1)  # plans its rows from the wisdom
        runs.append((_blocked_steps, (other, *problem)))
    chosen = runs[_fastest(runs)]
    cpu_wisdom.keep_row_wisdom(shape, dtype, chosen[1][0].wisdom)
    return chosen


def _faster_store(layouts: list[tuple[Any, tuple]]) -> tuple[Any, tuple]:
    """Return the faster store's layout, streamed past the caches or plain.

    Each store has its own layout: at 512x512 on a Ryzen 3 4100 plain stores
    want 32 padded rows (0.62 ms), streamed ones 64 (plain on those: 0.72). No
    margin between the stores: either costs the same to keep
    (``docs/optimization-log.md``).

    Args:
        layouts (list):
            ``(_blocked_steps, arguments)`` from ``_fastest_layout``: the
            streamed store's then the plain one's, or the plain one's alone.

    Returns:
        tuple: ``(_blocked_steps, arguments)`` of the faster, the plain one's
            unmeasured where it is alone.
    """
    if len(layouts) == 1:
        return layouts[0]
    streamed_time, plain_time = _duel(*layouts)
    return layouts[1] if plain_time < streamed_time else layouts[0]


def _entry(
    chosen: BlockedStep | SpectralStep | LineStep | None,
    plain: float,
    best: float | None,
    transform_threads: int,
    drift: float,
) -> dict:
    """Return the cache entry of one measurement.

    Args:
        chosen (BlockedStep, SpectralStep, LineStep or None): The step to take;
            None for the unblocked one.
        plain (float): Best time per unblocked step, in s.
        best (float or None):
            Best time per step of the fastest candidate, in s; None without one.
        transform_threads (int):
            Threads of the unblocked step's transforms, the fastest timed.
        drift (float): From ``_drift``: how far the control moved.

    Returns:
        dict: ``rows``, ``threads``, ``pad_bytes``, ``tile``, ``streamed``,
            ``fft_threads``, ``unblocked_ms``, ``blocked_ms``,
            ``control_drift``, ``timestamp``.
    """
    blocked = chosen if isinstance(chosen, BlockedStep) else None
    return {
        "rows": blocked.rows if blocked else None,
        "threads": chosen.threads if chosen else None,
        "pad_bytes": blocked.pad_bytes if blocked else None,
        "tile": blocked.tile if blocked else None,
        "streamed": blocked.streamed if blocked else None,
        "fft_threads": transform_threads,
        "unblocked_ms": plain * MS_PER_S,
        "blocked_ms": None if best is None else best * MS_PER_S,
        "control_drift": drift,
        "timestamp": datetime.now().isoformat(),
    }


def _usable(entry: Any, shape: tuple, threads: int) -> bool:
    """Whether a cached entry is one ``_measure`` could have written, and fresh.

    Args:
        entry (Any): What the cache holds under a key.
        shape (tuple): ``(NY, NX)`` of the grid it is read for, or lines'
            ``(members, components, NX)``.
        threads (int): From ``available_threads``.

    Returns:
        bool: True if its step can be built from it and run on this grid, and
            its control held (``_control_held``).
    """
    if not isinstance(entry, dict):
        return False
    rows, count, pad = entry.get("rows"), entry.get("threads"), entry.get("pad_bytes")
    tile, streamed = entry.get("tile"), entry.get("streamed")
    bare = all(value is None for value in (rows, pad, tile, streamed))
    unblocked = bare and count is None
    own = _own_transforms(shape)
    whole = bare and type(count) is int and 0 < count <= threads and own
    blocked = (
        not own
        and type(rows) is int
        and type(count) is int
        and type(pad) is int
        and type(tile) is int
        and rows > 0
        and 0 < count <= threads
        and rows * count <= min(shape)
        and pad in (0, PAD_BYTES)
        and tile in TILES
        and type(streamed) is bool
        and (STREAMED_STORES or not streamed)
    )
    held = _control_held(entry)
    return (unblocked or whole or blocked) and held and tuning_cache.fresh(entry)


def _fft_usable(entry: Any, pool: int) -> bool:
    """Whether a cached 2D transform count is one ``_measure`` could have kept, and fresh.

    Args:
        entry (Any): What the cache holds under ``_fft_key``.
        pool (int): From ``cpu_fft.pool_threads``.

    Returns:
        bool: True if its ``fft_threads`` is a count in 1..pool.
    """
    if not isinstance(entry, dict):
        return False
    count = entry.get("fft_threads")
    return type(count) is int and 0 < count <= pool and tuning_cache.fresh(entry)


def _announce(shape: tuple, dtype: np.dtype, entry: dict) -> None:
    """Say what the measurement chose.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        entry (dict): From ``_measure``.
    """
    line = len(shape) == LINE_RANK
    grid = f"{_sizes(shape)} {dtype.name}"
    ndim = "1D" if line else "2D"
    transforms = f"{ndim} transforms on {entry['fft_threads']} threads"
    if entry["threads"] is None:
        say(f"CPU step on {grid}: the unblocked step is fastest here, {transforms}.")
        return
    gain = entry["unblocked_ms"] / entry["blocked_ms"]
    if line:
        say(f"CPU step on {grid}: a line to a thread, {gain:.2f}x.")
    elif entry["rows"] is None:
        say(
            f"CPU step on {grid}: two passes a step on {entry['threads']} threads, "
            f"{gain:.2f}x; {transforms}."
        )
    else:
        pad = entry["pad_bytes"]
        padded = f", scratch rows padded by {pad} B" if pad else ""
        store = "streamed" if entry["streamed"] else "plain"
        say(
            f"CPU step on {grid}: blocks of {entry['rows']} rows on "
            f"{entry['threads']} threads{padded}, {store} stores, {gain:.2f}x; "
            f"{transforms}."
        )


def _measured(backend: Any, shape: tuple, dtype: np.dtype, threads: int) -> dict:
    """Measure a grid, saying so before and after.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.

    Returns:
        dict: From ``_measure``.
    """
    say(
        f"Tuning the CPU step for {_sizes(shape)} {dtype.name}, "
        "once for this machine..."
    )
    entry = _measure(backend, shape, dtype, threads)
    _announce(shape, dtype, entry)
    if not _control_held(entry):
        _say_disturbed(entry)
    return entry


def _control_held(entry: dict) -> bool:
    """Return whether an entry's control moved by ``CONTROL_DRIFT`` at most.

    Args:
        entry (dict): From ``_measure``, or read from the cache.

    Returns:
        bool: False past it, and for what is no drift (another type, NaN).
    """
    drift = entry.get("control_drift")
    return type(drift) is float and 0 <= drift <= CONTROL_DRIFT


def _measure_and_store(
    backend: Any, shape: tuple, dtype: np.dtype, threads: int, path: Path | None
) -> dict | None:
    """Measure a grid under the lock, and cache the entry where its control held.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        path (Path or None):
            The cache file; None where its directory cannot be made. There, and
            where the directory cannot be written, the entry is kept for this
            process only.

    Returns:
        dict or None:
            The entry; None, measuring nothing, while another process measures.
    """
    if path is None:
        return _measured(backend, shape, dtype, threads)
    if not os.access(path.parent, os.W_OK):
        tuning_cache.warn_unwritable(f"{path.parent} is not writable", LABEL)
        return _measured(backend, shape, dtype, threads)
    with tuning_cache.measuring(path.with_name(LOCK_NAME), LABEL) as held:
        if not held:
            return None
        entry = _measured(backend, shape, dtype, threads)
        if _control_held(entry):  # else _measured said so: nothing is written
            added = _stored(shape, dtype, threads, entry)
            tuning_cache.store(path, added, CACHE_VERSION, CACHE_NAME, LABEL)
    return entry


def _say_disturbed(entry: dict) -> None:
    """Say that a tuning another process disturbed is kept out of the cache.

    Args:
        entry (dict): From ``_measure``, its ``control_drift`` past ``CONTROL_DRIFT``.
    """
    say(
        f"The machine was busy during this tuning: its control moved by "
        f"{entry['control_drift']:.0%}, past {CONTROL_DRIFT:.0%}. This process "
        "takes what it chose; nothing is cached, and the next process measures."
    )


def _stored(shape: tuple, dtype: np.dtype, threads: int, entry: dict) -> dict:
    """Return a measurement's entries by key: the step's, and the 2D transforms' count.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        entry (dict): From ``_measure``.

    Returns:
        dict: The step's entry under ``_cache_key``, ``fft_threads`` left out; the
            count and the timestamp under ``_fft_key``, for the pool it was
            measured on.
    """
    step = {name: value for name, value in entry.items() if name != "fft_threads"}
    count = {"fft_threads": entry["fft_threads"], "timestamp": entry["timestamp"]}
    return {
        _cache_key(shape, dtype, threads): step,
        _fft_key(shape, dtype, cpu_fft.pool_threads()): count,
    }


def _step_for(
    entry: dict | None, shape: tuple, dtype: np.dtype
) -> BlockedStep | SpectralStep | int | None:
    """Return the step an entry names, or None for the unblocked one.

    Args:
        entry (dict or None): A usable entry, or None where there is none.
        shape (tuple): ``(NY, NX)``, or lines' ``(members, components, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        BlockedStep, SpectralStep, int or None: The step; of lines its threads, as a
            ``LineStep`` is made for a run's constants.
    """
    if entry is None or entry["threads"] is None:
        return None
    if len(shape) == LINE_RANK:
        return entry["threads"]
    if entry["rows"] is None:
        return SpectralStep(shape, dtype, entry["threads"])
    return BlockedStep(
        shape,
        dtype,
        entry["rows"],
        entry["threads"],
        entry["pad_bytes"],
        tile=entry["tile"],
        streamed=entry["streamed"],
    )


def _defer(settled: tuple) -> None:
    """Leave a grid another process is tuning unsettled, to ask again later.

    Args:
        settled (tuple): From ``_settled_key``.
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
    return (os.environ.get(CACHE_DIR_ENV), tuple(shape), dtype, threads)


def _settle(
    backend: Any,
    shape: tuple,
    dtype: np.dtype,
    threads: int,
    force: bool,
    measure: bool,
) -> dict | None:
    """Return the grid's entry, measuring it where asked to and needed.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): From ``available_threads``.
        force (bool): Measure even where the cache holds an entry.
        measure (bool): Measure where it holds none; otherwise return None.

    Returns:
        dict or None:
            The entry, whose step is also remembered for the rest of the process,
            with the ``fft_threads`` its transforms run on (``fft_threads``);
            None for the unblocked step without an entry, which it stays on in
            this process where memory runs out for the measurement. While another
            process measures nothing is remembered, and the grid is asked for again.
    """
    settled = _settled_key(shape, dtype, threads)
    path = tuning_cache.cache_path(get_blocking_cache_path, LABEL)
    cached = (
        None
        if force or path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME).get(
            _cache_key(shape, dtype, threads)
        )
    )
    if _usable(cached, shape, threads):
        entry = cached
    elif measure:
        try:
            entry = _measure_and_store(backend, shape, dtype, threads, path)
        except MemoryError:
            _SETTLED[settled] = None
            return None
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

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.
        force (bool): Measure even where the cache holds an entry.

    Returns:
        dict or None:
            The entry, as ``_measure`` documents it; None while another process
            measures, or without the memory to, and the grid runs unblocked.
    """
    return _settle(backend, shape, dtype, available_threads(), force, measure=True)


def blocked_step(
    backend: Any, shape: tuple, dtype: np.dtype
) -> BlockedStep | SpectralStep | None:
    """Return the blocked step for a grid, or None to take the unblocked one.

    Settled once per process per grid, from the cache or by measuring
    (``TUNE_ON_FIRST_RUN``), and looked up after that. A grid another process
    is tuning runs unblocked, and is asked for again every ``BUSY_RETRY``.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        BlockedStep, SpectralStep or None: The step to take, the second on the
            grids it holds.
    """
    return _choice(backend, shape, dtype)


def line_threads(backend: Any, shape: tuple, dtype: np.dtype) -> int | None:
    """Return the threads a batch's line step runs on, or None for the unblocked one.

    With a member a thread nothing is left to split a transform over; with fewer
    the two steps are raced, once per machine, as ``blocked_step``'s are.

    Args:
        backend (Backend): The CPU backend.
        shape (tuple): ``(members, components, NX)``, components 2 for coupled pairs,
            NX a length ``holds`` takes.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        int or None: The count, for ``LineStep``.
    """
    threads = available_threads()
    if shape[0] >= threads and not _switched_off():
        return threads
    else:
        return _choice(backend, shape, dtype)


def _switched_off() -> bool:
    """Whether ``NLSE_CPU_BLOCKING=0`` keeps every run on the unblocked step."""
    return os.environ.get("NLSE_CPU_BLOCKING", "1") == "0"


def _choice(backend: Any, shape: tuple, dtype: np.dtype) -> Any:
    """Return ``_step_for``'s step of a grid or lines, settled on the first ask."""
    if _switched_off():
        return None
    threads = available_threads()
    settled = _settled_key(shape, dtype, threads)
    if settled not in _SETTLED:
        if settled in _BUSY_UNTIL and time.monotonic() < _BUSY_UNTIL[settled]:
            return None
        force = tuning_cache.forced_tuning()
        _settle(backend, shape, dtype, threads, force, TUNE_ON_FIRST_RUN or force)
    return _SETTLED.get(settled)


def settled_step(shape: tuple, dtype: np.dtype) -> BlockedStep | SpectralStep | None:
    """Return the step this process has settled on for a grid, measuring nothing."""
    return _SETTLED.get(_settled_key(shape, dtype, available_threads()))


def awaits_tuning(shape: tuple, dtype: np.dtype) -> bool:
    """Whether a grid runs unblocked only while another process tunes it.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        bool: True if ``blocked_step`` deferred it and it has not settled since:
            its 2D transforms' count is not cached yet.
    """
    settled = _settled_key(shape, dtype, available_threads())
    return settled in _BUSY_UNTIL and settled not in _SETTLED


def fft_threads(shape: tuple, dtype: np.dtype) -> int:
    """Return the threads a grid's 2D transforms split over: its entry's, else the pool's.

    Read from the entry this process settled, else from the cache; nothing is
    measured here.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        int: The count tuned on a pool of this size (``_fft_key``);
            ``cpu_fft.pool_threads()`` without one.
    """
    pool = cpu_fft.pool_threads()
    settled = _settled_key(shape, dtype, pool)
    if settled in _FFT_THREADS:
        return _FFT_THREADS[settled]
    path = tuning_cache.cache_path(get_blocking_cache_path, LABEL)
    entries = (
        {}
        if path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME)
    )
    entry = entries.get(_fft_key(shape, dtype, pool), {})
    if _fft_usable(entry, pool):
        return entry["fft_threads"]
    else:
        return pool  # no entry yet for this pool, or none usable
