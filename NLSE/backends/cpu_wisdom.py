"""FFTW's wisdom on disk, so that a grid is measured once per machine, not per process.

A MEASURE plan times candidate algorithms on scratch: seconds at 4096x4096
(docs/backends.md, "The CPU transform"). What it learned, FFTW's wisdom, is
kept in ``fftw_wisdom/`` in the cache directory, one file per FFTW build
(version and SIMD flavours), precision, thread count and processor, and a
later process plans from it in milliseconds. Plans from the same wisdom are
the same plans, so the same cache gives the same bits; another machine, or a
deleted cache, may measure another plan, whose round-off differs.

The blocked step's staged row plans have files of their own, per row
length: the tuner keeps there the fastest of ``ROW_CANDIDATES`` plans timed
in the step, as MEASURE's plans differ by up to 5% from one planning to the
next (docs/optimization-log.md).

``NLSE_FORCE_TUNING=1`` measures each file again, once per process, and
replaces it. One process measures into a 2D file at a time, through its
lock; the others plan from what it held and leave it alone. A row file is
written whole, by the tuner or for a grid it lacks, and takes no lock.
"""

import os
from pathlib import Path

import numpy as np

from ..utils import get_cache_dir, say, write_text_atomically
from . import cpu_fft, cpu_tuning

# The directory of the wisdom files, in the cache directory, and the suffix
# of the lock beside each file the process measuring into it holds.
WISDOM_DIR = "fftw_wisdom"
LOCK_SUFFIX = ".lock"

# Points transformed past which planning without wisdom is announced: from
# 1024x1024, where it takes a second or more (docs/backends.md).
ANNOUNCE_POINTS = 1024 * 1024

# Row plans the tuner measures from no wisdom and times in the blocked step,
# keeping the fastest. 5 plans of a row of 4096 complex64 on a Ryzen 3 4100
# spread by 4.1-5.0%, the same plan timed again by 0.3-0.6%; 0.1-0.3 s each.
ROW_CANDIDATES = 5

# The files written under NLSE_FORCE_TUNING=1 in this process, measured again.
_FORCED: set[Path] = set()


def wisdom_path(dtype: np.dtype, threads: int, lengths: tuple = ()) -> Path | None:
    """Return the wisdom file of a precision and thread count on this machine.

    Parameters
    ----------
    dtype : np.dtype
        complex64 or complex128.
    threads : int
        Threads the plans run on.
    lengths : tuple, optional
        The row lengths of staged row plans, whose file this is; () for the
        others' file.

    Returns
    -------
    Path or None
        In ``fftw_wisdom/`` in the cache directory; None, after saying so,
        where that directory cannot be made.
    """
    system, machine, cpu = cpu_tuning._processor()
    rows = "".join(f"-row{n}" for n in lengths)
    name = f"{cpu_fft.version()}-{dtype.name}-t{threads}{rows}-{system}-{machine}-{cpu}.txt"
    try:
        directory = get_cache_dir() / WISDOM_DIR
        directory.mkdir(exist_ok=True)
    except OSError as e:
        say(f"FFTW wisdom cannot be kept ({e}): every process measures again.")
        return None
    return directory / name


def _forcing() -> bool:
    """Whether ``NLSE_FORCE_TUNING=1`` asks for every file to be measured again."""
    return os.environ.get("NLSE_FORCE_TUNING", "0") == "1"


def _read(path: Path | None) -> str | None:
    """Return a wisdom file's text, or None where it is missing or unreadable.

    Forced, a file this process has not yet written reads as missing.
    """
    if path is None or (_forcing() and path not in _FORCED):
        return None
    try:
        return path.read_text()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        say(f"Warning: unreadable FFTW wisdom, measuring again: {e}")
        return None


def _store(path: Path, learned: str | None) -> None:
    """Write the wisdom a plan learned, keeping the file whole on failure."""
    if learned is None:
        return
    try:
        write_text_atomically(path, learned)
    except OSError as e:
        say(f"FFTW wisdom cannot be kept ({e}): every process measures again.")
    else:
        if _forcing():
            _FORCED.add(path)  # measured again: read from now on
        else:
            pass  # read in any case


def _measured(
    layout: tuple, dtype: np.dtype, forward: bool, threads: int, known: str | None
) -> cpu_fft.NativeTransform:
    """Plan with MEASURE from ``known``, announcing a large grid first."""
    shape, _, axes = layout
    points = int(np.prod([shape[axis] for axis in axes]))
    if points >= ANNOUNCE_POINTS:
        say(
            f"Planning the FFTW transform of {shape} {dtype.name} on {threads} "
            "threads, once for this machine..."
        )
    else:
        pass  # planned in under a second
    return cpu_fft.NativeTransform(
        *layout, dtype, forward, threads, cpu_fft.MEASURE, known
    )


def _from_wisdom(
    layout: tuple,
    dtype: np.dtype,
    forward: bool,
    threads: int,
    known: str | None,
    staged: int = 0,
) -> cpu_fft.NativeTransform | None:
    """Return the plan ``known`` holds, in milliseconds, or None where it has none.

    ``staged`` is 0, or ``cpu_fft.STAGED`` for a staged row plan.
    """
    if known is None:
        return None
    try:
        return cpu_fft.NativeTransform(
            *layout, dtype, forward, threads, cpu_fft.WISDOM_ONLY | staged, known
        )
    except LookupError:
        return None  # this transform is not in it yet


def planned(
    layout: tuple, dtype: np.dtype, forward: bool, threads: int
) -> cpu_fft.NativeTransform:
    """Return the MEASURE plan of a transform, from the wisdom file where it has it.

    A transform the file lacks is measured, under the lock, from the file as
    it is then (another process may have written it meanwhile), and the file
    rewritten with what was learned. Without the lock it is measured and the
    file left to the process holding it.

    Parameters
    ----------
    layout : tuple
        ``(shape, strides, axes)``, as ``NativeTransform`` takes them.
    dtype : np.dtype
        complex64 or complex128.
    forward : bool
        True for the forward transform.
    threads : int
        Threads it splits over, on the core's pool: 1 to its count.

    Returns
    -------
    cpu_fft.NativeTransform
        Split over ``threads``.

    Raises
    ------
    ValueError
        If ``threads`` is below 1 or above the pool's: the pool is the cap.
    """
    pool = cpu_fft.pool_threads()
    if not 0 < threads <= pool:
        raise ValueError(f"{threads} threads: the core's pool runs 1 to {pool}")
    else:
        pass  # under the cap
    path = wisdom_path(dtype, threads)
    plan = _from_wisdom(layout, dtype, forward, threads, _read(path))
    if plan is not None:
        return plan
    if path is None:
        return _measured(layout, dtype, forward, threads, None)
    lock = path.with_name(path.name + LOCK_SUFFIX)
    if not cpu_tuning._may_measure(lock):
        return _measured(layout, dtype, forward, threads, _read(path))
    try:
        plan = _measured(layout, dtype, forward, threads, _read(path))
        _store(path, plan.learned)
    finally:
        cpu_tuning._release_lock(lock)
    return plan


def _row_lengths(shape: tuple) -> tuple:
    """Return the distinct row lengths of the blocked step on ``(NY, NX)``, sorted."""
    return tuple(sorted({int(n) for n in shape}))


def _row_layout(n: int) -> tuple:
    """Return the layout of one row of ``n`` points, as ``NativeTransform`` takes it."""
    return (1, n), (n, 1), (1,)


def _holds_rows(shape: tuple, dtype: np.dtype, known: str | None) -> bool:
    """Return whether ``known`` holds every staged row plan of the grid's step."""
    return all(
        _from_wisdom(_row_layout(n), dtype, forward, 1, known, cpu_fft.STAGED)
        is not None
        for n in _row_lengths(shape)
        for forward in (True, False)
    )


def fresh_row_wisdom(shape: tuple, dtype: np.dtype) -> str:
    """Measure the staged row plans of the grid's step from no wisdom.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        complex64 or complex128.

    Returns
    -------
    str
        The wisdom holding them: both directions, each row length.
    """
    known = None
    for n in _row_lengths(shape):
        for forward in (True, False):
            known = cpu_fft.NativeTransform(
                *_row_layout(n),
                dtype,
                forward,
                1,
                cpu_fft.MEASURE | cpu_fft.STAGED,
                known,
            ).learned
    if known is None:
        raise RuntimeError("FFTW measured the row plans and exported no wisdom")
    else:
        return known


def keep_row_wisdom(shape: tuple, dtype: np.dtype, wisdom: str) -> None:
    """Write the grid's row wisdom to its file, whole, taking no lock.

    The tuner's winner must reach the file its entry names: a lock another
    process held would drop it. Two writers leave one's whole file.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        complex64 or complex128.
    wisdom : str
        From ``fresh_row_wisdom`` or ``row_wisdom``.
    """
    path = wisdom_path(dtype, 1, _row_lengths(shape))
    if path is None:
        return
    _store(path, wisdom)


def row_wisdom(shape: tuple, dtype: np.dtype) -> str:
    """Return the wisdom of the grid's staged row plans, from its file where it has them.

    Where the file lacks them they are measured once, and kept.

    Parameters
    ----------
    shape : tuple
        ``(NY, NX)``.
    dtype : np.dtype
        complex64 or complex128.

    Returns
    -------
    str
        For ``BlockedStep``'s ``wisdom``.
    """
    path = wisdom_path(dtype, 1, _row_lengths(shape))
    known = _read(path)
    if known is not None and _holds_rows(shape, dtype, known):
        return known
    learned = fresh_row_wisdom(shape, dtype)
    known = _read(path)
    if known is not None and _holds_rows(shape, dtype, known):
        # shortcut: a tuner's winner written while these were measured is
        # kept; one written between this read and the write below is lost.
        return known
    keep_row_wisdom(shape, dtype, learned)
    return learned
