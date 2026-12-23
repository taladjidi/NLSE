"""The CPU split step in three passes over the field, on the core's pool.

A 2D transform reads and writes the whole field once per axis, and the
propagator and the nonlinear step are a pass each on top. Done by blocks small
enough to stay in cache, the step is three passes: the forward transform of
each row; then, per band of columns, the column transforms with the propagator
applied between them; then the inverse transform of each row with the
nonlinear step on its way out. complex64 steps by increment: the transforms
run on a buffer of the step's own, copied from the field, and the third pass
adds it to the field (``NLSE._steps_by_increment``). It ran 1.21-1.56x as fast
as the unblocked step on an M3 Max and 1.49-1.87x on a Ryzen 3 4100, at
1024x1024 to 4096x4096, complex64 and complex128; the block, the shares and
the gather's tile that win differ by machine, so they are measured on each
(``NLSE/backends/cpu_tuning.py``, ``docs/optimization-log.md``). The same
passes with no nonlinear step are the linear step alone (``BlockedStep.linear``),
taken plane by plane where the nonlinear step is not one pass: a coupled field's
components, a non-local or chi(I) medium, a batch.

The step is one call into libnlse_cpu (``nlse_cpu_blocked_step`` in
``native/cpu/include/nlse_cpu_fft.h``): its passes run on the core's pool, each
task a static share of rows or of bands of columns, with single-row staged FFTW
plans. One step runs at a time per ``BlockedStep``: its scratch is its own.
On x86-64 the column pass may write the field back past the caches, which won
1.3x at 1024x1024 on a Ryzen 3 4100; at 512x512 plain stores on padded scratch
won 1.12x: the tuner times both stores per grid.
"""

import math
import mmap
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager

import numpy as np

from ..backends.cpu_fft import STAGED, WISDOM_ONLY, NativeTransform
from .cpu import _DOUBLE, _INT, _LIB, _POINTER, _SIZE, _bind_widths, _check, _potential

# The fileno mmap takes for memory backed by no file:
# https://docs.python.org/3/library/mmap.html#mmap.mmap
ANONYMOUS = -1
# B the tuner may let each scratch row run past NY (cpu_tuning keeps it where
# it wins). Pads of 64-384 B timed within 10% of each other at 2048x2048 and
# 4096x4096 on an M3 Max and a Ryzen 3 4100 (``docs/optimization-log.md``);
# why the M3 gains is not verified.
PAD_BYTES = 128
# Rows of the field each column of a band is gathered by, the tuner's candidates
# (cpu_tuning keeps the fastest). 8 won all 6 grids on a Ryzen 3 4100, where 16
# took 1.51x the step at 4096x4096 complex128; 16 won 4 of 6 on an M3 Max. Row
# by row took up to 1.21x the faster tile's step (docs/optimization-log.md).
TILES = (8, 16)
# Factors a step takes (nlse_cpu_blocked_step_* in nlse_cpu_fft.h): complex128
# multiplies by (rows, columns); complex64 steps by increment, adding offsets.
PRODUCT_FACTORS = 2
INCREMENT_FACTORS = 3
# Whether this library's column pass can store past the caches (x86-64's movnti):
# where it cannot, a streamed step stores plainly and the tuner keeps plain.
STREAMED_STORES = _LIB.nlse_cpu_blocked_streams() == 1
_STEP = _bind_widths(
    "nlse_cpu_blocked_step",
    _POINTER,  # field
    *(_SIZE,) * 5,  # ny, nx, rows, parts, tile
    *(_POINTER,) * 5,  # the row and column plans, forward and inverse; scratch
    _SIZE,  # width
    *(_POINTER,) * 5,  # row_factor, column_factor, potential, increment, offset
    *(_INT,) * 2,  # complex_potential, streamed
    *(_DOUBLE,) * 4,  # dz, alpha, g, Isat
)
# The same passes with no nonlinear step: the linear step of one plane.
_LINEAR = _bind_widths(
    "nlse_cpu_blocked_linear",
    _POINTER,  # field
    *(_SIZE,) * 5,  # ny, nx, rows, parts, tile
    *(_POINTER,) * 5,  # the row and column plans, forward and inverse; scratch
    _SIZE,  # width
    *(_POINTER,) * 4,  # row_factor, column_factor, increment, offset
    _INT,  # streamed
)


def _private_mapping(size: int) -> mmap.mmap:
    """Return ``size`` B of fresh anonymous memory, private to this process.

    Private wherever a process forks: mmap's default is shared, and a child
    would then write the scratch its parent is stepping on. No huge pages are
    asked for: on a Ryzen 3 4100 they made a block larger than the L2 2.3x
    slower and changed nothing for the others (``docs/optimization-log.md``).

    Args:
        size (int): Bytes to map.

    Returns:
        mmap.mmap: The mapping, unmapped once nothing views it.
    """
    if sys.platform == "win32":
        return mmap.mmap(ANONYMOUS, size)  # shared, with no fork to share it over
    return mmap.mmap(ANONYMOUS, size, access=mmap.ACCESS_COPY)


def _require(array: np.ndarray, shape: tuple, dtype: np.dtype, name: str) -> None:
    """Raise ValueError unless ``array`` is C-contiguous, of ``shape`` and ``dtype``.

    The step's passes read and write by raw address: a mismatch would overrun.
    """
    if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
        raise ValueError(
            f"blocked step: {name} is {array.shape} {array.dtype}; the step takes "
            f"a C-contiguous {shape} {dtype}"
        )
    else:
        return


def _scratch(count: int, shape: tuple, dtype: np.dtype) -> np.ndarray:
    """Return ``count`` blocks of ``shape`` in a mapping of their own.

    Not ``np.empty``: malloc hands back pages in the order earlier arrays left
    them, and a block the size of a cache then misses in it, 27 to 41 ms a step
    from one process to the next (``docs/optimization-log.md``).

    Args:
        count (int): Blocks, one per thread.
        shape (tuple of int): Shape of each.
        dtype (np.dtype): Their dtype.

    Returns:
        np.ndarray: ``(count, *shape)`` of zeros, starting on a page boundary.
    """
    size = count * math.prod(shape) * np.dtype(dtype).itemsize
    return np.frombuffer(_private_mapping(size), dtype).reshape(count, *shape)


def require_factors(factors: tuple, shape: tuple, dtype: np.dtype, prefix: str) -> None:
    """Raise ValueError unless one (sub-)step's factors are a grid's.

    The passes read by raw address: a mismatch would overrun.

    Args:
        factors (tuple): Row factor, column factor and, in complex64, offsets.
        shape (tuple): The grid, (NY, NX).
        dtype (np.dtype): The field's dtype.
        prefix (str): The step's name, for the message.
    """
    expected = INCREMENT_FACTORS if dtype == np.complex64 else PRODUCT_FACTORS
    if len(factors) != expected:
        raise ValueError(
            f"{prefix}: {dtype} takes {expected} factors, not {len(factors)}"
        )
    names = ("row factor", "column factor", "offsets")
    for factor, count, name in zip(factors, (*shape, shape[1]), names):
        _require(factor, (count,), dtype, name)


def increment_buffer(
    given: np.ndarray | None, shape: tuple, dtype: np.dtype
) -> np.ndarray | None:
    """Return complex64's B of A + B: ``given``, checked, or a mapping of its own.

    complex128 multiplies in place and takes none.

    Args:
        given (np.ndarray or None): A buffer to share, or None to map one.
        shape (tuple): ``(NY, NX)`` of the field.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        np.ndarray or None: The buffer, C-contiguous, of ``shape`` and ``dtype``;
            None at complex128.

    Raises:
        ValueError: If a buffer is given at complex128, or is not of ``shape``
            and ``dtype``, C-contiguous and writable.
    """
    if dtype != np.complex64:
        if given is not None:
            raise ValueError(f"blocked step: {dtype} takes no increment buffer")
        else:
            return None
    elif given is None:
        return _scratch(1, shape, dtype)[0]
    else:
        _require(given, shape, dtype, "the increment buffer")
        if not given.flags.writeable:
            raise ValueError("blocked step: the increment buffer is read-only")
        else:
            return given


class BlockedStep:
    """A linear-then-nonlinear split step on one grid, in three blocked passes.

    Called, it takes the split step; ``linear`` takes its linear part alone.

    Args:
        shape (tuple of int): ``(NY, NX)`` of the field.
        dtype (np.dtype): Complex dtype of the field.
        rows (int): Rows per block in the row passes, and columns per band in the column
            pass.
        threads (int): Shares each pass is cut into, one pool task each.
        pad_bytes (int, optional):
            Bytes each column-pass scratch row runs past NY, a multiple of the
            dtype's size: 0 or ``PAD_BYTES``. The step is the same to the bit.
        wisdom (str, optional):
            FFTW's wisdom holding the staged row plans of NX and NY points, as
            ``cpu_wisdom.row_wisdom`` returns it; by default this machine's, from
            its file in the cache directory.
        tile (int, optional):
            Rows the gather reads each column by, one of ``TILES``. The step is
            the same to the bit.
        streamed (bool, optional):
            Whether the column pass writes the field back past the caches, where
            ``STREAMED_STORES``; plainly elsewhere. The step is the same to the bit.
        increment (np.ndarray, optional):
            complex64's field-sized buffer of the increment, C-contiguous, to share
            with other steps of the grid that never run at once (the tuner's
            candidates); by default a mapping of its own, from its first step to
            ``release``. None at complex128.

    Raises:
        ValueError: An increment at complex128, or not of the field's shape and
            dtype.
    """

    def __init__(
        self,
        shape: tuple,
        dtype: np.dtype,
        rows: int,
        threads: int,
        pad_bytes: int = 0,
        wisdom: str | None = None,
        tile: int = TILES[0],
        *,
        streamed: bool = False,
        increment: np.ndarray | None = None,
    ) -> None:
        ny, nx = shape
        dtype = np.dtype(dtype)
        self.rows = rows
        self.threads = threads
        self.pad_bytes = pad_bytes
        self.tile = tile
        self.streamed = streamed
        if wisdom is None:
            # Here, not at the top: cpu_wisdom imports cpu_tuning, which imports this.
            from ..backends import cpu_wisdom

            wisdom = cpu_wisdom.row_wisdom(shape, dtype)
        self.wisdom = wisdom
        planner = WISDOM_ONLY | STAGED  # the wisdom holds them: planned in milliseconds
        # One plan serves every task: FFTW's new-array execute is thread-safe.
        self._plans = [
            NativeTransform((1, n), (n, 1), (1,), dtype, forward, 1, planner, wisdom)
            for n in (nx, ny)
            for forward in (True, False)
        ]
        self.shape = (ny, nx)
        self.dtype = dtype
        self._width = ny + pad_bytes // dtype.itemsize
        # One block per share, by its index: an empty share may fall between two.
        self._scratch = _scratch(threads, (rows, self._width), dtype)
        # Whether the step takes an increment, and lends it.
        self.lends_increment = dtype == np.complex64
        # A given buffer is checked now; its own is mapped by ``_mapped``.
        self.increment = (
            None
            if increment is None
            else increment_buffer(increment, self.shape, dtype)
        )
        self._step = _STEP[dtype]
        self._linear = _LINEAR[dtype]
        self._lock = threading.Lock()

    def __call__(
        self,
        field: np.ndarray,
        factors: tuple,
        V: np.ndarray | None,
        nonlinear: tuple,
    ) -> np.ndarray:
        """Take the step in place, after any other thread's step on this one.

        Args:
            field (np.ndarray): C-contiguous ``(NY, NX)`` field, modified in place.
            factors (tuple): ``(rows, columns)``: ``(NY,)``, the propagator's
                factor along y, carrying 1/N, and ``(NX,)``, its factor along x.
                At complex64 ``(rows, columns, offsets)`` of ``P - 1``, whose
                factor is ``(rows + offsets[x]) columns[x]`` (``NLSE.solvers.nlse``).
            V (np.ndarray or None): Pre-scaled potential of the field's shape, or None.
            nonlinear (tuple): ``(dz, alpha, g, Isat)`` as floats.

        Returns:
            np.ndarray: The field.

        Raises:
            ValueError: If the field or a factor is not of this step's shape, width or
                layout, factors not three at complex64 and two at complex128, or the
                field is read-only.
        """
        self._require_operands(field, factors)
        if V is None:
            potential, complex_potential = None, 0
        else:
            V, complex_potential = _potential(V, field, "blocked step")
            potential = V.ctypes.data
        # Locked from the increment's address to the last use of it: see release.
        with self._lock:
            arguments = self._arguments(
                field, factors, potential, complex_potential, nonlinear
            )
            status = self._step(*arguments)
        _check(status, "blocked step")
        return field

    def linear(self, field: np.ndarray, factors: tuple) -> np.ndarray:
        """Take the linear part of the step alone, in place, as ``__call__`` does.

        Args:
            field (np.ndarray): C-contiguous ``(NY, NX)`` field, modified in place.
            factors (tuple): The propagator's factors, as ``__call__`` takes them.

        Returns:
            np.ndarray: The field.

        Raises:
            ValueError: As ``__call__``.
        """
        self._require_operands(field, factors)
        with self._lock:
            status = self._linear(*self._linear_arguments(field, factors))
        _check(status, "blocked step")
        return field

    @contextmanager
    def held(self) -> Generator[np.ndarray | None]:
        """Hold this step: no other thread steps on it, or uses its increment.

        Yields:
            np.ndarray or None: The increment's buffer; None at complex128.
        """
        with self._lock:
            yield self._mapped()

    def release(self) -> None:
        """Free the increment until the next step, unless one is on it now."""
        if self._lock.acquire(blocking=False):
            try:
                self.increment = None
            finally:
                self._lock.release()

    def _mapped(self) -> np.ndarray | None:
        """Return the increment, mapped if need be; the caller holds the lock."""
        if self.increment is None and self.lends_increment:
            self.increment = increment_buffer(None, self.shape, self.dtype)
        return self.increment

    def _require_operands(self, field: np.ndarray, factors: tuple) -> None:
        """Raise ValueError unless the field and factors are this step's to take.

        The passes read and write by raw address: a mismatch would overrun.
        """
        _require(field, self.shape, self.dtype, "field")
        if not field.flags.writeable:
            raise ValueError("blocked step: the field is read-only")
        require_factors(factors, self.shape, self.dtype, "blocked step")

    def _arguments(
        self,
        field: np.ndarray,
        factors: tuple,
        potential: int | None,
        complex_potential: int,
        nonlinear: tuple,
    ) -> tuple:
        """Return ``nlse_cpu_blocked_step``'s arguments, in its order, for a step."""
        return (
            *self._layout(field.ctypes.data),
            factors[0].ctypes.data,
            factors[1].ctypes.data,
            potential,
            *self._spectrum(factors),
            complex_potential,
            int(self.streamed),
            *nonlinear,
        )

    def _linear_arguments(self, field: np.ndarray, factors: tuple) -> tuple:
        """Return ``nlse_cpu_blocked_linear``'s arguments, in its order."""
        return (
            *self._layout(field.ctypes.data),
            factors[0].ctypes.data,
            factors[1].ctypes.data,
            *self._spectrum(factors),
            int(self.streamed),
        )

    def _layout(self, field: int) -> tuple:
        """Return the native passes' leading arguments: the field, grid and plans.

        Args:
            field (int): Address of the field, checked of this step's shape.
        """
        return (
            field,
            *self.shape,
            self.rows,
            self.threads,
            self.tile,
            *(plan._handle for plan in self._plans),
            self._scratch.ctypes.data,
            self._width,
        )

    def _spectrum(self, factors: tuple) -> tuple:
        """Return ``(increment, offset)``: complex64's buffer and offsets, else nulls."""
        increment = self._mapped()
        if increment is None:  # complex128: it lends none
            return (None, None)
        else:
            return (increment.ctypes.data, factors[2].ctypes.data)
