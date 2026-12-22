"""The CPU split step and RK4 on power-of-two grids, held transformed along x.

The blocked step (``cpu_blocked``) takes three passes over the field a step: the
rows forward, the columns there and back with the propagator between, the rows
back. The rows' transform back and the next step's forward are neighbours, with
only the nonlinear step between, so a run that keeps the field transformed
along x takes two: the columns, then the rows back, stepped and forward. A run
opens and closes on a pass over the rows of its own, so one step alone costs
the three passes of the blocked step (``docs/optimization-log.md``, "The CPU
split step held in the mixed domain").

The transforms are the library's own (``native/cpu/kernels_transform.h``):
between a forward transform and its inverse no frequency need be in order, which
FFTW's plans always put it in. They take powers of two; FFTW and the blocked step
keep the other grids. complex64 steps by increment, as there: a run of several
steps adds each to the transformed field, a run of one step each sub-step to the
field itself.

An RK4 stage is the same two passes: its field's rows back, their nonlinear
slope and that forward, then the columns, which add the linear slope and leave
the next stage's field, so a step takes eight.
"""

import ctypes
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .cpu import _DOUBLE, _INT, _LIB, _POINTER, _SIZE, _bind, _check, _potential
from .cpu_blocked import INCREMENT_FACTORS, PRODUCT_FACTORS, _require

# NLSE_CPU_SPECTRAL_* of native/cpu/include/nlse_cpu_spectral.h.
MIN_POINTS = 64
MAX_SUBSTEPS = 3


class _Run(ctypes.Structure):
    """``nlse_cpu_spectral_run`` of nlse_cpu_spectral.h, field for field."""

    _fields_ = [
        ("n_steps", _SIZE),
        ("substeps", _SIZE),
        ("rows", _POINTER * MAX_SUBSTEPS),
        ("columns", _POINTER * MAX_SUBSTEPS),
        ("offsets", _POINTER * MAX_SUBSTEPS),
        ("lengths", (_DOUBLE * 2) * MAX_SUBSTEPS),
        ("opening", _DOUBLE),
        ("closing", _DOUBLE * 2),
        ("potential", _POINTER),
        ("complex_potential", _INT),
        ("alpha", _DOUBLE),
        ("g", _DOUBLE),
        ("isat", _DOUBLE),
    ]


class _RK4Run(ctypes.Structure):
    """``nlse_cpu_spectral_rk4_run`` of nlse_cpu_spectral.h, field for field."""

    _fields_ = [
        ("n_steps", _SIZE),
        ("h", _DOUBLE),
        ("rows", _POINTER),
        ("offsets", _POINTER),
        ("potential", _POINTER),
        ("complex_potential", _INT),
        ("alpha", _DOUBLE),
        ("g", _DOUBLE),
        ("isat", _DOUBLE),
    ]


_EXECUTE = _bind("nlse_cpu_spectral_execute", _POINTER, _POINTER, ctypes.POINTER(_Run))
_RK4 = _bind("nlse_cpu_spectral_rk4", _POINTER, _POINTER, ctypes.POINTER(_RK4Run))
_LIB.nlse_cpu_spectral_create.argtypes = (_SIZE,) * 4
_LIB.nlse_cpu_spectral_create.restype = _POINTER
_LIB.nlse_cpu_spectral_destroy.argtypes = (_POINTER,)
_LIB.nlse_cpu_spectral_destroy.restype = None


@dataclass(frozen=True)
class Program:
    """The steps of a run: what each does, whatever the field and the medium.

    ``factors`` holds the propagator's of each linear sub-step, in order, as
    ``BlockedStep`` takes them. ``lengths`` holds the lengths of the two
    nonlinear steps after each, the second 0 for none; ``opening`` is the length
    before the first, 0 for none, and ``closing`` the two after the run's last
    sub-step, in place of its own.
    """

    factors: tuple
    lengths: tuple
    opening: float
    closing: tuple


@dataclass(frozen=True)
class RK4Program:
    """The RK4 steps of a run: ``delta_z`` and the linear operator.

    ``terms`` is ``(rows, offsets)``, ny and nx complex in FFT order, the
    operator ``rows[ky] + offsets[kx]`` with the transforms' 1/N in it.
    """

    terms: tuple
    delta_z: float


def holds(shape: tuple) -> bool:
    """Whether a ``SpectralStep`` takes the grid: powers of two, ``MIN_POINTS`` or more."""
    return all(n >= MIN_POINTS and n & (n - 1) == 0 for n in shape)


class SpectralStep:
    """Split or RK4 steps on one grid, held transformed along x from one to the next.

    ``run`` and ``rk4`` take several; called, or by ``linear``, it takes one as a
    ``BlockedStep`` does. One run at a time per ``SpectralStep``: from its first
    to ``release`` it holds the transformed field, a field-sized buffer, and the
    scratch of every thread; from its first ``rk4`` on, three more buffers of the
    field's size. A run they cannot be allocated for raises MemoryError, the field
    untouched.

    Args:
        shape (tuple of int): ``(NY, NX)`` of the field, which ``holds`` takes.
        dtype (np.dtype): Complex dtype of the field.
        threads (int): Shares each pass is cut into, one pool task each.

    Raises:
        ValueError: If the library takes no plan of the grid.
    """

    # The step's buffers are its own: none for the unblocked step to share.
    lends_increment = False

    def __init__(self, shape: tuple, dtype: np.dtype, threads: int) -> None:
        self._handle = None
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.threads = threads
        if not holds(self.shape) or threads < 1:
            raise ValueError(f"no spectral step on {shape} with {threads} threads")
        self._lock = threading.Lock()

    def __del__(self) -> None:
        """Free the plan, if one was made."""
        self._destroy()

    def release(self) -> None:
        """Free the buffers until the next run, unless a run is on them now."""
        if self._lock.acquire(blocking=False):
            try:
                self._destroy()
            finally:
                self._lock.release()

    def _destroy(self) -> None:
        """Free the library's plan, if there is one."""
        handle, self._handle = self._handle, None
        if handle is not None:
            _LIB.nlse_cpu_spectral_destroy(handle)

    def __call__(
        self,
        field: np.ndarray,
        factors: tuple,
        V: np.ndarray | None,
        nonlinear: tuple,
    ) -> np.ndarray:
        """Take one linear then nonlinear step in place, as ``BlockedStep.__call__``."""
        dz, *medium = nonlinear
        program = Program((factors,), ((dz, 0.0),), 0.0, (dz, 0.0))
        return self.run(field, program, V, tuple(medium), 1)

    def linear(self, field: np.ndarray, factors: tuple) -> np.ndarray:
        """Take one linear step alone, in place, as ``BlockedStep.linear``."""
        program = Program((factors,), ((0.0, 0.0),), 0.0, (0.0, 0.0))
        return self.run(field, program, None, (0.0, 0.0, np.inf), 1)

    def run(
        self,
        field: np.ndarray,
        program: Program,
        V: np.ndarray | None,
        medium: tuple,
        n_steps: int,
    ) -> np.ndarray:
        """Take ``n_steps`` steps of ``program`` in place, after any other thread's run.

        Args:
            field (np.ndarray): C-contiguous ``(NY, NX)`` field, modified in place.
            program (Program): What each step does.
            V (np.ndarray or None): Pre-scaled potential of the field's shape, or None.
            medium (tuple): ``(alpha, g, Isat)`` as floats.
            n_steps (int): Steps, 1 or more.

        Returns:
            np.ndarray: The field.

        Raises:
            ValueError: If the field or a factor is not of this step's shape, width or
                layout, factors not three at complex64 and two at complex128, or the
                field is read-only.
            MemoryError: If its buffers cannot be allocated: the field is untouched.
            RuntimeError: If the library refuses the run, or fails in it.
        """
        run = _Run(n_steps=n_steps, substeps=len(program.factors))
        run.opening, run.closing = program.opening, program.closing
        for k, factors in enumerate(program.factors):
            self._require_factors(factors)
            run.lengths[k] = program.lengths[k]
            for into, factor in zip((run.rows, run.columns, run.offsets), factors):
                into[k] = factor.ctypes.data
        return self._execute(_EXECUTE, run, field, V, medium)

    def rk4(
        self,
        field: np.ndarray,
        program: RK4Program,
        V: np.ndarray | None,
        medium: tuple,
        n_steps: int,
    ) -> np.ndarray:
        """Take ``n_steps`` RK4 steps in place: arguments and errors as ``run``'s."""
        rows, offsets = program.terms
        _require(rows, self.shape[:1], self.dtype, "row term")
        _require(offsets, self.shape[1:], self.dtype, "column term")
        run = _RK4Run(n_steps=n_steps, h=program.delta_z)
        run.rows, run.offsets = rows.ctypes.data, offsets.ctypes.data
        return self._execute(_RK4, run, field, V, medium)

    def _execute(
        self,
        entry: Callable,
        run: _Run | _RK4Run,
        field: np.ndarray,
        V: np.ndarray | None,
        medium: tuple,
    ) -> np.ndarray:
        """Give ``run`` the medium and call ``entry`` on the field, as ``run`` says."""
        _require(field, self.shape, self.dtype, "field")
        if not field.flags.writeable:
            raise ValueError("spectral step: the field is read-only")
        run.alpha, run.g, run.isat = medium
        if V is not None:
            V, run.complex_potential = _potential(V, field, "spectral step")
            run.potential = V.ctypes.data
        with self._lock:
            if self._handle is None:
                self._handle = _LIB.nlse_cpu_spectral_create(
                    *self.shape, self.dtype.itemsize, self.threads
                )
            if self._handle is None:
                raise MemoryError(f"spectral step: no memory for a {self.shape} grid")
            status = entry(self._handle, field.ctypes.data, ctypes.byref(run))
        _check(status, "spectral step")
        return field

    def _require_factors(self, factors: tuple) -> None:
        """Raise ValueError unless one sub-step's factors are this grid's.

        The passes read by raw address: a mismatch would overrun.
        """
        single = self.dtype == np.complex64
        expected = INCREMENT_FACTORS if single else PRODUCT_FACTORS
        if len(factors) != expected:
            raise ValueError(
                f"spectral step: {self.dtype} takes {expected} factors, "
                f"not {len(factors)}"
            )
        names = ("row factor", "column factor", "offsets")
        for factor, count, name in zip(factors, (*self.shape, self.shape[1]), names):
            _require(factor, (count,), self.dtype, name)
