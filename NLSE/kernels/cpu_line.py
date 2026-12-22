"""The CPU split step on lines of a power of two points, a line to a thread.

A run steps each line of a batch on its own, with its own constants, so nothing
says the lines must take each step together: a thread takes one line through every
step of the run, on the library's own transforms (``native/cpu/line_isa.cpp``), and
a line that fits a core's cache never leaves it. The solver's own steps are a
call a stage of each, over the whole batch (``docs/optimization-log.md``, "A line
stays in its core").
"""

import ctypes

import numpy as np

from .cpu import _DOUBLE, _INT, _LIB, _POINTER, _SIZE, _bind, _check, _potential
from .cpu_blocked import _require
from .cpu_spectral import Program

# NLSE_CPU_LINE_MAX_SUBSTEPS of native/cpu/include/nlse_cpu_line.h.
MAX_SUBSTEPS = 3


class _Medium(ctypes.Structure):
    """``nlse_cpu_line_medium`` of nlse_cpu_line.h, field for field."""

    _fields_ = [
        ("potential", _POINTER),
        ("complex_potential", _INT),
        ("alpha", _DOUBLE),
        ("g", _DOUBLE),
        ("isat", _DOUBLE),
        ("g12", _DOUBLE),
        ("isat2", _DOUBLE),
        ("omega", _DOUBLE),
    ]


class _Run(ctypes.Structure):
    """``nlse_cpu_line_run`` of nlse_cpu_line.h, field for field."""

    _fields_ = [
        ("n_steps", _SIZE),
        ("substeps", _SIZE),
        ("factors", _POINTER * MAX_SUBSTEPS),
        ("increments", _INT),
        ("lengths", (_DOUBLE * 2) * MAX_SUBSTEPS),
        ("opening", _DOUBLE),
        ("closing", _DOUBLE * 2),
        ("members", _SIZE),
        ("media", ctypes.POINTER(_Medium)),
    ]


_ORDER = _bind("nlse_cpu_line_order", _POINTER, _POINTER, _POINTER)
_EXECUTE = _bind("nlse_cpu_line_execute", _POINTER, _POINTER, ctypes.POINTER(_Run))
_LIB.nlse_cpu_line_create.argtypes = (_SIZE,) * 4
_LIB.nlse_cpu_line_create.restype = _POINTER
_LIB.nlse_cpu_line_destroy.argtypes = (_POINTER,)
_LIB.nlse_cpu_line_destroy.restype = None


class LineStep:
    """Split steps of a batch of lines, or of coupled pairs, one run at a time.

    Args:
        nx (int): Points of a line, which ``cpu_spectral.holds`` takes.
        dtype (np.dtype): Complex dtype of the field.
        lines (list of tuple): ``(V, (alpha, g, Isat))`` per line of the field, in
            its order: V pre-scaled, of ``(nx,)``, or None. A pair's two lines follow
            one another with ``(alpha, g, Isat, g12, Isat2, omega)``: g12 and Isat2
            the other line's, omega ``rabi_coupling``'s. Their V are both of one
            dtype, or both None.
        threads (int): Pool threads a run takes at most; it takes one a member.
        components (int): Lines stepped together: 1, or 2 for pairs.

    Raises:
        ValueError: If one line of a pair has another kind of potential.
        MemoryError: If its tables and scratch cannot be allocated.
    """

    def __init__(
        self,
        nx: int,
        dtype: np.dtype,
        lines: list,
        threads: int,
        components: int = 1,
    ) -> None:
        self._handle = None
        self.shape = (nx,) if components == 1 else (components, nx)
        self.dtype = np.dtype(dtype)
        self._media = (_Medium * len(lines))()
        self._potentials = []  # the media point into them
        line = np.empty(nx, self.dtype)
        for medium, (V, (alpha, g, isat, *pair)) in zip(self._media, lines):
            medium.alpha, medium.g, medium.isat = alpha, g, isat
            if pair:
                medium.g12, medium.isat2, medium.omega = pair
            if V is not None:
                V, medium.complex_potential = _potential(V, line, "line step")
                medium.potential = V.ctypes.data
                self._potentials.append(V)
        for i in range(0, len(lines), components):
            kinds = {
                (bool(medium.potential), medium.complex_potential)
                for medium in self._media[i : i + components]
            }
            if len(kinds) > 1:
                raise ValueError("line step: a pair's potentials are of two kinds")
        self._members = len(lines) // components
        self.threads = min(threads, self._members)
        self._handle = _LIB.nlse_cpu_line_create(
            nx, self.dtype.itemsize, components, self.threads
        )
        if self._handle is None:
            raise MemoryError(f"line step: no plan of {nx} points")

    def __del__(self) -> None:
        """Free the plan, if one was made."""
        if self._handle is not None:
            _LIB.nlse_cpu_line_destroy(self._handle)

    def ordered(self, propagator: np.ndarray) -> np.ndarray:
        """Return a propagator in FFT order as a ``Program`` of this step holds it."""
        _require(propagator, self.shape, self.dtype, "propagator")
        ordered = np.empty_like(propagator)
        status = _ORDER(self._handle, propagator.ctypes.data, ordered.ctypes.data)
        _check(status, "line step")
        return ordered

    def run(self, field: np.ndarray, program: Program, n_steps: int) -> np.ndarray:
        """Take ``n_steps`` steps of ``program`` on every line, in place.

        Args:
            field (np.ndarray): C-contiguous ``(..., nx)`` field, a pair's lines side
                by side, modified in place.
            program (Program): What each step does, its factors from ``ordered``.
            n_steps (int): Steps, 1 or more.

        Returns:
            np.ndarray: The field.

        Raises:
            ValueError: If the field or a factor is not of this step's shape, width or
                layout.
            RuntimeError: If the pool could not start: nothing ran.
        """
        members = field.reshape(-1, *self.shape)
        _require(members, (self._members, *self.shape), self.dtype, "field")
        run = _Run(n_steps, len(program.factors), members=self._members)
        run.increments = self.dtype == np.complex64
        run.opening, run.closing, run.media = (
            program.opening,
            program.closing,
            self._media,
        )
        for k, factor in enumerate(program.factors):
            _require(factor, self.shape, self.dtype, "factor")
            run.factors[k], run.lengths[k] = factor.ctypes.data, program.lengths[k]
        _check(
            _EXECUTE(self._handle, field.ctypes.data, ctypes.byref(run)), "line step"
        )
        return field
