"""The CPU backend's transforms, on the native core's FFTW (``native/cpu/fft.cpp``).

A ``NativeTransform`` is one FFTW plan: a layout, a direction and a thread
count, executed in place on any array of that layout. A MEASURE plan hands
back the wisdom it learned (``learned``), which ``cpu_wisdom`` keeps on disk. ctypes releases the GIL
around every call (https://docs.python.org/3/library/ctypes.html, ``CDLL``),
so the blocked step's threads transform their rows side by side, each through
the same plan: FFTW's new-array execute is thread-safe.
"""

import ctypes
from functools import cache

import numpy as np

from .._native import load_library

# Status codes, element types, directions and planners (include/nlse_cpu_fft.h).
OK = 0
STATUS_NAMES = {
    -1: "an argument out of range",
    -2: "FFTW made no plan",
    -3: "no memory",
    -4: "no wisdom for this plan",
}
# What each status raises; RuntimeError for any other.
STATUS_ERRORS = {-3: MemoryError, -4: LookupError}
PRECISIONS = {np.dtype(np.complex64): 0, np.dtype(np.complex128): 1}
FORWARD = -1
BACKWARD = 1
ESTIMATE = 0
MEASURE = 1
WISDOM_ONLY = 2
# OR'd into a planner: one contiguous axis, each row copied into the thread's
# buffer and transformed from there back into the array.
STAGED = 4

# Bytes nlse_cpu_fft_version may write: "fftw-3.3.11-sse2-avx-avx2-avx2_128" is 34.
VERSION_BYTES = 128


def _declare(library: ctypes.CDLL) -> ctypes.CDLL:
    """Give the transform entry points of ``library`` their C signatures."""
    int64_p = ctypes.POINTER(ctypes.c_int64)
    int_p = ctypes.POINTER(ctypes.c_int)
    library.nlse_cpu_fft_plan_create.restype = ctypes.c_int
    library.nlse_cpu_fft_plan_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        int64_p,
        int64_p,
        ctypes.c_int,
        int_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.nlse_cpu_fft_execute.restype = ctypes.c_int
    library.nlse_cpu_fft_execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.nlse_cpu_fft_plan_destroy.restype = ctypes.c_int
    library.nlse_cpu_fft_plan_destroy.argtypes = [ctypes.c_void_p]
    library.nlse_cpu_fft_version.restype = ctypes.c_int
    library.nlse_cpu_fft_version.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    library.nlse_cpu_fft_free_string.restype = None
    library.nlse_cpu_fft_free_string.argtypes = [ctypes.c_void_p]
    library.nlse_cpu_threads.restype = ctypes.c_int
    library.nlse_cpu_threads.argtypes = []
    return library


@cache
def _library() -> ctypes.CDLL:
    """Return ``libnlse_cpu``, loaded and declared on first use."""
    return _declare(load_library("cpu"))


def _check(status: int, what: str) -> None:
    """Raise for a status other than OK, naming the call and the status."""
    if status != OK:
        error = STATUS_ERRORS.get(status, RuntimeError)
        raise error(f"{what}: {STATUS_NAMES.get(status, status)}")
    else:
        pass  # the call succeeded


def version() -> str:
    """Return FFTW's version and SIMD flavours, ``fftw-3.3.11-neon`` say."""
    buffer = ctypes.create_string_buffer(VERSION_BYTES)
    _check(
        _library().nlse_cpu_fft_version(buffer, VERSION_BYTES), "nlse_cpu_fft_version"
    )
    return buffer.value.decode()


def pool_threads() -> int:
    """Return the threads of the core's pool, which a threaded plan runs on."""
    return _library().nlse_cpu_threads()


def _taken_string(address: int | None) -> str | None:
    """Return the C string at ``address``, freed, or None for NULL."""
    if not address:
        return None
    try:
        return ctypes.string_at(address).decode()
    finally:
        _library().nlse_cpu_fft_free_string(address)


class NativeTransform:
    """An in-place, unnormalized FFTW transform of one array layout.

    Parameters
    ----------
    shape : tuple of int
        Shape of the arrays transformed.
    strides : tuple of int
        Their strides, in elements, each positive.
    axes : tuple of int
        Axes transformed, each in ``range(len(shape))``; the others are looped.
    dtype : np.dtype
        complex64 or complex128.
    forward : bool
        True for the forward transform, False for the unnormalized inverse.
    threads : int
        Threads FFTW splits one execution over.
    planner : int
        ``ESTIMATE``, ``MEASURE`` or ``WISDOM_ONLY``, ``| STAGED`` for rows
        of one contiguous axis, staged through the calling thread's buffer.
    wisdom : str or None
        FFTW wisdom imported for the plan, as ``learned`` holds it.

    Attributes
    ----------
    threads : int
        As given: the threads FFTW splits one execution over.
    learned : str or None
        For ``MEASURE``, the wisdom after planning: ``wisdom`` and what this
        plan measured. None for the other planners.

    Raises
    ------
    ValueError
        If the dtype is not complex64 or complex128.
    MemoryError
        If there is no memory to plan with.
    LookupError
        For ``WISDOM_ONLY``, if ``wisdom`` holds no plan for this transform.
    RuntimeError
        If the library refuses the layout or makes no plan.
    """

    def __init__(
        self,
        shape: tuple,
        strides: tuple,
        axes: tuple,
        dtype: np.dtype,
        forward: bool,
        threads: int,
        planner: int = ESTIMATE,
        wisdom: str | None = None,
    ) -> None:
        self.dtype = np.dtype(dtype)
        if self.dtype not in PRECISIONS:
            raise ValueError(f"FFTW transforms complex64 or complex128, not {dtype}")
        self.shape = tuple(shape)
        self.threads = threads
        ndim = len(self.shape)
        handle = ctypes.c_void_p()
        learned = ctypes.c_void_p()
        status = _library().nlse_cpu_fft_plan_create(
            PRECISIONS[self.dtype],
            ndim,
            (ctypes.c_int64 * ndim)(*self.shape),
            (ctypes.c_int64 * ndim)(*strides),
            len(axes),
            (ctypes.c_int * len(axes))(*axes),
            FORWARD if forward else BACKWARD,
            planner,
            threads,
            None if wisdom is None else wisdom.encode(),
            ctypes.byref(learned) if planner & ~STAGED == MEASURE else None,
            ctypes.byref(handle),
        )
        self.learned = _taken_string(learned.value)
        _check(status, f"planning {self.shape} {self.dtype} over {axes}")
        self._handle = handle
        self._execute = _library().nlse_cpu_fft_execute

    def __call__(self, array: np.ndarray) -> np.ndarray:
        """Transform ``array``, of the planned layout, in place, and return it."""
        _check(self._execute(self._handle, array.ctypes.data), "nlse_cpu_fft_execute")
        return array

    def __del__(self) -> None:
        """Free the plan, if one was made."""
        handle = getattr(self, "_handle", None)
        if handle is not None:
            _library().nlse_cpu_fft_plan_destroy(handle)
        else:
            pass  # planning failed: nothing to free


def contiguous_strides(shape: tuple) -> tuple:
    """Return the strides, in elements, of a C-contiguous array of ``shape``."""
    strides = []
    step = 1
    for n in reversed(shape):
        strides.append(step)
        step *= n
    return tuple(reversed(strides))
