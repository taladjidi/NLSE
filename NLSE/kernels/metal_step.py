"""The native Metal step: 2D split steps on VkFFT's Metal backend.

A numpy view of ``libnlse_metal`` (``native/metal/include/nlse_metal.h``):
one context per grid, whose field, potential and propagators are shared
buffers, filled in place and propagated by :meth:`MetalStep.run`.
"""

import ctypes
import functools
import os
import threading
import warnings
import weakref

import numpy as np

from .._native import load_library

# Opt-in until the native step serves everything MLX does (spec.md, stage 4).
ENABLED = os.environ.get("NLSE_METAL_STEP", "0") == "1"
# Bytes of the message buffer nlse_metal_create fills on failure.
ERROR_BYTES = 512
# Bytes of the device name buffer: Apple's names are about 20.
NAME_BYTES = 256
# float32 values in one complex64.
FLOATS_PER_COMPLEX = 2
# nlse_metal.h's NLSE_METAL_MAX_LINEAR and its kinds.
MAX_LINEAR = 3
POTENTIAL_NONE, POTENTIAL_REAL, POTENTIAL_COMPLEX = 0, 1, 2
PROPAGATOR_SEPARABLE, PROPAGATOR_GRID = 0, 1
# Command buffers in flight where none is measured: Metal's own default for
# newCommandQueue (MTLDevice.makeCommandQueue(), maxCommandBufferCount 64).
METAL_QUEUE_DEPTH = 64


class RunParams(ctypes.Structure):
    """``nlse_metal_run_params``: what one :meth:`MetalStep.run` does."""

    _fields_ = [
        ("n_steps", ctypes.c_int32),
        ("n_linear", ctypes.c_int32),
        ("before", ctypes.c_double * MAX_LINEAR),
        ("after", ctypes.c_double * MAX_LINEAR),
        ("open", ctypes.c_double),
        ("close", ctypes.c_double),
        ("alpha", ctypes.c_double),
        ("g", ctypes.c_double),
        ("inv_isat", ctypes.c_double),
        ("grid_scale", ctypes.c_double),
        ("potential", ctypes.c_int32),
        ("propagator", ctypes.c_int32),
    ]


def run_params(
    n_steps: int,
    after: tuple,
    before: tuple = (),
    open_dz: float = 0.0,
    close_dz: float = 0.0,
    alpha: float = 0.0,
    g: float = 0.0,
    inv_isat: float = 0.0,
    grid_scale: float = 1.0,
    potential: int = POTENTIAL_NONE,
    propagator: int = PROPAGATOR_SEPARABLE,
) -> RunParams:
    """Return the program of ``n_steps`` steps of ``len(after)`` linear sub-steps.

    Parameters
    ----------
    n_steps : int
        Whole steps, ``>= 0``.
    after, before : tuple of float
        Nonlinear lengths after and before each linear sub-step; ``before``
        is zeros where shorter. 0 is no application.
    open_dz, close_dz : float
        Nonlinear lengths before the first step and after the last.
    alpha, g, inv_isat : float
        The solver's ``_alpha_half``, ``_g`` and ``1 / _Isat_conv``.
    grid_scale : float
        What a ``PROPAGATOR_GRID`` multiplies by: ``1 / (ny nx)``, or 1.
    potential, propagator : int
        ``POTENTIAL_*`` and ``PROPAGATOR_*``.

    Returns
    -------
    RunParams
        For :meth:`MetalStep.run`.
    """
    zeros = (0.0,) * MAX_LINEAR
    return RunParams(
        n_steps,
        len(after),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(before) + zeros)[:MAX_LINEAR]),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(after) + zeros)[:MAX_LINEAR]),
        open_dz,
        close_dz,
        alpha,
        g,
        inv_isat,
        grid_scale,
        potential,
        propagator,
    )


@functools.cache
def _library() -> ctypes.CDLL:
    """Return ``libnlse_metal`` with every function's argument types set.

    Raises
    ------
    FileNotFoundError
        If it is not built.
    ImportError
        If it cannot be loaded, or is a build of another ABI.
    """
    lib = load_library("metal")
    step, c_int = ctypes.c_void_p, ctypes.c_int
    lib.nlse_metal_vkfft_version.argtypes = []
    lib.nlse_metal_vkfft_version.restype = c_int
    lib.nlse_metal_device_name.argtypes = [ctypes.c_char_p, c_int]
    lib.nlse_metal_device_name.restype = c_int
    lib.nlse_metal_create.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int,
        ctypes.POINTER(step),
        ctypes.c_char_p,
        c_int,
    ]
    lib.nlse_metal_create.restype = c_int
    lib.nlse_metal_destroy.argtypes = [step]
    lib.nlse_metal_destroy.restype = None
    lib.nlse_metal_last_error.argtypes = [step]
    lib.nlse_metal_last_error.restype = ctypes.c_char_p
    lib.nlse_metal_field.argtypes = [step]
    lib.nlse_metal_field.restype = ctypes.c_void_p
    for name in ("rows", "columns", "grid", "potential"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step, c_int]
        accessor.restype = ctypes.c_void_p
    lib.nlse_metal_context_bytes.argtypes = [step]
    lib.nlse_metal_context_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_working_set_bytes.argtypes = []
    lib.nlse_metal_working_set_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_run.argtypes = [step, ctypes.POINTER(RunParams)]
    lib.nlse_metal_run.restype = c_int
    return lib


def device_name() -> str:
    """Return the default Metal device's name, or ``""`` where there is none."""
    out = ctypes.create_string_buffer(NAME_BYTES)
    if _library().nlse_metal_device_name(out, NAME_BYTES) != 0:
        return ""
    return out.value.decode()


@functools.cache
def available() -> bool:
    """Return whether the library loads and has a device, warning once if not."""
    try:
        if device_name() != "":
            return True
        reason = "no Metal device"
    except (FileNotFoundError, ImportError) as e:
        reason = str(e)
    warnings.warn(
        f"NLSE_METAL_STEP=1, but libnlse_metal cannot run ({reason}): MLX steps.",
        stacklevel=2,
    )
    return False


def vkfft_version() -> int:
    """Return the version of the VkFFT compiled in, 10304 for 1.3.4."""
    return _library().nlse_metal_vkfft_version()


def working_set_bytes() -> int:
    """Return the device's ``recommendedMaxWorkingSetSize``, or -1 without one."""
    return _library().nlse_metal_working_set_bytes()


def _view(pointer: int, floats: int, dtype: type, shape: tuple) -> np.ndarray:
    """Return a shared buffer as a numpy array, without a copy.

    Parameters
    ----------
    pointer : int
        The buffer's ``contents()``.
    floats : int
        Its length in float32 values.
    dtype : type
        ``np.float32`` or ``np.complex64``.
    shape : tuple
        The array's shape.

    Returns
    -------
    np.ndarray
        Valid while the context lives.
    """
    flat = np.ctypeslib.as_array(
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_float)), shape=(floats,)
    )
    return flat.view(dtype).reshape(shape)


class MetalStep:
    """One grid's native step, its buffers seen as numpy arrays.

    Parameters
    ----------
    ny, nx : int
        Grid, rows then columns.
    coalesced_bytes : int, optional
        VkFFT's ``coalescedMemory``; 0 keeps its own.
    queue_depth : int, optional
        Command buffers in flight, ``>= 1``.

    Attributes
    ----------
    field : np.ndarray
        ``(ny, nx)`` complex64, propagated in place.
    lock : threading.Lock
        Held by whoever fills, runs and reads the buffers: a context is
        shared by every run on its grid, from any thread.

    Raises
    ------
    RuntimeError
        If the library cannot make the context; the message says why.
    """

    def __init__(
        self,
        ny: int,
        nx: int,
        coalesced_bytes: int = 0,
        queue_depth: int = METAL_QUEUE_DEPTH,
    ) -> None:
        lib = _library()
        handle = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERROR_BYTES)
        if lib.nlse_metal_create(
            ny, nx, coalesced_bytes, queue_depth, ctypes.byref(handle), err, ERROR_BYTES
        ):
            raise RuntimeError(f"libnlse_metal: {err.value.decode()}")
        self.ny, self.nx = ny, nx
        self.coalesced_bytes, self.queue_depth = coalesced_bytes, queue_depth
        self._handle = handle
        self.lock = threading.Lock()
        self._finalizer = weakref.finalize(self, lib.nlse_metal_destroy, handle)
        self.field = _view(
            lib.nlse_metal_field(handle),
            FLOATS_PER_COMPLEX * ny * nx,
            np.complex64,
            (ny, nx),
        )

    def _checked(self, pointer: int | None) -> int:
        """Return a buffer's pointer, raising the library's error for None."""
        if pointer is None:
            error = _library().nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")
        return pointer

    def rows(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s ``(ny,)`` row factor, carrying 1/(ny nx)."""
        pointer = self._checked(_library().nlse_metal_rows(self._handle, j))
        return _view(pointer, FLOATS_PER_COMPLEX * self.ny, np.complex64, (self.ny,))

    def columns(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s ``(nx,)`` column factor."""
        pointer = self._checked(_library().nlse_metal_columns(self._handle, j))
        return _view(pointer, FLOATS_PER_COMPLEX * self.nx, np.complex64, (self.nx,))

    def grid(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s ``(ny, nx)`` complex64 propagator."""
        pointer = self._checked(_library().nlse_metal_grid(self._handle, j))
        shape = (self.ny, self.nx)
        return _view(
            pointer, FLOATS_PER_COMPLEX * self.ny * self.nx, np.complex64, shape
        )

    def potential(self, kind: int = POTENTIAL_REAL) -> np.ndarray:
        """Return the ``(ny, nx)`` potential, times ``k / 2``, of ``kind``.

        float32 for ``POTENTIAL_REAL``, complex64 for ``POTENTIAL_COMPLEX``:
        two views of one buffer.
        """
        pointer = self._checked(_library().nlse_metal_potential(self._handle, kind))
        points = self.ny * self.nx
        if kind == POTENTIAL_COMPLEX:
            return _view(
                pointer, FLOATS_PER_COMPLEX * points, np.complex64, (self.ny, self.nx)
            )
        return _view(pointer, points, np.float32, (self.ny, self.nx))

    def context_bytes(self) -> int:
        """Return the bytes the context's buffers and VkFFT's scratch hold now."""
        return _library().nlse_metal_context_bytes(self._handle)

    def run(self, params: RunParams) -> None:
        """Propagate the field in place as ``params`` say, once the device is done.

        Parameters
        ----------
        params : RunParams
            From :func:`run_params`.

        Raises
        ------
        RuntimeError
            If the library refuses or fails; the message says why.
        """
        lib = _library()
        if lib.nlse_metal_run(self._handle, ctypes.byref(params)) != 0:
            error = lib.nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")

    def close(self) -> None:
        """Free the context now; the arrays are invalid after it."""
        self._finalizer()
