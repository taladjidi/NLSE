"""The native Metal step: lossless 2D Lie steps on VkFFT's Metal backend.

A numpy view of ``libnlse_metal`` (``native/metal/include/nlse_metal.h``):
one context per grid, whose field, potential and propagator factors are
shared buffers, filled in place and propagated by :meth:`MetalStep.run`.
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
    step, c_int, c_float = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.nlse_metal_vkfft_version.argtypes = []
    lib.nlse_metal_vkfft_version.restype = c_int
    lib.nlse_metal_device_name.argtypes = [ctypes.c_char_p, c_int]
    lib.nlse_metal_device_name.restype = c_int
    lib.nlse_metal_create.argtypes = [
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
    for name in ("field", "potential", "rows", "columns"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step]
        accessor.restype = ctypes.c_void_p
    lib.nlse_metal_run.argtypes = [step, c_int, *[c_float] * 5, c_int]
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

    Attributes
    ----------
    field : np.ndarray
        ``(ny, nx)`` complex64, propagated in place.
    potential : np.ndarray
        ``(ny, nx)`` float32, the potential already times ``k / 2``.
    rows : np.ndarray
        ``(ny,)`` complex64, the propagator's row factor carrying 1/(ny nx).
    columns : np.ndarray
        ``(nx,)`` complex64, its column factor.
    lock : threading.Lock
        Held by whoever fills, runs and reads the buffers: a context is
        shared by every run on its grid, from any thread.

    Raises
    ------
    RuntimeError
        If the library cannot make the context; the message says why.
    """

    def __init__(self, ny: int, nx: int, coalesced_bytes: int = 0) -> None:
        lib = _library()
        handle = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERROR_BYTES)
        if lib.nlse_metal_create(
            ny, nx, coalesced_bytes, ctypes.byref(handle), err, ERROR_BYTES
        ):
            raise RuntimeError(f"libnlse_metal: {err.value.decode()}")
        self.ny, self.nx, self.coalesced_bytes = ny, nx, coalesced_bytes
        self._handle = handle
        self.lock = threading.Lock()
        self._finalizer = weakref.finalize(self, lib.nlse_metal_destroy, handle)
        points = ny * nx
        self.field = _view(
            lib.nlse_metal_field(handle),
            FLOATS_PER_COMPLEX * points,
            np.complex64,
            (ny, nx),
        )
        self.potential = _view(
            lib.nlse_metal_potential(handle), points, np.float32, (ny, nx)
        )
        self.rows = _view(
            lib.nlse_metal_rows(handle), FLOATS_PER_COMPLEX * ny, np.complex64, (ny,)
        )
        self.columns = _view(
            lib.nlse_metal_columns(handle),
            FLOATS_PER_COMPLEX * nx,
            np.complex64,
            (nx,),
        )

    def run(
        self,
        n_steps: int,
        dz: float,
        open_dz: float,
        close_dz: float,
        g: float,
        inv_isat: float,
        has_v: bool,
    ) -> None:
        """Propagate the field in place, returning once the device is done.

        A nonlinear step of ``open_dz`` if it is not 0, ``n_steps`` Lie steps
        of ``dz``, then a nonlinear step of ``close_dz`` if it is not 0.

        Parameters
        ----------
        n_steps : int
            Lie steps, ``>= 0``.
        dz, open_dz, close_dz : float
            Step lengths, in the solver's units.
        g : float
            Interaction strength, the solver's ``_g``.
        inv_isat : float
            ``1 / _Isat_conv``; 0 for no saturation.
        has_v : bool
            Whether :attr:`potential` is read.

        Raises
        ------
        RuntimeError
            If the library fails; the message says why.
        """
        lib = _library()
        status = lib.nlse_metal_run(
            self._handle, n_steps, dz, open_dz, close_dz, g, inv_isat, int(has_v)
        )
        if status != 0:
            error = lib.nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")

    def close(self) -> None:
        """Free the context now; the arrays are invalid after it."""
        self._finalizer()
