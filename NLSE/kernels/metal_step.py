"""The native Metal step: 1D, 2D and 3D split steps on VkFFT's Metal backend.

A numpy view of ``libnlse_metal`` (``native/metal/include/nlse_metal.h``):
one context per grid, whose potential and propagators are shared buffers
filled in place; :meth:`MetalStep.run` propagates an MLX array's buffer.
"""

import ctypes
import functools
import math
import threading
import warnings
import weakref
from typing import Any

import numpy as np

from .._native import load_library

# Bytes of the message buffer nlse_metal_create fills on failure.
ERROR_BYTES = 512
# Bytes of the device name buffer: Apple's names are about 20.
NAME_BYTES = 256
# float32 values in one complex64.
FLOATS_PER_COMPLEX = 2
# nlse_metal_response_shape's values: rows, cols, and the N of the response's 1/N.
RESPONSE_SHAPE_VALUES = 3
# nlse_metal.h's NLSE_METAL_MAX_LINEAR and its kinds.
MAX_LINEAR = 3
# nlse_metal.h's NLSE_METAL_LINEAR_*: the propagator buffers a run may bind.
LINEAR_ROWS, LINEAR_COLUMNS, LINEAR_GRID, LINEAR_GRID2 = 0, 1, 2, 3
LINEAR_KINDS = 4
POTENTIAL_NONE, POTENTIAL_REAL, POTENTIAL_COMPLEX = 0, 1, 2
PROPAGATOR_SEPARABLE, PROPAGATOR_GRID = 0, 1
METHOD_SPLIT, METHOD_RK4 = 0, 1
# float32 values a member has in nlse_metal_members: alpha, g, inv_isat.
MEMBER_VALUES = 3
# float32 values a member has in nlse_metal_coupling: g_x, omega_half.
COUPLING_VALUES = 2
# Drive terms a coupled run adds per step: NLSE_METAL_DRIVE_TERMS in nlse_metal.h.
DRIVE_TERMS = 2
# Bytes of a complex64 value, the drive's fields and rates (nlse_metal.h).
COMPLEX64_BYTES = 8
# Command buffers in flight where none is measured: Metal's own default for
# newCommandQueue (MTLDevice.makeCommandQueue(), maxCommandBufferCount 64).
METAL_QUEUE_DEPTH = 64
# DLPack as MLX exports an array: the capsule's name (DLPack's Python spec,
# "Implementation"), kDLMetal, whose data is the id<MTLBuffer>, and complex64 as
# kDLComplex of 64 bits (dlpack.h v1.1 at 5c210da, lines 89 and 157).
DLPACK_CAPSULE = b"dltensor"
DLPACK_METAL = 8
DLPACK_COMPLEX, DLPACK_COMPLEX64_BITS = 5, 64


class RunParams(ctypes.Structure):
    """``nlse_metal_run_params``: what one :meth:`MetalStep.run` does."""

    _fields_ = [
        ("n_steps", ctypes.c_int32),
        ("n_linear", ctypes.c_int32),
        ("before", ctypes.c_double * MAX_LINEAR),
        ("after", ctypes.c_double * MAX_LINEAR),
        ("open", ctypes.c_double),
        ("close", ctypes.c_double),
        ("grid_scale", ctypes.c_double),
        ("potential", ctypes.c_int32),
        ("propagator", ctypes.c_int32),
        ("nonlocal_response", ctypes.c_int32),
        ("method", ctypes.c_int32),
        ("rk4_dz", ctypes.c_double),
        ("coupled", ctypes.c_int32),
        ("drive", ctypes.c_int32),
        ("drive_rates", ctypes.c_void_p),
        ("linear", (ctypes.c_void_p * MAX_LINEAR) * LINEAR_KINDS),
    ]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    """dlpack.h's ``DLTensor``: strides in elements, NULL for row-major."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_pointer.restype = ctypes.c_void_p
_capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def run_params(
    n_steps: int,
    after: tuple,
    before: tuple = (),
    open_dz: float = 0.0,
    close_dz: float = 0.0,
    grid_scale: float = 1.0,
    potential: int = POTENTIAL_NONE,
    propagator: int = PROPAGATOR_SEPARABLE,
    nonlocal_response: int = 0,
    coupled: int = 0,
) -> RunParams:
    """Return the program of ``n_steps`` split steps of ``len(after)`` sub-steps.

    Args:
        n_steps (int): Whole steps, ``>= 0``.
        after (tuple of float):
            Nonlinear lengths after and before each linear sub-step; ``before``
            is zeros where shorter. 0 is no application.
        before (tuple of float):
            Nonlinear lengths after and before each linear sub-step; ``before``
            is zeros where shorter. 0 is no application.
        open_dz (float): Nonlinear lengths before the first step and after the last.
        close_dz (float): Nonlinear lengths before the first step and after the last.
        grid_scale (float):
            What a ``PROPAGATOR_GRID`` multiplies by: ``1 / (ny nx nz)``, or 1.
        potential (int): ``POTENTIAL_*`` and ``PROPAGATOR_*``.
        propagator (int): ``POTENTIAL_*`` and ``PROPAGATOR_*``.
        nonlocal_response (int):
            1: every application reads |A|^2 smoothed by :meth:`MetalStep.response`;
            0: local.
        coupled (int):
            1: members (2q, 2q + 1) are a coupled field's two components, as
            :meth:`MetalStep.coupling` and :meth:`MetalStep.grid2` say; 0: alone.

    Returns:
        RunParams: For :meth:`MetalStep.run`.
    """
    zeros = (0.0,) * MAX_LINEAR
    return RunParams(
        n_steps,
        len(after),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(before) + zeros)[:MAX_LINEAR]),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(after) + zeros)[:MAX_LINEAR]),
        open_dz,
        close_dz,
        grid_scale,
        potential,
        propagator,
        nonlocal_response,
        METHOD_SPLIT,
        0.0,
        coupled,
    )


def rk4_params(
    n_steps: int,
    rk4_dz: float,
    grid_scale: float = 1.0,
    potential: int = POTENTIAL_NONE,
    nonlocal_response: int = 0,
    coupled: int = 0,
) -> RunParams:
    """Return the program of ``n_steps`` classic RK4 steps of ``rk4_dz``.

    Sub-step 0's ``PROPAGATOR_GRID`` is the dispersion operator; no length is read.

    Args:
        n_steps (int): Whole steps, ``>= 0``.
        rk4_dz (float): The step, signed.
        grid_scale (float):
            What the ``PROPAGATOR_GRID`` multiplies by: ``1 / (ny nx nz)``, or 1.
        potential (int): ``POTENTIAL_*``.
        nonlocal_response (int):
            1: every stage reads |A|^2 smoothed by :meth:`MetalStep.response`;
            0: local.
        coupled (int): As :func:`run_params`'.

    Returns:
        RunParams: For :meth:`MetalStep.run`.
    """
    return RunParams(
        n_steps=n_steps,
        n_linear=1,
        grid_scale=grid_scale,
        potential=potential,
        propagator=PROPAGATOR_GRID,
        nonlocal_response=nonlocal_response,
        method=METHOD_RK4,
        rk4_dz=rk4_dz,
        coupled=coupled,
    )


def chunk_params(
    params: RunParams, done: int, steps: int, *, opening: bool, closing: bool
) -> RunParams:
    """Return the program of steps ``done`` to ``done + steps`` of ``params``' run.

    Args:
        params (RunParams): The whole run's, from :func:`run_params` or
            :func:`rk4_params`.
        done (int): Steps of the run already taken, ``>= 0``.
        steps (int): Steps this part takes, ``>= 1``.
        opening (bool): Whether this part applies the run's ``open``.
        closing (bool): Whether it applies the run's ``close``.

    Returns:
        RunParams: A copy, its drive rates from step ``done`` on.

    Raises:
        ValueError: If ``steps < 1`` or ``done < 0``.
    """
    if steps < 1 or done < 0:
        raise ValueError(f"a run of {steps} steps from step {done}")
    else:
        part = RunParams.from_buffer_copy(params)
    part.n_steps = steps
    part.open = params.open if opening else 0.0
    part.close = params.close if closing else 0.0
    if part.drive_rates:  # undriven: 0, no rates to advance
        part.drive_rates += done * DRIVE_TERMS * COMPLEX64_BYTES
    return part


@functools.cache
def _library() -> ctypes.CDLL:
    """Return ``libnlse_metal`` with every function's argument types set.

    Raises:
        FileNotFoundError: If it is not built.
        ImportError: If it cannot be loaded, or is a build of another ABI.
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
    for name in ("rows", "columns", "grid", "grid2"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step, c_int]
        accessor.restype = ctypes.c_void_p
    lib.nlse_metal_potential.argtypes = [step, c_int, c_int]
    lib.nlse_metal_potential.restype = ctypes.c_void_p
    for name in ("response", "members", "coupling", "drive"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step]
        accessor.restype = ctypes.c_void_p
    lib.nlse_metal_response_shape.argtypes = [step, ctypes.POINTER(ctypes.c_longlong)]
    lib.nlse_metal_response_shape.restype = c_int
    lib.nlse_metal_context_bytes.argtypes = [step]
    lib.nlse_metal_context_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_working_set_bytes.argtypes = []
    lib.nlse_metal_working_set_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_run.argtypes = [step, ctypes.POINTER(RunParams), ctypes.c_void_p]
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
        f"libnlse_metal cannot run ({reason}): MLX steps every segment.",
        stacklevel=2,
    )
    return False


def vkfft_version() -> int:
    """Return the version of the VkFFT compiled in, 10304 for 1.3.4."""
    return _library().nlse_metal_vkfft_version()


@functools.cache
def working_set_bytes() -> int:
    """Return the device's ``recommendedMaxWorkingSetSize``, or -1 without one."""
    return _library().nlse_metal_working_set_bytes()


def _row_major(shape: tuple, strides: tuple) -> bool:
    """Return whether strides, in elements, lay shape out row-major."""
    expected = 1
    for n, stride in zip(reversed(shape), reversed(strides)):
        if n != 1 and stride != expected:
            return False
        expected *= n
    return True


def metal_buffer(array: Any) -> int | None:
    """Return the id<MTLBuffer> of a DLPack exporter, as nlse_metal_run binds it.

    Args:
        array: An evaluated array exporting ``__dlpack__``, as ``mx.array`` does.

    Returns:
        int or None: The buffer, or None unless the array is complex64 on Metal,
        row-major from byte 0.

    Raises:
        RuntimeError: If the array fails to export, whatever it raised (BufferError...).
    """
    try:
        capsule = array.__dlpack__()  # read while it lives
    except Exception as e:  # BufferError...: the MLX stepper catches RuntimeError
        raise RuntimeError(f"the array exports no DLPack capsule ({e!r})") from e
    try:
        address = _capsule_pointer(capsule, DLPACK_CAPSULE)
    except ValueError:  # another name, as "dltensor_versioned": not a DLTensor
        return None
    else:
        t = _DLTensor.from_address(address)
    shape = tuple(t.shape[i] for i in range(t.ndim))
    strides = tuple(t.strides[i] for i in range(t.ndim)) if t.strides else None
    bindable = (
        t.data is not None
        and t.device.device_type == DLPACK_METAL
        and (t.dtype.code, t.dtype.bits, t.dtype.lanes)
        == (DLPACK_COMPLEX, DLPACK_COMPLEX64_BITS, 1)
        and t.byte_offset == 0
        and (strides is None or _row_major(shape, strides))
    )
    return t.data if bindable else None


def _view(pointer: int, floats: int, dtype: type, shape: tuple) -> np.ndarray:
    """Return a shared buffer as a numpy array, without a copy.

    Args:
        pointer (int): The buffer's ``contents()``.
        floats (int): Its length in float32 values.
        dtype (type): ``np.float32`` or ``np.complex64``.
        shape (tuple): The array's shape.

    Returns:
        np.ndarray: Valid while the context lives.
    """
    flat = np.ctypeslib.as_array(
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_float)), shape=(floats,)
    )
    return flat.view(dtype).reshape(shape)


def _destroy(handle: ctypes.c_void_p, pending: list) -> None:
    """Free a context once the last output issued on it is evaluated."""
    if pending[0] is not None:
        import mlx.core as mx

        mx.eval(pending[0])
    _library().nlse_metal_destroy(handle)


class MetalStep:
    """One grid's native step for a batch of fields, its buffers seen as numpy arrays.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` for a line, or ``(ny, nx, nz)``, z
            contiguous.
        coalesced_bytes (int, optional): VkFFT's ``coalescedMemory``; 0 keeps its own.
        queue_depth (int, optional): Command buffers in flight, ``>= 1``.
        batch (int, optional): Fields propagated together, ``>= 1``.

    Attributes:
        shape (tuple): A member's grid, as given; the propagators and the
            potential are shared by every member.
        lock (threading.Lock):
            Held by whoever fills, runs and reads the buffers: a context is
            shared by every run on its grid, from any thread.

    Raises:
        RuntimeError: If the library cannot make the context; the message says why.
    """

    def __init__(
        self,
        grid: tuple,
        coalesced_bytes: int = 0,
        queue_depth: int = METAL_QUEUE_DEPTH,
        batch: int = 1,
    ) -> None:
        ny, nx, nz = (*grid, 1)[:3]
        lib = _library()
        handle = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERROR_BYTES)
        if lib.nlse_metal_create(
            batch,
            ny,
            nx,
            nz,
            coalesced_bytes,
            queue_depth,
            ctypes.byref(handle),
            err,
            ERROR_BYTES,
        ):
            raise RuntimeError(f"libnlse_metal: {err.value.decode()}")
        self.ny, self.batch = ny, batch
        self.shape = tuple(grid)
        self.coalesced_bytes, self.queue_depth = coalesced_bytes, queue_depth
        self._handle = handle
        self.lock = threading.Lock()
        # the array response() was last filled from, not kept alive by the context
        self.response_source: weakref.ref | None = None
        # the token of the stepper whose segment the buffers hold, not the stepper
        self.filled_by: object | None = None
        # the last output a run on this context issued, lazy: the host's fills
        # and the context's release wait for it, since it reads the buffers
        self._pending: list = [None]
        self._finalizer = weakref.finalize(self, _destroy, handle, self._pending)

    def _checked(self, pointer: int | None) -> int:
        """Return a buffer's pointer, raising the library's error for None."""
        if pointer is None:
            error = _library().nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")
        return pointer

    def rows(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s ``(ny,)`` row factor, carrying 1/(ny nx nz)."""
        pointer = self._checked(_library().nlse_metal_rows(self._handle, j))
        return _view(pointer, FLOATS_PER_COMPLEX * self.ny, np.complex64, (self.ny,))

    def columns(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s column factor, ``shape[1:]``: ``(nx,)`` or ``(nx, nz)``."""
        pointer = self._checked(_library().nlse_metal_columns(self._handle, j))
        shape = self.shape[1:]
        return _view(
            pointer, FLOATS_PER_COMPLEX * math.prod(shape), np.complex64, shape
        )

    def grid(self, j: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s complex64 propagator, of ``shape``."""
        pointer = self._checked(_library().nlse_metal_grid(self._handle, j))
        return _view(
            pointer,
            FLOATS_PER_COMPLEX * math.prod(self.shape),
            np.complex64,
            self.shape,
        )

    def grid2(self, j: int = 0) -> np.ndarray:
        """Return :meth:`grid` for a coupled run's second component, each pair's odd member."""
        pointer = self._checked(_library().nlse_metal_grid2(self._handle, j))
        return _view(
            pointer,
            FLOATS_PER_COMPLEX * math.prod(self.shape),
            np.complex64,
            self.shape,
        )

    def response_shape(self) -> tuple[int, int, int]:
        """Return the response's ``(rows, cols)`` and the N whose 1/N it carries.

        The library defines the layout (native/metal/step.cpp's response_cols).
        """
        shape = (ctypes.c_longlong * RESPONSE_SHAPE_VALUES)()
        if _library().nlse_metal_response_shape(self._handle, shape) != 0:
            error = _library().nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")
        rows, cols, points = shape
        return rows, cols, points

    def response(self) -> np.ndarray:
        """Return the float32 non-local response, ``response_shape()[:2]``."""
        rows, cols, _ = self.response_shape()
        pointer = self._checked(_library().nlse_metal_response(self._handle))
        return _view(pointer, rows * cols, np.float32, (rows, cols))

    def potential(self, kind: int = POTENTIAL_REAL, members: int = 1) -> np.ndarray:
        """Return the ``(members, *shape)`` potential, times k / 2, of kind.

        members is 1, one grid every member reads, 2, a coupled run's two
        components' every pair reads, or batch, one each; the
        buffer is remade zeroed when it changes, so a view of another count is
        invalid.

        float32 for ``POTENTIAL_REAL``, complex64 for ``POTENTIAL_COMPLEX``:
        two views of one buffer.
        """
        pointer = self._checked(
            _library().nlse_metal_potential(self._handle, kind, members)
        )
        points = members * math.prod(self.shape)
        shape = (members, *self.shape)
        if kind == POTENTIAL_COMPLEX:
            return _view(pointer, FLOATS_PER_COMPLEX * points, np.complex64, shape)
        return _view(pointer, points, np.float32, shape)

    def members(self) -> np.ndarray:
        """Return each member's ``(alpha, g, inv_isat)``, ``(batch, 3)`` float32.

        The solver's ``_alpha_half``, ``_g`` and ``1 / _Isat_conv``, 0 for no
        saturation; zeros at create.
        """
        pointer = self._checked(_library().nlse_metal_members(self._handle))
        return _view(
            pointer, MEMBER_VALUES * self.batch, np.float32, (self.batch, MEMBER_VALUES)
        )

    def coupling(self) -> np.ndarray:
        """Return each member's ``(g_x, omega_half)``, ``(batch, 2)`` float32.

        A coupled run's cross term (the solver's ``_g12`` for a pair's even
        member, ``_g21`` for its odd one) and half its Rabi frequency; zeros at
        the first call.
        """
        pointer = self._checked(_library().nlse_metal_coupling(self._handle))
        return _view(
            pointer,
            COUPLING_VALUES * self.batch,
            np.float32,
            (self.batch, COUPLING_VALUES),
        )

    def drive(self) -> np.ndarray:
        """Return the drive's fields, ``(DRIVE_TERMS, *shape)`` complex64.

        A coupled run adds ``sum_t rates[i][t] * drive[t]`` to each pair's odd
        member after each step; zeros at the first call.
        """
        pointer = self._checked(_library().nlse_metal_drive(self._handle))
        points = DRIVE_TERMS * math.prod(self.shape)
        return _view(
            pointer,
            FLOATS_PER_COMPLEX * points,
            np.complex64,
            (DRIVE_TERMS, *self.shape),
        )

    def context_bytes(self) -> int:
        """Return the bytes the context's buffers, VkFFT's scratch and ``pending`` hold now.

        ``pending`` counts: the context keeps that field alive until it is closed.
        """
        held = 0 if self._pending[0] is None else self._pending[0].nbytes
        return _library().nlse_metal_context_bytes(self._handle) + held

    @property
    def pending(self) -> Any:
        """Return the last output a run on this context issued, lazy, or None."""
        return self._pending[0]

    @pending.setter
    def pending(self, output: Any) -> None:
        self._pending[0] = output

    @property
    def handle(self) -> int:
        """Return the context's address, as the MLX extension takes it."""
        address = self._handle.value
        if address is None:
            raise RuntimeError("libnlse_metal: the context has no address")
        else:
            return address

    def run(self, params: RunParams, field: int | None) -> None:
        """Propagate a field in place as ``params`` say, once the device is done.

        One library call on the context's own queue: what the tuner times.

        Args:
            params (RunParams): From :func:`run_params`, :func:`rk4_params` or
                :func:`chunk_params`.
            field (int or None): From :func:`metal_buffer`, ``(batch, *shape)``,
                kept alive by the caller until this returns; None is refused.

        Raises:
            RuntimeError: If the library refuses or fails; the message says why.
        """
        lib = _library()
        if lib.nlse_metal_run(self._handle, ctypes.byref(params), field) != 0:
            error = lib.nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")
        else:
            return None

    def close(self) -> None:
        """Free the context now; the arrays are invalid after it."""
        self._finalizer()
