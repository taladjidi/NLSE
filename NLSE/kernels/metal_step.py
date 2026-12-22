"""The native Metal step: 1D, 2D and 3D split steps on VkFFT's Metal backend.

A numpy view of ``libnlse_metal`` (``native/metal/include/nlse_metal.h``):
one context per grid, whose propagators are shared buffers
filled in place; the MLX extension (``_nlse_mlx``) runs a context in MLX's
command buffer.
"""

import ctypes
import functools
import itertools
import math
import threading
import warnings
import weakref
from types import ModuleType
from typing import Any

import numpy as np

from .._native import load_library
from ..backends.backend import DeviceError
from .chi import PotentialKind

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
LINEAR_ROWS, LINEAR_COLUMNS, LINEAR_GRID, LINEAR_GRID2, LINEAR_OFFSETS = 0, 1, 2, 3, 4
LINEAR_KINDS = 5
# nlse_metal.h's NLSE_METAL_MAP_*: the per-point grids a run binds (_nlse_mlx.run's maps).
MAP_POTENTIAL, MAP_POTENTIAL2, MAP_DRIVE = 0, 1, 2
# A grid medium's terms, float32, each optional: a member's (a pair's first component's)
# alpha, g and inv_isat, its second component's, then g12 and g21.
MAP_ALPHA, MAP_G, MAP_INV_ISAT, MAP_ALPHA2, MAP_G2, MAP_INV_ISAT2 = 3, 4, 5, 6, 7, 8
MAP_G12, MAP_G21 = 9, 10
MAP_KINDS = 11
PROPAGATOR_SEPARABLE, PROPAGATOR_GRID, PROPAGATOR_AXES = 0, 1, 2
METHOD_SPLIT, METHOD_RK4 = 0, 1
# float32 values a member has in nlse_metal_members: alpha, g, inv_isat.
MEMBER_VALUES = 3
# A coupled field's components, a pair's members.
PAIR = 2
# float32 values a member has in nlse_metal_coupling: g_x, omega_half.
COUPLING_VALUES = 2
# Drive terms a coupled run adds per step: NLSE_METAL_DRIVE_TERMS in nlse_metal.h.
DRIVE_TERMS = 2
# What each pass MetalStep.profile timed was: nlse_metal.h's NLSE_METAL_PASS_*.
PASS_NAMES = (
    "forward",
    "propagator",
    "inverse",
    "convolution",
    "nonlinear",
    "add",
    "rest",
    "columns",
    "lines",
)
TRANSFORM_AXES = 3  # nlse_metal.h's NLSE_METAL_TRANSFORM_AXES: entries per transform
# Bytes of a complex64 value, as each of the drive's rates (nlse_metal.h).
COMPLEX64_BYTES = 8
# nlse_metal_profile's return where a pass's command buffer failed on the GPU (nlse_metal.h).
DEVICE_FAILED = 2
# What the DeviceError of a native run's failed command buffer says first.
RUN_FAILED = "a Metal command buffer carrying a native run failed, so the fields it wrote are wrong"

# nlse_metal_run_params.serial's source: one count per process, never reused.
_serials = itertools.count(1)
_serials_lock = threading.Lock()


class RunParams(ctypes.Structure):
    """``nlse_metal_run_params``: what one run (``_nlse_mlx.run``) does."""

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
        ("serial", ctypes.c_uint64),
        ("chi", ctypes.c_int32),
        ("chi_points", ctypes.c_int32),
        ("chi_tables", ctypes.c_int32),
        ("chi_offset", ctypes.c_double),
        ("chi_step", ctypes.c_double),
        ("chi_table", ctypes.c_void_p),
        ("chi_below", ctypes.c_void_p),
        ("chi_peak", ctypes.c_void_p),
        ("maps", ctypes.c_void_p * MAP_KINDS),
        ("map_bytes", ctypes.c_int64 * MAP_KINDS),
        ("hankel_matrix", ctypes.c_void_p),
        ("hankel_scale", ctypes.c_void_p),
    ]


def run_params(
    n_steps: int,
    after: tuple,
    before: tuple = (),
    open_dz: float = 0.0,
    close_dz: float = 0.0,
    grid_scale: float = 1.0,
    potential: int = PotentialKind.NONE,
    propagator: int = PROPAGATOR_SEPARABLE,
    nonlocal_response: int = 0,
    coupled: int = 0,
    serial: int = 0,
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
        potential (PotentialKind): The potential kind, from ``NLSE.kernels.chi``.
        propagator (int): ``PROPAGATOR_SEPARABLE`` or ``PROPAGATOR_GRID``.
        nonlocal_response (int):
            1: every application reads |A|^2 smoothed by :meth:`MetalStep.response`;
            0: local.
        coupled (int):
            1: members (2q, 2q + 1) are a coupled field's two components, as
            :meth:`MetalStep.coupling` and :meth:`MetalStep.grid2` say; 0: alone.
        serial (int):
            From :func:`new_serial`: the promise that every run of it binds the
            same propagators, unchanged, so a lone plane, or uncoupled planes of
            1024^2 or more, may convolve; 0: none.

    Returns:
        RunParams: For ``_nlse_mlx.run``.
    """
    zeros = (0.0,) * MAX_LINEAR
    params = RunParams(
        n_steps,
        len(after),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(before) + zeros)[:MAX_LINEAR]),
        (ctypes.c_double * MAX_LINEAR)(*(tuple(after) + zeros)[:MAX_LINEAR]),
        open_dz,
        close_dz,
        grid_scale,
        int(potential),
        propagator,
        nonlocal_response,
        METHOD_SPLIT,
        0.0,
        coupled,
    )
    params.serial = serial
    return params


def new_serial() -> int:
    """Return a run serial (``RunParams.serial``) no earlier call returned, from 1."""
    with _serials_lock:
        return next(_serials)


def rk4_params(
    n_steps: int,
    rk4_dz: float,
    grid_scale: float = 1.0,
    potential: int = PotentialKind.NONE,
    nonlocal_response: int = 0,
    coupled: int = 0,
    propagator: int = PROPAGATOR_GRID,
) -> RunParams:
    """Return the program of ``n_steps`` classic RK4 steps of ``rk4_dz``.

    Sub-step 0's ``propagator`` is the dispersion operator; no length is read.

    Args:
        n_steps (int): Whole steps, ``>= 0``.
        rk4_dz (float): The step, signed.
        grid_scale (float):
            What the ``PROPAGATOR_GRID`` multiplies by: ``1 / (ny nx nz)``, or 1.
        potential (PotentialKind): The potential kind, from ``NLSE.kernels.chi``.
        nonlocal_response (int):
            1: every stage reads |A|^2 smoothed by :meth:`MetalStep.response`;
            0: local.
        coupled (int): As :func:`run_params`'.
        propagator (int):
            ``PROPAGATOR_GRID``, or ``PROPAGATOR_AXES``: a term per axis, 1/n in
            each, for a local run of members alone on a context of fused columns.

    Returns:
        RunParams: For ``_nlse_mlx.run``.
    """
    return RunParams(
        n_steps=n_steps,
        n_linear=1,
        grid_scale=grid_scale,
        potential=potential,
        propagator=propagator,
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
        steps (int): Steps this part takes, ``>= 1``; ``MetalStepper.advance``
            checks the range.
        opening (bool): Whether this part applies the run's ``open``.
        closing (bool): Whether it applies the run's ``close``.

    Returns:
        RunParams: A copy, its drive rates from step ``done`` on.
    """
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
    lib.nlse_metal_create_hankel.argtypes = [
        c_int,
        c_int,
        ctypes.POINTER(step),
        ctypes.c_char_p,
        c_int,
    ]
    lib.nlse_metal_create_hankel.restype = c_int
    lib.nlse_metal_destroy.argtypes = [step]
    lib.nlse_metal_destroy.restype = None
    lib.nlse_metal_last_error.argtypes = [step]
    lib.nlse_metal_last_error.restype = ctypes.c_char_p
    for name in ("rows", "columns", "grid", "grid2", "offsets"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step, c_int]
        accessor.restype = ctypes.c_void_p
    for name in ("response", "members", "coupling"):
        accessor = getattr(lib, f"nlse_metal_{name}")
        accessor.argtypes = [step]
        accessor.restype = ctypes.c_void_p
    lib.nlse_metal_most_fused_columns.argtypes = [c_int, c_int, c_int]
    lib.nlse_metal_most_fused_columns.restype = c_int
    lib.nlse_metal_response_shape.argtypes = [step, ctypes.POINTER(ctypes.c_longlong)]
    lib.nlse_metal_response_shape.restype = c_int
    lib.nlse_metal_context_bytes.argtypes = [step]
    lib.nlse_metal_context_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_working_set_bytes.argtypes = []
    lib.nlse_metal_working_set_bytes.restype = ctypes.c_longlong
    lib.nlse_metal_profile.argtypes = [
        step,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.nlse_metal_profile.restype = c_int
    lib.nlse_metal_fail_next_passes.argtypes = [c_int]
    lib.nlse_metal_fail_next_passes.restype = None
    lib.nlse_metal_transform_uploads.argtypes = [step, ctypes.c_void_p]
    lib.nlse_metal_transform_uploads.restype = None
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


def most_fused_columns(grid: tuple) -> int:
    """Return the most ``fused_columns`` a context of ``grid`` takes, 0 where none."""
    ny, nx, nz = (*grid, 1)[:3]
    return _library().nlse_metal_most_fused_columns(ny, nx, nz)


def vkfft_version() -> int:
    """Return the version of the VkFFT compiled in, 10304 for 1.3.4."""
    return _library().nlse_metal_vkfft_version()


@functools.cache
def working_set_bytes() -> int:
    """Return the device's ``recommendedMaxWorkingSetSize``, or -1 without one."""
    return _library().nlse_metal_working_set_bytes()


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


def _factor(pointer: int, shape: tuple, component: int) -> np.ndarray:
    """Return one component's factor of a buffer that holds the two components'."""
    floats = FLOATS_PER_COMPLEX * PAIR * math.prod(shape)
    return _view(pointer, floats, np.complex64, (PAIR, *shape))[component]


def raise_failed_runs(extension: ModuleType) -> None:
    """Raise for a failed command buffer of the native runs this thread issued.

    Checks those since the last check (``_nlse_mlx.failed_runs``), once the
    committed ones ended: a failed one (a GPU hang, or another process's,
    which discards it) leaves the fields it wrote wrong.

    Args:
        extension (ModuleType): ``_nlse_mlx``.

    Raises:
        DeviceError: If one failed; Metal's error says why.
    """
    failure = extension.failed_runs()
    if failure:
        raise DeviceError(f"{RUN_FAILED}: {failure}")


def _destroy(handle: ctypes.c_void_p, pending: list) -> None:
    """Free a context once the last output issued on it is evaluated.

    A finalizer must not raise: MLX's error is a warning, and the failed runs'
    check is left to the thread that issued them, whose next one raises.
    """
    if pending[0] is not None:
        import mlx.core as mx

        try:
            mx.eval(pending[0])
        except RuntimeError as e:  # its buffer ended: the context is free to go
            warnings.warn(f"{RUN_FAILED}: {e}", RuntimeWarning, stacklevel=1)
    _library().nlse_metal_destroy(handle)


class MetalStep:
    """One grid's native step for a batch of fields, its buffers seen as numpy arrays.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` for a line, or ``(ny, nx, nz)``, z
            contiguous.
        coalesced_bytes (int, optional): VkFFT's ``coalescedMemory``; 0 keeps its own.
        fused_columns (int, optional): Columns a group of the fused column pass
            transforms (fused_axis.metal), which steps a plane's split runs on
            separable factors and its RK4 runs on ``PROPAGATOR_AXES`` in place of
            VkFFT; 0 keeps VkFFT's step.
        batch (int, optional): Fields propagated together, ``>= 1``.
        hankel (bool, optional): A radial line's, ``(1, nodes)``: its runs bind the
            Hankel matrix and scale (``nlse_metal_create_hankel``), no VkFFT plan.

    Attributes:
        shape (tuple): A member's grid, as given; the propagators are
            shared by every member.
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
        fused_columns: int = 0,
        batch: int = 1,
        *,
        hankel: bool = False,
    ) -> None:
        ny, nx, nz = (*grid, 1)[:3]
        lib = _library()
        handle = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERROR_BYTES)
        made = (
            lib.nlse_metal_create_hankel(
                batch, nx, ctypes.byref(handle), err, ERROR_BYTES
            )
            if hankel
            else lib.nlse_metal_create(
                batch,
                ny,
                nx,
                nz,
                coalesced_bytes,
                fused_columns,
                ctypes.byref(handle),
                err,
                ERROR_BYTES,
            )
        )
        if made:
            raise RuntimeError(f"libnlse_metal: {err.value.decode()}")
        self.ny, self.batch = ny, batch
        self.shape = tuple(grid)
        self.coalesced_bytes = coalesced_bytes
        self.fused_columns = fused_columns
        self.hankel = hankel
        self._handle = handle
        self.lock = threading.Lock()
        # the array response() was last filled from, not kept alive by the context
        self.response_source: weakref.ref | None = None
        # the token of the stepper whose segment the buffers hold, not the stepper
        self.filled_by: object | None = None
        # the last output a run on this context issued, lazy: the host's fills
        # and the context's release wait for it, since it reads the buffers; every
        # run before it is in its graph or evaluated (MetalStepper._settle)
        self._pending: list = [None]
        self._finalizer = weakref.finalize(self, _destroy, handle, self._pending)

    def _checked(self, pointer: int | None) -> int:
        """Return a buffer's pointer, raising the library's error for None."""
        if pointer is None:
            error = _library().nlse_metal_last_error(self._handle).decode()
            raise RuntimeError(f"libnlse_metal: {error}")
        return pointer

    def rows(self, j: int = 0, component: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s ``(ny,)`` row factor, carrying 1/(ny nx nz).

        On ``PROPAGATOR_AXES``, RK4's operator along y, carrying 1/ny, as
        :meth:`columns` is its term along x, carrying 1/nx.
        ``component`` 1 is a coupled run's second's, each pair's odd member.
        """
        pointer = self._checked(_library().nlse_metal_rows(self._handle, j))
        return _factor(pointer, (self.ny,), component)

    def columns(self, j: int = 0, component: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s column factor, ``shape[1:]``: ``(nx,)`` or ``(nx, nz)``."""
        pointer = self._checked(_library().nlse_metal_columns(self._handle, j))
        return _factor(pointer, self.shape[1:], component)

    def offsets(self, j: int = 0, component: int = 0) -> np.ndarray:
        """Return sub-step ``j``'s offsets, as :meth:`columns`, carrying 1/(ny nx nz)."""
        pointer = self._checked(_library().nlse_metal_offsets(self._handle, j))
        return _factor(pointer, self.shape[1:], component)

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

    def profile(
        self, params: RunParams, values: np.ndarray, capacity: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run params on a copy of values, each pass alone; return its GPU times and the field.

        Profiling only: each pass is its own command buffer, waited on
        (``nlse_metal_profile``), so the whole run is slower than an encoded one.
        The last ``rest`` entry is an empty encoder's, not a pass's: leave it out
        of a sum.

        Args:
            params (RunParams): The run's program.
            values (np.ndarray): The batch's field, complex64, the context's shape.
            capacity (int): Passes to keep, at most.

        Returns:
            tuple: ``(seconds, kinds, field)``, each pass's GPU time and its
            ``PASS_*``, and values stepped.

        Raises:
            RuntimeError: If the library refuses the run, or it had more passes.
            DeviceError: If a pass's command buffer failed on the GPU; the
                context stays usable.
        """
        field = np.array(
            values, dtype=np.complex64, order="C"
        )  # a copy: the run writes it
        seconds = np.zeros(capacity)
        kinds = np.zeros(capacity, dtype=np.int32)
        count = ctypes.c_int32()
        lib = _library()
        failed = lib.nlse_metal_profile(
            self._handle,
            ctypes.addressof(params),
            field.ctypes.data,
            field.nbytes,
            seconds.ctypes.data,
            kinds.ctypes.data,
            capacity,
            ctypes.byref(count),
        )
        if failed:
            error = lib.nlse_metal_last_error(self._handle).decode()
            raise (DeviceError if failed == DEVICE_FAILED else RuntimeError)(
                f"libnlse_metal: {error}"
            )
        elif count.value > capacity:
            raise RuntimeError(f"{count.value} passes, past the capacity {capacity}")
        else:
            return seconds[: count.value], kinds[: count.value], field

    def transform_uploads(self) -> tuple[list[int], list[int]]:
        """Return VkFFT's dispatches per axis: the field's transform's, the convolution's.

        -1 is no such axis, or no convolution made yet.
        """
        uploads = np.zeros(2 * TRANSFORM_AXES, dtype=np.int32)
        _library().nlse_metal_transform_uploads(self._handle, uploads.ctypes.data)
        return uploads[:TRANSFORM_AXES].tolist(), uploads[TRANSFORM_AXES:].tolist()

    @property
    def handle(self) -> int:
        """Return the context's address, as the MLX extension takes it."""
        address = self._handle.value
        if address is None:
            raise RuntimeError("libnlse_metal: the context has no address")
        else:
            return address

    def close(self) -> None:
        """Free the context now; the arrays are invalid after it."""
        self._finalizer()
