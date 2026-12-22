"""OpenCL backend implementation."""

import functools
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from ..utils import __PYOPENCL_AVAILABLE__, get_cl_tuning_cache_path
from .backend import Backend, Segment, Splitting
from .fused_axis import FusedAxisDevice, FusedAxisStepper, open_segment
from .steady_step import TUNE_DZ, TUNE_MEDIUM

if not __PYOPENCL_AVAILABLE__:
    raise ImportError("PyOpenCL is not available - cannot import OpenCLBackend")

import pyopencl as cl
import pyopencl.clmath as clmath
from pyopencl import array as cla
from pyvkfft.opencl import VkFFTApp
from pyvkfft.version import __version__ as PYVKFFT_VERSION, vkfft_version

from ..kernels.cl import LAUNCH_LOCK, OpenCLKernels
from ..kernels.cl_fused_axis import OpenCLPasses, fits
from ..kernels.fused_axis import PassShape

# Bytes. An upload up to here is a buffer created with its contents, which does not wait
# for the GPU: 0.014 ms against 0.7 for to_device while it computes, but 11 against 6-8
# at 128 MB (M3 Max, PyOpenCL 2026.1.2, 2026-12-22).
CREATED_UPLOAD_LIMIT = 8 << 20


def _upload(queue: cl.CommandQueue, array: Any) -> cla.Array:
    """Return a host array on the queue's device."""
    if (
        isinstance(array, np.ndarray)
        and 0 < array.nbytes <= CREATED_UPLOAD_LIMIT
        and array.flags.c_contiguous
        and not array.dtype.hasobject  # to_device refuses it; a buffer would not
    ):
        flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
        buffer = cl.Buffer(queue.context, flags, hostbuf=array)
        return cla.Array(queue, array.shape, array.dtype, data=buffer)
    return cla.to_device(queue, array)


class _VkFFTPlan:
    """VkFFT plan wrapper with .fft()/.ifft()/.ifft_unnorm() API.

    Matches _CuFFTPlan so that OpenCLKernels.linear_step can call
    plan.fft(A, A) / plan.ifft(A, A) / plan.ifft_unnorm(A, A)
    without knowing which FFT library is behind it.

    The three apps are built on first use. Each compiles its own kernels,
    and a given run needs at most two: the unnormalized one only where the
    1/N is folded into the propagator, the out-of-place one only for RK4.
    """

    __slots__ = ("_app", "_app_oop", "_app_unnorm", "_spec")

    def __init__(self, shape, dtype, queue, axes, ndim):
        self._spec = {
            "shape": shape,
            "dtype": dtype,
            "queue": queue,
            "axes": axes,
            "ndim": ndim,
        }
        self._app = None
        self._app_unnorm = None
        self._app_oop = None

    def _make(self, **extra):
        """Build a VkFFTApp for this plan's transform."""
        return VkFFTApp(**self._spec, **extra)

    @property
    def app(self):
        """Return the in-place, normalized app."""
        if self._app is None:
            self._app = self._make()
        return self._app

    @property
    def grid_rank(self):
        """Return how many trailing axes of the field the plan transforms."""
        return self._spec["ndim"]

    def fft(self, a, out):
        """Forward FFT (in-place when a is out)."""
        # A VkFFT app keeps its launch's parameters and sets its kernels' args.
        with LAUNCH_LOCK:
            return self.app.fft(a, out)

    def fft_oop(self, src, dest):
        """Out-of-place forward FFT (src is not modified)."""
        with LAUNCH_LOCK:
            if self._app_oop is None:
                self._app_oop = self._make(inplace=False)
            return self._app_oop.fft(src, dest)

    def ifft(self, a, out):
        """Inverse FFT (normalized by 1/N)."""
        with LAUNCH_LOCK:
            return self.app.ifft(a, out)

    def ifft_unnorm(self, a, out):
        """Inverse FFT without 1/N normalization."""
        with LAUNCH_LOCK:
            if self._app_unnorm is None:
                self._app_unnorm = self._make(norm=0)
            return self._app_unnorm.ifft(a, out)


class OpenCLFusedAxis(FusedAxisDevice):
    """The arrays and kernels the fused-axis passes run on, on an OpenCL queue."""

    library = "VkFFT"
    # RuntimeError: a build refused or that failed before; OSError: the tuner's
    # cache failed; cl.Error: the driver did, out of memory included.
    errors = (cl.Error, RuntimeError, OSError)
    out_of_memory = (cl.MemoryError,)
    label = "OpenCL"
    tuning_path = staticmethod(get_cl_tuning_cache_path)
    tiles = (8, 4, 2, 1)
    layouts = ((2, 0), (2, 4), (1, 0), (1, 4))

    def __init__(self, backend: "OpenCLBackend") -> None:
        """Take the backend whose queue the passes are launched on."""
        super().__init__(backend)
        self._queue = backend.queue
        self._passes: dict = {}

    def holds(self, array: Any) -> bool:
        """Whether an array is this device's."""
        return isinstance(array, cla.Array)

    def empty(self, shape: tuple) -> Any:
        """Return an uninitialized complex64 array."""
        return cla.empty(self._queue, shape, np.complex64)

    def upload(self, host: np.ndarray) -> Any:
        """Return a host array on the device."""
        return _upload(self._queue, host)

    def copy(self, field: Any, out: Any) -> None:
        """Copy a field into ``out``, of its shape."""
        out[...] = field

    def readable(self, field: Any) -> Any:
        """Return a field as a pass reads it: at the start of its buffer."""
        return field.copy() if field.offset else field

    def flat(self, array: Any, dtype: type) -> Any:
        """Return an array flat, contiguous and of a dtype, copied only if need be."""
        typed = array if array.dtype == dtype else array.astype(dtype)
        return self.readable(typed).reshape(-1)

    def spread(self, array: Any, shape: tuple, axes: int) -> Any:
        """Return a map broadcast over a field's batch, or None where it cannot be."""
        if array.shape[-axes:] != shape[-axes:]:
            return None
        try:
            return self.backend.broadcast_field(array, shape[:-axes], axes)
        except ValueError:
            return None

    def built(self, shape: PassShape) -> OpenCLPasses:
        """Return a shape's passes, made once a backend."""
        if shape not in self._passes:
            self._passes[shape] = OpenCLPasses(self._queue, shape)
        return self._passes[shape]

    def concatenate(self, arrays: tuple) -> Any:
        """Return one-dimensional arrays end to end."""
        return cla.concatenate(arrays, queue=self._queue)

    def identity(self) -> str:
        """Return the platform, the device, and its driver's and VkFFT's versions."""
        device = self._queue.device
        return (
            f"{device.platform.name} {device.name} driver {device.driver_version} "
            f"VkFFT {vkfft_version()} pyvkfft {PYVKFFT_VERSION}"
        )

    def fits(self, shape: PassShape) -> bool:
        """Whether a group of the shape is within the device's limits."""
        return fits(self._queue.device, shape)

    def seconds_of(
        self, step: Callable[[], Any], calls: int, *, warmup: int, looped: bool = True
    ) -> float:
        """Return the seconds the queue takes to run a step, its launches included."""
        for _ in range(warmup):
            step()
        self._queue.finish()
        start = time.perf_counter()
        for _ in range(calls):
            step()
        self._queue.finish()
        return time.perf_counter() - start

    def library_step(
        self, field: Any, V: Any, P: Any, plan: Any, *, fused: bool
    ) -> Callable:
        """Return a field's Lie step on VkFFT's path."""
        return functools.partial(
            self.backend.kernels.split_step_fused,
            field,
            P,
            V,
            TUNE_DZ,
            *TUNE_MEDIUM,
            Splitting.LIE,
            plan,
            unnorm_ifft=True,
        )


class OpenCLBackend(Backend):
    """OpenCL backend using PyOpenCL and VkFFT.

    Fuses aggressively: OpenCL has no equivalent of CUDA graph capture, so
    each avoided dispatch is a real saving.
    """

    has_linear_step = True
    supports_unnormalized_ifft = True
    has_fused_split_step = True
    has_fused_rk4_stage = True
    has_fused_rk4_stage_update = True
    has_fused_coupled_split_step = True
    takes_chi_segments = True
    takes_component_factors = True

    def __init__(self):
        super().__init__()
        self._context = cl.create_some_context(interactive=False)
        self._queue = cl.CommandQueue(self._context)
        self._kernels = None
        # A GPU's alone: PoCL 6.0 can lose a thread's registers across the
        # passes' barriers (docs/optimization-log.md, OpenCL).
        on_gpu = self._context.devices[0].type & cl.device_type.GPU
        self._fused_axis = OpenCLFusedAxis(self) if on_gpu else None

    @property
    def name(self) -> str:
        return "CL"

    @property
    def queue(self) -> Any:
        """Get OpenCL command queue."""
        return self._queue

    @property
    def context(self) -> Any:
        """Get OpenCL context."""
        return self._context

    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate array on OpenCL device."""
        return cla.zeros(self._queue, shape, dtype)

    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate real array on OpenCL device."""
        return cla.zeros(self._queue, shape, dtype)

    def increment_grid(self, lead: tuple, planes: tuple, dtype: np.dtype) -> Any:
        """Return ``P - 1``, in double precision where the device has it."""
        rows, columns, _ = planes[0]
        grids = cla.empty(self._queue, (len(planes), rows.size, *columns.shape), dtype)
        for index, factors in enumerate(planes):
            uploaded = (
                cla.to_device(
                    self._queue, factor.ravel().astype(self.kernels.factor_dtype)
                )
                for factor in factors
            )
            self.kernels.increment_grid(grids, index, *uploaded)
        return grids.reshape(*lead, rows.size, *columns.shape)

    def synchronize(self, array=None) -> None:
        """Drain the command queue."""
        self._queue.finish()

    def to_numpy(self, array: Any) -> np.ndarray:
        """Transfer from OpenCL device to CPU.

        Accepts an array that is already on the host, as ``cp.asnumpy`` and
        MLX's ``np.array`` both do; not every path through a solver leaves the
        field on the device.
        """
        return array.get() if hasattr(array, "get") else np.asarray(array)

    def from_numpy(self, array: Any) -> Any:
        """Transfer from CPU to OpenCL device.

        An array already on the device comes back as it is, as ``cp.asarray``
        and ``mx.array`` return theirs: a run may be given a device field, on
        this backend's queue. A Fortran-ordered one comes back as a row-major
        copy.
        """
        if isinstance(array, cla.Array):
            if array.flags.f_contiguous and not array.flags.c_contiguous:
                return cla.to_device(self._queue, np.ascontiguousarray(array.get()))
            return array
        return _upload(self._queue, array)

    def broadcast_field(self, array: Any, batch: tuple, grid_rank: int) -> Any:
        """Return the field copied up to ``(*batch, *grid)``, one grid per member.

        pyopencl has no broadcast and refuses to assign between shapes, so each
        member is one device copy of its source's grid, queued without a wait:
        64 of 1024^2 complex64 take 4.8 ms, about 100 GB/s, bound by the copy.

        Args:
            array (Any): Field on the device, ``(*held, *grid)``, contiguous.
            batch (tuple): Batch the field's own, ``held``, broadcasts to.
            grid_rank (int): Number of grid axes.

        Returns:
            Any: A new field of shape ``(*batch, *grid)``, on the device.
        """
        grid = tuple(array.shape[array.ndim - grid_rank :])
        held = tuple(array.shape[: array.ndim - grid_rank])
        members = np.arange(math.prod(held)).reshape(held)
        sources = np.broadcast_to(members, batch).ravel()
        out = self.allocate_field((sources.size, *grid), array.dtype)
        rows = array.reshape(-1, *grid)
        for member, source in enumerate(sources):
            out[member] = rows[int(source)]
        return out.reshape(*batch, *grid)

    def scaled_field(self, array: Any, factors: np.ndarray) -> Any:
        """Return ``factors * array``, every grid scaled in one launch."""
        return self.kernels.scaled_field(array, factors.ravel())

    def take_component(self, A: Any, component: int, grid_rank: int) -> Any:
        """Copy one component of a coupled field into a contiguous array.

        A batched component is strided, which pyopencl can neither copy nor
        assign into, so one rectangular copy gathers its rows: one row per
        member, each a whole grid long.

        A host array, which some paths still hand over, is taken as the base
        class takes it.

        Args:
            A (Any): Contiguous coupled field, of shape (..., 2, *grid).
            component (int): Component to take, 0 or 1.
            grid_rank (int): Number of grid axes.

        Returns:
            Any: The component, of shape (..., *grid).
        """
        if not isinstance(A, cla.Array):
            return super().take_component(A, component, grid_rank)
        lead, grid = A.shape[: -grid_rank - 1], A.shape[-grid_rank:]
        part = cla.empty(self._queue, lead + grid, A.dtype)
        row, rows, pitch, origin = self._component_rows(A, component, grid_rank)
        cl.enqueue_copy(
            self._queue,
            part.base_data,
            A.base_data,
            src_origin=(origin, 0, 0),
            dst_origin=(part.offset, 0, 0),
            region=(row, rows, 1),
            src_pitches=(pitch, 0),
            dst_pitches=(row, 0),
        )
        return part

    def put_component(self, A: Any, component: int, grid_rank: int, value: Any) -> None:
        """Write one component back into a coupled field, the mirror of take.

        Args:
            A (Any): Contiguous coupled field, of shape (..., 2, *grid), written
                in place.
            component (int): Component to write, 0 or 1.
            grid_rank (int): Number of grid axes.
            value (Any): Contiguous component, of shape (..., *grid).

        Raises:
            ValueError: If ``value`` is not contiguous.
        """
        if not isinstance(A, cla.Array):
            super().put_component(A, component, grid_rank, value)
            return
        if not value.flags.c_contiguous:
            raise ValueError(
                f"a component of shape {value.shape} is not contiguous; "
                "take it with take_component"
            )
        row, rows, pitch, origin = self._component_rows(A, component, grid_rank)
        cl.enqueue_copy(
            self._queue,
            A.base_data,
            value.base_data,
            src_origin=(value.offset, 0, 0),
            dst_origin=(origin, 0, 0),
            region=(row, rows, 1),
            src_pitches=(row, 0),
            dst_pitches=(pitch, 0),
        )

    def add_to_component(
        self,
        A: Any,
        component: int,
        grid_rank: int,
        profile: Any,
        scales: np.ndarray,
    ) -> None:
        """Add ``scales * profile`` to one component of a coupled field, by a kernel.

        Args:
            A (Any): Contiguous coupled field, of shape (..., 2, *grid).
            component (int): Component to add to, 0 or 1.
            grid_rank (int): Number of grid axes.
            profile (Any): Of any shape that broadcasts to ``(*batch, *grid)``,
                on the device.
            scales (np.ndarray): On the host: 0-d for one value, else one per
                member, of shape ``A.shape[:-1 - grid_rank]``.
        """
        if not isinstance(A, cla.Array):
            raise TypeError(
                f"add_to_component adds to a field on the device, not {type(A)}"
            )
        else:
            self.kernels.add_to_component(A, component, grid_rank, profile, scales)

    @staticmethod
    def _component_rows(A: Any, component: int, grid_rank: int) -> tuple:
        """Return where a component's rows sit in a coupled field's buffer.

        Args:
            A (Any): Coupled field, of shape (..., 2, *grid).
            component (int): Component, 0 or 1.
            grid_rank (int): Number of grid axes.

        Returns:
            tuple: ``(row, rows, pitch, origin)`` in bytes but ``rows``: one
                member's grid, the member count, the distance between members
                and the first row's place in the buffer.

        Raises:
            ValueError: If ``A`` is not contiguous.
        """
        if not A.flags.c_contiguous:
            raise ValueError(
                f"a coupled field of shape {A.shape} is not contiguous; the "
                "component copy reads it row by row"
            )
        row = math.prod(A.shape[-grid_rank:]) * A.dtype.itemsize
        rows = math.prod(A.shape[: -grid_rank - 1])
        pitch = A.shape[-grid_rank - 1] * row
        return row, rows, pitch, A.offset + component * row

    def _build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> list:
        """Build VkFFT app for OpenCL.

        Returns:
            list: List containing VkFFTApp instance (for consistency with CPU backend)

        """
        plan = _VkFFTPlan(shape, dtype, queue=self._queue, axes=axes, ndim=len(axes))
        return [plan]

    def fft(self, array: Any, plan: list) -> Any:
        """Perform forward FFT."""
        return plan[0].fft(array, array)

    def ifft(self, array: Any, plan: list, normalize: bool = True) -> Any:
        """Perform inverse FFT."""
        if normalize:
            return plan[0].ifft(array, array)
        return plan[0].ifft_unnorm(array, array)

    def fft_into(self, array: Any, out: Any, plan: list) -> Any:
        """Transform out of place: the copy and the transform are one pass."""
        plan[0].fft_oop(array, out)
        return out

    def norm(self, array: Any) -> float:
        """Reduce on the device where the reduction can be built.

        PyOpenCL generates its reduction kernels from a mako template, and
        mako is not a hard dependency of pyopencl. Without it every reduction
        raises ModuleNotFoundError -- not at import, but the first time one is
        asked for, as inside a callback partway through a propagation. The
        base class's host round trip serves then.
        """
        try:
            flat = array.reshape(-1)
            # A reduction's launches do not go through PyOpenCL's array hook.
            with LAUNCH_LOCK:
                return float(np.sqrt(cla.vdot(flat, flat).get().real))
        except ModuleNotFoundError:
            return super().norm(array)

    def exp(self, array: Any) -> Any:
        """Exponentiate without leaving this backend."""
        return clmath.exp(array)

    def open_segment(self, segment: Segment) -> FusedAxisStepper | None:
        """Open a segment in the fused-axis passes, where they serve it; else None.

        Args:
            segment (Segment): The steps, and everything they read.

        Returns:
            FusedAxisStepper or None: The stepper, or None where VkFFT steps.
        """
        if self._fused_axis is None:
            return None
        else:
            return open_segment(self._fused_axis, segment)

    @property
    def kernels(self) -> Any:
        """Return OpenCL kernels."""
        if self._kernels is None:
            self._kernels = OpenCLKernels(self._context, self._queue)
        return self._kernels

    def supports_double_precision(self) -> bool:
        """Check OpenCL device double precision support.

        Asked of this backend's own device, so importing NLSE does not need
        to create a context to find out.
        """
        return bool(self._context.devices[0].double_fp_config)
