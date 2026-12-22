"""OpenCL kernels using native OpenCL C code.

Hand-written OpenCL C kernels with fused operations for maximum performance.
Supports both single (float32/complex64) and double (float64/complex128) precision
on devices that support double precision.
"""

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyopencl as cl
from pyopencl import array as cla

from ..backends.backend import INCREMENT_WEIGHT, Splitting, multiplier_of
from . import moments, pair_peak, templating
from .batching import (
    check_device_map,
    check_reservoir_operands,
    held_scales,
    loop_depth,
    member_depth,
    member_grid,
    member_values,
    noise_pairs,
    scalar_value,
    uploaded_scales,
)
from .chi import check_chi_arguments, check_noise_arguments, chi_potential
from .templating import (
    COMPLEX_V_SUFFIX,
    INCREMENT_PREFIX,
    NO_RABI_COUPLING,
    REAL_V_SUFFIX,
    RabiPlacement,
)

# How OpenCL C opens a kernel.
KERNEL_DECL = "__kernel void"

# What a complex128 program opens with: fp64 is an optional extension of
# OpenCL C (the OpenCL C specification, "cl_khr_fp64").
FP64_PRAGMA = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n\n"

# Work-items a group of the bandwidth-bound kernels take where it divides
# their count: Apple M3 Max's CL_DEVICE_MAX_WORK_GROUP_SIZE, the largest it
# launches. Unmeasured: c6449e4, which set it, records no timing.
LOCAL_SIZE = 256

# intensity_moments' arguments' types (shared_source/intensity_moments.h):
# four buffers, the partials, then size, weighted_first and weighted_second.
MOMENTS_ARG_DTYPES = [None] * 5 + [np.int32] * 3
# pair_peak's (shared_source/pair_peak.h): the field, the terms and the partials,
# then size, set_step and point_step.
PAIR_PEAK_ARG_DTYPES = [None] * 3 + [np.int32] * 3
# The source and the argument types of each reduction to the host, by kernel.
REDUCTIONS = {
    "intensity_moments": (templating.moments_source, MOMENTS_ARG_DTYPES),
    "pair_peak": (templating.pair_peak_source, PAIR_PEAK_ARG_DTYPES),
}

# chi_medium's integer arguments' types after its five buffers and three
# floats (shared_source/chi_medium.h): potential_kind, potential_size, size,
# points, table_batched, count.
CHI_INT_DTYPES = [np.int32, np.int64, np.int64, np.int32, np.int32, np.int64]
# chi_noise_scales' integer arguments' types after its four buffers and two
# floats: size, points, table_batched, count.
NOISE_SCALES_INT_DTYPES = [np.int64, np.int32, np.int32, np.int64]
# Each shared chi kernel's argument types after the field's real type: None a
# buffer, "real" that type.
CHI_KERNEL_ARGS = {
    "chi_medium": [None] * 5 + ["real"] * 3 + CHI_INT_DTYPES,
    "chi_noise_scales": [None] * 4 + ["real"] * 2 + NOISE_SCALES_INT_DTYPES,
}

# radial_product's argument types (shared_source/radial_product.h): out, in,
# base, the matrix, the scale and the multiplier, then rows, nodes and stage.
RADIAL_ARG_DTYPES = [None] * 6 + [np.int32] * 3

# add_noise's argument types: the field, the scales, then count, points per
# grid, seed and draw (cl_source/noise.cl).
NOISE_ARG_DTYPES = [None, None, np.uint64, np.uint64, np.uint64, np.uint64]

# The width whose linear step adds IFFT((P - 1) FFT(A)) to A, the solver
# handing its kernels P - 1 (NLSE._steps_by_increment); complex128 multiplies by
# P (docs/optimization-log.md, "The complex64 linear step adds its change on
# OpenCL").
INCREMENT_DTYPE = np.dtype(np.complex64)
# Increment buffers kept, one field each, the least recently stepped shape
# dropped first: a run steps one shape, and a second solver sharing the backend
# from another thread steps without allocating (256 MiB a buffer at 2048² x8).
INCREMENT_BUFFERS = 2
# Held by every launch (arguments set, then enqueued) and across launches sharing
# a scratch buffer. Not covered: PyOpenCL's reductions and take/put launch their
# own kernels directly, so a callback using them from two threads takes it itself.
LAUNCH_LOCK = threading.RLock()
# Bytes. Sharing the host's memory, an upload up to here is a buffer created with it, no
# wait for the GPU: 0.014 ms, to_device 0.7 while it computes; at 128 MB 11 against 6-8
# (M3 Max). RTX 3050: to_device wins at every size (0.21 against 0.25 ms). PyOpenCL
# 2026.1.2, 2026-12-22.
CREATED_UPLOAD_LIMIT = 8 << 20
# The array kernels' hook set before this import, or None: run under LAUNCH_LOCK.
_ARRAY_KERNEL_HOOK = cla.ARRAY_KERNEL_EXEC_HOOK


def upload(queue: cl.CommandQueue, array: Any) -> cla.Array:
    """Return a host array on the queue's device."""
    if (
        isinstance(array, np.ndarray)
        and queue.device.host_unified_memory
        and 0 < array.nbytes <= CREATED_UPLOAD_LIMIT
        and array.flags.c_contiguous
        and not array.dtype.hasobject  # to_device refuses it; a buffer would not
    ):
        flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
        buffer = cl.Buffer(queue.context, flags, hostbuf=array)
        return cla.Array(queue, array.shape, array.dtype, data=buffer)
    return cla.to_device(queue, array)


def _check_double_support(context):
    """Check if context devices support double precision.

    Args:
        context (PyOpenCL context): PyOpenCL context

    Returns:
        bool: True if all devices support double precision

    """
    for device in context.devices:
        if device.double_fp_config == 0:
            return False
    return True


# A batch runs one launch per simulation whose numbers or grids differ (_launches),
# on the slice its global_offset places it; members that share them are dimension 1
# of one launch. Grids read grid[get_global_id(0) - get_global_offset(0)],
# contiguous to the compiler: an int offset or an idx % n_grid wrap cost
# apply_propagator 3x at 1024^2 unbatched (commit 41fa968).


def _v_args(V):
    """Return a potential's buffer and the index of its first element in it.

    The one offset a kernel takes as an argument, as OpenCL passes no pointer
    into a buffer. It is free: square_mod_nl_prop_v takes as long with it as
    without (docs/optimization-log.md, "A potential's start").

    Args:
        V (cla.Array): A potential, or a member's block of one.

    Returns:
        tuple: ``(buffer, start)``, as a kernel's V_ARG takes them.
    """
    return V.base_data, V.offset // V.dtype.itemsize


def _load_kernel_template():
    """Load OpenCL kernel template from file.

    Returns:
        str: The mode #defines, loss_series.h, then the kernel template with
            {{placeholders}}.

    """
    template_path = Path(__file__).parent / "cl_source" / "kernels.cl"
    loss = templating.loss_source("OpenCL")
    return templating.mode_defines() + loss + template_path.read_text()


def _get_kernel_source(dtype, double_factors=False):
    """Generate OpenCL C kernel source for a field's width.

    Args:
        dtype (npt.DTypeLike): Complex type of the field: complex64 or complex128.
        double_factors (bool): Whether increment_grid's factors are double2,
            which the device has to support.

    Returns:
        str: String containing all kernel source code

    Raises:
        ValueError: If the field is of a width no OpenCL source is written for.

    """
    grids = templating.expand_grid_blocks(
        _load_kernel_template(), KERNEL_DECL, "OpenCL"
    )
    twins = templating.expand_increment_blocks(grids, KERNEL_DECL, "__global ")
    template = templating.expand_v_blocks(twins, KERNEL_DECL, "__global ", v_start=True)
    source = templating.fill_types(template, dtype, "OpenCL")
    source = source.replace(
        "{{FACTOR2_TYPE}}", "double2" if double_factors else "float2"
    )
    if double_factors or np.dtype(dtype) == np.complex128:
        return FP64_PRAGMA + source
    return source


def _compile_kernels(context, dtype):
    """Compile OpenCL kernels for a field's width.

    Not cached here: OpenCLKernels keeps its kernels per dtype, and a module
    cache would keep every context alive (16 fds each on NVIDIA). The caller
    checks that the device has double precision before asking for complex128.

    Args:
        context (PyOpenCL context): PyOpenCL context
        dtype (npt.DTypeLike): Complex type of the field: complex64 or complex128.

    Returns:
        cl.Program: Compiled cl.Program

    """
    # Compile with aggressive optimizations
    source = _get_kernel_source(dtype, _check_double_support(context))
    build_options = [
        # No unsafe math (so no -cl-fast-relaxed-math): reassociation rounded a kernel
        # and its no-V twin differently on POCL. No -cl-finite-math-only: Isat defaults
        # to np.inf. See docs/optimization-log.md.
        "-cl-mad-enable",
    ]

    return cl.Program(context, source).build(options=" ".join(build_options))


def _compile_noise(context, dtype):
    """Compile cl_source/noise.cl for a field's width.

    Built apart, without -cl-mad-enable, so that it rounds as
    native/cpu/noise.cpp does (cl_source/noise.cl).

    Args:
        context (PyOpenCL context): PyOpenCL context
        dtype (npt.DTypeLike): Complex type of the field: complex64 or complex128.

    Returns:
        cl.Program: The built program.
    """
    template = (Path(__file__).parent / "cl_source" / "noise.cl").read_text()
    source = templating.fill_types(template, dtype, "OpenCL")
    if np.dtype(dtype) == np.complex128:
        source = FP64_PRAGMA + source
    return cl.Program(context, source).build()


def _compile_shared(context, dtype, render):
    """Compile a shared_source program for a field's width.

    Args:
        context (PyOpenCL context): PyOpenCL context
        dtype (npt.DTypeLike): Complex type of the field: complex64 or complex128.
        render (Callable): The templating function that writes it at a width
            and dialect: ``templating.moments_source`` or ``chi_source``.

    Returns:
        cl.Program: The built program.
    """
    source = render(dtype, "OpenCL")
    if np.dtype(dtype) == np.complex128:
        source = FP64_PRAGMA + source
    return cl.Program(context, source).build()


class ProfileStrides(NamedTuple):
    """How add_to_component reads a broadcast profile."""

    nx: int  # of the grid
    block: int  # points from a member's block to the next's, 0 for a shared grid
    row: int
    col: int
    blocks: np.ndarray | None  # each member's block, where not the member itself


def _profile_strides(own: tuple, extent: tuple, grid_rank: int) -> ProfileStrides:
    """Return how to read a profile of shape own as broadcast to extent.

    Args:
        own (tuple): The profile's shape, which broadcasts to extent.
        extent (tuple): ``(*batch, *grid)``.
        grid_rank (int): Number of grid axes.

    Returns:
        ProfileStrides: The kernel's arguments.

    Raises:
        ValueError: If the profile's rows are neither one nor the grid's.
    """
    own = (1,) * (len(extent) - len(own)) + own
    batch, grid = extent[:-grid_rank], extent[-grid_rank:]
    own_batch, own_grid = own[:-grid_rank], own[-grid_rank:]
    nx, own_nx = grid[-1], own_grid[-1]
    own_rows = math.prod(own_grid[:-1])
    if own_rows not in (1, math.prod(grid[:-1])):
        raise ValueError(f"profile of shape {own} has part of the rows of {grid}")
    whole = own_grid == grid
    members = math.prod(own_batch)
    blocks = None
    if members != 1 and own_batch != batch:
        index = np.arange(members, dtype=np.int32).reshape(own_batch)
        blocks = np.ascontiguousarray(np.broadcast_to(index, batch))
    return ProfileStrides(
        nx=nx,
        block=math.prod(own_grid) if members > 1 else 0,
        row=nx if whole else (own_nx if own_rows > 1 else 0),
        col=1 if whole or own_nx > 1 else 0,
        blocks=blocks,
    )


class LockedKernel:
    """A ``cl.Kernel`` whose launch holds ``LAUNCH_LOCK``.

    A launch sets the kernel's arguments, then enqueues it, and clSetKernelArg
    is not thread-safe on one cl_kernel object.
    """

    __slots__ = ("_kernel",)

    def __init__(self, kernel):
        """Wrap a kernel.

        Args:
            kernel (cl.Kernel): The kernel, its argument types set.
        """
        self._kernel = kernel

    def __call__(self, *args, **kwargs):
        """Launch as ``cl.Kernel.__call__`` does, and return its event."""
        with LAUNCH_LOCK:
            return self._kernel(*args, **kwargs)

    def get_work_group_info(self, what, device):
        """Return ``cl.Kernel.get_work_group_info``'s answer."""
        return self._kernel.get_work_group_info(what, device)


def _launch_array_kernel(kernel, queue, global_size, local_size, *args, wait_for=None):
    """Launch one of PyOpenCL's array kernels as it would, one thread at a time."""
    with LAUNCH_LOCK:
        if _ARRAY_KERNEL_HOOK is None:
            return kernel(queue, global_size, local_size, *args, wait_for=wait_for)
        else:
            return _ARRAY_KERNEL_HOOK(
                kernel, queue, global_size, local_size, *args, wait_for=wait_for
            )


# PyOpenCL caches its array kernels per context.
cla.ARRAY_KERNEL_EXEC_HOOK = _launch_array_kernel


def _typed_kernel(program, name, dtypes):
    """Return a kernel that takes its scalar arguments with these types.

    Untyped, pyopencl spends 130-150 us a launch on each scalar argument on
    Apple's OpenCL and 10-14 us on NVIDIA's (docs/optimization-log.md).

    Args:
        program (cl.Program): The built program.
        name (str): Kernel name.
        dtypes (list): One entry per argument: None for a buffer, the numpy scalar type
            otherwise, from ``templating.kernel_arg_dtypes``.

    Returns:
        LockedKernel: The kernel, its argument types set.
    """
    kernel = cl.Kernel(program, name)
    if len(dtypes) != kernel.num_args:
        raise RuntimeError(
            f"kernel {name} takes {kernel.num_args} arguments, but its source "
            f"parses to {len(dtypes)}"
        )
    kernel.set_scalar_arg_dtypes(dtypes)
    return LockedKernel(kernel)


class OpenCLKernels:
    """OpenCL C kernels for NLSE operations.

    Supports both single and double precision (if device supports it).
    Kernels are compiled once and cached for reuse.
    """

    def __init__(self, context, queue):
        """Initialize kernel wrapper (compilation happens lazily).

        Args:
            context (OpenCL context): OpenCL context
            queue (OpenCL command queue): OpenCL command queue
        """
        self.context = context
        self.queue = queue

        # Check and cache double precision support
        self._double_supported = _check_double_support(context)
        # What increment_grid takes its factors in (FACTOR2_TYPE, kernels.cl).
        self.factor_dtype = np.dtype(
            np.complex128 if self._double_supported else np.complex64
        )

        # Kernel objects, by field dtype (the only cache of kernels.cl's program)
        self._kernels = {}
        # The noise kernel, by field dtype
        self._noise_kernels = {}
        # The noise's scales last uploaded, by shape and dtype (held_scales)
        self._noise_scales = {}
        # The drive's last set of scales per member, by shape and dtype (held_scales)
        self._drive_scales = {}
        # Each of REDUCTIONS' kernel and group size, by name and field dtype
        self._reduction_kernels = {}
        # intensity_moments' saturations and partials, by members and dtype
        self._moment_buffers = {}
        # chi_medium's and chi_noise_scales' kernels and group sizes, by
        # field dtype then kernel name: one program builds both
        self._chi_kernels = {}
        # radial_product's kernel and group size, by field dtype
        self._radial_kernels = {}
        # The field-sized buffers of the increment and the radial spectrum, by
        # shape and dtype, the least recently used first (INCREMENT_BUFFERS of
        # them; _field_scratch).
        self._increments: OrderedDict = OrderedDict()

    def _get_kernels(self, dtype):
        """Get compiled kernels for given dtype, compiling if needed.

        Args:
            dtype (numpy.dtype): numpy dtype (complex64 or complex128)

        Returns:
            dict: Dictionary of compiled kernel objects

        Raises:
            RuntimeError:
                If the field is complex128 and the device has no double precision.
            ValueError: If the field is of a width no OpenCL source is written for.

        """
        dtype = np.dtype(dtype)
        if dtype not in self._kernels:
            with LAUNCH_LOCK:
                if dtype not in self._kernels:
                    self._require_width(dtype)
                    program = _compile_kernels(self.context, dtype)

                    # Cache kernel objects to avoid repeated retrieval. The key is the
                    # kernel's own name, so a V-reading kernel is reached as <name> with
                    # no potential, <name>_v with a real one and <name>_cv with a
                    # complex one -- see _v_kernel.
                    dtypes = templating.kernel_arg_dtypes(
                        _get_kernel_source(dtype), KERNEL_DECL
                    )
                    self._kernels[dtype] = {
                        name: _typed_kernel(program, name, types)
                        for name, types in dtypes.items()
                    }

        return self._kernels[dtype]

    def _require_width(self, dtype):
        """Refuse a field this device cannot compute in.

        Args:
            dtype (numpy.dtype): numpy dtype (complex64 or complex128)

        Raises:
            RuntimeError:
                If the field is complex128 and the device has no double precision.
        """
        if dtype == np.complex128 and not self._double_supported:
            raise RuntimeError(
                f"Double precision (complex128) not supported on this OpenCL "
                f"device ({self.context.devices[0].name}). Use complex64 instead."
            )

    def _launches(self, A, params=(), grid=None):
        """Return the launches that cover a field: one, unless its members differ.

        Args:
            A (cla.Array): The field the launches cover.
            params (tuple): Physical parameters, any of which may vary over the leading
                (batch) axes of the field.
            grid (cla.Array or None):
                A grid-shaped array the kernel reads at ``GRID_ID`` (kernels.cl),
                broadcasting against the field. One the field's shape needs no
                launch of its own; one shared by a batch is read by every member.

        Returns:
            list of tuple: ``(offset, global_size, local_size, values)``. ``offset`` is both
                the launch's global offset and the amount the kernel subtracts to
                address the grid; it is 0 for a single launch. ``values`` holds the
                launch's value of each parameter, then, when a grid is given, the
                block of it the launch reads from its start.
        """
        grids = () if grid is None else (grid,)
        return self._member_launches(A.shape, params, grids)

    def _member_launches(self, shape, params, grids, depth=0):
        """Return ``_launches``'s launches for a shape, with any number of grids.

        A list, not a generator: an unbatched step takes one launch, and a
        generator per kernel call cost it measurably.

        Args:
            shape (tuple of int): Shape the launches cover.
            params (tuple): Physical parameters, as for ``_launches``.
            grids (tuple of cla.Array): Grids read at the launch offset, as for
                ``_launches``; their blocks follow the parameters in ``values``.
            depth (int): Leading axes that are members at least, whatever the
                parameters and grids need. Those past the last one along which a
                parameter or a grid varies share a launch's dimension 1.

        Returns:
            list of tuple: As for ``_launches``.
        """
        depth = max(depth, loop_depth(shape, params, grids))
        if not depth:
            points = math.prod(shape)
            return [(0, (points,), self._local_size(points), (*params, *grids))]
        outer = member_depth(shape, params, grids, depth)
        size = math.prod(shape[depth:])
        members = math.prod(shape[outer:depth])
        if not members:
            return []
        local = self._local_size(size)
        global_size = (size,)
        if members > 1:
            global_size = (size, members)
            # Named in both dimensions: a driver's own choice costs 10x.
            local = None if local is None else (*local, 1)
        columns = [member_values(p, shape, outer) for p in params]
        launches = []
        for member, index in enumerate(np.ndindex(*shape[:outer])):
            blocks = tuple(member_grid(g, shape, index) for g in grids)
            launches.append(
                (
                    member * members * size,
                    global_size,
                    local,
                    (*(column[member] for column in columns), *blocks),
                )
            )
        return launches

    @staticmethod
    def _v_kernel(kernels, base, V):
        """Return the twin of this kernel that matches the potential.

        A complex V is an absorbing potential: its imaginary part is gain or
        loss rather than phase. None, real and complex each get their own
        compiled kernel, so a run pays for exactly the case it is in.

        Args:
            kernels (dict): Compiled kernels for this precision.
            base (str): Name of the kernel, without a potential suffix.
            V (cla.Array or None): The potential.

        Returns:
            LockedKernel: The no-V, real-V or complex-V twin.
        """
        if V is None:
            return kernels[base]
        if V.dtype.kind == "c":
            return kernels[base + COMPLEX_V_SUFFIX]
        return kernels[base + REAL_V_SUFFIX]

    @staticmethod
    def _offset(offset, global_size):
        """Return the global_offset argument, or None when there is none.

        It has an entry per dimension of the launch; members' is 0.
        """
        return (offset, 0)[: len(global_size)] if offset else None

    def _coupled_launches(self, A, params, V1, V2, grid_rank):
        """Return the launches that cover a coupled field, as ``_launches`` does.

        Args:
            A (cla.Array): Coupled field, (..., 2, *grid).
            params (tuple): Physical parameters, scalars or arrays that broadcast
                against one component: the field without its component axis.
            V1 (cla.Array or None): Potential of the first component, or None.
            V2 (cla.Array or None): Potential of the second, given with V1.
            grid_rank (int): Number of grid axes.

        Returns:
            list of tuple: ``(offset, global_size, local_size, values, V1, V2)``,
                over one component's points: ``offset`` is where the member's
                pair starts in the field, ``values`` its parameters and V1, V2
                the blocks of the potentials it reads (None without one).
        """
        axis = A.ndim - 1 - grid_rank
        if not axis:
            # One pair: its parameters are one value each and V spans its grid.
            points = A.size // 2
            return [(0, (points,), self._local_size(points), params, V1, V2)]
        shape = A.shape[:axis] + A.shape[axis + 1 :]
        grids = () if V1 is None else (V1, V2)
        count = len(params)
        # A kernel reads a pair at idx and idx + N_sq (PAIR_ID strides by pairs),
        # and a member's pair starts at twice its offset in one component.
        return [
            (2 * offset, gs, ls, values[:count], *(values[count:] or (None, None)))
            for offset, gs, ls, values in self._member_launches(
                shape, params, grids, axis
            )
        ]

    def _launch_coupled(
        self, kerns, base, V1, V2, gs, ls, buffers, n, params, offset=0
    ):
        """Launch a coupled kernel, passing the potentials only if there are any.

        The potential-free twin takes a shorter argument list rather than a
        null pointer, so which arguments to pass is settled by the same fact
        that settles which kernel to call. Written out at the call site that
        is two things to keep in step at every call.

        Args:
            kerns (dict): Compiled kernels for this precision.
            base (str): Kernel name, without a potential suffix; ``_v_kernel`` picks the
                twin matching a real or complex V.
            V1 (cla.Array or None):
                Potential for the first component. None means the whole run has
                none, and selects the shorter argument list.
            V2 (cla.Array or None):
                Potential for the second component. Passed with V1 or not at all.
            gs (tuple): Global size.
            ls (tuple or None): Local size.
            buffers (tuple):
                The field buffers this kernel takes ahead of the potentials.
            n (np.int32): Element count the kernel indexes with.
            params (tuple):
                The scalars after ``n``: the physical parameters, cast to the
                field's precision, then for ``coupled_nl_prop_c`` the cosine and
                sine of the Rabi angle and its ``np.int32`` RabiPlacement.
            offset (int): The launch's global offset, 0 for none.

        Returns:
            cl.Event: Whatever the launch returns.
        """
        if V1 is not None:
            kernel = self._v_kernel(kerns, base, V1)
            args = (*buffers, *_v_args(V1), *_v_args(V2), n, *params)
        else:
            kernel = kerns[base]
            args = (*buffers, n, *params)
        # The keyword alone costs an unbatched launch measurably: pass it when set.
        if offset:
            start = self._offset(offset, gs)
            return kernel(self.queue, gs, ls, *args, global_offset=start)
        return kernel(self.queue, gs, ls, *args)

    def linear_step(self, A, propagator, plan, unnorm_ifft=False):
        """Fused linear propagation: FFT + propagator multiply + IFFT.

        Args:
            A (cla.Array): Complex field array (modified in-place)
            propagator (cla.Array):
                Pre-computed propagator array (pre-divided by N_fft when
                unnorm_ifft is True)
            plan (_VkFFTPlan or VkFFTApp): Pre-built FFT plan
            unnorm_ifft (bool):
                If True, use unnormalized IFFT (1/N absorbed into propagator).

        Returns:
            cla.Array: The propagated field A.
        """
        plan.fft(A, A)
        self.apply_propagator(A, propagator)
        if unnorm_ifft:
            plan.ifft_unnorm(A, A)
        else:
            plan.ifft(A, A)
        return A

    def linear_increment_step(self, A, increment, plan, unnorm_ifft=False):
        """Add IFFT(increment FFT(A)) to A: complex64's linear step, P = 1 + increment.

        The ``linear_increment_step`` hook ``Backend`` documents: ``_increment_of``,
        then ``A += increment`` in one pass.

        Args:
            A (cla.Array): complex64 field, modified in place.
            increment (cla.Array): ``P - 1``, of A's shape or its grid's (divided
                by N_fft when unnorm_ifft is True).
            plan (_VkFFTPlan): The plan the solver built for A.
            unnorm_ifft (bool): If True, use the unnormalized inverse transform.

        Returns:
            cla.Array: The propagated field A.

        Raises:
            ValueError: If A or increment is not complex64.
        """
        if A.dtype != INCREMENT_DTYPE or increment.dtype != INCREMENT_DTYPE:
            raise ValueError(
                f"linear_increment_step takes complex64 A and increment, not "
                f"{A.dtype} and {increment.dtype}"
            )
        else:
            with LAUNCH_LOCK:
                stepped = self._increment_of(A, increment, plan, unnorm_ifft)
                self.rk4_accumulate(A, INCREMENT_WEIGHT, stepped)
            return A

    def _field_scratch(self, A):
        """Return the buffer of A's shape and dtype, kept while recently used.

        One buffer per shape and dtype among the ``INCREMENT_BUFFERS`` most
        recently asked for; hold ``LAUNCH_LOCK`` until the launch that
        reads it is queued. A dropped buffer is freed once the launches queued
        on it are done (clReleaseMemObject).

        Args:
            A (cla.Array): Field the buffer is sized for.

        Returns:
            cla.Array: The buffer, its content undefined.
        """
        key = (A.shape, np.dtype(A.dtype))
        if key in self._increments:
            self._increments.move_to_end(key)
        else:
            self._increments[key] = cla.empty(self.queue, A.shape, A.dtype)
            while len(self._increments) > INCREMENT_BUFFERS:
                self._increments.popitem(last=False)
        return self._increments[key]

    def _increment_of(self, A, increment, plan, unnorm_ifft):
        """Return IFFT(increment FFT(A)) in the buffer of A's shape, A untouched.

        Args:
            A (cla.Array): Field to transform (not modified).
            increment (cla.Array): ``P - 1``, as ``linear_increment_step`` takes it.
            plan (_VkFFTPlan): Pre-built FFT plan (must support fft_oop).
            unnorm_ifft (bool): If True, use the unnormalized inverse transform.

        Returns:
            cla.Array: The buffer, holding the increment.
        """
        return self._linear_into(
            A, self._field_scratch(A), increment, plan, unnorm_ifft
        )

    def increment_nl_prop(
        self,
        A: cla.Array,
        increment: cla.Array,
        V: cla.Array | None,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Write ``square_mod_nl_prop`` of A + increment into A, in one pass.

        The kernel is square_mod_nl_prop's increment twin
        (``templating.expand_increment_blocks``).

        Args:
            A (cla.Array): complex64 field (modified in-place).
            increment (cla.Array): What the linear step adds to A, of A's shape.
            V (cla.Array or None): Pre-scaled potential, or None.
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cla.Array: The modified field array A.
        """
        params = (dz, alpha, g, Isat)
        kernel = self._v_kernel(
            self._get_kernels(A.dtype), INCREMENT_PREFIX + "square_mod_nl_prop", V
        )
        for offset, gs, ls, values in self._launches(A, params, V):
            potential = () if V is None else _v_args(values[len(params)])
            kernel(
                self.queue,
                gs,
                ls,
                A.data,
                increment.data,
                *potential,
                *self._cast_params(A.dtype, *values[: len(params)]),
                global_offset=self._offset(offset, gs),
            )
        return A

    def nl_prop(
        self,
        A: cla.Array,
        A_sq: cla.Array,
        dz: float,
        alpha: float,
        V: cla.Array,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused nonlinear propagation kernel (with potential).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            A_sq (cla.Array): Intensity array (|A|^2)
            dz (float): Propagation step
            alpha (float): Loss coefficient
            V (cla.Array): Potential array
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cla.Array: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, (*params, V_m) in self._launches(
            A, (dz, alpha, g, Isat), V
        ):
            dz_c, alpha_c, g_c, Isat_c = self._cast_params(A.dtype, *params)
            self._v_kernel(kernels, "nl_prop", V)(
                self.queue,
                gs,
                ls,
                A.data,
                A_sq.data,
                *_v_args(V_m),
                dz_c,
                alpha_c,
                g_c,
                Isat_c,
                global_offset=self._offset(offset, gs),
            )
        return A

    def nl_prop_without_V(
        self,
        A: cla.Array,
        A_sq: cla.Array,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused nonlinear propagation kernel (without potential).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            A_sq (cla.Array): Intensity array (|A|^2)
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cla.Array: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, params in self._launches(A, (dz, alpha, g, Isat)):
            dz_c, alpha_c, g_c, Isat_c = self._cast_params(A.dtype, *params)
            kernels["nl_prop"](
                self.queue,
                gs,
                ls,
                A.data,
                A_sq.data,
                dz_c,
                alpha_c,
                g_c,
                Isat_c,
                global_offset=self._offset(offset, gs),
            )
        return A

    def nl_prop_c(
        self,
        A1: cla.Array,
        A_sq_1: cla.Array,
        A_sq_2: cla.Array,
        dz: float,
        alpha: float,
        V: cla.Array,
        g11: float,
        g12: float,
        Isat1: float,
        Isat2: float,
        alpha2: float,
    ) -> cla.Array:
        """Fused coupled nonlinear propagation (with potential).

        Args:
            A1 (cla.Array): Complex field (component 1)
            A_sq_1 (cla.Array): Intensity of component 1
            A_sq_2 (cla.Array): Intensity of component 2
            dz (float): Propagation step
            alpha (float): Loss coefficient (component 1)
            V (cla.Array): Potential array
            g11 (float): Self-interaction strength
            g12 (float): Cross-interaction strength
            Isat1 (float): Saturation intensity (component 1)
            Isat2 (float): Saturation intensity (component 2)
            alpha2 (float): Loss coefficient (component 2)

        Returns:
            cla.Array: The modified field array A1.
        """
        kernels = self._get_kernels(A1.dtype)
        params = (dz, alpha, g11, g12, Isat1, Isat2, alpha2)
        for offset, gs, ls, (*values, V_m) in self._launches(A1, params, V):
            self._v_kernel(kernels, "nl_prop_c", V)(
                self.queue,
                gs,
                ls,
                A1.data,
                A_sq_1.data,
                A_sq_2.data,
                *_v_args(V_m),
                *self._cast_params(A1.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A1

    def nl_prop_without_V_c(
        self,
        A1: cla.Array,
        A_sq_1: cla.Array,
        A_sq_2: cla.Array,
        dz: float,
        alpha: float,
        g11: float,
        g12: float,
        Isat1: float,
        Isat2: float,
        alpha2: float,
    ) -> cla.Array:
        """Fused coupled nonlinear propagation (without potential).

        Args:
            A1 (cla.Array): Complex field (component 1)
            A_sq_1 (cla.Array): Intensity of component 1
            A_sq_2 (cla.Array): Intensity of component 2
            dz (float): Propagation step
            alpha (float): Loss coefficient (component 1)
            g11 (float): Self-interaction strength
            g12 (float): Cross-interaction strength
            Isat1 (float): Saturation intensity (component 1)
            Isat2 (float): Saturation intensity (component 2)
            alpha2 (float): Loss coefficient (component 2)

        Returns:
            cla.Array: The modified field array A1.
        """
        kernels = self._get_kernels(A1.dtype)
        params = (dz, alpha, g11, g12, Isat1, Isat2, alpha2)
        for offset, gs, ls, values in self._launches(A1, params):
            kernels["nl_prop_c"](
                self.queue,
                gs,
                ls,
                A1.data,
                A_sq_1.data,
                A_sq_2.data,
                *self._cast_params(A1.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A1

    def _grid_launch(self, name, dtype, shape, buffers, params, medium, V):
        """Launch the grid twin of ``name`` matching V, over a field's members.

        The twin takes ``buffers``, V, the ``params`` (numbers) and the
        ``medium`` terms, each a grid read as V is (``_v_args``), in that order.

        Args:
            name (str): The plain kernel's name, without a potential suffix.
            dtype (np.dtype): The field's dtype.
            shape (tuple): The field's shape, which the launches cover.
            buffers (tuple of cla.Array): The kernel's leading arrays.
            params (tuple): Numbers: dz, or nothing.
            medium (tuple of cla.Array): The medium terms, at the grid's extent.
            V (cla.Array or None): The potential.
        """
        kernels = self._get_kernels(dtype)
        kernel = self._v_kernel(kernels, templating.GRID_PREFIX + name, V)
        grids = medium if V is None else (V, *medium)
        for offset, gs, ls, values in self._member_launches(shape, params, grids):
            numbers, blocks = values[: len(params)], values[len(params) :]
            starts = [_v_args(block) for block in blocks]
            kernel(
                self.queue,
                gs,
                ls,
                *(buffer.data for buffer in buffers),
                *(starts[0] if V is not None else ()),
                *self._cast_params(dtype, *numbers),
                *(arg for start in starts[V is not None :] for arg in start),
                global_offset=self._offset(offset, gs),
            )

    def grid_nl_prop(self, A, A_sq, dz, alpha, V, g, Isat):
        """``nl_prop`` with alpha, g and Isat grids."""
        medium = (alpha, g, Isat)
        self._grid_launch("nl_prop", A.dtype, A.shape, (A, A_sq), (dz,), medium, V)
        return A

    def grid_nl_prop_without_V(self, A, A_sq, dz, alpha, g, Isat):
        """``nl_prop_without_V`` with alpha, g and Isat grids."""
        medium = (alpha, g, Isat)
        self._grid_launch("nl_prop", A.dtype, A.shape, (A, A_sq), (dz,), medium, None)
        return A

    def grid_nl_prop_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, V, g11, g12, Isat1, Isat2, alpha2
    ):
        """``nl_prop_c`` with every medium term a grid."""
        medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
        buffers = (A1, A_sq_1, A_sq_2)
        self._grid_launch("nl_prop_c", A1.dtype, A1.shape, buffers, (dz,), medium, V)
        return A1

    def grid_nl_prop_without_V_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, g11, g12, Isat1, Isat2, alpha2
    ):
        """``nl_prop_without_V_c`` with every medium term a grid."""
        medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
        buffers = (A1, A_sq_1, A_sq_2)
        self._grid_launch("nl_prop_c", A1.dtype, A1.shape, buffers, (dz,), medium, None)
        return A1

    def grid_rk4_nl_rhs(self, A_prop, A, A_sq, alpha, g, Isat):
        """``rk4_nl_rhs`` with alpha, g and Isat grids."""
        buffers = (A_prop, A, A_sq)
        medium = (alpha, g, Isat)
        self._grid_launch("rk4_nl_rhs", A.dtype, A.shape, buffers, (), medium, None)
        return A_prop

    def grid_rk4_nl_rhs_v(self, A_prop, A, A_sq, V, alpha, g, Isat):
        """``rk4_nl_rhs_v`` with alpha, g and Isat grids."""
        buffers = (A_prop, A, A_sq)
        medium = (alpha, g, Isat)
        self._grid_launch("rk4_nl_rhs", A.dtype, A.shape, buffers, (), medium, V)
        return A_prop

    def grid_rk4_nl_rhs_c(
        self, A_prop, A_orig, A_sq_1, A_sq_2, alpha, g11, g12, Isat1, Isat2
    ):
        """``rk4_nl_rhs_c`` with every medium term a grid."""
        buffers = (A_prop, A_orig, A_sq_1, A_sq_2)
        medium = (alpha, g11, g12, Isat1, Isat2)
        self._grid_launch(
            "rk4_nl_rhs_c", A_orig.dtype, A_orig.shape, buffers, (), medium, None
        )
        return A_prop

    def grid_rk4_nl_rhs_c_v(
        self, A_prop, A_orig, A_sq_1, A_sq_2, V, alpha, g11, g12, Isat1, Isat2
    ):
        """``rk4_nl_rhs_c_v`` with every medium term a grid."""
        buffers = (A_prop, A_orig, A_sq_1, A_sq_2)
        medium = (alpha, g11, g12, Isat1, Isat2)
        self._grid_launch(
            "rk4_nl_rhs_c", A_orig.dtype, A_orig.shape, buffers, (), medium, V
        )
        return A_prop

    def square_mod(self, A: cla.Array, A_sq: cla.Array) -> cla.Array:
        """Compute square modulus (intensity).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            A_sq (cla.Array): Output intensity array

        Returns:
            cla.Array: The modified intensity array A_sq.
        """
        kernels = self._get_kernels(A.dtype)
        global_size = (int(A.size),)
        kernels["square_mod"](self.queue, global_size, None, A.data, A_sq.data)
        return A_sq

    def intensity_moments(self, A, members, first=None, second=None, isat=None):
        """Return each member's moments of ``|A|^2`` (kernels/moments.py).

        One launch, ``moments.GROUPS`` groups per member; each group's
        partials come back and are folded on the host in float64.

        Args:
            A (cla.Array): The field, contiguous.
            members (int): Equal contiguous blocks A is cut into.
            first (cla.Array or None): Real weights of A's size and width.
            second (cla.Array or None): Real weights of A's size and width.
            isat (Any): One saturation, or one per member; None for none.

        Returns:
            np.ndarray: ``(members, MOMENTS)`` float64.
        """
        kernel, group = self._reduction_kernel("intensity_moments", A.dtype)
        size = moments.member_size(A, members)
        real = np.dtype(A.dtype).type(0).real.dtype
        inverse_host = (1 / moments.member_isat(isat, members)).astype(real)
        with LAUNCH_LOCK:
            partials = self._moment_scratch(members, real)
            inverse = upload(self.queue, inverse_host)
            kernel(
                self.queue,
                (group * moments.GROUPS, members),
                (group, 1),
                A.data,
                A.data if first is None else first.data,
                A.data if second is None else second.data,
                inverse.data,
                partials.data,
                size,
                int(first is not None),
                int(second is not None),
            )
            host = partials.get(queue=self.queue)
        return moments.fold_partials(host)

    def pair_peak(self, A, terms):
        """Return each member's fastest interaction rate (kernels/pair_peak.py).

        One launch, ``moments.GROUPS`` groups per member; each group's peak
        comes back in a buffer of the call's own.

        Args:
            A (cla.Array): The coupled field, contiguous.
            terms (pair_peak.PairTerms): Its medium, at A's real width.

        Returns:
            np.ndarray: ``(members,)`` float64.
        """
        kernel, group = self._reduction_kernel("pair_peak", A.dtype)
        size, members = pair_peak.member_points(A, terms), len(terms.scale)
        roots = np.empty((members, moments.GROUPS), terms.values.dtype)
        partials = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, roots.nbytes)
        kernel(
            self.queue,
            (group * moments.GROUPS, members),
            (group, 1),
            A.data,
            terms.values.data,
            partials,
            size,
            *terms.steps,
        )
        cl.enqueue_copy(self.queue, roots, partials)
        return pair_peak.fold_roots(roots, terms.scale)

    def _reduction_kernel(self, name, dtype):
        """Return one of ``REDUCTIONS`` for a width, and its group size.

        The group is ``moments.GROUP`` items, or the largest power of two the
        kernel may run on this device.

        Args:
            name (str): The kernel.
            dtype (np.dtype): Complex type of the field.

        Returns:
            tuple: The ``LockedKernel``, and the items of a group.
        """
        key = (name, np.dtype(dtype))
        if key not in self._reduction_kernels:
            with LAUNCH_LOCK:
                if key not in self._reduction_kernels:
                    self._require_width(key[1])
                    render, arg_dtypes = REDUCTIONS[name]
                    program = _compile_shared(self.context, dtype, render)
                    kernel = _typed_kernel(program, name, arg_dtypes)
                    limit = kernel.get_work_group_info(
                        cl.kernel_work_group_info.WORK_GROUP_SIZE, self.queue.device
                    )
                    self._reduction_kernels[key] = (kernel, moments.group_size(limit))
        return self._reduction_kernels[key]

    def _moment_scratch(self, members, real):
        """Return the partials buffer for this many members.

        Args:
            members (int): Members of the field.
            real (np.dtype): Real width of the field.

        Returns:
            cla.Array: ``(members, GROUPS, MOMENTS)`` partials.
        """
        key = (members, np.dtype(real).str)
        if key not in self._moment_buffers:
            self._moment_buffers[key] = cla.empty(
                self.queue, (members, moments.GROUPS, moments.MOMENTS), real
            )
        return self._moment_buffers[key]

    def _radial_kernel(self, dtype):
        """Return the radial_product kernel for a width, and its group size.

        Args:
            dtype (np.dtype): Complex type of the field.

        Returns:
            tuple: The ``LockedKernel``, and the items of a group: ``RADIAL_GROUP``
                or the largest power of two the kernel may run on this device.
        """
        dtype = np.dtype(dtype)
        if dtype not in self._radial_kernels:
            with LAUNCH_LOCK:
                if dtype not in self._radial_kernels:
                    self._require_width(dtype)
                    program = _compile_shared(
                        self.context, dtype, templating.radial_source
                    )
                    kernel = _typed_kernel(program, "radial_product", RADIAL_ARG_DTYPES)
                    limit = kernel.get_work_group_info(
                        cl.kernel_work_group_info.WORK_GROUP_SIZE, self.queue.device
                    )
                    group = min(templating.RADIAL_GROUP, moments.group_size(limit))
                    self._radial_kernels[dtype] = (kernel, group)
        return self._radial_kernels[dtype]

    def radial_multiply(self, A, multiplier, matrix, scale, increment):
        """Apply NLSE_radial's spectral multiplier to A in place, row by row.

        A <- [A +] (T (multiplier * (T (scale * A)))) / scale over A's last
        axis, as kernels/cpu.py's: two launches of shared_source/radial_product.h.

        Args:
            A (cla.Array): Field (..., nodes), modified in place.
            multiplier (cla.Array): (nodes,) spectral multiplier, at A's width.
            matrix (cla.Array): (nodes, nodes) real symmetric Hankel matrix T.
            scale (cla.Array): (nodes,) real scale s.
            increment (bool): Add the product to A rather than replace A.

        Returns:
            cla.Array: A, written.
        """
        kernel, group = self._radial_kernel(A.dtype)
        nodes = A.shape[-1]
        rows = A.size // nodes
        back = templating.RADIAL_BACK_ADD if increment else templating.RADIAL_BACK
        with LAUNCH_LOCK:
            spectrum = self._field_scratch(A)
            for out, field, stage in (
                (spectrum, A, templating.RADIAL_FORWARD),
                (A, spectrum, back),
            ):
                kernel(
                    self.queue,
                    (nodes * group,),
                    (group,),
                    out.data,
                    field.data,
                    A.data,
                    matrix.data,
                    scale.data,
                    multiplier.data,
                    rows,
                    nodes,
                    stage,
                )
        return A

    def chi_medium(self, A, V, dz, table, below, offset, step, peak):
        """Step A through a chi(I) medium over dz, in place (shared_source/chi_medium.h).

        One launch over every member, each reading its own table when the
        table is batched.

        Args:
            A (cla.Array): Field, ``(*batch, *grid)``, contiguous, written in place.
            V (cla.Array or None): Scaled potential, real or complex, of A's
                shape or a trailing part of it.
            dz (float): Step in m, negative to step back.
            table (cla.Array): k/2 chi at the nodes at A's width, ``(*batch,
                points)`` or ``(points,)`` (kernels/chi.py).
            below (cla.Array): ``k/2 (chi(0) - chi[0])``, one per table, flat.
            offset (float): Node coordinate of ``|A|^2 = 1``.
            step (float): ln I between nodes.
            peak (cla.Array): One float32, raised to the largest ``|A|^2`` read.

        Returns:
            cla.Array: A, stepped.
        """
        name = "chi_medium"
        check_chi_arguments(A, table, below, peak, name)
        kernel, group = self._chi_kernel(A.dtype, name)
        kind, size = chi_potential(A, V, name)
        count = A.size
        if count == 0:
            return A
        else:
            kernel(
                self.queue,
                (-(-count // group) * group,),
                (group,),
                A.data,
                table.data if V is None else V.data,
                table.data,
                below.data,
                peak.data,
                dz,
                offset,
                step,
                int(kind),
                size,
                count // below.size,
                table.shape[-1],
                int(table.ndim > 1),
                count,
            )
            return A

    def _chi_kernel(self, dtype, name="chi_medium"):
        """Return a shared chi kernel for a width, and its group size.

        Args:
            dtype (np.dtype): Complex type of the field.
            name (str): ``"chi_medium"`` or ``"chi_noise_scales"``.

        Returns:
            tuple: The ``LockedKernel``, and the items of a group: ``moments.GROUP``
                or the largest power of two the kernel may run on this device.
        """
        dtype = np.dtype(dtype)
        if dtype not in self._chi_kernels:
            with LAUNCH_LOCK:
                if dtype not in self._chi_kernels:
                    self._require_width(dtype)
                    program = _compile_shared(
                        self.context, dtype, templating.chi_source
                    )
                    real = dtype.type(0).real.dtype.type
                    kernels = {}
                    for kernel_name, args in CHI_KERNEL_ARGS.items():
                        types = [real if arg == "real" else arg for arg in args]
                        kernel = _typed_kernel(program, kernel_name, types)
                        limit = kernel.get_work_group_info(
                            cl.kernel_work_group_info.WORK_GROUP_SIZE, self.queue.device
                        )
                        kernels[kernel_name] = (kernel, moments.group_size(limit))
                    self._chi_kernels[dtype] = kernels
        return self._chi_kernels[dtype][name]

    def chi_noise_scales(self, A, table, below, offset, step, scales):
        """Write LossNoise's deviation at each element's ``|A|^2`` into scales.

        The root of ``table`` read by chi_medium's rules, one launch over every
        member (shared_source/chi_medium.h chi_noise_scales).

        Args:
            A (cla.Array): Field, ``(*batch, *grid)``, contiguous, read.
            table (cla.Array): sigma^2 times the variance per quadrature at the
                nodes, real at A's width, ``(*batch, points)`` or ``(points,)``.
            below (cla.Array): The zero-intensity value less ``table[..., 0]``,
                one per table, flat.
            offset (float): Node coordinate of ``|A|^2 = 1``.
            step (float): ln I between nodes.
            scales (cla.Array): Map of A's shape at its real width, contiguous,
                written.

        Returns:
            cla.Array: scales, written.
        """
        check_noise_arguments(A, table, below, scales)
        kernel, group = self._chi_kernel(A.dtype, "chi_noise_scales")
        count = A.size
        if count == 0:
            return scales
        else:
            kernel(
                self.queue,
                (-(-count // group) * group,),
                (group,),
                A.data,
                scales.data,
                table.data,
                below.data,
                offset,
                step,
                count // below.size,
                table.shape[-1],
                int(table.ndim > 1),
                count,
            )
            return scales

    def square_mod_nl_prop(
        self,
        A: cla.Array,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused square_mod + nl_prop_without_V (eliminates kernel launch overhead).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cla.Array: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, params in self._launches(A, (dz, alpha, g, Isat)):
            dz_c, alpha_c, g_c, Isat_c = self._cast_params(A.dtype, *params)
            kernels["square_mod_nl_prop"](
                self.queue,
                gs,
                ls,
                A.data,
                dz_c,
                alpha_c,
                g_c,
                Isat_c,
                global_offset=self._offset(offset, gs),
            )
        return A

    def square_mod_nl_prop_v(
        self,
        A: cla.Array,
        V: cla.Array,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused square_mod + nl_prop (with potential, eliminates kernel launch overhead).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            V (cla.Array): Potential array
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cla.Array: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, (*params, V_m) in self._launches(
            A, (dz, alpha, g, Isat), V
        ):
            dz_c, alpha_c, g_c, Isat_c = self._cast_params(A.dtype, *params)
            self._v_kernel(kernels, "square_mod_nl_prop", V)(
                self.queue,
                gs,
                ls,
                A.data,
                *_v_args(V_m),
                dz_c,
                alpha_c,
                g_c,
                Isat_c,
                global_offset=self._offset(offset, gs),
            )
        return A

    def apply_propagator(self, A: cla.Array, propagator: cla.Array) -> cla.Array:
        """Apply linear propagator (replaces slow PyOpenCL array expression).

        Args:
            A (cla.Array): Complex field array (complex64 or complex128)
            propagator (cla.Array): Pre-computed propagator array

        Returns:
            cla.Array: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        if propagator.shape == A.shape:
            # One launch, taken directly: the launch list costs a small step.
            kernels["apply_propagator"](
                self.queue, (A.size,), self._local_size(A.size), A.data, propagator.data
            )
            return A
        for offset, gs, ls, (prop,) in self._launches(A, grid=propagator):
            # .data refuses a view past the buffer's start.
            # shortcut: a propagator per member is copied each launch; give
            # apply_propagator a start, as a potential has, if that run gets common.
            kernels["apply_propagator"](
                self.queue,
                gs,
                ls,
                A.data,
                (prop.copy() if prop.offset else prop).data,
                global_offset=self._offset(offset, gs),
            )
        return A

    def increment_grid(
        self,
        grids: cla.Array,
        plane: int,
        rows: cla.Array,
        columns: cla.Array,
        offsets: cla.Array,
    ) -> None:
        """Write ``(rows + offsets) * columns`` into one plane of the grids.

        Args:
            grids (cla.Array): The planes, a whole array.
            plane (int): Which one is written.
            rows (cla.Array): Raveled, one value per point of the grid's first axis.
            columns (cla.Array): Raveled, over the grid's other axes.
            offsets (cla.Array): As columns.
        """
        self._get_kernels(grids.dtype)["increment_grid"](
            self.queue,
            (1, rows.size, columns.size),
            None,
            grids.data,
            rows.data,
            columns.data,
            offsets.data,
            global_offset=(plane, 0, 0),
        )

    def scaled_field(self, A: cla.Array, factors: np.ndarray) -> cla.Array:
        """Return each grid of A times its own factor, in one launch.

        Args:
            A (cla.Array): Row-major field, ``(*lead, *grid)``.
            factors (np.ndarray): 1D, of A's real width, one factor per grid.

        Returns:
            cla.Array: The scaled field, a new array of A's shape.
        """
        out = cla.empty(self.queue, A.shape, A.dtype)
        # An empty batch has nothing to launch over.
        if A.size:
            sent = cla.to_device(self.queue, np.ascontiguousarray(factors))
            self._get_kernels(A.dtype)["scaled_field"](
                self.queue,
                (A.size // factors.size, factors.size),
                None,
                out.data,
                A.data,
                sent.data,
            )
        return out

    def rabi_coupling(
        self, A1: cla.Array, A2: cla.Array, dz: float, omega: float
    ) -> tuple[cla.Array, cla.Array]:
        """Apply Rabi coupling term using native OpenCL C kernel.

        Args:
            A1 (cla.Array): First field component
            A2 (cla.Array): Second field component
            dz (float): Solver step
            omega (float): Rabi coupling strength

        Returns:
            tuple[cla.Array, cla.Array]: The modified field arrays (A1, A2).
        """
        kernels = self._get_kernels(A1.dtype)
        for offset, gs, ls, (omega_m,) in self._launches(A1, (omega,)):
            angle = scalar_value(omega_m) * dz
            cosm1_c, sin_c = self._cast_params(
                A1.dtype, *templating.rabi_rotation_terms(angle)
            )
            kernels["rabi_coupling"](
                self.queue,
                gs,
                ls,
                A1.data,
                A2.data,
                cosm1_c,
                sin_c,
                global_offset=self._offset(offset, gs),
            )
        return A1, A2

    def reservoir_step(
        self, A1: cla.Array, A2: cla.Array, n: cla.Array, *coefficients: Any
    ) -> tuple[cla.Array, cla.Array, cla.Array]:
        """Apply the DDGPE reservoir's exact sub-flow over a step, in place.

        Args:
            A1 (cla.Array): Exciton component
            A2 (cla.Array): Cavity component, of A1's shape
            n (cla.Array): Reservoir density, of A1's shape
            *coefficients (Any):
                amplitude, decay, gain, phase_n and phase_i, each a float or an
                array with one value per member.

        Returns:
            tuple[cla.Array, cla.Array, cla.Array]: A1, A2 and n, mapped.
        """
        check_reservoir_operands(A1, A2, n, np.finfo(A1.dtype).dtype)
        kernels = self._get_kernels(A1.dtype)
        for offset, gs, ls, values in self._launches(A1, coefficients):
            kernels["reservoir_step"](
                self.queue,
                gs,
                ls,
                A1.data,
                A2.data,
                n.data,
                *self._cast_params(A1.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A1, A2, n

    def rabi_slope(
        self, k1: cla.Array, k2: cla.Array, A1: cla.Array, A2: cla.Array, omega: float
    ) -> tuple[cla.Array, cla.Array]:
        """Add the Rabi coupling to the two components' RK4 slopes, in place.

        ``k1 - 1j * omega * A2`` and ``k2 - 1j * omega * A1``: the slope of the
        rotation ``rabi_coupling`` applies over a step.

        Args:
            k1 (cla.Array): Slope of the first component (modified in-place)
            k2 (cla.Array): Slope of the second component (modified in-place)
            A1 (cla.Array): First component the slopes were evaluated at
            A2 (cla.Array): Second component the slopes were evaluated at
            omega (float or numpy.ndarray): Rabi coupling strength, possibly one
                per simulation

        Returns:
            tuple[cla.Array, cla.Array]: The modified slopes (k1, k2).
        """
        kernels = self._get_kernels(k1.dtype)
        for offset, gs, ls, values in self._launches(k1, (omega,)):
            kernels["rabi_slope"](
                self.queue,
                gs,
                ls,
                k1.data,
                k2.data,
                A1.data,
                A2.data,
                *self._cast_params(k1.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return k1, k2

    def add_to_component(
        self,
        A: cla.Array,
        component: int,
        grid_rank: int,
        profile: cla.Array,
        scales: np.ndarray,
    ) -> None:
        """Add ``scales * profile`` to one component of a coupled field, in one launch.

        pyopencl can add neither to a batch's strided component nor, silently,
        to a slice with `+=`, nor broadcast a scale per member; the kernel
        indexes the component and the member's scale itself.

        Args:
            A (cla.Array): Contiguous coupled field, of shape (..., 2, *grid).
            component (int): Component to add to, 0 or 1.
            grid_rank (int): Number of grid axes.
            profile (cla.Array): Contiguous, of any shape that broadcasts to
                ``(*batch, *grid)``, on the device. Another dtype is cast to A's,
                as numpy's ``A += profile`` casts.
            scales (np.ndarray): On the host: 0-d for one value, else one per
                member, of shape ``A.shape[:-1 - grid_rank]``. One value is a
                launch argument; a set per member is uploaded when it differs
                from the last one added (held_scales), without blocking.

        Raises:
            ValueError: If A or profile is not contiguous, or profile does not
                broadcast to ``(*batch, *grid)``.
        """
        size = math.prod(A.shape[-grid_rank:])
        points = A.size // 2
        if not (A.flags.c_contiguous and profile.flags.c_contiguous):
            raise ValueError("add_to_component takes contiguous arrays")
        # A device profile of the user's may be real, or of the other width.
        profile = profile if profile.dtype == A.dtype else profile.astype(A.dtype)
        batch = tuple(A.shape[: A.ndim - 1 - grid_rank])
        extent = (*batch, *A.shape[-grid_rank:])
        try:
            spread = np.broadcast_shapes(profile.shape, extent)
        except ValueError:  # numpy's message names neither profile nor field
            spread = None
        if spread != extent:
            raise ValueError(
                f"profile of shape {profile.shape} does not broadcast to {extent}"
            )
        strides = _profile_strides(profile.shape, extent, grid_rank)
        blocks = None
        if strides.blocks is not None:
            # Copied at creation: nothing to wait for on the queue.
            flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
            blocks = cl.Buffer(self.context, flags, hostbuf=strides.blocks)
        # Held scales are refilled in place: nothing may come before their launch
        with LAUNCH_LOCK:
            if np.ndim(scales) == 0:
                # One value: launch arguments, and the profile stands in, unread.
                one, members = complex(scales), profile
            else:
                # Flat, one per member: the kernel reads its member's.
                values = np.broadcast_to(scales, batch).astype(A.dtype).reshape(-1)
                one = 0j
                members = held_scales(self._drive_scales, values, self._upload_scales)
            self._get_kernels(A.dtype)["add_to_component"](
                self.queue,
                (points,),
                self._local_size(points),
                A.data,
                profile.data,
                members.data,
                # Unindexed, the profile stands in, unread.
                profile.data if blocks is None else blocks,
                *self._cast_params(A.dtype, one.real, one.imag),
                np.int32(size),
                np.int32(component),
                np.int32(strides.nx),
                np.int32(strides.block),
                np.int32(strides.row),
                np.int32(strides.col),
                np.int32(blocks is not None),
                np.int32(members is not profile),
            )

    def add_noise(
        self, A: cla.Array, grid_rank: int, scales: np.ndarray, seed: int, draw: int
    ) -> None:
        """Add complex Gaussian noise to A, in place: Philox4x32-10 and Box-Muller.

        The bits of kernels.cpu.add_noise for the same seed and draw, drawn on
        the device.

        Args:
            A (cla.Array): The field, complex64 or complex128, contiguous.
            grid_rank (int): Number of grid axes, the last ones of A.
            scales (np.ndarray or cla.Array): Each quadrature's standard
                deviation: one per grid, of shape ``A.shape[:-grid_rank]``, or
                one per element, of A's shape. A map already on the device,
                at A's width, is read in place; a host map is uploaded each call.
            seed (int): The generator's key, in [0, 2**64).
            draw (int): The draw's index, in [0, 2**64): a new one per call.

        Raises:
            ValueError: If A is not contiguous or scales is neither one value per
                grid nor one per element.
            TypeError: If a device map is not at A's width.
            RuntimeError: If A is complex128 and the device has no double precision.
        """
        if not A.flags.c_contiguous:
            raise ValueError("add_noise takes a contiguous field")
        else:
            # Not A.real.dtype: a cla.Array's real part is a kernel and a new array.
            width = np.finfo(A.dtype).dtype
            # Held scales are refilled in place: nothing may come before their launch
            with LAUNCH_LOCK:
                if isinstance(scales, cla.Array):
                    check_device_map(
                        scales.shape,
                        scales.dtype,
                        scales.flags.c_contiguous,
                        A.shape,
                        width,
                    )
                    device, size = scales, 1
                else:
                    device, size = uploaded_scales(
                        scales,
                        A.shape,
                        grid_rank,
                        width,
                        self._noise_scales,
                        self._upload_scales,
                    )
                dtype = np.dtype(A.dtype)
                if dtype not in self._noise_kernels:
                    self._require_width(dtype)
                    program = _compile_noise(self.context, dtype)
                    self._noise_kernels[dtype] = _typed_kernel(
                        program, "add_noise", NOISE_ARG_DTYPES
                    )
                pairs = noise_pairs(A.size)
                self._noise_kernels[dtype](
                    self.queue,
                    (pairs,),
                    self._local_size(pairs),
                    A.data,
                    device.data,
                    A.size,
                    size,
                    seed,
                    draw,
                )

    def _upload_scales(self, values, device):
        """Put a kernel's scales on the device, without blocking the queue.

        The in-order queue runs the copy before the next launch, and the copy's
        event, kept by the array, holds the host buffer until it is done.

        Args:
            values (np.ndarray): The scales.
            device (cla.Array | None): The buffer to refill, or None for a new one.

        Returns:
            cla.Array: The device copy.
        """
        if device is None:
            return cla.to_device(self.queue, values, async_=True)
        else:
            device.set(values, async_=True)
            return device

    def _cast_params(self, dtype, *values):
        """Cast scalar parameters to appropriate precision.

        Skips re-casting values that are already the correct numpy scalar type.
        A one-value array is cast as its value: a typed kernel takes no array.

        Args:
            dtype (numpy.dtype): Target dtype (complex64 or complex128)
            values (float or numpy.ndarray):
                Scalar values to cast, or arrays of one value

        Returns:
            list: Cast values.
        """
        fp = np.float32 if dtype == np.complex64 else np.float64
        return [v if type(v) is fp else fp(scalar_value(v)) for v in values]

    def rk4_axpy(
        self,
        out: cla.Array,
        A: cla.Array,
        c: float,
        k: cla.Array,
    ) -> cla.Array:
        """Compute out = A + c * k element-wise for RK4 stage arguments.

        Args:
            out (cla.Array): Output array (modified in-place)
            A (cla.Array): Base field
            c (float): Scalar coefficient
            k (cla.Array): RK4 slope array

        Returns:
            cla.Array: The modified output array.
        """
        kernels = self._get_kernels(A.dtype)
        gs = (int(A.size),)
        (c_cast,) = self._cast_params(A.dtype, c)
        kernels["rk4_axpy"](
            self.queue, gs, self._local_size(A.size), out.data, A.data, c_cast, k.data
        )
        return out

    def rk4_accumulate(
        self,
        acc: cla.Array,
        w: float,
        k: cla.Array,
    ) -> cla.Array:
        """Compute acc += w * k element-wise for RK4 weighted accumulation.

        Args:
            acc (cla.Array): Accumulator array (modified in-place)
            w (float): Weight coefficient
            k (cla.Array): RK4 slope array

        Returns:
            cla.Array: The modified accumulator array.
        """
        kernels = self._get_kernels(acc.dtype)
        gs = (int(acc.size),)
        (w_cast,) = self._cast_params(acc.dtype, w)
        kernels["rk4_accumulate"](
            self.queue, gs, self._local_size(acc.size), acc.data, w_cast, k.data
        )
        return acc

    def rk4_set_and_axpy(
        self,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        k: cla.Array,
        c: float,
    ) -> tuple[cla.Array, cla.Array]:
        """Fused: acc = k, out = A + c * k (RK4 stage 1 update).

        Combines the copy-to-acc and axpy-to-A_tmp into a single kernel.

        Args:
            acc (cla.Array): Accumulator (set to k, in-place)
            out (cla.Array): Output array (set to A + c*k, in-place)
            A (cla.Array): Base field
            k (cla.Array): RK4 slope array
            c (float): Scalar coefficient for A_tmp

        Returns:
            tuple[cla.Array, cla.Array]: The modified (acc, out) arrays.
        """
        kernels = self._get_kernels(A.dtype)
        gs = (int(A.size),)
        (c_cast,) = self._cast_params(A.dtype, c)
        kernels["rk4_set_and_axpy"](
            self.queue,
            gs,
            self._local_size(A.size),
            acc.data,
            out.data,
            A.data,
            k.data,
            c_cast,
        )
        return acc, out

    def rk4_acc_and_axpy(
        self,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        k: cla.Array,
        w: float,
        c: float,
    ) -> tuple[cla.Array, cla.Array]:
        """Fused: acc += w * k, out = A + c * k (RK4 stages 2-3 update).

        Combines the accumulate-to-acc and axpy-to-A_tmp into a single kernel.

        Args:
            acc (cla.Array): Accumulator (modified in-place)
            out (cla.Array): Output array (set to A + c*k, in-place)
            A (cla.Array): Base field
            k (cla.Array): RK4 slope array
            w (float): Accumulate weight
            c (float): Scalar coefficient for A_tmp

        Returns:
            tuple[cla.Array, cla.Array]: The modified (acc, out) arrays.
        """
        kernels = self._get_kernels(A.dtype)
        w_cast, c_cast = self._cast_params(A.dtype, w, c)
        kernels["rk4_acc_and_axpy"](
            self.queue,
            (int(A.size),),
            self._local_size(A.size),
            acc.data,
            out.data,
            A.data,
            k.data,
            w_cast,
            c_cast,
        )
        return acc, out

    def rk4_nl_rhs(
        self,
        A_prop: cla.Array,
        A: cla.Array,
        A_sq: cla.Array,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Accumulate nonlinear RHS for RK4 (no potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A (cla.Array): Original field
            A_sq (cla.Array): Field modulus squared
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, values in self._launches(A, (alpha, g, Isat)):
            kernels["rk4_nl_rhs"](
                self.queue,
                gs,
                ls,
                A_prop.data,
                A.data,
                A_sq.data,
                *self._cast_params(A.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    def rk4_nl_rhs_v(
        self,
        A_prop: cla.Array,
        A: cla.Array,
        A_sq: cla.Array,
        V: cla.Array,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Accumulate nonlinear RHS for RK4 (with potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A (cla.Array): Original field
            A_sq (cla.Array): Field modulus squared
            V (cla.Array): Potential (pre-scaled)
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, (*values, V_m) in self._launches(A, (alpha, g, Isat), V):
            self._v_kernel(kernels, "rk4_nl_rhs", V)(
                self.queue,
                gs,
                ls,
                A_prop.data,
                A.data,
                A_sq.data,
                *_v_args(V_m),
                *self._cast_params(A.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    def square_mod_rk4_nl_rhs(
        self,
        A_prop: cla.Array,
        A: cla.Array,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused |A|^2 + RK4 NL RHS (no potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A (cla.Array): Original field
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, values in self._launches(A, (alpha, g, Isat)):
            kernels["square_mod_rk4_nl_rhs"](
                self.queue,
                gs,
                ls,
                A_prop.data,
                A.data,
                *self._cast_params(A.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    def square_mod_rk4_nl_rhs_v(
        self,
        A_prop: cla.Array,
        A: cla.Array,
        V: cla.Array,
        alpha: float,
        g: float,
        Isat: float,
    ) -> cla.Array:
        """Fused |A|^2 + RK4 NL RHS (with potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A (cla.Array): Original field
            V (cla.Array): Potential (pre-scaled)
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        for offset, gs, ls, (*values, V_m) in self._launches(A, (alpha, g, Isat), V):
            self._v_kernel(kernels, "square_mod_rk4_nl_rhs", V)(
                self.queue,
                gs,
                ls,
                A_prop.data,
                A.data,
                *_v_args(V_m),
                *self._cast_params(A.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    def rk4_nl_rhs_c(
        self,
        A_prop: cla.Array,
        A_orig: cla.Array,
        A_sq_1: cla.Array,
        A_sq_2: cla.Array,
        alpha: float,
        g11: float,
        g12: float,
        Isat1: float,
        Isat2: float,
    ) -> cla.Array:
        """Accumulate coupled nonlinear RHS for RK4 (no potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A_orig (cla.Array): Original field (this component)
            A_sq_1 (cla.Array): Modulus squared of first component
            A_sq_2 (cla.Array): Modulus squared of second component
            alpha (float): Losses
            g11 (float): Intra-component interactions
            g12 (float): Inter-component interactions
            Isat1 (float): Saturation parameter of first component
            Isat2 (float): Saturation parameter of second component

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A_orig.dtype)
        params = (alpha, g11, g12, Isat1, Isat2)
        for offset, gs, ls, values in self._launches(A_orig, params):
            kernels["rk4_nl_rhs_c"](
                self.queue,
                gs,
                ls,
                A_prop.data,
                A_orig.data,
                A_sq_1.data,
                A_sq_2.data,
                *self._cast_params(A_orig.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    def rk4_nl_rhs_c_v(
        self,
        A_prop: cla.Array,
        A_orig: cla.Array,
        A_sq_1: cla.Array,
        A_sq_2: cla.Array,
        V: cla.Array,
        alpha: float,
        g11: float,
        g12: float,
        Isat1: float,
        Isat2: float,
    ) -> cla.Array:
        """Accumulate coupled nonlinear RHS for RK4 (with potential).

        Args:
            A_prop (cla.Array): Linearly propagated field (modified in-place)
            A_orig (cla.Array): Original field (this component)
            A_sq_1 (cla.Array): Modulus squared of first component
            A_sq_2 (cla.Array): Modulus squared of second component
            V (cla.Array): Potential (pre-scaled)
            alpha (float): Losses
            g11 (float): Intra-component interactions
            g12 (float): Inter-component interactions
            Isat1 (float): Saturation parameter of first component
            Isat2 (float): Saturation parameter of second component

        Returns:
            cla.Array: The modified A_prop.
        """
        kernels = self._get_kernels(A_orig.dtype)
        params = (alpha, g11, g12, Isat1, Isat2)
        for offset, gs, ls, (*values, V_m) in self._launches(A_orig, params, V):
            self._v_kernel(kernels, "rk4_nl_rhs_c", V)(
                self.queue,
                gs,
                ls,
                A_prop.data,
                A_orig.data,
                A_sq_1.data,
                A_sq_2.data,
                *_v_args(V_m),
                *self._cast_params(A_orig.dtype, *values),
                global_offset=self._offset(offset, gs),
            )
        return A_prop

    # ── Fused multi-dispatch methods ─────────────────────────────────────────
    # These chain multiple GPU operations in a single Python call to eliminate
    # interpreter overhead between kernel dispatches.

    def _local_size(self, global_n):
        """Return optimal local work size for bandwidth-bound kernels."""
        if global_n >= LOCAL_SIZE and global_n % LOCAL_SIZE == 0:
            return (LOCAL_SIZE,)
        return None

    def split_step_fused(
        self,
        A: cla.Array,
        propagator: cla.Array,
        V_scaled: cla.Array | None,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
        splitting: Splitting,
        plan,
        unnorm_ifft: bool = False,
        factors: Callable | None = None,
    ) -> cla.Array:
        """Fused split step: all GPU operations in one Python call.

        Chains FFT + apply_propagator + IFFT + nonlinear step (and an
        additional NL half-step for Strang) without returning
        to the solver between dispatches. At complex64 the propagator is
        ``P - 1`` (``NLSE._steps_by_increment``) and the step adds
        IFFT((P - 1) FFT(A)) to A: given P there, it returns about 2A. Nothing
        checks it, as telling the two apart would read the device in the step.

        Args:
            A (cla.Array): Complex field array (modified in-place).
            propagator (StepPropagator or cla.Array): ``P - 1`` at
                complex64 and P at complex128 (pre-divided by N_fft when
                unnorm_ifft is True).
            V_scaled (cla.Array or None): Pre-scaled potential (V * k/2), or None.
            dz (float): Nonlinear step size (whole for Lie, half for Strang).
            alpha (float): Half-loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity (converted units).
            splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
            plan (_VkFFTPlan): Pre-built FFT plan.
            unnorm_ifft (bool): If True, use unnormalized IFFT.
            factors (callable or None):
                Accepted for signature compatibility and never called: two
                vectors were measured not to gain here (docs/optimization-log.md).

        Returns:
            cla.Array: The propagated field A.
        """
        propagator = multiplier_of(propagator)
        # Strang: NL half-step before the linear step
        if splitting is Splitting.STRANG:
            self._nonlinear_step(A, V_scaled, dz, alpha, g, Isat)

        # complex64: propagator is P - 1, and the nonlinear step adds its increment.
        if A.dtype == INCREMENT_DTYPE:
            with LAUNCH_LOCK:
                stepped = self._increment_of(A, propagator, plan, unnorm_ifft)
                self.increment_nl_prop(A, stepped, V_scaled, dz, alpha, g, Isat)
            return A

        # Linear step: FFT → propagator multiply → IFFT
        self.linear_step(A, propagator, plan, unnorm_ifft)

        # Nonlinear step
        self._nonlinear_step(A, V_scaled, dz, alpha, g, Isat)
        return A

    def _nonlinear_step(
        self,
        A: cla.Array,
        V_scaled: cla.Array | None,
        dz: float,
        alpha: float,
        g: float,
        Isat: float,
    ) -> None:
        """Take split_step_fused's nonlinear step on A in place.

        Through the single-kernel methods, so that the batch handling lives in
        one place; each is still a direct launch, nothing back to the solver.

        Args:
            A (cla.Array): Complex field array (modified in-place).
            V_scaled (cla.Array or None): Pre-scaled potential (V * k/2), or None.
            dz (float): Nonlinear step size.
            alpha (float): Half-loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity (converted units).
        """
        if V_scaled is not None:
            self.square_mod_nl_prop_v(A, V_scaled, dz, alpha, g, Isat)
        else:
            self.square_mod_nl_prop(A, dz, alpha, g, Isat)

    def _linear_into(self, A_in, k, propagator, plan, unnorm_ifft):
        """Transform A_in into k, propagate it there, and come back.

        The out-of-place transform is what moves the field into the stage
        buffer, so no copy precedes it.

        Args:
            A_in (cla.Array): Field to transform (not modified).
            k (cla.Array): Buffer the linear part is left in (modified in-place).
            propagator (cla.Array):
                Pre-computed propagator (pre-divided by N_fft when unnorm_ifft).
            plan (_VkFFTPlan): Pre-built FFT plan (must support fft_oop).
            unnorm_ifft (bool): If True, use the unnormalized inverse transform.

        Returns:
            cla.Array: The modified buffer k.
        """
        plan.fft_oop(A_in, k)
        self.apply_propagator(k, propagator)
        if unnorm_ifft:
            plan.ifft_unnorm(k, k)
        else:
            plan.ifft(k, k)
        return k

    def rk4_stage_fused(
        self,
        A_in: cla.Array,
        k: cla.Array,
        V_scaled: cla.Array | None,
        propagator: cla.Array,
        plan,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        alpha: float,
        g: float,
        Isat: float,
        w: float,
        c: float,
        mode: templating.Rk4StageMode,
        unnorm_ifft: bool = False,
    ) -> cla.Array:
        """Run a whole RK4 stage: linear part, slope and stage update.

        The slope is finished in registers and spent on ``acc`` and ``out``
        without reaching memory. A batch takes one launch per member where its
        parameters or V vary over it (``_member_launches``).

        Args:
            A_in (cla.Array): Field this stage evaluates the slope at (not modified).
            k (cla.Array): Scratch buffer the transform writes into (modified in-place).
            V_scaled (cla.Array or None): Pre-scaled potential (V * k/2), or None.
            propagator (cla.Array):
                Pre-computed propagator (pre-divided by N_fft when unnorm_ifft).
            plan (_VkFFTPlan): Pre-built FFT plan (must support fft_oop).
            acc (cla.Array): Slope accumulator (modified in-place unless mode is SPEND).
            out (cla.Array): Where the stage's result goes.
            A (cla.Array): The field the step started from.
            alpha (float): Half-loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity (converted units).
            w (float): Weight this stage's slope carries into the accumulator.
            c (float): Coefficient of the slope in the stage's output.
            mode (Rk4StageMode): Whether to set the accumulator, add to it or spend it.
            unnorm_ifft (bool): If True, the propagator carries the 1/N.

        Returns:
            cla.Array: ``out``, the array this stage wrote.
        """
        return self._rk4_stage(
            "square_mod_rk4_stage",
            (alpha, g, Isat),
            (),
            A_in,
            k,
            V_scaled,
            propagator,
            plan,
            acc,
            out,
            A,
            w,
            c,
            mode,
            unnorm_ifft,
        )

    def grid_rk4_stage_fused(
        self,
        A_in: cla.Array,
        k: cla.Array,
        V_scaled: cla.Array | None,
        propagator: cla.Array,
        plan,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        alpha: cla.Array,
        g: cla.Array,
        Isat: cla.Array,
        w: float,
        c: float,
        mode: templating.Rk4StageMode,
        unnorm_ifft: bool = False,
    ) -> cla.Array:
        """``rk4_stage_fused`` with alpha, g and Isat grids, shared by a batch or not."""
        return self._rk4_stage(
            templating.GRID_PREFIX + "square_mod_rk4_stage",
            (),
            (alpha, g, Isat),
            A_in,
            k,
            V_scaled,
            propagator,
            plan,
            acc,
            out,
            A,
            w,
            c,
            mode,
            unnorm_ifft,
        )

    def _rk4_stage(
        self,
        name: str,
        params: tuple,
        medium: tuple,
        A_in: cla.Array,
        k: cla.Array,
        V_scaled: cla.Array | None,
        propagator: cla.Array,
        plan,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        w: float,
        c: float,
        mode: templating.Rk4StageMode,
        unnorm_ifft: bool,
    ) -> cla.Array:
        """Run one fused RK4 stage: the transform once, then the update's launches.

        ``params`` are the plain twin's numbers, ``medium`` the grid twin's
        terms, read as V is (``_v_args``); the other is empty.
        """
        self._linear_into(A_in, k, propagator, plan, unnorm_ifft)
        kernel = self._v_kernel(self._get_kernels(A.dtype), name, V_scaled)
        grids = medium if V_scaled is None else (V_scaled, *medium)
        n_v = len(grids) - len(medium)  # V's block, if any, comes first
        for offset, gs, ls, values in self._member_launches(A.shape, params, grids):
            numbers, blocks = values[: len(params)], values[len(params) :]
            v_args = [arg for block in blocks[:n_v] for arg in _v_args(block)]
            map_args = [arg for block in blocks[n_v:] for arg in _v_args(block)]
            kernel(
                self.queue,
                gs,
                ls,
                k.data,
                A_in.data,
                *v_args,
                acc.data,
                out.data,
                A.data,
                *self._cast_params(A.dtype, *numbers),
                *map_args,
                *self._cast_params(A.dtype, w, c),
                np.int32(mode),
                global_offset=self._offset(offset, gs),
            )
        return out

    # ── Fused interleaved coupled methods ────────────────────────────────────

    def split_step_coupled_fused(
        self,
        A: cla.Array,
        propagator: cla.Array,
        V1_scaled: cla.Array | None,
        V2_scaled: cla.Array | None,
        dz: float,
        alpha1: float,
        alpha2: float,
        g11: float,
        g12: float,
        g21: float,
        g22: float,
        Isat1: float,
        Isat2: float,
        splitting: Splitting,
        plan,
        omega: float | None = None,
        unnorm_ifft: bool = False,
    ) -> cla.Array:
        """Fused coupled split step on interleaved (2, N_sq) array.

        At complex64 the propagator is ``P - 1``, as for ``split_step_fused``:
        given P there, the step returns about 2A, unchecked.

        Args:
            A (cla.Array): Interleaved field (2, ...) modified in-place.
            propagator (cla.Array): Pre-computed propagator for both components,
                ``P - 1`` at complex64 and P at complex128 (pre-divided by N_fft
                when unnorm_ifft is True).
            V1_scaled (cla.Array or None): Pre-scaled potential for component 1.
            V2_scaled (cla.Array or None): Pre-scaled potential for component 2.
            dz (float): Nonlinear step size (whole for Lie, half for Strang).
            alpha1 (float): Half-loss coefficient, component 1.
            alpha2 (float): Half-loss coefficient, component 2.
            g11 (float): Intra-component 1 interaction.
            g12 (float): Cross-component interaction in component 1's equation.
            g21 (float): Cross-component interaction in component 2's equation.
            g22 (float): Intra-component 2 interaction.
            Isat1 (float): Saturation intensity, component 1.
            Isat2 (float): Saturation intensity, component 2.
            splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
            plan (VkFFT plan): Pre-built FFT plan.
            omega (float or None):
                Rabi coupling (half). None to skip. Rotates over ``dz`` after
                the nonlinear step, and for Strang before the first one too, so
                the step is ``R N L N R``.
            unnorm_ifft (bool): Use unnormalized IFFT.

        Returns:
            cla.Array: The propagated field A.
        """
        physics = (alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2, omega)
        opening = RabiPlacement.NONE if omega is None else RabiPlacement.BEFORE
        closing = RabiPlacement.NONE if omega is None else RabiPlacement.AFTER

        # Strang: Rabi and NL half-steps before the linear step
        if splitting is Splitting.STRANG:
            self.coupled_nonlinear_step(
                A, V1_scaled, V2_scaled, dz, physics, opening, plan.grid_rank
            )

        # complex64: propagator is P - 1, and the nonlinear step adds its increment.
        if A.dtype == INCREMENT_DTYPE:
            with LAUNCH_LOCK:
                stepped = self._increment_of(A, propagator, plan, unnorm_ifft)
                self._launch_coupled_nonlinear(
                    A,
                    V1_scaled,
                    V2_scaled,
                    dz,
                    physics,
                    closing,
                    plan.grid_rank,
                    stepped,
                )
            return A

        # Linear step: FFT → propagator multiply → IFFT (on full 2*N_sq)
        self.linear_step(A, propagator, plan, unnorm_ifft)

        self.coupled_nonlinear_step(
            A, V1_scaled, V2_scaled, dz, physics, closing, plan.grid_rank
        )
        return A

    def coupled_nonlinear_step(self, A, V1, V2, dz, physics, placement, grid_rank):
        """Launch the coupled nonlinear step and its Rabi rotation over every member.

        Args:
            A (cla.Array): Interleaved field, modified in place.
            V1 (cla.Array or None): Pre-scaled potential, component 1.
            V2 (cla.Array or None): Pre-scaled potential, component 2.
            dz (float): Nonlinear step size.
            physics (tuple): alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 and
                the half Rabi coupling (None for none), each a scalar or per member.
            placement (RabiPlacement): Where the rotation goes in the pass.
            grid_rank (int): The number of grid axes, the last of A's.
        """
        self._launch_coupled_nonlinear(
            A, V1, V2, dz, physics, placement, grid_rank, None
        )

    def _launch_coupled_nonlinear(
        self, A, V1, V2, dz, physics, placement, grid_rank, increment
    ):
        """Launch the coupled nonlinear step and its Rabi rotation over every member.

        Args:
            A (cla.Array): Interleaved field, modified in place.
            V1 (cla.Array or None): Pre-scaled potential, component 1.
            V2 (cla.Array or None): Pre-scaled potential, component 2.
            dz (float): Nonlinear step size.
            physics (tuple): alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 and
                the half Rabi coupling (None for none), each a scalar or per member.
            placement (RabiPlacement): Where the rotation goes in the pass.
            grid_rank (int): The number of grid axes, the last of A's.
            increment (cla.Array or None): Added to A first, in the same pass
                (coupled_nl_prop_c's increment twin); None for the step of A alone.
        """
        kerns = self._get_kernels(A.dtype)
        if increment is None:
            base, buffers = "coupled_nl_prop_c", (A.data,)
        else:
            base = INCREMENT_PREFIX + "coupled_nl_prop_c"
            buffers = (A.data, increment.data)
        for offset, gs, ls, values, V1_m, V2_m in self._coupled_launches(
            A, physics, V1, V2, grid_rank
        ):
            *scalars, omega = values
            angle = (NO_RABI_COUPLING if omega is None else omega) * dz
            self._launch_coupled(
                kerns,
                base,
                V1_m,
                V2_m,
                gs,
                ls,
                buffers,
                np.int32(gs[0]),
                (
                    *self._cast_params(
                        A.dtype, dz, *scalars, *templating.rabi_rotation_terms(angle)
                    ),
                    np.int32(placement),
                ),
                offset,
            )

    def rk4_stage_coupled_fused(
        self,
        A_in: cla.Array,
        k: cla.Array,
        V1_scaled: cla.Array | None,
        V2_scaled: cla.Array | None,
        propagator: cla.Array,
        plan,
        acc: cla.Array,
        out: cla.Array,
        A: cla.Array,
        alpha1: float,
        alpha2: float,
        g11: float,
        g12: float,
        g21: float,
        g22: float,
        Isat1: float,
        Isat2: float,
        w: float,
        c: float,
        mode: templating.Rk4StageMode,
        omega: float | None = None,
        unnorm_ifft: bool = False,
    ) -> cla.Array:
        """Run a whole coupled RK4 stage on an interleaved (2, N_sq) field.

        Args:
            A_in (cla.Array): Field this stage evaluates the slope at (not modified).
            k (cla.Array): Scratch buffer the transform writes into (modified in-place).
            V1_scaled (cla.Array or None): Pre-scaled potentials, both or neither.
            V2_scaled (cla.Array or None): Pre-scaled potentials, both or neither.
            propagator (cla.Array): Pre-computed propagator.
            plan (_VkFFTPlan): Pre-built FFT plan (must support fft_oop).
            acc (cla.Array): Slope accumulator (modified in-place unless mode is SPEND).
            out (cla.Array): Where the stage's result goes.
            A (cla.Array): The field the step started from.
            alpha1 (float): Half-loss of each component.
            alpha2 (float): Half-loss of each component.
            g11 (float): Interactions; g12 and g21 are the cross terms.
            g12 (float): Interactions; g12 and g21 are the cross terms.
            g21 (float): Interactions; g12 and g21 are the cross terms.
            g22 (float): Interactions; g12 and g21 are the cross terms.
            Isat1 (float): Saturation of each component.
            Isat2 (float): Saturation of each component.
            w (float): Weight this stage's slope carries into the accumulator.
            c (float): Coefficient of the slope in the stage's output.
            mode (Rk4StageMode): Whether to set the accumulator, add to it or spend it.
            omega (float or None): Half the Rabi coupling, or None to skip it.
            unnorm_ifft (bool): If True, the propagator carries the 1/N.

        Returns:
            cla.Array: ``out``, the array this stage wrote.
        """
        self._linear_into(A_in, k, propagator, plan, unnorm_ifft)
        kerns = self._get_kernels(A.dtype)
        half_omega = NO_RABI_COUPLING if omega is None else omega
        physics = (alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2, half_omega)
        for offset, gs, ls, values, V1_m, V2_m in self._coupled_launches(
            A, physics, V1_scaled, V2_scaled, plan.grid_rank
        ):
            self._launch_coupled(
                kerns,
                "coupled_rk4_stage_c",
                V1_m,
                V2_m,
                gs,
                ls,
                (k.data, A_in.data, acc.data, out.data, A.data),
                np.int32(gs[0]),
                (*self._cast_params(A.dtype, *values, w, c), np.int32(mode)),
                offset,
            )
        return out
