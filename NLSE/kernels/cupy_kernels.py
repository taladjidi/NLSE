"""CUDA C kernels for CuPy backend.

Pre-compiled CUDA C kernels with fused operations for maximum performance.
Follows the same pattern as cl.py: load template, substitute precision
placeholders, compile once via cp.RawModule, cache, and invoke directly.

Supports both single (float32/complex64) and double (float64/complex128) precision.
"""

import threading
from pathlib import Path

import cupy as cp
import numpy as np

from ..backends.backend import INCREMENT_WEIGHT, Splitting, multiplier_of
from . import moments, pair_peak, templating
from .batching import (
    RESERVOIR_FIELDS,
    RESERVOIR_PARAMS,
    batch_depth,
    check_device_map,
    check_reservoir_operands,
    coupled_members,
    noise_pairs,
    per_member,
    scalar_value,
    uploaded_scales,
    wraps,
)
from .chi import check_chi_arguments, check_noise_arguments, chi_potential
from .templating import NO_RABI_COUPLING, RabiPlacement

# How CUDA C opens a kernel. The extern "C" that precedes it is not part of the
# match: it keeps the names unmangled so get_function can find them.
KERNEL_DECL = "__global__ void"

# Module-level cache: complex dtype name -> compiled cp.RawModule
_COMPILED_MODULES = {}

BLOCK_SIZE = 256

# The noise kernel, compiled apart with --fmad=false so that it rounds as
# native/cpu/noise.cpp does (cuda_source/noise.cu).
NOISE_SOURCE = Path(__file__).parent / "cuda_source" / "noise.cu"
NOISE_OPTIONS = ("--fmad=false",)

# Module-level cache: complex dtype name -> the add_noise kernel
_NOISE_KERNELS = {}

# Module-level cache: (device id, complex dtype name, kernel name) -> a
# shared_source kernel and its group size (intensity_moments, pair_peak,
# chi_medium): a
# RawModule loads on the device current when it compiles, and the size is that
# device's.
_SHARED_KERNELS = {}


_KERNEL_NAMES: list = []


def callback_steps(A, V_scaled, constants):
    """Whether cuFFT's store callback can take a field's nonlinear step.

    It reads the field and the potential by one flat offset, the potential at the
    field's width, and constants that are numbers.

    Args:
        A (cp.ndarray): Field.
        V_scaled (cp.ndarray or None): Pre-scaled potential, or None.
        constants (tuple): ``(alpha, g, Isat)``.

    Returns:
        bool: False where the step stays a kernel's.
    """
    if batch_depth(constants, A.shape) or not A.flags.c_contiguous:
        return False
    return V_scaled is None or (
        V_scaled.shape == A.shape
        and V_scaled.flags.c_contiguous
        and V_scaled.dtype in (A.dtype, np.finfo(A.dtype).dtype)
    )


def _kernel_names():
    """Return every kernel name the expanded template declares."""
    if not _KERNEL_NAMES:
        _KERNEL_NAMES.extend(templating.kernel_names(_expanded_template(), KERNEL_DECL))
    return _KERNEL_NAMES


def _expanded_template():
    """Return kernels.cu with its grid twins, then its potential twins, unfilled."""
    grids = templating.expand_grid_blocks(
        templating.cuda_kernel_template(), KERNEL_DECL, "CUDA"
    )
    return templating.expand_v_blocks(grids, KERNEL_DECL)


def _get_kernel_source(dtype):
    """Generate CUDA C kernel source for a field's width.

    Args:
        dtype (str): Complex dtype name of the field: 'complex64' or 'complex128'.

    Returns:
        str: String containing all kernel source code
    """
    return templating.fill_types(_expanded_template(), dtype, "CUDA")


def _compile_kernels(dtype):
    """Compile CUDA kernels for a field's width.

    Uses module-level cache to compile only once per width.

    Args:
        dtype (str): Complex dtype name of the field: 'complex64' or 'complex128'.

    Returns:
        cp.RawModule: Compiled CUDA module
    """
    if dtype in _COMPILED_MODULES:
        return _COMPILED_MODULES[dtype]

    source = _get_kernel_source(dtype)
    # No --use_fast_math: it turns sincosf into __sincosf, whose error grows with
    # the phase (1.4e-4 at 1e3 rad, 9e-8 without the flag). Step time within
    # 0.5%: docs/optimization-log.md.
    module = cp.RawModule(code=source)

    _COMPILED_MODULES[dtype] = module
    return module


def _compile_noise(dtype):
    """Compile cuda_source/noise.cu for a field's width, once per width.

    Args:
        dtype (str): Complex dtype name of the field: 'complex64' or 'complex128'.

    Returns:
        cp.RawKernel: The add_noise kernel.
    """
    if dtype not in _NOISE_KERNELS:
        source = templating.fill_types(NOISE_SOURCE.read_text(), dtype, "CUDA")
        module = cp.RawModule(code=source, options=NOISE_OPTIONS)
        _NOISE_KERNELS[dtype] = module.get_function("add_noise")
    return _NOISE_KERNELS[dtype]


def _compile_shared(dtype, render, name):
    """Compile a shared_source kernel for a field's width, once per width and device.

    The group is ``moments.GROUP`` threads, or the largest power of two the
    kernel may run on the current device.

    Args:
        dtype (str): Complex dtype name of the field: 'complex64' or 'complex128'.
        render (Callable): The templating function that writes its source at a
            width and dialect: ``templating.moments_source``, say.
        name (str): The kernel: ``"intensity_moments"``, ``"pair_peak"``,
            ``"chi_medium"`` or ``"chi_noise_scales"``.

    Returns:
        tuple: The ``cp.RawKernel``, and the threads of a group.
    """
    key = (cp.cuda.Device().id, dtype, name)
    if key not in _SHARED_KERNELS:
        kernel = cp.RawModule(code=render(dtype, "CUDA")).get_function(name)
        group = moments.group_size(kernel.max_threads_per_block)
        _SHARED_KERNELS[key] = (kernel, group)
    return _SHARED_KERNELS[key]


def _upload_scales(values, device):
    """Put the noise's scales on the device, into ``device`` when there is one.

    Args:
        values (np.ndarray): The scales.
        device (cp.ndarray | None): The buffer to refill, or None for a new one.

    Returns:
        cp.ndarray: The device copy.
    """
    if device is None:
        return cp.asarray(values)
    else:
        device.set(values)
        return device


class CUDAKernels:
    """CUDA C kernels for NLSE operations via CuPy RawModule.

    Supports both single and double precision.
    Kernels are compiled once and cached for reuse.

    The kernels take scalar parameters and index every array with one flat
    id. A batch whose parameters differ between members, or whose potential
    or propagator is shared by them, is launched once per member
    (``batching.per_member``), with that member's values.
    """

    def __init__(self):
        self._kernels = {}
        # The noise's scales last uploaded, by shape and dtype (held_scales)
        self._noise_scales = {}
        # intensity_moments' saturations and partials, by members and dtype,
        # and the lock that keeps one call's launch and read together: solvers
        # share a backend, and so its kernels and this scratch, across threads.
        self._moment_buffers = {}
        self._moment_lock = threading.Lock()

    @staticmethod
    def _v_kernel(kernels, base, V):
        """Return the twin of this kernel that matches the potential.

        A complex V is an absorbing potential: its imaginary part is gain or
        loss rather than phase. None, real and complex each get their own
        compiled kernel, so a run pays for exactly the case it is in.

        Args:
            kernels (dict): Compiled kernels for this precision.
            base (str): Name of the kernel, without a potential suffix.
            V (cp.ndarray or None): The potential.

        Returns:
            cp.RawKernel: The no-V, real-V or complex-V twin.
        """
        return kernels[base + templating.v_suffix(V)]

    def _get_kernels(self, dtype):
        """Get compiled kernel functions for given dtype, compiling if needed.

        Args:
            dtype (numpy.dtype): numpy dtype (complex64 or complex128)

        Returns:
            dict: Dictionary of compiled kernel functions
        """
        name = np.dtype(dtype).name
        if name not in self._kernels:
            module = _compile_kernels(name)
            # Keyed by the kernel's own name, so a V-reading kernel is reached
            # as <name> with no potential, <name>_v with a real one and
            # <name>_cv with a complex one -- see _v_kernel.
            self._kernels[name] = {
                kernel: module.get_function(kernel) for kernel in _kernel_names()
            }

        return self._kernels[name]

    @staticmethod
    def _cast(dtype, *values):
        """Cast scalar parameters to appropriate precision.

        Args:
            dtype (numpy.dtype): Target dtype (complex64 or complex128)
            values (float or numpy.ndarray):
                Scalar values to cast, or arrays of one value

        Returns:
            tuple: Cast values as numpy scalars
        """
        fp = np.float32 if dtype == np.complex64 else np.float64
        return tuple(fp(scalar_value(v)) for v in values)

    @staticmethod
    def _launch(kernel, size, *args):
        """Launch a CUDA kernel with appropriate grid/block config.

        Args:
            kernel (cp.RawKernel): Compiled kernel function
            size (int): Total number of elements
            args (tuple): Kernel arguments
        """
        grid = ((size + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        block = (BLOCK_SIZE,)
        kernel(grid, block, args)

    def add_noise(self, A, grid_rank, scales, seed, draw):
        """Add complex Gaussian noise to A, in place: Philox4x32-10 and Box-Muller.

        The bits of kernels.cpu.add_noise for the same seed and draw, drawn on
        the device.

        Args:
            A (cp.ndarray): The field, complex64 or complex128, contiguous.
            grid_rank (int): Number of grid axes, the last ones of A.
            scales (np.ndarray or cp.ndarray): Each quadrature's standard
                deviation: one per grid, of shape ``A.shape[:-grid_rank]``, or
                one per element, of A's shape. A map already on the device,
                at A's width, is read in place; a host map is uploaded each call.
            seed (int): The generator's key, in [0, 2**64).
            draw (int): The draw's index, in [0, 2**64): a new one per call.

        Raises:
            ValueError: If A is not contiguous or scales is neither one value per
                grid nor one per element.
            TypeError: If a device map is not at A's width.
        """
        if not A.flags.c_contiguous:
            raise ValueError("add_noise takes a contiguous field")
        else:
            width = A.real.dtype
            if isinstance(scales, cp.ndarray):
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
                    _upload_scales,
                )
            self._launch(
                _compile_noise(np.dtype(A.dtype).name),
                noise_pairs(A.size),
                A,
                device,
                np.uint64(A.size),
                np.uint64(size),
                np.uint64(seed),
                np.uint64(draw),
            )

    @per_member(fields=(0, 1), grids=(4,), params=(3, 5, 6))
    def nl_prop(self, A, A_sq, dz, alpha, V, g, Isat):
        """Nonlinear propagation with potential.

        Args:
            A (cp.ndarray): Complex field array
            A_sq (cp.ndarray): Intensity array (|A|^2)
            dz (float): Propagation step
            alpha (float): Loss coefficient
            V (cp.ndarray): Potential array
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cp.ndarray: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        dz_c, alpha_c, g_c, Isat_c = self._cast(A.dtype, dz, alpha, g, Isat)
        self._launch(
            self._v_kernel(kernels, "nl_prop", V),
            N,
            A,
            A_sq,
            V,
            dz_c,
            alpha_c,
            g_c,
            Isat_c,
            np.int32(N),
        )
        return A

    @per_member(fields=(0, 1), params=(3, 4, 5))
    def nl_prop_without_V(self, A, A_sq, dz, alpha, g, Isat):
        """Nonlinear propagation without potential.

        Args:
            A (cp.ndarray): Complex field array
            A_sq (cp.ndarray): Intensity array (|A|^2)
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cp.ndarray: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        dz_c, alpha_c, g_c, Isat_c = self._cast(A.dtype, dz, alpha, g, Isat)
        self._launch(
            kernels["nl_prop"],
            N,
            A,
            A_sq,
            dz_c,
            alpha_c,
            g_c,
            Isat_c,
            np.int32(N),
        )
        return A

    @per_member(fields=(0, 1, 2), grids=(5,), params=(4, 6, 7, 8, 9, 10))
    def nl_prop_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, V, g11, g12, Isat1, Isat2, alpha2
    ):
        """Coupled nonlinear propagation with potential.

        Args:
            A1 (cp.ndarray): Complex field (component 1)
            A_sq_1 (cp.ndarray): Intensity of component 1
            A_sq_2 (cp.ndarray): Intensity of component 2
            dz (float): Propagation step
            alpha (float): Loss coefficient (component 1)
            V (cp.ndarray): Potential array
            g11 (float): Self-interaction strength
            g12 (float): Cross-interaction strength
            Isat1 (float): Saturation intensity (component 1)
            Isat2 (float): Saturation intensity (component 2)
            alpha2 (float): Loss coefficient (component 2)

        Returns:
            cp.ndarray: The modified field array A1.
        """
        kernels = self._get_kernels(A1.dtype)
        N = int(A1.size)
        params = self._cast(A1.dtype, dz, alpha, g11, g12, Isat1, Isat2, alpha2)
        self._launch(
            self._v_kernel(kernels, "nl_prop_c", V),
            N,
            A1,
            A_sq_1,
            A_sq_2,
            V,
            *params,
            np.int32(N),
        )
        return A1

    @per_member(fields=(0, 1, 2), params=(4, 5, 6, 7, 8, 9))
    def nl_prop_without_V_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, g11, g12, Isat1, Isat2, alpha2
    ):
        """Coupled nonlinear propagation without potential.

        Args:
            A1 (cp.ndarray): Complex field (component 1)
            A_sq_1 (cp.ndarray): Intensity of component 1
            A_sq_2 (cp.ndarray): Intensity of component 2
            dz (float): Propagation step
            alpha (float): Loss coefficient (component 1)
            g11 (float): Self-interaction strength
            g12 (float): Cross-interaction strength
            Isat1 (float): Saturation intensity (component 1)
            Isat2 (float): Saturation intensity (component 2)
            alpha2 (float): Loss coefficient (component 2)

        Returns:
            cp.ndarray: The modified field array A1.
        """
        kernels = self._get_kernels(A1.dtype)
        N = int(A1.size)
        params = self._cast(A1.dtype, dz, alpha, g11, g12, Isat1, Isat2, alpha2)
        self._launch(
            kernels["nl_prop_c"],
            N,
            A1,
            A_sq_1,
            A_sq_2,
            *params,
            np.int32(N),
        )
        return A1

    def _grid_launch(self, name, buffers, numbers, medium, V):
        """Launch the grid twin of ``name`` matching V, over the first buffer.

        The twin takes ``buffers``, V, the ``numbers`` and the ``medium``
        terms, each a grid at the field's extent read at the thread, in that
        order: its plain twin's, a pointer in place of each term.

        Args:
            name (str): The plain kernel's name, without a potential suffix.
            buffers (tuple of cp.ndarray): The kernel's leading arrays; the
                first is the field the launch covers.
            numbers (tuple): Numbers: dz, or nothing.
            medium (tuple of cp.ndarray): The medium terms, at the field's extent.
            V (cp.ndarray or None): The potential.
        """
        dtype = buffers[0].dtype
        kernel = self._v_kernel(
            self._get_kernels(dtype), templating.GRID_PREFIX + name, V
        )
        N = int(buffers[0].size)
        self._launch(
            kernel,
            N,
            *buffers,
            *(() if V is None else (V,)),
            *self._cast(dtype, *numbers),
            *medium,
            np.int32(N),
        )

    @per_member(fields=(0, 1), grids=(3, 4, 5, 6))
    def grid_nl_prop(self, A, A_sq, dz, alpha, V, g, Isat):
        """``nl_prop`` with alpha, g and Isat grids."""
        self._grid_launch("nl_prop", (A, A_sq), (dz,), (alpha, g, Isat), V)
        return A

    @per_member(fields=(0, 1), grids=(3, 4, 5))
    def grid_nl_prop_without_V(self, A, A_sq, dz, alpha, g, Isat):
        """``nl_prop_without_V`` with alpha, g and Isat grids."""
        self._grid_launch("nl_prop", (A, A_sq), (dz,), (alpha, g, Isat), None)
        return A

    @per_member(fields=(0, 1, 2), grids=(4, 5, 6, 7, 8, 9, 10))
    def grid_nl_prop_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, V, g11, g12, Isat1, Isat2, alpha2
    ):
        """``nl_prop_c`` with every medium term a grid."""
        medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
        self._grid_launch("nl_prop_c", (A1, A_sq_1, A_sq_2), (dz,), medium, V)
        return A1

    @per_member(fields=(0, 1, 2), grids=(4, 5, 6, 7, 8, 9))
    def grid_nl_prop_without_V_c(
        self, A1, A_sq_1, A_sq_2, dz, alpha, g11, g12, Isat1, Isat2, alpha2
    ):
        """``nl_prop_without_V_c`` with every medium term a grid."""
        medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
        self._grid_launch("nl_prop_c", (A1, A_sq_1, A_sq_2), (dz,), medium, None)
        return A1

    @per_member(fields=(0, 1, 2), grids=(3, 4, 5))
    def grid_rk4_nl_rhs(self, A_prop, A, A_sq, alpha, g, Isat):
        """``rk4_nl_rhs`` with alpha, g and Isat grids."""
        self._grid_launch("rk4_nl_rhs", (A_prop, A, A_sq), (), (alpha, g, Isat), None)
        return A_prop

    @per_member(fields=(0, 1, 2), grids=(3, 4, 5, 6))
    def grid_rk4_nl_rhs_v(self, A_prop, A, A_sq, V, alpha, g, Isat):
        """``rk4_nl_rhs_v`` with alpha, g and Isat grids."""
        self._grid_launch("rk4_nl_rhs", (A_prop, A, A_sq), (), (alpha, g, Isat), V)
        return A_prop

    @per_member(fields=(0, 1, 2, 3), grids=(4, 5, 6, 7, 8))
    def grid_rk4_nl_rhs_c(
        self, A_prop, A_orig, A_sq_1, A_sq_2, alpha, g11, g12, Isat1, Isat2
    ):
        """``rk4_nl_rhs_c`` with every medium term a grid."""
        buffers = (A_prop, A_orig, A_sq_1, A_sq_2)
        medium = (alpha, g11, g12, Isat1, Isat2)
        self._grid_launch("rk4_nl_rhs_c", buffers, (), medium, None)
        return A_prop

    @per_member(fields=(0, 1, 2, 3), grids=(4, 5, 6, 7, 8, 9))
    def grid_rk4_nl_rhs_c_v(
        self, A_prop, A_orig, A_sq_1, A_sq_2, V, alpha, g11, g12, Isat1, Isat2
    ):
        """``rk4_nl_rhs_c_v`` with every medium term a grid."""
        buffers = (A_prop, A_orig, A_sq_1, A_sq_2)
        medium = (alpha, g11, g12, Isat1, Isat2)
        self._grid_launch("rk4_nl_rhs_c", buffers, (), medium, V)
        return A_prop

    def chi_medium(self, A, V, dz, table, below, offset, step, peak):
        """Step A through a chi(I) medium over dz, in place (shared_source/chi_medium.h).

        One launch over every member, each reading its own table when the
        table is batched.

        Args:
            A (cp.ndarray): Field, ``(*batch, *grid)``, contiguous, written in place.
            V (cp.ndarray or None): Scaled potential, real or complex, of A's
                shape or a trailing part of it.
            dz (float): Step in m, negative to step back.
            table (cp.ndarray): k/2 chi at the nodes at A's width, ``(*batch,
                points)`` or ``(points,)`` (kernels/chi.py).
            below (cp.ndarray): ``k/2 (chi(0) - chi[0])``, one per table, flat.
            offset (float): Node coordinate of ``|A|^2 = 1``.
            step (float): ln I between nodes.
            peak (cp.ndarray): One float32, raised to the largest ``|A|^2`` read.

        Returns:
            cp.ndarray: A, stepped.
        """
        name = "chi_medium"
        check_chi_arguments(A, table, below, peak, name)
        kind, size = chi_potential(A, V, name)
        kernel, group = _compile_shared(
            np.dtype(A.dtype).name, templating.chi_source, name
        )
        real = np.dtype(A.dtype).type(0).real.dtype.type
        count = A.size
        if count == 0:
            return A
        else:
            kernel(
                (-(-count // group),),
                (group,),
                (
                    A,
                    table if V is None else V,
                    table,
                    below,
                    peak,
                    real(dz),
                    real(offset),
                    real(step),
                    np.int32(kind),
                    np.int64(size),
                    np.int64(count // below.size),
                    np.int32(table.shape[-1]),
                    np.int32(table.ndim > 1),
                    np.int64(count),
                ),
            )
            return A

    def chi_noise_scales(self, A, table, below, offset, step, scales):
        """Write LossNoise's deviation at each element's ``|A|^2`` into scales.

        The root of ``table`` read by chi_medium's rules, one launch over every
        member (shared_source/chi_medium.h chi_noise_scales).

        Args:
            A (cp.ndarray): Field, ``(*batch, *grid)``, contiguous, read.
            table (cp.ndarray): sigma^2 times the variance per quadrature at the
                nodes, real at A's width, ``(*batch, points)`` or ``(points,)``.
            below (cp.ndarray): The zero-intensity value less ``table[..., 0]``,
                one per table, flat.
            offset (float): Node coordinate of ``|A|^2 = 1``.
            step (float): ln I between nodes.
            scales (cp.ndarray): Map of A's shape at its real width, contiguous,
                written.

        Returns:
            cp.ndarray: scales, written.
        """
        name = "chi_noise_scales"
        check_noise_arguments(A, table, below, scales)
        kernel, group = _compile_shared(
            np.dtype(A.dtype).name, templating.chi_source, name
        )
        real = np.dtype(A.dtype).type(0).real.dtype.type
        count = A.size
        if count == 0:
            return scales
        else:
            kernel(
                (-(-count // group),),
                (group,),
                (
                    A,
                    scales,
                    table,
                    below,
                    real(offset),
                    real(step),
                    np.int64(count // below.size),
                    np.int32(table.shape[-1]),
                    np.int32(table.ndim > 1),
                    np.int64(count),
                ),
            )
            return scales

    def radial_multiply(self, A, multiplier, matrix, scale, increment):
        """Apply NLSE_radial's spectral multiplier to A in place, row by row.

        A <- [A +] (T (multiplier * (T (scale * A)))) / scale over A's last
        axis, as kernels/cpu.py's: two launches of shared_source/radial_product.h.
        Not cuBLAS: faster on its own from 2 rows at N >= 2048, but CuPy refuses
        it inside the CUDA graph execute_loop captures (docs/optimization-log.md).

        Args:
            A (cp.ndarray): Field (..., nodes), modified in place.
            multiplier (cp.ndarray): (nodes,) spectral multiplier, at A's width.
            matrix (cp.ndarray): (nodes, nodes) real symmetric Hankel matrix T.
            scale (cp.ndarray): (nodes,) real scale s.
            increment (bool): Add the product to A rather than replace A.

        Returns:
            cp.ndarray: A, written.
        """
        kernel, group = _compile_shared(
            np.dtype(A.dtype).name, templating.radial_source, "radial_product"
        )
        group = min(templating.RADIAL_GROUP, group)
        nodes = A.shape[-1]
        rows = A.size // nodes
        spectrum = cp.empty_like(A)
        back = templating.RADIAL_BACK_ADD if increment else templating.RADIAL_BACK
        for out, field, stage in (
            (spectrum, A, templating.RADIAL_FORWARD),
            (A, spectrum, back),
        ):
            kernel(
                (nodes,),
                (group,),
                (
                    out,
                    field,
                    A,
                    matrix,
                    scale,
                    multiplier,
                    np.int32(rows),
                    np.int32(nodes),
                    np.int32(stage),
                ),
            )
        return A

    def intensity_moments(self, A, members, first=None, second=None, isat=None):
        """Return each member's moments of ``|A|^2`` (kernels/moments.py).

        One launch, ``moments.GROUPS`` blocks per member; each block's
        partials come back and are folded on the host in float64.

        Args:
            A (cp.ndarray): The field, contiguous.
            members (int): Equal contiguous blocks A is cut into.
            first (cp.ndarray or None): Real weights of A's size and width.
            second (cp.ndarray or None): Real weights of A's size and width.
            isat (Any): One saturation, or one per member; None for none.

        Returns:
            np.ndarray: ``(members, MOMENTS)`` float64.
        """
        kernel, group = _compile_shared(
            np.dtype(A.dtype).name, templating.moments_source, "intensity_moments"
        )
        size = moments.member_size(A, members)
        real = np.dtype(A.dtype).type(0).real.dtype
        inverse_host = (1 / moments.member_isat(isat, members)).astype(real)
        with self._moment_lock:
            inverse, partials = self._moment_scratch(members, real)
            inverse.set(inverse_host)
            kernel(
                (moments.GROUPS, members),
                (group,),
                (
                    A,
                    A if first is None else first,
                    A if second is None else second,
                    inverse,
                    partials,
                    np.int32(size),
                    np.int32(first is not None),
                    np.int32(second is not None),
                ),
            )
            host = cp.asnumpy(partials)
        return moments.fold_partials(host)

    def pair_peak(self, A, terms):
        """Return each member's fastest interaction rate (kernels/pair_peak.py).

        One launch, ``moments.GROUPS`` blocks per member; each block's peak
        comes back in an array of the call's own.

        Args:
            A (cp.ndarray): The coupled field, contiguous.
            terms (pair_peak.PairTerms): Its medium, at A's real width.

        Returns:
            np.ndarray: ``(members,)`` float64.
        """
        kernel, group = _compile_shared(
            np.dtype(A.dtype).name, templating.pair_peak_source, "pair_peak"
        )
        size, members = pair_peak.member_points(A, terms), len(terms.scale)
        partials = cp.empty((members, moments.GROUPS), terms.values.dtype)
        kernel(
            (moments.GROUPS, members),
            (group,),
            (A, terms.values, partials, *map(np.int32, (size, *terms.steps))),
        )
        return pair_peak.fold_roots(cp.asnumpy(partials), terms.scale)

    def _moment_scratch(self, members, real):
        """Return the saturation and partials buffers for this many members.

        Args:
            members (int): Members of the field.
            real (np.dtype): Real width of the field.

        Returns:
            tuple: The ``(members,)`` saturations and the
                ``(members, GROUPS, MOMENTS)`` partials, both ``cp.ndarray``.
        """
        key = (members, np.dtype(real).str)
        if key not in self._moment_buffers:
            self._moment_buffers[key] = (
                cp.empty(members, real),
                cp.empty((members, moments.GROUPS, moments.MOMENTS), real),
            )
        return self._moment_buffers[key]

    def square_mod(self, A, A_sq):
        """Compute square modulus (intensity).

        Args:
            A (cp.ndarray): Complex field array
            A_sq (cp.ndarray): Output intensity array

        Returns:
            cp.ndarray: The modified intensity array A_sq.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        self._launch(kernels["square_mod"], N, A, A_sq, np.int32(N))
        return A_sq

    @per_member(fields=(0,), params=(2, 3, 4))
    def square_mod_nl_prop(self, A, dz, alpha, g, Isat):
        """Fused square_mod + nl_prop_without_V.

        Args:
            A (cp.ndarray): Complex field array
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cp.ndarray: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        dz_c, alpha_c, g_c, Isat_c = self._cast(A.dtype, dz, alpha, g, Isat)
        self._launch(
            kernels["square_mod_nl_prop"],
            N,
            A,
            dz_c,
            alpha_c,
            g_c,
            Isat_c,
            np.int32(N),
        )
        return A

    @per_member(fields=(0,), grids=(1,), params=(3, 4, 5))
    def square_mod_nl_prop_v(self, A, V, dz, alpha, g, Isat):
        """Fused square_mod + nl_prop with potential.

        Args:
            A (cp.ndarray): Complex field array
            V (cp.ndarray): Potential array
            dz (float): Propagation step
            alpha (float): Loss coefficient
            g (float): Nonlinear interaction strength
            Isat (float): Saturation intensity

        Returns:
            cp.ndarray: The modified field array A.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        dz_c, alpha_c, g_c, Isat_c = self._cast(A.dtype, dz, alpha, g, Isat)
        self._launch(
            self._v_kernel(kernels, "square_mod_nl_prop", V),
            N,
            A,
            V,
            dz_c,
            alpha_c,
            g_c,
            Isat_c,
            np.int32(N),
        )
        return A

    def linear_step(self, A, propagator, plan, unnorm_ifft=False):
        """Fused linear propagation: FFT + propagator multiply + IFFT.

        Args:
            A (cp.ndarray): Complex field array (modified in-place)
            propagator (cp.ndarray):
                Pre-computed propagator array (pre-divided by N_fft when
                unnorm_ifft is True)
            plan (_CuFFTPlan or VkFFTApp): Pre-built FFT plan
            unnorm_ifft (bool):
                If True, use unnormalized IFFT (1/N absorbed into propagator).

        Returns:
            cp.ndarray: The propagated field A.
        """
        self.fft_propagate(plan, A, A, propagator)
        if unnorm_ifft:
            plan.ifft_unnorm(A, A)
        else:
            plan.ifft(A, A)
        return A

    def linear_increment_step(self, A, increment, plan, unnorm_ifft=False):
        """Add IFFT(increment FFT(A)) to A: complex64's linear step, P = 1 + increment.

        The ``linear_increment_step`` hook ``Backend`` documents. The forward transform
        lands in the plan's buffer (``_CuFFTPlan.increment``), the increment
        multiplied in as it is stored, and the inverse adds it to A as it is
        stored, where the plan takes the callbacks; else a pass each.

        Args:
            A (cp.ndarray): complex64 field, of the plan's shape, modified in place.
            increment (cp.ndarray): ``P - 1``, of A's trailing shape, complex64.
            plan (_CuFFTPlan): The plan built for A.
            unnorm_ifft (bool): Whether increment carries the inverse transform's 1/N.

        Returns:
            cp.ndarray: A.

        Raises:
            ValueError: If A is not complex64, or not of the plan's shape.
        """
        if A.dtype != np.complex64:
            raise ValueError(f"linear_increment_step takes complex64 A, not {A.dtype}")
        B = plan.increment
        if B.shape != A.shape:
            raise ValueError(f"a {A.shape} field on a {B.shape} plan")
        self.fft_propagate(plan, A, B, increment)
        if not unnorm_ifft:
            plan.ifft(B, B)
        elif plan.ifft_add(B, A):
            return A
        else:
            plan.ifft_unnorm(B, B)
        return self.rk4_accumulate(A, INCREMENT_WEIGHT, B)

    def linear_nonlinear_step(
        self, A, propagator, plan, V_scaled, dz, alpha, g, Isat, factors=None
    ):
        """Linear step, then the nonlinear step from the inverse transform's store.

        The pass ``square_mod_nl_prop`` makes over the field goes: cuFFT runs
        its arithmetic, ``nlse_nonlinear_element``, as it writes each element
        of the inverse transform's output. At complex64 the propagator is
        ``P - 1`` (``linear_increment_step``): the transforms run in the plan's
        buffer, and the step is of A plus the inverse's output.

        Args:
            A (cp.ndarray): Field, modified in place.
            propagator (StepPropagator or cp.ndarray):
                Propagator pre-divided by the transform size: the inverse
                transform here does not normalize. Read where factors has none.
            plan (_CuFFTPlan): Pre-built FFT plan.
            V_scaled (cp.ndarray or None): Pre-scaled potential, or None.
            dz (float): Distance the nonlinear step advances by.
            alpha (float): Loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity.
            factors (callable, optional):
                Returns ``(rows, columns)``, the propagator as one factor per
                axis, 1/N in rows, or at complex64 the increment's ``(rows,
                columns, offsets)``; or None. Read in its place where the plan
                can, which spares the forward transform the propagator's 8 or 16
                bytes per element. Called once the step is known to be taken.

        Returns:
            bool: Whether it happened. ``False`` leaves ``A`` untouched, and the
                caller owes both steps.
        """
        if not callback_steps(A, V_scaled, (alpha, g, Isat)):
            return False
        alpha, g, Isat = (scalar_value(v) for v in (alpha, g, Isat))
        if not plan.ifft_nonlinear_ready(A.shape, A.dtype, V_scaled):
            return False
        built = None if factors is None else factors()
        out = plan.increment if A.dtype == np.complex64 else A
        if built is None or not plan.fft_propagate_separable(A, out, *built):
            self.fft_propagate(plan, A, out, multiplier_of(propagator))
        plan.ifft_nonlinear(out, A, V_scaled, dz, alpha, g, Isat)
        return True

    def fft_propagate(self, plan, A_in, out, propagator):
        """Transform into ``out`` and multiply it by the propagator.

        The two go together everywhere a linear step appears -- on its own, in
        an RK4 slope, in either coupled form -- and this is the one place that
        knows the multiply can be had for free. A plan able to apply the
        propagator as it writes does so, and a plan that cannot leaves the
        pass where it was, which is what every backend but this one does.

        Goes through apply_propagator rather than launching the kernel here,
        so the batched case (a field with an extra axis against a propagator
        shared by the whole batch) is handled in one place.

        Args:
            plan (_CuFFTPlan or VkFFTApp): Pre-built FFT plan.
            A_in (cp.ndarray): Field to transform.
            out (cp.ndarray):
                Where the transform lands, ``A_in`` itself for an in-place step.
            propagator (cp.ndarray): Pre-computed propagator array.

        Returns:
            cp.ndarray: ``out``, transformed and propagated.
        """
        fuse = getattr(plan, "fft_propagate", None)
        if fuse is not None and fuse(A_in, out, propagator):
            return out
        plan.fft(A_in, out)
        return self.apply_propagator(out, propagator)

    def apply_propagator(self, A, propagator):
        """Apply linear propagator (complex multiply A *= propagator).

        One launch where the propagator repeats whole over the field (one line
        against a batch of lines, one grid against a batch of grids); one per
        member otherwise.

        Args:
            A (cp.ndarray): Complex field array
            propagator (cp.ndarray): Pre-computed propagator array

        Returns:
            cp.ndarray: The modified field array A.
        """
        if wraps(propagator.shape, A.shape):
            return self._apply_propagator(A, propagator)
        return self._apply_propagator_per_member(A, propagator)

    def _apply_propagator(self, A, propagator):
        """Launch apply_propagator once over A, the propagator read modulo its size."""
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        size = np.int32(propagator.size)
        self._launch(kernels["apply_propagator"], N, A, propagator, np.int32(N), size)
        return A

    _apply_propagator_per_member = per_member(fields=(0,), grids=(1,))(
        _apply_propagator
    )

    def rabi_coupling(self, A1, A2, dz, omega):
        """Apply Rabi coupling term (2x2 rotation).

        Args:
            A1 (cp.ndarray): First field component
            A2 (cp.ndarray): Second field component
            dz (float): Solver step
            omega (float or np.ndarray): Rabi coupling strength, one value or
                one per member

        Returns:
            tuple[cp.ndarray, cp.ndarray]: The modified field arrays (A1, A2).
        """
        return self._rabi_rotation(A1, A2, dz, omega), A2

    # per_member returns its first argument only, so the pair is returned above.
    @per_member(fields=(0, 1), params=(3,))
    def _rabi_rotation(self, A1, A2, dz, omega):
        """Rotate A1 and A2 in place by omega * dz; return A1.

        Args:
            A1 (cp.ndarray): First field component
            A2 (cp.ndarray): Second field component
            dz (float): Solver step
            omega (float or np.ndarray): Rabi coupling strength

        Returns:
            cp.ndarray: A1.
        """
        kernels = self._get_kernels(A1.dtype)
        N = int(A1.size)
        angle = scalar_value(omega) * dz
        cosm1_c, sin_c = self._cast(A1.dtype, *templating.rabi_rotation_terms(angle))
        self._launch(kernels["rabi_coupling"], N, A1, A2, cosm1_c, sin_c, np.int32(N))
        return A1

    def reservoir_step(self, A1, A2, n, *coefficients):
        """Apply the DDGPE reservoir's exact sub-flow over a step, in place.

        Args:
            A1 (cp.ndarray): Exciton component
            A2 (cp.ndarray): Cavity component, of A1's shape
            n (cp.ndarray): Reservoir density, of A1's shape
            *coefficients (float or np.ndarray):
                amplitude, decay, gain, phase_n and phase_i, each one value or
                one per member.

        Returns:
            tuple[cp.ndarray, cp.ndarray, cp.ndarray]: A1, A2 and n, mapped.
        """
        check_reservoir_operands(A1, A2, n, np.finfo(A1.dtype).dtype)
        self._reservoir_launch(A1, A2, n, *coefficients)
        return A1, A2, n

    # per_member returns its first argument only, so the three are returned above.
    @per_member(fields=RESERVOIR_FIELDS, params=RESERVOIR_PARAMS)
    def _reservoir_launch(self, A1, A2, n, *coefficients):
        """Map one member's A1, A2 and n in place; return A1.

        Args:
            A1 (cp.ndarray): Exciton component
            A2 (cp.ndarray): Cavity component
            n (cp.ndarray): Reservoir density
            *coefficients (float or np.ndarray):
                amplitude, decay, gain, phase_n and phase_i, one value each.

        Returns:
            cp.ndarray: A1.
        """
        kernels = self._get_kernels(A1.dtype)
        N = int(A1.size)
        self._launch(
            kernels["reservoir_step"],
            N,
            A1,
            A2,
            n,
            *self._cast(A1.dtype, *coefficients),
            np.int32(N),
        )
        return A1

    def rabi_slope(self, k1, k2, A1, A2, omega):
        """Add the Rabi coupling to the two components' RK4 slopes.

        ``k1 - 1j * omega * A2`` and ``k2 - 1j * omega * A1``: the slope of the
        rotation ``rabi_coupling`` applies over a step.

        Args:
            k1 (cp.ndarray): Slope of the first component, changed in place
            k2 (cp.ndarray): Slope of the second component, changed in place
            A1 (cp.ndarray): First component the slopes were evaluated at
            A2 (cp.ndarray): Second component the slopes were evaluated at
            omega (float or np.ndarray): Rabi coupling strength, one value or
                one per member

        Returns:
            tuple[cp.ndarray, cp.ndarray]: The two slopes with the coupling added.
        """
        return self._add_rabi_slope(k1, k2, A1, A2, omega), k2

    # One value per launch: a captured step takes no host-to-device copy, so a
    # batched omega cannot be uploaded to broadcast.
    @per_member(fields=(0, 1, 2, 3), params=(4,))
    def _add_rabi_slope(self, k1, k2, A1, A2, omega):
        """Add the Rabi slope to k1 and k2 in place; return k1.

        Args:
            k1 (cp.ndarray): Slope of the first component
            k2 (cp.ndarray): Slope of the second component
            A1 (cp.ndarray): First component
            A2 (cp.ndarray): Second component
            omega (float or np.ndarray): Rabi coupling strength

        Returns:
            cp.ndarray: k1.
        """
        rate = -1j * scalar_value(omega)
        k1 += rate * A2
        k2 += rate * A1
        return k1

    def rk4_axpy(self, out, A, c, k):
        """Compute out = A + c * k element-wise for RK4 stage arguments.

        Args:
            out (cp.ndarray): Output array (modified in-place)
            A (cp.ndarray): Base field
            c (float): Scalar coefficient
            k (cp.ndarray): RK4 slope array

        Returns:
            cp.ndarray: The modified output array.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        (c_c,) = self._cast(A.dtype, c)
        self._launch(kernels["rk4_axpy"], N, out, A, c_c, k, np.int32(N))
        return out

    def rk4_accumulate(self, acc, w, k):
        """Compute acc += w * k element-wise for RK4 weighted accumulation.

        Args:
            acc (cp.ndarray): Accumulator array (modified in-place)
            w (float): Weight coefficient
            k (cp.ndarray): RK4 slope array

        Returns:
            cp.ndarray: The modified accumulator array.
        """
        kernels = self._get_kernels(acc.dtype)
        N = int(acc.size)
        (w_c,) = self._cast(acc.dtype, w)
        self._launch(kernels["rk4_accumulate"], N, acc, w_c, k, np.int32(N))
        return acc

    def rk4_set_and_axpy(self, acc, out, A, k, c):
        """Compute acc = k and out = A + c * k in one launch (RK4 stage 1).

        Every argument is a whole field of the same shape and ``c`` is a
        scalar, so there is nothing here for a batch to broadcast: the flat
        index serves a batched field as well as a single one.

        Args:
            acc (cp.ndarray): Accumulator, set to k (modified in-place)
            out (cp.ndarray): Stage argument, set to A + c*k (modified in-place)
            A (cp.ndarray): Base field
            k (cp.ndarray): RK4 slope array
            c (float): Scalar coefficient

        Returns:
            tuple[cp.ndarray, cp.ndarray]: The modified (acc, out).
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        (c_c,) = self._cast(A.dtype, c)
        self._launch(kernels["rk4_set_and_axpy"], N, acc, out, A, k, c_c, np.int32(N))
        return acc, out

    def rk4_final_update(self, A, acc, k, w):
        """Compute A += w * (acc + k), closing the step in one launch.

        Args:
            A (cp.ndarray): The field (modified in-place)
            acc (cp.ndarray): Accumulated slopes from the first three stages
            k (cp.ndarray): The fourth slope
            w (float): Scalar weight, h/6

        Returns:
            cp.ndarray: The modified field A.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        (w_c,) = self._cast(A.dtype, w)
        self._launch(kernels["rk4_final_update"], N, A, acc, k, w_c, np.int32(N))
        return A

    def rk4_acc_and_axpy(self, acc, out, A, k, w, c):
        """Compute acc += w * k and out = A + c * k in one launch (stages 2-3).

        Args:
            acc (cp.ndarray): Accumulator (modified in-place)
            out (cp.ndarray): Stage argument, set to A + c*k (modified in-place)
            A (cp.ndarray): Base field
            k (cp.ndarray): RK4 slope array
            w (float): Accumulation weight
            c (float): Scalar coefficient

        Returns:
            tuple[cp.ndarray, cp.ndarray]: The modified (acc, out).
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        w_c, c_c = self._cast(A.dtype, w, c)
        self._launch(
            kernels["rk4_acc_and_axpy"], N, acc, out, A, k, w_c, c_c, np.int32(N)
        )
        return acc, out

    @per_member(fields=(0, 1, 2), params=(3, 4, 5))
    def rk4_nl_rhs(self, A_prop, A, A_sq, alpha, g, Isat):
        """Accumulate nonlinear RHS for RK4 (no potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A (cp.ndarray): Original field
            A_sq (cp.ndarray): Field modulus squared
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        params = self._cast(A.dtype, alpha, g, Isat)
        self._launch(kernels["rk4_nl_rhs"], N, A_prop, A, A_sq, *params, np.int32(N))
        return A_prop

    @per_member(fields=(0, 1, 2), grids=(3,), params=(4, 5, 6))
    def rk4_nl_rhs_v(self, A_prop, A, A_sq, V, alpha, g, Isat):
        """Accumulate nonlinear RHS for RK4 (with potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A (cp.ndarray): Original field
            A_sq (cp.ndarray): Field modulus squared
            V (cp.ndarray): Potential (pre-scaled)
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        params = self._cast(A.dtype, alpha, g, Isat)
        self._launch(
            self._v_kernel(kernels, "rk4_nl_rhs", V),
            N,
            A_prop,
            A,
            A_sq,
            V,
            *params,
            np.int32(N),
        )
        return A_prop

    @per_member(fields=(0, 1), params=(2, 3, 4))
    def square_mod_rk4_nl_rhs(self, A_prop, A, alpha, g, Isat):
        """Fused |A|^2 + RK4 NL RHS (no potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A (cp.ndarray): Original field
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        params = self._cast(A.dtype, alpha, g, Isat)
        self._launch(
            kernels["square_mod_rk4_nl_rhs"], N, A_prop, A, *params, np.int32(N)
        )
        return A_prop

    @per_member(fields=(0, 1), grids=(2,), params=(3, 4, 5))
    def square_mod_rk4_nl_rhs_v(self, A_prop, A, V, alpha, g, Isat):
        """Fused |A|^2 + RK4 NL RHS (with potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A (cp.ndarray): Original field
            V (cp.ndarray): Potential (pre-scaled)
            alpha (float): Losses
            g (float): Interactions
            Isat (float): Saturation

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A.dtype)
        N = int(A.size)
        params = self._cast(A.dtype, alpha, g, Isat)
        self._launch(
            self._v_kernel(kernels, "square_mod_rk4_nl_rhs", V),
            N,
            A_prop,
            A,
            V,
            *params,
            np.int32(N),
        )
        return A_prop

    @per_member(fields=(0, 1, 2, 3), params=(4, 5, 6, 7, 8))
    def rk4_nl_rhs_c(
        self, A_prop, A_orig, A_sq_1, A_sq_2, alpha, g11, g12, Isat1, Isat2
    ):
        """Accumulate coupled nonlinear RHS for RK4 (no potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A_orig (cp.ndarray): Original field (this component)
            A_sq_1 (cp.ndarray): Modulus squared of first component
            A_sq_2 (cp.ndarray): Modulus squared of second component
            alpha (float): Losses
            g11 (float): Intra-component interactions
            g12 (float): Inter-component interactions
            Isat1 (float): Saturation parameter of first component
            Isat2 (float): Saturation parameter of second component

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A_orig.dtype)
        N = int(A_orig.size)
        params = self._cast(A_orig.dtype, alpha, g11, g12, Isat1, Isat2)
        self._launch(
            kernels["rk4_nl_rhs_c"],
            N,
            A_prop,
            A_orig,
            A_sq_1,
            A_sq_2,
            *params,
            np.int32(N),
        )
        return A_prop

    @per_member(fields=(0, 1, 2, 3), grids=(4,), params=(5, 6, 7, 8, 9))
    def rk4_nl_rhs_c_v(
        self, A_prop, A_orig, A_sq_1, A_sq_2, V, alpha, g11, g12, Isat1, Isat2
    ):
        """Accumulate coupled nonlinear RHS for RK4 (with potential).

        Args:
            A_prop (cp.ndarray): Linearly propagated field (modified in-place)
            A_orig (cp.ndarray): Original field (this component)
            A_sq_1 (cp.ndarray): Modulus squared of first component
            A_sq_2 (cp.ndarray): Modulus squared of second component
            V (cp.ndarray): Potential (pre-scaled)
            alpha (float): Losses
            g11 (float): Intra-component interactions
            g12 (float): Inter-component interactions
            Isat1 (float): Saturation parameter of first component
            Isat2 (float): Saturation parameter of second component

        Returns:
            cp.ndarray: The modified A_prop.
        """
        kernels = self._get_kernels(A_orig.dtype)
        N = int(A_orig.size)
        params = self._cast(A_orig.dtype, alpha, g11, g12, Isat1, Isat2)
        self._launch(
            self._v_kernel(kernels, "rk4_nl_rhs_c", V),
            N,
            A_prop,
            A_orig,
            A_sq_1,
            A_sq_2,
            V,
            *params,
            np.int32(N),
        )
        return A_prop

    def _linear_into(self, A_in, k, propagator, plan, unnorm_ifft):
        """Transform A_in into k, propagate it there, and come back.

        The transform is what moves the field into the stage buffer, so no
        copy precedes it: a cuFFT plan is out-of-place already, unlike the
        VkFFT one the OpenCL backend gives a separate ``fft_oop``.
        """
        self.fft_propagate(plan, A_in, k, propagator)
        if unnorm_ifft:
            plan.ifft_unnorm(k, k)
        else:
            plan.ifft(k, k)
        return k

    def rk4_stage_fused(
        self,
        A_in,
        k,
        V_scaled,
        propagator,
        plan,
        acc,
        out,
        A,
        alpha,
        g,
        Isat,
        w,
        c,
        mode,
        unnorm_ifft=False,
    ):
        """Run a whole RK4 stage: linear part, slope and stage update.

        The slope is finished in registers and spent on ``acc`` and ``out``
        without reaching memory, which is two fewer accesses per element than
        writing it and reading it back.

        Args:
            A_in (cp.ndarray): Field this stage evaluates the slope at (not modified).
            k (cp.ndarray):
                Scratch buffer the transform writes into (modified in-place).
            V_scaled (cp.ndarray or None): Pre-scaled potential (V * k/2), or None.
            propagator (cp.ndarray):
                Pre-computed propagator (pre-divided by N_fft when unnorm_ifft).
            plan (_CuFFTPlan): Pre-built FFT plan.
            acc (cp.ndarray):
                Slope accumulator (modified in-place unless mode is SPEND).
            out (cp.ndarray):
                Where the stage's result goes: the next stage's argument, or the
                field itself on the last stage.
            A (cp.ndarray): The field the step started from.
            alpha (float): Half-loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity (converted units).
            w (float): Weight this stage's slope carries into the accumulator.
            c (float): Coefficient of the slope in the stage's output.
            mode (Rk4StageMode): Whether to set the accumulator, add to it or spend it.
            unnorm_ifft (bool): If True, the propagator carries the 1/N.

        Returns:
            cp.ndarray: ``out``, the array this stage wrote.
        """
        self._linear_into(A_in, k, propagator, plan, unnorm_ifft)
        return self._rk4_stage_update(
            out, k, A_in, V_scaled, acc, A, alpha, g, Isat, w, c, mode
        )

    def grid_rk4_stage_fused(
        self,
        A_in,
        k,
        V_scaled,
        propagator,
        plan,
        acc,
        out,
        A,
        alpha,
        g,
        Isat,
        w,
        c,
        mode,
        unnorm_ifft=False,
    ):
        """``rk4_stage_fused`` with alpha, g and Isat grids, shared by a batch or not."""
        self._linear_into(A_in, k, propagator, plan, unnorm_ifft)
        return self._grid_rk4_stage_update(
            out, k, A_in, V_scaled, acc, A, alpha, g, Isat, w, c, mode
        )

    @per_member(fields=(0, 1, 2, 4, 5), grids=(3,), params=(6, 7, 8))
    def _rk4_stage_update(self, out, k, A_in, V, acc, A, alpha, g, Isat, w, c, mode):
        """Spend the slope of a stage whose linear part is in ``k``: numbers."""
        medium = self._cast(A.dtype, alpha, g, Isat)
        return self._stage_launch("", out, k, A_in, V, acc, A, medium, w, c, mode)

    @per_member(fields=(0, 1, 2, 4, 5), grids=(3, 6, 7, 8))
    def _grid_rk4_stage_update(
        self, out, k, A_in, V, acc, A, alpha, g, Isat, w, c, mode
    ):
        """``_rk4_stage_update`` with alpha, g and Isat grids."""
        prefix = templating.GRID_PREFIX
        medium = (alpha, g, Isat)
        return self._stage_launch(prefix, out, k, A_in, V, acc, A, medium, w, c, mode)

    def _stage_launch(self, prefix, out, k, A_in, V, acc, A, medium, w, c, mode):
        """Launch ``square_mod_rk4_stage``'s twin of ``prefix`` and V over ``out``."""
        name = prefix + "square_mod_rk4_stage"
        N = int(A.size)
        self._launch(
            self._v_kernel(self._get_kernels(A.dtype), name, V),
            N,
            k,
            A_in,
            *(() if V is None else (V,)),
            acc,
            out,
            A,
            *medium,
            *self._cast(A.dtype, w, c),
            np.int32(mode),
            np.int32(N),
        )
        return out

    def rk4_stage_coupled_fused(
        self,
        A_in,
        k,
        V1_scaled,
        V2_scaled,
        propagator,
        plan,
        acc,
        out,
        A,
        alpha1,
        alpha2,
        g11,
        g12,
        g21,
        g22,
        Isat1,
        Isat2,
        w,
        c,
        mode,
        omega=None,
        unnorm_ifft=False,
    ):
        """Run a whole coupled RK4 stage, both components at once.

        Args:
            A_in (cp.ndarray):
                Coupled field this stage evaluates the slope at (not modified).
            k (cp.ndarray):
                Scratch buffer the transform writes into (modified in-place).
            V1_scaled (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            V2_scaled (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            propagator (cp.ndarray):
                Pre-computed propagator (pre-divided by N_fft when unnorm_ifft).
            plan (_CuFFTPlan): Pre-built FFT plan.
            acc (cp.ndarray):
                Slope accumulator (modified in-place unless mode is SPEND).
            out (cp.ndarray): Where the stage's result goes.
            A (cp.ndarray): The field the step started from.
            alpha1 (float): Half-loss coefficients.
            alpha2 (float): Half-loss coefficients.
            g11 (float): Intra-component interactions.
            g22 (float): Intra-component interactions.
            g12 (float): Cross-component interaction, in component 1's and in
                component 2's equation respectively.
            g21 (float): Cross-component interaction, in component 1's and in
                component 2's equation respectively.
            Isat1 (float): Saturation intensities (converted units).
            Isat2 (float): Saturation intensities (converted units).
            w (float): Weight this stage's slope carries into the accumulator.
            c (float): Coefficient of the slope in the stage's output.
            mode (Rk4StageMode): Whether to set the accumulator, add to it or spend it.
            omega (float or None): Half the Rabi coupling, or None to skip it.
            unnorm_ifft (bool): If True, the propagator carries the 1/N.

        Returns:
            cp.ndarray: ``out``, the array this stage wrote.
        """
        self._linear_into(A_in, k, propagator, plan, unnorm_ifft)
        kernels = self._get_kernels(A.dtype)
        half_omega = NO_RABI_COUPLING if omega is None else omega
        physics = (alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2, half_omega)
        kernel = self._v_kernel(kernels, "coupled_rk4_stage_c", V1_scaled)
        for pairs, values, V1_m, V2_m in coupled_members(
            (k, A_in, acc, out, A), physics, V1_scaled, V2_scaled, plan.grid_rank
        ):
            k_m, A_in_m, acc_m, out_m, A_m = pairs
            n_sq = int(A_m.size) // 2
            potentials = (V1_m, V2_m) if V1_m is not None else ()
            self._launch(
                kernel,
                n_sq,
                k_m,
                A_in_m,
                *potentials,
                acc_m,
                out_m,
                A_m,
                *self._cast(A.dtype, *values, w, c),
                np.int32(mode),
                np.int32(n_sq),
            )
        return out

    def split_step_coupled_fused(
        self,
        A,
        propagator,
        V1_scaled,
        V2_scaled,
        dz,
        alpha1,
        alpha2,
        g11,
        g12,
        g21,
        g22,
        Isat1,
        Isat2,
        splitting,
        plan,
        omega=None,
        unnorm_ifft=False,
    ):
        """Take a coupled split step without separating the components.

        The interleaved kernels read both components out of the one
        ``(2, ...)`` array, so nothing is copied out and nothing written
        back. They take scalar parameters and read a pair at ``i`` and
        ``i + N_sq``, so a batch takes one launch per member.

        Args:
            A (cp.ndarray): Coupled field, (..., 2, *grid), modified in-place.
            propagator (cp.ndarray): Pre-computed propagator for both components:
                ``P - 1`` at complex64 (``linear_increment_step``).
            V1_scaled (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            V2_scaled (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            dz (float): Nonlinear step: the whole step for Lie, half of it for Strang.
            alpha1 (float): Half-loss coefficients.
            alpha2 (float): Half-loss coefficients.
            g11 (float): Intra-component interactions.
            g22 (float): Intra-component interactions.
            g12 (float): Cross-component interaction, in component 1's and in
                component 2's equation respectively.
            g21 (float): Cross-component interaction, in component 1's and in
                component 2's equation respectively.
            Isat1 (float): Saturation intensities (converted units).
            Isat2 (float): Saturation intensities (converted units).
            splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
            plan (_CuFFTPlan): Pre-built FFT plan.
            omega (float or None):
                Half the Rabi coupling, or None to skip it. Rotates over ``dz``
                after the nonlinear step, and for Strang before the first one
                too, so the step is ``R N L N R``.
            unnorm_ifft (bool): If True, the propagator carries the 1/N.

        Returns:
            cp.ndarray: The propagated field A.
        """
        physics = (alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2, omega)
        opening = RabiPlacement.NONE if omega is None else RabiPlacement.BEFORE
        closing = RabiPlacement.NONE if omega is None else RabiPlacement.AFTER

        if splitting is Splitting.STRANG:
            self.coupled_nonlinear_step(
                A, V1_scaled, V2_scaled, dz, physics, opening, plan.grid_rank
            )

        if A.dtype == np.complex64:
            self.linear_increment_step(A, propagator, plan, unnorm_ifft)
        else:
            self.linear_step(A, propagator, plan, unnorm_ifft)

        self.coupled_nonlinear_step(
            A, V1_scaled, V2_scaled, dz, physics, closing, plan.grid_rank
        )
        return A

    def coupled_nonlinear_step(self, A, V1, V2, dz, physics, placement, grid_rank):
        """Launch the interleaved nonlinear step and its Rabi rotation, per member.

        Args:
            A (cp.ndarray): Coupled field, (..., 2, *grid), modified in-place.
            V1 (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            V2 (cp.ndarray or None):
                Pre-scaled potentials, one per component. Both None or neither.
            dz (float): The nonlinear step.
            physics (tuple): alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 and
                the half Rabi coupling (None for none), each a scalar or per member.
            placement (RabiPlacement): Where the rotation goes, if anywhere.
            grid_rank (int): The number of grid axes, the last of A's.
        """
        kernel = self._v_kernel(self._get_kernels(A.dtype), "coupled_nl_prop_c", V1)
        for (A_m,), values, V1_m, V2_m in coupled_members(
            (A,), physics, V1, V2, grid_rank
        ):
            *scalars, omega = values
            angle = (NO_RABI_COUPLING if omega is None else omega) * dz
            potentials = (V1_m, V2_m) if V1_m is not None else ()
            # One thread per element of a component, which is half the pair.
            n_sq = int(A_m.size) // 2
            self._launch(
                kernel,
                n_sq,
                A_m,
                *potentials,
                *self._cast(
                    A.dtype, dz, *scalars, *templating.rabi_rotation_terms(angle)
                ),
                np.int32(placement),
                np.int32(n_sq),
            )
