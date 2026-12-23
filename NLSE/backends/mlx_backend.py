"""MLX backend implementation for Apple Silicon GPU acceleration."""

import ctypes
import math
import warnings
import weakref
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt

from ..utils import __MLX_AVAILABLE__
from .backend import (
    NONLINEAR_SHARES,
    RUN_CACHE_SIZE,
    Backend,
    DeviceError,
    Drive,
    LinearStep,
    Method,
    Segment,
    profile_extent,
)

if not __MLX_AVAILABLE__:
    raise ImportError("MLX is not available - cannot import MLXBackend")

import mlx.core as mx

# Whether a native failure has been warned about: once a process.
_warned_native_failure = False


def _increment_plane(rows: Any, columns: Any, offsets: Any) -> Any:
    """Return one plane of ``P - 1``, ``(rows + offsets) * columns``."""
    return (rows + offsets) * columns


_c_increment_plane = mx.compile(_increment_plane)
# _nlse_mlx once any MLXBackend opened a segment on libnlse_metal: from then on every
# evaluation, on any instance, checks the native runs (_evaluate).
_extension: ModuleType | None = None
# Transformed axes libnlse_metal steps: a line, a plane or a volume.
NATIVE_TRANSFORM_AXES = (1, 2, 3)
VOLUME_AXES = 3
# The native smoothing's half spectrum runs along the last axis, so it needs 2
# points there at least; a volume's t points are read in pairs.
SMOOTHED_MIN_POINTS = 2
VOLUME_T_PAIR = 2
# A coupled field's components: its axis before the grid's, and the members
# (2q, 2q + 1) a pair takes in the library.
PAIR = 2
# Where _native_params' values sit: alpha, g and Isat of each component (a
# pair's second from COMPONENT_VALUES on), then a pair's g12, g21 and omega.
ALPHA, G, ISAT = range(3)
COMPONENT_VALUES = 3
PAIR_VALUES = PAIR * COMPONENT_VALUES
G12, G21, OMEGA = range(PAIR_VALUES, PAIR_VALUES + 3)
# A grid term's stand-in in the members (coupling) row, which its map overrides: 0, or
# an infinite Isat, whose inv_isat 0 reads as no saturation.
GRID_STAND_IN = {ALPHA: 0.0, G: 0.0, ISAT: np.inf}

# MLX dtype mapping from numpy dtypes
_NUMPY_TO_MLX_DTYPE = {
    np.dtype(np.float32): mx.float32,
    np.dtype(np.float64): mx.float32,  # downcast
    np.dtype(np.complex64): mx.complex64,
    np.dtype(np.complex128): mx.complex64,  # downcast
}


class MLXBackend(Backend):
    """MLX backend for Apple Silicon GPU acceleration.

    Fuses via mx.compile, which traces a whole step into one graph. MLX
    always normalizes its inverse FFT, so the 1/N cannot be folded into
    the propagator.
    """

    has_linear_step = True
    has_fused_split_step = True
    broadcasts_parameters_natively = True
    takes_nonlocal_segments = True
    # open_segment's stepper steps Segment.chi in the native step (kernels.metal chi_step).
    takes_chi_segments = True
    # open_segment's stepper steps Segment.hankel's radial line (kernels.metal hankel_gemm).
    takes_hankel_segments = True
    has_fused_rk4_step = True
    has_fused_coupled_split_step = True
    has_fused_coupled_rk4_rhs = True
    # open_segment's stepper reads a pair's two planes of factors (kernels.metal propagator_mul).
    takes_component_factors = True

    def __init__(self) -> None:
        """Start with no plan cached and the kernels module not yet imported."""
        super().__init__()
        self._kernels: Any = None

    @property
    def name(self) -> str:
        return "MLX"

    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate complex array on MLX device."""
        mx_dtype = _mlx_dtype(dtype, mx.complex64)
        return mx.zeros(shape, dtype=mx_dtype)

    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate real array on MLX device."""
        mx_dtype = _mlx_dtype(dtype, mx.float32)
        return mx.zeros(shape, dtype=mx_dtype)

    def broadcast_field(self, array: Any, batch: tuple, grid_rank: int) -> Any:
        """Return MLX's broadcast of the field to ``(*batch, *grid)``, row-major."""
        grid = array.shape[array.ndim - grid_rank :]
        return mx.contiguous(mx.broadcast_to(array, (*batch, *grid)))

    def copy_field(self, array: Any) -> Any:
        """Return a copy on the device: an mx.array has no ``.copy`` to call."""
        return mx.array(array)

    def synchronize(self, array=None) -> None:
        """Force the lazy graph for ``array``.

        Args:
            array (Any, optional):
                The array whose value is needed. Nothing to do without one.
        """
        if array is not None:
            _evaluate(array)

    def start_evaluation(self, array: Any) -> None:
        """Start the lazy graph for ``array``; a failed native run shows at the next evaluation."""
        mx.async_eval(array)

    def to_numpy(self, array: Any) -> np.ndarray:
        """Transfer from MLX device to CPU."""
        _evaluate(array)
        return np.array(array)

    def handed_over(self, array: Any) -> np.ndarray:
        """Return a NumPy view of an array its caller gives up."""
        _evaluate(array)
        # Unified memory needs no copy, and the view keeps the buffer alive.
        return np.asarray(array)

    def from_numpy(self, array: np.ndarray) -> Any:
        """Transfer from CPU to MLX device.

        Downcasts float64/complex128 to float32/complex64 since MLX
        does not support double precision.
        """
        if array.dtype == np.complex128:
            array = array.astype(np.complex64)
        elif array.dtype == np.float64:
            array = array.astype(np.float32)
        return mx.array(array)

    def cast(self, array: Any, dtype: np.dtype) -> Any:
        """Return an array at MLX's dtype for a numpy one, itself if it has it."""
        return super().cast(array, _mlx_dtype(dtype, mx.complex64))

    def _build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> list:
        """Build FFT plan for MLX (stores axes tuple).

        MLX FFT does not use plan objects. We store the axes for use
        in fft/ifft calls.

        Returns:
            list: List containing the axes tuple.

        """
        return [axes]

    def fft(self, array: Any, plan: list) -> Any:
        """Perform forward FFT."""
        axes = plan[0]
        return mx.fft.fftn(array, axes=axes)

    def ifft(self, array: Any, plan: list, normalize: bool = True) -> Any:
        """Perform inverse FFT.

        MLX's inverse always normalizes, so this backend does not declare
        supports_unnormalized_ifft and is never asked to skip it.

        Raises:
            ValueError:
                If ``normalize`` is False: the result would be normalized anyway.
        """
        if not normalize:
            raise ValueError(
                "MLX cannot skip the inverse transform's 1/N: its inverse "
                "always normalizes. Ask for normalize=True, or use a backend "
                "with supports_unnormalized_ifft."
            )
        axes = plan[0]
        return mx.fft.ifftn(array, axes=axes)

    def fft_into(self, array: Any, out: Any, plan: list) -> Any:
        """Transform forward; MLX arrays are immutable, so ``out`` goes unused."""
        return self.fft(array, plan)

    def exp(self, array: Any) -> Any:
        """Exponentiate without leaving this backend."""
        return mx.exp(array)

    def increment_grid(self, lead: tuple, planes: tuple, dtype: np.dtype) -> Any:
        """Return ``P - 1`` from its factors, scheduled and not waited for.

        An unscheduled graph can only be evaluated by the thread that built it,
        and the grid is cached. Rounded at each operation: within 4e-7 of the
        exact grid.
        """
        grids = []
        for factors in planes:
            rows, columns, offsets = map(self.from_numpy, factors)
            rows = rows.reshape(-1, *(1,) * columns.ndim)
            grids.append(_c_increment_plane(rows, columns, offsets))
        grid = mx.stack(grids).reshape(*lead, *grids[0].shape)
        mx.async_eval(grid)
        return grid

    def open_segment(self, segment: Segment) -> "MetalStepper | None":
        """Open a 1D, 2D or 3D complex64 segment on libnlse_metal, where it can.

        A complex64 segment of 1 to 3 transformed axes, of one field or a batch
        of any batch shape the solver broadcasts, n2, alpha, Isat and the
        potential shared or broadcast over the batch (n2, alpha, Isat and a
        pair's coupled terms also per grid point), a propagator in factors
        (2D) or of the grid's shape, split steps or RK4's (on the dispersion
        operator, or its term per axis where the tuner found that faster,
        ``metal_tuning.rk4_setting``, the field as wide as the batch, local or
        not), a coupled
        pair's too (on the two components' propagators, each potential shared
        or one per pair): anything else returns None and steps on MLX.
        So does a native failure, after a warning, once a process. A driven
        segment's kicks between steps are added in the step when
        ``_native_drive_ok`` takes it (a split run, local or not, its profiles
        shared or one per pair), a run's opening half kick and a closing one's
        take-back on MLX; otherwise the segment steps on MLX and the solver adds
        the drive on the host. A chi(I)
        segment, split-step and of one table or one per member, steps through
        its table there too. A radial line's (``Segment.hankel``) steps on its
        Hankel matrix in place of the FFT, uncoupled, where its product is the
        faster on this device (``metal_tuning.hankel_product``).

        Args:
            segment (Segment): The steps, and everything they read.

        Returns:
            MetalStepper or None: The opened segment, or None where MLX steps.

        Raises:
            FileNotFoundError: If the MLX extension is missing: every build has it.
            ImportError: If it cannot load, or is built against another MLX.
        """
        native = _native_params(segment)
        if native is None:
            return None
        else:
            from .. import _native
            from ..kernels import metal_step
            from . import metal_tuning
        grid = tuple(segment.field.shape[-segment.transform_axes :])
        context = (1, *grid) if len(grid) == 1 else grid  # a line is a 1 x nx context
        global _extension
        extension = _extension = _native.load_mlx_extension()
        try:
            hankel = segment.hankel is not None
            rows = len(native[2])
            non_local = bool(native[0].nonlocal_response)
            if (
                hankel
                and metal_tuning.hankel_product(grid[-1], rows, non_local=non_local)
                is not metal_tuning.Product.NATIVE
            ):
                return None
            step = metal_tuning.tuned_step(
                context, rows, hankel=hankel, choose=_own_setting(native[0])
            )
            per_axis = native[0].propagator == metal_step.PROPAGATOR_AXES
            if per_axis and step.fused_columns == 0:  # the full operator is faster
                native = _native_params(segment, per_axis=False)
                if native is None:
                    return None
            stepper = MetalStepper(step, extension, segment, native)
            metal_tuning.trim_contexts()  # the fill may have made buffers
            return stepper
        # RuntimeError: the library failed; OSError: the tuner's cache did.
        except (RuntimeError, OSError) as e:
            _warn_native_failure(e)
            return None

    @property
    def kernels(self) -> Any:
        """Return MLX kernels module."""
        if self._kernels is None:
            from ..kernels import mlx_kernels

            self._kernels = mlx_kernels
        return self._kernels

    def supports_double_precision(self) -> bool:
        """MLX does not support double precision."""
        return False


def _mlx_dtype(dtype: Any, default: Any) -> Any:
    """Return ``dtype`` as MLX's: itself if it is one, else numpy's mapped, else ``default``."""
    if isinstance(dtype, mx.Dtype):
        return dtype
    else:
        return _NUMPY_TO_MLX_DTYPE.get(np.dtype(dtype), default)


class MetalStepper:
    """A segment on libnlse_metal, each run one primitive in MLX's command buffer.

    A run returns a new array, lazy: the field it read keeps its values, and
    MLX donates its buffer when nothing else holds it. The context holds the
    segment's members and response; each run binds its propagators, built once
    per step size, and its potentials and drive, held here while runs read them.

    Args:
        step (metal_step.MetalStep): The grid's context.
        extension (ModuleType): ``_nlse_mlx``, from ``_native.load_mlx_extension``.
        segment (Segment): The segment opened.
        native (tuple): ``_native_params(segment)``, of the operator chosen for ``step``.

    Raises:
        RuntimeError: If the library refuses the fill.
    """

    def __init__(
        self, step: Any, extension: ModuleType, segment: Segment, native: tuple
    ) -> None:
        params, _, members, coupling, batch_shape, medium = native
        grid = tuple(segment.field.shape[-segment.transform_axes :])
        pair = (PAIR,) if coupling is not None else ()
        self._step, self._extension = step, extension
        self._shape = (*batch_shape, *pair, *grid)
        self._segment, self._kinds = segment, params
        self._members, self._coupling = members, coupling
        self._maps = _maps(segment, batch_shape, medium)
        self._token = object()  # what the context's filled_by names, not self
        self._runs: dict[tuple, tuple] = {}
        self._remember(segment, native)
        with step.lock:
            self._own()
        self.retarget(segment)

    def advance(
        self, field: mx.array, n_steps: int, *, opening: bool, closing: bool
    ) -> mx.array | None:
        """Run the segment's next n_steps whole steps on field, as ``Stepper.advance``.

        Args:
            field (mx.array): The segment's field, or the last run's output.
            n_steps (int): Whole steps, from 1 to the steps left.
            opening (bool): Whether this run applies the segment's opening.
            closing (bool): Whether it applies its closing.

        Returns:
            mx.array or None: The field after the run, a new array; None where
            the library refused the run, after a warning, or declined the
            segment ``retarget`` gave it: nothing ran.

        Raises:
            ValueError: If n_steps is below 1 or past the steps left.
            DeviceError: If a run issued before failed, found when this one
                evaluates it (MLX's error or the extension's check): the field is
                wrong, and no MLX step stands in for it.
        """
        from ..kernels import metal_step

        if self._params is None:  # declined at retarget, as open_segment declines
            return None
        elif not 1 <= n_steps <= self._params.n_steps - self._done:
            left = self._params.n_steps - self._done
            raise ValueError(f"a run of {n_steps} steps with {left} left")
        else:
            part = metal_step.chunk_params(
                self._params, self._done, n_steps, opening=opening, closing=closing
            )
        if field.shape != self._shape:
            field = mx.broadcast_to(field, self._shape)  # one field, every member
        drive = self._drive
        if opening and drive is not None:
            field = drive.open(mx.array(field), self._done)
        try:
            with self._step.lock:
                self._own()
                self._settle(field)
                out = self._launch(part, field)
                self._step.pending = out
        except RuntimeError as e:  # refused when issued: nothing ran
            _warn_native_failure(e)
            return None
        self._done += n_steps
        if closing and drive is not None:
            out = drive.close(out, self._done)
        return out

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, as ``Stepper.retarget``.

        A step size seen before costs no host work but the drive's rates. One
        libnlse_metal cannot step is declined as ``open_segment`` declines:
        silently, every later ``advance`` returning None.

        Args:
            segment (Segment): The opened one, another delta_z, n_steps and linear.
        """
        from ..kernels import metal_step

        key = (segment.delta_z, segment.merged)
        if key not in self._runs:
            # the operator chosen at open, a tuner's choice, holds for every step size
            per_axis = self._kinds.propagator == metal_step.PROPAGATOR_AXES
            native = _native_params(segment, per_axis=per_axis)
            if native is None:
                self._params = None
                return
            else:
                self._remember(segment, native)
        template, self._bindings = self._runs[key]
        self._params = metal_step.RunParams.from_buffer_copy(template)
        self._params.n_steps = segment.n_steps
        self._drive = segment.drive
        self._rates = None  # the kicks, referenced until the runs end
        if segment.drive is not None:
            self._rates = np.ascontiguousarray(segment.drive.kicks, np.complex64)
            self._params.drive_rates = self._rates.ctypes.data
        self._done = 0

    def _remember(self, segment: Segment, native: tuple) -> None:
        """Keep a step size's program and bound propagators, the oldest dropped.

        Each entry's serial is new: its bindings never change, and one re-made
        after a drop binds new arrays.
        """
        from ..kernels import metal_step

        params, linear, _, coupling, *_ = native
        params.serial = metal_step.new_serial()
        bindings = _bindings(linear, params, coupling is not None, self._step.shape)
        self._runs[(segment.delta_z, segment.merged)] = (params, bindings)
        if len(self._runs) > RUN_CACHE_SIZE:
            del self._runs[next(iter(self._runs))]

    def _own(self) -> None:
        """Fill the context with this segment unless it holds it; its lock held.

        The fill first evaluates the context's pending run, which covers every
        run issued on it (``_settle``): they read the buffers the fill overwrites.
        """
        if self._step.filled_by is not self._token:
            if self._step.pending is not None:
                self._drain()
            _fill(
                self._step,
                self._segment.nl_response,
                self._kinds.nonlocal_response,
                self._members,
                self._coupling,
            )
            self._step.filled_by = self._token

    def _settle(self, field: mx.array) -> None:
        """Evaluate the context's pending run unless field is its output; its lock held.

        A run on the pending output evaluates that run first: so the pending run
        stays the only one on the context left to evaluate, and a chain stays lazy.
        """
        pending = self._step.pending
        if pending is not None and field is not pending:
            self._drain()

    def _drain(self) -> None:
        """Evaluate the context's pending run and drop it; its lock held.

        Dropped first: a failed one is never evaluated again, so the next run
        on the context starts afresh.

        Raises:
            DeviceError: If it, or a run before it, failed: whatever MLX raised
                too, as no MLX step may stand in for a run that was issued.
        """
        from ..kernels import metal_step

        pending, self._step.pending = self._step.pending, None
        try:
            _evaluate(pending)
        except RuntimeError as e:  # MLX's own, for a failure the check did not see
            raise DeviceError(f"{metal_step.RUN_FAILED}: {e}") from e

    def _launch(self, params: Any, field: mx.array) -> mx.array:
        """Issue one run of params on field, lazy; its lock held.

        Raises:
            RuntimeError: If the library refuses the run; the message says why.
            DeviceError: If starting a chi run's evaluation raised: the runs
                it ends were issued.
        """
        from ..kernels import metal_step

        address = ctypes.addressof(params)  # copied when issued
        chi = self._segment.chi
        arrays = [] if chi is None else [chi[0], chi[1], chi[-1]]
        hankel = [] if self._segment.hankel is None else list(self._segment.hankel)
        out, *raised = self._extension.run(
            field,
            self._step.handle,
            address,
            self._bindings,
            arrays,
            self._maps,
            hankel,
        )
        if chi is not None:  # the solver's peak, read once the run ends
            peak = chi[-1]
            peak[:] = raised[0]
            # One run's steps would otherwise chain into one graph until it ends;
            # its buffers are checked at this thread's next evaluation (_evaluate).
            try:
                mx.async_eval(peak)
            except RuntimeError as e:
                raise DeviceError(f"{metal_step.RUN_FAILED}: {e}") from e
        return out


def _bindings(linear: tuple, params: Any, coupled: bool, shape: tuple) -> list:
    """Return a run's propagators as ``_nlse_mlx.run`` binds them.

    Args:
        linear (tuple of LinearStep): From ``segment.linear()``.
        params (metal_step.RunParams): From ``_native_params``: the propagator kind.
        coupled (bool): Whether the segment is a coupled pair's.
        shape (tuple): The context's grid.

    Returns:
        list: ``(metal_step.LINEAR_*, sub-step, complex64 mx.array)``, one per
        buffer the run reads.
    """
    from ..kernels import metal_step

    bindings = []
    for j, sub in enumerate(linear):
        if params.propagator == metal_step.PROPAGATOR_SEPARABLE:
            # factors of P - 1, a plane's or a volume's: a pair's two one after the other
            planes = sub.factors if coupled else (sub.factors,)
            rows, columns, offsets = (
                mx.concatenate([mx.array(f) for f in both])
                for both in zip(*planes, strict=True)
            )
            scale = 1.0 if sub.unnorm_ifft else 1 / math.prod(shape)
            bindings.append((metal_step.LINEAR_ROWS, j, rows * scale))
            bindings.append((metal_step.LINEAR_COLUMNS, j, columns))
            bindings.append((metal_step.LINEAR_OFFSETS, j, offsets * scale))
        elif params.propagator == metal_step.PROPAGATOR_AXES:
            rows, columns = sub.increments()  # they carry 1/n
            bindings.append((metal_step.LINEAR_ROWS, j, mx.array(rows)))
            bindings.append((metal_step.LINEAR_COLUMNS, j, mx.array(columns)))
        elif coupled:  # the pair's two, (2, *grid)
            both = mx.array(sub.propagator)
            bindings.append((metal_step.LINEAR_GRID, j, both[0].reshape(shape)))
            bindings.append((metal_step.LINEAR_GRID2, j, both[1].reshape(shape)))
        else:
            # a line's (nx,) is the 1 x nx context's (1, nx)
            grid = mx.array(sub.propagator).reshape(shape)
            bindings.append((metal_step.LINEAR_GRID, j, grid))
    return [(kind, j, array.astype(mx.complex64)) for kind, j, array in bindings]


def _own_setting(params: Any) -> Callable | None:
    """Return what measures the setting of a run with columns of its own, or None.

    Args:
        params (metal_step.RunParams): The run, from ``_native_params``.
    """
    from ..kernels import metal_step
    from . import metal_tuning

    if params.propagator == metal_step.PROPAGATOR_AXES:
        return metal_tuning.rk4_setting
    elif (  # step.cpp's smooths_in_passes
        params.propagator == metal_step.PROPAGATOR_SEPARABLE
        and params.nonlocal_response
        and not params.coupled
    ):
        return metal_tuning.nonlocal_setting
    else:
        return None


def _native_params(segment: Segment, *, per_axis: bool = True) -> tuple | None:
    """Return the native program of a segment it can run, and its sub-steps.

    Args:
        segment (Segment): What the solver offers.
        per_axis (bool, optional):
            Whether a local RK4 run of a plane takes ``PROPAGATOR_AXES`` where its
            operator is a term per axis. Default is True: a caller without its
            context yet asks again where the tuner chooses the full operator.

    Returns:
        tuple or None:
            ``(metal_step.RunParams, linear, members, coupling, batch_shape,
            medium)``, ``linear`` from ``segment.linear()``, members the
            ``(alpha, g, inv_isat)`` rows of each member (a pair's two
            components one after the other), float64, coupling a coupled
            pair's ``(g_x, omega / 2)`` rows, as many, or None, batch_shape the
            output's leading axes, the component axis aside, medium
            ``_named_values``' grid terms; None where MLX steps the segment.
    """
    from ..kernels import metal_step

    A, V, coupled = segment.field, segment.V_scaled, segment.coupling
    axes = segment.transform_axes
    pair = int(coupled is not None)
    rk4 = segment.method is Method.RK4
    hankel = segment.hankel is not None
    eligible = (
        segment.n_steps > 0
        and not (hankel and (pair or axes != 1))
        and (rk4 or segment.splitting in NONLINEAR_SHARES)
        and axes in NATIVE_TRANSFORM_AXES
        and A.ndim >= axes + pair
        and A.dtype == mx.complex64
    )
    if not eligible:
        return None
    batch_shape = _batch_shape(segment)
    # MLX's RK4 keeps its slopes in buffers of the field's shape, and refuses a
    # parameter batch wider than the field: so does this, by stepping on MLX.
    if batch_shape is None or (
        rk4 and math.prod(batch_shape) != math.prod(A.shape[: -axes - pair])
    ):
        return None
    named = _named_values(segment, batch_shape)
    if named is None:
        return None
    values, medium = named
    grid = tuple(A.shape[-axes:])
    if not _native_drive_ok(segment.drive, coupled, grid, batch_shape, rk4):
        return None
    potential = _potential_kind(V, grid)
    if potential is None or (
        coupled is not None and _potential_kind(coupled.V_scaled, grid) != potential
    ):
        return None
    reads = segment.nl_response is not None and _reads_intensity(values, medium)
    if reads and (
        grid[-1] < SMOOTHED_MIN_POINTS
        or (len(grid) == VOLUME_AXES and grid[-1] % VOLUME_T_PAIR != 0)
    ):
        return None
    # The library is asked last: a run MLX steps anyway is not warned about it.
    if not metal_step.available():
        return None
    linear = segment.linear()
    nonlocal_response = int(reads)
    if per_axis and rk4 and not (pair or reads) and _has_increments(linear[0]):
        propagator = metal_step.PROPAGATOR_AXES
    else:
        propagator = _propagator_kind(linear, pair, grid)
    # the Hankel pair T T = 1 carries no 1/N
    grid_scale = 1.0 if hankel or linear[0].unnorm_ifft else 1 / math.prod(grid)
    if propagator is None or (rk4 and propagator == metal_step.PROPAGATOR_SEPARABLE):
        return None
    else:
        members = _pair_rows(values)
        coupling = _pair_coupling(values) if coupled is not None else None
        params = _program(
            segment, linear, grid_scale, potential, propagator, nonlocal_response
        )
        return params, linear, members, coupling, batch_shape, medium


def _reads_intensity(values: list, medium: dict) -> bool:
    """Return whether the intensity reaches the field through any term.

    It does through g and the saturable loss alone (kernels.metal's apply), a
    coupled pair's through its cross g too: where all are 0, as out of the
    medium, nothing reads its smoothing. A grid term is taken to read:
    looking would copy it to the host.

    Args:
        values (list): From ``_named_values``.
        medium (dict): From ``_named_values``, the grid terms.

    Returns:
        bool: True where a loss or an interaction term is not 0 or is a grid.
    """
    terms = [k in medium or x for k, x in enumerate(values)]
    reads = [
        *terms[ALPHA:PAIR_VALUES:COMPONENT_VALUES],
        *terms[G:PAIR_VALUES:COMPONENT_VALUES],
        *terms[G12:OMEGA],
    ]
    return any(np.any(x) for x in reads)


def _named_values(segment: Segment, batch_shape: tuple) -> tuple | None:
    """Return the terms ALPHA to OMEGA name, one value per member each, and the grid ones.

    A term other than omega may be a grid: one value per point, broadcasting to
    ``(*batch_shape, *grid)``. Its map overrides its stand-in in the values.

    Args:
        segment (Segment): The segment.
        batch_shape (tuple): From ``_batch_shape(segment)``.

    Returns:
        tuple or None: ``(values, medium)``: values the np.ndarrays in the order
        ALPHA to OMEGA name, a coupled pair's six after the three, a grid term's
        GRID_STAND_IN; medium a grid term's value by its index
        ({} on a chi run, whose terms are their stand-ins). None where one
        takes neither form or an Isat is not positive.
    """
    coupled = segment.coupling
    named = [segment.alpha_half, segment.g, segment.Isat]
    if coupled is not None:
        named += [coupled.alpha_half, coupled.g, coupled.Isat]
        named += [coupled.g12, coupled.g21, coupled.omega]
    axes = segment.transform_axes
    shape = (*batch_shape, *segment.field.shape[-axes:])
    values, medium = [], {}
    for k, x in enumerate(named):
        grid_term = np.size(x) > 1 and np.shape(x)[-axes:] != (1,) * axes
        if grid_term and (k == OMEGA or not _broadcasts(x, shape)):
            return None
        elif grid_term:
            medium[k] = x
            stand_in = GRID_STAND_IN[k % COMPONENT_VALUES] if k < PAIR_VALUES else 0.0
            values.append(np.full(math.prod(batch_shape), stand_in))
        else:
            values.append(_member_values(x, batch_shape, axes))
    if any(x is None for x in values):
        return None
    isats = range(ISAT, min(len(values), PAIR_VALUES), COMPONENT_VALUES)
    positive = all(
        mx.all(mx.array(medium[k]) > 0).item() if k in medium else np.all(values[k] > 0)
        for k in isats
    )
    if segment.chi is not None:
        # chi is the whole medium (_check_chi_is_the_medium): a grid term is
        # its stand-in, 0 or an infinite Isat, and the run reads no map.
        medium = {}
    return (values, medium) if positive else None


def _broadcasts(value: Any, shape: tuple) -> bool:
    """Return whether value's shape broadcasts to shape, as a grid term must."""
    try:
        return np.broadcast_shapes(np.shape(value), shape) == shape
    except ValueError:
        return False


def _program(
    segment: Segment,
    linear: tuple,
    grid_scale: float,
    potential: int,
    propagator: int,
    nonlocal_response: int,
) -> Any:
    """Return the RunParams of a segment ``_native_params`` takes.

    Args:
        segment (Segment): The segment.
        linear (tuple of LinearStep): From ``segment.linear()``.
        grid_scale (float): What a ``PROPAGATOR_GRID`` multiplies by.
        potential (PotentialKind): The potential kind, from ``NLSE.kernels.chi``.
        propagator (int): ``metal_step.PROPAGATOR_*``.
        nonlocal_response (int): 1 where the step reads the smoothed intensity.

    Returns:
        metal_step.RunParams: RK4's, or the split run's with its drive and chi.
    """
    from ..kernels import metal_step

    pair = int(segment.coupling is not None)
    if segment.method is Method.RK4:
        return metal_step.rk4_params(
            segment.n_steps,
            segment.delta_z,
            grid_scale,
            potential,
            nonlocal_response,
            coupled=pair,
            propagator=propagator,
        )
    before, after = NONLINEAR_SHARES[segment.splitting]
    half = segment.delta_z / 2 if segment.merged else 0.0
    params = metal_step.run_params(
        segment.n_steps,
        after=tuple(after * sub.delta_z for sub in linear),
        before=tuple(before * sub.delta_z for sub in linear),
        open_dz=half,
        close_dz=-half,
        grid_scale=grid_scale,
        potential=potential,
        propagator=propagator,
        nonlocal_response=nonlocal_response,
        coupled=pair,
    )
    params.drive = int(segment.drive is not None)
    # _check_chi_solver and _check_chi_method keep chi to a split run of
    # members alone, and _device_chi_step gives one table or one per member.
    if segment.chi is not None:
        table, below, offset, step, _ = segment.chi
        params.chi, params.chi_points, params.chi_tables = (
            1,
            table.shape[-1],
            below.size,
        )
        params.chi_offset, params.chi_step = offset, step
    return params


def _pair_rows(values: list) -> np.ndarray:
    """Return the members' ``(alpha, g, inv_isat)`` rows, a pair's interleaved.

    Args:
        values (list of np.ndarray): ``_native_params``' values, one per member each.

    Returns:
        np.ndarray: float64 ``(members, 3)``; member 2q + c is pair q's component c.
    """
    from ..kernels import metal_step

    alphas, gs, isats = (
        values[k:PAIR_VALUES:COMPONENT_VALUES] for k in (ALPHA, G, ISAT)
    )
    rows = [
        np.stack([alpha, g, 1 / isat], axis=1)
        for alpha, g, isat in zip(alphas, gs, isats)
    ]
    return np.stack(rows, axis=1).reshape(-1, metal_step.MEMBER_VALUES)


def _pair_coupling(values: list) -> np.ndarray:
    """Return a coupled pair's members' ``(g_x, omega_half)`` rows.

    Args:
        values (list of np.ndarray): ``_native_params``' values of a pair.

    Returns:
        np.ndarray:
            float64 ``(members, 2)``: g12 and omega / 2 on the even member, g21
            and 0 on the odd, whose omega_half the library does not read.
    """
    from ..kernels import metal_step

    half = values[OMEGA] / 2
    unread = np.zeros_like(half)
    rows = [np.stack([values[G12], half], 1), np.stack([values[G21], unread], 1)]
    return np.stack(rows, 1).reshape(-1, metal_step.COUPLING_VALUES)


def _batch_shape(segment: Segment) -> tuple | None:
    """Return a segment's batch shape, or None where it is not one grid per member.

    Args:
        segment (Segment): What the solver offers.

    Returns:
        tuple or None:
            The broadcast of the leading axes of the field (a coupled one's
            before its component axis), alpha_half, g, Isat and the potential,
            and of a coupling's; None where a potential is not on the field's
            grid or the leading axes do not broadcast.
    """
    A, axes, coupling = segment.field, segment.transform_axes, segment.coupling
    params = [segment.alpha_half, segment.g, segment.Isat]
    potentials = [segment.V_scaled]
    if coupling is not None:
        params += [coupling.alpha_half, coupling.g, coupling.Isat]
        params += [coupling.g12, coupling.g21, coupling.omega]
        potentials.append(coupling.V_scaled)
    leads = [np.shape(A)[: -axes - (coupling is not None)]]
    leads += [np.shape(x)[:-axes] for x in params]
    v_leads = []
    for V in potentials:
        if V is not None:
            if tuple(np.shape(V)[-axes:]) != tuple(A.shape[-axes:]):
                return None
            v_leads.append(tuple(np.shape(V)[:-axes]))
    try:
        return np.broadcast_shapes(*leads, *v_leads)
    except ValueError:
        return None


def _member_values(value: Any, batch_shape: tuple, axes: int) -> np.ndarray | None:
    """Return a parameter's value per member, or None for one it cannot give.

    Args:
        value (Any): A host or device number, a one-value array, or an array
            ending in ``axes`` ones.
        batch_shape (tuple): The batch shape of the segment.
        axes (int): The segment's transformed axes.

    Returns:
        np.ndarray or None:
            float64 of shape ``(prod(batch_shape),)``; None for anything else.
    """
    try:
        values = np.asarray(value, np.float64)
    except (TypeError, ValueError):
        return None
    if values.size == 1:
        # A one-value array is a scalar, as the CPU, CUDA and CL kernels read it.
        values = values.reshape(())
    elif values.ndim >= axes and values.shape[-axes:] == (1,) * axes:
        values = values.reshape(values.shape[:-axes])
    elif values.ndim != 0:
        return None
    try:
        return np.broadcast_to(values, batch_shape).reshape(-1)
    except ValueError:
        return None


def _potential_kind(V: Any, shape: tuple) -> int | None:
    """Return the native kind of a potential, or None for one it cannot read.

    Args:
        V (Any): The potential, or None.
        shape (tuple): The grid, the field's transformed axes.

    Returns:
        PotentialKind or None: The kind; None for a potential it cannot read.
    """
    from ..kernels.chi import PotentialKind

    if V is None:
        return PotentialKind.NONE
    if not isinstance(V, mx.array) or tuple(V.shape[-len(shape) :]) != shape:
        return None
    if V.dtype == mx.float32:
        return PotentialKind.REAL
    if V.dtype == mx.complex64:
        return PotentialKind.COMPLEX
    return None


def _has_factors(factors: tuple | None, pair: int) -> bool:
    """Whether the kernels read a sub-step's propagator from its factors.

    A coupled pair's are one tuple per component: a batch's members may each have
    their own, and DDGPE's say its exciton is flat, its cavity None.
    """
    if factors is None:
        return False
    return not pair or (len(factors) == PAIR and None not in factors)


def _has_increments(sub: LinearStep) -> bool:
    """Return whether a dispersion operator is a term per axis of a plane."""
    return sub.increments is not None and sub.increments() is not None


def _propagator_kind(linear: tuple, pair: int, grid: tuple) -> int | None:
    """Return how the native step reads a segment's propagators, or None.

    Factors where every sub-step has them (``_has_factors``), else the full
    propagators, each ``P - 1``, where each is a complex64
    array of ``grid``, a pair's of ``(2, *grid)``, carrying 1/N as the first does
    (one ``grid_scale`` serves them all).
    """
    from ..kernels import metal_step

    if all(_has_factors(sub.factors, pair) for sub in linear):
        return metal_step.PROPAGATOR_SEPARABLE
    shape = (PAIR,) * pair + grid
    grids = all(
        isinstance(sub.propagator, mx.array)
        and sub.propagator.shape == shape
        and sub.propagator.dtype == mx.complex64
        and sub.unnorm_ifft == linear[0].unnorm_ifft
        for sub in linear
    )
    return metal_step.PROPAGATOR_GRID if grids else None


def _fill(
    step: Any,
    nl_response: Callable[[], Any] | None,
    nonlocal_response: int,
    members: np.ndarray,
    coupling: np.ndarray | None,
) -> None:
    """Copy a segment's members and response into the context.

    Args:
        step (metal_step.MetalStep): The grid's context, its lock held.
        nl_response (Callable or None): The segment's non-local response.
        nonlocal_response (int): From ``_native_params``, non-zero where the run
            reads the response.
        members (np.ndarray): From ``_native_params``, one row a member.
        coupling (np.ndarray or None): From ``_native_params``, a coupled pair's.
    """
    step.members()[...] = members
    if coupling is not None:
        step.coupling()[...] = coupling
    if nonlocal_response and nl_response is not None:
        _fill_response(step, nl_response(), coupling is not None)


def _maps(segment: Segment, batch_shape: tuple, medium: dict) -> list:
    """Return a segment's potentials, drive and grid medium as ``_nlse_mlx.run`` binds them.

    Args:
        segment (Segment): What runs; a coupled one's potentials both set or both None.
        batch_shape (tuple): From ``_native_params``.
        medium (dict): From ``_native_params``, a grid term by its values index.

    Returns:
        list: ``(metal_step.MAP_*, mx.array)``, one grid shared or one a member
            each; [] for none. An Isat's map is its inv_isat.
    """
    from ..kernels import metal_step

    grid = tuple(segment.field.shape[-segment.transform_axes :])
    potentials = []
    if segment.V_scaled is not None:
        potentials.append((metal_step.MAP_POTENTIAL, segment.V_scaled))
        if segment.coupling is not None:
            potentials.append((metal_step.MAP_POTENTIAL2, segment.coupling.V_scaled))
    maps = [(kind, _member_map(V, grid, batch_shape)) for kind, V in potentials]
    if segment.drive is not None:
        maps.append(
            (
                metal_step.MAP_DRIVE,
                _drive_map(segment.drive.profiles, grid, batch_shape),
            )
        )
    for k, value in medium.items():
        term = _member_map(mx.array(value).astype(mx.float32), grid, batch_shape)
        if k < PAIR_VALUES and k % COMPONENT_VALUES == ISAT:
            # correctly rounded on the CPU, as the members row's 1 / Isat
            term = mx.reciprocal(term, stream=mx.cpu)
        maps.append((metal_step.MAP_ALPHA + k, term))
    return maps


def _member_map(value: mx.array, grid: tuple, batch_shape: tuple) -> mx.array:
    """Return a map row-major: one grid where its leading axes hold one, else one a member.

    Args:
        value (mx.array): Broadcasting to ``(*batch_shape, *grid)``.
        grid (tuple): The grid's shape.
        batch_shape (tuple): From ``_native_params``.

    Returns:
        mx.array: ``grid`` or ``(*batch_shape, *grid)``, the value's own buffer where
            it already is one.
    """
    if math.prod(value.shape[: -len(grid)]) == 1:
        own = value.reshape(value.shape[-len(grid) :])
        return mx.contiguous(mx.broadcast_to(own, grid))
    return mx.contiguous(mx.broadcast_to(value, (*batch_shape, *grid)))


def _drive_map(profiles: tuple, grid: tuple, batch_shape: tuple) -> mx.array:
    """Return a drive's profiles stacked, one grid each: shared, or one set a pair.

    Args:
        profiles (tuple): The segment's drive's, which ``_native_drive_ok`` took.
        grid (tuple): The grid's shape.
        batch_shape (tuple): From ``_native_params``, a pair a member.

    Returns:
        mx.array: complex64, ``(terms, *grid)`` where every profile's leading axes
            hold one value, else ``(*batch_shape, terms, *grid)``.
    """
    arrays = [np.asarray(p) for p in profiles]
    shape = max((profile_extent(p.shape, batch_shape, grid) for p in arrays), key=len)
    stacked = [
        np.broadcast_to(p.reshape(p.shape[-len(shape) :]), shape) for p in arrays
    ]
    return mx.array(np.stack(stacked, axis=len(shape) - len(grid), dtype=np.complex64))


def _native_drive_ok(
    drive: Drive | None, coupling: Any, grid: tuple, batch_shape: tuple, rk4: bool
) -> bool:
    """Return whether the native step can add this segment's drive, or there is none.

    Args:
        drive (Drive or None): The segment's drive.
        coupling (Any): The segment's coupling, None for a single field.
        grid (tuple): The grid's shape.
        batch_shape (tuple): From ``_native_params``, a pair a member.
        rk4 (bool): Whether the segment is an RK4 run.

    Returns:
        bool: False where MLX must step the segment and the solver adds the drive.
    """
    from ..kernels import metal_step

    if drive is None:
        return True
    if coupling is None or rk4 or len(drive.profiles) != metal_step.DRIVE_TERMS:
        return False
    try:
        for profile in drive.profiles:
            profile_extent(np.shape(profile), batch_shape, grid)
    except ValueError:  # a profile that does not broadcast to the batch
        return False
    return True


def _fill_response(step: Any, response: Any, coupled: bool = False) -> None:
    """Copy a non-local response, with its smoothing's 1/N, into the context.

    The cached response is one array per length: copied only when it changes,
    in the layout ``step.response_shape()`` gives.

    Args:
        step (metal_step.MetalStep): The grid's context, its lock held.
        response (mx.array): What ``Segment.nl_response`` returns, of the grid's shape.
        coupled (bool): A coupled pair's ``(2, *grid)``, its two the same.

    Raises:
        RuntimeError: If a coupled pair's two responses differ: the library
            smooths both components with one.
    """
    source = step.response_source
    if source is not None and source() is response:
        return
    whole = response
    if coupled and not mx.all(response[0] == response[1]).item():
        raise RuntimeError("a coupled pair's two non-local responses differ")
    elif coupled:
        response = response[0]
    # the native smoothing reads it real, and a volume's constant along t
    assert not mx.any(mx.imag(response)) and (
        response.ndim != VOLUME_AXES or mx.all(response == response[..., :1])
    )
    rows, cols, points = step.response_shape()
    values = np.asarray(response[..., :cols]).real.reshape(rows, cols)
    step.response()[...] = values / points
    step.response_source = weakref.ref(whole)


def _evaluate(array: Any) -> None:
    """Evaluate array, then raise for a failed command buffer of a native run.

    A command buffer that fails (a GPU hang, or another process's, which
    discards it) leaves the fields it wrote wrong, and MLX raises for only
    some. Once a segment opened on libnlse_metal, the extension's check covers
    every buffer that carried a native run this thread issued since the last
    check, whether or not array reads it; MLX's own error, if it raised one,
    is the check's context.

    Args:
        array (Any): The array whose value is needed.

    Raises:
        DeviceError: If such a buffer failed; Metal's error says why.
    """
    from ..kernels import metal_step

    try:
        mx.eval(array)
    finally:
        if _extension is not None:
            metal_step.raise_failed_runs(_extension)


def _warn_native_failure(error: Exception) -> None:
    """Warn, once a process, that a native segment failed and MLX steps it."""
    global _warned_native_failure
    if not _warned_native_failure:
        _warned_native_failure = True
        warnings.warn(
            f"libnlse_metal failed ({error}): MLX steps this segment, and any "
            "other the native step fails.",
            stacklevel=3,
        )
