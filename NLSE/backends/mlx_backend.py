"""MLX backend implementation for Apple Silicon GPU acceleration."""

import math
import warnings
import weakref
from typing import Any

import numpy as np
import numpy.typing as npt

from ..utils import __MLX_AVAILABLE__
from .backend import Backend, Segment

if not __MLX_AVAILABLE__:
    raise ImportError("MLX is not available - cannot import MLXBackend")

import mlx.core as mx

# Whether a native failure has been warned about: once a process.
_warned_native_failure = False
# The nonlinear lengths before and after each linear sub-step of a step, as
# shares of the sub-step's: Lie is L N, Strang and each Yoshida sub-step N/2 L N/2.
NONLINEAR_SHARES = {"lie": (0.0, 1.0), "strang": (0.5, 0.5), "yoshida": (0.5, 0.5)}
# Transformed axes libnlse_metal steps: a line, a plane or a volume.
NATIVE_TRANSFORM_AXES = (1, 2, 3)
VOLUME_AXES = 3
# The native smoothing's half spectrum runs along the last axis, so it needs 2
# points there at least; a volume's t points are read in pairs.
SMOOTHED_MIN_POINTS = 2
VOLUME_T_PAIR = 2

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
    normalizes_on_host = True
    has_fused_split_step = True
    broadcasts_parameters_natively = True
    takes_nonlocal_segments = True
    has_fused_rk4_step = True
    has_fused_coupled_split_step = True
    has_fused_coupled_rk4_rhs = True

    @property
    def name(self) -> str:
        return "MLX"

    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate complex array on MLX device."""
        mx_dtype = _NUMPY_TO_MLX_DTYPE.get(np.dtype(dtype), mx.complex64)
        return mx.zeros(shape, dtype=mx_dtype)

    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate real array on MLX device."""
        mx_dtype = _NUMPY_TO_MLX_DTYPE.get(np.dtype(dtype), mx.float32)
        return mx.zeros(shape, dtype=mx_dtype)

    def synchronize(self, array=None) -> None:
        """Force the lazy graph for ``array``.

        Args:
            array (Any, optional):
                The array whose value is needed. Nothing to do without one.
        """
        if array is not None:
            mx.eval(array)

    def to_numpy(self, array: Any) -> np.ndarray:
        """Transfer from MLX device to CPU."""
        mx.eval(array)
        return np.array(array)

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

    def exp(self, array: Any) -> Any:
        """Exponentiate without leaving this backend."""
        return mx.exp(array)

    def sum(self, array: Any) -> float:
        """Reduce without leaving this backend."""
        return float(mx.sum(array))

    def run_segment(self, segment: Segment) -> Any:
        """Run a 1D, 2D or 3D complex64 segment on libnlse_metal, where it can.

        A complex64 segment of 1 to 3 transformed axes, of one field or a batch
        of any batch shape the solver broadcasts, n2, alpha, Isat and the
        potential shared or one per member, a propagator in factors (2D) or of
        the grid's shape, split steps or RK4's (on the dispersion operator, the
        field as wide as the batch, local or not): anything else returns None
        and steps on MLX. So does
        a native failure, after a warning, once a process: the segment's field
        is only read, so MLX steps from it as if never offered.

        Args:
            segment (Segment): The steps, and everything they read.

        Returns:
            mx.array or None: The propagated field, or None where MLX steps.
        """
        native = _native_params(segment)
        if native is None:
            return None
        params, linear, members, batch_shape = native
        from . import metal_tuning

        grid = tuple(segment.field.shape[-segment.transform_axes :])
        context = (1, *grid) if len(grid) == 1 else grid  # a line is a 1 x nx context
        try:
            step = metal_tuning.tuned_step(context, math.prod(batch_shape))
            out, buffer = _native_out(segment.field, (*batch_shape, *grid))
            with step.lock:
                _fill(step, segment, linear, params, members)
                step.run(params, buffer)
            metal_tuning.trim_contexts()  # the fill may have made buffers
            return out
        # RuntimeError: the library failed; OSError: the tuner's cache did.
        except (RuntimeError, OSError) as e:
            _warn_native_failure(e)
            return None

    @property
    def kernels(self) -> Any:
        """Return MLX kernels module."""
        if not hasattr(self, "_kernels"):
            from ..kernels import mlx_kernels

            self._kernels = mlx_kernels
        return self._kernels

    def supports_double_precision(self) -> bool:
        """MLX does not support double precision."""
        return False


def _native_params(segment: Segment) -> tuple | None:
    """Return the native program of a segment it can run, and its sub-steps.

    Args:
        segment (Segment): What the solver offers.

    Returns:
        tuple or None:
            ``(metal_step.RunParams, linear, members, batch_shape)``, ``linear``
            from ``segment.linear()``, members the ``(alpha, g, inv_isat)`` rows of
            each member, ``(prod(batch_shape), 3)`` float64, batch_shape the
            output's leading axes; None where MLX steps the segment.
    """
    from ..kernels import metal_step

    A, V = segment.field, segment.V_scaled
    axes = segment.transform_axes
    rk4 = segment.method == "RK4"
    eligible = (
        segment.n_steps > 0
        and (rk4 or segment.splitting in NONLINEAR_SHARES)
        and axes in NATIVE_TRANSFORM_AXES
        and A.ndim >= axes
        and A.dtype == mx.complex64
    )
    if not eligible:
        return None
    batch_shape = _batch_shape(segment)
    # MLX's RK4 keeps its slopes in buffers of the field's shape, and refuses a
    # parameter batch wider than the field: so does this, by stepping on MLX.
    if batch_shape is None or (
        rk4 and math.prod(batch_shape) != math.prod(A.shape[:-axes])
    ):
        return None
    alpha, g, isat = (
        _member_values(x, batch_shape, axes)
        for x in (segment.alpha_half, segment.g, segment.Isat)
    )
    if alpha is None or g is None or isat is None or not np.all(isat > 0):
        return None
    grid = tuple(A.shape[-axes:])
    potential = _potential_kind(V, grid)
    if potential is None:
        return None
    # The intensity reaches the field through g and the saturable loss alone
    # (kernels.metal's apply): where both are 0, as out of the medium, nothing
    # reads its smoothing.
    response = segment.nl_response if np.any(g) or np.any(alpha) else None
    if response is not None and (
        grid[-1] < SMOOTHED_MIN_POINTS
        or (len(grid) == VOLUME_AXES and grid[-1] % VOLUME_T_PAIR != 0)
    ):
        return None
    # The library is asked last: a run MLX steps anyway is not warned about it.
    if not metal_step.available():
        return None
    linear = segment.linear()
    propagator = _propagator_kind(linear, grid)
    grid_scale = 1.0 if linear[0].unnorm_ifft else 1 / math.prod(grid)
    nonlocal_response = int(response is not None)
    members = np.stack([alpha, g, 1 / isat], axis=1)
    if propagator is None or (rk4 and propagator != metal_step.PROPAGATOR_GRID):
        return None
    elif rk4:
        params = metal_step.run_params(
            segment.n_steps,
            after=(0.0,),
            grid_scale=grid_scale,
            potential=potential,
            propagator=propagator,
            nonlocal_response=nonlocal_response,
            method=metal_step.METHOD_RK4,
            rk4_dz=segment.delta_z,
        )
        return params, linear, members, batch_shape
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
    )
    return params, linear, members, batch_shape


def _batch_shape(segment: Segment) -> tuple | None:
    """Return a segment's batch shape, or None where it is not one grid per member.

    Args:
        segment (Segment): What the solver offers.

    Returns:
        tuple or None:
            The broadcast of the leading axes of the field, alpha_half, g, Isat and
            the potential; None where the potential is not on the field's grid or
            its batch is neither one grid nor the whole batch.
    """
    A, V, axes = segment.field, segment.V_scaled, segment.transform_axes
    leads = [
        np.shape(x)[:-axes] for x in (A, segment.alpha_half, segment.g, segment.Isat)
    ]
    v_lead: tuple = ()
    if V is not None:
        if tuple(np.shape(V)[-axes:]) != tuple(A.shape[-axes:]):
            return None
        v_lead = tuple(np.shape(V)[:-axes])
    try:
        batch = np.broadcast_shapes(*leads, v_lead)
    except ValueError:
        return None
    # the potential holds one grid or one per member, not one per part of the batch
    if math.prod(v_lead) > 1 and v_lead != batch:
        return None
    return batch


def _member_values(value: Any, batch_shape: tuple, axes: int) -> np.ndarray | None:
    """Return a parameter's value per member, or None for one it cannot give.

    Args:
        value (Any): A host or device number, or an array ending in ``axes`` ones.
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
    if values.ndim >= axes and values.shape[-axes:] == (1,) * axes:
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
        int or None: The ``metal_step`` kind; None for a potential it cannot read.
    """
    from ..kernels import metal_step

    if V is None:
        return metal_step.POTENTIAL_NONE
    if not isinstance(V, mx.array) or tuple(V.shape[-len(shape) :]) != shape:
        return None
    if V.dtype == mx.float32:
        return metal_step.POTENTIAL_REAL
    if V.dtype == mx.complex64:
        return metal_step.POTENTIAL_COMPLEX
    return None


def _propagator_kind(linear: tuple, shape: tuple) -> int | None:
    """Return how the native step reads a segment's propagators, or None.

    Factors where every sub-step has them, else the full propagators where
    each is a complex64 array of the field's shape carrying 1/N as the
    first does (one ``grid_scale`` serves them all).
    """
    from ..kernels import metal_step

    if all(sub.factors is not None for sub in linear):
        return metal_step.PROPAGATOR_SEPARABLE
    grids = all(
        isinstance(sub.propagator, mx.array)
        and sub.propagator.shape == shape
        and sub.propagator.dtype == mx.complex64
        and sub.unnorm_ifft == linear[0].unnorm_ifft
        for sub in linear
    )
    return metal_step.PROPAGATOR_GRID if grids else None


def _native_out(field: mx.array, shape: tuple) -> tuple:
    """Return a row-major copy of field broadcast to shape, and its MTLBuffer.

    One host copy and no GPU pass, whose round trip costs more below 2048². The
    native step propagates the copy in place: never the caller's buffer.
    A broadcast or non-row-major field takes two, numpy's then MLX's: 2x at peak.

    Raises:
        RuntimeError: If MLX's copy is not a row-major complex64 Metal buffer.
    """
    from ..kernels import metal_step

    # A view when field is row-major; numpy lays out any other (MLX keeps strides).
    rows = np.ascontiguousarray(np.broadcast_to(np.asarray(field), shape))
    out = mx.array(rows)  # always a new buffer
    buffer = metal_step.metal_buffer(out)
    if buffer is None:
        raise RuntimeError("MLX's copy of the field is no row-major Metal buffer")
    else:
        return out, buffer


def _fill(
    step: Any,
    segment: Segment,
    linear: tuple,
    params: Any,
    members: np.ndarray,
) -> None:
    """Copy a segment's potential and propagators into the context's buffers.

    Args:
        step (metal_step.MetalStep): The grid's context, its lock held.
        segment (Segment): What runs.
        linear (tuple of LinearStep): From ``segment.linear()``.
        params (metal_step.RunParams):
            From ``_native_params``: its propagator and potential kinds.
        members (np.ndarray): From ``_native_params``, one row a member.
    """
    from ..kernels import metal_step

    grid = tuple(segment.field.shape[-segment.transform_axes :])
    for j, sub in enumerate(linear):
        if params.propagator == metal_step.PROPAGATOR_GRID:
            # a line's (nx,) fills the 1 x nx context's (1, nx)
            step.grid(j)[...] = np.asarray(sub.propagator).reshape(step.shape)
        else:  # factors: a plane or a volume
            rows, columns = (np.array(f) for f in sub.factors)
            step.rows(j)[...] = (
                rows if sub.unnorm_ifft else rows / math.prod(step.shape)
            )
            step.columns(j)[...] = columns
    V = segment.V_scaled
    if V is not None:
        k = math.prod(np.shape(V)[: -len(grid)])
        step.potential(params.potential, k)[...] = np.asarray(V).reshape(k, *step.shape)
    step.members()[...] = members
    if params.nonlocal_response:
        _fill_response(step, segment.nl_response)


def _fill_response(step: Any, response: Any) -> None:
    """Copy a non-local response, with its smoothing's 1/N, into the context.

    The cached response is one array per length: copied only when it changes,
    in the layout ``step.response_shape()`` gives.

    Args:
        step (metal_step.MetalStep): The grid's context, its lock held.
        response (mx.array): ``Segment.nl_response``, of the grid's shape.
    """
    source = step.response_source
    if source is not None and source() is response:
        return
    # the native smoothing reads it real, and a volume's constant along t
    assert not mx.any(mx.imag(response)) and (
        response.ndim != VOLUME_AXES or mx.all(response == response[..., :1])
    )
    rows, cols, points = step.response_shape()
    values = np.asarray(response[..., :cols]).real.reshape(rows, cols)
    step.response()[...] = values / points
    step.response_source = weakref.ref(response)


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
