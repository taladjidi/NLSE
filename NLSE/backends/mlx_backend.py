"""MLX backend implementation for Apple Silicon GPU acceleration."""

import warnings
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

        Parameters
        ----------
        array : Any, optional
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

        Returns
        -------
        list
            List containing the axes tuple.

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

        Raises
        ------
        ValueError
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
        """Run a lossless 2D complex64 segment on libnlse_metal, if opted in.

        ``NLSE_METAL_STEP=1`` opts in. Only one unbatched grid, lossless, with
        host scalars and no potential or a real one of the field's shape:
        everything else returns None and steps on MLX (spec.md, stage 4). So
        does a native failure, after a warning, once a process: the segment's
        field is only read, so MLX steps from it as if never offered.

        Parameters
        ----------
        segment : Segment
            The steps, and everything they read.

        Returns
        -------
        mx.array or None
            The propagated field, or None where MLX steps.
        """
        from ..kernels import metal_step

        if not metal_step.ENABLED or not metal_step.available():
            return None
        params = _native_params(segment)
        linear = () if params is None else segment.linear()
        if not linear or linear[0].factors is None:
            return None
        from . import metal_tuning

        ny, nx = segment.field.shape
        try:
            step = metal_tuning.tuned_step(ny, nx)
            with step.lock:
                _fill(step, segment, linear)
                step.run(params)
                return mx.array(step.field)  # a copy, made before the lock goes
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


def _native_params(segment: Segment) -> Any:
    """Return the native program of a segment it can run, or None.

    Parameters
    ----------
    segment : Segment
        What the solver offers.

    Returns
    -------
    metal_step.RunParams or None
        None where MLX steps the segment.
    """
    from ..kernels import metal_step
    from ..solvers.nlse import FUSED_TRANSFORM_AXES

    A, V = segment.field, segment.V_scaled
    alpha, g, isat = (
        _host_float(x) for x in (segment.alpha_half, segment.g, segment.Isat)
    )
    if g is None or isat is None or not isat > 0:
        return None
    eligible = (
        segment.n_steps > 0
        and segment.splitting == "lie"
        and segment.transform_axes == FUSED_TRANSFORM_AXES
        and A.ndim == 2
        and A.dtype == mx.complex64
        and alpha == 0.0
        and (
            V is None
            or (V.shape == A.shape and not mx.issubdtype(V.dtype, mx.complexfloating))
        )
    )
    if not eligible:
        return None
    half = segment.delta_z / 2 if segment.merged else 0.0
    return metal_step.run_params(
        segment.n_steps,
        after=(segment.delta_z,),
        open_dz=half,
        close_dz=-half,
        g=g,
        inv_isat=1 / isat,
        potential=metal_step.POTENTIAL_NONE if V is None else metal_step.POTENTIAL_REAL,
    )


def _fill(step: Any, segment: Segment, linear: tuple) -> None:
    """Copy a segment's field, potential and propagators into the context's buffers.

    Parameters
    ----------
    step : metal_step.MetalStep
        The grid's context, its lock held.
    segment : Segment
        What runs.
    linear : tuple of LinearStep
        From ``segment.linear()``.
    """
    ny, nx = segment.field.shape
    for j, sub in enumerate(linear):
        rows, columns = (np.array(f) for f in sub.factors)
        step.rows(j)[...] = rows if sub.unnorm_ifft else rows / (ny * nx)
        step.columns(j)[...] = columns
    step.field[...] = np.array(segment.field)
    if segment.V_scaled is not None:
        step.potential()[...] = np.array(segment.V_scaled)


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


def _host_float(value: Any) -> float | None:
    """Return a host number as a float, or None for an array or a device scalar."""
    if isinstance(value, mx.array | np.ndarray):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
