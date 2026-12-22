"""The linear step: the dispersion operator and the propagators built from it.

A mixin of the solver, as ``StepSize`` is: ``CNLSE``, ``GPE`` and ``NLSE_radial``
override the rates, the cache keys or a whole build, and everything else is shared.
"""

import contextlib
import functools
from collections import OrderedDict
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends.backend import Method

# How many propagators to keep. Building one costs one exponential on the
# device, so the cache stays small and bounded: an adaptive step asks for a
# new one every few steps.
PROPAGATOR_CACHE_SIZE = 8
# Entries _dispersion_cache keeps: operators, nonlocal responses and step-size
# grids, per dtype and field shape. A coupled nonlocal run with a complex V,
# cycling both widths, a batch of 3 and both methods, holds 11 (measured, CNLSE
# and DDGPE, every backend); 8 rebuilt them every out_field call.
DISPERSION_CACHE_SIZE = 16

# Largest departure of the dispersion operator from one term per axis, as a
# fraction of its largest element, at which the propagator is still built as a
# product of one factor per axis. NLSE's and GPE's sit at round-off, 1.8e-16 to
# 3.0e-16 measured at 256 to 4096 points; a cross term sits orders above.
SEPARABLE_RTOL = 1e-12
# Largest |factor| of the complex64 increment's separable form, 2^23 (float32's
# 1/eps): the blocked step's column pass sums NY spectra (each up to N |A|) times
# rows + offsets, < 3.4e38 while |A| < 1.5e17 at 4096^2. A mode losing more than
# 2^23 N a step has P = 0 to complex64 either way; one gaining it, a diverging run.
INCREMENT_FACTOR_BOUND = 1 / float(np.finfo(np.float32).eps)
# Points of the slabs the separability test reads at a time (16 MiB of
# complex128), so a volume's operator is never doubled in memory.
SEPARABLE_SLAB_POINTS = 1 << 20

# Transformed axes the nonlinear step is folded into the linear step at: 2D,
# the plans cuFFT links store callbacks into here, checked against in
# tests/backends/test_fft_propagator_fusion.py, and the CPU's blocked step.
# Also the only transform a propagator is offered as one factor per axis for.
FUSED_TRANSFORM_AXES = 2


def _increment_factors(first: np.ndarray, rest: np.ndarray, n_fft: int) -> tuple:
    """Return ``(rows, columns, offsets)`` of (P - 1)/N = (rows + offsets) columns.

    For P = exp(f + g), f along the first axis and g over the others:
    ``(expm1(f) + 1 - exp(-g)) exp(g) = exp(f + g) - 1``, each term small. NumPy's
    complex ``expm1`` is ``expm1(a) cos b - 2 sin^2(b / 2) + i exp(a) sin b`` for
    a + ib, without exp(z) - 1's cancellation near 0.

    Args:
        first (np.ndarray): f dz, along the first axis.
        rest (np.ndarray): g dz, over the others.
        n_fft (int): N the rows and offsets are divided by, 1 for none.

    Returns:
        tuple: ``(expm1(f) / N, exp(g), -expm1(-g) / N)``, complex128.
    """
    first, rest = (np.asarray(term, dtype=np.complex128) for term in (first, rest))
    return np.expm1(first) / n_fft, np.exp(rest), -np.expm1(-rest) / n_fft


class Propagator:
    """The linear half of a solver, mixed into NLSE and never instantiated alone."""

    # Set by the solver the mixin is mixed into; declared for the type checker.
    _last_axes: tuple
    _backend: Any
    NX: Any
    NY: Any
    k: float
    Kx: np.ndarray
    Kxx: np.ndarray
    Kyy: np.ndarray
    propagator: Any
    _eigenvalues: tuple[tuple, np.ndarray] | None
    _propagator_fft: Any
    _propagator_fft_origin: tuple | None
    _kept_twin: tuple | None
    _propagator_cache: OrderedDict[tuple, tuple]
    _dispersion_cache: OrderedDict[tuple, Any]
    _separable_cache: OrderedDict[tuple, Any]

    if TYPE_CHECKING:

        @property
        def _grid_shape(self) -> tuple: ...

    @staticmethod
    def _cached(
        cache: OrderedDict,
        key: tuple,
        build: Callable[..., Any],
        *args: Any,
        size: int = PROPAGATOR_CACHE_SIZE,
    ) -> Any:
        """Return ``cache[key]``, storing ``build(*args)`` there on a miss.

        Every cache of device arrays goes through here: past ``size`` entries
        the least recently used goes, so none grows with the steps, lengths or
        grids a solver has run.

        Args:
            cache (OrderedDict): The cache, oldest use first.
            key (tuple): What the entry was built for.
            build (Callable): Builds the entry from args.
            *args (Any): Arguments of build.
            size (int): Entries the cache keeps.

        Returns:
            Any: The entry.
        """
        if key in cache:
            cache.move_to_end(key)
        else:
            cache[key] = build(*args)
            while len(cache) > size:
                cache.popitem(last=False)
        return cache[key]

    def _dispersion_cached(
        self, key: tuple, build: Callable[..., Any], *args: Any
    ) -> Any:
        """Return `_cached` on ``_dispersion_cache``, of DISPERSION_CACHE_SIZE.

        Args:
            key (tuple): What the entry was built for.
            build (Callable): Builds the entry from args.
            *args (Any): Arguments of build.

        Returns:
            Any: The entry.
        """
        return self._cached(
            self._dispersion_cache, key, build, *args, size=DISPERSION_CACHE_SIZE
        )

    # The linear operator, and the propagator built from it. Subclasses override
    # _diffraction_rates or _axis_rates, and the keys; the caching is shared.
    def _diffraction_rates(self) -> tuple[float, ...]:
        """Return the factor of ``K^2`` in the linear phase rate.

        Returns:
            tuple[float, ...]: ``1 / (2 k)``, one per component.
        """
        return (0.5 / self.k,)

    def _axis_rates(self) -> tuple[tuple[np.ndarray, ...], ...]:
        """Return the linear phase rate as one term per axis of the grid.

        The operator is ``-1j`` times the outer sum of a component's terms. Each
        grid is read along its own axis. Subclasses with another dispersion
        override this or ``_diffraction_rates``.

        Returns:
            tuple[tuple[np.ndarray, ...], ...]: Per component, one 1D float64
                array per axis of the grid, in rad/m (GPE: rad/s).
        """
        # A line has no y axis to read.
        if len(self._last_axes) == 1:
            axes = (self.Kx,)
        else:
            axes = (
                self.Kyy.reshape(self.NY, -1)[:, 0],
                self.Kxx[0].reshape(self.NX, -1)[:, 0],
            )
        return tuple(
            tuple(rate * K**2 for K in axes) for rate in self._diffraction_rates()
        )

    def _dispersion_operator(self) -> np.ndarray:
        """Return the dispersion eigenvalues on the Fourier grid.

        The linear part of the right-hand side, as an array rather than one
        number, so the limiters can weight it by where the field actually has
        spectral weight.

        Returns:
            np.ndarray: The magnitude of ``_axis_rates`` summed over the Fourier
                grid, the faster component's where there are two.
        """
        grids = [
            functools.reduce(np.add.outer, [np.abs(rate) for rate in axes])
            for axes in self._axis_rates()
        ]
        return functools.reduce(np.maximum, grids)

    def _dispersion_eigenvalues(self) -> np.ndarray:
        """Return ``_dispersion_operator()``, built once per configuration.

        The energy rates read it (the step limiters do where a solver overrides
        ``_dispersion_operator``), and building it takes 4.8 ms at 2048x2048. A new
        ``_propagator_rk4_cache_key()`` replaces the grid kept.

        Returns:
            np.ndarray: The dispersion eigenvalues over the Fourier grid.
        """
        key = self._propagator_rk4_cache_key()
        if self._eigenvalues is None or self._eigenvalues[0] != key:
            self._eigenvalues = (key, self._dispersion_operator())
        return self._eigenvalues[1]

    def _max_dispersion_rate(self) -> float:
        """Return the largest dispersion eigenvalue in magnitude, cached.

        Returns:
            float: ``max |_dispersion_operator()|``.
        """
        key = (*self._propagator_rk4_cache_key(), "largest")
        return self._dispersion_cached(key, self._largest_rate)

    def _largest_rate(self) -> float:
        """Return what ``_max_dispersion_rate`` does, computed afresh.

        From the axis rates, or from the grid where ``_dispersion_operator`` is
        overridden.
        """
        if self._is_own("_dispersion_operator"):
            return float(
                max(
                    sum(np.abs(rate).max() for rate in axes)
                    for axes in self._axis_rates()
                )
            )
        else:
            return float(np.abs(self._dispersion_eigenvalues()).max())

    def _is_own(self, hook: str) -> bool:
        """Whether a hook is NLSE's own, not a subclass's or one set on the solver."""
        return getattr(getattr(self, hook), "__func__", None) is getattr(
            Propagator, hook
        )

    def _operator_key(self) -> tuple:
        """Return what the dispersion operator depends on: the grid and k.

        Both cache keys are built from it, so a solver whose operator reads
        more than this overrides it alone. It also holds for the operator's terms
        per axis, so an attribute read outside it (a loss of one's own) leaves a
        stale propagator for a new step too.

        Returns:
            tuple: ``(NX, NY, k)``.
        """
        return (self.NX, self.NY, float(self.k))

    def _propagator_cache_key(self, dtype: np.dtype, delta_z: float) -> tuple:
        """Return cache key for the split-step propagator."""
        return (*self._operator_key(), float(delta_z), np.dtype(dtype).str)

    def _propagator_rk4_cache_key(self) -> tuple:
        """Return cache key for the RK4 dispersion operator."""
        return (*self._operator_key(), Method.RK4)

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw dispersion operator for RK4 (no caching).

        Left at the width the grid gives it. ``_dispersion_on_device`` casts
        it to the field's, which is the one place that knows what the field
        is: computing it narrow and widening it afterwards would carry
        single-precision values in a double-precision array.
        """
        grids = [
            -1j * functools.reduce(np.add.outer, axes) for axes in self._axis_rates()
        ]
        return np.asarray(grids[0]) if len(grids) == 1 else np.array(grids)

    def _operator_on_grid(self) -> np.ndarray:
        """Return ``_compute_propagator_rk4()`` with the grid's extent on every axis.

        An override may return a row or a column, which the kernels, given one
        value per point of the field, cannot broadcast.

        Returns:
            np.ndarray: The operator, read-only: the axes before the grid's, then
                ``_grid_shape``.
        """
        operator = np.asarray(self._compute_propagator_rk4())
        lead = operator.shape[: -len(self._grid_shape)]
        return np.broadcast_to(operator, lead + self._grid_shape)

    def _build_propagator(self, dtype: np.dtype, delta_z: float) -> np.ndarray:
        """Build the linear propagation matrix with caching.

        Where the field steps by increment (``_steps_by_increment``: complex64)
        this is ``P - 1``, not P, and the step adds IFFT((P - 1) FFT(A)) to A. A
        subclass that overrides this has to return ``P - 1`` there too: P would be
        read as ``P - 1``, and the field come out about doubled.

        Args:
            dtype (np.dtype): Complex dtype of the field the propagator will multiply.
            delta_z (float):
                Step the propagator advances by. It is part of the cache key, so
                a run with a different step gets its own.

        Returns:
            np.ndarray: The propagator matrix: ``P - 1`` where the field steps
                by increment, else P.
        """
        cache_key = self._propagator_cache_key(dtype, delta_z)
        entry = self._cached(
            self._propagator_cache, cache_key, self._propagator_entry, dtype, delta_z
        )
        return entry[0]

    def _propagator_entry(self, dtype: np.dtype, delta_z: float) -> tuple:
        """Return a new propagator with what it was built for.

        So that ``_built_step`` can name the step of an array from its identity
        alone.

        Args:
            dtype (np.dtype): Complex dtype of the field the propagator will multiply.
            delta_z (float): Step the propagator advances by.

        Returns:
            tuple: ``(propagator, dtype, delta_z)``: ``P - 1`` where the field
                steps by increment (``_steps_by_increment``), else P.
        """
        if self._steps_by_increment(dtype):
            split = self._increment_planes(delta_z)
            if split is None:
                # On the host in complex128, rounded once: exp(z) - 1 at the field's
                # width would keep only the rounding of the 1 near K = 0.
                exponent = np.multiply(
                    self._operator_on_grid(), delta_z, dtype=np.complex128, order="C"
                )
                increment = np.expm1(exponent, out=exponent).astype(dtype)
                propagator = self._backend.from_numpy(increment)
            else:
                propagator = self._backend.increment_grid(*split, dtype)
            return propagator, np.dtype(dtype), delta_z
        else:
            operator = self._dispersion_on_device(dtype)
            propagator = self._backend.exp(operator * np.dtype(dtype).type(delta_z))
            return propagator, np.dtype(dtype), delta_z

    def _increment_planes(self, delta_z: float) -> tuple | None:
        """Return the factors of ``P - 1`` over delta_z, grid by grid.

        Args:
            delta_z (float): Step the propagator advances by.

        Returns:
            tuple or None: ``(lead, planes)`` as ``_dispersion_planes``, each plane
                the ``(rows, columns, offsets)`` of ``_increment_factors``; None
                without a split, or where a factor is not finite or is past
                INCREMENT_FACTOR_BOUND.
        """
        split = self._dispersion_planes()
        if split is None:
            return None
        lead, axes = split
        # What overflows here is declined below, and the grid is built whole.
        with np.errstate(over="ignore", invalid="ignore"):
            planes = tuple(
                _increment_factors(first * delta_z, rest * delta_z, 1)
                for first, rest in axes
            )
            bounded = all(
                np.abs(factor).max() <= INCREMENT_FACTOR_BOUND
                for plane in planes
                for factor in plane
            )
        return (lead, planes) if bounded else None

    def _steps_by_increment(self, dtype: np.dtype) -> bool:
        """Whether a field of dtype takes its linear step as A + IFFT((P - 1) FFT(A)).

        complex64 alone: its FFT round trip rounds the whole field, which the
        increment confines to the small term (docs/optimization-log.md).

        Args:
            dtype (np.dtype): Complex dtype of the field, as numpy's: a field's
                own (MLX's) through ``_field_dtype``.

        Returns:
            bool: True at complex64.
        """
        return dtype == np.complex64

    def _built_step(self, propagator: Any) -> tuple | None:
        """Return what ``_build_propagator`` built this very array for.

        By identity against the arrays it still holds, so an array assigned
        by hand, or one a subclass's override made of its own, has none.

        Args:
            propagator (Any): The array to look up.

        Returns:
            tuple or None:
                ``(dtype, delta_z, cache_key)``, the key being the solver's state
                at the build; None for an array it did not build.
        """
        for cache_key, (built, dtype, delta_z) in self._propagator_cache.items():
            if built is propagator:
                return dtype, delta_z, cache_key
        return None

    def _dispersion_planes(self) -> tuple | None:
        """Split each grid of the dispersion operator into one term per axis.

        Returns:
            tuple or None:
                ``(lead, planes)``: the operator's axes before the grid's (a
                coupled solver's components, else ``()``), and per grid
                ``(first, rest)``, complex128, with the grid equal to ``first``
                along its first axis plus ``rest`` over the others to within
                SEPARABLE_RTOL: ``rest`` is a row on a plane, an ``(x, t)`` plane
                on a volume. None for one axis, or where any grid has a cross term.
        """
        cache_key = (*self._propagator_rk4_cache_key(), "axes")
        return self._dispersion_cached(cache_key, self._split_dispersion)

    def _split_dispersion(self) -> tuple | None:
        """Return what ``_dispersion_planes`` does, computed afresh."""
        rank = len(self._last_axes)
        if rank < FUSED_TRANSFORM_AXES:
            return None
        if self._is_own("_compute_propagator_rk4"):
            # Summed from its axes, so there is no grid to build and check.
            rates = self._axis_rates()
            planes = tuple(
                (-1j * first, -1j * functools.reduce(np.add.outer, rest))
                for first, *rest in rates
            )
            return (() if len(rates) == 1 else (len(rates),)), planes
        operator = np.ascontiguousarray(self._operator_on_grid(), dtype=np.complex128)
        lead, grid = operator.shape[:-rank], operator.shape[-rank:]
        planes = tuple(map(self._split_operator, operator.reshape(-1, *grid)))
        return None if any(axes is None for axes in planes) else (lead, planes)

    def _dispersion_axes(self) -> tuple | None:
        """Return the one ``(first, rest)`` of ``_dispersion_planes``.

        Returns:
            tuple or None: None too for an operator of more axes than the
                solver's grid (a coupled solver's components).
        """
        split = self._dispersion_planes()
        return None if split is None or split[0] else split[1][0]

    @classmethod
    def _split_operator(cls, operator: np.ndarray) -> tuple | None:
        """Split one operator into a term along its first axis and one over the rest.

        Args:
            operator (np.ndarray): C-contiguous complex128 grid of 2 or more axes.

        Returns:
            tuple or None: ``(first, rest)`` as ``_dispersion_planes`` documents
                them; None past SEPARABLE_RTOL.
        """
        # Copied, or the cache would keep the whole grid alive through a view.
        rest = operator[0].copy()
        first = operator[(slice(None),) + (0,) * (operator.ndim - 1)]
        first = first - operator.flat[0]
        residual, largest = cls._separable_residual(operator, first, rest)
        return (first, rest) if residual <= SEPARABLE_RTOL * largest else None

    @classmethod
    def _separable_residual(
        cls, operator: np.ndarray, first: np.ndarray, rest: np.ndarray
    ) -> tuple[float, float]:
        """Return ``max |operator - first - rest|`` and ``max |operator|``.

        By slabs along the first axis, so no second grid is allocated.

        Args:
            operator (np.ndarray): C-contiguous complex128 grid.
            first (np.ndarray): One value per point of the first axis.
            rest (np.ndarray): A slab of ``operator`` over the other axes.

        Returns:
            tuple of float: The residual's and the operator's largest modulus.
        """
        rows = max(1, SEPARABLE_SLAB_POINTS // rest.size)
        scratch = np.empty((rows, *rest.shape), np.complex128)
        residual = largest = 0.0
        for start in range(0, len(operator), rows):
            slab = operator[start : start + rows]
            part = scratch[: len(slab)]
            largest = max(largest, cls._largest_modulus(slab, part))
            np.subtract(slab, rest, out=part)
            part -= first[start : start + rows].reshape(-1, *(1,) * rest.ndim)
            residual = max(residual, cls._largest_modulus(part, part))
        return residual, largest

    @staticmethod
    def _largest_modulus(values: np.ndarray, scratch: np.ndarray) -> float:
        """Return ``max |values|`` without allocating a grid.

        Squares the real and imaginary parts into ``scratch`` and sums them in
        place there, so ``scratch`` is overwritten; it may be ``values``.

        Args:
            values (np.ndarray): C-contiguous complex128 grid.
            scratch (np.ndarray): C-contiguous complex128 grid of the same shape.

        Returns:
            float: The largest modulus.
        """
        parts = scratch.view(np.float64)
        np.square(values.view(np.float64), out=parts)
        np.add(parts[..., 0::2], parts[..., 1::2], out=parts[..., 0::2])
        return float(np.sqrt(parts[..., 0::2].max()))

    def _separable_propagator(
        self, dtype: np.dtype, delta_z: float, rows: int, unnorm_ifft: bool
    ) -> tuple | None:
        """Return the propagator as one factor per axis, on the device.

        The product of the two is the propagator, divided by the transform
        size where it stands for ``_propagator_fft``. Where the field steps by
        increment, three: ``(rows + offsets[x]) columns[x]`` is ``P - 1``, so
        divided. Each is computed in complex128 and rounded once, to the field's
        width.

        Args:
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            rows (int): Length of the row factor: the field's rows over the whole of a
                batch for a kernel indexing them flat, one grid's for one that
                broadcasts them.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None:
                ``(rows, columns)`` factors, ``(rows, columns, offsets)`` where
                the field steps by increment, or None where the dispersion has a
                cross term or a factor past its bound (``_separable_factors``).
        """
        axes = self._dispersion_axes()
        if axes is None:
            return None
        cache_key = (*self._propagator_cache_key(dtype, delta_z), rows, unnorm_ifft)
        return self._cached(
            self._separable_cache,
            cache_key,
            self._separable_factors,
            axes,
            dtype,
            delta_z,
            rows,
            unnorm_ifft,
        )

    def _separable_factors(
        self, axes: tuple, dtype: np.dtype, delta_z: float, rows: int, unnorm_ifft: bool
    ) -> tuple | None:
        """Return ``_separable_propagator``'s factors, built from the axes' terms.

        None where a factor is not finite at the field's width, or is past
        INCREMENT_FACTOR_BOUND where the field steps by increment, though their
        product may not be: the offsets ``-expm1(-g dz) / N`` grow as exp(-g dz)
        where ``P - 1`` is -1, and the column pass multiplies spectra by them.
        The step then takes the grid.

        Args:
            axes (tuple): ``_dispersion_axes``, not None.
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            rows (int): Length of the row factor.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None: ``(rows, columns)`` factors, or ``(rows, columns,
                offsets)`` where the field steps by increment, on the device;
                None where one is not finite or past its bound.
        """
        first, rest = axes
        # Dividing by 1 is exact, so the plain factors are the bare exponentials.
        n_fft = first.size * rest.size if unnorm_ifft else 1
        # What overflows here is declined below, and the step takes the grid.
        with np.errstate(over="ignore", invalid="ignore"):
            if self._steps_by_increment(dtype):
                along_y, along_x, offsets = _increment_factors(
                    first * delta_z, rest * delta_z, n_fft
                )
                factors = (np.tile(along_y, rows // first.size), along_x, offsets)
                bound = INCREMENT_FACTOR_BOUND
            else:
                factors = (
                    np.tile(np.exp(first * delta_z) / n_fft, rows // first.size),
                    np.exp(rest * delta_z),
                )
                bound = np.finfo(dtype).max  # finite: complex128's factors as main's
            narrow = [factor.astype(dtype) for factor in factors]
            # NaN and inf compare False, so are declined too.
            if not all(np.abs(factor).max() <= bound for factor in narrow):
                return None
        return tuple(self._backend.from_numpy(factor) for factor in narrow)

    def _dispersion_on_device(self, dtype: np.dtype) -> Any:
        """Return the dispersion operator, where the backend can use it.

        Built on the host once per grid and precision and sent to the backend,
        then left alone: the host copy is a temporary rather than a second
        full grid kept for the life of the solver. RK4 steps with it, and the
        split-step propagators are its exponentials, less 1 where the field
        steps by increment (``_steps_by_increment``).

        Args:
            dtype (np.dtype):
                Complex dtype of the field the operator will multiply. The GPU
                kernels choose their precision from the field and index the
                operator with the same flat id, so an operator of the other
                width is read as the wrong type and comes back NaN. It is part
                of the cache key for the same reason.

        Returns:
            Any: The operator, at the field's precision, on the backend.
        """
        key = (*self._propagator_rk4_cache_key(), np.dtype(dtype).str)
        return self._dispersion_cached(key, self._dispersion_sent, dtype)

    def _dispersion_sent(self, dtype: np.dtype) -> Any:
        """Build the dispersion operator on the host and send it, at dtype."""
        return self._backend.from_numpy(
            self._operator_on_grid().astype(dtype, order="C")
        )

    def _fused_propagator(self, propagator: Any) -> tuple:
        """Return the propagator a kernel should use, and whether it carries 1/N.

        The two answers have to agree. ``_update_propagator_fft`` builds a
        pre-normalized twin where the backend can skip the inverse
        transform's 1/N, and a kernel handed that twin must be told to skip
        it: a mismatch divides the field by N twice or not at all, and shows
        only as a field of the wrong amplitude.

        Args:
            propagator (Any):
                The plain propagator, used when there is no pre-normalized twin.

        Returns:
            tuple: ``(propagator, unnorm_ifft)`` -- what to pass, and what to pass
                it as.
        """
        prop_fft = self._propagator_fft
        if prop_fft is None:
            return propagator, False
        return prop_fft, True

    def _update_propagator_fft(self) -> None:
        """Derive the pre-normalized propagator used by fused linear steps.

        Absorbs the 1/N of the inverse FFT into the propagator so that
        ``linear_step`` can skip a separate normalization multiply. Every
        backend with ``supports_unnormalized_ifft`` (CPU, CUPY, CL) exposes an
        unnormalized IFFT.

        Must be called whenever ``self.propagator`` changes, otherwise the
        fused kernels keep using a propagator derived from the previous one.
        Records the twin's origin where ``_build_propagator`` built the
        propagator, which is what ``_propagator_factors`` offers from.
        A propagator with an origin is replaced, never edited in place.
        """
        if self._backend.supports_unnormalized_ifft and self.propagator is not None:
            kept = self._kept_twin
            # No origin: not from the cache, so the buffer may have been refilled.
            if kept is None or kept[0] is not self.propagator or kept[2] is None:
                kept = self._kept_twin = self._normalized_twin(self.propagator)
            _, self._propagator_fft, self._propagator_fft_origin = kept
        else:
            self._propagator_fft = None
            self._propagator_fft_origin = None

    def _normalized_twin(self, propagator: Any) -> tuple:
        """Return propagator with its pre-normalized twin and the twin's origin.

        Args:
            propagator (Any): The propagator on the backend.

        Returns:
            tuple: ``(propagator, twin, origin)``, origin None where
                ``_build_propagator`` did not build the propagator.
        """
        N_fft = 1
        for ax in self._last_axes:
            N_fft *= propagator.shape[ax]
        inv_N = (
            np.float32(1.0 / N_fft)
            if propagator.dtype == np.complex64
            else np.float64(1.0 / N_fft)
        )
        twin = propagator * inv_N
        built = self._built_step(propagator)
        return propagator, twin, None if built is None else (twin, *built)

    def _propagator_factors(
        self, propagator: Any, unnorm_ifft: bool, rows: int
    ) -> tuple | None:
        """Return the propagator a kernel is handed as one factor per axis, if known.

        The twin only while it is the one ``_update_propagator_fft`` recorded
        an origin for, the plain propagator only while it is an array
        ``_build_propagator`` built, and either only while the solver's cache
        key for it is unchanged. Anything else gets None and the kernel reads
        the full array.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.
            rows (int): Length of the row factor, as ``_separable_propagator`` takes it.

        Returns:
            tuple or None: The factors ``_separable_propagator`` returns, or None.
        """
        built = self._factored_step(propagator, unnorm_ifft)
        if built is None:
            return None
        else:
            return self._separable_propagator(*built, rows, unnorm_ifft)

    def _plane_factors(self, propagator: Any, unnorm_ifft: bool) -> tuple | None:
        """Return each plane of the propagator as one factor per axis, if known.

        ``_propagator_factors`` plane by plane, over the propagator's axes before
        the 2D grid's: a coupled solver's components, a batched operator's
        members. Known as ``_propagator_factors`` knows them.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.

        Returns:
            tuple or None: Per plane, in the order of
                ``propagator.reshape(-1, NY, NX)``, the factors
                ``_separable_propagator`` returns for one grid; None where any
                plane has none.
        """
        built = self._factored_step(propagator, unnorm_ifft)
        split = None if built is None else self._dispersion_planes()
        if (
            built is None
            or split is None
            or len(self._last_axes) != FUSED_TRANSFORM_AXES
        ):
            return None
        else:
            _, planes = split
            cache_key = (*self._propagator_cache_key(*built), "planes", unnorm_ifft)
            return self._cached(
                self._separable_cache,
                cache_key,
                self._planes_factors,
                planes,
                *built,
                unnorm_ifft,
            )

    def _planes_factors(
        self, planes: tuple, dtype: np.dtype, delta_z: float, unnorm_ifft: bool
    ) -> tuple | None:
        """Return ``_plane_factors``'s factors, built from each plane's axes' terms.

        Args:
            planes (tuple): ``_dispersion_planes``'s planes.
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None: One ``_separable_factors`` per plane; None where any is.
        """
        factors = tuple(
            self._separable_factors(axes, dtype, delta_z, axes[0].size, unnorm_ifft)
            for axes in planes
        )
        return None if any(plane is None for plane in factors) else factors

    def _factored_step(self, propagator: Any, unnorm_ifft: bool) -> tuple | None:
        """Return the step a propagator was built for, while the solver still has it.

        The twin only while it is the one ``_update_propagator_fft`` recorded
        an origin for, the plain propagator only while it is an array
        ``_build_propagator`` built, and either only while the solver's cache
        key for it is unchanged.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.

        Returns:
            tuple or None: ``(dtype, delta_z)``; None for an array the solver did
                not build, or built for another state.
        """
        origin = self._propagator_fft_origin
        if not unnorm_ifft:
            built = self._built_step(propagator)
        elif origin is not None and origin[0] is propagator:
            built = origin[1:]
        else:
            built = None
        if built is None:
            return None
        dtype, delta_z, cache_key = built
        # The factors are computed from the solver as it is now: a k or a grid
        # changed since the build would give those of another propagator.
        if self._propagator_cache_key(dtype, delta_z) != cache_key:
            return None
        else:
            return dtype, delta_z

    def _linear_state(self) -> tuple:
        """Return what the linear step reads off the solver, to restore later.

        A step on a propagator of its own swaps all three and puts them back
        as one, so the twin's origin cannot describe another twin.

        Returns:
            tuple: ``(propagator, _propagator_fft, _propagator_fft_origin)``.
        """
        return (self.propagator, self._propagator_fft, self._propagator_fft_origin)

    def _restore_linear_state(self, state: tuple) -> None:
        """Put back what ``_linear_state`` returned.

        Args:
            state (tuple): ``(propagator, _propagator_fft, _propagator_fft_origin)``.
        """
        self.propagator, self._propagator_fft, self._propagator_fft_origin = state

    @contextlib.contextmanager
    def _linear_state_kept(self) -> Generator[None, None, None]:
        """Put the linear state back on leaving the block, however it exits.

        For a step on a propagator of its own, swapped in inside the block:
        the solver goes on describing the run, not the step.

        Yields:
            None: The block runs with whatever linear state it sets.
        """
        saved = self._linear_state()
        # The run's twin too: a swapped-in step's would evict it from the next run.
        kept_twin = self._kept_twin
        try:
            yield
        finally:
            self._restore_linear_state(saved)
            self._kept_twin = kept_twin

    @contextlib.contextmanager
    def _trial_state_kept(self) -> Generator[None, None, None]:
        """Keep the run's state from a trial step taken inside the block.

        The linear state, as `_linear_state_kept`; a subclass whose step
        changes more of the solver keeps that too.

        Yields:
            None: The block runs its trial steps.
        """
        with self._linear_state_kept():
            yield
