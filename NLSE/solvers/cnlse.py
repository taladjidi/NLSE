import functools
import math
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
from scipy.constants import c, epsilon_0

from ..backends.backend import Coupling, LinearStep, Splitting
from ..kernels import moments, pair_peak
from ..kernels.batching import scalar_value
from ..kernels.templating import RabiPlacement, Rk4StageMode
from ..utils import __BACKEND__
from .chi_run import CHI_WAVELENGTH_RTOL
from .nlse import (
    MM_PER_M,
    NLSE,
    PHASE_STYLE,
    WAVENUMBER_LABEL,
    XY_MM_LABELS,
    check_saturation,
    one_number,
    panels,
    per_member,
    plot_panel,
    show_if_possible,
)
from .propagator import StepPropagator
from .step_size import (
    AMPLIFYING_POTENTIALS,
    COMPONENT_ABSORPTIONS,
    COMPONENT_POTENTIALS,
    PAIR_MEDIUM,
    _loss_rate,
)
from .units import Unit, in_units

# Fields a coupled run carries, on the axis before the grid's.
COMPONENTS = 2

# The methods a coupled native segment takes the place of, as nlse.py's
# NATIVE_BYPASSED and RK4_BYPASSED are NLSE's: CNLSE's split and RK4 steps.
COUPLED_BYPASSED = (
    "_split_step",
    "split_step_yoshida",
    "_yoshida_propagators",
    "_apply_nl_prop_c",
    "_interacted_components",
    "_nonlinear_step",
    "_open_strang_bracket",
    "_close_strang_bracket",
    "_rabi_rotation",
    "_compute_A_sq_components",
    "_apply_linear_step",
    "_blocked_linear_step",
)
COUPLED_RK4_BYPASSED = (
    "split_step_RK4",
    "_split_step_RK4_fused",
    "_RK4_fused_stage",
    "_RK4_rhs",
    "_add_rabi_slope",
    "_apply_dispersion",
)


class CNLSE(NLSE):
    """A class to solve the coupled NLSE."""

    BATCHABLE_PARAMETERS: ClassVar[tuple] = (
        *NLSE.BATCHABLE_PARAMETERS,
        "n12",
        "n21",
        "n22",
        "alpha2",
        "I_sat2",
        "omega",
    )
    _SET_UP_PARAMETERS: ClassVar[tuple] = (*NLSE._SET_UP_PARAMETERS, "power2")
    _gpu_param_attrs = (*NLSE._gpu_param_attrs, "n22", "n12", "n21")
    # The second component's potential; None until a run scales it.
    _V2_scaled: Any = None
    # Its k / 2, as NLSE's _k_half: a run's step constant.
    _k2_half: Any = None
    _run_state_attrs = (*NLSE._run_state_attrs, "_V2_scaled")
    # The plot's axes, for a window in metres: what X is times, and their labels.
    _plot_length_scale = MM_PER_M
    _plot_length_labels = XY_MM_LABELS
    _potential_attrs = (*NLSE._potential_attrs, "V2")
    # Both intra- and inter-component couplings switch off past the medium.
    _medium_attrs = (*NLSE._medium_attrs, "n12", "n21", "n22", "alpha2", "I_sat2")
    _MEDIUM_SLOTS = (*NLSE._MEDIUM_SLOTS, "alpha2", "n12", "n21", "n22", "I_sat2")
    _LOSS_SLOTS = (*NLSE._LOSS_SLOTS, "alpha2")
    _SATURATION_SLOTS = (*NLSE._SATURATION_SLOTS, "I_sat2")
    # The second component's own slot for each first-component one: a grid per
    # component is one grid in each.
    _COMPONENT_TWINS: ClassVar[dict] = {
        "n2": "n22",
        "alpha": "alpha2",
        "I_sat": "I_sat2",
        "V": "V2",
    }
    _MEDIUM_CONSTANTS = (
        "_alpha_half",
        "_alpha2_half",
        "_g11",
        "_g12",
        "_g21",
        "_g22",
        "_Isat_conv",
        "_Isat_conv2",
    )
    # The second component's loss bounds the step as the first one's does.
    _loss_constants = (*NLSE._loss_constants, "_alpha2_half")
    _component_axes = 1
    # The second component's, which start as the first one's.
    _attribute_parameters = (
        "n21",
        "n22",
        "alpha2",
        "k2",
        "power2",
        "I_sat2",
        "V2",
    )

    # The cross index, and the Rabi coupling per unit length.
    UNITS: ClassVar[dict[str, Unit]] = {
        **NLSE.UNITS,
        "n12": "m**2/W",
        "omega": "rad/m",
    }

    @in_units
    def __init__(
        self,
        *,
        alpha: float,
        power: float,
        window: float,
        n2: float,
        n12: float,
        V: np.ndarray | None,
        L: float,
        NX: int = 1024,
        NY: int = 1024,
        Isat: float = np.inf,
        nl_length: float = 0,
        wvl: float = 780e-9,
        omega: float | None = None,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the class with all the relevant physical parameters.

        Each argument `UNITS` names also takes a pint quantity, as in `NLSE`.

        Args:
            alpha (float):
                Intensity loss of each component in 1/m, as in `NLSE`; `alpha2`
                sets the second component's afterwards.
            power (float):
                Optical power of each component in W; `power2` sets the second
                component's afterwards.
            window (float): Computational window in m.
            n2 (float): Non linear index of the 1st component in m^2/W.
            n12 (float):
                Cross nonlinear index in m^2/W: the index component 2 writes on
                component 1, and the one component 1 writes on component 2 as
                well until `n21` is set: the second equation's cross index in
                m^2/W, set afterwards, None following `n12`.
            V (np.ndarray):
                Potential, dimensionless as in `NLSE`: twice the local change of
                the refractive index. `V2`, set afterwards or by
                `set_medium(V, V2)`, is the second component's, None following
                `V`.
            L (float): Length of the cell in m.
            NX (int, optional): Number of points along x. Defaults to 1024.
            NY (int, optional): Number of points along y. Defaults to 1024.
            Isat (float, optional):
                Saturation intensity in W/m^2, assumed to be the same
                for both components; positive. Defaults to infinity, none.
            nl_length (float): Non-local length in m, of a diffusive non-locality: the
                interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 K^2) in Fourier space. 0 is local.
            wvl (float, optional): Wavelength in m. Defaults to 780 nm.
            omega (float, optional):
                Rabi coupling in rad/m, a rate along the propagation axis, so a
                quantity in Hz, a rate in time, is refused with
                `pint.DimensionalityError`. Defaults to None.
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL" or "MLX". Defaults to the backend
                NLSE picked when it was imported.

        """
        super().__init__(
            alpha=alpha,
            power=power,
            window=window,
            n2=n2,
            V=V,
            L=L,
            NX=NX,
            NY=NY,
            Isat=Isat,
            nl_length=nl_length,
            wvl=wvl,
            backend=backend,
        )
        self.I_sat2 = self.I_sat
        self.n12 = n12
        # The second equation's cross index: None follows n12.
        self.n21: Any = None
        # initialize intra component 2 interaction parameter
        # to be the same as intra component 1
        self.n22 = self.n2
        # Rabi coupling
        self.omega = omega
        # same for the losses, this is to leave separate attributes so
        # the the user can chose whether or not to unbalence the rates
        self.alpha2 = self.alpha
        # Second wavenumber: None follows k until k2 is assigned.
        self._k2: float | None = None
        # The second component's potential: None for V, which both then see.
        self.V2: Any = None
        # powers
        self.power2 = self.power

    def to_dict(self) -> dict[str, Any]:
        """Return the arguments that rebuild this solver, as `NLSE.to_dict`.

        Returns:
            dict: Argument or attribute name to value. ``k2`` is in it only once
                assigned: until then it follows ``k``, as the rebuilt one will.
        """
        parameters = super().to_dict()
        if self._k2 is None:
            del parameters["k2"]
        return parameters

    @property
    def k2(self) -> float:
        """Return the second component's wavenumber in rad/m, ``k`` until set."""
        return self.k if self._k2 is None else self._k2

    @k2.setter
    def k2(self, value: float) -> None:
        """Set the second component's wavenumber in rad/m, apart from ``k``."""
        self._k2 = one_number(value, WAVENUMBER_LABEL)

    @property
    def omega(self) -> Any:
        """Return the Rabi coupling in rad/m, None without one."""
        return self._omega

    @omega.setter
    def omega(self, value: Any) -> None:
        """Set the Rabi coupling in rad/m; a run's next step applies the new one."""
        self._omega = value
        if self._in_run():
            self._media_set += 1
            if not self._backend.broadcasts_parameters_natively:
                # At once: a callback after this one may take a step with it.
                self._bring_to_host(("_omega",), grids=True)

    @property
    def _n21(self) -> Any:
        """Return the second equation's cross index in m^2/W.

        It is ``n21``, or ``n12`` until it is set.
        """
        return self.n12 if self.n21 is None else self.n21

    @property
    def I_sat2(self) -> Any:
        """Return the second component's saturation intensity in W/m^2."""
        return self._I_sat2

    @I_sat2.setter
    def I_sat2(self, value: Any) -> None:
        """Set the second component's saturation intensity in W/m^2, as ``I_sat``.

        Raises:
            ValueError: If a value is not positive (``check_saturation``).
        """
        check_saturation(self._as_host_array(value), "Isat2")
        self._I_sat2 = value

    def _norm_target(self, integral_ndim: int) -> np.ndarray:
        """Return each component's power, along the integral's last axis.

        Args:
            integral_ndim (int): How many axes the field's integral has: the
                batch's and the components'.

        Returns:
            np.ndarray: ``power`` and ``power2``, one pair per member.
        """
        inner_ndim = len(self._last_axes) + 1  # the grid's axes and the components'
        powers = [
            per_member(power, integral_ndim - 1, inner_ndim)
            for power in (self.power, self.power2)
        ]
        return np.stack(np.broadcast_arrays(*powers), axis=-1)

    def _operator_key(self) -> tuple:
        """Return what the coupled dispersion operator depends on, k2 too."""
        return (*super()._operator_key(), float(self.k2))

    def _diffraction_rates(self) -> tuple[float, ...]:
        """Return ``1 / (2 k)`` of each component."""
        return (0.5 / self.k, 0.5 / self.k2)

    def _real_space_rates(self, A: np.ndarray) -> dict[str, float]:
        """Return the real-space phase rates for the coupled system.

        Each component carries its own potential and its own pair of
        couplings, so both are evaluated and the more restrictive one sets
        the step. The intensities are means weighted by each component's own
        density, over the batch, matching how the base class forms its rates:
        one pass of the moments per component (``SATURATED`` without a
        saturation is ``sum w^2``), with ``FIRST`` weighted by that
        component's own ``|Re V|`` and ``SECOND`` by its own ``|Im V|``; the
        loss rate is the larger component's.
        """
        A = self._broadcast_to_run_batch(self._on_backend(A))
        real_dtype = self._real_dtype(self._field_dtype(A))
        member_rows = self._component_rows(A, real_dtype)
        rows = member_rows.sum(axis=0)
        totals = rows[:, moments.SUM]
        if not np.any(totals > 0):
            return super()._real_space_rates(A)
        loss = np.max(
            _loss_rate(self._peak_loss_half(), rows[:, moments.SECOND], totals)
        )
        means = np.divide(
            rows, totals[:, None], out=np.zeros_like(rows), where=totals[:, None] > 0
        )
        present = [V is not None for V in (self._V_scaled, self._V2_scaled)]
        potential = max(
            (means[c, moments.FIRST] for c in range(COMPONENTS) if present[c]),
            default=0.0,
        )
        # Batched runs carry one value per simulation; reduce with max so the
        # step satisfies the fastest component of the fastest simulation.
        interaction = np.max(
            self._interaction_rates(
                means[0, moments.SATURATED], means[1, moments.SATURATED]
            )
        )
        batch = A.shape[: A.ndim - self._field_ndim]
        return {
            "potential": float(potential),
            "interaction": float(interaction),
            "loss": float(loss),
            "peak": self._corner_rate(member_rows[:, :, moments.PEAK], batch),
        }

    def _corner_rate(self, peaks: np.ndarray, batch: tuple) -> float:
        """Return the fastest interaction rate at the components' peak intensities.

        The rate is a ratio of linear functions of each intensity, so over
        ``0 <= I_i <= peak_i`` it is largest at a corner. An upper bound where
        the two peaks are in different places.

        Args:
            peaks (np.ndarray): ``(members, COMPONENTS)`` largest ``|A|^2``.
            batch (tuple): The field's batch axes.

        Returns:
            float: The largest rate over the batch.
        """
        shape = (*batch, *(1,) * len(self._last_axes))
        I1, I2 = (peaks[:, c].reshape(shape) for c in range(COMPONENTS))
        corners = ((I1, I2), (I1, 0), (0, I2))
        return float(max(np.max(self._interaction_rates(*pair)) for pair in corners))

    def _component_rows(self, A: np.ndarray, real_dtype: Any) -> np.ndarray:
        """Return the moments of each component of each simulation.

        Args:
            A (np.ndarray): The field on the backend.
            real_dtype (Any): Float width of the weight grids.

        Returns:
            np.ndarray: ``(members, COMPONENTS, MOMENTS)``, ``FIRST`` weighted by
                the component's ``|Re V|`` and ``SECOND`` by its ``|Im V|``.
        """
        grids = [
            self._grid_on_device(
                name,
                functools.partial(self._component_potentials, real_dtype, part),
                real_dtype,
                A.shape,
            )
            for name, part in (
                (COMPONENT_POTENTIALS, np.real),
                (COMPONENT_ABSORPTIONS, np.imag),
            )
        ]
        members = math.prod(A.shape[: A.ndim - len(self._last_axes)])
        rows = self._backend.kernels.intensity_moments(
            A, members, first=grids[0], second=grids[1]
        )
        return rows.reshape(-1, COMPONENTS, moments.MOMENTS)

    def _component_potentials(
        self,
        real_dtype: Any,
        part: Callable[[np.ndarray], np.ndarray],
    ) -> Any:
        """Return each component's ``|part(V)|``, stacked on the component axis.

        Component i sees the potential scaled by its own k; one without a
        potential weighs 0.

        Args:
            real_dtype (Any): Float width of a grid stacked on the device.
            part (Callable): ``np.real`` or ``np.imag``, the part weighed.

        Returns:
            Any: The grid, on the device where both potentials are there and of
                one shape, else on the host, or None where neither component has
                a potential, or, for ``np.imag``, where neither is complex.
        """
        V1, V2 = self._V_scaled, self._V2_scaled
        if V1 is None and V2 is None:
            return None
        if part is np.imag and not any(np.iscomplexobj(V) for V in (V1, V2)):
            return None
        rank = len(self._last_axes)
        if (
            self._backend.is_device_backend
            and np.shape(V1) == np.shape(V2)
            and np.shape(V1)[-rank:] == self._grid_shape
        ):
            return self._stacked_on_device(real_dtype, (V1, V2), part)
        V1, V2 = self._as_host_array(V1), self._as_host_array(V2)
        magnitudes = [np.abs(part(V)) if V is not None else 0.0 for V in (V1, V2)]
        return np.stack(np.broadcast_arrays(*magnitudes), axis=-rank - 1)

    def _stacked_on_device(
        self,
        real_dtype: Any,
        pair: tuple,
        part: Callable[[Any], Any],
    ) -> Any:
        """Return both components' ``|part(V)|``, stacked, without the host.

        Args:
            real_dtype (Any): Float width of the grid.
            pair (tuple): The two scaled potentials, on the device, of one
                shape, ``(*batch, *grid)``.
            part (Callable): ``np.real`` or ``np.imag``, the part weighed.

        Returns:
            Any: The grid, on the device.
        """
        rank = len(self._last_axes)
        held = np.shape(pair[0])[:-rank]
        grid = self._backend.allocate_field(
            (*held, COMPONENTS, *self._grid_shape), real_dtype
        )
        for component, V in enumerate(pair):
            magnitude = self._backend.cast(abs(part(V)), real_dtype)
            self._backend.put_component(grid, component, rank, magnitude)
        return grid

    def _interaction_rates(self, I1: Any, I2: Any) -> Any:
        """Return the faster interaction rate of the two components, point by point.

        Component i turns at ``(|g_ii| I_i + |g_ij| I_j) sat``, with one
        saturation ``1 / (1 + I1/Isat1 + I2/Isat2)`` for both, as the coupled
        kernels apply it.

        Args:
            I1 (float or np.ndarray): First component's ``|A|^2``.
            I2 (float or np.ndarray): Second component's ``|A|^2``.

        Returns:
            Any: The larger of the two rates, where I1 and I2 are, for each
                simulation.
        """
        g11, g12, g21, g22 = (
            np.abs(self._as_host_array(self._constant(name)))
            for name in ("_g11", "_g12", "_g21", "_g22")
        )
        Isat1 = self._as_host_array(self._constant("_Isat_conv"))
        Isat2 = self._as_host_array(self._constant("_Isat_conv2"))
        sat = 1 / (1 + I1 / Isat1 + I2 / Isat2)
        return np.maximum(g11 * I1 + g12 * I2, g22 * I2 + g21 * I1) * sat

    def _rabi_rate(self) -> float:
        """Return the largest ``|omega|`` of the batch, 0 without a coupling.

        Returns:
            float: Radians per unit of the propagation axis.
        """
        if self.omega is None:
            return 0.0
        omega = self._as_host_array(self._per_component(self.omega))
        return float(np.max(np.abs(omega)))

    def _density_is_pumped(self, *, backward: bool = False) -> bool:
        """Also count the gain of the second component's potential.

        Args:
            backward (bool): The run takes negative steps, where loss is gain.

        Returns:
            bool: True where the density can grow after the step is settled.
        """
        return super()._density_is_pumped(
            backward=backward
        ) or self._potential_amplifies(
            AMPLIFYING_POTENTIALS[1], self._V2_scaled, backward
        )

    def _local_linear_peaks(self) -> Any:
        """Return each simulation's fastest point-by-point linear rate.

        Each component sees the potential scaled by its own k, and the faster
        of the two counts. The Rabi coupling turns one component into the
        other at ``omega / 2``, on top of either potential.
        """
        rate = super()._local_linear_peaks()
        if self._V2_scaled is not None:
            rate = np.maximum(rate, self._member_peak(self._V2_scaled))
        if self.omega is not None:
            omega = np.abs(self._as_host_array(self._per_component(self.omega)))
            rate = rate + self._member_max(omega) / 2
        return rate

    def _interaction_peaks(self, A: np.ndarray) -> Any:
        """Return each simulation's fastest interaction rate of either component.

        ``_interaction_rates`` point by point, where the field is: the two
        intensities peak in different places and the coupled rate need not
        grow with either, so it does not peak where they do.
        """
        A = self._broadcast_to_run_batch(self._on_backend(A))
        if self._in_run():
            key = (A.shape, np.dtype(self._field_dtype(A)).str, PAIR_MEDIUM)
            terms = self._dispersion_cached(key, self._pair_terms, A)
        else:
            terms = self._pair_terms(A)
        peaks = self._backend.kernels.pair_peak(A, terms)
        return peaks.reshape(terms.batch)

    def _peak_and_rates(self, A: np.ndarray) -> tuple[float, dict[str, float]]:
        """Return both reduced apart: the pair's peak is not at its intensity's."""
        return self._max_interaction_rate(A), self._real_space_rates(A)

    def _pair_terms(self, A: np.ndarray) -> pair_peak.PairTerms:
        """Return the coupled medium as ``pair_peak`` reads it.

        Args:
            A (np.ndarray): The field on the backend.

        Returns:
            pair_peak.PairTerms: On a device at the field's width, else in float64.
        """
        rank = len(self._last_axes)
        # All but the two losses, in the order pair_peak takes them.
        constants = [
            self._as_host_array(self._constant(name))
            for name in self._MEDIUM_CONSTANTS[-pair_peak.TERMS :]
        ]
        couplings = [np.abs(g) for g in constants[: pair_peak.COUPLINGS]]
        terms = pair_peak.host_terms(
            couplings + constants[pair_peak.COUPLINGS :],
            A.shape[: A.ndim - self._field_ndim],
            A.shape[A.ndim - rank :],
        )
        if not self._backend.is_device_backend:
            return terms
        real_dtype = self._real_dtype(self._field_dtype(A))
        sent = self._backend.from_numpy(terms.values.astype(real_dtype))
        return terms._replace(values=sent)

    def _nonlocal_response(self) -> np.ndarray:
        """Return the response for both components, laid out as the propagator."""
        response = super()._nonlocal_response()
        return np.array([response, response])

    def _step_constants(self) -> dict[str, Any]:
        """Add the second component's constants to NLSE's."""
        base = super()._step_constants()
        return {
            **base,
            # The intra-component coupling is the base class's, under the name
            # the coupled kernels take it by.
            "_g11": base["_g"],
            # Each equation has its own cross index (n21 follows n12 until set)
            # and its own k: the index the other component writes turns into a
            # phase rate at that component's own wavenumber.
            "_g12": self.k / 2 * self.n12 * c * epsilon_0,
            "_g21": self.k2 / 2 * self._n21 * c * epsilon_0,
            "_g22": self.k2 / 2 * self.n22 * c * epsilon_0,
            "_alpha2_half": self.alpha2 / 2,
            "_Isat_conv2": 2 * self.I_sat2 / (epsilon_0 * c),
            "_k2_half": self.k2 / 2,
        }

    def set_medium(self, V: np.ndarray | None, V2: np.ndarray | None = None) -> None:
        """Set both components' potentials, as `NLSE.set_medium` sets V.

        Args:
            V (np.ndarray or None): The first component's potential, or None.
            V2 (np.ndarray or None): The second component's, or None for V's:
                then both see V, each at its own k.
        """
        self.V2 = V2
        super().set_medium(V)

    def _scale_run_potentials(self, V: Any, field_dtype: np.dtype) -> None:
        """Scale V and V2 into both components' run potentials, each by its own k / 2.

        Args:
            V (Any): Potential, or None for none.
            field_dtype (np.dtype): Complex dtype of the field the run propagates.
        """
        self._V_scaled, self._V2_scaled = (
            self._per_component(scaled)
            for scaled in self._scaled_pair(V, field_dtype, self._k_half, self._k2_half)
        )

    def _scaled_pair(
        self, V: Any, field_dtype: np.dtype, k_half: Any, k2_half: Any
    ) -> tuple:
        """Return V scaled by k_half and V2, or V without one, by k2_half.

        Both or neither: the coupled kernels take the two together, so a V2
        without V goes with a first potential of 0.

        Args:
            V (Any): The first component's potential, or None.
            field_dtype (np.dtype): Complex dtype of the field.
            k_half (Any): Half the first wavenumber.
            k2_half (Any): Half the second.

        Returns:
            tuple: ``(V_scaled, V2_scaled)``, both None for no potential.
        """
        second = V if self.V2 is None else self.V2
        if second is None:
            return None, None
        first = np.zeros((), dtype=np.float32) if V is None else V
        # One dtype for both: the CL and CUDA kernels pick their variant from V alone.
        dtype = np.result_type(
            *(self._potential_dtype(P, field_dtype) for P in (first, second))
        )
        return tuple(
            self._scale_potential(P, k, dtype)
            for P, k in ((first, k_half), (second, k2_half))
        )

    def _coupled_constants(self) -> tuple:
        """Return the coupled step's constants, in the order the kernels take.

        Returns:
            tuple: ``(alpha_half, alpha2_half, g11, g12, g21, g22, Isat_conv,
                Isat_conv2)``, each from ``_kernel_constant``.
        """
        return tuple(map(self._kernel_constant, self._MEDIUM_CONSTANTS))

    def _scaled_potentials(self, V: Any, A: Any) -> tuple:
        """Return both components' scaled potentials, as ``_scaled_potential``.

        The solver's own scale, which for DDGPE is not k / 2.

        Args:
            V (Any): Potential passed to the step, or None.
            A (Any): Coupled field the step propagates.

        Returns:
            tuple: ``(V_scaled, V2_scaled)``, both None for no potential.
        """
        # In a run the run's own, None included: set_medium may have cleared it.
        if self._V_scaled is not None or self._in_run():
            return self._V_scaled, self._V2_scaled
        if V is None and self.V2 is None:
            return None, None
        return self._scaled_pair(
            V,
            self._field_dtype(A),
            self._constant("_k_half"),
            self._constant("_k2_half"),
        )

    def _check_chi_is_the_medium(self) -> None:
        """Refuse a Kerr medium of either component besides a chi medium.

        Raises:
            ValueError: If n2, n12, n21, n22, alpha, alpha2, Isat, Isat2 or
                nl_length describes a medium too.
        """
        super()._check_chi_is_the_medium()
        if (
            np.any(np.asarray(self.n12) != 0)
            or (self.n21 is not None and np.any(np.asarray(self.n21) != 0))
            or np.any(np.asarray(self.n22) != 0)
            or np.any(np.asarray(self.alpha2) != 0)
            or np.any(np.isfinite(self.I_sat2))
        ):
            raise ValueError(
                "chi is the whole medium of both components: set n12=0, n21=None, "
                "n22=0, alpha2=0 and Isat2=inf too"
            )

    def _check_chi_wavelengths(self, first: float, second: float) -> None:
        """Refuse chi of either line computed off its component's wavelength.

        Args:
            first (float): Wavelength in m of the first component's chi.
            second (float): Wavelength in m of the second component's chi.

        Raises:
            ValueError: If either is off its component's, ``2 pi / k`` or
                ``2 pi / k2``.
        """
        self._check_chi_wavelength(first)
        wavelength = 2 * np.pi / self.k2
        if not math.isclose(second, wavelength, rel_tol=CHI_WAVELENGTH_RTOL):
            raise ValueError(
                f"the second component's chi is for {second:.9e} m, the solver "
                f"for {wavelength:.9e} m: set simu.k2 = 2 * pi / {second!r}"
            )

    def _broadcast_to_run_batch(self, E_in: Any) -> Any:
        """Return E_in when it holds every simulation its parameters hold.

        A coupled run is not broadcast: axes of length 1 the parameters add,
        which hold no simulation, leave the field as it is.

        Args:
            E_in (Any): The field, ``(*batch, 2, *grid)``.

        Returns:
            Any: E_in itself.

        Raises:
            ValueError: Naming the parameter that holds simulations the field
                does not, or batches that do not broadcast.
        """
        field_batch = tuple(E_in.shape[: E_in.ndim - self._field_ndim])
        batch = self._run_batch(field_batch)
        if math.prod(batch) == math.prod(field_batch):
            return E_in
        slot = self._unheld_parameter(field_batch)
        twin = self._COMPONENT_TWINS.get(slot)
        name = self._parameter_name(slot)
        per_component = (
            ""
            if twin is None
            else f", or pass a grid per component as each component's own "
            f"parameter, {name} and {self._parameter_name(twin)}"
        )
        raise ValueError(
            f"{type(self).__name__}: {name} holds simulations {batch} that the "
            f"field, of {field_batch}, does not; give the field all of them"
            f"{per_component}"
        )

    def _unheld_parameter(self, field_batch: tuple) -> str:
        """Return the slot of a parameter holding simulations the field does not.

        Args:
            field_batch (tuple): The field's axes before the components'.

        Returns:
            str: The first such medium term or potential, else ``"chi"``.
        """
        simulations = math.prod(field_batch)
        for slot in (*self._MEDIUM_SLOTS, *self._potential_attrs):
            held = self._parameter_batch(getattr(self, slot))
            if math.prod(np.broadcast_shapes(field_batch, held)) > simulations:
                return slot
        return "chi"

    def _per_component(self, value: Any) -> Any:
        """Drop the component axis from a parameter.

        A caller batching a run shapes each parameter to broadcast against the
        field, which for a coupled solver includes the component axis: n2 of
        shape (count, 1, 1, 1) against a field of (count, 2, NY, NX). The
        kernels are handed one component at a time, of shape (count, NY, NX),
        so that axis is one too many by the time it reaches them.

        A value of ``rank + 1`` axes, grid rank counted, is read by the length
        of its first one: 1 is the component axis, ``(1, *grid)``, and is
        dropped; longer is one value per pair, ``(B, *grid)``, and stays.

        Args:
            value (Any): A step constant, possibly batched, possibly None.

        Returns:
            Any: The same value, without its component axis if it had one.
        """
        rank = len(self._last_axes)
        ndim = getattr(value, "ndim", 0)
        axis = -(rank + 1)
        if ndim <= rank or (ndim == rank + 1 and value.shape[axis] != 1):
            return value
        if value.shape[axis] != 1:
            raise ValueError(
                f"a batched parameter may not vary over the component axis; "
                f"got shape {tuple(value.shape)}. Use n2/n22, alpha/alpha2 "
                f"and Isat/Isat2 to give the components different values."
            )
        return value.reshape(value.shape[:axis] + value.shape[axis + 1 :])

    def _component(self, i: int) -> tuple:
        """Return the index selecting component ``i`` of a coupled array.

        The component axis sits just before the grid axes, so it is counted
        from the end: a 1D pair is (2, NX) and a 2D pair (2, NY, NX), and
        either may carry leading batch axes.

        Args:
            i (int): Component, 0 or 1.

        Returns:
            tuple: Index tuple for ``A[...]``.
        """
        return (..., i) + (slice(None),) * len(self._last_axes)

    def _take_components(self, A: np.ndarray) -> tuple:
        """Take the components of the field.

        Args:
            A (np.ndarray): Field to retrieve the components of.

        Returns:
            tuple: Tuple of the two components.
        """
        rank = len(self._last_axes)
        return (
            self._backend.take_component(A, 0, rank),
            self._backend.take_component(A, 1, rank),
        )

    def _check_parameter_shapes(self, field_shape: tuple) -> None:
        """Refuse a batched parameter that does not broadcast against the field.

        A batched parameter carries the batch axis ahead of the component axis:
        (count, 1, 1, 1) against (count, 2, NY, NX). A bare (count,) lines up
        with the grid axis instead, and a batch the field does not have (one
        pair against count values) would grow the field; each path failed in
        its own way, the coupled kernels' single launch deep in its casts.
        V is a grid per component, and is checked where it is scaled.

        Args:
            field_shape (tuple): Shape of the input field.

        Raises:
            ValueError: Naming the parameter, when its shape does not broadcast.
        """
        field_shape = tuple(field_shape)
        for slot in self.BATCHABLE_PARAMETERS:
            shape = tuple(getattr(getattr(self, slot), "shape", ()))
            try:
                fits = np.broadcast_shapes(shape, field_shape) == field_shape
            except ValueError:
                fits = False
            if slot == "V" or fits:
                continue
            else:
                ones = ", 1" * (len(self._last_axes) + 1)  # the pair's and the grid's
                raise ValueError(
                    f"{self._parameter_name(slot)} of shape {shape} does not "
                    f"broadcast against a field of shape {field_shape}; batch "
                    f"it as (count{ones})"
                )

    def _check_batch_support(self, E_in: np.ndarray) -> None:
        """Refuse a list parameter, and a parameter that does not broadcast.

        Args:
            E_in (np.ndarray): The input field.
        """
        super()._check_batch_support(E_in)
        self._check_parameter_shapes(E_in.shape)

    def _set_components(self, A: np.ndarray, A1: np.ndarray, A2: np.ndarray) -> None:
        """Write the two components back into ``A``.

        The counterpart to ``_take_components``, which returns copies on the
        device backends: without this the components are computed and dropped.

        Args:
            A (np.ndarray): Coupled array to write into, modified in place.
            A1 (np.ndarray): The components.
            A2 (np.ndarray): The components.
        """
        rank = len(self._last_axes)
        self._backend.put_component(A, 0, rank, A1)
        self._backend.put_component(A, 1, rank, A2)

    def _needs_rk4_intensity(self) -> bool:
        """Whether the RK4 slope needs an intensity buffer of its own.

        Always: the coupled slope writes both intensities into it, local or
        not.

        Returns:
            bool: True.
        """
        return True

    def _RK4_rhs(
        self,
        A_in: np.ndarray,
        k: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
    ) -> np.ndarray:
        """Compute coupled RK4 RHS into pre-allocated buffer k.

        Args:
            A_in (np.ndarray): Input field (not modified).
            k (np.ndarray):
                Output buffer for RHS result (modified in-place for non-MLX).
            V (np.ndarray): Potential field (can be None).
            propagator (np.ndarray): Propagator matrix.
            plans (list): List of FFT plan objects.
        """
        kernels = self._backend.kernels

        alpha_half, alpha2_half, g11, g12, g21, g22, Isat1, Isat2 = (
            self._coupled_constants()
        )
        V_scaled, V2_scaled = self._scaled_potentials(V, A_in)

        # Fused fast path: zero component copies, and the transform writes
        # straight into k rather than the stage starting with a copy. The
        # fused kernel has no Rabi term, so a coupled run takes the generic one.
        if (
            self.omega is None
            and self._backend.has_fused_coupled_rk4_rhs
            and self._can_fuse()
        ):
            prop, unnorm = self._fused_propagator(propagator)
            return kernels.rk4_rhs_coupled_fused(
                A_in,
                k,
                V_scaled,
                V2_scaled,
                prop,
                plans[0],
                alpha_half,
                alpha2_half,
                g11,
                g12,
                g21,
                g22,
                Isat1,
                Isat2,
                unnorm_ifft=unnorm,
            )

        k[:] = A_in
        k = self._apply_dispersion(k, propagator, plans)

        A1, A2 = self._take_components(A_in)
        k1, k2 = self._take_components(k)

        A_sq = self._intensity(A_in, self._rk4_A_sq)
        A_sq_1, A_sq_2 = self._take_components(A_sq)

        if V_scaled is None:
            k1 = self._nl_kernel("rk4_nl_rhs_c")(
                k1,
                A1,
                A_sq_1,
                A_sq_2,
                alpha_half,
                g11,
                g12,
                Isat1,
                Isat2,
            )
            k2 = self._nl_kernel("rk4_nl_rhs_c")(
                k2,
                A2,
                A_sq_2,
                A_sq_1,
                alpha2_half,
                g22,
                g21,
                Isat2,
                Isat1,
            )
        else:
            k1 = self._nl_kernel("rk4_nl_rhs_c_v")(
                k1,
                A1,
                A_sq_1,
                A_sq_2,
                V_scaled,
                alpha_half,
                g11,
                g12,
                Isat1,
                Isat2,
            )
            k2 = self._nl_kernel("rk4_nl_rhs_c_v")(
                k2,
                A2,
                A_sq_2,
                A_sq_1,
                V2_scaled,
                alpha2_half,
                g22,
                g21,
                Isat2,
                Isat1,
            )

        if self.omega is not None:
            k1, k2 = self._add_rabi_slope(k1, k2, A1, A2)
        self._set_components(k, k1, k2)

        return k

    def _add_rabi_slope(
        self, k1: np.ndarray, k2: np.ndarray, A1: np.ndarray, A2: np.ndarray
    ) -> tuple:
        """Add the Rabi coupling to each component's right-hand side.

        The term ``i dA1/dz = (omega / 2) A2``, and its mirror for ``A2``,
        which ``rabi_coupling`` integrates exactly in the split step.

        Args:
            k1 (np.ndarray): Right-hand sides of the two components.
            k2 (np.ndarray): Right-hand sides of the two components.
            A1 (np.ndarray): The components they were evaluated at.
            A2 (np.ndarray): The components they were evaluated at.

        Returns:
            tuple: The two right-hand sides with the coupling added.
        """
        omega = self._per_component(self.omega)
        # One value as a number: an OpenCL array takes no numpy operand.
        omega = scalar_value(omega) if np.size(omega) == 1 else omega
        return self._backend.kernels.rabi_slope(k1, k2, A1, A2, omega / 2)

    def _can_fuse(self) -> bool:
        """Whether the fused kernels can serve this run: a local one, batched or not.

        Returns:
            bool: True when the step can take the fused kernels, which take the
                medium as numbers.
        """
        return self.nl_length == 0 and self._medium is None

    def _RK4_fused_stage(
        self,
        A_in: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        out: np.ndarray,
        A: np.ndarray,
        w: float,
        fraction: float,
        mode: Rk4StageMode,
    ) -> np.ndarray:
        """Run one whole coupled RK4 stage, both components at once."""
        V_scaled, V2_scaled = self._scaled_potentials(V, A_in)
        prop, unnorm = self._fused_propagator(propagator)
        return self._backend.kernels.rk4_stage_coupled_fused(
            A_in,
            self._rk4_k,
            V_scaled,
            V2_scaled,
            prop,
            plans[0],
            self._rk4_acc,
            out,
            A,
            *self._coupled_constants(),
            w,
            fraction,
            mode,
            omega=None if self.omega is None else self._per_component(self.omega) / 2,
            unnorm_ifft=unnorm,
        )

    def _native_bypassed(self, *, rk4: bool) -> tuple[type, tuple]:
        """Return CNLSE and the coupled steps' names a native segment replaces."""
        return CNLSE, COUPLED_RK4_BYPASSED if rk4 else COUPLED_BYPASSED

    def _linear_step(
        self, step: StepPropagator, delta_z: float, rows: int
    ) -> LinearStep:
        """Return the pair's linear sub-step of ``delta_z``, as ``NLSE._linear_step``.

        Its factors are one tuple per component, where the backend takes them.
        """
        taken = self._backend.takes_component_factors
        factors = functools.partial(self._plane_factors, step) if taken else None
        increments = functools.partial(self._axis_increments, step)
        built = self._built_now(step) is not None
        return LinearStep(delta_z, step, step.unnorm, factors, increments, built)

    def _native_coupling(self) -> Coupling:
        """Return the second component's constants and the cross terms, per component."""
        _, alpha2_half, _, g12, g21, g22, _, Isat_conv2 = self._coupled_constants()
        return Coupling(
            alpha_half=alpha2_half,
            g=g22,
            Isat=Isat_conv2,
            V_scaled=self._V2_scaled,
            g12=g12,
            g21=g21,
            omega=0.0 if self.omega is None else self._per_component(self.omega),
        )

    def _apply_nl_prop_c(
        self,
        A1,
        A2,
        A_sq_1,
        A_sq_2,
        dz,
        V_scaled,
        V2_scaled,
        alpha_half,
        alpha2_half,
        g11,
        g12,
        g21,
        g22,
        Isat_conv,
        Isat_conv2,
    ):
        """Apply coupled nonlinear propagation to both components."""
        if V_scaled is None:
            A1 = self._nl_kernel("nl_prop_without_V_c")(
                A1,
                A_sq_1,
                A_sq_2,
                dz,
                alpha_half,
                g11,
                g12,
                Isat_conv,
                Isat_conv2,
                alpha2_half,
            )
            A2 = self._nl_kernel("nl_prop_without_V_c")(
                A2,
                A_sq_2,
                A_sq_1,
                dz,
                alpha2_half,
                g22,
                g21,
                Isat_conv2,
                Isat_conv,
                alpha_half,
            )
        else:
            A1 = self._nl_kernel("nl_prop_c")(
                A1,
                A_sq_1,
                A_sq_2,
                dz,
                alpha_half,
                V_scaled,
                g11,
                g12,
                Isat_conv,
                Isat_conv2,
                alpha2_half,
            )
            A2 = self._nl_kernel("nl_prop_c")(
                A2,
                A_sq_2,
                A_sq_1,
                dz,
                alpha2_half,
                V2_scaled,
                g22,
                g21,
                Isat_conv2,
                Isat_conv,
                alpha_half,
            )
        return A1, A2

    def _compute_A_sq_components(self, A, A_sq):
        """Compute the squared modulus, smoothed if non-local, and its components."""
        A_sq = self._intensity(A, A_sq)
        A_sq_1, A_sq_2 = self._take_components(A_sq)
        return A_sq, A_sq_1, A_sq_2

    def _interacted_components(
        self, A: np.ndarray, A_sq: np.ndarray, potentials: tuple, dz: float
    ) -> tuple:
        """Return both components after the real-space terms over ``dz``.

        Args:
            A (np.ndarray): Coupled field.
            A_sq (np.ndarray): Scratch for the intensity.
            potentials (tuple): Their scaled potentials, or None twice.
            dz (float): Distance, negative to undo one.

        Returns:
            tuple: The two components, for ``_set_components``.
        """
        A1, A2 = self._take_components(A)
        A_sq, A_sq_1, A_sq_2 = self._compute_A_sq_components(A, A_sq)
        return self._apply_nl_prop_c(
            A1, A2, A_sq_1, A_sq_2, dz, *potentials, *self._coupled_constants()
        )

    def _nonlinear_step(self, A, A_sq, V_scaled, dz):
        """Apply both components' real-space terms in a run, as ``NLSE`` its one."""
        potentials = (V_scaled, self._V2_scaled)
        # MLX has none: its components are slices of a graph, not copies.
        in_place = getattr(self._backend.kernels, "coupled_nonlinear_step", None)
        if in_place is not None and self._can_fuse():
            physics = (*self._coupled_constants(), None)
            rank = len(self._last_axes)
            in_place(A, *potentials, dz, physics, RabiPlacement.NONE, rank)
            return A
        halves = self._interacted_components(A, A_sq, potentials, dz)
        self._set_components(A, *halves)
        return A

    def _rabi_frequency(self) -> Any:
        """Return the Rabi coupling per pair, None where it turns nothing.

        A scalar zero is no coupling: no rotations, as for None.
        """
        if np.isscalar(self.omega) and self.omega == 0:
            return None
        else:
            return self._per_component(self.omega)

    def _merges_strang_halves(self, splitting: Splitting) -> bool:
        """Whether consecutive Strang steps may share their half steps.

        A coupled step's two real-space halves join as ``NLSE``'s do, but a Rabi
        rotation stands between them. The first potential's dtype is both's.

        Args:
            splitting (Splitting): Splitting the caller asked for.

        Returns:
            bool: True if the run may be merged.
        """
        merges = super()._merges_strang_halves(splitting)
        return merges and self._rabi_frequency() is None

    def _split_step(
        self,
        A: np.ndarray,
        A_sq: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        delta_z: float,
        splitting: Splitting,
    ) -> np.ndarray:
        """Take ``split_step``'s step, ``splitting`` already a member.

        The per-step path calls this, so the member check runs once per call
        to a public entry rather than once per step.
        """
        potentials = self._scaled_potentials(V, A)
        kernels = self._backend.kernels
        omega = self._rabi_frequency()

        # Fused fast path: zero component copies. It takes one field of
        # exactly the coupled rank and scalar parameters.
        if self._backend.has_fused_coupled_split_step and self._can_fuse():
            dz = delta_z / 2 if splitting is Splitting.STRANG else delta_z
            prop, unnorm = self._fused_propagator(propagator)
            omega_half = None if omega is None else omega / 2
            return kernels.split_step_coupled_fused(
                A,
                prop,
                *potentials,
                dz,
                *self._coupled_constants(),
                splitting,
                plans[0],
                omega=omega_half,
                unnorm_ifft=unnorm,
            )

        # Half a Rabi rotation on each side keeps the Strang step symmetric,
        # hence second order, and Yoshida's sub-steps with it.
        if splitting is Splitting.STRANG and omega is not None:
            A = self._rabi_rotation(A, delta_z / 2)

        # First half-step (Strang only)
        if splitting is Splitting.STRANG:
            halves = self._interacted_components(A, A_sq, potentials, delta_z / 2)
            self._set_components(A, *halves)

        # Linear propagation in Fourier domain
        A = self._apply_linear_step(A, propagator, plans)

        # Second half-step (always)
        dz_step = delta_z / 2 if splitting is Splitting.STRANG else delta_z
        A1, A2 = self._interacted_components(A, A_sq, potentials, dz_step)

        if omega is not None:
            A1, A2 = kernels.rabi_coupling(A1, A2, dz_step, omega / 2)

        self._set_components(A, A1, A2)
        return A

    def _rabi_rotation(self, A: np.ndarray, dz: float) -> np.ndarray:
        """Exchange the two components through the Rabi coupling over dz.

        Args:
            A (np.ndarray): Coupled field, written back in place.
            dz (float): Step to rotate over.

        Returns:
            np.ndarray: The field.
        """
        A1, A2 = self._take_components(A)
        A1, A2 = self._backend.kernels.rabi_coupling(
            A1, A2, dz, self._per_component(self.omega) / 2
        )
        self._set_components(A, A1, A2)
        return A

    def plot_field(self, A_plot: np.ndarray, z: float) -> None:
        """Plot the field.

        Args:
            A_plot (np.ndarray): The field to plot.
            z (float): Propagation distance in m.
        """
        A_plot = self._to_plot_array(A_plot, 3)
        fig, ax = panels(2, 2)
        fig.suptitle(self._plot_title(z))
        ext_real = [
            np.min(self.X) * self._plot_length_scale,
            np.max(self.X) * self._plot_length_scale,
            np.min(self.Y) * self._plot_length_scale,
            np.max(self.Y) * self._plot_length_scale,
        ]
        first, second = self._plot_components
        for row, (name, field) in enumerate(((first, A_plot[0]), (second, A_plot[1]))):
            plot_panel(
                fig,
                ax[row, 0],
                np.abs(field) ** 2 * self._plot_density_scale,
                ext_real,
                rf"$|{name}|^2$",
                self._plot_length_labels,
                self._plot_density_label,
            )
            plot_panel(
                fig,
                ax[row, 1],
                np.angle(field),
                ext_real,
                rf"Phase $\mathrm{{arg}}({name})$",
                self._plot_length_labels,
                "Phase (rad)",
                **PHASE_STYLE,
            )
        show_if_possible()
