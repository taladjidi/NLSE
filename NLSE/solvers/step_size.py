"""How big a step the solver may take.

Methods that answer one question, and answer it in three stages: what the
field's energy is in each term of the equation, what step those energies allow,
and whether the step the caller asked for is inside that.

They are a mixin rather than functions taking a solver. CNLSE overrides
``_real_space_rates`` -- its two components carry two of everything -- and a
function would have to be told that, where a method is simply overridden. What
they need of the solver is what any of its methods need: its grid, its
backend, its scaled potential and its precomputed constants. Nothing here
writes to it except ``_dispersion_cache``, which is a cache.

Splitting a class across files is a real cost, so this is the seam it is worth
paying for: every method below is called by the ones below it or by the
propagation loop, and nothing else in NLSE calls in.
"""

import math
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends.backend import Method
from ..kernels import moments

# Explicit RK4 is stable for |lambda * dz| up to ~2*sqrt(2) along the
# imaginary axis. Every solver's step limit is derived from it.
RK4_STABILITY_RADIUS = 2.83

# Phase per step, at the peak, past which RK4 diverges on the cubic term
# alone: psi' = -i|psi|^2 psi from |psi| = 1 blows up from a step of 1.547
# (tests/solvers/test_solver_state.py iterates that map), rounded down.
RK4_CUBIC_RADIUS = 1.5

# rad a step the linear step and twice the nonlinear phase may add up to. A
# plane wave is stable while phi + 2 atan(theta) < pi (Weideman and Herbst, SIAM
# J. Numer. Anal. 23, 485 (1986)); 2.5 leaves a fifth.
SPLIT_STEP_DISPERSION_PHASE_LIMIT = 2.5
# rad of linear phase a step where gain or a drive raises the density after the
# step is settled; stable up to a nonlinear phase of 1.8 rad a step (same
# closed form).
SPLIT_STEP_PUMPED_PHASE_LIMIT = 1.0
# Newton steps on that closed form: it is concave in dz, so each one ends below
# the root, on the stable side.
STABILITY_NEWTON_STEPS = 4

# Phase per step the default aims at, under the limits (pi for split-step, 2.83
# for RK4). Split-step stays at 0.1: the smooth-beam optimum 0.4 gave 140% error
# on examples/fig2_turbulence.py. RK4's error still falls at 0.02 (2.3e-6 against
# 5.6e-4 at 0.1). Both are in docs/optimization-log.md.
DEFAULT_PHASE_PER_STEP = 0.1
RK4_PHASE_PER_STEP = 0.02

# Fewest steps a default may take over the requested distance, so that a run
# is something a callback can sample and a plot can show rather than one jump.
DEFAULT_MIN_STEPS = 10

# Bound on 2*alpha*dz, alpha the medium's loss: a real-space step takes out
# at most 2.5% of the intensity, a quarter of the kernels' _LOSS_SOLVED_LIMIT
# (0.1, on alpha*dz), past which their solved step falls back to the frozen
# one. A kernel called directly carries its own limit.
LOSS_PER_STEP_LIMIT = 0.05

# Phase in rad the change of a chi(I) table over one step may put on a pixel:
# the default's phase per step (DEFAULT_PHASE_PER_STEP), the same accuracy
# target. Its kernel is exact for a constant chi, so the absorption alone does
# not bound the step; chi's drift as the intensity falls does.
CHI_CHANGE_PER_STEP = DEFAULT_PHASE_PER_STEP

# Names _grid_on_device keeps the potential's real part and absorption under.
# Their key holds the grid and not V, so they are dropped when V is rescaled.
POTENTIAL_GRIDS = ("V_re", "V_im")
# Name of the coupled solvers' grid of each component's |Re V|, dropped with them.
COMPONENT_POTENTIALS = "V_re_by_component"
# Name of the coupled solvers' grid of each component's |Im V|, dropped with them.
COMPONENT_ABSORPTIONS = "V_im_by_component"
# Name of the coupled solvers' couplings and saturations as pair_peak reads them:
# a run's constants, dropped with the grids where _precompute_step_constants sets them.
PAIR_MEDIUM = "pair_medium"
# Names under which _dispersion_cache keeps whether each component's potential
# has gain, dropped with them.
AMPLIFYING_POTENTIALS = ("V_amplifies", "V2_amplifies")

# Fraction of a limit that a step past it is lowered to (dimensionless): a
# margin under the bound rather than the bound itself. A design choice, not a
# derived value (commit c6449e4).
CAPPED_STEP_FRACTION = 0.9


def _loss_rate(peak_half: Any, absorbed: Any, total: Any) -> Any:
    """Return a loss rate: the peak ``alpha / 2`` plus the field-weighted absorption.

    The one formula behind every loss rate the limits read, a run's and each
    simulation's of a batch alike.

    Args:
        peak_half (Any): The largest ``alpha / 2``, of the run or of each
            simulation.
        absorbed (Any): ``sum |A|^2 |Im V|``, reduced the same way.
        total (Any): ``sum |A|^2``, reduced the same way.

    Returns:
        Any: ``peak_half + absorbed / total``, or 0 where the field is zero,
            which loses nothing.
    """
    absorption = np.divide(
        absorbed, total, out=np.zeros(np.shape(total)), where=total > 0
    )
    return np.where(total > 0, peak_half + absorption, 0.0)


class StepSize:
    """The step-size half of a solver, mixed into NLSE.

    Every method is private and reached through the solver, so this class is
    never instantiated on its own and carries no state of its own.
    """

    # Step constants each holding one component's loss as the kernels take it,
    # alpha / 2 (NLSE._step_constants). CNLSE adds its second component's.
    _loss_constants = ("_alpha_half",)
    # Set by the solver the mixin is mixed into; declared for the type checker.
    _last_axes: tuple
    _component_axes: int
    _backend: Any
    plans: Any
    _probe_buffers: dict
    _V_scaled: Any
    # The chi(I) medium (NLSE.chi), the wavenumber and I / |A|^2.
    chi: Any
    k: float
    _norm_constant: float

    if TYPE_CHECKING:
        # The solver's methods this mixin calls, declared for the type checker.
        def _as_host_array(self, value: Any) -> Any: ...
        def _constant(self, name: str) -> Any: ...
        def _max_dispersion_rate(self) -> float: ...
        @staticmethod
        def _field_dtype(E_in: Any) -> Any: ...
        @staticmethod
        def _real_dtype(field_dtype: Any) -> Any: ...
        def _build_fft_plan(self, A: Any) -> Any: ...
        def _dispersion_cached(self, key: tuple, build: Any, *args: Any) -> Any: ...
        def _broadcast_to_run_batch(self, E_in: Any) -> Any: ...

    @property
    def _field_ndim(self) -> int:
        """Axes of one unbatched field: the grid's and the component axis."""
        return len(self._last_axes) + self._component_axes

    def _peak_loss_half(self) -> float:
        """Return the largest ``alpha / 2`` over the components and the batch.

        Returns:
            float: That rate, in the units of the solver's loss.
        """
        return float(np.max(self._loss_half_peaks()))

    def _loss_half_peaks(self) -> Any:
        """Return each simulation's largest ``alpha / 2`` over the components.

        Returns:
            Any: One rate per simulation, over the batch axes.
        """
        peak = 0.0
        for name in self._loss_constants:
            # Through the host: a batched run holds its constants on the device.
            loss = np.abs(self._as_host_array(self._constant(name)))
            peak = np.maximum(peak, self._member_max(loss))
        return peak

    def _energy_rates(self, A: np.ndarray) -> dict[str, float]:
        """Return the phase rate each term contributes, weighted by the field.

        Each entry is an expectation value, ``<psi|O|psi> / <psi|psi>``: the
        kinetic term over the spectral density, the rest over the intensity.
        That is the rate at which a term rotates the field's phase, so
        multiplying by dz gives the phase it adds in one step — the energy in
        that term, in the units the step limits are written in.

        This is what the limiters reduce with, rather than ``max`` over each
        operator. A maximum is a property of the grid, not of the solution: a
        tall potential in a corner the field never reaches, or a high-K corner
        with no spectral weight, would set the step for a run it has no effect
        on. Weighting by the field follows the physics instead. The potential
        is weighted by its magnitude: a signed one whose mean over the beam
        vanishes still turns the phase where the beam is.

        Args:
            A (np.ndarray): Field, possibly on a device.

        Returns:
            dict: ``kinetic``, ``potential``, ``interaction`` and ``loss`` rates,
                and ``peak``, the interaction's maximum, not an expectation value.
        """
        return {"kinetic": self._kinetic_rate(A), **self._real_space_rates(A)}

    def _step_rates(self, A: np.ndarray, method: Method) -> dict[str, float]:
        """Return the rates method's step limits read.

        RK4's read all of ``_energy_rates``. A split step applies the dispersion
        exactly: its limits leave the kinetic rate out, and with it the transform.

        Args:
            A (np.ndarray): Normalized field, wherever the backend keeps it.
            method (Method): Integration method.

        Returns:
            dict: ``_energy_rates`` for RK4, else ``_real_space_rates``.
        """
        if method is Method.RK4:
            return self._energy_rates(A)
        return self._real_space_rates(A)

    def _kinetic_rate(self, A: np.ndarray) -> float:
        """Return the dispersion's rate, weighted by the field's spectral density.

        The field is transformed into a scratch spectrum and left alone, with
        the run's plan, or one planned here for a caller that asks before the
        run has one.

        Args:
            A (np.ndarray): Normalized field, wherever the backend keeps it.

        Returns:
            float: ``|sum |FFT A|^2 D| / sum |FFT A|^2|``, or 0 for no field.
        """
        A = self._on_backend(A)
        dtype = self._field_dtype(A)
        plans = self.plans if self.plans is not None else self._build_fft_plan(A)
        spectrum = self._backend.fft_into(
            A, self._probe_buffer("spectrum", A.shape, dtype), plans
        )
        dispersion = self._grid_on_device(
            "rate", self._dispersion_eigenvalues, self._real_dtype(dtype), A.shape
        )
        rows = self._backend.kernels.intensity_moments(spectrum, 1, first=dispersion)
        total = rows[0, moments.SUM]
        return abs(float(rows[0, moments.FIRST] / total)) if total > 0 else 0.0

    def _real_space_rates(self, A: np.ndarray) -> dict[str, float]:
        """Return the potential, interaction, loss and peak rates of ``_energy_rates``.

        ``peak`` is the fastest interaction rate at any simulation's peak
        intensity, a maximum and not an expectation value. All from one pass
        over the field (``_field_moments``); the split-step limit needs no more,
        and no transform.

        Batched runs carry one value per simulation: the step has to satisfy
        the fastest, so g is reduced with max, and the batch's intensity is
        weighted by the whole batch's.

        Args:
            A (np.ndarray): Normalized field, wherever the backend keeps it.

        Returns:
            dict: ``potential``, ``interaction``, ``loss`` and ``peak``, in
                radians per metre.
        """
        return self._rates_of(self._field_moments(A, self._field_ndim))

    def _rates_of(self, blocks: np.ndarray) -> dict[str, float]:
        """Return ``_real_space_rates`` from the field's moments, one row per simulation."""
        rows = blocks.reshape(-1, moments.MOMENTS).sum(axis=0)
        total = rows[moments.SUM]
        if total == 0:
            return {"potential": 0.0, "interaction": 0.0, "loss": 0.0, "peak": 0.0}
        g = float(np.max(np.abs(self._as_host_array(self._constant("_g")))))
        loss = _loss_rate(self._peak_loss_half(), rows[moments.SECOND], total)
        chi = self._chi_phase_rate(blocks)
        peaks = self._peak_interaction_rates(blocks[..., moments.PEAK])
        return {
            "potential": abs(float(rows[moments.FIRST] / total)),
            "interaction": g * float(rows[moments.SATURATED] / total) + chi,
            "loss": float(loss),
            "peak": float(np.max(peaks)) + chi,
        }

    def _chi_phase_rate(self, blocks: np.ndarray) -> float:
        """Return the chi(I) medium's fastest phase rate, k/2 max |Re chi|.

        Read up to each simulation's peak intensity (``moments.PEAK``), not
        weighted by the field: the table is not a power of I, so no moment
        holds its average.

        Args:
            blocks (np.ndarray): ``_field_moments``, one row per simulation.

        Returns:
            float: The rate in rad/m over the batch, 0 without a table.
        """
        if self.chi is None:
            return 0.0
        else:
            peak = blocks[..., moments.PEAK] * self._norm_constant
            return self.k / 2 * float(np.max(self.chi.largest_phase(peak)))

    def _field_moments(self, A: np.ndarray, trailing: int) -> np.ndarray:
        """Return the intensity moments of each block of A's last axes.

        ``FIRST`` is weighted by ``|Re V|``, ``SECOND`` by ``|Im V|`` (the
        potential the kernels apply), and ``SATURATED`` saturates at each
        simulation's ``Isat``. A field with fewer simulations than Isat, V or
        the chi table is broadcast to theirs first, as the run broadcasts it
        (``NLSE._broadcast_to_run_batch``).

        Args:
            A (np.ndarray): Field, wherever the backend keeps it.
            trailing (int): Axes one block spans: the grid's, and the
                component axis for one block per simulation.

        Returns:
            np.ndarray: ``(*blocks, MOMENTS)`` float64, over the axes before
                the last ``trailing`` of the field, broadcast.
        """
        A = self._broadcast_to_run_batch(self._on_backend(A))
        Isat = self._as_host_array(self._constant("_Isat_conv"))
        Isat = self._component_layout(Isat, A.shape)
        real_dtype = self._real_dtype(self._field_dtype(A))
        first, second = (
            self._grid_on_device(name, build, real_dtype, A.shape)
            for name, build in zip(
                POTENTIAL_GRIDS, (self._potential_magnitude, self._potential_absorption)
            )
        )
        batch = tuple(A.shape[: A.ndim - trailing])
        members = math.prod(batch)
        # One Isat per block, as the kernels take it.
        isat = np.broadcast_to(
            Isat, np.broadcast_shapes(np.shape(Isat), (*batch, *(1,) * trailing))
        )
        rows = self._backend.kernels.intensity_moments(
            A, members, first, second, np.reshape(isat, (members, -1)).max(axis=1)
        )
        return rows.reshape((*batch, moments.MOMENTS))

    def _on_backend(self, A: Any) -> Any:
        """Return A where the backend keeps fields: some callers hand a host array."""
        return self._backend.from_numpy(A) if isinstance(A, np.ndarray) else A

    def _potential_magnitude(self) -> Any:
        """Return ``|Re V|``, scaled, where V is, or None without a potential."""
        if self._V_scaled is None:
            return None
        return abs(self._V_scaled.real)

    def _potential_absorption(self) -> Any:
        """Return ``|Im V|``, scaled, where V is, or None where V is real."""
        if self._V_scaled is None or not np.iscomplexobj(self._V_scaled):
            return None
        return abs(self._V_scaled.imag)

    def _probe_buffer(self, name: str, shape: tuple, dtype: Any) -> Any:
        """Return a scratch field the probes write into, one per name and shape.

        Kept in ``_probe_buffers``, which ``_forget_device_state`` drops with
        the backend's other arrays.

        Args:
            name (str): What it holds.
            shape (tuple): Its shape.
            dtype (Any): Its numpy dtype, complex or real.

        Returns:
            Any: The buffer, where the backend keeps fields.
        """
        dtype = np.dtype(dtype)
        key = (name, tuple(shape), dtype.str)
        if key not in self._probe_buffers:
            allocate = (
                self._backend.allocate_field
                if dtype.kind == "c"
                else self._backend.allocate_real_field
            )
            self._probe_buffers[key] = allocate(tuple(shape), dtype)
        return self._probe_buffers[key]

    def _grid_on_device(
        self, name: str, build: Callable[[], Any], real_dtype: Any, shape: tuple
    ):
        """Return a grid-shaped quantity on the device, matching the field.

        Stretched to the field's shape first. A coupled field carries a
        component axis that the dispersion eigenvalues and the potential do
        not, and pyopencl does not broadcast at all -- it raises rather than
        stretching, and only for the coupled solvers.

        Args:
            name (str): What this is, to key the cache by.
            build (Callable): Returns the quantity, on the host or the device,
                or None for none; called only when the cache misses.
            real_dtype (Any): Real width matching the field.
            shape (tuple): Shape of the field it will multiply.

        Returns:
            Any: The quantity, where the field is, or None.
        """
        key = (*self._propagator_rk4_cache_key(), np.dtype(real_dtype).str, shape, name)
        return self._dispersion_cached(
            key, self._built_on_device, build, real_dtype, shape
        )

    def _built_on_device(
        self, build: Callable[[], Any], real_dtype: Any, shape: tuple
    ) -> Any:
        """Stretch a quantity to the field's shape, where the field is.

        The grid may come from the host or, spanning the field's grid, from the
        device.

        Args:
            build (Callable): Returns the quantity, on the host or the device,
                or None for none.
            real_dtype (Any): Real width matching the field.
            shape (tuple): Shape of the field it will multiply.

        Returns:
            Any: The quantity, where the field is, or None.
        """
        values = build()
        if values is None:
            return None
        on_device = self._backend.is_device_backend and not isinstance(
            values, np.ndarray
        )
        rank = len(self._last_axes)
        if on_device and np.shape(values)[-rank:] == tuple(shape)[-rank:]:
            grid = self._backend.cast(values, real_dtype)
            if np.shape(grid) == tuple(shape):
                return grid
            laid_out = self._component_layout(grid, shape)
            return self._backend.broadcast_field(laid_out, tuple(shape)[:-rank], rank)
        values = np.asarray(self._as_host_array(values))
        laid_out = self._component_layout(values.astype(real_dtype), shape)
        grid = np.ascontiguousarray(np.broadcast_to(laid_out, shape))
        return (
            self._backend.from_numpy(grid) if self._backend.is_device_backend else grid
        )

    def _component_layout(self, values: Any, shape: tuple) -> Any:
        """Return a per-simulation quantity with the component axis a field has.

        A batched coupled run holds one potential or saturation per pair, of
        shape (B, *grid), where the field is (B, 2, *grid). ``_per_component``
        has dropped that axis for the kernels; the reductions take the whole
        field, so it goes back, just before the grid axes. A quantity without
        batch axes, or a run without components, is returned as it is.

        Args:
            values (Any): The quantity, on the host or the device.
            shape (tuple): Shape of the field it will multiply.

        Returns:
            Any: The quantity, with the component axis where the field has it.
        """
        axes = self._component_axes
        rank = len(self._last_axes)
        if axes == 0 or np.ndim(values) != len(shape) - axes:
            return values
        lead, grid = np.shape(values)[:-rank], np.shape(values)[-rank:]
        return values.reshape((*lead, *(1,) * axes, *grid))

    def _forget_potential_grids(self) -> None:
        """Drop what is kept of a medium that another medium would reuse."""
        names = (
            *POTENTIAL_GRIDS,
            COMPONENT_POTENTIALS,
            COMPONENT_ABSORPTIONS,
            PAIR_MEDIUM,
            *AMPLIFYING_POTENTIALS,
        )
        stale = [key for key in self._dispersion_cache if key[-1] in names]
        for key in stale:
            del self._dispersion_cache[key]

    def _default_delta_z(
        self,
        A: np.ndarray,
        method: Method = Method.SPLIT_STEP,
        z: float | None = None,
        rates: dict[str, float] | None = None,
    ) -> float:
        """Return the step to use when the caller has not chosen one.

        Aims at a fixed phase per step, ``DEFAULT_PHASE_PER_STEP``, against
        the same rate the limit for this method is built from: every term for
        RK4, which approximates the whole right-hand side, and the real-space
        terms alone for split-step, which applies the linear part exactly.

        Args:
            A (np.ndarray): Normalized field (possibly on device).
            method (Method): Integration method.
            z (float or None):
                Distance about to be propagated, which bounds the step from
                above. Without it the medium length stands in.
            rates (dict or None):
                ``_step_rates(A, method)``, if the caller already has it. Without
                it the rates are reduced here.

        Returns:
            float: Step size.
        """
        if rates is None:
            rates = self._step_rates(A, method)
        if method is Method.RK4:
            terms = ("kinetic", "potential", "interaction", "loss")
            rate = sum(rates[term] for term in terms)
            phase = RK4_PHASE_PER_STEP
        else:
            rate = rates["potential"] + rates["interaction"]
            phase = DEFAULT_PHASE_PER_STEP
        # A rate of zero means nothing rotates the phase, so only the bound
        # below decides.
        dz = phase / rate if rate > 0 else np.inf

        span = abs(float(z)) if z is not None else float(self.L)
        if span > 0:
            dz = min(dz, span / DEFAULT_MIN_STEPS)
        if not np.isfinite(dz):
            dz = self.k * min(self.window) ** 2
        return dz

    def _member_max(self, values: Any) -> Any:
        """Return each simulation's largest value over its grid.

        In the kernels' one-component layout: the leading axes are the batch,
        the last ``len(self._last_axes)`` the grid. An array with no more axes
        than the grid is shared by every member and reduces whole.

        Args:
            values (Any): Host array.

        Returns:
            Any: One value per simulation, over the batch axes.
        """
        values = np.asarray(values)
        first = max(values.ndim - len(self._last_axes), 0)
        return np.max(values, axis=tuple(range(first, values.ndim)))

    def _member_peak(self, values: Any) -> Any:
        """Return each simulation's largest ``|values|`` over its grid.

        A device array is reduced where it is, by the intensity moments.

        Args:
            values (Any): Host array, scalar, or device array, real or complex.

        Returns:
            Any: One value per simulation, over the batch axes.
        """
        if isinstance(values, np.ndarray) or np.isscalar(values):
            return self._member_max(np.abs(values))
        lead = tuple(np.shape(values)[: -len(self._last_axes)])
        if not np.iscomplexobj(values):
            # The moments take a complex field; by name, as MLX has its own dtypes.
            double = "float64" in str(values.dtype)
            dtype = np.complex128 if double else np.complex64
            values = self._backend.cast(values, dtype)
        rows = self._backend.kernels.intensity_moments(values, math.prod(lead))
        return np.sqrt(rows[:, moments.PEAK]).reshape(lead)

    def _local_linear_peaks(self) -> Any:
        """Return each simulation's fastest linear rate RK4 evaluates point by point.

        Here that is the potential, absorption included. The coupled solvers
        add what else they have.

        Returns:
            Any: ``max |V k / 2|`` over each simulation's grid, or 0 without a
                potential.
        """
        if self._V_scaled is None:
            return 0.0
        return self._member_peak(self._V_scaled)

    def _rabi_rate(self) -> float:
        """Return the rate the linear coupling between components turns at.

        The coupled solvers return their Rabi coupling's.

        Returns:
            float: Radians per unit of the propagation axis, 0 without coupling.
        """
        return 0.0

    def _density_is_pumped(self, *, backward: bool = False) -> bool:
        """Tell whether gain raises the density somewhere, in any simulation.

        Negative loss, a potential with ``Im V < 0``, or a chi table with
        ``Im chi < 0``, each sign flipped on a backward run. The coupled solvers
        add their second potential.

        Args:
            backward (bool): The run takes negative steps, where loss is gain.

        Returns:
            bool: True where the density can grow after the step is settled.
        """
        direction = -1 if backward else 1
        for name in self._loss_constants:
            if np.any(direction * self._as_host_array(self._constant(name)) < 0):
                return True
        if self._potential_amplifies(
            AMPLIFYING_POTENTIALS[0], self._V_scaled, backward
        ):
            return True
        if self.chi is None:
            return False
        else:
            chis = (self.chi.chi, self.chi.chi_zero)
            return any(np.any(direction * np.imag(chi) < 0) for chi in chis)

    def _potential_amplifies(self, name: str, V_scaled: Any, backward: bool) -> bool:
        """Tell whether a scaled potential has gain, kept until V is rescaled.

        An adaptive run asks at every update, and the potential stays put.

        Args:
            name (str): One of ``AMPLIFYING_POTENTIALS``.
            V_scaled (Any): The potential as the kernels take it, or None.
            backward (bool): The direction of the run.

        Returns:
            bool: ``_has_gain`` of it.
        """
        return self._dispersion_cached(
            (backward, name), self._has_gain, V_scaled, backward
        )

    def _has_gain(self, V_scaled: Any, backward: bool) -> bool:
        """Tell whether a scaled potential has gain: ``Im V < 0``, forward.

        Args:
            V_scaled (Any): The potential as the kernels take it, or None.
            backward (bool): The run takes negative steps: ``Im V > 0`` is gain.

        Returns:
            bool: False for no potential or a real one.
        """
        if V_scaled is None or not np.iscomplexobj(V_scaled):
            return False
        direction = -1 if backward else 1
        loss = direction * V_scaled.imag
        # |loss| - loss is 0 but where loss < 0: its peak shows any gain. A NaN,
        # which hides the rest, counts as gain.
        return bool(np.any(self._member_peak(abs(loss) - loss) != 0))

    def _peak_interaction_rates(self, peaks: np.ndarray) -> Any:
        """Return ``|g| I / (1 + I / Isat)`` at each simulation's peak intensity.

        Args:
            peaks (np.ndarray): Largest ``|A|^2``, over the batch axes.

        Returns:
            Any: One rate per simulation, over the batch axes.
        """
        peak = peaks.reshape(*peaks.shape, *(1,) * len(self._last_axes))
        g = np.abs(self._as_host_array(self._constant("_g")))
        Isat = self._as_host_array(self._constant("_Isat_conv"))
        return self._member_max(g * peak / (1 + peak / Isat))

    def _interaction_peaks(self, A: np.ndarray) -> Any:
        """Return each simulation's fastest interaction rate, at its field's peak.

        ``|g| |A|^2 / (1 + |A|^2 / Isat)``, maximized over the grid rather than
        weighted by the field as in ``_energy_rates``. It grows with ``|A|^2``
        for any Isat > 0, and g and Isat are one value per simulation, so it
        peaks where the intensity does: only each simulation's largest
        ``|A|^2`` leaves the device, and the rate is taken of it in float64.
        A maximum is exact, so a batch and its members alone agree to the
        bit. The coupled solvers add the cross coupling.

        Args:
            A (np.ndarray): Field, possibly on a device.

        Returns:
            Any: The largest rate of each simulation, in radians per unit of the
                propagation axis.
        """
        A = self._on_backend(A)
        trailing = self._field_ndim
        members = math.prod(A.shape[: A.ndim - trailing])
        rows = self._backend.kernels.intensity_moments(A, members)
        peaks = rows[:, moments.PEAK].reshape(A.shape[: A.ndim - trailing])
        return self._peak_interaction_rates(peaks)

    def _max_interaction_rate(self, A: np.ndarray) -> float:
        """Return the fastest interaction rate over the grid and the batch.

        Args:
            A (np.ndarray): Field, possibly on a device.

        Returns:
            float: The largest of ``_interaction_peaks``.
        """
        return float(np.max(self._interaction_peaks(A)))

    def _peak_and_rates(self, A: np.ndarray) -> tuple[float, dict[str, float]]:
        """Return ``_max_interaction_rate`` and ``_real_space_rates`` of A, reduced once.

        The first leaves out the chi(I) table's phase, which the second's ``peak``
        holds. ``NLSE_radial`` reduces on the host: its peak differs by round-off.
        """
        blocks = self._field_moments(A, self._field_ndim)
        peaks = self._peak_interaction_rates(blocks[..., moments.PEAK])
        return float(np.max(peaks)), self._rates_of(blocks)

    def _loss_peaks(self, A: np.ndarray) -> Any:
        """Return each simulation's loss rate: its peak ``alpha / 2`` and absorption.

        The absorption of a complex potential counts weighted by the
        simulation's own field, as ``_energy_rates`` weights it for one run. A
        simulation whose field is zero has no rate, as one run's has none.

        Args:
            A (np.ndarray): Field, possibly on a device.

        Returns:
            Any: One rate per simulation, over the batch axes.
        """
        rows = self._field_moments(A, self._field_ndim)
        absorbed, total = rows[..., moments.SECOND], rows[..., moments.SUM]
        return _loss_rate(self._loss_half_peaks(), absorbed, total)

    def _rk4_max_dz(self, A: np.ndarray | None = None) -> float:
        """Compute the maximum stable step size for explicit RK4.

        RK4's stability region reaches ~2.83 along the imaginary axis, so the
        step is bounded by ``2.83 / |lambda|``, and every term it evaluates
        explicitly adds to that eigenvalue: dispersion, potential, coupling,
        interaction and loss.

        The linear terms count by their maximum over the grid, not by the
        field-weighted rates of ``_energy_rates``: past the radius RK4
        amplifies whatever a mode holds, and round-off puts something in
        every mode. The interaction counts at its peak too, and against
        ``RK4_CUBIC_RADIUS``: the cubic term diverges well inside the linear
        radius. The absorption of a complex potential counts, unlike in
        ``_split_step_max_dz``: split-step applies it exactly.

        A batch's terms add up per simulation, and the stiffest simulation
        sets the step: the batch steps as that member would alone.

        Args:
            A (np.ndarray, optional):
                Field, for the interaction and the loss. Without it only the
                linear terms count.

        Returns:
            float: Largest stable step, or infinity if every rate vanishes.
        """
        rate = self._max_dispersion_rate() + self._local_linear_peaks()
        if A is not None:
            cubic = RK4_STABILITY_RADIUS / RK4_CUBIC_RADIUS
            rate = rate + cubic * self._interaction_peaks(A) + self._loss_peaks(A)
        rate = float(np.max(rate))
        if rate == 0:
            return np.inf
        return RK4_STABILITY_RADIUS / rate

    def _split_step_max_dz(
        self,
        A: np.ndarray,
        rates: dict[str, float] | None = None,
        *,
        backward: bool = False,
    ) -> float:
        """Compute the maximum step size for split-step accuracy.

        The smallest of four steps: the one at which the potential and the
        interaction imprint pi of phase, ``_dispersion_max_dz``,
        ``_loss_max_dz`` and ``_chi_max_dz``. The kernels put the potential and
        the interaction in one exponent, ``arg_imag = (g |A|^2 sat + V) dz``,
        so their rates add.

        The potential counts although the exponential applies it exactly:
        what limits the step is the phase imprinted. Scaled by k/2 ~ 4e6, it
        dominates. The field-weighted kinetic rate is absent, because the
        linear part is applied exactly; dispersion enters through its
        stability bound alone.

        Args:
            A (np.ndarray): Normalized field (possibly on device).
            rates (dict or None):
                Rates of A, if the caller already has them. Without them the
                real-space ones are reduced here, with no transform.
            backward (bool): The run takes negative steps, where loss is gain.

        Returns:
            float: Largest step keeping the real-space phase per step below pi, and
                within the stability bound of ``_dispersion_max_dz``.
        """
        if rates is None:
            rates = self._real_space_rates(A)
        phase_rate = rates["potential"] + rates["interaction"]
        limit = np.inf if phase_rate == 0 else np.pi / phase_rate
        return min(
            limit,
            self._dispersion_max_dz(rates["peak"], backward=backward),
            self._loss_max_dz(),
            self._chi_max_dz(),
        )

    def _dispersion_max_dz(self, peak_rate: float, *, backward: bool = False) -> float:
        """Return the largest step split-step stays stable at.

        On a finite background, pairs of waves the background couples grow out
        of round-off unless the linear phase a step phi and the nonlinear one
        theta keep ``phi + 2 atan(theta) < pi`` (Weideman and Herbst 1986). The
        result reads as turbulence, not as a numerical fault. theta is taken at
        the peak intensity, where the growth starts, and phi at the grid's
        maximum: the nonlinearity seeds modes the field has no weight in.

        Not covered: the density may still rise after the step is settled (a
        focus, a collision). ``CAPPED_STEP_FRACTION`` of the limit stays stable
        through it while the healing length is a pixel or more, for one component
        in 1D, where ``theta / phi`` is ``2 / pi^2``.

        Args:
            peak_rate (float): Fastest interaction rate at the peak intensity,
                in radians per unit of the propagation axis.
            backward (bool): The run takes negative steps, where loss is gain.

        Returns:
            float: Largest step, or infinity without dispersion or coupling.
        """
        linear = self._max_dispersion_rate() + self._rabi_rate()
        if linear == 0:
            return np.inf
        dz = SPLIT_STEP_DISPERSION_PHASE_LIMIT / (linear + 2 * peak_rate)
        for _ in range(STABILITY_NEWTON_STEPS):
            theta = peak_rate * dz
            phase = linear * dz + 2 * math.atan(theta)
            slope = linear + 2 * peak_rate / (1 + theta**2)
            dz += (SPLIT_STEP_DISPERSION_PHASE_LIMIT - phase) / slope
        if self._density_is_pumped(backward=backward):
            return min(dz, SPLIT_STEP_PUMPED_PHASE_LIMIT / linear)
        return dz

    def _loss_max_dz(self) -> float:
        """Return the largest step the lossy real-space step is solved at.

        The kernels solve the lossy step by a series in ``u`` (``loss_factor`` and
        ``pair_loss`` in native/cpu/kernels_math.h) while its ``u``, ``alpha*dz``
        in the medium's ``alpha``, is under their ``_LOSS_SOLVED_LIMIT``; past it
        they fall back to the frozen step, which is first order.
        ``LOSS_PER_STEP_LIMIT`` holds ``u`` to a quarter of that.

        Written against the largest component's ``alpha``
        (``_loss_constants``), not the loss energy rate: the series has to
        be accurate where the saturation is 1 and the rate is ``alpha`` itself.

        Returns:
            float: Largest step keeping the intensity lost per step inside the
                series' range, or infinity for a lossless medium.

        """
        peak = 2 * self._peak_loss_half()
        if peak == 0:
            return np.inf
        return LOSS_PER_STEP_LIMIT / (2 * peak)

    def _chi_max_dz(self) -> float:
        """Return the largest step over which chi(I) changes by little.

        The chi kernel steps ln I by RK4, exact for a constant chi, so the
        absorption sets no limit by itself. What it misses is chi's change as
        ln I drifts, at ``k (Im chi + Im V)`` per m: over dz that turns the
        phase rate by ``k/2 |d chi/d ln I|`` times the drift times dz, a
        phase of that times dz, held to ``CHI_CHANGE_PER_STEP``.

        Returns:
            float: That step, or infinity without a table or where chi is
                constant or nothing absorbs.
        """
        if self.chi is None:
            return np.inf
        else:
            absorption = self._potential_absorption()
            potential = (
                0.0 if absorption is None else np.max(self._member_peak(absorption))
            )
            drift = self.k * np.max(self.chi.largest_absorption) + 2 * potential
            change = self.k / 2 * np.max(self.chi.largest_slope)
            product = float(drift * change)
            return np.inf if product == 0 else math.sqrt(CHI_CHANGE_PER_STEP / product)

    def _capped_delta_z(
        self,
        delta_z: float,
        A: np.ndarray,
        method: Method,
        rates: dict[str, float] | None = None,
        *,
        warn: bool = True,
    ) -> float:
        """Return delta_z, lowered if it leaves the method's convergence region.

        Only ever lowers its magnitude, and keeps its sign, which is the
        direction of the run. The limit of either method can bind on the
        default step as well as on one the caller passed: both count the
        grid's shortest wave, which the default weights by the field or
        leaves out. Only lowering a step the caller passed warns.

        Args:
            delta_z (float): Proposed step.
            A (np.ndarray): Normalized field (possibly on device).
            method (Method): Integration method.
            rates (dict or None):
                ``_step_rates(A, method)``, if the caller already has it. Without
                it the rates are reduced here, once.
            warn (bool, optional):
                Warn when the step is lowered. Defaults to True; False for the
                solver's own default, which the caller did not choose.

        Returns:
            float: The step to actually take.
        """
        if rates is None:
            rates = self._step_rates(A, method)
        if method is Method.RK4:
            max_dz = self._rk4_max_dz(A)
            label = "RK4 stability"
            # Stability is not accuracy: with V scaled by k/2, a stable step can
            # still be a large phase per step. Split-step applies V exactly and has
            # no such limit.
            extra = (
                " This is a stability bound, not an accuracy one: a smaller "
                "delta_z may still be needed. split_step applies the "
                "potential exactly and is not limited this way."
                if rates["potential"] + rates["loss"] > rates["kinetic"]
                else ""
            )
        else:
            max_dz = self._split_step_max_dz(A, rates, backward=delta_z < 0)
            label = "split-step accuracy"
            extra = ""
        # By magnitude: a backward step leaves the region of convergence at
        # the same length a forward one does.
        if abs(delta_z) > max_dz:
            capped = math.copysign(CAPPED_STEP_FRACTION * max_dz, delta_z)
            if warn:
                warnings.warn(
                    f"delta_z={delta_z:.2e} exceeds {label} limit "
                    f"({max_dz:.2e}). Reducing to {capped:.2e}.{extra}",
                    stacklevel=2,
                )
            return capped
        return delta_z
