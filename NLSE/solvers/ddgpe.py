import operator
import secrets
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from ..backends.backend import HALF_KICK, Drive, Method, Splitting
from ..kernels.metal_step import DRIVE_TERMS
from ..utils import __BACKEND__
from .cnlse import CNLSE
from .nlse import refuse_sequence
from .parameter import Parameter
from .units import Unit, in_units

# Scale from DDGPE's potential to the phase rate the kernels apply, unitless.
# The kernels advance by exp(+i V_scaled dt) (NLSE's sign, V_scaled = k V / 2);
# DDGPE's V is an energy rate, i dpsi/dt = V psi (docs/solvers_overview.md).
POTENTIAL_SCALE = -1.0

# A midpoint this close to a sample edge (in samples) takes the later sample. The
# callback's compensated sum and the native path's plain sum of step ends differ
# by a few float64 ulps of the time, about 1e-16 steps each, so an exact edge can
# land either side; this keeps both paths on the same sample.
DRIVE_ROUNDOFF = 1e-9

# The laser excitation takes a (spatial, temporal) pair per drive term: pump and probe.
DRIVE_ARGS = 2 * DRIVE_TERMS
# Dimensionless. A quadrature's noise variance is gamma dt / (4 dX dY) with noise 1,
# as tests/solvers/test_ddgpe.py checks: the 4 is this factor.
NOISE_AREA_FACTOR = 4
# Bits of the noise generator's key: Philox4x32's two 32-bit key words
# (native/cpu/noise.cpp).
SEED_BITS = 64
# The two components of a DDGPE field, exciton then cavity, each its own noise.
NOISE_COMPONENTS = 2


def _drive_index(t: Any, dt: Any, drive_step: float | complex) -> Any:
    """Return the index of the sample in force over the step that ends at ``t``.

    Args:
        t (Any): Time at the end of the step, in ps (scalar or array).
        dt (Any): That step's length, signed.
        drive_step (float or complex): The asked step the profile is sampled at.

    Returns:
        Any: ``floor`` of the step's midpoint in samples, rounded per DRIVE_ROUNDOFF.
    """
    midpoint = np.abs(t) - np.abs(dt) / 2
    return np.floor(midpoint / np.abs(drive_step) + DRIVE_ROUNDOFF).astype(int)


def _drive_sample(
    profile: Any,
    drive_step: float | complex | None,
    t: float | np.ndarray,
    dt: float,
    i: int,
) -> Any:
    """Return the sample of a temporal drive profile for the step just taken.

    ``profile[j]`` is the drive during ``[j dt, (j + 1) dt)``, ``dt`` the step
    out_field was asked for (its own default if none), before any cap. The
    step just taken ends at ``t``, so its midpoint picks ``j``: an uncapped
    run takes sample ``i`` at step ``i``, a capped one samples by time.

    Args:
        profile (Any): Samples of the drive, one per asked step.
        drive_step (float, complex or None):
            The DDGPE's ``_drive_step``: None outside out_field.
        t (Any): Time at the end of the step just taken, or an array of them.
        dt (float): That step's length, signed.
        i (int): Index of that step, used when not inside out_field.

    Returns:
        Any: The sample in force over each step, as ``t`` is shaped.

    Raises:
        ValueError: If the profile ends before the steps do.
    """
    if drive_step is None:
        # Called outside out_field: no asked step to time by.
        index = i
    else:
        index = _drive_index(t, dt, drive_step)
    over = index >= len(profile)
    if np.any(over):
        first = int(np.argmax(np.atleast_1d(over)))
        raise ValueError(
            f"The drive profile has {len(profile)} samples but the step "
            f"ending at t={np.atleast_1d(np.abs(t))[first]:.6g} needs "
            f"{int(np.max(index)) + 1}: give one sample per asked step over "
            "the whole run."
        )
    return profile[index]


def _member_scales(rate: Any, batch: tuple, grid_rank: int, dtype: Any) -> np.ndarray:
    """Return a drive's rate as add_to_component takes it, on the host.

    Args:
        rate (Any): One value, or one per member shaped against a component,
            ``(..., 1, 1)`` broadcasting to ``(*batch, 1, 1)``.
        batch (tuple): The field's batch shape.
        grid_rank (int): Number of grid axes.
        dtype (Any): The field's complex dtype.

    Returns:
        np.ndarray: The rate as dtype: 0-d if it is one value, else of shape batch.
    """
    if np.ndim(rate) == 0:
        # complex() reads a device scalar too, as the product with it did.
        return np.asarray(complex(rate), dtype)
    else:
        members = np.broadcast_to(rate, batch + (1,) * grid_rank)
        return members.reshape(batch).astype(dtype)


class DDGPE(CNLSE):
    """A class to solve the 2D driven dissipative Gross-Pitaevskii equation.

    The exciton and cavity equations are Eq. (1.87) of [1]_, here in the frame
    of the pump and with a cross term ``g12`` and a saturation added. Its
    Table 2.1 gives the parameters in ps, µm and meV over hbar.

    References:
        .. [1] K. Guerrero-Feuillet, "Rotational superradiance in a polariton
           quantum fluid", PhD thesis, Sorbonne Université, 2026.
           https://theses.hal.science/tel-05677012
    """

    # A polariton density on a time axis, with the two components named for
    # the exciton and the cavity. Everything else about the plot is CNLSE's.
    _plot_density_scale = 1.0
    _plot_density_label = "Density"
    _plot_axis_symbol = "t"
    _plot_axis_unit = "ps"
    _plot_axis_format = "g"
    _plot_components = (r"\psi_x", r"\psi_c")
    # Polariton physics on CNLSE's terms, sharing its storage. g carries the
    # sign: the two parametrisations write the interaction term opposite ways,
    # and the kernels want CNLSE's.
    gamma = Parameter("alpha", "Exciton losses in 1/ps.")
    gamma2 = Parameter("alpha2", "Cavity losses in 1/ps.")
    g = Parameter("n2", "Intra-component interaction in rad µm^2/ps.", scale=-1)
    g12 = Parameter("n12", "Inter-component interaction in rad µm^2/ps.")
    T = Parameter("L", "Total propagation time in ps.")

    # gamma, gamma2, g and g12 are not listed: views onto alpha, alpha2, n2, n12,
    # which the inherited tuples already carry, and transferring the same
    # storage twice would convert it twice.
    _gpu_param_attrs = (
        *CNLSE._gpu_param_attrs,
        "omega",
        "k_z",
        "omega_exc",
        "omega_cav",
        "detuning",
        "omega_pump",
    )
    # g2 has storage of its own, so it is not covered by the inherited entries.
    # _step_constants passes n2 and n12, not g and g12 (NLSE sign convention).
    _medium_attrs = (*CNLSE._medium_attrs, "g2")
    # omega_pump is worked out from the arguments once, so it travels as set.
    _attribute_parameters = (*CNLSE._attribute_parameters, "g2", "omega_pump")

    # ps and µm, the units of Table 2.1 of the thesis the class cites, with
    # |psi|^2 a density in 1/µm^2. power has none: DDGPE never reads it.
    UNITS: ClassVar[dict[str, Unit]] = {
        "gamma": "1/ps",
        "window": "um",
        "g": "rad*um**2/ps",
        "omega": "rad/ps",
        "T": "ps",
        "omega_exc": "rad/ps",
        "omega_cav": "rad/ps",
        "detuning": "rad/ps",
        "k_z": "1/um",
        "V": "rad/ps",
        "g12": "rad*um**2/ps",
        "Isat": "1/um**2",
        "nl_length": "um",
    }

    @in_units
    def __init__(
        self,
        *,
        gamma: float,
        power: float,
        window: float,
        g: float,
        omega: float,
        T: float,
        omega_exc: float,
        omega_cav: float,
        detuning: float,
        k_z: float,
        V: np.ndarray = None,
        g12: float = 0,
        NX: int = 1024,
        NY: int = 1024,
        Isat: float = np.inf,
        nl_length: float = 0,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the class with all the relevant physical parameters.

        Each argument `UNITS` names also takes a pint quantity, as in `NLSE`.
        pint gives Hz the dimension of rad/ps, so a frequency in Hz is taken
        without its 2 pi: pass ``2 * np.pi * f`` for an argument in rad/ps.

        Args:
            gamma (float): Losses coefficient in 1/ps.
            power (float):
                Not read: a DDGPE run does not normalize its field. No unit, so
                it takes no quantity.
            window (float): Computational window in µm.
            g (float): Interaction parameter in rad µm^2/ps.
            omega (float): Rabi coupling strength in rad/ps.
            T (float): Total propagation time in ps.
            omega_exc (float): Exciton frequency in rad/ps.
            omega_cav (float): Cavity frequency in rad/ps.
            detuning (float): Detuning from lower polariton in rad/ps.
            k_z (float): Longitudinal wavevector in 1/µm.
            V (np.ndarray, optional):
                Potential in rad/ps: it advances the phase by -V t. Defaults to
                None.
            g12 (float, optional):
                Inter component interaction in rad µm^2/ps. Defaults to 0.
            NX (int, optional): Number of points along x. Defaults to 1024.
            NY (int, optional): Number of points along y. Defaults to 1024.
            Isat (float, optional): Saturation density in 1/µm^2, assumed to be the same
                for both components; positive. Defaults to infinity, none.
            nl_length (float, optional):
                Non-local length in µm, of a diffusive non-locality: the
                interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 K^2) in Fourier space. Defaults to 0, local.
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL", "MLX" or "auto" (the installed
                one with the fastest transform at this grid size). Defaults to
                the backend NLSE picked when it was imported.
        """
        # Before the conversions below: -g on a list fails without a name.
        for name, value in (
            ("gamma", gamma),
            ("g", g),
            ("g12", g12),
            ("Isat", Isat),
            ("omega", omega),
            ("V", V),
        ):
            refuse_sequence(name, value)
        super().__init__(
            alpha=gamma,
            power=power,
            window=window,
            n2=-g,
            n12=g12,
            V=V,
            L=T,
            NX=NX,
            NY=NY,
            Isat=Isat,
            nl_length=nl_length,
            wvl=1e-30,
            omega=omega,
            backend=backend,
        )
        self.g2 = 0
        self.k_z = k_z
        self.omega_exc = omega_exc
        self.omega_cav = omega_cav
        self.detuning = detuning
        omega_lp = (omega_exc + omega_cav) / 2 - 0.5 * np.sqrt(
            (omega_exc - omega_cav) ** 2 + (omega) ** 2
        )
        self.omega_pump = omega_lp + detuning
        self.seed()

    def seed(self, seed: int | None = None) -> None:
        """Seed the noise add_noise draws, and restart its sequence.

        One seed draws the same noise, bit for bit, on every backend and across
        a switch of backend, for one field shape and dtype. The draw is added at
        the field's precision, so a complex64 and a complex128 run with one seed
        differ by rounding. numpy's, CuPy's and MLX's global generators do not
        reach it.

        A batch member's noise is not a solo run's with the same seed: one
        add_noise call takes one draw for the whole field, each member on its
        own range of counters.

        ``copy.copy`` and ``copy.deepcopy`` keep the seed and the draw counter, so
        a solver and its copy draw the same noise from there on. Calling seed on
        one of them separates them.

        Args:
            seed (int | None): The generator's key, in [0, 2**64). None, the
                default, takes one from the operating system's entropy.

        Raises:
            TypeError: If seed is not an integer.
            ValueError: If seed is outside [0, 2**64).
        """
        if seed is None:
            key = secrets.randbits(SEED_BITS)
        elif not 0 <= operator.index(seed) < 2**SEED_BITS:
            raise ValueError(f"a noise seed is in [0, 2**{SEED_BITS}), not {seed}")
        else:
            key = operator.index(seed)
        self._noise_seed = key
        # One draw per add_noise call: the generator's counter, so that no two
        # calls share their noise.
        self._noise_draws = 0

    @staticmethod
    def add_noise(
        simu: "DDGPE",
        A: np.ndarray,
        t: float,
        i: int,
        noise: float = 0,
    ) -> None:
        """Add noise to the propagation step.

        Follows the callback convention of NLSE.

        Args:
            simu (DDGPE): DDGPE object.
            A (np.ndarray): Field array.
            t (float): Propagation time in ps.
            i (int): Propagation step.
            noise (float):
                Amplitude of the noise, as a multiple of sqrt(gamma / 4 dX dY).
                Zero, the default, launches nothing but still takes the step's
                draw. Each step adds a Wiener increment: each quadrature has
                standard deviation
                ``noise * sqrt(gamma / (4 dX dY)) * sqrt(dt)``, so a component
                gains ``noise**2 * gamma / (2 dX dY)`` of mean intensity per unit
                time, whatever the step.
        """
        dt = simu._current_delta_z
        if dt is None:
            raise TypeError("add_noise adds a step's noise: no step was taken")
        if not np.any(noise):
            # The draw still advances, so the later steps draw a noisy run's noise.
            simu._noise_draws += 1
            return
        grid_rank = len(simu._last_axes)
        lead = A.shape[: A.ndim - 1 - grid_rank]
        # A Wiener increment's variance, not its deviation, grows with dt.
        increment = np.sqrt(abs(dt))
        area = NOISE_AREA_FACTOR * (simu.delta_X * simu.delta_Y)
        scales = np.empty((*lead, NOISE_COMPONENTS))
        for component, gamma in ((0, simu.gamma), (1, simu.gamma2)):
            # np.asarray: MLX holds a per-member gamma on the device during a run.
            rate = simu._per_component(np.asarray(gamma))
            deviation = noise * np.sqrt(rate / area) * increment
            # One value, or one per member: (B, 1, 1) without its component axis.
            scales[..., component] = np.broadcast_to(
                deviation, lead + (1,) * grid_rank
            ).reshape(lead)
        simu._backend.kernels.add_noise(
            A, grid_rank, scales, simu._noise_seed, simu._noise_draws
        )
        simu._noise_draws += 1

    @staticmethod
    def laser_excitation(
        simu: "DDGPE",
        A: np.ndarray,
        t: float,
        i: int,
        F_pump_r: np.ndarray,
        F_pump_t: np.ndarray,
        F_probe_r: np.ndarray,
        F_probe_t: np.ndarray,
    ) -> None:
        """Add the pump and probe laser.

        This function adds a pump field with a spatial profile F_pump_r and a temporal
        profile F_pump_t and a probe field with a spatial profile F_probe_r and a
        temporal profile F_probe_t. It adds what they drive over the
        ``simu._current_delta_z`` ending at t to the cavity field: out_field
        calls it on each half of every step, before and after it, Strang's
        ``D(dt / 2) S(dt) D(dt / 2)``.

        Args:
            simu (object): The simulation object.
            A (np.ndarray): The field array.
            t (float): The time the half step ends at.
            i (int): The current solver step.
            F_pump_r (np.ndarray):
                The spatial profile of the pump field. `out_field` sends it to
                the device once and holds it read-only until the run ends: a
                drive that changes in space during a run is a
                `laser_excitation` of your own.
            F_pump_t (np.ndarray):
                The temporal profile of the pump field: ``F_pump_t[j]`` is the
                drive during ``[j dt, (j + 1) dt)``, ``dt`` the step out_field was
                asked for (its default if None), before any cap. Each half step
                takes the sample at its midpoint; a profile that ends first
                raises ValueError.
            F_probe_r (np.ndarray):
                The spatial profile of the probe field, held as F_pump_r.
            F_probe_t (np.ndarray):
                The temporal profile of the probe field, sampled as F_pump_t.
        """
        dt = simu._current_delta_z
        if dt is None:
            raise TypeError("laser_excitation adds a step's drive: no step was taken")
        simu._add_drive(
            A,
            [
                (r, -1j * dt * _drive_sample(f, simu._drive_step, t, dt, i))
                for r, f in ((F_pump_r, F_pump_t), (F_probe_r, F_probe_t))
            ],
        )

    def _add_drive(self, A: Any, terms: Any) -> Any:
        """Add each ``(profile, rate)``'s ``rate * profile`` to the cavity of A.

        One profile at a time, through the backend's add_to_component, which
        scales the profile on the device: a rate per member reaches it as one
        number per member, never as grids. One add per profile, not one of
        their sum, keeps the rounding of separate adds.

        Args:
            A (Any): The field, ``(..., 2, NY, NX)``, changed in place.
            terms (iterable): ``(spatial profile, rate)`` pairs, the rate one
                value or one per member, ``(..., 1, 1)``; a rate of 0 is skipped.

        Returns:
            Any: A.
        """
        dtype = self._field_dtype(A)
        grid_rank = len(self._last_axes)
        batch = tuple(A.shape[: A.ndim - 1 - grid_rank])
        for profile, rate in terms:
            if not np.any(rate):
                continue
            if isinstance(profile, np.ndarray):
                profile = self._device_profile(profile, dtype)
            scales = _member_scales(rate, batch, grid_rank, dtype)
            self._backend.add_to_component(A, 1, grid_rank, profile, scales)
        return A

    def _device_profile(self, profile: np.ndarray, dtype: Any) -> Any:
        """Return a spatial profile on the backend, from its copy where one is kept.

        Args:
            profile (np.ndarray): The profile, on the host.
            dtype (Any): The field's complex dtype.

        Returns:
            Any: The profile as dtype, on the backend.
        """
        kept = self._drive_profiles
        if kept is None or (id(profile) not in kept and len(kept) == DRIVE_TERMS):
            # No run keeps it, or it is not the run's pump or probe (a callback's
            # own array): converted as it comes, so the copies stay bounded.
            return self._backend.from_numpy(profile.astype(dtype))
        if id(profile) not in kept:
            # The profile is kept so that its id is not reused within the run,
            # and read-only so that a callback's change raises: it would not be read.
            kept[id(profile)] = (
                profile,
                self._backend.from_numpy(profile.astype(dtype)),
                profile.flags.writeable,
            )
            profile.flags.writeable = False
        return kept[id(profile)][1]

    def _release_drive_profiles(self) -> None:
        """Drop a run's device copies and give the profiles back as they came."""
        for profile, _, writeable in (self._drive_profiles or {}).values():
            profile.flags.writeable = writeable
        self._drive_profiles = None

    def _step_constants(self) -> dict[str, Any]:
        """Override the constants, which DDGPE gives the kernels unconverted.

        CNLSE scales the couplings by ``k / 2 * c * epsilon_0``, the potential
        by ``k / 2`` and the saturation by ``2 / (epsilon_0 * c)``. DDGPE's
        ``k`` comes from a wavelength it supplies only to satisfy the base
        constructor, so that conversion would inflate the interaction rate by
        ~1e26. The losses are CNLSE's, ``gamma2`` being ``alpha2``.
        """
        return {
            **super()._step_constants(),
            "_Isat_conv": self.I_sat,
            "_Isat_conv2": self.I_sat2,
            "_k_half": POTENTIAL_SCALE,
            "_k2_half": POTENTIAL_SCALE,
            # What a native segment reads (NLSE._segment): unconverted, as _g11.
            "_g": self.n2,
            "_g11": self.n2,
            # Both components are the same field at the same energy scale here,
            # so the two cross constants CNLSE splits by k coincide.
            "_g12": self.n12,
            "_g21": self.n12,
            "_g22": self.g2,
        }

    def _operator_key(self) -> tuple:
        """Return what the polariton operator depends on, not k.

        Returns:
            tuple: ``(NX, NY, omega_exc, omega_cav, *omega_pump, k_z)``, with
                each member's omega_pump.
        """
        return (
            self.NX,
            self.NY,
            float(self.omega_exc),
            float(self.omega_cav),
            *np.ravel(self.omega_pump).tolist(),
            float(self.k_z),
        )

    def _branches(self) -> np.ndarray:
        """Return the exciton and cavity branches less the pump frequency.

        Returns:
            np.ndarray: ``(..., 2, NY, NX)``, the exciton's flat; the leading
                axes are a batched omega_pump's.
        """
        cavity = self.omega_cav * np.sqrt(1 + (self.Kxx**2 + self.Kyy**2) / self.k_z**2)
        exciton = np.full_like(cavity, self.omega_exc)
        return np.array([exciton, cavity]) - self.omega_pump

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw DDGPE polariton dispersion operators for RK4."""
        return -1j * self._branches()

    def _dispersion_operator(self) -> np.ndarray:
        """Return the DDGPE polariton dispersion eigenvalues.

        Use the actual polariton branches instead of K^2/(2k): the larger of
        the two pointwise, and of every member's.
        """
        branches = np.abs(self._branches())
        return np.max(branches, axis=tuple(range(branches.ndim - 2)))

    # Its step drives the cavity and adds noise, so it is not a product of
    # the same two operators taken in halves.
    _lie_step_is_strang_body = False

    # The step out_field was asked for, which the drive profiles are sampled
    # by; None outside out_field.
    _drive_step: float | complex | None = None

    # Each spatial profile of DDGPE.laser_excitation, by id, with its device
    # copy and its writeable flag: converted once a run, never per step.
    # None: outside a run, or a custom excitation, which converts what it adds.
    _drive_profiles: dict | None = None

    # The pump and probe of a drive-only run out_field routes to the segment:
    # (pump_r, pump_t, probe_r, probe_t). None: the excitation's own calls.
    _drive: tuple | None = None

    def _drive_args(self, callbacks: list, callback_args: Any) -> tuple | None:
        """Return the drive's arguments if a run is drive-only.

        Args:
            callbacks (list): The callbacks out_field would run, the excitation first.
            callback_args (Any): The callbacks' arguments, as given to out_field.

        Returns:
            tuple or None: The excitation's 4-tuple of pump and probe arguments where
                the run has no other callback and the profiles are 1-D; None where
                out_field calls the excitation itself.
        """
        if callbacks != [DDGPE.laser_excitation]:
            return None
        if not isinstance(callback_args, (list, tuple)) or len(callback_args) != 1:
            return None
        args = callback_args[0]
        if not isinstance(args, tuple) or len(args) != DRIVE_ARGS:
            return None
        _, pump_t, _, probe_t = args
        if all(isinstance(f, np.ndarray) and f.ndim == 1 for f in (pump_t, probe_t)):
            return args
        return None

    def _segment_drive(
        self, start: float, n_steps: int, delta_z: float
    ) -> Drive | None:
        """Return the drive of a segment, sampled for each half of its steps.

        Each half kick is ``-i (dt / 2)`` times the profile's sample at the half
        step's midpoint, as laser_excitation takes it over that half.

        Args:
            start (float): Time the segment starts at, in ps.
            n_steps (int): Number of whole steps in the segment.
            delta_z (float): Step length, signed.

        Returns:
            Drive or None: The segment's drive, None where out_field did not route
                the drive to the backend.
        """
        if self._drive is None:
            return None
        pump_r, pump_t, probe_r, probe_t = self._drive
        half = HALF_KICK * delta_z
        ends = abs(start) + abs(half) * np.arange(1, 2 * n_steps + 1)
        halves = np.empty((2 * n_steps, DRIVE_TERMS), dtype=complex)
        for t, f in enumerate((pump_t, probe_t)):
            halves[:, t] = (
                -1j * half * _drive_sample(f, self._drive_step, ends, half, 0)
            )
        opening, kicks = halves[0::2], halves[1::2].copy()
        kicks[:-1] += opening[1:]  # a step's closing half and the next's opening
        profiles = (pump_r, probe_r)
        return Drive(
            profiles=profiles,
            opening=opening,
            kicks=kicks,
            add=lambda A, row: self._add_drive(A, zip(profiles, row)),
        )

    def _default_delta_z(
        self,
        A: np.ndarray,
        method: Method = Method.SPLIT_STEP,
        z: float | None = None,
        rates: dict[str, float] | None = None,
    ) -> float:
        """Return the solver's default step, kept as the drive's sampling step.

        Args:
            A (np.ndarray): Field, as for the parent.
            method (Method, optional): Integration method, as for the parent.
            z (float, optional): Total time, as for the parent.
            rates (dict, optional): The field's rates, as for the parent.

        Returns:
            float: The parent's default step.
        """
        delta_z = super()._default_delta_z(A, method, z, rates)
        self._drive_step = delta_z
        return delta_z

    def out_field(
        self,
        E_in: np.ndarray,
        t: float,
        laser_excitation: Callable | None,
        delta_z: float | None = None,
        plot: bool = False,
        splitting: Splitting = Splitting.LIE,
        verbose: bool = True,
        callback: list[Callable] | Callable | None = None,
        callback_args: list[tuple] | tuple | None = None,
    ) -> np.ndarray:
        """Propagate a field to time T.

        Args:
            E_in (np.ndarray): Input field where E_in[0] is the exciton field and
                E_in[1] is the cavity field.
            t (float): Time to propagate to in ps.
            laser_excitation (callable or None):
                The pump and probe, called on each half of every step, before
                and after it, with ``_current_delta_z`` the half step and t
                where that half ends; the callbacks see the field after the
                second. None uses `DDGPE.laser_excitation`. Either way its
                arguments are the first tuple of `callback_args`.
            delta_z (float, optional):
                Time step. Defaults to None, meaning the solver derives one from
                the field.
            plot (bool, optional): Whether to plot the results. Defaults to False.
            splitting (Splitting, optional):
                Splitting scheme, as in `NLSE.out_field`. Defaults to
                ``Splitting.LIE``.
            verbose (bool, optional): Whether to print the time the run took.
                Defaults to True.
            callback (list[callable] or callable, optional): A list of functions
                to execute at every solver step. Defaults to None.
            callback_args (list[tuple], optional):
                One tuple of arguments per callback, the excitation's first.
                Defaults to None.

        Returns:
            np.ndarray: Propagated field.
        """
        excitation = (
            self.laser_excitation if laser_excitation is None else laser_excitation
        )
        # A new list, so the caller's own can be passed again unchanged.
        if callback is None:
            callbacks = [excitation]
        elif callable(callback):
            callbacks = [excitation, callback]
        else:
            callbacks = [excitation, *callback]
        try:
            # None asks for the default, which _default_delta_z records instead.
            self._drive_step = delta_z
            if excitation is DDGPE.laser_excitation:
                self._drive_profiles = {}
            drive = self._drive_args(callbacks, callback_args)
            if drive is not None:
                self._drive = drive
                callbacks, callback_args = None, None
            else:
                given = callback_args if callback_args else [()] * len(callbacks)
                if len(given) != len(callbacks):
                    raise ValueError(
                        f"{len(given)} callback_args for {len(callbacks)} callbacks, "
                        "the excitation's first"
                    )
                else:
                    self._excitation = (excitation, given[0])
                    callbacks, callback_args = callbacks[1:] or None, given[1:] or None
            return super().out_field(
                E_in=E_in,
                z=t,
                delta_z=delta_z,
                plot=plot,
                splitting=splitting,
                verbose=verbose,
                normalize=False,
                callback=callbacks,
                callback_args=callback_args,
            )
        finally:
            self._drive_step = None
            self._release_drive_profiles()
            self._drive = None
            self._excitation = None
