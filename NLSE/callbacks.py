import functools
import inspect
import math
import operator
import threading
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from .backends.backend import Method, Splitting
from .backends.cpu_tuning import available_threads
from .solvers.chi_medium import ChiTable
from .solvers.cnlse import CNLSE
from .solvers.ddgpe import checked_seed
from .solvers.nlse import NLSE, STEP_ROUNDOFF
from .solvers.nlse_radial import NLSE_radial
from .solvers.run import StepFactory, trial_steps

if TYPE_CHECKING:
    from alkalichi.ballistic import PlaneGrid, RadialGrid
    from alkalichi.nonlocal_chi import NonlocalMedium, TwoBeamMedium

# Steps per nonlinear length that adapt_delta_z aims at, dimensionless. A
# heuristic, not a derived value (commit bc56be6).
STEPS_PER_NONLINEAR_LENGTH = 12
# Default floor of adapt_delta_z_to_error, as a fraction of the medium length,
# or of the run for a solver that has none. Dimensionless; a choice.
MIN_STEP_FRACTION = 1e-5
# Order of the Strang splitting adapt_delta_z_to_error's trial steps run.
STRANG_ORDER = 2
# Transverse axes NonlocalChi reads: alkalichi's tier 2 takes a plane I(x, y),
# so NLSE's field, not NLSE_1d's line.
PLANE_AXES = 2
# What installs alkalichi (not on PyPI), for the error when it is missing.
ALKALICHI_INSTALL = (
    "uv sync --group alkalichi, or "
    "pip install git+https://github.com/taladjidi/alkalichi"
)
# Where in a slab NonlocalChi solves its chi, a fraction of the slab: the middle,
# the one point a frozen chi is O(dz^2) from (alkalichi.reference.SLAB_MIDDLE).
SLAB_MIDDLE = 0.5
# chi_map's methods NonlocalChi asks for where alkalichi built them (its
# nonlocal_chi.SLAB_LIBRARIES), the first one built: the plane slab solve on
# the Metal GPU, else on the CUDA GPU. On a radius the CUDA one alone: the CPU
# library beats Metal there (docs/optimization-log.md).
METAL_METHOD = "metal"
CUDA_METHOD = "cuda"
GPU_METHODS = (METAL_METHOD, CUDA_METHOD)
RADIAL_GPU_METHODS = (CUDA_METHOD,)
# chi_map's CPU solves: its library where alkalichi built it, else its JAX
# GMRES. Named, as chi_map's own default may be a GPU solve.
NATIVE_METHOD = "native"
JAX_METHOD = "jax"
# The backend whose fields chi_map's "cuda" solve reads and writes on the device:
# CuPy's arrays carry __cuda_array_interface__ (alkalichi.nonlocal_chi.chi_map).
# chi_maps reads there and answers on the host.
DEVICE_CHI_BACKEND = "CUPY"
# The advice out_field gives on a complex128 Strang run (NLSE._warn_about_splitting),
# a regex: NonlocalChi's first predictor runs Strang whatever the run takes, so the
# advice is not about the user's run.
STRANG_ADVICE = r"splitting=Splitting\.STRANG on a complex128 field"
# out_field's defaults, read from it: NonlocalChi settles the run's step before it.
OUT_FIELD_DEFAULTS = {
    name: parameter.default
    for name, parameter in inspect.signature(NLSE.out_field).parameters.items()
}
# The most runs carrying the first middle: each carry after the first lowers the
# step under CAPPED_STEP_FRACTION (0.9, step_size.py) of the last, so 8 take it
# under 0.9^7 = 0.48 of the first.
FIRST_MIDDLE_CARRIES = 8
# A coarse medium's axis is the solver's every f-th point to this many eps of the
# solver's axis dtype times max|x|: each coordinate rounds by <= eps max|x| / 2
# (alkalichi.ballistic.AXIS_ULPS, which rebuilds a float32 axis in float64).
COARSE_AXIS_ULPS = 4.0
# How far past the table's top node an intensity may sit unwarned: a float32
# intensity built at the node rounds to within 1e-7 of it.
TABLE_TOP_RTOL = 1e-6
# A slab is dark, its chi left at chi(0) unsolved, when its power is under
# this share of its member's at the run's start. The dead tail of a -0.25 GHz
# march sits at 1.4e-15 of it, its last lit slab at 1.25e-5
# (docs/optimization-log.md, "NonlocalChi leaves dark slabs unsolved").
DARK_SHARE = 1e-12
# Points a side of the blocks a host plane is turned in, and rows of a thread's
# block: the fastest of 32 to 256 at 2048² (M3 Max, benchmarks/chi_turn.py; in
# docs/optimization-log.md, "NonlocalChi turns its host planes over threads").
TURN_BLOCK = 256


def sample(
    simu: NLSE,
    A: np.ndarray,
    z: float,
    i: int,
    save_every: int,
    E_samples: np.ndarray,
) -> None:
    """Save samples of the field.

    This callback will save samples every save_every steps into the E_samples
    array. The run takes the steps between two samples in one launch.

    Args:
        simu (NLSE): Simulation object.
        A (np.ndarray): The current field.
        z (float): The current propagation distance.
        i (int): Step number.
        save_every (int): Steps between two samples.
        E_samples (np.ndarray): Array to store the samples.
    """
    if i % save_every == 0:
        # A is whatever the backend holds; assigning into E_samples copies it,
        # and A.copy() would fail on mlx arrays, which have none.
        E_samples[i // save_every] = simu._as_host_array(A)


def norm(
    simu: NLSE,
    A: np.ndarray,
    z: float,
    i: int,
    save_every: int,
    norms: np.ndarray,
) -> None:
    """Save the norm of the field.

    This callback will save the norm of the field every save_every steps into the
    norms array. The run takes the steps between two samples in one launch.

    Args:
        simu (NLSE): Simulation object.
        A (np.ndarray): The current field.
        z (float): The current propagation distance.
        i (int): Step number.
        save_every (int): Steps between two samples.
        norms (np.ndarray): Array to store the norms.
    """
    if i % save_every == 0:
        # Reduced where the field is, in float64: one number crosses.
        norms[i // save_every] = simu._field_norm(A)


def _steps_to_save(
    simu: NLSE, z: float, i: int, save_every: int, saved: np.ndarray
) -> int:
    """Return the steps from step i to the next one saved, itself counted.

    The ``steps_ahead`` of ``sample`` and ``norm``.

    Args:
        simu (NLSE): Simulation object.
        z (float): Where the next step starts.
        i (int): The next step's number.
        save_every (int): Steps between two samples.
        saved (np.ndarray): Where the callback stores them.

    Returns:
        int: At least 1, up to the next multiple of save_every.
    """
    return -i % operator.index(save_every) + 1


# setattr: ty refuses the attribute's assignment on a function.
setattr(sample, "steps_ahead", _steps_to_save)
setattr(norm, "steps_ahead", _steps_to_save)


def adapt_delta_z(
    simu: NLSE,
    A: np.ndarray,
    z: float,
    i: int,
    update_every: int,
    delta_z: list,
) -> float | None:
    """Update the simulation step size.

    This callback will update the simulation step size every update_every steps by
    computing the nonlinear refractive index change and adjusting the step size
    accordingly. Never past the largest step the run's scheme allows: the
    split-step limit, divided by 1.7 under Yoshida, or RK4's stability limit.
    ``adapt_delta_z_to_error`` is held to the same cap.

    A callback changes the step by returning it. The loop rebuilds the
    propagator to match before taking the next step; assigning the step
    somewhere would leave the propagator built from the previous one, and the
    linear part would advance by the wrong distance.

    Args:
        simu (NLSE): Simulation object.
        A (np.ndarray): The current field.
        z (float): The current propagation distance.
        i (int): Step number.
        update_every (int): Update the step size every update_every steps.
        delta_z (list): A list to store the size of the steps.

    Returns:
        float or None:
            The new step, on the steps where it is updated, else None. None too
            where nothing turns the phase (no interaction, or past the medium):
            the step in force stands.
    """
    delta_z.append(simu._current_delta_z)
    if i % update_every != 0:
        return None
    # The solver's own phase rate: k n2 I for NLSE, with the cross coupling for
    # the coupled solvers, and g n for GPE, whose k, n2 and optical intensity
    # are not physical quantities.
    peak, rates = simu._peak_and_rates(A)
    if peak == 0:
        # The nonlinear length is infinite, which is not a step.
        return None
    return min(1 / (STEPS_PER_NONLINEAR_LENGTH * peak), simu._max_dz_in_force(A, rates))


def _trial_propagation(simu: NLSE, A: np.ndarray, step: float, count: int):
    """Propagate a copy of the field for a few steps, leaving the run alone.

    Args:
        simu (NLSE): Simulation object.
        A (np.ndarray): Current field. Not modified.
        step (float): Step to take.
        count (int): How many of them.

    Returns:
        Any: The trial field, left where it was computed. Bringing it back would
            cost more than the steps it took.
    """
    dtype = simu._field_dtype(A)
    trial = simu._backend.copy_field(A)
    scratch = simu._backend.allocate_field(trial.shape, simu._real_dtype(dtype))
    method = Method.SPLIT_STEP
    steps = StepFactory(simu, method, Splitting.STRANG, [trial], scratch, simu.V)
    with simu._trial_state_kept(), simu._stepping_by(step, dtype, method):
        return trial_steps(steps, step, count)


def adapt_delta_z_to_error(
    simu: NLSE,
    A: np.ndarray,
    z: float,
    i: int,
    tolerance: float = 1e-4,
    update_every: int = 20,
    bounds: tuple = (0.5, 2.0),
    safety: float = 0.9,
    min_step: float | None = None,
    delta_z: list | None = None,
) -> float | None:
    """Set the step from a measured local error, not from a heuristic.

    ``adapt_delta_z`` reads the step off a phase rate, which says nothing
    about the error the splitting makes. This measures it: every
    ``update_every`` steps it takes the same distance twice, once whole
    and once in halves. For a method of order p their difference is
    the local error to within a constant, and the step that would have hit
    the tolerance follows from it:

        h_new = h * (tolerance / error) ** (1 / (p + 1))

    with p = 2: the trial steps are Strang's, whatever scheme the run takes.
    Only the cap follows the scheme.

    It costs three extra steps each time it fires, 15% at the default
    ``update_every``, and as a callback it puts the run on the loop that
    dispatches per step. The smallest step is not the most accurate one:
    on a complex64 beam under Strang, going from 0.1 to 0.05 rad per step
    raised the error 1.4 times, for twice the steps (CPU of the Ryzen 3 4100
    box, 256², 2026-12-08, 3f8a5db8; docs/optimization-log.md, "Doing less
    work").
    docs/numerical_methods.md, "A step driven by a measured error", gives
    the limits on the tolerance.

    Args:
        simu (NLSE): Simulation object.
        A (np.ndarray): The current field.
        z (float): The current propagation distance.
        i (int): Step number.
        tolerance (float): Relative local error to aim for.
        update_every (int): Measure every this many steps.
        bounds (tuple):
            Smallest and largest factor by which one adjustment may change the
            step. Keeps a single noisy measurement from moving it far.
        safety (float):
            Factor applied to the suggested step, so that aiming at the tolerance
            does not repeatedly overshoot it.
        min_step (float, optional):
            Smallest step to shrink to, in metres. Defaults to a hundred
            thousandth of the medium length, or of the run for a solver without
            one (GPE). **A tolerance below the arithmetic floor
            cannot be met at any step**, and without this the controller answers
            one it cannot reach by halving for ever: the run does not diverge, it
            simply never ends.
        delta_z (list, optional):
            Appended with the step in force at each call, for plotting after.

    Returns:
        float or None: The size of the new step, on the steps where it is measured, else
            None. The loop gives it the sign of the run.
    """
    # Not the step just taken: one cut to land on L or z is a sliver, and a
    # proposal scaled from it takes several steps to grow back.
    step = simu._step_in_force
    if delta_z is not None:
        delta_z.append(step)
    if i % update_every != 0 or step is None:
        return None

    whole = _trial_propagation(simu, A, step, 1)
    halves = _trial_propagation(simu, A, step / 2, 2)
    # Reduced where the fields already are: only the two scalars cross, and
    # only the step that comes out of them has to reach the host at all,
    # because the host is what rebuilds the propagator. Bringing both fields
    # back for a numpy norm instead cost 45% of the step on CUPY.
    scale = simu._backend.norm(halves)
    if scale == 0:
        return None
    error = simu._backend.norm(whole - halves) / scale
    # Capped at the physical limit: in complex64 the error estimate can read
    # round-off as no error at all, so any tolerance above that floor keeps doubling
    # the step. The cap follows the current field and tightens as a beam focuses.
    cap = simu._max_dz_in_force(A)
    # Absolute, not relative to the step in force: a relative floor shrinks with
    # the step and never binds. Not the round-off optimum either, which is far too
    # coarse on a field with spectral content (see DEFAULT_PHASE_PER_STEP).
    length = float(simu.L) or abs(simu._run_distance)
    floor = min(min_step if min_step is not None else length * MIN_STEP_FRACTION, cap)
    if error == 0:
        return float(min(abs(step) * bounds[1], cap))

    factor = safety * (tolerance / error) ** (1.0 / (STRANG_ORDER + 1))
    # A size: the floor and the cap are sizes, and a backward step is negative.
    proposed = abs(step) * float(np.clip(factor, *bounds))
    return float(min(max(proposed, floor), cap))


class NonlocalChi:
    """alkalichi's tier-2 nonlocal chi(x, y), one slab of the medium at a time.

    The medium is frozen over each slab at the total chi
    ``alkalichi.nonlocal_chi.chi_map`` gives for the intensity at the slab's
    middle, and applied as ``V = chi - Re chi(0)`` (``NLSE.set_medium``); chi is
    0 at pixels outside the cell, where there is no vapour. This is the lagged
    midpoint of ``alkalichi.reference.march``, for one solve a slab: a copy of
    the field at the slab's start is carried to its middle under the previous
    slab's chi, Strang at the step in force, the slab's chi is solved from that
    copy's intensity, and the copy is dropped. The first slab's previous chi is
    solved from the field the run starts from.

    A slab ends at the first step end ``slab_length`` or more past its start,
    so it is a length in z whatever the step does: at a step that does not
    divide it, whole steps past ``slab_length``. The middle is half that, cut
    at L or the run's end, from the step in force at the slab's start; a step a
    callback asks for later, at that step's end included, moves the slab's end
    and not its middle, which is then O(slab_length) off. At a constant step
    the scheme is second order in the slab stepped over. The run's step is settled once, as
    ``NLSE.out_field`` settles it, under the first slab's chi, and its first
    middle carried at it; a later slab's chi does not lower it.

    A medium on ``plane_grid(simu.X[::f], simu.Y[::f], cell_radius)`` is solved
    f times coarser a side, f the ratio of the solver's points to the medium's
    along each axis: chi_map takes the solver's intensity, solves the
    populations on the medium's window from every f-th pixel and reads chi out
    at each of the solver's pixels (alkalichi's docs/how-to/nonlocal-slab.md,
    "Read chi out on a finer grid"). f = 2 is safe on vortex planes, f = 4 is
    about a per cent off at the cores, f = 8 is for smooth beams only; keep
    f = 1 while the beam is lit at the window's edge. What f saves and costs:
    docs/how-to/nonlocal-chi.md, "Solve chi on a coarser grid".

    The solve is alkalichi's Metal one (``method="metal"``) on a plane wherever
    alkalichi built it, else its CUDA one (``method="cuda"``) wherever built,
    else its CPU one: the library (``method="native"``), or the JAX solve where
    that is not built. On a radius Metal is skipped, as the library is faster
    there. A medium whose collisions redraw v_z
    (``Transport.axial_redistribution``) takes the JAX solve, the only one that
    has it. Under a CUPY solver the one-beam CUDA solve reads the intensity and
    writes chi on the device: nothing crosses.

    A beam brighter than the top node of alkalichi's pumping table reads chi at
    that node (alkalichi clamps the intensity): the first such solve of a run
    warns. Build the table past the beams' peaks.

    A slab whose power, over the whole window, is under ``DARK_SHARE`` of
    its member's at the run's start is dark: nothing is solved, its chi is
    chi(0), the linear medium, and the member's slab state is kept. Two
    beams are dark only when both lines are.

    Each member of a batch keeps its own slab state, the next solve's warm
    start. ``out_field`` runs the solver's, with the adapter as its last
    callback: chi_map runs synchronously, while the solver waits. Its
    ``steps_ahead`` counts the steps to the next slab's end, so a run whose
    other callbacks have it too (or that has none) takes the steps between
    in one launch; the field is the one a step a call gives, bit for bit
    where the backend steps a run as its steps one by one.

    Two beams, a D2 fluid and a D1 defect (alkalichi's ``TwoBeamMedium``), run
    in a `CNLSE`, the fluid its first component at k, the defect its second
    at k2: each slab's chi of both lines comes from one
    ``alkalichi.nonlocal_chi.chi_maps`` solve of both intensities, and is
    applied as ``V = chi_D2 - Re chi_D2(0)`` and ``V2 = chi_D1 - Re chi_D1(0)``
    (``CNLSE.set_medium``). chi_maps takes the same solve as chi_map; the
    medium is on the solver's own grid, and ``undersampling = f`` solves the
    populations on every f-th point and reads chi out on the solver's grid
    (alkalichi's ``chi_maps(..., undersampling=f)``). ``restriction`` says what
    the coarse solve takes of the intensities, their value at those points or
    their average about them. Under a device
    solver the intensities come down and both chi go up once a slab; under
    CUPY the rest of the slab's work, V and V2 included, stays on the device.

    Args:
        medium (NonlocalMedium or TwoBeamMedium): alkalichi's medium, built on
            ``plane_grid(simu.X[::f], simu.Y[::f], cell_radius)``, f = 1 for the
            solver's own grid; f may differ between x and y, and is 1 for two
            beams.
        slab_length (float): Shortest slab, m; ``math.inf`` for one slab.
        undersampling (int): Two beams only: the populations are solved on
            every undersampling-th point of the medium's grid, chi read out
            on all of it; it divides NX and NY. 1 solves on the grid itself.
            Keep the coarse pixel at or below half the narrowest waist. The
            last undersampling - 1 pixels of each axis lie past the coarse
            window: keep the beams dark at the window's edge.
        restriction (str): One of alkalichi's ``RESTRICTIONS``, what an
            undersampled solve takes of the intensities: ``"sampled"``,
            their value at every undersampling-th point, or ``"averaged"``,
            their mean over the points within undersampling / 2 of it along
            each axis (those at undersampling / 2 at half weight, periodic in
            the window). ``"averaged"`` keeps a beam about one coarse pixel
            wide on its place through a propagation; on one slab
            ``"sampled"`` has the lower error. No effect at undersampling 1.
        n_threads (int or None): Host threads of the library solves, passed
            to alkalichi's ``chi_map`` and ``chi_maps``. ``None`` (the
            default) keeps alkalichi's: one per CPU this process may run
            on. The ``"jax"`` solve ignores it.

    Raises:
        ModuleNotFoundError: Without alkalichi.
        ValueError: If slab_length is not positive, a two-beam medium is
            not on a plane grid, or undersampling is not a whole number of at
            least 1, or is above 1 for one beam, or restriction is
            not one of alkalichi's, or n_threads is not ``None`` or a whole
            number of at least 1.
    """

    # the run's: whether the solver's and alkalichi's planes are each other's transpose
    _turns: bool

    def __init__(
        self,
        medium: "NonlocalMedium | TwoBeamMedium",
        slab_length: float,
        undersampling: int = 1,
        restriction: str = "sampled",
        n_threads: int | None = None,
    ) -> None:
        alkalichi = _alkalichi_nonlocal_chi()
        self._chi_map, self._fine_mask = alkalichi.chi_map, alkalichi.fine_mask
        self._chi_maps, self._lines = alkalichi.chi_maps, alkalichi.TWO_BEAM_LINES
        self._two_beams = isinstance(medium, alkalichi.TwoBeamMedium)
        self._table_tops = _table_tops(medium.table, two_beams=self._two_beams)
        # The first GPU solve alkalichi has (timings: docs/optimization-log.md);
        # None where it has none, or once one failed: the CPU solve's turn.
        # A redrawn v_z is the JAX solve's alone.
        redrawn = medium.transport.axial_redistribution
        on_plane = len(medium.grid.window_shape()) == PLANE_AXES
        methods = GPU_METHODS if on_plane else RADIAL_GPU_METHODS
        built = (m for m in methods if alkalichi.SLAB_LIBRARIES[m].available())
        self._method = None if redrawn else next(built, None)
        has_native = alkalichi.SLAB_LIBRARIES[NATIVE_METHOD].available()
        self._cpu_method = NATIVE_METHOD if has_native and not redrawn else JAX_METHOD
        if not slab_length > 0:
            raise ValueError(f"slab_length must be > 0 m, not {slab_length}")
        elif self._two_beams and len(medium.grid.window_shape()) != PLANE_AXES:
            raise ValueError(
                f"a two-beam medium takes plane_grid(simu.X, simu.Y, cell_radius), "
                f"not a {type(medium.grid).__name__}: NLSE_radial carries one beam"
            )
        elif (
            not isinstance(undersampling, (int, np.integer))
            or isinstance(undersampling, bool)
            or undersampling < 1
        ):
            raise ValueError(
                f"undersampling must be a whole number >= 1, not {undersampling!r}"
            )
        elif undersampling > 1 and not self._two_beams:
            raise ValueError(
                "undersampling is two beams' option: coarsen one beam by its "
                "medium's grid, plane_grid(simu.X[::f], simu.Y[::f], cell_radius)"
            )
        elif restriction not in alkalichi.RESTRICTIONS:
            raise ValueError(
                f"restriction must be one of {alkalichi.RESTRICTIONS}, "
                f"not {restriction!r}"
            )
        else:
            _check_n_threads(n_threads)
        self.medium = medium
        self.slab_length = slab_length
        self.undersampling = int(undersampling)
        self.restriction = restriction
        self.n_threads = None if n_threads is None else int(n_threads)
        self._axes = len(medium.grid.window_shape())  # 2 on a plane, 1 on a radius
        self._outside = np.zeros((0, 0), dtype=bool)  # the run's: on its grid
        self._past_table_warned = False  # the run's: one warning a run
        self._states: list = []  # each member's last SlabState
        # the members' powers at the run's start, W
        self._entrance_powers: np.ndarray | None = None
        self._area: Any = 1.0  # the run's: m^2 a pixel, or each node's on a radius
        self._slab_end = 0.0  # |z| from which the next step end starts a slab

    def out_field(
        self,
        simu: NLSE,
        E_in: Any,
        z: float,
        *,
        normalize: bool = True,
        callback: list[Callable] | Callable | None = None,
        callback_args: list[tuple] | tuple = (),
        **kwargs: Any,
    ) -> Any:
        """Propagate E_in over z in the nonlocal medium: ``simu.out_field``'s run.

        The run's step is settled first, as ``simu.out_field`` settles it (given
        or derived, then capped) under the first slab's previous chi, solved
        from the field the run starts from (normalized here if asked); a run of
        its own at that step, Strang without the callbacks, carries a copy of
        the field to the first slab's middle. If the middle's chi caps the step
        lower, the copy is carried again at that step, until the step holds;
        the run takes it. At z = 0 there is no step and nothing is solved. The
        potential is cleared when the run ends, however it ends.

        Args:
            simu (NLSE): The solver: a plane, at the medium's wavelength, with no
                medium of its own (n2, alpha, Isat, nl_length, V, chi table);
                for two beams a `CNLSE`, k at D2 and k2 at D1, with none
                either (n12, n22, alpha2, Isat2, V2).
            E_in (Any): The field, ``(*batch, NY, NX)``, or ``(*batch, 2, NY,
                NX)`` for two beams, in V/m (``I = c epsilon_0 / 2 |E|^2``)
                once normalized.
            z (float): Propagation distance, m.
            normalize (bool): Scale E_in to ``simu.power`` first.
            callback (callable, list of callable, or None): The run's other
                callbacks, called before this one's. They see the run's steps
                alone, never the predictions'.
            callback_args (tuple or list of tuples): Their arguments.
            **kwargs (Any): ``simu.out_field``'s other arguments.

        Returns:
            Any: The field at z, as ``simu.out_field`` returns it.

        Raises:
            NotImplementedError: For a coupled solver or GPE, or for two beams
                a solver other than CNLSE.
            ValueError: For a solver off a plane, with a medium of its own, or
                at another wavelength than the medium, a field off its grid, or
                a medium off its every f-th point, or two beams' coarser, or
                an undersampling that does not divide the solver's sizes.
            TypeError: For a field that is not complex64 or complex128, or a
                keyword ``simu.out_field`` does not take.
            RuntimeError: If a slab's solve does not converge, or the first
                slab's step does not settle.
        """
        factors = self._check_solver(simu)
        _check_keywords(kwargs)
        delta_z = kwargs.pop("delta_z", OUT_FIELD_DEFAULTS["delta_z"])
        scheme = _scheme(kwargs)
        simu._check_run(E_in, z, delta_z, *scheme)
        if z == 0:  # no step: no medium to solve
            return simu.out_field(
                E_in,
                z,
                delta_z=delta_z,
                normalize=normalize,
                callback=callback,
                callback_args=callback_args,
                **kwargs,
            )
        field = simu._broadcast_to_run_batch(E_in)
        # Unnormalised, the field is in V/m as given.
        if normalize:
            field = _normalized(simu, field)
        self._open_slabs(simu, field.shape, factors)
        callbacks, args = _after(callback, callback_args, self)
        try:
            on_backend = simu._on_backend(field)
            self._set_chi(simu, on_backend)  # the previous chi of the first slab
            step = self._set_first_slab(simu, on_backend, z, delta_z, scheme)
            return simu.out_field(
                field,
                z,
                delta_z=step,
                normalize=False,
                callback=callbacks,
                callback_args=args,
                **kwargs,
            )
        finally:
            _clear_medium(simu)

    def _check_solver(self, simu: NLSE) -> tuple[int, ...]:
        """Refuse a solver the medium cannot be the whole medium of.

        Args:
            simu (NLSE): The solver.

        Returns:
            tuple[int, ...]: How many solver pixels a medium's pixel spans,
            ``(fy, fx)`` on a plane, ``(1,)`` on a radius.

        Raises:
            NotImplementedError: For a coupled solver or GPE, or for two beams
                a solver other than CNLSE.
            ValueError: For a solver off the medium's grid kind, with a medium
                of its own, or at another wavelength than the medium, a medium
                off its every f-th point, two beams' coarser, or a radial
                medium off the solver's nodes, or an undersampling that does
                not divide the solver's sizes.
        """
        if self._two_beams:
            _check_two_beam_solver(simu)
            assert isinstance(simu, CNLSE), "_check_two_beam_solver's"
            simu._check_chi_wavelengths(
                *(self.medium.wavelength[line] for line in self._lines)
            )
        else:
            _check_tier_two_solver(simu, self._axes)
            simu._check_chi_wavelength(self.medium.wavelength)
        if self._axes == 1:
            assert isinstance(simu, NLSE_radial), "_check_tier_two_solver's"
            return _radial_factors(self.medium.grid, simu)
        else:
            factors = _coarsening(self.medium.grid, simu)
        if self._two_beams and factors != (1, 1):
            raise ValueError(
                f"a two-beam medium is built on the solver's own grid, not every "
                f"{factors} points: undersampling=f solves it coarser"
            )
        elif self._two_beams and (
            simu.NX % self.undersampling or simu.NY % self.undersampling
        ):
            raise ValueError(
                f"undersampling = {self.undersampling} does not divide the "
                f"solver's {simu.NY} x {simu.NX} points"
            )
        return factors

    def _open_slabs(
        self, simu: NLSE, shape: tuple[int, ...], factors: tuple[int, ...]
    ) -> None:
        """Start a run's slab state: a warm start and an entrance power per member, the areas, the wall's mask, the first slab's end.

        Args:
            simu (NLSE): The solver.
            shape (tuple[int, ...]): Shape of the run's field, ``(*batch, NY, NX)``,
                ``(*batch, 2, NY, NX)`` for two beams, ``(*batch, NX)`` on a radius.
            factors (tuple[int, ...]): The medium's coarsening, ``(fy, fx)``, or
                ``(1,)`` on a radius.
        """
        member_axes = len(shape) - self._axes - simu._component_axes
        self._states = [None] * math.prod(shape[:member_axes])
        self._entrance_powers = None
        if self._axes == 1:
            assert isinstance(simu, NLSE_radial), "_check_solver's"
            area = simu.node_area  # m^2 a node
            # fine_mask refuses a radial grid: its nodes are the solver's.
            radii = self.medium.grid.r
            outside = ~(radii < self.medium.transport.cell_radius)
            self._turns = False  # one axis
        else:
            area = simu._norm_grid_factor  # m^2 a pixel, the solver's
            # fine_mask takes (fx, fy) and indexes [ix, iy], the solver [iy, ix].
            outside = ~self._fine_mask(self.medium, factors[::-1]).T
            grid = self.medium.grid
            same_grid = factors == (1, 1) and self.undersampling == 1
            self._turns = not (same_grid and np.array_equal(grid.x, grid.y))
        # Where chi is set, one beam or two: the device under a CUPY solver.
        on_device = simu._backend.name == DEVICE_CHI_BACKEND
        self._outside = simu._on_backend(outside) if on_device else outside
        self._area = simu._on_backend(area) if on_device and self._axes == 1 else area
        self._slab_end = self.slab_length
        self._past_table_warned = False

    def _set_first_slab(
        self,
        simu: NLSE,
        field: Any,
        z: float,
        delta_z: float | None,
        scheme: tuple[Method, Splitting],
    ) -> float:
        """Set the first slab's chi, solved at its middle, carried at the run's step.

        The step is settled under the previous chi. The middle's chi may cap it
        lower: the copy is then carried again, at that step, from the previous
        chi, until the step it is carried at is the one the run settles on.
        The middle's state then starts the march with no history: the solves
        before it are not a slab apart.

        Args:
            simu (NLSE): The solver, between runs, its medium the first slab's
                previous chi.
            field (Any): The field the run starts from, where the backend keeps
                fields.
            z (float): The run's distance, m.
            delta_z (float or None): The step asked for, None for the solver's own.
            scheme (tuple): The run's ``(Method, Splitting)``.

        Returns:
            float: The run's step, signed like delta_z.

        Raises:
            RuntimeError: If a solve does not converge, or the step does not
                settle in ``FIRST_MIDDLE_CARRIES`` carries.
        """
        # Two beams run in a CNLSE alone (out_field's check), which has a V2 too.
        previous = {"V": simu.V} | ({"V2": simu.V2} if isinstance(simu, CNLSE) else {})
        step = simu._settled_delta_z(field, z, delta_z, *scheme)
        for _ in range(FIRST_MIDDLE_CARRIES):
            half = _half_slab(self.slab_length, step, float(simu.L), z, 0.0)
            self._set_chi(simu, _first_middle(simu, field, half, step))
            settled = simu._settled_delta_z(  # a derived step is capped silently
                field, z, step, *scheme, warn=delta_z is not None
            )
            if settled == step:
                # chi_map extrapolates the next start through a state's history,
                # as if a slab apart: the z = 0 solve and the carries are not.
                self._states = [state.restart() for state in self._states]
                return step
            else:
                step = settled  # lower: the middle moves with the stepped slab
                simu.set_medium(**previous)
        raise RuntimeError(
            f"the first slab's step did not settle in {FIRST_MIDDLE_CARRIES} "
            f"carries, at {step:.3e} m: pass a smaller delta_z"
        )

    def __call__(self, simu: NLSE, A: Any, z: float, i: int) -> None:
        """Callback: set the next slab's chi at a slab's end; clear it past the medium.

        ``out_field``'s run calls it; it holds the slab state ``out_field``
        opens, so it is no callback of another run.

        Args:
            simu (NLSE): The solver.
            A (Any): The field after step i.
            z (float): Where step i ended.
            i (int): Step number, 0 at the run's first.

        Raises:
            RuntimeError: If a slab's solve does not converge.
        """
        step = simu._current_delta_z
        assert step is not None, "a run sets the step before its first callback"
        if not _medium_ahead(float(simu.L), simu._run_distance, z, step):
            _clear_medium(simu)
        elif self._slab_end - abs(z) <= STEP_ROUNDOFF * abs(step):
            # The step this slab is stepped at, a request pending from this
            # step's callbacks aside: the run adopts it after them.
            in_force = simu._step_in_force
            assert in_force is not None, "a run sets the step before its callbacks"
            half = _half_slab(
                self.slab_length,
                in_force,
                float(simu.L),
                simu._run_distance,
                abs(z),
            )
            self._set_chi(simu, _middle(simu, A, half))
            self._slab_end = abs(z) + self.slab_length

    def steps_ahead(self, simu: NLSE, z: float, i: int) -> int:
        """Return the whole steps from z to the next one after which the callback acts.

        The first step end at a slab's end or past it, as ``__call__`` tests
        it, or at the medium's end; past the medium, the run's end. The run
        takes the steps between in one launch, ``__call__`` having nothing to
        do after them.

        Args:
            simu (NLSE): The solver, in a run.
            z (float): Where the next step starts.
            i (int): The next step's number.

        Returns:
            int: At least 1.
        """
        step = simu._step_in_force
        assert step is not None, "a run sets the step before it asks"
        length, run = float(simu.L), simu._run_distance
        if _medium_ahead(length, run, z, step):
            end = min(self._slab_end, _medium_end(length, run))
        else:
            end = abs(run)  # nothing to clear before the run ends
        # at least one: a slab end already passed is acted on after the next step
        return max(1, _steps_to(end - abs(z), step))

    def _intensity(self, simu: NLSE, A: Any) -> Any:
        """Return A's intensity, W/m^2, where chi is set: the device or the host."""
        on_device = not isinstance(self._outside, np.ndarray)  # out_field's choice
        return _device_intensity(simu, A) if on_device else _host_intensity(simu, A)

    def _empty_chi(self, simu: NLSE, shape: tuple[int, ...], dtype: Any) -> Any:
        """Return an array for a slab's chi, where it is set: the device or the host."""
        on_device = not isinstance(self._outside, np.ndarray)  # out_field's choice
        allocate = simu._backend.allocate_field if on_device else np.empty
        return allocate(shape, dtype)

    def _oriented(self, plane: Any) -> Any:
        """Return an intensity turned for alkalichi, C-contiguous, as it reads them."""
        if not self._turns:
            return plane
        elif isinstance(plane, np.ndarray):
            oriented = np.empty(plane.shape[::-1], plane.dtype)
            _turn(plane, 0.0, oriented)
            return oriented
        else:
            return plane.T.copy()

    def _where_set(self, simu: NLSE, chi: Any) -> Any:
        """Return alkalichi's chi where chi is set: the device or the host."""
        on_device = not isinstance(self._outside, np.ndarray)  # out_field's choice
        # CuPy's asarray: a view of chi_map's device chi, which it keeps alive;
        # a host chi (the CPU solve's, or chi_maps') is copied up.
        return simu._backend.from_numpy(chi) if on_device else np.asarray(chi)

    def _write_chi(self, simu: NLSE, solved: Any, shift: float, out: Any) -> None:
        """Write alkalichi's chi less shift into out, turned to the solver's axes.

        Args:
            simu (NLSE): The solver.
            solved (Any): One line's chi, as alkalichi indexes it.
            shift (float): Re chi(0), taken out of V.
            out (Any): Where to write, the solver's plane, host or device.
        """
        chi = self._where_set(simu, solved)
        if self._turns and isinstance(chi, np.ndarray):
            _turn(chi, shift, out)
        else:
            np.subtract(self._turned(chi), shift, out=out)

    def _set_chi(self, simu: NLSE, A: Any) -> None:
        """Solve each member's chi from A's intensity and set the medium.

        On a coarse medium, chi_map solves on its window and reads chi out at
        the solver's pixels. Under a CUPY solver chi is set on the device, and
        the intensity stays there for the CUDA solve; elsewhere both are on
        the host. A member whose power is under ``DARK_SHARE`` of its own at the run's
        start is not solved: its chi is chi(0).

        Args:
            simu (NLSE): The solver.
            A (Any): The field the chi is solved under, ``(*batch, NY, NX)``,
                or ``(*batch, NX)`` on a radius.
        """
        if self._two_beams:
            assert isinstance(simu, CNLSE), "out_field checked the solver"
            self._set_chi_maps(simu, A)
            return
        intensity = self._intensity(simu, A)
        chi = self._empty_chi(simu, intensity.shape, simu._field_dtype(A))
        members = intensity.reshape(-1, *intensity.shape[-self._axes :])
        chi = chi.reshape(members.shape)
        assert len(members) == len(self._states), "out_field set one state a member"
        powers = self._powers(members)
        if self._entrance_powers is None:  # the run's first solve
            self._entrance_powers = powers
        dark = powers < DARK_SHARE * self._entrance_powers
        self._set_chi_members(simu, members, dark, chi)
        # no vapour past the wall, whatever chi_map reads
        np.copyto(chi, -self.medium.chi_zero.real, where=self._outside)
        simu.set_medium(chi.reshape(intensity.shape))

    def _set_chi_members(
        self, simu: NLSE, members: Any, dark: np.ndarray, chi: Any
    ) -> None:
        """Write each member's chi - Re chi(0) into chi, solving the lit ones.

        Args:
            simu (NLSE): The solver.
            members (Any): The intensities, W/m^2, ``(members, NY, NX)``, or
                ``(members, NX)`` on a radius, host or device.
            dark (np.ndarray): Which members take chi(0) unsolved, ``(members,)``.
            chi (Any): Where to write, members' shape, host or device.
        """
        shift = self.medium.chi_zero.real  # chi(0)'s dispersion, taken out of V
        for n, member in enumerate(members):
            if dark[n]:
                chi[n] = self.medium.chi_zero - shift  # the linear medium, unsolved
                continue
            oriented = self._oriented(member)
            member_chi, self._states[n] = self._solved(
                simu, self._chi_map, (oriented,), self._states[n]
            )
            self._write_chi(simu, member_chi, shift, chi[n])

    def _powers(self, members: Any) -> np.ndarray:
        """Return each member's power on the host: one reduction, one read a slab.

        Args:
            members (Any): The intensities, W/m^2, ``(members, NY, NX)``, or
                ``(members, NX)`` on a radius, host or device.

        Returns:
            np.ndarray: The powers, W, float64, ``(members,)``.
        """
        if self._axes == 1:  # an area a node
            sums = (members * self._area).sum(axis=1)
        else:  # one area a pixel: it multiplies the sums, not every pixel
            sums = members.reshape(len(members), -1).sum(axis=1) * self._area
        return np.array(sums.tolist(), dtype=np.float64)  # tolist: numpy's and CuPy's

    def _turned(self, plane: Any) -> Any:
        """Turn a plane between the solver's ``[iy, ix]`` and alkalichi's ``[ix, iy]``, either way.

        A square grid whose chi is read out where it is solved needs nothing: the
        medium has no direction in the plane, so chi of a transposed intensity is
        chi's transpose. alkalichi's finer readout interpolates along x, then y,
        so it keeps the turn.

        Args:
            plane (Any): A plane, or a radius's nodes, host or device.

        Returns:
            Any: Its transpose, a view, or the plane itself.
        """
        return plane.T if self._turns else plane

    def _set_chi_maps(self, simu: CNLSE, A: Any) -> None:
        """Solve each member's chi of both lines from A's two intensities; set V and V2.

        A member dark in both lines, each line's power under ``DARK_SHARE``
        of its own at the run's start, is not solved: both lines take
        chi(0), the linear medium, and the member's slab state is kept.
        Either line lit solves the slab. Under a CUPY solver V and V2 are set
        on the device; chi_maps' maps come back on the host.

        Args:
            simu (CNLSE): The solver.
            A (Any): The field the chi is solved under, ``(*batch, 2, NY, NX)``.
        """
        intensity = self._intensity(simu, A)
        grid = intensity.shape[-PLANE_AXES:]
        members = intensity.reshape(-1, len(self._lines), *grid)
        # A line first: each line's V is then contiguous.
        shape = (len(self._lines), len(members), *grid)
        chi = self._empty_chi(simu, shape, simu._field_dtype(A))
        assert len(members) == len(self._states), "out_field set one state a member"
        powers = np.stack(
            [self._powers(members[:, line]) for line in range(len(self._lines))], axis=1
        )
        if self._entrance_powers is None:  # the run's first solve
            self._entrance_powers = powers
        dark = np.asarray((powers < DARK_SHARE * self._entrance_powers).all(axis=1))
        solve = functools.partial(
            self._chi_maps,
            undersampling=self.undersampling,
            restriction=self.restriction,
        )
        for n, (fluid, defect) in enumerate(members):
            if dark[n]:
                for line_index, line in enumerate(self._lines):
                    zero = self.medium.chi_zero[line]
                    chi[line_index, n] = zero - zero.real
                continue
            maps, self._states[n] = self._solved(
                simu,
                solve,
                (self._oriented(fluid), self._oriented(defect)),
                self._states[n],
            )
            for line_index, line in enumerate(self._lines):
                # numpy waits for JAX's work: a CUDA jaxlib's array looks on device
                self._write_chi(
                    simu,
                    np.asarray(maps[line]),
                    self.medium.chi_zero[line].real,
                    chi[line_index, n],
                )
        for line_chi, line in zip(chi, self._lines):  # no vapour past the wall
            np.copyto(line_chi, -self.medium.chi_zero[line].real, where=self._outside)
        batch = intensity.shape[: -PLANE_AXES - 1]
        V, V2 = (line_chi.reshape(*batch, *grid) for line_chi in chi)
        simu.set_medium(V, V2)

    def _warn_past_table(self, intensities: tuple[Any, ...]) -> None:
        """Warn, once a run, where an intensity inside the cell wall passes its top node.

        alkalichi reads chi of any brighter intensity at that node: it stops
        saturating there.

        Args:
            intensities (tuple): A member's intensities, W/m^2, host or device,
                indexed as alkalichi's.
        """
        if self._past_table_warned:
            return
        past = []
        for intensity, (name, top) in zip(intensities, self._table_tops):
            limit = top * (1 + TABLE_TOP_RTOL)
            peak = float(intensity.max())
            if peak > limit:  # only then is the wall's mask needed
                peak = float((intensity * ~self._turned(self._outside)).max())
            if peak > limit:
                past.append(f"{name} {peak:.3g} W/m^2 past {top:.3g}")
        if not past:
            return
        self._past_table_warned = True
        warnings.warn(
            f"an intensity passes the pumping table's top node ({', '.join(past)}): "
            "alkalichi reads chi at the node; build the table past the beams' peaks"
        )

    def _solved(
        self,
        simu: NLSE,
        solve: Callable[..., tuple[Any, Any]],
        intensities: tuple[Any, ...],
        state: Any,
    ) -> tuple[Any, Any]:
        """Return solve's chi and state of one member's slab.

        The GPU solves certify a solve to the tolerance itself, the CPU library
        to ten times it (alkalichi's RESIDUAL_SLACK): where the GPU's fails,
        the CPU solve takes the slab and the rest of the march.

        Args:
            simu (NLSE): The solver.
            solve (Callable): alkalichi's chi_map (one intensity) or chi_maps
                (the fluid's and the defect's).
            intensities (tuple): The member's intensities, each indexed
                ``[ix, iy]``: on the device under a CUPY solver, which only
                the CUDA solve reads.
            state (Any): The member's state of the slab before, the warm start.
        """
        self._warn_past_table(intensities)
        options = {} if self.n_threads is None else {"n_threads": self.n_threads}
        if self._method is not None:
            try:
                return solve(
                    self.medium,
                    *intensities,
                    initial=state,
                    method=self._method,
                    **options,
                )
            except RuntimeError as failure:
                # Before the warning: one raised as an error must not undo it.
                failed, self._method = self._method, None
                warnings.warn(
                    f"alkalichi's {failed} solve failed ({failure}): "
                    "the CPU solve takes over",
                    stacklevel=2,
                )
        # No GPU solve, or it failed: the CPU one.
        return solve(
            self.medium,
            *(simu._as_host_array(intensity) for intensity in intensities),
            initial=state,
            method=self._cpu_method,
            **options,
        )


def _check_n_threads(n_threads: int | None) -> None:
    """Raise ValueError unless n_threads is None or a whole number of at least 1.

    Args:
        n_threads (int or None): The host threads for alkalichi's solves.

    Raises:
        ValueError: If n_threads is neither ``None`` nor a whole number >= 1.
    """
    if n_threads is not None and (
        not isinstance(n_threads, (int, np.integer))
        or isinstance(n_threads, bool)
        or n_threads < 1
    ):
        raise ValueError(
            f"n_threads must be None or a whole number >= 1, not {n_threads!r}"
        )


def _table_tops(table: Any, *, two_beams: bool) -> tuple[tuple[str, float], ...]:
    """Return each beam's name and the top node of its intensity axis, W/m^2."""
    if two_beams:
        axes = (
            ("fluid", table.fluid_intensities),
            ("defect", table.defect_intensities),
        )
    else:
        axes = (("beam", table.intensities),)
    return tuple((name, float(nodes[-1])) for name, nodes in axes)


def _alkalichi_nonlocal_chi() -> ModuleType:
    """Return ``alkalichi.nonlocal_chi``, imported here: it is optional.

    Raises:
        ModuleNotFoundError: Without alkalichi, saying how to install it.
    """
    try:
        from alkalichi import nonlocal_chi
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"NonlocalChi needs alkalichi: {ALKALICHI_INSTALL}"
        ) from error
    return nonlocal_chi


def _check_tier_two_solver(simu: NLSE, axes: int) -> None:
    """Refuse a solver tier 2 cannot be the whole medium of.

    Args:
        simu (NLSE): The solver.
        axes (int): The medium's grid axes: 2 on a plane, 1 on a radius.

    Raises:
        NotImplementedError: For a coupled solver or GPE.
        ValueError: For a solver whose grid is not the medium's kind (a plane
            medium on NLSE_3d, NLSE_1d or NLSE_radial, a radial one off
            NLSE_radial), for a chi table or a V, which would count chi
            twice, or for n2, alpha, Isat or nl_length.
    """
    simu._check_chi_solver()
    simu._check_chi_is_the_medium()
    if axes == 1 and not isinstance(simu, NLSE_radial):
        raise ValueError(
            f"a medium on a RadialGrid reads I(r): {type(simu).__name__} has "
            f"no radius, use NLSE_radial"
        )
    elif axes == PLANE_AXES and len(simu._last_axes) != PLANE_AXES:
        raise ValueError(
            f"tier 2 reads I(x, y): {type(simu).__name__} has no plane, use NLSE"
        )
    elif simu.chi is not None:
        raise ValueError(
            "a chi table and a tier-2 chi(x, y) are each the whole medium: "
            "set simu.chi = None"
        )
    elif simu.V is not None:
        raise ValueError(
            "a V and a tier-2 chi(x, y) are each the whole medium: set simu.V = None"
        )


def _check_two_beam_solver(simu: NLSE) -> None:
    """Refuse a solver two beams' chi cannot be the whole medium of.

    Args:
        simu (NLSE): The solver.

    Raises:
        NotImplementedError: For a solver other than CNLSE.
        ValueError: For CNLSE_1d, for a chi table, a V or a V2, which would
            count chi twice, or for a Kerr medium of either component.
    """
    if (
        not isinstance(simu, CNLSE)
        or type(simu)._split_step is not CNLSE._split_step
        or type(simu)._step_constants is not CNLSE._step_constants
    ):
        raise NotImplementedError(
            f"two beams run in a CNLSE, the fluid first: not {type(simu).__name__}"
        )
    elif len(simu._last_axes) != PLANE_AXES:
        raise ValueError(
            f"tier 2 reads I(x, y): {type(simu).__name__} has no plane, use CNLSE"
        )
    elif simu.chi is not None:
        raise ValueError(
            "a chi table and a tier-2 chi(x, y) are each the whole medium: "
            "set simu.chi = None"
        )
    elif simu.V is not None or simu.V2 is not None:
        raise ValueError(
            "a V and a tier-2 chi(x, y) are each the whole medium: "
            "set simu.V = simu.V2 = None"
        )
    else:
        simu._check_chi_is_the_medium()


def _turn_rows(plane: np.ndarray, shift: float, out: np.ndarray, starts: range) -> None:
    """Write a plane's transpose less shift, TURN_BLOCK rows from each start."""
    for start in starts:
        rows = slice(start, start + TURN_BLOCK)
        for column in range(0, out.shape[1], TURN_BLOCK):
            columns = slice(column, column + TURN_BLOCK)
            np.subtract(plane[columns, rows].T, shift, out=out[rows, columns])


def _turn(plane: np.ndarray, shift: float, out: np.ndarray) -> None:
    """Write a host plane's transpose less shift into out, over the CPU's threads.

    One numpy call reads a column a row, a cache miss a point; numpy releases the
    GIL in each block's. The caller takes a share, so a plane of one block starts
    no thread. Plain threads: an executor takes no work once Python is exiting.

    Args:
        plane (np.ndarray): The plane, ``(n, m)``.
        shift (float): What to subtract.
        out (np.ndarray): Where to write, ``(m, n)``, of the plane's dtype or a
            narrower one.
    """
    starts = range(0, len(out), TURN_BLOCK)
    count = min(available_threads(), len(starts))
    helpers = [
        threading.Thread(target=_turn_rows, args=(plane, shift, out, starts[i::count]))
        for i in range(1, count)
    ]
    for helper in helpers:
        helper.start()
    _turn_rows(plane, shift, out, starts[::count])
    for helper in helpers:
        helper.join()


def _host_intensity(simu: NLSE, A: Any) -> np.ndarray:
    """Return a field's intensity ``c epsilon_0 / 2 |A|^2`` in W/m^2, float64, on the host.

    Reduced where the field is: from a device, the intensity crosses, not the field.

    Args:
        simu (NLSE): The solver.
        A (Any): The field, on the host or where the backend keeps fields.

    Returns:
        np.ndarray: The intensity, A's shape.
    """
    if isinstance(A, np.ndarray):
        field = A.astype(np.complex128, copy=False)
        squared = field.real**2 + field.imag**2
    else:
        squared = _squared_modulus(simu, A)
    return simu._norm_constant * np.asarray(
        simu._backend.to_numpy(squared), dtype=np.float64
    )


def _device_intensity(simu: NLSE, A: Any) -> Any:
    """Return a device field's intensity ``c epsilon_0 / 2 |A|^2`` in W/m^2, float64.

    Args:
        simu (NLSE): The solver.
        A (Any): The field, where the backend keeps fields.

    Returns:
        Any: The intensity, A's shape, where the backend keeps fields.
    """
    return simu._norm_constant * _squared_modulus(simu, A).astype(np.float64)


def _squared_modulus(simu: NLSE, A: Any) -> Any:
    """Return ``|A|^2`` of a field where the backend keeps fields, at its width, there.

    Args:
        simu (NLSE): The solver.
        A (Any): The field, where the backend keeps fields.
    """
    real = simu._real_dtype(simu._field_dtype(A))
    buffer = simu._probe_buffer("intensity", A.shape, real)
    return simu._backend.kernels.square_mod(A, buffer)


def _check_keywords(kwargs: dict) -> None:
    """Refuse a keyword ``NLSE.out_field`` does not take, as Python would.

    Args:
        kwargs (dict): ``NonlocalChi.out_field``'s keywords for it.

    Raises:
        TypeError: For a keyword it does not take.
    """
    unknown = sorted(kwargs.keys() - OUT_FIELD_DEFAULTS.keys())
    if unknown:
        raise TypeError(
            f"NLSE.out_field() got an unexpected keyword argument {unknown[0]!r}"
        )


def _scheme(kwargs: dict) -> tuple[Method, Splitting]:
    """Return the run's ``(method, splitting)``, given or out_field's defaults.

    Args:
        kwargs (dict): ``NonlocalChi.out_field``'s keywords for ``NLSE.out_field``.
    """
    return (
        kwargs.get("method", OUT_FIELD_DEFAULTS["method"]),
        kwargs.get("splitting", OUT_FIELD_DEFAULTS["splitting"]),
    )


def _first_middle(simu: NLSE, field: Any, distance: float, step: float) -> Any:
    """Return the field the run starts from, carried over distance by a run of its own.

    Strang, as ``_middle`` steps, at the run's step; no callbacks, quiet.

    Args:
        simu (NLSE): The solver, between runs, its medium the first slab's previous.
        field (Any): The field the run starts from, normalized, where the
            backend keeps fields: the carried copy stays there.
        distance (float): To the first slab's middle, m.
        step (float): The run's step, settled, m.

    Returns:
        Any: The carried copy, where the backend keeps fields.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=STRANG_ADVICE, category=UserWarning)
        return simu.out_field(
            field,
            distance,
            delta_z=step,
            splitting=Splitting.STRANG,
            verbose=False,
            normalize=False,
        )


def _middle(simu: NLSE, A: Any, distance: float) -> Any:
    """Return a copy of A carried over distance, Strang at the step in force.

    Whole steps, then a cut one, as a run covers a distance; the run's own
    field and state are left alone (``_trial_propagation``).

    Args:
        simu (NLSE): The solver, in a run.
        A (Any): The field at a slab's start. Not modified.
        distance (float): To the slab's middle, m.

    Returns:
        Any: The copy, where the backend keeps fields.
    """
    step = simu._step_in_force
    assert step is not None, "a run sets the step before its first callback"
    whole, cut = simu._whole_steps(distance, step)
    carried = _trial_propagation(simu, A, step, whole) if whole else A
    if cut:
        return _trial_propagation(simu, carried, cut, 1)
    else:
        return carried


def _half_slab(
    slab_length: float, step: float, length: float, run: float, at: float
) -> float:
    """Return the distance from a slab's start to its middle, m.

    Args:
        slab_length (float): The shortest slab, m; ``math.inf`` for one slab.
        step (float): The step the slab is taken at, m, signed like the run.
        length (float): The medium's length L, m; 0 for no end of its own.
        run (float): The run's distance, m.
        at (float): Where the slab starts, ``|z|``, m.

    Returns:
        float: ``SLAB_MIDDLE`` of the slab stepped over, cut where the medium
            or the run ends.
    """
    stepped = _stepped_slab(slab_length, step)
    return SLAB_MIDDLE * min(stepped, _medium_end(length, run) - at)


def _stepped_slab(slab_length: float, step: float) -> float:
    """Return the length whole steps take to reach slab_length, as a slab ends, m.

    The slab-end test in ``NonlocalChi.__call__``: the first step end
    within ``STEP_ROUNDOFF`` steps of slab_length, or past it (``_steps_to``).

    Args:
        slab_length (float): The shortest slab, m; ``math.inf`` for one slab.
        step (float): The step, m, signed like the run.

    Returns:
        float: Whole steps' length, m; ``math.inf`` for one slab.
    """
    if math.isinf(slab_length):
        return slab_length  # one slab: the medium's end cuts it
    else:
        return _steps_to(slab_length, step) * abs(step)


def _steps_to(distance: float, step: float) -> int:
    """Return the whole steps whose last ends within ``STEP_ROUNDOFF`` steps of distance, or past it.

    Args:
        distance (float): Finite, m.
        step (float): The step, m, signed like the run.

    Returns:
        int: The steps, 0 or fewer for a distance of round-off or less.
    """
    return math.ceil(distance / abs(step) - STEP_ROUNDOFF)


def _normalized(simu: NLSE, E_in: Any) -> np.ndarray:
    """Return E_in on the host, scaled as ``normalize=True`` scales it: to ``simu.power``.

    Args:
        simu (NLSE): The solver.
        E_in (Any): The field, ``(*batch, NY, NX)``.

    Returns:
        np.ndarray: The field at its own width.
    """
    field = np.ascontiguousarray(simu._as_host_array(E_in))
    factors = simu._normalization_factors(simu._backend.from_numpy(field))
    # out= keeps the field's width, without a complex128 array of its size.
    return np.multiply(field, factors, out=np.empty_like(field))


def _radial_factors(grid: "RadialGrid", simu: NLSE_radial) -> tuple[int]:
    """Return ``(1,)``, the factor of a radial medium on the solver's own nodes.

    Args:
        grid (RadialGrid): The medium's grid, ``radial_grid(simu.NX, simu.window[0] / 2)``.
        simu (NLSE_radial): The solver.

    Returns:
        tuple of int: ``(1,)``: chi_map reads chi out at the medium's nodes alone.

    Raises:
        ValueError: If the medium's nodes are not the solver's, to float32.
    """
    if np.array_equal(np.asarray(grid.r).astype(np.float32), simu.X):
        return (1,)
    else:
        raise ValueError(
            f"the medium's {len(grid.r)} nodes are not the solver's: build it on "
            f"ballistic.radial_grid(simu.NX, simu.window[0] / 2) = "
            f"radial_grid({simu.NX}, {simu.window[0] / 2})"
        )


def _coarsening(grid: "PlaneGrid", simu: NLSE) -> tuple[int, int]:
    """Return how many solver pixels a medium's pixel spans, ``(fy, fx)``.

    Args:
        grid (PlaneGrid): The medium's grid, on ``(simu.X[::fx], simu.Y[::fy])``.
        simu (NLSE): The solver, a plane.

    Returns:
        tuple of int: The factors along y and x, 1 on the solver's own grid.

    Raises:
        ValueError: If an axis is not the solver's every f-th point, from its first.
    """
    return _axis_factor(grid.y, simu.Y, "y"), _axis_factor(grid.x, simu.X, "x")


def _axis_factor(coarse: np.ndarray, fine: np.ndarray, name: str) -> int:
    """Return f such that coarse is ``fine[::f]``, to ``COARSE_AXIS_ULPS``.

    Args:
        coarse (np.ndarray): The medium's axis, m.
        fine (np.ndarray): The solver's axis, m.
        name (str): The axis's name, for the error.

    Returns:
        int: f.

    Raises:
        ValueError: If coarse's size does not divide fine's, or coarse is not
            ``fine[::f]``.
    """
    usage = "NonlocalChi takes a medium on plane_grid(simu.X[::f], simu.Y[::f], R)"
    if fine.size % coarse.size:
        raise ValueError(
            f"{usage}: its {coarse.size} points along {name} do not divide "
            f"the solver's {fine.size}"
        )
    factor = fine.size // coarse.size
    tolerance = COARSE_AXIS_ULPS * np.finfo(fine.dtype).eps * np.abs(fine).max()
    off = np.abs(coarse - fine[::factor].astype(np.float64)).max()
    if not off <= tolerance:  # NaN fails
        raise ValueError(
            f"{usage}: its {name} axis is off simu.{name.upper()}[::{factor}] "
            f"by {off:.3g} m (a medium on simu.{name.upper()}[1::{factor}] would "
            "put chi one solver pixel off)"
        )
    else:
        return factor


def _after(
    callback: list[Callable] | Callable | None,
    callback_args: list[tuple] | tuple,
    last: Callable,
) -> tuple[list[Callable], list[tuple]]:
    """Return a run's callbacks and their arguments with last called after them.

    Args:
        callback (callable, list of callable, or None): As ``out_field`` takes it.
        callback_args (tuple or list of tuples): As ``out_field`` takes it.
        last (callable): The callback to add, taking no arguments.

    Returns:
        tuple of (list, list): The callbacks, and one tuple of arguments each.
    """
    if callback is None:
        return [last], [()]
    elif callable(callback):
        return [callback, last], [tuple(callback_args), ()]
    else:
        args = list(callback_args) if callback_args else [()] * len(callback)
        return [*callback, last], [*args, ()]


def _medium_ahead(length: float, run: float, z: float, step: float) -> bool:
    """Whether a step inside the medium follows the one that ended at z.

    Args:
        length (float): The medium's length L, m; 0 for no end of its own.
        run (float): The run's distance, m, signed like the step.
        z (float): Where the step ended.
        step (float): The step in force, which sets the round-off allowed.

    Returns:
        bool: False at the run's end, or at or past L for a run that leaves
            the medium.
    """
    return _medium_end(length, run) - abs(z) > STEP_ROUNDOFF * abs(step)


def _medium_end(length: float, run: float) -> float:
    """Return ``|z|`` where a run leaves the medium: L, or the run's end before it.

    Args:
        length (float): The medium's length L, m; 0 for no end of its own.
        run (float): The run's distance, m, signed like the step.

    Returns:
        float: The distance, m.
    """
    return length if 0 < length < abs(run) else abs(run)


def _clear_medium(simu: NLSE) -> None:
    """Take the potential away where no vapour is: past the medium, or after the run."""
    if simu.V is not None:
        simu.set_medium(None)


class LossNoise:
    """The Langevin noise of the chi table's loss and emission, added each step.

    Each pixel loses ``1 - exp(-a dz)`` of its light over a step to a bath
    of ``n = a_em / a`` photons a mode, ``a = k Im chi(I)`` and ``a_em = k Im
    chi_em(I)`` read at its own intensity: the Wigner field gains a complex
    normal of ``(n + 1/2) (1 - exp(-a dz))`` photons (``chi_medium.
    loss_noise_variance``), drawn by ``kernels.add_noise`` as DDGPE's noise is,
    the draw the step's index i. Without ``chi_em``, the vacuum's half photon:
    a lossy beam's fluctuations stay a coherent state's. Past the medium (z
    beyond L) nothing is lost and nothing added.

    The variance is tabulated at the table's nodes once per step size, on the
    host; the device reads it at each pixel, at the intensity the step ends
    with, by the chi step's rules (``kernels.chi_noise_scales``) into a map
    held for the run's field. NLSE_radial, whose cells are not of one area, is
    refused. A second run draws from i = 0 again.

    Use as ``out_field(..., callback=LossNoise(sigma, seed))``.

    Args:
        sigma (float or np.ndarray): The vacuum's rms amplitude in field
            units, ``sigma**2`` the ``<|A|^2>`` of half a photon a mode (each
            quadrature's deviation is ``sigma / sqrt(2)``): one value, or one
            per simulation, broadcastable to the batch axes.
        seed (int): The generator's key, in [0, 2**64).

    Raises:
        ValueError: If sigma is negative or not finite, or seed is outside
            [0, 2**64).
        TypeError: If seed is not an integer.
    """

    def __init__(self, sigma: float | np.ndarray, seed: int) -> None:
        """Hold sigma and the seed; the tables are built at the first step."""
        sigma = np.asarray(sigma, dtype=np.float64)
        if not (np.all(np.isfinite(sigma)) and np.all(sigma >= 0)):
            raise ValueError(f"sigma must be finite and >= 0, not {sigma}")
        self.sigma, self.seed = sigma, checked_seed(seed)
        # (key, the variance table on the device): rebuilt at a run's first
        # step, and when the step, the table, or the field's batch or width
        # changes.
        self._table: tuple | None = None
        # (shape and width, the map chi_noise_scales writes): held for the run.
        self._scales: tuple | None = None

    def __call__(self, simu: NLSE, A: Any, z: float, i: int) -> None:
        """Add step i's loss noise to A, in place.

        Args:
            simu (NLSE): The solver, its ``chi`` a ChiTable.
            A (Any): The field, ``(*batch, *grid)``, on the backend.
            z (float): Where the step ended, m.
            i (int): The step's index: the draw.

        Raises:
            TypeError: If the solver is a NLSE_radial, or has no chi table or
                took no step.
        """
        chi, dz = simu.chi, simu._current_delta_z
        if isinstance(simu, NLSE_radial):
            raise TypeError("LossNoise takes cells of one area: NLSE_radial's are not")
        elif chi is None and 0 < simu.L < z:
            return  # past the medium: no loss
        elif chi is None or dz is None:
            raise TypeError("LossNoise adds a chi table's step noise: no table or step")
        else:
            if i == 0:
                # A run starts: its solver, backend or wavenumber may not be the last one's.
                self._table = self._scales = None
            kernels = simu._backend.kernels
            scales = kernels.chi_noise_scales(
                A, *self._device_table(simu, chi, A, dz), self._map(simu, A)
            )
            kernels.add_noise(A, len(simu._last_axes), scales, self.seed, i)

    def _device_table(self, simu: NLSE, chi: ChiTable, A: Any, dz: float) -> tuple:
        """Return sigma^2 times the variance table on the backend, built once a key.

        Args:
            simu (NLSE): The solver.
            chi (ChiTable): Its table.
            A (Any): The field.
            dz (float): The step in m.

        Returns:
            tuple: ``(table, below, offset, step)``, as chi_noise_scales takes them.
        """
        key = (dz, A.shape[: A.ndim - len(simu._last_axes)], str(A.dtype))
        if self._table is None or self._table[0] != key or self._table[1] is not chi:
            table, below, offset, step = chi.noise_arguments(
                simu.k, dz, simu._norm_constant
            )
            squared = self.sigma**2
            device = simu._device_table(
                squared[..., None] * table, squared * below, offset, step, A
            )
            self._table = (key, chi, device)
        return self._table[2]

    def _map(self, simu: NLSE, A: Any) -> Any:
        """Return the held map of A's shape at its real width, allocated once.

        Args:
            simu (NLSE): The solver.
            A (Any): The field.

        Returns:
            Any: The map, on the backend.
        """
        width = np.finfo(simu._field_dtype(A)).dtype
        key = (tuple(A.shape), width)
        if self._scales is None or self._scales[0] != key:
            self._scales = (key, simu._backend.allocate_field(A.shape, width))
        return self._scales[1]
