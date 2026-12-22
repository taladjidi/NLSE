"""Where the nonlinear step may run inside the linear step's transforms."""

import threading
from functools import partial

import numpy as np
import pytest
from helpers import ARGUMENTS, AVAILABLE_BACKENDS, SMALL, WAIST, as_numpy, make
from NLSE import CNLSE, GPE, NLSE, Method, NLSE_1d, NLSE_3d, Splitting
from NLSE.callbacks import _trial_propagation
from NLSE.solvers import propagator as propagator_module
from NLSE.solvers.nlse import YOSHIDA_WEIGHTS

N = 32  # grid points per axis
DELTA_Z = 1e-4  # m, a few steps of the 1 mm medium in helpers.PHYSICS
STEPS = 3  # steps per run: enough that the solver asks more than once
# The solver's per-step constants the callback takes, in its argument order.
CONSTANTS = ("_alpha_half", "_g", "_Isat_conv")
# Rows of the grid where the factors are checked: half its columns, so that
# rows and columns swapped cannot pass for each other.
NY = N // 2
BATCH = 3  # fields in a batch, over which the row factors repeat
# Fraction of a step a run ends on, so that it lands on L with a partial step.
REMAINDER = 0.5
# Roundings between the factors and the propagator they stand for: each
# factor, their product, the twin's exponential and its 1/N. Each is at most
# one eps of the 1/N every element has; measured 0.51 at most.
ROUNDINGS = 5
# Constructor arguments that make a GPE of helpers.PHYSICS.
GPE_PHYSICS = {"gamma": 0, "N": 1e5, "g": 1e3}
CROSS = 0.1  # weight of a K_x K_y term against the dispersion's own
# 1/m, a constant phase rate added to the dispersion: 0.1 rad over DELTA_Z,
# so that the operator is not 0 where both axes' frequencies are.
SHIFT = 1e3
OTHER_STEP = 2 * DELTA_Z  # m, a step the propagator is built for, not taken
RETUNE = 2.0  # factor on the wavenumber once the propagator is built
# rad, phase of the largest eigenvalue over the step the increment grid is checked at.
GRID_PHASE = 3.0
# rad, the same for a short step, where exp(z) - 1 keeps mostly the rounding of 1.
SMALL_PHASE = 1e-3
NEW_STEPS = 3  # step sizes asked for after the first propagator
# Loss of Re(g) dz at the grid's edge along x over DELTA_Z (dimensionless): its
# factor exp(85) is past INCREMENT_FACTOR_BOUND and still finite.
EDGE_LOSS = 85


class Records:
    """Stand-in for ``kernels.linear_nonlinear_step`` that records each call."""

    def __init__(self, accepts):
        self.accepts = accepts
        self.calls = []

    def __call__(self, A, propagator, plan, V_scaled, dz, alpha, g, Isat, factors=None):
        """Record the arguments; take the step, or leave both to the caller."""
        built = None if factors is None else factors()  # as a kernel taking it
        self.calls.append((A, propagator, plan, V_scaled, dz, alpha, g, Isat, built))
        return self.accepts


def asked(monkeypatch, simu, accepts):
    """Put a ``Records`` in the backend's place and return it."""
    records = Records(accepts)
    monkeypatch.setattr(
        simu._backend.kernels, "linear_nonlinear_step", records, raising=False
    )
    return records


def flagged(monkeypatch, simu):
    """Return the solver with its backend claiming the step."""
    # On the class: the backend is cached per name, so an instance flag would outlive the test.
    monkeypatch.setattr(type(simu._backend), "has_linear_nonlinear_step", True)
    return simu


@pytest.mark.parametrize(
    "cls,overrides,expected",
    [
        (NLSE, {}, True),
        (GPE, GPE_PHYSICS, True),
        (NLSE_1d, {}, False),
        (NLSE, {"nl_length": 1e-4}, False),
    ],
    ids=["NLSE", "GPE", "1D", "nonlocal"],
)
def test_the_gate(monkeypatch, cls, overrides, expected):
    """Only a 2D local run on a capable backend steps inside the transform."""
    simu = flagged(monkeypatch, make(cls, "CPU", n=N, **overrides))
    assert simu._fuses_nonlinear_into_transform() is expected


def test_a_backend_without_the_step_is_not_asked(monkeypatch):
    """Without the flag the gate is closed, for a solver it would open for."""
    simu = make(NLSE, "CPU", n=N)
    monkeypatch.setattr(type(simu._backend), "has_linear_nonlinear_step", False)
    assert simu._fuses_nonlinear_into_transform() is False


def beam(simu):
    """Return a Gaussian on the solver's grid."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)


def step_once(simu, V):
    """Run ``_linear_then_nonlinear`` once; return the field and the plans."""
    A = beam(simu)
    plans = simu._build_fft_plan(A)
    A_sq = np.empty(A.shape, np.float32)
    simu._linear_then_nonlinear(A, A_sq, V, simu._linear, plans, DELTA_Z)
    return A, plans


@pytest.mark.parametrize(
    "V", [None, np.ones((N, N), np.float32)], ids=["no V", "real V"]
)
def test_the_callback_is_handed_the_step_owed(monkeypatch, V):
    """Each argument is the one the solver's own two steps would have used."""
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N))
    simu.propagator = np.ones((N, N), np.complex64)
    records = asked(monkeypatch, simu, accepts=True)
    A, plans = step_once(simu, V)
    assert len(records.calls) == 1, f"asked {len(records.calls)} times for one step"
    field, propagator, plan, potential, dz, *constants, factors = records.calls[0]
    assert field is A, "handed another field"
    np.testing.assert_array_equal(propagator.multiplier, simu.propagator / N**2)
    assert plan is plans[0], "handed another plan"
    assert potential is V, "handed another potential"
    assert dz == DELTA_Z, f"asked for a step of {dz}, not {DELTA_Z}"
    assert constants == [simu._constant(name) for name in CONSTANTS], (
        f"handed {constants} for {CONSTANTS}"
    )
    assert factors is None, "offered factors for a propagator assigned by hand"


def test_without_the_unnormalized_propagator_it_is_not_asked(monkeypatch):
    """No propagator carries 1/N, so the callback's transform cannot be used."""
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N))
    simu._linear = np.ones((N, N), np.complex64)  # an array, taken as it is
    records = asked(monkeypatch, simu, accepts=True)
    step_once(simu, None)
    assert not records.calls, "asked to fold the step into a normalizing transform"


def run(simu, splitting):
    """Propagate a Gaussian ``STEPS`` steps and return the field."""
    return simu.out_field(
        beam(simu),
        STEPS * DELTA_Z,
        delta_z=DELTA_Z,
        splitting=splitting,
        verbose=False,
        plot=False,
    )


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_declined_callback_leaves_the_step_as_it_was(monkeypatch, splitting):
    """Declined, the solver runs both steps itself, and to the bit as before."""
    reference = np.asarray(run(make(NLSE, "CPU", n=N), splitting))
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N))
    records = asked(monkeypatch, simu, accepts=False)
    assert np.array_equal(np.asarray(run(simu, splitting)), reference)
    assert records.calls, "the solver never asked for the callback"


def exact(simu, delta_z, dtype=np.complex64):
    """Return the twin of the propagator over ``delta_z``, in complex128.

    Args:
        simu (NLSE): Solver whose dispersion it is.
        delta_z (float): Step the propagator advances by.
        dtype (np.dtype): Complex width of the field it is built for.

    Returns:
        np.ndarray: ``exp(operator * delta_z) / N`` over the grid, less 1/N
            where that field steps by increment.
    """
    operator = np.asarray(simu._compute_propagator_rk4(), np.complex128)
    propagator = np.exp(operator * delta_z)
    if simu._steps_by_increment(dtype):
        propagator -= 1
    return propagator / operator.size


def tolerance(simu, dtype, delta_z):
    """Return how far factors may sit from the twin they stand for.

    Args:
        simu (NLSE): Solver whose dispersion it is.
        dtype (np.dtype): Complex width of the factors.
        delta_z (float): Step the propagator advances by.

    Returns:
        float: Largest difference allowed, element by element.
    """
    operator = np.asarray(simu._compute_propagator_rk4(), np.complex128)
    phase = np.abs(operator * delta_z).max()
    return (ROUNDINGS + phase) * np.finfo(dtype).eps / operator.size


def product(factors, shape):
    """Return the propagator the factors stand for, in ``shape``.

    Args:
        factors (tuple): ``(rows, columns)``, or ``(rows, columns, offsets)``
            where the field steps by increment.
        shape (tuple): Shape of the field they multiply.

    Returns:
        np.ndarray: ``(rows[:, None] + offsets[None, :]) * columns[None, :]``,
            offsets 0 where there are none, reshaped.
    """
    rows, columns, *offsets = factors
    summed = rows[:, None] + sum(offset[None, :] for offset in offsets)
    return (summed * columns[None, :]).reshape(shape)


def sub_steps(splitting, steps):
    """Return the step each propagator of a run is built for, in order.

    Args:
        splitting (Splitting): Any of its members.
        steps (float): Steps the run covers, a partial one last where it is not whole.

    Returns:
        list: One distance per call to the callback.
    """
    whole = int(steps)
    lengths = [DELTA_Z] * whole
    if steps > whole:
        lengths.append((steps - whole) * DELTA_Z)
    if splitting == Splitting.YOSHIDA:
        return [weight * length for length in lengths for weight in YOSHIDA_WEIGHTS]
    return lengths


@pytest.mark.parametrize("shape", [(NY, N), (BATCH, NY, N)], ids=["one", "batch"])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_each_step_is_offered_the_factors_of_its_propagator(
    monkeypatch, splitting, shape
):
    """Each step, partial or Yoshida sub-step, gets its own propagator's factors."""
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N, NY=NY))
    records = asked(monkeypatch, simu, accepts=False)
    simu.out_field(
        np.broadcast_to(beam(simu), shape).copy(),
        (STEPS - REMAINDER) * DELTA_Z,
        delta_z=DELTA_Z,
        splitting=splitting,
        verbose=False,
        plot=False,
    )
    expected = sub_steps(splitting, STEPS - REMAINDER)
    assert len(records.calls) == len(expected), (
        f"asked {len(records.calls)} times for {len(expected)} propagators"
    )
    for call, step in zip(records.calls, expected):
        field, twin, *_, factors = call
        assert factors is not None, f"no factors for the step of {step}"
        got = product(factors, field.shape)
        bound = tolerance(simu, field.dtype, step)
        assert np.abs(got - twin.multiplier).max() <= bound, f"not the twin at {step}"
        assert np.abs(got - exact(simu, step, field.dtype)).max() <= bound, (
            f"not the propagator over {step}"
        )


def partial_step(simu, A, A_sq, plans, step):
    """Return one Strang step of ``step`` on the solver's propagator.

    Args:
        simu (NLSE): Solver.
        A (np.ndarray): Field.
        A_sq (np.ndarray): Scratch for the intensity.
        plans (list): FFT plans.
        step (float): Step to take.

    Returns:
        functools.partial: The step, to call with no argument.
    """
    return partial(
        simu.split_step, A, A_sq, None, simu._linear, plans, step, Splitting.STRANG
    )


def yoshida_step(simu, A, plans):
    """Take one Yoshida step on sub-step propagators of its own.

    Args:
        simu (NLSE): Solver.
        A (np.ndarray): Field.
        plans (list): FFT plans.
    """
    A_sq = np.empty(A.shape, np.float32)
    sub = simu._yoshida_propagators(A.dtype, DELTA_Z)
    simu.split_step_yoshida(A, A_sq, None, sub, plans, DELTA_Z)


def remainder_step(simu, A, plans):
    """Take a partial step as a run landing on L does.

    Args:
        simu (NLSE): Solver.
        A (np.ndarray): Field.
        plans (list): FFT plans.
    """
    A_sq = np.empty(A.shape, np.float32)
    factory = partial(partial_step, simu, A, A_sq, plans)
    simu._take_partial_step(factory, REMAINDER * DELTA_Z, Method.SPLIT_STEP, A.dtype)


def trial_steps(simu, A, plans):
    """Take the trial steps the adaptive step's callback takes.

    Args:
        simu (NLSE): Solver.
        A (np.ndarray): Field.
        plans (list): FFT plans.
    """
    simu.plans = plans
    _trial_propagation(simu, A, REMAINDER * DELTA_Z, STEPS)


@pytest.mark.parametrize(
    "detour",
    [yoshida_step, remainder_step, trial_steps],
    ids=["yoshida", "partial step", "trial"],
)
def test_a_step_on_its_own_propagator_puts_the_runs_back(monkeypatch, detour):
    """After a step on its own propagator the run's is in force again, factors and all."""
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N, NY=NY))
    build(simu)
    before = simu._linear
    records = asked(monkeypatch, simu, accepts=False)
    A = beam(simu)
    plans = simu._build_fft_plan(A)
    detour(simu, A, plans)
    assert records.calls, "the detour never asked for the callback"
    assert all(call[-1] is not None for call in records.calls), (
        "a step of the detour was offered no factors"
    )
    assert simu._linear is before, "the run's propagator is not back"
    assert simu._propagator_factors(simu._linear, NY) is not None


def build(simu):
    """Put the propagator the solver builds for DELTA_Z in force, as a run does.

    Args:
        simu (NLSE): Solver.
    """
    simu._linear = simu._step_for(np.dtype(np.complex64), DELTA_Z)


def assign_copy(simu):
    """Build, then assign an equal array of another identity.

    Args:
        simu (NLSE): Solver.
    """
    build(simu)
    simu.propagator = simu.propagator.copy()


def retune(simu):
    """Build, then change the wavenumber the propagator was built for.

    Args:
        simu (NLSE): Solver.
    """
    build(simu)
    simu.k *= RETUNE


def borrow(simu):
    """Give the solver a propagator another solver built.

    Args:
        simu (NLSE): Solver.
    """
    simu.propagator = make(NLSE, "CPU", n=N)._build_propagator(np.complex64, DELTA_Z)


class CrossDispersion(NLSE):
    """An NLSE whose dispersion has a K_x K_y term, so no factor per axis."""

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Add CROSS K_x K_y / k to NLSE's operator.

        Returns:
            np.ndarray: The operator.
        """
        cross = -1j * CROSS * self.Kxx * self.Kyy / self.k
        return super()._compute_propagator_rk4() + cross


class ShiftedDispersion(NLSE):
    """An NLSE whose dispersion is not 0 at the origin of the frequencies."""

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Add a constant -i SHIFT to NLSE's operator.

        Returns:
            np.ndarray: The operator.
        """
        return super()._compute_propagator_rk4() - 1j * SHIFT


class OwnBuild(NLSE):
    """An NLSE whose ``_build_propagator`` returns an array of its own."""

    def _build_propagator(self, dtype: np.dtype, delta_z: float) -> np.ndarray:
        """Return NLSE's propagator, negated.

        Args:
            dtype (np.dtype): Complex width of the field.
            delta_z (float): Step the propagator advances by.

        Returns:
            np.ndarray: A new array, which no cache holds.
        """
        return -super()._build_propagator(dtype, delta_z)


def test_a_cross_term_is_not_split():
    """An overridden operator is checked whole, and a cross term refuses it."""
    assert make(CrossDispersion, "CPU", n=N)._dispersion_planes() is None


@pytest.mark.parametrize(
    "cls,setup",
    [
        (NLSE, assign_copy),
        (NLSE, borrow),
        (NLSE, retune),
        (CrossDispersion, build),
        (OwnBuild, build),
    ],
    ids=["copy assigned", "built elsewhere", "retuned", "cross term", "own build"],
)
def test_without_a_known_origin_no_factors_are_offered(monkeypatch, cls, setup):
    """The callback reads the full twin wherever the factors are in doubt."""
    simu = flagged(monkeypatch, make(cls, "CPU", n=N))
    setup(simu)
    records = asked(monkeypatch, simu, accepts=True)
    step_once(simu, None)
    assert len(records.calls) == 1, f"asked {len(records.calls)} times for one step"
    _, twin, *_, factors = records.calls[0]
    np.testing.assert_array_equal(twin.multiplier, simu.propagator / N**2)
    assert factors is None, "offered factors no build vouches for"


def test_the_factors_are_of_the_propagator_not_of_the_step(monkeypatch):
    """A propagator built for one step and used for another keeps its own."""
    simu = flagged(monkeypatch, make(NLSE, "CPU", n=N, NY=NY))
    simu._linear = simu._step_for(np.dtype(np.complex64), OTHER_STEP)
    records = asked(monkeypatch, simu, accepts=True)
    step_once(simu, None)
    _, twin, *_, factors = records.calls[0]
    got = product(factors, twin.shape)
    bound = tolerance(simu, np.complex64, OTHER_STEP)
    assert np.abs(got - exact(simu, OTHER_STEP)).max() <= bound, (
        "the factors are not of the propagator the kernel reads"
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("batch", [1, BATCH])
@pytest.mark.parametrize(
    "cls,physics",
    [(NLSE, {}), (GPE, GPE_PHYSICS), (ShiftedDispersion, {})],
    ids=["NLSE", "GPE", "shifted"],
)
def test_the_factors_multiply_to_the_twin(cls, physics, batch, dtype):
    """Rows carry 1/N and repeat over a batch; their product is the twin."""
    simu = make(cls, "CPU", n=N, NY=NY, **physics)
    step = simu._step_for(np.dtype(dtype), DELTA_Z)
    factors = simu._propagator_factors(step, batch * NY)
    assert factors is not None, "no factors for a dispersion of one term per axis"
    assert all(factor.dtype == dtype for factor in factors), "not the field's width"
    got = product(factors, (batch, NY, N))
    bound = tolerance(simu, dtype, DELTA_Z)
    assert np.abs(got - step.multiplier).max() <= bound, "not the twin"
    assert np.abs(got - exact(simu, DELTA_Z, dtype)).max() <= bound, (
        "not the propagator"
    )


def test_one_field_then_a_batch_each_get_their_rows():
    """The same twin asked for over one field, then a batch, repeats its rows."""
    simu = make(NLSE, "CPU", n=N, NY=NY)
    build(simu)
    step = simu._linear
    assert simu._propagator_factors(step, NY) is not None
    factors = simu._propagator_factors(step, BATCH * NY)
    assert factors[0].size == BATCH * NY, "the rows of one field, for a batch"
    got = product(factors, (BATCH, NY, N))
    bound = tolerance(simu, np.complex64, DELTA_Z)
    assert np.abs(got - step.multiplier).max() <= bound


def increment_bound(backend, expected, terms):
    """Return the error allowed to ``P - 1``, per element.

    Args:
        backend (Backend): What multiplies the factors out.
        expected (np.ndarray): ``P - 1``.
        terms (np.ndarray): The magnitudes of the two terms ``expm1`` of each axis.

    Returns:
        np.ndarray: One rounding to float32 where the product is in double, else
            ROUNDINGS float32 eps of the terms.
    """
    match backend.name:
        case "CPU" | "CUPY":
            double = True
        case "CL":
            double = backend.kernels.factor_dtype == np.complex128
        case _:
            double = False
    if double:
        rounded = np.finfo(np.float32).eps * np.abs(expected)
        return rounded + ROUNDINGS * np.finfo(np.float64).eps * terms
    else:
        return ROUNDINGS * np.finfo(np.float32).eps * terms


def increment_case(cls, backend, phase, **changes):
    """Return a solver, the step of that phase, and expm1 of its operator's step.

    The plane has half as many rows as columns, and a pair's k2 is not its k.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        phase (float): Phase of the largest eigenvalue over the step, in rad.
        **changes: Constructor arguments that differ from ARGUMENTS'.

    Returns:
        tuple: ``(simu, delta_z, expected, bound)``, the bound per element, as
            increment_bound gives it.
    """
    arguments = ARGUMENTS[cls] | {"backend": backend, "V": None, "NY": SMALL // 2}
    simu = cls(**arguments | changes)
    if cls is CNLSE:
        simu.k2 = RETUNE * simu.k
    operator = np.asarray(simu._compute_propagator_rk4(), np.complex128)
    delta_z = phase / np.abs(operator).max()
    exponent = operator * delta_z
    # The operator is 0 at the origin, so these two are its terms per axis.
    rank = len(simu._last_axes)
    rest = np.take(exponent, [0], axis=-rank)
    first = exponent
    for axis in range(1 - rank, 0):
        first = np.take(first, [0], axis=axis)
    terms = np.abs(np.expm1(first)) + np.abs(np.expm1(rest))
    expected = np.expm1(exponent)
    bound = increment_bound(simu._backend, expected, terms)
    return simu, delta_z, expected, bound


@pytest.mark.parametrize("phase", [GRID_PHASE, SMALL_PHASE])
@pytest.mark.parametrize(
    "cls,changes",
    [
        (NLSE, {}),
        (CNLSE, {}),
        (NLSE_3d, {}),
        # D0 > 0 opposes time to diffraction: this one adds them.
        (NLSE_3d, {"D0": -ARGUMENTS[NLSE_3d]["D0"]}),
    ],
    ids=["NLSE", "CNLSE", "NLSE_3d", "NLSE_3d-negative-D0"],
)
def test_the_increment_grid_is_the_exponential_less_one(backend, cls, changes, phase):
    """``P - 1`` built from its factors is expm1 of the operator's step."""
    simu, delta_z, expected, bound = increment_case(cls, backend, phase, **changes)
    planes = simu._dispersion_planes()[1]
    assert propagator_module._increment_planes(planes, delta_z) is not None, (
        "not built from factors"
    )
    got = as_numpy(simu, simu._build_propagator(np.complex64, delta_z))
    assert got.shape == expected.shape
    assert np.all(np.abs(got - expected) <= bound)


@pytest.mark.skipif("MLX" not in AVAILABLE_BACKENDS, reason="needs MLX")
def test_an_increment_grid_built_on_another_thread_reads_here():
    """A cached grid left unscheduled is tied to the stream of its builder."""
    simu, delta_z, _, bound = increment_case(NLSE, "MLX", GRID_PHASE)
    built = []
    worker = threading.Thread(
        target=lambda: built.append(simu._build_propagator(np.complex64, delta_z))
    )
    worker.start()
    worker.join()
    twin = increment_case(NLSE, "CPU", GRID_PHASE)[0]
    expected = twin._build_propagator(np.complex64, delta_z)
    assert np.all(np.abs(as_numpy(simu, built[0]) - expected) <= bound)


def test_a_new_step_does_not_rebuild_the_operator(monkeypatch, backend):
    """After the first propagator, a new step size reads the cached factors."""
    simu = make(NLSE, backend, n=N)
    simu._build_propagator(np.complex64, DELTA_Z)
    builds = []
    build = simu._compute_propagator_rk4
    monkeypatch.setattr(
        simu, "_compute_propagator_rk4", lambda: builds.append(1) or build()
    )
    for step in range(NEW_STEPS):
        simu._build_propagator(np.complex64, (step + 2) * DELTA_Z)
    assert not builds, f"{len(builds)} rebuilds over {NEW_STEPS} new steps"


def test_a_new_step_computes_no_grid_factor_before_its_grid_is_read(
    monkeypatch, backend
):
    """One-axis passes never read it; read late, it is still the solver's as built."""
    simu = make(NLSE, backend, n=N)
    calls = []
    factors = propagator_module._increment_factors
    monkeypatch.setattr(
        propagator_module,
        "_increment_factors",
        lambda *a: calls.append(a) or factors(*a),
    )
    step = simu._built_step(np.dtype(np.complex64), DELTA_Z)
    assert not calls, "computed with the step"
    expected = make(NLSE, backend, n=N)._build_propagator(np.complex64, DELTA_Z)
    simu.k = 2 * simu.k
    got = as_numpy(simu, step.grid)
    assert np.array_equal(got, as_numpy(simu, expected)), "not at the step's own k"


class EdgeLoss(NLSE):
    """An NLSE losing EDGE_LOSS of Re(g) dz along x at the grid's edge, at DELTA_Z."""

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Return NLSE's operator with a loss growing as kx^2 along x."""
        rate = EDGE_LOSS / (np.abs(self.Kxx).max() ** 2 * DELTA_Z)
        return super()._compute_propagator_rk4() - rate * self.Kxx**2


def test_a_grid_past_the_factor_bound_is_built_whole(backend):
    """Factors past the bound are declined: expm1 of the grid, rounded once."""
    simu = make(EdgeLoss, backend, n=N)
    planes = simu._dispersion_planes()[1]
    assert propagator_module._increment_planes(planes, DELTA_Z) is None, (
        "the factors were accepted"
    )
    operator = np.asarray(simu._compute_propagator_rk4(), np.complex128)
    expected = np.expm1(operator * DELTA_Z).astype(np.complex64)
    got = as_numpy(simu, simu._build_propagator(np.complex64, DELTA_Z))
    assert np.array_equal(got, expected)
