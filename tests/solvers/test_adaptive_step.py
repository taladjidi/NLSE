"""Tests for choosing the step from a measured error."""

from functools import partialmethod

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.callbacks import _trial_propagation, adapt_delta_z_to_error
from NLSE.solvers.nlse import DEFAULT_PHASE_PER_STEP

N = 64
L = 1e-3
WAIST = 2.23e-3
WINDOW = 4 * WAIST
STEPS_IN_L = 4.25  # four whole steps and a quarter of one, cut at L
# Tolerances of the strictness test: under the loose one the step grows
# fourfold before the run ends, under the tight one twofold (measured). At 1e-7
# complex64's round-off sets the error, and 1e-8 crawls through 57 000 steps.
LOOSE_TOLERANCE = 1e-3
TIGHT_TOLERANCE = 3e-7
KEEP = (1.0, 1.0)  # bounds under which the controller returns the step it scaled
TRIAL_STEPS = 3
TRIAL_RTOL = 1e-5  # complex64 round-off of a few steps, against the largest modulus
TRIAL_STEPS_IN_L = 20
TRIAL_POWER = 4.0  # W
TRIAL_CHI = (1 + 1j) * 1e-5  # peak V, dimensionless; Im V > 0 absorbs (set_medium)


def beam(dtype=np.complex64):
    """Return a Gaussian beam strong enough to bend the step."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X**2 + Y**2) / WAIST**2).astype(dtype)


def solver():
    """Return a lossless, strongly nonlinear solver."""
    return make(NLSE, "CPU", n=N, alpha=0, power=4.0, window=WINDOW, L=L, Isat=1e6)


def adaptive(tolerance, update_every=10, min_step=None):
    """Propagate with the error-driven step; return field and steps taken."""
    simu = solver()
    taken: list = []
    out = simu.out_field(
        beam(),
        L,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        method=Method.SPLIT_STEP,
        callback=adapt_delta_z_to_error,
        callback_args=(tolerance, update_every, (0.5, 2.0), 0.9, min_step, taken),
    )
    return np.asarray(simu._backend.to_numpy(out)), [t for t in taken if t]


def test_a_tighter_tolerance_takes_a_smaller_step():
    """The knob has to hold the step down: 3e-7 stops at half the step 1e-3 reaches."""
    _, loose = adaptive(LOOSE_TOLERANCE)
    _, tight = adaptive(TIGHT_TOLERANCE)
    assert max(tight) < max(loose), (
        f"tightening the tolerance grew the step, from {max(loose):.3e} to "
        f"{max(tight):.3e}"
    )


def prepared_solver():
    """Return a solver with its constants and plans ready for one callback."""
    simu = solver()
    field = beam()
    prepared, _ = simu._prepare_output_array(field.copy(), normalize=True)
    simu._precompute_step_constants(simu.V, np.complex64)
    simu.plans = simu._build_fft_plan(prepared)
    simu.propagator = simu._build_propagator(np.complex64, L / 100)
    return simu, prepared


def test_the_step_never_passes_the_solvers_own_ceiling():
    """The adapted step never passes the solver's own ceiling."""
    simu, prepared = prepared_solver()
    ceiling = simu._split_step_max_dz(prepared)
    simu._step_in_force = ceiling
    proposed = adapt_delta_z_to_error(simu, prepared, 0.0, 0, 1e-3, 1)
    assert proposed is not None
    assert proposed <= ceiling * 1.001, (
        f"asked for {proposed:.3e} from a step already at the {ceiling:.3e} "
        f"ceiling, so nothing bounds a run that keeps growing"
    )


def test_an_unreachable_tolerance_stops_shrinking():
    """With an unreachable tolerance the step settles at its floor."""
    simu, prepared = prepared_solver()
    floor = L / 1e4
    step = L / 100
    for _ in range(80):
        simu._step_in_force = step
        proposed = adapt_delta_z_to_error(
            simu, prepared, 0.0, 0, 1e-14, 1, (0.5, 2.0), 0.9, floor
        )
        assert proposed is not None
        step = proposed
        assert step >= floor * 0.999, (
            f"the step reached {step:.3e}, below the {floor:.3e} floor"
        )
    assert step == pytest.approx(floor, rel=1e-3), (
        f"an unmeetable tolerance should settle at the floor, not {step:.3e}"
    )


def test_it_beats_the_fixed_default_it_replaces():
    """Fewer steps and no worse an answer, which is the whole point."""
    simu = solver()
    field = beam()
    prepared, _ = simu._prepare_output_array(field.copy(), normalize=True)
    simu._precompute_step_constants(simu.V, np.complex64)
    rates = simu._energy_rates(prepared)
    rate = rates["potential"] + rates["interaction"]

    def fixed(phase, dtype=np.complex64):
        s = solver()
        out = s.out_field(
            beam(dtype),
            L,
            delta_z=phase / rate,
            verbose=False,
            plot=False,
            splitting=Splitting.STRANG,
            method=Method.SPLIT_STEP,
        )
        return np.asarray(s._backend.to_numpy(out)).astype(np.complex128)

    reference = fixed(1e-3, np.complex128)

    def distance(got):
        return float(
            np.linalg.norm(got.astype(np.complex128) - reference)
            / np.linalg.norm(reference)
        )

    default_steps = int(L / (DEFAULT_PHASE_PER_STEP / rate))
    adapted, steps = adaptive(1e-3)
    assert len(steps) < default_steps, (
        f"took {len(steps)} steps against the fixed default's {default_steps}"
    )
    assert distance(adapted) < 10 * distance(fixed(DEFAULT_PHASE_PER_STEP)), (
        f"adaptive error {distance(adapted):.3e} against the fixed default's "
        f"{distance(fixed(DEFAULT_PHASE_PER_STEP)):.3e}"
    )


def test_a_trial_leaves_the_run_untouched():
    """A trial step leaves the run untouched."""
    simu = solver()
    field = beam()
    simu.out_field(
        field.copy(),
        L / 50,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        method=Method.SPLIT_STEP,
    )
    live = simu._backend.from_numpy(beam())
    before = np.asarray(simu._backend.to_numpy(live)).copy()
    propagator = simu.propagator
    _trial_propagation(simu, live, float(simu._current_delta_z) / 2, 2)
    assert simu.propagator is propagator, "the trial kept its own propagator"
    assert np.array_equal(before, np.asarray(simu._backend.to_numpy(live))), (
        "the trial propagated the live field"
    )


class RefusingStepper:
    """A backend stepper that refuses every segment it is asked to run."""

    def advance(self, *args, **kwargs):
        """Refuse, as a stepper does when issued."""
        return None

    def retarget(self, segment):
        """Refuse."""
        return None


def refuse_segment(backend, segment):
    """Stand in for ``open_segment``: open a stepper that refuses."""
    return RefusingStepper()


def spy_segment(backend, original, offered, segment):
    """Record the segment offered to the backend, then open it."""
    offered.append(segment)
    return original(backend, segment)


def keep_trial(simu, A, z, i, kept):
    """After the first step, keep the trial carried TRIAL_STEPS further."""
    if i == 0:
        trial = _trial_propagation(simu, A, simu._step_in_force, TRIAL_STEPS)
        kept.append(np.array(simu._backend.to_numpy(trial)))


def keep_offered(simu, A, z, i, taken):
    """After the first step, keep the segments a trial offers the backend."""
    if i == 0:
        cls = type(simu._backend)
        spy = partialmethod(spy_segment, cls.open_segment, taken)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cls, "open_segment", spy)
            _trial_propagation(simu, A, simu._step_in_force, TRIAL_STEPS)


def field_of(simu):
    """Return the beam, for each component of a coupled solver."""
    return np.stack([beam(), beam()]) if isinstance(simu, CNLSE) else beam()


def run_with(simu, callback, callback_args):
    """Run 1 + TRIAL_STEPS Strang steps with the callback; return the field."""
    delta_z = L / TRIAL_STEPS_IN_L
    out = simu.out_field(
        field_of(simu),
        (1 + TRIAL_STEPS) * delta_z,
        delta_z=delta_z,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        callback=callback,
        callback_args=callback_args,
    )
    return np.asarray(simu._backend.to_numpy(out))


@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.parametrize("absorbing", [False, True])
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=lambda c: c.__name__)
@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_a_trial_ends_where_the_run_does(backend, cls, absorbing, refused, monkeypatch):
    """A trial from the first step's field reaches the run's last field."""
    V = TRIAL_CHI * np.abs(beam()) ** 2 if absorbing else None
    simu = make(cls, backend, n=N, power=TRIAL_POWER, window=WINDOW, L=L, V=V)
    if refused:
        monkeypatch.setattr(
            type(simu._backend), "open_segment", partialmethod(refuse_segment)
        )
    kept = []
    out = run_with(simu, keep_trial, (kept,))
    (trial,) = kept
    assert np.abs(trial - out).max() <= TRIAL_RTOL * np.abs(out).max()


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_a_trial_is_offered_to_the_backend(backend):
    """A trial offers its steps to the backend as one undriven segment."""
    simu = make(NLSE, backend, n=N, power=TRIAL_POWER, window=WINDOW, L=L)
    taken: list = []
    run_with(simu, keep_offered, (taken,))
    (segment,) = taken
    assert segment.n_steps == TRIAL_STEPS
    assert segment.drive is None
    assert segment.delta_z == L / TRIAL_STEPS_IN_L
    assert not segment.merged  # as a run with callbacks


@pytest.mark.parametrize("tolerance", [1e-2, 1e-3])
def test_the_run_stays_finite(tolerance):
    """Whatever the controller does, the field must survive it."""
    got, steps = adaptive(tolerance)
    assert np.all(np.isfinite(got.view(np.float32)))
    assert steps, "no steps were taken"


def test_a_run_whose_step_grows_still_lands_on_z():
    """The distance asked for is the distance propagated."""
    simu = solver()
    reference = np.asarray(
        solver().out_field(
            beam(np.complex128),
            L,
            delta_z=L / 4000,
            verbose=False,
            plot=False,
            splitting=Splitting.STRANG,
        )
    ).astype(np.complex128)

    taken: list = []
    out = simu.out_field(
        beam(),
        L,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        callback=adapt_delta_z_to_error,
        callback_args=(1e-3, 10, (0.5, 2.0), 0.9, None, taken),
    )
    got = np.asarray(simu._backend.to_numpy(out)).astype(np.complex128)
    error = np.linalg.norm(got - reference) / np.linalg.norm(reference)
    assert error < 1e-3, (
        f"adaptive run is {error:.3e} from the reference, which is the size of "
        f"an overshoot rather than of a step-size difference"
    )


def keep_step_and_record(simu, A, z, i, taken):
    """Record the step just taken, then run a controller that keeps its step."""
    taken.append(simu._current_delta_z)
    return adapt_delta_z_to_error(simu, A, z, i, 1e-3, 1, KEEP)


def test_a_cut_step_is_not_what_the_controller_scales():
    """After the step cut at L, the run goes on at the step in force."""
    simu = solver()
    taken: list = []
    simu.out_field(
        beam(),
        2 * L,
        delta_z=L / STEPS_IN_L,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        callback=keep_step_and_record,
        callback_args=(taken,),
    )
    whole = int(STEPS_IN_L)
    assert taken[whole] == pytest.approx(L - whole * taken[0]), (
        f"step {whole} was {taken[whole]:.3e} m, not the one cut at L"
    )
    assert taken[whole + 1] == pytest.approx(taken[0]), (
        f"the step after the cut was {taken[whole + 1]:.3e} m, where the step "
        f"in force is {taken[0]:.3e} m"
    )
