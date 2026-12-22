"""What out_field accepts for its step and its callbacks."""

import math
from unittest import mock

import numpy as np
import pytest
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.callbacks import adapt_delta_z_to_error
from NLSE.solvers import nlse

N = 32
WINDOW = 1e-2  # m
WAIST = 2e-3  # m
L = 1e-3  # m
STEP = 2e-4  # m, divides L into 5
# One check of the splitting and one of the method, however many steps run.
CHECKS_PER_CALL = 2
RUNAWAY = 100  # callback calls; the longest run here takes 10
# Steps at which a plain running sum of the position has drifted past the
# solver's round-off allowance: 10000 steps of L / 10000 ended 2.3e-16 m short.
LONG_RUN_STEPS = 10_000
# (z, delta_z, steps) in m: distances on a step boundary to round-off.
# 0.3e-3 / 0.1e-3 is 2.9999999999999996, and ten steps of 1e-4 m end 3e-16 m
# short of the second distance; the last two are less than a step, and none.
STEP_COUNTS = [
    (0.3e-3, 0.1e-3, 3),
    (L + 3e-16, 1e-4, 10),
    (0.5e-4, 1e-4, 1),
    (0.0, 1e-4, 0),
]


def solver(backend):
    """Return a small lossless solver.

    Args:
        backend (str): Backend to run on.

    Returns:
        NLSE: The solver.
    """
    return NLSE(
        alpha=0.0,
        power=1.0,
        window=WINDOW,
        n2=-1e-9,
        V=None,
        L=L,
        NX=N,
        NY=N,
        backend=backend,
    )


def beam(simu):
    """Return a Gaussian field."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)


def record_position(simu, A, z, i, seen):
    """Append the position the callback is handed."""
    seen.append(z)


def fail_if_endless(simu, A, z, i):
    """Raise once a run has taken more steps than any here needs.

    A zero step never ends the run, and a test that can only hang is not one.
    """
    if i > RUNAWAY:
        raise RuntimeError(f"the run is still going after {i} steps")


def return_step(simu, A, z, i, step):
    """Ask the loop for this step."""
    return step


@pytest.mark.parametrize(
    "option,value,expected",
    [
        ("splitting", "lie", "splitting must be a Splitting member"),
        ("splitting", "STRANG", "splitting must be a Splitting member"),
        ("splitting", Method.RK4, "splitting must be a Splitting member"),
        ("method", "RK4", "method must be a Method member"),
        ("method", Splitting.LIE, "method must be a Method member"),
    ],
)
def test_a_scheme_that_is_not_a_member_is_refused(backend, option, value, expected):
    """A string, even a member's value, never selects a scheme."""
    simu = solver(backend)
    with pytest.raises(TypeError, match=expected) as refused:
        simu.out_field(beam(simu), L, delta_z=STEP, verbose=False, **{option: value})
    assert repr(value) in str(refused.value), "the error must show what it got"


@pytest.mark.parametrize("cls,extra", [(NLSE, {}), (CNLSE, {"n12": -1e-10})])
def test_split_step_refuses_a_string(cls, extra):
    """split_step is public too, so it checks the splitting it is handed."""
    simu = cls(
        alpha=0.0,
        power=1.0,
        window=WINDOW,
        n2=-1e-9,
        V=None,
        L=L,
        NX=N,
        NY=N,
        backend="CPU",
        **extra,
    )
    with pytest.raises(TypeError, match="splitting must be a Splitting member"):
        simu.split_step(None, None, None, None, [], STEP, "strang")


@pytest.mark.parametrize("delta_z", [1e-4j, complex(1e-4, 0), np.complex64(1e-4)])
def test_a_complex_step_is_refused(backend, delta_z):
    """Imaginary time is not supported, and says so rather than crashing."""
    simu = solver(backend)
    with pytest.raises(TypeError, match="imaginary-time"):
        simu.out_field(beam(simu), L, delta_z=delta_z, verbose=False)


def test_a_list_of_callbacks_runs_with_default_arguments(backend):
    """Each callback of a list is called at every step, at the field's position."""
    simu = solver(backend)
    first, second = [], []
    simu.out_field(
        beam(simu),
        L,
        delta_z=STEP,
        verbose=False,
        callback=[
            lambda s, A, z, i: first.append(z),
            lambda s, A, z, i: second.append(z),
        ],
    )
    expected = [STEP * (k + 1) for k in range(round(L / STEP))]
    assert first == pytest.approx(expected), f"first callback saw {first}"
    assert second == pytest.approx(expected), f"second callback saw {second}"


def test_a_list_of_callbacks_with_too_few_arguments_is_refused(backend):
    """Arguments given for a list must still come one tuple per callback."""
    simu = solver(backend)
    with pytest.raises(ValueError, match=r"zip.*shorter"):
        simu.out_field(
            beam(simu),
            L,
            delta_z=STEP,
            verbose=False,
            callback=[record_position, record_position],
            callback_args=[([],)],
        )


@pytest.mark.parametrize("delta_z", [0.0, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("callback", [None, fail_if_endless])
def test_a_step_that_is_zero_or_not_finite_is_refused(backend, delta_z, callback):
    """A zero step with a callback never returned; a NaN one returned the input."""
    simu = solver(backend)
    with pytest.raises(ValueError, match="not a step"):
        simu.out_field(beam(simu), L, delta_z=delta_z, verbose=False, callback=callback)


@pytest.mark.parametrize("z", [math.nan, math.inf])
def test_a_distance_that_is_not_finite_is_refused(backend, z):
    """A NaN distance returned the input; an infinite one never returned."""
    simu = solver(backend)
    with pytest.raises(ValueError, match="finite"):
        simu.out_field(
            beam(simu), z, delta_z=STEP, verbose=False, callback=fail_if_endless
        )


@pytest.mark.parametrize(
    "returned, error",
    [(0.0, ValueError), (math.nan, ValueError), (1e-4j, TypeError)],
)
def test_a_callback_cannot_return_what_out_field_refuses(backend, returned, error):
    """A step a callback returns is checked like the one out_field is given."""
    simu = solver(backend)
    with pytest.raises(error, match="delta_z"):
        simu.out_field(
            beam(simu),
            L,
            delta_z=STEP,
            verbose=False,
            callback=[return_step, fail_if_endless],
            callback_args=[(returned,), ()],
        )


@pytest.mark.parametrize("z, delta_z, count", STEP_COUNTS)
@pytest.mark.parametrize("direction", [1, -1])
def test_round_off_neither_drops_a_step_nor_adds_a_sliver(
    backend, z, delta_z, count, direction
):
    """A run takes the steps that fit, and ends where it was asked to."""
    simu = solver(backend)
    seen = []
    simu.out_field(
        beam(simu),
        z,
        delta_z=direction * delta_z,
        verbose=False,
        callback=record_position,
        callback_args=(seen,),
    )
    assert len(seen) == count, f"{len(seen)} steps over {z:g} m at {delta_z:g} m"
    end = seen[-1] if seen else 0.0
    assert end == pytest.approx(direction * z, rel=1e-12), f"ended at {end!r} m"


@pytest.mark.parametrize("direction", [1, -1])
def test_a_long_run_takes_no_sliver_of_a_step(direction):
    """Ten thousand steps that divide the distance are ten thousand steps."""
    simu = solver("CPU")
    seen = []
    simu.out_field(
        beam(simu),
        L,
        delta_z=direction * L / LONG_RUN_STEPS,
        verbose=False,
        callback=record_position,
        callback_args=(seen,),
    )
    assert len(seen) == LONG_RUN_STEPS, f"{len(seen)} steps"
    assert seen[-1] == pytest.approx(direction * L, rel=1e-12)


@pytest.mark.parametrize("callback", [None, fail_if_endless])
def test_a_distance_of_whole_steps_takes_no_cut_one(backend, callback):
    """Three steps cover 0.3e-3 m, though the quotient is 2.9999999999999996."""
    simu = solver(backend)
    z, delta_z, _ = STEP_COUNTS[0]
    with mock.patch.object(
        simu, "_take_partial_step", wraps=simu._take_partial_step
    ) as cut:
        simu.out_field(beam(simu), z, delta_z=delta_z, verbose=False, callback=callback)
    assert cut.call_count == 0, f"{cut.call_count} cut steps in a run of 3 whole"


@pytest.mark.parametrize("splitting", list(Splitting), ids=lambda s: s.name)
def test_the_scheme_is_checked_once_per_call_not_per_step(splitting):
    """Steps, Yoshida's sub-steps and the error trials skip the check."""
    simu = solver("CPU")
    with mock.patch.object(
        nlse, "require_member", wraps=nlse.require_member
    ) as checked:
        simu.out_field(
            beam(simu),
            L,
            delta_z=STEP,
            splitting=splitting,
            verbose=False,
            callback=adapt_delta_z_to_error,
            callback_args=(1e-4, 1),
        )
    assert checked.call_count == CHECKS_PER_CALL


def test_callback_invalid_raises(backend):
    """Invalid callback type raises ValueError."""
    simu = solver(backend)

    with pytest.raises(ValueError, match="callbacks should be a callable"):
        simu.out_field(
            beam(simu), L, verbose=False, plot=False, callback="not_a_callable"
        )
