"""``simu.propagator``: assigned in a callback it is stepped with; unread, not built."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, WAIST, as_numpy, make
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.backends import get_backend

# Points per axis: a grid whose propagator a kernel reads whole, and one it takes as
# factors on CL (MLX takes factors at both).
SIZES = (64, 256)
DELTA_Z = 1e-4  # m
BEFORE, AFTER = 3, 4  # steps before the assignment, and after it
STEPS = BEFORE + AFTER
OTHER_K = 0.25  # the assigned propagator's wavenumber over the solver's
# Of the field's largest modulus: complex64 rounding over STEPS, whose own propagator
# instead of the one assigned is at least DISTINCT off.
RTOL = 1e-5
DISTINCT = 100 * RTOL
LINEAR = {"n2": 0, "alpha": 0, "V": None}
RUNS = [
    (NLSE, {}),
    (NLSE, {"splitting": Splitting.STRANG}),
    (NLSE, {"method": Method.RK4}),
    (CNLSE, {}),
]
IDS = ["lie", "strang", "RK4", "coupled"]


def solver(cls, backend, n, k_scale=1.0):
    """Return a linear solver, its wavenumbers scaled by k_scale."""
    physics = {**LINEAR, "n12": 0} if cls is CNLSE else LINEAR
    simu = make(cls, backend, n=n, **physics)
    simu.k *= k_scale
    if cls is CNLSE:
        simu.k2 *= k_scale
    return simu


def field(simu, dtype=np.complex64):
    """Return a Gaussian narrow enough to diffract, one per component."""
    radius = simu.XX**2 + (simu.YY - WAIST / 8) ** 2
    beam = np.exp(-radius / (WAIST / 8) ** 2).astype(dtype)
    return np.stack([beam, 2 * beam]) if isinstance(simu, CNLSE) else beam


def run(simu, E, steps, **kw):
    """Propagate E over so many steps; return the field on the host."""
    kw = {"delta_z": DELTA_Z, "verbose": False, "plot": False, "normalize": False, **kw}
    return as_numpy(simu, simu.out_field(E.copy(), steps * DELTA_Z, **kw))


def assign_at(simu, A, z, i, value, step):
    """Assign the propagator value after the run's step (0 for its first)."""
    if i == step:
        simu.propagator = value


def assert_fields(got, expected, what):
    """Assert that two fields agree to rounding."""
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error <= RTOL, f"{what}: {error:.2e}"


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("cls,kw", RUNS, ids=IDS)
@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_assigned_in_a_callback_it_is_what_the_next_steps_take(backend, cls, kw, n):
    """The steps after the callback are those of the solver it was read from."""
    own, other = solver(cls, backend, n), solver(cls, backend, n, OTHER_K)
    E = field(own)
    expected = run(other, run(own, E, BEFORE, **kw), AFTER, **kw)
    unassigned = run(own, E, STEPS, **kw)
    assert np.abs(unassigned - expected).max() > DISTINCT * np.abs(expected).max()

    simu = solver(cls, backend, n)
    args = (other.propagator, BEFORE - 1)
    got = run(simu, E, STEPS, callback=assign_at, callback_args=args, **kw)
    assert_fields(got, expected, "the assigned propagator was not stepped with")
    np.testing.assert_array_equal(simu.propagator, other.propagator)
    assert_fields(run(simu, E, STEPS, **kw), unassigned, "it outlived its run")


def assign_then_change_step(simu, A, z, i, value):
    """Assign value for the second step, halve the third, then go back."""
    if i == 0:
        simu.propagator = value
        return None
    else:
        return DELTA_Z / 2 if i == 1 else DELTA_Z


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_a_new_step_drops_the_one_assigned(backend):
    """Back at the first step size, the run takes its own propagator again."""
    n = SIZES[-1]
    own, other = solver(NLSE, backend, n), solver(NLSE, backend, n, OTHER_K)
    E = field(own)
    expected = run(other, run(own, E, STEPS - 1), 1)
    simu = solver(NLSE, backend, n)
    args = (other.propagator,)
    got = run(simu, E, STEPS, callback=assign_then_change_step, callback_args=args)
    assert_fields(got, expected, "only the second step takes the one assigned")


def scale_in_place(simu, A, z, i, factor):
    """Scale the propagator in force after the first step, in place."""
    if i == 0:
        simu.propagator *= factor


def test_an_edit_in_place_does_not_reach_the_next_run():
    """The cache gives up the array ``simu.propagator *= x`` edits."""
    simu = solver(NLSE, "CPU", SIZES[0])
    E = field(simu)
    expected, own = run(simu, E, STEPS), simu.propagator.copy()
    edited = run(simu, E, STEPS, callback=scale_in_place, callback_args=(4.0,))
    assert np.abs(edited - expected).max() > DISTINCT * np.abs(expected).max()
    assert_fields(run(simu, E, STEPS), expected, "the next run steps with the edit")
    np.testing.assert_array_equal(simu.propagator, own)


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_one_of_another_shape_is_refused(backend):
    """A kernel would read past its end."""
    simu = solver(NLSE, backend, SIZES[0])
    args = (np.zeros((2, 2), np.complex64), 0)
    with pytest.raises(ValueError, match="has shape"):
        run(simu, field(simu), STEPS, callback=assign_at, callback_args=args)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
def test_a_yoshida_run_says_it_does_not_use_it():
    """Its sub-steps have a propagator each."""
    simu = solver(NLSE, "CPU", SIZES[0])
    E = field(simu)
    args = (np.zeros((SIZES[0],) * 2, np.complex64), 0)
    kw = {"splitting": Splitting.YOSHIDA}
    expected = run(simu, E, STEPS, **kw)
    with pytest.warns(UserWarning, match="one propagator per sub-step"):
        got = run(simu, E, STEPS, callback=assign_at, callback_args=args, **kw)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "backend", [b for b in AVAILABLE_BACKENDS if get_backend(b).is_device_backend]
)
def test_steps_taken_from_the_factors_build_no_grid(backend):
    """A 2D scalar run holds no propagator grid until one is read."""
    simu = solver(NLSE, backend, SIZES[-1])
    # OpenCL takes a cut step from the grid (kernels.split_step_fused).
    run(simu, field(simu), STEPS if backend == "CL" else STEPS - 0.5)
    steps = [vars(step) for step in simu._propagator_cache.values()]
    assert steps, "no propagator cached: nothing is checked"
    assert all("grid" not in step and "multiplier" not in step for step in steps)
