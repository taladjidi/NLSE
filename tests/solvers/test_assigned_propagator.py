"""``simu.propagator``: assigned in a callback it is stepped with; unread, not built."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, WAIST, as_numpy, make, stub_tuner
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.backends import get_backend
from NLSE.callbacks import adapt_delta_z_to_error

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
def test_steps_taken_from_the_factors_build_no_grid(monkeypatch, backend):
    """A 2D scalar run holds no propagator grid until one is read."""
    stub_tuner(monkeypatch)
    simu = solver(NLSE, backend, SIZES[-1])
    if backend == "CL" and simu._backend._fused_axis is None:
        pytest.skip("this OpenCL device has no fused-axis passes")
    # OpenCL takes a cut step from the grid (kernels.split_step_fused).
    run(simu, field(simu), STEPS if backend == "CL" else STEPS - 0.5)
    assert kept_arrays(simu) and not any(kept_arrays(simu))
    # A new step, on a distance its steps divide: 1 + 2 (STEPS - 1) of them.
    args = (DELTA_Z / 2,)
    run(simu, field(simu), STEPS, callback=take_step, callback_args=args)
    assert len(kept_arrays(simu)) >= 2 and not any(kept_arrays(simu))


def kept_arrays(simu):
    """Return how many grid-sized arrays each cached step keeps."""
    return [arrays_of(step) for step in simu._propagator_cache.values()]


def arrays_of(step):
    """Count a step's arrays: its two forms, and one its build only hands back."""
    kept = {
        id(vars(step)[form]) for form in ("grid", "multiplier") if form in vars(step)
    }
    built = step._build()
    return len(kept | {id(built)} if step._build() is built else kept)


def take_step(simu, A, z, i, step):
    """Ask for the same step after every step."""
    return step


def read_and_shrink(simu, A, z, i, reads):
    """Take a smaller step after each, reading the propagator in force or not."""
    if reads:
        assert simu.propagator is not None
    return DELTA_Z / (i + 2)


class CrossDispersion(NLSE):
    """An NLSE with a K_x K_y term: no factors, its increment built whole."""

    def _compute_propagator_rk4(self):
        """Add a cross term to NLSE's operator."""
        cross = -0.1j * self.Kxx * self.Kyy / self.k
        return super()._compute_propagator_rk4() + cross


@pytest.mark.parametrize(
    "cls,reads", [(NLSE, True), (CrossDispersion, False)], ids=["read", "cross term"]
)
@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_a_step_no_longer_in_force_keeps_one_array(backend, cls, reads):
    """Eight cached steps hold eight grids, and the one in force its multiplier."""
    simu = solver(cls, backend, SIZES[0])
    kw = {"callback": read_and_shrink, "callback_args": (reads,)}
    run(simu, field(simu), 2.5, **kw)
    kept = kept_arrays(simu)
    assert len(kept) > 3, "too few step sizes to tell"
    assert sum(kept) <= len(kept) + 1, f"arrays a cached step: {kept}"


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_cut_steps_keep_one_array(backend):
    """The step that ends a segment gives its multiplier up after it."""
    simu = solver(CrossDispersion, backend, SIZES[0])
    simu.L = 1.25 * DELTA_Z
    run(simu, field(simu), 2.75)
    kept = kept_arrays(simu)
    assert len(kept) == 3 and sum(kept) <= 4, f"arrays a cached step: {kept}"


class Hooked(NLSE):
    """A solver whose step methods need an array, as the docs promise them."""

    seen = ()

    def _note(self, hook, propagator):
        """Record the hook, and read what an array has."""
        assert propagator.dtype is not None and propagator[..., 0].ndim
        self.seen = {*self.seen, hook}

    def _split_step(self, A, A_sq, V, propagator, *args):
        """Take NLSE's step."""
        self._note("_split_step", propagator)
        return super()._split_step(A, A_sq, V, propagator, *args)

    def split_step_RK4(self, A, V, propagator, *args):
        """Take NLSE's step."""
        self._note("split_step_RK4", propagator)
        return super().split_step_RK4(A, V, propagator, *args)

    def split_step_yoshida(self, A, A_sq, V, propagators, *args):
        """Take NLSE's step."""
        for propagator in propagators:
            self._note("split_step_yoshida", propagator)
        return super().split_step_yoshida(A, A_sq, V, propagators, *args)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(
    "kw,hooks",
    [
        ({}, {"_split_step"}),
        ({"method": Method.RK4}, {"split_step_RK4"}),
        ({"splitting": Splitting.YOSHIDA}, {"_split_step", "split_step_yoshida"}),
        ({"callback": adapt_delta_z_to_error}, {"_split_step"}),
    ],
    ids=["split", "RK4", "yoshida", "trial"],
)
@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_an_overridden_step_method_is_handed_an_array(backend, kw, hooks):
    """And super() steps with what the run would have: the field is unchanged."""
    simu, own = (solver(cls, backend, SIZES[-1]) for cls in (Hooked, NLSE))
    E = field(own)
    assert_fields(
        run(simu, E, STEPS, **kw), run(own, E, STEPS, **kw), "super() differs"
    )
    assert simu.seen == hooks


class PassedThrough(NLSE):
    """A solver whose ``_build_propagator`` returns NLSE's array."""

    def _build_propagator(self, dtype, delta_z):
        """Return NLSE's."""
        return super()._build_propagator(dtype, delta_z)


def test_the_solvers_own_array_keeps_its_factors():
    """Returned by an override, or handed to a step by hand, it is still its step."""
    simu, dtype = solver(PassedThrough, "CPU", SIZES[-1]), np.dtype(np.complex64)
    step = simu._step_for(dtype, DELTA_Z)
    assert step is simu._as_step(simu._build_propagator(dtype, DELTA_Z))
    assert simu._propagator_factors(step, SIZES[-1]) is not None
    simu._precompute_step_constants(None, dtype)  # a run before its first propagator
    foreign = simu._as_step(step.grid.copy())
    assert not foreign.unnorm and simu._propagator_factors(foreign, SIZES[-1]) is None


def is_step_in_force(simu, A, z, i, found):
    """Record whether the array in force stands for its step."""
    found.append(simu._as_step(simu.propagator) is simu._linear)


@pytest.mark.parametrize("kw", [{}, {"method": Method.RK4}], ids=["split", "RK4"])
def test_the_array_in_force_stands_for_its_step(kw):
    """So a run's RK4 step, handed the array, leaves out the transform's 1/N."""
    simu, found = solver(NLSE, "CPU", SIZES[0]), []
    run(simu, field(simu), 2, callback=is_step_in_force, callback_args=(found,), **kw)
    assert found == [True, True]


DEVICES = [b for b in AVAILABLE_BACKENDS if get_backend(b).is_device_backend]


def assign_device(simu, A, z, i, value, propagators):
    """Assign value as a device array of its own dtype, and keep what is in force."""
    if i == 0:
        simu.propagator = simu._backend.from_numpy(value)
        propagators.append(simu.propagator)


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
@pytest.mark.parametrize("backend", DEVICES)
def test_a_device_array_is_taken_at_the_fields_dtype(backend, dtype):
    """A kernel reads the field's dtype, whatever that of the array assigned."""
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision here")
    simu = solver(NLSE, backend, SIZES[0])
    E = field(simu)
    value = (simu.Kxx**2 / np.max(simu.Kxx**2) - 1).astype(dtype) / 2
    args = (value.astype(np.complex64), 0)
    expected = run(simu, E, STEPS, callback=assign_at, callback_args=args)
    in_force = []
    args = (value, in_force)
    got = run(simu, E, STEPS, callback=assign_device, callback_args=args)
    assert as_numpy(simu, in_force[0]).dtype == np.complex64
    assert_fields(got, expected, "the device array was misread")


def test_none_is_refused_in_a_run():
    """A run cannot step without one; between runs it clears the last run's."""
    simu = solver(NLSE, "CPU", SIZES[0])
    with pytest.raises(ValueError, match="assign an array"):
        run(simu, field(simu), STEPS, callback=assign_at, callback_args=(None, 0))
    simu.propagator = None
    assert simu.propagator is None


def assign_and_change_step(simu, A, z, i, value):
    """Assign value and ask for another step, in one round."""
    if i == 0 and value is not None:
        simu.propagator = value
    return DELTA_Z / 2


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_assigned_with_a_new_step_it_is_not_used(backend):
    """The new step builds its own."""
    simu, other = (solver(NLSE, backend, SIZES[-1], k) for k in (1.0, OTHER_K))
    E = field(simu)
    run(other, E, 1)
    fields = [
        run(simu, E, STEPS, callback=assign_and_change_step, callback_args=(value,))
        for value in (None, other.propagator)
    ]
    assert_fields(fields[1], fields[0], "the array assigned was used")
