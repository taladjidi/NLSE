"""What drives a DDGPE run: its noise, its lasers, and the callbacks it takes."""

import functools
import itertools
import warnings
from unittest import mock

import numpy as np
import pytest
from NLSE import DDGPE, Splitting
from NLSE.solvers import ddgpe
from NLSE.solvers.step_size import DEFAULT_MIN_STEPS

N = 256
WINDOW = 256.0  # one unit per pixel, so dX dY = 1
GAMMA = 0.1  # exciton loss rate, in inverse units of time
GAMMA2 = 0.4  # cavity loss rate, distinct so each component's own is checked
# One exciton loss rate per batch member, in inverse units of time.
MEMBER_GAMMA = np.array([0.1, 0.4, 1.6]).reshape(3, 1, 1)
# One pump rate per batch member, a multiple of F0.
MEMBER_DRIVES = np.array([1.0, 2.0, 4.0])
# The batches a rate per member drives: the members alone, and behind an outer
# axis of 2 that the rate broadcasts along.
RATE_BATCHES = [(MEMBER_DRIVES.size,), (2, MEMBER_DRIVES.size)]
# The asked step the edge test's profile is sampled at, in ps.
EDGE_STEP = 1e-3
NOISE = 3.0  # multiple of sqrt(gamma / 4 dX dY)
STEPS = (2e-3, 1e-3, 5e-4)
SEED = 0
# A batch of three coupled fields on the noise tests' grid.
BATCH_SHAPE = (3, 2, N, N)
# 5 sigma of the mean of N**2 exponential draws, each with std equal to its mean.
NOISE_RTOL = 5 / N
T = 1.0
F0 = 1.0  # pump amplitude, in units of the field per unit time
PUMP_DT = 0.05
SAMPLES = round(T / PUMP_DT)  # one per asked step over T
# On for the first 0.4 T, then off, so the run's last step is undriven.
PROFILE = np.r_[np.ones(8), np.zeros(SAMPLES - 8)]
PUMP_EXACT = -1j * F0 * 0.4 * T  # -i F0 times the profile's integral
# Reviewer's case: half of T at a fine step, the drive F(t) = t.
HALF = 0.5
FINE_DT = 0.01
FINE_EXACT = -1j * F0 * FINE_DT**2 * sum(range(50))  # -i dt sum_j j dt, j < 50
# Cavity energy putting the dispersion cap below PUMP_DT, in inverse time units.
CAPPED_W = 10.0
SMALL_N = 32
# Every kind of profile shape a drive takes (N a grid side), by the field's batch.
# Bounds of an uneven profile's parts, multiples of F0 (dimensionless).
UNEVEN_LOW, UNEVEN_HIGH = 0.5, 1.5
PROFILE_SHAPES = [
    ((), (SMALL_N, SMALL_N)),
    ((), (1, SMALL_N, SMALL_N)),
    ((), (1, 1, SMALL_N, SMALL_N)),
    ((), (1, SMALL_N)),
    ((), (SMALL_N,)),
    ((), ()),
    ((3,), (1, SMALL_N, SMALL_N)),
    ((3,), (3, SMALL_N, SMALL_N)),
    ((3,), (1, 1, SMALL_N)),
    ((3,), (3, 1, SMALL_N)),
]
# Exact up to float32 sums of order-one terms over at most a few hundred steps.
PUMP_ATOL = 1e-6
# Runs that are not a whole number of CUT_DT steps, with the integral of
# CUT_PROFILE over each: two steps and a tenth, then less than one step.
CUT_DT = 0.1
CUT_PROFILE = np.array([1.0, 2.0, 4.0])
CUT_RUNS = [(0.21, 0.1 * 1.0 + 0.1 * 2.0 + 0.01 * 4.0), (0.03, 0.03 * 1.0)]
# A callback multiplies the default step by this once, after the first step:
# DEFAULT_MIN_STEPS - 1 = 9 is then three whole steps of 3.
STEP_FACTOR = 3
# A coupled pair, where the step no longer commutes with the drive: rad/ps, and
# 1/ps for the loss. Steps in ps, their errors far over float32's.
COUPLED_OMEGA = 3.0
COUPLED_OMEGA_EXC = 0.5
COUPLED_OMEGA_CAV = 0.2
COUPLED_DETUNING = -0.7
COUPLED_GAMMA = 0.5
COUPLED_NU = 3.0
COUPLED_STEPS = (0.04, 0.02, 0.01)
COUPLED_LIE_RATIO = 2.5  # a first-order error falls by 2 a halving
# A run of 3 whole steps and half of a fourth, and the pump over each.
CUT_STEPS = 3.5
CUT_SAMPLES = (1.0, 2.0, 3.0, 4.0)
CUT_RTOL = 1e-5  # float32 sums of 5 kicks
# A rate that changes at every asked step: a ramp up to 1 over the samples.
RAMP = np.arange(1, SAMPLES + 1) / SAMPLES
# The factor a test callback scales the pump's spatial profile by, each step.
PUMP_GROWTH = 2
# One lossy, detuned cavity mode driven by F0 exp(-i CLOSED_NU t), each profile
# sample taken at its step's midpoint, from an empty field: i dC/dt = a C + F
# gives C(t) = -F0 (exp(-i NU t) - exp(-i a t)) / (a - NU). All in the solver's
# units (ps, rad/ps, field per ps); the first step is under the solver's cap.
CLOSED_GAMMA = 1.0  # loss rate, 1/ps
CLOSED_DETUNING = -1.0  # rad/ps: the cavity 1 rad/ps above the pump
CLOSED_NU = 10.0  # rad/ps: a fast drive, its sampling error far over float32's
CLOSED_DT = 0.02  # ps
CLOSED_HALVINGS = 2  # CLOSED_DT, its half and its quarter
# Each halving of the step divides the error by 3.83 to 4.16 (CPU, CL, MLX,
# Lie and Strang, drive-only and called back; M3 Max), by 2.07 with the drive
# after the step (a0569d2): between second order's 4 and first order's 2.
CLOSED_RATIO = 3.5
# Measured 1.325e-3 at CLOSED_DT, 1.20e-2 with the drive after the step.
CLOSED_RTOL = 2e-3


def quiet(simu):
    """Return an undriven noise solver, its generator seeded."""
    simu.seed(SEED)
    return simu


def noise_solver(backend):
    """Return a DDGPE whose two components have different loss rates, seeded."""
    return quiet(unseeded_noise_solver(backend))


def unseeded_noise_solver(backend):
    """Return a DDGPE whose two components have different loss rates."""
    simu = DDGPE(
        gamma=GAMMA,
        power=1,
        window=WINDOW,
        g=0,
        omega=0,
        T=T,
        omega_exc=0,
        omega_cav=0,
        detuning=0,
        k_z=1.0,
        NX=N,
        NY=N,
        backend=backend,
    )
    simu.gamma2 = GAMMA2
    return simu


def added_noise(simu, shape=(2, N, N)):
    """Return the noise one add_noise call adds to a zero field, on the host."""
    simu._current_delta_z = STEPS[0]
    A = simu._backend.from_numpy(np.zeros(shape, np.complex64))
    DDGPE.add_noise(simu, A, STEPS[0], 0, NOISE)
    return np.asarray(simu._backend.to_numpy(A))


def test_one_seed_draws_the_same_noise_on_every_backend(backend):
    """Seeded alike, a batch on any backend gets the CPU's noise, bit for bit."""
    got = {
        name: added_noise(noise_solver(name), BATCH_SHAPE) for name in ("CPU", backend)
    }
    np.testing.assert_array_equal(got[backend], got["CPU"])


def test_a_seed_repeats_its_noise_and_another_does_not(backend):
    """Seeding restarts the sequence: the same seed again, the same noise."""
    simu = unseeded_noise_solver(backend)
    draws = []
    for seed in (SEED, SEED, SEED + 1):
        simu.seed(seed)
        draws.append(added_noise(simu))
    np.testing.assert_array_equal(draws[1], draws[0])
    assert not np.allclose(draws[2], draws[0]), "two seeds drew the same noise"


def test_each_call_draws_new_noise(backend):
    """Two steps of one seeded run add different noise."""
    simu = noise_solver(backend)
    first, second = added_noise(simu), added_noise(simu)
    assert not np.allclose(first, second), "two calls drew the same noise"


def test_no_noise_launches_nothing_and_still_draws(backend):
    """At noise 0 the field is untouched, and the next call draws a step later."""
    reference = noise_solver(backend)
    added_noise(reference)
    expected = added_noise(reference)
    simu = noise_solver(backend)
    simu._current_delta_z = STEPS[0]
    start = np.ones((2, N, N), np.complex64)
    A = simu._backend.from_numpy(start.copy())
    with mock.patch.object(simu._backend.kernels, "add_noise") as kernel:
        DDGPE.add_noise(simu, A, STEPS[0], 0, 0)
    kernel.assert_not_called()
    np.testing.assert_array_equal(np.asarray(simu._backend.to_numpy(A)), start)
    np.testing.assert_array_equal(added_noise(simu), expected)


def test_a_switch_of_backend_continues_the_noise(backend):
    """A switch of backend neither restarts the noise's sequence nor changes it."""
    reference = noise_solver("CPU")
    added_noise(reference)
    expected = added_noise(reference)
    simu = noise_solver("CPU")
    added_noise(simu)
    simu.backend = backend
    np.testing.assert_array_equal(added_noise(simu), expected)


def test_numpys_seed_does_not_seed_the_noise():
    """Unseeded solvers draw apart, whatever np.random.seed was given."""
    draws = []
    for _ in range(2):
        np.random.seed(SEED)
        draws.append(added_noise(unseeded_noise_solver("CPU")))
    assert not np.allclose(draws[0], draws[1]), "np.random.seed seeded the noise"


@pytest.mark.parametrize(
    "seed, error", [(-1, ValueError), (2**64, ValueError), (1.5, TypeError)]
)
def test_seed_refuses_what_is_not_a_64_bit_key(seed, error):
    """A key is an integer in [0, 2**64)."""
    with pytest.raises(error):
        unseeded_noise_solver("CPU").seed(seed)


@pytest.mark.parametrize("dt", STEPS)
def test_noise_intensity_per_unit_time_is_step_independent(backend, dt):
    """One call adds noise**2 gamma / (2 dX dY) of intensity per unit time."""
    simu = noise_solver(backend)
    simu._current_delta_z = dt
    A = simu._backend.from_numpy(np.zeros((2, N, N), np.complex64))
    DDGPE.add_noise(simu, A, dt, 0, NOISE)
    out = np.asarray(simu._backend.to_numpy(A))
    area = simu.delta_X * simu.delta_Y
    for component, gamma in ((0, GAMMA), (1, GAMMA2)):
        rate = np.mean(np.abs(out[component]) ** 2) / dt
        expected = NOISE**2 * gamma / (2 * area)
        assert rate == pytest.approx(expected, rel=NOISE_RTOL), (
            f"component {component} gains {rate:.4g} per unit time at dt={dt}"
        )


def pump_solver(backend, omega_cav=0.0, n=SMALL_N):
    """Return a DDGPE with no coupling, loss or interaction, cavity uniform."""
    return DDGPE(
        gamma=0,
        power=1,
        window=n,
        g=0,
        omega=0,
        T=T,
        omega_exc=omega_cav,
        omega_cav=omega_cav,
        detuning=0,
        k_z=1.0,
        NX=n,
        NY=n,
        backend=backend,
    )


def pump_args(simu, profile):
    """Return laser_excitation arguments: a uniform pump, no probe."""
    shape = (simu.NY, simu.NX)
    pump = np.full(shape, F0, np.complex64)
    return [(pump, profile, np.zeros(shape, np.complex64), 0 * profile)]


def cavity(simu, out):
    """Return the mean cavity field on the host."""
    return complex(np.mean(np.asarray(simu._backend.to_numpy(out))[1]))


def record_step(simu, A, t, i, seen):
    """Append the step just taken to seen."""
    seen.append(simu._current_delta_z)


def run_pump(simu, t, profile, delta_z, callback=None, extra_args=()):
    """Run from an empty field with the pump on, and return the mean cavity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            np.zeros((2, simu.NY, simu.NX), np.complex64),
            t,
            None,
            delta_z=delta_z,
            verbose=False,
            callback=callback,
            callback_args=[*pump_args(simu, profile), *extra_args],
        )
    return cavity(simu, out)


def test_run_shorter_than_T_takes_one_sample_per_step(backend):
    """Half of T at dt = 0.01 against F(t) = t gives -i dt sum_j j dt."""
    simu = pump_solver(backend)
    profile = np.arange(0, HALF + FINE_DT, FINE_DT)
    got = run_pump(simu, HALF, profile, FINE_DT)
    assert got == pytest.approx(FINE_EXACT, abs=PUMP_ATOL)


def test_capped_step_samples_by_time(backend):
    """A step the solver shortens takes the sample in force at its midpoint."""
    simu = pump_solver(backend, omega_cav=CAPPED_W)
    seen = []
    got = run_pump(simu, T, PROFILE, PUMP_DT, [record_step], [(seen,)])
    step = abs(seen[0])
    assert step < PUMP_DT, "the step was not capped"
    # Only the step across the switch at 0.4 T can miss, by half of itself.
    assert got == pytest.approx(PUMP_EXACT, abs=F0 * step / 2 + PUMP_ATOL)


def record_drive_step(simu, A, t, i, seen):
    """Append the step the drive is sampled at."""
    seen.append(simu._drive_step)


def test_a_capped_default_samples_the_drive_at_the_default(backend):
    """A default past the cap runs silently, its drive sampled at the default."""
    simu = pump_solver(backend, omega_cav=CAPPED_W)
    default = T / DEFAULT_MIN_STEPS
    profile = np.ones(DEFAULT_MIN_STEPS)
    steps, drive_steps = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = simu.out_field(
            np.zeros((2, simu.NY, simu.NX), np.complex64),
            T,
            None,
            verbose=False,
            callback=[record_step, record_drive_step],
            callback_args=[*pump_args(simu, profile), (steps,), (drive_steps,)],
        )
    capped = [str(w.message) for w in caught if "exceeds" in str(w.message)]
    assert not capped, f"{backend}: a step nobody passed was reported: {capped}"
    assert steps[0] < default, "the default was not capped"
    assert set(drive_steps) == {default}, (
        f"{backend}: the drive was sampled at {drive_steps[0]:.4g}, not at the "
        f"default {default:.4g} its {DEFAULT_MIN_STEPS} samples are for"
    )
    assert cavity(simu, out) == pytest.approx(-1j * F0 * T, abs=PUMP_ATOL)


@pytest.mark.parametrize("t, integral", CUT_RUNS)
def test_cut_last_step_is_driven_for_its_own_length(backend, t, integral):
    """A last step cut to the end of the run takes its own sample and length."""
    got = run_pump(pump_solver(backend), t, CUT_PROFILE, CUT_DT)
    assert got == pytest.approx(-1j * F0 * integral, abs=PUMP_ATOL)


def test_short_profile_raises(backend):
    """A profile that ends before the run does is an error, not a clamp."""
    simu = pump_solver(backend)
    with pytest.raises(ValueError, match=f"has {SAMPLES - 1} samples"):
        run_pump(simu, T, PROFILE[:-1], PUMP_DT)


def step_up(simu, A, t, i, factor):
    """Ask for a step factor times longer after the first one."""
    return factor * simu._current_delta_z if i == 0 else None


def test_default_step_is_the_drive_step(backend):
    """With no step asked, the profile is sampled by the solver's default."""
    simu = pump_solver(backend)
    default = T / DEFAULT_MIN_STEPS
    profile = np.arange(DEFAULT_MIN_STEPS, dtype=float)
    got = run_pump(simu, T, profile, None, [step_up], [(STEP_FACTOR,)])
    exact = -1j * F0 * STEP_FACTOR * default * (2 + 5 + 8)
    assert got == pytest.approx(exact, abs=PUMP_ATOL)


@pytest.mark.parametrize("delta_z", [None, PUMP_DT], ids=["default", "given"])
def test_a_drive_run_reduces_the_rates_once(backend, delta_z):
    """DDGPE sets its own default step, and takes the call's rates to do it.

    The coupled reduction brings the whole field back to the host, so a run
    that reduced again for its default step would pay that twice.
    """
    simu = pump_solver(backend)
    with mock.patch.object(
        DDGPE, "_real_space_rates", autospec=True, side_effect=DDGPE._real_space_rates
    ) as rates:
        run_pump(simu, T, PROFILE, delta_z)
    assert rates.call_count == 1, (
        f"a DDGPE run on {backend} reduced the rates {rates.call_count} times"
    )


def test_callback_list_survives_two_runs(backend):
    """The caller's lists come back unchanged, and a second run gives the same."""
    simu = pump_solver(backend)
    seen = []
    callbacks = [record_step]
    args = [*pump_args(simu, PROFILE), (seen,)]
    results = []
    for _ in range(2):
        out = simu.out_field(
            np.zeros((2, simu.NY, simu.NX), np.complex64),
            T,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback=callbacks,
            callback_args=args,
        )
        results.append(cavity(simu, out))
    assert len(callbacks) == 1 and len(args) == 2
    assert results[0] == results[1] == pytest.approx(PUMP_EXACT, abs=PUMP_ATOL)
    assert len(seen) == 2 * SAMPLES


def record_nonzero_grid(grids, grid_shape, convert, array):
    """Append ``array`` to ``grids`` if it is a non-zero grid, then convert it."""
    if np.shape(array) == grid_shape and np.any(array != 0):
        grids.append(array)
    return convert(array)


def nonzero_grids(simu, monkeypatch):
    """Return the list every non-zero grid the backend converts is appended to."""
    grids = []
    recorder = functools.partial(
        record_nonzero_grid,
        grids,
        (simu.NY, simu.NX),
        simu._backend.from_numpy,
    )
    # On the class: the backend is cached per name, so an instance patch would outlive the test.
    monkeypatch.setattr(
        type(simu._backend), "from_numpy", lambda self, array: recorder(array)
    )
    return grids


def record_drive_grids(conversions, shapes, direction, convert, array):
    """Append ``(direction, shape)`` if ``array`` has one of shapes, then convert it."""
    if tuple(np.shape(array)) in shapes:
        conversions.append((direction, tuple(np.shape(array))))
    return convert(array)


def drive_conversions(simu, monkeypatch, batch):
    """Return the list every conversion of a drive's grids, either way, is appended to.

    A drive's grids are one grid, or one per member of any trailing part of
    batch: whatever a product of a profile and a rate per member can be, not
    the field, which has its component axis.
    """
    grid = (simu.NY, simu.NX)
    shapes = {(*batch[axis:], *grid) for axis in range(len(batch) + 1)}
    conversions = []
    upload = functools.partial(
        record_drive_grids, conversions, shapes, "from", simu._backend.from_numpy
    )
    download = functools.partial(
        record_drive_grids, conversions, shapes, "to", simu._backend.to_numpy
    )
    # On the class: the backend is cached per name, so an instance patch would outlive the test.
    monkeypatch.setattr(
        type(simu._backend), "from_numpy", lambda self, array: upload(array)
    )
    monkeypatch.setattr(
        type(simu._backend), "to_numpy", lambda self, array: download(array)
    )
    return conversions


def test_a_drive_profile_reaches_the_device_once_a_run(backend, monkeypatch):
    """With DDGPE's own callbacks alone, the pump is converted once, not every step."""
    simu = pump_solver(backend)
    grids = nonzero_grids(simu, monkeypatch)
    # add_noise at no noise: still only DDGPE's callbacks, on the callback path
    got = run_pump(simu, T, np.ones(SAMPLES), PUMP_DT, [DDGPE.add_noise], [(0.0,)])
    assert len(grids) == 1, f"the pump was converted {len(grids)} times"
    assert got == pytest.approx(-1j * F0 * T, abs=PUMP_ATOL)


def test_a_drive_profile_reaches_the_device_once_a_run_beside_a_callback(
    backend, monkeypatch
):
    """A callback of the user's sends no profile to the device: one conversion."""
    simu = pump_solver(backend)
    grids = nonzero_grids(simu, monkeypatch)
    got = run_pump(simu, T, np.ones(SAMPLES), PUMP_DT, [record_step], [([],)])
    assert len(grids) == 1, f"the pump was converted {len(grids)} times"
    assert got == pytest.approx(-1j * F0 * T, abs=PUMP_ATOL)


def growing_pump(simu, A, t, i, pump_r, pump_t, probe_r, probe_t):
    """Excite with a pump PUMP_GROWTH times larger at each step."""
    grown = pump_r * PUMP_GROWTH**i
    DDGPE.laser_excitation(simu, A, t, i, grown, pump_t, probe_r, probe_t)


def test_an_excitation_of_the_users_changes_the_profile_at_every_step(backend):
    """Step k adds PUMP_GROWTH**k on both of its halves, the cut last step too."""
    simu = pump_solver(backend)
    out = simu.out_field(
        np.zeros((2, simu.NY, simu.NX), np.complex64),
        CUT_STEPS * PUMP_DT,
        growing_pump,
        delta_z=PUMP_DT,
        verbose=False,
        callback_args=pump_args(simu, np.ones(len(CUT_SAMPLES))),
    )
    whole = int(CUT_STEPS)
    driven = sum(PUMP_GROWTH**k for k in range(whole))
    driven += (CUT_STEPS - whole) * PUMP_GROWTH**whole
    assert cavity(simu, out) == pytest.approx(-1j * F0 * PUMP_DT * driven, rel=CUT_RTOL)


def zero_the_pump(simu, A, t, i, pump):
    """Zero the pump's spatial profile in place."""
    pump[...] = 0


def test_a_callback_cannot_write_a_profile_during_a_run(backend):
    """The profile is on the device for the run: a write raises, then it is freed."""
    simu = pump_solver(backend)
    args = pump_args(simu, np.ones(SAMPLES))
    with warnings.catch_warnings(), pytest.raises(ValueError, match="read-only"):
        warnings.simplefilter("ignore")
        simu.out_field(
            np.zeros((2, simu.NY, simu.NX), np.complex64),
            T,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback=zero_the_pump,
            callback_args=[*args, (args[0][0],)],
        )
    assert args[0][0].flags.writeable
    assert simu._drive_profiles is None


def test_a_read_only_profile_that_is_pump_and_probe_stays_read_only(backend):
    """One array as both terms is kept once, and leaves the run as it came."""
    simu = pump_solver(backend)
    profile = np.full((simu.NY, simu.NX), F0, np.complex64)
    profile.flags.writeable = False
    ones = np.ones(SAMPLES)
    out = simu.out_field(
        np.zeros((2, simu.NY, simu.NX), np.complex64),
        T,
        None,
        delta_z=PUMP_DT,
        verbose=False,
        callback=record_step,
        callback_args=[(profile, ones, profile, ones), ([],)],
    )
    assert not profile.flags.writeable
    each = cavity(simu, out) / ddgpe.DRIVE_TERMS
    assert each == pytest.approx(-1j * F0 * T, abs=PUMP_ATOL)


def laser_on_a_fresh_pump(simu, A, t, i, pump_t):
    """Call the excitation, as a callback, with a pump array of its own."""
    fresh = np.full((simu.NY, simu.NX), F0, np.complex64)
    zero = np.zeros_like(fresh)
    DDGPE.laser_excitation(simu, A, t, i, fresh, pump_t, zero, 0 * pump_t)


def test_a_callbacks_own_profiles_do_not_pile_up_on_the_device(backend):
    """A run keeps its pump and probe: a callback's fresh arrays are not kept."""
    simu = pump_solver(backend)
    kept = []
    args = pump_args(simu, np.ones(SAMPLES))
    simu.out_field(
        np.zeros((2, simu.NY, simu.NX), np.complex64),
        T,
        None,
        delta_z=PUMP_DT,
        verbose=False,
        callback=[laser_on_a_fresh_pump, count_kept_profiles],
        callback_args=[*args, (np.ones(SAMPLES),), (kept,)],
    )
    assert max(kept) <= ddgpe.DRIVE_TERMS, f"{max(kept)} device copies kept"


def count_kept_profiles(simu, A, t, i, kept):
    """Append the number of device copies the run holds."""
    kept.append(len(simu._drive_profiles))


def test_the_noise_has_its_stated_statistics(backend):
    """Unseeded, each quadrature is white, zero-mean, of variance noise**2 gamma dt / 4 dX dY.

    On MLX the draw is the device's own; the quadratures, the components and
    neighbouring pixels are uncorrelated.
    """
    simu = unseeded_noise_solver(backend)
    dt = STEPS[0]
    simu._current_delta_z = dt
    A = simu._backend.from_numpy(np.zeros((2, N, N), np.complex64))
    DDGPE.add_noise(simu, A, dt, 0, NOISE)
    out = np.asarray(simu._backend.to_numpy(A)).astype(np.complex128)
    area = simu.delta_X * simu.delta_Y
    variances = [NOISE**2 * gamma * dt / (4 * area) for gamma in (GAMMA, GAMMA2)]
    for component, variance in enumerate(variances):
        for quadrature in (out[component].real, out[component].imag):
            # 5 sigma: the mean's deviation is sqrt(variance) / N, the variance's
            # relative one sqrt(2) / N.
            assert abs(np.mean(quadrature)) <= 5 * np.sqrt(variance) / N
            assert np.var(quadrature) == pytest.approx(variance, rel=5 * np.sqrt(2) / N)
        field = out[component]
        pairs = (
            (field.real, field.imag),
            (field, np.roll(field, 1, axis=-1)),
            (field, np.roll(field, 1, axis=-2)),
        )
        for a, b in pairs:
            # Uncorrelated: a product's mean is 0 within 5 sigma, sigma = 2 variance / N.
            assert abs(np.mean(a * np.conj(b))) <= 5 * 2 * variance / N
    cross = np.mean(out[0] * np.conj(out[1]))
    assert abs(cross) <= 5 * 2 * np.sqrt(variances[0] * variances[1]) / N


@pytest.mark.parametrize(
    "shape", [(3, 1, 1), (3, 1, 1, 1)], ids=["per_grid", "per_field"]
)
def test_per_member_losses_draw_each_members_noise(backend, shape):
    """Each member's noise has the variance of its own exciton loss rate."""
    simu = DDGPE(
        gamma=MEMBER_GAMMA.reshape(shape),
        power=1,
        window=WINDOW,
        g=0,
        omega=0,
        T=T,
        omega_exc=0,
        omega_cav=0,
        detuning=0,
        k_z=1.0,
        NX=N,
        NY=N,
        backend=backend,
    )
    simu.gamma2 = GAMMA2
    dt = STEPS[0]
    simu._current_delta_z = dt
    A = simu._backend.from_numpy(np.zeros((3, 2, N, N), np.complex64))
    DDGPE.add_noise(simu, A, dt, 0, NOISE)
    out = np.asarray(simu._backend.to_numpy(A)).astype(np.complex128)
    area = simu.delta_X * simu.delta_Y
    for member, gamma in enumerate(MEMBER_GAMMA.ravel()):
        variance = NOISE**2 * gamma * dt / (4 * area)
        for quadrature in (out[member, 0].real, out[member, 0].imag):
            assert abs(np.mean(quadrature)) <= 5 * np.sqrt(variance) / N
            assert np.var(quadrature) == pytest.approx(variance, rel=5 * np.sqrt(2) / N)


def run_member_rates(simu, pump, batch):
    """Run a batch from empty fields, the pump at MEMBER_DRIVES' rates, no probe.

    Returns:
        np.ndarray: The mean cavity of each member, of shape batch.
    """
    shape = (simu.NY, simu.NX)
    rates = np.ones((SAMPLES, MEMBER_DRIVES.size, 1, 1), np.complex64)
    rates *= MEMBER_DRIVES.reshape(1, -1, 1, 1)
    zero = np.zeros(shape, np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            np.zeros((*batch, 2, *shape), np.complex64),
            T,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback_args=[(pump, rates, zero, 0 * rates)],
        )
    return np.asarray(simu._backend.to_numpy(out))[..., 1, :, :].mean(axis=(-2, -1))


@pytest.mark.parametrize("batch", RATE_BATCHES, ids=["members", "outer_members"])
@pytest.mark.parametrize("on_device", [False, True], ids=["host_pump", "device_pump"])
def test_a_pump_at_a_rate_per_member_drives_each_member(
    backend, monkeypatch, batch, on_device
):
    """A pump at one rate per member drives each its own, the product on the device.

    The run converts a pump on the host once (the CPU's "device" array is one),
    and no grid goes either way at a step: the rates reach the device as numbers.
    """
    simu = pump_solver(backend)
    shape = (simu.NY, simu.NX)
    pump = np.full(shape, F0, np.complex64)
    if on_device:
        pump = simu._backend.from_numpy(pump)
    conversions = drive_conversions(simu, monkeypatch, batch)
    got = run_member_rates(simu, pump, batch)
    once = [("from", shape)] if isinstance(pump, np.ndarray) else []
    assert conversions == once, f"{backend} converted {conversions}"
    expected = np.broadcast_to(-1j * F0 * T * MEMBER_DRIVES, batch)
    np.testing.assert_allclose(got, expected, rtol=0, atol=PUMP_ATOL)


def test_a_pump_per_member_at_a_rate_per_member_drives_each_member(
    backend, monkeypatch
):
    """A host pump of one grid per member is converted once, each at its rate.

    The members' pumps run opposite to their rates, so each member drives its
    own product of the two and a swapped pairing shows.
    """
    simu = pump_solver(backend)
    batch = (MEMBER_DRIVES.size,)
    strengths = MEMBER_DRIVES[::-1].reshape(-1, 1, 1)
    pump = (F0 * strengths * np.ones((simu.NY, simu.NX))).astype(np.complex64)
    conversions = drive_conversions(simu, monkeypatch, batch)
    got = run_member_rates(simu, pump, batch)
    assert conversions == [("from", pump.shape)], f"{backend} converted {conversions}"
    expected = -1j * F0 * T * MEMBER_DRIVES * MEMBER_DRIVES[::-1]
    np.testing.assert_allclose(got, expected, rtol=0, atol=PUMP_ATOL)


def uneven_profile(shape, seed):
    """Return a complex64 profile of shape, its every value its own."""
    values = np.random.default_rng(seed).uniform(UNEVEN_LOW, UNEVEN_HIGH, (2, *shape))
    return np.asarray(F0 * (values[0] + 1j * values[1]), np.complex64)


def keep_step(simu, A, t, i):
    """Do nothing: a user callback, which the solver calls at every step."""


def run_profiles(simu, batch, pump, probe, callback):
    """Run from empty fields, the pump and probe on throughout, and return the field."""
    on = np.ones(SAMPLES, np.complex64)
    args = [(pump, on, probe, on)] + ([] if callback is None else [()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            np.zeros((*batch, 2, simu.NY, simu.NX), np.complex64),
            T,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback=callback,
            callback_args=args,
        )
    return np.asarray(simu._backend.to_numpy(out))


@pytest.mark.parametrize("callback", [None, keep_step], ids=["native", "callback"])
@pytest.mark.parametrize(("batch", "shape"), PROFILE_SHAPES)
def test_a_profile_of_any_broadcastable_shape_drives_as_its_spread(
    backend, batch, shape, callback
):
    """A pump and probe drive as numpy's broadcast of them to every member's grid."""
    simu = pump_solver(backend)
    profiles = [uneven_profile(shape, seed) for seed in (SEED, SEED + 1)]
    extent = (*batch, simu.NY, simu.NX)
    # Leading 1s beyond the extent go first: numpy does not drop them itself.
    own = [p.reshape(p.shape[-len(extent) :]) for p in profiles]
    spread = [np.broadcast_to(p, extent).copy() for p in own]
    got = run_profiles(simu, batch, *profiles, callback)
    expected = run_profiles(simu, batch, *spread, callback)
    np.testing.assert_allclose(got, expected, rtol=0, atol=PUMP_ATOL)


@pytest.mark.parametrize("callback", [None, keep_step], ids=["native", "callback"])
def test_a_profile_that_does_not_broadcast_is_refused(backend, callback):
    """Two grids of pump for one field raise, naming both shapes."""
    simu = pump_solver(backend)
    pump = uneven_profile((2, simu.NY, simu.NX), SEED)
    with pytest.raises(ValueError, match=r"\(2, 32, 32\).*\(32, 32\)"):
        run_profiles(simu, (), pump, pump, callback)


@pytest.mark.parametrize("callback", [None, keep_step], ids=["native", "callback"])
@pytest.mark.parametrize("number", [F0, complex(F0, F0), np.float32(F0)])
def test_a_number_as_a_profile_drives_as_its_grid(backend, number, callback):
    """A number as pump and 0 as probe drive as the full grids of those values."""
    simu = pump_solver(backend)
    grid = (simu.NY, simu.NX)
    got = run_profiles(simu, (), number, 0, callback)
    full = [np.full(grid, v, np.complex64) for v in (number, 0)]
    expected = run_profiles(simu, (), *full, callback)
    np.testing.assert_allclose(got, expected, rtol=0, atol=PUMP_ATOL)


def record_size(sizes, convert, array):
    """Append the array's size, then convert it."""
    sizes.append(array.size)
    return convert(array)


def test_a_custom_excitation_converts_a_row_as_a_row(backend, monkeypatch):
    """A profile no run keeps is converted at its own size, never as a grid."""
    simu = pump_solver(backend)
    row = uneven_profile((simu.NX,), SEED)
    A = simu._backend.from_numpy(np.zeros((2, simu.NY, simu.NX), np.complex64))
    simu._current_delta_z = simu._drive_step = PUMP_DT
    sizes = []
    upload = functools.partial(record_size, sizes, simu._backend.from_numpy)
    monkeypatch.setattr(
        type(simu._backend), "from_numpy", lambda self, array: upload(array)
    )
    on = np.ones(SAMPLES, np.complex64)
    DDGPE.laser_excitation(simu, A, PUMP_DT, 0, row, on, row, 0 * on)
    assert row.size in sizes and simu.NY * simu.NX not in sizes, sizes


def test_pump_and_probe_each_keep_their_members_rates_as_they_change(backend):
    """Two terms at rates per member, changing at every step, do not mix.

    The probe's rates run opposite to the pump's, in time and in members, and
    in quadrature, so a term adding the other's scales shows.
    """
    simu = pump_solver(backend)
    shape = (simu.NY, simu.NX)
    grid = np.full(shape, F0, np.complex64)
    ramp = RAMP.reshape(-1, 1, 1, 1)
    pump_t = (ramp * MEMBER_DRIVES.reshape(1, -1, 1, 1)).astype(np.complex64)
    probe_t = 1j * ramp[::-1] * MEMBER_DRIVES[::-1].reshape(1, -1, 1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            np.zeros((MEMBER_DRIVES.size, 2, *shape), np.complex64),
            T,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback_args=[(grid, pump_t, grid.copy(), probe_t.astype(np.complex64))],
        )
    got = np.asarray(simu._backend.to_numpy(out))[:, 1].mean(axis=(-2, -1))
    rates = MEMBER_DRIVES + 1j * MEMBER_DRIVES[::-1]
    expected = -1j * F0 * PUMP_DT * RAMP.sum() * rates
    np.testing.assert_allclose(got, expected, rtol=CUT_RTOL)


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_a_midpoint_on_a_sample_edge_takes_the_later_sample(side):
    """A step of two asked steps ends with its midpoint on an edge: sample 1.

    The callback path's compensated time and the native path's plain one differ
    by an ulp, so the edge is hit a little either side: both must take sample 1.
    """
    end = 2 * EDGE_STEP
    if side:
        end = np.nextafter(end, np.inf if side > 0 else -np.inf)
    profile = np.array([10.0, 20.0, 30.0])
    got = ddgpe._drive_sample(profile, EDGE_STEP, end, 2 * EDGE_STEP, 0)
    assert got == 20.0


def closed_form_error(backend, delta_z, splitting, callback):
    """Return the relative error of the cavity at T against its closed form."""
    simu = DDGPE(
        gamma=CLOSED_GAMMA,
        power=1,
        window=8.0 * SMALL_N,
        g=0,
        omega=0,
        T=T,
        omega_exc=0,
        omega_cav=0,
        detuning=CLOSED_DETUNING,
        k_z=1.0,
        NX=SMALL_N,
        NY=SMALL_N,
        backend=backend,
    )
    middles = (np.arange(round(T / delta_z)) + 0.5) * delta_z
    profile = (F0 * np.exp(-1j * CLOSED_NU * middles)).astype(np.complex64)
    extra = [([],)] if callback is not None else []
    out = simu.out_field(
        np.zeros((2, SMALL_N, SMALL_N), np.complex64),
        T,
        None,
        delta_z=delta_z,
        splitting=splitting,
        verbose=False,
        callback=callback,
        callback_args=[*pump_args(simu, profile), *extra],
    )
    assert simu._step_in_force == delta_z, "the solver capped the step"
    a = -simu.omega_pump - 0.5j * CLOSED_GAMMA
    exact = -F0 * (np.exp(-1j * CLOSED_NU * T) - np.exp(-1j * a * T)) / (a - CLOSED_NU)
    return abs(cavity(simu, out) - exact) / abs(exact)


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("callback", [None, record_step], ids=["drive-only", "called"])
def test_a_driven_mode_converges_at_second_order(backend, splitting, callback):
    """Half kicks around each step: the error falls by about 4 a halving of the step."""
    errors = [
        closed_form_error(backend, CLOSED_DT / 2**h, splitting, callback)
        for h in range(CLOSED_HALVINGS + 1)
    ]
    assert errors[0] <= CLOSED_RTOL, f"{errors[0]:.3e} off the closed form"
    for coarse, fine in itertools.pairwise(errors):
        assert coarse / fine >= CLOSED_RATIO, f"errors {errors} fall at first order"


def record_half(simu, A, t, i, *args):
    """Append the half step's end and length to the list after the drive's args."""
    args[-1].append((t, simu._current_delta_z))


@pytest.mark.parametrize("callback", [None, record_step], ids=["alone", "called"])
def test_the_excitation_takes_each_half_of_a_step(callback):
    """A custom excitation is called before and after each step, over half of it."""
    simu = pump_solver("CPU")
    halves, seen = [], []
    extra = [(seen,)] if callback is not None else []
    simu.out_field(
        np.zeros((2, simu.NY, simu.NX), np.complex64),
        3 * PUMP_DT,
        record_half,
        delta_z=PUMP_DT,
        verbose=False,
        callback=callback,
        callback_args=[(halves,), *extra],
    )
    ends = [PUMP_DT * (k + h) for k in range(3) for h in (0.5, 1.0)]
    np.testing.assert_allclose(halves, [(end, PUMP_DT / 2) for end in ends])
    assert seen == ([PUMP_DT] * 3 if callback is not None else [])


def test_a_segment_drive_kicks_in_halves():
    """A kick between steps is one's closing half and the next's opening one."""
    simu = pump_solver("CPU")
    samples = np.arange(1.0, 4.0)
    pump, profile, probe, _ = pump_args(simu, samples)[0]
    simu._drive_step, simu._drive = PUMP_DT, (pump, profile, probe, 0 * profile)
    drive = simu._segment_drive(0.0, samples.size, PUMP_DT)
    half = -0.5j * PUMP_DT * samples
    np.testing.assert_allclose(drive.opening[:, 0], half)
    np.testing.assert_allclose(drive.kicks[:, 0], [*(half[:-1] + half[1:]), half[-1]])
    A = np.zeros((2, simu.NY, simu.NX), np.complex64)
    assert drive.close(A, samples.size) is A, (
        "a run closing at the end takes nothing back"
    )
    np.testing.assert_allclose(drive.close(A, 1)[1], -half[1] * F0, rtol=1e-6)


def test_a_refused_run_leaves_no_drive_state():
    """callback_args short of the callbacks raise, and the run's state is reset."""
    simu = pump_solver("CPU")
    with pytest.raises(ValueError, match="1 callback_args for 2 callbacks"):
        simu.out_field(
            np.zeros((2, simu.NY, simu.NX), np.complex64),
            PUMP_DT,
            None,
            delta_z=PUMP_DT,
            verbose=False,
            callback=record_step,
            callback_args=pump_args(simu, np.ones(1, np.complex64)),
        )
    assert simu._drive_step is None
    assert simu._drive_profiles is None


@pytest.mark.parametrize("callback", [None, record_step], ids=["drive-only", "called"])
def test_a_cut_last_step_takes_its_share_of_the_drive(backend, callback):
    """Nothing but the pump: the cavity is its integral, the cut step's share included."""
    simu = pump_solver(backend)
    profile = np.array(CUT_SAMPLES, np.complex64)
    extra = [([],)] if callback is not None else []
    out = simu.out_field(
        np.zeros((2, simu.NY, simu.NX), np.complex64),
        CUT_STEPS * PUMP_DT,
        None,
        delta_z=PUMP_DT,
        verbose=False,
        callback=callback,
        callback_args=[*pump_args(simu, profile), *extra],
    )
    whole = int(CUT_STEPS)
    driven = sum(CUT_SAMPLES[:whole]) + (CUT_STEPS - whole) * CUT_SAMPLES[whole]
    assert cavity(simu, out) == pytest.approx(-1j * F0 * PUMP_DT * driven, rel=CUT_RTOL)


def coupled_fields(backend, delta_z, splitting):
    """Return the exciton and cavity at T of a driven pair coupled by COUPLED_OMEGA."""
    simu = DDGPE(
        gamma=COUPLED_GAMMA,
        power=1,
        window=8.0 * SMALL_N,
        g=0,
        omega=COUPLED_OMEGA,
        T=T,
        omega_exc=COUPLED_OMEGA_EXC,
        omega_cav=COUPLED_OMEGA_CAV,
        detuning=COUPLED_DETUNING,
        k_z=1.0,
        NX=SMALL_N,
        NY=SMALL_N,
        backend=backend,
    )
    middles = (np.arange(round(T / delta_z)) + 0.5) * delta_z
    profile = (F0 * np.exp(-1j * COUPLED_NU * middles)).astype(np.complex64)
    out = simu.out_field(
        np.zeros((2, SMALL_N, SMALL_N), np.complex64),
        T,
        None,
        delta_z=delta_z,
        splitting=splitting,
        verbose=False,
        callback_args=pump_args(simu, profile),
    )
    assert simu._step_in_force == delta_z, "the solver capped the step"
    return np.asarray(simu._backend.to_numpy(out))[:, 0, 0]


def test_a_driven_coupled_pair_is_second_order_under_strang_alone(backend):
    """Successive halvings differ 4 times less under Strang, 2 times under Lie."""
    ratios = {}
    for splitting in (Splitting.LIE, Splitting.STRANG):
        fields = [coupled_fields(backend, dt, splitting) for dt in COUPLED_STEPS]
        coarse, fine = (np.linalg.norm(b - a) for a, b in itertools.pairwise(fields))
        ratios[splitting] = coarse / fine
    assert ratios[Splitting.STRANG] >= CLOSED_RATIO, f"Strang falls by {ratios}"
    assert ratios[Splitting.LIE] <= COUPLED_LIE_RATIO, f"Lie falls by {ratios}"
