"""LossNoise: a chi table's loss and emission noise, against the Wigner closed forms.

A step of transmission T = exp(-a dz) onto a bath of n = a_em / a photons a
mode adds (n + 1/2)(1 - T) photons of complex Gaussian noise to the Wigner
field beta (|beta|^2 in photons; sigma^2 is half a photon, so beta = A /
(sqrt(2) sigma)). Over a length L: <|beta|^2>_W = (N0 + 1/2) T + (n + 1/2)(1 - T),
T = exp(-a L). Every pixel of a uniform plane is one mode: the linear step is
unitary and mixes white noise into white noise.
"""

import dataclasses
import math

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import NLSE, ChiTable, LossNoise, NLSE_radial
from NLSE.backends import get_backend
from NLSE.solvers.chi_medium import loss_noise_variance
from scipy.constants import c, epsilon_0

WAVELENGTH = 780e-9  # m
K = 2 * np.pi / WAVELENGTH  # 1/m
DISTANCE = 5e-3  # m
# 50 steps: a dz <= 0.06 here, under the chi step's accuracy cap (step_size.py).
STEPS = 50
STEP = DISTANCE / STEPS  # m
WINDOW = 4e-3  # m
# A plane of 256^2 pixels: 65536 modes a run, its sample.
PLANE_N = 256
# sigma in field units (V/m): half a photon a mode. A photon is then 2 sigma^2
# of |A|^2, c epsilon_0 sigma^2 = 2.7e-3 W/m^2 of intensity.
SIGMA = 1.0
# A constant table from 1e-12 to 1e8 W/m^2: a vacuum pixel falls under its first
# node with probability 1e-12 / 2.7e-3 per draw, 4e-10.
TABLE_DECADES = (-12, 8)
TABLE_POINTS_PER_DECADE = 4
SEED = 20261213
FIELD_SEED = 7
# A0: aL = 1.6 onto n = 0.3 from N0 = 100 photons: Var N = N0 T (2 n_b + 1) +
# n_b (n_b + 1) = 30.15, n_b = n (1 - T).
ABSORPTION_LENGTH = 1.6
BATH = 0.3
N0 = 100.0
# Tolerances in shot errors of the 65536-mode sample. A fixed seed draws the
# same sample every run: these bound its distance from the closed form.
SHOT_ERRORS = 5
# A1: emission a_em L = 0.5 beside an absorption a L = 1e-6.
EMISSION_LENGTH = 0.5
TINY_ABSORPTION_LENGTH = 1e-6
# A2: gain g L = 1 at full inversion, a_em = g: N(L) = e^{gL} - 1.
GAIN_LENGTH = 1.0
# A3: per-member sigma of a batch of three tables of aL in ABSORPTIONS.
BATCH_SIGMAS = np.array([0.5, 1.0, 2.0])
BATCH_ABSORPTIONS = np.array([0.2, 1.6, 3.0])
# A3's bound, in float32 eps times |A| + |noise|: the device reads sqrt(float(
# sigma^2 v)), the oracle float(sigma sqrt(v)). Measured (M3 Max): CPU and
# OpenCL equal bit for bit, MLX up to 0.89 eps (91% of elements equal).
SCALE_ULPS = 2
# The scales kernel's table: saturable Im chi and chi_em at saturations in
# W/m^2, 16 nodes a decade, read against ChiTable.susceptibility's rules. The
# tolerance over the worst measured (M3 Max; CPU, OpenCL, MLX): 1.7e-6 in
# complex64 (float32 log at the node coordinate), 3.3e-15 in complex128.
SATURATIONS = np.array([1e3, 1e1, 1e5])
SCALES_POINTS_PER_DECADE = 16
SCALES_RTOL = {np.complex64: 1e-5, np.complex128: 1e-13}

pytestmark = pytest.mark.filterwarnings("ignore:splitting=Splitting.STRANG")


def constant_table(absorption_length, emission_length=0.0, wavelength=WAVELENGTH):
    """Return a ChiTable of constant Im chi = a / k, Im chi_em = a_em / k, Re chi 0."""
    low, high = TABLE_DECADES
    grid = np.logspace(low, high, (high - low) * TABLE_POINTS_PER_DECADE + 1)
    shape = (*np.shape(absorption_length), grid.size)
    column = (*np.shape(absorption_length), 1)
    im = np.reshape(absorption_length, column) / (K * DISTANCE)
    chi = 1j * np.broadcast_to(im, shape)
    emission = np.broadcast_to(
        np.reshape(emission_length, column if np.ndim(emission_length) else ())
        / (K * DISTANCE),
        shape,
    )
    return ChiTable.from_arrays(
        grid,
        chi,
        chi[..., 0],
        wavelength=wavelength,
        points_per_decade=TABLE_POINTS_PER_DECADE,
        chi_em=emission if np.any(emission_length) else None,
    )


def solver(backend, table, wavelength=WAVELENGTH):
    """Return a linear plane solver of the table, lossless otherwise."""
    simu = NLSE(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=0,
        V=None,
        L=DISTANCE,
        NX=PLANE_N,
        NY=PLANE_N,
        wvl=wavelength,
        backend=backend,
    )
    simu.chi = table
    return simu


def coherent_plane(photons, shape=(PLANE_N, PLANE_N)):
    """Return a Wigner sample of a coherent state of ``photons`` a mode, complex64."""
    rng = np.random.default_rng(FIELD_SEED)
    # The vacuum's Wigner noise: <|delta beta|^2> = 1/2, so sigma^2 in |A|^2.
    noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / 2
    beta = math.sqrt(photons) + noise
    return (math.sqrt(2) * SIGMA * beta).astype(np.complex64)


def photon_moments(simu, A):
    """Return the sample's <|beta|^2>_W and <|beta|^4>_W."""
    beta_sq = np.abs(as_numpy(simu, A).astype(np.complex128)) ** 2 / (2 * SIGMA**2)
    return beta_sq.mean(), (beta_sq**2).mean()


def lossy_run(backend, table, photons):
    """Propagate a coherent plane over DISTANCE with LossNoise; return its moments."""
    simu = solver(backend, table)
    out = simu.out_field(
        coherent_plane(photons),
        DISTANCE,
        delta_z=STEP,
        verbose=False,
        normalize=False,
        callback=LossNoise(SIGMA, SEED),
    )
    return photon_moments(simu, out)


@pytest.mark.parametrize("photons, bath", [(N0, BATH), (0.0, 0.0)])
def test_a0_loss_onto_a_bath_reaches_its_mean_and_variance(backend, photons, bath):
    """<|beta|^2>_W = (N0 + 1/2) T + (n + 1/2)(1 - T); the vacuum stays at 1/2.

    And Var N = N0 T (2 n_b + 1) + n_b (n_b + 1), N = |beta|^2 - 1/2,
    <N^2> = <|beta|^4>_W - <|beta|^2>_W: 30.15 at N0 = 100, n = 0.3.
    """
    table = constant_table(ABSORPTION_LENGTH, bath * ABSORPTION_LENGTH)
    second, fourth = lossy_run(backend, table, photons)
    T = math.exp(-ABSORPTION_LENGTH)
    n_b = bath * (1 - T)
    mean = photons * T + n_b
    variance = photons * T * (2 * n_b + 1) + n_b * (n_b + 1)
    got_mean = second - 0.5
    got_variance = fourth - second - got_mean**2
    # Shot errors of the sample: N's deviation over sqrt(modes), and Var N's,
    # sqrt(2) Var N / sqrt(modes) for a near-Gaussian N (Poissonian vacuum: 1).
    modes = PLANE_N**2
    mean_error = math.sqrt(variance + 0.25) / math.sqrt(modes)
    variance_error = math.sqrt(2) * (variance + 0.25) / math.sqrt(modes)
    assert got_mean == pytest.approx(mean, abs=SHOT_ERRORS * mean_error)
    assert got_variance == pytest.approx(variance, abs=SHOT_ERRORS * variance_error)


def test_a1_emission_without_absorption_adds_a_em_dz_photons_a_step():
    """At a = 0 the variance is a_em dz exactly: STEPS of it add a_em L."""
    a_em = EMISSION_LENGTH / DISTANCE
    steps = [loss_noise_variance(0.0, a_em, STEP) for _ in range(STEPS)]
    assert math.fsum(steps) == pytest.approx(EMISSION_LENGTH, rel=1e-15)


def test_a1_emission_beside_a_tiny_absorption_adds_a_em_l_photons(backend):
    """From the vacuum, a table of a L = 1e-6, a_em L = 0.5 adds 0.5 photons."""
    table = constant_table(TINY_ABSORPTION_LENGTH, EMISSION_LENGTH)
    second, _ = lossy_run(backend, table, 0.0)
    T = math.exp(-TINY_ABSORPTION_LENGTH)
    expected = EMISSION_LENGTH / TINY_ABSORPTION_LENGTH * (1 - T)
    # N from the vacuum is exponential: its deviation is its mean, plus 1/2.
    error = (expected + 0.5) / PLANE_N
    assert second - 0.5 == pytest.approx(expected, abs=SHOT_ERRORS * error)


def test_a2_gain_amplifies_the_vacuum_as_spontaneous_emission(backend):
    """At a = -g, a_em = g, beta <- e^{g dz/2} beta + noise: N = e^{gL} - 1."""
    device = get_backend(backend)
    g = GAIN_LENGTH / DISTANCE
    variance = float(loss_noise_variance(-g, g, STEP))
    scale = np.float64(SIGMA * math.sqrt(variance))
    A = device.from_numpy(coherent_plane(0.0))
    for step in range(STEPS):
        A = A * np.complex64(math.exp(g * STEP / 2))
        device.kernels.add_noise(A, 2, scale, SEED, step)
    field = np.asarray(device.to_numpy(A)).astype(np.complex128)
    beta_sq = np.abs(field) ** 2 / (2 * SIGMA**2)
    expected = math.exp(GAIN_LENGTH) - 1
    assert np.all(np.isfinite(field))
    error = (expected + 0.5) / PLANE_N
    assert beta_sq.mean() - 0.5 == pytest.approx(expected, abs=SHOT_ERRORS * error)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("batched", [False, True])
def test_a3_a_constant_table_adds_the_per_grid_noise_of_its_variance(
    backend, batched, dtype
):
    """Without emission, a uniform field gains add_noise's noise of sigma sqrt(v).

    One table and sigma, or three tables and three sigma: one scale per grid,
    sigma sqrt(loss_noise_variance(a, 0, dz)), the same seed and draw.
    """
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    absorption = BATCH_ABSORPTIONS if batched else BATCH_ABSORPTIONS[1]
    sigma = BATCH_SIGMAS if batched else SIGMA
    table = constant_table(absorption)
    batch = np.shape(absorption)
    start = np.full((*batch, PLANE_N, PLANE_N), 3.0 + 4.0j, dtype)
    noisy = solver(backend, table)
    out = noisy.out_field(
        start,
        STEP,
        delta_z=STEP,
        verbose=False,
        normalize=False,
        callback=LossNoise(sigma, SEED),
    )
    plain = solver(backend, table)
    stepped = plain.out_field(start, STEP, delta_z=STEP, verbose=False, normalize=False)
    clean = as_numpy(plain, stepped)
    variance = loss_noise_variance(np.asarray(absorption) / DISTANCE, 0.0, STEP)
    device = plain._backend
    A = device.from_numpy(clean.copy())
    device.kernels.add_noise(A, 2, sigma * np.sqrt(variance), SEED, 0)
    got, want = as_numpy(noisy, out), np.asarray(device.to_numpy(A))
    bound = SCALE_ULPS * np.finfo(np.finfo(dtype).dtype).eps
    assert np.all(np.abs(got - want) <= bound * (np.abs(clean) + np.abs(want - clean)))


def test_a0_a_batch_of_tables_and_sigmas_reaches_each_bath(backend):
    """Three tables and sigmas: each member's <|beta|^2> - 1/2 is its own n_b."""
    table = constant_table(BATCH_ABSORPTIONS, BATH * BATCH_ABSORPTIONS)
    sigma = BATCH_SIGMAS[:, None, None]
    start = (coherent_plane(0.0) * sigma / SIGMA * np.ones((3, 1, 1))).astype(
        np.complex64
    )
    simu = solver(backend, table)
    out = simu.out_field(
        start,
        DISTANCE,
        delta_z=STEP,
        verbose=False,
        normalize=False,
        callback=LossNoise(BATCH_SIGMAS, SEED),
    )
    beta_sq = np.abs(as_numpy(simu, out).astype(np.complex128)) ** 2 / (2 * sigma**2)
    for member, absorption in enumerate(BATCH_ABSORPTIONS):
        n_b = BATH * (1 - math.exp(-absorption))
        error = math.sqrt(n_b * (n_b + 1) + 0.25) / PLANE_N
        got = beta_sq[member].mean() - 0.5
        assert got == pytest.approx(n_b, abs=SHOT_ERRORS * error)


def test_loss_noise_refuses_a_radial_solver():
    """NLSE_radial's cells are rings of unequal area: TypeError, nothing added."""
    simu = NLSE_radial(
        alpha=0.0,
        power=1,
        window=WINDOW,
        n2=0.0,
        V=None,
        L=DISTANCE,
        NX=PLANE_N,
        backend="CPU",
    )
    simu.chi = constant_table(ABSORPTION_LENGTH)
    simu._current_delta_z = STEP
    A = np.ones(PLANE_N, np.complex64)
    with pytest.raises(TypeError, match="one area"):
        LossNoise(SIGMA, SEED)(simu, A, STEP, 0)


def test_one_instance_follows_the_next_runs_solver(backend):
    """A LossNoise used on one solver draws on the next as a fresh one does."""
    table = constant_table(ABSORPTION_LENGTH, wavelength=None)
    run = {"verbose": False, "normalize": False, "delta_z": STEP}
    held = LossNoise(SIGMA, SEED)
    solver("CPU", table).out_field(coherent_plane(N0), STEP, callback=held, **run)
    half = WAVELENGTH / 2
    second = solver(backend, table, half)
    out = second.out_field(coherent_plane(N0), STEP, callback=held, **run)
    twin = solver(backend, table, half)
    want = twin.out_field(
        coherent_plane(N0), STEP, callback=LossNoise(SIGMA, SEED), **run
    )
    np.testing.assert_array_equal(as_numpy(second, out), as_numpy(twin, want))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("batch", [(), (3,)])
def test_the_scales_kernel_reads_the_variance_by_the_chi_rules(backend, dtype, batch):
    """The root of the variance table, read as ChiTable.susceptibility reads chi.

    Saturable Im chi and chi_em, intensities under the first node, between
    nodes and over the last, one table or one per member.
    """
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    grid = np.logspace(-2, 6, 8 * SCALES_POINTS_PER_DECADE + 1)
    saturation = np.reshape(SATURATIONS[: max(1, math.prod(batch))], (*batch, 1))
    im = ABSORPTION_LENGTH / (K * DISTANCE) / (1 + grid / saturation)
    table = ChiTable.from_arrays(
        grid,
        1j * im,
        1j * im[..., 0],
        points_per_decade=SCALES_POINTS_PER_DECADE,
        chi_em=BATH * im * grid / (grid + saturation),
    )
    rng = np.random.default_rng(FIELD_SEED)
    intensity = np.exp(rng.uniform(np.log(1e-4), np.log(1e8), (*batch, 64, 64)))
    norm = c * epsilon_0 / 2
    A = np.sqrt(intensity / norm) * np.exp(2j * np.pi * rng.random(intensity.shape))
    A = A.astype(dtype)
    values, below, offset, step = table.noise_arguments(K, STEP, norm)
    width = np.finfo(dtype).dtype
    rows = values.reshape(-1) if not batch else values
    got = device.kernels.chi_noise_scales(
        device.from_numpy(A),
        device.from_numpy(np.ascontiguousarray(rows, width)),
        device.from_numpy(np.ascontiguousarray(np.reshape(below, -1), width)),
        offset,
        step,
        device.allocate_real_field(A.shape, width),
    )
    variance = dataclasses.replace(
        table, chi=1j * values, chi_zero=1j * np.asarray(values[..., 0] + below)
    ).susceptibility(norm * np.abs(A.astype(np.complex128)) ** 2)
    np.testing.assert_allclose(
        np.asarray(device.to_numpy(got)),
        np.sqrt(variance.imag),
        rtol=SCALES_RTOL[dtype],
    )


def test_loss_noise_refuses_a_solver_without_a_table_or_a_step():
    """No chi table, or no step taken yet: TypeError, nothing added."""
    simu = solver("CPU", None)
    A = coherent_plane(0.0)
    simu._current_delta_z = STEP
    with pytest.raises(TypeError, match="no table or step"):
        LossNoise(SIGMA, SEED)(simu, A, STEP, 0)
    fresh = solver("CPU", constant_table(ABSORPTION_LENGTH))
    with pytest.raises(TypeError, match="no table or step"):
        LossNoise(SIGMA, SEED)(fresh, A, 0.0, 0)


def test_loss_noise_adds_nothing_past_the_medium():
    """Past L the solver has no chi: no loss, so no noise."""
    simu = solver("CPU", constant_table(ABSORPTION_LENGTH))
    field = coherent_plane(N0)
    run = {"verbose": False, "normalize": False, "delta_z": STEP}
    noisy = simu.out_field(field, 2 * DISTANCE, callback=LossNoise(SIGMA, SEED), **run)
    inside = simu.out_field(field, DISTANCE, callback=LossNoise(SIGMA, SEED), **run)
    after = solver("CPU", None).out_field(inside, DISTANCE, **run)
    np.testing.assert_array_equal(noisy, after)


@pytest.mark.parametrize(
    "sigma, seed",
    [(-1.0, SEED), (math.nan, SEED), (SIGMA, -1), (SIGMA, 2**64)],
)
def test_loss_noise_refuses_a_negative_sigma_or_a_seed_off_64_bits(sigma, seed):
    """A deviation is finite and >= 0; the seed is a 64-bit key."""
    with pytest.raises(ValueError):
        LossNoise(sigma, seed)


@pytest.mark.parametrize(
    "absorption, emission, dz",
    [(1.0, -1e-3, STEP), (-2.0, 1.0, STEP), (1.0, 0.0, -STEP), (math.inf, 0.0, STEP)],
)
def test_the_variance_refuses_negative_emission_net_gain_or_a_backward_step(
    absorption, emission, dz
):
    """a_em >= 0, a + a_em >= 0, dz >= 0, all finite."""
    with pytest.raises(ValueError):
        loss_noise_variance(absorption, emission, dz)


def test_the_variance_is_finite_at_zero_absorption_and_under_gain():
    """At a = 0 the variance is a_em dz; under gain (a_em + a/2)(e^{|a| dz} - 1)/|a|."""
    assert loss_noise_variance(0.0, 2.0, 0.5) == 1.0
    gain = 3.0
    expected = (gain - gain / 2) * math.expm1(gain * 0.5) / gain
    assert loss_noise_variance(-gain, gain, 0.5) == pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize(
    "chi_em, match",
    [
        (-1e-9, "Im chi_em < 0"),
        (math.nan, "finite"),
        (np.zeros(3), "not chi's"),
    ],
)
def test_a_table_refuses_an_emission_negative_non_finite_or_misshapen(chi_em, match):
    """Im chi_em is a rate at each of chi's intensities: finite and >= 0."""
    grid = np.logspace(0, 2, 9)
    chi = np.full(grid.shape, 1e-6j)
    emission = chi_em if np.ndim(chi_em) else np.full(grid.shape, chi_em)
    with pytest.raises(ValueError, match=match):
        ChiTable.from_arrays(grid, chi, 1e-6j, chi_em=emission)


def test_a_table_reads_its_emission_from_npz(tmp_path):
    """from_npz takes chi_em when the file holds it, None when it does not."""
    grid = np.logspace(0, 2, 9)
    chi = np.full(grid.shape, 1e-6j)
    arrays = {
        "intensity": grid,
        "chi": chi,
        "chi_zero": 1e-6j,
        "wavelength": WAVELENGTH,
    }
    np.savez(tmp_path / "plain.npz", **arrays)
    np.savez(tmp_path / "emits.npz", **arrays, chi_em=np.full(grid.shape, 2e-7))
    assert ChiTable.from_npz(tmp_path / "plain.npz").chi_em is None
    emits = ChiTable.from_npz(tmp_path / "emits.npz")
    np.testing.assert_allclose(emits.chi_em, 2e-7, rtol=1e-12)
