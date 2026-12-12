"""NLSE_radial against closed forms, alkalichi's grid, and itself across backends."""

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import Method, NLSE_radial, Splitting, detect_vortices
from NLSE.backends import get_backend
from NLSE.callbacks import norm
from NLSE.kernels import cpu as cpu_kernels, moments
from NLSE.solvers.nlse_radial import hankel_matrix, radial_grid
from scipy.constants import c, epsilon_0
from scipy.integrate import quad
from scipy.special import j0

WAVELENGTH = 780e-9  # m, NLSE's default wvl
WAIST = 0.5e-3  # m
POWER = 1.0  # W
WINDOW = 6e-3  # m, the disc's diameter: 4.2 waists of radius at z = z_R
NODES = 64
RAYLEIGH = np.pi * WAIST**2 / WAVELENGTH  # m, z_R = k w0^2 / 2 = 1.007 m
PEAK = 2 * POWER / (np.pi * WAIST**2)  # W/m^2, I0 = 2 P / (pi w0^2)
INTENSITY_PER_FIELD_SQUARED = c * epsilon_0 / 2  # W/m^2 per (V/m)^2
# Steps of the free and Beer runs: under the split-step limit, 1 rad of
# k_max^2 / 2k per step (step_size.py _dispersion_max_dz), 3.6 mm here.
STEPS = 300
BEER_STEPS = 50  # under the loss limit, 1.25 mm here (_loss_max_dz)

BEER_ALPHA = 20.0  # 1/m
BEER_LENGTH = 5e-2  # m: exp(-1) of the power
KERR_LENGTH = 5e-4  # m, z_R / 2000: self-focusing turns the phase by ~ phi z / z_R
KERR_STEPS = 50
KERR_PEAK_PHASE = -1.0  # rad, k n2 I0 L: n2 is chosen for it
SATURATION = 2 * PEAK  # W/m^2, of the cross-backend run
NONLOCAL_LENGTH = 100e-6  # m
# Not a multiple of the kernels' groups: 2 rows (CPU complex128), 4 (CPU complex64, GPU)
BATCH_ROWS = 9
FIELD_NODES = 128  # nodes of the closed-form field test: the reviewer's grid
SMOOTH_NODES = 256  # nodes of the Bessel-integral test
SMOOTH_CHECKED = 40  # first nodes compared: the beam's bulk, 0.4 window radii
SMOOTH_K_MAX = 2e5  # rad/m: exp(-k^2 w^2 / 8) is 1e-540 there, the integral's tail
DTYPES = [np.complex64, np.complex128]
SPLITTINGS = [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]

# Errors measured on the Mac's CPU, MLX and OpenCL (complex64: the box's CPU, CUPY
# and OpenCL too; complex128: the CPU), over LIE, STRANG and YOSHIDA: each
# tolerance is 4 times the largest, rounded up, or the older complex64 one if larger.
WIDTH_TOL = {np.complex64: 7.8e-7, np.complex128: 1.4e-13}  # relative, measured
# 1.9e-7 (CPU, Yoshida) and 3.5e-14 (CPU, Yoshida)
AXIS_TOL = {np.complex64: 1.7e-5, np.complex128: 4.4e-12}  # relative, measured
# 4.1e-6 (MLX, Yoshida) and 1.1e-12 (CPU, Yoshida)
POWER_TOL = {np.complex64: 2.4e-6, np.complex128: 3.1e-12}  # relative, measured
# 5.8e-7 (MLX) and 7.7e-13 (CPU, Yoshida)
BEER_TOL = {np.complex64: 6.9e-5, np.complex128: 2.2e-7}  # relative, measured 1.7e-5
# (MLX, Yoshida: its middle sub-step runs backwards) and 5.3e-8 (CPU, Lie, Strang)
KERR_TOL = {np.complex64: 1.3e-3, np.complex128: 1.3e-3}  # rad, measured 3.15e-4
# (CPU, all): self-focusing, not round-off
FIELD_TOL = {np.complex64: 5.0e-6, np.complex128: 3.3e-8}  # of the entrance peak,
# measured 1.25e-6 (OpenCL) and 8.2e-9 (CPU)
SMOOTH_TOL = 2.3e-15  # of the peak (1), measured 5.6e-16 (CPU, complex128)
BACKEND_TOL = 2.2e-5  # of the peak, measured 5.4e-6 (OpenCL, Strang, nonlocal)
NORM_TOL = 3.3e-6  # relative spread, measured 8.1e-7 (MLX)
RATE_TOL = 3.2e-8  # relative, measured 7.9e-9 (all)
MOMENT_TOL = 8.1e-8  # relative, measured 2.0e-8 (all)
PRODUCT_ROWS = 131  # past a chunk of row groups at both widths, the last group short
# relative to the largest entry, 4 times the measured: 5.0e-7 (complex64),
# 1.8e-15 (complex128), CPU, 515 nodes
PRODUCT_TOL = {"complex64": 2.1e-6, "complex128": 7.2e-15}


def solver(backend, **overrides):
    """Return a NLSE_radial of the module's beam, free unless overrides say not.

    Args:
        backend (str): Backend name.
        **overrides: Constructor arguments that replace the module's.

    Returns:
        NLSE_radial: The solver.
    """
    arguments = {
        "alpha": 0.0,
        "power": POWER,
        "window": WINDOW,
        "n2": 0.0,
        "V": None,
        "L": RAYLEIGH,
        "NX": NODES,
        "backend": backend,
    }
    return NLSE_radial(**{**arguments, **overrides})


def skip_without_double(backend, dtype):
    """Skip a complex128 run on a backend without double precision."""
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision")
    else:
        pass  # the backend runs the field at this width


def gaussian(simu, waist=WAIST, dtype=np.complex64):
    """Return ``exp(-r^2 / waist^2)`` on the solver's nodes, at ``dtype``.

    Complex128 is built on the float64 radii, not on ``simu.X`` (float32).
    """
    radii = radial_grid(NODES, WINDOW / 2)[0] if dtype == np.complex128 else simu.X
    return np.exp(-(radii.astype(np.float64) ** 2) / waist**2).astype(dtype)


def intensity(simu, E):
    """Return ``c eps0 / 2 |E|^2`` in W/m^2 on the host, in float64."""
    return (
        INTENSITY_PER_FIELD_SQUARED
        * np.abs(as_numpy(simu, E).astype(np.complex128)) ** 2
    )


def kerr_n2(simu):
    """Return the n2 in m^2/W that turns the peak by KERR_PEAK_PHASE over KERR_LENGTH."""
    return KERR_PEAK_PHASE / (simu.k * PEAK * KERR_LENGTH)


def free_profile(simu, dtype, splitting):
    """Return the intensity on the nodes after z_R of free flight, in W/m^2."""
    E = simu.out_field(
        gaussian(simu, dtype=dtype),
        RAYLEIGH,
        delta_z=RAYLEIGH / STEPS,
        splitting=splitting,
    )
    return intensity(simu, E)


def kerr_phase_error(backend, dtype, splitting):
    """Return the largest |phase - k n2 I z| in rad where I > PEAK / 100.

    The phase is the nonlinear run's less the linear run's, so the Gouy and
    curvature phases cancel.

    Args:
        backend (str): Backend name.
        dtype (type): ``np.complex64`` or ``np.complex128``.
        splitting (Splitting): The splitting of the nonlinear run and the linear.

    Returns:
        float: The error in rad.
    """
    linear = solver(backend, L=KERR_LENGTH)
    simu = solver(backend, L=KERR_LENGTH, n2=kerr_n2(linear))
    runs = [
        as_numpy(
            s,
            s.out_field(
                gaussian(s, dtype=dtype),
                KERR_LENGTH,
                KERR_LENGTH / KERR_STEPS,
                splitting=splitting,
            ),
        )
        for s in (linear, simu)
    ]
    radii = radial_grid(NODES, WINDOW / 2)[0]
    profile = PEAK * np.exp(-2 * radii**2 / WAIST**2)
    phase = np.angle(runs[1] * runs[0].conj())
    lit = profile > PEAK / 100
    return float(np.max(np.abs(phase - simu.k * simu.n2 * profile * KERR_LENGTH)[lit]))


def smoothing_integrand(k, radius):
    """Return the Bessel integrand of ``exp(-2 r^2 / w0^2)`` smoothed, in m^-1."""
    spectrum = (WAIST**2 / 4) * np.exp(-(k**2) * WAIST**2 / 8)
    return j0(k * radius) * k * spectrum / (1 + NONLOCAL_LENGTH**2 * k**2)


def smoothed(radius):
    """Return ``exp(-2 r^2 / w0^2)`` smoothed by the screened response at ``radius``."""
    return quad(smoothing_integrand, 0, SMOOTH_K_MAX, args=(radius,), limit=400)[0]


def nonlinear_run(backend, method, nl_length, rows=1, dtype=np.complex64, first=0):
    """Return a saturable, lossy Kerr run, ``rows`` beams of different waists.

    Args:
        backend (str): Backend name.
        method (tuple): ``(Method, Splitting)``.
        nl_length (float): Non-local length in m.
        rows (int): Beams in the batch: waists WAIST, 0.8 WAIST, ...
        dtype (type): ``np.complex64`` or ``np.complex128``.
        first (int): Index of the first beam: its waist is ``WAIST * 0.8**first``.

    Returns:
        np.ndarray: The field, ``(rows, NODES)``, on the host.
    """
    linear = solver(backend, L=KERR_LENGTH)
    simu = solver(
        backend,
        L=KERR_LENGTH,
        n2=kerr_n2(linear),
        alpha=BEER_ALPHA,
        Isat=SATURATION,
        nl_length=nl_length,
    )
    amplitude = np.sqrt(PEAK / INTENSITY_PER_FIELD_SQUARED)
    waists = [WAIST * 0.8**i for i in range(first, first + rows)]
    E = np.stack([amplitude * gaussian(simu, w, dtype) for w in waists]).astype(dtype)
    out = simu.out_field(
        E,
        KERR_LENGTH,
        delta_z=KERR_LENGTH / KERR_STEPS,
        method=method[0],
        splitting=method[1],
        normalize=False,
    )
    return as_numpy(simu, out)


def test_the_grid_is_alkalichis_to_the_bit():
    """Nodes, wavenumbers, scale and matrix: alkalichi's radial_grid, same bits."""
    ballistic = pytest.importorskip("alkalichi.ballistic")
    theirs = ballistic.radial_grid(NODES, WINDOW / 2)
    simu = solver("CPU")
    radii, wavenumbers, scale, _ = radial_grid(NODES, WINDOW / 2)
    np.testing.assert_array_equal(radii, theirs.r)
    np.testing.assert_array_equal(simu.X, theirs.r.astype(np.float32))
    np.testing.assert_array_equal(simu.Kx, theirs.k)
    np.testing.assert_array_equal(wavenumbers, theirs.k)
    np.testing.assert_array_equal(scale, theirs.to_spectral)
    np.testing.assert_array_equal(hankel_matrix(NODES), theirs.matrix)


@pytest.mark.parametrize("dtype", DTYPES, ids=["c64", "c128"])
@pytest.mark.parametrize("splitting", SPLITTINGS, ids=lambda s: s.name.lower())
def test_a_gaussian_beam_spreads_as_the_closed_form(backend, dtype, splitting):
    """At z_R: w = sqrt(2) w0, I(r) = I0 / 2 exp(-r^2 / w0^2), power kept."""
    skip_without_double(backend, dtype)
    simu = solver(backend)
    got = free_profile(simu, dtype, splitting)
    radii = radial_grid(NODES, WINDOW / 2)[0]
    width = np.sqrt(
        2 * np.sum(simu.node_area * radii**2 * got) / np.sum(simu.node_area * got)
    )
    axis = PEAK / 2 * np.exp(-(radii[0] ** 2) / WAIST**2)
    power = np.sum(simu.node_area * got)
    assert width == pytest.approx(np.sqrt(2) * WAIST, rel=WIDTH_TOL[dtype]), backend
    assert got[0] == pytest.approx(axis, rel=AXIS_TOL[dtype]), backend
    assert power == pytest.approx(POWER, rel=POWER_TOL[dtype]), backend


@pytest.mark.parametrize("dtype", DTYPES, ids=["c64", "c128"])
@pytest.mark.parametrize("splitting", SPLITTINGS, ids=lambda s: s.name.lower())
def test_the_power_follows_beer_law(backend, dtype, splitting):
    """P = P0 exp(-alpha z), the beam diffracting meanwhile."""
    skip_without_double(backend, dtype)
    simu = solver(backend, alpha=BEER_ALPHA, L=BEER_LENGTH)
    E = simu.out_field(
        gaussian(simu, dtype=dtype),
        BEER_LENGTH,
        delta_z=BEER_LENGTH / BEER_STEPS,
        splitting=splitting,
    )
    power = np.sum(simu.node_area * intensity(simu, E))
    assert power == pytest.approx(
        POWER * np.exp(-BEER_ALPHA * BEER_LENGTH), rel=BEER_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=["c64", "c128"])
@pytest.mark.parametrize("splitting", SPLITTINGS, ids=lambda s: s.name.lower())
def test_the_kerr_phase_is_k_n2_i_z_at_every_radius(backend, dtype, splitting):
    """phi(r) = k n2 I(r) z where the beam has not yet changed shape."""
    skip_without_double(backend, dtype)
    assert kerr_phase_error(backend, dtype, splitting) < KERR_TOL[dtype], backend


def test_a_free_gaussian_keeps_the_closed_form_s_field(backend):
    """At z_R: E = exp(-r^2 / (w0^2 q)) / q, q = 1 + i z / z_R, phase included."""
    dtype = (
        np.complex128
        if get_backend(backend).supports_double_precision()
        else np.complex64
    )
    simu = solver(backend, NX=FIELD_NODES)
    radii = radial_grid(FIELD_NODES, WINDOW / 2)[0]
    E0 = np.exp(-(radii**2) / WAIST**2).astype(dtype)
    E = simu.out_field(E0, RAYLEIGH, delta_z=RAYLEIGH / STEPS, normalize=False)
    q = 1 + 1j  # 1 + i z / z_R at z = z_R
    closed = np.exp(-(radii**2) / (WAIST**2 * q)) / q
    error = np.max(np.abs(as_numpy(simu, E) - closed))
    assert error < FIELD_TOL[dtype], f"{backend}: {error:.2e}"


def test_the_nonlocal_response_smooths_a_gaussian_as_the_bessel_integral():
    """S(r) = int J0(k r) k I^(k) / (1 + l^2 k^2) dk, I^ = (w^2 / 4) exp(-k^2 w^2 / 8)."""
    simu = solver("CPU", NX=SMOOTH_NODES, nl_length=NONLOCAL_LENGTH)
    radii = radial_grid(SMOOTH_NODES, WINDOW / 2)[0]
    response, _ = simu._nonlocal_response_on_device(np.dtype(np.complex128))
    intensity_in = np.exp(-2 * radii**2 / WAIST**2).astype(np.complex128)
    got = simu._multiply_in_fourier_space(intensity_in, response, [], False).real
    closed = np.array([smoothed(r) for r in radii[:SMOOTH_CHECKED]])
    error = np.max(np.abs(got[:SMOOTH_CHECKED] - closed))
    assert error < SMOOTH_TOL, f"{error:.2e}"


@pytest.mark.parametrize(
    "method",
    [
        (Method.SPLIT_STEP, Splitting.LIE),
        (Method.SPLIT_STEP, Splitting.STRANG),
        (Method.RK4, Splitting.LIE),
    ],
    ids=["lie", "strang", "rk4"],
)
@pytest.mark.parametrize("nl_length", [0.0, NONLOCAL_LENGTH], ids=["local", "nonlocal"])
def test_every_backend_steps_as_the_cpu(backend, method, nl_length):
    """A lossy saturable Kerr run, local or not, agrees with the CPU's."""
    if backend == "CPU":
        pytest.skip("the reference")
    reference = nonlinear_run("CPU", method, nl_length)
    got = nonlinear_run(backend, method, nl_length)
    error = np.max(np.abs(got - reference)) / np.max(np.abs(reference))
    assert error < BACKEND_TOL, f"{backend}: {error:.2e}"


@pytest.mark.parametrize("dtype", DTYPES, ids=["c64", "c128"])
@pytest.mark.parametrize("nl_length", [0.0, NONLOCAL_LENGTH], ids=["local", "nonlocal"])
def test_a_batch_steps_each_beam_as_alone(backend, nl_length, dtype):
    """BATCH_ROWS beams at once give every one's bits run alone."""
    skip_without_double(backend, dtype)
    method = (Method.SPLIT_STEP, Splitting.LIE)
    batch = nonlinear_run(backend, method, nl_length, BATCH_ROWS, dtype)
    for i in range(BATCH_ROWS):
        alone = nonlinear_run(backend, method, nl_length, 1, dtype, first=i)[0]
        np.testing.assert_array_equal(batch[i], alone, err_msg=f"row {i}")


@pytest.mark.parametrize("dtype", DTYPES, ids=["c64", "c128"])
def test_the_bits_do_not_depend_on_the_thread_count(dtype):
    """1, 2, the pool's and 4 times the pool's threads step to the same bits."""
    method = (Method.SPLIT_STEP, Splitting.LIE)
    threads = cpu_kernels._LIB.nlse_cpu_threads()
    runs = []
    try:
        for count in (1, 2, threads, 4 * threads):
            assert cpu_kernels._LIB.nlse_cpu_set_threads(count) == 0
            runs.append(nonlinear_run("CPU", method, 0.0, BATCH_ROWS, dtype))
    finally:
        assert cpu_kernels._LIB.nlse_cpu_set_threads(threads) == 0
    for run in runs[1:]:
        assert np.array_equal(run.view(np.uint8), runs[0].view(np.uint8))


def test_the_norm_callback_weighs_the_nodes(backend):
    """The weighted sum the norm callback saves is the one free flight keeps."""
    simu = solver(backend)
    norms = np.zeros(STEPS)
    simu.out_field(
        gaussian(simu),
        RAYLEIGH,
        delta_z=RAYLEIGH / STEPS,
        callback=norm,
        callback_args=(1, norms),
    )
    assert np.ptp(norms) / norms[0] < NORM_TOL, f"{backend}: {norms}"


def test_the_kinetic_rate_is_one_over_k_w0_squared(backend):
    """A Gaussian's <k^2> / 2k over its Hankel spectrum is 1 / (k w0^2)."""
    simu = solver(backend)
    E = simu._backend.from_numpy(gaussian(simu))
    assert simu._kinetic_rate(E) == pytest.approx(1 / (simu.k * WAIST**2), rel=RATE_TOL)


def test_the_moments_weigh_the_nodes_by_area(backend):
    """``int I^2 dA / int I dA = I(0) / 2`` for a Gaussian: 1/2 of this one's.

    I(0), not the largest node's: the first node, at 2.4 R / j_N, sees 1% less.
    """
    simu = solver(backend)
    rows = simu._field_moments(simu._backend.from_numpy(gaussian(simu)), 1)
    ratio = rows[moments.SATURATED] / rows[moments.SUM]
    assert ratio == pytest.approx(0.5, rel=MOMENT_TOL), backend


def test_a_batched_multiplier_is_refused():
    """One multiplier per node: a (2, NX) one raises."""
    simu = solver("CPU")
    with pytest.raises(ValueError, match="one multiplier"):
        simu._radial_multiply(gaussian(simu), np.ones((2, NODES), np.complex64), False)


def test_vortex_detection_refuses_the_radial_grid():
    """A radial field has no plaquette: detect_vortices raises."""
    simu = solver("CPU")
    with pytest.raises(ValueError, match="NLSE_radial"):
        detect_vortices(simu, gaussian(simu), smoothing=WAIST)


@pytest.mark.parametrize("nodes", [5, 300, 515])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_cpu_product_is_numpys_over_partial_tiles(nodes, dtype):
    """Past one tile and one chunk of rows: numpy's product, the same bits each way.

    300 and 515 nodes cut T into 2 and 3 blocks a side (3 and 6 tiles of 256 a
    side), the last block partial; 131 rows pass a chunk of groups at both
    widths and leave a lane of the last group empty. Each row is as alone, at
    1, 2, the pool's and 4 times the pool's threads.
    """
    rng = np.random.default_rng(nodes)
    entries = rng.standard_normal((nodes, nodes))
    matrix = (entries + entries.T) / np.sqrt(2 * nodes)
    scale = rng.uniform(0.5, 2, nodes)
    multiplier = np.exp(1j * rng.uniform(0, 2 * np.pi, nodes))
    shape = (PRODUCT_ROWS, nodes)
    field = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    expected = field + (((field * scale) @ matrix) * multiplier) @ matrix / scale
    real = np.dtype(dtype).char.lower()
    operands = (multiplier.astype(dtype), matrix.astype(real), scale.astype(real))
    alone = np.concatenate(
        [
            cpu_kernels.radial_multiply(
                field[row : row + 1].astype(dtype), *operands, True
            )
            for row in range(PRODUCT_ROWS)
        ]
    )
    threads = cpu_kernels._LIB.nlse_cpu_threads()
    try:
        for count in (1, 2, threads, 4 * threads):
            assert cpu_kernels._LIB.nlse_cpu_set_threads(count) == 0
            batch = cpu_kernels.radial_multiply(field.astype(dtype), *operands, True)
            np.testing.assert_array_equal(batch, alone, err_msg=f"{count} threads")
    finally:
        assert cpu_kernels._LIB.nlse_cpu_set_threads(threads) == 0
    error = np.abs(batch - expected).max() / np.abs(expected).max()
    assert error < PRODUCT_TOL[np.dtype(dtype).name], (nodes, dtype)
