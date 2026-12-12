"""NLSE_radial against closed forms, alkalichi's grid, and itself across backends."""

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import Method, NLSE_radial, Splitting, detect_vortices
from NLSE.callbacks import norm
from NLSE.kernels import cpu as cpu_kernels, moments
from NLSE.solvers.nlse_radial import hankel_matrix, radial_grid
from scipy.constants import c, epsilon_0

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

# Errors measured at complex64 on the Mac's CPU, MLX and OpenCL and the box's
# CPU, CUPY and OpenCL; each tolerance is 4 times the largest, rounded up.
WIDTH_TOL = 2.8e-7  # relative, measured 6.9e-8 (box OpenCL)
AXIS_TOL = 6.9e-6  # relative, measured 1.7e-6 (box OpenCL)
POWER_TOL = 2.4e-6  # relative, measured 5.8e-7 (MLX)
BEER_TOL = 3.5e-6  # relative, measured 8.6e-7 (MLX)
KERR_TOL = 1.3e-3  # rad, measured 3.1e-4 (CPU): self-focusing, not round-off
BACKEND_TOL = 2.2e-5  # of the peak, measured 5.4e-6 (OpenCL, Strang, nonlocal)
NORM_TOL = 3.3e-6  # relative spread, measured 8.1e-7 (MLX)
RATE_TOL = 3.2e-8  # relative, measured 7.9e-9 (all)
MOMENT_TOL = 8.1e-8  # relative, measured 2.0e-8 (all)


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


def gaussian(simu, waist=WAIST):
    """Return ``exp(-r^2 / waist^2)`` on the solver's nodes, complex64."""
    return np.exp(-(simu.X.astype(np.float64) ** 2) / waist**2).astype(np.complex64)


def intensity(simu, E):
    """Return ``c eps0 / 2 |E|^2`` in W/m^2 on the host, in float64."""
    return (
        INTENSITY_PER_FIELD_SQUARED
        * np.abs(as_numpy(simu, E).astype(np.complex128)) ** 2
    )


def kerr_n2(simu):
    """Return the n2 in m^2/W that turns the peak by KERR_PEAK_PHASE over KERR_LENGTH."""
    return KERR_PEAK_PHASE / (simu.k * PEAK * KERR_LENGTH)


def free_profile(simu):
    """Return the intensity on the nodes after z_R of free flight, in W/m^2."""
    E = simu.out_field(gaussian(simu), RAYLEIGH, delta_z=RAYLEIGH / STEPS)
    return intensity(simu, E)


def kerr_phase_error(backend):
    """Return the largest |phase - k n2 I z| in rad where I > PEAK / 100.

    The phase is the nonlinear run's less the linear run's, so the Gouy and
    curvature phases cancel.

    Args:
        backend (str): Backend name.

    Returns:
        float: The error in rad.
    """
    linear = solver(backend, L=KERR_LENGTH)
    simu = solver(backend, L=KERR_LENGTH, n2=kerr_n2(linear))
    runs = [
        as_numpy(s, s.out_field(gaussian(s), KERR_LENGTH, KERR_LENGTH / KERR_STEPS))
        for s in (linear, simu)
    ]
    radii = radial_grid(NODES, WINDOW / 2)[0]
    profile = PEAK * np.exp(-2 * radii**2 / WAIST**2)
    phase = np.angle(runs[1] * runs[0].conj())
    lit = profile > PEAK / 100
    return float(np.max(np.abs(phase - simu.k * simu.n2 * profile * KERR_LENGTH)[lit]))


def nonlinear_run(backend, method, nl_length, rows=1):
    """Return a saturable, lossy Kerr run, ``rows`` beams of different waists.

    Args:
        backend (str): Backend name.
        method (tuple): ``(Method, Splitting)``.
        nl_length (float): Non-local length in m.
        rows (int): Beams in the batch: waists WAIST, 0.8 WAIST, ...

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
    beams = [amplitude * gaussian(simu, WAIST * 0.8**i) for i in range(rows)]
    E = np.stack(beams).astype(np.complex64)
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


def test_a_gaussian_beam_spreads_as_the_closed_form(backend):
    """At z_R: w = sqrt(2) w0, I(r) = I0 / 2 exp(-r^2 / w0^2), power kept."""
    simu = solver(backend)
    got = free_profile(simu)
    radii = radial_grid(NODES, WINDOW / 2)[0]
    width = np.sqrt(
        2 * np.sum(simu.node_area * radii**2 * got) / np.sum(simu.node_area * got)
    )
    axis = PEAK / 2 * np.exp(-(radii[0] ** 2) / WAIST**2)
    power = np.sum(simu.node_area * got)
    assert width == pytest.approx(np.sqrt(2) * WAIST, rel=WIDTH_TOL), backend
    assert got[0] == pytest.approx(axis, rel=AXIS_TOL), backend
    assert power == pytest.approx(POWER, rel=POWER_TOL), backend


def test_the_power_follows_beer_law(backend):
    """P = P0 exp(-alpha z), the beam diffracting meanwhile."""
    simu = solver(backend, alpha=BEER_ALPHA, L=BEER_LENGTH)
    E = simu.out_field(gaussian(simu), BEER_LENGTH, delta_z=BEER_LENGTH / BEER_STEPS)
    power = np.sum(simu.node_area * intensity(simu, E))
    assert power == pytest.approx(
        POWER * np.exp(-BEER_ALPHA * BEER_LENGTH), rel=BEER_TOL
    )


def test_the_kerr_phase_is_k_n2_i_z_at_every_radius(backend):
    """phi(r) = k n2 I(r) z where the beam has not yet changed shape."""
    assert kerr_phase_error(backend) < KERR_TOL, backend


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


@pytest.mark.parametrize("nl_length", [0.0, NONLOCAL_LENGTH], ids=["local", "nonlocal"])
def test_a_batch_steps_each_beam_as_alone(backend, nl_length):
    """Three beams at once give each one's bits run alone."""
    method = (Method.SPLIT_STEP, Splitting.LIE)
    batch = nonlinear_run(backend, method, nl_length, rows=3)
    alone = nonlinear_run(backend, method, nl_length, rows=1)
    np.testing.assert_array_equal(batch[0], alone[0])


def test_the_bits_do_not_depend_on_the_thread_count():
    """1, 2, the pool's and 4 times the pool's threads step to the same bits."""
    method = (Method.SPLIT_STEP, Splitting.LIE)
    threads = cpu_kernels._LIB.nlse_cpu_threads()
    runs = []
    try:
        for count in (1, 2, threads, 4 * threads):
            assert cpu_kernels._LIB.nlse_cpu_set_threads(count) == 0
            runs.append(nonlinear_run("CPU", method, 0.0, rows=3))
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
