"""The answers, against solutions that are known rather than computed here."""

import warnings

import numpy as np
import pytest
from helpers import as_numpy, gaussian_beam
from NLSE import CNLSE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d, Splitting
from NLSE.backends import get_backend
from NLSE.solvers.propagator import _increment_factors
from scipy.constants import c, epsilon_0
from scipy.optimize import brentq

N = 256
WINDOW = 4e-3
WAIST = 200e-6

# The plane-wave tests have no transverse structure to resolve.
PLANE_N = 64
# Two cells of that grid. A plane wave is its own local average, so the
# answer does not change: only the kernels that compute it do.
NONLOCAL_LENGTH = 2 * WINDOW / PLANE_N  # m
# Each integrator, and each again through its non-local branch, which calls
# kernels of its own: NLSE._RK4_rhs, and nl_prop with |A|^2 passed in.
PATHS = {
    "split_step": (Method.SPLIT_STEP, 0),
    "split_step_nonlocal": (Method.SPLIT_STEP, NONLOCAL_LENGTH),
    "RK4": (Method.RK4, 0),
    "RK4_nonlocal": (Method.RK4, NONLOCAL_LENGTH),
}
# Steps of the Beer and self-phase runs, in m. RK4 takes the linear part
# explicitly, so each step costs four right-hand sides: these keep CPU fast.
BEER_STEP = 1e-3
SPM_STEP = 1e-4

# A uniform potential over POTENTIAL_DISTANCE: Re V turns the phase by
# POTENTIAL_PHASE, Im V divides the intensity by exp(POTENTIAL_ABSORPTION).
POTENTIAL_DISTANCE = 5e-3  # m
POTENTIAL_STEP = 1e-4  # m, as the self-phase test below
POTENTIAL_PHASE = 1.0  # rad
POTENTIAL_ABSORPTION = 0.5  # e-folds of intensity
# Relative tolerances. Measured worst cases over CPU and MLX and the four
# paths, both on MLX split-step, local and non-local alike: phase 3.6e-7,
# intensity 1.06e-5.
POTENTIAL_PHASE_RTOL = 1e-3
POTENTIAL_INTENSITY_RTOL = 1e-4

# Loss, interaction and an absorbing potential at once, over POTENTIAL_DISTANCE
# at POTENTIAL_STEP, Re V turning the phase by POTENTIAL_PHASE as above.
MIXED_N2 = -1e-9  # m^2/W, the self-phase test's
MIXED_KERR_PHASE = 1.0  # rad, k |n2| I0 z at the entrance intensity I0
MIXED_LOSS = 0.5  # e-folds of intensity alpha takes out
MIXED_ABSORPTION = 0.1  # e-folds of intensity Im V takes out
# Measured worst cases over CPU and MLX and the four paths: phase 7.5e-4 rad on
# split-step, which freezes the Im V decay across a step, and intensity 8.6e-6
# on MLX. Smallest effects guarded: Im V dropped, 10% of the intensity, and
# the potential or the self-phase dropped or flipped, 0.75 rad and more.
MIXED_PHASE_ATOL = 2e-3  # rad
MIXED_INTENSITY_RTOL = 1e-4

# Factor the wavenumber is changed by between two runs of one solver.
WAVENUMBER_CHANGE = 0.5
CACHE_TEST_N = 64
CACHE_TEST_DISTANCE = 0.5  # Rayleigh lengths at the first k
# Steps per run, the same for both runs so both ask the cache for one step.
# 50 exceed the split-step cap at half k (StepSize._capped_delta_z), which
# then shortens the step and so changes the key by itself.
CACHE_TEST_STEPS = 64
# Relative tolerance on the waist; measured worst case 7.3e-7.
WAIST_RTOL = 2e-3
# Distance of the RK4 run that chooses its own step, in Rayleigh lengths. On
# this grid the shortest wave turns 1600 times faster than the beam does.
RK4_DEFAULT_STEP_DISTANCE = 0.5

# A pulse in time, uniform across: dispersion alone. Its 1/e half-width
# spans 8 samples and the window holds eight of them each side, so after
# PULSE_DISTANCE the field at the edge of the window is below 1e-5.
PULSE_N = 4  # transverse points; the field is uniform there
PULSE_NZ = 128
PULSE_WINDOW = 1e-9  # s
PULSE_DURATION = PULSE_WINDOW / 16  # s, 1/e half-width of the field
PULSE_D0 = 1e-18  # s^2/m, puts the dispersion length at 1.95 mm
PULSE_VG = c  # m/s, stored by NLSE_3d and not used in the step
PULSE_DISTANCE = 2  # dispersion lengths
# Absolute tolerance on the field, unit peak at the start. Measured: 8.1e-6
# on CPU, 2.5e-5 on MLX, single-precision round-off over the capped steps; a
# flipped D0 sign misses by 0.70.
PULSE_ATOL = 1e-4

# The lossy saturable run: its step (m), and what its end intensity
# (relative) and phase (rad) may be off by. Measured 2.0e-5 and 2.1e-5 (MLX,
# the worst); 1.1e-4 (MLX) to 1.4e-4 (CPU) and 1.1e-3 with the step frozen.
# At 1e-5 m the two are both inside the float32 round-off of 5000 steps.
LOSSY_STEP = 1e-4
# The lossy identity on a grid medium: alpha, n2 and Isat vary over a window
# this wide, where diffraction moves the intensity by ~z / (k W^2) ~ 1e-8 of
# itself (5e-4 on a 2 mm window).
GRID_MEDIUM_WINDOW = 0.2  # m
GRID_MEDIUM_N = 64
GRID_MEDIUM_DISTANCE = 5e-3  # m
GRID_MEDIUM_STEP = 5e-5  # m
GRID_MEDIUM_N2 = -1e-9  # m^2/W, at the profile's peak
GRID_MEDIUM_ALPHA = 20.0  # 1/m, at the profile's peak
# Points read: the centre, an edge, a corner and one off both axes.
GRID_MEDIUM_POINTS = ((32, 32), (32, 5), (3, 3), (10, 40))
# Measured on an M3 Max, CPU, CL and MLX: at most 7.0e-6 relative intensity
# and 7.3e-5 rad (CNLSE's split step, its saturation frozen through a step;
# 7.1e-7 rad for NLSE's).
GRID_MEDIUM_INTENSITY_RTOL = 2e-5
GRID_MEDIUM_PHASE_ATOL = 2e-4  # rad
LOSSY_INTENSITY_RTOL = 6e-5
LOSSY_PHASE_ATOL = 2e-4
# Points per side for the Gouy phase: 28 to 112 steps where N has 449 to
# 1797, and the same answer (9.9e-6 rad off at worst, 5.7e-5 at N).
GOUY_N = 64
# A plane wave on Fourier bin INCREMENT_BIN along x, an exact mode of the
# grid, over one Rayleigh length of WAIST in INCREMENT_STEPS steps: complex64
# round-off alone, on each backend that steps by increment (I2-I4: the rest).
INCREMENT_N = 128
INCREMENT_BIN = 5
INCREMENT_STEPS = 10_000
# rad. Measured on an M3 Max: 2.35e-6 stepping by increment, 1.28e-4
# multiplying by the whole propagator (6602876); 8.5x and 6.4x margins.
# OpenCL on its GPU: 1.90e-6 and 7.8e-4 (00e8159).
INCREMENT_PHASE_ATOL = 2e-5
# Real and imaginary parts of the z that exp(z) - 1 is checked at, every pair: tiny,
# pure phases up to 1e5 rad, losses and a gain.
EXPM1_REAL = (0.0, -1e-12, 3e-9, -0.5, 0.3, -40.0)
EXPM1_IMAG = (1e-15, -1e-12, 2e-8, 1.0, -3.0, 1e3, 1e5, -1e5)
# Below this |z| the reference sums the series, EXPM1_TERMS terms: the last is
# under 1e-32 there; above, exp(z) - 1 in long double cancels at most 1 bit.
EXPM1_SERIES_BELOW = 1.0
EXPM1_TERMS = 30
# Relative to |exp(z) - 1|: measured 1.9 eps on an M3 Max, whose long double is
# a double; exp(z) - 1 in complex128 is 2.2e-5 off.
EXPM1_RTOL = 4 * np.finfo(np.float64).eps
# A Gaussian on a line, E0 exp(-x^2 / w^2), carries P = I0 w sqrt(pi / 2) per
# unit length, I0 = c eps0 |E0|^2 / 2 (the Gaussian integral of
# exp(-2 x^2 / w^2)): I0 = sqrt(2 / pi) P / w, whatever the grid.
GAUSSIAN_LINE_POWER = 100.0  # W/m, a choice
# Points across WINDOW: 12.8 and 25.6 per WAIST. Two grids show a peak that
# moves with NX; 1024 points added 4.3 s of planning on the CPU.
LINE_GRIDS = (256, 512)
LINE_LENGTH = 1.0  # m, past the run, so the whole run is in the medium
# m, 1.2e-4 Rayleigh lengths: diffraction lowers the peak by 8e-9, which the
# closed form carries. The old cell of delta_X^2 was 6.4e4 to 2.6e5 off.
LINE_DISTANCE = 2e-5
# Measured 9.8e-9 on CPU, CL and MLX (float32), every grid and class.
LINE_PEAK_RTOL = 1e-6


def solver(backend, **kwargs):
    """Return a 2D solver with the module's grid and no physics but what is asked.

    Args:
        backend (str): Backend name.
        **kwargs: Constructor arguments overriding the linear, lossless defaults.

    Returns:
        NLSE: The solver.
    """
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": 1e-2,
        "NX": N,
        "NY": N,
        "Isat": 1e30,
        "backend": backend,
    }
    return NLSE(**{**base, **kwargs})


def plane_wave_solver(backend, path, **kwargs):
    """Return a PLANE_N-point solver for one integration path, and its method.

    Args:
        backend (str): Backend name.
        path (str): Key of PATHS.
        **kwargs: Constructor arguments, as for ``solver``.

    Returns:
        tuple: The solver and the ``method`` to pass to ``out_field``.
    """
    method, nl_length = PATHS[path]
    simu = solver(backend, NX=PLANE_N, NY=PLANE_N, nl_length=nl_length, **kwargs)
    return simu, method


def waist_of(intensity, xx, yy):
    """Return the 1/e^2 radius of a round beam from its second moment.

    Args:
        intensity (np.ndarray): Intensity on the grid.
        xx (np.ndarray): x coordinate of each point.
        yy (np.ndarray): y coordinate of each point.

    Returns:
        float: The radius.
    """
    total = np.sum(intensity)
    return float(np.sqrt(2 * np.sum(intensity * (xx**2 + yy**2)) / total))


@pytest.mark.parametrize("z_over_zr", [0.5, 1.0, 2.0])
def test_a_gaussian_beam_diffracts_at_the_rate_diffraction_theory_gives(
    backend, z_over_zr
):
    """A Gaussian beam's radius is ``w(z) = w0 sqrt(1 + (z/zR)^2)``."""
    simu = solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    z_rayleigh = simu.k * WAIST**2 / 2

    out = as_numpy(
        simu,
        simu.out_field(
            field,
            z_over_zr * z_rayleigh,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    got = waist_of(np.abs(out) ** 2, simu.XX, simu.YY)
    expected = WAIST * np.sqrt(1 + z_over_zr**2)
    assert got == pytest.approx(expected, rel=2e-3), (
        f"{backend}: at z = {z_over_zr} zR the waist is {got * 1e6:.2f} um "
        f"against the {expected * 1e6:.2f} um diffraction theory gives"
    )


def test_the_on_axis_phase_is_the_gouy_phase(backend):
    """The on-axis phase is the Gouy phase ``-arctan(z/zR)``."""
    simu = solver(backend, NX=GOUY_N, NY=GOUY_N)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    z_rayleigh = simu.k * WAIST**2 / 2

    for z_over_zr in (0.5, 1.0, 2.0):
        out = as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                z_over_zr * z_rayleigh,
                verbose=False,
                plot=False,
                normalize=False,
            ),
        )
        got = float(np.angle(out[GOUY_N // 2, GOUY_N // 2]))
        assert got == pytest.approx(-np.arctan(z_over_zr), abs=2e-3), (
            f"{backend}: on-axis phase at z = {z_over_zr} zR is {got:+.4f} rad "
            f"against a Gouy phase of {-np.arctan(z_over_zr):+.4f}"
        )


def expm1_reference(z):
    """Return exp(z) - 1 in complex long double, by its series where |z| is small.

    Args:
        z (np.ndarray): complex128.

    Returns:
        np.ndarray: exp(z) - 1, complex long double.
    """
    wide = z.astype(np.clongdouble)
    term = np.ones_like(wide)
    series = np.zeros_like(wide)
    for n in range(1, EXPM1_TERMS + 1):
        term = term * wide / n  # z^n / n!
        series = series + term
    return np.where(np.abs(z) < EXPM1_SERIES_BELOW, series, np.exp(wide) - 1)


def test_the_increment_s_rows_are_exp_minus_one_to_round_off():
    """The increment's rows, expm1(z) over 1 point, are exp(z) - 1 to a few eps.

    Catches exp(z) - 1 computed as written, which keeps only the rounding of
    the 1 where z is small: it fails the same bound.
    """
    a, b = np.meshgrid(EXPM1_REAL, EXPM1_IMAG)
    z = (a + 1j * b).ravel()
    exact = expm1_reference(z)
    scale = np.abs(exact)
    rows = _increment_factors(z, 0, 1)[0]
    got = np.max(np.abs(rows - exact) / scale)
    naive = np.max(np.abs((np.exp(z) - 1) - exact) / scale)
    assert got <= EXPM1_RTOL, f"{got:.2e} of exp(z) - 1 off"
    assert naive > EXPM1_RTOL, "the bound does not tell exp(z) - 1 apart"


def test_a_complex64_plane_wave_keeps_its_phase_over_many_steps(backend):
    """A plane wave's phase is ``kx x - kx^2 z / (2 k)`` to complex64 round-off.

    Catches a linear step that multiplies by the whole propagator in complex64,
    which rounds the field's every step instead of its small change.
    """
    simu = solver(backend, NX=INCREMENT_N, NY=INCREMENT_N)
    kx = simu.Kxx[0, INCREMENT_BIN]
    z = simu.k * WAIST**2 / 2
    field = np.exp(1j * kx * simu.XX).astype(np.complex64)
    out = as_numpy(
        simu,
        simu.out_field(
            field,
            z,
            delta_z=z / INCREMENT_STEPS,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    exact = np.exp(1j * kx * simu.XX - 1j * kx**2 / (2 * simu.k) * z)
    got = float(np.max(np.abs(np.angle(out / exact))))
    assert got < INCREMENT_PHASE_ATOL, (
        f"{backend}: the plane wave's phase is {got:.2e} rad off after {INCREMENT_STEPS} "
        f"complex64 steps, against {INCREMENT_PHASE_ATOL:.0e}"
    )


def test_a_grating_revives_at_the_talbot_distance(backend):
    """A grating images itself at ``z_T = k d^2 / pi``, and not before."""
    simu = solver(backend)
    period = WINDOW / 16
    grating = (1 + 0.5 * np.cos(2 * np.pi * simu.XX / period)).astype(np.complex64)
    talbot = simu.k * period**2 / np.pi

    def mismatch(distance):
        out = as_numpy(
            simu,
            simu.out_field(
                grating.copy(), distance, verbose=False, plot=False, normalize=False
            ),
        )
        return float(
            np.max(np.abs(np.abs(out) - np.abs(grating))) / np.max(np.abs(grating))
        )

    assert mismatch(talbot) < 1e-3, (
        f"{backend}: the grating did not revive at z_T = {talbot * 1e3:.3f} mm"
    )
    assert mismatch(talbot / 2) > 0.1, (
        f"{backend}: the field is unchanged at z_T/2 as well, so the revival "
        f"above says nothing -- the propagator may not be propagating"
    )


@pytest.mark.parametrize("alpha", [5.0, 20.0])
@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_intensity_follows_beer_law(backend, alpha, path):
    """Intensity decays as ``I0 exp(-alpha z)``: alpha is an intensity rate."""
    distances = (1e-2, 5e-2)
    simu, method = plane_wave_solver(backend, path, alpha=alpha, L=max(distances))
    field = np.ones((PLANE_N, PLANE_N), dtype=np.complex64)

    for z in distances:
        out = as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                z,
                delta_z=BEER_STEP,
                method=method,
                verbose=False,
                plot=False,
                normalize=False,
            ),
        )
        got = float(np.abs(out[PLANE_N // 2, PLANE_N // 2]) ** 2)
        assert got == pytest.approx(np.exp(-alpha * z), rel=1e-4), (
            f"{backend}, {path}: alpha={alpha} over {z} m leaves {got:.6f} of the "
            f"intensity against Beer's law's {np.exp(-alpha * z):.6f}"
        )


@pytest.mark.parametrize("saturation", [1.0, 0.25], ids=["I_sat=I", "I_sat=I/4"])
@pytest.mark.parametrize("path", sorted(PATHS))
def test_self_phase_modulation_saturates_as_the_model_says(backend, saturation, path):
    """A plane wave's self-phase is ``phi = k n2 I z / (1 + I/Isat)``."""
    n2, z = -1e-9, 5e-3
    probe = solver(backend, NX=PLANE_N, NY=PLANE_N)
    intensity = 1.0 / (probe.k * abs(n2) * z)  # about one radian of phase
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    isat = saturation * intensity

    simu, method = plane_wave_solver(backend, path, n2=n2, Isat=isat)
    field = (amplitude * np.ones((PLANE_N, PLANE_N))).astype(np.complex64)
    out = as_numpy(
        simu,
        simu.out_field(
            field,
            z,
            delta_z=SPM_STEP,
            method=method,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    expected = simu.k * n2 * intensity * z / (1 + intensity / isat)
    phase = float(np.angle(out[PLANE_N // 2, PLANE_N // 2]))
    assert phase == pytest.approx(expected, rel=1e-3), (
        f"{backend}, {path}: Isat = {saturation} I gives a phase of "
        f"{phase:+.5f} rad against {expected:+.5f}"
    )


@pytest.mark.parametrize("path", sorted(PATHS))
def test_a_uniform_potential_turns_and_absorbs_a_plane_wave(backend, path):
    """A uniform potential gives a plane wave ``A(z) = exp(i k V z / 2)``."""
    z = POTENTIAL_DISTANCE
    probe = solver(backend, NX=PLANE_N, NY=PLANE_N)
    potential = (2 * POTENTIAL_PHASE + 1j * POTENTIAL_ABSORPTION) / (probe.k * z)
    simu, method = plane_wave_solver(
        backend,
        path,
        V=np.full((PLANE_N, PLANE_N), potential, dtype=np.complex64),
        L=z,
    )
    out = as_numpy(
        simu,
        simu.out_field(
            np.ones((PLANE_N, PLANE_N), dtype=np.complex64),
            z,
            delta_z=POTENTIAL_STEP,
            method=method,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    centre = out[PLANE_N // 2, PLANE_N // 2]
    phase = float(np.angle(centre))
    assert phase == pytest.approx(POTENTIAL_PHASE, rel=POTENTIAL_PHASE_RTOL), (
        f"{backend}, {path}: Re V turned the phase by {phase:+.5f} rad "
        f"against k Re(V) z / 2 = {POTENTIAL_PHASE:+.5f}"
    )
    kept = float(np.abs(centre) ** 2)
    assert kept == pytest.approx(
        np.exp(-POTENTIAL_ABSORPTION), rel=POTENTIAL_INTENSITY_RTOL
    ), (
        f"{backend}, {path}: Im V left {kept:.6f} of the intensity against "
        f"exp(-k Im(V) z) = {np.exp(-POTENTIAL_ABSORPTION):.6f}"
    )


@pytest.mark.parametrize("path", sorted(PATHS))
def test_loss_interaction_and_potential_act_together_on_a_plane_wave(backend, path):
    """Loss, interaction and potential together match their closed form."""
    z = POTENTIAL_DISTANCE
    probe = solver(backend, NX=PLANE_N, NY=PLANE_N)
    intensity = MIXED_KERR_PHASE / (probe.k * abs(MIXED_N2) * z)
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    potential = (2 * POTENTIAL_PHASE + 1j * MIXED_ABSORPTION) / (probe.k * z)
    simu, method = plane_wave_solver(
        backend,
        path,
        alpha=MIXED_LOSS / z,
        n2=MIXED_N2,
        V=np.full((PLANE_N, PLANE_N), potential, dtype=np.complex64),
        L=z,
    )
    out = as_numpy(
        simu,
        simu.out_field(
            (amplitude * np.ones((PLANE_N, PLANE_N))).astype(np.complex64),
            z,
            delta_z=POTENTIAL_STEP,
            method=method,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    centre = out[PLANE_N // 2, PLANE_N // 2]
    decay = MIXED_LOSS + MIXED_ABSORPTION  # gamma z
    kept = float(np.abs(centre / amplitude) ** 2)
    assert kept == pytest.approx(np.exp(-decay), rel=MIXED_INTENSITY_RTOL), (
        f"{backend}, {path}: {kept:.6f} of the intensity is left against "
        f"exp(-(alpha + k Im V) z) = {np.exp(-decay):.6f}"
    )
    expected = POTENTIAL_PHASE - MIXED_KERR_PHASE * (1 - np.exp(-decay)) / decay
    phase = float(np.angle(centre))
    assert phase == pytest.approx(expected, abs=MIXED_PHASE_ATOL), (
        f"{backend}, {path}: the phase is {phase:+.5f} rad against "
        f"{expected:+.5f} from Re V and the self-phase of the decaying intensity"
    )


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_a_new_wavenumber_diffracts_at_its_own_rate(backend, method):
    """A new wavenumber diffracts at its own rate: the cache key holds ``k``."""
    simu = solver(backend, NX=CACHE_TEST_N, NY=CACHE_TEST_N)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    z = CACHE_TEST_DISTANCE * simu.k * WAIST**2 / 2
    for k in (simu.k, WAVENUMBER_CHANGE * simu.k):
        simu.k = k
        out = as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                z,
                delta_z=z / CACHE_TEST_STEPS,
                method=method,
                verbose=False,
                plot=False,
                normalize=False,
            ),
        )
        got = waist_of(np.abs(out) ** 2, simu.XX, simu.YY)
        expected = WAIST * np.sqrt(1 + (z / (k * WAIST**2 / 2)) ** 2)
        assert got == pytest.approx(expected, rel=WAIST_RTOL), (
            f"{backend}, {method}: at k = {k:.4e} /m the waist is "
            f"{got * 1e6:.2f} um against the {expected * 1e6:.2f} um that k gives"
        )


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_a_new_wavelength_diffracts_at_its_own_rate(backend, method):
    """Setting ``wl`` sets the ``k`` a run reads."""
    simu = solver(backend, NX=CACHE_TEST_N, NY=CACHE_TEST_N)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    z = CACHE_TEST_DISTANCE * simu.k * WAIST**2 / 2
    for wl in (simu.wl, simu.wl / WAVENUMBER_CHANGE):
        simu.wl = wl
        out = as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                z,
                delta_z=z / CACHE_TEST_STEPS,
                method=method,
                verbose=False,
                plot=False,
                normalize=False,
            ),
        )
        got = waist_of(np.abs(out) ** 2, simu.XX, simu.YY)
        rayleigh = np.pi * WAIST**2 / wl
        expected = WAIST * np.sqrt(1 + (z / rayleigh) ** 2)
        assert got == pytest.approx(expected, rel=WAIST_RTOL), (
            f"{backend}, {method}: at wl = {wl * 1e9:.1f} nm the waist is "
            f"{got * 1e6:.2f} um against the {expected * 1e6:.2f} um that wl gives"
        )


def test_rk4_left_to_choose_its_step_diffracts_at_the_closed_form_rate(backend):
    """RK4 bounds its step by the grid's fastest mode, not by the beam's."""
    simu = solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    z = RK4_DEFAULT_STEP_DISTANCE * simu.k * WAIST**2 / 2
    # The run lowers the default step under the bound, silently: nobody
    # passed it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = as_numpy(
            simu,
            simu.out_field(
                field, z, method=Method.RK4, verbose=False, plot=False, normalize=False
            ),
        )
    assert not [w for w in caught if "exceeds" in str(w.message)], (
        f"{backend}: the run warned about a step nobody passed"
    )
    got = waist_of(np.abs(out) ** 2, simu.XX, simu.YY)
    expected = WAIST * np.sqrt(1 + RK4_DEFAULT_STEP_DISTANCE**2)
    assert got == pytest.approx(expected, rel=WAIST_RTOL), (
        f"{backend}: RK4 at its own step gives a waist of {got * 1e6:.2f} um "
        f"against the {expected * 1e6:.2f} um diffraction theory gives"
    )


def pulse_solver(backend, L):
    """An NLSE_3d with dispersion alone, on a window of PULSE_WINDOW in time."""
    return NLSE_3d(
        alpha=0,
        energy=1,
        window=[WINDOW, PULSE_WINDOW],
        n2=0,
        D0=PULSE_D0,
        vg=PULSE_VG,
        V=None,
        L=L,
        NX=PULSE_N,
        NY=PULSE_N,
        NZ=PULSE_NZ,
        backend=backend,
    )


def test_a_pulse_disperses_as_the_chirped_gaussian(backend):
    """A pulse disperses as the chirped Gaussian of the documented equation."""
    simu = pulse_solver(backend, L=1e-2)
    field = np.exp(-(simu.TT**2) / PULSE_DURATION**2).astype(np.complex64)
    z = PULSE_DISTANCE * PULSE_DURATION**2 / (2 * abs(PULSE_D0))
    out = as_numpy(
        simu,
        simu.out_field(field, z, verbose=False, plot=False, normalize=False),
    )
    expected = gaussian_beam(simu.TT**2, PULSE_DURATION, -1 / PULSE_D0, z, 1)
    np.testing.assert_allclose(
        out,
        expected,
        rtol=0,
        atol=PULSE_ATOL,
        err_msg=f"{backend}: the pulse is not the chirped Gaussian D0 gives",
    )


def test_a_periodic_wave_in_time_only_turns_its_phase(backend):
    """One period over the time window only turns its phase, as D0 gives."""
    Omega = 2 * np.pi / PULSE_WINDOW
    z = 2 / (PULSE_D0 * Omega**2)  # one radian
    simu = pulse_solver(backend, L=z)
    assert simu.delta_T == pytest.approx(PULSE_WINDOW / PULSE_NZ)
    field = np.exp(1j * Omega * simu.TT).astype(np.complex64)
    out = as_numpy(
        simu,
        simu.out_field(field, z, verbose=False, plot=False, normalize=False),
    )
    np.testing.assert_allclose(
        out,
        field * np.exp(1j),
        rtol=0,
        atol=PULSE_ATOL,
        err_msg=f"{backend}: the periodic wave does not only turn its phase",
    )


def test_a_lossy_saturable_step_obeys_the_identity_it_is_solved_from(backend):
    """A lossy saturable step obeys the identity it is solved from."""
    n2, alpha, z = -1e-9, 20.0, 5e-2
    probe = solver(backend, NX=64, NY=64)
    intensity = 1.0 / (probe.k * abs(n2) * 5e-3)
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    isat = 0.8 * intensity

    simu = solver(backend, n2=n2, alpha=alpha, Isat=isat, NX=64, NY=64, L=z)
    field = (amplitude * np.ones((64, 64))).astype(np.complex64)
    out = as_numpy(
        simu,
        simu.out_field(
            field, z, delta_z=LOSSY_STEP, verbose=False, plot=False, normalize=False
        ),
    )

    target = np.log(intensity) + intensity / isat - alpha * z
    exact_end = brentq(
        lambda y: np.log(y) + y / isat - target, 1e-12 * intensity, intensity
    )
    got_end = c * epsilon_0 / 2 * float(np.abs(out[32, 32])) ** 2
    assert got_end == pytest.approx(exact_end, rel=LOSSY_INTENSITY_RTOL), (
        f"{backend}: the intensity ends at {got_end:.6e} W/m^2 against the "
        f"{exact_end:.6e} that ln(I) + I/Isat falling by alpha*z gives"
    )

    expected_phase = simu.k * n2 / alpha * (intensity - exact_end)
    got_phase = float(np.angle(out[32, 32]))
    wrapped = float(np.angle(np.exp(1j * expected_phase)))
    assert got_phase == pytest.approx(wrapped, abs=LOSSY_PHASE_ATOL), (
        f"{backend}: the phase is {got_phase:+.5f} rad against the "
        f"{wrapped:+.5f} the identity gives from the intensity drop alone"
    )


def grid_medium_identity(simu, profile, intensity, j, i):
    """Return the end intensity and phase of the lossy identity at point (j, i)."""
    n2, alpha = GRID_MEDIUM_N2 * profile[j, i], GRID_MEDIUM_ALPHA * profile[j, i]
    isat = intensity * (0.5 + 0.6 * profile[j, i])
    target = np.log(intensity) + intensity / isat - alpha * GRID_MEDIUM_DISTANCE
    end = brentq(lambda y: np.log(y) + y / isat - target, 1e-12 * intensity, intensity)
    return end, simu.k * n2 / alpha * (intensity - end)


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=["NLSE", "CNLSE"])
def test_a_grid_medium_obeys_the_identity_at_each_point(backend, method, cls):
    """alpha, n2 and Isat on the grid: each point loses and turns as its own run.

    CNLSE's second component is dark, so the first obeys NLSE's identity.
    """
    x = np.linspace(-1, 1, GRID_MEDIUM_N)
    XX, YY = np.meshgrid(x, x)
    profile = 0.5 + 0.5 * np.exp(-(XX**2 + YY**2))
    k = 2 * np.pi / 780e-9
    intensity = 1.0 / (k * abs(GRID_MEDIUM_N2) * GRID_MEDIUM_DISTANCE)
    medium = {
        "alpha": GRID_MEDIUM_ALPHA * profile,
        "n2": GRID_MEDIUM_N2 * profile,
        "Isat": intensity * (0.5 + 0.6 * profile),
        "power": 1,
        "window": GRID_MEDIUM_WINDOW,
        "V": None,
        "L": GRID_MEDIUM_DISTANCE,
        "NX": GRID_MEDIUM_N,
        "NY": GRID_MEDIUM_N,
        "backend": backend,
    }
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    field = amplitude * np.ones((GRID_MEDIUM_N, GRID_MEDIUM_N), dtype=np.complex64)
    if cls is CNLSE:
        simu = CNLSE(**medium, n12=0)
        field = np.stack([field, np.zeros_like(field)])
    else:
        simu = NLSE(**medium)
    out = as_numpy(
        simu,
        simu.out_field(
            field,
            GRID_MEDIUM_DISTANCE,
            delta_z=GRID_MEDIUM_STEP,
            method=method,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    out = out[0] if cls is CNLSE else out
    for j, i in GRID_MEDIUM_POINTS:
        end, phase = grid_medium_identity(simu, profile, intensity, j, i)
        got = c * epsilon_0 / 2 * float(np.abs(out[j, i])) ** 2
        assert got == pytest.approx(end, rel=GRID_MEDIUM_INTENSITY_RTOL), (j, i)
        turned = float(np.angle(out[j, i] * np.exp(-1j * phase)))
        assert abs(turned) <= GRID_MEDIUM_PHASE_ATOL, (j, i)


def test_a_bright_soliton_keeps_its_shape(backend):
    """A bright soliton keeps its shape: diffraction and self-focusing cancel."""
    if not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision to hold the balance in")

    simu = NLSE_1d(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=+1e-9,
        V=None,
        L=1e-2,
        NX=2048,
        Isat=1e30,
        backend=backend,
    )
    amplitude = 4000.0
    width = 1 / (amplitude * np.sqrt(simu.k * simu._constant("_g")))
    distance = simu.k * width**2  # one diffraction length of that width

    def spread(x0):
        field = (amplitude / np.cosh(simu.X / x0)).astype(np.complex128)
        out = as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                distance,
                delta_z=distance / 1000,
                verbose=False,
                plot=False,
                normalize=False,
                splitting=Splitting.STRANG,
            ),
        )
        return float(np.max(np.abs(np.abs(out) - np.abs(field))) / amplitude)

    soliton = spread(width)
    detuned = spread(1.5 * width)
    assert soliton < 1e-4, (
        f"{backend}: the soliton changed shape by {soliton:.2e}, so diffraction "
        f"and self-focusing are not cancelling"
    )
    assert detuned > 100 * soliton, (
        f"{backend}: a profile 1.5x too wide changed by only {detuned:.2e} "
        f"against the soliton's {soliton:.2e}, so this grid would not have "
        f"noticed the balance being wrong"
    )


@pytest.mark.parametrize("nx", LINE_GRIDS)
@pytest.mark.parametrize("cls", [NLSE_1d, CNLSE_1d], ids=lambda cls: cls.__name__)
def test_a_power_per_unit_length_sets_the_peak_intensity_on_any_grid(backend, cls, nx):
    """A Gaussian of P W/m peaks at sqrt(2/pi) P / w, whatever ``NX``."""
    extra = {"n12": 0} if cls is CNLSE_1d else {}
    simu = cls(
        alpha=0,
        power=GAUSSIAN_LINE_POWER,
        window=WINDOW,
        n2=0,
        V=None,
        L=LINE_LENGTH,
        NX=nx,
        backend=backend,
        **extra,
    )
    profile = np.exp(-(simu.X**2) / WAIST**2)
    field = np.stack([profile, profile]) if cls is CNLSE_1d else profile
    out = as_numpy(
        simu,
        simu.out_field(
            field.astype(np.complex64), LINE_DISTANCE, verbose=False, plot=False
        ),
    )
    got = c * epsilon_0 / 2 * np.max(np.abs(out) ** 2, axis=-1)
    entrance = np.sqrt(2 / np.pi) * GAUSSIAN_LINE_POWER / WAIST
    diffracted = gaussian_beam(0.0, WAIST, simu.k, LINE_DISTANCE, 1)
    expected = entrance * np.abs(diffracted) ** 2
    np.testing.assert_allclose(
        got,
        expected,
        rtol=LINE_PEAK_RTOL,
        err_msg=(
            f"{backend}: {GAUSSIAN_LINE_POWER} W/m on {nx} points peaks at {got} W/m^2, "
            f"against the {expected:.6e} W/m^2 of sqrt(2/pi) P / w"
        ),
    )
