"""
Turbulence of two colliding fluids of light
===========================================

Two halves of one beam stream against each other through a hot rubidium cell
and break up into a turbulent fluid of vortices, after `Baker-Rasooli et al.
<https://arxiv.org/abs/2211.08441>`_, "Turbulent dynamics in a
two-dimensional paraxial fluid of light", Phys. Rev. A **108**, 063512 (2023).

A spatial light modulator writes a roof-shaped phase on the beam: each half
gets a transverse wavevector pointing to the centre, and the two fluids
collide along x. The propagation distance plays the role of time, measured in
nonlinear lengths by the effective time tau; the paper scans tau with the
laser power and images the exit plane. What it reports, and what this page
redoes with ``NLSE``: the density and phase at the exit (its Fig. 1B), the
density spectra along and across the forcing (Fig. 1C), the incompressible
kinetic-energy spectrum of one vortex, a dipole and a same-sign pair against
the closed form of Bradley and Anderson (Fig. 3B), that spectrum for the
turbulent fluid (Fig. 3C), and how the vortices group into dipoles and
clusters as tau grows (Fig. 2C).

**The medium is the thesis's, not the paper's Kerr model.** The paper's
printed numbers make a Kerr medium with an averaged loss; sized from them,
the two fluids form a lens-shaped shock and no vortex, even with 10 % noise
on a 4096 x 4096 grid. The thesis of the paper's first author fits the same
cell at the same detuning with a saturable index, n2 = -1.6e-8 m^2/W and
Isat = 3.3 W/cm^2 (`M. Baker-Rasooli, thesis, Sorbonne Universite (2025)
<https://theses.hal.science/tel-05554507>`_, section 2.1.6, Eq. 2.9), and the
loss is not saturated there (section 2.2.7): it goes in the potential, as
``V = i alpha / k0``, since the solver's ``alpha`` saturates with ``Isat``.
Nothing is fitted on this page: the medium is the thesis's fit, the beam and
the forcing the paper's.

**What the realizations randomise is not stated in the paper.** Its spectra
are averages over 20 random realizations; here each one seeds the
instability with 2 % of band-limited complex noise on the input beam,
correlated over 10 um. The vortex number does not depend on that level
between 0.2 % and 5 %, nor on the correlation between 10 and 30 um.

The runs are kept in ``examples/output/`` under a digest of their inputs and
of the package's files: the page runs them again only when one changes.
"""

import time

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import cache_path, cached_run
from NLSE import NLSE
from NLSE.callbacks import track_vortices
from NLSE.vortices import classify_vortices, detect_vortices
from scipy.constants import c, epsilon_0
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0, i1, j0, k0, k1, wofz

matplotlib.style.use("NLSE.lkb")

# %%
# The cell, the beam and the medium
# ---------------------------------
# The cell and the beam are the paper's, the medium the thesis's fit at the
# paper's detuning (-2 GHz), the collision's Mach number the paper's.

WVL = 780e-9  # m, paper Fig. 1 caption
K0 = 2 * np.pi / WVL  # rad/m
L_CELL = 5e-2  # m, paper Fig. 1 caption
WAIST = 0.5e-3  # m, at the cell's entrance, paper appendix A
ALPHA = 78.0  # 1/m, the paper's transmission T = exp(-3.9), appendix C
TRANSMISSION = np.exp(-ALPHA * L_CELL)
N2 = -1.6e-8  # m^2/W, thesis section 2.1.6
I_SAT = 3.3e4  # W/m^2, thesis section 2.1.6
BETA = 1.6  # Mach number of each half against the other, paper Fig. 3C caption
POWER_MAX = 0.5  # W, the laser's maximum, paper appendix B
LINEAR_POWER = 10e-3  # W, the tau = 0 image, paper appendix B
KF_LINEAR = 2 * np.pi * 8e3  # rad/m, the forcing at tau = 0, paper Fig. 1 caption
FOV = 0.6e-3  # m, half the camera's view, paper Fig. 1B ticks
# The paper's 30, 85, 140 and 200; 169 is the model's tau at 500 mW.
TAUS = (30, 85, 140, 169, 200)
REALIZATIONS = 20  # per tau, paper Fig. 1 caption
NOISE = 0.02  # rms of the input's noise over its amplitude, not in the paper
NOISE_CORRELATION = 10e-6  # m, the noise's Gaussian correlation, not in the paper
SEED = 2211  # of the realizations' generators

# What the paper reads off its figures, from its text only.
PAIR_SEPARATION = 90e-6  # m, imprinted pair and dipole, paper Fig. 4 caption
PAIR_RATIO = (2.0, 0.3)  # pair over single, and its spread, paper Fig. 4 caption
CLUSTER_RADIUS_PAPER = 35e-6  # m, mean cluster radius at tau = 200, Fig. 3 caption
XI_BAR_PAPER = 4e-6  # m, the cell-averaged healing length at tau = 200, Fig. 1
CORE_PAPER = 14e-6  # m, the exit healing length at tau = 200, Fig. 3 caption
TAU_DIPOLES = 90  # under it only dipoles, paper section III B
# tau as the input intensity grows without bound, and the bracket of the
# intensity solved for, in Isat (tau = 200 needs 1.8e3 Isat).
TAU_LIMIT = K0 * abs(N2) * I_SAT * L_CELL
TAU_BRACKET = 1e6

# The grids, 4 mm wide: 3 mm leaves 8 % of the power at the edge, 4 mm 0.7 %,
# and 5 mm finds the same vortex number. 1024 points resolve the vortex
# number and the intermediate range; the core's k^-3 needs 2048.
WINDOW = 4e-3  # m
N_PTS = 1024
N_FINE = 2048

# Bradley and Anderson (arXiv:1204.1103): the slope of the vortex's core at
# its centre, Eq. 23, which sets the ansatz's core Eq. 44.
LAMBDA = 0.8249
# The ansatz check: a core of 20 um, two vortices 200 um apart, under a flat
# top of 1.2 mm closing on the grid (exp(-(r/R)^8)), compared over 0.1 to 3
# in k xi.
BA_XI = 20e-6  # m
BA_SEPARATION = 200e-6  # m
FLAT_TOP_RADIUS = 1.2e-3  # m
FLAT_TOP_ORDER = 4  # the exponent of (r/R)^2
BA_BAND = (0.1, 3.0)  # k xi
# The imprinted core of Fig. 3B's vortices: the cell sets its own.
CORE_IMPRINT = 10e-6  # m
# Where Fig. 3B's spectra are read, in rad/m: the core's fit, and the UV
# slope above 1/xi at the exit (9.2e4 rad/m), under the 2048 grid's
# Nyquist wavenumber (1.6e6 rad/m).
CORE_FIT_BAND = (2e4, 6e5)
CORE_FIT_BOUNDS = (2e-6, 80e-6)  # m
UV_BAND = (3e5, 7e5)
# Fig. 3B's pair/single ratio is read between 1/d and 1/xi, and above this
# many inverse exit healing lengths.
RATIO_UV = 2.0

# The spectra: log bins from under the view's 2 pi / 1.2 mm (5.2e3 rad/m) to
# the 1024 grid's Nyquist wavenumber pi / dx (8.0e5 rad/m).
K_EDGES = np.geomspace(3e3, 8e5, 50)  # rad/m
# The view's window before its transforms: a Hann window to the power 1/4,
# flat over most of the view and closing it at the edges.
WINDOW_POWER = 0.25
# Fig. 3C's slopes, printed: the UV in k xi_out; Fig. 1C's anisotropy, from a
# quarter of the forcing to k xi_bar = 1.
UV_SLOPE_BAND = (2.0, 6.0)  # k xi_out
ANISOTROPY_LOW = 0.25  # of kf

# The vortices: a winding counts where |E|^2, averaged over a box of half-side
# two exit healing lengths, is a tenth of the plane's mean or more.
SMOOTHING = 2.0  # exit healing lengths
FLOOR = 0.1
TRACK_EVERY = 100  # steps between two detections along z
CLUSTER_LEAST = 2  # vortices a cluster holds; one alone is a free vortex

# What the page asserts, each beside its measured value (MLX, 1024 and 2048).
FIELD_TOLERANCE = 1e-2  # tau = 0 field against the closed form, of its peak
POWER_TOLERANCE = 1e-3  # P_out / P_in against exp(-alpha L), relative
BA_TOLERANCE = 0.05  # code over closed form, median, for each configuration
UV_SLOPE = (-3.0, 0.1)  # Fig. 3B's k^-3, and how far each slope may lie
DIPOLE_LEAST = 0.8  # the dipole fraction at every tau from 85

# Kept beside this file under a digest of every input of the runs and of
# the NLSE package's files. Raise it when a run stores anew.
CACHE_FORMAT = 1
TO_INTENSITY = 0.5 * c * epsilon_0  # |E|^2 in (V/m)^2 to W/m^2


def mean_tau(peak):
    """Return the effective time of the cell at this input intensity.

    The index is saturable, n2 I / (1 + I / Isat), and the beam's centre
    decays unsaturated, I = I0 exp(-alpha z); the index averaged over the
    cell is the closed form below, and tau = k0 L times it.

    Args:
        peak (float): Input intensity at the beam's centre, W/m^2.

    Returns:
        float: tau, in radians of nonlinear phase.
    """
    ratio = (1 + peak / I_SAT) / (1 + peak * TRANSMISSION / I_SAT)
    return K0 * abs(N2) * I_SAT / ALPHA * np.log(ratio)


def peak_for(tau):
    """Return the input intensity at which the cell's mean tau is tau.

    Args:
        tau (float): Effective time, under k0 |n2| Isat L.

    Returns:
        float: Peak input intensity in W/m^2.
    """
    return brentq(lambda peak: mean_tau(peak) - tau, 0, I_SAT * TAU_BRACKET)


def exit_healing_length(peak):
    """Return 1 / (k0 c_s) at the exit, on the beam's centre.

    Args:
        peak (float): Input intensity at the beam's centre, W/m^2.

    Returns:
        float: The Bogoliubov healing length at the exit, m.
    """
    exit_peak = peak * TRANSMISSION
    sound_squared = abs(N2) * exit_peak / (1 + exit_peak / I_SAT) ** 2
    return 1 / (K0 * np.sqrt(sound_squared))


def scales(tau):
    """Return the run's power, healing lengths and forcing at this tau.

    Args:
        tau (float): Effective time.

    Returns:
        dict: ``power`` (W), ``peak`` (W/m^2), ``xi_bar`` (m, the paper's
        cell-averaged healing length), ``xi_out`` (m, at the exit) and
        ``kf`` (rad/m, the relative wavevector of the two halves).
    """
    peak = peak_for(tau)
    delta_n = tau / (K0 * L_CELL)
    return {
        "power": peak * np.pi * WAIST**2 / 2,
        "peak": peak,
        "xi_bar": 1 / (K0 * np.sqrt(2 * delta_n)),
        "xi_out": exit_healing_length(peak),
        "kf": BETA * K0 * np.sqrt(delta_n),
    }


# %%
# How tau follows the power. The cell-averaged index is closed form, and the
# paper's healing length is built from it, xi_bar = sqrt(L / (2 k0 tau))
# (its appendix C): 4 um at tau = 200, as its Fig. 1 states. The model
# gives tau = 169 at the laser's 500 mW. The saturable index caps tau at
# k0 |n2| Isat L as the intensity grows, and the model reaches the paper's
# tau = 200 only by solving the closed form for the intensity with no limit
# on it: at 2.4 W, five times the experiment's laser.

SCALES = {tau: scales(tau) for tau in TAUS}
print(
    f"T = {TRANSMISSION:.4f}; tau at {POWER_MAX * 1e3:.0f} mW = "
    f"{mean_tau(2 * POWER_MAX / (np.pi * WAIST**2)):.0f}; tau caps at "
    f"{TAU_LIMIT:.1f}"
)
print("  tau   P (mW)  I0 (W/cm^2)  xi_bar (um)  xi_out (um)  kf/2pi (1/mm)")
for tau, s in SCALES.items():
    print(
        f"{tau:5.0f} {s['power'] * 1e3:8.0f} {s['peak'] / 1e4:11.0f} "
        f"{s['xi_bar'] * 1e6:12.1f} {s['xi_out'] * 1e6:12.1f} "
        f"{s['kf'] / (2e3 * np.pi):14.1f}"
    )


def solver(points, power, n2):
    """Return the cell's solver on a grid of this many points a side.

    Args:
        points (int): Points along x and y.
        power (float): Input power in W.
        n2 (float): Nonlinear index in m^2/W; 0 for the linear check.

    Returns:
        NLSE: The cell, its loss in ``V`` (unsaturated).
    """
    return NLSE(
        alpha=0,
        power=power,
        window=WINDOW,
        n2=n2,
        V=1j * ALPHA / K0,
        L=L_CELL,
        NX=points,
        NY=points,
        Isat=I_SAT,
        wvl=WVL,
    )


def roof(simu, kf):
    """Return the input beam, each half moving to the centre at kf / 2.

    Args:
        simu (NLSE): The solver, for its grid.
        kf (float): The two halves' relative wavevector, rad/m.

    Returns:
        np.ndarray: The unit-peak envelope, complex128.
    """
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    return beam * np.exp(-1j * kf / 2 * np.abs(simu.XX))


def smooth_noise(simu, rng):
    """Return complex Gaussian noise of unit rms, correlated over a length.

    Args:
        simu (NLSE): The solver, for its grid.
        rng (np.random.Generator): The realization's generator.

    Returns:
        np.ndarray: The noise on the grid, complex128.
    """
    shape = simu.XX.shape
    white = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    kx, ky = np.meshgrid(simu.Kx, simu.Ky)
    low_pass = np.exp(-(kx**2 + ky**2) * NOISE_CORRELATION**2 / 2)
    noise = np.fft.ifft2(np.fft.fft2(white) * low_pass)
    return noise / np.sqrt(np.mean(np.abs(noise) ** 2))


def realizations(simu, kf):
    """Return the batch of noisy inputs, one per realization.

    Args:
        simu (NLSE): The solver, for its grid.
        kf (float): The two halves' relative wavevector, rad/m.

    Returns:
        np.ndarray: ``(REALIZATIONS, N, N)`` complex64.
    """
    envelope = roof(simu, kf)
    generators = np.random.default_rng(SEED).spawn(REALIZATIONS)
    fields = [envelope * (1 + NOISE * smooth_noise(simu, rng)) for rng in generators]
    return np.array(fields, dtype=np.complex64)


def view_slice(points):
    """Return the slice of either axis inside the camera's view.

    Args:
        points (int): Points along a side of the grid, over WINDOW.

    Returns:
        slice: The points with |x| < FOV, centred.
    """
    half = round(FOV * points / WINDOW)
    return slice(points // 2 - half, points // 2 + half)


def view_window(points):
    """Return the window the view is multiplied by before its transforms.

    Args:
        points (int): Points along a side of the view.

    Returns:
        np.ndarray: Hann window to the power WINDOW_POWER, 2D.
    """
    ramp = np.hanning(points) ** WINDOW_POWER
    return np.outer(ramp, ramp)


def in_view(positions):
    """Return which vortices lie inside the camera's view.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions in m.

    Returns:
        np.ndarray: Boolean mask.
    """
    return np.all(np.abs(positions) < FOV, axis=1)


def counts_in_view(found, members):
    """Return the vortex number in the view of each member, along z.

    Args:
        found (list): ``track_vortices``' records, ``(z, positions, charges,
            planes)``.
        members (int): Members of the batch.

    Returns:
        tuple: The z of each record (m) and the counts, ``(records, members)``.
    """
    z = np.array([record[0] for record in found])
    counts = [
        np.bincount(planes[in_view(positions)], minlength=members)
        for _, positions, _, planes in found
    ]
    return z, np.array(counts)


def weighted_velocity(field, kx, ky):
    """Return sqrt(rho) grad(theta) = Im(conj(psi) grad(psi)) / |psi|.

    Args:
        field (np.ndarray): The field psi, 2D.
        kx (np.ndarray): Wavenumbers along x on the field's FFT grid, rad/m.
        ky (np.ndarray): Wavenumbers along y, rad/m.

    Returns:
        tuple: The two components, spectral gradient, in sqrt(rho) rad/m.
    """
    spectrum = np.fft.fft2(field)
    grad_x = np.fft.ifft2(1j * kx * spectrum)
    grad_y = np.fft.ifft2(1j * ky * spectrum)
    modulus = np.abs(field)
    modulus = np.where(modulus > 0, modulus, 1)
    return (np.conj(field) * grad_x).imag / modulus, (
        np.conj(field) * grad_y
    ).imag / modulus


def kinetic_spectra(field, dx):
    """Return the incompressible and compressible kinetic-energy spectra.

    Bradley and Anderson's Eq. 32 with hbar = m = 1: E(k) = (k / 2) sum_j
    int |F_j(k)|^2 dphi, F_j the unitary transform of sqrt(rho) v_j split by
    Helmholtz in Fourier space, binned on K_EDGES.

    Args:
        field (np.ndarray): psi, sqrt(rho) in units of the density chosen.
        dx (float): Grid step in m.

    Returns:
        tuple: E_inc and E_comp on the bins, in m times that density.
    """
    points = field.shape[0]
    k_axis = 2 * np.pi * np.fft.fftfreq(points, dx)
    kx, ky = np.meshgrid(k_axis, k_axis)
    ux, uy = weighted_velocity(field, kx, ky)
    fx, fy = (np.fft.fft2(u) * dx**2 / (2 * np.pi) for u in (ux, uy))
    k_squared = kx**2 + ky**2
    k_squared[0, 0] = 1
    divergence = (kx * fx + ky * fy) / k_squared
    cx, cy = kx * divergence, ky * divergence
    incompressible = np.abs(fx - cx) ** 2 + np.abs(fy - cy) ** 2
    compressible = np.abs(cx) ** 2 + np.abs(cy) ** 2
    bins = np.digitize(np.sqrt(k_squared).ravel(), K_EDGES)
    cell = (k_axis[1] ** 2) / (2 * np.diff(K_EDGES))
    return tuple(
        np.bincount(bins, energy.ravel(), len(K_EDGES) + 1)[1:-1] * cell
        for energy in (incompressible, compressible)
    )


K_BINS = np.sqrt(K_EDGES[1:] * K_EDGES[:-1])  # rad/m, the bins' centres


def density_cuts(field, dx):
    """Return the density's power spectrum along kx and along ky.

    Args:
        field (np.ndarray): psi in the view, windowed.
        dx (float): Grid step in m.

    Returns:
        tuple: Positive wavenumbers (rad/m), |rho(kx, 0)|^2, |rho(0, ky)|^2.
    """
    points = field.shape[0]
    spectrum = np.abs(np.fft.fft2(np.abs(field) ** 2)) ** 2
    k_axis = 2 * np.pi * np.fft.fftfreq(points, dx)[: points // 2]
    return k_axis, spectrum[0, : points // 2], spectrum[: points // 2, 0]


def filled(energy):
    """Return the spectrum with its empty bins as NaN, for log plots.

    Args:
        energy (np.ndarray): A binned spectrum.

    Returns:
        np.ndarray: The same, NaN where no wavevector fell in the bin.
    """
    return np.where(energy > 0, energy, np.nan)


def power_slope(k, energy, low, high):
    """Return the slope of log E against log k between two wavenumbers.

    Args:
        k (np.ndarray): Wavenumbers.
        energy (np.ndarray): The spectrum on them.
        low (float): Lower end, in k's unit.
        high (float): Upper end.

    Returns:
        float: The least-squares slope over the nonzero points in the range.
    """
    keep = (k > low) & (k < high) & (energy > 0)
    return np.polyfit(np.log(k[keep]), np.log(energy[keep]), 1)[0]


# %%
# tau = 0: the solve against its closed form
# ------------------------------------------
# Without the nonlinearity, the roof-shaped beam diffracts in closed form.
# Each half of the Gaussian is a half-line Gaussian integral through the
# Fresnel kernel, which the Faddeeva function w gives:
# :math:`\int_0^\infty e^{-a t^2 + b t} dt = \frac{1}{2}\sqrt{\pi/a}\,
# w(-ib/(2\sqrt a))`. The field at the exit, in V/m, is the product of that
# x part, the Gaussian's y part, and the loss exp(-alpha L / 2); the power
# that leaves is exp(-alpha L) of the power that enters. This is the paper's
# tau = 0 image, its 10 mW and its forcing of 2 pi x 8 /mm.


def half_line(a, b):
    """Return int_0^inf exp(-a t^2 + b t) dt, for Re(a) > 0.

    Args:
        a (complex): The quadratic coefficient.
        b (np.ndarray): The linear coefficients.

    Returns:
        np.ndarray: The integrals, from the Faddeeva function.
    """
    return 0.5 * np.sqrt(np.pi / a) * wofz(-1j * b / (2 * np.sqrt(a)))


def fresnel_x(x, q):
    """Return the x part of the exit field of exp(-x^2/w^2 - i q |x|).

    Args:
        x (np.ndarray): Positions in m.
        q (float): Each half's wavevector, rad/m.

    Returns:
        np.ndarray: The diffracted profile, complex, unit input peak.
    """
    curvature = K0 / (2 * L_CELL)
    a = 1 / WAIST**2 - 1j * curvature
    kernel = np.sqrt(K0 / (2j * np.pi * L_CELL)) * np.exp(1j * curvature * x**2)
    right = half_line(a, -2j * curvature * x - 1j * q)
    left = half_line(a, 2j * curvature * x - 1j * q)
    return kernel * (right + left)


def fresnel_y(y):
    """Return the y part of the exit field of exp(-y^2/w^2).

    Args:
        y (np.ndarray): Positions in m.

    Returns:
        np.ndarray: The diffracted Gaussian, complex, unit input peak.
    """
    curvature = K0 / (2 * L_CELL)
    a = 1 / WAIST**2 - 1j * curvature
    kernel = np.sqrt(K0 / (2j * np.pi * L_CELL)) * np.sqrt(np.pi / a)
    return kernel * np.exp(1j * curvature * y**2 - curvature**2 * y**2 / a)


def run_linear():
    """Propagate the roof at tau = 0 (n2 = 0), the field in V/m.

    Returns:
        dict: The exit field, the input amplitude and the power ratio.
    """
    simu = solver(N_PTS, LINEAR_POWER, 0.0)
    amplitude = np.sqrt(2 * LINEAR_POWER / (np.pi * WAIST**2) / TO_INTENSITY)
    field = (amplitude * roof(simu, KF_LINEAR)).astype(np.complex64)
    out = simu.to_numpy(simu.out_field(field, L_CELL, verbose=False, normalize=False))
    powers = [np.sum(np.abs(f.astype(np.complex128)) ** 2) for f in (field, out)]
    return {"field": out, "amplitude": amplitude, "ratio": powers[1] / powers[0]}


linear_inputs = (CACHE_FORMAT, N_PTS, WINDOW, WVL, L_CELL, WAIST, ALPHA)
linear = cached_run(
    cache_path("colliding_fluids_linear", (*linear_inputs, LINEAR_POWER, KF_LINEAR)),
    run_linear,
)
x_axis = np.linspace(-WINDOW / 2, WINDOW / 2, N_PTS, endpoint=False)
closed = (
    linear["amplitude"]
    * np.sqrt(TRANSMISSION)
    * np.outer(fresnel_y(x_axis), fresnel_x(x_axis, KF_LINEAR / 2))
)
field_error = np.max(np.abs(linear["field"] - closed)) / np.max(np.abs(closed))
power_error = linear["ratio"] / TRANSMISSION - 1
print(
    f"tau = 0: |E - E_closed| / max|E_closed| = {field_error:.2e}; "
    f"P_out / P_in = {linear['ratio']:.5f} against exp(-alpha L) = "
    f"{TRANSMISSION:.5f} ({power_error:+.1e})"
)
assert field_error < FIELD_TOLERANCE, field_error
assert abs(power_error) < POWER_TOLERANCE, power_error

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
centre = N_PTS // 2
for ax, sim, ref, label in (
    (ax0, linear["field"][centre], closed[centre], "$x$ (mm), $y = 0$"),
    (ax1, linear["field"][:, centre], closed[:, centre], "$y$ (mm), $x = 0$"),
):
    (line,) = ax.plot(x_axis * 1e3, np.abs(sim) ** 2 * TO_INTENSITY / 1e4, label="NLSE")
    ax.plot(
        x_axis * 1e3,
        np.abs(ref) ** 2 * TO_INTENSITY / 1e4,
        "--",
        color=line.get_color(),
        label="Faddeeva closed form",
    )
    ax.set_xlim(-2 * FOV * 1e3, 2 * FOV * 1e3)
    ax.set_xlabel(label)
ax0.set_ylabel(r"exit intensity (W/cm$^2$)")
ax0.legend()
plt.show()

# %%
# The diagnostics against the Bradley-Anderson ansatz
# ---------------------------------------------------
# The spectra on this page are Bradley and Anderson's (`arXiv:1204.1103
# <https://arxiv.org/abs/1204.1103>`_): the density-weighted velocity
# :math:`\sqrt\rho\,\nabla\theta`, split by Helmholtz in Fourier space,
# :math:`E(k) = (k/2)\sum_j\int|F_j(k)|^2 d\phi` (their Eq. 32). Their ansatz
# vortex (Eq. 44), with no propagation, has the closed form
# :math:`E_1(k) = \pi n_0 \xi F_\Lambda(k\xi)` (Eqs. 45, 47, 48), times
# :math:`2(1 \mp J_0(kd))` for a dipole and a same-sign pair (Eqs. 59, 60).
# That is half the :math:`\Omega\xi^3 F_\Lambda` printed as their Eq. 46:
# :math:`|F_x|^2` carries :math:`\sin^2\phi_k`, whose mean over the circle is
# 1/2.


def ansatz(xx, yy, x0, charge, xi):
    """Return Bradley and Anderson's vortex (Eq. 44), unit density far away.

    Args:
        xx (np.ndarray): x on the grid, m.
        yy (np.ndarray): y on the grid, m.
        x0 (float): The core's x, m; it sits on y = 0.
        charge (int): +1 or -1.
        xi (float): Healing length, m.

    Returns:
        np.ndarray: The field, complex.
    """
    x = xx - x0
    radius = np.hypot(x, yy)
    amplitude = radius / np.sqrt(radius**2 + (xi / LAMBDA) ** 2)
    return amplitude * np.exp(1j * charge * np.arctan2(yy, x))


def core_function(kxi):
    """Return F_Lambda(k xi), Bradley and Anderson's Eqs. 47-48.

    Args:
        kxi (np.ndarray): k times the healing length.

    Returns:
        np.ndarray: The core function.
    """
    half = kxi / LAMBDA / 2
    bessel = i1(half) * k0(half) - i0(half) * k1(half)
    return half / 2 * bessel**2 / LAMBDA


def single_vortex_spectrum(k, xi):
    """Return the closed-form spectrum of one ansatz vortex, n0 = 1.

    Args:
        k (np.ndarray): Wavenumbers, rad/m.
        xi (float): Healing length, m.

    Returns:
        np.ndarray: E_1(k) = pi xi F_Lambda(k xi), in m.
    """
    return np.pi * xi * core_function(k * xi)


def configurations(xx, yy, separation, xi):
    """Return one vortex, a dipole and a same-sign pair, with their factors.

    Args:
        xx (np.ndarray): x on the grid, m.
        yy (np.ndarray): y on the grid, m.
        separation (float): The two vortices' distance, m.
        xi (float): The cores' healing length, m.

    Returns:
        dict: Name to (field, factor of the single spectrum at each k).
    """
    left, right = -separation / 2, separation / 2
    return {
        "single": (ansatz(xx, yy, 0, 1, xi), np.ones_like(K_BINS)),
        "dipole": (
            ansatz(xx, yy, left, 1, xi) * ansatz(xx, yy, right, -1, xi),
            2 * (1 - j0(K_BINS * separation)),
        ),
        "pair": (
            ansatz(xx, yy, left, 1, xi) * ansatz(xx, yy, right, 1, xi),
            2 * (1 + j0(K_BINS * separation)),
        ),
    }


fine_axis = np.linspace(-WINDOW / 2, WINDOW / 2, N_FINE, endpoint=False)
fine_xx, fine_yy = np.meshgrid(fine_axis, fine_axis)
flat_top = np.exp(-(((fine_xx**2 + fine_yy**2) / FLAT_TOP_RADIUS**2) ** FLAT_TOP_ORDER))
in_band = (K_BINS * BA_XI > BA_BAND[0]) & (K_BINS * BA_XI < BA_BAND[1])
fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
for name, (psi, factor) in configurations(
    fine_xx, fine_yy, BA_SEPARATION, BA_XI
).items():
    e_inc, e_comp = kinetic_spectra(psi * flat_top, WINDOW / N_FINE)
    model = single_vortex_spectrum(K_BINS, BA_XI) * factor
    ratio = np.median(e_inc[in_band] / model[in_band])
    print(
        f"ansatz {name}: E_code / E_closed over {BA_BAND[0]} < k xi < "
        f"{BA_BAND[1]}: median {ratio:.3f}; E_comp / E_inc "
        f"{e_comp[in_band].sum() / e_inc[in_band].sum():.1e}"
    )
    assert abs(ratio - 1) < BA_TOLERANCE, (name, ratio)
    (line,) = ax.loglog(K_BINS * BA_XI, e_inc / BA_XI, "o", ms=4, label=name)
    ax.loglog(K_BINS * BA_XI, model / BA_XI, color=line.get_color())
ax.axvspan(*BA_BAND, color="gray", alpha=0.1)
ax.set_xlabel(r"$k\xi$")
ax.set_ylabel(r"$E_{inc}(k)/\xi$ (points), closed form (lines)")
ax.legend()
plt.show()

# %%
# One vortex, a dipole and a pair through the cell (Fig. 3B)
# -----------------------------------------------------------
# The paper imprints them on the beam with the modulator, 90 um apart, and
# measures their spectra at the exit: k^-3 in the UV, from the cores, and a
# pair carrying twice the single's energy between 1/d and 1/xi (its Fig. 4,
# 2.0 +- 0.3), tending to 1 inside the cores. Here they cross the cell at
# tau = 169, the model's 500 mW, without forcing or noise, on the finer grid
# the cores need.

FEW_TAU = 169
few = SCALES[FEW_TAU]


def run_few():
    """Propagate one vortex, a dipole and a pair through the cell.

    Returns:
        dict: Each one's E_inc at the exit on K_BINS.
    """
    simu = solver(N_FINE, few["power"], N2)
    beam = roof(simu, 0.0)
    cases = configurations(simu.XX, simu.YY, PAIR_SEPARATION, CORE_IMPRINT)
    names = list(cases)
    fields = np.array([beam * cases[name][0] for name in names], dtype=np.complex64)
    t0 = time.perf_counter()
    out = simu.to_numpy(simu.out_field(fields, L_CELL, verbose=False))
    print(f"three vortex configurations, {N_FINE}^2: {time.perf_counter() - t0:.0f} s")
    amplitude = np.sqrt(few["peak"] / TO_INTENSITY)
    return {
        name: kinetic_spectra(field / amplitude, simu.delta_X)[0]
        for name, field in zip(names, out)
    }


few_inputs = (*linear_inputs, N2, I_SAT, N_FINE, FEW_TAU, PAIR_SEPARATION)
few_runs = cached_run(
    cache_path("colliding_fluids_few", (*few_inputs, CORE_IMPRINT, *K_EDGES)), run_few
)


def core_misfit(log_xi, energy):
    """Return the variance of log(E / E_1) over the fit band.

    Args:
        log_xi (float): log of the trial healing length in m.
        energy (np.ndarray): The measured single-vortex spectrum.

    Returns:
        float: The variance; the amplitude is left free.
    """
    keep = (K_BINS > CORE_FIT_BAND[0]) & (K_BINS < CORE_FIT_BAND[1]) & (energy > 0)
    model = single_vortex_spectrum(K_BINS[keep], np.exp(log_xi))
    return np.var(np.log(energy[keep]) - np.log(model))


core = np.exp(
    minimize_scalar(
        core_misfit,
        bounds=np.log(CORE_FIT_BOUNDS),
        args=(few_runs["single"],),
        method="bounded",
    ).x
)
xi_out = few["xi_out"]
mid = (K_BINS > 1 / PAIR_SEPARATION) & (K_BINS < 1 / xi_out)
uv = K_BINS > RATIO_UV / xi_out
single = few_runs["single"]
pair_over_single = np.divide(
    few_runs["pair"], single, out=np.full_like(single, np.nan), where=single > 0
)
ratios = (np.mean(pair_over_single[mid]), np.mean(pair_over_single[uv]))
print(
    f"tau {FEW_TAU}: xi_out = {xi_out * 1e6:.1f} um; core fitted to E_1: "
    f"{core * 1e6:.1f} um (paper, at tau = 200: {CORE_PAPER * 1e6:.0f} um)"
)
for name in ("single", "dipole", "pair"):
    slope = power_slope(K_BINS, few_runs[name], *UV_BAND)
    print(f"{name}: UV slope {slope:+.2f}")
    assert abs(slope - UV_SLOPE[0]) < UV_SLOPE[1], (name, slope)
print(
    f"pair / single: {ratios[0]:.2f} between 1/d and 1/xi_out (paper "
    f"{PAIR_RATIO[0]} +- {PAIR_RATIO[1]}), {ratios[1]:.2f} above "
    f"{RATIO_UV:.0f}/xi_out (paper: towards 1)"
)
assert abs(ratios[0] - PAIR_RATIO[0]) < PAIR_RATIO[1], ratios

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for name in ("single", "dipole", "pair"):
    ax0.loglog(K_BINS * 1e-6, filled(few_runs[name]), ".-", label=name)
anchor = few_runs["single"][np.searchsorted(K_BINS, UV_BAND[0])]
guide = K_BINS[K_BINS > UV_BAND[0]]
ax0.loglog(
    guide * 1e-6,
    anchor * (guide / UV_BAND[0]) ** UV_SLOPE[0],
    color="gray",
    ls="--",
    label="$k^{-3}$",
)
fit = single_vortex_spectrum(K_BINS, core)
scale = np.exp(np.mean(np.log(few_runs["single"][mid] / fit[mid])))
ax0.loglog(
    K_BINS * 1e-6, fit * scale, color="gray", ls=":", label=r"$E_1$, fitted core"
)
ax0.set_xlabel(r"$k$ (rad/$\mu$m)")
ax0.set_ylabel(r"$E_{inc}(k)$ at the exit")
ax0.legend()
ax1.semilogx(K_BINS * 1e-6, pair_over_single, ".-")
ax1.axhspan(
    PAIR_RATIO[0] - PAIR_RATIO[1],
    PAIR_RATIO[0] + PAIR_RATIO[1],
    color="gray",
    alpha=0.15,
)
for edge in (1 / PAIR_SEPARATION, 1 / xi_out):
    ax1.axvline(edge * 1e-6, color="gray", ls=":")
ax1.set_xlabel(r"$k$ (rad/$\mu$m)")
ax1.set_ylabel("pair / single")
ax1.set_ylim(0, 4)
plt.show()

# %%
# The colliding fluids
# --------------------
# The paper's figure, to read the next ones against: the setup in A, the
# exit's density and phase at four effective times in B, the density spectra
# along the forcing (kx) and across it (ky) in C.
#
# .. figure:: /img/papers/baker_rasooli_2023_turbulence_fig1.png
#    :alt: The setup with the modulator and the rubidium cell; the exit's density and phase at tau = 0, 30, 140 and 200; the density spectra along kx and ky at the same effective times.
#    :width: 100%
#
#    Fig. 1 of Baker-Rasooli et al., `arXiv:2211.08441
#    <https://arxiv.org/abs/2211.08441>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# Twenty realizations at each tau, one batch each. ``track_vortices`` counts
# the vortices in the view every hundred steps on the device; the exit's
# vortices, spectra and one realization's image are kept.


def run_collision(tau):
    """Propagate the realizations at one tau and image the exit.

    Args:
        tau (float): Effective time.

    Returns:
        dict: The view's vortices (positions, charges, members), their number
        along z, the mean spectra and one realization's density and phase.
    """
    s = SCALES[tau]
    simu = solver(N_PTS, s["power"], N2)
    smoothing = SMOOTHING * s["xi_out"]
    found = []
    t0 = time.perf_counter()
    out = simu.out_field(
        realizations(simu, s["kf"]),
        L_CELL,
        verbose=False,
        callback=track_vortices,
        callback_args=(TRACK_EVERY, found, smoothing, FLOOR),
    )
    exit_vortices = detect_vortices(simu, out, smoothing, FLOOR)
    out = simu.to_numpy(out)
    wall = time.perf_counter() - t0
    keep = in_view(exit_vortices.positions)
    z, counts = counts_in_view(found, REALIZATIONS)
    view = view_slice(N_PTS)
    crop = out[:, view, view] / np.sqrt(s["peak"] / TO_INTENSITY)
    windowed = crop * view_window(crop.shape[-1])
    kinetic = np.mean([kinetic_spectra(f, simu.delta_X) for f in windowed], axis=0)
    cuts = [density_cuts(f, simu.delta_X) for f in windowed]
    edges = np.concatenate([out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1]])
    edge = np.max(np.abs(edges)) ** 2 / np.max(np.abs(out) ** 2)
    print(
        f"tau {tau}: {REALIZATIONS} x {N_PTS}^2 in {wall:.0f} s; "
        f"edge / peak intensity {edge:.0e}"
    )
    return {
        "positions": exit_vortices.positions[keep],
        "charges": exit_vortices.charges[keep],
        "members": exit_vortices.planes[keep],
        "z": z,
        "counts": counts,
        "e_inc": kinetic[0],
        "e_comp": kinetic[1],
        "k_cut": cuts[0][0],
        "rho_kx": np.mean([cut[1] for cut in cuts], axis=0),
        "rho_ky": np.mean([cut[2] for cut in cuts], axis=0),
        "rho": (np.abs(crop[0]) ** 2).astype(np.float32),
        "phase": np.angle(crop[0]).astype(np.float32),
    }


collision_inputs = (*few_inputs[:-3], N_PTS, BETA, REALIZATIONS, NOISE, SEED)
collision_inputs += (NOISE_CORRELATION, FOV, WINDOW_POWER, SMOOTHING, FLOOR)
collision_inputs += (TRACK_EVERY, *K_EDGES)
collisions = {
    tau: cached_run(
        cache_path("colliding_fluids", (*collision_inputs, tau)), run_collision, tau
    )
    for tau in TAUS
}

# %%
# The exit at tau = 0 and at the five effective times, one realization, in
# the camera's view and in units of the paper's xi_bar (Fig. 1B). At tau =
# 30 the two fluids meet in a shock; at 85 its fronts break up; from 140 the
# view fills with vortices.

view = view_slice(N_PTS)
linear_view = linear["field"][view, view]
images = [(0, np.abs(linear_view) ** 2, np.angle(linear_view))]
images += [(tau, collisions[tau]["rho"], collisions[tau]["phase"]) for tau in TAUS]
fig, axs = plt.subplots(
    2, len(images), figsize=(2.6 * len(images), 5.2), layout="constrained"
)
for (tau, rho, phase), (top, bottom) in zip(images, axs.T):
    unit = SCALES[tau]["xi_bar"] if tau else 1e-3
    extent = np.array([-FOV, FOV, -FOV, FOV]) / unit
    top.imshow(rho / rho.max(), cmap="gray", origin="lower", extent=extent)
    bottom.imshow(phase, cmap="twilight", origin="lower", extent=extent)
    top.set_title(rf"$\tau = {tau}$")
    bottom.set_xlabel(r"$x/\bar\xi$" if tau else "$x$ (mm)")
axs[0, 0].set_ylabel("$y$ (mm)")
axs[1, 0].set_ylabel("$y$ (mm)")
axs[0, 1].set_ylabel(r"$y/\bar\xi$")
plt.show()

# %%
# The density spectra along the forcing and across it, averaged over the
# realizations (Fig. 1C), against k xi_bar; the gray line is the forcing kf.
# The anisotropy falls from tau = 30 to 140, as in the paper, but grows
# again at 169 and 200, where the paper's two spectra overlap.

fig, axs = plt.subplots(
    1, len(TAUS), figsize=(3.0 * len(TAUS), 3.4), layout="constrained"
)
for ax, tau in zip(axs, TAUS):
    run, s = collisions[tau], SCALES[tau]
    k_cut = run["k_cut"][1:]
    ax.loglog(k_cut * s["xi_bar"], run["rho_kx"][1:], ".-", label=r"$\rho_{k_x}$")
    ax.loglog(k_cut * s["xi_bar"], run["rho_ky"][1:], ".-", label=r"$\rho_{k_y}$")
    ax.axvline(s["kf"] * s["xi_bar"], color="gray", lw=1)
    ax.set_title(rf"$\tau = {tau}$")
    ax.set_xlabel(r"$k_\perp\bar\xi$")
    band = (k_cut > ANISOTROPY_LOW * s["kf"]) & (k_cut < 1 / s["xi_bar"])
    anisotropy = np.mean(np.log(run["rho_kx"][1:][band] / run["rho_ky"][1:][band]))
    print(
        f"tau {tau}: mean ln(rho_kx / rho_ky) from kf/4 to 1/xi_bar {anisotropy:+.2f}"
    )
axs[0].legend()
plt.show()

# %%
# The incompressible spectra of the turbulent fluid (Fig. 3C), averaged over
# the realizations, with the paper's bounds of its intermediate range: the
# inverse mean cluster radius, 1/(35 um), and 1/xi at the exit (14 um at
# tau = 200). The UV falls as k^-2.9 to k^-3.6 on this grid; the paper's
# k^-5/3 in between is not seen in the view (see the last section). Under
# 2 pi / 1.2 mm the view holds too few wavevectors to fill every bin.

fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
for tau in TAUS:
    run, s = collisions[tau], SCALES[tau]
    ax.loglog(K_BINS * 1e-6, filled(run["e_inc"]), ".-", label=rf"$\tau = {tau}$")
    uv_slope = power_slope(K_BINS * s["xi_out"], run["e_inc"], *UV_SLOPE_BAND)
    print(
        f"tau {tau}: UV slope ({UV_SLOPE_BAND[0]:.0f} < k xi_out < "
        f"{UV_SLOPE_BAND[1]:.0f}) {uv_slope:+.2f}; E_inc / E_comp "
        f"{run['e_inc'].sum() / run['e_comp'].sum():.3f}"
    )
for edge in (1 / CLUSTER_RADIUS_PAPER, 1 / CORE_PAPER):
    ax.axvline(edge * 1e-6, color="gray", ls=":")
ax.set_xlabel(r"$k$ (rad/$\mu$m)")
ax.set_ylabel(r"$E_{inc}(k)$ in the view")
ax.legend()
plt.show()

# %%
# Vortex clustering (Fig. 2C)
# ---------------------------
# The exit's vortices in the view, sorted by ``classify_vortices`` with the
# rules of Reeves et al. (`arXiv:1209.5824
# <https://arxiv.org/abs/1209.5824>`_): opposite-sign mutual nearest
# neighbours are dipoles, and same-sign vortices nearer each other than any
# opposite-sign one form clusters. A cluster here holds two vortices or
# more; its radius is its vortices' mean distance to their centroid, averaged
# over the clusters of a realization, then over the realizations that have
# one. The radius is given in um and over the paper's xi_bar, which falls as
# tau grows: the paper's 35 um at tau = 200 is 8.9 xi_bar, both read from its
# text, not its figure. The square is that value.


def cluster_statistics(positions, charges):
    """Return one realization's vortex number, dipole fraction and clusters.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions in m.
        charges (np.ndarray): ``(n,)`` charges.

    Returns:
        tuple: Vortices, fraction in dipoles, clusters of CLUSTER_LEAST or
        more, their mean radius in m (NaN without one).
    """
    sorted_vortices = classify_vortices(positions, charges)
    clusters = [c for c in sorted_vortices.clusters if len(c) >= CLUSTER_LEAST]
    radii = [
        np.mean(np.hypot(*(positions[c] - positions[c].mean(axis=0)).T))
        for c in clusters
    ]
    count = len(charges)
    dipole_fraction = 2 * len(sorted_vortices.dipoles) / count if count else np.nan
    return count, dipole_fraction, len(clusters), np.mean(radii) if radii else np.nan


def tau_statistics(run):
    """Return the means over the realizations of cluster_statistics.

    Args:
        run (dict): One tau's collision run.

    Returns:
        np.ndarray: Vortices, dipole fraction, clusters and radius (m),
        each averaged over the realizations that have it.
    """
    rows = [
        cluster_statistics(
            run["positions"][run["members"] == m], run["charges"][run["members"] == m]
        )
        for m in range(REALIZATIONS)
    ]
    return np.nanmean(np.array(rows, dtype=float), axis=0)


statistics = np.array([tau_statistics(collisions[tau]) for tau in TAUS])
vortex_number, dipole_fraction, cluster_number, radius = statistics.T
xi_bars = np.array([SCALES[tau]["xi_bar"] for tau in TAUS])
for tau, row, xi_bar in zip(TAUS, statistics, xi_bars):
    print(
        f"tau {tau}: {row[0]:.1f} vortices, dipole fraction {row[1]:.2f}, "
        f"{row[2]:.1f} clusters, radius {row[3] * 1e6:.0f} um = "
        f"{row[3] / xi_bar:.1f} xi_bar"
    )
# What the paper's text states and this model shows: more vortices at each
# tau; mostly dipoles from tau = 85, under tau = 90 as at 200; more clusters at
# the two top tau than at any lower one, and more at 200 than at 169.
assert np.all(np.diff(vortex_number) > 0), vortex_number
turbulent = np.array(TAUS) > TAUS[0]
assert np.all(dipole_fraction[turbulent] >= DIPOLE_LEAST), dipole_fraction
assert cluster_number[-1] > cluster_number[-2] > cluster_number[:-2].max(), (
    cluster_number
)

fig, axs = plt.subplots(1, 5, figsize=(17, 3.4), layout="constrained")
panels = (
    (vortex_number, "vortices in the view", None),
    (dipole_fraction, "fraction in dipoles", None),
    (cluster_number, r"clusters $Cl_{nbr}$", None),
    (radius * 1e6, r"cluster radius ($\mu$m)", CLUSTER_RADIUS_PAPER * 1e6),
    (
        radius / xi_bars,
        r"cluster radius / $\bar\xi$",
        CLUSTER_RADIUS_PAPER / XI_BAR_PAPER,
    ),
)
for ax, (values, label, paper) in zip(axs, panels):
    ax.plot(TAUS, values, "o-", label="model")
    if paper is not None:
        ax.plot(TAUS[-1], paper, "s", label="paper, text")
        ax.legend()
    ax.set_ylabel(label)
axs[1].axvline(TAU_DIPOLES, color="gray", ls=":")
for ax in axs:
    ax.set_xlabel(r"$\tau$")
plt.show()

# %%
# The vortex number along the cell, from ``track_vortices``: the
# realizations' mean in the view, every hundred steps. z is in the cell, not
# in tau: each curve ends at its own tau.

fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
for tau in TAUS:
    run = collisions[tau]
    ax.plot(run["z"] * 1e2, run["counts"].mean(axis=1), label=rf"$\tau = {tau}$")
ax.set_xlabel("$z$ (cm)")
ax.set_ylabel("vortices in the view")
ax.legend()
plt.show()

# %%
# What this model does not reproduce
# ----------------------------------
# - **Kolmogorov's k^-5/3.** In this page's design runs, the intermediate
#   range of the spectrum at tau = 169 has a slope near -1.65 on the whole
#   grid, but about -1 in the camera's view, where the paper measures it. The
#   paper finds its range "too narrow to conclude"; this page does not assert
#   it.
# - **Isotropy at the top tau.** The mean of ln(rho_kx / rho_ky) from kf/4
#   to k xi_bar = 1 falls from 4.4 at tau = 30 to 0.1 at 140, then rises to
#   0.6 and 1.2 at 169 and 200; the paper's overlap at all k at tau = 200 is
#   not seen.
# - **The infrared k^+1** of the turbulent spectrum showed only at tau = 85
#   in this page's design runs. The dipole's own k^+1 in Fig. 3B is seen.
# - **Only dipoles under tau = 90.** At tau = 30 the view holds 9 vortices,
#   the shock's own, almost none in dipoles, which the second rule links into
#   about four stray "clusters".
# - **The cluster size growing with tau.** The paper's Cl_size / xi grows
#   with tau. The model's radius falls in um, 98 um at tau = 85 to 28 um at
#   200, and over xi_bar holds near 16 up to tau = 140, then falls to 7 at
#   200, near the paper's 8.9 there. Under 169 it rests on about 2.5 clusters
#   a realization, same-sign vortices 100 um apart or more, which the second
#   rule links whatever their distance; whether the paper counts a
#   realization without a cluster as zero, its text does not say.
# - **The pair's ratio tending to 1** inside the cores, which the paper
#   reports: the model's stays near 2 above 2/xi_out, as the closed form's
#   2(1 + J0(kd)) does.
# - **tau = 200 at the experiment's powers.** The thesis's fit reaches it at
#   2.4 W; the paper does at 500 mW or under.
