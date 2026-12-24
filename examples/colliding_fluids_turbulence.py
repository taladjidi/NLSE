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
printed numbers make a Kerr medium with an averaged loss; sized from them, in
separate runs not on this page, the two fluids form a lens-shaped shock and
no vortex, even with 10 % noise on a 4096 x 4096 grid. The thesis of the
paper's first author fits the same cell at the same detuning with a saturable
index, n2 = -1.6e-8 m^2/W and Isat = 3.3 W/cm^2 (`M. Baker-Rasooli, thesis,
Sorbonne Universite (2025)
<https://theses.hal.science/tel-05554507>`_, section 2.1.6, Eq. 2.9), and the
loss is not saturated there (section 2.2.7): it goes in the potential, as
``V = i alpha / k0``, since the solver's ``alpha`` saturates with ``Isat``.
Nothing is fitted on this page: the medium is the thesis's fit, the beam and
the forcing the paper's.

**What the realizations randomise is not stated in the paper.** Its spectra
are averages over 20 random realizations; here each one seeds the
instability with 2 % of band-limited complex noise on the input beam,
correlated over 10 um. In separate runs not on this page, the vortex number
did not depend on that level between 0.2 % and 5 %, nor on the correlation
between 10 and 30 um.

The runs are kept in ``examples/output/`` under a digest of this page's
source, the backend, the fields' precision and the package's sources: the page
runs them again when any of them changes.
"""

import time

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import OUTPUT_DIR, cache_path, cached_run, files_digest
from NLSE import NLSE
from PhaseUtils.vortices import classify_vortices, detect_vortices
from scipy import special
from scipy.constants import c, epsilon_0
from scipy.optimize import brentq, minimize_scalar

matplotlib.style.use(_figures.STYLE)

# %%
# The cell, the beam and the medium
# ---------------------------------
# The cell and the beam are the paper's, the medium the thesis's fit at the
# paper's detuning (-2 GHz), the collision's Mach number the paper's.

# sphinx-gallery defines no __file__: the page names its own source.
SOURCE = OUTPUT_DIR.parent / "colliding_fluids_turbulence.py"
WVL = 780e-9  # m, paper Fig. 1 caption
K0 = 2 * np.pi / WVL  # rad/m
L_CELL = 5e-2  # m, paper Fig. 1 caption
WAIST = 0.5e-3  # m, at the cell's entrance, paper appendix A
ALPHA = 78.0  # 1/m, the paper's transmission T = exp(-3.9), appendix C
TRANSMISSION = np.exp(-ALPHA * L_CELL)
N2 = -1.6e-8  # m^2/W, thesis section 2.1.6
I_SAT = 3.3e4  # W/m^2, thesis section 2.1.6
# The two halves' relative Mach number on the cell-averaged index, paper
# Fig. 3C caption: kf = BETA k0 sqrt(dn_bar).
BETA = 1.6
POWER_MAX = 0.5  # W, the laser's maximum, paper appendix C
LINEAR_POWER = 10e-3  # W, the tau = 0 image, paper appendix C
KF_LINEAR = 2 * np.pi * 8e3  # rad/m, the forcing at tau = 0, paper Fig. 1 caption
FOV = 0.6e-3  # m, half the camera's view, paper Fig. 1B ticks
# The paper's 30, 85, 140 and 200; 169 is the model's tau at 500 mW.
TAUS = (30, 85, 140, 169, 200)
FEW_TAU = 169  # Fig. 3B's imprinted vortices cross the cell at the model's 500 mW
REALIZATIONS = 20  # per tau, paper Fig. 1 caption
NOISE = 0.02  # rms of the input's noise over its amplitude, not in the paper
NOISE_CORRELATION = 10e-6  # m, the noise's Gaussian correlation, not in the paper
SEED = 2211  # of the realizations' generators

# What the paper reads off its figures, from its text only.
PAIR_SEPARATION = 90e-6  # m, imprinted pair and dipole, paper Fig. 4 caption
PAIR_RATIO = (2.0, 0.3)  # pair over single, and its spread, paper Fig. 4 caption
CLUSTER_RADIUS_PAPER = 35e-6  # m, mean cluster radius at tau = 200, Fig. 3 caption
# m, the exit healing length at tau = 200, Fig. 3 caption, in the paper's
# 1/(k0 sqrt(2 dn(L))) with its Kerr dn(L) (its Eq. C5).
CORE_PAPER = 14e-6
TAU_DIPOLES = 90  # under it only dipoles, paper section III B
# tau as the input intensity grows without bound, and the bracket of the
# intensity solved for, in Isat (tau = 200 needs 184 Isat, 6.1e6 W/m^2).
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
# top of 1.2 mm closing on the grid (exp(-(r/R)^8)), compared bin by bin over
# 0.25 to 3 in k xi: under 0.25, the flat top's finite size moves the single
# vortex's bins by up to 30 %.
BA_XI = 20e-6  # m
BA_SEPARATION = 200e-6  # m
FLAT_TOP_RADIUS = 1.2e-3  # m
FLAT_TOP_ORDER = 4  # the exponent of (r/R)^2
BA_BAND = (0.25, 3.0)  # k xi
# The imprinted core of Fig. 3B's vortices: the cell sets its own.
CORE_IMPRINT = 10e-6  # m
# Where Fig. 3B's spectra are read, in rad/m: the core's fit, and the UV
# slope above 1/xi_out at tau = 169 (9.2e4 rad/m), under the 2048 grid's
# Nyquist wavenumber (1.6e6 rad/m).
CORE_FIT_BAND = (2e4, 6e5)
CORE_FIT_BOUNDS = (2e-6, 80e-6)  # m
UV_BAND = (3e5, 7e5)

# The spectra: log bins from under the view's 2 pi / 1.2 mm (5.2e3 rad/m) to
# the 1024 grid's Nyquist wavenumber pi / dx (8.0e5 rad/m).
K_EDGES = np.geomspace(3e3, 8e5, 50)  # rad/m
# The view's window before its transforms: a Hann window to the power 1/4,
# flat over most of the view and closing it at the edges.
WINDOW_POWER = 0.25
# Fig. 3C's slopes, printed: the UV in k xi_out; the infrared up to the
# paper's 1 / CLUSTER_RADIUS_PAPER, from the view's lowest wavenumber; Fig.
# 1C's anisotropy, from a quarter of the forcing to k xi_bar = 1.
UV_SLOPE_BAND = (2.0, 6.0)  # k xi_out
IR_LOW = np.pi / FOV  # rad/m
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
# rms of ln(code / closed form) over the band's bins, each configuration
BA_TOLERANCE = 0.1
PHASE_TOLERANCE = 0.1  # rad, a uniform field's exit phase against -tau
UV_SLOPE = (-3.0, 0.1)  # Fig. 3B's k^-3, and how far each slope may lie
DIPOLE_LEAST = 0.75  # the dipole fraction at every tau from 85

# The fields' precision on the device; the runs are kept under its name.
DTYPE = np.complex64
UNIFORM_POINTS = 32  # a side of the uniform field's grid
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


def sound_speed(intensity):
    """Return the Bogoliubov sound speed c_s, c_s^2 = I d|dn|/dI.

    Args:
        intensity (float): W/m^2.

    Returns:
        float: c_s, an angle in rad: k0 c_s is a wavenumber.
    """
    return np.sqrt(abs(N2) * intensity) / (1 + intensity / I_SAT)


def scales(tau):
    """Return the run's power, healing lengths and forcing at this tau.

    Args:
        tau (float): Effective time.

    Returns:
        dict: ``power`` (W), ``peak`` (W/m^2), ``xi_bar`` (m, the paper's
        1/(k0 sqrt(2 dn)) on the cell-averaged index), ``xi_exit`` (m, the
        paper's exit length, Eq. C5, c_s^2 for its Kerr dn), ``xi_out`` (m,
        1/(k0 c_s) at the exit), ``kf`` (rad/m, the relative wavevector of
        the two halves) and ``mach_in``, ``mach_out`` (kf / (k0 c_s) at the
        entrance and at the exit).
    """
    peak = peak_for(tau)
    delta_n = tau / (K0 * L_CELL)
    kf = BETA * K0 * np.sqrt(delta_n)
    exit_peak = peak * TRANSMISSION
    return {
        "power": peak * np.pi * WAIST**2 / 2,
        "peak": peak,
        "xi_bar": 1 / (K0 * np.sqrt(2 * delta_n)),
        "xi_exit": 1 / (K0 * np.sqrt(2) * sound_speed(exit_peak)),
        "xi_out": 1 / (K0 * sound_speed(exit_peak)),
        "kf": kf,
        "mach_in": kf / (K0 * sound_speed(peak)),
        "mach_out": kf / (K0 * sound_speed(exit_peak)),
    }


# %%
# How tau follows the power. The cell-averaged index is closed form, and the
# paper's healing length is built from it, xi_bar = sqrt(L / (2 k0 tau))
# (its appendix C): 4 um at tau = 200, as its Fig. 1 states. The model
# gives tau = 169 at the laser's 500 mW. The saturable index caps tau at
# ``k0 |n2| Isat L`` as the intensity grows, and the model reaches the paper's
# tau = 200 only by solving the closed form for the intensity with no limit
# on it, at the power the table prints, beyond the experiment's laser.
#
# Three lengths, each in its convention. xi_bar is the paper's
# 1/(k0 sqrt(2 dn)) on the cell-averaged index; xi_exit is the paper's exit
# length 1/(k0 sqrt(2 dn(L))) (its Eq. C5), which its 14 um at tau = 200 is,
# with c_s^2 for its Kerr dn(L): the two are equal for a Kerr index, and c_s
# sets the saturable index's dispersion; xi_out is 1/(k0 c_s) at the exit,
# the Bogoliubov length, sqrt(2) xi_exit, which sizes the detection's box
# and the UV band.
# Bradley and Anderson's xi is 1/(k0 sqrt(dn)), sqrt(2) times the paper's.
# BETA = 1.6 is on the cell-averaged index, kf = BETA k0 sqrt(dn_bar); the
# local Mach number kf / (k0 c_s) at the entrance and at the exit is printed
# beside it.

SCALES = {tau: scales(tau) for tau in TAUS}
print(
    f"T = {TRANSMISSION:.4f}; tau at {POWER_MAX * 1e3:.0f} mW = "
    f"{mean_tau(2 * POWER_MAX / (np.pi * WAIST**2)):.0f}; tau caps at "
    f"{TAU_LIMIT:.1f}"
)
print(
    "  tau  P (mW)  I0 (W/cm^2)  xi_bar  xi_exit  xi_out (um)  kf/2pi (1/mm)"
    "  Mach in  Mach out"
)
for tau, s in SCALES.items():
    print(
        f"{tau:5.0f} {s['power'] * 1e3:7.0f} {s['peak'] / 1e4:12.0f} "
        f"{s['xi_bar'] * 1e6:7.1f} {s['xi_exit'] * 1e6:8.1f} "
        f"{s['xi_out'] * 1e6:12.1f} {s['kf'] / (2e3 * np.pi):14.1f} "
        f"{s['mach_in']:8.2f} {s['mach_out']:9.2f}"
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


def roof(xx, yy, kf):
    """Return the input beam, each half moving to the centre at kf / 2.

    Args:
        xx (np.ndarray): x on the grid, m.
        yy (np.ndarray): y on the grid, m.
        kf (float): The two halves' relative wavevector, rad/m.

    Returns:
        np.ndarray: The unit-peak envelope, complex128.
    """
    beam = np.exp(-(xx**2 + yy**2) / WAIST**2)
    return beam * np.exp(-1j * kf / 2 * np.abs(xx))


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
        np.ndarray: ``(REALIZATIONS, N, N)``, of DTYPE.
    """
    envelope = roof(simu.XX, simu.YY, kf)
    generators = np.random.default_rng(SEED).spawn(REALIZATIONS)
    fields = [envelope * (1 + NOISE * smooth_noise(simu, rng)) for rng in generators]
    return np.array(fields, dtype=DTYPE)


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


def track_vortices(simu, A, z, i, save_every, found, smoothing, floor):
    """Save the vortices of the field, every save_every steps (callback).

    Appends ``(z, positions, charges, planes)`` to found; planes tells a
    batch's members apart.

    Args:
        simu (NLSE): Simulation object.
        A (Any): The current field.
        z (float): The current propagation distance.
        i (int): Step number.
        save_every (int): Number of propagation steps between each detection.
        found (list): Where each detection is appended.
        smoothing (float): Half the mask box's side in m.
        floor (float): The box's least mean intensity, over the plane's mean.
    """
    if i % save_every == 0:
        width, height = (float(e) for e in simu.window)
        field = simu.to_numpy(A)
        found.append(
            (
                z,
                *detect_vortices(
                    field,
                    smoothing,
                    floor,
                    spacing=(width / simu.NX, height / simu.NY),
                    origin=(-width / 2, -height / 2),
                    periodic=True,
                ),
            )
        )


# The run takes the steps between two records in one launch.
track_vortices.steps_ahead = lambda simu, z, i, every, *_: -i % every + 1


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


def run_context(points):
    """Return what the runs depend on beyond their numbers, for their key.

    Args:
        points (int): Points a side of the run's grid, which can set the
            backend when it is chosen by speed.

    Returns:
        bytes: A digest of this page's source, then the backend's and the
        precision's names.
    """
    backend = solver(points, LINEAR_POWER, 0.0).backend
    names = f"{backend} {np.dtype(DTYPE).name}".encode()
    return files_digest([SOURCE]) + names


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
    return 0.5 * np.sqrt(np.pi / a) * special.wofz(-1j * b / (2 * np.sqrt(a)))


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
    field = (amplitude * roof(simu.XX, simu.YY, KF_LINEAR)).astype(DTYPE)
    out = simu.to_numpy(simu.out_field(field, L_CELL, verbose=False, normalize=False))
    powers = [np.sum(np.abs(f.astype(np.complex128)) ** 2) for f in (field, out)]
    return {"field": out, "amplitude": amplitude, "ratio": powers[1] / powers[0]}


linear = cached_run(
    cache_path("colliding_fluids_linear", (), run_context(N_PTS)), run_linear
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

fig, (ax0, ax1) = plt.subplots(
    1, 2, figsize=(_figures.WIDE_COLUMN, 2.2), sharey=True, layout="constrained"
)
centre = N_PTS // 2
for ax, sim, ref, label in (
    (ax0, linear["field"][centre], closed[centre], "$x$ (mm), $y = 0$"),
    (ax1, linear["field"][:, centre], closed[:, centre], "$y$ (mm), $x = 0$"),
):
    ax.plot(x_axis * 1e3, np.abs(sim) ** 2 * TO_INTENSITY / 1e4, label="NLSE")
    ax.plot(
        x_axis * 1e3,
        np.abs(ref) ** 2 * TO_INTENSITY / 1e4,
        "--",
        color="black",
        label="Faddeeva closed form",
    )
    ax.set_xlim(-2 * FOV * 1e3, 2 * FOV * 1e3)
    ax.set_xlabel(label)
ax0.set_ylabel(r"exit intensity (W/cm$^2$)")
ax0.legend(handlelength=1)
_figures.letter_panels((ax0, ax1))
plt.show()

# %%
# The nonlinear medium against its closed form
# --------------------------------------------
# A uniform field does not diffract: through the cell its intensity falls as
# exp(-alpha z), unsaturated, and its phase is k0 times the index integrated
# over z, which mean_tau gives in closed form: -tau at the exit. On a
# 32-point grid, at each tau's peak intensity.


def run_uniform(tau):
    """Propagate a uniform field at this tau's peak intensity.

    Args:
        tau (float): Effective time.

    Returns:
        tuple: The exit phase plus tau (rad) and I_out / (I0 T) - 1.
    """
    peak = SCALES[tau]["peak"]
    simu = solver(UNIFORM_POINTS, SCALES[tau]["power"], N2)
    field = np.full(simu.XX.shape, np.sqrt(peak / TO_INTENSITY), dtype=DTYPE)
    out = simu.to_numpy(simu.out_field(field, L_CELL, verbose=False, normalize=False))
    intensity = np.mean(np.abs(out) ** 2) * TO_INTENSITY
    return np.angle(np.mean(out) * np.exp(1j * tau)), intensity / (
        peak * TRANSMISSION
    ) - 1


for tau in TAUS:
    phase_error, intensity_error = run_uniform(tau)
    print(
        f"uniform field, tau {tau}: exit phase + tau = {phase_error:+.3f} rad; "
        f"I_out / (I0 T) - 1 = {intensity_error:+.1e}"
    )
    assert abs(phase_error) < PHASE_TOLERANCE, (tau, phase_error)
    assert abs(intensity_error) < POWER_TOLERANCE, (tau, intensity_error)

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
# 1/2. The check is bin by bin, the rms of ln(E_code / E_closed) over the
# band; for the dipole and the pair it also runs with J0's sign swapped,
# 2(1 +- J0), and with J0 dropped, 2, which must fail it.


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
    bessel = special.i1(half) * special.k0(half) - special.i0(half) * special.k1(half)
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
            2 * (1 - special.j0(K_BINS * separation)),
        ),
        "pair": (
            ansatz(xx, yy, left, 1, xi) * ansatz(xx, yy, right, 1, xi),
            2 * (1 + special.j0(K_BINS * separation)),
        ),
    }


def log_misfit(energy, model, band):
    """Return the rms of ln(energy / model) over the bins of ``band``.

    Args:
        energy (np.ndarray): A binned spectrum on K_BINS.
        model (np.ndarray): The closed form on K_BINS.
        band (np.ndarray): Boolean mask of the bins to compare.

    Returns:
        float: The rms of the log ratio, 0 for a perfect match.
    """
    return np.sqrt(np.mean(np.log(energy[band] / model[band]) ** 2))


fine_axis = np.linspace(-WINDOW / 2, WINDOW / 2, N_FINE, endpoint=False)
fine_xx, fine_yy = np.meshgrid(fine_axis, fine_axis)
flat_top = np.exp(-(((fine_xx**2 + fine_yy**2) / FLAT_TOP_RADIUS**2) ** FLAT_TOP_ORDER))
in_band = (K_BINS * BA_XI > BA_BAND[0]) & (K_BINS * BA_XI < BA_BAND[1])
fig, ax = plt.subplots(layout="constrained")
for name, (psi, factor) in configurations(
    fine_xx, fine_yy, BA_SEPARATION, BA_XI
).items():
    e_inc, e_comp = kinetic_spectra(psi * flat_top, WINDOW / N_FINE)
    single = single_vortex_spectrum(K_BINS, BA_XI)
    misfit = log_misfit(e_inc, single * factor, in_band)
    print(
        f"ansatz {name}: rms ln(E_code / E_closed) over the {in_band.sum()} bins "
        f"of {BA_BAND[0]} < k xi < {BA_BAND[1]}: {misfit:.3f}; E_comp / E_inc "
        f"{e_comp[in_band].sum() / e_inc[in_band].sum():.1e}"
    )
    assert misfit < BA_TOLERANCE, (name, misfit)
    if name != "single":
        for label, wrong in (("J0's sign swapped", 4 - factor), ("J0 dropped", 2)):
            wrong_misfit = log_misfit(e_inc, single * wrong, in_band)
            print(f"  against {name} with {label}: {wrong_misfit:.3f}")
            assert wrong_misfit > BA_TOLERANCE, (name, label, wrong_misfit)
    (line,) = ax.loglog(K_BINS * BA_XI, e_inc / BA_XI, "o", ms=3, label=name)
    ax.loglog(
        K_BINS * BA_XI,
        single * factor / BA_XI,
        color=line.get_color(),
        # All the cycle's properties given: it does not advance.
        markeredgecolor=line.get_markeredgecolor(),
        markerfacecolor=line.get_markerfacecolor(),
    )
ax.axvspan(*BA_BAND, color="gray", alpha=0.1)
ax.set_xlabel(r"$k\xi$")
ax.set_ylabel(r"$E_\mathrm{inc}(k)/\xi$ (points), closed form (lines)")
ax.legend()
plt.show()

# %%
# One vortex, a dipole and a pair through the cell (Fig. 3B)
# -----------------------------------------------------------
# The paper imprints them on the beam with the modulator, 90 um apart, and
# measures their spectra at the exit: k^-3 in the UV, from the cores, and a
# pair carrying twice the single's energy between 1/d and 1/xi (its Fig. 4,
# 2.0 +- 0.3), tending to 1 inside the cores; its xi is its exit length,
# xi_exit here. Here they cross the cell at tau = 169, the model's 500 mW,
# without forcing or noise, on the finer grid the cores need. The core
# fitted to E_1 is in Bradley and Anderson's convention, and printed in the
# paper's too.

few = SCALES[FEW_TAU]


def run_few():
    """Propagate one vortex, a dipole and a pair through the cell.

    Returns:
        dict: Each one's E_inc at the exit on K_BINS.
    """
    simu = solver(N_FINE, few["power"], N2)
    beam = roof(simu.XX, simu.YY, 0.0)
    cases = configurations(simu.XX, simu.YY, PAIR_SEPARATION, CORE_IMPRINT)
    names = list(cases)
    fields = np.array([beam * cases[name][0] for name in names], dtype=DTYPE)
    t0 = time.perf_counter()
    out = simu.to_numpy(simu.out_field(fields, L_CELL, verbose=False))
    print(f"three vortex configurations, {N_FINE}^2: {time.perf_counter() - t0:.0f} s")
    amplitude = np.sqrt(few["peak"] / TO_INTENSITY)
    return {
        name: kinetic_spectra(field / amplitude, simu.delta_X)[0]
        for name, field in zip(names, out)
    }


few_runs = cached_run(
    cache_path("colliding_fluids_few", (), run_context(N_FINE)), run_few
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
mid = (K_BINS > 1 / PAIR_SEPARATION) & (K_BINS < 1 / few["xi_exit"])
uv = K_BINS > 1 / few["xi_exit"]
single = few_runs["single"]
pair_over_single = np.divide(
    few_runs["pair"], single, out=np.full_like(single, np.nan), where=single > 0
)
ratios = (np.mean(pair_over_single[mid]), np.mean(pair_over_single[uv]))
print(
    f"tau {FEW_TAU}: core fitted to E_1 {core * 1e6:.1f} um in Bradley and "
    f"Anderson's 1/(k0 sqrt(dn)), {core / np.sqrt(2) * 1e6:.1f} um in the "
    f"paper's 1/(k0 sqrt(2 dn)); xi_exit {few['xi_exit'] * 1e6:.1f} um here, "
    f"{SCALES[200]['xi_exit'] * 1e6:.1f} um at tau = 200, where the paper "
    f"reads {CORE_PAPER * 1e6:.0f} um"
)
for name in ("single", "dipole", "pair"):
    slope = power_slope(K_BINS, few_runs[name], *UV_BAND)
    print(f"{name}: UV slope {slope:+.2f}")
    assert abs(slope - UV_SLOPE[0]) < UV_SLOPE[1], (name, slope)
dipole_ir = power_slope(K_BINS, few_runs["dipole"], IR_LOW, 1 / PAIR_SEPARATION)
print(f"dipole: slope {dipole_ir:+.2f} from pi / FOV to 1/d (closed form: k^+1)")
print(
    f"pair / single: {ratios[0]:.2f} between 1/d and 1/xi_exit (paper "
    f"{PAIR_RATIO[0]} +- {PAIR_RATIO[1]}), {ratios[1]:.2f} above 1/xi_exit "
    "(paper: towards 1)"
)
assert abs(ratios[0] - PAIR_RATIO[0]) < PAIR_RATIO[1], ratios

fig, (ax0, ax1) = plt.subplots(
    1, 2, figsize=(_figures.WIDE_COLUMN, 2.3), layout="constrained"
)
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
ax0.set_xlabel("$k$ (rad/µm)")
ax0.set_ylabel(r"$E_\mathrm{inc}(k)$ at the exit")
ax0.legend()
ax1.semilogx(K_BINS * 1e-6, pair_over_single, ".-")
ax1.axhspan(
    PAIR_RATIO[0] - PAIR_RATIO[1],
    PAIR_RATIO[0] + PAIR_RATIO[1],
    color="gray",
    alpha=0.15,
)
for edge in (1 / PAIR_SEPARATION, 1 / few["xi_exit"]):
    ax1.axvline(edge * 1e-6, color="gray", ls=":")
ax1.set_xlabel("$k$ (rad/µm)")
ax1.set_ylabel("pair / single")
ax1.set_ylim(0, 4)
_figures.letter_panels((ax0, ax1))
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


def view_record(out, peak, dx):
    """Return the view's mean spectra and one realization's image.

    Args:
        out (np.ndarray): The exit fields, ``(REALIZATIONS, N, N)``, V/m.
        peak (float): The input's peak intensity, W/m^2, the fields' unit.
        dx (float): Grid step in m.

    Returns:
        dict: E_inc and E_comp on K_BINS, the density cuts and their
        wavenumbers, and the first realization's density and phase.
    """
    view = view_slice(out.shape[-1])
    crop = out[:, view, view] / np.sqrt(peak / TO_INTENSITY)
    windowed = crop * view_window(crop.shape[-1])
    kinetic = np.mean([kinetic_spectra(f, dx) for f in windowed], axis=0)
    cuts = [density_cuts(f, dx) for f in windowed]
    return {
        "e_inc": kinetic[0],
        "e_comp": kinetic[1],
        "k_cut": cuts[0][0],
        "rho_kx": np.mean([cut[1] for cut in cuts], axis=0),
        "rho_ky": np.mean([cut[2] for cut in cuts], axis=0),
        "rho": (np.abs(crop[0]) ** 2).astype(np.float32),
        "phase": np.angle(crop[0]).astype(np.float32),
    }


def run_collision(tau):
    """Propagate the realizations at one tau and image the exit.

    Args:
        tau (float): Effective time.

    Returns:
        dict: The view's vortices (positions, charges, members), their number
        along z, and view_record's spectra and image.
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
    out = simu.to_numpy(out)
    width, height = (float(e) for e in simu.window)
    exit_vortices = detect_vortices(
        out,
        smoothing,
        FLOOR,
        spacing=(width / simu.NX, height / simu.NY),
        origin=(-width / 2, -height / 2),
        periodic=True,
    )
    wall = time.perf_counter() - t0
    edges = np.concatenate([out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1]])
    edge = np.max(np.abs(edges)) ** 2 / np.max(np.abs(out) ** 2)
    print(
        f"tau {tau}: {REALIZATIONS} x {N_PTS}^2 in {wall:.0f} s; "
        f"edge / peak intensity {edge:.0e}"
    )
    keep = in_view(exit_vortices.positions)
    z, counts = counts_in_view(found, REALIZATIONS)
    return {
        "positions": exit_vortices.positions[keep],
        "charges": exit_vortices.charges[keep],
        "members": exit_vortices.planes[keep],
        "z": z,
        "counts": counts,
        **view_record(out, s["peak"], simu.delta_X),
    }


collision_context = run_context(N_PTS)
collisions = {
    tau: cached_run(
        cache_path("colliding_fluids", (tau,), collision_context), run_collision, tau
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
    2, len(images), figsize=(_figures.TWO_COLUMNS, 2.6), layout="constrained"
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
_figures.letter_panels(axs[:, 0])
plt.show()

# %%
# The density spectra along the forcing and across it, averaged over the
# realizations (Fig. 1C), against k xi_bar; the gray line is the forcing kf.
# The paper's two spectra stay apart up to tau = 140 and overlap at 200. The
# model's anisotropy, printed, is least at 140 and grows again at 169 and
# 200 (see the last section).
#
# The spike in rho_kx at high k, the dashed line, is the grid's, not the
# fluid's: it sits at k0 W / L, W the window's width, at every tau. The
# roof's kink at x = 0 diffracts light at all angles; what leaves at the
# angle W / L crosses the periodic window once over the cell, comes back
# into the view and beats with the beam there. Its printed position follows
# k0 W / L, not kf; in a linear run not on this page, it follows k0 W / L for
# windows from 3.5 to 6 mm.

wrap = K0 * WINDOW / L_CELL
fig, axs = plt.subplots(
    1,
    len(TAUS),
    figsize=(_figures.TWO_COLUMNS, 1.8),
    sharey=True,
    layout="constrained",
)
for ax, tau in zip(axs, TAUS):
    run, s = collisions[tau], SCALES[tau]
    k_cut = run["k_cut"][1:]
    ax.loglog(k_cut * s["xi_bar"], run["rho_kx"][1:], ".-", ms=3, label=r"$\rho_{k_x}$")
    ax.loglog(k_cut * s["xi_bar"], run["rho_ky"][1:], ".-", ms=3, label=r"$\rho_{k_y}$")
    ax.axvline(s["kf"] * s["xi_bar"], color="gray")
    ax.axvline(wrap * s["xi_bar"], color="gray", ls="--")
    ax.set_title(rf"$\tau = {tau}$")
    ax.set_xlabel(r"$k_\perp\bar\xi$")
    band = (k_cut > ANISOTROPY_LOW * s["kf"]) & (k_cut < 1 / s["xi_bar"])
    anisotropy = np.mean(np.log(run["rho_kx"][1:][band] / run["rho_ky"][1:][band]))
    above = k_cut > 2 * s["kf"]
    spike = k_cut[above][np.argmax(run["rho_kx"][1:][above])]
    print(
        f"tau {tau}: mean ln(rho_kx / rho_ky) from kf/4 to 1/xi_bar "
        f"{anisotropy:+.2f}; rho_kx's peak above 2 kf at {spike:.2e} rad/m = "
        f"{spike / s['kf']:.2f} kf = {spike / wrap:.2f} k0 W / L"
    )
axs[0].set_ylabel("density spectrum (arb. units)")
axs[0].legend(handlelength=1)
_figures.letter_panels(axs)
plt.show()

# %%
# The incompressible spectra of the turbulent fluid (Fig. 3C), averaged over
# the realizations, with the paper's bounds of its intermediate range at
# tau = 200 (gray): its inverse mean cluster radius, 1/(35 um), and its
# inverse exit length, 1/(14 um), in its 1/(k0 sqrt(2 dn)). The black line
# is the model's 1/xi_exit at tau = 200, in the same convention. Printed for
# each tau: the slope of the UV, of the intermediate range between those two
# bounds, and of the infrared from the view's lowest wavenumber pi / FOV to
# 1/(35 um). Under 2 pi / 1.2 mm the view holds too few wavevectors to fill
# every bin.

fig, ax = plt.subplots(figsize=(_figures.MIDDLE_COLUMN, 3), layout="constrained")
for tau in TAUS:
    run, s = collisions[tau], SCALES[tau]
    ax.loglog(K_BINS * 1e-6, filled(run["e_inc"]), ".-", label=rf"$\tau = {tau}$")
    uv_slope = power_slope(K_BINS * s["xi_out"], run["e_inc"], *UV_SLOPE_BAND)
    mid_slope = power_slope(
        K_BINS, run["e_inc"], 1 / CLUSTER_RADIUS_PAPER, 1 / CORE_PAPER
    )
    ir_slope = power_slope(K_BINS, run["e_inc"], IR_LOW, 1 / CLUSTER_RADIUS_PAPER)
    print(
        f"tau {tau}: UV slope ({UV_SLOPE_BAND[0]:.0f} < k xi_out < "
        f"{UV_SLOPE_BAND[1]:.0f}) {uv_slope:+.2f}; intermediate (1/35 um to "
        f"1/14 um) {mid_slope:+.2f}; infrared {ir_slope:+.2f}; E_inc / E_comp "
        f"{run['e_inc'].sum() / run['e_comp'].sum():.3f}"
    )
for edge in (1 / CLUSTER_RADIUS_PAPER, 1 / CORE_PAPER):
    ax.axvline(edge * 1e-6, color="gray", ls=":")
ax.axvline(1e-6 / SCALES[200]["xi_exit"], color="black", ls=":")
ax.set_xlabel("$k$ (rad/µm)")
ax.set_ylabel(r"$E_\mathrm{inc}(k)$ in the view")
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
# one. The radius is given in um and over xi_bar, which falls as tau grows.
# The square is the paper's 35 um at tau = 200, read from its text, not its
# figure, over the model's xi_bar at 200 in the second panel.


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
    # members and offsets are flat: cluster c is members[offsets[c]:offsets[c + 1]]
    split = np.split(sorted_vortices.members, sorted_vortices.offsets[1:-1])
    clusters = [c for c in split if len(c) >= CLUSTER_LEAST]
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
# 200 than at 169, and at 169 than at 85 or 140. tau = 30's stray clusters
# are left out (see the last section).
assert np.all(np.diff(vortex_number) > 0), vortex_number
turbulent = np.array(TAUS) > TAUS[0]
assert np.all(dipole_fraction[turbulent] >= DIPOLE_LEAST), dipole_fraction
clusters_at = dict(zip(TAUS, cluster_number))
assert clusters_at[200] > clusters_at[169] > max(clusters_at[85], clusters_at[140]), (
    cluster_number
)

fig, axs = plt.subplots(1, 5, figsize=(_figures.TWO_COLUMNS, 1.8), layout="constrained")
panels = (
    (vortex_number, "vortices", None),
    (dipole_fraction, "dipole fraction", None),
    (cluster_number, r"clusters $\mathrm{Cl}_\mathrm{nbr}$", None),
    (radius * 1e6, "cluster radius (µm)", CLUSTER_RADIUS_PAPER * 1e6),
    (
        radius / xi_bars,
        r"radius / $\bar\xi$",
        CLUSTER_RADIUS_PAPER / SCALES[200]["xi_bar"],
    ),
)
for ax, (values, label, paper) in zip(axs, panels):
    ax.plot(TAUS, values, "o-", label="model")
    if paper is not None:
        ax.plot(TAUS[-1], paper, "s", label="paper, text")
        ax.legend(handlelength=1)
    ax.set_ylabel(label)
axs[1].axvline(TAU_DIPOLES, color="gray", ls=":")
for ax in axs:
    ax.set_xlabel(r"$\tau$")
_figures.letter_panels(axs)
plt.show()

# %%
# The vortex number along the cell, from ``track_vortices``: the
# realizations' mean in the view, every hundred steps. z is in the cell, not
# in tau: each curve ends at its own tau. At tau = 200 the count comes and
# goes before z = 1.5 cm. In a separate run not on this page, those are
# dipoles at ``|y|`` near 0.45 mm on the collision line x = 0, where it meets the
# beam's dim top and bottom; they appear without the input's noise too, and
# the density there passes the detection's floor: windings of the field,
# born at the shock's two ends, not an artefact of the count.

fig, ax = plt.subplots(layout="constrained")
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
# - **Kolmogorov's k^-5/3.** In the camera's view, where the paper measures
#   it, the intermediate range's slopes printed with Fig. 3C are not -5/3. In
#   separate runs not on this page, at tau = 169, an intermediate range read
#   over the whole grid had a slope near -1.65. The paper finds its range "too
#   narrow to conclude"; this page does not assert it.
# - **When the spectra become isotropic.** The paper's rho_kx and rho_ky stay
#   apart up to tau = 140 and overlap at all k at 200. The model's are
#   nearest at tau = 140 and part again at 169 and 200, by the printed mean
#   of ln(rho_kx / rho_ky): isotropic earlier than the paper, and less so at
#   the top tau.
# - **The infrared k^+1** of the turbulent spectrum: the infrared slopes
#   printed with Fig. 3C are not +1 at every tau.
# - **Only dipoles under tau = 90.** At tau = 30 the view holds the shock's
#   own few vortices, almost none in dipoles (both printed), which the second
#   rule links into stray "clusters".
# - **The cluster size growing with tau.** The paper's Cl_size / xi grows
#   with tau. The model's printed radius falls in um from tau = 85 to 200,
#   and over xi_bar has no steady trend up to tau = 169, then falls at 200 to
#   near the paper's value there, the square. Under 169 it rests on a few clusters a
#   realization, same-sign vortices as far apart as the printed radii, which
#   the second rule links whatever their distance; whether the paper counts a
#   realization without a cluster as zero, its text does not say.
# - **The pair's ratio tending to 1** inside the cores, which the paper
#   reports: the model's, printed above 1/xi_exit, stays near the closed
#   form's 2(1 + J0(kd)), which tends to 2.
# - **tau = 200 at the experiment's powers.** The thesis's fit reaches it at
#   the power the table prints; the paper does at 500 mW or under.
