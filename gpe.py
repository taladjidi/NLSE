r"""
Breathers in a two-dimensional Bose gas: a triangle and a disk
==============================================================

A two-dimensional condensate held in a triangular box, then released into a
harmonic trap, comes back to its starting shape after half a trap period
:math:`T`: a **breather**, found by `Saint-Jalm et al.
<https://arxiv.org/abs/1903.04528>`_, Phys. Rev. X **9**, 021035 (2019).
Halfway there it is a triangle again, larger and upside down, and in between it
focuses into a dense star. A disk comes back too, after :math:`2T`, nearly so
every :math:`2T/7` on the way. Squares, pentagons and hexagons do not.

``GPE`` integrates :math:`i\hbar\,\partial_t\psi = -\frac{\hbar^2}{2m}\nabla^2\psi
+ \hbar V\psi + \hbar g|\psi|^2\psi` in SI units, with :math:`|\psi|^2` a
density in atoms/m², and the potential and the interaction as energies over
:math:`\hbar`: :math:`V` in rad/s, :math:`g` in rad m²/s. The paper's
:math:`\hbar^2\tilde g/m` interaction is :math:`g = \hbar\tilde g/m`.

The triangle is the cloud of the paper's Fig. 2: side 40.2 µm, 39 000 atoms,
a 19.7 Hz trap, at :math:`\tilde g N = 4000`, the top of the range its Fig. 3
explores (the paper gives no :math:`\tilde g N` for its breathers). The disk is
the one of its Fig. 5(c), read off the figure: radius 19.5 µm, 39 atoms/µm².
The paper started it with as much trap energy as interaction energy
(:math:`|\Delta E| \ll E_{\rm tot}`, Sec. V), which in the same trap sets
:math:`\tilde g = 0.140`, within the paper's :math:`\tilde g \le 0.16`. Both
have a healing length :math:`\xi = 1/\sqrt{\tilde g n}` of 0.42 µm, a
hundredth of their size: the Thomas-Fermi regime the breathers need. The
box's ground state is approximated by the uniform filling with each wall
smoothed over :math:`\xi`.

**What the camera sees.** The paper measures images, not wave functions:
each a mean over several realisations (5 to 10 for Fig. 2; Fig. 5 does not
say, 5 here), compared through :math:`p[n_1, n_2, 1] = (n_1|n_2)/\|n_1\|\|n_2\|`
with :math:`(n_1|n_2) = \int n_1 n_2\,d^2r`. Each realisation here starts from
a thermal field: the gas was at :math:`T/T_c < 0.3` (Sec. II), and this page
takes :math:`T = 0.3\,T_c`, with :math:`T_c` where the phase-space density
reaches :math:`\ln(380/\tilde g)` (`Prokof'ev, Ruebenacker and Svistunov
<https://doi.org/10.1103/PhysRevLett.87.270402>`_): 71 nK for the triangle,
52 nK for the disk. Each Bogoliubov mode of the uniform gas holds its
Bose-Einstein energy, in the density and the phase of the field (`Mora and
Castin <https://doi.org/10.1103/PhysRevA.67.053615>`_). The half quantum per
mode of the truncated Wigner method is left out: with more modes than atoms it
is not valid (`Sinatra, Lobo and Castin
<https://doi.org/10.1088/0953-4075/35/17/301>`_). Each image is then binned to
Fig. 5's 1.15 µm pixel and counted as Poisson draws, at the count per atom
that, with the thermal noise, leaves an image at Fig. 5's density as noisy as
its own at t = 0: 12 % rms per pixel at 41 atoms/µm². The triangle here is
Fig. 2's, denser than Fig. 5's, and its images are a little less noisy.

Kept simple: the same thermal shots are followed through the run, where each
measured point is a new set of clouds; the images are not shifted to find the
best :math:`p`, the clouds stay centred; and the camera's noise where there
are no atoms is left out. The counts drawn follow the backend's rounding: the
noisy numbers quoted below are the CPU run's, and move by a few 0.001 on another
backend.

Two checks run on the noiseless member of each batch. The 2D gas in a harmonic
trap has an SO(2,1) symmetry that makes :math:`\langle r^2\rangle` oscillate at
exactly :math:`2\omega`, whatever the shape: starting at rest,
:math:`\langle r^2\rangle(t) = E/m\omega^2 + (\langle r^2\rangle_0 -
E/m\omega^2)\cos 2\omega t`, with :math:`E` the energy per atom. And the
wave function comes back: :math:`|\langle\psi(0)|\psi(t)\rangle|/N` at
:math:`T/2` for the triangle, which the paper computes up to 0.9953 on its
finest grid (Fig. 7a), and at :math:`2T` for the disk, up to 0.9986 (Fig. 7b).
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from matplotlib.animation import FuncAnimation
from NLSE import GPE, Splitting
from scipy.constants import Boltzmann, atomic_mass, hbar

matplotlib.style.use(_figures.STYLE)

PRECISION_COMPLEX = np.complex64

# --- the paper's clouds (arXiv:1903.04528) ----------------------------------
SIDE = 40.2e-6  # m, side of the triangle, Fig. 2 caption
N_ATOMS = 3.9e4  # atoms in that triangle, Fig. 2 caption
OMEGA = 2 * np.pi * 19.7  # rad/s, the trap of Fig. 2 (omega_2), taken for the disk too
G_TILDE_N = 4000  # dimensionless, top of the range of Fig. 3
G_TILDE = G_TILDE_N / N_ATOMS  # dimensionless 2D coupling, sqrt(8 pi) a_s / l_z
MASS = 87 * atomic_mass  # kg, 87Rb to 0.1 %, GPE's default
# The disk of Fig. 5(c) at t = 0, read off the figure: its half-maximum area is
# 1200 um^2, and its colour bar gives 39 atoms/um^2 on average over that area.
DISK_RADIUS = 19.5e-6  # m
DISK_DENSITY = 39e12  # atoms/m^2
PERIOD = 2 * np.pi / OMEGA  # s, the trap period T
TRIANGLE_RUN = PERIOD  # s: the triangle comes back at T/2 (Sec. V), twice
DISK_RUN = 2 * PERIOD  # s: the disk comes back at 2T (Sec. V)

# --- the experiment's noise --------------------------------------------------
# Sec. II: "T/T_c < 0.3", T_c the BKT temperature; the bound itself is taken.
T_OVER_TC = 0.3
# Critical phase-space density ln(XI_BKT / g~): Prokof'ev, Ruebenacker and
# Svistunov, https://doi.org/10.1103/PhysRevLett.87.270402.
XI_BKT = 380
# Fig. 5's pixel in the atom plane, from the vector cells of its PDF (arXiv
# source, Fig5_v8.pdf): cells of 2.000 pt, a 10 um scale bar of 17.398 pt.
PIXEL = 1.1496e-6  # m
CELLS_PER_PIXEL = 6  # grid cells along each side of a pixel
IMAGE_PIXELS = 56  # pixels along each side of the frame; Fig. 5's are 53 x 57
# Noise of Fig. 5's t = 0 images, from the same cells: inside the cloud, about a
# quadratic fit, 11.8 % rms at 40.1 atoms/um^2 (triangle), 12.0 % at 41.5 (disk).
IMAGE_NOISE = 0.119
NOISE_DENSITY = 41e12  # atoms/m^2
# The part of it the thermal field of this page already gives, after the mean
# over the shots and the binning: the disk's, drawn before the run, so the same
# on every backend.
THERMAL_NOISE = 0.055
# Poisson counts give the rest, in quadrature, at this many counts per atom,
# summed over the shots.
COUNTS_PER_ATOM = 1 / ((IMAGE_NOISE**2 - THERMAL_NOISE**2) * NOISE_DENSITY * PIXEL**2)
# rms fraction allowed between a t = 0 image and IMAGE_NOISE: the disk is at 39
# atoms/um^2 and the triangle at 56, not 41, and their edges are inside the mask.
NOISE_TOLERANCE = 0.015
THERMAL_TOLERANCE = 0.002  # rms fraction, the disk's thermal noise to THERMAL_NOISE
# Realisations averaged in each image: Fig. 2 caption, "5 to 10" (Fig. 5 does
# not say); the lower end.
N_SHOTS = 5
SEED = 2019  # any fixed integer: the docs build draws the same noise each time

# --- the grid ---------------------------------------------------------------
# A pixel of CELLS_PER_PIXEL cells, and room for the inverted triangle at T/4.
# xi is 2.2 cells.
N_PTS = 512
WINDOW = N_PTS * PIXEL / CELLS_PER_PIXEL  # m
# One step for both shapes: the triangle is sampled every T/192, so that T/4 and
# T/2 fall on a sample (0.08 T does not: the nearest is 0.078 T), the disk every
# T/56, for 2T/7, T and 2T.
TIME_STEP = PERIOD / 5376  # s, under the split-step limit the solver derives
TRIANGLE_STEPS_PER_SAMPLE = 28
DISK_STEPS_PER_SAMPLE = 96
FRAME_STRIDE = 2  # one noisy image of the triangle in the animation every two samples
# Fig. 5's points are about 0.05 T apart (read off the figure): one noisy image
# every T/24 for the triangle, every T/28 for the disk, strides that keep the
# returns on a point.
TRIANGLE_POINT_STRIDE = 8
DISK_POINT_STRIDE = 2
# Fig. 5's snapshots, in units of T, and the top of its colour bars in atoms/um^2.
TRIANGLE_STILLS = (0, 0.08, 1 / 4, 1 / 2)
DISK_STILLS = (0, 2 / 7, 1, 2)
TRIANGLE_TOP = 60
DISK_TOP = 70
TRIANGLE_RETURNS = 1 / 2  # T, the dashed lines of Fig. 5(b)
DISK_RETURNS = 2 / 7  # T, the dashed lines of Fig. 5(d)
# The colormap of the paper's measured densities (Fig. 5), matched to its colour
# bar to 3/255 rms.
DENSITY_CMAP = "Blues"
# The animation's inset in axes fractions (x, y, width, height): the top right
# corner, which neither triangle reaches, its labels clear of the apex at T/4.
INSET_BOX = (0.68, 0.81, 0.28, 0.17)
P_RANGE = (0, 1.05)  # the inset's y axis: p is 1 at most
FIG5_SIZE = (_figures.TWO_COLUMNS, 4)  # in, the four images over the curve
CHECKS_SIZE = (_figures.WIDE_COLUMN, 2.4)  # in, the two checks side by side
FILM_SIZE = (_figures.ONE_COLUMN, 2.85)  # in, the animation
CHECK_POINT_SIZE = 3  # pt, the sampled <r^2>
RETURN_LINE_WIDTH = 0.8  # pt, the dashed lines at the returns
INSET_LABEL_PAD = -5  # pt, the labels sit between the tick labels 0 and 1
FILM_INTERVAL = 80  # ms between two frames of the animation
PER_UM2 = 1e-12  # atoms/m^2 to atoms/um^2
UM = 1e6  # m to um
NK = 1e9  # K to nK
# The run against the SO(2,1) closed form, as a fraction of <r^2>(0), and the
# overlaps at the returns. The paper's best are 0.9953 (triangle, Fig. 7a) and
# 0.9986 (disk, Fig. 7b), at 1024 points; this page reads 0.9944 and 1.0000 on
# MLX, 0.9942 and 0.9994 on the CPU.
R2_TOLERANCE = 1e-3
TRIANGLE_OVERLAP_FLOOR = 0.99
DISK_OVERLAP_FLOOR = 0.995
# One thermal shot against its own start, at the return: lumps of 13 % rms that
# differ between the two images cost 1 / (1 + 0.13^2) = 0.983, and the disk's
# longer run a little more; less a margin.
SHOT_FLOOR = 0.95

AREA = np.sqrt(3) / 4 * SIDE**2  # m^2
DENSITY = N_ATOMS / AREA  # atoms/m^2, the triangle's uniform filling
XI = 1 / np.sqrt(G_TILDE * DENSITY)  # m, the paper's healing length (Sec. V)
DISK_ATOMS = DISK_DENSITY * np.pi * DISK_RADIUS**2
# Sec. V: the disk starts with as much trap energy as interaction energy,
# m omega^2 R^2 / 4 = hbar^2 g~ n / 2m per atom, which sets its g~.
DISK_G_TILDE = (MASS * OMEGA * DISK_RADIUS / hbar) ** 2 / (2 * DISK_DENSITY)
DISK_XI = 1 / np.sqrt(DISK_G_TILDE * DISK_DENSITY)  # m
CELL = (WINDOW / N_PTS) ** 2  # m^2
# The keys of p in the order printed: noiseless, detection noise, both noises,
# one thermal shot against its own start.
P_KEYS = ("noiseless", "detection", "noisy", "shot")
CROP = (N_PTS - IMAGE_PIXELS * CELLS_PER_PIXEL) // 2  # cells outside the camera
IMAGE_HALF = IMAGE_PIXELS * PIXEL * UM / 2  # um, half the camera frame's width


def make_solver(g_tilde, atoms):
    """Return a GPE on the page's grid, in the page's trap.

    GPE turns the phase at -(V + g|psi|^2) (GPE_PHASE_SIGN in
    NLSE/solvers/gpe.py), so V = +m omega^2 r^2 / 2 hbar confines; <r^2> at
    2 omega below confirms it.

    Args:
        g_tilde (float): The paper's dimensionless coupling.
        atoms (float): Atom number.

    Returns:
        GPE: The solver, with g = hbar g~ / m in rad m^2/s.
    """
    sim = GPE(
        gamma=0,
        N=atoms,
        window=WINDOW,
        g=hbar * g_tilde / MASS,
        V=None,
        m=MASS,
        NX=N_PTS,
        NY=N_PTS,
    )
    sim.V = (0.5 * MASS * OMEGA**2 * (sim.XX**2 + sim.YY**2) / hbar).astype(np.float32)
    return sim


def wall(distance, xi):
    """Return the filling a distance inside a wall: a Fermi step of width xi.

    A hard wall's tanh(d / xi) has a kink at the wall that feeds atoms faster
    than the trap holds at the window's edge: the triangle's overlap came back
    to 0.984 rather than 0.994, and <r^2> 0.5 % of its swing off.

    Args:
        distance (np.ndarray): Distance inside the wall in m, negative outside.
        xi (float): Healing length in m.

    Returns:
        np.ndarray: The filling, 0 to 1.
    """
    return (1 + np.tanh(distance / xi)) / 2


def normalised(field, atoms):
    """Return the field, or each field of a batch, holding the atoms given.

    Args:
        field (np.ndarray): Field in sqrt(atoms)/m, the grid on the last axes.
        atoms (float): Atom number.

    Returns:
        np.ndarray: The field, complex64.
    """
    held = np.sum(np.abs(field) ** 2, axis=(-2, -1), keepdims=True) * CELL
    return (field * np.sqrt(atoms / held)).astype(PRECISION_COMPLEX)


def triangle_state(xx, yy):
    """Return the uniform triangle, pointing down as in the paper.

    Args:
        xx (np.ndarray): x coordinates in m.
        yy (np.ndarray): y coordinates in m.

    Returns:
        np.ndarray: The field in sqrt(atoms)/m, complex64.
    """
    inradius = SIDE / (2 * np.sqrt(3))
    field = np.ones_like(xx)
    for normal in np.deg2rad((90, 210, 330)):
        field = field * wall(inradius - xx * np.cos(normal) - yy * np.sin(normal), XI)
    return normalised(field, N_ATOMS)


def disk_state(xx, yy):
    """Return the uniform disk.

    Args:
        xx (np.ndarray): x coordinates in m.
        yy (np.ndarray): y coordinates in m.

    Returns:
        np.ndarray: The field in sqrt(atoms)/m, complex64.
    """
    field = wall(DISK_RADIUS - np.hypot(xx, yy), DISK_XI)
    return normalised(field, DISK_ATOMS)


def critical_temperature(density, g_tilde):
    """Return the BKT temperature in K, where n lambda^2 = ln(XI_BKT / g~).

    Args:
        density (float): Density in atoms/m^2.
        g_tilde (float): The paper's dimensionless coupling.

    Returns:
        float: T_c in K.
    """
    return 2 * np.pi * hbar**2 * density / (MASS * Boltzmann * np.log(XI_BKT / g_tilde))


def bogoliubov_amplitudes(k2, density, g_tilde, temperature):
    """Return the thermal phase and density amplitudes of each plane wave.

    Each Bogoliubov mode holds its Bose-Einstein energy Theta = E / (exp(E/kT) - 1),
    shared between phase and density as equipartition does: <|theta_k|^2> =
    A Theta / (2 n eps) and <|dn_k|^2> = 2 A n Theta / (eps + 2 mu), A the area.

    Args:
        k2 (np.ndarray): Squared wavenumbers in 1/m^2, numpy's FFT order.
        density (float): Density of the uniform cloud in atoms/m^2.
        g_tilde (float): The paper's dimensionless coupling.
        temperature (float): Temperature in K.

    Returns:
        tuple[np.ndarray, np.ndarray]: Phase (rad m) and density (atoms/m)
            filters for white noise of variance 1 / cell area; 0 at k = 0.
    """
    free = hbar**2 * k2 / (2 * MASS)  # J
    mu = hbar**2 * g_tilde * density / MASS  # J
    mode = np.sqrt(free * (free + 2 * mu))  # J
    with np.errstate(divide="ignore", invalid="ignore"):
        energy = mode / np.expm1(mode / (Boltzmann * temperature))
        phase = np.sqrt(energy / (2 * density * free))
        fluctuation = np.sqrt(2 * density * energy / (free + 2 * mu))
    phase[0, 0] = fluctuation[0, 0] = 0  # the global phase and the atom number
    return phase, fluctuation


def thermal_fields(psi_0, density, amplitudes, count, rng):
    """Return thermal realisations of a uniform cloud, its shape kept.

    psi_0 sqrt(1 + dn / n) exp(i theta), with dn and theta drawn from the
    Bogoliubov amplitudes (Mora and Castin's density-phase picture), and
    normalised to the atoms of psi_0.

    Args:
        psi_0 (np.ndarray): The cloud's ground state in sqrt(atoms)/m.
        density (float): Its uniform density in atoms/m^2.
        amplitudes (tuple): Phase and density filters, ``bogoliubov_amplitudes``.
        count (int): Realisations to draw.
        rng (np.random.Generator): The page's generator.

    Returns:
        np.ndarray: The fields, shape (count, NY, NX), complex64.
    """
    white = rng.standard_normal((2, count, *psi_0.shape)) / np.sqrt(CELL)
    phase, fluctuation = (
        np.fft.ifft2(np.fft.fft2(noise) * amplitude).real
        for noise, amplitude in zip(white, amplitudes)
    )
    field = psi_0 * np.sqrt(np.maximum(1 + fluctuation / density, 0))
    atoms = np.sum(np.abs(psi_0) ** 2) * CELL
    return normalised(field * np.exp(1j * phase), atoms)


def atoms_per_pixel(density):
    """Return the atoms in each camera pixel, the grid's edge cells left out.

    Args:
        density (np.ndarray): Density in atoms/m^2, the grid on the last axes.

    Returns:
        np.ndarray: Atoms per pixel, (..., IMAGE_PIXELS, IMAGE_PIXELS).
    """
    framed = density[..., CROP : N_PTS - CROP, CROP : N_PTS - CROP] * CELL
    shape = (*density.shape[:-2], IMAGE_PIXELS, CELLS_PER_PIXEL)
    return framed.reshape(*shape, IMAGE_PIXELS, CELLS_PER_PIXEL).sum(axis=(-3, -1))


def camera_images(atoms, fraction, rng):
    """Return images averaged over shots, the imaged atoms Poisson-drawn.

    Args:
        atoms (np.ndarray): Atoms per pixel, shots on axis -3.
        fraction (float): The imaged fraction of the atoms.
        rng (np.random.Generator): The page's generator.

    Returns:
        np.ndarray: Measured densities in atoms/m^2, averaged over the shots.
    """
    counted = rng.poisson(fraction * atoms) / (fraction * PIXEL**2)
    return counted.mean(axis=-3)


def scalar_product(n_1, n_2):
    """Return the paper's p[n1, n2, 1] = (n1|n2) / ||n1|| ||n2|| over the last axes."""
    inner = np.sum(n_1 * n_2, axis=(-2, -1))
    norms = np.sqrt(np.sum(n_1**2, axis=(-2, -1)) * np.sum(n_2**2, axis=(-2, -1)))
    return inner / norms


def energy_per_atom(sim, psi):
    """Return the energy per atom over hbar, in rad/s.

    Args:
        sim (GPE): The solver, for its wavenumbers, its trap and its g.
        psi (np.ndarray): The field in sqrt(atoms)/m.

    Returns:
        float: Kinetic, trap and interaction energy per atom, over hbar.
    """
    density = np.abs(psi) ** 2
    atoms = np.sum(density)
    spectrum = np.abs(np.fft.fft2(psi)) ** 2
    kinetic = hbar / (2 * MASS) * np.sum((sim.Kxx**2 + sim.Kyy**2) * spectrum)
    kinetic = kinetic / np.sum(spectrum)
    trap = np.sum(sim.V * density) / atoms
    interaction = sim.g / 2 * np.sum(density**2) / atoms
    return kinetic + trap + interaction


def mean_r2(rr2, density):
    """Return <r^2> in m^2 for a density on the grid of the squared radii rr2."""
    return np.sum(rr2 * density) / np.sum(density)


def overlap(psi_0, psi):
    """Return |<psi_0|psi>| / N, 1 for the same state up to a phase."""
    return np.abs(np.vdot(psi_0, psi)) / np.sum(np.abs(psi_0) ** 2)


def r2_closed_form(t, r2_0, energy):
    """Return <r^2>(t) in m^2 of a cloud starting at rest, from SO(2,1).

    Args:
        t (np.ndarray): Times in s.
        r2_0 (float): <r^2> at t = 0, in m^2.
        energy (float): Energy per atom over hbar, rad/s.

    Returns:
        np.ndarray: <r^2> at each time, in m^2.
    """
    r2_mean = hbar * energy / (MASS * OMEGA**2)
    return r2_mean + (r2_0 - r2_mean) * np.cos(2 * OMEGA * t)


def take_sample(rr2, psi, t, psi_0, samples):
    """Store the noiseless member's <r^2> and overlap, and every member's pixels.

    Args:
        rr2 (np.ndarray): Squared radii of the grid in m^2.
        psi (np.ndarray): The batch at time t; member 0 is noiseless.
        t (float): Time in s.
        psi_0 (np.ndarray): The noiseless initial field, for the overlap.
        samples (dict): Lists of times, <r^2>, overlaps and pixels.
    """
    density = np.abs(psi) ** 2
    samples["t"].append(t)
    samples["r2"].append(mean_r2(rr2, density[0]))
    samples["overlap"].append(overlap(psi_0, psi[0]))
    samples["pixels"].append(atoms_per_pixel(density).astype(np.float32))


def record(sim, A, t, i, rr2, psi_0, steps_per_sample, samples):
    """Take a sample every steps_per_sample steps (``take_sample``).

    Args:
        sim (GPE): The solver.
        A (Any): The batch on the backend, at time t.
        t (float): Time in s, ``(i + 1) * TIME_STEP``.
        i (int): Steps taken before the one that just ended.
        rr2 (np.ndarray): Squared radii of the grid in m^2.
        psi_0 (np.ndarray): The noiseless initial field.
        steps_per_sample (int): Steps between samples.
        samples (dict): What ``take_sample`` fills.
    """
    if (i + 1) % steps_per_sample:
        return
    take_sample(rr2, sim.to_numpy(A), t, psi_0, samples)


# The run takes the steps between two samples in one launch.
record.steps_ahead = lambda sim, t, i, rr2, psi_0, every, _: every - i % every


def run(sim, fields, run_time, steps_per_sample):
    """Run a batch and return its samples as arrays, t = 0 included.

    Args:
        sim (GPE): The solver.
        fields (np.ndarray): The batch, member 0 noiseless.
        run_time (float): Duration in s.
        steps_per_sample (int): Steps between samples.

    Returns:
        dict: Times (s), <r^2> (m^2), overlaps and atoms per pixel (sample,
            member, pixel, pixel).
    """
    rr2 = sim.XX**2 + sim.YY**2
    samples = {"t": [], "r2": [], "overlap": [], "pixels": []}
    take_sample(rr2, fields, 0.0, fields[0], samples)
    sim.out_field(
        fields,
        run_time,
        delta_z=TIME_STEP,
        splitting=Splitting.STRANG,
        normalize=False,
        verbose=False,
        callback=record,
        callback_args=(rr2, fields[0], steps_per_sample, samples),
    )
    return {key: np.array(value) for key, value in samples.items()}


def initial_batch(sim, psi_0, density, temperature, rng):
    """Return the run's batch, psi_0 then N_SHOTS thermal shots, and N_SHOTS more.

    Args:
        sim (GPE): The solver, for its wavenumbers.
        psi_0 (np.ndarray): The cloud's ground state in sqrt(atoms)/m.
        density (float): Its uniform density in atoms/m^2.
        temperature (float): Temperature in K.
        rng (np.random.Generator): The page's generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: The batch to run, (1 + N_SHOTS, NY, NX),
            and the shots of the reference image at t = 0, (N_SHOTS, NY, NX).
    """
    g_tilde = sim.g * MASS / hbar
    k2 = sim.Kxx**2 + sim.Kyy**2
    amplitudes = bogoliubov_amplitudes(k2, density, g_tilde, temperature)
    shots = thermal_fields(psi_0, density, amplitudes, 2 * N_SHOTS, rng)
    return np.concatenate((psi_0[None], shots[:N_SHOTS])), shots[N_SHOTS:]


def measured_products(pixels, reference, rng):
    """Return the noisy images, and p[n(0), n(t), 1] as Fig. 5 measures it.

    Args:
        pixels (np.ndarray): Atoms per pixel, (sample, member, pixel, pixel),
            member 0 noiseless.
        reference (np.ndarray): Atoms per pixel of the reference shots at t = 0.
        rng (np.random.Generator): The page's generator.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The images (atoms/m^2), and
            p at each sample: both noises, then the detection noise alone.
    """
    shot = COUNTS_PER_ATOM / N_SHOTS
    start = camera_images(reference, shot, rng)
    images = camera_images(pixels[:, 1:], shot, rng)
    clean = camera_images(pixels[:, :1], COUNTS_PER_ATOM, rng)
    return images, scalar_product(start, images), scalar_product(clean[0], clean)


def pixel_noise(image, atoms):
    """Return the rms of an image about the noiseless one, relative, in the cloud.

    Args:
        image (np.ndarray): Noisy image in atoms/m^2.
        atoms (np.ndarray): Noiseless atoms per pixel.

    Returns:
        float: rms deviation over the mean, where the cloud is over half its top.
    """
    clean = atoms / PIXEL**2
    inside = clean > clean.max() / 2
    return np.std((image - clean)[inside]) / np.mean(clean[inside])


def draw_image(ax, image, top):
    """Draw a camera image as Fig. 5 does, and return it.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        image (np.ndarray): Noisy image in atoms/m^2.
        top (float): Top of the colour bar, atoms/um^2.

    Returns:
        matplotlib.image.AxesImage: The image, in atoms/um^2.
    """
    return ax.imshow(
        image * PER_UM2,
        origin="lower",
        extent=(-IMAGE_HALF, IMAGE_HALF, -IMAGE_HALF, IMAGE_HALF),
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=top,
    )


def draw_like_fig5(images, times, products, stills, returns, stride, top):
    """Draw four images over p[n(0), n(t), 1] against time, as Fig. 5 does.

    Args:
        images (np.ndarray): Noisy images in atoms/m^2, one per sample.
        times (np.ndarray): Sample times in s.
        products (tuple): p of the noisy images, of the noiseless densities, and
            of one thermal shot against its own start.
        stills (tuple): Times of the four images, in T.
        returns (float): Spacing of the dashed lines, in T.
        stride (int): Samples between the noisy points drawn.
        top (float): Top of the colour bar, atoms/um^2.
    """
    noisy, noiseless, shot = products
    fig, axes = plt.subplots(2, len(stills), figsize=FIG5_SIZE, layout="constrained")
    for ax in axes[1]:
        ax.remove()
    curve = fig.add_subplot(axes[1, 0].get_subplotspec().get_gridspec()[1, :])
    for ax, still in zip(axes[0], stills):
        sample = round(still * PERIOD / (times[1] - times[0]))
        image = draw_image(ax, images[sample], top)
        ax.set(title=rf"$t/T = {times[sample] / PERIOD:.2f}$", xticks=[], yticks=[])
    fig.colorbar(image, ax=axes[0], label=r"$n$ (µm$^{-2}$)")
    for line in np.arange(round(times[-1] / PERIOD / returns) + 1) * returns:
        curve.axvline(line, color="gray", ls="--", lw=RETURN_LINE_WIDTH)
    curve.plot(
        times[::stride] / PERIOD,
        noisy[::stride],
        "o",
        label="noisy images",
    )
    curve.plot(times / PERIOD, noiseless, "-", label="noiseless")
    curve.plot(times / PERIOD, shot, "-", label="one thermal shot, no camera")
    curve.set(xlabel=r"$t/T$", ylabel=r"$p[n(0), n(t), 1]$")
    # above the panel, clear of the dashed lines
    curve.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=len(products),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )
    _figures.letter_panels((*axes[0], curve))


def at_time(times, values, fraction):
    """Return the value sampled nearest to a fraction of the period T."""
    return values[np.argmin(np.abs(times - fraction * PERIOD))]


def breather(sim, psi_0, density, temperature, timing, rng):
    """Run one shape, noiseless and noisy, and return what the page shows.

    Args:
        sim (GPE): The shape's solver.
        psi_0 (np.ndarray): Its ground state in sqrt(atoms)/m.
        density (float): Its uniform density in atoms/m^2.
        temperature (float): Its temperature in K.
        timing (tuple): Run time in s, steps per sample.
        rng (np.random.Generator): The page's generator.

    Returns:
        dict: ``run``'s samples, the closed form of <r^2> ("theory"), the
            noisy images, and p of the noiseless densities ("noiseless"), of
            the noisy images ("noisy") and with the detection noise alone,
            the rms noise of the t = 0 image with the counts ("noise"), without
            ("thermal"), and of one shot ("lumps"), and p of one thermal shot
            against its own start ("shot").
    """
    batch, reference = initial_batch(sim, psi_0, density, temperature, rng)
    shape = run(sim, batch, *timing)
    assert np.isclose(shape["t"][-1], timing[0]), "the samples miss the run's end"
    energy = energy_per_atom(sim, psi_0)
    shape["theory"] = r2_closed_form(shape["t"], shape["r2"][0], energy)
    shape["noiseless"] = scalar_product(shape["pixels"][0, 0], shape["pixels"][:, 0])
    reference = atoms_per_pixel(np.abs(reference) ** 2)
    shape["images"], shape["noisy"], shape["detection"] = measured_products(
        shape["pixels"], reference, rng
    )
    clean = shape["pixels"][0, 0]
    shots = shape["pixels"][0, 1:] / PIXEL**2
    shape["noise"] = pixel_noise(shape["images"][0], clean)
    shape["thermal"] = pixel_noise(shots.mean(axis=0), clean)
    shape["lumps"] = pixel_noise(shots[0], clean)
    shape["shot"] = scalar_product(shape["pixels"][0, 1], shape["pixels"][:, 1])
    return shape


def report(name, shape, returned_at, floor, fractions):
    """Print and assert a shape's checks, and print p at the paper's times.

    Args:
        name (str): The shape.
        shape (dict): What ``breather`` returns.
        returned_at (float): When the wave function comes back, in T.
        floor (float): The overlap it must come back to at least.
        fractions (tuple): Times to print p at, in T.
    """
    deviation = np.max(np.abs(shape["r2"] - shape["theory"])) / shape["r2"][0]
    returned = at_time(shape["t"], shape["overlap"], returned_at)
    print(
        f"{name}: <r^2> swings by {np.ptp(shape['theory']) / shape['r2'][0]:.1%} "
        f"of its start, max |run - closed form| = {deviation:.1e} of it; "
        f"|<psi(0)|psi({returned_at:g} T)>| / N = {returned:.4f}"
    )
    print(
        f"  t = 0: thermal noise {shape['thermal']:.1%} rms per pixel "
        f"({shape['lumps']:.1%} in one shot), {shape['noise']:.1%} with the counts "
        f"(Fig. 5: {IMAGE_NOISE:.1%}); two noisy images p = {shape['noisy'][0]:.3f}"
    )
    for fraction in fractions:
        values = [at_time(shape["t"], shape[key], fraction) for key in P_KEYS]
        print(
            f"  t = {fraction:.3f} T: p = {values[0]:.3f} noiseless, "
            f"{values[1]:.3f} detection noise, {values[2]:.3f} both noises, "
            f"{values[3]:.3f} one thermal shot; "
            f"overlap {at_time(shape['t'], shape['overlap'], fraction):.3f}"
        )
    assert deviation < R2_TOLERANCE, deviation
    assert returned > floor, returned


def show(frame, artists, film):
    """Draw one noisy image, and p[n(0), n(t), 1] up to its time.

    Args:
        frame (int): Index of the frame.
        artists (tuple): The image, the trace of p and its head, the axes.
        film (tuple): The noisy images (atoms/m^2), and the sampled times in T
            and p of the noisy images, FRAME_STRIDE samples to an image.
    """
    picture, trace, head, ax = artists
    frames, times, products = film
    last = frame * FRAME_STRIDE
    picture.set_data(frames[frame] * PER_UM2)
    trace.set_data(times[: last + 1], products[: last + 1])
    head.set_data(times[last : last + 1], products[last : last + 1])
    ax.set_title(rf"$t = {times[last]:.3f}\,T$")
    return picture, trace, head


triangle_rng, disk_rng = np.random.default_rng(SEED).spawn(2)
triangle_sim = make_solver(G_TILDE, N_ATOMS)
disk_sim = make_solver(DISK_G_TILDE, DISK_ATOMS)
triangle_t = T_OVER_TC * critical_temperature(DENSITY, G_TILDE)
disk_t = T_OVER_TC * critical_temperature(DISK_DENSITY, DISK_G_TILDE)
print(f"xi = {XI * UM:.2f} um (triangle), {DISK_XI * UM:.2f} um (disk)")
print(f"T = {triangle_t * NK:.0f} nK (triangle), {disk_t * NK:.0f} nK (disk)")
print(f"disk: {DISK_ATOMS:.3g} atoms, g~ = {DISK_G_TILDE:.3f}")
print(f"{COUNTS_PER_ATOM:.2f} counts per atom over {N_SHOTS} shots")
triangle = breather(
    triangle_sim,
    triangle_state(triangle_sim.XX, triangle_sim.YY),
    DENSITY,
    triangle_t,
    (TRIANGLE_RUN, TRIANGLE_STEPS_PER_SAMPLE),
    triangle_rng,
)
disk = breather(
    disk_sim,
    disk_state(disk_sim.XX, disk_sim.YY),
    DISK_DENSITY,
    disk_t,
    (DISK_RUN, DISK_STEPS_PER_SAMPLE),
    disk_rng,
)
report("triangle", triangle, 1 / 2, TRIANGLE_OVERLAP_FLOOR, (1 / 4, 1 / 2, 1))
report("disk", disk, 2, DISK_OVERLAP_FLOOR, (2 / 7, 1, 2))
assert abs(disk["thermal"] - THERMAL_NOISE) < THERMAL_TOLERANCE, disk["thermal"]
for shape, returned_at in ((triangle, 1 / 2), (disk, 2)):
    assert abs(shape["noise"] - IMAGE_NOISE) < NOISE_TOLERANCE, shape["noise"]
    back = at_time(shape["t"], shape["shot"], returned_at)
    assert back > SHOT_FLOOR, back

# %%
# The measured breathers
# ----------------------
# The paper's measurement: four images of the triangle (a) and of the disk
# (c), and under each :math:`p[n(0), n(t), 1]` against time (b, d), its first
# point set to 1.
#
# .. figure:: /img/papers/saint_jalm_2019_fig5.png
#    :alt: Four measured densities of the triangle and of the disk, and under each the scalar product of the measured density with the initial one against time.
#    :width: 100%
#
#    Fig. 5 of Saint-Jalm et al., `Phys. Rev. X 9, 021035 (2019)
#    <https://doi.org/10.1103/PhysRevX.9.021035>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# The same from the runs: noisy images at Fig. 5(a)'s times, and :math:`p`
# between a noisy image at :math:`t = 0` and one at :math:`t`, from other
# realisations, as two measurements are (the paper's first point is an image
# against itself). Two noisy images of the same cloud give 0.987, where the
# paper finds 0.98 to 0.99 (Sec. III). The noise takes the return at
# :math:`T/2` from 0.999 to 0.987, and to 0.979 at :math:`T`, where the paper
# measures 0.96 to 0.97: the trap's anisotropy, up to 2 % (Sec. II), and the
# atoms lost along the way (Fig. 1) are not in the model. At :math:`T/4`, the
# inverted triangle gives 0.69 where the paper measures 0.75: its triangle is
# not the one of Fig. 2.
#
# The shape comes back through thermal noise too. The third curve follows one
# thermal shot, with no camera, against its own start: its density has lumps
# of 13 % rms per pixel, in no symmetric pattern, and it returns to 0.984 at
# :math:`T/2`. That is what lumps of that size cost when they differ between
# the two images, :math:`1/(1 + 0.127^2)` = 0.984: the triangle comes back, its
# lumps do not.

draw_like_fig5(
    triangle["images"],
    triangle["t"],
    (triangle["noisy"], triangle["noiseless"], triangle["shot"]),
    TRIANGLE_STILLS,
    TRIANGLE_RETURNS,
    TRIANGLE_POINT_STRIDE,
    TRIANGLE_TOP,
)
plt.show()

# %%
# The disk, at Fig. 5(c)'s times, over :math:`2T`. It nearly comes back every
# :math:`2T/7`, fully at :math:`2T`: 0.964 with the noise, where the paper
# measures 0.97. At :math:`T` it focuses into a denser centre, and
# :math:`p` falls to 0.86, below the 0.91 measured there. One thermal shot
# comes back to 0.971 at :math:`2T`, a little under the 0.98 its lumps alone
# would leave.

draw_like_fig5(
    disk["images"],
    disk["t"],
    (disk["noisy"], disk["noiseless"], disk["shot"]),
    DISK_STILLS,
    DISK_RETURNS,
    DISK_POINT_STRIDE,
    DISK_TOP,
)
plt.show()

# %%
# The two checks
# --------------
# (a), :math:`\langle r^2\rangle` of the noiseless runs against the SO(2,1)
# closed form, drawn from the initial state's energy alone: the disk, started
# with as much trap energy as interaction energy, hardly breathes. (b), the
# overlap of the wave function with the initial one, which comes back part way
# at :math:`T/4` for the inverted triangle (about 0.66 in the paper's Fig. 6b
# too), and nearly all the way at :math:`T/2` and :math:`T`; the disk's comes
# back at :math:`2T`.

fig, (left, right) = plt.subplots(1, 2, figsize=CHECKS_SIZE, layout="constrained")
for name, shape in (("triangle", triangle), ("disk", disk)):
    left.plot(
        shape["t"] / PERIOD, shape["r2"] * UM**2, "o", ms=CHECK_POINT_SIZE, label=name
    )
    right.plot(shape["t"] / PERIOD, shape["overlap"], "-", label=name)
for shape, label in ((triangle, "closed form"), (disk, None)):
    left.plot(
        shape["t"] / PERIOD, shape["theory"] * UM**2, "-", color="#333333", label=label
    )
left.set(xlabel=r"$t/T$", ylabel=r"$\langle r^2\rangle$ (µm$^2$)")
left.legend()
right.set(xlabel=r"$t/T$", ylabel=r"$|\langle\psi(0)|\psi(t)\rangle|/N$")
_figures.letter_panels((left, right))
plt.show()

# %%
# One period
# ----------
# The triangle as the camera sees it: the noisy images of the stills above, one
# every :math:`T/96`, on their colour scale, which the brightest pixels of the
# focus overflow (the line below prints the peak). In the inset,
# :math:`p[n(0), n(t), 1]` between the noisy image at :math:`t = 0` and the one
# at :math:`t`, the quantity of Fig. 5(b), drawn as the run goes at every
# sample, twice as often as the film shows an image, over the same :math:`p`
# of the noiseless densities in gray. The two are at most 0.023 apart: the
# camera's noise costs the returns the little that the curve above shows. The
# film starts again at :math:`T`.

times = triangle["t"] / PERIOD
frames = triangle["images"][::FRAME_STRIDE]
# The last image of the film is the last sample, at T.
assert (len(times) - 1) % FRAME_STRIDE == 0
print(
    f"film: {len(frames)} images, the brightest pixel at "
    f"{frames.max() * PER_UM2:.0f} per um^2 on a scale that stops at "
    f"{TRIANGLE_TOP}; largest gap between the noisy and the noiseless p "
    f"{np.max(np.abs(triangle['noiseless'] - triangle['noisy'])):.3f}"
)
fig, ax = plt.subplots(figsize=FILM_SIZE, layout="constrained")
picture = draw_image(ax, frames[0], TRIANGLE_TOP)
ax.set(xlabel=r"$x$ (µm)", ylabel=r"$y$ (µm)")
fig.colorbar(picture, ax=ax, label=r"$n$ (µm$^{-2}$)")
inset = ax.inset_axes(INSET_BOX)
inset.plot(times, triangle["noiseless"], "-", color="gray")
inset.set_prop_cycle(None)
(trace,) = inset.plot([], [], "-")
inset.set_prop_cycle(None)
(head,) = inset.plot([], [], "o")
inset.set(
    xlim=(0, TRIANGLE_RUN / PERIOD),
    xticks=(0, 1),
    ylim=P_RANGE,
    yticks=(0, 1),
)
inset.set_xlabel(r"$t/T$", labelpad=INSET_LABEL_PAD)
inset.set_ylabel(r"$p$", labelpad=INSET_LABEL_PAD)
inset.tick_params(labelsize="small")


# Bound at module level: sphinx-gallery embeds the Animation it finds there.
anim = FuncAnimation(
    fig,
    show,
    frames=len(frames),
    fargs=((picture, trace, head, ax), (frames, times, triangle["noisy"])),
    interval=FILM_INTERVAL,
    blit=False,
)
plt.show()
