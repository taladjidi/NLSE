r"""
A triangular breather in a Bose-Einstein condensate
===================================================

A two-dimensional condensate held in a triangular box, then released into a
harmonic trap, comes back to its starting shape after half a trap period: a
**breather**, found by `Saint-Jalm et al. <https://arxiv.org/abs/1903.04528>`_,
Phys. Rev. X **9**, 021035 (2019). Halfway there it is a triangle again, larger
and upside down, and in between it focuses into a dense star. Squares,
pentagons and hexagons do not come back; triangles do, and the paper shows it
on ⁸⁷Rb atoms and on the Gross-Pitaevskii equation alike.

``GPE`` integrates :math:`i\hbar\,\partial_t\psi = -\frac{\hbar^2}{2m}\nabla^2\psi
+ \hbar V\psi + \hbar g|\psi|^2\psi` in SI units, with :math:`|\psi|^2` a
density in atoms/m², and the potential and the interaction as energies over
:math:`\hbar`: :math:`V` in rad/s, :math:`g` in rad m²/s. The paper's
:math:`\hbar^2\tilde g/m` interaction is :math:`g = \hbar\tilde g/m`.

The cloud is the paper's: the triangle of side 40.2 µm holding
:math:`3.9\times10^4` atoms, released into the 19.7 Hz trap of its Fig. 2, at
:math:`\tilde g N = 4000`, the top of the range its Fig. 3 explores (the paper
gives no :math:`\tilde g N` for its breather runs). That puts the healing
length :math:`\xi = 1/\sqrt{\tilde g n}` at a hundredth of the side: the
Thomas-Fermi regime the breather needs. The box's ground state, which the
paper prepares by imaginary time, is approximated by the uniform filling with
each wall smoothed over :math:`\xi`.

Two checks run along. The 2D gas in a harmonic trap has an SO(2,1) symmetry
that makes :math:`\langle r^2\rangle` oscillate at exactly :math:`2\omega`,
whatever the shape: starting at rest, :math:`\langle r^2\rangle(t) =
E/m\omega^2 + (\langle r^2\rangle_0 - E/m\omega^2)\cos 2\omega t`, with
:math:`E` the energy per atom, a closed form the run is drawn against. The
breather itself is the overlap :math:`|\langle\psi(0)|\psi(T/2)\rangle|/N`,
which the paper computes at 0.98 to 0.995 depending on its grid (Fig. 7a).
The run covers one period, so the triangle comes back twice. The paper finds
one other shape that comes back, a disk, after :math:`2T` rather than
:math:`T/2`: four times this run, and not run here.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from NLSE import GPE, Splitting
from scipy.constants import atomic_mass, hbar

PRECISION_COMPLEX = np.complex64

# --- the paper's cloud (arXiv:1903.04528) -----------------------------------
SIDE = 40.2e-6  # m, side of the triangle, Fig. 2 caption
N_ATOMS = 3.9e4  # atoms in that triangle, Fig. 2 caption
OMEGA = 2 * np.pi * 19.7  # rad/s, the trap of Fig. 2 (omega_2)
G_TILDE_N = 4000  # dimensionless, top of the range of Fig. 3
G_TILDE = G_TILDE_N / N_ATOMS  # dimensionless 2D coupling, sqrt(8 pi) a_s / l_z
MASS = 87 * atomic_mass  # kg, 87Rb to 0.1 %, GPE's default
G = hbar * G_TILDE / MASS  # rad m^2/s: the paper's hbar^2 g~ / m over hbar
PERIOD = 2 * np.pi / OMEGA  # s, the trap period T
RETURN_TIME = PERIOD / 2  # s, when the triangle comes back (Sec. V)
N_RETURNS = 2  # returns the run covers: one trap period
RUN_TIME = N_RETURNS * RETURN_TIME  # s

# --- the grid ---------------------------------------------------------------
# Wide enough for the inverted triangle at T/4, which is larger than the
# initial one here (the cloud starts with more interaction than trap energy).
# xi is 2.1 cells; 1024 points move the overlap by 4e-4.
WINDOW = 100e-6  # m
N_PTS = 512
# Samples of <r^2> and of the overlap over each half period, and the stride of
# the density frames among them: 96 samples put T/8 and T/4 on a sample.
N_SAMPLES = 96
FRAME_STRIDE = 2
# 4.7 us, under the 5.3 us split-step accuracy limit the solver derives here:
# a longer step would be cut, and the samples would fall off T/8 and T/4.
STEPS_PER_SAMPLE = 56
TIME_STEP = RETURN_TIME / (N_SAMPLES * STEPS_PER_SAMPLE)  # s
# The paper's snapshots, Fig. 6(a), in units of T.
STILL_TIMES = (0, 1 / 8, 1 / 4, 1 / 2)
# The colormap of the paper's measured densities (Fig. 5), matched to its colour
# bar to 3/255 rms.
DENSITY_CMAP = "Blues"
# The colour of the overlap curves, the dark end of DENSITY_CMAP.
OVERLAP_COLOUR = "#08519c"
# The animation's inset in axes fractions (x, y, width, height): the top right
# corner, which neither triangle reaches.
INSET_BOX = (0.64, 0.79, 0.34, 0.18)
OVERLAP_RANGE = (0, 1.05)  # the inset's y axis: the overlap is 1 at most
# um, half the width shown: the cloud stays within 30 um of the centre.
VIEW = 35
PER_UM2 = 1e-12  # atoms/m^2 to atoms/um^2
UM = 1e6  # m to um

AREA = np.sqrt(3) / 4 * SIDE**2  # m^2
DENSITY = N_ATOMS / AREA  # atoms/m^2, the uniform filling
XI = 1 / np.sqrt(G_TILDE * DENSITY)  # m, the paper's healing length (Sec. V)

simu = GPE(gamma=0, N=N_ATOMS, window=WINDOW, g=G, V=None, m=MASS, NX=N_PTS, NY=N_PTS)
RR2 = simu.XX**2 + simu.YY**2
# GPE turns the phase at -(V + g|psi|^2) (GPE_PHASE_SIGN in NLSE/solvers/gpe.py),
# so V = +m omega^2 r^2 / 2 hbar confines; <r^2> at 2 omega below confirms it.
simu.V = (0.5 * MASS * OMEGA**2 * RR2 / hbar).astype(np.float32)
CELL = simu.delta_X * simu.delta_Y  # m^2

print(f"g~ = {G_TILDE:.3f}, g = {G:.3e} rad m^2/s, n = {DENSITY * PER_UM2:.1f} /um^2")
print(f"xi = {XI * UM:.2f} um = side / {SIDE / XI:.0f} = {XI / simu.delta_X:.1f} cells")
print(
    f"T = {RUN_TIME * 1e3:.2f} ms in {N_RETURNS * N_SAMPLES * STEPS_PER_SAMPLE} steps"
)


def triangle_state(xx, yy):
    """Return the uniform triangle, its walls smoothed over xi, normalised to N.

    Each wall is a Fermi step of width xi, not a hard wall's tanh(d / xi): that
    one's kink at the wall feeds atoms faster than the trap holds at the
    window's edge, which left the overlap at 0.984 rather than 0.994 and <r^2>
    0.5 % of its swing off the closed form. The triangle points down, as in the
    paper.

    Args:
        xx (np.ndarray): x coordinates in m.
        yy (np.ndarray): y coordinates in m.

    Returns:
        np.ndarray: The field in sqrt(atoms)/m, complex64.
    """
    inradius = SIDE / (2 * np.sqrt(3))
    field = np.ones_like(xx)
    for normal in np.deg2rad((90, 210, 330)):
        distance = inradius - xx * np.cos(normal) - yy * np.sin(normal)
        field = field * (1 + np.tanh(distance / XI)) / 2
    field = field * np.sqrt(N_ATOMS / (np.sum(field**2) * CELL))
    return field.astype(PRECISION_COMPLEX)


def energy_per_atom(sim, psi):
    """Return the energy per atom over hbar, in rad/s.

    Args:
        sim (GPE): The solver, for its wavenumbers and its trap.
        psi (np.ndarray): The field in sqrt(atoms)/m.

    Returns:
        float: Kinetic, trap and interaction energy per atom, over hbar.
    """
    density = np.abs(psi) ** 2
    spectrum = np.abs(np.fft.fft2(psi)) ** 2
    kinetic = hbar / (2 * MASS) * np.sum((sim.Kxx**2 + sim.Kyy**2) * spectrum)
    kinetic = kinetic / np.sum(spectrum)
    trap = np.sum(sim.V * density) * CELL / N_ATOMS
    interaction = G / 2 * np.sum(density**2) * CELL / N_ATOMS
    return kinetic + trap + interaction


def mean_r2(density):
    """Return <r^2> in m^2 for a density in atoms/m^2."""
    return np.sum(RR2 * density) / np.sum(density)


def overlap(psi_0, psi):
    """Return |<psi_0|psi>| / N, 1 for the same state up to a phase."""
    return np.abs(np.vdot(psi_0, psi)) * CELL / N_ATOMS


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


def record(sim, A, t, i, psi_0, samples):
    """Sample <r^2> and the overlap every STEPS_PER_SAMPLE steps, and frames.

    Args:
        sim (GPE): The solver.
        A (Any): The field on the backend, at time t.
        t (float): Time in s, ``(i + 1) * TIME_STEP``.
        i (int): Steps taken before the one that just ended.
        psi_0 (np.ndarray): The initial field, for the overlap.
        samples (dict): Lists of times, <r^2>, overlaps and density frames.
    """
    if (i + 1) % STEPS_PER_SAMPLE:
        return
    psi = sim.to_numpy(A)
    density = np.abs(psi) ** 2
    samples["t"].append(t)
    samples["r2"].append(mean_r2(density))
    samples["overlap"].append(overlap(psi_0, psi))
    if (len(samples["t"]) - 1) % FRAME_STRIDE == 0:
        samples["frames"].append(density.astype(np.float32))


psi_0 = triangle_state(simu.XX, simu.YY)
density_0 = np.abs(psi_0) ** 2
energy = energy_per_atom(simu, psi_0)
samples = {"t": [0.0], "r2": [mean_r2(density_0)], "overlap": [1.0]}
samples["frames"] = [density_0]
simu.out_field(
    psi_0,
    RUN_TIME,
    delta_z=TIME_STEP,
    splitting=Splitting.STRANG,
    normalize=False,
    verbose=True,
    callback=record,
    callback_args=(psi_0, samples),
)
times = np.array(samples["t"])
r2 = np.array(samples["r2"])
overlaps = np.array(samples["overlap"])
frames = samples["frames"]
r2_theory = r2_closed_form(times, r2[0], energy)
swing = np.ptp(r2_theory)

print(f"energy per atom E/hbar = {energy:.0f} rad/s")
print(
    f"<r^2>: swings by {swing / r2[0]:.0%} of its start, max |run - closed form| "
    f"= {np.max(np.abs(r2 - r2_theory)) / swing:.1e} of the swing"
)
print(f"|<psi(0)|psi(T/4)>| / N = {overlaps[N_SAMPLES // 2]:.3f} (inverted)")
print(f"|<psi(0)|psi(T/2)>| / N = {overlaps[N_SAMPLES]:.4f}")
print(f"|<psi(0)|psi(T)>| / N = {overlaps[-1]:.4f}")

# %%
# The breather
# ------------
# The paper's own computation, to read the three figures below against: the
# triangle in (a) and (b), the disk, which takes :math:`2T`, in (c) and (d).
#
# .. figure:: /img/papers/saint_jalm_2019_fig6.png
#    :alt: Four computed densities of the triangle and of the disk, and under each the overlap with the initial state against time.
#    :width: 100%
#
#    Fig. 6 of Saint-Jalm et al., `Phys. Rev. X 9, 021035 (2019)
#    <https://doi.org/10.1103/PhysRevX.9.021035>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# The density at the paper's four times (its Fig. 6a): the triangle, the
# dense star at T/8, the inverted triangle at T/4, and the triangle again.

EXTENT = [simu.X[0] * UM, simu.X[-1] * UM, simu.Y[0] * UM, simu.Y[-1] * UM]
V_MAX = max(frame.max() for frame in frames) * PER_UM2
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
for ax, fraction in zip(axes, STILL_TIMES):
    frame = round(fraction * PERIOD / (TIME_STEP * STEPS_PER_SAMPLE * FRAME_STRIDE))
    image = ax.imshow(
        frames[frame] * PER_UM2,
        origin="lower",
        extent=EXTENT,
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=V_MAX,
    )
    ax.set_title(rf"$t = {fraction:g}\,T$")
    ax.set(xlabel=r"$x$ (µm)", xlim=(-VIEW, VIEW), ylim=(-VIEW, VIEW))
axes[0].set_ylabel(r"$y$ (µm)")
fig.colorbar(image, ax=axes, label=r"$n$ (µm$^{-2}$)")
plt.show()

# %%
# The two checks
# --------------
# Left, :math:`\langle r^2\rangle` against the SO(2,1) closed form, drawn from
# the initial state's energy alone. Right, the overlap with the initial state,
# which comes back part way at T/4, where the triangle is inverted (about 0.66
# in the paper's Fig. 6b too), and nearly all the way at T/2 and again at T.

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
left.plot(times / PERIOD, r2 * UM**2, "o", ms=3, label="GPE run")
left.plot(times / PERIOD, r2_theory * UM**2, "-", color="#333333", label="closed form")
left.set(xlabel=r"$t/T$", ylabel=r"$\langle r^2\rangle$ (µm$^2$)")
left.legend()
right.plot(times / PERIOD, overlaps, "-", color=OVERLAP_COLOUR)
right.set(
    xlabel=r"$t/T$",
    ylabel=r"$|\langle\psi(0)|\psi(t)\rangle|/N$",
    title=f"{overlaps[N_SAMPLES]:.3f} at T/2, {overlaps[-1]:.3f} at T",
)
plt.show()

# %%
# One period
# ------------
# The density, and in the inset the overlap with the initial state, drawn as
# the run goes: it falls while the cloud focuses, comes back part way for the
# inverted triangle at T/4, and to one at T/2; the second half repeats the first, and the film starts again at T.

FRAME_TIMES = times[::FRAME_STRIDE]
fig, ax = plt.subplots(figsize=(5.2, 4.6), layout="constrained")
picture = ax.imshow(
    frames[0] * PER_UM2,
    origin="lower",
    extent=EXTENT,
    cmap=DENSITY_CMAP,
    vmin=0,
    vmax=V_MAX,
)
ax.set(
    xlabel=r"$x$ (µm)",
    ylabel=r"$y$ (µm)",
    xlim=(-VIEW, VIEW),
    ylim=(-VIEW, VIEW),
)
fig.colorbar(picture, ax=ax, label=r"$n$ (µm$^{-2}$)")
inset = ax.inset_axes(INSET_BOX)
(trace,) = inset.plot([], [], "-", color=OVERLAP_COLOUR)
(head,) = inset.plot([], [], "o", ms=4, color=OVERLAP_COLOUR)
inset.set(
    xlim=(0, RUN_TIME / PERIOD),
    xticks=(0, 0.5, 1),
    ylim=OVERLAP_RANGE,
    xlabel=r"$t/T$",
)
inset.set_ylabel("overlap", labelpad=8)
inset.tick_params(labelsize="small")


def show(frame):
    """Draw one sampled density, and the overlap up to its time."""
    last = frame * FRAME_STRIDE
    picture.set_data(frames[frame] * PER_UM2)
    trace.set_data(times[: last + 1] / PERIOD, overlaps[: last + 1])
    head.set_data(times[last : last + 1] / PERIOD, overlaps[last : last + 1])
    ax.set_title(rf"$t = {FRAME_TIMES[frame] / PERIOD:.3f}\,T$")
    return picture, trace, head


# Bound at module level: sphinx-gallery embeds the Animation it finds there.
anim = FuncAnimation(fig, show, frames=len(frames), interval=80, blit=False)
plt.show()
