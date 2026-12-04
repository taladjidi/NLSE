r"""
Analogue cosmological particles
===============================

Pairs of phonons torn out of the vacuum by a quench of the interactions, after
`Steinhauer et al. <https://arxiv.org/abs/2102.08279>`_,
Nat. Commun. **13**, 2890 (2022), computed with the truncated Wigner
approximation: a batch of noisy realisations run as one simulation.

A laser beam entering a Kerr medium is a fluid of light whose interactions
switch on at the entrance face and off at the exit face. Each switch is a
quench: the Bogoliubov modes before it are not those after it, so the vacuum
of one is a squeezed state of pairs :math:`\pm\mathbf{k}` of the other -- the
analogue of the particles an expanding universe makes. The pairs show in the
static structure factor, the density noise spectrum normalised to shot noise,

.. math::

   S(\mathbf{k}) = \frac{\langle|\delta n(\mathbf{k})|^2\rangle}{N},

as rings: every mode was set going at the same instant and oscillates at its
own frequency, so at a given time some :math:`k` are at a crest and others in
a trough. These are the acoustic peaks, in the same sense as those of the
cosmic microwave background.

**The truncated Wigner approximation.** Quantum noise enters as classical
noise: each realisation is the coherent beam plus half a photon per mode of
the grid, drawn at random, and propagated by the classical equation.
Symmetrically ordered averages over the realisations are the quantum ones;
for :math:`S(\mathbf{k})` at Bogoliubov order the ordering correction
vanishes, so the average over the batch is the prediction. Every realisation
is a member of one batch, run by one ``out_field`` call.

**The prediction.** Linearised about the plane wave, a mode of wavenumber
:math:`k` has the free frequency :math:`\epsilon_k = k^2/2k_0` outside the
medium and :math:`\Omega_k = \sqrt{\epsilon_k^2 + k^2|\Delta n|}` inside
(rad/m, :math:`z` playing the role of time). Through a medium of length
:math:`L` and a free distance :math:`c\tau` after it,

.. math::

   S(k, \tau) = \left[\cos\phi\,\cos\Omega_kL
   - \sin\phi\,\frac{\Omega_k}{\epsilon_k}\sin\Omega_kL\right]^2
   + \left[\cos\phi\,\frac{\epsilon_k}{\Omega_k}\sin\Omega_kL
   + \sin\phi\,\cos\Omega_kL\right]^2,
   \qquad \phi = \epsilon_k\,c\tau,

which is Eq. (2) of the paper with its Bogoliubov coefficients
(Supplementary Material, "S(k) including absorption") for no absorption and
no population before the first quench, and at the exit face (:math:`\tau = 0`)
Eq. (66a) of `Larré and Carusotto <https://arxiv.org/abs/1412.5405>`_,
Phys. Rev. A **92**, 043802 (2015).

**The parameters are the paper's**: 780 nm, a 100 ns pulse of 100 mW in a
4 mm waist, a 10 mm cell, a healing length of 60 µm, a 6 mm square of the
beam analysed, and five of its eight imaging times :math:`\tau` after the cell.
Three things of the experiment are left out. Absorption, which takes
:math:`\Delta n` from :math:`-8.6\times10^{-6}` at the entrance to
:math:`-1.7\times10^{-6}` at the exit. The imaging: its 10 µm resolution,
which damps :math:`S - 1` at large :math:`k`, and the camera's efficiency.
And whatever lifts the measured :math:`S` well above the vacuum prediction,
which oscillates about 1: a gap the paper accounts for with a background
population :math:`N_b = 1.3` per mode, added to its curves; this page neither
models nor uses it. The uniform :math:`\Delta n` is the one of the paper's
healing length, :math:`1/(k_0\xi)^2`.
"""

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from NLSE import NLSE
from scipy.constants import c, epsilon_0, hbar

matplotlib.style.use("NLSE.lkb")

# %%
# The experiment, from the paper. The section names are those of
# `arXiv:2102.08279 <https://arxiv.org/abs/2102.08279>`_: its main text for
# the pulse, its Supplementary Material for the rest.

WVL = 780e-9  # m, the 85Rb D2 line ("The determination of dn")
POWER = 0.1  # W, the power entering the cell ("The determination of dn")
WAIST = 4e-3  # m, 1/e^2 intensity radius ("The determination of dn")
PULSE = 100e-9  # s, the pulse duration (main text)
XI = 60e-6  # m, the healing length (Supplementary Material, its opening)
L_CELL = 10e-3  # m, the cell length ("The determination of dn")
# m, side of the analysed square, L_s ("Spontaneous and superradiant emission")
WINDOW = 6e-3
TAUS = np.array([0, 20, 53, 87, 153]) * 1e-12  # s after the exit, five of Fig. 2's

# %%
# The simulation. 512 points put the grid's Nyquist wavenumber at 0.27 per µm,
# past the 0.15 per µm of Fig. 2(b); the 6 mm window gives 1.0e-3 per µm
# between shells, against 3.7e-3 per µm between the fringes at 0.15 per µm
# and 153 ps. 32 realisations leave each shell of S(k) a few percent of noise.

N_PTS = 512  # grid points per side
N_SHOTS = 32  # realisations, the batch
SEED = 2022  # any fixed integer: the docs build draws the same noise each time
K_MAX = 0.15e6  # 1/m, the largest k compared, the edge of Fig. 2(b)
K_SHOWN = 0.07e6  # 1/m, the half-width of the images, as in Fig. 2(a)
S_RANGE = (0.4, 1.9)  # the grey scale of the images, S at 153 ps spans 0.51-1.87
PER_UM = 1e-6  # 1/m to 1/um
PS = 1e12  # s to ps
MM_PER_M = 1e3  # mm in a metre
FIG_SIZE = (13, 5.6)  # inches
LEGEND_FONT_SIZE = 8  # points
REFERENCE_LINE_WIDTH = 0.8  # points, the closed form's curve
# The mean of z^2 over every shell of every time, z = (simulated - predicted)
# / its standard error, is 1 if they agree. Its standard deviation would be
# sqrt(2 / their number) were they independent; the five times share the
# realisations, so the band, 5 of those, is fewer true sigmas.
CHI2_SIGMAS = 5

K0 = 2 * np.pi / WVL  # 1/m
DELTA_N = 1 / (K0 * XI) ** 2  # |dn|, from xi = 1 / (k0 sqrt|dn|)
I0 = 2 * POWER / (np.pi * WAIST**2)  # W/m^2, peak intensity of the beam
N2 = -DELTA_N / I0  # m^2/W, the Kerr index that gives dn at I0
PHOTON_ENERGY = hbar * c * K0  # J
CELL_AREA = (WINDOW / N_PTS) ** 2  # m^2
# Photons per m^2 per W/m^2: the 2D fluid is the whole pulse, its time slices
# evolving alike, so at Bogoliubov order its S(k) is that of each slice.
PHOTONS_PER_INTENSITY = PULSE / PHOTON_ENERGY


def field_amplitude(intensity):
    """Return the field in V/m of an intensity in W/m^2."""
    return np.sqrt(2 * intensity / (c * epsilon_0))


def vacuum_shots(count, seed):
    """Return the realisations: the plane wave plus half a photon per mode.

    Half a photon in each plane wave of the grid is, cell by cell, complex
    white noise holding 1 / (2 dA) photons per m^2, dA the cell's area. Each
    realisation draws from its own generator, spawned from the seed, so a
    realisation is the same whatever the size of the batch.

    Args:
        count (int): Realisations to draw.
        seed (int): Seed of the page.

    Returns:
        np.ndarray: The fields in V/m, shape (count, N_PTS, N_PTS), complex64.
    """
    sigma = field_amplitude(1 / (2 * CELL_AREA * PHOTONS_PER_INTENSITY))
    generators = np.random.default_rng(seed).spawn(count)
    noise = np.stack(
        [rng.standard_normal((2, N_PTS, N_PTS)) for rng in generators], axis=1
    )
    shots = field_amplitude(I0) + sigma * (noise[0] + 1j * noise[1]) / np.sqrt(2)
    return shots.astype(np.complex64)


def structure_factor(fields):
    """Return S(k) on the grid, averaged over the batch.

    Args:
        fields (np.ndarray): The realisations in V/m, batch on the first axis.

    Returns:
        np.ndarray: |dn(k)|^2 / N for each wavevector, numpy's FFT order.
    """
    photons = np.abs(fields) ** 2 * (c * epsilon_0 / 2)
    photons = photons * PHOTONS_PER_INTENSITY * CELL_AREA  # photons in each cell
    spectrum = np.abs(np.fft.fft2(photons)) ** 2
    return np.mean(spectrum / photons.sum(axis=(-2, -1), keepdims=True), axis=0)


def predicted_structure_factor(k, tau):
    """Return the Bogoliubov S(k) a time tau after the exit of a lossless cell.

    Args:
        k (np.ndarray): Wavenumbers in 1/m.
        tau (float): Effective time after the exit face in s.

    Returns:
        np.ndarray: S(k), 1 for a coherent beam that never met the medium.
    """
    free = k**2 / (2 * K0)  # rad/m
    inside = np.sqrt(free**2 + k**2 * DELTA_N)  # rad/m
    # sin(Omega L) / Omega, written so that k = 0 needs no limit
    sin_over = L_CELL * np.sinc(inside * L_CELL / np.pi)
    cos_l = np.cos(inside * L_CELL)
    cos_t, sin_t = np.cos(free * c * tau), np.sin(free * c * tau)
    # Omega / eps = (eps + 2 k0 |dn|) / Omega, the second form finite at k = 0
    density = cos_t * cos_l - sin_t * (free + 2 * K0 * DELTA_N) * sin_over
    phase = cos_t * free * sin_over + sin_t * cos_l
    return density**2 + phase**2


def shell_index(k, spacing):
    """Return the shell of each wavevector: its |k| in units of the grid's spacing.

    Args:
        k (np.ndarray): |k| on the grid in 1/m.
        spacing (float): The grid's wavenumber spacing in 1/m.

    Returns:
        np.ndarray: Integer shell indices, 0 for k = 0.
    """
    return np.rint(k / spacing).astype(int)


def shell_mean(values, shells, count):
    """Return the mean of values over each of the first count shells."""
    sums = np.bincount(shells.ravel(), weights=values.ravel(), minlength=count)
    return sums[:count] / np.bincount(shells.ravel(), minlength=count)[:count]


def shell_error(predicted, shells, count, members):
    """Return the standard error of the shell means of S(k) over a batch.

    |dn(k)|^2 is exponentially distributed, its variance its mean squared, and
    dn(-k) is the conjugate of dn(k): each shell holds half as many independent
    values as it has wavevectors, in each member.

    Args:
        predicted (np.ndarray): S(k) on the grid.
        shells (np.ndarray): Shell of each wavevector.
        count (int): Shells to return.
        members (int): Realisations averaged.

    Returns:
        np.ndarray: Standard error of each shell's mean.
    """
    modes = np.bincount(shells.ravel(), minlength=count)[:count]
    squares = np.bincount(shells.ravel(), weights=predicted.ravel() ** 2)[:count]
    return np.sqrt(2 * squares / members) / modes


def spectra_after_the_cell(free_space, fields):
    """Return S(k) at each of TAUS, propagating the fields on through free space.

    Args:
        free_space (NLSE): A solver with no nonlinearity, on the cell's grid.
        fields (np.ndarray): The realisations at the exit face, in V/m.

    Returns:
        list[np.ndarray]: S(k) on the grid at each of TAUS.
    """
    spectra = [structure_factor(fields)]
    for step in np.diff(TAUS) * c:
        fields = free_space.to_numpy(
            free_space.out_field(fields, step, normalize=False, verbose=False)
        )
        spectra.append(structure_factor(fields))
    return spectra


def make_solver(n2):
    """Return a solver on the page's grid with the nonlinear index given."""
    return NLSE(
        alpha=0,
        power=POWER,
        window=WINDOW,
        n2=n2,
        V=None,
        L=L_CELL,
        NX=N_PTS,
        NY=N_PTS,
        wvl=WVL,
    )


# %%
# The run. One batch of 32 realisations goes through the cell in one call,
# then on through free space to each imaging time.

cell = make_solver(N2)
shots = vacuum_shots(N_SHOTS, SEED)
exit_face = cell.to_numpy(cell.out_field(shots, L_CELL, normalize=False, verbose=False))
spectra = spectra_after_the_cell(make_solver(0.0), exit_face)

k_grid = np.hypot(cell.Kxx, cell.Kyy)
spacing = 2 * np.pi / WINDOW  # 1/m
shells = shell_index(k_grid, spacing)
count = int(K_MAX / spacing) + 1
k_shells = shell_mean(k_grid, shells, count)[1:]

# %%
# The check: every shell up to 0.15 per µm, at every time, against the closed
# form averaged over the same wavevectors.

measured, predicted, errors, z_squared = [], [], [], []
for tau, spectrum in zip(TAUS, spectra, strict=True):
    exact = predicted_structure_factor(k_grid, tau)
    measured.append(shell_mean(spectrum, shells, count)[1:])
    predicted.append(shell_mean(exact, shells, count)[1:])
    errors.append(shell_error(exact, shells, count, N_SHOTS)[1:])
    z_squared.append(((measured[-1] - predicted[-1]) / errors[-1]) ** 2)
    print(
        f"tau = {tau * PS:5.0f} ps: mean z^2 = {np.mean(z_squared[-1]):.2f} "
        f"over {z_squared[-1].size} shells, S from {measured[-1].min():.2f} "
        f"to {measured[-1].max():.2f}"
    )

chi2 = np.mean(z_squared)
band = CHI2_SIGMAS * np.sqrt(2 / np.size(z_squared))
print(f"all times: mean z^2 = {chi2:.3f}, 1 within +-{band:.3f}")
assert abs(chi2 - 1) < band, f"S(k) is off the closed form: mean z^2 = {chi2:.3f}"

# %%
# The measurement, for comparison: :math:`S(k)` at eight times :math:`\tau`
# around the exit, the images in (a) and their azimuthal averages in (b),
# black, against the paper's prediction in red. They lie well above 1: the
# paper accounts for the gap with a background population :math:`N_b = 1.3`
# per mode, which this page neither models nor uses.
#
# .. figure:: /img/papers/steinhauer_2022_fig2.png
#    :alt: Eight images of the static structure factor of the fluid of light, rings that tighten as the time after the cell grows, their radial profiles against theory, and the density-density correlations.
#    :width: 100%
#
#    Fig. 2 of Steinhauer et al., `Nat. Commun. 13, 2890 (2022)
#    <https://doi.org/10.1038/s41467-022-30603-1>`_, CC BY 4.0.
#
# The simulation, at five of those times: :math:`S(k_x, k_y)` averaged over
# the batch, and its shells against the closed form averaged over the same
# shells (black), the curve the check above asserts.

extent = np.array([-1, 1, -1, 1]) * K_SHOWN * PER_UM
crop = int(K_SHOWN / spacing)
fig, axes = plt.subplots(2, TAUS.size, figsize=FIG_SIZE, layout="constrained")
for column, (tau, spectrum, shells_s) in enumerate(
    zip(TAUS, spectra, measured, strict=True)
):
    centred = np.fft.fftshift(spectrum)
    middle = N_PTS // 2
    image = axes[0, column].imshow(
        centred[middle - crop : middle + crop + 1, middle - crop : middle + crop + 1],
        extent=extent,
        cmap="gray",
        vmin=S_RANGE[0],
        vmax=S_RANGE[1],
        origin="lower",
    )
    axes[0, column].set_title(f"{tau * PS:.0f} ps")
    axes[0, column].set_xlabel(r"$k_x$ (µm$^{-1}$)")
    axes[1, column].plot(k_shells * PER_UM, shells_s, label="truncated Wigner")
    axes[1, column].plot(
        k_shells * PER_UM,
        predicted[column],
        color="k",
        lw=REFERENCE_LINE_WIDTH,
        label="Bogoliubov",
    )
    axes[1, column].set_xlabel(r"$k$ (µm$^{-1}$)")
    axes[1, column].set_ylim(0, None)
axes[0, 0].set_ylabel(r"$k_y$ (µm$^{-1}$)")
axes[1, 0].set_ylabel(r"$S(k)$")
axes[1, 0].legend(fontsize=LEGEND_FONT_SIZE)
fig.colorbar(image, ax=axes[0], label=r"$S(k_x, k_y)$")
fig.suptitle(
    f"{N_SHOTS} realisations, one batch: the pairs of the two quenches, "
    f"{L_CELL * MM_PER_M:.0f} mm apart"
)
plt.show()
