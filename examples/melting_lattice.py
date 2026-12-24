r"""
Vortex lattices that melt in a held fluid
=========================================

Each vortex of a fluid of light moves with the flow of all the others. On a square
lattice whose charges alternate, plus next to minus, these flows cancel at every
site: the lattice is at rest, though not stably. Give the same charge to small patches
of neighbours instead and their flows add up: the patches turn, shear each other, and
the lattice melts.

The page launches such lattices in the fluid of :doc:`trapped_fluid`, which its ring
keeps flat and in place long enough to watch them. All have the same sites, 60 µm
apart, with the same small disorder. Only the charges differ: they alternate one by
one, by patches of 2 x 2, or of 3 x 3. Along the cell the page reads

- the order left in the charges, from their Bragg peak;
- the number of vortices, and how they pair;
- the share of the flow's energy that has turned into sound;
- the spectrum of the flow, against that of point vortices.

alkalichi is installed by ``uv sync --group alkalichi``.
"""

import collections
import functools
import math

import _figures
import _held_fluid
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _held_fluid import (
    CENTRE,
    CORE,
    L_CELL,
    N_PTS,
    PAIR,
    PIXEL,
    RADIUS,
    REACH,
    STEP_END,
    TO_INTENSITY,
    TWICE,
    crop,
    fluid_time,
    marched,
    vortices,
    wave_number,
    wave_sound_squared,
)
from _output import VELOCITY_CHANGING_CROSS_SECTION, cache_path, cached_run
from matplotlib.lines import Line2D
from PhaseUtils.velocity import comp_incomp_spectrum, energy, helmholtz_decomp
from PhaseUtils.vortices import classify_vortices
from scipy.spatial.distance import pdist
from scipy.special import j0, j1

matplotlib.style.use(_figures.STYLE)


SPACING = 60e-6  # m, between two vortices: 4 healing lengths
PATCHES = (1, 2, 3)  # charges alternate by blocks of patch x patch vortices
DISORDER = 0.1  # rms displacement of a vortex along each axis, over SPACING
SEEDS = (0, 1)  # of the displacements
LATTICE_REACH = 0.85 * RADIUS  # m, the lattice's sites lie within it

STATIONS = 8  # the field is read at z = n L_CELL / STATIONS, n = 0..STATIONS
STATION = L_CELL / STATIONS  # m, between two reads
SPECTRUM_STATIONS = (0, 4, 8)  # entrance, middle and exit
SHOWN_STATIONS = (0, 3, 5, 8)  # stations of the maps

IMPRINT_HALF = 1.5e-3  # m, cores are multiplied in this square: no light outside
SOFT_EDGE = 30e-6  # m, width of the Fermi step that ends the energies' disc
WAVES = np.geomspace(5e3, 4e5, 60)  # rad/m, the spectra's wave numbers
MAP_HALF = 1.2e-3  # m, half the side of the maps and of the energies' square
CORE_REACH = 150e-6  # m, the core's integral ends here: tanh is 1 to 2e-6
CORE_STEP = 0.1e-6  # m, the step of the core's integral
RHO_FLOOR = 1e-12  # m, the least distance divided by, at a vortex's own point

# of the positions: the fluid contracts by about 2 %, the order is its best over them
SCALES = np.linspace(0.95, 1.05, 41)
RANDOM_DRAWS = 20  # permutations of the charges, for the order at random
RANDOM_SEED = 0  # of those permutations
# in units of 1 / sqrt(n), the spread of a random sum: the entrance's order
ORDER_TOLERANCE = 3
BACKGROUND_PERCENTILE = 98  # of |field|^2 in the disc: the fluid away from cores
BACKGROUND_DISC = 0.5  # soft_disc above it, r < REACH, is where it is read
# 16 / pi^2 of the flow, from the first harmonic of the patches' vorticity
FLOW_FACTOR = 16 / np.pi**2
IMAGINARY = np.complex64(1j)  # the imaginary unit

UM = 1e6  # um per m
MM = 1e3  # mm per m
CM = 1e2  # cm per m
MAPS_FIGSIZE = (_figures.TWO_COLUMNS, 5.4)  # inches: three rows of four maps
MELTING_FIGSIZE = (_figures.TWO_COLUMNS, 4.0)  # inches: two rows of two panels
SPECTRA_FIGSIZE = (_figures.TWO_COLUMNS, 2.3)  # inches: one row of three panels
MAP_PANELS = (len(PATCHES), len(SHOWN_STATIONS))
MELTING_PANELS = (2, 2)
SPECTRA_PANELS = (1, len(PATCHES))
MAP_TICKS = (-1, 0, 1)  # mm, along both sides of a map
MAP_PERCENTILE = 99.9  # of the intensities, the top of their gray scale
COLORBAR_SHRINK = 0.6  # of the maps' height, their one colorbar
LEGEND_COLUMNS = 6  # of the melting figure's legend, one row
SEED_MARKERS = ("o", "s")  # one a seed
MARKER_SIZE = 3  # points, a seed's marker
THIN = 0.5  # points, the references
SHADES = (0.35, 0.65, 1.0)  # opacity of the entrance's, middle's and exit's spectra
SPECTRUM_SPAN = 1e4  # the spectra's axis covers this ratio below their top
STATION_NAMES = ("entrance", "middle", "exit")  # of SPECTRUM_STATIONS

# %%
# The lattice
# -----------
#
# Every vortex is moved off its site at random, by 10 % of the spacing (rms) along
# each axis. A seed draws the same displacements for the three arrangements, so
# they differ by their charges alone.


def lattice(patch, seed):
    """Return the vortices of a disordered lattice within LATTICE_REACH.

    The displacements are drawn for all sites before the cut, which is on the
    undisplaced sites: a seed gives the same positions for every patch.

    Args:
        patch (int): Vortices along the side of a block of one charge.
        seed (int): Of the displacements.

    Returns:
        tuple: Positions ``(n, 2)`` in m and charges ``(n,)``.
    """
    half = int(LATTICE_REACH / SPACING)
    side = np.arange(-half, half + 1)
    i, j = (index.ravel() for index in np.meshgrid(side, side, indexing="ij"))
    sites = np.stack([i, j], axis=1) * SPACING
    rng = np.random.default_rng(seed)
    positions = sites + rng.normal(scale=DISORDER * SPACING, size=sites.shape)
    inside = np.hypot(*sites.T) <= LATTICE_REACH
    charges = 1 - TWICE * ((i // patch + j // patch) & 1)
    return positions[inside], charges[inside]


# %%
# The imprint
# -----------
#
# A phase and amplitude mask at the entrance would do this: the phase turns once
# round each vortex, and the amplitude falls to zero in its core as
# :math:`\tanh(r / \sqrt{2}\xi)`, with :math:`\xi` = 15 µm.


def axis(half):
    """Return the coordinates of a ``crop`` of a given half side.

    Args:
        half (float): Half the square's side in m.

    Returns:
        ndarray: The points' coordinates in m along a side.
    """
    return (crop_indices(half) - CENTRE) * PIXEL


def crop_indices(half):
    """Return the grid's indices that ``crop`` keeps along a side.

    Args:
        half (float): Half the square's side in m.

    Returns:
        ndarray: The indices.
    """
    points = math.ceil(half / PIXEL)
    return np.arange(CENTRE - points, CENTRE + points + 1)


def vortex_factor(x, position, charge):
    """Return one vortex's factor on a square grid.

    Args:
        x (ndarray): The square's coordinates in m, float32.
        position (ndarray): The vortex's ``(x, y)`` in m, float32.
        charge (int): Its charge.

    Returns:
        ndarray: ``(dx + i q dy) / rho * tanh(rho / (sqrt(2) CORE))``, complex64.
    """
    dx = x - position[0]
    dy = (x - position[1])[:, None]
    rho = np.maximum(np.hypot(dx, dy), np.float32(RHO_FLOOR))
    core = np.tanh(rho / np.float32(math.sqrt(TWICE) * CORE))
    return (dx + IMAGINARY * np.float32(charge) * dy) * (core / rho)


def imprinted(positions, charges):
    """Return the pattern that imprints vortices on the fluid.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        ndarray: The factor on the grid, complex64, 1 outside IMPRINT_HALF.
    """
    pattern = np.ones((N_PTS, N_PTS), np.complex64)
    square = crop(pattern, IMPRINT_HALF)  # a view
    x = axis(IMPRINT_HALF).astype(np.float32)
    for position, charge in zip(positions.astype(np.float32), charges, strict=True):
        square *= vortex_factor(x, position, charge)
    return pattern


# %%
# The order
# ---------
#
# Charges :math:`q` that repeat every :math:`2md`, for patches of :math:`m` vortices
# a side and a spacing :math:`d`, scatter into a Bragg peak at
# :math:`\mathbf{G} = (\pi/md)(1, \pm 1)`. The order is its height over the number
# :math:`N` of vortices, :math:`|\sum q\,e^{-i\mathbf{G}\cdot\mathbf{r}}| / N`, the
# mean of the two diagonals. A perfect lattice has
# :math:`(m \sin(\pi/2m))^{-2}`, that is 1, 0.5 and 0.44, and the disorder lowers it
# by a Debye-Waller factor. The held fluid contracts by about 2 % along the cell and
# takes the lattice with it, so the peak is looked for over a small range of scales.
# The same charges dealt at random over the same vortices give the level of chance.
#
# The larger the patch, the faster the flow at its edge. At the entrance it is about
# 0.4, 0.8 and 1.2 times the speed of sound for the three lattices, from the first
# harmonic of their vorticity. The last one has to radiate.


def order_at_scales(positions, charges, patch):
    """Return the charges' Bragg peak over their number, at each scale.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.
        patch (int): The arrangement's patch.

    Returns:
        ndarray: ``|sum q exp(-i s G.r)| / n``, mean over the two diagonal ``G``,
        at the scales ``s`` of SCALES.
    """
    wave = np.pi / (patch * SPACING)
    diagonals = np.array([[wave, wave], [wave, -wave]])
    phases = SCALES[:, None, None] * (positions @ diagonals.T)
    peaks = np.abs(charges @ np.exp(-IMAGINARY * phases))
    return peaks.mean(axis=1) / max(len(charges), 1)


def order(positions, charges, patch):
    """Return the lattice's order, its Bragg peak at the best scale.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.
        patch (int): The arrangement's patch.

    Returns:
        float: The largest of ``order_at_scales``.
    """
    return order_at_scales(positions, charges, patch).max()


def launched_order(patch):
    """Return the order of the lattice as imprinted, in closed form.

    Args:
        patch (int): The arrangement's patch.

    Returns:
        float: The perfect lattice's order times its Debye-Waller factor.
    """
    perfect = (patch * np.sin(np.pi / (TWICE * patch))) ** -TWICE
    return perfect * np.exp(-((np.pi * DISORDER / patch) ** TWICE))


def random_order(positions, charges, patch):
    """Return the mean order of the same charges placed at random.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.
        patch (int): The arrangement's patch.

    Returns:
        float: ``order`` over RANDOM_DRAWS permutations of the charges, mean.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    draws = [
        order(positions, rng.permutation(charges), patch) for _ in range(RANDOM_DRAWS)
    ]
    return np.mean(draws)


def flow_mach(patch, square):
    """Return the fastest flow between the patches over the speed of sound.

    Args:
        patch (int): The arrangement's patch.
        square (float): c_s^2 / c^2 of the fluid.

    Returns:
        float: ``16 patch / (pi^2 k SPACING c_s)``.
    """
    return FLOW_FACTOR * patch / (wave_number() * SPACING * np.sqrt(square))


# %%
# The energies
# ------------
#
# The flow splits into a part that turns, the vortices', and a part that spreads,
# the sound's: the incompressible and the compressible energy. Both are read in a
# disc of radius 0.8 mm with a soft edge. At the entrance, where there is no sound yet,
# the share of sound already reads 1 to 4 %, from the overlapping cores and the disc's
# edge.


@functools.cache
def soft_disc():
    """Return the disc of radius REACH that the energies are read in.

    Returns:
        ndarray: A Fermi step of width SOFT_EDGE on the square of half side
        MAP_HALF, float32.
    """
    x = axis(MAP_HALF)
    r = np.hypot(x, x[:, None])
    return (1 / (1 + np.exp((r - REACH) / SOFT_EDGE))).astype(np.float32)


def energies(field):
    """Return the compressible share of the flow's kinetic energy.

    Args:
        field (ndarray): The field on the grid, complex64.

    Returns:
        float: The share.
    """
    disc = crop(field, MAP_HALF) * soft_disc()
    _, incompressible, compressible = helmholtz_decomp(disc, dx=PIXEL)
    ucc, uii = energy(compressible, incompressible)
    return ucc / (ucc + uii)


def background(square):
    """Return the intensity of the fluid away from the vortices' cores.

    Args:
        square (ndarray): The field on the square of half side MAP_HALF.

    Returns:
        float: The BACKGROUND_PERCENTILE of ``|square|^2`` within REACH.
    """
    inside = soft_disc() > BACKGROUND_DISC
    return np.percentile(np.abs(square[inside]) ** 2, BACKGROUND_PERCENTILE)


def spectra(field):
    """Return the flow's energy spectra at WAVES.

    Args:
        field (ndarray): The field on the grid, complex64, in V/m. Its
            ``background`` is the unit of density.

    Returns:
        tuple: The incompressible and the compressible spectrum.
    """
    square = crop(field, MAP_HALF)
    disc = square * soft_disc() / np.sqrt(background(square))
    return comp_incomp_spectrum(WAVES, disc.astype(np.complex64), PIXEL)


# %%
# The closed form
# ---------------
#
# Point vortices have a closed form, one vortex's spectrum times the interference of
# all their positions (`Bradley and Anderson <https://arxiv.org/abs/1204.1103>`_). One
# vortex's spectrum falls as :math:`k^{-1}` outside the core. Inside it, it falls as
# :math:`k^{-3}`, and so does the sum, wherever the vortices are. The form takes an
# unbounded plane, so it stops holding at the scale of the disc.


@functools.cache
def core_spectrum():
    """Return the incompressible spectrum of one vortex at WAVES.

    Returns:
        ndarray: ``pi k h(k)^2``, with
        ``h = 1/k + int (tanh(r / (sqrt(2) CORE)) - 1) J1(k r) dr``.
    """
    r = np.arange(CORE_STEP / TWICE, CORE_REACH, CORE_STEP)
    deficit = np.tanh(r / (math.sqrt(TWICE) * CORE)) - 1
    h = 1 / WAVES + j1(np.outer(WAVES, r)) @ deficit * CORE_STEP
    return np.pi * WAVES * h**TWICE


def lattice_spectrum(positions, charges):
    """Return the incompressible spectrum of the vortices within REACH.

    Bradley and Anderson, https://arxiv.org/abs/1204.1103.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        ndarray: The spectrum at WAVES.
    """
    near = np.hypot(*positions.T) < REACH
    charges = charges[near]
    pairs = np.outer(charges, charges)[np.triu_indices(len(charges), 1)]
    apart = pdist(positions[near])
    interference = np.array([pairs @ j0(wave * apart) for wave in WAVES])
    return core_spectrum() * (len(charges) + TWICE * interference)


# %%
# The pairs
# ---------
#
# Two vortices of opposite charge that are each other's nearest form a dipole; the
# dipoles are taken out and the rest searched again. Among those left, like charges
# nearer to each other than to any opposite one form a cluster (`Reeves et al.
# <https://arxiv.org/abs/1209.5824>`_).


def shares(positions, charges):
    """Return how the vortices pair and cluster.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        tuple: The share in dipoles and the share in clusters of two or more.
    """
    found = classify_vortices(positions, charges)
    sizes = np.diff(found.offsets)
    count = max(len(charges), 1)
    return PAIR * len(found.dipoles) / count, sizes[sizes >= PAIR].sum() / count


def random_dipoles(positions, charges):
    """Return the mean share in dipoles of the same charges placed at random.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        float: The share in dipoles over RANDOM_DRAWS permutations, mean.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    draws = [shares(positions, rng.permutation(charges)) for _ in range(RANDOM_DRAWS)]
    return np.mean([dipoles for dipoles, _ in draws])


# %%
# The reads
# ---------
#
# The field is read every 3.1 mm. Each run keeps its vortices and energies at every
# read, three spectra and four maps.


def read_lattice(field, read):
    """Read a station: its vortices and energies, and its spectrum and map.

    Args:
        field (ndarray): The fluid's field on the grid, complex64.
        read (dict): Lists of the reads so far, appended to.
    """
    station = len(read["z"]) - 1
    level = read["level"][-1]
    positions, charges = vortices(field)
    read["positions"].append(positions)
    read["charges"].append(charges)
    read["station"].append(np.full(len(charges), station))
    read["compressible"].append(energies(field))
    if station in SPECTRUM_STATIONS:
        read["incompressible"].append(spectra(field)[0])
    if station in SHOWN_STATIONS:
        intensity = TO_INTENSITY * np.abs(crop(field, MAP_HALF)) ** 2 / level
        read["maps"].append(intensity.astype(np.float32))


def keep(simu, A, z, i, kept):
    """Callback: read the fluid at the first step that reaches each station.

    Args:
        simu (CNLSE): The solver.
        A (array): Both fields after the step.
        z (float): The position after the step in m.
        i (int): The step's index; unused, the callback's signature.
        kept (dict): ``{"r": r, "read": defaultdict(list)}``.
    """
    z = float(z)
    read = kept["read"]
    if z < len(read["z"]) * STATION - STEP_END:
        return
    field = simu.to_numpy(A)[0].astype(np.complex64)
    intensity = TO_INTENSITY * np.abs(field) ** 2
    read["z"].append(z)
    read["power"].append(intensity.sum(dtype=np.float64) * PIXEL**2)
    read["level"].append(intensity[kept["r"] < REACH].mean(dtype=np.float64))
    read_lattice(field, read)


def gathered(read):
    """Return a run's reads as arrays.

    Args:
        read (dict): Lists of the reads.

    Returns:
        dict: ``z``, ``power``, ``level`` and ``compressible`` a station;
        ``positions``, ``charges`` and ``station`` a vortex; ``incompressible``
        at SPECTRUM_STATIONS and ``maps`` at SHOWN_STATIONS.
    """
    stacked = {
        name: np.array(read[name])
        for name in ("z", "power", "level", "compressible", "incompressible", "maps")
    }
    for name in ("positions", "charges", "station"):
        stacked[name] = np.concatenate(read[name])
    return stacked


def propagated(patch, seed):
    """Propagate a lattice's fluid and its ring and return what is read along it.

    Args:
        patch (int): The arrangement's patch.
        seed (int): Of the displacements.

    Returns:
        dict: As ``gathered`` returns it.
    """
    kept = {"read": collections.defaultdict(list)}
    marched(imprinted(*lattice(patch, seed)), keep, kept)
    return gathered(kept["read"])


def kept_run(patch, seed, context):
    """Return a run, from disk if it is kept.

    Args:
        patch (int): The arrangement's patch.
        seed (int): Of the displacements.
        context (bytes): What the run depends on beyond its numbers.

    Returns:
        dict: As ``propagated`` returns it.
    """
    inputs = (patch, seed, VELOCITY_CHANGING_CROSS_SECTION)
    path = cache_path("melting_lattice", inputs, context)
    return cached_run(path, propagated, patch, seed)


def at_station(run, station):
    """Return a run's vortices at a station.

    Args:
        run (dict): A run.
        station (int): The station.

    Returns:
        tuple: Positions ``(n, 2)`` in m and charges ``(n,)``.
    """
    there = run["station"] == station
    return run["positions"][there], run["charges"][there]


def station_statistics(run, patch):
    """Return a run's order, vortices and shares at each station.

    Args:
        run (dict): A run.
        patch (int): Its arrangement.

    Returns:
        dict: ``order`` and ``random`` (the order at random) over the launched
        one, ``count``, ``dipoles``, ``chance`` (the dipoles at random) and
        ``clusters``, one value a station.
    """
    found = [at_station(run, n) for n in range(STATIONS + 1)]
    paired = np.array([shares(*vortices_there) for vortices_there in found])
    return {
        "order": np.array([order(p, q, patch) for p, q in found])
        / launched_order(patch),
        "random": np.array([random_order(p, q, patch) for p, q in found])
        / launched_order(patch),
        "count": np.array([len(q) for _, q in found]),
        "dipoles": paired[:, 0],
        "chance": np.array([random_dipoles(p, q) for p, q in found]),
        "clusters": paired[:, 1],
    }


def stacked_statistics(runs):
    """Return every run's statistics as arrays.

    Args:
        runs (list): The runs, one list of seeds an arrangement.

    Returns:
        dict: Arrays ``(patch, seed, station)`` of ``station_statistics`` and
        the compressible share.
    """
    each = [
        [station_statistics(run, patch) for run in per_seed]
        for patch, per_seed in zip(PATCHES, runs, strict=True)
    ]
    stacked = {
        name: np.array([[seed[name] for seed in per_seed] for per_seed in each])
        for name in ("order", "random", "count", "dipoles", "chance", "clusters")
    }
    stacked["compressible"] = np.array(
        [[run["compressible"] for run in per_seed] for per_seed in runs]
    )
    return stacked


# %%
# The runs
# --------
#
# Three arrangements and two seeds make six runs. The window and the atoms are those
# of :doc:`prethermal_fluid`.

context = _held_fluid.run_context("melting_lattice.py")
runs = [[kept_run(patch, seed, context) for seed in SEEDS] for patch in PATCHES]
statistics = stacked_statistics(runs)
z = runs[0][0]["z"]
level = np.mean([run["level"] for per_seed in runs for run in per_seed], axis=0)
tau = fluid_time(level, z)

# %%
# The maps
# --------
#
# The fluid's intensity along the cell for each arrangement, first seed. The three
# start from the same dark points. The alternating lattice loses its rows from the
# edge inwards, and still has them in its middle at the exit. In the two others the
# points join into dark lines round the patches within a centimetre, and at the exit
# no row is left.


def maps_figure(maps, z, tau):
    """Draw the intensity of each arrangement at the shown stations.

    Args:
        maps (list): A run's maps an arrangement, ``(station, side, side)``.
        z (ndarray): The stations' positions in m.
        tau (ndarray): The fluid's time at each station.
    """
    fig, axes = plt.subplots(*MAP_PANELS, figsize=MAPS_FIGSIZE)
    top = np.percentile(maps, MAP_PERCENTILE)
    half = maps[0].shape[-1] / TWICE * PIXEL * MM
    extent = (-half, half, -half, half)
    for row, patch in enumerate(PATCHES):
        for ax, intensity in zip(axes[row], maps[row], strict=True):
            shown = ax.imshow(
                intensity,
                cmap="gray",
                vmin=0,
                vmax=top,
                extent=extent,
                origin="lower",
            )
            ax.set_xticks(MAP_TICKS)
            ax.set_yticks(MAP_TICKS)
        axes[row, 0].set_ylabel(f"patch {patch}\ny (mm)")
    for ax, n in zip(axes[0], SHOWN_STATIONS, strict=True):
        ax.set_title(rf"z = {z[n] * CM:.1f} cm, $\tau$ = {tau[n]:.1f}")
    for ax in axes[-1]:
        ax.set_xlabel("x (mm)")
    fig.colorbar(
        shown, ax=axes, label="intensity over its mean", shrink=COLORBAR_SHRINK
    )
    _figures.letter_panels(axes[:, 0])


maps_figure([per_seed[0]["maps"] for per_seed in runs], z, tau)
plt.show()

# %%
# The melting
# -----------
#
# Four readings against the fluid's time: the order over the launched one, the number
# of vortices, the compressible share of the flow's energy, and the shares of the
# vortices in dipoles and in clusters. A line is the mean of the two seeds, a marker
# one of them.
#
# The alternating lattice is losing its order, and has 46 % of it left at the exit.
# The 2 x 2 patches are down to chance by :math:`\tau \simeq 10`, the 3 x 3 ones at
# the exit, :math:`\tau = 11.7`.
#
# The two that melt do not do it alike. Between the 2 x 2 patches vortices meet and
# vanish: some 560 become 395 by :math:`\tau = 7.6`, and a few new ones bring them to 459
# at the exit. Between the 3 x 3 patches the flow is faster than sound and makes
# vortices, up to 809, with 746 left at the exit. The compressible share grows to
# 0.53 and 0.42, against 0.12 in the alternating lattice.
#
# Both end as pairs. At the exit 93 % and 81 % of the vortices are in dipoles; the
# same charges dealt at random over the same points would give 42 % and 36 %.
# The clusters the patches were launched as shrink to 4 % and 10 % of the vortices.


def draw_series(ax, tau, values):
    """Draw each arrangement's mean over the seeds, and each seed.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        tau (ndarray): The fluid's time at each station.
        values (ndarray): ``(patch, seed, station)``.
    """
    # the means first: they take the cycle's colours in the arrangements' order
    lines = [ax.plot(tau, per_seed.mean(axis=0))[0] for per_seed in values]
    for line, per_seed in zip(lines, values, strict=True):
        for marker, seed in zip(SEED_MARKERS, per_seed, strict=True):
            ax.plot(
                tau,
                seed,
                marker=marker,
                markersize=MARKER_SIZE,
                linestyle="",
                color=line.get_color(),
                markerfacecolor=line.get_color(),
                markeredgecolor=line.get_color(),
            )


def melting_handles():
    """Return the legend's entries of the melting figure.

    Returns:
        list: One line an arrangement, then the references and line styles.
    """
    arrangements = [
        Line2D([], [], color=f"C{n}", label=f"patch {patch}")
        for n, patch in enumerate(PATCHES)
    ]
    return [
        *arrangements,
        Line2D([], [], color="black", linestyle=":", label="(a) charges at random"),
        Line2D([], [], color="black", label="(d) in dipoles"),
        Line2D([], [], color="black", linestyle="--", label="(d) in clusters"),
    ]


def melting_figure(tau, values):
    """Draw the order, the vortices, the compressible share and the pairing.

    Args:
        tau (ndarray): The fluid's time at each station.
        values (dict): As ``stacked_statistics`` returns it.
    """
    fig, axes = plt.subplots(*MELTING_PANELS, figsize=MELTING_FIGSIZE, sharex=True)
    order_ax, count_ax, energy_ax, pair_ax = axes.flat
    draw_series(order_ax, tau, values["order"])
    for n, per_seed in enumerate(values["random"]):
        order_ax.plot(
            tau,
            per_seed.mean(axis=0),
            color=f"C{n}",
            linestyle=":",
            linewidth=THIN,
        )
    order_ax.set_yscale("log")
    order_ax.set_ylabel("order / launched")
    draw_series(count_ax, tau, values["count"])
    count_ax.set_ylabel("vortices")
    draw_series(energy_ax, tau, values["compressible"])
    energy_ax.set_ylabel("compressible share")
    draw_series(pair_ax, tau, values["dipoles"])
    for n, per_seed in enumerate(values["clusters"]):
        pair_ax.plot(tau, per_seed.mean(axis=0), color=f"C{n}", linestyle="--")
    pair_ax.set_ylabel("share of vortices")
    for ax in axes[-1]:
        ax.set_xlabel(r"$\tau$")
    fig.legend(
        handles=melting_handles(), loc="outside upper center", ncols=LEGEND_COLUMNS
    )
    _figures.letter_panels(axes.flat)


melting_figure(tau, statistics)
plt.show()

# %%
# The spectra
# -----------
#
# The incompressible spectrum at the entrance, the middle and the exit, first seed. The
# dashed line is the closed form of the launched lattice, the gray one that of as many
# vortices as at the exit, placed and charged at random.
#
# At the entrance the peaks stand where the closed form has them, the first at
# :math:`\sqrt{2}\,\pi / md`, the scale of the patches. At the exit the alternating
# lattice keeps a sixth of its first peak; the two others have none.
#
# What is left of these two has a short range. Above 0.15 rad/µm, inside the cores,
# the spectrum is that of independent vortices. Below, it is weaker, 13 to 18 times at
# 0.03 rad/µm: each vortex has an opposite one near it, and their flows cancel further
# out. Turbulence in two dimensions can also gather like charges into large clusters,
# when it is launched with enough energy at large scales (`Gauthier et al.
# <https://arxiv.org/abs/1801.06951>`_). Here the charges balance over a few sites
# from the start, and the pairs win.


def spectra_figure(spectra_read, model, chance):
    """Draw each arrangement's incompressible spectrum at three stations.

    Args:
        spectra_read (ndarray): ``(patch, station, wave)``.
        model (ndarray): The lattice's at the entrance, ``(patch, wave)``.
        chance (ndarray): Vortices at random in the exit's number, likewise.
    """
    fig, axes = plt.subplots(*SPECTRA_PANELS, figsize=SPECTRA_FIGSIZE, sharey=True)
    waves = WAVES / UM
    for n, (ax, patch) in enumerate(zip(axes, PATCHES, strict=True)):
        for spectrum, shade in zip(spectra_read[n], SHADES, strict=True):
            ax.loglog(waves, spectrum, color=f"C{n}", alpha=shade)
        ax.loglog(waves, model[n], color="black", linestyle="--", linewidth=THIN)
        ax.loglog(waves, chance[n], color="gray", linewidth=THIN)
        ax.set_title(f"patch {patch}")
        ax.set_xlabel("k (rad/µm)")
    top = max(spectra_read.max(), model.max(), chance.max())
    axes[0].set_ylim(top / SPECTRUM_SPAN, TWICE * top)
    axes[0].set_ylabel("incompressible spectrum")
    handles = [
        Line2D([], [], color="black", alpha=shade, label=name)
        for name, shade in zip(STATION_NAMES, SHADES, strict=True)
    ]
    handles += [
        Line2D([], [], color="black", linestyle="--", linewidth=THIN, label="lattice"),
        Line2D([], [], color="gray", linewidth=THIN, label="at random, exit"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    _figures.letter_panels(axes)


spectra_figure(
    np.stack([per_seed[0]["incompressible"] for per_seed in runs]),
    np.stack([lattice_spectrum(*at_station(per_seed[0], 0)) for per_seed in runs]),
    np.stack(
        [
            len(at_station(per_seed[0], STATIONS)[1]) * core_spectrum()
            for per_seed in runs
        ]
    ),
)
plt.show()

# %%
# The numbers
# -----------
#
# The printed values, and three checks: at the entrance the order is the closed form's,
# at the exit the alternating lattice has more of it left than the 2 x 2 patches, and
# the scale it is read at is inside the range searched. The alternating lattice's
# spacing at the exit is 0.98 of the launched one.

entrance = wave_sound_squared(level[0])
print(
    f"exit: tau {tau[-1]:.1f},"
    f" spacing {SPACING * wave_number() * np.sqrt(entrance):.1f} healing lengths"
)
for n, patch in enumerate(PATCHES):
    print(f"patch {patch}: flow over sound {flow_mach(patch, entrance):.2f}")
    for m, seed in enumerate(SEEDS):
        for name in (
            "order",
            "random",
            "count",
            "compressible",
            "dipoles",
            "chance",
            "clusters",
        ):
            print(f"  seed {seed}, {name}: {np.round(statistics[name][n, m], 3)}")

for n, patch in enumerate(PATCHES):
    for run in runs[n]:
        positions, charges = at_station(run, 0)
        off = abs(order(positions, charges, patch) - launched_order(patch))
        assert off <= ORDER_TOLERANCE / np.sqrt(len(charges)), (
            patch,
            off,
            len(charges),
        )
for run in runs[0]:  # the lattice that lasts has a scale: it must be in the range
    best = SCALES[order_at_scales(*at_station(run, STATIONS), PATCHES[0]).argmax()]
    print(f"patch {PATCHES[0]}: spacing at the exit {1 / best:.3f} of the launched one")
    assert SCALES[0] < best < SCALES[-1], best
left = statistics["order"][:, :, -1].mean(axis=1)
assert left[1] < left[0], left
