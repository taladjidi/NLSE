r"""
A noisy fluid between its linear and thermal limits
===================================================

Launch a fluid of light with noise on it, and two simple theories say what it
becomes. If the waves of the noise cross without acting on each other, each keeps
the energy it entered with: this is the linear limit, Bogoliubov's. If they trade
energy for long enough, every wave ends up with the same share: this is the thermal
limit. A real fluid lies between the two, and the vapour absorbs it on the way.

The page follows a 5 W beam alone through 20 cm of rubidium vapour and measures how
far it stands from each limit, with nothing fitted. It then goes to the 1 cm cell of
`Abuzarli et al. <https://arxiv.org/abs/2203.07399>`_, puts the noise on the beam
the way they did, and sets the coherence at the exit beside the one they measured.
The two do not agree everywhere; the last section says where.

alkalichi is installed by ``uv sync --group alkalichi``.
"""

import functools
import math
import typing

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _fluid_time import TURN, sound_speed_squared
from _held_fluid import (
    ATOMS_FACTOR,
    EDGE,
    POWER,
    RADIUS,
    SLAB,
    TO_INTENSITY,
    at_power,
    run_context,
)
from _output import (
    OUTPUT_DIR,
    VELOCITY_CHANGING_CROSS_SECTION,
    cache_path,
    cached_run,
)
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from NLSE import NLSE, NonlocalChi, Splitting
from scipy.constants import zero_Celsius
from scipy.special import expit, j0

matplotlib.style.use(_figures.STYLE)


class Cell(typing.NamedTuple):
    """A rubidium cell and the grid its beam is solved on."""

    temperature: float  # K
    detuning: float  # Hz from D2 F=2 -> F'=3
    length: float  # m
    points: int  # grid points a side
    substeps: int  # solver steps a slab
    top: float  # W/m^2, the table's highest intensity


# Hz, F'=1 to F'=3 of the 87Rb D2 line,
# https://steck.us/alkalidata/rubidium87numbers.pdf
HYPERFINE = 423.597e6
# "thesis": Abuzarli, https://theses.hal.science/tel-03967174v1, chapter 6
LONG = Cell(130 + zero_Celsius, -2e9, 0.2, 2048, 12, 3e7)
# the experiment's, its detuning counted from F'=1: thesis p. 144
SHORT = Cell(150 + zero_Celsius, -1.5e9 - HYPERFINE, 1e-2, 1024, 8, 1e7)

PIXEL = 8e-3 / 1024  # m, both grids' step
WAVELENGTH = 780.241e-9  # m, the D2 line
WAVENUMBER = TURN / WAVELENGTH  # rad/m, the light's
PRINT_DISTANCE = 0.2  # m, the pattern to the cell, thesis p. 143

# The long cell
CORRELATION = 25e-6  # m, the noise's sigma, https://arxiv.org/abs/2203.07399
STATIONS = (0, 1e-2, 2e-2, 4e-2, 8e-2, 12e-2, 16e-2, 20e-2)  # m, read there
# squares of the noise's rms over the field's; the experiment's are 0.022 to 0.64
VARIANCES = (0.022, 0.1, 0.35, 1.0)
WEAK = 1e-4  # the variance of the linear limit's run
SEED = 0  # of the noise the launch is checked with
LONG_DRAWS = 4  # of the noise in the long cell, seeds 0 to LONG_DRAWS - 1
REACH = 0.6e-3  # m, the disc read

# The limits
BAND_EDGES = np.geomspace(25e-6, 440e-6, 13)[2:]  # m, wavelength bins from 40 um
SPECTRUM_POINTS = 1024  # points a side of the quadratures' transforms

# The sound speed
SOUND_HALF = 4e-3  # m, half the side of the plane it is read on
SOUND_STEP = 2  # the sound speed is read on every SOUND_STEP-th point
RIPPLES = (70e-6, 100e-6, 200e-6, 400e-6, 800e-6)  # m, wavelengths it is read at

# The experiment's cell
WAIST = 1.8e-3  # m, the beam's, https://arxiv.org/abs/2203.07399
DRAWS = 8  # of the noise in the experiment's cell, seeds 0 to DRAWS - 1
# m, separations the exponent is fitted on; the experiment's fits go from 80 um to
# the light cone, 320 um at 20 rad (thesis p. 147-148)
FIT_RANGE = (75e-6, 300e-6)
COHERENCE_SPAN = 1.6  # g1 is read up to this many REACH
# W by nonlinear phase in rad: the experiment's (thesis fig. 6.5b), then the power
# that turns this vapour's axis by that phase
POWERS = {44: (0.53, 1.008), 20: (0.104, 0.274)}
POWER_NAMES = ("same power", "same phase")  # as the experiment's, in that order
# m by the correlation of the noise at the cell as the experiment fits it: that
# of the pattern it prints
PRINTED = {25e-6: 12.5e-6, 35e-6: 31.2e-6}
WEAK_POWER = 1e-5  # W, the weak beam's
PHASE_TOLERANCE = 0.03  # relative, of the turned phase
# Their exponents by (phase in rad, correlation in m) and variance, read off
# figures 2 and 3 and the supplement of https://arxiv.org/abs/2203.07399
MEASURED = {
    (44, 25e-6): {0.022: 0.13, 0.053: 0.315, 0.095: 0.57},
    (20, 25e-6): {0.022: 0.045, 0.053: 0.115, 0.095: 0.185},
    (20, 35e-6): {0.027: 0.085, 0.07: 0.33, 0.16: 0.55, 0.35: 0.845},
    (44, 35e-6): {0.027: 0.24, 0.07: 1.19, 0.16: 1.62, 0.35: 1.72, 0.64: 1.69},
}
DATA = OUTPUT_DIR.parent / "data" / "prethermal_coherence.csv"  # their g1
SHOWN_VARIANCES = (0.027, 0.07, 0.35)
SHOWN_CORRELATION = 35e-6  # m, of the curves beside theirs
SHOWN_PHASES = (20, 44)  # rad, panels a and b

# The closed form
CLOSED_FROM = 200  # rad/m, the lowest wavenumber summed
CLOSED_SPAN = 5  # the highest is CLOSED_SPAN / correlation: the noise is gone
CLOSED_WAVES = 6000  # wavenumbers summed
CLOSED_DEPTHS = 21  # depths the waves' phase is integrated on

# Checks
CHECKED_AT = 200e-6  # m, the separation of the check against the closed form
CHECK_TOLERANCE = 0.15  # relative: linear waves against the vapour
LAUNCH_TOLERANCE = 0.02  # of g1 at the launch
THERMAL_FLOOR = 0.3  # no run comes this near the thermal limit

# Kinds of runs, the first input of their keys
LONG_RUN, QUIET_RUN, NOISY_RUN = 0, 1, 2

IMAGINARY = 1j  # the imaginary unit
UM = 1e6  # um per m
CM = 1e2  # cm per m
EXPONENT_LIMITS = (0.003, 4)  # both axes of the exponents' panel
LIMITS_FIGSIZE = (_figures.TWO_COLUMNS, 4.0)  # inches
COHERENCE_FIGSIZE = (_figures.TWO_COLUMNS, 2.4)  # inches
LIMITS_GRID = (2, 6)  # three panels over two
SHOWN_DEPTHS = (2e-2, 8e-2, 20e-2)  # m, the top panels
WAVELENGTH_TICKS = (50, 100, 200, 400)  # um
SHARE_LIMITS = (1e-5, 1e3)  # of a wave's energy over its equal share
SEPARATION_LIMITS = (20, 420)  # um, of the coherence panels
SEPARATION_TICKS = (20, 50, 100, 200, 400)  # um
COHERENCE_PANELS = 3  # one a phase, then the exponents
KEY_COLUMNS = 6  # of their legend
COHERENCE_TOP = 1.05  # top of the coherence panels
MEASURED_EVERY = 2  # one marker every MEASURED_EVERY-th measured point
MARKER_SIZE = 3  # points, of the measured g1

context = run_context("prethermal_fluid.py")


def kept_run(inputs, run, *args):
    """Return a run, from disk if it is kept.

    Args:
        inputs (tuple): The kind of run, then every number it depends on.
        run (callable): Returns the run's results as a dict of arrays.
        *args: What ``run`` takes.

    Returns:
        dict: As ``run`` returns it.
    """
    path = cache_path("prethermal_fluid", inputs, context)
    return cached_run(path, run, *args)


# %%
# The noise
# ---------
#
# The experiment prints a random phase on the beam with a light modulator, 20 cm before
# the cell (`M. Abuzarli's thesis <https://theses.hal.science/tel-03967174v1>`_, p.
# 143). The phase is Gaussian, and its correlation falls as :math:`\exp(-s^2 /
# 4\sigma^2)` with the distance :math:`s`. Free space then turns part of the phase into
# intensity, so the fluid receives both. The strength of the noise is
# :math:`\varepsilon^2`, the power it scatters over the power left in the beam; the
# variance of the phase is :math:`\ln(1 + \varepsilon^2)`.
#
# Free space leaves the first-order coherence of a flat beam as it was printed,
#
# .. math:: g_1(s) = \exp\left[-\ln(1 + \varepsilon^2)
#    \left(1 - e^{-s^2/4\sigma^2}\right)\right],
#
# which checks the launch.


def phase_pattern(strength, correlation, seed, points):
    """Return a Gaussian random phase of a given strength and correlation.

    Its variance is ``ln(1 + strength)`` and its correlation
    ``exp(-r^2 / (4 correlation^2))``.

    Args:
        strength (float): The power it scatters over the power left in the beam.
        correlation (float): The noise's sigma in m.
        seed (int): The generator's seed.
        points (int): Grid points a side.

    Returns:
        ndarray: The phase in rad.
    """
    rng = np.random.default_rng(seed)
    shape = (points, points)
    white = rng.normal(size=shape) + IMAGINARY * rng.normal(size=shape)
    k = TURN * np.fft.fftfreq(points, PIXEL)
    smoothing = np.exp(-np.add.outer(k**2, k**2) * correlation**2 / 2)
    field = np.fft.ifft2(np.fft.fft2(white) * smoothing)
    unit = field / np.sqrt(np.mean(np.abs(field) ** 2))
    return math.sqrt(2 * math.log1p(strength)) * unit.real


def carried(field):
    """Return a field after PRINT_DISTANCE of free space, periodic.

    Args:
        field (ndarray): The field on a square grid of step PIXEL.

    Returns:
        ndarray: The field, complex128.
    """
    q = TURN * np.fft.fftfreq(len(field), PIXEL)
    phase = np.add.outer(q**2, q**2) * PRINT_DISTANCE / (2 * WAVENUMBER)
    return np.fft.ifft2(np.fft.fft2(field) * np.exp(-IMAGINARY * phase))


def entrance_coherence(separation, variance, correlation):
    """Return g1 of the printed phase.

    Args:
        separation (ndarray): Distances in m.
        variance (float): The noise's variance over the field's.
        correlation (float): The noise's sigma in m.

    Returns:
        ndarray: g1.
    """
    kept = np.exp(-(separation**2) / (2 * correlation) ** 2)
    return np.exp(-math.log1p(variance) * (1 - kept))


def launch_gap():
    """Return how far the launched g1 is from the exact one, at most.

    A flat beam with the noise of variance 1 is carried to the cell; g1 is read
    over the whole periodic window along x and y, up to REACH.

    Returns:
        float: The largest gap.
    """
    phase = phase_pattern(1, CORRELATION, SEED, LONG.points)
    field = carried(np.exp(IMAGINARY * phase))
    correlated = np.fft.ifft2(np.abs(np.fft.fft2(field)) ** 2)
    g1 = np.abs(correlated) / np.abs(correlated[0, 0])
    lags = math.floor(REACH / PIXEL) + 1
    exact = entrance_coherence(np.arange(lags) * PIXEL, 1, CORRELATION)
    return max(np.abs(line[:lags] - exact).max() for line in (g1[0], g1[:, 0]))


gap = launch_gap()
print(f"launch: g1 is within {gap:.4f} of the exact form up to {REACH * UM:.0f} um")
assert gap <= LAUNCH_TOLERANCE, gap

# %%
# The vapour
# ----------
#
# The atoms carry the state the light gave them as they fly, so a short ripple moves the
# index less than a long one: where the experiment's 0.53 W beam below enters its cell,
# a ripple of 100 µm gets 0.4 of what one of 800 µm does. The sound speed is therefore
# read for each wavelength, and in the beam itself: a small ripple is put on its
# intensity and the change of the index is read at the centre. Fresh atoms come in from
# the dark round the beam, so the answer is larger than that of an endless flat fluid.


@functools.cache
def vapour(cell):
    """Return a cell's pumping table and its atoms' transport, with no wall.

    Args:
        cell (Cell): The cell.

    Returns:
        tuple: ``(PumpingTable, Transport)``.
    """
    table = build_pumping_table(cell.temperature, cell.detuning, intensity_max=cell.top)
    transport = default_transport(
        table, math.inf, velocity_changing_cross_section=VELOCITY_CHANGING_CROSS_SECTION
    )
    return table, transport


def medium(cell, x):
    """Return the vapour on a periodic plane.

    Args:
        cell (Cell): The cell.
        x (ndarray): The plane's coordinates along each side in m.

    Returns:
        NonlocalMedium: The vapour.
    """
    table, transport = vapour(cell)
    return nonlocal_medium(plane_grid(x, x, math.inf), table, transport)


def crossed(field, cell, callback=None, callback_args=()):
    """Propagate a field through a cell.

    Args:
        field (ndarray): The field at the entrance on the cell's grid, in V/m.
        cell (Cell): The cell.
        callback (callable): Passed to ``out_field``; None by default.
        callback_args (tuple): What it takes after the solver's arguments.

    Returns:
        ndarray: The exit field, complex64.
    """
    table, _ = vapour(cell)
    power = float(np.sum(np.abs(field) ** 2) * PIXEL**2 * TO_INTENSITY)
    simu = NLSE(
        alpha=0,
        power=power,
        window=cell.points * PIXEL,
        n2=0,
        V=None,
        L=cell.length,
        NX=cell.points,
        NY=cell.points,
        wvl=table.wavelength,
    )
    atoms = medium(cell, simu.X[::ATOMS_FACTOR])
    out = NonlocalChi(atoms, slab_length=SLAB).out_field(
        simu,
        field.astype(np.complex64),
        cell.length,
        normalize=False,
        delta_z=SLAB / cell.substeps,
        splitting=Splitting.STRANG,
        callback=callback,
        callback_args=callback_args,
    )
    return simu.to_numpy(out)


def crop(field, half):
    """Return the centred square of a field that reaches ``half`` from the axis.

    Args:
        field (ndarray): A field on a square grid of step PIXEL.
        half (float): Half the side in m.

    Returns:
        ndarray: The square.
    """
    centre, reach = len(field) // 2, math.ceil(half / PIXEL)
    return field[centre - reach : centre + reach, centre - reach : centre + reach]


def disc_weight(side, step):
    """Return the weight of the disc read: a Hann window of radius REACH.

    Args:
        side (int): Points a side of the square, centred on the axis.
        step (int): Their spacing in PIXEL.

    Returns:
        ndarray: ``cos^2(pi r / 2 REACH)`` within REACH, 0 outside.
    """
    x = (np.arange(side) - side // 2) * step * PIXEL
    r = np.hypot(x, x[:, None])
    return np.where(r < REACH, np.cos(np.pi * r / (2 * REACH)) ** 2, 0)


def sounds(cell, intensity):
    """Return the sound speed of a beam at each of the RIPPLES.

    Args:
        cell (Cell): The cell.
        intensity (ndarray): The beam's intensity on the cell's grid in W/m^2.

    Returns:
        ndarray: ``c_s^2 / c^2`` at each ripple.
    """
    plane = crop(intensity, SOUND_HALF)[::SOUND_STEP, ::SOUND_STEP].astype(float)
    side = len(plane)
    x = (np.arange(side) - side // 2) * SOUND_STEP * PIXEL
    atoms = medium(cell, x)
    weight = disc_weight(side, SOUND_STEP)
    return np.array(
        [
            sound_speed_squared(atoms, plane, np.cos(TURN * x / ripple), weight)
            for ripple in RIPPLES
        ]
    )


# %%
# The long cell
# -------------
#
# The fluid is a flat disc of 1 mm radius that carries 5 W, 2 GHz below the D2 line,
# in a cell at 130 °C. Nothing holds it. Four draws of the noise are launched, each at
# four strengths and once so weak that its waves cannot act on each other.


def long_launch(variance, seed):
    """Return the flat beam as it enters the long cell.

    Args:
        variance (float): The noise's variance over the field's; 0 for none.
        seed (int): The draw's; unused without noise.

    Returns:
        ndarray: The field in V/m, complex128.
    """
    points = LONG.points
    x = (np.arange(points) - points // 2) * PIXEL
    disc = np.sqrt(expit((RADIUS - np.hypot(x, x[:, None])) / (EDGE * RADIUS)))
    if variance:
        phase = phase_pattern(variance, CORRELATION, seed, points)
        disc = disc * carried(np.exp(IMAGINARY * phase))
    return at_power(disc.astype(np.complex128), POWER, PIXEL)


def read_station(field, z, kept):
    """Read the beam at a station.

    Args:
        field (ndarray): The field there.
        z (float): Its position in m.
        kept (dict): Lists ``z``, ``fields``, ``transmission`` and ``intensity``
            (None unless the sound speed is to be read), appended to, and
            ``launched``, the sum of the launched field's squared modulus.
    """
    squared = np.abs(field) ** 2
    kept["z"].append(z)
    kept["fields"].append(crop(field, REACH).copy())
    kept["transmission"].append(squared.sum(dtype=np.float64) / kept["launched"])
    if kept["intensity"] is not None:
        kept["intensity"].append(TO_INTENSITY * squared)


def keep_station(simu, A, z, i, kept):
    """Callback: read the beam at the first step that reaches each station.

    Args:
        simu (NLSE): The solver.
        A (array): The field after the step.
        z (float): The position after the step in m.
        i (int): The step's index; unused, the callback's signature.
        kept (dict): As ``read_station`` takes it.
    """
    reached = len(kept["z"])
    half_step = SLAB / LONG.substeps / 2
    if reached == len(STATIONS) or float(z) < STATIONS[reached] - half_step:
        return
    read_station(simu.to_numpy(A).astype(np.complex64), float(z), kept)


def long_run(variance, seed):
    """Follow the flat beam through the long cell.

    Args:
        variance (float): The noise's variance over the field's; 0 for none.
        seed (int): The draw's; unused without noise.

    Returns:
        dict: ``z``, ``fields`` at ``(station, side, side)`` and
        ``transmission``; without noise also ``sounds`` at
        ``(station, ripple)``.
    """
    print(f"run: long cell, variance {variance:g}, draw {seed}", flush=True)
    field = long_launch(variance, seed).astype(np.complex64)
    intensities = None if variance else []
    kept = {
        "z": [],
        "fields": [],
        "transmission": [],
        "intensity": intensities,
        "launched": np.sum(np.abs(field) ** 2, dtype=np.float64),
    }
    read_station(field, 0.0, kept)
    crossed(field, LONG, keep_station, (kept,))
    run = {name: np.array(kept[name]) for name in ("z", "fields", "transmission")}
    if intensities is not None:
        run["sounds"] = np.stack([sounds(LONG, intensity) for intensity in intensities])
    return run


quiet_long = kept_run((LONG_RUN, 0, 0), long_run, 0, 0)
long_runs = {
    variance: [
        kept_run((LONG_RUN, variance, seed), long_run, variance, seed)
        for seed in range(LONG_DRAWS)
    ]
    for variance in (WEAK, *VARIANCES)
}

# %%
# The two limits
# --------------
#
# Divide the field by that of the beam without noise. What is left is one plus a
# small wave: its real part :math:`u` is the density's, its imaginary part :math:`v`
# the phase's. A wave of wavenumber :math:`q` holds the energy
#
# .. math:: \left(E + 2 k c_s^2\right) u^2 + E\,v^2, \qquad E = \frac{q^2}{2k},
#
# with :math:`k` the light's wavenumber and :math:`c_s` the sound speed over that of
# light. The linear limit is the very weak run. The thermal limit takes the energy the
# run holds at that depth and shares it equally between :math:`u`, :math:`v` and all
# the waves between 40 and 440 µm, the range read here. The energies are averaged over
# the four draws. The distance to a limit is the share of the energy one would have to
# move to reach it: 0 on the limit, 1 when nothing is where it should be.


def quadratures(field, smooth, weight):
    """Return the transforms of the two quadratures of a noisy field.

    Args:
        field (ndarray): The noisy field.
        smooth (ndarray): The field without noise.
        weight (ndarray): The disc read.

    Returns:
        ndarray: Of u then v, ``(2, SPECTRUM_POINTS ** 2)``, for a field of
        total power 1 over the smooth one.
    """
    u = field.astype(np.complex128) / smooth
    mean = (u * weight).sum() / weight.sum()
    power = (np.abs(u) ** 2 * weight).sum() / weight.sum()
    u = u * mean.conj() / abs(mean) / math.sqrt(power)
    size = (SPECTRUM_POINTS, SPECTRUM_POINTS)
    return np.stack(
        [
            np.fft.fft2((s - (s * weight).sum() / weight.sum()) * weight, size).ravel()
            for s in (u.real, u.imag)
        ]
    )


def wave_bands():
    """Return the waves of the transforms and the wavelength band of each.

    Returns:
        tuple: Each wave's wavelength in m, and its band from 1 to the number of
        bands, 0 or one more outside BAND_EDGES.
    """
    q = np.fft.fftfreq(SPECTRUM_POINTS, PIXEL)
    frequency = np.hypot(q, q[:, None]).ravel()
    frequency[0] = np.finfo(float).tiny  # the mean, past every band
    return 1 / frequency, np.digitize(1 / frequency, BAND_EDGES)


def banded(values, bands):
    """Return the sum of the waves' values in each band.

    Args:
        values (ndarray): One value a wave.
        bands (ndarray): Each wave's band, as ``wave_bands`` returns it.

    Returns:
        ndarray: One sum a band.
    """
    return np.bincount(bands, values, len(BAND_EDGES) + 1)[1 : len(BAND_EDGES)]


def wave_costs(wavelengths, speeds):
    """Return what a wave's energy costs in u^2 and in v^2.

    Args:
        wavelengths (ndarray): Each wave's in m.
        speeds (ndarray): c_s^2 / c^2 at RIPPLES.

    Returns:
        tuple: ``E + 2 k c_s^2`` and ``E`` in rad/m.
    """
    energy = (TURN / wavelengths) ** 2 / (2 * WAVENUMBER)
    speed = np.interp(np.log(wavelengths), np.log(RIPPLES), speeds)
    return energy + 2 * WAVENUMBER * speed, energy


def moved(energies, limit):
    """Return the share of the energy to move from one spectrum to the other.

    Args:
        energies (ndarray): Energy at ``(..., quadrature, band)``.
        limit (ndarray): That of the limit.

    Returns:
        ndarray: From 0 to 1, over the leading axes.
    """
    axes = (-2, -1)
    gap = energies / energies.sum(axis=axes, keepdims=True)
    gap = gap - limit / limit.sum(axis=axes, keepdims=True)
    return np.abs(gap).sum(axis=axes) / 2


def station_energies(noisy, weak, smooth, speeds):
    """Return the energies of the waves at one station.

    Args:
        noisy (ndarray): The noisy run's field there.
        weak (ndarray): The very weak run's.
        smooth (ndarray): The run's without noise.
        speeds (ndarray): c_s^2 / c^2 there at RIPPLES.

    Returns:
        tuple: The energies of the run and of the very weak run at
        ``(quadrature, band)``, and the overlap of their waves.
    """
    weight = disc_weight(len(smooth), 1)
    wavelengths, bands = wave_bands()
    costs = wave_costs(wavelengths, speeds)
    run = quadratures(noisy, smooth, weight)
    linear = quadratures(weak, smooth, weight)
    got, line = (
        np.stack([banded(c * np.abs(t) ** 2, bands) for c, t in zip(costs, waves)])
        for waves in (run, linear)
    )
    crossed_energy = sum(
        banded(c * (s * w.conj()).real, bands).sum()
        for c, s, w in zip(costs, run, linear)
    )
    overlap = crossed_energy / math.sqrt(got.sum() * line.sum())
    return got, line, overlap


def limits(noisy, weak, quiet):
    """Measure how far a run stands from each limit at each station.

    Args:
        noisy (list): The noisy runs, one a draw.
        weak (list): The very weak runs, likewise.
        quiet (dict): The run without noise.

    Returns:
        dict: At each station, ``run`` and ``linear``, the mean energies at
        ``(station, quadrature, band)``; ``equal``, the equal share, not scaled,
        at ``(quadrature, band)``; ``to_linear``, ``to_thermal``, ``apart``
        (between the limits) and ``overlap`` of the run's waves with the linear
        limit's; ``one_to_linear`` and ``one_to_thermal``, each draw's own
        distances at ``(draw, station)``.
    """
    found = [
        [
            station_energies(*fields)
            for fields in zip(
                each["fields"], weakly["fields"], quiet["fields"], quiet["sounds"]
            )
        ]
        for each, weakly in zip(noisy, weak, strict=True)
    ]
    got, line, overlap = (
        np.array(part) for part in zip(*(zip(*draw) for draw in found))
    )
    count = banded(np.ones(SPECTRUM_POINTS**2), wave_bands()[1])
    equal = np.stack([count, count])
    run, linear = got.mean(axis=0), line.mean(axis=0)
    return {
        "run": run,
        "linear": linear,
        "equal": equal,
        "to_linear": moved(run, linear),
        "to_thermal": moved(run, equal),
        "apart": moved(linear, equal),
        "overlap": overlap.mean(axis=0),
        "one_to_linear": moved(got, line),
        "one_to_thermal": moved(got, equal),
    }


def shares(energies, reference):
    """Return a wave's energy over its equal share, by band.

    Args:
        energies (ndarray): Of each quadrature and band.
        reference (ndarray): The equal share's, likewise.

    Returns:
        ndarray: One ratio a band.
    """
    return (
        energies.sum(axis=0)
        / energies.sum()
        / (reference.sum(axis=0) / reference.sum())
    )


def shares_panel(ax, distances, station):
    """Draw the energy of a wave over its equal share at one depth.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        distances (dict): ``limits`` of each variance's run.
        station (int): The depth's station.
    """
    middles = np.sqrt(BAND_EDGES[1:] * BAND_EDGES[:-1]) * UM
    for variance, measured in distances.items():
        got, line = measured["run"][station], measured["linear"][station]
        ax.loglog(middles, shares(got, measured["equal"]), label=f"{variance:g}")
    ax.loglog(
        middles,
        shares(line, measured["equal"]),
        color="black",
        ls="--",
        label="linear",
    )
    ax.axhline(1, color="gray", label="thermal")
    ax.set_xticks(WAVELENGTH_TICKS, [f"{w}" for w in WAVELENGTH_TICKS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(ylim=SHARE_LIMITS, xlabel="wavelength (µm)")
    ax.set_title(f"{STATIONS[station] * CM:g} cm")


def distance_panel(ax, z, distances, name):
    """Draw the distance to one limit along the cell.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        z (ndarray): The stations' positions in m.
        distances (dict): ``limits`` of each variance's run.
        name (str): ``linear`` or ``thermal``.
    """
    for variance, measured in distances.items():
        ax.plot(z * CM, measured[f"to_{name}"], label=f"{variance:g}")
    if name == "thermal":
        ax.plot(z * CM, measured["apart"], color="black", ls="--")
    ax.set(ylim=(0, 1), xlabel="depth in the cell (cm)")
    ax.set_ylabel(f"distance to the {name} limit")


def limits_figure(z, distances):
    """Draw the spectra at three depths and the distances along the cell.

    Args:
        z (ndarray): The stations' positions in m.
        distances (dict): ``limits`` of each variance's run.
    """
    fig, whole = plt.subplots(figsize=LIMITS_FIGSIZE)
    whole.remove()  # the panels come from a grid
    grid = fig.add_gridspec(*LIMITS_GRID)
    top = [
        fig.add_subplot(grid[0, 2 * i : 2 * i + 2]) for i in range(len(SHOWN_DEPTHS))
    ]
    for ax, depth in zip(top, SHOWN_DEPTHS, strict=True):
        shares_panel(ax, distances, int(np.argmin(np.abs(z - depth))))
    top[0].set_ylabel("energy of a wave / equal share")
    bottom = [fig.add_subplot(grid[1, 3 * i : 3 * i + 3]) for i in range(2)]
    for ax, name in zip(bottom, ("linear", "thermal"), strict=True):
        distance_panel(ax, z, distances, name)
    fig.legend(
        *top[0].get_legend_handles_labels(),
        title="noise ε², and the two limits",
        loc="outside lower center",
        ncols=len(VARIANCES) + 2,
    )
    _figures.letter_panels([*top, *bottom])


distances = {v: limits(long_runs[v], long_runs[WEAK], quiet_long) for v in VARIANCES}
limits_figure(quiet_long["z"], distances)
plt.show()

# %%
# The weakest noise stays closest to the linear limit: within 0.12 of it down to 8 cm,
# then 0.27 at the exit. The stronger ones leave it in the first centimetre and go part
# of the way: at 4 cm the strongest stands 0.37 from the linear limit and 0.44 from the
# thermal one. None reaches the thermal limit. Past 4 cm they all move away from it,
# while the vapour takes the light: 40 % is gone at 8 cm and 84 % at the exit.
#
# One draw alone is off from these distances by up to 0.09 down to 12 cm, and by up to
# 0.20 deeper, where a few long waves hold most of the energy. The thermal limit also
# depends on the shortest wave it is given: from 65 µm up instead of 40, the strongest
# noise comes to 0.32 of it at 4 cm. With all the longer waves included, no distance
# moves by more than 0.08. Under 60 µm at 20 cm, the rise of the linear limit is the
# rounding of single precision.
#
# The experiment's cell
# ---------------------
#
# The experiment sends a Gaussian beam of 1.8 mm waist through 1 cm of vapour at 150 °C,
# 1.5 GHz below the line F = 2 → F' = 1. Chapter 6 of the thesis gives what the paper
# leaves out. The two beams whose coherence is shown carry 0.53 and 0.104 W and gather
# 44 and 20 rad of nonlinear phase.
#
# The vapour of this page turns the axis less: 31 and 9 rad at those powers. Its
# transmission is closer, 46 % at 0.53 W where the thesis has 50 % at 0.56 W. One number
# of the vapour is not known well, how readily a collision between atoms changes their
# velocity; the page takes the value fitted on another cell of the group. In runs not
# shown here, at 148 °C, eight times that value adds 6 and 3 rad where 15 and 12 are
# missing. Each setting is therefore run twice: at the experiment's power, and at the
# power that gives its phase, 1.0 and 0.27 W.
#
# The experiment prints noise of 12.5 and 31.2 µm and finds 25 and 35 µm at the cell:
# part of the light the pattern scatters leaves the beam on the way, and the correlation
# grows. The page prints the same two lengths, which free space brings to 23 and 37 µm.
# The strength :math:`\varepsilon_p^2` it prints is the one that leaves the measured
# :math:`\varepsilon^2` at the centre of the beam. The thesis also gives the phase
# printed, 2 to 18 % of a turn. Taken as an rms value, it leaves by the same rule 0.4 to
# 1.1 times the measured noise for the patterns of 2 to 5 %, and 1.3 to 2.9 times for
# those of 8 to 18 %.
#
# For weak noise the coherence at the exit has a closed form. Each wave enters with
# the :math:`u` and :math:`v` that free space gave it, and turns by
# :math:`\theta = \int \sqrt{E (E + 2 k c_s^2)}\,\mathrm{d}z` in the cell while
# :math:`c_s` falls with the light. The waves then add up to
#
# .. math:: g_1(s) = \exp\left[-\ln(1 + \varepsilon_p^2) \int 2 q \sigma^2
#    e^{-q^2\sigma^2 - 2 (qD/kw)^2} \left(u^2 + v^2\right)
#    \left(1 - J_0(qs)\right) \mathrm{d}q\right].
#
# with :math:`\sigma` the printed length. The second term of the exponent is the
# scattered light that leaves the beam of waist :math:`w` over the :math:`D` = 20 cm
# before the cell. Nothing is fitted.


def printed_strength(variance, correlation):
    """Return the strength to print for ``variance`` to be left at the beam's centre.

    The scattered light leaves the beam on the way to the cell.

    Args:
        variance (float): The noise's variance over the field's at the centre.
        correlation (float): The printed sigma in m.

    Returns:
        float: The printed pattern's strength.
    """
    walked = PRINT_DISTANCE / (WAVENUMBER * WAIST * correlation)
    return variance * (1 + 2 * walked**2)


def short_beam(power):
    """Return the Gaussian beam as it is printed on, PRINT_DISTANCE before the cell.

    Args:
        power (float): Its power in W.

    Returns:
        ndarray: The field in V/m, complex128.
    """
    x = (np.arange(SHORT.points) - SHORT.points // 2) * PIXEL
    shape = np.exp(-np.add.outer(x**2, x**2) / WAIST**2)
    return at_power(shape.astype(np.complex128), power, PIXEL)


def follow_axis(simu, A, z, i, axis):
    """Callback: keep the field on the axis after each step.

    Args:
        simu (NLSE): The solver.
        A (array): The field after the step.
        z (float): The position after the step; unused, the callback's signature.
        i (int): The step's index; unused likewise.
        axis (list): The field on the axis so far, appended to.
    """
    centre = SHORT.points // 2
    axis.append(complex(simu.to_numpy(A)[centre, centre]))


def turned_beam(field):
    """Cross the short cell and count the turns of the axis.

    Args:
        field (ndarray): The field at the entrance in V/m.

    Returns:
        tuple: The exit field, and the axis' phase there over that after the
        first step, in rad.
    """
    axis = []
    out = crossed(field, SHORT, follow_axis, (axis,))
    phase = np.unwrap(np.angle(axis))
    return out, phase[-1] - phase[0]


def quiet_short(power):
    """Cross the short cell without noise.

    Args:
        power (float): The beam's power in W.

    Returns:
        dict: ``exit`` (the field within REACH), ``sounds`` at
        ``(entrance and exit, ripple)``, ``turned`` (the axis' phase over a weak
        beam's, rad) and ``transmission`` of the whole beam.
    """
    print(f"run: short cell, {power:g} W, quiet", flush=True)
    launched = carried(short_beam(power))
    out, turned = turned_beam(launched)
    _, weak = turned_beam(carried(short_beam(WEAK_POWER)))
    intensities = [TO_INTENSITY * np.abs(f) ** 2 for f in (launched, out)]
    return {
        "exit": crop(out, REACH).copy(),
        "sounds": np.stack([sounds(SHORT, i) for i in intensities]),
        "turned": turned - weak,
        "transmission": intensities[1].sum() / intensities[0].sum(),
    }


def coherence(ratio):
    """Return g1 against separation in the disc of REACH.

    All pairs of points within the disc, over all directions, over its value at
    separation 0.

    Args:
        ratio (ndarray): The noisy field over the quiet one, within REACH.

    Returns:
        ndarray: g1 at separations of 0, PIXEL, ... up to COHERENCE_SPAN REACH.
    """
    side = len(ratio)
    x = (np.arange(side) - side // 2) * PIXEL
    disc = np.hypot(x, x[:, None]) < REACH
    padded = (2 * side, 2 * side)
    lag = np.fft.fftfreq(2 * side, 1 / (2 * side))  # in PIXEL
    which = np.rint(np.hypot(lag, lag[:, None])).astype(int).ravel()
    lags = int(COHERENCE_SPAN * REACH / PIXEL)
    sums = []
    for values in (ratio.astype(np.complex128) * disc, disc):
        spectrum = np.abs(np.fft.fft2(values, padded)) ** 2
        auto = np.fft.ifft2(spectrum).real.ravel()
        sums.append(np.bincount(which, auto)[:lags])
    g1 = sums[0] / sums[1]
    return g1 / g1[0]


def noisy_short(power, correlation, variances, exit_field):
    """Cross the short cell with noise, DRAWS draws of each strength.

    Args:
        power (float): The beam's power in W.
        correlation (float): The noise's sigma in m.
        variances (tuple): The noise's variances over the field's.
        exit_field (ndarray): The quiet run's exit within REACH.

    Returns:
        dict: ``g1`` at ``(variance, draw, separation)``.
    """
    print(
        f"run: short cell, {power:g} W, {correlation * UM:g} um",
        flush=True,
    )
    beam = short_beam(power)
    g1 = []
    for variance in variances:
        strength = printed_strength(variance, correlation)
        draws = []
        for seed in range(DRAWS):
            phase = phase_pattern(strength, correlation, seed, SHORT.points)
            field = carried(beam * np.exp(IMAGINARY * phase))
            out = crossed(field, SHORT)
            draws.append(coherence(crop(out, REACH) / exit_field))
        g1.append(draws)
    return {"g1": np.array(g1)}


def exponent(separation, g1):
    """Return the exponent of g1's power law over FIT_RANGE.

    Args:
        separation (ndarray): Distances in m.
        g1 (ndarray): g1 at each.

    Returns:
        float: Minus the log-log slope.
    """
    fit = (separation >= FIT_RANGE[0]) & (separation <= FIT_RANGE[1]) & (g1 > 0)
    return -np.polyfit(np.log(separation[fit]), np.log(g1[fit]), 1)[0]


def bogoliubov(separation, variance, correlation, speeds):
    """Return g1 at the exit of the short cell for waves that do not interact.

    Args:
        separation (ndarray): Distances in m.
        variance (float): The noise's variance over the field's.
        correlation (float): The noise's sigma in m.
        speeds (ndarray): c_s^2 / c^2 at ``(entrance and exit, ripple)``.

    Returns:
        ndarray: g1.
    """
    q = np.linspace(CLOSED_FROM, CLOSED_SPAN / correlation, CLOSED_WAVES)
    energy = q**2 / (2 * WAVENUMBER)
    first, last = (
        energy
        + 2 * WAVENUMBER * np.interp(np.log(TURN / q), np.log(RIPPLES), ripple_speeds)
        for ripple_speeds in speeds
    )
    depth = np.linspace(0, 1, CLOSED_DEPTHS)[:, None]
    frequency = np.sqrt(energy * (first + (last - first) * depth))
    theta = SHORT.length * np.trapezoid(frequency, depth, axis=0)
    # u and v as free space left them, then turned by theta
    a = (first / energy) ** 0.25 * np.sin(energy * PRINT_DISTANCE)
    b = (energy / first) ** 0.25 * np.cos(energy * PRINT_DISTANCE)
    u = (energy / last) ** 0.25 * (a * np.cos(theta) + b * np.sin(theta))
    v = (last / energy) ** 0.25 * (b * np.cos(theta) - a * np.sin(theta))
    walked = q * PRINT_DISTANCE / (WAVENUMBER * WAIST)
    spectrum = 2 * q * correlation**2 * (u**2 + v**2)
    spectrum *= np.exp(-((q * correlation) ** 2) - 2 * walked**2)
    missing = np.trapezoid(spectrum * (1 - j0(np.outer(separation, q))), q, axis=1)
    return np.exp(-math.log1p(printed_strength(variance, correlation)) * missing)


def short_case(phase, correlation, power, quiet):
    """Return the vapour's and the closed form's coherence of one setting.

    Args:
        phase (int): The nonlinear phase in rad.
        correlation (float): The noise's sigma at the cell in m, as MEASURED's.
        power (float): The beam's power in W.
        quiet (dict): The quiet run at that power.

    Returns:
        dict: ``separation``; then by variance ``draws`` (g1 of each), ``g1``
        (their mean), ``closed``, ``exponent`` and ``closed_exponent``.
    """
    printed = PRINTED[correlation]
    variances = tuple(MEASURED[phase, correlation])
    run = kept_run(
        (NOISY_RUN, power, printed, *variances),
        noisy_short,
        power,
        printed,
        variances,
        quiet["exit"],
    )
    separation = np.arange(run["g1"].shape[-1]) * PIXEL
    draws = dict(zip(variances, run["g1"]))
    g1 = {v: each.mean(axis=0) for v, each in draws.items()}
    closed = {v: bogoliubov(separation, v, printed, quiet["sounds"]) for v in variances}
    return {
        "separation": separation,
        "draws": draws,
        "g1": g1,
        "closed": closed,
        "exponent": {v: exponent(separation, g1[v]) for v in variances},
        "closed_exponent": {v: exponent(separation, closed[v]) for v in variances},
    }


def weak_ratio(case):
    """Return 1 - g1 at CHECKED_AT over the closed form's, at the weakest noise.

    Args:
        case (dict): As ``short_case`` returns it.

    Returns:
        float: The mean over the draws over the closed form.
    """
    weakest = min(case["draws"])
    ran = np.mean(
        [
            1 - np.interp(CHECKED_AT, case["separation"], g1)
            for g1 in case["draws"][weakest]
        ]
    )
    return ran / (
        1 - np.interp(CHECKED_AT, case["separation"], case["closed"][weakest])
    )


quiet_runs = {
    (phase, power): kept_run((QUIET_RUN, power), quiet_short, power)
    for phase, powers in POWERS.items()
    for power in powers
}
cases = {
    (phase, correlation, power): short_case(
        phase, correlation, power, quiet_runs[phase, power]
    )
    for phase, correlation in MEASURED
    for power in POWERS[phase]
}

# %%
# The numbers
# -----------
#
# The values behind the figures, and the checks: at the power chosen for it, the axis
# turns by the experiment's phase; at the weakest noise of each setting :math:`1 - g_1`
# at 200 µm is within 15 % of the closed form; in the long cell the weakest noise is
# nearer the linear than the thermal limit at every depth, and no run comes within 0.3
# of the thermal one.


def print_distances(z, transmission, distances):
    """Print the long cell's table.

    Args:
        z (ndarray): The stations' positions in m.
        transmission (ndarray): Of the beam without noise at each.
        distances (dict): ``limits`` of each variance's run.
    """
    print("distance to the linear / thermal limit, and overlap with the linear")
    names = "".join(f"{f'ε² {v:g}':>18}" for v in distances)
    print(f" z (cm)   T  {names}   one draw off by")
    for n, depth in enumerate(z):
        cells = "".join(
            f"   {m['to_linear'][n]:.2f}/{m['to_thermal'][n]:.2f} {m['overlap'][n]:5.2f}"
            for m in distances.values()
        )
        linear, thermal = (
            max(
                np.abs(m[f"one_to_{name}"][:, n] - m[f"to_{name}"][n]).max()
                for m in distances.values()
            )
            for name in ("linear", "thermal")
        )
        print(
            f"{depth * CM:6.0f}  {transmission[n]:.2f} {cells}"
            f"   {linear:.2f}/{thermal:.2f}"
        )


def print_exponents(cases):
    """Print the short cell's table.

    Args:
        cases (dict): By (phase, correlation, power), as ``short_case``
            returns them.
    """
    names = " ".join(f"{name:>11}" for name in POWER_NAMES)
    print(f"exponent of g1 {'vapour':>36}{'closed form':>24}")
    print(f"setting            ε²   measured {names} {names}")
    for (phase, correlation), measured in MEASURED.items():
        for variance, theirs in measured.items():
            both = [cases[phase, correlation, power] for power in POWERS[phase]]
            ran = " ".join(f"{c['exponent'][variance]:11.3f}" for c in both)
            closed = " ".join(f"{c['closed_exponent'][variance]:11.3f}" for c in both)
            print(
                f"{phase} rad {correlation * UM:.0f} um {variance:7.3f}"
                f" {theirs:9.3f} {ran} {closed}"
            )


def measured_curve(phase, variance):
    """Return the measured g1 of the 35 um noise.

    Args:
        phase (int): The nonlinear phase in rad.
        variance (float): The noise's variance over the field's.

    Returns:
        tuple: Separations in m and g1.
    """
    rows = np.loadtxt(DATA, delimiter=",", comments="#")
    chosen = rows[(rows[:, 0] == phase) & (rows[:, 1] == variance)]
    return chosen[:, 2], chosen[:, 3]


z = quiet_long["z"]
print_distances(z, quiet_long["transmission"], distances)
for (phase, power), quiet in quiet_runs.items():
    print(
        f"{phase} rad, {power:g} W: axis turned {quiet['turned']:.2f} rad,"
        f" transmission {quiet['transmission']:.2f}"
    )
print_exponents(cases)
for phase in SHOWN_PHASES:
    for variance in SHOWN_VARIANCES:
        ours = exponent(*measured_curve(phase, variance))
        quoted = MEASURED[phase, SHOWN_CORRELATION][variance]
        print(
            f"{phase} rad, {variance:g}: the measured curve falls as {ours:.2f}"
            f" over the page's range, {quoted:g} quoted"
        )
ratios = {key: weak_ratio(case) for key, case in cases.items()}
for (phase, correlation, power), ratio in ratios.items():
    print(
        f"{phase} rad, {correlation * UM:.0f} um, {power:g} W:"
        f" 1 - g1 at {CHECKED_AT * UM:.0f} um over the closed form's {ratio:.3f}"
    )

for phase, (_, power) in POWERS.items():
    turned = quiet_runs[phase, power]["turned"]
    assert abs(abs(turned) - phase) <= PHASE_TOLERANCE * phase, (phase, turned)
for key, ratio in ratios.items():
    assert abs(ratio - 1) <= CHECK_TOLERANCE, (key, ratio)
weakest = distances[min(VARIANCES)]
assert np.all(weakest["to_linear"] < weakest["to_thermal"]), weakest
for variance, measured in distances.items():
    assert np.all(measured["to_thermal"] >= THERMAL_FLOOR), variance


def coherence_panel(ax, phase, cases):
    """Draw the measured g1 and the vapour's at one phase, for the 35 um noise.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        phase (int): The nonlinear phase in rad.
        cases (dict): As ``print_exponents`` takes them.
    """
    for place, variance in enumerate(SHOWN_VARIANCES):
        colour = f"C{place}"
        separation, g1 = measured_curve(phase, variance)
        ax.plot(
            separation[::MEASURED_EVERY] * UM,
            g1[::MEASURED_EVERY],
            ls="none",
            marker="o",
            markersize=MARKER_SIZE,
            markeredgecolor=colour,
            markerfacecolor="none",
        )
        for power, style in zip(POWERS[phase], ("-", "--"), strict=True):
            case = cases[phase, SHOWN_CORRELATION, power]
            ax.plot(
                case["separation"][1:] * UM,
                case["g1"][variance][1:],
                ls=style,
                color=colour,
            )
    ax.set_xscale("log")
    ax.set_xticks(SEPARATION_TICKS, [f"{s}" for s in SEPARATION_TICKS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlim=SEPARATION_LIMITS, ylim=(0, COHERENCE_TOP))
    ax.set(
        xlabel="separation (µm)", title=f"{phase} rad, {SHOWN_CORRELATION * UM:.0f} µm"
    )


def coherence_keys():
    """Return the legend's entries of the coherence panels.

    Returns:
        list: Proxy lines: the variances, then measured and the two vapours.
    """
    keys = [
        Line2D([], [], color=f"C{place}", label=f"ε² {variance:g}")
        for place, variance in enumerate(SHOWN_VARIANCES)
    ]
    keys.append(
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            markeredgecolor="black",
            markerfacecolor="none",
            label="measured",
        )
    )
    for name, style in zip(POWER_NAMES, ("-", "--"), strict=True):
        label = f"vapour, {name}"
        keys.append(Line2D([], [], ls=style, color="black", label=label))
    return keys


def exponents_panel(ax, cases):
    """Draw the vapour's exponents against the measured ones.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        cases (dict): As ``print_exponents`` takes them.
    """
    for place, (name, marker) in enumerate(zip(POWER_NAMES, ("o", "s"), strict=True)):
        theirs, ran = zip(
            *[
                (
                    value,
                    cases[phase, correlation, POWERS[phase][place]]["exponent"][v],
                )
                for (phase, correlation), measured in MEASURED.items()
                for v, value in measured.items()
            ]
        )
        (line,) = ax.loglog(
            theirs, ran, ls="none", marker=marker, label=f"vapour, {name}"
        )
        line.set_markerfacecolor("none" if place else line.get_color())
    ax.axline((1, 1), (2, 2), color="gray", zorder=0)
    ax.set(xlim=EXPONENT_LIMITS, ylim=EXPONENT_LIMITS)
    ax.set(xlabel="measured exponent", ylabel="vapour's exponent")
    ax.set_box_aspect(1)
    ax.legend(loc="upper left")


def coherence_figure(cases):
    """Draw the coherence beside the measurement.

    Args:
        cases (dict): As ``print_exponents`` takes them.
    """
    fig, axes = plt.subplots(1, COHERENCE_PANELS, figsize=COHERENCE_FIGSIZE)
    for ax, phase in zip(axes, SHOWN_PHASES):
        coherence_panel(ax, phase, cases)
    axes[0].set_ylabel(r"$g_1$")
    exponents_panel(axes[2], cases)
    fig.legend(handles=coherence_keys(), loc="outside lower center", ncols=KEY_COLUMNS)
    _figures.letter_panels(axes)


coherence_figure(cases)
plt.show()

# %%
# Beside the measurement
# ----------------------
#
# At the weakest noise of every setting, the vapour loses 5 to 12 % less coherence at
# 200 µm than the closed form.
#
# At the experiment's power the vapour keeps more coherence than was measured: its
# exponents are 0.07 to 0.62 times the measured ones. At the experiment's phase they are
# 0.3 to 1.1 times. The right phase closes part of the gap, not all of it: 12 of the 15
# exponents stay under three quarters of the measured ones. The three others, at 44 rad
# and 35 µm, are within 20 %. At strong noise the exponent depends on the range it is
# fitted on, though: the measured curve at 0.35 falls as 2.0 over the range used here,
# where the experiment quotes 1.72.
#
# In runs not shown here, printing the phase the thesis gives, instead of the one that
# leaves the noise it measures, keeps 13 of the 15 exponents under 0.7 at the
# experiment's phase. The gap does not come from that choice.
#
# This page does not say where the missing phase comes from. The thesis also measures
# the index of this cell against the size of the beam, without noise and at another
# detuning (its figure 3.7), which would test the vapour alone.
