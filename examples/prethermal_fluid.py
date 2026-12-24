r"""
Coherence and vortex pairs in a noisy held fluid
================================================

A fluid of light held by a ring enters the cell with noise on it. The page reads
its first-order coherence and its vortices along the cell.

alkalichi is installed by ``uv sync --group alkalichi``.
"""

import collections
import math

import _figures
import _held_fluid
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _held_fluid import (
    L_CELL,
    RADIUS,
    RING_POWER,
    TO_INTENSITY,
    TURN,
    clock,
    launch,
)
from _output import VELOCITY_CHANGING_CROSS_SECTION, cache_path, cached_run
from NLSE import NonlocalChi, Splitting
from PhaseUtils.vortices import classify_vortices, detect_vortices
from scipy.integrate import cumulative_trapezoid
from scipy.special import j0

matplotlib.style.use(_figures.STYLE)

WINDOW = 8e-3  # m, the transverse window, repeated: no wall
N_PTS = 2048  # points a side: 3.9 um a point, the healing length is 15 um
PIXEL = WINDOW / N_PTS  # m, the solver's periodic grid step
CENTRE = N_PTS // 2  # the grid's point on the axis, along each side
# m, one solve of the atoms: 0.5 mm slabs amplify 20 um waves from the noise
SLAB = 0.25e-3
SUBSTEP = SLAB / 3  # m, a split step
STEP_END = SUBSTEP / 2  # m, a step this near a z has reached it
ATOMS_FACTOR = 4  # the atoms are solved on every ATOMS_FACTOR-th point

CORRELATION = 25e-6  # m, the noise's sigma, https://arxiv.org/abs/2203.07399
# squares of the noise's rms over the field's, weakest first
NOISES = (0.01, 0.1, 0.2, 0.4, 1.0, 2.0)
SEEDS = (0, 1)  # of the noise
STATIONS = 8  # the field is read at z = n L_CELL / STATIONS, n = 0..STATIONS
STATION = L_CELL / STATIONS  # m, between two reads
SHOWN_STATIONS = (0, 2, 4, 6, 8)  # stations of the light-cone figure

REACH = 0.8 * RADIUS  # m, g1 and the vortices are read within it
SEPARATIONS = np.arange(0, 2 * REACH, 2 * PIXEL)  # m, the edges of g1's bins
MIDDLES = (SEPARATIONS[1:] + SEPARATIONS[:-1]) / 2  # m, the bins' centres
FIT_FROM = 2 * CORRELATION  # m, the laws are fitted from here to the light cone
G1_FLOOR = 1e-3  # g1 below this is not fitted: the finite grid's noise
CORE = 15e-6  # m, the healing length
VORTEX_BOX = 2 * CORE  # m, detect_vortices averages over it
VORTEX_FLOOR = 0.1  # of the mean intensity, the least a vortex's box holds
# Nelson and Kosterlitz, https://doi.org/10.1103/PhysRevLett.39.1201
KT_EXPONENT = 0.25  # of g1 at the equilibrium transition
MAP_HALF = 1.2e-3  # m, half the side of the exit maps kept

WAVES = 400  # waves of the closed form
WAVE_MAX = 5 / CORRELATION  # rad/m, the noise's spectrum is gone there
PRINTED_AT = (100e-6, 400e-6)  # m, separations of the printed 1 - g1
CHECKED_AT = 400e-6  # m, the separation of the check against the closed form
CHECK_TOLERANCE = 0.15  # of the closed form's 1 - g1
RANDOM_DRAWS = 20  # placements of vortices at random
RANDOM_SEED = 0  # of those placements

TWICE = 2  # the factor, the square and the halves of a side
IMAGINARY = 1j  # the imaginary unit
PAIR = 2  # coordinates of a point, and vortices of a dipole
UM = 1e6  # um per m
MM = 1e3  # mm per m
MAPS_FIGSIZE = (_figures.TWO_COLUMNS, 4.0)  # inches: two rows of three maps
CONE_FIGSIZE = (_figures.ONE_COLUMN, 2.6)  # inches
ROW_FIGSIZE = (_figures.TWO_COLUMNS, 2.3)  # inches: one row of three panels
MAP_PANELS = (2, 3)  # intensity and phase of three noises
ROW_PANELS = (1, 3)
MAP_TICKS = (-1, 0, 1)  # mm, along both sides of a map
MAP_PERCENTILE = 99.9  # of the intensities, the top of their gray scale
FIT_WIDTH = 0.5  # points, the fits drawn over g1
CONE_TICK = 8  # points, the height of a light cone's tick
SEED_MARKERS = ("o", "s")  # one a seed

# %%
# The noise
# ---------
#
# Complex noise of Gaussian correlation multiplies the fluid's field at the entrance.


def noise(variance, seed):
    """Return complex Gaussian noise of a given variance and correlation.

    Its correlation is ``exp(-r^2 / (4 CORRELATION^2))``.

    Args:
        variance (float): The mean of its squared modulus.
        seed (int): The generator's seed.

    Returns:
        ndarray: The noise on the grid, complex128.
    """
    rng = np.random.default_rng(seed)
    shape = (N_PTS, N_PTS)
    white = rng.normal(size=shape) + IMAGINARY * rng.normal(size=shape)
    k = TURN * np.fft.fftfreq(N_PTS, PIXEL)
    squares = np.add.outer(k**2, k**2)
    field = np.fft.ifft2(np.fft.fft2(white) * np.exp(-squares * CORRELATION**2 / TWICE))
    return field / np.sqrt(np.mean(np.abs(field) ** 2)) * np.sqrt(variance)


# %%
# The reads
# ---------
#
# At each station the quiet run's phase is taken off, then g1 and vortices are read.


def crop(field, half):
    """Return the square of the grid of a given half side round the axis.

    Args:
        field (ndarray): A map on the grid.
        half (float): Half the square's side in m.

    Returns:
        ndarray: The square, the axis at its centre.
    """
    points = math.ceil(half / PIXEL)
    around = slice(CENTRE - points, CENTRE + points + 1)
    return field[around, around]


def lens(cut, r):
    """Return the quiet run's phase on the grid, from its cut along a radius.

    Args:
        cut (ndarray): The quiet fluid's field on y = 0, x >= 0.
        r (ndarray): Distance of each grid point from the axis in m.

    Returns:
        ndarray: The phase in rad.
    """
    x = np.arange(len(cut)) * PIXEL
    return np.interp(r, x, np.unwrap(np.angle(cut)))


def coherence(field):
    """Return g1 against separation within REACH of the axis.

    ``g1(s) = |<psi*(x) psi(x+s)>| / <|psi(x)| |psi(x+s)|>``, both means over
    the disc and over the directions of s.

    Args:
        field (ndarray): The field on the grid.

    Returns:
        ndarray: g1 in the bins of SEPARATIONS.
    """
    box = crop(field, REACH).astype(np.complex128)
    side = len(box)
    x = (np.arange(side) - side // TWICE) * PIXEL
    disc = np.where(np.hypot(x, x[:, None]) < REACH, box, 0)
    padded = (TWICE * side, TWICE * side)
    lag = (np.arange(TWICE * side) - side) * PIXEL
    which = np.digitize(np.hypot(lag, lag[:, None]).ravel(), SEPARATIONS)
    sums = []
    for values in (disc, np.abs(disc)):
        spectrum = np.abs(np.fft.fft2(values, padded)) ** TWICE
        auto = np.fft.fftshift(np.fft.ifft2(spectrum)).real.ravel()
        sums.append(np.bincount(which, auto, len(SEPARATIONS) + 1)[1:-1])
    return np.abs(sums[0]) / np.maximum(sums[1], np.finfo(float).tiny)


def vortices(field):
    """Return the vortices of a field within REACH of the axis.

    Args:
        field (ndarray): The field on the grid, complex64.

    Returns:
        tuple: Positions ``(n, 2)`` in m and charges ``(n,)``.
    """
    found = detect_vortices(
        field,
        VORTEX_BOX,
        VORTEX_FLOOR,
        spacing=(PIXEL, PIXEL),
        origin=(-WINDOW / TWICE, -WINDOW / TWICE),
        periodic=True,
    )
    positions = np.reshape(found.positions, (-1, PAIR))
    near = np.hypot(*positions.T) < REACH
    return positions[near], np.asarray(found.charges)[near]


def read_noisy(field, quiet_cut, r, read):
    """Read a noisy station: its vortices, its coherence and, last, its exit.

    Args:
        field (ndarray): The fluid's field on the grid, complex64.
        quiet_cut (ndarray): The quiet run's cut at this station.
        r (ndarray): Distance of each grid point from the axis in m.
        read (dict): Lists of the reads so far, appended to.
    """
    station = len(read["z"]) - 1
    positions, charges = vortices(field)
    read["positions"].append(positions)
    read["charges"].append(charges)
    read["station"].append(np.full(len(charges), station))
    flat = field * np.exp(-IMAGINARY * lens(quiet_cut, r)).astype(np.complex64)
    read["coherence"].append(coherence(flat))
    if station == STATIONS:
        read["exit"].append(crop(flat, MAP_HALF).copy())


def keep(simu, A, z, i, kept):
    """Callback: read the fluid at the first step that reaches each station.

    Args:
        simu (CNLSE): The solver.
        A (array): Both fields after the step.
        z (float): The position after the step in m.
        i (int): The step's index; unused, the callback's signature.
        kept (dict): ``{"r": r, "cuts": cuts, "read": defaultdict(list)}``.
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
    if kept["cuts"] is None:
        read["cuts"].append(field[CENTRE, CENTRE:].copy())
    else:
        read_noisy(field, kept["cuts"][len(read["z"]) - 1], kept["r"], read)


def gathered(read):
    """Return a run's reads as arrays.

    Args:
        read (dict): Lists of the reads, one entry a station.

    Returns:
        dict: ``z``, ``power`` and ``level``; then ``cuts`` for the quiet run,
        else ``coherence``, ``positions``, ``charges``, ``station`` and ``exit``.
    """
    stacked = {name: np.array(read[name]) for name in ("z", "power", "level")}
    if "cuts" in read:
        stacked["cuts"] = np.stack(read["cuts"])
    else:
        stacked["coherence"] = np.stack(read["coherence"])
        for name in ("positions", "charges", "station"):
            stacked[name] = np.concatenate(read[name])
        stacked["exit"] = read["exit"][0]
    return stacked


def propagated(variance, seed, cuts):
    """Propagate the noisy fluid and its ring and return what is read along it.

    Args:
        variance (float): The noise's variance over the field's.
        seed (int): The noise's seed.
        cuts (ndarray): The quiet run's cuts; None for the quiet run itself.

    Returns:
        dict: As ``gathered`` returns it.
    """
    simu = _held_fluid.solver(WINDOW, N_PTS)
    r = np.hypot(simu.XX, simu.YY)
    field = launch(r, RING_POWER, PIXEL, 1 + noise(variance, seed))
    kept = {"r": r, "cuts": cuts, "read": collections.defaultdict(list)}
    keep(simu, field, 0.0, 0, kept)
    NonlocalChi(
        _held_fluid.medium(WINDOW, N_PTS, math.inf),
        slab_length=SLAB,
        undersampling=ATOMS_FACTOR,
        restriction="averaged",
    ).out_field(
        simu,
        field,
        L_CELL,
        normalize=False,
        delta_z=SUBSTEP,
        splitting=Splitting.STRANG,
        callback=keep,
        callback_args=(kept,),
    )
    return gathered(kept["read"])


def kept_run(variance, seed, cuts, context):
    """Return a run, from disk if it is kept.

    Args:
        variance (float): The noise's variance over the field's.
        seed (int): The noise's seed.
        cuts (ndarray): The quiet run's cuts; None for the quiet run itself.
        context (bytes): What the run depends on beyond its numbers.

    Returns:
        dict: As ``propagated`` returns it.
    """
    inputs = (variance, seed, VELOCITY_CHANGING_CROSS_SECTION)
    path = cache_path("prethermal_fluid", inputs, context)
    return cached_run(path, propagated, variance, seed, cuts)


# %%
# The closed form
# ---------------
#
# Bogoliubov's waves on a flat fluid give g1 with no fitted number.


def wave_number():
    """Return the fluid's wave number.

    Returns:
        float: The wave number on the D2 line in rad/m.
    """
    return TURN / _held_fluid.vapour().wavelength["D2"]


def sound_squared(level):
    """Return c_s^2 / c^2 of the 200 um waves at intensities.

    Args:
        level (ndarray): The fluid's intensities in W/m^2.

    Returns:
        ndarray: The sound speeds squared in units of c^2.
    """
    levels, squares = clock()
    return np.interp(level, levels, squares[1])


def light_cone(quiet):
    """Return the light cone and the fluid's time at each station.

    Args:
        quiet (dict): The quiet run.

    Returns:
        tuple: ``2 int c_s dz`` in m and ``tau = int k c_s^2 dz``, at each
        station.
    """
    squares = sound_squared(quiet["level"])
    cone = TWICE * cumulative_trapezoid(np.sqrt(squares), quiet["z"], initial=0)
    tau = wave_number() * cumulative_trapezoid(squares, quiet["z"], initial=0)
    return cone, tau


def bogoliubov(quiet, variance):
    """Return g1 of Bogoliubov's waves at each station and separation.

    Args:
        quiet (dict): The quiet run, for the sound speed along z.
        variance (float): The noise's variance over the field's.

    Returns:
        ndarray: g1 at ``(station, separation)``.
    """
    k0 = wave_number()
    k = np.linspace(WAVE_MAX / WAVES, WAVE_MAX, WAVES)
    q = k**TWICE / (TWICE * k0)
    m = q + TWICE * k0 * sound_squared(quiet["level"])[:, None]
    omega = np.sqrt(q * m)
    turn = cumulative_trapezoid(omega, quiet["z"], axis=0, initial=0)
    square = np.cos(turn) ** TWICE + (m / omega * np.sin(turn)) ** TWICE
    phase = variance / TWICE * square
    spread = TWICE * k * CORRELATION**TWICE * np.exp(-((k * CORRELATION) ** TWICE))
    weight = phase * spread * (k[1] - k[0])
    difference = TWICE * weight @ (1 - j0(np.outer(k, MIDDLES)))
    return np.exp(-difference / TWICE)


# %%
# The laws
# --------
#
# A power law and an exponential are fitted to g1 inside the light cone.


def fitted(separation, g1, end):
    """Return the bins a law is fitted on.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.

    Returns:
        ndarray: True from FIT_FROM to ``end``, where g1 is above G1_FLOOR.
    """
    return (separation >= FIT_FROM) & (separation < end) & (g1 > G1_FLOOR)


def power_law(separation, g1, end):
    """Fit ``g1 = A s^-eta`` by least squares on the logarithms.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.

    Returns:
        tuple: The exponent eta and the rms of the residuals of log g1.
    """
    used = fitted(separation, g1, end)
    x, y = np.log(separation[used]), np.log(g1[used])
    line = np.polyfit(x, y, 1)
    return -line[0], np.std(y - np.polyval(line, x))


def exponential(separation, g1, end):
    """Fit ``g1 = A exp(-s / l)`` by least squares on the logarithm of g1.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.

    Returns:
        tuple: The length l in m and the rms of the residuals of log g1.
    """
    used = fitted(separation, g1, end)
    x, y = separation[used], np.log(g1[used])
    line = np.polyfit(x, y, 1)
    return -1 / line[0], np.std(y - np.polyval(line, x))


# %%
# The pairs
# ---------
#
# The vortices are sorted into dipoles and compared with vortices placed at random.


def pair_statistics(positions, charges):
    """Return how many vortices there are and how they pair.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        tuple: The number, the share in dipoles, and each vortex's distance in m
        to the nearest of the opposite charge.
    """
    count = len(charges)
    share = PAIR * len(classify_vortices(positions, charges).dipoles) / max(count, 1)
    plus, minus = positions[charges > 0], positions[charges < 0]
    apart = np.hypot(*(plus[:, None] - minus[None]).transpose(PAIR, 0, 1))
    if apart.size:
        nearest = np.concatenate([apart.min(axis=1), apart.min(axis=0)])
    else:
        nearest = np.empty(0)
    return count, share, nearest


def at_random(count, draws, rng):
    """Return the pair statistics of vortices placed at random within REACH.

    Args:
        count (int): Vortices a draw, of alternating charges.
        draws (int): Placements drawn.
        rng (numpy.random.Generator): The generator.

    Returns:
        tuple: The mean share in dipoles and the distances of all draws in m.
    """
    charges = np.resize([1, -1], count)
    shares, distances = [], []
    for _ in range(draws):
        radius = REACH * np.sqrt(rng.uniform(size=count))
        angle = rng.uniform(0, TURN, size=count)
        positions = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        _, share, nearest = pair_statistics(positions, charges)
        shares.append(share)
        distances.append(nearest)
    return np.mean(shares), np.concatenate(distances)


def station_statistics(run):
    """Return a run's pair statistics at each station.

    Args:
        run (dict): A noisy run.

    Returns:
        list: What ``pair_statistics`` returns, one entry a station.
    """
    return [
        pair_statistics(
            run["positions"][run["station"] == n], run["charges"][run["station"] == n]
        )
        for n in range(STATIONS + 1)
    ]


# %%
# The runs
# --------
#
# The quiet fluid goes through the cell first, then each noise with each seed.

context = _held_fluid.run_context("prethermal_fluid.py")
quiet = kept_run(0.0, 0, None, context)
runs = [
    [kept_run(variance, seed, quiet["cuts"], context) for seed in SEEDS]
    for variance in NOISES
]

cone, tau = light_cone(quiet)
closed = np.stack([bogoliubov(quiet, variance) for variance in NOISES])
curves = np.stack(
    [np.mean([run["coherence"] for run in per_seed], axis=0) for per_seed in runs]
)
summary = {
    "power": np.array([power_law(MIDDLES, g[-1], cone[-1]) for g in curves]),
    "exponential": np.array([exponential(MIDDLES, g[-1], cone[-1]) for g in curves]),
    "seeds": np.array(
        [
            [power_law(MIDDLES, run["coherence"][-1], cone[-1])[0] for run in per_seed]
            for per_seed in runs
        ]
    ),
    "closed": np.array([power_law(MIDDLES, g[-1], cone[-1])[0] for g in closed]),
}
statistics = [[station_statistics(run) for run in per_seed] for per_seed in runs]
numbers = np.array(
    [[[s[0] for s in run] for run in per_seed] for per_seed in statistics]
).mean(axis=1)
shares = np.array(
    [np.mean([run[-1][1] for run in per_seed]) for per_seed in statistics]
)
distances = [
    np.concatenate([run[-1][2] for run in per_seed]) for per_seed in statistics
]
rng = np.random.default_rng(RANDOM_SEED)
random_pairs = [at_random(round(count), RANDOM_DRAWS, rng) for count in numbers[:, -1]]


# %%
# The exit
# --------
#
# Intensity and phase at the exit for the weakest, middle and strongest noise.


def maps_figure(exits, levels, variances):
    """Draw the exit's intensity and phase at three noises.

    Args:
        exits (list): The exit fields of the three runs, in V/m.
        levels (list): Their plateaus' mean intensities in W/m^2.
        variances (list): Their noises.
    """
    fig, axes = plt.subplots(*MAP_PANELS, figsize=MAPS_FIGSIZE)
    intensities = [
        TO_INTENSITY * np.abs(field) ** 2 / level
        for field, level in zip(exits, levels, strict=True)
    ]
    top = np.percentile(intensities, MAP_PERCENTILE)
    half = len(exits[0]) / TWICE * PIXEL * MM
    extent = (-half, half, -half, half)
    for column, field in enumerate(exits):
        upper, lower = axes[:, column]
        shown = upper.imshow(
            intensities[column],
            cmap="gray",
            vmin=0,
            vmax=top,
            extent=extent,
            origin="lower",
        )
        turned = lower.imshow(
            np.angle(field),
            cmap="twilight_shifted",
            vmin=-np.pi,
            vmax=np.pi,
            extent=extent,
            origin="lower",
        )
        upper.set_title(f"variance {variances[column]:g}")
        lower.set_xlabel("x (mm)")
    for ax in axes.flat:
        ax.set_xticks(MAP_TICKS)
        ax.set_yticks(MAP_TICKS)
    axes[0, 0].set_ylabel("y (mm)")
    axes[1, 0].set_ylabel("y (mm)")
    fig.colorbar(shown, ax=axes[0], label="intensity / plateau")
    fig.colorbar(turned, ax=axes[1], label="phase (rad)")
    _figures.letter_panels(axes[:, 0])


drawn = (0, len(NOISES) // 2, len(NOISES) - 1)
maps_figure(
    [runs[n][0]["exit"] for n in drawn],
    [runs[n][0]["level"][-1] for n in drawn],
    [NOISES[n] for n in drawn],
)
plt.show()

# %%
# The light cone
# --------------
#
# g1 at the weakest noise, run and closed form, with each station's light cone.


def cone_figure(z, run, theory, ends):
    """Draw g1 against separation at several stations.

    Args:
        z (ndarray): The stations' positions in m.
        run (ndarray): The run's g1 at ``(station, separation)``.
        theory (ndarray): The closed form's, likewise.
        ends (ndarray): The light cone at each station in m.
    """
    _, ax = plt.subplots(figsize=CONE_FIGSIZE)
    for n in SHOWN_STATIONS:
        (line,) = ax.plot(MIDDLES * UM, run[n], label=f"{z[n] * MM:.0f} mm")
        ax.plot(MIDDLES * UM, theory[n], color=line.get_color(), linestyle="--")
        if ends[n] > MIDDLES[0]:
            ax.plot(
                ends[n] * UM,
                np.interp(ends[n], MIDDLES, run[n]),
                marker="|",
                markersize=CONE_TICK,
                color="gray",
                markeredgecolor="gray",
            )
    ax.set_xscale("log")
    ax.set_xlabel("separation (µm)")
    ax.set_ylabel(r"$g_1$")
    ax.legend(title="z")


cone_figure(quiet["z"], curves[0], closed[0], cone)
plt.show()

# %%
# The order
# ---------
#
# g1 at the exit for every noise, its exponent, and which law fits it better.


def draw_curves(ax, exits, exponents, end):
    """Draw g1 at the exit for every noise, with its power law.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        exits (ndarray): g1 at the exit at ``(noise, separation)``.
        exponents (ndarray): The fitted exponents.
        end (float): The light cone at the exit in m.
    """
    for variance, g1, eta in zip(NOISES, exits, exponents, strict=True):
        ax.loglog(MIDDLES * UM, g1, label=f"{variance:g}")
        used = fitted(MIDDLES, g1, end)
        scale = np.exp(np.mean(np.log(g1[used]) + eta * np.log(MIDDLES[used])))
        ax.loglog(
            MIDDLES[used] * UM,
            scale * MIDDLES[used] ** -eta,
            color="black",
            linestyle="--",
            linewidth=FIT_WIDTH,
        )
    ax.set_xlabel("separation (µm)")
    ax.set_ylabel(r"$g_1$")
    ax.legend(title="variance")


def order_figure(exits, laws, end):
    """Draw g1 at the exit, its exponent and the two laws' residuals.

    Args:
        exits (ndarray): g1 at the exit at ``(noise, separation)``.
        laws (dict): ``power`` and ``exponential``, a fit and its rms a noise;
            ``seeds``, the exponents of each seed; ``closed``, the closed form's.
        end (float): The light cone at the exit in m.
    """
    _, axes = plt.subplots(*ROW_PANELS, figsize=ROW_FIGSIZE)
    draw_curves(axes[0], exits, laws["power"][:, 0], end)
    for n, seed in enumerate(SEEDS):
        axes[1].loglog(
            NOISES,
            laws["seeds"][:, n],
            marker=SEED_MARKERS[n],
            linestyle="",
            label=f"seed {seed}",
        )
    axes[1].loglog(NOISES, laws["closed"], label="closed form")
    axes[1].axhline(KT_EXPONENT, color="gray", linestyle="--", label="1/4")
    axes[1].set_ylabel(r"exponent $\eta$")
    for name, label in (("power", "power law"), ("exponential", "exponential")):
        axes[2].semilogx(NOISES, laws[name][:, 1], marker="o", label=label)
    axes[2].set_ylabel(r"rms residual of $\ln g_1$")
    for ax in axes[1:]:
        ax.set_xlabel("noise variance")
        ax.legend()
    _figures.letter_panels(axes)


order_figure(curves[:, -1], summary, cone[-1])
plt.show()

# %%
# The vortices
# ------------
#
# Their number along the cell, their pairing and their distances, against chance.


def pairs_figure(times, counts, paired, apart, chance):
    """Draw the vortices' number, share in pairs and distances.

    Args:
        times (ndarray): tau at each station.
        counts (ndarray): Vortices at ``(noise, station)``.
        paired (ndarray): The share in pairs at the exit, a noise.
        apart (ndarray): The strongest noise's distances at the exit in m.
        chance (list): ``at_random``'s share and distances, a noise.
    """
    _, axes = plt.subplots(*ROW_PANELS, figsize=ROW_FIGSIZE)
    for variance, count in zip(NOISES, counts, strict=True):
        axes[0].plot(times, count, label=f"{variance:g}")
    axes[0].set_xlabel(r"$\tau$")
    axes[0].set_ylabel("vortices")
    axes[0].legend(title="variance")
    axes[1].semilogx(NOISES, paired, marker="o", label="run")
    axes[1].semilogx(
        NOISES, [share for share, _ in chance], color="gray", linestyle="--"
    )
    axes[1].set_xlabel("noise variance")
    axes[1].set_ylabel("share in pairs")
    for values, style in ((apart, {}), (chance[-1][1], {"color": "gray"})):
        axes[2].plot(
            np.sort(values) * UM, np.arange(1, len(values) + 1) / len(values), **style
        )
    axes[2].set_xlabel("distance to opposite charge (µm)")
    axes[2].set_ylabel("cumulative share")
    _figures.letter_panels(axes)


pairs_figure(tau, numbers, shares, distances[-1], random_pairs)
plt.show()

# %%
# The numbers
# -----------
#
# The printed values, and the checks against the closed form and between noises.

print(f"exit: tau {tau[-1]:.1f}, light cone {cone[-1] * UM:.0f} um")
for n, z in enumerate(quiet["z"]):
    for at in PRINTED_AT:
        print(
            f"noise {NOISES[0]:g}, z {z * MM:.1f} mm, 1 - g1 at {at * UM:.0f} um:"
            f" run {np.interp(at, MIDDLES, 1 - curves[0, n]):.4f},"
            f" closed {np.interp(at, MIDDLES, 1 - closed[0, n]):.4f}"
        )
for n, variance in enumerate(NOISES):
    print(
        f"noise {variance:g}: exponent {np.round(summary['seeds'][n], 3)},"
        f" rms power {summary['power'][n, 1]:.3f},"
        f" exponential {summary['exponential'][n, 1]:.3f},"
        f" vortices {np.round(numbers[n], 1)},"
        f" in pairs {shares[n]:.2f} (random {random_pairs[n][0]:.2f}),"
        f" median distance {np.median(distances[n]) * UM:.0f} um"
        f" (random {np.median(random_pairs[n][1]) * UM:.0f} um)"
    )

ran = np.interp(CHECKED_AT, MIDDLES, 1 - curves[0, -1])
expected = np.interp(CHECKED_AT, MIDDLES, 1 - closed[0, -1])
assert abs(ran - expected) <= CHECK_TOLERANCE * expected, (ran, expected)
assert np.all(np.diff(summary["power"][:, 0]) > 0), summary["power"][:, 0]
