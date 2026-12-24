r"""
Coherence and vortex pairs in a noisy held fluid
================================================

A fluid of light launched with noise on it carries waves far from equilibrium. They
cross, fall out of step, and the fluid settles into a state that looks thermal long
before it is: it has prethermalized. The news travels at the speed of sound. At each
depth in the cell the coherence has settled up to some distance, the light cone.
Beyond it, the coherence rests on a plateau that falls with depth.

This was measured in a rubidium cell by `Abuzarli et al.
<https://arxiv.org/abs/2203.07399>`_. The page launches their noise into the fluid
of :doc:`trapped_fluid`, held by its ring, and reads three things:

- the first-order coherence :math:`g_1`, against Bogoliubov's closed form for the
  weakest noise;
- the law :math:`g_1` follows inside the light cone, a power of the distance or an
  exponential;
- the vortices, and whether they are bound in pairs.

At equilibrium, a two-dimensional superfluid loses its coherence as a power of the
distance, with an exponent of 1/4 at most (`Nelson and Kosterlitz
<https://doi.org/10.1103/PhysRevLett.39.1201>`_). Above the transition the pairs of
vortices come apart and the law turns exponential. The fluid here is not at
equilibrium, so nothing holds its exponent under 1/4: the experiment found
:math:`1.7 \pm 0.1` where its law changed, with a noise of longer correlation, 35 µm.

alkalichi is installed by ``uv sync --group alkalichi``.
"""

import collections

import _figures
import _held_fluid
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _held_fluid import (
    CENTRE,
    L_CELL,
    N_PTS,
    PAIR,
    PIXEL,
    REACH,
    STEP_END,
    TO_INTENSITY,
    TURN,
    TWICE,
    crop,
    fluid_time,
    marched,
    vortices,
    wave_number,
    wave_sound_squared,
)
from _output import VELOCITY_CHANGING_CROSS_SECTION, cache_path, cached_run
from PhaseUtils.vortices import classify_vortices
from scipy.integrate import cumulative_trapezoid
from scipy.special import j0

matplotlib.style.use(_figures.STYLE)


CORRELATION = 25e-6  # m, the noise's sigma, https://arxiv.org/abs/2203.07399
# squares of the noise's rms over the field's, weakest first
NOISES = (0.01, 0.1, 0.2, 0.4, 1.0, 2.0)
SEEDS = (0, 1)  # of the noise
STATIONS = 8  # the field is read at z = n L_CELL / STATIONS, n = 0..STATIONS
STATION = L_CELL / STATIONS  # m, between two reads
SHOWN_STATIONS = (0, 2, 4, 6, 8)  # stations of the light-cone figure

SEPARATIONS = np.arange(0, 2 * REACH, 2 * PIXEL)  # m, the edges of g1's bins
MIDDLES = (SEPARATIONS[1:] + SEPARATIONS[:-1]) / 2  # m, the bins' centres
FIT_FROM = 2 * CORRELATION  # m, the laws are fitted from here to the light cone
G1_FLOOR = 1e-3  # a run's g1 below this is not fitted: the finite grid's noise
FIT_BINS = 5  # the fewest bins a law is fitted on
# Nelson and Kosterlitz, https://doi.org/10.1103/PhysRevLett.39.1201
KT_EXPONENT = 0.25  # of g1 at the equilibrium transition
MAP_HALF = 1.2e-3  # m, half the side of the exit maps kept

WAVES = 400  # waves of the closed form
WAVE_MAX = 5 / CORRELATION  # rad/m, the noise's spectrum is gone there
PRINTED_AT = (100e-6, 400e-6)  # m, separations of the printed 1 - g1
CHECKED_AT = 400e-6  # m, the separation of the check against the closed form
CHECK_TOLERANCE = 0.2  # relative: linear waves against a fluid that thins and saturates
RANDOM_DRAWS = 20  # placements of vortices at random
RANDOM_SEED = 0  # of those placements

IMAGINARY = 1j  # the imaginary unit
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
LEGEND_ROOM = 1.4  # top of the vortices' axis over their number, for the legend
LEGEND_COLUMNS = 3  # of that legend

# %%
# The noise
# ---------
#
# The fluid enters as :math:`\sqrt{I}\,(1 + \varepsilon\psi)`: :math:`\psi` is
# complex Gaussian noise of unit variance, whose correlation falls as
# :math:`\exp(-s^2 / 4\sigma^2)` with the distance :math:`s`. The page takes
# :math:`\sigma` = 25 µm, one of the experiment's two. The noise's strength is its
# variance :math:`\varepsilon^2`.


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
# The field is read every 3.1 mm. The held fluid's phase is not flat even without
# noise, so the phase of a quiet run is taken off first. Then :math:`g_1(s)` is the
# field's correlation at distance :math:`s` over that of its modulus. The edge of the
# disc drops out, and so, for weak noise, does what the noise does to the intensity
# alone. Strong noise hides its phase where it dims the light: :math:`g_1` then
# reads higher than the phase alone would give.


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
    kept = {"cuts": cuts, "read": collections.defaultdict(list)}
    marched(1 + noise(variance, seed), keep, kept)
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
# A weak wave on a flat fluid is two of Bogoliubov's, going opposite ways. Along the
# cell they beat: at wavenumber :math:`k` the power in the phase goes as
#
# .. math:: \sqrt{\frac{m}{m_0}} \left[\cos^2\theta
#    + \frac{m_0}{q} \sin^2\theta\right], \quad q = \frac{k^2}{2 k_0}, \quad
#    m = q + 2 k_0 c_s^2, \quad \theta = \int \sqrt{q m}\,\mathrm{d}z,
#
# where :math:`k_0` is the light's wavenumber, :math:`c_s` the speed of sound in units
# of that of light, and :math:`m_0` is :math:`m` at the entrance. The speed of sound
# falls along the cell with the quiet run's intensity, slowly enough for each wave to
# follow. The sum of these waves over the noise's spectrum gives :math:`g_1` with no
# fitted number. The form leaves out the ring, the fluid's edge and every effect of one
# wave on another.


def light_cone(quiet):
    """Return the light cone and the fluid's time at each station.

    Args:
        quiet (dict): The quiet run.

    Returns:
        tuple: ``2 int c_s dz`` in m and ``tau = int k c_s^2 dz``, at each
        station.
    """
    speeds = np.sqrt(wave_sound_squared(quiet["level"]))
    cone = TWICE * cumulative_trapezoid(speeds, quiet["z"], initial=0)
    tau = fluid_time(quiet["level"], quiet["z"])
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
    m = q + TWICE * k0 * wave_sound_squared(quiet["level"])[:, None]
    turn = cumulative_trapezoid(np.sqrt(q * m), quiet["z"], axis=0, initial=0)
    beat = np.cos(turn) ** TWICE + m[0] / q * np.sin(turn) ** TWICE
    square = np.sqrt(m / m[0]) * beat
    phase = variance / TWICE * square
    spread = TWICE * k * CORRELATION**TWICE * np.exp(-((k * CORRELATION) ** TWICE))
    weight = phase * spread * (k[1] - k[0])
    difference = TWICE * weight @ (1 - j0(np.outer(k, MIDDLES)))
    return np.exp(-difference / TWICE)


# %%
# The laws
# --------
#
# Two waves that leave a point on opposite sides are :math:`2\int c_s\,\mathrm{d}z`
# apart: that is the light cone. Both laws are fitted to :math:`\log g_1` inside it,
# from :math:`2\sigma` on, and the smaller residual tells which one describes the run.


def fitted(separation, g1, end, floor):
    """Return the bins a law is fitted on.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.
        floor (float): g1 at or below this is left out.

    Returns:
        ndarray: True from FIT_FROM to ``end``, where g1 is above ``floor``.
    """
    return (separation >= FIT_FROM) & (separation < end) & (g1 > floor)


def power_law(separation, g1, end, floor):
    """Fit ``g1 = A s^-eta`` by least squares on the logarithms.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.
        floor (float): g1 at or below this is not fitted.

    Returns:
        tuple: The exponent eta and the rms of the residuals of log g1; NaNs on
        fewer than FIT_BINS bins.
    """
    used = fitted(separation, g1, end, floor)
    if used.sum() < FIT_BINS:
        return np.nan, np.nan
    x, y = np.log(separation[used]), np.log(g1[used])
    line = np.polyfit(x, y, 1)
    return -line[0], np.std(y - np.polyval(line, x))


def exponential(separation, g1, end, floor):
    """Fit ``g1 = A exp(-s / l)`` by least squares on the logarithm of g1.

    Args:
        separation (ndarray): The separations in m.
        g1 (ndarray): g1 at them.
        end (float): The light cone in m.
        floor (float): g1 at or below this is not fitted.

    Returns:
        tuple: The length l in m and the rms of the residuals of log g1; NaNs on
        fewer than FIT_BINS bins.
    """
    used = fitted(separation, g1, end, floor)
    if used.sum() < FIT_BINS:
        return np.nan, np.nan
    x, y = separation[used], np.log(g1[used])
    line = np.polyfit(x, y, 1)
    return -1 / line[0], np.std(y - np.polyval(line, x))


# %%
# The pairs
# ---------
#
# Two vortices of opposite charge that are each other's nearest form a pair; the pairs
# are taken out and the rest searched again (`Reeves et al.
# <https://arxiv.org/abs/1209.5824>`_). Vortices thrown at random in the same disc also
# have neighbours, so the same reading of 20 such throws gives the level of chance.


def pair_statistics(positions, charges):
    """Return how many vortices there are and how they pair.

    Args:
        positions (ndarray): ``(n, 2)`` positions in m.
        charges (ndarray): ``(n,)`` charges.

    Returns:
        tuple: The number, the share in dipoles (NaN with no vortices), and each
        vortex's distance in m to the nearest of the opposite charge.
    """
    count = len(charges)
    if count:
        share = PAIR * len(classify_vortices(positions, charges).dipoles) / count
    else:
        share = np.nan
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


def defined(statistic, values):
    """Return a statistic of the values that are numbers.

    Args:
        statistic (callable): Such as ``np.mean`` or ``np.median``.
        values (array_like): The values, some NaN, maybe none.

    Returns:
        float: The statistic of those that are not NaN; NaN if none is.
    """
    numbers = np.asarray(values)[~np.isnan(values)]
    return statistic(numbers) if numbers.size else np.nan


def worded(value, template, missing):
    """Return a value written out, or the words for its absence.

    Args:
        value (float): The value, NaN where there is none.
        template (str): A ``str.format`` template of one value.
        missing (str): What stands for NaN.

    Returns:
        str: The text.
    """
    return missing if np.isnan(value) else template.format(value)


# %%
# The runs
# --------
#
# The quiet fluid goes through the cell first, then each noise with two seeds. The
# window is 8 mm wide and repeats itself: the wall of :doc:`trapped_fluid` is left
# out. The atoms are solved every 0.25 mm: held over 0.5 mm, their index amplifies
# waves of 20 µm out of the noise.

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
    "power": np.array([power_law(MIDDLES, g[-1], cone[-1], G1_FLOOR) for g in curves]),
    "exponential": np.array(
        [exponential(MIDDLES, g[-1], cone[-1], G1_FLOOR) for g in curves]
    ),
    "seeds": np.array(
        [
            [
                power_law(MIDDLES, run["coherence"][-1], cone[-1], G1_FLOOR)[0]
                for run in per_seed
            ]
            for per_seed in runs
        ]
    ),
    "closed": np.array([power_law(MIDDLES, g[-1], cone[-1], 0)[0] for g in closed]),
}
statistics = [[station_statistics(run) for run in per_seed] for per_seed in runs]
numbers = np.array(
    [[[s[0] for s in run] for run in per_seed] for per_seed in statistics]
).mean(axis=1)
shares = np.array(
    [defined(np.mean, [run[-1][1] for run in per_seed]) for per_seed in statistics]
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
# Intensity and phase at the exit for three noises. The ring holds the fluid in at all
# of them, though the stronger two roughen its edge. The weakest noise leaves the
# phase within about a radian across the disc. The stronger two cut the fluid with
# dark lines, and its phase wanders over whole turns.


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
# :math:`g_1` for the weakest noise: the mean of the two runs as full lines, the closed
# form dashed, and a tick at each light cone, 0.40 mm at the exit. Well inside the cone
# the curves settle onto one another; well past it they rest on their plateau. The
# waves turn the noise's intensity into phase, so the plateau falls from 0.995 at the
# entrance to 0.85 at the exit.
#
# The closed form has no fitted number. Halfway along the cell :math:`1 - g_1` at
# 400 µm is 0.110, 14 % under it. At the exit the two runs, 0.130 and 0.153, lie on
# either side of its 0.142. Past 1 mm few pairs of points are left in the disc, and
# the curves wander.


def cone_figure(z, run, theory, ends):
    """Draw g1 against separation at several stations.

    Args:
        z (ndarray): The stations' positions in m.
        run (ndarray): The run's g1 at ``(station, separation)``.
        theory (ndarray): The closed form's, likewise.
        ends (ndarray): The light cone at each station in m.
    """
    _, ax = plt.subplots(figsize=CONE_FIGSIZE)
    for place, n in enumerate(SHOWN_STATIONS):
        colour = f"C{place}"
        ax.plot(MIDDLES * UM, run[n], color=colour, label=f"{z[n] * MM:.0f} mm")
        ax.plot(MIDDLES * UM, theory[n], color=colour, linestyle="--")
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
# :math:`g_1` at the exit for every noise with its power law, the exponent, and how far
# each law is from the runs. At the weakest noise the exponent is the closed form's,
# 0.06. Then the waves are no longer small, and it falls below: 0.52 against 0.62 at a
# variance of 0.1, 1.9 against 12 at 2. It has passed 1/4 by 0.1, which no superfluid
# at equilibrium does.
#
# At the weakest noise the two laws fit equally well. From 0.1 on the exponential is the
# better one, with a residual at least three times smaller up to a variance of 1.


def draw_curves(ax, exits, exponents, end):
    """Draw g1 at the exit for every noise, with its power law.

    Args:
        ax (matplotlib.axes.Axes): The panel.
        exits (ndarray): g1 at the exit at ``(noise, separation)``.
        exponents (ndarray): The fitted exponents.
        end (float): The light cone at the exit in m.
    """
    for n, (variance, g1, eta) in enumerate(zip(NOISES, exits, exponents, strict=True)):
        ax.loglog(MIDDLES * UM, g1, color=f"C{n}", label=f"{variance:g}")
        if np.isfinite(eta):
            used = fitted(MIDDLES, g1, end, G1_FLOOR)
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
# Their number within 0.8 mm of the axis along the cell, the share of them in pairs at
# the exit, and the distance from each to the nearest one of opposite charge at the
# strongest noise. The gray curves are as many vortices thrown at random.
#
# The weakest noise makes none. At a variance of 0.1 the first appear at
# :math:`\tau \simeq 5`. From 0.2 on the noise already holds some as it enters, and the
# fluid makes more, until :math:`\tau` is 7 to 10. At the exit, wherever there are
# vortices, 92 % or more are in pairs, against 35 to 51 % at random. At the strongest
# noise half of them have an opposite charge within 20 µm, against 52 µm at random:
# little more than a healing length, :math:`\xi = 1 / (k c_s)`, 16 µm on the axis
# halfway along the cell.
#
# So the coherence is lost without the pairs coming apart, unlike at the equilibrium
# transition. The law changes too, which small waves that ignore each other would not
# do: their :math:`\log g_1` is proportional to the variance at every distance. But
# these waves are not small. Their size, the weight of the dim spots in :math:`g_1`,
# their action on each other and the pairs may all matter, and these runs do not
# separate them.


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
    for n, (variance, count) in enumerate(zip(NOISES, counts, strict=True)):
        axes[0].plot(times, count, color=f"C{n}", label=f"{variance:g}")
    axes[0].set_xlabel(r"$\tau$")
    axes[0].set_ylabel("vortices")
    axes[0].set_ylim(top=LEGEND_ROOM * counts.max())
    axes[0].legend(title="variance", ncols=LEGEND_COLUMNS, loc="upper center")
    axes[1].semilogx(NOISES, paired, marker="o", label="run")
    axes[1].semilogx(
        NOISES,
        [share for share, _ in chance],
        color="gray",
        linestyle="--",
        label="at random",
    )
    axes[1].legend()
    axes[1].set_xlabel("noise variance")
    axes[1].set_ylabel("share in pairs")
    drawn_as = ({"label": "run"}, {"label": "at random", "color": "gray"})
    for values, style in zip((apart, chance[-1][1]), drawn_as, strict=True):
        axes[2].plot(
            np.sort(values) * UM, np.arange(1, len(values) + 1) / len(values), **style
        )
    axes[2].legend()
    axes[2].set_xlabel("distance to opposite charge (µm)")
    axes[2].set_ylabel("cumulative share")
    _figures.letter_panels(axes)


pairs_figure(tau, numbers, shares, distances[-1], random_pairs)
plt.show()

# %%
# The numbers
# -----------
#
# The values behind the figures, and two checks at the exit: the weakest noise's
# :math:`1 - g_1` at 400 µm is within 20 % of the closed form, and the exponent grows
# with the noise.

print(f"exit: tau {tau[-1]:.1f}, light cone {cone[-1] * UM:.0f} um")
for n, z in enumerate(quiet["z"]):
    for at in PRINTED_AT:
        print(
            f"noise {NOISES[0]:g}, z {z * MM:.1f} mm, 1 - g1 at {at * UM:.0f} um:"
            f" run {np.interp(at, MIDDLES, 1 - curves[0, n]):.4f},"
            f" closed {np.interp(at, MIDDLES, 1 - closed[0, n]):.4f}"
        )
for n, variance in enumerate(NOISES):
    exponents = [worded(eta, "{:.3f}", "no fit") for eta in summary["seeds"][n]]
    rms_power = worded(summary["power"][n, 1], "{:.3f}", "no fit")
    rms_exponential = worded(summary["exponential"][n, 1], "{:.3f}", "no fit")
    paired = worded(shares[n], "{:.2f}", "no vortices")
    chance = worded(random_pairs[n][0], "{:.2f}", "no vortices")
    median = defined(np.median, distances[n]) * UM
    random_median = defined(np.median, random_pairs[n][1]) * UM
    print(
        f"noise {variance:g}: exponent {summary['power'][n, 0]:.3f}"
        f" (seeds {', '.join(exponents)}, closed form {summary['closed'][n]:.3f}),"
        f" rms power {rms_power}, exponential {rms_exponential},"
        f" vortices {np.round(numbers[n], 1)},"
        f" in pairs {paired} (random {chance}),"
        f" median distance {worded(median, '{:.0f} um', 'no vortices')}"
        f" (random {worded(random_median, '{:.0f} um', 'no vortices')})"
    )

ran = np.interp(CHECKED_AT, MIDDLES, 1 - curves[0, -1])
expected = np.interp(CHECKED_AT, MIDDLES, 1 - closed[0, -1])
assert abs(ran - expected) <= CHECK_TOLERANCE * expected, (ran, expected)
measured = summary["power"][np.isfinite(summary["power"][:, 0]), 0]
assert len(measured) >= 2 and np.all(np.diff(measured) > 0), measured
