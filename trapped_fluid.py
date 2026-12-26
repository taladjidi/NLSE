r"""
A fluid held by a ring of light
===============================

A beam on the red side of rubidium's D2 line is a fluid of light: it lowers its
own index, and so pushes itself outwards. Here a hollow beam near the D1 line
surrounds it. The hollow beam pumps the atoms it meets out of the ground state
that gives the fluid its index. The index falls there, and light keeps away from a
lower index: the ring is the wall of a box.

A trapped fluid is in the Thomas-Fermi regime when its own index and the trap's add
up to a constant wherever there is fluid. The page checks this, then asks what the
ring changes along the cell: the light kept inside, the phase gained on the axis,
and the time the fluid has to evolve,

.. math:: \tau = \int_0^L k\,c_s^2\,\mathrm{d}z,

with :math:`c_s` the speed of sound in units of the speed of light. It is the
number of healing lengths :math:`\xi = 1 / (k c_s)` a sound wave travels in the
cell; :doc:`nonlinear_phase_front` compares it with the phase.

The vapour is alkalichi's, two beams on moving atoms, solved every 0.5 mm by
``NonlocalChi``. For a given loss of light, the time was longest in hot and short
cells among the 75 settings we tried, from 110 to 150 °C and over the two beams'
detunings: this cell, 2.5 cm at 150 °C, is at the hot end of them.

alkalichi is installed by ``uv sync --group alkalichi``.
"""

import functools

import _figures
import _fluid_time
import _held_fluid
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _held_fluid import (
    L_CELL,
    RADIUS,
    RING_HALF,
    RING_POWER,
    RING_RADIUS,
    TEMPERATURE,
    TO_INTENSITY,
    TURN,
    clock,
    launch,
)
from _output import VELOCITY_CHANGING_CROSS_SECTION, cache_path, cached_run
from alkalichi.constants import CELL_RADIUS, RB87
from alkalichi.nonlocal_chi import chi_maps
from alkalichi.rates import number_density
from matplotlib.patches import Circle
from NLSE import NonlocalChi, Splitting
from scipy.constants import Boltzmann, c, h
from scipy.integrate import cumulative_trapezoid

matplotlib.style.use(_figures.STYLE)

WINDOW = 4e-3  # m, the transverse window
N_PTS = 512  # points a side: 7.8 um a point, the healing length is 16 um
PIXEL = WINDOW / N_PTS  # m, the solver's periodic grid step
CENTRE = N_PTS // 2  # the grid's point on the axis, along each side
# m, one solve of the atoms: slabs of 1 mm more than double the exit's ripple
SLAB = 0.5e-3
SUBSTEP = SLAB / 5  # m, a split step
STEP_END = SUBSTEP / 2  # m, a step this near a z has reached it
# the atoms are solved on every ATOMS_FACTOR-th point, 31 um apart: at 62 um the
# square grid shows as scallops along the fluid's edge
ATOMS_FACTOR = 4

HELD_REACH = 1.2  # of RADIUS: the fluid within it counts as held
FLAT_REACH = 0.8  # of RADIUS: the ripple is read within it
FILLED = 0.4  # of the axis' intensity: the Thomas-Fermi test reads down to it
AXIS_REACH = 5 * PIXEL  # m, "on the axis" is the mean within it
SHOWN_Z = (0.0, L_CELL / 2, L_CELL)  # m, slab ends where the intensities are kept
F2_SHARE = 5 / 8  # of the atoms are in F = 2: 5 of 87Rb's 8 ground states
MM = 1e3  # mm per m
CM = 1e2  # cm per m
UM = 1e6  # um per m
PER_MM2 = 1e-6  # W/mm^2 per W/m^2
PPM = 1e6  # an index change in units of 1e-6

HELD_LEAST = 0.95  # share of the light the ring holds at the exit, at least

CUT_FIGSIZE = (_figures.ONE_COLUMN, 3.6)  # inches: two panels stacked
MAPS_FIGSIZE = (_figures.TWO_COLUMNS, 4.0)  # inches: two rows of three maps
ALONG_FIGSIZE = (_figures.TWO_COLUMNS, 4.0)  # inches: two rows of two panels
STACKED = (2, 1)  # panels of a column figure
SQUARE = (2, 2)  # panels of the figure against z
TRAP_FIGSIZE = (_figures.TWO_COLUMNS, 2.3)  # inches: one row of three panels
TRAP_PANELS = (1, 3)  # panels of the Thomas-Fermi figure
TRAP_YLIM = (-4, 12)  # c_s^2, the range of the three planes' sums
ZERO_WIDTH = 0.5  # points, the line at zero under the sums
MAP_ROWS = 2  # free above, held below
HALF_WINDOW = WINDOW / 2 * MM  # mm, the radius the cuts reach
MAP_TICKS = (-1, 0, 1)  # mm, along both sides of a map
CIRCLE_WIDTH = 0.5  # points, the ring's crest on the maps
EXTENT = (-(WINDOW + PIXEL) / 2 * MM, (WINDOW - PIXEL) / 2 * MM)  # mm, a map's edges

# %%
# The vapour
# ----------
#
# The table holds the atoms' answer to both intensities; the transport carries
# the pumped atoms to where they are next seen, and stops them at the cell's wall.
# Both are in ``_held_fluid.py``, with the two beams, for the pages that launch
# into the same trap. The fluid's index is the one both beams leave in the vapour.


def fluid_index(fluid, ring):
    """Return the D2 index change both beams leave in the vapour.

    Args:
        fluid (ndarray): The fluid's intensity in W/m^2.
        ring (ndarray): The ring's intensity in W/m^2.

    Returns:
        ndarray: The real index change at each grid point.
    """
    chi = chi_maps(
        _held_fluid.medium(WINDOW, N_PTS, CELL_RADIUS),
        fluid,
        ring,
        undersampling=ATOMS_FACTOR,
        restriction="averaged",
    )[0]["D2"]
    return np.asarray(chi).real.astype(float) * _fluid_time.CHI_TO_INDEX


@functools.cache
def dark_index():
    """Return the index change of the vapour in the dark.

    Returns:
        ndarray: The D2 index change at each grid point with no light.
    """
    dark = np.zeros((N_PTS, N_PTS))
    return fluid_index(dark, dark)


def index_parts(fluid, ring):
    """Return the fluid's own index change and what the ring adds to it.

    Args:
        fluid (ndarray): The fluid's intensity in W/m^2.
        ring (ndarray): The ring's intensity in W/m^2.

    Returns:
        tuple: ``(own, wall)``: the D2 index with the fluid alone less that in
        the dark, and the index with both beams less that with the fluid alone.
    """
    alone = fluid_index(fluid, np.zeros_like(fluid))
    both = fluid_index(fluid, ring)
    return alone - dark_index(), both - alone


# %%
# The two beams
# -------------
#
# The fluid is a flat-top beam of 5 W and 1 mm radius, the ring a hollow beam of
# 1 W outside it.
#
# The ring was fitted to the fluid beforehand, by marches of both beams on the
# radius over 2.4 cm of the same vapour. That fit is not part of the gallery. It
# varied the ring's radius and half width and the width of the fluid's edge, and
# lowered one number: the worst ripple within 0.8 mm of the axis, plus the largest
# share of the light lost past 1.2 mm. The best of 39 trials, 0.027, has the ring at
# 1.331 mm with a half width of 0.174 mm, and an edge of 0.022 mm. The optimum is
# shallow: from 1.28 to 1.34 mm the last thirty trials all stay under 0.075. A ring
# of 0.5 W is used up before the exit, and leaves a ripple of 0.07.
#
# The speed of sound is read from the same vapour: with :math:`n(I)` its index,
# :math:`c_s^2 = -I\,\mathrm{d}n/\mathrm{d}I`, for a uniform change of the
# intensity and for waves of 200 µm, which moving atoms blur.


def readings(fluid, ring, r, k):
    """Return the powers, the fluid's time rates and the axis' phase rate.

    Args:
        fluid (ndarray): The fluid's intensity in W/m^2.
        ring (ndarray): The ring's intensity in W/m^2.
        r (ndarray): Distance of each grid point from the axis in m.
        k (float): The fluid's wavenumber in rad/m.

    Returns:
        tuple: The fluid's and the ring's powers and the fluid's within
        HELD_REACH of RADIUS in W; k c_s^2, a uniform change then the wave, and
        the phase rate on the axis, in rad/m. The phase rate on the axis is the
        index of both beams less the dark vapour's.
    """
    levels, squares = clock()
    rates = [
        k * np.sum(fluid * np.interp(fluid, levels, square)) / np.sum(fluid)
        for square in squares
    ]
    axis = k * (fluid_index(fluid, ring) - dark_index())[r <= AXIS_REACH].mean()
    powers = (fluid.sum(), ring.sum(), fluid[r <= HELD_REACH * RADIUS].sum())
    return (*(power * PIXEL**2 for power in powers), *rates, axis)


def keep(simu, A, z, i, kept):
    """Callback: read the beams at each slab's end and keep them at SHOWN_Z.

    Args:
        simu (CNLSE): The solver.
        A (array): Both fields after the step.
        z (float): The position after the step in m.
        i (int): The step's index; unused, the callback's signature.
        kept (dict): ``{"r": r, "rows": [], "fluid": {}, "ring": {}}``, filled.
    """
    z = float(z)
    if abs(z - SLAB * round(z / SLAB)) > STEP_END:
        return
    fluid, ring = TO_INTENSITY * np.abs(simu.to_numpy(A)) ** 2
    kept["rows"].append((z, *readings(fluid, ring, kept["r"], simu.k)))
    for n, at in enumerate(SHOWN_Z):
        if abs(z - at) <= STEP_END:
            kept["fluid"][n] = fluid.astype(np.float32)
            kept["ring"][n] = ring.astype(np.float32)


def propagated(ring_power):
    """Propagate both beams through the cell and return what is read along it.

    Args:
        ring_power (float): The ring's power in W; 0 leaves the fluid free.

    Returns:
        dict: ``z`` in m and, along it, ``fluid_power``, ``ring_power`` and
        ``held`` in W, ``rate_uniform``, ``rate_wave`` and ``rate_axis`` in
        rad/m; ``fluid`` and ``ring``, the intensities in W/m^2 at SHOWN_Z.
    """
    simu = _held_fluid.solver(WINDOW, N_PTS)
    r = np.hypot(simu.XX, simu.YY)
    field = launch(r, ring_power, PIXEL)
    kept = {"r": r, "rows": [], "fluid": {}, "ring": {}}
    keep(simu, field, 0.0, 0, kept)
    NonlocalChi(
        _held_fluid.medium(WINDOW, N_PTS, CELL_RADIUS),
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
    names = (
        "z",
        "fluid_power",
        "ring_power",
        "held",
        "rate_uniform",
        "rate_wave",
        "rate_axis",
    )
    along = dict(zip(names, np.array(kept["rows"]).T, strict=True))
    for beam in ("fluid", "ring"):
        along[beam] = np.stack([kept[beam][n] for n in range(len(SHOWN_Z))])
    return along


# %%
# The fluid goes through the cell twice: held by the ring, and free.

held, free = (
    cached_run(
        cache_path(
            "trapped_fluid",
            (ring_power, VELOCITY_CHANGING_CROSS_SECTION),
            _held_fluid.run_context("trapped_fluid.py"),
        ),
        propagated,
        ring_power,
    )
    for ring_power in (RING_POWER, 0.0)
)


# %%
# The wall at the entrance
# ------------------------
#
# Alone, the fluid sits at the bottom of the index it has lowered itself, 800e-6
# under the dark vapour: its edge is pushed out. The ring takes the index outside
# the fluid down to 910e-6 under it, below the fluid's own.


def entrance_figure(x, fluid, ring):
    """Draw both beams and the fluid's index along a radius at the entrance.

    Args:
        x (ndarray): The grid's coordinates along one axis in m.
        fluid (ndarray): The fluid's intensity in W/m^2.
        ring (ndarray): The ring's intensity in W/m^2.
    """
    own, wall = index_parts(fluid, ring)
    r = x[CENTRE:] * MM
    _, axes = plt.subplots(*STACKED, figsize=CUT_FIGSIZE, sharex=True)
    for name, beam in (("fluid", fluid), ("ring", ring)):
        axes[0].plot(r, beam[CENTRE, CENTRE:] * PER_MM2, label=name)
    for label, index, line in (("with the ring", own + wall, "-"), ("free", own, "--")):
        axes[1].plot(r, index[CENTRE, CENTRE:] * PPM, f"C0{line}", label=label)
    axes[0].set_ylabel(r"intensity (W/mm$^2$)")
    axes[1].set_ylabel(r"index change ($10^{-6}$)")
    axes[1].set_xlabel("r (mm)")
    axes[1].set_xlim(0, HALF_WINDOW)
    for ax in axes:
        ax.legend()
    _figures.letter_panels(axes)


simu = _held_fluid.solver(WINDOW, N_PTS)
x, radius_map = simu.X, np.hypot(simu.XX, simu.YY)
entrance_figure(x, held["fluid"][0], held["ring"][0])
plt.show()

# %%
# Free and held
# -------------
#
# The free fluid spreads a halo round itself. The held one stops short of the
# ring's crest, the dashed circle, and what the wall sends back shows as a thin
# dark circle near its edge at the exit.
#
# The centre is flat in both, because it was launched flat. News of the edge
# travels at the speed of sound, :math:`\tau \simeq 13` healing lengths of 16 µm
# in the whole cell, a fifth of the radius: the ring does not make the plateau,
# it keeps the edge from eating it.


def maps_figure(free_maps, held_maps):
    """Draw the fluid's intensity at SHOWN_Z, free above and held below.

    Args:
        free_maps (ndarray): The free fluid's intensities in W/m^2.
        held_maps (ndarray): The held fluid's.
    """
    top = max(free_maps.max(), held_maps.max()) * PER_MM2
    fig, axes = plt.subplots(
        MAP_ROWS, len(SHOWN_Z), figsize=MAPS_FIGSIZE, sharex=True, sharey=True
    )
    for row, maps in zip(axes, (free_maps, held_maps)):
        for ax, intensity in zip(row, maps):
            image = ax.imshow(
                intensity * PER_MM2,
                cmap="gray",
                vmin=0,
                vmax=top,
                origin="lower",
                extent=(*EXTENT, *EXTENT),
            )
    for ax, z in zip(axes[0], SHOWN_Z):
        ax.set(title=f"z = {z * CM:g} cm", xticks=MAP_TICKS, yticks=MAP_TICKS)
    for ax in axes[1]:
        crest = Circle(
            (0, 0),
            RING_RADIUS * MM,
            fill=False,
            edgecolor="white",
            linestyle="--",
            linewidth=CIRCLE_WIDTH,
        )
        ax.add_patch(crest)
        ax.set_xlabel("x (mm)")
    axes[0, 0].set_ylabel("free, y (mm)")
    axes[1, 0].set_ylabel("held, y (mm)")
    fig.colorbar(image, ax=axes, label=r"fluid intensity (W/mm$^2$)")
    _figures.letter_panels(axes[:, 0])


maps_figure(free["fluid"], held["fluid"])
plt.show()

# %%
# The Thomas-Fermi regime
# -----------------------
#
# Half-way through the cell (b), the index is split in two: what the fluid does to
# it alone, and what the ring adds. Each is drawn from its value on the axis, in
# units of :math:`c_s^2` there. Across the edge, down to 0.4 of the central
# intensity, the fluid's own index climbs by :math:`3.6\,c_s^2` and the wall's
# falls by nearly as much: the sum stays within :math:`0.22\,c_s^2`. Further out the
# wall outweighs the fluid's own index, by :math:`1.55\,c_s^2` at 1.30 mm: that is
# the barrier.
#
# The balance does not last (c). At the entrance the barrier is
# :math:`1.9\,c_s^2` and the sum within :math:`0.4\,c_s^2`. At the exit the ring has
# 12 % of its power left: the sum is :math:`0.65\,c_s^2` off across the edge, and
# above its value on the axis everywhere outside. The barrier is gone: the cell uses
# this ring up.


def profile(values, r):
    """Return a map's mean over angle, at every PIXEL of radius to the window's edge.

    Args:
        values (ndarray): The map on the grid.
        r (ndarray): Distance of each grid point from the axis in m.

    Returns:
        ndarray: The means at radii 0, PIXEL, ..., N_PTS // 2 - 1 pixels.
    """
    bins = np.rint(r / PIXEL).astype(int).ravel()
    return (np.bincount(bins, values.ravel()) / np.bincount(bins))[:CENTRE]


def sound_squared(intensity):
    """Return the fluid's c_s^2 / c^2 for a uniform change at an intensity.

    Args:
        intensity (float): The fluid's intensity in W/m^2.

    Returns:
        float: The sound speed squared in units of c^2.
    """
    levels, squares = clock()
    return np.interp(intensity, levels, squares[0])


def plane(n):
    """Return the held fluid's profiles at one of SHOWN_Z.

    Args:
        n (int): The plane's index in SHOWN_Z.

    Returns:
        dict: ``intensity``, the profile in W/m^2; ``axis``, the mean intensity
        on the axis; ``parts``, the profiles of the fluid's own index, the
        wall's and their sum, by label, each less its value on the axis, over
        c_s^2 at ``axis``.
    """
    fluid = held["fluid"][n]
    on_axis = radius_map <= AXIS_REACH
    axis = fluid[on_axis].mean()
    own, wall = index_parts(fluid, held["ring"][n])
    parts = {
        label: (profile(index, radius_map) - index[on_axis].mean())
        / sound_squared(axis)
        for label, index in (("own", own), ("wall", wall), ("sum", own + wall))
    }
    return {"intensity": profile(fluid, radius_map), "axis": axis, "parts": parts}


def trap_figure(r, free_intensity, planes):
    """Draw the fluid at mid-cell, the indices that hold it and their sums.

    Args:
        r (ndarray): The profiles' radii in m.
        free_intensity (ndarray): The free fluid's profile at L/2 in W/m^2.
        planes (list): What ``plane`` returns at each of SHOWN_Z.
    """
    _, axes = plt.subplots(*TRAP_PANELS, figsize=TRAP_FIGSIZE)
    middle = planes[SHOWN_Z.index(L_CELL / 2)]
    axes[0].plot(r * MM, middle["intensity"] * PER_MM2, "C0-", label="held")
    axes[0].plot(r * MM, free_intensity * PER_MM2, "C0--", label="free")
    for label, values in middle["parts"].items():
        axes[1].plot(r * MM, values, label=label)
    axes[2].axhline(0, color="gray", linewidth=ZERO_WIDTH)
    for z, at in zip(SHOWN_Z, planes, strict=True):
        axes[2].plot(r * MM, at["parts"]["sum"], label=f"z = {z * CM:g} cm")
    axes[0].set_ylabel(r"intensity (W/mm$^2$)")
    for ax in axes[1:]:
        ax.set_ylabel(r"index change from the axis ($c_s^2$)")
    axes[2].set_ylim(*TRAP_YLIM)
    for ax in axes:
        ax.set_xlabel("r (mm)")
        ax.set_xlim(0, HALF_WINDOW)
        ax.legend()
    _figures.letter_panels(axes)


radii = np.arange(CENTRE) * PIXEL
planes = [plane(n) for n in range(len(SHOWN_Z))]
middle = SHOWN_Z.index(L_CELL / 2)
trap_figure(radii, profile(free["fluid"][middle], radius_map), planes)
plt.show()

# %%
# What the ring changes along the cell
# ------------------------------------
#
# The phase on the axis is 159 rad with the ring and 157 rad without: a few of the
# atoms the ring pumped reach the axis.
#
# The time changes little, and which way depends on the wavelength. For waves of
# 200 µm it is 12.3 with the ring and 11.6 without. For a uniform change it is 13.1
# with the ring and 15.1 without: the free fluid's halo is dilute, and in this
# saturated vapour a uniform change travels faster at the halo's intensities than
# at the fluid's.
#
# The ring's gain is elsewhere. All of the fluid is still inside at the exit, not
# 92 %; 56 % of its power is transmitted, not 48 %; and its intensity varies by 3 %
# rms within 0.8 mm of the axis, not 10 %.


def along_figure(held_run, free_run):
    """Draw the two runs against z.

    Args:
        held_run (dict): The held fluid's run, as ``propagated`` returns it.
        free_run (dict): The free fluid's.
    """
    _, grid = plt.subplots(*SQUARE, figsize=ALONG_FIGSIZE, sharex=True)
    share, ring, tau, phase = grid.ravel()
    for run, line, name in ((held_run, "-", "held"), (free_run, "--", "free")):
        z = run["z"] * CM
        share.plot(z, run["held"] / run["fluid_power"], f"C0{line}", label=name)
        for colour, rate, change in (
            ("C0", "rate_uniform", "uniform"),
            ("C1", "rate_wave", r"200 $\mu$m waves"),
        ):
            tau.plot(
                z,
                cumulative_trapezoid(run[rate], run["z"], initial=0),
                f"{colour}{line}",
                label=f"{name}, {change}",
            )
        phase.plot(
            z,
            cumulative_trapezoid(run["rate_axis"], run["z"], initial=0),
            f"C0{line}",
            label=name,
        )
    ring.plot(held_run["z"] * CM, held_run["ring_power"] / held_run["ring_power"][0])
    share.set_ylabel(f"share within {HELD_REACH:g} R")
    ring.set_ylabel("ring power left")
    tau.set_ylabel(r"fluid time $\tau$")
    phase.set_ylabel("phase on the axis (rad)")
    for ax in grid[1]:
        ax.set_xlabel("z (cm)")
    for ax in (share, tau, phase):
        ax.legend()
    _figures.letter_panels(grid.ravel())


along_figure(held, free)
plt.show()

# %%
# The numbers in the text:


def ripple(intensity):
    """Return the rms of an intensity over its mean, within FLAT_REACH of RADIUS.

    Args:
        intensity (ndarray): The intensity on the grid in W/m^2.

    Returns:
        float: The rms over the mean, no unit.
    """
    inside = intensity[radius_map <= FLAT_REACH * RADIUS]
    return inside.std() / inside.mean()


def balance(z, at, r):
    """Return the line on the Thomas-Fermi balance at one plane.

    Args:
        z (float): The plane's position in m.
        at (dict): What ``plane`` returns there.
        r (ndarray): The profiles' radii in m.

    Returns:
        str: The radius filled, the largest own index and sum within it, and
        the barrier with its radius.
    """
    parts = at["parts"]
    filled = at["intensity"] >= FILLED * at["axis"]
    wall = (r >= RADIUS) & (r <= RING_RADIUS + RING_HALF)
    lowest = parts["sum"][wall].argmin()
    return (
        f"at z = {z * CM:g} cm, out to {r[filled].max() * MM:.2f} mm where the "
        f"fluid falls to {FILLED:g} of its axis: own index up to "
        f"{parts['own'][filled].max():.2f} c_s^2, the sum within "
        f"{np.abs(parts['sum'][filled]).max():.2f} c_s^2; the sum's minimum "
        f"past the fluid is {parts['sum'][wall][lowest]:.2f} c_s^2 at "
        f"{r[wall][lowest] * MM:.2f} mm"
    )


for z, at in zip(SHOWN_Z, planes, strict=True):
    print(balance(z, at, radii))
own, wall = index_parts(held["fluid"][0], held["ring"][0])
print(
    f"at the entrance: own index on the axis "
    f"{own[radius_map <= AXIS_REACH].mean() * PPM:.0f}e-6, smallest own + wall "
    f"{(own + wall).min() * PPM:.0f}e-6"
)
print(
    f"ring power left at the exit {held['ring_power'][-1] / held['ring_power'][0]:.3f}"
)
for name, run in (("held", held), ("free", free)):
    taus = [np.trapezoid(run[rate], run["z"]) for rate in ("rate_uniform", "rate_wave")]
    print(
        f"{name}: transmission {run['fluid_power'][-1] / run['fluid_power'][0]:.3f}, "
        f"share held {run['held'][-1] / run['fluid_power'][-1]:.3f}, "
        f"tau {taus[0]:.2f} uniform and {taus[1]:.2f} at 200 um, "
        f"dephasing {np.trapezoid(run['rate_axis'], run['z']):.1f} rad, "
        f"ripple {ripple(run['fluid'][-1]):.3f}"
    )
xi = 1 / (simu.k * np.sqrt(sound_squared(planes[middle]["axis"])))
print(
    f"xi on the axis at L/2: {xi * UM:.1f} um, R / xi {RADIUS / xi:.0f}, held tau at "
    f"the exit {np.trapezoid(held['rate_uniform'], held['z']):.1f}"
)
assert held["held"][-1] / held["fluid_power"][-1] > HELD_LEAST
assert (
    free["held"][-1] / free["fluid_power"][-1]
    < held["held"][-1] / held["fluid_power"][-1]
)

# %%
# What the wall costs
# -------------------
#
# The ring loses 42 W/m at the entrance and 25 W/m at the exit, where 12 % of its
# power is left. The loss is a flux of atoms. Each one that flies in through the
# ring's outer edge in the state the ring pumps takes a few photons with it: 3.5 at
# the entrance, if the atoms cross that edge at the rate of a gas at rest.
#
# The ring's power falls eight times along the cell and its loss by less than half:
# the atoms set it more than the light does. A longer or a hotter cell should then
# need a stronger ring, nearly in proportion to its length and its density. That is
# an estimate, not a run of this page.

loss, last_loss = (
    -np.diff(np.interp((start, start + SLAB), held["z"], held["ring_power"]))[0] / SLAB
    for start in (0.0, L_CELL - SLAB)
)
speed = np.sqrt(8 * Boltzmann * TEMPERATURE / (np.pi * RB87.mass))
edge_length = TURN * (RING_RADIUS + RING_HALF)
flux = F2_SHARE * float(number_density(TEMPERATURE)) * speed / 4 * edge_length
photon = h * c / _held_fluid.vapour().wavelength["D1"]
print(
    f"ring loss {loss:.1f} W/m over the first slab and {last_loss:.1f} over the "
    f"last; {flux:.2e} atoms/s a metre through its outer edge, "
    f"{loss / flux / photon:.1f} photons an atom"
)
