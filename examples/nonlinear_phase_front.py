"""
The largest nonlinear phase of a vapour cell
============================================

How much nonlinear phase can the fit page's cell, 20 cm of 87Rb, give a beam
of 5 W, and at what transmission? The page scans the vapour's temperature,
the laser's detuning and the beam's waist, and keeps the front: the points no
other beats on both the phase and the transmission.

The phase is the beam's on its axis at the cell's exit, minus the same at
vanishing power. It is followed along the cell, step by step, so that it is
not folded into one turn. At vanishing power it is the Gouy phase,
``-arctan(L / z_R)``: the solver's frame takes out the vapour's linear index.
One solve a waist at vanishing power checks this.

The model is the fit page's: alkalichi's one-beam vapour with transport,
solved once per slab by ``NonlocalChi`` on the nodes of ``NLSE_radial``. The
detunings are on the red side of the line, where the vapour defocuses.

A point counts only if four numbers allow it. Its transmission is over
``T_FLOOR``: below, the exit holds too little light to read. Its on-axis phase
rate never jumps by ``MAX_JUMP`` from one step to the next: where the beam's
axis goes dark inside the cell, the phase slips and is no longer defined. Nor
does the phase turn by ``MAX_Z_STEP`` in one step: nearer half a turn, the sum
along the cell would fold. And at most ``MAX_ALIASED`` of its power sits, in
any field kept along the cell (one step in ``FIELD_EVERY``, and the exit), on
nodes whose phase differs from their neighbour's by over a quarter turn: past
that the radius is too coarse.
The front's points are solved again on twice the nodes.

Then the same phase at different absorptions: for each phase of
``PROFILE_PHASES``, points of the scan taken evenly by rank of transmission,
with their power and their phase along the cell.

Then, what that difference does to a beam: a vortex and an antivortex on
the same beam, through two vapours that give it the same phase at the exit,
one early in the cell, the other evenly along it.

Last, how far the fluid evolves in those vapours: its time ``tau``, which is
not the phase once the vapour saturates and its atoms move.

alkalichi is installed by ``uv sync --group alkalichi``. The scan is kept in
``examples/output``, one file a temperature, and redone when an input
changes; an edit to the page's own functions does not redo it (delete the
files); ``examples/output/nonlinear_phase_front.log`` follows it.
"""

import dataclasses
import importlib.metadata
import itertools
import math
import time
from concurrent.futures import ThreadPoolExecutor

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import (
    VELOCITY_CHANGING_CROSS_SECTION,
    cache_path,
    cached_run,
    output_path,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from NLSE import NLSE, NLSE_radial, NonlocalChi, utils as nlse_utils
from scipy.constants import c, epsilon_0
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

matplotlib.style.use(_figures.STYLE)

L_CELL = 0.2  # m, the fit page's cell
POWER = 5.0  # W, the laser's maximum
LOW_POWER = 1e-9  # W, the vanishing-power check
REACH = 16e-3  # m, the fit page's disc
SLAB = 2e-3  # m, the fit page's
SUBSTEP = 100e-6  # m, the fit page's; the solver lowers it on fine nodes
TOP_MARGIN = 1.5  # pumping table's top over the entrance peak intensity
FIELD_EVERY = 10  # steps between the whole fields kept for the aliasing number
ALIASED_STEP = np.pi / 2  # rad between neighbouring nodes
T_FLOOR = 1e-3  # transmission under which a point is discarded
MAX_Z_STEP = 2.5  # rad a step on the axis, under pi; the fastest good run: 1.39
# rad a SUBSTEP between consecutive steps' rates: the scan's dark axes read
# 0.27 to 3.7, its other points 0.081 at most
MAX_JUMP = 0.1
MAX_ALIASED = 0.1  # of the power: wrong runs read 0.78 and 0.95, right ones 0.077
KELVIN = 273.15  # K at 0 C
MM = 1e3  # mm per m
GHZ = 1e9  # Hz per GHz
CM = 1e2  # cm per m
# C; the three axes are one line each
TEMPERATURES = (100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0)
# Hz from F = 2 to F' = 3 of the 87Rb D2 line: -0.25 to -10 GHz; at 1 mm, 90
# to 130 C, the phase peaks near -0.45 GHz
DETUNINGS = (-0.25 * GHZ, -0.5 * GHZ, -0.75 * GHZ, *(-GHZ * n for n in range(1, 11)))
# mm, 1/e^2 radius; the owner: under 1 mm a beam is unusable
WAISTS = (1.0, 1.25, 1.55, 1.95, 2.4, 3.0)
# the scan's most transparent corner, for the Gouy check
CLEAR = (min(TEMPERATURES), min(DETUNINGS))
# nodes on the 16 mm disc: at 1 mm, 120 C, -2 GHz half of them alias 0.14 of
# the power, these 2e-6
# alkalichi's Metal radial solve wants 64 nodes a leaf (metal.py:284-285 at
# 8e939f0), 16 leaves up to 8192 nodes (hierarchical._layout): a multiple
# of 1024, at most 4096 on the 16 mm disc
NODES = 2048
# scan points side by side on Metal: the stress run under a GPU hog took
# 85-90 s a round of 30 against 571 s serial, 0/30 differ in all three
# rounds. Elsewhere the scan stays serial: on CPU four attempts oversubscribe
# FFTW's and alkalichi's thread pools (the docs build hung 6 h on it), and
# CuPy workers have no stream in their thread
SCAN_THREADS = 4
RECHECK_NODES = 2 * NODES  # the front's points again
CURVE_POINTS = 201  # positions along the cell kept for a curve
CURVE_Z = np.linspace(0, L_CELL, CURVE_POINTS)  # m, those positions
GOUY_TOL = 2e-4  # rad: the low-power phase is within 7.1e-5 of Gouy's, any waist
RECHECK_TOL = 0.05  # rad: the front's points move by 0.019 at most on 4096 nodes
PEAK_OVER_MEAN = 2  # a Gaussian's peak intensity over P / (pi w^2)
WINDOW_OVER_REACH = 2  # NLSE_radial's window is the disc's diameter
FIELD_TO_INTENSITY = c * epsilon_0 / 2  # W/m^2 per (V/m)^2
# every number a solve reads: every cache's key carries them
NUMERICS = (
    L_CELL, POWER, LOW_POWER, REACH,
    VELOCITY_CHANGING_CROSS_SECTION, SLAB, SUBSTEP, TOP_MARGIN, FIELD_EVERY,
    ALIASED_STEP, KELVIN, MM, PEAK_OVER_MEAN, WINDOW_OVER_REACH,
    FIELD_TO_INTENSITY,
)  # fmt: skip
FIELDS = ("phase", "z_step", "jump", "aliased", "transmission")  # what a solve returns
FRONT_FIGSIZE = (_figures.MIDDLE_COLUMN, 3.4)  # inches
MAPS_FIGSIZE = (_figures.TWO_COLUMNS, 2.3)  # inches: three maps side by side
LEGEND_COLUMNS = 3  # the legend stays under the points
PROFILE_PHASES = (100.0, 2000.0)  # rad, sign dropped: far from the line, near it
PROFILE_BAND = 0.12  # on the log of the phase: about 12 % around a target
PROFILE_CURVES = 5  # points drawn a target, evenly by rank of transmission
PROFILE_RTOL = 1e-3  # a profile's exit numbers against the scan's: the same solve
PROFILES_FIGSIZE = (_figures.TWO_COLUMNS, 4.5)  # inches: a row a target phase
PROFILE_COLUMNS = 2  # panels a row: the power, the phase
PAIR_EARLY = (150.0, -5 * GHZ)  # C, Hz: the phase comes early, T = 0.082
PAIR_EVEN_TEMPERATURE = 100.0  # C: nearly clear, the phase comes evenly
PAIR_EVEN_BRACKET = (-2 * GHZ, -GHZ)  # Hz, around the equal phase's -1.71 GHz
PAIR_DETUNING_TOL = 1e5  # Hz: 0.01 rad of exit phase, at 0.1 rad a MHz
PAIR_WAIST = 1.0  # mm, the front's
PAIR_N = 768  # pixels a side, 10 um each: on 15 um ones a core moves a pixel
PAIR_WINDOW = 7.68e-3  # m: the early vapour's beam ends 2.5 mm from its axis
PAIR_COARSEN = 2  # the vapour's pixel over the field's
PAIR_SEPARATION = 300e-6  # m between the cores at the entrance, along x
PAIR_CORE = 30e-6  # m, a core's radius at the entrance
PAIR_CHARGES = (1, -1)  # the vortex at -PAIR_SEPARATION / 2, the antivortex facing
PAIR_RUNS = ((), PAIR_CHARGES)  # the plain beam, then the beam with its pair
PAIR_Z = (0.05, 0.10, 0.15)  # m, where the field is kept, besides the exit
PAIR_VIEW = 0.6e-3  # m, half the side of the square kept and drawn
PAIR_PHASE_TOL = 0.2  # rad between two solves of one phase: 0.06 at most
PAIR_RIM = 0.05  # of the window's side: the border that stays dark
PAIR_RIM_POWER = 1e-4  # of the power, the most on that border: 4.4e-6 measured
PAIR_FIGSIZE = (_figures.TWO_COLUMNS, 6.6)  # inches: density, phase rows
PAIR_ROWS = 2  # rows a vapour: the density, the phase
CURVES_FIGSIZE = (_figures.WIDE_COLUMN, 2.3)  # inches: phase, power
RIPPLE = 1e-2  # of the intensity: the change the sound speed is read from
RIPPLE_WAVELENGTH = 200e-6  # m, a short wave of the fluid
RIPPLE_PERIODS = 4  # wavelengths on the plane it is read on
RIPPLE_N = 64  # pixels a side of that plane
SOUND_LEVELS = 48  # intensities the sound speed is read at, evenly on their log
SOUND_FLOOR = 10.0  # W/m^2: below, its square is taken linear in the intensity
TIMES_FIGSIZE = (_figures.TWO_COLUMNS, 6.0)  # inches: a row a group of vapours
MINUS = "\N{MINUS SIGN}"
TURN = 2 * np.pi  # rad
UM = 1e6  # um per m
LOG = "nonlinear_phase_front.log"  # in examples/output: the scan's progress
# alkalichi's commit as uv installed it: a repin redoes the runs.
ALKALICHI_BUILD = (
    importlib.metadata.distribution("alkalichi").read_text("direct_url.json") or ""
).encode()
assert NODES % 1024 == 0


def keep(simu, A, z, i, kept):
    """Keep the innermost node every step, the field every FIELD_EVERY, lazily.

    Args:
        simu (NLSE_radial): The solver; unused, the callback's signature.
        A (array): The field after the step.
        z (float): The position after the step in m.
        i (int): The step's index.
        kept (dict): ``{"z": [], "axis": [], "fields": [], "field_z": []}``,
            appended to.
    """
    kept["z"].append(float(z))
    kept["axis"].append(A[..., 0] + 0)
    if i % FIELD_EVERY == 0:
        kept["fields"].append(A + 0)
        kept["field_z"].append(float(z))


def aliased_power(fields, area):
    """Return the largest fraction of the power on nodes ALIASED_STEP from the next.

    Args:
        fields (array): The kept fields, one row each, on the nodes.
        area (array): Each node's area in m^2.

    Returns:
        float: The largest fraction over the kept fields.
    """
    steps = np.abs(np.angle(fields[:, 1:] * np.conj(fields[:, :-1])))
    weight = np.abs(fields) ** 2 * area
    return float(
        np.max(np.sum(weight[:, :-1] * (steps > ALIASED_STEP), axis=1) / weight.sum(1))
    )


def phase_along(z, z_steps, rayleigh):
    """Return the nonlinear phase at CURVE_Z along the cell.

    Args:
        z (list): Each step's end in m.
        z_steps (array): The on-axis phase of each step in rad.
        rayleigh (float): The beam's Rayleigh length in m.

    Returns:
        array: The summed phase minus the Gouy phase, in rad, at ``CURVE_Z``.
    """
    summed = np.interp(CURVE_Z, [0.0, *z], [0.0, *np.cumsum(z_steps)])
    return summed + np.arctan(CURVE_Z / rayleigh)


def power_along(field_z, powers):
    """Return the power over the entrance's at CURVE_Z along the cell.

    Args:
        field_z (list): The position of each kept field in m.
        powers (array): The power over the entrance's of each kept field,
            then of the exit field.

    Returns:
        array: The power over the entrance's at ``CURVE_Z``.
    """
    return np.interp(CURVE_Z, [0.0, *field_z, L_CELL], [1.0, *powers])


def vapour(temperature_c, detuning, waist_mm):
    """Return the vapour's pumping table and its transport.

    Args:
        temperature_c (float): The vapour's temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.
        waist_mm (float): The Gaussian's 1/e^2 radius in mm, which sets the
            table's top intensity.

    Returns:
        tuple: The pumping table and the transport in the cell.
    """
    top = TOP_MARGIN * PEAK_OVER_MEAN * POWER / (np.pi * (waist_mm / MM) ** 2)
    table = build_pumping_table(temperature_c + KELVIN, detuning, intensity_max=top)
    transport = default_transport(
        table,
        CELL_RADIUS,
        velocity_changing_cross_section=VELOCITY_CHANGING_CROSS_SECTION,
    )
    return table, transport


def solve(power, waist_mm, temperature_c, detuning, nodes):
    """Return the run's five numbers, its phase and its power along the cell.

    Args:
        power (float): The beam's power in W.
        waist_mm (float): The Gaussian's 1/e^2 radius in mm.
        temperature_c (float): The vapour's temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.
        nodes (int): Nodes on the REACH disc.

    Returns:
        tuple: A tuple of four. First the names of ``FIELDS``, in that order:
        the phase minus the Gouy phase in rad, the largest on-axis phase step
        in rad, the largest change of the on-axis phase rate between
        consecutive steps, in rad a SUBSTEP, the largest aliased fraction of
        the power and the transmission. Second the phase minus the Gouy phase
        on ``CURVE_POINTS`` positions along the cell, in rad. Third the power
        over the entrance's on the same positions. Fourth the beam, the tuple
        ``(positions, intensity, area)``: the positions of the kept fields and
        the exit in m, their intensity on the nodes in W/m^2, one row a field,
        and the nodes' areas in m^2.
    """
    table, transport = vapour(temperature_c, detuning, waist_mm)
    simu = NLSE_radial(
        alpha=0, power=power, window=WINDOW_OVER_REACH * REACH, n2=0, V=None,
        L=L_CELL, NX=nodes, wvl=table.wavelength,
    )  # fmt: skip
    field = np.exp(-np.square(simu.X) / np.square(waist_mm / MM)).astype(np.complex64)
    medium = nonlocal_medium(radial_grid(nodes, REACH), table, transport)
    kept = {"z": [], "axis": [], "fields": [], "field_z": []}
    out = NonlocalChi(medium, slab_length=SLAB).out_field(
        simu, field, L_CELL, delta_z=SUBSTEP, callback=keep, callback_args=(kept,)
    )  # fmt: skip
    area = np.asarray(simu.node_area, dtype=float)
    # the entrance field is real and positive: phase 0
    axis = np.array([1.0, *(complex(simu.to_numpy(a)) for a in kept["axis"])])
    z_steps = np.angle(axis[1:] * np.conj(axis[:-1]))
    # rates, not steps: the medium's end cuts the last step short
    rates = z_steps / np.diff([0.0, *kept["z"]])
    rayleigh = np.pi * (waist_mm / MM) ** 2 / table.wavelength
    exit_field = simu.to_numpy(out)
    fields = np.array([*(simu.to_numpy(f) for f in kept["fields"]), exit_field])
    intensity = np.abs(fields) ** 2 * FIELD_TO_INTENSITY
    powers = np.sum(area * intensity, axis=1) / power
    numbers = (
        float(z_steps.sum() + np.arctan(L_CELL / rayleigh)),
        float(np.abs(z_steps).max()),
        float(np.abs(np.diff(rates)).max() * SUBSTEP),
        aliased_power(fields, area),
        float(powers[-1]),
    )
    return (
        numbers,
        phase_along(kept["z"], z_steps, rayleigh),
        power_along(kept["field_z"], powers),
        (np.array([*kept["field_z"], L_CELL]), intensity, area),
    )


def attempt(power, point, nodes):
    """Return solve's numbers, NaN where alkalichi's slab solve does not converge.

    Args:
        power (float): The beam's power in W.
        point (tuple): Waist in mm, temperature in C, detuning in Hz.
        nodes (int): Nodes on the REACH disc.

    Returns:
        tuple: ``solve``'s five numbers, five NaN on alkalichi's ``RuntimeError``.
    """
    try:
        return solve(power, *point, nodes)[0]
    except RuntimeError:
        return (np.nan,) * len(FIELDS)


def _attempt_points(points, threads):
    """Yield attempt's row per point, ``threads`` points at a time (1: serial)."""
    if threads <= 1:
        yield from map(
            attempt, itertools.repeat(POWER), points, itertools.repeat(NODES)
        )
        return
    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(
            attempt, itertools.repeat(POWER), points, itertools.repeat(NODES)
        )


def scan(temperature_c):
    """Solve every detuning and waist at one temperature, logging the progress.

    Args:
        temperature_c (float): The vapour's temperature in C.

    Returns:
        dict: One ``(len(DETUNINGS), len(WAISTS))`` array per name of ``FIELDS``.
    """
    points = [
        (waist, temperature_c, detuning)
        for detuning, waist in itertools.product(DETUNINGS, WAISTS)
    ]
    # Threading pays on Metal only: CPU oversubscribes the pools, and a
    # CuPy worker has no stream in its thread
    threads = SCAN_THREADS if nlse_utils.__BACKEND__ == "MLX" else 1
    rows = []
    began = time.perf_counter()
    for done, row in enumerate(_attempt_points(points, threads), 1):
        rows.append(row)
        rate = (time.perf_counter() - began) / done
        eta = rate * (len(points) - done)
        with open(output_path(LOG), "a") as log:
            log.write(
                f"{temperature_c:.0f} C: {done}/{len(points)} points, "
                f"{rate:.1f} s a point, ETA {eta:.0f} s\n"
            )
    shape = (len(DETUNINGS), len(WAISTS))
    return {
        name: np.array(column).reshape(shape)
        for name, column in zip(FIELDS, np.array(rows).T, strict=True)
    }


def scan_cache_path(temperature_c):
    """Return where one temperature's scan is kept.

    Args:
        temperature_c (float): The vapour's temperature in C.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    inputs = (temperature_c, NODES, len(DETUNINGS), *DETUNINGS, *WAISTS, *NUMERICS)
    return cache_path("nonlinear_phase_front", inputs, ALKALICHI_BUILD)


def gouy_check():
    """Solve each waist at vanishing power in the scan's most transparent corner.

    Returns:
        dict: ``"phase"``, the phase minus the Gouy phase in rad per waist.
    """
    return {
        "phase": np.array(
            [solve(LOW_POWER, waist, *CLEAR, NODES)[0][0] for waist in WAISTS]
        )
    }


def front(merit, transmission):
    """Return the points no other beats on both merit and transmission.

    Args:
        merit (array): 1D, the larger the better.
        transmission (array): 1D, the larger the better.

    Returns:
        array: Their indices, by falling transmission.
    """
    order = np.lexsort((-merit, -transmission))
    best = np.maximum.accumulate(merit[order])
    lead = np.concatenate(([True], merit[order][1:] > best[:-1]))
    return order[lead]


def recheck(points):
    """Solve the points again on RECHECK_NODES; a failure stops the page.

    Args:
        points (array): ``(n, 3)``, each row waist in mm, temperature in C and
            detuning in Hz.

    Returns:
        dict: One length-n array per name of ``FIELDS``.
    """
    rows = [solve(POWER, *point, RECHECK_NODES)[0] for point in points]
    return {
        name: np.array(column)
        for name, column in zip(FIELDS, zip(*rows, strict=True), strict=True)
    }


def points_at(indices):
    """Return the scan's points at flat indices of its arrays.

    Args:
        indices (array): Flat indices into the scan's (temperature, detuning,
            waist) arrays.

    Returns:
        array: ``(n, 3)``, each row waist in mm, temperature in C and
        detuning in Hz.
    """
    at_t, at_detuning, at_waist = np.unravel_index(
        indices, (len(TEMPERATURES), len(DETUNINGS), len(WAISTS))
    )
    return np.column_stack(
        (
            np.take(WAISTS, at_waist),
            np.take(TEMPERATURES, at_t),
            np.take(DETUNINGS, at_detuning),
        )
    )


def spread(transmission, count):
    """Return at most count indices spread over the sorted transmissions.

    Args:
        transmission (array): 1D, at least one value.
        count (int): How many to return, fewer if there are fewer values.

    Returns:
        array: Indices into ``transmission``, by rising transmission.
    """
    order = np.argsort(transmission)
    ranks = np.linspace(0, order.size - 1, count).round().astype(int)
    return order[np.unique(ranks)]


def profiles(points):
    """Solve the points on NODES, keeping the phase and the power along the cell.

    Args:
        points (array): ``(n, 3)``, each row waist in mm, temperature in C and
            detuning in Hz.

    Returns:
        dict: ``"phase"``, the phase minus the Gouy phase in rad, and
        ``"power"``, the power over the entrance's, each
        ``(n, CURVE_POINTS)`` along the cell.
    """
    _, phases, powers, _ = zip(
        *(solve(POWER, *point, NODES) for point in points), strict=True
    )
    return {"phase": np.array(phases), "power": np.array(powers)}


def phase_gap(detuning, target):
    """Return the even vapour's exit phase minus the target, in rad.

    Args:
        detuning (float): The even vapour's, in Hz.
        target (float): The phase to reach, in rad.
    """
    numbers, *_ = solve(POWER, PAIR_WAIST, PAIR_EVEN_TEMPERATURE, detuning, NODES)
    return numbers[0] - target


def pair_vapours():
    """Solve PAIR_EARLY, then the even vapour at the detuning of equal exit phase.

    Returns:
        dict: ``"points"``, ``(2, 2)``, each row a temperature in C and a
        detuning in Hz, PAIR_EARLY first; ``"numbers"``, ``(2, len(FIELDS))``,
        ``solve``'s; ``"phase"`` and ``"power"``, ``(2, CURVE_POINTS)`` along
        the cell, as ``profiles`` returns them.
    """
    early = solve(POWER, PAIR_WAIST, *PAIR_EARLY, NODES)
    detuning = brentq(
        phase_gap, *PAIR_EVEN_BRACKET, args=(early[0][0],), xtol=PAIR_DETUNING_TOL
    )
    even = solve(POWER, PAIR_WAIST, PAIR_EVEN_TEMPERATURE, detuning, NODES)
    numbers, phases, powers, _ = zip(early, even, strict=True)
    return {
        "points": np.array([PAIR_EARLY, (PAIR_EVEN_TEMPERATURE, detuning)]),
        "numbers": np.array(numbers),
        "phase": np.array(phases),
        "power": np.array(powers),
    }


def gigahertz(detuning):
    """Return a detuning on the red side as text in GHz, with a true minus sign."""
    return f"{MINUS}{-detuning / GHZ:.3g}"


def sound_speed_squared(medium, intensity, pattern):
    """Return the fluid's sound speed squared, in units of c^2, for one pattern.

    It is minus the change of the index for a relative change of the intensity:
    I dn/dI, with n - 1 = chi / 2, read on the pattern itself.
    In a Kerr medium, chi = -2 abs(n2) I, it is abs(n2) I.

    Args:
        medium (NonlocalMedium): The vapour on a periodic plane with no wall.
        intensity (float): The intensity the pattern is added to, in W/m^2.
        pattern (array): The relative change along x, between -1 and 1.
    """
    more, less = (
        np.asarray(
            chi_map(
                medium,
                np.tile(intensity * (1 + change * pattern), (pattern.size, 1)),
                method="native",
            )[0]
        ).real
        for change in (RIPPLE, -RIPPLE)
    )
    answer = np.mean((more - less) * pattern) / np.mean(pattern**2)
    return -answer / (4 * RIPPLE)


def fluid_time(waist_mm, temperature_c, detuning):
    """Return tau along the cell for a uniform change and for RIPPLE_WAVELENGTH.

    Args:
        waist_mm (float): The Gaussian's 1/e^2 radius in mm.
        temperature_c (float): The vapour's temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.

    Returns:
        array: ``(2, CURVE_POINTS)``, the integral of k c_s^2 dz up to each of
        ``CURVE_Z``, c_s^2 averaged over the beam's power.
    """
    *_, (z, intensity, area) = solve(POWER, waist_mm, temperature_c, detuning, NODES)
    table, transport = vapour(temperature_c, detuning, waist_mm)
    x = (np.arange(RIPPLE_N) - RIPPLE_N // 2) * (
        RIPPLE_PERIODS * RIPPLE_WAVELENGTH / RIPPLE_N
    )
    medium = nonlocal_medium(
        plane_grid(x, x, math.inf),
        table,
        dataclasses.replace(transport, cell_radius=math.inf),
    )
    levels = np.geomspace(SOUND_FLOOR, intensity.max(), SOUND_LEVELS)
    weight = intensity * area
    times = []
    for pattern in (np.ones(RIPPLE_N), np.cos(TURN * x / RIPPLE_WAVELENGTH)):
        squares = [sound_speed_squared(medium, level, pattern) for level in levels]
        local = np.interp(intensity, [0.0, *levels], [0.0, *squares])
        rate = np.sum(local * weight, axis=1) / np.sum(weight, axis=1)
        rate = TURN / table.wavelength * np.interp(CURVE_Z, z, rate)
        times.append(cumulative_trapezoid(rate, CURVE_Z, initial=0))
    return np.array(times)


def fluid_times(points):
    """Return fluid_time of each point, logging the progress.

    Args:
        points (array): ``(n, 3)``, each row waist in mm, temperature in C and
            detuning in Hz.

    Returns:
        dict: ``"tau"``, ``(n, 2, CURVE_POINTS)``.
    """
    began = time.perf_counter()
    times = []
    for done, point in enumerate(points, 1):
        times.append(fluid_time(*point))
        rate = (time.perf_counter() - began) / done
        with open(output_path(LOG), "a") as log:
            log.write(
                f"tau: {done}/{len(points)} points, {rate:.1f} s a point, "
                f"ETA {rate * (len(points) - done):.0f} s\n"
            )
    return {"tau": np.array(times)}


def pair_beam(xx, yy, charges):
    """Return the entrance beam, with one vortex a charge along x.

    Args:
        xx (array): The plane grid's x in m.
        yy (array): The plane grid's y in m.
        charges (tuple): The cores' charges, +1 or -1, PAIR_SEPARATION apart
            and centred; empty for the plain beam.

    Returns:
        array: complex64; ``out_field`` scales it to the solver's power.
    """
    field = np.exp(-(xx**2 + yy**2) / (PAIR_WAIST / MM) ** 2).astype(complex)
    ranks = np.arange(len(charges), dtype=float)
    places = PAIR_SEPARATION * (ranks - ranks.mean()) if charges else ranks
    for x0, charge in zip(places, charges, strict=True):
        # r exp(i charge theta) = x + i charge y, for a charge of +1 or -1
        core = (xx - x0) + complex(0, charge) * yy
        field *= core / np.sqrt(np.abs(core) ** 2 + PAIR_CORE**2)
    return field.astype(np.complex64)


def keep_plane(simu, A, z, i, kept):
    """Keep the centre pixel every step, the field as each of PAIR_Z is passed.

    Args:
        simu (NLSE): The solver; unused, the callback's signature.
        A (array): The field after the step.
        z (float): The position after the step in m.
        i (int): The step's index; unused.
        kept (dict): ``{"axis": [], "fields": [], "centre": (row, column)}``,
            its lists appended to.
    """
    kept["axis"].append(A[kept["centre"]] + 0)
    if len(kept["fields"]) < len(PAIR_Z) and z >= PAIR_Z[len(kept["fields"])]:
        kept["fields"].append(A + 0)


def plane_aliased(field):
    """Return the fraction of the power on pixels ALIASED_STEP from a neighbour."""
    weight = np.abs(field) ** 2
    marked = np.zeros(field.shape, dtype=bool)
    marked[:, :-1] |= np.abs(np.angle(field[:, 1:] * np.conj(field[:, :-1]))) > (
        ALIASED_STEP
    )
    marked[:-1] |= np.abs(np.angle(field[1:] * np.conj(field[:-1]))) > ALIASED_STEP
    return float(weight[marked].sum() / weight.sum())


def rim_power(field):
    """Return the fraction of the power within PAIR_RIM of the window's sides."""
    weight = np.abs(field) ** 2
    rim = round(PAIR_RIM * field.shape[0])
    return float(1 - weight[rim:-rim, rim:-rim].sum() / weight.sum())


def plane_run(table, transport, charges):
    """Propagate the beam through one vapour on the plane grid.

    Args:
        table: alkalichi's pumping table of the vapour.
        transport: alkalichi's transport of its atoms.
        charges (tuple): The vortices' charges; empty for the plain beam.

    Returns:
        tuple: The grid's coordinates along one side in m; the fields at
        PAIR_Z and at the exit, on the host; the centre pixel's phase summed
        along the cell, in rad.
    """
    simu = NLSE(
        alpha=0, power=POWER, window=PAIR_WINDOW, n2=0, V=None, L=L_CELL,
        NX=PAIR_N, NY=PAIR_N, wvl=table.wavelength,
    )  # fmt: skip
    # the solver's own float32 axes: alkalichi allows their rounding at that dtype
    grid = plane_grid(simu.X[::PAIR_COARSEN], simu.Y[::PAIR_COARSEN], CELL_RADIUS)
    medium = nonlocal_medium(grid, table, transport)
    centre = (int(np.abs(simu.Y).argmin()), int(np.abs(simu.X).argmin()))
    kept = {"axis": [], "fields": [], "centre": centre}
    beam = pair_beam(simu.XX, simu.YY, charges)
    out = NonlocalChi(medium, slab_length=SLAB).out_field(
        simu, beam, L_CELL, delta_z=SUBSTEP, callback=keep_plane, callback_args=(kept,)
    )  # fmt: skip
    assert len(kept["fields"]) == len(PAIR_Z), "a field of PAIR_Z was not kept"
    fields = np.array([simu.to_numpy(f) for f in (*kept["fields"], out)])
    # the entrance's centre is real, positive for the plain beam: phase 0
    axis = np.array([1.0, *(complex(simu.to_numpy(a)) for a in kept["axis"])])
    turned = float(np.angle(axis[1:] * np.conj(axis[:-1])).sum())
    return np.asarray(simu.X, dtype=float), fields, turned


def pair_run(temperature_c, detuning):
    """Propagate the plain beam, then the beam with its pair, through one vapour.

    Args:
        temperature_c (float): The vapour's temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.

    Returns:
        dict: ``"fields"``, the pair's at PAIR_Z and at the exit, cut to
        PAIR_VIEW; ``"x"``, the cut's coordinates along one side in m;
        ``"plain_phase"``, the plain beam's phase at its centre minus the Gouy
        phase, in rad; ``"aliased"`` and ``"rim"``, the largest aliased
        fraction of the power and the largest on the window's border, over
        both runs' fields; ``"transport_length"`` in m.
    """
    table, transport = vapour(temperature_c, detuning, PAIR_WAIST)
    began = time.perf_counter()
    runs = []
    for done, charges in enumerate(PAIR_RUNS, 1):
        runs.append(plane_run(table, transport, charges))
        rate = (time.perf_counter() - began) / done
        with open(output_path(LOG), "a") as log:
            log.write(
                f"pair, {temperature_c:.0f} C: {done}/{len(PAIR_RUNS)} runs, "
                f"{rate:.0f} s a run, ETA {rate * (len(PAIR_RUNS) - done):.0f} s\n"
            )
    (x, plain, turned), (_, paired, _) = runs
    seen = np.abs(x) <= PAIR_VIEW
    rayleigh = np.pi * (PAIR_WAIST / MM) ** 2 / table.wavelength
    return {
        "fields": paired[:, seen][:, :, seen],
        "x": x[seen],
        "plain_phase": turned + np.arctan(L_CELL / rayleigh),
        "aliased": max(plane_aliased(field) for field in (*plain, *paired)),
        "rim": max(rim_power(field) for field in (*plain, *paired)),
        "transport_length": transport.speed / transport.rate,
    }


def cores(field, x):
    """Return where the phase of a field cut to PAIR_VIEW winds.

    Args:
        field (array): ``(n, n)``, complex, rows along y.
        x (array): The coordinates of its columns, and of its rows, in m.

    Returns:
        tuple: The ``(m, 2)`` centres, x then y in m, of the squares of four
        neighbouring pixels the phase winds round, sorted by x, and their
        ``m`` charges.
    """
    along_x = np.angle(field[:, 1:] * np.conj(field[:, :-1]))
    along_y = np.angle(field[1:] * np.conj(field[:-1]))
    # round one square, anticlockwise: its bottom, right, top and left sides
    turns = np.rint(
        (along_x[:-1] + along_y[:, 1:] - along_x[1:] - along_y[:, :-1]) / TURN
    )
    rows, columns = np.nonzero(turns)
    middle = np.mean((x[1:], x[:-1]), axis=0)
    order = np.argsort(middle[columns])
    places = np.column_stack((middle[columns], middle[rows]))[order]
    return places, turns[rows, columns][order]


# %%
# The scan, one file a temperature, then the four numbers that say which points
# count.

scans = [cached_run(scan_cache_path(t), scan, t) for t in TEMPERATURES]
phase, z_step, jump, aliased, transmission = (
    np.array([found[name] for found in scans]) for name in FIELDS
)
unsolved = np.isnan(phase)
opaque = transmission < T_FLOOR
dark = ~opaque & ((jump >= MAX_JUMP) | (z_step >= MAX_Z_STEP))
coarse = ~opaque & ~dark & (aliased >= MAX_ALIASED)
valid = ~(unsolved | opaque | dark | coarse)
print(
    f"{valid.sum()} of {valid.size} points count; of the others, each counted once, "
    f"{unsolved.sum()} not solved by alkalichi, {opaque.sum()} opaque, "
    f"{dark.sum()} with a dark axis, {coarse.sum()} too coarse"
)
assert np.all(phase[valid] < 0), "a valid point focuses"

# %%
# At vanishing power the phase is Gouy's, for every waist.

gouy = cached_run(
    cache_path(
        "nonlinear_phase_front_gouy",
        (*CLEAR, NODES, *WAISTS, *NUMERICS),
        ALKALICHI_BUILD,
    ),
    gouy_check,
)["phase"]
print(f"largest vanishing-power phase minus Gouy: {np.abs(gouy).max():.1e} rad")
assert np.abs(gouy).max() < GOUY_TOL

# %%
# The front, and its points again on twice the nodes.

chosen = np.flatnonzero(valid)
assert chosen.size, "no point counts"
lead = chosen[front(-phase.ravel()[chosen], transmission.ravel()[chosen])]
points = points_at(lead)
refined = cached_run(
    cache_path(
        "nonlinear_phase_front_recheck",
        (RECHECK_NODES, *points.ravel(), *NUMERICS),
        ALKALICHI_BUILD,
    ),
    recheck,
    points,
)
print(
    "transmission  phase (rad)  temperature (C)  detuning (GHz)  waist (mm)  "
    "on twice the nodes"
)
for row, (waist, temperature, detuning) in enumerate(points):
    print(
        f"{transmission.ravel()[lead][row]:12.3g}  {phase.ravel()[lead][row]:11.2f}  "
        f"{temperature:15.0f}  {detuning / GHZ:14.2f}  {waist:10.2f}  "
        f"{refined['phase'][row]:18.2f}"
    )
moved = np.abs(refined["phase"] - phase.ravel()[lead]).max()
print(f"largest move on twice the nodes: {moved:.3f} rad")
assert moved < RECHECK_TOL
assert refined["z_step"].max() < MAX_Z_STEP, "a front point's phase folds"
assert refined["jump"].max() < MAX_JUMP, "a front point's axis goes dark"
assert refined["aliased"].max() < MAX_ALIASED, "a front point is too coarse"

# %%
# Every point that counts, by temperature, and the front in black.

fig, ax = plt.subplots(figsize=FRONT_FIGSIZE)
for n, temperature in enumerate(TEMPERATURES):
    ax.plot(
        transmission[n][valid[n]],
        -phase[n][valid[n]],
        linestyle="none",
        marker="o",
        label=f"{temperature:.0f} °C" if valid[n].any() else None,
    )
ax.plot(
    transmission.ravel()[lead][::-1],
    -phase.ravel()[lead][::-1],
    color="black",
    drawstyle="steps-pre",
    label="front",
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("transmission")
ax.set_ylabel("nonlinear phase, sign dropped (rad)")
ax.legend(loc="lower left", ncols=LEGEND_COLUMNS)

# %%
# The same phase with different absorption. For each phase of
# ``PROFILE_PHASES``, the points that count within ``PROFILE_BAND`` of it, a
# few of them taken evenly by rank of transmission: the power and the phase
# along the cell, on the scan's nodes.
#
# Near 100 rad, 3 to 5 GHz from the line, the phase flattens as the power
# falls: the first half of the cell gives 0.54 to 0.86 of the exit's phase,
# the most where the transmission is lowest (0.018). Near 2000 rad, under
# 1 GHz from the line, the phase grows evenly along the cell whatever the
# power does: the first half gives 0.50 to 0.52, for transmissions from 0.37
# down to 0.0012.

picks = []
for target in PROFILE_PHASES:
    near = chosen[np.abs(np.log(-phase.ravel()[chosen] / target)) < PROFILE_BAND]
    assert near.size > 1, f"no two points give {target:g} rad"
    picks.append(near[spread(transmission.ravel()[near], PROFILE_CURVES)])
picked = np.concatenate(picks)
drawn = points_at(picked)
along = cached_run(
    cache_path(
        "nonlinear_phase_front_profiles",
        (NODES, CURVE_POINTS, *drawn.ravel(), *NUMERICS),
        ALKALICHI_BUILD,
    ),
    profiles,
    drawn,
)
# the scan's own solves again: the curves end on its numbers
assert np.allclose(along["phase"][:, -1], phase.ravel()[picked], rtol=PROFILE_RTOL)
assert np.allclose(
    along["power"][:, -1], transmission.ravel()[picked], rtol=PROFILE_RTOL
)
assert np.all(np.diff(along["power"], axis=1) < 0), "a curve's power rises"
fig, axs = plt.subplots(
    len(PROFILE_PHASES),
    PROFILE_COLUMNS,
    figsize=PROFILES_FIGSIZE,
    sharex=True,
    layout="constrained",
)
groups = np.split(np.arange(picked.size), np.cumsum([p.size for p in picks])[:-1])
half = along["phase"][:, CURVE_POINTS // 2] / along["phase"][:, -1]
for target, group in zip(PROFILE_PHASES, groups, strict=True):
    print(
        f"about {target:g} rad: half the cell gives {half[group].min():.2f} to "
        f"{half[group].max():.2f} of the exit's phase"
    )
for (ax_power, ax_phase), target, group in zip(
    axs, PROFILE_PHASES, groups, strict=True
):
    for row in group:
        waist, temperature, detuning = drawn[row]
        ax_power.plot(CURVE_Z * CM, along["power"][row], marker="none")
        ax_phase.plot(
            CURVE_Z * CM,
            -along["phase"][row],
            marker="none",
            label=(
                f"{temperature:.0f} °C, {gigahertz(detuning)} GHz, {waist:g} mm: "
                f"T = {along['power'][row, -1]:.2g}"
            ),
        )
    ax_power.set_ylabel("power over the entrance's")
    ax_phase.set_ylabel("nonlinear phase, sign dropped (rad)")
    ax_phase.set_title(f"about {target:g} rad at the exit")
    ax_phase.legend(loc="lower right")
for ax in axs[-1]:
    ax.set_xlabel("position in the cell (cm)")
_figures.letter_panels(axs.flat)

# %%
# Over the temperature and the detuning, at the waist that gives the most phase:
# the phase, the transmission there, and that waist. The detunings are not
# evenly spaced: one column each.

merit = np.where(valid, -phase, -np.inf)
best = merit.argmax(axis=-1)[..., None]
none = ~valid.any(axis=-1)
fig, axs = plt.subplots(1, 3, figsize=MAPS_FIGSIZE, sharey=True, layout="constrained")
maps = (
    (
        -np.take_along_axis(phase, best, -1)[..., 0],
        "nonlinear phase, sign dropped (rad)",
        "log",
    ),
    (np.take_along_axis(transmission, best, -1)[..., 0], "transmission", "linear"),
    (np.take(WAISTS, best[..., 0]), "waist (mm)", "linear"),
)
columns = np.arange(len(DETUNINGS))
for ax, (values, label, norm) in zip(axs, maps, strict=True):
    mesh = ax.pcolormesh(
        columns,
        TEMPERATURES,
        np.ma.array(values, mask=none),
        shading="nearest",
        norm=norm,
    )
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set_xticks(columns, [gigahertz(detuning) for detuning in DETUNINGS], rotation=90)
    ax.set_xlabel("detuning (GHz)")
axs[0].set_ylabel("temperature (°C)")
_figures.letter_panels(axs)

plt.show()

# %%
# What the difference does to a beam. Two vapours give the same beam, 5 W on
# a waist of 1 mm, the same phase at the exit. At 150 C and -5 GHz the cell
# absorbs most of the power, and the phase comes early. At 100 C the cell is
# nearly clear and the phase comes evenly; the page finds the detuning there
# that gives the first vapour's phase, -1.71 GHz.

vapours = cached_run(
    cache_path(
        "nonlinear_phase_front_pair_vapours",
        (
            NODES, CURVE_POINTS, *PAIR_EARLY, PAIR_EVEN_TEMPERATURE,
            *PAIR_EVEN_BRACKET, PAIR_DETUNING_TOL, PAIR_WAIST, *NUMERICS,
        ),
        ALKALICHI_BUILD,
    ),
    pair_vapours,
)  # fmt: skip
exit_phase = vapours["numbers"][:, FIELDS.index("phase")]
assert abs(np.diff(exit_phase)[0]) < PAIR_PHASE_TOL, exit_phase
names = [f"{t:.0f} °C, {gigahertz(d)} GHz" for t, d in vapours["points"]]
fig, (ax_phase, ax_power) = plt.subplots(
    1, 2, figsize=CURVES_FIGSIZE, layout="constrained"
)
for name, phase_z, power_z in zip(
    names, vapours["phase"], vapours["power"], strict=True
):
    print(
        f"{name}: {phase_z[-1]:.1f} rad at the exit, "
        f"{phase_z[CURVE_POINTS // 2] / phase_z[-1]:.2f} of it from the first "
        f"half of the cell, T = {power_z[-1]:.2g}"
    )
    ax_phase.plot(
        CURVE_Z * CM, -phase_z, marker="none", label=f"{name}: T = {power_z[-1]:.2g}"
    )
    ax_power.plot(CURVE_Z * CM, power_z, marker="none")
ax_phase.set_ylabel("nonlinear phase, sign dropped (rad)")
ax_power.set_ylabel("power over the entrance's")
for ax in (ax_phase, ax_power):
    ax.set_xlabel("position in the cell (cm)")
ax_phase.legend()
_figures.letter_panels((ax_phase, ax_power))

plt.show()

# %%
# On that beam, a vortex and an antivortex 300 um apart at the entrance,
# through both vapours, on a plane grid of 768 pixels a side; the vapour is
# solved on every second pixel, inside the cell's wall. The plain beam runs
# first, and its phase at the centre must be the radial solve's. The panels
# show the 1.2 mm about the axis, each density on its own grey scale.
#
# The pair leaves the first vapour 910 um apart, and the second 450 um apart;
# it has moved 75 um aside in both, read to the 10 um pixel. The beam spreads
# early in the first vapour, where its phase comes early, and the cores go
# with it. The two vapours also differ in how far the atoms carry their
# response: 0.25 mm at 150 C, under the pair's separation, against 4.2 mm at
# 100 C, over the beam's waist.
#
# The slabs are 2 mm long. The first vapour was run once more with 0.5 mm, outside
# this page: its cores stay on the same pixels, its intensity moves by 4.5 % of the
# peak at most, 0.3 % at the exit, and the front's phases by 0.11 rad at most. That
# holds for a smooth beam without noise; with noise, a slab must be shorter
# (:doc:`/numerical_methods`). In the figure below, each vapour has two rows, the
# density above and the phase below.

pairs = [
    cached_run(
        cache_path(
            "nonlinear_phase_front_pair",
            (
                *point, PAIR_N, PAIR_WINDOW, PAIR_COARSEN, PAIR_SEPARATION,
                PAIR_CORE, *PAIR_CHARGES, *PAIR_Z, PAIR_VIEW, PAIR_WAIST,
                PAIR_RIM, *NUMERICS,
            ),
            ALKALICHI_BUILD,
        ),
        pair_run,
        *point,
    )
    for point in vapours["points"]
]  # fmt: skip
fig, axs = plt.subplots(
    PAIR_ROWS * len(pairs),
    len(PAIR_Z) + 1,
    figsize=PAIR_FIGSIZE,
    sharex=True,
    sharey=True,
    layout="constrained",
)
for row, (name, radial, found) in enumerate(zip(names, exit_phase, pairs, strict=True)):
    assert abs(found["plain_phase"] - radial) < PAIR_PHASE_TOL, (name, found)
    assert found["aliased"] < MAX_ALIASED, (name, found["aliased"])
    assert found["rim"] < PAIR_RIM_POWER, (name, found["rim"])
    places, charges = cores(found["fields"][-1], found["x"])
    assert sorted(charges) == sorted(PAIR_CHARGES), f"{name}: no pair at the exit"
    print(
        f"{name}: the atoms carry the response over "
        f"{found['transport_length'] * UM:.0f} um; at the exit the cores are "
        f"{np.ptp(places[:, 0]) * UM:.0f} um apart, {places[:, 1].mean() * UM:.0f} "
        f"um aside; the plain beam's phase is {found['plain_phase']:.2f} rad "
        f"(radial solve: {radial:.2f})"
    )
    side = found["x"] * MM
    extent = (side[0], side[-1], side[0], side[-1])
    for column, (z, field) in enumerate(
        zip((*PAIR_Z, L_CELL), found["fields"], strict=True)
    ):
        ax_density = axs[PAIR_ROWS * row, column]
        ax_density.imshow(
            np.abs(field) ** 2, cmap="gray", origin="lower", extent=extent
        )
        ax_density.set_title(f"{name.split(',')[0]}, z = {z * CM:.0f} cm")
        axs[PAIR_ROWS * row + 1, column].imshow(
            np.angle(field),
            cmap="twilight_shifted",
            origin="lower",
            extent=extent,
            vmin=-np.pi,
            vmax=np.pi,
        )
for ax in axs[-1]:
    ax.set_xlabel("x (mm)")
for ax in axs[:, 0]:
    ax.set_ylabel("y (mm)")
_figures.letter_panels(axs[:, 0])

plt.show()

# %%
# The phase is not the fluid's clock. A sound wave of the fluid travels at
# ``c_s``, in units of c: ``c_s**2`` is the change of the index for a relative
# change of the intensity, and the fluid evolves by ``tau``, the integral of
# ``k c_s**2`` along the cell. In a Kerr medium that is the nonlinear phase,
# ``z / z_NL``. This vapour differs twice. Its index saturates: once it hardly
# follows the intensity, the phase still grows and ``tau`` does not. And its
# atoms move: they average the intensity over the distance they carry their
# response, so a short wave mostly changes the index less than a uniform change.
#
# ``tau`` for both, a uniform change and waves of 200 um, ``c_s**2`` averaged
# over the beam's power (in a Kerr medium, half its value on the axis), in the
# ten vapours above and in the pair's two.
#
# Near 100 rad, ``tau`` reaches 15 to 46 for a uniform change and 2.6 to
# 9.9 for 200 um waves. Near 2000 rad, twenty times the phase gives 200 um
# waves only 1.4 to 15, and a uniform change -2.4 to 87. The least is at
# -0.25 GHz: there, over a range of intensities, more light raises the index
# instead of lowering it, ``c_s**2`` is negative and ``tau`` runs back.
# The pair's two vapours give the beam the same phase, but 200 um waves a
# ``tau`` of 9.9 in the first and 2.1 in the second, whose atoms carry their
# response over 4.2 mm.
#
# In four vapours, the three nearest to resonance and the pair's second, the
# short waves end ahead of the uniform change. There the light is strong
# enough that a uniform change hardly moves the index, and a short wave moves
# it more.

points = np.vstack((drawn, [(PAIR_WAIST, *point) for point in vapours["points"]]))
tau = cached_run(
    cache_path(
        "nonlinear_phase_front_fluid_time",
        (
            NODES, CURVE_POINTS, RIPPLE, RIPPLE_WAVELENGTH, RIPPLE_PERIODS, RIPPLE_N,
            SOUND_LEVELS, SOUND_FLOOR, *points.ravel(), *NUMERICS,
        ),
        ALKALICHI_BUILD,
    ),
    fluid_times,
    points,
)["tau"]  # fmt: skip
for (waist, temperature, detuning), both in zip(points, tau, strict=True):
    uniform, rippled = both[:, -1]
    early_uniform, early_rippled = both[:, CURVE_POINTS // 2] / both[:, -1]
    print(
        f"{temperature:.0f} C, {detuning / GHZ:.3g} GHz, {waist:g} mm: tau "
        f"{uniform:.3g} uniform, {rippled:.3g} at {RIPPLE_WAVELENGTH * UM:.0f} um; "
        f"half the cell gives {early_uniform:.2f} and {early_rippled:.2f}"
    )
fig, axs = plt.subplots(
    len(PROFILE_PHASES) + 1,
    2,
    figsize=TIMES_FIGSIZE,
    sharex=True,
    sharey="row",
    layout="constrained",
)
rows = [*groups, np.arange(len(points) - len(vapours["points"]), len(points))]
titles = [*(f"about {target:g} rad" for target in PROFILE_PHASES), "the pair's vapours"]
for pair_of_axes, group, title in zip(axs, rows, titles, strict=True):
    for row in group:
        waist, temperature, detuning = points[row]
        label = f"{temperature:.0f} °C, {gigahertz(detuning)} GHz, {waist:g} mm"
        for ax, curve in zip(pair_of_axes, tau[row], strict=True):
            ax.plot(CURVE_Z * CM, curve, marker="none", label=label)
    pair_of_axes[0].set_ylabel(r"fluid time $\tau$")
    pair_of_axes[1].legend(
        loc="center left", bbox_to_anchor=(1, 0.5), title=title, alignment="left"
    )
axs[0, 0].set_title("uniform change", loc="center")
axs[0, 1].set_title(f"waves of {RIPPLE_WAVELENGTH * UM:.0f} µm", loc="center")
for ax in axs[-1]:
    ax.set_xlabel("position in the cell (cm)")
_figures.letter_panels(axs.flat)

plt.show()
