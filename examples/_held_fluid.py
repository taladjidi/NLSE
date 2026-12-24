"""The vapour and the two beams of the pages on a fluid held by a ring of light.

For ``trapped_fluid.py`` and the pages that launch into the same vapour, with
the grid, march and reads of those that repeat the window.
"""

import functools
import importlib.metadata
import math

import _fluid_time
import numpy as np
from _output import OUTPUT_DIR, VELOCITY_CHANGING_CROSS_SECTION, files_digest
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import default_transport, two_beam_medium
from alkalichi.pumping import build_pumping_table, build_two_beam_table
from NLSE import CNLSE, NonlocalChi, Splitting
from PhaseUtils.vortices import detect_vortices
from scipy.constants import c, epsilon_0, zero_Celsius
from scipy.integrate import cumulative_trapezoid
from scipy.special import expit

TEMPERATURE = 150 + zero_Celsius  # K, the cell's
FLUID_DETUNING = -2e9  # Hz from D2 F=2 -> F'=3
RING_DETUNING = -0.5e9  # Hz from D1 F=2 -> F'=2
L_CELL = 2.5e-2  # m, the cell

POWER = 5.0  # W, the fluid's, the laser's maximum
RADIUS = 1e-3  # m, the fluid's half-intensity radius
EDGE = 0.025  # the fluid's edge width over RADIUS
RING_POWER = 1.0  # W, fitted on the radius
RING_RADIUS = 1.33e-3  # m, the ring's crest, fitted on the radius
RING_HALF = 0.175e-3  # m, the ring's half width, fitted on the radius
RING_ORDER = 4  # of the ring field's super-Gaussian profile

FLUID_RANGE = (1e3, 3e7)  # W/m^2, the table's fluid intensities, past the noise's peaks
RING_RANGE = (1e3, 1e7)  # W/m^2, the table's ring intensities
POINTS_PER_DECADE = 8  # table nodes a decade of intensity
VELOCITY_CLASSES = 33  # Doppler classes: 33, 65 and 129 agree to 4 digits; 0.9 GB

TO_INTENSITY = c * epsilon_0 / 2  # W/m^2 per (V/m)^2
TURN = 2 * np.pi  # rad

# The grid of the pages that repeat the window (noise, vortices); the trap page
# has its own grid and wall.
WINDOW = 8e-3  # m, the transverse window, repeated: no wall
N_PTS = 2048  # points a side: 3.9 um a point, the healing length is 15 um
PIXEL = WINDOW / N_PTS  # m, the solver's periodic grid step
CENTRE = N_PTS // 2  # the grid's point on the axis, along each side
# m, one solve of the atoms: 0.5 mm slabs amplify 20 um waves from the noise
SLAB = 0.25e-3
SUBSTEP = (
    SLAB / 12
)  # m, a split step, under the solver's limit of 2.6e-5 m on this grid
STEP_END = SUBSTEP / 2  # m, a step this near a z has reached it
ATOMS_FACTOR = 4  # the atoms are solved on every ATOMS_FACTOR-th point
REACH = 0.8 * RADIUS  # m, g1 and the vortices are read within it
CORE = 15e-6  # m, the healing length
VORTEX_SMOOTHING = 2 * CORE  # m, half the side of the box detect_vortices averages over
VORTEX_FLOOR = 0.1  # of the mean intensity, the least a vortex's box holds
TWICE = 2  # the factor, the square and the halves of a side
PAIR = 2  # coordinates of a point, and vortices of a dipole

# The commits uv installed: a repin redoes the runs.
BUILDS = "".join(
    importlib.metadata.distribution(name).read_text("direct_url.json") or ""
    for name in ("alkalichi", "PhaseUtils")
).encode()


@functools.cache
def vapour():
    """Return the vapour's two-beam table.

    Returns:
        TwoBeamTable: alkalichi's table.
    """
    return build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        RING_DETUNING,
        fluid_range=FLUID_RANGE,
        defect_range=RING_RANGE,
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=VELOCITY_CLASSES,
    )


@functools.cache
def transport(wall):
    """Return the transport of the vapour's atoms inside a wall.

    Args:
        wall (float): The wall's radius in m; math.inf for none, in a repeated
            window.

    Returns:
        Transport: alkalichi's transport.
    """
    # math.inf repeats the window: the atoms the ring pumped come back.
    return default_transport(
        vapour(),
        wall,
        velocity_changing_cross_section=VELOCITY_CHANGING_CROSS_SECTION,
    )


def solver(window, points):
    """Return the coupled solver of the cell, on the grid of both beams.

    Args:
        window (float): The transverse window in m.
        points (int): Points a side of the grid.

    Returns:
        CNLSE: Fluid on the D2 line as the first component, ring on the D1
        line as the second; the medium is ``NonlocalChi``'s.
    """
    table = vapour()
    simu = CNLSE(
        alpha=0,
        power=1,
        window=window,
        n2=0,
        n12=0,
        V=None,
        L=L_CELL,
        NX=points,
        NY=points,
        wvl=table.wavelength["D2"],
    )
    simu.k2 = TURN / table.wavelength["D1"]
    return simu


@functools.cache
def medium(window, points, wall):
    """Return the two-beam vapour on the solver's plane, inside a wall.

    Args:
        window (float): The transverse window in m.
        points (int): Points a side of the grid.
        wall (float): The wall's radius in m.

    Returns:
        TwoBeamMedium: alkalichi's medium.
    """
    simu = solver(window, points)
    grid = plane_grid(simu.X, simu.Y, wall)
    return two_beam_medium(grid, vapour(), transport(wall))


@functools.cache
def clock():
    """Return the fluid's sound speed squared against its intensity.

    Returns:
        tuple: ``(levels, squares)`` as ``_fluid_time.sound_speeds`` returns them.
    """
    table = build_pumping_table(
        TEMPERATURE, FLUID_DETUNING, intensity_max=FLUID_RANGE[1]
    )
    return _fluid_time.sound_speeds(table, transport(CELL_RADIUS), FLUID_RANGE[1])


def at_power(shape, power, pixel):
    """Return a field of the given shape that carries the given power.

    Args:
        shape (ndarray): The field's shape on the grid, of nonzero power.
        power (float): The power in W.
        pixel (float): The grid step in m.

    Returns:
        ndarray: The field in V/m.
    """
    held = np.sum(np.abs(shape) ** 2) * pixel**2 * TO_INTENSITY
    return shape * np.sqrt(power / held)


def launch(r, ring_power, pixel, pattern=1.0):
    """Return the flat-top fluid and the hollow ring as they enter the cell.

    Args:
        r (ndarray): Distance of each grid point from the axis in m.
        ring_power (float): The ring's power in W.
        pixel (float): The grid step in m.
        pattern (ndarray): Multiplies the fluid's shape, complex, on the grid;
            1 by default.

    Returns:
        ndarray: Fluid and ring fields in V/m, complex64.
    """
    fluid = pattern * np.sqrt(expit((RADIUS - r) / (EDGE * RADIUS)))
    ring = np.exp(-(((r - RING_RADIUS) / RING_HALF) ** RING_ORDER))
    beams = (at_power(fluid, POWER, pixel), at_power(ring, ring_power, pixel))
    return np.stack(beams).astype(np.complex64)


def run_context(*names):
    """Return what a page's runs depend on beyond their numbers, for their key.

    Args:
        *names (str): Files in ``examples/`` besides this one and
            ``_fluid_time.py``.

    Returns:
        bytes: The builds of alkalichi and PhaseUtils, then a digest of the files.
    """
    paths = [
        OUTPUT_DIR.parent / name
        for name in ("_held_fluid.py", "_fluid_time.py", *names)
    ]
    return BUILDS + files_digest(paths)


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


def vortices(field):
    """Return the vortices of a field within REACH of the axis.

    Args:
        field (ndarray): The field on the grid, complex64.

    Returns:
        tuple: Positions ``(n, 2)`` in m and charges ``(n,)``.
    """
    found = detect_vortices(
        field,
        VORTEX_SMOOTHING,
        VORTEX_FLOOR,
        spacing=(PIXEL, PIXEL),
        origin=(-WINDOW / TWICE, -WINDOW / TWICE),
        periodic=True,
    )
    positions = np.reshape(found.positions, (-1, PAIR))
    near = np.hypot(*positions.T) < REACH
    return positions[near], np.asarray(found.charges)[near]


def wave_number():
    """Return the fluid's wave number.

    Returns:
        float: The wave number on the D2 line in rad/m.
    """
    return TURN / vapour().wavelength["D2"]


def wave_sound_squared(level):
    """Return c_s^2 / c^2 of the 200 um waves at intensities.

    Args:
        level (ndarray): The fluid's intensities in W/m^2.

    Returns:
        ndarray: The sound speeds squared in units of c^2.
    """
    levels, squares = clock()
    return np.interp(level, levels, squares[1])


def fluid_time(level, z):
    """Return the fluid's time ``tau = int k c_s^2 dz`` at each station.

    Args:
        level (ndarray): The fluid's intensity at each station in W/m^2.
        z (ndarray): The stations' positions in m.

    Returns:
        ndarray: tau at each station.
    """
    return wave_number() * cumulative_trapezoid(wave_sound_squared(level), z, initial=0)


def marched(pattern, callback, kept):
    """March the held fluid and its ring through the cell, in a repeated window.

    Args:
        pattern (ndarray): Multiplies the fluid's shape at the entrance, complex.
        callback (callable): ``callback(simu, A, z, i, kept)``, called on the
            entrance and after each step.
        kept (dict): The callback's; ``kept["r"]`` is set here, each grid
            point's distance from the axis in m.
    """
    simu = solver(WINDOW, N_PTS)
    kept["r"] = np.hypot(simu.XX, simu.YY)
    field = launch(kept["r"], RING_POWER, PIXEL, pattern)
    callback(simu, field, 0.0, 0, kept)
    NonlocalChi(
        medium(WINDOW, N_PTS, math.inf),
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
        callback=callback,
        callback_args=(kept,),
    )
