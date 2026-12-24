"""The vapour and the two beams of the pages on a fluid held by a ring of light.

For ``trapped_fluid.py`` and the pages that launch into the same vapour.
"""

import functools
import importlib.metadata

import _fluid_time
import numpy as np
from _output import OUTPUT_DIR, VELOCITY_CHANGING_CROSS_SECTION, files_digest
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import default_transport, two_beam_medium
from alkalichi.pumping import build_pumping_table, build_two_beam_table
from NLSE import CNLSE
from scipy.constants import c, epsilon_0, zero_Celsius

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

FLUID_RANGE = (1e3, 8e6)  # W/m^2, the table's fluid intensities
RING_RANGE = (1e3, 1e7)  # W/m^2, the table's ring intensities
POINTS_PER_DECADE = 8  # table nodes a decade of intensity
VELOCITY_CLASSES = 33  # Doppler classes: 33, 65 and 129 agree to 4 digits; 0.9 GB

TO_INTENSITY = c * epsilon_0 / 2  # W/m^2 per (V/m)^2
TURN = 2 * np.pi  # rad

# alkalichi's commit as uv installed it: a repin redoes the runs.
ALKALICHI_BUILD = (
    importlib.metadata.distribution("alkalichi").read_text("direct_url.json") or ""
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
        wall (float): The wall's radius in m.

    Returns:
        Transport: alkalichi's transport.
    """
    # A wall, unlike math.inf: in a repeated window the atoms the ring pumped
    # come back.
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
    fluid = pattern / np.sqrt(1 + np.exp((r - RADIUS) / (EDGE * RADIUS)))
    ring = np.exp(-(((r - RING_RADIUS) / RING_HALF) ** RING_ORDER))
    beams = (at_power(fluid, POWER, pixel), at_power(ring, ring_power, pixel))
    return np.stack(beams).astype(np.complex64)


def run_context(*names):
    """Return what a page's runs depend on beyond their numbers, for their key.

    Args:
        *names (str): Files in ``examples/`` besides this one and
            ``_fluid_time.py``.

    Returns:
        bytes: alkalichi's build, then a digest of the files.
    """
    paths = [
        OUTPUT_DIR.parent / name
        for name in ("_held_fluid.py", "_fluid_time.py", *names)
    ]
    return ALKALICHI_BUILD + files_digest(paths)
