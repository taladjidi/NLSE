"""The fluid's sound speed in the vapour, from the change of its index.

For ``nonlinear_phase_front.py``, ``trapped_fluid.py`` and
``prethermal_fluid.py``.
"""

import dataclasses
import math

import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import chi_map, nonlocal_medium

RIPPLE = 1e-2  # of the intensity: the change the sound speed is read from
RIPPLE_WAVELENGTH = 200e-6  # m, a short wave of the fluid
RIPPLE_PERIODS = 4  # wavelengths on the plane it is read on
RIPPLE_N = 64  # pixels a side of that plane
SOUND_LEVELS = 48  # intensities the sound speed is read at, evenly on their log
SOUND_FLOOR = 10.0  # W/m^2: below, its square is taken linear in the intensity
TURN = 2 * np.pi  # rad
CHI_TO_INDEX = 0.5  # n - 1 = chi / 2
SIDES = 2  # the change is read up and down
RIPPLE_CENTRE = RIPPLE_N // 2  # the plane's centre pixel


def sound_speed_squared(medium, intensity, pattern, weight=1.0):
    """Return the fluid's sound speed squared, in units of c^2, for one pattern.

    It is minus the change of the index for a relative change of the intensity:
    I dn/dI, with n - 1 = chi / 2, read on the pattern itself. The weight says
    where on the plane it is read: in a beam, the sound speed where the weight is.
    In a Kerr medium, chi = -2 abs(n2) I, it is abs(n2) I.

    Args:
        medium (NonlocalMedium): The vapour on a periodic plane with no wall.
        intensity (float or ndarray): The intensity the pattern is added to, in
            W/m^2, a number or a map on the medium's plane.
        pattern (array): The relative change along x, between -1 and 1.
        weight (float or ndarray): The weight of each point of the plane in the
            read, a map; 1 by default.
    """
    more, less = (
        np.asarray(
            chi_map(
                medium,
                np.ones((pattern.size, 1)) * intensity * (1 + change * pattern),
                method="native",
            )[0]
        ).real
        for change in (RIPPLE, -RIPPLE)
    )
    answer = np.mean(weight * (more - less) * pattern) / np.mean(
        weight * np.ones((pattern.size, 1)) * pattern**2
    )
    return -answer * CHI_TO_INDEX / (SIDES * RIPPLE)


def sound_speeds(table, transport, top):
    """Return c_s^2 / c^2 up to an intensity, uniform and at RIPPLE_WAVELENGTH.

    Args:
        table (PumpingTable): The vapour's pumping table.
        transport (Transport): Its atoms' transport; the wall is taken away.
        top (float): The highest intensity read, in W/m^2.

    Returns:
        tuple: ``(levels, squares)``: the intensities in W/m^2, zero then
        SOUND_LEVELS from SOUND_FLOOR to ``top``, and ``(2, levels.size)``
        squares, zero first: row 0 a uniform change, row 1 the wave.
    """
    x = (np.arange(RIPPLE_N) - RIPPLE_CENTRE) * (
        RIPPLE_PERIODS * RIPPLE_WAVELENGTH / RIPPLE_N
    )
    medium = nonlocal_medium(
        plane_grid(x, x, math.inf),
        table,
        dataclasses.replace(transport, cell_radius=math.inf),
    )
    levels = np.geomspace(SOUND_FLOOR, top, SOUND_LEVELS)
    squares = [
        [0.0, *(sound_speed_squared(medium, level, pattern) for level in levels)]
        for pattern in (np.ones(RIPPLE_N), np.cos(TURN * x / RIPPLE_WAVELENGTH))
    ]
    return np.array([0.0, *levels]), np.array(squares)
