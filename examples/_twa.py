"""The truncated Wigner approximation of the two cosmological-particle pages.

What ``cosmological_particle_creation.py`` and
``cosmological_particle_creation_vapour.py`` share: the vacuum drawn on the
grid, the structure factor of a batch, its shell averages and their errors,
the lossless closed form, and the solver. Each page passes its own constants.
"""

import numpy as np
from NLSE import NLSE
from scipy.constants import c, epsilon_0


def field_amplitude(intensity):
    """Return the field in V/m of an intensity in W/m^2."""
    return np.sqrt(2 * intensity / (c * epsilon_0))


def vacuum_sigma(photons_per_intensity, cell_area):
    """Return the field, V/m, of half a photon in each mode of the grid.

    Half a photon in each plane wave of the grid is, cell by cell, complex
    white noise holding 1 / (2 dA) photons per m^2, dA the cell's area.

    Args:
        photons_per_intensity (float): Photons per m^2 per W/m^2: the
            duration the field stands for over the photon energy, s/J.
        cell_area (float): Area of a grid cell, m^2.

    Returns:
        float: The noise's standard deviation, V/m.
    """
    return field_amplitude(1 / (2 * cell_area * photons_per_intensity))


def vacuum_shots(intensity, sigma, shape, seed):
    """Return the realisations: a plane wave plus half a photon per mode.

    Each realisation draws from its own generator, spawned from the seed, so a
    realisation is the same whatever the size of the batch.

    Args:
        intensity (float): The plane wave's intensity, W/m^2.
        sigma (float): Half a photon a mode, V/m, from vacuum_sigma.
        shape (tuple): (realisations, points, points).
        seed (int): Seed of the batch.

    Returns:
        np.ndarray: The fields in V/m, of that shape, complex64.
    """
    count, *grid = shape
    generators = np.random.default_rng(seed).spawn(count)
    noise = np.stack([rng.standard_normal((2, *grid)) for rng in generators], axis=1)
    shots = field_amplitude(intensity) + sigma * (noise[0] + 1j * noise[1]) / np.sqrt(2)
    return shots.astype(np.complex64)


def structure_factor(fields, photons_per_intensity, cell_area):
    """Return S(k) on the grid, averaged over the batch: |dN(k)|^2 / N.

    Args:
        fields (np.ndarray): The realisations in V/m, batch on the first axis.
        photons_per_intensity (float): As in vacuum_sigma, s/J.
        cell_area (float): Area of a grid cell, m^2.

    Returns:
        np.ndarray: S for each wavevector, numpy's FFT order.
    """
    photons = np.abs(fields) ** 2 * (c * epsilon_0 / 2)
    photons = photons * photons_per_intensity * cell_area  # photons in each cell
    spectrum = np.abs(np.fft.fft2(photons)) ** 2
    return np.mean(spectrum / photons.sum(axis=(-2, -1), keepdims=True), axis=0)


def bogoliubov_structure_factor(k, tau, k0, delta_n, length):
    """Return the Bogoliubov S(k) a time tau after the exit of a lossless cell.

    Args:
        k (np.ndarray): Wavenumbers in 1/m.
        tau (float): Effective time after the exit face in s.
        k0 (float): Wavenumber of the light, 1/m.
        delta_n (float): |dn| in the cell, uniform.
        length (float): The cell's length, m.

    Returns:
        np.ndarray: S(k), 1 for a coherent beam that never met the medium.
    """
    free = k**2 / (2 * k0)  # rad/m
    inside = np.sqrt(free**2 + k**2 * delta_n)  # rad/m
    # sin(Omega L) / Omega, written so that k = 0 needs no limit
    sin_over = length * np.sinc(inside * length / np.pi)
    cos_l = np.cos(inside * length)
    cos_t, sin_t = np.cos(free * c * tau), np.sin(free * c * tau)
    # Omega / eps = (eps + 2 k0 |dn|) / Omega, the second form finite at k = 0
    density = cos_t * cos_l - sin_t * (free + 2 * k0 * delta_n) * sin_over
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
    squares = np.bincount(
        shells.ravel(), weights=predicted.ravel() ** 2, minlength=count
    )[:count]
    return np.sqrt(2 * squares / members) / modes


def make_solver(n2, wavelength, *, power, window, points, length):
    """Return a lossless solver on a square grid, without potential.

    Args:
        n2 (float): Nonlinear index, m^2/W; 0 for free space or a chi medium.
        wavelength (float): m.
        power (float): W, what normalize=True would fix: the pages never do.
        window (float): Side of the grid, m.
        points (int): Points per side.
        length (float): The cell's length, m.

    Returns:
        NLSE: The solver.
    """
    return NLSE(
        alpha=0,
        power=power,
        window=window,
        n2=n2,
        V=None,
        L=length,
        NX=points,
        NY=points,
        wvl=wavelength,
    )


def spectra_after_the_cell(free_space, fields, taus, photons_per_intensity, cell_area):
    """Return S(k) at each of taus, propagating the fields on through free space.

    Args:
        free_space (NLSE): A solver with no nonlinearity, on the cell's grid.
        fields (np.ndarray): The realisations at the exit face, in V/m.
        taus (np.ndarray): Times after the exit face, s, the first 0.
        photons_per_intensity (float): As in vacuum_sigma, s/J.
        cell_area (float): Area of a grid cell, m^2.

    Returns:
        list[np.ndarray]: S(k) on the grid at each of taus.
    """
    spectra = [structure_factor(fields, photons_per_intensity, cell_area)]
    for step in np.diff(taus) * c:
        fields = free_space.to_numpy(
            free_space.out_field(fields, step, normalize=False, verbose=False)
        )
        spectra.append(structure_factor(fields, photons_per_intensity, cell_area))
    return spectra
