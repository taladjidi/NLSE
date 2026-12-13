"""A medium given by its susceptibility chi(I), tabulated on log-spaced intensities.

A model of the medium -- a thermal vapour, say -- computes the total chi at
each intensity once; the solver then steps each pixel through
``dI/dz = -k Im chi(I) I`` and ``dphi/dz = k/2 Re chi(I)`` (``NLSE.chi``). This
module turns the table into what the kernels read: the uniform ``Re chi(0)``,
a phase common to the whole beam, subtracted; the nodes resampled to a chosen
density; and the rules off the table, linear in I down to ``chi(0)`` below the
first node and held at the last node above it.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import exprel

# Nodes per decade of intensity the table is resampled to. At -2 GHz from the
# Rb87 D2 line at 150 C, 512 (PCHIP, read linearly) is 2.8e-4 rad of phase
# off the model's 1024 over a 0.2 m cell, under the pi/5000 target; 64 gives
# 1.8e-2 (the alkalichi table chi_map_rb87_d2_150C, measured).
DEFAULT_POINTS_PER_DECADE = 512

# Nodes a table needs at least: a line between two.
MIN_NODES = 2

# Relative spread of ln I steps a table may have and still read as log-spaced
# (dimensionless): float64 round-off on a logspace, with margin.
LOG_SPACING_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ChiTable:
    """The susceptibility of a medium against intensity, as the solver reads it.

    One table, or one per simulation of a batch: the leading axes of ``chi``
    are then the field's leading axes.

    Attributes:
        ln_intensity_min (float): ln of the first node's intensity, I in W/m^2.
        ln_step (float): ln I from one node to the next.
        chi (np.ndarray): ``chi - Re chi(0)`` at each node, complex128, of
            shape ``(*batch, points)``.
        chi_zero (np.ndarray): ``i Im chi(0)``, the absorption the line below
            the first node ends on, complex128, of shape ``batch``.
        wavelength (float or None): Wavelength in m the table was computed at,
            which the solver's must match; None to skip that check.
        chi_em (np.ndarray or None): ``Im chi_em`` at each node, float64, of
            ``chi``'s shape: the part of the medium's response that emits
            (``LossNoise``), 0 at zero intensity and linear in I to the first
            node below it. None for none: pure loss noise.
    """

    ln_intensity_min: float
    ln_step: float
    chi: np.ndarray
    chi_zero: np.ndarray
    wavelength: float | None = None
    chi_em: np.ndarray | None = None

    @classmethod
    def from_arrays(
        cls,
        intensity: np.ndarray,
        chi: np.ndarray,
        chi_zero: complex | np.ndarray,
        wavelength: float | None = None,
        points_per_decade: int = DEFAULT_POINTS_PER_DECADE,
        *,
        chi_em: np.ndarray | None = None,
    ) -> "ChiTable":
        """Build a table from a model's output, resampled to ``points_per_decade``.

        Args:
            intensity (np.ndarray): Log-spaced intensities in W/m^2, increasing.
            chi (np.ndarray): Total chi at each, of shape ``(*batch, len(intensity))``.
            chi_zero (complex or np.ndarray): chi at zero intensity, of shape
                ``batch``.
            wavelength (float or None): Wavelength in m the table holds for.
            points_per_decade (int): Node density the table is resampled to, by
                PCHIP in ln I on Re and Im chi apart: it keeps the nodes it
                shares and does not overshoot them, so no gain appears.
            chi_em (np.ndarray or None): ``Im chi_em`` at each intensity, real,
                of chi's shape, resampled as Im chi; None for none.

        Returns:
            ChiTable: The table, ``Re chi(0)`` subtracted.

        Raises:
            ValueError: If the intensities are not positive, finite, increasing
                and log-spaced, if the shapes disagree, if a value is not
                finite, if Im chi is negative anywhere (gain), or if chi_em is
                not chi's shape, not finite, or negative anywhere.
        """
        intensity = np.asarray(intensity, dtype=np.float64)
        chi = np.asarray(chi, dtype=np.complex128)
        chi_zero = np.asarray(chi_zero, dtype=np.complex128)
        _check_intensities(intensity)
        _check_values(intensity, chi, chi_zero, points_per_decade)
        ln_intensity = np.log(intensity)
        nodes = _nodes(ln_intensity, points_per_decade)
        resampled = _resample(ln_intensity, chi, nodes)
        _check_absorbs(chi, chi_zero)
        _check_absorbs(resampled, chi_zero)
        if chi_em is None:
            emission = None
        else:
            chi_em = np.asarray(chi_em, dtype=np.float64)
            _check_emission(chi_em, chi.shape)
            emission = _resample(ln_intensity, chi_em, nodes).real
            _check_emission(emission, resampled.shape)
        return cls(
            ln_intensity_min=float(nodes[0]),
            ln_step=float(nodes[1] - nodes[0]),
            chi=resampled - chi_zero.real[..., None],
            chi_zero=1j * chi_zero.imag,
            wavelength=wavelength,
            chi_em=emission,
        )

    @classmethod
    def from_npz(
        cls, path: str | Path, points_per_decade: int = DEFAULT_POINTS_PER_DECADE
    ) -> "ChiTable":
        """Read the table a model wrote: ``intensity``, ``chi``, ``chi_zero``, ``wavelength``.

        And ``chi_em``, ``Im chi_em`` at each intensity, if the file holds it.

        The alkalichi Rb87 tables hold 780.2412096861554 nm, the vacuum
        wavelength of the D2 line's centroid (D. A. Steck, "Rubidium 87 D Line
        Data", Table 3, https://steck.us/alkalidata/rubidium87numbers.pdf):
        the solver is built with ``wvl=table.wavelength``.

        Args:
            path (str or Path): The ``.npz`` file.
            points_per_decade (int): As in ``from_arrays``.

        Returns:
            ChiTable: The table.
        """
        with np.load(path, allow_pickle=False) as data:
            return cls.from_arrays(
                data["intensity"],
                data["chi"],
                data["chi_zero"],
                wavelength=float(data["wavelength"]),
                points_per_decade=points_per_decade,
                chi_em=data["chi_em"] if "chi_em" in data.files else None,
            )

    @property
    def intensity_max(self) -> float:
        """Return the last node's intensity in W/m^2, past which chi is held."""
        return math.exp(self.ln_intensity_min + self.ln_step * (self.chi.shape[-1] - 1))

    def susceptibility(self, intensity: np.ndarray) -> np.ndarray:
        """Return ``chi - Re chi(0)`` at each intensity, by the kernels' rules.

        Linear in ln I between nodes, the last node above them, and linear in I
        from ``chi(0)`` to the first node below it. The reference the kernels
        are tested against and what the step-size limits read.

        Args:
            intensity (np.ndarray): Intensities in W/m^2, of shape
                ``(*batch, *grid)`` for a batched table, any shape for one table.

        Returns:
            np.ndarray: complex128, of the intensities' shape.
        """
        intensity = np.asarray(intensity, dtype=np.float64)
        points = self.chi.shape[-1]
        grid_axes = intensity.ndim - (self.chi.ndim - 1)
        table = np.reshape(self.chi, (*self.chi.shape[:-1], *(1,) * grid_axes, points))
        with np.errstate(divide="ignore"):
            u = (np.log(intensity) - self.ln_intensity_min) / self.ln_step
        # NaN reads node 0 here and stays NaN through frac.
        node = np.clip(np.nan_to_num(np.floor(u)), 0, points - 2).astype(np.intp)
        frac = np.clip(u - node, 0.0, 1.0)
        low = np.take_along_axis(table, node[..., None], axis=-1)[..., 0]
        high = np.take_along_axis(table, node[..., None] + 1, axis=-1)[..., 0]
        inside = low + frac * (high - low)
        first = table[..., 0]
        zero = np.reshape(self.chi_zero, (*self.chi_zero.shape, *(1,) * grid_axes))
        below = first + (1 - intensity / math.exp(self.ln_intensity_min)) * (
            zero - first
        )
        return np.where(u < 0, below, inside)

    def largest_phase(self, intensity_peak: np.ndarray) -> np.ndarray:
        """Return the largest ``|Re chi|`` (``Re chi(0)`` subtracted) up to a peak.

        Over every intensity from 0 to ``intensity_peak``: the fastest phase
        the table turns a field of that peak at, for the step-size limits.

        Args:
            intensity_peak (np.ndarray): Each simulation's peak intensity in
                W/m^2, of shape ``batch`` for a batched table.

        Returns:
            np.ndarray: float64, of the peaks' shape broadcast with ``batch``.
        """
        peak = np.asarray(intensity_peak, dtype=np.float64)
        points = self.chi.shape[-1]
        running = np.maximum.accumulate(np.abs(self.chi.real), axis=-1)
        with np.errstate(divide="ignore"):
            u = (np.log(peak) - self.ln_intensity_min) / self.ln_step
        # Under the first node (u < 0, ln 0 included) no node is passed: -1.
        node = np.clip(np.nan_to_num(np.floor(u), nan=-1.0), -1, points - 1)
        shape = np.broadcast_shapes(node.shape, running.shape[:-1])
        node = np.broadcast_to(node.astype(np.intp), shape)
        running = np.broadcast_to(running, (*shape, points))
        passed = np.take_along_axis(running, np.maximum(node, 0)[..., None], axis=-1)
        passed = np.where(node >= 0, passed[..., 0], 0.0)
        return np.maximum(passed, np.abs(self.susceptibility(peak).real))

    @property
    def largest_absorption(self) -> np.ndarray:
        """Return each table's largest ``Im chi``, over its nodes and ``chi(0)``."""
        return np.maximum(np.max(self.chi.imag, axis=-1), self.chi_zero.imag)

    @property
    def largest_slope(self) -> np.ndarray:
        """Return each table's largest ``|d chi / d ln I|``, the line below included.

        Below the first node chi is linear in I, so its slope in ln I peaks at
        that node: ``|chi[0] - chi(0)|``.
        """
        between = np.max(np.abs(np.diff(self.chi, axis=-1)), axis=-1) / self.ln_step
        return np.maximum(between, np.abs(self.chi[..., 0] - self.chi_zero))

    def kernel_arguments(self, k_half: float, norm_constant: float) -> tuple:
        """Return what ``kernels.chi_medium`` takes after the step: the table at k/2.

        Args:
            k_half (float): Half the wavenumber, 1/m.
            norm_constant (float): ``I / |A|^2``, ``c epsilon_0 / 2``.

        Returns:
            tuple: ``(table, below, offset, step)``: k/2 chi at the nodes;
                ``k/2 (chi(0) - chi[0])``, the line's rise below the first node;
                the node coordinate of ``|A|^2 = 1``; and ``ln_step``.
        """
        table = k_half * self.chi
        below = k_half * (self.chi_zero - self.chi[..., 0])
        offset = (math.log(norm_constant) - self.ln_intensity_min) / self.ln_step
        return table, below, offset, self.ln_step

    def noise_arguments(self, k: float, dz: float, norm_constant: float) -> tuple:
        """Return what ``kernels.chi_noise_scales`` takes: the noise's variance.

        ``loss_noise_variance`` at each node and at zero intensity, where
        ``Im chi_em`` is 0, in units of sigma^2; the device reads it at each
        pixel's intensity by ``kernel_arguments``' rules.

        Args:
            k (float): The wavenumber, 1/m: ``a = k Im chi``.
            dz (float): The step in m, >= 0.
            norm_constant (float): ``I / |A|^2``, ``c epsilon_0 / 2``.

        Returns:
            tuple: ``(table, below, offset, step)``: the variance at the nodes,
                float64 ``(*batch, points)``; its zero-intensity value less the
                first node's, of shape ``batch``; the node coordinate of
                ``|A|^2 = 1``; and ``ln_step``.
        """
        emission = 0.0 if self.chi_em is None else k * self.chi_em
        table = loss_noise_variance(k * self.chi.imag, emission, dz)
        zero = loss_noise_variance(k * self.chi_zero.imag, 0.0, dz)
        offset = (math.log(norm_constant) - self.ln_intensity_min) / self.ln_step
        return table, zero - table[..., 0], offset, self.ln_step


def loss_noise_variance(absorption: Any, emission: Any, dz: float) -> np.ndarray:
    """Return the Langevin noise a step of loss and emission adds, per quadrature.

    ``(a_em + a/2) dz exprel(-a dz)`` in units of sigma^2 (half a photon per
    mode): ``(n + 1/2) (1 - exp(-a dz))`` photons with ``n = a_em / a``, the
    Wigner noise of a beam splitter of transmission ``exp(-a dz)`` onto a bath
    of n photons. Finite at ``a = 0`` (``a_em dz``) and for gain, ``a < 0``.

    Args:
        absorption (Any): Net absorption ``a = k Im chi`` in 1/m, float64.
        emission (Any): Emission ``a_em = k Im chi_em`` in 1/m, >= 0.
        dz (float): The step in m, >= 0.

    Returns:
        np.ndarray: float64, of the inputs' broadcast shape.

    Raises:
        ValueError: If a_em < 0, a + a_em < 0 (more gain than emission), or
            dz < 0 or a value is not finite.
    """
    a = np.asarray(absorption, dtype=np.float64)
    a_em = np.asarray(emission, dtype=np.float64)
    if not (np.isfinite(dz) and dz >= 0) or not (
        np.all(np.isfinite(a)) and np.all(np.isfinite(a_em))
    ):
        raise ValueError(f"loss noise needs finite values and dz >= 0, not dz={dz}")
    elif np.any(a_em < 0) or np.any(a + a_em < 0):
        raise ValueError(
            "loss noise needs a_em >= 0 and a + a_em >= 0: an emission rate is "
            "not negative, and gain is emission net of absorption"
        )
    else:
        return (a_em + a / 2) * dz * exprel(-a * dz)


def _resample(
    ln_intensity: np.ndarray, chi: np.ndarray, nodes: np.ndarray
) -> np.ndarray:
    """Return chi at ``nodes`` by PCHIP in ln I, Re and Im apart (PCHIP is real).

    Args:
        ln_intensity (np.ndarray): The model's ln I, increasing.
        chi (np.ndarray): chi at each, of shape ``(*batch, len(ln_intensity))``.
        nodes (np.ndarray): The ln I to read it at.

    Returns:
        np.ndarray: complex128, of shape ``(*batch, len(nodes))``.
    """
    # A subnormal slope overflows scipy's harmonic mean to inf: its node slope
    # is then 0, the limit it tends to.
    with np.errstate(over="ignore"):
        real = PchipInterpolator(ln_intensity, chi.real, axis=-1)(nodes)
        imag = PchipInterpolator(ln_intensity, chi.imag, axis=-1)(nodes)
    return real + 1j * imag


def _check_absorbs(chi: np.ndarray, chi_zero: np.ndarray) -> None:
    """Refuse a table with gain.

    Args:
        chi (np.ndarray): chi at the nodes.
        chi_zero (np.ndarray): chi at zero intensity.

    Raises:
        ValueError: If Im chi is negative anywhere.
    """
    if np.any(chi.imag < 0) or np.any(chi_zero.imag < 0):
        raise ValueError(
            "Im chi < 0 (gain) in the table: a vapour absorbs at every "
            "intensity, so this is an error in the model that wrote it"
        )
    else:
        pass  # the table absorbs everywhere


def _check_emission(chi_em: np.ndarray, shape: tuple) -> None:
    """Refuse an emission table: ``Im chi_em`` is a rate, finite and >= 0.

    Args:
        chi_em (np.ndarray): Im chi_em at the model's intensities or the nodes.
        shape (tuple): The shape of chi there.

    Raises:
        ValueError: If chi_em is not of that shape, not finite, or negative.
    """
    if chi_em.shape != shape:
        raise ValueError(f"chi_em is {chi_em.shape}, not chi's {shape}")
    elif not np.all(np.isfinite(chi_em)):
        raise ValueError("chi_em must be finite")
    elif np.any(chi_em < 0):
        raise ValueError("Im chi_em < 0: an emission rate is not negative")
    else:
        pass  # the table emits, or not, everywhere


def _check_values(
    intensity: np.ndarray,
    chi: np.ndarray,
    chi_zero: np.ndarray,
    points_per_decade: int,
) -> None:
    """Refuse chi values, or a density, a table cannot be built from.

    Args:
        intensity (np.ndarray): The model's intensities in W/m^2.
        chi (np.ndarray): chi at each, ``(*batch, len(intensity))``.
        chi_zero (np.ndarray): chi at zero intensity, of shape ``batch``.
        points_per_decade (int): The density asked for.

    Raises:
        ValueError: If the shapes disagree, a value is not finite, or the
            density is below 1.
    """
    if chi.shape[-1:] != intensity.shape or chi_zero.shape != chi.shape[:-1]:
        raise ValueError(
            f"chi {chi.shape} and chi_zero {chi_zero.shape} do not match "
            f"{intensity.size} intensities: chi is (*batch, {intensity.size}) "
            "and chi_zero batch-shaped"
        )
    elif not (np.all(np.isfinite(chi)) and np.all(np.isfinite(chi_zero))):
        raise ValueError("chi and chi_zero must be finite")
    elif points_per_decade < 1:
        raise ValueError(f"points_per_decade must be >= 1, not {points_per_decade}")
    else:
        pass  # the values resample


def _nodes(ln_intensity: np.ndarray, points_per_decade: int) -> np.ndarray:
    """Return the resampled nodes' ln I, spanning the model's at that density.

    Args:
        ln_intensity (np.ndarray): The model's ln I, I in W/m^2, increasing.
        points_per_decade (int): Nodes per decade of intensity.

    Returns:
        np.ndarray: At least MIN_NODES equally spaced ln I.
    """
    span = ln_intensity[-1] - ln_intensity[0]
    points = round(span / math.log(10) * points_per_decade) + 1
    return np.linspace(ln_intensity[0], ln_intensity[-1], max(points, MIN_NODES))


def _check_intensities(intensity: np.ndarray) -> None:
    """Refuse intensities a log-spaced table cannot be read on.

    Args:
        intensity (np.ndarray): The model's intensities in W/m^2.

    Raises:
        ValueError: If they are not one axis of at least two positive, finite,
            increasing, log-spaced values.
    """
    if intensity.ndim != 1 or intensity.size < MIN_NODES:
        raise ValueError(
            f"intensity must be 1-D with >= {MIN_NODES} values, not {intensity.shape}"
        )
    elif not (np.all(np.isfinite(intensity)) and np.all(intensity > 0)):
        raise ValueError("intensity must be positive and finite")
    else:
        steps = np.diff(np.log(intensity))
        if not (
            np.all(steps > 0) and np.ptp(steps) <= LOG_SPACING_TOLERANCE * steps.mean()
        ):
            raise ValueError("intensity must increase in equal steps of ln I")
        else:
            pass  # log-spaced
