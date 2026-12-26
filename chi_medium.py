"""
A medium given by its susceptibility
====================================

A model of the medium writes chi(I) to an ``.npz``; ``ChiTable.from_npz`` reads
it and ``NLSE.chi`` propagates through it, in place of ``n2``, ``alpha`` and
``Isat``. Here the model is a two-level atom off resonance, saturable in both
its index and its absorption.
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import output_path
from NLSE import NLSE, ChiTable
from NLSE.solvers.nlse import INTENSITY_PER_FIELD_SQUARED, M2_PER_CM2

matplotlib.style.use(_figures.STYLE)

WAVELENGTH = 780e-9  # m
ALPHA_0 = 200.0  # resonant absorption, 1/m
DETUNING = -1.0  # in half linewidths
ISAT = 3e3  # resonant saturation intensity, W/m^2
# The model's intensities, W/m^2, at 64 points a decade; the table resamples.
INTENSITY = np.logspace(-2, 7, 9 * 64 + 1)
POWER = 0.05  # W
WAIST = 1e-3  # m
LENGTH = 1e-2  # m
N = 256


def two_level_chi(intensity):
    """Return a two-level atom's susceptibility at these intensities in W/m^2."""
    amplitude = ALPHA_0 * WAVELENGTH / (2 * np.pi)
    return amplitude * (1j - DETUNING) / (1 + DETUNING**2 + intensity / ISAT)


def main():
    path = output_path("two_level_chi.npz")
    np.savez(
        path,
        intensity=INTENSITY,
        chi=two_level_chi(INTENSITY),
        chi_zero=two_level_chi(0.0),
        wavelength=WAVELENGTH,
    )
    table = ChiTable.from_npz(path)
    simu = NLSE(
        alpha=0,
        power=POWER,
        window=4 * WAIST,
        n2=0,
        V=None,
        L=LENGTH,
        NX=N,
        NY=N,
        wvl=WAVELENGTH,
    )
    simu.chi = table
    E_in = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    E_out = simu.to_numpy(simu.out_field(E_in, LENGTH, verbose=False))
    print(f"brightest intensity read: {simu.chi_max_intensity:.3g} W/m^2")
    extent = np.array([simu.X[0], simu.X[-1], simu.Y[0], simu.Y[-1]]) * 1e3
    fig, axes = plt.subplots(
        1, 2, figsize=(_figures.WIDE_COLUMN, 2.4), layout="constrained"
    )
    for ax, data, title, scale in zip(
        axes,
        (
            INTENSITY_PER_FIELD_SQUARED * M2_PER_CM2 * np.abs(E_out) ** 2,
            np.angle(E_out),
        ),
        ("Intensity (W/cm$^2$)", "Phase (rad)"),
        ({}, {"cmap": "twilight_shifted"}),
        strict=True,
    ):
        image = ax.imshow(data, extent=extent, origin="lower", **scale)
        ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)")
        fig.colorbar(image, ax=ax)
    _figures.letter_panels(axes)
    plt.show()


if __name__ == "__main__":
    main()
