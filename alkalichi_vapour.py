"""
A rubidium vapour from alkalichi
================================

`alkalichi <https://github.com/taladjidi/alkalichi>`_ computes the
susceptibility of a hot rubidium vapour; NLSE propagates the beam through it.
The same beam crosses the same cell twice. Tier 1 is local: a chi(I) table,
``ChiTable``, applied at each pixel. Tier 2 carries the optically pumped atoms
across the beam: ``NonlocalChi`` has alkalichi solve chi(x, y) from the
whole intensity map once per slab of the cell, at the slab's middle. What
separates the two curves is that transport.

The cell is alkalichi's reference regime, an isotopically pure 87Rb vapour at
150 C, a 1 W beam of 2.23 mm waist, 2 GHz red of the F = 2 to F' = 3 D2 line
(`physical system
<https://github.com/taladjidi/alkalichi/blob/9752f48380d4b7aedffe66d15646204b8b035aaf/docs/explanation/physical-system.md>`_,
`tiers compared
<https://github.com/taladjidi/alkalichi/blob/9752f48380d4b7aedffe66d15646204b8b035aaf/docs/explanation/nonlocal.md>`_),
over the first 5 mm of it on 100 um pixels, as alkalichi's
`page on NLSE
<https://github.com/taladjidi/alkalichi/blob/9752f48380d4b7aedffe66d15646204b8b035aaf/docs/how-to/use-in-nlse.md>`_
runs it. alkalichi is not on PyPI: ``uv sync --group alkalichi`` installs it.

Both tiers saturate the absorption alike, about 0.7 of the power getting
through. The phase shows the transport: tier 2's index change is deeper on
axis and reaches past the beam, where tier 1's fades with the intensity. The
first figure shows the output over the whole window, the second its cut
along y = 0.
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from alkalichi.table import build_chi_table, table_intensities
from NLSE import NLSE, ChiTable, NonlocalChi
from NLSE.solvers.nlse import INTENSITY_PER_FIELD_SQUARED, M2_PER_CM2

matplotlib.style.use(_figures.STYLE)

TEMPERATURE = 423.15  # K, 150 C: alkalichi's reference regime (physical system)
DETUNING = -2.0e9  # Hz from F = 2 to F' = 3 of the 87Rb D2 line (same source)
WAIST = 2.23e-3  # m, 1/e^2 intensity radius (same source)
POWER = 1.0  # W, the beam of alkalichi's tier comparison (tiers compared)
LENGTH = 5e-3  # m of vapour, as alkalichi's page on NLSE runs it
SLAB_LENGTH = 1e-3  # m: chi(x, y) is solved again every mm (page on NLSE)
WINDOW = 12.8e-3  # m, side of the window (page on NLSE)
N = 128  # pixels a side: 100 um pixels (page on NLSE)
MM = 1e3  # mm per m, for the axes
FIGSIZE = (_figures.WIDE_COLUMN, 2.4)  # inches: two panels side by side
MAPS_FIGSIZE = (_figures.WIDE_COLUMN, 4.4)  # inches: a row of maps per tier
PANELS = 2  # a row: intensity, then phase


def solver(wavelength):
    """Return a solver with no medium of its own, at the vapour's wavelength in m."""
    return NLSE(
        alpha=0,
        power=POWER,
        window=WINDOW,
        n2=0,
        V=None,
        L=LENGTH,
        NX=N,
        NY=N,
        wvl=wavelength,
    )


def gaussian(simu):
    """Return the input beam on the solver's grid; out_field scales it to POWER."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)


def tier_one():
    """Propagate through the local chi(I) table.

    Returns:
        tuple: The solver, the output field on the host, in V/m, and chi(0).
    """
    vapour = build_chi_table(TEMPERATURE, WAIST, DETUNING)
    nodes = table_intensities(
        vapour.intensity_min, vapour.intensity_max, vapour.n_points
    )
    simu = solver(vapour.wavelength)
    simu.chi = ChiTable.from_arrays(
        nodes, vapour.chi, vapour.chi_zero, wavelength=vapour.wavelength
    )
    out = simu.out_field(gaussian(simu), LENGTH, verbose=False)
    # Past its last node the table is held constant, with a warning only.
    assert simu.chi_max_intensity <= vapour.intensity_max, simu.chi_max_intensity
    return simu, out, vapour.chi_zero


def tier_two():
    """Propagate through the nonlocal chi(x, y), solved once a slab at its middle.

    Returns:
        tuple: The solver, the output field on the host, in V/m, and chi(0).
    """
    pumping = build_pumping_table(TEMPERATURE, DETUNING)
    simu = solver(pumping.wavelength)
    grid = plane_grid(simu.X, simu.Y, CELL_RADIUS)
    medium = nonlocal_medium(grid, pumping, default_transport(pumping, CELL_RADIUS))
    slabs = NonlocalChi(medium, slab_length=SLAB_LENGTH)
    out = slabs.out_field(simu, gaussian(simu), LENGTH, verbose=False)
    return simu, out, medium.chi_zero


def transmission(simu, field, chi_zero):
    """Return the power transmitted, checked between Beer's law and 1.

    A saturable vapour absorbs less than its weak-beam limit, the intensity
    decaying as ``exp(-k Im chi(0) z)``, and cannot gain power.

    Args:
        simu (NLSE): The solver of the run.
        field (np.ndarray): The output field, in V/m.
        chi_zero (complex): The vapour's linear susceptibility.

    Returns:
        float: Output power over POWER.
    """
    pixel = simu.delta_X * simu.delta_Y
    power = INTENSITY_PER_FIELD_SQUARED * np.sum(np.abs(field) ** 2) * pixel
    beer = np.exp(-simu.k * chi_zero.imag * LENGTH)
    assert beer < power / POWER < 1, (beer, power / POWER)
    return power / POWER


def plot_maps(runs):
    """Plot each tier's output intensity and phase over the window.

    Args:
        runs (dict): Label to (solver, output field in V/m, chi(0)).
    """
    intensities = {
        label: M2_PER_CM2 * INTENSITY_PER_FIELD_SQUARED * np.abs(field) ** 2
        for label, (_, field, _) in runs.items()
    }
    top = max(i.max() for i in intensities.values())  # one scale for both tiers
    fig, axes = plt.subplots(
        len(runs), PANELS, figsize=MAPS_FIGSIZE, layout="constrained", squeeze=False
    )
    for (ax_i, ax_phi), (label, (simu, field, _)) in zip(
        axes, runs.items(), strict=True
    ):
        extent = MM * np.array([simu.X[0], simu.X[-1], simu.Y[0], simu.Y[-1]])
        shown = ax_i.imshow(
            intensities[label], extent=extent, origin="lower", vmin=0, vmax=top
        )
        fig.colorbar(shown, ax=ax_i, label=r"Intensity (W/cm$^2$)")
        shown = ax_phi.imshow(
            np.angle(field), extent=extent, origin="lower", cmap="twilight_shifted"
        )
        fig.colorbar(shown, ax=ax_phi, label="Phase (rad)")
        ax_i.set(xlabel="x (mm)", ylabel="y (mm)", title=f"Intensity, {label}")
        ax_phi.set(xlabel="x (mm)", ylabel="y (mm)", title=f"Phase, {label}")
    _figures.letter_panels(axes[:, 0])


def plot_cuts(runs):
    """Plot each tier's output intensity and unwrapped phase along y = 0.

    Args:
        runs (dict): Label to (solver, output field in V/m, chi(0)).
    """
    _, (ax_i, ax_phi) = plt.subplots(1, PANELS, figsize=FIGSIZE, layout="constrained")
    for label, (simu, field, _) in runs.items():
        cut = field[np.argmin(np.abs(simu.Y))]
        x = simu.X * MM
        intensity = M2_PER_CM2 * INTENSITY_PER_FIELD_SQUARED * np.abs(cut) ** 2
        ax_i.plot(x, intensity, label=label)
        ax_phi.plot(x, np.unwrap(np.angle(cut)), label=label)
    ax_i.set(
        xlabel="x (mm)", ylabel=r"Intensity (W/cm$^2$)", title="Intensity at y = 0"
    )
    ax_phi.set(xlabel="x (mm)", ylabel="Phase (rad)", title="Phase at y = 0")
    ax_phi.legend()
    _figures.letter_panels((ax_i, ax_phi))


def main():
    """Run both tiers, print what each transmits, plot the output maps and cuts."""
    runs = {"tier 1, local": tier_one(), "tier 2, transport": tier_two()}
    for label, (simu, field, chi_zero) in runs.items():
        kept = transmission(simu, field, chi_zero)
        print(f"{label}: {kept:.3f} of the power out")
    plot_maps(runs)
    plot_cuts(runs)
    plt.show()


if __name__ == "__main__":
    main()
