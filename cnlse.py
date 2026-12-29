"""
Two coupled components
======================

``CNLSE`` propagates two fields that see each other's intensity: here a wide
fluid of light and a narrow impurity beam on the other rubidium line, at rest,
after `Baker-Rasooli et al. <https://arxiv.org/abs/2512.09028>`_, in a 10 cm
cell. The medium is a saturable Kerr one: a nonlinear index and a saturation
intensity. The impurity's self-focusing ``n22`` is the one side fluorescence
gives on this cell. :doc:`vortex_shedding` sets such a pair in motion, in a
model of the vapour itself.

The impurity digs a hole in the fluid (cross coupling ``n12``) and focuses
itself (``n22``): 94 % of the power it leaves the cell with is still within
two input waists, where free diffraction leaves 38 %. Both beams share one
saturation intensity: one medium, one denominator. ``n21`` follows ``n12``.
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from NLSE import CNLSE
from scipy.constants import c, epsilon_0

matplotlib.style.use(_figures.STYLE)

# The two beams and the medium; a 10 cm cell.
POWER = 4.5  # fluid power in W
WAIST = 1.7e-3  # fluid waist in m
POWER2 = 100e-3  # impurity power in W
WAIST2 = 80e-6  # impurity waist in m
WVL2 = 795e-9  # impurity wavelength in m (the fluid keeps the default 780 nm)
N2 = -6e-10  # fluid nonlinear index in m^2/W
N12 = N2  # cross coupling in m^2/W: one medium
N22 = 5e-11  # impurity self-focusing in m^2/W
I_SAT = 60e4  # saturation intensity in W/m^2, shared by both beams
ALPHA = 11.0  # small-signal loss of both beams in 1/m
L_CELL = 10e-2  # cell length in m

# 3.3 um a point. The impurity focuses to a half-maximum radius of 8 um, and at
# 6.6 um a point the dark rings it sheds in the fluid break up along the grid's axes.
N_PTS = 2048  # grid points a side
WINDOW = 4 * WAIST  # grid width in m
ZOOM = 0.6e-3  # half width of the maps in m
CORE_WAISTS = 2  # radius of the impurity's core, in input waists
WIDTH_TOLERANCE = 1e-3  # relative; the medium-off run reads 1.6e-7 (MLX, 2026-12-04)
MM_PER_M = 1e3
UM_PER_M = 1e6
CM2_PER_M2 = 1e4
TO_W_CM2 = c * epsilon_0 / 2 / CM2_PER_M2  # |E|^2 in V^2/m^2 to W/cm^2
# w^2 / <r^2> of an intensity exp(-2 r^2 / w^2), and that exponent's 2
WAIST2_PER_MOMENT = 2


def gaussian_width(rho, r2):
    """Return the waist of the Gaussian beam with this intensity's second moment.

    Args:
        rho: Intensity on the grid.
        r2: Squared distance to the axis on the same grid, in m^2.

    Returns:
        float: The 1/e^2 intensity radius in m.
    """
    return float(np.sqrt(WAIST2_PER_MOMENT * (rho * r2).sum() / rho.sum()))


def exit_intensities(n2, n12, n22, alpha):
    """Propagate the two beams through the cell.

    Args:
        n2: Fluid nonlinear index in m^2/W.
        n12: Cross coupling in m^2/W.
        n22: Impurity nonlinear index in m^2/W.
        alpha: Small-signal loss of both beams in 1/m.

    Returns:
        tuple: The solver, and the fluid's and the impurity's exit intensity
        in W/cm^2 as one array of two maps.
    """
    simu = CNLSE(
        alpha=alpha,
        power=POWER,
        window=WINDOW,
        n2=n2,
        n12=n12,
        V=None,
        L=L_CELL,
        NX=N_PTS,
        NY=N_PTS,
        Isat=I_SAT,
        omega=None,
    )
    # The second component's own parameters. Left alone they take the first's:
    # power2 would be 4.5 W in an 80 um beam. I_sat2 stays at Isat, shared.
    simu.power2 = POWER2
    simu.n22 = n22
    simu.k2 = 2 * np.pi / WVL2
    r2 = simu.XX**2 + simu.YY**2
    e_in = np.array([np.exp(-r2 / WAIST**2), np.exp(-r2 / WAIST2**2)])
    e_out = simu.out_field(e_in.astype(np.complex64), L_CELL, plot=False)
    return simu, np.abs(simu.to_numpy(e_out)) ** 2 * TO_W_CM2


simu, (FLUID, IMPURITY) = exit_intensities(N2, N12, N22, ALPHA)
# The same cell with the medium switched off: the limit with a closed form.
_, (_, FREE) = exit_intensities(0.0, 0.0, 0.0, 0.0)
R2 = simu.XX**2 + simu.YY**2

# %%
# With the medium off the impurity is a Gaussian beam in free space, whose
# waist has a closed form: ``w(L) = w0 sqrt(1 + (L / z_R)^2)`` with
# ``z_R = pi w0^2 / lambda``. The run has to land on it. With the medium on,
# what is compared is the share of the exit power still within two input
# waists, ``1 - exp(-2 r^2 / w(L)^2)`` for the free beam.

RAYLEIGH = np.pi * WAIST2**2 / WVL2
FREE_WIDTH = WAIST2 * np.sqrt(1 + (L_CELL / RAYLEIGH) ** 2)
FREE_RUN_WIDTH = gaussian_width(FREE, R2)
assert abs(FREE_RUN_WIDTH / FREE_WIDTH - 1) < WIDTH_TOLERANCE, (
    f"free diffraction off the closed form: {FREE_RUN_WIDTH:.3e} m "
    f"against {FREE_WIDTH:.3e} m"
)
CORE_RADIUS = CORE_WAISTS * WAIST2
CORE = R2 < CORE_RADIUS**2
FREE_SHARE = 1 - np.exp(-WAIST2_PER_MOMENT * (CORE_RADIUS / FREE_WIDTH) ** 2)
PEAK_IN = WAIST2_PER_MOMENT * POWER2 / (np.pi * WAIST2**2) / CM2_PER_M2
print(
    f"medium off: {FREE_RUN_WIDTH * UM_PER_M:.1f} um out, "
    f"{FREE_WIDTH * UM_PER_M:.1f} um in closed form "
    f"({L_CELL / RAYLEIGH:.1f} Rayleigh ranges)"
)
print(
    f"exit power within {CORE_WAISTS} input waists: "
    f"{IMPURITY[CORE].sum() / IMPURITY.sum():.0%} with the medium, "
    f"{FREE[CORE].sum() / FREE.sum():.0%} without "
    f"({FREE_SHARE:.0%} in closed form)"
)
print(
    f"impurity peak in W/cm2: {PEAK_IN:.0f} in, {IMPURITY.max():.0f} out, "
    f"{FREE.max():.0f} without the medium"
)

# %%
# The exit plane around the impurity, and a cut through its centre with the
# medium-off run beside it.

EXTENT = [
    simu.X.min() * MM_PER_M,
    simu.X.max() * MM_PER_M,
    simu.Y.min() * MM_PER_M,
    simu.Y.max() * MM_PER_M,
]
fig, (ax_fluid, ax_impurity, ax_cut) = plt.subplots(
    1, 3, figsize=(_figures.TWO_COLUMNS, 2.2), layout="constrained"
)
for ax, intensity, title, cmap in (
    (ax_fluid, FLUID, "Fluid", "viridis"),
    (ax_impurity, IMPURITY, "Impurity", "inferno"),
):
    im = ax.imshow(intensity, extent=EXTENT, origin="lower", cmap=cmap)
    ax.set_xlim(-ZOOM * MM_PER_M, ZOOM * MM_PER_M)
    ax.set_ylim(-ZOOM * MM_PER_M, ZOOM * MM_PER_M)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=r"Intensity (W/cm$^2$)")

ROW = N_PTS // 2
X_MM = simu.X * MM_PER_M
ax_cut.plot(X_MM, FLUID[ROW], label="fluid (left axis)")
ax_cut.set_xlim(-ZOOM * MM_PER_M, ZOOM * MM_PER_M)
ax_cut.set_xlabel("x (mm)")
ax_cut.set_ylabel(r"Fluid intensity (W/cm$^2$)")
ax_cut.set_ylim(bottom=0)
ax_twin = ax_cut.twinx()
ax_twin.plot(X_MM, IMPURITY[ROW], color="C1", label="impurity (right axis)")
ax_twin.plot(
    X_MM, FREE[ROW], color="C1", ls="--", label="impurity, medium off (right axis)"
)
ax_twin.set_ylabel(r"Impurity intensity (W/cm$^2$)")
ax_twin.set_ylim(bottom=0)
ax_cut.set_title("Cut at y = 0")
fig.legend(loc="outside lower center", ncols=3)
_figures.letter_panels((ax_fluid, ax_impurity, ax_cut))
plt.show()
