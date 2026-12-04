"""
Two coupled components
======================

``CNLSE`` propagates two fields that see each other's intensity: here a wide
fluid of light and a narrow impurity beam on the other rubidium line, at rest,
with the measured numbers of
`Baker-Rasooli et al. <https://arxiv.org/abs/2512.09028>`_.

The impurity digs a hole in the fluid (cross coupling ``n12``) and focuses
itself (``n22``), so it leaves the cell about as narrow as it entered, where a
passive Gaussian would have diffracted to several times its waist. Both beams
share one saturation intensity: one medium, one denominator, which is what
bounds the impurity's self-focusing. :doc:`vortex_shedding` sets the same pair
in motion.
"""

import matplotlib.pyplot as plt
import numpy as np
from NLSE import CNLSE
from scipy.constants import c, epsilon_0

# The two beams and the medium, as in examples/vortex_shedding.py (measured).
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

N_PTS = 2048  # grid points a side
WINDOW = 4 * WAIST  # grid width in m
ZOOM = 0.6e-3  # half width of the maps in m
TO_W_CM2 = c * epsilon_0 / 2 * 1e-4  # |E|^2 in V^2/m^2 to an intensity in W/cm^2
WAIST2_PER_MOMENT = 2  # w^2 / <r^2> of an intensity exp(-2 r^2 / w^2)


def gaussian_width(rho, r2):
    """Return the waist of the Gaussian beam with this intensity's second moment.

    Args:
        rho: Intensity on the grid.
        r2: Squared distance to the axis on the same grid, in m^2.

    Returns:
        float: The 1/e^2 intensity radius in m.
    """
    return float(np.sqrt(WAIST2_PER_MOMENT * (rho * r2).sum() / rho.sum()))


simu = CNLSE(
    alpha=ALPHA,
    power=POWER,
    window=WINDOW,
    n2=N2,
    n12=N12,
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
simu.n22 = N22
simu.k2 = 2 * np.pi / WVL2

R2 = simu.XX**2 + simu.YY**2
E_IN = np.array([np.exp(-R2 / WAIST**2), np.exp(-R2 / WAIST2**2)]).astype(np.complex64)
E_OUT = simu.to_numpy(simu.out_field(E_IN, L_CELL, plot=False))
FLUID, IMPURITY = np.abs(E_OUT) ** 2 * TO_W_CM2

# %%
# The impurity against free diffraction, the closed form a beam with no medium
# follows: ``w(L) = w0 sqrt(1 + (L / z_R)^2)`` with ``z_R = pi w0^2 / lambda``.

RAYLEIGH = np.pi * WAIST2**2 / WVL2
FREE_WIDTH = WAIST2 * np.sqrt(1 + (L_CELL / RAYLEIGH) ** 2)
NEAR = R2 < ZOOM**2  # the impurity's neighbourhood, clear of the grid's noise
EXIT_WIDTH = gaussian_width(IMPURITY * NEAR, R2)
print(
    f"impurity waist: {WAIST2 * 1e6:.0f} um in, {EXIT_WIDTH * 1e6:.0f} um out, "
    f"{FREE_WIDTH * 1e6:.0f} um by free diffraction "
    f"({L_CELL / RAYLEIGH:.1f} Rayleigh ranges)"
)

# %%
# The exit plane around the impurity, and a cut through its centre.

EXTENT = [
    simu.X.min() * 1e3,
    simu.X.max() * 1e3,
    simu.Y.min() * 1e3,
    simu.Y.max() * 1e3,
]
fig, (ax_fluid, ax_impurity, ax_cut) = plt.subplots(
    1, 3, figsize=(13, 3.8), layout="constrained"
)
for ax, intensity, title, cmap in (
    (ax_fluid, FLUID, "Fluid", "viridis"),
    (ax_impurity, IMPURITY, "Impurity", "inferno"),
):
    im = ax.imshow(intensity, extent=EXTENT, origin="lower", cmap=cmap)
    ax.set_xlim(-ZOOM * 1e3, ZOOM * 1e3)
    ax.set_ylim(-ZOOM * 1e3, ZOOM * 1e3)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=r"Intensity (W/cm$^2$)")

ROW = N_PTS // 2
X_MM = simu.X * 1e3
ax_cut.plot(X_MM, FLUID[ROW], label="fluid")
ax_cut.set_xlim(-ZOOM * 1e3, ZOOM * 1e3)
ax_cut.set_xlabel("x (mm)")
ax_cut.set_ylabel(r"Fluid intensity (W/cm$^2$)")
ax_cut.set_ylim(bottom=0)
ax_twin = ax_cut.twinx()
ax_twin.plot(X_MM, IMPURITY[ROW], color="C1", label="impurity")
ax_twin.set_ylabel(r"Impurity intensity (W/cm$^2$)")
ax_twin.set_ylim(bottom=0)
ax_cut.set_title("Cut at y = 0")
fig.legend(loc="outside lower center", ncols=2)
plt.show()
