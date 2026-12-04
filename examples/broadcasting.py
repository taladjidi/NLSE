r"""
Many simulations at once
========================

A batched parameter turns one run into a sweep, without a Python loop over
simulations. Here ``n2`` holds ten values, from -1.6e-9 to -1e-10 m²/W, and
one ``out_field`` call sends the same Gaussian beam through all ten media. The
weak end and the 2.23 mm waist are those of the hot rubidium vapour of
`Baker-Rasooli et al. <https://arxiv.org/abs/2501.08383>`_.

The cell is short against the beam's Rayleigh length, so the beam has no room
to diffract: the ten output intensities agree to about a percent (printed
below), and the sweep shows in the phase. Each point of the beam picks up the
nonlinear phase :math:`\phi = k_0 n_2 \int_0^L I\,s\,\mathrm{d}z`, with
:math:`s = 1/(1 + I/I_{sat})`, while the saturable loss
:math:`\mathrm{d}I/\mathrm{d}z = -\alpha I s` drains it. Dividing one by the
other, :math:`\mathrm{d}\phi/\mathrm{d}I = -k_0 n_2/\alpha`, so on the axis

.. math::

   \phi(0) = \frac{k_0 n_2}{\alpha}\,(I_0 - I_L),\qquad
   I_L = I_{sat}\,W\!\left(\frac{I_0}{I_{sat}}
   e^{I_0/I_{sat} - \alpha L}\right),

with :math:`W` the Lambert function: linear in :math:`n_2`, which the second
figure checks member by member.
"""

import matplotlib.pyplot as plt
import numpy as np
from NLSE import NLSE
from scipy.special import lambertw

# %%
# The sweep and the medium. Only ``n2`` is batched: one value per member, on
# axes of length 1 over the grid.

N_MEMBERS = 10
N2 = np.linspace(-1.6e-9, -1e-10, N_MEMBERS).reshape(N_MEMBERS, 1, 1)  # m^2/W
SHOWN = (0, 3, 6, 9)  # members drawn as images
WVL = 780e-9  # wavelength in m, the rubidium D2 line
POWER = 1.05  # beam power in W
WAIST = 2.23e-3  # 1/e^2 intensity radius in m, as in Baker-Rasooli et al.
I_SAT = 1e5  # saturation intensity in W/m^2 (10 W/cm^2), illustrative
ALPHA = 20  # small-signal intensity loss in 1/m, illustrative
L_CELL = 2e-2  # cell length in m
WINDOW = 4 * WAIST  # transverse window in m
N_PTS = 256  # grid points per side

K0 = 2 * np.pi / WVL
I0 = 2 * POWER / (np.pi * WAIST**2)  # peak intensity of the Gaussian in W/m^2
Z_R = np.pi * WAIST**2 / WVL  # Rayleigh length in m
EXTENT_MM = np.array([-WINDOW, WINDOW, -WINDOW, WINDOW]) / 2 * 1e3


def on_axis_intensity_out(i_0, i_sat, alpha, length):
    """Return the on-axis intensity after a thin saturable absorber.

    Solves ``dI/dz = -alpha I / (1 + I/i_sat)`` from ``i_0`` over ``length``.

    Args:
        i_0 (float): Input intensity in W/m^2.
        i_sat (float): Saturation intensity in W/m^2.
        alpha (float): Small-signal intensity loss in 1/m.
        length (float): Medium length in m.

    Returns:
        float: Output intensity in W/m^2.
    """
    ratio = i_0 / i_sat
    return i_sat * lambertw(ratio * np.exp(ratio - alpha * length)).real


def thin_medium_phase(n2, i_0, i_sat, alpha, length):
    """Return the on-axis nonlinear phase of a thin saturable Kerr medium.

    Args:
        n2 (np.ndarray): Nonlinear index in m^2/W.
        i_0 (float): Input intensity in W/m^2.
        i_sat (float): Saturation intensity in W/m^2.
        alpha (float): Small-signal intensity loss in 1/m, nonzero.
        length (float): Medium length in m.

    Returns:
        np.ndarray: Phase in rad, ``k0 n2 (i_0 - I_L) / alpha``.
    """
    i_out = on_axis_intensity_out(i_0, i_sat, alpha, length)
    return K0 * n2 * (i_0 - i_out) / alpha


def on_axis_phase(field):
    """Return each member's phase at the centre of the grid.

    The input is real, so the phase is absolute. It is unwrapped across the
    batch from the weakest member, the last, which stays within pi of zero
    and of its neighbour.

    Args:
        field (np.ndarray): Output fields, members along the first axis.

    Returns:
        np.ndarray: Phase in rad, one per member.
    """
    centre = field[:, field.shape[-2] // 2, field.shape[-1] // 2]
    return np.unwrap(np.angle(centre[::-1]))[::-1]


simu = NLSE(
    alpha=ALPHA,
    power=POWER,
    window=WINDOW,
    n2=N2,
    V=None,
    L=L_CELL,
    NX=N_PTS,
    NY=N_PTS,
    Isat=I_SAT,
    wvl=WVL,
)
beam = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
E_in = np.broadcast_to(beam, (N_MEMBERS, N_PTS, N_PTS)).copy()
E_out = simu.to_numpy(simu.out_field(E_in, L_CELL, verbose=False))

intensity = np.abs(E_out) ** 2
spread = np.max(np.abs(intensity - intensity[-1])) / np.max(intensity[-1])
print(
    f"Rayleigh length {Z_R:.0f} m against a {L_CELL * 1e2:.0f} cm cell: "
    f"the ten output intensities differ by {spread:.1%} at most"
)

n2 = N2[:, 0, 0]
measured = on_axis_phase(E_out)
predicted = thin_medium_phase(n2, I0, I_SAT, ALPHA, L_CELL)
deviation = np.max(np.abs(measured / predicted - 1))
print(f"on-axis phase within {deviation:.2%} of the thin-medium formula")

# %%
# The phase of four of the ten outputs, with its value on the axis. Each turn
# of the colour wheel is :math:`2\pi`.

fig, axes = plt.subplots(1, len(SHOWN), figsize=(13, 3.6), layout="constrained")
for ax, member in zip(axes, SHOWN, strict=True):
    image = ax.imshow(
        np.angle(E_out[member]),
        extent=EXTENT_MM,
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax.set_title(
        rf"$n_2$ = {n2[member]:.2e} m$^2$/W, $\phi(0)$ = {measured[member]:.1f} rad",
        fontsize=9,
    )
    ax.set_xlabel("x (mm)")
axes[0].set_ylabel("y (mm)")
colorbar = fig.colorbar(image, ax=axes, label="Phase (rad)", ticks=[-np.pi, 0, np.pi])
colorbar.set_ticklabels([r"$-\pi$", "0", r"$\pi$"])
fig.suptitle(f"Ten simulations from one batched run, {L_CELL * 1e2:.0f} cm cell")

# %%
# The on-axis phase of all ten against the closed form above.

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.plot(n2 * 1e9, predicted, color="k", label="thin medium, closed form")
ax.plot(n2 * 1e9, measured, "o", label="one batched run")
ax.set_xlabel(r"$n_2$ (10$^{-9}$ m$^2$/W)")
ax.set_ylabel("On-axis phase (rad)")
ax.legend()
plt.show()
