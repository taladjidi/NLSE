r"""
Counter-streaming beams at rising velocity
==========================================

One Gaussian beam, its lower half tilted by :math:`+k_p` along :math:`x` and
its upper half by :math:`-k_p`: two halves of one fluid of light that stream
past each other at :math:`\pm v`, :math:`v = k_p/k_0`, with a shear layer
along :math:`y = 0`. The medium is a lossy, saturable, defocusing vapour with
a weak attractive well at the centre. Twenty-one simulations, one batched
run: :math:`k_p` goes from 0 to twice the :math:`2\pi \times 5\ \mathrm{mm^{-1}}`
of the problem in Figure 2 of the NLSE paper, which is the middle frame. Each
frame is the exit plane of one of them, at 20 cm.

**The layer is a row of vortices, and its density is fixed.** A superfluid
can only carry a jump of velocity across a line as a row of quantized
vortices, :math:`\Delta v/\kappa` of them per unit length, :math:`\kappa` the
quantum of circulation (`Feynman 1955
<https://doi.org/10.1016/S0079-6417(08)60077-3>`_). For light,
:math:`\Delta v = 2k_p/k_0` and :math:`\kappa = 2\pi/k_0`, so the row holds
:math:`k_p/\pi` vortices per unit length, one every :math:`\pi/k_p`: where
the phase jump :math:`2k_p x` across the layer passes through :math:`\pi`.
They all turn the same way, so none can annihilate. What is counted below is
the net charge in a 2 mm square at the exit, the phase's winding along its
border. The input already carries Feynman's number as that winding, and it
changes only when a vortex crosses the border: it stays up to
:math:`v/c_s = 0.89`.

**What the sweep shows.** With no velocity nothing shears: the beam spreads
and its phase is the rings of that expansion. Then a few vortices; then a
row of them, evenly spaced, whose middle has turned anticlockwise about the
centre, the sense in which the shear and every vortex in it turn, while the
two halves walk off by :math:`\pm vL`. The spacing :math:`\pi/k_p` is
:math:`\pi/M` input healing lengths :math:`\xi = 1/k_0 c_s`, :math:`M = v/c_s`;
as :math:`M` nears 1 the cores, which have swollen as the beam lost power,
touch, and the middle of the row becomes one dark band that cuts the beam in
two. From there on the square holds more charge than the row was seeded with:
vortices have crossed into it, as they do when a vortex row rolls up, which
`Baggaley and Parker <https://arxiv.org/abs/1803.00277>`_ follow in an atomic
condensate.

The Mach number is against the sound speed at the input peak, :math:`c_s^2
= I\,\partial\Delta n/\partial I` for the saturable :math:`\Delta n = n_2
I/(1+I/I_{sat})`. The last figures are that Figure 2 of the `NLSE paper
<https://doi.org/10.21105/joss.06607>`_ and the middle frame drawn the same
way, by the solver's ``plot_field``.
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from NLSE import NLSE
from scipy.constants import c, epsilon_0

matplotlib.style.use(_figures.STYLE)

# The problem benchmarks/work_precision.py (--problem turbulence) and
# docs/optimization-log.md measure, and the paper's Figure 2 shows.
N_PTS = 1024  # grid points per side
WINDOW = 8e-3  # transverse window in m
POWER = 1.05  # power of each simulation in W
WAIST = 2e-3  # beam waist in m
N2 = -1.6e-9  # nonlinear index in m^2/W: defocusing, a repulsive fluid
I_SAT = 10e4  # saturation intensity in W/m^2
ALPHA = 20  # small-signal intensity loss in 1/m; it saturates as the index does
L_CELL = 20e-2  # propagation length in m
WVL = 780e-9  # wavelength in m, the solver's default
# V is twice the index change (NLSE.set_medium), so this is an index bump of
# 5e-5 at the centre: a well that draws the light in.
DEFECT_V = 1e-4
DEFECT_WAIST = 1e-3  # waist of the well in m

# The sweep: transverse wavevectors in tenths of the original problem's, from
# 0 to twice it, so that member KP_STEPS is that problem exactly.
KP_REF = 2 * np.pi * 5e3  # rad/m
KP_STEPS = 10
KP = KP_REF * (np.arange(2 * KP_STEPS + 1) / KP_STEPS)
REF = KP_STEPS

BOX_HALF = 1e-3  # half-side of the square the vortices are counted in, in m
VIEW_HALF = 2.5e-3  # half-side of the animated view, in m
W_CM2_PER_W_M2 = 1e-4
MM_PER_M = 1e3
UM_PER_M = 1e6
FRAME_INTERVAL = 600  # ms per simulation
K0 = 2 * np.pi / WVL  # rad/m


def sound_speed(intensity):
    """Return the sound speed of the fluid of light at this intensity.

    ``c_s^2 = I dDn/dI`` for ``Dn = n2 I / (1 + I/Isat)``: an
    angle, in rad.

    Args:
        intensity (float): Intensity in W/m^2.

    Returns:
        float: The sound speed, in rad.
    """
    return np.sqrt(abs(N2) * intensity / (1 + intensity / I_SAT) ** 2)


# A stream tilted by kp moves at v = kp / k0.
I_PEAK = 2 * POWER / (np.pi * WAIST**2)  # input peak in W/m^2
C_S = sound_speed(I_PEAK)
XI = 1 / (K0 * C_S)  # healing length at the input peak, in m
MACH = KP / (K0 * C_S)
print(f"input peak: c_s = {C_S:.2e} rad, healing length {XI * UM_PER_M:.1f} um")
print(f"v/c_s of each stream: 0 to {MACH[-1]:.2f}, {MACH[REF]:.2f} in the middle")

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
simu.V = DEFECT_V * np.exp(-(np.hypot(simu.XX, simu.YY) ** 2) / DEFECT_WAIST**2)


def launch(XX, YY):
    """Return the input fields, one per wavevector in ``KP``.

    Args:
        XX (np.ndarray): x on the grid, in m.
        YY (np.ndarray): y on the grid, in m.

    Returns:
        np.ndarray: ``(len(KP), *XX.shape)`` complex64 fields: one Gaussian,
        its lower half tilted by ``+kp`` along x and its upper half by ``-kp``.
    """
    beam = np.exp(-(XX**2 + YY**2) / WAIST**2).astype(np.float32)
    tilt = np.where(YY < 0, 1.0, -1.0) * XX
    return beam * np.exp(1j * (KP[:, None, None] * tilt).astype(np.float32))


fields = simu.to_numpy(
    simu.out_field(launch(simu.XX, simu.YY), L_CELL, plot=False, verbose=False)
)
I_EXIT = np.abs(fields[0]).max() ** 2 * c * epsilon_0 / 2
print(
    f"exit peak at kp = 0: {I_EXIT * W_CM2_PER_W_M2:.2f} W/cm^2, healing length "
    f"{UM_PER_M / (K0 * sound_speed(I_EXIT)):.1f} um"
)

# %%
# The sweep
# ---------
# Intensity on one colour scale for every frame, and the phase, around the
# beam. The dashed square is where the vortices are counted below: each one
# is a fork in the phase's fringes, and a dark dot in the intensity until
# their cores merge.

view_cols = np.abs(simu.X) <= VIEW_HALF
view_rows = np.abs(simu.Y) <= VIEW_HALF
view = fields[:, view_rows][:, :, view_cols]
intensity = np.abs(view) ** 2 * c * epsilon_0 / 2 * W_CM2_PER_W_M2
extent = [
    simu.X[view_cols][0] * MM_PER_M,
    simu.X[view_cols][-1] * MM_PER_M,
    simu.Y[view_rows][0] * MM_PER_M,
    simu.Y[view_rows][-1] * MM_PER_M,
]

sweep, (ax_i, ax_p) = plt.subplots(
    1, 2, figsize=(_figures.WIDE_COLUMN, 2.8), sharey=True, layout="constrained"
)
title = sweep.suptitle("")
picture = ax_i.imshow(
    intensity[0],
    origin="lower",
    extent=extent,
    cmap="inferno",
    vmin=0,
    vmax=intensity.max(),
)
sweep.colorbar(picture, ax=ax_i, label=r"Intensity (W/cm$^2$)", shrink=0.75)
phase = ax_p.imshow(
    np.angle(view[0]),
    origin="lower",
    extent=extent,
    cmap="twilight_shifted",
    vmin=-np.pi,
    vmax=np.pi,
)
sweep.colorbar(phase, ax=ax_p, label="Phase (rad)", shrink=0.75)
for ax, edge in ((ax_i, "w"), (ax_p, "k")):
    corner = -BOX_HALF * MM_PER_M
    side = 2 * BOX_HALF * MM_PER_M
    ax.add_patch(
        Rectangle((corner, corner), side, side, fill=False, ls="--", ec=edge, lw=0.8)
    )
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
ax_p.label_outer()
_figures.letter_panels((ax_i, ax_p))


def show(frame, picture, phase, title, intensity, view):
    """Draw the exit plane of one simulation.

    Args:
        frame (int): The member's index.
        picture (AxesImage): The density image.
        phase (AxesImage): The phase image.
        title (Text): The figure's title.
        intensity (np.ndarray): The densities of all members.
        view (np.ndarray): The fields of all members in the view.

    Returns:
        tuple: The artists redrawn.
    """
    picture.set_data(intensity[frame])
    phase.set_data(np.angle(view[frame]))
    title.set_text(
        rf"$k_p/2\pi$ = {KP[frame] / (2 * np.pi * MM_PER_M):.1f} mm$^{{-1}}$, "
        rf"streams at $v/c_s = \pm{MACH[frame]:.2f}$"
    )
    return picture, phase, title


# Bound at module level: sphinx-gallery embeds the Animation it finds in the
# example's namespace.
anim = FuncAnimation(
    sweep,
    show,
    frames=len(KP),
    fargs=(picture, phase, title, intensity, view),
    interval=FRAME_INTERVAL,
    blit=False,
)
plt.show()

# %%
# Counting the vortices
# ---------------------
# The net charge inside the square is the phase's winding along its border,
# which needs no vortex finder and no threshold. Feynman's rule puts
# :math:`k_p w/\pi` in a square of side :math:`w` across the layer. The input
# already carries that winding, and the charge inside changes only when a vortex
# crosses the border: the points leave the line where that happens.


def winding(field):
    """Return the net vortex charge inside a field's border.

    Args:
        field (np.ndarray): A 2D complex field, rows along y.

    Returns:
        int: The phase's winding along the border, anticlockwise, over 2 pi.
    """
    loop = np.concatenate(
        [field[0, :-1], field[:-1, -1], field[-1, :0:-1], field[:0:-1, 0]]
    )
    return round(np.angle(np.roll(loop, -1) * np.conj(loop)).sum() / (2 * np.pi))


box_cols = np.abs(simu.X) <= BOX_HALF
box_rows = np.abs(simu.Y) <= BOX_HALF
box_side = simu.X[box_cols][-1] - simu.X[box_cols][0]
counted = np.array([winding(f[np.ix_(box_rows, box_cols)]) for f in fields])
feynman = KP * box_side / np.pi
per_mm = KP / (2 * np.pi * MM_PER_M)
for q, mach, n, expected in zip(per_mm, MACH, counted, feynman, strict=True):
    print(
        f"kp/2pi = {q:4.1f} /mm, v/c_s = {mach:.2f}: "
        f"net charge {n:3d} in the square, Feynman {expected:5.1f}"
    )

check, ax = plt.subplots(layout="constrained")
ax.plot(per_mm, counted, "o", label="net charge at the exit")
ax.plot(per_mm, feynman, "-", color="0.3", label=r"Feynman, $k_p w/\pi$")
ax.set_xlabel(r"$k_p/2\pi$ (mm$^{-1}$)")
ax.set_ylabel(f"Net charge in the {box_side * MM_PER_M:.0f} mm square")
ax.legend()
mach_axis = ax.secondary_xaxis(
    "top",
    functions=(
        lambda q: q * 2 * np.pi * MM_PER_M / (K0 * C_S),
        lambda m: m * K0 * C_S / (2 * np.pi * MM_PER_M),
    ),
)
mach_axis.set_xlabel(r"$v/c_s$ of each stream")
plt.show()

# %%
# The paper's figure
# ------------------
# The paper's Figure 2, a shear layer shedding vortices in an attractive
# potential:
#
# .. figure:: ../../img/output.png
#    :alt: Three panels of the solver's output: the density, the phase and the momentum distribution of a field with a row of vortices.
#    :width: 100%
#
#    Fig. 2 of Aladjidi, Piekarski and Glorieux, `J. Open Source Softw. 9,
#    6607 (2024) <https://doi.org/10.21105/joss.06607>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# And the middle simulation, drawn by the solver's own ``plot_field``, which
# ``out_field(plot=True)`` calls: the same three panels.

# sphinx_gallery_thumbnail_number = 3
simu.plot_field(fields[REF], L_CELL)
