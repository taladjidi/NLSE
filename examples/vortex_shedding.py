r"""
Vortex shedding past a mobile impurity
======================================

A mobile impurity in a flowing superfluid of light, after
`Baker-Rasooli et al. <https://arxiv.org/abs/2512.09028>`_, against one tilt
scan of the LKB defect experiment.

The impurity is the second component of a ``CNLSE``, not a potential
landscape: a beam on the other rubidium line, which digs its own hole in the
fluid and sits in it. It is not a rigid particle -- it deforms and exchanges
energy with the fluid as it goes -- and a static ``V`` could do neither.
Tilting the fluid beam makes it flow across the impurity. Above a critical
Mach number the flow past the hole nucleates quantized vortex-antivortex
pairs.

**The defect is impenetrable.** The experiment images the fluid with and
without the defect; their ratio is the hole the defect digs, and it is empty:
at most 0.15 % of the fluid is left at its centre, at every tilt imaged
below, across a radius of 214 um at rest. The model's hole is as empty, with
a radius of 196 um at rest.

**One frame, one sign.** Every displacement on this page is in the lab frame,
at the cell exit, from the impurity's position at zero tilt, and positive
along the fluid's walk-off. The tilted fluid walks off by :math:`L\theta`. In
the experiment the two cameras are mirrored, so the impurity's measured
displacement is minus the centroid its own camera reports; the hole it digs
moves the same way in the fluid camera alone.

**The medium saturates, and that clamps the obstacle.** The index depression
is :math:`\Delta n = n_2 I/(1+I/I_{sat})`, so the impurity -- ten times
brighter than the fluid -- does *not* present ten times the index step:
both are pinned near :math:`n_2 I_{sat}`. The sound speed follows the same
denominator twice: :math:`c_s^2 = I\,\partial\Delta n/\partial I = \Delta
n/(1+I/I_{sat})`, not :math:`\Delta n`. And the *losses* saturate too, so the
transmission is not :math:`e^{-\alpha L}`: the one the small-signal
:math:`\alpha` gives is integrated below.

**One medium, one cross index.** The fluid sees the impurity through ``n12``
and the impurity sees the fluid through ``n21``; both are the fluid's ``n2``.
A two-beam model of the vapour, the fluid red of one line and the impurity
blue of the other, gives ``n21`` the sign opposite to ``n12``: the fluid
raises the impurity's index. In this ``CNLSE`` that term defocuses the
impurity through the fluid it pushes out: it spreads to about 250 um and the
fluid flows through it. The impurity's self-focusing ``n22`` is the one
constant fitted, to its measured width at the exit; the hole's radius
follows.

**What the model does not reproduce.** First, the displacement. The measured
impurity moves upstream, 602 um at 3.98 mrad; the model's is dragged
downstream, 269 um. An earlier version of this page matched the measured
points with the opposite-sign ``n21``: that was the centroid, within a 3 mm
disc, of an impurity spread over the fluid, not the motion of a compact one.
Second, the hole's growth with the tilt: the measured one widens from 214 to
405 um as the wake joins it, the model's stays near 200 um. Third, the Mach
number: the measured sound speed is 5.7e-3, the model's 9.2e-3, so the last
tilt is Mach 0.70 in the experiment and 0.43 here. Fourth, where the impurity
sits: the measured bright spot moves 1.3 times further than the centre of its
hole and rides the hole's upstream edge; the model's stays in the middle of its
hole.
"""

import time

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import cache_path, cached_run
from matplotlib.animation import FuncAnimation
from NLSE import CNLSE, NLSE, Splitting
from scipy.constants import c, epsilon_0
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter, label, uniform_filter

matplotlib.style.use("NLSE.lkb")


# %%
# What the experiment hands you: the two beams, the cell, and the medium.
# The nonlinear index and the saturation intensity are measured, so the
# index depression is not a free parameter.

POWER = 4.5  # fluid power in W
WAIST = 1.7e-3  # fluid beam waist in m
WVL = 780e-9  # fluid wavelength
POWER2 = 100e-3  # impurity power in W
WAIST2 = 80e-6  # impurity waist in m
WVL2 = 795e-9  # impurity wavelength, the other rubidium line
L_CELL = 20e-2  # cell length in m

N2 = -6e-10  # nonlinear index in m^2/W
I_SAT = 60e4  # saturation intensity in W/m^2
# The cross index, one medium: the fluid's own n2, under the shared saturation
# denominator. The impurity digs a hole above |n12| = mu/Isat (0.62 n2 here,
# derived below). CNLSE's n21 follows n12; the opposite sign of a two-beam
# model spreads the impurity here (header).
N12 = N2
# The impurity's self-focusing, fitted to R50_EXIT below. Side fluorescence on
# the 10 cm cell of the cnlse example gives 5e-11, which narrows the impurity
# here to 37 um and its hole to 116 um.
N22 = 1e-11
# Absorption. Saturable, so this is the small-signal value; the transmission
# it implies is printed below.
ALPHA = ALPHA2 = 11.0

# %%
# What the experiment measured, as constants: one tilt scan of the LKB defect
# experiment (unpublished, run 08291809). The fluid's tilt k_x/k0 at eight
# frames of the scan; there, the impurity's displacement at the exit in the
# page's frame, and the radius of the hole it digs in the fluid.

TILTS = np.array([0.318, 0.947, 1.544, 2.031, 2.722, 3.114, 3.560, 3.980]) * 1e-3  # rad
DISPLACEMENT = np.array([-17, -72, -199, -286, -403, -480, -535, -602]) * 1e-6  # m
DISPLACEMENT_SCATTER = 11.4e-6  # m, rms about a cubic through the scan's 44 frames
R50_EXIT = 68.9e-6  # m, the impurity's half-power radius at the exit, zero tilt
# The hole: the fluid camera's image over the defect-free fluid's, both
# smoothed over RATIO_SIGMA, below HOLE_LEVEL; its radius, the disc of its area.
# Pixels of 6.9 um. At rest, then at the eight tilts.
R_HOLE_REST = 214e-6  # m
R_HOLE = np.array([216, 215, 228, 266, 334, 362, 383, 405]) * 1e-6  # m
ETA_MEASURED = 1.5e-3  # most fluid left within HOLE_DISC of the hole, nine frames
CS_MEASURED = 5.69e-3  # sound speed from a quench, as a tilt in rad
# How the analysis takes both: the intensity centroid within 3 mm of the
# window's centre, and r50 within 400 um of the brightest point.
CENTROID_DISC = 3e-3  # m
R50_DISC = 400e-6  # m
RATIO_SIGMA = 13.8e-6  # m, two camera pixels
HOLE_LEVEL = 0.5  # fluid over defect-free fluid
HOLE_DISC = R50_EXIT / 2  # m, where the fluid left in the hole is read

K0, K2 = 2 * np.pi / WVL, 2 * np.pi / WVL2
I0 = 2 * POWER / (np.pi * WAIST**2)  # peak input intensity of the fluid
ID0 = 2 * POWER2 / (np.pi * WAIST2**2)  # peak input intensity of the impurity
TO_INTENSITY = 0.5 * c * epsilon_0  # |E|^2 to W/m^2


def radial_power(profile, r):
    """Return the power carried by a radial intensity profile.

    Args:
        profile (ndarray): Intensity in W/m^2 at the radii ``r``.
        r (ndarray): Radii in m.

    Returns:
        float: Power in W.
    """
    return np.trapezoid(profile * 2 * np.pi * r, r)


def transmission_of(alpha, peak, waist):
    """Return the power transmission of a saturable absorber.

    A saturable absorber bleaches where the beam is bright, so the beam does
    not decay exponentially and its centre survives better than its wings.

    Args:
        alpha (float): Small-signal absorption coefficient in 1/m.
        peak (float): Peak input intensity in W/m^2.
        waist (float): Beam waist in m.

    Returns:
        float: Fraction of the input power leaving the cell.
    """
    r = np.linspace(0, PROFILE_EXTENT * waist, PROFILE_POINTS)
    profile = peak * np.exp(-2 * r**2 / waist**2)
    solution = solve_ivp(
        lambda z, intensity: -alpha * intensity / (1 + intensity / I_SAT),
        (0, L_CELL),
        profile,
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
    )
    return radial_power(solution.y[:, -1], r) / radial_power(profile, r)


def delta_n(intensity):
    """Return the saturated index depression at this intensity.

    Args:
        intensity (float or ndarray): Optical intensity in W/m^2.

    Returns:
        float or ndarray: The index depression, unsigned.
    """
    return abs(N2) * intensity / (1 + intensity / I_SAT)


# %%
# The scales follow, from the measured pair (n2, Isat) once the powers are
# fixed: the sound speed, the healing length, the nonlinear length.

DN0 = delta_n(I0)
CS = np.sqrt(abs(N2) * I0 / (1 + I0 / I_SAT) ** 2)
XI = 1 / (K0 * CS)
# The impurity's phase rate is the faster of the two, so it sets the step: a
# tenth of its nonlinear length, inside the solver's split-step accuracy limit
# (Z_NL/8.3 here; a longer step is cut to 0.9 of it, with a warning).
Z_NL = 1 / (K2 * delta_n(ID0))
DELTA_Z = Z_NL / 10
WINDOW = 4.5 * WAIST
# Not negotiable downwards: at 512 the pixel is 1.1 healing lengths, the
# vortex core is unresolved and the winding count becomes noise.
N_PTS = 1024
# The fluid's side of the cell, the same for the coupled run and its reference.
FLUID = {
    "alpha": ALPHA,
    "power": POWER,
    "window": WINDOW,
    "n2": N2,
    "V": None,
    "L": L_CELL,
    "NX": N_PTS,
    "NY": N_PTS,
    "Isat": I_SAT,
    "wvl": WVL,
}
# The fluid's walk-off at the largest measured tilt, against which the
# impurity's displacement is read.
WALKOFF = L_CELL * TILTS[-1]
# A fixed window in the lab frame for every image panel.
VIEW = 110 * XI
HOLE_VIEW = 40 * XI  # half side of the hole's panels
# The ambient fluid, clear of the impurity and its wake: |y| between these,
# |x| under the last, in m.
AMBIENT = (400e-6, 700e-6, 300e-6)
DRAG_EVERY = 20  # steps between two records of the drag
# The transmission's radial integral: its extent in waists, its points, and
# the tolerances of the ODE along z (relative; absolute in W/m^2).
PROFILE_EXTENT = 4
PROFILE_POINTS = 2000
ODE_RTOL = 1e-10
ODE_ATOL = 1e-12
SMOOTH_PIXELS = 3  # smallest box filter, in pixels
ENVELOPE_WIDTH = 10  # healing lengths the fluid's envelope is averaged over
# Where a winding counts: the input beam above this fraction of its peak, the
# envelope above this fraction of the ambient density.
BEAM_FLOOR = 0.1
ENVELOPE_FLOOR = 0.15
# A winding counts within three rest hole radii of the impurity's brightest
# point: the wake. Further out they sit on the beam's flanks, 0.8 to 1.3 mm
# away, and are no shed pairs.
PAIR_RADIUS = 3 * R_HOLE_REST  # m
# Kept beside this file, one per tilt, under a digest of every input of the
# run and of the NLSE package's files: change one and the run is redone.
# Raise it when run() stores anew.
CACHE_FORMAT = 2
# What the page asserts: the hole holds less of the fluid than the measured
# ETA_MEASURED at every tilt; at rest, its radius and the impurity's r50 are
# the measured ones within these; pairs are shed past SHEDDING_TILT only, where
# the model's first ones appear (between the fourth and fifth measured tilts).
HOLE_TOLERANCE = 0.15  # relative, on R_HOLE_REST
WIDTH_TOLERANCE = 0.05  # relative, on R50_EXIT, which N22 is fitted to
SHEDDING_TILT = 2.4e-3  # rad

print(
    f"fluid:    I0 = {I0 / 1e4:.0f} W/cm^2 = {I0 / I_SAT:.2f} Isat, "
    f"alpha = {ALPHA:.1f}/m -> T = {transmission_of(ALPHA, I0, WAIST):.2f} "
    f"(a plain exponential would say {np.exp(-ALPHA * L_CELL):.3f})"
)
print(
    f"impurity: Id0 = {ID0 / 1e4:.0f} W/cm^2 = {ID0 / I_SAT:.0f} Isat, "
    f"alpha2 = {ALPHA2:.1f}/m -> T = {transmission_of(ALPHA2, ID0, WAIST2):.2f}"
)
print(
    f"scales:   Dn = {DN0:.2e}, c_s = {CS:.2e}, xi = {XI * 1e6:.1f} um, "
    f"|n12| = mu/Isat at {DN0 / I_SAT / abs(N2):.2f} n2"
)
print(
    f"grid:     dx = {WINDOW / N_PTS * 1e6:.1f} um = {WINDOW / N_PTS / XI:.2f} xi, "
    f"dz = {DELTA_Z * 1e6:.0f} um, {round(L_CELL / DELTA_Z)} steps"
)
print(
    f"tilts:    {TILTS[0] * 1e3:.2f} to {TILTS[-1] * 1e3:.2f} mrad = Mach "
    f"{TILTS[0] / CS:.2f} to {TILTS[-1] / CS:.2f} (measured c_s: "
    f"{TILTS[0] / CS_MEASURED:.2f} to {TILTS[-1] / CS_MEASURED:.2f}); walk-off "
    f"{WALKOFF * 1e3:.2f} mm at the last"
)


def vortices(field, mask):
    """Locate quantized vortices by the phase winding around each plaquette.

    Args:
        field (ndarray): Complex fluid field.
        mask (ndarray):
            Boolean array of pixels bright enough to trust; a winding only counts
            if all four corners of its plaquette are inside it, since where the
            field is dark the phase is noise.

    Returns:
        tuple of ndarray: Pixel coordinates ``(x, y)`` and charges ``(+1/-1)``.
    """
    ph = np.angle(field)
    dpx = np.angle(np.exp(1j * (np.roll(ph, -1, axis=1) - ph)))
    dpy = np.angle(np.exp(1j * (np.roll(ph, -1, axis=0) - ph)))
    w = dpx + np.roll(dpy, -1, axis=1) - np.roll(dpx, -1, axis=0) - dpy
    corners = (
        mask
        & np.roll(mask, -1, axis=0)
        & np.roll(mask, -1, axis=1)
        & np.roll(np.roll(mask, -1, axis=0), -1, axis=1)
    )
    w[~corners] = 0
    ys_p, xs_p = np.where(w > np.pi)
    ys_m, xs_m = np.where(w < -np.pi)
    xs = np.concatenate([xs_p, xs_m])
    ys = np.concatenate([ys_p, ys_m])
    charge = np.concatenate([np.ones(len(xs_p)), -np.ones(len(xs_m))])
    return xs, ys, charge


def centroid(intensity, xx, yy):
    """Return the impurity's x as the analysis takes it: a centroid on a disc.

    Args:
        intensity (ndarray): The impurity's exit intensity.
        xx (ndarray): Transverse x coordinates in m, as ``intensity``.
        yy (ndarray): Transverse y coordinates in m, as ``intensity``.

    Returns:
        float: The intensity centroid along x within ``CENTROID_DISC``, in m.
    """
    weight = intensity * (np.hypot(xx, yy) < CENTROID_DISC)
    return float((weight * xx).sum() / weight.sum())


def brightest(intensity):
    """Return the impurity's brightest pixel, on the smallest box average.

    Args:
        intensity (ndarray): The impurity's exit intensity.

    Returns:
        tuple of int: Its row and column.
    """
    smooth = uniform_filter(intensity, size=SMOOTH_PIXELS)
    return np.unravel_index(np.argmax(smooth), smooth.shape)


def half_power_radius(intensity, centre, dx):
    """Return the radius holding half the power near the brightest point.

    Args:
        intensity (ndarray): The impurity's exit intensity.
        centre (tuple of int): Row and column of the brightest point.
        dx (float): Transverse pixel size in m.

    Returns:
        float: r50 in m, taken within ``R50_DISC`` of ``centre``.
    """
    j, i = centre
    yy, xx = np.indices(intensity.shape)
    r = np.hypot(xx - i, yy - j) * dx
    near = r < R50_DISC
    order = np.argsort(r[near])
    cumulative = np.cumsum(intensity[near][order])
    return float(r[near][order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def hole(rho, rho_ref, centre, dx):
    """Return how empty and how wide the hole about the impurity is.

    The fluid's exit intensity over the fluid's propagated alone, as the fluid
    camera takes it with and without the defect.

    Args:
        rho (ndarray): The fluid's exit intensity with the impurity.
        rho_ref (ndarray): The same without it.
        centre (tuple of int): Row and column of the impurity's brightest point.
        dx (float): Transverse pixel size in m.

    Returns:
        tuple: The fraction of the fluid left within ``HOLE_DISC`` of
        ``centre``; the radius in m of the disc of the hole's area, 0 if
        ``centre`` is not in it; and the smoothed ratio.
    """
    sigma = RATIO_SIGMA / dx
    ratio = gaussian_filter(rho, sigma) / gaussian_filter(rho_ref, sigma)
    yy, xx = np.indices(rho.shape)
    near = np.hypot(xx - centre[1], yy - centre[0]) * dx < HOLE_DISC
    eta = float(rho[near].sum() / rho_ref[near].sum())
    regions, _ = label(ratio < HOLE_LEVEL)
    inside = regions == regions[centre]
    radius = float(np.sqrt(inside.sum() / np.pi) * dx) if regions[centre] else 0.0
    return eta, radius, ratio


def record_drag(simu, A, z, i, ambient, record):
    """Record the drag force on the impurity as the fluid flows past.

    The index hill the impurity presents, in units of the fluid's own local
    depression; the drag is the fluid density against its gradient, by action
    and reaction.

    Args:
        simu (CNLSE): The running solver.
        A (ndarray): Device field, both components.
        z (float): Current propagation distance in m.
        i (int): Step counter.
        ambient (ndarray): Boolean mask of the ambient fluid.
        record (list): Gets ``(z, force)`` appended.
    """
    if i % DRAG_EVERY:
        return
    host = simu.to_numpy(A)
    i1 = np.abs(host[0]) ** 2 * TO_INTENSITY
    i2 = np.abs(host[1]) ** 2 * TO_INTENSITY
    hill = delta_n(i2) / delta_n(i1[ambient].mean())
    dx = simu.delta_X
    grad = (np.roll(hill, -1, axis=1) - np.roll(hill, 1, axis=1)) / (2 * dx)
    rho1 = i1 / i1[ambient].mean()
    record.append((z, (rho1 * grad).sum() * dx * dx / XI))


def solver():
    """Return the coupled solver of the cell, both beams and the medium set.

    Returns:
        CNLSE: Fluid as the first component, impurity as the second.
    """
    simu = CNLSE(**FLUID, n12=N12)
    simu.power2 = POWER2
    simu.k2 = K2
    simu.n22 = N22
    simu.I_sat2 = I_SAT
    simu.alpha2 = ALPHA2
    return simu


def fluid_alone():
    """Return the solver of the cell with the fluid alone, the hole's reference.

    Returns:
        NLSE: The fluid of ``solver``, no impurity in the medium.
    """
    return NLSE(**FLUID)


def launch(simu, kx):
    """Return the two beams as they enter the cell: bare Gaussians.

    Args:
        simu (CNLSE): The solver, for its grid.
        kx (float): The fluid's transverse wavenumber in rad/m.

    Returns:
        ndarray: Fluid and impurity fields, complex64.
    """
    rr = simu.XX**2 + simu.YY**2
    fluid = np.exp(-rr / WAIST**2) * np.exp(1j * kx * simu.XX)
    return np.array([fluid, np.exp(-rr / WAIST2**2)]).astype(np.complex64)


def run(tilt):
    """Propagate fluid and impurity at one tilt and image the exit.

    Args:
        tilt (float):
            The fluid's tilt k_x/k0 in rad; rounded so its phase ramp closes on
            the grid.

    Returns:
        dict: The tilt and Mach number run, the impurity's centroid and r50,
        the hole's emptiness and radius, the vortices near the impurity, the
        drag record and the five image panels.
    """
    simu = solver()
    kx = 2 * np.pi / WINDOW * round(tilt * K0 * WINDOW / (2 * np.pi))
    ay, ay_max, ax_max = AMBIENT
    ambient = (np.abs(simu.YY) > ay) & (np.abs(simu.YY) < ay_max)
    ambient &= np.abs(simu.XX) < ax_max
    record = []
    t0 = time.perf_counter()
    out = simu.to_numpy(
        simu.out_field(
            launch(simu, kx),
            L_CELL,
            delta_z=DELTA_Z,
            verbose=False,
            callback=record_drag,
            callback_args=(ambient, record),
            splitting=Splitting.LIE,
        )
    )
    reference = fluid_alone()
    alone = reference.to_numpy(
        reference.out_field(
            launch(simu, kx)[0],
            L_CELL,
            delta_z=DELTA_Z,
            verbose=False,
            splitting=Splitting.LIE,
        )
    )
    fluid, impurity = out[0], out[1]
    i_out = np.abs(fluid) ** 2 * TO_INTENSITY
    rho = i_out / i_out[ambient].mean()
    # "Inside the fluid" is judged on ten healing lengths, wider than a vortex
    # core and its rarefaction, so a dark core keeps its plaquettes; what goes
    # is outside the beam and under the impurity.
    envelope = uniform_filter(
        rho, size=max(SMOOTH_PIXELS, round(ENVELOPE_WIDTH * XI / simu.delta_X))
    )
    beam = np.exp(-2 * (simu.XX**2 + simu.YY**2) / WAIST**2)
    vx, vy, charge = vortices(fluid, (beam > BEAM_FLOOR) & (envelope > ENVELOPE_FLOOR))
    i_imp = np.abs(impurity) ** 2 * TO_INTENSITY
    j, i = brightest(i_imp)
    eta, r_hole, ratio = hole(
        i_out, np.abs(alone) ** 2 * TO_INTENSITY, (j, i), simu.delta_X
    )
    near = np.hypot(simu.X[vx] - simu.X[i], simu.Y[vy] - simu.Y[j]) < PAIR_RADIUS
    crop = np.abs(simu.X) < VIEW
    view = np.ix_(crop, crop)
    zs, force = np.array(record).T
    result = {
        "tilt": kx / K0,
        "beta": kx / (K0 * CS),
        "x": centroid(i_imp, simu.XX, simu.YY),
        "r50": half_power_radius(i_imp, (j, i), simu.delta_X),
        "eta": eta,
        "r_hole": r_hole,
        "vx": simu.X[vx[near]],
        "vy": simu.Y[vy[near]],
        "charge": charge[near],
        "z": zs,
        "force": force,
        "fluid_rho": rho[view].astype(np.float32),
        "fluid_phi": np.angle(fluid)[view].astype(np.float32),
        "hole": ratio[view].astype(np.float32),
        "imp_rho": (i_imp / ID0)[view].astype(np.float32),
        "imp_phi": np.angle(impurity)[view].astype(np.float32),
    }
    print(
        f"tilt {result['tilt'] * 1e3:.2f} mrad = Mach {result['beta']:.2f}: "
        f"{near.sum() // 2} pairs, x = {result['x'] * 1e6:+.0f} um, "
        f"r50 = {result['r50'] * 1e6:.0f} um, fluid left {eta:.1e}, "
        f"hole {r_hole * 1e6:.0f} um, {time.perf_counter() - t0:.1f} s"
    )
    return result


def tilt_cache_path(tilt):
    """Return where the run at this tilt is kept, under a digest of its inputs.

    Args:
        tilt (float): The fluid's tilt in rad.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    inputs = (
        *(CACHE_FORMAT, tilt, POWER, WAIST, WVL, POWER2, WAIST2, WVL2, L_CELL),
        *(N2, I_SAT, N12, N22, ALPHA, ALPHA2, WINDOW, N_PTS, DELTA_Z),
        *(CENTROID_DISC, R50_DISC, VIEW, *AMBIENT, DRAG_EVERY, SMOOTH_PIXELS),
        *(ENVELOPE_WIDTH, BEAM_FLOOR, ENVELOPE_FLOOR, PAIR_RADIUS),
        *(RATIO_SIGMA, HOLE_LEVEL, HOLE_DISC),
    )
    return cache_path("vortex_shedding", inputs)


# %%
# The scan, as in the experiment: one propagation at rest and one at each
# measured tilt, imaged at z = L, each beside the fluid propagated alone.

runs = [cached_run(tilt_cache_path(tilt), run, tilt) for tilt in (0.0, *TILTS)]
tilts = np.array([r["tilt"] for r in runs])
betas = np.array([r["beta"] for r in runs])
pairs = np.array([len(r["charge"]) // 2 for r in runs])
shift = np.array([r["x"] - runs[0]["x"] for r in runs])
r50_rest = float(runs[0]["r50"])
etas = np.array([r["eta"] for r in runs])
r_holes = np.array([r["r_hole"] for r in runs])
print(
    f"displacement at {tilts[-1] * 1e3:.2f} mrad: {shift[-1] * 1e6:+.0f} um "
    f"(measured {DISPLACEMENT[-1] * 1e6:+.0f} um)"
)
print(
    f"exit r50 at rest: {r50_rest * 1e6:.0f} um (measured {R50_EXIT * 1e6:.1f} um); "
    f"pairs {pairs.tolist()}"
)
print(
    f"hole at rest: {r_holes[0] * 1e6:.0f} um (measured {R_HOLE_REST * 1e6:.0f} um); "
    f"fluid left at most {etas.max():.1e} (measured {ETA_MEASURED:.1e})"
)

# %%
# The measurement, to read the next figures against: output images across
# the scan in (a), their velocity fields in (b), the impurity's velocity
# against the flow speed in (c).
#
# .. figure:: /img/papers/baker_rasooli_2025_shedding_fig2.png
#    :alt: Measured output images of the fluid at five flow speeds with their velocity fields, the impurity's velocity against the flow speed, its trajectory along the cell, and four momentum distributions.
#    :width: 100%
#
#    Fig. 2 of Baker-Rasooli et al., `arXiv:2512.09028
#    <https://arxiv.org/abs/2512.09028>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# Output images across the scan, as the experiment sees them: the fluid
# density in gray, the shed vortices circled by their circulation, on one
# fixed lab-frame window. Below the critical Mach number the flow closes
# smoothly around the dip; above it pairs appear in the wake.

ext = [-VIEW / XI, VIEW / XI, -VIEW / XI, VIEW / XI]
picks = [0, 2, 4, 5, 8]
fig, axs = plt.subplots(
    1, len(picks), figsize=(3.0 * len(picks), 3.4), layout="constrained"
)
for ax, k in zip(axs, picks):
    r = runs[k]
    ax.imshow(r["fluid_rho"], cmap="gray", origin="lower", extent=ext, vmin=0, vmax=1.6)
    for sign, colour in ((1, "C0"), (-1, "C1")):
        keep = r["charge"] == sign
        ax.scatter(
            r["vx"][keep] / XI,
            r["vy"][keep] / XI,
            s=90,
            facecolors="none",
            edgecolors=colour,
            lw=1.5,
        )
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_title(rf"$\theta = {r['tilt'] * 1e3:.2f}$ mrad, $\beta = {r['beta']:.2f}$")
    ax.set_xlabel(r"$x/\xi$")
axs[0].set_ylabel(r"$y/\xi$")
plt.show()

# %%
# The hole, as the fluid camera measures it: the fluid at the exit over the
# fluid propagated alone, at rest and at two tilts, the impurity's half-maximum
# contour in colour. Black is empty: no fluid crosses the impurity. Right, the
# hole's radius against the tilt; the measured one widens as the wake joins it.

hole_picks = [0, 5, 8]
fig, axs = plt.subplots(
    1,
    len(hole_picks) + 1,
    figsize=(3.2 * (len(hole_picks) + 1), 3.4),
    layout="constrained",
)
for ax, k in zip(axs, hole_picks):
    r = runs[k]
    shown = ax.imshow(
        r["hole"], cmap="gray", origin="lower", extent=ext, vmin=0, vmax=1.2
    )
    ax.contour(
        r["imp_rho"],
        levels=[r["imp_rho"].max() / 2],
        origin="lower",
        extent=ext,
        colors="C0",
    )
    ax.set_xlim(-HOLE_VIEW / XI, HOLE_VIEW / XI)
    ax.set_ylim(-HOLE_VIEW / XI, HOLE_VIEW / XI)
    ax.set_title(rf"$\theta = {r['tilt'] * 1e3:.2f}$ mrad")
    ax.set_xlabel(r"$x/\xi$")
axs[0].set_ylabel(r"$y/\xi$")
fig.colorbar(shown, ax=axs[: len(hole_picks)], label="fluid / fluid alone")
ax = axs[-1]
ax.plot(tilts * 1e3, r_holes * 1e6, "o-", label="model")
ax.plot(
    [0, *TILTS * 1e3],
    [R_HOLE_REST * 1e6, *R_HOLE * 1e6],
    "s",
    label="measured",
)
ax.set_xlabel(r"fluid tilt $\theta$ (mrad)")
ax.set_ylabel(r"hole radius ($\mu$m)")
ax.set_ylim(0, None)
ax.legend()
plt.show()

# %%
# How many pairs the wake holds at the exit, and the force the fluid puts on
# the impurity, positive along the flow, against the Mach number. The force is
# averaged over the second half of the cell, the bars being its scatter there;
# the dotted line is the threshold :math:`\sqrt{2}\,\xi/\sigma` of a rigid
# obstacle of the impurity's size. The force shows no superfluid floor: it is
# there below the threshold, fluctuates more than its mean, and points along
# the flow in the first half of the cell and against it in the second.

late = [r["force"][len(r["force"]) // 2 :] for r in runs]
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax0.plot(betas, pairs, "o-")
ax0.axvline(np.sqrt(2) * XI / WAIST2, color="gray", ls=":", lw=1)
ax0.set_xlabel(r"Mach number $\beta$")
ax0.set_ylabel("vortex pairs at $z = L$")
ax1.errorbar(
    betas, [f.mean() for f in late], yerr=[f.std() for f in late], fmt="s-", capsize=3
)
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_xlabel(r"Mach number $\beta$")
ax1.set_ylabel("force on the impurity (a.u.)")
plt.show()

# %%
# The impurity's displacement at the exit against the tilt, the model's
# curve beside the eight measured points. The fluid walks off along the dashed
# line; the measured impurity goes the other way, the model's is dragged with
# the fluid. The Mach number on top is the model's, at the input peak.

fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
ax.plot(tilts * 1e3, shift * 1e6, "o-", label="model")
ax.errorbar(
    TILTS * 1e3,
    DISPLACEMENT * 1e6,
    yerr=DISPLACEMENT_SCATTER * 1e6,
    fmt="s",
    color="k",
    capsize=3,
    label="measured",
)
ax.plot(tilts * 1e3, L_CELL * tilts * 1e6, "--", color="gray", label="fluid walk-off")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel(r"fluid tilt $\theta$ (mrad)")
ax.set_ylabel(r"impurity displacement at $z = L$ ($\mu$m)")
mach = ax.secondary_xaxis(
    "top", functions=(lambda t: t * 1e-3 / CS, lambda b: b * CS * 1e3)
)
mach.set_xlabel(r"Mach number $\beta$ (model)")
ax.legend()
plt.show()

# %%
# The scan, played: both fields, density and phase, at every tilt, on the
# same lab-frame window and colour scales. A shed vortex is a dark core in the
# fluid's density and a branch cut in its phase beside it.

PANELS = (
    ("fluid_rho", r"fluid density $\rho/\rho_\infty$", "gray", (0, 1.6)),
    ("imp_rho", "impurity intensity / launch peak", "gray", (0, 0.4)),
    ("fluid_phi", "fluid phase", "twilight_shifted", (-np.pi, np.pi)),
    ("imp_phi", "impurity phase", "twilight_shifted", (-np.pi, np.pi)),
)


def draw_frame(i, scan, images, fig):
    """Draw scan point ``i`` into the animation's four panels.

    Args:
        i (int): Index into ``scan``.
        scan (list of dict): The runs, by increasing tilt.
        images (dict): Panel key to its ``AxesImage``.
        fig (Figure): The animation's figure, for its title.

    Returns:
        tuple: The artists drawn.
    """
    r = scan[i]
    for key, image in images.items():
        image.set_data(r[key])
    fig.suptitle(
        rf"$\theta = {r['tilt'] * 1e3:.2f}$ mrad, $\beta = {r['beta']:.2f}$, "
        rf"{len(r['charge']) // 2} pairs"
    )
    return tuple(images.values())


fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.4), layout="constrained")
images = {}
for ax, (key, name, cmap, (low, high)) in zip(axs.flat, PANELS):
    images[key] = ax.imshow(
        runs[0][key], origin="lower", extent=ext, cmap=cmap, vmin=low, vmax=high
    )
    ax.set_title(name)
    ax.set_xlabel(r"$x/\xi$")
    ax.set_ylabel(r"$y/\xi$")
# Bound at module level: sphinx-gallery embeds the Animation it finds in the
# example's namespace, and one that only exists inside a call is a still.
anim = FuncAnimation(
    fig, draw_frame, frames=len(runs), fargs=(runs, images, fig), interval=700
)
plt.show()

# %%
# What the page claims, checked: the hole empty at every tilt; at rest, the
# hole and the impurity as wide as measured; no pairs below the critical tilt,
# pairs at every tilt past it; the impurity dragged downstream at the last.

assert (etas < ETA_MEASURED).all(), f"fluid left in the hole: {etas.tolist()}"
assert abs(r_holes[0] / R_HOLE_REST - 1) < HOLE_TOLERANCE, f"{r_holes[0]:.2e} m"
assert abs(r50_rest / R50_EXIT - 1) < WIDTH_TOLERANCE, f"r50 {r50_rest:.2e} m"
assert (pairs[tilts < SHEDDING_TILT] == 0).all(), f"pairs {pairs.tolist()}"
assert (pairs[tilts > SHEDDING_TILT] > 0).all(), f"pairs {pairs.tolist()}"
assert shift[-1] > 0, (
    f"{shift[-1] * 1e6:+.0f} um: the page says the model drags the impurity "
    "downstream; if it now goes upstream, rewrite that passage and this assert"
)
