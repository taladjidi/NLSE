r"""
Vortex shedding past a mobile impurity
======================================

A mobile impurity in a flowing superfluid of light, after
`Baker-Rasooli et al. <https://arxiv.org/abs/2512.09028>`_, against the
measured displacement of the LKB defect experiment.

The impurity is the second component of a ``CNLSE``, not a potential
landscape: a beam on the other rubidium line, which digs its own density dip
in the fluid and sits in it. It is not a rigid particle -- it deforms and
exchanges energy with the fluid as it goes -- and a static ``V`` could do
neither. Tilting the fluid beam makes it flow across the impurity. Above a
critical Mach number the flow past the dip nucleates quantized
vortex-antivortex pairs, the drag rises off its superfluid floor, and the
impurity is displaced *upstream*.

**One frame, one sign.** Every displacement on this page is in the lab frame,
at the cell exit, from the impurity's position at zero tilt, and positive
along the fluid's walk-off. The tilted fluid walks off by :math:`L\theta`; the
impurity goes the other way. In the experiment the two cameras are mirrored,
so the impurity's measured displacement is minus the centroid its own camera
reports (the dip it digs in the fluid camera moves the same way).

**The medium saturates, and that clamps the obstacle.** The index depression
is :math:`\Delta n = n_2 I/(1+I/I_{sat})`, so the impurity -- ten times
brighter than the fluid -- does *not* present ten times the index step:
both are pinned near :math:`n_2 I_{sat}`. The sound speed follows the same
denominator twice: :math:`c_s^2 = I\,\partial\Delta n/\partial I = \Delta
n/(1+I/I_{sat})`, not :math:`\Delta n`. And the *losses* saturate too, so the
transmission is not :math:`e^{-\alpha L}`: the one the small-signal
:math:`\alpha` gives is integrated below.

**Each beam writes its own index for the other.** The fluid sees the
impurity through ``n12``, the impurity sees the fluid through ``n21``. One
shared cross index pushes the impurity *downstream*, against the measurement.
The fluid has to raise the impurity's index, ``n21`` of the sign opposite to
``n12``, which is also what a two-beam model of the vapour's susceptibility
gives. Its size is the one constant on this page set from the displacement
data; nothing else is fitted.

**What the model does not reproduce.** First, the impurity's width. At the
exit its measured half-power radius is 68.9 um; here it spreads to about
250 um. In scans not run on this page, a stronger self-focusing snaps it
instead to a self-trapped filament narrower than the measured beam, with no
width between. Second, the start of the curve: below 2 mrad the model's impurity
hardly moves where the measured one is already 200 um upstream, and it jumps
upstream only with the first shed pairs. Read the model's displacement, then, as the sign and the
size the cross index gives at large tilt, not as a fit of the curve: it is the
centroid of an impurity three to four times wider than the measured one,
which samples the flow over that much more of the fluid.
"""

import hashlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.style
import NLSE
import numpy as np
from _output import output_path
from matplotlib.animation import FuncAnimation
from NLSE import CNLSE, Splitting
from scipy.constants import c, epsilon_0
from scipy.integrate import solve_ivp
from scipy.ndimage import uniform_filter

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
# The index the impurity writes for the fluid: one medium, so the fluid's own
# n2, and the two share the saturation denominator. It digs a hole, a
# repulsive obstacle, above |n12| = mu/Isat (0.62 n2 here, derived below).
N12 = N2
# The index the fluid writes for the impurity, of the opposite sign: the fluid
# raises it. Its size is set from the eight measured displacements below;
# N21 = N12 moves the impurity downstream.
N21 = -0.5 * N2
# The impurity's self-focusing: propagated alone, 5e-11 takes it from 80 to
# 60 um over 10 cm, as side fluorescence shows on a 10 cm cell (the cnlse
# example's; this page's is twice as long).
N22 = 5e-11
# Absorption. Saturable, so this is the small-signal value; the transmission
# it implies is printed below.
ALPHA = ALPHA2 = 11.0

# %%
# What the experiment measured, as constants: one tilt scan of the LKB defect
# experiment (unpublished). The fluid's tilt k_x/k0 at eight frames of the
# scan, and the impurity's displacement at the exit there, in the page's frame.

TILTS = np.array([0.318, 0.947, 1.544, 2.031, 2.722, 3.114, 3.560, 3.980]) * 1e-3  # rad
DISPLACEMENT = np.array([-17, -72, -199, -286, -403, -480, -535, -602]) * 1e-6  # m
DISPLACEMENT_SCATTER = 11.4e-6  # m, rms about a cubic through the scan's 44 frames
R50_EXIT = 68.9e-6  # m, the impurity's half-power radius at the exit, zero tilt
# How the analysis takes both: the intensity centroid within 3 mm of the
# window's centre, and r50 within 400 um of the brightest point.
CENTROID_DISC = 3e-3  # m
R50_DISC = 400e-6  # m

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


def package_digest():
    """Return a digest of the installed NLSE package, sources and libraries.

    A fix to a solver or a kernel keeps the version: the files decide.

    Returns:
        bytes: SHA-256 over every file of the package, by sorted path.
    """
    digest = hashlib.sha256()
    root = Path(NLSE.__file__).parent
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.read_bytes())
    return digest.digest()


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
# The fluid's walk-off at the largest measured tilt, against which the
# impurity's displacement is read.
WALKOFF = L_CELL * TILTS[-1]
# A fixed window in the lab frame for every image panel.
VIEW = 110 * XI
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
# Kept beside this file, one per tilt, under a digest of every input of the
# run and of the NLSE package's files: change one and the run is redone.
# Raise it when run() stores anew.
CACHE_FORMAT = 1
PACKAGE_DIGEST = package_digest()
# What the page asserts: the model's displacement at the largest tilt is
# this fraction of the measured one, and pairs are shed past this tilt, where
# the model's first ones appear (between the fourth and fifth measured), only.
DISPLACEMENT_FRACTION = (0.6, 0.9)  # 0.74 on MLX, 1024^2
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
    f"{TILTS[0] / CS:.2f} to {TILTS[-1] / CS:.2f}; walk-off "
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


def half_power_radius(intensity, dx):
    """Return the radius holding half the power near the brightest point.

    Args:
        intensity (ndarray): The impurity's exit intensity.
        dx (float): Transverse pixel size in m.

    Returns:
        float: r50 in m, taken within ``R50_DISC`` of the smoothed maximum.
    """
    smooth = uniform_filter(intensity, size=SMOOTH_PIXELS)
    j, i = np.unravel_index(np.argmax(smooth), smooth.shape)
    yy, xx = np.indices(intensity.shape)
    r = np.hypot(xx - i, yy - j) * dx
    near = r < R50_DISC
    order = np.argsort(r[near])
    cumulative = np.cumsum(intensity[near][order])
    return float(r[near][order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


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
        wvl=WVL,
    )
    simu.power2 = POWER2
    simu.k2 = K2
    simu.n21 = N21
    simu.n22 = N22
    simu.I_sat2 = I_SAT
    simu.alpha2 = ALPHA2
    return simu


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
        the vortices, the drag record and the four image panels.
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
    crop = np.abs(simu.X) < VIEW
    view = np.ix_(crop, crop)
    zs, force = np.array(record).T
    result = {
        "tilt": kx / K0,
        "beta": kx / (K0 * CS),
        "x": centroid(i_imp, simu.XX, simu.YY),
        "r50": half_power_radius(i_imp, simu.delta_X),
        "vx": simu.X[vx],
        "vy": simu.Y[vy],
        "charge": charge,
        "z": zs,
        "force": force,
        "fluid_rho": rho[view].astype(np.float32),
        "fluid_phi": np.angle(fluid)[view].astype(np.float32),
        "imp_rho": (i_imp / ID0)[view].astype(np.float32),
        "imp_phi": np.angle(impurity)[view].astype(np.float32),
    }
    print(
        f"tilt {result['tilt'] * 1e3:.2f} mrad = Mach {result['beta']:.2f}: "
        f"{len(charge) // 2} pairs, x = {result['x'] * 1e6:+.0f} um, "
        f"r50 = {result['r50'] * 1e6:.0f} um, {time.perf_counter() - t0:.1f} s"
    )
    return result


def cache_path(tilt):
    """Return where the run at this tilt is kept, under a digest of its inputs.

    Args:
        tilt (float): The fluid's tilt in rad.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    inputs = (
        *(CACHE_FORMAT, tilt, POWER, WAIST, WVL, POWER2, WAIST2, WVL2, L_CELL),
        *(N2, I_SAT, N12, N21, N22, ALPHA, ALPHA2, WINDOW, N_PTS, DELTA_Z),
        *(CENTROID_DISC, R50_DISC, VIEW, *AMBIENT, DRAG_EVERY, SMOOTH_PIXELS),
        *(ENVELOPE_WIDTH, BEAM_FLOOR, ENVELOPE_FLOOR),
    )
    digest = hashlib.sha256(
        PACKAGE_DIGEST + np.array(inputs, dtype=np.float64).tobytes()
    )
    return output_path(f"vortex_shedding_{digest.hexdigest()[:16]}.npz")


def cached_run(tilt):
    """Return the run at this tilt, from disk if its inputs have not changed.

    Args:
        tilt (float): The fluid's tilt in rad.

    The file is written under another name and moved, so an interrupted run
    leaves no half file.

    Returns:
        dict: As ``run`` returns it.
    """
    path = cache_path(tilt)
    if path.exists():
        with np.load(path) as stored:
            return dict(stored)
    result = run(tilt)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **result)
    partial.replace(path)
    return result


# %%
# The scan, as in the experiment: one propagation at rest and one at each
# measured tilt, imaged at z = L.

runs = [cached_run(tilt) for tilt in (0.0, *TILTS)]
tilts = np.array([r["tilt"] for r in runs])
betas = np.array([r["beta"] for r in runs])
pairs = np.array([len(r["charge"]) // 2 for r in runs])
shift = np.array([r["x"] - runs[0]["x"] for r in runs])
r50_rest = float(runs[0]["r50"])
# The model's tilts close on the grid, the measured ones need not: read the
# model's curve at the measured tilts.
rms = np.sqrt(np.mean((np.interp(TILTS, tilts, shift) - DISPLACEMENT) ** 2))
print(
    f"displacement at {tilts[-1] * 1e3:.2f} mrad: {shift[-1] * 1e6:+.0f} um "
    f"(measured {DISPLACEMENT[-1] * 1e6:+.0f} um), rms over the eight "
    f"{rms * 1e6:.0f} um = {rms / DISPLACEMENT_SCATTER:.1f} scatters"
)
print(
    f"exit r50 at rest: {r50_rest * 1e6:.0f} um (measured {R50_EXIT * 1e6:.1f} um); "
    f"pairs {pairs.tolist()}"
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
# How many pairs the wake holds at the exit, and the drag the impurity feels,
# against the Mach number. The drag is averaged over the second half of the
# cell, past the start-up transient; the dotted line is the threshold
# :math:`\sqrt{2}\,\xi/\sigma` of a rigid obstacle of the impurity's size.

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
ax1.set_ylabel("drag on the impurity (a.u.)")
plt.show()

# %%
# The observable: the impurity's displacement at the exit against the tilt,
# the model's curve beside the eight measured points. The fluid walks off
# along the dashed line; the impurity goes the other way. The axis is the
# tilt, which both share; the Mach number on top is the model's, against the
# sound speed at the input peak.

fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
ax.plot(
    tilts * 1e3, shift * 1e6, "o-", label=rf"model, $n_{{21}} = {N21 / N2:.2f}\,n_2$"
)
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
    ("imp_rho", "impurity intensity / launch peak", "gray", (0, 0.6)),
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
# What the page claims, checked: no pairs at rest or below the critical
# tilt, pairs at every tilt past it, an upstream displacement at the largest
# tilt of the measured size (with N21 = N12 it goes downstream), and an exit
# width three times the measured one or more.

assert (pairs[tilts < SHEDDING_TILT] == 0).all(), f"pairs {pairs.tolist()}"
assert (pairs[tilts > SHEDDING_TILT] > 0).all(), f"pairs {pairs.tolist()}"
low, high = DISPLACEMENT_FRACTION
assert low < shift[-1] / DISPLACEMENT[-1] < high, f"{shift[-1] * 1e6:+.0f} um"
assert r50_rest > 3 * R50_EXIT, (
    f"r50 {r50_rest * 1e6:.0f} um: the page says the width is not reproduced; "
    "if the model now gives it, rewrite that passage and this assert"
)
