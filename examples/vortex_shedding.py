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

**The medium is the vapour itself.** No nonlinear index is put in: `alkalichi
<https://github.com/taladjidi/alkalichi>`_ solves the atoms' steady state
under both beams, the fluid red of the D2 line and the impurity blue of the D1
line, and ``NonlocalChi`` applies the susceptibility each beam then sees, slab
after slab. The atoms carry their state across the beams before a collision
resets it, so the response is nonlocal; it saturates, and it absorbs.
alkalichi is not on PyPI: ``uv sync --group alkalichi`` installs it.

**What is fitted.** The powers are measured. The two detunings, the fluid's
waist and edge, the cell's temperature, the two collision cross-sections and
the atoms' range are the best row of a fit of this model, solved on a radial
grid, to the run at rest: the fluid alone, the fluid over the fluid alone, and
its phase. Nothing is fitted to the tilted frames.

**One frame, one sign.** Every displacement on this page is in the lab frame,
at the cell exit, from the impurity's position at zero tilt, and positive
along the fluid's walk-off. The tilted fluid walks off by :math:`L\theta`. In
the experiment the two cameras are mirrored, so the impurity's measured
displacement is minus the centroid its own camera reports; the hole it digs
moves the same way in the fluid camera alone.
"""

import dataclasses
import functools
import importlib.metadata
import math
import time

import alkalichi.rates
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import cache_path, cached_run
from alkalichi.ballistic import plane_grid
from alkalichi.constants import (
    SPIN_EXCHANGE_CROSS_SECTION,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.nonlocal_chi import default_transport, two_beam_medium
from alkalichi.pumping import (
    DEFECT_INTENSITY_MIN,
    FLUID_INTENSITY_MIN,
    build_two_beam_table,
)
from matplotlib.animation import FuncAnimation
from NLSE import CNLSE, NonlocalChi, Splitting, detect_vortices
from scipy.constants import c, epsilon_0
from scipy.ndimage import gaussian_filter, label, uniform_filter
from scipy.special import gamma

matplotlib.style.use("NLSE.lkb")


# %%
# What the experiment hands you, and what the fit gives: the cell, the two
# beams and the vapour.

L_CELL = 20e-2  # m
POWER = 4.6586  # W, fluid (fitted; 4.5 nominal, 5 at most)
WAIST = 1.644e-3  # m, fluid, 1/e^2 intensity radius (fitted)
# The fluid's entrance is a super-Gaussian, intensity exp(-2 (r/w)^(2 order)).
ORDER = 1.01  # fitted
POWER2 = 100e-3  # W, impurity (measured)
WAIST2 = 156.75e-6  # m, impurity at the entrance (fitted)
TEMPERATURE = 145.78 + 273.15  # K (fitted)
FLUID_DETUNING = -3.6423e9  # Hz from D2 F=2 -> F'=3 (fitted)
DEFECT_DETUNING = 2.5036e9  # Hz from D1 F=2 -> F'=2 (fitted)
# The two collision cross-sections, in units of alkalichi's (fitted).
SPIN_EXCHANGE_SCALE = 2.0265
VELOCITY_CHANGING_SCALE = 0.93959
RANGE = 0.59017  # of the atoms' transport speed in alkalichi (fitted)
FLUID_TOP = 3e6  # W/m^2, top of the table's fluid intensities
# W/m^2, top of the table's impurity intensities: it self-traps to 6e7.
DEFECT_TOP = 3e8
POINTS_PER_DECADE = 32  # table nodes per decade of intensity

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


ID0 = 2 * POWER2 / (np.pi * WAIST2**2)  # peak input intensity of the impurity
TO_INTENSITY = 0.5 * c * epsilon_0  # |E|^2 to W/m^2
XI = 22e-6  # m, healing length 1/(k c_s) at the measured c_s
MRAD, MM, UM = 1e-3, 1e-3, 1e-6  # rad, m, m: the units the page prints and draws in


# %%
# The grid and the steps.

# The fluid's edge (2.7 mm) and its 0.8 mm walk-off leave 1.6 mm dark.
WINDOW = 10.24e-3  # m
N_PTS = 2048  # 5 um a point
# Field points per atoms' point along each axis (NonlocalChi's undersampling):
# the atoms answer over far more than 20 um. The impurity's filament does
# not, hence the solve on averaged intensities.
ATOMS_FACTOR = 4
RESTRICTION = "averaged"
SLAB = 0.5e-3  # m of cell per solve of the vapour
# m, Strang steps inside a slab: under the 20 um the split step allows here
SUBSTEP = SLAB / 28
# The fluid's walk-off at the largest measured tilt, against which the
# impurity's displacement is read.
WALKOFF = L_CELL * TILTS[-1]
VIEW = 3.5e-3  # m, half side of every image panel, lab frame
HOLE_VIEW = 0.9e-3  # m, half side of the hole's panels
# The ambient fluid, clear of the impurity and its wake: |y| between these,
# |x| under the last, in m.
AMBIENT = (400e-6, 700e-6, 300e-6)
SMOOTH_PIXELS = 3  # smallest box filter, in pixels
MASK_BOX = 3 * XI  # m, half side of the vortex detector's intensity box
# m from the fluid's centroid: inside its rim, whose dark side winds at random
COUNT_RADIUS = 2.0e-3
# Kept beside this file, one per tilt, under a digest of every input of the
# run and of the NLSE package's files: change one and the run is redone.
# Raise it when run() stores anew.
CACHE_FORMAT = 5
# The same for the fluid alone, which the tilt runs do not follow.
ALONE_FORMAT = 1

print(
    f"grid:     dx = {WINDOW / N_PTS * 1e6:.1f} um = {WINDOW / N_PTS / XI:.2f} xi, "
    f"{round(L_CELL / SLAB)} slabs, {round(SLAB / SUBSTEP)} substeps a slab, "
    f"atoms on every {ATOMS_FACTOR}th point ({RESTRICTION})"
)
print(
    f"tilts:    {TILTS[0] * 1e3:.2f} to {TILTS[-1] * 1e3:.2f} mrad = Mach "
    f"{TILTS[0] / CS_MEASURED:.2f} to {TILTS[-1] / CS_MEASURED:.2f}; walk-off "
    f"{WALKOFF * 1e3:.2f} mm at the last"
)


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


def super_gaussian(r, power, waist, order):
    """Return the field of a super-Gaussian beam of a given power.

    Its intensity is ``exp(-2 (r / waist)^(2 order))`` times its peak, which
    carries ``power``: ``power order 2^(1 / order) / (pi waist^2
    Gamma(1 / order))``. Order 1 is the Gaussian.

    Args:
        r (ndarray): Radius in m.
        power (float): The beam's power in W.
        waist (float): The 1/e^2 intensity radius in m.
        order (float): The super-Gaussian order of the field's exponent.

    Returns:
        ndarray: The complex field in V/m.
    """
    peak = power * order * 2 ** (1 / order) / (np.pi * waist**2 * gamma(1 / order))
    return np.sqrt(peak / TO_INTENSITY) * np.exp(-((r / waist) ** (2 * order))) + 0j


def displaced(intensity, shift, dx):
    """Return an image moved along x, periodic, by a Fourier phase.

    Args:
        intensity (ndarray): The image, rows along y and columns along x.
        shift (float): The displacement along x in m.
        dx (float): Pixel size in m.

    Returns:
        ndarray: The image moved by ``shift``.
    """
    kx = 2 * np.pi * np.fft.fftfreq(intensity.shape[1], dx)
    spectrum = np.fft.fft(intensity, axis=1) * np.exp(-1j * kx * shift)
    return np.fft.ifft(spectrum, axis=1).real


@functools.cache
def vapour():
    """Return the vapour's two-beam table and its transport at the fitted scales.

    Returns:
        tuple: alkalichi's table and the transport of its atoms.
    """
    # shortcut: alkalichi takes no spin-exchange cross-section, so its constant
    # is scaled while the table is built; pass it once alkalichi takes one.
    alkalichi.rates.SPIN_EXCHANGE_CROSS_SECTION = (
        SPIN_EXCHANGE_SCALE * SPIN_EXCHANGE_CROSS_SECTION
    )
    try:
        table = build_two_beam_table(
            TEMPERATURE,
            FLUID_DETUNING,
            DEFECT_DETUNING,
            fluid_range=(FLUID_INTENSITY_MIN, FLUID_TOP),
            defect_range=(DEFECT_INTENSITY_MIN, DEFECT_TOP),
            points_per_decade=POINTS_PER_DECADE,
        )
    finally:
        alkalichi.rates.SPIN_EXCHANGE_CROSS_SECTION = SPIN_EXCHANGE_CROSS_SECTION
    transport = default_transport(
        table,
        math.inf,
        velocity_changing_cross_section=(
            VELOCITY_CHANGING_SCALE * VELOCITY_CHANGING_CROSS_SECTION
        ),
    )
    # default_transport takes gamma_c = R_SE sigma_vc / sigma_SE with the
    # unscaled sigma_SE: undo the table's scaled R_SE.
    transport = dataclasses.replace(
        transport,
        rate=transport.rate / SPIN_EXCHANGE_SCALE,
        speed=RANGE * transport.speed,
    )
    return table, transport


def solver():
    """Return the coupled solver of the cell, on the grid of both beams.

    Returns:
        CNLSE: Fluid on the D2 line as the first component, impurity on the
        D1 line as the second; the medium is ``NonlocalChi``'s.
    """
    table, _ = vapour()
    simu = CNLSE(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=0,
        n12=0,
        V=None,
        L=L_CELL,
        NX=N_PTS,
        NY=N_PTS,
        wvl=table.wavelength["D2"],
    )
    simu.k2 = 2 * np.pi / table.wavelength["D1"]
    return simu


def launch(xx, yy, kx, impurity_power):
    """Return the two beams as they enter the cell.

    Args:
        xx (ndarray): Transverse x coordinates in m, as the fields.
        yy (ndarray): Transverse y coordinates in m, as the fields.
        kx (float): The fluid's transverse wavenumber in rad/m.
        impurity_power (float): The impurity's power in W.

    Returns:
        ndarray: Fluid and impurity fields in V/m, complex64.
    """
    r = np.hypot(xx, yy)
    fluid = super_gaussian(r, POWER, WAIST, ORDER) * np.exp(1j * kx * xx)
    impurity = super_gaussian(r, impurity_power, WAIST2, 1)
    return np.stack((fluid, impurity)).astype(np.complex64)


def propagated(simu, field):
    """Propagate both beams through the cell, slab after slab.

    Args:
        simu (CNLSE): The solver.
        field (ndarray): Both beams at the entrance, from ``launch``.

    Returns:
        tuple: The exit field as a numpy array, and the solver's own array.
    """
    medium = two_beam_medium(plane_grid(simu.X, simu.Y, math.inf), *vapour())
    out = NonlocalChi(
        medium, slab_length=SLAB, undersampling=ATOMS_FACTOR, restriction=RESTRICTION
    ).out_field(
        simu,
        field,
        L_CELL,
        normalize=False,
        delta_z=SUBSTEP,
        splitting=Splitting.STRANG,
    )
    return simu.to_numpy(out), out


def run_alone():
    """Propagate the fluid at rest without the impurity, the hole's reference.

    Returns:
        dict: ``field``, the fluid's exit field in V/m on the full grid,
        complex64, and ``intensity``, its intensity in W/m^2, float32.
    """
    simu = solver()
    exit_field, _ = propagated(simu, launch(simu.XX, simu.YY, 0.0, 0.0))
    return {
        "field": exit_field[0].astype(np.complex64),
        "intensity": (np.abs(exit_field[0]) ** 2 * TO_INTENSITY).astype(np.float32),
    }


def shed(simu, out, i_out):
    """Return the vortices of the fluid within ``COUNT_RADIUS`` of its
    centroid, taken over the whole window.

    Args:
        simu (CNLSE): The solver.
        out (Any): The solver's own exit array.
        i_out (ndarray): The fluid's exit intensity.

    Returns:
        tuple: The positions in m and the charges of those counted, and the
        fluid's centroid along x in m.
    """
    found = detect_vortices(simu, out, MASK_BOX)
    weight = i_out / i_out.sum()
    x0, y0 = float((weight * simu.XX).sum()), float((weight * simu.YY).sum())
    near = (found.planes == 0) & (
        np.hypot(found.positions[:, 0] - x0, found.positions[:, 1] - y0) < COUNT_RADIUS
    )
    return found.positions[near], found.charges[near], x0


def run(tilt):
    """Propagate fluid and impurity at one tilt and image the exit.

    Args:
        tilt (float):
            The fluid's tilt k_x/k0 in rad; rounded so its phase ramp closes on
            the grid.

    Returns:
        dict: The tilt run, the impurity's centroid and r50, the hole's
        emptiness and radius, the vortices near the fluid's centroid, the
        fluid's centroid, both transmissions and the five image panels.
    """
    simu = solver()
    kx = 2 * np.pi / WINDOW * round(tilt * simu.k * WINDOW / (2 * np.pi))
    ay, ay_max, ax_max = AMBIENT
    ambient = (np.abs(simu.YY) > ay) & (np.abs(simu.YY) < ay_max)
    ambient &= np.abs(simu.XX) < ax_max
    t0 = time.perf_counter()
    field = launch(simu.XX, simu.YY, kx, POWER2)
    exit_field, out = propagated(simu, field)
    fluid, impurity = exit_field[0], exit_field[1]
    i_out = np.abs(fluid) ** 2 * TO_INTENSITY
    # The vapour has no wall here, so the tilted fluid alone is the one at rest
    # moved by its walk-off.
    alone = cached_run(alone_cache_path(), run_alone)
    i_alone = displaced(alone["intensity"], L_CELL * kx / simu.k, simu.delta_X)
    rho = i_out / i_out[ambient].mean()
    i_imp = np.abs(impurity) ** 2 * TO_INTENSITY
    j, i = brightest(i_imp)
    eta, r_hole, ratio = hole(i_out, i_alone, (j, i), simu.delta_X)
    positions, charge, fluid_x = shed(simu, out, i_out)
    power = (np.abs(exit_field) ** 2).sum(axis=(-2, -1)) / (np.abs(field) ** 2).sum(
        axis=(-2, -1)
    )
    crop = np.abs(simu.X) < VIEW
    view = np.ix_(crop, crop)
    result = {
        "tilt": kx / simu.k,
        "x": centroid(i_imp, simu.XX, simu.YY),
        "r50": half_power_radius(i_imp, (j, i), simu.delta_X),
        "eta": eta,
        "r_hole": r_hole,
        "vx": positions[:, 0],
        "vy": positions[:, 1],
        "charge": charge,
        "fluid_x": fluid_x,
        "fluid_T": float(power[0]),
        "imp_T": float(power[1]),
        "fluid_rho": rho[view].astype(np.float32),
        "fluid_phi": np.angle(fluid * np.exp(-1j * kx * simu.XX))[view].astype(
            np.float32
        ),
        "hole": ratio[view].astype(np.float32),
        "imp_rho": (i_imp / ID0)[view].astype(np.float32),
        "imp_phi": np.angle(impurity)[view].astype(np.float32),
    }
    print(
        f"tilt {result['tilt'] / MRAD:.2f} mrad = "
        f"Mach {result['tilt'] / CS_MEASURED:.2f}: "
        f"{len(charge)} vortices, x = {result['x'] / UM:+.0f} um, "
        f"r50 = {result['r50'] / UM:.0f} um, fluid left {eta:.1e}, "
        f"hole {r_hole / UM:.0f} um, T fluid {result['fluid_T']:.4f}, "
        f"T impurity {result['imp_T']:.4f}, {time.perf_counter() - t0:.1f} s"
    )
    return result


# alkalichi's commit as uv installed it: a repin redoes the runs. With the
# restriction's name, it is what the digests take that is no number.
ALKALICHI_BUILD = (
    importlib.metadata.distribution("alkalichi").read_text("direct_url.json") or ""
).encode()
RUN_CONTEXT = ALKALICHI_BUILD + RESTRICTION.encode()
# Every constant the fluid's propagation depends on, then those of the pair
# and of what is read on its exit, for the digests of the cache paths.
MODEL_INPUTS = (
    *(CACHE_FORMAT, L_CELL, POWER, WAIST, ORDER, TEMPERATURE, FLUID_DETUNING),
    *(DEFECT_DETUNING, SPIN_EXCHANGE_SCALE, VELOCITY_CHANGING_SCALE, RANGE),
    *(
        FLUID_TOP,
        DEFECT_TOP,
        POINTS_PER_DECADE,
        WINDOW,
        N_PTS,
        SLAB,
        SUBSTEP,
        ATOMS_FACTOR,
    ),
)
RUN_INPUTS = (
    *(*MODEL_INPUTS, POWER2, WAIST2, CENTROID_DISC, R50_DISC, VIEW, *AMBIENT),
    *(RATIO_SIGMA, HOLE_LEVEL, HOLE_DISC, XI, MASK_BOX, COUNT_RADIUS, SMOOTH_PIXELS),
)


def tilt_cache_path(tilt):
    """Return where the run at this tilt is kept, under a digest of its inputs.

    Args:
        tilt (float): The fluid's tilt in rad.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    return cache_path("vortex_shedding", (tilt, *RUN_INPUTS), RUN_CONTEXT)


def alone_cache_path():
    """Return where the fluid alone at rest is kept.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    return cache_path(
        "vortex_shedding_alone", (ALONE_FORMAT, *MODEL_INPUTS), RUN_CONTEXT
    )


# %%
# The scan, as in the experiment: one propagation at rest and one at each
# measured tilt, imaged at z = L, each beside the fluid propagated alone.

runs = [cached_run(tilt_cache_path(tilt), run, tilt) for tilt in (0.0, *TILTS)]
tilts = np.array([r["tilt"] for r in runs])
betas = tilts / CS_MEASURED
counts = np.array([len(r["charge"]) for r in runs])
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
    f"vortices {counts.tolist()}"
)
print(
    f"hole at rest: {r_holes[0] * 1e6:.0f} um (measured {R_HOLE_REST * 1e6:.0f} um); "
    f"fluid left at most {etas.max():.1e} (measured {ETA_MEASURED:.1e})"
)
print(
    f"transmission at rest: fluid {runs[0]['fluid_T']:.4f}, impurity "
    f"{runs[0]['imp_T']:.4f}; the fluid walks off {runs[-1]['fluid_x'] * 1e3:.2f} mm "
    f"at {tilts[-1] * 1e3:.2f} mrad (L tilt = {WALKOFF * 1e3:.2f} mm)"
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

ext = [-VIEW * 1e3, VIEW * 1e3] * 2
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
            r["vx"][keep] * 1e3,
            r["vy"][keep] * 1e3,
            s=90,
            facecolors="none",
            edgecolors=colour,
            lw=1.5,
        )
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_title(
        rf"$\theta = {r['tilt'] * 1e3:.2f}$ mrad, "
        rf"$\beta = {r['tilt'] / CS_MEASURED:.2f}$"
    )
    ax.set_xlabel("x (mm)")
axs[0].set_ylabel("y (mm)")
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
    ax.set_xlim(-HOLE_VIEW * 1e3, HOLE_VIEW * 1e3)
    ax.set_ylim(-HOLE_VIEW * 1e3, HOLE_VIEW * 1e3)
    ax.set_title(rf"$\theta = {r['tilt'] * 1e3:.2f}$ mrad")
    ax.set_xlabel("x (mm)")
axs[0].set_ylabel("y (mm)")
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
# How many vortices the fluid holds at the exit, within 2 mm of its centre,
# against the Mach number.

fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
ax.plot(betas, counts, "o-")
ax.set_xlabel(r"Mach number $\beta$ (measured sound speed)")
ax.set_ylabel("vortices at $z = L$")
plt.show()

# %%
# The impurity's displacement at the exit against the tilt, the model's
# curve beside the eight measured points. The fluid walks off along the dashed
# line.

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
    "top", functions=(lambda t: t * 1e-3 / CS_MEASURED, lambda b: b * CS_MEASURED * 1e3)
)
mach.set_xlabel(r"Mach number $\beta$ (measured sound speed)")
ax.legend()
plt.show()

# %%
# The scan, played: both fields, density and phase, at every tilt, on the
# same lab-frame window and colour scales. A shed vortex is a dark core in the
# fluid's density and a branch cut in its phase beside it.

PANELS = (
    ("fluid_rho", r"fluid density $\rho/\rho_\infty$", "gray", (0, 1.6)),
    ("imp_rho", "impurity intensity / launch peak", "gray", (0, 0.4)),
    ("fluid_phi", "fluid phase, tilt removed", "twilight_shifted", (-np.pi, np.pi)),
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
        rf"$\theta = {r['tilt'] / MRAD:.2f}$ mrad, "
        rf"$\beta = {r['tilt'] / CS_MEASURED:.2f}$, "
        rf"{len(r['charge'])} vortices"
    )
    return tuple(images.values())


fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.4), layout="constrained")
images = {}
for ax, (key, name, cmap, (low, high)) in zip(axs.flat, PANELS):
    images[key] = ax.imshow(
        runs[0][key], origin="lower", extent=ext, cmap=cmap, vmin=low, vmax=high
    )
    ax.set_title(name)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
# Bound at module level: sphinx-gallery embeds the Animation it finds in the
# example's namespace, and one that only exists inside a call is a still.
anim = FuncAnimation(
    fig, draw_frame, frames=len(runs), fargs=(runs, images, fig), interval=700
)
plt.show()
