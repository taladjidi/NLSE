r"""
Vortex shedding past a mobile impurity
======================================

A mobile impurity in a flowing superfluid of light, after
`Baker-Rasooli et al. <https://arxiv.org/abs/2512.09028>`_, against one tilt
scan of the LKB defect experiment, side by side: its fields are read from
``examples/data``.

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

**What is fitted.** The impurity's power is measured. The fluid's power, waist
and edge, the impurity's waist at the entrance, the two detunings, the cell's
temperature, the two collision cross-sections and the atoms' range are the best
row of a fit of this model, solved on a radial grid, to the run at rest: the
fluid alone, the fluid over the fluid alone, and its phase. Nothing is fitted
to the tilted frames.

**The beams' noise.** Both beams enter with the static intensity noise
measured on the reference-arm images of the setup, their parasitic fringes
taken out: a Gaussian pattern between 0.01 and 0.3 rad/um, 2.4 % rms with a
spectrum falling as :math:`k^{-2}` on the fluid, 3.1 % and :math:`k^{-2.8}` on
the impurity, the same draw at every tilt, each beam kept at its measured
power. The fit above was made without it. The atoms' quantum noise is left
out: it is negligible in these continuous-wave images, exposed over tens of
microseconds.

**One frame, one sign.** Every position on this page is in the lab frame, at
the cell exit, from the impurity's brightest point at zero tilt, and positive
along the fluid's walk-off. The tilted fluid walks off by :math:`L\theta`. In
the experiment the impurity's camera is mirrored against the fluid's; the
data file holds its images registered onto the fluid camera's pixels.
"""

import dataclasses
import functools
import importlib.metadata
import math
import time

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import (
    OUTPUT_DIR,
    VELOCITY_CHANGING_CROSS_SECTION,
    cache_path,
    cached_run,
)
from alkalichi.ballistic import plane_grid
from alkalichi.constants import SPIN_EXCHANGE_CROSS_SECTION
from alkalichi.nonlocal_chi import default_transport, two_beam_medium
from alkalichi.pumping import (
    DEFECT_INTENSITY_MIN,
    FLUID_INTENSITY_MIN,
    build_two_beam_table,
)
from matplotlib.animation import FuncAnimation
from NLSE import CNLSE, NonlocalChi, Splitting
from PhaseUtils.vortices import detect_vortices
from scipy.constants import c, epsilon_0
from scipy.ndimage import gaussian_filter, label, uniform_filter
from scipy.special import gamma

matplotlib.style.use(_figures.STYLE)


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
# Spin-exchange scale: units of alkalichi's default; velocity-changing scale:
# units of VELOCITY_CHANGING_CROSS_SECTION (2.5e-17 m^2) (both fitted).
SPIN_EXCHANGE_SCALE = 2.0265
VELOCITY_CHANGING_SCALE = 0.93959
RANGE = 0.59017  # of the atoms' transport speed in alkalichi (fitted)
FLUID_TOP = 3e6  # W/m^2, top of the table's fluid intensities
# W/m^2, top of the table's impurity intensities: it self-traps to 6e7, where
# chi on alkalichi's default 15 velocity classes is within 1 % of 385 classes'.
DEFECT_TOP = 1e8
POINTS_PER_DECADE = 32  # table nodes per decade of intensity
# The beams' static intensity noise, read on the reference-arm frames of the
# scan's runs (ref_arm_fluid.npy, ref_arm_defect.npy) with their parasitic
# fringes taken out: a Gaussian pattern in this band.
NOISE_BAND = (0.01e6, 0.3e6)  # rad/m
# Each beam's rms of I / <I> - 1, the slope of its 2D spectrum in k, and the
# seed of its draw (any integer: it only fixes the pattern).
NOISE = {"fluid": (0.024, -2.0, 1809), "impurity": (0.031, -2.8, 1810)}
SLOPE_BAND = (0.04e6, 0.3e6)  # rad/m, where the slopes were read
SLOPE_TOLERANCE = 0.15  # of the slope, the self-check's
RMS_TOLERANCE = 1e-6  # relative, of the rms, the self-check's
BAND_LEAK = 1e-12  # of a pattern's power, the most allowed outside NOISE_BAND

# %%
# What the experiment measured: one tilt scan of the LKB defect experiment
# (unpublished, run 08291809). The fluid's tilt at twelve frames of the scan,
# from the shift of the fluid alone's spectrum against the frame at rest; its
# fields at rest and at those frames are in DATA, with the tilts.

TILTS = (
    np.array(
        [
            0.297,
            1.015,
            1.228,
            1.469,
            1.641,
            1.852,
            2.033,
            2.173,
            2.934,
            3.367,
            3.843,
            4.308,
        ]
    )
    * 1e-3
)  # rad
DATA = OUTPUT_DIR.parent / "data" / "shedding_exit_fields_08291809.npz"
R50_EXIT = 68.9e-6  # m, the impurity's half-power radius at the exit, zero tilt
CS_MEASURED = 5.69e-3  # sound speed from a quench, as a tilt in rad
# The impurity's r50 is taken within 400 um of its brightest point.
R50_DISC = 400e-6  # m
RATIO_SIGMA = 13.8e-6  # m, two camera pixels
# The hole: the fluid camera's image over the defect-free fluid's, both
# smoothed over RATIO_SIGMA, below HOLE_LEVEL; its radius, the disc of its area.
HOLE_LEVEL = 0.5  # fluid over defect-free fluid
HOLE_DISC = R50_EXIT / 2  # m, where the fluid left in the hole is read


ID0 = 2 * POWER2 / (np.pi * WAIST2**2)  # peak input intensity of the impurity
TO_INTENSITY = 0.5 * c * epsilon_0  # |E|^2 to W/m^2
XI = 22e-6  # m, healing length 1/(k c_s) at the measured c_s
MRAD, MM, UM = 1e-3, 1e-3, 1e-6  # rad, m, m: the units the page prints and draws in
K_D2 = 2 * np.pi / 780.241e-9  # rad/m, the fluid's wavenumber (87Rb D2, Steck)


# %%
# The grid and the steps.

# The fluid's edge (2.7 mm) and its 0.9 mm walk-off leave 1.6 mm dark.
WINDOW = 10.24e-3  # m
N_PTS = 2048  # 5 um a point
# Field points per atoms' point along each axis (NonlocalChi's undersampling):
# the atoms answer over far more than 20 um. The impurity's filament does
# not, hence the solve on averaged intensities.
ATOMS_FACTOR = 4
RESTRICTION = "averaged"
SLAB = 0.5e-3  # m of cell per solve of the vapour
# m, Strang steps inside a slab: half as long moves the field by 4e-5 (L2) in 6 mm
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
# How both sides are drawn and read on the experiment's window.
IMPURITY_LEVEL = 0.1  # of its maximum: the impurity's position is its centroid above
DENSITY_TOP = 1.6  # rho / rho_inf at the top of the density scale
VORTICITY_RANGE = 0.3  # c_s / xi, half the vorticity's colour scale
STREAM_STEP = 30e-6  # m, between the points the streamlines start from
FLOW_RING = 2 * XI  # m, width of the ring the flow at the impurity is read on
UPSTREAM_GAP = 2 * R50_EXIT  # m between the impurity and the momentum maps' region
K_PAD = 512  # points of the momentum maps' zero-padded transform
K_VIEW = 2.5  # 1/xi, half side of the momentum maps
K_RING = (0.3, 2.5)  # 1/xi, the ring the polar insets sum over
K_FLOOR = -5  # decades below the peak where the momentum maps are black
ANGLE_BINS = 48  # directions of the polar insets
PICKS = [0, 5, 8, 10, 12]  # frames of (a) and (b)
K_PICKS = [0, 8, 10, 12]  # of (e)
HOLE_PICKS = [0, 9, 12]  # of the hole's figure
VORTEX_COLOURS = {1: "C0", -1: "C1"}  # the circles of the two charges, off the cycle
VORTEX_SIZE = 10  # points^2, the circles' area
VORTEX_EDGE = 0.6  # points, the circles' line width
IMPURITY_COLOUR = "C2"  # the impurity's contour, forestgreen in the cycle
CHECK_POINTS = 96  # pixels a side of the self-check's window
CHECK_VORTEX = (5 * XI, -3 * XI)  # m, where the self-check puts its vortex
# The animation's panels, and the colour map and range of each quantity.
PANELS = (
    ("experiment", "density"),
    ("model", "density"),
    ("experiment", "phase"),
    ("model", "phase"),
)
SCALES = {
    "density": ("gray", (0, DENSITY_TOP)),
    "phase": ("twilight_shifted", (-np.pi, np.pi)),
}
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


def displaced(image, shift, dx):
    """Return an image moved along x, periodic, by a Fourier phase.

    Args:
        image (ndarray): The image, rows along y and columns along x.
        shift (float): The displacement along x in m.
        dx (float): Pixel size in m.

    Returns:
        ndarray: The image moved by ``shift``, complex.
    """
    kx = 2 * np.pi * np.fft.fftfreq(image.shape[1], dx)
    spectrum = np.fft.fft(image, axis=1) * np.exp(-1j * kx * shift)
    return np.fft.ifft(spectrum, axis=1)


@functools.cache
def vapour():
    """Return the vapour's two-beam table and its transport at the fitted scales.

    Returns:
        tuple: alkalichi's table and the transport of its atoms.
    """
    table = build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        spin_exchange_cross_section=SPIN_EXCHANGE_SCALE * SPIN_EXCHANGE_CROSS_SECTION,
        fluid_range=(FLUID_INTENSITY_MIN, FLUID_TOP),
        defect_range=(DEFECT_INTENSITY_MIN, DEFECT_TOP),
        points_per_decade=POINTS_PER_DECADE,
    )
    transport = default_transport(
        table,
        math.inf,
        velocity_changing_cross_section=(
            VELOCITY_CHANGING_SCALE * VELOCITY_CHANGING_CROSS_SECTION
        ),
    )
    return table, dataclasses.replace(transport, speed=RANGE * transport.speed)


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


def intensity_noise(rms, slope, seed):
    """Return one beam's static pattern of relative intensity noise on the grid.

    A real Gaussian field whose Fourier amplitude goes as k^(slope / 2) inside
    NOISE_BAND and is zero outside, so of zero mean.

    Args:
        rms (float): Its rms over the grid.
        slope (float): The slope of its 2D spectrum in k.
        seed (int): The seed of the draw.

    Returns:
        ndarray: I / <I> - 1, float64, shape (N_PTS, N_PTS).
    """
    k = 2 * np.pi * np.fft.fftfreq(N_PTS, WINDOW / N_PTS)
    kk = np.hypot(*np.meshgrid(k, k))
    inside = (kk >= NOISE_BAND[0]) & (kk <= NOISE_BAND[1])
    amplitude = np.where(inside, kk, 1.0) ** (slope / 2) * inside
    rng = np.random.default_rng(seed)
    draw = rng.standard_normal(kk.shape) + 1j * rng.standard_normal(kk.shape)
    delta = np.fft.ifft2(amplitude * draw).real
    return rms * delta / np.sqrt(np.mean(delta**2))


def with_noise(beam, name):
    """Return a beam's field with its intensity noise, at the beam's own power.

    Over a beam a few of the pattern's cells wide the pattern's mean is not
    zero: the measured power is the noisy beam's, so the field is scaled back.

    Args:
        beam (ndarray): The beam's field without noise, of nonzero power.
        name (str): Its key in NOISE.

    Returns:
        ndarray: The field with the noise, as ``beam``.
    """
    noisy = beam * np.sqrt(1 + intensity_noise(*NOISE[name]))
    return noisy * np.sqrt(np.sum(np.abs(beam) ** 2) / np.sum(np.abs(noisy) ** 2))


def launch(xx, yy, kx, impurity_power):
    """Return the two beams as they enter the cell, with their intensity noise.

    The noise is drawn on the lab grid, the same at every tilt.

    Args:
        xx (ndarray): Transverse x coordinates in m, as the fields.
        yy (ndarray): Transverse y coordinates in m, as the fields.
        kx (float): The fluid's transverse wavenumber in rad/m.
        impurity_power (float): The impurity's power in W.

    Returns:
        ndarray: Fluid and impurity fields in V/m, complex64.
    """
    r = np.hypot(xx, yy)
    fluid = with_noise(super_gaussian(r, POWER, WAIST, ORDER), "fluid")
    # At unit power first: the fluid alone has no impurity to scale back to.
    impurity = with_noise(super_gaussian(r, 1.0, WAIST2, 1), "impurity")
    impurity *= np.sqrt(impurity_power)
    return np.stack((fluid * np.exp(1j * kx * xx), impurity)).astype(np.complex64)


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
        tuple: The charges of those counted, and the fluid's centroid along x
        in m.
    """
    width, height = (float(e) for e in simu.window)
    found = detect_vortices(
        simu.to_numpy(out),
        MASK_BOX,
        spacing=(width / simu.NX, height / simu.NY),
        origin=(-width / 2, -height / 2),
        periodic=True,
    )
    weight = i_out / i_out.sum()
    x0, y0 = float((weight * simu.XX).sum()), float((weight * simu.YY).sum())
    near = (found.planes == 0) & (
        np.hypot(found.positions[:, 0] - x0, found.positions[:, 1] - y0) < COUNT_RADIUS
    )
    return found.charges[near], x0


def run(tilt):
    """Propagate fluid and impurity at one tilt and image the exit.

    Args:
        tilt (float):
            The fluid's tilt k_x/k0 in rad; rounded so its phase ramp closes on
            the grid.

    Returns:
        dict: The tilt run, the impurity's r50, the hole's emptiness and
        radius, the charges of the vortices near the fluid's centroid, the
        fluid's centroid, both transmissions and the four image panels.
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
    i_alone = displaced(alone["intensity"], L_CELL * kx / simu.k, simu.delta_X).real
    rho = i_out / i_out[ambient].mean()
    i_imp = np.abs(impurity) ** 2 * TO_INTENSITY
    j, i = brightest(i_imp)
    eta, r_hole, ratio = hole(i_out, i_alone, (j, i), simu.delta_X)
    charge, fluid_x = shed(simu, out, i_out)
    power = (np.abs(exit_field) ** 2).sum(axis=(-2, -1)) / (np.abs(field) ** 2).sum(
        axis=(-2, -1)
    )
    crop = np.abs(simu.X) < VIEW
    view = np.ix_(crop, crop)
    result = {
        "tilt": kx / simu.k,
        "r50": half_power_radius(i_imp, (j, i), simu.delta_X),
        "eta": eta,
        "r_hole": r_hole,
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
    }
    print(
        f"tilt {result['tilt'] / MRAD:.2f} mrad = "
        f"Mach {result['tilt'] / CS_MEASURED:.2f}: "
        f"{len(charge)} vortices, "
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
    *(VELOCITY_CHANGING_CROSS_SECTION,),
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
    *(*NOISE_BAND, *(value for beam in NOISE.values() for value in beam)),
)
RUN_INPUTS = (
    *(*MODEL_INPUTS, POWER2, WAIST2, R50_DISC, VIEW, *AMBIENT),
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


def relative(field, ref):
    """Return a field relative to the fluid alone at the same tilt.

    The fluid alone carries the tilt's carrier and its own wavefront
    curvature, which hide the impurity's doing in the phase: its phase is
    taken off, as the experiment's holograms allow.

    Args:
        field (ndarray): The fluid's field with the impurity.
        ref (ndarray): The fluid alone's, on the same pixels.

    Returns:
        ndarray: ``field`` times the fluid alone's phase conjugate.
    """
    return field * np.conj(ref) / np.abs(ref)


def measured():
    """Return the experiment's thirteen frames, from ``DATA``.

    Returns:
        list of dict: One per frame, rest first, as ``modelled`` returns.
    """
    data = np.load(DATA)
    x, y = data["x"], data["y"]
    dx = float(x[1] - x[0])
    fluid = data["fluid_re"].astype(np.float32) + 1j * data["fluid_im"]
    ref = data["ref_re"].astype(np.float32) + 1j * data["ref_im"]
    sigma = (0, RATIO_SIGMA / dx, RATIO_SIGMA / dx)
    ratio = gaussian_filter(np.abs(fluid) ** 2, sigma) / gaussian_filter(
        np.abs(ref) ** 2, sigma
    )
    return [
        {
            "psi": relative(f, r),
            "ratio": q,
            "impurity": i.astype(np.float32),
            "tilt": float(t),
            "x": x,
            "y": y,
            "dx": dx,
        }
        for f, r, q, i, t in zip(fluid, ref, ratio, data["impurity"], data["tilt"])
    ]


def modelled(r, alone, x, y):
    """Return one model run on the experiment's window.

    Args:
        r (dict): A tilt run, as ``run`` returns it.
        alone (ndarray): The fluid alone's exit field at rest, on the full grid.
        x (ndarray): The experiment's window along x, in m.
        y (ndarray): Along y, in m.

    Returns:
        dict: ``psi``, the fluid relative to the fluid alone, of modulus
        the root of rho / rho_inf; ``ratio``, the hole's smoothed
        ratio; ``impurity``, the impurity's intensity; ``tilt`` in rad; the
        window's ``x`` and ``y`` and its pixel ``dx``, in m.
    """
    dx = WINDOW / N_PTS
    n = r["fluid_rho"].shape[0]
    axis = (np.arange(n) - n // 2) * dx
    crop = slice(N_PTS // 2 - n // 2, N_PTS // 2 + n // 2 + 1)
    # No wall: the fluid alone at this tilt is the one at rest moved by its
    # walk-off, times the carrier fluid_phi has had taken off.
    ref = displaced(alone[crop], L_CELL * r["tilt"], dx)[:, crop]
    psi = relative(np.sqrt(r["fluid_rho"]) * np.exp(1j * r["fluid_phi"]), ref)
    cols = (axis >= x[0]) & (axis <= x[-1])
    rows = (axis >= y[0]) & (axis <= y[-1])
    window = np.ix_(rows, cols)
    return {
        "psi": psi[window],
        "ratio": r["hole"][window],
        "impurity": r["imp_rho"][window],
        "tilt": float(r["tilt"]),
        "x": axis[cols],
        "y": axis[rows],
        "dx": dx,
    }


def disc(shape, centre, radius):
    """Return the pixels within ``radius`` pixels of ``centre``.

    Args:
        shape (tuple of int): The image's shape.
        centre (tuple of int): Row and column.
        radius (float): In pixels.

    Returns:
        ndarray: A boolean mask.
    """
    yy, xx = np.indices(shape)
    return np.hypot(xx - centre[1], yy - centre[0]) < radius


def current(frame):
    """Return the fluid's current relative to the fluid alone, plus the tilt.

    In rad of tilt times rho. ``relative`` took the fluid alone's phase off,
    its carrier and its own expansion flow; only the carrier, the tilt, is
    added back.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        tuple of ndarray: Its x and y components.
    """
    psi = frame["psi"]
    gy, gx = np.gradient(psi, frame["dx"])
    jx = (np.conj(psi) * gx).imag / K_D2 + frame["tilt"] * np.abs(psi) ** 2
    return jx, (np.conj(psi) * gy).imag / K_D2


def vorticity(jx, jy, dx):
    """Return the curl of a current, in units of c_s / xi.

    Args:
        jx (ndarray): The current along x, as ``current`` returns it.
        jy (ndarray): Along y.
        dx (float): Pixel size in m.

    Returns:
        ndarray: The curl times ``XI / CS_MEASURED``.
    """
    curl = np.gradient(jy, dx, axis=1) - np.gradient(jx, dx, axis=0)
    return curl * XI / CS_MEASURED


def impurity_flow(frame):
    """Return the fluid's velocity along x about the impurity, over c_s.

    Relative to the fluid alone, plus the tilt, as ``current`` gives it.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        float: The sum of the current over that of the density, on the ring
        ``FLOW_RING`` wide about the impurity's brightest point just outside
        the hole's radius.
    """
    centre = brightest(frame["impurity"])
    inner = hole_radius(frame)[0] / frame["dx"]
    shape = frame["psi"].shape
    ring = disc(shape, centre, inner + FLOW_RING / frame["dx"]) & ~disc(
        shape, centre, inner
    )
    jx, _ = current(frame)
    return float(jx[ring].sum() / (np.abs(frame["psi"][ring]) ** 2).sum()) / CS_MEASURED


def excitations(frame):
    """Return the momentum distribution of the fluid upstream of the impurity.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        tuple: |FFT|^2 over its peak, of the relative field more than
        ``UPSTREAM_GAP`` upstream of the impurity, Hann-apodised, centred; its
        wavenumbers times ``XI``.
    """
    centre = brightest(frame["impurity"])
    upstream = frame["x"] < frame["x"][centre[1]] - UPSTREAM_GAP
    psi = frame["psi"][:, upstream]
    psi = psi * np.outer(np.hanning(psi.shape[0]), np.hanning(psi.shape[1]))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(psi, (K_PAD, K_PAD)))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(K_PAD, frame["dx"])) * 2 * np.pi * XI
    return spectrum / spectrum.max(), k


def polar(spectrum, k):
    """Return a momentum distribution summed over ``K_RING``, by direction.

    Args:
        spectrum (ndarray): From ``excitations``.
        k (ndarray): Its wavenumbers times ``XI``.

    Returns:
        tuple: ``ANGLE_BINS + 1`` angles in rad, the loop closed, and the sums
        over their maximum.
    """
    kx, ky = np.meshgrid(k, k)
    ring = (np.hypot(kx, ky) > K_RING[0]) & (np.hypot(kx, ky) < K_RING[1])
    angle = np.arctan2(ky[ring], kx[ring])
    bins = ((angle + np.pi) / (2 * np.pi) * ANGLE_BINS).astype(int) % ANGLE_BINS
    weight = np.bincount(bins, spectrum[ring], ANGLE_BINS)
    angles = (np.arange(ANGLE_BINS + 1) + 0.5) * 2 * np.pi / ANGLE_BINS - np.pi
    return angles, np.append(weight, weight[0]) / weight.max()


def window_vortices(frame):
    """Return the vortices of the fluid on the window.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        tuple: Their positions in m on the window's axes, and their charges.
    """
    ny, nx = frame["psi"].shape
    dx = frame["dx"]
    width, height = nx * dx, ny * dx
    found = detect_vortices(
        frame["psi"].astype(np.complex64),
        MASK_BOX,
        spacing=(dx, dx),
        origin=(-width / 2, -height / 2),
        periodic=True,
    )
    # The detector's grid is centred and periodic: its windings across the
    # window's edges are none of the fluid's.
    half = np.array([nx, ny]) * dx / 2
    keep = np.all(np.abs(found.positions) < half - MASK_BOX, axis=1)
    origin = np.array([frame["x"][0], frame["y"][0]])
    return found.positions[keep] + origin + half, found.charges[keep]


def check_readings():
    """Check the vortex and vorticity readings on one vortex of charge +1.

    Raises:
        AssertionError: If ``window_vortices`` does not find it within a
        pixel with its charge, or ``vorticity`` is not positive at its core.
    """
    dx = XI / 4
    x = (np.arange(CHECK_POINTS) - CHECK_POINTS // 2) * dx
    xx, yy = np.meshgrid(x - CHECK_VORTEX[0], x - CHECK_VORTEX[1])
    r = np.hypot(xx, yy)
    psi = np.tanh(r / XI) * np.exp(1j * np.arctan2(yy, xx))
    frame = {"psi": psi, "tilt": 0.0, "x": x, "y": x, "dx": dx}
    positions, charges = window_vortices(frame)
    assert charges.tolist() == [1], charges
    assert np.all(np.abs(positions[0] - CHECK_VORTEX) < dx), positions
    core = np.unravel_index(np.argmin(r), r.shape)
    assert vorticity(*current(frame), dx)[core] > 0


def check_noise():
    """Check each beam's drawn noise against its measured rms and slope.

    Raises:
        AssertionError: If a pattern's rms is not the measured one, the slope
        of its spectrum over SLOPE_BAND is off it by SLOPE_TOLERANCE, or it
        holds power outside NOISE_BAND.
    """
    k = 2 * np.pi * np.fft.fftfreq(N_PTS, WINDOW / N_PTS)
    kk = np.hypot(*np.meshgrid(k, k))
    fitted = (kk >= SLOPE_BAND[0]) & (kk <= SLOPE_BAND[1])
    outside = (kk < NOISE_BAND[0]) | (kk > NOISE_BAND[1])
    for beam, (rms, slope, seed) in NOISE.items():
        delta = intensity_noise(rms, slope, seed)
        power = np.abs(np.fft.fft2(delta)) ** 2
        got = np.polyfit(np.log(kk[fitted]), np.log(power[fitted]), 1)[0]
        print(
            f"noise:    {beam} {np.sqrt(np.mean(delta**2)):.1%} rms, spectrum "
            f"k^{got:.2f} (measured k^{slope})"
        )
        assert math.isclose(np.sqrt(np.mean(delta**2)), rms, rel_tol=RMS_TOLERANCE)
        assert abs(got - slope) < SLOPE_TOLERANCE, (beam, got)
        assert power[outside].sum() < BAND_LEAK * power.sum(), (beam, "band")


def hole_radius(frame):
    """Return how wide and how empty the hole about the impurity is.

    The hole is the region of the ratio below ``HOLE_LEVEL`` that holds the
    ratio's least value within ``R50_DISC`` of the impurity's brightest point:
    at the larger tilts the impurity sits at the hole's upstream tip.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        tuple of float: The radius in m of the disc of the hole's area, and
        the ratio's mean within ``HOLE_DISC`` of that least value.
    """
    ratio, dx = frame["ratio"], frame["dx"]
    near = disc(ratio.shape, brightest(frame["impurity"]), R50_DISC / dx)
    smooth = uniform_filter(ratio, size=SMOOTH_PIXELS)
    centre = np.unravel_index(np.argmin(np.where(near, smooth, np.inf)), ratio.shape)
    regions, _ = label(ratio < HOLE_LEVEL)
    area = (regions == regions[centre]).sum() if regions[centre] else 0
    left = ratio[disc(ratio.shape, centre, HOLE_DISC / dx)].mean()
    return float(np.sqrt(area / np.pi) * dx), float(left)


def impurity_x(frame):
    """Return the impurity's position along x: its centroid above a level.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        float: The centroid in m of the intensity above ``IMPURITY_LEVEL`` of
        its maximum; the camera's diffuse light below it stays out.
    """
    intensity = frame["impurity"]
    weight = intensity * (intensity > IMPURITY_LEVEL * intensity.max())
    return float((weight.sum(axis=0) * frame["x"]).sum() / weight.sum())


def scan(frames):
    """Return what the page reads off every frame of one side.

    Args:
        frames (list of dict): From ``measured`` or ``modelled``, rest first.

    Returns:
        dict: ``beta``, the Mach numbers; ``shift``, the impurity's position
        from rest in m; ``flow``, ``impurity_flow``; ``r_hole`` and ``left``,
        ``hole_radius``; ``vortices``, ``window_vortices``; ``count``, how many.
    """
    x = np.array([impurity_x(f) for f in frames])
    holes = np.array([hole_radius(f) for f in frames])
    vortices = [window_vortices(f) for f in frames]
    return {
        "beta": np.array([f["tilt"] for f in frames]) / CS_MEASURED,
        "shift": x - x[0],
        "flow": np.array([impurity_flow(f) for f in frames]),
        "r_hole": holes[:, 0],
        "left": holes[:, 1],
        "vortices": vortices,
        "count": np.array([len(charges) for _, charges in vortices]),
    }


def extent(frame):
    """Return a frame's window for ``imshow``, in mm.

    Args:
        frame (dict): From ``measured`` or ``modelled``.

    Returns:
        list of float: Left, right, bottom, top.
    """
    return [
        frame["x"][0] / MM,
        frame["x"][-1] / MM,
        frame["y"][0] / MM,
        frame["y"][-1] / MM,
    ]


def draw_vortices(ax, positions, charges):
    """Circle vortices on a panel, by the sign of their charge.

    Args:
        ax (Axes): The panel, in mm.
        positions (ndarray): From ``window_vortices``.
        charges (ndarray): Their charges.
    """
    for sign, colour in VORTEX_COLOURS.items():
        keep = charges == sign
        ax.scatter(
            positions[keep, 0] / MM,
            positions[keep, 1] / MM,
            s=VORTEX_SIZE,
            facecolors="none",
            edgecolors=colour,
            lw=VORTEX_EDGE,
        )


def draw_impurity(ax, frame):
    """Draw the impurity's half-maximum contour on a panel.

    Args:
        ax (Axes): The panel, in mm.
        frame (dict): From ``measured`` or ``modelled``.
    """
    ax.contour(
        frame["impurity"],
        levels=[frame["impurity"].max() / 2],
        origin="lower",
        extent=extent(frame),
        colors=IMPURITY_COLOUR,
    )


# %%
# The scan, as in the experiment: one propagation at rest and one at each
# measured tilt, imaged at z = L, each beside the fluid propagated alone. Then
# both sides on the experiment's window, about the impurity at rest, each
# field relative to the fluid alone at its tilt; the experiment's are in
# ``examples/data``, reduced from the lab's fields. The vortex and vorticity
# readings are first checked on one vortex put by hand, and the beams' noise
# against its measured rms and spectrum.

check_readings()
check_noise()
runs = [cached_run(tilt_cache_path(tilt), run, tilt) for tilt in (0.0, *TILTS)]
alone = cached_run(alone_cache_path(), run_alone)["field"]
data = measured()
model = [modelled(r, alone, data[0]["x"], data[0]["y"]) for r in runs]
frames = {"experiment": data, "model": model}
read = {side: scan(side_frames) for side, side_frames in frames.items()}
r50_rest = {
    side: half_power_radius(f[0]["impurity"], brightest(f[0]["impurity"]), f[0]["dx"])
    for side, f in frames.items()
}
for side, s in read.items():
    print(
        f"{side}:\n  beta      {np.round(s['beta'], 2).tolist()}\n"
        f"  impurity from rest (um) {np.round(s['shift'] / UM).astype(int).tolist()}\n"
        f"  hole radius (um)        {np.round(s['r_hole'] / UM).astype(int).tolist()}\n"
        f"  fluid left in the hole at most {s['left'].max():.1e}\n"
        "  v_x / c_s about the impurity, relative to the fluid alone, plus beta "
        f"{np.round(s['flow'], 2).tolist()}\n"
        f"  vortices in the window  {s['count'].tolist()}\n"
        f"  exit r50 at rest {r50_rest[side] / UM:.0f} um"
    )
print(
    f"transmission at rest: fluid {runs[0]['fluid_T']:.4f}, impurity "
    f"{runs[0]['imp_T']:.4f}; the fluid walks off {runs[-1]['fluid_x'] / MM:.2f} mm "
    f"at {runs[-1]['tilt'] / MRAD:.2f} mrad (L tilt = {WALKOFF / MM:.2f} mm)"
)

# %%
# The measurement as the paper shows it: output images across the scan in
# (a), their vorticity in (b), the fluid's velocity at the impurity in (c),
# momentum distributions in (e).
#
# .. figure:: /img/papers/baker_rasooli_2025_shedding_fig2.png
#    :alt: Measured output images of the fluid at five flow speeds with their velocity fields, the impurity's velocity against the flow speed, its trajectory along the cell, and four momentum distributions.
#    :width: 100%
#
#    Fig. 2 of Baker-Rasooli et al., `arXiv:2512.09028
#    <https://arxiv.org/abs/2512.09028>`_, `CC BY 4.0
#    <https://creativecommons.org/licenses/by/4.0/>`_.
#
# The same quantities follow, the experiment and then the model. This run
# stops at the Mach number printed above, the paper's goes further. Below, for
# the paper's (a) and (b), one tilt a row: the fluid's density in the two left
# columns, the impurity's half-maximum contour in green, the vortices circled
# by their sign; then the vorticity of the current smoothed over a healing
# length, with its streamlines: the fluid's flow relative to the fluid alone,
# plus the tilt. At rest the streamlines leave the impurity on all sides; with
# the tilt a wake grows downstream and pairs leave it. The model sheds at a
# lower tilt than the experiment, and fewer vortices at the largest. Its
# impurity leaves the cell far narrower than the camera sees the lab's, the two
# r50 printed above.

fig, axs = plt.subplots(
    len(PICKS),
    4,
    figsize=(_figures.TWO_COLUMNS, 6.5),
    sharex=True,
    sharey=True,
    layout="constrained",
)
for row, k in enumerate(PICKS):
    for col, side in enumerate(frames):
        f = frames[side][k]
        ax = axs[row, col]
        density = ax.imshow(
            np.abs(f["psi"]) ** 2,
            cmap="gray",
            origin="lower",
            extent=extent(f),
            vmin=0,
            vmax=DENSITY_TOP,
        )
        draw_impurity(ax, f)
        draw_vortices(ax, *read[side]["vortices"][k])
        ax.set_title(rf"{side}, $\beta = {read[side]['beta'][k]:.2f}$")
        jx, jy = (gaussian_filter(j, XI / f["dx"]) for j in current(f))
        ax = axs[row, col + 2]
        curl = ax.imshow(
            vorticity(jx, jy, f["dx"]),
            cmap="RdBu_r",
            origin="lower",
            extent=extent(f),
            vmin=-VORTICITY_RANGE,
            vmax=VORTICITY_RANGE,
        )
        step = max(1, round(STREAM_STEP / f["dx"]))
        ax.streamplot(
            f["x"][::step] / MM,
            f["y"][::step] / MM,
            jx[::step, ::step],
            jy[::step, ::step],
            color="k",
            linewidth=0.4,
            arrowsize=0.5,
        )
        ax.set_xlim(extent(f)[:2])
        ax.set_ylim(extent(f)[2:])
        ax.set_title(rf"{side} vorticity, $\beta = {read[side]['beta'][k]:.2f}$")
for ax in axs[-1]:
    ax.set_xlabel("x (mm)")
for ax in axs[:, 0]:
    ax.set_ylabel("y (mm)")
_figures.letter_panels(axs[:, 0])
fig.colorbar(
    density, ax=axs[:, :2], location="bottom", shrink=0.5, label=r"$\rho/\rho_\infty$"
)
fig.colorbar(
    curl,
    ax=axs[:, 2:],
    location="bottom",
    shrink=0.5,
    label=r"$\nabla\times\mathbf{v}$ ($c_s/\xi$)",
)
plt.show()

# %%
# (c) The fluid's velocity along x about the impurity, against the Mach number.
# The paper reads it at the impurity's maximum; there the hole is empty (the
# fluid left in it is printed above). So the page takes the density-weighted
# mean over a ring two healing lengths wide about the impurity, just outside
# the hole's radius. At the larger tilts the impurity sits at the hole's
# upstream tip, so the ring also crosses the wake and the bright rim. The
# velocity is relative to the fluid alone, plus the tilt: the fluid alone's
# own expansion flow is left out, on both sides. A fluid the impurity did
# not disturb would lie on the dashed line.

fig, ax = plt.subplots(layout="constrained")
for side, marker in zip(read, "so"):
    ax.plot(read[side]["beta"], read[side]["flow"], f"{marker}-", label=side)
ax.plot(
    read["model"]["beta"], read["model"]["beta"], "--", color="gray", label=r"$\beta$"
)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel(r"Mach number $\beta$ (measured sound speed)")
ax.set_ylabel(r"$(v_x - v_x^{\mathrm{alone}})/c_s + \beta$ about the impurity")
ax.legend()
plt.show()

# %%
# The paper's (e): the fluid's momentum distribution upstream of the
# impurity, on a log scale, from twice the impurity's measured exit r50
# before it to the window's edge; the inset sums it by direction over the ring
# the axes' range spans.
# The momentum is the field's relative to the fluid alone, so the flow far
# away sits at the centre. On both sides a crescent of sound waves grows
# upstream with the Mach number; the model's is brighter and lies further out.

fig, axs = plt.subplots(
    2,
    len(K_PICKS),
    figsize=(_figures.TWO_COLUMNS, 3.7),
    sharex=True,
    sharey=True,
    layout="constrained",
)
for row, side in enumerate(frames):
    for col, k in enumerate(K_PICKS):
        spectrum, kk = excitations(frames[side][k])
        ax = axs[row, col]
        shown = ax.imshow(
            np.log10(spectrum),
            cmap="gray",
            origin="lower",
            extent=[kk[0], kk[-1]] * 2,
            vmin=K_FLOOR,
            vmax=0,
        )
        ax.set_xlim(-K_VIEW, K_VIEW)
        ax.set_ylim(-K_VIEW, K_VIEW)
        ax.set_title(rf"{side}, $\beta = {read[side]['beta'][k]:.2f}$")
        inset = ax.inset_axes([0.6, 0.0, 0.4, 0.4], projection="polar")
        inset.plot(*polar(spectrum, kk))
        inset.set_xticklabels([])
        inset.set_yticklabels([])
        inset.grid(False)
for ax in axs[-1]:
    ax.set_xlabel(r"$k_x \xi$")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$k_y \xi$")
_figures.letter_panels(axs[:, 0])
fig.colorbar(shown, ax=axs, shrink=0.6, label=r"$\log_{10} |\tilde\psi(k)|^2$")
plt.show()

# %%
# The hole, as the fluid camera measures it: the fluid at the exit over the
# fluid alone, both smoothed, the experiment (a) and the model (b), the
# impurity's half-maximum contour in green. Black is empty: no fluid crosses
# the impurity. (c), the hole's radius against the tilt, read on both sides
# with one rule: the region below half that holds the ratio's least value
# near the impurity. It widens as the wake joins it; the model's is wider at
# every tilt.

fig, axs = plt.subplots(
    2,
    len(HOLE_PICKS) + 1,
    figsize=(_figures.TWO_COLUMNS, 3.2),
    layout="constrained",
)
for row, side in enumerate(frames):
    for ax, k in zip(axs[row], HOLE_PICKS):
        f = frames[side][k]
        shown = ax.imshow(
            f["ratio"], cmap="gray", origin="lower", extent=extent(f), vmin=0, vmax=1.2
        )
        draw_impurity(ax, f)
        ax.set_xlim(-HOLE_VIEW / MM, HOLE_VIEW / MM)
        ax.set_title(f"{side}\n" rf"$\theta = {f['tilt'] / MRAD:.2f}$ mrad")
    axs[row, 0].set_ylabel("y (mm)")
for ax in axs[-1, :-1]:
    ax.set_xlabel("x (mm)")
for ax in axs[:, :-1].flat:
    ax.label_outer()
fig.colorbar(shown, ax=axs[:, :-1], label="fluid / fluid alone")
# The radius takes the last column whole.
grid = axs[0, -1].get_gridspec()
for ax in axs[:, -1]:
    ax.remove()
ax = fig.add_subplot(grid[:, -1])
for side, marker in zip(read, "so"):
    tilt = read[side]["beta"] * CS_MEASURED
    ax.plot(tilt / MRAD, read[side]["r_hole"] / UM, f"{marker}-", label=side)
ax.set_xlabel(r"fluid tilt $\theta$ (mrad)")
ax.set_ylabel("hole radius (µm)")
ax.set_ylim(0, None)
ax.legend()
_figures.letter_panels([*axs[:, 0], ax])
plt.show()

# %%
# How many vortices the fluid holds at the exit on the window, against the
# Mach number. The model's first pair comes at :math:`\beta = 0.25`, the
# experiment's at 0.33; at the largest tilts the experiment holds more.

fig, ax = plt.subplots(layout="constrained")
for side, marker in zip(read, "so"):
    ax.plot(read[side]["beta"], read[side]["count"], f"{marker}-", label=side)
ax.set_xlabel(r"Mach number $\beta$ (measured sound speed)")
ax.set_ylabel("vortices at $z = L$")
ax.legend()
plt.show()

# %%
# The impurity's displacement at the exit against the tilt: the centroid of
# its intensity above a tenth of its maximum, from rest, on both sides. It
# moves upstream, against the fluid walking off along the dashed line. The
# model moves further than the experiment from :math:`\beta = 0.17` on, by 44
# to 118 um up to :math:`\beta = 0.52` and by 20 um at the largest. The lab's
# own analysis took the centroid of the whole frame, about two fifths of whose
# power lie below that tenth: it reads 602 um upstream at the largest tilt.

fig, ax = plt.subplots(layout="constrained")
for side, marker in zip(read, "so"):
    tilt = read[side]["beta"] * CS_MEASURED
    ax.plot(tilt / MRAD, read[side]["shift"] / UM, f"{marker}-", label=side)
tilts = read["model"]["beta"] * CS_MEASURED
ax.plot(tilts / MRAD, L_CELL * tilts / UM, "--", color="gray", label="fluid walk-off")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel(r"fluid tilt $\theta$ (mrad)")
ax.set_ylabel("impurity displacement at $z = L$ (µm)")
mach = ax.secondary_xaxis(
    "top",
    functions=(lambda t: t * MRAD / CS_MEASURED, lambda b: b * CS_MEASURED / MRAD),
)
mach.set_xlabel(r"Mach number $\beta$ (measured sound speed)")
mach.set_xticks([0, 0.2, 0.4, 0.6])
ax.legend()
plt.show()

# %%
# The scan, played: the fluid's density and its phase relative to the fluid
# alone, the experiment and the model side by side, at every tilt on the same
# window and colour scales. A shed vortex is a dark core in the density and
# the end of a branch cut in the phase. The density's gray scale runs from 0
# to 1.6 :math:`\rho_\infty`, the phase's cyclic one from :math:`-\pi` to
# :math:`\pi`.


def panel(frame, quantity):
    """Return what one panel of the animation shows of a frame.

    Args:
        frame (dict): From ``measured`` or ``modelled``.
        quantity (str): ``"density"`` or ``"phase"``.

    Returns:
        ndarray: rho / rho_inf, or the relative field's phase.
    """
    if quantity == "density":
        return np.abs(frame["psi"]) ** 2
    # The relative phase is set to zero on average: its constant is no one's.
    return np.angle(frame["psi"] * np.conj(frame["psi"].mean()))


def draw_frame(i, sides, images, fig):
    """Draw scan point ``i`` into the animation's four panels.

    Args:
        i (int): Index into the scan.
        sides (dict): Side to its frames, as ``frames``.
        images (dict): (side, quantity) to its ``AxesImage``.
        fig (Figure): The animation's figure, for its title.

    Returns:
        tuple: The artists drawn.
    """
    for (side, quantity), image in images.items():
        image.set_data(panel(sides[side][i], quantity))
    fig.suptitle(
        rf"experiment $\beta = {sides['experiment'][i]['tilt'] / CS_MEASURED:.2f}$, "
        rf"model $\beta = {sides['model'][i]['tilt'] / CS_MEASURED:.2f}$"
    )
    return tuple(images.values())


fig, axs = plt.subplots(
    2,
    2,
    figsize=(_figures.TWO_COLUMNS, 4.1),
    sharex=True,
    sharey=True,
    layout="constrained",
)
images = {}
for ax, (side, quantity) in zip(axs.flat, PANELS):
    cmap, (low, high) = SCALES[quantity]
    f = frames[side][0]
    images[side, quantity] = ax.imshow(
        panel(f, quantity),
        origin="lower",
        extent=extent(f),
        cmap=cmap,
        vmin=low,
        vmax=high,
    )
    ax.set_title(f"{side}, {quantity}")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.label_outer()
_figures.letter_panels(axs[:, 0])
draw_frame(0, frames, images, fig)
# Bound at module level: sphinx-gallery embeds the Animation it finds in the
# example's namespace, and one that only exists inside a call is a still.
anim = FuncAnimation(
    fig, draw_frame, frames=len(runs), fargs=(frames, images, fig), interval=700
)
plt.show()
