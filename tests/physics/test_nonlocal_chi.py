"""alkalichi's tier-2 chi(x, y) through NonlocalChi, in physical variables.

Skipped without alkalichi (``uv sync --group alkalichi``). The table is small
(3 Doppler classes, 3 intensity nodes) so that it builds in 2 s; the limits
checked hold at any size.
"""

import math
import re
import sys
import warnings
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import (
    AVAILABLE_BACKENDS,
    METAL_LAUNCH_ATOL,
    Ahead,
    as_numpy,
    elliptic_profile,
    skip_without_double,
)
from NLSE import (
    GPE,
    NLSE,
    ChiTable,
    NLSE_1d,
    NLSE_radial,
    NonlocalChi,
    Splitting,
    callbacks,
    progress,
)
from NLSE.callbacks import (
    DARK_SHARE,
    GPU_METHODS,
    NATIVE_METHOD,
    SLAB_MIDDLE,
    STRANG_ADVICE,
    _half_slab,
)
from NLSE.solvers.nlse import STEP_ROUNDOFF
from scipy.constants import c, epsilon_0

from . import test_chi_medium as chi_medium

ballistic = pytest.importorskip("alkalichi.ballistic")
nonlocal_chi = pytest.importorskip("alkalichi.nonlocal_chi")
pumping = pytest.importorskip("alkalichi.pumping")
reference = pytest.importorskip("alkalichi.reference")
jax = pytest.importorskip("jax")  # alkalichi's own dependency

TEMPERATURE = 423.15  # K; the owner regime, 150 C (alkalichi tests)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (alkalichi tests)
N_VELOCITY = 3  # Doppler nodes; the limits hold at any count
NODES = (1e3, 1e5)  # W/m^2; the table's first and last positive nodes
# W/V^2: I = c epsilon_0 |E|^2 / 2, the mean Poynting flux of E cos(wt)
# (Jackson, Classical Electrodynamics, 3rd ed., eq. 7.13)
INTENSITY_PER_E_SQ = c * epsilon_0 / 2
D2_WAVELENGTH = 780.241209686e-9  # m; Rb87 D2 vacuum wavelength, Steck Rb87 table 3
NX, NY = 32, 16  # unequal, so that chi read as [iy, ix] fails chi_map's shape check
WINDOW = (4e-3, 2e-3)  # m; square pixels of 125 um
WAIST = 0.7e-3  # m
LENGTH = 4e-3  # m; k Im chi(0) LENGTH is 1.19 e-folds of intensity
STEP = 5e-4  # m; 8 steps
SLAB_LENGTH = 1e-3  # m, 2 steps: slabs from 0, 1, 2 and 3 mm
SLABS = round(LENGTH / SLAB_LENGTH)
# Solves a run over LENGTH makes, a member: one a slab, and the first slab's
# previous chi, from the field the run starts from (alkalichi.reference.march).
SOLVES = SLABS + 1
# A weak beam's peak, W/m^2: 1e-6 of the first node, below which chi is linear
# in I down to chi(0), so V is i Im chi(0) to that fraction (measured 5.0e-7).
WEAK_PEAK = 1e-6 * NODES[0]
WEAK_V_RTOL = WEAK_PEAK / NODES[0]
STRONG_PEAK = 5e4  # W/m^2, between the nodes
DIM_PEAK = NODES[0]  # W/m^2, the dim member's peak
OPAQUE_BELOW = 1e4  # W/m^2, between DIM_PEAK and STRONG_PEAK: a slab dimmer is opaque
OPAQUE_DECADES = 6  # decades of power a slab loses under the opaque chi
K = 2 * math.pi / D2_WAVELENGTH  # 1/m; intensity goes as exp(-k Im chi z)
# Im chi of the opaque stand-in, 1: OPAQUE_DECADES decades of power a slab.
OPAQUE_IM_CHI = OPAQUE_DECADES * math.log(10) / (K * SLAB_LENGTH)
# Solves of the dim member: the entrance, then the middles 0.5 and 1.5 slabs in,
# 3 and 9 decades down; the next middle, 2.5 slabs in, is 15 decades down, under
# DARK_SHARE = 1e-12, and so is the last.
DIM_SOLVES = 3
SPIKE_SHARE = 1e-11  # 1, a one-pixel spike's intensity over the beam's peak: above DARK_SHARE, its power under it
PAST_TABLE_PEAK = 2 * NODES[1]  # W/m^2, above the table's last node
# Beer's law on the power, in complex64 then complex128: measured worst cases
# 2.2e-6 (CUPY on an RTX 3050, the float32 step's loss over 12 steps; 1.4e-6
# on its OpenCL, 5.9e-7 on the M3 Max) and 1.5e-9 (the weak beam's own
# saturation, WEAK_V_RTOL of Im chi(0) over 1.2 e-folds).
BEER_RTOL = {np.complex64: 5e-6, np.complex128: 1e-8}
# A batch against its members run alone, complex64: measured 1.1e-6 of the peak
# on CPU and 1.4e-6 on MLX (float32 rounding of the batched transform), 0 on
# OpenCL; on a coarse medium 1.9e-6 and 2.2e-6.
BATCH_RTOL = 1e-5
# A plane wave's power against the closed form, complex64 then complex128:
# measured worst cases (M3 Max; CPU, OpenCL, MLX) 3.1e-6 (OpenCL at alkalichi
# 7034c3a, MLX 2.9e-6 at 979cee3: float32 rounding over 20 steps, the same on
# every pixel of a uniform field; the bound is BEER_RTOL's 4.2e-7 a step) and
# 8.9e-16. Warm-started as the run is, the closed form's slabs solve the same
# systems; cold, they would differ by alkalichi's SOLVE_TOLERANCE, 1.7e-6.
PLANE_WAVE_RTOL = {np.complex64: 8e-6, np.complex128: 1e-12}
# The plane wave's step, m: under the split-step cap its saturated Re V sets
# (2.6e-4 m), and 5 to a slab, so that each slab is SLAB_LENGTH.
PLANE_WAVE_STEP = SLAB_LENGTH / 5
SPOT_OFFSET = 2.0e-3  # m; the outside spot's centre, past the wall on the x axis
NARROW_CELL = 1.55e-3  # m; under the corners, hypot(2, 1) mm, and between pixel radii
# The 128^2 run: the owner's beam on 100 um pixels, so a box of 288^2 holds
# the 1-inch cell; a slab from 0 and one from half way.
PLANE_N = 128
PLANE_WINDOW = 12.8e-3  # m
PLANE_WAIST = 2.23e-3  # m; the owner's beam (alkalichi tests)
PLANE_PEAK = STRONG_PEAK  # W/m^2, saturating
PLANE_LENGTH = 8e-3  # m; 16 steps of STEP
# The normalized first slab: the run's power over E_in's, any but 1.
POWER_SCALE = 2
RUNS = 2  # back-to-back runs of one adapter: each must start fresh
RADIAL_REACH = 0.03  # m; past the 1-inch cell by the 4 mean free paths
RADIAL_NODES = 256  # NLSE_radial's: 2.4 R / j_N = 0.09 mm, the waist over 7.8
RING_RADIUS = 20e-3  # m; a ring past the 1-inch cell's wall, inside RADIAL_REACH
RING_WIDTH = 1e-3  # m
# A ring past the wall keeps its power: 4 times the largest measured departure
# (7.6e-6 complex64, MLX and CL on an M3 Max; 3.6e-15 complex128), rounded up.
RING_RTOL = {np.complex64: 3.1e-5, np.complex128: 1.5e-14}
# alkalichi's RADIAL_WALL_MARGIN asks (to 0.0248 m at the owner regime)
STEP_DIVISOR = 2  # the step after the first, in the slab-length test: STEP over it
PLANE_SLAB_LENGTH = LENGTH  # m
# The slab order: plane waves in a local saturable absorber standing in for
# chi_map, against Lambert W, at 1 mm slabs then 0.5 mm. W/m^2: ISAT and 5 ISAT.
ORDER_ENTRANCES = np.array([2e4, 1e5])
ORDER_SLAB_LENGTHS = (SLAB_LENGTH, SLAB_LENGTH / 2)  # m
ORDER_SLABS = 4  # at SLAB_LENGTH: the run spans 4 slabs, each whole steps
# The step over the slab, and the whole steps a slab then spans: one dividing
# it, two that do not (the slab ends at the first step end past it).
ORDER_STEPS = [(0.5, 2), (0.3, 4), (0.45, 3)]
# The error's ratio from one slab length to its half, the step halved with it,
# 4 at O(slab^2): measured 3.62 to 3.73 (M3 Max, CPU, complex128, each step,
# both ways). Before the
# middle was the stepped slab's: 3.64 to 3.72 at 0.5, 1.90 to 2.07 at 0.3 and
# 0.45; 1.98 to 2.02 at 0.5 for the chi frozen at each slab's start.
SECOND_ORDER_RATIO = (3.5, 4.5)
# A run past L = 3.5 slabs, its last slab half one, against Lambert W at L,
# W/m^2 of ORDER_ENTRANCES: measured 3.6e-5 and 4.1e-6 (M3 Max, CPU,
# complex128); 1.3e-4 and 2.7e-5 with the last middle half a whole slab on.
RAGGED_LENGTH = 3.5 * SLAB_LENGTH  # m
RAGGED_RUN = 4.5 * SLAB_LENGTH  # m
RAGGED_RTOL = np.array([6e-5, 8e-6])
# The steps a ragged run calls back after, slabs in one launch: from 0 the slab
# ends at steps 2, 4 and 6, L at 7, and the run's end, past the medium, at 9;
# i is the steps before.
RAGGED_SLAB_CALLS = [1, 3, 5, 6, 8]
# The middles of a run over LENGTH, mm: (first step, the step asked for at
# 1 mm or None, the middles). A step that does not divide the slab stretches
# it to whole steps; the one asked for at a slab's end comes after the
# middle, from the step in force at the slab's start; L cuts the last.
MM = 1e-3  # m
MIDDLE_CASES = [
    (0.5, None, [0.5, 0.5, 0.5, 0.5]),
    (0.3, None, [0.6, 0.6, 0.6, 0.2]),
    (0.5, 0.3, [0.5, 0.5, 0.6, 0.3]),
]
# A first slab cut short, (L, z), m: by L, then by the run's end, at 0.6 of
# SLAB_LENGTH, so that its middle is half that and not half the slab.
FIRST_CUT = 0.6 * SLAB_LENGTH
FIRST_CUT_CASES = [(FIRST_CUT, LENGTH), (LENGTH, FIRST_CUT)]
# chi_map's stand-in whose first chi is weak and every later one strong: Re chi
# per I / NODES[1], so Re V at STRONG_PEAK is 5e-6 then 1.5e-2. Only the
# middle's caps a SLAB_LENGTH step: to 9.4e-5 m (measured, M3 Max, CPU).
SETTLING_RE_CHI = (1e-5, 3e-2)
SETTLING_IM_CHI = 1e-6  # absorbing, weakly; any
# EverStronger's Re chi from one solve to the next: the step's cap halves each
# time, under the 0.9 of the last a capped step keeps, so no carry's step holds.
SETTLING_GROWTH = 2.0
# _half_slab's cases, m: a step dividing no slab, 4 of which pass SLAB_LENGTH
# (a slab of 1.2 mm); runs ending past L and before it.
NON_DIVIDING_STEP = 0.3 * MM
NON_DIVIDING_SLAB = 4 * NON_DIVIDING_STEP
RUN_PAST = 1.5 * LENGTH
RUN_SHORT = 0.75 * LENGTH
# NonlocalChi against alkalichi.reference.march on one stand-in chi, complex128:
# measured 2.3e-10 of the peak field (M3 Max, CPU; another FFT).
MARCH_ATOL = 1e-9
# The stand-ins' chi_map state: nothing to start the next solve from.
STATELESS = nonlocal_chi.SlabState(deviation=None, residual=0.0)
# A coarse medium, plane_grid(simu.X[::fx], simu.Y[::fy], R), under a solver
# FINER times the module's a side: the medium is on the module's pixels.
FINER = 2
COARSE_FACTORS = [(2, 2), (1, 2), (2, 1)]  # (fy, fx)
# Against the medium on the solver's grid, wall-less, the beam at WINDOW[0] / 5,
# complex128: the first V over max|V - i Im chi(0)|, measured at most 6.5e-3,
# and the output after LENGTH over its peak, 8.1e-3 (M3 Max, CPU; a coarse
# pixel is 0.18 WAIST): margins 2.3 and 2.5. A wall at NARROW_CELL: 2.7e-2 out.
COARSE_V_RTOL = 1.5e-2
COARSE_OUT_RTOL = 2e-2

# Two equal members, one's chi from the stand-in on the device and one's on the
# host: the outputs' relative L2. Measured 0 on CPU, MLX and CL (M3 Max), where
# both are on the host; the bound is float32 rounding.
MIXED_SOLVE_RTOL = 1e-6
needs_cupy = pytest.mark.skipif("CUPY" not in AVAILABLE_BACKENDS, reason="needs CuPy")
# Where the device tests run: a CUPY solver and alkalichi's CUDA solve.
DEVICE_CHI = (
    "CUPY" in AVAILABLE_BACKENDS and nonlocal_chi.SLAB_LIBRARIES["cuda"].available()
)
needs_device_chi = pytest.mark.skipif(
    not DEVICE_CHI, reason="needs CuPy and alkalichi's CUDA solve"
)
# A CUPY march on the CUDA solve against one on the CPU solve, complex64: the
# output's relative L2, measured 1.39e-5 and 1.40e-5 (RTX 3050, alkalichi
# b2038e3, whose SOLVE_TOLERANCE note gives a warm march's chi 1.3e-5-2.1e-5).
CUDA_MARCH_RTOL = 5e-5

# _set_chi against chi_map on the transposed intensity: an elliptic beam off
# centre, a wall at NARROW_CELL; (NX, NY, window in m, the medium's factors),
# square, not, and square with a coarse medium, which keeps the turn.
TURNED_GRIDS = [
    (NY, NY, (WINDOW[0], WINDOW[0]), (1, 1)),
    (NX, NY, WINDOW, (1, 1)),
    (NX, NX, (WINDOW[0], WINDOW[0]), (2, 2)),
]
ELLIPSE_CENTRE = (0.4e-3, -0.2e-3)  # m
ELLIPSE_WAISTS = (0.9e-3, 0.4e-3)  # m
DARK_AMPLITUDE = 1e-7  # 1, a field's scale: its power 1e-14, under DARK_SHARE
# complex128, over chi's own V; complex64, over max|chi - chi(0)|.
TURNED_RTOL = 1e-10
TURNED_SINGLE_ATOL = 1e-6

# Beer's law holds on the power whatever the splitting.
pytestmark = pytest.mark.filterwarnings("ignore:splitting=Splitting.STRANG")


@pytest.fixture(scope="module")
def table():
    """Return a small pumping table of Rb87 D2 at the owner regime."""
    return pumping.build_pumping_table(
        TEMPERATURE,
        DETUNING,
        intensity_min=NODES[0],
        intensity_max=NODES[1],
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )


@pytest.fixture(scope="module")
def medium(table):
    """Return the medium on the module's window, wall-less: the box is the window."""
    return medium_on(solver(), table, math.inf)


def medium_on(simu, table, cell_radius, factors=(1, 1)):
    """Return the medium on the solver's every (fy, fx)-th point, in a cell of cell_radius, m."""
    grid = ballistic.plane_grid(
        simu.X[:: factors[1]], simu.Y[:: factors[0]], cell_radius
    )
    return nonlocal_chi.nonlocal_medium(
        grid, table, nonlocal_chi.default_transport(table, cell_radius)
    )


def solver(backend="CPU", cls=NLSE, **kwargs):
    """Return a solver with no medium of its own, at alkalichi's D2 wavelength."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": LENGTH,
        "NX": NX,
        "wvl": D2_WAVELENGTH,
        "Isat": np.inf,
        "backend": backend,
    }
    if not issubclass(cls, NLSE_1d):
        base["NY"] = NY
    return cls(**{**base, **kwargs})


def radial_medium(table):
    """Return the one-beam medium on NLSE_radial's nodes, in the 1-inch cell."""
    return nonlocal_chi.nonlocal_medium(
        ballistic.radial_grid(RADIAL_NODES, RADIAL_REACH),
        table,
        nonlocal_chi.default_transport(table),
    )


def radial_solver(backend="CPU", **kwargs):
    """Return NLSE_radial on radial_medium's nodes: window, a diameter, of 2 RADIAL_REACH."""
    return solver(
        backend, NLSE_radial, window=2 * RADIAL_REACH, NX=RADIAL_NODES, **kwargs
    )


def radial_beam(simu, peak, dtype, centre=0.0, width=WAIST):
    """Return a ring of peak intensity ``peak`` W/m^2 at radius ``centre``, in V/m."""
    profile = np.exp(-(((simu.X - centre) / width) ** 2))
    return (amplitude(peak) * profile).astype(dtype)


def radial_power(simu, field):
    """Return a radial field's power in V/m over the solver's node areas, in W."""
    intensity = INTENSITY_PER_E_SQ * np.abs(field.astype(np.complex128)) ** 2
    return float((intensity * simu.node_area).sum())


def amplitude(intensity):
    """Return the field of an intensity, ``I = c epsilon_0 / 2 |E|^2``, in V/m."""
    return np.sqrt(intensity / INTENSITY_PER_E_SQ)


def beam(XX, YY, peak, dtype, waist=WAIST, x0=0.0):
    """Return a Gaussian of peak intensity ``peak`` W/m^2 at x = x0, in V/m."""
    r_sq = (XX - x0) ** 2 + YY**2
    return (amplitude(peak) * np.exp(-r_sq / waist**2)).astype(dtype)


def power(field, pixel_area):
    """Return the power of a field in V/m on pixels of pixel_area m^2, in W."""
    intensity = INTENSITY_PER_E_SQ * np.abs(field.astype(np.complex128)) ** 2
    return float(intensity.sum() * pixel_area)


def pixel(simu):
    """Return a solver's pixel area, m^2."""
    return simu.delta_X * simu.delta_Y


def run(simu, adapter, field, distance=LENGTH, **kwargs):
    """Propagate unnormalized in the adapter's medium; return the field on the host."""
    out = adapter.out_field(
        simu,
        field,
        distance,
        verbose=False,
        **{"normalize": False, "delta_z": STEP, **kwargs},
    )
    return as_numpy(simu, out)


def first_slab(simu, adapter, field, **kwargs):
    """Return the V the first step of a run from field steps with."""
    seen = []
    run(
        simu,
        adapter,
        field,
        STEP,
        callback=lambda s, *_: seen.append(s.V.copy()),
        **kwargs,
    )
    return seen[0]


class Recorder:
    """chi_map that records each call's intensity, state given, chi and state returned."""

    def __init__(self, chi_map):
        self.chi_map = chi_map
        self.calls = []  # (initial, returned state)
        self.intensities = []  # W/m^2, [ix, iy]
        self.chis = []  # [ix, iy]
        self.methods = []  # chi_map's method, a call

    def __call__(self, medium, intensity, initial=None, method=None):
        chi, state = self.chi_map(medium, intensity, initial=initial, method=method)
        self.calls.append((initial, state))
        self.methods.append(method)
        self.intensities.append(intensity)
        self.chis.append(chi)
        return chi, state


class ThreadRecorder:
    """absorber_chi_map, recording the options of each call."""

    def __init__(self):
        self.options = []

    def __call__(self, medium, intensity, initial=None, method=None, **options):
        self.options.append(options)
        return absorber_chi_map(medium, intensity, initial=initial, method=method)


def absorber_chi_map(medium, intensity, initial=None, method=None):
    """chi_map's stand-in: Re chi(0) and a local saturable absorber, stateless.

    With Re chi(0) in it, V has no real part to cap the step.
    """
    return medium.chi_zero.real + chi_medium.saturable_absorber(intensity), STATELESS


def kerr_chi_map(medium, intensity, initial=None, method=None):
    """chi_map's stand-in: Re chi(0) and a local saturable Kerr absorber, stateless."""
    return medium.chi_zero.real + chi_medium.kerr(intensity), STATELESS


def kerr_relaxation(medium, sampling, grid, intensity, atoms, key):
    """reference.relax_slab's stand-in: kerr_chi_map's V, chi less Re chi(0)."""
    chi, _ = kerr_chi_map(medium, np.asarray(intensity))
    return reference.SlabResult(chi - medium.chi_zero.real, np.zeros(1), atoms)


def chi_as_given(chi, sampling, grid):
    """reference.chi_on_grid's stand-in: the relaxation's chi is on the grid."""
    return chi


class MiddleRecorder:
    """_middle or _first_middle, recording each distance, step and medium it is at."""

    def __init__(self, carry, calls):
        self.carry = carry
        self.calls = calls  # (distance, step), m, shared by both
        self.media = []  # the V each carry is under, its own

    def __call__(self, simu, field, distance, *step):
        self.calls.append((distance, step[0] if step else simu._step_in_force))
        self.media.append(simu.V)
        return self.carry(simu, field, distance, *step)


class ToNumpyRecorder:
    """A backend's to_numpy, recording the dtype kind of each array but chi.

    Chi crosses: the run's scaled V as the solver's step caps read it, and
    under CUPY the solver's V when a settled step hands the arrays back.
    """

    def __init__(self, simu):
        self.simu = simu
        self.to_numpy = simu._backend.to_numpy
        self.kinds = []  # "c" complex, "f" real

    def __call__(self, array):
        host = self.to_numpy(array)
        if array is not self.simu._V_scaled and array is not self.simu.V:
            self.kinds.append(np.asarray(host).dtype.kind)
        else:
            pass  # chi, which crosses
        return host


class WeakThenStrong:
    """chi_map's stand-in: Re chi(0), then SETTLING_RE_CHI's weak, then strong."""

    def __init__(self):
        self.calls = 0

    def __call__(self, medium, intensity, initial=None, method=None):
        self.calls += 1
        per_node = SETTLING_RE_CHI[min(self.calls, len(SETTLING_RE_CHI)) - 1]
        chi = per_node * intensity / NODES[1] + 1j * SETTLING_IM_CHI
        return medium.chi_zero.real + chi, STATELESS


class EverStronger:
    """chi_map's stand-in whose Re chi grows by SETTLING_GROWTH at every solve."""

    def __init__(self):
        self.calls = 0

    def __call__(self, medium, intensity, initial=None, method=None):
        per_node = SETTLING_RE_CHI[1] * SETTLING_GROWTH**self.calls
        self.calls += 1
        chi = per_node * intensity / NODES[1] + 1j * SETTLING_IM_CHI
        return medium.chi_zero.real + chi, STATELESS


def whole_run(self, left):
    """``Pacer.next`` pinned to the steps left: a run is the callbacks' steps ahead."""
    return left


def ask_at_first_slab_end(simu, A, z, i, step):
    """Return step at the first slab's end (|z| = SLAB_LENGTH), None elsewhere."""
    return step if math.isclose(abs(z), SLAB_LENGTH) else None


def opaque_to_dim_chi_map(medium, intensity, initial=None, method=None):
    """chi_map's stand-in: Re chi(0) and an opaque Im chi under OPAQUE_BELOW, stateless.

    Only the shape and the max of the intensity are read (it may be a CuPy array).
    """
    im = OPAQUE_IM_CHI if float(intensity.max()) < OPAQUE_BELOW else 0.0
    chi = np.full(intensity.shape, medium.chi_zero.real + 1j * im)
    return chi, STATELESS


def record_step_in_force(simu, A, z, i, seen):
    """Append the step in force after step i."""
    seen.append(simu._step_in_force)


def record_step(simu, A, z, i, seen):
    """Append where step i ended, and i."""
    seen.append((z, i))


def halve_after_first(simu, A, z, i):
    """Return the step after the first, STEP over STEP_DIVISOR; None after."""
    return STEP / STEP_DIVISOR if i == 0 else None


def stop_at_second_step(error):
    """Return a callback raising error after the second step, as Ctrl-C would."""

    def stop(simu, A, z, i):
        if i == 1:
            raise error
        else:
            pass  # the run goes on to its second step

    return stop


def test_one_beam_refuses_an_unknown_restriction(medium):
    """A name outside alkalichi's RESTRICTIONS is refused for one beam too."""
    with pytest.raises(ValueError, match="restriction must be one of"):
        NonlocalChi(medium, SLAB_LENGTH, restriction="mean")


def test_one_beam_takes_a_restriction_and_ignores_it(medium):
    """A valid name constructs for one beam: it has no effect there."""
    assert NonlocalChi(medium, SLAB_LENGTH, restriction="averaged").restriction == (
        "averaged"
    )


def test_a_weak_beam_sees_i_im_chi_zero(medium):
    """At I -> 0 the applied V is i Im chi(0): Re chi(0) is subtracted."""
    simu = solver()
    field = beam(simu.XX, simu.YY, WEAK_PEAK, np.complex128)
    V = first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    np.testing.assert_allclose(
        V, 1j * medium.chi_zero.imag, rtol=0, atol=WEAK_V_RTOL * medium.chi_zero.imag
    )


def test_a_beam_past_the_table_top_warns_once_a_run(medium):
    """A peak above the table's last node warns once; one between the nodes does not."""
    simu = solver()
    field = beam(simu.XX, simu.YY, PAST_TABLE_PEAK, np.complex128)
    with pytest.warns(UserWarning, match="top node") as caught:
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    assert sum("top node" in str(w.message) for w in caught) == 1
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    assert not any("top node" in str(w.message) for w in recorded)


def test_each_run_of_one_adapter_warns_past_the_table_top(medium):
    """The warning is the run's: a second run of the adapter warns again."""
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    for _ in range(RUNS):
        simu = solver()
        field = beam(simu.XX, simu.YY, PAST_TABLE_PEAK, np.complex128)
        with pytest.warns(UserWarning, match="top node"):
            run(simu, adapter, field)


def test_a_bright_spot_outside_the_wall_does_not_warn(table):
    """A spot past the table's top node, outside the wall, is no chi: no warning."""
    simu = solver()
    medium = medium_on(simu, table, NARROW_CELL)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    field += beam(simu.XX, simu.YY, PAST_TABLE_PEAK, np.complex128, x0=SPOT_OFFSET)
    intensity = INTENSITY_PER_E_SQ * np.abs(field) ** 2
    inside = np.hypot(simu.XX, simu.YY) <= NARROW_CELL
    assert intensity[inside].max() < NODES[1] < intensity.max()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    assert not any("top node" in str(w.message) for w in recorded)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("distance", [LENGTH, 1.5 * LENGTH])
def test_a_weak_beam_follows_beer_law_inside_the_medium(
    medium, backend, dtype, distance
):
    """``P(z) = P0 exp(-k Im chi(0) min(z, L))``: no vapour past L."""
    skip_without_double(backend, dtype)
    simu = solver(backend)
    field = beam(simu.XX, simu.YY, WEAK_PEAK, dtype)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), field, distance)
    expected = math.exp(-simu.k * medium.chi_zero.imag * LENGTH)
    assert power(out, pixel(simu)) / power(field, pixel(simu)) == pytest.approx(
        expected, rel=BEER_RTOL[dtype]
    )
    assert simu.V is None  # cleared where the medium ends


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_plane_wave_bleaches_as_the_uniform_chi_says(
    medium, backend, dtype, monkeypatch
):
    """Slab s frozen at its middle: ``P/P0 = exp(-k l sum_s Im chi_u(M_s))``.

    chi_u(I) is chi_map's chi of a uniform intensity in a wall-less cell, which
    alkalichi checks against its tier-1 chi(I) (its
    test_uniform_beam_with_transport_is_tier1). I_0 is a table node; slab s's
    middle is ``M_s = I_s exp(-k l/2 Im chi_{s-1})``, chi_{-1} = chi_u(I_0), and
    ``I_{s+1} = I_s exp(-k l Im chi_u(M_s))``. Re V is uniform: a phase alone.
    The CPU solve on both sides: a GPU's chi is SOLVE_TOLERANCE from it.
    """
    for method in GPU_METHODS:
        library = nonlocal_chi.SLAB_LIBRARIES[method]
        monkeypatch.setattr(library, "available", lambda: False)
    skip_without_double(backend, dtype)
    simu = solver(backend)
    field = np.full((NY, NX), amplitude(NODES[1]), dtype=dtype)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), field, delta_z=PLANE_WAVE_STEP)
    intensity, exponent = NODES[1], 0.0
    chi, state = nonlocal_chi.chi_map(medium, np.full((NX, NY), intensity))
    for slab in range(SLABS):
        rate = simu.k * float(np.asarray(chi)[0, 0].imag)  # 1/m, chi_{s-1}'s
        middle = np.full(
            (NX, NY), intensity * math.exp(-rate * SLAB_MIDDLE * SLAB_LENGTH)
        )
        chi, state = nonlocal_chi.chi_map(medium, middle, initial=state)
        if slab == 0:  # NonlocalChi starts the march without the z = 0 solve
            state = state.restart()
        else:
            pass  # a slab apart from the one before
        decay = simu.k * float(np.asarray(chi)[0, 0].imag) * SLAB_LENGTH
        intensity, exponent = intensity * math.exp(-decay), exponent + decay
    assert power(out, pixel(simu)) / power(field, pixel(simu)) == pytest.approx(
        math.exp(-exponent), rel=PLANE_WAVE_RTOL[dtype]
    )


def test_the_first_solve_is_chi_map_of_the_normalized_field_on_x_y(medium, monkeypatch):
    """chi_map reads the run's I on [ix, iy]; V is its chi back on [iy, ix], less Re chi(0).

    The first solve reads the field the run starts from: E_in scaled to
    simu.power, as normalize=True asks. The first step's V is the second
    solve's chi, the first slab's, at its middle.
    """
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128, x0=WINDOW[0] / 5)
    simu.power = POWER_SCALE * power(field, pixel(simu))
    V = first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field, normalize=True)
    intensity = POWER_SCALE * INTENSITY_PER_E_SQ * np.abs(field) ** 2
    np.testing.assert_allclose(recorder.intensities[0], intensity.T, rtol=1e-12)
    first = np.asarray(recorder.chis[1]).T - medium.chi_zero.real
    np.testing.assert_allclose(V, first, rtol=1e-12)
    assert np.abs(V - 1j * medium.chi_zero.imag).max() > 0  # a nonlinear chi


def build_only(monkeypatch, metal, cuda, native):
    """Make alkalichi report only the flagged slab libraries as built."""
    names = (*GPU_METHODS, NATIVE_METHOD)
    for name, built in zip(names, (metal, cuda, native), strict=True):
        library = nonlocal_chi.SLAB_LIBRARIES[name]
        monkeypatch.setattr(library, "available", lambda built=built: built)


@pytest.mark.parametrize(
    ("metal", "cuda", "native", "method"),
    [
        (True, True, True, "metal"),
        (True, False, True, "metal"),
        (False, True, True, "cuda"),
        (False, False, True, "native"),
        (False, False, False, "jax"),
    ],
)
def test_the_solve_is_the_first_gpu_one_alkalichi_has(
    medium, monkeypatch, metal, cuda, native, method
):
    """chi_map gets "metal", else "cuda", else "native"; "jax" if none is built."""
    build_only(monkeypatch, metal, cuda, native)
    recorder = Recorder(absorber_chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    assert recorder.methods and set(recorder.methods) == {method}


@pytest.mark.parametrize(
    ("metal", "cuda", "native", "method"),
    [
        (True, True, True, "cuda"),
        (True, False, True, "native"),
        (False, True, True, "cuda"),
        (False, False, True, "native"),
        (True, False, False, "jax"),
    ],
)
def test_a_radial_solve_skips_metal(table, monkeypatch, metal, cuda, native, method):
    """On a radius chi_map gets "cuda", else "native", else "jax"; never "metal"."""
    build_only(monkeypatch, metal, cuda, native)
    recorder = Recorder(absorber_chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = radial_solver()
    field = radial_beam(simu, STRONG_PEAK, np.complex64)
    first_slab(simu, NonlocalChi(radial_medium(table), SLAB_LENGTH), field)
    assert recorder.methods and set(recorder.methods) == {method}


def test_n_threads_reaches_chi_map_and_none_keeps_alkalichi_default(
    medium, monkeypatch
):
    """A set n_threads is passed to every chi_map call; None passes none."""
    recorder = ThreadRecorder()
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    first_slab(simu, NonlocalChi(medium, SLAB_LENGTH, n_threads=3), field)
    assert recorder.options and all(
        options == {"n_threads": 3} for options in recorder.options
    )
    recorder.options.clear()
    first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    assert recorder.options and all(
        "n_threads" not in options for options in recorder.options
    )


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_n_threads_must_be_none_or_a_whole_number_of_at_least_one(medium, bad):
    """n_threads of 0, negative, fractional or boolean is refused."""
    with pytest.raises(ValueError, match="n_threads must be"):
        NonlocalChi(medium, SLAB_LENGTH, n_threads=bad)


class RefusingChiMap:
    """absorber_chi_map, whose GPU solves past the first are never certified."""

    def __init__(self):
        self.certified = 1  # GPU solves left before the refusals

    def __call__(self, medium, intensity, initial=None, method=None):
        if method not in GPU_METHODS:
            pass  # the CPU solve never refuses
        elif self.certified == 0:
            raise RuntimeError(f"{method} slab solve not certified")
        else:
            self.certified -= 1
        return absorber_chi_map(medium, intensity, initial=initial, method=method)


@pytest.mark.parametrize("refused", GPU_METHODS)
def test_the_cpu_solve_takes_over_where_a_gpus_fails(
    medium, backend, monkeypatch, refused
):
    """A failed GPU solve warns once; that slab and the rest go to the CPU's.

    In a batch of two whose second member's solve fails: one slab's chi is
    then the GPU's for the first member and the CPU's for the second.
    """
    for name in GPU_METHODS:
        library = nonlocal_chi.SLAB_LIBRARIES[name]
        monkeypatch.setattr(library, "available", lambda name=name: name == refused)
    native = nonlocal_chi.SLAB_LIBRARIES[NATIVE_METHOD]
    monkeypatch.setattr(native, "available", lambda: True)
    recorder = Recorder(RefusingChiMap())
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver(backend)
    field = np.stack(2 * [beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)])
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    with pytest.warns(UserWarning, match=f"{refused} solve failed.*CPU solve takes"):
        out = run(simu, adapter, field, STEP)
    assert recorder.methods[0] == refused
    assert set(recorder.methods[1:]) == {NATIVE_METHOD}
    assert all(isinstance(i, np.ndarray) for i in recorder.intensities[1:])
    # The stand-in's chi is one function of I, whichever solve: equal members.
    assert np.linalg.norm(out[0] - out[1]) <= MIXED_SOLVE_RTOL * np.linalg.norm(out[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(simu, adapter, field, STEP)


@pytest.mark.parametrize("factors", [(1, 1), *COARSE_FACTORS])
def test_pixels_outside_the_cell_hold_no_vapour(table, factors):
    """Where the window passes the wall, chi is 0: V = -Re chi(0), no loss.

    On a coarse medium too, at the solver's pixels.
    """
    finer = 1 if factors == (1, 1) else FINER
    simu = solver(NX=finer * NX, NY=finer * NY)
    medium = medium_on(simu, table, NARROW_CELL, factors)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    V = first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    outside = np.hypot(simu.XX, simu.YY) > NARROW_CELL
    assert outside.any() and not outside.all()
    np.testing.assert_array_equal(V[outside], -medium.chi_zero.real)
    assert np.all(V[~outside].imag > 0)


def test_each_member_threads_its_own_state_and_a_run_starts_fresh(medium, monkeypatch):
    """Each slab's initial is the same member's last state; a run starts at None.

    The first middle's state starts the march without its history: the z = 0
    solve in it is half a slab back, and chi_map extrapolates by whole slabs.
    """
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    field = np.stack(
        [
            beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64),
            beam(simu.XX, simu.YY, WEAK_PEAK, np.complex64),
        ]
    )
    members = len(field)
    for _ in range(RUNS):
        recorder.calls.clear()
        run(simu, adapter, field)
        # The first slab's previous chi, then from 0, 1, 2 and 3 mm, none at
        # the end: SOLVES each.
        assert len(recorder.calls) == members * SOLVES
        initials = [initial for initial, _ in recorder.calls]
        assert initials[:members] == [None] * members
        march = 2 * members  # the solves after the first middle's
        for n in range(members, len(recorder.calls)):
            given, returned = initials[n], recorder.calls[n - members][1]
            if march <= n < march + members:
                assert given.deviation is returned.deviation
                assert (given.history, len(returned.history)) == ((), 1)
            else:
                assert given is returned


def test_a_slab_is_a_length_whatever_the_step(medium, monkeypatch):
    """Halving the step after the first keeps a slab from 0, 1, 2 and 3 mm."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        field,
        callback=lambda *_: STEP / STEP_DIVISOR,
    )
    assert len(recorder.calls) == SOLVES


def absorber_error(medium, slab_length, step, distance, length):
    """Return a plane-wave run's error against Lambert W, a value per entrance.

    Args:
        medium (NonlocalMedium): The medium, chi_map standing in.
        slab_length (float): m.
        step (float): m, negative for a backward run.
        distance (float): The run's, m.
        length (float): The medium's L, m.
    """
    simu = solver(L=length)
    field = chi_medium.plane_wave(simu, ORDER_ENTRANCES, np.complex128)
    out = run(simu, NonlocalChi(medium, slab_length), field, distance, delta_z=step)
    alpha = math.copysign(simu.k * chi_medium.saturable_absorber(0).imag, step)
    reached = min(distance, float(simu.L))  # no medium past L
    expected = chi_medium.lambert_w_intensity(ORDER_ENTRANCES, alpha, reached)
    got = INTENSITY_PER_E_SQ * np.abs(out[:, 0, 0]) ** 2
    return np.abs(got / expected - 1)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(("fraction", "steps"), ORDER_STEPS)
def test_halving_the_slab_quarters_the_error(
    medium, monkeypatch, direction, fraction, steps
):
    """Plane waves in a local saturable absorber, against Lambert W: O(dz^2).

    The intensity of ``dI/dz = -alpha I / (1 + I/Isat)``, ``alpha = k Im
    chi(0)``; a backward run (delta_z < 0) reverses alpha. Within a slab a
    plane wave's step is exact: the error is the slab's. The run spans
    ORDER_SLABS slabs of ``steps`` whole steps at SLAB_LENGTH, so that each
    slab is whole at both lengths and the ratio is the asymptotic one.
    """
    monkeypatch.setattr(nonlocal_chi, "chi_map", absorber_chi_map)
    distance = ORDER_SLABS * steps * fraction * SLAB_LENGTH
    errors = [
        absorber_error(medium, slab, direction * fraction * slab, distance, distance)
        for slab in ORDER_SLAB_LENGTHS
    ]
    ratio = errors[0] / errors[1]
    low, high = SECOND_ORDER_RATIO
    assert np.all((low < ratio) & (ratio < high)), ratio


def test_a_run_past_l_ends_its_last_slab_there(medium, monkeypatch):
    """L 3.5 slabs in, the run a slab on: Lambert W at L, the last middle L's.

    Past L the plane wave crosses no medium, and the last slab, half one, is
    solved at its own middle.
    """
    monkeypatch.setattr(nonlocal_chi, "chi_map", absorber_chi_map)
    error = absorber_error(medium, SLAB_LENGTH, STEP, RAGGED_RUN, RAGGED_LENGTH)
    assert np.all(error < RAGGED_RTOL), error


@pytest.mark.parametrize("radial", [False, True])
def test_slabs_in_one_launch_are_the_field_a_step_a_call_gives(
    table, medium, backend, radial, monkeypatch
):
    """A slab's steps in one launch: z, i and the field a step a call's, bit for bit.

    A run past L, so that it stops at the slab ends, at L and at its own end;
    beside a callback without steps_ahead, every step is a call. Bit for bit
    but on libnlse_metal's FFT program (a plane on MLX): METAL_LAUNCH_ATOL.
    """
    monkeypatch.setattr(nonlocal_chi, "chi_map", absorber_chi_map)
    monkeypatch.setattr(progress.Pacer, "next", whole_run)
    if radial:
        simu, medium = radial_solver(backend, L=RAGGED_LENGTH), radial_medium(table)
        field = radial_beam(simu, STRONG_PEAK, np.complex64)
    else:
        simu = solver(backend, L=RAGGED_LENGTH)
        field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    launches, every = Ahead(sys.maxsize), []
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    out = run(simu, adapter, field, RAGGED_RUN, callback=launches)
    want = run(
        simu,
        adapter,
        field,
        RAGGED_RUN,
        callback=record_step,
        callback_args=(every,),
    )
    assert launches.seen == [every[i] for i in RAGGED_SLAB_CALLS]
    fft_program = backend == "MLX" and not radial
    atol = METAL_LAUNCH_ATOL * np.abs(want).max() if fft_program else 0
    np.testing.assert_allclose(out, want, rtol=0, atol=atol)


def test_the_march_is_alkalichi_reference_march(medium, monkeypatch):
    """Slab for slab, the first included: ``alkalichi.reference.march``'s.

    One local chi stands in for chi_map and for march's relaxation, a
    saturable Kerr absorber whose index the beam diffracts in; one Strang step a
    slab, as ``alkalichi.propagation.propagate_slab`` takes it.
    """
    monkeypatch.setattr(nonlocal_chi, "chi_map", kerr_chi_map)
    monkeypatch.setattr(reference, "relax_slab", kerr_relaxation)
    monkeypatch.setattr(reference, "chi_on_grid", chi_as_given)
    simu = solver()
    field = beam(simu.XX, simu.YY, NODES[1], np.complex128)
    out = run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        field,
        delta_z=SLAB_LENGTH,
        splitting=Splitting.STRANG,
    )
    key = jax.random.PRNGKey(0)  # read by the relaxation alone
    # march reads a ReferenceMedium's beams' wavelengths, the relaxation chi_zero
    one_beam = SimpleNamespace(
        beams=(SimpleNamespace(wavelength=medium.wavelength),),
        chi_zero=medium.chi_zero,
    )
    march = reference.march(
        one_beam, None, medium.grid, field.T, None, key, SLAB_LENGTH, SLABS
    )
    want = np.asarray(march.field).T
    np.testing.assert_allclose(out, want, rtol=0, atol=MARCH_ATOL * np.abs(want).max())


@pytest.mark.parametrize("direction", [1, -1])
def test_callbacks_see_the_steps_a_plain_run_takes(medium, direction):
    """Not the predictions': z and i as without the medium, a callback's step taken."""
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    callbacks = [record_step, halve_after_first]
    seen, plain = [], []
    run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        field,
        delta_z=direction * STEP,
        callback=callbacks,
        callback_args=[(seen,), ()],
    )
    simu.out_field(
        field,
        LENGTH,
        delta_z=direction * STEP,
        verbose=False,
        normalize=False,
        callback=callbacks,
        callback_args=[(plain,), ()],
    )
    assert seen == plain
    assert len(seen) == 1 + round((LENGTH - STEP) * STEP_DIVISOR / STEP)


@pytest.mark.parametrize(("first", "asked", "middles"), MIDDLE_CASES)
def test_each_middle_is_half_the_slab_stepped_over(
    medium, monkeypatch, first, asked, middles
):
    """Half of whole steps past slab_length, at the step in force at its start.

    A callback before NonlocalChi's asks for ``asked`` at the first slab's end:
    the run adopts it after the callbacks, so that slab's middle is the old
    step's and its end the new one's.
    """
    calls = []
    monkeypatch.setattr(
        callbacks, "_first_middle", MiddleRecorder(callbacks._first_middle, calls)
    )
    monkeypatch.setattr(callbacks, "_middle", MiddleRecorder(callbacks._middle, calls))
    simu = solver()
    run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64),
        delta_z=first * MM,
        callback=ask_at_first_slab_end,
        callback_args=(None if asked is None else asked * MM,),
    )
    distances, steps = zip(*calls, strict=True)
    np.testing.assert_allclose(distances, np.multiply(middles, MM), rtol=STEP_ROUNDOFF)
    assert steps[1] == first * MM  # the first slab's end: the old step


@pytest.mark.parametrize(("length", "distance"), FIRST_CUT_CASES)
def test_a_first_slab_cut_short_has_its_middle_halfway(
    medium, monkeypatch, length, distance
):
    """L or the run's end inside the first slab: the first middle is halfway to it."""
    calls = []
    monkeypatch.setattr(
        callbacks, "_first_middle", MiddleRecorder(callbacks._first_middle, calls)
    )
    simu = solver(L=length)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    run(simu, NonlocalChi(medium, SLAB_LENGTH), field, distance)
    assert calls[0][0] == pytest.approx(SLAB_MIDDLE * FIRST_CUT)


@pytest.mark.filterwarnings("ignore:delta_z=")  # the cap the strong chi sets
def test_a_middle_chi_that_caps_the_step_carries_the_first_middle_again(
    medium, monkeypatch
):
    """The run's step is the first middle's, even where the middle's chi lowers it."""
    monkeypatch.setattr(nonlocal_chi, "chi_map", WeakThenStrong())
    calls, in_force = [], []
    recorder = MiddleRecorder(callbacks._first_middle, calls)
    monkeypatch.setattr(callbacks, "_first_middle", recorder)
    simu = solver()
    run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64),
        delta_z=SLAB_LENGTH,
        callback=record_step_in_force,
        callback_args=(in_force,),
    )
    assert len(calls) > 1, "the strong chi did not cap the step"
    for again in recorder.media[1:]:  # each from the previous chi, not the middle's
        np.testing.assert_array_equal(again, recorder.media[0])
    distance, step = calls[-1]
    assert step == in_force[0]
    whole = math.ceil(SLAB_LENGTH / step - STEP_ROUNDOFF)
    assert distance == pytest.approx(SLAB_MIDDLE * whole * step)


def test_a_derived_step_the_middle_chi_caps_is_lowered_silently(medium, monkeypatch):
    """delta_z=None: no warning about a step the caller never gave."""
    monkeypatch.setattr(nonlocal_chi, "chi_map", WeakThenStrong())
    calls = []
    monkeypatch.setattr(
        callbacks, "_first_middle", MiddleRecorder(callbacks._first_middle, calls)
    )
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, delta_z=None)
    assert len(calls) > 1, "the strong chi did not cap the step"
    assert not [w for w in caught if str(w.message).startswith("delta_z=")]


@pytest.mark.filterwarnings("ignore:delta_z=")  # every chi caps the step
def test_a_first_step_that_never_settles_is_refused(medium, monkeypatch):
    """Each middle's chi caps the step lower: the run stops, its medium cleared."""
    monkeypatch.setattr(nonlocal_chi, "chi_map", EverStronger())
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    with pytest.raises(RuntimeError, match="did not settle"):
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, delta_z=SLAB_LENGTH)
    assert simu.V is None


def test_the_run_takes_the_step_its_first_middle_was_carried_at(medium, monkeypatch):
    """delta_z=None: one step, settled as out_field settles it, for both."""
    calls, in_force = [], []
    monkeypatch.setattr(
        callbacks, "_first_middle", MiddleRecorder(callbacks._first_middle, calls)
    )
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    run(
        simu,
        NonlocalChi(medium, SLAB_LENGTH),
        field,
        delta_z=None,
        callback=record_step_in_force,
        callback_args=(in_force,),
    )
    (distance, step), *_ = calls
    assert set(in_force) == {step}
    whole = math.ceil(SLAB_LENGTH / step - STEP_ROUNDOFF)
    assert distance == pytest.approx(SLAB_MIDDLE * whole * step)


def test_no_field_leaves_the_device(medium, backend, monkeypatch):
    """A field on the device stays there: the intensity crosses, real.

    Under a CUPY solver on the CUDA solve, the intensity stays there too.
    """
    simu = solver(backend)
    field = simu._on_backend(beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64))
    recorder = ToNumpyRecorder(simu)
    monkeypatch.setattr(simu._backend, "to_numpy", recorder)
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    adapter.out_field(simu, field, LENGTH, delta_z=STEP, normalize=False, verbose=False)
    on_device = backend == "CUPY" and adapter._method == "cuda"
    assert "c" not in recorder.kinds
    assert "f" in recorder.kinds or not simu._backend.is_device_backend or on_device


class Crossings:
    """Every host-device crossing made inside NonlocalChi._set_chi, by name."""

    def __init__(self, set_chi):
        self.set_chi = set_chi
        self.inside = False
        self.names = []

    def __call__(self, *args):
        self.inside = True
        try:
            return self.set_chi(*args)
        finally:
            self.inside = False

    def watch(self, name, crossing, crosses=lambda *_: True):
        """Return crossing, recording name inside _set_chi where crosses(its args)."""
        return partial(self.crossed, name, crossing, crosses)

    def crossed(self, name, crossing, crosses, *args, **kwargs):
        """Record name if inside _set_chi and crosses(args); return crossing's result."""
        if self.inside and crosses(*args):
            self.names.append(name)
        else:
            pass  # outside _set_chi, or no crossing: a view of a device array
        return crossing(*args, **kwargs)


def record_medium(set_medium, media, V):
    """Append V to media and set it: a solver's set_medium, recorded."""
    media.append(V)
    set_medium(V)


@needs_device_chi
def test_the_cuda_solve_sets_chi_with_nothing_crossing(medium, monkeypatch):
    """Under a CUPY solver, chi_map reads the intensity and set_medium chi on the device.

    Nothing crosses inside _set_chi: no to_numpy, no from_numpy of a host
    array, no cupy.asnumpy.
    """
    cupy = pytest.importorskip("cupy")
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver("CUPY")
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    crossings = Crossings(adapter._set_chi)
    monkeypatch.setattr(adapter, "_set_chi", crossings)
    backend = simu._backend
    monkeypatch.setattr(
        backend, "to_numpy", crossings.watch("to_numpy", backend.to_numpy)
    )
    monkeypatch.setattr(
        backend,
        "from_numpy",
        crossings.watch(
            "from_numpy", backend.from_numpy, lambda a: isinstance(a, np.ndarray)
        ),
    )
    monkeypatch.setattr(cupy, "asnumpy", crossings.watch("asnumpy", cupy.asnumpy))
    media = []
    monkeypatch.setattr(
        simu, "set_medium", partial(record_medium, simu.set_medium, media)
    )
    field = simu._on_backend(beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64))
    adapter.out_field(simu, field, LENGTH, delta_z=STEP, normalize=False, verbose=False)
    assert adapter._method == "cuda"
    assert len(recorder.intensities) == SOLVES
    assert all(hasattr(i, "__cuda_array_interface__") for i in recorder.intensities)
    set_media = [V for V in media if V is not None]  # None: the run's end clears it
    assert len(set_media) == SOLVES
    assert all(isinstance(V, cupy.ndarray) for V in set_media)
    assert crossings.names == []


@needs_cupy
def test_chi_set_on_the_device_is_the_host_chi(table, monkeypatch):
    """Under CUPY the first V, set on the device, is the CPU backend's.

    The beam off centre on the 32 x 16 grid, whose corners pass the wall: an
    axis swapped in the device intensity, chi or mask shows.
    """
    monkeypatch.setattr(nonlocal_chi, "chi_map", absorber_chi_map)
    slabs = []
    for backend in ("CPU", "CUPY"):
        simu = solver(backend)
        medium = medium_on(simu, table, NARROW_CELL)
        field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128, x0=WINDOW[0] / 5)
        V = first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
        slabs.append(as_numpy(simu, V))
    assert np.any(slabs[0] == -medium.chi_zero.real)  # pixels past the wall
    np.testing.assert_allclose(slabs[1], slabs[0], rtol=1e-12)


@needs_device_chi
@pytest.mark.parametrize("factors", [(1, 1), (FINER, FINER)])
def test_a_cupy_march_on_the_cuda_solve_is_the_cpu_solves(table, monkeypatch, factors):
    """The 128^2 plane in the cell, CUPY: the CUDA solve's output is the CPU solve's.

    Each solve stops on alkalichi's SOLVE_TOLERANCE, a relative residual: the
    two outputs agree to CUDA_MARCH_RTOL.
    """
    simu = solver("CUPY", window=PLANE_WINDOW, NX=PLANE_N, NY=PLANE_N, L=PLANE_LENGTH)
    medium = medium_on(simu, table, nonlocal_chi.CELL_RADIUS, factors)
    field = beam(simu.XX, simu.YY, PLANE_PEAK, np.complex64, waist=PLANE_WAIST)
    on_gpu = NonlocalChi(medium, PLANE_SLAB_LENGTH)
    got = run(simu, on_gpu, field, PLANE_LENGTH)
    assert on_gpu._method == "cuda"
    monkeypatch.setattr(nonlocal_chi.SLAB_LIBRARIES["cuda"], "available", lambda: False)
    on_cpu = NonlocalChi(medium, PLANE_SLAB_LENGTH)
    want = run(simu, on_cpu, field, PLANE_LENGTH)
    assert on_cpu._method is None
    assert np.linalg.norm(got - want) < CUDA_MARCH_RTOL * np.linalg.norm(want)


def test_the_first_middle_keeps_its_strang_advice_to_itself(medium):
    """A complex128 Lie run: the Strang predictor's advice is not the user's."""
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, splitting=Splitting.LIE)
    assert not [w for w in caught if re.search(STRANG_ADVICE, str(w.message))]


def test_a_refused_run_solves_nothing(medium, monkeypatch):
    """No solve before out_field refuses z or delta_z."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    with pytest.raises(ValueError, match="negative"):
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, -LENGTH)
    with pytest.raises(ValueError, match=r"not finite|zero"):
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, delta_z=0.0)
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, foo=1)
    assert recorder.calls == []


def test_a_run_of_no_length_solves_nothing(medium, monkeypatch):
    """No step at z = 0, so no chi; the field comes back as it went in."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    np.testing.assert_array_equal(
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, 0.0), field
    )
    assert recorder.calls == []


def test_a_slab_middle_is_half_what_is_left_of_the_medium():
    """Half the stepped slab, or of what L or the run leaves; math.inf: one slab."""
    assert _half_slab(SLAB_LENGTH, STEP, LENGTH, RUN_PAST, 0.0) == SLAB_LENGTH / 2
    assert _half_slab(
        SLAB_LENGTH, -NON_DIVIDING_STEP, LENGTH, RUN_PAST, 0.0
    ) == pytest.approx(SLAB_MIDDLE * NON_DIVIDING_SLAB)
    tail = LENGTH - SLAB_LENGTH / 2  # half a slab before L
    assert _half_slab(SLAB_LENGTH, STEP, LENGTH, RUN_PAST, tail) == pytest.approx(
        SLAB_LENGTH / 4
    )
    assert _half_slab(SLAB_LENGTH, STEP, 0.0, LENGTH, tail) == pytest.approx(
        SLAB_LENGTH / 4
    )  # no L: the run's end
    assert _half_slab(math.inf, STEP, LENGTH, RUN_PAST, 0.0) == LENGTH / 2
    assert _half_slab(math.inf, STEP, LENGTH, RUN_SHORT, 0.0) == RUN_SHORT / 2


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("no converge")])
def test_a_stopped_run_leaves_no_medium_behind(medium, error):
    """Ctrl-C or a slab that does not converge clears V: the next run is vacuum."""
    simu = solver()
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128)
    with pytest.raises(type(error)):
        run(
            simu,
            NonlocalChi(medium, SLAB_LENGTH),
            field,
            callback=stop_at_second_step(error),
        )
    assert simu.V is None
    out = simu.out_field(field, LENGTH, delta_z=STEP, verbose=False, normalize=False)
    assert power(out, pixel(simu)) == pytest.approx(
        power(field, pixel(simu)), rel=1e-12
    )


def test_a_batch_is_its_members_run_alone(medium, backend):
    """A batch's batched V steps each member as a run of its own would."""
    members = [(WEAK_PEAK, 0.0), (STRONG_PEAK, WINDOW[0] / 8)]
    simu = solver(backend)
    fields = [beam(simu.XX, simu.YY, peak, np.complex64, x0=x0) for peak, x0 in members]
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), np.stack(fields))
    for n, field in enumerate(fields):
        alone = solver(backend)
        want = run(alone, NonlocalChi(medium, SLAB_LENGTH), field)
        np.testing.assert_allclose(
            out[n], want, rtol=0, atol=BATCH_RTOL * np.abs(want).max()
        )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_weak_beam_on_a_radius_follows_beer_law(table, backend, dtype):
    """``P(L) = P0 exp(-k Im chi(0) L)`` on NLSE_radial; V cleared where the medium ends."""
    skip_without_double(backend, dtype)
    simu = radial_solver(backend)
    field = radial_beam(simu, WEAK_PEAK, dtype)
    medium = radial_medium(table)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    expected = math.exp(-simu.k * medium.chi_zero.imag * LENGTH)
    assert radial_power(simu, out) / radial_power(simu, field) == pytest.approx(
        expected, rel=BEER_RTOL[dtype]
    )
    assert simu.V is None


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_ring_past_the_wall_keeps_its_power(table, backend, dtype):
    """Nodes past the cell's radius hold no vapour: a ring there is not absorbed."""
    skip_without_double(backend, dtype)
    simu = radial_solver(backend)
    field = radial_beam(simu, STRONG_PEAK, dtype, RING_RADIUS, RING_WIDTH)
    out = run(simu, NonlocalChi(radial_medium(table), SLAB_LENGTH), field)
    assert radial_power(simu, out) == pytest.approx(
        radial_power(simu, field), rel=RING_RTOL[dtype]
    )


def test_a_radial_batch_is_its_members_run_alone(table, backend):
    """A batch on NLSE_radial steps each member as a run of its own would."""
    simu = radial_solver(backend)
    fields = [
        radial_beam(simu, peak, np.complex64) for peak in (WEAK_PEAK, STRONG_PEAK)
    ]
    medium = radial_medium(table)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), np.stack(fields))
    for n, field in enumerate(fields):
        want = run(radial_solver(backend), NonlocalChi(medium, SLAB_LENGTH), field)
        np.testing.assert_allclose(
            out[n], want, rtol=0, atol=BATCH_RTOL * np.abs(want).max()
        )


def record_V(simu, A, z, i, seen):
    """Append a host copy of V after step i."""
    seen.append(as_numpy(simu, simu.V).copy())


def check_the_dim_member_goes_dark(simu, medium, fields, recorder, inside):
    """Run two members, a dim one under an opaque chi and a strong one; check the dim goes dark."""
    seen = []
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    run(
        simu,
        adapter,
        fields,
        callback=record_V,
        callback_args=(seen,),
    )
    dim = [i for i in recorder.intensities if float(i.max()) < OPAQUE_BELOW]
    assert len(dim) == DIM_SOLVES
    assert len(recorder.intensities) - len(dim) == SOLVES
    assert all(state is not None for state in adapter._states)  # a dark slab keeps it
    np.testing.assert_allclose(
        seen[-1][1][inside], 1j * medium.chi_zero.imag, rtol=1e-6
    )
    np.testing.assert_array_equal(seen[-1][0][inside], 0)


def test_a_dark_member_takes_chi_zero_unsolved(medium, backend, monkeypatch):
    """A member whose power fell under DARK_SHARE of its entrance's is not solved."""
    recorder = Recorder(opaque_to_dim_chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver(backend)
    fields = np.stack(
        [beam(simu.XX, simu.YY, peak, np.complex64) for peak in (STRONG_PEAK, DIM_PEAK)]
    )
    inside = np.ones(simu.XX.shape, dtype=bool)
    check_the_dim_member_goes_dark(simu, medium, fields, recorder, inside)


def test_a_dark_member_on_a_radius_takes_chi_zero_unsolved(table, backend, monkeypatch):
    """The same on a radius, its power weighted by the nodes' areas."""
    recorder = Recorder(opaque_to_dim_chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = radial_solver(backend)
    medium = radial_medium(table)
    fields = np.stack(
        [radial_beam(simu, peak, np.complex64) for peak in (STRONG_PEAK, DIM_PEAK)]
    )
    inside = np.asarray(medium.grid.r) < medium.transport.cell_radius
    check_the_dim_member_goes_dark(simu, medium, fields, recorder, inside)


def test_a_slab_is_dark_by_its_power_not_its_peak(medium, backend, monkeypatch):
    """A one-pixel spike, its peak above DARK_SHARE of the entrance's, its power under: dark."""
    recorder = Recorder(absorber_chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver(backend)
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    run(simu, adapter, field)
    solves = len(recorder.intensities)
    top = np.unravel_index(np.argmax(np.abs(field)), field.shape)
    spike = np.zeros_like(field)
    spike[top] = field[top] * math.sqrt(SPIKE_SHARE)
    # The premise: lit by its peak, dark by its power.
    assert SPIKE_SHARE > DARK_SHARE
    assert np.abs(spike[top]) ** 2 < DARK_SHARE * (np.abs(field) ** 2).sum()
    adapter._set_chi(simu, simu._on_backend(spike))
    assert len(recorder.intensities) == solves
    np.testing.assert_allclose(
        as_numpy(simu, simu.V), 1j * medium.chi_zero.imag, rtol=1e-6
    )


def test_a_plane_of_128_squared_in_the_cell_bleaches(table, backend):
    """At 128^2 in a walled cell, saturation leaves more power than Beer's law."""
    simu = solver(backend, window=PLANE_WINDOW, NX=PLANE_N, NY=PLANE_N, L=PLANE_LENGTH)
    medium = medium_on(simu, table, nonlocal_chi.CELL_RADIUS)
    field = beam(simu.XX, simu.YY, PLANE_PEAK, np.complex64, waist=PLANE_WAIST)
    out = run(simu, NonlocalChi(medium, PLANE_SLAB_LENGTH), field, PLANE_LENGTH)
    linear = math.exp(-simu.k * medium.chi_zero.imag * PLANE_LENGTH)
    assert np.all(np.isfinite(out))
    assert linear < power(out, pixel(simu)) / power(field, pixel(simu)) < 1


def test_undersampling_is_refused_for_one_beam(medium):
    """A one-beam medium coarsens by its grid: the option is two beams'."""
    with pytest.raises(ValueError, match="two beams' option"):
        NonlocalChi(medium, SLAB_LENGTH, undersampling=2)


def test_tier_two_refuses_what_it_cannot_be_the_whole_medium_of(medium):
    """A line, a medium of its own, another wavelength, GPE, bad shapes, no slab.

    The medium of its own: a chi table, a V or n2; the bad shapes: a field
    off the grid, a radial medium on a plane or a plane one on a radius, a
    radial medium off the solver's nodes.
    """
    simu = solver()
    weak = beam(simu.XX, simu.YY, WEAK_PEAK, np.complex64)
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    with pytest.raises(ValueError, match="plane"):
        run(solver(cls=NLSE_1d), adapter, weak[0])
    tabled = solver()
    tabled.chi = ChiTable.from_arrays(
        np.array(NODES), np.full(len(NODES), 1j * 1e-6), 1j * 1e-6
    )
    with pytest.raises(ValueError, match="whole medium"):
        run(tabled, adapter, weak)
    with pytest.raises(ValueError, match="a V and"):
        run(solver(V=np.zeros((NY, NX))), adapter, weak)
    with pytest.raises(ValueError, match="whole medium"):
        run(solver(n2=-1e-9), adapter, weak)
    with pytest.raises(ValueError, match="chi is for"):
        run(solver(wvl=795e-9), adapter, weak)
    with pytest.raises(NotImplementedError):
        gpe = GPE(gamma=0, N=1, m=1e-27, window=1e-4, g=0, V=None, NX=NX, NY=NY)
        run(gpe, adapter, weak)
    with pytest.raises(ValueError, match="does not end in the grid"):
        run(simu, adapter, weak[:, :-1])
    radial = NonlocalChi(radial_medium(medium.table), SLAB_LENGTH)
    with pytest.raises(ValueError, match="use NLSE_radial"):
        run(simu, radial, weak)
    on_radius = radial_solver()
    on_radius_field = radial_beam(on_radius, WEAK_PEAK, np.complex64)
    with pytest.raises(ValueError, match="has no plane"):
        run(on_radius, NonlocalChi(medium, SLAB_LENGTH), on_radius_field)
    off_nodes = solver(cls=NLSE_radial, window=RADIAL_REACH, NX=RADIAL_NODES)
    with pytest.raises(ValueError, match="not the solver's"):
        run(off_nodes, radial, on_radius_field)
    for length in (0, math.nan):
        with pytest.raises(ValueError, match="slab_length"):
            NonlocalChi(medium, length)


def test_at_a_factor_of_one_v_is_chi_less_chi_zero_off_the_mask(table, monkeypatch):
    """At a factor of 1, V is chi_map's chi less Re chi(0), zeroed off the box's mask.

    The rule before coarse media, bit for bit: the window of alkalichi's mask
    (alkalichi.ballistic.crop), the box cut at the medium's offset.
    """
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    medium = medium_on(simu, table, NARROW_CELL)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128, x0=WINDOW[0] / 5)
    V = first_slab(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    grid = medium.grid
    window = tuple(
        slice(o, o + n) for o, n in zip(grid.offset, grid.window_shape(), strict=True)
    )
    chi = np.array(recorder.chis[1]).T  # a copy: jax arrays are read-only
    chi[np.asarray(medium.mask)[window].T == 0] = 0
    np.testing.assert_array_equal(V, chi - medium.chi_zero.real)


@pytest.mark.parametrize("factors", COARSE_FACTORS)
def test_a_coarse_medium_gives_the_solvers_own_grids_chi(table, factors):
    """Its first V and the output field, against the medium on the solver's grid."""
    simu = solver(NX=FINER * NX, NY=FINER * NY)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex128, x0=WINDOW[0] / 5)
    fine = NonlocalChi(medium_on(simu, table, math.inf), SLAB_LENGTH)
    coarse = NonlocalChi(medium_on(simu, table, math.inf, factors), SLAB_LENGTH)
    want = first_slab(simu, fine, field)
    scale = np.abs(want - 1j * fine.medium.chi_zero.imag).max()
    got = first_slab(simu, coarse, field)
    np.testing.assert_allclose(got, want, rtol=0, atol=COARSE_V_RTOL * scale)
    want = run(simu, fine, field)
    got = run(simu, coarse, field)
    np.testing.assert_allclose(
        got, want, rtol=0, atol=COARSE_OUT_RTOL * np.abs(want).max()
    )


def test_a_medium_off_the_solvers_every_f_th_point_is_refused(table, monkeypatch):
    """Not a whole factor, shifted, or of another pixel: refused before any solve."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver(NX=FINER * NX, NY=FINER * NY)
    field = beam(simu.XX, simu.YY, STRONG_PEAK, np.complex64)
    for x, y, match in [
        (simu.X[::3], simu.Y, "along x do not divide"),
        (simu.X, simu.Y[1::2], r"y axis is off simu.Y\[::2\]"),
        (np.float32(0.99) * simu.X[::2], simu.Y, r"x axis is off simu.X\[::2\]"),
    ]:
        grid = ballistic.plane_grid(x, y, math.inf)
        medium = nonlocal_chi.nonlocal_medium(
            grid, table, nonlocal_chi.default_transport(table, math.inf)
        )
        with pytest.raises(ValueError, match=match):
            run(simu, NonlocalChi(medium, SLAB_LENGTH), field, 0.0)
    assert recorder.calls == []


def test_a_batch_on_a_coarse_medium_is_its_members_run_alone(
    table, backend, monkeypatch
):
    """Each member hands chi_map its own intensity and state, and runs as alone."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    members = [(WEAK_PEAK, 0.0), (STRONG_PEAK, WINDOW[0] / 8)]
    simu = solver(backend, NX=FINER * NX, NY=FINER * NY)
    medium = medium_on(simu, table, math.inf, (FINER, FINER))
    fields = [beam(simu.XX, simu.YY, peak, np.complex64, x0=x0) for peak, x0 in members]
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), np.stack(fields))
    assert len(recorder.calls) == len(members) * SOLVES
    assert {np.shape(i) for i in recorder.intensities} == {simu.XX.T.shape}
    for n in range(len(members), len(recorder.calls)):
        given, returned = recorder.calls[n][0], recorder.calls[n - len(members)][1]
        assert given.deviation is returned.deviation  # the same member's
    for n, field in enumerate(fields):
        alone = solver(backend, NX=FINER * NX, NY=FINER * NY)
        want = run(alone, NonlocalChi(medium, SLAB_LENGTH), field)
        np.testing.assert_allclose(
            out[n], want, rtol=0, atol=BATCH_RTOL * np.abs(want).max()
        )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("nx, ny, window, factors", TURNED_GRIDS)
def test_v_is_chi_map_of_the_transposed_intensity(
    table, nx, ny, window, factors, dtype
):
    """V is chi_map(I.T).T - Re chi(0) at the field's width; a dark slab's, chi(0)'s."""
    simu = solver(window=window, NX=nx, NY=ny)
    medium = medium_on(simu, table, NARROW_CELL, factors)
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    profile = elliptic_profile(simu.XX, simu.YY, ELLIPSE_CENTRE, ELLIPSE_WAISTS)
    field = (amplitude(STRONG_PEAK) * profile).astype(dtype)
    run(simu, adapter, field, STEP)
    adapter._method, adapter._states = None, [None]  # the CPU solve, cold
    adapter._set_chi(simu, field)
    intensity = INTENSITY_PER_E_SQ * np.abs(field.astype(np.complex128)) ** 2
    chi = nonlocal_chi.chi_map(medium, intensity.T, method=adapter._cpu_method)[0]
    inside = np.hypot(simu.XX, simu.YY) < NARROW_CELL
    shift = medium.chi_zero.real
    want = np.where(inside, np.asarray(chi).T - shift, -shift)
    assert simu.V.dtype == dtype
    if dtype == np.complex128:
        np.testing.assert_allclose(simu.V, want, rtol=TURNED_RTOL)
    else:
        atol = TURNED_SINGLE_ATOL * np.abs(want + shift - medium.chi_zero)[inside].max()
        np.testing.assert_allclose(simu.V, want.astype(dtype), rtol=0, atol=atol)
    adapter._set_chi(simu, DARK_AMPLITUDE * field)
    dark = np.where(inside, medium.chi_zero - shift, -shift)
    np.testing.assert_allclose(simu.V, dark, rtol=1e-6)
