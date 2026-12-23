"""MLX's whole-segment hook, running complex64 segments on libnlse_metal."""

import _thread
import ctypes
import dataclasses
import functools
import math
import re
import threading
import time
import warnings

import numpy as np
import pytest
from helpers import (
    ARGUMENTS,
    INJECTED,
    MLX_FAILURE,
    PHYSICS,
    SMALL,
    failing_runs,
    make,
    mlx_field,
    native_run,
    relative_error,
    run_segment,
)
from NLSE import (
    CNLSE,
    GPE,
    NLSE,
    ChiTable,
    CNLSE_1d,
    Method,
    NLSE_1d,
    NLSE_3d,
    NLSE_radial,
    Splitting,
)
from NLSE.backends import DeviceError, get_backend
from NLSE.backends.backend import LinearStep, Segment
from NLSE.solvers.chi_run import CHI_PEAK_RTOL
from NLSE.solvers.cnlse import COUPLED_BYPASSED, COUPLED_RK4_BYPASSED
from NLSE.solvers.nlse import (
    NATIVE_BYPASSED,
    NONLOCAL_BYPASSED,
    RK4_BYPASSED,
)
from NLSE.utils import __MLX_AVAILABLE__
from scipy.constants import atomic_mass, c, epsilon_0

# A module-level skip, not a mark: the imports below need MLX.
if not __MLX_AVAILABLE__:
    pytest.skip("MLX not available", allow_module_level=True)

from NLSE import _native as native, progress
from NLSE._native import load_library

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

import mlx.core as mx
from NLSE.backends import metal_tuning, mlx_backend
from NLSE.kernels import metal_step, mlx_kernels
from NLSE.kernels.chi import PotentialKind

if metal_step.device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

N = 128
# helpers.PHYSICS made lossless, for the tests of S1's form.
LOSSLESS = {"alpha": 0.0}
WAIST = 5e-4  # m, the beam's, a quarter of helpers.WINDOW's half
Z = 1e-3  # m, helpers.PHYSICS's L
STEPS = 20  # whole steps over Z
V_PEAK = 1e-4  # the real potential's depth, as in test_mlx.py
LOSSY_ALPHA = 0.5  # 1/m, test_mlx.py's LOSSY_ALPHA, solved on MLX
ABSORPTION = 0.1  # Im V / Re V of the absorbing well, test_complex_potential.py's
ABSORBING = 1 - 1j * ABSORPTION  # the absorbing well per unit of its real depth
# helpers.PHYSICS's Isat, 1e5 W/m^2, is a 27th of the beam's peak intensity once
# normalized, 2.7e6: every comparison below saturates, and "real V" adds a
# potential to it.
# Error relative to complex128 CPU, against MLX's own: the native step is held
# to no worse than twice MLX's (spec.md, numerical contract), or than twice
# ROUND_OFF_FLOOR. Both step by increment: at STEPS steps both are complex64
# round-off, 0.9e-6 to 5.9e-6, and differ by chance (native 0.4-4.7x MLX's; at
# 4 STEPS 0.7-1.2x, CNLSE_1d, M3 Max), so the floor is two roundings a step.
ERROR_RATIO = 2.0
ROUND_OFF_FLOOR = 2 * STEPS * float(np.finfo(np.float32).eps)
# The SPM and uniform-gas closed forms, as tests/physics/ runs them.
PLANE_N = 64
SPM_N2, SPM_Z, SPM_STEP = -1e-9, 5e-3, 1e-4  # test_closed_forms.py
# test_closed_forms.py's; measured natively 1.4e-6 at most, MLX 1.1e-6.
SPM_RTOL = 1e-3
MASS = 87 * atomic_mass
GAS_N, GAS_WINDOW, GAS_DENSITY = 32, 100e-6, 1e14  # test_gpe_closed_forms.py
GAS_G, GAS_T = 1e-11, 1e-3  # one radian of -g n t
# rad, test_gpe_closed_forms.py's UNIFORM_PHASE_TOL; measured natively 7.5e-7.
GAS_PHASE_TOL = 1e-4
# m, two cells of the gas's grid: a uniform density is smoothed to itself.
GAS_NL_LENGTH = 2 * GAS_WINDOW / GAS_N
# A non-local length of about one cell of the N-point grid: it changes the
# run by 1.4e-2 against a local one, 1000 times float32's error (measured).
NL_LENGTH = 60e-6  # m
# A plane wave of intensity I (1 + e cos qx) turns by k n2 I z (1 + e R(q) cos qx),
# R(q) = 1 / (1 + (l q)^2): q four periods over the window, l MODULATION_LENGTH
# so R(q) is 0.76, e 0.1, Isat far above I so the phase is unsaturated.
MODULATION_PERIODS, MODULATION_DEPTH, MODULATION_LENGTH = 4, 0.1, 200e-6
UNSATURATED = 1e20  # W/m^2
# Diffraction over SPM_Z turns the modulation by 5e-4 of its phase (measured).
MODULATION_RTOL = 1e-2
# Saturation intensities of the chi(I) tables, one per member, of a saturable
# Kerr medium of helpers.PHYSICS's n2, in W/m^2 around the beam's 2.7e6 peak;
# their nodes span CHI_DECADES of W/m^2.
CHI_ISAT = np.array([1e5, 1e7])
CHI_DECADES, CHI_POINTS_PER_DECADE = (-2, 10), 16
# The cut step of a chi run that stops this many steps short of L, in steps.
CUT_STEP = 0.5
# A pixel of the beam made NaN, away from its centre.
NAN_PIXEL = (3, 3)
# Native against MLX after a refill: both float32, a run's rounding apart.
REFILL_TOL = 1e-4
# Runs of the stepper tests: a chain the donation test counts copies over.
CHAIN_RUNS = 8
# V_scaled (1/m) of two segments sharing a context: a step's phases, 0.15 and
# -0.35 rad over Z / STEPS, tell which one's potential a run read.
OWNER_POTENTIALS = (3.0e3, -7.0e3)
# Steps before a callback halves the step, of STEPS.
HALVED_AFTER = 3
# Splittings a lone plane convolves by (step.cpp's convolves): RK4 keeps its own step.
SPLITTINGS = [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
SPLITTING_IDS = ["lie", "strang", "yoshida"]
# The GPE cloud's waist, a quarter of GAS_WINDOW: its kinetic phase over GAS_T,
# 0.6 rad, is what a stale convolution kernel would get wrong.
CLOUD_WAIST = GAS_WINDOW / 4  # m
# The step a wobbling callback alternates by, a fraction: a new propagator every run.
WOBBLE = 0.1
# The native run a run is interrupted at: between two runs.
INTERRUPTED_AT = 2
# The backend's own, before any test patches it.
OPEN_SEGMENT = mlx_backend.MLXBackend.open_segment
SYNCHRONIZE = mlx_backend.MLXBackend.synchronize
# The volume's energy, J. At ARGUMENTS' 1e-6 J the volume is saturated, so its
# phase barely follows the intensity: the length changes the run by 9.6e-5 there,
# and by 1.4e-2 at 1e-13 J (measured, complex128 CPU, Lie).
NONLOCAL_VOLUME_ENERGY = 1e-13
# An odd length, 3^3 * 5: its half spectrum, ODD_N // 2 + 1 bins, has no Nyquist bin.
ODD_N = 135
# A volume's odd t length, refused a native smoothing (mlx_backend.VOLUME_T_PAIR).
ODD_NT = 15
# A step that does not divide Z, so the run ends on MLX's partial step.
UNEVEN_STEP = 1.07 * Z / STEPS
# NLSE_radial: tests/physics/test_radial.py's beam and lossy saturable Kerr run.
RADIAL_WAVELENGTH = 780e-9  # m, NLSE's default wvl
RADIAL_WINDOW = 6e-3  # m, the disc's diameter
RADIAL_WAIST = 0.5e-3  # m, of the first beam
RADIAL_LAST_WAIST = 0.5  # the last beam's waist, of the first's
RADIAL_POWER = 1.0  # W
RADIAL_PEAK = 2 * RADIAL_POWER / (np.pi * RADIAL_WAIST**2)  # W/m^2, 2 P / (pi w0^2)
RADIAL_AMPLITUDE = np.sqrt(
    2 * RADIAL_PEAK / (c * epsilon_0)
)  # V/m, I = c eps0 |E|^2 / 2
RADIAL_ISAT = 2 * RADIAL_PEAK  # W/m^2: the first beam's peak saturates by a third
RADIAL_LENGTH = 5e-4  # m
RADIAL_PHASE = -1.0  # rad, k n2 I0 L: n2 is chosen for it
RADIAL_ALPHA = 20.0  # 1/m
RADIAL_NL_LENGTH = 100e-6  # m
# Each beam's n2 and alpha, of the shared ones: a batch of member parameters.
RADIAL_MEMBER_SCALES = np.array([1.0, 0.5, 0.25])[:, None]
# (nodes, rows) reaching each tile class of hankel_gemm (step.cpp hankel_class: 2
# columns a row complex, 1 real; mid reads T unstaged up to HANKEL_DIRECT_NODES,
# 3072), nodes a multiple of the class's align (HANKEL_CLASSES) or not.
RADIAL_CASES = {
    "narrow": (512, 1),
    "mid-unaligned": (515, 9),
    "mid-aligned": (1024, 12),
    "mid-staged": (4000, 9),
    "wide-unaligned": (515, 64),
}
# A radial run's error, the most of its beams', relative to complex128 CPU, as a
# share of MLX's product's, with no round-off floor: the product's round-off is
# a draw either way. Split 0.63-1.46 over this file's 20 shapes, RK4 0.53-2.10
# (M3 Max; docs/optimization-log.md, "Which product steps a radial line").
RADIAL_SPREAD = {Method.SPLIT_STEP: 1.6, Method.RK4: 2.2}
# A grid with a prime factor above 13, transformed by Rader's algorithm.
NON_SMOOTH_N = 170
# What a tuned grid may run with: a candidate, not the default.
TUNED = (16, 2)
# The pacer's own, saved before the runs fixture pins it to whole segments.
PACED = progress.Pacer.next
# Gaussian diffraction, as test_closed_forms.py runs it: w(zR) = sqrt(2) w0,
# in a medium longer than zR, 0.16 m, so in one segment.
DIFFRACTION_N, DIFFRACTION_WINDOW, DIFFRACTION_WAIST = 256, 4e-3, 200e-6
DIFFRACTION_L = 1.0  # m
DIFFRACTION_RTOL = 2e-3  # test_closed_forms.py's
# An elliptic beam on a volume with ny != nx: x twice as wide, so at y's
# Rayleigh length x has spread by sqrt(1 + 1/4^2) and y by sqrt(2).
ELLIPSE_X = 2.0
# Seconds the spied run holds the context: another thread's fill would land in it.
HOLD = 0.05
# Beer's law, as test_closed_forms.py runs it: intensity rates in 1/m, over
# distances in m, in steps of BEER_STEP; its relative tolerance, measured
# natively at 4.1e-6 at most.
BEER_ALPHAS, BEER_DISTANCES, BEER_STEP, BEER_RTOL = (
    (5.0, 20.0),
    (1e-2, 5e-2),
    1e-3,
    1e-4,
)
# A uniform potential turning a plane wave by POTENTIAL_PHASE rad and absorbing
# POTENTIAL_ABSORPTION e-folds of intensity over POTENTIAL_Z m; tolerances and
# step are test_closed_forms.py's; measured natively 1.8e-7 and 1.2e-5.
POTENTIAL_Z, POTENTIAL_STEP = 5e-3, 1e-4  # m
POTENTIAL_PHASE, POTENTIAL_ABSORPTION = 1.0, 0.5
POTENTIAL_PHASE_RTOL, POTENTIAL_INTENSITY_RTOL = 1e-3, 1e-4
# Yoshida's order: an off-centre beam oscillating in a harmonic trap V0 (r/w)^2,
# linear, so the error is the splitting's. Steps of Z/8 and Z/16 keep it above
# complex64's floor, about 5e-6 here: measured natively 4.0e-4 then 1.2e-5,
# an order of 5.0.
TRAP_N, TRAP_WINDOW, TRAP_WAIST = 64, 8e-3, 1e-3  # m
TRAP_DEPTH = 3e-5  # V at r = TRAP_WAIST
TRAP_Z = 5e-2  # m
TRAP_STEPS = (8, 16)
REFERENCE_STEPS = 2048  # complex128 CPU, Yoshida
# Fourth order halves the step for 16 times less error; Strang's 4.
YOSHIDA_ORDER = 3.5
# NLSE_1d on LINE_N points and NLSE_3d on VOLUME (ny, nx, nt), unequal so that
# swapped axes show: helpers.ARGUMENTS' solvers, made lossless and local. The
# volume's pulse is a quarter of its time window, ARGUMENTS' 1e-12 s.
LINE_N = 256
VOLUME = (SMALL // 2, SMALL, 2 * SMALL)
PULSE = 2.5e-13  # s
# A pulse uniform across, dispersing alone, as test_closed_forms.py runs it:
# tau(z_D) = sqrt(2) tau0 at z_D = tau0^2 / (2 |D0|), 1.95 mm.
PULSE_N, PULSE_NT, PULSE_WINDOW = 4, 128, 1e-9  # points, points, s
PULSE_DURATION, PULSE_D0 = PULSE_WINDOW / 16, 1e-18  # s, s^2/m
# Members' scales of a batch parameter: three members, shaped to broadcast
# over the grid.
SCALES = np.array([1.0, 2.0, 3.0]).reshape(3, 1, 1)
# The scales of a potential on the first axis of a (2, 3) batch alone.
PART_SCALES = np.array([1.0, 2.0]).reshape(2, 1, 1, 1)
# id: (batch shape of the fields, solver overrides, the scales of the well V
# is, None for no V).
BATCH_CASES = {
    "fields": ((3,), {}, None),
    "n2": ((3,), {"n2": PHYSICS["n2"] * SCALES}, None),
    "alpha": ((3,), {"alpha": LOSSY_ALPHA * SCALES}, None),
    "Isat": ((3,), {"Isat": PHYSICS["Isat"] * SCALES}, None),
    "V": ((3,), {}, SCALES),
    "V on part of the batch": ((2, 3), {}, PART_SCALES),
    "two axes": (
        (2, 2),
        {"n2": PHYSICS["n2"] * np.array([[1.0, 2.0], [3.0, 4.0]]).reshape(2, 2, 1, 1)},
        None,
    ),
}

# A grid medium's profile along x, of its term's value (dimensionless): broadcast over
# the grid by the solver, along y where transposed.
GRID_PROFILE = np.linspace(0.5, 1.5, N)
# id: a grid medium's solver overrides, its term spread by GRID_PROFILE.
GRID_MEDIA = {
    "n2": {"n2": PHYSICS["n2"] * GRID_PROFILE},
    "alpha": {"alpha": LOSSY_ALPHA * GRID_PROFILE},
    "Isat": {"Isat": PHYSICS["Isat"] * GRID_PROFILE[:, None]},
}
# The medium of the constant-grid test, a value each term.
CONSTANT_MEDIUM = {"n2": PHYSICS["n2"], "alpha": LOSSY_ALPHA, "Isat": PHYSICS["Isat"]}
# A grid of one value against those numbers, max |difference| / max |run|: 2.5e-7 to
# 7.9e-7 natively (M3 Max): test_broadcasting.py's CONSTANT_GRID_FRACTION.
CONSTANT_GRID_TOL = 2e-6

# The library's method for each of the solver's.
METHODS = {
    Method.SPLIT_STEP: metal_step.METHOD_SPLIT,
    Method.RK4: metal_step.METHOD_RK4,
}
# (method, splitting) a closed form runs by: RK4 takes no splitting.
STEPPINGS = [
    (Method.SPLIT_STEP, Splitting.LIE),
    (Method.SPLIT_STEP, Splitting.STRANG),
    (Method.RK4, Splitting.LIE),
]
STEPPING_IDS = ["lie", "strang", "RK4"]
# (method, name): each method's bypassed names, a non-local run's added.
BYPASSED = [
    *((Method.SPLIT_STEP, name) for name in NATIVE_BYPASSED + NONLOCAL_BYPASSED),
    *((Method.RK4, name) for name in RK4_BYPASSED + NONLOCAL_BYPASSED),
]
# A coupled solver's, with Yoshida: CNLSE never merges its Strang halves.
COUPLED_STEPPINGS = [
    *STEPPINGS[:2],
    (Method.SPLIT_STEP, Splitting.YOSHIDA),
    STEPPINGS[2],
]
COUPLED_IDS = ["lie", "strang", "yoshida", "RK4"]
COUPLED_BYPASSED_CASES = [
    *((Method.SPLIT_STEP, name) for name in COUPLED_BYPASSED + NONLOCAL_BYPASSED),
    *((Method.RK4, name) for name in COUPLED_RK4_BYPASSED + NONLOCAL_BYPASSED),
]
# rad/m, helpers' _RABI omega: omega Z / 2 is half a radian.
RABI_OMEGA = 1e3
# P2 / P1 against tan(omega Z / 2)**2; measured natively 7.8e-7 at most.
RABI_RTOL = 1e-5
# A coupled batch's per-pair n2 and omega, of the shared ones: (pairs, 1, 1, 1).
PAIR_SCALES = np.array([1.0, 0.5]).reshape(-1, 1, 1, 1)
# A coupled field's components.
PAIR = 2
# Component 2's amplitude, of component 1's, in the closed forms.
SECOND_AMPLITUDE = 0.5
# Members of a batch a single field is broadcast over, by g alone.
BROADCAST_MEMBERS = 3
# Amplitudes of a wide coupled batch's members along its second axis, of the pair's.
WIDE_AMPLITUDES = np.linspace(1.0, 0.5, BROADCAST_MEMBERS)
# How a field may lie in MLX's memory: the native step reads each from a
# row-major copy (the MLX extension's row_major).
LAYOUTS = ["row-major", "fortran", "transposed view", "slice"]
# Elements of a field buffer too short for any context.
SHORT_BUFFER = 4


@pytest.fixture
def runs(monkeypatch):
    """Pin the tuner to VkFFT's own, and yield the native runs made.

    Pinned, so a fresh cache's measurement runs are not counted: every run
    recorded is a segment's. A segment is one run (``whole_segment``).
    """
    monkeypatch.setattr(
        metal_tuning, "setting", lambda grid, batch: metal_tuning.UNTUNED
    )
    monkeypatch.setattr(metal_tuning, "hankel_product", native_product)
    monkeypatch.setattr(metal_tuning, "rk4_setting", split_setting)
    monkeypatch.setattr(metal_tuning, "nonlocal_setting", split_setting)
    monkeypatch.setattr(progress.Pacer, "next", whole_segment)
    metal_tuning.forget_contexts()
    calls = []
    launch = mlx_backend.MetalStepper._launch
    recorder = functools.partialmethod(recorded_run, launch, calls)
    monkeypatch.setattr(mlx_backend.MetalStepper, "_launch", recorder)
    yield calls
    metal_tuning.forget_contexts()


def native_product(nodes, rows, *, non_local):
    """``metal_tuning.hankel_product`` pinned to libnlse_metal's."""
    return metal_tuning.Product.NATIVE


def split_setting(grid, batch):
    """``rk4_setting`` or ``nonlocal_setting`` pinned to the split step's, as then pinned."""
    return metal_tuning.setting(grid, batch)


def takes_axes(method, nl_length, columns):
    """Return whether a run on ``columns`` fused columns takes a term per axis."""
    return method is Method.RK4 and nl_length == 0 and columns > 0


def full_operator(asked, grid, batch):
    """``metal_tuning.rk4_setting`` pinned to the full operator, grid appended."""
    asked.append(grid)
    return metal_tuning.Setting(TUNED[0])


def one_step(self, left):
    """``Pacer.next`` pinned to one step a run."""
    return 1


def whole_segment(self, left):
    """``Pacer.next`` pinned to the steps left: a segment is one run."""
    return left


def recorded_run(self, run, calls, *args):
    """``MetalStepper._launch``, its ``(params, field)`` appended to ``calls`` first."""
    calls.append(args)
    return run(self, *args)


def untuned(grid, batch):
    """``metal_tuning.setting`` pinned to VkFFT's own, for any grid."""
    return metal_tuning.UNTUNED


@pytest.fixture
def grid_runs(runs, monkeypatch):
    """``runs``, its tuner pin also taking a volume's three lengths."""
    monkeypatch.setattr(metal_tuning, "setting", untuned)
    return runs


def beam(simu, dtype=np.complex64):
    """Return a Gaussian beam on the solver's grid."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(dtype)


def well(simu):
    """Return a real Gaussian potential well on the solver's grid."""
    return (-V_PEAK * np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)).astype(np.float32)


def absorbing_well(simu):
    """Return ``well`` with an absorbing imaginary part, complex64."""
    return (well(simu) * ABSORBING).astype(np.complex64)


def decline(self, segment):
    """``MLXBackend.open_segment`` declining every segment: MLX steps it."""
    return None


def propagate(
    backend,
    splitting,
    potential,
    dtype,
    delta_z=Z / STEPS,
    n=N,
    method=Method.SPLIT_STEP,
    **overrides,
):
    """Return the beam after Z on a backend, in complex128.

    ``potential`` is None or a function of the solver giving its V.
    """
    simu = make(NLSE, backend, n=n, **(LOSSLESS | overrides))
    if potential is not None:
        simu.V = potential(simu)
    out = simu.out_field(
        beam(simu, dtype),
        Z,
        delta_z=delta_z,
        splitting=splitting,
        method=method,
        verbose=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


def errors(monkeypatch, splitting, potential=well, **kwargs):
    """Return the native and MLX errors against CPU complex128."""
    reference = propagate("CPU", splitting, potential, np.complex128, **kwargs)
    native = propagate("MLX", splitting, potential, np.complex64, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = propagate("MLX", splitting, potential, np.complex64, **kwargs)
    return relative_error(native, reference), relative_error(mlx, reference)


def error_bound(mlx_error):
    """Return the native step's error bound: ERROR_RATIO of MLX's, above ROUND_OFF_FLOOR."""
    return ERROR_RATIO * max(mlx_error, ROUND_OFF_FLOOR)


def propagate_batch(backend, dtype, lead, overrides, v_scales, method):
    """Return beams of widths 1 to 2 WAIST, batch shape ``lead``, after Z.

    The beams are on a backend, stepped by ``method``, returned in complex128;
    V is ``well`` times ``v_scales``, or none for None.
    """
    simu = make(NLSE, backend, n=N, **(LOSSLESS | overrides))
    if v_scales is not None:
        simu.V = (well(simu) * v_scales).astype(np.float32)
    widths = np.linspace(1.0, 2.0, math.prod(lead)).reshape((*lead, 1, 1)) * WAIST
    field = np.exp(-(simu.XX**2 + simu.YY**2) / widths**2).astype(dtype)
    out = simu.out_field(field, Z, delta_z=Z / STEPS, method=method, verbose=False)
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


@pytest.mark.parametrize(
    ("splitting", "potential", "overrides"),
    [
        (Splitting.LIE, None, {}),
        (Splitting.LIE, well, {}),
        (Splitting.STRANG, None, {}),
        (Splitting.STRANG, well, {}),
        (Splitting.LIE, well, {"alpha": LOSSY_ALPHA}),
        (Splitting.STRANG, well, {"alpha": LOSSY_ALPHA}),
        (Splitting.LIE, absorbing_well, {}),
        (Splitting.STRANG, absorbing_well, {}),
        (Splitting.YOSHIDA, well, {}),
        (Splitting.YOSHIDA, absorbing_well, {"alpha": LOSSY_ALPHA}),
    ],
    ids=[
        "lie",
        "lie-real V",
        "strang",
        "strang-real V",
        "lie-loss",
        "strang-loss",
        "lie-complex V",
        "strang-complex V",
        "yoshida",
        "yoshida-loss-complex V",
    ],
)
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
def test_a_segment_is_as_close_to_cpu_as_mlx(
    runs, monkeypatch, splitting, potential, overrides, nl_length
):
    """One native run per segment, within ERROR_RATIO of MLX's error, per form."""
    native, mlx = errors(
        monkeypatch, splitting, potential, nl_length=nl_length, **overrides
    )
    assert len(runs) == 1
    assert runs[0][0].nonlocal_response == int(nl_length > 0)
    assert native <= error_bound(mlx)


@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_a_propagator_with_a_cross_term_runs_natively_on_the_grid(
    runs, monkeypatch, splitting, nl_length
):
    """Without factors the native step reads the full propagator, as MLX does."""
    monkeypatch.setattr(NLSE, "_dispersion_axes", lambda self: None)
    native, mlx = errors(monkeypatch, splitting, nl_length=nl_length)
    assert len(runs) == 1
    assert runs[0][0].propagator == metal_step.PROPAGATOR_GRID
    assert runs[0][0].nonlocal_response == int(nl_length > 0)
    assert native <= error_bound(mlx)


@pytest.mark.parametrize(
    ("potential", "overrides"),
    [
        (None, {}),
        (well, {}),
        (well, {"alpha": LOSSY_ALPHA}),
        (absorbing_well, {"alpha": LOSSY_ALPHA}),
    ],
    ids=["no V", "real V", "loss-real V", "loss-complex V"],
)
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("columns", [0, TUNED[1]], ids=["VkFFT", "fused columns"])
def test_an_rk4_segment_runs_natively_as_close_to_cpu_as_mlx(
    runs, monkeypatch, potential, overrides, nl_length, columns
):
    """One native RK4 program per form, on a term per axis where local on fused columns."""
    chosen = metal_tuning.Setting(TUNED[0], columns)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: chosen)
    native, mlx = errors(
        monkeypatch,
        Splitting.LIE,
        potential,
        nl_length=nl_length,
        method=Method.RK4,
        **overrides,
    )
    assert len(runs) == 1
    params = runs[0][0]
    assert params.method == metal_step.METHOD_RK4
    axes = columns > 0 and nl_length == 0
    assert params.propagator == (
        metal_step.PROPAGATOR_AXES if axes else metal_step.PROPAGATOR_GRID
    )
    assert params.nonlocal_response == int(nl_length > 0)
    assert native <= error_bound(mlx)


def test_an_rk4_operator_with_a_cross_term_stays_on_the_grid(runs, monkeypatch):
    """No term per axis: a fused context's RK4 keeps the full operator."""
    tuned = metal_tuning.Setting(*TUNED)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: tuned)
    monkeypatch.setattr(NLSE, "_dispersion_planes", lambda self: None)
    native, mlx = errors(monkeypatch, Splitting.LIE, method=Method.RK4)
    assert [params.propagator for params, _ in runs] == [metal_step.PROPAGATOR_GRID]
    assert native <= error_bound(mlx)


@pytest.mark.parametrize("operator", ["AXES", "GRID"])
def test_rk4_keeps_the_tuned_operator_at_a_new_step(runs, monkeypatch, operator):
    """Fused columns alone do not choose: the tuner does, once, for every step size."""
    tuned = metal_tuning.Setting(*TUNED)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: tuned)
    asked = []
    if operator == "GRID":
        pinned = functools.partial(full_operator, asked)
        monkeypatch.setattr(metal_tuning, "rk4_setting", pinned)
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.out_field(
        beam(simu),
        Z,
        delta_z=Z / STEPS,
        callback=halved_once,
        verbose=False,
        method=Method.RK4,
    )
    assert len({params.rk4_dz for params, _ in runs}) == 2
    expected = getattr(metal_step, f"PROPAGATOR_{operator}")
    assert {params.propagator for params, _ in runs} == {expected}
    assert len(asked) == (operator == "GRID")


@pytest.mark.parametrize(
    ("method", "nl_length", "tuner"),
    [
        (Method.SPLIT_STEP, 0.0, None),
        (Method.SPLIT_STEP, NL_LENGTH, "nonlocal_setting"),
        (Method.RK4, NL_LENGTH, None),
        (Method.RK4, 0.0, "rk4_setting"),
    ],
    ids=["split", "non-local split", "non-local RK4", "local RK4"],
)
def test_a_run_asks_for_its_own_tuner_alone(
    runs, monkeypatch, method, nl_length, tuner
):
    """No other run on fused columns starts a race, or pays for it."""
    tuned = metal_tuning.Setting(*TUNED)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: tuned)
    asked = {"rk4_setting": [], "nonlocal_setting": []}
    for name, grids in asked.items():
        pinned = functools.partial(full_operator, grids)
        monkeypatch.setattr(metal_tuning, name, pinned)
    propagate(
        "MLX", Splitting.LIE, well, np.complex64, method=method, nl_length=nl_length
    )
    assert len(runs) == 1
    assert [name for name in asked if asked[name]] == ([tuner] if tuner else [])
    if tuner is not None:
        assert len(asked[tuner]) == 1


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_non_local_run_cut_by_its_pacer_keeps_every_bit(splitting, runs, monkeypatch):
    """Native non-local runs of the pacer's floor give the bits of one run."""
    tuned = metal_tuning.Setting(*TUNED)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: tuned)
    whole = propagate("MLX", splitting, well, np.complex64, nl_length=NL_LENGTH)
    runs.clear()
    monkeypatch.setattr(progress.Pacer, "next", PACED)
    monkeypatch.setattr(mlx_backend.MLXBackend, "run_seconds", 0.0)
    cut = propagate("MLX", splitting, well, np.complex64, nl_length=NL_LENGTH)
    assert len(runs) == STEPS // 2
    np.testing.assert_array_equal(cut, whole)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("case", list(BATCH_CASES))
@pytest.mark.parametrize("columns", [0, TUNED[1]], ids=["VkFFT", "fused columns"])
def test_a_batch_is_as_close_to_cpu_as_mlx(
    runs, monkeypatch, case, nl_length, method, columns
):
    """A batch, its parameters shared or broadcast over it, natively in one run."""
    chosen = metal_tuning.Setting(TUNED[0], columns)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: chosen)
    lead, overrides, v_scales = BATCH_CASES[case]
    overrides = overrides | {"nl_length": nl_length}
    run = functools.partial(
        propagate_batch,
        lead=lead,
        overrides=overrides,
        v_scales=v_scales,
        method=method,
    )
    reference = run("CPU", np.complex128)
    native = run("MLX", np.complex64)
    assert len(runs) == 1
    axes = runs[0][0].propagator == metal_step.PROPAGATOR_AXES
    assert axes == takes_axes(method, nl_length, columns)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = run("MLX", np.complex64)
    assert native.shape == mlx.shape == (*lead, N, N)
    for m in np.ndindex(lead):
        native_error = relative_error(native[m], reference[m])
        mlx_error = relative_error(mlx[m], reference[m])
        assert native_error <= error_bound(mlx_error)


def test_a_one_value_n2_keeps_the_batch_axis(runs):
    """A parameter of shape (1, 1, 1) keeps the batch axis of the output."""
    simu = make(
        NLSE, "MLX", n=N, **(LOSSLESS | {"n2": np.full((1, 1, 1), PHYSICS["n2"])})
    )
    out = simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    assert len(runs) == 1
    assert out.shape == (1, N, N)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(("method", "splitting"), COUPLED_STEPPINGS, ids=COUPLED_IDS)
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("medium", list(GRID_MEDIA))
@pytest.mark.parametrize("columns", [0, TUNED[1]], ids=["VkFFT", "fused columns"])
def test_a_grid_medium_takes_the_native_step(
    runs, monkeypatch, medium, nl_length, method, splitting, columns
):
    """n2, alpha or Isat on the grid: one native run, within ERROR_RATIO of MLX's error."""
    chosen = metal_tuning.Setting(TUNED[0], columns)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: chosen)
    native, mlx = errors(
        monkeypatch,
        splitting,
        nl_length=nl_length,
        method=method,
        **GRID_MEDIA[medium],
    )
    assert len(runs) == 1
    axes = runs[0][0].propagator == metal_step.PROPAGATOR_AXES
    assert axes == takes_axes(method, nl_length, columns)
    assert native <= error_bound(mlx)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(("method", "splitting"), COUPLED_STEPPINGS, ids=COUPLED_IDS)
def test_a_constant_grid_runs_natively_as_its_numbers(runs, method, splitting):
    """n2, alpha and Isat each a grid of one value: native as the numbers are, as they run."""
    spread = {k: np.full((N, N), v) for k, v in CONSTANT_MEDIUM.items()}
    numbers, grid = (
        propagate("MLX", splitting, well, np.complex64, method=method, **medium)
        for medium in (CONSTANT_MEDIUM, spread)
    )
    assert len(runs) == 2
    assert relative_error(grid, numbers) <= CONSTANT_GRID_TOL


def beam_after(simu):
    """Return the beam after Z on simu, in complex128."""
    out = simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


def test_a_solver_steps_a_grid_medium_between_scalar_ones(runs):
    """n2 a number, a grid, a number on one solver: each run native and its medium's own."""
    media = [PHYSICS["n2"], PHYSICS["n2"] * GRID_PROFILE, PHYSICS["n2"]]
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    got = []
    for n2 in media:
        simu.n2 = n2
        got.append(beam_after(simu))
    alone = [
        beam_after(make(NLSE, "MLX", n=N, **(LOSSLESS | {"n2": n2}))) for n2 in media
    ]
    assert len(runs) == 2 * len(media)
    for mine, theirs in zip(got, alone, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert relative_error(got[1], got[0]) > ROUND_OFF_FLOOR  # the grid's own run


@pytest.mark.parametrize(
    "n2",
    [PHYSICS["n2"] * SCALES, PHYSICS["n2"] * SCALES * GRID_PROFILE],
    ids=["members", "grid"],
)
@pytest.mark.parametrize("columns", [0, TUNED[1]], ids=["VkFFT", "fused columns"])
def test_an_rk4_medium_of_members_broadcasts_a_lone_field(
    runs, monkeypatch, n2, columns
):
    """A medium of 3 members on an unbatched field under RK4: one native run, a member each."""
    chosen = metal_tuning.Setting(TUNED[0], columns)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: chosen)
    stepping = {"method": Method.RK4, "n2": n2}
    native = propagate("MLX", Splitting.LIE, well, np.complex64, **stepping)
    reference = propagate("CPU", Splitting.LIE, well, np.complex128, **stepping)
    assert len(runs) == 1
    axes = runs[0][0].propagator == metal_step.PROPAGATOR_AXES
    assert axes == takes_axes(Method.RK4, 0.0, columns)
    assert native.shape == reference.shape == (len(SCALES), N, N)
    for m in range(len(SCALES)):
        assert relative_error(native[m], reference[m]) <= error_bound(0.0)


def test_a_parameter_without_grid_axes_declines(runs):
    """A parameter of shape (3,) is not one value per grid: MLX raises."""
    simu = make(
        NLSE,
        "MLX",
        n=N,
        **(LOSSLESS | {"n2": PHYSICS["n2"] * np.array([1.0, 2.0, 3.0])}),
    )
    field = np.stack([beam(simu)] * 3)
    with pytest.raises(ValueError, match="broadcast"):
        simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []


def propagate_pair(cls, backend, dtype, *, method, splitting, nl_length, grid=False):
    """Return a lit pair after Z on a backend, in complex128.

    Its components' parameters differ (helpers.make's symmetric=False), with
    loss, cross-phase, the Rabi coupling and an absorbing potential; with
    ``grid``, every medium term held is spread over the grid by GRID_PROFILE.
    """
    simu = make(
        cls, backend, n=N, symmetric=False, omega=RABI_OMEGA, nl_length=nl_length
    )
    held = [s for s in simu._MEDIUM_SLOTS if getattr(simu, s) is not None]
    for slot in held if grid else ():
        setattr(simu, slot, getattr(simu, slot) * GRID_PROFILE)
    first = envelope(simu) if cls is CNLSE_1d else beam(simu, np.complex128)
    simu.V = (-V_PEAK * ABSORBING * np.abs(first) ** 2).astype(np.complex64)
    second = SECOND_AMPLITUDE * np.roll(first, N // 8, axis=-1)
    out = simu.out_field(
        np.stack([first, second]).astype(dtype),
        Z,
        delta_z=Z / STEPS,
        splitting=splitting,
        method=method,
        verbose=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(("method", "splitting"), COUPLED_STEPPINGS, ids=COUPLED_IDS)
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
def test_a_coupled_run_is_as_close_to_cpu_as_mlx(
    runs, monkeypatch, cls, nl_length, method, splitting
):
    """One coupled native run per segment, within ERROR_RATIO of MLX's error."""
    stepping = {"method": method, "splitting": splitting, "nl_length": nl_length}
    reference = propagate_pair(cls, "CPU", np.complex128, **stepping)
    native = propagate_pair(cls, "MLX", np.complex64, **stepping)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = propagate_pair(cls, "MLX", np.complex64, **stepping)
    factors = cls is CNLSE and method is Method.SPLIT_STEP  # a plane's exponentials
    kind = metal_step.PROPAGATOR_SEPARABLE if factors else metal_step.PROPAGATOR_GRID
    assert [(p.coupled, p.nonlocal_response, p.propagator) for p, _ in runs] == [
        (1, int(nl_length > 0), kind)
    ]
    assert relative_error(native, reference) <= error_bound(
        relative_error(mlx, reference)
    )


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(("method", "splitting"), COUPLED_STEPPINGS, ids=COUPLED_IDS)
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
def test_a_coupled_grid_medium_takes_the_native_step(
    runs, monkeypatch, cls, nl_length, method, splitting
):
    """Every medium term of a pair on the grid: one native run, within ERROR_RATIO of MLX's."""
    stepping = {"method": method, "splitting": splitting, "nl_length": nl_length}
    reference = propagate_pair(cls, "CPU", np.complex128, grid=True, **stepping)
    native = propagate_pair(cls, "MLX", np.complex64, grid=True, **stepping)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = propagate_pair(cls, "MLX", np.complex64, grid=True, **stepping)
    assert [p.coupled for p, _ in runs] == [1]
    assert relative_error(native, reference) <= error_bound(
        relative_error(mlx, reference)
    )


def test_a_grid_omega_steps_on_mlx(runs):
    """A grid omega rotates no pair as one: the segment steps on MLX."""
    simu = make(CNLSE, "MLX", n=N, omega=RABI_OMEGA * GRID_PROFILE)
    first = beam(simu)
    out = simu.out_field(np.stack([first, first]), Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []
    assert np.all(np.isfinite(np.asarray(out)))


def propagate_pairs(backend, dtype, method, *, per_member, potential, wide):
    """Return a batch of lit pairs after Z on a backend, in complex128.

    With ``per_member``, n2 and omega are one per pair, PAIR_SCALES of each.
    ``potential`` (``well``, ``absorbing_well`` or None) gives V times
    PAIR_SCALES, one per pair, on components that differ (symmetric=False).
    ``wide`` makes the batch (2, BROADCAST_MEMBERS), V over its first axis.
    """
    scales = PAIR_SCALES[:, None] if wide else PAIR_SCALES
    simu = make(
        CNLSE,
        backend,
        n=N,
        symmetric=potential is None,
        omega=RABI_OMEGA,
        alpha=LOSSY_ALPHA,
    )
    if per_member:
        simu.n2 = PHYSICS["n2"] * scales
        simu.omega = RABI_OMEGA * scales
    if potential is not None:
        V = potential(simu)
        simu.V = (V * scales).astype(V.dtype)
    first = beam(simu, np.complex128)
    pair = np.stack([first, SECOND_AMPLITUDE * np.roll(first, N // 8, -1)])
    fields = np.stack([pair, pair[::-1]])
    if wide:
        fields = fields[:, None] * WIDE_AMPLITUDES.reshape(-1, 1, 1, 1)
    out = simu.out_field(
        fields.astype(dtype),
        Z,
        delta_z=Z / STEPS,
        method=method,
        verbose=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


@pytest.mark.parametrize(
    ("per_member", "potential", "kind", "wide"),
    [
        (False, None, PotentialKind.NONE, False),
        (True, None, PotentialKind.NONE, False),
        (True, well, PotentialKind.REAL, False),
        (True, absorbing_well, PotentialKind.COMPLEX, False),
        (True, well, PotentialKind.REAL, True),
    ],
    ids=[
        "fields",
        "fields and parameters",
        "fields, parameters and V",
        "fields, parameters and complex V",
        "a (2, 3) batch, V over its first axis",
    ],
)
@pytest.mark.parametrize("method", list(METHODS))
def test_a_coupled_batch_is_as_close_to_cpu_as_mlx(
    runs, monkeypatch, method, per_member, potential, kind, wide
):
    """Pairs in one native run, n2, omega and V one per pair or shared.

    Native against MLX to REFILL_TOL, as test_a_new_step_retargets_the_stepper.
    """
    run = functools.partial(
        propagate_pairs,
        method=method,
        per_member=per_member,
        potential=potential,
        wide=wide,
    )
    reference = run("CPU", np.complex128)
    native = run("MLX", np.complex64)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = run("MLX", np.complex64)
    assert [(p.coupled, p.potential) for p, _ in runs] == [(1, kind)]
    assert relative_error(native, mlx) < REFILL_TOL
    assert relative_error(native, reference) <= error_bound(
        relative_error(mlx, reference)
    )


@pytest.mark.parametrize(("method", "splitting"), COUPLED_STEPPINGS, ids=COUPLED_IDS)
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
def test_a_coupled_pair_exchanges_power_as_tan_squared(runs, cls, method, splitting):
    """Component 1 lit alone ends with P2 / P1 = tan(omega Z / 2)**2, natively."""
    simu = make(cls, "MLX", n=PLANE_N, alpha=0.0, n2=0.0, n12=0.0, omega=RABI_OMEGA)
    grid = (PLANE_N,) if cls is CNLSE_1d else (PLANE_N, PLANE_N)
    field = np.zeros((PAIR, *grid), np.complex64)
    field[0] = 1
    out = simu.out_field(
        field,
        Z,
        delta_z=Z / STEPS,
        splitting=splitting,
        method=method,
        verbose=False,
        normalize=False,
    )
    assert [params.coupled for params, _ in runs] == [1]
    power = np.mean(np.abs(np.asarray(simu._backend.to_numpy(out))) ** 2, axis=-1)
    ratio = float(np.mean(power[1]) / np.mean(power[0]))
    assert ratio == pytest.approx(np.tan(RABI_OMEGA * Z / 2) ** 2, rel=RABI_RTOL)


@pytest.mark.parametrize(("method", "splitting"), STEPPINGS, ids=STEPPING_IDS)
def test_uncoupled_components_each_turn_as_the_closed_form(runs, method, splitting):
    """n12 = omega = 0: each turns by ``k_c n2_c I_c z sat``, natively.

    sat is the pair's, ``1 / (1 + I1 / Isat1 + I2 / Isat2)``: one field's
    ``k n2 I z / (1 + I / Isat)`` where the other is dark.
    """
    probe = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=SPM_N2)
    intensity = 1.0 / (probe.k * abs(SPM_N2) * SPM_Z)  # about one radian
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    simu = make(
        CNLSE,
        "MLX",
        n=PLANE_N,
        symmetric=False,
        alpha=0.0,
        n2=SPM_N2,
        n12=0.0,
        Isat=intensity,
        L=SPM_Z,
    )
    simu.alpha2 = 0.0
    amplitudes = np.array([1.0, SECOND_AMPLITUDE]) * amplitude
    field = np.ones((PAIR, PLANE_N, PLANE_N)) * amplitudes[:, None, None]
    out = simu.out_field(
        field.astype(np.complex64),
        SPM_Z,
        delta_z=SPM_STEP,
        splitting=splitting,
        method=method,
        verbose=False,
        normalize=False,
    )
    assert [(params.coupled, params.method) for params, _ in runs] == [
        (1, METHODS[method])
    ]
    I1, I2 = c * epsilon_0 / 2 * amplitudes**2
    sat = 1 / (1 + I1 / simu.I_sat + I2 / simu.I_sat2)
    expected = [
        simu.k * simu.n2 * I1 * SPM_Z * sat,
        simu.k2 * simu.n22 * I2 * SPM_Z * sat,
    ]
    phase = np.angle(np.asarray(simu._backend.to_numpy(out))[:, 0, 0])
    np.testing.assert_allclose(phase, expected, rtol=SPM_RTOL)


@pytest.mark.parametrize("saturation", [1.0, 0.25], ids=["I_sat=I", "I_sat=I/4"])
@pytest.mark.parametrize(("method", "splitting"), STEPPINGS, ids=STEPPING_IDS)
def test_self_phase_modulation_matches_the_closed_form(
    runs, method, splitting, saturation
):
    """A plane wave's self-phase is ``k n2 I z / (1 + I / Isat)``, natively."""
    probe = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=SPM_N2)
    intensity = 1.0 / (probe.k * abs(SPM_N2) * SPM_Z)  # about one radian
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    isat = saturation * intensity
    simu = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=SPM_N2, Isat=isat, L=SPM_Z)
    field = np.full((PLANE_N, PLANE_N), amplitude, dtype=np.complex64)
    out = simu.out_field(
        field,
        SPM_Z,
        delta_z=SPM_STEP,
        splitting=splitting,
        method=method,
        verbose=False,
        normalize=False,
    )
    assert [params.method for params, _ in runs] == [METHODS[method]]
    expected = simu.k * SPM_N2 * intensity * SPM_Z / (1 + intensity / isat)
    phase = float(np.angle(np.asarray(simu._backend.to_numpy(out))[0, 0]))
    assert phase == pytest.approx(expected, rel=SPM_RTOL)


@pytest.mark.parametrize("nl_length", [0.0, GAS_NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize(("method", "splitting"), STEPPINGS, ids=STEPPING_IDS)
def test_a_uniform_gas_turns_at_minus_g_n(runs, method, splitting, nl_length):
    """A GPE propagates natively: ``psi(t) = sqrt(n) exp(-i g n t)``."""
    simu = GPE(
        nl_length=nl_length,
        gamma=0.0,
        N=GAS_DENSITY * GAS_WINDOW**2,
        window=GAS_WINDOW,
        g=GAS_G,
        V=None,
        m=MASS,
        NX=GAS_N,
        NY=GAS_N,
        backend="MLX",
    )
    psi = np.ones((GAS_N, GAS_N), dtype=np.complex64)
    out = simu.out_field(psi, GAS_T, splitting=splitting, method=method, verbose=False)
    assert [params.method for params, _ in runs] == [METHODS[method]]
    out = np.asarray(simu._backend.to_numpy(out))
    expected = -GAS_G * GAS_DENSITY * GAS_T
    assert np.max(np.abs(np.angle(out * np.exp(-1j * expected)))) < GAS_PHASE_TOL


@pytest.mark.parametrize(("method", "splitting"), STEPPINGS, ids=STEPPING_IDS)
@pytest.mark.parametrize(
    ("kwargs", "segments"),
    [
        ({"delta_z": UNEVEN_STEP}, 1),
        ({"delta_z": -Z / STEPS}, 1),
        ({"L": Z / 2}, 2),
        ({"n": NON_SMOOTH_N}, 1),
    ],
    ids=["z not a multiple of the step", "backward", "out of the medium", "170x170"],
)
def test_a_native_run_is_as_close_to_cpu_as_mlx(
    runs, monkeypatch, method, splitting, kwargs, segments
):
    """A cut last step, a backward run, a second segment at g = 0, Rader's grid."""
    native, mlx = errors(monkeypatch, splitting, method=method, **kwargs)
    assert [params.method for params, _ in runs] == [METHODS[method]] * segments
    assert native <= error_bound(mlx)


def test_a_tuned_setting_is_as_close_to_cpu_as_mlx(runs, monkeypatch):
    """A context made with a measured setting, not the defaults."""
    tuned = metal_tuning.Setting(*TUNED)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: tuned)
    native, mlx = errors(monkeypatch, Splitting.STRANG)
    assert len(runs) == 1
    step = metal_tuning.tuned_step((N, N))
    assert (step.coalesced_bytes, step.fused_columns) == TUNED
    assert native <= error_bound(mlx)


@pytest.mark.parametrize("method", list(METHODS))
def test_a_gaussian_beam_diffracts_at_the_closed_form_rate(runs, method):
    """``w(zR) = sqrt(2) w0``, in metres: the propagator's diffraction, natively."""
    simu = make(
        NLSE,
        "MLX",
        n=DIFFRACTION_N,
        alpha=0.0,
        n2=0.0,
        window=DIFFRACTION_WINDOW,
        L=DIFFRACTION_L,
    )
    xx, yy = simu.XX, simu.YY
    field = np.exp(-(xx**2 + yy**2) / DIFFRACTION_WAIST**2).astype(np.complex64)
    z_rayleigh = simu.k * DIFFRACTION_WAIST**2 / 2
    out = simu.out_field(
        field, z_rayleigh, method=method, verbose=False, normalize=False
    )
    assert [params.method for params, _ in runs] == [METHODS[method]]
    intensity = np.abs(np.asarray(simu._backend.to_numpy(out))) ** 2
    waist = np.sqrt(2 * np.sum(intensity * (xx**2 + yy**2)) / np.sum(intensity))
    assert waist == pytest.approx(np.sqrt(2) * DIFFRACTION_WAIST, rel=DIFFRACTION_RTOL)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("alpha", BEER_ALPHAS)
def test_the_intensity_follows_beer_law(runs, alpha, method):
    """A plane wave keeps ``exp(-alpha z)`` of its intensity, natively."""
    simu = make(NLSE, "MLX", n=PLANE_N, alpha=alpha, n2=0.0, L=max(BEER_DISTANCES))
    field = np.ones((PLANE_N, PLANE_N), dtype=np.complex64)
    for z in BEER_DISTANCES:
        out = simu.out_field(
            field.copy(),
            z,
            delta_z=BEER_STEP,
            method=method,
            verbose=False,
            normalize=False,
        )
        kept = float(np.abs(np.asarray(simu._backend.to_numpy(out))[0, 0]) ** 2)
        assert kept == pytest.approx(np.exp(-alpha * z), rel=BEER_RTOL)
    assert [params.method for params, _ in runs] == [METHODS[method]] * len(
        BEER_DISTANCES
    )


@pytest.mark.parametrize(("method", "splitting"), STEPPINGS, ids=STEPPING_IDS)
def test_a_uniform_potential_turns_and_absorbs_a_plane_wave(runs, method, splitting):
    """A complex uniform V gives ``exp(i k V z / 2)``, natively."""
    probe = make(NLSE, "MLX", n=PLANE_N)
    potential = (2 * POTENTIAL_PHASE + 1j * POTENTIAL_ABSORPTION) / (
        probe.k * POTENTIAL_Z
    )
    simu = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=0.0, L=POTENTIAL_Z)
    simu.V = np.full((PLANE_N, PLANE_N), potential, dtype=np.complex64)
    out = simu.out_field(
        np.ones((PLANE_N, PLANE_N), dtype=np.complex64),
        POTENTIAL_Z,
        delta_z=POTENTIAL_STEP,
        splitting=splitting,
        method=method,
        verbose=False,
        normalize=False,
    )
    assert [params.method for params, _ in runs] == [METHODS[method]]
    centre = np.asarray(simu._backend.to_numpy(out))[0, 0]
    phase = float(np.angle(centre))
    assert phase == pytest.approx(POTENTIAL_PHASE, rel=POTENTIAL_PHASE_RTOL)
    kept = float(np.abs(centre) ** 2)
    assert kept == pytest.approx(
        np.exp(-POTENTIAL_ABSORPTION), rel=POTENTIAL_INTENSITY_RTOL
    )


def trapped(backend, steps, dtype):
    """Return the off-centre beam after TRAP_Z in the trap, in complex128."""
    simu = make(
        NLSE, backend, n=TRAP_N, alpha=0.0, n2=0.0, window=TRAP_WINDOW, L=TRAP_Z
    )
    real = np.float32 if dtype == np.complex64 else np.float64
    simu.V = (TRAP_DEPTH * (simu.XX**2 + simu.YY**2) / TRAP_WAIST**2).astype(real)
    field = np.exp(-((simu.XX - TRAP_WAIST) ** 2 + simu.YY**2) / TRAP_WAIST**2)
    out = simu.out_field(
        field.astype(dtype),
        TRAP_Z,
        delta_z=TRAP_Z / steps,
        splitting=Splitting.YOSHIDA,
        verbose=False,
        normalize=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
def test_yoshida_is_fourth_order_natively(runs):
    """Halving the step divides the error by more than 2**YOSHIDA_ORDER."""
    reference = trapped("CPU", REFERENCE_STEPS, np.complex128)
    coarse, fine = (
        np.linalg.norm(trapped("MLX", steps, np.complex64) - reference)
        for steps in TRAP_STEPS
    )
    assert [args[0].n_steps for args in runs] == list(TRAP_STEPS)
    assert np.log2(coarse / fine) > YOSHIDA_ORDER


def raise_runtime_error(*args, **kwargs):
    """Fail as the library does."""
    raise RuntimeError("libnlse_metal: injected")


def raise_os_error(*args):
    """Fail as the tuner's cache does."""
    raise OSError("injected")


def refuse_launch(self, params, field):
    """Refuse the run as the library does when it is issued."""
    raise RuntimeError("libnlse_metal: injected")


@pytest.mark.parametrize(
    ("target", "name", "replacement"),
    [
        (metal_tuning, "MetalStep", raise_runtime_error),
        (metal_tuning, "setting", raise_os_error),
        (mlx_backend.MetalStepper, "_launch", refuse_launch),
    ],
    ids=["create", "tuning", "run"],
)
def test_a_native_failure_warns_once_and_mlx_steps(
    runs, monkeypatch, target, name, replacement
):
    """The segment steps on MLX from the field as it entered, with one warning."""
    monkeypatch.setattr(mlx_backend, "_warned_native_failure", False)
    monkeypatch.setattr(target, name, replacement)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = propagate("MLX", Splitting.STRANG, well, np.complex64)
        second = propagate("MLX", Splitting.STRANG, well, np.complex64)
    failures = [w for w in caught if "libnlse_metal failed" in str(w.message)]
    assert len(failures) == 1
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
    mlx = propagate("MLX", Splitting.STRANG, well, np.complex64)
    np.testing.assert_array_equal(first, mlx)
    np.testing.assert_array_equal(second, mlx)


def missing_extension():
    """Find no MLX extension, as a broken install does."""
    raise FileNotFoundError("injected")


def test_a_missing_extension_raises(runs, monkeypatch):
    """Every build has the extension: a run without it fails, it does not fall back."""
    monkeypatch.setattr(native, "load_mlx_extension", missing_extension)
    with pytest.raises(FileNotFoundError, match="injected"):
        propagate("MLX", Splitting.STRANG, well, np.complex64)


def call_nlse_method(self, name, *args, **kwargs):
    """Override ``name`` by calling NLSE's own: the same steps, another method."""
    return getattr(NLSE, name)(self, *args, **kwargs)


@pytest.mark.parametrize(("method", "name"), BYPASSED)
def test_a_subclass_overriding_a_bypassed_method_stays_on_mlx(runs, method, name):
    """Its own method would not run in a native segment: none is offered."""
    override = functools.partialmethod(call_nlse_method, name)
    subclass = type("Subclass", (NLSE,), {name: override})
    simu = make(subclass, "MLX", n=N, **(LOSSLESS | {"nl_length": NL_LENGTH}))
    simu.out_field(
        beam(simu),
        Z,
        delta_z=Z / STEPS,
        splitting=Splitting.STRANG,
        method=method,
        verbose=False,
    )
    assert runs == []


@pytest.mark.parametrize(("method", "name"), BYPASSED)
def test_an_instance_a_bypassed_method_is_set_on_stays_on_mlx(runs, method, name):
    """A method set on the solver itself would not run natively either."""
    simu = make(NLSE, "MLX", n=N, **(LOSSLESS | {"nl_length": NL_LENGTH}))
    setattr(simu, name, getattr(simu, name))
    simu.out_field(
        beam(simu),
        Z,
        delta_z=Z / STEPS,
        splitting=Splitting.STRANG,
        method=method,
        verbose=False,
    )
    assert runs == []


def call_cnlse_method(self, name, *args, **kwargs):
    """Override ``name`` by calling CNLSE's own: the same steps, another method."""
    return getattr(CNLSE, name)(self, *args, **kwargs)


@pytest.mark.parametrize("on", ["subclass", "instance"])
@pytest.mark.parametrize(("method", "name"), COUPLED_BYPASSED_CASES)
def test_a_coupled_solver_overriding_a_bypassed_method_stays_on_mlx(
    runs, method, name, on
):
    """CNLSE's own steps, overridden, would not run in a native segment."""
    if on == "subclass":
        override = functools.partialmethod(call_cnlse_method, name)
        cls = type("Subclass", (CNLSE,), {name: override})
        simu = make(cls, "MLX", n=N, nl_length=NL_LENGTH)
    else:
        simu = make(CNLSE, "MLX", n=N, nl_length=NL_LENGTH)
        setattr(simu, name, getattr(simu, name))
    simu.out_field(
        np.stack([beam(simu)] * PAIR),
        Z,
        delta_z=Z / STEPS,
        splitting=Splitting.STRANG,
        method=method,
        verbose=False,
    )
    assert runs == []


@pytest.mark.parametrize(
    "name", sorted(set(NATIVE_BYPASSED) - set(RK4_BYPASSED), key=NATIVE_BYPASSED.index)
)
def test_an_rk4_run_ignores_the_split_step_methods(runs, name):
    """RK4 never calls them: overridden, its run is still native."""
    override = functools.partialmethod(call_nlse_method, name)
    subclass = type("Subclass", (NLSE,), {name: override})
    simu = make(subclass, "MLX", n=N, **LOSSLESS)
    simu.out_field(beam(simu), Z, delta_z=Z / STEPS, method=Method.RK4, verbose=False)
    assert [params.method for params, _ in runs] == [metal_step.METHOD_RK4]


@pytest.mark.parametrize("name", NONLOCAL_BYPASSED)
def test_a_local_run_ignores_the_non_local_methods(runs, name):
    """nl_length = 0 never calls them: overridden, the run is still native."""
    override = functools.partialmethod(call_nlse_method, name)
    subclass = type("Subclass", (NLSE,), {name: override})
    simu = make(subclass, "MLX", n=N, **LOSSLESS)
    simu.out_field(
        beam(simu), Z, delta_z=Z / STEPS, splitting=Splitting.STRANG, verbose=False
    )
    assert len(runs) == 1


def asked_and_unavailable(asked):
    """``metal_step.available`` without a library, noting that it was asked."""
    asked.append(True)
    return False


def test_a_three_dimensional_run_does_not_ask_for_the_library(runs, monkeypatch):
    """A run MLX steps anyway is not warned that the library is missing."""
    asked = []
    unavailable = functools.partial(asked_and_unavailable, asked)
    monkeypatch.setattr(metal_step, "available", unavailable)
    # A non-local volume of odd nt: _native_params declines its unpaired t points.
    arguments = ARGUMENTS[NLSE_3d] | {"alpha": 0.0, "nl_length": NL_LENGTH, "V": None}
    simu = NLSE_3d(**(arguments | {"backend": "MLX", "NZ": ODD_NT}))
    field = np.ones((SMALL, SMALL, ODD_NT), dtype=np.complex64)
    simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False)
    assert asked == []
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    assert asked != []
    assert runs == []


def unchanged(simu, A, z, i):
    """A callback that changes nothing."""


@pytest.mark.parametrize("method", list(METHODS))
def test_a_callback_run_steps_natively_a_step_a_call(runs, method):
    """A callback run stays on the library, one step a call."""
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.out_field(
        beam(simu),
        Z,
        delta_z=Z / STEPS,
        method=method,
        callback=unchanged,
        verbose=False,
    )
    assert [args[0].n_steps for args in runs] == [1] * STEPS


def counted_synchronize(self, waits, array=None):
    """``MLXBackend.synchronize``, its call appended to waits first."""
    waits.append(array)
    return SYNCHRONIZE(self, array)


@pytest.mark.parametrize("verbose", [False, True])
def test_a_callback_run_waits_for_the_device_once_at_its_end(
    runs, monkeypatch, verbose
):
    """No wait between a callback run's steps: MLX's queue stays lazy.

    The one wait is _run_propagation's, before the clock stops.
    """
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    field = beam(simu)
    waits = []
    counting = functools.partialmethod(counted_synchronize, waits)
    monkeypatch.setattr(mlx_backend.MLXBackend, "synchronize", counting)
    simu.out_field(field, Z, delta_z=Z / STEPS, callback=unchanged, verbose=verbose)
    assert len(runs) == STEPS
    assert len(waits) == 1


def halved_once(simu, A, z, i):
    """A callback that halves the step after HALVED_AFTER steps."""
    if i == HALVED_AFTER - 1:
        return simu._current_delta_z / 2
    else:
        return None


def counted_open(self, opened, segment):
    """``MLXBackend.open_segment``, its call counted in ``opened``."""
    opened.append(segment.n_steps)
    return OPEN_SEGMENT(self, segment)


def test_a_new_step_retargets_the_stepper(runs, monkeypatch):
    """The rest runs at the new step on the segment's stepper, as MLX's own steps run it."""
    opened = []
    counted = functools.partialmethod(counted_open, opened)
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", counted)
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    out = simu.out_field(
        beam(simu), Z, delta_z=Z / STEPS, callback=halved_once, verbose=False
    )
    native = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    assert opened == [STEPS]
    assert len(runs) == HALVED_AFTER + 2 * (STEPS - HALVED_AFTER)
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
    out = simu.out_field(
        beam(simu), Z, delta_z=Z / STEPS, callback=halved_once, verbose=False
    )
    mlx = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    assert relative_error(native, mlx) < REFILL_TOL


def declined_past(native_params, delta_z, segment, **options):
    """``_native_params``, declining a segment of any step but delta_z."""
    return native_params(segment, **options) if segment.delta_z == delta_z else None


def test_a_declined_new_step_steps_the_rest_on_mlx(runs, monkeypatch):
    """A new step libnlse_metal declines runs on MLX from there, as MLX's own steps."""
    native_params = functools.partial(
        declined_past, mlx_backend._native_params, Z / STEPS
    )
    monkeypatch.setattr(mlx_backend, "_native_params", native_params)
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    out = simu.out_field(
        beam(simu), Z, delta_z=Z / STEPS, callback=halved_once, verbose=False
    )
    native = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    assert len(runs) == HALVED_AFTER
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
    out = simu.out_field(
        beam(simu), Z, delta_z=Z / STEPS, callback=halved_once, verbose=False
    )
    mlx = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    assert relative_error(native, mlx) < REFILL_TOL


def lone_plane(model):
    """Return a lone plane's solver, its field, distance and step.

    An NLSE beam in the well, or a GPE cloud on the gas's grid.
    """
    if model is NLSE:
        simu = make(NLSE, "MLX", n=N, **LOSSLESS)
        simu.V = well(simu)
        return simu, beam(simu), Z, Z / STEPS
    else:
        simu = GPE(
            gamma=0.0,
            N=GAS_DENSITY * GAS_WINDOW**2,
            window=GAS_WINDOW,
            g=GAS_G,
            V=None,
            m=MASS,
            NX=GAS_N,
            NY=GAS_N,
            backend="MLX",
        )
        cloud = np.sqrt(GAS_DENSITY) * np.exp(
            -(simu.XX**2 + simu.YY**2) / CLOUD_WAIST**2
        )
        return simu, cloud.astype(np.complex64), GAS_T, GAS_T / STEPS


def stepped(simu, field, z, **kwargs):
    """Return field after z on the solver, in complex128."""
    out = simu.out_field(field, z, verbose=False, **kwargs)
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


@pytest.mark.parametrize("splitting", SPLITTINGS, ids=SPLITTING_IDS)
@pytest.mark.parametrize("model", [NLSE, GPE], ids=["NLSE", "GPE"])
def test_a_lone_plane_steps_as_a_member_of_a_batch(runs, model, splitting):
    """A lone plane's convolutions against a batch of two copies' separable step.

    Both float32: REFILL_TOL, 7 times the 1.5e-5 measured at most (GPE, Yoshida).
    """
    simu, field, z, delta_z = lone_plane(model)
    lone = stepped(simu, field, z, delta_z=delta_z, splitting=splitting)
    pair = stepped(
        simu, np.stack([field, field]), z, delta_z=delta_z, splitting=splitting
    )
    assert len(runs) == 2
    for member in pair:
        assert relative_error(member, lone) < REFILL_TOL


@pytest.mark.parametrize("splitting", SPLITTINGS, ids=SPLITTING_IDS)
@pytest.mark.parametrize("model", [NLSE, GPE], ids=["NLSE", "GPE"])
def test_a_callback_run_steps_as_one_run(runs, model, splitting):
    """A step a run on one propagator against one run, to REFILL_TOL.

    The first takes the separable step, the second fills the kernels, the rest
    convolve on them; the whole run fills them and convolves every step.
    """
    simu, field, z, delta_z = lone_plane(model)
    whole = stepped(simu, field, z, delta_z=delta_z, splitting=splitting)
    calls = stepped(
        simu, field, z, delta_z=delta_z, splitting=splitting, callback=unchanged
    )
    assert len(runs) == 1 + STEPS
    assert relative_error(calls, whole) < REFILL_TOL


@pytest.mark.parametrize("splitting", SPLITTINGS, ids=SPLITTING_IDS)
def test_a_new_step_between_runs_refills_the_kernels(runs, splitting):
    """A run at half the step multiplies by its own propagator, as a batch's step does.

    The cloud's: a kernel left from the first run would double its kinetic phase.
    """
    simu, field, z, delta_z = lone_plane(GPE)
    stepped(simu, field, z, delta_z=delta_z, splitting=splitting)
    lone = stepped(simu, field, z, delta_z=delta_z / 2, splitting=splitting)
    pair = stepped(
        simu, np.stack([field, field]), z, delta_z=delta_z / 2, splitting=splitting
    )
    assert len(runs) == 3
    assert relative_error(lone, pair[0]) < REFILL_TOL


def wobbling(simu, A, z, i):
    """A callback that alternates the step by WOBBLE: a new propagator every run."""
    factor = 1 + WOBBLE if i % 2 == 0 else 1 / (1 + WOBBLE)
    return simu._current_delta_z * factor


@pytest.mark.parametrize("splitting", SPLITTINGS, ids=SPLITTING_IDS)
@pytest.mark.parametrize("model", [NLSE, GPE], ids=["NLSE", "GPE"])
def test_a_callback_alternating_propagators_steps_separably(
    runs, monkeypatch, model, splitting
):
    """One-step runs of two serials in turn take the separable step, as serial 0 does.

    Bitwise: no run repeats the last one's serial, so none fills a kernel, and
    each takes the very kernels a run of no serial takes.
    """
    simu, field, z, delta_z = lone_plane(model)
    kwargs = {"delta_z": delta_z, "splitting": splitting, "callback": wobbling}
    serial = stepped(simu, field, z, **kwargs)
    serials = {args[0].serial for args in runs}
    monkeypatch.setattr(metal_step, "new_serial", lambda: 0)
    separable = stepped(simu, field, z, **kwargs)
    assert len(serials) > 1 and 0 not in serials
    assert {args[0].serial for args in runs} - serials == {0}
    np.testing.assert_array_equal(serial, separable)


def interrupting_run(self, launch, calls, *args):
    """``MetalStepper._launch``, interrupting the main thread at its second call."""
    calls.append(args)
    if len(calls) == INTERRUPTED_AT:
        _thread.interrupt_main()
    return launch(self, *args)


def test_ctrl_c_stops_a_native_run_and_the_next_runs_whole(runs, monkeypatch):
    """Interrupted between two native runs, the solver then runs as if never stopped."""
    monkeypatch.setattr(progress.Pacer, "next", one_step)
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    expected = np.asarray(
        simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    )
    launch = mlx_backend.MetalStepper._launch
    interrupting = functools.partialmethod(interrupting_run, launch, [])
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MetalStepper, "_launch", interrupting)
        with pytest.raises(KeyboardInterrupt):
            simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    again = np.asarray(simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False))
    np.testing.assert_array_equal(again, expected)


def held_run(self, launch, held, *args):
    """``MetalStepper._launch``, noting whether the lock is held, then holding it ``HOLD``."""
    held.append(self._step.lock.locked())
    out = launch(self, *args)
    time.sleep(HOLD)  # another thread's fill would overwrite the buffers now
    return out


def lie_segment(backend, field, rows):
    """Return a lossless Lie segment of ``field`` over Z on P = rows[y] rows[x].

    Its factors are P - 1's, as ``NLSE._separable_factors`` gives them.
    """
    factors = tuple(backend.from_numpy(f) for f in (rows - 1, rows, 1 - 1 / rows))
    return Segment(
        field=backend.from_numpy(field.astype(np.complex64)),
        n_steps=STEPS,
        delta_z=Z / STEPS,
        splitting=Splitting.LIE,
        merged=False,
        alpha_half=0.0,
        g=1.0,
        Isat=np.inf,
        V_scaled=None,
        linear=lambda: (LinearStep(Z / STEPS, None, False, lambda: factors),),
        transform_axes=2,
    )


def run_into(backend, segment, results, i):
    """Run ``segment`` on ``backend``, its field into ``results[i]``."""
    results[i] = backend.to_numpy(run_segment(backend, segment))


def test_two_threads_on_one_grid_keep_their_own_fields(runs, monkeypatch):
    """The context's lock holds across fill, run and copy-out."""
    held = []
    slow_run = functools.partialmethod(held_run, mlx_backend.MetalStepper._launch, held)
    monkeypatch.setattr(mlx_backend.MetalStepper, "_launch", slow_run)
    backend = get_backend("MLX")
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    rows = np.exp(2j * np.pi * np.random.default_rng(4).random(N)).astype(np.complex64)
    rng = np.random.default_rng(5)
    fields = [beam(simu) * np.exp(2j * np.pi * rng.random((N, N))) for _ in range(2)]
    segments = [lie_segment(backend, f, rows) for f in fields]
    alone = [backend.to_numpy(run_segment(backend, s)) for s in segments]
    together = [None, None]
    threads = [
        threading.Thread(target=run_into, args=(backend, segments[i], together, i))
        for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(held)
    for got, expected in zip(together, alone, strict=True):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    ("callback", "runs_a_field"),
    [(None, 1), (unchanged, STEPS)],
    ids=["paced", "called back"],
)
def test_a_failed_command_buffer_raises_and_the_next_run_is_whole(
    runs, callback, runs_a_field
):
    """A native run's failed buffer raises from out_field; the solver then runs as before.

    Called back, no run is evaluated before the run's end: the end raises.
    """
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    kwargs = {"delta_z": Z / STEPS, "callback": callback, "verbose": False}
    expected = np.asarray(simu.out_field(beam(simu), Z, **kwargs))
    with failing_runs(1), pytest.raises(DeviceError, match=INJECTED):
        simu.out_field(beam(simu), Z, **kwargs)
    again = np.asarray(simu.out_field(beam(simu), Z, **kwargs))
    assert len(runs) == 3 * runs_a_field  # every run native, the failed one too
    np.testing.assert_array_equal(again, expected)


def check_into(found):
    """Append what this thread's check of its native runs finds to found."""
    found.append(native.load_mlx_extension().failed_runs())


def test_a_failure_is_reported_to_the_thread_that_issued_the_run():
    """Another thread's check neither finds it nor clears it; a check clears it."""
    step = unit_step((N, N))
    elsewhere = []
    try:
        field = mx.zeros((1, N, N), mx.complex64)
        with failing_runs(1) as extension:
            native_run(step, field, metal_step.run_params(1, after=(0.0,)))
            thread = threading.Thread(target=check_into, args=(elsewhere,))
            thread.start()
            thread.join()
            here = [extension.failed_runs(), extension.failed_runs()]
    finally:
        step.close()
    assert elsewhere == [""]
    assert INJECTED in here[0]
    assert here[1] == ""


def run_and_check(step, found):
    """Run once on step from this thread, then append what its check finds to found."""
    field = mx.zeros((1, N, N), mx.complex64)  # an array only its own thread evaluates
    native_run(step, field, metal_step.run_params(1, after=(0.0,)))
    found.append(native.load_mlx_extension().failed_runs())


def test_a_mark_is_taken_by_a_run_of_the_thread_that_set_it():
    """Another thread's run takes none of a test's marks: the marking thread's next does."""
    step = unit_step((N, N))
    elsewhere = []
    try:
        with failing_runs(1) as extension:
            thread = threading.Thread(target=run_and_check, args=(step, elsewhere))
            thread.start()
            thread.join()
            native_run(
                step,
                mx.zeros((1, N, N), mx.complex64),
                metal_step.run_params(1, after=(0.0,)),
            )
            here = extension.failed_runs()
    finally:
        step.close()
    assert elsewhere == [""]
    assert INJECTED in here


def failing_eval(failed, evaluate, *arrays):
    """``mx.eval``, raising as MLX does for a failed command buffer once failed is evaluated."""
    evaluate(*arrays)
    if any(array is failed for array in arrays):
        raise RuntimeError(MLX_FAILURE)


@pytest.mark.parametrize(
    ("marked", "says"), [(1, INJECTED), (0, MLX_FAILURE)], ids=["checked", "mlx alone"]
)
def test_a_failed_pending_run_raises_and_is_dropped(runs, monkeypatch, marked, says):
    """MLX raising for the run before raises, its buffer marked or not: no MLX step.

    Raising for every evaluation of the failed output, the stand-in shows it
    dropped: a fresh stepper's runs on the context match a clean one's.
    """
    monkeypatch.setattr(mlx_backend, "_warned_native_failure", False)
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 9)
    pair = dataclasses.replace(segment, n_steps=2)
    expected = np.array(chain(backend.open_segment(pair), segment.field, 2)[0])
    stepper = backend.open_segment(pair)
    with failing_runs(marked):
        failed = stepper.advance(segment.field, 1, opening=True, closing=False)
    monkeypatch.setattr(mx, "eval", functools.partial(failing_eval, failed, mx.eval))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(DeviceError, match=re.escape(says)):
            stepper.advance(segment.field, 1, opening=False, closing=True)
        pending = stepper._step.pending
        again = np.array(chain(backend.open_segment(pair), segment.field, 2)[0])
    assert not [w for w in caught if "libnlse_metal failed" in str(w.message)]
    assert pending is None
    np.testing.assert_array_equal(again, expected)


def line_or_volume(cls, backend, **overrides):
    """Return helpers.ARGUMENTS' cls on LINE_N points or VOLUME, lossless and local."""
    if cls is NLSE_1d:
        grid = {"NX": LINE_N}
    else:
        grid = dict(zip(("NY", "NX", "NZ"), VOLUME, strict=True))
    arguments = ARGUMENTS[cls] | {"alpha": 0.0, "nl_length": 0, "V": None} | grid
    return cls(**(arguments | {"backend": backend} | overrides))


def envelope(simu, width=WAIST):
    """Return a Gaussian ``width`` across, and PULSE long in time for a volume."""
    if isinstance(simu, NLSE_3d):
        across = (simu.XX**2 + simu.YY**2) / width**2
        return np.exp(-across - simu.TT**2 / PULSE**2)
    return np.exp(-(simu.X**2) / width**2)


def propagate_line_or_volume(
    cls,
    backend,
    dtype,
    *,
    splitting,
    potential,
    lead=(),
    per_member_v=False,
    method=Method.SPLIT_STEP,
    **overrides,
):
    """Return Gaussians of widths 1 to 2 WAIST, batch shape ``lead``, after Z.

    ``potential`` is None, "real" or "complex": a well of depth V_PEAK, one
    per member, of depths SCALES, where ``per_member_v``. In complex128.
    """
    simu = line_or_volume(cls, backend, **overrides)
    axes = simu.X.ndim if cls is NLSE_1d else simu.XX.ndim
    if potential is not None:
        depth = -V_PEAK * (SCALES.reshape(-1, *(1,) * axes) if per_member_v else 1)
        if potential == "real":
            simu.V = (depth * envelope(simu)).astype(np.float32)
        else:
            simu.V = (depth * envelope(simu) * ABSORBING).astype(np.complex64)
    widths = np.linspace(1.0, 2.0, math.prod(lead)).reshape((*lead, *(1,) * axes))
    field = envelope(simu, widths * WAIST).astype(dtype)
    out = simu.out_field(
        field, Z, delta_z=Z / STEPS, splitting=splitting, method=method, verbose=False
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


def non_local(cls, nl_length):
    """Return the overrides of a run of nl_length: a non-local volume's energy."""
    if nl_length > 0 and cls is NLSE_3d:
        return {"nl_length": nl_length, "energy": NONLOCAL_VOLUME_ENERGY}
    return {"nl_length": nl_length}


# id: (method, splitting, potential, solver overrides).
LINE_OR_VOLUME_FORMS = {
    "lie": (Method.SPLIT_STEP, Splitting.LIE, None, {}),
    "strang-real V": (Method.SPLIT_STEP, Splitting.STRANG, "real", {}),
    "lie-loss-complex V": (
        Method.SPLIT_STEP,
        Splitting.LIE,
        "complex",
        {"alpha": LOSSY_ALPHA},
    ),
    "yoshida-real V": (Method.SPLIT_STEP, Splitting.YOSHIDA, "real", {}),
    "RK4-real V": (Method.RK4, Splitting.LIE, "real", {}),
    "RK4-loss-complex V": (
        Method.RK4,
        Splitting.LIE,
        "complex",
        {"alpha": LOSSY_ALPHA},
    ),
}
# id: (batch shape of the fields, n2's members' scales or None, whether V is
# one per member).
LINE_OR_VOLUME_BATCHES = {
    "fields": ((3,), None, False),
    "n2": ((3,), SCALES, False),
    "V": ((3,), None, True),
    "two axes": ((2, 3), None, False),
}


@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("form", list(LINE_OR_VOLUME_FORMS))
@pytest.mark.parametrize("cls", [NLSE_1d, NLSE_3d], ids=["line", "volume"])
def test_a_line_and_a_volume_are_as_close_to_cpu_as_mlx(
    grid_runs, monkeypatch, cls, form, nl_length
):
    """One native run per segment, within ERROR_RATIO of MLX's error, per form."""
    method, splitting, potential, overrides = LINE_OR_VOLUME_FORMS[form]
    overrides = overrides | non_local(cls, nl_length)
    run = functools.partial(
        propagate_line_or_volume,
        cls,
        splitting=splitting,
        potential=potential,
        method=method,
    )
    reference = run("CPU", np.complex128, **overrides)
    native = run("MLX", np.complex64, **overrides)
    assert len(grid_runs) == 1
    assert grid_runs[0][0].method == METHODS[method]
    assert grid_runs[0][0].nonlocal_response == int(nl_length > 0)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = run("MLX", np.complex64, **overrides)
    assert native.shape == mlx.shape == reference.shape
    native_error = relative_error(native, reference)
    assert native_error <= error_bound(relative_error(mlx, reference))


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("nl_length", [0.0, NL_LENGTH], ids=["local", "non-local"])
@pytest.mark.parametrize("case", list(LINE_OR_VOLUME_BATCHES))
@pytest.mark.parametrize("cls", [NLSE_1d, NLSE_3d], ids=["line", "volume"])
def test_a_batch_of_lines_or_volumes_is_as_close_to_cpu_as_mlx(
    grid_runs, monkeypatch, cls, case, nl_length, method
):
    """A batch on leading axes, parameters shared or one per member, in one run."""
    lead, scales, per_member_v = LINE_OR_VOLUME_BATCHES[case]
    axes = 1 if cls is NLSE_1d else 3
    overrides = non_local(cls, nl_length)
    if scales is not None:
        overrides["n2"] = PHYSICS["n2"] * scales.reshape(-1, *(1,) * axes)
    run = functools.partial(
        propagate_line_or_volume,
        cls,
        splitting=Splitting.STRANG,
        potential="real" if per_member_v else None,
        lead=lead,
        per_member_v=per_member_v,
        method=method,
        **overrides,
    )
    reference = run("CPU", np.complex128)
    native = run("MLX", np.complex64)
    assert len(grid_runs) == 1
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = run("MLX", np.complex64)
    assert native.shape == mlx.shape == reference.shape
    for m in np.ndindex(lead):
        native_error = relative_error(native[m], reference[m])
        assert native_error <= error_bound(relative_error(mlx[m], reference[m]))


def rms_width(intensity, coordinate):
    """Return ``sqrt(4 <coordinate^2>)``: a Gaussian field's 1/e half-width."""
    return float(np.sqrt(4 * np.sum(intensity * coordinate**2) / np.sum(intensity)))


@pytest.mark.parametrize("method", list(METHODS))
def test_a_line_diffracts_at_the_closed_form_rate(grid_runs, method):
    """``w(zR) = sqrt(2) w0`` on a line, ``zR = k w0^2 / 2`` in metres, natively."""
    simu = line_or_volume(
        NLSE_1d,
        "MLX",
        n2=0.0,
        NX=DIFFRACTION_N,
        window=DIFFRACTION_WINDOW,
        L=DIFFRACTION_L,
    )
    field = np.exp(-(simu.X**2) / DIFFRACTION_WAIST**2).astype(np.complex64)
    z_rayleigh = simu.k * DIFFRACTION_WAIST**2 / 2
    out = simu.out_field(
        field, z_rayleigh, method=method, verbose=False, normalize=False
    )
    assert [params.method for params, _ in grid_runs] == [METHODS[method]]
    intensity = np.abs(np.asarray(simu._backend.to_numpy(out))) ** 2
    waist = rms_width(intensity, simu.X)
    assert waist == pytest.approx(np.sqrt(2) * DIFFRACTION_WAIST, rel=DIFFRACTION_RTOL)


@pytest.mark.parametrize("method", list(METHODS))
def test_a_pulse_disperses_at_the_closed_form_rate(grid_runs, method):
    """``tau(z_D) = sqrt(2) tau0``, ``z_D = tau0^2 / (2 |D0|)`` in metres, natively."""
    simu = line_or_volume(
        NLSE_3d,
        "MLX",
        n2=0.0,
        window=[DIFFRACTION_WINDOW, PULSE_WINDOW],
        D0=PULSE_D0,
        NX=PULSE_N,
        NY=PULSE_N,
        NZ=PULSE_NT,
        L=DIFFRACTION_L,
    )
    field = np.exp(-(simu.TT**2) / PULSE_DURATION**2).astype(np.complex64)
    z_dispersion = PULSE_DURATION**2 / (2 * PULSE_D0)
    out = simu.out_field(
        field, z_dispersion, method=method, verbose=False, normalize=False
    )
    assert [params.method for params, _ in grid_runs] == [METHODS[method]]
    intensity = np.abs(np.asarray(simu._backend.to_numpy(out))) ** 2
    duration = rms_width(intensity, simu.TT)
    assert duration == pytest.approx(np.sqrt(2) * PULSE_DURATION, rel=DIFFRACTION_RTOL)


@pytest.mark.parametrize(
    ("method", "propagator"),
    [
        (Method.SPLIT_STEP, metal_step.PROPAGATOR_SEPARABLE),
        (Method.RK4, metal_step.PROPAGATOR_GRID),
    ],
    ids=list(METHODS),
)
def test_an_elliptic_beam_diffracts_along_each_axis_of_a_volume(
    grid_runs, method, propagator
):
    """``w(z) = w0 sqrt(1 + (z / zR)^2)`` along y and x apart, ny != nx, natively.

    The rows' factor (y) and the (x, t) planes' differ, so a swapped or
    misapplied factor gives the wrong width on one axis; RK4 reads the grid.
    """
    simu = line_or_volume(
        NLSE_3d,
        "MLX",
        n2=0.0,
        D0=0.0,
        window=[DIFFRACTION_WINDOW, PULSE_WINDOW],
        NY=DIFFRACTION_N // 2,
        NX=DIFFRACTION_N,
        NZ=PULSE_N,
        L=DIFFRACTION_L,
    )
    waist_x = ELLIPSE_X * DIFFRACTION_WAIST
    across = (simu.YY / DIFFRACTION_WAIST) ** 2 + (simu.XX / waist_x) ** 2
    field = np.exp(-across).astype(np.complex64)
    z = simu.k * DIFFRACTION_WAIST**2 / 2  # y's Rayleigh length
    out = simu.out_field(field, z, method=method, verbose=False, normalize=False)
    assert [(params.method, params.propagator) for params, _ in grid_runs] == [
        (METHODS[method], propagator)
    ]
    intensity = np.abs(np.asarray(simu._backend.to_numpy(out))) ** 2
    expected_x = waist_x * np.sqrt(1 + (z / (simu.k * waist_x**2 / 2)) ** 2)
    assert rms_width(intensity, simu.YY) == pytest.approx(
        np.sqrt(2) * DIFFRACTION_WAIST, rel=DIFFRACTION_RTOL
    )
    assert rms_width(intensity, simu.XX) == pytest.approx(
        expected_x, rel=DIFFRACTION_RTOL
    )


@pytest.mark.parametrize(
    ("cls", "kind"),
    [
        (NLSE_1d, metal_step.PROPAGATOR_GRID),
        (NLSE_3d, metal_step.PROPAGATOR_SEPARABLE),
    ],
    ids=["line", "volume"],
)
def test_a_volume_takes_its_propagator_in_factors_and_a_line_whole(
    grid_runs, cls, kind
):
    """A volume's rows by (x, t) planes, as a plane's; a line's is its own size."""
    simu = line_or_volume(cls, "MLX")
    field = envelope(simu).astype(np.complex64)
    simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False)
    assert [params.propagator for params, _ in grid_runs] == [kind]


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
def test_a_coupled_operator_is_not_split_into_factors(cls):
    """Its components stack on a leading axis: not one grid of the solver's axes."""
    simu = cls(**(ARGUMENTS[cls] | {"backend": "CPU"}))
    assert simu._dispersion_axes() is None


def laid_out(field, layout):
    """Return field as an MLX complex64 array of ``layout``, its values unchanged."""
    field = field.astype(np.complex64)
    if layout == "row-major":
        return mx.array(field)
    elif layout == "fortran":
        return mx.array(np.asfortranarray(field))
    elif layout == "transposed view":
        return mx.array(np.ascontiguousarray(field.T)).T
    elif layout == "slice":
        return mx.array(np.concatenate([field, field]))[field.shape[0] :]
    else:
        raise ValueError(f"no layout {layout!r}")


def random_segment(backend, seed):
    """Return a Lie segment of a beam of random phases on random unit factors."""
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    rng = np.random.default_rng(seed)
    rows = np.exp(2j * np.pi * rng.random(N)).astype(np.complex64)
    field = beam(simu) * np.exp(2j * np.pi * rng.random((N, N)))
    return lie_segment(backend, field, rows), field


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_segment_leaves_its_input_and_steps_from_its_values(runs, layout):
    """The native step writes a copy: the input keeps its values, whatever its layout.

    Bound to the input's own buffer, the row-major run would overwrite it.
    """
    backend = get_backend("MLX")
    segment, field = random_segment(backend, 6)
    expected = np.array(run_segment(backend, segment))
    given = laid_out(field, layout)
    before = np.array(given)
    out = run_segment(backend, dataclasses.replace(segment, field=given))
    assert len(runs) == 2
    np.testing.assert_array_equal(np.array(given), before)
    np.testing.assert_array_equal(np.array(out), expected)
    assert not np.array_equal(expected, before)


def test_a_field_broadcast_over_a_batch_steps_every_member(runs):
    """One field, g one per member: each member steps as the field alone does.

    To rounding (REFILL_TOL): the field alone is a lone plane, which convolves.
    """
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 7)
    alone = np.array(run_segment(backend, segment))
    g = np.ones((BROADCAST_MEMBERS, 1, 1))
    out = np.array(run_segment(backend, dataclasses.replace(segment, g=g)))
    assert len(runs) == 2
    assert out.shape == (BROADCAST_MEMBERS, N, N)
    for member in out:
        np.testing.assert_array_equal(member, out[0])
        assert relative_error(member, alone) < REFILL_TOL


def test_a_coupled_response_of_two_kernels_raises():
    """The library smooths a pair with one response: two that differ raise."""
    step = metal_step.MetalStep((N, N), batch=PAIR)
    try:
        response = mx.stack([mx.ones((N, N)), mx.zeros((N, N))]).astype(mx.complex64)
        with pytest.raises(RuntimeError, match="two non-local responses differ"):
            mlx_backend._fill_response(step, response, coupled=True)
    finally:
        step.close()


def unit_step(shape):
    """Return a context on shape whose step is a round trip of random unit factors."""
    step = metal_step.MetalStep(shape)
    rng = np.random.default_rng(8)
    n = math.prod(shape)
    columns = np.exp(2j * np.pi * rng.random(shape[1]))
    # P - 1 of P = rows[y] columns[x]: test_metal_step.separable's factors
    step.rows()[...] = (np.exp(2j * np.pi * rng.random(shape[0])) - 1) / n
    step.columns()[...] = columns
    step.offsets()[...] = (1 - 1 / columns) / n
    return step


def test_two_steps_in_one_call_are_two_calls_of_one():
    """A smoke test of the fence: one run's two steps match two runs of one.

    A run's passes share MLX's command buffer, whose encoder is concurrent:
    without the fence the two steps' passes may overlap.
    """
    step = unit_step((N, N))
    try:
        field = np.exp(2j * np.pi * np.random.default_rng(9).random((1, N, N)))
        start = mlx_field(field, field.shape)
        once = native_run(step, start, metal_step.run_params(2, after=(0.0,)))
        twice = start
        for _ in range(2):
            twice = native_run(step, twice, metal_step.run_params(1, after=(0.0,)))
        np.testing.assert_array_equal(np.array(once), np.array(twice))
        assert not np.array_equal(np.array(once), field)
    finally:
        step.close()


def test_a_short_field_buffer_is_refused_and_runs_nothing():
    """A field shorter than the context's grids: refused, the field untouched."""
    step = unit_step((N, N))
    try:
        short = mx.zeros((SHORT_BUFFER,), mx.complex64)
        mx.eval(short)
        with pytest.raises(RuntimeError, match="the field holds"):
            native_run(step, short, metal_step.run_params(1, after=(0.0,)))
        np.testing.assert_array_equal(np.array(short), np.zeros(SHORT_BUFFER))
    finally:
        step.close()


def modulated_phase(simu, x, method, splitting, depths):
    """Return the phases of modulated plane waves after SPM_Z, and their I and q.

    One wave per depth, a batch of ``len(depths)``: phases ``(len(depths), *x.shape)``.
    """
    intensity = 1.0 / (simu.k * abs(SPM_N2) * SPM_Z)  # about one radian
    # whole periods over the periodic grid, so the modulation is one bin
    q = 2 * np.pi * MODULATION_PERIODS / (simu.X.size * float(simu.X[1] - simu.X[0]))
    depth = np.reshape(depths, (-1,) + (1,) * x.ndim)
    profile = intensity * (1 + depth * np.cos(q * x))
    field = np.sqrt(2 * profile / (c * epsilon_0)).astype(np.complex64)
    out = simu.out_field(
        field,
        SPM_Z,
        delta_z=SPM_STEP,
        splitting=splitting,
        method=method,
        verbose=False,
        normalize=False,
    )
    phase = np.angle(np.asarray(simu._backend.to_numpy(out)))
    return phase.reshape(len(depths), *x.shape), intensity, q


@pytest.mark.parametrize(
    ("cls", "method", "splitting", "full_propagator", "depths"),
    [
        (NLSE, Method.SPLIT_STEP, Splitting.LIE, False, (MODULATION_DEPTH,)),
        (NLSE, Method.SPLIT_STEP, Splitting.STRANG, False, (MODULATION_DEPTH,)),
        (NLSE, Method.SPLIT_STEP, Splitting.YOSHIDA, False, (MODULATION_DEPTH,)),
        (NLSE, Method.SPLIT_STEP, Splitting.STRANG, True, (MODULATION_DEPTH,)),
        (
            NLSE,
            Method.SPLIT_STEP,
            Splitting.STRANG,
            False,
            (MODULATION_DEPTH, 2 * MODULATION_DEPTH),
        ),
        (NLSE_1d, Method.SPLIT_STEP, Splitting.STRANG, False, (MODULATION_DEPTH,)),
        (NLSE_3d, Method.SPLIT_STEP, Splitting.STRANG, False, (MODULATION_DEPTH,)),
        (NLSE, Method.RK4, Splitting.LIE, False, (MODULATION_DEPTH,)),
        (
            NLSE,
            Method.RK4,
            Splitting.LIE,
            False,
            (MODULATION_DEPTH, 2 * MODULATION_DEPTH),
        ),
        (NLSE_1d, Method.RK4, Splitting.LIE, False, (MODULATION_DEPTH,)),
        (NLSE_3d, Method.RK4, Splitting.LIE, False, (MODULATION_DEPTH,)),
    ],
    ids=[
        "plane-lie",
        "plane-strang",
        "plane-yoshida",
        "plane-grid",
        "plane-batch",
        "line",
        "volume",
        "plane-RK4",
        "plane-batch-RK4",
        "line-RK4",
        "volume-RK4",
    ],
)
def test_a_modulated_plane_wave_turns_by_the_smoothed_intensity(
    grid_runs, monkeypatch, cls, method, splitting, full_propagator, depths
):
    """Its phase is k n2 I z (1 + e R(q) cos qx): R(0) = 1 keeps the mean's.

    Each member of a batch swings by its own depth e; plane-grid steps the full
    propagator (PROPAGATOR_GRID).
    """
    if full_propagator:
        monkeypatch.setattr(NLSE, "_dispersion_axes", lambda self: None)
    overrides = {"n2": SPM_N2, "Isat": UNSATURATED, "L": SPM_Z}
    overrides["nl_length"] = MODULATION_LENGTH
    if cls is NLSE:
        simu = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, **overrides)
    else:
        simu = line_or_volume(cls, "MLX", **overrides)
    x = simu.X if cls is NLSE_1d else simu.XX
    phases, intensity, q = modulated_phase(simu, x, method, splitting, depths)
    assert [params.method for params, _ in grid_runs] == [METHODS[method]]
    if full_propagator:
        assert grid_runs[0][0].propagator == metal_step.PROPAGATOR_GRID
    uniform = simu.k * SPM_N2 * intensity * SPM_Z
    response = 1 / (1 + (MODULATION_LENGTH * q) ** 2)
    for phase, depth in zip(phases, depths, strict=True):
        swing = 2 * np.mean(phase * np.cos(q * x))
        assert np.mean(phase) == pytest.approx(uniform, rel=SPM_RTOL)
        assert swing == pytest.approx(uniform * depth * response, rel=MODULATION_RTOL)


@pytest.mark.parametrize(
    ("overrides", "smoothed"),
    [
        ({"L": Z / 2}, [1, 0]),
        ({"n2": 0.0, "alpha": LOSSY_ALPHA}, [1]),
        ({"n2": 0.0}, [0]),
    ],
    ids=["out of the medium", "saturable loss alone", "no interaction"],
)
def test_the_intensity_is_smoothed_only_where_it_is_read(
    runs, monkeypatch, overrides, smoothed
):
    """Only g and the saturable loss read it (kernels.metal's apply)."""
    native, mlx = errors(
        monkeypatch, Splitting.STRANG, nl_length=NL_LENGTH, **overrides
    )
    assert [args[0].nonlocal_response for args in runs] == smoothed
    assert native <= error_bound(mlx)


@pytest.mark.parametrize("cls", [NLSE, NLSE_1d], ids=["plane", "line"])
def test_an_odd_nonlocal_grid_is_as_close_to_cpu_as_mlx(grid_runs, monkeypatch, cls):
    """An odd nx smooths natively: one run, within ERROR_RATIO of MLX's error."""
    if cls is NLSE:
        run = functools.partial(
            propagate,
            splitting=Splitting.STRANG,
            potential=well,
            n=ODD_N,
            nl_length=NL_LENGTH,
        )
    else:
        run = functools.partial(
            propagate_line_or_volume,
            NLSE_1d,
            splitting=Splitting.STRANG,
            potential="real",
            NX=ODD_N,
            nl_length=NL_LENGTH,
        )
    reference = run("CPU", dtype=np.complex128)
    native = run("MLX", dtype=np.complex64)
    assert len(grid_runs) == 1
    assert grid_runs[0][0].nonlocal_response == 1
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = run("MLX", dtype=np.complex64)
    native_error = relative_error(native, reference)
    assert native_error <= error_bound(relative_error(mlx, reference))


def test_a_new_nl_length_refills_the_response(runs, monkeypatch):
    """The context's response follows the solver's: a second length, MLX's result."""
    simu = make(NLSE, "MLX", n=N, **(LOSSLESS | {"nl_length": NL_LENGTH}))
    simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    simu.nl_length = 2 * NL_LENGTH
    native = simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    assert len(runs) == 2
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
    mlx = simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    native, mlx = (np.asarray(simu._backend.to_numpy(a)) for a in (native, mlx))
    assert relative_error(native, mlx) <= REFILL_TOL


def test_a_nonlocal_volume_of_odd_nt_stays_on_mlx(grid_runs):
    """The native smoothing pairs t points: an odd NZ steps on MLX."""
    simu = line_or_volume(
        NLSE_3d,
        "MLX",
        NZ=VOLUME[2] + 1,
        nl_length=NL_LENGTH,
        energy=NONLOCAL_VOLUME_ENERGY,
    )
    simu.out_field(envelope(simu).astype(np.complex64), simu.L, verbose=False)
    assert grid_runs == []


def chain(stepper, field, runs, hold=False):
    """Return field after ``runs`` one-step runs, and each run's output held lazily."""
    held = []
    for i in range(runs):
        field = stepper.advance(field, 1, opening=i == 0, closing=i == runs - 1)
        if hold:
            held.append(field * 1)
    return field, held


def test_a_lazy_copy_held_across_runs_keeps_its_values(runs):
    """A callback's lazy A * 1 is read after the next run: its buffer is not reused.

    Against the same chain evaluated a run at a time, so both fill their kernels
    at the same run.
    """
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 9)
    chained = dataclasses.replace(segment, n_steps=CHAIN_RUNS)
    expected = []
    field = segment.field
    stepper = backend.open_segment(chained)
    for i in range(CHAIN_RUNS):
        last = i == CHAIN_RUNS - 1
        field = stepper.advance(field, 1, opening=i == 0, closing=last)
        expected.append(np.array(field))
    stepper = backend.open_segment(chained)
    last, held = chain(stepper, segment.field, CHAIN_RUNS, hold=True)
    np.testing.assert_array_equal(np.array(last), expected[-1])
    for got, want in zip(held, expected, strict=True):
        np.testing.assert_array_equal(np.array(got), want)


def with_potential(backend, segment, depth):
    """Return segment under a uniform potential of ``depth``, in V_scaled's units."""
    potential = np.full((N, N), depth, np.float32)
    return dataclasses.replace(segment, V_scaled=backend.from_numpy(potential))


def test_a_fill_waits_for_every_run_its_owner_left_lazy(runs):
    """Two lazy runs on two fields, then another segment fills the shared context.

    The first run, evaluated last, still reads its own segment's potential.
    """
    backend = get_backend("MLX")
    segment, field = random_segment(backend, 12)
    mine, other = (with_potential(backend, segment, v) for v in OWNER_POTENTIALS)
    alone = backend.open_segment(mine).advance(
        mine.field, 1, opening=True, closing=True
    )
    expected = np.array(alone)
    stepper = backend.open_segment(mine)
    first = stepper.advance(mine.field, 1, opening=True, closing=True)
    second_field = backend.from_numpy(field.astype(np.complex64))
    stepper.advance(second_field, 1, opening=True, closing=True)
    backend.open_segment(other).advance(other.field, 1, opening=True, closing=True)
    np.testing.assert_array_equal(np.array(first), expected)


def test_a_chain_copies_only_the_field_its_caller_holds(monkeypatch):
    """Each run donates the last one's buffer: one copy, of the segment's field.

    A run that copied would hold its input until the command buffer completes:
    CHAIN_RUNS fields at the peak (8.0 measured), where the chain holds 1.0.
    Not under ``runs``, whose record holds every field a run reads.
    """
    monkeypatch.setattr(metal_tuning, "setting", untuned)
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 10)
    stepper = backend.open_segment(dataclasses.replace(segment, n_steps=CHAIN_RUNS))
    last, _ = chain(stepper, segment.field, CHAIN_RUNS)
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(last)
    assert mx.get_peak_memory() - before < 2 * segment.field.nbytes


def test_a_step_size_dropped_and_seen_again_gets_a_new_serial(runs):
    """Each cached run its own serial; one re-made after a drop, a new one."""
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 13)
    stepper = backend.open_segment(segment)
    serials = [stepper._params.serial]
    for k in range(1, mlx_backend.RUN_CACHE_SIZE + 1):
        stepper.retarget(dataclasses.replace(segment, delta_z=segment.delta_z / 2**k))
        serials.append(stepper._params.serial)
    assert (segment.delta_z, segment.merged) not in stepper._runs
    stepper.retarget(segment)
    serials.append(stepper._params.serial)
    assert len(set(serials)) == len(serials) and 0 not in serials


def test_a_retargeted_stepper_steps_as_one_opened_on_the_new_step(runs):
    """The rest of a segment on another step, and back, as fresh steppers run it."""
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 11)
    other = dataclasses.replace(segment, delta_z=segment.delta_z / 2, n_steps=2)
    back = dataclasses.replace(segment, n_steps=1)
    fresh = backend.open_segment(segment).advance(
        segment.field, 1, opening=True, closing=True
    )
    fresh = backend.open_segment(other).advance(fresh, 2, opening=True, closing=True)
    fresh = backend.open_segment(back).advance(fresh, 1, opening=True, closing=True)
    stepper = backend.open_segment(segment)
    field = stepper.advance(segment.field, 1, opening=True, closing=True)
    stepper.retarget(other)
    field = stepper.advance(field, 2, opening=True, closing=True)
    stepper.retarget(back)
    field = stepper.advance(field, 1, opening=True, closing=True)
    np.testing.assert_array_equal(np.array(field), np.array(fresh))


def chi_solver(backend, isat):
    """Return an N x N solver whose medium is saturable Kerr chi tables, one per isat.

    Its potential V is ``well(simu)``; a scalar isat gives one table, which
    every member reads.
    """
    simu = make(NLSE, backend, n=N, alpha=0, n2=0, Isat=np.inf)
    simu.V = well(simu)
    low, high = CHI_DECADES
    grid = np.logspace(low, high, (high - low) * CHI_POINTS_PER_DECADE + 1)
    chi = 2 * PHYSICS["n2"] * grid / (1 + grid / np.asarray(isat)[..., None])
    simu.chi = ChiTable.from_arrays(
        grid, chi, np.zeros(np.shape(isat)), points_per_decade=CHI_POINTS_PER_DECADE
    )
    return simu


def chi_propagate(backend, dtype, isat, members, z=Z):
    """Return ``members`` beams after z through chi_solver's tables, and the peak.

    The beams are stepped in dtype on the backend and returned widened to
    complex128, with the solver's ``chi_max_intensity``; the step is Z / STEPS,
    the potential ``well``. One member is an unbatched beam.
    """
    simu = chi_solver(backend, isat)
    field = beam(simu, dtype)
    if members > 1:
        field = np.ascontiguousarray(np.broadcast_to(field, (members, *field.shape)))
    out = simu.out_field(
        field, z, delta_z=Z / STEPS, splitting=Splitting.LIE, verbose=False
    )
    stepped = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    return stepped, simu.chi_max_intensity


def host_chi_step(*args):
    """``mlx_kernels.chi_medium``, which a native chi run never calls."""
    raise AssertionError("the chi step ran on MLX, outside the native step")


def counted_chi_step(calls, chi_medium, *args):
    """``chi_medium(*args)``, its arguments appended to ``calls`` first."""
    calls.append(args)
    return chi_medium(*args)


@pytest.mark.parametrize(
    ("isat", "members"),
    [(CHI_ISAT, 1), (CHI_ISAT[0], CHI_ISAT.size)],
    ids=["a table per member", "one table, a batch of fields"],
)
def test_a_chi_run_steps_natively_as_close_to_cpu_as_mlx(
    runs, monkeypatch, isat, members
):
    """A chi run steps in the native step, which raises the peak MLX's does."""
    reference, _ = chi_propagate("CPU", np.complex128, isat, members)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx, mlx_peak = chi_propagate("MLX", np.complex64, isat, members)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_kernels, "chi_medium", host_chi_step)
        native, peak = chi_propagate("MLX", np.complex64, isat, members)
    assert runs
    assert native.shape == reference.shape == (CHI_ISAT.size, N, N)
    native_error = relative_error(native, reference)
    assert native_error <= error_bound(relative_error(mlx, reference))
    assert peak == pytest.approx(mlx_peak, rel=CHI_PEAK_RTOL)


def test_a_chi_run_steps_natively_beside_grids_of_zeros(runs, monkeypatch):
    """Grids of 0 for n2 and alpha send no map: the run is the bare chi run's."""
    monkeypatch.setattr(mlx_kernels, "chi_medium", host_chi_step)
    outs = []
    for grids in (False, True):
        simu = chi_solver("MLX", CHI_ISAT[0])
        if grids:
            simu.n2 = np.zeros((N, N))
            simu.alpha = np.zeros((N, N))
        field = beam(simu, np.complex64)
        outs.append(simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False))
    assert len(runs) == len(outs)
    np.testing.assert_array_equal(np.array(outs[1]), np.array(outs[0]))


def test_a_chi_run_s_cut_step_follows_its_native_steps(runs, monkeypatch):
    """Whole steps and a half, short of the medium's end: the half on MLX, once."""
    z = Z * (1 - CUT_STEP / STEPS)
    reference, _ = chi_propagate("CPU", np.complex128, CHI_ISAT, 1, z)
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx, mlx_peak = chi_propagate("MLX", np.complex64, CHI_ISAT, 1, z)
    calls = []
    with monkeypatch.context() as patch:
        counted = functools.partial(counted_chi_step, calls, mlx_kernels.chi_medium)
        patch.setattr(mlx_kernels, "chi_medium", counted)
        native, peak = chi_propagate("MLX", np.complex64, CHI_ISAT, 1, z)
    assert runs
    assert len(calls) == 1
    native_error = relative_error(native, reference)
    assert native_error <= error_bound(relative_error(mlx, reference))
    assert peak == pytest.approx(mlx_peak, rel=CHI_PEAK_RTOL)


@pytest.mark.parametrize("isat", [CHI_ISAT[0], CHI_ISAT], ids=["one table", "two"])
def test_a_nan_pixel_makes_the_native_chi_peak_nan(runs, monkeypatch, isat):
    """A NaN wins the native step's peak, which fast math must not drop."""
    simu = chi_solver("MLX", isat)
    field = beam(simu)
    field[NAN_PIXEL] = np.nan
    monkeypatch.setattr(mlx_kernels, "chi_medium", host_chi_step)
    simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False)
    assert runs
    assert np.isnan(simu.chi_max_intensity)


def test_a_run_past_the_steps_left_raises(runs):
    """A run takes from 1 step to the steps left, no more."""
    backend = get_backend("MLX")
    segment, _ = random_segment(backend, 12)
    stepper = backend.open_segment(dataclasses.replace(segment, n_steps=1))
    with pytest.raises(ValueError, match="1 left"):
        stepper.advance(segment.field, 2, opening=True, closing=True)
    with pytest.raises(ValueError):
        stepper.advance(segment.field, 0, opening=True, closing=True)


@dataclasses.dataclass(frozen=True)
class RadialRun:
    """An NLSE_radial run of radial_run's.

    Attributes:
        nodes (int): ``NX``.
        rows (int): Beams in the batch, of waists RADIAL_WAIST down to
            RADIAL_LAST_WAIST of it.
        stepping (tuple): ``(Method, Splitting)``.
        nl_length (float): Non-local length in m.
        member_scales (float | np.ndarray): Each beam's n2 and alpha, of the
            shared ones, ``(rows, 1)``; 1.0 shares them.
        cls (type): NLSE_radial or a subclass.
    """

    nodes: int
    rows: int
    stepping: tuple = STEPPINGS[1]
    nl_length: float = 0.0
    member_scales: float | np.ndarray = 1.0
    cls: type = NLSE_radial


def radial_run(backend, dtype, run):
    """Return run's beams after RADIAL_LENGTH, widened to complex128.

    Args:
        backend (str): Backend name.
        dtype (type): The field's complex dtype.
        run (RadialRun): The run.

    Returns:
        np.ndarray: ``(rows, nodes)``.
    """
    k = 2 * np.pi / RADIAL_WAVELENGTH
    simu = run.cls(
        alpha=RADIAL_ALPHA * run.member_scales,
        power=RADIAL_POWER,
        window=RADIAL_WINDOW,
        n2=RADIAL_PHASE / (k * RADIAL_PEAK * RADIAL_LENGTH) * run.member_scales,
        V=None,
        L=RADIAL_LENGTH,
        NX=run.nodes,
        Isat=RADIAL_ISAT,
        nl_length=run.nl_length,
        backend=backend,
    )
    waists = RADIAL_WAIST * np.linspace(1.0, RADIAL_LAST_WAIST, run.rows)[:, None]
    radii = simu.X.astype(np.float64)
    field = (RADIAL_AMPLITUDE * np.exp(-(radii**2) / waists**2)).astype(dtype)
    out = simu.out_field(
        field,
        RADIAL_LENGTH,
        delta_z=RADIAL_LENGTH / STEPS,
        method=run.stepping[0],
        splitting=run.stepping[1],
        normalize=False,
        verbose=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


def assert_radial_run_as_close_as_mlx(monkeypatch, run, native, reference):
    """Assert the native run errs at most RADIAL_SPREAD times MLX's product's.

    Args:
        monkeypatch (pytest.MonkeyPatch): Declines the segment for MLX's run.
        run (RadialRun): The run native and reference are of.
        native (np.ndarray): The native run's beams.
        reference (np.ndarray): The CPU's, complex128.
    """
    with monkeypatch.context() as patch:
        patch.setattr(mlx_backend.MLXBackend, "open_segment", decline)
        mlx = radial_run("MLX", np.complex64, run)
    native_error = max(map(relative_error, native, reference))
    mlx_error = max(map(relative_error, mlx, reference))
    assert native_error <= RADIAL_SPREAD[run.stepping[0]] * mlx_error, (
        native_error,
        mlx_error,
    )


# Every class by every stepping, local and non-local.
@pytest.mark.parametrize(
    ("case", "stepping", "nl_length"),
    [
        (case, stepping, nl_length)
        for nl_length in (0.0, RADIAL_NL_LENGTH)
        for case in RADIAL_CASES
        for stepping in STEPPINGS
    ],
    ids=[
        f"{case}-{i}{'-non-local' if nl_length else ''}"
        for nl_length in (0.0, RADIAL_NL_LENGTH)
        for case in RADIAL_CASES
        for i in STEPPING_IDS
    ],
)
def test_a_radial_run_steps_natively_as_close_to_cpu_as_mlx(
    runs, monkeypatch, case, stepping, nl_length
):
    """One native run a segment, within RADIAL_SPREAD of MLX's product's error."""
    run = RadialRun(*RADIAL_CASES[case], stepping=stepping, nl_length=nl_length)
    reference = radial_run("CPU", np.complex128, run)
    native = radial_run("MLX", np.complex64, run)
    assert len(runs) == 1
    assert runs[0][0].propagator == metal_step.PROPAGATOR_GRID
    assert runs[0][0].nonlocal_response == int(nl_length > 0)
    assert_radial_run_as_close_as_mlx(monkeypatch, run, native, reference)


def test_a_radial_run_steps_on_mlx_where_its_product_is_faster(runs, monkeypatch):
    """``hankel_product`` choosing MLX's: no native run."""
    monkeypatch.setattr(
        metal_tuning,
        "hankel_product",
        lambda nodes, rows, *, non_local: metal_tuning.Product.MLX,
    )
    radial_run("MLX", np.complex64, RadialRun(*RADIAL_CASES["narrow"]))
    assert runs == []


@pytest.mark.parametrize("method", list(METHODS))
def test_a_radial_batch_of_member_parameters_steps_natively(runs, monkeypatch, method):
    """n2 and alpha one per beam, broadcast over the nodes, in one native run."""
    run = RadialRun(
        RADIAL_CASES["narrow"][0],
        len(RADIAL_MEMBER_SCALES),
        stepping=(method, Splitting.STRANG),
        member_scales=RADIAL_MEMBER_SCALES,
    )
    reference = radial_run("CPU", np.complex128, run)
    native = radial_run("MLX", np.complex64, run)
    assert len(runs) == 1
    assert_radial_run_as_close_as_mlx(monkeypatch, run, native, reference)


def test_a_complex128_radial_run_moves_to_the_cpu(runs):
    """MLX has no float64: a complex128 line steps on the CPU, no native run."""
    run = RadialRun(*RADIAL_CASES["narrow"])
    with pytest.warns(UserWarning, match="does not support double precision"):
        moved = radial_run("MLX", np.complex128, run)
    assert runs == []
    np.testing.assert_array_equal(moved, radial_run("CPU", np.complex128, run))


@pytest.mark.parametrize(
    "nl_length", [0.0, RADIAL_NL_LENGTH], ids=["local", "non-local"]
)
def test_a_radial_run_s_failed_buffer_raises_and_the_next_run_is_whole(runs, nl_length):
    """A native radial run's failed buffer raises from out_field; the next is as before."""
    run = RadialRun(
        *RADIAL_CASES["mid-unaligned"], stepping=STEPPINGS[2], nl_length=nl_length
    )
    expected = radial_run("MLX", np.complex64, run)
    with failing_runs(1), pytest.raises(DeviceError, match=INJECTED):
        radial_run("MLX", np.complex64, run)
    again = radial_run("MLX", np.complex64, run)
    assert len(runs) == 3  # every run native, the failed one too
    np.testing.assert_array_equal(again, expected)


@pytest.mark.parametrize("short", ["matrix", "scale"])
def test_a_radial_run_refuses_a_hankel_array_of_other_nodes(short):
    """T must be nodes^2 floats and s nodes, as the library reads them."""
    nodes = RADIAL_CASES["narrow"][0]
    step = metal_step.MetalStep((1, nodes), hankel=True)
    matrix = mx.zeros((nodes, nodes - (short == "matrix")), mx.float32)
    scale = mx.zeros((nodes - (short == "scale"),), mx.float32)
    params = metal_step.run_params(
        1, after=(0.0,), propagator=metal_step.PROPAGATOR_GRID
    )
    try:
        with pytest.raises(ValueError, match="field's nodes"):
            native.load_mlx_extension().run(
                mx.zeros((1, nodes), mx.complex64),
                step.handle,
                ctypes.addressof(params),
                [],
                [],
                [],
                [matrix, scale],
            )
    finally:
        step.close()


def radial_multiply_of_nlse_radial(self, A, multiplier, increment):
    """Override ``_radial_multiply`` by calling NLSE_radial's own."""
    return NLSE_radial._radial_multiply(self, A, multiplier, increment)


def test_a_radial_subclass_overriding_its_product_stays_on_mlx(runs):
    """``_radial_multiply`` is a step a native segment takes the place of."""
    subclass = type(
        "Subclass", (NLSE_radial,), {"_radial_multiply": radial_multiply_of_nlse_radial}
    )
    radial_run("MLX", np.complex64, RadialRun(*RADIAL_CASES["narrow"], cls=subclass))
    assert runs == []
