"""libnlse_metal through its numpy wrapper, against numpy and closed forms.

GitHub's macOS runners run this file: every tolerance holds on any Metal
device, from the Metal Shading Language's precision tables (4.1, 8.4).
"""

import ctypes
import functools
import importlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import (
    INJECTED_PASS,
    MLX_FAILURE,
    failing_passes,
    mlx_field,
    native_run,
    relative_error,
)
from NLSE import Splitting
from NLSE._native import load_library
from NLSE.backends import DeviceError
from NLSE.utils import __MLX_AVAILABLE__

# A module-level skip, not a mark: a run steps an MLX array's buffer.
if not __MLX_AVAILABLE__:
    pytest.skip("MLX not available", allow_module_level=True)

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

import mlx.core as mx
from NLSE.kernels import metal_step
from NLSE.kernels.chi import PotentialKind
from NLSE.kernels.metal_step import (
    COUPLING_VALUES,
    DRIVE_TERMS,
    MAP_ALPHA,
    MAP_DRIVE,
    MAP_G,
    MAP_G12,
    MAP_INV_ISAT,
    MAP_KINDS,
    MAP_POTENTIAL,
    MAP_POTENTIAL2,
    METHOD_RK4,
    PROPAGATOR_AXES,
    PROPAGATOR_GRID,
    PROPAGATOR_SEPARABLE,
    MetalStep,
    chunk_params,
    device_name,
    rk4_params,
    run_params,
)

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
metal_passes = importlib.import_module("metal_passes")

# What needs the library but no device is in test_metal_build.py.
# Rows and columns of unequal length, so that swapping them shows.
NY, NX = 32, 64
# The nonlinear step's constants: its phase stays below pi on the seeded field.
NL_DZ, NL_G, NL_INV_ISAT = 0.3, 0.7, 0.1
# Relative error of a nonlinear pass: sin and cos each within 2^-13 on
# [-pi, pi] with fast math (Metal Shading Language 4.1, Table 8.2), against
# which exp's 3 + floor(|2x|) ulp, sqrt's and the divisions' few ulp are
# negligible; 2.1e-7 measured on an M3 Max.
NL_TOL = 2 * 2.0**-13
# A lone plane's convolution kernel, a sub-step's (step.cpp): a grid of complex64.
KERNEL_BYTES = NY * NX * 8
# Relative errors of the transforms, 10 times those measured on an M3 Max:
# 4.6e-7 after 3 round trips, 4.9e-7 for the plane wave's one step.
ROUND_TRIP_TOL = 5e-6
PLANE_WAVE_TOL = 5e-6
# The non-local response 1 / (1 + (l K)^2), l in cells; a modulation of
# NONLOCAL_DEPTH in bin KX along x is smoothed by R(KX) = 1 / (1 + (2 pi l KX / NX)^2).
NONLOCAL_CELLS = 1.5
NONLOCAL_DEPTH = 0.5
# A smoothing's FFT pair adds about the plane wave's transform error to a pass's.
NONLOCAL_TOL = NL_TOL + PLANE_WAVE_TOL
# The plane wave's wavenumbers, in bins along y and x.
KY, KX = 3, 5
# Fields of a batched context; member m's plane wave is in bin (KY + m, KX + 2 m).
BATCH = 3
# Nodes of the tables the chi refusal tests bind.
CHI_POINTS = 4
# Side of the offset view tests' grids: MLX shares a view's buffer only when the
# buffer is at most 16 KiB larger than the view, so larger grids are copied.
VIEW_SIDE = 16
# Grids with a prime factor above 13, which VkFFT transforms by Bluestein's
# (17, 39 = 3 x 13 aside) or Rader's algorithm, whose set-up released
# autoreleased objects twice before vkfft_metal_autorelease.patch: 34x34 and
# 170x170 crashed. 2.5e-7 to 3.6e-7 against complex128 measured on an M3 Max.
# 47 along y: VkFFT's convolution of it returned 89 times the field (47x64).
NON_SMOOTH_GRIDS = [(34, 34), (170, 170), (17, 39), (47, 64), (64, 47)]
NON_SMOOTH_TOL = 5e-6
# Grids of VkFFT's radices whose y is no power of two: the convolution's shader did
# not compile on 26 along y (40 lines of it on stdout), and did on 24 (M3 Max).
UNCONVOLVED_GRIDS = [*NON_SMOOTH_GRIDS, (26, 26), (24, 32)]
# A grid VkFFT splits the y axis of at this coalescedMemory (it does not at 32 B):
# its convolution's kernel order is VkFFT's own, so the context keeps the separable step.
# 1024 values of 64 B pass the 32 KB of threadgroup memory every Apple GPU reports.
SPLIT_GRID, SPLIT_COALESCED = (1024, 64), 64
# Batches of planes of step.cpp's MEMBER_CONVOLUTION_BYTES (8 MiB: 1024^2 complex64)
# or more, which convolve plane by plane, each launch bound at its member's offset; at
# SPLIT_GRID's 32 B VkFFT keeps each axis one upload, as a convolution needs.
# (grid, batch, linear sub-steps): two members, three under Yoshida's three
# sub-steps (a kernel each), and planes of 16 MiB longer along x (2048 along y
# keeps the separable step at 32 B).
MEMBER_COALESCED = 32
MEMBER_CASES = [
    ((1024, 1024), 2, 1),
    ((1024, 1024), 3, 3),
    ((1024, 2048), 2, 1),
]
MEMBER_IDS = ["1024^2 x 2", "1024^2 x 3 yoshida", "1024x2048 x 2"]
# One axis of a plane in a single VkFFT upload each, and no third axis.
ONE_UPLOAD_PLANE = [1, 1, -1]
# Phases about 50 rad, far past the [-pi, pi] the fast sin and cos are
# specified on: held to that range's bound, each device reducing the argument
# its own way (1.7e-7 measured on an M3 Max, 6.3e-6 on GitHub's macOS runner).
# The solver's step limit keeps such phases to where the field is weak.
LARGE_PHASE, LARGE_PHASE_SPREAD = 50.0, 0.1
LARGE_PHASE_TOL = NL_TOL
# The loss's half rate, and the u = 2 alpha dz of each arm: under
# kernels.metal's NLSE_LOSS_SOLVED_LIMIT of 0.1, then past it (frozen).
LOSS_ALPHA = 0.05
SOLVED_U, FROZEN_U = 0.03, 0.2
# Im V of the absorbing potential, per unit length: 3e-2 of amplitude a step.
ABSORPTION = 0.1
ABSORBING = 1 + 1j * ABSORPTION  # a complex potential per unit of real one
# Steps of a real run cut into calls.
CHUNKED_STEPS = 4
# Seed of a driven run's profiles and rates (dimensionless random draws).
DRIVE_SEED = 11
# RK4's step, and the dispersion operator's largest |D| (in 1/length): their
# product 1 keeps h D inside RK4's stability region, |h lambda| < 2.8 on the
# imaginary axis. Steps of a run.
RK4_DZ = 0.02
RK4_D_MAX = 1 / RK4_DZ
RK4_STEPS = 3
# Classic RK4's tableau (Butcher): the midpoint stages step h / RK4_MIDPOINT, the
# two midpoint slopes weigh RK4_MIDDLE_WEIGHT, and the weights 1, 2, 2, 1 sum to
# RK4_WEIGHT_SUM.
RK4_MIDPOINT = 2
RK4_MIDDLE_WEIGHT = 2
RK4_WEIGHT_SUM = 6
# Relative error of RK4_STEPS steps: each stage's argument passes one transform
# pair, within PLANE_WAVE_TOL, and a step's weights h/6 (1, 2, 2, 1) sum to h,
# so a step adds about one pair's; 2.8e-7 measured on an M3 Max.
RK4_TOL = RK4_STEPS * PLANE_WAVE_TOL
# id: (potential kind, alpha, nonlocal_response). The real potential is one
# per member, the complex one shared.
RK4_FORMS = {
    "local": (PotentialKind.NONE, 0.0, 0),
    "real V, loss": (PotentialKind.REAL, LOSS_ALPHA, 0),
    "complex V": (PotentialKind.COMPLEX, 0.0, 0),
    "non-local, complex V, loss": (PotentialKind.COMPLEX, LOSS_ALPHA, 1),
}


def random_field(seed: int = 0) -> np.ndarray:
    """Return a seeded complex64 field of standard normal parts."""
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, NY, NX))
    return (parts[0] + 1j * parts[1]).astype(np.complex64)


def loss_saturation(sat: np.ndarray, u: float) -> np.ndarray:
    """Return loss_series.h's nlse_loss_saturation, in float64."""
    w = sat * u
    cubic = sat * (5 / 6 - 5 / 8 * sat) - 1 / 4
    square = sat / 2 - 1 / 3
    return sat + sat**2 * w * (w * (w * cubic + square) - 1 / 2)


def nonlinear_reference(
    field: np.ndarray,
    dz: float,
    potential=None,
    alpha: float = 0.0,
    g: float = NL_G,
    inv_isat: float = NL_INV_ISAT,
    intensity: np.ndarray | None = None,
) -> np.ndarray:
    """Return one nonlinear application in complex128: kernels.cl's model.

    The solved arm where ``|2 alpha dz| <= 0.1``, the frozen one past it, point by
    point; alpha, g and inv_isat may be grids. ``intensity`` is what the interaction
    reads; None is ``|field|^2``.
    """
    a = field.astype(np.complex128)
    intensity = np.abs(a) ** 2 if intensity is None else intensity
    sat = 1 / (1 + inv_isat * intensity)
    u = 2 * alpha * dz
    solved = np.abs(u) <= 0.1
    P = np.where(solved, loss_saturation(sat, u), sat)
    decay = np.where(solved, np.sqrt(1 - P * u), np.exp(-alpha * sat * dz))
    v = np.zeros_like(intensity) if potential is None else potential
    phase = dz * (g * intensity * P + np.real(v))
    decay = decay * np.exp(-dz * np.imag(v))
    return a * decay * np.exp(1j * phase)


def nonlinear_only(
    step, dz: float, alpha: float = 0.0, potential: int = PotentialKind.NONE
):
    """Set every member's parameters; return one nonlinear pass of dz and no step."""
    step.members()[...] = (alpha, NL_G, NL_INV_ISAT)
    return run_params(0, after=(0.0,), open_dz=dz, potential=potential)


def run_on(step, values, params, maps=()) -> np.ndarray:
    """Return values, as ``(batch, *shape)``, stepped by ``params`` in an MLX array."""
    field = mlx_field(values, (step.batch, *step.shape))
    return np.array(native_run(step, field, params, maps=maps))


def potential_maps(*grids) -> list:
    """Return the maps a run reads its potentials from: a field's, or a pair's two."""
    kinds = (MAP_POTENTIAL, MAP_POTENTIAL2)[: len(grids)]
    return [(kind, mx.array(grid)) for kind, grid in zip(kinds, grids, strict=True)]


def run_in_calls(step, values, params, per_call, maps=()) -> np.ndarray:
    """Return values stepped by params in calls of per_call steps, as MetalStepper cuts a run."""
    field = mlx_field(values, (step.batch, *step.shape))
    for done in range(0, params.n_steps, per_call):
        k = min(per_call, params.n_steps - done)
        last = done + k == params.n_steps
        part = chunk_params(params, done, k, opening=done == 0, closing=last)
        field = native_run(step, field, part, maps=maps)
    return np.array(field)


def run_convolved(step, values, params) -> np.ndarray:
    """Return values stepped by params under a new serial, as a callback's second run.

    A lone plane's first run of a lone step takes the separable step; the second,
    repeating its serial, fills the kernels and convolves (step.cpp's refills). The
    first steps zeros: a plane the convolution misses keeps a zero increment.
    """
    params.serial = metal_step.new_serial()
    run_on(step, 0, params)
    return run_on(step, values, params)


# A run of no serial, then the same convolved where the context is a lone plane.
RUNS = [run_on, run_convolved]
RUN_IDS = ["separable", "convolved"]


def separable(step, rows, columns, j: int = 0) -> None:
    """Fill sub-step j's factors of P = rows[y] columns[x] as the run reads P - 1.

    (rows - 1 + 1 - 1 / columns) columns = P - 1, each factor carrying 1/N.
    """
    n = math.prod(step.shape)
    step.rows(j)[...] = (rows - 1) / n
    step.columns(j)[...] = columns
    step.offsets(j)[...] = (1 - 1 / np.asarray(columns)) / n


def plane_wave() -> np.ndarray:
    """Return the plane wave in bin (KY, KX)."""
    y, x = np.mgrid[0:NY, 0:NX]
    return np.exp(2j * np.pi * (KY * y / NY + KX * x / NX))


@pytest.fixture
def step():
    """Yield a step on the test grid, freed afterwards."""
    step = MetalStep((NY, NX))
    yield step
    step.close()


def test_a_nonlinear_step_matches_numpy(step):
    """``A exp(i dz (g I / (1 + I / Isat) + V))``, the opening half step alone."""
    field = random_field()
    potential = np.random.default_rng(1).random((NY, NX), dtype=np.float32)
    expected = nonlinear_reference(field, NL_DZ, potential)
    assert np.max(np.abs(np.angle(expected / field))) < np.pi
    params = nonlinear_only(step, NL_DZ, potential=PotentialKind.REAL)
    out = run_on(step, field, params, potential_maps(potential))
    assert relative_error(out, expected) <= NL_TOL


def test_a_phase_of_50_radians_matches_numpy(step):
    """``A exp(i dz V)`` with dz V about 50 rad: the sine and cosine still hold."""
    rng = np.random.default_rng(4)
    field = np.exp(2j * np.pi * rng.random((NY, NX))).astype(np.complex64)
    spread = rng.uniform(1 - LARGE_PHASE_SPREAD, 1 + LARGE_PHASE_SPREAD, (NY, NX))
    potential = (LARGE_PHASE * spread).astype(np.float32)
    expected = field.astype(np.complex128) * np.exp(1j * potential.astype(np.float64))
    params = run_params(0, after=(0.0,), open_dz=1.0, potential=PotentialKind.REAL)
    out = run_on(step, field, params, potential_maps(potential))
    assert relative_error(out, expected) <= LARGE_PHASE_TOL


@pytest.mark.parametrize(
    "u", [SOLVED_U, -SOLVED_U, FROZEN_U], ids=["solved", "gain", "frozen"]
)
def test_a_lossy_step_matches_the_loss_model(step, u):
    """The solved step under ``|u| = 0.1``, the frozen ``exp(-alpha P dz)`` past it."""
    field = random_field()
    dz = u / (2 * LOSS_ALPHA)
    expected = nonlinear_reference(field, dz, alpha=LOSS_ALPHA)
    out = run_on(step, field, nonlinear_only(step, dz, alpha=LOSS_ALPHA))
    assert relative_error(out, expected) <= NL_TOL


def test_a_complex_potential_absorbs_as_exp_minus_dz_im_v(step):
    """``A exp(i dz Re V) exp(-dz Im V)`` with the interaction."""
    field = random_field()
    rng = np.random.default_rng(6)
    potential = (rng.random((NY, NX)) + 1j * ABSORPTION * rng.random((NY, NX))).astype(
        np.complex64
    )
    expected = nonlinear_reference(field, NL_DZ, potential)
    params = nonlinear_only(step, NL_DZ, potential=PotentialKind.COMPLEX)
    out = run_on(step, field, params, potential_maps(potential))
    assert relative_error(out, expected) <= NL_TOL


def test_a_zero_imaginary_potential_steps_as_a_real_one(step):
    """Complex V with Im V = 0 against real V: both within the pass's bound."""
    field = random_field()
    potential = np.random.default_rng(1).random((NY, NX), dtype=np.float32)
    params = nonlinear_only(step, NL_DZ, potential=PotentialKind.COMPLEX)
    complex_v = run_on(
        step, field, params, potential_maps(potential.astype(np.complex64))
    )
    params = nonlinear_only(step, NL_DZ, potential=PotentialKind.REAL)
    real_v = run_on(step, field, params, potential_maps(potential))
    assert relative_error(complex_v, real_v) <= 2 * NL_TOL


def test_two_applications_in_one_pass_are_applied_in_order(step):
    """Unmerged Strang's N(h) N(h) between two steps: one pass, as two in numpy."""
    field = random_field()
    alpha_dz = SOLVED_U / 2
    expected = nonlinear_reference(
        nonlinear_reference(field, NL_DZ / 2, alpha=alpha_dz / NL_DZ),
        NL_DZ / 2,
        alpha=alpha_dz / NL_DZ,
    )
    separable(step, 1, 1)
    step.members()[...] = (alpha_dz / NL_DZ, NL_G, NL_INV_ISAT)
    params = run_params(0, after=(0.0,), open_dz=NL_DZ / 2, close_dz=NL_DZ / 2)
    assert relative_error(run_on(step, field, params), expected) <= 2 * NL_TOL


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_a_round_trip_returns_the_field(step, run):
    """P = 1 and no nonlinearity: three steps change nothing."""
    field = random_field()
    separable(step, 1, 1)
    out = run(step, field, run_params(3, after=(1.0,)))
    assert relative_error(out, field) <= ROUND_TRIP_TOL


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_the_propagator_is_rows_times_columns(step, run):
    """A plane wave in bin (KY, KX) is multiplied by ``rows[KY] columns[KX]``."""
    wave = plane_wave()
    rng = np.random.default_rng(2)
    rows = np.exp(2j * np.pi * rng.random(NY))
    columns = np.exp(2j * np.pi * rng.random(NX))
    separable(step, rows, columns)
    out = run(step, wave, run_params(1, after=(0.0,)))
    expected = wave * rows[KY] * columns[KX]
    assert relative_error(out, expected) <= PLANE_WAVE_TOL


@pytest.mark.parametrize("scale", [1 / (NY * NX), 1.0], ids=["scaled", "carrying 1/N"])
def test_a_grid_propagator_multiplies_its_bin(step, scale):
    """``PROPAGATOR_GRID``: the plane wave times ``grid[KY, KX]``, the scale once."""
    wave = plane_wave()
    grid = np.exp(2j * np.pi * np.random.default_rng(7).random((NY, NX)))
    step.grid()[...] = grid - 1 if scale != 1.0 else (grid - 1) / (NY * NX)
    params = run_params(1, after=(0.0,), grid_scale=scale, propagator=PROPAGATOR_GRID)
    out = run_on(step, wave, params)
    assert relative_error(out, wave * grid[KY, KX]) <= PLANE_WAVE_TOL


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
def test_three_linear_sub_steps_each_use_their_own_factors(step, run):
    """Yoshida's shape: sub-step j multiplies by its own rows and columns."""
    wave = plane_wave()
    rng = np.random.default_rng(8)
    expected = wave.copy()
    for j in range(3):
        rows = np.exp(2j * np.pi * rng.random(NY))
        columns = np.exp(2j * np.pi * rng.random(NX))
        separable(step, rows, columns, j)
        expected = expected * rows[KY] * columns[KX]
    out = run(step, wave, run_params(1, after=(0.0, 0.0, 0.0)))
    assert relative_error(out, expected) <= 3 * PLANE_WAVE_TOL


def rows_filled(step, rng) -> np.ndarray:
    """Set random unit rows and columns of 1; return the rows, a kernel filled from them."""
    rows = np.exp(2j * np.pi * rng.random(NY))
    separable(step, rows, 1)
    serial = metal_step.new_serial()
    run_on(step, plane_wave(), run_params(2, after=(0.0,), serial=serial))
    return rows


@pytest.mark.parametrize(
    ("steps", "calls"), [(2, 1), (1, 2)], ids=["two steps", "a serial repeated"]
)
def test_a_new_serial_refills_the_kernel(step, steps, calls):
    """New rows under a new serial multiply the wave, not the kernel filled before.

    Refilled by a run of two steps, or by the second of two one-step runs, the
    first taking the separable step (refills); then held for the next run.
    """
    wave = plane_wave()
    rng = np.random.default_rng(9)
    rows = 1j * rows_filled(step, rng)  # the stale kernel's turn is off by i^steps
    separable(step, rows, 1)
    params = run_params(steps, after=(0.0,), serial=metal_step.new_serial())
    for _ in range(calls):
        out = run_on(step, wave, params)
        assert relative_error(out, wave * rows[KY] ** steps) <= steps * PLANE_WAVE_TOL
    held = run_params(2, after=(0.0,), serial=params.serial)
    out = run_on(step, wave, held)  # filled: convolves on the kernel
    assert relative_error(out, wave * rows[KY] ** 2) <= 2 * PLANE_WAVE_TOL


def test_serial_0_takes_the_separable_step(step):
    """No serial, no promise: no kernel made, and the rows read as they are at each run."""
    wave = plane_wave()
    rng = np.random.default_rng(10)
    separable(step, 1, 1)
    before = step.context_bytes()
    run_on(step, wave, run_params(2, after=(0.0,)))
    assert step.context_bytes() == before
    rows = rows_filled(step, rng)
    for _ in range(2):
        rows = 1j * rows  # a kernel of the last rows turns it by -1
        separable(step, rows, 1)
        out = run_on(step, wave, run_params(2, after=(0.0,)))
        assert relative_error(out, wave * rows[KY] ** 2) <= 2 * PLANE_WAVE_TOL


def test_two_serials_take_turns_on_one_context(step):
    """Catches a kernel of one serial read by the other's runs: each turns by its own rows."""
    wave = plane_wave()
    rng = np.random.default_rng(11)
    turns = [
        (metal_step.new_serial(), np.exp(2j * np.pi * rng.random(NY))) for _ in range(2)
    ]
    for serial, rows in 3 * turns:
        separable(step, rows, 1)
        for steps in (1, 2):  # the separable step, then a fill
            out = run_on(step, wave, run_params(steps, after=(0.0,), serial=serial))
            error = relative_error(out, wave * rows[KY] ** steps)
            assert error <= steps * PLANE_WAVE_TOL


def test_a_serial_reused_on_more_sub_steps_fills_no_kernel(step):
    """Catches a sub-step convolved on a kernel its serial's one-sub-step fill never made."""
    wave = plane_wave()
    rows = np.exp(2j * np.pi * np.random.default_rng(12).random(NY))
    for j in range(3):
        separable(step, rows, 1, j)
    serial = metal_step.new_serial()
    run_on(step, wave, run_params(2, after=(0.0,), serial=serial))
    filled = step.context_bytes()
    out = run_on(step, wave, run_params(2, after=(0.0, 0.0, 0.0), serial=serial))
    assert relative_error(out, wave * rows[KY] ** 6) <= 6 * PLANE_WAVE_TOL
    assert step.context_bytes() == filled


def test_a_lone_plane_counts_a_kernel_a_sub_step(step):
    """Yoshida's shape: a lone step of a new serial makes no kernel, two steps three."""
    for j in range(3):
        separable(step, 1, 1, j)
    before = step.context_bytes()
    params = run_params(1, after=(0.0, 0.0, 0.0), serial=metal_step.new_serial())
    run_on(step, random_field(), params)
    assert step.context_bytes() == before
    params.n_steps = 2
    run_on(step, random_field(), params)
    assert step.context_bytes() == before + 3 * KERNEL_BYTES


@pytest.mark.parametrize("run", RUNS, ids=RUN_IDS)
@pytest.mark.parametrize(("ny", "nx"), NON_SMOOTH_GRIDS)
def test_a_non_smooth_grid_steps_as_numpy_does(ny, nx, run):
    """Bluestein and Rader grids: one linear step against complex128 numpy."""
    rng = np.random.default_rng(3)
    field = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    rows = np.exp(2j * np.pi * rng.random(ny))
    columns = np.exp(2j * np.pi * rng.random(nx))
    expected = np.fft.ifft2(np.fft.fft2(field) * rows[:, None] * columns[None, :])
    step = MetalStep((ny, nx))
    try:
        separable(step, rows, columns)
        out = run(step, field, run_params(1, after=(0.0,)))
        assert relative_error(out, expected) <= NON_SMOOTH_TOL
    finally:
        step.close()


@pytest.mark.parametrize(("ny", "nx"), UNCONVOLVED_GRIDS)
def test_a_grid_off_the_convolved_lengths_makes_no_kernel(ny, nx):
    """Catches a convolution tried off a power of two along y, or off VkFFT's radices."""
    step = MetalStep((ny, nx))
    try:
        separable(step, 1, 1)
        before = step.context_bytes()
        field = np.ones((ny, nx), np.complex64)
        run_convolved(step, field, run_params(1, after=(0.0,)))
        assert step.context_bytes() == before
    finally:
        step.close()


def test_a_grid_vkfft_splits_keeps_the_separable_step():
    """Catches a split axis convolved on a kernel in the order of one upload."""
    ny, nx = SPLIT_GRID
    rng = np.random.default_rng(13)
    field = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    rows = np.exp(2j * np.pi * rng.random(ny))
    expected = np.fft.ifft2(np.fft.fft2(field) * rows[:, None])
    step = MetalStep(SPLIT_GRID, SPLIT_COALESCED)
    try:
        separable(step, rows, 1)
        before = step.context_bytes()
        out = run_convolved(step, field, run_params(1, after=(0.0,)))
        assert relative_error(out, expected) <= NON_SMOOTH_TOL
        assert step.context_bytes() == before
    finally:
        step.close()


def member_factors(grid: tuple, sub_steps: int, seed: int) -> list:
    """Return each linear sub-step's random unit (rows, columns) on grid."""
    rng = np.random.default_rng(seed)
    return [
        (
            np.exp(2j * np.pi * rng.random(grid[0])),
            np.exp(2j * np.pi * rng.random(grid[1])),
        )
        for _ in range(sub_steps)
    ]


def fill_factors(step, factors: list) -> np.ndarray:
    """Fill each sub-step's factors on step; return the propagators' product."""
    product = 1
    for j, (rows, columns) in enumerate(factors):
        separable(step, rows, columns, j)
        product = product * np.outer(rows, columns)
    return product


def member_fields(grid: tuple, batch: int, seed: int) -> np.ndarray:
    """Return batch standard normal complex planes of grid."""
    parts = np.random.default_rng(seed).standard_normal((2, batch, *grid))
    return parts[0] + 1j * parts[1]


@pytest.mark.parametrize(("grid", "batch", "sub_steps"), MEMBER_CASES, ids=MEMBER_IDS)
def test_a_batch_of_large_planes_convolves_each_member(grid, batch, sub_steps):
    """Catches a member convolved on another's plane, or a batch left unconvolved."""
    field = member_fields(grid, batch, 17)
    step = MetalStep(grid, MEMBER_COALESCED, batch=batch)
    try:
        propagator = fill_factors(step, member_factors(grid, sub_steps, 17))
        expected = np.fft.ifft2(np.fft.fft2(field) * propagator)
        before = step.context_bytes()
        out = run_convolved(step, field, run_params(1, after=(0.0,) * sub_steps))
        for member in range(batch):
            error = relative_error(out[member], expected[member])
            assert error <= sub_steps * NON_SMOOTH_TOL
        assert step.context_bytes() > before  # the kernel made: the batch convolved
        assert step.transform_uploads()[1] == ONE_UPLOAD_PLANE
    finally:
        step.close()


@pytest.mark.parametrize(("grid", "batch", "sub_steps"), MEMBER_CASES, ids=MEMBER_IDS)
def test_a_batch_steps_each_member_bitwise_as_a_lone_plane(grid, batch, sub_steps):
    """One plane's convolution app launched at each member's offset: no member differs."""
    field = member_fields(grid, batch, 18)
    factors = member_factors(grid, sub_steps, 18)
    params = run_params(2, after=(NL_DZ,) * sub_steps)
    step = MetalStep(grid, MEMBER_COALESCED, batch=batch)
    try:
        fill_factors(step, factors)
        step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
        out = run_convolved(step, field, params)
    finally:
        step.close()
    for member in range(batch):
        lone = MetalStep(grid, MEMBER_COALESCED)
        try:
            fill_factors(lone, factors)
            lone.members()[...] = (0.0, NL_G, NL_INV_ISAT)
            alone = run_convolved(lone, field[member], params)
        finally:
            lone.close()
        np.testing.assert_array_equal(out[member], alone[0])


def test_negative_steps_raise(step):
    """A negative number of steps is refused, and the context still runs."""
    field = mlx_field(0, (1, NY, NX))
    with pytest.raises(RuntimeError, match="n_steps"):
        native_run(step, field, run_params(-1, after=(1.0,)))
    native_run(step, field, run_params(0, after=(1.0,)))


def test_an_encode_without_a_command_buffer_is_refused(step):
    """The context holds no command buffer, fence or field: null ones are refused."""
    lib = metal_step._library()
    params = run_params(1, after=(0.0,))
    handle = ctypes.c_void_p(step.handle)
    assert lib.nlse_metal_encode(handle, ctypes.byref(params), None, None, None) == 1
    error = lib.nlse_metal_last_error(step.handle).decode()
    assert error == "the command buffer or the fence is null"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"n_linear": 0}, "n_linear"),
        ({"n_linear": 4}, "n_linear"),
        ({"potential": 3}, "potential kind"),
        ({"potential": PotentialKind.REAL}, "potential map, which is not bound"),
        ({"propagator": 3}, "propagator kind"),
        ({"propagator": PROPAGATOR_AXES}, "RK4's alone"),
        ({"propagator": PROPAGATOR_GRID}, "never requested"),
        ({"open": float("inf")}, "not finite"),
        ({"close": float("nan")}, "not finite"),
        ({"method": 2}, "method must be 0 or 1"),
        ({"method": METHOD_RK4}, "RK4 takes the GRID or the AXES propagator"),
        (
            {"method": METHOD_RK4, "propagator": PROPAGATOR_AXES},
            "context of fused columns",
        ),
    ],
    ids=lambda x: str(x),
)
def test_a_refused_program_raises_and_runs_nothing(step, change, match):
    """Each clause nlse_metal_prepare checks: refused, the field untouched."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    separable(step, 1, 1)
    step.members()[:, 1] = NL_G
    params = run_params(CHUNKED_STEPS, after=(1.0,))
    for name, value in change.items():
        setattr(params, name, value)
    with pytest.raises(RuntimeError, match=match):
        native_run(step, bound, params)
    np.testing.assert_array_equal(np.array(bound)[0], field)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"chi": 2}, "chi must be 0 or 1"),
        ({"method": METHOD_RK4, "propagator": PROPAGATOR_GRID}, "members alone"),
        ({"nonlocal_response": 1}, "members alone"),
        ({"chi_points": 0}, "1 or the batch of them"),
        ({"chi_tables": BATCH}, "1 or the batch of them"),
        ({"chi_offset": float("inf")}, "must be finite"),
        ({"chi_step": float("nan")}, "must be finite"),
        ({"chi_step": 0.0}, "the step > 0"),
    ],
    ids=lambda x: str(x),
)
def test_a_refused_chi_run_raises_and_runs_nothing(step, change, match):
    """Each chi clause nlse_metal_prepare checks: refused, the field untouched."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    separable(step, 1, 1)
    step.grid()[...] = 1
    step.response()[...] = 1  # requested, so that a non-local run passes to chi's
    params = run_params(1, after=(1.0,))
    params.chi, params.chi_points, params.chi_tables = 1, CHI_POINTS, 1
    params.chi_offset, params.chi_step = 0.0, 1.0
    for name, value in change.items():
        setattr(params, name, value)
    tables = params.chi_tables
    chi = [
        mx.zeros((tables * params.chi_points,), dtype=mx.complex64),
        mx.zeros((tables,), dtype=mx.complex64),
        mx.zeros((1,), dtype=mx.float32),
    ]
    with pytest.raises(RuntimeError, match=match):
        native_run(step, bound, params, chi if params.chi == 1 else ())
    np.testing.assert_array_equal(np.array(bound)[0], field)


def test_a_member_not_finite_is_refused(step):
    """A member's parameter NaN is refused before anything runs."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    separable(step, 1, 1)
    step.members()[0, 1] = np.nan
    with pytest.raises(RuntimeError, match="member's parameter is not finite"):
        native_run(step, bound, run_params(CHUNKED_STEPS, after=(1.0,)))
    np.testing.assert_array_equal(np.array(bound)[0], field)


def test_a_field_view_past_its_buffers_start_keeps_its_values():
    """A run of no step returns a view of the second of two fields as it is."""
    fields = random_fields((2, VIEW_SIDE, VIEW_SIDE))
    view = mlx_field(fields, fields.shape)[1:2]
    step = MetalStep((VIEW_SIDE, VIEW_SIDE), batch=1)
    try:
        step.members()
        out = native_run(step, view, run_params(0, after=(0.0,)))
        np.testing.assert_array_equal(np.array(out)[0], fields[1])
    finally:
        step.close()


def test_a_map_view_past_its_buffers_start_is_refused():
    """A potential map viewed past its buffer's start is refused, the field untouched."""
    shape = (VIEW_SIDE, VIEW_SIDE)
    field = random_fields((1, *shape))
    bound = mlx_field(field, field.shape)
    maps = mx.zeros((2, *shape), dtype=mx.float32)
    mx.eval(maps)
    view = maps[1:2].reshape(*shape)
    step = MetalStep(shape, batch=1)
    try:
        step.members()
        params = run_params(0, after=(0.0,), potential=PotentialKind.REAL)
        match = "a map starts 1024 bytes into its buffer"
        with pytest.raises(RuntimeError, match=match):
            native_run(step, bound, params, maps=[(MAP_POTENTIAL, view)])
        np.testing.assert_array_equal(np.array(bound), field)
    finally:
        step.close()


@pytest.mark.parametrize("accessor", ["rows", "columns", "offsets", "grid"])
@pytest.mark.parametrize("j", [-1, 3])
def test_a_sub_step_out_of_range_raises(step, accessor, j):
    """Sub-steps are 0 to 2: anything else is refused with the reason."""
    with pytest.raises(RuntimeError, match="out of 0 to 2"):
        getattr(step, accessor)(j)


# id: (potential kind, maps as (kind, grids, dtype), error, match).
MAP_REFUSALS = {
    "unread": (
        PotentialKind.NONE,
        [(MAP_POTENTIAL, 1, mx.float32)],
        RuntimeError,
        "potential map is bound, but the run reads none",
    ),
    "second unread": (
        PotentialKind.REAL,
        [(MAP_POTENTIAL, 1, mx.float32), (MAP_POTENTIAL2, 1, mx.float32)],
        RuntimeError,
        "second potential map is bound, but the run reads none",
    ),
    "count": (
        PotentialKind.REAL,
        [(MAP_POTENTIAL, BATCH + 1, mx.float32)],
        RuntimeError,
        f"not 1 or {BATCH} grids",
    ),
    "type": (
        PotentialKind.REAL,
        [(MAP_POTENTIAL, 1, mx.complex64)],
        ValueError,
        "not of the type the run reads",
    ),
    "twice": (
        PotentialKind.REAL,
        [(MAP_POTENTIAL, 1, mx.float32)] * 2,
        ValueError,
        "bound twice",
    ),
    "kind": (PotentialKind.REAL, [(MAP_KINDS, 1, mx.float32)], ValueError, "map kind"),
    "medium unread": (
        PotentialKind.NONE,
        [(MAP_G12, 1, mx.float32)],
        RuntimeError,
        "g12 map is bound, but the run reads none",
    ),
    "medium count": (
        PotentialKind.NONE,
        [(MAP_ALPHA, BATCH + 1, mx.float32)],
        RuntimeError,
        f"not 1 or {BATCH} grids",
    ),
    "medium type": (
        PotentialKind.NONE,
        [(MAP_G, 1, mx.complex64)],
        ValueError,
        "not of the type the run reads",
    ),
}


@pytest.mark.parametrize("form", list(MAP_REFUSALS))
def test_a_map_that_does_not_fit_the_run_is_refused(form):
    """A map unread, of other than 1 grid or one a member, of another type, twice or of no kind."""
    potential, maps, error, match = MAP_REFUSALS[form]
    fields = random_fields((BATCH, NY, NX))
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        bound = mlx_field(fields, (BATCH, NY, NX))
        step.members()
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=potential)
        arrays = [(k, mx.zeros((n, NY, NX), t)) for k, n, t in maps]
        with pytest.raises(error, match=match):
            native_run(step, bound, params, maps=arrays)
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


def test_the_context_counts_the_buffers_it_made(step):
    """The increment, a field's size, at create; then a pair's factors and the grid."""
    first = step.context_bytes()
    assert NY * NX * 8 <= first < 2 * NY * NX * 8
    step.rows()
    step.columns()
    step.offsets()
    step.grid()
    factors = 2 * (NY + 2 * NX) * 8  # a set for each component of a coupled pair
    assert step.context_bytes() == first + factors + NY * NX * 8


def raising_eval(*arrays):
    """``mx.eval`` raising as MLX does for a failed command buffer."""
    raise RuntimeError(MLX_FAILURE)


def test_a_context_whose_pending_run_raises_warns_and_is_freed(monkeypatch):
    """Its finalizer must not raise: MLX's error is a warning, and the context goes."""
    step = MetalStep((NY, NX))
    step.pending = mlx_field(1, (NY, NX))
    monkeypatch.setattr(mx, "eval", raising_eval)
    with pytest.warns(RuntimeWarning, match=re.escape(MLX_FAILURE)):
        step.close()
    assert not step._finalizer.alive


def test_the_context_counts_the_field_it_keeps_pending(step):
    """The last run's output lives as long as the context: it is counted."""
    first = step.context_bytes()
    step.pending = mlx_field(1, (NY, NX))
    assert step.context_bytes() == first + NY * NX * 8


@pytest.mark.parametrize(
    "propagator", [PROPAGATOR_SEPARABLE, PROPAGATOR_GRID], ids=["separable", "grid"]
)
def test_a_batched_step_moves_every_member(propagator):
    """Each member's plane wave is multiplied by its own bin's propagator."""
    y, x = np.mgrid[0:NY, 0:NX]
    bins = [(KY + m, KX + 2 * m) for m in range(BATCH)]
    waves = np.stack(
        [np.exp(2j * np.pi * (ky * y / NY + kx * x / NX)) for ky, kx in bins]
    )
    rng = np.random.default_rng(9)
    rows = np.exp(2j * np.pi * rng.random(NY))
    columns = np.exp(2j * np.pi * rng.random(NX))
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        if propagator == PROPAGATOR_GRID:
            step.grid()[...] = (rows[:, None] * columns[None, :] - 1) / (NY * NX)
        else:
            separable(step, rows, columns)
        out = run_on(step, waves, run_params(1, after=(0.0,), propagator=propagator))
        for m, (ky, kx) in enumerate(bins):
            expected = waves[m] * rows[ky] * columns[kx]
            assert relative_error(out[m], expected) <= PLANE_WAVE_TOL
    finally:
        step.close()


def test_a_shared_potential_reaches_every_member():
    """One potential multiplies every member's field by its phase."""
    fields = np.stack([random_field(m) for m in range(BATCH)])
    potential = np.random.default_rng(1).random((NY, NX), dtype=np.float32)
    expected = fields.astype(np.complex128) * np.exp(
        1j * NL_DZ * potential.astype(np.float64)
    )
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        params = run_params(
            0, after=(0.0,), open_dz=NL_DZ, potential=PotentialKind.REAL
        )
        out = run_on(step, fields, params, potential_maps(potential))
        for m in range(BATCH):
            assert relative_error(out[m], expected[m]) <= NL_TOL
    finally:
        step.close()


def test_each_member_reads_its_own_parameters():
    """Each member's alpha, g and inv_isat are its own, from the members buffer."""
    w = np.arange(1, BATCH + 1) / BATCH
    alphas = LOSS_ALPHA * np.arange(BATCH)  # member 0 lossless
    fields = np.stack([random_field(m) for m in range(BATCH)])
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        step.members()[...] = np.stack([alphas, NL_G * w, NL_INV_ISAT * w], axis=1)
        out = run_on(step, fields, run_params(0, after=(0.0,), open_dz=NL_DZ))
        for m in range(BATCH):
            expected = nonlinear_reference(
                fields[m],
                NL_DZ,
                alpha=alphas[m],
                g=NL_G * w[m],
                inv_isat=NL_INV_ISAT * w[m],
            )
            assert relative_error(out[m], expected) <= NL_TOL
    finally:
        step.close()


@pytest.mark.parametrize("method", ["split", "RK4"])
def test_each_point_reads_its_own_medium(method):
    """One alpha grid for every member, a g grid each, inv_isat each member's row."""
    rng = np.random.default_rng(5)
    fields = np.stack([random_field(m) for m in range(BATCH)])
    alpha = LOSS_ALPHA * rng.random((NY, NX), dtype=np.float32)
    g = NL_G * rng.random((BATCH, NY, NX), dtype=np.float32)
    inv_isat = NL_INV_ISAT * np.arange(1, BATCH + 1)
    maps = [(MAP_ALPHA, mx.array(alpha)), (MAP_G, mx.array(g))]
    d = dispersion((NY, NX))
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        # stand-ins of 1 the maps override: a member's alpha or g read would show
        step.members()[...] = np.stack([np.ones(BATCH), np.ones(BATCH), inv_isat], 1)
        if method == "RK4":
            step.grid()[...] = d
            params = rk4_params(RK4_STEPS, RK4_DZ, 1 / (NY * NX), PotentialKind.NONE, 0)
            tol = RK4_TOL
        else:
            params = run_params(0, after=(0.0,), open_dz=NL_DZ)
            tol = NL_TOL
        out = run_on(step, fields, params, maps)
        for m in range(BATCH):
            if method == "RK4":
                slope = functools.partial(
                    rk4_rhs,
                    d=d,
                    v=0,
                    alpha=alpha,
                    g=g[m],
                    inv_isat=inv_isat[m],
                    response=None,
                )
                expected = rk4_steps(fields[m], slope)
            else:
                expected = nonlinear_reference(
                    fields[m], NL_DZ, alpha=alpha, g=g[m], inv_isat=inv_isat[m]
                )
            assert relative_error(out[m], expected) <= tol
    finally:
        step.close()


def test_each_member_reads_its_own_inverse_isat_map():
    """An inv_isat grid each member; alpha and g each member's row."""
    rng = np.random.default_rng(6)
    fields = np.stack([random_field(m) for m in range(BATCH)])
    inv_isat = NL_INV_ISAT * rng.random((BATCH, NY, NX), dtype=np.float32)
    alphas = LOSS_ALPHA * np.arange(BATCH)  # member 0 lossless
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        # a stand-in of 0 the map overrides: a row read would not saturate
        rows = [alphas, np.full(BATCH, NL_G), np.zeros(BATCH)]
        step.members()[...] = np.stack(rows, axis=1)
        params = run_params(0, after=(0.0,), open_dz=NL_DZ)
        out = run_on(step, fields, params, [(MAP_INV_ISAT, mx.array(inv_isat))])
        for m in range(BATCH):
            expected = nonlinear_reference(
                fields[m], NL_DZ, alpha=alphas[m], g=NL_G, inv_isat=inv_isat[m]
            )
            assert relative_error(out[m], expected) <= NL_TOL
    finally:
        step.close()


def test_a_potential_per_member_reaches_its_member():
    """Each member's own potential grid multiplies its field by its phase."""
    fields = np.stack([random_field(m) for m in range(BATCH)])
    potentials = np.random.default_rng(1).random((BATCH, NY, NX), dtype=np.float32)
    expected = fields.astype(np.complex128) * np.exp(
        1j * NL_DZ * potentials.astype(np.float64)
    )
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        first = step.context_bytes()
        params = run_params(
            0, after=(0.0,), open_dz=NL_DZ, potential=PotentialKind.REAL
        )
        out = run_on(step, fields, params, potential_maps(potentials))
        assert step.context_bytes() == first  # read from its own array
        for m in range(BATCH):
            assert relative_error(out[m], expected[m]) <= NL_TOL
    finally:
        step.close()


def test_a_batched_context_holds_one_grid_for_every_member():
    """The context's buffers grow by one grid, not one per member, past its increment."""
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        first = step.context_bytes()
        # the increment, one field a member, and the plans' small buffers
        assert BATCH * NY * NX * 8 <= first < (BATCH + 1) * NY * NX * 8
        step.grid()
        assert step.context_bytes() == first + NY * NX * 8
    finally:
        step.close()


@pytest.mark.parametrize(
    ("grid", "coalesced_bytes", "match"),
    [((0, 8), 0, "at least 1 x 1"), ((8, 8), -1, "coalesced_bytes must be >= 0")],
)
def test_a_bad_context_request_raises(grid, coalesced_bytes, match):
    """``nlse_metal_create`` refuses, with the reason, and makes nothing."""
    with pytest.raises(RuntimeError, match=match):
        MetalStep(grid, coalesced_bytes)


@pytest.mark.parametrize(
    ("grid", "columns", "match"),
    [
        ((48, 64), 1, "a fused step takes a plane of powers of two"),
        ((64, 16), 1, "a fused step takes a plane of powers of two"),
        ((8192, 64), 1, "a fused step takes a plane of powers of two"),
        ((32, 32, 32), 1, "a fused step takes a plane of powers of two"),
        ((64, 64), 3, "fused_columns must be 0 or a power of two"),
        ((64, 64), -1, "fused_columns must be 0 or a power of two"),
        ((2048, 64), 8, "fused_columns must be 0 or a power of two"),
        ((64, 32), 64, "fused_columns must be 0 or a power of two"),
    ],
    ids=["48", "16", "8192", "volume", "three", "negative", "memory", "past nx"],
)
def test_a_fused_context_off_its_lengths_is_refused(grid, columns, match):
    """Catches a line past the threadgroup memory, or columns left over a group."""
    with pytest.raises(RuntimeError, match=match):
        MetalStep(grid, fused_columns=columns)


@pytest.mark.parametrize(
    "per_call", [1, CHUNKED_STEPS], ids=["a step a call", "one call"]
)
def test_a_run_cut_into_calls_steps_as_whole(step, per_call):
    """Unmerged Strang over the boundaries: each splits a pass into two."""
    rng = np.random.default_rng(2)
    rows = np.exp(2j * np.pi * rng.random(NY))
    columns = np.exp(2j * np.pi * rng.random(NX))
    field = random_field()
    expected = field.astype(np.complex128)
    for _ in range(CHUNKED_STEPS):
        expected = nonlinear_reference(expected, NL_DZ / 2)
        spectrum = np.fft.fft2(expected) * (rows[:, None] * columns[None, :])
        expected = nonlinear_reference(np.fft.ifft2(spectrum), NL_DZ / 2)
    separable(step, rows, columns)
    halves = (NL_DZ / 2,)
    step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
    params = run_params(CHUNKED_STEPS, after=halves, before=halves)
    out = run_in_calls(step, field, params, per_call)
    applications = 2 * CHUNKED_STEPS
    bound = applications * NL_TOL + CHUNKED_STEPS * ROUND_TRIP_TOL
    assert relative_error(out, expected) <= bound


# A line, a 1 x LINE_NX context, and a volume of unequal axes, so that
# swapping two shows: VkFFT transforms the axes longer than 1.
LINE_NX = 256
VOLUME = (8, 16, 12)


def random_fields(shape: tuple, seed: int = 0) -> np.ndarray:
    """Return seeded complex64 fields of standard normal parts, of ``shape``."""
    parts = np.random.default_rng(seed).standard_normal((2, *shape))
    return (parts[0] + 1j * parts[1]).astype(np.complex64)


@pytest.mark.parametrize(
    "propagator", [PROPAGATOR_SEPARABLE, PROPAGATOR_GRID], ids=["separable", "grid"]
)
@pytest.mark.parametrize("shape", [(1, LINE_NX), VOLUME], ids=["line", "volume"])
def test_a_line_and_a_volume_step_as_numpy_does(shape, propagator):
    """One linear step of every member: numpy's fftn, times the propagator, back."""
    ny, nx, nz = (*shape, 1)[:3]
    fields = random_fields((BATCH, *shape))
    rng = np.random.default_rng(4)
    rows = np.exp(2j * np.pi * rng.random(ny))
    columns = np.exp(2j * np.pi * rng.random(shape[1:]))
    factor = rows.reshape(ny, *(1,) * (len(shape) - 1)) * columns
    axes = tuple(range(-len(shape), 0))
    expected = np.fft.ifftn(np.fft.fftn(fields, axes=axes) * factor, axes=axes)
    step = MetalStep((ny, nx) if nz == 1 else (ny, nx, nz), batch=BATCH)
    try:
        if propagator == PROPAGATOR_GRID:
            step.grid()[...] = (factor - 1) / factor.size
        else:
            separable(step, rows, columns)
        params = run_params(1, after=(0.0,), propagator=propagator)
        out = run_on(step, fields, params)
        assert out.shape == (BATCH, *shape)
        for m in range(BATCH):
            assert relative_error(out[m], expected[m]) <= PLANE_WAVE_TOL
    finally:
        step.close()


def test_each_member_of_a_volume_reads_its_own_potential_and_parameters():
    """The nonlinear pass indexes a volume's members as a plane's."""
    fields = random_fields((BATCH, *VOLUME))
    potentials = np.random.default_rng(1).random((BATCH, *VOLUME), dtype=np.float32)
    w = np.arange(1, BATCH + 1) / BATCH
    step = MetalStep(VOLUME, batch=BATCH)
    try:
        step.members()[...] = np.stack([0 * w, NL_G * w, NL_INV_ISAT * w], axis=1)
        params = run_params(
            0, after=(0.0,), open_dz=NL_DZ, potential=PotentialKind.REAL
        )
        out = run_on(step, fields, params, potential_maps(potentials))
        for m in range(BATCH):
            expected = nonlinear_reference(
                fields[m],
                NL_DZ,
                potentials[m].astype(np.float64),
                g=NL_G * w[m],
                inv_isat=NL_INV_ISAT * w[m],
            )
            assert relative_error(out[m], expected) <= NL_TOL
    finally:
        step.close()


def test_a_volume_context_holds_one_volume_a_grid():
    """A volume's propagator is one volume of complex64."""
    step = MetalStep(VOLUME)
    try:
        first = step.context_bytes()
        step.grid()
        assert step.context_bytes() == first + math.prod(VOLUME) * 8
    finally:
        step.close()


def test_a_volume_without_a_third_axis_is_refused():
    """``nz < 1`` is refused with the grid's three lengths, and makes nothing."""
    with pytest.raises(RuntimeError, match="at least 1 x 1 x 1"):
        MetalStep((8, 8, 0))


def response_on(shape: tuple) -> np.ndarray:
    """Return the real, even response on the bins of every axis of ``shape``."""
    k_squared = sum(
        np.meshgrid(
            *[(2 * np.pi * np.fft.fftfreq(n)) ** 2 for n in shape], indexing="ij"
        )
    )
    return 1 / (1 + NONLOCAL_CELLS**2 * k_squared)


def fill_response(step, grid: tuple = (NY, NX)) -> np.ndarray:
    """Fill the context's response as ``response_shape`` lays it; return it whole.

    A volume's is constant along t, its (y, x) plane's.
    """
    if len(grid) == 3:
        response = np.broadcast_to(response_on(grid[:2])[..., None], grid)
    else:
        response = response_on(grid)
    rows, cols, points = step.response_shape()
    step.response()[...] = response[..., :cols].reshape(rows, cols) / points
    return response


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((NY, NX), (NY, NX // 2 + 1, NY * NX)),
        ((NY, NX + 1), (NY, (NX + 1) // 2 + 1, NY * (NX + 1))),
        ((1, LINE_NX), (1, LINE_NX // 2 + 1, LINE_NX)),
        (VOLUME, (VOLUME[0] * VOLUME[1], 1, VOLUME[0] * VOLUME[1])),
    ],
    ids=["plane", "odd plane", "line", "volume"],
)
def test_the_response_is_a_half_spectrum_or_a_volumes_plane(shape, expected):
    """A line's or a plane's half spectrum over its grid; a volume's (y, x) plane."""
    step = MetalStep(shape)
    try:
        assert step.response_shape() == expected
        assert step.response().shape == expected[:2]
    finally:
        step.close()


def smoothed(field: np.ndarray, response: np.ndarray) -> np.ndarray:
    """Return ``|field|^2`` convolved with the response, in float64."""
    intensity = np.abs(field.astype(np.complex128)) ** 2
    return np.fft.ifftn(np.fft.fftn(intensity) * response).real


def test_a_nonlocal_pass_turns_a_modulation_by_its_smoothed_intensity(step):
    """sqrt(1 + e cos qx) turns by g dz (1 + e R(q) cos qx), unsaturated."""
    x = np.arange(NX)[None, :]
    intensity = 1 + NONLOCAL_DEPTH * np.cos(2 * np.pi * KX * x / NX)
    field = np.broadcast_to(np.sqrt(intensity), (NY, NX)).astype(np.complex64)
    fill_response(step)
    params = nonlinear_only(step, NL_DZ)
    step.members()[:, 2] = 0.0
    params.nonlocal_response = 1
    got = run_on(step, field, params)
    response = 1 / (1 + (2 * np.pi * NONLOCAL_CELLS * KX / NX) ** 2)
    smooth = 1 + NONLOCAL_DEPTH * response * np.cos(2 * np.pi * KX * x / NX)
    expected = field * np.exp(1j * NL_DZ * NL_G * smooth)
    assert relative_error(got[0], expected) <= NONLOCAL_TOL


@pytest.mark.parametrize("alpha", [0.0, LOSS_ALPHA], ids=["lossless", "loss"])
@pytest.mark.parametrize(
    "shape", [(NY, NX), (1, LINE_NX), VOLUME], ids=["plane", "line", "volume"]
)
def test_each_member_smooths_its_own_intensity(shape, alpha):
    """One response for every member, each its own field and parameters."""
    grid = shape[1:] if shape[0] == 1 else shape  # a line's member is (LINE_NX,)
    fields = random_fields((BATCH, *shape))
    gs = NL_G * (1 + np.arange(BATCH))
    step = MetalStep(shape, batch=BATCH)
    try:
        response = fill_response(step, grid)
        step.members()[...] = np.stack(
            [np.full(BATCH, alpha), gs, np.full(BATCH, NL_INV_ISAT)], 1
        )
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, nonlocal_response=1)
        stepped = run_on(step, fields, params)
        for m in range(BATCH):
            field = fields[m].reshape(grid)
            expected = nonlinear_reference(
                field, NL_DZ, alpha=alpha, g=gs[m], intensity=smoothed(field, response)
            )
            got = stepped[m].reshape(grid)
            assert relative_error(got, expected) <= NONLOCAL_TOL
    finally:
        step.close()


def test_two_nonlocal_applications_each_smooth_the_field_they_read(step):
    """A pass of two lengths smooths before each: the loss changes |A|^2 between."""
    field = random_field()
    response = fill_response(step)
    step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
    # Strang's halves meet between two steps: after (dz/2) then before (dz/2).
    params = run_params(
        0, after=(0.0,), open_dz=NL_DZ, close_dz=NL_DZ, nonlocal_response=1
    )
    got = run_on(step, field, params)
    expected = field
    for _ in range(2):
        expected = nonlinear_reference(
            expected, NL_DZ, alpha=LOSS_ALPHA, intensity=smoothed(expected, response)
        )
    assert relative_error(got[0], expected) <= 2 * NONLOCAL_TOL


@pytest.mark.parametrize(
    ("value", "match"),
    [(2, "nonlocal_response must be 0 or 1"), (1, "never requested")],
)
def test_a_refused_nonlocal_program_raises_and_runs_nothing(step, value, match):
    """A kind out of range, or a response never requested: refused, field untouched."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    params = nonlinear_only(step, NL_DZ)
    params.nonlocal_response = value
    with pytest.raises(RuntimeError, match=match):
        native_run(step, bound, params)
    np.testing.assert_array_equal(np.array(bound)[0], field)


def test_the_context_counts_the_nonlocal_buffers(step):
    """The response once requested, then the padded intensity once run.

    VkFFT's in-place R2C on this grid takes no scratch (measured).
    """
    first = step.context_bytes()
    fill_response(step)
    response = NY * (NX // 2 + 1) * np.dtype(np.float32).itemsize
    assert step.context_bytes() == first + response
    params = nonlinear_only(step, NL_DZ)
    params.nonlocal_response = 1
    run_on(step, 0, params)
    # the padded rows hold the half spectrum, NX // 2 + 1 complex64 a row
    smoothed = NY * (NX // 2 + 1) * np.dtype(np.complex64).itemsize
    assert step.context_bytes() == first + response + smoothed


def test_a_volume_of_odd_nz_has_no_response():
    """A volume smooths t pairs: an odd nz is refused with its length."""
    step = MetalStep((8, 8, 7))
    try:
        with pytest.raises(RuntimeError, match="even nz, got 7"):
            step.response()
    finally:
        step.close()


def dispersion(grid: tuple) -> np.ndarray:
    """Return ``-i RK4_D_MAX K^2 / max K^2`` on the grid's bins: an RK4 operator."""
    k_squared = sum(np.meshgrid(*[np.fft.fftfreq(n) ** 2 for n in grid], indexing="ij"))
    return -1j * RK4_D_MAX * k_squared / k_squared.max()


def rk4_rhs(a, d, v, alpha, g, inv_isat, response) -> np.ndarray:
    """Return the slope L(a) + N(a) of kernels.metal's rk4_stage, in complex128.

    ``response`` None reads ``|a|^2``, else its smoothing.
    """
    linear = np.fft.ifftn(np.fft.fftn(a) * d)
    intensity = np.abs(a) ** 2 if response is None else smoothed(a, response)
    sat = 1 / (1 + inv_isat * intensity)
    return linear + (1j * g * intensity * sat - alpha * sat + 1j * v) * a


def rk4_reference(field, d, v, alpha, g, response=None) -> np.ndarray:
    """Return RK4_STEPS classic RK4 steps of RK4_DZ from field, in complex128."""
    slope = functools.partial(
        rk4_rhs, d=d, v=v, alpha=alpha, g=g, inv_isat=NL_INV_ISAT, response=response
    )
    return rk4_steps(field, slope)


def rk4_steps(field, slope) -> np.ndarray:
    """Return RK4_STEPS classic RK4 steps of RK4_DZ from field by slope, in complex128."""
    a = field.astype(np.complex128)
    h = RK4_DZ
    for _ in range(RK4_STEPS):
        k1 = slope(a)
        k2 = slope(a + h / RK4_MIDPOINT * k1)
        k3 = slope(a + h / RK4_MIDPOINT * k2)
        k4 = slope(a + h * k3)
        a = a + h / RK4_WEIGHT_SUM * (k1 + RK4_MIDDLE_WEIGHT * (k2 + k3) + k4)
    return a


@pytest.mark.parametrize("form", list(RK4_FORMS))
@pytest.mark.parametrize(
    "shape", [(NY, NX), (1, LINE_NX), VOLUME], ids=["plane", "line", "volume"]
)
def test_an_rk4_run_matches_numpy(shape, form):
    """Each member's RK4 steps: its own g, its potential or the shared one."""
    potential, alpha, nonlocal_response = RK4_FORMS[form]
    grid = shape[1:] if shape[0] == 1 else shape  # a line's member is (LINE_NX,)
    fields = random_fields((BATCH, *shape))
    gs = NL_G * (1 + np.arange(BATCH))
    rng = np.random.default_rng(6)
    d = dispersion(grid)
    step = MetalStep(shape, batch=BATCH)
    try:
        step.grid()[...] = d.reshape(shape)
        step.members()[...] = np.stack(
            [np.full(BATCH, alpha), gs, np.full(BATCH, NL_INV_ISAT)], 1
        )
        v = np.zeros((BATCH, *grid))
        maps = []
        if potential == PotentialKind.REAL:
            v = rng.random((BATCH, *grid)).astype(np.float32)
            maps = potential_maps(v.reshape(BATCH, *shape))
        elif potential == PotentialKind.COMPLEX:
            v = np.broadcast_to(rng.random(grid) * ABSORBING, v.shape).astype(
                np.complex64
            )
            maps = potential_maps(v[0].reshape(shape))
        response = fill_response(step, grid) if nonlocal_response else None
        params = rk4_params(
            RK4_STEPS, RK4_DZ, 1 / math.prod(grid), potential, nonlocal_response
        )
        stepped = run_on(step, fields, params, maps)
        for m in range(BATCH):
            field = fields[m].reshape(grid)
            expected = rk4_reference(field, d, v[m], alpha, gs[m], response)
            got = stepped[m].reshape(grid)
            assert relative_error(got, expected) <= RK4_TOL
    finally:
        step.close()


def test_the_context_counts_the_rk4_buffers_once(step):
    """The state, the stage's argument and the slopes' sum: 3 fields, made once."""
    step.grid()
    first = step.context_bytes()
    run_on(step, 0, rk4_params(RK4_STEPS, RK4_DZ))
    rk4 = 3 * NY * NX * np.dtype(np.complex64).itemsize
    assert step.context_bytes() == first + rk4
    run_on(step, 0, rk4_params(RK4_STEPS, RK4_DZ))
    assert step.context_bytes() == first + rk4


def test_only_an_rk4_run_reads_rk4_dz(step):
    """rk4_dz NaN: an RK4 run is refused, the field untouched; a split one runs."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    step.grid()[...] = 0
    params = rk4_params(RK4_STEPS, float("nan"))
    with pytest.raises(RuntimeError, match="not finite"):
        native_run(step, bound, params)
    np.testing.assert_array_equal(np.array(bound)[0], field)
    split = run_params(1, after=(0.0,), propagator=PROPAGATOR_GRID)
    split.rk4_dz = float("nan")
    assert relative_error(run_on(step, field, split)[0], field) <= ROUND_TRIP_TOL


@pytest.mark.parametrize("per_call", [1, RK4_STEPS], ids=["a step a call", "one call"])
def test_an_rk4_run_cut_into_calls_steps_as_whole(step, per_call):
    """Each call loads its state from the field the last one wrote."""
    field = random_field()
    d = dispersion((NY, NX))
    step.grid()[...] = d
    step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
    params = rk4_params(RK4_STEPS, RK4_DZ, 1 / (NY * NX))
    out = run_in_calls(step, field, params, per_call)
    expected = rk4_reference(field, d, 0.0, LOSS_ALPHA, NL_G)
    assert relative_error(out[0], expected) <= RK4_TOL


# A coupled context: COUPLED_PAIRS fields of two components, members (2q, 2q + 1).
# Each component's (alpha, g, inv_isat), each's cross g (_g12, then _g21), and each
# pair's omega / 2: theta = omega_half dz stays below pi / 2 a pass.
# A pair's members, its two components; the seed of its potentials.
PAIR = 2
COUPLED_SEED = 7
COUPLED_PAIRS = 2
COUPLED_MEMBERS = PAIR * COUPLED_PAIRS
COUPLED_G = (NL_G, 0.4)
COUPLED_GX = (0.25, 0.35)
COUPLED_INV_ISAT = (NL_INV_ISAT, 0.2)
COUPLED_OMEGA_HALF = (1.5, 3.0)
# The second component's dispersion, as a share of the first's (its k2 / k).
COUPLED_K_RATIO = 0.5
# Steps of a coupled split run: 2, so Strang's after and before meet in one pass.
COUPLED_STEPS = 2
# id: (potential kind, each component's potential grids, alpha, nonlocal_response):
# one grid a pair, or one read by every pair.
COUPLED_FORMS = {
    "local": (PotentialKind.NONE, (0, 0), 0.0, 0),
    "real V per member, loss": (
        PotentialKind.REAL,
        (COUPLED_PAIRS, COUPLED_PAIRS),
        LOSS_ALPHA,
        0,
    ),
    "complex V per component": (PotentialKind.COMPLEX, (1, 1), 0.0, 0),
    "non-local, complex V, loss": (
        PotentialKind.COMPLEX,
        (COUPLED_PAIRS, 1),
        LOSS_ALPHA,
        1,
    ),
}
# Relative error of a coupled split run: a pass's NL_TOL and a transform pair's
# PLANE_WAVE_TOL a sub-step, a non-local pass a smoothing's more.
COUPLED_SPLIT_TOL = 2 * COUPLED_STEPS * (NONLOCAL_TOL + PLANE_WAVE_TOL)


def rabi(a1: np.ndarray, a2: np.ndarray, theta: float) -> tuple:
    """Return the Rabi rotation by theta: ``a1 cos - i a2 sin`` and its mirror."""
    return (
        np.cos(theta) * a1 - 1j * np.sin(theta) * a2,
        np.cos(theta) * a2 - 1j * np.sin(theta) * a1,
    )


def coupled_saturation(i1: np.ndarray, i2: np.ndarray) -> np.ndarray:
    """Return the saturation of the pair's intensities."""
    return 1 / (1 + COUPLED_INV_ISAT[0] * i1 + COUPLED_INV_ISAT[1] * i2)


def coupled_interaction(a1, a2, dz, *, v, alpha, response) -> tuple:
    """Return one coupled interaction of dz, in complex128.

    The loss is solved by the midpoint rule: the intensities at dz / 2, an error of
    order u^3 with u = 2 alpha dz <= 2e-3 here, far below COUPLED_SPLIT_TOL.
    """
    i1, i2 = (
        np.abs(a) ** 2 if response is None else smoothed(a, response) for a in (a1, a2)
    )
    lost = np.exp(-alpha * coupled_saturation(i1, i2) * dz)
    i1, i2 = i1 * lost, i2 * lost
    sat = coupled_saturation(i1, i2)
    out = []
    for a, own, other, g, gx, vc in (
        (a1, i1, i2, COUPLED_G[0], COUPLED_GX[0], v[0]),
        (a2, i2, i1, COUPLED_G[1], COUPLED_GX[1], v[1]),
    ):
        rate = 1j * (g * own + gx * other) * sat - alpha * sat + 1j * vc
        out.append(a * np.exp(dz * rate))
    return tuple(out)


def coupled_split_reference(
    pair,
    d,
    v,
    profiles=None,
    rates=None,
    *,
    alpha,
    omega_half,
    before,
    after,
    response,
):
    """Return coupled split steps from pair, in complex128.

    Each step: a rotation and an interaction of before, the linear step,
    an interaction and a rotation of after. With ``profiles`` and ``rates``,
    len(rates) steps, each then adding sum_t rates[k][t] * profiles[t] to the
    odd member; else COUPLED_STEPS without a drive.
    """
    a1, a2 = (a.astype(np.complex128) for a in pair)
    for step_rates in [None] * COUPLED_STEPS if rates is None else rates:
        if before:
            a1, a2 = rabi(a1, a2, omega_half * before)
            a1, a2 = coupled_interaction(
                a1, a2, before, v=v, alpha=alpha, response=response
            )
        a1 = np.fft.ifftn(np.fft.fftn(a1) * d[0])
        a2 = np.fft.ifftn(np.fft.fftn(a2) * d[1])
        a1, a2 = coupled_interaction(a1, a2, after, v=v, alpha=alpha, response=response)
        a1, a2 = rabi(a1, a2, omega_half * after)
        if rates is not None:
            a2 = a2 + sum(step_rates[t] * profiles[t] for t in range(DRIVE_TERMS))
    return a1, a2


def coupled_step(form: str, fused_columns: int = 0) -> tuple:
    """Return a coupled plane context filled for form, its potentials and response.

    Returns:
        tuple: ``(step, v, response, maps)``, v of ``(COUPLED_MEMBERS, NY, NX)``,
            maps the run's potential maps.
    """
    potential, counts, alpha, nonlocal_response = COUPLED_FORMS[form]
    step = MetalStep((NY, NX), fused_columns=fused_columns, batch=COUPLED_MEMBERS)
    rows = np.tile(
        np.stack([np.full(PAIR, alpha), COUPLED_G, COUPLED_INV_ISAT], 1),
        (COUPLED_PAIRS, 1),
    )
    step.members()[...] = rows
    gx = np.tile(COUPLED_GX, COUPLED_PAIRS)
    step.coupling()[...] = np.stack([gx, np.repeat(COUPLED_OMEGA_HALF, PAIR)], 1)
    rng = np.random.default_rng(COUPLED_SEED)
    v = np.zeros((COUPLED_MEMBERS, NY, NX), np.complex128)
    grids = []
    if potential != PotentialKind.NONE:
        dtype = np.complex64 if potential == PotentialKind.COMPLEX else np.float32
        for c, count in enumerate(counts):
            grid = rng.random((count, NY, NX)) * (
                ABSORBING if potential == PotentialKind.COMPLEX else 1
            )
            grids.append(grid.astype(dtype))
            v[c::PAIR] = grids[-1]
    response = fill_response(step) if nonlocal_response else None
    return step, v, response, potential_maps(*grids)


@pytest.mark.parametrize("form", list(COUPLED_FORMS))
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize(
    ("propagator", "fused_columns"),
    [(PROPAGATOR_GRID, 0), (PROPAGATOR_SEPARABLE, 0), (PROPAGATOR_SEPARABLE, 4)],
    ids=["grid", "separable", "fused"],
)
def test_a_coupled_split_run_matches_numpy(form, splitting, propagator, fused_columns):
    """Each pair: its interaction, its rotation, each component's propagator."""
    potential, _, alpha, nonlocal_response = COUPLED_FORMS[form]
    d = dispersion((NY, NX))
    dz = RK4_DZ
    grids = (np.exp(dz * d), np.exp(COUPLED_K_RATIO * dz * d))
    shares = (0.5, 0.5) if splitting == Splitting.STRANG else (0.0, 1.0)
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    step, v, response, maps = coupled_step(form, fused_columns)
    try:
        if propagator == PROPAGATOR_GRID:
            step.grid()[...] = (grids[0] - 1) / (NY * NX)
            step.grid2()[...] = (grids[1] - 1) / (NY * NX)
        else:  # d is a term of y plus one of x, 0 at the origin
            for c, grid in enumerate(grids):
                rows, columns = grid[:, 0], grid[0]
                step.rows(component=c)[...] = (rows - 1) / (NY * NX)
                step.columns(component=c)[...] = columns
                step.offsets(component=c)[...] = (1 - 1 / columns) / (NY * NX)
        params = run_params(
            COUPLED_STEPS,
            after=(shares[1] * dz,),
            before=(shares[0] * dz,),
            potential=potential,
            propagator=propagator,
            nonlocal_response=nonlocal_response,
            coupled=1,
        )
        out = run_on(step, fields, params, maps)
        if fused_columns > 0:
            assert_fused(step, fields, params)
        for q in range(COUPLED_PAIRS):
            pair = slice(PAIR * q, PAIR * (q + 1))
            expected = coupled_split_reference(
                fields[pair],
                grids,
                v[pair],
                alpha=alpha,
                omega_half=COUPLED_OMEGA_HALF[q],
                before=shares[0] * dz,
                after=shares[1] * dz,
                response=response,
            )
            for c in range(PAIR):
                assert (
                    relative_error(out[PAIR * q + c], expected[c]) <= COUPLED_SPLIT_TOL
                )
    finally:
        step.close()


def coupled_rk4_rhs(a, d, v, *, alpha, omega_half, response) -> np.ndarray:
    """Return a pair's slope, kernels.metal's rk4_stage_coupled, in complex128.

    Each component c: L_c(a_c) + i (g_c I_c + g_x I_x) sat a_c - alpha sat a_c
    + i V_c a_c - i omega_half a_x, sat = 1 / (1 + I_1 inv_isat_1 + I_2 inv_isat_2),
    I the intensities, or their smoothings when response is not None.
    """
    i1, i2 = (np.abs(x) ** 2 if response is None else smoothed(x, response) for x in a)
    sat = 1 / (1 + COUPLED_INV_ISAT[0] * i1 + COUPLED_INV_ISAT[1] * i2)
    out = []
    for c, (own, other) in enumerate(((i1, i2), (i2, i1))):
        linear = np.fft.ifftn(np.fft.fftn(a[c]) * d[c])
        rate = (
            1j * (COUPLED_G[c] * own + COUPLED_GX[c] * other) * sat
            - alpha * sat
            + 1j * v[c]
        )
        out.append(linear + rate * a[c] - 1j * omega_half * a[1 - c])
    return np.stack(out)


def coupled_rk4_reference(pair, d, v, *, alpha, omega_half, response) -> np.ndarray:
    """Return RK4_STEPS coupled RK4 steps from pair, in complex128."""
    slope = functools.partial(
        coupled_rk4_rhs, d=d, v=v, alpha=alpha, omega_half=omega_half, response=response
    )
    return rk4_steps(pair, slope)


@pytest.mark.parametrize("form", list(COUPLED_FORMS))
def test_a_coupled_rk4_run_matches_numpy(form):
    """Each pair's RK4 steps: its interaction, its Rabi slope, each component's L."""
    potential, _, alpha, nonlocal_response = COUPLED_FORMS[form]
    d = dispersion((NY, NX))
    ds = (d, COUPLED_K_RATIO * d)
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    step, v, response, maps = coupled_step(form)
    try:
        step.grid()[...] = ds[0]
        step.grid2()[...] = ds[1]
        params = rk4_params(
            RK4_STEPS, RK4_DZ, 1 / (NY * NX), potential, nonlocal_response, coupled=1
        )
        out = run_on(step, fields, params, maps)
        for q in range(COUPLED_PAIRS):
            pair = slice(PAIR * q, PAIR * (q + 1))
            expected = coupled_rk4_reference(
                fields[pair],
                ds,
                v[pair],
                alpha=alpha,
                omega_half=COUPLED_OMEGA_HALF[q],
                response=response,
            )
            for c in range(PAIR):
                assert relative_error(out[PAIR * q + c], expected[c]) <= RK4_TOL
    finally:
        step.close()


@pytest.mark.parametrize("method", ["split", "rk4"])
def test_a_coupled_uniform_pair_rotates_by_omega_half_z(method):
    """Uniform components, no interaction, no dispersion: |a2|^2 = sin^2(omega z / 2)."""
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        step.coupling()[...] = (0.0, COUPLED_OMEGA_HALF[0])
        if method == "split":
            step.grid()[...] = step.grid2()[...] = 0
            params = run_params(
                RK4_STEPS, after=(RK4_DZ,), propagator=PROPAGATOR_GRID, coupled=1
            )
        else:  # zero operators: the Rabi slope alone
            step.grid()
            step.grid2()
            params = rk4_params(RK4_STEPS, RK4_DZ, coupled=1)
        out = run_on(step, np.array([1, 0]).reshape(PAIR, 1, 1), params)
        theta = COUPLED_OMEGA_HALF[0] * RK4_STEPS * RK4_DZ
        expected = np.stack(
            [np.full((NY, NX), np.cos(theta)), np.full((NY, NX), -1j * np.sin(theta))]
        )
        assert relative_error(out, expected) <= RK4_TOL
    finally:
        step.close()


@pytest.mark.parametrize(
    ("batch", "change", "match"),
    [
        (PAIR, {"coupled": 2}, "coupled must be 0 or 1"),
        (3, {}, "even batch, got 3"),
        (PAIR, {"potential": PotentialKind.REAL}, "second potential map, which is not"),
    ],
    ids=["kind", "odd batch", "no second potential"],
)
def test_a_refused_coupled_program_raises_and_runs_nothing(batch, change, match):
    """Each coupled clause nlse_metal_prepare checks: refused, the field untouched."""
    fields = random_fields((batch, NY, NX))
    step = MetalStep((NY, NX), batch=batch)
    try:
        bound = mlx_field(fields, (batch, NY, NX))
        step.grid()[...] = step.grid2()[...] = 0
        step.rows()
        step.columns()
        step.coupling()
        params = run_params(1, after=(0.1,), propagator=PROPAGATOR_GRID, coupled=1)
        for name, value in change.items():
            setattr(params, name, value)
        first = np.zeros((NY, NX), np.float32)
        maps = potential_maps(first) if "potential" in change else []
        with pytest.raises(RuntimeError, match=match):
            native_run(step, bound, params, maps=maps)
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


@pytest.mark.parametrize(
    ("unset", "match"),
    [
        ("coupling", "never requested \\(nlse_metal_coupling\\)"),
        ("grid2", "never requested"),
        ("nan", "coupling is not finite"),
    ],
)
def test_a_coupled_run_missing_its_buffers_is_refused(unset, match):
    """No coupling, no second grid, or a coupling NaN: refused, the field untouched."""
    fields = random_fields((PAIR, NY, NX))
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        bound = mlx_field(fields, (PAIR, NY, NX))
        step.grid()[...] = 0
        if unset != "grid2":
            step.grid2()[...] = 0
        if unset != "coupling":
            step.coupling()[0, 1] = np.nan if unset == "nan" else 1.0
        params = run_params(1, after=(0.1,), propagator=PROPAGATOR_GRID, coupled=1)
        with pytest.raises(RuntimeError, match=match):
            native_run(step, bound, params)
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


def test_a_coupled_run_reads_no_odd_member_omega_half():
    """A pair's omega_half is its even member's: a NaN in the odd one's runs as 0."""
    fields = random_fields((PAIR, NY, NX))
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        step.grid()[...] = step.grid2()[...] = 0
        step.coupling()[...] = (0.0, COUPLED_OMEGA_HALF[0])
        step.coupling()[1, 1] = 0.0
        params = run_params(1, after=(RK4_DZ,), propagator=PROPAGATOR_GRID, coupled=1)
        unread = run_on(step, fields, params)
        step.coupling()[1, 1] = np.nan
        np.testing.assert_array_equal(run_on(step, fields, params), unread)
    finally:
        step.close()


def test_a_single_field_run_ignores_the_coupling_and_reads_two_grids_as_its_batch():
    """A split run on a batch of 2: each member alone, a 2-grid potential map one each."""
    fields = random_fields((PAIR, NY, NX))
    potentials = np.random.default_rng(1).random((PAIR, NY, NX), dtype=np.float32)
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        step.coupling()[...] = np.nan  # not read
        params = run_params(
            0, after=(0.0,), open_dz=NL_DZ, potential=PotentialKind.REAL
        )
        out = run_on(step, fields, params, potential_maps(potentials))
        for m in range(PAIR):
            expected = fields[m] * np.exp(1j * NL_DZ * potentials[m].astype(np.float64))
            assert relative_error(out[m], expected) <= NL_TOL
    finally:
        step.close()


def test_a_single_field_run_refuses_a_pair_potential_on_a_wider_batch():
    """A split run reads 1 grid or the batch's: 2 grids on a batch of 4 is refused."""
    step = MetalStep((NY, NX), batch=COUPLED_MEMBERS)
    try:
        bound = mlx_field(0, (COUPLED_MEMBERS, NY, NX))
        params = run_params(
            0, after=(0.0,), open_dz=NL_DZ, potential=PotentialKind.REAL
        )
        maps = potential_maps(np.zeros((PAIR, NY, NX), np.float32))
        with pytest.raises(RuntimeError, match=f"not 1 or {COUPLED_MEMBERS} grids"):
            native_run(step, bound, params, maps=maps)
    finally:
        step.close()


def test_the_context_counts_the_coupled_buffers():
    """The second grid, and the coupling's batch x COUPLING_VALUES float32."""
    step = MetalStep((NY, NX), batch=COUPLED_MEMBERS)
    try:
        first = step.context_bytes()
        step.grid2()
        step.coupling()
        coupling = COUPLED_MEMBERS * COUPLING_VALUES * np.dtype(np.float32).itemsize
        assert step.context_bytes() == first + NY * NX * 8 + coupling
    finally:
        step.close()


# Driven run, max relative error vs numpy (M3 Max, Metal): local 2.6e-7 (Lie) and
# 3.2e-7 (Strang), non-local 2.4e-7 and 3.4e-7, shared or per pair; was 4.35e-7.
DRIVEN_SPLIT_TOL = 5e-6
# id: (COUPLED_FORMS key, drive grid sets: one read by every pair, or one a pair).
# Non-local Strang in one call puts a rotating-first application after the driven
# one (encode_nonlinear): the case where a drive added twice shows.
DRIVEN_FORMS = {
    "local, shared": ("local", 1),
    "local, per pair": ("local", COUPLED_PAIRS),
    "non-local, shared": ("non-local, complex V, loss", 1),
    "non-local, per pair": ("non-local, complex V, loss", COUPLED_PAIRS),
}


@pytest.mark.parametrize(
    "per_call", [1, COUPLED_STEPS], ids=["a step a call", "one call"]
)
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("driven", list(DRIVEN_FORMS))
def test_a_driven_coupled_run_matches_numpy(driven, splitting, per_call):
    """Each pair: its coupled split steps, then its drive on its odd member."""
    form, sets = DRIVEN_FORMS[driven]
    potential, _, alpha, nonlocal_response = COUPLED_FORMS[form]
    d = dispersion((NY, NX))
    dz = RK4_DZ
    grids = (np.exp(dz * d), np.exp(COUPLED_K_RATIO * dz * d))
    shares = (0.5, 0.5) if splitting == Splitting.STRANG else (0.0, 1.0)
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    rng = np.random.default_rng(DRIVE_SEED)
    shape = (sets, DRIVE_TERMS, NY, NX)
    profiles = rng.random(shape) + 1j * rng.random(shape)
    rates = (rng.random((COUPLED_STEPS, DRIVE_TERMS)) * (1 + 1j)).astype(np.complex64)
    step, v, response, maps = coupled_step(form)
    maps.append((MAP_DRIVE, mx.array(profiles.astype(np.complex64))))
    pair_profiles = np.broadcast_to(profiles, (COUPLED_PAIRS, *shape[1:]))
    try:
        step.grid()[...] = (grids[0] - 1) / (NY * NX)
        step.grid2()[...] = (grids[1] - 1) / (NY * NX)
        params = run_params(
            COUPLED_STEPS,
            after=(shares[1] * dz,),
            before=(shares[0] * dz,),
            potential=potential,
            propagator=PROPAGATOR_GRID,
            nonlocal_response=nonlocal_response,
            coupled=1,
        )
        params.drive = 1
        params.drive_rates = rates.ctypes.data
        out = run_in_calls(step, fields, params, per_call, maps)
        for q in range(COUPLED_PAIRS):
            pair = slice(PAIR * q, PAIR * (q + 1))
            expected = coupled_split_reference(
                fields[pair],
                grids,
                v[pair],
                pair_profiles[q],
                rates,
                alpha=alpha,
                omega_half=COUPLED_OMEGA_HALF[q],
                before=shares[0] * dz,
                after=shares[1] * dz,
                response=response,
            )
            for c in range(PAIR):
                assert (
                    relative_error(out[PAIR * q + c], expected[c]) <= DRIVEN_SPLIT_TOL
                )
    finally:
        step.close()


@pytest.mark.parametrize(
    ("change", "after", "bound_drive", "rate", "match"),
    [
        ({"drive": 2}, 0.1, True, 0.1, "drive must be 0 or 1, got 2"),
        ({"coupled": 0}, 0.1, True, 0.1, "a drive takes a coupled split run"),
        ({"method": METHOD_RK4}, 0.1, True, 0.1, "a drive takes a coupled split run"),
        ({}, 0.1, False, 0.1, "the run reads a drive map, which is not bound"),
        ({"drive_rates": None}, 0.1, True, 0.1, "the drive's rates are null"),
        ({}, 0.0, True, 0.1, "a drive follows a step's last after length, which is 0"),
        ({}, 0.1, True, np.nan, "a length or a parameter is not finite"),
    ],
    ids=["kind", "uncoupled", "rk4", "unbound", "null rates", "after 0", "nan"],
)
def test_a_refused_drive_raises_and_runs_nothing(
    change, after, bound_drive, rate, match
):
    """Each drive clause nlse_metal_prepare checks: refused, the field untouched."""
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    step, *_ = coupled_step("local")
    drive = mx.zeros((DRIVE_TERMS, NY, NX), mx.complex64)
    maps = [(MAP_DRIVE, drive)] if bound_drive else []
    try:
        bound = mlx_field(fields, (COUPLED_MEMBERS, NY, NX))
        step.grid()[...] = step.grid2()[...] = 0
        rates = np.full((COUPLED_STEPS, DRIVE_TERMS), rate, np.complex64)
        params = run_params(
            COUPLED_STEPS, after=(after,), propagator=PROPAGATOR_GRID, coupled=1
        )
        params.drive = 1
        params.drive_rates = rates.ctypes.data
        for name, value in change.items():
            setattr(params, name, value)
        with pytest.raises(RuntimeError, match=match):
            native_run(step, bound, params, maps=maps)
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


# A profiled run (nlse_metal_profile): its steps, and passes kept, past any run's here.
PROFILED_STEPS = 3
PROFILE_CAPACITY = 128
REST = metal_step.PASS_NAMES.index("rest")
# The stages of a classic RK4 step (step.cpp's RK4_STAGES).
RK4_STAGES = 4
# The pass benchmark's grid side, points: a lone plane that convolves.
PASSES_N = 64


def test_a_profiled_run_times_each_pass_and_steps_as_unprofiled(step):
    """A lone plane's Lie steps: the kernel fill, a convolution and a nonlinear pass a step."""
    field = random_field()
    rng = np.random.default_rng(19)
    separable(
        step, np.exp(2j * np.pi * rng.random(NY)), np.exp(2j * np.pi * rng.random(NX))
    )
    step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
    params = run_params(PROFILED_STEPS, after=(NL_DZ,), serial=metal_step.new_serial())
    seconds, kinds, profiled = step.profile(params, field, PROFILE_CAPACITY)
    names = [metal_step.PASS_NAMES[kind] for kind in kinds]
    assert names == ["rest", *["convolution", "nonlinear"] * PROFILED_STEPS, "rest"]
    assert np.all(seconds[1:-1] > 0)
    np.testing.assert_array_equal(profiled, run_on(step, field, params)[0])


def test_a_profiled_rk4_run_charges_each_stage_its_own_passes(step):
    """Catches a stage's kernel or smoothing timed with the next transform."""
    field = random_field()
    step.grid()[...] = dispersion((NY, NX))
    step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
    fill_response(step)
    params = rk4_params(RK4_STEPS, RK4_DZ, 1 / (NY * NX), PotentialKind.NONE, 1)
    seconds, kinds, profiled = step.profile(params, field, PROFILE_CAPACITY)
    names = [metal_step.PASS_NAMES[kind] for kind in kinds]
    stage = ["nonlinear", "forward", "propagator", "inverse", "nonlinear"]
    assert names == ["rest", *stage * RK4_STAGES * RK4_STEPS, "rest"]
    assert np.all(seconds[1:-1] > 0)
    np.testing.assert_array_equal(profiled, run_on(step, field, params)[0])


def test_a_failed_profiled_pass_raises_and_the_context_profiles_again(step):
    """A pass's failed command buffer is a DeviceError, not a refusal; the next profile runs."""
    field = random_field()
    separable(step, 1, 1)
    params = run_params(1, after=(0.0,), serial=metal_step.new_serial())
    with failing_passes(1), pytest.raises(DeviceError, match=INJECTED_PASS):
        step.profile(params, field, PROFILE_CAPACITY)
    _, _, profiled = step.profile(params, field, PROFILE_CAPACITY)
    np.testing.assert_array_equal(profiled, run_on(step, field, params)[0])


def test_a_profile_of_fewer_values_than_the_field_is_refused(step):
    """The library reads the context's field bytes: fewer is refused, not over-read."""
    refusal = r"libnlse_metal: (?!b').*the values hold"
    with pytest.raises(RuntimeError, match=refusal):
        step.profile(run_params(1, after=(0.0,)), np.zeros(NX), PROFILE_CAPACITY)


def test_the_transform_uploads_name_each_transform_once_made(step):
    """The field's transform made with the context, the convolution with its first kernel."""
    before = step.transform_uploads()
    separable(step, 1, 1)
    run_convolved(step, random_field(), run_params(1, after=(0.0,)))
    assert before == (ONE_UPLOAD_PLANE, [-1, -1, -1])
    assert step.transform_uploads() == (ONE_UPLOAD_PLANE, ONE_UPLOAD_PLANE)


def test_the_pass_benchmark_times_a_convolved_step(capsys):
    """benchmarks/metal_passes.py on a lone plane: each pass named and timed, one JSON line."""
    sizes = ["--sizes", str(PASSES_N), "--batches", "1"]
    pinned = ["--steps", str(PROFILED_STEPS), "--coalesced", str(MEMBER_COALESCED)]
    metal_passes.main([*sizes, *pinned, "--json"])
    result = json.loads(capsys.readouterr().out)
    assert set(result["passes"]) == {"convolution", "nonlinear"}
    assert all(low > 0 for low, _, _ in result["passes"].values())
    assert result["convolution_uploads"] == ONE_UPLOAD_PLANE


# Planes that take every length of the fused passes (fused_axis.metal) once along
# each axis, each y with the most columns a group exchanges whole, then the most
# of all, its exchange split.
FUSED_GRIDS = [
    (ny, 2**17 // ny, columns)
    for ny in (32, 64, 128, 256, 512, 1024, 2048, 4096)
    for columns in (4096 // ny, 8192 // ny)
]
# Relative error of a fused linear step against complex128, 7 times the largest
# measured over FUSED_GRIDS on an M3 Max, 6.8e-7 (VkFFT's passes: 5.8e-7).
FUSED_TOL = 5e-6
FUSED_COLUMNS = 4  # columns a group on the test grid
FUSED_STEPS = 3
FUSED_NORM_STEPS = 100
FUSED_NORM_PHASE = 0.37  # radians at wave number 1: every other turns by any angle
# Relative norm change a step (two passes) may leave. Expected -1.5e-7 at 512,
# -3.5e-8 at 1024 and -1.0e-7 at 2048 a side, from the passes' float32 arithmetic
# emulated in numpy, which gives the M3 Max's change to 2e-9 for the twiddles
# before these: -5.4e-7, -5.6e-7 and -4.9e-7 a step there, complex64.
FUSED_NORM_TOL = 2.2e-7
# id: (before, after, open, close), in units of NL_DZ: Lie, Strang merged and as
# its halves, two applications a line pass, and Yoshida's three sub-steps.
FUSED_SPLITTINGS = {
    "lie": ((), (1.0,), 0.0, 0.0),
    "strang": ((), (1.0,), 0.5, -0.5),
    "strang halves": ((0.5,), (0.5,), 0.0, 0.0),
    "yoshida": ((), (1.3, -0.8, 0.9), 0.4, -0.4),
    "yoshida halves": ((0.7, -0.4, 0.5), (0.6, -0.4, 0.4), 0.0, 0.0),
}
# id: (potential kind, alpha, grid medium, non-local response, inv_isat).
FUSED_FORMS = {
    "kerr": (PotentialKind.NONE, 0.0, False, 0, NL_INV_ISAT),
    "real V, loss": (PotentialKind.REAL, LOSS_ALPHA, False, 0, NL_INV_ISAT),
    "complex V": (PotentialKind.COMPLEX, 0.0, False, 0, NL_INV_ISAT),
    "frozen loss": (PotentialKind.NONE, FROZEN_U / NL_DZ, False, 0, NL_INV_ISAT),
    "grid medium, real V": (PotentialKind.REAL, LOSS_ALPHA, True, 0, NL_INV_ISAT),
    "non-local": (PotentialKind.NONE, 0.0, False, 1, NL_INV_ISAT),
    "non-local, loss": (PotentialKind.NONE, LOSS_ALPHA, False, 1, NL_INV_ISAT),
    "non-local, complex V": (PotentialKind.COMPLEX, 0.0, False, 1, NL_INV_ISAT),
    "non-local, grid medium, real V": (
        PotentialKind.REAL,
        LOSS_ALPHA,
        True,
        1,
        NL_INV_ISAT,
    ),
    "non-local, uniform loss": (PotentialKind.NONE, LOSS_ALPHA, False, 1, 0.0),
    "non-local, grid loss": (PotentialKind.NONE, FROZEN_U / NL_DZ, True, 1, 0.0),
}


# A non-local length's three passes, on lines and on columns: the steps alternate.
NONLOCAL_LINES = ["lines", "columns", "lines"]
NONLOCAL_COLUMNS = ["columns", "lines", "columns"]


def assert_fused(step, field, params) -> None:
    """Every pass of params' run is fused, but a local or coupled run's other lengths.

    Its potential is left out: a profile binds no map.
    """
    bare = metal_step.RunParams.from_buffer_copy(params)
    bare.potential = PotentialKind.NONE
    _, kinds, _ = step.profile(bare, field, PROFILE_CAPACITY)
    names = {metal_step.PASS_NAMES[kind] for kind in kinds}
    smooths_in_passes = params.nonlocal_response and not params.coupled
    others = {"rest"} if smooths_in_passes else {"nonlinear", "rest"}
    assert {"columns", "lines"} <= names <= {"columns", "lines"} | others


@pytest.mark.parametrize(("ny", "nx", "columns"), FUSED_GRIDS)
def test_a_fused_linear_step_matches_numpy_on_every_length(ny, nx, columns):
    """Catches a wrong butterfly, twiddle or member stride of any first radix."""
    field = member_fields((ny, nx), 2, 21)
    step = MetalStep((ny, nx), fused_columns=columns, batch=2)
    try:
        propagator = fill_factors(step, member_factors((ny, nx), 1, 21))
        expected = np.fft.ifft2(np.fft.fft2(field) * propagator)
        params = run_params(1, after=(0.0,))
        out = run_on(step, field, params)
        for member in range(2):
            assert relative_error(out[member], expected[member]) <= FUSED_TOL
        assert_fused(step, field, params)
    finally:
        step.close()


@pytest.mark.parametrize(("n", "columns"), [(512, 8), (1024, 4), (2048, 4)])
def test_a_fused_step_keeps_the_norm(n, columns):
    """Catches twiddles or butterflies whose moduli are short of 1, at every step alike."""
    rng = np.random.default_rng(27)
    field = np.exp(2j * np.pi * rng.random((n, n))).astype(np.complex64)
    waves = np.fft.fftfreq(n) * n
    factor = np.exp(-1j * FUSED_NORM_PHASE * waves**2)
    step = MetalStep((n, n), fused_columns=columns)
    try:
        fill_factors(step, [(factor, factor)])
        out = run_on(step, field, run_params(FUSED_NORM_STEPS, after=(0.0,)))
    finally:
        step.close()
    drift = np.sum(np.abs(out.astype(np.complex128)) ** 2) / n**2 - 1
    assert abs(drift) / FUSED_NORM_STEPS <= FUSED_NORM_TOL


def split_reference(field, propagators, params, turn) -> np.ndarray:
    """Return params' split steps in complex128: turn(a, dz) is a nonlinear length."""
    a = turn(field.astype(np.complex128), params.open)
    for _ in range(params.n_steps):
        for j, propagator in enumerate(propagators):
            a = np.fft.ifft2(np.fft.fft2(turn(a, params.before[j])) * propagator)
            a = turn(a, params.after[j])
    return turn(a, params.close)


def nonlinear_length(a, dz, *, response, **medium) -> np.ndarray:
    """nonlinear_reference, on the intensity smoothed by response where there is one."""
    intensity = None if response is None else smoothed(a, response)
    return nonlinear_reference(a, dz, intensity=intensity, **medium)


@pytest.mark.parametrize("splitting", FUSED_SPLITTINGS)
@pytest.mark.parametrize("form", FUSED_FORMS)
def test_a_fused_run_matches_numpy(form, splitting):
    """Each member against complex128: its own g and medium, the lengths in order."""
    kind, alpha, grid_medium, nonlocal_response, inv_isat = FUSED_FORMS[form]
    before, after, open_dz, close_dz = FUSED_SPLITTINGS[splitting]
    rng = np.random.default_rng(22)
    fields = np.stack([random_field(m) for m in range(BATCH)])
    gs = NL_G * np.arange(1, BATCH + 1) / BATCH
    potential = rng.random((BATCH, NY, NX)).astype(np.float32)
    if kind == PotentialKind.COMPLEX:
        potential = (ABSORBING * potential).astype(np.complex64)
    maps = [] if kind == PotentialKind.NONE else potential_maps(potential)
    alphas = np.full((BATCH, NY, NX), alpha, np.float32)
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS, batch=BATCH)
    try:
        response = fill_response(step) if nonlocal_response else None
        step.members()[...] = np.stack(
            [np.full(BATCH, alpha), gs, np.full(BATCH, inv_isat)], 1
        )
        if grid_medium:
            alphas *= rng.random(alphas.shape, dtype=np.float32)
            maps.append((MAP_ALPHA, mx.array(alphas)))
        factors = member_factors((NY, NX), len(after), 22)
        fill_factors(step, factors)
        params = run_params(
            FUSED_STEPS,
            after=tuple(NL_DZ * w for w in after),
            before=tuple(NL_DZ * w for w in before),
            open_dz=NL_DZ * open_dz,
            close_dz=NL_DZ * close_dz,
            potential=kind,
            nonlocal_response=nonlocal_response,
        )
        out = run_on(step, fields, params, maps)
        assert_fused(step, fields, params)
    finally:
        step.close()
    lengths = FUSED_STEPS * (len(before) + len(after)) + 2
    transforms = FUSED_STEPS * len(after)
    for m in range(BATCH):
        turn = functools.partial(
            nonlinear_length,
            response=response,
            potential=None if kind == PotentialKind.NONE else potential[m],
            alpha=alphas[m],
            g=gs[m],
            inv_isat=inv_isat,
        )
        propagators = [np.outer(rows, columns) for rows, columns in factors]
        expected = split_reference(fields[m], propagators, params, turn)
        bound = lengths * NONLOCAL_TOL + transforms * FUSED_TOL
        assert relative_error(out[m], expected) <= bound


def test_a_fused_batch_steps_each_member_bitwise_as_a_lone_plane():
    """The same kernels at each member's offset: no member differs."""
    fields = member_fields((NY, NX), BATCH, 23)
    factors = member_factors((NY, NX), 1, 23)
    params = run_params(FUSED_STEPS, after=(NL_DZ,))
    runs = []
    for values in (fields, *fields):
        batch = BATCH if values.ndim == 3 else 1
        step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS, batch=batch)
        try:
            fill_factors(step, factors)
            step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
            runs.append(run_on(step, values, params))
            assert_fused(step, values, params)
        finally:
            step.close()
    np.testing.assert_array_equal(runs[0], np.concatenate(runs[1:]))


@pytest.mark.parametrize(
    ("nonlocal_response", "before", "open_dz", "opening", "passes"),
    [
        (0, (), NL_DZ / 2, ["nonlinear"], ["columns", "lines"]),
        (1, (), NL_DZ / 2, NONLOCAL_LINES, NONLOCAL_COLUMNS + NONLOCAL_LINES),
        (1, (NL_DZ / 2,), 0.0, NONLOCAL_LINES, NONLOCAL_COLUMNS + NONLOCAL_LINES),
    ],
    ids=["local", "non-local", "non-local halves"],
)
def test_a_fused_step_is_its_passes_and_steps_as_unprofiled(
    nonlocal_response, before, open_dz, opening, passes
):
    """Strang merged or as halves that meet: 2 passes a step, 3 non-local ones.

    No kernel is filled.
    """
    field = random_field()
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS)
    try:
        fill_factors(step, member_factors((NY, NX), 1, 24))
        fill_response(step)
        step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
        params = run_params(
            PROFILED_STEPS,
            after=(NL_DZ / 2,) if before else (NL_DZ,),
            before=before,
            open_dz=open_dz,
            nonlocal_response=nonlocal_response,
            serial=metal_step.new_serial(),
        )
        run_on(step, field, params)
        made = step.context_bytes()
        _, kinds, profiled = step.profile(params, field, PROFILE_CAPACITY)
        names = [metal_step.PASS_NAMES[kind] for kind in kinds if kind != REST]
        steps = passes * PROFILED_STEPS
        count = PROFILED_STEPS * (3 if nonlocal_response else 2)
        assert names == opening + steps[:count]
        np.testing.assert_array_equal(profiled, run_on(step, field, params)[0])
        assert step.context_bytes() == made
        assert step.transform_uploads()[1] == [-1, -1, -1]
    finally:
        step.close()


def test_a_fused_batch_takes_the_loss_its_members_gain_between_runs():
    """A lossless run's line pass leaves the loss out: one lossy member must drop it."""
    fields = member_fields((NY, NX), BATCH, 26)
    factors = member_factors((NY, NX), 1, 26)
    params = run_params(1, after=(NL_DZ,))
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS, batch=BATCH)
    try:
        fill_factors(step, factors)
        step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
        lossless = run_on(step, fields, params)
        step.members()[-1, 0] = LOSS_ALPHA
        out = run_on(step, fields, params)
        assert_fused(step, fields, params)
    finally:
        step.close()
    np.testing.assert_allclose(out[:-1], lossless[:-1], rtol=0, atol=FUSED_TOL)
    turn = functools.partial(nonlinear_reference, alpha=LOSS_ALPHA, g=NL_G)
    propagators = [np.outer(rows, columns) for rows, columns in factors]
    expected = split_reference(fields[-1], propagators, params, turn)
    assert relative_error(out[-1], expected) <= NONLOCAL_TOL + FUSED_TOL
    assert relative_error(out[-1], lossless[-1]) > 10 * (NONLOCAL_TOL + FUSED_TOL)


def test_a_fused_context_keeps_vkffts_step_on_a_grid_propagator():
    """A full propagator has no factors: the fused context transforms it by VkFFT."""
    wave = plane_wave()
    grid = np.exp(2j * np.pi * np.random.default_rng(25).random((NY, NX)))
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS)
    try:
        step.grid()[...] = (grid - 1) / (NY * NX)
        out = run_on(
            step, wave, run_params(1, after=(0.0,), propagator=PROPAGATOR_GRID)
        )
        assert relative_error(out, wave * grid[KY, KX]) <= PLANE_WAVE_TOL
    finally:
        step.close()


# (ny, nx, columns): the test grid, a group of columns exchanged whole and split, and one.
AXES_GRIDS = [
    (NY, NX, FUSED_COLUMNS),
    (64, 128, 64),
    (128, 64, 64),
    (32, 256, 256),
    (64, 128, 1),
]
# id: (potential kind, alpha, the medium's terms bound as grids).
AXES_FORMS = {
    "local": (PotentialKind.NONE, 0.0, ()),
    "real V, loss": (PotentialKind.REAL, LOSS_ALPHA, ()),
    "complex V": (PotentialKind.COMPLEX, 0.0, ()),
    "alpha and g grids, real V": (PotentialKind.REAL, LOSS_ALPHA, (MAP_ALPHA, MAP_G)),
    "Isat grid, real V, loss": (PotentialKind.REAL, LOSS_ALPHA, (MAP_INV_ISAT,)),
}
# Seed of the random term per axis, and each axis' share of RK4_D_MAX: their sum
# stays inside RK4's stability region.
AXES_SEED = 31
AXIS_SHARE = 1 / 2


def fill_axes(step) -> np.ndarray:
    """Fill step's operator with a random term per axis, and return their sum on the grid."""
    rng = np.random.default_rng(AXES_SEED)
    largest = -1j * AXIS_SHARE * RK4_D_MAX
    along_y, along_x = (largest * rng.random(n) for n in step.shape)
    step.rows()[...] = along_y / along_y.size
    step.columns()[...] = along_x / along_x.size
    return np.add.outer(along_y, along_x)


@pytest.mark.parametrize("n_steps", [1, 2])
@pytest.mark.parametrize(("ny", "nx", "columns"), AXES_GRIDS)
def test_a_fused_nonlocal_run_matches_numpy_on_every_group(ny, nx, columns, n_steps):
    """Catches a half spectrum misplaced by either axis, whole or cut into calls."""
    fields = random_fields((BATCH, ny, nx))
    step = MetalStep((ny, nx), fused_columns=columns, batch=BATCH)
    try:
        response = fill_response(step, (ny, nx))
        step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
        propagator = fill_factors(step, member_factors((ny, nx), 1, 33))
        params = run_params(
            n_steps, before=(NL_DZ,), after=(NL_DZ / 2,), nonlocal_response=1
        )
        runs = [run_on(step, fields, params), run_in_calls(step, fields, params, 1)]
        assert_fused(step, fields, params)
    finally:
        step.close()
    turn = functools.partial(nonlinear_length, response=response, alpha=LOSS_ALPHA)
    bound = n_steps * (2 * NONLOCAL_TOL + FUSED_TOL)
    for m in range(BATCH):
        expected = split_reference(fields[m], [propagator], params, turn)
        for out in runs:
            assert relative_error(out[m], expected) <= bound


@pytest.mark.parametrize("form", AXES_FORMS)
@pytest.mark.parametrize(("ny", "nx", "columns"), AXES_GRIDS)
def test_an_rk4_run_on_a_term_per_axis_matches_numpy(ny, nx, columns, form):
    """Each member's steps: its own g, inv_isat and potential, or its medium's grids."""
    kind, alpha, grids = AXES_FORMS[form]
    fields = random_fields((BATCH, ny, nx))
    rng = np.random.default_rng(32)
    v = rng.random((BATCH, ny, nx)).astype(np.float32)
    if kind == PotentialKind.COMPLEX:
        v = (v * ABSORBING).astype(np.complex64)
    elif kind == PotentialKind.NONE:
        v = np.zeros((BATCH, ny, nx))
    maps = [] if kind == PotentialKind.NONE else potential_maps(v)
    gs = NL_G * np.arange(1, BATCH + 1) / BATCH
    inv_isat = NL_INV_ISAT * np.arange(1, BATCH + 1)
    alphas = np.full((BATCH, 1, 1), alpha)
    # stand-ins of 1 the grids override: a member's value read would show
    rows = {MAP_ALPHA: np.full(BATCH, alpha), MAP_G: gs, MAP_INV_ISAT: inv_isat}
    rows |= dict.fromkeys(grids, np.ones(BATCH))
    if MAP_ALPHA in grids:  # one for every member
        alphas = alpha * rng.random((1, ny, nx), dtype=np.float32)
        maps.append((MAP_ALPHA, mx.array(alphas[0])))
    if MAP_G in grids:  # one each
        gs = NL_G * rng.random((BATCH, ny, nx), dtype=np.float32)
        maps.append((MAP_G, mx.array(gs)))
    if MAP_INV_ISAT in grids:
        inv_isat = NL_INV_ISAT * rng.random((BATCH, ny, nx), dtype=np.float32)
        maps.append((MAP_INV_ISAT, mx.array(inv_isat)))
    step = MetalStep((ny, nx), fused_columns=columns, batch=BATCH)
    try:
        d = fill_axes(step)
        step.members()[...] = np.stack(list(rows.values()), 1)
        params = rk4_params(
            RK4_STEPS, RK4_DZ, potential=kind, propagator=PROPAGATOR_AXES
        )
        out = run_on(step, fields, params, maps)
    finally:
        step.close()
    for m in range(BATCH):
        slope = functools.partial(
            rk4_rhs,
            d=d,
            v=v[m],
            alpha=alphas[m % len(alphas)],
            g=gs[m],
            inv_isat=inv_isat[m],
            response=None,
        )
        assert relative_error(out[m], rk4_steps(fields[m], slope)) <= RK4_TOL


@pytest.mark.parametrize("per_call", [1, 2, RK4_STEPS])
def test_an_rk4_run_on_a_term_per_axis_cut_into_calls_steps_as_whole(per_call):
    """Each call opens its first stage and ends its last: nothing is left in the scratch."""
    field = random_field()
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS)
    try:
        d = fill_axes(step)
        step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
        params = rk4_params(RK4_STEPS, RK4_DZ, propagator=PROPAGATOR_AXES)
        out = run_in_calls(step, field, params, per_call)
    finally:
        step.close()
    expected = rk4_reference(field, d, 0.0, LOSS_ALPHA, NL_G)
    assert relative_error(out[0], expected) <= RK4_TOL


def test_a_profiled_rk4_run_on_a_term_per_axis_takes_four_passes_a_step():
    """The run's opening lines, then columns and lines twice a step, on three scratch fields."""
    field = random_field()
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS)
    try:
        fill_axes(step)
        step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
        params = rk4_params(RK4_STEPS, RK4_DZ, propagator=PROPAGATOR_AXES)
        first = step.context_bytes()
        _, kinds, profiled = step.profile(params, field, PROFILE_CAPACITY)
        names = [metal_step.PASS_NAMES[kind] for kind in kinds]
        assert names == ["lines", *["columns", "lines"] * 2 * RK4_STEPS, "rest"]
        np.testing.assert_array_equal(profiled, run_on(step, field, params)[0])
        assert step.context_bytes() == first + 3 * field.nbytes
    finally:
        step.close()


@pytest.mark.parametrize(
    ("change", "factor", "match"),
    [
        ({"method": metal_step.METHOD_SPLIT}, "rows", "RK4's alone"),
        ({"coupled": 1}, "rows", "a local run of members alone"),
        ({"nonlocal_response": 1}, "rows", "a local run of members alone"),
        ({}, "rows", "never requested"),
        ({}, "columns", "never requested"),
    ],
    ids=["split", "coupled", "non-local", "no columns", "no rows"],
)
def test_a_refused_run_on_a_term_per_axis_raises_and_runs_nothing(
    change, factor, match
):
    """Each clause a fused context checks of the AXES propagator: the field untouched."""
    fields = random_fields((PAIR, NY, NX))
    bound = mlx_field(fields, fields.shape)
    step = MetalStep((NY, NX), fused_columns=FUSED_COLUMNS, batch=PAIR)
    try:
        step.response()[...] = 1  # requested, as the coupling: the propagator refuses
        step.coupling()[...] = 0
        getattr(step, factor)()[...] = 0  # and not the other axis'
        params = rk4_params(RK4_STEPS, RK4_DZ, propagator=PROPAGATOR_AXES)
        for name, value in change.items():
            setattr(params, name, value)
        with pytest.raises(RuntimeError, match=match):
            native_run(step, bound, params)
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()
