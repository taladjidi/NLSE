"""libnlse_metal through its numpy wrapper, against numpy and closed forms.

GitHub's macOS runners run this file: every tolerance holds on any Metal
device, from the Metal Shading Language's precision tables (4.1, 8.4).
"""

import _thread
import functools
import math
import time

import numpy as np
import pytest
from helpers import mlx_field
from NLSE import Splitting
from NLSE._native import load_library
from NLSE.utils import __MLX_AVAILABLE__

# A module-level skip, not a mark: a run steps an MLX array's buffer.
if not __MLX_AVAILABLE__:
    pytest.skip("MLX not available", allow_module_level=True)

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.kernels import metal_step
from NLSE.kernels.metal_step import (
    COUPLING_VALUES,
    DRIVE_TERMS,
    METHOD_RK4,
    POTENTIAL_COMPLEX,
    POTENTIAL_NONE,
    POTENTIAL_REAL,
    PROPAGATOR_GRID,
    PROPAGATOR_SEPARABLE,
    MetalStep,
    device_name,
    rk4_params,
    run_params,
)

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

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
# Grids with a prime factor above 13, which VkFFT transforms by Bluestein's
# (17, 39 = 3 x 13 aside) or Rader's algorithm, whose set-up released
# autoreleased objects twice before vkfft_metal_autorelease.patch: 34x34 and
# 170x170 crashed. 2.5e-7 to 3.6e-7 against complex128 measured on an M3 Max.
NON_SMOOTH_GRIDS = [(34, 34), (170, 170), (17, 39)]
NON_SMOOTH_TOL = 5e-6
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
# kernels.cl's nlse_loss_factor passes.
LOSS_PASSES = 3
# Im V of the absorbing potential, per unit length: 3e-2 of amplitude a step.
ABSORPTION = 0.1
ABSORBING = 1 + 1j * ABSORPTION  # a complex potential per unit of real one
# Queue depths where the host waits on every command buffer, and on every other.
SHALLOW_QUEUES = [1, 2]
# Seconds a faked step takes, so calls after the first hold
# INTERRUPT_SECONDS / FAKE_STEP_SECONDS = 10 steps, and the faked run's steps.
FAKE_STEP_SECONDS = 0.01
FAKE_CHUNKS = [1, 10, 10, 4]
# The same run on the context after it: its first call is sized from the last step.
WARM_CHUNKS = [10, 10, 5]
# Steps of a real run cut into calls; the call after which Ctrl-C comes.
CHUNKED_STEPS = 4
INTERRUPTED_CALL = 2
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
    "local": (POTENTIAL_NONE, 0.0, 0),
    "real V, loss": (POTENTIAL_REAL, LOSS_ALPHA, 0),
    "complex V": (POTENTIAL_COMPLEX, 0.0, 0),
    "non-local, complex V, loss": (POTENTIAL_COMPLEX, LOSS_ALPHA, 1),
}


def random_field(seed: int = 0) -> np.ndarray:
    """Return a seeded complex64 field of standard normal parts."""
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, NY, NX))
    return (parts[0] + 1j * parts[1]).astype(np.complex64)


def loss_factor(sat: np.ndarray, u: float) -> np.ndarray:
    """Return kernels.cl's nlse_loss_factor, in float64."""
    P = sat
    for _ in range(LOSS_PASSES):
        Pu = P * u
        P = sat * (1 - Pu * P * (0.5 + Pu / 3 + Pu * Pu / 4))
    return P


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

    The solved arm for ``|2 alpha dz| <= 0.1``, the frozen one past it.
    ``intensity`` is what the interaction reads; None is ``|field|^2``.
    """
    a = field.astype(np.complex128)
    intensity = np.abs(a) ** 2 if intensity is None else intensity
    sat = 1 / (1 + inv_isat * intensity)
    u = 2 * alpha * dz
    if alpha == 0:
        P, decay = sat, 1.0
    elif abs(u) <= 0.1:
        P = loss_factor(sat, u)
        decay = np.sqrt(1 - P * u)
    else:
        P, decay = sat, np.exp(-alpha * sat * dz)
    v = np.zeros_like(intensity) if potential is None else potential
    phase = dz * (g * intensity * P + np.real(v))
    decay = decay * np.exp(-dz * np.imag(v))
    return a * decay * np.exp(1j * phase)


def relative_error(got: np.ndarray, expected: np.ndarray) -> float:
    """Return ``max |got - expected| / max |expected|``."""
    return float(np.max(np.abs(got - expected)) / np.max(np.abs(expected)))


def nonlinear_only(
    step, dz: float, alpha: float = 0.0, potential: int = POTENTIAL_NONE
):
    """Set every member's parameters; return one nonlinear pass of dz and no step."""
    step.members()[...] = (alpha, NL_G, NL_INV_ISAT)
    return run_params(0, after=(0.0,), open_dz=dz, potential=potential)


def run_on(step, values, params) -> np.ndarray:
    """Return values, as ``(batch, *shape)``, stepped by ``params`` in an MLX array."""
    field = mlx_field(values, (step.batch, *step.shape))
    step.run(params, metal_step.metal_buffer(field))
    return np.array(field)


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
    step.potential(POTENTIAL_REAL)[...] = potential
    out = run_on(step, field, nonlinear_only(step, NL_DZ, potential=POTENTIAL_REAL))
    assert relative_error(out, expected) <= NL_TOL


def test_a_phase_of_50_radians_matches_numpy(step):
    """``A exp(i dz V)`` with dz V about 50 rad: the sine and cosine still hold."""
    rng = np.random.default_rng(4)
    field = np.exp(2j * np.pi * rng.random((NY, NX))).astype(np.complex64)
    spread = rng.uniform(1 - LARGE_PHASE_SPREAD, 1 + LARGE_PHASE_SPREAD, (NY, NX))
    potential = (LARGE_PHASE * spread).astype(np.float32)
    expected = field.astype(np.complex128) * np.exp(1j * potential.astype(np.float64))
    step.potential(POTENTIAL_REAL)[...] = potential
    params = run_params(0, after=(0.0,), open_dz=1.0, potential=POTENTIAL_REAL)
    assert relative_error(run_on(step, field, params), expected) <= LARGE_PHASE_TOL


def test_without_a_potential_its_buffer_is_not_read(step):
    """``POTENTIAL_NONE`` ignores the potential, NaN as it is here."""
    field = random_field()
    expected = nonlinear_reference(field, NL_DZ)
    step.potential(POTENTIAL_REAL)[...] = np.nan
    out = run_on(step, field, nonlinear_only(step, NL_DZ))
    assert np.isfinite(out).all()
    assert relative_error(out, expected) <= NL_TOL


@pytest.mark.parametrize(
    "u", [SOLVED_U, -SOLVED_U, FROZEN_U], ids=["solved", "gain", "frozen"]
)
def test_a_lossy_step_matches_the_loss_model(step, u):
    """The solved iteration under ``|u| = 0.1``, the frozen ``exp(-alpha P dz)`` past it."""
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
    step.potential(POTENTIAL_COMPLEX)[...] = potential
    out = run_on(step, field, nonlinear_only(step, NL_DZ, potential=POTENTIAL_COMPLEX))
    assert relative_error(out, expected) <= NL_TOL


def test_a_zero_imaginary_potential_steps_as_a_real_one(step):
    """Complex V with Im V = 0 against real V: both within the pass's bound."""
    field = random_field()
    potential = np.random.default_rng(1).random((NY, NX), dtype=np.float32)
    step.potential(POTENTIAL_COMPLEX)[...] = potential.astype(np.complex64)
    params = nonlinear_only(step, NL_DZ, potential=POTENTIAL_COMPLEX)
    complex_v = run_on(step, field, params)
    step.potential(POTENTIAL_REAL)[...] = potential
    real_v = run_on(step, field, nonlinear_only(step, NL_DZ, potential=POTENTIAL_REAL))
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
    step.rows()[...] = 1 / (NY * NX)
    step.columns()[...] = 1
    step.members()[...] = (alpha_dz / NL_DZ, NL_G, NL_INV_ISAT)
    params = run_params(0, after=(0.0,), open_dz=NL_DZ / 2, close_dz=NL_DZ / 2)
    assert relative_error(run_on(step, field, params), expected) <= 2 * NL_TOL


def test_a_round_trip_returns_the_field(step):
    """Factors of 1/N and 1 and no nonlinearity: three steps change nothing."""
    field = random_field()
    step.rows()[...] = 1 / (NY * NX)
    step.columns()[...] = 1
    out = run_on(step, field, run_params(3, after=(1.0,)))
    assert relative_error(out, field) <= ROUND_TRIP_TOL


@pytest.mark.parametrize("depth", SHALLOW_QUEUES)
def test_a_shallow_queue_steps_as_a_deep_one(depth):
    """One or two command buffers in flight: the host waits, the field is the same."""
    step = MetalStep((NY, NX), 0, depth)
    try:
        field = random_field()
        step.rows()[...] = 1 / (NY * NX)
        step.columns()[...] = 1
        out = run_on(step, field, run_params(5, after=(1.0,)))
        assert relative_error(out, field) <= ROUND_TRIP_TOL
    finally:
        step.close()


def test_the_propagator_is_rows_times_columns(step):
    """A plane wave in bin (KY, KX) is multiplied by ``rows[KY] columns[KX]``."""
    wave = plane_wave()
    rng = np.random.default_rng(2)
    rows = np.exp(2j * np.pi * rng.random(NY))
    columns = np.exp(2j * np.pi * rng.random(NX))
    step.rows()[...] = rows / (NY * NX)
    step.columns()[...] = columns
    out = run_on(step, wave, run_params(1, after=(0.0,)))
    expected = wave * rows[KY] * columns[KX]
    assert relative_error(out, expected) <= PLANE_WAVE_TOL


@pytest.mark.parametrize("scale", [1 / (NY * NX), 1.0], ids=["scaled", "carrying 1/N"])
def test_a_grid_propagator_multiplies_its_bin(step, scale):
    """``PROPAGATOR_GRID``: the plane wave times ``grid[KY, KX]``, the scale once."""
    wave = plane_wave()
    grid = np.exp(2j * np.pi * np.random.default_rng(7).random((NY, NX)))
    step.grid()[...] = grid if scale != 1.0 else grid / (NY * NX)
    params = run_params(1, after=(0.0,), grid_scale=scale, propagator=PROPAGATOR_GRID)
    out = run_on(step, wave, params)
    assert relative_error(out, wave * grid[KY, KX]) <= PLANE_WAVE_TOL


def test_three_linear_sub_steps_each_use_their_own_factors(step):
    """Yoshida's shape: sub-step j multiplies by its own rows and columns."""
    wave = plane_wave()
    rng = np.random.default_rng(8)
    expected = wave.copy()
    for j in range(3):
        rows = np.exp(2j * np.pi * rng.random(NY))
        columns = np.exp(2j * np.pi * rng.random(NX))
        step.rows(j)[...] = rows / (NY * NX)
        step.columns(j)[...] = columns
        expected = expected * rows[KY] * columns[KX]
    out = run_on(step, wave, run_params(1, after=(0.0, 0.0, 0.0)))
    assert relative_error(out, expected) <= 3 * PLANE_WAVE_TOL


@pytest.mark.parametrize(("ny", "nx"), NON_SMOOTH_GRIDS)
def test_a_non_smooth_grid_steps_as_numpy_does(ny, nx):
    """Bluestein and Rader grids: one linear step against complex128 numpy."""
    rng = np.random.default_rng(3)
    field = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    rows = np.exp(2j * np.pi * rng.random(ny))
    columns = np.exp(2j * np.pi * rng.random(nx))
    expected = np.fft.ifft2(np.fft.fft2(field) * rows[:, None] * columns[None, :])
    step = MetalStep((ny, nx))
    try:
        step.rows()[...] = rows / (ny * nx)
        step.columns()[...] = columns
        out = run_on(step, field, run_params(1, after=(0.0,)))
        assert relative_error(out, expected) <= NON_SMOOTH_TOL
    finally:
        step.close()


def test_negative_steps_raise(step):
    """A negative number of steps is refused, and the context still runs."""
    field = mlx_field(0, (1, NY, NX))
    with pytest.raises(RuntimeError, match="n_steps"):
        step.run(run_params(-1, after=(1.0,)), metal_step.metal_buffer(field))
    step.run(run_params(0, after=(1.0,)), metal_step.metal_buffer(field))


def test_a_run_without_a_field_is_refused(step):
    """The context holds no field: a null buffer is refused, nothing run."""
    with pytest.raises(RuntimeError, match="the field is null"):
        step.run(run_params(1, after=(0.0,)), None)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"n_linear": 0}, "n_linear"),
        ({"n_linear": 4}, "n_linear"),
        ({"potential": 3}, "potential kind"),
        ({"potential": POTENTIAL_REAL}, "never requested"),
        ({"propagator": 2}, "propagator kind"),
        ({"propagator": PROPAGATOR_GRID}, "never requested"),
        ({"open": float("inf")}, "not finite"),
        ({"close": float("nan")}, "not finite"),
        ({"method": 2}, "method must be 0 or 1"),
        ({"method": METHOD_RK4}, "RK4 takes the GRID propagator"),
    ],
    ids=lambda x: str(x),
)
def test_a_refused_program_raises_and_runs_nothing(step, change, match):
    """Each clause nlse_metal_run checks: refused, the field untouched."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    step.rows()[...] = 1 / (NY * NX)
    step.columns()[...] = 1
    step.members()[:, 1] = NL_G
    params = run_params(CHUNKED_STEPS, after=(1.0,))
    for name, value in change.items():
        setattr(params, name, value)
    with pytest.raises(RuntimeError, match=match):
        step.run(params, metal_step.metal_buffer(bound))
    np.testing.assert_array_equal(np.array(bound)[0], field)


def test_a_member_not_finite_is_refused(step):
    """A member's parameter NaN is refused before anything runs."""
    field = random_field()
    bound = mlx_field(field, (1, NY, NX))
    step.rows()[...] = 1 / (NY * NX)
    step.columns()[...] = 1
    step.members()[0, 1] = np.nan
    with pytest.raises(RuntimeError, match="member's parameter is not finite"):
        step.run(
            run_params(CHUNKED_STEPS, after=(1.0,)), metal_step.metal_buffer(bound)
        )
    np.testing.assert_array_equal(np.array(bound)[0], field)


@pytest.mark.parametrize("accessor", ["rows", "columns", "grid"])
@pytest.mark.parametrize("j", [-1, 3])
def test_a_sub_step_out_of_range_raises(step, accessor, j):
    """Sub-steps are 0 to 2: anything else is refused with the reason."""
    with pytest.raises(RuntimeError, match="out of 0 to 2"):
        getattr(step, accessor)(j)


@pytest.mark.parametrize("kind", [POTENTIAL_NONE, 3])
def test_a_potential_of_no_buffer_kind_raises(step, kind):
    """Only REAL and COMPLEX have a buffer."""
    with pytest.raises(RuntimeError, match="kind must be REAL"):
        step.potential(kind)


@pytest.mark.parametrize("members", [0, BATCH + 1])
def test_a_potential_of_a_count_but_1_2_or_the_batch_raises(members):
    """The potential's members are 1, 2 (a coupled pair's) or the batch, no other count."""
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        with pytest.raises(RuntimeError, match="members must be 1, 2 or the batch"):
            step.potential(POTENTIAL_REAL, members)
    finally:
        step.close()


def test_the_context_counts_the_buffers_it_made(step):
    """No field, the caller's; then the factors and the grid as they are requested."""
    first = step.context_bytes()
    assert first < NY * NX * 8
    step.rows()
    step.columns()
    step.grid()
    assert step.context_bytes() == first + (NY + NX) * 8 + NY * NX * 8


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
            step.grid()[...] = rows[:, None] * columns[None, :] / (NY * NX)
        else:
            step.rows()[...] = rows / (NY * NX)
            step.columns()[...] = columns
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
        step.potential(POTENTIAL_REAL)[...] = potential
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=POTENTIAL_REAL)
        out = run_on(step, fields, params)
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


def test_a_potential_per_member_reaches_its_member():
    """Each member's own potential grid multiplies its field by its phase."""
    fields = np.stack([random_field(m) for m in range(BATCH)])
    potentials = np.random.default_rng(1).random((BATCH, NY, NX), dtype=np.float32)
    expected = fields.astype(np.complex128) * np.exp(
        1j * NL_DZ * potentials.astype(np.float64)
    )
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        step.potential(POTENTIAL_REAL, BATCH)[...] = potentials
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=POTENTIAL_REAL)
        out = run_on(step, fields, params)
        for m in range(BATCH):
            assert relative_error(out[m], expected[m]) <= NL_TOL
    finally:
        step.close()


def test_a_potential_is_sized_by_its_members():
    """The potential's grids add to the context, and a new count remakes it zeroed."""
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        first = step.context_bytes()
        for members in (1, BATCH, 1):
            step.potential(POTENTIAL_COMPLEX, members)
            assert step.context_bytes() == first + members * NY * NX * 8
        step.potential(POTENTIAL_REAL, 1)[...] = 1.0
        assert np.all(step.potential(POTENTIAL_REAL, BATCH) == 0)
    finally:
        step.close()


def test_a_batched_context_holds_one_grid_for_every_member():
    """The context's buffers grow by one grid, not one per member, and hold no field."""
    step = MetalStep((NY, NX), batch=BATCH)
    try:
        first = step.context_bytes()
        assert first < NY * NX * 8
        step.grid()
        assert step.context_bytes() == first + NY * NX * 8
        step.potential(POTENTIAL_REAL)
        assert step.context_bytes() == first + 2 * NY * NX * 8
    finally:
        step.close()


@pytest.mark.parametrize(
    ("ny", "nx", "depth", "match"),
    [(0, 8, 1, "at least 1 x 1"), (8, 8, 0, "queue_depth"), (8, 8, -1, "queue_depth")],
)
def test_a_bad_context_request_raises(ny, nx, depth, match):
    """``nlse_metal_create`` refuses, with the reason, and makes nothing."""
    with pytest.raises(RuntimeError, match=match):
        MetalStep((ny, nx), 0, depth)


def test_the_library_names_its_device():
    """A device name, since this module runs only where there is one."""
    assert device_name() != ""


class FakeClock:
    """``time`` as ``metal_step`` reads it, advanced by the faked steps run."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self) -> float:
        """Return the seconds the faked steps have taken so far."""
        return self.now

    def get_clock_info(self, name: str):
        """Return the real clock's information."""
        return time.get_clock_info(name)


def faked_run_once(self, clock, calls, params, field):
    """Record a copy of ``params`` and advance ``clock`` by its steps."""
    calls.append(metal_step.RunParams.from_buffer_copy(params))
    clock.now += params.n_steps * FAKE_STEP_SECONDS


def test_a_run_is_cut_into_calls_of_about_interrupt_seconds(step, monkeypatch):
    """Each call sized from the last one's time, open first and close last."""
    clock, calls = FakeClock(), []
    monkeypatch.setattr(metal_step, "time", clock)
    faked = functools.partialmethod(faked_run_once, clock, calls)
    monkeypatch.setattr(MetalStep, "_run_once", faked)
    step.run(
        run_params(sum(FAKE_CHUNKS), after=(1.0,), open_dz=0.5, close_dz=-0.5), None
    )
    assert [c.n_steps for c in calls] == FAKE_CHUNKS
    assert [c.open for c in calls] == [0.5, 0.0, 0.0, 0.0]
    assert [c.close for c in calls] == [0.0, 0.0, 0.0, -0.5]


def test_a_second_run_sizes_its_first_call_from_the_last(step, monkeypatch):
    """The context remembers a step's time: no one-step call on a warm context."""
    clock, calls = FakeClock(), []
    monkeypatch.setattr(metal_step, "time", clock)
    faked = functools.partialmethod(faked_run_once, clock, calls)
    monkeypatch.setattr(MetalStep, "_run_once", faked)
    step.run(run_params(sum(FAKE_CHUNKS), after=(1.0,)), None)
    calls.clear()
    step.run(run_params(sum(FAKE_CHUNKS), after=(1.0,)), None)
    assert [c.n_steps for c in calls] == WARM_CHUNKS


def test_a_run_of_another_method_sizes_its_first_call_afresh(step, monkeypatch):
    """A split step's time does not size an RK4 call: each method keeps its own."""
    clock, calls = FakeClock(), []
    monkeypatch.setattr(metal_step, "time", clock)
    faked = functools.partialmethod(faked_run_once, clock, calls)
    monkeypatch.setattr(MetalStep, "_run_once", faked)
    step.run(run_params(sum(FAKE_CHUNKS), after=(1.0,)), None)
    calls.clear()
    clock.now = 0.0  # from 0, as the cold run, so the times are its to the bit
    step.run(rk4_params(sum(FAKE_CHUNKS), RK4_DZ), None)
    assert [c.n_steps for c in calls] == FAKE_CHUNKS


def interrupting_run_once(self, run_once, calls, params, field):
    """Run ``params``, then on call ``INTERRUPTED_CALL`` press Ctrl-C."""
    run_once(self, params, field)
    calls.append(params.n_steps)
    if len(calls) == INTERRUPTED_CALL:
        _thread.interrupt_main()


def test_ctrl_c_stops_a_run_between_two_calls(step, monkeypatch):
    """KeyboardInterrupt before the next call, and the context steps on after."""
    calls = []
    interrupting = functools.partialmethod(
        interrupting_run_once, MetalStep._run_once, calls
    )
    monkeypatch.setattr(metal_step, "INTERRUPT_SECONDS", 0.0)  # a step a call
    monkeypatch.setattr(MetalStep, "_run_once", interrupting)
    step.rows()[...] = 1 / (NY * NX)
    step.columns()[...] = 1
    step.members()[:, 1] = NL_G
    with pytest.raises(KeyboardInterrupt):
        run_on(step, 0, run_params(CHUNKED_STEPS, after=(NL_DZ,)))
    assert len(calls) == INTERRUPTED_CALL
    field = random_field()
    out = run_on(step, field, nonlinear_only(step, NL_DZ))
    assert relative_error(out, nonlinear_reference(field, NL_DZ)) <= NL_TOL


@pytest.mark.parametrize("seconds", [0.0, 1e9], ids=["a step a call", "two calls"])
def test_a_run_cut_into_calls_steps_as_whole(step, monkeypatch, seconds):
    """Unmerged Strang over the boundaries: each splits a pass into two."""
    monkeypatch.setattr(metal_step, "INTERRUPT_SECONDS", seconds)
    rng = np.random.default_rng(2)
    rows = np.exp(2j * np.pi * rng.random(NY)) / (NY * NX)
    columns = np.exp(2j * np.pi * rng.random(NX))
    field = random_field()
    expected = field.astype(np.complex128)
    for _ in range(CHUNKED_STEPS):
        expected = nonlinear_reference(expected, NL_DZ / 2)
        spectrum = np.fft.fft2(expected) * (rows[:, None] * columns[None, :])
        expected = nonlinear_reference(np.fft.ifft2(spectrum) * (NY * NX), NL_DZ / 2)
    step.rows()[...] = rows
    step.columns()[...] = columns
    halves = (NL_DZ / 2,)
    step.members()[...] = (0.0, NL_G, NL_INV_ISAT)
    out = run_on(step, field, run_params(CHUNKED_STEPS, after=halves, before=halves))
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
            step.grid()[...] = factor / factor.size
        else:
            step.rows()[...] = rows / factor.size
            step.columns()[...] = columns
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
        step.potential(POTENTIAL_REAL, BATCH)[...] = potentials
        step.members()[...] = np.stack([0 * w, NL_G * w, NL_INV_ISAT * w], axis=1)
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=POTENTIAL_REAL)
        out = run_on(step, fields, params)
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
    """A volume's propagator and potential are each one volume of complex64."""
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
        step.run(params, metal_step.metal_buffer(bound))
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
        if potential == POTENTIAL_REAL:
            v = rng.random((BATCH, *grid))
            step.potential(potential, BATCH)[...] = v.reshape(BATCH, *shape)
        elif potential == POTENTIAL_COMPLEX:
            v = np.broadcast_to(rng.random(grid) * ABSORBING, v.shape)
            step.potential(potential)[...] = v[0].reshape(shape)
        response = fill_response(step, grid) if nonlocal_response else None
        params = rk4_params(
            RK4_STEPS, RK4_DZ, 1 / math.prod(grid), potential, nonlocal_response
        )
        stepped = run_on(step, fields, params)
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
    step.grid()[...] = 1 / (NY * NX)
    params = rk4_params(RK4_STEPS, float("nan"))
    with pytest.raises(RuntimeError, match="not finite"):
        step.run(params, metal_step.metal_buffer(bound))
    np.testing.assert_array_equal(np.array(bound)[0], field)
    split = run_params(1, after=(0.0,), propagator=PROPAGATOR_GRID)
    split.rk4_dz = float("nan")
    assert relative_error(run_on(step, field, split)[0], field) <= ROUND_TRIP_TOL


@pytest.mark.parametrize("seconds", [0.0, 1e9], ids=["a step a call", "one call"])
def test_an_rk4_run_cut_into_calls_steps_as_whole(step, monkeypatch, seconds):
    """Each call loads its state from the field the last one wrote."""
    monkeypatch.setattr(metal_step, "INTERRUPT_SECONDS", seconds)
    field = random_field()
    d = dispersion((NY, NX))
    step.grid()[...] = d
    step.members()[...] = (LOSS_ALPHA, NL_G, NL_INV_ISAT)
    params = rk4_params(RK4_STEPS, RK4_DZ, 1 / (NY * NX))
    out = run_on(step, field, params)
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
# id: (potential kind, potential grids, alpha, nonlocal_response): one grid per
# member, or the pair's two read by every pair.
COUPLED_FORMS = {
    "local": (POTENTIAL_NONE, 0, 0.0, 0),
    "real V per member, loss": (POTENTIAL_REAL, COUPLED_MEMBERS, LOSS_ALPHA, 0),
    "complex V per component": (POTENTIAL_COMPLEX, PAIR, 0.0, 0),
    "non-local, complex V, loss": (POTENTIAL_COMPLEX, PAIR, LOSS_ALPHA, 1),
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


def coupled_interaction(a1, a2, dz, *, v, alpha, response) -> tuple:
    """Return one coupled interaction of dz, in complex128: the loss frozen."""
    i1, i2 = (
        np.abs(a) ** 2 if response is None else smoothed(a, response) for a in (a1, a2)
    )
    sat = 1 / (1 + COUPLED_INV_ISAT[0] * i1 + COUPLED_INV_ISAT[1] * i2)
    out = []
    for a, own, other, g, gx, vc in (
        (a1, i1, i2, COUPLED_G[0], COUPLED_GX[0], v[0]),
        (a2, i2, i1, COUPLED_G[1], COUPLED_GX[1], v[1]),
    ):
        rate = 1j * (g * own + gx * other) * sat - alpha * sat + 1j * vc
        out.append(a * np.exp(dz * rate))
    return tuple(out)


def coupled_split_reference(pair, d, v, *, alpha, omega_half, before, after, response):
    """Return COUPLED_STEPS coupled split steps from pair, in complex128.

    Each step: a rotation and an interaction of before, the linear step,
    an interaction and a rotation of after.
    """
    a1, a2 = (a.astype(np.complex128) for a in pair)
    for _ in range(COUPLED_STEPS):
        if before:
            a1, a2 = rabi(a1, a2, omega_half * before)
            a1, a2 = coupled_interaction(
                a1, a2, before, v=v, alpha=alpha, response=response
            )
        a1 = np.fft.ifftn(np.fft.fftn(a1) * d[0])
        a2 = np.fft.ifftn(np.fft.fftn(a2) * d[1])
        a1, a2 = coupled_interaction(a1, a2, after, v=v, alpha=alpha, response=response)
        a1, a2 = rabi(a1, a2, omega_half * after)
    return a1, a2


def coupled_step(form: str) -> tuple:
    """Return a coupled plane context filled for form, its potentials and response.

    Returns:
        tuple: ``(step, v, response)``, v of ``(COUPLED_MEMBERS, NY, NX)``.
    """
    potential, grids, alpha, nonlocal_response = COUPLED_FORMS[form]
    step = MetalStep((NY, NX), batch=COUPLED_MEMBERS)
    rows = np.tile(
        np.stack([np.full(PAIR, alpha), COUPLED_G, COUPLED_INV_ISAT], 1),
        (COUPLED_PAIRS, 1),
    )
    step.members()[...] = rows
    gx = np.tile(COUPLED_GX, COUPLED_PAIRS)
    step.coupling()[...] = np.stack([gx, np.repeat(COUPLED_OMEGA_HALF, PAIR)], 1)
    rng = np.random.default_rng(COUPLED_SEED)
    v = np.zeros((COUPLED_MEMBERS, NY, NX), np.complex128)
    if potential != POTENTIAL_NONE:
        grid = rng.random((grids, NY, NX))
        if potential == POTENTIAL_COMPLEX:
            grid = grid * ABSORBING
        step.potential(potential, grids)[...] = grid
        v[...] = np.tile(grid, (COUPLED_MEMBERS // grids, 1, 1))
    response = fill_response(step) if nonlocal_response else None
    return step, v, response


@pytest.mark.parametrize("form", list(COUPLED_FORMS))
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_coupled_split_run_matches_numpy(form, splitting):
    """Each pair: its interaction, its rotation, each component's propagator."""
    potential, _, alpha, nonlocal_response = COUPLED_FORMS[form]
    d = dispersion((NY, NX))
    dz = RK4_DZ
    grids = (np.exp(dz * d), np.exp(COUPLED_K_RATIO * dz * d))
    shares = (0.5, 0.5) if splitting == Splitting.STRANG else (0.0, 1.0)
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    step, v, response = coupled_step(form)
    try:
        step.grid()[...] = grids[0] / (NY * NX)
        step.grid2()[...] = grids[1] / (NY * NX)
        params = run_params(
            COUPLED_STEPS,
            after=(shares[1] * dz,),
            before=(shares[0] * dz,),
            potential=potential,
            propagator=PROPAGATOR_GRID,
            nonlocal_response=nonlocal_response,
            coupled=1,
        )
        out = run_on(step, fields, params)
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
    step, v, response = coupled_step(form)
    try:
        step.grid()[...] = ds[0]
        step.grid2()[...] = ds[1]
        params = rk4_params(
            RK4_STEPS, RK4_DZ, 1 / (NY * NX), potential, nonlocal_response, coupled=1
        )
        out = run_on(step, fields, params)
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
            step.grid()[...] = step.grid2()[...] = 1 / (NY * NX)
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
        (PAIR, {"propagator": PROPAGATOR_SEPARABLE}, "coupled run takes the GRID"),
        (PAIR, {"potential": POTENTIAL_REAL}, "not what a coupled run reads"),
    ],
    ids=["kind", "odd batch", "separable", "one potential grid"],
)
def test_a_refused_coupled_program_raises_and_runs_nothing(batch, change, match):
    """Each coupled clause nlse_metal_run checks: refused, the field untouched."""
    fields = random_fields((batch, NY, NX))
    step = MetalStep((NY, NX), batch=batch)
    try:
        bound = mlx_field(fields, (batch, NY, NX))
        step.grid()[...] = step.grid2()[...] = 1 / (NY * NX)
        step.rows()
        step.columns()
        step.coupling()
        step.potential(POTENTIAL_REAL, 1)
        params = run_params(1, after=(0.1,), propagator=PROPAGATOR_GRID, coupled=1)
        for name, value in change.items():
            setattr(params, name, value)
        with pytest.raises(RuntimeError, match=match):
            step.run(params, metal_step.metal_buffer(bound))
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
        step.grid()[...] = 1 / (NY * NX)
        if unset != "grid2":
            step.grid2()[...] = 1 / (NY * NX)
        if unset != "coupling":
            step.coupling()[0, 1] = np.nan if unset == "nan" else 1.0
        params = run_params(1, after=(0.1,), propagator=PROPAGATOR_GRID, coupled=1)
        with pytest.raises(RuntimeError, match=match):
            step.run(params, metal_step.metal_buffer(bound))
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


def test_a_coupled_run_reads_no_odd_member_omega_half():
    """A pair's omega_half is its even member's: a NaN in the odd one's runs as 0."""
    fields = random_fields((PAIR, NY, NX))
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        step.grid()[...] = step.grid2()[...] = 1 / (NY * NX)
        step.coupling()[...] = (0.0, COUPLED_OMEGA_HALF[0])
        step.coupling()[1, 1] = 0.0
        params = run_params(1, after=(RK4_DZ,), propagator=PROPAGATOR_GRID, coupled=1)
        unread = run_on(step, fields, params)
        step.coupling()[1, 1] = np.nan
        np.testing.assert_array_equal(run_on(step, fields, params), unread)
    finally:
        step.close()


def test_a_single_field_run_ignores_the_coupling_and_reads_two_grids_as_its_batch():
    """A split run on a batch of 2: each member alone, a 2-grid potential one each."""
    fields = random_fields((PAIR, NY, NX))
    potentials = np.random.default_rng(1).random((PAIR, NY, NX), dtype=np.float32)
    step = MetalStep((NY, NX), batch=PAIR)
    try:
        step.coupling()[...] = np.nan  # not read
        step.potential(POTENTIAL_REAL, PAIR)[...] = potentials
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=POTENTIAL_REAL)
        out = run_on(step, fields, params)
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
        step.potential(POTENTIAL_REAL, PAIR)
        params = run_params(0, after=(0.0,), open_dz=NL_DZ, potential=POTENTIAL_REAL)
        with pytest.raises(RuntimeError, match="not what a run reads"):
            step.run(params, metal_step.metal_buffer(bound))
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


def driven_split_reference(
    pair, d, v, profiles, rates, *, alpha, omega_half, before, after, response
):
    """Return len(rates) coupled split steps with the drive, in complex128.

    Each step: coupled_split_reference's, then the odd member gains
    sum_t rates[k][t] * profiles[t].
    """
    a1, a2 = (a.astype(np.complex128) for a in pair)
    for step_rates in rates:
        if before:
            a1, a2 = rabi(a1, a2, omega_half * before)
            a1, a2 = coupled_interaction(
                a1, a2, before, v=v, alpha=alpha, response=response
            )
        a1 = np.fft.ifftn(np.fft.fftn(a1) * d[0])
        a2 = np.fft.ifftn(np.fft.fftn(a2) * d[1])
        a1, a2 = coupled_interaction(a1, a2, after, v=v, alpha=alpha, response=response)
        a1, a2 = rabi(a1, a2, omega_half * after)
        a2 = a2 + sum(step_rates[t] * profiles[t] for t in range(DRIVE_TERMS))
    return a1, a2


# Driven run, max relative error vs numpy (M3 Max, Metal): lie 4.35e-7 (one call
# or a step a call), strang 4.33e-7. About 10 times that, rounded up.
DRIVEN_SPLIT_TOL = 5e-6


@pytest.mark.parametrize("seconds", [0.0, 1e9], ids=["a step a call", "one call"])
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_driven_coupled_run_matches_numpy(splitting, seconds, monkeypatch):
    """Each pair: its coupled split steps, then the drive on its odd member."""
    monkeypatch.setattr(metal_step, "INTERRUPT_SECONDS", seconds)
    potential, _, alpha, nonlocal_response = COUPLED_FORMS["local"]
    d = dispersion((NY, NX))
    dz = RK4_DZ
    grids = (np.exp(dz * d), np.exp(COUPLED_K_RATIO * dz * d))
    shares = (0.5, 0.5) if splitting == Splitting.STRANG else (0.0, 1.0)
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    rng = np.random.default_rng(DRIVE_SEED)
    profiles = rng.random((DRIVE_TERMS, NY, NX)) + 1j * rng.random(
        (DRIVE_TERMS, NY, NX)
    )
    rates = (rng.random((COUPLED_STEPS, DRIVE_TERMS)) * (1 + 1j)).astype(np.complex64)
    step, v, response = coupled_step("local")
    try:
        step.grid()[...] = grids[0] / (NY * NX)
        step.grid2()[...] = grids[1] / (NY * NX)
        step.drive()[...] = profiles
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
        out = run_on(step, fields, params)
        for q in range(COUPLED_PAIRS):
            pair = slice(PAIR * q, PAIR * (q + 1))
            expected = driven_split_reference(
                fields[pair],
                grids,
                v[pair],
                profiles,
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
    ("change", "after", "requested", "rate", "match"),
    [
        ({"drive": 2}, 0.1, True, 0.1, "drive must be 0 or 1, got 2"),
        ({"coupled": 0}, 0.1, True, 0.1, "a drive takes a local coupled split run"),
        ({"method": METHOD_RK4}, 0.1, True, 0.1, "a drive takes a local coupled"),
        ({}, 0.1, False, 0.1, "the drive was never requested"),
        ({"drive_rates": None}, 0.1, True, 0.1, "the drive's rates are null"),
        ({}, 0.0, True, 0.1, "a drive follows a step's last after length, which is 0"),
        ({}, 0.1, True, np.nan, "a length or a parameter is not finite"),
    ],
    ids=["kind", "uncoupled", "rk4", "never requested", "null rates", "after 0", "nan"],
)
def test_a_refused_drive_raises_and_runs_nothing(change, after, requested, rate, match):
    """Each drive clause nlse_metal_run checks: refused, the field untouched."""
    fields = random_fields((COUPLED_MEMBERS, NY, NX))
    step, _, _ = coupled_step("local")
    try:
        bound = mlx_field(fields, (COUPLED_MEMBERS, NY, NX))
        step.grid()[...] = step.grid2()[...] = 1 / (NY * NX)
        if requested:
            step.drive()
        rates = np.full((COUPLED_STEPS, DRIVE_TERMS), rate, np.complex64)
        params = run_params(
            COUPLED_STEPS, after=(after,), propagator=PROPAGATOR_GRID, coupled=1
        )
        params.drive = 1
        params.drive_rates = rates.ctypes.data
        for name, value in change.items():
            setattr(params, name, value)
        with pytest.raises(RuntimeError, match=match):
            step.run(params, metal_step.metal_buffer(bound))
        np.testing.assert_array_equal(np.array(bound), fields)
    finally:
        step.close()


def test_the_context_counts_the_drive():
    """The drive's DRIVE_TERMS fields of NY x NX complex64."""
    step = MetalStep((NY, NX), batch=COUPLED_MEMBERS)
    try:
        first = step.context_bytes()
        step.drive()
        drive = DRIVE_TERMS * NY * NX * np.dtype(np.complex64).itemsize
        assert step.context_bytes() == first + drive
    finally:
        step.close()
