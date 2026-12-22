"""CUPY's fused-axis step: its transforms, closed forms, and cuFFT's answer."""

import dataclasses
import functools
import json
import math
import warnings

import numpy as np
import pytest
from NLSE import (
    CNLSE,
    DDGPE,
    NLSE,
    ChiTable,
    CNLSE_1d,
    Method,
    NLSE_1d,
    Splitting,
)
from NLSE.backends import get_backend, list_available_backends
from NLSE.backends.backend import Coupling, Drive, LinearStep, Segment

if "CUPY" not in list_available_backends():
    pytest.skip("the fused-axis step is a CUPY path", allow_module_level=True)

import cupy as cp
from NLSE.backends import cuda_tuning, cupy_backend, fused_axis
from NLSE.backends.cupy_backend import CUPYBackend
from NLSE.kernels import cupy_fused_axis
from NLSE.kernels.fused_axis import LENGTHS, FusedAxisMedium, KerrMedium, Stepped

LINES = 4  # lines of a 1D batch: any count is served
COLUMN_GRIDS = 2  # grids of the col_pass checks: one launch spans them
COLUMN_AXIS = -2  # the axis col_pass transforms, down each column
N = 256  # the shortest of LENGTHS
# Steps per segment: execute_loop captures a graph from 3, and a closing run
# loops n - 1 of them.
STEPS = 5
DZ = 1e-4  # m
MODE = (5, 9)  # (row, column) Fourier mode of the plane-wave field
KERR = 2e3  # g, rad per unit intensity per m: 1 rad over STEPS * DZ at |A| = 1
RABI = 2e3  # rad/m, a pair's Rabi frequency: it turns by 0.5 rad over STEPS * DZ
# The Coupling's fields that are 0 in a vacuum.
COUPLED_ZEROS = ("alpha_half", "g", "g12", "g21", "omega")
# Relative L2 error of a transform against cupy.fft. Measured 1.4e-7 to 2.6e-7 at
# 128 to 4096 points on an RTX 3050; cuFFT's own round trip, 2.8e-7.
FFT_RTOL = 1e-6
# Closed forms, max error over max amplitude, after STEPS steps. Measured 5.4e-7
# to 1.8e-6 on an RTX 3050, a real potential's included; Beer's law 4.5e-7 to
# 6.8e-7 solved, 1.3e-6 to 2.0e-6 frozen.
CLOSED_RTOL = 1e-5
# Native against cuFFT through out_field, relative L2, after STEPS steps.
# Measured 5.1e-7 to 8.6e-7 Lie and Strang, 1.4e-6 to 2.2e-6 Yoshida, with
# and without a well, on an RTX 3050; 9.4e-7 and 9.5e-7 on the non-square grids;
# for SWEEP_FACTORS' sweep of n2 and alpha, 8.6e-7 Lie, Strang and Lie in a
# well, 2.3e-6 Yoshida.
MAIN_RTOL = 5e-6
# Steps of the segment the stepper tests cut into runs: >= 3, so execute_loop
# captures a graph (CUPYBackend.execute_loop).
CALLBACK_RUNS = 7
INNER_BATCH = (2, 3)  # (outer, inner) members: the map varies over the outer
# Relative L2 of CALLBACK_RUNS opened-and-closed 1-step runs against one run,
# Strang and Yoshida: each close and open splits a merged nonlinear step back
# into its halves. Measured 2.55e-6 to 2.64e-6 each, over 20 fields, on an
# RTX 3050; Lie's runs give one run's field exactly.
CALLBACK_RUNS_RTOL = 1e-5
# Beer's law, alpha_half in 1/m, one per branch of nlse_nonlinear_element at
# u = 2 alpha_half DZ: 200 solves the step (u = 0.04, under its
# NLSE_LOSS_SOLVED_LIMIT of 0.1), 2000 freezes it (u = 0.4). |A| falls by
# e^-0.1 and e^-1 over STEPS * DZ.
LOSSES = (200.0, 2000.0)
# Non-square grids, (NY, NX): the short axis first, then last.
NON_SQUARE = ((N, 4 * N), (4 * N, N))
# A real potential's phase over STEPS * DZ, at most, in rad: V is drawn in
# [0, POTENTIAL_TURN / (STEPS * DZ)).
POTENTIAL_TURN = 1.0
# A real Gaussian well: test_metal_segment.py's depth, about 0.4 rad over
# STEPS * DZ at k = 2 pi / 780 nm.
WELL_DEPTH, WELL_WAIST = 1e-4, 2e-3  # 1, m
# Yoshida's order on a Gaussian: a coherent state of the oscillator
# H = (k^2 + x^2) / 2, in units where its period is 2 pi, sampled with equal
# steps in x and k. It turns by OSCILLATOR_TIME rad from OSCILLATOR_OFFSET in
# each of OSCILLATOR_STEPS, the error measured against the closed form: on an
# RTX 3050, 5.1e-3 then 3.2e-4, an order of 4.01, above complex64's floor of
# about 1e-5 from 32 steps on.
OSCILLATOR_SPACING = np.sqrt(2 * np.pi / N)
OSCILLATOR_OFFSET = 4.0
OSCILLATOR_TIME = 2.0
OSCILLATOR_STEPS = (8, 16)
# Fourth order halves the step for 16 times less error; Strang's 4.
YOSHIDA_ORDER = 3.5
RNG = np.random.default_rng(0)
# A chi(I) medium: the saturable Kerr one as a table, (2 n2 I + i alpha / k) /
# (1 + I / Isat), on nodes from 1e-3 to 1e8 W/m^2, above the beams' peaks of
# about 2e5. k n2 I z is about 1 rad over STEPS * DZ, as in grid_solver.
WAVELENGTH = 780e-9  # m
CHI_DECADES = (-3, 8)
CHI_POINTS_PER_DECADE = 64
CHI_N2 = -1.6e-9  # m^2/W
CHI_ALPHA = 20.0  # 1/m, the unsaturated intensity loss
CHI_ISAT = 1e5  # W/m^2
# A chi run's fused passes against CPU's chi kernel, complex64, relative L2 and
# the peak |A|^2's relative difference, after STEPS steps. Measured on an RTX
# 3050 against an x86 CPU: L2 7.4e-7 to 1.8e-6 (Yoshida's), peak 1.9e-7 to
# 3.2e-7; cuFFT's HostStepper run is 8.2e-7 from the same CPU.
CHI_CPU_RTOL = 5e-6
# The allocation an injected out-of-memory error reports: N complex64 points.
OOM_BYTES = N * 8  # bytes
VACUUM = (0.0, 0.0, np.inf)  # line_pass's (alpha, g, Isat), no V: no medium
# Parameter sweeps, by case: the field's shape, its transformed axes, and the
# shape of each of alpha_half, g and Isat that is one per member (the rest are
# segment()'s).
SWEEPS = {
    "lines": ((3, N), 1, {"alpha_half": (3, 1), "g": (3, 1), "Isat": (3, 1)}),
    "grids": (
        (3, N, N),
        2,
        {"alpha_half": (3, 1, 1), "g": (3, 1, 1), "Isat": (3, 1, 1)},
    ),
    "lines over two axes": ((2, 3, N), 1, {"alpha_half": (2, 1, 1), "g": (3, 1)}),
    "wide grids": ((3, *NON_SQUARE[0]), 2, {"g": (3, 1, 1), "Isat": (3, 1, 1)}),
    "grids over two axes": (
        (2, 3, N, N),
        2,
        {"alpha_half": (2, 1, 1, 1), "g": (3, 1, 1)},
    ),
}
# A sweep's ranges: alpha_half in 1/m from lossless past both branches of
# nlse_nonlinear_element (LOSSES), g in units of KERR, Isat in units of |A|^2.
SWEEP_RANGES = {
    "alpha_half": (0.0, LOSSES[-1]),
    "g": (KERR / 2, 2 * KERR),
    "Isat": (1.0, 4.0),
}
# Relative factors of n2 and alpha across a solver-level sweep's members.
SWEEP_FACTORS = np.array([1.0, 1.5, 2.0])
MEMBER_ROWS = SWEEP_FACTORS.reshape(-1, 1, 1, 1)  # over a batch of 2D pairs
# Fields both increments step: (shape, transformed axes, alpha_half per
# member in 1/m), a batch of batches, and a sweep of one loss a member.
INCREMENTS = {
    "a grid": ((N, N), 2, 0.0),
    "wide": (NON_SQUARE[0], 2, 0.0),
    "tall": (NON_SQUARE[1], 2, 0.0),
    "a batch of batches": ((2, 3, N, N), 2, 0.0),
    "lines": ((LINES, N), 1, 0.0),
    "a sweep": ((len(LOSSES), N, N), 2, np.reshape(LOSSES, (-1, 1, 1))),
}
SWEEP_ALPHA = 20.0  # 1/m, the first member's intensity loss
RAMP = (0.5, 1.5)  # a grid medium's factor across the grid, lowest and highest
N2 = -1.6e-9  # m^2/W, the solvers' Kerr index
ISAT = 1e5  # W/m^2, the solvers' saturation intensity
GRID_ISAT = 2.0  # |A|^2, the saturation intensity of the grid media of one value
# A grid medium of one value, by case: the field's shape, its transformed axes
# and the shape of each of the three maps.
GRID_MEDIA = {
    "a grid": ((N, N), 2, (N, N)),
    "lines": ((LINES, N), 1, (N,)),
    "a map per grid": ((3, N, N), 2, (3, N, N)),
    "one map for grids": ((3, N, N), 2, (N, N)),
}
CUPY = get_backend("CUPY")
SERVE = CUPYBackend.open_segment  # before any test hands it over
BUILD = cupy_fused_axis.FusedAxisKernels._build  # before any test refuses a build
# Runs of a segment whose passes fail to build: more than SLOTS has kernels,
# each built at most once, and a run after all failed.
FAILED_RUNS = 2 * len(cuda_tuning.SLOTS)


def random_field(shape):
    """Return a complex64 device field of unit-variance entries."""
    values = RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)
    return cp.asarray(values.astype(np.complex64))


def phases(n):
    """Return n (or a shape of) complex64 unit phases, uniform in [0, 2 pi)."""
    return cp.asarray(np.exp(1j * RNG.uniform(0, 2 * np.pi, n)).astype(np.complex64))


def segment(
    field, linear, axes, splitting=Splitting.LIE, merged=False, g=0.0, **changes
):
    """Return a lossless, unsaturated Segment of STEPS steps over a field."""
    base = Segment(
        field=field,
        n_steps=STEPS,
        delta_z=DZ,
        splitting=splitting,
        merged=merged,
        alpha_half=0.0,
        g=g,
        Isat=np.inf,
        V_scaled=None,
        linear=lambda: linear,
        transform_axes=axes,
    )
    return dataclasses.replace(base, **changes)


def line_segment(P, field, **kw):
    """A 1D segment whose propagator is P (1/N in it), stepped by its increment."""
    increment = (P.astype(cp.complex128) - 1 / P.size).astype(cp.complex64)
    return segment(field, (LinearStep(DZ, increment, True, None),), 1, **kw)


def grid_segment(rows, cols, field, **kw):
    """A 2D segment whose propagator is rows x cols (1/N in rows)."""
    return segment(field, (grid_step(rows, cols, DZ),), 2, **kw)


def grid_step(rows, cols, delta_z):
    """Return the sub-step of propagator rows x cols (1/N in rows), by its increment.

    ``(r + u) s``, as ``NLSE._separable_factors`` gives it: ``r = rows - 1/N``,
    ``s = cols``, ``u = (1 - 1/cols)/N``, in complex128, then complex64.
    """
    n = rows.size * cols.size
    r, s = rows.astype(cp.complex128), cols.astype(cp.complex128)
    factors = (r - 1 / n, s, (1 - 1 / s) / n)
    full = (factors[0][:, None] + factors[2][None, :]) * s[None, :]
    narrow = tuple(f.astype(cp.complex64) for f in factors)
    return LinearStep(delta_z, full.astype(cp.complex64), True, narrow)


def max_error(got, expected):
    """Largest difference over the largest expected amplitude."""
    return float(cp.max(cp.abs(got - expected)) / cp.max(cp.abs(expected)))


def relative_l2(got, expected):
    """Relative L2 distance."""
    return float(cp.linalg.norm(got - expected) / cp.linalg.norm(expected))


def built(n, slots, tile=None):
    """Return the kernels of length n, slots and tile, skipping where the device has none."""
    k = cupy_fused_axis.kernels(n, slots, tile)
    if k is None:
        pytest.skip(f"no kernels of {n} points at {slots} a thread, tile {tile}, here")
    return k


@pytest.mark.parametrize("slots", cuda_tuning.SLOTS)
@pytest.mark.parametrize("n", LENGTHS)
def test_line_pass_is_the_transform(n, slots):
    """line_pass's forward and inverse transforms are cupy.fft's, unnormalized."""
    k = built(n, slots)
    x = random_field((LINES, n))
    forward, inverse = cp.empty_like(x), cp.empty_like(x)
    vacuum = KerrMedium(None, np.array([VACUUM], np.float32))
    k.line_pass(x, forward, None, vacuum, fwd_first=True)
    k.line_pass(x, inverse, None, vacuum, inv=True)
    assert relative_l2(forward, cp.fft.fft(x, axis=-1)) < FFT_RTOL
    assert relative_l2(inverse, n * cp.fft.ifft(x, axis=-1)) < FFT_RTOL


@pytest.mark.parametrize("slots", cuda_tuning.SLOTS)
@pytest.mark.parametrize("n", LENGTHS)
def test_col_pass_propagates_each_column(n, slots):
    """col_pass is ifft(fft(.) x rows) down each column, of each grid."""
    check_col_pass(built(n, slots), n)


@pytest.mark.parametrize("tile", cupy_fused_axis.COLUMN_TILES)
@pytest.mark.parametrize("n", LENGTHS)
def test_col_pass_propagates_each_column_at_each_tile(n, tile):
    """Each tile the tuner may choose gives the same columns, at the most slots."""
    check_col_pass(built(n, max(cuda_tuning.SLOTS), tile), n)


def check_col_pass(k, n):
    """Assert col_pass is ifft(fft(.) x rows) down each column of COLUMN_GRIDS grids."""
    x = random_field((COLUMN_GRIDS, n, N))
    given = x.copy()
    rows = phases(n) / n
    expected = cp.fft.ifft(
        cp.fft.fft(x, axis=COLUMN_AXIS) * rows[:, None] * n, axis=COLUMN_AXIS
    )
    out = cp.empty_like(x)
    k.col_pass(x, out, rows)
    assert relative_l2(out, expected) < FFT_RTOL
    assert bool(cp.all(x == given)), "col_pass wrote its input"


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("axes", [1, 2])
def test_a_plane_wave_turns_by_its_propagator(axes, merged):
    """Without a nonlinearity one Fourier mode gains its propagator's phase per step."""
    backend = CUPY
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    if axes == 1:
        wave = np.exp(2j * np.pi * kx * x[:LINES] / N)
        P = phases(N)
        turn = P[kx] ** STEPS
        seg = line_segment(P / N, cp.asarray(wave.astype(np.complex64)), merged=merged)
    else:
        wave = np.exp(2j * np.pi * (ky * y + kx * x) / N)
        rows, cols = phases(N), phases(N)
        turn = (rows[ky] * cols[kx]) ** STEPS
        seg = grid_segment(
            rows / N**2, cols, cp.asarray(wave.astype(np.complex64)), merged=merged
        )
    out = backend.run_segment(seg)
    assert out is not None, "the segment was not served"
    expected = seg.field * turn
    assert max_error(out, expected) < CLOSED_RTOL


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("axes", [1, 2])
def test_the_kerr_phase_is_g_intensity_z(axes, merged):
    """With an identity propagator a field keeps |A| and turns by g |A|^2 z."""
    backend = CUPY
    shape = (LINES, N) if axes == 1 else (N, N)
    amplitude = cp.asarray(RNG.uniform(0.5, 1.0, shape).astype(np.float32))
    field = amplitude.astype(cp.complex64)
    if axes == 1:
        seg = line_segment(
            cp.full(N, 1 / N, cp.complex64), field, merged=merged, g=KERR
        )
    else:
        ones = cp.ones(N, cp.complex64)
        seg = grid_segment(ones / N**2, ones, field, merged=merged, g=KERR)
    out = backend.run_segment(seg)
    assert out is not None, "the segment was not served"
    expected = field * cp.exp(1j * KERR * amplitude**2 * STEPS * DZ)
    assert max_error(out, expected) < CLOSED_RTOL


@pytest.mark.parametrize("alpha_half", LOSSES)
@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("axes", [1, 2])
def test_a_lossy_field_falls_by_beers_law(axes, merged, alpha_half):
    """Without dispersion, interaction or saturation, |A| falls by exp(-alpha z).

    alpha is alpha_half, the field amplitude's rate; each point keeps its phase.
    """
    shape = (LINES, N) if axes == 1 else (N, N)
    field = random_field(shape)
    ones = cp.ones(N, cp.complex64)
    if axes == 1:
        seg = line_segment(ones / N, field, merged=merged, alpha_half=alpha_half)
    else:
        seg = grid_segment(
            ones / N**2, ones, field, merged=merged, alpha_half=alpha_half
        )
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    expected = field * np.exp(-alpha_half * STEPS * DZ)
    assert max_error(out, expected) < CLOSED_RTOL


def test_more_grids_than_a_launch_takes_are_handed_back(monkeypatch):
    """Grids past the launch's limit go to cuFFT; within it, they are served."""
    monkeypatch.setattr(cupy_backend, "_max_grids", one_grid)
    ones = cp.ones(N, cp.complex64)
    one, two = (
        grid_segment(ones / N**2, ones, random_field((grids, N, N))) for grids in (1, 2)
    )
    assert CUPY.run_segment(one) is not None
    assert CUPY.run_segment(two) is None


def one_grid():
    """Stand for a device whose col_pass launch takes one grid."""
    return 1


@pytest.mark.parametrize(
    ("axes", "per_member"), [(1, False), (1, True), (2, False), (2, True)]
)
def test_a_real_potential_turns_each_point_by_v_z(axes, per_member):
    """With an identity propagator, a real V turns each point by V z, |A| kept.

    One V per member checks that line l reads the potential's line l % its lines.
    """
    backend = CUPY
    shape = (LINES, N) if axes == 1 else (2, N, N)
    v_shape = shape if per_member else shape[1:]
    V = cp.asarray(RNG.uniform(0, POTENTIAL_TURN / (STEPS * DZ), v_shape), cp.float32)
    field = random_field(shape)
    ones = cp.ones(N, cp.complex64)
    if axes == 1:
        seg = line_segment(ones / N, field, V_scaled=V)
    else:
        seg = grid_segment(ones / N**2, ones, field, V_scaled=V)
    out = backend.run_segment(seg)
    assert out is not None, "the segment was not served"
    expected = field * cp.exp(1j * V * STEPS * DZ)
    assert max_error(out, expected) < CLOSED_RTOL


def coherent_state(t):
    """Return the oscillator's coherent state at t, from OSCILLATOR_OFFSET, complex128.

    ``<x|alpha> = pi^-1/4 exp(-(x - X)^2 / 2 + i P x - i X P / 2)``, at
    ``X = x0 cos t``, ``P = -x0 sin t``, turned by the ground energy's ``t / 2``.
    """
    x = (np.arange(N) - N // 2) * OSCILLATOR_SPACING
    X, P = OSCILLATOR_OFFSET * np.cos(t), -OSCILLATOR_OFFSET * np.sin(t)
    shape = -((x - X) ** 2) / 2 + 1j * (P * x - X * P / 2 - t / 2)
    return np.pi**-0.25 * np.exp(shape)


def oscillated(steps):
    """Return the coherent state after OSCILLATOR_TIME in Yoshida steps, natively."""
    dz = OSCILLATOR_TIME / steps
    w1 = 1 / (2 - 2 ** (1 / 3))  # Yoshida's outer weights; the middle one closes
    k = 2 * np.pi * np.fft.fftfreq(N, OSCILLATOR_SPACING)
    linear = tuple(
        LinearStep(
            w * dz,
            cp.asarray((np.expm1(-0.5j * k**2 * w * dz) / N).astype(np.complex64)),
            True,
            None,
        )
        for w in (w1, 1 - 2 * w1, w1)
    )
    x = (np.arange(N) - N // 2) * OSCILLATOR_SPACING
    seg = segment(
        cp.asarray(coherent_state(0.0).astype(np.complex64)),
        linear,
        1,
        splitting=Splitting.YOSHIDA,
        n_steps=steps,
        delta_z=dz,
        V_scaled=cp.asarray(-(x**2) / 2, cp.float32),
    )
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    return out


def test_yoshida_is_fourth_order_natively():
    """Halving the step divides the error by more than 2**YOSHIDA_ORDER."""
    exact = cp.asarray(coherent_state(OSCILLATOR_TIME))
    coarse, fine = (max_error(oscillated(steps), exact) for steps in OSCILLATOR_STEPS)
    assert np.log2(coarse / fine) > YOSHIDA_ORDER


def test_the_field_is_only_read():
    """run_segment returns a new array and leaves the one it was given."""
    backend = CUPY
    field = random_field((N, N))
    given = field.copy()
    ones = cp.ones(N, cp.complex64)
    out = backend.run_segment(grid_segment(ones / N**2, ones, field, g=KERR))
    assert out is not None and out.data.ptr != field.data.ptr
    assert bool(cp.all(field == given))


@pytest.mark.parametrize("callbacks", [True, False], ids=["callbacks", "no callbacks"])
@pytest.mark.parametrize("case", INCREMENTS)
def test_the_passes_add_cufft_s_increment(case, callbacks, monkeypatch):
    """The passes add what ``linear_increment_step`` adds on cuFFT, step by step.

    With or without cuFFT's store callbacks; a sweep's per-member loss on top,
    exp(-alpha z) a member, as both paths' linear steps commute with it.
    """
    shape, axes, alpha_half = INCREMENTS[case]
    if not callbacks:
        monkeypatch.setattr(cupy_backend._CuFFTPlan, "_callback_plan", refuse_callback)
    field = random_field(shape)
    seg = sweep_segment(field, axes, False, alpha_half=alpha_half)
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    (sub,) = seg.linear()
    plan = CUPY.build_fft(shape, tuple(range(-axes, 0)), np.complex64)[0]
    expected = field.copy()
    for _ in range(STEPS):
        CUPY.kernels.linear_increment_step(expected, sub.propagator, plan, True)
    expected *= cp.asarray(np.exp(-np.asarray(alpha_half) * STEPS * DZ), cp.float32)
    assert relative_l2(out, expected) < MAIN_RTOL


def refuse_callback(plan, symbol):
    """Stand for a cuFFT that runs no store callback."""
    return False


def well(simu):
    """Return a real Gaussian well on the solver's grid, float32."""
    r_sq = simu.XX**2 + simu.YY**2
    return (-WELL_DEPTH * np.exp(-r_sq / WELL_WAIST**2)).astype(np.float32)


def sweep_segment(field, axes, merged, **params):
    """Return a Kerr segment over field with its own propagator and these parameters."""
    if axes == 1:
        nx = field.shape[-1]
        return line_segment(phases(nx) / nx, field, merged=merged, **params)
    ny, nx = field.shape[-2:]
    rows = phases(ny) / (ny * nx)
    return grid_segment(rows, phases(nx), field, merged=merged, **params)


def swept_values(shapes):
    """Return each swept parameter, evenly over SWEEP_RANGES, at its shape."""
    return {
        name: np.linspace(*SWEEP_RANGES[name], math.prod(shape)).reshape(shape)
        for name, shape in shapes.items()
    }


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("case", SWEEPS)
def test_a_sweep_steps_each_member_as_a_batch_of_its_values(case, merged):
    """A batch of its own alpha, g and Isat per member is served, bit for bit.

    Member i of the sweep is, to the bit, member i of the batch that shares
    member i's values: line_pass's two builds do the same arithmetic, the
    sweep's on its constants' row.
    """
    shape, axes, shapes = SWEEPS[case]
    field = random_field(shape)
    values = swept_values(shapes)
    seg = sweep_segment(field, axes, merged, **values)
    swept = CUPY.run_segment(seg)
    assert swept is not None, "the sweep was not served"
    batch = shape[: len(shape) - axes]
    for index in np.ndindex(*batch):
        own = {
            name: np.broadcast_to(value, (*batch, *(1,) * axes))[index].item()
            for name, value in values.items()
        }
        alone = CUPY.run_segment(dataclasses.replace(seg, **own))
        assert bool(cp.array_equal(swept[index], alone[index])), f"member {index}"


def grid_medium_segment(case, merged):
    """Return a GRID_MEDIA case's segment with its terms as numbers, and as maps."""
    shape, axes, map_shape = GRID_MEDIA[case]
    values = {"alpha_half": LOSSES[0], "g": KERR, "Isat": GRID_ISAT}
    number = sweep_segment(random_field(shape), axes, merged, **values)
    maps = {name: cp.full(map_shape, v, cp.float32) for name, v in values.items()}
    return number, dataclasses.replace(number, **maps)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("case", GRID_MEDIA)
def test_a_grid_medium_of_one_value_steps_as_the_number(case, merged):
    """Maps of one value step to the bit as that value as a number."""
    number, grid = grid_medium_segment(case, merged)
    stepped, from_number = CUPY.run_segment(grid), CUPY.run_segment(number)
    assert stepped is not None and from_number is not None
    assert bool(cp.array_equal(stepped, from_number))


def as_map(value, shape, axes):
    """Return a term as a float64 map: its own lead, as the batch's last axes, by the grid.

    A broadcast view, so neither float32 nor contiguous: the backend makes it both.
    """
    lead = np.ndim(value) - axes if np.ndim(value) > axes else 0
    batch = shape[: len(shape) - axes]
    extent = (
        *(batch[len(batch) - lead :] if lead else ()),
        *shape[len(shape) - axes :],
    )
    return cp.broadcast_to(cp.asarray(value, cp.float64), extent)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("case", SWEEPS)
def test_maps_of_a_sweeps_values_step_as_the_sweep(case, merged):
    """Each term as a map of its member's value steps, to the bit, as the sweep.

    The maps' leads differ (a swept term's own, none for the others, one more axis
    of length 1 on g's) and the potential has none: each reads its own line.
    """
    shape, axes, shapes = SWEEPS[case]
    field = random_field(shape)
    V = cp.asarray(
        RNG.uniform(0, POTENTIAL_TURN / (STEPS * DZ), shape[len(shape) - axes :]),
        cp.float32,
    )
    sweep = sweep_segment(field, axes, merged, V_scaled=V, **swept_values(shapes))
    terms = {name: getattr(sweep, name) for name in ("alpha_half", "g", "Isat")}
    maps = {name: as_map(value, shape, axes) for name, value in terms.items()}
    maps["g"] = maps["g"][None]
    stepped = CUPY.run_segment(dataclasses.replace(sweep, **maps))
    from_sweep = CUPY.run_segment(sweep)
    assert stepped is not None and from_sweep is not None
    assert bool(cp.array_equal(stepped, from_sweep))


def test_a_loss_map_across_the_solved_limit_steps_each_half_as_its_value():
    """A line's loss map of LOSSES' two values, a half each, steps each half as its value.

    The halves take nlse_nonlinear_element's two branches inside one block; under
    an identity propagator each point steps alone.
    """
    field = random_field((LINES, N))
    identity = cp.ones(N, cp.complex64) / N
    medium = {"g": KERR, "Isat": GRID_ISAT}
    maps = {name: cp.full(N, value, cp.float32) for name, value in medium.items()}
    maps["alpha_half"] = cp.repeat(cp.asarray(LOSSES, cp.float32), N // 2)
    stepped = CUPY.run_segment(line_segment(identity, field, **maps))
    assert stepped is not None, "the segment was not served"
    for half, loss in zip(
        (np.s_[:, : N // 2], np.s_[:, N // 2 :]), LOSSES, strict=True
    ):
        alone = CUPY.run_segment(
            line_segment(identity, field, alpha_half=loss, **medium)
        )
        assert relative_l2(stepped[half], alone[half]) < MAIN_RTOL, f"alpha_half {loss}"


def sweep_solver(potential=None):
    """Return NLSE on N x N, n2 and alpha one per member of SWEEP_FACTORS."""
    factors = SWEEP_FACTORS.reshape(-1, 1, 1)
    simu = grid_solver(potential)
    simu.n2 = simu.n2 * factors
    simu.alpha = SWEEP_ALPHA * factors
    return simu


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(
    ("splitting", "potential"),
    [
        (Splitting.LIE, None),
        (Splitting.STRANG, None),
        (Splitting.YOSHIDA, None),
        (Splitting.LIE, well),
    ],
    ids=["Lie", "Strang", "Yoshida", "Lie, a well"],
)
def test_a_parameter_sweep_takes_the_passes_and_matches_cufft(
    splitting, potential, monkeypatch
):
    """NLSE with its own n2 and alpha per member gives cuFFT's per-member field."""
    simu = grid_solver()
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    field = np.stack([beam] * len(SWEEP_FACTORS))
    make_solver = functools.partial(sweep_solver, potential)
    native, cufft = solver_runs(make_solver, field, splitting, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def chi_arguments(tables):
    """Return a Segment's chi of `tables` placeholder tables, one per row."""
    table = cp.ones((tables, CHI_POINTS_PER_DECADE), cp.float32)
    return (table, cp.ones(tables, cp.float32), 0.0, 1.0, cp.zeros(1, cp.float32))


def declined_cases():
    """Segments the fused-axis step hands back, each with why."""
    ones = cp.ones(N, cp.complex64)
    line = line_segment(ones / N, random_field((LINES, N)))
    other = cp.ones((LINES + 1, N), cp.float32)  # lines that are not the batch's
    grid = grid_segment(ones / N**2, ones, random_field((N, N)))
    full = grid.linear()[0].propagator
    pair = random_field((2, N, N))
    return {
        "complex128": dataclasses.replace(grid, field=grid.field.astype(cp.complex128)),
        "a complex potential": dataclasses.replace(
            grid, V_scaled=cp.ones((N, N), cp.complex64)
        ),
        "a potential of other lines": dataclasses.replace(line, V_scaled=other),
        "a potential of another grid": dataclasses.replace(
            grid, V_scaled=cp.ones((N, N // 2), cp.float32)
        ),
        # The solver leaves splitting at its default in an RK4 run.
        "RK4 on a grid": dataclasses.replace(grid, method=Method.RK4),
        "RK4 on lines": dataclasses.replace(line, method=Method.RK4),
        "a length outside LENGTHS": line_segment(
            cp.ones(64, cp.complex64), random_field((LINES, 64))
        ),
        "three axes": dataclasses.replace(
            grid, field=cp.zeros((2, N, N), cp.complex64), transform_axes=3
        ),
        "g along the line": dataclasses.replace(line, g=np.full(N, KERR)),
        # The solver spreads all three terms or none (NLSE._medium): one alone
        # is not its medium.
        "one term on the grid": dataclasses.replace(
            grid, g=cp.full((N, N), KERR, cp.float32)
        ),
        # It does not broadcast to the field.
        "a map of other members": dataclasses.replace(
            grid,
            field=cp.zeros((2, 3, N, N), cp.complex64),
            g=cp.full((N, N), KERR, cp.float32),
            Isat=cp.full((N, N), GRID_ISAT, cp.float32),
            alpha_half=cp.zeros((3, 1, N, N), cp.float32),
        ),
        # Its imaginary part would be dropped.
        "a complex map": dataclasses.replace(
            grid,
            field=cp.zeros((2, 3, N, N), cp.complex64),
            g=cp.full((2, 1, N, N), KERR, cp.complex64),
            Isat=cp.full((N, N), GRID_ISAT, cp.float32),
            alpha_half=cp.zeros((N, N), cp.float32),
        ),
        "no factors": dataclasses.replace(
            grid, linear=lambda: (LinearStep(DZ, full, True, None),)
        ),
        # The product's two factors: the passes add the increment's three.
        "two factors": dataclasses.replace(
            grid, linear=lambda: (LinearStep(DZ, full, True, (ones / N**2, ones)),)
        ),
        # The passes fold 1/N into the propagator; one without it is not theirs.
        "a normalized inverse on a grid": dataclasses.replace(
            grid,
            linear=lambda: (LinearStep(DZ, full, False, (ones / N**2, ones)),),
        ),
        "a normalized inverse on lines": dataclasses.replace(
            line, linear=lambda: (LinearStep(DZ, ones / N, False, None),)
        ),
        "a non-local response": dataclasses.replace(grid, nl_response=ones),
        "no steps": dataclasses.replace(grid, n_steps=0),
        # Never stepped: the tables' values are not read.
        "a chi pair": dataclasses.replace(
            line,
            chi=chi_arguments(1),
            coupling=Coupling(0.0, 0.0, np.inf, None, 0.0, 0.0, 0.0),
        ),
        # The coupled step's constants are one per pair.
        "a pair's constant on the grid": pair_segment(
            still(2), pair, {"g12": cp.full((N, N), KERR, cp.float32)}
        ),
        "a pair's complex potential": pair_segment(
            still(2), pair, {"V_scaled": cp.ones((N, N), cp.complex64)}
        ),
        "three components": pair_segment(still(2), random_field((3, N, N)), {}),
        # as a coupled solver's own propagator that is not separable
        "a pair with no factors": dataclasses.replace(
            pair_segment(still(2), pair, {}),
            linear=lambda: (LinearStep(DZ, cp.stack([full] * 2), True, None),),
        ),
        "chi tables of other members": dataclasses.replace(
            line, chi=chi_arguments(LINES + 1)
        ),
        # Only the polariton passes add a drive.
        "a driven pair of separable propagators": pair_segment(
            still(2), pair, {}, drive=mode_drive()[0]
        ),
        "a driven field": dataclasses.replace(grid, drive=mode_drive()[0]),
        "two members' excitons on one pair": dataclasses.replace(
            pair_segment(still(2), pair, {}),
            linear=lambda: (
                LinearStep(DZ, cp.stack([full] * 2), True, ((np.zeros(2),), None)),
            ),
        ),
    }


DECLINED = (
    "complex128",
    "a complex potential",
    "a potential of other lines",
    "a potential of another grid",
    "RK4 on a grid",
    "RK4 on lines",
    "a length outside LENGTHS",
    "three axes",
    "g along the line",
    "one term on the grid",
    "a map of other members",
    "a complex map",
    "no factors",
    "two factors",
    "a normalized inverse on a grid",
    "a normalized inverse on lines",
    "a non-local response",
    "no steps",
    "a chi pair",
    "a pair's constant on the grid",
    "a pair's complex potential",
    "three components",
    "a pair with no factors",
    "chi tables of other members",
    "a driven pair of separable propagators",
    "a driven field",
    "two members' excitons on one pair",
)


@pytest.mark.parametrize("case", DECLINED)
def test_what_it_does_not_serve_is_handed_back(case):
    """Each case the step cannot run returns None, for cuFFT to step."""
    assert CUPY.run_segment(declined_cases()[case]) is None


def solver_runs(make_solver, field, splitting, monkeypatch, **run):
    """Return (native, cuFFT) fields of STEPS steps, the native one checked taken.

    ``run`` holds what out_field takes besides.
    """
    monkeypatch.setattr(fused_axis, "_warn_fused_axis_failure", fail_on_hand_back)
    taken = []
    results = []
    for hook in (functools.partialmethod(spy, taken=taken), hand_back):
        monkeypatch.setattr(CUPYBackend, "open_segment", hook)
        simu = make_solver()
        out = simu.out_field(
            field, STEPS * DZ, delta_z=DZ, splitting=splitting, verbose=False, **run
        )
        results.append(cp.asarray(out))
    assert taken and all(taken), "the native step was not taken"
    return results


def fail_on_hand_back(error):
    """Fail the test where a fused-axis pass handed its step back to cuFFT."""
    raise AssertionError(f"a fused-axis pass failed: {error}")


def spy(backend, seg, *, taken):
    """Open the segment natively, noting whether the step was taken."""
    stepper = SERVE(backend, seg)
    taken.append(stepper is not None)
    return stepper


def hand_back(backend, seg):
    """Decline every segment: cuFFT steps it."""
    return None


def grid_solver(potential=None, grid=(N, N), **medium):
    """Return NLSE on a (NY, NX) grid, with the potential a function of it gives."""
    simu = NLSE(
        power=1.05,
        window=8e-3,
        V=None,
        L=10e-3,
        NX=grid[1],
        NY=grid[0],
        backend="CUPY",
        **{"alpha": 0.0, "n2": N2, "Isat": ISAT, **medium},
    )
    if potential is not None:
        simu.V = potential(simu)
    return simu


def line_solver(**medium):
    """Return NLSE_1d on N points."""
    return NLSE_1d(
        power=1.05,
        window=8e-3,
        V=None,
        L=10e-3,
        NX=N,
        backend="CUPY",
        **{"alpha": 0.0, "n2": N2, "Isat": ISAT, **medium},
    )


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("potential", [None, well], ids=["no V", "a well"])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_a_2d_run_matches_cufft(splitting, potential, monkeypatch):
    """NLSE on 256^2 gives cuFFT's field, within float32 round-off."""
    simu = grid_solver()
    field = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    make_solver = functools.partial(grid_solver, potential)
    native, cufft = solver_runs(make_solver, field, splitting, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


# The wide grid's finer step caps DZ, and says so: both paths take the same steps.
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("grid", NON_SQUARE, ids=["wide", "tall"])
def test_a_non_square_run_matches_cufft(grid, monkeypatch):
    """NLSE on N x 4N and 4N x N gives cuFFT's field: rows and columns not swapped."""
    make_solver = functools.partial(grid_solver, None, grid)
    simu = make_solver()
    field = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    native, cufft = solver_runs(make_solver, field, Splitting.LIE, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


# (splitting, potential, grid, members) of a solver run in a grid medium.
GRID_MEDIUM_RUNS = {
    "Lie": (Splitting.LIE, None, (N, N), 0),
    "Strang": (Splitting.STRANG, None, (N, N), 0),
    "Yoshida": (Splitting.YOSHIDA, None, (N, N), 0),
    "a well": (Splitting.LIE, well, (N, N), 0),
    "wide": (Splitting.LIE, None, NON_SQUARE[0], 0),
    "tall": (Splitting.LIE, None, NON_SQUARE[1], 0),
    "a batch": (Splitting.LIE, None, (N, N), 3),
}


def grid_medium(grid, members):
    """Return the keywords of a medium on the grid: n2 along x, alpha along y, Isat."""
    ny, nx = grid
    ramp = functools.partial(np.linspace, *RAMP)
    n2 = N2 * ramp(nx)
    if members:
        n2 = n2 * ramp(members).reshape(-1, 1, 1)
    return {
        "n2": n2,
        "alpha": SWEEP_ALPHA * ramp(ny)[:, None],
        "Isat": ISAT * ramp(ny * nx).reshape(ny, nx),
    }


@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA")
@pytest.mark.parametrize("case", GRID_MEDIUM_RUNS)
def test_a_grid_medium_takes_the_passes_and_matches_cufft(case, monkeypatch):
    """NLSE with alpha, n2 and Isat on the grid gives cuFFT's field."""
    splitting, potential, grid, members = GRID_MEDIUM_RUNS[case]
    make_solver = functools.partial(
        grid_solver, potential, grid, **grid_medium(grid, members)
    )
    simu = make_solver()
    field = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    if members:
        field = np.stack([field] * members)
    native, cufft = solver_runs(make_solver, field, splitting, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def test_a_map_inside_the_batch_takes_the_passes_and_matches_cufft(monkeypatch):
    """One n2 map per outer member, shared by the inner ones, gives cuFFT's field."""
    outer, inner = INNER_BATCH
    ramp = functools.partial(np.linspace, *RAMP)
    n2 = N2 * ramp(N) * ramp(outer).reshape(-1, 1, 1, 1) * np.ones((N, 1))
    make_solver = functools.partial(grid_solver, n2=n2)
    simu = make_solver()
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    field = (
        beam
        * ramp(inner).astype(np.float32).reshape(-1, 1, 1)
        * np.ones((outer, 1, 1, 1), np.complex64)
    )
    native, cufft = solver_runs(make_solver, field, Splitting.LIE, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def inner_batched_well(simu):
    """Return one well per outer member of INNER_BATCH, shared by the inner ones."""
    depths = np.linspace(*RAMP, INNER_BATCH[0], dtype=np.float32).reshape(-1, 1, 1, 1)
    return depths * well(simu)


@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("in_grid_medium", [False, True])
def test_a_potential_inside_the_batch_takes_the_passes_and_matches_cufft(
    in_grid_medium, monkeypatch
):
    """A potential per outer member, in a scalar or a grid medium, gives cuFFT's field."""
    outer, inner = INNER_BATCH
    medium = grid_medium((N, N), 0) if in_grid_medium else {}
    make_solver = functools.partial(grid_solver, inner_batched_well, **medium)
    simu = make_solver()
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / 2e-3**2).astype(np.complex64)
    field = (
        beam
        * np.linspace(*RAMP, inner, dtype=np.float32).reshape(-1, 1, 1)
        * np.ones((outer, 1, 1, 1), np.complex64)
    )
    native, cufft = solver_runs(make_solver, field, Splitting.LIE, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def test_a_1d_grid_medium_takes_the_pass_and_matches_cufft(monkeypatch):
    """NLSE_1d with n2 along the line gives cuFFT's field."""
    make_solver = functools.partial(line_solver, n2=N2 * np.linspace(*RAMP, N))
    line = np.exp(-(make_solver().X ** 2) / 2e-3**2).astype(np.complex64)
    native, cufft = solver_runs(make_solver, line, Splitting.LIE, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_a_batch_of_lines_matches_cufft(splitting, monkeypatch):
    """NLSE_1d on LINES lines of 256 gives cuFFT's field, within float32 round-off."""
    simu = line_solver()
    line = np.exp(-(simu.X**2) / 2e-3**2).astype(np.complex64)
    field = np.ascontiguousarray(np.broadcast_to(line, (LINES, N)))
    native, cufft = solver_runs(line_solver, field, splitting, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def chi_table(alphas=(CHI_ALPHA,)):
    """Return the Kerr table of each loss in alphas, stacked where several."""
    k = 2 * np.pi / WAVELENGTH
    low, high = CHI_DECADES
    grid = np.logspace(low, high, (high - low) * CHI_POINTS_PER_DECADE + 1)
    tables = [
        ChiTable.from_arrays(
            grid,
            (2 * CHI_N2 * grid + 1j * alpha / k) / (1 + grid / CHI_ISAT),
            1j * alpha / k,
            wavelength=WAVELENGTH,
            points_per_decade=CHI_POINTS_PER_DECADE,
        )
        for alpha in alphas
    ]
    if len(tables) == 1:
        return tables[0]
    else:
        return ChiTable(
            ln_intensity_min=tables[0].ln_intensity_min,
            ln_step=tables[0].ln_step,
            chi=np.stack([t.chi for t in tables]),
            chi_zero=np.stack([t.chi_zero for t in tables]),
            wavelength=WAVELENGTH,
        )


def chi_solver(potential=None, axes=2, backend="CUPY", alphas=(CHI_ALPHA,)):
    """Return NLSE (axes 2) or NLSE_1d on N points a side, in the chi medium."""
    shape = {"NX": N, "NY": N} if axes == 2 else {"NX": N}
    cls = NLSE if axes == 2 else NLSE_1d
    simu = cls(
        alpha=0.0,
        power=1.05,
        window=8e-3,
        n2=0.0,
        V=None,
        L=10e-3,
        wvl=WAVELENGTH,
        backend=backend,
        **shape,
    )
    simu.chi = chi_table(alphas)
    if potential is not None:
        simu.V = potential(simu)
    return simu


def chi_beam(simu, members=()):
    """Return a Gaussian beam on the solver's grid, complex64, members of it."""
    r_sq = simu.X**2 if isinstance(simu, NLSE_1d) else simu.XX**2 + simu.YY**2
    beam = np.exp(-r_sq / 2e-3**2).astype(np.complex64)
    return np.ascontiguousarray(np.broadcast_to(beam, (*members, *beam.shape)))


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("potential", [None, well], ids=["no V", "a well"])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_a_chi_run_in_the_passes_matches_the_cpu(splitting, potential, monkeypatch):
    """A chi(I) run on 256^2, stepped in the passes, is CPU's, its peak too."""
    taken = []
    monkeypatch.setattr(
        CUPYBackend, "open_segment", functools.partialmethod(spy, taken=taken)
    )
    simus = [chi_solver(potential, backend=name) for name in ("CUPY", "CPU")]
    fused, cpu = (
        cp.asnumpy(
            simu.out_field(
                chi_beam(simu),
                STEPS * DZ,
                delta_z=DZ,
                splitting=splitting,
                verbose=False,
            )
        )
        for simu in simus
    )
    assert taken and all(taken), "the passes did not step the chi run"
    assert np.linalg.norm(fused - cpu) / np.linalg.norm(cpu) < CHI_CPU_RTOL
    peaks = [simu.chi_max_intensity for simu in simus]
    if splitting is Splitting.YOSHIDA:
        # Its joined N(a) N(b) reads one field where the CPU's reads two; a
        # backward Strang run reads fewer too (7e-4 under CPU's peak, measured).
        assert peaks[0] <= peaks[1] * (1 + CHI_CPU_RTOL)
    else:
        assert peaks[0] == pytest.approx(peaks[1], rel=CHI_CPU_RTOL)


@pytest.mark.parametrize("axes", [1, 2])
def test_a_nan_wins_a_chi_run_s_peak_in_the_passes(axes, monkeypatch):
    """One NaN point makes the passes' peak NaN, as on CPU."""
    taken = []
    monkeypatch.setattr(
        CUPYBackend, "open_segment", functools.partialmethod(spy, taken=taken)
    )
    simu = chi_solver(axes=axes)
    beam = chi_beam(simu).copy()  # a broadcast view is read-only
    beam[(3,) * axes] = np.nan
    simu.out_field(beam, STEPS * DZ, delta_z=DZ, verbose=False)
    assert taken and all(taken), "the passes did not step the chi run"
    assert np.isnan(simu.chi_max_intensity)


@pytest.mark.parametrize("axes", [1, 2])
def test_a_table_per_member_matches_cufft(axes, monkeypatch):
    """Each member's lines read their own table: (LINES,) tables, one per member."""
    alphas = tuple(CHI_ALPHA * (1 + m) for m in range(LINES))
    make_solver = functools.partial(chi_solver, None, axes, alphas=alphas)
    field = chi_beam(make_solver(), (LINES,))
    native, cufft = solver_runs(make_solver, field, Splitting.STRANG, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL


def switch_on_a_well(simu, A, z, i):
    """Set a real well halfway through the run: the segment reopens on it."""
    if i == STEPS // 2:
        simu.set_medium(well(simu))


def test_a_callback_set_medium_reopens_a_chi_run_in_the_passes(monkeypatch):
    """A callback's set_medium reopens the passes on the new potential."""
    taken = []
    results = []
    for hook in (functools.partialmethod(spy, taken=taken), hand_back):
        monkeypatch.setattr(CUPYBackend, "open_segment", hook)
        simu = chi_solver()
        out = simu.out_field(
            chi_beam(simu),
            STEPS * DZ,
            delta_z=DZ,
            verbose=False,
            callback=switch_on_a_well,
        )
        results.append(cp.asarray(out))
    assert len(taken) == 2 and all(taken), taken
    assert relative_l2(*results) < MAIN_RTOL


def test_the_tuned_slots_are_measured_once(tmp_path, monkeypatch):
    """The first run measures and caches the slots and tile; the next reads them back.

    The narrowest tile is timed fastest, so the tile returned is the measured
    one, not the widest kernels() defaults to.
    """
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    monkeypatch.setattr(cuda_tuning, "_fastest", narrowest_tile_wins)
    narrowest = cupy_fused_axis.COLUMN_TILES[-1]
    first = cuda_tuning.slots((COLUMN_GRIDS, N, N), 2, CUPY._fused_axis)
    assert set(first[:2]) <= set(cuda_tuning.SLOTS) and first[3] is True
    assert first[2] == narrowest != cupy_fused_axis.column_tiles(N, first[1])[0]
    entries = json.loads((tmp_path / "cuda_tuning.json").read_text())["entries"]
    assert [e["tile"] for e in entries.values()] == [narrowest]
    cuda_tuning._SETTLED.clear()  # as a new process
    monkeypatch.setattr(cuda_tuning, "_measured", refuse_to_measure)
    assert cuda_tuning.slots((COLUMN_GRIDS, N, N), 2, CUPY._fused_axis) == first


@pytest.mark.parametrize("stale", ["no tile", "version 1", "a tile past the device"])
def test_a_grid_entry_without_a_fitting_tile_is_measured_again(
    stale, tmp_path, monkeypatch
):
    """A plane's entry of an older version, with no tile or one that no longer fits.

    Each is measured over, and the tile chosen is one the device fits.
    """
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    shape = (COLUMN_GRIDS, N, N)
    key = cuda_tuning._cache_key(shape, 2, potential=False, stepped=Stepped.FIELD)
    widest = cupy_fused_axis.COLUMN_TILES[0]
    untuned = cuda_tuning.UNTUNED
    entry = cuda_tuning._entry((untuned, untuned, widest, True))
    version = cuda_tuning.CACHE_VERSION
    if stale == "no tile":
        del entry["tile"]
    elif stale == "version 1":
        version = "1"
    else:  # and no kernels kept from before, of the widest tile
        monkeypatch.setattr(cupy_fused_axis, "_KERNELS", {})
        monkeypatch.setattr(
            cupy_fused_axis,
            "column_tiles",
            functools.partial(but_the_widest, tiles=cupy_fused_axis.column_tiles),
        )
    (tmp_path / "cuda_tuning.json").write_text(
        json.dumps({"version": version, "entries": {key: entry}})
    )
    measured = []
    monkeypatch.setattr(
        cuda_tuning,
        "_measured",
        functools.partial(counted, calls=measured, measure=cuda_tuning._measured),
    )
    _, column, tile, serve = cuda_tuning.slots(shape, 2, CUPY._fused_axis)
    assert measured == [shape]
    assert tile in cupy_fused_axis.column_tiles(N, column) and serve is True


def test_a_malformed_entry_is_measured_again(tmp_path, monkeypatch):
    """An entry ``_entry`` could not have made is measured over."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    shape = (LINES, N)
    key = cuda_tuning._cache_key(shape, 1, potential=False, stepped=Stepped.FIELD)
    entry = {
        "line": 3,
        "column": None,
        "serve": True,
        "timestamp": "2026-01-01T00:00:00",
    }
    (tmp_path / "cuda_tuning.json").write_text(
        json.dumps({"version": cuda_tuning.CACHE_VERSION, "entries": {key: entry}})
    )
    measured = []
    monkeypatch.setattr(
        cuda_tuning,
        "_measured",
        functools.partial(counted, calls=measured, measure=cuda_tuning._measured),
    )
    line, column, tile, serve = cuda_tuning.slots(shape, 1, CUPY._fused_axis)
    assert measured == [shape]
    assert line in cuda_tuning.SLOTS and column is None and tile is None
    assert type(serve) is bool


def test_a_shape_cufft_steps_faster_is_handed_back(monkeypatch):
    """Where the tuner found cuFFT's path faster, run_segment returns None."""
    monkeypatch.setattr(cuda_tuning, "slots", cufft_wins)
    ones = cp.ones(N, cp.complex64)
    seg = line_segment(ones / N, random_field((LINES, N)))
    assert CUPY.run_segment(seg) is None


def test_a_pass_that_fails_to_build_is_warned_once_and_handed_back(
    tmp_path, monkeypatch
):
    """NVRTC refusing the passes leaves each run to cuFFT, warned about once."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cupy_fused_axis, "NVRTC_OPTIONS", ("--no-such-option",))
    monkeypatch.setattr(cupy_fused_axis, "_KERNELS", {})
    monkeypatch.setattr(fused_axis, "_WARNED", set())
    ones = cp.ones(N, cp.complex64)
    seg = line_segment(ones / N, random_field((LINES, N)))
    with pytest.warns(UserWarning, match="fused-axis passes failed"):
        assert CUPY.run_segment(seg) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert CUPY.run_segment(seg) is None


def test_a_run_out_of_memory_is_warned_once_and_handed_back(monkeypatch):
    """A pass that cannot allocate leaves the run to cuFFT, the field exact."""
    monkeypatch.setattr(cuda_tuning, "slots", fused_wins)
    monkeypatch.setattr(cupy_fused_axis.FusedAxisKernels, "line_pass", out_of_memory)
    monkeypatch.setattr(fused_axis, "_WARNED", set())
    field = random_field(N).get()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        native = line_solver().out_field(field, STEPS * DZ, delta_z=DZ, verbose=False)
    failed = [w for w in caught if "fused-axis passes failed" in str(w.message)]
    assert len(failed) == 1
    monkeypatch.setattr(CUPYBackend, "open_segment", hand_back)
    cufft = line_solver().out_field(field, STEPS * DZ, delta_z=DZ, verbose=False)
    assert cp.array_equal(cp.asarray(native), cp.asarray(cufft))


def test_a_pass_that_fails_to_build_is_built_once(tmp_path, monkeypatch):
    """NVRTC is asked once for each kernel, however many runs follow."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cupy_fused_axis, "NVRTC_OPTIONS", ("--no-such-option",))
    monkeypatch.setattr(cupy_fused_axis, "_KERNELS", {})
    attempts = []
    monkeypatch.setattr(
        cupy_fused_axis.FusedAxisKernels,
        "_build",
        functools.partialmethod(attempted, attempts=attempts),
    )
    ones = cp.ones(N, cp.complex64)
    seg = line_segment(ones / N, random_field((LINES, N)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(FAILED_RUNS):
            assert CUPY.run_segment(seg) is None
    assert attempts
    assert len(attempts) == len(set(attempts)), attempts


def refusing_late_builds(kernels, name, defines, *, attempts, refused):
    """Build a kernel, the one of the ``refused`` define refused and counted."""
    define, value = refused
    if defines.get(define) == value:
        attempts.append((name, *defines.items()))
        raise RuntimeError(f"no build of {define} {value!r}")
    else:
        return BUILD(kernels, name, defines)


# A kernel built late, by the define and value that tell it.
LATE_BUILDS = {
    "a sweep": ("MEDIUM_", FusedAxisMedium.SWEEP),
    "a grid medium": ("MEDIUM_", FusedAxisMedium.GRID),
    "a pair": ("PAIR_", 1),
    "a polariton": ("POLARITON_", 1),
}


@pytest.mark.parametrize("late", LATE_BUILDS)
def test_a_late_build_that_fails_is_built_once(late, monkeypatch):
    """A run whose own pass does not build goes to cuFFT, asked once."""
    attempts = []
    monkeypatch.setattr(cuda_tuning, "slots", fused_wins)
    monkeypatch.setattr(cupy_fused_axis, "_KERNELS", {})
    monkeypatch.setattr(
        cupy_fused_axis.FusedAxisKernels,
        "_build",
        functools.partialmethod(
            refusing_late_builds, attempts=attempts, refused=LATE_BUILDS[late]
        ),
    )
    if late == "a sweep":
        shape, axes, shapes = SWEEPS["lines"]
        seg = sweep_segment(random_field(shape), axes, False, **swept_values(shapes))
    elif late == "a grid medium":
        seg = grid_medium_segment("lines", False)[1]
    elif late == "a pair":
        seg = pair_segment(still(1), random_field((2, N)), {})
    else:
        seg = polariton_segment(np.ones(1), phases((N, N)), random_field((2, N, N)), {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(FAILED_RUNS):
            assert CUPY.run_segment(seg) is None
    assert attempts
    assert len(attempts) == len(set(attempts)), attempts


@pytest.mark.parametrize("potential", [False, True], ids=["no V", "a potential"])
def test_a_plane_and_a_batch_of_lines_of_one_shape_keep_apart(
    potential, tmp_path, monkeypatch
):
    """(n, N) as a plane and as n lines of N are two entries, each read back.

    So are the same shape with a potential, which the passes read every step, and
    two lines as a coupled pair.
    """
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    plane, pair = (N, N), (2, N)
    asked = (
        (plane, 2, False, Stepped.FIELD),
        (plane, 1, False, Stepped.FIELD),
        (plane, 1, potential, Stepped.FIELD),
        (pair, 1, potential, Stepped.FIELD),
        (pair, 1, potential, Stepped.PAIR),
    )
    chosen = [ask_slots(*a) for a in asked]
    assert chosen[0][1] in cuda_tuning.SLOTS and chosen[1][1] is None
    entries = json.loads((tmp_path / "cuda_tuning.json").read_text())["entries"]
    assert len(entries) == len(set(asked))
    cuda_tuning._SETTLED.clear()  # as a new process
    monkeypatch.setattr(cuda_tuning, "_measured", refuse_to_measure)
    again = [ask_slots(*a) for a in asked]
    assert again == chosen


def ask_slots(shape, axes, potential, stepped):
    """Return the tuner's choice for a run."""
    device = CUPY._fused_axis
    return cuda_tuning.slots(shape, axes, device, potential=potential, stepped=stepped)


@pytest.mark.parametrize("why", ["forced", "uncached"])
def test_a_shape_is_measured_once_a_process(why, tmp_path, monkeypatch):
    """Forced or with no cache file, a shape is measured once, not every run."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    if why == "forced":
        monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    else:
        monkeypatch.setattr(cuda_tuning.tuning_cache, "cache_path", no_cache_path)
    measured = []
    monkeypatch.setattr(
        cuda_tuning,
        "_measured",
        functools.partial(counted, calls=measured, measure=cuda_tuning._measured),
    )
    first = cuda_tuning.slots((LINES, N), 1, CUPY._fused_axis)
    assert cuda_tuning.slots((LINES, N), 1, CUPY._fused_axis) == first
    assert measured == [(LINES, N)]


def cufft_wins(shape, axes, device, *, potential, stepped):
    """Stand for a tuner that found cuFFT's path faster."""
    return cuda_tuning.UNTUNED, None, None, False


def fused_wins(shape, axes, device, *, potential, stepped):
    """Stand for a tuner that found the fused-axis passes faster."""
    column = cuda_tuning.UNTUNED if axes == 2 else None
    return cuda_tuning.UNTUNED, column, None, True


def narrowest_tile_wins(built, launch_of):
    """Find the last candidate fastest: the narrowest tile, and the fewest slots."""
    return list(built)[-1]


def but_the_widest(n, slots, *, tiles):
    """Stand for a device the widest tile no longer fits."""
    return tiles(n, slots)[1:]


def out_of_memory(*args, **kwargs):
    """Fail as a pass whose output the device has no room for."""
    raise cp.cuda.memory.OutOfMemoryError(OOM_BYTES, 0, 0)


def attempted(kernels, name, defines, *, attempts):
    """Note the kernel, then build it."""
    attempts.append((name, *defines.items()))
    return BUILD(kernels, name, defines)


def counted(shape, axes, device, *, calls, measure, **kind):
    """Note the shape, then measure it."""
    calls.append(shape)
    return measure(shape, axes, device, **kind)


def no_cache_path(get_path, label):
    """Stand for a cache directory that cannot be made."""
    return None


def refuse_to_measure(shape, axes, device, *, potential, stepped):
    """Fail where the cache should have answered."""
    raise AssertionError(f"measured {shape} again")


def test_runs_of_a_segment_match_one_run():
    """Runs of 1, 4 and 2 steps, opened and closed in turn, give one run's field."""
    ones = cp.ones(N, cp.complex64)
    field = random_field((N, N))
    seg = grid_segment(ones / N**2, ones, field, g=KERR, n_steps=CALLBACK_RUNS)
    one = CUPY.run_segment(seg)
    stepper = CUPY.open_segment(seg)
    out = stepper.advance(field, 1, opening=True, closing=False)
    out = stepper.advance(out, 4, opening=False, closing=False)
    result = stepper.advance(out, 2, opening=False, closing=True)
    assert cp.array_equal(result, one)


def test_a_stepper_refuses_a_second_open():
    """A run cannot open on a stepper whose run is open."""
    ones = cp.ones(N, cp.complex64)
    seg = grid_segment(ones / N**2, ones, random_field((N, N)), g=KERR, n_steps=3)
    stepper = CUPY.open_segment(seg)
    out = stepper.advance(seg.field, 1, opening=True, closing=False)
    with pytest.raises(ValueError):
        stepper.advance(out, 1, opening=True, closing=False)


def test_lie_callback_runs_give_one_run():
    """CALLBACK_RUNS Lie runs of one step, opened and closed, give one run's field."""
    assert cp.array_equal(*callback_runs_and_one_run(Splitting.LIE))


@pytest.mark.parametrize("splitting", [Splitting.STRANG, Splitting.YOSHIDA])
def test_callback_runs_match_one_run_to_rounding(splitting):
    """CALLBACK_RUNS runs of one step, each opened and closed, match one run."""
    assert relative_l2(*callback_runs_and_one_run(splitting)) <= CALLBACK_RUNS_RTOL


def callback_runs_and_one_run(splitting):
    """Return the field CALLBACK_RUNS opened-and-closed runs give, and one run's."""
    ones = cp.ones(N, cp.complex64)
    seg = grid_segment(
        ones / N**2,
        ones,
        random_field((N, N)),
        g=KERR,
        n_steps=CALLBACK_RUNS,
        splitting=splitting,
    )
    one = CUPY.run_segment(seg)
    stepper = CUPY.open_segment(seg)
    field = seg.field
    for _ in range(CALLBACK_RUNS):
        field = stepper.advance(field, 1, opening=True, closing=True)
    return field, one


def test_a_retargeted_stepper_matches_one_opened_on_the_new_step():
    """A stepper retargeted to a new step size, and back, matches each run alone."""
    ones = cp.ones(N, cp.complex64)
    field = random_field((N, N))
    first = grid_segment(ones / N**2, ones, field, g=KERR)
    turned = cp.exp(1j * cp.asarray(RNG.uniform(0, 2 * np.pi, N))).astype(cp.complex64)
    second = segment(
        field,
        (grid_step(ones / N**2, turned, DZ / 2),),
        2,
        g=KERR,
        delta_z=DZ / 2,
    )
    stepper = CUPY.open_segment(first)
    stepper.retarget(second)
    turned_out = stepper.advance(field, second.n_steps, opening=True, closing=True)
    assert cp.array_equal(turned_out, CUPY.run_segment(second))
    stepper.retarget(first)
    back = stepper.advance(field, first.n_steps, opening=True, closing=True)
    assert cp.array_equal(back, CUPY.run_segment(first))


def fail_on_rebuilt_medium(*_):
    """Fail the test where a retarget builds a medium again."""
    raise AssertionError("a retarget rebuilt the medium")


def test_a_retarget_keeps_the_medium_of_the_opening(monkeypatch):
    """A retarget does not rebuild the medium its stepper opened with."""
    ones = cp.ones(N, cp.complex64)
    seg = grid_segment(ones / N**2, ones, random_field((N, N)), g=KERR, n_steps=3)
    stepper = CUPY.open_segment(seg)
    other = dataclasses.replace(seg, delta_z=seg.delta_z / 2)
    monkeypatch.setattr(fused_axis, "_medium", fail_on_rebuilt_medium)
    stepper.retarget(other)
    assert stepper.advance(seg.field, 1, opening=True, closing=True) is not None


def test_a_stepper_refuses_a_retarget_while_open():
    """A step cannot change in the middle of a run."""
    ones = cp.ones(N, cp.complex64)
    seg = grid_segment(ones / N**2, ones, random_field((N, N)), g=KERR, n_steps=3)
    stepper = CUPY.open_segment(seg)
    stepper.advance(seg.field, 1, opening=True, closing=False)
    with pytest.raises(ValueError):
        stepper.retarget(seg)


def test_a_retarget_no_pass_serves_is_declined(monkeypatch):
    """A step no fused-axis pass serves leaves the run to cuFFT, as at opening."""
    ones = cp.ones(N, cp.complex64)
    seg = grid_segment(ones / N**2, ones, random_field((N, N)), g=KERR, n_steps=3)
    stepper = CUPY.open_segment(seg)
    other = dataclasses.replace(seg, delta_z=seg.delta_z / 2)
    monkeypatch.setattr(fused_axis, "_fused_axis_args", lambda *_: None)
    stepper.retarget(other)
    assert stepper.advance(seg.field, 1, opening=True, closing=True) is None


def pair_segment(planes, field, second, **changes):
    """Return a coupled segment, ``planes`` each component's P (1/N left out).

    Args:
        planes (tuple): Per component, a line's n phases, or a grid's (rows, cols).
        field (cp.ndarray): ``(*batch, 2, [ny,] nx)``.
        second (dict): The Coupling's fields that differ from a vacuum's.
        **changes (Any): The Segment's fields, as ``segment`` takes them.
    """
    coupling = Coupling(
        **{**dict.fromkeys(COUPLED_ZEROS, 0.0), "Isat": np.inf, "V_scaled": None}
        | second
    )
    if isinstance(planes[0], tuple):
        steps = [grid_step(r / (r.size * c.size), c, DZ) for r, c in planes]
        full = cp.stack([s.propagator for s in steps])
        linear, axes = LinearStep(DZ, full, True, tuple(s.factors for s in steps)), 2
    else:
        full = cp.stack([(P.astype(cp.complex128) - 1) / P.size for P in planes])
        linear, axes = LinearStep(DZ, full.astype(cp.complex64), True, None), 1
    return segment(field, (linear,), axes, coupling=coupling, **changes)


def still(axes):
    """Return a pair's identity propagators, for lines or for a grid."""
    ones = cp.ones(N, cp.complex64)
    return (ones, ones) if axes == 1 else ((ones, ones),) * 2


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("axes", [1, 2])
def test_each_component_turns_by_its_own_propagator(axes, splitting):
    """Each component's Fourier mode gains the phase of its own propagator there."""
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    if axes == 1:
        wave = np.exp(2j * np.pi * kx * x[0] / N)
        planes = (phases(N), phases(N))
        turns = [P[kx] ** STEPS for P in planes]
    else:
        wave = np.exp(2j * np.pi * (ky * y + kx * x) / N)
        planes = ((phases(N), phases(N)), (phases(N), phases(N)))
        turns = [(r[ky] * c[kx]) ** STEPS for r, c in planes]
    field = cp.asarray(np.stack([wave, 2 * wave]).astype(np.complex64))
    out = CUPY.run_segment(pair_segment(planes, field, {}, splitting=splitting))
    assert out is not None, "the segment was not served"
    expected = cp.stack([f * t for f, t in zip(field, turns, strict=True)])
    assert max_error(out, expected) < CLOSED_RTOL


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("axes", [1, 2])
def test_a_pair_turns_by_both_intensities_and_its_own_potential(axes, splitting):
    """Without dispersion, component i turns by (sum_j gij Ij / (1 + sum Ij/Isj) + Vi) z.

    The four couplings, the two saturations and the two potentials all differ, so
    a constant read in another's place shows.
    """
    grid = (N,) * axes
    field = random_field((2, *grid))
    V1, V2 = (
        cp.asarray(RNG.uniform(0, POTENTIAL_TURN / (STEPS * DZ), grid), cp.float32)
        for _ in range(2)
    )
    g11, g12, g21, g22 = KERR * np.array([1.0, 0.5, -0.25, 0.75])
    Isat1, Isat2 = 2.0, 3.0
    second = {"g": g22, "g12": g12, "g21": g21, "Isat": Isat2, "V_scaled": V2}
    seg = pair_segment(
        still(axes),
        field,
        second,
        splitting=splitting,
        g=g11,
        Isat=Isat1,
        V_scaled=V1,
    )
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    I1, I2 = cp.abs(field.astype(cp.complex128)) ** 2
    sat = 1 / (1 + I1 / Isat1 + I2 / Isat2)
    turns = cp.stack(
        [(g11 * I1 + g12 * I2) * sat + V1, (g21 * I1 + g22 * I2) * sat + V2]
    )
    assert max_error(out, field * cp.exp(1j * turns * STEPS * DZ)) < CLOSED_RTOL


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("axes", [1, 2])
def test_the_rabi_coupling_rotates_a_pair_by_half_omega_z(axes, splitting):
    """Without a medium or dispersion, a1 becomes a1 cos(t) - i a2 sin(t), t = omega z/2."""
    field = random_field((2, *(N,) * axes))
    seg = pair_segment(still(axes), field, {"omega": RABI}, splitting=splitting)
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    t = RABI / 2 * STEPS * DZ
    expected = field * math.cos(t) - 1j * field[::-1] * math.sin(t)
    assert max_error(out, expected) < CLOSED_RTOL


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("axes", [1, 2])
def test_a_batch_of_pairs_steps_each_as_it_steps_alone(axes, splitting):
    """Each pair of a batch reads its own constants, rotation and potential."""
    grid = (N,) * axes
    members = SWEEP_FACTORS.size
    field = random_field((members, 2, *grid))
    factors = SWEEP_FACTORS.reshape((members,) + (1,) * axes)
    planes = tuple(phases(N) if axes == 1 else (phases(N), phases(N)) for _ in range(2))
    shared = cp.asarray(RNG.uniform(0, KERR, grid), cp.float32)
    own = cp.asarray(RNG.uniform(0, KERR, (members, *grid)), cp.float32)
    second = {"g12": KERR / 2, "g21": KERR / 4, "Isat": GRID_ISAT, "V_scaled": own}

    batch = pair_segment(
        planes,
        field,
        {**second, "g": KERR * factors, "alpha_half": 1e2 * factors}
        | {"omega": RABI * factors},
        g=-KERR * factors,
        V_scaled=shared,
        splitting=splitting,
    )
    together = CUPY.run_segment(batch)
    assert together is not None, "the segment was not served"
    for i, f in enumerate(map(float, SWEEP_FACTORS)):
        alone = pair_segment(
            planes,
            field[i],
            {**second, "g": KERR * f, "alpha_half": 1e2 * f, "omega": RABI * f}
            | {"V_scaled": own[i]},
            g=-KERR * f,
            V_scaled=shared,
            splitting=splitting,
        )
        assert cp.array_equal(together[i], CUPY.run_segment(alone))


def test_a_strang_pair_s_runs_match_one_run():
    """A lossy, Rabi-coupled pair's run cut at its joins gives one run's field."""
    field = random_field((2, N, N))
    planes = tuple((phases(N), phases(N)) for _ in range(2))
    seg = pair_segment(
        planes,
        field,
        {"g": KERR, "g12": KERR / 2, "alpha_half": 1e2, "omega": RABI},
        g=KERR,
        splitting=Splitting.STRANG,
        n_steps=CALLBACK_RUNS,
    )
    one = CUPY.run_segment(seg)
    stepper = CUPY.open_segment(seg)
    out = stepper.advance(field, 1, opening=True, closing=False)
    out = stepper.advance(out, 4, opening=False, closing=False)
    assert cp.array_equal(stepper.advance(out, 2, opening=False, closing=True), one)


def polariton_segment(exciton, cavity, field, second, **changes):
    """Return a coupled segment whose first component's propagator is flat, as DDGPE's.

    Args:
        exciton (np.ndarray): The first component's phase a step, one or one per member.
        cavity (cp.ndarray): The second's propagator, ``([members,] N, N)``, 1/N left out.
        field (cp.ndarray): ``([members,] 2, N, N)``.
        second (dict): As ``pair_segment``'s.
        **changes (Any): The Segment's fields, as ``segment`` takes them.
    """
    coupling = Coupling(
        **{**dict.fromkeys(COUPLED_ZEROS, 0.0), "Isat": np.inf, "V_scaled": None}
        | second
    )
    lead = cavity.shape[:-2]
    flat = cp.asarray(exciton).reshape((*lead, 1, 1))
    planes = cp.stack([cp.broadcast_to(flat, cavity.shape), cavity], axis=-3)
    full = ((planes - 1) / cavity[(0,) * len(lead)].size).astype(cp.complex64)
    linear = LinearStep(DZ, full, True, ((exciton - 1,), None))
    return segment(field, (linear,), 2, coupling=coupling, **changes)


def mode_drive(n_steps=STEPS):
    """Return (drive, mode): random kicks of a Fourier mode and of a flat profile."""
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mode = np.exp(2j * np.pi * (ky * y + kx * x) / N).astype(np.complex64)
    halves = RNG.uniform(-1, 1, (2 * n_steps, 2)) + 1j * RNG.uniform(
        -1, 1, (2 * n_steps, 2)
    )
    opening, kicks = halves[0::2], halves[1::2].copy()
    kicks[:-1] += opening[1:]
    return Drive((mode, np.complex64(1)), opening, kicks, add=never_added), mode


def never_added(A, row):
    """Fail the test where a drive is added on the host's path."""
    raise AssertionError("the host path added the drive")


@pytest.mark.parametrize("driven", [False, True])
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_polariton_pair_turns_and_is_driven_by_its_propagators(splitting, driven):
    """The exciton turns by one phase, a cavity mode by its own, each kick added.

    A mode's amplitude follows a -> P a between kicks; the flat profile's, P's at
    zero frequency.
    """
    exciton, cavity = np.exp(1j * RNG.uniform(0, 2 * np.pi, 1)), phases((N, N))
    drive, mode = mode_drive()
    field = random_field((2, N, N))
    field[1] = 2 * cp.asarray(mode)
    seg = polariton_segment(
        exciton, cavity, field, {}, splitting=splitting, drive=drive if driven else None
    )
    out = CUPY.run_segment(seg)
    assert out is not None, "the segment was not served"
    turns = cp.asnumpy(cavity).astype(complex)[(MODE[0], 0), (MODE[1], 0)]
    amplitudes = np.array([2.0, 0.0], complex)
    if driven:
        amplitudes += drive.opening[0]
    for k in range(STEPS):
        amplitudes = turns * amplitudes + (drive.kicks[k] if driven else 0)
    expected = cp.stack(
        [
            field[0] * complex(exciton[0] ** STEPS),
            cp.asarray(amplitudes[0] * mode + amplitudes[1]),
        ]
    )
    assert max_error(out, expected) < CLOSED_RTOL


def driven_polariton(splitting):
    """Return a driven lossy, Rabi-coupled polariton segment of CALLBACK_RUNS steps."""
    return polariton_segment(
        np.exp(1j * RNG.uniform(0, 2 * np.pi, 1)),
        phases((N, N)),
        random_field((2, N, N)),
        {"alpha_half": 1e2, "omega": RABI},
        g=KERR,
        alpha_half=2e2,
        splitting=splitting,
        n_steps=CALLBACK_RUNS,
        drive=mode_drive(CALLBACK_RUNS)[0],
    )


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_driven_run_cut_at_its_kicks_gives_one_run(splitting):
    """Runs left open between them take each step's own kick, as one run does."""
    seg = driven_polariton(splitting)
    one = CUPY.run_segment(seg)
    stepper = CUPY.open_segment(seg)
    out = stepper.advance(seg.field, 1, opening=True, closing=False)
    out = stepper.advance(out, 4, opening=False, closing=False)
    assert cp.array_equal(stepper.advance(out, 2, opening=False, closing=True), one)


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_driven_run_closed_at_each_step_matches_one_run(splitting):
    """A run closed early takes back the next step's half kick, which its opening adds."""
    seg = driven_polariton(splitting)
    one = CUPY.run_segment(seg)
    stepper = CUPY.open_segment(seg)
    out = seg.field
    for _ in range(CALLBACK_RUNS):
        out = stepper.advance(out, 1, opening=True, closing=True)
    assert relative_l2(out, one) < CALLBACK_RUNS_RTOL


def test_a_retargeted_driven_stepper_matches_one_opened_on_the_new_step():
    """A retarget takes the new segment's kicks with its step size."""
    first = driven_polariton(Splitting.STRANG)
    second = dataclasses.replace(
        polariton_segment(
            np.ones(1), phases((N, N)), first.field, {}, splitting=Splitting.STRANG
        ),
        alpha_half=first.alpha_half,
        g=first.g,
        coupling=first.coupling,
        delta_z=DZ / 2,
        drive=mode_drive()[0],
    )
    (step,) = second.linear()
    halved = (dataclasses.replace(step, delta_z=DZ / 2),)
    second = dataclasses.replace(second, linear=lambda: halved)
    stepper = CUPY.open_segment(first)
    stepper.retarget(second)
    out = stepper.advance(first.field, STEPS, opening=True, closing=True)
    assert cp.array_equal(out, CUPY.run_segment(second))


def polariton_solver(grid=(N, N), well_depth=0.0, gamma2=None, cls=DDGPE, **medium):
    """Return DDGPE in units that turn it by about 1 rad over STEPS * DZ."""
    simu = cls(
        power=1,
        window=N,
        T=STEPS * DZ,
        omega_exc=1.5 * KERR,
        omega_cav=KERR,
        k_z=1.0,
        NX=grid[1],
        NY=grid[0],
        backend="CUPY",
        **{"gamma": 0.0, "g": KERR, "omega": RABI, "detuning": 0.0, **medium},
    )
    if gamma2 is not None:
        simu.gamma2 = gamma2
    if well_depth:
        r2 = simu.XX**2 + simu.YY**2
        simu.V = (-well_depth * np.exp(-r2 / (N / 8) ** 2)).astype(np.float32)
    return simu


def polariton_field(simu):
    """Return an exciton and a cavity of unlike shapes, so one stepped as the other shows."""
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / (N / 6) ** 2)
    return np.stack([beam, beam**2 * np.exp(0.3j * simu.X)]).astype(np.complex64)


def pump_and_probe(simu):
    """Return laser_excitation's arguments, every sample of both in use."""
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / (N / 5) ** 2)
    pump = (KERR * beam).astype(np.complex64)
    probe = (KERR / 2 * beam * np.exp(0.2j * simu.X)).astype(np.complex64)
    t = np.arange(STEPS + 1)
    return pump, np.exp(-0.3j * t), probe, np.where(t == 1, 0.0, 1.0 + t)


def own_excitation(simu, A, t, i, *args):
    """Drive as laser_excitation does, by a callback the passes cannot hold."""
    return DDGPE.laser_excitation(simu, A, t, i, *args)


# DDGPE runs the passes serve, by case: what ``polariton_solver`` takes.
POLARITON_RUNS = {
    "bare": {"omega": 0.0},
    "Rabi": {},
    "everything": {"gamma": 200.0, "gamma2": 50.0, "g12": KERR / 4, "Isat": 3.0}
    | {"well_depth": KERR},
    "wide": {"grid": NON_SQUARE[0]},
    "tall": {"grid": NON_SQUARE[1]},
    "a sweep": {"g": KERR * MEMBER_ROWS, "gamma": 100.0 * MEMBER_ROWS},
    "a detuning sweep": {"detuning": KERR * MEMBER_ROWS},
}


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.parametrize("excitation", [None, own_excitation], ids=["drive", "own"])
@pytest.mark.parametrize("case", POLARITON_RUNS)
def test_a_driven_polariton_run_matches_cufft(case, excitation, splitting, monkeypatch):
    """DDGPE in the passes gives cuFFT's field, driven in the joins or by a callback."""
    monkeypatch.setattr(cuda_tuning, "slots", fused_wins)
    options = POLARITON_RUNS[case]
    make_solver = functools.partial(polariton_solver, **options)
    simu = make_solver()
    field = polariton_field(simu)
    if "sweep" in case:
        field = np.stack([field] * SWEEP_FACTORS.size)
    native, cufft = solver_runs(
        make_solver,
        field,
        splitting,
        monkeypatch,
        laser_excitation=excitation,
        callback_args=[pump_and_probe(simu)],
    )
    assert relative_l2(native, cufft) < MAIN_RTOL


class CurvedExciton(DDGPE):
    """A DDGPE whose exciton disperses too: its propagator is not flat."""

    def _branches(self):
        """Return DDGPE's branches, the exciton's curved."""
        branches = super()._branches()
        branches[..., 0, :, :] += branches[..., 1, :, :] / 2
        return branches


@pytest.mark.parametrize("cls", [DDGPE, CurvedExciton])
def test_only_ddgpe_s_own_branches_are_said_to_be_flat(cls):
    """A solver that overrides the branches says nothing of a flat exciton."""
    simu = polariton_solver(cls=cls)
    simu.propagator = simu._build_propagator(np.complex64, DZ)
    simu._update_propagator_fft()
    assert (simu._linear_step(DZ, N).factors is None) == (cls is CurvedExciton)


def pair_solver(axes=2, grid=(N, N), wells=False, **medium):
    """Return CNLSE or CNLSE_1d, with a well per component where asked."""
    shape = {"NX": grid[1]} if axes == 1 else {"NX": grid[1], "NY": grid[0]}
    omega = medium.pop("omega", None)
    alpha2 = medium.pop("alpha2", None)
    simu = (CNLSE_1d if axes == 1 else CNLSE)(
        power=1.05,
        window=8e-3,
        V=None,
        L=10e-3,
        omega=omega,
        backend="CUPY",
        **shape,
        **{"alpha": 0.0, "n2": N2, "n12": N2 / 2, "Isat": ISAT, **medium},
    )
    simu.k2 = 1.1 * simu.k  # each component its own dispersion
    if alpha2 is not None:
        simu.alpha2 = alpha2
    if wells:
        simu.V = well(simu) if axes == 2 else line_well(simu)
        simu.V2 = -simu.V / 2
    return simu


def line_well(simu):
    """Return ``well`` on a line."""
    return (-WELL_DEPTH * np.exp(-(simu.X**2) / WELL_WAIST**2)).astype(np.float32)


# Pairs the passes serve, by case: what ``pair_solver`` takes.
PAIR_RUNS = {
    "bare": {},
    "Rabi": {"omega": RABI},
    "everything": {"alpha": 20.0, "alpha2": 5.0, "omega": RABI, "wells": True},
    "wide": {"grid": NON_SQUARE[0], "omega": RABI},
    "tall": {"grid": NON_SQUARE[1], "omega": RABI},
    "a sweep": {"n2": N2 * MEMBER_ROWS, "alpha": 20.0 * MEMBER_ROWS, "omega": RABI},
    "lines": {"axes": 1, "alpha": 20.0, "omega": RABI, "wells": True},
}


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.parametrize("case", PAIR_RUNS)
def test_a_coupled_run_matches_cufft(case, splitting, monkeypatch):
    """CNLSE in the passes gives cuFFT's field, within float32 round-off."""
    monkeypatch.setattr(cuda_tuning, "slots", fused_wins)  # lines are raced
    options = PAIR_RUNS[case]
    make_solver = functools.partial(pair_solver, **options)
    simu = make_solver()
    r2 = simu.X**2 if options.get("axes") == 1 else simu.XX**2 + simu.YY**2
    beam = np.exp(-r2 / 2e-3**2)
    # components of unlike shapes, so one stepped as the other shows
    field = np.stack([beam, beam**2 * np.exp(2e3j * simu.X)]).astype(np.complex64)
    if case == "a sweep":
        field = np.stack([field] * SWEEP_FACTORS.size)
    native, cufft = solver_runs(make_solver, field, splitting, monkeypatch)
    assert relative_l2(native, cufft) < MAIN_RTOL
