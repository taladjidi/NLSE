"""The CPU's blocked split step, the gate to it, and the cache of its tuning."""

import json
import mmap
import multiprocessing
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import partial

import numpy as np
import pytest
from helpers import ARGUMENTS, SMALL, WINDOW, make, random_field
from NLSE import CNLSE, DDGPE, GPE, NLSE, Splitting
from NLSE.backends import cpu_fft, cpu_tuning, cpu_wisdom, tune_cpu_step, tuning_cache
from NLSE.backends.cpu import CPUBackend, CPUPlan
from NLSE.kernels import cpu as kernels, cpu_blocked
from NLSE.kernels.cpu_blocked import TILES, BlockedStep
from NLSE.solvers.propagator import _increment_factors
from NLSE.utils import get_blocking_cache_path
from scipy.constants import c, epsilon_0

NY, NX = 48, 40  # a grid no tested block divides, rows and columns told apart
# (rows, threads): one row on one thread, blocks dividing neither axis over an
# uneven share, blocks of a power of two, and one block of the whole field.
SPLITS = [(1, 1), (7, 3), (16, 4), (NY, 1)]
DZ, G = 0.3, 0.5  # step, and the Kerr coefficient: ~0.6 rad where |A| = 2
LOSSY = 0.05  # u = 2 alpha dz = 0.03, the solved branch
FROZEN = 1.0  # u = 0.6, past _LOSS_SOLVED_LIMIT
ISAT = 2.0
# Largest difference from the complex128 step, in eps of the field's width
# times max|A|: measured 7.2 (complex64, by increment) and 7.7 (complex128)
# over SPLITS and NONLINEAR, the plans of one run; a skipped block or a factor
# missed is ~1e6 times more.
EPS_BOUND = 30
ROWS, THREADS = 5, 3  # the step fixed_entry names: no axis below is a multiple
# Threads the cache tests run as having, whatever the machine has: candidates
# at 256^2 and 512^2 complex64, and THREADS fits.
TEST_THREADS = 4
# A control that did not move between the start and the end of a measurement.
NO_DRIFT = 0.0
N = 32  # solver grid of the end-to-end tests
SOLVER_STEPS = 3
# Each solver with its step, inside its step limits: NLSE in m; GPE in s, with
# tests/solvers/test_gpe.py's atom number, interaction and step.
SOLVERS = {
    "NLSE": (NLSE, {}, 1e-4),
    "GPE": (GPE, {"gamma": 0, "N": 1e6, "g": 1e3 / (1e6 / 1e-3**2)}, 1e-8),
}
# Grids the column pass's padded scratch is checked on: no axis a power of two,
# then powers of two, which the pad is for; with the splits the tuner chose on
# a Ryzen 3 4100 (16x8, 32x8, 64x8) and an M3 Max (32x12, 32x16).
PADDED_GRIDS = [(NY, NX), (33, 17), (250, 300), (300, 250), (512, 256)]
PADDED_SPLITS = [*SPLITS, (16, 8), (32, 8), (64, 8), (32, 12), (32, 16)]
PAD_MARK = 3 + 4j  # what the pad holds before a step: any write moves it
# Tiles of the gather checked against TILES[0]: one row, one dividing no axis,
# the candidates, and one past every grid.
GATHER_TILES = [1, 5, *TILES, 1000]
# Shares of the 6 bands of 7 columns at NX = 40 (the last of 5) checked against
# one: fewer bands, as many, one band short of a round, and more than there are.
BAND_SHARES = [2, 3, 5, 6, 9]
# s a step takes in the scripted tuning on each tile: the last candidate fastest.
TILE_SECONDS = {tile: 1.0 - 0.1 * i for i, tile in enumerate(TILES)}
# Factor on TILE_SECONDS by the step's pad_bytes in the scripted tuning: the pad wins.
TILE_PAD_FACTOR = {0: 0.6, cpu_blocked.PAD_BYTES: 0.5}
# s a step takes in the scripted tuning, 1 s unblocked, by (streamed, pad_bytes),
# then the store and pad kept. The first two win by 1.06x, under MARGIN, which a
# store does not need; the third is 512^2 on a Ryzen 3 4100: the pad wins plain
# only; the last, the pad wins streamed only.
PAD = cpu_blocked.PAD_BYTES
STORE_TIMES = {
    "plain kept": ({(1, 0): 0.53, (1, PAD): 0.6, (0, 0): 0.5, (0, PAD): 0.5}, False, 0),
    "streamed kept": (
        {(1, 0): 0.5, (1, PAD): 0.6, (0, 0): 0.53, (0, PAD): 0.53},
        True,
        0,
    ),
    "plain padded kept": (
        {(1, 0): 0.6, (1, PAD): 1.0, (0, 0): 0.65, (0, PAD): 0.53},
        False,
        PAD,
    ),
    "plain unpadded kept": (
        {(1, 0): 0.6, (1, PAD): 0.5, (0, 0): 0.45, (0, PAD): 0.6},
        False,
        0,
    ),
}
# s a step takes in the scripted tuning, by (streamed, on the first candidate's
# rows): plain is fastest on those rows, streamed on the others, where plain
# loses to it. 512^2 on a Ryzen 3 4100 was 0.62 ms plain on 32 rows, 0.72 on
# the 64 the streamed layout had chosen.
ROWS_SECONDS = {
    (True, True): 0.8,
    (True, False): 0.6,
    (False, True): 0.5,
    (False, False): 0.7,
}
# platform.machine() of the processors whose library stores past the caches.
STREAMING_MACHINES = ("x86_64", "AMD64")
# What nlse_cpu_blocked_step refuses with NLSE_CPU_BAD_ARGUMENT (nlse_cpu.h):
# (index of the argument in BlockedStep._arguments, the value put there).
# OTHER_WIDTHS: the increment and its offsets complex64 needs and complex128 refuses.
OTHER_WIDTHS = object()
REFUSED_ARGUMENTS = {
    "null field": (0, None),
    "zero rows": (3, 0),
    "zero parts": (4, 0),
    "zero tile": (5, 0),
    **{f"null plan {i}": (6 + i, None) for i in range(4)},
    "null scratch": (10, None),
    "width under ny": (11, NY - 1),
    "null row factor": (12, None),
    "null column factor": (13, None),
    "increment of the other width's rule": (15, OTHER_WIDTHS),
    "offsets of the other width's rule": (16, OTHER_WIDTHS),
}
# Index of the potential in BlockedStep._arguments: the linear entry has none,
# so its later arguments sit one lower (nlse_cpu_blocked_linear_* in nlse_cpu_fft.h).
POTENTIAL_INDEX = 14
# BlockedStep's two entries: the split step (called) and the linear step alone.
ENTRIES = ["step", "linear"]
# Candidates at both widths on TEST_THREADS, 4 blocks of 64 rows a side at
# complex64, off the powers of two, which a SpectralStep takes
# (test_cpu_spectral_step.py); 512 x 640 planned 4x the points for 5 s a test.
TUNED_GRID = (256, 320)
# s a step takes in the scripted tuning, 1 s unblocked: (unpadded, padded) and
# the pad then kept. The pad wins by more than MARGIN (1.25x), by less (1.087x),
# and makes the block win where unpadded it loses (1 / 0.95 = 1.05x).
UNBLOCKED_S = 1.0
PAD_TIMES = {
    "pad kept": (0.5, 0.4, True),
    "pad refused": (0.5, 0.46, False),
    "blocked only padded": (0.95, 0.8, True),
}
# Differences between the blocked and unblocked solver runs, in eps of the
# width times max|A|: measured 0.4 (complex64, both by increment) and 8.6
# (complex128), the plans of one run.
SOLVER_EPS_BOUND = 50
COUPLED_BATCH = 2  # members of the coupled and the scalar batches stepped blocked
COMPONENTS = 2  # planes of a coupled field: each takes its own propagator
# k2 / k of the coupled runs: at N, white noise stepped by the other component's
# propagator is then 1e-3 off after SOLVER_STEPS, past the bound at complex64
# too; make's own asymmetry (795 vs 780 nm) moved it 2e-6, under it.
COUPLED_K2_RATIO = 0.5
COUPLED_SEED = 6
STACKED_SEED = 4  # of stacked_problem's field and factors
# One CNLSE's runs at its step, then at a step this much smaller: the twin of
# the first run must not be what the second's factors are built from.
STEP_RATIO = 0.5
STALE_K2_RATIO = 0.25  # a k2 / k the stale twin's factors were not built for
DDGPE_STEP = 1e-2  # ps, about tests/solvers/test_ddgpe.py's uniform step
# Re(g) dz of EdgeLoss's loss along x at the grid's edge, where P - 1 is -1: the
# offsets, e^85 / N = 8e33, fit complex64, but the column pass overflows it on a
# field of EDGE_AMPLITUDE (the reviewer's window: -70 to -90 rad). MildEdgeLoss's
# offsets, e^10 / N, stay under INCREMENT_FACTOR_BOUND: the step is blocked.
EDGE_LOSS = 85
MILD_EDGE_LOSS = 10
EDGE_STEP = SOLVERS["NLSE"][2]
EDGE_AMPLITUDE = 1e3  # V/m, of white noise: every mode, the edge's included
EDGE_SEED = 0
# A plane wave on Fourier bins (along x, along y) over PLANE_STEPS steps of one
# Rayleigh length of a waist of WINDOW / PLANE_WAIST_FRACTION, blocked: complex64
# round-off alone, as tests/physics/test_closed_forms.py's unblocked wave.
PLANE_N = 128
PLANE_BINS = (5, 3)
PLANE_STEPS = 10_000
PLANE_WAIST_FRACTION = 20
# rad. Measured on an M3 Max: 2.3e-6, and 6.5e-4 for 6602876's product step.
PLANE_PHASE_ATOL = 2e-5
STALE = timedelta(days=31)  # older than tuning_cache.CACHE_LIFETIME
AHEAD = timedelta(days=1)  # a timestamp in the future, by more than clock skew
THREADED_STEPS = 200  # steps each of two threads takes: long enough to overlap
FORK_TIMEOUT = 60  # s a forked child gets for SOLVER_STEPS steps: ~1 s needed
OTHER_OWNER = "another-host 1 1"  # a lock another process holds, as _lock_token
UNREADABLE_LOCK = b"\xff\xfe"  # not UTF-8: no token this library wrote
PARENT_MARK, CHILD_MARK = 1, 2  # what each side of a fork fills its scratch with
# (fastest cores the OS reports, counts measured on ALL threads): an M3 Max's
# 12, none, all of them, more than there are, and an M2 Pro's 8 = ALL // 2.
ALL = 16
REPORTED = [
    (12, [16, 8, 12]),
    (None, [16, 8]),
    (16, [16, 8]),
    (20, [16, 8]),
    (8, [16, 8]),
]
SYSCTL_TIMEOUT = 10  # s for `sysctl -n`, which answers in milliseconds
# s a step of each candidate takes: the fastest neither first nor last.
CANDIDATE_SECONDS = {"slow": 3.0, "fast": 1.0, "middling": 2.0}
# s a step of each takes, round by round: the best of "early" is not its last.
ROUND_SECONDS = {"steady": (3.0, 3.0, 2.0), "early": (1.0, 5.0, 5.0)}
# Fraction either side of CONTROL_DRIFT the scripted controls move by.
NEAR = 0.01
# s the unblocked step takes in the first ranking, then in the control, and
# whether the tuning is cached; "busy" as the M3 Max's 12 threads, doubled.
CONTROLS = {
    "steady": (1.0, 1.0, True),
    "slower, within": (1.0, 1 + cpu_tuning.CONTROL_DRIFT - NEAR, True),
    "slower, past": (1.0, 1 + cpu_tuning.CONTROL_DRIFT + NEAR, False),
    "faster, within": (1 + cpu_tuning.CONTROL_DRIFT - NEAR, 1.0, True),
    "faster, past": (1 + cpu_tuning.CONTROL_DRIFT + NEAR, 1.0, False),
    "busy at the start": (2.0, 1.0, False),
    "busy at the end": (1.0, 2.0, False),
}


def unit_phases(rng, n):
    """Return ``n`` complex numbers of modulus 1 and random phase."""
    return np.exp(2j * np.pi * rng.random(n))


def problem(dtype, potential):
    """Return a random field, factors carrying 1/N, and a potential.

    Args:
        dtype (np.dtype): Complex width.
        potential (str): "none", "real" or "complex".

    Returns:
        tuple: ``(field, rows, columns, V)``.
    """
    rng = np.random.default_rng(0)
    field = (rng.normal(size=(NY, NX)) + 1j * rng.normal(size=(NY, NX))).astype(dtype)
    rows = (unit_phases(rng, NY) / (NY * NX)).astype(dtype)
    columns = unit_phases(rng, NX).astype(dtype)
    real = np.finfo(dtype).dtype
    V = {
        "none": None,
        "real": rng.normal(size=(NY, NX)).astype(real),
        "complex": (rng.normal(size=(NY, NX)) + 0.1j).astype(dtype),
    }[potential]
    return field, rows, columns, V


def factors_of(rows, columns):
    """Return ``BlockedStep``'s factors for a propagator ``rows[y] columns[x]``.

    complex64 steps by increment: the solver's own ``(rows, columns, offsets)``
    of ``P - 1`` over N (``_increment_factors``), for P = exp(f + g) with
    exp(f) = N rows and exp(g) = columns.

    Args:
        rows (np.ndarray): ``(NY,)``, carrying 1/N.
        columns (np.ndarray): ``(NX,)``.

    Returns:
        tuple: ``(rows, columns)``, or ``(rows, columns, offsets)`` at complex64.
    """
    if rows.dtype != np.complex64:
        return rows, columns
    n_fft = rows.size * columns.size
    first = np.log(rows.astype(np.complex128) * n_fft)
    rest = np.log(columns.astype(np.complex128))
    wide = _increment_factors(first, rest, n_fft)
    return tuple(factor.astype(np.complex64) for factor in wide)


def unblocked_step(field, rows, columns, V, nonlinear):
    """Return the step in complex128, as the solver takes it unblocked.

    Args:
        field (np.ndarray): From ``problem``.
        rows (np.ndarray): From ``problem``.
        columns (np.ndarray): From ``problem``.
        V (np.ndarray): From ``problem``.
        nonlinear (tuple): ``(dz, alpha, g, Isat)``.

    Returns:
        np.ndarray: The field after the step.
    """
    wide = unblocked_linear(field, rows, columns)
    if V is None:
        return kernels.square_mod_nl_prop(wide, *nonlinear)
    wide_V = V.astype(np.complex128 if np.iscomplexobj(V) else np.float64)
    return kernels.square_mod_nl_prop_v(wide, wide_V, *nonlinear)


def take(step, entry, field, factors):
    """Take ``entry`` of ``step`` on the field: the split step or the linear step.

    Args:
        step (BlockedStep): The step.
        entry (str): One of ENTRIES.
        field (np.ndarray): Stepped in place.
        factors (tuple): From ``factors_of``.

    Returns:
        np.ndarray: The field.
    """
    if entry == "linear":
        return step.linear(field, factors)
    else:
        return step(field, factors, None, NONLINEAR["saturable, lossy"][1])


def unblocked_linear(field, rows, columns):
    """Return the linear step in complex128, as the solver takes it unblocked."""
    wide = np.fft.fft2(field.astype(np.complex128))
    wide *= rows.astype(np.complex128)[:, None] * columns.astype(np.complex128)
    return np.ascontiguousarray(np.fft.ifft2(wide, norm="forward"))


NONLINEAR = {
    "Kerr": ("none", (DZ, 0.0, G, np.inf)),
    "saturable, lossy": ("none", (DZ, LOSSY, G, ISAT)),
    "too lossy to solve": ("none", (DZ, FROZEN, G, ISAT)),
    "real potential": ("real", (DZ, LOSSY, G, ISAT)),
    "complex potential": ("complex", (DZ, 0.0, G, np.inf)),
}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("split", SPLITS, ids=[f"{r}x{t}" for r, t in SPLITS])
@pytest.mark.parametrize("case", sorted(NONLINEAR))
def test_the_blocked_step_is_the_unblocked_step(dtype, split, case):
    """Blocked and unblocked steps agree to rounding at every block and share."""
    potential, nonlinear = NONLINEAR[case]
    field, rows, columns, V = problem(dtype, potential)
    expected = unblocked_step(field, rows, columns, V, nonlinear)
    BlockedStep(field.shape, np.dtype(dtype), *split)(
        field, factors_of(rows, columns), V, nonlinear
    )
    error = np.abs(field - expected).max() / np.abs(expected).max()
    assert error <= EPS_BOUND * np.finfo(dtype).eps, f"{error:.2e} from complex128"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("split", SPLITS, ids=[f"{r}x{t}" for r, t in SPLITS])
def test_the_blocked_linear_step_is_the_unblocked_one(dtype, split):
    """The passes with no nonlinear step agree with the linear step to rounding.

    Catches a block skipped, a factor missed or the increment's sum left out
    at complex64. Not a nonlinear step run with null scalars: that is the
    identity, which only its cost tells apart (docs/optimization-log.md).
    """
    field, rows, columns, _ = problem(dtype, "none")
    expected = unblocked_linear(field, rows, columns)
    BlockedStep(field.shape, np.dtype(dtype), *split).linear(
        field, factors_of(rows, columns)
    )
    error = np.abs(field - expected).max() / np.abs(expected).max()
    assert error <= EPS_BOUND * np.finfo(dtype).eps, f"{error:.2e} from complex128"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "shape", PADDED_GRIDS, ids=[f"{y}x{x}" for y, x in PADDED_GRIDS]
)
@pytest.mark.parametrize(
    "split", PADDED_SPLITS, ids=[f"{r}x{t}" for r, t in PADDED_SPLITS]
)
@pytest.mark.parametrize("entry", ENTRIES)
def test_the_padded_scratch_changes_no_bit(dtype, shape, split, entry):
    """The step on padded scratch rows is the step on rows of NY, to the bit.

    Catches a transform or a multiply reaching into the pad (it would move
    PAD_MARK), or the padded pass rounding otherwise.
    """
    rng = np.random.default_rng(3)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    rows = (unit_phases(rng, shape[0]) / field.size).astype(dtype)
    columns = unit_phases(rng, shape[1]).astype(dtype)
    padded = BlockedStep(
        shape, np.dtype(dtype), *split, pad_bytes=cpu_blocked.PAD_BYTES
    )
    unpadded = BlockedStep(shape, np.dtype(dtype), *split)
    pads = [block[:, shape[0] :] for block in padded._scratch]
    assert all(pad.size for pad in pads), "no pad to check"
    for pad in pads:
        pad[...] = PAD_MARK
    expected = take(unpadded, entry, field.copy(), factors_of(rows, columns))
    got = take(padded, entry, field, factors_of(rows, columns))
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"
    assert all((pad == PAD_MARK).all() for pad in pads), "the pad was written"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", PADDED_GRIDS[:2], ids=["48x40", "33x17"])
@pytest.mark.parametrize("tile", GATHER_TILES)
@pytest.mark.parametrize("entry", ENTRIES)
def test_every_tile_is_the_same_step_to_the_bit(dtype, shape, tile, entry):
    """Catches a tile that skips or repeats rows of a column, at an edge too."""
    rng = np.random.default_rng(5)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    rows = (unit_phases(rng, shape[0]) / field.size).astype(dtype)
    columns = unit_phases(rng, shape[1]).astype(dtype)
    expected = take(
        BlockedStep(shape, np.dtype(dtype), 7, 3),
        entry,
        field.copy(),
        factors_of(rows, columns),
    )
    got = take(
        BlockedStep(shape, np.dtype(dtype), 7, 3, tile=tile),
        entry,
        field,
        factors_of(rows, columns),
    )
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("parts", BAND_SHARES)
@pytest.mark.parametrize("entry", ENTRIES)
def test_every_share_count_is_the_same_step_to_the_bit(dtype, parts, entry):
    """Catches a band the shares skip or take twice as they deal them round."""
    rng = np.random.default_rng(7)
    field = (rng.normal(size=(NY, NX)) + 1j * rng.normal(size=(NY, NX))).astype(dtype)
    rows = (unit_phases(rng, NY) / field.size).astype(dtype)
    columns = unit_phases(rng, NX).astype(dtype)
    expected = take(
        BlockedStep(field.shape, np.dtype(dtype), 7, 1),
        entry,
        field.copy(),
        factors_of(rows, columns),
    )
    got = take(
        BlockedStep(field.shape, np.dtype(dtype), 7, parts),
        entry,
        field,
        factors_of(rows, columns),
    )
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"


def test_the_library_streams_on_x86_64_only():
    """Catches a library that claims a streamed store its build does not have."""
    assert cpu_blocked.STREAMED_STORES == (platform.machine() in STREAMING_MACHINES)


def assert_a_streamed_step_matches_a_plain_one(dtype, shape, entry):
    """Run one step of ``entry`` with each store on the same field; compare the bits."""
    rng = np.random.default_rng(8)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    rows = (unit_phases(rng, shape[0]) / field.size).astype(dtype)
    columns = unit_phases(rng, shape[1]).astype(dtype)
    expected = take(
        BlockedStep(shape, np.dtype(dtype), 7, 3),
        entry,
        field.copy(),
        factors_of(rows, columns),
    )
    got = take(
        BlockedStep(shape, np.dtype(dtype), 7, 3, streamed=True),
        entry,
        field,
        factors_of(rows, columns),
    )
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"


@pytest.mark.skipif(not cpu_blocked.STREAMED_STORES, reason="no streamed store here")
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", PADDED_GRIDS[:2], ids=["48x40", "33x17"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_both_stores_are_the_same_step_to_the_bit(dtype, shape, entry):
    """Catches a streamed store that drops, moves or reorders a column's write."""
    assert_a_streamed_step_matches_a_plain_one(dtype, shape, entry)


@pytest.mark.skipif(cpu_blocked.STREAMED_STORES, reason="the library streams here")
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_step_asked_to_stream_is_taken_where_stores_are_plain(dtype, entry):
    """Catches a streamed request refused, or run as another step, off x86-64."""
    assert_a_streamed_step_matches_a_plain_one(dtype, PADDED_GRIDS[0], entry)


def entry_arguments(step, entry, field, factors):
    """Return the native entry and its arguments, the split step's or the linear's."""
    if entry == "linear":
        return step._linear, list(step._linear_arguments(field, factors))
    else:
        nonlinear = NONLINEAR["saturable, lossy"][1]
        return step._step, list(step._arguments(field, factors, None, 0, nonlinear))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(REFUSED_ARGUMENTS))
def test_a_step_it_cannot_take_is_refused_and_runs_nothing(dtype, case, entry):
    """A null array or a bad size returns BAD_ARGUMENT and leaves the field.

    Catches one reaching the passes, a refusal that still writes the field, and
    one raised without its reason.
    """
    rng = np.random.default_rng(7)
    field = (rng.normal(size=(NY, NX)) + 1j * rng.normal(size=(NY, NX))).astype(dtype)
    before = field.copy()
    rows = (unit_phases(rng, NY) / field.size).astype(dtype)
    columns = unit_phases(rng, NX).astype(dtype)
    step = BlockedStep((NY, NX), np.dtype(dtype), ROWS, THREADS)
    function, arguments = entry_arguments(step, entry, field, factors_of(rows, columns))
    index, value = REFUSED_ARGUMENTS[case]
    if entry == "linear" and index > POTENTIAL_INDEX:
        index -= 1
    if value is OTHER_WIDTHS:  # null at complex64, an array at complex128
        value = None if dtype == np.complex64 else field.ctypes.data
    arguments[index] = value
    status = function(*arguments)
    assert status == kernels.CPU_BAD_ARGUMENT
    assert np.array_equal(field.view(np.uint8), before.view(np.uint8)), "it ran"
    with pytest.raises(RuntimeError, match="a null array or a bad size"):
        kernels._check(status, "blocked step")


def test_a_plane_wave_turns_by_its_factors_and_its_intensity():
    """A Fourier mode comes out the same mode, at the closed form's amplitude."""
    rng = np.random.default_rng(1)
    p, q = 5, 3
    y, x = np.mgrid[:NY, :NX]
    mode = np.exp(2j * np.pi * (p * y / NY + q * x / NX))
    rows = unit_phases(rng, NY) * (1 + rng.random(NY)) / (NY * NX)
    columns = unit_phases(rng, NX) * (1 + rng.random(NX))
    field = 0.5 * mode
    amplitude = 0.5 * rows[p] * NY * NX * columns[q]
    expected = amplitude * mode * np.exp(1j * DZ * G * abs(amplitude) ** 2)
    nonlinear = (DZ, 0.0, G, np.inf)
    BlockedStep(field.shape, field.dtype, 7, 3)(
        field, factors_of(rows, columns), None, nonlinear
    )
    assert np.abs(field - expected).max() <= 1e-13, "not the mode's closed form"


class AlwaysBlocked:
    """A plan whose grid is blocked, ROWS by ROWS on THREADS threads."""

    def __init__(self, shape, dtype):
        self.shape = shape
        self.step = BlockedStep(shape, np.dtype(dtype), ROWS, THREADS)

    def blocked_step(self):
        """Return the step."""
        return self.step


class NeverBlocked:
    """A plan whose grid is not blocked."""

    def __init__(self, shape):
        self.shape = shape

    def blocked_step(self):
        """Return None."""
        return None


def declined_arguments(case):
    """Return hook arguments the blocked step cannot take, as ``case`` says.

    Args:
        case (str): Which argument is wrong.

    Returns:
        tuple: ``(A, plan, V, alpha, factors)``.
    """
    field, rows, columns, V = problem(np.complex64, "real")
    plan = AlwaysBlocked(field.shape, field.dtype)
    alpha, factors = 0.0, factors_of(rows, columns)
    if case == "batch":
        # Its first axis fits the row factor, and no potential to decline it.
        field, V = np.stack([field] * NY), None
    elif case == "Fortran order":
        field = np.asfortranarray(field)
    elif case == "read-only":
        field.flags.writeable = False
    elif case == "potential of another shape":
        V = np.ascontiguousarray(V[:, :1])
    elif case == "a loss per member":
        alpha = np.array([0.0, 0.1])
    elif case == "no factors":
        factors = None
    elif case == "factors swapped":
        factors = (columns, rows, factors[2])
    elif case == "two factors at complex64":
        factors = factors[:2]
    elif case == "plan not blocked":
        plan = NeverBlocked(field.shape)
    elif case == "a field of another dtype":
        # The plan is complex64: the step would read a complex128 field as half.
        field = field.astype(np.complex128)
    elif case == "factors of another dtype":
        factors = (rows.astype(np.complex128), *factors[1:])
    elif case == "potential of another dtype":
        # A real potential at the field's width, not the field's real width.
        V = V.astype(np.float64)
    elif case == "a field of another grid":
        # Wider than the plan's, all else fitting it: a step taken is wrong.
        field, V = (np.concatenate([a, a], axis=1) for a in (field, V))
        factors = tuple(
            factor if factor is rows else np.concatenate([factor, factor])
            for factor in factors
        )
    else:
        raise ValueError(case)
    return field, plan, V, alpha, factors


@pytest.mark.parametrize(
    "case",
    [
        "batch",
        "Fortran order",
        "read-only",
        "potential of another shape",
        "a loss per member",
        "no factors",
        "factors swapped",
        "two factors at complex64",
        "plan not blocked",
        "a field of another dtype",
        "factors of another dtype",
        "potential of another dtype",
        "a field of another grid",
    ],
)
def test_the_hook_declines_and_leaves_the_field(case):
    """The hook declines, leaving A as it was, when the blocked step cannot run."""
    A, plan, V, alpha, factors = declined_arguments(case)
    before = A.copy()
    taken = kernels.linear_nonlinear_step(
        A, None, plan, V, DZ, alpha, G, ISAT, factors=lambda: factors
    )
    assert taken is False, "took a step it cannot compute"
    assert np.array_equal(A, before), "touched the field it declined"


@pytest.mark.parametrize(
    "case",
    [
        "field of another shape",
        "field of another dtype",
        "non-contiguous field",
        "row factor of another dtype",
        "column factor short",
        "two factors at complex64",
        "offsets short",
    ],
)
def test_the_step_refuses_arrays_it_would_overrun(case):
    """BlockedStep is public: a mismatched array raises, and the field is untouched."""
    field, rows, columns, V = problem(np.complex64, "real")
    step = BlockedStep(field.shape, np.dtype(np.complex64), ROWS, THREADS)
    nonlinear = (DZ, 0.0, G, ISAT)
    factors = factors_of(rows, columns)
    if case == "field of another shape":
        field = np.ascontiguousarray(field[:, :-1])
    elif case == "field of another dtype":
        field = field.astype(np.complex128)
    elif case == "non-contiguous field":
        field = np.asfortranarray(field)
    elif case == "row factor of another dtype":
        factors = (rows.astype(np.complex128), *factors[1:])
    elif case == "column factor short":
        factors = (rows, columns[:-1], factors[2])
    elif case == "two factors at complex64":
        factors = factors[:2]
    elif case == "offsets short":
        factors = (rows, columns, factors[2][:-1])
    else:
        raise ValueError(case)
    before = field.copy()
    with pytest.raises(ValueError, match="blocked step"):
        step(field, factors, V, nonlinear)
    assert np.array_equal(field, before), "it ran"


def test_the_hook_takes_one_field_with_its_factors():
    """True, and the field stepped as the blocked step steps it."""
    A, rows, columns, V = problem(np.complex64, "real")
    expected = A.copy()
    plan = AlwaysBlocked(A.shape, A.dtype)
    plan.step(expected, factors_of(rows, columns), V, (DZ, 0.0, G, ISAT))
    taken = kernels.linear_nonlinear_step(
        A, None, plan, V, DZ, 0.0, G, ISAT, factors=lambda: factors_of(rows, columns)
    )
    assert taken is True, "declined a step it can take"
    assert np.array_equal(A, expected), "not the blocked step"


def test_a_step_the_plan_declines_does_not_ask_for_the_factors():
    """Building them costs a pass over the dispersion: not for a step not taken.

    Catches every unblocked grid paying for the factors at its first step.
    """
    A, _, _, V = problem(np.complex64, "real")
    asked = []
    taken = kernels.linear_nonlinear_step(
        A, None, NeverBlocked(A.shape), V, DZ, 0.0, G, ISAT, factors=asked.append
    )
    assert taken is False and not asked


def stacked_problem(dtype):
    """Return a coupled batch, its propagator's shape and one factor set per plane.

    Args:
        dtype (np.dtype): Complex width.

    Returns:
        tuple: ``(A, propagator, planes)``: A of ``(COUPLED_BATCH, COMPONENTS,
            NY, NX)``, an array of the propagator's shape, and the factors of
            each of its COMPONENTS planes, every plane's its own.
    """
    rng = np.random.default_rng(STACKED_SEED)
    shape = (COUPLED_BATCH, COMPONENTS, NY, NX)
    A = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    planes = tuple(
        factors_of(
            (unit_phases(rng, NY) / (NY * NX)).astype(dtype),
            unit_phases(rng, NX).astype(dtype),
        )
        for _ in range(COMPONENTS)
    )
    return A, np.empty(shape[1:], dtype), planes


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_linear_hook_steps_each_plane_by_its_own_factors(dtype):
    """Every member's component c takes plane c's factors, and no other's.

    Catches the components' propagators swapped, or one applied to both.
    """
    A, propagator, planes = stacked_problem(dtype)
    plan = AlwaysBlocked((NY, NX), dtype)
    expected = A.copy()
    for member in expected:
        for plane, factors in zip(member, planes, strict=True):
            plan.step.linear(plane, factors)
    swapped = A[:, 0].copy()
    plan.step.linear(swapped[0], planes[1])
    taken = kernels.blocked_linear_step(A, propagator, plan, lambda: planes)
    assert taken is True, "declined a step it can take"
    assert np.array_equal(A, expected), "not each plane's own step"
    assert not np.array_equal(A[0, 0], swapped[0]), "the planes' factors alike"


def declined_linear_arguments(case):
    """Return linear hook arguments the blocked step cannot take, as ``case`` says.

    Args:
        case (str): Which argument is wrong.

    Returns:
        tuple: ``(A, propagator, plan, factors)``.
    """
    A, propagator, planes = stacked_problem(np.complex64)
    plan = AlwaysBlocked((NY, NX), np.complex64)
    match case:
        case "grid not blocked":
            plan = NeverBlocked((NY, NX))
        case "step of another width":
            plan = AlwaysBlocked((NY, NX), np.complex128)
        case "step of another grid":
            plan = AlwaysBlocked((NY, NX - 1), np.complex64)
        case "no factors":
            planes = None
        case "factors of one plane":
            planes = planes[:1]
        case "factors of another width":
            planes = tuple(
                tuple(factor.astype(np.complex128) for factor in plane)
                for plane in planes
            )
        case "propagator of another grid":
            propagator = np.empty((COMPONENTS, NY, NX - 1), np.complex64)
        case "non-contiguous field":
            A = np.asfortranarray(A)
        case "read-only field":
            A.flags.writeable = False
        case _:
            raise ValueError(case)
    return A, propagator, plan, (lambda: planes)


@pytest.mark.parametrize(
    "case",
    [
        "grid not blocked",
        "step of another width",
        "step of another grid",
        "no factors",
        "factors of one plane",
        "factors of another width",
        "propagator of another grid",
        "non-contiguous field",
        "read-only field",
    ],
)
def test_the_linear_hook_declines_what_the_step_cannot_take(case):
    """False, A as it was: the solver then takes the unblocked linear step."""
    A, propagator, plan, factors = declined_linear_arguments(case)
    before = A.copy()
    assert kernels.blocked_linear_step(A, propagator, plan, factors) is False
    assert np.array_equal(A, before), "touched the field it declined"


def scratch_owner(block):
    """Return the object whose memory ``block`` is a view of, None for numpy's own."""
    while isinstance(block, np.ndarray):
        block = block.base
    return getattr(block, "obj", None)


def test_the_scratch_is_one_mapping_of_its_own():
    """Catches scratch from malloc: on recycled pages a cache-sized block misses."""
    blocks = list(BlockedStep((NY, NX), np.dtype(np.complex64), ROWS, THREADS)._scratch)
    starts = [block.ctypes.data for block in blocks]
    assert isinstance(scratch_owner(blocks[0]), mmap.mmap)
    assert np.diff(starts).tolist() == [blocks[0].nbytes] * (len(blocks) - 1)
    assert all(block.shape == (ROWS, NY) and block.flags.writeable for block in blocks)


@pytest.mark.untraced
@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
@pytest.mark.filterwarnings("ignore:This process")  # fork of a threaded process
def test_a_forked_child_writes_scratch_of_its_own():
    """Catches a shared mapping, mmap's default: parent and child on one scratch."""
    block = BlockedStep((NY, NX), np.dtype(np.complex64), ROWS, THREADS)._scratch[0]
    block[...] = PARENT_MARK
    context = multiprocessing.get_context("fork")
    child = context.Process(target=block.fill, args=(CHILD_MARK,))
    child.start()
    child.join(FORK_TIMEOUT)
    assert child.exitcode == 0, "the forked child failed"
    assert (block == PARENT_MARK).all()


# ── The tuning and its cache ─────────────────────────────────────────────────

MEASURED: list = []  # (shape, dtype) of every measurement fixed_entry stood in for


class CountingStep(BlockedStep):
    """A BlockedStep that counts the steps taken through it."""

    taken: list = []
    linear_taken: list = []  # the linear steps, each plane's own

    def __call__(self, *args):
        """Count, then step."""
        CountingStep.taken.append(self.rows)
        return super().__call__(*args)

    def linear(self, *args):
        """Count, then take the linear step."""
        CountingStep.linear_taken.append(self.rows)
        return super().linear(*args)


def entry_with(**changes):
    """Return a usable entry for ROWS on THREADS, with some fields changed."""
    entry = {
        "rows": ROWS,
        "threads": THREADS,
        "pad_bytes": 0,
        "tile": TILES[0],
        "streamed": False,
        "fft_threads": 1,
        "unblocked_ms": 2.0,
        "blocked_ms": 1.0,
        "control_drift": 0.0,
        "timestamp": datetime.now().isoformat(),
    }
    return {**entry, **changes}


def fixed_entry(backend, shape, dtype, threads):
    """Stand in for ``cpu_tuning._measure``: always ROWS on THREADS."""
    MEASURED.append((tuple(shape), np.dtype(dtype).name))
    return entry_with()


@pytest.fixture
def blocking(monkeypatch):
    """Blocking on, every measurement ``fixed_entry``, every step counted."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(cpu_tuning, "_measure", fixed_entry)
    monkeypatch.setattr(cpu_tuning, "BlockedStep", CountingStep)
    MEASURED.clear()
    CountingStep.taken.clear()
    CountingStep.linear_taken.clear()


def settle(shape=(NY, NX), dtype=np.complex64):
    """Return what the CPU plan of a grid answers, as a solver would ask it."""
    plan = CPUBackend().build_fft(shape, (-2, -1), np.dtype(dtype))[0]
    return plan.blocked_step()


def key_of(
    shape=(NY, NX), dtype=np.complex64, threads=TEST_THREADS, cpu=None, fftw=None
):
    """Return the cache key of a grid, on another processor or FFTW if given."""
    system, machine, name = cpu_tuning.processor()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cpu_tuning, "processor", lambda: (system, machine, cpu or name))
        if fftw is not None:
            patch.setattr(cpu_fft, "version", lambda: fftw)
        return cpu_tuning._cache_key(shape, np.dtype(dtype), threads)


def lock_file():
    """Return the lock a tuning process holds."""
    return get_blocking_cache_path().with_name(cpu_tuning.LOCK_NAME)


def usable(entry):
    """Whether the cache tests' grid may use an entry."""
    return cpu_tuning._usable(entry, (NY, NX), TEST_THREADS)


def write_cache(content):
    """Write the cache file as given: a str verbatim, anything else as JSON."""
    text = content if isinstance(content, str) else json.dumps(content)
    get_blocking_cache_path().write_text(text)


def read_cache():
    """Return the decoded cache file."""
    return json.loads(get_blocking_cache_path().read_text())


def cached(entry, key=None):
    """Return a cache file holding one entry."""
    return {"version": cpu_tuning.CACHE_VERSION, "entries": {key or key_of(): entry}}


def test_a_grid_is_measured_once_then_read_back(blocking):
    """Measured on first use and written; read back, not measured, after.

    Catches a cache that is written and never read, or never written.
    """
    step = settle()
    assert isinstance(step, BlockedStep) and (step.rows, step.threads) == (
        ROWS,
        THREADS,
    )
    assert MEASURED == [((NY, NX), "complex64")]
    assert read_cache()["entries"][key_of()]["rows"] == ROWS
    assert not lock_file().exists(), "the lock was left behind"
    cpu_tuning._SETTLED.clear()  # as a new process
    assert settle().rows == ROWS
    assert len(MEASURED) == 1, "measured again with a fresh entry cached"


OTHER_KEYS = {
    "another grid": {"shape": (NX, NY)},
    "another dtype": {"dtype": np.complex128},
    "another thread count": {"threads": TEST_THREADS + 1},
    "another processor": {"cpu": "another-cpu"},
    "another FFTW": {"fftw": "fftw-0.0"},
}


@pytest.mark.parametrize("other", sorted(OTHER_KEYS))
def test_an_entry_for_another_key_is_not_read(blocking, other):
    """An entry under another key is kept, and the grid is measured anew."""
    others = key_of(**OTHER_KEYS[other])
    assert others != key_of()
    write_cache(cached(entry_with(rows=None, threads=None), others))
    assert settle().rows == ROWS, "used the entry of another key"
    assert len(MEASURED) == 1
    assert set(read_cache()["entries"]) == {others, key_of(), fft_key()}


def test_the_step_s_threads_are_the_pool_s(monkeypatch):
    """Catches a key and candidates for threads the core's pool does not run."""
    monkeypatch.setattr(cpu_fft, "pool_threads", lambda: 3)
    assert cpu_tuning.available_threads() == 3


@pytest.mark.parametrize(
    "pool,performance,counts",
    [
        (8, None, [6, 8]),  # a Ryzen 3 4100
        (16, 12, [12, 16]),  # an M3 Max: 3/4 of its pool are its fastest cores
        (16, 10, [10, 12, 16]),
        (4, 12, [3, 4]),  # NLSE_CPU_THREADS=4 there: its fastest cores are past it
        (1, None, [1]),
    ],
)
def test_the_transform_thread_counts_are_shares_of_the_pool(
    monkeypatch, pool, performance, counts
):
    """The pool, its 3/4 and the fastest cores' count, none past the pool.

    Catches a count above the cap, a duplicate timed twice, and an order in
    which a tie goes to the larger count.
    """
    monkeypatch.setattr(cpu_tuning, "_performance_threads", lambda: performance)
    assert cpu_tuning._fft_thread_counts(pool) == counts


def scripted_thread_time(fastest, run, arguments):
    """Stand in for ``_time_per_step``: 0.5 s unblocked on ``fastest`` threads.

    1 s on the other counts, 0.5 s on all of them where ``fastest`` is None,
    and 2 s blocked, which then never wins.
    """
    if run is not cpu_tuning._unblocked_steps:
        return 2 * UNBLOCKED_S
    count = arguments[1][0].threads
    return UNBLOCKED_S / 2 if fastest in (None, count) else UNBLOCKED_S


@pytest.mark.parametrize("fastest", ["fewest", "most", "tie"])
def test_a_tuning_keeps_the_transform_threads_of_the_fastest_unblocked_step(
    monkeypatch, fastest
):
    """The count timed fastest in the step is the entry's; a tie, the smaller.

    Catches the count ranked on a bare transform, the comparison turned
    round, and the timings of one count kept for another.
    """
    monkeypatch.setenv("NLSE_QUIET", "1")
    counts = cpu_tuning._fft_thread_counts(cpu_fft.pool_threads())
    chosen = {"fewest": counts[0], "most": counts[-1], "tie": None}[fastest]
    timing = partial(scripted_thread_time, chosen)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", timing)
    entry = cpu_tuning._measure(
        CPUBackend(), (NY, NX), np.dtype(np.complex64), TEST_THREADS
    )
    assert entry["rows"] is None
    assert entry["fft_threads"] == (counts[0] if chosen is None else chosen)
    assert entry["unblocked_ms"] == pytest.approx(UNBLOCKED_S / 2 * 1e3)


def transform_threads(shape=(NY, NX)):
    """Return the threads of the forward and inverse transforms a solver gets."""
    plan = CPUBackend().build_fft(shape, (-2, -1), np.dtype(np.complex64))[0]
    return plan.forward.threads, plan.inverse.threads


def fft_key(pool=None, shape=(NY, NX)):
    """Return the key of a grid's 2D transform count, on this pool by default."""
    pool = cpu_fft.pool_threads() if pool is None else pool
    return cpu_tuning._fft_key(shape, np.dtype(np.complex64), pool)


def count_entry(count):
    """Return a fresh 2D transform count entry."""
    return {"fft_threads": count, "timestamp": datetime.now().isoformat()}


def test_a_grid_s_transforms_run_on_its_entry_s_thread_count(blocking):
    """The pool's without an entry; the entry's, cached or settled in the process.

    Catches CPUPlan planning on the pool whatever the tuner chose, and a
    plan's count that measures a grid or reads another grid's entry.
    """
    pool, count = cpu_fft.pool_threads(), entry_with()["fft_threads"]
    assert transform_threads() == (pool, pool)
    write_cache(cached(count_entry(count), fft_key()))
    assert transform_threads() == (count, count)
    assert transform_threads((NY, NY)) == (pool, pool), "read another grid's entry"
    assert not MEASURED, "planning measured the grid"
    get_blocking_cache_path().unlink()
    assert settle().rows == ROWS and MEASURED
    get_blocking_cache_path().unlink()
    assert transform_threads() == (count, count), "the settled entry was not read"


def test_a_transform_thread_count_above_the_cap_is_refused(blocking):
    """An entry past the pool is not read; a plan past it raises.

    Catches a count read from the cache, or asked for, that the pool cannot run.
    """
    pool = cpu_fft.pool_threads()
    for count in (None, 0, pool + 1, float(pool)):
        assert not cpu_tuning._fft_usable(count_entry(count), pool), count
    write_cache(cached(count_entry(pool + 1), fft_key()))
    assert transform_threads() == (pool, pool), "the entry past the cap was used"
    for count in (0, pool + 1):
        plan = CPUPlan(CPUBackend(), (NY, NX), (-2, -1), np.dtype(np.complex64), count)
        with pytest.raises(ValueError, match="the core's pool runs 1 to"):
            plan.inverse.threads


def refuse_the_step_s_count():
    """Stand in for the blocked step's thread count."""
    raise AssertionError("the step's thread count was read")


def test_the_transforms_count_is_kept_under_the_pool_s_size(blocking, monkeypatch):
    """Tuned, kept and read by the pool's size, the step's count never read.

    Catches a plan that asks the step's count (``available_threads``), a count kept
    under the step's key, and one read back for a pool of another size.
    """
    pool, count = cpu_fft.pool_threads(), entry_with()["fft_threads"]
    assert settle().rows == ROWS
    cpu_tuning._forget_settled()  # as a new process
    monkeypatch.setattr(cpu_tuning, "available_threads", refuse_the_step_s_count)
    assert transform_threads() == (count, count)
    entries = read_cache()["entries"]
    assert entries[fft_key()]["fft_threads"] == count
    assert "fft_threads" not in entries[key_of()], "kept twice"
    write_cache(cached(count_entry(count), fft_key(pool + 1)))
    assert transform_threads() == (pool, pool), "read another pool's count"


def test_the_tuning_process_plans_on_the_count_it_tuned(blocking):
    """Transforms planned before the tuning are planned again on its count.

    Catches a process that tunes its grid and steps on the pool's count.
    """
    pool, count = cpu_fft.pool_threads(), entry_with()["fft_threads"]
    if pool == count:
        pytest.skip("the core's pool is the tuned count: nothing to plan again")
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), np.dtype(np.complex64))[0]
    assert plan.forward.threads == pool, "planned on a count with no entry"
    assert plan.blocked_step().rows == ROWS
    assert MEASURED == [((NY, NX), "complex64")], "not tuned in this process"
    assert (plan.forward.threads, plan.inverse.threads) == (count, count)


def test_a_plan_takes_the_count_another_process_tuned(blocking):
    """Planned on the pool while another process tunes; on its count once cached.

    Catches a plan that stops asking for the count when its grid was deferred,
    and steps on the pool's count after the other process cached the tuned one.
    """
    pool, count = cpu_fft.pool_threads(), entry_with()["fft_threads"]
    if pool == count:
        pytest.skip("the core's pool is the tuned count: nothing to plan again")
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), np.dtype(np.complex64))[0]
    assert plan.forward.threads == pool, "planned on a count with no entry"
    lock_file().touch()
    assert plan.blocked_step() is None, "stepped blocked while another process tunes"
    lock_file().unlink()
    tuned = {key_of(): entry_with(), fft_key(): count_entry(count)}
    write_cache({"version": cpu_tuning.CACHE_VERSION, "entries": tuned})
    for key in cpu_tuning._BUSY_UNTIL:  # as BUSY_RETRY later
        cpu_tuning._BUSY_UNTIL[key] -= cpu_tuning.BUSY_RETRY
    assert plan.blocked_step().rows == ROWS
    assert not MEASURED, "measured a grid the other process cached"
    assert (plan.forward.threads, plan.inverse.threads) == (count, count)


CORRUPT = {
    "not JSON": "{",
    "a list": [],
    "another version": "version",
    "a version 1 cache, before the fastest cores' count": "version 1",
    "a version 2 cache, before the pad": "version 2",
    "entries not a mapping": {"version": cpu_tuning.CACHE_VERSION, "entries": []},
    "rows a string": "rows",
    "rows zero": "zero",
    "pad missing": "pad missing",
    "pad not the one measured": "pad",
    "tile missing": "tile missing",
    "tile not a candidate": "tile",
    "store missing": "store missing",
    "store not a bool": "store not a bool",
    "a version 7 cache, before the store": "version 7",
    "a version 8 cache, before the control": "version 8",
    "control missing": "control missing",
    "control negative": "control negative",
    "control past the drift allowed": "control past",
    "control not a number": "control nan",
    "threads missing": "threads",
    "no timestamp": "timestamp",
    "stale": "stale",
    "time zone": "zone",
    "in the future": "future",
    "rows past the grid": "past",
    "more threads than usable": "threads above",
}


def corrupt(name):
    """Return the cache content ``CORRUPT[name]`` stands for."""
    content = CORRUPT[name]
    entries = {
        "rows": entry_with(rows="8"),
        "zero": entry_with(rows=0),
        "pad missing": entry_with(pad_bytes=None),
        "pad": entry_with(pad_bytes=cpu_blocked.PAD_BYTES // 2),
        "tile missing": entry_with(tile=None),
        "tile": entry_with(tile=max(TILES) + 1),
        "store missing": entry_with(streamed=None),
        "store not a bool": entry_with(streamed=1),
        "control missing": entry_with(control_drift=None),
        "control negative": entry_with(control_drift=-NEAR),
        "control past": entry_with(control_drift=cpu_tuning.CONTROL_DRIFT + NEAR),
        "control nan": entry_with(control_drift=float("nan")),
        "threads": entry_with(threads=None),
        "timestamp": entry_with(timestamp=None),
        "stale": entry_with(timestamp=(datetime.now() - STALE).isoformat()),
        "zone": entry_with(timestamp=datetime.now(timezone.utc).isoformat()),
        "future": entry_with(timestamp=(datetime.now() + AHEAD).isoformat()),
        # Each fine on its own; together more rows than the grid's threads hold.
        "past": entry_with(rows=NX // THREADS + 1),
        "threads above": entry_with(rows=1, threads=TEST_THREADS + 1),
    }
    if content == "version":
        return {**cached(entry_with()), "version": "0"}
    if content in ("version 1", "version 2", "version 7", "version 8"):
        return {**cached(entry_with()), "version": content.split()[1]}
    if isinstance(content, str) and content in entries:
        return cached(entries[content])
    return content


@pytest.mark.parametrize("name", sorted(CORRUPT))
def test_a_corrupt_cache_is_measured_over(blocking, name):
    """Measured again, and a usable file written in its place.

    Catches a crash on a bad file, and trust in a bad or stale entry.
    """
    write_cache(corrupt(name))
    MEASURED.clear()
    assert settle().rows == ROWS
    assert len(MEASURED) == 1, "trusted the cache"
    assert usable(read_cache()["entries"][key_of()])


def test_while_another_process_tunes_this_one_runs_unblocked(blocking):
    """A fresh lock: no measurement, no file, the lock left to its owner.

    Catches two processes timing each other's load.
    """
    lock_file().touch()
    assert settle() is None
    assert tune_cpu_step((NX, NY)) is None
    assert not MEASURED
    assert not get_blocking_cache_path().exists()
    assert lock_file().exists(), "took another process's lock"


def test_a_grid_another_process_was_tuning_is_asked_for_again(blocking):
    """A grid tuned elsewhere runs unblocked until BUSY_RETRY, then settles."""
    lock_file().touch()
    assert settle() is None
    lock_file().unlink()
    assert settle() is None and not MEASURED, "asked again before BUSY_RETRY"
    for key in cpu_tuning._BUSY_UNTIL:  # as BUSY_RETRY later
        cpu_tuning._BUSY_UNTIL[key] -= cpu_tuning.BUSY_RETRY
    assert settle().rows == ROWS
    assert len(MEASURED) == 1


def test_a_busy_grid_is_announced_once(blocking, monkeypatch, capsys):
    """Catches the notice repeated at every retry while the other process tunes."""
    monkeypatch.delenv("NLSE_QUIET")
    lock_file().touch()
    assert settle() is None
    for key in cpu_tuning._BUSY_UNTIL:  # as BUSY_RETRY later, the lock still held
        cpu_tuning._BUSY_UNTIL[key] -= cpu_tuning.BUSY_RETRY
    assert settle() is None
    assert capsys.readouterr().out.count("Another process is tuning") == 1


def test_a_plan_of_a_real_array_is_not_blocked(blocking):
    """Catches the blocked step, which transforms complex rows, offered one."""
    assert settle(dtype=np.float64) is None
    assert not MEASURED


def test_a_first_run_says_it_is_tuning(blocking, monkeypatch, capsys):
    """Catches a first step that stalls for seconds without a word."""
    monkeypatch.delenv("NLSE_QUIET")
    settle()
    assert "Tuning the CPU step for" in capsys.readouterr().out


@pytest.mark.parametrize("streamed, store", [(True, "streamed"), (False, "plain")])
def test_a_tuning_says_which_store_it_kept(monkeypatch, capsys, streamed, store):
    """Catches an announcement that names the other store, or none."""
    monkeypatch.delenv("NLSE_QUIET", raising=False)
    entry = entry_with(streamed=streamed)
    cpu_tuning._announce(TUNED_GRID, np.dtype(np.complex64), entry)
    assert f"{store} stores" in capsys.readouterr().out


def test_the_processor_s_name_is_one_a_file_name_holds():
    """Catches a name with spaces or slashes, or none, in the key and wisdom file."""
    *_, cpu = cpu_tuning.processor()
    assert re.fullmatch(r"[A-Za-z0-9.-]+", cpu), cpu


def test_linux_names_the_processor_by_its_model_name(tmp_path, monkeypatch):
    """The model name line of /proc/cpuinfo, whatever lines come before it."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen 3 4100 4-Core Processor\n"
    )
    monkeypatch.setattr(cpu_tuning, "CPUINFO", cpuinfo)
    assert cpu_tuning._cpuinfo_name().strip() == "AMD Ryzen 3 4100 4-Core Processor"
    cpuinfo.write_text("processor\t: 0\nCPU part\t: 0xd0c\n")
    assert cpu_tuning._cpuinfo_name() is None


def test_a_stale_lock_is_taken_over(blocking):
    """A lock older than LOCK_STALE_AFTER was left by a dead process.

    Catches a crashed tuning that keeps every later process unblocked.
    """
    lock_file().touch()
    then = time.time() - tuning_cache.LOCK_STALE_AFTER - 1
    os.utime(lock_file(), (then, then))
    assert settle().rows == ROWS
    assert len(MEASURED) == 1
    assert not lock_file().exists(), "the lock was left behind"


def measured_while_taken_over(backend, shape, dtype, threads):
    """Measure as a tuning that outlived LOCK_STALE_AFTER and lost its lock."""
    lock_file().unlink()
    lock_file().write_text(OTHER_OWNER)
    return fixed_entry(backend, shape, dtype, threads)


def test_a_lock_taken_over_is_left_to_its_new_owner(blocking, monkeypatch):
    """Catches a late tuning that removes the lock another process now holds."""
    monkeypatch.setattr(cpu_tuning, "_measure", measured_while_taken_over)
    assert settle().rows == ROWS
    assert lock_file().exists(), "removed the lock of the process that took it over"
    assert lock_file().read_text() == OTHER_OWNER


def test_an_unreadable_lock_is_left_alone(blocking):
    """Catches a release that raises out of the tuning's ``finally``."""
    lock_file().write_bytes(UNREADABLE_LOCK)
    tuning_cache.release_lock(lock_file(), cpu_tuning.LABEL)
    assert lock_file().read_bytes() == UNREADABLE_LOCK


def exit_by_busy_grids():
    """In a forked child: exit 0 if it waits for no grid, 1 if it inherited one."""
    os._exit(1 if cpu_tuning._BUSY_UNTIL else 0)


@pytest.mark.untraced
@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
@pytest.mark.filterwarnings("ignore:This process")  # fork of a threaded process
def test_a_forked_child_does_not_inherit_a_wait(monkeypatch):
    """Catches a child that waits on the parent's deadline for a grid."""
    monkeypatch.setitem(cpu_tuning._BUSY_UNTIL, ("a grid",), time.monotonic() + 1)
    child = multiprocessing.get_context("fork").Process(target=exit_by_busy_grids)
    child.start()
    child.join(FORK_TIMEOUT)
    assert child.exitcode == 0, "the child inherited the parent's deadlines"


def test_an_unwritable_cache_warns_and_measures(
    blocking, monkeypatch, tmp_path, capsys
):
    """An unwritable cache warns, naming NLSE_CACHE_DIR; the grid is still tuned."""
    blocker = tmp_path / "a file"
    blocker.write_text("")
    monkeypatch.setenv("NLSE_CACHE_DIR", str(blocker / "cache"))
    monkeypatch.delenv("NLSE_QUIET")
    with pytest.warns(UserWarning, match="NLSE_CACHE_DIR"):
        assert settle().rows == ROWS
    assert len(MEASURED) == 1
    assert "Invalid" not in capsys.readouterr().out


def test_the_switch_off_neither_measures_nor_blocks(blocking, monkeypatch):
    """NLSE_CPU_BLOCKING=0: no step, no measurement, no file."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    assert settle() is None
    assert not MEASURED
    assert not get_blocking_cache_path().exists()


@pytest.mark.usefixtures("own_wisdom")
def test_forcing_measures_over_a_fresh_entry_once(blocking, monkeypatch):
    """NLSE_FORCE_TUNING=1: measured once in the process, cache or not."""
    write_cache(cached(entry_with(rows=None, threads=None)))
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    assert settle().rows == ROWS
    assert settle().rows == ROWS
    assert len(MEASURED) == 1


def test_without_tuning_on_first_run_the_utility_does_it(blocking, monkeypatch):
    """Unmeasured grids run unblocked until tune_cpu_step measures them.

    Catches tune_cpu_step leaving the process with the answer it had.
    """
    monkeypatch.setattr(cpu_tuning, "TUNE_ON_FIRST_RUN", False)
    assert settle() is None
    assert not MEASURED
    assert tune_cpu_step((NY, NX))["rows"] == ROWS
    assert settle().rows == ROWS


def phased_time(seconds, taken, run, arguments):
    """Stand in for ``_time_per_step``, the unblocked step's time in two phases.

    Args:
        seconds (tuple): s a step of the unblocked step takes in the first
            ranking, then after it.
        taken (list): The unblocked runs timed so far; this one is added.
        run (Callable): The run timed; a blocked one takes ``UNBLOCKED_S``.
        arguments (tuple): Its arguments, unused.

    Returns:
        float: s a step.
    """
    if run is not cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    taken.append(run)
    counts = cpu_tuning._fft_thread_counts(cpu_fft.pool_threads())
    return seconds[len(taken) > cpu_tuning.ROUNDS * len(counts)]


def script_control(monkeypatch, name):
    """Turn blocking on, each tuning measured, its timer as ``CONTROLS[name]``.

    Returns:
        list: The unblocked runs timed so far, for ``phased_time``.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    taken: list = []
    timing = partial(phased_time, CONTROLS[name][:2], taken)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", timing)
    return taken


@pytest.mark.parametrize("name", sorted(CONTROLS))
def test_a_tuning_is_cached_only_where_its_control_held(monkeypatch, name):
    """Kept where the unblocked step moved by CONTROL_DRIFT at most, either way.

    Catches a choice another process's load made, cached for every process
    after; the drift taken one way only; and the threshold dropped or halved.
    """
    taken = script_control(monkeypatch, name)
    assert not cpu_tuning._candidates((NY, NX), np.dtype(np.complex64), TEST_THREADS)
    assert settle() is None and taken, "not measured"
    assert get_blocking_cache_path().exists() is CONTROLS[name][2]


@pytest.mark.parametrize("name", sorted(CONTROLS))
def test_a_tuning_with_candidates_takes_its_control_after_the_duel(monkeypatch, name):
    """The drift of a grid with blocked candidates is its unblocked step's.

    Catches the control dropped, or taken before the rankings, where a
    blocked step is what the cache would keep.
    """
    script_control(monkeypatch, name)
    shape, dtype = TUNED_GRID, np.dtype(np.complex64)
    assert cpu_tuning._candidates(shape, dtype, TEST_THREADS)
    entry = cpu_tuning._measure(CPUBackend(), shape, dtype, TEST_THREADS)
    start_s, end_s, held = CONTROLS[name]
    moved = max(start_s / end_s, end_s / start_s) - 1
    assert entry["control_drift"] == pytest.approx(moved)
    assert cpu_tuning._control_held(entry) is held


def test_a_disturbed_tuning_is_kept_by_its_process_then_measured_again(
    monkeypatch, capsys
):
    """Its process takes the step and count it chose; the next process measures.

    Catches a disturbed tuning measured again at each use in its process, or
    never again after, and one whose message is lost.
    """
    taken = script_control(monkeypatch, "busy at the start")
    monkeypatch.delenv("NLSE_QUIET")
    count = cpu_tuning._fft_thread_counts(cpu_fft.pool_threads())[0]
    assert settle() is None
    timed = len(taken)
    assert "busy during this tuning" in capsys.readouterr().out
    assert settle() is None and transform_threads() == (count, count)
    assert len(taken) == timed, "measured again in the same process"
    assert not get_blocking_cache_path().exists(), "the disturbed tuning was cached"
    cpu_tuning._forget_settled()  # as a new process
    script_control(monkeypatch, "steady")  # on a quiet machine
    assert settle() is None
    entries = read_cache()["entries"]
    assert entries[key_of()]["control_drift"] == 0
    assert entries[fft_key()]["fft_threads"] == count


def test_the_control_drift_is_the_largest_move_either_way():
    """Catches a drift that misses a run sped up, or reads only the first run."""
    assert cpu_tuning._drift([1.0, 1.0], [1.0, 1.0]) == 0
    assert cpu_tuning._drift([1.0, 2.0], [1.0, 1.0]) == pytest.approx(1.0)
    assert cpu_tuning._drift([1.0, 1.0], [1.0, 1.5]) == pytest.approx(0.5)


def scripted_time(blocked, run, arguments):
    """Stand in for ``_time_per_step``: 1 s unblocked, ``blocked`` s blocked."""
    return 1.0 if run is cpu_tuning._unblocked_steps else blocked


@pytest.mark.parametrize(
    "blocked,chosen", [(0.85, True), (0.9, True), (0.92, False), (1.1, False)]
)
def test_the_blocked_step_is_chosen_only_by_the_margin(monkeypatch, blocked, chosen):
    """Faster by more than MARGIN, or not chosen: 0.92 wins by 8.7%.

    Catches the comparison turned round, and the margin dropped or halved.
    """
    monkeypatch.setattr(cpu_tuning, "_time_per_step", partial(scripted_time, blocked))
    shape, dtype = TUNED_GRID, np.dtype(np.complex64)
    assert cpu_tuning._candidates(shape, dtype, TEST_THREADS)
    entry = cpu_tuning._measure(CPUBackend(), shape, dtype, TEST_THREADS)
    assert (entry["rows"] is not None) is chosen
    assert entry["blocked_ms"] == pytest.approx(blocked * 1e3)


def scripted_pad_time(unpadded, padded, run, arguments):
    """Stand in for ``_time_per_step``: s by unblocked, unpadded or padded."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    return padded if arguments[0].pad_bytes else unpadded


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(PAD_TIMES))
def test_a_forced_tuning_stores_its_pad_and_keeps_the_bits(monkeypatch, dtype, case):
    """The pad is kept only by MARGIN, before blocking is decided, and cached.

    Catches the pad's duel turned round, its margin dropped, or held after
    the blocked step lost unpadded; a choice not cached or not read back; and
    a padded step that rounds otherwise.
    """
    unpadded_s, padded_s, kept = PAD_TIMES[case]
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    timing = partial(scripted_pad_time, unpadded_s, padded_s)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", timing)
    pad = cpu_blocked.PAD_BYTES if kept else 0
    entry = tune_cpu_step(TUNED_GRID, dtype, force=True)
    assert entry["rows"] is not None and entry["pad_bytes"] == pad
    assert entry["blocked_ms"] == pytest.approx(
        (padded_s if kept else unpadded_s) * 1e3
    )
    assert read_cache()["entries"][key_of(TUNED_GRID, dtype)]["pad_bytes"] == pad
    step = settle(TUNED_GRID, dtype)
    assert step.pad_bytes == pad
    rng = np.random.default_rng(4)
    field = rng.normal(size=TUNED_GRID) + 1j * rng.normal(size=TUNED_GRID)
    field = field.astype(dtype)
    rows = (unit_phases(rng, TUNED_GRID[0]) / field.size).astype(dtype)
    columns = unit_phases(rng, TUNED_GRID[1]).astype(dtype)
    nonlinear = NONLINEAR["saturable, lossy"][1]
    unpadded = BlockedStep(TUNED_GRID, np.dtype(dtype), step.rows, step.threads)
    expected = unpadded(field.copy(), factors_of(rows, columns), None, nonlinear)
    got = step(field, factors_of(rows, columns), None, nonlinear)
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"


def scripted_tile_time(run, arguments):
    """Stand in for ``_time_per_step``: s by unblocked, or by the step's tile."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    return TILE_SECONDS[arguments[0].tile] * TILE_PAD_FACTOR[arguments[0].pad_bytes]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_forced_tuning_stores_the_fastest_tile(monkeypatch, dtype):
    """The fastest of TILES, cached, read back and stepped on.

    Catches the tile left at its default, one not cached or not read back,
    and the tile lost when the pad or the row plans are chosen after it.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", scripted_tile_time)
    fastest = min(TILE_SECONDS, key=TILE_SECONDS.get)
    assert fastest != TILES[0], "the default would pass without a tuning"
    entry = tune_cpu_step(TUNED_GRID, dtype, force=True)
    assert entry["rows"] is not None and entry["tile"] == fastest
    assert read_cache()["entries"][key_of(TUNED_GRID, dtype)]["tile"] == fastest
    assert settle(TUNED_GRID, dtype).tile == fastest


def noted_increment_time(buffers, run, arguments):
    """Stand in for ``_time_per_step``: the block wins; note each step's increment."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    buffers.add(id(arguments[0].increment))
    return UNBLOCKED_S / 2


def test_a_tuning_holds_one_increment_buffer(monkeypatch):
    """complex64's candidates, and the tiles, pads and plans after, share one buffer.

    Catches a field-sized buffer per candidate, all held at once: 15 of them,
    480 MiB, at 2048^2 on 16 threads.
    """
    buffers = set()
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(
        cpu_tuning, "_time_per_step", partial(noted_increment_time, buffers)
    )
    entry = tune_cpu_step(TUNED_GRID, np.complex64, force=True)
    assert entry["rows"] is not None, "nothing blocked was timed"
    assert len(buffers) == 1, f"{len(buffers)} increment buffers"


INCREMENT_REFUSED = {
    "at complex128": (np.complex128, (NY, NX), True),
    "of another shape": (np.complex64, (NY, NX + 1), True),
    "read-only": (np.complex64, (NY, NX), False),
}


@pytest.mark.parametrize("case", sorted(INCREMENT_REFUSED))
def test_an_increment_buffer_the_step_cannot_take_is_refused(case):
    """A shared buffer the passes would overrun, or write where they may not."""
    dtype, shape, writeable = INCREMENT_REFUSED[case]
    buffer = np.zeros(shape, np.complex64)
    buffer.flags.writeable = writeable
    with pytest.raises(ValueError, match="increment"):
        BlockedStep((NY, NX), np.dtype(dtype), ROWS, THREADS, increment=buffer)


def scripted_store_time(times, run, arguments):
    """Stand in for ``_time_per_step``: s unblocked, or by the step's store and pad."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    return times[(int(arguments[0].streamed), arguments[0].pad_bytes)]


def noted_store_time(timed, times, run, arguments):
    """``scripted_store_time``, noting in ``timed`` whether a streamed step ran."""
    timed.append(run is cpu_tuning._blocked_steps and arguments[0].streamed)
    return scripted_store_time(times, run, arguments)


@pytest.mark.parametrize("case", sorted(STORE_TIMES))
def test_a_forced_tuning_stores_the_faster_store(monkeypatch, case):
    """The faster store, by any amount, its pad chosen for it, cached and read back.

    Catches the store's duel turned round or given a margin, the pad kept from
    the streamed step, and a store not cached or not read back.
    """
    times, kept, pad = STORE_TIMES[case]
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(cpu_tuning, "STREAMED_STORES", True)
    monkeypatch.setattr(
        cpu_tuning, "_time_per_step", partial(scripted_store_time, times)
    )
    entry = tune_cpu_step(TUNED_GRID, np.complex64, force=True)
    assert entry["rows"] is not None
    assert (entry["streamed"], entry["pad_bytes"]) == (kept, pad)
    assert entry["blocked_ms"] == pytest.approx(times[(int(kept), pad)] * 1e3)
    assert read_cache()["entries"][key_of(TUNED_GRID)]["streamed"] is kept
    step = settle(TUNED_GRID)
    assert (step.streamed, step.pad_bytes) == (kept, pad)


def scripted_rows_time(rows, run, arguments):
    """Stand in for ``_time_per_step``: s unblocked, or by the store and ``rows``."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    return ROWS_SECONDS[(arguments[0].streamed, arguments[0].rows == rows)]


def test_each_store_is_tuned_on_its_own_rows(monkeypatch):
    """Catches the plain store timed only on the rows the streamed layout chose."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(cpu_tuning, "STREAMED_STORES", True)
    candidates = cpu_tuning._candidates(
        TUNED_GRID, np.dtype(np.complex64), TEST_THREADS
    )
    rows = candidates[0][0]
    assert {r for r, _ in candidates} != {rows}, "one block size: nothing to choose"
    monkeypatch.setattr(cpu_tuning, "_time_per_step", partial(scripted_rows_time, rows))
    entry = tune_cpu_step(TUNED_GRID, np.complex64, force=True)
    assert (entry["rows"], entry["streamed"]) == (rows, False)
    assert entry["blocked_ms"] == pytest.approx(ROWS_SECONDS[(False, True)] * 1e3)


def test_a_library_without_streamed_stores_times_only_plain(monkeypatch):
    """Catches a streamed step timed, kept or read back where the library has none."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    monkeypatch.setattr(cpu_tuning, "STREAMED_STORES", False)
    timed = []
    times = STORE_TIMES["streamed kept"][0]
    monkeypatch.setattr(
        cpu_tuning, "_time_per_step", partial(noted_store_time, timed, times)
    )
    entry = tune_cpu_step(TUNED_GRID, np.complex64, force=True)
    assert entry["rows"] is not None and entry["streamed"] is False
    assert not any(timed), "a streamed step was timed"
    assert not usable(entry_with(streamed=True))


def named_time(run, arguments):
    """Stand in for ``_time_per_step``: what CANDIDATE_SECONDS says of ``run``."""
    return CANDIDATE_SECONDS[run]


def test_the_candidate_ranked_first_is_the_fastest(monkeypatch):
    """Catches the slowest block size, or simply the first, going to the duel."""
    monkeypatch.setattr(cpu_tuning, "_time_per_step", named_time)
    first = cpu_tuning._fastest([(name, ()) for name in CANDIDATE_SECONDS])
    assert list(CANDIDATE_SECONDS)[first] == "fast"


def round_time(taken, run, arguments):
    """Stand in for ``_time_per_step``: the next of ROUND_SECONDS for ``run``."""
    taken.append(run)
    return ROUND_SECONDS[run][taken.count(run) - 1]


def test_a_candidate_is_ranked_by_its_best_round(monkeypatch):
    """Catches a ranking by the last round, when the machine was busy then."""
    monkeypatch.setattr(cpu_tuning, "_time_per_step", partial(round_time, []))
    monkeypatch.setattr(cpu_tuning, "ROUNDS", len(ROUND_SECONDS["early"]))
    first = cpu_tuning._fastest([(name, ()) for name in ROUND_SECONDS])
    assert list(ROUND_SECONDS)[first] == "early"


def recorded_time(order, run, arguments):
    """Stand in for ``_time_per_step``: note which run was timed, 1 s each."""
    order.append(run)
    return 1.0


def test_the_duel_times_both_runs_as_often_and_in_turn(monkeypatch):
    """The duel times each side DUEL_ROUNDS times, alternating who goes first."""
    order = []
    monkeypatch.setattr(cpu_tuning, "_time_per_step", partial(recorded_time, order))
    cpu_tuning._duel(("plain", ()), ("blocked", ()))
    assert order.count("plain") == order.count("blocked") == cpu_tuning.DUEL_ROUNDS
    first = [("plain", "blocked")[i % 2] for i in range(cpu_tuning.DUEL_ROUNDS)]
    assert order[::2] == first


def test_a_real_measurement_is_a_usable_entry(monkeypatch):
    """Timed for real on a small grid, candidates and all: an entry that agrees.

    Catches a measurement that fails on a real step.
    """
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    shape, dtype = TUNED_GRID, np.dtype(np.complex64)
    assert cpu_tuning._candidates(shape, dtype, TEST_THREADS), "nothing blocked"
    entry = tune_cpu_step(shape, dtype)
    # Whether the control held is the machine's load, not the measurement's doing.
    assert cpu_tuning._usable({**entry, "control_drift": NO_DRIFT}, shape, TEST_THREADS)
    assert entry["control_drift"] >= NO_DRIFT
    if entry["rows"] is not None:
        assert entry["blocked_ms"] * (1 + cpu_tuning.MARGIN) < entry["unblocked_ms"]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_candidates_are_the_block_sizes_every_thread_gets_one_of(dtype):
    """Each a BLOCK_BYTES block, no larger than a share of the grid."""
    shape, threads = (512, 256), 8
    width = np.dtype(dtype)
    candidates = cpu_tuning._candidates(shape, width, threads)
    sizes = {max(1, b // (shape[0] * width.itemsize)) for b in cpu_tuning.BLOCK_BYTES}
    assert candidates, "nothing to measure"
    assert all(rows in sizes for rows, _ in candidates)
    assert all(rows * count <= min(shape) for rows, count in candidates)
    assert {count for _, count in candidates} <= set(cpu_tuning._thread_counts(threads))


@pytest.mark.parametrize("reported,counts", REPORTED)
def test_the_counts_are_the_divisors_then_the_fastest_cores(
    monkeypatch, reported, counts
):
    """All threads first, so a tie keeps them, as before the fastest cores.

    Catches the fastest cores' count left out, or past the threads usable.
    """
    monkeypatch.setattr(cpu_tuning, "_performance_threads", lambda: reported)
    assert cpu_tuning._thread_counts(ALL) == counts


def test_one_thread_is_measured_on_one():
    """Catches a count of 0 from the divisors."""
    assert cpu_tuning._thread_counts(1) == [1]


def sysctl_count():
    """Return what ``sysctl -n`` says of the fastest cores, or None if it cannot."""
    tool = shutil.which("sysctl")
    if tool is None:
        return None
    name = cpu_tuning.PERFORMANCE_CPUS_SYSCTL.decode()
    done = subprocess.run(
        [tool, "-n", name], capture_output=True, text=True, timeout=SYSCTL_TIMEOUT
    )
    return int(done.stdout) if done.returncode == 0 else None


def test_the_fastest_cores_are_what_sysctl_says():
    """On macOS the count ``sysctl -n`` prints, where it prints one; else None.

    Catches a read that always fails, and a status or value read wrongly.
    """
    if sys.platform != "darwin":
        assert cpu_tuning._performance_threads() is None
        return
    expected = sysctl_count()
    if expected is None:
        pytest.skip("sysctl knows no performance levels here")
    assert cpu_tuning._performance_threads() == expected


def test_a_name_the_os_lacks_reads_as_none(monkeypatch):
    """MacOS 11, or a Mac of one kind of core: no count, not a crash."""
    monkeypatch.setattr(cpu_tuning, "PERFORMANCE_CPUS_SYSCTL", b"hw.no.such.name")
    cpu_tuning._performance_threads.cache_clear()
    try:
        assert cpu_tuning._performance_threads() is None
    finally:
        cpu_tuning._performance_threads.cache_clear()


def test_the_fastest_cores_count_is_measured_and_run_on(blocking, monkeypatch):
    """A candidate on that count; an entry of it steps in that many shares.

    Catches the count left out of the candidates, and a step that runs on
    another count than the one cached.
    """
    monkeypatch.setattr(cpu_tuning, "_performance_threads", lambda: THREADS)
    width = np.dtype(np.complex64)
    candidates = cpu_tuning._candidates((512, 512), width, TEST_THREADS)
    assert THREADS in {count for _, count in candidates}, "not measured"
    write_cache(cached(entry_with()))
    step = settle()
    assert step.threads == len(step._scratch) == THREADS, "steps on another count"


@pytest.mark.parametrize(
    "shape,dtype,message",
    [
        ((4, 4, 4), np.complex64, r"shape must be \(NY, NX\)"),
        ((0, 8), np.complex64, r"shape must be \(NY, NX\)"),
        ((8, 8), float, "dtype must be complex64 or complex128"),
    ],
    ids=["3D grid", "empty grid", "real dtype"],
)
def test_the_utility_refuses_what_it_cannot_tune(shape, dtype, message):
    """A 3D grid, an empty one, a real dtype, each by its own refusal."""
    with pytest.raises(ValueError, match=message):
        tune_cpu_step(shape, dtype)


# ── Through the solver ───────────────────────────────────────────────────────


def beam(simu, dtype, batch=None):
    """Return a Gaussian with a tilt on the solver's grid."""
    field = np.exp(-(simu.XX**2 + simu.YY**2) / (WINDOW / 4) ** 2)
    field = (field * np.exp(1j * simu.XX / WINDOW * 20)).astype(dtype)
    return field if batch is None else np.broadcast_to(field, (batch, *field.shape))


def run(solver, dtype, splitting, batch=None, steps=SOLVER_STEPS):
    """Propagate ``steps`` steps of a SOLVERS entry and return the field."""
    cls, physics, delta_z = SOLVERS[solver]
    simu = make(cls, "CPU", n=N, **physics)
    return np.asarray(
        simu.out_field(
            beam(simu, dtype, batch).copy(),
            steps * delta_z,
            delta_z=delta_z,
            splitting=splitting,
            verbose=False,
            plot=False,
        )
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.parametrize("solver", sorted(SOLVERS))
@pytest.mark.filterwarnings("ignore:splitting=")
def test_the_solver_steps_blocked_to_the_unblocked_result(
    blocking, monkeypatch, solver, splitting, dtype
):
    """Each splitting takes the blocked step, and lands where it did unblocked.

    Catches the gate left shut for CPU, and a step handed the wrong half.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = run(solver, dtype, splitting)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = run(solver, dtype, splitting)
    assert len(CountingStep.taken) >= SOLVER_STEPS, "the blocked step was not taken"
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error <= SOLVER_EPS_BOUND * np.finfo(dtype).eps, f"{error:.2e}"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("potential", ["real", "complex"])
def test_a_potential_at_the_field_width_is_blocked_too(
    blocking, monkeypatch, dtype, potential
):
    """A solver's potential is read at the field's width: the step still blocks.

    Catches the hook's potential check declining what the solver always passes.
    """
    rng = np.random.default_rng(2)
    V = 0.1 * rng.normal(size=(N, N))
    if potential == "complex":
        V = V + 0.01j
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    simu = make(NLSE, "CPU", n=N, V=V)
    field = beam(simu, dtype).copy()
    simu.out_field(
        field,
        SOLVER_STEPS * 5e-6,
        delta_z=5e-6,
        splitting=Splitting.STRANG,
        verbose=False,
        plot=False,
    )
    assert CountingStep.taken, "the potential declined the blocked step"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.filterwarnings("ignore:splitting=")
def test_a_batch_takes_its_linear_step_blocked(blocking, monkeypatch, dtype):
    """A batch declines the split step, then takes each member's linear step blocked.

    Catches a stack's plan that does not reach its grid's step.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = run("NLSE", dtype, Splitting.LIE, batch=COUPLED_BATCH)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = run("NLSE", dtype, Splitting.LIE, batch=COUPLED_BATCH)
    assert not CountingStep.taken, "took the split step on a batch"
    assert len(CountingStep.linear_taken) >= COUPLED_BATCH * SOLVER_STEPS
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error <= SOLVER_EPS_BOUND * np.finfo(dtype).eps, f"{error:.2e}"


def white_noise(shape, dtype):
    """Return complex white noise of unit variance per part, of COUPLED_SEED.

    Args:
        shape (tuple): The field's.
        dtype (np.dtype): Complex width.

    Returns:
        np.ndarray: The noise.
    """
    real, imaginary = np.random.default_rng(COUPLED_SEED).standard_normal((2, *shape))
    return (real + 1j * imaginary).astype(dtype)


def coupled_solver():
    """Return a CPU CNLSE on N whose components' wavenumbers differ."""
    simu = make(CNLSE, "CPU", n=N, symmetric=False)
    simu.k2 = COUPLED_K2_RATIO * simu.k
    return simu


def coupled_run(dtype, splitting, batch):
    """Propagate white noise in a CNLSE whose components differ; return it.

    Args:
        dtype (np.dtype): Complex width.
        splitting (Splitting): The composition.
        batch (int or None): Members, or None for one field.

    Returns:
        np.ndarray: The field, ``([batch,] COMPONENTS, N, N)``.
    """
    delta_z = SOLVERS["NLSE"][2]
    shape = (COMPONENTS, N, N) if batch is None else (batch, COMPONENTS, N, N)
    out = coupled_solver().out_field(
        white_noise(shape, dtype),
        SOLVER_STEPS * delta_z,
        delta_z=delta_z,
        splitting=splitting,
        verbose=False,
        plot=False,
    )
    return np.asarray(out)


def two_step_runs(dtype):
    """Run one coupled solver at its step, then at STEP_RATIO of it.

    Args:
        dtype (np.dtype): Complex width.

    Returns:
        list: The two fields, in run order.
    """
    simu = coupled_solver()
    field = white_noise((COMPONENTS, N, N), dtype)
    steps = [SOLVERS["NLSE"][2], STEP_RATIO * SOLVERS["NLSE"][2]]
    return [
        np.asarray(
            simu.out_field(
                field, SOLVER_STEPS * dz, delta_z=dz, verbose=False, plot=False
            )
        )
        for dz in steps
    ]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.filterwarnings("ignore:splitting=")
def test_a_second_step_size_steps_blocked_to_its_unblocked_result(
    blocking, monkeypatch, dtype
):
    """Each run of one solver steps by factors of its own step size.

    Catches the factors cached for the first run's step stepping the second.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = two_step_runs(dtype)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = two_step_runs(dtype)
    assert len(CountingStep.linear_taken) >= 2 * COMPONENTS * SOLVER_STEPS, "unblocked"
    for run, (want, have) in enumerate(zip(expected, got, strict=True)):
        error = np.abs(have - want).max() / np.abs(want).max()
        assert error <= SOLVER_EPS_BOUND * np.finfo(dtype).eps, (
            f"run {run}: {error:.2e}"
        )


def test_a_step_built_for_another_state_has_no_plane_factors():
    """A propagator the solver changed since building has no factors per plane.

    Catches ``_plane_factors`` building the factors of the solver as it is
    now, here of another k2, for a step of the solver as it was.
    """
    simu = coupled_solver()
    step = simu._step_for(np.dtype(np.complex64), SOLVERS["NLSE"][2])
    assert simu._plane_factors(step) is not None, "no factors to go stale"
    simu.k2 = STALE_K2_RATIO * simu.k
    assert simu._plane_factors(step) is None


def ddgpe_run():
    """Return DDGPE's fields after SOLVER_STEPS of DDGPE_STEP, with no pump."""
    zero_r = np.zeros((SMALL, SMALL), np.complex64)
    zero_t = np.zeros(SOLVER_STEPS, np.complex64)
    out = DDGPE(**ARGUMENTS[DDGPE]).out_field(
        random_field((COMPONENTS, SMALL, SMALL)),
        SOLVER_STEPS * DDGPE_STEP,
        None,
        delta_z=DDGPE_STEP,
        verbose=False,
        callback_args=[(zero_r, zero_t, zero_r, zero_t)],
    )
    return np.asarray(out)


def test_a_cavity_runs_unblocked_and_unchanged(blocking, monkeypatch):
    """DDGPE with blocking on is its unblocked run, to the bit, no plane blocked.

    Catches the cavity's cross term stepped by factors per axis it lacks.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = ddgpe_run()
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = ddgpe_run()
    assert CountingStep.linear_taken == [], "a cavity plane was blocked"
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), "bits moved"


@pytest.mark.parametrize("batch", [None, COUPLED_BATCH])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.filterwarnings("ignore:splitting=")
def test_the_coupled_solver_steps_blocked_to_the_unblocked_result(
    blocking, monkeypatch, splitting, dtype, batch
):
    """Each component takes its own linear step blocked, to the unblocked result.

    The components' wavenumbers differ by COUPLED_K2_RATIO: one stepped by the
    other's propagator lands far past the bound. Catches the coupled step
    silently left unblocked too.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = coupled_run(dtype, splitting, batch)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = coupled_run(dtype, splitting, batch)
    planes = COMPONENTS * (batch or 1)
    assert len(CountingStep.linear_taken) >= planes * SOLVER_STEPS, "not blocked"
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error <= SOLVER_EPS_BOUND * np.finfo(dtype).eps, f"{error:.2e}"


def test_a_cavity_s_propagator_has_no_factors_per_plane():
    """DDGPE's cavity dispersion has a cross term: its linear step stays unblocked."""
    assert DDGPE(**ARGUMENTS[DDGPE])._dispersion_planes() is None


def test_a_stack_s_plan_steps_on_its_grid_s_step(blocking):
    """A coupled plan returns its planes' grid's step, and keeps its own buffer.

    Catches the stack's plan taking the plane's increment buffer, which is
    of one plane, not of the stack.
    """
    plan = CPUBackend().build_fft((COMPONENTS, NY, NX), (-2, -1), np.complex64)[0]
    assert plan.blocked_step() is settle()
    assert plan._blocked is None, "took a plane's buffer for the stack"


class EdgeLoss(NLSE):
    """An NLSE losing ``loss`` of Re(g) dz along x at the grid's edge, at EDGE_STEP."""

    loss = EDGE_LOSS

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Return NLSE's operator with a loss growing as kx^2 along x."""
        rate = self.loss / (np.abs(self.Kxx).max() ** 2 * EDGE_STEP)
        return super()._compute_propagator_rk4() - rate * self.Kxx**2


class MildEdgeLoss(EdgeLoss):
    """An EdgeLoss of MILD_EDGE_LOSS, whose separable form the blocked step takes."""

    loss = MILD_EDGE_LOSS


def edge_run(solver, blocked, monkeypatch):
    """Return a complex64 white noise of EDGE_AMPLITUDE after SOLVER_STEPS steps.

    Args:
        solver (type): EdgeLoss or a subclass.
        blocked (str): NLSE_CPU_BLOCKING.
        monkeypatch (pytest.MonkeyPatch): Sets it.

    Returns:
        np.ndarray: The field.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", blocked)
    simu = make(solver, "CPU", n=N)
    rng = np.random.default_rng(EDGE_SEED)
    noise = rng.standard_normal((2, N, N))
    field = (EDGE_AMPLITUDE * (noise[0] + 1j * noise[1])).astype(np.complex64)
    out = simu.out_field(
        field,
        SOLVER_STEPS * EDGE_STEP,
        delta_z=EDGE_STEP,
        verbose=False,
        plot=False,
        normalize=False,
    )
    return np.asarray(out)


@pytest.mark.parametrize("solver,blocked", [(EdgeLoss, False), (MildEdgeLoss, True)])
def test_a_strong_loss_steps_on_the_grid_and_a_mild_one_blocked(
    blocking, monkeypatch, solver, blocked
):
    """Past INCREMENT_FACTOR_BOUND the step takes the grid; short of it, blocked.

    Catches separable factors handed to the blocked step though its column pass
    overflows on them: the field came out NaN, the factors being finite.
    """
    expected = edge_run(solver, "0", monkeypatch)
    CountingStep.taken.clear()
    got = edge_run(solver, "1", monkeypatch)
    assert bool(CountingStep.taken) == blocked, "blocked" if not blocked else "declined"
    assert np.isfinite(got).all(), "stepped on offsets past complex64's range"
    if blocked:
        eps = np.finfo(np.float32).eps * np.abs(expected).max()
        assert np.max(np.abs(got - expected)) <= SOLVER_EPS_BOUND * eps
    else:
        assert np.array_equal(got, expected), "not the unblocked step"


def test_a_complex64_plane_wave_keeps_its_phase_blocked(blocking):
    """A plane wave's phase is ``-(kx^2 + ky^2) z / (2 k)``, blocked, to round-off.

    Catches a blocked step that multiplies by the whole propagator in complex64,
    or misses its rows, columns or offsets: the wave has a bin along each axis.
    """
    simu = make(NLSE, "CPU", n=PLANE_N, n2=0, alpha=0)
    along_x, along_y = PLANE_BINS
    kx, ky = simu.Kxx[0, along_x], simu.Kyy[along_y, 0]
    z = simu.k * (WINDOW / PLANE_WAIST_FRACTION) ** 2 / 2
    field = np.exp(1j * (kx * simu.XX + ky * simu.YY)).astype(np.complex64)
    out = simu.out_field(
        field,
        z,
        delta_z=z / PLANE_STEPS,
        verbose=False,
        plot=False,
        normalize=False,
    )
    assert len(CountingStep.taken) >= PLANE_STEPS, "the blocked step was not taken"
    exact = np.exp(
        1j * (kx * simu.XX + ky * simu.YY - (kx**2 + ky**2) * z / (2 * simu.k))
    )
    got = float(np.max(np.abs(np.angle(np.asarray(out) / exact))))
    assert got < PLANE_PHASE_ATOL, f"{got:.2e} rad off after {PLANE_STEPS} steps"


def test_an_empty_batch_steps_as_the_product_did():
    """An empty batch comes out empty, of its shape and width, as on 6602876.

    Catches the increment's buffer mapped for no points: mmap refuses 0 B.
    """
    simu = make(NLSE, "CPU", n=N)
    field = np.zeros((0, N, N), np.complex64)
    plans = simu._backend.build_fft(field.shape, (-2, -1), field.dtype)
    propagator = simu._build_propagator(np.dtype(np.complex64), EDGE_STEP)
    out = simu._apply_linear_step(field, propagator, plans)
    assert (out.shape, out.dtype) == (field.shape, field.dtype)


def test_a_plan_steps_on_its_blocked_step_s_increment(blocking):
    """Once its blocked step is settled, a plan's unblocked step uses its buffer.

    Catches a field holding two increment buffers: the plan's and the step's.
    """
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), np.dtype(np.complex64))[0]
    with plan.increment_scratch() as before:
        pass
    step = plan.blocked_step()
    with plan.increment_scratch() as after:
        assert after is step.increment, "not the blocked step's buffer"
        assert after is not None, "no buffer lent"
    assert plan._increment is None and before is not after, "its own kept"


class SignallingLock:
    """A lock that sets ``waiting`` as a thread starts to take it."""

    def __init__(self):
        """Make the lock, free, and the event, unset."""
        self.lock = threading.Lock()
        self.waiting = threading.Event()

    def __enter__(self):
        """Signal, then wait for the lock."""
        self.waiting.set()
        self.lock.acquire()

    def __exit__(self, *exc):
        """Release the lock."""
        self.lock.release()


def scratch_into(plan, results):
    """Append the buffer ``plan.increment_scratch`` lends to results."""
    with plan.increment_scratch() as scratch:
        results.append(scratch)


def test_a_step_settled_while_a_thread_waits_lends_it_its_buffer(blocking):
    """A thread waiting for the plan's lock while the step settles takes its buffer.

    Catches the plan read before its lock: the thread then mapped a buffer of
    its own after the hand-over, and the field had two.
    """
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), np.dtype(np.complex64))[0]
    step = cpu_tuning.blocked_step(plan.backend, plan.shape, plan.dtype)
    plan._stepping = SignallingLock()
    results = []
    with plan._stepping.lock:  # as blocked_step holds it to hand the buffer over
        waiter = threading.Thread(target=scratch_into, args=(plan, results))
        waiter.start()
        plan._stepping.waiting.wait()
        plan._blocked, plan._increment = step, None
    waiter.join()
    assert step.increment is not None, "the step's buffer never mapped"
    assert len(results) == 1 and results[0] is step.increment, "not the step's"
    assert plan._increment is None, "a second buffer mapped"


def test_a_run_gives_the_blocked_step_s_buffers_back(blocking):
    """After a run neither the settled step nor the plans hold an increment.

    Catches a field-sized buffer kept for the process, and a second run that
    reads a freed one.
    """
    simu = make(NLSE, "CPU", NY=NY, NX=NX)
    field = random_field((NY, NX), np.complex64)
    delta_z = SOLVERS["NLSE"][2]
    outputs = []
    for _ in range(2):
        out = simu.out_field(
            field.copy(), 2 * delta_z, delta_z=delta_z, verbose=False, plot=False
        )
        outputs.append(np.array(out))
        step = cpu_tuning.settled_step((NY, NX), np.dtype(np.complex64))
        assert isinstance(step, BlockedStep), "not on the blocked step"
        assert step.increment is None, "the step kept its buffer"
        assert all(plan._increment is None for plan in simu.plans)
    assert CountingStep.taken, "the blocked step was not taken"
    assert np.array_equal(*outputs), "the second run differs"


def test_a_release_leaves_a_step_in_progress_its_buffer():
    """``release`` returns at once while a step or plan is held, and frees after.

    Catches a buffer freed under the native call reading it.
    """
    dtype = np.dtype(np.complex64)
    step = BlockedStep((NY, NX), dtype, ROWS, THREADS)
    with step.held() as buffer:
        step.release()
        assert step.increment is buffer is not None
    step.release()
    assert step.increment is None
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), dtype)[0]
    with plan.increment_scratch() as buffer:
        plan.release()
        assert plan._increment is buffer
    plan.release()
    assert plan._increment is None


def test_a_plan_s_release_frees_its_blocked_step_s_buffer():
    """``CPUPlan.release`` frees the increment of the plan's blocked step too.

    Catches a step no longer settled (re-tuned since) keeping its buffer.
    """
    dtype = np.dtype(np.complex64)
    plan = CPUBackend().build_fft((NY, NX), (-2, -1), dtype)[0]
    step = BlockedStep((NY, NX), dtype, ROWS, THREADS)
    with step.held():
        pass
    plan._blocked = step
    assert step.increment is not None, "no buffer to free"
    plan.release()
    assert step.increment is None


def holds_increment(plan):
    """Return whether a plan, or the blocked step an earlier run left it, holds one."""
    step = plan._blocked
    return plan._increment is not None or (
        step is not None and step.increment is not None
    )


def note_plan_buffer(simu, A, z, i, held):
    """Append to held whether the plan of the run has its increment mapped."""
    held.append(holds_increment(simu.plans[0]))


def test_an_unblocked_run_gives_the_plan_s_buffer_back():
    """A plan holds its increment during an unblocked run, and none after it.

    Catches a field-sized buffer kept on a cached plan.
    """
    simu = make(NLSE, "CPU", n=N)
    delta_z = SOLVERS["NLSE"][2]
    held = []
    simu.out_field(
        random_field((N, N), np.complex64),
        2 * delta_z,
        delta_z=delta_z,
        verbose=False,
        plot=False,
        callback=note_plan_buffer,
        callback_args=(held,),
    )
    assert held and all(held), "no increment held during the run"
    assert not holds_increment(simu.plans[0]), "the plan kept its buffer"


def note_locked(step, seen, build, *arguments):
    """Append whether the step is locked to seen, then call build."""
    seen.append(step._lock.locked())
    return build(*arguments)


@pytest.mark.parametrize(
    "builder, entry",
    [("_arguments", "__call__"), ("_linear_arguments", "linear")],
)
def test_a_step_reads_its_arguments_under_its_lock(monkeypatch, builder, entry):
    """The increment's address is read with the step's lock held.

    Catches a release by another thread freeing it before the native call.
    """
    dtype = np.dtype(np.complex64)
    step = BlockedStep((NY, NX), dtype, ROWS, THREADS)
    seen = []
    recorder = partial(note_locked, step, seen, getattr(step, builder))
    monkeypatch.setattr(step, builder, recorder)
    factors = tuple(np.ones(n, dtype) for n in (NY, NX, NX))
    field = random_field((NY, NX), dtype)
    rest = (None, (DZ, 0.0, G, ISAT)) if entry == "__call__" else ()
    getattr(step, entry)(field, factors, *rest)
    assert seen == [True]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_increment_is_mapped_by_the_first_step(dtype):
    """A fresh step holds no increment; a complex64 one holds it once it steps.

    Catches a field-sized buffer mapped for a step that never runs.
    """
    step = BlockedStep((NY, NX), np.dtype(dtype), ROWS, THREADS)
    assert step.increment is None
    factors = tuple(
        np.ones(n, dtype) for n in (NY, NX, NX)[: 3 if dtype == np.complex64 else 2]
    )
    step.linear(random_field((NY, NX), dtype), factors)
    assert (step.increment is not None) == (dtype == np.complex64)


def run_into(results, index, barrier):
    """Run THREADED_STEPS NLSE steps after ``barrier``, into ``results[index]``."""
    barrier.wait()
    results[index] = run("NLSE", np.complex64, Splitting.LIE, steps=THREADED_STEPS)


def test_two_threads_step_as_they_would_one_after_the_other(blocking):
    """Two runs at once, on one settled step, give the runs one at a time.

    Catches the step's scratch shared between two calls at once.
    """
    expected = run("NLSE", np.complex64, Splitting.LIE, steps=THREADED_STEPS)
    results = [None, None]
    barrier = threading.Barrier(len(results))
    threads = [
        threading.Thread(target=run_into, args=(results, i, barrier))
        for i in range(len(results))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert CountingStep.taken, "the blocked step was not taken"
    for got in results:
        assert np.array_equal(got, expected), "a run was changed by the other"


def child_steps(expected):
    """In a forked child: the blocked step taken, to the parent's result."""
    CountingStep.taken.clear()
    got = run("NLSE", np.complex64, Splitting.LIE)
    assert CountingStep.taken, "the blocked step was not taken in the child"
    assert np.array_equal(got, expected)


@pytest.mark.untraced
@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
@pytest.mark.filterwarnings("ignore:This process")  # fork of a threaded process
def test_a_child_forked_mid_step_steps_blocked(blocking):
    """A child forked while a thread is mid-step still steps blocked."""
    expected = run("NLSE", np.complex64, Splitting.LIE)
    step = settle((N, N))
    context = multiprocessing.get_context("fork")
    with step._lock:  # as a thread of the parent stepping when it forks
        child = context.Process(target=child_steps, args=(expected,))
        child.start()
    child.join(FORK_TIMEOUT)
    hung = child.is_alive()
    if hung:
        child.kill()
        child.join()
    assert not hung, "the forked child hung"
    assert child.exitcode == 0, "the forked child failed"


PHYSICAL_N = 256  # grid of the closed-form tests, as tests/physics/
PHYSICAL_WINDOW = 4e-3  # m
PHYSICAL_WAIST = 200e-6  # m


def linear_solver(**overrides):
    """Return a lossless 2D NLSE with the closed-form tests' grid."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": PHYSICAL_WINDOW,
        "n2": 0,
        "V": None,
        "L": 1e-2,
        "NX": PHYSICAL_N,
        "NY": PHYSICAL_N,
        "Isat": 1e30,
        "backend": "CPU",
    }
    return NLSE(**{**base, **overrides})


@pytest.mark.filterwarnings("ignore:delta_z=")  # the default step, capped
def test_a_blocked_gaussian_beam_diffracts_as_theory_says(blocking):
    """A blocked Gaussian beam has ``w = w0 sqrt(2)`` at one Rayleigh length."""
    simu = linear_solver()
    field = np.exp(-(simu.XX**2 + simu.YY**2) / PHYSICAL_WAIST**2)
    z_rayleigh = simu.k * PHYSICAL_WAIST**2 / 2
    out = np.asarray(
        simu.out_field(
            field.astype(np.complex64),
            z_rayleigh,
            verbose=False,
            plot=False,
            normalize=False,
        )
    )
    intensity = np.abs(out) ** 2
    r_sq = simu.XX**2 + simu.YY**2
    waist = float(np.sqrt(2 * np.sum(intensity * r_sq) / np.sum(intensity)))
    assert CountingStep.taken, "the blocked step was not taken"
    assert waist == pytest.approx(PHYSICAL_WAIST * np.sqrt(2), rel=2e-3)


def test_a_blocked_plane_wave_turns_by_its_saturated_kerr_phase(blocking):
    """``phi = k n2 I z / (1 + I/Isat)``, as in tests/physics/, at Isat = I."""
    n2, z, step = -1e-9, 5e-3, 1e-4
    probe = linear_solver(NX=64, NY=64)
    intensity = 1.0 / (probe.k * abs(n2) * z)  # about one radian of phase
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    simu = linear_solver(NX=64, NY=64, n2=n2, Isat=intensity)
    out = np.asarray(
        simu.out_field(
            (amplitude * np.ones((64, 64))).astype(np.complex64),
            z,
            delta_z=step,
            verbose=False,
            plot=False,
            normalize=False,
        )
    )
    expected = simu.k * n2 * intensity * z / 2
    assert CountingStep.taken, "the blocked step was not taken"
    assert float(np.angle(out[32, 32])) == pytest.approx(expected, rel=1e-3)


# s a step takes in the scripted tuning on the fastest row plans, and on the others.
FASTEST_PLAN_S, OTHER_PLAN_S = 0.4, 0.5
FRESH_ROW_WISDOM = cpu_wisdom.fresh_row_wisdom  # before any test stands in for it


def recorded_row_wisdom(made, shape, dtype):
    """Stand in for ``cpu_wisdom.fresh_row_wisdom``: measure, and record."""
    made.append(FRESH_ROW_WISDOM(shape, dtype))
    return made[-1]


def scripted_plan_time(made, fastest, run, arguments):
    """Stand in for ``_time_per_step``: s by unblocked, or by row plans made."""
    if run is cpu_tuning._unblocked_steps:
        return UNBLOCKED_S
    made_yet = fastest < len(made)
    fast = made_yet and arguments[0].wisdom == made[fastest]
    return FASTEST_PLAN_S if fast else OTHER_PLAN_S


@pytest.mark.usefixtures("own_wisdom")
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("fastest", [0, cpu_wisdom.ROW_CANDIDATES - 1])
def test_a_tuning_keeps_the_fastest_row_plans_and_steps_with_them(
    monkeypatch, dtype, fastest
):
    """ROW_CANDIDATES row plans are timed in the step; the fastest is kept and taken.

    Catches the ranking dropped or turned round, the plan not written to its
    wisdom file or not read back, and a step off the unblocked one. A step
    built again from the file gives the same bits.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    made: list = []
    monkeypatch.setattr(
        cpu_wisdom, "fresh_row_wisdom", partial(recorded_row_wisdom, made)
    )
    monkeypatch.setattr(
        cpu_tuning, "_time_per_step", partial(scripted_plan_time, made, fastest)
    )
    entry = tune_cpu_step(TUNED_GRID, dtype, force=True)
    assert len(made) == cpu_wisdom.ROW_CANDIDATES
    assert entry["rows"] is not None
    assert entry["blocked_ms"] == pytest.approx(FASTEST_PLAN_S * 1e3)
    path = cpu_wisdom.wisdom_path(
        np.dtype(dtype), 1, cpu_wisdom._row_lengths(TUNED_GRID)
    )
    assert path.read_text() == made[fastest]
    step = settle(TUNED_GRID, dtype)
    assert step.wisdom == made[fastest]
    rng = np.random.default_rng(4)
    field = rng.normal(size=TUNED_GRID) + 1j * rng.normal(size=TUNED_GRID)
    field = field.astype(dtype)
    rows = (unit_phases(rng, TUNED_GRID[0]) / field.size).astype(dtype)
    columns = unit_phases(rng, TUNED_GRID[1]).astype(dtype)
    nonlinear = NONLINEAR["saturable, lossy"][1]
    expected = unblocked_step(field, rows, columns, None, nonlinear)
    got = step(field.copy(), factors_of(rows, columns), None, nonlinear)
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error < EPS_BOUND * np.finfo(dtype).eps
    again = BlockedStep(TUNED_GRID, dtype, step.rows, step.threads, step.pad_bytes)
    assert np.array_equal(
        again(field.copy(), factors_of(rows, columns), None, nonlinear), got
    )


@pytest.mark.usefixtures("own_wisdom")
def test_a_row_wisdom_file_without_the_grid_is_measured_and_rewritten():
    """Wisdom FFTW cannot plan the rows from is measured over, once."""
    dtype = np.dtype(np.complex64)
    path = cpu_wisdom.wisdom_path(dtype, 1, tuple(sorted((NY, NX))))
    path.write_text("(junk")
    wisdom = cpu_wisdom.row_wisdom((NY, NX), dtype)
    assert path.read_text() == wisdom
    assert cpu_wisdom.row_wisdom((NY, NX), dtype) == wisdom


def holds_both_directions(shape, dtype, threads):
    """Whether the 2D wisdom file of ``threads`` plans both transforms of ``shape``."""
    known = cpu_wisdom.wisdom_path(dtype, threads).read_text()
    layout = (shape, cpu_fft.contiguous_strides(shape), (0, 1))
    return all(
        cpu_wisdom._from_wisdom(layout, dtype, forward, threads, known) is not None
        for forward in (True, False)
    )


@pytest.mark.usefixtures("own_wisdom")
def test_forced_tuning_measures_each_wisdom_file_once_then_reads_it(monkeypatch):
    """NLSE_FORCE_TUNING=1: the settled step takes the row plans the tuner kept.

    Catches the step measuring a sixth row plan over the fastest of
    ROW_CANDIDATES, and the inverse's planning measured from no wisdom and
    written over the forward's.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: TEST_THREADS)
    made: list = []
    monkeypatch.setattr(
        cpu_wisdom, "fresh_row_wisdom", partial(recorded_row_wisdom, made)
    )
    fastest = cpu_wisdom.ROW_CANDIDATES - 1
    monkeypatch.setattr(
        cpu_tuning, "_time_per_step", partial(scripted_plan_time, made, fastest)
    )
    dtype = np.dtype(np.complex64)
    assert tune_cpu_step(TUNED_GRID, dtype)["rows"] is not None
    assert settle(TUNED_GRID, dtype).wisdom == made[fastest]
    assert len(made) == cpu_wisdom.ROW_CANDIDATES
    assert holds_both_directions(TUNED_GRID, dtype, cpu_fft.pool_threads())


def refuse_every_lock(lock, label):
    """Stand in for tuning_cache.may_measure: another process holds every lock."""
    return False


@pytest.mark.usefixtures("own_wisdom")
def test_the_row_wisdom_is_written_while_another_process_holds_a_lock(monkeypatch):
    """The tuner's winner reaches its file, whatever lock a planning holds.

    Catches the row file behind a lock a 2D file's MEASURE holds for seconds,
    the entry naming row plans no file keeps.
    """
    monkeypatch.setattr(tuning_cache, "may_measure", refuse_every_lock)
    dtype = np.dtype(np.complex64)
    wisdom = FRESH_ROW_WISDOM((NY, NX), dtype)
    cpu_wisdom.keep_row_wisdom((NY, NX), dtype, wisdom)
    path = cpu_wisdom.wisdom_path(dtype, 1, cpu_wisdom._row_lengths((NY, NX)))
    assert path.read_text() == wisdom
