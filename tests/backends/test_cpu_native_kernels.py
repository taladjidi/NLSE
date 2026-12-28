"""The kernels of libnlse_cpu: their closed forms, every ISA, the pool."""

import ctypes
import gc
import json
import multiprocessing
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from NLSE import ChiTable
from NLSE.backends import get_backend
from NLSE.kernels import cpu
from NLSE.kernels.chi import PEAK_DTYPE

from . import test_chi_kernel as chi_kernel

LIB = cpu._LIB
LIB.nlse_cpu_isa.restype = ctypes.c_char_p
# Every ISA a build may hold, and the pairs that round alike to the bit: no
# FMA in either on x86-64, FMA in both on arm64 (native/cpu/kernels_simd.h).
KNOWN_ISAS = ("avx2", "sse41", "neon", "scalar")
SAME_ROUNDING = {"x86_64": ("sse41", "scalar"), "arm64": ("neon", "scalar")}
# No whole number of spans or of vectors: the tail of each takes its path.
COUNT = 3 * cpu._SPAN + 905
DZ, G, ISAT = 0.3, 0.5, 2.0
G12, ISAT2 = -0.2, 3.0  # the other component's, for the coupled step
# Each component's loss of a coupled step, in units of its branch's alpha: a
# solved step where both lose, or one alone, and both off the solved one.
PAIR_LOSSES = {
    "lossless": ("lossless", 0, 0),
    "solved": ("solved", 1, 0.35),
    "solved_own": ("solved", 1, 0),
    "solved_other": ("solved", 0, 1),
    "frozen": ("frozen", 1, 0.35),
    "frozen_by_the_other": ("frozen", 0.05, 1),
}
AXPY_C = 0.37  # an RK4 stage's h / 2, say: no power of 2, so rounded at either width
RABI_OMEGA = 3.7  # 1/m: omega DZ = 1.11 rad, in no quadrant's corner
# alpha of each branch: lossless, solved (u = 0.03), frozen (u = 0.6).
BRANCHES = {"lossless": 0.0, "solved": 0.05, "frozen": 1.0}
# Metric: max |kernel - exact| over the field, in eps of the field's width
# times max|exact| (in_eps). Measured at most 1.49 on an M3 Max (exact in
# float64 there) and 1.20 on a Ryzen 3 4100 (80 bits), every ISA; a dropped
# term or a float32 constant is ~1e3 times more.
CLOSED_FORM_EPS = 2
# rabi_coupling, in double at either width then rounded: half an eps of the
# field's width at complex64; at complex128 two products and a sum. Measured at
# most 0.30 on an M3 Max and 0.69 on a Ryzen 3 4100 (80 bits), every ISA.
RABI_EPS = 1.5
# reservoir_step's (amplitude, decay, gain, phase_n, phase_i): no power of 2;
# the phases keep |theta| under 1.5 rad here, so the test is of the rounding.
RESERVOIR_MAP = (0.97, 0.9, 0.05, -0.01, -0.005)
# reservoir_step, in double at either width then rounded. Over 300 seeds, every
# ISA: at most 0.49 at complex64; at complex128 (A1's phase) 2.27 on an M3 Max
# (exact in float64 there) and 1.79 on a Ryzen 3 4100 (80 bits).
RESERVOIR_EPS = 3
RESERVOIR_BATCH = 3  # members of the batch whose shared operand is refused
# rk4_nl_rhs: the slope's rate and its product with A, added to k. Measured at
# most 1.52 on an M3 Max (complex128 against float64 there) and 1.00 on a
# Ryzen 3 4100 (80 bits), every ISA.
SLOPE_EPS = 2
# rk4_axpy: one rounding of c k and one of the sum, or one with a fused
# multiply-add. Measured at most 0.45 on an M3 Max and 0.39 on a Ryzen 3 4100,
# every ISA.
AXPY_EPS = 1.5
# square_mod: re^2 + im^2, one rounding of a product and one of the sum.
# Measured at most 0.52 on an M3 Max and on a Ryzen 3 4100, every ISA.
SQUARE_MOD_EPS = 1
# A field times a propagator, in double at either width then rounded: one
# rounding of the product. Measured at most 0.43 on an M3 Max (neon and scalar;
# not measured on a Ryzen 3 4100).
PROPAGATOR_EPS = 1
# A broadcast factor against numpy's product and transform pair, as a share of
# the largest expected value: some ten float32 roundings (6e-8 each).
SPREAD_RTOL = 1e-6
# alpha of the solved branch per width: the series' error is u**4 of P, which
# enters the phase and the loss times dz and u, and this test is of the
# rounding: u = 0.03 in float32, 1e-4 in float64.
SOLVED_ALPHA = {np.complex64: 0.05, np.complex128: 1 / 6000}
# A grid medium's terms, element by element: each element takes option
# (i // stride) % len(options), so neighbours differ in alpha (lossless, solved,
# frozen in turn: both regimes in every vector of every ISA) and the other
# terms change across lanes too.
GRID_STRIDES = (1, 1, 3, 2, 4, 5)  # alpha, g11, g12, isat1, isat2, alpha2
# Terms (alpha, g11, g12, isat1, isat2, alpha2) off the branches' usual ground: a NaN
# alpha, which solved() leaves frozen, and no saturation at SOLVED_ALPHA's
# complex64 alpha.
UNUSUAL_MEDIA = {
    "nan_alpha": (np.nan, G, G12, ISAT, ISAT2, 0.05),
    "nan_alpha2": (0.05, G, G12, ISAT, ISAT2, np.nan),
    "infinite_isat": (0.05, G, G12, np.inf, np.inf, 0.02),
}
# Indices into grid_medium's options, in the kernels' order: (alpha, g11, g12,
# isat1, isat2, alpha2) of a coupled step, all but alpha2 of a coupled slope;
# (alpha, g, isat) of a scalar one.
COUPLED_TERMS = (0, 1, 2, 3, 4, 5)
SCALAR_TERMS = (0, 1, 3)
SLOPE_TERMS = 5  # the most a slope takes
NEWTON_PASSES = 8  # on the exact intensity: converged in 4 from u * sat
BROADCAST_GRID = 64  # cells a side of the one-axis potential test
# The FMA probe (nlse_cpu_fma_probe): chains of PROBE_REPS FMAs x + x eps, eps
# PROBE_EPS in native/cpu/kernels.h. Rounding to nearest moves each step's growth
# by at most 2**-24 relative (float32's unit roundoff), 0.6 of eps: the growth
# over the chain is PROBE_REPS eps within that share; none, or twice the reps, is
# outside it.
PROBE_EPS = 1e-7
PROBE_REPS = 1000
# The solved step at the end of its range, complex128: u = 2 alpha DZ, the end and
# half of it. SERIES_ERROR: measured 1.1e-9 (one field) and 2.5e-9 (a pair) at
# u = 0.1, falling 16 times a halving, so halving u divides the error by 10 or more.
SERIES_U = (0.1, 0.05)
SERIES_ORDER_RATIO = 10
SERIES_ERROR = {"single": 3e-9, "pair": 6e-9}
PROBE_GROWTH_SHARE = 0.6
PROBE_BLOCKS = 5  # blocks of nlse_cpu_fma_probe_floats() floats probed
PROBE_REST = 7  # floats past the last whole block, which it leaves alone
# Elements of the vector-body test: a whole number of vectors on every ISA
# (8 lanes at most, native/cpu/kernels_simd.h), so no tail.
BODY = 64
FORKS = 8  # children forked in turn while another thread steps the radial solver
# Copies of the operands' field in that thread's batch: its step is then nearly all
# native code and outlasts what the forking thread runs before it forks.
FORK_BATCH = 2**16
FORK_TIMEOUT = 60  # s a forked child gets for one kernel call
POOL_NAP = 2e-3  # s, past the 300 us a worker polls before it sleeps (pool.cpp)
POOL_JOBS = 300  # jobs per pool size, back to back: a late worker meets the next
POOL_NAP_EVERY = 50  # jobs between two naps
POOL_TASKS = (2, 5, 200)  # tasks a job is cut in: fewer than the workers, and more
CALLER_THREADS = 4  # Python threads calling the kernels at once
# Two node counts, so concurrent radial products lay their shared buffer out
# differently: one tile of 256 nodes, then two. Sets and rows: for calls to overlap.
CONCURRENT_RADIAL_NODES = (96, 320)
CONCURRENT_RADIAL_SETS = 16
CONCURRENT_RADIAL_TILES = 64  # copies of the RADIAL_ROWS rows of each field
REAL = {np.complex64: np.float32, np.complex128: np.float64}
SIZE_MAX = 2**64 - 1  # the largest grain a size_t holds
NESTING = 100_000  # open brackets: past json's recursion limit (1000 by default)
CHILD_TIMEOUT = 300  # s a fresh Python gets to import NLSE
GRAIN_LOCK = "cpu_kernels.lock"  # a process measuring the grains holds it
# A grain the measurement may pick (_GRAIN_SPANS holds 4), not measuring_one_span's.
FOUR_SPANS = 4 * cpu._SPAN
UNWRITABLE_MODE = 0o555  # a directory entered and listed, nothing made in it
WARNINGS_FATAL = "error::UserWarning"  # PYTHONWARNINGS: a UserWarning raises
# manylinux_2_28's libstdc++ ceilings, auditwheel's policy (manylinux-policy.json
# at pypa/auditwheel 6c9e96d): a conda Python's older libstdc++, loaded first,
# must still hold every symbol the library takes.
LIBSTDCXX_CEILING = {"GLIBCXX": (3, 4, 24), "CXXABI": (1, 3, 11)}


def available_isas():
    """Return the ISAs this build has and this CPU runs, the default first."""
    default = LIB.nlse_cpu_isa().decode()
    found = [isa for isa in KNOWN_ISAS if LIB.nlse_cpu_set_isa(isa.encode()) == 0]
    assert LIB.nlse_cpu_set_isa(default.encode()) == 0
    return [default] + [isa for isa in found if isa != default]


@pytest.fixture
def restore_isa():
    """Put the default ISA back whatever the test set."""
    default = LIB.nlse_cpu_isa()
    yield
    assert LIB.nlse_cpu_set_isa(default) == 0


def problem(dtype, kind, seed=0):
    """Return a field with |A| up to ~6 and a potential of `kind` for it."""
    rng = np.random.default_rng(seed)
    field = (2 * (rng.normal(size=COUNT) + 1j * rng.normal(size=COUNT))).astype(dtype)
    if kind == "real":
        V = rng.normal(size=COUNT).astype(REAL[dtype])
    elif kind == "complex":
        V = (rng.normal(size=COUNT) + 0.2j * rng.random(COUNT)).astype(dtype)
    else:
        V = None
    return field, V


def lost_fraction(y0, u, isat):
    """Return 1 - y/y0 after DZ of dy/dz = -2 alpha s y, u = 2 alpha DZ.

    The exact solution keeps ln y + y/isat falling by u; Newton on it,
    in log1p so that a small loss keeps its digits.
    """
    r = y0 / isat
    lost = u / (1 + r)
    for _ in range(NEWTON_PASSES):
        residual = np.log1p(-lost) + u - r * lost
        lost = lost + residual / (1 / (1 - lost) + r)
    return lost


def exact_step(field, V, alpha, g, isat, sq=None):
    """Return A after DZ of dA/dz = (-alpha s + i (g y s + V)) A, exactly.

    s = 1 / (1 + y / isat), y = |A|^2 or, given, sq at z = 0 then falling as
    |A|^2 does; in numpy's widest float (80 bits on x86-64, float64 on arm64).
    With loss the phase is g (y0 - y) / (2 alpha) whatever s does
    (optimization-log.md, "Solving the lossy real-space step"). Exact for a
    real V, or for any V at g = 0 and isat = inf.
    """
    A = field.astype(np.clongdouble)
    y0 = A.real**2 + A.imag**2 if sq is None else sq.astype(np.longdouble)
    V = 0 if V is None else V.astype(np.clongdouble)
    dz = np.longdouble(DZ)
    if alpha == 0:
        return A * np.exp(1j * dz * (g * y0 / (1 + y0 / isat) + V))
    else:
        lost = lost_fraction(y0, 2 * np.longdouble(alpha) * dz, isat)
        phase = g * y0 * lost / (2 * np.longdouble(alpha)) + V * dz
        return A * np.sqrt(1 - lost) * np.exp(1j * phase)


def step(field, V, alpha, g=G, isat=ISAT):
    """Return the kernel's step of a copy of field."""
    out = field.copy()
    if V is None:
        cpu._square_mod_nl_prop(out, DZ, alpha, g, isat)
    else:
        cpu._square_mod_nl_prop_v(out, V, DZ, alpha, g, isat)
    return out


def branch_parameters(branch, dtype, kind):
    """Return alpha, g and isat of a case whose exact solution exact_step gives.

    A complex V or the frozen branch (saturation read once) is exact only
    without interaction and saturation: g = 0, isat = inf.
    """
    alpha = SOLVED_ALPHA[dtype] if branch == "solved" else BRANCHES[branch]
    if kind == "complex" or branch == "frozen":
        return alpha, 0.0, np.inf
    else:
        return alpha, G, ISAT


def in_eps(got, expected):
    """Largest |got - expected| in eps of got's width times max|expected|."""
    eps = np.finfo(got.real.dtype).eps
    difference = np.abs(got.astype(np.clongdouble) - expected)
    return difference.max() / (eps * np.abs(expected).max())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("branch", BRANCHES)
def test_each_branch_is_its_closed_form(restore_isa, dtype, kind, branch):
    """On every ISA, and so in its vector body and in its tail."""
    field, V = problem(dtype, kind)
    alpha, g, isat = branch_parameters(branch, dtype, kind)
    expected = exact_step(field, V, alpha, g, isat)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = step(field, V, alpha, g, isat)
        assert in_eps(got, expected) <= CLOSED_FORM_EPS, isa


def given_sq(field, seed=2):
    """Return an intensity other than |field|^2: a non-local response's, say."""
    rng = np.random.default_rng(seed)
    A = field.astype(np.complex128)
    return ((A.real**2 + A.imag**2) * rng.uniform(0.5, 1.5, field.size)).astype(
        field.real.dtype
    )


def step_given(field, sq, V, alpha, g, isat):
    """Return nl_prop's (or, V None, nl_prop_without_V's) step of a copy of field."""
    out = field.copy()
    if V is None:
        cpu._nl_prop_without_V(out, sq, DZ, alpha, g, isat)
    else:
        cpu._nl_prop(out, sq, DZ, alpha, V, g, isat)
    return out


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("branch", BRANCHES)
def test_each_branch_is_its_closed_form_at_a_given_intensity(
    restore_isa, dtype, kind, branch
):
    """nl_prop and nl_prop_without_V take |A|^2 from A_sq, not from the field."""
    field, V = problem(dtype, kind)
    sq = given_sq(field)
    alpha, g, isat = branch_parameters(branch, dtype, kind)
    expected = exact_step(field, V, alpha, g, isat, sq)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = step_given(field, sq, V, alpha, g, isat)
        assert in_eps(got, expected) <= CLOSED_FORM_EPS, isa


def mean_decay(v):
    """Return (1 - exp(-v)) / v, 1 at v = 0."""
    return -np.expm1(-v) / v if v.any() else np.ones_like(v)


def mean_saturation(x1, x2, u1, u2):
    """Return the mean over a step of s = 1 / (1 + x1 + x2), x1 and x2 decaying.

    Each falls as exp(-u tau) while dtau = s dz, so the mean P solves P (1 + x1
    q(u1 P) + x2 q(u2 P)) = 1, q = mean_decay: Newton on it, of slope 1 + x1
    exp(-u1 P) + x2 exp(-u2 P).
    """
    P = 1 / (1 + x1 + x2)
    for _ in range(NEWTON_PASSES):
        value = P * (1 + x1 * mean_decay(u1 * P) + x2 * mean_decay(u2 * P)) - 1
        P = P - value / (1 + x1 * np.exp(-u1 * P) + x2 * np.exp(-u2 * P))
    return P


def exact_coupled_step(field, sq1, sq2, V, alpha, alpha2, solved):
    """Return A1 after DZ of dA1/dz = (-alpha s + i ((G y1 + G12 y2) s + V)) A1.

    s = 1 / (1 + y1 / ISAT + y2 / ISAT2), y1 and y2 the given sq1 and sq2 at z =
    0. ``solved``, each then falls at its own loss, 2 alpha s and 2 alpha2 s
    ("Solving the coupled lossy step", optimization-log.md); else both are
    frozen, exactly the step's own closed form past the solved range. Im V is
    a loss of the field alone in both.
    """
    A = field.astype(np.clongdouble)
    y1, y2 = sq1.astype(np.longdouble), sq2.astype(np.longdouble)
    V = 0 if V is None else V.astype(np.clongdouble)
    dz, x1, x2 = np.longdouble(DZ), y1 / ISAT, y2 / ISAT2
    u1, u2 = (2 * np.longdouble(a) * dz for a in (alpha, alpha2))
    s = mean_saturation(x1, x2, u1, u2) if solved else 1 / (1 + x1 + x2)
    if solved:
        y1, y2 = y1 * mean_decay(u1 * s), y2 * mean_decay(u2 * s)
    return A * np.exp(dz * (-alpha * s + 1j * ((G * y1 + G12 * y2) * s + V)))


def step_coupled(field, sq1, sq2, V, alpha, alpha2):
    """Return nl_prop_c's (or, V None, nl_prop_without_V_c's) step of a copy."""
    out = field.copy()
    terms = (G, G12, ISAT, ISAT2, alpha2)
    if V is None:
        cpu._nl_prop_without_V_c(out, sq1, sq2, DZ, alpha, *terms)
    else:
        cpu._nl_prop_c(out, sq1, sq2, DZ, alpha, V, *terms)
    return out


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("losses", PAIR_LOSSES)
def test_each_coupled_branch_is_its_closed_form(restore_isa, dtype, kind, losses):
    """One component of two, saturated by and interacting with both, every ISA."""
    field, V = problem(dtype, kind)
    sq1 = given_sq(field)
    sq2 = given_sq(problem(dtype, "none", seed=1)[0], seed=3)
    branch, *shares = PAIR_LOSSES[losses]
    loss = SOLVED_ALPHA[dtype] if branch == "solved" else BRANCHES[branch]
    alpha, alpha2 = (loss * share for share in shares)
    solved = branch == "solved"
    expected = exact_coupled_step(field, sq1, sq2, V, alpha, alpha2, solved)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = step_coupled(field, sq1, sq2, V, alpha, alpha2)
        assert in_eps(got, expected) <= CLOSED_FORM_EPS, isa


def series_error(case, u):
    """Return max|got - exact| / max|exact| of the solved step at u = 2 alpha DZ."""
    field, _ = problem(np.complex128, "none")
    alpha = u / (2 * DZ)
    if case == "single":
        expected = exact_step(field, None, alpha, G, ISAT)
        got = step(field, None, alpha)
    else:
        sq1 = given_sq(field)
        sq2 = given_sq(problem(np.complex128, "none", seed=1)[0], seed=3)
        alpha2 = PAIR_LOSSES["solved"][2] * alpha
        expected = exact_coupled_step(field, sq1, sq2, None, alpha, alpha2, solved=True)
        got = step_coupled(field, sq1, sq2, None, alpha, alpha2)
    return np.abs(got - expected).max() / np.abs(expected).max()


@pytest.mark.parametrize("case", SERIES_ERROR)
def test_the_solved_step_keeps_its_order_to_the_end_of_its_range(restore_isa, case):
    """The series' truncation, on every ISA: third order in P, and its size."""
    end, half = SERIES_U
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        error = series_error(case, end)
        assert error <= SERIES_ERROR[case], isa
        assert error >= SERIES_ORDER_RATIO * series_error(case, half), isa


def exact_slope(k, field, sq1, sq2, V, alpha):
    """Return k + (-alpha s + i ((G y1 + G12 y2) s + V)) A, exactly.

    s = 1 / (1 + y1 / ISAT + y2 / ISAT2); y1 = |A|^2 where sq1 is None, else
    sq1; y2 = sq2, 0 where it is None.
    """
    A = field.astype(np.clongdouble)
    y1 = A.real**2 + A.imag**2 if sq1 is None else sq1.astype(np.longdouble)
    y2 = 0 if sq2 is None else sq2.astype(np.longdouble)
    s = 1 / (1 + y1 / ISAT + y2 / ISAT2)
    V = 0 if V is None else V.astype(np.clongdouble)
    rate = -alpha * s + 1j * ((G * y1 + G12 * y2) * s + V)
    return k.astype(np.clongdouble) + rate * A


def slope(k, field, sq1, sq2, V, alpha):
    """Return a copy of k plus the slope of the rk4_nl_rhs form these arrays take."""
    out = k.copy()
    if sq1 is None and V is None:
        cpu._square_mod_rk4_nl_rhs(out, field, alpha, G, ISAT)
    elif sq1 is None:
        cpu._square_mod_rk4_nl_rhs_v(out, field, V, alpha, G, ISAT)
    elif sq2 is None and V is None:
        cpu._rk4_nl_rhs(out, field, sq1, alpha, G, ISAT)
    elif sq2 is None:
        cpu._rk4_nl_rhs_v(out, field, sq1, V, alpha, G, ISAT)
    elif V is None:
        cpu._rk4_nl_rhs_c(out, field, sq1, sq2, alpha, G, G12, ISAT, ISAT2)
    else:
        cpu._rk4_nl_rhs_c_v(out, field, sq1, sq2, V, alpha, G, G12, ISAT, ISAT2)
    return out


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("source", ["field", "given", "pair"])
@pytest.mark.parametrize("alpha", [0.0, 1.0], ids=["lossless", "lossy"])
def test_each_rk4_slope_is_its_closed_form(restore_isa, dtype, kind, source, alpha):
    """All six rk4_nl_rhs forms: |A|^2 off the field, given, or both components'."""
    field, V = problem(dtype, kind)
    k, _ = problem(dtype, "none", seed=1)
    sq1 = None if source == "field" else given_sq(field)
    sq2 = given_sq(k, seed=3) if source == "pair" else None
    expected = exact_slope(k, field, sq1, sq2, V, alpha)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = slope(k, field, sq1, sq2, V, alpha)
        assert in_eps(got, expected) <= SLOPE_EPS, isa


def grid_medium(dtype, coupled):
    """Return each element's option of each term, and the options at dtype's width.

    Terms in the kernels' order: (alpha, g, isat), or (alpha, g11, g12, isat1,
    isat2, alpha2) for a coupled step.
    """
    options = [
        (0.0, SOLVED_ALPHA[dtype], BRANCHES["frozen"]),
        (G, 2 * G),
        (G12, -G12 / 2),
        (ISAT, 3 * ISAT),
        (ISAT2, 2 * ISAT2),
        (0.0, 0.35 * SOLVED_ALPHA[dtype], BRANCHES["frozen"]),
    ]
    terms = COUPLED_TERMS if coupled else SCALAR_TERMS
    index = np.stack(
        [np.arange(COUNT) // GRID_STRIDES[t] % len(options[t]) for t in terms]
    )
    return index, [np.asarray(options[t], REAL[dtype]) for t in terms]


def nonlinear_call(prefix, slope, out, field, sq1, sq2, V, terms):
    """Call the cpu kernel ``prefix`` + nl_prop or rk4_nl_rhs these arrays take.

    ``terms`` as numbers (prefix "") or grids (prefix "grid_"), in
    grid_medium's order; ``field`` is read by a slope only, which takes no
    alpha2.
    """
    coupled = "_c" if sq2 is not None else ""
    pair = (sq1,) if sq2 is None else (sq1, sq2)
    if slope:
        name = f"rk4_nl_rhs{coupled}{'' if V is None else '_v'}"
        args = (out, field, *pair, *([] if V is None else [V]), *terms[:SLOPE_TERMS])
    else:
        name = f"nl_prop{'_without_V' if V is None else ''}{coupled}"
        args = (out, *pair, DZ, terms[0], *([] if V is None else [V]), *terms[1:])
    getattr(cpu, f"_{prefix}{name}")(*args)
    return out


def per_element(slope, k, field, sq1, sq2, V, index, options):
    """Return the plain kernel's result, each element at its own numbers."""
    out = (k if slope else field).copy()
    for combo in {tuple(column) for column in index.T}:
        numbers = [float(o[c]) for o, c in zip(options, combo, strict=True)]
        run = nonlinear_call("", slope, out.copy(), field, sq1, sq2, V, numbers)
        mask = np.all(index.T == combo, axis=1)
        out[mask] = run[mask]
    return out


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("coupled", [False, True], ids=["one", "coupled"])
@pytest.mark.parametrize("slope", [False, True], ids=["step", "slope"])
def test_a_grid_medium_takes_each_element_s_numbers(
    restore_isa, dtype, kind, coupled, slope
):
    """Each element as the plain kernel at its numbers, to the bit, every ISA.

    Every vector holds solved and frozen (or lossless and lossy) lanes, so each
    lane's branch is its own: the per-lane select.
    """
    field, V = problem(dtype, kind)
    k = problem(dtype, "none", seed=1)[0]
    sq1 = given_sq(field)
    sq2 = given_sq(k, seed=3) if coupled else None
    index, options = grid_medium(dtype, coupled)
    grids = [o[i] for o, i in zip(options, index, strict=True)]
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        expected = per_element(slope, k, field, sq1, sq2, V, index, options)
        out = (k if slope else field).copy()
        got = nonlinear_call("grid_", slope, out, field, sq1, sq2, V, grids)
        assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), isa


@pytest.mark.parametrize("medium", UNUSUAL_MEDIA)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("coupled", [False, True], ids=["one", "coupled"])
@pytest.mark.parametrize("slope", [False, True], ids=["step", "slope"])
def test_a_constant_grid_makes_the_plain_kernel_s_choice(
    restore_isa, medium, dtype, kind, coupled, slope
):
    """The grid twin on constant grids is the plain kernel, to the bit, every ISA.

    A NaN's sign aside: the scalar ISA's complex-V slope signs it as it goes.
    """
    field, V = problem(dtype, kind)
    k = problem(dtype, "none", seed=1)[0]
    sq1 = given_sq(field)
    sq2 = given_sq(k, seed=3) if coupled else None
    numbers = [
        UNUSUAL_MEDIA[medium][t] for t in (COUPLED_TERMS if coupled else SCALAR_TERMS)
    ]
    grids = [np.full(COUNT, number, REAL[dtype]) for number in numbers]
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        out = (k if slope else field).copy()
        expected = nonlinear_call("", slope, out, field, sq1, sq2, V, numbers)
        out = (k if slope else field).copy()
        got = nonlinear_call("grid_", slope, out, field, sq1, sq2, V, grids)
        assert np.array_equal(nan_blind_bits(got), nan_blind_bits(expected)), isa


@pytest.mark.parametrize("missing", [2, 4, 5], ids=["g12", "isat2", "alpha2"])
def test_a_grid_medium_without_the_other_component_s_terms_is_refused(missing):
    """A coupled step needs g12, isat2 and alpha2: none of one is a bad argument."""
    field, _ = problem(np.complex64, "none")
    sq = given_sq(field)
    ones = np.ones(COUNT, np.float32)
    medium = tuple(None if term == missing else ones for term in COUPLED_TERMS)
    with pytest.raises(RuntimeError, match="grid_nl_prop_c"):
        cpu._grid_step("grid_nl_prop_c", field, sq, sq, None, DZ, medium)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_rabi_coupling_is_its_rotation(restore_isa, dtype):
    """Both components turned by omega dz at once, from the old values, every ISA."""
    first, _ = problem(dtype, "none")
    second, _ = problem(dtype, "none", seed=1)
    angle = np.longdouble(RABI_OMEGA) * np.longdouble(DZ)
    c, s = np.cos(angle), np.sin(angle)
    A1, A2 = first.astype(np.clongdouble), second.astype(np.clongdouble)
    expected = (c * A1 - 1j * s * A2, c * A2 - 1j * s * A1)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = cpu._rabi_coupling(first.copy(), second.copy(), DZ, RABI_OMEGA)
        for out, exact in zip(got, expected, strict=True):
            assert in_eps(out, exact) <= RABI_EPS, isa


@pytest.mark.parametrize(
    ("other", "error"),
    [
        (np.zeros(COUNT, np.complex128), TypeError),
        (np.zeros(COUNT - 1, np.complex64), TypeError),
        (None, ValueError),
    ],
    ids=["other_width", "short", "the_same_array"],
)
def test_the_rabi_coupling_refuses_components_it_cannot_pair(other, error):
    """Two components of one dtype and size, apart: the kernel reads both whole."""
    field, _ = problem(np.complex64, "none")
    with pytest.raises(error, match="rabi_coupling"):
        cpu._rabi_coupling(field, field if other is None else other, DZ, RABI_OMEGA)


def exact_reservoir(first, second, density):
    """Return the reservoir map of A1, A2 and n under RESERVOIR_MAP, exactly."""
    amplitude, decay, gain, phase_n, phase_i = map(np.longdouble, RESERVOIR_MAP)
    A1, A2 = first.astype(np.clongdouble), second.astype(np.clongdouble)
    n = density.astype(np.longdouble)
    intensity = A1.real**2 + A1.imag**2 + A2.real**2 + A2.imag**2
    theta = phase_n * n + phase_i * intensity
    rotated = amplitude * np.exp(1j * theta) * A1
    return rotated, amplitude * A2, decay * n + gain * intensity


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_reservoir_step_is_its_map(restore_isa, dtype):
    """A1 turned and both components scaled, n fed, from the old values, every ISA."""
    first, _ = problem(dtype, "none")
    second, _ = problem(dtype, "none", seed=1)
    density = given_sq(first)
    expected = exact_reservoir(first, second, density)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        operands = (first.copy(), second.copy(), density.copy())
        got = cpu._reservoir_step(*operands, *RESERVOIR_MAP)
        for out, exact in zip(got, expected, strict=True):
            assert in_eps(out, exact) <= RESERVOIR_EPS, isa


def refused_reservoir(case):
    """Return complex64 A1, A2 and n with the fault ``case`` names ("none": none)."""
    field, _ = problem(np.complex64, "none")
    other, _ = problem(np.complex64, "none", seed=1)
    density = given_sq(field)
    match case:
        case "a2_width":
            other = other.astype(np.complex128)
        case "a2_short":
            other = other[:-1]
        case "n_short":
            density = density[:-1]
        case "n_width":
            density = density.astype(np.float64)
        case "a2_overlaps":
            other = field
        case "n_overlaps":
            density = field.view(REAL[np.complex64])[:COUNT]
        case "n_read_only":
            density.flags.writeable = False
        case "n_strided":
            density = np.repeat(density, 2)[::2]
        case "none":
            pass
        case _:
            raise ValueError(f"no reservoir fault {case!r}")
    return field, other, density


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("a2_width", TypeError),
        ("a2_short", TypeError),
        ("n_short", TypeError),
        ("n_width", TypeError),
        ("a2_overlaps", ValueError),
        ("n_overlaps", ValueError),
        ("n_read_only", ValueError),
        ("n_strided", ValueError),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_the_reservoir_step_refuses_operands_it_cannot_map(case, error):
    """Components of one dtype and size, n of their size and real width, all apart."""
    with pytest.raises(error, match="reservoir_step"):
        cpu._reservoir_step(*refused_reservoir(case), *RESERVOIR_MAP)


@pytest.mark.parametrize("shared", ["A2", "n"])
def test_a_batch_refuses_a_reservoir_operand_of_one_member(shared):
    """Each member writes its own A2 and n: one shared by the batch is refused."""
    field, other, density = refused_reservoir("none")
    operands = {"A1": field, "A2": other, "n": density}
    batch = [
        value if name == shared else np.stack([value] * RESERVOIR_BATCH)
        for name, value in operands.items()
    ]
    with pytest.raises(ValueError, match="reservoir_step"):
        cpu.reservoir_step(*batch, *RESERVOIR_MAP)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_rk4_updates_are_their_sums(restore_isa, dtype):
    """A + c k into out, apart and in place (acc += w k), every ISA; c = 0 copies."""
    field, _ = problem(dtype, "none")
    k, _ = problem(dtype, "none", seed=1)
    c = REAL[dtype](AXPY_C).astype(np.longdouble)  # rounded first, as documented
    expected = field.astype(np.clongdouble) + c * k.astype(np.clongdouble)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        out = np.empty_like(field)
        assert cpu.rk4_axpy(out, field, AXPY_C, k) is out
        assert in_eps(out, expected) <= AXPY_EPS, isa
        acc = field.copy()
        assert cpu.rk4_accumulate(acc, AXPY_C, k) is acc
        assert np.array_equal(acc.view(np.uint8), out.view(np.uint8)), isa
        copied = cpu.rk4_axpy(np.empty_like(k), k, 0.0, k)
        assert np.array_equal(copied.view(np.uint8), k.view(np.uint8)), isa


@pytest.mark.parametrize("shape", [(2, 1, 8, 16), (1, 2, 1, 8, 16), ()])
def test_a_factor_spreads_over_a_field_as_numpy_s_does(shape):
    """A factor that broadcasts is taken as numpy takes it, another grid refused."""
    rng = np.random.default_rng(1)
    field_shape = (1, 2, 3, 8, 16)
    field = np.exp(1j * rng.uniform(0, 2 * np.pi, field_shape)).astype(np.complex64)
    phase = rng.uniform(0, 2 * np.pi, shape)
    factor = np.asarray(np.exp(1j * phase), dtype=np.complex64)
    got = cpu.apply_propagator(field.copy(), factor)
    expected = field * factor
    atol = SPREAD_RTOL * np.abs(expected).max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=atol)
    plan = get_backend("CPU").build_fft(field_shape, (-2, -1), field.dtype)[0]
    got = cpu.linear_increment_step(field.copy(), factor, plan)
    expected = field + np.fft.ifft2(factor * np.fft.fft2(field))
    atol = SPREAD_RTOL * np.abs(expected).max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=atol)
    other = np.ones((2, 1, 8, 8), dtype=np.complex64)
    with pytest.raises(ValueError, match="does not broadcast"):
        cpu.apply_propagator(field.copy(), other)
    with pytest.raises(ValueError, match="does not broadcast"):
        cpu.linear_increment_step(field.copy(), other, plan)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_propagator_is_a_product(restore_isa, dtype):
    """The field times the propagator, element by element, on every ISA."""
    field, _ = problem(dtype, "none")
    rng = np.random.default_rng(1)
    propagator = np.exp(1j * rng.uniform(0, 2 * np.pi, COUNT)).astype(dtype)
    expected = field.astype(np.complex128) * propagator
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got = cpu._apply_propagator(field.copy(), propagator)
        assert in_eps(got, expected) <= PROPAGATOR_EPS, isa


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_square_mod_is_the_modulus_squared(restore_isa, dtype):
    """|A|^2 into a real buffer of A's width and any shape, on every ISA."""
    field, _ = problem(dtype, "none")
    A = field.astype(np.clongdouble)
    expected = A.real**2 + A.imag**2
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        out = np.empty((1, COUNT), REAL[dtype])
        assert cpu.square_mod(field, out) is out
        assert in_eps(out[0], expected) <= SQUARE_MOD_EPS, isa


def test_square_mod_reads_a_strided_field():
    """A field that is not contiguous is read as numpy indexes it."""
    field, _ = problem(np.complex128, "none")
    strided = field[: 2 * (COUNT // 2)].reshape(-1, 2)[:, 0]
    out = cpu.square_mod(strided, np.empty(strided.size))
    A = strided.astype(np.clongdouble)
    assert in_eps(out, A.real**2 + A.imag**2) <= SQUARE_MOD_EPS


@pytest.mark.parametrize(
    ("buffer", "error"),
    [
        (np.empty(COUNT, np.complex64), TypeError),
        (np.empty(COUNT, np.float64), TypeError),
        (np.empty(COUNT - 1, np.float32), ValueError),
        (np.empty(2 * COUNT, np.float32)[::2], ValueError),
        (np.broadcast_to(np.float32(0), (COUNT,)), ValueError),
    ],
    ids=["complex", "other_width", "short", "strided", "read_only"],
)
def test_square_mod_refuses_a_buffer_it_cannot_write(buffer, error):
    """Only a real buffer of the field's width and size, contiguous, is written."""
    field, _ = problem(np.complex64, "none")
    with pytest.raises(error, match="square_mod writes"):
        cpu.square_mod(field, buffer)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_isas_of_one_rounding_agree_to_the_bit(restore_isa, dtype, kind):
    """The scalar build is the reference the vector one of its rounding matches."""
    pair = SAME_ROUNDING[platform.machine().replace("aarch64", "arm64")]
    field, V = problem(dtype, kind)
    outs = []
    for isa in pair:
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0, f"{isa} missing"
        outs.append([step(field, V, alpha) for alpha in BRANCHES.values()])
    for vector, scalar in zip(*outs, strict=True):
        assert np.array_equal(vector.view(np.uint8), scalar.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["real", "complex"])
@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("sign", [1, -1])  # Strang's half steps back go at -dz
def test_a_zero_potential_gives_the_bare_bits(restore_isa, dtype, kind, branch, sign):
    """V = 0 takes the potential's branch, which must round as the bare one."""
    field, V = problem(dtype, kind)
    alpha = SOLVED_ALPHA[dtype] if branch == "solved" else BRANCHES[branch]
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        bare, zero = field.copy(), field.copy()
        cpu._square_mod_nl_prop(bare, sign * DZ, alpha, G, ISAT)
        cpu._square_mod_nl_prop_v(zero, np.zeros_like(V), sign * DZ, alpha, G, ISAT)
        assert np.array_equal(bare.view(np.uint8), zero.view(np.uint8)), isa


def test_the_best_isa_is_chosen():
    """Every machine this runs on has SIMD: the scalar build is only a reference."""
    assert LIB.nlse_cpu_isa().decode() != "scalar"


def step_span(field, V, start, stop, alpha):
    """Step field[start:stop] in place: the kernel on that view alone."""
    part = field[start:stop]
    if V is None:
        cpu._square_mod_nl_prop(part, DZ, alpha, G, ISAT)
    else:
        cpu._square_mod_nl_prop_v(part, V[start:stop], DZ, alpha, G, ISAT)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_a_span_is_the_parallel_kernel_to_the_bit(dtype, kind):
    """Views cut anywhere step their elements as the whole call does."""
    field, V = problem(dtype, kind)
    whole = step(field, V, BRANCHES["solved"])
    parts = field.copy()
    cuts = [0, 1, 17, cpu._SPAN + 3, 2 * cpu._SPAN, COUNT]
    for start, stop in pairwise(cuts):
        step_span(parts, V, start, stop, BRANCHES["solved"])
    assert np.array_equal(parts.view(np.uint8), whole.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real"])
def test_the_vector_body_is_its_closed_form_and_the_tail_s_bits(
    restore_isa, dtype, kind
):
    """On every ISA: BODY elements take only whole vectors, one alone only the tail."""
    field, V = problem(dtype, kind)
    field, V = field[:BODY].copy(), None if V is None else V[:BODY].copy()
    alpha = SOLVED_ALPHA[dtype]
    expected = exact_step(field, V, alpha, G, ISAT)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        body, alone = field.copy(), field.copy()
        step_span(body, V, 0, BODY, alpha)
        for i in range(BODY):
            step_span(alone, V, i, i + 1, alpha)
        assert in_eps(body, expected) <= CLOSED_FORM_EPS, isa
        assert np.array_equal(body.view(np.uint8), alone.view(np.uint8)), isa


def test_one_thread_and_all_give_the_same_bits():
    """The pool cuts the field on span boundaries whatever its size."""
    field, V = problem(np.complex64, "complex")
    threads = LIB.nlse_cpu_threads()
    try:
        assert LIB.nlse_cpu_set_threads(1) == 0
        serial = step(field, V, BRANCHES["solved"])
    finally:
        assert LIB.nlse_cpu_set_threads(threads) == 0
    parallel = step(field, V, BRANCHES["solved"])
    assert np.array_equal(parallel.view(np.uint8), serial.view(np.uint8))
    assert LIB.nlse_cpu_set_threads(0) == -1, "accepted no thread at all"


def test_every_job_runs_each_task_once_on_any_pool():
    """Back to back, after a nap or on a resized pool, no task is lost or run twice."""
    field, _ = problem(np.complex64, "none")
    propagator = np.exp(1j * np.linspace(0, 6, field.size)).astype(field.dtype)
    threads, grains = LIB.nlse_cpu_threads(), current_grains()
    try:
        assert LIB.nlse_cpu_set_threads(1) == 0
        serial = cpu._apply_propagator(field.copy(), propagator)
        for count in (2, threads, 4 * threads):
            assert LIB.nlse_cpu_set_threads(count) == 0
            for job in range(POOL_JOBS):
                time.sleep(POOL_NAP if job % POOL_NAP_EVERY == 0 else 0)
                tasks = POOL_TASKS[job % len(POOL_TASKS)]
                cpu._set_grain("propagator", field.size // tasks + 1)
                got = cpu._apply_propagator(field.copy(), propagator)
                assert np.array_equal(got.view(np.uint8), serial.view(np.uint8))
    finally:
        restore_grains(grains)
        assert LIB.nlse_cpu_set_threads(threads) == 0


def run_propagator(field):
    """Return the field times a unit-modulus propagator: apply_propagator's grain."""
    propagator = np.exp(1j * np.linspace(0, 6, field.size)).astype(field.dtype)
    return (cpu._apply_propagator(field.copy(), propagator),)


def run_square_mod(field):
    """Return |field|^2: square_mod's grain."""
    return (cpu.square_mod(field, np.empty(field.size, field.real.dtype)),)


def run_rabi(field):
    """Return the field and another, Rabi-coupled: rabi_coupling's grain."""
    other, _ = problem(field.dtype, "none", seed=1)
    return cpu._rabi_coupling(field.copy(), other, DZ, RABI_OMEGA)


def run_axpy(field):
    """Return field + AXPY_C k, written apart and accumulated: rk4_axpy's grain."""
    k, _ = problem(field.dtype, "none", seed=1)
    out = cpu.rk4_axpy(np.empty_like(field), field, AXPY_C, k)
    return out, cpu.rk4_accumulate(field.copy(), AXPY_C, k)


def run_slope(field):
    """Return k plus the coupled slope with a real potential: rk4_nl_rhs's grain."""
    k, V = problem(field.dtype.type, "real", seed=1)
    return (slope(k, field, given_sq(field), given_sq(k, seed=3), V, 1.0),)


# A run of each streaming kernel on a field, by cpu._GRAIN_KERNELS name.
GRAIN_RUNS = {
    "axpy": run_axpy,
    "propagator": run_propagator,
    "square_mod": run_square_mod,
    "rabi": run_rabi,
    "slope": run_slope,
}


def test_every_streaming_kernel_has_a_grain_test():
    """The grains measured are the kernels run here, and no id past them is taken."""
    assert GRAIN_RUNS.keys() == cpu._GRAIN_KERNELS.keys()
    ids = sorted(kernel for kernel, _ in cpu._GRAIN_KERNELS.values())
    assert ids == list(range(len(ids)))
    for unknown in (-1, len(ids)):
        assert LIB.nlse_cpu_grain(unknown) == 0
        assert LIB.nlse_cpu_set_grain(unknown, cpu._SPAN) == -1


@pytest.mark.parametrize("name", GRAIN_RUNS)
def test_a_grain_changes_no_bit(name):
    """Tasks of any size, one past the field included, give the same bits; 0 is refused."""
    kernel = cpu._GRAIN_KERNELS[name][0]
    field, _ = problem(np.complex64, "none")
    grain = LIB.nlse_cpu_grain(kernel)
    outputs = []
    try:
        for elements in (1, cpu._SPAN, 3 * cpu._SPAN + 1, SIZE_MAX):
            assert LIB.nlse_cpu_set_grain(kernel, elements) == 0
            outputs.append(GRAIN_RUNS[name](field))
        assert LIB.nlse_cpu_set_grain(kernel, 0) == -1, "accepted an empty task"
        assert LIB.nlse_cpu_grain(kernel) == SIZE_MAX
    finally:
        assert LIB.nlse_cpu_set_grain(kernel, grain) == 0
    for output in outputs[1:]:
        for got, first in zip(output, outputs[0], strict=True):
            assert np.array_equal(got.view(np.uint8), first.view(np.uint8))


def test_the_propagator_is_its_product_at_any_grain():
    """The largest grain a size_t holds still applies the whole propagator."""
    field, _ = problem(np.complex64, "none")
    propagator = np.exp(1j * np.linspace(0, 6, field.size)).astype(field.dtype)
    kernel = cpu._GRAIN_KERNELS["propagator"][0]
    grain = LIB.nlse_cpu_grain(kernel)
    try:
        assert LIB.nlse_cpu_set_grain(kernel, SIZE_MAX) == 0
        got = cpu._apply_propagator(field.copy(), propagator)
    finally:
        assert LIB.nlse_cpu_set_grain(kernel, grain) == 0
    assert in_eps(got, field.astype(np.complex128) * propagator) <= PROPAGATOR_EPS


def current_grains():
    """Return every streaming kernel's grain now, by name."""
    return {
        name: LIB.nlse_cpu_grain(kernel)
        for name, (kernel, _) in cpu._GRAIN_KERNELS.items()
    }


def restore_grains(grains):
    """Set back the grains current_grains returned."""
    for name, elements in grains.items():
        cpu._set_grain(name, elements)


def test_the_grains_are_measured_once(tmp_path, monkeypatch):
    """A second process reads the grains the first one measured and kept."""
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    grains = current_grains()
    try:
        measured = cpu._grains()
        monkeypatch.setattr(cpu, "_measure_grains", measuring_again)
        assert cpu._grains() == measured
    finally:
        restore_grains(grains)
    assert measured.keys() == cpu._GRAIN_KERNELS.keys()
    assert set(measured.values()) <= cpu._GRAIN_CANDIDATES


def measuring_again():
    """Stand in for the measurement where the cache should have answered."""
    raise AssertionError("measured again despite cached grains")


def measuring_one_span():
    """Stand in for the measurement: one SPAN each, a grain it may pick."""
    return dict.fromkeys(cpu._GRAIN_KERNELS, cpu._SPAN)


@pytest.mark.parametrize(
    "cached",
    [
        "a grain it could not have measured",
        "a kernel missing",
        "a kernel it does not know",
        "not a table",
    ],
)
def test_cached_grains_it_could_not_have_measured_are_measured(
    cached, tmp_path, monkeypatch
):
    """Only a table of every kernel, each at a candidate, is read back."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    one_span = measuring_one_span()
    first, *_ = one_span
    entry = {
        "a grain it could not have measured": {**one_span, first: SIZE_MAX},
        "a kernel missing": dict.fromkeys(list(one_span)[1:], 4 * cpu._SPAN),
        "a kernel it does not know": {**one_span, "unknown": cpu._SPAN},
        "not a table": cpu._SPAN,
    }[cached]
    cache = tmp_path / cpu._GRAIN_CACHE
    cache.write_text(json.dumps({cpu._grain_key(): entry}))
    monkeypatch.setattr(cpu, "_measure_grains", measuring_one_span)
    assert cpu._grains() == one_span
    assert json.loads(cache.read_text()) == {cpu._grain_key(): one_span}


def test_forced_tuning_measures_the_cached_grains_again(tmp_path, monkeypatch):
    """NLSE_FORCE_TUNING=1 measures over this key's entry and keeps the others."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    four_spans = dict.fromkeys(cpu._GRAIN_KERNELS, 4 * cpu._SPAN)
    cache = tmp_path / cpu._GRAIN_CACHE
    cache.write_text(json.dumps({cpu._grain_key(): four_spans, "other": four_spans}))
    monkeypatch.setattr(cpu, "_measure_grains", measuring_one_span)
    assert cpu._grains() == measuring_one_span()
    assert json.loads(cache.read_text()) == {
        cpu._grain_key(): measuring_one_span(),
        "other": four_spans,
    }


def test_a_cache_nested_too_deep_to_read_is_measured_again(tmp_path, monkeypatch):
    """A file past json's recursion limit reads as no cache, and is written over."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    cache = tmp_path / cpu._GRAIN_CACHE
    cache.write_text("[" * NESTING)
    monkeypatch.setattr(cpu, "_measure_grains", measuring_one_span)
    assert cpu._grains() == measuring_one_span()
    assert json.loads(cache.read_text()) == {cpu._grain_key(): measuring_one_span()}


def test_a_cached_entry_too_deep_to_write_back_is_dropped(tmp_path, monkeypatch):
    """Another key's entry json reads but cannot write does not stop the import."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    depth = sys.getrecursionlimit()  # read by C, past what json.dump indents
    cache = tmp_path / cpu._GRAIN_CACHE
    cache.write_text('{"other": ' + "[" * depth + "]" * depth + "}")
    monkeypatch.setattr(cpu, "_measure_grains", measuring_one_span)
    assert cpu._grains() == measuring_one_span()
    assert json.loads(cache.read_text()) == {cpu._grain_key(): measuring_one_span()}


def test_grains_another_process_is_measuring_are_left_to_it(tmp_path, monkeypatch):
    """Its lock held: no timing beside it, nothing written, the library's grains."""
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    (tmp_path / GRAIN_LOCK).write_text("another process")
    monkeypatch.setattr(cpu, "_measure_grains", measuring_again)
    assert cpu._grains() == {}
    assert not (tmp_path / cpu._GRAIN_CACHE).exists()


def measuring_while_another_keeps_four_spans():
    """Stand in for the measurement, another process caching its key meanwhile."""
    cache = Path(os.environ["NLSE_CACHE_DIR"]) / cpu._GRAIN_CACHE
    cache.write_text(
        json.dumps({"other": dict.fromkeys(cpu._GRAIN_KERNELS, FOUR_SPANS)})
    )
    return measuring_one_span()


def test_grains_kept_while_these_were_measured_stay(tmp_path, monkeypatch):
    """The cache is read again under the lock: another key written meanwhile stays."""
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        cpu, "_measure_grains", measuring_while_another_keeps_four_spans
    )
    assert cpu._grains() == measuring_one_span()
    assert json.loads((tmp_path / cpu._GRAIN_CACHE).read_text()) == {
        "other": dict.fromkeys(cpu._GRAIN_KERNELS, FOUR_SPANS),
        cpu._grain_key(): measuring_one_span(),
    }
    assert not (tmp_path / GRAIN_LOCK).exists()


def test_grains_kept_before_the_lock_was_taken_are_not_measured_again(
    tmp_path, monkeypatch
):
    """A miss, then another process keeps them and releases: read under the lock."""
    monkeypatch.delenv("NLSE_FORCE_TUNING", raising=False)
    cache = tmp_path / cpu._GRAIN_CACHE
    kept = {cpu._grain_key(): dict.fromkeys(cpu._GRAIN_KERNELS, FOUR_SPANS)}
    cache.write_text(json.dumps(kept))
    monkeypatch.setattr(cpu, "_measure_grains", measuring_again)
    assert cpu._measure_and_keep_grains(cache) == kept[cpu._grain_key()]
    assert json.loads(cache.read_text()) == kept


def test_a_refused_grain_raises():
    """A grain of 0 elements is the library's to refuse, and raises."""
    with pytest.raises(ValueError, match="refused a propagator grain of 0"):
        cpu._set_grain("propagator", 0)


def run_child(code, **env):
    """Run ``code`` in a fresh Python with ``env`` set (None: unset); return its output."""
    # Quiet: a tuning message on stdout would join the output the callers parse.
    merged = {**os.environ, "NLSE_QUIET": "1", **env}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT,
        env={name: value for name, value in merged.items() if value is not None},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


IMPORT_NLSE = "import NLSE"

BUILD_A_SOLVER = """
import NLSE
from NLSE.kernels import cpu
NLSE.NLSE(alpha=0, power=1, window=1e-3, n2=-1e-9, V=None, L=1e-3, NX=32, NY=32,
          backend="CPU")
print(cpu._LIB.nlse_cpu_grain(0))
"""


@pytest.mark.untraced
def test_a_cache_directory_that_cannot_exist_does_not_stop_the_import(tmp_path):
    """Under a regular file: the grain is measured, kept nowhere, the solver built."""
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    grain = int(run_child(BUILD_A_SOLVER, NLSE_CACHE_DIR=str(blocker / "cache")))
    assert grain in cpu._GRAIN_CANDIDATES
    assert blocker.read_text() == ""


@pytest.mark.untraced
def test_an_unwritable_cache_directory_leaves_the_import_silent(tmp_path):
    """No lock can be made there: the grains are measured, kept nowhere, unwarned."""
    tmp_path.chmod(UNWRITABLE_MODE)
    if os.access(tmp_path, os.W_OK):
        pytest.skip("this user writes the directory anyway: root, or Windows")
    else:
        run_child(
            IMPORT_NLSE,
            NLSE_CACHE_DIR=str(tmp_path),
            NLSE_FORCE_TUNING=None,
            PYTHONWARNINGS=WARNINGS_FATAL,
        )
        assert list(tmp_path.iterdir()) == []


POOL_THREADS = """
try:
    from NLSE.kernels import cpu
except ValueError as error:
    print(error)
else:
    print(cpu._LIB.nlse_cpu_threads())
"""


@pytest.mark.untraced
def test_nlse_cpu_threads_sets_the_pool():
    """The variable is read at import."""
    assert run_child(POOL_THREADS, NLSE_CPU_THREADS="3") == "3\n"


@pytest.mark.untraced
@pytest.mark.parametrize("value", ["0", "abc", str(cpu._THREADS_MAX + 1)])
def test_a_count_the_pool_cannot_take_raises(value):
    """A mistyped cap on a shared machine is not ignored, nor one past a C int."""
    got = run_child(POOL_THREADS, NLSE_CPU_THREADS=value)
    assert got == (
        f"NLSE_CPU_THREADS must be an integer from 1 to {cpu._THREADS_MAX}, "
        f"not {value!r}\n"
    )


NO_THREADS = """
import resource, subprocess, sys
import numpy as np
from NLSE.kernels import cpu
if sys.platform == "linux":
    hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
    resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))  # no new thread at all
    count = 64
else:
    limit = subprocess.run(["sysctl", "-n", "kern.num_taskthreads"],
                           capture_output=True, text=True, check=True).stdout
    count = int(limit) + 1  # one past what a process may hold
A = np.ones(4 * cpu._SPAN, np.complex64)
assert cpu._LIB.nlse_cpu_set_threads(count) == 0
print(cpu._NATIVE_NL[A.dtype](A.ctypes.data, A.size, 0.1, 0.0, 1.0, 1.0))
"""


@pytest.mark.untraced
@pytest.mark.skipif(
    sys.platform not in ("linux", "darwin")
    or (os.name == "posix" and os.geteuid() == 0),
    reason="a thread limit this test can set: RLIMIT_NPROC binds no root",
)
def test_a_pool_that_cannot_start_returns_a_status():
    """The std::system_error of a thread not made stays in the library."""
    assert int(run_child(NO_THREADS)) == -1


def needed_symbol_versions(library):
    """Return the GLIBCXX and CXXABI versions ``library`` needs, as tuples."""
    tool = shutil.which("objdump") or shutil.which("readelf")
    if tool is None:
        pytest.skip("neither objdump nor readelf to read the symbol versions")
    else:
        flag = "-T" if tool.endswith("objdump") else "-V"
    listing = subprocess.run(
        [tool, flag, library], capture_output=True, text=True, check=True
    ).stdout
    found = re.findall(r"\b(GLIBCXX|CXXABI)_(\d+(?:\.\d+)+)\b", listing)
    return {(name, tuple(map(int, version.split(".")))) for name, version in found}


@pytest.mark.skipif(sys.platform != "linux", reason="ELF symbol versions")
def test_the_library_needs_no_libstdcxx_past_manylinux_2_28():
    """A conda Python's libstdc++, older than the compiler's, loads it."""
    needed = needed_symbol_versions(LIB._name)
    assert needed, "no libstdc++ version listed: the tool's output changed"
    too_new = {
        (name, version) for name, version in needed if version > LIBSTDCXX_CEILING[name]
    }
    assert not too_new


def test_callers_on_several_threads_each_get_their_step():
    """Calls from Python threads at once wait for each other, and none is lost."""
    fields = [problem(np.complex64, "none", seed)[0] for seed in range(8)]
    expected = [step(field, None, BRANCHES["solved"]) for field in fields]
    with ThreadPoolExecutor(CALLER_THREADS) as pool:
        got = list(pool.map(step, fields, [None] * 8, [BRANCHES["solved"]] * 8))
    for out, reference in zip(got, expected, strict=True):
        assert np.array_equal(out, reference)


def step_in_child(queue):
    """Run a kernel in a forked child and report its result."""
    field, _ = problem(np.complex64, "none")
    queue.put(step(field, None, BRANCHES["solved"]))


@pytest.mark.untraced
@pytest.mark.skipif(os.name != "posix", reason="fork is POSIX")
def test_a_forked_child_runs_the_kernels():
    """The pool's workers are not in the child: it must make its own."""
    field, _ = problem(np.complex64, "none")
    expected = step(field, None, BRANCHES["solved"])  # the parent's pool runs
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=step_in_child, args=(queue,))
    child.start()
    got = queue.get(timeout=FORK_TIMEOUT)
    child.join(FORK_TIMEOUT)
    assert child.exitcode == 0
    assert np.array_equal(got, expected)


def radial_step(field, multiplier, matrix, scale):
    """Return one radial step of a copy of the field."""
    return cpu.radial_multiply(field.copy(), multiplier, matrix, scale, False)


def radial_steps_until(stop, field, multiplier, matrix, scale):
    """Take radial steps of copies of the field until the event is set."""
    while not stop.is_set():
        radial_step(field, multiplier, matrix, scale)


def radial_step_in_child(queue, field, multiplier, matrix, scale):
    """Take one radial step in a forked child and report its result."""
    queue.put(radial_step(field, multiplier, matrix, scale))


@pytest.mark.untraced
@pytest.mark.skipif(os.name != "posix", reason="fork is POSIX")
# Python 3.12+ warns of any fork with threads running, the case under test
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*fork:DeprecationWarning")
def test_a_fork_during_a_radial_step_leaves_the_child_able_to_step():
    """A fork taken while another thread steps leaves no lock held in the child."""
    matrix, scale, multiplier, field = radial_operands(0)
    field = np.tile(field, (FORK_BATCH, 1))
    operands = (field, multiplier, matrix, scale)
    expected = radial_step(field, multiplier, matrix, scale)
    context = multiprocessing.get_context("fork")
    stop = threading.Event()
    stepping = threading.Thread(target=radial_steps_until, args=(stop, *operands))
    children = []
    stepping.start()
    try:
        for _ in range(FORKS):
            queue = context.Queue()
            child = context.Process(
                target=radial_step_in_child, args=(queue, *operands)
            )
            children.append(child)
            child.start()
            got = queue.get(timeout=FORK_TIMEOUT)
            child.join(FORK_TIMEOUT)
            assert child.exitcode == 0
            assert np.array_equal(got, expected)
    finally:
        stop.set()
        stepping.join()
        for child in children:
            if child.is_alive():
                child.kill()
                child.join()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_radial_steps_on_several_threads_each_get_their_step(dtype):
    """Concurrent radial products share no scratch buffer: each gets its own result."""
    operands = []
    for seed in range(CONCURRENT_RADIAL_SETS):
        nodes = CONCURRENT_RADIAL_NODES[seed % len(CONCURRENT_RADIAL_NODES)]
        matrix, scale, multiplier, field = radial_operands(seed, nodes)
        field = np.tile(field.astype(dtype), (CONCURRENT_RADIAL_TILES, 1))
        operands.append((field, multiplier, matrix, scale))
    expected = [radial_step(*operand) for operand in operands]
    with ThreadPoolExecutor(CALLER_THREADS) as pool:
        got = list(pool.map(radial_step, *zip(*operands, strict=True)))
    for out, reference in zip(got, expected, strict=True):
        assert np.array_equal(out, reference)


def test_a_field_the_kernel_cannot_write_is_refused():
    """A strided, read-only or real field raises before the library is called."""
    field, _ = problem(np.complex64, "none")
    with pytest.raises(ValueError, match="non-contiguous"):
        cpu._square_mod_nl_prop(field[::2], DZ, 0.0, G, ISAT)
    field.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        cpu._square_mod_nl_prop(field, DZ, 0.0, G, ISAT)
    with pytest.raises(TypeError, match="complex64 or complex128"):
        cpu._square_mod_nl_prop(field.real.copy(), DZ, 0.0, G, ISAT)


def test_a_potential_that_does_not_broadcast_is_refused():
    """The kernel reads V with the field's index: a short V would be read past."""
    field, V = problem(np.complex64, "real")
    with pytest.raises(ValueError, match="do not broadcast"):
        cpu._square_mod_nl_prop_v(field, V[:-1], DZ, 0.0, G, ISAT)
    with pytest.raises(ValueError, match="do not broadcast"):
        cpu._apply_propagator(field, field[:-1].copy())


@pytest.mark.parametrize("kind", ["real", "complex"])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_potential_along_one_axis_is_broadcast(kind, axis):
    """A (1, NX) or (NY, 1) potential steps as its broadcast to the field.

    5.0.0 ran this form and read past the potential's end: NaN at 64x64.
    """
    field, V = problem(np.complex64, kind)
    field = field[: BROADCAST_GRID**2].reshape(BROADCAST_GRID, BROADCAST_GRID)
    V = np.expand_dims(V[:BROADCAST_GRID], axis)
    expected = step(field, np.broadcast_to(V, field.shape).copy(), BRANCHES["solved"])
    got = step(field, V, BRANCHES["solved"])
    assert np.array_equal(got, expected)


def fma_probe(chains, count, reps):
    """Run nlse_cpu_fma_probe on the first ``count`` floats of ``chains``."""
    return cpu._FMA_PROBE(None if chains is None else chains.ctypes.data, count, reps)


def test_the_fma_probe_grows_each_chain_by_its_reps():
    """Each whole block's floats grow by (1 + eps)**reps, the rest unchanged.

    Catches a chain skipped or run twice, a block left out, and a write past
    the last whole block.
    """
    floats = cpu._FMA_PROBE_FLOATS
    chains = 1 + np.random.default_rng(9).random(PROBE_BLOCKS * floats + PROBE_REST)
    chains = chains.astype(np.float32)
    start = chains.copy()
    assert fma_probe(chains, chains.size, PROBE_REPS) == 0
    whole = PROBE_BLOCKS * floats
    growth = np.log(chains[:whole].astype(np.float64) / start[:whole])
    share = growth / (PROBE_REPS * np.log1p(PROBE_EPS))
    assert np.abs(share - 1).max() <= PROBE_GROWTH_SHARE
    assert np.array_equal(chains[whole:], start[whole:]), "the rest was written"


def test_the_fma_probe_refuses_a_null_array():
    """A null array with floats to probe is refused; with none, nothing runs."""
    assert fma_probe(None, cpu._FMA_PROBE_FLOATS, 1) == cpu.CPU_BAD_ARGUMENT
    assert fma_probe(None, 0, 1) == 0


# Members of one element each that no field holds: 2**61 complex64 are 2**64
# bytes, and their moments' scratch was 5 * 2**61 doubles, a std::length_error.
IMPOSSIBLE_MEMBERS = 2**61
MOMENTS_OF_IMPOSSIBLE_MEMBERS = f"""
import numpy as np
from NLSE.kernels import cpu, moments
A = np.ones(1, np.complex64)
out = np.zeros(moments.MOMENTS)
kernel = cpu._NATIVE_MOMENTS[A.dtype]
print(kernel(A.ctypes.data, None, None, None, {IMPOSSIBLE_MEMBERS}, 1, out.ctypes.data))
"""


@pytest.mark.untraced
def test_moments_of_sizes_no_field_has_are_refused():
    """A status, not an exception through the C ABI (which aborts the process)."""
    assert int(run_child(MOMENTS_OF_IMPOSSIBLE_MEMBERS)) == cpu.CPU_BAD_ARGUMENT


@pytest.mark.parametrize("status", sorted(cpu._NATIVE_STATUS))
def test_each_status_raises_with_its_reason(status):
    """Catches a status of nlse_cpu.h raised as an unknown one."""
    error = MemoryError if status == cpu.CPU_NO_MEMORY else RuntimeError
    with pytest.raises(error, match=cpu._NATIVE_STATUS[status]):
        cpu._check(status, "a kernel")


HEADER = Path(__file__).parents[2] / "native" / "cpu" / "include" / "nlse_cpu.h"
STATUS_DEFINE = re.compile(
    r"#define NLSE_CPU_"
    r"(OK|NO_THREADS|BAD_ARGUMENT|TRANSFORM_FAILED|NO_MEMORY|HALF_RUN) \(?(-?\d+)\)?"
)


def test_the_status_constants_are_the_headers():
    """Catches a status renumbered in nlse_cpu.h but not in cpu.py, or the reverse."""
    header = {
        name: int(value) for name, value in STATUS_DEFINE.findall(HEADER.read_text())
    }
    assert header == {
        "OK": cpu.CPU_OK,
        "NO_THREADS": cpu.CPU_NO_THREADS,
        "BAD_ARGUMENT": cpu.CPU_BAD_ARGUMENT,
        "TRANSFORM_FAILED": cpu.CPU_TRANSFORM_FAILED,
        "NO_MEMORY": cpu.CPU_NO_MEMORY,
        "HALF_RUN": cpu.CPU_HALF_RUN,
    }


EDGES = pytest.mark.parametrize(
    "make", [chi_kernel.field, chi_kernel.edge_field], ids=["field", "edges"]
)


def nan_blind_bits(out):
    """Return out's bytes, each NaN part numpy's NaN: a NaN's sign is not kept.

    NEON's complex128 step gives a NaN intensity's real part a negative NaN,
    the scalar one a positive NaN; both parts NaN is what test_chi_kernel asks.
    """
    parts = out.copy().view(out.real.dtype)
    parts[np.isnan(parts)] = np.nan
    return parts.view(np.uint8)


@EDGES
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", [None, "real", "complex"])
def test_the_chi_step_is_the_float64_rk4_on_every_isa(restore_isa, dtype, kind, make):
    """test_chi_kernel's bound, and its peak, at each ISA's chi kernel."""
    backend, chi = get_backend("CPU"), chi_kernel.hump_table()
    A, V = make(dtype), chi_kernel.potential(kind, dtype)
    want = chi_kernel.reference(A, V, chi)
    largest = np.max(np.abs(A.astype(np.complex128)) ** 2)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        got, peak = chi_kernel.stepped(backend, A, V, chi)
        np.testing.assert_allclose(
            chi_kernel.non_finite_as_nan(got),
            chi_kernel.non_finite_as_nan(want),
            rtol=chi_kernel.RTOL[dtype],
            atol=chi_kernel.ATOL[dtype],
            err_msg=isa,
        )
        eps = float(np.finfo(PEAK_DTYPE).eps)
        assert peak[0] == pytest.approx(largest, rel=eps, nan_ok=True)


@EDGES
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", [None, "real", "complex"])
def test_isas_of_one_rounding_agree_to_the_bit_on_chi(restore_isa, dtype, kind, make):
    """The scalar chi kernel is the reference the vector one of its rounding matches."""
    pair = SAME_ROUNDING[platform.machine().replace("aarch64", "arm64")]
    backend, chi = get_backend("CPU"), chi_kernel.hump_table()
    A, V = make(dtype), chi_kernel.potential(kind, dtype)
    outs = []
    for isa in pair:
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0, f"{isa} missing"
        outs.append(chi_kernel.stepped(backend, A, V, chi)[0])
    assert np.array_equal(nan_blind_bits(outs[0]), nan_blind_bits(outs[1]))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_each_chi_row_alone_is_the_whole_field_to_the_bit(restore_isa, dtype):
    """A row (odd length: a tail, cut elsewhere than in the whole) steps as in it."""
    backend, batched = get_backend("CPU"), chi_kernel.hump_table()
    one = ChiTable(
        batched.ln_intensity_min, batched.ln_step, batched.chi[1], batched.chi_zero[1]
    )
    A = chi_kernel.field(dtype)
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        whole = chi_kernel.stepped(backend, A, None, one)[0]
        rows = np.stack(
            [
                chi_kernel.stepped(backend, row, None, one)[0]
                for row in A.reshape(-1, A.shape[-1])
            ]
        ).reshape(A.shape)
        assert np.array_equal(whole.view(np.uint8), rows.view(np.uint8)), isa


RADIAL_NODES = 5  # nodes of the packed-matrix tests
RADIAL_ROWS = 3
RADIAL_CHURN = 50  # fresh matrices, each dead before the next is made
# of the largest entry: a stale packing is off by order 1; measured 4.5e-16
RADIAL_STALE_TOL = 1e-9


def radial_operands(seed, nodes=RADIAL_NODES):
    """Return a random symmetric T, scale, multiplier and field.

    Args:
        seed (int): Seed of the generator.
        nodes (int): Number of radial nodes.

    Returns:
        tuple: ``(matrix, scale, multiplier, field)``, complex128 field.
    """
    rng = np.random.default_rng(seed)
    entries = rng.standard_normal((nodes, nodes))
    matrix = (entries + entries.T) / np.sqrt(2 * nodes)
    scale = rng.uniform(0.5, 2, nodes)
    multiplier = np.exp(1j * rng.uniform(0, 2 * np.pi, nodes))
    shape = (RADIAL_ROWS, nodes)
    field = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return matrix, scale, multiplier, field


def test_radial_multiply_takes_a_flat_matrix():
    """T as nodes * nodes entries gives the result of T as (nodes, nodes), bit for bit."""
    matrix, scale, multiplier, field = radial_operands(0)
    shaped = cpu.radial_multiply(field.copy(), multiplier, matrix, scale, True)
    flat = cpu.radial_multiply(
        field.copy(), multiplier, matrix.reshape(-1), scale, True
    )
    np.testing.assert_array_equal(flat, shaped)


def test_the_packed_matrix_lives_with_its_matrix():
    """Each T keeps its packing across calls, alternating included, until it dies."""
    first, scale, multiplier, field = radial_operands(1)
    second = radial_operands(2)[0]
    cpu.radial_multiply(field.copy(), multiplier, first, scale, False)
    cpu.radial_multiply(field.copy(), multiplier, second, scale, False)
    assert id(first) in cpu._RADIAL_PACKED
    assert id(second) in cpu._RADIAL_PACKED
    packed = cpu._RADIAL_PACKED[id(first)]
    cpu.radial_multiply(field.copy(), multiplier, first, scale, False)
    assert cpu._RADIAL_PACKED[id(first)] is packed
    key = id(first)
    del first
    gc.collect()
    assert key not in cpu._RADIAL_PACKED


def test_a_new_matrix_never_takes_a_dead_ones_packing():
    """Fresh T's one after the other, an id reused or not: each product is its T's."""
    kept = len(cpu._RADIAL_PACKED)
    for seed in range(RADIAL_CHURN):
        matrix, scale, multiplier, field = radial_operands(seed)
        expected = (((field * scale) @ matrix) * multiplier) @ matrix / scale
        out = cpu.radial_multiply(field.copy(), multiplier, matrix, scale, False)
        np.testing.assert_allclose(
            out, expected, atol=RADIAL_STALE_TOL * np.abs(expected).max()
        )
        del matrix
    gc.collect()
    assert len(cpu._RADIAL_PACKED) == kept
