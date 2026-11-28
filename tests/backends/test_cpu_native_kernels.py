"""The kernels of libnlse_cpu: their closed forms, every ISA, the pool."""

import ctypes
import multiprocessing
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
import pytest
from NLSE.kernels import cpu

LIB = cpu._LIB
LIB.nlse_cpu_isa.restype = ctypes.c_char_p
# Every ISA a build may hold, and the pairs that round alike to the bit: no
# FMA in either on x86-64, FMA in both on arm64 (native/cpu/kernels_simd.h).
KNOWN_ISAS = ("avx2", "sse41", "neon", "scalar")
SAME_ROUNDING = {"x86_64": ("sse41", "scalar"), "arm64": ("neon", "scalar")}
# No whole number of spans or of vectors: the tail of each takes its path.
COUNT = 3 * cpu._SPAN + 905
DZ, G, ISAT = 0.3, 0.5, 2.0
# alpha of each branch: lossless, solved (u = 0.03), frozen (u = 0.6).
BRANCHES = {"lossless": 0.0, "solved": 0.05, "frozen": 1.0}
# Largest difference from the float64 closed form, in eps of the field's
# width times max|A|: measured 1.26 on every ISA of an M3 Max and a Ryzen 3
# 4100; a term dropped or a constant misrounded to float32 is ~1e3 times more.
CLOSED_FORM_EPS = 2
BROADCAST_GRID = 64  # cells a side of the one-axis potential test
FORK_TIMEOUT = 60  # s a forked child gets for one kernel call
CALLER_THREADS = 4  # Python threads calling the kernels at once
REAL = {np.complex64: np.float32, np.complex128: np.float64}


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


def loss_factor(sat, u):
    """cpu._loss_factor in float64: the saturation a solved lossy step sees."""
    P = sat
    for _ in range(cpu._LOSS_PASSES):
        Pu = P * u
        P = sat * (1 - Pu * P * (0.5 + Pu / 3 + Pu * Pu / 4))
    return P


def closed_form(field, V, alpha):
    """Return the step each branch takes, in complex128."""
    A = field.astype(np.complex128)
    V = 0.0 if V is None else V.astype(np.complex128)
    intensity = np.abs(A) ** 2
    sat = 1 / (1 + intensity / ISAT)
    u = 2 * alpha * DZ
    if abs(u) > cpu._LOSS_SOLVED_LIMIT:
        return A * np.exp(DZ * (-alpha * sat + 1j * (G * intensity * sat + V)))
    P = loss_factor(sat, u)
    return A * np.sqrt(1 - P * u) * np.exp(1j * DZ * (G * intensity * P + V))


def step(field, V, alpha):
    """Return the kernel's step of a copy of field."""
    out = field.copy()
    if V is None:
        cpu._square_mod_nl_prop(out, DZ, alpha, G, ISAT)
    else:
        cpu._square_mod_nl_prop_v(out, V, DZ, alpha, G, ISAT)
    return out


def in_eps(got, expected):
    """Largest |got - expected| in eps of got's width times max|expected|."""
    eps = np.finfo(got.real.dtype).eps
    return np.abs(got - expected).max() / (eps * np.abs(expected).max())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
@pytest.mark.parametrize("branch", BRANCHES)
def test_each_branch_is_its_closed_form(restore_isa, dtype, kind, branch):
    """On every ISA, and so in its vector body and in its tail."""
    field, V = problem(dtype, kind)
    expected = closed_form(field, V, BRANCHES[branch])
    for isa in available_isas():
        assert LIB.nlse_cpu_set_isa(isa.encode()) == 0
        assert in_eps(step(field, V, BRANCHES[branch]), expected) <= CLOSED_FORM_EPS, (
            isa
        )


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
        assert in_eps(got, expected) <= 1, isa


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


def test_the_best_isa_is_chosen():
    """Every machine this runs on has SIMD: the scalar build is only a reference."""
    assert LIB.nlse_cpu_isa().decode() != "scalar"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_a_span_is_the_parallel_kernel_to_the_bit(dtype, kind):
    """Spans cut anywhere step their elements as the whole call does."""
    field, V = problem(dtype, kind)
    whole = step(field, V, BRANCHES["solved"])
    parts = field.copy()
    cuts = [0, 1, 17, cpu._SPAN + 3, 2 * cpu._SPAN, COUNT]
    for start, stop in pairwise(cuts):
        if V is None:
            cpu._square_mod_nl_prop_span(parts, start, stop, DZ, 0.05, G, ISAT)
        else:
            cpu._square_mod_nl_prop_v_span(parts, V, start, stop, DZ, 0.05, G, ISAT)
    assert np.array_equal(parts.view(np.uint8), whole.view(np.uint8))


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


def test_the_propagator_grain_changes_no_bit():
    """Tasks of any size give the same product, and a grain of 0 is refused."""
    field, _ = problem(np.complex64, "none")
    propagator = np.exp(1j * np.linspace(0, 6, field.size)).astype(field.dtype)
    grain = LIB.nlse_cpu_propagate_grain()
    products = []
    try:
        for elements in (1, cpu._SPAN, 3 * cpu._SPAN + 1):
            assert LIB.nlse_cpu_set_propagate_grain(elements) == 0
            products.append(cpu._apply_propagator(field.copy(), propagator))
        assert LIB.nlse_cpu_set_propagate_grain(0) == -1, "accepted an empty task"
        assert LIB.nlse_cpu_propagate_grain() == 3 * cpu._SPAN + 1
    finally:
        assert LIB.nlse_cpu_set_propagate_grain(grain) == 0
    for product in products[1:]:
        assert np.array_equal(product.view(np.uint8), products[0].view(np.uint8))


def test_the_propagator_grain_is_measured_once(tmp_path, monkeypatch):
    """A second process reads the grain the first one measured and kept."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    grain = LIB.nlse_cpu_propagate_grain()
    try:
        measured = cpu._propagate_grain()
        monkeypatch.setattr(cpu, "_measure_propagate_grain", measuring_again)
        assert cpu._propagate_grain() == measured
    finally:
        assert LIB.nlse_cpu_set_propagate_grain(grain) == 0
    assert measured in {spans * cpu._SPAN for spans in cpu._GRAIN_SPANS}


def measuring_again():
    """Stand in for the measurement where the cache should have answered."""
    raise AssertionError("measured again despite a cached grain")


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
