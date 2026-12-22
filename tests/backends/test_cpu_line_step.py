"""The CPU split step on lines, a line to a thread: its runs and its segment."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import WAIST, WINDOW, Ahead, make
from NLSE import CNLSE_1d, Method, NLSE_1d, NLSE_radial, Splitting
from NLSE.backends import cpu_tuning
from NLSE.backends.backend import NONLINEAR_SHARES
from NLSE.backends.cpu import CPUBackend, SpectralStepper
from NLSE.kernels import cpu_line
from NLSE.kernels.cpu_line import LineStep

from .test_cpu_spectral_step import (
    DUELS,
    DZ,
    EPS_BOUND,
    FROZEN,
    ISAT,
    LOSSY,
    MEDIA,
    SUBSTEPS,
    G,
    error_in_eps,
    isa as isa,
    medium_step,
    program_of,
    unit_phases,
)

# The shortest, one level and two below the outer one, radix 4 and 8 outside,
# and lines past LEAF_BYTES (line.h) at both widths, split into blocks.
LENGTHS = [64, 128, 256, 2048, 16384]
SHARES = 3  # threads
STEPS = 3
N = 256  # of the solver tests: past one chunk of a leg at complex128
SOLVER_STEP = 1e-4  # m
SOLVER_STEPS = 12
POTENTIAL = 5e-3
# Largest difference from the solver's own steps, relative to max|A|, a linear
# sub-step a step: the round-off of either, by complex128, is as large.
SOLVER_BOUND = {np.complex64: 1e-6, np.complex128: 1e-13}
# Steps of a lossless complex64 line, and its norm's drift: measured 1.1e-5, the
# solver's own steps 1.2e-5, and one that takes the propagator whole 2e-3.
LONG_STEPS = 100_000
LONG_N = 64
NORM_ATOL = 2e-5
OMEGA = 300.0  # rad/m, of the pairs that turn: 0.4 rad over a run
NOT_HELD = 96  # points, no power of two
NL_LENGTH = WINDOW / 20  # m
STRONG_ALPHA = 4000.0  # 1/m: 0.4 a step, past LOSS_SOLVED_LIMIT (kernels_math.h)
TOO_LARGE = 2**63  # points whose bytes wrap a size_t


def line_problem(shape, dtype, potential, substeps):
    """Return random lines, a potential, each sub-step's propagator, wide and own.

    Args:
        shape (tuple): ``(members, nx)``.
        dtype (np.dtype): Complex width.
        potential (str): "none", "real" or "complex".
        substeps (int): Propagators, all different.

    Returns:
        tuple: ``(field, V, wide, own)``, ``own`` as ``LineStep.ordered`` takes them.
    """
    rng = np.random.default_rng(0)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    nx = shape[-1]
    V = {
        "none": None,
        "real": rng.normal(size=nx).astype(np.finfo(dtype).dtype),
        "complex": (rng.normal(size=nx) + 0.1j).astype(dtype),
    }[potential]
    wide = [unit_phases(rng, nx) for _ in range(substeps)]
    less = 1 if np.dtype(dtype) == np.complex64 else 0
    return field, V, wide, [((p - less) / nx).astype(dtype) for p in wide]


def run_lines(field, V, own, splitting, medium, steps, shares=SHARES):
    """Step every line of the field in place on one medium."""
    members = [(V, medium)] * len(field)
    step = LineStep(field.shape[-1], field.dtype, members, shares)
    program = program_of(splitting, tuple(step.ordered(p) for p in own))
    return step.run(field, program, steps)


def line_reference(field, V, wide, splitting, medium, steps):
    """Return the steps in complex128: numpy's transforms, the kernels' medium."""
    out = field.astype(np.complex128)
    before, after = NONLINEAR_SHARES[splitting]
    if V is not None:
        width = np.complex128 if np.iscomplexobj(V) else np.float64
        V = np.broadcast_to(V.astype(width), out.shape)
    for _ in range(steps):
        for share, propagator in zip(SUBSTEPS[splitting], wide, strict=True):
            medium_step(out, V, before * share * DZ, medium)
            out = np.ascontiguousarray(np.fft.ifft(np.fft.fft(out) * propagator))
            medium_step(out, V, after * share * DZ, medium)
    return out


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("nx", LENGTHS)
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
def test_a_run_is_its_steps_in_double_precision(isa, dtype, nx, splitting):
    """Each length and splitting, each sub-step on a propagator of its own.

    Catches a propagator out of the transform's order, a wrong twiddle and a
    block of a long line filtered by another's.
    """
    potential, medium = MEDIA["saturable, lossy"]
    field, V, wide, own = line_problem(
        (2, nx), dtype, potential, len(SUBSTEPS[splitting])
    )
    expected = line_reference(field, V, wide, splitting, medium, STEPS)
    got = run_lines(field, V, own, splitting, medium, STEPS)
    assert got is field, "not in place"
    assert error_in_eps(got, expected) <= EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("name", sorted(MEDIA))
@pytest.mark.parametrize("nx", [64, 4096])
@pytest.mark.parametrize("steps", [1, STEPS])
def test_every_medium_is_the_double_precision_step(isa, dtype, name, nx, steps):
    """Each branch of the nonlinear step, a line stepped whole or by chunks.

    Catches a potential read at another point than the field's.
    """
    potential, medium = MEDIA[name]
    field, V, wide, own = line_problem((1, nx), dtype, potential, 1)
    expected = line_reference(field, V, wide, Splitting.STRANG, medium, steps)
    run_lines(field, V, own, Splitting.STRANG, medium, steps)
    assert error_in_eps(field, expected) <= EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_batch_is_its_members_alone_to_the_bit(dtype):
    """Each on its own medium, on any number of threads.

    Catches two threads on one scratch, a line taken twice or by none, and a
    member stepped on another's constants.
    """
    nx, count = 1024, 7
    field, V, _, own = line_problem((count, nx), dtype, "real", 1)
    members = [
        (V * i if i % 2 else None, (alpha, G / (i + 1), isat))
        for i, (alpha, isat) in enumerate(
            zip([0.0, LOSSY, FROZEN] * count, [ISAT, np.inf] * count)
        )
        if i < count
    ]
    expected = []
    for line, member in zip(field.copy(), members, strict=True):
        step = LineStep(nx, dtype, [member], 1)
        program = program_of(Splitting.STRANG, (step.ordered(own[0]),))
        expected.append(step.run(line, program, STEPS))
    for shares in (1, 2, SHARES, 8):
        step = LineStep(nx, dtype, members, shares)
        program = program_of(Splitting.STRANG, (step.ordered(own[0]),))
        got = step.run(field.copy(), program, STEPS)
        assert np.array_equal(got, expected), shares


def run_pairs(propagator, part, lines, shares):
    """Return a copy of the pairs ``part`` after STEPS Strang steps."""
    step = LineStep(part.shape[-1], part.dtype, lines, shares, components=2)
    program = program_of(Splitting.STRANG, (step.ordered(propagator),))
    return step.run(part.copy(), program, STEPS)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_batch_of_pairs_is_its_pairs_alone_to_the_bit(dtype):
    """On any number of threads, each pair on its own media and angle."""
    nx, count = 1024, 5
    field, V, _, own = line_problem((2 * count, nx), dtype, "real", 1)
    propagator = np.stack([own[0], own[0] / 2])
    lines = [
        (V * i, (LOSSY, G / (i + 1), ISAT, G / 2, 2 * ISAT, 0.1 * (i // 2)))
        for i in range(2 * count)
    ]

    alone = [
        run_pairs(propagator, field[i : i + 2], lines[i : i + 2], 1)
        for i in range(0, 2 * count, 2)
    ]
    for shares in (1, 2, SHARES, 8):
        got = run_pairs(propagator, field, lines, shares)
        assert np.array_equal(got, np.concatenate(alone)), shares


def test_a_pair_refuses_two_kinds_of_potential():
    """Catches the run reading a null potential for one line of the two."""
    V = np.zeros(64, np.float32)
    medium = (LOSSY, G, ISAT, G, ISAT, 0.0)
    with pytest.raises(ValueError, match="two kinds"):
        LineStep(64, np.complex64, [(V, medium), (None, medium)], 1, components=2)


REFUSED = {
    "a line short": lambda A, f: (A[:-1], f),
    "another width": lambda A, f: (A.astype(np.complex128), f),
    "strided": lambda A, f: (np.asfortranarray(A), f),
    "a short factor": lambda A, f: (A, f[:-1]),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_run_refuses_arrays_it_would_overrun(case):
    """ValueError, and the field untouched."""
    field, _, _, own = line_problem((3, 64), np.complex64, "none", 1)
    given, factor = REFUSED[case](field, own[0])
    before = given.copy()
    step = LineStep(64, np.complex64, [(None, (0.0, G, np.inf))] * 3, 1)
    with pytest.raises(ValueError):
        step.run(given, program_of(Splitting.LIE, (factor,)), 1)
    assert np.array_equal(given, before)


def test_the_library_refuses_a_run_it_cannot_take():
    """No step: the field untouched."""
    field, _, _, own = line_problem((1, 64), np.complex64, "none", 1)
    before = field.copy()
    with pytest.raises((RuntimeError, ValueError)):
        run_lines(field, None, own, Splitting.LIE, (0.0, G, np.inf), 0)
    assert np.array_equal(field, before)


@pytest.mark.parametrize("nx", [0, 32, NOT_HELD, TOO_LARGE])
def test_the_library_refuses_a_length_it_has_no_transform_of(nx):
    """NULL. Catches a buffer of a wrapped size, which the run overruns."""
    width = np.dtype(np.complex64).itemsize
    assert cpu_line._LIB.nlse_cpu_line_create(nx, width, 1, 1) is None


# ── Through the solver ───────────────────────────────────────────────────────


class CountingStepper(SpectralStepper):
    """A SpectralStepper that notes each run on lines: its steps."""

    runs: list = []

    def advance(self, field, n_steps, **ends):
        """Step, then note."""
        out = super().advance(field, n_steps, **ends)
        assert isinstance(self._step, LineStep) and out is not None
        CountingStepper.runs.append(n_steps)
        return out


@pytest.fixture
def counting(monkeypatch):
    """Note every run of a native stepper, every line on the line step, unraced."""
    monkeypatch.setattr("NLSE.backends.cpu.SpectralStepper", CountingStepper)
    monkeypatch.setattr(cpu_tuning, "line_threads", lambda *lines: SHARES)
    CountingStepper.runs.clear()


def on_the_host(monkeypatch, solve, *args, **kwargs):
    """Return what the solver's own steps give, the backend opening no segment."""
    with monkeypatch.context() as patch:
        patch.setattr(CPUBackend, "open_segment", lambda self, segment: None)
        return solve(*args, **kwargs)


def line_solver(case):
    """Return a solver and its field, complex128, for a CASES or PAIRS run."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    V = None
    if "potential" in case:
        V = POTENTIAL * np.random.default_rng(2).normal(size=N)
        V = V + 0.1j * POTENTIAL if "complex potential" in case else V
    field = np.exp(-((x / WAIST) ** 2) + 20j * x / WINDOW)
    if case.startswith("pair"):
        omega = OMEGA if "turning" in case else None
        simu = make(CNLSE_1d, "CPU", n=N, V=V, symmetric=False, omega=omega)
        field = np.stack([field, 0.5 * np.roll(field.conj(), N // 9)])
        if "lossless" in case:
            simu.alpha = simu.alpha2 = 0
        elif "one of no loss" in case:
            simu.alpha2 = 0
        elif "strong loss" in case:
            simu.alpha = STRONG_ALPHA
            # The solver's own cap keeps the loss under the kernels' limit.
            simu._split_step_max_dz = lambda *field, **direction: np.inf
        elif "unsaturated" in case:
            simu.I_sat = simu.I_sat2 = np.inf
        if "batch" in case:
            scales = np.array([1.0, 0.5, 2.0])[:, None, None]
            simu.n2, simu.n12 = scales * simu.n2, scales[::-1] * simu.n12
            simu.omega = scales * OMEGA
            field = np.stack([field, field[::-1], field.conj()])
        return simu, field
    simu = make(NLSE_1d, "CPU", n=N, V=V)
    if case == "lossless":
        simu.alpha = 0
    elif case.startswith("batch"):
        simu.power = np.array([[0.5], [0.4], [0.3]]) * simu.power
        simu.n2 = np.array([[1.0], [0.5], [2.0]]) * simu.n2
        field = np.stack([field, field.conj(), field])
    return simu, field


def solve(case, dtype, splitting=Splitting.LIE, step=SOLVER_STEP, **options):
    """Return the output of SOLVER_STEPS steps of a CASES solver."""
    simu, field = line_solver(case)
    return simu.out_field(
        field.astype(dtype),
        SOLVER_STEPS * SOLVER_STEP,
        delta_z=step,
        splitting=splitting,
        verbose=False,
        plot=False,
        **options,
    )


CASES = [
    "lossy",
    "lossless",
    "real potential",
    "complex potential",
    "batch",
    "batch, potential",
]
PAIRS = [
    "pair",
    "pair, lossless",
    "pair, one of no loss",
    "pair, strong loss",
    "pair, unsaturated",
    "pair, turning",
    "pair, lossless, turning",
    "pair, turning, potential",
    "pair, complex potential",
    "pair, batch, turning, potential",
]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
@pytest.mark.parametrize("case", CASES + PAIRS)
@pytest.mark.filterwarnings("ignore:splitting=")
def test_the_solver_steps_lines_to_its_own_steps_result(
    counting, monkeypatch, case, splitting, dtype
):
    """Every step in the stepper's runs.

    Catches a merged run's bracket left out, a component stepped on the other's
    constants, intensity or loss, a loss frozen where the kernels solve it, and a
    rotation left out, taken twice or out of place.
    """
    expected = on_the_host(monkeypatch, solve, case, dtype, splitting)
    assert not CountingStepper.runs, "stepped natively all the same"
    got = solve(case, dtype, splitting)
    assert sum(CountingStepper.runs) == SOLVER_STEPS, CountingStepper.runs
    bound = SOLVER_BOUND[dtype] * len(SUBSTEPS[splitting])
    assert np.abs(got - expected).max() <= bound * np.abs(expected).max()


def ask_steps(simu, A, z, i):
    """Ask for half the step for two calls, then the whole one, and so on."""
    return SOLVER_STEP / (2 if i % 4 < 2 else 1)


def edit_field(simu, A, z, i):
    """Scale the field at every third call, in place."""
    if i % 3 == 0:
        A *= 0.8


RUNS = {
    "new steps": {"callback": ask_steps},
    "edited field": {"callback": edit_field},
    "steps ahead": {"callback": Ahead(5)},
    "backwards": {"step": -SOLVER_STEP},
}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
@pytest.mark.parametrize("run", sorted(RUNS))
@pytest.mark.parametrize("case", ["batch, potential", PAIRS[-1]])
@pytest.mark.filterwarnings("ignore:splitting=")
def test_a_run_changed_on_its_way_is_the_solver_s(
    counting, monkeypatch, case, run, splitting, dtype
):
    """Steps a callback asks for, a field it edits, runs of five steps, z < 0.

    Catches a program kept for another step and a half step taken twice.
    """
    args = (case, dtype, splitting)
    expected = on_the_host(monkeypatch, solve, *args, **RUNS[run])
    got = solve(*args, **RUNS[run])
    assert sum(CountingStepper.runs) >= SOLVER_STEPS, CountingStepper.runs
    bound = SOLVER_BOUND[dtype] * len(SUBSTEPS[splitting]) * np.abs(expected).max()
    assert np.abs(got - expected).max() <= bound


class Refilled(NLSE_1d):
    """A solver returning one buffer of its own, refilled at each build."""

    sign = 1
    buffer: np.ndarray | None = None

    def _build_propagator(self, dtype, delta_z):
        built = super()._build_propagator(dtype, self.sign * delta_z)
        if self.buffer is None:
            self.buffer = np.empty_like(built)
        self.buffer[...] = built
        return self.buffer


def flip_steps(simu, A, z, i):
    """Turn the hook's sign, ask for half the step, then the whole one again."""
    simu.sign = -1
    return SOLVER_STEP / (2 if i < 2 else 1)


def solve_flipped(cls):
    """Return the output of a ``cls`` solver's run under ``flip_steps``."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    return make(cls, "CPU", n=N).out_field(
        np.exp(-((x / WAIST) ** 2)).astype(np.complex64),
        SOLVER_STEPS * SOLVER_STEP,
        delta_z=SOLVER_STEP,
        verbose=False,
        plot=False,
        callback=flip_steps,
    )


def test_a_refilled_propagator_is_the_solver_s(counting, monkeypatch):
    """Catches a copy of the buffer kept for a step size seen before."""
    expected = on_the_host(monkeypatch, solve_flipped, Refilled)
    assert np.array_equal(solve_flipped(Refilled), expected)
    assert not CountingStepper.runs
    solve_flipped(NLSE_1d)
    assert CountingStepper.runs


class Norms(Ahead):
    """An Ahead that records the field's norm at each call."""

    def __init__(self, steps):
        super().__init__(steps)
        self.norms = []

    def __call__(self, simu, A, z, i):
        self.norms.append(np.linalg.norm(np.asarray(A).astype(np.complex128)))


def test_a_long_lossless_line_keeps_its_norm(counting):
    """complex64 adds increments: LONG_STEPS steps' round-off stays a random walk."""
    simu = make(NLSE_1d, "CPU", n=LONG_N, alpha=0)
    x = np.linspace(-WINDOW / 2, WINDOW / 2, LONG_N)
    field = np.exp(-((x / WAIST) ** 2)).astype(np.complex64)
    note = Norms(LONG_STEPS // 10)
    simu.out_field(
        field,
        LONG_STEPS * SOLVER_STEP,
        delta_z=SOLVER_STEP,
        verbose=False,
        plot=False,
        callback=note,
    )
    assert sum(CountingStepper.runs) >= LONG_STEPS
    assert note.norms[-1] / note.norms[0] == pytest.approx(1, abs=NORM_ATOL)


@pytest.mark.parametrize(
    "case",
    ["rk4", "nonlocal", "not a power of two", "loss along the line", "radial"],
)
def test_a_segment_it_cannot_step_is_the_solver_s(counting, case):
    """Stepped on the host as written, the stepper never asked."""
    n = NOT_HELD if case == "not a power of two" else N
    cls = NLSE_radial if case == "radial" else NLSE_1d
    simu = make(cls, "CPU", n=n, nl_length=NL_LENGTH if case == "nonlocal" else 0)
    if case == "loss along the line":
        simu.alpha = np.full(n, 20.0)
    simu.out_field(
        np.ones(n, np.complex64),
        3 * SOLVER_STEP,
        delta_z=SOLVER_STEP,
        method=Method.RK4 if case == "rk4" else Method.SPLIT_STEP,
        verbose=False,
        plot=False,
    )
    assert not CountingStepper.runs


def no_plan(*arguments):
    """Stand in for the library's create where memory has run out."""
    return None


def test_a_line_without_memory_for_its_scratch_is_the_solver_s(counting, monkeypatch):
    """Declined before the field is touched, down to the solver's own result."""
    expected = on_the_host(monkeypatch, solve, "lossy", np.complex64)
    library = SimpleNamespace(nlse_cpu_line_create=no_plan)
    monkeypatch.setattr(cpu_line, "_LIB", library)
    assert np.array_equal(solve("lossy", np.complex64), expected)
    assert not CountingStepper.runs


# ── Its race ─────────────────────────────────────────────────────────────────


@pytest.fixture
def racing(monkeypatch):
    """The tuner on, on a pool of SHARES threads, every native run noted."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: SHARES)
    monkeypatch.setattr("NLSE.backends.cpu.SpectralStepper", CountingStepper)
    CountingStepper.runs.clear()


def scripted_time(seconds, run, arguments):
    """Stand in for ``_time_per_step``: 1 s unblocked, ``seconds`` a line step."""
    return 1.0 if run is cpu_tuning._unblocked_steps else seconds


@pytest.mark.parametrize("case", ["lossy", "pair"])
@pytest.mark.parametrize("seconds,chosen", DUELS)
def test_fewer_lines_than_threads_run_as_their_race_says(
    racing, monkeypatch, case, seconds, chosen
):
    """By MARGIN over the solver's own steps, cached and read back.

    Catches lines taken without a race, the comparison turned round, and an entry
    the next process refuses, which would race at every run.
    """
    timing = partial(scripted_time, seconds)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", timing)
    solve(case, np.complex64)
    assert bool(CountingStepper.runs) is chosen
    CountingStepper.runs.clear()
    cpu_tuning._forget_settled()  # as a new process
    monkeypatch.setattr(cpu_tuning, "_measure", None)  # a race would raise
    solve(case, np.complex64)
    assert bool(CountingStepper.runs) is chosen


def noted_race(raced, backend, shape, dtype, threads):
    """Stand in for ``_measure``: note ``shape`` in ``raced``, keep the plain step."""
    raced.append(shape)
    return cpu_tuning._entry(None, 1.0, None, 1, 0.0)


def test_a_race_is_kept_by_points_members_and_components(racing, monkeypatch):
    """Catches one batch's answer given to another, or to a 2D grid."""
    raced = []

    monkeypatch.setattr(cpu_tuning, "_measure", partial(noted_race, raced))
    dtype = np.dtype(np.complex64)
    lines = [(1, 1, N), (2, 1, N), (1, 2, N), (1, 1, 2 * N)]
    for shape in lines + lines:
        assert cpu_tuning.line_threads(CPUBackend(), shape, dtype) is None
    assert raced == lines
    keys = {cpu_tuning._cache_key(s, dtype, SHARES) for s in [*lines, (1, N), (2, N)]}
    assert len(keys) == len(lines) + 2


def test_a_line_a_thread_is_not_raced(racing, monkeypatch):
    """Each thread has a line of its own: catches a race with one answer."""
    monkeypatch.setattr(cpu_tuning, "_measure", None)  # a race would raise
    solve("batch", np.complex64)
    assert sum(CountingStepper.runs) == SOLVER_STEPS


@pytest.mark.parametrize("case", ["lossy", "batch"])
def test_the_switch_off_keeps_lines_on_the_solver_s_steps(racing, monkeypatch, case):
    """Neither raced nor taken, however many lines."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    monkeypatch.setattr(cpu_tuning, "_measure", None)  # a race would raise
    solve(case, np.complex64)
    assert not CountingStepper.runs


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_race_times_one_step(dtype):
    """Both runners give one field: catches a factor out of order or scale."""
    shape, dtype = (1, 1, N), np.dtype(dtype)
    backend = CPUBackend()
    field, factors, propagator = cpu_tuning._line_problem(shape, dtype)
    other = field.copy()
    plans = cpu_tuning._fft_plans(backend, shape, dtype, 1, None)
    cpu_tuning._unblocked_steps(backend, plans, other, propagator, 1 + STEPS)
    # Its first step is the one _line_candidate takes to touch the scratch.
    run, arguments = cpu_tuning._line_candidate(
        (field, factors), shape, dtype, SHARES, None
    )
    run(*arguments, STEPS)
    assert np.abs(field - other).max() <= SOLVER_BOUND[dtype.type] * STEPS


@pytest.mark.parametrize("components", [1, 2])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_real_race_is_a_usable_entry(racing, dtype, components):
    """Timed for real. Catches a race that fails on a real step."""
    shape = (SHARES - 1, components, N)
    entry = cpu_tuning._measure(CPUBackend(), shape, np.dtype(dtype), SHARES)
    # Whether the control held is the machine's load, not the race's doing.
    assert cpu_tuning._usable({**entry, "control_drift": 0.0}, shape, SHARES)
    wins = entry["blocked_ms"] * (1 + cpu_tuning.MARGIN) < entry["unblocked_ms"]
    assert entry["threads"] == (SHARES - 1 if wins else None)
