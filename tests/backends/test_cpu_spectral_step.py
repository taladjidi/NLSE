"""The CPU split step and RK4 held transformed along x, their segment, the tuning."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import WINDOW, Ahead, make
from NLSE import CNLSE, NLSE, ChiTable, Method, Splitting
from NLSE.backends import cpu_tuning, tune_cpu_step
from NLSE.backends.backend import NONLINEAR_SHARES
from NLSE.backends.cpu import CPUBackend, SpectralStepper
from NLSE.kernels import cpu as kernels, cpu_spectral
from NLSE.kernels.cpu_blocked import BlockedStep
from NLSE.kernels.cpu_spectral import Program, RK4Program, SpectralStep
from NLSE.solvers.propagator import _increment_factors

from .test_cpu_native_kernels import available_isas

# (NY, NX): the smallest, each axis the longer, an odd and an even power of two
# along each: rows joined by 4 and by 8, one to three levels below them.
GRIDS = [(64, 64), (64, 256), (512, 128), (1024, 64)]
SHARES = 3  # threads: no pass's count of tasks is a multiple
DZ, G, ISAT = 0.3, 0.5, 2.0  # ~0.6 rad where |A| = 2
LOSSY = 0.05  # 2 alpha dz = 0.03, the solved branch
FROZEN = 1.0  # 0.6, past _LOSS_SOLVED_LIMIT
STEPS = 3
# Largest difference from the complex128 steps, in eps of the field's width
# times max|A|: measured 7 to 25 over GRIDS, MEDIA and the splittings; a factor
# out of the transform's order is ~1e6 times more.
EPS_BOUND = 100
# (potential, (alpha, g, Isat)): every branch of the native nonlinear step.
MEDIA = {
    "Kerr": ("none", (0.0, G, np.inf)),
    "lossy": ("none", (LOSSY, G, np.inf)),
    "saturable, lossy": ("none", (LOSSY, G, ISAT)),
    "too lossy to solve": ("none", (FROZEN, G, ISAT)),
    "real potential": ("real", (0.0, G, np.inf)),
    "complex potential": ("complex", (LOSSY, G, ISAT)),
}
# Sub-steps of each splitting, as fractions of the step: any that differ.
SUBSTEPS = {
    Splitting.LIE: (1.0,),
    Splitting.STRANG: (1.0,),
    Splitting.YOSHIDA: (1.35, -1.7, 1.35),
}
# RK4's step and the largest term of its operator along an axis: |h D| < 0.4.
RK4_STEP = 0.05
RK4_TERM = 4.0
N = 64  # solver grid of the end-to-end tests
SOLVER_STEP = 1e-4  # m, inside the solver's step limits
SOLVER_STEPS = 12
POTENTIAL = 5e-3  # of the solver tests' white noise, inside the step limits
# As EPS_BOUND, against the unblocked run: measured 4 to 10, and to 130 in a
# potential, which complex64 reads at its own width (so does the unblocked step).
SOLVER_EPS_BOUND = 400
BATCH = 3
THREADS = 2  # the step the solver tests' tuning names
# Round-off over runs of CUT_RUNS steps each: the norm of a lossless beam after
# CUT_STEPS. A field that left and came back whole at each run lost 2e-8 of it
# a run at complex64, 2e-5 here at one step a run.
CUT_STEPS = 1000
CUT_RUNS = (1, 2, 8)
CUT_PHASE = 1e-2  # rad a sub-step turns the wave by, at most
CUT_ATOL = 3e-6
# A plane wave on bins (along x, along y) over PLANE_STEPS steps of one Rayleigh
# length of a waist of WINDOW / PLANE_WAIST_FRACTION, as test_cpu_blocked_step.
PLANE_N = 128
PLANE_BINS = (5, 3)
PLANE_STEPS = 10_000
PLANE_WAIST_FRACTION = 20
PLANE_PHASE_ATOL = 2e-5  # rad
# The same wave in a Kerr medium turning it by KERR_PHASE a step: its modulus
# after KERR_STEPS, within 6e-9 a step. Twiddles each rounded to nearest lose 9e-9
# to 3.1e-8 at this size.
KERR_BINS = [(1, 0), (0, 1), (5, 3), (7, 2)]
KERR_STEPS = 1000
KERR_PHASE = 1.0  # rad
KERR_ATOL = 6e-6
# s a step takes in the scripted tuning, 1 s unblocked, and whether it is taken.
DUELS = [(0.85, True), (0.92, False), (1.1, False)]
RUN_AHEAD = 3  # steps a callback lets pass unseen
EDITED_AT = (2, 5)  # calls at which a callback scales the field
EDIT = 0.8
NL_LENGTH = WINDOW / 20  # m, of a non-local medium
CHI = 1e-4 + 1e-5j  # of a chi(I) medium in the dark
NOT_HELD = 96  # a grid of no power of two
TOO_LARGE = 2**63  # points along an axis whose bytes wrap a size_t
TOO_MANY_SHARES = 2**20 + 1


def unit_phases(rng, n):
    """Return ``n`` complex numbers of modulus 1 and random phase."""
    return np.exp(2j * np.pi * rng.random(n))


def problem(shape, dtype, potential, substeps):
    """Return a random field, a potential, and each sub-step's factors.

    Args:
        shape (tuple): ``(NY, NX)``.
        dtype (np.dtype): Complex width.
        potential (str): "none", "real" or "complex".
        substeps (int): Propagators, all different.

    Returns:
        tuple: ``(field, V, wide, factors)``: ``wide`` the complex128
            ``(rows, columns)`` of each, ``factors`` as ``SpectralStep`` takes them.
    """
    rng = np.random.default_rng(0)
    field = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    V = {
        "none": None,
        "real": rng.normal(size=shape).astype(np.finfo(dtype).dtype),
        "complex": (rng.normal(size=shape) + 0.1j).astype(dtype),
    }[potential]
    wide = [tuple(unit_phases(rng, n) for n in shape) for _ in range(substeps)]
    return field, V, wide, tuple(factors_of(*pair, dtype) for pair in wide)


def factors_of(rows, columns, dtype):
    """Return the step's factors of ``rows[y] columns[x]``, increments at complex64."""
    n_fft = rows.size * columns.size
    if np.dtype(dtype) != np.complex64:
        return rows / n_fft, columns
    parts = _increment_factors(np.log(rows), np.log(columns), n_fft)
    return tuple(part.astype(np.complex64) for part in parts)


def program_of(splitting, factors, dz=DZ):
    """Return the splitting's step, its lengths one by one, as the stepper's."""
    before, after = NONLINEAR_SHARES[splitting]
    pieces = [share * dz for share in SUBSTEPS[splitting]]
    lengths = tuple(
        (after * piece, before * following)
        for piece, following in zip(pieces, [*pieces[1:], pieces[0]], strict=True)
    )
    return Program(factors, lengths, before * pieces[0], (after * pieces[-1], 0.0))


def reference(field, V, wide, splitting, medium, steps=STEPS):
    """Return the steps in complex128: numpy's transforms, the kernels' medium."""
    out = field.astype(np.complex128)
    before, after = NONLINEAR_SHARES[splitting]
    if V is not None:
        V = V.astype(np.complex128 if np.iscomplexobj(V) else np.float64)
    for _ in range(steps):
        for share, (rows, columns) in zip(SUBSTEPS[splitting], wide, strict=True):
            medium_step(out, V, before * share * DZ, medium)
            out = np.fft.ifft2(np.fft.fft2(out) * rows[:, None] * columns)
            out = np.ascontiguousarray(out)
            medium_step(out, V, after * share * DZ, medium)
    return out


def medium_step(field, V, dz, medium):
    """Take the complex128 nonlinear step of ``dz`` in place, none where dz is 0."""
    if dz == 0:
        return
    elif V is None:
        kernels.square_mod_nl_prop(field, dz, *medium)
    else:
        kernels.square_mod_nl_prop_v(field, V, dz, *medium)


def error_in_eps(got, expected):
    """Return max|got - expected| in eps of ``got``'s width times max|expected|."""
    return np.abs(got - expected).max() / (
        np.abs(expected).max() * np.finfo(got.dtype).eps
    )


@pytest.fixture(params=available_isas())
def isa(request):
    """Run on each ISA of this build the machine has; a plan keeps its own."""
    default = kernels._LIB.nlse_cpu_isa()
    assert kernels._LIB.nlse_cpu_set_isa(request.param.encode()) == 0
    yield request.param
    assert kernels._LIB.nlse_cpu_set_isa(default) == 0


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", GRIDS, ids=str)
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
def test_a_run_is_its_steps_in_double_precision(isa, dtype, shape, splitting):
    """Each grid and splitting, each sub-step on a propagator of its own.

    Catches factors out of the transforms' order, a wrong twiddle, a sub-step
    stepped by another's factors or length, and a pass that skips a task.
    """
    potential, medium = MEDIA["saturable, lossy"]
    field, V, wide, factors = problem(shape, dtype, potential, len(SUBSTEPS[splitting]))
    expected = reference(field, V, wide, splitting, medium)
    step = SpectralStep(shape, dtype, SHARES)
    got = step.run(field, program_of(splitting, factors), V, medium, STEPS)
    assert got is field, "not in place"
    assert error_in_eps(got, expected) <= EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("name", sorted(MEDIA))
@pytest.mark.parametrize("steps", [1, STEPS])
def test_every_medium_is_the_double_precision_step(isa, dtype, name, steps):
    """Each branch of the nonlinear step, inside a run and at its ends.

    Catches a potential read at another point than the field's.
    """
    potential, medium = MEDIA[name]
    shape, splitting = (64, 256), Splitting.STRANG
    field, V, wide, factors = problem(shape, dtype, potential, 1)
    expected = reference(field, V, wide, splitting, medium, steps)
    step = SpectralStep(shape, dtype, SHARES)
    step.run(field, program_of(splitting, factors), V, medium, steps)
    assert error_in_eps(field, expected) <= EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_every_share_count_is_the_same_run_to_the_bit(dtype):
    """Catches two shares on one scratch, and a task taken twice or by none."""
    shape = (512, 128)
    field, V, _, factors = problem(shape, dtype, "real", 1)
    program, medium = program_of(Splitting.LIE, factors), (LOSSY, G, ISAT)
    alone = SpectralStep(shape, dtype, 1).run(field.copy(), program, V, medium, STEPS)
    for shares in (2, SHARES, 8, 1000):
        step = SpectralStep(shape, dtype, shares)
        got = step.run(field.copy(), program, V, medium, STEPS)
        assert np.array_equal(got, alone), shares


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_one_step_is_the_blocked_step(dtype):
    """Called, or by ``linear``, it takes a ``BlockedStep``'s arguments and step."""
    shape = (128, 256)
    field, V, _, factors = problem(shape, dtype, "real", 1)
    nonlinear = (DZ, LOSSY, G, ISAT)
    spectral, blocked = (
        SpectralStep(shape, dtype, SHARES),
        BlockedStep(shape, np.dtype(dtype), 16, SHARES),
    )
    got = spectral(field.copy(), factors[0], V, nonlinear)
    expected = blocked(field.copy(), factors[0], V, nonlinear)
    assert error_in_eps(got, expected) <= EPS_BOUND
    got = spectral.linear(field.copy(), factors[0])
    assert error_in_eps(got, blocked.linear(field.copy(), factors[0])) <= EPS_BOUND


@pytest.mark.parametrize("steps", CUT_RUNS)
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
def test_short_runs_keep_the_norm(splitting, steps):
    """complex64 leaves its field by increments: no round-off adds up over the runs.

    Catches a run that gives the field back as its transform there and back.
    """
    shape = (64, 128)
    rng = np.random.default_rng(1)
    x, y = np.linspace(-1, 1, shape[1]), np.linspace(-1, 1, shape[0])[:, None]
    field = np.exp(-4 * (x**2 + y**2)).astype(np.complex64)
    norm = np.linalg.norm(field.astype(np.complex128))
    factors = tuple(
        factors_of(
            *(np.exp(1j * CUT_PHASE * rng.random(n)) for n in shape), np.complex64
        )
        for _ in SUBSTEPS[splitting]
    )
    step, program = SpectralStep(shape, np.complex64, 1), program_of(splitting, factors)
    for _ in range(CUT_STEPS // steps):
        step.run(field, program, None, (0.0, G, np.inf), steps)
    kept = np.linalg.norm(field.astype(np.complex128)) / norm
    assert kept == pytest.approx(1, abs=CUT_ATOL)


def rk4_slope(field, V, terms, medium):
    """Return RK4's slope in complex128: numpy's transforms, the medium's formula."""
    alpha, g, isat = medium
    rows, offsets = terms
    intensity = np.abs(field) ** 2
    rate = (1j * g * intensity - alpha) / (1 + intensity / isat)
    rate = rate if V is None else rate + 1j * V.astype(np.complex128)
    linear = np.fft.ifft2((rows[:, None] + offsets) * np.fft.fft2(field))
    return linear + rate * field


def rk4_reference(field, V, terms, medium, steps):
    """Return ``steps`` classic RK4 steps of RK4_STEP in complex128."""
    out, h = field.astype(np.complex128), RK4_STEP
    for _ in range(steps):
        k1 = rk4_slope(out, V, terms, medium)
        k2 = rk4_slope(out + h / 2 * k1, V, terms, medium)
        k3 = rk4_slope(out + h / 2 * k2, V, terms, medium)
        k4 = rk4_slope(out + h * k3, V, terms, medium)
        out = out + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def rk4_problem(shape, dtype, potential):
    """Return a random field, a potential, complex128 terms, and the run's program."""
    field, V, _, _ = problem(shape, dtype, potential, 1)
    rng = np.random.default_rng(3)
    terms = tuple(-1j * RK4_TERM * rng.random(n) - 0.1 for n in shape)
    own = tuple((term / field.size).astype(dtype) for term in terms)
    return field, V, terms, RK4Program(own, RK4_STEP)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", GRIDS, ids=str)
@pytest.mark.parametrize("steps", [1, STEPS])
def test_an_rk4_run_is_its_steps_in_double_precision(isa, dtype, shape, steps):
    """Each grid, one step, which adds its increment, and several.

    Catches a stage on another's slope, reach or weight, a term out of the
    transforms' order, and a slope left out of the sum.
    """
    potential, medium = MEDIA["saturable, lossy"]
    field, V, terms, program = rk4_problem(shape, dtype, potential)
    expected = rk4_reference(field, V, terms, medium, steps)
    got = SpectralStep(shape, dtype, SHARES).rk4(field, program, V, medium, steps)
    assert got is field, "not in place"
    assert error_in_eps(got, expected) <= EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("name", sorted(MEDIA))
def test_every_medium_is_rk4_s_slope(isa, dtype, name):
    """Each term of the slope, and a plan shared by the two methods.

    Catches a potential read at another point than the field's, and a split
    step left with RK4's terms or destinations.
    """
    potential, medium = MEDIA[name]
    shape = (64, 256)
    field, V, terms, program = rk4_problem(shape, dtype, potential)
    split, _, wide, factors = problem(shape, dtype, potential, 1)
    expected = rk4_reference(field, V, terms, medium, STEPS)
    step = SpectralStep(shape, dtype, SHARES)
    step.rk4(field, program, V, medium, STEPS)
    assert error_in_eps(field, expected) <= EPS_BOUND
    expected = reference(split, V, wide, Splitting.LIE, medium)
    step.run(split, program_of(Splitting.LIE, factors), V, medium, STEPS)
    assert error_in_eps(split, expected) <= EPS_BOUND


def test_rk4_is_the_same_run_on_any_shares():
    """To the bit. Catches two shares on one scratch, and a stage's sums raced."""
    shape = (512, 128)
    field, V, _, program = rk4_problem(shape, np.complex64, "real")
    medium = (LOSSY, G, ISAT)
    alone = SpectralStep(shape, np.complex64, 1).rk4(
        field.copy(), program, V, medium, STEPS
    )
    for shares in (2, SHARES, 8):
        step = SpectralStep(shape, np.complex64, shares)
        got = step.rk4(field.copy(), program, V, medium, STEPS)
        assert np.array_equal(got, alone), shares


def test_an_rk4_run_refuses_what_it_would_overrun():
    """A short term, a term of the other width, no step: the field untouched."""
    shape = (64, 128)
    field, _, _, program = rk4_problem(shape, np.complex64, "none")
    before, step = field.copy(), SpectralStep(shape, np.complex64, 1)
    rows, offsets = program.terms
    bad = [((rows[:-1], offsets), 1), ((rows, offsets.astype(complex)), 1)]
    for terms, steps in [*bad, (program.terms, 0)]:
        with pytest.raises((RuntimeError, ValueError)):
            step.rk4(field, RK4Program(terms, RK4_STEP), None, (0.0, G, np.inf), steps)
    assert np.array_equal(field, before)


REFUSED = {
    "another shape": lambda A, f: (A[:, :64], f, None),
    "another width": lambda A, f: (A.astype(np.complex128), f, None),
    "strided": lambda A, f: (np.asfortranarray(A), f, None),
    "read-only": lambda A, f: (np.frombuffer(A.tobytes(), A.dtype), f, None),
    "two factors at complex64": lambda A, f: (A, (f[0][:2],), None),
    "a short factor": lambda A, f: (A, ((f[0][0][:-1], *f[0][1:]),), None),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_run_refuses_arrays_it_would_overrun(case):
    """ValueError, and the field untouched."""
    shape = (64, 128)
    field, _, _, factors = problem(shape, np.complex64, "none", 1)
    given, factors, V = REFUSED[case](field, factors)
    if case == "read-only":
        given = given.reshape(shape)
    before = given.copy()
    step = SpectralStep(shape, np.complex64, 1)
    program = Program(factors, ((DZ, 0.0),), 0.0, (DZ, 0.0))
    with pytest.raises(ValueError):
        step.run(given, program, V, (0.0, G, np.inf), 1)
    assert np.array_equal(given, before)


def test_the_library_refuses_a_run_it_cannot_take():
    """No step, a sub-step too many, or no nonlinear step between two of them."""
    shape = (64, 64)
    field, _, _, factors = problem(shape, np.complex64, "none", 1)
    before, step = field.copy(), SpectralStep(shape, np.complex64, 1)
    lengths = (DZ, 0.0)
    good = Program(factors, (lengths,), 0.0, lengths)
    empty = Program(factors, ((0.0, 0.0),), 0.0, lengths)
    for program, steps in ((good, 0), (empty, 2)):
        with pytest.raises((RuntimeError, ValueError)):
            step.run(field, program, None, (0.0, G, np.inf), steps)
    assert np.array_equal(field, before)


def test_a_grid_it_does_not_hold_is_refused():
    """Powers of two from MIN_POINTS on: catches a plan made for another grid."""
    least = cpu_spectral.MIN_POINTS
    assert cpu_spectral.holds((least, 2 * least))
    for shape in ((least // 2, least), (least, 3 * least), (least + 1, least), (0, 0)):
        assert not cpu_spectral.holds(shape), shape
        with pytest.raises(ValueError):
            SpectralStep(shape, np.complex64, 1)
    with pytest.raises(ValueError):
        SpectralStep((least, least), np.complex64, 0)


@pytest.mark.parametrize(
    "ny,shares", [(TOO_LARGE, 1), (cpu_spectral.MIN_POINTS, TOO_MANY_SHARES)]
)
def test_the_library_refuses_a_plan_whose_size_wraps(ny, shares):
    """NULL. Catches a buffer of the wrapped size, which the passes overrun."""
    nx, width = cpu_spectral.MIN_POINTS, np.dtype(np.complex64).itemsize
    create = cpu_spectral._LIB.nlse_cpu_spectral_create
    assert create(ny, nx, width, shares) is None


# ── Through the solver ───────────────────────────────────────────────────────


class CountingStepper(SpectralStepper):
    """A SpectralStepper that notes each run: its steps, or None declined."""

    runs: list = []

    def advance(self, field, n_steps, **ends):
        """Step, then note."""
        out = super().advance(field, n_steps, **ends)
        CountingStepper.runs.append(None if out is None else n_steps)
        return out


def spectral_entry(threads=THREADS):
    """Return a tuning's entry naming the spectral step on ``threads``."""
    step = SpectralStep((N, N), np.complex64, threads)
    return cpu_tuning._entry(step, 2.0, 1.0, 1, 0.0)


def measured(backend, shape, dtype, threads):
    """Stand in for ``cpu_tuning._measure``: the spectral step where held."""
    held = cpu_spectral.holds(shape)
    return spectral_entry() if held else cpu_tuning._entry(None, 1.0, None, 1, 0.0)


@pytest.fixture
def stepping(monkeypatch):
    """Blocking on, each held grid on the spectral step, every run noted."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: SHARES)
    monkeypatch.setattr(cpu_tuning, "_measure", measured)
    monkeypatch.setattr("NLSE.backends.cpu.SpectralStepper", CountingStepper)
    CountingStepper.runs.clear()


def per_member(values):
    """Return one value a member, as a batched solver's constants."""
    return np.array(values)[:, None, None]


def solve(
    case,
    dtype,
    splitting=Splitting.LIE,
    callback=None,
    method=Method.SPLIT_STEP,
    step=SOLVER_STEP,
):
    """Return the output of SOLVER_STEPS steps of a CASES solver."""
    V = None
    if case in ("real potential", "complex potential", "batch, potential"):
        V = POTENTIAL * np.random.default_rng(2).normal(size=(N, N))
        V = V + 0.1j * POTENTIAL if case == "complex potential" else V
    simu = make(NLSE, "CPU", n=N, V=V)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / (WINDOW / 4) ** 2)
    field = (field * np.exp(1j * simu.XX / WINDOW * 20)).astype(dtype)
    if case == "lossless":
        simu.alpha = 0
    elif case.startswith("batch"):
        simu.power = per_member([0.5, 0.4, 0.3]) * simu.power
        simu.n2 = per_member([1.0, 0.5, 2.0]) * simu.n2
        field = np.stack([field, field.conj(), field])
    return np.asarray(
        simu.out_field(
            field,
            SOLVER_STEPS * SOLVER_STEP,
            delta_z=step,
            splitting=splitting,
            method=method,
            verbose=False,
            plot=False,
            callback=callback,
        )
    )


CASES = [
    "lossy",
    "lossless",
    "real potential",
    "complex potential",
    "batch",
    "batch, potential",
]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("splitting", list(SUBSTEPS))
@pytest.mark.parametrize("case", CASES)
@pytest.mark.filterwarnings("ignore:splitting=")
def test_the_solver_steps_natively_to_the_unblocked_result(
    stepping, monkeypatch, case, splitting, dtype
):
    """Every step in the stepper's runs, landing where complex128 does unblocked.

    Catches a member stepped on another's constants, a merged run's bracket
    left out or taken twice, and a sub-step's halves swapped.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = solve(case, np.complex128, splitting)
    assert not CountingStepper.runs, "stepped natively with blocking off"
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = solve(case, dtype, splitting)
    assert sum(CountingStepper.runs) == SOLVER_STEPS, CountingStepper.runs
    assert error_in_eps(got, expected) <= SOLVER_EPS_BOUND


@pytest.mark.parametrize("splitting", list(SUBSTEPS))
@pytest.mark.filterwarnings("ignore:splitting=")
def test_a_callback_sees_the_whole_step(stepping, monkeypatch, splitting):
    """Called at every step, on the field in space, the pending half step closed."""
    seen: dict = {"0": [], "1": []}
    for blocking, fields in seen.items():
        monkeypatch.setenv("NLSE_CPU_BLOCKING", blocking)
        solve(
            "lossy",
            np.complex128,
            splitting,
            lambda simu, A, z, i, fields=fields: fields.append(np.array(A)),
        )
    assert sum(CountingStepper.runs) == SOLVER_STEPS
    assert len(seen["1"]) == len(seen["0"]) >= SOLVER_STEPS
    for got, expected in zip(seen["1"], seen["0"], strict=True):
        assert error_in_eps(got, expected) <= SOLVER_EPS_BOUND


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", CASES)
def test_the_solver_s_rk4_runs_natively_to_the_host_result(
    stepping, monkeypatch, case, dtype
):
    """Every step in the stepper's runs, landing where complex128 does on the host.

    Catches the operator's terms with 1/N twice or not at all.
    """
    rk4 = partial(solve, case, splitting=Splitting.LIE, method=Method.RK4)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = rk4(dtype=np.complex128)
    assert not CountingStepper.runs, "stepped natively with blocking off"
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = rk4(dtype=dtype)
    # A potential shortens RK4's steps; the None of a run declined does not add.
    assert sum(CountingStepper.runs) >= SOLVER_STEPS, CountingStepper.runs
    assert error_in_eps(got, expected) <= SOLVER_EPS_BOUND


def ask_steps(simu, A, z, i):
    """Ask for an eighth of the step for two calls, then a quarter, and so on.

    Both under RK4's limit, 3.4e-5 m here: an asked step is not lowered to it.
    """
    return SOLVER_STEP / (8 if i % 4 < 2 else 4)


def edit_field(simu, A, z, i):
    """Scale the field at some calls, in place."""
    if i in EDITED_AT:
        A *= EDIT


RUNS = {
    "new steps": {"callback": ask_steps},
    "edited field": {"callback": edit_field},
    "steps ahead": {"callback": Ahead(RUN_AHEAD)},
    "backwards": {"step": -SOLVER_STEP},
}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("run", sorted(RUNS))
def test_a_run_changed_on_its_way_is_the_unblocked_one(
    stepping, monkeypatch, run, method, dtype
):
    """A step a callback asks for and back, a field it edits, runs of three, z < 0.

    Catches a program kept for another step, a state kept past the call, and
    a run counted by another length than its own.
    """
    take = partial(solve, "real potential", method=method, **RUNS[run])
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = take(np.complex128)
    assert not CountingStepper.runs, "stepped natively with blocking off"
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    got = take(dtype)
    assert sum(CountingStepper.runs) >= SOLVER_STEPS, CountingStepper.runs
    if run == "steps ahead":
        assert max(CountingStepper.runs) == RUN_AHEAD
    assert error_in_eps(got, expected) <= SOLVER_EPS_BOUND


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_the_field_sized_buffers_go_with_the_run(stepping, method):
    """Freed at its end, made again by the next, which lands on the same bits."""
    first = solve("real potential", np.complex64, method=method)
    step = cpu_tuning.settled_step((N, N), np.dtype(np.complex64))
    assert isinstance(step, SpectralStep) and step._handle is None
    again = solve("real potential", np.complex64, method=method)
    assert np.array_equal(first, again)


def no_plan(*arguments):
    """Stand in for the library's create where memory has run out."""
    return None


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_a_run_without_memory_for_the_buffers_is_the_solver_s(
    stepping, monkeypatch, method
):
    """Declined before the field is touched, down to its unblocked result."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    expected = solve("lossy", np.complex64, method=method)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    library = SimpleNamespace(nlse_cpu_spectral_create=no_plan)
    monkeypatch.setattr(cpu_spectral, "_LIB", library)
    got = solve("lossy", np.complex64, method=method)
    assert CountingStepper.runs and not any(CountingStepper.runs)
    assert np.array_equal(got, expected)


def test_linear_planes_without_memory_are_the_solver_s(stepping, monkeypatch):
    """The coupled solver's linear step, which takes each plane through the step."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")
    simu, field = declined_solver("coupled")
    kwargs = {"delta_z": SOLVER_STEP, "verbose": False, "plot": False}
    expected = simu.out_field(field, 3 * SOLVER_STEP, **kwargs)
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    library = SimpleNamespace(nlse_cpu_spectral_create=no_plan)
    monkeypatch.setattr(cpu_spectral, "_LIB", library)
    got = declined_solver("coupled")[0].out_field(field, 3 * SOLVER_STEP, **kwargs)
    assert np.array_equal(got, expected)


def test_memory_gone_within_a_batch_is_raised(stepping, monkeypatch):
    """A member has stepped: the solver must not step the batch again."""
    run, left = SpectralStep.run, [None]  # one member's

    def once(self, *args, **kwargs):
        if not left:
            raise MemoryError("the second member's")
        left.pop()
        return run(self, *args, **kwargs)

    monkeypatch.setattr(SpectralStep, "run", once)
    with pytest.raises(MemoryError, match="second member"):
        solve("batch", np.complex64)


def test_a_run_that_fails_midway_is_raised(stepping, monkeypatch):
    """The field holds neither state: catches one handed to the solver to go on."""
    monkeypatch.setattr(cpu_spectral, "_EXECUTE", lambda *args: kernels.CPU_HALF_RUN)
    with pytest.raises(RuntimeError, match="field is lost"):
        solve("lossy", np.complex64)


@pytest.mark.parametrize("change", ["cross term", "own operator"])
def test_an_rk4_operator_of_no_two_terms_is_the_solver_s(stepping, monkeypatch, change):
    """A cross term, or an operator set in a callback, steps on the host as written."""
    simu = make(NLSE, "CPU", n=N)
    built = simu._compute_propagator_rk4
    if change == "cross term":
        monkeypatch.setattr(
            type(simu),
            "_compute_propagator_rk4",
            lambda self: built() * (1 + self.Kxx * self.Kyy / np.max(self.Kxx) ** 2),
        )
        field = np.ones((N, N), np.complex64)
        simu.out_field(
            field,
            3 * SOLVER_STEP,
            delta_z=SOLVER_STEP,
            method=Method.RK4,
            verbose=False,
            plot=False,
        )
        assert not CountingStepper.runs, "the stepper took it"
    else:
        simu.propagator = np.zeros((N, N), np.complex64)
        (linear,) = simu._rk4_linear_steps(SOLVER_STEP)
        assert linear.increments() is None


def declined_solver(case):
    """Return a solver whose segments the spectral step does not take, its field."""
    if case == "coupled":
        simu = make(CNLSE, "CPU", n=N)
        return simu, np.ones((2, N, N), np.complex64)
    n = 48 if case == "not a power of two" else N
    nl_length = NL_LENGTH if case == "nonlocal" else 0
    simu = make(NLSE, "CPU", n=n, nl_length=nl_length)
    field = np.ones((simu.NY, simu.NX), np.complex64)
    if case == "loss over the grid":
        simu.alpha = np.full((N, N), 20.0)
    elif case == "chi(I)":
        intensity = np.logspace(0, 8, 33)  # W/m^2, around the beam's 1e4
        response = CHI / (1 + intensity / 1e4)
        simu.chi = ChiTable.from_arrays(intensity, response, CHI)
        simu.n2 = simu.alpha = 0  # the table's
        simu.I_sat = np.inf
    return simu, field


@pytest.mark.parametrize(
    "case",
    ["coupled", "not a power of two", "loss over the grid", "nonlocal", "chi(I)"],
)
def test_a_segment_it_cannot_step_is_the_solver_s(stepping, monkeypatch, case):
    """The run goes on in the solver, to its unblocked result."""
    outs = []
    for blocking in "01":
        monkeypatch.setenv("NLSE_CPU_BLOCKING", blocking)
        simu, field = declined_solver(case)
        outs.append(
            simu.out_field(
                field, 3 * SOLVER_STEP, delta_z=SOLVER_STEP, verbose=False, plot=False
            )
        )
    assert not CountingStepper.runs, "the stepper took it"
    assert error_in_eps(outs[1], outs[0]) <= SOLVER_EPS_BOUND


def test_a_complex64_plane_wave_keeps_its_phase(stepping):
    """A plane wave's phase is ``-(kx^2 + ky^2) z / (2 k)``, to round-off.

    Catches a run that multiplies by the whole propagator in complex64, whose
    rounding turns every step the same way.
    """
    simu = make(NLSE, "CPU", n=PLANE_N, n2=0, alpha=0)
    kx, ky = simu.Kxx[0, PLANE_BINS[0]], simu.Kyy[PLANE_BINS[1], 0]
    z = simu.k * (WINDOW / PLANE_WAIST_FRACTION) ** 2 / 2
    field = np.exp(1j * (kx * simu.XX + ky * simu.YY)).astype(np.complex64)
    out = simu.out_field(
        field, z, delta_z=z / PLANE_STEPS, verbose=False, plot=False, normalize=False
    )
    # The solver counts one whole step less, and takes it as z's remainder.
    assert sum(CountingStepper.runs) >= PLANE_STEPS - 1
    exact = np.exp(
        1j * (kx * simu.XX + ky * simu.YY - (kx**2 + ky**2) * z / (2 * simu.k))
    )
    got = float(np.max(np.abs(np.angle(np.asarray(out) / exact))))
    assert got < PLANE_PHASE_ATOL, f"{got:.2e} rad off after {PLANE_STEPS} steps"


@pytest.mark.parametrize("bins", KERR_BINS, ids=str)
def test_a_complex64_plane_wave_keeps_its_modulus_in_a_kerr_medium(isa, bins):
    """``|A|`` is constant whatever the nonlinearity: the wave only turns.

    Catches twiddles rounded one by one: a step adds the transform of what the
    medium changed, so ``|w|^2 - 1`` is lost from the field at every step.
    """
    turns = np.arange(PLANE_N) / PLANE_N
    wave = np.exp(2j * np.pi * (bins[0] * turns + bins[1] * turns[:, None]))
    field = wave.astype(np.complex64)
    ones = np.ones(PLANE_N, np.complex128)
    program = program_of(Splitting.LIE, (factors_of(ones, ones, np.complex64),))
    step = SpectralStep(field.shape, np.complex64, SHARES)
    step.run(field, program, None, (0.0, KERR_PHASE / DZ, np.inf), KERR_STEPS)
    assert np.linalg.norm(field.astype(np.complex128)) / PLANE_N == pytest.approx(
        1, abs=KERR_ATOL
    )


# ── Its tuning ───────────────────────────────────────────────────────────────


def scripted_time(spectral, fastest, run, arguments):
    """Stand in for ``_time_per_step``: 1 s unblocked, ``spectral`` s on ``fastest``."""
    if run is cpu_tuning._unblocked_steps:
        return 1.0
    return spectral if arguments[0].threads == fastest else 2.0


@pytest.mark.parametrize("fastest", [1, SHARES])
@pytest.mark.parametrize("seconds,chosen", DUELS)
def test_a_held_grid_is_tuned_on_its_threads(monkeypatch, seconds, chosen, fastest):
    """The fastest count, by MARGIN over the unblocked step, cached and read back.

    Catches a blocked step tuned on the grid, the comparison turned round, and
    an entry the next process refuses, which would measure at every run.
    """
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "1")
    monkeypatch.setenv("NLSE_QUIET", "1")
    monkeypatch.setattr(cpu_tuning, "available_threads", lambda: SHARES)
    timing = partial(scripted_time, seconds, fastest)
    monkeypatch.setattr(cpu_tuning, "_time_per_step", timing)
    entry = tune_cpu_step((N, N), np.complex64, force=True)
    assert entry["threads"] == (fastest if chosen else None)
    assert entry["rows"] is entry["tile"] is entry["streamed"] is None
    assert entry["blocked_ms"] == pytest.approx(seconds * 1e3)
    assert cpu_tuning._usable(entry, (N, N), SHARES)
    cpu_tuning._forget_settled()  # as a new process
    monkeypatch.setattr(cpu_tuning, "_measure", None)  # a measurement would raise
    step = cpu_tuning.blocked_step(CPUBackend(), (N, N), np.dtype(np.complex64))
    assert (step is not None) is chosen
    if chosen:
        assert isinstance(step, SpectralStep) and step.threads == fastest


def test_rk4_does_not_tune_a_grid_the_step_does_not_hold(stepping, monkeypatch):
    """No blocked step takes RK4 there. Catches a run waiting for a split step's."""
    monkeypatch.setattr(cpu_tuning, "_measure", None)  # a measurement would raise
    simu = make(NLSE, "CPU", n=NOT_HELD)
    field = np.ones((NOT_HELD, NOT_HELD), np.complex64)
    simu.out_field(
        field,
        3 * SOLVER_STEP,
        delta_z=SOLVER_STEP,
        method=Method.RK4,
        verbose=False,
        plot=False,
    )


def test_a_tuning_without_memory_leaves_the_grid_unblocked(stepping, monkeypatch):
    """In this process, once: catches a run that fails, and one tuned at each step."""
    asked = []

    def short(backend, shape, dtype, threads):
        asked.append(shape)
        raise MemoryError("no field a candidate")

    monkeypatch.setattr(cpu_tuning, "_measure", short)
    solve("lossy", np.complex64)
    assert not any(CountingStepper.runs)
    assert asked == [(N, N)]


def test_the_tuning_holds_one_state_at_a_time(monkeypatch):
    """Catches a candidate's buffers kept while the next is timed."""
    held, most = set(), []
    create = cpu_spectral._LIB.nlse_cpu_spectral_create
    destroy = cpu_spectral._LIB.nlse_cpu_spectral_destroy

    def counted(*arguments):
        handle = create(*arguments)
        held.add(handle)
        most.append(len(held))
        return handle

    def dropped(handle):
        held.remove(handle)
        destroy(handle)

    library = SimpleNamespace(
        nlse_cpu_spectral_create=counted, nlse_cpu_spectral_destroy=dropped
    )
    monkeypatch.setattr(cpu_spectral, "_LIB", library)
    dtype = np.dtype(np.complex64)
    field, factors, _ = cpu_tuning._tuning_problem((N, N), dtype)
    cpu_tuning._fastest_spectral((field, factors), (N, N), dtype, SHARES, None)
    assert max(most) == 1


def test_an_entry_of_the_other_step_is_not_used():
    """A block on a held grid, or bare threads on another: measured again."""
    entry = spectral_entry()
    assert cpu_tuning._usable(entry, (N, N), SHARES)
    assert not cpu_tuning._usable(entry, (48, 40), SHARES)
    assert not cpu_tuning._usable({**entry, "threads": SHARES + 1}, (N, N), SHARES)
    block = {"rows": 8, "threads": 2, "pad_bytes": 0, "tile": 8, "streamed": False}
    assert cpu_tuning._usable({**entry, **block}, (48, 40), SHARES)
    assert not cpu_tuning._usable({**entry, **block}, (N, N), SHARES)
