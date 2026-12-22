"""OpenCL's fused-axis step: its transforms, closed forms, VkFFT's answer."""

import dataclasses
import functools
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from NLSE import NLSE, ChiTable, Method, NLSE_1d, Splitting
from NLSE.backends import get_backend, list_available_backends

if "CL" not in list_available_backends():
    pytest.skip("the passes need an OpenCL device", allow_module_level=True)

import pyopencl as cl
from NLSE.backends import fused_axis, pass_tuning
from NLSE.backends.backend import LinearStep, Segment
from NLSE.backends.opencl import OpenCLBackend, OpenCLFusedAxis
from NLSE.kernels import cl_fused_axis
from NLSE.kernels.fused_axis import LENGTHS, KerrMedium, PassShape
from NLSE.solvers import nlse as nlse_module, run as run_module
from scipy.constants import c, epsilon_0

CL = get_backend("CL")
if CL._fused_axis is None:
    pytest.skip("the passes serve GPUs alone", allow_module_level=True)

DEVICE = CL.queue.device
PLANES, PAD_SHIFTS = map(sorted, map(set, zip(*OpenCLFusedAxis.layouts, strict=True)))
N = 256  # the shortest of LENGTHS
NON_SQUARE = ((N, 2 * N), (2 * N, N))  # (NY, NX)
LINES = 4  # lines of a batch of them
STEPS = 5
DZ = 1e-4  # m
# Relative L2 error of a transform against numpy's complex128: 2.6e-7 at most over
# every shape at 1024 to 4096 points on an M3 Max.
FFT_RTOL = 1e-6
# Closed forms and paths against each other, relative L2 after STEPS steps.
# At most 3.5e-7 on an M3 Max.
STEP_RTOL = 2e-6
SMALL_GROUP = 32  # threads, the most a stand-in driver takes
LAUNCH = cl_fused_axis.OpenCLPasses._launch  # before a test stands in for it
VACUUM = np.array([[0.0, 0.0, np.inf]], np.float32)  # alpha, g, Isat
MODE = (5, 9)  # (row, column) Fourier mode of the plane wave
AMPLITUDE = 1e4  # V/m, its amplitude: 0.85 rad of Kerr phase over STEPS * DZ
N2, ALPHA, ISAT = -1.6e-9, 20.0, 1e5  # m^2/W, 1/m, W/m^2
WINDOW, WAIST = 20e-3, 2e-3  # m
POWER = 1.05  # W
WAVELENGTH = 780e-9  # m
WELL_DEPTH = 1e-4  # index change
KERR = 1e3  # rad/m per |A|^2, a hand-built segment's g
RUNS = (1, 4, 2)  # steps of each run of one cut segment
THREAD_POWERS = (0.5, 5.0)  # W, one solver a thread
THREAD_STEPS = 150
THREAD_ROUNDS = 3
SWITCH_INTERVAL = 1e-6  # s, sys.setswitchinterval: threads interleave in a launch
# A saturable Kerr medium as a chi(I) table, its nodes in W/m^2.
CHI_NODES = np.geomspace(1e-3, 1e8, 705)
RNG = np.random.default_rng(0)
SERVE = OpenCLBackend.open_segment  # before any test hands it over


def random_field(shape):
    """Return a complex64 host field of unit-variance entries."""
    values = RNG.standard_normal((2, *shape))
    return (values[0] + 1j * values[1]).astype(np.complex64)


def relative_l2(got, expected):
    """Relative L2 distance."""
    return np.linalg.norm(got - expected) / np.linalg.norm(expected)


def passes_of(shape):
    """Return a shape's passes, skipping where this device does not take them."""
    if not cl_fused_axis.fits(DEVICE, shape):
        pytest.skip(f"{shape} is past this device's limits")
    return cl_fused_axis.OpenCLPasses(CL.queue, shape)


def fixed_choice(shape, axes, device, *, potential, stepped):
    """Stand for the tuner: 8 points a thread, one column a group, the passes serve."""
    column = PassShape(shape[-2], 8, pad_shift=0) if axes == 2 else None
    line = PassShape(shape[-1], 8, stepped.lines, pad_shift=0)
    return pass_tuning.Choice(pass_tuning.Step.PASSES, line, column)


def count_opened(backend, opened, segment):
    """Open a segment in the passes, noting whether they took it."""
    stepper = SERVE(backend, segment)
    opened.append(stepper is not None)
    return stepper


@pytest.fixture
def served(monkeypatch):
    """Serve every segment without measuring, and count those the passes stepped."""
    opened = []
    counting = functools.partialmethod(count_opened, opened)
    monkeypatch.setattr(pass_tuning, "choice", fixed_choice)
    monkeypatch.setattr(OpenCLBackend, "open_segment", counting)
    monkeypatch.setattr(fused_axis, "_WARNED", set())
    return opened


@pytest.mark.parametrize("planes", PLANES)
@pytest.mark.parametrize("slots", pass_tuning.SLOTS)
@pytest.mark.parametrize("n", LENGTHS)
def test_line_pass_is_the_transform(n, slots, planes):
    """line_pass's two transforms are numpy's, the inverse unnormalized."""
    line = passes_of(PassShape(n, slots, 1, planes, PAD_SHIFTS[slots > 4]))
    x = random_field((LINES, n))
    src, out = CL.from_numpy(x), CL.allocate_field(x.shape, x.dtype)
    line.line_pass(src, out, None, KerrMedium(None, VACUUM), fwd_first=True)
    assert relative_l2(out.get(), np.fft.fft(x)) < FFT_RTOL
    line.line_pass(src, out, None, KerrMedium(None, VACUUM), inv=True)
    assert relative_l2(out.get(), n * np.fft.ifft(x)) < FFT_RTOL


@pytest.mark.parametrize("tile", OpenCLFusedAxis.tiles)
@pytest.mark.parametrize("planes", PLANES)
@pytest.mark.parametrize("n", LENGTHS)
def test_col_pass_propagates_each_column(n, planes, tile):
    """col_pass is ifft(fft(.) x rows) down each column of each grid."""
    column = passes_of(PassShape(n, 16, tile, planes))
    x = random_field((2, n, N))
    rows = np.exp(1j * RNG.uniform(0, 6, n)).astype(np.complex64)
    src, out = CL.from_numpy(x), CL.allocate_field(x.shape, x.dtype)
    column.col_pass(src, out, CL.from_numpy(rows / np.float32(n)))
    expected = np.fft.ifft(np.fft.fft(x, axis=-2) * rows[:, None], axis=-2)
    assert relative_l2(out.get(), expected) < FFT_RTOL
    assert np.array_equal(src.get(), x), "col_pass wrote its input"


def grid_solver(backend="CL", ny=N, nx=N, **changes):
    """Return a lossy saturable NLSE, its fields' parameters overridden by changes."""
    simu = NLSE(
        alpha=ALPHA,
        power=POWER,
        window=WINDOW,
        n2=N2,
        V=None,
        L=1.0,
        NX=nx,
        NY=ny,
        Isat=ISAT,
        backend=backend,
    )
    simu.delta_z = DZ
    for name, value in changes.items():
        setattr(simu, name, value)
    return simu


def beam(simu):
    """Return a tilted Gaussian on the solver's grid, complex64."""
    r_sq = simu.XX**2 + (simu.YY - WAIST / 2) ** 2
    return (np.exp(-r_sq / WAIST**2) * np.exp(1e3j * simu.XX)).astype(np.complex64)


def run(simu, field, **options):
    """Return the host field after STEPS steps."""
    options = {"plot": False, "verbose": False, **options}
    return simu.out_field(field.copy(), STEPS * DZ, **options)


def solver_case(case, backend="CL"):
    """Return a case's solver and field."""
    batch = np.array([1.0, 1.5, 2.0])
    members = batch.reshape(-1, 1, 1)
    changes, shape, copies = {}, {}, ()
    match case:
        case "a grid" | "a well":
            pass
        case "wide":
            shape = dict(zip(("ny", "nx"), NON_SQUARE[0], strict=True))
        case "tall":
            shape = dict(zip(("ny", "nx"), NON_SQUARE[1], strict=True))
        case "a batch":
            copies = (2, 3)
        case "a sweep":
            changes = {"n2": N2 * members, "alpha": ALPHA * members}
            copies = batch.shape
        case "a batch over a well":
            copies = (2, 3)
        case "a well a member":
            copies = batch.shape
        case "a medium on the grid":
            changes = {"n2": N2 * np.linspace(0.5, 1.5, N * N).reshape(N, N)}
        case _:
            raise ValueError(case)
    simu = grid_solver(backend, **shape, **changes)
    if "well" in case:
        r_sq = simu.XX**2 + simu.YY**2
        well = -WELL_DEPTH * np.exp(-r_sq / WAIST**2)
        if case == "a well a member":
            well = well * members
        simu.V = well.astype(np.float32)
    grid = beam(simu)
    scale = np.linspace(1, 2, int(np.prod(copies))).reshape(*copies, 1, 1)
    return simu, (grid * scale).astype(np.complex64) if copies else grid


CASES = ("a grid", "wide", "tall", "a batch", "a sweep", "a medium on the grid")


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize(
    "case", (*CASES, "a well", "a batch over a well", "a well a member")
)
def test_the_passes_give_vkfft_s_field(case, splitting, served, monkeypatch):
    """Each medium, batch, grid and splitting steps in the passes as on VkFFT."""
    simu, field = solver_case(case)
    native = run(simu, field, splitting=splitting)
    assert served and all(served), "the passes did not step it"
    monkeypatch.setattr(OpenCLBackend, "open_segment", decline)
    simu, _ = solver_case(case)
    assert relative_l2(native, run(simu, field, splitting=splitting)) < STEP_RTOL


def decline(backend, segment):
    """Hand every segment to VkFFT."""
    return None


@pytest.mark.parametrize("batched", [False, True], ids=["one table", "one a member"])
def test_a_chi_medium_steps_as_on_the_cpu(batched, served):
    """A chi(I) table's field and largest |A|^2 are the CPU kernel's."""
    n2 = N2 * np.array([[1.0], [1.5]]) if batched else N2
    outs, peaks = [], []
    for backend in ("CL", "CPU"):
        simu = grid_solver(backend, alpha=0.0, n2=0.0, I_sat=np.inf)
        chi = (2 * n2 * CHI_NODES + 1j * ALPHA / simu.k) / (1 + CHI_NODES / ISAT)
        simu.chi = ChiTable(
            ln_intensity_min=np.log(CHI_NODES[0]),
            ln_step=np.log(CHI_NODES[1] / CHI_NODES[0]),
            chi=chi,
            chi_zero=np.full(chi.shape[:-1], 1j * ALPHA / simu.k),
            wavelength=WAVELENGTH,
        )
        field = beam(simu)
        outs.append(run(simu, np.stack([field] * 2) if batched else field))
        peaks.append(simu.chi_max_intensity)
    assert served and all(served), "the passes did not step it"
    assert relative_l2(*outs) < STEP_RTOL
    assert peaks[0] == pytest.approx(peaks[1], rel=STEP_RTOL)


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_batch_of_lines_gives_vkfft_s_field(splitting, served, monkeypatch):
    """A 1D solver's batch steps in line_pass alone."""
    outs = []
    for path in (OpenCLBackend.open_segment, decline):
        monkeypatch.setattr(OpenCLBackend, "open_segment", path)
        simu = NLSE_1d(
            alpha=ALPHA,
            power=POWER,
            window=WINDOW,
            n2=N2,
            V=None,
            L=1.0,
            NX=N,
            Isat=ISAT,
            backend="CL",
        )
        simu.delta_z = DZ
        line = np.exp(-((simu.X / WAIST) ** 2)).astype(np.complex64)
        field = line * np.linspace(1, 2, LINES, dtype=np.float32)[:, None]
        outs.append(run(simu, field, splitting=splitting))
    assert served and all(served), "the passes did not step it"
    assert relative_l2(*outs) < STEP_RTOL


def test_a_plane_wave_turns_by_its_closed_form(served):
    """One Fourier mode turns by k n2 I z less its dispersion's phase, |A| kept."""
    simu = grid_solver(alpha=0.0, I_sat=np.inf)
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(N) / N, np.arange(N) / N, indexing="ij")
    wave = AMPLITUDE * np.exp(2j * np.pi * (ky * y + kx * x))
    out = run(simu, wave.astype(np.complex64), normalize=False)
    assert served == [True]
    k_sq = (2 * np.pi / WINDOW) ** 2 * (ky**2 + kx**2)
    intensity = 0.5 * c * epsilon_0 * AMPLITUDE**2
    turn = (simu.k * N2 * intensity - k_sq / (2 * simu.k)) * STEPS * DZ
    assert relative_l2(out, wave * np.exp(1j * turn)) < STEP_RTOL


def look(solver, A, z, i, seen):
    """A callback that only notes the step."""
    seen.append(i)


def test_callbacks_cut_the_run_and_keep_its_field(served):
    """A callback that only looks, at every step, leaves a Lie run's field."""
    simu, field = solver_case("a grid")
    seen = []
    cut = run(
        simu, field, splitting=Splitting.LIE, callback=look, callback_args=(seen,)
    )
    whole = run(solver_case("a grid")[0], field, splitting=Splitting.LIE)
    assert seen and all(served)
    assert relative_l2(cut, whole) < STEP_RTOL


@pytest.mark.parametrize("case", ["RK4", "a length outside LENGTHS", "non-local"])
def test_what_the_passes_do_not_serve_keeps_vkfft(case, served):
    """The segments the passes decline still step, on VkFFT."""
    simu = grid_solver(nx=300) if "length" in case else grid_solver()
    if case == "non-local":
        simu.nl_length = 1e-4
    method = Method.RK4 if case == "RK4" else Method.SPLIT_STEP
    out = run(simu, beam(simu), method=method)
    assert not any(served)
    assert np.isfinite(out).all()


def grid_step(cols, delta_z):
    """Return the sub-step of propagator 1/N^2 by ``cols``, by its increment.

    ``(r + u) s``, as ``NLSE._separable_factors`` gives it: ``r = rows - 1/N``,
    ``s = cols``, ``u = (1 - 1/cols)/N``, in complex128, then complex64.
    """
    n = N * cols.size
    rows, s = np.full(N, 1 / n, np.complex128), cols.astype(np.complex128)
    factors = (rows - 1 / n, s, (1 - 1 / s) / n)
    full = (factors[0][:, None] + factors[2][None, :]) * s[None, :]
    narrow = tuple(CL.from_numpy(f.astype(np.complex64)) for f in factors)
    return LinearStep(delta_z, CL.from_numpy(full.astype(np.complex64)), True, narrow)


def grid_segment(field, *, cols=None, **changes):
    """Return a lossless, unsaturated Lie Segment of STEPS steps over a grid."""
    base = Segment(
        field=field,
        n_steps=STEPS,
        delta_z=DZ,
        splitting=Splitting.LIE,
        merged=False,
        alpha_half=0.0,
        g=KERR,
        Isat=np.inf,
        V_scaled=None,
        linear=None,
        transform_axes=2,
    )
    segment = dataclasses.replace(base, **changes)
    step = grid_step(np.ones(N) if cols is None else cols, segment.delta_z)
    return dataclasses.replace(segment, linear=lambda: (step,))


def test_a_field_at_an_offset_is_read_there(served):
    """A run opened on a device field inside its buffer reads it there."""
    field = solver_case("a grid")[1]
    pair = CL.from_numpy(np.stack([np.zeros_like(field), field]))
    offset = pair[1]
    assert offset.offset
    outs = []
    for opened_on in (offset, CL.from_numpy(field)):
        segment = grid_segment(opened_on, splitting=Splitting.STRANG)
        stepper = CL.open_segment(segment)
        out = stepper.advance(opened_on, STEPS, opening=True, closing=True)
        outs.append(out.get())
    assert np.array_equal(*outs)


def test_runs_of_a_segment_match_one_run(served):
    """Runs of RUNS steps, opened and closed in turn, give one run's field."""
    field = CL.from_numpy(random_field((N, N)))
    segment = grid_segment(field, n_steps=sum(RUNS))
    one = CL.run_segment(segment).get()
    stepper = CL.open_segment(segment)
    out = stepper.advance(field, RUNS[0], opening=True, closing=False)
    out = stepper.advance(out, RUNS[1], opening=False, closing=False)
    out = stepper.advance(out, RUNS[2], opening=False, closing=True)
    assert np.array_equal(out.get(), one)


def test_a_stepper_refuses_a_second_open(served):
    """A run cannot open on a stepper whose run is open."""
    segment = grid_segment(CL.from_numpy(random_field((N, N))))
    stepper = CL.open_segment(segment)
    out = stepper.advance(segment.field, 1, opening=True, closing=False)
    with pytest.raises(ValueError, match="opened twice"):
        stepper.advance(out, 1, opening=True, closing=False)


def test_a_retargeted_stepper_matches_one_opened_on_the_new_step(served):
    """A stepper retargeted to a new step size, and back, matches each run alone."""
    field = CL.from_numpy(random_field((N, N)))
    first = grid_segment(field)
    turned = np.exp(1j * RNG.uniform(0, 2 * np.pi, N))
    second = grid_segment(field, cols=turned, delta_z=DZ / 2)
    stepper = CL.open_segment(first)
    for segment in (second, first):
        stepper.retarget(segment)
        out = stepper.advance(field, segment.n_steps, opening=True, closing=True)
        assert np.array_equal(out.get(), CL.run_segment(segment).get())


def propagate_at(power):
    """Return the host field a solver of ``power`` gives after THREAD_STEPS steps."""
    simu = grid_solver(power=power)
    # normalize=False leaves the power unused: it sets the amplitude here.
    field = (AMPLITUDE * np.sqrt(power) * beam(simu)).astype(np.complex64)
    return simu.out_field(
        field, THREAD_STEPS * DZ, plot=False, verbose=False, normalize=False
    )


@pytest.fixture
def fast_switching():
    """Switch threads every SWITCH_INTERVAL, then as before."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_INTERVAL)
    yield
    sys.setswitchinterval(before)


def test_two_threads_each_get_their_own_field(served, fast_switching):
    """Two solvers stepping at once share the kernels, not their arguments."""
    alone = [propagate_at(power) for power in THREAD_POWERS]
    with ThreadPoolExecutor(len(THREAD_POWERS)) as pool:
        for _ in range(THREAD_ROUNDS):
            together = list(pool.map(propagate_at, THREAD_POWERS))
            assert all(map(np.array_equal, together, alone))
    assert served and all(served), "the passes did not step it"


def test_a_failed_pass_warns_once_and_vkfft_steps(served, monkeypatch):
    """A build that fails hands the run to VkFFT, after one warning a process."""
    device = OpenCLFusedAxis(CL)
    monkeypatch.setattr(CL, "_fused_axis", device)
    monkeypatch.setattr(cl_fused_axis.OpenCLPasses, "_build", refuse_build)
    simu, field = solver_case("a grid")
    with pytest.warns(UserWarning, match="fused-axis passes failed"):
        out = run(simu, field)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(solver_case("a grid")[0], field)
    monkeypatch.undo()
    monkeypatch.setattr(OpenCLBackend, "open_segment", decline)
    assert relative_l2(out, run(solver_case("a grid")[0], field)) < STEP_RTOL


def refuse_build(passes, name, defines):
    """Stand for a driver that refuses the source."""
    raise cl.RuntimeError("refused")


def refuse_choice(shape, axes, device, *, potential, stepped):
    """Stand for a tuner whose every launch failed."""
    raise cl.RuntimeError("refused")


@pytest.mark.parametrize(
    ("target", "name", "stand_in", "caller"),
    [
        (pass_tuning, "choice", refuse_choice, nlse_module),
        (cl_fused_axis.OpenCLPasses, "_build", refuse_build, run_module),
    ],
    ids=["at the open", "in a run"],
)
def test_a_failure_s_warning_points_at_the_solver(
    target, name, stand_in, caller, monkeypatch
):
    """The warning names the solver's line that called, not the backend's."""
    monkeypatch.setattr(CL, "_fused_axis", OpenCLFusedAxis(CL))
    monkeypatch.setattr(pass_tuning, "choice", fixed_choice)
    monkeypatch.setattr(target, name, stand_in)
    monkeypatch.setattr(fused_axis, "_WARNED", set())
    simu, field = solver_case("a grid")
    with pytest.warns(UserWarning, match="fused-axis passes failed") as record:
        run(simu, field)
    assert Path(record[0].filename) == Path(caller.__file__)
