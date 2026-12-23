"""The step in passes of one axis each, on CUPY and OpenCL.

Against closed forms, and the field each backend's own transforms step.
"""

import functools
from unittest import mock

import numpy as np
import pytest
from helpers import (
    PHYSICS,
    WAIST,
    WINDOW,
    as_numpy,
    fixed_choice,
    full_terms,
    gaussian_beam,
    make,
    noted_kernel,
)
from NLSE import (
    CNLSE,
    NLSE,
    ChiTable,
    Method,
    NLSE_3d,
    Splitting,
    adapt_delta_z,
    progress,
)
from NLSE.backends import (
    fused_axis,
    get_backend,
    list_available_backends,
    pass_tuning,
)
from NLSE.kernels import fused_axis as fused_kernels
from NLSE.kernels.fused_axis import (
    VOLUME_LENGTHS,
    KerrMedium,
    PairMedium,
    PassShape,
    Smoothing,
    smoothed_extent,
)
from scipy.constants import c, epsilon_0
from scipy.special import lambertw

BACKENDS = [
    name
    for name in ("CUPY", "CL")
    if name in list_available_backends() and get_backend(name)._fused_axis is not None
]
if not BACKENDS:
    pytest.skip("the passes need a GPU", allow_module_level=True)

# Passes that fail hand the run to the library, whose field is right.
pytestmark = pytest.mark.filterwarnings("error:The fused-axis")

N = 256  # the shortest side of a grid the passes take
SLOTS, TILE = 8, 2  # points a thread, columns a group: any device takes them
# (slots, tile) of the passes alone, every slot count the tuner tries
SHAPES = ((8, 1), (8, 4), (16, 2), (4, 2), (2, 2))
STEPS = 5  # an odd one: both axes end a run of Lie steps over the tests
DZ = 1e-4  # m
QUIET = {"plot": False, "verbose": False}
# Relative L2 of one pass against numpy's complex128: up to 5.5e-7 measured
# on an RTX 3050, CUDA and OpenCL.
PASS_RTOL = 1e-6
# Of a run against its closed form, or the backend's own transforms:
# up to 8.8e-7 measured on the same.
RUN_RTOL = 2e-6
# Of the largest intensity a chi's table is read at: a Yoshida step's negative middle
# sub-step gains, which the library reads inside a join the passes take at once: 3.0e-4.
PEAK_RTOL = 1e-3
MODE = (5, 9)  # (row, column) Fourier mode of the plane waves
AMPLITUDE = 1e4  # V/m, the plane waves': 0.85 rad of Kerr phase over STEPS * DZ
LOSS = 400.0  # 1/m, the saturable one's: |A|^2 falls by a tenth over STEPS * DZ
NARROW = WAIST / 8  # m, a beam that diffracts over FAR
FAR = 0.2  # m, 0.8 Rayleigh lengths of it
SHORT = FAR / 2  # m, a batch's whose members diffract up to twice as much
MEMBERS = np.array([1.0, 1.5, 2.0]).reshape(-1, 1, 1)  # a sweep's factors
WELL_DEPTH = 1e-4  # index change
CHI_NODES = np.geomspace(1e-3, 1e8, 705)  # W/m^2
CHI_SATURATION = 1e5  # W/m^2, the intensity that halves a chi table's chi
TILT = 1e3  # rad/m, the transverse wavenumber of case_of's beam
OPERATOR_FACTOR = 2.0  # of the propagator the callback doubled assigns
HALVED_DZ = DZ / 2  # m, the step the callback halved asks for
CASES = (
    "a grid",
    "lossless",
    "wide",
    "tall",
    "a batch",
    "a sweep",
    "a well",
    "a well a member",
    "a medium on the grid",
    "a medium on the grid a member",
    "a chi table",
    "a chi table a member",
)
KERR_CASES = tuple(case for case in CASES if "chi" not in case)
SMOOTHED = 60e-6  # m, the non-local response's length: 5 points of the grid
RIPPLE = 0.6  # of the mean, the modulation of the intensity the passes smooth
PAIR_MODE = (-3, 4)  # a pair's second component's
PAIR_AMPLITUDE = 0.6 * AMPLITUDE  # V/m, its plane wave's
PAIR_SMOOTHED = 2 * SMOOTHED  # m, a pair's: at SMOOTHED it changes some fields by 2e-4
# Of n2: a pair's cross indices, unlike each other so that one read as the other shows.
CROSS, CROSS_BACK = 0.7, 0.3
RABI = 2e3  # rad/m, a pair's Rabi frequency: 0.2 rad a step
STEPPERS = (fused_axis.OneAxisStepper, fused_axis.Rk4Stepper)
RK4 = {"method": Method.RK4}
VOLUME = (64, 128, 256)  # points along y, x and t: no two axes alike
PIXEL = WAIST / 128  # m, across the beam
DURATION = 1e-12  # s, the time window
D0 = 1e-26  # s^2/m, 0.3 rad a step at the time axis's highest frequency
PULSE_PIXELS = 6  # points in the 1/e radius of the closed form's pulse
RAYLEIGH_LENGTHS = 0.7  # the closed form's distance, along y, x and t alike
SKEW = 1e-15  # s, a volume's cross term K_x Omega in rad/m for K_x in 1/m
VOLUME_CASES = (
    "a volume",
    "lossless",
    "a batch",
    "a sweep",
    "a well",
    "a well a member",
    "a medium on the grid",
)


def relative_l2(got, expected):
    """Relative L2 distance."""
    return np.linalg.norm(got - expected) / np.linalg.norm(expected)


def built(device, shape):
    """Return a shape's passes on a device, None past its limits."""
    return device.built(shape) if device.fits(shape) else None


def one_axis_choice(slots, tile):
    """Return a tuner of the one-axis passes in a shape, wherever they can serve."""
    axes = pass_tuning.Step.AXES
    return functools.partial(fixed_choice, step=axes, slots=slots, tile=tile)


def counted_run(stepper, field, n_steps, opening, closing, *, runs, run):
    """Take a run of the one-axis passes, noting its steps."""
    runs.append(n_steps)
    run(stepper, field, n_steps, opening, closing)


@pytest.fixture(params=BACKENDS)
def backend(request):
    """Return the name of each backend that has the passes."""
    return request.param


@pytest.fixture
def runs(backend, monkeypatch):
    """Step grids in the one-axis passes, unmeasured; list the steps of their runs."""
    taken = []
    monkeypatch.setattr(pass_tuning, "choice", one_axis_choice(SLOTS, TILE))
    # a run without callbacks takes its steps at once, not a first one timed
    monkeypatch.setattr(progress, "FIRST_RUN_STEPS", 2 * STEPS)
    for stepper in STEPPERS:
        counting = functools.partialmethod(counted_run, runs=taken, run=stepper._run)
        monkeypatch.setattr(stepper, "_run", counting)
    return taken


def solver(backend, **changes):
    """Return an NLSE on N by N points unless changed, in steps of DZ."""
    nl_length = changes.pop("nl_length", 0.0)
    simu = make(NLSE, backend, N, **changes)
    simu.nl_length = nl_length
    simu.delta_z = DZ
    return simu


def plane_wave(simu):
    """Return a plane wave of AMPLITUDE in MODE, complex128, and its k_perp^2."""
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(simu.NY), np.arange(simu.NX), indexing="ij")
    turns = ky * y / simu.NY + kx * x / simu.NX
    k_sq = (2 * np.pi / WINDOW) ** 2 * (ky**2 + kx**2)
    return AMPLITUDE * np.exp(2j * np.pi * turns), k_sq


def stepped(simu, field, z=STEPS * DZ, **options):
    """Return the host field a solver gives at z, in steps of its delta_z."""
    field = field.astype(np.complex64)
    return as_numpy(
        simu, simu.out_field(field, z, **{**QUIET, "delta_z": simu.delta_z, **options})
    )


def case_of(case, backend, nl_length=0.0):
    """Return a case's solver and field, a tilted beam off the centre."""
    members = MEMBERS if "a member" in case or case == "a sweep" else None
    factor = 1.0 if members is None else members
    changes = {}
    match case:
        case "a grid" | "a batch" | "a well" | "a well a member":
            pass
        case "unsaturated":
            changes = {"Isat": np.inf}
        case "lossless":
            changes = {"alpha": 0.0, "Isat": np.inf}
        case "wide":
            changes = {"NX": 4 * N}
        case "tall":
            changes = {"NY": 4 * N}
        case "a sweep":
            changes = {"n2": PHYSICS["n2"] * factor, "alpha": PHYSICS["alpha"] * factor}
        case (
            "a medium on the grid"
            | "a medium on the grid a member"
            | "a lossless medium on the grid"
        ):
            ramp = np.linspace(0.5, 1.5, N * N).reshape(N, N)
            changes = {"n2": PHYSICS["n2"] * ramp * factor}
            if "lossless" in case:
                changes["alpha"] = 0.0
        case "a chi table" | "a chi table a member":
            changes = {"alpha": 0.0, "n2": 0.0, "Isat": np.inf}
        case _:
            raise ValueError(case)
    simu = solver(backend, nl_length=nl_length, **changes)
    if "well" in case:
        well = np.exp(-(simu.XX**2 + 2 * simu.YY**2) / WAIST**2)
        simu.V = (-WELL_DEPTH * well * factor).astype(np.float32)
    if "chi" in case:
        n2 = PHYSICS["n2"] * (1.0 if members is None else members[:, 0])
        loss = 1j * PHYSICS["alpha"] / simu.k
        chi = (2 * n2 * CHI_NODES + loss) / (1 + CHI_NODES / CHI_SATURATION)
        zero = np.full(chi.shape[:-1], loss)
        spacing = np.log(CHI_NODES[1] / CHI_NODES[0])
        simu.chi = ChiTable(np.log(CHI_NODES[0]), spacing, chi, zero)
    r_sq = simu.XX**2 + (simu.YY - WAIST / 2) ** 2
    beam = np.exp(-r_sq / WAIST**2 + 1j * TILT * simu.XX)
    if case == "a batch":
        beam = beam * np.linspace(1, 2, 6).reshape(2, 3, 1, 1)
    elif members is not None:
        beam = np.stack([beam] * len(MEMBERS))
    return simu, beam


@pytest.mark.parametrize(("slots", "tile"), SHAPES)
@pytest.mark.parametrize("n", VOLUME_LENGTHS)
@pytest.mark.parametrize("column", [False, True], ids=["lines", "columns"])
def test_a_pass_is_a_step_of_one_axis(n, slots, tile, column, backend):
    """A pass adds each increment's convolution, along its axis alone, in place."""
    rng = np.random.default_rng(0)
    xp = get_backend(backend)
    passes = built(xp._fused_axis, PassShape(n, slots, tile, pad_shift=0))
    if passes is None:
        pytest.skip("past this device's limits")
    grid = (2, n, N) if column else (2, N, n)
    field = (
        rng.standard_normal((*grid, 2)).astype(np.float32).view(np.complex64)[..., 0]
    )
    # one row a grid, of each increment
    turns = np.exp(1j * rng.uniform(0, 6, (2, 2, n))) - 1
    before, after = (turns / n).astype(np.complex64)
    device_field = xp.from_numpy(field)
    medium = KerrMedium(None, np.float32([[0.0, 0.0, np.inf]]))
    passes.axis_pass(
        device_field,
        device_field,
        medium,
        column=column,
        before=xp.from_numpy(before.ravel()),
        dz=DZ,
        after=xp.from_numpy(after.ravel()),
    )
    axis = 1 if column else 2
    filters = np.prod(1 + turns, axis=0)
    spread = filters[:, :, None] if column else filters[:, None, :]
    expected = np.fft.ifft(np.fft.fft(field, axis=axis) * spread, axis=axis)
    assert relative_l2(xp.to_numpy(device_field), expected) < PASS_RTOL


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_plane_wave_turns_by_its_closed_form(splitting, backend, runs):
    """One Fourier mode turns by k n2 I z less its diffraction's phase, |A| kept."""
    simu = solver(backend, alpha=0.0, Isat=np.inf, NX=2 * N)
    wave, k_sq = plane_wave(simu)
    out = stepped(simu, wave, normalize=False, splitting=splitting)
    assert runs == [STEPS]
    intensity = 0.5 * c * epsilon_0 * AMPLITUDE**2
    turn = (simu.k * simu.n2 * intensity - k_sq / (2 * simu.k)) * STEPS * DZ
    assert relative_l2(out, wave * np.exp(1j * turn)) < RUN_RTOL


@pytest.mark.parametrize("grid", [(N, N), (N, 2 * N), (2 * N, N)])
def test_a_beam_diffracts_by_its_closed_form(grid, backend, runs):
    """A Gaussian alone in vacuum spreads as the paraxial beam."""
    ny, nx = grid
    simu = solver(backend, alpha=0.0, n2=0.0, NY=ny, NX=nx)
    simu.delta_z = FAR / STEPS  # the solver takes a shorter one, as exact in vacuum
    beam = functools.partial(
        gaussian_beam, simu.XX**2 + simu.YY**2, NARROW, simu.k, dims=2
    )
    out = stepped(simu, beam(z=0.0), FAR, normalize=False)
    assert runs
    assert relative_l2(out, beam(z=FAR)) < RUN_RTOL


def test_a_saturable_loss_follows_beer_s_law(backend, runs):
    """A plane wave's ln(s) + s falls by alpha z, s = I / Isat."""
    simu = solver(backend, alpha=LOSS, n2=0.0)
    wave, _ = plane_wave(simu)
    out = stepped(simu, wave, normalize=False)
    assert runs
    s = 0.5 * c * epsilon_0 * AMPLITUDE**2 / simu.I_sat
    left = lambertw(s * np.exp(s - LOSS * STEPS * DZ)).real
    expected = np.full_like(np.abs(wave), AMPLITUDE * np.sqrt(left / s))
    assert relative_l2(np.abs(out), expected) < RUN_RTOL


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("case", CASES)
def test_the_passes_give_the_library_s_field(
    case, splitting, backend, runs, monkeypatch
):
    """Each medium, batch, grid and splitting steps as on the vendor's transforms."""
    simu, field = case_of(case, backend)
    out = stepped(simu, field, splitting=splitting)
    assert runs == [STEPS], "the passes did not step it"
    library, _ = case_of(case, backend)
    monkeypatch.setattr(type(library._backend), "open_segment", decline)
    assert relative_l2(out, stepped(library, field, splitting=splitting)) < RUN_RTOL
    if "chi" in case:
        peaks = (simu.chi_max_intensity, library.chi_max_intensity)
        assert peaks[0] == pytest.approx(peaks[1], rel=PEAK_RTOL)


def decline(backend, segment):
    """Hand every segment to the backend's own transforms."""
    return None


def look(solver, A, z, i):
    """A callback that only looks."""


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_callback_every_step_keeps_the_field(splitting, backend, runs):
    """Runs of one step, each in real space at its ends, give one run's field."""
    outs = []
    for options in ({}, {"callback": look}):
        simu, field = case_of("a well", backend)
        outs.append(stepped(simu, field, splitting=splitting, **options))
    assert runs == [STEPS] + [1] * STEPS
    assert relative_l2(*outs) < RUN_RTOL


def test_a_cut_last_step_ends_on_its_length(backend, runs, monkeypatch):
    """A length of no whole number of steps ends as on the vendor's transforms."""
    z = (STEPS + 0.5) * DZ
    simu, field = case_of("a grid", backend)
    out = stepped(simu, field, z)
    assert runs == [STEPS]  # the cut one on the solver's own step
    library, _ = case_of("a grid", backend)
    monkeypatch.setattr(type(library._backend), "open_segment", decline)
    assert relative_l2(out, stepped(library, field, z)) < RUN_RTOL


def test_the_input_is_only_read(backend, runs):
    """A device field handed over keeps its values."""
    simu, field = case_of("a grid", backend)
    given = simu._backend.from_numpy(field.astype(np.complex64))
    before = as_numpy(simu, given).copy()
    simu.out_field(given, STEPS * DZ, delta_z=DZ, **QUIET)
    assert runs == [STEPS]
    assert np.array_equal(as_numpy(simu, given), before)


class PerMember(NLSE):
    """An NLSE whose dispersion is one factor a member of a batch, in ``factors``."""

    factors = MEMBERS

    def _compute_propagator_rk4(self):
        return super()._compute_propagator_rk4() * self.factors


@pytest.mark.parametrize(
    ("factors", "batch", "served"),
    [
        (MEMBERS, (3,), True),
        (MEMBERS, (2, 3), True),
        (MEMBERS[:, None], (3, 2), False),
    ],
    ids=["one a member", "one an inner member", "one an outer member"],
)
def test_each_member_takes_its_own_propagator(
    factors, batch, served, backend, runs, monkeypatch
):
    """A (*, ny, nx) propagator steps each member by its own, or is handed back."""
    monkeypatch.setattr(PerMember, "factors", factors)
    each = np.broadcast_to(factors, (*batch, 1, 1)).reshape(-1)
    simu = make(PerMember, backend, N, alpha=0.0, n2=0.0, Isat=np.inf)
    simu.delta_z = SHORT / STEPS
    beam = functools.partial(
        gaussian_beam, simu.XX**2 + simu.YY**2, NARROW, simu.k, dims=2
    )
    field = np.broadcast_to(beam(z=0.0), (*batch, N, N))
    out = stepped(simu, field, SHORT, normalize=False)
    assert bool(runs) == served
    # a dispersion m times larger is a distance m times longer
    expected = np.reshape([beam(z=m * SHORT) for m in each], out.shape)
    assert relative_l2(out, expected) < RUN_RTOL


def doubled(simu, A, z, i):
    """A callback that assigns another operator after the first step."""
    if i == 0:
        simu.propagator = OPERATOR_FACTOR * simu.propagator


def test_a_propagator_of_the_user_s_opens_no_one_axis_pass(backend, runs):
    """It has no increment an axis: another kind of step, which others take."""
    simu, field = case_of("a grid", backend)
    out = stepped(simu, field, callback=doubled)
    assert runs == [1]
    assert np.isfinite(out).all()


@pytest.mark.parametrize(("slots", "tile"), SHAPES)
@pytest.mark.parametrize("n", VOLUME_LENGTHS)
@pytest.mark.parametrize("column", [False, True], ids=["lines", "columns"])
def test_a_medium_reads_the_smoothed_intensity(n, slots, tile, column, backend):
    """A ripple of wavenumber q turns the phase by 1 / (1 + (l q)^2) of its own."""
    xp = get_backend(backend)
    # the transform along the pass's axis is n long, the smoothing's N
    along = built(xp._fused_axis, PassShape(n, slots, tile, pad_shift=0))
    across = built(xp._fused_axis, PassShape(N, SLOTS, tile, pad_shift=0))
    if along is None or across is None:
        pytest.skip("past this device's limits")
    ny, nx = (n, N) if column else (N, n)
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(ny) / ny, np.arange(nx) / nx, indexing="ij")
    ripple = RIPPLE * np.cos(2 * np.pi * (ky * y + kx * x))
    phases = np.array([1.0, 2.0]).reshape(-1, 1, 1)  # two members, by their intensity
    intensity = phases * (1 + ripple)
    # (l K)^2 of each axis, the response of the mode 1 / (1 + (ky^2 + kx^2) / 100)
    squares = [(np.fft.fftfreq(m, 1 / m) / 10) ** 2 for m in (ny, nx)]
    columns, lines = (xp.from_numpy(s.astype(np.float32)) for s in squares)
    half = nx // 2 + tile
    room = 2 * max(ny * half, (ny // 2 + 1) * nx)
    S = xp._fused_axis.empty((room,))
    smoothing = Smoothing(S, half, lines, columns)
    field = xp.from_numpy(np.sqrt(intensity).astype(np.complex64))
    medium = KerrMedium(None, np.float32([[0.0, 1.0, np.inf]]))
    along.intensity_pass(field, field, smoothing, column=column)
    across.smooth_pass(field, smoothing, column=not column)
    along.nonlocal_pass(field, field, medium, smoothing, column=column, dz=1.0)
    smoothed = phases * (1 + ripple / (1 + (ky**2 + kx**2) / 100))
    expected = np.sqrt(intensity) * np.exp(1j * smoothed)
    assert relative_l2(xp.to_numpy(field), expected) < PASS_RTOL


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize(
    "case", ("unsaturated", "a lossless medium on the grid", *KERR_CASES)
)
def test_a_non_local_medium_gives_the_library_s_field(
    case, splitting, backend, runs, monkeypatch
):
    """Each medium, batch, grid and splitting smooths as the vendor's transforms do."""
    simu, field = case_of(case, backend, SMOOTHED)
    out = stepped(simu, field, splitting=splitting)
    assert runs == [STEPS], "the passes did not step it"
    library, _ = case_of(case, backend, SMOOTHED)
    monkeypatch.setattr(type(library._backend), "open_segment", decline)
    expected = stepped(library, field, splitting=splitting)
    assert relative_l2(out, expected) < RUN_RTOL
    local, _ = case_of(case, backend)
    assert relative_l2(stepped(local, field, splitting=splitting), expected) > (
        100 * RUN_RTOL
    )


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_non_local_run_cut_by_callbacks_keeps_the_field(splitting, backend, runs):
    """Runs of one step, and a last step cut short, give the field of one run."""
    z = (STEPS + 0.5) * DZ
    outs = []
    for options in ({}, {"callback": look}):
        simu, field = case_of("a well", backend, SMOOTHED)
        outs.append(stepped(simu, field, z, splitting=splitting, **options))
    assert len(runs) > STEPS
    assert relative_l2(*outs) < RUN_RTOL


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("nl_length", [0.0, SMOOTHED], ids=["local", "non-local"])
@pytest.mark.parametrize("splitting", list(Splitting))
def test_a_run_cut_by_its_pacer_keeps_every_bit(
    splitting, nl_length, backend, runs, monkeypatch
):
    """Runs of the pacer's floor give the bits of one run."""
    simu, field = case_of("a well", backend, nl_length)
    whole = stepped(simu, field, splitting=splitting)
    assert runs == [STEPS]
    runs.clear()
    monkeypatch.setattr(progress, "FIRST_RUN_STEPS", progress.STEPS_MULTIPLE)
    monkeypatch.setattr(simu._backend, "run_seconds", 0.0)
    cut = stepped(simu, field, splitting=splitting)
    assert runs == [2, 2, 1]
    np.testing.assert_array_equal(cut, whole)


def widened(simu, A, z, i):
    """A callback that doubles nl_length and halves the potential after step 0."""
    if i == 0:
        simu.nl_length = 2 * simu.nl_length
        simu.set_medium(simu.V / 2)


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_callback_s_new_length_reaches_the_passes(
    splitting, backend, runs, monkeypatch
):
    """A length and a potential set mid-run are the next step's, as the library's."""
    simu, field = case_of("a well", backend, SMOOTHED)
    out = stepped(simu, field, splitting=splitting, callback=widened)
    assert runs == [1] * STEPS
    library, _ = case_of("a well", backend, SMOOTHED)
    with monkeypatch.context() as patched:
        patched.setattr(type(library._backend), "open_segment", decline)
        expected = stepped(library, field, splitting=splitting, callback=widened)
    assert relative_l2(out, expected) < RUN_RTOL
    kept, _ = case_of("a well", backend, SMOOTHED)
    assert relative_l2(out, stepped(kept, field, splitting=splitting)) > 1e-3


@pytest.mark.parametrize(("slots", "tile"), SHAPES)
@pytest.mark.parametrize("n", VOLUME_LENGTHS)
@pytest.mark.parametrize("column", [False, True], ids=["lines", "columns"])
def test_a_pair_reads_both_smoothed_intensities(n, slots, tile, column, backend):
    """Each component turns by both ripples, each damped at its own wavenumber."""
    xp = get_backend(backend)
    along = built(xp._fused_axis, PassShape(n, slots, tile, pad_shift=0))
    across = built(xp._fused_axis, PassShape(N, SLOTS, tile, pad_shift=0))
    if along is None or across is None:
        pytest.skip("past this device's limits")
    ny, nx = (n, N) if column else (N, n)
    y, x = np.meshgrid(np.arange(ny) / ny, np.arange(nx) / nx, indexing="ij")
    means = np.array([[1.0, 2.0], [1.5, 0.5]])  # of two pairs' two components
    intensity, smoothed = np.empty((2, 2, 2, ny, nx))
    for component, (ky, kx) in enumerate((MODE, PAIR_MODE)):
        ripple = RIPPLE * np.cos(2 * np.pi * (ky * y + kx * x))
        damped = ripple / (1 + (ky**2 + kx**2) / 100)
        for pair, mean in enumerate(means[:, component]):
            intensity[pair, component] = mean * (1 + ripple)
            smoothed[pair, component] = mean * (1 + damped)
    squares = [(np.fft.fftfreq(m, 1 / m) / 10) ** 2 for m in (ny, nx)]
    columns, lines = (xp.from_numpy(s.astype(np.float32)) for s in squares)
    half, room = smoothed_extent(intensity.shape, tile, pair=True)
    S = xp._fused_axis.empty((room,))
    smoothing = Smoothing(S, half, lines, columns, pair=True)
    g11, g12, g21, g22 = turns = np.array(
        [[0.5, 0.4], [0.2, 0.1], [0.3, 0.6], [0.7, 0.8]]
    )
    rows = np.zeros((2, 8), np.float32)
    rows[:, 2:6], rows[:, 6:] = turns.T, np.inf
    medium = PairMedium(None, None, xp.from_numpy(rows))
    field = xp.from_numpy(np.sqrt(intensity).astype(np.complex64))
    along.pair_intensity_pass(field, field, smoothing, column=column)
    across.smooth_pass(field, smoothing, column=not column)
    along.pair_nonlocal_pass(field, field, medium, smoothing, column=column, dz=1.0)
    first, second = smoothed[:, 0], smoothed[:, 1]
    phases = np.stack(
        [
            g11[:, None, None] * first + g12[:, None, None] * second,
            g21[:, None, None] * first + g22[:, None, None] * second,
        ],
        axis=1,
    )
    expected = np.sqrt(intensity) * np.exp(1j * phases)
    assert relative_l2(xp.to_numpy(field), expected) < PASS_RTOL


def pair_of(case, backend, nl_length=PAIR_SMOOTHED):
    """Return a case's CNLSE, no two constants alike, and its field."""
    sweep = case in ("a sweep", "a sweep of wells")
    members = MEMBERS[:, None] if sweep else 1.0
    n2 = PHYSICS["n2"]
    changes = {
        "no loss": {"alpha": 0.0, "Isat": np.inf},
        "unlike losses": {"Isat": np.inf},
        "Rabi": {"omega": RABI},
        "wide": {"NX": 4 * N},
        "tall": {"NY": 4 * N, "omega": RABI},
        "a batch": {"omega": RABI},
        "a sweep": {
            "n2": n2 * members,
            "alpha": PHYSICS["alpha"] * members,
            "omega": RABI * members,
        },
        # I_sat2 is made from Isat, so it takes the same factors
        "a sweep of wells": {"Isat": PHYSICS["Isat"] * members},
    }.get(case, {})
    simu = make(CNLSE, backend, N, symmetric=False, n12=CROSS * n2, **changes)
    simu.n21 = CROSS_BACK * n2
    simu.delta_z, simu.nl_length = DZ, nl_length
    well = np.exp(-(simu.XX**2 + 2 * simu.YY**2) / WAIST**2)
    match case:
        case "wells":
            simu.V = (-WELL_DEPTH * well).astype(np.float32)
            simu.V2 = -simu.V / 2
        case "a sweep of wells":
            simu.V = (-WELL_DEPTH * well * MEMBERS).astype(np.float32)
            simu.V2 = -simu.V[::-1] / 2
        case "the second's well":
            simu.V2 = (-WELL_DEPTH * well).astype(np.float32)
    r_sq = simu.XX**2 + (simu.YY - WAIST / 2) ** 2
    beam = np.exp(-r_sq / WAIST**2)
    field = np.stack([beam * np.exp(1j * TILT * simu.XX), beam**2])
    if case == "a batch":
        field = field * np.linspace(1, 2, 6).reshape(2, 3, 1, 1, 1)
    elif sweep:
        field = np.stack([field] * len(MEMBERS))
    return simu, field


PAIR_CASES = (
    "no loss",
    "saturable loss",
    "unlike losses",
    "Rabi",
    "wells",
    "wide",
    "tall",
    "a batch",
    "a sweep",
    "a sweep of wells",
    "the second's well",
)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("case", PAIR_CASES)
def test_a_non_local_pair_gives_the_library_s_field(
    case, splitting, backend, runs, monkeypatch
):
    """Where a join takes two N, the second reads the intensities the first left."""
    simu, field = pair_of(case, backend)
    out = stepped(simu, field, splitting=splitting)
    assert runs == [STEPS], "the passes did not step it"
    local, _ = pair_of(case, backend, nl_length=0.0)
    library, _ = pair_of(case, backend)
    monkeypatch.setattr(type(library._backend), "open_segment", decline)
    expected = stepped(library, field, splitting=splitting)
    assert relative_l2(out, expected) < RUN_RTOL
    unsmoothed = stepped(local, field, splitting=splitting)
    assert relative_l2(unsmoothed, expected) > 100 * RUN_RTOL


def counted_kernel(passes, name, *, kernel, launched, **defines):
    """Return the passes' kernel, noting its name."""
    launched.append(name)
    return kernel(passes, name, **defines)


@pytest.mark.parametrize(
    ("case", "launches"), [("saturable loss", 2 * STEPS), ("no loss", STEPS + 1)]
)
def test_a_non_local_pair_merges_two_n_only_where_the_loss_does_not_saturate(
    case, launches, backend, runs, monkeypatch
):
    """A Strang join takes one N of both halves, or two where their loss saturates."""
    launched = []
    counted = functools.partialmethod(
        counted_kernel,
        kernel=fused_kernels.FusedAxisPasses._kernel,
        launched=launched,
    )
    monkeypatch.setattr(fused_kernels.FusedAxisPasses, "_kernel", counted)
    simu, field = pair_of(case, backend)
    stepped(simu, field, splitting=Splitting.STRANG)
    assert runs == [STEPS], "the passes did not step it"
    assert sum(name.startswith("pair_nonlocal") for name in launched) == launches


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_non_local_pair_of_plane_waves_turns_by_its_closed_form(
    splitting, backend, runs
):
    """Each decays by its own alpha, and turns by both intensities, in W/m^2."""
    simu, _ = pair_of("unlike losses", backend)
    y, x = np.meshgrid(np.arange(N) / N, np.arange(N) / N, indexing="ij")
    z = STEPS * DZ
    waves = []
    for amplitude, (ky, kx) in zip((AMPLITUDE, PAIR_AMPLITUDE), (MODE, PAIR_MODE)):
        waves.append(amplitude * np.exp(2j * np.pi * (ky * y + kx * x)))
    field = np.stack(waves)
    alphas = (simu.alpha, simu.alpha2)
    # each intensity integrated over z, which its loss shortens
    lit = [
        epsilon_0 * c / 2 * amplitude**2 * -np.expm1(-alpha * z) / alpha
        for amplitude, alpha in zip((AMPLITUDE, PAIR_AMPLITUDE), alphas)
    ]
    kerr = (
        simu.k * (simu.n2 * lit[0] + simu.n12 * lit[1]),
        simu.k2 * (simu.n21 * lit[0] + simu.n22 * lit[1]),
    )
    k_perp = 2 * np.pi / WINDOW
    expected = np.stack(
        [
            wave
            * np.exp(-alpha * z / 2)
            * np.exp(1j * (phase - (k_perp**2) * (ky**2 + kx**2) * z / (2 * k)))
            for wave, alpha, phase, k, (ky, kx) in zip(
                waves, alphas, kerr, (simu.k, simu.k2), (MODE, PAIR_MODE)
            )
        ]
    )
    out = stepped(simu, field, z, splitting=splitting, normalize=False)
    assert runs == [STEPS], "the passes did not step it"
    assert relative_l2(out, expected) < RUN_RTOL


@pytest.mark.parametrize("case", ["wells", "Rabi"])
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_non_local_pair_s_run_cut_by_callbacks_keeps_the_field(
    splitting, case, backend, runs
):
    """Runs of one step, and a last step cut short, give the field of one run."""
    z = (STEPS + 0.5) * DZ
    outs = []
    for options in ({}, {"callback": look}):
        simu, field = pair_of(case, backend)
        outs.append(stepped(simu, field, z, splitting=splitting, **options))
    assert len(runs) > STEPS
    assert relative_l2(*outs) < RUN_RTOL


def test_a_callback_s_new_length_reaches_a_pair_s_passes(backend, runs, monkeypatch):
    """A length and a potential set mid-run are the next step's, as the library's."""
    simu, field = pair_of("wells", backend)
    out = stepped(simu, field, callback=widened)
    assert runs == [1] * STEPS
    library, _ = pair_of("wells", backend)
    with monkeypatch.context() as patched:
        patched.setattr(type(library._backend), "open_segment", decline)
        expected = stepped(library, field, callback=widened)
    assert relative_l2(out, expected) < RUN_RTOL
    kept, _ = pair_of("wells", backend)
    assert relative_l2(out, stepped(kept, field)) > 1e-3


class Gaussian(NLSE):
    """A medium of a Gaussian response."""

    def _transverse_k_squared(self):
        return np.expm1(super()._transverse_k_squared() * SMOOTHED**2) / SMOOTHED**2


def test_a_response_of_its_own_keeps_the_library_s_step(backend, runs):
    """A response not in terms per axis is stepped by the library's transforms."""
    simu = make(Gaussian, backend, N)
    simu.delta_z, simu.nl_length = DZ, SMOOTHED
    _, field = case_of("a grid", backend)
    assert np.isfinite(stepped(simu, field)).all()
    assert runs == []


def by_the_library(case, backend, monkeypatch, z=STEPS * DZ, **options):
    """Return the field a case's RK4 run gives on the backend's own transforms."""
    simu, field = case_of(case, backend)
    monkeypatch.setattr(type(simu._backend), "open_segment", decline)
    return stepped(simu, field, z, **RK4, **options)


@pytest.mark.parametrize("case", ("unsaturated", *KERR_CASES))
def test_rk4_gives_the_library_s_field(case, backend, runs, monkeypatch):
    """Each medium, batch and grid takes the stages the vendor's transforms take."""
    simu, field = case_of(case, backend)
    out = stepped(simu, field, **RK4)
    assert runs == [STEPS], "the passes did not step it"
    assert relative_l2(out, by_the_library(case, backend, monkeypatch)) < RUN_RTOL


@pytest.mark.parametrize(("slots", "tile"), SHAPES)
@pytest.mark.parametrize("case", ["wide", "tall"])
def test_rk4_steps_in_every_shape(case, slots, tile, backend, runs, monkeypatch):
    """However a group shares the transforms out, along either axis."""
    simu, field = case_of(case, backend)
    device = simu._backend._fused_axis
    ny, nx = simu.NY, simu.NX
    if None in (
        built(device, PassShape(ny, slots, tile, pad_shift=0)),
        built(device, PassShape(nx, slots, pad_shift=0)),
    ):
        pytest.skip("past this device's limits")
    monkeypatch.setattr(pass_tuning, "choice", one_axis_choice(slots, tile))
    out = stepped(simu, field, **RK4)
    assert runs == [STEPS]
    assert relative_l2(out, by_the_library(case, backend, monkeypatch)) < RUN_RTOL


def test_rk4_turns_a_plane_wave_by_its_closed_form(backend, runs):
    """To RK4's own error: 1.6e-8 rad a step here, 32 times that at DZ / 2."""
    simu = solver(backend, alpha=0.0, Isat=np.inf, NX=2 * N)
    simu.delta_z = DZ / 4
    wave, k_sq = plane_wave(simu)
    z = STEPS * DZ / 2
    out = stepped(simu, wave, z, normalize=False, **RK4)
    assert runs == [2 * STEPS]
    intensity = 0.5 * c * epsilon_0 * AMPLITUDE**2
    turn = (simu.k * simu.n2 * intensity - k_sq / (2 * simu.k)) * z
    assert relative_l2(out, wave * np.exp(1j * turn)) < RUN_RTOL


def halved(simu, A, z, i):
    """A callback that halves the step after the first."""
    return HALVED_DZ if i == 0 else None


def shallowed(simu, A, z, i):
    """A callback that halves the potential after step 0."""
    if i == 0:
        simu.set_medium(simu.V / 2)


@pytest.mark.parametrize(
    ("callback", "taken"),
    [
        (None, [STEPS]),
        (look, [1] * STEPS),
        (halved, [1] * 2 * STEPS),
        (doubled, [1]),
        (shallowed, [1] * STEPS),
    ],
    ids=["none", "looks", "halves the step", "assigns the operator", "sets V"],
)
def test_an_rk4_run_follows_its_callbacks(callback, taken, backend, runs, monkeypatch):
    """A length no step divides, steps one by one, and what a callback changes."""
    z = (STEPS + 0.5) * DZ
    simu, field = case_of("a well", backend)
    out = stepped(simu, field, z, callback=callback, **RK4)
    assert runs == taken
    expected = by_the_library("a well", backend, monkeypatch, z, callback=callback)
    assert relative_l2(out, expected) < RUN_RTOL


def test_rk4_holds_no_operator_nor_stage_of_the_library_s(backend, runs):
    """The passes' own three fields are what a run takes beside the field."""
    simu, field = case_of("a grid", backend)
    stepped(simu, field, **RK4)
    assert runs == [STEPS]
    assert not hasattr(simu, "_rk4_k")
    sent = (*simu._propagator_rk4_cache_key(), np.dtype(np.complex64).str)
    assert sent not in simu._dispersion_cache


def test_rk4_in_a_non_local_medium_keeps_the_library_s_step(backend, runs):
    """No pass smooths a stage's intensity."""
    simu, field = case_of("a grid", backend, SMOOTHED)
    assert np.isfinite(stepped(simu, field, **RK4)).all()
    assert runs == []


def volume(backend, cls=NLSE_3d, shape=VOLUME, **changes):
    """Return a 3D solver of square pixels, in steps of DZ."""
    ny, nx, nt = shape
    grid = {"NY": ny, "NX": nx, "NZ": nt}
    pulse = {"energy": 1e-6, "D0": D0, "vg": c}
    window = (nx * PIXEL, ny * PIXEL, DURATION)
    simu = make(cls, backend, window=window, **{**grid, **pulse, **changes})
    simu.delta_z = DZ
    return simu


def volume_case(case, backend, shape=VOLUME):
    """Return a case's 3D solver and complex128 field, off the centre of its grid."""
    members = MEMBERS[..., None]
    ramp = np.linspace(0.5, 1.5, np.prod(shape)).reshape(shape)
    changes = {
        "lossless": {"alpha": 0.0, "Isat": np.inf},
        "a sweep": {
            "n2": PHYSICS["n2"] * members,
            "alpha": PHYSICS["alpha"] * members,
        },
        "a medium on the grid": {"n2": PHYSICS["n2"] * ramp},
    }
    simu = volume(backend, shape=shape, **changes.get(case, {}))
    y, x, t = simu.YY / np.ptp(simu.Y), simu.XX / np.ptp(simu.X), simu.TT / DURATION
    if "well" in case:
        well = -WELL_DEPTH * np.exp(-((4 * x) ** 2) - (2 * y) ** 2 - (3 * t) ** 2)
        simu.V = (well * (members if "a member" in case else 1)).astype(np.float32)
    # a quarter of a turn a point along each axis: each increment matters
    ny, nx, nt = shape
    turns = (ny * y + nx * x + nt * t) / 4
    envelope = np.exp(-((6 * x) ** 2) - (6 * y - 0.5) ** 2 - (6 * t + 0.3) ** 2)
    field = AMPLITUDE * envelope * np.exp(2j * np.pi * turns)
    if case == "a batch":
        field = field * np.linspace(0.5, 1, 4).reshape(2, 2, 1, 1, 1)
    elif case in ("a sweep", "a well a member"):
        field = np.stack([field] * len(MEMBERS))
    return simu, field


def on_the_cpu(case, z=STEPS * DZ, **options):
    """Return the field the CPU steps in complex128."""
    simu, field = volume_case(case, "CPU")
    return simu.out_field(field, z, **QUIET, delta_z=DZ, normalize=False, **options)


def volume_stepped(case, backend, z=STEPS * DZ, **options):
    """Return the field a backend steps in complex64."""
    simu, field = volume_case(case, backend)
    return stepped(simu, field, z, normalize=False, **options)


def test_a_pulse_spreads_by_its_closed_form(backend, runs):
    """A Gaussian pulse in vacuum diffracts across the beam and disperses in time."""
    simu = volume(backend, alpha=0.0, n2=0.0)
    waist, duration = PULSE_PIXELS * PIXEL, PULSE_PIXELS * DURATION / simu.NZ
    z = RAYLEIGH_LENGTHS * simu.k * waist**2 / 2
    simu = volume(backend, alpha=0.0, n2=0.0, D0=duration**2 / (simu.k * waist**2))
    simu.delta_z = z
    r_sq, t_sq = simu.XX**2 + simu.YY**2, simu.TT**2
    before, after = (
        gaussian_beam(r_sq, waist, simu.k, far, 2)
        * gaussian_beam(t_sq, duration, -1 / simu.D0, far, 1)
        for far in (0.0, z)
    )
    out = stepped(simu, before, z, normalize=False)
    assert runs, "the passes did not step it"
    assert relative_l2(before, after) > 0.1
    assert relative_l2(out, after) < RUN_RTOL


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("case", VOLUME_CASES)
def test_a_volume_steps_as_in_double_precision(case, splitting, backend, runs):
    """Each medium, batch and splitting gives the CPU's complex128 field."""
    out = volume_stepped(case, backend, splitting=splitting)
    assert runs == [STEPS], "the passes did not step it"
    assert relative_l2(out, on_the_cpu(case, splitting=splitting)) < RUN_RTOL


@pytest.mark.parametrize("shape", [(256, 64, 128), (128, 256, 64)])
def test_a_volume_of_any_order_keeps_its_axes(shape, backend, runs):
    """Each length is served along each axis."""
    simu, field = volume_case("a well", backend, shape)
    assert (simu.NY, simu.NX, simu.NZ) == field.shape == shape
    out = stepped(simu, field, normalize=False)
    assert runs == [STEPS]
    exact, _ = volume_case("a well", "CPU", shape)
    options = {**QUIET, "delta_z": DZ, "normalize": False}
    expected = exact.out_field(field, STEPS * DZ, **options)
    assert relative_l2(out, expected) < RUN_RTOL


def noted_state(simu, A, z, i, states):
    """A callback that keeps the field it is shown."""
    states.append(as_numpy(simu, A).copy())


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_callback_sees_the_volume_between_steps(splitting, backend, runs):
    """What each call is shown, and the output, are the CPU's."""
    seen, expected = [], []
    options = {"callback": noted_state, "splitting": splitting}
    out = volume_stepped("a well", backend, callback_args=(seen,), **options)
    assert runs == [1] * STEPS
    reference = on_the_cpu("a well", callback_args=(expected,), **options)
    assert len(seen) == len(expected) == STEPS
    for got, exact in zip((*seen, out), (*expected, reference)):
        assert relative_l2(got, exact) < RUN_RTOL


def test_a_volume_follows_an_adapted_step(backend, runs):
    """Steps the callback changes give the CPU's field."""
    taken, expected = [], []
    z = 4 * STEPS * DZ
    options = {"callback": adapt_delta_z}
    out = volume_stepped("a well", backend, z, callback_args=(1, taken), **options)
    reference = on_the_cpu("a well", z, callback_args=(1, expected), **options)
    assert runs and taken[1] != pytest.approx(DZ)
    # A step is one over the peak intensity: twice the field's error, up to
    # 1.7e-6 on an RTX 3050.
    assert taken == pytest.approx(expected, rel=2 * RUN_RTOL)
    assert relative_l2(out, reference) < RUN_RTOL


def test_one_step_of_a_volume(backend, runs):
    """A run of a single step takes the three passes that begin and end one."""
    out = volume_stepped("a well", backend, DZ)
    assert runs == [1]
    assert relative_l2(out, on_the_cpu("a well", DZ)) < RUN_RTOL


class SkewedVolume(NLSE_3d):
    """A volume whose dispersion couples x to t."""

    def _compute_propagator_rk4(self):
        return super()._compute_propagator_rk4() - 1j * SKEW * self.Kxx * self.Omega


class VolumePerMember(NLSE_3d):
    """A volume whose dispersion is one factor a member of a batch."""

    def _compute_propagator_rk4(self):
        return super()._compute_propagator_rk4() * MEMBERS[..., None]


@pytest.mark.parametrize(
    ("options", "run"),
    [
        ({}, RK4),
        ({"nl_length": SMOOTHED}, {}),
        ({"V": np.full(VOLUME, 1e-6 + 1e-7j, np.complex64)}, {}),
        ({"shape": (32, 64, 64)}, {}),
        ({"shape": (96, 64, 64)}, {}),
        ({"cls": SkewedVolume}, {}),
        ({"cls": VolumePerMember}, {}),
    ],
    ids=[
        "RK4",
        "non-local",
        "a complex potential",
        "a short axis",
        "no power of two",
        "a cross term",
        "a propagator a member",
    ],
)
def test_what_no_pass_takes_of_a_volume_keeps_the_library_s_step(
    options, run, backend, runs
):
    """It is stepped, without a word, by the vendor's transforms."""
    simu = volume(backend, **options)
    shape = (simu.NY, simu.NX, simu.NZ)
    if options.get("cls") is VolumePerMember:
        shape = (len(MEMBERS), *shape)
    out = stepped(simu, np.ones(shape), normalize=False, **run)
    assert np.isfinite(out).all()
    assert runs == []


# The terms a case leaves out, as (loss, saturation) of its build.
BARE_MEDIA = {
    "lossless": ({"alpha": 0.0}, (0, 1)),
    "unsaturated": ({"I_sat": np.inf}, (1, 0)),
    "neither": ({"alpha": 0.0, "I_sat": np.inf}, (0, 0)),
}
BARE_RUNS = {
    "Lie": (0.0, {"splitting": Splitting.LIE}),
    "Strang": (0.0, {"splitting": Splitting.STRANG}),
    "RK4": (0.0, RK4),
    "non-local": (SMOOTHED, {}),
}


@pytest.mark.parametrize("run", BARE_RUNS)
@pytest.mark.parametrize("case", ["a grid", "a well"])
@pytest.mark.parametrize("medium", BARE_MEDIA)
def test_a_build_without_a_term_gives_the_full_build_s_field(
    medium, case, run, backend, runs, monkeypatch
):
    """A term left out of the build is one that changes nothing."""
    changes, terms = BARE_MEDIA[medium]
    nl_length, options = BARE_RUNS[run]
    builds = set()
    noted = functools.partialmethod(
        noted_kernel, kernel=fused_kernels.FusedAxisPasses._kernel, builds=builds
    )
    monkeypatch.setattr(fused_kernels.FusedAxisPasses, "_kernel", noted)
    outs = []
    for expected in (terms, (1, 1)):
        simu, field = case_of(case, backend, nl_length)
        for name, value in changes.items():
            setattr(simu, name, value)
        outs.append(stepped(simu, field, **options))
        assert builds == {expected}
        builds.clear()
        monkeypatch.setattr(fused_kernels, "medium_terms", full_terms)
    assert runs == [STEPS, STEPS], "the passes did not step it"
    assert relative_l2(*outs) < RUN_RTOL


def test_a_saturable_wave_turns_by_its_closed_form(backend, runs):
    """Without loss, a plane wave turns by k n2 I z / (1 + I / Isat)."""
    simu = solver(backend, alpha=0.0, NX=2 * N)
    wave, k_sq = plane_wave(simu)
    intensity = 0.5 * c * epsilon_0 * AMPLITUDE**2
    simu.I_sat = intensity  # saturated by half, so a saturation left out shows
    out = stepped(simu, wave, normalize=False)
    assert runs == [STEPS]
    turn = (simu.k * simu.n2 * intensity / 2 - k_sq / (2 * simu.k)) * STEPS * DZ
    assert relative_l2(out, wave * np.exp(1j * turn)) < RUN_RTOL


def shorten_delta_z(simu, A, z, i):
    """Ask for a step size not taken before."""
    simu.delta_z = DZ * (1 - (i + 1) / (10 * STEPS))


def test_the_one_axis_passes_build_no_factors(backend, runs):
    """The passes step by increments: factors built would be uploaded for nothing."""
    simu, field = case_of("a grid", backend)
    with mock.patch.object(
        NLSE,
        "_propagator_factors",
        autospec=True,
        side_effect=NLSE._propagator_factors,
    ) as spy:
        stepped(simu, field, callback=shorten_delta_z)
    assert len(runs) >= STEPS, "the passes did not step it"
    assert spy.call_count == 0
