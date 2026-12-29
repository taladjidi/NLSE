"""The tuner of the fused-axis passes: its choices, its races and its cache.

On CUPY and on OpenCL where a machine has them, and on a stand-in device where
only the tuner's own arithmetic is checked.
"""

import collections
import dataclasses
import functools
import json
import types
import warnings

import numpy as np
import pytest
from conftest import forget_native_failures
from helpers import LINE_SOLVERS, WINDOW, fixed_choice, make, note_launches
from NLSE import (
    CNLSE,
    NLSE,
    CNLSE_1d,
    Method,
    NLSE_1d,
    NLSE_3d,
    Splitting,
    progress,
)
from NLSE.backends import (
    fused_axis,
    get_backend,
    list_available_backends,
    pass_tuning,
    tuning_cache,
)
from NLSE.backends.pass_tuning import LIBRARY, Choice, Step
from NLSE.backends.steady_step import (
    AXIS_PASSES,
    Body,
    FusedPasses,
    Scheme,
    SteadyStep,
    StepKind,
    VolumePasses,
)
from NLSE.kernels import fused_axis as fa
from NLSE.kernels.fused_axis import PassShape, Stepped

N = 256  # the shortest of LENGTHS
LINES = 4  # lines of a batch of them
SMALL_GROUP = 32  # threads, the most a stand-in driver takes
SECONDS = 0.1  # s, what a stand-in timing is asked to last
CALL_SECONDS = 1e-3  # s, a stand-in step's
CHEAPEST_SLOTS, CHEAPEST_TILE = 4, 2  # of cost_of_shape
TILE_COST = 0.5  # a column off the cheapest tile, over a point off its slots
WINNING_SHARE = 0.5  # of the library's time, a family's that wins
# What is stepped, a grid's field, and a batch of lines.
GRID = StepKind((N, N), 2)
BATCH_OF_LINES = StepKind((LINES, N), 1)
# One field on a grid, its linear step known per axis, in each scheme.
PER_AXIS, NONLOCAL, RK4 = (
    StepKind((N, N), 2, scheme=scheme, per_axis=True) for scheme in Scheme
)
NONLOCAL_PAIR = StepKind(
    (2, N, N), 2, stepped=Stepped.PAIR, scheme=Scheme.NONLOCAL, per_axis=True
)
PAIR, LINE_PAIR = (
    StepKind((2, *(N,) * axes), axes, stepped=Stepped.PAIR) for axes in (2, 1)
)
# A pair's steps with a Rabi coupling, on a grid, on lines and non-local: Lie's, which
# take N once, and Strang's. Then the two N of a loss that saturates.
TURNED = [
    dataclasses.replace(kind, twice=twice, turned=True)
    for twice in (False, True)
    for kind in (PAIR, LINE_PAIR, NONLOCAL_PAIR)
]
TWICE = [dataclasses.replace(k, twice=True) for k in (NONLOCAL, NONLOCAL_PAIR)]
# Three lengths, so that no axis's shape passes for another's.
VOLUME = StepKind((64, 128, N), 3, per_axis=True)
SMOOTHED = 60e-6  # m, a non-local response's length
# The kernels a step may launch on the backend's own path.
STEP_KERNELS = (
    "linear_increment_step",
    "linear_nonlinear_step",
    "linear_step",
    "nl_prop",
    "nl_prop_c",
    "nl_prop_without_V",
    "nl_prop_without_V_c",
    "rabi_coupling",
    "rk4_stage_fused",
    "split_step_coupled_fused",
    "split_step_fused",
    "square_mod_nl_prop",
    "square_mod_nl_prop_v",
)
STEP = 1e-4  # m
OMEGA = 100.0  # rad/m, a Rabi coupling
LOSSLESS = {"alpha": 0.0}  # 1/m; ``make``'s loss saturates
# Two runs of one segment each, their steps: they differ by a body of two.
SHORT_RUN, LONG_RUN = 4, 6
# What a step launches of the passes on a grid.
PASS_LAUNCHES = (
    "axis_pass",
    "col_pass",
    "intensity_pass",
    "line_pass",
    "nonlocal_pass",
    "pair_intensity_pass",
    "pair_nonlocal_pass",
    "pair_pass",
    "smooth_pass",
)
# A pass of the stand-in device, and a choice of it on a square grid.
PASS = PassShape(N, 8, pad_shift=0)
PASSES = Choice(Step.PASSES, PASS, PASS)


class StandInDevice:
    """A device whose steps are costs in s, by the ``cost`` of what it is given."""

    label = "Stand-in"
    library = "FFT library"
    errors = (RuntimeError, MemoryError)
    out_of_memory = (MemoryError,)
    tiles = (4, 2, 1)
    layouts = ((2, 0), (1, 4))
    widest = max(tiles)

    def __init__(self, path=None, cost=None, name="a stand-in"):
        self._path, self._cost, self._name = path, cost, name
        self.released, self.calls = [], []
        self.backend = types.SimpleNamespace(release_run_buffers=self.released.append)

    def tuning_path(self):
        """Return the cache file, or fail as a directory that cannot be made."""
        if self._path is None:
            raise OSError("read-only")
        return self._path

    def identity(self):
        """Return the device's name."""
        return self._name

    def fits(self, shape):
        """Whether the shape's tile is within the device's."""
        _n, _slots, tile, *_ = shape
        return tile <= self.widest

    def built(self, shape):
        """Return the shape: a stand-in pass."""
        return shape

    def seconds_of(self, step, calls, *, warmup, looped=True):
        """Return what the calls cost."""
        self.calls.append(calls)
        return calls * self._cost(step)


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch, tmp_path):
    """Give the tuner an empty cache directory and a memory of nothing."""
    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv(tuning_cache.FORCE_TUNING_VARIABLE, raising=False)
    monkeypatch.setattr(pass_tuning, "_SETTLED", {})
    monkeypatch.setattr(pass_tuning, "_WAITED", set())


def pytest_generate_tests(metafunc):
    """Run a test of the real passes on each backend that may have them."""
    if "backend_name" in metafunc.fixturenames:
        metafunc.parametrize("backend_name", ["CUPY", "CL"])


@pytest.fixture
def device(backend_name):
    """Yield the passes' device of a backend, where it has them."""
    if backend_name not in list_available_backends():
        pytest.skip(f"no {backend_name} here")
    found = get_backend(backend_name)._fused_axis
    if found is None:
        pytest.skip("the passes serve GPUs alone")
    return found


def measured_as(answer, kind, device, *, calls=None):
    """Stand for ``_measured``: note the call, and answer."""
    if calls is not None:
        calls.append(kind)
    return answer


def forbid(*args, **kwargs):
    """Fail the test that measures."""
    raise AssertionError("measured again")


@pytest.mark.parametrize("potential", [False, True], ids=["no V", "a potential"])
@pytest.mark.parametrize(
    "kind",
    [
        GRID,
        BATCH_OF_LINES,
        StepKind((N, N), 2, fused=True),
        PAIR,
        LINE_PAIR,
        StepKind((2, N, N), 2, stepped=Stepped.POLARITON),
        *TURNED,
        *TWICE,
        PER_AXIS,
        NONLOCAL,
        NONLOCAL_PAIR,
        RK4,
        VOLUME,
        dataclasses.replace(VOLUME, shape=(2, *VOLUME.shape)),
    ],
    ids=str,
)
def test_a_choice_is_measured_once_and_read_back(kind, potential, device, monkeypatch):
    """A measured choice fits the device, and the next process reads it."""
    kind = dataclasses.replace(kind, potential=potential)
    first = pass_tuning.choice(kind, device)
    shapes = (first.line, first.column, first.middle)
    if first == LIBRARY:
        assert not any(shapes)
    else:
        assert all(map(device.fits, shapes[: kind.axes]))
        # a non-local pair's fields go one after the other, a local one's together
        together = kind.scheme is Scheme.LOCAL
        assert first.line.tile == (kind.stepped.lines if together else 1)
        assert not any(shapes[kind.axes :])
    cache = json.loads(device.tuning_path().read_text())
    assert cache["version"] == pass_tuning.CACHE_VERSION
    assert [e["step"] for e in cache["entries"].values()] == [first.step.value]
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert pass_tuning.choice(kind, device) == first
    pass_tuning._SETTLED.clear()  # as a new process
    assert pass_tuning.choice(kind, device) == first


def test_runs_that_differ_have_entries_of_their_own():
    """Every part of what is stepped, and the device, is in the key."""
    plane = StepKind((2, N), 2)
    kinds = [
        plane,
        StepKind((LINES, N), 2),
        StepKind((2, N), 1),
        StepKind((2, N), 2, potential=True),
        StepKind((2, N), 2, stepped=Stepped.PAIR),
        StepKind((2, N), 2, stepped=Stepped.PAIR, twice=True),
        StepKind((2, N), 2, stepped=Stepped.PAIR, turned=True),
        StepKind((2, N), 2, stepped=Stepped.PAIR, twice=True, turned=True),
        StepKind((2, N), 2, stepped=Stepped.POLARITON),
        StepKind((2, N), 2, fused=True),
        dataclasses.replace(NONLOCAL_PAIR, shape=(2, N)),
        *(StepKind((2, N), 2, scheme=scheme, per_axis=True) for scheme in Scheme),
    ]
    keys = {pass_tuning._cache_key(kind, StandInDevice()) for kind in kinds}
    keys.add(pass_tuning._cache_key(plane, StandInDevice(name="another")))
    assert len(keys) == len(kinds) + 1


def noted(kernels, method, calls, *args, **kwargs):
    """Call a kernel's method, noting its name unless it declines the step."""
    out = method(kernels, *args, **kwargs)
    if out is not False:
        calls.add(method.__name__)
    return out


def counted_call(kernels, method, calls, *args, **kwargs):
    """Call a kernel's method, counting its launches."""
    calls[method.__name__] += 1
    return method(kernels, *args, **kwargs)


def watch_kernels(device, monkeypatch, watcher, calls):
    """Send each of ``STEP_KERNELS`` through ``watcher``, which keeps ``calls``."""
    kernels = type(device.backend.kernels)
    for name in STEP_KERNELS:
        if hasattr(kernels, name):
            watched = functools.partialmethod(watcher, getattr(kernels, name), calls)
            monkeypatch.setattr(kernels, name, watched)


def as_library(kind, device, *, asked):
    """Stand for a tuner the library's step won, noting what it was asked."""
    asked.append(kind)
    return LIBRARY


def chosen(kind, device, *, asked, step):
    """Stand for a tuner these passes won, noting what it was asked."""
    asked.append(kind)
    return fixed_choice(kind, device, step=step)


@pytest.mark.parametrize("sweep", [False, True], ids=["one", "a sweep"])
@pytest.mark.parametrize("well", [False, True], ids=["no V", "a potential"])
@pytest.mark.parametrize(
    ("solver", "scheme"),
    [
        (NLSE_1d, Scheme.LOCAL),
        *((NLSE, scheme) for scheme in Scheme),
        (CNLSE, Scheme.NONLOCAL),
        (NLSE_3d, Scheme.LOCAL),
    ],
)
def test_the_library_step_raced_is_the_solver_s(
    solver, scheme, well, sweep, device, monkeypatch
):
    """The race launches the kernels a run of the kind asked about launches."""
    asked, calls = [], set()
    stand_in = functools.partial(as_library, asked=asked)
    monkeypatch.setattr(pass_tuning, "choice", stand_in)
    watch_kernels(device, monkeypatch, noted, calls)
    grid, more = (N,) if solver in LINE_SOLVERS else (N, N), {}
    if solver is NLSE_3d:
        grid = (64, 64, 64)
        more = {"NZ": 64, "energy": 1e-6, "D0": 1e-26, "vg": 2e8}
        more["window"] = (WINDOW, WINDOW, 1e-12)
    V = np.full(grid, 1e-6, np.float32) if well and not sweep else None
    simu = make(solver, device.backend.name, grid[0], V=V, **more)
    shape = (2, *grid) if solver is CNLSE else grid
    if sweep:
        lead = (LINES, *(1 for _ in shape))
        shape = (LINES, *shape)
        simu.n2 = simu.n2 * np.linspace(1, 2, LINES).reshape(lead)
    field = np.ones(shape, np.complex64)
    method = Method.RK4 if scheme is Scheme.RK4 else Method.SPLIT_STEP
    if scheme is Scheme.NONLOCAL:
        simu.nl_length = SMOOTHED
    simu.out_field(
        field,
        STEP,
        STEP,
        verbose=False,
        plot=False,
        method=method,
        splitting=Splitting.LIE,
    )
    run, kind = set(calls), asked[0]
    calls.clear()
    steady = SteadyStep(device, kind)
    steady.on_library(steady.plans()[0]).launch()
    assert calls == run
    assert kind.shape == shape and not (kind.fused and len(grid) == 1)
    assert kind.scheme is scheme and kind.per_axis == (len(grid) > 1)


def run_of(solver, smoothed, splitting, changes, backend, steps=1):
    """Run a solver of ``make``'s on ones, its steps in one segment."""
    simu = make(solver, backend.name, N, **changes)
    simu.nl_length = SMOOTHED if smoothed else 0.0
    grid = (N,) if solver in LINE_SOLVERS else (N, N)
    field = np.ones((2, *grid) if issubclass(solver, CNLSE) else grid, np.complex64)
    simu.out_field(field, steps * STEP, STEP, verbose=False, splitting=splitting)


@pytest.mark.parametrize(
    ("solver", "smoothed", "splitting", "changes", "twice"),
    [
        (CNLSE, False, Splitting.STRANG, {"omega": OMEGA}, True),
        (CNLSE, False, Splitting.YOSHIDA, {"omega": OMEGA}, True),
        (CNLSE, False, Splitting.LIE, {"omega": OMEGA}, False),
        (CNLSE, False, Splitting.STRANG, {}, False),
        (CNLSE_1d, False, Splitting.STRANG, {"omega": OMEGA}, True),
        (CNLSE_1d, False, Splitting.LIE, {"omega": OMEGA}, False),
        (CNLSE, True, Splitting.STRANG, {"omega": OMEGA}, True),
        (CNLSE, True, Splitting.LIE, {"omega": OMEGA}, False),
        (CNLSE, True, Splitting.STRANG, {}, True),
        (CNLSE, True, Splitting.STRANG, LOSSLESS, False),
        (NLSE, True, Splitting.STRANG, {}, True),
        (NLSE, True, Splitting.LIE, {}, False),
        (NLSE, True, Splitting.STRANG, LOSSLESS, False),
        (NLSE, False, Splitting.STRANG, {}, False),
    ],
)
def test_a_run_is_timed_with_its_n_and_its_rotations(
    solver, smoothed, splitting, changes, twice, device, monkeypatch
):
    """The tuner is told, and its library step launches what a run's step does."""
    asked, calls = [], collections.Counter()
    stand_in = functools.partial(as_library, asked=asked)
    monkeypatch.setattr(pass_tuning, "choice", stand_in)
    watch_kernels(device, monkeypatch, counted_call, calls)
    run_of(solver, smoothed, splitting, changes, device.backend)
    run, kind = calls.copy(), asked[0]
    assert (kind.twice, kind.turned) == (twice, "omega" in changes)
    # one step of a run whose half steps merge is not what it repeats
    if twice is (splitting is Splitting.STRANG):
        calls.clear()
        steady = SteadyStep(device, kind)
        steady.on_library(steady.plans()[0]).launch()
        assert calls == run


@pytest.mark.parametrize("splitting", Splitting)
def test_a_drive_s_kick_parts_two_n(splitting):
    """A driven pair's steps meet in two N without a Rabi coupling too, but Lie's."""
    pair = types.SimpleNamespace(omega=0.0)
    driven = types.SimpleNamespace(splitting=splitting, coupling=pair, drive=object())
    twice = fused_axis._steps_twice(driven, None, Scheme.LOCAL)
    assert twice is (splitting is not Splitting.LIE)
    assert not fused_axis._turned(driven)


def noted_pass(passes, *args, method, launched, **kwargs):
    """Launch a pass, counting it by what it is asked: its ends, N and rotation."""
    asked = {k: v for k, v in kwargs.items() if v is not None}
    asked = {k for k, v in asked.items() if not np.isscalar(v) or v}
    for join in args:
        if isinstance(join, fa.PairJoin):
            asked |= {k for k in ("dz", "dz2") if getattr(join, k)}
            asked |= {"rotation"} if join.rotation is not None else set()
    launched[method.__name__, frozenset(asked)] += 1
    method(passes, *args, **kwargs)


def each_in_turn(backend, step, n_iters):
    """Stand for ``execute_loop``: CUPY's replays a graph, whose launches go unseen."""
    for _ in range(n_iters):
        step()


@pytest.mark.parametrize(
    ("solver", "smoothed", "splitting", "changes"),
    [
        (NLSE, False, Splitting.LIE, {}),
        (NLSE, True, Splitting.LIE, {}),
        (NLSE, True, Splitting.STRANG, {}),
        (NLSE, True, Splitting.STRANG, LOSSLESS),
        *(
            (CNLSE, smoothed, splitting, changes)
            for smoothed in (False, True)
            for splitting in (Splitting.LIE, Splitting.STRANG)
            for changes in ({}, {"omega": OMEGA})
        ),
        (CNLSE, True, Splitting.STRANG, LOSSLESS),
    ],
)
@pytest.mark.parametrize("step", [Step.PASSES, Step.AXES], ids=str)
def test_the_passes_raced_are_those_a_run_repeats(
    step, solver, smoothed, splitting, changes, device, monkeypatch
):
    """Two steps more of a run launch what two of the body raced do."""
    asked, launched = [], collections.Counter()
    monkeypatch.setattr(
        pass_tuning, "choice", functools.partial(chosen, asked=asked, step=step)
    )
    monkeypatch.setattr(progress, "FIRST_RUN_STEPS", LONG_RUN)
    monkeypatch.setattr(type(device.backend), "execute_loop", each_in_turn)
    for name in PASS_LAUNCHES:
        spy = functools.partialmethod(
            noted_pass, method=getattr(fa.FusedAxisPasses, name), launched=launched
        )
        monkeypatch.setattr(fa.FusedAxisPasses, name, spy)
    counts = []
    for steps in (SHORT_RUN, LONG_RUN):
        launched.clear()
        run_of(solver, smoothed, splitting, changes, device.backend, steps)
        counts.append(launched.copy())
    kind = asked[0]
    if step not in pass_tuning.families(kind):
        pytest.skip("no such passes step it")
    short, long = counts
    choice = fixed_choice(kind, device, step=step)
    steady = SteadyStep(device, kind)
    passes = FusedPasses if step is Step.PASSES else AXIS_PASSES[kind.scheme]
    body = passes(steady).body(device.built(choice.line), device.built(choice.column))
    launched.clear()
    for _ in range((LONG_RUN - SHORT_RUN) // body.steps):
        body.launch()
    assert launched and long - short == launched


@pytest.mark.parametrize("batch", [(), (LINES,)], ids=["one", "a batch"])
@pytest.mark.parametrize(
    "kind",
    [PER_AXIS, NONLOCAL, NONLOCAL_PAIR, RK4, *TWICE, TURNED[2], TURNED[5]],
    ids=str,
)
def test_the_one_axis_passes_raced_run_a_field_of_zeros(kind, batch, device):
    """A pass along each axis, and what a run repeats, within their buffers."""
    shape, scheme = (*batch, *kind.shape[:-1], 2 * N), kind.scheme
    kind = dataclasses.replace(kind, shape=shape, potential=True)
    steady = SteadyStep(device, kind)
    passes = AXIS_PASSES[scheme](steady)
    line = device.built(PassShape(2 * N, 8, pad_shift=0))
    column = device.built(PassShape(N, 8, 2, pad_shift=0))
    body = passes.body(line, column)
    for launch in (passes.line(line), passes.column(column), body.launch):
        launch()
    assert not np.any(device.backend.to_numpy(steady.field))
    assert body.steps == (1 if scheme is Scheme.RK4 else 2)


def tables_read(launch, points):
    """Return the arrays of shape (points,) a launch reads, nested partials' too."""
    args = (*launch.args, *launch.keywords.values())
    # a line's run holds its factors inside
    args = [a.P if isinstance(a, fa.LineRun) else a for a in args]
    found = [a for a in args if getattr(a, "shape", None) == (points,)]
    for nested in (a for a in args if isinstance(a, functools.partial)):
        found += tables_read(nested, points)
    return found


@pytest.mark.parametrize("axis", ["line", "column"])
@pytest.mark.parametrize("kind", [GRID, PER_AXIS, NONLOCAL_PAIR, RK4], ids=str)
def test_the_shapes_of_a_length_raced_read_one_table(kind, axis, device):
    """Their times differ by the shapes, not by the addresses of their tables."""
    steady = SteadyStep(device, kind)
    passes = AXIS_PASSES[kind.scheme] if kind.per_axis else FusedPasses
    launch = getattr(passes(steady), axis)
    lines = kind.stepped.lines
    shapes = [PassShape(N, slots, lines, pad_shift=0) for slots in (8, 16)]
    first, second = (
        tables_read(launch(device.built(shape)), N * lines) for shape in shapes
    )
    assert first
    assert all(a is b for a, b in zip(first, second, strict=True))


@pytest.mark.parametrize("batch", [(), (LINES,)], ids=["one", "a batch"])
def test_the_passes_of_a_volume_raced_run_a_field_of_zeros(batch, device):
    """A pass along each axis, and what a run repeats, within their buffers."""
    kind = dataclasses.replace(VOLUME, shape=(*batch, *VOLUME.shape), potential=True)
    steady = SteadyStep(device, kind)
    passes = VolumePasses(steady)
    ny, nx, nt = VOLUME.shape
    line = device.built(PassShape(nt, 8, pad_shift=0))
    column, middle = (device.built(PassShape(n, 8, 2, pad_shift=0)) for n in (nx, ny))
    body = passes.body(line, column, middle)
    launches = (passes.line(line), passes.column(column), passes.middle(middle))
    for launch in (*launches, body.launch):
        launch()
    assert not np.any(device.backend.to_numpy(steady.field))
    assert body.steps == 2


@pytest.mark.parametrize(
    "kind", [BATCH_OF_LINES, LINE_PAIR, TURNED[1], TURNED[4]], ids=str
)
def test_a_line_s_launch_takes_a_run_s_steps(kind, device, monkeypatch):
    """The steps its time is divided by are those launched, on zeros left so."""
    launched = note_launches(monkeypatch)
    steady = SteadyStep(device, kind)
    line = device.built(PassShape(N, 8, kind.stepped.lines, pad_shift=0))
    body = FusedPasses(steady).body(line)
    body.launch()
    assert launched == [body.steps] == [fa.STEPS_A_LAUNCH]
    assert not np.any(device.backend.to_numpy(steady.field))


def launch_small_groups(passes, name, *call, launch):
    """Stand for a driver that takes no group of over SMALL_GROUP threads."""
    if passes._shape_of(name).threads > SMALL_GROUP:
        raise RuntimeError("INVALID_WORK_GROUP_SIZE")
    launch(passes, name, *call)


def refuse_launch(passes, name, kernel, groups, args):
    """Stand for a driver that launches nothing."""
    raise RuntimeError("OUT_OF_RESOURCES")


def test_a_shape_the_driver_refuses_is_passed_over(device, monkeypatch):
    """A group size only the launch refuses is no candidate, and no failure."""
    passes = type(device.built(PASS))
    small = functools.partialmethod(launch_small_groups, launch=passes._launch)
    monkeypatch.setattr(passes, "_launch", small)
    steady = SteadyStep(device, BATCH_OF_LINES)
    line = pass_tuning._fastest(N, (1,), device, FusedPasses(steady).line)
    assert line.threads <= SMALL_GROUP


def test_a_tuning_where_every_launch_fails_is_not_the_library_s_win(
    device, monkeypatch
):
    """It raises, caches nothing, and this process does not measure again."""
    monkeypatch.setattr(type(device.built(PASS)), "_launch", refuse_launch)
    with pytest.raises(RuntimeError, match="OUT_OF_RESOURCES"):
        pass_tuning.choice(GRID, device)
    assert not pass_tuning._FAILED
    assert not device.tuning_path().exists()
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert pass_tuning.choice(GRID, device) == LIBRARY


def test_the_passes_are_declined_where_the_library_won(device, monkeypatch):
    """The winner of the race steps the shape, and is cached as such."""
    won = functools.partial(measured_as, LIBRARY)
    monkeypatch.setattr(pass_tuning, "_measured", won)
    assert device.passes(GRID) is None
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    pass_tuning._SETTLED.clear()
    assert pass_tuning.choice(GRID, device) == LIBRARY


def cost_of_shape(shape):
    """Return a cost least at the cheapest slots and tile, and one plane."""
    return (
        CALL_SECONDS
        + abs(shape.slots - CHEAPEST_SLOTS)
        + (shape.planes - 1)
        + abs(shape.tile - CHEAPEST_TILE) * TILE_COST
    )


def cost_with_a_spill(shape):
    """Return ``cost_of_shape``, the cheapest slots the dearest at the widest tile."""
    spills = shape.slots == CHEAPEST_SLOTS and shape.tile == StandInDevice.widest
    return cost_of_shape(shape) + spills * max(pass_tuning.SLOTS)


@pytest.mark.parametrize("cost", [cost_of_shape, cost_with_a_spill])
def test_the_fastest_shape_wins(cost):
    """The layout, then the slots and the tile together: each is the cheapest."""
    device = StandInDevice(cost=cost)
    best = pass_tuning._fastest(N, device.tiles, device, PassShape._make)
    assert best == PassShape(N, CHEAPEST_SLOTS, CHEAPEST_TILE, 1, pad_shift=4)


class OnceDevice(StandInDevice):
    """A device that runs each shape once, then refuses the best one's tiles."""

    def __init__(self):
        super().__init__(cost=cost_of_shape)
        self._probed = set()

    def seconds_of(self, step, calls, *, warmup, looped=True):
        """Return what the calls cost, a second probe refused."""
        if calls == 1:
            if step in self._probed or step.tile != self.widest:
                raise RuntimeError("OUT_OF_RESOURCES")
            self._probed.add(step)
        return super().seconds_of(step, calls, warmup=warmup)


def test_a_shape_whose_tiles_no_longer_run_keeps_its_widest():
    """The tiles' probe failing after the widest ran is not the run's failure."""
    device = OnceDevice()
    best = pass_tuning._fastest(N, device.tiles, device, PassShape._make)
    assert best == PassShape(N, CHEAPEST_SLOTS, device.widest, 1, pad_shift=4)


class StandInPasses:
    """A family of passes whose launches are costs in s, its step ``share`` of 1 s."""

    def __init__(self, steady, *, step):
        self._share, self._steps = steady.shares[step], 2 if step is Step.AXES else 1

    def line(self, shape):
        """Return a line pass's cost."""
        return cost_of_shape(shape)

    column = middle = line

    def body(self, *shapes):
        """Return what a run repeats, or fail as a device does."""
        if isinstance(self._share, Exception):
            raise self._share
        return Body(self._share * self._steps, self._steps)


class StandInStep:
    """A ``SteadyStep`` whose library's step costs 1 s."""

    line_steps = 1

    def __init__(self, device, kind, *, shares, plans):
        self.kind, self.shares, self._plans = kind, shares, plans

    def plans(self):
        """Return the backend's plans, or fail as they do."""
        if isinstance(self._plans, Exception):
            raise self._plans
        return self._plans

    def on_library(self, plan):
        """Return the library's step's cost."""
        return Body(1.0)


def stand_in_step(monkeypatch, plans, fused=None, axes=None):
    """Have the tuner time stand-ins: each family's share of the library's step."""
    shares = {Step.PASSES: fused, Step.AXES: axes}
    step = functools.partial(StandInStep, shares=shares, plans=plans)
    monkeypatch.setattr(pass_tuning, "SteadyStep", step)
    by_axis = functools.partial(StandInPasses, step=Step.AXES)
    monkeypatch.setattr(pass_tuning, "AXIS_PASSES", dict.fromkeys(Scheme, by_axis))
    monkeypatch.setattr(pass_tuning, "VolumePasses", by_axis)
    passes = functools.partial(StandInPasses, step=Step.PASSES)
    monkeypatch.setattr(pass_tuning, "FusedPasses", passes)


@pytest.mark.parametrize(
    ("share", "winner"),
    [(0.5, Step.PASSES), (0.94, Step.PASSES), (0.97, Step.LIBRARY)],
)
def test_the_passes_serve_only_where_they_beat_the_library_clearly(
    share, winner, monkeypatch, capsys
):
    """By more than the rounds' noise; the message names the winner."""
    stand_in_step(monkeypatch, ["a plan"], share)
    device = StandInDevice(cost=float)
    best = pass_tuning._measured(GRID, device)
    assert best.step is winner and best.raced
    assert (best.line is None) == (winner is Step.LIBRARY)
    assert device.released == [["a plan"]]
    said = "the fused-axis passes" if best.line else "FFT library's step"
    assert f"Stand-in step on {N}x{N}: {said}." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("kind", "fused", "axes", "winner"),
    [
        (PER_AXIS, 0.9, 0.5, Step.AXES),
        (PER_AXIS, 0.5, 0.9, Step.PASSES),
        (PER_AXIS, 1.0, 1.0, Step.LIBRARY),
        (GRID, 0.9, 0.5, Step.PASSES),
        (GRID, 1.0, 0.5, Step.LIBRARY),
        (NONLOCAL, 0.5, 0.9, Step.AXES),
        (NONLOCAL, 0.5, 1.0, Step.LIBRARY),
        (RK4, 0.5, 0.9, Step.AXES),
        (RK4, 0.5, 1.0, Step.LIBRARY),
        (VOLUME, 0.5, 0.9, Step.AXES),
        (VOLUME, 0.5, 1.0, Step.LIBRARY),
    ],
)
def test_the_fastest_step_a_kind_takes_wins(
    kind, fused, axes, winner, tmp_path, monkeypatch
):
    """A step's time against a step's, and never by passes the kind is not in."""
    device = StandInDevice(tmp_path / "tuning.json", cost=float)
    stand_in_step(monkeypatch, ["a plan"], fused, axes)
    best = pass_tuning.choice(kind, device)
    assert best.step is winner
    pass_tuning._SETTLED.clear()  # as a new process
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert pass_tuning.choice(kind, device) == best


def raced_with_a_failing_family(failing, error, tmp_path, monkeypatch):
    """Race a per-axis step, one family raising; return the choice and the device."""
    shares = {"fused": WINNING_SHARE, "axes": WINNING_SHARE}
    shares["fused" if failing is Step.PASSES else "axes"] = error
    device = StandInDevice(tmp_path / "tuning.json", cost=float)
    stand_in_step(monkeypatch, ["a plan"], **shares)
    return pass_tuning.choice(PER_AXIS, device), device


@pytest.mark.parametrize("failing", [Step.PASSES, Step.AXES])
def test_a_family_short_of_memory_leaves_the_others_in_the_race(
    failing, tmp_path, monkeypatch, capsys
):
    """The other wins, uncached: memory may be free in the next run."""
    best, device = raced_with_a_failing_family(
        failing, MemoryError("full"), tmp_path, monkeypatch
    )
    other = Step.AXES if failing is Step.PASSES else Step.PASSES
    assert best.step is other
    assert not device.tuning_path().exists()
    assert f"{pass_tuning.WINNERS[failing]} were not timed" in capsys.readouterr().out
    assert not pass_tuning._FAILED


@pytest.mark.native_failure
@pytest.mark.parametrize("failing", [Step.PASSES, Step.AXES])
def test_a_family_that_fails_is_warned_about_once(failing, tmp_path, monkeypatch):
    """The other wins and is cached.

    The same failure is not warned about again, another is.
    """
    with pytest.warns(UserWarning, match="failed while they were timed"):
        best, device = raced_with_a_failing_family(
            failing, RuntimeError("no build"), tmp_path, monkeypatch
        )
    other = Step.AXES if failing is Step.PASSES else Step.PASSES
    assert best.step is other
    assert device.tuning_path().exists()
    assert len(pass_tuning._FAILED) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pass_tuning.choice(dataclasses.replace(PER_AXIS, shape=(2 * N, 2 * N)), device)
    pass_tuning._SETTLED.clear()
    (tmp_path / "other").mkdir()
    with pytest.warns(UserWarning, match="no launch"):
        raced_with_a_failing_family(
            failing, RuntimeError("no launch"), tmp_path / "other", monkeypatch
        )


def fail_last_race(error, best_times, steps, device, seconds):
    """Raise in the race against the library's step, time any other."""
    if LIBRARY in steps:
        raise error
    return best_times(steps, device, seconds)


def raced_with_a_failing_last_race(error, tmp_path, monkeypatch):
    """Race a grid's step, the last race raising; return the choice and the device."""
    device = StandInDevice(tmp_path / "tuning.json", cost=float)
    stand_in_step(monkeypatch, ["a plan"], WINNING_SHARE)
    failing = functools.partial(fail_last_race, error, pass_tuning._best_times)
    monkeypatch.setattr(pass_tuning, "_best_times", failing)
    return pass_tuning.choice(GRID, device), device


def test_a_last_race_short_of_memory_leaves_the_passes(tmp_path, monkeypatch):
    """Uncached and unwarned: memory may be free in the next run."""
    best, device = raced_with_a_failing_last_race(
        MemoryError("full"), tmp_path, monkeypatch
    )
    assert best.step is Step.PASSES and not best.raced
    assert not pass_tuning._FAILED
    assert not device.tuning_path().exists()
    assert device.released == [["a plan"]]


@pytest.mark.native_failure
def test_a_last_race_that_fails_is_not_blamed_on_the_library(tmp_path, monkeypatch):
    """The library steps, uncached, and the failure is warned about."""
    with pytest.warns(UserWarning, match="the steps raced last failed"):
        best, device = raced_with_a_failing_last_race(
            RuntimeError("lost"), tmp_path, monkeypatch
        )
    assert best.step is Step.LIBRARY and not best.raced
    assert not device.tuning_path().exists()
    assert device.released == [["a plan"]]


@pytest.mark.native_failure
def test_a_failure_of_the_passes_is_seen_once_by_the_fixture():
    """What the autouse fixture reads is emptied as it reads it."""
    pass_tuning._FAILED.add("a failure")
    assert forget_native_failures()
    assert not pass_tuning._FAILED
    assert not forget_native_failures()


def test_an_entry_of_passes_a_kind_is_not_in_is_measured_again(tmp_path, monkeypatch):
    """A cache naming the one-axis passes for a step they do not take is no choice."""
    device = StandInDevice(tmp_path / "tuning.json")
    axes = dataclasses.replace(PASSES, step=Step.AXES)
    kinds = {PER_AXIS: axes, NONLOCAL: axes, RK4: axes, GRID: LIBRARY}
    kinds[StepKind((N, N, N), 3, per_axis=True)] = LIBRARY  # no middle pass named
    entries = {
        pass_tuning._cache_key(kind, device): pass_tuning._entry(axes) for kind in kinds
    }
    cache = {"version": pass_tuning.CACHE_VERSION, "entries": entries}
    device.tuning_path().write_text(json.dumps(cache))
    again = functools.partial(measured_as, LIBRARY)
    monkeypatch.setattr(pass_tuning, "_measured", again)
    assert {kind: pass_tuning.choice(kind, device) for kind in kinds} == kinds


@pytest.mark.parametrize("error", [MemoryError("full"), RuntimeError("no plan")])
def test_a_library_step_that_cannot_be_timed_leaves_the_passes(
    error, tmp_path, monkeypatch
):
    """The passes measured serve this process, and the next measures again."""
    device = StandInDevice(tmp_path / "tuning.json", cost=float)
    stand_in_step(monkeypatch, error, 0.5)
    best = pass_tuning.choice(GRID, device)
    assert best.step is Step.PASSES and best.line and best.column
    assert not device.tuning_path().exists()
    stand_in_step(monkeypatch, ["a plan"], 2.0)
    assert pass_tuning.choice(GRID, device) == best
    pass_tuning._SETTLED.clear()
    assert pass_tuning.choice(GRID, device) == LIBRARY
    assert device.tuning_path().exists()


@pytest.mark.parametrize("missing", [N, 2 * N], ids=["the line", "the column"])
def test_the_library_steps_a_shape_a_pass_does_not_fit(missing, monkeypatch):
    """No line or no column shape: there is nothing to race."""
    stand_in_step(monkeypatch, ["a plan"], 0.5)
    device = StandInDevice(cost=float)
    monkeypatch.setattr(device, "fits", functools.partial(is_not_of_length, missing))
    assert pass_tuning._measured(StepKind((2 * N, N), 2), device) == LIBRARY
    assert not device.released


def is_not_of_length(n, shape):
    """Whether a shape is of another length than n."""
    length, *_ = shape
    return length != n


@pytest.mark.parametrize("error", [MemoryError("full"), RuntimeError("no build")])
def test_only_a_failure_that_stays_settles_on_the_library(error, monkeypatch):
    """Memory may be free in the next run: the shape is then measured."""
    device = StandInDevice()
    monkeypatch.setattr(tuning_cache, "warn_unwritable", forget)
    monkeypatch.setattr(pass_tuning, "_measured", functools.partial(fail, error))
    with pytest.raises(type(error)):
        pass_tuning.choice(GRID, device)
    again = functools.partial(measured_as, PASSES)
    monkeypatch.setattr(pass_tuning, "_measured", again)
    lasting = isinstance(error, RuntimeError)
    assert pass_tuning.choice(GRID, device) == (LIBRARY if lasting else PASSES)


def fail(error, kind, device):
    """Stand for a measurement that raises."""
    raise error


def forget(*args):
    """Stand for ``warn_unwritable``."""


def test_a_short_step_is_timed_over_more_calls():
    """A timing lasts the seconds asked for: a GPU just woken answers slowly."""
    device = StandInDevice(cost=float)
    each = pass_tuning._timed(Body(CALL_SECONDS), device, SECONDS)
    assert each == pytest.approx(CALL_SECONDS)
    more = pytest.approx(SECONDS / CALL_SECONDS, abs=1)
    assert device.calls == [pass_tuning.TUNE_STEPS, more]


def test_a_launch_of_many_steps_is_timed_as_a_step():
    """One launch holds more than ``TUNE_STEPS``: the time is a step's, not its."""
    device = StandInDevice(cost=float)
    body = Body(fa.STEPS_A_LAUNCH * CALL_SECONDS, fa.STEPS_A_LAUNCH)
    each = pass_tuning._timed(body, device, pass_tuning.TUNE_SECONDS)
    assert each == pytest.approx(CALL_SECONDS)
    assert device.calls == [1]


@pytest.mark.parametrize(
    "broken",
    [
        {"version": "5"},
        {"line": [N, 3, 1, 2, 0]},
        {"line": [N // 2, 8, 1, 2, 0]},
        {"line": [N, 8, 1, 2, 4]},
        {"line": "fast"},
        {"column": None},
        {"column": [N, 8, 4, 2, 0]},
        {"step": "another"},
        {"step": None},
        {"timestamp": "2000-01-01T00:00:00"},
    ],
    ids=str,
)
def test_an_entry_the_tuner_could_not_have_written_is_measured_again(
    broken, tmp_path, monkeypatch
):
    """A malformed or stale entry, or one past the device's limits, is no choice.

    Nor is one of another version's file.
    """
    device = StandInDevice(tmp_path / "tuning.json")
    device.widest = 2  # the widest tile, a candidate, no longer fits
    again = dataclasses.replace(PASSES, line=PASS._replace(slots=16))
    monkeypatch.setattr(pass_tuning, "_measured", functools.partial(measured_as, again))
    key = pass_tuning._cache_key(GRID, device)
    for changes, expected in (({}, PASSES), (broken, again)):
        entries = {key: {**pass_tuning._entry(PASSES), **changes}}
        version = changes.get("version", pass_tuning.CACHE_VERSION)
        cache = {"version": version, "entries": entries}
        device.tuning_path().write_text(json.dumps(cache))
        pass_tuning._SETTLED.clear()
        assert pass_tuning.choice(GRID, device) == expected


@pytest.mark.parametrize("why", ["forced", "uncached"])
def test_a_shape_is_measured_once_a_process(why, tmp_path, monkeypatch):
    """Forced or with no cache file, a shape is measured once, not every run."""
    device = StandInDevice(tmp_path / "tuning.json" if why == "forced" else None)
    if why == "forced":
        monkeypatch.setattr(
            pass_tuning, "_measured", functools.partial(measured_as, PASSES)
        )
        pass_tuning.choice(GRID, device)  # an entry the forced process must not take
        pass_tuning._SETTLED.clear()
        monkeypatch.setenv(tuning_cache.FORCE_TUNING_VARIABLE, "1")
    else:
        monkeypatch.setattr(tuning_cache, "warn_unwritable", forget)
    calls = []
    answer = functools.partial(measured_as, LIBRARY, calls=calls)
    monkeypatch.setattr(pass_tuning, "_measured", answer)
    assert (
        pass_tuning.choice(GRID, device) == pass_tuning.choice(GRID, device) == LIBRARY
    )
    assert calls == [GRID]


def test_the_library_steps_once_the_wait_ran_out(tmp_path, monkeypatch, capsys):
    """No choice is made, nor kept, while the lock is another's, waited for once."""
    device = StandInDevice(tmp_path / "tuning.json")
    (tmp_path / "tuning.lock").write_text("another process")
    monkeypatch.setattr(pass_tuning, "LOCK_WAIT", tuning_cache.LOCK_POLL)
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert pass_tuning.choice(GRID, device) is None
    monkeypatch.setattr(tuning_cache.time, "sleep", forbid)
    assert pass_tuning.choice(GRID, device) is None
    assert not pass_tuning._SETTLED
    assert capsys.readouterr().out.count("Another process") == 1


def finish(path, _seconds):
    """Stand for a wait in which the other process caches ``PASSES``."""
    key = pass_tuning._cache_key(GRID, StandInDevice())
    entries = {key: pass_tuning._entry(PASSES)}
    path.write_text(
        json.dumps({"version": pass_tuning.CACHE_VERSION, "entries": entries})
    )
    path.with_suffix(".lock").unlink()


def test_a_waiting_process_takes_what_the_other_measured(tmp_path, monkeypatch):
    """It measures nothing."""
    path = tmp_path / "tuning.json"
    path.with_suffix(".lock").write_text("another process")
    monkeypatch.setattr(tuning_cache.time, "sleep", functools.partial(finish, path))
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert pass_tuning.choice(GRID, StandInDevice(path)) == PASSES
    assert not path.with_suffix(".lock").exists()
