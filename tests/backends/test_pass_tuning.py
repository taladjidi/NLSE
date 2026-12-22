"""The tuner of the fused-axis passes: its choices, its races and its cache.

On CUPY and on OpenCL where a machine has them, and on a stand-in device where
only the tuner's own arithmetic is checked.
"""

import dataclasses
import functools
import json
import types

import numpy as np
import pytest
from helpers import LINE_SOLVERS, make
from NLSE import NLSE, NLSE_1d
from NLSE.backends import (
    get_backend,
    list_available_backends,
    pass_tuning,
    tuning_cache,
)
from NLSE.backends.pass_tuning import LIBRARY, Choice, Step
from NLSE.backends.steady_step import SteadyStep, StepKind
from NLSE.kernels.fused_axis import PassShape, Stepped

N = 256  # the shortest of LENGTHS
LINES = 4  # lines of a batch of them
SMALL_GROUP = 32  # threads, the most a stand-in driver takes
SECONDS = 0.1  # s, what a stand-in timing is asked to last
CALL_SECONDS = 1e-3  # s, a stand-in step's
CHEAPEST_SLOTS, CHEAPEST_TILE = 4, 2  # of cost_of_shape
TILE_COST = 0.5  # a column off the cheapest tile, over a point off its slots
# What is stepped, a grid's field, and a batch of lines.
GRID = StepKind((N, N), 2)
BATCH_OF_LINES = StepKind((LINES, N), 1)
# The kernels a Lie step may launch on the backend's own path.
STEP_KERNELS = (
    "linear_increment_step",
    "linear_nonlinear_step",
    "split_step_fused",
    "square_mod_nl_prop",
    "square_mod_nl_prop_v",
)
STEP = 1e-4  # m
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

    def seconds_of(self, step, calls, *, warmup):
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
        StepKind((2, N, N), 2, stepped=Stepped.PAIR),
        StepKind((2, N), 1, stepped=Stepped.PAIR),
        StepKind((2, N, N), 2, stepped=Stepped.POLARITON),
    ],
    ids=str,
)
def test_a_choice_is_measured_once_and_read_back(kind, potential, device, monkeypatch):
    """A measured choice fits the device, and the next process reads it."""
    kind = dataclasses.replace(kind, potential=potential)
    first = pass_tuning.choice(kind, device)
    if first == LIBRARY:
        assert first.line is None and first.column is None
    else:
        assert device.fits(first.line) and first.line.tile == kind.stepped.lines
        assert (first.column is None) == (kind.axes == 1)
        assert first.column is None or device.fits(first.column)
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
        StepKind((2, N), 2, stepped=Stepped.POLARITON),
        StepKind((2, N), 2, fused=True),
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


def as_library(kind, device, *, asked):
    """Stand for a tuner the library's step won, noting what it was asked."""
    asked.append(kind)
    return LIBRARY


@pytest.mark.parametrize("sweep", [False, True], ids=["one", "a sweep"])
@pytest.mark.parametrize("well", [False, True], ids=["no V", "a potential"])
@pytest.mark.parametrize("solver", [NLSE_1d, NLSE])
def test_the_library_step_raced_is_the_solver_s(
    solver, well, sweep, device, monkeypatch
):
    """The race launches the kernels a run of the kind asked about launches."""
    asked, calls = [], set()
    stand_in = functools.partial(as_library, asked=asked)
    monkeypatch.setattr(pass_tuning, "choice", stand_in)
    kernels = type(device.backend.kernels)
    for name in STEP_KERNELS:
        if hasattr(kernels, name):
            counted = functools.partialmethod(noted, getattr(kernels, name), calls)
            monkeypatch.setattr(kernels, name, counted)
    grid = (N,) if solver in LINE_SOLVERS else (N, N)
    V = np.full(grid, 1e-6, np.float32) if well and not sweep else None
    simu = make(solver, device.backend.name, N, V=V)
    shape = grid
    if sweep:
        shape = (LINES, *grid)
        simu.n2 = simu.n2 * np.linspace(1, 2, LINES).reshape(-1, *(1 for _ in grid))
    field = np.ones(shape, np.complex64)
    simu.out_field(field, STEP, STEP, verbose=False, plot=False)
    run, kind = set(calls), asked[0]
    calls.clear()
    steady = SteadyStep(device, kind)
    steady.on_library(steady.plans()[0])()
    assert calls == run
    assert kind.shape == shape and not (kind.fused and len(grid) == 1)


def launch_small_groups(passes, name, *call, launch):
    """Stand for a driver that takes no group of over SMALL_GROUP threads."""
    if passes._shapes[name].threads > SMALL_GROUP:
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
    line = pass_tuning._fastest(N, (1,), device, steady.line)
    assert line.threads <= SMALL_GROUP


def test_a_tuning_where_every_launch_fails_is_not_the_library_s_win(
    device, monkeypatch
):
    """It raises, caches nothing, and this process does not measure again."""
    monkeypatch.setattr(type(device.built(PASS)), "_launch", refuse_launch)
    with pytest.raises(RuntimeError, match="OUT_OF_RESOURCES"):
        pass_tuning.choice(GRID, device)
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


def test_the_fastest_shape_wins():
    """The slots, the layout, then the tile: each is the cheapest."""
    device = StandInDevice(cost=cost_of_shape)
    best = pass_tuning._fastest(N, device.tiles, device, PassShape._make)
    assert best == PassShape(N, CHEAPEST_SLOTS, CHEAPEST_TILE, 1, pad_shift=4)


class OnceDevice(StandInDevice):
    """A device that runs each shape once, then refuses the best one's tiles."""

    def __init__(self):
        super().__init__(cost=cost_of_shape)
        self._probed = set()

    def seconds_of(self, step, calls, *, warmup):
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


class StandInStep:
    """A ``SteadyStep`` whose passes and library's step are costs in s."""

    def __init__(self, device, kind, *, share, plans):
        self._share, self._plans = share, plans

    def line(self, shape):
        """Return a line pass's cost."""
        return cost_of_shape(shape)

    column = line

    def passes(self, line, column):
        """Return the passes' step's cost."""
        return self._share

    def plans(self):
        """Return the backend's plans, or fail as they do."""
        if isinstance(self._plans, Exception):
            raise self._plans
        return self._plans

    def on_library(self, plan):
        """Return the library's step's cost."""
        return 1.0


def stand_in_step(monkeypatch, share, plans):
    """Have the tuner time a ``StandInStep``."""
    step = functools.partial(StandInStep, share=share, plans=plans)
    monkeypatch.setattr(pass_tuning, "SteadyStep", step)


@pytest.mark.parametrize(
    ("share", "winner"),
    [(0.5, Step.PASSES), (0.94, Step.PASSES), (0.97, Step.LIBRARY)],
)
def test_the_passes_serve_only_where_they_beat_the_library_clearly(
    share, winner, monkeypatch, capsys
):
    """By more than the rounds' noise; the message names the winner."""
    stand_in_step(monkeypatch, share, ["a plan"])
    device = StandInDevice(cost=float)
    best = pass_tuning._measured(GRID, device)
    assert best.step is winner and best.raced
    assert (best.line is None) == (winner is Step.LIBRARY)
    assert device.released == [["a plan"]]
    said = "the fused-axis passes" if best.line else "FFT library's step"
    assert f"Stand-in step on {N}x{N}: {said}." in capsys.readouterr().out


def test_the_fastest_of_several_steps_wins():
    """The race takes any number of named steps."""
    slow, fast = (Choice(Step.PASSES, PASS._replace(slots=slots)) for slots in (2, 4))
    device = StandInDevice(cost=float)
    steady = StandInStep(device, GRID, share=None, plans=["a plan"])
    assert pass_tuning._winner({slow: 0.9, fast: 0.5}, steady, device) == fast
    assert pass_tuning._winner({fast: 0.5, slow: 0.9}, steady, device) == fast


@pytest.mark.parametrize("error", [MemoryError("full"), RuntimeError("no plan")])
def test_a_library_step_that_cannot_be_timed_leaves_the_passes(
    error, tmp_path, monkeypatch
):
    """The passes measured serve this process, and the next measures again."""
    device = StandInDevice(tmp_path / "tuning.json", cost=float)
    stand_in_step(monkeypatch, 0.5, error)
    best = pass_tuning.choice(GRID, device)
    assert best.step is Step.PASSES and best.line and best.column
    assert not device.tuning_path().exists()
    stand_in_step(monkeypatch, 2.0, ["a plan"])
    assert pass_tuning.choice(GRID, device) == best
    pass_tuning._SETTLED.clear()
    assert pass_tuning.choice(GRID, device) == LIBRARY
    assert device.tuning_path().exists()


@pytest.mark.parametrize("missing", [N, 2 * N], ids=["the line", "the column"])
def test_the_library_steps_a_shape_a_pass_does_not_fit(missing, monkeypatch):
    """No line or no column shape: there is nothing to race."""
    stand_in_step(monkeypatch, 0.5, ["a plan"])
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
    each = pass_tuning._timed(CALL_SECONDS, device, SECONDS)
    assert each == pytest.approx(CALL_SECONDS)
    more = pytest.approx(SECONDS / CALL_SECONDS, abs=1)
    assert device.calls == [pass_tuning.TUNE_STEPS, more]


@pytest.mark.parametrize(
    "broken",
    [
        {"version": "4"},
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
