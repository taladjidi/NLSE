"""The tuner of the fused-axis passes: its choices, its races and its cache.

On CUPY and on OpenCL where a machine has them, and on a stand-in device where
only the tuner's own arithmetic is checked.
"""

import dataclasses
import functools
import json
import types

import pytest
from NLSE.backends import (
    get_backend,
    list_available_backends,
    pass_tuning,
    tuning_cache,
)
from NLSE.backends.pass_tuning import LIBRARY, Choice, Step
from NLSE.backends.steady_step import SteadyStep
from NLSE.kernels.fused_axis import PassShape, Stepped

N = 256  # the shortest of LENGTHS
LINES = 4  # lines of a batch of them
SMALL_GROUP = 32  # threads, the most a stand-in driver takes
SECONDS = 0.1  # s, what a stand-in timing is asked to last
CALL_SECONDS = 1e-3  # s, a stand-in step's
# What a run is, as the tuner is asked about it.
FIELD = {"potential": False, "stepped": Stepped.FIELD}
# A pass of the stand-in device, and a choice of it on a square grid.
PASS = PassShape(N, 8, pad_shift=0)
PASSES = Choice(Step.PASSES, PASS, PASS)


class StandInDevice:
    """A device whose steps are costs in s, by the ``cost`` of what it is given."""

    label = "Stand-in"
    library = "FFT library"
    errors = (RuntimeError,)
    tiles = (4, 2, 1)
    layouts = ((2, 0), (1, 4))
    widest = max(tiles)

    def __init__(self, path=None, cost=None):
        self._path, self._cost = path, cost
        self.released, self.calls = [], []
        self.backend = types.SimpleNamespace(release_run_buffers=self.released.append)

    def tuning_path(self):
        """Return the cache file, or fail as a directory that cannot be made."""
        if self._path is None:
            raise OSError("read-only")
        return self._path

    def identity(self):
        """Return the device's name."""
        return "a stand-in"

    def fits(self, shape):
        """Whether the shape's tile is within the device's."""
        return shape.tile <= self.widest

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


@pytest.fixture(params=["CUPY", "CL"])
def device(request):
    """Yield the passes' device of each backend that has them."""
    if request.param not in list_available_backends():
        pytest.skip(f"no {request.param} here")
    found = get_backend(request.param)._fused_axis
    if found is None:
        pytest.skip("the passes serve GPUs alone")
    return found


def choose(device, shape=(N, N), axes=2, **kind):
    """Ask the tuner for a shape's choice."""
    return pass_tuning.choice(shape, axes, device, **{**FIELD, **kind})


def measured_as(answer, *args, calls=None, **kind):
    """Stand for ``_measured``: note the call, and answer."""
    if calls is not None:
        calls.append(args[0])
    return answer


def forbid(*args, **kwargs):
    """Fail the test that measures."""
    raise AssertionError("measured again")


@pytest.mark.parametrize("potential", [False, True], ids=["no V", "a potential"])
@pytest.mark.parametrize(
    ("shape", "axes", "stepped"),
    [
        ((N, N), 2, Stepped.FIELD),
        ((LINES, N), 1, Stepped.FIELD),
        ((2, N, N), 2, Stepped.PAIR),
        ((2, N), 1, Stepped.PAIR),
        ((2, N, N), 2, Stepped.POLARITON),
    ],
)
def test_a_choice_is_measured_once_and_read_back(
    shape, axes, stepped, potential, device, monkeypatch
):
    """A measured choice fits the device, and the next process reads it."""
    ask = functools.partial(
        choose, device, shape, axes, potential=potential, stepped=stepped
    )
    first = ask()
    if first == LIBRARY:
        assert first.line is None and first.column is None
    else:
        assert device.fits(first.line) and first.line.tile == stepped.lines
        assert (first.column is None) == (axes == 1)
        assert first.column is None or device.fits(first.column)
    cache = json.loads(device.tuning_path().read_text())
    assert cache["version"] == pass_tuning.CACHE_VERSION
    assert [e["step"] for e in cache["entries"].values()] == [first.step.value]
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert ask() == first
    pass_tuning._SETTLED.clear()  # as a new process
    assert ask() == first


def test_runs_that_differ_have_entries_of_their_own():
    """A plane, as many lines, a potential's run and a pair are measured apart."""
    kinds = [
        ((2, N), 2, False, Stepped.FIELD),
        ((2, N), 1, False, Stepped.FIELD),
        ((2, N), 1, True, Stepped.FIELD),
        ((2, N), 1, False, Stepped.PAIR),
        ((2, N), 1, False, Stepped.POLARITON),
    ]
    keys = {
        pass_tuning._cache_key(StandInDevice(), shape, axes, potential=V, stepped=what)
        for shape, axes, V, what in kinds
    }
    assert len(keys) == len(kinds)


def launch_small_groups(passes, name, kernel, groups, args, *, launch):
    """Stand for a driver that takes no group of over SMALL_GROUP threads."""
    if passes._shapes[name].threads > SMALL_GROUP:
        raise RuntimeError("INVALID_WORK_GROUP_SIZE")
    launch(passes, name, kernel, groups, args)


def refuse_launch(passes, name, kernel, groups, args):
    """Stand for a driver that launches nothing."""
    raise RuntimeError("OUT_OF_RESOURCES")


def test_a_shape_the_driver_refuses_is_passed_over(device, monkeypatch):
    """A group size only the launch refuses is no candidate, and no failure."""
    passes = type(device.built(PASS))
    small = functools.partialmethod(launch_small_groups, launch=passes._launch)
    monkeypatch.setattr(passes, "_launch", small)
    steady = SteadyStep(device, (LINES, N), 1, **FIELD)
    line = pass_tuning._fastest(N, (1,), device, steady.line)
    assert line.threads <= SMALL_GROUP


def test_a_tuning_where_every_launch_fails_is_not_the_library_s_win(
    device, monkeypatch
):
    """It raises, caches nothing, and this process does not measure again."""
    monkeypatch.setattr(type(device.built(PASS)), "_launch", refuse_launch)
    with pytest.raises(RuntimeError, match="OUT_OF_RESOURCES"):
        choose(device)
    assert not device.tuning_path().exists()
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert choose(device) == LIBRARY


def test_the_passes_are_declined_where_the_library_won(device, monkeypatch):
    """The winner of the race steps the shape, and is cached as such."""
    won = functools.partial(measured_as, LIBRARY)
    monkeypatch.setattr(pass_tuning, "_measured", won)
    assert device.passes((N, N), 2, **FIELD) is None
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    pass_tuning._SETTLED.clear()
    assert choose(device) == LIBRARY


def cost_of_shape(shape):
    """Return a cost least at 4 points a thread, one plane, padded, two columns."""
    return (
        CALL_SECONDS
        + abs(shape.slots - 4)
        + (shape.planes - 1)
        + abs(shape.tile - 2) / 2
    )


def test_the_fastest_shape_wins():
    """The slots, the layout, then the tile: each is the cheapest."""
    device = StandInDevice(cost=cost_of_shape)
    best = pass_tuning._fastest(N, device.tiles, device, PassShape._make)
    assert best == PassShape(N, slots=4, tile=2, planes=1, pad_shift=4)


@pytest.mark.parametrize(
    ("shares", "winner"),
    [((0.5,), 0), ((0.97,), None), ((0.9, 0.5), 1), ((0.5, 0.9), 0)],
)
def test_a_step_serves_only_where_it_beats_the_library_clearly(shares, winner):
    """The fastest of the steps raced wins, if by more than the rounds' noise."""
    choices = [Choice(Step.PASSES, PASS._replace(slots=2 << i)) for i in range(2)]
    steps = dict(zip(choices, shares, strict=False))
    steady = types.SimpleNamespace(plans=lambda: ["a plan"], on_library=lambda plan: 1)
    device = StandInDevice(cost=float)
    best = pass_tuning._winner(steps, steady, device)
    assert best == (LIBRARY if winner is None else choices[winner])
    assert device.released == [["a plan"]]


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
    """A malformed or stale entry, or one past the device's limits, is no choice."""
    device = StandInDevice(tmp_path / "tuning.json")
    device.widest = 2  # the widest tile, a candidate, no longer fits
    again = dataclasses.replace(PASSES, line=PASS._replace(slots=16))
    monkeypatch.setattr(pass_tuning, "_measured", functools.partial(measured_as, again))
    key = pass_tuning._cache_key(device, (N, N), 2, **FIELD)
    for changes, expected in (({}, PASSES), (broken, again)):
        entries = {key: {**pass_tuning._entry(PASSES), **changes}}
        cache = {"version": pass_tuning.CACHE_VERSION, "entries": entries}
        device.tuning_path().write_text(json.dumps(cache))
        pass_tuning._SETTLED.clear()
        assert choose(device) == expected


@pytest.mark.parametrize("why", ["forced", "uncached"])
def test_a_shape_is_measured_once_a_process(why, tmp_path, monkeypatch):
    """Forced or with no cache file, a shape is measured once, not every run."""
    device = StandInDevice(tmp_path / "tuning.json" if why == "forced" else None)
    if why == "forced":
        monkeypatch.setattr(
            pass_tuning, "_measured", functools.partial(measured_as, PASSES)
        )
        choose(device)  # an entry the forced process must not take
        pass_tuning._SETTLED.clear()
        monkeypatch.setenv(tuning_cache.FORCE_TUNING_VARIABLE, "1")
    else:
        monkeypatch.setattr(tuning_cache, "warn_unwritable", lambda *args: None)
    calls = []
    answer = functools.partial(measured_as, LIBRARY, calls=calls)
    monkeypatch.setattr(pass_tuning, "_measured", answer)
    assert choose(device) == choose(device) == LIBRARY
    assert calls == [(N, N)]


def test_the_library_steps_while_another_process_measures(tmp_path, monkeypatch):
    """No choice is made, nor kept, while the lock is another's."""
    device = StandInDevice(tmp_path / "tuning.json")
    (tmp_path / "tuning.lock").write_text("another process")
    monkeypatch.setattr(pass_tuning, "_measured", forbid)
    assert choose(device) is None
    assert not pass_tuning._SETTLED
