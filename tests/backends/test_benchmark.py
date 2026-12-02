"""Tests for FFT auto-benchmarking system."""

import json
import platform
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import NLSE.backends as backends
import pytest
from NLSE.backends import (
    _ASSUMED_SPEED_ORDER,
    backends_by_speed,
    benchmark,
    fastest_backend_supporting,
    get_backend,
    list_available_backends,
)
from NLSE.utils import get_benchmark_cache_path, get_cache_dir

# A cache record written by hand, so each rejection below spoils one field of
# a record that is otherwise accepted.
CACHED_GRID = [256, 256]
CACHED_TIME_MS = 1.0  # ms, any positive time
# ms, times no benchmark can have measured (a hand-edited or broken cache).
IMPOSSIBLE_TIMES_MS = (float("nan"), 0.0, -1.0)
# Past load_benchmark_cache's limit, CACHE_MAX_AGE (30 days).
STALE_AGE_DAYS = 31
OLD_CACHE_VERSION = "2"
# The last version that held one grid's record as the whole file.
SINGLE_GRID_CACHE_VERSION = "3"
# Two grids asked for in turn: each should be measured once.
ALTERNATING_GRIDS = [(64, 64), (128, 128), (64, 64), (128, 128)]
# Grid sizes that are not two integers, each refused with a TypeError.
BAD_GRID_SIZES = [256, (256,), None, "256", (256.0, 256), (256, 256.0)]
OTHER_SYSTEM = "Plan9"
OTHER_PROCESSOR = "pdp11"
OTHER_GRID = (128, 128)  # not CACHED_GRID
# Available backends listed against the assumed speed order, slowest first, so
# that an order kept from this list rather than from the prior shows.
AGAINST_THE_PRIOR = ["CPU", "CL", "MLX", "CUPY"]
# The same backends in the prior's order, _ASSUMED_SPEED_ORDER.
BY_THE_PRIOR = ["CUPY", "MLX", "CL", "CPU"]
# A cache timing only the CPU: the CPU first, the others in the prior's order.
CPU_TIMED_FIRST = ["CPU", "CUPY", "MLX", "CL"]
# Three timed backends, ms, listed in neither the prior's order nor the times':
# the CPU, last in the prior, is the fastest. Ranked by time they come out BY_TIME.
THREE_LISTED = ["CL", "MLX", "CPU"]
THREE_TIMES_MS = {"CPU": 1.0, "MLX": 2.0, "CL": 3.0}
BY_TIME = ["CPU", "MLX", "CL"]
NOT_A_BACKEND = "NO_SUCH_BACKEND"
# The stand-in backend below allocates nothing, so any grid does.
LAZY_GRID = (8, 8)
LAZY_TRIALS = 3  # timed trials, each of which must wait on its own result
# s, what a stand-in clock reads for each of LAZY_TRIALS trials: their median,
# MEDIAN_TRIAL_S, is neither their mean, nor the first, nor the last.
TRIAL_S = (0.004, 0.001, 0.002)
MEDIAN_TRIAL_S = 0.002
MS_PER_S = 1000
# What get_fastest_backend says when no backend could be timed.
NO_BACKEND_WARNING = "No working backends found, falling back to CPU"


def valid_cache_record():
    """Return a cache record that load_benchmark_cache accepts.

    Returns:
        dict: Today's record, for this machine and the current cache version.
    """
    return {
        "version": benchmark.CACHE_VERSION,
        "timestamp": datetime.now().isoformat(),
        "grid_size": CACHED_GRID,
        "platform": {
            "system": platform.system(),
            "processor": platform.machine(),
            "python_version": platform.python_version(),
        },
        "results": {
            "CPU": {"time_ms": CACHED_TIME_MS},
        },
    }


def stand_in_clock():
    """Return a clock reading 0, then TRIAL_S's duration, for each trial in turn.

    Returns:
        SimpleNamespace: A stand-in for the ``time`` module, ``perf_counter`` only.
    """
    readings = [reading for trial in TRIAL_S for reading in (0.0, trial)]
    return SimpleNamespace(perf_counter=iter(readings).__next__)


def refuse_backend(name):
    """Stand in for ``_installed_backend``: no backend can be built.

    Raises:
        RuntimeError: Always.
    """
    raise RuntimeError(f"{name} cannot be built here")


def cache_file(record):
    """Return the cache file holding one record under ``CACHED_GRID``'s key.

    The key does not come from the record, so a record with a spoiled
    ``grid_size`` can still be written.

    Args:
        record (dict): A record, as ``valid_cache_record`` returns it.

    Returns:
        dict: The file, at the current cache version.
    """
    grid = "x".join(str(n) for n in CACHED_GRID)
    return {"version": benchmark.CACHE_VERSION, "grids": {grid: record}}


def write_cache(text):
    """Write raw text where the benchmark cache is read from.

    Args:
        text (str): File contents.
    """
    get_benchmark_cache_path().write_text(text)


class LazyBackend:
    """Stand-in backend whose transforms return a new array, as MLX's do."""

    def __init__(self):
        self.latest = object()  # the array the last transform returned
        self.stale = 0  # calls handed any other array
        self.waits = 0  # calls to synchronize

    def _seen(self, array):
        """Count the array if it is not the one last returned."""
        self.stale += array is not self.latest

    def allocate_field(self, shape, dtype):
        """Return the first array."""
        return self.latest

    def build_fft(self, shape, axes, dtype):
        """Return no plan: the transform below needs none."""
        return None

    def fft(self, array, plan):
        """Return a new array, leaving the one passed in as it was."""
        self._seen(array)
        self.latest = object()
        return self.latest

    ifft = fft

    def synchronize(self, array=None):
        """Record a wait and the array it was asked to wait on."""
        self._seen(array)
        self.waits += 1


class TestCacheDir:
    """Test that the cache directory lives outside the installed package."""

    def test_cache_dir_created(self, tmp_path, monkeypatch):
        """get_cache_dir() should create the directory if needed."""
        missing = tmp_path / "missing" / "cache"
        monkeypatch.setenv("NLSE_CACHE_DIR", str(missing))
        assert get_cache_dir() == missing
        assert missing.is_dir()

    def test_benchmark_cache_in_cache_dir(self):
        """Benchmark cache file should be inside the cache dir."""
        cache_dir = get_cache_dir()
        bench_path = get_benchmark_cache_path()
        assert bench_path.parent == cache_dir
        assert bench_path.name == "fft_benchmark.json"


class TestBenchmarkBackend:
    """Test benchmarking individual backends."""

    @pytest.mark.parametrize("backend_name", list_available_backends())
    def test_benchmark_each_available_backend(self, backend_name, monkeypatch):
        """Each backend is timed without a failure, its median trial reported in ms."""
        monkeypatch.setattr(benchmark, "time", stand_in_clock())
        time_ms = benchmark.benchmark_backend(backend_name, LAZY_GRID, LAZY_TRIALS)
        assert time_ms == MEDIAN_TRIAL_S * MS_PER_S

    def test_benchmark_times_what_the_transforms_return(self, monkeypatch):
        """Each transform is fed, and each trial waits on, the last result."""
        lazy = LazyBackend()
        monkeypatch.setattr("NLSE.backends._installed_backend", lambda name: lazy)
        monkeypatch.setattr(benchmark, "time", stand_in_clock())
        time_ms = benchmark.benchmark_backend("LAZY", LAZY_GRID, LAZY_TRIALS)
        assert time_ms == MEDIAN_TRIAL_S * MS_PER_S
        assert lazy.stale == 0
        assert lazy.waits >= LAZY_TRIALS

    def test_benchmark_times_the_backend_it_names(self, monkeypatch):
        """NLSE_BACKEND does not change the backend a timing is recorded under."""
        monkeypatch.setenv("NLSE_BACKEND", NOT_A_BACKEND)
        monkeypatch.setattr(benchmark, "time", stand_in_clock())
        time_ms = benchmark.benchmark_backend("CPU", LAZY_GRID, LAZY_TRIALS)
        assert time_ms == MEDIAN_TRIAL_S * MS_PER_S, "the override replaced the CPU"

    def test_benchmark_invalid_backend(self):
        """Test that invalid backend returns None."""
        time_ms = benchmark.benchmark_backend("INVALID", (256, 256), num_trials=3)
        assert time_ms is None


class TestBenchmarkAll:
    """Test benchmarking all backends at once."""

    def test_benchmark_all_backends(self):
        """Test benchmarking all available backends."""
        results = benchmark.benchmark_all_backends((256, 256))

        # Check structure
        assert "version" in results
        assert "timestamp" in results
        assert "grid_size" in results
        assert "platform" in results
        assert "results" in results

        # Check CPU is present and working
        assert "CPU" in results["results"]
        assert results["results"]["CPU"]["time_ms"] > 0

        # Check every available backend is recorded
        assert set(results["results"]) == set(list_available_backends())


class TestGetFastestBackend:
    """Test automatic selection of fastest backend."""

    def test_get_fastest_backend(self):
        """The backend picked is the first of those the cache ranks by time."""
        grid = tuple(CACHED_GRID)
        fastest = benchmark.get_fastest_backend(grid, force_benchmark=True)
        assert fastest == backends_by_speed(grid)[0]

    @pytest.mark.parametrize("grid_size", BAD_GRID_SIZES)
    def test_a_grid_size_that_is_not_two_integers_raises(self, grid_size):
        """A wrongly typed grid size is refused by name, not crashed on."""
        with pytest.raises(TypeError, match="grid_size must be a tuple of two"):
            benchmark.get_fastest_backend(grid_size=grid_size)


@pytest.mark.parametrize("name", ["CPU", "auto", "CUPY"])
@pytest.mark.parametrize("grid_size", BAD_GRID_SIZES)
def test_get_backend_refuses_a_grid_size_that_is_not_two_integers(
    monkeypatch, name, grid_size
):
    """Named, auto or falling back from a missing backend, all refuse it."""
    monkeypatch.delenv("NLSE_BACKEND", raising=False)
    # CUPY uninstalled, so its name takes the fallback path on every machine.
    monkeypatch.setattr(backends, "_CUPY_AVAILABLE", False)
    with pytest.raises(TypeError, match="grid_size must be a tuple of two"):
        get_backend(name, grid_size=grid_size)


class TestCachePersistence:
    """Test benchmark caching functionality."""

    def test_cache_creation(self):
        """Test that benchmark results are cached."""
        cache_path = get_benchmark_cache_path()

        # Empty at the start: conftest gives each test a cache of its own
        assert not cache_path.exists()

        # Run benchmark
        fastest = benchmark.get_fastest_backend((256, 256), force_benchmark=True)

        # Check cache was created
        assert cache_path.exists()

        # Verify cache content
        with open(cache_path) as f:
            cache = json.load(f)

        record = cache["grids"]["256x256"]
        assert backends_by_speed((256, 256))[0] == fastest
        assert record["grid_size"] == [256, 256]

    def test_cache_reuse(self, monkeypatch):
        """A cached call answers without benchmarking again."""
        fastest1 = benchmark.get_fastest_backend((256, 256), force_benchmark=True)

        ran = []
        measure = benchmark.benchmark_all_backends

        def spy(*args, **kwargs):
            ran.append(args)
            return measure(*args, **kwargs)

        monkeypatch.setattr(benchmark, "benchmark_all_backends", spy)

        fastest2 = benchmark.get_fastest_backend((256, 256), force_benchmark=False)
        assert fastest2 == fastest1
        assert not ran, "the cached call re-benchmarked instead of reading the cache"

        # And the spy does fire when a benchmark is genuinely asked for, so
        # the assertion above cannot pass by having patched the wrong name.
        benchmark.get_fastest_backend((256, 256), force_benchmark=True)
        assert ran, "patched a name get_fastest_backend does not call"

    def test_cache_invalidation(self):
        """Test cache invalidation."""
        cache_path = get_benchmark_cache_path()

        # Create cache
        benchmark.get_fastest_backend((256, 256), force_benchmark=True)
        assert cache_path.exists()

        # Invalidate
        benchmark.invalidate_cache()
        assert not cache_path.exists()

    def test_another_grid_is_added_beside_the_first(self):
        """A second grid size is measured and kept beside the first."""
        benchmark.get_fastest_backend((256, 256), force_benchmark=True)
        benchmark.get_fastest_backend((512, 512), force_benchmark=False)
        assert benchmark.load_benchmark_cache((256, 256))["grid_size"] == [256, 256]
        assert benchmark.load_benchmark_cache((512, 512))["grid_size"] == [512, 512]

    def test_alternating_grids_are_each_measured_once(self, monkeypatch):
        """Two grids asked for in turn do not evict each other's record."""
        spy = Mock(wraps=benchmark.benchmark_all_backends)
        monkeypatch.setattr(benchmark, "benchmark_all_backends", spy)
        for grid in ALTERNATING_GRIDS:
            benchmark.get_fastest_backend(grid)
        assert spy.call_count == len(set(ALTERNATING_GRIDS))


class TestCacheLoading:
    """Test cache loading and validation."""

    def test_load_nonexistent_cache(self):
        """Test loading cache when it doesn't exist."""
        cache = benchmark.load_benchmark_cache(CACHED_GRID)
        assert cache is None

    def test_load_valid_cache(self):
        """A record saved is the record loaded."""
        record = valid_cache_record()
        benchmark.save_benchmark_cache(record)
        assert benchmark.load_benchmark_cache(CACHED_GRID) == record

    def test_load_corrupted_cache(self):
        """Test that corrupted cache is handled gracefully."""
        cache_path = get_benchmark_cache_path()

        # Write invalid JSON
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            f.write("invalid json {{{")

        # Should return None
        cache = benchmark.load_benchmark_cache(CACHED_GRID)
        assert cache is None

    def test_load_hand_written_cache(self):
        """The record the rejections below each spoil one field of is accepted."""
        record = valid_cache_record()
        write_cache(json.dumps(cache_file(record)))
        assert benchmark.load_benchmark_cache(CACHED_GRID) == record

    @pytest.mark.parametrize(
        "written",
        [
            {"system": OTHER_SYSTEM, "processor": platform.machine()},
            {"system": platform.system(), "processor": OTHER_PROCESSOR},
            OTHER_SYSTEM,
        ],
        ids=["another_machine", "another_processor", "not_an_object"],
    )
    def test_load_rejects_another_platform(self, written):
        """A cache is a statement about the machine that wrote it."""
        record = valid_cache_record()
        record["platform"] = written
        write_cache(json.dumps(cache_file(record)))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None

    def test_load_rejects_a_stale_cache(self):
        """Older than 30 days is measured again."""
        record = valid_cache_record()
        written = datetime.now() - timedelta(days=STALE_AGE_DAYS)
        record["timestamp"] = written.isoformat()
        write_cache(json.dumps(cache_file(record)))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None

    def test_load_rejects_an_older_version(self):
        """A cache from before a change to what it timed is not believed."""
        written = {**cache_file(valid_cache_record()), "version": OLD_CACHE_VERSION}
        write_cache(json.dumps(written))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None

    def test_a_single_grid_file_is_ignored_and_replaced(self, monkeypatch):
        """The file of one record that version 3 wrote is no cache, not a crash."""
        record = {**valid_cache_record(), "version": SINGLE_GRID_CACHE_VERSION}
        write_cache(json.dumps(record))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None
        measured = valid_cache_record()
        monkeypatch.setattr(
            benchmark, "benchmark_all_backends", Mock(return_value=measured)
        )
        assert benchmark.get_fastest_backend(tuple(CACHED_GRID)) == "CPU"
        assert benchmark.load_benchmark_cache(CACHED_GRID) == measured

    @pytest.mark.parametrize(
        "text",
        ["null", "42", '"version timestamp"', '["version", "timestamp"]', "{}"],
        ids=["null", "number", "string", "list", "no_keys"],
    )
    def test_load_rejects_valid_json_of_the_wrong_shape(self, text):
        """Valid JSON that is not a record is refused, not raised on."""
        write_cache(text)
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None

    @pytest.mark.parametrize(
        "field, value",
        [
            ("grid_size", 256),
            ("grid_size", None),
            ("grid_size", ["256", "256"]),
            ("results", ["CPU"]),
            ("results", {"CPU": "fast"}),
            ("results", {"CPU": {"time_ms": "1.0"}}),
            ("timestamp", 0),
            ("timestamp", "yesterday"),
            ("timestamp", datetime.now(timezone.utc).isoformat()),
            ("version", 2),
        ],
        ids=lambda value: json.dumps(value)[:24],
    )
    def test_a_wrong_typed_field_is_no_cache(self, field, value):
        """One field of another type: no cache, and backend selection goes on."""
        record = valid_cache_record()
        record[field] = value
        write_cache(json.dumps(cache_file(record)))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None
        assert backends_by_speed(tuple(CACHED_GRID)) == sorted(
            list_available_backends(), key=_ASSUMED_SPEED_ORDER.index
        )

    def test_a_cache_at_another_grid_is_not_believed(self, monkeypatch):
        """A cache entry measured at another grid is not believed."""
        monkeypatch.setattr(
            "NLSE.backends.list_available_backends", lambda: AGAINST_THE_PRIOR
        )
        write_cache(json.dumps(cache_file(valid_cache_record())))
        assert backends_by_speed(OTHER_GRID) == BY_THE_PRIOR

    def test_untimed_backends_follow_the_prior(self, monkeypatch):
        """Backends the cache has no time for come after it, in the prior's order."""
        monkeypatch.setattr(
            "NLSE.backends.list_available_backends", lambda: AGAINST_THE_PRIOR
        )
        write_cache(json.dumps(cache_file(valid_cache_record())))
        assert backends_by_speed(tuple(CACHED_GRID)) == CPU_TIMED_FIRST

    def test_timed_backends_are_ranked_fastest_first(self, monkeypatch):
        """Measured times, not the prior, order the backends and pick the first."""
        monkeypatch.setattr(
            "NLSE.backends.list_available_backends", lambda: THREE_LISTED
        )
        results = {name: {"time_ms": time} for name, time in THREE_TIMES_MS.items()}
        record = {**valid_cache_record(), "results": results}
        write_cache(json.dumps(cache_file(record)))
        assert backends_by_speed(tuple(CACHED_GRID)) == BY_TIME
        fastest = fastest_backend_supporting(lambda _: True, tuple(CACHED_GRID))
        assert fastest is not None
        assert fastest.name == BY_TIME[0]

    @pytest.mark.parametrize(
        ("installed", "measured"),
        [(["CPU"], False), (["CPU", "CL"], True)],
        ids=["same backends", "one more backend"],
    )
    def test_a_cache_is_believed_for_the_backends_it_timed(
        self, installed, measured, monkeypatch
    ):
        """A record that timed other backends than the installed ones is redone."""
        record = valid_cache_record()  # times CPU alone
        write_cache(json.dumps(cache_file(record)))
        monkeypatch.setattr("NLSE.backends.list_available_backends", lambda: installed)
        ran = Mock(return_value=record)
        monkeypatch.setattr(benchmark, "benchmark_all_backends", ran)
        assert benchmark.get_fastest_backend(tuple(CACHED_GRID)) == "CPU"
        assert ran.called is measured

    @pytest.mark.parametrize("impossible_ms", IMPOSSIBLE_TIMES_MS)
    def test_an_impossible_time_ranks_as_untimed(self, monkeypatch, impossible_ms):
        """A NaN, zero or negative time sorts after the timed backends, not first."""
        monkeypatch.setattr(
            "NLSE.backends.list_available_backends", lambda: ["MLX", "CPU"]
        )
        results = {
            "CPU": {"time_ms": CACHED_TIME_MS},
            "MLX": {"time_ms": impossible_ms},
        }
        write_cache(
            json.dumps(cache_file({**valid_cache_record(), "results": results}))
        )
        assert backends_by_speed(tuple(CACHED_GRID)) == ["CPU", "MLX"]

    def test_a_cache_that_timed_nothing_is_measured_again(self, monkeypatch):
        """Every benchmark failed last time: the record answers nothing."""
        record = valid_cache_record()
        untimed = {**record, "results": {"CPU": {"time_ms": None}}}
        write_cache(json.dumps(cache_file(untimed)))
        monkeypatch.setattr("NLSE.backends.list_available_backends", lambda: ["CPU"])
        ran = Mock(return_value=record)
        monkeypatch.setattr(benchmark, "benchmark_all_backends", ran)
        assert benchmark.get_fastest_backend(tuple(CACHED_GRID)) == "CPU"
        ran.assert_called_once()

    def test_an_unusable_cache_directory_is_no_cache(self, tmp_path, monkeypatch):
        """A cache directory that cannot be made stops neither a read nor a write."""
        blocker = tmp_path / "a_file"
        blocker.write_text("")
        monkeypatch.setenv("NLSE_CACHE_DIR", str(blocker))
        assert benchmark.load_benchmark_cache(CACHED_GRID) is None
        benchmark.save_benchmark_cache(valid_cache_record())
        assert blocker.read_text() == ""

    def test_a_failed_write_keeps_the_previous_cache(self):
        """The cache is replaced whole or not at all."""
        record = valid_cache_record()
        write_cache(json.dumps(cache_file(record)))
        benchmark.save_benchmark_cache({**record, "timestamp": object()})
        assert benchmark.load_benchmark_cache(CACHED_GRID) == record
        assert list(get_cache_dir().iterdir()) == [get_benchmark_cache_path()]


class TestFallbackBehavior:
    """Test graceful fallback on benchmark failures."""

    def test_fallback_on_all_backends_fail(self, monkeypatch):
        """With no backend timed, the CPU is picked, and the user is told."""
        said = []
        monkeypatch.setattr("NLSE.backends._installed_backend", refuse_backend)
        monkeypatch.setattr(benchmark, "say", said.append)
        fastest = benchmark.get_fastest_backend(LAZY_GRID, force_benchmark=True)
        assert fastest == "CPU"
        assert any(NO_BACKEND_WARNING in line for line in said), said


class TestIntegration:
    """Integration tests for the benchmarking system."""

    def test_full_workflow(self):
        """Test complete workflow from benchmark to cache to reuse."""
        cache_path = get_benchmark_cache_path()

        # Step 1: Empty at the start: conftest gives each test a cache of its own
        assert not cache_path.exists()

        # Step 2: Get fastest backend (should benchmark)
        fastest1 = benchmark.get_fastest_backend((256, 256))
        assert cache_path.exists()

        # Step 3: Get again (should use cache)
        fastest2 = benchmark.get_fastest_backend((256, 256))
        assert fastest1 == fastest2

        # Step 4: Force re-benchmark
        fastest3 = benchmark.get_fastest_backend((256, 256), force_benchmark=True)
        assert fastest3 in list_available_backends()  # Valid backend returned

        # Step 5: Invalidate
        benchmark.invalidate_cache()
        assert not cache_path.exists()

    def test_benchmark_results_structure(self):
        """Test that benchmark results have correct structure."""
        results = benchmark.benchmark_all_backends((256, 256))

        # Validate structure
        assert isinstance(results, dict)
        assert "version" in results
        assert "timestamp" in results
        assert "grid_size" in results
        assert "platform" in results
        assert "results" in results

        # Validate platform info
        assert "system" in results["platform"]
        assert "processor" in results["platform"]
        assert "python_version" in results["platform"]

        # Validate results for each backend
        for _backend_name, data in results["results"].items():
            assert "time_ms" in data
            assert set(data) == {"time_ms"}
            if data["time_ms"] is not None:
                assert data["time_ms"] > 0
