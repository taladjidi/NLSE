"""The Metal step's settings: measured once, cached, under a lock."""

import json
import math
from datetime import datetime, timedelta

import pytest
from NLSE._native import load_library

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.backends import metal_tuning
from NLSE.kernels.metal_step import device_name
from NLSE.utils import get_metal_tuning_cache_path

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

NY, NX = 32, 64
# What the fake measurement chooses: candidates, not the defaults.
FAKE_BEST = metal_tuning.Setting(16, 8)
# One day past the cache's lifetime.
STALE = metal_tuning.CACHE_LIFETIME + timedelta(days=1)


@pytest.fixture(autouse=True)
def fresh_contexts():
    """Forget the contexts kept, before and after each test."""
    metal_tuning.tuned_step.cache_clear()
    yield
    metal_tuning.tuned_step.cache_clear()


@pytest.fixture
def measures(monkeypatch):
    """Replace the measurement by one choosing ``FAKE_BEST``; yield its calls."""
    calls = []
    monkeypatch.setattr(
        metal_tuning, "_measure", lambda ny, nx: calls.append((ny, nx)) or FAKE_BEST
    )
    return calls


def entries() -> dict:
    """Return the cache file's entries."""
    return json.loads(get_metal_tuning_cache_path().read_text())["entries"]


def test_a_grid_is_measured_once_then_read(measures):
    """The first call measures and caches; the next reads the cache."""
    assert metal_tuning.setting(NY, NX) == FAKE_BEST
    assert len(entries()) == 1
    assert metal_tuning.setting(NY, NX) == FAKE_BEST
    assert measures == [(NY, NX)]


def test_a_stale_entry_is_measured_again(measures):
    """An entry older than the cache's lifetime is not used."""
    metal_tuning.setting(NY, NX)
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        entry["timestamp"] = (datetime.now() - STALE).isoformat(timespec="seconds")
    path.write_text(json.dumps(cache))
    metal_tuning.setting(NY, NX)
    assert len(measures) == 2


def test_an_unreadable_cache_is_measured_again(measures):
    """A cache file that is not JSON is ignored, then written anew."""
    get_metal_tuning_cache_path().write_text("{")
    assert metal_tuning.setting(NY, NX) == FAKE_BEST
    assert len(measures) == 1
    assert len(entries()) == 1


def test_force_tuning_measures_again(measures, monkeypatch):
    """``NLSE_FORCE_TUNING=1`` measures a grid the cache holds."""
    metal_tuning.setting(NY, NX)
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    metal_tuning.setting(NY, NX)
    assert len(measures) == 2


def test_a_grid_another_process_tunes_keeps_the_defaults(measures):
    """While another process holds the lock, nothing is measured or cached."""
    lock = get_metal_tuning_cache_path().with_name(metal_tuning.LOCK_NAME)
    lock.write_text("another-host 1 1")
    assert metal_tuning.setting(NY, NX) == metal_tuning.UNTUNED
    assert measures == []
    assert not get_metal_tuning_cache_path().exists()
    assert lock.read_text() == "another-host 1 1"


def test_the_tuned_step_uses_the_measured_values():
    """A real measurement picks candidates, and the context is made with them."""
    step = metal_tuning.tuned_step(NY, NX)
    assert step.coalesced_bytes in metal_tuning.COALESCED_BYTES
    assert step.queue_depth in metal_tuning.QUEUE_DEPTHS
    measured = metal_tuning.setting(NY, NX)
    assert (step.coalesced_bytes, step.queue_depth) == measured
    assert metal_tuning.tuned_step(NY, NX) is step


def test_an_entry_from_the_future_is_measured_again(measures):
    """A timestamp later than now, from a clock set back, is not trusted."""
    metal_tuning.setting(NY, NX)
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        entry["timestamp"] = (datetime.now() + STALE).isoformat(timespec="seconds")
    path.write_text(json.dumps(cache))
    metal_tuning.setting(NY, NX)
    assert len(measures) == 2


def test_a_grid_every_candidate_fails_on_is_not_cached(monkeypatch):
    """The defaults are used, nothing is stored, and the next call measures again.

    The queue depths are not timed once every ``coalescedMemory`` has failed.
    """
    timed = []
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda ny, nx, candidate: timed.append(candidate) or math.inf,
    )
    assert metal_tuning.setting(NY, NX) == metal_tuning.UNTUNED
    assert not get_metal_tuning_cache_path().exists()
    metal_tuning.setting(NY, NX)
    passes = metal_tuning.TUNE_PASSES * len(metal_tuning.COALESCED_BYTES)
    assert len(timed) == 2 * passes


def test_the_queue_depth_is_timed_at_the_fastest_coalesced_memory(monkeypatch):
    """Every ``coalescedMemory`` at the deepest queue, then every depth at the winner."""
    timed = []
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda ny, nx, candidate: timed.append(candidate) or fake_seconds(candidate),
    )
    best = metal_tuning._measure(NY, NX)
    assert best == FAKE_BEST
    coalesced = metal_tuning.TUNE_PASSES * len(metal_tuning.COALESCED_BYTES)
    depths = metal_tuning.TUNE_PASSES * len(metal_tuning.QUEUE_DEPTHS)
    assert len(timed) == coalesced + depths
    assert {c.queue_depth for c in timed[:coalesced]} == {metal_tuning.QUEUE_DEPTHS[-1]}
    assert {c.coalesced_bytes for c in timed[coalesced:]} == {FAKE_BEST.coalesced_bytes}


def fake_seconds(candidate) -> float:
    """Return a time least at ``FAKE_BEST``'s values, one per field."""
    return abs(candidate.coalesced_bytes - FAKE_BEST.coalesced_bytes) + abs(
        candidate.queue_depth - FAKE_BEST.queue_depth
    )
