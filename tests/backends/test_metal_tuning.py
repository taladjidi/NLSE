"""The Metal step's transform setting: measured once, cached, under a lock."""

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
# What the fake measurement chooses: one of the candidates, not VkFFT's own.
FAKE_BEST = 16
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
    assert metal_tuning.coalesced_bytes(NY, NX) == FAKE_BEST
    assert len(entries()) == 1
    assert metal_tuning.coalesced_bytes(NY, NX) == FAKE_BEST
    assert measures == [(NY, NX)]


def test_a_stale_entry_is_measured_again(measures):
    """An entry older than the cache's lifetime is not used."""
    metal_tuning.coalesced_bytes(NY, NX)
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        entry["timestamp"] = (datetime.now() - STALE).isoformat(timespec="seconds")
    path.write_text(json.dumps(cache))
    metal_tuning.coalesced_bytes(NY, NX)
    assert len(measures) == 2


def test_an_unreadable_cache_is_measured_again(measures):
    """A cache file that is not JSON is ignored, then written anew."""
    get_metal_tuning_cache_path().write_text("{")
    assert metal_tuning.coalesced_bytes(NY, NX) == FAKE_BEST
    assert len(measures) == 1
    assert len(entries()) == 1


def test_force_tuning_measures_again(measures, monkeypatch):
    """``NLSE_FORCE_TUNING=1`` measures a grid the cache holds."""
    metal_tuning.coalesced_bytes(NY, NX)
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    metal_tuning.coalesced_bytes(NY, NX)
    assert len(measures) == 2


def test_a_grid_another_process_tunes_keeps_vkffts_own(measures):
    """While another process holds the lock, nothing is measured or cached."""
    lock = get_metal_tuning_cache_path().with_name(metal_tuning.LOCK_NAME)
    lock.write_text("another-host 1 1")
    assert metal_tuning.coalesced_bytes(NY, NX) == metal_tuning.VKFFT_DEFAULT
    assert measures == []
    assert not get_metal_tuning_cache_path().exists()
    assert lock.read_text() == "another-host 1 1"


def test_the_tuned_step_uses_the_measured_value():
    """A real measurement picks a candidate, and the context is made with it."""
    step = metal_tuning.tuned_step(NY, NX)
    assert step.coalesced_bytes in metal_tuning.COALESCED_BYTES
    assert step.coalesced_bytes == metal_tuning.coalesced_bytes(NY, NX)
    assert metal_tuning.tuned_step(NY, NX) is step


def test_an_entry_from_the_future_is_measured_again(measures):
    """A timestamp later than now, from a clock set back, is not trusted."""
    metal_tuning.coalesced_bytes(NY, NX)
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        entry["timestamp"] = (datetime.now() + STALE).isoformat(timespec="seconds")
    path.write_text(json.dumps(cache))
    metal_tuning.coalesced_bytes(NY, NX)
    assert len(measures) == 2


def test_a_grid_every_candidate_fails_on_is_not_cached(monkeypatch):
    """VkFFT's own is used, nothing is stored, and the next call measures again."""
    timed = []
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda ny, nx, coalesced: timed.append(coalesced) or math.inf,
    )
    assert metal_tuning.coalesced_bytes(NY, NX) == metal_tuning.VKFFT_DEFAULT
    assert not get_metal_tuning_cache_path().exists()
    metal_tuning.coalesced_bytes(NY, NX)
    passes = metal_tuning.TUNE_PASSES * len(metal_tuning.COALESCED_BYTES)
    assert len(timed) == 2 * passes
