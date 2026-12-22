"""tuning_cache.measuring: the lock it takes is released on every way out."""

import functools
import math
import warnings

import pytest
from NLSE.backends import tuning_cache

LOCK = "step.lock"  # a lock file's name, beside the cache it guards
LABEL = "Test"  # the step tuned, as warn_unwritable names it
OTHER_HOLDER = "another process"  # a fresh lock's content, not this thread's token
WAIT = 5.0  # s, more than the stand-in clock's one look at the lock
MISSING_DIR = "missing"  # a directory never made: no lock can be made in it


class BlockFailed(Exception):
    """What the measuring block raises."""


def test_the_lock_is_released_when_the_block_raises(tmp_path):
    """The block's error comes out, the lock it held gone."""
    lock = tmp_path / LOCK
    with pytest.raises(BlockFailed):
        with tuning_cache.measuring(lock, LABEL) as held:
            assert held and lock.exists()
            raise BlockFailed
    assert not lock.exists()


def returning_from_the_block(lock):
    """Return from inside measuring's block, as a tuner whose cache answered."""
    with tuning_cache.measuring(lock, LABEL) as held:
        return held, lock.exists()


def test_the_lock_is_released_when_the_block_returns(tmp_path):
    """A return from the block releases the lock it held."""
    lock = tmp_path / LOCK
    assert returning_from_the_block(lock) == (True, True)
    assert not lock.exists()


def test_another_holders_lock_yields_false_and_stays(tmp_path):
    """This process may not measure, and the other's lock is left to it."""
    lock = tmp_path / LOCK
    lock.write_text(OTHER_HOLDER)
    with tuning_cache.measuring(lock, LABEL) as held:
        assert not held
    assert lock.read_text() == OTHER_HOLDER


def test_a_waiting_process_measures_once_the_lock_is_released(
    tmp_path, monkeypatch, capsys
):
    """It says once that it waits, then holds a lock of its own."""
    lock = tmp_path / LOCK
    lock.write_text(OTHER_HOLDER)
    released = functools.partial(release, lock)
    monkeypatch.setattr(tuning_cache.time, "sleep", released)
    with tuning_cache.measuring(lock, LABEL, wait=WAIT) as held:
        assert held and lock.read_text() != OTHER_HOLDER
    assert capsys.readouterr().out.count("waiting") == 1


def release(lock, _seconds):
    """Stand for a sleep in which the other holder is done."""
    lock.unlink()


def test_a_wait_is_bounded(tmp_path):
    """A lock still held past the wait is left to its holder."""
    lock = tmp_path / LOCK
    lock.write_text(OTHER_HOLDER)
    with tuning_cache.measuring(lock, LABEL, wait=tuning_cache.LOCK_POLL) as held:
        assert not held
    assert lock.read_text() == OTHER_HOLDER


def test_a_directory_without_a_lock_is_warned_of_unless_asked_not_to(tmp_path):
    """No lock can be made: the block may measure, warned by default only."""
    lock = tmp_path / MISSING_DIR / LOCK
    with pytest.warns(UserWarning, match="cannot be cached"):
        with tuning_cache.measuring(lock, LABEL) as held:
            assert held
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tuning_cache.measuring(lock, LABEL, warn=False) as held:
            assert held


def recorded_seconds(calls, seconds, candidate):
    """Record the call, and return the candidate's next seconds."""
    calls.append(candidate)
    return seconds[candidate].pop(0)


def test_best_times_keeps_the_least_in_alternating_order():
    """In order, then reversed; inf stays for a candidate that always fails."""
    calls = []
    seconds = {"a": [3.0, 1.0, 2.0], "b": [4.0, 5.0, 6.0], "c": [math.inf] * 3}
    measure = functools.partial(recorded_seconds, calls, seconds)
    best = tuning_cache.best_times(["a", "b", "c"], 3, measure)
    assert best == {"a": 1.0, "b": 4.0, "c": math.inf}
    assert calls == ["a", "b", "c", "c", "b", "a", "a", "b", "c"]


def test_a_stamped_entry_is_fresh_and_keeps_its_fields():
    """The timestamp added is the one ``fresh`` reads."""
    entry = tuning_cache.stamped({"a": 1})
    assert tuning_cache.fresh(entry)
    assert entry["a"] == 1
