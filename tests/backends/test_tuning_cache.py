"""tuning_cache.measuring: the lock it takes is released on every way out."""

import warnings

import pytest
from NLSE.backends import tuning_cache

LOCK = "step.lock"  # a lock file's name, beside the cache it guards
LABEL = "Test"  # the step tuned, as warn_unwritable names it
OTHER_HOLDER = "another process"  # a fresh lock's content, not this thread's token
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
