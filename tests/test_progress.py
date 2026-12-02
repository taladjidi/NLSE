import pytest
from NLSE import progress
from NLSE.progress import Pacer

FAKE_STEP_SECONDS = 0.01
FAKE_CHUNKS = [1, 10, 10, 4]


def paced(total):
    pacer, chunks, left = Pacer(), [], total
    while left:
        steps = pacer.next(left)
        pacer.record(steps, steps * FAKE_STEP_SECONDS)
        chunks.append(steps)
        left -= steps
    return chunks


def test_runs_hold_about_progress_seconds():
    assert paced(sum(FAKE_CHUNKS)) == FAKE_CHUNKS


def test_a_run_timed_at_zero_is_timed_at_the_clock_s_tick(monkeypatch):
    monkeypatch.setattr(progress, "CLOCK_RESOLUTION", 1e-3)
    pacer = Pacer()
    pacer.record(1, 0.0)
    assert pacer.next(10**12) == 100  # PROGRESS_SECONDS / 1e-3


def test_no_steps_left_raises():
    with pytest.raises(ValueError, match="no steps left"):
        Pacer().next(0)


def test_a_run_of_no_step_raises():
    with pytest.raises(ValueError, match="a step at least"):
        Pacer().record(0, 1.0)
