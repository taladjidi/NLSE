from unittest.mock import patch

import numpy as np
import pytest
from NLSE import NLSE, progress
from NLSE.backends.cpu import CPUBackend
from NLSE.progress import Pacer

FAKE_STEP_SECONDS = 0.01
FAKE_CHUNKS = [2, 10, 10, 4]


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


@pytest.mark.parametrize(
    ("seconds", "left", "steps"),
    [(0.028, 100, 6), (10.0, 100, 2), (0.028, 1, 1)],
    ids=["odd rounded down", "slow step", "one left"],
)
def test_a_run_is_even_but_for_the_last(seconds, left, steps):
    """A run after two recorded steps is even, unless one step is left."""
    pacer = Pacer()
    pacer.record(2, seconds)
    assert pacer.next(left) == steps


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


def test_a_pacer_of_its_own_seconds():
    pacer = Pacer(1.0)
    pacer.record(1, FAKE_STEP_SECONDS)
    assert pacer.next(10**6) == 100


def test_a_run_is_paced_by_its_backend():
    simu = NLSE(
        alpha=20,
        power=1.0,
        window=1e-2,
        n2=-1e-9,
        V=None,
        L=1e-3,
        NX=32,
        NY=32,
        backend="CPU",
    )
    E = np.ones((32, 32), dtype=np.complex64)
    with patch.object(progress, "Pacer", wraps=progress.Pacer) as pacer:
        simu.out_field(E, 2e-4, delta_z=1e-4)
    pacer.assert_called_once_with(CPUBackend.run_seconds)
