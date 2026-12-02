"""CUPYBackend's own contracts: its captured loop."""

import numpy as np
import pytest
from NLSE.utils import __CUPY_AVAILABLE__

# A module-level skip, not a mark: the imports below need CuPy.
if not __CUPY_AVAILABLE__:
    pytest.skip("CuPy not available", allow_module_level=True)

import cupy as cp
from NLSE.backends.cupy_backend import CUPYBackend

# Steps execute_loop takes: the fewest it captures (a warmup, then a capture).
CAPTURED_ITERS = 3
# Points of the field the steps double.
POINTS = 16


class StepFailed(Exception):
    """What a failing step raises: the error execute_loop must let out."""


class RecordedStream(cp.cuda.Stream):
    """``cp.cuda.Stream``, each one made kept in ``made``."""

    made: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        RecordedStream.made.append(self)


def doubling_step(field, calls):
    """Double field in place, counting the call."""
    calls.append(None)
    field *= 2


def step_failing_in_capture(field, calls):
    """Double field, then raise on the second call, the one captured."""
    doubling_step(field, calls)
    if len(calls) == 2:
        raise StepFailed


def step_invalidating_capture(field, calls):
    """Double field, then on the second call break the capture's rules and raise.

    Synchronizing a capturing stream is invalid: it invalidates the capture,
    so ending it raises too.
    """
    doubling_step(field, calls)
    if len(calls) == 2:
        try:
            cp.cuda.get_current_stream().synchronize()
        except cp.cuda.runtime.CUDARuntimeError as e:
            raise StepFailed from e
        raise AssertionError("synchronizing a capturing stream did not fail")


@pytest.mark.parametrize(
    "step",
    [step_failing_in_capture, step_invalidating_capture],
    ids=["python error", "invalidated capture"],
)
def test_a_step_raising_in_capture_ends_it_and_raises(monkeypatch, step):
    """The step's error comes out, its stream no longer capturing, CUDA usable."""
    monkeypatch.setattr(RecordedStream, "made", [])
    monkeypatch.setattr(cp.cuda, "Stream", RecordedStream)
    field, calls = cp.ones(POINTS, cp.complex64), []
    with pytest.raises(StepFailed):
        CUPYBackend().execute_loop(lambda: step(field, calls), CAPTURED_ITERS)
    assert [s.is_capturing() for s in RecordedStream.made] == [False]
    cp.cuda.runtime.deviceSynchronize()
    calls.clear()
    CUPYBackend().execute_loop(lambda: doubling_step(field, calls), CAPTURED_ITERS)
    np.testing.assert_array_equal(field.get(), 2.0**4)
