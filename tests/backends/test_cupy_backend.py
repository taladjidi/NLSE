"""CUPYBackend's own contracts: its captured loop and its plan's inverse."""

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
# A plane the plan transforms, and its axes.
PLANE = (8, 16)
PLANE_AXES = (-2, -1)
# A complex64 round trip's error, absolute: the field's values are at most sqrt(2).
ROUNDTRIP_ATOL = 1e-5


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


def plane_plan():
    """Return CUPYBackend's complex64 plan of PLANE, and a random field of it."""
    plan = CUPYBackend()._build_fft(PLANE, PLANE_AXES, np.dtype(np.complex64))[0]
    rng = np.random.default_rng(1)
    field = rng.random(PLANE) + 1j * rng.random(PLANE)
    return plan, cp.asarray(field.astype(np.complex64))


def test_the_plans_inverse_runs_in_place():
    """Forward then inverse in place returns the field, in its own array."""
    plan, field = plane_plan()
    expected = field.get()
    plan.fft(field, field)
    assert plan.ifft(field, field) is field
    np.testing.assert_allclose(field.get(), expected, rtol=0, atol=ROUNDTRIP_ATOL)


def test_the_plans_inverse_refuses_another_output():
    """An out other than the field is refused: the result would not land there."""
    plan, field = plane_plan()
    with pytest.raises(ValueError, match="in place"):
        plan.ifft(field, cp.empty_like(field))
