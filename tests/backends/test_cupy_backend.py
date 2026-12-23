"""CUPYBackend's own contracts: its captured loop and its plan's inverse."""

import functools

import numpy as np
import pytest
from NLSE.utils import __CUPY_AVAILABLE__

# A module-level skip, not a mark: the imports below need CuPy.
if not __CUPY_AVAILABLE__:
    pytest.skip("CuPy not available", allow_module_level=True)

import cupy as cp
from NLSE import Method, NLSE_1d
from NLSE.backends import cupy_backend
from NLSE.backends.cupy_backend import CUPYBackend

# Steps execute_loop takes: the fewest it captures (a warmup, then a capture).
CAPTURED_ITERS = 3
# The step's call execute_loop captures: the one after the warmup.
CAPTURED_CALL = 2
DOUBLING = 2  # what a step multiplies the field by
# The field after the failed loop, then one step on its stream: the warmup's
# doubling ran, the captured one never did.
DOUBLED_TWICE = DOUBLING**2
# Points of the field the steps double.
POINTS = 16
# A plane the plan transforms, and its axes.
PLANE = (8, 16)
PLANE_AXES = (-2, -1)
# A complex64 round trip's error, absolute: the field's values are at most sqrt(2).
ROUNDTRIP_ATOL = 1e-5
SEED = 1  # the random field's: any
# The paced run's lines, each with its own n2 (m^2/W), and their points.
MEMBER_N2 = (-1e-9, -2e-9, -3e-9, -4e-9)
LINE_POINTS = 256
PACED_STEPS = 12
PACED_DZ = 5e-5  # m, well within RK4's limit on this window
PACED_ALPHA = 20  # 1/m, the losses
PACED_POWER = 1.0  # W/m, a line's
PACED_WINDOW = 1e-2  # m
PACED_LENGTH = 1e-3  # m, the medium's
PACED_WAIST = 0.3  # of the half window, the input Gaussian's
# A backend's run_seconds, in s: every run 2 steps, and one run for all.
SHORT_RUNS = 0.0
LONG_RUNS = 1e9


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
    field *= DOUBLING


def step_failing_in_capture(field, calls):
    """Double field, then raise on the second call, the one captured."""
    doubling_step(field, calls)
    if len(calls) == CAPTURED_CALL:
        raise StepFailed


def step_invalidating_capture(field, calls):
    """Double field, then on the second call break the capture's rules and raise.

    Synchronizing a capturing stream is invalid: it invalidates the capture,
    so ending it raises too.
    """
    doubling_step(field, calls)
    if len(calls) == CAPTURED_CALL:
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
    """The step's own error comes out, and its stream runs work again.

    Left capturing, the stream would take the step into the capture and refuse
    to synchronize; left invalidated, it would refuse the step.
    """
    monkeypatch.setattr(RecordedStream, "made", [])
    monkeypatch.setattr(cp.cuda, "Stream", RecordedStream)
    field, calls = cp.ones(POINTS, cp.complex64), []
    with pytest.raises(StepFailed):
        CUPYBackend().execute_loop(lambda: step(field, calls), CAPTURED_ITERS)
    (stream,) = RecordedStream.made
    with stream:
        doubling_step(field, calls)
    stream.synchronize()
    np.testing.assert_array_equal(field.get(), DOUBLED_TWICE)


def plane_plan():
    """Return CUPYBackend's complex64 plan of PLANE, and a random field of it."""
    plan = CUPYBackend()._build_fft(PLANE, PLANE_AXES, np.dtype(np.complex64))[0]
    rng = np.random.default_rng(SEED)
    field = rng.random(PLANE) + 1j * rng.random(PLANE)
    return plan, cp.asarray(field.astype(np.complex64))


def test_the_plans_inverse_runs_in_place():
    """Forward then inverse in place leaves the field in its own array."""
    plan, field = plane_plan()
    expected = field.get()
    plan.fft(field, field)
    plan.ifft(field, field)
    np.testing.assert_allclose(field.get(), expected, rtol=0, atol=ROUNDTRIP_ATOL)


def test_the_plans_inverse_refuses_another_output():
    """An out other than the field is refused: the result would not land there."""
    plan, field = plane_plan()
    with pytest.raises(ValueError, match="in place"):
        plan.ifft(field, cp.empty_like(field))


@pytest.mark.parametrize(
    ("runs", "python_calls"),
    [((2, 2, 3), 3), ((2, 1), 3), ((3,), 2), ((2, 0, 2), 3)],
)
def test_a_loop_captures_its_graph_once(runs, python_calls):
    """Python calls the step to warm up and capture; a graph replays the rest."""
    field, calls = cp.ones(POINTS, cp.complex64), []
    loop = CUPYBackend().loop(functools.partial(doubling_step, field, calls))
    for n_steps in runs:
        loop.run(n_steps)
    assert len(calls) == python_calls
    np.testing.assert_array_equal(field.get(), DOUBLING ** sum(runs))


def counted_capture(captured, calls, stream, step_fn):
    """``cupy_backend._captured``, counting the call."""
    calls.append(None)
    return captured(stream, step_fn)


def paced_field():
    """Return the field of an RK4 run of lines with their own n2 on a HostStepper."""
    simu = NLSE_1d(
        alpha=PACED_ALPHA,
        power=PACED_POWER,
        window=PACED_WINDOW,
        n2=np.array(MEMBER_N2)[:, None],
        V=None,
        L=PACED_LENGTH,
        NX=LINE_POINTS,
        backend="CUPY",
    )
    x = np.linspace(-1, 1, LINE_POINTS)
    E = np.tile(np.exp(-((x / PACED_WAIST) ** 2)), (len(MEMBER_N2), 1)).astype(
        np.complex64
    )
    out = simu.out_field(E, PACED_STEPS * PACED_DZ, delta_z=PACED_DZ, method=Method.RK4)
    return out.get() if isinstance(out, cp.ndarray) else out


def test_a_paced_run_replays_one_graph(monkeypatch):
    """Cut into runs of 2 steps, a run captures once and gives the same field."""
    monkeypatch.setattr(CUPYBackend, "run_seconds", LONG_RUNS)
    whole = paced_field()
    calls = []
    counting = functools.partial(counted_capture, cupy_backend._captured, calls)
    monkeypatch.setattr(cupy_backend, "_captured", counting)
    monkeypatch.setattr(CUPYBackend, "run_seconds", SHORT_RUNS)
    cut = paced_field()
    assert len(calls) == 1
    np.testing.assert_array_equal(cut, whole)
