"""Runs that share a backend: from two threads, and from a callback."""

import subprocess
import sys
from pathlib import Path

import helpers
import numpy as np
import pytest
from NLSE import NLSE
from NLSE.backends import get_backend, list_available_backends

SIDE = 64  # grid points a side of the in-process runs
STEP = 1e-4  # m, their step
STEPS = 3  # their number of steps
ROUND_OFF = 1e-7  # of the peak, complex64: MLX convolves only on a repeated propagator

# Run in a child Python: a race here is a segfault, which would take pytest down.
TWO_THREADS = """
import functools
import sys
import threading

import numpy as np
from helpers import fixed_choice, spy_open_segment
from NLSE import CNLSE, NLSE, Method, NLSE_1d, Splitting
from NLSE.backends import get_backend, pass_tuning

N, STEPS, STEP, ROUNDS, RTOL = 128, 100, 1e-4, 3, 1e-6
sys.setswitchinterval(1e-6)  # threads switch often enough to show a race
case, dtype, backend = sys.argv[1], np.dtype(sys.argv[2]), sys.argv[3]
method = Method.RK4 if case == "rk4" else Method.SPLIT_STEP
splitting = Splitting.STRANG if case == "coupled" else Splitting.LIE
nl_length = 1e-4 if case == "nonlocal" else 0


opened = []

if case == "passes":
    N, STEPS = 256, 50
    pass_tuning.choice = fixed_choice
    cls = type(get_backend(backend))
    cls.open_segment = functools.partialmethod(
        spy_open_segment, serve=cls.open_segment, taken=opened
    )


def build(power):
    kwargs = dict(alpha=20.0, power=power, window=4e-3, n2=-1.6e-9, V=None,
                  L=STEPS * STEP, NX=N, backend=backend,
                  nl_length=nl_length)
    if case == "line":
        return NLSE_1d(**kwargs)
    kwargs["NY"] = N
    if case == "coupled":
        return CNLSE(n12=-1e-10, **kwargs)
    return NLSE(**kwargs)


def run(simu):
    x = np.linspace(-1, 1, N)
    r_sq = x**2 if case == "line" else x**2 + x[:, None] ** 2
    beam = np.exp(-r_sq * 8).astype(dtype)
    field = np.stack([beam, beam]) if case == "coupled" else beam
    return simu.out_field(field, STEPS * STEP, STEP, splitting=splitting,
                          method=method, verbose=False)


def run_into(results, i, simu, barrier):
    barrier.wait()
    results[i] = run(simu)


solvers = [build(1.05), build(2.0)]
alone = [run(simu) for simu in solvers]
again = [run(simu) for simu in solvers]
exact = all(np.array_equal(a, b) for a, b in zip(alone, again))
for _ in range(ROUNDS):
    results = [None, None]
    barrier = threading.Barrier(2)
    threads = [
        threading.Thread(target=run_into, args=(results, i, simu, barrier))
        for i, simu in enumerate(solvers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for got, expected in zip(results, alone):
        assert got is not None, "a thread raised"
        tol = 0 if exact else RTOL * np.abs(expected).max()
        error = np.abs(got - expected).max()
        assert error <= tol, f"off by {error} (tolerance {tol})"
if case == "passes":
    assert opened and all(opened), f"the passes did not serve: {opened}"
"""

# In a child Python too: only a process's first run can show it, and it aborts.
FIRST_RUN = """
import sys
import threading

import numpy as np
from NLSE import NLSE
from NLSE.backends import get_backend

N, STEPS, STEP = 64, 3, 1e-4


def run_into(results):
    simu = NLSE(alpha=20.0, power=1.05, window=4e-3, n2=-1.6e-9, V=None,
                L=STEPS * STEP, NX=N, NY=N, backend=sys.argv[1])
    x = np.linspace(-1, 1, N)
    beam = np.exp(-(x**2 + x[:, None] ** 2) * 8).astype(np.complex64)
    results.append(simu.out_field(beam, STEPS * STEP, STEP, verbose=False))


# Loaded by one thread and first used by another, as when several start at once.
get_backend(sys.argv[1]).kernels
results = []
thread = threading.Thread(target=run_into, args=(results,))
thread.start()
thread.join()
assert results, "the thread raised"
run_into(results)
error = np.abs(results[0] - results[1]).max()
assert error <= 1e-6 * np.abs(results[1]).max(), f"off by {error}"
"""


@pytest.mark.untraced
@pytest.mark.parametrize("name", list_available_backends())
@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        ("split", "complex64"),
        ("line", "complex64"),
        ("rk4", "complex64"),
        ("coupled", "complex64"),
        ("nonlocal", "complex64"),
        ("passes", "complex64"),
        ("rk4", "complex128"),
        ("split", "complex128"),
    ],
)
def test_two_threads_share_one_backend(case, dtype, name):
    """Two solvers on one backend, run at once, give what each gives alone."""
    if case == "passes" and getattr(get_backend(name), "_fused_axis", None) is None:
        pytest.skip("this backend has no fused passes")
    if dtype == "complex128" and not get_backend(name).supports_double_precision():
        pytest.skip("the backend has no double precision")
    child = subprocess.run(
        [sys.executable, "-c", TWO_THREADS, case, dtype, name],
        capture_output=True,
        text=True,
        cwd=Path(helpers.__file__).parent,  # where the child finds helpers too
    )
    assert child.returncode == 0, child.stderr[-2000:]


@pytest.mark.untraced
@pytest.mark.parametrize("name", list_available_backends())
def test_kernels_loaded_by_one_thread_run_first_in_another(name):
    """A thread may be the first to run on kernels that another one loaded."""
    child = subprocess.run(
        [sys.executable, "-c", FIRST_RUN, name], capture_output=True, text=True
    )
    assert child.returncode == 0, child.stderr[-2000:]


class RecordingLock:
    """Stand for a backend's run lock, counting its holds and their depth."""

    def __init__(self):
        self.enters = self.exits = self.depth = 0

    def __enter__(self):
        """Count a hold taken."""
        self.enters += 1
        self.depth += 1

    def __exit__(self, *exc_info):
        """Count a hold let go."""
        self.exits += 1
        self.depth -= 1


def small_run(name, callback, callback_args=()):
    """Run a few steps of a small 2D NLSE on the backend."""
    simu = NLSE(
        alpha=20.0,
        power=1.05,
        window=4e-3,
        n2=-1.6e-9,
        V=None,
        L=STEPS * STEP,
        NX=SIDE,
        NY=SIDE,
        backend=name,
    )
    x = np.linspace(-1, 1, SIDE)
    beam = np.exp(-(x**2 + x[:, None] ** 2) * 8).astype(np.complex64)
    return simu.out_field(
        beam,
        STEPS * STEP,
        STEP,
        verbose=False,
        callback=callback,
        callback_args=callback_args,
    )


def check_held(simu, A, z, i, lock, calls):
    assert lock.depth == 1
    calls.append(i)


def fail(simu, A, z, i):
    raise RuntimeError("callback failed")


def do_nothing(simu, A, z, i):
    pass


def run_another(simu, A, z, i, name):
    small_run(name, do_nothing)


@pytest.mark.parametrize("name", list_available_backends())
def test_a_run_holds_its_backend_s_lock(monkeypatch, name):
    """The lock is held while the callbacks run, and let go on every way out."""
    lock, calls = RecordingLock(), []
    monkeypatch.setattr(get_backend(name), "run_lock", lock)
    small_run(name, check_held, (lock, calls))
    assert calls
    assert lock.depth == 0
    assert lock.enters == lock.exits > 0
    with pytest.raises(RuntimeError, match="callback failed"):
        small_run(name, fail)
    assert lock.depth == 0


@pytest.mark.parametrize("name", list_available_backends())
def test_a_callback_may_run_a_solver(name):
    """A run from a callback, in the same thread, leaves the outer run's field."""
    expected = small_run(name, do_nothing)
    got = small_run(name, run_another, (name,))
    np.testing.assert_allclose(got, expected, 0, ROUND_OFF * np.abs(expected).max())
