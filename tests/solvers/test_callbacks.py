"""The built-in callbacks work on every backend, not only the CPU one."""

import functools
import math
import subprocess
import sys
import warnings
from unittest.mock import Mock

import numpy as np
import pytest
from helpers import (
    AVAILABLE_BACKENDS,
    METAL_LAUNCH_ATOL,
    METAL_PASSES_ATOL,
    Ahead,
)
from NLSE import (
    GPE,
    NLSE,
    Method,
    Splitting,
    adapt_delta_z,
    adapt_delta_z_to_error,
    callbacks,
    norm,
    progress,
    sample,
)
from NLSE.backends.backend import Backend
from NLSE.solvers.nlse import YOSHIDA_SPAN
from NLSE.solvers.step_size import LOSS_PER_STEP_LIMIT
from scipy.constants import c, epsilon_0

N = 32
WAIST = 2.23e-3
L = 1e-3
DELTA_Z = 1e-4
SAVE_EVERY = 2
SLOTS = round(L / DELTA_Z) // SAVE_EVERY + 2
# Two callbacks' steps_ahead: a run takes the fewer, 3, between calls.
STEPS_AHEAD = (3, 5)
# The calls of a run of L / DELTA_Z = 10 steps, 3 a run: after steps 3, 6, 9
# and the last, 10, so i (the steps before) 2, 5, 8 and 9.
STEPS_AHEAD_CALLS = [2, 5, 8, 9]
RUN_STEPS = 10  # L / DELTA_Z
TURN_PAST_ROWS = 44  # points past one block, rows of the turned plane's source
TURN_PAST_COLUMNS = 9  # points past two blocks, its columns
TURN_SHIFT = -1.3e-5  # chi's size, dimensionless, subtracted while turning
# Turns a plane of three blocks of rows, so over threads, while Python exits.
TURN_AT_EXIT = """
import atexit
import numpy as np
from NLSE import callbacks

def turn(plane, turned):
    callbacks._turn(plane, 0.0, turned)
    print(np.array_equal(turned, plane.T))

rows = 3 * callbacks.TURN_BLOCK
atexit.register(turn, np.arange(2.0 * rows).reshape(2, rows), np.empty((rows, 2)))
"""
# Each scheme a run of steps ahead steps as a step a call does.
AHEAD_SCHEMES = {
    "lie": {"splitting": Splitting.LIE},
    "strang": {"splitting": Splitting.STRANG},
    "yoshida": {"splitting": Splitting.YOSHIDA},
    "rk4": {"method": Method.RK4},
}
# A callback halving the step after the call of this i, runs of HALVING_RUN
# steps: 4 steps of DELTA_Z, then the 6 DELTA_Z left in 12 halves, 4 a run, so
# calls at i 3, 7, 11 and 15 of 16 steps.
HALVE_AFTER = 3
HALVING_RUN = 4
HALVING_CALLS = [3, 7, 11, 15]
HALVING_STEPS = 16
# A backend's recording against the CPU's, values compared (phase included),
# over the CPU's peak: measured 1.5e-6 at most (sample on MLX), so 10 times it.
CALLBACK_VS_CPU_PEAK_FRACTION = 2e-5
# Each step a run in launches is checked on: the backend, the Metal setting pinned
# (coalesced bytes, fused columns; None where no tuner chooses) and the tolerance
# over the peak. MLX's tuner would take either of its two by chance.
LAUNCH_STEPS = {name: (name, None, 0) for name in AVAILABLE_BACKENDS if name != "MLX"}
if "MLX" in AVAILABLE_BACKENDS:
    LAUNCH_STEPS["MLX-fft"] = ("MLX", (0, 0), METAL_LAUNCH_ATOL)
    LAUNCH_STEPS["MLX-passes"] = ("MLX", (16, 8), METAL_PASSES_ATOL)

BASE = {
    "alpha": 0.0,
    "power": 1.05,
    "window": 4 * WAIST,
    "n2": -1.6e-9,
    "V": None,
    "L": L,
    "NX": N,
    "NY": N,
    "Isat": 10e4,
}

# The uniform field the closed-form checks below use, in W/m^2: three
# saturation intensities.
INTENSITY = 3 * BASE["Isat"]
# adapt_delta_z steps by this fraction of the nonlinear length 1/(k dn), as
# its docstring and adapt_delta_z_to_error's say.
NONLINEAR_LENGTH_FRACTION = 1 / 12
# adapt_delta_z_to_error: Strang splitting is second order, so its local error
# goes as step**3. The trial error is the tolerance over 2**3, so the rule asks
# for twice the step, times the safety factor: 1.8, inside the bounds.
STRANG_ORDER = 2
TOLERANCE = 1e-2
TRIAL_ERROR = TOLERANCE / 2**3
SAFETY = 0.9
BOUNDS = (0.5, 2.0)
# The step handed in is this many times below the solver's own ceiling, and
# the floor this many times below the step, so neither binds.
CEILING_MARGIN = 4
# Relative tolerances of the two closed-form checks below. Measured worst
# cases over CPU and MLX: 0 (exact) and 1.3e-5.
STEP_RTOL = 1e-5
RULE_RTOL = 1e-4
# A loss in 1/m whose step ceiling, LOSS_PER_STEP_LIMIT / (2 alpha) = 2.5e-5 m,
# is below the twelfth of the nonlinear length at INTENSITY, 8.6e-5 m.
CAPPING_ALPHA = 1e3
# Relative tolerance of norm against N**2 |A|^2: float32 sum of N**2 equal
# terms, measured 9.3e-8 on CPU and MLX. Dropping a quadrature misses by 0.2.
NORM_RTOL = 1e-6
# Unequal real and imaginary parts: a callback that keeps one of them, swaps
# them or conjugates the field gives another value.
QUADRATURES = 1 + 2j
# adapt_delta_z_to_error's default floor, as a fraction of L (callbacks.py
# docstring: "a hundred thousandth of the medium length").
DEFAULT_FLOOR_FRACTION = 1e-5
# A condensate for the solver without a medium length: atoms, window in m,
# interaction in J m^2, run in s. Any that leaves the floor under the cap.
GPE_ATOMS = 1e4
GPE_WINDOW = 1e-4
GPE_G = 1e-16
GPE_RUN = 1e-2
GPE_STEPS = 4
# The step in force, in units of that floor: its BOUNDS[0] shrink lands below
# the floor, so the floor is what comes back.
ABOVE_FLOOR = 1.5
# Relative error a trial reports to shrink by BOUNDS[0]: far above TOLERANCE.
LARGE_ERROR = 1.0
# adapt_delta_z_to_error measures on the steps i with i % CADENCE == 0: of the
# first CADENCE_STEPS, these. Each measure is two trials, the whole step and its
# halves (callbacks.py). The controller does not read z, in m.
CADENCE = 3
CADENCE_STEPS = 7
MEASURED_STEPS = [0, 3, 6]
TRIALS_PER_MEASURE = 2
ANY_Z = 0.0


# An RK4 run a controller used to push past RK4's bound: beam waist and length
# in m, starting step in m, grid points. From the step doubled once, 2e-4 m,
# the run returned NaN (bound 1.7e-4 m, measured on CPU).
RK4_WAIST = 1e-3
RK4_LENGTH = 1e-2
RK4_START = 1e-4
RK4_N = 64
SCHEMES = [
    (Method.SPLIT_STEP, Splitting.LIE),
    (Method.SPLIT_STEP, Splitting.YOSHIDA),
    (Method.RK4, Splitting.LIE),
]
# A run every scheme's limit binds on: a uniform potential, as an index, that
# puts RK4's bound under the split-step limit (7.0e-4 against 7.8e-4 m,
# 4.6e-4 under Yoshida; measured), a field in W/m^2 whose nonlinear length is
# metres, a length and a first step in m.
BINDING_V = -1e-3
BINDING_INTENSITY = 1.0
BINDING_LENGTH = 1e-2
BINDING_START = 1e-6


def limit_of(simu, field, scheme):
    """Return the step limit of a scheme, from the limits themselves."""
    method, splitting = scheme
    if method == Method.RK4:
        return simu._rk4_max_dz(field)
    span = YOSHIDA_SPAN if splitting == Splitting.YOSHIDA else 1.0
    return simu._split_step_max_dz(field) / span


def _buffers():
    """Return one output buffer per callback, keyed by name."""
    return {
        "sample": np.zeros((SLOTS, N, N), dtype=np.complex64),
        "norm": np.zeros(SLOTS),
    }


CALLBACKS = {"sample": sample, "norm": norm}


def uniform_field(intensity):
    """Return a uniform field of the given intensity on the module's grid.

    Args:
        intensity (float): Intensity ``c eps0 |A|^2 / 2`` in W/m^2.

    Returns:
        np.ndarray: The field in V/m, complex64.
    """
    amplitude = np.sqrt(2 * intensity / (c * epsilon_0))
    return np.full((N, N), amplitude, dtype=np.complex64)


def _run(backend_name, which):
    """Propagate with one built-in callback and return what it recorded.

    Args:
        backend_name (str): Backend to run on.
        which (str): Which built-in callback to pass.

    Returns:
        np.ndarray: The buffer the callback filled.
    """
    simu = NLSE(backend=backend_name, **BASE)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    buffer = _buffers()[which]
    simu.out_field(
        field,
        L,
        verbose=False,
        plot=False,
        delta_z=DELTA_Z,
        callback=CALLBACKS[which],
        callback_args=(SAVE_EVERY, buffer),
    )
    return buffer


def _keep_host_field(simu, A, z, i, kept):
    """Keep ``simu.to_numpy(A)`` of each step."""
    kept.append(simu.to_numpy(A))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_to_numpy_copies_a_callback_field_to_the_host(backend_name):
    """Each step's copy is a complex NumPy array the later steps leave alone."""
    simu = NLSE(**BASE, backend=backend_name)
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    kept: list = []
    out = simu.out_field(
        simu._backend.from_numpy(beam),
        L,
        delta_z=DELTA_Z,
        verbose=False,
        normalize=False,
        callback=_keep_host_field,
        callback_args=(kept,),
    )
    assert len(kept) > 1
    # A device array in, so a device array out: the copy is the run's result,
    # which the last callback saw.
    result = simu.to_numpy(out)
    assert type(result) is np.ndarray
    np.testing.assert_array_equal(kept[-1], result)
    for field in kept:
        assert type(field) is np.ndarray
        assert field.dtype == np.complex64
        assert field.shape == (N, N)
    # The nonlinear phase grows with z: a step that aliased the live field
    # would equal the last one.
    assert not np.array_equal(kept[0], kept[-1])
    # Normalizing, the default, scales the field: into the run's own array.
    given = simu._backend.from_numpy(beam)
    simu.out_field(given, L, delta_z=DELTA_Z, verbose=False)
    np.testing.assert_array_equal(simu.to_numpy(given), beam)
    host = np.ones(3).view(np.recarray)
    copied = simu.to_numpy(host)
    assert type(copied) is np.ndarray
    assert not np.shares_memory(copied, host)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("which", sorted(CALLBACKS))
def test_a_builtin_callback_runs_on_this_backend(backend_name, which):
    """The callback must survive whatever array type the backend hands it.

    Args:
        backend_name (str): Backend to run on.
        which (str): Which built-in callback to pass.
    """
    recorded = _run(backend_name, which)
    assert np.any(recorded != 0), (
        f"{which} recorded nothing on {backend_name}; it ran but wrote no "
        f"samples, which a buffer of the wrong shape would also do"
    )
    assert np.all(np.isfinite(np.abs(recorded)))


@pytest.mark.parametrize("backend_name", [b for b in AVAILABLE_BACKENDS if b != "CPU"])
@pytest.mark.parametrize("which", sorted(CALLBACKS))
def test_a_builtin_callback_records_what_the_cpu_records(backend_name, which):
    """A built-in callback records on this backend what it records on the CPU.

    Args:
        backend_name (str): Backend to compare against the CPU.
        which (str): Which built-in callback to pass.
    """
    expected = _run("CPU", which)
    np.testing.assert_allclose(
        _run(backend_name, which),
        expected,
        rtol=0,
        atol=CALLBACK_VS_CPU_PEAK_FRACTION * np.max(np.abs(expected)),
        err_msg=f"{which} disagrees with the CPU on {backend_name}",
    )


ADAPTIVE = {
    "adapt_delta_z": (adapt_delta_z, (5, [])),
    "adapt_delta_z_to_error": (adapt_delta_z_to_error, ()),
}


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("which", sorted(ADAPTIVE))
def test_an_adaptive_callback_drives_a_run_on_this_backend(which, backend_name):
    """The callbacks that choose the step must also survive a device array.

    Args:
        which (str): Which adaptive callback to drive the run with.
        backend_name (str): Backend to run on.
    """
    simu = NLSE(backend=backend_name, **BASE)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    callback, args = ADAPTIVE[which]
    with warnings.catch_warnings():
        # The step limiter says so when it lowers the step; that is not what
        # is under test here.
        warnings.simplefilter("ignore")
        out = simu.out_field(
            field,
            L,
            verbose=False,
            plot=False,
            delta_z=DELTA_Z,
            callback=callback,
            callback_args=args,
        )
    recorded = np.asarray(
        out if isinstance(out, np.ndarray) else simu._backend.to_numpy(out)
    )
    assert np.all(np.isfinite(np.abs(recorded))), (
        f"{which} drove {backend_name} to a non-finite field"
    )


def test_sample_writes_each_step_to_its_own_slot():
    """``sample`` writes each step to its own slot."""
    simu = NLSE(backend="CPU", **{**BASE, "alpha": 20.0})
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    buffer = np.zeros((SLOTS, N, N), dtype=np.complex64)
    simu.out_field(
        field.copy(),
        L,
        verbose=False,
        plot=False,
        delta_z=DELTA_Z,
        callback=sample,
        callback_args=(SAVE_EVERY, buffer),
    )

    # The buffer holds a couple of slots more than the run fills, so the
    # samples must occupy a prefix of it. A shifted destination wraps the
    # first sample onto the end and leaves a hole at the front.
    filled = [k for k in range(SLOTS) if np.any(buffer[k])]
    assert filled == list(range(len(filled))), (
        f"slots {filled} were written out of a buffer of {SLOTS}, which is not "
        f"a prefix: the samples do not start where the run does"
    )
    # Order, not values: every slot is written whatever the arithmetic does.
    peaks = [float(np.max(np.abs(buffer[k]))) for k in filled]
    assert all(np.diff(peaks) < 0), (
        f"the sampled peaks are {peaks}, which is not the monotonic decay a "
        f"lossy run makes -- the samples are out of order or off by a slot"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_steps_by_a_twelfth_of_the_nonlinear_length(backend_name):
    """``1 / (12 k |dn|)``, with ``dn`` the saturated Kerr index of the peak.

    Args:
        backend_name (str): Backend to run on.
    """
    simu = NLSE(backend=backend_name, **BASE)
    simu._current_delta_z = DELTA_Z
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    in_force: list = []
    got = adapt_delta_z(simu, field, 0.0, 0, 1, in_force)
    delta_n = abs(BASE["n2"]) * INTENSITY / (1 + INTENSITY / BASE["Isat"])
    expected = NONLINEAR_LENGTH_FRACTION / (simu.k * delta_n)
    assert got == pytest.approx(expected, rel=STEP_RTOL), (
        f"adapt_delta_z asked for {got:.4e} m on {backend_name}, against "
        f"{expected:.4e} m, a twelfth of the nonlinear length"
    )
    assert in_force == [DELTA_Z]


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_stops_at_the_split_step_limit(backend_name):
    """Where the loss ceiling is the tighter, it is the step asked for.

    Args:
        backend_name (str): Backend to run on.
    """
    simu = NLSE(backend=backend_name, **{**BASE, "alpha": CAPPING_ALPHA})
    simu._current_delta_z = DELTA_Z
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    got = adapt_delta_z(simu, field, 0.0, 0, 1, [])
    expected = LOSS_PER_STEP_LIMIT / (2 * CAPPING_ALPHA)
    assert got == pytest.approx(expected, rel=STEP_RTOL), (
        f"adapt_delta_z asked for {got:.4e} m on {backend_name}, past the "
        f"{expected:.4e} m the lossy step is solved at"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_keeps_the_step_past_the_medium(backend_name):
    """Past L nothing turns the phase, so the step in force stands.

    Args:
        backend_name (str): Backend to run on.
    """
    simu = NLSE(backend=backend_name, **BASE)
    in_force: list = []
    out = simu.out_field(
        uniform_field(INTENSITY),
        2 * L,
        delta_z=DELTA_Z,
        verbose=False,
        normalize=False,
        callback=adapt_delta_z,
        callback_args=(1, in_force),
    )
    assert np.all(np.isfinite(in_force)), f"a step was not finite on {backend_name}"
    assert np.all(np.isfinite(np.asarray(simu._backend.to_numpy(out))))
    # The run ends on a cut step; the whole step before it is past the medium
    # and still the one the medium's last adaptation asked for.
    assert in_force[-2] == pytest.approx(in_force[1], rel=STEP_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_to_error_follows_the_step_rule(backend_name, monkeypatch):
    """``adapt_delta_z_to_error`` returns ``h safety (tol / error) ** (1 / 3)``.

    Args:
        backend_name (str): Backend to run on.
        monkeypatch (pytest.MonkeyPatch): Replaces the trial propagation.
    """
    simu = NLSE(backend=backend_name, **BASE)
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    step = simu._split_step_max_dz(field) / CEILING_MARGIN
    simu._step_in_force = step
    monkeypatch.setattr(
        callbacks,
        "_trial_propagation",
        functools.partial(scaled_trial, error=TRIAL_ERROR),
    )
    got = adapt_delta_z_to_error(
        simu, field, 0.0, 0, TOLERANCE, 1, BOUNDS, SAFETY, step / CEILING_MARGIN
    )
    expected = step * SAFETY * (TOLERANCE / TRIAL_ERROR) ** (1 / (STRANG_ORDER + 1))
    assert got == pytest.approx(expected, rel=RULE_RTOL), (
        f"adapt_delta_z_to_error asked for {got / step:.4f} times the step on "
        f"{backend_name}, against the {expected / step:.4f} its rule gives"
    )


def scaled_trial(simu, A, step, count, error):
    """Return a whole step ``error`` away from its halves, as the trial does.

    Args:
        simu (NLSE): Solver of the run; unused.
        A (Any): Field the trial starts from, on the solver's backend.
        step (float): Trial step in m; unused.
        count (int): Number of steps: 1 for the whole step, 2 for its halves.
        error (float): Relative error of the whole step against the halves.

    Returns:
        Any: ``A * (1 + error)`` for the whole step, ``A`` for the halves.
    """
    return A * (1 + error) if count == 1 else A


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_sample_records_the_field_as_it_is(backend_name):
    """The slot holds the field passed in, value for value."""
    simu = NLSE(backend=backend_name, **BASE)
    ramp = np.arange(N * N).reshape(N, N)
    field = (QUADRATURES * ramp).astype(np.complex64)
    recorded = np.zeros((1, N, N), dtype=np.complex64)
    sample(simu, simu._backend.from_numpy(field), 0.0, 0, 1, recorded)
    np.testing.assert_array_equal(recorded[0], field)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_norm_sums_both_quadratures(backend_name):
    """``sum |A|^2`` of a uniform field with both quadratures is ``N**2 |A|^2``."""
    simu = NLSE(backend=backend_name, **BASE)
    field = (QUADRATURES * uniform_field(INTENSITY)).astype(np.complex64)
    recorded = np.zeros(1)
    norm(simu, simu._backend.from_numpy(field), 0.0, 0, 1, recorded)
    expected = N * N * float(np.abs(field[0, 0])) ** 2
    assert recorded[0] == pytest.approx(expected, rel=NORM_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_waits_for_its_cadence(backend_name):
    """Between updates it asks for nothing, so the step in force is kept."""
    simu = NLSE(backend=backend_name, **BASE)
    simu._current_delta_z = DELTA_Z
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    assert adapt_delta_z(simu, field, 0.0, 1, 2, []) is None


def test_adapt_delta_z_to_error_measures_on_its_cadence_only(backend, monkeypatch):
    """Only every ``update_every``-th step runs the trials and returns a step.

    Args:
        backend (str): Backend to run on.
        monkeypatch (pytest.MonkeyPatch):
            Replaces the trial propagation by a counted one.
    """
    simu = NLSE(backend=backend, **BASE)
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    simu._step_in_force = simu._split_step_max_dz(field) / CEILING_MARGIN
    trial = Mock(wraps=functools.partial(scaled_trial, error=TRIAL_ERROR))
    monkeypatch.setattr(callbacks, "_trial_propagation", trial)
    measured = [
        i
        for i in range(CADENCE_STEPS)
        if adapt_delta_z_to_error(simu, field, ANY_Z, i, TOLERANCE, CADENCE) is not None
    ]
    assert measured == MEASURED_STEPS
    assert trial.call_count == TRIALS_PER_MEASURE * len(MEASURED_STEPS)


@pytest.mark.parametrize(
    "scheme", SCHEMES, ids=lambda scheme: "-".join(option.value for option in scheme)
)
def test_the_controllers_hold_to_the_limit_of_the_scheme(scheme, monkeypatch):
    """Both adaptive callbacks stop at the limit of the scheme that runs.

    Args:
        scheme (tuple): Method and splitting of the run.
        monkeypatch (pytest.MonkeyPatch):
            Replaces the trial propagation by one with no error.
    """
    simu = NLSE(backend="CPU", **{**BASE, "alpha": CAPPING_ALPHA})
    simu._scheme_in_force = scheme
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    cap = limit_of(simu, field, scheme)
    simu._current_delta_z = simu._step_in_force = cap
    monkeypatch.setattr(
        callbacks, "_trial_propagation", functools.partial(scaled_trial, error=0.0)
    )
    by_error = adapt_delta_z_to_error(simu, field, 0.0, 0, TOLERANCE, 1, BOUNDS, SAFETY)
    assert by_error == pytest.approx(cap, rel=STEP_RTOL)
    assert adapt_delta_z(simu, field, 0.0, 0, 1, []) <= cap * (1 + STEP_RTOL)


def record_limit(simu, A, z, i, scheme, limits):
    """Append the limit of a scheme at the field a callback is shown."""
    limits.append(limit_of(simu, A, scheme))


@pytest.mark.parametrize(
    "scheme", SCHEMES, ids=lambda scheme: "-".join(option.value for option in scheme)
)
def test_a_run_holds_adapt_delta_z_to_the_limit_of_its_scheme(scheme):
    """Through out_field, the step adapt_delta_z gets is the scheme's limit.

    Args:
        scheme (tuple): Method and splitting of the run.
    """
    method, splitting = scheme
    potential = np.full((N, N), BINDING_V, dtype=np.float32)
    simu = NLSE(backend="CPU", **{**BASE, "V": potential, "L": BINDING_LENGTH})
    steps, limits = [], []
    simu.out_field(
        uniform_field(BINDING_INTENSITY).astype(np.complex128),
        BINDING_LENGTH,
        delta_z=BINDING_START,
        method=method,
        splitting=splitting,
        normalize=False,
        verbose=False,
        callback=[adapt_delta_z, record_limit],
        callback_args=[(1, steps), (scheme, limits)],
    )
    # Call i is shown step i and sets step i + 1; the last one is cut to land.
    # One start step, then whole steps at the limit until the length is covered.
    expected = 1 + math.ceil((BINDING_LENGTH - BINDING_START) / limits[0])
    assert len(steps) == expected, steps
    assert steps[1:-1] == pytest.approx(limits[:-2], rel=STEP_RTOL)


def test_an_rk4_run_under_the_error_controller_stays_finite():
    """The controller does not grow an RK4 step past RK4's bound."""
    simu = NLSE(
        backend="CPU",
        **{**BASE, "L": RK4_LENGTH, "NX": RK4_N, "NY": RK4_N, "Isat": np.inf},
    )
    X, Y = np.meshgrid(simu.X, simu.Y)
    field = np.exp(-(X**2 + Y**2) / RK4_WAIST**2).astype(np.complex64)
    out = simu.out_field(
        field,
        RK4_LENGTH,
        delta_z=RK4_START,
        method=Method.RK4,
        verbose=False,
        callback=adapt_delta_z_to_error,
    )
    assert np.isfinite(out).all(), "the controller drove RK4 out of its bound"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_zero_error_grows_the_step_no_further_than_the_cap(backend_name, monkeypatch):
    """At the split-step limit already, a step with no error stays there.

    Args:
        backend_name (str): Backend to run on.
        monkeypatch (pytest.MonkeyPatch):
            Replaces the trial propagation by one with no error.
    """
    simu = NLSE(backend=backend_name, **BASE)
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    cap = simu._split_step_max_dz(field)
    simu._step_in_force = cap
    monkeypatch.setattr(
        callbacks,
        "_trial_propagation",
        functools.partial(scaled_trial, error=0.0),
    )
    got = adapt_delta_z_to_error(simu, field, 0.0, 0, TOLERANCE, 1, BOUNDS, SAFETY)
    assert got == pytest.approx(cap, rel=STEP_RTOL), (
        f"a zero error at the cap asked for {got / cap:.3f} times the cap"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_default_floor_is_a_hundred_thousandth_of_l(backend_name, monkeypatch):
    """A large error shrinks the step to ``L / 1e5`` and not below.

    Args:
        backend_name (str): Backend to run on.
        monkeypatch (pytest.MonkeyPatch):
            Replaces the trial propagation by one with a large error.
    """
    simu = NLSE(backend=backend_name, **BASE)
    field = simu._backend.from_numpy(uniform_field(INTENSITY))
    floor = DEFAULT_FLOOR_FRACTION * L
    simu._step_in_force = ABOVE_FLOOR * floor
    monkeypatch.setattr(
        callbacks,
        "_trial_propagation",
        functools.partial(scaled_trial, error=LARGE_ERROR),
    )
    got = adapt_delta_z_to_error(simu, field, 0.0, 0, TOLERANCE, 1, BOUNDS, SAFETY)
    assert got == pytest.approx(floor, rel=STEP_RTOL), (
        f"the default floor is {got / L:.1e} L, not {DEFAULT_FLOOR_FRACTION:.0e} L"
    )


def test_a_solver_without_a_medium_takes_its_floor_from_the_run(monkeypatch):
    """GPE has ``L = 0``: the floor is a hundred thousandth of the run instead.

    Args:
        monkeypatch (pytest.MonkeyPatch):
            Replaces the trial propagation by one with a large error.
    """
    simu = GPE(
        gamma=0.0,
        N=GPE_ATOMS,
        window=GPE_WINDOW,
        g=GPE_G,
        V=None,
        NX=N,
        NY=N,
        backend="CPU",
    )
    field = np.ones((N, N), dtype=np.complex64)
    simu.out_field(
        field,
        GPE_RUN,
        delta_z=GPE_RUN / GPE_STEPS,
        verbose=False,
        callback=lambda *_: None,
    )
    floor = DEFAULT_FLOOR_FRACTION * GPE_RUN
    simu._step_in_force = ABOVE_FLOOR * floor
    monkeypatch.setattr(
        callbacks,
        "_trial_propagation",
        functools.partial(scaled_trial, error=LARGE_ERROR),
    )
    got = adapt_delta_z_to_error(simu, field, 0.0, 0, TOLERANCE, 1, BOUNDS, SAFETY)
    assert simu.L == 0
    assert got == pytest.approx(floor, rel=STEP_RTOL), (
        f"the floor without a medium is {got / GPE_RUN:.1e} of the run, not "
        f"{DEFAULT_FLOOR_FRACTION:.0e}"
    )


class Halving:
    """A callback recording each call's (z, i), halving the step after HALVE_AFTER."""

    def __init__(self):
        self.seen = []

    def __call__(self, simu, A, z, i):
        self.seen.append((z, i))
        return DELTA_Z / 2 if i == HALVE_AFTER else None


class HalvingAhead(Halving):
    """Halving, letting runs of HALVING_RUN steps pass unseen."""

    def steps_ahead(self, simu, z, i):
        return HALVING_RUN


def _record_step(simu, A, z, i, seen):
    """Append (z, i): a callback without steps_ahead."""
    seen.append((z, i))


class Asked:
    """A callback recording what each steps_ahead call was given, asking steps."""

    def __init__(self, steps):
        self.steps = steps
        self.asked = []

    def __call__(self, simu, A, z, i, tag):
        pass

    def steps_ahead(self, simu, z, i, tag):
        self.asked.append((z, i, tag))
        return self.steps


def _ahead_run(backend_name, callback, callback_args=(), z=L, **kwargs):
    """Return BASE's beam after z, on the host, called back as given.

    Args:
        backend_name (str): The backend.
        callback (callable or list of callable): The run's callbacks.
        callback_args (tuple or list of tuple): Theirs.
        z (float): The run's length; L is the medium's.
        **kwargs: out_field's others; delta_z is DELTA_Z unless given.

    Returns:
        np.ndarray: The field out.
    """
    simu = NLSE(**BASE, backend=backend_name)
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    out = simu.out_field(
        beam,
        z,
        verbose=False,
        callback=callback,
        callback_args=callback_args,
        **{"delta_z": DELTA_Z, **kwargs},
    )
    return simu.to_numpy(out)


@pytest.fixture(params=LAUNCH_STEPS.values(), ids=LAUNCH_STEPS)
def launch_step(request, monkeypatch):
    """Yield a backend and its launches' tolerance over the peak, its step pinned."""
    backend_name, setting, share = request.param
    if setting is None:
        yield backend_name, share
        return
    from NLSE.backends import metal_tuning

    pinned = metal_tuning.Setting(*setting)
    for name in ("setting", "rk4_setting"):
        monkeypatch.setattr(metal_tuning, name, lambda grid, batch=1: pinned)
    metal_tuning.forget_contexts()
    yield backend_name, share
    metal_tuning.forget_contexts()


def _whole_run(self, left):
    """``Pacer.next`` pinned to the steps left: a run is the callbacks' steps ahead."""
    return left


# A refused pinned context would fall back to MLX's own step and pass.
@pytest.mark.filterwarnings("error:libnlse_metal")
def test_a_run_takes_the_fewest_steps_its_callbacks_ask_ahead(launch_step, monkeypatch):
    """Called after steps 3, 6, 9 and 10, z and i a step a call's, the field bit for bit.

    Bit for bit but on Metal: METAL_LAUNCH_ATOL and METAL_PASSES_ATOL.
    """
    backend_name, share = launch_step
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    asking = [Ahead(steps) for steps in STEPS_AHEAD]
    out = _ahead_run(backend_name, asking)
    every: list = []
    want = _ahead_run(backend_name, _record_step, (every,))
    assert len(every) == RUN_STEPS
    assert asking[0].seen == [every[i] for i in STEPS_AHEAD_CALLS]
    assert asking[1].seen == asking[0].seen
    np.testing.assert_allclose(out, want, rtol=0, atol=share * np.abs(want).max())


@pytest.mark.filterwarnings("error:libnlse_metal")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA")
@pytest.mark.parametrize("direction", [1, -1], ids=["forward", "backward"])
@pytest.mark.parametrize("scheme", AHEAD_SCHEMES)
def test_paced_runs_of_steps_ahead_are_the_field_a_step_a_call_gives(
    launch_step, scheme, direction
):
    """The real pacer sizes the runs a callback lets pass: calls and field a step a call's.

    Its first run is FIRST_RUN_STEPS, then the rest (a step takes far less
    than PROGRESS_SECONDS); forward and backward, every scheme.
    """
    backend_name, share = launch_step
    kwargs = {"delta_z": direction * DELTA_Z, **AHEAD_SCHEMES[scheme]}
    asking, every = Ahead(sys.maxsize), []
    # First, so that the paced run meets its kernels compiled: a cold CUPY
    # step outlasts PROGRESS_SECONDS and the pacer would size its runs by it.
    want = _ahead_run(backend_name, _record_step, (every,), **kwargs)
    out = _ahead_run(backend_name, asking, **kwargs)
    assert len(every) == RUN_STEPS
    assert asking.seen == [every[progress.FIRST_RUN_STEPS - 1], every[-1]]
    np.testing.assert_allclose(out, want, rtol=0, atol=share * np.abs(want).max())


def test_steps_ahead_of_one_waits_for_the_device_as_no_steps_ahead_does(monkeypatch):
    """A run a step long, as its callbacks ask, is issued without a wait to time it."""
    waits = Mock()
    monkeypatch.setattr(Backend, "synchronize", waits)
    _ahead_run("CPU", _record_step, ([],))
    every_step = waits.call_count
    waits.reset_mock()
    _ahead_run("CPU", Ahead(1))
    assert waits.call_count == every_step


@pytest.mark.filterwarnings("error:libnlse_metal")
def test_a_step_asked_after_a_run_of_steps_ahead_retargets_the_rest(
    launch_step, monkeypatch
):
    """A new step after a run of several: the rest in its runs, as a step a call."""
    backend_name, share = launch_step
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    asking, every = HalvingAhead(), Halving()
    out = _ahead_run(backend_name, asking)
    want = _ahead_run(backend_name, every)
    assert len(every.seen) == HALVING_STEPS
    assert every.seen[-1][0] == pytest.approx(L, rel=1e-12)
    assert asking.seen == [every.seen[i] for i in HALVING_CALLS]
    np.testing.assert_allclose(out, want, rtol=0, atol=share * np.abs(want).max())


def test_a_callback_without_steps_ahead_has_every_step_called_back(monkeypatch):
    """One callback without the attribute sees every step: so do the others."""
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    asking, every = Ahead(STEPS_AHEAD[0]), []
    _ahead_run("CPU", [asking, _record_step], [(), (every,)])
    assert asking.seen == every
    assert len(every) == RUN_STEPS


def test_steps_ahead_of_none_has_every_step_called_back(monkeypatch):
    """None from steps_ahead: the callback needs the field after the next step."""
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    asking = Ahead(None)
    _ahead_run("CPU", asking)
    assert [i for _, i in asking.seen] == list(range(RUN_STEPS))


@pytest.mark.parametrize("steps", [0, 2.5])
def test_steps_ahead_of_no_whole_step_is_refused(steps):
    """Fewer than one step, or part of one, is no run to take."""
    with pytest.raises(ValueError, match="steps_ahead must return None or a whole"):
        _ahead_run("CPU", Ahead(steps))


def _saved_run(backend_name, save_every, z, beside, beside_args):
    """Return what sample and norm saved over z with a third callback beside."""
    slots = math.ceil(z / DELTA_Z) // save_every + 1
    fields = np.zeros((slots, N, N), dtype=np.complex64)
    norms = np.zeros(slots)
    _ahead_run(
        backend_name,
        [sample, norm, beside],
        [(save_every, fields), (save_every, norms), beside_args],
        z=z,
    )
    return fields, norms


@pytest.mark.filterwarnings("error:libnlse_metal")
@pytest.mark.parametrize("z", [L, 2.35 * L], ids=["to_L", "past_L"])
@pytest.mark.parametrize("save_every", [1, 3, 7, np.uint32(3)])
def test_sample_and_norm_take_the_steps_between_saves_in_one_run(
    launch_step, save_every, z, monkeypatch
):
    """What a step a call saves, called back at the saved steps and segment ends.

    Past L: two segments, the second ending on a cut step.
    """
    backend_name, share = launch_step
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    calls, every = Ahead(sys.maxsize), []
    fields, norms = _saved_run(backend_name, save_every, z, calls, ())
    want_fields, want_norms = _saved_run(
        backend_name, save_every, z, _record_step, (every,)
    )
    called = set(range(0, len(every), int(save_every)))
    called |= {RUN_STEPS - 1, len(every) - 1}
    if z > L:
        called.add(len(every) - 2)  # the last whole step, before the cut one
    assert calls.seen == [every[i] for i in sorted(called)]
    for got, want in ((fields, want_fields), (norms, want_norms)):
        np.testing.assert_allclose(got, want, rtol=0, atol=share * np.abs(want).max())


class Counting:
    """A callback counting its calls in the list given as its callback_args."""

    def __init__(self):
        self.args = [0]
        self.seen = []

    def __call__(self, simu, A, z, i, count):
        self.seen.append(count)
        self.args[0] += 1


def test_a_callback_rewriting_its_callback_args_sees_the_change():
    """The arguments are read from the caller's list at every call."""
    counting = Counting()
    _ahead_run("CPU", counting, counting.args)
    assert counting.seen == list(range(RUN_STEPS))


@pytest.mark.parametrize("tags", [["one"], ["first", "second"]], ids=["one", "two"])
def test_steps_ahead_gets_the_step_number_and_its_callback_s_arguments(
    tags, monkeypatch
):
    """Asked before each run, both sides of L: z, i and the callback's own args.

    Runs of the fewest asked, 3, over two segments of RUN_STEPS steps.
    """
    monkeypatch.setattr(progress.Pacer, "next", _whole_run)
    asking = [Asked(steps) for steps in STEPS_AHEAD[: len(tags)]]
    if len(tags) == 1:
        _ahead_run("CPU", asking[0], (tags[0],), z=2 * L)
    else:
        _ahead_run("CPU", asking, [(tag,) for tag in tags], z=2 * L)
    starts = [0, 3, 6, 9, 10, 13, 16, 19]
    for one, tag in zip(asking, tags, strict=True):
        assert [(i, got) for _, i, got in one.asked] == [(i, tag) for i in starts]
        assert [z for z, _, _ in one.asked] == pytest.approx(
            [i * DELTA_Z for i in starts]
        )


def test_nonlocal_chi_without_alkalichi_says_how_to_install_it(monkeypatch):
    """NonlocalChi alone needs alkalichi, an optional group, and names the install."""
    for name in ("alkalichi", "alkalichi.nonlocal_chi"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ModuleNotFoundError, match="uv sync --group alkalichi"):
        callbacks.NonlocalChi(None, 1)


@pytest.mark.parametrize(
    "source, written",
    [
        (np.complex64, np.complex64),
        (np.complex128, np.complex64),
        (np.float64, np.float64),
    ],
)
def test_a_plane_is_turned_block_by_block_to_the_bit(source, written):
    """_turn writes the plane's transpose less the shift, past whole blocks too."""
    shape = (
        callbacks.TURN_BLOCK + TURN_PAST_ROWS,
        2 * callbacks.TURN_BLOCK + TURN_PAST_COLUMNS,
    )
    rng = np.random.default_rng(3)
    plane = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex128)
    plane = (plane if np.issubdtype(source, np.complexfloating) else plane.real).astype(
        source
    )
    turned = np.empty(shape[::-1], written)
    callbacks._turn(plane, TURN_SHIFT, turned)
    np.testing.assert_array_equal(
        turned, np.subtract(plane.T, TURN_SHIFT, out=np.empty_like(turned))
    )


@pytest.mark.untraced
def test_a_plane_is_turned_while_python_exits():
    """_turn runs in an atexit handler, where an executor takes no work."""
    result = subprocess.run(
        [sys.executable, "-c", TURN_AT_EXIT], capture_output=True, text=True
    )
    assert result.stdout.split()[-1:] == ["True"], result.stderr
