"""A ``split_step`` taken by hand after ``out_field`` uses what it is given."""

import numpy as np
import pytest
from NLSE import CNLSE, NLSE, Method
from scipy.constants import c, epsilon_0

N = 32
WINDOW = 4e-3  # m
L = 1e-2  # m, length of the medium
DELTA_Z = 1e-4  # m, the step taken by hand
PHASE = 0.5  # rad, what the potential or the coupling writes in that step
N2 = -1e-9  # m^2/W
# Measured error: 6.0e-8 rad on CPU and MLX, one float32 ulp of PHASE.
TOLERANCE = 1e-6  # rad
# The forms a scalar potential may take: a Python float, a numpy scalar and a
# 0-d array, as a caller of split_step may hand any of them.
SCALAR_FORMS = {"float": float, "float32": np.float32, "zero_d": np.asarray}
COMPONENTS = 2  # fields a CNLSE couples


def solver(backend, cls=NLSE, **kwargs):
    """Return a small lossless solver, with any constructor argument overridden.

    Args:
        backend (str): Backend name.
        cls (type): NLSE or CNLSE.
        **kwargs: Constructor arguments overriding the defaults.

    Returns:
        NLSE: The solver.
    """
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": L,
        "NX": N,
        "NY": N,
        "Isat": 1e30,
        "backend": backend,
    }
    if cls is CNLSE:
        base["n12"] = 0
    return cls(**{**base, **kwargs})


def with_potential(simu):
    """Give ``simu`` the uniform potential that writes ``PHASE`` in one step.

    Args:
        simu (NLSE): The solver.

    Returns:
        np.ndarray: The potential.
    """
    simu.V = np.full((N, N), 2 * PHASE / (simu.k * DELTA_Z), dtype=np.float32)
    return simu.V


def run(simu, field, **kwargs):
    """Propagate ``field`` over ``2 L``, past the medium, unnormalized.

    Args:
        simu (NLSE): The solver.
        field (np.ndarray): The field.
        **kwargs: Further out_field arguments.
    """
    simu.out_field(
        field,
        2 * L,
        delta_z=DELTA_Z,
        verbose=False,
        plot=False,
        normalize=False,
        **kwargs,
    )


def stop(simu, A, z, i):
    """Fail the run at its first step.

    Args:
        simu (NLSE): The solver.
        A (Any): The field, where the backend keeps it.
        z (float): Distance reached, in m.
        i (int): Step index.

    Raises:
        RuntimeError: Always.
    """
    raise RuntimeError("stopped by the test")


def phase_after_one_step(simu, field, V):
    """Return the phase at the centre after one ``split_step`` by hand.

    Args:
        simu (NLSE): The solver.
        field (np.ndarray): Field on the host.
        V (np.ndarray or None): Potential passed to ``split_step``.

    Returns:
        np.ndarray: The phase at the centre of each component.
    """
    backend = simu._backend
    A = backend.from_numpy(field)
    A_sq = backend.allocate_real_field(field.shape, np.float32)
    propagator = simu._build_propagator(np.complex64, DELTA_Z)
    V = None if V is None else backend.from_numpy(V)
    out = simu.split_step(A, A_sq, V, propagator, simu._build_fft_plan(A), DELTA_Z)
    return np.angle(np.asarray(backend.to_numpy(out))[..., N // 2, N // 2])


@pytest.mark.parametrize("factor", [0, 1, 2])
def test_a_step_after_a_run_takes_the_potential_it_is_given(backend, factor):
    """``V`` times ``factor`` writes ``factor`` times ``PHASE``; 0 is no ``V``."""
    simu = solver(backend)
    potential = with_potential(simu)
    field = np.ones((N, N), dtype=np.complex64)
    run(simu, field)
    V = None if factor == 0 else factor * potential
    got = phase_after_one_step(simu, field, V)
    assert got == pytest.approx(factor * PHASE, abs=TOLERANCE)


def test_a_step_after_a_run_past_the_medium_keeps_the_coupling(backend):
    """The run left the medium; the step by hand still has ``k n2 I dz``."""
    simu = solver(backend, n2=N2)
    run(simu, np.ones((N, N), dtype=np.complex64))
    intensity = PHASE / (simu.k * abs(N2) * DELTA_Z)  # W/m^2
    amplitude = np.sqrt(2 * intensity / (c * epsilon_0))
    field = np.full((N, N), amplitude, dtype=np.complex64)
    got = phase_after_one_step(simu, field, None)
    assert got == pytest.approx(simu.k * N2 * intensity * DELTA_Z, abs=TOLERANCE)


def test_a_step_after_a_failed_run_takes_no_potential(backend):
    """A run that raised leaves no potential behind either."""
    simu = solver(backend)
    with_potential(simu)
    field = np.ones((N, N), dtype=np.complex64)
    with pytest.raises(RuntimeError, match="stopped by the test"):
        run(simu, field, callback=stop)
    assert phase_after_one_step(simu, field, None) == pytest.approx(0, abs=TOLERANCE)


def test_a_coupled_step_after_a_run_takes_no_potential(backend):
    """Neither component of a CNLSE keeps the run's potential."""
    simu = solver(backend, cls=CNLSE)
    with_potential(simu)
    field = np.ones((2, N, N), dtype=np.complex64)
    run(simu, field)
    got = phase_after_one_step(simu, field, None)
    assert got == pytest.approx([0, 0], abs=TOLERANCE)


@pytest.mark.parametrize(
    ("field_dtype", "expected"),
    [(np.complex64, np.float32), (np.complex128, np.float64)],
)
def test_a_step_by_hand_scales_the_potential_at_the_field_width(
    monkeypatch, field_dtype, expected
):
    """A float64 ``V`` reaches the step at the field's width, as in a run.

    CPU, the one backend that keeps a float64 potential as it is given.
    """
    simu = solver("CPU")
    potential = with_potential(simu).astype(np.float64)
    run(simu, np.ones((N, N), dtype=np.complex64))
    received = []
    step = simu._linear_then_nonlinear

    def spy(A, A_sq, V_scaled, *args):
        received.append(np.dtype(V_scaled.dtype))
        return step(A, A_sq, V_scaled, *args)

    monkeypatch.setattr(simu, "_linear_then_nonlinear", spy)
    A = np.ones((N, N), dtype=field_dtype)
    A_sq = np.zeros((N, N), dtype=simu._real_dtype(np.dtype(field_dtype)))
    propagator = simu._build_propagator(np.dtype(field_dtype), DELTA_Z)
    simu.split_step(A, A_sq, potential, propagator, simu._build_fft_plan(A), DELTA_Z)
    assert received == [expected]


def raising_step(step):
    """Return a cut step that fails."""
    raise RuntimeError("inside the step")


def test_the_runs_propagator_is_put_back_when_a_cut_step_raises():
    """A cut step that raises leaves the propagator of the run's step in force."""
    simu = solver("CPU")
    run(simu, np.ones((N, N), dtype=np.complex64))
    before = simu._linear
    dtype = np.dtype(np.complex64)
    with pytest.raises(RuntimeError, match="inside the step"):
        simu._take_partial_step(raising_step, 2 * DELTA_Z, Method.SPLIT_STEP, dtype)
    assert simu._linear is before


@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=["NLSE", "CNLSE"])
@pytest.mark.parametrize("form", sorted(SCALAR_FORMS))
def test_a_scalar_potential_in_a_step_by_hand_writes_its_phase(cls, form):
    """A scalar ``V`` in ``split_step`` on the CPU writes ``k V dz / 2`` everywhere.

    The kernels read a potential flat, so a scalar or a narrower array is
    broadcast to the field's shape first; a numpy scalar has no such shape.
    """
    simu = solver("CPU", cls=cls)
    V = SCALAR_FORMS[form](2 * PHASE / (simu.k * DELTA_Z))
    shape = (COMPONENTS, N, N) if cls is CNLSE else (N, N)
    A = np.ones(shape, dtype=np.complex64)
    A_sq = np.zeros(shape, dtype=np.float32)
    propagator = simu._build_propagator(np.complex64, DELTA_Z)
    out = simu.split_step(A, A_sq, V, propagator, simu._build_fft_plan(A), DELTA_Z)
    assert np.angle(out) == pytest.approx(np.full(shape, PHASE), abs=TOLERANCE)


def rk4_step(simu, field):
    """Return ``field`` after one RK4 step by hand, at its own dtype."""
    backend = simu._backend
    A = backend.from_numpy(field.copy())
    propagator = simu._dispersion_on_device(field.dtype)
    plans = simu._build_fft_plan(A)
    out = simu.split_step_RK4(A, None, propagator, plans, DELTA_Z)
    return np.asarray(backend.to_numpy(out))


@pytest.mark.parametrize(
    ("batch", "dtype"),
    [((COMPONENTS,), np.complex64), ((), np.complex128)],
    ids=["batch", "complex128"],
)
def test_an_rk4_step_after_a_run_of_another_field_is_a_fresh_solvers(
    backend, batch, dtype
):
    """The run's scratch buffers do not serve a field of another shape or width."""
    if dtype == np.complex128 and backend != "CPU":
        pytest.skip("complex128 is checked on the CPU")
    simu = solver(backend, n2=N2)
    run(simu, np.ones((N, N), dtype=np.complex64), method=Method.RK4)
    field = np.ones((*batch, N, N), dtype=dtype)
    expected = rk4_step(solver(backend, n2=N2), field)
    np.testing.assert_array_equal(rk4_step(simu, field), expected)
