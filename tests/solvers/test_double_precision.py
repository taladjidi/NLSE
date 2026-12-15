"""Tests that a double-precision run stays double precision throughout."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, LINE_POWER, LINE_SOLVERS
from NLSE import CNLSE, GPE, NLSE, CNLSE_1d, Method, NLSE_1d, Splitting

N = 32
L = 1e-3
WINDOW = 8.9e-3


def build(cls, backend):
    """Return a solver of this class with parameters its constructor takes."""
    if cls is GPE:
        return GPE(
            gamma=0,
            N=1e6,
            window=WINDOW,
            g=1e-8,  # rad/s*m^2: g*n = 126 rad/s at 1.3e10 atoms/m^2
            V=None,
            m=1e-27,
            NX=N,
            NY=N,
            backend=backend,
        )
    params = {
        "alpha": 20,
        "power": 1.05,
        "window": WINDOW,
        "n2": -1.6e-9,
        "V": None,
        "L": L,
        "NX": N,
        "Isat": 1e5,
        "backend": backend,
    }
    if cls in (CNLSE, CNLSE_1d):
        params["n12"] = -1e-10
    if cls in LINE_SOLVERS:
        params["power"] = LINE_POWER
    else:
        params["NY"] = N
    return cls(**params)


def initial_field(cls, dtype):
    """Return a smooth two- or one-component field of this dtype."""
    one_d = cls in (NLSE_1d, CNLSE_1d)
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    if one_d:
        r2 = x**2
    else:
        X, Y = np.meshgrid(x, x)
        r2 = X**2 + Y**2
    single = np.exp(-r2 / (WINDOW / 4) ** 2)
    if cls in (CNLSE, CNLSE_1d):
        return np.stack([single, single]).astype(dtype)
    return single.astype(dtype)


SOLVERS = [NLSE, NLSE_1d, CNLSE, CNLSE_1d, GPE]


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_rk4_runs_in_double_precision(backend_name, cls):
    """A complex128 RK4 run must return finite complex128, not NaN."""
    solver = build(cls, backend_name)
    if not solver._backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    out = solver.out_field(
        initial_field(cls, np.complex128),
        L,
        verbose=False,
        plot=False,
        splitting=Splitting.LIE,
        method=Method.RK4,
    )
    out = np.asarray(solver._backend.to_numpy(out))
    assert np.all(np.isfinite(out.view(np.float64))), (
        f"{cls.__name__} on {backend_name} returned non-finite values from a "
        f"double-precision RK4 run"
    )
    assert out.dtype == np.complex128


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_double_and_single_agree(backend_name, cls):
    """Double- and single-precision runs describe the same physics."""
    solver = build(cls, backend_name)
    if not solver._backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")

    def run(dtype):
        s = build(cls, backend_name)
        out = s.out_field(
            initial_field(cls, dtype),
            L,
            verbose=False,
            plot=False,
            splitting=Splitting.LIE,
            method=Method.RK4,
        )
        return np.asarray(s._backend.to_numpy(out)).astype(np.complex128)

    single, double = run(np.complex64), run(np.complex128)
    scale = max(float(np.max(np.abs(double))), 1e-30)
    assert float(np.max(np.abs(single - double))) / scale < 1e-5


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    ("dtype", "real_dtype"),
    [(np.complex64, np.float32), (np.complex128, np.float64)],
    ids=["complex64", "complex128"],
)
def test_the_rk4_buffers_take_the_field_dtype(backend_name, cls, dtype, real_dtype):
    """The scratch buffers must match the field, not a fixed width."""
    solver = build(cls, backend_name)
    if dtype == np.complex128 and not solver._backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    field = solver._backend.from_numpy(initial_field(cls, dtype))
    solver._allocate_rk4_buffers(field)
    for name in ("_rk4_k", "_rk4_A_tmp", "_rk4_acc"):
        buffer = solver._backend.to_numpy(getattr(solver, name))
        assert buffer.dtype == dtype, (
            f"{cls.__name__} {name} is {buffer.dtype} for a {dtype} field"
        )
    intensity = getattr(solver, "_rk4_A_sq", None)
    if intensity is not None:
        assert solver._backend.to_numpy(intensity).dtype == real_dtype


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_the_rk4_operator_takes_the_field_dtype(backend_name, cls):
    """The dispersion operator must match the field it multiplies."""
    solver = build(cls, backend_name)
    double = solver._backend.supports_double_precision()
    for dtype in (np.complex64, np.complex128) if double else (np.complex64,):
        operator = solver._backend.to_numpy(solver._dispersion_on_device(dtype))
        assert np.dtype(operator.dtype) == dtype

    # Both widths are cached, and the cache must not hand back the other one.
    operator = solver._backend.to_numpy(solver._dispersion_on_device(np.complex64))
    assert np.dtype(operator.dtype) == np.complex64


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_step_constants_take_the_field_width(backend_name):
    """The scaled potential and the interaction constant take the field's width."""
    solver = build(NLSE, backend_name)
    X, Y = np.meshgrid(solver.X, solver.Y)
    solver.V = 1e-4 * np.exp(-(X**2 + Y**2) / (WINDOW / 8) ** 2)
    for dtype, real_dtype in (
        (np.complex64, np.float32),
        (np.complex128, np.float64),
    ):
        if dtype == np.complex128 and not solver._backend.supports_double_precision():
            continue
        with solver._arrays_on_device(dtype):
            solver._precompute_step_constants(solver.V, dtype)

            # Through the host: MLX names its dtypes in its own namespace, and
            # numpy raises rather than comparing when handed one.
            def width(value):
                return np.asarray(solver._as_host_array(value)).dtype

            assert width(solver._V_scaled) == real_dtype, (
                f"{backend_name}: the scaled potential is "
                f"{width(solver._V_scaled)} for a {np.dtype(dtype).name} field, "
                f"and the kernel will read it at {np.dtype(real_dtype).name}"
            )
            assert width(solver._g) == real_dtype, (
                f"{backend_name}: the interaction constant is "
                f"{width(solver._g)} for a {np.dtype(dtype).name} field"
            )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_wider_potential_is_narrowed_to_the_field(backend_name):
    """A float64 potential on a complex64 field must be cast down."""
    solver = build(NLSE, backend_name)
    X, Y = np.meshgrid(
        np.asarray(solver.X, dtype=np.float64), np.asarray(solver.Y, dtype=np.float64)
    )
    V = 1e-4 * np.exp(-(X**2 + Y**2) / (WINDOW / 8) ** 2)
    assert V.dtype == np.float64, "the fixture stopped being the case under test"

    with solver._arrays_on_device(np.complex64):
        solver._precompute_step_constants(V, np.complex64)
        got = np.asarray(solver._as_host_array(solver._V_scaled)).dtype
        assert got == np.float32, (
            f"{backend_name}: a float64 potential stayed {got} on a complex64 "
            f"field, so the kernel reads it at the wrong width"
        )


@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_a_single_precision_run_with_a_potential_agrees_across_backends(splitting):
    """A single-precision run with a potential agrees across backends."""
    if "CPU" not in AVAILABLE_BACKENDS or len(AVAILABLE_BACKENDS) < 2:
        pytest.skip("needs CPU and at least one device backend")

    def propagate(backend_name, n):
        solver = NLSE(
            alpha=20,
            power=1.05,
            window=WINDOW,
            n2=-1.6e-9,
            V=None,
            L=L,
            NX=n,
            NY=n,
            Isat=1e5,
            backend=backend_name,
        )
        X, Y = np.meshgrid(
            np.linspace(-WINDOW / 2, WINDOW / 2, n),
            np.linspace(-WINDOW / 2, WINDOW / 2, n),
        )
        solver.V = 1e-4 * np.exp(-(X**2 + Y**2) / (WINDOW / 8) ** 2)
        field = np.exp(-(X**2 + Y**2) / (WINDOW / 4) ** 2).astype(np.complex64)
        out = solver.out_field(
            field, L, delta_z=L / 20, verbose=False, plot=False, splitting=splitting
        )
        return np.asarray(solver._backend.to_numpy(out)).astype(np.complex128)

    # Both sides of the size where it turned from wrong into NaN.
    for n in (64, 128):
        reference = propagate("CPU", n)
        for backend_name in AVAILABLE_BACKENDS:
            if backend_name == "CPU":
                continue
            got = propagate(backend_name, n)
            assert np.isfinite(got).all(), (
                f"{backend_name}/{splitting} at {n}x{n} returned a field with "
                f"holes in it"
            )
            error = float(np.linalg.norm(got - reference) / np.linalg.norm(reference))
            assert error < 1e-4, (
                f"{backend_name}/{splitting} at {n}x{n} differs from CPU by "
                f"{error:.3e}, which is far past single-precision round-off"
            )
