"""Tests that backend capability flags match what the kernels actually provide."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS
from NLSE import NLSE, Method, Splitting
from NLSE.backends import Backend, get_backend
from NLSE.backends.backend import Segment, Timing
from NLSE.backends.cpu import CPUBackend
from scipy.constants import c, epsilon_0

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

# Largest gap of a propagated field to its reference, as a share of the
# reference's peak. Measured on CPU, CL and MLX (complex64, 20 RK4 steps): 3.7e-9
# against the CPU's nonlinear run, 3.2e-8 against the linear closed form. Free
# propagation moves the field by 1e-4 of the peak, so the bound must sit below.
BUFFER_ROUTE_ATOL = 1e-6
# The buffer-route solver: Gaussian beam of 2.23 mm waist [m] on a window of
# 4 waists, 32 x 32 points, 1 mm of medium [m], Kerr n2 [m^2/W] saturating at
# 1e5 W/m^2, 1.05 W; propagated 2 mm [m] in 1e-4 m steps.
BUFFER_ROUTE_WAIST = 2.23e-3
BUFFER_ROUTE_WINDOW = 4 * BUFFER_ROUTE_WAIST
BUFFER_ROUTE_POWER = 1.05
BUFFER_ROUTE_N2 = -1e-9
BUFFER_ROUTE_LENGTH = 1e-3
BUFFER_ROUTE_GRID = 32
BUFFER_ROUTE_ISAT = 1e5
BUFFER_ROUTE_Z = 2e-3
BUFFER_ROUTE_DZ = 1e-4

# Capability flag -> kernel methods it promises.
CAPABILITY_METHODS = {
    "has_linear_step": ["linear_step"],
    "has_fused_split_step": ["split_step_fused"],
    "has_linear_nonlinear_step": ["linear_nonlinear_step"],
    "has_fused_rk4_step": ["split_step_rk4_fused"],
    "has_fused_rk4_stage_update": ["rk4_set_and_axpy", "rk4_acc_and_axpy"],
    "has_fused_rk4_final_update": ["rk4_final_update"],
    "has_fused_rk4_stage": [
        "rk4_stage_fused",
        "grid_rk4_stage_fused",
        "rk4_stage_coupled_fused",
    ],
    "has_fused_coupled_split_step": ["split_step_coupled_fused"],
    "has_fused_coupled_rk4_rhs": ["rk4_rhs_coupled_fused"],
}

# Methods every backend's kernels must provide, whatever it declares.
REQUIRED_METHODS = [
    "linear_increment_step",
    "nl_prop",
    "nl_prop_without_V",
    "nl_prop_c",
    "nl_prop_without_V_c",
    "square_mod",
    "intensity_moments",
    "radial_multiply",
    "square_mod_nl_prop",
    "square_mod_nl_prop_v",
    "rabi_coupling",
    "reservoir_step",
    "rabi_slope",
    "rk4_axpy",
    "rk4_accumulate",
    "rk4_nl_rhs",
    "rk4_nl_rhs_v",
    "square_mod_rk4_nl_rhs",
    "square_mod_rk4_nl_rhs_v",
    "rk4_nl_rhs_c",
    "rk4_nl_rhs_c_v",
]

# Capability flag -> kernel methods the solver calls in its place where the
# flag is False (_apply_linear_step in solvers/nlse.py for has_linear_step).
FALLBACK_METHODS = {
    "has_linear_step": ["apply_propagator"],
}

# The array the synchronize test queues work on, any shape, and the factor the
# queued work scales it by, any but 1.
SYNC_SHAPE = (4, 4)
SYNC_FACTOR = 2


def test_every_capability_is_declared_on_the_base_class():
    """The flags the tests know about must exist on Backend with a default."""
    for flag in CAPABILITY_METHODS:
        assert hasattr(Backend, flag), f"Backend does not declare {flag}"
        assert getattr(Backend, flag) is False, f"{flag} must default to False"
    assert hasattr(Backend, "supports_unnormalized_ifft")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_declared_capabilities_are_backed_by_kernels(backend_name):
    """Every capability a backend claims must have its kernel method."""
    backend = get_backend(backend_name)
    kernels = backend.kernels
    for flag, methods in CAPABILITY_METHODS.items():
        if not getattr(backend, flag):
            continue
        for method in methods:
            assert hasattr(kernels, method), (
                f"{backend_name} declares {flag}=True but its kernels have no "
                f"{method}(). The solver will raise AttributeError on that path."
            )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_kernels_a_backend_has_are_declared(backend_name):
    """Kernels no flag reaches are dead code, and the solver pays the slower path."""
    backend = get_backend(backend_name)
    kernels = backend.kernels
    for flag, methods in CAPABILITY_METHODS.items():
        if not all(hasattr(kernels, method) for method in methods):
            continue
        assert getattr(backend, flag), (
            f"{backend_name} kernels have {methods} but the backend does not "
            f"declare {flag}, so no solver path reaches them."
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_required_kernels_are_present(backend_name):
    """The non-optional part of the kernel interface must be complete."""
    kernels = get_backend(backend_name).kernels
    missing = [m for m in REQUIRED_METHODS if not hasattr(kernels, m)]
    assert not missing, f"{backend_name} kernels are missing: {missing}"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_missing_capability_has_its_fallback(backend_name):
    """Where a backend lacks a capability, what the solver calls instead exists."""
    backend = get_backend(backend_name)
    kernels = backend.kernels
    for flag, methods in FALLBACK_METHODS.items():
        if getattr(backend, flag):
            continue
        missing = [m for m in methods if not hasattr(kernels, m)]
        assert not missing, (
            f"{backend_name} does not declare {flag}, so the solver calls "
            f"{missing}, which its kernels lack"
        )


def round_trip(backend, plans, field, normalize):
    """Return a field after a forward and an inverse transform, on the host."""
    A = backend.from_numpy(field.copy())
    A = backend.fft(A, plans)
    A = backend.ifft(A, plans, normalize=normalize)
    return backend.to_numpy(A)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_unnormalized_ifft_really_skips_the_factor(backend_name):
    """A backend claiming the capability must actually honour it."""
    backend = get_backend(backend_name)
    if not backend.supports_unnormalized_ifft:
        pytest.skip(f"{backend_name} does not claim an unnormalized ifft")
    n = 16
    field = np.zeros((n, n), dtype=np.complex64)
    field[n // 4, n // 4] = 1.0 + 0.5j
    plans = backend.build_fft(field.shape, (-2, -1), np.complex64, field)

    normalized = round_trip(backend, plans, field, True)
    assert np.allclose(normalized, field, atol=1e-5), (
        f"{backend_name} does not round-trip a normalized transform"
    )
    assert np.allclose(
        round_trip(backend, plans, field, False), field * (n * n), atol=1e-3
    ), (
        f"{backend_name} declares supports_unnormalized_ifft but its ifft "
        f"normalized anyway, so the propagator's 1/N would be applied twice"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_fused_signatures_accept_the_documented_arguments(backend_name):
    """Fused entry points must share one signature across backends."""
    backend = get_backend(backend_name)
    kernels = backend.kernels
    expected = {
        # Every documented entry point: MLX's linear_step once dropped
        # unnorm_ifft because nothing compared the signatures.
        "linear_step": ["A", "propagator", "plan", "unnorm_ifft"],
        "split_step_fused": [
            "A",
            "propagator",
            "V_scaled",
            "dz",
            "alpha",
            "g",
            "Isat",
            "splitting",
            "plan",
            "unnorm_ifft",
            "factors",
        ],
        "linear_nonlinear_step": [
            "A",
            "propagator",
            "plan",
            "V_scaled",
            "dz",
            "alpha",
            "g",
            "Isat",
            "factors",
        ],
        "split_step_rk4_fused": [
            "A",
            "propagator",
            "V_scaled",
            "dz",
            "alpha",
            "g",
            "Isat",
            "plan",
        ],
        "rk4_set_and_axpy": ["acc", "out", "A", "k", "c"],
        "rk4_acc_and_axpy": ["acc", "out", "A", "k", "w", "c"],
        "split_step_coupled_fused": [
            "A",
            "propagator",
            "V1_scaled",
            "V2_scaled",
            "dz",
            "alpha1",
            "alpha2",
            "g11",
            "g12",
            "g21",
            "g22",
            "Isat1",
            "Isat2",
            "splitting",
            "plan",
            "omega",
            "unnorm_ifft",
        ],
        "rk4_rhs_coupled_fused": [
            "A_in",
            "k",
            "V1_scaled",
            "V2_scaled",
            "propagator",
            "plan",
            "alpha1",
            "alpha2",
            "g11",
            "g12",
            "g21",
            "g22",
            "Isat1",
            "Isat2",
            "unnorm_ifft",
        ],
    }
    for method, params in expected.items():
        if not hasattr(kernels, method):
            continue
        sig = inspect.signature(getattr(kernels, method))
        got = [p for p in sig.parameters if p != "self"]
        assert got == params, (
            f"{backend_name}.{method} signature is {got}, expected {params}"
        )


# ---------------------------------------------------------------------------
# Capabilities that replaced a check on the backend's name
# ---------------------------------------------------------------------------

SOLVERS = Path(__file__).resolve().parent.parent.parent / "NLSE" / "solvers"


def name_checks_in(path):
    """Return (line, source) for each comparison against a backend's name."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Compare):
            continue
        text = ast.unparse(node)
        if "_backend.name" in text and isinstance(node.ops[0], (ast.Eq, ast.In)):
            found.append((node.lineno, text))
    return found


def test_there_are_solvers_to_check():
    """A glob matching nothing would make the test below vacuous."""
    assert len(list(SOLVERS.glob("*.py"))) > 5


@pytest.mark.parametrize("path", sorted(SOLVERS.glob("*.py")), ids=lambda p: p.name)
def test_no_solver_branches_on_the_backend_name(path):
    """Ask what a backend can do. Which one it is is not a capability."""
    offenders = [f"{path.name}:{line}  {text}" for line, text in name_checks_in(path)]
    assert not offenders, (
        "branch on a capability rather than on the backend's identity:\n  "
        + "\n  ".join(offenders)
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_synchronize_without_an_array_waits_for_the_queued_work(backend_name):
    """With no array, synchronize returns None and the queued work is done."""
    backend = get_backend(backend_name)
    ones = np.ones(SYNC_SHAPE, dtype=np.complex64)
    scaled = backend.from_numpy(ones) * SYNC_FACTOR
    assert backend.synchronize() is None
    np.testing.assert_array_equal(backend.to_numpy(scaled), SYNC_FACTOR * ones)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_timed_reports_a_positive_wall_time(backend_name):
    """And a device time only where the backend can measure one."""
    backend = get_backend(backend_name)
    with backend.timed() as timing:
        arr = backend.from_numpy(np.ones((64, 64), dtype=np.complex64))
        backend.synchronize(arr)

    assert isinstance(timing, Timing)
    assert timing.wall > 0, "wall time was not filled in on exit"
    if timing.device is not None:
        assert timing.device >= 0, "a reported device time cannot be negative"


def test_the_timing_line_names_a_device_only_when_there_is_one():
    """out_field prints this straight, so the wording lives with the data."""
    assert str(Timing(wall=1.5)) == "Time spent to solve : 1.5 s (CPU)"
    assert "GPU" in str(Timing(wall=1.5, device=0.5))
    assert "GPU" not in str(Timing(wall=1.5))


def buffer_route_solver(backend_name, n2=BUFFER_ROUTE_N2):
    """Return a 32 x 32 NLSE on a backend, and the Gaussian field it takes."""
    simu = NLSE(
        alpha=0,
        power=BUFFER_ROUTE_POWER,
        window=BUFFER_ROUTE_WINDOW,
        n2=n2,
        V=None,
        L=BUFFER_ROUTE_LENGTH,
        NX=BUFFER_ROUTE_GRID,
        NY=BUFFER_ROUTE_GRID,
        Isat=BUFFER_ROUTE_ISAT,
        backend=backend_name,
    )
    field = np.exp(-(simu.XX**2 + simu.YY**2) / BUFFER_ROUTE_WAIST**2)
    field = field.astype(np.complex64)
    return simu, field


def propagate_unnormalized(simu, field):
    """Return the field after 20 RK4 steps through the buffer route, on the host."""
    return np.asarray(
        simu.out_field(
            field.copy(),
            BUFFER_ROUTE_Z,
            verbose=False,
            plot=False,
            delta_z=BUFFER_ROUTE_DZ,
            method=Method.RK4,
            normalize=False,
        )
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_buffer_route_carries_the_field_through(backend_name):
    """Every backend stages through its pre-allocated buffer."""
    simu, field = buffer_route_solver(backend_name)

    out, _ = simu._prepare_output_array(field.copy(), normalize=False)
    np.testing.assert_allclose(
        np.asarray(simu._backend.to_numpy(out)),
        field,
        rtol=1e-6,
        err_msg=f"{backend_name} did not carry the field through unnormalized",
    )

    propagated = propagate_unnormalized(simu, field)
    reference = propagate_unnormalized(*buffer_route_solver("CPU"))
    np.testing.assert_allclose(
        propagated,
        reference,
        atol=BUFFER_ROUTE_ATOL * np.abs(reference).max(),
        err_msg=f"{backend_name}'s buffer route disagrees with the CPU's",
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_buffer_route_matches_free_propagation(backend_name):
    """Without nonlinearity the field is the FFT's closed form, on any route."""
    simu, field = buffer_route_solver(backend_name, n2=0)

    exponent = -1j * (simu.Kxx**2 + simu.Kyy**2) / (2 * simu.k) * BUFFER_ROUTE_Z
    expected = np.fft.ifft2(np.fft.fft2(field) * np.exp(exponent))
    np.testing.assert_allclose(
        propagate_unnormalized(simu, field),
        expected,
        atol=BUFFER_ROUTE_ATOL * np.abs(expected).max(),
        err_msg=f"{backend_name}'s buffer route is not free propagation",
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_normalizing_gives_the_same_answer_by_either_route(backend_name):
    """``normalizes_on_host`` picks the route; the result cannot depend on it."""
    waist = 2.23e-3
    simu = NLSE(
        alpha=0,
        power=1.05,
        window=4 * waist,
        n2=-1e-9,
        V=None,
        L=1e-3,
        NX=32,
        NY=32,
        Isat=1e5,
        backend=backend_name,
    )
    field = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(np.complex64)
    out = np.asarray(
        simu._backend.to_numpy(simu._prepare_output_array(field, normalize=True)[0])
    )
    integral = float(
        np.sum(np.abs(out) ** 2) * simu.delta_X * simu.delta_Y * c * epsilon_0 / 2
    )
    assert integral == pytest.approx(simu.power, rel=1e-4)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_exp_stays_on_the_backend(backend_name):
    """Every backend must exponentiate a complex array where it lives."""
    backend = get_backend(backend_name)
    operator = (-1j * np.linspace(0, 5, 4096).reshape(64, 64)).astype(np.complex64)
    got = np.asarray(backend.to_numpy(backend.exp(backend.from_numpy(operator))))
    assert np.allclose(got, np.exp(operator), atol=1e-6), (
        f"{backend_name}.exp disagrees with numpy"
    )
    assert got.shape == operator.shape


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_norm_agrees_with_numpy(backend_name):
    """Reducing on the device must give what reducing on the host gives."""
    backend = get_backend(backend_name)
    field = (
        np.linspace(-1, 1, 4096).reshape(64, 64)
        + 1j * np.linspace(2, -2, 4096).reshape(64, 64)
    ).astype(np.complex64)
    got = backend.norm(backend.from_numpy(field))
    assert got == pytest.approx(float(np.linalg.norm(field)), rel=1e-5), (
        f"{backend_name}.norm disagrees with numpy"
    )


def raise_no_mako(*args, **kwargs):
    """Stand in for a reduction whose optional dependency is missing."""
    raise ModuleNotFoundError("No module named 'mako'")


def test_a_backend_without_its_reduction_falls_back(monkeypatch):
    """A missing optional dependency must cost speed, not the run."""
    if "CL" not in AVAILABLE_BACKENDS:
        pytest.skip("no OpenCL backend")
    from NLSE.backends import opencl as opencl_backend

    backend = get_backend("CL")
    field = (np.linspace(-1, 1, 1024).reshape(32, 32) + 0.5j).astype(np.complex64)
    on_device = backend.from_numpy(field)

    monkeypatch.setattr(opencl_backend.cla, "vdot", raise_no_mako)
    assert backend.norm(on_device) == pytest.approx(
        float(np.linalg.norm(field)), rel=1e-5
    ), "the fallback did not produce the norm"


def one_step_segment():
    """Return a one-step Lie segment of an 8 x 8 field."""
    return Segment(
        field=np.ones((8, 8), np.complex64),
        n_steps=1,
        delta_z=1.0,
        splitting=Splitting.LIE,
        merged=False,
        alpha_half=0.0,
        g=0.0,
        Isat=np.inf,
        V_scaled=None,
        linear=tuple,
        transform_axes=2,
    )


def test_cpu_runs_no_segment():
    """The base class's ``run_segment`` and ``open_segment`` decline every segment."""
    backend = get_backend("CPU")
    assert backend.run_segment(one_step_segment()) is None
    assert backend.open_segment(one_step_segment()) is None


class RecordingStepper:
    """A stepper that records each advance and returns a marker."""

    def __init__(self) -> None:
        self.calls = []

    def advance(self, field, n_steps, *, opening, closing):
        self.calls.append((field, n_steps, opening, closing))
        return "advanced"


class RecordingBackend(CPUBackend):
    """The CPU backend, opening every segment on a RecordingStepper."""

    def __init__(self) -> None:
        super().__init__()
        self.stepper = RecordingStepper()

    def open_segment(self, segment):
        return self.stepper


def test_run_segment_is_one_closed_run():
    backend = RecordingBackend()
    seg = one_step_segment()
    assert backend.run_segment(seg) == "advanced"
    assert backend.stepper.calls == [(seg.field, 1, True, True)]
