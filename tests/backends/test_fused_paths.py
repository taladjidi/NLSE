"""Tests for the fused kernel paths: same answer, and actually taken."""

from unittest.mock import Mock

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, PHYSICS, gaussian as beam, make as build
from NLSE import CNLSE, NLSE, CNLSE_1d, NLSE_1d
from NLSE.backends import get_backend

# Every flag that puts a step on a shorter path than the generic one. A level
# is defined by which of these are left on, so a new capability has to be
# added here or the levels below it stop being reachable in these tests.
FUSION_FLAGS = (
    "has_fused_rk4_stage",
    "has_fused_rk4_rhs",
    "has_fused_coupled_rk4_rhs",
    "has_fused_rk4_stage_update",
    "has_fused_rk4_final_update",
    "has_fused_coupled_split_step",
)

# Level -> the flags it leaves on. Ordered most fused first.
LEVELS = {
    "stage": FUSION_FLAGS,
    "rhs": tuple(f for f in FUSION_FLAGS if f != "has_fused_rk4_stage"),
    "generic": (),
}

FUSED_BACKENDS = [
    name
    for name in AVAILABLE_BACKENDS
    if any(getattr(get_backend(name), flag, False) for flag in FUSION_FLAGS)
]

# Backends whose coupled fused kernels take a batch, one launch per member.
BATCH_FUSED_BACKENDS = [
    name for name in FUSED_BACKENDS if get_backend(name).fuses_coupled_batches
]
# The rest pass their fused kernels scalars, so a batch falls back there.
SCALAR_FUSED_BACKENDS = [
    name for name in FUSED_BACKENDS if name not in BATCH_FUSED_BACKENDS
]

pytestmark = pytest.mark.skipif(
    not FUSED_BACKENDS, reason="no backend declares a fused path"
)

N = 64
L = 1e-3
waist = 2.23e-3
window = 4 * waist
SOLVERS = [NLSE, NLSE_1d, CNLSE, CNLSE_1d]
COUPLED = [CNLSE, CNLSE_1d]
# Rabi coupling, rad/m: a rotation of omega * L / 2 = 5 rad over the run,
# so a half rotation missing from every step is not lost in round-off.
OMEGA = 1e4
# Error allowed on the closed-form share of power, cos^2(OMEGA L / 2) = 0.08:
# a complex64 sum over the grid carries about 1e-6 of it.
RABI_SHARE_ATOL = 1e-5
# Steps over L for that check: 0.025 rad of rotation a step, so RK4's error,
# (0.025)^5 / 120 a step, sums to 2e-8 over the run.
RABI_STEPS = 200
# n2 of the first member, m^2/W.
PHYSICS_N2 = PHYSICS["n2"]
# Each member's n2, Rabi coupling and potential, as multiples of the first's.
MEMBER_FACTORS = np.array([1.0, 1.5, 2.0])
# Relative L2 error allowed between a fused batch and the CPU, complex64 over
# L: 1.5e-5 measured on an M3 Max.
BATCH_RTOL = 5e-5


def one_dimensional(cls):
    """Whether this solver works on a line rather than a plane."""
    return cls in (NLSE_1d, CNLSE_1d)


def coupled(cls):
    """Whether this solver carries two components."""
    return cls in COUPLED


def grid_shape(cls):
    """Shape of one component's grid."""
    return (N,) if one_dimensional(cls) else (N, N)


def make(cls, backend, **overrides):
    """Return a solver of this class, its two components not alike."""
    return build(cls, backend, n=N, symmetric=False, **overrides)


def gaussian(cls, dtype=np.complex64):
    """Return a smooth field of the shape this solver takes."""
    shape = grid_shape(cls)
    return beam((2, *shape) if coupled(cls) else shape, dtype=dtype)


def fusion(monkeypatch, backend, level):
    """Restrict a backend to one level of fusion, for the rest of the test."""
    keep = LEVELS[level]
    for flag in FUSION_FLAGS:
        if not getattr(type(backend), flag, False):
            continue
        monkeypatch.setattr(type(backend), flag, flag in keep, raising=False)


def potential(kind, cls):
    """Return a potential of this kind, shaped for this solver."""
    if kind == "none":
        return None
    shape = grid_shape(cls)
    real = np.ones(shape) * 1e-3
    if kind == "real":
        return real.astype(np.float32)
    return (real + 1j * np.ones(shape) * 1e-4).astype(np.complex64)


def propagate(cls, backend_name, level, monkeypatch, method="RK4", dtype=None, **kw):
    """Run one propagation with the backend held at this level of fusion."""
    solver = make(cls, backend_name, **kw)
    fusion(monkeypatch, solver._backend, level)
    out = solver.out_field(
        gaussian(cls, dtype or np.complex64),
        L,
        verbose=False,
        plot=False,
        splitting="lie",
        method=method,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("level", ["stage", "rhs"])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_each_rk4_level_matches_the_generic_one(
    backend_name, cls, level, kind, monkeypatch
):
    """Every level of RK4 fusion must give the generic answer."""
    if not getattr(get_backend(backend_name), "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    V = potential(kind, cls)
    fused = propagate(cls, backend_name, level, monkeypatch, V=V)
    generic = propagate(cls, backend_name, "generic", monkeypatch, V=V)
    difference = np.max(np.abs(fused - generic)) / np.max(np.abs(generic))
    assert difference < 1e-5, (
        f"{cls.__name__} at level {level!r} with a {kind} potential differs "
        f"from the generic path by {difference:.3e}"
    )
    if not coupled(cls):
        assert np.array_equal(fused, generic), (
            f"{cls.__name__} has one component, so the fused levels run the "
            f"same arithmetic as the generic path and must agree exactly"
        )


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_the_fused_levels_agree_bitwise(backend_name, cls, kind, monkeypatch):
    """The whole-stage kernels must not re-associate what the rhs ones do."""
    backend = get_backend(backend_name)
    if not getattr(backend, "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    if coupled(cls) and not backend.has_fused_coupled_rk4_rhs:
        pytest.skip(
            f"{backend_name} has no fused coupled rhs: the rhs level of "
            f"{cls.__name__} is the generic path, which "
            f"test_each_rk4_level_matches_the_generic_one holds to a tolerance"
        )
    V = potential(kind, cls)
    stage = propagate(cls, backend_name, "stage", monkeypatch, V=V)
    rhs = propagate(cls, backend_name, "rhs", monkeypatch, V=V)
    assert np.array_equal(stage, rhs), (
        f"{cls.__name__} with a {kind} potential differs between the "
        f"whole-stage and rhs levels by "
        f"{np.max(np.abs(stage - rhs)) / np.max(np.abs(rhs)):.3e}"
    )


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("level", ["stage", "rhs"])
def test_each_rk4_level_matches_in_double(backend_name, cls, level, monkeypatch):
    """The same, at the other splitting."""
    backend = get_backend(backend_name)
    if not getattr(backend, "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    if not backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    fused = propagate(cls, backend_name, level, monkeypatch, dtype=np.complex128)
    generic = propagate(cls, backend_name, "generic", monkeypatch, dtype=np.complex128)
    difference = np.max(np.abs(fused - generic)) / np.max(np.abs(generic))
    assert difference < 1e-12, f"{cls.__name__} differs by {difference:.3e}"
    if not coupled(cls):
        assert np.array_equal(fused, generic)


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_the_coupled_split_step_matches_the_generic_one(
    backend_name, cls, kind, monkeypatch
):
    """The interleaved split step must give the generic answer."""
    if not getattr(get_backend(backend_name), "has_fused_coupled_split_step", False):
        pytest.skip(f"{backend_name} has no fused coupled split step")
    V = potential(kind, cls)
    fused = propagate(cls, backend_name, "stage", monkeypatch, method="split_step", V=V)
    generic = propagate(
        cls, backend_name, "generic", monkeypatch, method="split_step", V=V
    )
    assert np.max(np.abs(fused - generic)) / np.max(np.abs(generic)) < 1e-5


def run_with_rabi(backend_name, level, monkeypatch, splitting, method, dtype):
    """Propagate a coupled field with a Rabi coupling at this level of fusion."""
    solver = make(CNLSE, backend_name)
    solver.omega = OMEGA
    fusion(monkeypatch, solver._backend, level)
    out = solver.out_field(
        gaussian(CNLSE, dtype),
        L,
        verbose=False,
        plot=False,
        splitting=splitting,
        method=method,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("splitting", ["lie", "strang"])
def test_the_fused_split_step_carries_the_rabi_coupling(
    backend_name, splitting, monkeypatch
):
    """The interleaved Rabi rotation must match the per-component one.

    Strang puts half of it on each side of the step, and both halves are
    inside the fused step: one left out of either side rotates the field by
    half as much again, which is far outside this tolerance.
    """
    if not getattr(get_backend(backend_name), "has_fused_coupled_split_step", False):
        pytest.skip(f"{backend_name} has no fused coupled split step")
    fused = run_with_rabi(
        backend_name, "stage", monkeypatch, splitting, "split_step", np.complex64
    )
    generic = run_with_rabi(
        backend_name, "generic", monkeypatch, splitting, "split_step", np.complex64
    )
    assert np.max(np.abs(fused - generic)) / np.max(np.abs(generic)) < 1e-5


@pytest.mark.skipif("CL" not in AVAILABLE_BACKENDS, reason="OpenCL not available")
@pytest.mark.parametrize("splitting", ["lie", "strang"])
@pytest.mark.parametrize("shape", [(1,), (1, 1, 1)])
def test_a_one_value_coupling_array_runs_as_its_value(splitting, shape):
    """An omega array of one value is that value, for a typed kernel too."""
    outputs = []
    for omega in (OMEGA, np.full(shape, OMEGA)):
        solver = make(CNLSE, "CL", omega=omega)
        out = solver.out_field(
            gaussian(CNLSE), L, verbose=False, plot=False, splitting=splitting
        )
        outputs.append(np.asarray(solver._backend.to_numpy(out)))
    scalar, array = outputs
    assert array.shape == scalar.shape
    # The array declines the fused step: the two paths differ by round-off.
    assert np.max(np.abs(array - scalar)) / np.max(np.abs(scalar)) < 1e-5


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize(
    "dtype, tolerance", [(np.complex64, 1e-5), (np.complex128, 1e-12)]
)
def test_the_fused_rk4_stage_carries_the_rabi_coupling(
    backend_name, dtype, tolerance, monkeypatch
):
    """The whole-stage kernel adds the coupling the generic slope adds.

    To a tolerance: the generic path also differs in the saturation sum, as
    ``test_each_rk4_level_matches_the_generic_one`` says.
    """
    backend = get_backend(backend_name)
    if not getattr(backend, "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    if dtype == np.complex128 and not backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    stage = run_with_rabi(backend_name, "stage", monkeypatch, "lie", "RK4", dtype)
    generic = run_with_rabi(backend_name, "generic", monkeypatch, "lie", "RK4", dtype)
    difference = np.max(np.abs(stage - generic)) / np.max(np.abs(generic))
    assert difference < tolerance, f"differs by {difference:.3e}"


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize(
    "method, splitting",
    [("split_step", "lie"), ("split_step", "strang"), ("RK4", "lie")],
)
def test_a_linear_rabi_run_follows_its_closed_form(backend_name, method, splitting):
    """Without interaction or loss the coupling commutes with diffraction.

    The two components share a wavenumber, so the first one keeps
    cos^2(OMEGA z / 2) of the power whatever the beam does, on the most
    fused path the backend has.
    """
    solver = make(CNLSE, backend_name, n2=0, n12=0, alpha=0, omega=OMEGA)
    field = gaussian(CNLSE)
    field[1] = 0
    out = solver.out_field(
        field,
        L,
        verbose=False,
        plot=False,
        normalize=False,
        delta_z=L / RABI_STEPS,
        splitting=splitting,
        method=method,
    )
    power = np.sum(np.abs(np.asarray(solver._backend.to_numpy(out))) ** 2, axis=(1, 2))
    share = power[0] / power.sum()
    assert share == pytest.approx(np.cos(OMEGA * L / 2) ** 2, abs=RABI_SHARE_ATOL)


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_the_top_level_is_the_one_taken(backend_name, cls, monkeypatch):
    """The most fused path must be the one a plain run gets."""
    if not getattr(get_backend(backend_name), "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    solver = make(cls, backend_name)
    kernels = type(solver._backend.kernels)
    top = "rk4_stage_coupled_fused" if coupled(cls) else "rk4_stage_fused"
    lower = ("rk4_rhs_fused", "rk4_rhs_coupled_fused")
    counts: dict[str, int] = {}
    for name in (top, *lower):
        original = getattr(kernels, name, None)
        if original is None:
            continue

        def spy(self, *args, _name=name, _original=original, **kwargs):
            counts[_name] = counts.get(_name, 0) + 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(kernels, name, spy)

    solver.out_field(
        gaussian(cls), L, verbose=False, plot=False, splitting="lie", method="RK4"
    )
    assert counts.get(top, 0) > 0, (
        f"{cls.__name__} on {backend_name} never reached {top}: {counts}"
    )
    assert counts.get(top, 0) % 4 == 0, "RK4 takes four stages a step"
    for name in lower:
        assert name not in counts, (
            f"{cls.__name__} went through {name}, so the slope was written to "
            f"memory and read straight back"
        )


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    "method, splitting",
    [("split_step", "lie"), ("split_step", "strang"), ("RK4", "lie")],
)
@pytest.mark.parametrize("omega", [None, OMEGA])
def test_a_fused_run_splits_no_components(
    backend_name, cls, method, splitting, omega, monkeypatch
):
    """The point of the coupled kernels is that they split nothing.

    A Rabi coupling included: it rotates the components into each other in
    the kernels' own pass, so it is no reason to take them apart.
    """
    backend = get_backend(backend_name)
    if not getattr(backend, "has_fused_coupled_split_step", False):
        pytest.skip(f"{backend_name} has no fused coupled path")
    if method == "RK4" and omega is not None and not backend.has_fused_rk4_stage:
        pytest.skip("only the whole-stage kernel carries the coupling in RK4")
    solver = make(cls, backend_name)
    solver.omega = omega
    calls = []
    for name in ("_take_components", "_set_components"):
        original = getattr(type(solver), name)

        def spy(self, *args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(type(solver), name, spy)

    solver.out_field(
        gaussian(cls),
        L,
        verbose=False,
        plot=False,
        splitting=splitting,
        method=method,
    )
    assert not calls, (
        f"{backend_name} declares a fused coupled path but {method} still "
        f"split the field: {sorted(set(calls))}"
    )


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_a_batch_takes_a_fused_path_only_where_its_kernels_take_one(backend_name, cls):
    """Kernels taking scalars and one field must send a batch to the generic path."""
    solver = make(cls, backend_name)
    batched = np.stack([gaussian(cls)] * 3)
    takes_a_batch = coupled(cls) and backend_name in BATCH_FUSED_BACKENDS
    assert solver._can_fuse(batched) == takes_a_batch
    assert solver._can_fuse(gaussian(cls))


@pytest.mark.parametrize("backend_name", SCALAR_FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
def test_a_batched_parameter_declines_too(backend_name, cls):
    """A per-simulation parameter cannot be passed as a scalar either."""
    solver = make(cls, backend_name)
    solver._alpha_half = np.array([1.0, 2.0, 3.0])
    assert not solver._can_fuse(gaussian(cls))


@pytest.mark.parametrize("backend_name", SCALAR_FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
def test_a_batched_coupling_declines_the_fused_stage(backend_name, cls):
    """The stage kernel takes the Rabi coupling as a scalar, like the rest."""
    solver = make(cls, backend_name)
    solver.omega = np.array([1.0, 2.0, 3.0])
    assert not solver._can_fuse(gaussian(cls))


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_a_non_local_run_declines_every_fused_path(backend_name, cls):
    """Non-locality smooths the intensity, which the fused kernels skip."""
    solver = make(cls, backend_name, nl_length=5 * window / N)
    assert solver.nl_length > 0
    assert not solver._can_fuse(gaussian(cls))


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
def test_a_batched_run_still_gives_the_same_answer(backend_name, monkeypatch):
    """Falling back must be a fallback, not a different answer."""
    single = propagate(CNLSE, backend_name, "stage", monkeypatch)
    solver = make(CNLSE, backend_name)
    out = np.asarray(
        solver._backend.to_numpy(
            solver.out_field(
                np.stack([gaussian(CNLSE)] * 3),
                L,
                verbose=False,
                plot=False,
                splitting="lie",
                method="RK4",
            )
        )
    )
    for i in range(3):
        assert np.max(np.abs(out[i] - single)) / np.max(np.abs(single)) < 1e-5


@pytest.mark.parametrize("backend_name", BATCH_FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    "method, splitting, kernel",
    [
        ("split_step", "strang", "split_step_coupled_fused"),
        ("RK4", "lie", "rk4_stage_coupled_fused"),
    ],
)
def test_a_batch_of_its_own_parameters_takes_the_fused_path(
    backend_name, cls, method, splitting, kernel, monkeypatch
):
    """Each member runs at its own n2, coupling and potential, as on the CPU."""
    per_member = MEMBER_FACTORS.reshape(-1, *[1] * (len(grid_shape(cls)) + 1))
    grid = 1e-3 * np.abs(gaussian(cls)[0])
    overrides = {
        "n2": PHYSICS_N2 * per_member,
        "omega": OMEGA * per_member,
        "V": np.stack([f * grid for f in MEMBER_FACTORS]).astype(np.float32),
    }
    field = np.stack([gaussian(cls)] * len(MEMBER_FACTORS))
    # On the instance, as other tests leave a bound method there that would
    # shadow a spy on the class.
    kernels = get_backend(backend_name).kernels
    spy = Mock(wraps=getattr(kernels, kernel))
    monkeypatch.setattr(kernels, kernel, spy)
    outs = {}
    for name in ("CPU", backend_name):
        solver = make(cls, name, **overrides)
        out = solver.out_field(
            field.copy(),
            L,
            verbose=False,
            plot=False,
            splitting=splitting,
            method=method,
        )
        assert solver.backend == name, f"the batch left {name}"
        outs[name] = np.asarray(solver._backend.to_numpy(out))
    assert spy.called, f"a batch on {backend_name} never reached {kernel}"
    error = np.linalg.norm(outs[backend_name] - outs["CPU"])
    assert error / np.linalg.norm(outs["CPU"]) < BATCH_RTOL
