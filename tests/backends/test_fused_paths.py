"""Tests for the fused kernel paths: same answer, and actually taken."""

from collections import Counter
from functools import partialmethod
from unittest.mock import Mock

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, PHYSICS, gaussian as beam, make as build
from NLSE import CNLSE, NLSE, CNLSE_1d, Method, NLSE_1d, Splitting
from NLSE.backends import get_backend

# Every flag that puts a step on a shorter path than the generic one. A level
# is defined by which of these are left on, so a new capability has to be
# added here or the levels below it stop being reachable in these tests.
FUSION_FLAGS = (
    "has_fused_rk4_stage",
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
# Potential of the coupled step, relative to the beam's amplitude, dimensionless.
POTENTIAL_SCALE = 1e-3
# Second component's potential, as a multiple of the first's.
SECOND_POTENTIAL_FACTOR = 2
# Shape of the field handed to a refused step: two components on a 16 x 16 grid.
REFUSED_FIELD_SHAPE = (2, 16, 16)
# A coupled step and each component's loss: 2 * loss * step is 0.04 and 0.02, inside
# the solved step's range.
GENERAL_STEP = 1e-2
GENERAL_LOSSES = (2.0, 1.0)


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


def propagate(
    cls, backend_name, level, monkeypatch, method=Method.RK4, dtype=None, **kw
):
    """Run one propagation with the backend held at this level of fusion."""
    solver = make(cls, backend_name, **kw)
    fusion(monkeypatch, solver._backend, level)
    out = solver.out_field(
        gaussian(cls, dtype or np.complex64),
        L,
        verbose=False,
        plot=False,
        splitting=Splitting.LIE,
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
    """A fused RK4 level matches the unfused run in double precision."""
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
    fused = propagate(
        cls, backend_name, "stage", monkeypatch, method=Method.SPLIT_STEP, V=V
    )
    generic = propagate(
        cls, backend_name, "generic", monkeypatch, method=Method.SPLIT_STEP, V=V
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
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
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
        backend_name, "stage", monkeypatch, splitting, Method.SPLIT_STEP, np.complex64
    )
    generic = run_with_rabi(
        backend_name, "generic", monkeypatch, splitting, Method.SPLIT_STEP, np.complex64
    )
    assert np.max(np.abs(fused - generic)) / np.max(np.abs(generic)) < 1e-5


@pytest.mark.skipif("CL" not in AVAILABLE_BACKENDS, reason="OpenCL not available")
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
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
    stage = run_with_rabi(
        backend_name, "stage", monkeypatch, Splitting.LIE, Method.RK4, dtype
    )
    generic = run_with_rabi(
        backend_name, "generic", monkeypatch, Splitting.LIE, Method.RK4, dtype
    )
    difference = np.max(np.abs(stage - generic)) / np.max(np.abs(generic))
    assert difference < tolerance, f"differs by {difference:.3e}"


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize(
    "method, splitting",
    [
        (Method.SPLIT_STEP, Splitting.LIE),
        (Method.SPLIT_STEP, Splitting.STRANG),
        (Method.RK4, Splitting.LIE),
    ],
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


def spied(self, original, seen, name, *args, **kwargs):
    """Call original, noting its name in seen."""
    seen.append(name)
    return original(self, *args, **kwargs)


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_the_top_level_is_the_one_taken(backend_name, cls, monkeypatch):
    """The most fused path must be the one a plain run gets."""
    if not getattr(get_backend(backend_name), "has_fused_rk4_stage", False):
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    solver = make(cls, backend_name)
    kernels = type(solver._backend.kernels)
    top = "rk4_stage_coupled_fused" if coupled(cls) else "rk4_stage_fused"
    lower = ("rk4_rhs_coupled_fused",)
    seen: list[str] = []
    for name in (top, *lower):
        original = getattr(kernels, name, None)
        if original is None:
            continue
        monkeypatch.setattr(kernels, name, partialmethod(spied, original, seen, name))

    solver.out_field(
        gaussian(cls),
        L,
        verbose=False,
        plot=False,
        splitting=Splitting.LIE,
        method=Method.RK4,
    )
    counts = Counter(seen)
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
    [
        (Method.SPLIT_STEP, Splitting.LIE),
        (Method.SPLIT_STEP, Splitting.STRANG),
        (Method.RK4, Splitting.LIE),
    ],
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
    if method == Method.RK4 and omega is not None and not backend.has_fused_rk4_stage:
        pytest.skip("only the whole-stage kernel carries the coupling in RK4")
    solver = make(cls, backend_name)
    solver.omega = omega
    calls = []
    for name in ("_take_components", "_set_components"):
        original = getattr(type(solver), name)
        monkeypatch.setattr(
            type(solver), name, partialmethod(spied, original, calls, name)
        )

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
def test_a_non_local_run_declines_every_fused_path(backend_name, cls):
    """Non-locality smooths the intensity, which the fused kernels skip."""
    solver = make(cls, backend_name, nl_length=5 * window / N)
    assert solver.nl_length > 0
    assert not solver._can_fuse()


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
                splitting=Splitting.LIE,
                method=Method.RK4,
            )
        )
    )
    for i in range(3):
        assert np.max(np.abs(out[i] - single)) / np.max(np.abs(single)) < 1e-5


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", COUPLED, ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    "method, splitting",
    [(Method.SPLIT_STEP, Splitting.STRANG), (Method.RK4, Splitting.LIE)],
)
def test_a_batch_of_its_own_parameters_takes_the_fused_path(
    backend_name, cls, method, splitting, monkeypatch
):
    """Each member runs at its own n2, coupling and potential, as on the CPU."""
    backend = get_backend(backend_name)
    if method == Method.SPLIT_STEP:
        kernel = "split_step_coupled_fused"
    elif backend.has_fused_rk4_stage:
        kernel = "rk4_stage_coupled_fused"
    else:
        kernel = "rk4_rhs_coupled_fused"
    per_member = MEMBER_FACTORS.reshape(-1, *[1] * (len(grid_shape(cls)) + 1))
    grid = 1e-3 * np.abs(gaussian(cls)[0])
    overrides = {
        "n2": PHYSICS_N2 * per_member,
        "omega": OMEGA * per_member,
        "V": np.stack([f * grid for f in MEMBER_FACTORS]).astype(np.float32),
    }
    if kernel == "rk4_rhs_coupled_fused":
        # The slope kernel has no Rabi term: a coupled run takes the generic one.
        del overrides["omega"]
    field = np.stack([gaussian(cls)] * len(MEMBER_FACTORS))
    assert_batch_takes(
        kernel, backend_name, cls, field, overrides, method, splitting, monkeypatch
    )


@pytest.mark.parametrize("backend_name", FUSED_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, NLSE_1d], ids=lambda c: c.__name__)
@pytest.mark.parametrize("shared", [True, False], ids=["shared_V", "own_V"])
def test_a_batch_of_its_own_n2_takes_the_fused_stage(
    backend_name, cls, shared, monkeypatch
):
    """Each member runs at its own n2, one V shared or its own, as on the CPU."""
    if not get_backend(backend_name).has_fused_rk4_stage:
        pytest.skip(f"{backend_name} has no fused RK4 stage")
    grid = POTENTIAL_SCALE * np.abs(gaussian(cls))
    per_member = MEMBER_FACTORS.reshape(-1, *[1] * len(grid_shape(cls)))
    V = grid if shared else np.stack([f * grid for f in MEMBER_FACTORS])
    overrides = {"n2": PHYSICS_N2 * per_member, "V": V.astype(np.float32)}
    field = np.stack([gaussian(cls)] * len(MEMBER_FACTORS))
    assert_batch_takes(
        "rk4_stage_fused",
        backend_name,
        cls,
        field,
        overrides,
        Method.RK4,
        Splitting.LIE,
        monkeypatch,
    )


def assert_batch_takes(
    kernel, backend_name, cls, field, overrides, method, splitting, monkeypatch
):
    """Assert a batch on the backend reaches ``kernel`` and matches the CPU."""
    # On the instance, as other tests leave a bound method there that would
    # shadow a spy on the class; in its dict, which monkeypatch empties again,
    # where setattr would leave one more.
    kernels = get_backend(backend_name).kernels
    spy = Mock(wraps=getattr(kernels, kernel))
    monkeypatch.setitem(vars(kernels), kernel, spy)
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


@pytest.mark.skipif("MLX" not in FUSED_BACKENDS, reason="MLX has no fused path")
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_mlx_fused_coupled_step_keeps_each_component_its_potential(
    splitting, monkeypatch
):
    """V2 differs from V: a swapped potential or a wrong slice of the arguments shows."""
    kernels = get_backend("MLX").kernels
    spy = Mock(wraps=kernels.split_step_coupled_fused)
    monkeypatch.setattr(kernels, "split_step_coupled_fused", spy)
    V = POTENTIAL_SCALE * np.abs(gaussian(CNLSE)[0])
    outs = {}
    for name in ("CPU", "MLX"):
        solver = make(CNLSE, name, omega=OMEGA, V=V.astype(np.float32))
        solver.V2 = (SECOND_POTENTIAL_FACTOR * V).astype(np.float32)
        out = solver.out_field(
            gaussian(CNLSE).copy(),
            L,
            verbose=False,
            plot=False,
            splitting=splitting,
            method=Method.SPLIT_STEP,
        )
        outs[name] = np.asarray(solver._backend.to_numpy(out))
    assert spy.called, "the run never reached split_step_coupled_fused"
    error = np.linalg.norm(outs["MLX"] - outs["CPU"])
    assert error / np.linalg.norm(outs["CPU"]) < BATCH_RTOL


@pytest.mark.skipif("MLX" not in FUSED_BACKENDS, reason="MLX has no fused path")
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_mlx_general_coupled_step_is_the_solved_one(splitting):
    """Losses only the device knows compile, and step as the ones the host reads."""
    kernels = get_backend("MLX").kernels
    rng = np.random.default_rng(0)
    parts = rng.standard_normal((2, *REFUSED_FIELD_SHAPE))
    field = kernels.mx.array((parts[0] + 1j * parts[1]).astype(np.complex64))
    propagator = kernels.mx.ones(REFUSED_FIELD_SHAPE, dtype=kernels.mx.complex64)
    medium = (1.0, 0.5, 0.5, 1.0, 10.0, 20.0)
    solved, general = (
        kernels.split_step_coupled_fused(
            field,
            propagator,
            None,
            None,
            GENERAL_STEP,
            *alphas,
            *medium,
            splitting,
            (-2, -1),
            None,
        )
        for alphas in (GENERAL_LOSSES, map(kernels.mx.array, GENERAL_LOSSES))
    )
    np.testing.assert_allclose(np.asarray(general), np.asarray(solved), atol=1e-5)
    modes = {key[-1] for key in kernels._SPLIT_STEP_COUPLED_CACHE}
    assert {kernels.LossMode.SOLVED, kernels.LossMode.GENERAL} <= modes


@pytest.mark.skipif("MLX" not in FUSED_BACKENDS, reason="MLX has no fused path")
def test_mlx_fused_coupled_step_refuses_yoshida():
    """A splitting without a fused step raises and leaves no cache entry."""
    kernels = get_backend("MLX").kernels
    rng = np.random.default_rng(0)
    field = (
        rng.standard_normal(REFUSED_FIELD_SHAPE)
        + 1j * rng.standard_normal(REFUSED_FIELD_SHAPE)
    ).astype(np.complex64)
    with pytest.raises(ValueError, match="No fused coupled step"):
        kernels.split_step_coupled_fused(
            kernels.mx.array(field),
            kernels.mx.zeros(REFUSED_FIELD_SHAPE, dtype=kernels.mx.complex64),
            None,
            None,
            1e-6,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            Splitting.YOSHIDA,
            (-2, -1),
            None,
        )
    assert all(
        key[0] is not Splitting.YOSHIDA for key in kernels._SPLIT_STEP_COUPLED_CACHE
    )
