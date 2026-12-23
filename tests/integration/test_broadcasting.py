"""Broadcasting a batch of simulations must agree with running them one by one."""

import math

import numpy as np
import pytest
from helpers import (
    ARGUMENTS,
    AVAILABLE_BACKENDS,
    PRECISION_COMPLEX,
    WAIST,
    WINDOW,
    as_numpy,
    field_shape,
    random_field,
)
from NLSE import CNLSE, DDGPE, GPE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d, Splitting
from NLSE.backends import get_backend
from NLSE.kernels import cpu as cpu_kernels, templating
from NLSE.kernels.cpu import _pick_member

if "MLX" in AVAILABLE_BACKENDS:
    from NLSE.backends import mlx_backend

    MLX_OPEN_SEGMENT = mlx_backend.MLXBackend.open_segment
# Each segment the MLX backend ran, True where the Metal step took it.
NATIVE_STEP_OFFERED = []


def _recorded_open_segment(self, segment):
    """Open a segment on MLX and record whether the native step took it."""
    stepper = MLX_OPEN_SEGMENT(self, segment)
    NATIVE_STEP_OFFERED.append(stepper is not None)
    return stepper


N = 32
COUNT = 3
# A batch of one is the edge case: a (1, 1, 1) parameter holds a single element
# and can pass a naive "is this batched?" test, reaching the kernels as a raw array.
BATCH_SIZES = [1, 2, 3]
Z = 1e-3
DELTA_Z = 1e-4
# V/m. The runs here do not normalize the field, and at an amplitude of 1
# the ends of N2_VALUES gave the same output to 3e-7, under every tolerance
# below. At this one they are 0.69 rad apart at the centre of the beam.
FIELD_AMPLITUDE = 1e4

N2_VALUES = np.linspace(-1.6e-9, -1e-10, COUNT)
ALPHA_VALUES = np.array([0.0, 5.0, 20.0])
POWER_VALUES = np.array([0.1, 0.5, 1.05])  # W, one per member of a batch of COUNT
# Factors on n2 along a second batch axis, so that one parameter spans two.
SECOND_AXIS_SCALES = np.array([1.0, 0.5, 0.25])
# Factors on the potential, one per member, so that each has its own.
POTENTIAL_SCALES = np.linspace(1.0, 0.25, COUNT)
# The factors a stand-in kernel was called with, and the one it is handed.
KERNEL_CALLS: list = []
ONE_VALUE = 2.0
# A medium term's values per member, by constructor name, for the grid tests.
TERM_VALUES = {"n2": N2_VALUES, "alpha": ALPHA_VALUES, "Isat": None}
# Field amplitudes of the members of a batch that shares one grid medium.
MEMBER_AMPLITUDES = np.array([1.0, 0.5, 0.25])

BASE = {
    "power": 1.05,
    "window": WINDOW,
    "L": 10e-3,
    "NX": N,
    "NY": N,
    "Isat": 10e4,
}

# Saturation intensities, W/m^2, around the beam's peak of 1.3e5 W/m^2 at
# FIELD_AMPLITUDE: from deep saturation to almost none.
ISAT_VALUES = np.array([1e4, 1e5, 1e6])
# A non-local length of a few cells, so the grid resolves it, in m.
NONLOCAL_LENGTH = 4 * WINDOW / N
# Same tolerance as the batch tests below: float32 runs of the same graph.
MEMBER_RTOL = 1e-4
MEMBER_ATOL_FRACTION = 1e-5
# A grid of one value against those numbers, max |difference| / max |run|:
# 0 on CPU and CL (M3 Max); MLX's native step reads float32 maps, 2.5e-7 to
# 7.9e-7 there (test_metal_segment.py's CONSTANT_GRID_TOL).
CONSTANT_GRID_FRACTION = 2e-6
N21_FRACTION = 0.5  # n21 / n12 (dimensionless): a cross term of its own
# Each solver's run for the constant-grid test, in its z unit (helpers.ARGUMENTS'),
# of SOLVER_STEPS steps: n2 x 1.5 moves NLSE_1d's, NLSE_3d's, CNLSE_1d's, GPE's
# and DDGPE's run by 0.30, 0.13, 0.28, 1.1e-3 and 8.9e-3 of its peak, on the CPU;
# NLSE's, local and RK4, by 0.16.
SOLVER_RUN = {
    NLSE: 1e-3,
    NLSE_1d: 1e-3,
    NLSE_3d: 2e-4,
    CNLSE_1d: 1e-3,
    GPE: 1e-4,
    DDGPE: 1.0,
}
SOLVER_STEPS = 4
# Solvers and schemes of the constant-grid test: DDGPE's out_field takes no method.
SOLVER_RUNS = [
    (cls, method)
    for cls in SOLVER_RUN
    for method in (Method.SPLIT_STEP, Method.RK4)
    if cls is not DDGPE or method is Method.SPLIT_STEP
]
# Medium layouts of the kernel-choice test: only "grid" spreads n2 on the grid.
MEDIUM_LAYOUTS = ["scalar", "per_member", "grid"]
# Solvers and widths of the ramp test, which runs local RK4 on the fused stage.
RAMP_CASES = [
    (NLSE, np.complex64),
    (NLSE, np.complex128),
    (NLSE_1d, np.complex64),
    (NLSE_3d, np.complex64),
    (GPE, np.complex64),
]
# Fields and maps of the ramp test: one field; a batch sharing the maps; a
# batch with a map per member, the ramp times RAMP_MEMBER_SCALES.
RAMP_LAYOUTS = ["one", "shared", "own"]
RAMP_MEMBER_SCALES = np.linspace(1.0, 2.0, COUNT)
# max |run - CPU| / max |CPU| on a ramped medium. complex64: float32 round-off,
# 3.7e-7 at most; complex128: 3.6e-16 at most, a decade under the bound (CUPY
# and CL on an RTX 3050; complex64 also CL on an M3 Max).
RAMP_TOLERANCE = {np.complex64: 1e-4, np.complex128: 4e-15}


def make_solver(backend_name, n2, alpha, V):
    """Build a small NLSE solver with a fixed step."""
    simu = NLSE(alpha=alpha, n2=n2, V=V, backend=backend_name, **BASE)
    return simu


def grids(backend_name):
    """Return a shared potential and a single-simulation input field."""
    probe = make_solver(backend_name, N2_VALUES[0], 0.0, None)
    V = (-1e-4 * np.exp(-(probe.XX**2 + probe.YY**2) / (70e-6) ** 2)).astype(np.float32)
    profile = np.exp(-(probe.XX**2 + probe.YY**2) / WAIST**2)
    field = (FIELD_AMPLITUDE * profile).astype(PRECISION_COMPLEX)
    return V, field


def propagate(simu, field, method, splitting=Splitting.LIE):
    """Propagate a copy of the field and return the result as numpy."""
    out = simu.out_field(
        field.copy(),
        Z,
        verbose=False,
        plot=False,
        method=method,
        splitting=splitting,
        normalize=False,
        delta_z=DELTA_Z,
    )
    return np.asarray(as_numpy(simu, out))


# case -> (n2 per simulation, alpha per simulation). A case where both stay
# constant is the field-only batch: nothing but the field carries the axis.
CASES = {
    "field_only": (None, None),
    "batched_n2": (N2_VALUES, None),
    "batched_alpha": (None, ALPHA_VALUES),
}


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("with_potential", [False, True], ids=["no_V", "shared_V"])
def test_batch_matches_individual_runs(backend_name, method, case, with_potential):
    """Each slice of a batched run must equal that simulation run on its own."""
    n2_values, alpha_values = CASES[case]
    V, field = grids(backend_name)
    if not with_potential:
        V = None

    n2_batched = (
        N2_VALUES[0]
        if n2_values is None
        else np.asarray(n2_values).reshape(COUNT, 1, 1)
    )
    alpha_batched = (
        0.0 if alpha_values is None else np.asarray(alpha_values).reshape(COUNT, 1, 1)
    )

    batched = make_solver(backend_name, n2_batched, alpha_batched, V)
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), method)

    assert got.shape == (COUNT, N, N), f"batched run returned {got.shape}"
    assert np.all(np.isfinite(got)), (
        "batched run produced non-finite values: a shared grid was indexed past its end"
    )

    for index in range(COUNT):
        n2 = N2_VALUES[0] if n2_values is None else float(n2_values[index])
        alpha = 0.0 if alpha_values is None else float(alpha_values[index])
        alone = make_solver(backend_name, n2, alpha, V)
        expected = propagate(alone, field, method)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=(
                f"{backend_name}/{method}/{case}: batch slice {index} "
                f"(n2={n2:.3e}, alpha={alpha:g}) differs from the same "
                f"simulation run on its own"
            ),
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_double_precision_batch_matches_individual_runs(backend_name):
    """Broadcasting must hold in double precision too, where supported."""
    backend = get_backend(backend_name)
    if not backend.supports_double_precision():
        pytest.skip(f"{backend_name} does not support double precision")
    V, field = grids(backend_name)
    field = field.astype(np.complex128)
    n2_batched = N2_VALUES.reshape(COUNT, 1, 1)

    batched = make_solver(backend_name, n2_batched, 0.0, V)
    got = propagate(
        batched,
        np.broadcast_to(field, (COUNT, N, N)),
        Method.SPLIT_STEP,
        Splitting.STRANG,
    )

    for index in range(COUNT):
        alone = make_solver(backend_name, float(N2_VALUES[index]), 0.0, V)
        expected = propagate(alone, field, Method.SPLIT_STEP, Splitting.STRANG)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-8,
            atol=1e-10 * float(np.max(np.abs(expected))),
            err_msg=f"double-precision batch slice {index} differs",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_shared_grid_is_not_indexed_past_its_end(backend_name):
    """A batch on a shared grid must not index past its end into stale memory."""
    V, field = grids(backend_name)
    V = np.zeros_like(V)
    batched = make_solver(backend_name, N2_VALUES[0], 0.0, V)
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)

    for index in range(1, COUNT):
        np.testing.assert_array_equal(
            got[index],
            got[0],
            err_msg=(
                f"{backend_name}: slice {index} differs from slice 0 although "
                f"every simulation in the batch is identical"
            ),
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_batch_convolves_against_the_shared_kernel(backend_name):
    """A batched run must reach the non-local kernels too."""
    _, field = grids(backend_name)
    alpha_batched = np.asarray(ALPHA_VALUES).reshape(COUNT, 1, 1)

    batched = NLSE(
        alpha=alpha_batched,
        n2=N2_VALUES[0],
        V=None,
        backend=backend_name,
        nl_length=NONLOCAL_LENGTH,
        **BASE,
    )
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)
    assert got.shape == (COUNT, N, N)

    for index in range(COUNT):
        alone = NLSE(
            alpha=float(ALPHA_VALUES[index]),
            n2=N2_VALUES[0],
            V=None,
            backend=backend_name,
            nl_length=NONLOCAL_LENGTH,
            **BASE,
        )
        expected = propagate(alone, field, Method.SPLIT_STEP)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=(
                f"{backend_name}: non-local batch slice {index} "
                f"(alpha={ALPHA_VALUES[index]:g}) differs from the same "
                f"simulation run on its own"
            ),
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("count", BATCH_SIZES)
@pytest.mark.parametrize("with_potential", [False, True], ids=["no_V", "shared_V"])
def test_any_batch_size_matches_individual_runs(backend_name, count, with_potential):
    """Every batch size must work, including one."""
    V, field = grids(backend_name)
    if not with_potential:
        V = None
    values = np.linspace(N2_VALUES[0], N2_VALUES[-1], count)
    batched = make_solver(backend_name, values.reshape(count, 1, 1), 0.0, V)
    got = propagate(batched, np.broadcast_to(field, (count, N, N)), Method.SPLIT_STEP)

    assert got.shape == (count, N, N)
    for index, value in enumerate(values):
        alone = make_solver(backend_name, float(value), 0.0, V)
        expected = propagate(alone, field, Method.SPLIT_STEP)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=f"{backend_name}: batch of {count}, slice {index} differs",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("with_potential", [False, True], ids=["no_V", "shared_V"])
def test_a_two_axis_batch_matches_the_same_runs_on_one_axis(
    backend_name, method, with_potential
):
    """A grid search over two parameters is the same runs laid out on a grid."""
    V, field = grids(backend_name)
    if not with_potential:
        V = None
    shape = (COUNT, ALPHA_VALUES.size)
    n2 = N2_VALUES.reshape(-1, 1, 1, 1)
    alpha = ALPHA_VALUES.reshape(1, -1, 1, 1)

    on_a_grid = make_solver(backend_name, n2, alpha, V)
    got = propagate(on_a_grid, np.broadcast_to(field, (*shape, N, N)), method)

    members = COUNT * ALPHA_VALUES.size
    in_a_row = make_solver(
        backend_name,
        np.broadcast_to(n2, (*shape, 1, 1)).reshape(members, 1, 1),
        np.broadcast_to(alpha, (*shape, 1, 1)).reshape(members, 1, 1),
        V,
    )
    expected = propagate(in_a_row, np.broadcast_to(field, (members, N, N)), method)

    assert got.shape == (*shape, N, N), f"two-axis batch returned {got.shape}"
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(
        got.reshape(expected.shape),
        expected,
        rtol=1e-4,
        atol=1e-5 * scale,
        err_msg=f"{backend_name}/{method}: a member got another member's values",
    )
    # Both parameters have to reach the kernel, or the grid is a grid of copies.
    assert np.max(np.abs(got[0, 0] - got[1, 0])) > 1e-2 * scale, "n2 was not swept"
    assert np.max(np.abs(got[0, 0] - got[0, 1])) > 1e-4 * scale, "alpha was not swept"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize(
    ("second_axis", "with_potential"),
    [(SECOND_AXIS_SCALES, False), (np.ones(1), True)],
    ids=["n2_over_both_axes", "n2_over_the_first_axis_shared_V"],
)
def test_one_parameter_on_a_two_axis_batch_keeps_every_value(
    backend_name, second_axis, with_potential
):
    """One parameter may span both batch axes, or only the first of them."""
    V, field = grids(backend_name)
    if not with_potential:
        V = None
    shape = (COUNT, SECOND_AXIS_SCALES.size)
    members = COUNT * SECOND_AXIS_SCALES.size
    n2 = N2_VALUES.reshape(-1, 1, 1, 1) * second_axis.reshape(1, -1, 1, 1)

    on_a_grid = make_solver(backend_name, n2, 0.0, V)
    got = propagate(
        on_a_grid, np.broadcast_to(field, (*shape, N, N)), Method.SPLIT_STEP
    )
    in_a_row = make_solver(
        backend_name,
        np.broadcast_to(n2, (*shape, 1, 1)).reshape(members, 1, 1),
        0.0,
        V,
    )
    expected = propagate(
        in_a_row, np.broadcast_to(field, (members, N, N)), Method.SPLIT_STEP
    )

    np.testing.assert_allclose(
        got.reshape(expected.shape),
        expected,
        rtol=1e-4,
        atol=1e-5 * float(np.max(np.abs(expected))),
        err_msg=f"{backend_name}: a member got another member's n2",
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("with_potential", [False, True], ids=["no_V", "shared_V"])
def test_a_one_value_parameter_reaches_every_member(backend_name, with_potential):
    """A ``(1, 1, 1)`` parameter broadcasts against a batch of fields."""
    V, field = grids(backend_name)
    if not with_potential:
        V = None
    n2 = np.full((1, 1, 1), N2_VALUES[0])
    batched = make_solver(backend_name, n2, 0.0, V)
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)

    alone = make_solver(backend_name, float(N2_VALUES[0]), 0.0, V)
    expected = propagate(alone, field, Method.SPLIT_STEP)
    for index in range(COUNT):
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=f"{backend_name}: member {index} was not propagated",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_size_one_leading_axis_on_a_potential_is_shared(backend_name):
    """A ``(1, 4, N, N)`` potential is shared by a ``(COUNT, 4, N, N)`` batch.

    numpy gives a size-one leading axis to every member. The CPU loop indexed
    it by member and failed past its end; CL and MLX already shared it.
    """
    V, field = grids(backend_name)
    V_shared = np.broadcast_to(V, (1, 4, N, N)).copy()
    field_4 = np.broadcast_to(field, (4, N, N)).copy()
    n2 = N2_VALUES.reshape(COUNT, 1, 1, 1)
    batched = make_solver(backend_name, n2, 0.0, V_shared)
    got = propagate(
        batched, np.broadcast_to(field_4, (COUNT, 4, N, N)).copy(), Method.SPLIT_STEP
    )

    for index in range(COUNT):
        alone = make_solver(
            backend_name,
            float(N2_VALUES[index]),
            0.0,
            np.broadcast_to(V, (4, N, N)).copy(),
        )
        expected = propagate(alone, field_4, Method.SPLIT_STEP)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=f"{backend_name}: member {index} differs from its own run",
        )


def test_a_potential_whose_leading_axis_fits_nothing_is_refused_by_shape():
    """A ``(2, 4, N, N)`` potential beside a ``(COUNT, 4, N, N)`` field is a ValueError.

    The CPU loop used to index the potential by member and fail with a bare
    IndexError past its end. The message now names both shapes.
    """
    field = np.zeros((COUNT, 4, N, N))
    V_bad = np.zeros((2, 4, N, N))
    with pytest.raises(ValueError) as error:
        _pick_member([field, V_bad], 0, frozenset())
    assert str((2, 4, N, N)) in str(error.value), str(error.value)
    assert str((COUNT, 4, N, N)) in str(error.value), str(error.value)


def counted_scale(field, factor):
    """Stand in for a kernel: note the factor, scale the field by it."""
    KERNEL_CALLS.append(factor)
    field *= factor
    return field


def test_a_one_value_array_runs_the_field_in_one_call():
    """Catches a size-1 parameter sending an unbatched field row by row."""
    KERNEL_CALLS.clear()
    scale = cpu_kernels._broadcast_batch(1)(counted_scale)
    field = np.ones((N, N), dtype=PRECISION_COMPLEX)
    scale(field, np.array([ONE_VALUE]))
    assert len(KERNEL_CALLS) == 1, f"{len(KERNEL_CALLS)} kernel calls for one field"
    np.testing.assert_array_equal(field, ONE_VALUE)


def test_the_cpu_loop_refuses_a_parameter_that_does_not_broadcast():
    """Three values against two fields is an error, not the first two values."""
    _, field = grids("CPU")
    fields = np.broadcast_to(field, (COUNT - 1, N, N)).copy()
    g = np.linspace(1.0, 2.0, COUNT).reshape(COUNT, 1, 1)
    with pytest.raises(ValueError, match="does not broadcast"):
        cpu_kernels.square_mod_nl_prop(fields, DELTA_Z, 0.0, g, BASE["Isat"])


def term_values(term):
    """Return a medium term's value per member: TERM_VALUES's, ISAT_VALUES for Isat."""
    return ISAT_VALUES if term == "Isat" else TERM_VALUES[term]


def make_medium_solver(backend_name, term, value, V=None):
    """Build make_solver's NLSE with one medium term set to ``value``."""
    kwargs = {**BASE, "n2": N2_VALUES[0], "alpha": 0.0, "V": V, term: value}
    return NLSE(**kwargs, backend=backend_name)


def grid_profile(backend_name):
    """Return a medium profile on the grid, from 0.5 at the edges to 1 at the centre."""
    probe = make_solver(backend_name, N2_VALUES[0], 0.0, None)
    return 0.5 + 0.5 * np.exp(-(probe.XX**2 + probe.YY**2) / WAIST**2)


def assert_member(got, expected, what):
    """Assert a batch member equals its run alone, to MEMBER_RTOL."""
    np.testing.assert_allclose(
        got,
        expected,
        rtol=MEMBER_RTOL,
        atol=MEMBER_ATOL_FRACTION * float(np.max(np.abs(expected))),
        err_msg=what,
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("term", sorted(TERM_VALUES))
def test_a_term_of_leading_axes_broadcasts_an_unbatched_field(
    backend_name, method, term
):
    """n2, alpha and Isat of (COUNT, 1, 1) each grow one field to COUNT, as numpy."""
    _, field = grids(backend_name)
    values = term_values(term)
    batched = make_medium_solver(backend_name, term, values.reshape(COUNT, 1, 1))
    got = propagate(batched, field, method)
    assert got.shape == (COUNT, N, N), f"{term}: a run returned {got.shape}"
    for b, value in enumerate(values):
        alone = make_medium_solver(backend_name, term, float(value))
        expected = propagate(alone, field, method)
        assert_member(got[b], expected, f"{backend_name}/{term}: member {b}")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_x_profile_is_the_grid_it_broadcasts_to(backend_name):
    """n2 of (N,) varies along x, as numpy lines it up: the (N, N) grid it spreads to."""
    _, field = grids(backend_name)
    profile = N2_VALUES[0] * np.linspace(0.5, 1.0, N)
    runs = [
        propagate(make_medium_solver(backend_name, "n2", n2), field, Method.SPLIT_STEP)
        for n2 in (profile, np.broadcast_to(profile, (N, N)).copy())
    ]
    assert_member(runs[0], runs[1], f"{backend_name}: (N,) n2 against its grid")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("term", sorted(TERM_VALUES))
def test_a_term_off_the_grid_is_refused(backend_name, term):
    """(COUNT,) lines up with x, of N: it broadcasts against no grid, so no run."""
    _, field = grids(backend_name)
    simu = make_medium_solver(backend_name, term, term_values(term))
    with pytest.raises(ValueError, match="does not broadcast"):
        propagate(simu, field, Method.SPLIT_STEP)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("term", sorted(TERM_VALUES))
@pytest.mark.parametrize("layout", ["per_member", "shared"])
def test_a_grid_medium_batch_matches_individual_runs(
    backend_name, method, term, layout
):
    """A grid term per member, or one grid for a batch of fields, member by member.

    The shared potential takes the step's and the slope's V forms; the closed
    forms (tests/physics/test_closed_forms.py) take the others.
    """
    V, field = grids(backend_name)
    profile = grid_profile(backend_name)
    values = term_values(term)
    if layout == "per_member":
        medium = values.reshape(COUNT, 1, 1) * profile
        fields = [field] * COUNT
        batch_field = field
    else:
        medium = values[-1] * profile
        fields = [field * a for a in MEMBER_AMPLITUDES.astype(field.dtype)]
        batch_field = np.stack(fields)
    grid = np.broadcast_to(medium, (COUNT, N, N))
    batched = make_medium_solver(backend_name, term, medium, V)
    got = propagate(batched, batch_field, method)
    assert got.shape == (COUNT, N, N), f"a run returned {got.shape}"
    for b in range(COUNT):
        alone = make_medium_solver(backend_name, term, grid[b], V)
        expected = propagate(alone, fields[b], method)
        assert_member(got[b], expected, f"{backend_name}/{method}/{term}: member {b}")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_a_constant_grid_runs_as_its_numbers(backend_name, method):
    """n2, alpha and Isat each a grid of one value: the run of those numbers."""
    V, field = grids(backend_name)
    numbers = {"n2": N2_VALUES[0], "alpha": ALPHA_VALUES[1], "Isat": ISAT_VALUES[1]}
    runs = []
    for medium in (numbers, {k: np.full((N, N), v) for k, v in numbers.items()}):
        simu = NLSE(**{**BASE, **medium}, V=V, backend=backend_name)
        runs.append(propagate(simu, field, method))
    error = np.abs(runs[1] - runs[0]).max() / np.abs(runs[0]).max()
    assert error <= CONSTANT_GRID_FRACTION, f"{backend_name}/{method}: {error:.1e}"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_a_coupled_grid_medium_batch_matches_individual_runs(backend_name, method):
    """CNLSE: n2 a grid per member, n12 one grid for all, member by member."""
    probe = make_coupled(CNLSE, backend_name, N2_VALUES[0])
    field = coupled_field(probe, CNLSE)
    profile = grid_profile(backend_name)
    n2 = N2_VALUES.reshape(COUNT, 1, 1) * profile
    batched = make_coupled(CNLSE, backend_name, n2[:, None])
    batched.n12 = COUPLED_BASE["n12"] * profile
    got = propagate(batched, np.broadcast_to(field, (COUNT, 2, N, N)).copy(), method)
    for b in range(COUNT):
        alone = make_coupled(CNLSE, backend_name, n2[b])
        alone.n12 = COUPLED_BASE["n12"] * profile
        assert_member(
            got[b], propagate(alone, field, method), f"{backend_name}: member {b}"
        )


def own_potentials(backend_name):
    """Return one potential per member, a single field and a batched solver.

    Args:
        backend_name (str): Backend the solver runs on.

    Returns:
        tuple: ``(potentials, field, solver)``: potentials of shape ``(COUNT, N, N)``
            and a solver with one ``n2`` per member.
    """
    V, field = grids(backend_name)
    potentials = (V * POTENTIAL_SCALES.reshape(-1, 1, 1)).astype(V.dtype)
    solver = make_solver(backend_name, N2_VALUES.reshape(-1, 1, 1), 0.0, potentials)
    return potentials, field, solver


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_each_member_reads_its_own_potential(backend_name):
    """A potential per member and ``n2`` per member match the runs alone."""
    potentials, field, batched = own_potentials(backend_name)
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)
    for index in range(COUNT):
        alone = make_solver(
            backend_name, float(N2_VALUES[index]), 0.0, potentials[index]
        )
        expected = propagate(alone, field, Method.SPLIT_STEP)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=f"{backend_name}: member {index} read another potential",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_wider_potential_broadcasts_the_field(backend_name):
    """One field and a potential per member: each member is the run alone."""
    _, field, batched = own_potentials(backend_name)
    got = propagate(batched, field, Method.SPLIT_STEP)
    want = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_field_is_broadcast_where_it_lives(backend_name):
    """A (3, 1) batch to (3, 2) on the device: each member its source's grid."""
    backend = get_backend(backend_name)
    rng = np.random.default_rng(0)
    host = (rng.standard_normal((COUNT, 1, N, N)) + 1j).astype(PRECISION_COMPLEX)
    got = backend.broadcast_field(backend.from_numpy(host), (COUNT, 2), 2)
    assert type(got) is type(backend.from_numpy(host))
    want = np.broadcast_to(host, (COUNT, 2, N, N))
    np.testing.assert_array_equal(np.asarray(backend.to_numpy(got)), want)


def test_an_mlx_field_is_broadcast_on_the_device():
    """An MLX field under a wider potential comes back an MLX array, each member right."""
    mx = pytest.importorskip("mlx.core")
    if "MLX" not in AVAILABLE_BACKENDS:
        pytest.skip("MLX is not available")
    _, field, batched = own_potentials("MLX")
    out = batched.out_field(
        mx.array(field),
        Z,
        verbose=False,
        normalize=False,
        delta_z=DELTA_Z,
        splitting=Splitting.LIE,
    )
    assert isinstance(out, mx.array)
    want = propagate(batched, field, Method.SPLIT_STEP)
    np.testing.assert_array_equal(np.asarray(out), want)


# ---------------------------------------------------------------------------
# Coupled solvers: the component axis precedes the grid axes, so the batch
# axis is one further out. The tests above only build single-component NLSE.

COUPLED_BASE = {
    "power": 1.05,
    "window": WINDOW,
    "n12": -1e-10,
    "L": 10e-3,
    "Isat": 10e4,
}


def make_coupled(cls, backend_name, n2):
    """Build a small coupled solver, 1D or 2D."""
    kwargs = dict(COUPLED_BASE, alpha=0.0, n2=n2, V=None, NX=N, backend=backend_name)
    if cls is CNLSE:
        kwargs["NY"] = N
    return cls(**kwargs)


def coupled_field(simu, cls):
    """Return a two-component input field with unequal components."""
    if cls is CNLSE:
        profile = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    else:
        profile = np.exp(-(simu.X**2) / WAIST**2)
    profile = FIELD_AMPLITUDE * profile
    return np.array([profile, 0.5 * profile]).astype(PRECISION_COMPLEX)


COUPLED = [(CNLSE, (N, N)), (CNLSE_1d, (N,))]
COUPLED_IDS = ["CNLSE", "CNLSE_1d"]


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_coupled_batch_matches_individual_runs(backend_name, method, cls, grid):
    """Each slice of a batched coupled run must equal that run on its own."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)

    expected = [
        propagate(make_coupled(cls, backend_name, n2), field, method)
        for n2 in N2_VALUES
    ]

    batched = make_coupled(
        cls, backend_name, N2_VALUES.reshape((COUNT, 1, *(1,) * len(grid)))
    )
    got = propagate(batched, np.broadcast_to(field, (COUNT, 2, *grid)).copy(), method)

    assert got.shape == (COUNT, 2, *grid), (
        f"a batch of {COUNT} coupled fields came back as {got.shape}"
    )
    for i in range(COUNT):
        scale = float(np.max(np.abs(expected[i])))
        np.testing.assert_allclose(
            got[i],
            expected[i],
            rtol=2e-5,
            atol=2e-5 * scale,
            err_msg=f"{backend_name}/{cls.__name__}/{method}: slice {i} differs",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_two_axis_coupled_batch_matches_individual_runs(
    backend_name, method, cls, grid, axis
):
    """A (2, 3) batch with n2 along one of its axes must equal each n2's run."""
    batch = (2, 3)
    n2s = N2_VALUES[: batch[axis]]
    field = coupled_field(make_coupled(cls, backend_name, n2s[0]), cls)

    expected = [
        propagate(make_coupled(cls, backend_name, n2), field, method) for n2 in n2s
    ]

    shape = [1, 1, 1, *(1,) * len(grid)]
    shape[axis] = batch[axis]
    batched = make_coupled(cls, backend_name, n2s.reshape(shape))
    stacked = np.broadcast_to(field, (*batch, 2, *grid)).copy()
    got = propagate(batched, stacked, method)

    assert got.shape == (*batch, 2, *grid)
    for member in np.ndindex(batch):
        alone = expected[member[axis]]
        scale = float(np.max(np.abs(alone)))
        np.testing.assert_allclose(
            got[member],
            alone,
            rtol=2e-5,
            atol=2e-5 * scale,
            err_msg=f"{backend_name}/{cls.__name__}/{method}: member {member} differs",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_coupled_batch_still_loses_light(backend_name, cls, grid):
    """A batched coupled run must apply the real-space step, not skip it.

    Args:
        backend_name (str): Backend to run on.
        cls (type): Coupled solver class.
        grid (tuple): Its spatial shape.
    """
    alpha = 20.0
    z = 3e-4
    amplitude = 0.9

    simu = make_coupled(cls, backend_name, N2_VALUES[0])
    # Both, because the constructor only gives the second component the
    # first's value as a default and they are separate parameters after that.
    simu.alpha = alpha
    simu.alpha2 = alpha
    field = np.full((2, *grid), amplitude, dtype=PRECISION_COMPLEX)
    batched = np.stack([field, field])

    out = simu.out_field(
        batched, z, verbose=False, plot=False, delta_z=5e-6, normalize=False
    )
    got = float(np.max(np.abs(np.asarray(as_numpy(simu, out))))) / amplitude

    assert got == pytest.approx(np.exp(-alpha * z / 2), rel=1e-4), (
        f"a batched coupled run on {backend_name} came back at {got:.6f} of "
        f"its amplitude where {np.exp(-alpha * z / 2):.6f} was due; at 1.0 it "
        f"applied no real-space step at all"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_coupled_batch_keeps_the_components_apart(backend_name, cls, grid):
    """The batch axis must not be mistaken for the component axis."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    batched = make_coupled(
        cls, backend_name, N2_VALUES.reshape((COUNT, 1, *(1,) * len(grid)))
    )
    got = propagate(
        batched, np.broadcast_to(field, (COUNT, 2, *grid)).copy(), Method.SPLIT_STEP
    )

    for i in range(COUNT):
        power1 = float(np.sum(np.abs(got[i, 0]) ** 2))
        power2 = float(np.sum(np.abs(got[i, 1]) ** 2))
        assert power1 > power2, (
            f"simulation {i}: component 1 should carry the larger power "
            f"({power1:.3e} vs {power2:.3e})"
        )


@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
@pytest.mark.parametrize("rank", ["coupled", "component"], ids=["coupled", "component"])
def test_batched_constants_are_reduced_to_component_rank(cls, grid, rank):
    """Batched constants drop to the rank of the one component a kernel gets."""
    shape = (
        (COUNT, 1, *(1,) * len(grid))
        if rank == "coupled"
        else (COUNT, *(1,) * len(grid))
    )
    simu = make_coupled(cls, "CPU", N2_VALUES.reshape(shape))
    V = np.zeros(grid, dtype=np.float32)

    simu._precompute_step_constants(V, np.complex64)

    component_ndim = len(grid)
    for name in sorted(simu._step_constants()):
        value = getattr(simu, name)
        ndim = getattr(value, "ndim", 0)
        assert ndim <= component_ndim + 1, (
            f"{name} has shape {tuple(value.shape)}: it cannot broadcast "
            f"against a {(COUNT, *grid)} component"
        )

    # And the reduction must keep the values, not just the rank.
    batched_g = np.asarray(simu._g11).reshape(COUNT)
    single = [
        float(np.asarray(make_coupled(cls, "CPU", n2)._step_constants()["_g11"]))
        for n2 in N2_VALUES
    ]
    np.testing.assert_allclose(batched_g, single, rtol=1e-6)


@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_parameter_varying_over_components_is_refused(cls, grid):
    """n22/alpha2/Isat2 are how a component gets its own value, not this axis."""
    simu = make_coupled(
        cls, "CPU", np.array([-1e-9, -2e-9]).reshape(1, 2, *(1,) * len(grid))
    )
    with pytest.raises(ValueError, match="component axis"):
        simu._precompute_step_constants(None, np.complex64)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_coupled_batch_convolves_against_the_shared_kernel(backend_name, cls, grid):
    """A coupled batch convolves with the shared kernel, once per component."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)

    def build(n2):
        kwargs = dict(
            COUPLED_BASE,
            alpha=0.0,
            n2=n2,
            V=None,
            NX=N,
            backend=backend_name,
            nl_length=NONLOCAL_LENGTH,
        )
        if cls is CNLSE:
            kwargs["NY"] = N
        return cls(**kwargs)

    values = N2_VALUES.reshape((COUNT,) + (1,) * (len(grid) + 1))
    got = propagate(
        build(values), np.broadcast_to(field, (COUNT, 2, *grid)), Method.SPLIT_STEP
    )
    assert got.shape == (COUNT, 2, *grid)

    for index in range(COUNT):
        expected = propagate(build(float(N2_VALUES[index])), field, Method.SPLIT_STEP)
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=1e-4,
            atol=1e-5 * float(np.max(np.abs(expected))),
            err_msg=(
                f"{backend_name}/{cls.__name__}: non-local coupled batch slice "
                f"{index} differs from the same simulation run on its own"
            ),
        )


def assert_members_match(backend_name, got, expected, label):
    """Assert each member of a batched run equals its own single run.

    Args:
        backend_name (str): Backend, for the message.
        got (np.ndarray): The batched output, members along the first axis.
        expected (list of np.ndarray): Each member's output when run alone.
        label (str): What varies across members, for the message.
    """
    for index, alone in enumerate(expected):
        np.testing.assert_allclose(
            got[index],
            alone,
            rtol=MEMBER_RTOL,
            atol=MEMBER_ATOL_FRACTION * float(np.max(np.abs(alone))),
            err_msg=f"{backend_name}: {label}, member {index} differs from its own run",
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_lossy_field_batch_reads_its_shared_potential(backend_name):
    """A batch of fields runs under one scalar loss and one shared potential."""
    V, field = grids(backend_name)
    alpha = float(ALPHA_VALUES[-1])
    batched = make_solver(backend_name, N2_VALUES[0], alpha, V)
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)

    alone = propagate(
        make_solver(backend_name, N2_VALUES[0], alpha, V), field, Method.SPLIT_STEP
    )
    assert_members_match(backend_name, got, [alone] * COUNT, "lossy, shared V")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_batched_saturation_reaches_the_non_local_kernel(backend_name):
    """Each member saturates at its own Isat, through ``nl_prop``."""
    V, field = grids(backend_name)
    params = {"n2": N2_VALUES[0], "V": V, "nl_length": NONLOCAL_LENGTH, **BASE}
    isat = ISAT_VALUES.reshape(COUNT, 1, 1)
    batched = NLSE(alpha=0.0, backend=backend_name, **{**params, "Isat": isat})
    got = propagate(batched, np.broadcast_to(field, (COUNT, N, N)), Method.SPLIT_STEP)

    expected = [
        propagate(
            NLSE(alpha=0.0, backend=backend_name, **{**params, "Isat": float(value)}),
            field,
            Method.SPLIT_STEP,
        )
        for value in ISAT_VALUES
    ]
    assert_members_match(backend_name, got, expected, "batched Isat, non-local")


# ---------------------------------------------------------------------------
# A potential per pair, a batched wavelength and size-one parameters.


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
@pytest.mark.parametrize("pair_axis", [True, False], ids=["V_B_1", "V_B"])
def test_a_coupled_batch_reads_one_potential_per_pair(
    backend_name, cls, grid, pair_axis
):
    """A potential of shape (B, 1, *grid) or (B, *grid) is one per pair.

    Each pair's run must match the same run alone with that pair's potential.
    """
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    flat = np.full(grid, -1e-4, dtype=np.float32)
    scales = POTENTIAL_SCALES.reshape(-1, *(1,) * len(grid))
    potentials = (flat * scales).astype(np.float32)
    shape = (COUNT, 1, *grid) if pair_axis else (COUNT, *grid)
    batched = make_coupled(
        cls, backend_name, N2_VALUES.reshape((COUNT, 1, *(1,) * len(grid)))
    )
    batched.V = potentials.reshape(shape)
    got = propagate(
        batched, np.broadcast_to(field, (COUNT, 2, *grid)).copy(), Method.SPLIT_STEP
    )
    for i in range(COUNT):
        alone = make_coupled(cls, backend_name, N2_VALUES[i])
        alone.V = potentials[i]
        expected = propagate(alone, field, Method.SPLIT_STEP)
        scale = float(np.max(np.abs(expected)))
        np.testing.assert_allclose(
            got[i],
            expected,
            rtol=2e-5,
            atol=2e-5 * scale,
            err_msg=f"{backend_name}/{cls.__name__}: pair {i} read another potential",
        )


# (batch, leading axes of V): V lacks the component axis, or batch axes.
SHORT_V_CASES = [((), (1,)), ((2, 3), (3, 1)), ((2, 3), (2, 1, 1)), ((3,), (1, 1))]


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
@pytest.mark.parametrize(
    "case", SHORT_V_CASES, ids=["1", "3_1_of_2_3", "2_1_1_of_2_3", "1_1_of_3"]
)
def test_a_potential_broadcasts_against_a_pair_as_numpy_does(
    backend_name, method, cls, grid, case
):
    """A potential runs as the same one spread over the batch by hand."""
    batch, lead = case
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = np.broadcast_to(coupled_field(probe, cls), (*batch, 2, *grid)).copy()
    members = math.prod(lead)
    scales = np.linspace(1.0, 0.25, members).reshape(*lead, *(1,) * len(grid))
    ramp = np.linspace(0.0, 1.0, N).reshape(*(1,) * (len(grid) - 1), N)
    V = (-1e-4 * scales * np.broadcast_to(ramp, grid)).astype(np.float32)
    spread = np.broadcast_to(V, (*batch, 1, *grid)).copy() if batch else V.reshape(grid)
    short = make_coupled(cls, backend_name, N2_VALUES[0])
    short.V = V
    by_hand = make_coupled(cls, backend_name, N2_VALUES[0])
    by_hand.V = spread
    got = propagate(short, field, method)
    expected = propagate(by_hand, field, method)
    np.testing.assert_allclose(
        got, expected, rtol=2e-5, atol=2e-5 * float(np.max(np.abs(expected)))
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_complex_potential_without_the_component_axis_runs_on_a_pair(
    backend_name, method, cls, grid
):
    """A complex V of shape (1, *grid) runs as the same V of shape grid."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    ramp = np.linspace(0.0, 1.0, N).reshape(*(1,) * (len(grid) - 1), N)
    V = (-1e-4 * np.broadcast_to(ramp, grid) * (1 + 0.1j)).astype(np.complex64)
    short = make_coupled(cls, backend_name, N2_VALUES[0])
    short.V = V[np.newaxis]
    full = make_coupled(cls, backend_name, N2_VALUES[0])
    full.V = V
    got = propagate(short, field, method)
    expected = propagate(full, field, method)
    np.testing.assert_allclose(
        got, expected, rtol=2e-5, atol=2e-5 * float(np.max(np.abs(expected)))
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_gridded_n2_without_the_component_axis_runs_on_a_pair(
    backend_name, cls, grid
):
    """An n2 of shape (1, *grid) runs as the same n2 of shape grid."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    ramp = np.linspace(1.0, 0.25, N).reshape(*(1,) * (len(grid) - 1), N)
    n2 = (N2_VALUES[0] * np.broadcast_to(ramp, grid)).astype(np.float32)
    short = make_coupled(cls, backend_name, n2[np.newaxis])
    full = make_coupled(cls, backend_name, n2)
    got = propagate(short, field, Method.SPLIT_STEP)
    expected = propagate(full, field, Method.SPLIT_STEP)
    np.testing.assert_allclose(
        got, expected, rtol=2e-5, atol=2e-5 * float(np.max(np.abs(expected)))
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
def test_a_one_axis_short_saturation_reaches_each_pair(backend_name, cls, grid):
    """Isat of (3, 1, *ones) on a (2, 3) batch is one per column, under RK4.

    A guard: it passed before potentials broadcast against a pair as numpy does.
    """
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    batched = make_coupled(cls, backend_name, N2_VALUES[0])
    batched.Isat = ISAT_VALUES.reshape((3, 1, *(1,) * len(grid)))
    got = propagate(
        batched, np.broadcast_to(field, (2, 3, 2, *grid)).copy(), Method.RK4
    )
    for column, isat in enumerate(ISAT_VALUES):
        alone = make_coupled(cls, backend_name, N2_VALUES[0])
        alone.Isat = float(isat)
        expected = propagate(alone, field, Method.RK4)
        for row in range(2):
            np.testing.assert_allclose(
                got[row, column],
                expected,
                rtol=2e-5,
                atol=2e-5 * float(np.max(np.abs(expected))),
                err_msg=f"{backend_name}/{cls.__name__}: pair ({row}, {column})",
            )


def test_a_batched_wavelength_is_refused():
    """One wavelength per run: the propagator is built once, from one k."""
    wavelengths = np.array([780e-9, 795e-9]).reshape(2, 1, 1)
    with pytest.raises(ValueError, match="wavelength"):
        NLSE(**BASE, alpha=0.0, n2=N2_VALUES[0], V=None, wvl=wavelengths)
    with pytest.raises(ValueError, match="wavelength"):
        CNLSE(
            **COUPLED_BASE,
            alpha=0.0,
            n2=N2_VALUES[0],
            V=None,
            NX=N,
            NY=N,
            wvl=wavelengths,
        )
    simu = make_solver("CPU", N2_VALUES[0], 0.0, None)
    with pytest.raises(ValueError, match="wavelength"):
        simu.wl = wavelengths
    with pytest.raises(ValueError, match="wavelength"):
        NLSE(**BASE, alpha=0.0, n2=N2_VALUES[0], V=None, wvl=[780e-9, 795e-9])


@pytest.mark.parametrize(
    "wavelength",
    [[780e-9], np.array([780e-9]), np.array([[780e-9]])],
    ids=["list", "vector", "matrix"],
)
def test_a_one_value_wavelength_is_a_scalar(wavelength):
    """A one-value wavelength is that one number, as a float is."""
    scalar = NLSE(**BASE, alpha=0.0, n2=N2_VALUES[0], V=None, wvl=780e-9)
    one_value = NLSE(**BASE, alpha=0.0, n2=N2_VALUES[0], V=None, wvl=wavelength)
    assert one_value.k == scalar.k


# Scalar values of the parameters a size-one array can stand for.
SIZE_ONE_SCALARS = {"n2": N2_VALUES[0], "alpha": 5.0, "Isat": 10e4}


def size_one_solver(cls, name, value):
    """Return a MLX solver of ``cls``, with ``name`` given as ``value``."""
    if cls is NLSE:
        kwargs = dict(BASE, alpha=0.0, n2=N2_VALUES[0], V=None, backend="MLX")
    else:
        kwargs = dict(COUPLED_BASE, alpha=0.0, n2=N2_VALUES[0], V=None, NX=N, NY=N)
        kwargs["backend"] = "MLX"
    kwargs.update({k: v for k, v in SIZE_ONE_SCALARS.items() if k != name})
    kwargs[name] = value
    return cls(**kwargs)


def size_one_field(simu, cls):
    """Return an input field for a solver built by ``size_one_solver``."""
    if cls is CNLSE:
        return coupled_field(simu, cls)
    profile = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    return (FIELD_AMPLITUDE * profile).astype(PRECISION_COMPLEX)


@pytest.mark.skipif("MLX" not in AVAILABLE_BACKENDS, reason="needs MLX")
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=["NLSE", "CNLSE"])
@pytest.mark.parametrize("name", list(SIZE_ONE_SCALARS))
def test_a_size_one_parameter_takes_the_native_step(monkeypatch, cls, name):
    """A (1,)-shaped parameter is a scalar: the Metal step runs, as for a float.

    The result must also match the scalar run.
    """
    offered = NATIVE_STEP_OFFERED
    offered.clear()
    monkeypatch.setattr(mlx_backend.MLXBackend, "open_segment", _recorded_open_segment)
    scalar = size_one_solver(cls, name, SIZE_ONE_SCALARS[name])
    field = size_one_field(scalar, cls)
    expected = propagate(scalar, field, Method.SPLIT_STEP)
    assert offered and all(offered), "the scalar control did not take the native step"
    offered.clear()
    one_value = size_one_solver(cls, name, np.array([SIZE_ONE_SCALARS[name]]))
    got = propagate(one_value, field, Method.SPLIT_STEP)
    assert offered == [True], f"a (1,)-shaped {name} declined the native step"
    np.testing.assert_allclose(
        got, expected, rtol=1e-5, atol=1e-5 * np.max(np.abs(expected))
    )


def normalized(simu, field):
    """Propagate a copy of the field, normalized to the solver's power, as numpy."""
    out = simu.out_field(
        field.copy(), Z, verbose=False, plot=False, normalize=True, delta_z=DELTA_Z
    )
    return np.asarray(as_numpy(simu, out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("trailing", [(), (1, 1)], ids=["batch_shape", "like_n2"])
def test_a_batched_power_normalizes_each_member(backend_name, trailing):
    """A batched power, shaped like the batch or like n2, sets each member's power."""
    _, field = grids(backend_name)
    expected = []
    for power in POWER_VALUES:
        simu = make_solver(backend_name, N2_VALUES[0], 0.0, None)
        simu.power = float(power)
        expected.append(normalized(simu, field))
    simu = make_solver(backend_name, N2_VALUES[0], 0.0, None)
    simu.power = POWER_VALUES.reshape(COUNT, *trailing)
    batch = np.broadcast_to(field, (COUNT, N, N)).copy()
    assert_members_match(
        backend_name, normalized(simu, batch), expected, "batched power"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls,grid", COUPLED, ids=COUPLED_IDS)
@pytest.mark.parametrize("like_n2", [False, True], ids=["batch_shape", "like_n2"])
@pytest.mark.parametrize("name", ["power", "power2"])
def test_a_coupled_batched_power_normalizes_each_member(
    backend_name, cls, grid, like_n2, name
):
    """A coupled solver takes a batched power, in either shape."""
    probe = make_coupled(cls, backend_name, N2_VALUES[0])
    field = coupled_field(probe, cls)
    expected = []
    for power in POWER_VALUES:
        simu = make_coupled(cls, backend_name, N2_VALUES[0])
        setattr(simu, name, float(power))
        expected.append(normalized(simu, field))
    simu = make_coupled(cls, backend_name, N2_VALUES[0])
    shape = (COUNT, 1, *(1,) * len(grid)) if like_n2 else (COUNT,)
    setattr(simu, name, POWER_VALUES.reshape(shape))
    batch = np.broadcast_to(field, (COUNT, 2, *grid)).copy()
    assert_members_match(
        backend_name, normalized(simu, batch), expected, "batched power"
    )


@pytest.mark.parametrize(
    "shape", [(COUNT,), (COUNT, 1, 1)], ids=["batch_shape", "like_n2"]
)
def test_a_batched_power_on_a_single_field_is_refused(shape):
    """A power with more members than the field has is refused by its shape."""
    _, field = grids("CPU")
    simu = make_solver("CPU", N2_VALUES[0], 0.0, None)
    simu.power = POWER_VALUES.reshape(shape)
    with pytest.raises(ValueError, match="fits neither"):
        normalized(simu, field)


def run_solver(simu, field, method, callbacks=(), callback_args=()):
    """Run any solver over SOLVER_RUN's distance in SOLVER_STEPS, back on the host.

    Args:
        simu (NLSE): Any solver of SOLVER_RUN.
        field (np.ndarray): Its input field, copied.
        method (Method): The scheme, which DDGPE ignores: it takes split-step only.
        callbacks (tuple): Called after every step.
        callback_args (tuple): One tuple of arguments per callback.

    Returns:
        np.ndarray: The output field.
    """
    z = SOLVER_RUN[type(simu)]
    if isinstance(simu, DDGPE):
        # No drive: a pump and a probe of zeros at every step.
        times = np.zeros(SOLVER_STEPS + 1, PRECISION_COMPLEX)
        space = np.zeros(simu.XX.shape, PRECISION_COMPLEX)
        out = simu.out_field(
            field.copy(),
            z,
            None,
            delta_z=z / SOLVER_STEPS,
            callback=list(callbacks),
            callback_args=[(space, times, space, times), *callback_args],
        )
    else:
        out = simu.out_field(
            field.copy(),
            z,
            delta_z=z / SOLVER_STEPS,
            method=method,
            verbose=False,
            plot=False,
            callback=list(callbacks) or None,
            callback_args=list(callback_args) or None,
        )
    return np.asarray(as_numpy(simu, out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize(
    ("cls", "method"),
    SOLVER_RUNS,
    ids=[f"{cls.__name__}-{method.name}" for cls, method in SOLVER_RUNS],
)
@pytest.mark.parametrize("nl_length", [None, 0.0], ids=["nonlocal", "local"])
def test_a_constant_grid_runs_as_its_numbers_on_every_solver(
    backend_name, cls, method, nl_length
):
    """Every medium term a grid of its one value: the run of those numbers."""
    arguments = {**ARGUMENTS[cls], "backend": backend_name}
    if nl_length is not None:
        arguments["nl_length"] = nl_length
    runs = []
    for spread in (False, True):
        simu = cls(**arguments)
        if "n12" in arguments:  # CNLSE_1d's constructor has no n21: an attribute
            simu.n21 = N21_FRACTION * arguments["n12"]
        # DDGPE's n21 stays None, following n12: not a number of its own to spread.
        held = [s for s in simu._MEDIUM_SLOTS if getattr(simu, s) is not None]
        for slot in held if spread else ():
            setattr(simu, slot, np.full(simu._grid_shape, getattr(simu, slot)))
        runs.append(run_solver(simu, random_field(field_shape(simu)), method))
    error = np.abs(runs[1] - runs[0]).max() / np.abs(runs[0]).max()
    assert error <= CONSTANT_GRID_FRACTION, f"{backend_name}: {error:.1e}"


class KernelSpy:
    """A kernel that records its name in ``calls``, then runs."""

    def __init__(self, name, kernel, calls):
        """Wrap ``kernel``, called ``name``, recording into ``calls``."""
        self.name = name
        self.kernel = kernel
        self.calls = calls

    def __call__(self, *args, **kwargs):
        """Record the call and return the kernel's result."""
        self.calls.append(self.name)
        return self.kernel(*args, **kwargs)


def record_medium(simu, A, z, i, media):
    """Record where each step ended and whether it had a medium on the grid."""
    media.append((float(z), simu._medium is not None))


def spy_on_grid_kernels(monkeypatch, kernels):
    """Record each grid twin `kernels` holds when called; return their names."""
    calls = []
    for name in [n for n in dir(kernels) if n.startswith(templating.GRID_PREFIX)]:
        monkeypatch.setattr(
            kernels, name, KernelSpy(name, getattr(kernels, name), calls)
        )
    return calls


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("layout", MEDIUM_LAYOUTS)
def test_only_a_grid_medium_takes_the_grid_kernels(
    monkeypatch, backend_name, method, layout
):
    """Scalar and per-member runs call no grid twin; a grid run calls them alone.

    The medium on the grid (``_medium``) is the run's: None once it returns.
    """
    V, field = grids(backend_name)
    n2 = {
        "scalar": N2_VALUES[0],
        "per_member": N2_VALUES.reshape(COUNT, 1, 1),
        "grid": N2_VALUES[0] * grid_profile(backend_name),
    }[layout]
    simu = make_medium_solver(backend_name, "n2", n2, V)
    calls = spy_on_grid_kernels(monkeypatch, simu._backend.kernels)
    media = []
    simu.out_field(
        field.copy(),
        Z,
        delta_z=DELTA_Z,
        method=method,
        normalize=False,
        verbose=False,
        plot=False,
        callback=[record_medium],
        callback_args=[(media,)],
    )
    gridded = layout == "grid" and not simu._backend.broadcasts_parameters_natively
    assert bool(calls) == gridded, f"{backend_name}/{layout}: grid twins {set(calls)}"
    assert media, "the callback saw no step"
    assert all(on_grid == gridded for _, on_grid in media), media
    assert simu._medium is None, "the run kept its grid medium"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("with_potential", [True, False])
def test_one_field_in_a_grid_medium_takes_the_fused_rk4_stage(
    monkeypatch, backend_name, with_potential
):
    """One field with n2 on the grid steps RK4 through the fused grid stage."""
    V, field = grids(backend_name)
    n2 = N2_VALUES[0] * grid_profile(backend_name)
    simu = make_medium_solver(backend_name, "n2", n2, V if with_potential else None)
    backend = simu._backend
    if not backend.has_fused_rk4_stage or backend.broadcasts_parameters_natively:
        pytest.skip(f"{backend_name}: no fused RK4 stage, or no grid twin")
    calls = spy_on_grid_kernels(monkeypatch, backend.kernels)
    propagate(simu, field, Method.RK4)
    assert set(calls) == {"grid_rk4_stage_fused"}
    assert not hasattr(simu, "_rk4_A_sq"), "the fused stage holds no intensity buffer"


def ramp_medium(simu, layout):
    """Spread each medium slot the solver holds over a ramp of its flattened grid."""
    grid = simu._grid_shape
    ramp = 0.5 + np.linspace(0, 1, math.prod(grid)).reshape(grid)
    if layout == "own":
        ramp = RAMP_MEMBER_SCALES.reshape(-1, *[1] * len(grid)) * ramp
    for slot in [s for s in simu._MEDIUM_SLOTS if getattr(simu, s) is not None]:
        setattr(simu, slot, getattr(simu, slot) * ramp)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize(
    ("cls", "dtype"),
    RAMP_CASES,
    ids=[f"{cls.__name__}-{np.dtype(d).name}" for cls, d in RAMP_CASES],
)
@pytest.mark.parametrize("layout", RAMP_LAYOUTS)
def test_a_ramped_medium_on_the_fused_rk4_stage_matches_the_cpu(
    monkeypatch, backend_name, cls, dtype, layout
):
    """A medium that varies over every point, by member or not: the CPU's run."""
    backend = get_backend(backend_name)
    if backend_name == "CPU":
        pytest.skip("the reference itself")
    if not backend.has_fused_rk4_stage or backend.broadcasts_parameters_natively:
        pytest.skip(f"{backend_name}: no fused RK4 stage, or no grid twin")
    if dtype == np.complex128 and not backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    runs = {}
    for name in ("CPU", backend_name):
        simu = cls(**{**ARGUMENTS[cls], "nl_length": 0.0, "backend": name})
        ramp_medium(simu, layout)
        lead = () if layout == "one" else (COUNT,)
        field = random_field((*lead, *field_shape(simu)), dtype)
        calls = spy_on_grid_kernels(monkeypatch, simu._backend.kernels)
        runs[name] = run_solver(simu, field, Method.RK4)
    assert set(calls) == {"grid_rk4_stage_fused"}, f"{backend_name}: {set(calls)}"
    error = np.abs(runs[backend_name] - runs["CPU"]).max() / np.abs(runs["CPU"]).max()
    assert error <= RAMP_TOLERANCE[dtype], f"{backend_name}: {error:.1e}"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("term", ["n2", "alpha"])
def test_a_device_grid_wider_than_the_field_is_read_at_its_width(backend_name, term):
    """A float64 grid term already on the device steps a complex64 field.

    The grid twins read the medium at the field's width: read raw, a float64
    grid gave errors of order 1, or NaN (CUPY, RTX 3050).
    """
    V, field = grids(backend_name)
    values = TERM_VALUES[term]
    scale = values[np.argmax(np.abs(values))]
    grid = np.asarray(scale * grid_profile(backend_name), np.float64)
    host = make_medium_solver(backend_name, term, grid, V)
    backend = host._backend
    natively = backend.broadcasts_parameters_natively
    if natively or not backend.supports_double_precision():
        pytest.skip(f"{backend_name}: no grid twin, or no float64 on the device")
    device = make_medium_solver(backend_name, term, grid, V)
    setattr(device, term, backend.from_numpy(grid))
    expected = propagate(host, field, Method.SPLIT_STEP)
    got = propagate(device, field, Method.SPLIT_STEP)
    assert_member(got, expected, f"{backend_name}/{term}")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_callback_setting_the_medium_leaves_the_run_s_own(backend_name):
    """RK4 steps the medium it set up when a callback sets n2 to a number."""
    V, field = grids(backend_name)
    grid = N2_VALUES[0] * grid_profile(backend_name)
    runs = []
    for later in (grid, float(N2_VALUES[0])):
        simu = make_medium_solver(backend_name, "n2", grid, V)
        runs.append(
            simu.out_field(
                field.copy(),
                Z,
                delta_z=DELTA_Z,
                method=Method.RK4,
                normalize=False,
                verbose=False,
                plot=False,
                callback=[set_n2],
                callback_args=[(later,)],
            )
        )
    np.testing.assert_array_equal(as_numpy(simu, runs[1]), as_numpy(simu, runs[0]))


def set_n2(simu, A, z, i, n2):
    """Set the solver's n2 after a step."""
    simu.n2 = n2


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_past_the_medium_a_saturation_grid_is_no_grid(backend_name, method):
    """Past L the medium's terms are numbers, Isat's grid included: no grid twin."""
    V, field = grids(backend_name)
    isat = ISAT_VALUES[1] * grid_profile(backend_name)
    medium = {"n2": N2_VALUES[0], "alpha": ALPHA_VALUES[1], "Isat": isat}
    simu = NLSE(**{**BASE, **medium, "L": Z / 2}, V=V, backend=backend_name)
    media = []
    simu.out_field(
        field.copy(),
        Z,
        delta_z=DELTA_Z,
        method=method,
        normalize=False,
        verbose=False,
        plot=False,
        callback=[record_medium],
        callback_args=[(media,)],
    )
    past = [on_grid for z, on_grid in media if z > simu.L]
    assert past, f"no step past L: {media}"
    assert not any(past), f"{backend_name}: a grid past L, {media}"


def test_an_n22_grid_is_no_ddgpe_medium():
    """DDGPE's second component takes g2, not n22: an n22 grid leaves the run on numbers."""
    simu = DDGPE(**ARGUMENTS[DDGPE])
    simu.n22 = np.full(simu._grid_shape, simu.n22)
    media = []
    run_solver(
        simu,
        random_field(field_shape(simu)),
        Method.SPLIT_STEP,
        callbacks=[record_medium],
        callback_args=[(media,)],
    )
    assert media, "the callback saw no step"
    assert not any(on_grid for _, on_grid in media), media


def test_a_grid_per_component_names_the_component_parameters():
    """Alpha of (2, NX) on CNLSE_1d: the error names alpha and its twin alpha2."""
    simu = CNLSE_1d(**ARGUMENTS[CNLSE_1d])
    simu.alpha = np.full((2, simu.NX), simu.alpha)
    with pytest.raises(
        ValueError,
        match=r"CNLSE_1d: alpha holds simulations \(2,\) .*, alpha and alpha2$",
    ):
        run_solver(simu, random_field(field_shape(simu)), Method.SPLIT_STEP)
