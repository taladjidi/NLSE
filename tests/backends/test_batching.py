"""How a batch splits into launches (NLSE/kernels/batching.py)."""

import re

import numpy as np
import pytest
from NLSE.kernels.batching import (
    batch_depth,
    grid_depth,
    held_scales,
    loop_depth,
    member_args,
    member_grid,
    member_rows,
    member_values,
    param_depth,
    per_member,
)
from NLSE.utils import __CUPY_AVAILABLE__

# Shapes and values are dimensionless sample data: nothing here is simulated.
# A batch of three simulations on a 4 x 8 grid.
FIELD_SHAPE = (3, 4, 8)
# FIELD_SHAPE's grid, shared by its batch.
GRID_SHAPE = (4, 8)
# A grid of 5 rows, which does not broadcast against FIELD_SHAPE's 4.
FOREIGN_GRID_SHAPE = (5, 8)
# Every STRIDE-th point of an array of STRIDED_SHAPE: a view of FIELD_SHAPE
# whose points are not adjacent, which a kernel cannot read by its pointer.
STRIDED_SHAPE = (3, 4, 16)
STRIDE = 2
# A batch of 2 x 3 simulations on a line of 4 points, small enough to check
# every launch the decorator makes.
NESTED_SHAPE = (2, 3, 4)
# NESTED_SHAPE's two batch axes.
NESTED_DEPTH = 2
# A grid shared along NESTED_SHAPE's outer batch axis, one per inner member.
SHARED_GRID_SHAPE = (3, 4)
# One g per member of NESTED_SHAPE's batch, in the field's order.
G_PER_MEMBER = (10.0, 11.0, 12.0, 13.0, 14.0, 15.0)
# The member a test picks: (1, 1) of the 2 x 3 batch, number 3 * 1 + 1 in C order.
PICKED_INDEX = (1, 1)
PICKED_MEMBER = 4
# The first value of a sample potential, above zero so a point left out shows.
V_START = 1.0
# Position of g in RecordingKernels.add's arguments (self excluded).
G_POSITION = 2
# A g whose value the test does not read.
ANY_G = 1.0


@pytest.mark.parametrize(
    ("grid_shape", "depth"),
    [
        (FIELD_SHAPE, 0),  # one grid per member: one launch covers them all
        ((4, 8), 1),  # shared by the batch: one launch per member
        ((1, 4, 8), 1),  # the same, with the batch axis kept
        # Narrower along a grid axis, which the solvers spread away
        # (NLSE._at_grid_extent): one launch per row, per point.
        ((3, 1, 8), 2),
        ((3, 4, 1), 3),
    ],
)
def test_a_grid_spans_the_axes_where_it_has_the_fields_extent(grid_shape, depth):
    """The depth stops at the last axis the grid is narrower along."""
    assert grid_depth(grid_shape, FIELD_SHAPE) == depth


def test_a_grid_that_does_not_broadcast_is_refused():
    """A grid of another extent names both shapes."""
    both = f"{re.escape(str(FOREIGN_GRID_SHAPE))}.*{re.escape(str(FIELD_SHAPE))}"
    with pytest.raises(ValueError, match=both):
        grid_depth(FOREIGN_GRID_SHAPE, FIELD_SHAPE)


@pytest.mark.parametrize(
    ("param_shape", "depth"),
    [
        ((3, 1, 1), 1),  # one value per member
        ((3, 4, 1), 2),  # one per member and row
        ((4, 1), 2),  # aligned on the last axes: it varies along the rows
        ((8,), 3),  # along the last axis
    ],
)
def test_a_parameter_varies_up_to_its_last_axis_longer_than_one(param_shape, depth):
    """A parameter is aligned on the field's last axes, as numpy broadcasts."""
    assert param_depth(param_shape, FIELD_SHAPE) == depth


@pytest.mark.parametrize("param_shape", [(3,), (2, 3, 1, 1)])
def test_a_parameter_that_does_not_broadcast_is_refused(param_shape):
    """Three values sit on the last axis (8 points); a fourth axis has no match."""
    with pytest.raises(ValueError, match="does not broadcast"):
        param_depth(param_shape, FIELD_SHAPE)


@pytest.mark.parametrize(
    ("params", "depth"),
    [
        ((1.0, np.ones((1, 1, 1)), np.ones(1)), 0),  # one value each
        ((1.0, np.ones((3, 1, 1))), 1),
        ((np.ones((4, 1)), 2.0, np.ones((3, 1, 1))), 2),  # the deepest, not the last
    ],
)
def test_the_batch_is_as_deep_as_its_deepest_parameter(params, depth):
    """Scalars and one-value arrays leave the field in one piece."""
    assert batch_depth(params, FIELD_SHAPE) == depth


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2.5, [2.5] * 6),  # a scalar, repeated
        (np.full((1, 1), 7.0), [7.0] * 6),  # one value, as an array
        (np.array([10.0, 20.0]).reshape(2, 1, 1), [10, 10, 10, 20, 20, 20]),
        (np.array([1.0, 2.0, 3.0]).reshape(3, 1), [1, 2, 3, 1, 2, 3]),
        (np.arange(6.0).reshape(2, 3, 1), [0, 1, 2, 3, 4, 5]),
    ],
)
def test_member_values_follow_the_fields_order(value, expected):
    """Member (i, j) of a 2 x 3 batch is the field's member 3 i + j."""
    values = member_values(value, NESTED_SHAPE, NESTED_DEPTH)
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize(
    ("params", "shape", "axes", "expected"),
    [
        ((1.0, 2.0, np.inf), (3, 8, 8), 2, [[1, 2, np.inf]]),  # shared: one row
        ((np.full((1, 1, 1), 1.0), 2.0), (3, 8, 8), 2, [[1, 2]]),  # of length one
        (
            (np.array([1.0, 2.0, 3.0]).reshape(3, 1, 1), 5.0),
            (3, 8, 8),
            2,
            [[1, 5], [2, 5], [3, 5]],
        ),
        (  # two batch axes, lines: member (i, j) is row 3 i + j
            (np.array([10.0, 20.0]).reshape(2, 1, 1), np.arange(3.0).reshape(3, 1)),
            (2, 3, 8),
            1,
            [[10, 0], [10, 1], [10, 2], [20, 0], [20, 1], [20, 2]],
        ),
    ],
)
def test_member_rows_hold_each_members_parameters(params, shape, axes, expected):
    """One float32 row per grid of the field, in its order; one where all share."""
    rows = member_rows(params, shape, axes)
    assert rows.dtype == np.float32
    np.testing.assert_array_equal(rows, np.array(expected, np.float32))


@pytest.mark.parametrize(
    ("param", "shape", "axes"),
    [
        (np.ones(8), (3, 8, 8), 2),  # along a transformed axis
        (np.ones((3, 1)), (3, 8), 2),  # along a plane's rows
        (np.ones((2, 3, 8, 8)), (3, 8, 8), 2),  # more axes than the field
        (np.ones((5, 1, 1)), (3, 8, 8), 2),  # does not broadcast
    ],
)
def test_member_rows_are_none_where_a_parameter_is_not_one_a_member(param, shape, axes):
    """A parameter along the transform, or off the batch, has no rows."""
    assert member_rows((param, 1.0), shape, axes) is None


@pytest.mark.parametrize(
    ("grid_shapes", "params", "depth"),
    [
        (((3, 4, 8), None), (1.0,), 0),  # nothing to split
        (((4, 8), None), (1.0,), 1),  # a grid shared by the batch
        # The deepest grid, neither the first nor the last.
        (((3, 4, 8), (4, 8), (3, 4, 8)), (np.ones((1, 1, 1)),), 1),
        (((3, 4, 8),), (np.ones((3, 1, 1)),), 1),  # a parameter per member
        (((4, 8),), (np.ones((4, 1)),), 2),  # the parameter asks for more
    ],
)
def test_the_loop_is_as_deep_as_its_parameters_and_grids_need(
    grid_shapes, params, depth
):
    """The deeper of the parameters' and the grids' depths, None ignored."""
    grids = [None if shape is None else np.zeros(shape) for shape in grid_shapes]
    assert loop_depth(FIELD_SHAPE, params, grids) == depth


@pytest.mark.parametrize(
    ("field_shape", "grid_shape", "index", "block"),
    [
        (FIELD_SHAPE, (3, 4, 8), (2,), (2,)),  # one grid per member: its own
        (FIELD_SHAPE, (4, 8), (2,), ()),  # shared: the whole grid for every member
        (FIELD_SHAPE, (1, 4, 8), (2,), (0,)),  # the same, with the batch axis kept
        ((2, 3, 4, 8), (3, 4, 8), (1, 2), (2,)),  # shared along the outer axis
        ((2, 3, 4, 8), (2, 1, 4, 8), (1, 2), (1, 0)),  # shared along the inner
    ],
)
def test_a_member_reads_its_own_block_of_the_grid(
    field_shape, grid_shape, index, block
):
    """A member reads its block along the axes the grid spans, 0 elsewhere."""
    grid = np.arange(np.prod(grid_shape), dtype=float).reshape(grid_shape)
    np.testing.assert_array_equal(member_grid(grid, field_shape, index), grid[block])


def test_a_member_without_a_grid_reads_none():
    """An absent potential stays absent."""
    assert member_grid(None, FIELD_SHAPE, (0,)) is None


def test_a_members_arguments_are_cut_to_it():
    """Fields at the member, grids at their block, parameters at its value."""
    field = np.arange(np.prod(NESTED_SHAPE), dtype=float).reshape(NESTED_SHAPE)
    grid = -np.arange(np.prod(SHARED_GRID_SHAPE), dtype=float).reshape(
        SHARED_GRID_SHAPE
    )
    _, inner = PICKED_INDEX  # the grid is shared along the outer axis
    # Positions in (field, grid, g): the field at 0, the grid at 1, g at 2.
    picked = member_args(
        (field, grid, None),
        PICKED_MEMBER,
        PICKED_INDEX,
        ((0,), (1,)),
        {2: G_PER_MEMBER},
    )
    np.testing.assert_array_equal(picked[0], field[PICKED_INDEX])
    np.testing.assert_array_equal(picked[1], grid[inner])
    assert picked[2] == G_PER_MEMBER[PICKED_MEMBER]


def test_a_field_that_is_not_contiguous_is_refused_on_the_host():
    """A kernel reads a field by its pointer, so a strided view is refused."""
    field = np.zeros(STRIDED_SHAPE, dtype=np.complex64)[..., ::STRIDE]
    with pytest.raises(ValueError, match="not contiguous"):
        member_args((field,), 0, (0,), ((0,), ()), {})


@pytest.mark.skipif(not __CUPY_AVAILABLE__, reason="the CUDA kernels need CuPy")
def test_a_field_that_is_not_contiguous_is_refused():
    """A kernel reads a field by its pointer, so a strided view is refused."""
    import cupy as cp

    field = cp.zeros(STRIDED_SHAPE, dtype=np.complex64)[..., ::STRIDE]
    with pytest.raises(ValueError, match="not contiguous"):
        member_args((field,), 0, (0,), ((0,), ()), {})


class RecordingKernels:
    """A kernel method that adds g V to the field, recording every launch."""

    def __init__(self):
        self.launches = []

    @per_member(fields=(0,), grids=(1,), params=(G_POSITION,))
    def add(self, A, V, g):
        """Add ``g * V`` to ``A`` in place, as a launch over ``A`` would."""
        self.launches.append((A.shape, V.shape, float(g)))
        A += g * V
        return A


@pytest.mark.parametrize(
    ("V_shape", "g", "launches"),
    [
        # One grid per member, one g: a single launch over the whole field.
        (NESTED_SHAPE, 2.0, [(NESTED_SHAPE, NESTED_SHAPE, 2.0)]),
        # A grid shared by the batch: one launch per member of the outer axis.
        ((3, 4), 2.0, [((3, 4), (3, 4), 2.0)] * 2),
        # One g per member of the outer axis, in the field's order.
        (
            NESTED_SHAPE,
            np.array([1.0, 2.0]).reshape(2, 1, 1),
            [((3, 4), (3, 4), 1.0), ((3, 4), (3, 4), 2.0)],
        ),
        # One g per member of the inner axis, the grid shared by the outer:
        # six launches, (i, j) reading g[j] and V[j].
        (
            (3, 4),
            np.array([1.0, 2.0, 3.0]).reshape(3, 1),
            [((4,), (4,), float(j + 1)) for _ in range(2) for j in range(3)],
        ),
    ],
)
def test_a_method_per_member_matches_numpy_broadcasting(V_shape, g, launches):
    """Launch by launch, the batch adds what numpy's ``g * V`` broadcasts to."""
    kernels = RecordingKernels()
    A = np.zeros(NESTED_SHAPE)
    V = V_START + np.arange(np.prod(V_shape), dtype=float).reshape(V_shape)
    assert kernels.add(A, V, g) is A
    assert kernels.launches == launches
    np.testing.assert_array_equal(A, np.broadcast_to(g * V, NESTED_SHAPE))


def test_a_method_per_member_refuses_a_strided_field():
    """The refusal reaches the caller before any launch."""
    kernels = RecordingKernels()
    A = np.zeros(STRIDED_SHAPE)[..., ::STRIDE]
    with pytest.raises(ValueError, match="not contiguous"):
        kernels.add(A, np.ones(GRID_SHAPE), ANY_G)
    assert kernels.launches == []


class RecordingUpload:
    """An upload for held_scales that keeps a copy of what it was given."""

    def __init__(self):
        self.uploads = []

    def __call__(self, values, device):
        self.uploads.append(values.copy())
        return values.copy()


def test_held_scales_upload_only_a_change():
    """The same scales are uploaded once; a change, even in place, again."""
    held, upload = {}, RecordingUpload()
    scales = np.ones(FIELD_SHAPE[:1])
    held_scales(held, scales, upload)
    held_scales(held, scales.copy(), upload)
    scales *= 2
    np.testing.assert_array_equal(held_scales(held, scales, upload), scales)
    assert len(upload.uploads) == 2
