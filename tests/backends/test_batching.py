"""How a batch splits into launches (NLSE/kernels/batching.py)."""

import numpy as np
import pytest
from NLSE.kernels.batching import grid_depth
from NLSE.utils import __CUPY_AVAILABLE__

# A batch of three simulations on a 4 x 8 grid (shape only, nothing is run).
FIELD_SHAPE = (3, 4, 8)


@pytest.mark.parametrize(
    ("grid_shape", "depth"),
    [
        (FIELD_SHAPE, 0),  # one grid per member: one launch covers them all
        ((4, 8), 1),  # shared by the batch: one launch per member
        ((1, 4, 8), 1),  # the same, with the batch axis kept
        ((3, 4, 1), 3),  # narrower along the last axis: one launch per row
    ],
)
def test_a_grid_spans_the_axes_where_it_has_the_fields_extent(grid_shape, depth):
    """The depth stops at the last axis the grid is narrower along."""
    assert grid_depth(grid_shape, FIELD_SHAPE) == depth


def test_a_grid_that_does_not_broadcast_is_refused():
    """A grid of another extent names both shapes."""
    with pytest.raises(ValueError, match=r"\(5, 8\).*\(3, 4, 8\)"):
        grid_depth((5, 8), FIELD_SHAPE)


@pytest.mark.skipif(not __CUPY_AVAILABLE__, reason="the CUDA kernels need CuPy")
def test_a_field_that_is_not_contiguous_is_refused():
    """A kernel reads a field by its pointer, so a strided view is refused."""
    import cupy as cp
    from NLSE.kernels.cupy_kernels import _member_args

    field = cp.zeros((3, 4, 16), dtype=np.complex64)[..., ::2]
    with pytest.raises(ValueError, match="not contiguous"):
        _member_args((field,), 0, (0,), ((0,), ()), {})
