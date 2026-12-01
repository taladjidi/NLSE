"""CUDA's apply_propagator: one launch where the propagator repeats over the field."""

import numpy as np
import pytest
from NLSE.backends import list_available_backends
from NLSE.kernels.batching import wraps

N = 64  # points along the last axis
M = 8  # rows of a 2D grid
B = 3  # members of a batch
# Kernel product against cupy's, max relative difference: both are one complex
# float32 multiply, measured equal (0.0) on an RTX 3050.
PRODUCT_RTOL = 1e-6
RNG = np.random.default_rng(0)

# id: (field shape, propagator shape, kernel launches).
CASES = {
    "one line": ((N,), (N,), 1),
    "a batch of lines": ((B, N), (N,), 1),
    "a batch of grids": ((B, M, N), (M, N), 1),
    "a grid padded with ones": ((B, M, N), (1, M, N), 1),
    "one propagator per member": ((B, M, N), (B, M, N), 1),
    "one line per member": ((B, M, N), (B, 1, N), B * M),
}


def complex64(shape):
    """Return a complex64 host array of unit-variance entries."""
    values = RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)
    return values.astype(np.complex64)


@pytest.mark.parametrize(
    ("grid", "field", "expected"),
    [
        ((N,), (B, N), True),
        ((M, N), (B, M, N), True),
        ((1, M, N), (B, M, N), True),
        ((B, M, N), (B, M, N), True),
        ((B, 1, N), (B, M, N), False),
        ((M, 1), (B, M, N), False),
    ],
)
def test_wraps_is_a_grid_of_the_last_axes(grid, field, expected):
    """A grid wraps where it spans the field's last axes, broadcast before them."""
    assert wraps(grid, field) is expected


def test_wraps_refuses_what_does_not_broadcast():
    """A grid that does not broadcast against the field raises, as grid_depth does."""
    with pytest.raises(ValueError, match="does not broadcast"):
        wraps((M + 1, N), (B, M, N))


@pytest.mark.skipif(
    "CUPY" not in list_available_backends(), reason="apply_propagator is CUDA's"
)
@pytest.mark.parametrize("case", list(CASES))
def test_a_propagator_is_applied_in_as_few_launches_as_it_repeats(case, monkeypatch):
    """A *= propagator, broadcast, in one launch unless the propagator varies by row."""
    import cupy as cp
    from NLSE.kernels.cupy_kernels import CUDAKernels

    field_shape, grid_shape, launches = CASES[case]
    launched = []
    launch = CUDAKernels._launch
    monkeypatch.setattr(
        CUDAKernels,
        "_launch",
        staticmethod(lambda *args: launched.append(1) or launch(*args)),
    )
    A, P = complex64(field_shape), complex64(grid_shape)
    expected = cp.asarray(A) * cp.asarray(P)
    got = CUDAKernels().apply_propagator(cp.asarray(A), cp.asarray(P))
    error = cp.max(cp.abs(got - expected)) / cp.max(cp.abs(expected))
    assert float(error) < PRODUCT_RTOL
    assert len(launched) == launches
