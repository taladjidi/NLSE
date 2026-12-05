"""Tests that every backend's plaquette windings are numpy's, bit for bit."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS
from NLSE.backends import get_backend
from NLSE.kernels import vortices

# A batch of two, two components: odd rows and columns, so no plane is a
# power of two, and the periodic seams are crossed.
STACK = (2, 2, 37, 53)
# The mask box's half-widths in rows and columns.
HALF_ROWS, HALF_COLS = 2, 3
WIDTHS = (np.complex64, np.complex128)
# The least relative gap between two box sums a threshold is put between: the
# kernel sums 2 HALF_ROWS x 2 HALF_COLS = 24 float32 terms (relative error
# under 24 x 6e-8 = 1.4e-6), numpy in float64.
GAP = 1e-4


def noise(shape, dtype=np.complex64):
    """Return complex white noise, both quadratures standard normal."""
    rng = np.random.default_rng(1)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def crossing(a, b):
    """Return the link's crossings of the positive real axis, the kernel's rule."""
    up = (a.imag <= 0) & (b.imag > 0) & (a.real * b.imag > a.imag * b.real)
    down = (b.imag <= 0) & (a.imag > 0) & (a.real * b.imag < a.imag * b.real)
    return up.astype(np.int32) - down.astype(np.int32)


def corners_and_boxes(A, half_rows=HALF_ROWS, half_cols=HALF_COLS):
    """Return each plaquette's winding, corners and float64 box sum of |A|^2."""
    planes = A.reshape(-1, *A.shape[-2:])
    z0 = planes
    z1 = np.roll(z0, -1, axis=-1)
    z2 = np.roll(z1, -1, axis=-2)
    z3 = np.roll(z0, -1, axis=-2)
    winding = crossing(z0, z1) + crossing(z1, z2) + crossing(z2, z3) + crossing(z3, z0)
    intensity = np.abs(planes.astype(np.complex128)) ** 2
    box = sum(
        np.roll(intensity, (-dr, -dc), axis=(-2, -1))
        for dr in range(1 - half_rows, half_rows + 1)
        for dc in range(1 - half_cols, half_cols + 1)
    )
    return winding, np.stack((z0, z1, z2, z3), axis=-1), box


def reference(A, threshold):
    """Return numpy's rows and corners, sorted by plane, then plaquette."""
    winding, corners, box = corners_and_boxes(A)
    least = np.asarray(threshold, dtype=np.float64)[:, None, None]
    keep = (winding != 0) & ((least <= 0) | (box >= least))
    plane, r, c = np.nonzero(keep)
    rows = np.stack((plane, r * A.shape[-1] + c, winding[keep]), axis=1)
    return rows.astype(np.int32), corners[keep]


def launch(backend_name, A, threshold, capacity=vortices.CAPACITY):
    """Return the backend's count, and its rows and corners in numpy's order."""
    backend = get_backend(backend_name)
    count, found, corners = backend.kernels.plaquette_vortices(
        backend.from_numpy(A), np.asarray(threshold), HALF_ROWS, HALF_COLS, capacity
    )
    order = np.lexsort((found[:, vortices.PLAQUETTE], found[:, vortices.PLANE]))
    return count, found[order], corners[order]


def planes_of(A):
    """Return the number of planes of a stack."""
    return int(np.prod(A.shape[:-2]))


def width_or_skip(backend_name, dtype):
    """Skip a complex128 case on a backend without double precision."""
    if (
        dtype == np.complex128
        and not get_backend(backend_name).supports_double_precision()
    ):
        pytest.skip(f"{backend_name} has no double precision")


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_every_winding_is_numpy_s(backend_name, dtype):
    """Without a mask, the list and its corners are numpy's crossing rule's, exactly."""
    width_or_skip(backend_name, dtype)
    A = noise(STACK, dtype)
    threshold = np.zeros(planes_of(A))
    rows, corners = reference(A, threshold)
    count, found, got = launch(backend_name, A, threshold)
    assert count == len(rows)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)
    assert got.dtype == dtype


def mid_gap(sums):
    """Return a threshold between two box sums, far from both, near their median."""
    s = np.sort(sums)
    middle = slice(len(s) // 4, 3 * len(s) // 4)
    gaps = np.diff(s)[middle] / s[1:][middle]
    k = middle.start + int(np.argmax(gaps))
    assert gaps.max() > GAP, "no clear gap: pick another seed"
    return (s[k] + s[k + 1]) / 2


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_mask_is_numpy_s_plane_by_plane(backend_name, dtype):
    """Thresholds of 0, between two box sums, and inf keep numpy's windings."""
    width_or_skip(backend_name, dtype)
    A = noise(STACK, dtype)
    winding, _, box = corners_and_boxes(A)
    between = [mid_gap(box[p][winding[p] != 0]) for p in range(planes_of(A))]
    threshold = np.array([0.0, between[1], np.inf, between[3]])
    rows, corners = reference(A, threshold)
    count, found, got = launch(backend_name, A, threshold)
    assert 0 < count < (winding != 0).sum()
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_count_over_the_capacity_is_the_true_count(backend_name):
    """A list of one row: the count is all of them, the row one of numpy's."""
    A = noise(STACK)
    threshold = np.zeros(planes_of(A))
    rows, corners = reference(A, threshold)
    count, found, got = launch(backend_name, A, threshold, capacity=1)
    assert count == len(rows)
    assert found.shape == (1, vortices.COLUMNS)
    match = np.flatnonzero((rows == found[0]).all(axis=1))
    assert len(match) == 1
    np.testing.assert_array_equal(got[0], corners[match[0]])


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_batch_is_its_planes_alone(backend_name):
    """Each plane of a stack finds what it finds alone, with its index."""
    A = noise(STACK)
    # Near the box sums of white noise, 24 x 2 = 48: each plane masks its own share.
    threshold = 40.0 + 4.0 * np.arange(planes_of(A))
    _, found, got = launch(backend_name, A, threshold)
    for p, plane in enumerate(A.reshape(-1, *STACK[-2:])):
        _, alone, alone_corners = launch(backend_name, plane, threshold[p : p + 1])
        mine = found[:, vortices.PLANE] == p
        assert (alone[:, vortices.PLANE] == 0).all()
        np.testing.assert_array_equal(found[mine][:, 1:], alone[:, 1:])
        np.testing.assert_array_equal(got[mine], alone_corners)


@pytest.mark.parametrize(
    ("shape", "threshold", "half", "capacity"),
    [
        ((5,), [0.0], 1, 1),  # not a plane
        ((1, 5), [0.0], 1, 1),  # a row of plaquettes
        ((0, 4, 4), [], 1, 1),  # no plane
        ((4, 4), [0.0], 3, 1),  # a box wider than the plane
        ((4, 4), [0.0], 0, 1),  # no box
        ((2, 4, 4), [0.0], 1, 1),  # a threshold short
        ((4, 4), [0.0], 1, 0),  # no room
    ],
)
def test_arguments_out_of_range_raise(shape, threshold, half, capacity):
    """stack_shape refuses what no kernel can take, before any launch."""
    with pytest.raises(ValueError):
        vortices.stack_shape(np.zeros(shape), threshold, half, half, capacity)
