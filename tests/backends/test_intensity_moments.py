"""Tests that every backend's intensity moments are numpy's, member by member."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, random_field
from NLSE.backends import get_backend
from NLSE.kernels import moments

# Members of the batch, and the points of each: odd, so no block is a power of two.
MEMBERS = 3
SIZE = 129 * 65
# Saturation of each member, in the field's units: below, at and above its peak.
ISAT = np.array([0.1, 1.0, 10.0])
# Moments against float64 numpy: float32 data, float64 sums (measured near 1e-7).
MOMENTS_RTOL = 1e-6


def reference(field, first, second, isat):
    """Return the moments in float64 numpy, one row per member."""
    w = np.abs(field.astype(np.complex128).reshape(MEMBERS, -1)) ** 2
    rows = np.zeros((MEMBERS, moments.MOMENTS))
    rows[:, moments.SUM] = w.sum(axis=1)
    rows[:, moments.PEAK] = w.max(axis=1)
    rows[:, moments.FIRST] = (w * first.reshape(MEMBERS, -1)).sum(axis=1)
    rows[:, moments.SECOND] = (w * second.reshape(MEMBERS, -1)).sum(axis=1)
    rows[:, moments.SATURATED] = (w * w / (1 + w / isat[:, None])).sum(axis=1)
    return rows


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_moments_are_numpys_alone_and_in_a_batch(backend_name):
    """Each member's row, from the batch or alone, is the float64 reference."""
    backend = get_backend(backend_name)
    rng = np.random.default_rng(0)
    field = random_field((MEMBERS, SIZE))
    first, second = (rng.random((MEMBERS, SIZE)).astype(np.float32) for _ in range(2))
    device = [backend.from_numpy(x) for x in (field, first, second)]
    batch = backend.kernels.intensity_moments(*device[:1], MEMBERS, *device[1:], ISAT)
    want = reference(field, first, second, ISAT)
    np.testing.assert_allclose(batch, want, rtol=MOMENTS_RTOL)
    for m in range(MEMBERS):
        alone = [
            backend.from_numpy(np.ascontiguousarray(x[m]))
            for x in (field, first, second)
        ]
        row = backend.kernels.intensity_moments(*alone[:1], 1, *alone[1:], ISAT[m])
        assert np.array_equal(row[0], batch[m]), (
            f"{backend_name}: member {m} reduces to {row[0]} alone, {batch[m]} in the batch"
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_no_weights_and_no_saturation(backend_name):
    """Missing weights give 0, and no Isat saturates nothing."""
    backend = get_backend(backend_name)
    field = random_field((MEMBERS, SIZE))
    rows = backend.kernels.intensity_moments(backend.from_numpy(field), MEMBERS)
    w = np.abs(field.astype(np.complex128).reshape(MEMBERS, -1)) ** 2
    assert np.all(rows[:, [moments.FIRST, moments.SECOND]] == 0)
    np.testing.assert_allclose(
        rows[:, moments.SATURATED], (w * w).sum(axis=1), rtol=MOMENTS_RTOL
    )


@pytest.mark.parametrize("members", [0, 2])
def test_members_must_cut_the_field_evenly(members):
    """No members, or members that do not divide the field, is an error."""
    with pytest.raises(ValueError):
        moments.member_size(np.zeros(SIZE * MEMBERS), members)
