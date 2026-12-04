"""Tests that every backend's intensity moments are numpy's, member by member."""

import json
import subprocess
import sys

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
# The same of a complex128 field, its sums in float64 throughout (measured
# near 1e-15, CPU).
DOUBLE_RTOL = 1e-12
# Points of a member that fills not even one group (moments.GROUP); alone,
# fewer than the 8 elements MLX binds as device memory (mlx_kernels).
UNDER_A_GROUP = 7
# Seconds a child process reducing UNDER_A_GROUP points may take: an import
# and one kernel's build.
CHILD_TIMEOUT = 120
# A child reducing one member of UNDER_A_GROUP points with weights, in its
# own process because a kernel that fails to build aborts it.
TINY_FIELD = """
import json, sys
import numpy as np
from NLSE.backends import get_backend
backend = get_backend(sys.argv[1])
given = json.loads(sys.argv[2])
field = (np.array(given["re"]) + 1j * np.array(given["im"])).astype(np.complex64)
weights = backend.from_numpy(np.array(given["weights"], dtype=np.float32))
rows = backend.kernels.intensity_moments(
    backend.from_numpy(field), 1, weights, weights, 1.0
)
print(json.dumps(rows.tolist()))
"""
# An amplitude whose intensity squared, 8.1e41, overflows float32 (largest
# 3.4e38), and saturations that do and do not cut it down.
LARGE_AMPLITUDE = 3e10
LARGE_ISAT = np.array([1e3, np.inf, 1e30])
# Amplitudes whose intensity, 1e-50 and 1e60, is outside float32's range
# (normal from 1.2e-38 to 3.4e38), though they are inside it, each with
# saturations that keep the peak's |A|^2 / Isat under float32's largest (the
# kernels' bound, moments.fold_partials).
OUTSIDE_FLOAT32 = {
    1e-25: ISAT,
    1e30: np.array([1e30, np.inf, 1e36]),
}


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


def weighted(backend_name, size, dtype=np.complex64, scale=1.0, isat=ISAT):
    """Return a backend's moments of a random batch and weights, and numpy's."""
    backend = get_backend(backend_name)
    rng = np.random.default_rng(0)
    field = (scale * random_field((MEMBERS, size), dtype)).astype(dtype)
    real = np.finfo(dtype).dtype
    first, second = (rng.random((MEMBERS, size)).astype(real) for _ in range(2))
    device = [backend.from_numpy(x) for x in (field, first, second)]
    got = backend.kernels.intensity_moments(*device[:1], MEMBERS, *device[1:], isat)
    return got, reference(field, first, second, isat)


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


@pytest.mark.parametrize(
    ("limit", "items"),
    [(1, 1), (64, 64), (100, 64), (256, moments.GROUP), (1024, moments.GROUP)],
)
def test_a_group_is_the_largest_power_of_two_the_device_and_group_allow(limit, items):
    """group_size: a power of two, at most moments.GROUP and the device's limit."""
    assert moments.group_size(limit) == items


def test_a_device_that_runs_no_item_is_refused():
    """A limit under 1 item is an error."""
    with pytest.raises(ValueError):
        moments.group_size(0)


@pytest.mark.parametrize("members", [0, 2])
def test_members_must_cut_the_field_evenly(members):
    """No members, or members that do not divide the field, is an error."""
    with pytest.raises(ValueError):
        moments.member_size(np.zeros(SIZE * MEMBERS), members)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_complex128_field_reduces_in_double(backend_name):
    """Where the backend computes in double, so do the moments."""
    if not get_backend(backend_name).supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    got, want = weighted(backend_name, SIZE, np.complex128)
    np.testing.assert_allclose(got, want, rtol=DOUBLE_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_member_under_one_group(backend_name):
    """A member of fewer points than a group's threads: most of them hold none."""
    got, want = weighted(backend_name, UNDER_A_GROUP)
    np.testing.assert_allclose(got, want, rtol=MOMENTS_RTOL)


@pytest.mark.untraced
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_field_under_eight_elements(backend_name):
    """One member of UNDER_A_GROUP points, weighted: numpy's, and no abort."""
    field = random_field(UNDER_A_GROUP)
    weights = np.random.default_rng(0).random(UNDER_A_GROUP).astype(np.float32)
    given = {
        "re": field.real.tolist(),
        "im": field.imag.tolist(),
        "weights": weights.tolist(),
    }
    result = subprocess.run(
        [sys.executable, "-c", TINY_FIELD, backend_name, json.dumps(given)],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    got = np.array(json.loads(result.stdout.splitlines()[-1]))
    w = np.abs(field.astype(np.complex128)) ** 2
    weighted_sum = (w * weights).sum()
    want = np.zeros(moments.MOMENTS)
    want[[moments.SUM, moments.PEAK, moments.FIRST, moments.SECOND]] = (
        w.sum(),
        w.max(),
        weighted_sum,
        weighted_sum,
    )
    want[moments.SATURATED] = (w * w / (1 + w)).sum()
    np.testing.assert_allclose(got[0], want, rtol=MOMENTS_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_intensity_whose_square_overflows_float32(backend_name):
    """w^2 past float32's range: the sums are still float64 numpy's, finite."""
    got, want = weighted(backend_name, SIZE, scale=LARGE_AMPLITUDE, isat=LARGE_ISAT)
    assert np.all(np.isfinite(got)), f"{backend_name}: {got}"
    np.testing.assert_allclose(got, want, rtol=MOMENTS_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("scale", OUTSIDE_FLOAT32, ids=str)
def test_an_intensity_outside_float32(backend_name, scale):
    """|A|^2 under or over float32's range: the moments are still numpy's."""
    got, want = weighted(backend_name, SIZE, scale=scale, isat=OUTSIDE_FLOAT32[scale])
    assert np.all(np.isfinite(got)) and np.all(got[:, moments.SUM] > 0), got
    np.testing.assert_allclose(got, want, rtol=MOMENTS_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_infinite_element_is_numpys_inf(backend_name):
    """An infinite |A| makes its member's sums inf, or NaN where numpy's are."""
    backend = get_backend(backend_name)
    field = random_field((MEMBERS, SIZE))
    field[1, SIZE // 2] = np.inf
    weights = np.ones((MEMBERS, SIZE), np.float32)
    on_device = backend.from_numpy(weights)
    rows = backend.kernels.intensity_moments(
        backend.from_numpy(field), MEMBERS, on_device, on_device, ISAT
    )
    with np.errstate(invalid="ignore"):
        want = reference(field, weights, weights, ISAT)
    assert rows[1, moments.SUM] == np.inf, f"{backend_name}: {rows[1]}"
    np.testing.assert_allclose(rows, want, rtol=MOMENTS_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_infinite_isat_saturates_nothing(backend_name):
    """Isat = inf is no saturation: the moments without one, to the bit."""
    backend = get_backend(backend_name)
    field = backend.from_numpy(random_field((MEMBERS, SIZE)))
    infinite = backend.kernels.intensity_moments(field, MEMBERS, isat=np.inf)
    none = backend.kernels.intensity_moments(field, MEMBERS)
    assert np.array_equal(infinite, none)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_nan_spoils_its_member_alone(backend_name):
    """A NaN makes every moment of its member NaN, as numpy's, and no other's."""
    backend = get_backend(backend_name)
    field = random_field((MEMBERS, SIZE))
    field[1, SIZE // 2] = np.nan
    weights = backend.from_numpy(np.ones((MEMBERS, SIZE), np.float32))
    rows = backend.kernels.intensity_moments(
        backend.from_numpy(field), MEMBERS, weights, weights, ISAT
    )
    assert np.all(np.isnan(rows[1])), f"{backend_name}: {rows[1]}"
    assert np.all(np.isfinite(rows[[0, 2]])), f"{backend_name}: {rows}"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_fft_into_leaves_its_input_alone(backend_name):
    """fft_into returns the transform of the field, which it leaves as it was."""
    backend = get_backend(backend_name)
    host = random_field((MEMBERS, 64, 64))
    field = backend.from_numpy(host)
    plans = backend.build_fft(field.shape, (-2, -1), field.dtype, array=field)
    out = backend.fft_into(field, backend.allocate_field(host.shape, host.dtype), plans)
    np.testing.assert_allclose(
        np.asarray(backend.to_numpy(out)),
        np.fft.fft2(host.astype(np.complex128)),
        rtol=MOMENTS_RTOL,
        atol=MOMENTS_RTOL * 64 * 64,
    )
    assert np.array_equal(np.asarray(backend.to_numpy(field)), host)
