"""The moments of a field's intensity that every backend's kernels reduce.

``intensity_moments(A, members, first=None, second=None, isat=None)`` cuts the
field into ``members`` equal contiguous blocks, one per simulation, and
returns a ``(members, MOMENTS)`` float64 host array: for each block, with
``w = |A|^2``, the columns below. ``first`` and ``second`` are real arrays of
A's shape and width (None for a column of zeros); ``isat`` holds one
saturation per member (None, or inf, for none). The step-size probes and the
callbacks read all they need of a field from these, in one pass where the
field is, with ``members * MOMENTS`` numbers crossing to the host.

The moments are float64 numpy's (to 1e-6 for a float32 field) for any |A| a
field's float holds, |A|^2 past that float's range included (tested from
1e-50 to 1e60 on float32). A float32 field's GPU kernels take Isat in float32:
one past its largest (3.4e38) saturates nothing, and the peak's |A|^2 / Isat
has to stay under it. An infinite |A| gives inf, or NaN, where numpy does.

Nothing here imports a device library.
"""

import numpy as np

# Columns of the moments: sum w, max w, sum w first, sum w second and
# sum w^2 / (1 + w / isat). The GPU sources take them from here
# (templating.moments_source); libnlse_cpu's ABI header states the same
# order as NLSE_CPU_MOMENT_* (tests/test_native.py checks it).
SUM = 0
PEAK = 1
FIRST = 2
SECOND = 3
SATURATED = 4
MOMENTS = 5
COLUMNS = {
    "SUM": SUM,
    "PEAK": PEAK,
    "FIRST": FIRST,
    "SECOND": SECOND,
    "SATURATED": SATURATED,
}
# Work items of a GPU group at most, a power of two, and groups per member:
# fixed, so that a member's moments do not depend on the batch. They may
# differ in the last bits between devices: group_size clamps the group to what
# the kernel runs on the device, and the sums are added in another order. 256
# is the largest group Apple's OpenCL takes; 64 groups keep 16384 items in
# flight per member.
GROUP = 256
GROUPS = 64


def group_size(limit: int) -> int:
    """Return the work items of a group: GROUP, or the largest power of two under it.

    Args:
        limit (int): The most a group of the kernel may hold on the device.

    Returns:
        int: A power of two, at most ``GROUP`` and ``limit``.

    Raises:
        ValueError: If ``limit`` is below 1.
    """
    if limit < 1:
        raise ValueError(f"a device that runs groups of {limit} items runs nothing")
    else:
        return 1 << (min(GROUP, limit).bit_length() - 1)


def member_size(A, members: int) -> int:
    """Return the elements of each member's block of A.

    Args:
        A (Any): The field, any backend's array.
        members (int): How many blocks it is cut into, at least 1.

    Returns:
        int: ``A.size // members``.

    Raises:
        ValueError: If ``members`` is below 1 or does not divide A's size.
    """
    size = int(np.prod(A.shape))
    if members < 1 or size % members != 0:
        raise ValueError(
            f"intensity_moments cuts a field of {size} elements into {members} "
            f"equal members, which does not divide"
        )
    else:
        return size // members


def member_isat(isat, members: int) -> np.ndarray:
    """Return one saturation per member, float64 and contiguous.

    Args:
        isat (Any): None, one value, or ``members`` values, on the host.
        members (int): How many members there are.

    Returns:
        np.ndarray: ``members`` values, inf where there is no saturation.

    Raises:
        ValueError: If ``isat`` holds neither one value nor one per member.
    """
    if isat is None:
        return np.full(members, np.inf)
    values = np.asarray(isat, dtype=np.float64).reshape(-1)
    if values.size == 1:
        return np.full(members, values[0])
    elif values.size == members:
        return np.ascontiguousarray(values)
    else:
        raise ValueError(
            f"intensity_moments takes one isat or one per member ({members}), "
            f"not {values.size}"
        )


def fold_partials(partials: np.ndarray) -> np.ndarray:
    """Fold the GPU kernels' per-group partials into each member's moments.

    A group's partials hold its largest ``|A|``, and its other columns over
    that squared (``SATURATED`` over its fourth power), so that no float32
    ``|A|^2`` or sum under- or overflows (shared_source/intensity_moments.h).
    The peak goes back in here, in float64.

    Args:
        partials (np.ndarray): ``(members, groups, MOMENTS)`` partials, in the
            order the groups cover the member.

    Returns:
        np.ndarray: ``(members, MOMENTS)`` float64: the groups' sums summed,
            their peaks' peak.
    """
    partials = np.asarray(partials, dtype=np.float64)
    peak = partials[..., PEAK] ** 2
    # An infinite peak times a column of 0 is NaN, as numpy's inf * 0 is.
    with np.errstate(invalid="ignore"):
        scaled = partials * peak[..., None]
        scaled[..., SATURATED] *= peak
    moments = scaled.sum(axis=1)
    moments[:, PEAK] = peak.max(axis=1)
    return moments
