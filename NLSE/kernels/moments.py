"""The moments of a field's intensity that every backend's kernels reduce.

``intensity_moments(A, members, first=None, second=None, isat=None)`` cuts the
field into ``members`` equal contiguous blocks, one per simulation, and
returns a ``(members, MOMENTS)`` float64 host array: for each block, with
``w = |A|^2``, the columns below. ``first`` and ``second`` are real arrays of
A's shape and width (None for a column of zeros); ``isat`` holds one
saturation per member (None, or inf, for none). The step-size probes and the
callbacks read all they need of a field from these, in one pass where the
field is, with ``members * MOMENTS`` numbers crossing to the host.

Nothing here imports a device library.
"""

import numpy as np

# Columns of the moments: sum w, max w, sum w first, sum w second and
# sum w^2 / (1 + w / isat). native/cpu/kernels.h holds the same.
SUM = 0
PEAK = 1
FIRST = 2
SECOND = 3
SATURATED = 4
MOMENTS = 5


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
    """Fold per-block partial moments into each member's.

    Args:
        partials (np.ndarray): ``(members, blocks, MOMENTS)`` partials, in the
            order the blocks cover the member.

    Returns:
        np.ndarray: ``(members, MOMENTS)`` float64: the block sums summed, the
            block peaks' peak.
    """
    partials = np.asarray(partials, dtype=np.float64)
    moments = partials.sum(axis=1)
    moments[:, PEAK] = partials[:, :, PEAK].max(axis=1)
    return moments
