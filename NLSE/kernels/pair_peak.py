"""The fastest interaction rate of a coupled pair, that every backend's kernels reduce.

``pair_peak(A, terms)`` returns, for each simulation of a field laid out
``(*batch, 2, *grid)``, the largest over the grid of::

    max(g11 I1 + g12 I2, g21 I1 + g22 I2) / (1 + I1 / Isat1 + I2 / Isat2)

with ``I = |A|^2`` of each component, as a ``(members,)`` float64 host array. The
field stays where it is: ``moments.GROUPS`` numbers a member cross to the host. A
maximum does not depend on the order it is taken in, and a member's points are read
alike alone and in a batch, so the two agree to the bit. The rate is float64 numpy's
to a few ulps, of a double on the CPU and of the field's float on a GPU, |A|^2 past
that float's range included.

Nothing here imports a device library.
"""

import math
from typing import Any, NamedTuple

import numpy as np

# Terms of a point: g11, g12, g21 and g22, then 1 / sqrt(Isat) of each component.
# pair_peak.h and libnlse_cpu (NLSE_CPU_PAIR_TERMS; tests/test_native.py checks it)
# read them in this order.
COUPLINGS = 4
TERMS = 6


class PairTerms(NamedTuple):
    """The medium of a coupled field, as ``pair_peak`` takes it."""

    # (sets, points, TERMS) reals where the field is: sets is 1 or the members,
    # points 1 or the grid's. The couplings are over ``scale``.
    values: Any
    scale: np.ndarray  # each member's largest coupling, float64 on the host
    batch: tuple  # the simulations' axes
    size: int  # grid points of a component

    @property
    def steps(self) -> tuple[int, int]:
        """Terms from a member's to the next's, and from a point's to the next's."""
        sets, points = self.values.shape[:2]
        return points if sets > 1 else 0, 1 if points > 1 else 0


def host_terms(constants: list, batch: tuple, grid: tuple) -> PairTerms:
    """Return the terms of a field from its medium's constants, in float64.

    Args:
        constants (list): ``|g11|``, ``|g12|``, ``|g21|``, ``|g22|``, ``Isat1`` and
            ``Isat2``, each a host array that broadcasts against ``(*batch, *grid)``.
        batch (tuple): The field's axes before the component's.
        grid (tuple): The field's axes after it.

    Returns:
        PairTerms: ``values`` on the host, one point where no constant varies over
            the grid and one set where none varies over the batch.
    """
    rank = len(grid)
    held = np.broadcast_shapes(*(value.shape for value in constants))
    held_batch = held[: max(len(held) - rank, 0)]
    lead = np.broadcast_shapes(batch, held_batch)
    sets = lead if math.prod(held_batch) > 1 else (1,) * len(lead)
    points = grid if math.prod(held[-rank:]) > 1 else (1,) * rank
    values = np.stack(
        [np.broadcast_to(value, (*sets, *points)) for value in constants], axis=-1
    ).astype(np.float64)
    values = values.reshape(math.prod(sets), math.prod(points), TERMS)
    largest = values[..., :COUPLINGS].max(axis=(1, 2))
    scale = np.where(largest > 0, largest, 1.0)
    values[..., :COUPLINGS] /= scale[:, None, None]
    values[..., COUPLINGS:] = 1 / np.sqrt(values[..., COUPLINGS:])
    return PairTerms(
        values, np.broadcast_to(scale, math.prod(lead)), lead, math.prod(grid)
    )


def member_points(A: Any, terms: PairTerms) -> int:
    """Return the grid points of a component of A, once A is the terms' field.

    Args:
        A (Any): The coupled field, any backend's array.
        terms (PairTerms): Its medium.

    Returns:
        int: ``terms.size``.

    Raises:
        ValueError: If A holds other members or points: a kernel would read past
            its end.
    """
    held, members = math.prod(A.shape), len(terms.scale)
    if held != 2 * members * terms.size:
        raise ValueError(
            f"pair_peak reads {members} pairs of components of {terms.size} "
            f"points, off a field of {held} elements"
        )
    else:
        return terms.size


def fold_roots(roots: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Fold the GPU kernels' per-group peaks into each member's peak rate.

    Args:
        roots (np.ndarray): ``(members, groups)`` largest roots of the rate over
            ``scale`` (shared_source/pair_peak.h).
        scale (np.ndarray): ``PairTerms.scale``.

    Returns:
        np.ndarray: ``(members,)`` float64 rates.
    """
    return scale * np.asarray(roots, dtype=np.float64).max(axis=1) ** 2
