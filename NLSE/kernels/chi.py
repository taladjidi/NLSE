"""What every backend's chi_medium kernel takes (NLSE/solvers/chi_medium.py).

The table and its line below at the field's width, one table or one per
simulation, and the run's peak ``|A|^2``: one float32, which the GPU kernels
raise by a 32-bit atomic max on its bits (shared_source/chi_medium.h) and the
CPU kernel by a compare-and-swap.
"""

from enum import IntEnum
from typing import Any

import numpy as np

# The peak's type: 32-bit integer atomics are core on every GPU dialect
# (OpenCL 1.1 atomic_max, CUDA atomicMax, Metal atomic_uint); 64-bit ones are
# not (OpenCL's cl_khr_int64_extended_atomics is an extension).
PEAK_DTYPE = np.float32


def _numpy_dtype(dtype: Any) -> np.dtype:
    """Return a backend array's dtype as numpy's, by name (MLX's is not numpy's).

    Args:
        dtype (Any): A numpy dtype, or an MLX one such as ``mlx.core.float32``.

    Returns:
        np.dtype: The numpy dtype of that name.
    """
    return np.dtype(str(dtype).rsplit(".", 1)[-1])


def check_chi_arguments(A: Any, table: Any, below: Any, peak: Any, name: str) -> None:
    """Refuse a table, line or peak a chi_medium kernel cannot read with A.

    Args:
        A (Any): The field, ``(*batch, *grid)``, on any backend.
        table (Any): k/2 chi at the nodes, ``(*batch, points)`` or ``(points,)``.
        below (Any): One value per table, flat.
        peak (Any): The run's peak.
        name (str): The kernel, for the messages.

    Raises:
        ValueError: If the table's batch is not A's leading axes, below is not
            one value per table, table and below are not A's width, or peak
            is not one float32.
    """
    batch = tuple(table.shape[:-1])
    tables = int(np.prod(batch))
    if tuple(A.shape[: len(batch)]) != batch:
        raise ValueError(f"{name}: a table of {table.shape} does not batch {A.shape}")
    elif tuple(below.shape) != (tables,):
        raise ValueError(f"{name}: below is {below.shape}, not ({tables},)")
    elif table.dtype != A.dtype or below.dtype != A.dtype:
        raise ValueError(f"{name}: the table is not at the field's width {A.dtype}")
    elif peak.size != 1 or _numpy_dtype(peak.dtype) != PEAK_DTYPE:
        raise ValueError(f"{name}: peak must be one float32, not {peak.dtype}")


def check_noise_arguments(A: Any, table: Any, below: Any, scales: Any) -> None:
    """Refuse a variance table, line or map chi_noise_scales cannot use with A.

    Args:
        A (Any): The field, ``(*batch, *grid)``, on any backend.
        table (Any): The real table, ``(*batch, points)`` or ``(points,)``.
        below (Any): One real value per table, flat.
        scales (Any): The map written, of A's shape.

    Raises:
        ValueError: If the table's batch is not A's leading axes, below is not
            one value per table, scales is not A's shape, or table, below and
            scales are not A's real width.
    """
    name = "chi_noise_scales"
    batch = tuple(table.shape[:-1])
    width = _numpy_dtype(A.dtype).type(0).real.dtype
    widths = {_numpy_dtype(array.dtype) for array in (table, below, scales)}
    if tuple(A.shape[: len(batch)]) != batch:
        raise ValueError(f"{name}: a table of {table.shape} does not batch {A.shape}")
    elif tuple(below.shape) != (int(np.prod(batch)),):
        raise ValueError(f"{name}: below is {below.shape}, not one per table")
    elif tuple(scales.shape) != tuple(A.shape):
        raise ValueError(f"{name}: scales is {scales.shape}, not A's {A.shape}")
    elif widths != {width}:
        raise ValueError(f"{name}: the table and scales are not at {width}")


class PotentialKind(IntEnum):
    """How a chi_medium kernel reads V (the kernels' ``potential_kind``)."""

    NONE = 0
    REAL = 1
    COMPLEX = 2


def chi_potential(A: Any, V: Any, name: str) -> tuple[PotentialKind, int]:
    """Return how a GPU chi_medium kernel reads V: its kind and its period.

    The kernels read V at the element's flat index modulo its size, so V
    must be A's shape or a trailing part of it (leading 1s aside).

    Args:
        A (Any): The field, ``(*batch, *grid)``.
        V (Any): The scaled potential, or None.
        name (str): The kernel, for the messages.

    Returns:
        tuple[PotentialKind, int]: ``(kind, size)``: the kind of V, size the
            elements V repeats over.

    Raises:
        ValueError: If V is not a trailing part of A's shape, or not at A's
            width.
    """
    if V is None:
        return PotentialKind.NONE, 1
    else:
        shape = tuple(V.shape)
        while shape and shape[0] == 1:
            shape = shape[1:]
        potential = _numpy_dtype(V.dtype)
        complex_potential = potential.kind == "c"
        field = _numpy_dtype(A.dtype)
        width = field if complex_potential else field.type(0).real.dtype
        if shape != tuple(A.shape[A.ndim - len(shape) :]) or V.size == 0:
            raise ValueError(
                f"{name}: V of {V.shape} is not a trailing part of {A.shape}"
            )
        elif potential != width:
            raise ValueError(f"{name}: V is {V.dtype}, not {width}")
        else:
            kind = PotentialKind.COMPLEX if complex_potential else PotentialKind.REAL
            return kind, int(V.size)
