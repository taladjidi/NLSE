"""The vortex list every backend's ``plaquette_vortices`` kernel fills.

``plaquette_vortices(A, threshold, half_rows, half_cols, capacity)`` takes a
stack of planes, A of shape ``(*planes, rows, cols)``, and finds each
plaquette whose field winds about 0 (shared_source/vortices.h): one launch,
one item per plaquette, a winding kept where ``|A|^2`` summed over a box of
``2 half_rows x 2 half_cols`` points about the plaquette reaches its plane's
``threshold``. It returns ``(count, found, corners)``: the true number kept,
the first ``min(count, capacity)`` rows of the ``(capacity, COLUMNS)`` int32
list, and each row's ``CORNERS`` field values at the field's width, in the
plaquette's path order, on the host, in no order. Only the count and those
rows cross.
NLSE/vortices.py (detect_vortices) builds the thresholds and runs again with
room for every one when the count passes the capacity.

Nothing here imports a device library.
"""

import math

# Columns of the list: the plane's flat index in the stack, the plaquette's
# first corner r cols + c within the plane, and the winding (+1 or -1 but for
# a field that turns twice round a plaquette).
PLANE = 0
PLAQUETTE = 1
CHARGE = 2
COLUMNS = 3
COLUMN_INDEX = {"PLANE": PLANE, "PLAQUETTE": PLAQUETTE, "CHARGE": CHARGE}
# Field values a row carries: the plaquette's corners (r, c), (r, c + 1),
# (r + 1, c + 1), (r + 1, c), from which the host places the vortex.
CORNERS = 4
# Rows of the list a first launch has room for: 768 KiB of int32 and 2 MiB of
# complex64 corners. A 2048 x 2048 plane of white noise winds at a third of its
# plaquettes (1.4 million, 0.3334 measured at 1024^2), so a turbulent field
# with a low floor may need the second launch; a beam's vortices fit.
CAPACITY = 65536
# Plaquettes of a stack one launch takes at most: the plaquette, the count
# and the slots are 32-bit on every device.
LIMIT = 2**31 - 1


def stack_shape(A, threshold, half_rows: int, half_cols: int, capacity: int) -> tuple:
    """Return A's planes, rows and columns, or raise if the kernel cannot take them.

    Args:
        A (Any): The field, ``(*planes, rows, cols)``.
        threshold (np.ndarray): One threshold per plane.
        half_rows (int): Half the box's rows, 1 to ``rows // 2``.
        half_cols (int): Half the box's columns, 1 to ``cols // 2``.
        capacity (int): Rows of the list, 1 to ``LIMIT``.

    Returns:
        tuple: ``(planes, rows, cols)``.

    Raises:
        ValueError: If any of them is out of its range.
    """
    if len(A.shape) < 2 or min(A.shape[-2:]) < 2:
        raise ValueError(
            f"plaquette_vortices takes planes of 2 x 2 at least, not {A.shape}"
        )
    rows, cols = A.shape[-2:]
    planes = math.prod(A.shape[:-2])
    if planes < 1:
        raise ValueError(f"plaquette_vortices takes one plane at least, not {A.shape}")
    elif planes * rows * cols > LIMIT:
        raise ValueError(
            f"plaquette_vortices takes {LIMIT} plaquettes a launch, not "
            f"{planes} planes of {rows} x {cols}"
        )
    elif not (1 <= half_rows <= rows // 2 and 1 <= half_cols <= cols // 2):
        raise ValueError(
            f"a box of 2 x {half_rows} by 2 x {half_cols} does not fit {rows} x {cols}"
        )
    elif len(threshold) != planes:
        raise ValueError(f"{len(threshold)} thresholds for {planes} planes")
    elif not 1 <= capacity <= LIMIT:
        raise ValueError(f"a capacity of 1 to {LIMIT}, not {capacity}")
    else:
        return planes, rows, cols
