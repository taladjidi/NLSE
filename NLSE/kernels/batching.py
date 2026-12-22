"""How a batch of simulations splits into kernel launches.

The CUDA and OpenCL kernels take one simulation's parameters as scalars. The CUDA
kernels index every array with one flat id, so a batch whose parameters differ between
members, or whose potential is shared by them, is run one launch per member; OpenCL's
launch has a dimension for the members that share both (``member_depth``). What a member
is, and which value of each parameter it takes, follows numpy's broadcasting rules
against the field; this module states them once.

Nothing here imports cupy or pyopencl: the rules read shapes and host values
and cut an array by indexing alone, so a numpy array serves as a device one.
"""

import functools
import math
from itertools import repeat

import numpy as np

# Length of an axis numpy broadcasts against any other (numpy's broadcasting
# rules); a parameter of that many values is one value for every simulation.
BROADCAST_LENGTH = 1
# Elements one noise work item adds to: Philox4x32's four words make two
# complex normals (cl_source/noise.cl, cuda_source/noise.cu, mlx_source/noise.metal).
ELEMENTS_PER_PAIR = 2
# reservoir_step's arguments, counted after self: A1, A2 and n, of one shape,
# then amplitude, decay, gain, phase_n and phase_i, each of which may be batched.
RESERVOIR_FIELDS = (0, 1, 2)
RESERVOIR_PARAMS = (3, 4, 5, 6, 7)


def _is_batched_param(value):
    """Return True if a physical parameter differs between simulations."""
    return isinstance(value, np.ndarray) and value.size > BROADCAST_LENGTH


def scalar_value(value):
    """Return a one-value parameter array as its value, anything else as is."""
    return value.item() if isinstance(value, np.ndarray) else value


def _aligned_shape(shape, field_shape, what):
    """Return ``shape`` padded on the left to the field's rank.

    Args:
        shape (tuple of int): Shape of a parameter or a grid.
        field_shape (tuple of int): Shape of the batched field.
        what (str): What the array is, for the message.

    Returns:
        tuple of int: The shape aligned on the field's last axes.

    Raises:
        ValueError: If the array does not broadcast against the field.
    """
    padded = (BROADCAST_LENGTH,) * (len(field_shape) - len(shape)) + tuple(shape)
    if len(padded) != len(field_shape) or any(
        own not in (BROADCAST_LENGTH, other) for own, other in zip(padded, field_shape)
    ):
        raise ValueError(
            f"a {what} of shape {tuple(shape)} does not broadcast against "
            f"a field of shape {tuple(field_shape)}"
        )
    return padded


def param_depth(param_shape, field_shape):
    """Return how many leading axes of the field a parameter varies over.

    The parameter follows numpy's broadcasting rules against the field: its
    shape is aligned on the field's last axes.

    Args:
        param_shape (tuple of int): Shape of a parameter holding more than one value.
        field_shape (tuple of int): Shape of the batched field.

    Returns:
        int: Index past the last axis along which the parameter changes.

    Raises:
        ValueError: If the parameter does not broadcast against the field.
    """
    shape = _aligned_shape(param_shape, field_shape, "parameter")
    depth = len(shape)
    while depth and shape[depth - 1] == BROADCAST_LENGTH:
        depth -= 1
    return depth


def grid_depth(grid_shape, field_shape):
    """Return how many leading axes of the field a grid does not span.

    A launch indexes the grid with the field's flat id, so it may cover only
    the trailing axes along which the grid has the field's own extent: a
    potential shared by a batch spans the grid axes and none of the batch.

    Args:
        grid_shape (tuple of int):
            Shape of a grid-shaped argument: a potential, a propagator.
        field_shape (tuple of int): Shape of the batched field.

    Returns:
        int: Index past the last axis the grid is narrower than the field along;
            0 for a grid of the field's shape.

    Raises:
        ValueError: If the grid does not broadcast against the field.
    """
    shape = _aligned_shape(grid_shape, field_shape, "grid")
    depth = len(shape)
    while depth and shape[depth - 1] == field_shape[depth - 1]:
        depth -= 1
    return depth


def wraps(grid_shape, field_shape):
    """Whether one launch covers the field, reading the grid at its id modulo its size.

    So it is where the grid is the field's last axes, broadcast along every
    axis before them: a propagator of one line against a batch of lines.

    Args:
        grid_shape (tuple of int): Shape of a grid-shaped argument.
        field_shape (tuple of int): Shape of the batched field.

    Returns:
        bool: True where the grid repeats whole over the field.

    Raises:
        ValueError: If the grid does not broadcast against the field.
    """
    shape = _aligned_shape(grid_shape, field_shape, "grid")
    depth = grid_depth(grid_shape, field_shape)
    return all(extent == BROADCAST_LENGTH for extent in shape[:depth])


def batch_depth(params, field_shape):
    """Return how many leading axes of the field the parameters vary over.

    Args:
        params (tuple): Physical parameters, scalars or arrays.
        field_shape (tuple of int): Shape of the field.

    Returns:
        int: 0 when every parameter is one value for the whole field.
    """
    # Only an array can vary; the common, unbatched step holds none, and
    # looking at each value cost it measurably (kernels/cl.py launches).
    if not any(map(isinstance, params, repeat(np.ndarray))):
        return 0
    depth = 0
    for value in params:
        if _is_batched_param(value):
            depth = max(depth, param_depth(value.shape, field_shape))
    return depth


def member_values(value, field_shape, depth):
    """Return a parameter's value for each simulation it varies over.

    Args:
        value (float or numpy.ndarray): A physical parameter.
        field_shape (tuple of int): Shape of the batched field.
        depth (int): Number of leading axes the parameters vary over.

    Returns:
        sequence: One scalar per simulation of those ``depth`` axes, in the field's
            order.
    """
    batch = field_shape[:depth]
    if not _is_batched_param(value):
        return [scalar_value(value)] * math.prod(batch)
    padding = (BROADCAST_LENGTH,) * (len(field_shape) - value.ndim)
    shape = (padding + value.shape)[:depth]
    return np.broadcast_to(value.reshape(shape), batch).reshape(-1)


def member_rows(params, field_shape, axes):
    """Return parameters as float32 rows, one per grid of the field, or None.

    One row where the batch shares them all. None where one varies along a
    transformed axis, is not a host value, or does not broadcast against the
    field.

    Args:
        params (tuple): The parameters, floats or host arrays.
        field_shape (tuple of int): Shape of the batched field.
        axes (int): Transformed axes, the field's last.

    Returns:
        numpy.ndarray or None: ``(members, len(params))`` float32.
    """
    try:
        values = tuple(np.asarray(v, np.float64) for v in params)
        depth = batch_depth(values, field_shape)
    except (TypeError, ValueError):
        return None  # a device array, or one that does not broadcast
    batch_axes = len(field_shape) - axes
    if depth > batch_axes:
        return None
    else:
        members = 0 if depth == 0 else batch_axes
        columns = [member_values(v, field_shape, members) for v in values]
        return np.stack(columns, axis=-1).astype(np.float32)


def loop_depth(field_shape, params, grids):
    """Return how many leading axes of the field need a launch per member.

    The CUDA kernels take scalar parameters and index every array with the
    field's flat id, so a launch can cover the field only past the axes a
    parameter varies over and past those a grid does not span.

    Args:
        field_shape (tuple of int): Shape of the field.
        params (sequence): Physical parameters, host scalars or numpy arrays.
        grids (sequence): Grid-shaped arrays read alongside the field, or None.

    Returns:
        int: 0 when one launch covers the whole field.
    """
    depth = batch_depth(params, field_shape)
    for grid in grids:
        # A grid of the field's own shape spans it: no launch of its own.
        if grid is not None and grid.shape != field_shape:
            depth = max(depth, grid_depth(grid.shape, field_shape))
    return depth


def member_depth(field_shape, params, grids, depth):
    """Return how many of ``depth`` leading axes need a launch per member.

    Members past them share their parameters and grids, so a launch with a
    dimension of its own for them covers them all.

    Args:
        field_shape (tuple of int): Shape of the field.
        params (sequence): Physical parameters, host scalars or numpy arrays.
        grids (sequence): Grid-shaped arrays read alongside the field.
        depth (int): Leading axes that are members, at least ``loop_depth``'s.

    Returns:
        int: Index past the last of those axes along which a parameter varies or
            a grid is not one value.
    """
    outer = batch_depth(params, field_shape)
    for grid in grids:
        # The grid's own axes among the field's leading ``depth``.
        axes = max(grid.ndim - (len(field_shape) - depth), 0)
        outer = max(outer, param_depth(grid.shape[:axes], field_shape[:depth]))
    return outer


def member_grid(grid, field_shape, index):
    """Return the block of a grid that the member at ``index`` reads.

    Args:
        grid (array or None):
            A grid-shaped argument, broadcasting against the field: a numpy or a
            device array.
        field_shape (tuple of int): Shape of the field.
        index (tuple of int): The member's index along the field's leading axes.

    Returns:
        array or None: A contiguous view of the grid, one member's worth of points.
    """
    if grid is None:
        return None
    shape = (BROADCAST_LENGTH,) * (len(field_shape) - grid.ndim) + grid.shape
    own = tuple(
        0 if extent == BROADCAST_LENGTH else i for i, extent in zip(index, shape)
    )
    return grid.reshape(shape)[own]


def member_args(args, member, index, layout, values):
    """Return the arguments of one member's launch.

    Args:
        args (tuple): The method's arguments, the field first.
        member (int): The member's position in the field's order.
        index (tuple of int): The member's index along the field's leading axes.
        layout (tuple):
            ``(fields, grids)``, the positions of field-shaped and grid-shaped
            arguments.
        values (dict): Position of each parameter -> its value for every member.

    Returns:
        list: The arguments, each array cut to the member and each parameter its
            scalar.

    Raises:
        ValueError: If a field-shaped argument is not contiguous: the kernel reads it by
            its data pointer alone.
    """
    fields, grids = layout
    picked = list(args)
    for i in fields:
        if not args[i].flags.c_contiguous:
            raise ValueError(
                f"argument {i} of shape {args[i].shape} is not contiguous; "
                f"the kernels read it by its data pointer"
            )
        picked[i] = args[i][index]
    for i in grids:
        picked[i] = member_grid(args[i], args[0].shape, index)
    for i, column in values.items():
        picked[i] = column[member]
    return picked


def per_member(fields, grids=(), params=()):
    """Launch a kernel method once per member where one launch cannot serve.

    Positions count the method's arguments after ``self``; the first is the
    field, which the method returns. The CUDA kernels use it; OpenCL offsets
    its launches instead (``kernels/cl.py``).

    Args:
        fields (tuple of int): Positions of the arguments shaped like the field.
        grids (tuple of int):
            Positions of grid-shaped arguments, which may be shared by a batch.
        params (tuple of int):
            Positions of the physical parameters, which may be batched.

    Returns:
        callable: The decorator.
    """

    def decorator(method):
        @functools.wraps(method)
        def wrapper(self, *args):
            shape = args[0].shape
            depth = loop_depth(
                shape, [args[i] for i in params], [args[i] for i in grids]
            )
            if depth == 0:
                return method(self, *args)
            values = {i: member_values(args[i], shape, depth) for i in params}
            for member, index in enumerate(np.ndindex(*shape[:depth])):
                method(
                    self,
                    *member_args(args, member, index, (fields, grids), values),
                )
            return args[0]

        return wrapper

    return decorator


def coupled_members(fields, params, V1, V2, grid_rank):
    """Return what each member of a coupled field launches with.

    A coupled kernel reads a member's pair at ``i`` and ``i + N_sq``, so a
    batch takes one launch per member, over that member's contiguous pair.

    Args:
        fields (tuple of array): Coupled fields of one shape, (..., 2, *grid),
            contiguous: the kernel reads each by its pointer.
        params (tuple): Physical parameters, scalars or numpy arrays that
            broadcast against one component: the field without its component axis.
        V1 (array or None): Potential of the first component, or None.
        V2 (array or None): Potential of the second, given with V1.
        grid_rank (int): Number of grid axes.

    Returns:
        list: ``(fields, values, V1, V2)`` per member: its pairs, its scalar
            parameters and its potentials' blocks; the arguments themselves,
            uncut, when the field is one pair.
    """
    field_shape = fields[0].shape
    axis = len(field_shape) - 1 - grid_rank
    if axis == 0:
        return [(fields, params, V1, V2)]
    shape = field_shape[:axis] + field_shape[axis + 1 :]
    columns = [member_values(value, shape, axis) for value in params]
    return [
        (
            tuple(field[index] for field in fields),
            tuple(column[member] for column in columns),
            member_grid(V1, shape, index),
            member_grid(V2, shape, index),
        )
        for member, index in enumerate(np.ndindex(*field_shape[:axis]))
    ]


def check_reservoir_operands(A1, A2, n, real_dtype):
    """Refuse operands reservoir_step would map wrongly or write out of bounds.

    Args:
        A1 (Any): Exciton component, a host or a device array.
        A2 (Any): Cavity component.
        n (Any): Reservoir density.
        real_dtype (Any): The dtype of A1's real part, as the backend names it.

    Raises:
        ValueError: If A2 or n is not of A1's shape, or A2 is A1 itself.
        TypeError: If A2 is not of A1's dtype, or n not of its real width.
    """
    if A2.shape != A1.shape or n.shape != A1.shape:
        # An operand of one member's shape would be written by every member.
        raise ValueError(
            f"reservoir_step maps A1, A2 and n of one shape, not {A1.shape}, "
            f"{A2.shape} and {n.shape}"
        )
    elif A2.dtype != A1.dtype or n.dtype != real_dtype:
        raise TypeError(
            f"reservoir_step takes A2 of {A1.dtype} and n of {real_dtype}, not "
            f"{A2.dtype} and {n.dtype}"
        )
    elif A2 is A1:
        raise ValueError("reservoir_step writes A1 and A2, which are one array")
    else:
        return


def noise_pairs(count):
    """Return the work items of a noise launch: one per pair of the count elements.

    Args:
        count (int): Elements of the field.

    Returns:
        int: The pairs, the last one half-filled when count is odd.
    """
    return (count + ELEMENTS_PER_PAIR - 1) // ELEMENTS_PER_PAIR


def grid_scales(scales, field_shape, grid_rank, width):
    """Return the noise's host scales, contiguous at the field's width.

    Args:
        scales (array_like): Each quadrature's standard deviation: one per
            grid, or one per element of the field (a map).
        field_shape (tuple of int): Shape of the field.
        grid_rank (int): Number of grid axes, the last ones of the field.
        width (npt.DTypeLike): The field's real dtype, float32 or float64.

    Returns:
        np.ndarray: The scales, of shape ``field_shape[:-grid_rank]`` or
            ``field_shape``. Not ``np.ascontiguousarray``, which turns a 0-d
            array into a 1-d one.

    Raises:
        ValueError: If scales is neither one value per grid nor one per element.
    """
    values = np.asarray(scales, dtype=width, order="C")
    if values.shape not in (tuple(field_shape[:-grid_rank]), tuple(field_shape)):
        raise ValueError(
            f"add_noise takes one scale per grid of A {tuple(field_shape)}, "
            f"or one per element, not {values.shape}"
        )
    return values


def scale_run(scales_shape, field_shape, grid_rank):
    """Return how many consecutive elements share one scale: the kernels' ``size``.

    Args:
        scales_shape (tuple of int): Shape of the scales, as grid_scales takes them.
        field_shape (tuple of int): Shape of the field.
        grid_rank (int): Number of grid axes, the last ones of the field.

    Returns:
        int: 1 for a map, one scale per element; a grid's points otherwise.
    """
    if tuple(scales_shape) == tuple(field_shape):
        return 1
    else:
        return math.prod(field_shape[-grid_rank:])


def check_device_map(shape, dtype, contiguous, field_shape, width):
    """Refuse a map on the device that add_noise cannot read as it is.

    A device map goes to the kernel without a copy, so it must already be
    one contiguous value per element at the field's width.

    Args:
        shape (tuple of int): The map's shape.
        dtype (Any): The map's dtype, as the backend names it.
        contiguous (bool): Whether the map is C-contiguous.
        field_shape (tuple of int): Shape of the field.
        width (Any): The field's real dtype, as the backend names it.

    Raises:
        ValueError: If the map is not of the field's shape, or not contiguous.
        TypeError: If the map is not at the field's width.
    """
    if tuple(shape) != tuple(field_shape) or not contiguous:
        raise ValueError(
            f"add_noise takes a device map of A's shape {tuple(field_shape)}, "
            f"contiguous, not {tuple(shape)} (contiguous: {contiguous})"
        )
    elif dtype != width:
        raise TypeError(f"add_noise takes a device map of {width}, not {dtype}")
    else:
        return


def uploaded_scales(scales, field_shape, grid_rank, width, held, upload):
    """Return host scales on the device, and how many elements share each.

    A map changes with the field, so it is uploaded each call and not kept;
    one scale per grid is kept by held_scales.

    Args:
        scales (array_like): As grid_scales takes them.
        field_shape (tuple of int): Shape of the field.
        grid_rank (int): Number of grid axes, the last ones of the field.
        width (npt.DTypeLike): The field's real dtype, float32 or float64.
        held (dict): The kernels object's cache of scales, as held_scales takes it.
        upload (Callable): ``upload(values, device)``, as held_scales takes it.

    Returns:
        tuple: The device copy, and the kernels' ``size`` (scale_run).
    """
    values = grid_scales(scales, field_shape, grid_rank, width)
    run = scale_run(values.shape, field_shape, grid_rank)
    if values.shape == tuple(field_shape):
        return upload(values, None), run
    else:
        return held_scales(held, values, upload), run


def held_scales(held, values, upload):
    """Return the device copy of a kernel's scales, uploading them only on a change.

    The noise's change when gamma or the step does, so a run at one step
    uploads once; the drive's sets per member when the last one added differs.

    Args:
        held (dict): A kernels object's cache, (shape, dtype) -> (host copy,
            device copy), that this updates.
        values (np.ndarray): The scales, contiguous: the noise's as grid_scales
            returns them, the drive's one per member.
        upload (Callable): ``upload(values, device)`` puts values on the device,
            into ``device`` where the backend can refill it (None the first
            time), and returns the device copy.

    Returns:
        Any: The device copy of values.
    """
    key = (values.shape, values.dtype)
    host, device = held.get(key, (None, None))
    if host is None or not np.array_equal(host, values):
        device = upload(values, device)
        # A copy: values may be the caller's own array, which it can change.
        held[key] = (values.copy(), device)
    return device
