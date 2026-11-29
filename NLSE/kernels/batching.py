"""How a batch of simulations splits into kernel launches.

The CUDA and OpenCL kernels take one simulation's parameters as scalars and
index every array with one flat id. A batch whose parameters differ between
members, or whose potential is shared by them, is therefore run one launch per
member. What a member is, and which value of each parameter it takes, follows
numpy's broadcasting rules against the field; this module states them once.

Nothing here imports cupy or pyopencl: shapes and host values only.
"""

import math

import numpy as np

# Length of an axis numpy broadcasts against any other (numpy's broadcasting
# rules); a parameter of that many values is one value for every simulation.
BROADCAST_LENGTH = 1


def is_batched_param(value):
    """Return True if a physical parameter differs between simulations."""
    return isinstance(value, np.ndarray) and value.size > BROADCAST_LENGTH


def scalar_value(value):
    """Return a one-value parameter array as its value, anything else as is."""
    return value.item() if isinstance(value, np.ndarray) else value


def _aligned_shape(shape, field_shape, what):
    """Return ``shape`` padded on the left to the field's rank.

    Parameters
    ----------
    shape : tuple of int
        Shape of a parameter or a grid.
    field_shape : tuple of int
        Shape of the batched field.
    what : str
        What the array is, for the message.

    Returns
    -------
    tuple of int
        The shape aligned on the field's last axes.

    Raises
    ------
    ValueError
        If the array does not broadcast against the field.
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

    Parameters
    ----------
    param_shape : tuple of int
        Shape of a parameter holding more than one value.
    field_shape : tuple of int
        Shape of the batched field.

    Returns
    -------
    int
        Index past the last axis along which the parameter changes.

    Raises
    ------
    ValueError
        If the parameter does not broadcast against the field.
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

    Parameters
    ----------
    grid_shape : tuple of int
        Shape of a grid-shaped argument: a potential, a propagator.
    field_shape : tuple of int
        Shape of the batched field.

    Returns
    -------
    int
        Index past the last axis the grid is narrower than the field along;
        0 for a grid of the field's shape.

    Raises
    ------
    ValueError
        If the grid does not broadcast against the field.
    """
    shape = _aligned_shape(grid_shape, field_shape, "grid")
    depth = len(shape)
    while depth and shape[depth - 1] == field_shape[depth - 1]:
        depth -= 1
    return depth


def batch_depth(params, field_shape):
    """Return how many leading axes of the field the parameters vary over.

    Parameters
    ----------
    params : tuple
        Physical parameters, scalars or arrays.
    field_shape : tuple of int
        Shape of the field.

    Returns
    -------
    int
        0 when every parameter is one value for the whole field.
    """
    depth = 0
    for value in params:
        if is_batched_param(value):
            depth = max(depth, param_depth(value.shape, field_shape))
    return depth


def member_values(value, field_shape, depth):
    """Return a parameter's value for each simulation it varies over.

    Parameters
    ----------
    value : float or numpy.ndarray
        A physical parameter.
    field_shape : tuple of int
        Shape of the batched field.
    depth : int
        Number of leading axes the parameters vary over.

    Returns
    -------
    sequence
        One scalar per simulation of those ``depth`` axes, in the field's
        order.
    """
    batch = field_shape[:depth]
    if not is_batched_param(value):
        return [scalar_value(value)] * math.prod(batch)
    padding = (BROADCAST_LENGTH,) * (len(field_shape) - value.ndim)
    shape = (padding + value.shape)[:depth]
    return np.broadcast_to(value.reshape(shape), batch).reshape(-1)
