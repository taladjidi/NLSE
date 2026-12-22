"""Segments stepped in the fused-axis passes, on the backends that have them.

CUPY and OpenCL open a segment here: what the passes serve, the medium and the
propagators as they take them (``kernels/fused_axis.py``), and the stepper
that runs them. What differs by device is ``FusedAxisDevice``'s.
"""

import abc
import functools
import warnings
from typing import Any

import numpy as np

from ..kernels import batching, fused_axis as fa
from .backend import (
    NONLINEAR_SHARES,
    RUN_CACHE_SIZE,
    Backend,
    Method,
    Segment,
)

# What this module has warned about, each once a process, and the key of a
# failed fused-axis pass.
_WARNED: set = set()
FUSED_AXIS_FAILURE = "fused-axis failure"
# A grid's increment, (rows + offsets) columns: NLSE._separable_factors' three.
GRID_FACTORS = 3
# Warning stacklevels (frames, the warning's own included), to the line in
# NLSE/solvers/: nlse.py's, past open_segment and the backend's method.
OPEN_STACKLEVEL = 4
# The caller of FusedAxisStepper.advance: run.py's.
ADVANCE_STACKLEVEL = 3


class FusedAxisDevice(abc.ABC):
    """The arrays and kernels the fused-axis passes run on, by backend.

    Attributes:
        backend (Backend): Whose ``execute_loop`` steps the runs, and whose own
            path the tuner races.
        library (str): The transform library of that path.
        errors (tuple of type): What a pass raises that failed to build, launch
            or allocate, where the backend's own path still steps.
    """

    library: str
    errors: tuple

    def __init__(self, backend: Backend) -> None:
        self.backend = backend

    @abc.abstractmethod
    def holds(self, array: Any) -> bool:
        """Whether an array is this device's."""

    @abc.abstractmethod
    def empty(self, shape: tuple) -> Any:
        """Return an uninitialized complex64 array."""

    @abc.abstractmethod
    def upload(self, host: np.ndarray) -> Any:
        """Return a host array on the device."""

    @abc.abstractmethod
    def copy(self, field: Any, out: Any) -> None:
        """Copy a field into ``out``, of its shape."""

    @abc.abstractmethod
    def readable(self, field: Any) -> Any:
        """Return a field as a pass reads it: itself, or a contiguous copy."""

    @abc.abstractmethod
    def flat(self, array: Any, dtype: type) -> Any:
        """Return an array flat, contiguous and of a dtype, copied only if need be."""

    @abc.abstractmethod
    def spread(self, array: Any, shape: tuple, axes: int) -> Any:
        """Return a map broadcast to a field's shape, or None where it cannot be."""

    @abc.abstractmethod
    def passes(self, shape: tuple, axes: int, *, potential: bool) -> tuple | None:
        """Return a shape's ``(line passes, column passes or None)``, or None.

        None where the backend's own path stepped it faster, or no pass fits.

        Args:
            shape (tuple): The field's.
            axes (int): Transformed axes, 1 or 2.
            potential (bool): Whether the run applies a potential.
        """


def open_segment(device: FusedAxisDevice, segment: Segment) -> Any:
    """Open a segment in the fused-axis passes, where they serve it; else None.

    A 2D sub-step is col_pass then line_pass, a 1D one a line_pass, each
    from real space to real space, adding the sub-step's increment
    (``NLSE._steps_by_increment``). ``_fused_axis_args`` says what they serve.
    A pass that fails to build, launch or allocate hands the segment back
    too, after a warning, once a process: the field is only read, so the
    backend's own path steps it as if never offered.

    Args:
        device (FusedAxisDevice): The backend's.
        segment (Segment): The steps, and everything they read.

    Returns:
        FusedAxisStepper or None: The stepper, or None where the backend's own
            path steps.
    """
    try:
        args = _fused_axis_args(segment, device)
        if args is None:
            return None
        return FusedAxisStepper(device, segment, args)
    except device.errors as e:
        _warn_fused_axis_failure(e, device.library, OPEN_STACKLEVEL)
        return None


def _warn_fused_axis_failure(error: Exception, library: str, stacklevel: int) -> None:
    """Warn, once a process, that a fused-axis pass failed and ``library`` steps."""
    if FUSED_AXIS_FAILURE not in _WARNED:
        _WARNED.add(FUSED_AXIS_FAILURE)
        warnings.warn(
            f"The fused-axis passes failed ({error}): {library} steps this segment, "
            "and any other they fail.",
            stacklevel=stacklevel,
        )


class FusedAxisStepper:
    """A segment the fused-axis passes step, a run of whole steps at a time.

    A run opens on a real-space field and closes on one, in this stepper's
    output, as are the fields between its steps. ``retarget`` swaps the step
    size, its propagators cached per step size.
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment: its kernels, medium and output field.

        Args:
            device (FusedAxisDevice): Whose arrays and backend step the runs.
            segment (Segment): The steps, and everything they read.
            args (tuple): What ``_fused_axis_args`` returns for ``segment``.
        """
        self._device = device
        self._line, self._column, *_, medium = args
        self._medium = _device_medium(medium, device)
        self._out = device.empty(segment.field.shape)
        # col_pass's output, which line_pass adds in: a grid's alone
        self._part = None if self._column is None else device.empty(segment.field.shape)
        self._open = False
        self._declined = False
        self._runs: dict = {}
        self._remember(segment, args)
        self.retarget(segment)

    def _remember(self, segment: Segment, args: tuple) -> None:
        """Cache the propagators and lengths of the step size of ``segment``."""
        _line, _column, linear, lengths, _medium = args
        before, after = NONLINEAR_SHARES[segment.splitting]
        # The nonlinear step after each sub-step joined to the next one's (the
        # last to the next step's first): N(a) N(b) is N(a + b), the potential real.
        nexts = (*lengths[1:], lengths[0])
        joins = tuple(after * a + before * b for a, b in zip(lengths, nexts))
        # merged Strang: N(dz/2) opens the run and N(-dz/2) closes it
        half = segment.delta_z / 2 if segment.merged else 0.0
        closing = (*joins[:-1], after * lengths[-1] - half)
        # one of the two is 0: a merged run's body is Lie
        opening = half + before * lengths[0]
        key = (segment.delta_z, segment.merged)
        self._runs[key] = (linear, joins, closing, opening)
        while len(self._runs) > RUN_CACHE_SIZE:
            del self._runs[next(iter(self._runs))]

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, the medium unchanged.

        Args:
            segment (Segment): The opened segment with another step size.

        A step no fused-axis pass serves is declined as ``open_segment``
        declines: silently, every later ``advance`` returning None.

        Raises:
            ValueError: If a run is open.
        """
        if self._open:
            raise ValueError("retarget of an opened run: close it first")
        key = (segment.delta_z, segment.merged)
        self._declined = False
        if key not in self._runs:
            args = _fused_axis_args(segment, self._device, self._medium)
            if args is None:
                self._declined = True
                return
            else:
                self._remember(segment, args)
        linear, joins, closing, opening = self._runs[key]
        self._linear = linear
        self._joins = joins
        self._closing_lengths = closing
        self._opening_length = opening
        self._left = segment.n_steps

    def advance(self, field: Any, n_steps: int, *, opening: bool, closing: bool) -> Any:
        """Run the next ``n_steps`` whole steps of the segment on ``field``.

        Args:
            field (array): The real-space field to open a run on, or this
                stepper's output while a run is open.
            n_steps (int): Whole steps, at least 1 and at most those left.
            opening (bool): Whether the run starts on ``field``, in real space.
            closing (bool): Whether the run's last step takes the segment's
                closing half step, or merged half, in place of the steady join.

        Returns:
            array or None: This stepper's output field, or None where the
            backend's own path must step the run: the field is then intact,
            the pass having failed.
        """
        if self._declined:  # at retarget, as open_segment declines
            return None
        self._check(field, n_steps, opening)
        intact = field is not self._out
        try:
            self._run(field, n_steps, opening, closing)
        except self._device.errors as e:
            if not intact:
                raise
            _warn_fused_axis_failure(e, self._device.library, ADVANCE_STACKLEVEL)
            return None
        self._left -= n_steps
        self._open = not closing
        return self._out

    def _check(self, field: Any, n_steps: int, opening: bool) -> None:
        """Refuse a run that does not follow the segment's, or the open run's."""
        if n_steps < 1 or n_steps > self._left:
            raise ValueError(f"{n_steps} steps, but {self._left} are left")
        if opening and self._open:
            raise ValueError("a run opened twice: close the open run first")
        if not opening and not self._open:
            raise ValueError("a run on a field that was never opened")
        if not opening and field is not self._out:
            raise ValueError("a run on a field other than this stepper's")

    def _run(self, field: Any, n_steps: int, opening: bool, closing: bool) -> None:
        """Run the passes of ``n_steps`` steps into this stepper's output."""
        medium = self._medium
        if opening and self._opening_length != 0.0:
            self._line.line_pass(
                self._device.readable(field),
                self._out,
                None,
                medium,
                pre_dz=self._opening_length,
            )
        elif opening and field is not self._out:
            self._device.copy(field, self._out)
        self._device.backend.execute_loop(
            functools.partial(
                _fused_axis_step,
                self._line,
                self._column,
                self._out,
                self._part,
                self._linear,
                self._joins,
                medium,
            ),
            n_steps - 1 if closing else n_steps,
        )
        if closing:
            _fused_axis_step(
                self._line,
                self._column,
                self._out,
                self._part,
                self._linear,
                self._closing_lengths,
                medium,
            )


def _device_medium(medium: Any, device: FusedAxisDevice) -> Any:
    """Return the medium as line_pass takes it: a sweep's constants uploaded once."""
    if isinstance(medium, fa.KerrMedium) and len(medium.constants) > 1:
        return medium._replace(constants=device.upload(medium.constants))
    else:
        # one row, on the host; a ChiMedium's tables, a grid's maps: on the device
        return medium


def _device_vector(value: Any, length: int, device: FusedAxisDevice) -> Any:
    """Return a complex64 device array of length values as a flat one, else None."""
    if device.holds(value) and value.dtype == np.complex64 and value.size == length:
        return device.flat(value, np.complex64)
    else:
        return None


def _on_last_axes(m: Any, shape: tuple, axes: int) -> bool:
    """Whether a real map or potential lies on the field's grid and last leading axes.

    Its leading axes, past any of length 1, must be the field's last leading
    ones, so line l of the field reads line l % (m.size // n) of it.

    Args:
        m (Any): alpha, g, Isat or the scaled potential.
        shape (tuple): The field's shape.
        axes (int): Transformed axes.

    Returns:
        bool: True where the passes read it as it is.
    """
    lead = list(np.shape(m)[:-axes])
    while lead and lead[0] == 1:
        lead.pop(0)
    batch = shape[:-axes]
    # A lead longer than the batch fails the comparison: the slice is shorter.
    return (
        np.ndim(m) >= axes
        and tuple(np.shape(m)[-axes:]) == shape[-axes:]
        and tuple(lead) == batch[len(batch) - len(lead) :]
    )


def _fused_axis_step(line, column, field, part, linear, joins, medium) -> None:
    """Run one step's passes on the real-space field in place.

    Each sub-step adds its increment, then takes its nonlinear step from
    ``joins``. A grid's increment (P - 1)/N is ``(rows + offsets) columns``
    (``_device_ops``): col_pass takes the rows down the columns into ``part``,
    and line_pass adds FFT(part) to W FFT(field) along the lines, W the
    offsets times the rows' length, before the columns factor.

    Args:
        line (FusedAxisPasses): The last axis's kernels.
        column (FusedAxisPasses or None): The first axis's, None for a line.
        field (array): In real space.
        part (array or None): A grid's col_pass output, of field's shape.
        linear (tuple): Per sub-step, its increment (a line) or ``(rows,
            columns, W)`` (a grid).
        joins (tuple of float): The nonlinear step after each sub-step.
        medium (KerrMedium, GridKerrMedium or ChiMedium): As line_pass takes it.
    """
    for op, dz in zip(linear, joins, strict=True):
        if column is None:
            P, W = op, None
        else:
            rows, P, W = op
            column.col_pass(field, part, rows)
        line.line_pass(
            field, field, P, medium, part=part, W=W, fwd_first=True, inv=True, dz=dz
        )


def _fused_axis_args(
    segment: Segment, device: FusedAxisDevice, medium: Any = None
) -> tuple | None:
    """Return what open_segment launches for a segment it serves, or None.

    Served: what ``_eligible`` takes, in a chi(I) medium or with alpha, n2 and
    Isat shared by the batch, one per member of it, or all three on the grid
    (``_medium``), a shape ``FusedAxisDevice.passes`` has kernels for and found
    faster, and each sub-step's propagator of one line (1D) or in factors (2D).

    Args:
        segment (Segment): What the solver offers.
        device (FusedAxisDevice): Whose passes, and arrays.
        medium (Any): An opened stepper's medium, to keep; None builds the segment's.

    Returns:
        tuple or None: ``(line kernels, column kernels or None, per sub-step
        ``_device_ops``, per sub-step dz, medium)``, the medium ``_medium``'s;
        None where the backend's own path steps the segment.
    """
    if not _eligible(segment, device):
        return None
    medium = _medium(segment, device) if medium is None else medium
    if medium is None:
        return None
    passes = device.passes(
        segment.field.shape, segment.transform_axes, potential=medium.V is not None
    )
    if passes is None:
        return None
    # Asked last: it may build the propagators.
    linear = segment.linear()
    ops = _device_ops(linear, segment.field.shape[-segment.transform_axes :], device)
    if ops is None:
        return None
    return (*passes, ops, tuple(sub.delta_z for sub in linear), medium)


def _eligible(segment: Segment, device: FusedAxisDevice) -> bool:
    """Whether the passes step a segment's kind.

    A local, undriven, one-component split-step segment (Lie, Strang or
    Yoshida, not RK4) of a complex64 device field, 1 or 2 transformed axes of
    lengths in ``LENGTHS``, and no potential or a real one that broadcasts to the field
    (``_map_over_batch``). A driven one takes the backend's own path, which adds its
    kicks between the steps; a coupled pair too, the passes having no cross terms.
    """
    A, axes = segment.field, segment.transform_axes
    return (
        segment.n_steps > 0
        and segment.drive is None
        and segment.coupling is None
        and segment.method is Method.SPLIT_STEP
        and segment.splitting in NONLINEAR_SHARES
        and segment.nl_response is None
        and 1 <= axes <= fa.GRID_AXES
        and device.holds(A)
        and A.dtype == np.complex64
        and A.ndim >= axes
        and all(length in fa.LENGTHS for length in A.shape[-axes:])
        and (
            segment.V_scaled is None
            or _map_over_batch(segment.V_scaled, A.shape, axes, device) is not None
        )
    )


def _medium(
    segment: Segment, device: FusedAxisDevice
) -> fa.KerrMedium | fa.GridKerrMedium | fa.ChiMedium | None:
    """Return the medium as line_pass takes it, or None.

    A chi(I) one as a ``ChiMedium``, one table or one per member, None for
    tables batched over other axes, as on Metal. Alpha, g and Isat all device
    arrays: a ``GridKerrMedium`` (``_grid_kerr_medium``). Else a
    ``KerrMedium`` whose constants are ``batching.member_rows``' host array, which
    the stepper uploads (``_device_medium``); None where those are None. V
    flat float32, spread over the batch where its lead is not the field's last
    leading axes (``_map_over_batch``).
    """
    V = segment.V_scaled
    A, axes = segment.field, segment.transform_axes
    spread = None if V is None else _map_over_batch(V, A.shape, axes, device)
    flat_V = None if spread is None else device.flat(spread, np.float32)
    chi = segment.chi
    if chi is not None:
        table, batch = chi[0], A.shape[: A.ndim - axes]
        per_member = table.ndim == 1 or table.shape[:-1] == batch
        if not per_member:
            return None
        return fa.ChiMedium(flat_V, *chi)
    else:
        params = (segment.alpha_half, segment.g, segment.Isat)
        held = [device.holds(p) for p in params]
        if all(held):
            return _grid_kerr_medium(flat_V, params, A.shape, axes, device)
        elif any(held):
            return None
        constants = batching.member_rows(params, A.shape, axes)
        if constants is None:
            return None
        rows = np.asarray(constants, np.float32).reshape(-1, fa.KERR_CONSTANTS)
        return fa.KerrMedium(flat_V, rows)


def _map_over_batch(m: Any, shape: tuple, axes: int, device: FusedAxisDevice) -> Any:
    """Return a medium map, or the potential, as the passes read it, or None.

    Itself where its lead is the field's last leading axes
    (``_on_last_axes``); else spread over the field's shape, which
    ``_grid_kerr_medium`` then copies at that size; None for a complex map or
    one that does not broadcast to it.

    Args:
        m (array): alpha, g, Isat or the potential.
        shape (tuple): The field's.
        axes (int): Its transform axes.
        device (FusedAxisDevice): Whose array ``m`` is.

    Returns:
        array or None: The map, or None.
    """
    if m.dtype.kind == "c":
        return None
    elif _on_last_axes(m, shape, axes):
        return m
    else:
        return device.spread(m, shape, axes)


def _grid_kerr_medium(
    V: Any, maps: tuple, shape: tuple, axes: int, device: FusedAxisDevice
) -> Any:
    """Return a medium on the grid as line_pass takes it, or None.

    None unless each map is the field's grid as a potential must be
    (``_on_last_axes``) or broadcasts to the field (``_map_over_batch``).

    Args:
        V (array or None): The flat float32 potential.
        maps (tuple): alpha, g and Isat, device arrays.
        shape (tuple): The field's.
        axes (int): Its transform axes.
        device (FusedAxisDevice): Whose arrays the maps are.

    Returns:
        fa.GridKerrMedium or None: The maps flat float32, or None.
    """
    spread = [_map_over_batch(m, shape, axes, device) for m in maps]
    if any(m is None for m in spread):
        return None
    flat = (device.flat(m, np.float32) for m in spread)
    return fa.GridKerrMedium(V, *flat)


def _device_ops(linear: tuple, lengths: tuple, device: FusedAxisDevice) -> tuple | None:
    """Return each sub-step's increment as the passes take it, or None.

    A line: its n values of (P - 1)/N. A grid: ``(rows, columns, W)`` of its
    ``(rows, columns, offsets)`` factors (``NLSE._separable_factors``), W the
    offsets times the rows' length, which line_pass's unnormalized column
    round trip leaves on the field. Each complex64 on the device, its 1/N
    folded in (``unnorm_ifft``); else None, as where a grid has no factors
    (the backend's own path then steps it on the whole grid).

    Args:
        linear (tuple of LinearStep): The segment's sub-steps.
        lengths (tuple of int): The transformed axes' lengths.
        device (FusedAxisDevice): Whose arrays the propagators must be.
    """
    if not all(sub.unnorm_ifft for sub in linear):
        return None
    if len(lengths) == 1:
        ops = tuple(
            _device_vector(sub.propagator, lengths[0], device) for sub in linear
        )
        return None if any(op is None for op in ops) else ops
    if any(sub.factors is None or len(sub.factors) != GRID_FACTORS for sub in linear):
        return None
    ny, nx = lengths
    ops = tuple(
        tuple(_device_vector(f, n, device) for f, n in zip(sub.factors, (ny, nx, nx)))
        for sub in linear
    )
    if any(f is None for op in ops for f in op):
        return None
    return tuple((r, c, offsets * np.float32(ny)) for r, c, offsets in ops)
