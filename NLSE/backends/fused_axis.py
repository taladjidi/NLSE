"""Segments stepped in the fused-axis passes, on the backends that have them.

CUPY and OpenCL open a segment here: what the passes serve, the medium and the
propagators as they take them (``kernels/fused_axis.py``), and the stepper
that runs them. What differs by device is ``FusedAxisDevice``'s.
"""

import abc
import functools
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..kernels import batching, fused_axis as fa, templating
from ..kernels.templating import RabiPlacement
from . import pass_tuning
from .backend import (
    NONLINEAR_SHARES,
    RUN_CACHE_SIZE,
    Backend,
    Coupling,
    Drive,
    Method,
    Segment,
    profile_extent,
)
from .steady_step import Scheme, StepKind

# What this module has warned about, each once a process, and the key of a
# failed fused-axis pass.
_WARNED: set = set()
FUSED_AXIS_FAILURE = "fused-axis failure"
# A grid's increment, (rows + offsets) columns: NLSE._separable_factors' three.
GRID_FACTORS = 3
# Share of a step's nonlinear part (dimensionless) that opens a merged Strang run.
HALF_STEP = 0.5
# The Rabi rotation takes omega / 2 (dimensionless).
HALF_OMEGA = 0.5
# A pair's constants, as nlse_coupled_element takes them, that no N changes.
VACUUM_PAIR = (0.0,) * 6 + (np.inf,) * fa.COMPONENTS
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
        out_of_memory (tuple of type): Those of ``errors`` a later run may not meet.
        label (str): What the tuner's messages call the device's API.
        tuning_path (Callable[[], Path]): The ``utils`` getter of its tuning cache.
        tiles (tuple of int): Columns a col_pass group may take, widest first.
        layouts (tuple): The ``(planes, pad_shift)`` of ``fa.PassShape`` to try.
    """

    library: str
    errors: tuple
    out_of_memory: tuple
    label: str
    tuning_path: Callable[[], Path]
    tiles: tuple
    layouts: tuple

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
    def concatenate(self, arrays: tuple) -> Any:
        """Return one-dimensional arrays end to end."""

    @abc.abstractmethod
    def identity(self) -> str:
        """Return what a measurement holds for: device, driver and library versions."""

    @abc.abstractmethod
    def fits(self, shape: fa.PassShape) -> bool:
        """Whether a group of the shape is within the device's limits."""

    @abc.abstractmethod
    def built(self, shape: fa.PassShape) -> fa.FusedAxisPasses:
        """Return a shape's passes, made once."""

    @abc.abstractmethod
    def seconds_of(
        self, step: Callable[[], Any], calls: int, *, warmup: int, looped: bool = True
    ) -> float:
        """Return the seconds the device takes to run a step a number of times.

        Launched as ``execute_loop`` launches it, or a call at a time where not
        ``looped``, after ``warmup`` untimed calls.
        """

    @abc.abstractmethod
    def library_step(
        self, field: Any, V: Any, P: Any, plan: Any, *, fused: bool
    ) -> Callable:
        """Return a field's Lie step as the solver takes it on the backend's path.

        In ``steady_step.TUNE_MEDIUM``, over ``TUNE_DZ``.

        Args:
            field (Any): Stepped in place.
            V (Any): The potential, of the field's shape, or None.
            P (Any): The increment, on the grid.
            plan (Any): The backend's, of the field.
            fused (bool): As ``library_fuses`` says.
        """

    def checked(self, step: Callable[[], Any], plan: Any) -> Callable[[], Any]:
        """Return a step of the backend's own path, raising where its plan failed."""
        return step

    def library_fuses(self, segment: Segment) -> bool:
        """Whether the backend's own path steps a segment as ``StepKind.fused`` says.

        False here: a backend with one kind of step races that one.
        """
        return False

    def passes(self, kind: StepKind) -> tuple | None:
        """Return a kind's ``(step, line, column, middle passes)``, or None.

        A line has no column passes, and a volume alone a middle pass: None there.

        None where the backend's own path stepped it faster, no pass fits, or
        another process is measuring still.

        Args:
            kind (StepKind): What is stepped.
        """
        best = pass_tuning.choice(kind, self)
        if best is None or best.line is None:
            return None
        else:
            shapes = (best.line, best.column, best.middle)
            return best.step, *(shape and self.built(shape) for shape in shapes)


def open_segment(device: FusedAxisDevice, segment: Segment) -> Any:
    """Open a segment in the fused-axis passes, where they serve it; else None.

    A 2D sub-step is a column pass then a line pass, or half of each of two passes of
    one axis (``OneAxisStepper``), a 3D one a pass of the first axis more
    (``VolumeStepper``), a 1D one a line pass, each from real space to real space,
    adding the sub-step's increment (``NLSE._steps_by_increment``).
    ``_fused_axis_args`` says what they serve.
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
        _line, _column, _middle, ops, *_ = args
        match ops[0]:
            case fa.AxisStep() if segment.coupling is not None:
                stepper = NonlocalPairStepper
            case fa.AxisStep(middle=None):
                stepper = AXIS_STEPPERS[_scheme(segment)]
            case fa.AxisStep():
                stepper = VolumeStepper
            case fa.PolaritonStep():
                stepper = PolaritonStepper
            case _ if segment.coupling is None:
                stepper = FusedAxisStepper
            case _:
                stepper = PairStepper
        return stepper(device, segment, args)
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
        self._line, self._column, self._middle, linear, lengths, medium = args
        self._medium = _device_medium(medium, device)
        self._out = device.empty(segment.field.shape)
        self._part = self._part_field(segment)
        self._open = False
        self._declined = False
        self._runs: dict = {}
        self._remember(segment, linear, lengths)
        self._linear = linear
        self.retarget(segment)

    def _part_field(self, segment: Segment) -> Any:
        """Return col_pass's output, which line_pass adds in: a grid's alone, else None."""
        grid = self._column is not None
        return self._device.empty(segment.field.shape) if grid else None

    def _remember(self, segment: Segment, linear: tuple, lengths: tuple) -> None:
        """Cache the sub-steps and lengths of the step size of ``segment``."""
        before, after = NONLINEAR_SHARES[segment.splitting]
        # The nonlinear step after each sub-step joined to the next one's (the
        # last to the next step's first).
        nexts = (*lengths[1:], lengths[0])
        joins = tuple(self._join(after * a, before * b) for a, b in zip(lengths, nexts))
        # merged Strang: N(dz/2) opens the run and N(-dz/2) closes it
        half = HALF_STEP * segment.delta_z if segment.merged else 0.0
        closing = (*joins[:-1], self._join(after * lengths[-1], -half))
        # one of the two is 0: a merged run's body is Lie
        opening = half + before * lengths[0]
        if self._column is None:
            linear = self._line_run(linear, joins, closing[-1], opening)
        self._keep(segment, (linear, joins, closing, opening))

    def _keep(self, segment: Segment, run: tuple) -> None:
        """Cache what ``retarget`` takes for the step size of ``segment``."""
        self._runs[(segment.delta_z, segment.merged)] = run
        while len(self._runs) > RUN_CACHE_SIZE:
            del self._runs[next(iter(self._runs))]

    def _join(self, a: float, b: float) -> Any:
        """Return N(a) then N(b) as line_pass takes it: N(a + b), the potential real."""
        return a + b

    def _line_run(
        self, linear: tuple, joins: tuple, closing: Any, opening: float
    ) -> fa.LineRun:
        """Return a line's step as ``line_steps`` repeats it.

        Args:
            linear (tuple): Each sub-step's increment.
            joins (tuple): ``_join`` after each sub-step.
            closing (Any): The last one's where a run closes.
            opening (float): The nonlinear length a run opens with.
        """
        rows = np.array([*joins, closing], np.float32)
        return fa.LineRun(
            self._device.concatenate(linear),
            len(linear),
            self._device.upload(rows),
            opening=opening,
        )

    def _opening_step(self, field: Any) -> None:
        """Take the nonlinear step a run opens with, from ``field`` into the output."""
        self._line.line_pass(
            self._device.readable(field),
            self._out,
            None,
            self._medium,
            pre_dz=self._opening_length,
        )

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
            by_axis = isinstance(self._linear[0], fa.AxisStep)
            args = _sub_steps(segment, self._device, by_axis=by_axis)
            # or this stepper's passes do not take the new step, only others would
            if args is None or type(args[0][0]) is not type(self._linear[0]):
                self._declined = True
                return
            else:
                self._remember(segment, *args)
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
        if self._column is None:
            self._run_lines(field, n_steps, opening, closing)
            return
        medium = self._medium
        if opening and self._opening_length != 0.0:
            self._opening_step(field)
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

    def _run_lines(
        self, field: Any, n_steps: int, opening: bool, closing: bool
    ) -> None:
        """Run ``n_steps`` steps of lines into this stepper's output, many a launch.

        The first launch reads ``field`` and opens the run, the last closes it.
        """
        out = self._out
        many = self._linear.steps_a_launch(out.size)
        whole, last = (n_steps - 1) // many, (n_steps - 1) % many + 1
        steps = functools.partial(
            self._line.line_steps, run=self._linear, medium=self._medium
        )
        source = self._device.readable(field)
        if whole:
            steps(source, out, steps=many, opens=opening)
            again = functools.partial(steps, out, out, steps=many)
            self._device.backend.execute_loop(again, whole - 1)
            source, opening = out, False
        steps(source, out, steps=last, opens=opening, closes=closing)


class OneAxisStepper(FusedAxisStepper):
    """A field on a grid stepped in passes of one axis each, in place in the output.

    The two increments of a linear sub-step commute, so a run of m of them is m + 1
    passes, ``N L | L N L | ... | L N``, along the lines and down the columns in turn:
    each ends a sub-step, takes the nonlinear step after it, and begins the next. A run
    ends on whole steps, in real space, so each opens again with half a sub-step.
    """

    def _part_field(self, segment: Segment) -> None:
        """Return None: no pass writes elsewhere than the output."""
        return None

    def _run(self, field: Any, n_steps: int, opening: bool, closing: bool) -> None:
        """Run the passes of ``n_steps`` steps into this stepper's output."""
        subs = len(self._linear)
        last = n_steps * subs
        src = self._device.readable(field) if opening else self._out
        self._pass(
            0, self._join(0.0, self._opening_length if opening else 0.0), src=src
        )
        # Two steps make as many passes along each axis: what a loop can replay.
        body = fa.PASS_AXES * subs
        rounds = (last - 1) // body
        self._device.backend.execute_loop(self._two_steps, rounds)
        for k in range(rounds * body + 1, last):
            self._pass(k, self._joins[(k - 1) % subs])
        ending = self._closing_lengths if closing else self._joins
        self._pass(last, ending[-1], ends=True)

    def _two_steps(self) -> None:
        """Take the passes of two steps of an open run, from its first sub-step on."""
        subs = len(self._linear)
        for k in range(1, fa.PASS_AXES * subs + 1):
            self._pass(k, self._joins[(k - 1) % subs])

    @property
    def _axis_medium(self) -> Any:
        """The medium as ``axis_pass`` takes it."""
        return self._medium

    def _pass(self, k: int, dz: Any, *, src: Any = None, ends: bool = False) -> None:
        """Take pass k of a run: the end of sub-step k - 1, N(dz), the start of k.

        Args:
            k (int): Its number, 0 opening the run.
            dz (float): The nonlinear step, ``_join``'s; 0 for none.
            src (array or None): What the first pass reads; None, the output.
            ends (bool): Whether the run ends here, on a real-space field.
        """
        column = k % fa.PASS_AXES
        before, after = self._ends_of(k, ends)
        (self._column if column else self._line).axis_pass(
            self._out if src is None else src,
            self._out,
            self._axis_medium,
            column=bool(column),
            before=before,
            dz=dz,
            after=after,
        )

    def _ends_of(self, k: int, ends: bool) -> tuple:
        """Return the increments pass k ends a sub-step with, and begins one with."""
        column, subs = k % fa.PASS_AXES, len(self._linear)
        before = None if k == 0 else self._linear[(k - 1) % subs][column]
        after = None if ends else self._linear[k % subs][column]
        return before, after


class VolumeStepper(OneAxisStepper):
    """``OneAxisStepper`` on a volume: a pass of the first axis inside each sub-step.

    The three increments commute, so the last two axes' passes are a grid's, each
    ending a sub-step, taking N and beginning the next, and the first axis's increment
    goes between the two alone: 2 m + 1 passes for m sub-steps. The first axis is the
    one between them because it is the fastest there, or within 2% of it, on an RTX
    3050 and an M3 Max (docs/optimization-log.md, "Volumes in passes of one axis").
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``FusedAxisStepper`` does."""
        super().__init__(device, segment, args)
        self._slabs = self._out.reshape(fa.slab_shape(self._out.shape))
        # Not the medium: its potential would take another build, and is not read.
        constants = np.zeros((1, fa.KERR_CONSTANTS), np.float32)
        self._bare = fa.KerrMedium(None, constants)

    def _pass(self, k: int, dz: Any, *, src: Any = None, ends: bool = False) -> None:
        """Take pass k of a run, ``OneAxisStepper``'s, then the first axis's."""
        super()._pass(k, dz, src=src, ends=ends)
        if not ends:
            self._middle.axis_pass(
                self._slabs,
                self._slabs,
                self._bare,
                column=True,
                after=self._linear[k % len(self._linear)].middle,
            )


class NonlocalStepper(OneAxisStepper):
    """``OneAxisStepper`` in a non-local medium, N(dz) by the smoothed intensity.

    Each N takes a pass of the other axis, and so three in all: the end of a sub-step
    and |A|^2 transformed along one axis, its smoothing along the other, then N and the
    start of the next sub-step along the first.
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``FusedAxisStepper`` does.

        Raises:
            ValueError: If the segment has no response in terms per axis.
        """
        axes = None if segment.nl_axes is None else segment.nl_axes()
        if axes is None:
            raise ValueError("a NonlocalStepper needs the response's axes")
        _line, column, *_, medium = args
        self._joins_merge = _uniform_decay(medium)
        super().__init__(device, segment, args)
        pair, shape = isinstance(medium, fa.PairMedium), segment.field.shape
        half, points = fa.smoothed_extent(shape, column.shape.tile, pair=pair)
        columns, lines = (device.flat(terms, np.float32) for terms in axes)
        S = device.empty((points,))
        self._smoothing = fa.Smoothing(S, half, lines, columns, pair)

    def _join(self, a: float, b: float) -> tuple:
        """Return N(a) then N(b) as the lengths of one N, or of the two.

        Two where the medium's saturable loss changes the intensity's profile: N(b)
        then reads another smoothed one than N(a) did.
        """
        lengths = (a + b,) if self._joins_merge else (a, b)
        return tuple(length for length in lengths if length)

    def _pass(self, k: int, dz: Any, *, src: Any = None, ends: bool = False) -> None:
        """Take pass k of a run, ``OneAxisStepper``'s, with each N of ``dz``."""
        if not dz:
            super()._pass(k, 0.0, src=src, ends=ends)
            return
        column = bool(k % fa.PASS_AXES)
        along, across = self._line, self._column
        if column:
            along, across = across, along
        out, smoothing = self._out, self._smoothing
        before, after = self._ends_of(k, ends)
        read = out if src is None else src
        self._intensity(along, read, column=column, before=before)
        if before is not None:
            read = out
        for n, join in enumerate(dz, start=1):
            last = n == len(dz)
            across.smooth_pass(out, smoothing, column=not column)
            self._nonlinear(
                along,
                read,
                join,
                column=column,
                after=after if last else None,
                again=not last,
            )
            read = out

    def _intensity(self, along: Any, read: Any, **ends: Any) -> None:
        """Launch the pass that ends a sub-step and transforms the intensity."""
        along.intensity_pass(read, self._out, self._smoothing, **ends)

    def _nonlinear(self, along: Any, read: Any, join: Any, **ends: Any) -> None:
        """Launch the pass of one N, ``join`` one of ``_join``'s."""
        along.nonlocal_pass(
            read, self._out, self._medium, self._smoothing, dz=join, **ends
        )


class Rk4Stepper(OneAxisStepper):
    """RK4 steps of a field on a grid, in passes of one axis each.

    Four a step, each ending a stage's slope with its axis's term of the linear
    operator and beginning the next stage's, and one more to begin a run.
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``FusedAxisStepper`` does."""
        super().__init__(device, segment, args)
        shape = segment.field.shape
        scratch = (device.empty(shape) for _ in fa.Rk4Fields._fields[1:])
        self._fields = fa.Rk4Fields(self._out, *scratch)

    def _remember(self, segment: Segment, linear: tuple, lengths: tuple) -> None:
        """Cache the operator and the step of ``segment``: RK4 does not split."""
        self._keep(segment, (linear, lengths, lengths, 0.0))

    def _run(self, field: Any, n_steps: int, opening: bool, closing: bool) -> None:
        """Run the passes of ``n_steps`` steps into this stepper's output."""
        if opening and field is not self._out:
            self._device.copy(field, self._out)
        self._stage(0)
        self._device.backend.execute_loop(self._step, n_steps - 1)
        self._step(ends=True)

    def _step(self, *, ends: bool = False) -> None:
        """Take the four passes of a step, ``ends`` for a run's last."""
        for stage in range(1, fa.RK4_STAGES + 1):
            self._stage(stage, last=ends and stage == fa.RK4_STAGES)

    def _stage(self, stage: int, *, last: bool = False) -> None:
        """End a stage, 0 for none, and begin the next unless it is the run's last."""
        column = stage % fa.PASS_AXES
        (self._column if column else self._line).rk4_pass(
            self._fields,
            self._medium,
            self._linear[0][column],
            column=bool(column),
            stage=stage,
            dz=self._joins[0],
            last=last,
        )


# The steppers of a field in passes of one axis each, by the step they take.
AXIS_STEPPERS: dict[Scheme, type[OneAxisStepper]] = {
    Scheme.LOCAL: OneAxisStepper,
    Scheme.NONLOCAL: NonlocalStepper,
    Scheme.RK4: Rk4Stepper,
}


def _steps_twice(segment: Segment, medium: Any, scheme: Scheme) -> bool:
    """Whether two steps meet in N(a) then N(b), as the steppers' ``_join`` has them.

    Where a Rabi rotation or a drive's kick stands between the two, or N(b) smooths an
    intensity whose profile N(a) changed; never in a Lie step, which has one N. The
    library's non-local step takes two for a whole batch where one member's loss and
    another's saturation meet (``NLSE._decays_uniformly``): it is timed with one there.
    """
    if scheme is Scheme.RK4 or not all(NONLINEAR_SHARES[segment.splitting]):
        return False
    parted = _turned(segment) or segment.drive is not None
    return parted or (scheme is Scheme.NONLOCAL and not _uniform_decay(medium))


def _turned(segment: Segment) -> bool:
    """Whether a segment's steps rotate a pair by its Rabi coupling."""
    return segment.coupling is not None and bool(np.any(segment.coupling.omega))


def _uniform_decay(medium: Any) -> bool:
    """Whether N(dz) scales a grid's intensity as a whole, so N(a) N(b) is N(a + b).

    ``NLSE._decays_uniformly`` asks the same of a whole run, coupled ones too, before
    its steps are chosen; here each member may have its own answer.

    Args:
        medium (KerrMedium, PairMedium or GridKerrMedium): Its constants on the host;
            maps on the device are not read, and taken not to.
    """
    if isinstance(medium, fa.GridKerrMedium):
        return False
    # one field's alpha first and Isat last; a pair's two of each
    fields = fa.COMPONENTS if isinstance(medium, fa.PairMedium) else 1
    alpha, Isat = medium.constants[:, :fields], medium.constants[:, -fields:]
    lossless = np.all(alpha == 0, axis=1)
    return bool(np.all(lossless | np.all(np.isinf(Isat), axis=1)))


def _half_rabi(segment: Segment, pair: Coupling) -> np.ndarray | None:
    """Return half the Rabi frequency, per pair and in float64; None for none."""
    if np.any(pair.omega):
        return HALF_OMEGA * np.asarray(_per_pair(segment, pair.omega))
    else:
        return None


def _rabi_turns(half_omega: np.ndarray, h: float, device: FusedAxisDevice) -> Any:
    """Return each pair's R(h) as a pass takes it, ``PairJoin.rotation``."""
    terms = templating.rabi_rotation_terms(half_omega * h)
    return device.upload(np.stack(terms, axis=-1).astype(np.float32))


class NonlocalPairStepper(NonlocalStepper):
    """``NonlocalStepper`` of a coupled pair, each N by both smoothed intensities.

    Two Strang steps meet in N(a) R(a + b) N(b), as ``PairStepper``'s do, R the Rabi
    rotation: the pass of N(a) takes R too, and N(b) smooths the rotated intensities.
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``NonlocalStepper`` does.

        Raises:
            ValueError: If the segment is not a coupled one.
        """
        pair = segment.coupling
        if pair is None:
            raise ValueError("a NonlocalPairStepper steps coupled segments only")
        self._half_omega = _half_rabi(segment, pair)
        self._turning = (*VACUUM_PAIR, HALF_OMEGA * pair.omega)
        super().__init__(device, segment, args)
        # Not the potential, as VolumeStepper's: a pass without N reads none.
        constants = np.zeros((1, fa.KERR_CONSTANTS), np.float32)
        self._bare = fa.KerrMedium(None, constants, self._medium.terms)

    @property
    def _axis_medium(self) -> fa.KerrMedium:
        """A medium of one field: ``axis_pass`` takes no N of a pair's."""
        return self._bare

    def _join(self, a: float, b: float) -> tuple:
        """Return N(a) R(a + b) N(b), a ``(length, rotation)`` for each N.

        N(0) R(b) N(b) opens a run alone, where ``_run`` takes its rotation.
        """
        if self._half_omega is None:
            return tuple((length, None) for length in super()._join(a, b))
        first = ()
        if a:
            first = ((a, _rabi_turns(self._half_omega, a + b, self._device)),)
        return (*first, (b, None)) if b else first

    def _run(self, field: Any, n_steps: int, opening: bool, closing: bool) -> None:
        """Run the passes of ``n_steps`` steps into this stepper's output."""
        if opening and self._opening_length and self._half_omega is not None:
            self._device.copy(field, self._out)
            self._device.backend.kernels.coupled_nonlinear_step(
                self._out,
                None,
                None,
                self._opening_length,
                self._turning,
                RabiPlacement.BEFORE,
                fa.GRID_AXES,
            )
            field = self._out
        super()._run(field, n_steps, opening, closing)

    def _intensity(self, along: Any, read: Any, **ends: Any) -> None:
        """Launch the pass that ends a sub-step and transforms both intensities."""
        along.pair_intensity_pass(read, self._out, self._smoothing, **ends)

    def _nonlinear(self, along: Any, read: Any, join: tuple, **ends: Any) -> None:
        """Launch the pass of one N and its rotation, ``join`` one of ``_join``'s."""
        dz, rotation = join
        along.pair_nonlocal_pass(
            read,
            self._out,
            self._medium,
            self._smoothing,
            dz=dz,
            rotation=rotation,
            **ends,
        )


class PairStepper(FusedAxisStepper):
    """A coupled pair's segment in the passes: its opening step and its joins.

    A Strang step is R N L N R (the kernels' ``split_step_coupled_fused``), R the
    Rabi rotation over the half step, so two steps meet in N(a) R(a + b) N(b).
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``FusedAxisStepper`` does.

        Raises:
            ValueError: If the segment is not a coupled one.
        """
        pair = segment.coupling
        if pair is None:
            raise ValueError("a PairStepper steps coupled segments only")
        self._axes = segment.transform_axes
        self._potentials = (segment.V_scaled, pair.V_scaled)
        self._half_omega = _half_rabi(segment, pair)
        # as the kernels' split_step_coupled_fused takes them
        self._physics = (
            *_pair_constants(segment, pair),
            None if self._half_omega is None else HALF_OMEGA * pair.omega,
        )
        super().__init__(device, segment, args)

    def _join(self, a: float, b: float) -> fa.PairJoin:
        """Return N(a) R(a + b) N(b), one N where nothing comes between the two."""
        if self._half_omega is not None:
            return fa.PairJoin(a, self._rotation(a + b), b)
        else:
            return fa.PairJoin(a + b, None, 0.0)

    def _line_run(
        self, linear: tuple, joins: tuple, closing: Any, opening: float
    ) -> fa.LineRun:
        """Return a line's step as ``line_steps`` repeats it, R N its opening."""
        first = fa.PairJoin(0.0, self._rotation(opening), opening)
        rows = (*joins, closing, first)
        lengths = np.array([(row.dz, row.dz2) for row in rows], np.float32)
        rotations, members = None, 1
        if self._half_omega is not None:
            flat = tuple(row.rotation.reshape(-1) for row in rows)
            rotations = self._device.concatenate(flat)
            members = self._half_omega.size
        return fa.LineRun(
            self._device.concatenate(linear),
            len(linear),
            self._device.upload(lengths),
            rotations,
            members=members,
        )

    def _rotation(self, h: float) -> Any:
        """Return R(h) as a line pass takes it, None for no Rabi coupling."""
        if self._half_omega is None:
            return None
        else:
            return _rabi_turns(self._half_omega, h, self._device)

    def _opening_step(self, field: Any) -> None:
        """Take R N, a Strang step's opening, into the output."""
        self._device.copy(field, self._out)
        rotates = self._half_omega is not None
        self._device.backend.kernels.coupled_nonlinear_step(
            self._out,
            *self._potentials,
            self._opening_length,
            self._physics,
            RabiPlacement.BEFORE if rotates else RabiPlacement.NONE,
            self._axes,
        )


class PolaritonStepper(PairStepper):
    """An exciton-photon pair's segment (DDGPE's) in the passes, its drive in the joins.

    The exciton's propagator is flat, a product, so only the cavity is transformed:
    ``_part`` holds it transformed along its lines from a run's opening to its end,
    and a sub-step is polariton_col on it, then polariton_pass. A driven step ends on
    its kick K, between its last rotation and the next step's first: N(a) R(a) K R(b)
    N(b).
    """

    def __init__(self, device: FusedAxisDevice, segment: Segment, args: tuple) -> None:
        """Open the segment, as ``PairStepper`` does."""
        self._drive = segment.drive
        self._profiles: dict = {}
        super().__init__(device, segment, args)

    def _part_field(self, segment: Segment) -> Any:
        """Return the cavity's transform along its lines, unset."""
        return self._device.empty(_component_shape(segment))

    def _join(self, a: float, b: float) -> fa.PairJoin:
        """Return N(a) R(a), then R(b) N(b), room for a kick between them if driven."""
        if self._drive is None:
            return super()._join(a, b)
        else:
            after = self._rotation(b) if b else None
            return fa.PairJoin(a, self._rotation(a), b, after)

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, as ``FusedAxisStepper``."""
        super().retarget(segment)
        self._drive = segment.drive
        if not self._declined:
            b = self._opening_length
            rotation = self._rotation(b) if b else None
            self._opening_join = fa.PairJoin(0.0, None, b, rotation)

    def _kick(self, drive: Drive, rates: Any) -> fa.Kick:
        """Return a row of the drive's rates as polariton_pass adds it.

        A profile is uploaded at its first rate that is not 0, once a segment.
        """
        used = [t for t, rate in enumerate(rates) if rate != 0]
        for t in used:
            if t not in self._profiles:
                self._profiles[t] = _flat_profile(
                    drive.profiles[t], self._part.shape, self._device
                )
        profiles = tuple(
            self._profiles[t] if t in used else None for t in range(len(rates))
        )
        return fa.Kick(profiles, tuple(rates))

    def _run(self, field: Any, n_steps: int, opening: bool, closing: bool) -> None:
        """Run the passes of ``n_steps`` steps into this stepper's output."""
        drive = self._drive
        # the run's first step, among the drive's rows
        first = 0 if drive is None else len(drive.kicks) - self._left
        if opening:
            self._line.polariton_pass(
                self._device.readable(field),
                self._out,
                self._part,
                self._linear[0],
                self._medium,
                self._opening_join,
                fa.Kick() if drive is None else self._kick(drive, drive.opening[first]),
                opens=True,
            )
        steady = n_steps - 1 if closing else n_steps
        if drive is None:
            self._device.backend.execute_loop(
                functools.partial(self._step, self._joins, fa.Kick()), steady
            )
        else:
            # A replayed graph holds its arguments, and each step has its own rates.
            for row in drive.kicks[first : first + steady]:
                self._step(self._joins, self._kick(drive, row))
        if closing:
            end = first + n_steps
            last = fa.Kick() if drive is None else self._last_kick(drive, end)
            self._step(self._closing_lengths, last)

    def _last_kick(self, drive: Drive, end: int) -> fa.Kick:
        """Return the kick of a run closed before step ``end``: without that step's half.

        Args:
            drive (Drive): The segment's.
            end (int): The first step the run leaves; past the last, none.
        """
        row = drive.kicks[end - 1]
        half = 0 if end == len(drive.kicks) else drive.opening[end]
        return self._kick(drive, row - half)

    def _step(self, joins: tuple, kick: fa.Kick) -> None:
        """Take one step in the output and the cavity's transform, in place.

        Args:
            joins (tuple): The ``PairJoin`` after each linear sub-step.
            kick (fa.Kick): The drive's, in the last one.
        """
        kicks = (*[fa.Kick()] * (len(joins) - 1), kick)
        for op, join, added in zip(self._linear, joins, kicks, strict=True):
            self._column.polariton_col(self._part, op)
            self._line.polariton_pass(
                self._out, self._out, self._part, op, self._medium, join, added
            )


def _flat_profile(profile: Any, shape: tuple, device: FusedAxisDevice) -> Any:
    """Return a drive's spatial profile as polariton_pass reads it, on the device.

    Args:
        profile (array_like): Of the grid's shape, or broadcasting to ``shape``.
        shape (tuple): The cavity's, ``(*batch, ny, nx)``.
        device (FusedAxisDevice): Whose passes read it.

    Returns:
        array: Flat complex64: the grid's, or every member's.

    Raises:
        ValueError: If the profile does not broadcast to ``shape``.
    """
    held = device.holds(profile)
    own = profile if held else np.asarray(profile, np.complex64)
    batch, grid = shape[: -fa.GRID_AXES], shape[-fa.GRID_AXES :]
    extent = profile_extent(own.shape, batch, grid)
    own = own.reshape(own.shape[-len(extent) :])
    if held:
        spread = device.spread(own, extent, fa.GRID_AXES)
        if spread is not None:
            return device.flat(spread, np.complex64)
        # OpenCL spreads whole grids alone: a row or a column, small, by the host
        own = device.backend.to_numpy(own)
    spread = np.broadcast_to(own, extent)
    return device.upload(np.ascontiguousarray(spread, np.complex64).reshape(-1))


def _device_medium(medium: Any, device: FusedAxisDevice) -> Any:
    """Return the medium as a line pass takes it: a sweep's or pair's constants uploaded."""
    sweep = isinstance(medium, fa.KerrMedium) and len(medium.constants) > 1
    if sweep or isinstance(medium, fa.PairMedium):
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
        m (Any): alpha, g, Isat, the scaled potential or a propagator.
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
        len(np.shape(m)) >= axes
        and tuple(np.shape(m)[-axes:]) == shape[-axes:]
        and tuple(lead) == batch[len(batch) - len(lead) :]
    )


def _fused_axis_step(line, column, field, part, linear, joins, medium) -> None:
    """Run one step's passes on a grid's real-space field in place.

    Each sub-step adds its increment, then takes its nonlinear step from
    ``joins``. The increment (P - 1)/N is ``(rows + offsets) columns``
    (``_device_ops``): col_pass takes the rows down the columns into ``part``,
    and line_pass adds FFT(part) to W FFT(field) along the lines, W the
    offsets times the rows' length, before the columns factor.

    Args:
        line (FusedAxisPasses): The last axis's kernels.
        column (FusedAxisPasses): The first axis's.
        field (array): In real space.
        part (array): col_pass's output, of field's shape.
        linear (tuple): Per sub-step, its ``(rows, columns, W)``.
        joins (tuple): The nonlinear step after each sub-step, a float, or a
            coupled pair's ``PairJoin``.
        medium (Any): The medium as line_pass takes it, or a ``PairMedium``,
            whose lines pair_pass steps two by two.
    """
    for (rows, P, W), dz in zip(linear, joins, strict=True):
        column.col_pass(field, part, rows)
        if isinstance(medium, fa.PairMedium):
            line.pair_pass(field, field, P, medium, dz, part=part, W=W)
        else:
            line.line_pass(field, field, P, medium, part=part, W=W, dz=dz)


def _fused_axis_args(segment: Segment, device: FusedAxisDevice) -> tuple | None:
    """Return what open_segment launches for a segment it serves, or None.

    Served: what ``_eligible`` takes, in a chi(I) medium or with alpha, n2 and
    Isat shared by the batch, one per member of it, or all three on the grid
    (``_medium``), a shape ``FusedAxisDevice.passes`` has kernels for and found
    faster, and each sub-step's propagator of one line (1D), in factors (2D) or an
    increment per axis (2D and 3D).

    Args:
        segment (Segment): What the solver offers.
        device (FusedAxisDevice): Whose passes, and arrays.

    Returns:
        tuple or None: ``(line, column, middle kernels, *_sub_steps, medium)``, the
        kernels ``FusedAxisDevice.passes``', the medium ``_medium``'s; None where the
        backend's own path steps the segment.
    """
    medium = _medium(segment, device) if _eligible(segment, device) else None
    if medium is None:
        return None
    stepped, scheme = _stepped(segment), _scheme(segment)
    if segment.drive is not None and stepped is not fa.Stepped.POLARITON:
        return None  # the others add no drive
    local, volume = scheme is Scheme.LOCAL, segment.transform_axes == fa.VOLUME_AXES
    # a local pair's axis_pass is not written: pair_pass steps it, after col_pass
    in_axes = stepped is fa.Stepped.FIELD or (stepped is fa.Stepped.PAIR and not local)
    by_axis = None
    if in_axes and segment.transform_axes >= fa.GRID_AXES:
        by_axis = _sub_steps(segment, device, by_axis=True)
    if by_axis is None and (volume or not local):
        return None  # only passes of one axis each take the others
    kind = StepKind(
        segment.field.shape,
        segment.transform_axes,
        potential=medium.V is not None,
        stepped=stepped,
        fused=local and device.library_fuses(segment),
        scheme=scheme,
        per_axis=by_axis is not None,
        twice=_steps_twice(segment, medium, scheme),
        turned=_turned(segment),
    )
    served = device.passes(kind)
    if served is None:
        return None
    step, *passes = served
    # The grid's asked last: it may build the propagators.
    if step is pass_tuning.Step.AXES:
        subs = by_axis
    else:
        subs = _sub_steps(segment, device, by_axis=False)
    return None if subs is None else (*passes, *subs, medium)


def _sub_steps(
    segment: Segment, device: FusedAxisDevice, *, by_axis: bool
) -> tuple | None:
    """Return a segment's linear sub-steps as its passes take them, and their dz.

    Args:
        segment (Segment): The steps.
        device (FusedAxisDevice): Whose arrays the increments must be.
        by_axis (bool): Whether each pass is one axis's (``_axis_ops``).

    Returns:
        tuple or None: ``(one operation a sub-step, one dz a sub-step)``, or None
            where the passes do not take one.
    """
    linear, shape = segment.linear(), segment.field.shape
    stepped = _stepped(segment)
    if by_axis:
        ops = _axis_ops(linear, shape, segment.transform_axes, device)
    elif stepped is fa.Stepped.POLARITON:
        ops = _polariton_ops(linear, shape, device)
    else:
        grid = shape[-segment.transform_axes :]
        ops = _device_ops(linear, grid, device, stepped=stepped)
    return None if ops is None else (ops, tuple(sub.delta_z for sub in linear))


def _scheme(segment: Segment) -> Scheme:
    """Return which step a segment repeats."""
    if segment.method is Method.RK4:
        return Scheme.RK4
    elif segment.nl_response is not None:
        return Scheme.NONLOCAL
    else:
        return Scheme.LOCAL


def _stepped(segment: Segment) -> fa.Stepped:
    """Return what the passes step in a segment.

    A coupled pair's sub-steps say whether they are DDGPE's: an exciton flat over
    the grid, a cavity not in factors (``LinearStep.factors``).
    """
    if segment.coupling is None:
        return fa.Stepped.FIELD
    factors = segment.linear()[0].factors
    flat = factors is not None and factors[-1] is None
    return fa.Stepped.POLARITON if flat else fa.Stepped.PAIR


def _eligible(segment: Segment, device: FusedAxisDevice) -> bool:
    """Whether the passes step a segment's kind.

    A split-step segment (Lie, Strang or Yoshida), or an RK4 one ``Rk4Stepper``
    takes, of a complex64 device field, 1 or 2 transformed axes of lengths in
    ``LENGTHS`` or 3 in ``VOLUME_LENGTHS``, in a local medium or one
    ``_smooths_by_axis`` takes; or a coupled Kerr pair of the same, split, which alone
    may be driven where local.
    """
    A, axes = segment.field, segment.transform_axes
    lengths = fa.VOLUME_LENGTHS if axes == fa.VOLUME_AXES else fa.LENGTHS
    return (
        segment.n_steps > 0
        and (segment.drive is None or segment.coupling is not None)
        and (segment.coupling is None or _is_kerr_pair(segment))
        and _scheme_served(segment)
        and (segment.nl_response is None or _smooths_by_axis(segment))
        and 1 <= axes <= fa.VOLUME_AXES
        and device.holds(A)
        and A.dtype == np.complex64
        and A.ndim >= axes
        and all(length in lengths for length in A.shape[-axes:])
    )


def _scheme_served(segment: Segment) -> bool:
    """Whether the passes take a segment's integration scheme.

    RK4 for one field of Kerr media, local, on a grid: on a volume a stage's slope
    would take three passes, none of them written.
    """
    if segment.method is Method.RK4:
        return (
            segment.coupling is None
            and segment.chi is None
            and segment.nl_response is None
            and segment.transform_axes == fa.GRID_AXES
        )
    else:
        return segment.splitting in NONLINEAR_SHARES


def _smooths_by_axis(segment: Segment) -> bool:
    """Whether ``NonlocalStepper`` or ``NonlocalPairStepper`` steps a segment's medium.

    Kerr media on a grid, undriven, the response in terms per axis
    (``Segment.nl_axes``). Not on a volume, whose response smooths two of its three
    axes: ``smooth_pass`` takes the two last ones, no other pair. DDGPE's pairs have no
    increment per axis (``_axis_ops``).
    """
    return (
        segment.drive is None
        and segment.chi is None
        and segment.transform_axes == fa.GRID_AXES
        and segment.nl_axes is not None
        and segment.nl_axes() is not None
    )


def _is_kerr_pair(segment: Segment) -> bool:
    """Whether a coupled segment is a Kerr one over (*batch, 2, *grid)."""
    shape, axes = segment.field.shape, segment.transform_axes
    return (
        segment.chi is None and len(shape) > axes and shape[-axes - 1] == fa.COMPONENTS
    )


def _component_shape(segment: Segment) -> tuple:
    """Return the field's shape, a coupled one's without its component axis."""
    shape, grid = segment.field.shape, -segment.transform_axes
    return shape if segment.coupling is None else (*shape[: grid - 1], *shape[grid:])


def _medium(
    segment: Segment, device: FusedAxisDevice
) -> fa.KerrMedium | fa.GridKerrMedium | fa.ChiMedium | fa.PairMedium | None:
    """Return the medium as line_pass takes it, or None.

    A chi(I) one as a ``ChiMedium``, one table or one per member, None for
    tables batched over other axes, as on Metal. Alpha, g and Isat all device
    arrays: a ``GridKerrMedium`` (``_grid_kerr_medium``). Else a
    ``KerrMedium`` whose constants are ``batching.member_rows``' host array, which
    the stepper uploads (``_device_medium``); None where those are None. V
    flat float32, spread over the batch where its lead is not the field's last
    leading axes (``_map_over_batch``), None for a potential that is complex or
    does not broadcast to the field. A coupled pair's: ``_pair_medium``.
    """
    if segment.coupling is not None:
        return _pair_medium(segment, segment.coupling, device)
    V = segment.V_scaled
    A, axes = segment.field, segment.transform_axes
    spread = None if V is None else _map_over_batch(V, A.shape, axes, device)
    if V is not None and spread is None:
        return None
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
        terms = fa.medium_terms(rows[:, 0], rows[:, 2])
        return fa.KerrMedium(flat_V, rows, terms)


def _pair_constants(segment: Segment, pair: Coupling) -> tuple:
    """Return a coupled segment's constants, in ``nlse_coupled_element``'s order."""
    return (
        segment.alpha_half,
        pair.alpha_half,
        segment.g,
        pair.g12,
        pair.g21,
        pair.g,
        segment.Isat,
        pair.Isat,
    )


def _per_pair(segment: Segment, value: Any) -> Any:
    """Return a constant's value for each pair of a coupled segment, in order."""
    shape = _component_shape(segment)
    return batching.member_values(value, shape, len(shape) - segment.transform_axes)


def _pair_medium(
    segment: Segment, pair: Coupling, device: FusedAxisDevice
) -> fa.PairMedium | None:
    """Return a coupled pair's medium as pair_pass takes it, or None.

    None where a constant or the Rabi frequency is not a number per pair, or a
    potential is one ``_map_over_batch`` refuses. The constants stay on the host
    until the stepper uploads them (``_device_medium``).
    """
    shape, axes = _component_shape(segment), segment.transform_axes
    constants = _pair_constants(segment, pair)
    if batching.member_rows((*constants, pair.omega), shape, axes) is None:
        return None
    given = (segment.V_scaled, pair.V_scaled)
    maps = [
        None if V is None else _map_over_batch(V, shape, axes, device) for V in given
    ]
    if any(m is None and V is not None for m, V in zip(maps, given)):
        return None
    flat = (None if m is None else device.flat(m, np.float32) for m in maps)
    rows = np.stack([_per_pair(segment, c) for c in constants], axis=-1)
    rows = rows.astype(np.float32)
    # alpha of each component first, Isat of each last (_pair_constants)
    terms = fa.medium_terms(rows[:, : fa.COMPONENTS], rows[:, -fa.COMPONENTS :])
    return fa.PairMedium(*flat, rows, terms)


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


def _polariton_ops(
    linear: tuple, shape: tuple, device: FusedAxisDevice
) -> tuple | None:
    """Return each sub-step as the polariton passes take it, or None.

    Args:
        linear (tuple of LinearStep): The segment's, their exciton flat.
        shape (tuple): The field's, ``(*batch, 2, ny, nx)``.
        device (FusedAxisDevice): Whose arrays the propagators must be.

    Returns:
        tuple or None: A ``PolaritonStep`` each; None where a propagator is not the
            solver's complex64 one carrying 1/N, shared or one per member.
    """
    pair_axes = 1 + fa.GRID_AXES
    ops = []
    for sub in linear:
        P, ((flat,), _) = sub.propagator, sub.factors
        if (
            not sub.unnorm_ifft
            or not device.holds(P)
            or P.dtype != np.complex64
            or not _on_last_axes(P, shape, pair_axes)
            or flat.size * math.prod(shape[-pair_axes:]) != P.size
        ):
            return None
        turns = device.upload(flat.astype(np.complex64))
        ops.append(fa.PolaritonStep(turns, device.flat(P, np.complex64)))
    return tuple(ops)


def _axis_ops(
    linear: tuple, shape: tuple, axes: int, device: FusedAxisDevice
) -> tuple[fa.AxisStep, ...] | None:
    """Return each sub-step as ``OneAxisStepper`` takes it, or None.

    None where a sub-step has no increment per axis (``LinearStep.increments``), or
    grids other than one, or one per grid of the field's last leading axes; on a
    volume other than one: a column pass there counts its planes, not its volumes.

    Args:
        linear (tuple of LinearStep): The segment's sub-steps.
        shape (tuple): The field's.
        axes (int): Its transformed axes, 2 or 3.
        device (FusedAxisDevice): Whose arrays the increments must be.
    """
    ops = []
    for sub in linear:
        built = None if sub.increments is None else sub.increments()
        if built is None or not _on_last_axes(sub.linear, shape, axes):
            return None
        *middle, columns, lines = (device.flat(p, np.complex64) for p in built)
        if middle and lines.size != shape[-1]:
            return None
        ops.append(fa.AxisStep(lines, columns, *middle))
    return tuple(ops)


def _device_ops(
    linear: tuple, lengths: tuple, device: FusedAxisDevice, *, stepped: fa.Stepped
) -> tuple | None:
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
        stepped (fa.Stepped): What the passes step; a pair's second component has
            its values after the first's in every array.
    """
    pair = stepped is fa.Stepped.PAIR
    components = fa.COMPONENTS if pair else 1
    if not all(sub.unnorm_ifft for sub in linear):
        return None
    if len(lengths) == 1:
        n = components * lengths[0]
        ops = tuple(_device_vector(sub.propagator, n, device) for sub in linear)
        return None if any(op is None for op in ops) else ops
    factors = [sub.factors for sub in linear]
    if pair and None not in factors:
        # each axis's factor of the two components, end to end
        factors = [tuple(map(device.concatenate, zip(*both))) for both in factors]
    if any(f is None or len(f) != GRID_FACTORS for f in factors):
        return None
    ny, nx = lengths
    sizes = tuple(components * n for n in (ny, nx, nx))
    ops = tuple(
        tuple(_device_vector(f, n, device) for f, n in zip(sub, sizes))
        for sub in factors
    )
    if any(f is None for op in ops for f in op):
        return None
    return tuple((r, c, offsets * np.float32(ny)) for r, c, offsets in ops)
