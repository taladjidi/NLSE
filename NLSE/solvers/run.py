"""A run's stepping: the steps it takes, where they run, and how far it has gone.

`StepFactory` builds a run's steps, `HostStepper` takes them in Python where no
backend segment does, and `Propagation` drives them to the end of a run,
calling the callbacks between steps.
"""

import numbers
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from .. import progress
from ..backends.backend import HALF_KICK, Method, Segment, Splitting

if TYPE_CHECKING:
    from .nlse import NLSE

# Runs a called-back field may chain unevaluated on a lazy backend (MLX). Measured
# 1, 4, 16 at 256² to 2048²: docs/optimization-log.md, "A callback run's memory".
LAZY_RUNS = 16


def _add_compensated(total: float, lost: float, term: float) -> tuple[float, float]:
    """Add a term to a running sum, keeping the round-off the sum drops.

    Neumaier's sum: ``total + lost`` stays within an ulp of the exact sum
    however many terms went in, where a plain sum drifts with their number.

    Args:
        total (float): The plain running sum.
        lost (float): The round-off it has dropped so far.
        term (float): The term to add.

    Returns:
        tuple of (float, float): The new running sum and the new round-off.
    """
    new = total + term
    if abs(total) >= abs(term):
        lost += (total - new) + term
    else:
        lost += (term - new) + total
    return new, lost


def _with_arguments(
    callback: Callable | list | tuple, callback_args: tuple | list
) -> list[tuple[Callable, tuple | list]]:
    """Pair each of a run's callbacks with its own extra arguments.

    Args:
        callback (callable, list or tuple of callable): The run's callbacks.
        callback_args (tuple or list of tuples): The arguments of the one, or a
            tuple for each; empty for none.

    Returns:
        list of (callable, tuple or list): The callbacks in their order, each
        with the caller's own sequence, so a change to it during the run shows.

    Raises:
        ValueError: If callback is not callables, or a non-empty callback_args
            does not match a list of them in length.
    """
    if callable(callback):
        return [(callback, callback_args)]
    elif isinstance(callback, (list, tuple)) and all(map(callable, callback)):
        # Left at its default, the arguments are none for every callback,
        # as for a single one; a list given must match in length.
        per_callback = callback_args if callback_args else [()] * len(callback)
        return list(zip(callback, per_callback, strict=True))
    else:
        raise ValueError("callbacks should be a callable or a list of callables")


def _steps_ahead(
    callbacks: list[tuple[Callable, tuple | list]], solver: "NLSE", z: float, i: int
) -> int | None:
    """Return the fewest whole steps a run's callbacks let it take from z unseen.

    A callback says how many through an optional
    ``steps_ahead(solver, z, i, *args)`` attribute: the whole steps from z to
    the next one after which it acts, the steps before that leaving it nothing
    to do; None for every step. A callback without the attribute acts after
    every step.

    Args:
        callbacks (list of (callable, tuple or list)): The run's callbacks, each with
            its arguments.
        solver (NLSE): The solver, as the callbacks get it.
        z (float): Where the next step starts, signed like the step.
        i (int): The next step's number.

    Returns:
        int or None: The fewest steps any callback asks for, None where one
        needs every step.

    Raises:
        ValueError: If a steps_ahead returns neither None nor a whole number
            of at least 1.
    """
    asked = []
    for one, args in callbacks:
        ahead = getattr(one, "steps_ahead", None)
        steps = None if ahead is None else ahead(solver, z, i, *args)
        if steps is None:
            return None
        elif not isinstance(steps, numbers.Integral) or steps < 1:
            raise ValueError(
                f"steps_ahead must return None or a whole number >= 1, not {steps!r}"
            )
        else:
            asked.append(int(steps))
    return min(asked)


@dataclass(frozen=True)
class StepFactory:
    """Builds a run's host steps: one step of a size on the field ``state`` holds.

    A step reads the solver's propagator and plans when taken, not when built:
    a cut step swaps its own propagator in for its one call.

    Attributes:
        solver (NLSE): The solver whose steps these are.
        method (Method): Integration method.
        splitting (Splitting): Splitting the caller asked for, a step's default.
        state (list): One-element list holding the field, updated in place: a
            functional backend's (MLX) steps return new arrays.
        A_sq (Any): Intensity buffer the nonlinear steps use.
        V (Any): Potential.
    """

    solver: "NLSE"
    method: Method
    splitting: Splitting
    state: list
    A_sq: Any
    V: Any

    def __call__(
        self, dz: float, body_precision: Splitting | None = None
    ) -> Callable[[], None]:
        """Return one step of dz.

        Rebuilt when an adaptive callback changes the step, so the step and
        the propagator it was built from cannot come apart.

        Args:
            dz (float): The step.
            body_precision (Splitting or None): The splitting the loop body
                runs, which is not always the one the caller asked for: a
                merged Strang run takes Lie steps between two half steps of
                its own. None: ``splitting``.

        Returns:
            callable: The step, taking no argument.
        """
        body = self.splitting if body_precision is None else body_precision
        if self.method is Method.RK4:
            return partial(self._rk4_step, dz)
        elif body is Splitting.YOSHIDA:
            # Built here rather than per step: the three sub-steps have fixed
            # lengths once dz is known, and the step is rebuilt when dz changes.
            dtype = self.solver._field_dtype(self.state[0])
            return partial(
                self._yoshida_step, dz, self.solver._yoshida_propagators(dtype, dz)
            )
        else:
            return partial(self._split_step, dz, body)

    def _rk4_step(self, dz: float) -> None:
        """Take one RK4 step of dz."""
        solver = self.solver
        # The array, built when first read: split_step_RK4 is public.
        self.state[0] = solver.split_step_RK4(
            self.state[0], self.V, solver._linear.grid, solver.plans, dz
        )

    def _yoshida_step(self, dz: float, sub: Any) -> None:
        """Take one Yoshida step of dz on its three sub-steps' propagators."""
        solver = self.solver
        handed = [solver._handed_to("split_step_yoshida", step) for step in sub]
        self.state[0] = solver.split_step_yoshida(
            self.state[0], self.A_sq, self.V, handed, solver.plans, dz
        )

    def _split_step(self, dz: float, body: Splitting) -> None:
        """Take one split step of dz, as body splits it."""
        solver = self.solver
        linear = solver._handed_to("_split_step", solver._linear)
        self.state[0] = solver._split_step(
            self.state[0], self.A_sq, self.V, linear, solver.plans, dz, body
        )


class HostStepper:
    """The ``Stepper`` of a segment no backend opened: the solver's own steps.

    A run is its steps through the backend's ``loop``, kept from run to run
    until one opens, where they may be (no drive, and a local medium or a
    backend that loops non-local steps), else a step at a time, a drive's kick
    after each: a run's opening adds the first step's opening half kick, and a
    run closed before the segment's end takes back the next step's. A merged
    Strang segment's steps are Lie bodies, bracketed by the half steps a run's
    opening and closing take.

    Args:
        steps (StepFactory): The run's steps, its field and intensity buffer.
        segment (Segment): The steps; its n_steps, delta_z, splitting (the
            body's), merged and drive are read.
    """

    def __init__(self, steps: StepFactory, segment: Segment) -> None:
        self._steps = steps
        backend = steps.solver._backend
        self._looped = steps.solver.nl_length == 0 or backend.takes_nonlocal_segments
        self.retarget(segment)

    def advance(self, field: Any, n_steps: int, *, opening: bool, closing: bool) -> Any:
        """Run the segment's next n_steps whole steps on field, as ``Stepper.advance``.

        Args:
            field (Any): The segment's field, or the last run's output.
            n_steps (int): Whole steps, from 1 to the steps left.
            opening (bool): Whether this run takes a merged segment's first half step.
            closing (bool): Whether it takes its last.

        Returns:
            Any: The field after the run.

        Raises:
            ValueError: If n_steps is below 1 or past the steps left.
        """
        left = self._n_steps - self._done
        state = self._steps.state
        if not 1 <= n_steps <= left:
            raise ValueError(f"a run of {n_steps} steps with {left} left")
        else:
            state[0] = field
        solver, merged, delta_z = self._steps.solver, self._merged, self._delta_z
        drive = self._drive
        if opening:
            if drive is not None:
                state[0] = drive.open(state[0], self._done)
            state[0] = solver._open_strang_bracket(
                merged, state[0], self._steps.A_sq, delta_z
            )
        if drive is None and self._looped:
            # A run that opens follows callbacks, which may change what a step reads.
            if opening or self._loop is None:
                self._loop = solver._backend.loop(self._step)
            self._loop.run(n_steps)
        else:
            for k in range(self._done, self._done + n_steps):
                self._step()
                if drive is not None:
                    state[0] = drive.add(state[0], drive.kicks[k])
        if closing:
            state[0] = solver._close_strang_bracket(
                merged, state[0], self._steps.A_sq, delta_z
            )
            if drive is not None:
                state[0] = drive.close(state[0], self._done + n_steps)
        self._done += n_steps
        return state[0]

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, as ``Stepper.retarget``.

        The step is rebuilt; the solver's propagator cache makes a step size
        seen before free.

        Args:
            segment (Segment): The opened one, another delta_z, n_steps and drive.
        """
        self._step = self._steps(segment.delta_z, segment.splitting)
        self._loop = None
        self._delta_z, self._merged = segment.delta_z, segment.merged
        self._drive = segment.drive
        self._n_steps, self._done = segment.n_steps, 0


def trial_steps(steps: StepFactory, delta_z: float, n_steps: int) -> Any:
    """Return the field of steps after n_steps whole steps of delta_z, undriven.

    On the segment the backend opens, else on a ``HostStepper``, as a run's own
    steps; the solver's propagator in force is delta_z's (``NLSE._stepping_by``).
    Strang halves stay unmerged, as in the run with callbacks a trial is taken from.

    Args:
        steps (StepFactory): The trial's steps, on a copy of the run's field.
        delta_z (float): The step, signed.
        n_steps (int): How many, at least 1.

    Returns:
        Any: The field after the last, left where the backend keeps it.
    """
    solver, field = steps.solver, steps.state[0]
    segment = replace(solver._segment(steps, False, n_steps, delta_z, 0.0), drive=None)
    stepper = solver._stepper(steps, segment)
    stepped = stepper.advance(field, n_steps, opening=True, closing=True)
    if stepped is None:  # refused when issued, so nothing ran
        host = HostStepper(steps, segment)
        return host.advance(field, n_steps, opening=True, closing=True)
    else:
        return stepped


class Propagation:
    """One ``out_field`` run, its segments stepped a run of whole steps at a time.

    Each segment -- to L where the run leaves the medium, then on to z -- is
    opened on the backend where it takes it, else on a ``HostStepper``, and
    advanced a run at a time: about the backend's ``run_seconds`` of steps
    without callbacks, so Ctrl-C stops a run between two; with them, as many
    as every callback's ``steps_ahead`` lets the run take unseen (``_steps_ahead``),
    within the same pace, and one step where one has none or the solver has an
    excitation. A segment the step does not divide ends on a cut step, so the
    medium acts over L exactly and the run stops at z. A run waits for the
    device, to be timed, only where the pacer sized it (``_pace``); a run the
    callbacks size is issued without a wait, so a lazy backend (MLX) keeps its
    queue.

    A callback may return a new step to use from here on: the stepper is
    retargeted to it, so the propagator matches the step. The callbacks are
    shown the step just taken, cut or whole, the position and the step
    number as a run a step at a time would show them after the run's last.

    Args:
        steps (StepFactory): The run's steps: its solver, method, splitting,
            field, intensity buffer and potential.
        callback (callable, list of callable, or None):
            Called after every step as ``callback(solver, A, z, i, *args)``.
        callback_args (tuple or list of tuples):
            Extra arguments for the callback, or one tuple per callback.
    """

    def __init__(
        self,
        steps: StepFactory,
        callback: Callable | list | None,
        callback_args: tuple | list,
    ) -> None:
        solver = steps.solver
        self._steps = steps
        self._callbacks = (
            [] if callback is None else _with_arguments(callback, callback_args)
        )
        # The solver's excitation, () for none: called on each half of a step.
        self._excitation: tuple = solver._excitation or ()
        self._dtype = solver._field_dtype(steps.state[0])
        # RK4 does not split, and a callback is shown whole Strang steps.
        self._merged = (
            not self._callbacks
            and steps.method is not Method.RK4
            and solver._merges_strang_halves(steps.splitting)
        )
        # A run's own, from FIRST_RUN_STEPS: the first chance to stop comes two
        # steps in, whatever the last run timed.
        self._pacer = progress.Pacer(solver._backend.run_seconds)
        # The position is a compensated sum: a plain one drifts past
        # STEP_ROUNDOFF within 1e4 steps and the run then takes a sliver more.
        self._z_sum = self._z_lost = 0.0
        self._calls = 0  # the steps called back: the next callback's i
        # media, couplings and propagators set, as the run last saw them
        self._media_set = steps.solver._media_set
        self._delta_z = 0.0  # the step in force

    def propagate(self, z: float, delta_z: float) -> None:
        """Step the field over z, from a step of delta_z.

        Args:
            z (float): Total propagation distance.
            delta_z (float): Initial step, negative for a backward run.
        """
        solver = self._steps.solver
        solver._current_delta_z = solver._step_in_force = delta_z
        solver._run_distance = z
        self._delta_z = delta_z
        start = 0.0
        for n, end in enumerate(solver._medium_ends(z)):
            if n > 0:
                solver._leave_medium(self._dtype)
            origin, n_steps, remainder = self._step_whole(start, end)
            if remainder:
                self._step_cut(origin + n_steps * abs(self._delta_z), remainder)
            start = end

    def _step_whole(self, origin: float, end: float) -> tuple[float, int, float]:
        """Take a segment's whole steps, from origin towards end, a run at a time.

        Args:
            origin (float): Where the segment starts.
            end (float): Where it ends.

        Returns:
            tuple of (float, int, float): Where the last count of whole steps
            started (a new step or a refused run restarts it there), the
            steps it counted, and the distance they leave, signed like the step.
        """
        steps, state = self._steps, self._steps.state
        n_steps, remainder = steps.solver._whole_steps(end - origin, self._delta_z)
        stepper = steps.solver._stepper(steps, self._segment(n_steps, origin))
        excited = bool(self._excitation)
        called_back = bool(self._callbacks) or excited
        done, runs, opened, kicked = 0, 0, False, False
        while done < n_steps:
            most = self._run_most(n_steps - done)
            k = 1 if most is None else self._pacer.next(most)
            began = time.perf_counter()
            if excited and not kicked:  # a refused run took no step: kicked once
                self._excite(HALF_KICK * self._delta_z)
                kicked = True
            field = stepper.advance(
                state[0],
                k,
                opening=called_back or not opened,
                closing=called_back or done + k == n_steps,
            )
            if field is None:
                # Refused when issued, so nothing ran: the rest on the host.
                origin += done * abs(self._delta_z)
                n_steps, done = n_steps - done, 0
                stepper = HostStepper(steps, self._segment(n_steps, origin))
                continue
            else:
                state[0] = field
            done += k
            runs, opened, kicked = runs + 1, True, False
            self._move_steps(k, called_back=called_back)
            self._pace(k, most, began)
            self._start_lazy_field(runs, state[0])
            if called_back and self._end_run(k):
                origin, n_steps, remainder, stepper = self._retarget(stepper, end)
                done = 0
        return origin, n_steps, remainder

    def _start_lazy_field(self, runs: int, field: Any) -> None:
        """Start a called-back field's evaluation every LAZY_RUNS runs.

        Nothing else evaluates it when the callback does not read it, and a lazy
        backend (MLX) would chain every run's output to the end.

        Args:
            runs (int): The runs taken so far.
            field (Any): The field after the last of them.
        """
        if runs % LAZY_RUNS == 0 and (self._callbacks or self._excitation):
            self._steps.solver._backend.start_evaluation(field)

    def _pace(self, k: int, most: int | None, began: float) -> None:
        """Time a run of k steps for the pacer, where the pacer sized it.

        A run without callbacks is always timed. One with callbacks is timed
        only where the pacer cut it short of what the callbacks let it take:
        a run their steps_ahead sizes needs no wait, so a lazy backend (MLX)
        keeps its queue, and a steps_ahead of 1 costs what a callback without
        one does.

        Args:
            k (int): The run's steps.
            most (int or None): The most it could take, as ``_run_most``.
            began (float): ``time.perf_counter()`` as it was issued.
        """
        if most is None or (self._callbacks and k == most):
            return
        else:
            self._steps.solver._backend.synchronize(self._steps.state[0])
            self._pacer.record(k, time.perf_counter() - began)

    def _end_run(self, k: int) -> bool:
        """Call back after a run of k steps, as after its last taken alone.

        Args:
            k (int): The run's steps.

        Returns:
            bool: Whether a callback set a new step or a new medium.
        """
        self._calls += k - 1  # the steps the callbacks let pass unseen
        return self._end_step(self._delta_z)

    def _run_most(self, left: int) -> int | None:
        """Return the most steps the next run may take, the pacer's aside.

        Args:
            left (int): The segment's steps left.

        Returns:
            int or None: At most left; None for one step, unpaced: an
            excitation, or a callback, needs every step.
        """
        if self._excitation:
            return None  # called on each half of every step
        elif not self._callbacks:
            return left
        else:
            at = self._z_sum + self._z_lost
            ahead = _steps_ahead(self._callbacks, self._steps.solver, at, self._calls)
            return None if ahead is None else min(ahead, left)

    def _move_steps(self, k: int, *, called_back: bool) -> None:
        """Add a run of k steps to the position.

        Args:
            k (int): The run's steps.
            called_back (bool): Whether callbacks see the position: it is then
                summed a step at a time, as a run of one step a call sums it.
        """
        if called_back:
            for _ in range(k):
                self._move(self._delta_z)
        else:
            self._move(k * self._delta_z)

    def _retarget(self, stepper: Any, end: float) -> tuple[float, int, float, Any]:
        """Count the whole steps to end afresh, and retarget to them.

        A new medium reopens the segment: a stepper holds the one it opened on.

        Args:
            stepper (Stepper): The segment's.
            end (float): Where the segment ends.

        Returns:
            tuple of (float, int, float, Stepper): Where the count starts, the
            whole steps, the distance they leave (signed like the step), and the
            stepper that takes them.
        """
        solver = self._steps.solver
        origin = abs(self._z_sum + self._z_lost)
        n_steps, remainder = solver._whole_steps(end - origin, self._delta_z)
        if not n_steps:
            # The cut step reads the solver's medium itself; seen here, this
            # set_medium does not reopen the next segment's stepper.
            self._media_set = solver._media_set
            return origin, n_steps, remainder, stepper
        elif self._media_set != solver._media_set:
            self._media_set = solver._media_set
            segment = self._segment(n_steps, origin)
            return origin, n_steps, remainder, solver._stepper(self._steps, segment)
        else:
            stepper.retarget(self._segment(n_steps, origin))
            return origin, n_steps, remainder, stepper

    def _step_cut(self, at: float, remainder: float) -> None:
        """Take the cut step that ends a segment the step does not divide.

        Args:
            at (float): Where it starts, which samples the drive.
            remainder (float): Its length, signed like the step.
        """
        steps, state = self._steps, self._steps.state
        excited = bool(self._excitation)
        tail = steps.solver._segment_drive(at, 1, remainder)
        if tail is not None:
            state[0] = tail.open(state[0], 0)
        elif excited:
            self._excite(HALF_KICK * remainder, remainder)
        steps.solver._take_partial_step(steps, remainder, steps.method, self._dtype)
        if tail is not None:
            state[0] = tail.add(state[0], tail.kicks[0])
        self._move(remainder)
        if excited or self._callbacks:
            self._end_step(remainder)

    def _end_step(self, taken: float) -> bool:
        """End a step taken alone: its excitation's closing half, then the callbacks.

        Args:
            taken (float): The step just taken, cut or whole.

        Returns:
            bool: Whether a callback set a new step or a new medium.
        """
        if self._excitation:
            self._excite(0.0, taken)
        if not self._callbacks:
            self._calls += 1
            return False
        else:
            return self._call_back(taken)

    def _excite(self, ahead: float, step: float | None = None) -> None:
        """Add a half step's drive through the solver's excitation, in place.

        The excitation adds what falls over the ``_current_delta_z`` ending at
        the time it is given, so each half of a step is one call.

        Args:
            ahead (float): Where the half step ends, from the position now:
                half the step before it, 0 after it.
            step (float, optional): The step, signed; the one in force if None.
        """
        solver = self._steps.solver
        excitation, args = self._excitation
        half = HALF_KICK * (self._delta_z if step is None else step)
        in_force = solver._current_delta_z
        solver._current_delta_z = half
        try:
            at = self._z_sum + self._z_lost + ahead
            excitation(solver, self._steps.state[0], at, self._calls, *args)
            solver._bring_to_host(solver._CALLBACK_PARAMETERS)
        finally:
            solver._current_delta_z = in_force

    def _call_back(self, taken: float) -> bool:
        """Run the callbacks after a step, and adopt the step one asked for.

        Args:
            taken (float): The step just taken, cut or whole.

        Returns:
            bool: Whether a callback set a new step or a new medium.
        """
        solver = self._steps.solver
        # The callbacks see the step just taken, cut or whole: DDGPE's pump
        # and noise integrate over it.
        solver._current_delta_z = taken
        requested = self._ask_callbacks()
        solver._bring_to_host(solver._CALLBACK_PARAMETERS)
        self._calls += 1
        if requested is not None and abs(requested) != abs(self._delta_z):
            self._delta_z = solver._adopt_step(
                requested, self._steps.method, self._dtype
            )
            return True
        else:
            solver._current_delta_z = self._delta_z
            return self._media_set != solver._media_set

    def _ask_callbacks(self) -> float | None:
        """Call every callback, each with its arguments, on the field now.

        Returns:
            float or None: The last step a callback asked for by returning it;
            None where none did, which all but the adaptive ones never do.
        """
        solver, field = self._steps.solver, self._steps.state[0]
        z = self._z_sum + self._z_lost
        requested = None
        for callback, args in self._callbacks:
            got = callback(solver, field, z, self._calls, *args)
            if got is not None:
                requested = got
        return requested

    def _move(self, step: float) -> None:
        """Add step to the position."""
        self._z_sum, self._z_lost = _add_compensated(self._z_sum, self._z_lost, step)

    def _segment(self, n_steps: int, origin: float) -> Segment:
        """Return the segment of n_steps steps in force from origin, on the field now."""
        return self._steps.solver._segment(
            self._steps, self._merged, n_steps, self._delta_z, origin
        )
