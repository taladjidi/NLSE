"""Steady steps of a field's shape, as ``pass_tuning`` times them.

``SteadyStep`` holds the field, and takes its step on the backend's own path; the
classes after it take it in the passes, each as its stepper in ``fused_axis`` does.
"""

import dataclasses
import enum
import functools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..kernels import fused_axis as fa
from ..kernels.templating import Rk4StageMode, rabi_rotation_terms
from .backend import Splitting

if TYPE_CHECKING:
    from .fused_axis import FusedAxisDevice

# What the timed passes apply: the cost does not depend on the values. A run
# with a potential is timed with one of the field's shape, each line its own.
TUNE_DZ = 1.0  # m
TUNE_MEDIUM = (0.0, 1.0, 1.0)  # (alpha, g, Isat)
TUNE_PAIR = (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # as fa.PAIR_CONSTANTS
TUNE_HALF_OMEGA = 1.0  # rad/m, of a pair's Rabi rotation
# The RK4 stage each axis's shape is timed in: the two add to the slopes' sum, where
# the first sets it and the last spends it.
LINE_STAGE, COLUMN_STAGE = 2, 3
LINE_JOINS = 2  # of a timed launch of lines: a step's one, then the closing one


class Scheme(enum.Enum):
    """The step a run repeats; the values go in a tuner's cache key and messages."""

    LOCAL = ""  # a split step
    NONLOCAL = " non-local"  # a split step by the smoothed intensity
    RK4 = " RK4"


@dataclasses.dataclass(frozen=True)
class StepKind:
    """What a step is measured for.

    Attributes:
        shape (tuple): The field's, its last ``axes`` transformed.
        axes (int): Transformed axes, 1 to 3.
        potential (bool): Whether the run applies a potential.
        stepped (fa.Stepped): What the passes step.
        fused (bool): Whether the backend's own path would take the nonlinear step
            inside its transform, where it has the two (``library_fuses``).
        scheme (Scheme): The step repeated.
        per_axis (bool): Whether passes of one axis each may take it: one field on a
            grid or a volume, or a non-local pair on a grid, its linear step known as
            an increment per axis.
        twice (bool): Whether two steps meet in N(a) then N(b), and not in one
            N(a + b): the fastest shape may differ.
        turned (bool): Whether a Rabi rotation follows a pair's N, the first of
            two where taken ``twice``.
    """

    shape: tuple
    axes: int
    potential: bool = False
    stepped: fa.Stepped = fa.Stepped.FIELD
    fused: bool = False
    scheme: Scheme = Scheme.LOCAL
    per_axis: bool = False
    twice: bool = False
    turned: bool = False

    @property
    def component(self) -> tuple:
        """The field's shape, a pair's without its component axis."""
        if self.stepped is fa.Stepped.FIELD:
            return self.shape
        else:
            return (*self.shape[: -self.axes - 1], *self.shape[-self.axes :])


class Body(NamedTuple):
    """What a run repeats.

    Attributes:
        launch (Callable): Takes the steps.
        steps (int): How many.
        looped (bool): Whether the backend's ``execute_loop`` repeats it, rather than
            the solver a step at a time.
    """

    launch: Callable[[], Any]
    steps: int = 1
    looped: bool = True


class SteadyStep:
    """A step without loss or drive, on a field of zeros.

    Attributes:
        device (FusedAxisDevice): Whose passes, and backend's own path.
        kind (StepKind): What it is a step of.
        field (array): The field, stepped in place.
        V (array or None): The potential, of the field's shape, or of a pair's
            component's, the same one for the two.
        medium (fa.KerrMedium or fa.PairMedium): ``TUNE_MEDIUM``, or ``TUNE_PAIR``.
    """

    def __init__(self, device: "FusedAxisDevice", kind: StepKind) -> None:
        """Allocate the field and its medium.

        Args:
            device (FusedAxisDevice): Whose passes, and backend's own path.
            kind (StepKind): What to step.
        """
        self.device, self.kind = device, kind
        self._tables: dict[int, Any] = {}
        self.field = self.zeros(kind.shape)
        self.V = None
        if kind.potential:
            self.V = self.real_zeros(kind.component)
        flat = None if self.V is None else self.V.reshape(-1)
        if kind.stepped is fa.Stepped.FIELD:
            self.medium = fa.KerrMedium(flat, np.array([TUNE_MEDIUM], np.float32))
        else:
            rows = device.upload(np.array([TUNE_PAIR] * self.pairs, np.float32))
            self.medium = fa.PairMedium(flat, flat, rows)

    @property
    def pairs(self) -> int:
        """Coupled pairs in the field."""
        return math.prod(self.kind.component[: -self.kind.axes])

    @functools.cached_property
    def turns(self) -> Any:
        """Each pair's Rabi rotation, as ``fa.PairJoin`` takes it."""
        turn = rabi_rotation_terms(TUNE_HALF_OMEGA * TUNE_DZ)
        return self.device.upload(np.array([turn] * self.pairs, np.float32))

    @property
    def line_steps(self) -> int:
        """Whole steps a launch of the line pass takes: many where lines are all."""
        if self.kind.axes > 1:
            return 1
        else:
            return fa.LineRun(None, 1, None).steps_a_launch(self.field.size)

    def zeros(self, shape: tuple) -> Any:
        """Return a complex64 array of zeros."""
        return self.device.backend.allocate_field(shape, np.complex64)

    def real_zeros(self, shape: tuple) -> Any:
        """Return a float32 array of zeros."""
        return self.device.backend.allocate_real_field(shape, np.float32)

    def factors(self, points: int) -> Any:
        """Return an axis's factors, zeros: one table a length, kept.

        The shapes raced read the same one: a CUDA line's time can move by 15 % with the
        address of its table alone.

        Args:
            points (int): The axis's length, times the lines a pass steps together.
        """
        if points not in self._tables:
            self._tables[points] = self.zeros((points,))
        return self._tables[points]

    def increment(self) -> Any:
        """Return an increment on the grid, a pair's of its two components."""
        lead = () if self.kind.stepped is fa.Stepped.FIELD else (fa.COMPONENTS,)
        return self.zeros((*lead, *self.kind.shape[-self.kind.axes :]))

    @functools.cached_property
    def rk4_fields(self) -> fa.Rk4Fields:
        """The field and an RK4 step's scratch, the passes' or the backend's own."""
        scratch = (self.zeros(self.kind.shape) for _ in fa.Rk4Fields._fields[1:])
        return fa.Rk4Fields(self.field, *scratch)

    def plans(self) -> list:
        """Return the backend's plans of the field."""
        axes = tuple(range(-self.kind.axes, 0))
        return self.device.backend.build_fft(self.field.shape, axes, self.field.dtype)

    def on_library(self, plan: Any) -> Body:
        """Return the step on the backend's own path, as the solver takes it.

        Args:
            plan (Any): The first of ``plans``.
        """
        looped = True
        match self.kind.scheme:
            case Scheme.LOCAL if self.kind.stepped is fa.Stepped.FIELD:
                fused = self.kind.fused
                step = self.device.library_step(
                    self.field, self.V, self.increment(), plan, fused=fused
                )
            case Scheme.LOCAL:
                step = self._pair_on_library(plan)
            case Scheme.NONLOCAL:
                step = self._nonlocal_on_library(plan)
                looped = self.device.backend.takes_nonlocal_segments
            case Scheme.RK4:
                step = self._rk4_on_library(plan)
        return Body(self.device.checked(step, plan), looped=looped)

    def _pair_on_library(self, plan: Any) -> Callable[[], Any]:
        """Return a coupled pair's step: Lie's, or Strang's where N is taken twice."""
        return functools.partial(
            self.device.backend.kernels.split_step_coupled_fused,
            self.field,
            self.increment(),
            self.V,
            self.V,
            TUNE_DZ,
            *TUNE_PAIR,
            Splitting.STRANG if self.kind.twice else Splitting.LIE,
            plan,
            omega=TUNE_HALF_OMEGA if self.kind.turned else None,
            unnorm_ifft=True,
        )

    def _nonlocal_on_library(self, plan: Any) -> Callable[[], None]:
        """Return a step by the smoothed intensity, the solver's ``_split_step``.

        A Lie step, or a Strang one that takes its N ``twice``.
        """
        kernels, field = self.device.backend.kernels, self.field
        A_sq = self.real_zeros(field.shape)
        alpha, g, Isat = TUNE_MEDIUM
        if self.kind.stepped is fa.Stepped.PAIR:
            nonlinear = functools.partial(self._interact_pair, A_sq)
        elif self.V is None:
            nonlinear = functools.partial(
                kernels.nl_prop_without_V, field, A_sq, TUNE_DZ, alpha, g, Isat
            )
        else:
            nonlinear = functools.partial(
                kernels.nl_prop, field, A_sq, TUNE_DZ, alpha, self.V, g, Isat
            )
        linear = functools.partial(
            kernels.linear_increment_step,
            field,
            self.increment(),
            plan,
            unnorm_ifft=True,
        )
        smooth = functools.partial(
            _smooth, kernels, field, A_sq, self.increment(), plan
        )
        first = (smooth, nonlinear) if self.kind.twice else ()
        if self.kind.turned:
            # as CNLSE._split_step: R of its own before the first N, in the last one
            first = (self._turn_pair, *first) if first else ()
            nonlinear = functools.partial(nonlinear, turned=True)
        return functools.partial(in_turn, *first, linear, smooth, nonlinear)

    def _turn_pair(self) -> None:
        """Rotate a pair by its Rabi coupling, as ``CNLSE._rabi_rotation`` does."""
        backend, axes = self.device.backend, self.kind.axes
        pair = (backend.take_component(self.field, c, axes) for c in (0, 1))
        turned = backend.kernels.rabi_coupling(*pair, TUNE_DZ, TUNE_HALF_OMEGA)
        for c, component in enumerate(turned):
            backend.put_component(self.field, c, axes, component)

    def _interact_pair(self, A_sq: Any, *, turned: bool = False) -> None:
        """Take a pair's N by its smoothed intensities, ``CNLSE._interacted_components``'s.

        Args:
            A_sq (Any): The two, of the field's shape.
            turned (bool): Whether the Rabi rotation follows, before the two are put back.
        """
        backend, axes = self.device.backend, self.kind.axes
        alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 = TUNE_PAIR
        A1, A2 = (backend.take_component(self.field, c, axes) for c in (0, 1))
        sq1, sq2 = (backend.take_component(A_sq, c, axes) for c in (0, 1))
        first, second = (g11, g12, Isat1, Isat2), (g22, g21, Isat2, Isat1)
        if self.V is None:
            step = backend.kernels.nl_prop_without_V_c
            A1 = step(A1, sq1, sq2, TUNE_DZ, alpha1, *first, alpha2)
            A2 = step(A2, sq2, sq1, TUNE_DZ, alpha2, *second, alpha1)
        else:
            step = backend.kernels.nl_prop_c
            A1 = step(A1, sq1, sq2, TUNE_DZ, alpha1, self.V, *first, alpha2)
            A2 = step(A2, sq2, sq1, TUNE_DZ, alpha2, self.V, *second, alpha1)
        if turned:
            A1, A2 = backend.kernels.rabi_coupling(A1, A2, TUNE_DZ, TUNE_HALF_OMEGA)
        backend.put_component(self.field, 0, axes, A1)
        backend.put_component(self.field, 1, axes, A2)

    def _rk4_on_library(self, plan: Any) -> Callable[[], None]:
        """Return an RK4 step, ``NLSE._split_step_RK4_fused``'s."""
        field, stage, total, slope = self.rk4_fields
        operator = self.increment()
        stages = (
            (field, stage, Rk4StageMode.SET),
            (stage, stage, Rk4StageMode.ADD),
            (stage, stage, Rk4StageMode.ADD),
            (stage, field, Rk4StageMode.SPEND),
        )
        launches = (
            functools.partial(
                self.device.backend.kernels.rk4_stage_fused,
                read,
                slope,
                self.V,
                operator,
                plan,
                total,
                written,
                field,
                *TUNE_MEDIUM,
                1.0,
                TUNE_DZ,
                mode,
                unnorm_ifft=True,
            )
            for read, written, mode in stages
        )
        return functools.partial(in_turn, *launches)


class FusedPasses:
    """The step in a line pass, after a column pass on a grid: ``FusedAxisStepper``'s."""

    def __init__(self, steady: SteadyStep) -> None:
        """Allocate what the passes read beside the field.

        Args:
            steady (SteadyStep): The step.
        """
        self._steady, kind = steady, steady.kind
        self._part = None
        polariton = kind.stepped is fa.Stepped.POLARITON
        if kind.axes == fa.GRID_AXES:
            self._part = steady.zeros(kind.component if polariton else kind.shape)
        if polariton:
            turns = steady.device.upload(np.zeros(1, np.complex64))
            self._linear = fa.PolaritonStep(turns, steady.increment().reshape(-1))

    def _factors(self, n: int) -> Any:
        """Return an increment's factor of an axis of length n, per component."""
        return self._steady.factors(n * self._steady.kind.stepped.lines)

    def _line_run(self, n: int) -> fa.LineRun:
        """Return the step on lines of length n: its joins, then the closing one's."""
        steady = self._steady
        if steady.kind.stepped is fa.Stepped.PAIR:
            join = self._join
            joins = [(join.dz, join.dz2)] * LINE_JOINS
        else:
            joins = [TUNE_DZ] * LINE_JOINS
        table = steady.device.upload(np.array(joins, np.float32))
        run = fa.LineRun(self._factors(n), 1, table)
        if steady.kind.turned:
            turns = steady.device.concatenate((steady.turns.reshape(-1),) * LINE_JOINS)
            run = run._replace(rotations=turns, members=steady.pairs)
        return run

    @property
    def _join(self) -> fa.PairJoin:
        """What a pair's line pass applies: N, R where ``turned``, N where ``twice``.

        Without a driven polariton's kick, nor the second rotation after it.
        """
        steady = self._steady
        turns = steady.turns if steady.kind.turned else None
        return fa.PairJoin(TUNE_DZ, turns, TUNE_DZ if steady.kind.twice else 0.0)

    def line(self, line: Any) -> Callable[[], None]:
        """Return the launch of the line pass.

        Args:
            line (fa.FusedAxisPasses): The last axis's passes.
        """
        field, part, medium = self._steady.field, self._part, self._steady.medium
        if part is None:
            run = self._line_run(line.n)
            steps = self._steady.line_steps
            return functools.partial(line.line_steps, field, field, run, medium, steps)
        match self._steady.kind.stepped:
            case fa.Stepped.FIELD:
                P = self._factors(line.n)
                return functools.partial(
                    line.line_pass,
                    field,
                    field,
                    P,
                    medium,
                    part=part,
                    W=P,
                    dz=TUNE_DZ,
                )
            case fa.Stepped.PAIR:
                P = self._factors(line.n)
                return functools.partial(
                    line.pair_pass,
                    field,
                    field,
                    P,
                    medium,
                    self._join,
                    part=part,
                    W=P,
                )
            case fa.Stepped.POLARITON:
                return functools.partial(
                    line.polariton_pass,
                    field,
                    field,
                    part,
                    self._linear,
                    medium,
                    self._join,
                    fa.Kick(),
                )

    def column(self, column: Any) -> Callable[[], None]:
        """Return the launch of a grid's column pass.

        Args:
            column (fa.FusedAxisPasses): The first axis's passes.
        """
        if self._steady.kind.stepped is fa.Stepped.POLARITON:
            return functools.partial(column.polariton_col, self._part, self._linear)
        else:
            rows = self._factors(column.n)
            return functools.partial(
                column.col_pass, self._steady.field, self._part, rows
            )

    def body(self, line: Any, column: Any = None) -> Body:
        """Return the step.

        Args:
            line (fa.FusedAxisPasses): The last axis's passes.
            column (fa.FusedAxisPasses or None): The first axis's, None for a line.
        """
        if column is None:
            return Body(self.line(line), steps=self._steady.line_steps)
        else:
            step = functools.partial(in_turn, self.column(column), self.line(line))
            return Body(step)


class AxisPasses:
    """The split step in passes of one axis each, in place: ``OneAxisStepper``'s.

    A run of m steps takes m + 1 passes, the axes in turn, so its body is two steps: a
    pass along each.
    """

    def __init__(self, steady: SteadyStep) -> None:
        """Allocate what the passes read beside the field.

        Args:
            steady (SteadyStep): The step, of one field on a grid.
        """
        self._steady = steady

    def line(self, line: Any) -> Callable[[], None]:
        """Return the launch a step takes along the last axis.

        Args:
            line (fa.FusedAxisPasses): Its passes.
        """
        return self._along(line, column=False)

    def column(self, column: Any) -> Callable[[], None]:
        """Return the launch a step takes along the first axis.

        Args:
            column (fa.FusedAxisPasses): Its passes.
        """
        return self._along(column, column=True)

    def _along(self, passes: Any, *, column: bool) -> Callable[[], None]:
        """Return the launch of a step along an axis: the first where ``column``."""
        steady, P = self._steady, self._steady.factors(passes.n)
        return functools.partial(
            passes.axis_pass,
            steady.field,
            steady.field,
            steady.medium,
            column=column,
            before=P,
            dz=TUNE_DZ,
            after=P,
        )

    def body(self, *passes: Any) -> Body:
        """Return two steps, one along each axis.

        Args:
            *passes (fa.FusedAxisPasses): Each axis's, the last axis's first.
        """
        line, column = passes
        both = functools.partial(in_turn, self.column(column), self.line(line))
        return Body(both, steps=fa.PASS_AXES)


class VolumePasses(AxisPasses):
    """The split step of a volume: ``VolumeStepper``'s, two passes a step."""

    def __init__(self, steady: SteadyStep) -> None:
        """Take the field as the middle pass reads it."""
        super().__init__(steady)
        self._slabs = steady.field.reshape(fa.slab_shape(steady.kind.shape))
        self._bare = steady.medium._replace(V=None)

    def middle(self, middle: Any) -> Callable[[], None]:
        """Return the launch a step takes along the first axis, its increment alone.

        Args:
            middle (fa.FusedAxisPasses): Its passes.
        """
        slabs, P = self._slabs, self._steady.factors(middle.n)
        return functools.partial(
            middle.axis_pass, slabs, slabs, self._bare, column=True, after=P
        )

    def body(self, *passes: Any) -> Body:
        """Return two steps, the first axis's pass before each of the other two's.

        Args:
            *passes (fa.FusedAxisPasses): Each axis's, the last axis's first.
        """
        line, column, middle = passes
        between = self.middle(middle)
        launches = (between, self.column(column), between, self.line(line))
        return Body(functools.partial(in_turn, *launches), steps=fa.PASS_AXES)


class NonlocalPasses(AxisPasses):
    """The split step by the smoothed intensity: ``NonlocalStepper``'s, or a pair's.

    An axis's launch is its three kernels, one of them the other axis's step's: a pass
    costs the same in any order. Five where N is taken ``twice``: the first then
    transforms the intensities it leaves, and they are smoothed again.
    """

    def __init__(self, steady: SteadyStep) -> None:
        """Allocate the response and the smoothed intensity's room."""
        super().__init__(steady)
        shape, tile = steady.kind.shape, max(steady.device.tiles)
        *_, ny, nx = shape
        self._pair = steady.kind.stepped is fa.Stepped.PAIR
        half, points = fa.smoothed_extent(shape, tile, pair=self._pair)
        lines, columns = (steady.real_zeros((n,)) for n in (nx, ny))
        S = steady.zeros((points,))
        self._smoothing = fa.Smoothing(S, half, lines, columns, self._pair)

    def _along(self, passes: Any, *, column: bool) -> Callable[[], None]:
        """Return an axis's launch, as ``AxisPasses`` does."""
        steady, smoothing = self._steady, self._smoothing
        field, P = steady.field, steady.factors(passes.n * steady.kind.stepped.lines)
        if self._pair:
            intensity, nonlinear = passes.pair_intensity_pass, passes.pair_nonlocal_pass
        else:
            intensity, nonlinear = passes.intensity_pass, passes.nonlocal_pass
        begin = functools.partial(
            intensity, field, field, smoothing, column=column, before=P
        )
        smooth = functools.partial(passes.smooth_pass, field, smoothing, column=column)
        step = functools.partial(
            nonlinear, field, field, steady.medium, smoothing, column=column, dz=TUNE_DZ
        )
        first = (
            functools.partial(step, rotation=steady.turns)
            if steady.kind.turned
            else step
        )
        if steady.kind.twice:
            again = functools.partial(first, again=True)
            joined = (again, smooth, functools.partial(step, after=P))
        else:
            joined = (functools.partial(first, after=P),)
        return functools.partial(in_turn, begin, smooth, *joined)


class Rk4Passes(AxisPasses):
    """The RK4 step: ``Rk4Stepper``'s, four passes, two along each axis."""

    def _along(self, passes: Any, *, column: bool) -> Callable[[], None]:
        """Return an axis's launch: one of its two stages."""
        return self._stage(passes, COLUMN_STAGE if column else LINE_STAGE)

    def _stage(self, passes: Any, stage: int) -> Callable[[], None]:
        """Return the launch that ends a stage and begins the next."""
        steady = self._steady
        return functools.partial(
            passes.rk4_pass,
            steady.rk4_fields,
            steady.medium,
            steady.factors(passes.n),
            column=bool(stage % fa.PASS_AXES),
            stage=stage,
            dz=TUNE_DZ,
        )

    def body(self, *passes: Any) -> Body:
        """Return the step, as ``AxisPasses`` does its two."""
        line, column = passes
        stages = range(1, fa.RK4_STAGES + 1)
        launches = (
            self._stage(column if stage % fa.PASS_AXES else line, stage)
            for stage in stages
        )
        return Body(functools.partial(in_turn, *launches))


# The passes of one axis each, by the step they take.
AXIS_PASSES: dict[Scheme, type[AxisPasses]] = {
    Scheme.LOCAL: AxisPasses,
    Scheme.NONLOCAL: NonlocalPasses,
    Scheme.RK4: Rk4Passes,
}


def _smooth(kernels: Any, field: Any, A_sq: Any, response: Any, plan: Any) -> None:
    """Write a field's smoothed intensity into A_sq, as ``NLSE._nonlocal_intensity``."""
    intensity = kernels.linear_step(
        field * field.conj(), response, plan, unnorm_ifft=True
    )
    A_sq[:] = intensity.real


def in_turn(*launches: Callable[[], Any]) -> None:
    """Call launches, one after the other."""
    for launch in launches:
        launch()
