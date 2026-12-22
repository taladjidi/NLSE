"""A steady step of a field's shape, as ``pass_tuning`` times it."""

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ..kernels import fused_axis as fa
from .backend import Splitting

if TYPE_CHECKING:
    from .fused_axis import FusedAxisDevice

# What the timed passes apply: the cost does not depend on the values. A run
# with a potential is timed with one of the field's shape, each line its own.
TUNE_DZ = 1.0  # m
TUNE_MEDIUM = (0.0, 1.0, 1.0)  # (alpha, g, Isat)
TUNE_PAIR = (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # as fa.PAIR_CONSTANTS


@dataclasses.dataclass(frozen=True)
class StepKind:
    """What a step is measured for.

    Attributes:
        shape (tuple): The field's, its last ``axes`` transformed.
        axes (int): Transformed axes, 1 or 2.
        potential (bool): Whether the run applies a potential.
        stepped (fa.Stepped): What the passes step.
        fused (bool): Whether the backend's own path would take the nonlinear step
            inside its transform, where it has the two (``library_fuses``).
    """

    shape: tuple
    axes: int
    potential: bool = False
    stepped: fa.Stepped = fa.Stepped.FIELD
    fused: bool = False


class SteadyStep:
    """A Lie step without Rabi coupling, loss or drive, on a field of zeros.

    Attributes:
        kind (StepKind): What it is a step of.
        field (array): The field, stepped in place.
        V (array or None): The potential, of the field's shape, or of a pair's
            component's, the same one for the two.
    """

    def __init__(self, device: "FusedAxisDevice", kind: StepKind) -> None:
        """Allocate the field and what its passes read.

        Args:
            device (FusedAxisDevice): Whose passes, and backend's own path.
            kind (StepKind): What to step.
        """
        backend = device.backend
        shape, axes, stepped = kind.shape, kind.axes, kind.stepped
        self._device, self.kind = device, kind
        self.field = backend.allocate_field(shape, np.complex64)
        own = shape
        if stepped is not fa.Stepped.FIELD:
            own = (*shape[: -axes - 1], *shape[-axes:])
        self.V = None
        if kind.potential:
            self.V = backend.allocate_real_field(own, np.float32)
        self._part = None
        if axes == fa.GRID_AXES:
            held = own if stepped is fa.Stepped.POLARITON else shape
            self._part = backend.allocate_field(held, np.complex64)
        flat = None if self.V is None else self.V.reshape(-1)
        if stepped is fa.Stepped.FIELD:
            self._medium = fa.KerrMedium(flat, np.array([TUNE_MEDIUM], np.float32))
        else:
            pairs = int(np.prod(own[:-axes]))
            rows = device.upload(np.array([TUNE_PAIR] * pairs, np.float32))
            self._medium = fa.PairMedium(flat, flat, rows)
        if stepped is fa.Stepped.POLARITON:
            turns = device.upload(np.zeros(1, np.complex64))
            self._linear = fa.PolaritonStep(turns, self._increment().reshape(-1))

    def _increment(self) -> Any:
        """Return an increment on the grid, a pair's of its two components."""
        lead = () if self.kind.stepped is fa.Stepped.FIELD else (fa.COMPONENTS,)
        grid = self.field.shape[-self.kind.axes :]
        return self._device.backend.allocate_field((*lead, *grid), np.complex64)

    def _factors(self, n: int) -> Any:
        """Return an increment's factor of an axis of length n, per component."""
        return self._device.backend.allocate_field(
            (n * self.kind.stepped.lines,), np.complex64
        )

    def _line_run(self, n: int) -> fa.LineRun:
        """Return the step on lines of length n: its joins, then the closing one's."""
        if self.kind.stepped is fa.Stepped.PAIR:
            joins = [(TUNE_DZ, 0.0)] * 2
        else:
            joins = [TUNE_DZ] * 2
        table = self._device.upload(np.array(joins, np.float32))
        return fa.LineRun(self._factors(n), 1, table)

    def line(self, line: Any) -> Callable[[], None]:
        """Return the launch of the line pass.

        Args:
            line (fa.FusedAxisPasses): The last axis's passes.
        """
        field, part, medium = self.field, self._part, self._medium
        if part is None:
            run = self._line_run(line.n)
            return functools.partial(line.line_steps, field, field, run, medium, 1)
        join = fa.PairJoin(TUNE_DZ, None, 0.0)
        match self.kind.stepped:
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
                    fwd_first=True,
                    inv=True,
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
                    join,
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
                    join,
                    fa.Kick(),
                )

    def column(self, column: Any) -> Callable[[], None]:
        """Return the launch of a grid's column pass.

        Args:
            column (fa.FusedAxisPasses): The first axis's passes.
        """
        if self.kind.stepped is fa.Stepped.POLARITON:
            return functools.partial(column.polariton_col, self._part, self._linear)
        else:
            rows = self._factors(column.n)
            return functools.partial(column.col_pass, self.field, self._part, rows)

    def passes(self, line: Any, column: Any) -> Callable[[], None]:
        """Return the step in the passes, as the fused-axis stepper runs it.

        Args:
            line (fa.FusedAxisPasses): The last axis's passes.
            column (fa.FusedAxisPasses or None): The first axis's, None for a line.
        """
        if column is None:
            return self.line(line)
        else:
            return functools.partial(in_turn, self.column(column), self.line(line))

    def plans(self) -> list:
        """Return the backend's plans of the field."""
        axes = tuple(range(-self.kind.axes, 0))
        backend = self._device.backend
        return backend.build_fft(self.field.shape, axes, self.field.dtype)

    def on_library(self, plan: Any) -> Callable[[], Any]:
        """Return the step on the backend's own path.

        Args:
            plan (Any): The first of ``plans``.
        """
        P = self._increment()
        if self.kind.stepped is fa.Stepped.FIELD:
            return self._device.library_step(
                self.field, self.V, P, plan, fused=self.kind.fused
            )
        return functools.partial(
            self._device.backend.kernels.split_step_coupled_fused,
            self.field,
            P,
            self.V,
            self.V,
            TUNE_DZ,
            *TUNE_PAIR,
            Splitting.LIE,
            plan,
            unnorm_ifft=True,
        )


def in_turn(first: Callable, second: Callable) -> None:
    """Call two launches, one after the other."""
    first()
    second()
