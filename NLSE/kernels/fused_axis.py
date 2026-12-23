"""The fused-axis passes' shapes, media and launches, for CUDA and OpenCL.

A 2D step in two passes over the field, or n of them in n + 1 passes of one axis
each, n 3D ones in 2 n + 1, and 1D steps in one, many a launch, each from real
space to real space (``shared_source/fused_axis.h``), where a transform library's
path takes four or more. Each adds an increment, of one axis or the grid's
``IFFT((P - 1)/N FFT(A))`` to the field (``NLSE._steps_by_increment``); the
grid's through one field-sized buffer, col_pass's output, which line_pass reads.
Nothing here imports cupy or pyopencl: ``cupy_fused_axis`` and
``cl_fused_axis`` build and launch.
"""

import abc
import enum
import math
import threading
from typing import Any, NamedTuple

import numpy as np

from .templating import AxisPass, FusedAxisMedium

LENGTHS = (256, 512, 1024, 2048, 4096)  # points, what the kernels transform
# Of a volume's axes: the shorter ones are measured on volumes alone, 128 x 128 x 128
# and 256 x 256 x 64 (docs/optimization-log.md, "Volumes in passes of one axis").
VOLUME_LENGTHS = (64, 128, *LENGTHS)
GRID_AXES = 2  # a grid's, col_pass then line_pass
VOLUME_AXES = 3  # a volume's, in passes of one axis each: the most transformed
# The axes a run's one-axis passes take in turn: AxisStep's lines, then its columns.
PASS_AXES = 2
RK4_STAGES = 4  # of an RK4 step
FLOAT_BYTES = 4  # bytes of a float32
# A Kerr medium's floats per member, alpha, g and Isat.
KERR_CONSTANTS = 3
COMPONENTS = 2  # a coupled pair's fields, one after the other in memory
# A pair's floats per member: alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2,
# as nlse_coupled_element takes them.
PAIR_CONSTANTS = 8
# Linear sub-steps of a line one launch takes at most: 512 are at most 5% faster a step
# on an RTX 3050, 1 to 512 lines of 256 to 4096 (docs/optimization-log.md, CUDA).
STEPS_A_LAUNCH = 64
# Points times sub-steps a launch takes at most: 14 ms on an RTX 3050 (0.1 ns each), far
# from the 2 s after which Windows resets a GPU that also draws,
# https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery
LAUNCH_POINT_STEPS = 2**27


class Stepped(enum.Enum):
    """What a segment's passes step; the values end a tuner's cache key."""

    FIELD = ""  # line_pass, and a grid's col_pass
    PAIR = " pair"  # pair_pass, and a grid's col_pass
    POLARITON = " polariton"  # polariton_pass and polariton_col

    @property
    def lines(self) -> int:
        """Lines a line pass's group takes, its ``PassShape``'s tile."""
        return COMPONENTS if self is Stepped.PAIR else 1


class PassShape(NamedTuple):
    """How a pass shares a transform out among its threads, and its local memory.

    Attributes:
        n (int): The length, one of ``VOLUME_LENGTHS``.
        slots (int): Points a thread holds, a power of 2 from 2 to 16.
        tile (int): Columns per group of a column pass; lines of a line pass's,
            ``Stepped.lines``.
        planes (int): Float planes a line takes in local memory: 2, real and
            imaginary exchanged at once, or 1, in turn, for twice the barriers.
        pad_shift (int): One float of padding after every ``2**pad_shift`` of a
            plane, against bank conflicts; 0 for none.
    """

    n: int
    slots: int
    tile: int = 1
    planes: int = 2
    pad_shift: int = 4

    @property
    def threads(self) -> int:
        """Threads of a group."""
        return self.tile * self.n // self.slots

    @property
    def plane(self) -> int:
        """Floats of one line's plane, padding included."""
        return self.n + (self.n >> self.pad_shift if self.pad_shift else 0)

    @property
    def local_bytes(self) -> int:
        """Local memory of a group."""
        return FLOAT_BYTES * self.planes * self.plane * self.tile

    def defines(self, **others: int) -> dict:
        """Return fused_axis.h's ``#define`` values of this shape.

        Args:
            **others (int): ``COLUMN_``, ``PART_``, ``MEDIUM_``, ``PAIR_``,
                ``POLARITON_``, ``OPENS_``, ``HAS_V_``, ``HAS_LOSS_``,
                ``HAS_SAT_`` or ``AXIS_`` and its ``IN_``, ``NL_``, ``OUT_``,
                ``AGAIN_``, ``STAGE_`` and ``LAST_``, where not a line_pass's of a
                uniform Kerr medium with loss and saturation, without potential.
        """
        stages, combined = [], 1
        for radix in radices(self.n, self.slots):
            last = int(combined * radix == self.n)
            stages.append(f"STAGE({radix}, {combined}, {last})")
            combined *= radix
        return {
            "COLUMN_": 0,
            "N_": self.n,
            "E_": self.slots,
            "C_": self.tile,
            "STAGES_": " ".join(stages),
            "EACH_SLOT_": " ".join(f"SLOT({m})" for m in range(self.slots)),
            "EACH_HALF_": " ".join(
                f"SLOT({m})" for m in range(self.slots // COMPONENTS)
            ),
            "PAD_SHIFT_": self.pad_shift,
            "SPAD_": self.plane,
            "PLANES_": self.planes,
            "PART_": 0,
            "MEDIUM_": int(FusedAxisMedium.KERR),
            "KERR_CONSTANTS_": KERR_CONSTANTS,
            "PAIR_": 0,
            "POLARITON_": 0,
            "OPENS_": 0,
            "HAS_V_": 0,
            "HAS_LOSS_": 1,
            "HAS_SAT_": 1,
            "AXIS_": int(AxisPass.NONE),
            "IN_": 0,
            "NL_": 0,
            "OUT_": 0,
            "AGAIN_": 0,
            "STAGE_": 0,
            "LAST_": 0,
            "PAIR_CONSTANTS_": PAIR_CONSTANTS,
            **others,
        }


def radices(n: int, slots: int) -> tuple:
    """Return the stage radices of a length: slots each, then what is left over."""
    whole, rest = divmod(n.bit_length() - 1, slots.bit_length() - 1)
    return (slots,) * whole + ((1 << rest,) if rest else ())


class MediumTerms(NamedTuple):
    """Which terms a medium's passes are built with.

    True: the term is read at run time, and the build is right for any value.

    Attributes:
        loss (bool): False where alpha is 0 for every member.
        saturation (bool): False where Isat is infinite for every member.
    """

    loss: bool = True
    saturation: bool = True


def medium_terms(alpha: np.ndarray, Isat: np.ndarray) -> MediumTerms:
    """Return the terms of a medium of host constants; a NaN counts as a term."""
    return MediumTerms(bool(np.any(alpha != 0)), bool(np.any(Isat != np.inf)))


class KerrMedium(NamedTuple):
    """A Kerr medium as line_pass takes it: V, and each member's constants.

    Attributes:
        V (array or None): Flat float32 potential of whole lines on the
            device, or None.
        constants (array): ``(members, KERR_CONSTANTS)``: alpha, g and Isat of
            each member, the field's lines split evenly among its rows,
            float32. One row stays on the host, where the batch shares them,
            and line_pass takes them as arguments.
        terms (MediumTerms): What the passes are built with.
    """

    V: Any
    constants: Any
    terms: MediumTerms = MediumTerms()


class ChiMedium(NamedTuple):
    """A chi(I) medium as line_pass takes it: ``_chi_arguments``'s, and V.

    Attributes:
        V (array or None): As ``KerrMedium``'s.
        table (array): complex64 k/2 chi at the nodes, ``(*batch, points)``
            or ``(points,)``, the field's lines split evenly among its rows.
        below (array): complex64, one per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        peak (array): One float32, raised to the largest ``|A|^2`` read.
    """

    V: Any
    table: Any
    below: Any
    offset: float
    step: float
    peak: Any
    terms = MediumTerms()  # not a field: a table's values are on the device


class GridKerrMedium(NamedTuple):
    """A Kerr medium on the grid as line_pass takes it: V, and three maps.

    Attributes:
        V (array or None): As ``KerrMedium``'s.
        alpha (array): Flat float32 map of whole lines on the device, line l
            of the field reading line ``l % (alpha.size // n)``.
        g (array): Likewise.
        Isat (array): Likewise.
    """

    V: Any
    alpha: Any
    g: Any
    Isat: Any
    terms = MediumTerms()  # not a field: the maps' values are on the device


class PairMedium(NamedTuple):
    """A coupled pair's Kerr medium as its passes take it.

    Attributes:
        V (array or None): The first component's potential, as the others'.
        V2 (array or None): The second's; both or neither.
        constants (array): ``(members, PAIR_CONSTANTS)`` float32, a row per pair.
        terms (MediumTerms): What the passes are built with.
    """

    V: Any
    V2: Any
    constants: Any
    terms: MediumTerms = MediumTerms()


class PairJoin(NamedTuple):
    """What a pair's line pass applies after a linear sub-step: N(dz), a rotation, N(dz2).

    Attributes:
        dz (float): The first nonlinear step.
        rotation (array or None): ``(members, 2)`` float32, the Rabi rotation's
            ``templating.rabi_rotation_terms`` per pair; None for none.
        dz2 (float): The nonlinear step after the rotation; 0 skips it.
        rotation2 (array or None): As ``rotation``, a driven pair's after its
            kick, which polariton_pass adds between the two; None for none.
    """

    dz: float
    rotation: Any
    dz2: float
    rotation2: Any = None


class LineRun(NamedTuple):
    """A whole step on lines of their own, as a launch repeats it.

    Attributes:
        P (array): Each linear sub-step's increment ``(P - 1)/n`` in turn, n values, a
            pair's 2 n, flat complex64.
        subs (int): Linear sub-steps, 3 for Yoshida and 1 for the others.
        joins (array): float32, the nonlinear length after each sub-step, then the one
            that closes a run; a pair's two lengths each, then its opening's.
        rotations (array or None): A pair's Rabi rotation in each of its joins,
            ``(subs + 2, members, 2)`` flat; None for none.
        opening (float): One field's nonlinear length that opens a run; 0 for none.
        members (int): Pairs with a rotation of their own.
    """

    P: Any
    subs: int
    joins: Any
    rotations: Any = None
    opening: float = 0.0
    members: int = 1

    def steps_a_launch(self, points: int) -> int:
        """Return the whole steps one launch takes over a field of ``points``."""
        most = min(STEPS_A_LAUNCH, LAUNCH_POINT_STEPS // points)
        return max(1, most // self.subs)


class PolaritonStep(NamedTuple):
    """An exciton-photon pair's linear sub-step, its exciton flat.

    Attributes:
        turns (array): complex64, the exciton's P - 1: one, or one per member,
            the batch's members taking them in turn.
        P (array): The increments ``(P - 1)/N`` on the grid, complex64, as many
            ``(2, ny, nx)`` as ``turns`` has values, each an exciton's, unread,
            then a cavity's.
    """

    turns: Any
    P: Any


class Kick(NamedTuple):
    """What a drive adds to the cavity: ``sum_t rates[t] * profiles[t]``.

    Attributes:
        profiles (tuple): Pump and probe, each flat complex64 of whole lines, line
            l of the cavity reading line ``l % (size // n)``, or None for none.
        rates (tuple): Their complex rates.
    """

    profiles: tuple = (None, None)
    rates: tuple = (0.0, 0.0)


class AxisStep(NamedTuple):
    """A linear sub-step as steps of one axis each, in any order.

    ``P = exp(f(ky)) exp(g(kx))`` on a grid, with ``exp(h(kt))`` on a volume: each
    axis's increment, 1/n in it, complex64 on the device, its grids' ``planes`` rows
    end to end, the field's grids taking them in turn.

    Attributes:
        lines (array): The last axis's, ``(exp(g) - 1) / nx``, planes * nx values.
        columns (array): The second to last's, ``(exp(f) - 1) / ny``, planes * ny.
        middle (array or None): The first axis's of a volume, taken between the other
            two; one row, the volume's. None on a grid.
    """

    lines: Any
    columns: Any
    middle: Any = None


def slab_shape(shape: tuple) -> tuple:
    """Return the grids whose columns are a volume's first axis, in the same memory.

    Args:
        shape (tuple): The field's, ``(*batch, ny, nx, nt)``.
    """
    *batch, ny, nx, nt = shape
    return (*batch, ny, nx * nt)


class Smoothing(NamedTuple):
    """A non-local medium's response, and the intensity its passes smooth by it.

    ``1 / (1 + lines[kx] + columns[ky])``. Between two passes the intensity is its
    transform along one axis, half of it as it is real: ``(grids, ny, half)`` along
    the lines, ``(grids, ny // 2 + 1, nx)`` down the columns. A coupled pair's two are
    the parts of one complex transform, whole: ``(pairs, ny, nx)`` along either.

    Attributes:
        S (array): complex64, room for the larger of the two.
        half (int): Points from one line of the first to the next: nx // 2 + 1, and
            what fills the last group of columns, never read; nx of a pair's.
        lines (array): ``(nl_length kx)^2``, nx float32 on the device.
        columns (array): ``(nl_length ky)^2``, ny.
        pair (bool): Whether it is a coupled pair's.
    """

    S: Any
    half: int
    lines: Any
    columns: Any
    pair: bool = False


def half_spectrum(points: int) -> int:
    """Return the length of the half spectrum of a real transform of ``points``."""
    return points // 2 + 1


def smoothed_extent(shape: tuple, tile: int, *, pair: bool = False) -> tuple[int, int]:
    """Return a ``Smoothing``'s ``half``, and the points of its S.

    Args:
        shape (tuple): The field's, ``(*batch, ny, nx)``.
        tile (int): Columns a group of the column passes takes.
        pair (bool): Whether the field is a coupled pair, ``(*batch, 2, ny, nx)``.
    """
    *batch, ny, nx = shape
    if pair:
        return nx, math.prod(shape) // COMPONENTS
    else:
        half = nx // 2 + tile
        return half, math.prod(batch) * max(ny * half, half_spectrum(ny) * nx)


class Rk4Fields(NamedTuple):
    """The fields an RK4 step's passes read and write, complex64, of one shape.

    Attributes:
        field (array): The step's, in real space.
        stage (array): The field the open stage evaluates its slope at.
        total (array): The stages' slopes, summed.
        slope (array): The open stage's slope, one axis's term short.
    """

    field: Any
    stage: Any
    total: Any
    slope: Any


class AxisSpan(NamedTuple):
    """How the passes of one axis go over a field of grids.

    Attributes:
        groups (tuple): Groups to launch.
        across (int): Points of the other axis.
        units (int): Lines of the field, or its grids where the axis is the columns'.
        size (int): Points of each.
    """

    groups: tuple
    across: int
    units: int
    size: int


def medium_defines(medium: Any) -> dict:
    """Return the defines a medium's potential and terms set."""
    return {
        "HAS_V_": int(medium.V is not None),
        "HAS_LOSS_": int(medium.terms.loss),
        "HAS_SAT_": int(medium.terms.saturation),
    }


def medium_launch(nonlinear: Any, units: int, size: int) -> tuple:
    """Return the build a medium takes and the arguments a pass reads it by.

    Args:
        nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium.
        units (int): Lines of the field, or its grids for a column pass.
        size (int): Points of each.

    Returns:
        tuple: ``(FusedAxisMedium, arguments)``.

    Raises:
        TypeError: If ``nonlinear`` is none of the media.
    """
    match nonlinear:
        case ChiMedium():
            return FusedAxisMedium.CHI, (
                nonlinear.table,
                nonlinear.below,
                np.float32(nonlinear.offset),
                np.float32(nonlinear.step),
                np.int32(nonlinear.table.shape[-1]),
                np.int64(units // nonlinear.below.size),
                nonlinear.peak,
            )
        case GridKerrMedium():
            maps = (nonlinear.alpha, nonlinear.g, nonlinear.Isat)
            counts = tuple(np.int64(m.size // size) for m in maps)
            return FusedAxisMedium.GRID, (*maps, *counts)
        case KerrMedium(constants=constants) if len(constants) == 1:
            # shared by the batch: alpha, g and Isat as arguments
            return FusedAxisMedium.KERR, tuple(constants[0])
        case KerrMedium(constants=constants):
            return FusedAxisMedium.SWEEP, (
                constants,
                np.uint32(units // len(constants)),
            )
        case _:
            raise TypeError(f"not a medium the passes take: {type(nonlinear).__name__}")


def turns(n: int) -> np.ndarray:
    """Return ``exp(-2i pi k / n)`` for k < n, complex64."""
    return np.exp(-2j * np.pi * np.arange(n) / n).astype(np.complex64)


class FusedAxisPasses(abc.ABC):
    """The line and column passes for lines or columns of one length and shape.

    Each kernel is built at its first launch, one per medium and per line of a
    grid or not. A build that raised is not tried again.

    Args:
        shape (PassShape): The length, and how a group shares it out.
        tw (array): ``exp(-2i pi k / n)``, complex64, on the device.
    """

    def __init__(self, shape: PassShape, tw: Any) -> None:
        self.shape, self.n, self.tw = shape, shape.n, tw
        # a line's group holds its own lines, whatever the columns' tile
        self._shapes = {
            "col_pass": shape,
            "polariton_col": shape,
            "axis_col": shape,
            "axis_line": shape._replace(tile=Stepped.FIELD.lines),
            "intensity_col": shape,
            "intensity_line": shape._replace(tile=Stepped.FIELD.lines),
            "smooth_col": shape,
            "smooth_line": shape._replace(tile=Stepped.FIELD.lines),
            "nonlocal_col": shape,
            "nonlocal_line": shape._replace(tile=Stepped.FIELD.lines),
            "pair_intensity_col": shape,
            "pair_intensity_line": shape._replace(tile=Stepped.FIELD.lines),
            "pair_nonlocal_col": shape,
            "pair_nonlocal_line": shape._replace(tile=Stepped.FIELD.lines),
            "rk4_col": shape,
            "rk4_line": shape._replace(tile=Stepped.FIELD.lines),
            "line_pass": shape._replace(tile=Stepped.FIELD.lines),
            "pair_pass": shape._replace(tile=Stepped.PAIR.lines),
            "polariton_pass": shape._replace(tile=Stepped.POLARITON.lines),
        }
        self._built: dict = {}
        self._building = threading.Lock()

    @abc.abstractmethod
    def _build(self, name: str, defines: dict) -> Any:
        """Return kernel ``name`` compiled with fused_axis.h's defines."""

    @abc.abstractmethod
    def _launch(self, name: str, kernel: Any, groups: tuple, args: tuple) -> None:
        """Launch groups of ``_shapes[name]``; a None argument is a null buffer."""

    def _kernel(self, name: str, **defines: int) -> Any:
        """Return a kernel, built now if it was never asked for.

        Raises:
            RuntimeError: After a build that raised.
        """
        key = (name, *defines.values())
        # Held over the read: no thread may see the None of a build in progress.
        with self._building:
            if key not in self._built:
                self._built[key] = None  # what a build that raises leaves
                defined = self._shapes[name].defines(**defines)
                self._built[key] = self._build(name, defined)
            kernel = self._built[key]
        if kernel is None:
            raise RuntimeError(f"{name} did not build with {defines}")
        else:
            return kernel

    def line_pass(
        self,
        src: Any,
        dst: Any,
        P: Any,
        nonlinear: Any,
        *,
        part: Any = None,
        W: Any = None,
        pre_dz: float = 0.0,
        dz: float = 0.0,
    ) -> None:
        """Run line_pass on every line of src into dst (src may be dst).

        A grid's lines, or what is done to a line alone: ``line_steps`` steps those.

        Args:
            src (array): C-contiguous complex64, whole lines of n.
            dst (array): Same shape as src; may be src.
            P (array or None): A grid's columns factor, n values; None for the
                opening step alone, which transforms nothing.
            nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium;
                its V a flat float32 potential of whole lines, line l reading
                its line l % (V.size // n), or None.
            part (array or None): A grid's col_pass output, of src's shape,
                whose transform is added to W times src's before P.
            W (array or None): The n weights of src's transform with ``part``.
            pre_dz (float): Nonlinear step before the first transform; 0 skips it.
            dz (float): A grid's nonlinear step after the inverse; 0 skips it.

        Raises:
            ValueError: If P, part and W are not all given or none, a pre_dz
                comes with them, which the step's ``+ src`` would skip, or a dz
                without them.
        """
        grid = P is not None
        if grid != (part is not None) or grid != (W is not None):
            raise ValueError("P, part and W go together")
        elif grid and pre_dz != 0.0:
            raise ValueError("a grid's step takes no pre_dz")
        elif not grid and dz != 0.0:
            raise ValueError("a line's steps are line_steps'")
        joins = (np.float32(dz),) if grid else (None, *map(np.int32, (1, 1, 0)))
        opening = (np.float32(pre_dz),)
        self._lines(src, dst, (P, part, W), nonlinear, (*opening, *joins))

    def line_steps(
        self,
        src: Any,
        dst: Any,
        run: LineRun,
        medium: Any,
        steps: int,
        *,
        opens: bool = False,
        closes: bool = False,
    ) -> None:
        """Take whole steps of every line of src into dst, in one launch.

        Args:
            src (array): C-contiguous complex64, whole lines of n, a pair's two
                components in turn.
            dst (array): Same shape as src; may be src.
            run (LineRun): The step.
            medium (KerrMedium, GridKerrMedium, ChiMedium or PairMedium): The medium.
            steps (int): How many, at most ``run.steps_a_launch(src.size)``.
            opens (bool): Whether the run's opening nonlinear step comes first.
            closes (bool): Whether the last step takes the run's closing one.
        """
        counts = (np.int32(run.subs), np.int32(steps * run.subs))
        if isinstance(medium, PairMedium):
            flags = (np.int32(opens), np.int32(closes))
            joins = (run.joins, run.rotations, np.int32(run.members), *counts, *flags)
            self._pairs(src, dst, (run.P, None, None), medium, joins)
        else:
            opening = np.float32(run.opening if opens else 0.0)
            joins = (opening, run.joins, *counts, np.int32(closes))
            self._lines(src, dst, (run.P, None, None), medium, joins)

    def _lines(
        self, src: Any, dst: Any, linear: tuple, nonlinear: Any, joins: tuple
    ) -> None:
        """Launch line_pass on every line of src.

        Args:
            src (array): As ``line_pass``'s.
            dst (array): As ``line_pass``'s.
            linear (tuple): ``(P, part, W)``.
            nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium.
            joins (tuple): The build's arguments from pre_dz to the medium's.
        """
        lines = src.size // self.n
        V = nonlinear.V
        medium, medium_args = medium_launch(nonlinear, lines, self.n)
        grid = int(linear[1] is not None)
        self._launch(
            "line_pass",
            self._kernel(
                "line_pass",
                PART_=grid,
                MEDIUM_=int(medium),
                **medium_defines(nonlinear),
            ),
            (lines, 1),
            (src, dst, self.tw, *linear, V, self._lines_of(V), *joins, *medium_args),
        )

    def axis_pass(
        self,
        src: Any,
        dst: Any,
        nonlinear: Any,
        *,
        column: bool,
        before: Any = None,
        dz: float = 0.0,
        after: Any = None,
    ) -> None:
        """Run a pass of one axis on every grid of src into dst (src may be dst).

        ``[+ before] [N(dz)] [+ after]``, each built in or out.

        Args:
            src (array): C-contiguous complex64, last two axes the grid's.
            dst (array): Same shape as src; may be src.
            nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium.
            column (bool): Whether the axis is the grid's first, of length n; else
                its last is.
            before (array or None): The axis's increment (``AxisStep``) of the linear
                step the pass ends; None for none.
            dz (float): The nonlinear step; 0 skips it.
            after (array or None): As ``before``, of the one the pass begins.
        """
        name = "axis_col" if column else "axis_line"
        span = self._span(src, column)
        medium, medium_args = medium_launch(nonlinear, span.units, span.size)
        V = nonlinear.V
        planes = next(P.size // self.n for P in (before, after) if P is not None)
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.STEP),
                COLUMN_=int(column),
                MEDIUM_=int(medium),
                IN_=int(before is not None),
                NL_=int(dz != 0.0),
                OUT_=int(after is not None),
                **medium_defines(nonlinear),
            ),
            span.groups,
            (
                src,
                dst,
                self.tw,
                before,
                after,
                np.int32(planes),
                np.int32(span.across),
                V,
                np.int64(1 if V is None else V.size // span.size),
                np.float32(dz),
                *medium_args,
            ),
        )

    def _span(self, field: Any, column: bool, components: int = 1) -> AxisSpan:
        """Return how a pass of one axis goes over a field, ``column`` axis_pass's.

        A pass that steps ``components`` grids together goes over one of them.
        """
        ny, nx = field.shape[-GRID_AXES:]
        grids = field.size // (components * ny * nx)
        if column:
            return AxisSpan((nx // self.shape.tile, grids), nx, grids, ny * nx)
        else:
            return AxisSpan((grids * ny, 1), ny, grids * ny, nx)

    def intensity_pass(
        self,
        src: Any,
        dst: Any,
        smoothing: Smoothing,
        *,
        column: bool,
        before: Any = None,
    ) -> None:
        """Run ``[+ before]`` as axis_pass does, then transform |A|^2 along the axis.

        Args:
            src (array): As ``axis_pass``'s.
            dst (array): Same shape as src; may be src. Written with ``before`` alone.
            smoothing (Smoothing): Its S takes the transform.
            column (bool): As ``axis_pass``'s.
            before (array or None): As ``axis_pass``'s.
        """
        name = "intensity_col" if column else "intensity_line"
        span = self._span(src, column)
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.INTENSITY),
                COLUMN_=int(column),
                IN_=int(before is not None),
            ),
            span.groups,
            (
                src,
                dst,
                smoothing.S,
                self.tw,
                before,
                np.int32(1 if before is None else before.size // self.n),
                np.int32(span.across),
                np.int32(smoothing.half),
            ),
        )

    def smooth_pass(self, field: Any, smoothing: Smoothing, *, column: bool) -> None:
        """Smooth the intensity of a field, transformed along the other axis.

        Args:
            field (array): The field, for its shape alone.
            smoothing (Smoothing): What the other axis's ``intensity_pass`` left.
            column (bool): As ``axis_pass``'s: whether this pass's axis is the first.
        """
        ny, nx = field.shape[-GRID_AXES:]
        grids = field.size // (ny * nx)
        # half of a real intensity's transform holds it, the whole of a pair's
        if smoothing.pair:
            grids, columns, lines = grids // COMPONENTS, nx, ny
        else:
            columns, lines = half_spectrum(nx), half_spectrum(ny)
        if column:
            tiles = -(-columns // self.shape.tile)  # rounded up
            name, groups, across = "smooth_col", (tiles, grids), smoothing.half
            own, other = smoothing.columns, smoothing.lines
        else:
            across = lines
            name, groups = "smooth_line", (grids * across, 1)
            own, other = smoothing.lines, smoothing.columns
        self._launch(
            name,
            self._kernel(name, AXIS_=int(AxisPass.SMOOTH), COLUMN_=int(column)),
            groups,
            (
                smoothing.S,
                self.tw,
                own,
                other,
                np.int32(across),
                np.float32(1 / (ny * nx)),
            ),
        )

    def nonlocal_pass(
        self,
        src: Any,
        dst: Any,
        nonlinear: Any,
        smoothing: Smoothing,
        *,
        column: bool,
        dz: float,
        after: Any = None,
        again: bool = False,
    ) -> None:
        """Run N(dz) by the smoothed intensity on every grid of src into dst.

        Args:
            src (array): As ``axis_pass``'s.
            dst (array): Same shape as src; may be src.
            nonlinear (KerrMedium or GridKerrMedium): The medium.
            smoothing (Smoothing): What the other axis's ``smooth_pass`` left.
            column (bool): As ``axis_pass``'s, the ``intensity_pass``'s.
            dz (float): The nonlinear step.
            after (array or None): As ``axis_pass``'s.
            again (bool): Whether to leave the stepped intensity's transform, as
                ``intensity_pass`` would, for a second nonlinear step.
        """
        name = "nonlocal_col" if column else "nonlocal_line"
        span = self._span(src, column)
        medium, medium_args = medium_launch(nonlinear, span.units, span.size)
        V = nonlinear.V
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.NONLOCAL),
                COLUMN_=int(column),
                MEDIUM_=int(medium),
                OUT_=int(after is not None),
                AGAIN_=int(again),
                **medium_defines(nonlinear),
            ),
            span.groups,
            (
                src,
                dst,
                smoothing.S,
                self.tw,
                after,
                np.int32(1 if after is None else after.size // self.n),
                np.int32(span.across),
                np.int32(smoothing.half),
                V,
                np.int64(1 if V is None else V.size // span.size),
                np.float32(dz),
                *medium_args,
            ),
        )

    def pair_intensity_pass(
        self,
        src: Any,
        dst: Any,
        smoothing: Smoothing,
        *,
        column: bool,
        before: Any = None,
    ) -> None:
        """Run ``intensity_pass`` on a coupled pair's two components together.

        Args:
            src (array): C-contiguous complex64 ``(*batch, 2, ny, nx)``.
            dst (array): Same shape as src; may be src. Written with ``before`` alone.
            smoothing (Smoothing): A pair's; its S takes the transform.
            column (bool): As ``axis_pass``'s.
            before (array or None): As ``axis_pass``'s.
        """
        name = "pair_intensity_col" if column else "pair_intensity_line"
        span = self._span(src, column, COMPONENTS)
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.INTENSITY),
                PAIR_=1,
                COLUMN_=int(column),
                IN_=int(before is not None),
            ),
            span.groups,
            (
                src,
                dst,
                smoothing.S,
                self.tw,
                before,
                np.int32(1 if before is None else before.size // self.n),
                np.int32(span.across),
            ),
        )

    def pair_nonlocal_pass(
        self,
        src: Any,
        dst: Any,
        medium: PairMedium,
        smoothing: Smoothing,
        *,
        column: bool,
        dz: float,
        rotation: Any = None,
        after: Any = None,
        again: bool = False,
    ) -> None:
        """Run N(dz) of a coupled pair by both smoothed intensities, then its rotation.

        Args:
            src (array): As ``pair_intensity_pass``'s.
            dst (array): Same shape as src; may be src.
            medium (PairMedium): The pairs' medium, a row of constants each.
            smoothing (Smoothing): What the other axis's ``smooth_pass`` left.
            column (bool): As ``axis_pass``'s, the ``pair_intensity_pass``'s.
            dz (float): The nonlinear step.
            rotation (array or None): As ``PairJoin``'s, one per pair.
            after (array or None): As ``axis_pass``'s.
            again (bool): As ``nonlocal_pass``'s.
        """
        name = "pair_nonlocal_col" if column else "pair_nonlocal_line"
        span = self._span(src, column, COMPONENTS)
        potentials = (medium.V, medium.V2)
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.NONLOCAL),
                PAIR_=1,
                COLUMN_=int(column),
                OUT_=int(after is not None),
                AGAIN_=int(again),
                **medium_defines(medium),
            ),
            span.groups,
            (
                src,
                dst,
                smoothing.S,
                self.tw,
                after,
                np.int32(1 if after is None else after.size // self.n),
                np.int32(span.across),
                *potentials,
                *(
                    np.int64(1 if V is None else V.size // span.size)
                    for V in potentials
                ),
                medium.constants,
                np.float32(dz),
                rotation,
            ),
        )

    def rk4_pass(
        self,
        fields: Rk4Fields,
        nonlinear: Any,
        operator: Any,
        *,
        column: bool,
        stage: int,
        dz: float,
        last: bool = False,
    ) -> None:
        """End an RK4 stage along one axis, and begin the next one.

        A stage's slope takes a pass along each axis, in either order, so the passes
        of a run take the axes in turn.

        Args:
            fields (Rk4Fields): The step's, all written.
            nonlinear (KerrMedium or GridKerrMedium): The medium.
            operator (array): The axis's term of the linear operator, 1/n in it,
                complex64, its grids' rows end to end as ``AxisStep``'s.
            column (bool): As ``axis_pass``'s.
            stage (int): The one it ends, 1 to 4; 0 only begins a run's first.
            dz (float): The step.
            last (bool): Whether the run ends with this stage.
        """
        name = "rk4_col" if column else "rk4_line"
        span = self._span(fields.field, column)
        medium, medium_args = medium_launch(nonlinear, span.units, span.size)
        V = nonlinear.V
        self._launch(
            name,
            self._kernel(
                name,
                AXIS_=int(AxisPass.RK4),
                COLUMN_=int(column),
                MEDIUM_=int(medium),
                STAGE_=stage,
                LAST_=int(last),
                **medium_defines(nonlinear),
            ),
            span.groups,
            (
                *fields,
                self.tw,
                operator,
                np.int32(operator.size // self.n),
                np.int32(span.across),
                V,
                np.int64(1 if V is None else V.size // span.size),
                np.float32(dz),
                *medium_args,
            ),
        )

    def _lines_of(self, array: Any) -> np.int64:
        """Return the lines of a flat map, 1 of none."""
        return np.int64(1 if array is None else array.size // self.n)

    def pair_pass(
        self,
        src: Any,
        dst: Any,
        P: Any,
        medium: PairMedium,
        join: PairJoin,
        *,
        part: Any,
        W: Any,
    ) -> None:
        """Run a grid's sub-step's line pass on every pair of lines of src into dst.

        Each component's line adds its increment, as ``line_pass`` with both
        transforms; then ``join`` steps the two together, point by point.

        Args:
            src (array): C-contiguous complex64 ``(*batch, 2, [ny,] n)``.
            dst (array): Same shape as src; may be src.
            P (array): Each component's n values of the increment, 2 n.
            medium (PairMedium): The pair's medium.
            join (PairJoin): The nonlinear step and the Rabi rotation.
            part (array): The grid's col_pass output.
            W (array): Each component's n weights with ``part``, 2 n.
        """
        joins = (np.float32(join.dz), join.rotation, np.float32(join.dz2))
        self._pairs(src, dst, (P, part, W), medium, joins)

    def _pairs(
        self, src: Any, dst: Any, linear: tuple, medium: PairMedium, joins: tuple
    ) -> None:
        """Launch pair_pass on every pair of lines of src.

        Args:
            src (array): As ``pair_pass``'s.
            dst (array): As ``pair_pass``'s.
            linear (tuple): ``(P, part, W)``.
            medium (PairMedium): The pair's medium.
            joins (tuple): The build's arguments after the constants.
        """
        pairs = src.size // (COMPONENTS * self.n)
        self._launch(
            "pair_pass",
            self._kernel(
                "pair_pass",
                PART_=int(linear[1] is not None),
                PAIR_=1,
                **medium_defines(medium),
            ),
            (pairs, 1),
            (
                src,
                dst,
                self.tw,
                *linear,
                np.int32(pairs // len(medium.constants)),
                medium.V,
                medium.V2,
                self._lines_of(medium.V),
                self._lines_of(medium.V2),
                medium.constants,
                *joins,
            ),
        )

    def polariton_pass(
        self,
        src: Any,
        dst: Any,
        part: Any,
        step: PolaritonStep,
        medium: PairMedium,
        join: PairJoin,
        kick: Kick,
        *,
        opens: bool = False,
    ) -> None:
        """Run a sub-step's line pass on every pair of lines of src into dst.

        Args:
            src (array): C-contiguous complex64 ``(*batch, 2, ny, n)``, the
                exciton then the cavity.
            dst (array): Same shape as src; may be src.
            part (array): ``(*batch, ny, n)``, the cavity's: polariton_col's
                output in, dst's transform along the lines out.
            step (PolaritonStep): The linear sub-step, its exciton's taken here.
            medium (PairMedium): The pair's medium.
            join (PairJoin): The nonlinear steps and rotations after it.
            kick (Kick): The drive's, between the join's rotations.
            opens (bool): Whether the pass opens a run: ``part`` is written only,
                and src has no increment to add.
        """
        lines = part.size // self.n
        self._launch(
            "polariton_pass",
            self._kernel(
                "polariton_pass",
                POLARITON_=1,
                OPENS_=int(opens),
                **medium_defines(medium),
            ),
            (lines, 1),
            (
                src,
                dst,
                part,
                self.tw,
                step.turns,
                np.uint32(step.turns.size),
                np.int32(lines // len(medium.constants)),
                medium.V,
                medium.V2,
                self._lines_of(medium.V),
                self._lines_of(medium.V2),
                medium.constants,
                np.float32(join.dz),
                join.rotation,
                *kick.profiles,
                *map(self._lines_of, kick.profiles),
                *map(np.complex64, kick.rates),
                join.rotation2,
                np.float32(join.dz2),
            ),
        )

    def polariton_col(self, part: Any, step: PolaritonStep) -> None:
        """Run polariton_col on every (n, nx) grid of part, in place.

        Args:
            part (array): The cavity's lines transformed, ``(*batch, n, nx)``.
            step (PolaritonStep): The linear sub-step, its cavity's taken here.
        """
        nx = part.shape[-1]
        self._launch(
            "polariton_col",
            self._kernel("polariton_col", COLUMN_=1, POLARITON_=1),
            (nx // self.shape.tile, part.size // (self.n * nx)),
            (part, self.tw, step.P, np.int32(nx), np.uint32(step.turns.size)),
        )

    def col_pass(self, A: Any, out: Any, rows: Any) -> None:
        """Run col_pass on every (n, nx) grid of A into out.

        Args:
            A (array): C-contiguous complex64, last two axes (n, nx).
            out (array): Of A's shape, not A: IFFT(rows FFT(A)) down each column.
            rows (array): The increment's row factor, 1/N in it: n values, or n
                per component of a coupled pair, the grids taking them in turn.
        """
        nx = A.shape[-1]
        self._launch(
            "col_pass",
            self._kernel("col_pass", COLUMN_=1),
            (nx // self.shape.tile, A.size // (self.n * nx)),
            (A, out, self.tw, rows, np.int32(nx), np.int32(rows.size // self.n)),
        )
