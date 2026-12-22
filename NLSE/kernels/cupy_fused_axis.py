"""The fused-axis split step's kernels (cuda_source/fused_axis.cu), per length.

CUPYBackend.open_segment runs them: a 2D step in two passes over the field and
a 1D step in one, each from real space to real space, where cuFFT and its
callbacks take four. Each adds the increment IFFT((P - 1)/N FFT(A)) to the
field (``NLSE._steps_by_increment``); a 2D one through one field-sized buffer,
col_pass's output, which line_pass reads.
"""

import functools
from pathlib import Path
from typing import Any, NamedTuple

import cupy as cp
import numpy as np

from . import templating
from .cupy_kernels import KERNEL_DECL

FUSED_AXIS_SOURCE = Path(__file__).parent / "cuda_source" / "fused_axis.cu"
NVRTC_OPTIONS = ("-std=c++17",)
LENGTHS = (256, 512, 1024, 2048, 4096)  # points, what the kernels transform
# The most axes the passes transform: a grid's, col_pass then line_pass.
GRID_AXES = 2
COLUMN_TILES = (4, 2, 1)  # columns per col_pass block, the tuner's candidates
# col_pass blocks an SM is asked to hold at once, where their shared memory fits
COLUMN_BLOCKS_PER_SM = 2
FLOAT_BYTES = 4  # bytes of a float32
# A line sits in shared memory as two float planes, real and imaginary.
PLANES = 2
# One float of padding after every 2**PAD_SHIFT, against bank conflicts:
# fused_axis.cu's sidx and SPAD_ read it from the -D options.
PAD_SHIFT = 4
# A Kerr medium's floats per member, alpha, g and Isat: fused_axis.cu's
# line_pass reads its row from the -D options.
KERR_CONSTANTS = 3
COMPONENTS = 2  # a coupled pair's fields, one after the other in memory
# A pair's floats per member: alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2,
# as nlse_coupled_element takes them; pair_pass reads its row from the -D options.
PAIR_CONSTANTS = 8
# fused_axis.cu's line kernels, templates on PART: built for a line (false) and
# for a grid's lines, with part (true), indexed by ``part is not None``.
LINE_KERNELS = ("line_pass", "line_pass_chi")
PART_FORMS = ("false", "true")
_KERNELS: dict = {}


class KerrMedium(NamedTuple):
    """A Kerr medium as line_pass takes it: V, and each member's constants.

    Attributes:
        V (cp.ndarray or None): Flat float32 potential of whole lines, or None.
        constants (np.ndarray or cp.ndarray): ``(members, KERR_CONSTANTS)``:
            alpha, g and Isat of each member, the field's lines split evenly
            among its rows, float32. One row stays on the host, where the
            batch shares them, and line_pass takes them as arguments.
    """

    V: Any
    constants: Any


class ChiMedium(NamedTuple):
    """A chi(I) medium as line_pass takes it: ``_chi_arguments``'s, and V.

    Attributes:
        V (cp.ndarray or None): Flat float32 potential of whole lines, or None.
        table (cp.ndarray): complex64 k/2 chi at the nodes, ``(*batch, points)``
            or ``(points,)``, the field's lines split evenly among its rows.
        below (cp.ndarray): complex64, one per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        peak (cp.ndarray): One float32, raised to the largest ``|A|^2`` read.
    """

    V: Any
    table: Any
    below: Any
    offset: float
    step: float
    peak: Any


class GridKerrMedium(NamedTuple):
    """A Kerr medium on the grid as line_pass takes it: V, and three maps.

    Attributes:
        V (cp.ndarray or None): As the others': flat float32 potential of whole
            lines, or None.
        alpha (cp.ndarray): Flat float32 map of whole lines, line l of the field
            reading line ``l % (alpha.size // n)``.
        g (cp.ndarray): Likewise.
        Isat (cp.ndarray): Likewise.
    """

    V: Any
    alpha: Any
    g: Any
    Isat: Any


class PairMedium(NamedTuple):
    """A coupled pair's Kerr medium as pair_pass takes it.

    Attributes:
        V (cp.ndarray or None): The first component's potential, as the others'.
        V2 (cp.ndarray or None): The second's; both or neither.
        constants (cp.ndarray): ``(members, PAIR_CONSTANTS)`` float32, a row per pair.
    """

    V: Any
    V2: Any
    constants: Any


class PairJoin(NamedTuple):
    """What a pair's line pass applies after a linear sub-step: N(dz), a rotation, N(dz2).

    Attributes:
        dz (float): The first nonlinear step.
        rotation (cp.ndarray or None): ``(members, 2)`` float32, the Rabi
            rotation's ``templating.rabi_rotation_terms`` per pair; None for none.
        dz2 (float): The nonlinear step after the rotation; 0 skips it.
        rotation2 (cp.ndarray or None): As ``rotation``, a driven pair's after its
            kick, which polariton_pass adds between the two; None for none.
    """

    dz: float
    rotation: Any
    dz2: float
    rotation2: Any = None


class PolaritonStep(NamedTuple):
    """An exciton-photon pair's linear sub-step, its exciton flat.

    Attributes:
        flat (cp.ndarray): complex64, the exciton's P - 1: one, or one per member,
            the batch's members taking them in turn.
        P (cp.ndarray): The increments ``(P - 1)/N`` on the grid from the first
            cavity's on, complex64, one ``(2, ny, nx)`` after the other, as many as
            ``flat`` has values.
    """

    flat: Any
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


def kerr_medium(V: Any, constants: Any) -> KerrMedium:
    """Return a Kerr medium, constants of several members uploaded here.

    Args:
        V (cp.ndarray or None): Flat float32 potential of whole lines, or None.
        constants (array_like): alpha, g and Isat, ``(KERR_CONSTANTS,)`` for a
            batch that shares them or ``(members, KERR_CONSTANTS)``.

    Returns:
        KerrMedium: The medium, its constants float32 and contiguous, on the
            device unless one row.
    """
    host = np.asarray(constants, np.float32).reshape(-1, KERR_CONSTANTS)
    return KerrMedium(V, host if len(host) == 1 else cp.asarray(host))


def _module(code: str, defines: dict, names: tuple = LINE_KERNELS) -> cp.RawModule:
    """Return the fused-axis module of a source, its -D options and line kernels."""
    return cp.RawModule(
        code=code,
        options=(*NVRTC_OPTIONS, *(f"-D{k}={v}" for k, v in defines.items())),
        name_expressions=[f"{name}<{form}>" for name in names for form in PART_FORMS],
    )


def _line_kernels(module: cp.RawModule, name: str, smem: int) -> tuple:
    """Return kernel ``name`` for a line and for a grid's, by ``part is not None``."""
    forms = tuple(module.get_function(f"{name}<{form}>") for form in PART_FORMS)
    for kernel in forms:
        kernel.max_dynamic_shared_size_bytes = smem
    return forms


def radices(n: int, slots: int) -> tuple:
    """Return the stage radices of a length: slots each, then what is left over."""
    whole, rest = divmod(n.bit_length() - 1, slots.bit_length() - 1)
    return (slots,) * whole + ((1 << rest,) if rest else ())


def _padded(n: int) -> int:
    """Floats of one shared-memory plane of a line, padded against bank conflicts."""
    return n + (n >> PAD_SHIFT)


def _line_bytes(n: int) -> int:
    """Shared-memory bytes one line of n takes in a pass."""
    return PLANES * _padded(n) * FLOAT_BYTES


class FusedAxisKernels:
    """line_pass and col_pass for lines or columns of one length.

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds, a power of 2 from 2 to 16.
        tile (int): Columns per col_pass block.
        min_blocks (int): col_pass blocks an SM is asked to hold at once.
    """

    def __init__(self, n: int, slots: int, tile: int, min_blocks: int) -> None:
        self.n, self.slots, self.tile = n, slots, tile
        self.line_smem = _line_bytes(n)
        self.col_smem = self.line_smem * tile
        nonlinear = templating.fill_types(
            templating.expand_v_blocks(
                templating.NONLINEAR_SOURCE.read_text(), KERNEL_DECL
            ),
            np.complex64,
            "CUDA",
        ) + templating.chi_source(np.complex64, "CUDA", kernel=False)
        defines = {
            "N_": n,
            "E_": slots,
            "C_": tile,
            "COL_MINB_": min_blocks,
            "RADICES_": ",".join(map(str, radices(n, slots))),
            "SPAD_": _padded(n),
            "PAD_SHIFT_": PAD_SHIFT,
            "KERR_CONSTANTS_": KERR_CONSTANTS,
            "SWEEP_": 0,
            "GRID_": 0,
            "PAIR_": 0,
            "POLARITON_": 0,
            "PAIR_CONSTANTS_": PAIR_CONSTANTS,
        }
        self._code = nonlinear + FUSED_AXIS_SOURCE.read_text()
        self._defines = defines
        self._tried: set = set()
        module = _module(self._code, defines)
        self.line = _line_kernels(module, "line_pass", self.line_smem)
        self.line_chi = _line_kernels(module, "line_pass_chi", self.line_smem)
        self.col = module.get_function("col_pass")
        self.col.max_dynamic_shared_size_bytes = self.col_smem
        self.tw = cp.asarray(
            np.exp(-2j * np.pi * np.arange(n) / n).astype(np.complex64)
        )

    def _late_line(
        self, define: str, what: str, name: str = "line_pass", lines: int = 1
    ) -> tuple:
        """Return ``name`` built with ``define`` now, a line's and a grid's.

        Args:
            define (str): The -D option set to 1.
            what (str): What it steps, for the error.
            name (str): The kernel.
            lines (int): Lines a block of it holds.

        Raises:
            RuntimeError: After a build that raised: it is not tried again.
        """
        module = self._late_module(define, what, (name,))
        return _line_kernels(module, name, lines * self.line_smem)

    def _late_module(self, define: str, what: str, names: tuple) -> cp.RawModule:
        """Return the module built with ``define``, as ``_late_line`` takes it.

        Args:
            define (str): The -D option set to 1.
            what (str): What it steps, for the error.
            names (tuple): Its kernels that are templates.

        Raises:
            RuntimeError: After a build that raised: it is not tried again.
        """
        if (define, names) in self._tried:
            raise RuntimeError(f"the passes did not build for {what}")
        else:
            # only a build that raised comes back here
            self._tried.add((define, names))
        return _module(self._code, {**self._defines, define: 1}, names)

    @functools.cached_property
    def sweep_line(self) -> tuple:
        """line_pass built with SWEEP_ at a sweep's first step, a line's and a grid's."""
        return self._late_line("SWEEP_", "a sweep")

    @functools.cached_property
    def grid_line(self) -> tuple:
        """line_pass built with GRID_ at a grid medium's first step, likewise."""
        return self._late_line("GRID_", "a grid medium")

    @functools.cached_property
    def pair(self) -> tuple:
        """pair_pass, built at a coupled pair's first step, likewise."""
        return self._late_line("PAIR_", "a coupled pair", "pair_pass", COMPONENTS)

    @functools.cached_property
    def polariton_line(self) -> tuple:
        """polariton_pass, a steady one's and one's that opens a run, likewise."""
        return self._late_line("POLARITON_", "a driven pair", "polariton_pass")

    @functools.cached_property
    def polariton_column(self) -> Any:
        """polariton_col, built at a driven pair's first step."""
        module = self._late_module("POLARITON_", "a driven pair", ())
        kernel = module.get_function("polariton_col")
        kernel.max_dynamic_shared_size_bytes = self.col_smem
        return kernel

    def _medium_launch(self, nonlinear, lines: int, *, has_part: bool) -> tuple:
        """Return the kernel and the medium arguments line_pass launches with.

        Args:
            nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium.
            lines (int): Lines of the field.
            has_part (bool): Whether the step is a grid's (``part`` given).

        Returns:
            tuple: ``(kernel, medium arguments)``.

        Raises:
            TypeError: If ``nonlinear`` is none of the media.
        """
        f32 = np.float32
        match nonlinear:
            case ChiMedium():
                medium = (
                    nonlinear.table,
                    nonlinear.below,
                    f32(nonlinear.offset),
                    f32(nonlinear.step),
                    np.int32(nonlinear.table.shape[-1]),
                    np.int64(lines // nonlinear.below.size),
                    nonlinear.peak,
                )
                return self.line_chi[has_part], medium
            case GridKerrMedium():
                maps = (nonlinear.alpha, nonlinear.g, nonlinear.Isat)
                counts = tuple(np.int64(m.size // self.n) for m in maps)
                return self.grid_line[has_part], (*maps, *counts)
            case KerrMedium(constants=constants) if len(constants) == 1:
                # shared by the batch: alpha, g and Isat as arguments
                return self.line[has_part], tuple(constants[0])
            case KerrMedium(constants=constants):
                medium = (constants, np.uint32(lines // len(constants)))
                return self.sweep_line[has_part], medium
            case _:
                raise TypeError(
                    f"not a medium line_pass takes: {type(nonlinear).__name__}"
                )

    def line_pass(
        self,
        src,
        dst,
        P,
        nonlinear,
        *,
        part=None,
        W=None,
        pre_dz: float = 0.0,
        fwd_first: bool = False,
        inv: bool = False,
        dz: float = 0.0,
    ) -> None:
        """Run line_pass on every line of src into dst (src may be dst).

        Args:
            src (cp.ndarray): C-contiguous complex64, whole lines of n.
            dst (cp.ndarray): Same shape as src; may be src.
            P (cp.ndarray or None): The n values of the increment, ``(P - 1)/N``
                for a line, the columns factor for a grid; None for no step.
            nonlinear (KerrMedium, GridKerrMedium or ChiMedium): The medium; its V a flat
                float32 potential of whole lines, line l reading its line
                l % (V.size // n), or None.
            part (cp.ndarray or None): A grid's col_pass output, of src's shape,
                whose transform is added to W times src's before P; None for a line.
            W (cp.ndarray or None): The n weights of src's transform with ``part``.
            pre_dz (float): Nonlinear step before the first transform; 0 skips it.
            fwd_first (bool): Forward transform first.
            inv (bool): Inverse transform after the multiply.
            dz (float): Nonlinear step after the inverse; 0 skips it.

        Raises:
            ValueError: If P comes without both transforms or with a pre_dz,
                which the step's ``+ src`` would skip, or part without W.
        """
        if P is not None and (pre_dz != 0.0 or not (fwd_first and inv)):
            raise ValueError("an increment P takes both transforms and no pre_dz")
        elif (part is None) != (W is None):
            raise ValueError("part and W go together")
        f32 = np.float32
        lines = src.size // self.n
        V = nonlinear.V
        kernel, medium = self._medium_launch(
            nonlinear, lines, has_part=part is not None
        )
        kernel(
            (lines,),
            (self.n // self.slots,),
            (
                src,
                dst,
                self.tw,
                np.uint64(0) if P is None else P,
                np.uint64(0) if part is None else part,
                np.uint64(0) if W is None else W,
                np.uint64(0) if V is None else V,
                np.int64(1 if V is None else V.size // self.n),
                f32(pre_dz),
                np.int32(fwd_first),
                np.int32(inv),
                f32(dz),
                *medium,
            ),
            shared_mem=self.line_smem,
        )

    def pair_pass(self, src, dst, P, medium, join, *, part=None, W=None) -> None:
        """Run a sub-step's line pass on every pair of lines of src into dst.

        Each component's line adds its increment, as ``line_pass`` with both
        transforms; then ``join`` steps the two together, point by point.

        Args:
            src (cp.ndarray): C-contiguous complex64 ``(*batch, 2, [ny,] n)``.
            dst (cp.ndarray): Same shape as src; may be src.
            P (cp.ndarray): Each component's n values of the increment, 2 n.
            medium (PairMedium): The pair's medium.
            join (PairJoin): The nonlinear step and the Rabi rotation.
            part (cp.ndarray or None): A grid's col_pass output; None for a line.
            W (cp.ndarray or None): Each component's n weights with ``part``, 2 n.
        """
        members = len(medium.constants)
        pairs = src.size // (COMPONENTS * self.n)
        null, f32 = np.uint64(0), np.float32
        maps = (medium.V, medium.V2)
        self.pair[part is not None](
            (pairs,),
            (COMPONENTS * self.n // self.slots,),
            (
                src,
                dst,
                self.tw,
                P,
                null if part is None else part,
                null if W is None else W,
                np.int32(pairs // members),
                *(null if V is None else V for V in maps),
                *(np.int64(1 if V is None else V.size // self.n) for V in maps),
                medium.constants,
                f32(join.dz),
                null if join.rotation is None else join.rotation,
                f32(join.dz2),
            ),
            shared_mem=COMPONENTS * self.line_smem,
        )

    def polariton_pass(
        self, src, dst, part, step, medium, join, kick, *, opens=False
    ) -> None:
        """Run a sub-step's line pass on every pair of lines of src into dst.

        Args:
            src (cp.ndarray): C-contiguous complex64 ``(*batch, 2, ny, n)``, the
                exciton then the cavity.
            dst (cp.ndarray): Same shape as src; may be src.
            part (cp.ndarray): ``(*batch, ny, n)``, the cavity's: polariton_col's
                output in, dst's transform along the lines out.
            step (PolaritonStep): The linear sub-step, its exciton's taken here.
            medium (PairMedium): The pair's medium.
            join (PairJoin): The nonlinear steps and rotations after it.
            kick (Kick): The drive's, between the join's rotations.
            opens (bool): Whether the pass opens a run: ``part`` is written only,
                and src has no increment to add.
        """
        lines = part.size // self.n
        null, f32 = np.uint64(0), np.float32
        maps = (medium.V, medium.V2)
        self.polariton_line[opens](
            (lines,),
            (self.n // self.slots,),
            (
                src,
                dst,
                part,
                self.tw,
                step.flat,
                np.uint32(step.flat.size),
                np.int32(lines // len(medium.constants)),
                *(null if V is None else V for V in maps),
                *(np.int64(1 if V is None else V.size // self.n) for V in maps),
                medium.constants,
                f32(join.dz),
                null if join.rotation is None else join.rotation,
                *(null if f is None else f for f in kick.profiles),
                *(
                    np.int64(1 if f is None else f.size // self.n)
                    for f in kick.profiles
                ),
                *(np.complex64(rate) for rate in kick.rates),
                null if join.rotation2 is None else join.rotation2,
                f32(join.dz2),
            ),
            shared_mem=self.line_smem,
        )

    def polariton_col(self, part, step) -> None:
        """Run polariton_col on every (n, nx) grid of part, in place.

        Args:
            part (cp.ndarray): The cavity's lines transformed, ``(*batch, n, nx)``.
            step (PolaritonStep): The linear sub-step, its cavity's taken here.
        """
        nx = part.shape[-1]
        self.polariton_column(
            (nx // self.tile, part.size // (self.n * nx)),
            (self.tile * self.n // self.slots,),
            (part, self.tw, step.P, np.int32(nx), np.uint32(step.flat.size)),
            shared_mem=self.col_smem,
        )

    def col_pass(self, A, out, rows) -> None:
        """Run col_pass on every (n, nx) grid of A into out.

        Args:
            A (cp.ndarray): C-contiguous complex64, last two axes (n, nx).
            out (cp.ndarray): Of A's shape, not A: IFFT(rows FFT(A)) down each column.
            rows (cp.ndarray): The increment's row factor, 1/N in it: n values, or n
                per component of a coupled pair, the grids taking them in turn.
        """
        nx = A.shape[-1]
        self.col(
            (nx // self.tile, A.size // (self.n * nx)),
            (self.tile * self.n // self.slots,),
            (A, out, self.tw, rows, np.int32(nx), np.int32(rows.size // self.n)),
            shared_mem=self.col_smem,
        )


def column_tiles(n: int, slots: int) -> tuple:
    """Return the ``COLUMN_TILES`` a col_pass block of length n may take here.

    Those whose threads and shared memory a block of the current device may
    take, widest first.

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds.
    """
    attributes = cp.cuda.Device().attributes
    return tuple(
        t
        for t in COLUMN_TILES
        if _line_bytes(n) * t <= attributes["MaxSharedMemoryPerBlockOptin"]
        and t * n // slots <= attributes["MaxThreadsPerBlock"]
    )


def pair_fits(n: int, slots: int) -> bool:
    """Whether a pair_pass block, a line of n per component, fits a block here.

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds.
    """
    attributes = cp.cuda.Device().attributes
    return (
        COMPONENTS * _line_bytes(n) <= attributes["MaxSharedMemoryPerBlockOptin"]
        and COMPONENTS * n // slots <= attributes["MaxThreadsPerBlock"]
    )


def kernels(n: int, slots: int, tile: int | None = None) -> FusedAxisKernels | None:
    """Return the kernels of length n on the current device, or None.

    None where the tile does not fit, or where they failed to build: the first
    call raises the failure, the next ones return None without building again.

    ``COLUMN_BLOCKS_PER_SM`` col_pass blocks per SM where they fit.

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds.
        tile (int or None): Columns per col_pass block, the tuner's
            (``cuda_tuning.slots``); None for the widest that fits, as lines
            and an untuned run take it.
    """
    device = cp.cuda.Device()
    key = (device.id, n, slots, tile)
    if key not in _KERNELS:
        tiles = column_tiles(n, slots)
        if tile is None:
            # The widest tile's kernels, shared with a call that names it.
            _KERNELS[key] = kernels(n, slots, tiles[0]) if tiles else None
        elif tile in tiles:
            per_sm = device.attributes["MaxSharedMemoryPerMultiprocessor"]
            fits = COLUMN_BLOCKS_PER_SM * _line_bytes(n) * tile <= per_sm
            min_blocks = COLUMN_BLOCKS_PER_SM if fits else 1
            # None until built: a build that raises is not tried again.
            _KERNELS[key] = None
            _KERNELS[key] = FusedAxisKernels(n, slots, tile, min_blocks)
        else:
            _KERNELS[key] = None
    return _KERNELS[key]
