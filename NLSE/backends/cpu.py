"""CPU backend implementation."""

import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property, partial
from typing import Any

import numpy as np
import numpy.typing as npt

from ..kernels import batching, cpu as kernels_cpu
from ..kernels.cpu import BLOCKED_AXES, _takes_factors, _takes_potential
from ..kernels.cpu_blocked import BlockedStep, _scratch
from ..kernels.cpu_line import LineStep
from ..kernels.cpu_spectral import Program, RK4Program, SpectralStep, holds
from . import cpu_fft, cpu_tuning, cpu_wisdom
from .backend import (
    NONLINEAR_SHARES,
    RUN_CACHE_SIZE,
    Backend,
    LinearStep,
    Method,
    Segment,
)

# Points along an axis of the smallest grid tune_cpu_step measures.
MIN_GRID_SIZE = 1

# Transformed axes of a line, and lines of a coupled pair.
LINE_AXES = 1
PAIR = 2

# NumPy kinds scipy.fft transformed in double whatever their width (5.0.0):
# bool, signed and unsigned integers.
DOUBLE_KINDS = "biu"

# Seconds of a native call; each opens and closes the mixed domain, 12 ms at
# 4096² against 38 a step (Ryzen 3 4100, 2026-12-22).
RUN_SECONDS = 0.5


class CPUPlan:
    """What the CPU backend builds for a transform: FFTW plans, and a blocked step.

    The forward and inverse plans are made on first use, once however many
    threads ask at once, for C-contiguous arrays of ``shape`` and ``dtype``,
    both on ``threads``.
    The plan also carries the way to the grid's blocked step, which is how
    ``kernels.linear_nonlinear_step`` and, for each plane of a stack of 2D
    fields, ``kernels.blocked_linear_step`` reach it, and the buffer of the
    complex64 step's increment (``increment_scratch``): the blocked step's
    once it has one, so that a field has one buffer, not two.

    Args:
        backend (CPUBackend):
            The backend, whose unblocked step the blocked one is measured against.
        shape (tuple): Array shape.
        axes (tuple): Axes to transform over.
        dtype (np.dtype): Array dtype.
        threads (int or None, optional):
            Threads the transforms split over, at most the core's pool's. None,
            read on first use: for one complex 2D field over both axes, its
            tuned count (``cpu_tuning.fft_threads``), read again once its blocked
            step is first asked for, which may tune it; for the others, the pool's.
        increment (np.ndarray or None, optional): complex64's buffer of the
            increment, of ``shape``, to share with steps of the grid that never
            run at once (the tuner's); by default mapped on the first step, until
            ``release``.
    """

    def __init__(
        self,
        backend: Backend,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        threads: int | None = None,
        increment: np.ndarray | None = None,
    ):
        self.backend = backend
        self.shape = tuple(shape)
        self.axes = axes
        self.dtype = np.dtype(dtype)
        self.threads = threads
        self._transforms: dict[bool, cpu_fft.NativeTransform] = {}
        self._planning = threading.Lock()
        self._increment = increment  # else mapped on the first step
        self._stepping = threading.Lock()  # one increment step at a time
        self._blocked: BlockedStep | None = None  # whose buffer it then takes
        self._count_pending = threads is None  # read again after the first tuning

    @property
    def forward(self) -> cpu_fft.NativeTransform:
        """The in-place forward transform."""
        return self._transforms.get(True) or self._planned(forward=True)

    @property
    def inverse(self) -> cpu_fft.NativeTransform:
        """The in-place inverse transform, unnormalized."""
        return self._transforms.get(False) or self._planned(forward=False)

    @cached_property
    def size(self) -> int:
        """Points transformed per transform: the inverse's 1/N."""
        return int(np.prod([self.shape[axis] for axis in self.axes]))

    @contextmanager
    def increment_scratch(self) -> Generator[np.ndarray]:
        """Hold the field-sized buffer of ``kernels.linear_increment_step``.

        The blocked step's, under its lock, once ``blocked_step`` has returned
        one; else mapped once (``cpu_blocked._scratch``), not per step, and
        held by one step at a time. Which of the two is read under this plan's
        lock, which ``blocked_step`` takes to hand the buffer over.

        Yields:
            np.ndarray: C-contiguous, of this plan's shape and dtype.
        """
        with self._stepping:
            step = self._blocked
            if step is None or not step.lends_increment:
                if self._increment is None:
                    self._increment = _scratch(1, self.shape, self.dtype)[0]
                yield self._increment
                return
        with step.held() as increment:
            assert increment is not None, "a step that lends one maps it"
            yield increment

    def release(self) -> None:
        """Free the increments of the plan and of its blocked step, unless in use."""
        if self._stepping.acquire(blocking=False):
            try:
                self._increment = None
            finally:
                self._stepping.release()
        # Kept by the plan when a re-tuning settles on another step. Outside the
        # plan's lock, so that the two never nest.
        if self._blocked is not None:
            self._blocked.release()

    def _planned(self, forward: bool) -> cpu_fft.NativeTransform:
        """Plan one direction once, from the wisdom on disk where it has it."""
        with self._planning:
            if forward not in self._transforms:
                if self.threads is None:
                    self.threads = (
                        cpu_tuning.fft_threads(self.shape, self.dtype)
                        if self._blockable()
                        else cpu_fft.pool_threads()
                    )
                ndim = len(self.shape)
                layout = (
                    self.shape,
                    cpu_fft.contiguous_strides(self.shape),
                    tuple(axis % ndim for axis in self.axes),
                )
                self._transforms[forward] = cpu_wisdom.planned(
                    layout, self.dtype, forward, self.threads
                )
            return self._transforms[forward]

    def _blockable(self) -> bool:
        """Whether this is one complex 2D field transformed over both axes."""
        return len(self.shape) == len(BLOCKED_AXES) and self._planes_blockable()

    def _planes_blockable(self) -> bool:
        """Whether this is complex 2D fields, one or a stack, transformed plane by plane."""
        return (
            len(self.shape) >= len(BLOCKED_AXES)
            and tuple(self.axes) == BLOCKED_AXES
            and self.dtype.kind == "c"
        )

    def blocked_step(self) -> BlockedStep | SpectralStep | None:
        """Return the blocked step for this grid, or None to take the unblocked one.

        A stack's plan returns its planes' step, and neither shares its buffer
        with it nor reads its thread count: its transforms span the stack.

        Returns:
            BlockedStep, SpectralStep or None:
                None for anything but complex 2D fields, one or a stack,
                transformed over their last two axes, and wherever
                ``cpu_tuning.blocked_step`` says so.
        """
        if not self._planes_blockable():
            return None
        grid = self.shape[-len(BLOCKED_AXES) :]
        step = cpu_tuning.blocked_step(self.backend, grid, self.dtype)
        if not self._blockable():
            return step
        elif self._count_pending:
            self._take_tuned_count()
        if isinstance(step, BlockedStep) and self._blocked is not step:
            with self._stepping:
                self._blocked, self._increment = step, None  # its buffer from now
        return step

    def _take_tuned_count(self) -> None:
        """Drop the transforms planned before the grid's count was tuned, once tuned.

        While another process tunes the grid, its count is not cached yet: asked
        for again at a later step, once the grid has settled.
        """
        if cpu_tuning.awaits_tuning(self.shape, self.dtype):
            return  # on the pool's count until the other process caches its own
        with self._planning:
            self._count_pending = False
            if self.threads is not None and self.threads != cpu_tuning.fft_threads(
                self.shape, self.dtype
            ):
                self._transforms.clear()
                self.threads = None  # planned again on first use, on the tuned count


class SpectralStepper:
    """A split-step or RK4 segment on the library's transforms, in place.

    A batch's grids run one after the other, a call each, its lines side by side
    in one call, each member on its own constants.

    Args:
        step (SpectralStep or LineStep): The grid's, or the segment's lines'.
        segment (Segment): The segment opened, which ``_spectral_members`` takes.
        members (list): From ``_spectral_members``.
    """

    def __init__(
        self, step: SpectralStep | LineStep, segment: Segment, members: list
    ) -> None:
        self._step: Any = step
        self._shape = segment.field.shape
        self._members = members
        self._programs: dict[tuple, Program | RK4Program | None] = {}
        self.retarget(segment)

    @property
    def steps(self) -> bool:
        """Whether it steps the segment as last given: its linear part separates."""
        return self._program is not None

    def advance(
        self, field: np.ndarray, n_steps: int, *, opening: bool, closing: bool
    ) -> np.ndarray | None:
        """Run the segment's next n_steps whole steps on field, as ``Stepper.advance``.

        Returns:
            np.ndarray or None: The field, modified in place; None, nothing run, where
            it is not one the step takes, ``retarget`` was given a linear part
            that does not separate or there is no memory for the step's buffers.

        Raises:
            ValueError: If n_steps is below 1 or past the steps left.
            MemoryError: If the buffers went after a member of the batch stepped.
        """
        if not 1 <= n_steps <= self._left:
            raise ValueError(f"a run of {n_steps} steps with {self._left} left")
        elif self._program is None or not _steps_in_place(
            field, self._shape, self._step.dtype
        ):
            return None
        program, half = self._program, self._merged_half
        if isinstance(program, RK4Program):
            take = partial(self._step.rk4, program=program)
        else:
            program = replace(
                program,
                opening=program.opening + (half if opening else 0.0),
                closing=(program.closing[0], -half if closing else 0.0),
            )
            take = partial(self._step.run, program=program)
        if isinstance(self._step, LineStep):
            take(field, n_steps=n_steps)
            self._left -= n_steps
            return field
        planes = field.reshape(-1, *self._step.shape)
        for i, (V, medium) in enumerate(self._members):
            try:
                take(planes[i], V=V, medium=medium, n_steps=n_steps)
            except MemoryError:
                if i > 0:
                    raise
                return None
        self._left -= n_steps
        return field

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, as ``Stepper.retarget``."""
        key = (segment.delta_z, segment.merged)
        if key not in self._programs:
            build = _rk4_program if segment.method is Method.RK4 else _spectral_program
            self._programs[key] = build(segment, self._step)
            if len(self._programs) > RUN_CACHE_SIZE:
                del self._programs[next(iter(self._programs))]
        self._program = self._programs[key]
        self._merged_half = segment.delta_z / 2 if segment.merged else 0.0
        self._left = segment.n_steps


def _steps_in_place(field: Any, shape: tuple, dtype: np.dtype) -> bool:
    """Whether the native passes can step ``field`` where it is, by raw address."""
    return (
        field.shape == shape
        and field.dtype == dtype
        and field.flags.c_contiguous
        and field.flags.writeable
    )


def _spectral_members(segment: Segment, axes: int) -> list | None:
    """Return each member's potential and constants, or None for the solver's own steps.

    Args:
        segment (Segment): What the solver offers.
        axes (int): Its transformed axes, the field's last: a grid's or a line's.

    Returns:
        list of tuple or None: ``(V, (alpha, g, Isat))`` per grid or line of the
            segment's, in its order: V of that shape or None, floats, a pair's as
            ``LineStep`` takes them. None where the segment is not split or RK4
            steps of complex fields through a Kerr medium of one value a constant
            a field, or is a line's RK4 steps or a grid's coupled ones.
    """
    field, pair = segment.field, segment.coupling
    others = (segment.nl_response, segment.drive, segment.chi, segment.hankel)
    if (
        segment.method not in (Method.SPLIT_STEP, Method.RK4)
        or segment.splitting not in NONLINEAR_SHARES
        or (segment.method is Method.RK4 and axes == LINE_AXES)
        or (pair is not None and axes != LINE_AXES)
        or any(other is not None for other in others)
        or field.dtype not in cpu_fft.PRECISIONS
        or not _steps_in_place(field, field.shape, field.dtype)
    ):
        return None
    params = (segment.alpha_half, segment.g, segment.Isat)
    if pair is None:
        return _member_media(field, segment.V_scaled, params, axes)
    omega = pair.omega / 2  # as CNLSE._split_step hands rabi_coupling
    params += (pair.g12, pair.Isat, omega)
    second = (pair.alpha_half, pair.g, pair.Isat, pair.g21, segment.Isat, omega)
    firsts = _member_media(field[..., 0, :], segment.V_scaled, params, axes)
    seconds = _member_media(field[..., 1, :], pair.V_scaled, second, axes)
    if firsts is None or seconds is None:
        return None
    return [line for lines in zip(firsts, seconds, strict=True) for line in lines]


def _member_media(field: np.ndarray, V: Any, params: tuple, axes: int) -> list | None:
    """Return ``(V, params)`` of each grid or line of ``field``, V its own, floats.

    None where a parameter varies over the grid or does not broadcast, or V is not
    one the native steps read.
    """
    batch = field.shape[:-axes]
    try:
        if batching.batch_depth(params, field.shape) > len(batch):
            return None  # one varies over the grid
        columns = [batching.member_values(p, field.shape, len(batch)) for p in params]
        potentials = [
            batching.member_grid(V, field.shape, i) for i in np.ndindex(*batch)
        ]
    except ValueError:  # one that does not broadcast against the field
        return None
    grid = field[(0,) * len(batch)]
    if V is not None and not all(_takes_potential(own, grid) for own in potentials):
        return None
    media = [tuple(map(float, medium)) for medium in zip(*columns, strict=True)]
    return list(zip(potentials, media, strict=True))


def _linear_factors(linear: LinearStep, step: SpectralStep | LineStep) -> Any:
    """Return what ``step`` reads of one linear sub-step, or None where it cannot."""
    if not linear.unnorm_ifft:
        return None
    elif isinstance(step, LineStep) and not linear.built:
        return None  # a copy of another's array would miss its refills
    elif isinstance(step, LineStep):
        own = linear.propagator
        takes = own.shape == step.shape and own.dtype == step.dtype
        return step.ordered(np.ascontiguousarray(own)) if takes else None
    else:
        factors = linear.factors
        if factors is None:
            return None
        takes = _takes_factors(factors, step.shape, step.dtype)
        return factors if takes else None


def _spectral_program(
    segment: Segment, step: SpectralStep | LineStep
) -> Program | None:
    """Return what one of the segment's steps does, a merged run's bracket aside.

    Consecutive nonlinear steps are one where they compose exactly, the
    medium lossless.

    Args:
        segment (Segment): A segment ``_spectral_members`` takes.
        step (SpectralStep or LineStep): The stepper's.

    Returns:
        Program or None: None where a sub-step has no factors the step takes.
    """
    linear = segment.linear()
    factors = tuple(_linear_factors(sub, step) for sub in linear)
    if any(own is None for own in factors):
        return None
    before, after = NONLINEAR_SHARES[segment.splitting]
    follows = [sub.delta_z for sub in linear[1:]] + [linear[0].delta_z]
    lengths = tuple(
        (after * sub.delta_z, before * following)
        for sub, following in zip(linear, follows, strict=True)
    )
    rates = [segment.alpha_half]
    if segment.coupling is not None:
        rates += [segment.coupling.alpha_half, segment.coupling.omega]
    if all(np.all(rate == 0) for rate in rates) and not np.iscomplexobj(
        segment.V_scaled
    ):
        lengths = tuple((first + second, 0.0) for first, second in lengths)
    return Program(
        factors,
        lengths,
        before * linear[0].delta_z,
        (after * linear[-1].delta_z, 0.0),
    )


def _rk4_program(segment: Segment, step: SpectralStep) -> RK4Program | None:
    """Return the segment's RK4 step, or None where its operator does not separate."""
    (linear,) = segment.linear()
    terms = None if linear.increments is None else linear.increments()
    if terms is None:
        return None
    # Each is over its own axis's length: over the other's too, an exact power of 2.
    (along_y, along_x), (ny, nx) = terms, step.shape
    return RK4Program((along_y / nx, along_x / ny), segment.delta_z)


class CPUBackend(Backend):
    """CPU backend using NumPy, and FFTW in the native core for transforms.

    Steps a split-step or RK4 segment of uncoupled 2D fields natively on the
    grids a ``SpectralStep`` holds, and the split step of lines, alone or coupled
    in pairs, a line to a thread (``open_segment``). Declares two blocked entry
    points, taken where ``cpu_tuning`` measured a gain for the 2D grid: the split
    step (``has_linear_nonlinear_step``) and, plane by plane, the linear step
    alone (``has_blocked_linear_step``) for coupled, batched, non-local and
    chi(I) runs, which tune the grid on their first run too. Otherwise the
    transform is driven from Python and the native kernels are already
    single-pass, so there is no launch overhead to amortize.

    It does skip the inverse transform's normalization: FFTW's inverse
    is unnormalized, and the pre-normalized propagator carries the 1/N.

    FFTW is built from source with its SIMD codelets (``native/cpu/fftw.cmake``),
    which is where it beats ``scipy.fft`` (docs/optimization-log.md).
    """

    supports_unnormalized_ifft = True

    # Taken where the grid was measured to gain from it (cpu_tuning).
    has_linear_nonlinear_step = True
    has_blocked_linear_step = True

    run_seconds = RUN_SECONDS

    @property
    def name(self) -> str:
        return "CPU"

    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> np.ndarray:
        """Allocate a field array."""
        return np.zeros(shape, dtype=dtype)

    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> np.ndarray:
        """Allocate a real field array."""
        return np.zeros(shape, dtype=dtype)

    def scaled_field(self, array: np.ndarray, factors: np.ndarray) -> np.ndarray:
        """Return ``factors * array``, multiplied as real numbers in one pass."""
        scaled = np.empty(array.shape, array.dtype)
        real = factors.dtype
        np.multiply(array.view(real), factors, out=scaled.view(real))
        return scaled

    def broadcast_field(
        self, array: np.ndarray, batch: tuple, grid_rank: int
    ) -> np.ndarray:
        """Return numpy's broadcast of the field to ``(*batch, *grid)``, copied."""
        grid = array.shape[array.ndim - grid_rank :]
        return np.broadcast_to(array, (*batch, *grid)).copy()

    def to_numpy(self, array: np.ndarray) -> np.ndarray:
        """Already numpy, return as-is."""
        return array

    def from_numpy(self, array: np.ndarray) -> np.ndarray:
        """Convert to contiguous array."""
        return np.ascontiguousarray(array)

    def increment_grid(self, lead: tuple, planes: tuple, dtype: np.dtype) -> Any:
        """Return ``P - 1``, multiplied out on the native pool."""
        rows, columns, _ = planes[0]
        grids = np.empty((len(planes), rows.size, *columns.shape), dtype)
        for index, factors in enumerate(planes):
            contiguous = map(np.ascontiguousarray, factors)
            kernels_cpu.increment_grid(grids, index, *contiguous)
        return grids.reshape(*lead, rows.size, *columns.shape)

    def _build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> list:
        """Make the plan for transforms of ``shape`` and ``dtype`` over ``axes``.

        FFTW_MEASURE times candidates on first use, on scratch of its own, so
        ``array`` is never touched; what it learns is kept on disk
        (``cpu_wisdom``), so a later process plans in milliseconds.

        Args:
            shape (tuple): Array shape.
            axes (tuple): Axes to transform over.
            dtype (np.dtype): Array dtype.
            array (np.ndarray or None):
                The array that will be transformed. Unused: accepted so that
                every backend is built the same way.

        Returns:
            list: A ``CPUPlan``, in the one-element list every backend returns.
        """
        return [CPUPlan(self, shape, axes, dtype)]

    def fft(self, array: np.ndarray, plan: list) -> np.ndarray:
        """Transform forward, in place where ``array`` allows it."""
        return self._transformed(array, plan[0], True, False)

    def ifft(self, array: np.ndarray, plan: list, normalize: bool = True) -> np.ndarray:
        """Transform back, in place where ``array`` allows it, 1/N included if asked.

        The native inverse is unnormalized, so ``normalize=False`` skips a
        pass rather than changing a convention: the propagator carries 1/N.
        """
        return self._transformed(array, plan[0], False, normalize)

    def _transformed(
        self, array: np.ndarray, plan: CPUPlan, forward: bool, normalize: bool
    ) -> np.ndarray:
        """Transform as ``scipy.fft`` with ``overwrite_x`` did in 5.0.0.

        A writeable complex64 or complex128 array is overwritten and returned,
        through a C-contiguous copy written back where FFTW cannot take it
        (strided, Fortran-ordered, misaligned); any other array is left alone
        and a new complex array returned, in scipy's dtype. What FFTW's
        builds do not take -- another precision, an empty array, axes scipy
        refuses -- goes to ``scipy.fft``, which returns or raises as it did.
        """
        if not _fftw_takes(array, plan.axes):
            return _scipy_transformed(array, plan.axes, forward, normalize)
        overwritable = array.dtype in cpu_fft.PRECISIONS and array.flags.writeable
        if overwritable and array.flags.c_contiguous and array.flags.aligned:
            field = array
        else:
            field = np.array(array, dtype=_complex_dtype(array.dtype), order="C")
        if field.shape == plan.shape and field.dtype == plan.dtype:
            native = plan
        else:
            native = self.build_fft(field.shape, plan.axes, field.dtype)[0]
        if forward:
            native.forward(field)
        else:
            native.inverse(field)
        if normalize:
            field *= 1 / native.size
        if overwritable and field is not array:
            array[...] = field
            return array
        else:
            return field

    def exp(self, array: Any) -> Any:
        """Exponentiate without leaving this backend."""
        return np.exp(array)

    def open_segment(self, segment: Segment) -> SpectralStepper | None:
        """Open split or RK4 steps of uncoupled 2D fields, or split steps of lines.

        Lines may be coupled in pairs. None where the grid has no ``SpectralStep``
        (``cpu_tuning.blocked_step``), where the lines' race went to the solver's
        steps (``cpu_tuning.line_threads``), and for every other segment: the solver
        steps those.
        """
        axes, dtype = segment.transform_axes, segment.field.dtype
        grid = segment.field.shape[-axes:]
        # Before a grid is tuned: RK4 would wait for a split step it does not take.
        if axes not in (LINE_AXES, len(BLOCKED_AXES)) or not holds(grid):
            return None
        members = _spectral_members(segment, axes)
        if members is None:
            return None
        elif axes == LINE_AXES:
            components = 1 if segment.coupling is None else PAIR
            step = self._line_step(*grid, dtype, members, components)
        else:
            step = cpu_tuning.blocked_step(self, grid, dtype)
        if not isinstance(step, SpectralStep | LineStep):
            return None
        stepper = SpectralStepper(step, segment, members)
        return stepper if stepper.steps else None

    def _line_step(
        self, nx: int, dtype: np.dtype, lines: list, components: int
    ) -> LineStep | None:
        """Return the step of a segment's lines, or None for the solver's own steps."""
        shape = (len(lines) // components, components, nx)
        threads = cpu_tuning.line_threads(self, shape, dtype)
        if threads is None:
            return None
        try:
            return LineStep(nx, dtype, lines, threads, components)
        except MemoryError:  # for its scratch: the solver's steps need less
            return None

    def release_run_buffers(self, plans: list) -> None:
        """Free the field-sized buffers of a finished run's plans and steps.

        The steps and plans are the process's, kept for later runs; their
        field-sized buffers go.
        """
        for plan in plans:
            plan.release()
            grid = plan.shape[-len(BLOCKED_AXES) :]
            step = cpu_tuning.settled_step(grid, plan.dtype)
            if step is not None:
                step.release()

    @property
    def kernels(self) -> Any:
        """Return CPU kernels module."""
        return kernels_cpu

    def supports_double_precision(self) -> bool:
        """CPU always supports double precision."""
        return True


def tune_cpu_step(
    shape: tuple, dtype: npt.DTypeLike = np.complex64, force: bool = False
) -> dict | None:
    """Measure whether, and how, the CPU step should be blocked on a grid.

    What a run does the first time it meets a grid, callable ahead of it:
    the unblocked step is timed against blocked ones and the fastest kept in
    the cache directory, for every later run on this machine.

    Args:
        shape (tuple): ``(NY, NX)`` of the field.
        dtype (npt.DTypeLike): complex64 or complex128.
        force (bool): Measure again even where the cache holds a fresh entry.

    Returns:
        dict or None: ``rows``, ``threads``, ``pad_bytes`` (its column-pass scratch
            rows' pad), ``tile`` (the rows its gather reads each column by, one
            of ``cpu_blocked.TILES``) and ``streamed`` (whether its column pass
            stores past the caches) of the blocked step, all None where the
            unblocked one is faster; ``fft_threads``, the threads its 2D transforms
            split over, the unblocked step's fastest on a pool of this size (the
            pool's own size where none was measured on one); ``unblocked_ms`` and
            ``blocked_ms``, the best per-step times of the unblocked and blocked
            steps; ``control_drift``, how far the unblocked step's time moved
            between the measurement's start and end (past
            ``cpu_tuning.CONTROL_DRIFT``, the entry is not cached);
            ``timestamp``. None, measuring nothing, while another process
            tunes (it holds ``cpu_blocking.lock`` in the cache directory): call
            again once it is done. None too where memory runs out.

    Raises:
        ValueError: If ``shape`` is not two positive sizes or ``dtype`` not complex.
    """
    grid = tuple(int(n) for n in shape)
    width = np.dtype(dtype)
    if len(grid) != len(BLOCKED_AXES) or min(grid) < MIN_GRID_SIZE:
        raise ValueError(f"shape must be (NY, NX), got {shape}")
    if width not in (np.complex64, np.complex128):
        raise ValueError(f"dtype must be complex64 or complex128, got {width}")
    return cpu_tuning.tune(CPUBackend(), grid, width, force)


def _complex_dtype(dtype: np.dtype) -> np.dtype | None:
    """Return the complex dtype ``scipy.fft`` transformed ``dtype`` in (5.0.0).

    Bools and integers in double, whatever their width; float16 in single;
    every other dtype at its own width; None where NumPy has no complex
    type for it (strings), which scipy converts as it can.
    """
    if dtype.kind in DOUBLE_KINDS:
        return np.dtype(np.complex128)
    try:
        return np.result_type(dtype, np.complex64)
    except TypeError:
        return None


def _fftw_takes(array: np.ndarray, axes: tuple) -> bool:
    """Whether FFTW transforms ``array`` over ``axes``.

    It does in a precision it is built for, with at least one point, over
    at least one axis, in range and distinct; scipy.fft takes the rest.
    """
    ndim = array.ndim
    if _complex_dtype(array.dtype) not in cpu_fft.PRECISIONS or array.size == 0:
        return False
    if not axes:
        return False  # scipy.fft returns the array
    if not all(-ndim <= axis < ndim for axis in axes):
        return False
    return len({axis % ndim for axis in axes}) == len(axes)


def _scipy_transformed(
    array: np.ndarray, axes: tuple, forward: bool, normalize: bool
) -> np.ndarray:
    """Transform with ``scipy.fft`` exactly as 5.0.0 did, for what FFTW does not take."""
    # Loaded at first use: scipy.fft slows the package's import.
    from scipy import fft as scipy_fft

    if forward:
        return scipy_fft.fftn(array, axes=axes, overwrite_x=True, workers=-1)
    return scipy_fft.ifftn(
        array,
        axes=axes,
        overwrite_x=True,
        workers=-1,
        norm="backward" if normalize else "forward",
    )
