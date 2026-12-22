"""CUPY backend implementation."""

import contextlib
import functools
import math
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from ..kernels import batching, templating
from ..kernels.templating import (
    INCREMENT_CALLBACK,
    INCREMENT_NONLINEAR_CALLBACK,
    INCREMENT_SEPARABLE_CALLBACK,
    INFO_WORDS,
    NONLINEAR_CALLBACK,
    SEPARABLE_CALLBACK,
    STORE_CALLBACKS,
    WRITE_INFO_KERNEL,
    WRITE_INFO_SOURCE,
    RabiPlacement,
    nonlinear_words,
    store_callbacks_source,
    v_suffix,
)
from ..utils import __CUPY_AVAILABLE__, say
from .backend import (
    NONLINEAR_SHARES,
    RUN_CACHE_SIZE,
    Backend,
    Coupling,
    Drive,
    Method,
    Segment,
    Timing,
)

if not __CUPY_AVAILABLE__:
    raise ImportError("CuPy is not available - cannot import CUPYBackend")

import cupy as cp
import cupyx.scipy.fft as _cufft
from cupyx.scipy.fftpack import get_fft_plan

from ..kernels import cupy_fused_axis as fa

# Rewrites a store callback's block. A launch rather than a host-to-device
# copy, which a CUDA graph capture forbids from pageable memory: Yoshida's
# sub-steps change the arguments within one captured step.
_WRITE_INFO = cp.RawKernel(WRITE_INFO_SOURCE, WRITE_INFO_KERNEL)
# What this module has warned about, each once a process, and the key of a
# failed fused-axis pass.
_WARNED: set = set()
FUSED_AXIS_FAILURE = "fused-axis failure"
# CompileException: NVRTC refused the source; RuntimeError: NVRTC, the
# driver or the runtime failed; OSError: the tuner's cache did;
# OutOfMemoryError: the passes' output field, where cuFFT's step fits.
FUSED_AXIS_ERRORS = (
    cp.cuda.compiler.CompileException,
    RuntimeError,
    OSError,
    cp.cuda.memory.OutOfMemoryError,
)
# A grid's increment, (rows + offsets) columns: NLSE._separable_factors' three.
GRID_FACTORS = 3


class _CuFFTPlan:
    """cuFFT plan wrapper with .fft()/.ifft() API matching VkFFTApp.

    Carries one further plan per store callback asked for
    (fft_callbacks.cu): the propagator on the forward transform
    (``fft_propagate``) and the nonlinear step on the inverse one
    (``ifft_nonlinear``). One each, because a callback fires in both
    directions. Each is built on first use and reports whether it worked:
    the machinery needs nvrtc, a cuFFT that links LTO-IR, and a
    multi-dimensional plan. At complex64 the inverse's output is an
    increment (``NLSE._steps_by_increment``), its callbacks adding it to the
    field, and the plan holds its one field-sized buffer (``increment``).
    """

    __slots__ = (
        "_axes",
        "_bound",
        "_dtype",
        "_fused",
        "_increment",
        "_off",
        "_plan",
        "_refused",
        "_shape",
    )

    def __init__(self, a: Any, axes: tuple) -> None:
        self._plan = get_fft_plan(a, axes=axes, value_type="C2C")
        self._axes = axes
        self._shape = a.shape
        self._dtype = a.dtype
        # Callback symbol -> (plan carrying it, block it reads its arguments
        # through), and -> the words that block holds.
        self._fused: dict = {}
        self._bound: dict = {}
        # Every callback ruled out for this plan, for good: its axes are not
        # the ones a flat offset describes.
        self._off = False
        # Callbacks tried once and found wanting. Per symbol, so that one cuFFT
        # refuses costs its own pass and leaves the others fused.
        self._refused: set = set()
        self._increment: Any = None

    @property
    def increment(self) -> Any:
        """Return the buffer an increment is transformed in, of the plan's shape.

        Made at a run's first step that asks, before ``execute_loop`` captures
        one, and freed when the run ends (``release_increment``): no step
        allocates, and no run keeps a field-sized buffer past its end.
        """
        increment = self._increment
        # None until a step has made it.
        if increment is None:
            # From the default stream's arena: each loop's side stream is new.
            with cp.cuda.Stream.null:
                increment = cp.empty(self._shape, self._dtype)
            self._increment = increment
        return increment

    def release_increment(self) -> None:
        """Hand the increment's buffer back to the pool; a later step makes another.

        cuFFT's own work area is no reason to keep it: 0 bytes for these
        plans, 1024^2 to 4096^2, batch 1 and 8 (RTX 3050, cuFFT of CUDA 13.2).
        """
        self._increment = None

    @property
    def grid_rank(self) -> int:
        """Return how many trailing axes of the field the plan transforms."""
        return len(self._axes)

    def fft(self, a: Any, out: Any) -> Any:
        """Forward FFT (unnormalized, raw cuFFT). Graph-capture safe."""
        self._plan.fft(a, out, cp.cuda.cufft.CUFFT_FORWARD)
        return out

    def fft_propagate(self, a: Any, out: Any, propagator: Any) -> bool:
        """Forward FFT with the propagator multiply folded into its store.

        Args:
            a (cp.ndarray): Field to transform.
            out (cp.ndarray):
                Where the transform lands, ``a`` itself for an in-place step.
            propagator (cp.ndarray):
                Propagator to apply, of the field's shape or of the block a batch
                of fields shares.

        Returns:
            bool: Whether it happened. ``False`` leaves ``out`` untouched, and the
                caller owes both the transform and the multiply.

        """
        batched = self._callback_kind(a, propagator)
        if batched is None:
            return False
        symbol = STORE_CALLBACKS[batched]
        if not self._callback_plan(symbol):
            return False
        words = (propagator.data.ptr, propagator.size)
        self._transform(symbol, words, a, out, cp.cuda.cufft.CUFFT_FORWARD)
        return True

    def fft_propagate_separable(
        self, a: Any, out: Any, rows: Any, columns: Any, offsets: Any = None
    ) -> bool:
        """Forward FFT with a propagator of one factor per axis in its store.

        Args:
            a (cp.ndarray):
                Field to transform, of ``rows.size`` rows of ``columns.size``.
            out (cp.ndarray):
                Where the transform lands, ``a`` itself for an in-place step.
            rows (cp.ndarray): Factor of each row, 1D, over every row of a batch.
            columns (cp.ndarray): Factor of each column, 1D.
            offsets (cp.ndarray or None): Offset of each column, 1D: the
                increment ``(rows + offsets) columns`` in place of the product
                (``NLSE._separable_factors``).

        Returns:
            bool: Whether it happened. ``False`` leaves ``out`` untouched, and the
                caller owes the transform and the multiply.

        """
        if a.shape != self._shape or a.dtype != self._dtype:
            return False
        if not a.flags.c_contiguous:
            return False
        per_column = (columns,) if offsets is None else (columns, offsets)
        # Read by index from their first element, so contiguous or not at all.
        for factor in (rows, *per_column):
            if factor.dtype != a.dtype or factor.ndim != 1:
                return False
            if not factor.flags.c_contiguous:
                return False
        if any(f.size != a.shape[-1] for f in per_column):
            return False
        if rows.size * columns.size != a.size:
            return False
        if offsets is None:
            symbol = SEPARABLE_CALLBACK
        else:
            symbol = INCREMENT_SEPARABLE_CALLBACK
        if not self._callback_plan(symbol):
            return False
        words = (rows.data.ptr, *(f.data.ptr for f in per_column), columns.size)
        self._transform(symbol, words, a, out, cp.cuda.cufft.CUFFT_FORWARD)
        return True

    def ifft_add(self, a: Any, field: Any) -> bool:
        """Unnormalized inverse FFT of an increment, added to the field in its store.

        Args:
            a (cp.ndarray): The increment's transform, transformed in place.
            field (cp.ndarray): Of ``a``'s shape and dtype, the sum written to it.

        Returns:
            bool: Whether it happened. ``False`` leaves both untouched, and the
                caller owes the transform and the sum.
        """
        if a.shape != self._shape or a.dtype != self._dtype:
            return False
        if field.shape != a.shape or field.dtype != a.dtype:
            return False
        # The callback reads the field by the transform's flat offset.
        if not (a.flags.c_contiguous and field.flags.c_contiguous):
            return False
        if not self._callback_plan(INCREMENT_CALLBACK):
            return False
        words = (field.data.ptr,)
        self._transform(INCREMENT_CALLBACK, words, a, a, cp.cuda.cufft.CUFFT_INVERSE)
        return True

    def ifft_nonlinear_ready(self, a: Any, V: Any) -> bool:
        """Whether ``ifft_nonlinear`` can take this field and potential.

        Builds the plan it needs on the first call that can.

        Args:
            a (cp.ndarray): Field about to be transformed.
            V (cp.ndarray or None): Pre-scaled potential, at the field's width.

        Returns:
            bool: True if ``ifft_nonlinear`` may be called with them.

        """
        if a.shape != self._shape or a.dtype != self._dtype:
            return False
        # The callback reads the field and the potential by one flat offset.
        if not a.flags.c_contiguous:
            return False
        if V is not None:
            if V.shape != a.shape or not V.flags.c_contiguous:
                return False
            # The callback reads the potential at the field's width.
            if V.dtype not in (self._dtype, np.finfo(self._dtype).dtype):
                return False
        return self._callback_plan(self._nonlinear_symbol(V))

    def _nonlinear_symbol(self, V: Any) -> str:
        """Return the nonlinear callback of this plan's fields and potential V.

        At complex64 the one that adds the increment first.
        """
        if self._dtype == np.complex64:
            return INCREMENT_NONLINEAR_CALLBACK + v_suffix(V)
        else:
            return NONLINEAR_CALLBACK + v_suffix(V)

    def ifft_nonlinear(
        self, a: Any, out: Any, V: Any, dz: Any, alpha: Any, g: Any, Isat: Any
    ) -> Any:
        """Unnormalized inverse FFT with the nonlinear step folded into its store.

        Call ``ifft_nonlinear_ready`` with the same field and potential first:
        this raises KeyError if the plan it needs was never built. At complex64
        ``a`` is an increment, transformed in place and added to ``out``, the
        field, before the step (``NLSE._steps_by_increment``).

        Args:
            a (cp.ndarray): Field to transform; at complex64 the increment's
                transform, not ``out``.
            out (cp.ndarray): Where the result lands, ``a`` itself for an
                in-place step; at complex64 the field, of ``a``'s shape.
            V (cp.ndarray or None): Pre-scaled potential, at the field's width.
            dz (float): Distance the nonlinear step advances by.
            alpha (float): Loss coefficient.
            g (float): Nonlinear interaction strength.
            Isat (float): Saturation intensity.

        Returns:
            cp.ndarray: ``out``.

        Raises:
            ValueError: At complex64, if ``out`` is ``a``: the store would read
                the field from the buffer the transform is writing.

        """
        # At complex128 ``out`` may be ``a``; at complex64 it may not.
        if self._dtype == np.complex64 and out.data.ptr == a.data.ptr:
            raise ValueError("at complex64 the increment's buffer is not the field")
        pointer = 0 if V is None else V.data.ptr
        words = nonlinear_words(
            pointer, self._dtype, dz=dz, alpha=alpha, g=g, Isat=Isat
        )
        if self._dtype == np.complex64:
            # In place: the store writes the field, the word after the step's.
            words, target = (*words, out.data.ptr), a
        else:
            target = out
        symbol = self._nonlinear_symbol(V)
        self._transform(symbol, words, a, target, cp.cuda.cufft.CUFFT_INVERSE)
        return out

    def _callback_kind(self, a: Any, propagator: Any):
        """Return which callback these two arrays need, or None for neither.

        Args:
            a (cp.ndarray): Field about to be transformed.
            propagator (cp.ndarray): Propagator to apply to it.

        Returns:
            bool or None:
                ``False`` for the callback that indexes the propagator directly,
                ``True`` for the one that wraps it around a batch, ``None`` when
                no callback describes the pair and the multiply has to stay a
                kernel.

        """
        if a.shape != self._shape or a.dtype != self._dtype:
            return None
        if propagator.dtype != a.dtype:
            return None
        # Both are read by flat offset, which says nothing about either unless
        # they are contiguous.
        if not (a.flags.c_contiguous and propagator.flags.c_contiguous):
            return None
        if propagator.shape == a.shape:
            return False
        # A batch sharing one propagator. It has to be exactly the trailing
        # block of the field, since a flat offset reduced by its size is only
        # the index into it if the strides agree.
        trailing = a.shape[a.ndim - propagator.ndim :]
        if propagator.ndim and propagator.shape == trailing:
            return True
        return None

    def _callback_plan(self, symbol: str) -> bool:
        """Build the plan carrying this callback, once, and say if there is one.

        Args:
            symbol (str): Name of the callback in fft_callbacks.cu.

        Returns:
            bool: Whether ``self._fused`` holds a plan for it.

        """
        if self._off or symbol in self._refused:
            return False
        if symbol in self._fused:
            return True
        # A callback reads its output by flat offset, so it describes the
        # transform only when the transformed axes are the fastest ones.
        if self._axes != tuple(range(-len(self._axes), 0)):
            self._off = True
            return False
        try:
            self._fused[symbol] = self._build_callback_plan(symbol)
        except Exception as exc:
            self._refused.add(symbol)
            say(
                f"NLSE: cuFFT cannot run the {symbol} store callback here "
                f"({type(exc).__name__}: {exc}); leaving what it would fold in "
                f"to a pass of its own."
            )
            return False
        return True

    def _build_callback_plan(self, symbol: str) -> tuple:
        """Build a plan whose store callback is ``symbol``, with its block.

        Args:
            symbol (str): Name of the callback in fft_callbacks.cu.

        Returns:
            tuple: ``(plan, info)``: a cupy.cuda.cufft.PlanNd for this plan's shape,
                carrying the callback, and the INFO_WORDS-word block it reads.

        """
        info = cp.zeros(INFO_WORDS, dtype=cp.uint64)
        # get_fft_plan measures a plan against an array; this one is a stand-in
        # for the fields the plan will see, and is freed on the way out.
        template = cp.empty(self._shape, dtype=self._dtype)
        with cp.fft.config.set_cufft_callbacks(
            cb_store=store_callbacks_source(self._dtype),
            cb_store_name=symbol,
            cb_store_data=info.data,
            cb_ver="jit",
        ):
            return get_fft_plan(template, axes=self._axes, value_type="C2C"), info

    def _transform(
        self, symbol: str, words: tuple, a: Any, out: Any, direction: int
    ) -> None:
        """Run the plan carrying ``symbol``, its block holding ``words``.

        The block is rewritten only when the words change, so a run whose
        arguments stay put records no write into its CUDA graph.

        Args:
            symbol (str): Callback whose plan to run; ``_callback_plan`` has built it.
            words (tuple): Up to INFO_WORDS integers for the block, zero-padded.
            a (cp.ndarray): Field to transform.
            out (cp.ndarray): Where the transform lands.
            direction (int): ``CUFFT_FORWARD`` or ``CUFFT_INVERSE``.

        """
        plan, info = self._fused[symbol]
        words = words + (0,) * (INFO_WORDS - len(words))
        if self._bound.get(symbol) != words:
            _WRITE_INFO((1,), (1,), (info, *(np.uint64(w) for w in words)))
            self._bound[symbol] = words
        plan.fft(a, out, direction)

    def ifft(self, a: Any, out: Any) -> Any:
        """Inverse FFT, normalized by 1/N, in place, as VkFFT's in-place app runs.

        Args:
            a (cp.ndarray): Field to transform, overwritten.
            out (cp.ndarray): ``a`` itself.

        Returns:
            cp.ndarray: ``a``.

        Raises:
            ValueError: If ``out`` is not ``a``: the result would not land there.
        """
        if out is not a:
            raise ValueError(
                "_CuFFTPlan.ifft transforms in place: pass the field as out too"
            )
        else:
            return _cufft.ifftn(a, axes=self._axes, overwrite_x=True, plan=self._plan)

    def ifft_unnorm(self, a: Any, out: Any) -> Any:
        """Inverse FFT without 1/N normalization (raw cuFFT).

        Used by linear_step where 1/N is absorbed into the propagator.
        """
        self._plan.fft(a, out, cp.cuda.cufft.CUFFT_INVERSE)
        return out


class CUPYBackend(Backend):
    """CUPY backend using CuPy and cuFFT.

    open_segment steps a complex64 1D or 2D segment in its own fused-axis
    passes (kernels/cupy_fused_axis.py). At complex64 either path steps by
    increment (``NLSE._steps_by_increment``). Every other step runs on cuFFT, and
    execute_loop captures it into a CUDA graph, which removes the launch
    overhead that fusion exists to amortize on the other GPU backends.

    The coupled and RK4 fusions below are declared all the same, because
    what they save is not launches but traffic. Reaching a one-component
    kernel with a two-component field means copying each component out and
    the result back, and starting an RK4 stage in place means copying the
    field into the stage buffer first. A CUDA graph replays those copies as
    faithfully as it replays the arithmetic.
    """

    has_linear_step = True
    supports_unnormalized_ifft = True
    has_linear_nonlinear_step = True
    takes_chi_segments = True
    takes_component_factors = True
    has_fused_rk4_stage_update = True
    has_fused_rk4_final_update = True
    has_fused_rk4_stage = True
    has_fused_coupled_split_step = True

    def __init__(self) -> None:
        """Start with no plan cached and the CUDA kernels not yet compiled."""
        super().__init__()
        self._cuda_kernels: Any = None

    @property
    def name(self) -> str:
        return "CUPY"

    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate array on GPU."""
        return cp.zeros(shape, dtype=dtype)

    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate real array on GPU."""
        return cp.zeros(shape, dtype=dtype)

    def broadcast_field(self, array: Any, batch: tuple, grid_rank: int) -> Any:
        """Return CuPy's broadcast of the field to ``(*batch, *grid)``, copied."""
        grid = array.shape[array.ndim - grid_rank :]
        return cp.broadcast_to(array, (*batch, *grid)).copy()

    def synchronize(self, array=None) -> None:
        """Wait for the null stream, which is where the kernels are queued."""
        cp.cuda.Stream.null.synchronize()

    @contextlib.contextmanager
    def timed(self):
        """Time with CUDA events as well as a wall clock.

        A wall clock times the queueing; the events time the work.

        Yields:
            Timing: Filled in on exit, ``device`` included.
        """
        timing = Timing()
        start_gpu, end_gpu = cp.cuda.Event(), cp.cuda.Event()
        start_gpu.record()
        start = time.perf_counter()
        try:
            yield timing
        finally:
            timing.wall = time.perf_counter() - start
            end_gpu.record()
            end_gpu.synchronize()
            timing.device = cp.cuda.get_elapsed_time(start_gpu, end_gpu) * 1e-3

    def to_numpy(self, array: Any) -> np.ndarray:
        """Transfer from GPU to CPU."""
        return cp.asnumpy(array)

    def from_numpy(self, array: np.ndarray) -> Any:
        """Transfer from CPU to GPU."""
        return cp.asarray(array, dtype=array.dtype)

    def _build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> list:
        """Build cuFFT plan for CUDA.

        Returns:
            list: List containing _CuFFTPlan instance (for consistency with CPU backend)

        """
        A = cp.zeros(shape, dtype=dtype)
        plan = _CuFFTPlan(A, axes=axes)
        return [plan]

    def release_run_buffers(self, plans: list) -> None:
        """Free the increment buffer of each of a finished run's plans.

        Waits for the device first: a run stopped inside ``execute_loop`` leaves
        launches queued on the buffer, and the pool would hand it out again.
        Frees them even where the wait raises (a run's sticky CUDA error).
        """
        held = [plan for plan in plans if plan._increment is not None]
        if not held:
            return
        try:
            _wait_for_devices({plan._increment.device.id for plan in held})
        finally:
            for plan in held:
                plan.release_increment()

    def fft(self, array: Any, plan: list) -> Any:
        """Perform forward FFT."""
        return plan[0].fft(array, array)

    def ifft(self, array: Any, plan: list, normalize: bool = True) -> Any:
        """Perform inverse FFT."""
        if normalize:
            return plan[0].ifft(array, array)
        return plan[0].ifft_unnorm(array, array)

    def fft_into(self, array: Any, out: Any, plan: list) -> Any:
        """Transform out of place: cuFFT writes ``out`` and reads ``array``."""
        return plan[0].fft(array, out)

    def norm(self, array: Any) -> float:
        """Reduce on the GPU; only the scalar comes back."""
        return float(cp.linalg.norm(array))

    def exp(self, array: Any) -> Any:
        """Exponentiate without leaving this backend."""
        return cp.exp(array)

    def open_segment(self, segment: Segment) -> "FusedAxisStepper | None":
        """Open a segment in the fused-axis passes, where they serve it; else None.

        A 2D sub-step is col_pass then line_pass, a 1D one a line_pass, each
        from real space to real space, adding the sub-step's increment
        (``NLSE._steps_by_increment``), each step's passes replayed by
        execute_loop. ``_fused_axis_args`` says what it serves.
        A pass that fails to build, launch or allocate hands the segment back
        too, after a warning, once a process: the field is only read, so cuFFT
        steps it as if never offered.

        Args:
            segment (Segment): The steps, and everything they read.

        Returns:
            FusedAxisStepper or None: The stepper, or None where cuFFT steps.
        """
        try:
            args = _fused_axis_args(segment, self)
            if args is None:
                return None
            _line, _column, ops, *_ = args
            if isinstance(ops[0], fa.PolaritonStep):
                return PolaritonStepper(self, segment, args)
            elif segment.coupling is not None:
                return PairStepper(self, segment, args)
            else:
                return FusedAxisStepper(self, segment, args)
        except FUSED_AXIS_ERRORS as e:
            _warn_fused_axis_failure(e)
            return None

    @property
    def kernels(self) -> Any:
        """Return CUDA C kernels, launched once per batch member where needed."""
        if self._cuda_kernels is None:
            from ..kernels.cupy_kernels import CUDAKernels

            self._cuda_kernels = CUDAKernels()
        return self._cuda_kernels

    def supports_double_precision(self) -> bool:
        """CUDA GPUs typically support double precision."""
        return True

    def execute_loop(self, step_fn: Any, n_iters: int) -> None:
        """Execute step_fn using CUDA graph capture/replay.

        One warmup iteration runs normally to prime cuFFT plans and
        JIT-compiled kernels. Then one iteration is captured into a
        CUDA graph, and the remaining iterations replay that graph.

        Args:
            step_fn (callable):
                One propagation step (in-place on pre-allocated GPU arrays).
            n_iters (int): Total number of iterations.

        """
        if n_iters < 3:
            for _ in range(n_iters):
                step_fn()
            return

        stream = cp.cuda.Stream(non_blocking=True)
        # A non-blocking stream does not wait for the null stream: without this
        # the first step would race the work queued before the loop, such as a
        # Strang half-step or the partial step that ends a segment.
        stream.wait_event(cp.cuda.get_current_stream().record())
        with stream:
            # Warmup: execute one step to prime cuFFT / lazy kernels
            step_fn()
            graph = _captured(stream, step_fn)
            # Replay the captured graph for the remaining iterations
            for _ in range(n_iters - 1):
                graph.launch(stream)
        stream.synchronize()


def _wait_for_devices(devices: set) -> None:
    """Wait for all work queued on each device of a set of ids."""
    for device in devices:
        cp.cuda.Device(device).synchronize()


def _captured(stream: Any, step_fn: Any) -> Any:
    """Return one call of step_fn captured on stream into a CUDA graph, not run.

    The capture ends on every path: while one is open, synchronizing the device
    is invalid (CUDA C++ Programming Guide, stream capture, "Prohibited and
    Unhandled Operations"), so every later call that does would fail.

    Args:
        stream (cp.cuda.Stream): The stream, current and not capturing.
        step_fn (callable): One propagation step.

    Returns:
        cp.cuda.graph.Graph: The step's graph.
    """
    stream.begin_capture()
    try:
        step_fn()
    except BaseException:
        _abandon_capture(stream)
        raise
    return stream.end_capture()


def _abandon_capture(stream: Any) -> None:
    """End the capture a raising step left open, its graph dropped.

    A step that broke the capture's rules has invalidated it, and ending it
    then raises: that error follows from the step's, which is the one raised.
    """
    try:
        stream.end_capture()
    except cp.cuda.runtime.CUDARuntimeError:
        pass  # invalidated by the step's failure, which the caller re-raises


def _warn_fused_axis_failure(error: Exception) -> None:
    """Warn, once a process, that a fused-axis pass failed and cuFFT steps."""
    if FUSED_AXIS_FAILURE not in _WARNED:
        _WARNED.add(FUSED_AXIS_FAILURE)
        warnings.warn(
            f"The fused-axis passes failed ({error}): cuFFT steps this segment, "
            "and any other they fail.",
            stacklevel=3,
        )


class FusedAxisStepper:
    """A segment the fused-axis passes step, a run of whole steps at a time.

    A run opens on a real-space field and closes on one, in this stepper's
    output, as are the fields between its steps. ``retarget`` swaps the step
    size, its propagators cached per step size.
    """

    def __init__(self, backend: "CUPYBackend", segment: Segment, args: tuple) -> None:
        """Open the segment: its kernels, medium and output field.

        Args:
            backend (CUPYBackend): Whose execute_loop steps the runs.
            segment (Segment): The steps, and everything they read.
            args (tuple): What ``_fused_axis_args`` returns for ``segment``.
        """
        self._backend = backend
        self._line, self._column, *_, medium = args
        self._medium = _device_medium(medium)
        self._out = cp.empty(segment.field.shape, cp.complex64)
        self._part = self._part_field(segment)
        self._open = False
        self._declined = False
        self._runs: dict = {}
        self._remember(segment, args)
        self.retarget(segment)

    def _part_field(self, segment: Segment) -> Any:
        """Return col_pass's output, which line_pass adds in: a grid's alone, else None."""
        return None if self._column is None else cp.empty_like(self._out)

    def _remember(self, segment: Segment, args: tuple) -> None:
        """Cache the propagators and lengths of the step size of ``segment``."""
        _line, _column, linear, lengths, _medium = args
        before, after = NONLINEAR_SHARES[segment.splitting]
        # The nonlinear step after each sub-step joined to the next one's (the
        # last to the next step's first).
        nexts = (*lengths[1:], lengths[0])
        joins = tuple(self._join(after * a, before * b) for a, b in zip(lengths, nexts))
        # merged Strang: N(dz/2) opens the run and N(-dz/2) closes it
        half = segment.delta_z / 2 if segment.merged else 0.0
        closing = (*joins[:-1], self._join(after * lengths[-1], -half))
        # one of the two is 0: a merged run's body is Lie
        opening = half + before * lengths[0]
        key = (segment.delta_z, segment.merged)
        self._runs[key] = (linear, joins, closing, opening)
        while len(self._runs) > RUN_CACHE_SIZE:
            del self._runs[next(iter(self._runs))]

    def _join(self, a: float, b: float) -> Any:
        """Return N(a) then N(b) as line_pass takes it: N(a + b), the potential real."""
        return a + b

    def _opening_step(self, field: Any) -> None:
        """Take the nonlinear step a run opens with, from ``field`` into the output."""
        self._line.line_pass(
            cp.ascontiguousarray(field),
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
            args = _fused_axis_args(segment, self._backend, self._medium)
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
            field (cp.ndarray): The real-space field to open a run on, or this
                stepper's output while a run is open.
            n_steps (int): Whole steps, at least 1 and at most those left.
            opening (bool): Whether the run starts on ``field``, in real space.
            closing (bool): Whether the run's last step takes the segment's
                closing half step, or merged half, in place of the steady join.

        Returns:
            cp.ndarray or None: This stepper's output field, or None where cuFFT
            must step the run: the field is then intact, the pass having failed.
        """
        if self._declined:  # at retarget, as open_segment declines
            return None
        self._check(field, n_steps, opening)
        intact = field is not self._out
        try:
            self._run(field, n_steps, opening, closing)
        except FUSED_AXIS_ERRORS as e:
            if not intact:
                raise
            _warn_fused_axis_failure(e)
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
            self._opening_step(field)
        elif opening and field is not self._out:
            cp.copyto(self._out, field)
        self._backend.execute_loop(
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


class PairStepper(FusedAxisStepper):
    """A coupled pair's segment in the passes: its opening step and its joins.

    A Strang step is R N L N R (``CUDAKernels.split_step_coupled_fused``), R the
    Rabi rotation over the half step, so two steps meet in N(a) R(a + b) N(b).
    """

    def __init__(self, backend: "CUPYBackend", segment: Segment, args: tuple) -> None:
        """Open the segment, as ``FusedAxisStepper`` does.

        Raises:
            ValueError: If the segment is not a coupled one.
        """
        pair = segment.coupling
        if pair is None:
            raise ValueError("a PairStepper steps coupled segments only")
        self._axes = segment.transform_axes
        self._potentials = (segment.V_scaled, pair.V_scaled)
        # half the Rabi frequency, per pair and in float64; None for no coupling
        self._half_omega = (
            np.asarray(_per_pair(segment, pair.omega)) / 2
            if np.any(pair.omega)
            else None
        )
        # as CUDAKernels.split_step_coupled_fused takes them
        self._physics = (
            *_pair_constants(segment, pair),
            None if self._half_omega is None else pair.omega / 2,
        )
        super().__init__(backend, segment, args)

    def _join(self, a: float, b: float) -> fa.PairJoin:
        """Return N(a) R(a + b) N(b), one N where nothing comes between the two.

        N(a) N(b) is N(a + b) only without a loss, which the pair's step freezes
        at each one's start (``nlse_coupled_element``).
        """
        alpha1, alpha2, *_ = self._physics
        if self._half_omega is not None:
            return fa.PairJoin(a, self._rotation(a + b), b)
        elif np.any(alpha1) or np.any(alpha2):
            return fa.PairJoin(a, None, b)
        else:
            return fa.PairJoin(a + b, None, 0.0)

    def _rotation(self, h: float) -> Any:
        """Return R(h) as a line pass takes it, None for no Rabi coupling."""
        if self._half_omega is None:
            return None
        else:
            terms = templating.rabi_rotation_terms(self._half_omega * h)
            return cp.asarray(np.stack(terms, axis=-1), cp.float32)

    def _opening_step(self, field: Any) -> None:
        """Take R N, a Strang step's opening, into the output."""
        cp.copyto(self._out, field)
        rotates = self._half_omega is not None
        self._backend.kernels.coupled_nonlinear_step(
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

    def __init__(self, backend: "CUPYBackend", segment: Segment, args: tuple) -> None:
        """Open the segment, as ``PairStepper`` does."""
        self._drive = segment.drive
        self._profiles: dict = {}
        super().__init__(backend, segment, args)

    def _part_field(self, segment: Segment) -> Any:
        """Return the cavity's transform along its lines, unset."""
        return cp.empty(_component_shape(segment), cp.complex64)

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
                profile = drive.profiles[t]
                self._profiles[t] = _flat_profile(profile, self._part.shape)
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
                cp.ascontiguousarray(field),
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
            self._backend.execute_loop(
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


def _flat_profile(profile: Any, shape: tuple) -> Any:
    """Return a drive's spatial profile as polariton_pass reads it, on the device.

    Args:
        profile (array_like): Of the grid's shape, or broadcasting to ``shape``.
        shape (tuple): The cavity's, ``(*batch, ny, nx)``.

    Returns:
        cp.ndarray: Flat complex64: the grid's, or every member's.
    """
    own = cp.asarray(profile, cp.complex64)
    if own.shape != shape[-fa.GRID_AXES :]:
        own = cp.broadcast_to(own, shape)
    return cp.ascontiguousarray(own).reshape(-1)


def _device_medium(medium: Any) -> Any:
    """Return the medium as line_pass takes it: a sweep's constants uploaded, once a segment."""
    if isinstance(medium, fa.KerrMedium):
        return fa.kerr_medium(medium.V, medium.constants)
    elif isinstance(medium, fa.PairMedium):
        return medium._replace(constants=cp.asarray(medium.constants))
    else:
        return medium  # a ChiMedium's tables, a grid's maps: the solver's device arrays


def _device_vector(value: Any, length: int) -> Any:
    """Return a complex64 device array of length values as a flat one, else None."""
    if isinstance(value, cp.ndarray) and value.dtype == cp.complex64:
        return cp.ascontiguousarray(value).reshape(-1) if value.size == length else None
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
        line (FusedAxisKernels): The last axis's kernels.
        column (FusedAxisKernels or None): The first axis's, None for a line.
        field (cp.ndarray): In real space.
        part (cp.ndarray or None): A grid's col_pass output, of field's shape.
        linear (tuple): Per sub-step, its increment (a line) or ``(rows,
            columns, W)`` (a grid).
        joins (tuple): The nonlinear step after each sub-step, a float, or a
            coupled pair's ``PairJoin``.
        medium (Any): The medium as line_pass takes it, or a ``PairMedium``,
            whose lines pair_pass steps two by two.
    """
    for op, dz in zip(linear, joins, strict=True):
        if column is None:
            P, W = op, None
        else:
            rows, P, W = op
            column.col_pass(field, part, rows)
        if isinstance(medium, fa.PairMedium):
            line.pair_pass(field, field, P, medium, dz, part=part, W=W)
        else:
            line.line_pass(
                field, field, P, medium, part=part, W=W, fwd_first=True, inv=True, dz=dz
            )


def _fused_axis_args(
    segment: Segment, backend: "CUPYBackend", medium: Any = None
) -> tuple | None:
    """Return what open_segment launches for a segment it serves, or None.

    Served: what ``_eligible`` takes, in a chi(I) medium or with alpha, n2 and
    Isat shared by the batch, one per member of it, or all three on the grid
    (``_medium``), a shape ``_passes`` has kernels for and found faster, and
    each sub-step's propagator of one line (1D) or in factors (2D).

    Args:
        segment (Segment): What the solver offers.
        backend (CUPYBackend): Whose cuFFT step the tuner races.
        medium (Any): An opened stepper's medium, to keep; None builds the segment's.

    Returns:
        tuple or None: ``(line kernels, column kernels or None, per sub-step
        ``_device_ops``, per sub-step dz, medium)``, the medium ``_medium``'s;
        None where cuFFT steps the segment.
    """
    if not _eligible(segment):
        return None
    medium = _medium(segment) if medium is None else medium
    if medium is None:
        return None
    passes = _passes(
        segment.field.shape,
        segment.transform_axes,
        backend,
        potential=medium.V is not None,
        coupled=segment.coupling is not None,
    )
    if passes is None:
        return None
    # Asked last: it may build the propagators.
    linear = segment.linear()
    if segment.coupling is not None and _exciton_is_flat(linear):
        ops = _polariton_ops(linear, _component_shape(segment))
    elif segment.drive is not None:
        return None  # pair_pass adds no drive
    else:
        ops = _device_ops(
            linear,
            segment.field.shape[-segment.transform_axes :],
            coupled=segment.coupling is not None,
        )
    if ops is None:
        return None
    return (*passes, ops, tuple(sub.delta_z for sub in linear), medium)


def _eligible(segment: Segment) -> bool:
    """Whether the passes step a segment's kind.

    A local split-step segment (Lie, Strang or Yoshida, not RK4) of a
    complex64 device field, 1 or 2 transformed axes of lengths in ``LENGTHS``, and
    no potential or a real one that broadcasts to the field (``_map_over_batch``);
    or a coupled Kerr pair of the same, which alone may be driven.
    """
    A, axes = segment.field, segment.transform_axes
    return (
        segment.n_steps > 0
        and (segment.drive is None or segment.coupling is not None)
        and (segment.coupling is None or _is_kerr_pair(segment))
        and segment.method is Method.SPLIT_STEP
        and segment.splitting in NONLINEAR_SHARES
        and segment.nl_response is None
        and 1 <= axes <= fa.GRID_AXES
        and isinstance(A, cp.ndarray)
        and A.dtype == cp.complex64
        and A.ndim >= axes
        and all(length in fa.LENGTHS for length in A.shape[-axes:])
        and (
            segment.V_scaled is None
            or _map_over_batch(segment.V_scaled, _component_shape(segment), axes)
            is not None
        )
    )


def _is_kerr_pair(segment: Segment) -> bool:
    """Whether a coupled segment is a Kerr one over (*batch, 2, *grid), unmerged."""
    shape, axes = segment.field.shape, segment.transform_axes
    return (
        segment.chi is None
        and not segment.merged
        and len(shape) > axes
        and shape[-axes - 1] == fa.COMPONENTS
    )


def _component_shape(segment: Segment) -> tuple:
    """Return the field's shape, a coupled one's without its component axis."""
    shape, grid = segment.field.shape, -segment.transform_axes
    return shape if segment.coupling is None else (*shape[: grid - 1], *shape[grid:])


def _medium(
    segment: Segment,
) -> fa.KerrMedium | fa.GridKerrMedium | fa.ChiMedium | fa.PairMedium | None:
    """Return the medium as line_pass takes it, or None.

    A chi(I) one as a ``ChiMedium``, one table or one per member, None for
    tables batched over other axes, as on Metal. Alpha, g and Isat all device
    arrays: a ``GridKerrMedium`` (``_grid_kerr_medium``). Else a
    ``KerrMedium`` whose constants are ``batching.member_rows``' host array, which
    the stepper uploads (``_device_medium``); None where those are None. V
    flat float32, spread over the batch where its lead is not the field's last
    leading axes (``_map_over_batch``).
    """
    if segment.coupling is not None:
        return _pair_medium(segment, segment.coupling)
    V = segment.V_scaled
    A, axes = segment.field, segment.transform_axes
    spread = None if V is None else _map_over_batch(V, A.shape, axes)
    flat_V = (
        None if spread is None else cp.ascontiguousarray(spread, cp.float32).reshape(-1)
    )
    chi = segment.chi
    if chi is not None:
        table, batch = chi[0], A.shape[: A.ndim - axes]
        per_member = table.ndim == 1 or table.shape[:-1] == batch
        return fa.ChiMedium(flat_V, *chi) if per_member else None
    else:
        params = (segment.alpha_half, segment.g, segment.Isat)
        if all(isinstance(p, cp.ndarray) for p in params):
            return _grid_kerr_medium(flat_V, params, A.shape, axes)
        constants = batching.member_rows(params, A.shape, axes)
        return None if constants is None else fa.KerrMedium(flat_V, constants)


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


def _pair_medium(segment: Segment, pair: Coupling) -> fa.PairMedium | None:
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
    maps = [None if V is None else _map_over_batch(V, shape, axes) for V in given]
    if any(m is None and V is not None for m, V in zip(maps, given)):
        return None
    flat = (
        None if m is None else cp.ascontiguousarray(m, cp.float32).reshape(-1)
        for m in maps
    )
    rows = np.stack([_per_pair(segment, c) for c in constants], axis=-1)
    return fa.PairMedium(*flat, rows.astype(np.float32))


def _map_over_batch(m: Any, shape: tuple, axes: int) -> Any:
    """Return a medium map, or the potential, as the passes read it, or None.

    Itself where its lead is the field's last leading axes
    (``_on_last_axes``); else spread over the field's shape, which
    ``_grid_kerr_medium`` then copies at that size; None for a complex map or
    one that does not broadcast to it.

    Args:
        m (cp.ndarray): alpha, g, Isat or the potential.
        shape (tuple): The field's.
        axes (int): Its transform axes.

    Returns:
        cp.ndarray or None: The map, or None.
    """
    if np.iscomplexobj(m):
        return None
    if _on_last_axes(m, shape, axes):
        return m
    try:
        return cp.broadcast_to(cp.asarray(m), shape)
    except ValueError:
        return None


def _grid_kerr_medium(V: Any, maps: tuple, shape: tuple, axes: int) -> Any:
    """Return a medium on the grid as line_pass takes it, or None.

    None unless each map is the field's grid as a potential must be
    (``_on_last_axes``) or broadcasts to the field (``_map_over_batch``).

    Args:
        V (cp.ndarray or None): The flat float32 potential.
        maps (tuple): alpha, g and Isat, device arrays.
        shape (tuple): The field's.
        axes (int): Its transform axes.

    Returns:
        fa.GridKerrMedium or None: The maps flat float32, or None.
    """
    spread = [_map_over_batch(m, shape, axes) for m in maps]
    if any(m is None for m in spread):
        return None
    flat = (cp.ascontiguousarray(m, cp.float32).reshape(-1) for m in spread)
    return fa.GridKerrMedium(V, *flat)


def _passes(
    shape: tuple,
    axes: int,
    backend: "CUPYBackend",
    *,
    potential: bool,
    coupled: bool,
) -> tuple | None:
    """Return a shape's ``(line kernels, column kernels or None)``, or None.

    None where its grids outnumber a launch's, where cuFFT's path stepped it
    faster, or where no kernels fit the device.

    Args:
        shape (tuple): The field's.
        axes (int): Transformed axes, 1 or 2.
        backend (CUPYBackend): Whose cuFFT step the tuner races.
        potential (bool): Whether the run applies a potential.
        coupled (bool): Whether the field is a coupled pair's.
    """
    # Loaded here: through cpu_tuning, it loads libnlse_cpu.
    from . import cuda_tuning

    ny, nx = (1, *shape[-axes:])[-2:]
    if axes == fa.GRID_AXES and math.prod(shape) // (ny * nx) > _max_grids():
        return None
    # Its shared memory, the same for any slots, may be past an older device's.
    if coupled and not fa.pair_fits(nx, cuda_tuning.UNTUNED):
        return None
    line_slots, column_slots, tile, serve = cuda_tuning.slots(
        shape, axes, backend, potential=potential, coupled=coupled
    )
    if not serve:
        return None
    line = fa.kernels(nx, line_slots)
    column = fa.kernels(ny, column_slots, tile) if axes == fa.GRID_AXES else None
    if line is None or (axes == fa.GRID_AXES and column is None):
        return None
    return line, column


def _max_grids() -> int:
    """Return the grids one col_pass launch takes: its grid's y extent's limit."""
    return cp.cuda.Device().attributes["MaxGridDimY"]


def _exciton_is_flat(linear: tuple) -> bool:
    """Whether sub-steps are DDGPE's: an exciton flat over the grid, a cavity not in factors."""
    factors = linear[0].factors
    return factors is not None and factors[-1] is None


def _polariton_ops(linear: tuple, shape: tuple) -> tuple | None:
    """Return each sub-step as the polariton passes take it, or None.

    Args:
        linear (tuple of LinearStep): The segment's, their exciton flat.
        shape (tuple): One component's, ``(*batch, ny, nx)``.

    Returns:
        tuple or None: A ``PolaritonStep`` each; None where a propagator is not the
            solver's complex64 one carrying 1/N, shared or one per member.
    """
    ops = []
    for sub in linear:
        P, ((flat,), _) = sub.propagator, sub.factors
        cavity = P[..., 1, :, :]
        if (
            not sub.unnorm_ifft
            or P.dtype != cp.complex64
            or not P.flags.c_contiguous
            or not _on_last_axes(cavity, shape, fa.GRID_AXES)
            or flat.size * math.prod(shape[-fa.GRID_AXES :]) != cavity.size
        ):
            return None
        ops.append(fa.PolaritonStep(cp.asarray(flat, cp.complex64), cavity))
    return tuple(ops)


def _device_ops(linear: tuple, lengths: tuple, *, coupled: bool) -> tuple | None:
    """Return each sub-step's increment as the passes take it, or None.

    A line: its n values of (P - 1)/N. A grid: ``(rows, columns, W)`` of its
    ``(rows, columns, offsets)`` factors (``NLSE._separable_factors``), W the
    offsets times the rows' length, which line_pass's unnormalized column
    round trip leaves on the field. Each complex64 on the device, its 1/N
    folded in (``unnorm_ifft``); else None, as where a grid has no factors
    (cuFFT then steps it on the whole grid).

    Args:
        linear (tuple of LinearStep): The segment's sub-steps.
        lengths (tuple of int): The transformed axes' lengths.
        coupled (bool): Whether each is a pair's, the second component's values
            then following the first's in every array.
    """
    components = fa.COMPONENTS if coupled else 1
    if not all(sub.unnorm_ifft for sub in linear):
        return None
    if len(lengths) == 1:
        n = components * lengths[0]
        ops = tuple(_device_vector(sub.propagator, n) for sub in linear)
        return None if any(op is None for op in ops) else ops
    factors = [sub.factors for sub in linear]
    if coupled and None not in factors:
        # each axis's factor of the two components, end to end
        factors = [tuple(map(cp.concatenate, zip(*pair))) for pair in factors]
    if any(f is None or len(f) != GRID_FACTORS for f in factors):
        return None
    ny, nx = lengths
    sizes = tuple(components * n for n in (ny, nx, nx))
    ops = tuple(
        tuple(_device_vector(f, n) for f, n in zip(sub, sizes)) for sub in factors
    )
    if any(f is None for op in ops for f in op):
        return None
    return tuple((r, c, offsets * np.float32(ny)) for r, c, offsets in ops)
