"""CUPY backend implementation."""

import contextlib
import functools
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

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
    nonlinear_words,
    store_callbacks_source,
    v_suffix,
)
from ..utils import __CUPY_AVAILABLE__, get_cuda_tuning_cache_path, say
from .backend import (
    Backend,
    Loop,
    Segment,
    Timing,
)
from .fused_axis import FusedAxisDevice, FusedAxisStepper, open_segment
from .steady_step import TUNE_DZ, TUNE_MEDIUM, StepKind, in_turn

if not __CUPY_AVAILABLE__:
    raise ImportError("CuPy is not available - cannot import CUPYBackend")

import cupy as cp
import cupyx.scipy.fft as _cufft
from cupyx.scipy.fftpack import get_fft_plan

from ..kernels import cupy_fused_axis as fa
from ..kernels.cupy_kernels import callback_steps
from ..kernels.fused_axis import GRID_AXES, PassShape

MS_PER_S = 1e3  # CUDA events time in milliseconds
# Replays that pay for a capture, which costs about a step launched from Python.
MIN_REPLAYS = 2
# Rewrites a store callback's block. A launch rather than a host-to-device
# copy, which a CUDA graph capture forbids from pageable memory: Yoshida's
# sub-steps change the arguments within one captured step.
_WRITE_INFO = cp.RawKernel(WRITE_INFO_SOURCE, WRITE_INFO_KERNEL)
# P - 1 from its factors in one launch: computed in complex128, rounded once.
_INCREMENT_GRID = cp.ElementwiseKernel(
    "complex128 rows, complex128 columns, complex128 offsets",
    "complex64 grid",
    "grid = complex<float>((rows + offsets) * columns)",
    "nlse_increment_grid",
)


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
        "_starved",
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
        # Those that lacked memory, tried again in the next run.
        self._starved: set = set()
        self._increment: Any = None

    @property
    def increment(self) -> Any:
        """Return the buffer an increment is transformed in, of the plan's shape.

        Made at a run's first step that asks, before a ``GraphLoop`` captures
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

    def require_callbacks(self) -> None:
        """Raise RuntimeError if a callback lacked memory in this run: its work was apart."""
        if self._starved:
            raise RuntimeError(f"no memory for cuFFT's {sorted(self._starved)}")

    def retry_starved(self) -> None:
        """Let the next step try again the callbacks that lacked memory."""
        self._starved.clear()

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

    def ifft_nonlinear_ready(self, shape: tuple, dtype: Any, V: Any) -> bool:
        """Whether ``ifft_nonlinear`` can take this field and potential.

        Builds the plan it needs on the first call that can.

        Args:
            shape (tuple): Of the field about to be transformed, which
                ``callback_steps`` takes with its potential.
            dtype (np.dtype): The field's.
            V (cp.ndarray or None): Pre-scaled potential.

        Returns:
            bool: True if ``ifft_nonlinear`` may be called with them.

        """
        if shape != self._shape or dtype != self._dtype:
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
        if self._off or symbol in self._refused or symbol in self._starved:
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
        except cp.cuda.memory.OutOfMemoryError:
            self._starved.add(symbol)
            say(f"NLSE: no memory for cuFFT's {symbol} store callback in this run.")
            return False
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
    a GraphLoop captures it into a CUDA graph, which removes the launch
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
        self._fused_axis = CuPyFusedAxis(self)
        self.run_lock = threading.RLock()  # reentrant: a callback may run a solver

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

        A callback that lacked memory in this run is tried again in the next.

        Waits for the device first: a run stopped inside ``GraphLoop.run`` leaves
        launches queued on the buffer, and the pool would hand it out again.
        Frees them even where the wait raises (a run's sticky CUDA error).
        """
        for plan in plans:
            plan.retry_starved()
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

    def increment_grid(self, lead: tuple, planes: tuple, dtype: np.dtype) -> Any:
        """Return ``P - 1``, multiplied out on the device in complex128."""
        rows, columns, _ = planes[0]
        grids = cp.empty((len(planes), rows.size, *columns.shape), dtype)
        for out, factors in zip(grids, planes, strict=True):
            along, over, offsets = map(cp.asarray, factors)
            _INCREMENT_GRID(along.reshape(-1, *(1,) * over.ndim), over, offsets, out)
        return grids.reshape(*lead, rows.size, *columns.shape)

    def open_segment(self, segment: Segment) -> FusedAxisStepper | None:
        """Open a segment in the fused-axis passes, where they serve it; else None.

        Each step's passes are replayed by ``execute_loop``.

        Args:
            segment (Segment): The steps, and everything they read.

        Returns:
            FusedAxisStepper or None: The stepper, or None where cuFFT steps.
        """
        return open_segment(self._fused_axis, segment)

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

    def loop(self, step_fn: Callable[[], Any]) -> "GraphLoop":
        """Return a loop that replays step_fn from a CUDA graph.

        Args:
            step_fn (callable):
                One propagation step (in-place on pre-allocated GPU arrays).

        Returns:
            GraphLoop: The step's loop.
        """
        return GraphLoop(step_fn)


def _wait_for_devices(devices: set) -> None:
    """Wait for all work queued on each device of a set of ids."""
    for device in devices:
        cp.cuda.Device(device).synchronize()


class GraphLoop(Loop):
    """A step replayed from a CUDA graph, captured once for all the loop's runs.

    The first step runs as it is, to prime cuFFT's plans and the kernels. The graph
    and the stream it was captured on are the loop's: the arrays a step makes come
    from that stream's arena.
    """

    def __init__(self, step_fn: Callable[[], Any]) -> None:
        super().__init__(step_fn)
        self._warm = False
        self._stream: Any = None
        self._graph: Any = None

    def run(self, n_steps: int) -> None:
        """Take n_steps steps, replaying the graph where one is or pays.

        Args:
            n_steps (int): Number of steps.
        """
        replays = n_steps if self._warm else n_steps - 1
        if self._graph is None and replays < MIN_REPLAYS:
            super().run(n_steps)
            self._warm = self._warm or n_steps > 0
        else:
            if self._stream is None:
                self._stream = cp.cuda.Stream(non_blocking=True)
            # A non-blocking stream does not wait for the null stream: without this
            # the first step would race the work queued before the run, such as a
            # Strang half-step or the partial step that ends a segment.
            self._stream.wait_event(cp.cuda.get_current_stream().record())
            with self._stream:
                if not self._warm:
                    self._step_fn()
                    self._warm = True
                if self._graph is None:
                    self._graph = _captured(self._stream, self._step_fn)
                for _ in range(replays):
                    self._graph.launch(self._stream)
            self._stream.synchronize()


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


class CuPyFusedAxis(FusedAxisDevice):
    """The arrays and kernels the fused-axis passes run on, on the current device."""

    library = "cuFFT"
    # CompileException: NVRTC refused the source; RuntimeError: NVRTC, the
    # driver or the runtime failed; OSError: the tuner's cache did;
    # OutOfMemoryError: the passes' output field, where cuFFT's step fits.
    errors = (
        cp.cuda.compiler.CompileException,
        RuntimeError,
        OSError,
        cp.cuda.memory.OutOfMemoryError,
    )
    out_of_memory = (cp.cuda.memory.OutOfMemoryError,)
    label = "CUDA"
    tuning_path = staticmethod(get_cuda_tuning_cache_path)
    tiles = (8, 4, 2, 1)
    layouts = ((2, 4),)

    def holds(self, array: Any) -> bool:
        """Whether an array is this device's."""
        return isinstance(array, cp.ndarray)

    def empty(self, shape: tuple) -> Any:
        """Return an uninitialized complex64 array."""
        return cp.empty(shape, cp.complex64)

    def upload(self, host: np.ndarray) -> Any:
        """Return a host array on the device."""
        return cp.asarray(host)

    def copy(self, field: Any, out: Any) -> None:
        """Copy a field into ``out``, of its shape."""
        cp.copyto(out, field)

    def readable(self, field: Any) -> Any:
        """Return a field as a pass reads it: itself, or a contiguous copy."""
        return cp.ascontiguousarray(field)

    def flat(self, array: Any, dtype: type) -> Any:
        """Return an array flat, contiguous and of a dtype, copied only if need be."""
        return cp.ascontiguousarray(array, dtype).reshape(-1)

    def spread(self, array: Any, shape: tuple, axes: int) -> Any:
        """Return a map broadcast to a field's shape, or None where it cannot be."""
        try:
            return cp.broadcast_to(array, shape)
        except ValueError:
            return None

    def concatenate(self, arrays: tuple) -> Any:
        """Return one-dimensional arrays end to end."""
        return cp.concatenate(arrays)

    def identity(self) -> str:
        """Return the current device's name, and its driver's and libraries' versions."""
        return _identity(cp.cuda.Device().id)

    def fits(self, shape: PassShape) -> bool:
        """Whether a block of the shape is within the current device's limits."""
        return fa.fits(shape)

    def built(self, shape: PassShape) -> fa.FusedAxisKernels:
        """Return a shape's kernels, made once a device."""
        return fa.kernels(shape)

    def seconds_of(
        self, step: Callable[[], Any], calls: int, *, warmup: int, looped: bool = True
    ) -> float:
        """Return the seconds the device takes to replay a step's graph.

        One step a graph, as ``execute_loop`` replays it: a graph's launch costs
        more the more kernels it holds, and that is part of a step. Where not
        ``looped``, the step's own launches.
        """
        stream = cp.cuda.Stream(non_blocking=True)
        stream.wait_event(cp.cuda.get_current_stream().record())
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        with stream:
            step()
            launch = step
            if looped:
                launch = functools.partial(_captured(stream, step).launch, stream)
            for _ in range(warmup):
                launch()
            start.record(stream)
            for _ in range(calls):
                launch()
            stop.record(stream)
        stop.synchronize()
        return cp.cuda.get_elapsed_time(start, stop) / MS_PER_S

    def library_fuses(self, segment: Segment) -> bool:
        """Whether cuFFT's store callback takes a field's nonlinear step.

        By the solver's predicate, then the kernel's own.
        """
        constants = (segment.alpha_half, segment.g, segment.Isat)
        return (
            segment.coupling is None
            and segment.fuses_nonlinear
            and callback_steps(segment.field, segment.V_scaled, constants)
        )

    def library_step(
        self, field: Any, V: Any, P: Any, plan: Any, *, fused: bool
    ) -> Callable:
        """Return a field's Lie step on cuFFT's path, its nonlinear step fused or not."""
        kernels, medium = self.backend.kernels, (TUNE_DZ, *TUNE_MEDIUM)
        linear = functools.partial(
            kernels.linear_increment_step, field, P, plan, unnorm_ifft=True
        )
        if V is None:
            nonlinear = functools.partial(kernels.square_mod_nl_prop, field, *medium)
        else:
            nonlinear = functools.partial(
                kernels.square_mod_nl_prop_v, field, V, *medium
            )
        step = apart = functools.partial(in_turn, linear, nonlinear)
        if fused:
            # The increment's rows, columns and offsets, a grid's.
            n = field.shape[-1]
            factors = tuple(cp.zeros(m, cp.complex64) for m in (field.size // n, n, n))
            taken = functools.partial(
                kernels.linear_nonlinear_step,
                field,
                P,
                plan,
                V,
                *medium,
                factors=functools.partial(tuple, factors),
            )
            step = functools.partial(_first_taken, taken, apart)
        return step

    def checked(self, step: Callable[[], Any], plan: Any) -> Callable[[], Any]:
        """Return a step that raises where cuFFT lacked room for the plan's callbacks."""
        return functools.partial(in_turn, step, plan.require_callbacks)

    def passes(self, kind: StepKind) -> tuple | None:
        """Return a shape's passes as ``FusedAxisDevice.passes`` does.

        None too where its grids, a volume's planes, outnumber a launch's.
        """
        grids = math.prod(kind.shape[:-GRID_AXES])
        if kind.axes >= GRID_AXES and grids > _max_grids():
            return None
        return super().passes(kind)


def _first_taken(fused: Callable[[], bool], apart: Callable[[], None]) -> None:
    """Take the fused step, or the two apart where cuFFT refuses its callback."""
    if not fused():
        apart()


@functools.cache
def _identity(device: int) -> str:
    """Return a device's name, and its driver's and libraries' versions."""
    name = cp.cuda.runtime.getDeviceProperties(device)["name"].decode()
    return (
        f"{name} driver {cp.cuda.runtime.driverGetVersion()} "
        f"CUDA {cp.cuda.runtime.runtimeGetVersion()} "
        f"cuFFT {cp.cuda.cufft.getVersion()} CuPy {cp.__version__}"
    )


def _max_grids() -> int:
    """Return the grids one col_pass launch takes: its grid's y extent's limit."""
    return cp.cuda.Device().attributes["MaxGridDimY"]
