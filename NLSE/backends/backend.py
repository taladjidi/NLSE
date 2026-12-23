"""Abstract base class for NLSE backends."""

import contextlib
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .. import progress


class DeviceError(Exception):
    """A device failed work it had accepted, so the fields that work wrote are wrong.

    A Metal command buffer that ends in error: a GPU hang, or another
    process's, whose recovery discards it. Not a RuntimeError, which a backend
    takes as a refusal before anything ran and steps the segment otherwise:
    a field already written by the failed work must not be stepped on.
    """


class Splitting(Enum):
    """How a split step composes its linear and nonlinear parts.

    Not the floating-point width, which follows the field. Only a member
    selects one: `NLSE.out_field` refuses a string, even a member's value.
    """

    LIE = "lie"  # L then N: first order, one transform pair per step
    STRANG = "strang"  # N/2 L N/2: second order, one transform pair per step
    YOSHIDA = "yoshida"  # three Strang sub-steps: fourth order, three pairs


class Method(Enum):
    """How `NLSE.out_field` integrates a step.

    Only a member selects one: `NLSE.out_field` refuses a string, even a
    member's value.
    """

    SPLIT_STEP = "split_step"  # split-step Fourier, composed as a Splitting says
    RK4 = "RK4"  # classic fourth-order Runge-Kutta, which does not split


# The nonlinear lengths before and after each linear sub-step of a step, as
# shares of the sub-step's: Lie is L N, Strang and each Yoshida sub-step N/2 L N/2.
NONLINEAR_SHARES = {
    Splitting.LIE: (0.0, 1.0),
    Splitting.STRANG: (0.5, 0.5),
    Splitting.YOSHIDA: (0.5, 0.5),
}
# Step sizes a native stepper keeps the runs of (Stepper.retarget): the
# solver's PROPAGATOR_CACHE_SIZE (solvers/propagator.py), whose propagators they bind.
RUN_CACHE_SIZE = 8
# rk4_accumulate's weight in a bare increment step, A += 1 * increment
# (dimensionless; NLSE._steps_by_increment): 1 * x is exact, so A + increment rounds
# once, as it does in the fused kernels' increment twins.
INCREMENT_WEIGHT = 1.0


def require_member(value: object, kind: type[Enum]) -> None:
    """Refuse anything but a member of ``kind``, a string included.

    Args:
        value (object): What a caller passed for an option ``kind`` lists.
        kind (type[Enum]): The enum whose members the option takes.

    Raises:
        TypeError: If ``value`` is not a member of ``kind``; the message names
            the members.
    """
    if not isinstance(value, kind):
        members = ", ".join(f"{kind.__name__}.{member.name}" for member in kind)
        raise TypeError(
            f"{kind.__name__.lower()} must be a {kind.__name__} member "
            f"({members}), got {value!r}"
        )


@dataclass
class Timing:
    """How long a propagation took.

    ``device`` is the time the device itself reports, where it can: a wall
    clock measures a queue being filled rather than the work being done. A
    device without a timer of its own (MLX, CL) gets the wall clock, which
    covers the work because the block synchronizes before it stops.
    """

    wall: float = 0.0
    device: float | None = None

    def __str__(self) -> str:
        """Return the line ``out_field`` prints when verbose."""
        if self.device is None:
            return f"Time spent to solve : {self.wall} s (CPU)"
        if self.device == self.wall:
            return f"Time spent to solve : {self.device} s (GPU)"
        return f"Time spent to solve : {self.device} s (GPU) / {self.wall} s (CPU)"


def _dtype_key(dtype: Any) -> str:
    """Return a stable cache key for a dtype.

    Normalised through numpy where possible, so ``np.complex64`` and
    ``np.dtype("complex64")`` map to one entry. MLX passes its own dtype
    objects, which numpy cannot interpret, so those fall back to their
    string form.

    Args:
        dtype (Any): A numpy dtype, a numpy scalar type, or a backend's own dtype.

    Returns:
        str: Key identifying the dtype.
    """
    try:
        return np.dtype(dtype).str
    except TypeError:
        return str(dtype)


def multiplier_of(propagator: Any) -> Any:
    """Return what a kernel multiplies the spectrum by, built here if it was not.

    Args:
        propagator (Any): A ``StepPropagator`` (solvers/propagator.py), or the array.
    """
    return getattr(propagator, "multiplier", propagator)


@dataclass(frozen=True)
class LinearStep:
    """One linear sub-step of a segment's steps, as the solver's kernels take it."""

    delta_z: float
    linear: Any  # what multiplier_of takes
    unnorm_ifft: bool
    # Returns (rows, columns) of it from _propagator_factors, (rows, columns, offsets)
    # where the field steps by increment, or None where the dispersion has a
    # cross term or the propagator is not one the solver built. A coupled pair's,
    # None unless the backend takes_component_factors: such a tuple per component,
    # or DDGPE's ((values,), None), its exciton's P - 1 flat over the grid, one
    # value or one per member, and its cavity's not in factors.
    build_factors: Callable[[], tuple | None] | None
    # Returns a grid's or a volume's step as an increment an axis (_axis_increments),
    # RK4's operator as a term an axis (_axis_operator), or None: called by the passes
    # that step so alone, as it builds them. None where none are known.
    increments: Callable[[], tuple | None] | None = None
    # Whether the solver built linear and would build the same now (_built_now).
    built: bool = False

    @property
    def propagator(self) -> Any:
        """What the kernel multiplies the spectrum by: over N where unnorm_ifft.

        Read it only without factors: reading builds it.
        """
        return multiplier_of(self.linear)

    @property
    def factors(self) -> tuple | None:
        """The step's factors (``build_factors``), or None: built, and uploaded, here."""
        return None if self.build_factors is None else self.build_factors()


@dataclass(frozen=True)
class Coupling:
    """A coupled segment's second component and cross terms.

    The Segment's own alpha_half, g, Isat and V_scaled are the first
    component's; each value here is shaped as those are, the component axis
    dropped (``CNLSE._per_component``).
    """

    alpha_half: Any  # the second component's: _alpha2_half
    g: Any  # _g22
    Isat: Any  # _Isat_conv2
    V_scaled: Any  # _V2_scaled
    g12: Any  # the second's intensity in the first's phase
    g21: Any  # the first's in the second's
    omega: Any  # the Rabi frequency, 0 for none


# Share of a step's drive on each side of it (dimensionless): Strang's D(h/2) S(h) D(h/2).
HALF_KICK = 0.5


def profile_extent(shape: tuple, batch: tuple, grid: tuple) -> tuple:
    """Return what a drive's profile spreads to: one grid, or one grid per member.

    Args:
        shape (tuple): The profile's.
        batch (tuple): The field's batch axes.
        grid (tuple): The grid's shape.

    Returns:
        tuple: ``grid`` where the profile's leading axes hold one value, else
            ``(*batch, *grid)``; ``p.reshape(p.shape[-len(extent):])``
            broadcasts to it.

    Raises:
        ValueError: If the profile does not broadcast to the extent.
    """
    extent = grid if math.prod(shape[: -len(grid)]) == 1 else (*batch, *grid)
    lead = max(len(shape) - len(extent), 0)
    own = shape[lead:] if math.prod(shape[:lead]) == 1 else shape
    # np.broadcast_shapes raises its own ValueError where no shape holds both.
    if np.broadcast_shapes(own, extent) != extent:
        raise ValueError(f"profile of shape {shape} does not broadcast to {extent}")
    return extent


@dataclass(frozen=True)
class Drive:
    """A driven segment's additive drive, a half kick on each side of every step.

    Strang's ``D(h/2) S(h) D(h/2)``: step k opens on ``opening[k]``, and
    ``kicks[k]`` follows it, its closing half and step k + 1's opening one as
    one add; the last step's is its closing half alone. A kick ``row`` adds
    ``sum_t row[t] * profiles[t]`` to the cavity.
    """

    # spatial, one per term, as the user gave it: see profile_extent
    profiles: tuple
    opening: np.ndarray  # (n_steps, terms) complex: -i (dt / 2) sample
    kicks: np.ndarray  # (n_steps, terms) complex, as the class says
    # Adds one kick row to a field on the host path, and returns it.
    add: Callable[[Any, np.ndarray], Any]

    def open(self, A: Any, k: int) -> Any:
        """Return A after step k's opening half kick, for a run opening there."""
        return self.add(A, self.opening[k])

    def close(self, A: Any, k: int) -> Any:
        """Return A without step k's opening half, which a run closed before it added.

        Args:
            A (Any): The field after the run's last kick.
            k (int): The first step the run left; past the last, nothing to take back.
        """
        return A if k == len(self.kicks) else self.add(A, -self.opening[k])


@dataclass(frozen=True)
class Segment:
    """Whole steps a solver offers its backend to run in one call.

    A merged Strang run is a nonlinear half step of ``delta_z / 2``, its
    ``n_steps`` Lie bodies, then one of ``-delta_z / 2``; ``splitting`` is the
    body's. An RK4 run (``method is Method.RK4``) is ``n_steps`` classic RK4 steps,
    never merged, its one LinearStep's propagator the dispersion operator and
    its splitting unread.
    """

    field: Any
    n_steps: int
    delta_z: float
    splitting: Splitting
    merged: bool
    alpha_half: Any
    g: Any
    Isat: Any
    V_scaled: Any
    # The LinearSteps of one step, in order: one for Lie and Strang, three for
    # Yoshida; called only by a backend that runs, as it may build them.
    linear: Callable[[], tuple]
    transform_axes: int
    # Returns the response from _nonlocal_response_on_device, without 1/N where the
    # backend normalizes its inverse transform, built at the first call; None for a
    # local medium.
    nl_response: Callable[[], Any] | None = None
    # Returns (along_y, along_x), float32 on the backend, the response being
    # 1 / (1 + along_y[ky] + along_x[kx]); or None where it is not of that form.
    nl_axes: Callable[[], tuple | None] | None = None
    # The solver's integration method.
    method: Method = Method.SPLIT_STEP
    # A coupled solver's: the field is (*batch, 2, *grid), each step's
    # propagator (2, *grid) and the response the pair's (2, *grid). None: one field.
    coupling: Coupling | None = None
    # The additive drive of a driven segment; None for an undriven one.
    drive: Drive | None = None
    # A chi(I) medium's (table, below, offset, step, peak), from the solver's
    # _chi_arguments: the nonlinear step goes through the table, g, alpha_half
    # and Isat then the medium's zeros. None: a Kerr medium.
    chi: tuple | None = None
    # A radial line's (T, s) on the backend at the field's real width, its linear
    # step s^-1 T (P (T (s A))) with no 1/N, offered where the backend
    # takes_hankel_segments (NLSE_radial._hankel_on_device). None: the FFT's.
    hankel: tuple | None = None
    # Whether the solver's own step tries kernels.linear_nonlinear_step
    # (NLSE._fuses_nonlinear_into_transform): what a tuner races against.
    fuses_nonlinear: bool = False


class Stepper(Protocol):
    """A segment a backend opened, advanced a run of whole steps at a time."""

    def advance(self, field: Any, n_steps: int, *, opening: bool, closing: bool) -> Any:
        """Run the segment's next n_steps whole steps on field.

        Returns the field after the run, or None where the backend refused
        it: nothing ran, and the solver steps the rest on the host.
        """
        ...

    def retarget(self, segment: Segment) -> None:
        """Step the rest of the segment as ``segment`` says, the medium unchanged.

        A callback's new step: ``segment`` is the opened one with another
        ``delta_z``, ``n_steps`` (the steps left, counted afresh), ``linear``
        and drive rates. The stepper keeps its context and swaps the
        propagators, built once per step size. One the backend cannot step
        is declined: the next ``advance`` returns None.
        """
        ...


class Loop:
    """A step repeated a run at a time, nothing it reads changed between two runs."""

    def __init__(self, step_fn: Callable[[], Any]) -> None:
        self._step_fn = step_fn

    def run(self, n_steps: int) -> None:
        """Call the step n_steps times.

        Args:
            n_steps (int): Number of steps.
        """
        for _ in range(n_steps):
            self._step_fn()


class Backend(ABC):
    """Abstract base class for compute backends.

    Besides the array/FFT interface, a backend declares which optional
    kernel entry points its ``kernels`` object provides. The solvers
    branch on these flags to pick a fused fast path, so the solver/kernel
    contract lives here.

    Every flag defaults to False, meaning "take the generic path". A
    backend that sets a flag to True must provide the matching method on
    its ``kernels`` object with the signature documented below.

    Every backend's kernels provide ``linear_increment_step(A, increment, plan,
    unnorm_ifft)``, returning A + IFFT(increment FFT(A)): at complex64 the
    solver's propagator is P - 1 (``NLSE._steps_by_increment``), and factors()
    returns (rows, columns, offsets).
    """

    # kernels.linear_step(A, propagator, plan, unnorm_ifft=False)
    # Fused FFT -> propagator multiply -> IFFT.
    has_linear_step = False

    # The inverse FFT can skip its 1/N normalization, so the factor can be
    # folded into the propagator once instead of costing a pass per step.
    # Requires kernels.linear_step to honour unnorm_ifft.
    supports_unnormalized_ifft = False

    # kernels.split_step_fused(A, propagator, V_scaled, dz, alpha, g, Isat,
    #     splitting, plan, unnorm_ifft=False, factors=None): a whole one-component
    # split step without returning to Python; propagator is what multiplier_of
    # takes, and factors() returns it as (rows, columns) of one grid, or None.
    has_fused_split_step = False

    # kernels.linear_nonlinear_step(A, propagator, plan, V_scaled, dz, alpha, g,
    #     Isat, factors=None) -> bool: both steps in fewer passes (cuFFT store
    # callback on CUPY, blocked passes on CPU). False, A untouched, where it cannot;
    # propagator is what multiplier_of takes, and factors() returns it as
    # (rows, columns) or None.
    has_linear_nonlinear_step = False

    # kernels.blocked_linear_step(A, propagator, plan, factors) -> bool: the
    # linear step alone, plane by plane of a 2D transform, in fewer passes;
    # False, A untouched, where it cannot. propagator is a StepPropagator, of
    # which it reads the shape; factors() returns each plane's
    # (rows, columns), plus offsets where the field steps by increment, or None.
    has_blocked_linear_step = False

    # kernels.split_step_rk4_fused(
    #     A, propagator, V_scaled, dz, alpha, g, Isat, plan)
    # A whole RK4 step (all four stages) in one call.
    has_fused_rk4_step = False

    # kernels.rk4_set_and_axpy / kernels.rk4_acc_and_axpy
    # Combine the accumulate and axpy of an RK4 stage into one launch.
    has_fused_rk4_stage_update = False

    # kernels.rk4_stage_fused (and grid_rk4_stage_fused) / rk4_stage_coupled_fused
    # A whole RK4 stage -- linear part, slope and stage update -- with the
    # slope spent from registers rather than written and read back.
    # Supersedes has_fused_rk4_stage_update where set, batched or not.
    has_fused_rk4_stage = False

    # kernels.rk4_final_update(A, acc, k, w)
    # Accumulate the fourth slope and update the field in one launch, rather
    # than writing acc only to read it straight back.
    has_fused_rk4_final_update = False

    # kernels.split_step_coupled_fused(
    #     A, propagator, V1_scaled, V2_scaled, dz, alpha1, alpha2,
    #     g11, g12, g21, g22, Isat1, Isat2, splitting, plan, omega=None,
    #     unnorm_ifft=False)
    has_fused_coupled_split_step = False

    # kernels.rk4_rhs_coupled_fused(
    #     A_in, k, V1_scaled, V2_scaled, propagator, plan, alpha1, alpha2,
    #     g11, g12, g21, g22, Isat1, Isat2, unnorm_ifft=False)
    has_fused_coupled_rk4_rhs = False

    # A batched parameter can go to the kernels as a device array and broadcast
    # there (MLX's graphs). Where False the kernels take one scalar per launch
    # and batched parameters stay on the host (CPU _broadcast_batch, CL
    # global_offset, CUDA per_member).
    broadcasts_parameters_natively = False

    # open_segment takes a non-local segment (Segment.nl_response set). Where
    # False a non-local run keeps the step-by-step loop.
    takes_nonlocal_segments = False

    # open_segment steps a chi(I) segment (Segment.chi set) through its table,
    # and raises its peak. Where False a chi run steps on a HostStepper.
    takes_chi_segments = False

    # open_segment reads a 2D coupled segment's propagators as one factor per axis
    # and component (LinearStep.factors). Where False they are not built.
    takes_component_factors = False

    # open_segment steps a radial line's segment (Segment.hankel set) on its Hankel
    # matrix. Where False NLSE_radial steps on a HostStepper.
    takes_hankel_segments = False

    # Held through a run. A lock where runs share state their steps write, as CUPY's
    # share a cuFFT plan's buffers: two threads' runs then take turns.
    run_lock: contextlib.AbstractContextManager = contextlib.nullcontext()

    # Seconds of steps a native call takes, about: how long it holds off Ctrl-C.
    run_seconds = progress.PROGRESS_SECONDS

    def __init__(self) -> None:
        """Start with no FFT plan cached: ``build_fft`` adds them."""
        self._fft_plans: dict = {}

    def synchronize(self, array: Any = None) -> None:
        """Block until work already submitted has finished.

        A no-op where submission is execution. Elsewhere it is what makes a
        wall-clock measurement mean anything, and MLX needs the array itself
        since its graph is lazy.

        Args:
            array (Any, optional): The array whose value is needed.
        """

    def start_evaluation(self, array: Any) -> None:
        """Start the work ``array`` waits for, without waiting for it.

        A no-op where submission is execution; MLX starts its lazy graph.

        Args:
            array (Any): The array whose value will be needed.
        """

    @contextlib.contextmanager
    def timed(self) -> Iterator[Timing]:
        """Time the enclosed region, filling in the Timing it yields.

        Synchronize before leaving the block, or the wall time is the time
        taken to queue the work.

        Yields:
            Timing: Filled in on exit.
        """
        timing = Timing()
        start = time.perf_counter()
        try:
            yield timing
        finally:
            timing.wall = time.perf_counter() - start
            if self.is_device_backend:
                timing.device = timing.wall

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name identifier."""
        pass

    @property
    def is_device_backend(self) -> bool:
        """Whether this backend runs on a device (GPU/accelerator)."""
        return self.name in ("CUPY", "CL", "MLX")

    @abstractmethod
    def allocate_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate a field array on this backend.

        Args:
            shape (tuple): Shape of the array
            dtype (npt.DTypeLike): Data type

        Returns:
            Any: Array allocated on the appropriate device

        """
        pass

    @abstractmethod
    def allocate_real_field(self, shape: tuple, dtype: npt.DTypeLike) -> Any:
        """Allocate a real-valued field array.

        Args:
            shape (tuple): Shape of the array
            dtype (npt.DTypeLike): Data type (should be real)

        Returns:
            Any: Array allocated on the appropriate device

        """
        pass

    @abstractmethod
    def to_numpy(self, array: Any) -> np.ndarray:
        """Convert array to numpy on CPU.

        Args:
            array (Any): Array on device

        Returns:
            np.ndarray: Numpy array on CPU

        """
        pass

    @abstractmethod
    def from_numpy(self, array: np.ndarray) -> Any:
        """Convert numpy array to device array.

        Args:
            array (np.ndarray): Numpy array

        Returns:
            Any: Array on device

        """
        pass

    def cast(self, array: Any, dtype: np.dtype) -> Any:
        """Return a device array at dtype, itself if it has it, without the host.

        Args:
            array (Any): Array on device.
            dtype (np.dtype): The dtype, numpy's.
        """
        return array if array.dtype == dtype else array.astype(dtype)

    @abstractmethod
    def _build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> Any:
        """Construct an FFT plan. Called once per distinct transform.

        Args:
            shape (tuple): Array shape
            axes (tuple): Axes to transform
            dtype (npt.DTypeLike): Data type
            array (np.ndarray or None):
                An array of that shape and dtype, when the backend can plan
                better with a concrete one.

        Returns:
            Any: FFT plan object

        """
        pass

    def build_fft(
        self,
        shape: tuple,
        axes: tuple,
        dtype: np.dtype,
        array: np.ndarray | None = None,
    ) -> Any:
        """Return the FFT plan for this transform, building it once.

        A plan depends only on the shape, the axes and the dtype, so it is
        built once and reused. Planning is expensive where there is planning
        to do: VkFFT compiles its own kernels, cuFFT allocates a work area,
        and the CPU backend's FFTW measures candidates on first use (from
        wisdom on disk after the first process), with the way to its blocked
        step.

        The cache lives on the backend, and backends are shared per name, so
        a parameter sweep that builds a solver per point plans once rather
        than once per point.

        Args:
            shape (tuple): Array shape
            axes (tuple): Axes to transform
            dtype (npt.DTypeLike): Data type
            array (np.ndarray or None):
                An array of that shape and dtype, used only when the plan has to
                be built.

        Returns:
            Any: FFT plan object

        """
        key = (tuple(shape), tuple(axes), _dtype_key(dtype))
        if key not in self._fft_plans:
            self._fft_plans[key] = self._build_fft(shape, axes, dtype, array)
        return self._fft_plans[key]

    def release_run_buffers(self, plans: Any) -> None:
        """Free what a run's steps kept on its plans, once the run has ended.

        Nothing here; a backend whose plans keep a buffer per run frees it.

        Args:
            plans (Any): The run's plans, as ``build_fft`` returned them.
        """
        return None

    def clear_fft_plans(self) -> None:
        """Drop every cached FFT plan.

        Only useful to a test, or to reclaim the device memory the plans
        hold when a long-lived process changes grid size for good.
        """
        self._fft_plans.clear()

    @abstractmethod
    def fft(self, array: Any, plan: Any) -> Any:
        """Perform forward FFT.

        Args:
            array (Any): Input array
            plan (Any): FFT plan

        Returns:
            Any: Transformed array

        """
        pass

    @abstractmethod
    def ifft(self, array: Any, plan: Any, normalize: bool = True) -> Any:
        """Perform inverse FFT.

        Args:
            array (Any): Input array
            plan (Any): FFT plan
            normalize (bool): Whether to divide by N. A backend that declares
                ``supports_unnormalized_ifft`` must honour ``False`` here: the
                caller has folded the factor into the propagator instead, and
                silently normalizing anyway would divide the field by N twice.
                One that does not declare it is never asked.

        Returns:
            Any: Transformed array

        """
        pass

    def fft_into(self, array: Any, out: Any, plan: Any) -> Any:
        """Transform forward into ``out``, leaving ``array`` alone.

        For a probe that needs a field's spectrum and not the field changed:
        ``out`` is scratch it keeps, so nothing is allocated per call.

        Args:
            array (Any): Field to transform. Not modified.
            out (Any): Field of the same shape and dtype to write into.
            plan (Any): FFT plan.

        Returns:
            Any: The spectrum: ``out``, except on a backend whose arrays are
                immutable, which returns a new one.
        """
        out[...] = array
        return self.fft(out, plan)

    def norm(self, array: Any) -> float:
        """Return the Euclidean norm of a field, as a host float.

        The reduction runs where the array already is, so only the scalar
        crosses the bus. A caller that needs a norm to make a host-side
        decision -- choosing a step, say -- would otherwise bring the whole
        field back for it, which on a device backend costs far more than the
        arithmetic does. The scalar still forces a synchronization, because
        the host cannot act on a number the device has not finished
        computing; that part is not avoidable.

        Args:
            array (Any): Field, on the host or on a device.

        Returns:
            float: Its Euclidean norm.
        """
        return float(np.linalg.norm(self.to_numpy(array)))

    @abstractmethod
    def exp(self, array: Any) -> Any:
        """Return the element-wise exponential, where the array already is.

        The linear propagator is ``exp(theta * dz)`` for a dispersion operator
        that does not change between steps. Built on the host it costs the
        exponential over the whole grid plus a transfer -- 9.7 ms at 512x512,
        against a 0.16 ms step on CUPY -- which is invisible while the step is
        fixed and dominates as soon as it is not.

        Args:
            array (Any): Array to exponentiate.

        Returns:
            Any: The exponential, on the same side as the input.
        """

    @abstractmethod
    def increment_grid(self, lead: tuple, planes: tuple, dtype: np.dtype) -> Any:
        """Return ``P - 1`` over the grid from one set of factors per plane.

        Args:
            lead (tuple): Axes of the result before the grid's: ``planes`` in order.
            planes (tuple): Per grid, ``(rows, columns, offsets)``, complex128 on the
                host, the grid being ``(rows + offsets) * columns``: ``rows`` along its
                first axis, the others over the rest.
            dtype (np.dtype): complex64: only a complex64 field steps by increment.

        Returns:
            Any: The grid on this backend, ``(*lead, *grid)``.
        """

    def handed_over(self, array: Any) -> np.ndarray:
        """Return as a NumPy array a device array its caller gives up.

        ``to_numpy``, but free to share the array's memory: nothing else may read
        or write the array afterwards.

        Args:
            array (Any): Array on this backend.

        Returns:
            np.ndarray: Its values on the host.
        """
        return self.to_numpy(array)

    def copy_field(self, array: Any) -> Any:
        """Return a duplicate of a field, without it leaving the device.

        Args:
            array (Any): Field to duplicate.

        Returns:
            Any: The copy, on the same side as the original.
        """
        return array.copy()

    def scaled_field(self, array: Any, factors: np.ndarray) -> Any:
        """Return ``factors * array`` as a new array of the array's width.

        Args:
            array (Any): Row-major field, ``(*lead, *grid)``, on this backend.
            factors (np.ndarray): Host array of the field's real width,
                ``(*lead, 1, ...)``: one factor per grid.

        Returns:
            Any: The scaled field.
        """
        return array * self.from_numpy(factors)

    @abstractmethod
    def broadcast_field(self, array: Any, batch: tuple, grid_rank: int) -> Any:
        """Return a field copied up to a wider batch, without it leaving the device.

        Args:
            array (Any): Field on this backend, ``(*held, *grid)``, contiguous.
            batch (tuple): Batch the field's own, ``held``, broadcasts to.
            grid_rank (int): Number of grid axes.

        Returns:
            Any: A new, contiguous field of shape ``(*batch, *grid)``, on this
                backend.
        """
        pass

    def take_component(self, A: Any, component: int, grid_rank: int) -> Any:
        """Return one component of a coupled field, as an array of its own.

        The component axis sits just before the ``grid_rank`` grid axes, after
        any batch axes. The kernels need it contiguous: a device backend copies
        it where the array has ``.copy`` (an MLX array has none and is taken as
        the view), the CPU copies a view that is not contiguous, which a batched
        component is. ``put_component`` writes it back.

        Args:
            A (Any): Coupled field, of shape ``(..., 2, *grid)``.
            component (int): Component to take, 0 or 1.
            grid_rank (int): Number of grid axes.

        Returns:
            Any: The component, of shape ``(..., *grid)``.
        """
        part = A[(..., component) + (slice(None),) * grid_rank]
        if self.is_device_backend:
            return part.copy() if hasattr(part, "copy") else part
        return np.ascontiguousarray(part)

    def put_component(self, A: Any, component: int, grid_rank: int, value: Any) -> None:
        """Write one component of a coupled field back, in place.

        Args:
            A (Any): Coupled field, of shape ``(..., 2, *grid)``, written in place.
            component (int): Component to write, 0 or 1.
            grid_rank (int): Number of grid axes.
            value (Any): The component, of shape ``(..., *grid)``.
        """
        A[(..., component) + (slice(None),) * grid_rank] = value

    def add_to_component(
        self,
        A: Any,
        component: int,
        grid_rank: int,
        profile: Any,
        scales: np.ndarray,
    ) -> None:
        """Add ``scales * profile`` to one component of a coupled field, in place.

        A scale per member reaches the device as one number each: the product
        is the device's, by broadcasting.

        Args:
            A (Any): Coupled field, of shape ``(..., 2, *grid)``.
            component (int): Component to add to, 0 or 1.
            grid_rank (int): Number of grid axes.
            profile (Any): Of any shape that broadcasts to ``(*batch, *grid)``,
                on the device.
            scales (np.ndarray): On the host, at A's dtype: 0-d for one value,
                else one per member, of shape ``A.shape[:-1 - grid_rank]``.
        """
        index = (..., component) + (slice(None),) * grid_rank
        if scales.ndim == 0:
            # A scalar argument of the product's launch, as for a field alone.
            term = profile * complex(scales)
        else:
            factors = scales.reshape(scales.shape + (1,) * grid_rank)
            term = self.from_numpy(factors) * profile
        A[index] = A[index] + term

    @property
    @abstractmethod
    def kernels(self) -> Any:
        """Get kernel module for this backend."""
        pass

    @abstractmethod
    def supports_double_precision(self) -> bool:
        """Check if backend supports double precision.

        Returns:
            bool: True if double precision is supported

        """
        pass

    def open_segment(self, segment: Segment) -> "Stepper | None":
        """Open a segment this backend steps natively, or return None for the solver to step it.

        A backend with a native loop overrides this and checks there everything
        the segment must be for it.
        """
        return None

    def loop(self, step_fn: Callable[[], Any]) -> Loop:
        """Return the loop that runs step_fn a run of steps at a time.

        Backends may override this with a loop of their own (CUDA graph
        capture/replay).

        Args:
            step_fn (callable): Function that performs one propagation step (in-place on
                pre-allocated arrays).

        Returns:
            Loop: The step's loop.
        """
        return Loop(step_fn)

    def execute_loop(self, step_fn: Any, n_iters: int) -> None:
        """Execute step_fn n_iters times: a ``loop`` run once.

        Args:
            step_fn (callable): Function that performs one propagation step (in-place on
                pre-allocated arrays).
            n_iters (int): Number of iterations to execute.

        """
        self.loop(step_fn).run(n_iters)
