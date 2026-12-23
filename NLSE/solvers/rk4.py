"""The classic fourth-order step.

A mixin of NLSE: the RK4 step, its fused stage, its scratch buffers, its slope
and the linear operator it adds.
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends.backend import LinearStep
from ..kernels.templating import Rk4StageMode


class RungeKutta4:
    """The classic fourth-order step, mixed into NLSE and never alone."""

    # Set by the solver the mixin is mixed into; declared for the type checker.
    _last_axes: tuple
    _backend: Any
    _medium: dict | None
    _linear: Any
    nl_length: Any

    if TYPE_CHECKING:
        # The solver's methods this mixin calls, declared for the type checker.
        def _fused_propagator(self, propagator: Any) -> tuple: ...
        def _axis_operator(self, step: Any) -> tuple | None: ...
        def _scaled_potential(self, V: Any, A: Any) -> Any: ...
        def _nl_constants(self) -> tuple: ...
        def _nl_kernel(self, name: str) -> Callable: ...
        def _apply_dispersion(self, A: Any, operator: Any, plans: list) -> Any: ...
        def _intensity(self, A: Any, A_sq: Any) -> Any: ...
        @staticmethod
        def _field_dtype(E_in: Any) -> Any: ...
        @staticmethod
        def _real_dtype(field_dtype: Any) -> Any: ...

    def split_step_RK4(
        self,
        A: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        delta_z: float,
    ) -> np.ndarray:
        """Propagate one step using classic 4th-order Runge-Kutta.

        Uses pre-allocated scratch buffers (k, A_tmp, acc) to avoid
        per-step memory allocations.

        Args:
            A (np.ndarray): Field to propagate.
            V (np.ndarray): Potential field (can be None).
            propagator (np.ndarray): Propagator matrix.
            plans (list): List of FFT plan objects from backend.
            delta_z (float):
                Step to take. Must match the propagator, which was built from it.

        Returns:
            np.ndarray: The propagated field.
        """
        kernels = self._backend.kernels

        # Whole-stage fused path: the slope never reaches memory.
        if self._fuses_rk4_stage():
            return self._split_step_RK4_fused(A, V, propagator, plans, delta_z)

        # Whole-step fused fast path (MLX), single component only: a field with
        # nothing but its spatial axes, so no component axis and no batch: not
        # A.ndim == 2, which CNLSE_1d's (2, NX) field also has.
        if (
            self._backend.has_fused_rk4_step
            and self._can_fuse()
            and A.ndim == len(self._last_axes)
        ):
            return kernels.split_step_rk4_fused(
                A,
                self._fused_propagator(propagator)[0],
                self._scaled_potential(V, A),
                delta_z,
                *self._nl_constants(),
                plans[0],
            )

        if not self._rk4_buffers_ready(A):
            self._drop_rk4_buffers()
            self._allocate_rk4_buffers(A)
        k = self._rk4_k
        A_tmp = self._rk4_A_tmp
        acc = self._rk4_acc
        h = delta_z

        has_fused = self._backend.has_fused_rk4_stage_update

        # Stage 1: k1 = f(A)
        k = self._RK4_rhs(A, k, V, propagator, plans)
        if has_fused:
            acc, A_tmp = kernels.rk4_set_and_axpy(acc, A_tmp, A, k, h / 2)
        else:
            acc = kernels.rk4_axpy(acc, k, 0.0, k)  # acc = k (copy via axpy)
            A_tmp = kernels.rk4_axpy(A_tmp, A, h / 2, k)  # A_tmp = A + h/2*k1

        # Stage 2: k2 = f(A + h/2*k1)
        k = self._RK4_rhs(A_tmp, k, V, propagator, plans)
        if has_fused:
            acc, A_tmp = kernels.rk4_acc_and_axpy(acc, A_tmp, A, k, 2.0, h / 2)
        else:
            acc = kernels.rk4_accumulate(acc, 2.0, k)  # acc = k1 + 2*k2
            A_tmp = kernels.rk4_axpy(A_tmp, A, h / 2, k)  # A_tmp = A + h/2*k2

        # Stage 3: k3 = f(A + h/2*k2)
        k = self._RK4_rhs(A_tmp, k, V, propagator, plans)
        if has_fused:
            acc, A_tmp = kernels.rk4_acc_and_axpy(acc, A_tmp, A, k, 2.0, h)
        else:
            acc = kernels.rk4_accumulate(acc, 2.0, k)  # acc = k1 + 2*k2 + 2*k3
            A_tmp = kernels.rk4_axpy(A_tmp, A, h, k)  # A_tmp = A + h*k3

        # Stage 4: k4 = f(A + h*k3)
        k = self._RK4_rhs(A_tmp, k, V, propagator, plans)
        if self._backend.has_fused_rk4_final_update:
            # A += h/6 * (acc + k4), without writing acc only to read it back
            A = kernels.rk4_final_update(A, acc, k, h / 6)
        else:
            acc = kernels.rk4_accumulate(acc, 1.0, k)  # acc = k1+2*k2+2*k3+k4
            # Final update: A += h/6 * acc
            A = kernels.rk4_accumulate(A, h / 6, acc)

        self._rk4_k = k
        self._rk4_A_tmp = A_tmp
        self._rk4_acc = acc
        return A

    def _fuses_rk4_stage(self) -> bool:
        """Whether an RK4 step of this run takes the fused stage.

        Returns:
            bool: True if the backend has the fused stage and the run can use it.
        """
        return self._backend.has_fused_rk4_stage and self._can_fuse()

    def _can_fuse(self) -> bool:
        """Whether the fused kernels can serve this run: a local one.

        Those are the whole RK4 stage and, for a coupled solver, the coupled
        split step and RK4 slope. They compute the intensity in registers,
        which a non-local run cannot, as it convolves it first. A batch, of
        fields, constants or a medium on the grid (``_nl_kernel``), is
        launched once per member where one launch cannot serve it.

        Returns:
            bool: True if the fused path applies.
        """
        return self.nl_length == 0

    def _RK4_fused_stage(
        self,
        A_in: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        out: np.ndarray,
        A: np.ndarray,
        w: float,
        fraction: float,
        mode: Rk4StageMode,
    ) -> np.ndarray:
        """Run one whole RK4 stage through the backend's fused kernel.

        The one thing the coupled solver has to say differently, so that
        ``_split_step_RK4_fused`` states the scheme once.

        Args:
            A_in (np.ndarray): Field this stage evaluates the slope at.
            V (np.ndarray or None): Potential field.
            propagator (np.ndarray): Propagator matrix.
            plans (list): FFT plan objects from the backend.
            out (np.ndarray): Where this stage's result goes.
            A (np.ndarray): The field the step started from.
            w (float): Weight of this stage's slope in the accumulator.
            fraction (float):
                Fraction of the step that advances the stage's argument or the
                output.
            mode (Rk4StageMode): Whether to set the accumulator, add to it or spend it.

        Returns:
            np.ndarray: The array this stage wrote.
        """
        prop, unnorm = self._fused_propagator(propagator)
        return self._nl_kernel("rk4_stage_fused")(
            A_in,
            self._rk4_k,
            self._scaled_potential(V, A_in),
            prop,
            plans[0],
            self._rk4_acc,
            out,
            A,
            *self._nl_constants(),
            w,
            fraction,
            mode,
            unnorm_ifft=unnorm,
        )

    def _split_step_RK4_fused(
        self,
        A: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        delta_z: float,
    ) -> np.ndarray:
        """Take one RK4 step with each stage fused into a single kernel.

        The same scheme as ``split_step_RK4``: four slopes, the first three
        accumulated with weights 1, 2, 2 and the argument advanced by h/2,
        h/2, h, then the field advanced by h/6 times the total. What differs
        is that no slope is written to memory.

        Args:
            A (np.ndarray): Field to propagate, modified in place by the last stage.
            V (np.ndarray or None): Potential field.
            propagator (np.ndarray): Propagator matrix.
            plans (list): FFT plan objects from the backend.
            delta_z (float): Step to take.

        Returns:
            np.ndarray: The propagated field.
        """
        if not self._rk4_buffers_ready(A):
            self._drop_rk4_buffers()
            self._allocate_rk4_buffers(A)
        A_tmp = self._rk4_A_tmp
        h = delta_z
        stage = self._RK4_fused_stage
        #        argument  out     w  fraction  mode
        stage(A, V, propagator, plans, A_tmp, A, 1.0, h / 2, Rk4StageMode.SET)
        stage(A_tmp, V, propagator, plans, A_tmp, A, 2.0, h / 2, Rk4StageMode.ADD)
        stage(A_tmp, V, propagator, plans, A_tmp, A, 2.0, h, Rk4StageMode.ADD)
        stage(A_tmp, V, propagator, plans, A, A, 1.0, h / 6, Rk4StageMode.SPEND)
        return A

    def _allocate_rk4_buffers(self, A: np.ndarray) -> None:
        """Pre-allocate scratch buffers for the RK4 stepper.

        The buffers take the field's own precision. Allocated in complex64, a
        double-precision run would write the field into a stage buffer half
        its width, and the transform -- planned from the field -- would meet
        an array of the wrong dtype, which cuFFT answers with NaN rather than
        an error. The intensity buffer takes the matching real width, for the
        same reason.

        Args:
            A (np.ndarray): The field the run propagates.
        """
        dtype = self._field_dtype(A)
        self._rk4_k = self._backend.allocate_field(A.shape, dtype)
        self._rk4_A_tmp = self._backend.allocate_field(A.shape, dtype)
        self._rk4_acc = self._backend.allocate_field(A.shape, dtype)
        if self._needs_rk4_intensity():
            self._rk4_A_sq = self._backend.allocate_real_field(
                A.shape, self._real_dtype(dtype)
            )

    def _drop_rk4_buffers(self) -> None:
        """Drop the RK4 scratch buffers: a step missing _rk4_k allocates them all."""
        for name in ("_rk4_k", "_rk4_A_tmp", "_rk4_acc", "_rk4_A_sq"):
            vars(self).pop(name, None)

    def _needs_rk4_intensity(self) -> bool:
        """Whether the RK4 slope needs an intensity buffer of its own.

        A non-local run convolves the intensity into it; a local one computes
        the intensity in the slope kernel and has no use for a grid-sized
        buffer. A run's medium is the one it set up, ``_medium``, not the
        parameters a callback may have set since. A medium on the grid needs
        the buffer only off the fused stage, which computes the intensity in
        registers.

        Returns:
            bool: True for a non-local run, or a medium on the grid off the
                fused stage.
        """
        return bool(
            self.nl_length > 0
            or (self._medium is not None and not self._fuses_rk4_stage())
        )

    def _rk4_buffers_ready(self, A: np.ndarray) -> bool:
        """Whether the RK4 scratch buffers this step needs are allocated.

        ``nl_length`` can be set after a local run, which left no intensity
        buffer, so the stage buffers alone do not answer it.

        Args:
            A (np.ndarray): The field to step, whose shape and dtype they take.

        Returns:
            bool: True if a step can use them as they are.
        """
        return (
            hasattr(self, "_rk4_k")
            and self._rk4_k.shape == A.shape
            and self._field_dtype(self._rk4_k) == self._field_dtype(A)
            and (hasattr(self, "_rk4_A_sq") or not self._needs_rk4_intensity())
        )

    def _RK4_rhs(
        self,
        A_in: np.ndarray,
        k: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
    ) -> np.ndarray:
        """Compute the RHS of NLSE into pre-allocated buffer k.

        Args:
            A_in (np.ndarray): Input field (not modified).
            k (np.ndarray):
                Output buffer for RHS result (modified in-place for non-MLX).
            V (np.ndarray): Potential field (can be None).
            propagator (np.ndarray): Propagator matrix.
            plans (list): List of FFT plan objects from backend.
        """
        kernels = self._backend.kernels
        alpha_half, g, Isat_conv = self._nl_constants()
        V_scaled = self._scaled_potential(V, A_in)

        k[:] = A_in
        k = self._apply_dispersion(k, propagator, plans)

        if self._needs_rk4_intensity():
            A_sq = self._intensity(A_in, self._rk4_A_sq)
            if V_scaled is None:
                k = self._nl_kernel("rk4_nl_rhs")(
                    k, A_in, A_sq, alpha_half, g, Isat_conv
                )
            else:
                k = self._nl_kernel("rk4_nl_rhs_v")(
                    k, A_in, A_sq, V_scaled, alpha_half, g, Isat_conv
                )
        else:
            if V_scaled is None:
                k = kernels.square_mod_rk4_nl_rhs(k, A_in, alpha_half, g, Isat_conv)
            else:
                k = kernels.square_mod_rk4_nl_rhs_v(
                    k, A_in, V_scaled, alpha_half, g, Isat_conv
                )
        return k

    def _rk4_linear_steps(self, delta_z: float) -> tuple:
        """Return an RK4 step's linear operator, as ``Segment.linear`` gives it.

        The dispersion operator RK4 adds, not a propagator it multiplies by: no
        factors, which hold for an exponential alone, but its term per axis for the
        increments.

        Args:
            delta_z (float): The step.

        Returns:
            tuple of LinearStep: One, the propagator ``split_step_RK4`` reads.
        """
        terms = partial(self._axis_operator, self._linear)
        return (LinearStep(delta_z, self._linear, self._linear.unnorm, None, terms),)
