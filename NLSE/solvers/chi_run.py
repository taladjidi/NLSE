"""The chi(I) table a run steps with.

A mixin of NLSE: its kernel arguments on the backend, the refusals of a run it
cannot serve, and the peak intensity the run reports.
"""

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends.backend import Method
from ..kernels.chi import PEAK_DTYPE
from .chi_medium import ChiTable

# Relative difference between the solver's wavelength and a chi table's past
# which the table is refused (dimensionless): float64 round-off of 2 pi / k.
CHI_WAVELENGTH_RTOL = 1e-9

# Relative rounding of the run's peak |A|^2, which the chi kernels keep in a
# float32 (kernels/chi.py PEAK_DTYPE): its machine epsilon, 2^-23.
CHI_PEAK_RTOL = float(np.finfo(PEAK_DTYPE).eps)


class ChiRun:
    """The chi(I) table a run steps with, mixed into NLSE and never alone."""

    # Set by the solver the mixin is mixed into; declared for the type checker.
    _last_axes: tuple
    _backend: Any
    _chi_step: tuple | None
    _chi_peak: Any
    chi: Any
    chi_max_intensity: float | None
    k: float
    _norm_constant: float
    n2: Any
    alpha: Any
    I_sat: Any
    nl_length: Any

    if TYPE_CHECKING:
        # The solver's methods this mixin calls, declared for the type checker.
        @staticmethod
        def _field_dtype(E_in: Any) -> Any: ...
        def _check_chi_solver(self) -> None: ...

    def _chi_arguments(self, A: Any) -> tuple:
        """Return the chi(I) kernel's arguments after the step, the peak last.

        A run builds them at its first step, at the field's batch and width,
        and keeps them while its fields keep both; a step called outside
        ``out_field`` builds them each time and reports its peak nowhere.

        Args:
            A (Any): The field, ``(*batch, *grid)``, on the backend.

        Returns:
            tuple: ``(table, below, offset, step, peak)``, on the backend.

        Raises:
            RuntimeError: Without a chi table.
        """
        key = (A.shape[: A.ndim - len(self._last_axes)], self._field_dtype(A))
        chi = self.chi
        if chi is None:
            raise RuntimeError("_chi_arguments needs a chi table")
        elif self._chi_peak is None:
            return (*self._device_chi_step(chi, A), self._new_chi_peak())
        elif self._chi_step is None or self._chi_step[0] != key:
            self._chi_step = (key, self._device_chi_step(chi, A))
        return (*self._chi_step[1], self._chi_peak)

    def _device_chi_step(self, chi: ChiTable, A: Any) -> tuple:
        """Return the table's kernel arguments on the backend, at A's batch and width.

        Args:
            chi (ChiTable): The solver's table.
            A (Any): The field, ``(*batch, *grid)``, on the backend.

        Returns:
            tuple: ``(table, below, offset, step)``, as ``kernels.chi_medium``
                takes them: below flat, one value per table.
        """
        arguments = chi.kernel_arguments(self.k / 2, self._norm_constant)
        return self._device_table(*arguments, A)

    def _device_table(
        self, table: np.ndarray, below: np.ndarray, offset: float, step: float, A: Any
    ) -> tuple:
        """Return a ChiTable's kernel arguments on the backend, at A's batch and width.

        One table reads any batch; a batched one is broadcast to A's, as the
        run broadcast A to the table's (``_broadcast_to_run_batch``). A real
        table (``ChiTable.noise_arguments``) goes at A's real width.

        Args:
            table (np.ndarray): The values at the nodes, ``(*batch, points)``.
            below (np.ndarray): The line's rise below the first node, ``batch``.
            offset (float): Node coordinate of ``|A|^2 = 1``.
            step (float): ln I between nodes.
            A (Any): The field, ``(*batch, *grid)``, on the backend.

        Returns:
            tuple: ``(table, below, offset, step)``, below flat, one value per
                table, as ``kernels.chi_medium`` and ``chi_noise_scales`` take them.
        """
        if below.size == 1:
            table = table.reshape(-1)
        else:
            # A's batch, with the length-1 axes the table adds, which hold
            # no member of their own (_broadcast_to_run_batch).
            field = tuple(A.shape[: A.ndim - len(self._last_axes)])
            batch = np.broadcast_shapes(below.shape, field)
            table = np.broadcast_to(table, (*batch, table.shape[-1]))
            below = np.broadcast_to(below, batch)
        field = np.dtype(self._field_dtype(A))
        width = field if np.iscomplexobj(table) else np.finfo(field).dtype
        upload = self._backend.from_numpy
        return (
            upload(np.ascontiguousarray(table, dtype=width)),
            upload(np.ascontiguousarray(below.reshape(-1), dtype=width)),
            offset,
            step,
        )

    def _new_chi_peak(self) -> Any:
        """Return a zero peak ``|A|^2`` on the backend, as the chi kernels raise it."""
        return self._backend.from_numpy(np.zeros(1, dtype=PEAK_DTYPE))

    def _start_chi_run(self, method: Method) -> None:
        """Refuse a chi(I) run this solver cannot take, and zero the run's peak.

        Args:
            method (Method): Integration method of the run.
        """
        chi = self.chi
        if chi is None:
            self._chi_peak = None
        else:
            self._check_chi_solver()
            self._check_chi_method(method)
            self._check_chi_is_the_medium()
            self._check_chi_wavelength(chi.wavelength)
            self._chi_peak = self._new_chi_peak()

    @staticmethod
    def _check_chi_method(method: Method) -> None:
        """Refuse RK4 for a chi table, which only the split step reads.

        Args:
            method (Method): Integration method of the run.

        Raises:
            NotImplementedError: For RK4.
        """
        if method is Method.RK4:
            raise NotImplementedError("a chi(I) medium is stepped by split-step only")

    def _check_chi_is_the_medium(self) -> None:
        """Refuse n2, alpha, Isat or nl_length besides a chi medium.

        Raises:
            ValueError: If any of them describes a medium too.
        """
        if (
            np.any(np.asarray(self.n2) != 0)
            or np.any(np.asarray(self.alpha) != 0)
            or np.any(np.isfinite(self.I_sat))
            or self.nl_length != 0
        ):
            raise ValueError(
                "chi is the whole medium: set n2=0, alpha=0, Isat=inf and nl_length=0"
            )

    def _check_chi_wavelength(self, chi_wavelength: float | None) -> None:
        """Refuse a chi computed at another wavelength than the solver's.

        Args:
            chi_wavelength (float or None): Wavelength in m the table or the
                medium was computed at; None skips the check.

        Raises:
            ValueError: If it is off the solver's.
        """
        wavelength = 2 * np.pi / self.k
        if chi_wavelength is not None and not math.isclose(
            chi_wavelength, wavelength, rel_tol=CHI_WAVELENGTH_RTOL
        ):
            raise ValueError(
                f"chi is for {chi_wavelength:.9e} m, the solver for "
                f"{wavelength:.9e} m: pass wvl= the table's or medium's wavelength"
            )

    def _report_chi_peak(self) -> None:
        """Set ``chi_max_intensity`` from the run's peak, and warn past the table."""
        chi, peak = self.chi, self._chi_peak
        if chi is None or peak is None:
            self.chi_max_intensity = None
            return
        self.chi_max_intensity = (
            float(self._backend.to_numpy(peak)[0]) * self._norm_constant
        )
        # The peak is a float32: a field at the last node may read it a rounding up.
        if self.chi_max_intensity > chi.intensity_max * (1 + CHI_PEAK_RTOL):
            warnings.warn(
                f"the run reached {self.chi_max_intensity:.3e} W/m^2, past the "
                f"chi table's last node at {chi.intensity_max:.3e}: chi was held "
                "there. Extend the table.",
                stacklevel=3,
            )
