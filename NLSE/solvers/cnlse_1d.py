from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, epsilon_0

from ..utils import __BACKEND__
from .cnlse import CNLSE
from .nlse import LINE_ROWS, periodic_axis, show_if_possible
from .units import Unit, in_units


class CNLSE_1d(CNLSE):
    """A class to solve the 1D coupled NLSE."""

    # A line's power is per unit length, as in NLSE_1d.
    UNITS: ClassVar[dict[str, Unit]] = {**CNLSE.UNITS, "power": "W/m"}

    @in_units
    def __init__(
        self,
        *,
        alpha: float,
        power: float,
        window: float,
        n2: float,
        n12: float,
        V: np.ndarray,
        L: float,
        NX: int = 1024,
        Isat: float = np.inf,
        nl_length: float = 0,
        wvl: float = 780e-9,
        omega: float | None = None,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the class with all the relevant physical parameters.

        Each argument `UNITS` names also takes a pint quantity, as in `NLSE`.

        Args:
            alpha (float):
                Intensity loss of each component in 1/m, as in `NLSE`; `alpha2`
                sets the second component's afterwards.
            power (float):
                Power per unit length of each component in W/m, as in `NLSE_1d`;
                `power2` sets the second component's afterwards. The peak
                intensity at fixed power does not depend on ``NX``.
            window (float): Computational window in m.
            n2 (float): Non linear index of the 1st component in m^2/W.
            n12 (float): Cross nonlinear index between the components in m^2/W.
            V (np.ndarray):
                Potential, dimensionless as in `NLSE`: twice the local change of
                the refractive index.
            L (float): Length of the cell in m.
            NX (int, optional): Number of points along x. Defaults to 1024.
            Isat (float, optional):
                Saturation intensity in W/m^2, assumed to be the same
                for both components; positive. Defaults to infinity, none.
            nl_length (float): Non-local length in m, of a diffusive non-locality: the
                interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 K^2) in Fourier space. 0 is local.
            wvl (float, optional): Wavelength in m. Defaults to 780 nm.
            omega (float, optional):
                Rabi coupling in rad/m, a rate along the propagation axis, so a
                quantity in Hz, a rate in time, is refused with
                `pint.DimensionalityError`. Defaults to None.
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL", "MLX" or "auto" (the installed
                one with the fastest transform at this grid size). Defaults to
                the backend NLSE picked when it was imported.

        """
        super().__init__(
            alpha=alpha,
            power=power,
            window=window,
            n2=n2,
            n12=n12,
            V=V,
            L=L,
            NX=NX,
            NY=LINE_ROWS,
            Isat=Isat,
            nl_length=nl_length,
            wvl=wvl,
            omega=omega,
            backend=backend,
        )

    def _build_grid(self) -> None:
        """Build the line: its axis and wavenumbers, with no y axis and no meshgrid.

        A meshgrid against NY rows would cost 24 bytes per point and row: 24 GiB
        for a line of 2^20 points at the former default of 1024 rows.
        """
        self.X, self.delta_X, self.Kx = periodic_axis(self.window[0], self.NX)
        self._last_axes = (-1,)
        # A line: the intensity is integrated over x alone, so power is in W/m.
        self._norm_grid_factor = float(self.delta_X)

    @property
    def _grid_shape(self) -> tuple:
        """Return the shape of one field on the line, ``(NX,)``."""
        return self.X.shape

    def _dispersion_operator(self) -> np.ndarray:
        """Return the 1D coupled dispersion eigenvalues.

        CNLSE's is built from the 2D Fourier grid, which is the wrong shape
        here. It went unnoticed while only the maximum was taken; weighting
        by the field needs the operator itself, on the right grid.
        """
        return 0.5 * self.Kx**2 / min(self.k, self.k2)

    def _transverse_k_squared(self) -> np.ndarray:
        """Return the squared wavenumber over the 1D Fourier grid."""
        return self.Kx**2

    def _operator_key(self) -> tuple:
        """Return what the 1D coupled operator depends on: ``(NX, k, k2)``."""
        return (self.NX, float(self.k), float(self.k2))

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw 1D coupled dispersion operators for RK4."""
        prop1 = -1j * 0.5 * self.Kx**2 / self.k
        prop2 = -1j * 0.5 * self.Kx**2 / self.k2
        return np.array([prop1, prop2])

    def plot_field(self, A_plot: np.ndarray, z: float) -> None:
        """Plot a field for monitoring.

        Args:
            A_plot (np.ndarray): Field to plot.
            z (float): Propagation distance in m.
        """
        A_plot = self._to_plot_array(A_plot, 2)
        A_1_plot = A_plot[0]
        A_2_plot = A_plot[1]
        fig, ax = plt.subplots(2, 2, layout="constrained", figsize=(10, 10))
        fig.suptitle(rf"Field at $z$ = {z:.2e} m")
        # plot amplitudes and phases
        ax[0, 0].plot(self.X * 1e3, np.abs(A_1_plot) ** 2 * epsilon_0 * c / 2 * 1e-4)
        ax[0, 0].set_title(r"$|\psi_1|^2$")
        ax[0, 0].set_xlabel("x in mm")
        ax[0, 0].set_ylabel(r"Intensity $\frac{\epsilon_0 c}{2}|\psi_1|^2$ in $W/cm^2$")
        ax[0, 1].plot(self.X * 1e3, np.unwrap(np.angle(A_1_plot)))
        ax[0, 1].set_title(r"$\mathrm{arg}(\psi_1)$")
        ax[0, 1].set_xlabel("x in mm")
        ax[0, 1].set_ylabel(r"Phase in rad")
        ax[1, 0].plot(self.X * 1e3, np.abs(A_2_plot) ** 2 * epsilon_0 * c / 2 * 1e-4)
        ax[1, 0].set_title(r"$|\psi_2|^2$")
        ax[1, 0].set_xlabel("x in mm")
        ax[1, 0].set_ylabel(r"Intensity $\frac{\epsilon_0 c}{2}|\psi_2|^2$ in $W/cm^2$")
        ax[1, 1].plot(self.X * 1e3, np.unwrap(np.angle(A_2_plot)))
        ax[1, 1].set_title(r"$\mathrm{arg}(\psi_2)$")
        ax[1, 1].set_xlabel("x in mm")
        ax[1, 1].set_ylabel(r"Phase in rad")
        show_if_possible()
