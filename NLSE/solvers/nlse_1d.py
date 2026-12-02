from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, epsilon_0

from ..utils import __BACKEND__
from .nlse import LINE_ROWS, NLSE, periodic_axis, show_if_possible
from .units import Unit, in_units


class LineGrid(NLSE):
    """The grid of a line, which NLSE_1d and CNLSE_1d share: NX points, no y axis.

    NLSE builds the NY x NX plane in ``_build_grid``; a line overrides it and
    what reads it, and its constructor passes ``NY=LINE_ROWS``.
    """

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

    def _transverse_k_squared(self) -> np.ndarray:
        """Return the squared wavenumber over the 1D Fourier grid."""
        return self.Kx**2


class NLSE_1d(LineGrid):
    """A class to solve NLSE in 1d."""

    # A line's power is per unit length.
    UNITS: ClassVar[dict[str, Unit]] = {**NLSE.UNITS, "power": "W/m"}

    @in_units
    def __init__(
        self,
        *,
        alpha: float,
        power: float,
        window: float,
        n2: float,
        V: np.ndarray | None,
        L: float,
        NX: int = 1024,
        Isat: float = np.inf,
        nl_length: float = 0,
        wvl: float = 780e-9,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the simulation.

        Each argument `UNITS` names also takes a pint quantity, as in `NLSE`.

        Solves the equation of `NLSE` with one transverse dimension.

        Args:
            alpha (float): Intensity loss in 1/m: I = I0 exp(-alpha z).
            power (float): Power per unit length in W/m, of a beam uniform along y: the
                field is scaled so that ``c eps0 / 2 * sum(|E|^2) * delta_X``,
                the intensity integrated across x, is the power. The peak
                intensity at fixed power does not depend on ``NX``.
            window (float): Computational window in m.
            n2 (float): Non linear coeff in m^2/W.
            V (np.ndarray):
                Potential, dimensionless as in `NLSE`: twice the local change of
                the refractive index.
            L (float): Length of the medium in m.
            NX (int, optional): Number of points. Defaults to 1024.
            Isat (float): Saturation intensity in W/m^2, positive; np.inf for none.
            nl_length (float): Non-local length in m, of a diffusive non-locality: the
                interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 K^2) in Fourier space. 0 is local.
            wvl (float, optional): Wavelength in m. Defaults to 780 nm.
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
            V=V,
            L=L,
            NX=NX,
            NY=LINE_ROWS,
            Isat=Isat,
            nl_length=nl_length,
            wvl=wvl,
            backend=backend,
        )

    def _operator_key(self) -> tuple:
        """Return what the 1D dispersion operator depends on: ``(NX, k)``."""
        return (self.NX, float(self.k))

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw 1D dispersion operator for RK4."""
        return -1j * 0.5 * self.Kx**2 / self.k

    def _dispersion_operator(self) -> np.ndarray:
        """Return the 1D dispersion eigenvalues."""
        return 0.5 * self.Kx**2 / self.k

    def plot_field(self, A_plot: np.ndarray, z: float) -> None:
        """Plot a field for monitoring.

        Args:
            A_plot (np.ndarray): Field to plot.
            z (float): Propagation distance in m.
        """
        # Every other solver's plot_field starts here, and this one did not:
        # it called np.abs and np.angle on whatever the backend handed it,
        # which works on the CPU and on MLX and raises "setting an array
        # element with a sequence" on CL.
        A_plot = self._to_plot_array(A_plot, 2)
        fig, ax = plt.subplots(1, 2, layout="constrained", figsize=(10, 5))
        fig.suptitle(rf"Field at $z$ = {z:.2e} m")
        if A_plot.ndim == 2:
            for i in range(A_plot.shape[0]):
                ax[0].plot(
                    self.X * 1e3,
                    1e-4 * c / 2 * epsilon_0 * np.abs(A_plot[i, :]) ** 2,
                )
                ax[1].plot(self.X * 1e3, np.unwrap(np.angle(A_plot[i, :])))
        elif A_plot.ndim == 1:
            ax[0].plot(self.X * 1e3, 1e-4 * c / 2 * epsilon_0 * np.abs(A_plot) ** 2)
            ax[1].plot(self.X * 1e3, np.unwrap(np.angle(A_plot)))
        ax[0].set_title(r"$|\psi|^2$")
        ax[0].set_ylabel(r"Intensity $\frac{\epsilon_0 c}{2}|\psi|^2$ in $W/cm^2$")
        ax[1].set_title(r"Phase $\mathrm{arg}(\psi)$")
        ax[1].set_ylabel(r"Phase arg$(\psi)$")
        for a in ax:
            a.set_xlabel("Position x in mm")
        show_if_possible()
