from typing import Any, ClassVar

import matplotlib.pyplot as plt
import numpy as np

from ..utils import __BACKEND__
from .nlse import (
    MM_PER_M,
    NLSE,
    PHASE_STYLE,
    XY_MM_LABELS,
    per_member,
    plot_panel,
    show_if_possible,
)
from .parameter import GridAttribute
from .units import Unit, in_units

US_PER_S = 1e6  # s to µs, the unit plot_field draws the time axis in


class NLSE_3d(NLSE):
    """A class to solve the 3D NLSE.

    Propagation of pulses of light in nonlinear media.
    """

    # An energy rather than a power, a window in m across and s along, and
    # the dispersion.
    UNITS: ClassVar[dict[str, Unit]] = {
        **{name: unit for name, unit in NLSE.UNITS.items() if name != "power"},
        "energy": "J",
        "window": ("m", "s"),
        "D0": "s**2/m",
        "vg": "m/s",
    }
    # The time axis, fixed at construction like the transverse grid.
    NZ = GridAttribute()
    window_t = GridAttribute()

    @in_units
    def __init__(
        self,
        *,
        alpha: float,
        energy: float,
        window: list | tuple,
        n2: float,
        D0: float,
        vg: float,
        V: np.ndarray | None,
        L: float,
        NX: int = 1024,
        NY: int = 1024,
        NZ: int = 1024,
        Isat: float = np.inf,
        nl_length: float = 0,
        wvl: float = 780e-9,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the simulation.

        Each argument `UNITS` names also takes a pint quantity, as in `NLSE`.

        Solves the equation of `NLSE` with the dispersion term
        D0/2 d2/dt2 psi: docs/physics_problem.md has the whole equation.

        Args:
            alpha (float): Intensity loss in 1/m: I = I0 exp(-alpha z).
            energy (float): Total energy in J.
            window (np.ndarray): Computational window in the transverse plane
                (index 0) in m and longitudinal direction (index 1) in s.
                Can also be window = [window_x, window_y, window_t].
            n2 (float): Non linear coeff in m^2/W.
            D0 (float): Dispersion in s^2/m.
            vg (float): Group velocity in m/s. Kept as simu.vg; no term of
                the equation reads it.
            V (np.ndarray):
                Potential, dimensionless as in `NLSE`: twice the local change of
                the refractive index.
            L (float): Length in m of the nonlinear medium.
            NX (int, optional): Number of points in the x direction.
                Defaults to 1024.
            NY (int, optional): Number of points in the y direction.
                Defaults to 1024.
            NZ (int, optional): Number of points in the t direction.
                Defaults to 1024.
            Isat (float): Saturation intensity in W/m^2, positive; np.inf for none.
            nl_length (float):
                Non-local length in m, of a diffusive non-locality across the
                beam: the interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 (Kx^2 + Ky^2)) in Fourier space, and not
                along the pulse. 0 is local.
            wvl (float): Wavelength in m.
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL" or "MLX". Defaults to the backend
                NLSE picked when it was imported.
        """
        if len(window) == 2:
            window = [window[0], window[0], window[-1]]
        super().__init__(
            alpha=alpha,
            power=energy,
            window=window[0:2],
            n2=n2,
            V=V,
            L=L,
            NX=NX,
            NY=NY,
            Isat=Isat,
            nl_length=nl_length,
            wvl=wvl,
            backend=backend,
        )
        self.energy = self.power
        self.NZ = NZ
        self.window_t = window[-1]
        self.power = self.energy / self.window_t
        self.T, self.delta_T = np.linspace(
            -self.window_t / 2, self.window_t / 2, self.NZ, retstep=True
        )
        self.omega = 2 * np.pi * np.fft.fftfreq(self.NZ, self.delta_T)
        self.D0 = D0
        self.vg = vg
        self.XX, self.YY, self.TT = np.meshgrid(self.X, self.Y, self.T)
        self.Kxx, self.Kyy, self.Omega = np.meshgrid(self.Kx, self.Ky, self.omega)
        self._last_axes = (-3, -2, -1)  # Axes are x, y, t

        # Override normalization factor for 3D (includes delta_T)
        self._norm_grid_factor = float(self.delta_X * self.delta_Y * self.delta_T)

    def to_dict(self) -> dict[str, Any]:
        """Return the arguments that rebuild this solver, as `NLSE.to_dict`.

        Returns:
            dict: Argument or attribute name to value, the window with its time
                extent last.
        """
        return {**super().to_dict(), "window": (*self.window, self.window_t)}

    def _operator_key(self) -> tuple:
        """Return what the 3D dispersion operator depends on.

        Returns:
            tuple: ``(NX, NY, NZ, k, D0)``.
        """
        return (self.NX, self.NY, self.NZ, float(self.k), float(self.D0))

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw 3D dispersion operator for RK4."""
        prop_spatial = super()._compute_propagator_rk4()
        # The documented i dE/dz = (D0/2) d2E/dt2 is dE/dz = +i (D0/2) w^2 E.
        prop_temporal = 1j * self.D0 / 2 * self.Omega**2
        return prop_spatial + prop_temporal

    def _dispersion_operator(self) -> np.ndarray:
        """Return the 3D dispersion eigenvalues.

        Include both spatial K^2/(2k) and temporal D0/2*Omega^2 dispersion.
        """
        return (
            0.5 * (self.Kxx**2 + self.Kyy**2) / self.k
            + abs(self.D0) / 2 * self.Omega**2
        )

    def _norm_target(self, integral_ndim: int) -> Any:
        """Return the energy a pulse is normalized to rather than a power.

        Args:
            integral_ndim (int): How many axes the field's integral has.

        Returns:
            Any: The energy, one value per member in a batch.
        """
        return per_member(self.energy, integral_ndim, len(self._last_axes))

    def plot_field(self, A_plot: np.ndarray, z: float) -> None:
        """Plot a field for monitoring.

        Args:
            A_plot (np.ndarray): Field to plot.
            z (float): Propagation distance in m.
        """
        A_plot = self._to_plot_array(A_plot, 3)
        fig, ax = plt.subplots(2, 2, layout="constrained", figsize=(10, 10))
        fig.suptitle(rf"Field at $z$ = {z:.2e} m")
        ext_real = [
            np.min(self.X) * MM_PER_M,
            np.max(self.X) * MM_PER_M,
            np.min(self.Y) * MM_PER_M,
            np.max(self.Y) * MM_PER_M,
        ]
        ext_time = [
            np.min(self.T) * US_PER_S,
            np.max(self.T) * US_PER_S,
            np.min(self.X) * MM_PER_M,
            np.max(self.X) * MM_PER_M,
        ]
        rho = self._plot_density_scale * np.abs(A_plot) ** 2
        phi = np.angle(A_plot)
        rho_xy = rho[:, :, self.NZ // 2]
        phi_xy = phi[:, :, self.NZ // 2]
        # The field is (NY, NX, NZ): the xt plane holds a row, not a column.
        rho_xt = rho[self.NY // 2, :, :]
        phi_xt = phi[self.NY // 2, :, :]
        time_labels = (r"$t$ ($\mu s$)", r"$x$ ($mm$)")
        plot_panel(
            fig,
            ax[0, 0],
            rho_xy,
            ext_real,
            r"Intensity in $xy$ plane at $t$=0",
            XY_MM_LABELS,
            self._plot_density_label,
        )
        plot_panel(
            fig,
            ax[0, 1],
            phi_xy,
            ext_real,
            r"Phase in $xy$ plane at $t$=0",
            XY_MM_LABELS,
            "Phase (rad)",
            **PHASE_STYLE,
        )
        plot_panel(
            fig,
            ax[1, 0],
            rho_xt,
            ext_time,
            r"Intensity in $xt$ plane at $y$=0",
            time_labels,
            self._plot_density_label,
            aspect="auto",
        )
        plot_panel(
            fig,
            ax[1, 1],
            phi_xt,
            ext_time,
            r"Phase in $xt$ plane at $y$=0",
            time_labels,
            "Phase (rad)",
            aspect="auto",
            **PHASE_STYLE,
        )
        show_if_possible()
