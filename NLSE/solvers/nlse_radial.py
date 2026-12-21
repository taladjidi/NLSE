"""NLSE_radial: NLSE on a cylindrically symmetric beam, on a Hankel grid.

The field is sampled at the nodes of the quasi-discrete Hankel transform of
order 0 (Guizar-Sicairos and Gutierrez-Vega, J. Opt. Soc. Am. A 21, 53 (2004)),
the grid alkalichi's radial solver uses: node n at ``r_n = j_n R / j_N``, with
``j_n`` the zeros of J0 and R the window's radius. The transform is the
symmetric real matrix T, applied as ``s^-1 T (m (T (s A)))`` for a multiplier m
diagonal in k: no dense operator is built for a step.
"""

import math
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np

from ..kernels import moments
from ..utils import __BACKEND__
from .nlse_1d import NLSE_1d
from .units import Unit, in_units

# Node counts whose zeros and Hankel matrix are kept on the host: the matrix
# is 8 N^2 bytes, 32 MiB at 2048 nodes.
HANKEL_CACHE_SIZE = 2


@lru_cache(maxsize=HANKEL_CACHE_SIZE)
def _bessel_zeros(nodes: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the first ``nodes`` zeros of J0, the next one, and |J1| at the first.

    Args:
        nodes (int): Nodes of the grid.

    Returns:
        tuple: ``(roots, last, j1_roots)``, float64.
    """
    # Loaded at first use: scipy.special slows the package's import.
    from scipy.special import j1, jn_zeros

    zeros = jn_zeros(0, nodes + 1)
    roots, last = zeros[:-1], float(zeros[-1])
    return roots, last, np.abs(j1(roots))


def radial_grid(
    nodes: int, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the quasi-discrete Hankel grid of ``nodes`` nodes up to ``radius``.

    Args:
        nodes (int): Nodes of the grid.
        radius (float): Radius of the window in m.

    Returns:
        tuple: The radii in m, the wavenumbers in rad/m, the scale ``s`` the
            transform weighs the field by (m), and each node's area in m^2, so
            that ``sum(area * f)`` is the integral of f over the disc. float64.
    """
    roots, last, j1_roots = _bessel_zeros(nodes)
    radii = roots * radius / last  # alkalichi's order of operations: same bits
    scale = radius / j1_roots
    return radii, roots / radius, scale, 4 * np.pi * scale**2 / last**2


@lru_cache(maxsize=HANKEL_CACHE_SIZE)
def hankel_matrix(nodes: int) -> np.ndarray:
    """Return T, the transform's symmetric real matrix: ``T @ T`` is about 1.

    Args:
        nodes (int): Nodes of the grid.

    Returns:
        np.ndarray: ``(nodes, nodes)`` float64, read-only (it is shared).
    """
    from scipy.special import j0

    roots, last, j1_roots = _bessel_zeros(nodes)
    matrix = 2 * j0(np.outer(roots, roots) / last)
    matrix /= np.outer(j1_roots, j1_roots) * last
    matrix.flags.writeable = False
    return matrix


class NLSE_radial(NLSE_1d):
    """A class to solve NLSE on a cylindrically symmetric beam.

    NLSE_1d's arguments, with the power of the whole beam in W, ``window`` the
    diameter of the disc and ``NX`` its nodes. The field is ``(..., NX)``, one
    value per radius ``X``; the power integrates it over the disc with the
    nodes' areas ``node_area``.
    """

    UNITS: ClassVar[dict[str, Unit]] = {**NLSE_1d.UNITS, "power": "W"}
    _AXIS_LABEL = "Radius r in mm"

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

        Args:
            alpha (float): Intensity loss in 1/m: I = I0 exp(-alpha z).
            power (float): Power of the beam in W: the field is scaled so that
                ``c eps0 / 2 * sum(|E|^2 * node_area)`` is the power.
            window (float): Diameter of the computational disc in m.
            n2 (float): Non linear coeff in m^2/W.
            V (np.ndarray): Potential, dimensionless as in `NLSE`, one value per
                node.
            L (float): Length of the medium in m.
            NX (int, optional): Number of nodes. Defaults to 1024.
            Isat (float): Saturation intensity in W/m^2, positive; np.inf for none.
            nl_length (float): Non-local length in m, as in `NLSE_1d`: the
                response is ``1 / (1 + nl_length^2 k^2)`` on the Hankel grid.
            wvl (float, optional): Wavelength in m. Defaults to 780 nm.
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL" or "MLX". Defaults to the backend
                NLSE picked when it was imported.
        """
        super().__init__(
            alpha=alpha,
            power=power,
            window=window,
            n2=n2,
            V=V,
            L=L,
            NX=NX,
            Isat=Isat,
            nl_length=nl_length,
            wvl=wvl,
            backend=backend,
        )

    def _build_grid(self) -> None:
        """Build the Hankel grid on the disc of diameter ``window[0]``.

        ``X`` holds the radii in float32, as every solver's axes, so that a
        field built from them is complex64; the areas and the scale are float64.
        """
        radii, self.Kx, self.hankel_scale, self.node_area = radial_grid(
            self.NX, self.window[0] / 2
        )
        self.X = radii.astype(np.float32)
        self._last_axes = (-1,)

    def _relative_area(self) -> np.ndarray:
        """Return the nodes' areas over their mean: the weights of a sum over nodes."""
        return self.node_area / self.node_area.mean()

    def _node_area(self) -> np.ndarray:
        """Return the nodes' areas in m^2, as `_grid_on_device` builds them."""
        return self.node_area

    def _can_fuse(self) -> bool:
        """Whether the fused kernels serve the run: never, they transform by FFT.

        Returns:
            bool: False.
        """
        return False

    def _build_fft_plan(self, A: Any) -> list:
        """Return no plan: the Hankel transform is a product (`_radial_multiply`).

        Args:
            A (Any): The field.

        Returns:
            list: Empty.
        """
        return []

    def _update_propagator_fft(self) -> None:
        """Keep no twin carrying 1/N: the Hankel transform has none to skip."""
        self._propagator_fft = None
        self._propagator_fft_origin = None

    def _hankel_on_device(self, dtype: np.dtype) -> tuple[Any, Any]:
        """Return T and the scale s at the field's real width, on the backend.

        Args:
            dtype (np.dtype): Complex dtype of the field.

        Returns:
            tuple: ``(matrix, scale)``.
        """
        real = np.dtype(self._real_dtype(dtype))
        key = (self.NX, float(self.window[0]), "hankel", real.str, self._backend.name)
        return self._dispersion_cached(key, self._hankel_sent, real)

    def _hankel_sent(self, real: np.dtype) -> tuple[Any, Any]:
        """Send T and s to the backend at width ``real``."""
        return (
            self._backend.from_numpy(
                np.ascontiguousarray(hankel_matrix(self.NX), real)
            ),
            self._backend.from_numpy(np.ascontiguousarray(self.hankel_scale, real)),
        )

    def _native_bypassed(self, *, rk4: bool) -> tuple[type, tuple]:
        """Return NLSE_radial as the owner of the steps a native segment replaces.

        Its Hankel steps are what ``Segment.hankel`` describes, on a backend that
        takes_hankel_segments, ``_radial_multiply`` among them; elsewhere the
        owner stays NLSE, whose ``_apply_linear_step`` this overrides, so the run
        steps on the host.

        Args:
            rk4 (bool): Whether the run is RK4's.

        Returns:
            tuple: The owner and the names of its bypassed methods.
        """
        owner, bypassed = super()._native_bypassed(rk4=rk4)
        if self._backend.takes_hankel_segments:
            return NLSE_radial, (*bypassed, "_radial_multiply")
        else:
            return owner, bypassed

    def _native_hankel(self, A: Any) -> tuple[Any, Any]:
        """Return T and s for the segment, at A's real width, on the backend.

        Args:
            A (Any): The segment's field.
        """
        return self._hankel_on_device(self._field_dtype(A))

    def _radial_multiply(self, A: Any, multiplier: Any, increment: bool) -> Any:
        """Return ``[A +] s^-1 T (multiplier (T (s A)))``, in place where it can be.

        Args:
            A (Any): Field ``(..., NX)``.
            multiplier (Any): ``(NX,)``, complex at A's width.
            increment (bool): Add the product to A.

        Returns:
            Any: The result.

        Raises:
            ValueError: If the multiplier is not one value per node: a batched
                wavelength's, which NLSE refuses alike.
        """
        if multiplier.size != self.NX:
            raise ValueError(
                f"NLSE_radial takes one multiplier of {self.NX} nodes, "
                f"not {tuple(multiplier.shape)}"
            )
        else:
            matrix, scale = self._hankel_on_device(self._field_dtype(A))
            return self._backend.kernels.radial_multiply(
                A, multiplier, matrix, scale, increment
            )

    def _apply_linear_step(self, A: Any, propagator: Any, plans: list) -> Any:
        """Apply the propagator in Hankel space: ``P - 1`` added where by increment.

        Args:
            A (Any): Field to propagate.
            propagator (Any): As ``_build_propagator`` builds it.
            plans (list): Unused: none.

        Returns:
            Any: The propagated field.
        """
        return self._radial_multiply(
            A, propagator, self._steps_by_increment(self._field_dtype(A))
        )

    def _apply_dispersion(self, A: Any, operator: Any, plans: list) -> Any:
        """Multiply A by RK4's dispersion operator in Hankel space.

        Args:
            A (Any): Field.
            operator (Any): The operator ``_dispersion_on_device`` built.
            plans (list): Unused: none.

        Returns:
            Any: The result.
        """
        return self._radial_multiply(A, operator, False)

    def _multiply_in_fourier_space(
        self, A: Any, multiplier: Any, plans: list, unnorm: bool
    ) -> Any:
        """Multiply by an operator diagonal in k, in Hankel space.

        Args:
            A (Any): Field.
            multiplier (Any): ``(NX,)`` operator, complex at A's width.
            plans (list): Unused: none.
            unnorm (bool): Unused: the transform has no 1/N.

        Returns:
            Any: The result.
        """
        return self._radial_multiply(A, multiplier, False)

    def _nonlocal_response_sent(self, dtype: np.dtype, unnorm: bool) -> Any:
        """Send the response to the backend: no 1/N to fold in.

        Args:
            dtype (np.dtype): Complex dtype of the field whose intensity it smooths.
            unnorm (bool): Unused: the transform has no 1/N.

        Returns:
            Any: The response, on the backend.
        """
        response = np.ascontiguousarray(self._nonlocal_response(), dtype=dtype)
        return self._backend.from_numpy(response)

    def _power_density(self, E_in: Any) -> Any:
        """Return a field's power per node over ``c epsilon_0 / 2``, where it is.

        Args:
            E_in (Any): The field, ``(*batch, NX)``, on the host or the backend.

        Returns:
            Any: ``|E_in|^2`` times the node's area, at the field's real width.
        """
        density = (E_in * E_in.conj()).real
        if isinstance(E_in, np.ndarray):
            return density * self.node_area.astype(density.dtype)
        else:
            real = self._real_dtype(self._field_dtype(E_in))
            area = self._grid_on_device("area", self._node_area, real, E_in.shape)
            return density * area

    def _field_norm(self, A: Any) -> float:
        """Return ``sum |A|^2`` over the nodes, each weighed by its relative area.

        Args:
            A (Any): The field, where the backend keeps it.

        Returns:
            float: The sum, which the linear step conserves.
        """
        real = self._real_dtype(self._field_dtype(A))
        weights = self._grid_on_device("weights", self._relative_area, real, A.shape)
        rows = self._backend.kernels.intensity_moments(A, 1, first=weights)
        return float(rows[0, moments.FIRST])

    def _kinetic_rate(self, A: Any) -> float:
        """Return the dispersion's rate over the field's Hankel spectrum, on the host.

        The transform keeps ``sum |T (s A)|^2`` (Parseval), so ``|T (s A)|^2``
        is the spectral density per node.

        Args:
            A (Any): Normalized field, wherever the backend keeps it.

        Returns:
            float: ``|sum |g|^2 D| / sum |g|^2|``, g = T (s A), or 0 for no field.
        """
        host = np.asarray(self._as_host_array(A))
        spectrum = (host * self.hankel_scale) @ hankel_matrix(self.NX)
        density = (spectrum * spectrum.conj()).real
        total = density.sum()
        rate = (density * self._dispersion_eigenvalues()).sum()
        return abs(float(rate / total)) if total > 0 else 0.0

    def _field_moments(self, A: Any, trailing: int) -> np.ndarray:
        """Return `NLSE._field_moments`'s columns, sums weighed by node area, on the host.

        ``PEAK`` stays the largest ``|A|^2``; every sum weighs a node by its
        area over the mean area (`_relative_area`).

        Args:
            A (Any): Field, wherever the backend keeps it.
            trailing (int): Axes one block spans.

        Returns:
            np.ndarray: ``(*blocks, MOMENTS)`` float64.
        """
        A = np.asarray(self._as_host_array(self._broadcast_to_run_batch(A)))
        batch = A.shape[: A.ndim - trailing]
        members = math.prod(batch)
        density = (A * A.conj()).real.astype(np.float64).reshape(members, -1)
        weighted = density * np.broadcast_to(self._relative_area(), A.shape).reshape(
            members, -1
        )
        Isat = self._as_host_array(self._constant("_Isat_conv"))
        isat = np.broadcast_to(
            Isat, np.broadcast_shapes(np.shape(Isat), (*batch, *(1,) * trailing))
        )
        rows = np.zeros((members, moments.MOMENTS))
        rows[:, moments.SUM] = weighted.sum(axis=1)
        rows[:, moments.PEAK] = density.max(axis=1)
        for column, build in (
            (moments.FIRST, self._potential_magnitude),
            (moments.SECOND, self._potential_absorption),
        ):
            grid = build()
            if grid is not None:  # no potential: the column stays 0
                grid = np.broadcast_to(grid, A.shape).reshape(members, -1)
                rows[:, column] = (weighted * grid).sum(axis=1)
        saturation = np.reshape(isat, (members, -1)).max(axis=1)[:, None]
        rows[:, moments.SATURATED] = (
            weighted * density / (1 + density / saturation)
        ).sum(axis=1)
        return rows.reshape((*batch, moments.MOMENTS))
