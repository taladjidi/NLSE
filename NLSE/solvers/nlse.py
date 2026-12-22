#!/usr/bin/env python3
# @author: Tangui Aladjidi / Clara Piekarski
"""NLSE Main module."""

import contextlib
import functools
import inspect
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping
from functools import partial
from typing import Any, ClassVar, TypeVar

import numpy as np
import numpy.typing as npt
from scipy.constants import c, epsilon_0

from ..backends import Backend, fastest_backend_supporting, get_backend
from ..backends.backend import (
    Coupling,
    Drive,
    LinearStep,
    Method,
    Segment,
    Splitting,
    require_member,
)
from ..kernels import moments
from ..kernels.chi import PEAK_DTYPE
from ..kernels.templating import Rk4StageMode
from ..utils import __BACKEND__
from .chi_medium import ChiTable
from .parameter import GridAttribute, Parameter
from .run import HostStepper, Propagation, StepFactory
from .step_size import (
    DEFAULT_MIN_STEPS as DEFAULT_MIN_STEPS,
    DEFAULT_PHASE_PER_STEP as DEFAULT_PHASE_PER_STEP,
    RK4_STABILITY_RADIUS as RK4_STABILITY_RADIUS,
    StepSize,
)
from .units import Unit, in_units

# How many propagators to keep. Building one costs one exponential on the
# device, so the cache stays small and bounded: an adaptive step asks for a
# new one every few steps.
PROPAGATOR_CACHE_SIZE = 8
# Entries _dispersion_cache keeps: operators, nonlocal responses and step-size
# grids, per dtype and field shape. A coupled nonlocal run with a complex V,
# cycling both widths, a batch of 3 and both methods, holds 11 (measured, CNLSE
# and DDGPE, every backend); 8 rebuilt them every out_field call.
DISPERSION_CACHE_SIZE = 16
# I = c epsilon_0 / 2 |E|^2, in W/V^2: the intensity of a field in V/m, in W/m^2.
INTENSITY_PER_FIELD_SQUARED = c * epsilon_0 / 2
M2_PER_CM2 = 1e-4  # W/m^2 to W/cm^2, the unit the plots draw intensity in
# m to mm, the unit the plots draw transverse axes in; its inverse takes
# wavenumbers from 1/m to 1/mm.
MM_PER_M = 1e3
# The dtypes out_field takes, by name: an MLX array's dtype is mlx.core.complex64.
FIELD_DTYPES = ("complex64", "complex128")
# The module of an MLX array's type, which out_field takes on the MLX backend.
MLX_MODULE = "mlx.core"

# Largest departure of the dispersion operator from one term per axis, as a
# fraction of its largest element, at which the propagator is still built as a
# product of one factor per axis. NLSE's and GPE's sit at round-off, 1.8e-16 to
# 3.0e-16 measured at 256 to 4096 points; a cross term sits orders above.
SEPARABLE_RTOL = 1e-12
# Largest |factor| of the complex64 increment's separable form, 2^23 (float32's
# 1/eps): the blocked step's column pass sums NY spectra (each up to N |A|) times
# rows + offsets, < 3.4e38 while |A| < 1.5e17 at 4096^2. A mode losing more than
# 2^23 N a step has P = 0 to complex64 either way; one gaining it, a diverging run.
INCREMENT_FACTOR_BOUND = 1 / float(np.finfo(np.float32).eps)
# Points of the slabs the separability test reads at a time (16 MiB of
# complex128), so a volume's operator is never doubled in memory.
SEPARABLE_SLAB_POINTS = 1 << 20

# Yoshida's triple jump, which makes a fourth-order step out of three Strang
# ones: S4(h) = S2(w1 h) S2(w0 h) S2(w1 h), with 2*w1 + w0 = 1. The middle
# weight is negative, which is what buys the order and what makes the scheme
# unsuitable for a lossy medium -- a backwards step there amplifies.
_CBRT2 = 2.0 ** (1.0 / 3.0)
YOSHIDA_WEIGHTS = (
    1.0 / (2.0 - _CBRT2),
    -_CBRT2 / (2.0 - _CBRT2),
    1.0 / (2.0 - _CBRT2),
)
# The longest sub-step a Yoshida step takes, in units of the step itself. The
# phase limits are written per real-space application, so they bind on this.
YOSHIDA_SPAN = max(abs(w) for w in YOSHIDA_WEIGHTS)

# Colorbar height as a fraction of its panel's (dimensionless), in every plot.
COLORBAR_SHRINK = 0.6


# Fraction of a step below which a distance left over is round-off in
# distance / step rather than real propagation (dimensionless): z / dz for 237
# steps comes to 237.00000000000003, which must still be 237 whole steps.
STEP_ROUNDOFF = 1e-9

# Transformed axes the nonlinear step is folded into the linear step at: 2D,
# the plans cuFFT links store callbacks into here, checked against in
# tests/backends/test_fft_propagator_fusion.py, and the CPU's blocked step.
# Also the only transform a propagator is offered as one factor per axis for.
FUSED_TRANSFORM_AXES = 2

# NY of a 1D solver (points): a line is one row.
LINE_ROWS = 1

# The methods a native segment (Backend.open_segment) takes the place of:
# a subclass overriding any of them, or an instance one is set on, steps on the
# existing path instead.
NATIVE_BYPASSED = (
    "_split_step",
    "split_step_yoshida",
    "_yoshida_propagators",
    "_nonlinear_step",
    "_linear_then_nonlinear",
    "_linear_nonlinear_step",
    "_apply_linear_step",
    "_blocked_linear_step",
    "_open_strang_bracket",
    "_close_strang_bracket",
)
# The same, for an RK4 run: what split_step_RK4 calls in place of a split step.
RK4_BYPASSED = (
    "split_step_RK4",
    "_split_step_RK4_fused",
    "_RK4_fused_stage",
    "_RK4_rhs",
    "_apply_dispersion",
)
# The same, for a non-local run alone: a local one never calls them.
NONLOCAL_BYPASSED = ("_nonlocal_intensity", "_nonlocal_response")

# What a medium attribute is outside the medium, where it is not 0: no table,
# and no saturation, so a grid of it leaves the run's terms numbers there.
OUTSIDE_MEDIUM = {"chi": None, "I_sat": np.inf, "I_sat2": np.inf}

# Relative difference between the solver's wavelength and a chi table's past
# which the table is refused (dimensionless): float64 round-off of 2 pi / k.
CHI_WAVELENGTH_RTOL = 1e-9

# Relative rounding of the run's peak |A|^2, which the chi kernels keep in a
# float32 (kernels/chi.py PEAK_DTYPE): its machine epsilon, 2^-23.
CHI_PEAK_RTOL = float(np.finfo(PEAK_DTYPE).eps)


# Backends that render to a file rather than a window. Calling show() on one
# does nothing except warn, and a library should not warn a user for the
# backend matplotlib picked.
_NON_INTERACTIVE_BACKENDS = frozenset(
    {"agg", "pdf", "ps", "svg", "template", "cairo", "pgf"}
)
# imshow arguments of every phase panel: a cyclic map from -pi to pi rad.
PHASE_STYLE = {"cmap": "twilight_shifted", "vmin": -np.pi, "vmax": np.pi}
# Axis labels of a transverse-plane panel, extents in mm.
XY_MM_LABELS = ("x (mm)", "y (mm)")


def _increment_factors(first: np.ndarray, rest: np.ndarray, n_fft: int) -> tuple:
    """Return ``(rows, columns, offsets)`` of (P - 1)/N = (rows + offsets) columns.

    For P = exp(f + g), f along the first axis and g over the others:
    ``(expm1(f) + 1 - exp(-g)) exp(g) = exp(f + g) - 1``, each term small. NumPy's
    complex ``expm1`` is ``expm1(a) cos b - 2 sin^2(b / 2) + i exp(a) sin b`` for
    a + ib, without exp(z) - 1's cancellation near 0.

    Args:
        first (np.ndarray): f dz, along the first axis.
        rest (np.ndarray): g dz, over the others.
        n_fft (int): N the rows and offsets are divided by, 1 for none.

    Returns:
        tuple: ``(expm1(f) / N, exp(g), -expm1(-g) / N)``, complex128.
    """
    first, rest = (np.asarray(term, dtype=np.complex128) for term in (first, rest))
    return np.expm1(first) / n_fft, np.exp(rest), -np.expm1(-rest) / n_fft


def show_if_possible() -> bool:
    """Show the current figure, where the backend can show anything.

    Returns:
        bool: True if the figure was shown.
    """
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() in _NON_INTERACTIVE_BACKENDS:
        return False
    plt.show()
    return True


def panels(rows: int, columns: int, figsize: tuple[float, float]) -> tuple[Any, Any]:
    """Return a new constrained figure and its axes, as ``plt.subplots``.

    pyplot loads here, at the first plot: it is a third of the package's import time.

    Args:
        rows (int): Rows of axes.
        columns (int): Columns of axes.
        figsize (tuple): Width and height of the figure in inches.

    Returns:
        tuple: The figure and its axes.
    """
    import matplotlib.pyplot as plt

    return plt.subplots(rows, columns, layout="constrained", figsize=figsize)


def plot_panel(
    fig: Any,
    ax: Any,
    image: np.ndarray,
    extent: list,
    title: str,
    labels: tuple[str, str],
    colorbar: str,
    **style: Any,
) -> None:
    """Draw one image panel: the image, its title, axis labels and colorbar.

    Row 0 is the smallest coordinate: ``origin="lower"`` draws it at the
    bottom, where without it it would be on top.

    Args:
        fig (matplotlib.figure.Figure): Figure the colorbar goes in.
        ax (matplotlib.axes.Axes): Axes to draw in.
        image (np.ndarray): Image to draw, its rows along the vertical axis.
        extent (list): ``[left, right, bottom, top]``, in the units of ``labels``.
        title (str): Panel title.
        labels (tuple of str): ``(xlabel, ylabel)``.
        colorbar (str): Colorbar label.
        **style (Any): Further ``imshow`` arguments, such as ``PHASE_STYLE``.
    """
    im = ax.imshow(image, extent=extent, origin="lower", **style)
    ax.set_title(title)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    fig.colorbar(im, ax=ax, shrink=COLORBAR_SHRINK, label=colorbar)


# Whichever solver from_dict is called on, for the type it returns.
Solver = TypeVar("Solver", bound="NLSE")
# Parameter kinds to_dict leaves out: a subclass's *args and **kwargs, which
# name no attribute to read back.
VARIADIC_KINDS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
# Relative gap between a dict's k and the k its arguments rebuild that is
# round-off: wvl = 2 pi / k in to_dict, k = 2 pi / wvl in the constructor (GPE:
# m = k, wvl = 2 pi / m, k = 2 pi / wvl) are two divisions, each off by at
# most u = eps / 2, so at most 2u = eps in all; twice that, for margin.
K_RTOL = 2 * np.finfo(np.float64).eps
WVL_LABEL = "the wavelength (wvl)"
WAVENUMBER_LABEL = "the wavenumber (k, k2)"


def refuse_sequence(name: str, value: Any) -> None:
    """Refuse a parameter given as a list or tuple, which is not an array.

    Args:
        name (str): The parameter's name in the solver's own terms.
        value (Any): The value the caller gave.

    Raises:
        TypeError: Naming the parameter, when the value is a list or a tuple.
    """
    if isinstance(value, (list, tuple)):
        raise TypeError(
            f"{name} is a {type(value).__name__}: pass a numpy or backend "
            "array, or a scalar. Lists are not accepted for parameters."
        )


def one_number(value: Any, label: str) -> float:
    """Return a one-value parameter as a float, refusing a batch.

    A run builds its propagator once, from one k, so the wavelength and the
    wavenumber are one number, though a one-value array holds it.

    Args:
        value (Any): The number, as given: a float or a one-value array.
        label (str): What ``value`` is, for the error message.

    Returns:
        float: ``value`` as a float.

    Raises:
        ValueError: If ``value`` does not hold exactly one number.
    """
    if np.size(value) != 1:
        raise ValueError(f"{label} is one number per run, not shape {np.shape(value)}")
    return float(np.reshape(value, ()))


def periodic_axis(extent: Any, n: int) -> tuple[np.ndarray, np.floating, np.ndarray]:
    """Return one periodic axis of the grid and its Fourier wavenumbers.

    Args:
        extent (float): Width of the window along the axis, in m.
        n (int): Number of points.

    Returns:
        tuple: The ``n`` float32 coordinates from ``-extent / 2``, the last one
            ``extent / n`` short of ``extent / 2`` (the axis is periodic); their
            spacing in m; and the float64 wavenumbers in rad/m, in FFT order.
    """
    coordinates, step = np.linspace(
        -extent / 2, extent / 2, num=n, endpoint=False, retstep=True, dtype=np.float32
    )
    wavenumbers = 2 * np.pi * np.fft.fftfreq(n, d=step)
    return coordinates, step, wavenumbers


def check_saturation(host: Any, label: str) -> None:
    """Refuse a saturation that is not positive: np.inf is none.

    Args:
        host (Any): The saturation on the host: one value or one per simulation.
        label (str): Its argument's name, for the error message.

    Raises:
        ValueError: If a value is 0, negative, NaN or None (NaN as a float).
    """
    if not np.all(np.asarray(host, dtype=float) > 0):
        raise ValueError(f"{label} must be positive, np.inf for none: got {host}")


def per_member(value: Any, batch_ndim: int, inner_ndim: int) -> Any:
    """Return a batched parameter with one value per member of the batch.

    A value with no more axes than the batch is read as shaped like the batch;
    one with more must be n2's full shape, every axis of the batch included.

    Args:
        value (Any): A scalar, an array shaped like the batch, or one shaped
            like n2: the batch's axes, then an axis of length 1 for each of
            the field's other axes.
        batch_ndim (int): How many axes the batch has.
        inner_ndim (int): How many other axes the field has: the grid's, and
            the components' for a coupled solver.

    Returns:
        Any: The value without its axes of length 1, or as it came.

    Raises:
        ValueError: If the value has more axes than the batch and is not
            shaped like n2.
    """
    shape = np.shape(value)
    if len(shape) <= batch_ndim:
        return value
    batch_shape, rest = shape[:-inner_ndim], shape[-inner_ndim:]
    if len(batch_shape) > batch_ndim or rest != (1,) * inner_ndim:
        raise ValueError(
            f"a batched value of shape {shape} fits neither a batch of "
            f"{batch_ndim} axes nor that batch followed by {inner_ndim} axes of "
            "length 1, the shape n2 takes"
        )
    return np.reshape(value, batch_shape)


class NLSE(StepSize):
    """A class to solve NLSE."""

    # The physical parameters a batch may give per member, by storage slot: the
    # one list the batch checks and the tests read. CNLSE extends it.
    BATCHABLE_PARAMETERS: ClassVar[tuple] = ("n2", "V", "alpha", "I_sat")
    # The grid: fixed at construction, a new grid is a new solver.
    NX = GridAttribute()
    NY = GridAttribute()
    window = GridAttribute()

    # What plot_field draws and how it labels it. GPE and DDGPE integrate the
    # same equation for a density rather than an optical intensity, and their
    # axis is a time; stating the difference is enough, so they inherit the
    # plotting itself rather than restating fifty lines of matplotlib.
    _plot_density_scale = INTENSITY_PER_FIELD_SQUARED * M2_PER_CM2
    _plot_density_label = r"Intensity (W/cm$^2$)"
    _plot_axis_symbol = "z"
    _plot_axis_unit = "m"
    _plot_axis_format = ".2e"
    _plot_components = (r"\psi_1", r"\psi_2")

    # Step just taken, for callbacks that need it -- callbacks receive
    # (simu, A, z, i, *args) and have no other way to see it. Written by the
    # propagation loop, meaningless outside one, and not a way to set the step:
    # a callback changes it by *returning* a new one.
    _current_delta_z: float | None = None
    # Step the loop takes next. It is not the one just taken when that one was
    # cut to land on L or z, and it is the one a controller has to scale.
    _step_in_force: float | None = None
    # Method and splitting of the last run started, for the limit a callback
    # holds its step to (_max_dz_in_force). Written by out_field.
    _scheme_in_force: tuple[Method, Splitting] = (Method.SPLIT_STEP, Splitting.LIE)
    # Distance the run in progress covers, for a callback that needs a length
    # where the solver has no medium (L = 0). Written by the callback loop.
    _run_distance: float = 0.0
    # An additive drive the propagation calls on each half of every step, as
    # (callable, args), each call over a _current_delta_z of half the step and
    # ending at the time it is given; DDGPE's callback path. None: undriven.
    _excitation: tuple | None = None
    # Axes of an unbatched field beside the grid's: the coupled solvers' one
    # component axis.
    _component_axes = 0
    # Everything the medium provides: set to its value outside the medium (0,
    # or OUTSIDE_MEDIUM's) once the propagation leaves it, re-derived by
    # _precompute_step_constants, and restored when the run ends, so a
    # callback's assignment does not outlive the run; subclasses extend it.
    _medium_attrs = ("n2", "alpha", "chi", "I_sat")
    # The medium's terms a parameter may give per grid point, by storage slot,
    # and the step constants made of them; the coupled solvers add theirs.
    _MEDIUM_SLOTS: ClassVar[tuple] = ("alpha", "n2", "I_sat")
    _MEDIUM_CONSTANTS: ClassVar[tuple] = ("_alpha_half", "_g", "_Isat_conv")
    # A run's step constants spread to the field's grid, by name, where a term
    # varies over it and the backend's kernels index the field (_spread_medium);
    # None: the kernels take each as a number.
    _medium: dict | None = None
    # The potentials a run scales, each a grid of its own batch; the coupled
    # solvers add their second component's.
    _potential_attrs: tuple[str, ...] = ("V",)
    # set_medium calls and couplings (CNLSE.omega) set during runs: a callback's
    # makes the run reopen its segment, since a stepper holds both as it opened.
    _media_set = 0
    # Whether this solver's Lie step is exactly the inside of its Strang step.
    # DDGPE's is not: it drives and it adds noise. The coupled solvers opt out too.
    _lie_step_is_strang_body = True

    # Set per run rather than derived from the parameters, so they are None
    # until a run sets them up. Declared here so reading one before that is a
    # plain attribute access rather than a getattr with a default at each site.
    _V_scaled: Any = None
    # Half the wavenumber at the run's width (_step_constants): set only in a run.
    _k_half: Any = None
    # ((batch, dtype), the chi(I) table's kernel arguments at the run's k for
    # that field), rebuilt by _chi_arguments when a field of another batch or
    # width steps, and the largest |A|^2 the run's steps read, a float32 the
    # kernel raises: set only in a chi run.
    _chi_step: tuple | None = None
    _chi_peak: Any = None
    _propagator_fft: Any = None
    # (twin, dtype, delta_z, cache_key): a twin _update_propagator_fft made
    # from a propagator _build_propagator built, what for and under which
    # state. Factors only while the twin and the state are both still these.
    _propagator_fft_origin: tuple | None = None
    # Run state besides the step constants; _forget_run_state clears it.
    _run_state_attrs: tuple[str, ...] = (
        "_V_scaled",
        "_medium",
        "_chi_step",
        "_chi_peak",
        "_propagator_fft",
        "_propagator_fft_origin",
    )
    # The medium as its susceptibility chi(I), in place of n2, alpha and Isat,
    # or None for the saturable Kerr medium. Set after construction.
    chi: ChiTable | None = None
    # Largest intensity in W/m^2 the last run's chi(I) steps read; a warning
    # says when it passed the table's last node, where chi is held.
    chi_max_intensity: float | None = None
    # Key and dispersion eigenvalues, for the last configuration only: one
    # float64 grid, 33.5 MB at 2048x2048.
    _eigenvalues: tuple[tuple, np.ndarray] | None = None
    # Declared for type checkers: a list of the backend's plan objects
    # (assigned None in __init__). The propagator is a property, further down.
    plans: Any = None

    # The unit of each physical constructor argument: a plain number is taken
    # to be in it, a pint quantity is converted to it (see units.py).
    UNITS: ClassVar[dict[str, Unit]] = {
        "alpha": "1/m",
        "power": "W",
        "window": "m",
        "n2": "m**2/W",
        "V": "dimensionless",
        "L": "m",
        "Isat": "W/m**2",
        "nl_length": "m",
        "wvl": "m",
    }

    # The attribute to_dict reads each constructor argument back from, where
    # the two names differ; any other argument is read by its own name.
    _argument_attributes: ClassVar[dict[str, str]] = {"Isat": "I_sat", "wvl": "wl"}
    # Attributes a run reads that no constructor argument sets, which to_dict
    # adds to the arguments: the coupled solvers' second component.
    _attribute_parameters: tuple[str, ...] = ()

    @in_units
    def __init__(
        self,
        *,
        alpha: float | np.floating,
        power: float | np.floating,
        window: float | tuple[float, float] | list[float] | np.ndarray,
        n2: float | np.floating,
        V: npt.NDArray[np.complexfloating | np.floating] | None,
        L: float | np.floating,
        NX: int = 1024,
        NY: int = 1024,
        Isat: float | np.floating = np.inf,
        nl_length: float | np.floating = 0,
        wvl: float | np.floating = 780e-9,
        backend: str = __BACKEND__,
    ) -> None:
        """Instantiate the simulation.

        Each argument `UNITS` names also takes a pint quantity of that
        unit's dimension (``pip install ".[units]"`` in a clone), converted
        to the unit and stripped by every constructor of the chain, a
        subclass's first (`units.in_units`). An attribute assigned after
        construction is not converted: it takes a plain number in that unit.

        Solves ``i d/dz psi = -1/(2 k0) (d2/dx2 + d2/dy2) psi - k0/2 V psi
        - k0/2 n2 c eps0 |psi|^2 psi``, here without the loss and the
        saturation: docs/physics_problem.md has the whole equation.

        Args:
            alpha (float): Intensity loss in 1/m: I = I0 exp(-alpha z).
            power (float): Power in W
            window (float, list, tuple or np.ndarray): Computational window in the
                transverse plane in m.
                Can be different in x and y: a list, tuple or 1-d array of two.
            n2 (float): Non linear coeff in m^2/W
            V (np.ndarray or None):
                Potential on the grid, dimensionless: twice the local change of
                the refractive index, so a uniform index change dn is V = 2 dn
                and adds the phase k0 dn z. None for no potential.
            L (float): Length in m of the nonlinear medium
            NX (int, optional): Number of points in the x direction.
                Defaults to 1024.
            NY (int, optional): Number of points in the y direction.
                Defaults to 1024.
            Isat (float): Saturation intensity in W/m^2, positive; np.inf for
                none.
            nl_length (float): Non-local length in m, of a diffusive non-locality: the
                interaction reads the intensity smoothed by
                1 / (1 + nl_length^2 K^2) in Fourier space. 0 is local.
            wvl (float): Wavelength in m
            backend (str, optional):
                Backend name: "CPU", "CUPY", "CL" or "MLX". Defaults to the backend
                NLSE picked when it was imported.

        Raises:
            ValueError: If an Isat is not positive: 0, negative, NaN or None.
        """
        # list of physical parameters
        self._backend: Backend = get_backend(backend)
        self.n2 = n2
        self.V = V
        self.k = 2 * np.pi / one_number(wvl, WVL_LABEL)
        self.L = L  # length of the non linear medium
        self.alpha = alpha
        self.power = power
        self.I_sat = Isat
        # number of grid points in X (even, best is power of 2 or low prime
        # factors)
        self.NX = NX
        self.NY = NY
        # A tuple, so that neither the caller's list nor an item assignment
        # can move the extent under the grid built from it.
        if isinstance(window, tuple):
            self.window = window
        elif np.ndim(window) == 1:
            self.window = tuple(np.asarray(window).tolist())
        else:
            self.window = (window, window)
        self._build_grid()
        self._forget_device_state()
        self.nl_length = nl_length
        # A Python float, which takes the field's precision in a product.
        self._norm_constant = INTENSITY_PER_FIELD_SQUARED

    def _build_grid(self) -> None:
        """Build the NY x NX grid: its axes, meshgrids and wavenumbers.

        Sets too the axes a field's grid takes and the area of a cell, which
        ``_prepare_output_array`` weighs the intensity by. The 1D solvers override
        it to build a line, with no y axis and no meshgrid; NLSE_3d adds its
        time axis afterwards.
        """
        self.X, self.delta_X, self.Kx = periodic_axis(self.window[0], self.NX)
        self.Y, self.delta_Y, self.Ky = periodic_axis(self.window[1], self.NY)
        self.XX, self.YY = np.meshgrid(self.X, self.Y)
        self.Kxx, self.Kyy = np.meshgrid(self.Kx, self.Ky)
        self._last_axes = (-2, -1)
        # A Python float, which takes the field's precision in a product.
        self._norm_grid_factor = float(self.delta_X * self.delta_Y)

    # The public surface: a solver is built, asked to propagate, and plotted.
    # split_step and split_step_RK4 are the single-step primitives out_field
    # drives (split_step through _split_step, its body without the member
    # check); they are public because a caller may want one step at a time.
    @property
    def backend(self) -> str:
        """Return the backend used for the simulation."""
        return self._backend.name

    @backend.setter
    def backend(self, value: str) -> None:
        """Set the backend, dropping the arrays the previous one built."""
        self._backend = get_backend(value)
        self._forget_device_state()

    def to_numpy(self, array: Any) -> np.ndarray:
        """Return a copy of an array of the solver's backend as a NumPy array.

        For a callback's ``A`` and for the result of a run given a device
        array, which live on the backend's device: ``np.asarray`` raises on a
        CuPy array and wraps a PyOpenCL one as an object array.

        Args:
            array (Any): NumPy, CuPy, PyOpenCL or MLX array.

        Returns:
            np.ndarray: A host copy, on the CPU backend too: it does not follow
                the field as the run goes on.
        """
        if isinstance(array, np.ndarray):
            return np.array(array)
        return np.asarray(self._backend.to_numpy(array))

    @property
    def k(self) -> float:
        """Return the wavenumber in rad/m, which every run reads."""
        return self._k

    @k.setter
    def k(self, value: Any) -> None:
        """Set the wavenumber in rad/m: one number per run, not a batch."""
        self._k = one_number(value, WAVENUMBER_LABEL)

    @property
    def I_sat(self) -> Any:
        """Return the saturation intensity in W/m^2, np.inf for none."""
        return self._I_sat

    @I_sat.setter
    def I_sat(self, value: Any) -> None:
        """Set the saturation intensity in W/m^2: positive, or one per simulation.

        Raises:
            ValueError: If a value is not positive (``check_saturation``).
        """
        check_saturation(self._as_host_array(value), "Isat")
        self._I_sat = value

    @property
    def wl(self) -> float:
        """Return the wavelength in m, ``2 pi / k``."""
        return 2 * np.pi / self.k

    @wl.setter
    def wl(self, value: float) -> None:
        """Set the wavelength in m, through ``k``, which every run reads.

        On the coupled solvers it moves ``k2`` too, unless ``k2`` was set.
        """
        self.k = 2 * np.pi / one_number(value, WVL_LABEL)

    def to_dict(self) -> dict[str, Any]:
        """Return the arguments that rebuild this solver as it now runs.

        Each constructor argument is read back from the solver, so one
        reassigned since is given as it now is, a plain number in its unit
        in `UNITS`; the attributes no argument sets follow, then ``k``, the
        wavenumber in force. ``wvl`` (GPE: ``m``) is ``2 pi / k``, which can
        miss k's last bit on the way back, so `from_dict` restores ``k``.
        Arrays are the solver's own, not copies; the window is a tuple.
        ``json.dumps`` takes the dict when it holds no array and no
        float32; the default ``Isat`` is written Infinity.

        An argument is read from the attribute of its own name, or from the
        one `_argument_attributes` gives it. A subclass's own arguments must
        be stored as attributes of the same name, or listed in its own
        `_argument_attributes`; its ``*args`` and ``**kwargs`` are left out.
        So a subclass that hands its base's arguments on through
        ``**kwargs`` gets only its own back, and `from_dict` on that dict
        raises the constructor's `TypeError` for the missing ones.

        Returns:
            dict: Argument or attribute name to value, as `from_dict` takes it.
        """
        arguments = {
            name: self._argument_value(name) for name in self._argument_names()
        }
        attributes = {name: getattr(self, name) for name in self._attribute_parameters}
        return {**arguments, **attributes, "k": self.k}

    @classmethod
    def _argument_names(cls) -> list[str]:
        """Return the constructor's parameter names, the variadic ones left out.

        Returns:
            list of str: Parameter names, in the signature's order.
        """
        parameters = inspect.signature(cls).parameters.values()
        return [p.name for p in parameters if p.kind not in VARIADIC_KINDS]

    def _argument_value(self, name: str) -> Any:
        """Return one constructor argument as the solver now holds it.

        Args:
            name (str): The argument's name in the constructor.

        Returns:
            Any: The attribute's value.
        """
        return getattr(self, self._argument_attributes.get(name, name))

    @classmethod
    def from_dict(cls: type[Solver], parameters: Mapping[str, Any]) -> Solver:
        """Return a solver built from what `to_dict` returned.

        The solver is built from the constructor arguments. A ``k`` in the
        dict then replaces the one they give if the two agree to round-off
        (`K_RTOL`), which restores its last bit; a dict without ``k`` builds
        from ``wvl`` (GPE: ``m``) alone.

        Args:
            parameters (Mapping):
                Constructor arguments, and any of the attributes `to_dict` adds,
                which are set once the solver is built.

        Returns:
            NLSE: The solver, of the class this is called on.

        Raises:
            ValueError: If the dict's ``k`` is not the one its arguments give, as when
                ``wvl`` was edited and ``k`` was not.
        """
        attributes = [name for name in cls._attribute_parameters if name in parameters]
        set_after = {*attributes, "k"}
        simu = cls(**{n: v for n, v in parameters.items() if n not in set_after})
        if "k" in parameters:
            simu._restore_k(parameters["k"])
        for name in attributes:
            setattr(simu, name, parameters[name])
        return simu

    def _restore_k(self, k: float) -> None:
        """Set a saved k that the rebuilt one matches up to round-off.

        Args:
            k (float): The wavenumber `to_dict` saved.

        Raises:
            ValueError: If ``k`` is further than `K_RTOL` from the solver's own.
        """
        if abs(k - self.k) <= K_RTOL * abs(self.k):
            self.k = k
        else:
            raise ValueError(
                f"{type(self).__name__}.from_dict: k = {k!r} in the dict, but its "
                f"other arguments give k = {self.k!r}; remove the key 'k' to "
                "build from them alone"
            )

    def out_field(
        self,
        E_in: np.ndarray,
        z: float,
        delta_z: float | None = None,
        plot: bool = False,
        splitting: Splitting = Splitting.LIE,
        method: Method = Method.SPLIT_STEP,
        verbose: bool = False,
        normalize: bool = True,
        callback: list[Callable] | Callable | None = None,
        callback_args: list[tuple] | tuple = (),
    ) -> np.ndarray:
        """Propagate the field at a distance z.

        This function propagates the field E_in over a distance z by
        calling the split step function in a loop.

        Args:
            E_in (np.ndarray or mx.array): Input field. With normalize=True
                (the default) only its profile and phase matter: it is rescaled to
                the solver's power; with normalize=False it is the field in V/m
                (GPE: its density amplitude). An MLX array only on the MLX
                backend.
            z (float): Propagation distance in m, not negative.
            delta_z (float, optional):
                Step to propagate with. Defaults to None, meaning the solver
                derives one from the field: a step that imprints a fixed phase
                per step, against the same energy rates the stability and
                accuracy limits are built from. Either is capped where it would
                leave the method's region of convergence, with a warning only for
                a step given here. A negative step propagates backwards over z.
            plot (bool, optional): Plots the results. Defaults to False.
            splitting (Splitting, optional):
                How the linear and nonlinear parts are composed, *not* the
                floating-point width. Defaults to ``Splitting.LIE``.

                - ``Splitting.LIE``: one nonlinear application per step,
                  O(dz), one transform pair.
                - ``Splitting.STRANG``: the nonlinear step split around the
                  linear one, O(dz^2) globally, one transform pair. The scalar
                  solvers also merge the touching half steps of consecutive
                  steps.
                - ``Splitting.YOSHIDA``: three Strang sub-steps
                  composed to O(dz^4), three transform pairs. Worth it only in
                  complex128 -- see the warning it raises otherwise.

                The floating-point width comes from ``E_in``: pass a complex128
                field for float64 arithmetic. A backend without it (MLX, an
                OpenCL device without fp64) hands the run, with a warning, to the
                fastest one that has it. The propagator is built to match,
                because the kernels select their precision from the field and
                then read the propagator with it.
            method (Method, optional): Integration method,
                ``Method.SPLIT_STEP`` or ``Method.RK4``. Defaults to
                ``Method.SPLIT_STEP``.
            verbose (bool, optional): Prints the time the run took.
                Defaults to False.
            normalize (bool, optional): Normalize the field to the total power.
                Defaults to True.
            callback (callable, optional): Callback function.
                Defaults to None.
            callback_args (tuple or list of tuples, optional):
                Additional arguments for the callback, or one tuple per callback
                when ``callback`` is a list. Defaults to no arguments for every
                callback.

        Returns:
            np.ndarray: Propagated field in proper units V/m; an array of the
            backend's (cupy, mx) where E_in is one.

        Raises:
            TypeError: If delta_z is complex: imaginary time is not supported;
                if splitting is not a `Splitting` member or method not a
                `Method` member, a string included; if E_in is not complex64
                or complex128, or is an MLX array off the MLX backend.
            ValueError: If delta_z is zero or not finite, or if z is negative or
                not finite.
        """
        field_dtype = self._check_run(E_in, z, delta_z, method, splitting)
        E_in = self._broadcast_to_run_batch(E_in)
        if method is not Method.RK4:
            # RK4 does not split, so the advice would be about a scheme not run.
            self._warn_about_splitting(splitting, field_dtype)
        # Rebuilt below once delta_z is settled; drop the previous run's so
        # the transfer does not carry it.
        self.propagator = None
        with self._arrays_on_device(field_dtype):
            V = self.V
            A, A_sq = self._set_up_run(E_in, method, field_dtype, normalize=normalize)
            delta_z = self._settle_delta_z(A, z, delta_z, method, splitting)
            self._build_run_propagator(field_dtype, delta_z, method)
            steps = StepFactory(self, method, splitting, [A], A_sq, V)
            A = self._run_propagation(
                steps, z, delta_z, callback, callback_args, verbose
            )
            if self._backend.is_device_backend and isinstance(E_in, np.ndarray):
                # A callback or an excitation may have kept A, which the
                # caller's writes must miss.
                kept = bool(callback) or self._excitation is not None
                transfer = self._backend.to_numpy if kept else self._backend.handed_over
                A = transfer(A)
        if plot:
            self.plot_field(A, z)
        return A

    def _set_up_run(
        self, E_in: Any, method: Method, field_dtype: np.dtype, *, normalize: bool
    ) -> tuple[Any, Any]:
        """Set up a run of E_in under the medium set now, inside ``_arrays_on_device``.

        Args:
            E_in (Any): The field, broadcast to the run's batch.
            method (Method): Integration method.
            field_dtype (np.dtype): Its complex dtype, the run's.
            normalize (bool): Scale it to the power first.

        Returns:
            tuple: The run's field ``A`` and its modulus squared ``A_sq``, on the
                backend.
        """
        A, A_sq = self._prepare_output_array(E_in, normalize)
        self.plans = self._build_fft_plan(A)
        # The step constants first: they decide whether RK4 needs an intensity.
        self._precompute_step_constants(self.V, field_dtype)
        if method is Method.RK4:
            self._allocate_rk4_buffers(A)
        self._start_chi_run(method)
        return A, A_sq

    def _settled_delta_z(
        self,
        E_in: Any,
        z: float,
        delta_z: float | None,
        method: Method,
        splitting: Splitting,
        *,
        warn: bool = True,
    ) -> float:
        """Return the step ``out_field(E_in, z, delta_z, normalize=False)`` takes now.

        Settled as the run settles it, under the medium set now, without the run.

        Args:
            E_in (Any): The field, checked and broadcast to the run's batch.
            z (float): Propagation distance.
            delta_z (float or None): The step given, None to derive one.
            method (Method): Integration method.
            splitting (Splitting): Splitting.
            warn (bool): Warn when a given step is lowered; False for a step
                the caller derived here before.

        Returns:
            float: The step, signed like the one given.
        """
        field_dtype = self._field_dtype(E_in)
        self.propagator = None  # as out_field drops it: not carried to the device
        with self._arrays_on_device(field_dtype):
            A, _ = self._set_up_run(E_in, method, field_dtype, normalize=False)
            return self._settle_delta_z(A, z, delta_z, method, splitting, warn=warn)

    def _check_run(
        self,
        E_in: Any,
        z: float,
        delta_z: float | None,
        method: Method,
        splitting: Splitting,
    ) -> np.dtype:
        """Refuse what ``out_field`` cannot run; move a run off a backend without its width.

        Args:
            E_in (Any): The field, ``(*batch, *grid)``.
            z (float): Propagation distance.
            delta_z (float or None): Step, or None for the solver to derive one.
            method (Method): Integration method.
            splitting (Splitting): Splitting.

        Returns:
            np.dtype: The field's complex dtype, the run's.

        Raises:
            TypeError: As ``out_field`` raises it.
            ValueError: As ``out_field`` raises it.
        """
        self._check_distance_and_step(z, delta_z)
        require_member(splitting, Splitting)
        require_member(method, Method)
        self._check_field(E_in)
        field_dtype = self._field_dtype(E_in)
        self._check_precision_support(field_dtype)
        return field_dtype

    def _check_field(self, E_in: Any) -> None:
        """Refuse a field ``out_field`` cannot propagate.

        Args:
            E_in (Any): The field, ``(*batch, *grid)``.

        Raises:
            ValueError: If its shape does not end in the grid's.
            TypeError: If it is not complex64 or complex128, or is an MLX array
                off the MLX backend.
        """
        if E_in.shape[self._last_axes[0] :] != self._grid_shape:
            raise ValueError(
                f"E_in has shape {E_in.shape}, which does not end in the "
                f"grid's {self._grid_shape}"
            )
        elif str(E_in.dtype).rsplit(".", 1)[-1] not in FIELD_DTYPES:
            raise TypeError(f"E_in must be complex64 or complex128, not {E_in.dtype}")
        elif type(E_in).__module__ == MLX_MODULE and self._backend.name != "MLX":
            raise TypeError(
                f"E_in is an MLX array and this solver runs on {self._backend.name}: "
                "pass np.asarray(E_in), or build the solver with backend='MLX'"
            )
        else:
            self._check_batch_support(E_in)

    def _settle_delta_z(
        self,
        A: Any,
        z: float,
        delta_z: float | None,
        method: Method,
        splitting: Splitting,
        *,
        warn: bool = True,
    ) -> float:
        """Return the run's step: the one given, or derived, capped to the scheme's limits.

        The field does not change until the run, so its rates are reduced
        once and shared by every limit.

        Args:
            A (Any): The normalized field, on the backend.
            z (float): Propagation distance.
            delta_z (float or None): The step given, None to derive one.
            method (Method): Integration method.
            splitting (Splitting): Splitting.
            warn (bool): Warn when a given step is lowered.

        Returns:
            float: The step, signed like the one given.
        """
        rates = self._step_rates(A, method)
        warn = warn and delta_z is not None
        if delta_z is None:
            delta_z = self._default_delta_z(A, method, z, rates)
        self._scheme_in_force = (method, splitting)
        delta_z = self._capped_delta_z(delta_z, A, method, rates, warn=warn)
        if splitting is Splitting.YOSHIDA:
            yoshida_max = self._max_dz_in_force(A, rates, backward=delta_z < 0)
            delta_z = math.copysign(min(abs(delta_z), yoshida_max), delta_z)
        return delta_z

    def _build_run_propagator(
        self, field_dtype: np.dtype, delta_z: float, method: Method
    ) -> None:
        """Build the run's propagator, cache-backed, and its transform twin.

        Args:
            field_dtype (np.dtype): Complex dtype of the field.
            delta_z (float): The run's step.
            method (Method): Integration method: RK4 adds the dispersion
                operator rather than multiplying by an exponential.
        """
        if method is Method.RK4:
            self.propagator = self._dispersion_on_device(field_dtype)
        else:
            # Yoshida builds its own three alongside this one, which is still
            # what a partial step and the solver's own reporting read.
            self.propagator = self._build_propagator(field_dtype, delta_z)
        self._update_propagator_fft()

    def split_step(
        self,
        A: np.ndarray,
        A_sq: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        delta_z: float,
        splitting: Splitting = Splitting.LIE,
    ) -> np.ndarray:
        """Split step function for one propagation step.

        Args:
            A (np.ndarray): Field to propagate; on the coupled solvers both
                components, of shape (2, NY, NX).
            A_sq (np.ndarray): Field modulus squared.
            V (np.ndarray): Potential field (can be None).
            propagator (np.ndarray): Propagator matrix; on the coupled
                solvers one per component. ``P - 1``, not P, where the field
                steps by increment (complex64, ``_steps_by_increment``),
                as ``_build_propagator`` builds it: a P passed there is read as
                ``P - 1`` and the field comes out about doubled.
            plans (list): List of FFT plan objects from backend.
            delta_z (float):
                Step to take. Must match the propagator, which was built from it.
            splitting (Splitting, optional):
                Order of the split step: ``Splitting.LIE`` applies the
                nonlinear step once, ``Splitting.STRANG`` splits it around the
                linear step. Not the floating-point width, which follows the
                field. Defaults to ``Splitting.LIE``.

        Returns:
            np.ndarray: The propagated field.

        Raises:
            TypeError: If splitting is not a `Splitting` member, a string
                included.
        """
        require_member(splitting, Splitting)
        return self._split_step(A, A_sq, V, propagator, plans, delta_z, splitting)

    def _split_step(
        self,
        A: np.ndarray,
        A_sq: np.ndarray,
        V: np.ndarray | None,
        propagator: np.ndarray,
        plans: list,
        delta_z: float,
        splitting: Splitting,
    ) -> np.ndarray:
        """Take ``split_step``'s step, ``splitting`` already a member.

        The per-step path calls this, so the member check runs once per call
        to a public entry rather than once per step.
        """
        V_scaled = self._scaled_potential(V, A)

        # Fused fast path (CL, MLX). Not eligible with a non-local response,
        # which smooths |A|^2 between the linear and the nonlinear step.
        if (
            self._backend.has_fused_split_step
            and self._is_local_kerr()
            and self._can_fuse()
        ):
            kernels = self._backend.kernels
            alpha_half, g, Isat_conv = self._nl_constants()
            dz = delta_z / 2 if splitting is Splitting.STRANG else delta_z
            prop, unnorm = self._fused_propagator(propagator)
            # One grid's rows: the graph broadcasts them over a batch.
            factors = (
                partial(self._propagator_factors, prop, unnorm, A.shape[-2])
                if len(self._last_axes) == FUSED_TRANSFORM_AXES
                else None
            )
            return kernels.split_step_fused(
                A,
                prop,
                V_scaled,
                dz,
                alpha_half,
                g,
                Isat_conv,
                splitting,
                plans[0],
                unnorm_ifft=unnorm,
                factors=factors,
            )

        # First half-step (only for Splitting.STRANG)
        if splitting is Splitting.STRANG:
            A = self._nonlinear_step(A, A_sq, V_scaled, delta_z / 2)

        # Linear propagation, then the second half-step (always executed),
        # the whole step for Lie splitting
        dz_step = delta_z / 2 if splitting is Splitting.STRANG else delta_z
        return self._linear_then_nonlinear(
            A, A_sq, V_scaled, propagator, plans, dz_step
        )

    def _nonlinear_step(self, A, A_sq, V_scaled, dz):
        """Apply the real-space part of the step: interaction, potential, loss.

        Both halves of a Strang step do exactly this and differed only in the
        distance, so they are one method. It is also what brackets a merged
        run -- see ``_open_strang_bracket`` and ``_close_strang_bracket``.

        Args:
            A (np.ndarray): Field, modified in place on the array backends.
            A_sq (np.ndarray):
                Scratch for the intensity. Only used by the non-local path, which
                has to smooth it before the kernel reads it.
            V_scaled (np.ndarray or None): Pre-scaled potential, or None.
            dz (float): Distance this application advances by. May be negative, which is
                how the bracket undoes its last half step.

        Returns:
            np.ndarray: The field.
        """
        kernels = self._backend.kernels
        if self.chi is not None:
            return kernels.chi_medium(A, V_scaled, dz, *self._chi_arguments(A))
        alpha_half, g, Isat_conv = self._nl_constants()

        if self.nl_length > 0 or self._medium is not None:
            # The smoothing needs the intensity as an array of its own, so
            # the kernel that computes it inline cannot be used; nor can it
            # read a medium on the grid.
            A_sq = self._intensity(A, A_sq)
            if V_scaled is None:
                return self._nl_kernel("nl_prop_without_V")(
                    A, A_sq, dz, alpha_half, g, Isat_conv
                )
            return self._nl_kernel("nl_prop")(
                A, A_sq, dz, alpha_half, V_scaled, g, Isat_conv
            )
        if V_scaled is None:
            return kernels.square_mod_nl_prop(A, dz, alpha_half, g, Isat_conv)
        return kernels.square_mod_nl_prop_v(A, V_scaled, dz, alpha_half, g, Isat_conv)

    def _fuses_nonlinear_into_transform(self) -> bool:
        """Whether the nonlinear step may run inside the linear step's last pass.

        Only where the backend has a step for it (a store callback on CUPY,
        blocked passes on CPU), the response is local (a non-local one smooths
        |A|^2 between the transform and the step), and the transform is 2D.

        Returns:
            bool: True to try ``kernels.linear_nonlinear_step``.
        """
        return (
            self._backend.has_linear_nonlinear_step
            and self._is_local_kerr()
            and len(self._last_axes) == FUSED_TRANSFORM_AXES
        )

    def _is_local_kerr(self) -> bool:
        """Whether the medium is the local saturable Kerr one the fused steps compute.

        Not with a non-local response, which smooths |A|^2 between the
        transform and the step, nor with a chi(I) table, which only
        ``_nonlinear_step`` reads, nor with a medium on the grid, which they
        take as numbers.

        Returns:
            bool: True if a fused step may stand in for ``_nonlinear_step``.
        """
        return self.nl_length == 0 and self.chi is None and self._medium is None

    def _intensity(self, A: Any, A_sq: Any) -> Any:
        """Return A's intensity in A_sq, convolved with the response if non-local.

        Args:
            A (Any): The field.
            A_sq (Any): Scratch of A's shape at its real width.

        Returns:
            Any: The intensity the nonlinear kernels read.
        """
        if self.nl_length > 0:
            return self._nonlocal_intensity(A, A_sq)
        else:
            return self._backend.kernels.square_mod(A, A_sq)

    def _nl_kernel(self, name: str) -> Callable:
        """Return the kernel ``name``, or its grid twin under a medium on the grid.

        Args:
            name (str): A kernel that takes the medium's constants as numbers.

        Returns:
            Callable: ``grid_<name>`` while ``_medium`` is set, else ``name``.
        """
        prefix = "" if self._medium is None else "grid_"
        return getattr(self._backend.kernels, prefix + name)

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

    def _broadcast_to_run_batch(self, E_in: Any) -> Any:
        """Return E_in broadcast up to the batch its parameters hold, where it is.

        The medium's terms, the potentials and a chi table may each hold more
        simulations than the field;
        a scalar run, and its step-size rates, are then the field broadcast to
        them, on every backend. A coupled run is not broadcast
        (``CNLSE._broadcast_to_run_batch``).

        Args:
            E_in (Any): The field, ``(*batch, *components, *grid)``.

        Returns:
            Any: E_in itself when its batch holds them all; else a new,
                contiguous field of the wider batch, a host array for a host
                one and a device array, made on the device, for a device one.

        Raises:
            ValueError: For batches that do not broadcast.
        """
        rank = len(self._last_axes)
        trailing = self._field_ndim
        field_batch = tuple(E_in.shape[: E_in.ndim - trailing])
        batch = self._run_batch(field_batch)
        if batch == field_batch:
            return E_in
        elif isinstance(E_in, np.ndarray):
            # A copy, not ascontiguousarray: that returns the read-only view
            # itself when the axes it adds are all of length 1.
            grid = E_in.shape[E_in.ndim - rank :]
            return np.broadcast_to(E_in, (*batch, *grid)).copy()
        else:
            return self._backend.broadcast_field(E_in, batch, rank)

    def _run_batch(self, field_batch: tuple) -> tuple:
        """Return the batch a scalar run holds: the field's and its parameters'.

        Args:
            field_batch (tuple): The field's axes before the grid's.

        Returns:
            tuple: The broadcast of the field's batch, the medium's terms',
                the potentials' and the chi table's.

        Raises:
            ValueError: Naming the parameter, if one does not broadcast against
                the grid or its batch against the others, before anything runs.
        """
        held = {
            self._parameter_name(name): getattr(self, name)
            for name in (*self._MEDIUM_SLOTS, *self._potential_attrs)
        }
        batch = field_batch
        if self.chi is not None:
            batch = self._broadcast_batches(batch, self.chi.chi.shape[:-1], "chi")
        rank = len(self._last_axes)
        for name, value in held.items():
            shape = np.shape(value)
            self._broadcast_batches(self._grid_shape, shape[len(shape) - rank :], name)
            batch = self._broadcast_batches(batch, self._parameter_batch(value), name)
        return batch

    def _broadcast_batches(self, shape: tuple, other: tuple, name: str) -> tuple:
        """Return the broadcast of two shapes, or refuse ``name``'s.

        Args:
            shape (tuple): The run's batch so far, or the grid.
            other (tuple): A parameter's batch, or its grid axes.
            name (str): The parameter's public name, for the message.

        Returns:
            tuple: Their broadcast.

        Raises:
            ValueError: If they do not broadcast.
        """
        try:
            return np.broadcast_shapes(shape, other)
        except ValueError:
            raise ValueError(
                f"{name} of axes {other} does not broadcast against {shape}: a "
                f"parameter lines up with the field's batch or with its grid of "
                f"{self._grid_shape}"
            ) from None

    def _parameter_batch(self, value: Any) -> tuple:
        """Return the simulations a parameter holds: its axes before the grid's.

        A coupled parameter of more axes carries the component axis, of length
        1, just before the grid's (``CNLSE._per_component``); it holds none.

        Args:
            value (Any): A parameter over the grid's axes, or a scalar.

        Returns:
            tuple: Its batch axes.
        """
        rank = len(self._last_axes)
        lead = np.shape(value)[: max(np.ndim(value) - rank, 0)]
        if np.ndim(value) > self._field_ndim:
            return lead[: len(lead) - self._component_axes]
        else:
            return lead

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

    def _check_chi_solver(self) -> None:
        """Refuse a solver that does not take a chi medium, a table or a map.

        Raises:
            NotImplementedError: For a solver whose step does not read a
                table, and whose potential is not chi (the coupled ones, GPE).
            ValueError: For NLSE_3d, whose time axis a continuous-wave chi
                does not describe.
        """
        if (
            type(self)._split_step is not NLSE._split_step
            or type(self)._step_constants is not NLSE._step_constants
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not take a chi medium"
            )
        elif len(self._last_axes) > FUSED_TRANSFORM_AXES:
            raise ValueError(
                "a chi medium is continuous-wave: NLSE_3d's time axis "
                "would read it as an instantaneous response, which it is not"
            )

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

    def _linear_then_nonlinear(self, A, A_sq, V_scaled, propagator, plans, dz):
        """Apply the linear step, then ``_nonlinear_step`` over ``dz``.

        In one pass over the field fewer where the backend can run the
        nonlinear step as the inverse transform stores its output; as the two
        steps one after the other where it cannot.

        Args:
            A (np.ndarray): Field, modified in place on the array backends.
            A_sq (np.ndarray): Scratch for the intensity, as in ``_nonlinear_step``.
            V_scaled (np.ndarray or None): Pre-scaled potential, or None.
            propagator (np.ndarray): Propagator matrix.
            plans (list): List of FFT plan objects from backend.
            dz (float): Distance the nonlinear step advances by.

        Returns:
            np.ndarray: The field.
        """
        if self._linear_nonlinear_step(A, V_scaled, propagator, plans, dz):
            return A
        A = self._apply_linear_step(A, propagator, plans)
        return self._nonlinear_step(A, A_sq, V_scaled, dz)

    def _linear_nonlinear_step(self, A, V_scaled, propagator, plans, dz) -> bool:
        """Take both steps in the backend's own step for them, where it takes them.

        Args:
            A (np.ndarray): Field, stepped in place if the step is taken.
            V_scaled (np.ndarray or None): Pre-scaled potential, or None.
            propagator (np.ndarray): Propagator matrix.
            plans (list): List of FFT plan objects from backend.
            dz (float): Distance the nonlinear step advances by.

        Returns:
            bool: True if taken; False, with A untouched, where the backend has no
                such step or declines this call.
        """
        if not self._fuses_nonlinear_into_transform():
            return False
        prop, unnorm = self._fused_propagator(propagator)
        # The callback's inverse transform does not normalize, so it needs
        # the propagator that carries 1/N. The factors are built when the
        # kernel asks: a step it declines costs no pass over the dispersion.
        return unnorm and self._backend.kernels.linear_nonlinear_step(
            A,
            prop,
            plans[0],
            V_scaled,
            dz,
            *self._nl_constants(),
            factors=partial(
                self._propagator_factors, prop, unnorm, A.size // A.shape[-1]
            ),
        )

    def _require_backend(self, supports: Callable, what: str) -> None:
        """Move to the fastest backend that can serve this run, and say so.

        A backend is a performance choice, not a physics one, so asking for
        one that cannot run the problem is answered by running the problem
        rather than by refusing it. Only raises when nothing installed can.

        Args:
            supports (Callable): Called with a backend; True if it can serve the run.
            what (str): What is being asked for, for the message.
        """
        if supports(self._backend):
            return
        asked = self._backend.name
        replacement = fastest_backend_supporting(supports)
        if replacement is None:
            raise NotImplementedError(
                f"No installed backend supports {what}. The {asked} backend "
                f"does not, and neither does anything else available here."
            )
        warnings.warn(
            f"The {asked} backend does not support {what}, so this solver "
            f"will use {replacement.name} instead — the fastest one available "
            f"that does. Pass backend='{replacement.name}' to choose it "
            f"yourself and silence this.",
            stacklevel=3,
        )
        self._backend = replacement
        self._forget_device_state()

    def _warn_about_splitting(
        self, splitting: Splitting, field_dtype: np.dtype
    ) -> None:
        """Say so when the splitting and the float width do not go together.

        The two are chosen separately and the useful combinations are not the
        obvious ones. In complex64 the answer is limited by round-off
        accumulating over steps rather than by the splitting, so a
        fourth-order scheme pays three transform pairs for accuracy the
        arithmetic cannot hold. In complex128 that floor is gone and the
        splitting is what is left, so Strang leaves a large factor on the
        table. Both are measured in docs/optimization-log.md.

        Args:
            splitting (Splitting): The composition asked for.
            field_dtype (np.dtype): Complex dtype the run will use.
        """
        single = np.dtype(field_dtype) == np.dtype(np.complex64)
        if splitting is Splitting.YOSHIDA:
            if single:
                warnings.warn(
                    "splitting=Splitting.YOSHIDA on a complex64 field: it costs three "
                    "transform pairs per step for an order the arithmetic "
                    "cannot use, because round-off over steps sets the error "
                    "long before the splitting does. Pass a complex128 field, "
                    "or use splitting=Splitting.STRANG.",
                    stacklevel=3,
                )
            if self._has_loss():
                warnings.warn(
                    "splitting=Splitting.YOSHIDA with loss: its middle sub-step runs "
                    "backwards, which amplifies instead of decaying. The "
                    "composition is still fourth order, but the intermediate "
                    "field is not physical and may overflow.",
                    stacklevel=3,
                )
        elif not single:
            warnings.warn(
                f"splitting={splitting} on a complex128 field: with the "
                "round-off floor out of the way the splitting error is what "
                "is left, and splitting=Splitting.YOSHIDA reaches a given accuracy "
                "for much less work.",
                stacklevel=3,
            )

    def _has_loss(self) -> bool:
        """Whether anything in the run removes norm from the field."""
        if self._peak_loss_half() != 0 or self.chi is not None:
            return True
        potentials = (getattr(self, name) for name in self._potential_attrs)
        return any(
            V is not None and np.iscomplexobj(V) and bool(np.any(np.imag(V) != 0))
            for V in potentials
        )

    def _yoshida_propagators(self, dtype: np.dtype, delta_z: float) -> list:
        """Build and place the propagator each Yoshida sub-step needs.

        Three sub-steps of different length need three propagators, and they
        are built once per step size rather than per step. Each is kept with
        its pre-normalized twin because ``_fused_propagator`` reads that twin
        off the solver rather than off its argument, so swapping one without
        the other would hand a kernel a propagator built for another distance.
        The twin's origin goes with it, or the sub-step is offered no factors.

        Args:
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): The whole Yoshida step.

        Returns:
            list: ``_linear_state()`` for each sub-step, in order.
        """
        states = []
        with self._linear_state_kept():
            for weight in YOSHIDA_WEIGHTS:
                self.propagator = self._build_propagator(dtype, weight * delta_z)
                self._update_propagator_fft()
                states.append(self._linear_state())
        return states

    def split_step_yoshida(
        self,
        A: np.ndarray,
        A_sq: np.ndarray,
        V: np.ndarray | None,
        propagators: list,
        plans: list,
        delta_z: float,
    ) -> np.ndarray:
        """Take one fourth-order Yoshida step.

        Three Strang sub-steps with weights summing to one, the middle of them
        backwards. That is what raises the order from two to four, and what
        rules the scheme out for a lossy medium, where a backwards step
        amplifies instead of decaying.

        Args:
            A (np.ndarray): Field, modified in place on the array backends.
            A_sq (np.ndarray): Scratch for the intensity, used by the non-local path.
            V (np.ndarray or None): Potential.
            propagators (list):
                ``_linear_state()`` per sub-step, from ``_yoshida_propagators``.
            plans (list): FFT plans.
            delta_z (float): The whole step. Each sub-step takes its own fraction of it.

        Returns:
            np.ndarray: The field.
        """
        saved = self._linear_state()
        try:
            for state, weight in zip(propagators, YOSHIDA_WEIGHTS):
                self._restore_linear_state(state)
                A = self._split_step(
                    A,
                    A_sq,
                    V,
                    self.propagator,
                    plans,
                    weight * delta_z,
                    Splitting.STRANG,
                )
        finally:
            self._restore_linear_state(saved)
        return A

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
                propagator,
                self._scaled_potential(V, A),
                delta_z,
                *self._nl_constants(),
                plans[0],
            )

        if not self._rk4_buffers_ready():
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
        if not self._rk4_buffers_ready():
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

    def plot_field(self, A_plot: np.ndarray, z: float) -> None:
        """Plot a field for monitoring.

        Args:
            A_plot (np.ndarray): Field to plot.
            z (float): Propagation distance, in this solver's axis units.
        """
        A_plot = self._to_plot_array(A_plot, 2)
        fig, ax = panels(1, 3, (15, 5))
        fig.suptitle(self._plot_title(z))
        ext_real = [
            np.min(self.X) * MM_PER_M,
            np.max(self.X) * MM_PER_M,
            np.min(self.Y) * MM_PER_M,
            np.max(self.Y) * MM_PER_M,
        ]
        ext_fourier = [
            np.min(self.Kx) / MM_PER_M,
            np.max(self.Kx) / MM_PER_M,
            np.min(self.Ky) / MM_PER_M,
            np.max(self.Ky) / MM_PER_M,
        ]
        rho = np.abs(A_plot) ** 2 * self._plot_density_scale
        phi = np.angle(A_plot)
        im_fft = np.abs(np.fft.fftshift(np.fft.fft2(A_plot)))
        plot_panel(
            fig,
            ax[0],
            rho,
            ext_real,
            "Intensity",
            XY_MM_LABELS,
            self._plot_density_label,
        )
        plot_panel(
            fig,
            ax[1],
            phi,
            ext_real,
            "Phase",
            XY_MM_LABELS,
            "Phase (rad)",
            **PHASE_STYLE,
        )
        plot_panel(
            fig,
            ax[2],
            im_fft,
            ext_fourier,
            "Fourier space",
            (r"$k_x$ (mm$^{-1}$)", r"$k_y$ (mm$^{-1}$)"),
            "Amplitude (a.u.)",
            cmap="nipy_spectral",
        )
        show_if_possible()

    # The non-local response. The interaction reads the intensity smoothed by
    # the Green function of a diffusion equation, applied as its transform on
    # the periodic grid the propagator uses.
    def _transverse_k_squared(self) -> np.ndarray:
        """Return the squared transverse wavenumber over the Fourier grid.

        The non-locality is the index diffusing across the beam, so only the
        transverse wavenumbers enter it: in 3D the time axis is left alone.
        The solvers on a 1D grid override this alone.

        Returns:
            np.ndarray: ``Kx^2 + Ky^2``, with the propagator's grid shape.
        """
        return self.Kxx**2 + self.Kyy**2

    def _nonlocal_response(self) -> np.ndarray:
        """Return the non-local response in Fourier space.

        ``1 / (1 + nl_length^2 K^2)`` is the transform of the diffusion
        equation's Green function: ``K0(r / l) / (2 pi l^2)`` in 2D and
        ``exp(-|x| / l) / (2 l)`` in 1D. It is 1 at ``K = 0``, so the smoothed
        intensity has the same total as the intensity.

        Returns:
            np.ndarray: The response, with the propagator's shape.
        """
        return 1 / (1 + self.nl_length**2 * self._transverse_k_squared())

    def _nonlocal_response_on_device(self, dtype: np.dtype) -> tuple[Any, bool]:
        """Return the response where the backend can use it, and if it has 1/N.

        Built once per grid, length, width and backend, and kept with the
        dispersion operators. Complex at the field's width, which is what the
        propagator kernels multiply by. Where the backend can skip the inverse
        transform's 1/N it is folded in here, as it is into the propagator.

        Args:
            dtype (np.dtype): Complex dtype of the field whose intensity it smooths.

        Returns:
            tuple: ``(response, unnorm_ifft)``.
        """
        unnorm = self._backend.supports_unnormalized_ifft
        key = (
            *self._propagator_rk4_cache_key(),
            "nl_response",
            float(self.nl_length),
            np.dtype(dtype).str,
            self._backend.name,
        )
        response = self._dispersion_cached(
            key, self._nonlocal_response_sent, dtype, unnorm
        )
        return response, unnorm

    def _nonlocal_response_sent(self, dtype: np.dtype, unnorm: bool) -> Any:
        """Send the response to the backend, with the transform's 1/N if unnorm.

        Args:
            dtype (np.dtype): Complex dtype of the field whose intensity it smooths.
            unnorm (bool): Whether to fold in the inverse transform's 1/N.

        Returns:
            Any: The response, on the backend.
        """
        response = self._nonlocal_response()
        if unnorm:
            response = response / math.prod(
                response.shape[ax] for ax in self._last_axes
            )
        return self._backend.from_numpy(np.ascontiguousarray(response, dtype=dtype))

    @staticmethod
    def _cached(
        cache: OrderedDict,
        key: tuple,
        build: Callable[..., Any],
        *args: Any,
        size: int = PROPAGATOR_CACHE_SIZE,
    ) -> Any:
        """Return ``cache[key]``, storing ``build(*args)`` there on a miss.

        Every cache of device arrays goes through here: past ``size`` entries
        the least recently used goes, so none grows with the steps, lengths or
        grids a solver has run.

        Args:
            cache (OrderedDict): The cache, oldest use first.
            key (tuple): What the entry was built for.
            build (Callable): Builds the entry from args.
            *args (Any): Arguments of build.
            size (int): Entries the cache keeps.

        Returns:
            Any: The entry.
        """
        if key in cache:
            cache.move_to_end(key)
        else:
            cache[key] = build(*args)
            while len(cache) > size:
                cache.popitem(last=False)
        return cache[key]

    def _dispersion_cached(
        self, key: tuple, build: Callable[..., Any], *args: Any
    ) -> Any:
        """Return `_cached` on ``_dispersion_cache``, of DISPERSION_CACHE_SIZE.

        Args:
            key (tuple): What the entry was built for.
            build (Callable): Builds the entry from args.
            *args (Any): Arguments of build.

        Returns:
            Any: The entry.
        """
        return self._cached(
            self._dispersion_cache, key, build, *args, size=DISPERSION_CACHE_SIZE
        )

    # The linear operator, and the propagator built from it. Subclasses override
    # _diffraction_rates or _axis_rates, and the keys; the caching is shared.
    def _diffraction_rates(self) -> tuple[float, ...]:
        """Return the factor of ``K^2`` in the linear phase rate.

        Returns:
            tuple[float, ...]: ``1 / (2 k)``, one per component.
        """
        return (0.5 / self.k,)

    def _axis_rates(self) -> tuple[tuple[np.ndarray, ...], ...]:
        """Return the linear phase rate as one term per axis of the grid.

        The operator is ``-1j`` times the outer sum of a component's terms. Each
        grid is read along its own axis. Subclasses with another dispersion
        override this or ``_diffraction_rates``.

        Returns:
            tuple[tuple[np.ndarray, ...], ...]: Per component, one 1D float64
                array per axis of the grid, in rad/m (GPE: rad/s).
        """
        # A line has no y axis to read.
        if len(self._last_axes) == 1:
            axes = (self.Kx,)
        else:
            axes = (
                self.Kyy.reshape(self.NY, -1)[:, 0],
                self.Kxx[0].reshape(self.NX, -1)[:, 0],
            )
        return tuple(
            tuple(rate * K**2 for K in axes) for rate in self._diffraction_rates()
        )

    def _dispersion_operator(self) -> np.ndarray:
        """Return the dispersion eigenvalues on the Fourier grid.

        The linear part of the right-hand side, as an array rather than one
        number, so the limiters can weight it by where the field actually has
        spectral weight.

        Returns:
            np.ndarray: The magnitude of ``_axis_rates`` summed over the Fourier
                grid, the faster component's where there are two.
        """
        grids = [
            functools.reduce(np.add.outer, [np.abs(rate) for rate in axes])
            for axes in self._axis_rates()
        ]
        return functools.reduce(np.maximum, grids)

    def _dispersion_eigenvalues(self) -> np.ndarray:
        """Return ``_dispersion_operator()``, built once per configuration.

        The energy rates read it (the step limiters do where a solver overrides
        ``_dispersion_operator``), and building it takes 4.8 ms at 2048x2048. A new
        ``_propagator_rk4_cache_key()`` replaces the grid kept.

        Returns:
            np.ndarray: The dispersion eigenvalues over the Fourier grid.
        """
        key = self._propagator_rk4_cache_key()
        if self._eigenvalues is None or self._eigenvalues[0] != key:
            self._eigenvalues = (key, self._dispersion_operator())
        return self._eigenvalues[1]

    def _max_dispersion_rate(self) -> float:
        """Return the largest dispersion eigenvalue in magnitude, cached.

        Returns:
            float: ``max |_dispersion_operator()|``.
        """
        key = (*self._propagator_rk4_cache_key(), "largest")
        return self._dispersion_cached(key, self._largest_rate)

    def _largest_rate(self) -> float:
        """Return what ``_max_dispersion_rate`` does, computed afresh.

        From the axis rates, or from the grid where ``_dispersion_operator`` is
        overridden.
        """
        if self._is_own("_dispersion_operator"):
            return float(
                max(
                    sum(np.abs(rate).max() for rate in axes)
                    for axes in self._axis_rates()
                )
            )
        else:
            return float(np.abs(self._dispersion_eigenvalues()).max())

    def _is_own(self, hook: str) -> bool:
        """Whether a hook is NLSE's own, not a subclass's or one set on the solver."""
        return getattr(getattr(self, hook), "__func__", None) is getattr(NLSE, hook)

    def _operator_key(self) -> tuple:
        """Return what the dispersion operator depends on: the grid and k.

        Both cache keys are built from it, so a solver whose operator reads
        more than this overrides it alone. It also holds for the operator's terms
        per axis, so an attribute read outside it (a loss of one's own) leaves a
        stale propagator for a new step too.

        Returns:
            tuple: ``(NX, NY, k)``.
        """
        return (self.NX, self.NY, float(self.k))

    def _propagator_cache_key(self, dtype: np.dtype, delta_z: float) -> tuple:
        """Return cache key for the split-step propagator."""
        return (*self._operator_key(), float(delta_z), np.dtype(dtype).str)

    def _propagator_rk4_cache_key(self) -> tuple:
        """Return cache key for the RK4 dispersion operator."""
        return (*self._operator_key(), Method.RK4)

    def _compute_propagator_rk4(self) -> np.ndarray:
        """Compute the raw dispersion operator for RK4 (no caching).

        Left at the width the grid gives it. ``_dispersion_on_device`` casts
        it to the field's, which is the one place that knows what the field
        is: computing it narrow and widening it afterwards would carry
        single-precision values in a double-precision array.
        """
        grids = [
            -1j * functools.reduce(np.add.outer, axes) for axes in self._axis_rates()
        ]
        return np.asarray(grids[0]) if len(grids) == 1 else np.array(grids)

    def _operator_on_grid(self) -> np.ndarray:
        """Return ``_compute_propagator_rk4()`` with the grid's extent on every axis.

        An override may return a row or a column, which the kernels, given one
        value per point of the field, cannot broadcast.

        Returns:
            np.ndarray: The operator, read-only: the axes before the grid's, then
                ``_grid_shape``.
        """
        operator = np.asarray(self._compute_propagator_rk4())
        lead = operator.shape[: -len(self._grid_shape)]
        return np.broadcast_to(operator, lead + self._grid_shape)

    def _build_propagator(self, dtype: np.dtype, delta_z: float) -> np.ndarray:
        """Build the linear propagation matrix with caching.

        Where the field steps by increment (``_steps_by_increment``: complex64)
        this is ``P - 1``, not P, and the step adds IFFT((P - 1) FFT(A)) to A. A
        subclass that overrides this has to return ``P - 1`` there too: P would be
        read as ``P - 1``, and the field come out about doubled.

        Args:
            dtype (np.dtype): Complex dtype of the field the propagator will multiply.
            delta_z (float):
                Step the propagator advances by. It is part of the cache key, so
                a run with a different step gets its own.

        Returns:
            np.ndarray: The propagator matrix: ``P - 1`` where the field steps
                by increment, else P.
        """
        cache_key = self._propagator_cache_key(dtype, delta_z)
        entry = self._cached(
            self._propagator_cache, cache_key, self._propagator_entry, dtype, delta_z
        )
        return entry[0]

    def _propagator_entry(self, dtype: np.dtype, delta_z: float) -> tuple:
        """Return a new propagator with what it was built for.

        So that ``_built_step`` can name the step of an array from its identity
        alone.

        Args:
            dtype (np.dtype): Complex dtype of the field the propagator will multiply.
            delta_z (float): Step the propagator advances by.

        Returns:
            tuple: ``(propagator, dtype, delta_z)``: ``P - 1`` where the field
                steps by increment (``_steps_by_increment``), else P.
        """
        if self._steps_by_increment(dtype):
            split = self._increment_planes(delta_z)
            if split is None:
                # On the host in complex128, rounded once: exp(z) - 1 at the field's
                # width would keep only the rounding of the 1 near K = 0.
                exponent = np.multiply(
                    self._operator_on_grid(), delta_z, dtype=np.complex128, order="C"
                )
                increment = np.expm1(exponent, out=exponent).astype(dtype)
                propagator = self._backend.from_numpy(increment)
            else:
                propagator = self._backend.increment_grid(*split, dtype)
            return propagator, np.dtype(dtype), delta_z
        else:
            operator = self._dispersion_on_device(dtype)
            propagator = self._backend.exp(operator * np.dtype(dtype).type(delta_z))
            return propagator, np.dtype(dtype), delta_z

    def _increment_planes(self, delta_z: float) -> tuple | None:
        """Return the factors of ``P - 1`` over delta_z, grid by grid.

        Args:
            delta_z (float): Step the propagator advances by.

        Returns:
            tuple or None: ``(lead, planes)`` as ``_dispersion_planes``, each plane
                the ``(rows, columns, offsets)`` of ``_increment_factors``; None
                without a split, or where a factor is not finite or is past
                INCREMENT_FACTOR_BOUND.
        """
        split = self._dispersion_planes()
        if split is None:
            return None
        lead, axes = split
        # What overflows here is declined below, and the grid is built whole.
        with np.errstate(over="ignore", invalid="ignore"):
            planes = tuple(
                _increment_factors(first * delta_z, rest * delta_z, 1)
                for first, rest in axes
            )
            bounded = all(
                np.abs(factor).max() <= INCREMENT_FACTOR_BOUND
                for plane in planes
                for factor in plane
            )
        return (lead, planes) if bounded else None

    def _steps_by_increment(self, dtype: np.dtype) -> bool:
        """Whether a field of dtype takes its linear step as A + IFFT((P - 1) FFT(A)).

        complex64 alone: its FFT round trip rounds the whole field, which the
        increment confines to the small term (docs/optimization-log.md).

        Args:
            dtype (np.dtype): Complex dtype of the field, as numpy's: a field's
                own (MLX's) through ``_field_dtype``.

        Returns:
            bool: True at complex64.
        """
        return dtype == np.complex64

    def _built_step(self, propagator: Any) -> tuple | None:
        """Return what ``_build_propagator`` built this very array for.

        By identity against the arrays it still holds, so an array assigned
        by hand, or one a subclass's override made of its own, has none.

        Args:
            propagator (Any): The array to look up.

        Returns:
            tuple or None:
                ``(dtype, delta_z, cache_key)``, the key being the solver's state
                at the build; None for an array it did not build.
        """
        for cache_key, (built, dtype, delta_z) in self._propagator_cache.items():
            if built is propagator:
                return dtype, delta_z, cache_key
        return None

    def _dispersion_planes(self) -> tuple | None:
        """Split each grid of the dispersion operator into one term per axis.

        Returns:
            tuple or None:
                ``(lead, planes)``: the operator's axes before the grid's (a
                coupled solver's components, else ``()``), and per grid
                ``(first, rest)``, complex128, with the grid equal to ``first``
                along its first axis plus ``rest`` over the others to within
                SEPARABLE_RTOL: ``rest`` is a row on a plane, an ``(x, t)`` plane
                on a volume. None for one axis, or where any grid has a cross term.
        """
        cache_key = (*self._propagator_rk4_cache_key(), "axes")
        return self._dispersion_cached(cache_key, self._split_dispersion)

    def _split_dispersion(self) -> tuple | None:
        """Return what ``_dispersion_planes`` does, computed afresh."""
        rank = len(self._last_axes)
        if rank < FUSED_TRANSFORM_AXES:
            return None
        if self._is_own("_compute_propagator_rk4"):
            # Summed from its axes, so there is no grid to build and check.
            rates = self._axis_rates()
            planes = tuple(
                (-1j * first, -1j * functools.reduce(np.add.outer, rest))
                for first, *rest in rates
            )
            return (() if len(rates) == 1 else (len(rates),)), planes
        operator = np.ascontiguousarray(self._operator_on_grid(), dtype=np.complex128)
        lead, grid = operator.shape[:-rank], operator.shape[-rank:]
        planes = tuple(map(self._split_operator, operator.reshape(-1, *grid)))
        return None if any(axes is None for axes in planes) else (lead, planes)

    def _dispersion_axes(self) -> tuple | None:
        """Return the one ``(first, rest)`` of ``_dispersion_planes``.

        Returns:
            tuple or None: None too for an operator of more axes than the
                solver's grid (a coupled solver's components).
        """
        split = self._dispersion_planes()
        return None if split is None or split[0] else split[1][0]

    @classmethod
    def _split_operator(cls, operator: np.ndarray) -> tuple | None:
        """Split one operator into a term along its first axis and one over the rest.

        Args:
            operator (np.ndarray): C-contiguous complex128 grid of 2 or more axes.

        Returns:
            tuple or None: ``(first, rest)`` as ``_dispersion_planes`` documents
                them; None past SEPARABLE_RTOL.
        """
        # Copied, or the cache would keep the whole grid alive through a view.
        rest = operator[0].copy()
        first = operator[(slice(None),) + (0,) * (operator.ndim - 1)]
        first = first - operator.flat[0]
        residual, largest = cls._separable_residual(operator, first, rest)
        return (first, rest) if residual <= SEPARABLE_RTOL * largest else None

    @classmethod
    def _separable_residual(
        cls, operator: np.ndarray, first: np.ndarray, rest: np.ndarray
    ) -> tuple[float, float]:
        """Return ``max |operator - first - rest|`` and ``max |operator|``.

        By slabs along the first axis, so no second grid is allocated.

        Args:
            operator (np.ndarray): C-contiguous complex128 grid.
            first (np.ndarray): One value per point of the first axis.
            rest (np.ndarray): A slab of ``operator`` over the other axes.

        Returns:
            tuple of float: The residual's and the operator's largest modulus.
        """
        rows = max(1, SEPARABLE_SLAB_POINTS // rest.size)
        scratch = np.empty((rows, *rest.shape), np.complex128)
        residual = largest = 0.0
        for start in range(0, len(operator), rows):
            slab = operator[start : start + rows]
            part = scratch[: len(slab)]
            largest = max(largest, cls._largest_modulus(slab, part))
            np.subtract(slab, rest, out=part)
            part -= first[start : start + rows].reshape(-1, *(1,) * rest.ndim)
            residual = max(residual, cls._largest_modulus(part, part))
        return residual, largest

    @staticmethod
    def _largest_modulus(values: np.ndarray, scratch: np.ndarray) -> float:
        """Return ``max |values|`` without allocating a grid.

        Squares the real and imaginary parts into ``scratch`` and sums them in
        place there, so ``scratch`` is overwritten; it may be ``values``.

        Args:
            values (np.ndarray): C-contiguous complex128 grid.
            scratch (np.ndarray): C-contiguous complex128 grid of the same shape.

        Returns:
            float: The largest modulus.
        """
        parts = scratch.view(np.float64)
        np.square(values.view(np.float64), out=parts)
        np.add(parts[..., 0::2], parts[..., 1::2], out=parts[..., 0::2])
        return float(np.sqrt(parts[..., 0::2].max()))

    def _separable_propagator(
        self, dtype: np.dtype, delta_z: float, rows: int, unnorm_ifft: bool
    ) -> tuple | None:
        """Return the propagator as one factor per axis, on the device.

        The product of the two is the propagator, divided by the transform
        size where it stands for ``_propagator_fft``. Where the field steps by
        increment, three: ``(rows + offsets[x]) columns[x]`` is ``P - 1``, so
        divided. Each is computed in complex128 and rounded once, to the field's
        width.

        Args:
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            rows (int): Length of the row factor: the field's rows over the whole of a
                batch for a kernel indexing them flat, one grid's for one that
                broadcasts them.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None:
                ``(rows, columns)`` factors, ``(rows, columns, offsets)`` where
                the field steps by increment, or None where the dispersion has a
                cross term or a factor past its bound (``_separable_factors``).
        """
        axes = self._dispersion_axes()
        if axes is None:
            return None
        cache_key = (*self._propagator_cache_key(dtype, delta_z), rows, unnorm_ifft)
        return self._cached(
            self._separable_cache,
            cache_key,
            self._separable_factors,
            axes,
            dtype,
            delta_z,
            rows,
            unnorm_ifft,
        )

    def _separable_factors(
        self, axes: tuple, dtype: np.dtype, delta_z: float, rows: int, unnorm_ifft: bool
    ) -> tuple | None:
        """Return ``_separable_propagator``'s factors, built from the axes' terms.

        None where a factor is not finite at the field's width, or is past
        INCREMENT_FACTOR_BOUND where the field steps by increment, though their
        product may not be: the offsets ``-expm1(-g dz) / N`` grow as exp(-g dz)
        where ``P - 1`` is -1, and the column pass multiplies spectra by them.
        The step then takes the grid.

        Args:
            axes (tuple): ``_dispersion_axes``, not None.
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            rows (int): Length of the row factor.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None: ``(rows, columns)`` factors, or ``(rows, columns,
                offsets)`` where the field steps by increment, on the device;
                None where one is not finite or past its bound.
        """
        first, rest = axes
        # Dividing by 1 is exact, so the plain factors are the bare exponentials.
        n_fft = first.size * rest.size if unnorm_ifft else 1
        # What overflows here is declined below, and the step takes the grid.
        with np.errstate(over="ignore", invalid="ignore"):
            if self._steps_by_increment(dtype):
                along_y, along_x, offsets = _increment_factors(
                    first * delta_z, rest * delta_z, n_fft
                )
                factors = (np.tile(along_y, rows // first.size), along_x, offsets)
                bound = INCREMENT_FACTOR_BOUND
            else:
                factors = (
                    np.tile(np.exp(first * delta_z) / n_fft, rows // first.size),
                    np.exp(rest * delta_z),
                )
                bound = np.finfo(dtype).max  # finite: complex128's factors as main's
            narrow = [factor.astype(dtype) for factor in factors]
            # NaN and inf compare False, so are declined too.
            if not all(np.abs(factor).max() <= bound for factor in narrow):
                return None
        return tuple(self._backend.from_numpy(factor) for factor in narrow)

    def _dispersion_on_device(self, dtype: np.dtype) -> Any:
        """Return the dispersion operator, where the backend can use it.

        Built on the host once per grid and precision and sent to the backend,
        then left alone: the host copy is a temporary rather than a second
        full grid kept for the life of the solver. RK4 steps with it, and the
        split-step propagators are its exponentials, less 1 where the field
        steps by increment (``_steps_by_increment``).

        Args:
            dtype (np.dtype):
                Complex dtype of the field the operator will multiply. The GPU
                kernels choose their precision from the field and index the
                operator with the same flat id, so an operator of the other
                width is read as the wrong type and comes back NaN. It is part
                of the cache key for the same reason.

        Returns:
            Any: The operator, at the field's precision, on the backend.
        """
        key = (*self._propagator_rk4_cache_key(), np.dtype(dtype).str)
        return self._dispersion_cached(key, self._dispersion_sent, dtype)

    def _dispersion_sent(self, dtype: np.dtype) -> Any:
        """Build the dispersion operator on the host and send it, at dtype."""
        return self._backend.from_numpy(
            self._operator_on_grid().astype(dtype, order="C")
        )

    def _fused_propagator(self, propagator: Any) -> tuple:
        """Return the propagator a kernel should use, and whether it carries 1/N.

        The two answers have to agree. ``_update_propagator_fft`` builds a
        pre-normalized twin where the backend can skip the inverse
        transform's 1/N, and a kernel handed that twin must be told to skip
        it: a mismatch divides the field by N twice or not at all, and shows
        only as a field of the wrong amplitude.

        Args:
            propagator (Any):
                The plain propagator, used when there is no pre-normalized twin.

        Returns:
            tuple: ``(propagator, unnorm_ifft)`` -- what to pass, and what to pass
                it as.
        """
        prop_fft = self._propagator_fft
        if prop_fft is None:
            return propagator, False
        return prop_fft, True

    def _update_propagator_fft(self) -> None:
        """Derive the pre-normalized propagator used by fused linear steps.

        Absorbs the 1/N of the inverse FFT into the propagator so that
        ``linear_step`` can skip a separate normalization multiply. Every
        backend with ``supports_unnormalized_ifft`` (CPU, CUPY, CL) exposes an
        unnormalized IFFT.

        Must be called whenever ``self.propagator`` changes, otherwise the
        fused kernels keep using a propagator derived from the previous one.
        Records the twin's origin where ``_build_propagator`` built the
        propagator, which is what ``_propagator_factors`` offers from.
        A propagator with an origin is replaced, never edited in place.
        """
        if self._backend.supports_unnormalized_ifft and self.propagator is not None:
            kept = self._kept_twin
            # No origin: not from the cache, so the buffer may have been refilled.
            if kept is None or kept[0] is not self.propagator or kept[2] is None:
                kept = self._kept_twin = self._normalized_twin(self.propagator)
            _, self._propagator_fft, self._propagator_fft_origin = kept
        else:
            self._propagator_fft = None
            self._propagator_fft_origin = None

    def _normalized_twin(self, propagator: Any) -> tuple:
        """Return propagator with its pre-normalized twin and the twin's origin.

        Args:
            propagator (Any): The propagator on the backend.

        Returns:
            tuple: ``(propagator, twin, origin)``, origin None where
                ``_build_propagator`` did not build the propagator.
        """
        N_fft = 1
        for ax in self._last_axes:
            N_fft *= propagator.shape[ax]
        inv_N = (
            np.float32(1.0 / N_fft)
            if propagator.dtype == np.complex64
            else np.float64(1.0 / N_fft)
        )
        twin = propagator * inv_N
        built = self._built_step(propagator)
        return propagator, twin, None if built is None else (twin, *built)

    def _propagator_factors(
        self, propagator: Any, unnorm_ifft: bool, rows: int
    ) -> tuple | None:
        """Return the propagator a kernel is handed as one factor per axis, if known.

        The twin only while it is the one ``_update_propagator_fft`` recorded
        an origin for, the plain propagator only while it is an array
        ``_build_propagator`` built, and either only while the solver's cache
        key for it is unchanged. Anything else gets None and the kernel reads
        the full array.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.
            rows (int): Length of the row factor, as ``_separable_propagator`` takes it.

        Returns:
            tuple or None: The factors ``_separable_propagator`` returns, or None.
        """
        built = self._factored_step(propagator, unnorm_ifft)
        if built is None:
            return None
        else:
            return self._separable_propagator(*built, rows, unnorm_ifft)

    def _plane_factors(self, propagator: Any, unnorm_ifft: bool) -> tuple | None:
        """Return each plane of the propagator as one factor per axis, if known.

        ``_propagator_factors`` plane by plane, over the propagator's axes before
        the 2D grid's: a coupled solver's components, a batched operator's
        members. Known as ``_propagator_factors`` knows them.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.

        Returns:
            tuple or None: Per plane, in the order of
                ``propagator.reshape(-1, NY, NX)``, the factors
                ``_separable_propagator`` returns for one grid; None where any
                plane has none.
        """
        built = self._factored_step(propagator, unnorm_ifft)
        split = None if built is None else self._dispersion_planes()
        if (
            built is None
            or split is None
            or len(self._last_axes) != FUSED_TRANSFORM_AXES
        ):
            return None
        else:
            _, planes = split
            cache_key = (*self._propagator_cache_key(*built), "planes", unnorm_ifft)
            return self._cached(
                self._separable_cache,
                cache_key,
                self._planes_factors,
                planes,
                *built,
                unnorm_ifft,
            )

    def _planes_factors(
        self, planes: tuple, dtype: np.dtype, delta_z: float, unnorm_ifft: bool
    ) -> tuple | None:
        """Return ``_plane_factors``'s factors, built from each plane's axes' terms.

        Args:
            planes (tuple): ``_dispersion_planes``'s planes.
            dtype (np.dtype): Complex dtype of the field.
            delta_z (float): Step the propagator advances by.
            unnorm_ifft (bool): Whether the rows carry the inverse transform's 1/N.

        Returns:
            tuple or None: One ``_separable_factors`` per plane; None where any is.
        """
        factors = tuple(
            self._separable_factors(axes, dtype, delta_z, axes[0].size, unnorm_ifft)
            for axes in planes
        )
        return None if any(plane is None for plane in factors) else factors

    def _factored_step(self, propagator: Any, unnorm_ifft: bool) -> tuple | None:
        """Return the step a propagator was built for, while the solver still has it.

        The twin only while it is the one ``_update_propagator_fft`` recorded
        an origin for, the plain propagator only while it is an array
        ``_build_propagator`` built, and either only while the solver's cache
        key for it is unchanged.

        Args:
            propagator (Any): The propagator the kernel is handed.
            unnorm_ifft (bool):
                Whether it is the twin carrying 1/N, as ``_fused_propagator`` says.

        Returns:
            tuple or None: ``(dtype, delta_z)``; None for an array the solver did
                not build, or built for another state.
        """
        origin = self._propagator_fft_origin
        if not unnorm_ifft:
            built = self._built_step(propagator)
        elif origin is not None and origin[0] is propagator:
            built = origin[1:]
        else:
            built = None
        if built is None:
            return None
        dtype, delta_z, cache_key = built
        # The factors are computed from the solver as it is now: a k or a grid
        # changed since the build would give those of another propagator.
        if self._propagator_cache_key(dtype, delta_z) != cache_key:
            return None
        else:
            return dtype, delta_z

    def _linear_state(self) -> tuple:
        """Return what the linear step reads off the solver, to restore later.

        A step on a propagator of its own swaps all three and puts them back
        as one, so the twin's origin cannot describe another twin.

        Returns:
            tuple: ``(propagator, _propagator_fft, _propagator_fft_origin)``.
        """
        return (self.propagator, self._propagator_fft, self._propagator_fft_origin)

    def _restore_linear_state(self, state: tuple) -> None:
        """Put back what ``_linear_state`` returned.

        Args:
            state (tuple): ``(propagator, _propagator_fft, _propagator_fft_origin)``.
        """
        self.propagator, self._propagator_fft, self._propagator_fft_origin = state

    @contextlib.contextmanager
    def _linear_state_kept(self) -> Generator[None, None, None]:
        """Put the linear state back on leaving the block, however it exits.

        For a step on a propagator of its own, swapped in inside the block:
        the solver goes on describing the run, not the step.

        Yields:
            None: The block runs with whatever linear state it sets.
        """
        saved = self._linear_state()
        # The run's twin too: a swapped-in step's would evict it from the next run.
        kept_twin = self._kept_twin
        try:
            yield
        finally:
            self._restore_linear_state(saved)
            self._kept_twin = kept_twin

    @contextlib.contextmanager
    def _trial_state_kept(self) -> Generator[None, None, None]:
        """Keep the run's state from a trial step taken inside the block.

        The linear state, as `_linear_state_kept`; a subclass whose step
        changes more of the solver keeps that too.

        Yields:
            None: The block runs its trial steps.
        """
        with self._linear_state_kept():
            yield

    # Setting up one run: the dtypes, the arrays, the FFT plans and the
    # constants that do not change between steps.
    @staticmethod
    def _field_dtype(E_in: np.ndarray) -> np.dtype:
        """Return the complex dtype the propagator has to match.

        The propagator multiplies the field, so the two must share a dtype.
        The GPU kernels select single or double precision from the *field*,
        then index the propagator with it: a complex128 propagator against a
        complex64 field would be read as pairs of float32 and give NaN.

        Args:
            E_in (np.ndarray): Input field, on the host or on a device.

        Returns:
            np.dtype: ``complex128`` if the field is double precision, else
                ``complex64``.
        """
        dtype = getattr(E_in, "dtype", np.complex64)
        try:
            double = np.dtype(dtype).itemsize == 16
        except TypeError:
            # MLX names its own dtypes, which numpy cannot interpret.
            double = "128" in str(dtype)
        return np.dtype(np.complex128) if double else np.dtype(np.complex64)

    @staticmethod
    def _potential_dtype(V: np.ndarray, field_dtype: np.dtype) -> np.dtype:
        """Return the dtype a potential must take for a given field.

        The width follows the field, exactly as the propagator's does: the
        kernels pick their single- or double-precision variant from the field
        and then read V with it. Whether V is complex follows V itself — a
        complex potential is an absorbing (or amplifying) one, its imaginary
        part entering as gain/loss, and that has to survive the transfer.
        Casting it to a real dtype would delete the absorption.

        Args:
            V (np.ndarray): Potential, real or complex.
            field_dtype (np.dtype): Complex dtype of the field V will act on.

        Returns:
            np.dtype: ``float32``/``float64`` for a real V, ``complex64``/
                ``complex128`` for a complex one.
        """
        single = np.dtype(field_dtype).itemsize == 8
        if np.iscomplexobj(V):
            return np.dtype(np.complex64 if single else np.complex128)
        return np.dtype(np.float32 if single else np.float64)

    def _norm_target(self, integral_ndim: int) -> Any:
        """Return what ``normalize=True`` fixes the field's integral to.

        A power here, an energy for ``NLSE_3d``, one value per component for
        the coupled solvers; in a batch, one per member too (``per_member``).

        Args:
            integral_ndim (int): How many axes the field's integral has.

        Returns:
            Any: The target, which broadcasts against the integral.
        """
        return per_member(self.power, integral_ndim, len(self._last_axes))

    @classmethod
    def _parameter_name(cls, slot: str) -> str:
        """Return the name this solver's class gives a storage slot.

        A subclass declares its own names with ``Parameter`` descriptors; the
        slot's name is the fallback.

        Args:
            slot (str): The attribute the value is stored in.

        Returns:
            str: The public name, as the solver's class declares it.
        """
        for owner in cls.__mro__:
            for name, value in vars(owner).items():
                if isinstance(value, Parameter) and value.slot == slot:
                    return name
        return slot

    def _check_batch_support(self, E_in: np.ndarray) -> None:
        """Refuse a list parameter. Every backend can serve a batch.

        Args:
            E_in (np.ndarray): The input field.

        Raises:
            TypeError: Naming the parameter, under its public name, when one is
                a list or a tuple.
        """
        for slot in self.BATCHABLE_PARAMETERS:
            refuse_sequence(self._parameter_name(slot), getattr(self, slot))

    def _check_precision_support(self, field_dtype: np.dtype) -> None:
        """Move a complex128 run off a backend that has no float64.

        MLX would round such a field to complex64 without a word, and an OpenCL
        device without fp64 refuses it when its kernels compile. Either way
        the run moves, as ``_require_backend`` moves any run a backend
        cannot serve.

        Args:
            field_dtype (np.dtype):
                Complex dtype the run will use, from ``_field_dtype``.
        """
        if np.dtype(field_dtype) == np.dtype(np.complex64):
            return
        self._require_backend(
            lambda backend: backend.supports_double_precision(),
            "double precision (a complex128 field)",
        )

    def _prepare_output_array(
        self, E_in: np.ndarray, normalize: bool
    ) -> tuple[np.ndarray | Any, np.ndarray | Any]:
        """Prepare the output arrays depending on backend.

        Prepares the A and A_sq arrays to store the field and its modulus.

        Args:
            E_in (np.ndarray): Input array.
            normalize (bool): Normalize the field to the total power.

        Returns:
            tuple[np.ndarray, np.ndarray]: The output field array ``A`` and
            its modulus squared ``A_sq``.
        """
        if isinstance(E_in, np.ndarray):
            # Row-major on the device too: cupy would keep a Fortran order.
            E_in = np.ascontiguousarray(E_in)
        field = self._backend.from_numpy(E_in)
        on_device = self._backend.is_device_backend
        given_on_device = on_device and not isinstance(E_in, np.ndarray)
        # A transfer already made the run's own copy, and scaled_field makes one.
        if given_on_device or not (on_device or normalize):
            A = self._backend.allocate_field(E_in.shape, E_in.dtype)
            A[:] = field
        else:
            A = field
        if normalize:
            A = self._normalized_field(A)
        A_sq = self._backend.allocate_real_field(E_in.shape, E_in.real.dtype)
        return A, A_sq

    def _field_sums(self, A: Any, members: int) -> np.ndarray:
        """Return ``sum |A|^2`` of each member, reduced where the field is, in float64.

        A grid of unequal cells weighs them by their area over the mean one.

        Args:
            A (Any): The field, where the backend keeps it.
            members (int): Equal contiguous blocks A is cut into.

        Returns:
            np.ndarray: One sum per member, on the host.
        """
        return self._backend.kernels.intensity_moments(A, members)[:, moments.SUM]

    def _field_norm(self, A: Any) -> float:
        """Return ``_field_sums`` of the whole field, the ``norm`` callback's value."""
        return float(self._field_sums(A, 1)[0])

    def _normalized_field(self, A: Any) -> Any:
        """Return a new field, each grid of A scaled to ``_norm_target``.

        Args:
            A (Any): The field, ``(*lead, *grid)``, where the backend keeps it.

        Returns:
            Any: The scaled field, at A's width.
        """
        factors = self._normalization_factors(A)
        real = self._real_dtype(self._field_dtype(A))
        if factors.max(initial=0.0) <= np.finfo(np.dtype(real)).max:
            return self._backend.scaled_field(A, factors.astype(real))
        # Past the width's range in one factor: its square root, twice.
        root = np.sqrt(factors).astype(real)
        return self._backend.scaled_field(self._backend.scaled_field(A, root), root)

    def _normalization_factors(self, A: Any) -> np.ndarray:
        """Return what scales each grid of A to ``_norm_target``.

        Args:
            A (Any): The field, ``(*lead, *grid)``, where the backend keeps it.

        Returns:
            np.ndarray: Host float64 ``(*lead, 1, ...)``, one factor per grid.
        """
        rank = len(self._last_axes)
        lead = tuple(A.shape[: A.ndim - rank])
        members = math.prod(lead)
        # An empty batch has no member to reduce.
        sums = self._field_sums(A, members) if members else np.zeros(0)
        sums = sums.reshape(lead)
        integral = sums * self._norm_grid_factor * self._norm_constant
        factors = self._normalization_factor(self._norm_target(len(lead)), integral)
        return np.broadcast_to(factors, lead).reshape(*lead, *(1,) * rank)

    @staticmethod
    def _normalization_factor(target, integral):
        """Return the scale that carries this field to the target power.

        A field with no power in it has no factor that scales it to one, and
        dividing anyway gives infinity where the caller asked for a beam --
        which then multiplies the zeros it came from into NaN, and the run
        reports nothing worse than a RuntimeWarning on the way past. A field
        that is zero is left as it is instead. It is a legitimate initial
        condition: a driven cavity starts from one.

        Args:
            target (Any): Power asked for, per component where there are several.
            integral (np.ndarray): Power the field carries.

        Returns:
            np.ndarray: The factor, 1 wherever the field carries nothing.
        """
        empty = integral == 0
        return np.where(empty, 1.0, (target / (integral + empty)) ** 0.5)

    def _build_fft_plan(self, A: np.ndarray) -> list:
        """Build the FFT plan objects for propagation.

        Args:
            A (np.ndarray): Array to transform.

        Returns:
            list: List of FFT plan objects from the backend.
        """
        return self._backend.build_fft(A.shape, self._last_axes, A.dtype, array=A)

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

    def _rk4_buffers_ready(self) -> bool:
        """Whether the RK4 scratch buffers this run needs are allocated.

        ``nl_length`` can be set after a local run, which left no intensity
        buffer, so the stage buffers alone do not answer it.

        Returns:
            bool: True if a step can use them as they are.
        """
        return hasattr(self, "_rk4_k") and (
            hasattr(self, "_rk4_A_sq") or not self._needs_rk4_intensity()
        )

    def _step_constants(self) -> dict[str, Any]:
        """Return the per-step constants, from the physical parameters.

        The single statement of what each one is. ``_precompute_step_constants``
        casts these to the run's float width and stores them under the same
        names, and ``_constant`` reads them back, falling back here when a
        caller asks before a run has set them up.

        Returns:
            dict: Attribute name to value, in physical units.
        """
        return {
            "_alpha_half": self.alpha / 2,
            "_g": self.k / 2 * self.n2 * c * epsilon_0,
            "_Isat_conv": 2 * self.I_sat / (epsilon_0 * c),
            "_k_half": self.k / 2,
        }

    def _constant(self, name: str) -> Any:
        """Return a per-step constant, precomputed if a run has set it up.

        Args:
            name (str): Attribute name, as it appears in _step_constants.

        Returns:
            Any: The stored value, or the same quantity computed afresh.
        """
        value = getattr(self, name, None)
        return self._step_constants()[name] if value is None else value

    def _nl_constants(self) -> tuple:
        """Return the nonlinear step's constants, in the order the kernels take.

        Returns:
            tuple: ``(alpha_half, g, Isat_conv)``, each from ``_kernel_constant``.
        """
        return tuple(map(self._kernel_constant, ("_alpha_half", "_g", "_Isat_conv")))

    def _kernel_constant(self, name: str) -> Any:
        """Return a step constant as the kernels take it: on the grid if spread.

        Args:
            name (str): Attribute name, as it appears in _step_constants.

        Returns:
            Any: ``_medium``'s grid of it while one is set, else ``_constant``'s.
        """
        if self._medium is not None and name in self._medium:
            return self._medium[name]
        else:
            return self._constant(name)

    def _scaled_potential(self, V: Any, A: Any) -> Any:
        """Return the scaled potential a step hands the kernels.

        The run's own, from ``_precompute_step_constants``. A step called
        outside ``out_field`` has none, and scales ``V`` the same way, at the
        width of the field it propagates.

        Args:
            V (Any): Potential passed to the step, or None.
            A (Any): Field the step propagates.

        Returns:
            Any: The scaled potential, or None for no potential.
        """
        # In a run the run's own, None included: set_medium may have cleared it.
        if self._V_scaled is not None or V is None or self._in_run():
            return self._V_scaled
        dtype = self._potential_dtype(V, self._field_dtype(A))
        return self._scale_potential(V, self._constant("_k_half"), dtype)

    def _in_run(self) -> bool:
        """Whether a run has set up its step constants, ``_k_half`` among them."""
        return self._k_half is not None

    def set_medium(self, V: np.ndarray | None) -> None:
        """Set the potential, a complex chi(x, y) applied as ``exp(i k/2 V dz)``.

        A callback may call it: the run's next step applies the new one. V is
        dimensionless, twice the index change, so a susceptibility chi(x, y)
        is V itself; Im V > 0 absorbs.

        Args:
            V (np.ndarray or None): Potential on the grid, real or complex, or None.
        """
        self.V = V
        # Out of a run, out_field scales self.V when it starts.
        if self._in_run():
            self._scale_run_potentials(V, np.result_type(self._k_half, np.complex64))
            self._forget_potential_grids()
            self._media_set += 1

    def _scale_run_potentials(self, V: Any, field_dtype: np.dtype) -> None:
        """Scale V into the run's potential, ``_V_scaled``, at the field's width.

        The one place a run's potential is scaled: ``_precompute_step_constants``
        and ``set_medium`` both call it, so a solver with more potentials
        (`CNLSE`) overrides it once.

        Args:
            V (Any): Potential, or None for none.
            field_dtype (np.dtype): Complex dtype of the field the run propagates.
        """
        self._V_scaled = (
            None
            if V is None
            else self._scale_potential(
                V, self._k_half, self._potential_dtype(V, field_dtype)
            )
        )

    @staticmethod
    def _real_dtype(field_dtype: np.dtype) -> type:
        """Return the real width that goes with a complex field width."""
        return np.float32 if np.dtype(field_dtype) == np.complex64 else np.float64

    def _precompute_step_constants(
        self, V: np.ndarray | None, field_dtype: np.dtype = np.complex64
    ) -> None:
        """Pre-compute constants that are invariant across propagation steps.

        Everything here takes the width of the *field*: the GPU kernels pick
        single or double precision from the field and index the propagator,
        the potential and the scratch buffers with it, so an array of the
        other width is read as the wrong type.

        Args:
            V (np.ndarray or None): Potential field.
            field_dtype (np.dtype):
                Complex dtype of the field this run propagates, which fixes the
                width of every constant and of the scaled potential.
        """
        fp = self._real_dtype(field_dtype)
        for name, value in self._step_constants().items():
            # A batched parameter is an array and stays one; only scalars are
            # narrowed, so the kernels get a value of the right width.
            narrowed = (
                fp(value) if isinstance(value, (int, float, np.floating)) else value
            )
            setattr(self, name, self._per_component(narrowed))
        self._medium = (
            {
                name: self._at_grid_extent(getattr(self, name), np.dtype(fp))
                for name in self._MEDIUM_CONSTANTS
            }
            if self._grid_medium()
            else None
        )
        self._scale_run_potentials(V, field_dtype)
        self._forget_potential_grids()
        self._update_propagator_fft()

    def _per_component(self, value: Any) -> Any:
        """Return a step constant as the kernels take it: one field has no components.

        Args:
            value (Any): A step constant.

        Returns:
            Any: ``value``; the coupled solvers drop their component axis.
        """
        return value

    def _grid_medium(self) -> bool:
        """Whether a run steps the medium as grids (``_medium``), not numbers.

        Where a term varies over the grid and the backend's kernels index the
        field flat, with grid twins to read one; MLX broadcasts it natively.

        Returns:
            bool: True to spread the medium's constants into ``_medium``.
        """
        rank = len(self._last_axes)
        on_grid = any(
            n > 1
            for slot in self._MEDIUM_SLOTS
            for n in np.shape(getattr(self, slot))[-rank:]
        )
        return on_grid and not self._backend.broadcasts_parameters_natively

    @property
    def _grid_shape(self) -> tuple:
        """Return the shape of one field on the grid, its trailing axes."""
        return self.XX.shape

    def _at_grid_extent(self, potential: Any, dtype: np.dtype) -> Any:
        """Return a potential with the grid's extent along every grid axis.

        The CL and CUDA kernels index the potential with the field's flat id,
        and neither broadcasts it; the CPU kernels read it flat too. A
        potential narrower than the grid along a grid axis, (B, 1, 1) say, would
        be read past its end on CPU and CL and split a CUDA run into one launch
        per point (``grid_depth``, kernels/batching.py); a scalar cannot be
        read flat at all. Leading (batch) axes keep their own length, so a
        potential shared by a batch stays one grid.

        Spread on the host and sent back, as pyopencl arrays do not
        broadcast. A run does it once, at setup; a ``split_step`` called by
        hand with no run before it does it on every call, as it scales the
        potential on every call. A potential
        already on the device and spanning the grid is returned as it is, cast
        where its width is not ``dtype``'s (``_at_width``); a host array of
        that extent still goes to the backend, as a narrow one does.

        Args:
            potential (Any):
                Scaled potential: a Python or numpy scalar, a numpy array or a
                backend array.
            dtype (np.dtype): What ``_potential_dtype`` asks for, given the field.

        Returns:
            Any: The potential, its trailing axes the grid's; at ``dtype``, and
                C-contiguous on the backend when it had to be spread.
        """
        shape = tuple(np.shape(potential))
        lead = shape[: max(len(shape) - len(self._grid_shape), 0)]
        target = lead + self._grid_shape
        if shape == target and not isinstance(potential, np.ndarray):
            # already on the device, at the grid's extent
            return self._at_width(potential, dtype)
        spread = np.broadcast_to(self._as_host_array(potential), target)
        return self._backend.from_numpy(np.ascontiguousarray(spread, dtype=dtype))

    @staticmethod
    def _at_width(array: Any, dtype: np.dtype) -> Any:
        """Return a device array at ``dtype``, cast where its own differs.

        numpy cannot read MLX dtypes, so the cast is a guarantee only where it
        can; there the array is returned as it is.

        Args:
            array (Any): A backend array.
            dtype (np.dtype): The dtype the kernels read it at.

        Returns:
            Any: The array, at ``dtype`` where numpy can compare the two.
        """
        try:
            mismatched = np.dtype(array.dtype) != np.dtype(dtype)
        except TypeError:
            return array
        return array.astype(dtype) if mismatched else array

    def _scale_potential(self, V: Any, k_half: Any, dtype: np.dtype) -> Any:
        """Return ``V * k/2`` at the dtype the field asks of a potential.

        Neither operand decides that. ``V`` is stored at whatever width it was
        assigned at and the CPU backend never moves it, so it can be narrower
        than the field; ``k_half`` is a numpy scalar, and NEP 50 promotion lets
        it widen the product past the field.

        The dtype comes from ``_potential_dtype``, which is also what the
        transfer uses -- so the width follows the field and the complexity
        follows V. Not ``_real_dtype``: an absorbing potential is complex, and
        casting it to a real dtype deletes the absorption without saying so.

        Args:
            V (Any): Potential, wherever it lives.
            k_half (Any): Half the wavenumber, scalar or batched.
            dtype (np.dtype): What ``_potential_dtype`` asks for, given the field.

        Returns:
            Any: The scaled potential, at that dtype, spanning the grid
                (``_at_grid_extent``).

        """
        # On MLX, where _at_width cannot cast, k_half, already narrowed to the
        # field's width in _precompute_step_constants, keeps the product there.
        return self._at_grid_extent(V * k_half, dtype)

    # Moving arrays on and off the device.
    #
    # Arrays are always transferred; params only if they are np.ndarray, i.e.
    # batched. Subclasses extend these tuples with their own attributes.
    _gpu_array_attrs = ("V", "propagator")
    _gpu_param_attrs = ("power", "n2", "alpha", "I_sat")

    # The propagator a run left on the device, until something reads it.
    _propagator: Any = None
    _propagator_on_device: bool = False

    @property
    def propagator(self) -> Any:
        """The propagator of the current or the last run.

        A run builds it on the device and leaves it there. Read after the
        run, it comes back to the host, once: most callers never read it.

        Not always P: where the field steps by increment (complex64,
        ``_steps_by_increment``) it holds ``P - 1``, and one assigned there is
        read as ``P - 1``. Nothing in the array tells the two apart: assign
        ``P - 1``, built in complex128 with ``np.expm1``.

        Returns:
            Any: The propagator, on the host once a run has finished: ``P - 1``
                where the field steps by increment, else P.
        """
        if self._propagator_on_device:
            self._propagator = self._backend.to_numpy(self._propagator)
            self._propagator_on_device = False
        return self._propagator

    @propagator.setter
    def propagator(self, value: Any) -> None:
        self._propagator = value
        self._propagator_on_device = False

    def _as_host_array(self, value: Any) -> Any:
        """Return a parameter as a host numpy array, or None if unset.

        Parameters are scalars for an ordinary run, but arrays for a batched
        one, and _send_arrays_to_gpu may have moved those arrays onto the
        device. Callers that need to compare or reduce them have to bring
        them back first. A host array comes back as it is: to_numpy is the
        public accessor, and copies.

        Args:
            value (Any): Scalar, numpy array, or device array.

        Returns:
            np.ndarray or None: The value on the host, or None if it was None.
        """
        if value is None:
            return None
        if isinstance(value, np.ndarray) or np.isscalar(value):
            return np.asarray(value)
        return np.asarray(self._backend.to_numpy(value))

    def _forget_device_state(self) -> None:
        """Drop everything built as arrays of the current backend.

        The propagator, the plans, the RK4 scratch buffers and both caches are
        arrays of the backend that built them. Kept across a change of
        backend they would reach kernels that cannot read them: MLX to CPU
        raises, and CPU to MLX propagates with a propagator built on the host.
        """
        self.propagator = None
        self.plans = None
        # (propagator, twin, origin): the last run's pre-normalized propagator, so
        # the next skips the multiply. Held between runs: 128 MiB at 4096^2 c64.
        self._kept_twin: tuple | None = None
        # Each bounded, least-recently-used, through _cached. The dispersion
        # cache holds the operators and the grids a run sends with them.
        self._propagator_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._dispersion_cache: OrderedDict[tuple, Any] = OrderedDict()
        # The propagator as one factor per axis, keyed as the propagators are
        # and by the rows and 1/N the kernel takes, bounded the same way.
        self._separable_cache: OrderedDict[tuple, Any] = OrderedDict()
        # Host array and device copy of each attribute a run sent, by name.
        self._sent_arrays: dict[str, tuple[Any, Any]] = {}
        # The RK4 steppers reallocate every buffer when _rk4_k is missing.
        for name in ("_rk4_k", "_rk4_A_tmp", "_rk4_acc", "_rk4_A_sq"):
            vars(self).pop(name, None)
        # The step-size probes' scratch fields, by name, shape and dtype.
        self._probe_buffers: dict[tuple, Any] = {}

    def _forget_run_state(self) -> None:
        """Clear what a run set up for its own steps.

        The step constants, the scaled potential and the pre-normalized
        propagator describe one run. Left set, a later ``split_step`` would use
        them instead of the ``V`` and propagator it is given, and after a
        run past ``L`` keep a zero coupling.
        """
        for name in (*self._step_constants(), *self._run_state_attrs):
            setattr(self, name, None)

    @contextlib.contextmanager
    def _arrays_on_device(self, field_dtype: np.dtype) -> Iterator[None]:
        """Hold the solver's arrays on the device for the duration of a run.

        V, the propagator and any batched parameter are moved onto
        the device and put back afterwards, on the way out of a failed run as
        well as a finished one. Left there, they break the next run rather than
        the one that failed: from_numpy is handed a device array. The run's
        step constants are cleared on the way out as well.

        Args:
            field_dtype (np.dtype):
                Complex dtype of the field, so V goes at a matching width.

        Yields:
            None:
        """
        self._send_arrays_to_gpu(field_dtype)
        try:
            yield
        finally:
            self._retrieve_arrays_from_gpu()
            self._forget_run_state()

    def _send_arrays_to_gpu(self, field_dtype: np.dtype = np.complex64) -> None:
        """Send arrays to device using backend.

        Args:
            field_dtype (np.dtype):
                Complex dtype of the field, so the potential is transferred at a
                matching width rather than always as float32.
        """
        if not self._backend.is_device_backend:
            return
        for attr in self._gpu_array_attrs:
            val = getattr(self, attr, None)
            if val is None or not isinstance(val, np.ndarray):
                # Already where it belongs. The propagator is built there now,
                # and from_numpy handed a device array does not complain about
                # the type: it tries to enqueue a write *from* it.
                continue
            sent = val
            if attr == "V":
                sent = np.ascontiguousarray(
                    val, dtype=self._potential_dtype(val, field_dtype)
                )
            self._send_to_device(attr, val, sent)
        if not self._backend.broadcasts_parameters_natively:
            # The kernels take one simulation's scalar value per launch, so a
            # batched parameter is picked apart on the host and never reaches
            # the device as an array.
            return
        for attr in self._gpu_param_attrs:
            val = getattr(self, attr)
            if isinstance(val, np.ndarray):
                self._send_to_device(attr, val, val)

    def _send_to_device(self, attr: str, host: np.ndarray, sent: np.ndarray) -> None:
        """Replace an attribute by a device copy, remembering its host array.

        Args:
            attr (str): Attribute name.
            host (np.ndarray): The array the attribute held, which the run gives back.
            sent (np.ndarray):
                What is transferred: ``host`` itself, or V at the field's width.
        """
        device = self._backend.from_numpy(sent)
        self._sent_arrays[attr] = (host, device)
        setattr(self, attr, device)

    def _retrieve_arrays_from_gpu(self) -> None:
        """Retrieve arrays from device using backend."""
        if not self._backend.is_device_backend:
            return
        for attr in self._gpu_array_attrs:
            if attr == "propagator":
                # Left on the device; the property brings it back when read.
                self._propagator_on_device = self._propagator is not None
                continue
            val = getattr(self, attr, None)
            if val is None:
                continue
            setattr(self, attr, self._host_value(attr, val))
        if self._backend.broadcasts_parameters_natively:
            for attr in self._gpu_param_attrs:
                val = getattr(self, attr)
                # Any host scalar, numpy's included: converted, np.float32 would
                # come back a 0-d array, which the next run would take for a batch.
                if not np.isscalar(val):
                    setattr(self, attr, self._host_value(attr, val))
        self._sent_arrays.clear()

    def _host_value(self, attr: str, value: Any) -> Any:
        """Return an attribute's value on the host after a run.

        The array the caller gave, if the attribute still holds the copy sent
        from it: converting that copy back gives V at the field's width, so a
        float64 potential would come back float32.

        Args:
            attr (str): Attribute name.
            value (Any): Its value on the device.

        Returns:
            Any: The host array that was sent, or ``value`` converted to numpy.
        """
        host, device = self._sent_arrays.get(attr, (None, None))
        return host if value is device else self._backend.to_numpy(value)

    # The pieces of a step.
    def _apply_linear_step(
        self, A: np.ndarray, propagator: np.ndarray, plans: list
    ) -> np.ndarray:
        """Apply linear propagation: FFT, propagator multiply, IFFT.

        Where the field steps by increment (``_steps_by_increment``) the
        propagator is ``P - 1`` and the step adds IFFT((P - 1) FFT(A)) to A.

        Args:
            A (np.ndarray): Field to propagate (modified in-place).
            propagator (np.ndarray): Propagator matrix, as ``_build_propagator``
                builds it.
            plans (list): List of FFT plan objects from backend.

        Returns:
            np.ndarray: The propagated field.
        """
        prop, unnorm = self._fused_propagator(propagator)
        if self._blocked_linear_step(A, prop, unnorm, plans[0]):
            return A
        elif self._steps_by_increment(self._field_dtype(A)):
            return self._backend.kernels.linear_increment_step(
                A, prop, plans[0], unnorm_ifft=unnorm
            )
        else:
            return self._multiply_in_fourier_space(A, prop, plans, unnorm)

    def _blocked_linear_step(self, A: Any, prop: Any, unnorm: bool, plan: Any) -> bool:
        """Take the linear step plane by plane in the backend's blocked passes, if taken.

        Each plane of A over the 2D transform takes its own plane of the
        propagator as one factor per axis (``_plane_factors``), built when the
        kernel asks: a step it declines costs no pass over the dispersion. The
        plan declines any transform but a 2D one; ``unnorm`` is the solver's to
        check: the passes' inverse transform leaves out the 1/N that only the
        twin's factors carry.

        Args:
            A (Any): Field, stepped in place if the step is taken.
            prop (Any): The propagator ``_fused_propagator`` returned.
            unnorm (bool): Whether it carries 1/N, which the passes' inverse
                transform leaves out.
            plan (Any): The FFT plan the backend built for A.

        Returns:
            bool: True if taken; False, with A untouched, where the backend has no
                such step or declines this call.
        """
        return (
            self._backend.has_blocked_linear_step
            and unnorm
            and self._backend.kernels.blocked_linear_step(
                A, prop, plan, partial(self._plane_factors, prop, unnorm)
            )
        )

    def _apply_dispersion(self, A: Any, operator: Any, plans: list) -> Any:
        """Multiply A by RK4's dispersion operator in Fourier space, at any width.

        Args:
            A (Any): Field, modified in place where the backend allows it.
            operator (Any): The dispersion operator ``_dispersion_on_device`` built.
            plans (list): List of FFT plan objects from backend.

        Returns:
            Any: The result.
        """
        prop, unnorm = self._fused_propagator(operator)
        return self._multiply_in_fourier_space(A, prop, plans, unnorm)

    def _multiply_in_fourier_space(
        self, A: Any, multiplier: Any, plans: list, unnorm: bool
    ) -> Any:
        """Transform, multiply by an operator diagonal in K, transform back.

        Args:
            A (Any): Complex array to transform, modified in place where the backend
                allows it.
            multiplier (Any):
                Operator on the Fourier grid: complex at A's width, with A's grid
                shape or A's shape.
            plans (list): FFT plans for A, from the backend.
            unnorm (bool): Whether ``multiplier`` carries the inverse transform's 1/N.

        Returns:
            Any: The result.
        """
        kernels = self._backend.kernels
        if self._backend.has_linear_step:
            return kernels.linear_step(A, multiplier, plans[0], unnorm_ifft=unnorm)
        # The pre-normalized propagator carries the inverse transform's 1/N,
        # so the transform itself can skip it. A backend without a fused
        # linear step reaches it here rather than through kernels.linear_step.
        A = self._backend.fft(A, plans)
        A = kernels.apply_propagator(A, multiplier)
        A = self._backend.ifft(A, plans, normalize=not unnorm)
        return A

    def _nonlocal_intensity(self, A: Any, A_sq: Any) -> Any:
        """Write the intensity, smoothed by the non-local response, into A_sq.

        Args:
            A (Any): Field. Left unchanged.
            A_sq (Any): Real scratch of A's shape and width, overwritten.

        Returns:
            Any: ``A_sq``.
        """
        response, unnorm = self._nonlocal_response_on_device(self._field_dtype(A))
        # |A|^2 as a complex array, so it goes through the field's own plans.
        intensity = self._multiply_in_fourier_space(
            A * A.conj(), response, self._build_fft_plan(A), unnorm
        )
        A_sq[:] = intensity.real
        return A_sq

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

    def _take_partial_step(self, step_factory, remainder, method, dtype):
        """Cover the distance left over after the whole steps.

        The propagator is built from the step, so a shorter one needs its own.
        Cache-backed, and a run takes at most one of these per segment: one
        landing on L where the run leaves the medium, one landing on z.

        Args:
            step_factory (callable): Builds the per-step closure for a given step size.
            remainder (float):
                Distance still to cover, signed like the step: negative in a
                backward run.
            method (Method): Integration method.
            dtype (np.dtype): Complex dtype of the field.

        The splitting is not passed: ``step_factory`` defaults it to the one
        the run asked for, which is what this wants. A merged Strang run
        overrides it for the loop body only, and its bracket is closed before
        the remainder is reached, so the leftover is a whole step of its own.
        """
        # Swapped rather than rebuilt afterwards: the solver should describe
        # the run it just did, not the sliver at the end of it.
        in_force = self._current_delta_z
        with self._linear_state_kept():
            if method is not Method.RK4:
                self.propagator = self._build_propagator(dtype, remainder)
                self._update_propagator_fft()
            self._current_delta_z = remainder
            try:
                step_factory(remainder)()
            finally:
                self._current_delta_z = in_force

    def _merges_strang_halves(self, splitting: Splitting) -> bool:
        """Whether consecutive Strang steps may share their half steps.

        A Strang step is ``N(h/2) L(h) N(h/2)``, so a run of them is

            N(h/2) [L(h) N(h)] ... [L(h) N(h)] N(-h/2)

        whose bracketed body is a Lie step: one extra nonlinear application
        for the run instead of one per step. It is exact where
        ``N(a) N(b) == N(a + b)``. The solved lossy step telescopes like that
        (``loss_factor`` in native/cpu/kernels_math.h); an absorbing potential, still
        applied frozen, does not.

        Args:
            splitting (Splitting):
                Splitting the caller asked for. Only Strang has halves to merge.

        Returns:
            bool: True if the run may be merged.
        """
        if splitting is not Splitting.STRANG or not self._lie_step_is_strang_body:
            return False
        if self.nl_length > 0:
            return False
        # The dtype decides, so the grid is not copied back to read it.
        return self._V_scaled is None or not np.iscomplexobj(self._V_scaled)

    def _open_strang_bracket(self, merged, A, A_sq, delta_z):
        """Take the half step that precedes a merged run."""
        if not merged:
            return A
        return self._nonlinear_step(A, A_sq, self._V_scaled, delta_z / 2)

    def _close_strang_bracket(self, merged, A, A_sq, delta_z):
        """Undo the half step the merged run's last body left over."""
        if not merged:
            return A
        return self._nonlinear_step(A, A_sq, self._V_scaled, -delta_z / 2)

    def _run_propagation(
        self,
        steps: StepFactory,
        z: float,
        delta_z: float,
        callback: Callable | list | None,
        callback_args: tuple | list,
        verbose: bool,
    ) -> Any:
        """Execute the propagation loop, on the backend's native steps where it takes them.

        Returns:
            Any: The propagated field (may be a new object for functional backends).
        """
        # An empty list or tuple of callbacks is no callback.
        if callback in (None, [], ()):
            callback = None
        # Leaving the medium zeroes it on self, restored however the run ends.
        saved = {attr: getattr(self, attr) for attr in self._medium_attrs}
        # This run's: a callback may swap the backend, a nested run the plans.
        backend, plans = self._backend, self.plans
        try:
            with self._backend.timed() as timing:
                Propagation(steps, callback, callback_args).propagate(z, delta_z)
                # Before the clock stops: a queue submitted is not work done.
                self._backend.synchronize(steps.state[0])
        finally:
            for attr, value in saved.items():
                setattr(self, attr, value)
            backend.release_run_buffers(plans)
        self._report_chi_peak()
        if verbose:
            print(f"\n{timing}\n")
        return steps.state[0]

    def _stepper(self, steps: StepFactory, segment: Segment) -> Any:
        """Open a segment on the backend where it takes it, else on a ``HostStepper``.

        Only the steps ``_native_bypassed`` names are offered: a subclass that
        overrides any of its names, or of ``NONLOCAL_BYPASSED`` in a non-local
        run, is not what a ``Segment`` describes. The backend decides the rest.

        Args:
            steps (StepFactory): The run's steps, its field and method.
            segment (Segment): The segment, from ``_segment``.

        Returns:
            Stepper: The backend's, or a ``HostStepper``.
        """
        owner, bypassed = self._native_bypassed(rk4=steps.method is Method.RK4)
        bypassed += NONLOCAL_BYPASSED if self.nl_length > 0 else ()
        overridden = any(
            name in vars(self) or getattr(type(self), name) is not getattr(owner, name)
            for name in bypassed
        )
        # A chi table goes to the backends that step one.
        chi = self.chi is not None and not self._backend.takes_chi_segments
        native = None if overridden or chi else self._backend.open_segment(segment)
        if native is None:
            return HostStepper(steps, segment)
        else:
            return native

    def _segment(
        self,
        steps: StepFactory,
        merged: bool,
        n_steps: int,
        delta_z: float,
        start: float,
    ) -> Segment:
        """Return the ``Segment`` of n_steps whole steps from start, as a stepper opens it.

        Args:
            steps (StepFactory): The run's: its field, method and splitting.
            merged (bool): Whether the run's Strang halves are merged.
            n_steps (int): Whole steps in the segment.
            delta_z (float): Step.
            start (float): Distance the steps start at, which samples the drive.

        Returns:
            Segment: The steps, and everything they read.
        """
        A, method = steps.state[0], steps.method
        body = Splitting.LIE if merged else steps.splitting
        linear = (
            partial(self._rk4_linear_steps, delta_z)
            if method is Method.RK4
            else partial(self._linear_steps, body, delta_z, A)
        )
        alpha_half, g, Isat_conv = self._nl_constants()
        return Segment(
            field=A,
            n_steps=n_steps,
            delta_z=delta_z,
            splitting=body,
            merged=merged,
            alpha_half=alpha_half,
            g=g,
            Isat=Isat_conv,
            V_scaled=self._V_scaled,
            linear=linear,
            transform_axes=len(self._last_axes),
            nl_response=(
                self._nonlocal_response_on_device(self._field_dtype(A))[0]
                if self.nl_length > 0
                else None
            ),
            method=method,
            coupling=self._native_coupling(),
            drive=self._segment_drive(start, n_steps, delta_z),
            chi=None if self.chi is None else self._chi_arguments(A),
            hankel=self._native_hankel(A),
        )

    def _native_hankel(self, A: Any) -> tuple | None:
        """Return a radial segment's Hankel matrix and scale: None, the FFT's.

        Args:
            A (Any): The segment's field.
        """
        return None

    def _native_bypassed(self, *, rk4: bool) -> tuple[type, tuple]:
        """Return the class whose steps a native segment takes the place of, and their names.

        Args:
            rk4 (bool): Whether the run is RK4's.

        Returns:
            tuple: ``(NLSE, RK4_BYPASSED or NATIVE_BYPASSED)``.
        """
        return NLSE, RK4_BYPASSED if rk4 else NATIVE_BYPASSED

    def _native_coupling(self) -> Coupling | None:
        """Return a coupled segment's ``Coupling``: None, one field."""
        return None

    def _segment_drive(
        self, start: float, n_steps: int, delta_z: float
    ) -> Drive | None:
        """Return the drive of a segment starting at ``start``: None, undriven.

        Args:
            start (float): Distance at which the segment starts.
            n_steps (int): Whole steps in the segment.
            delta_z (float): Step.

        Returns:
            Drive or None: The segment's additive drive, None for none.
        """
        return None

    def _rk4_linear_steps(self, delta_z: float) -> tuple:
        """Return an RK4 step's linear operator, as ``Segment.linear`` gives it.

        The dispersion operator RK4 adds, not a propagator it multiplies by: no
        factors, which hold for an exponential alone.

        Args:
            delta_z (float): The step.

        Returns:
            tuple of LinearStep: One, the propagator ``split_step_RK4`` reads.
        """
        return (LinearStep(delta_z, *self._fused_propagator(self.propagator), None),)

    def _linear_steps(self, splitting: Splitting, delta_z: float, A: Any) -> tuple:
        """Return the linear sub-steps of one step, as ``Segment.linear`` gives them.

        Args:
            splitting (Splitting):
                The step's: Yoshida's three sub-steps have their own propagators,
                built here as ``StepFactory`` builds them; the others share one.
            delta_z (float): The whole step.
            A (Any): The field, for its dtype and its number of rows.

        Returns:
            tuple of LinearStep: In the order the step applies them.
        """
        # the first transformed axis: a volume's row factor; a line has no factors
        rows = A.shape[-len(self._last_axes)]
        if splitting is not Splitting.YOSHIDA:
            return (self._linear_step(delta_z, rows),)
        with self._linear_state_kept():
            states = self._yoshida_propagators(self._field_dtype(A), delta_z)
            steps = []
            for state, weight in zip(states, YOSHIDA_WEIGHTS, strict=True):
                self._restore_linear_state(state)
                steps.append(self._linear_step(weight * delta_z, rows))
            return tuple(steps)

    def _linear_step(self, delta_z: float, rows: int) -> LinearStep:
        """Return the linear sub-step of ``delta_z`` the solver's propagator takes now."""
        prop, unnorm = self._fused_propagator(self.propagator)
        factors = self._propagator_factors(prop, unnorm, rows)
        return LinearStep(delta_z, prop, unnorm, factors)

    def _adopt_step(self, requested, method, dtype):
        """Make the step a callback asked for the one in force.

        Args:
            requested (float): Step the callback returned. Only its size is used.
            method (Method): Integration method.
            dtype (np.dtype): Complex dtype of the field.

        Returns:
            float: The step now in force, signed like the run.

        Raises:
            TypeError: If the step is complex.
            ValueError: If the step is zero or not finite.
        """
        # The direction is the caller's: the adaptive callbacks return a size,
        # and a backward run that took it as given would turn forward.
        self._check_step(requested)
        requested = math.copysign(abs(requested), self._current_delta_z)
        self._current_delta_z = requested
        self._step_in_force = requested
        # RK4's propagator does not depend on the step.
        if method is not Method.RK4:
            self.propagator = self._build_propagator(dtype, requested)
            self._update_propagator_fft()
        return requested

    def _max_dz_in_force(
        self,
        A: np.ndarray,
        rates: dict[str, float] | None = None,
        *,
        backward: bool | None = None,
    ) -> float:
        """Return the largest step of the scheme the last run started uses.

        Args:
            A (np.ndarray): Normalized field (possibly on device).
            rates (dict or None): Rates of A, if the caller already has them.
            backward (bool or None): The run's direction, None to read it off
                the step in the run. A step being settled has to give it.

        Returns:
            float: RK4's stability limit, or the split-step limit, divided by
                ``YOSHIDA_SPAN`` for a Yoshida run.
        """
        method, splitting = self._scheme_in_force
        if method is Method.RK4:
            return self._rk4_max_dz(A)
        if backward is None:
            step = self._current_delta_z  # None before the first run
            backward = step is not None and step < 0
        limit = self._split_step_max_dz(A, rates, backward=backward)
        # The phase limits are written per real-space application, and
        # Yoshida's longest sub-step is 1.7 times the step itself.
        return limit / YOSHIDA_SPAN if splitting is Splitting.YOSHIDA else limit

    def _run_callbacks(self, callback, callback_args, A, z, i):
        """Dispatch user callbacks at each solver step.

        Returns:
            float or None:
                A new step, if a callback asked for one by returning it. Callbacks
                that return nothing leave the step alone, which is all of them
                except the adaptive ones.
        """
        requested = None
        if callable(callback):
            requested = callback(self, A, z, i, *callback_args)
        elif isinstance(callback, (list, tuple)) and all(map(callable, callback)):
            # Left at its default, the arguments are none for every callback,
            # as for a single one; a list given must match in length.
            per_callback = callback_args if callback_args else [()] * len(callback)
            for each, args in zip(callback, per_callback, strict=True):
                got = each(self, A, z, i, *args)
                if got is not None:
                    requested = got
        else:
            raise ValueError("callbacks should be a callable or a list of callables")
        return requested

    def _medium_ends(self, z: float) -> tuple[float, ...]:
        """Return where each segment of a run over z ends.

        Propagation past the medium length L continues outside it, so a run
        longer than L is two segments, to L and on to z. Solvers that do not
        model a finite medium leave L at 0, which disables the cutoff entirely
        (GPE passes L=0, so every step stays in the medium; DDGPE passes its
        duration T, so a run longer than T is cut there like any other).

        Args:
            z (float): Total propagation distance.

        Returns:
            tuple of float: ``(L, z)`` if the run leaves the medium, else ``(z,)``.
        """
        if 0 < self.L < z:
            return (self.L, z)
        return (z,)

    @staticmethod
    def _whole_steps(distance: float, delta_z: float) -> tuple[int, float]:
        """Split a distance into whole steps and a signed leftover.

        Whole steps, then the distance left over. Taking ceil(distance/dz)
        whole steps instead overshoots by up to a step, and the medium
        imprints its phase over the excess.

        Args:
            distance (float): Distance to cover, positive.
            delta_z (float): Step, negative for a backward run.

        Returns:
            tuple of (int, float):
                Number of whole steps, and the leftover signed like delta_z, so a
                backward run takes its last partial step backward too. 0.0 when
                the leftover is round-off.
        """
        step = abs(delta_z)
        n_steps = int(distance / step + STEP_ROUNDOFF)
        remainder = distance - n_steps * step
        if remainder < STEP_ROUNDOFF * step:
            remainder = 0.0
        return n_steps, math.copysign(remainder, delta_z)

    def _leave_medium(self, field_dtype: npt.DTypeLike) -> None:
        """Zero what the medium provides and re-derive the step constants.

        The potential is re-scaled from ``self.V``, which ``set_medium`` may
        have changed since the run began.

        Args:
            field_dtype (np.dtype):
                Complex dtype of the field, which fixes the width of the constants
                being re-derived.
        """
        for attr in self._medium_attrs:
            setattr(self, attr, OUTSIDE_MEDIUM.get(attr, 0))
        self._precompute_step_constants(self.V, np.dtype(field_dtype))

    @staticmethod
    def _check_distance_and_step(z: float, delta_z: float | None) -> None:
        """Reject a distance or a step the propagation loop cannot take.

        Args:
            z (float): Propagation distance.
            delta_z (float or None): Step, or None for the solver to derive one.

        Raises:
            TypeError: If delta_z is complex.
            ValueError: If delta_z is zero or not finite, or if z is negative or not
                finite. A backward run is a negative delta_z over a positive z.
        """
        if delta_z is not None:
            NLSE._check_step(delta_z)
        if not math.isfinite(z):
            raise ValueError(f"z={z!r} is not a finite distance.")
        if z < 0:
            raise ValueError(
                f"z={z!r} is negative: pass a positive distance and a negative "
                "delta_z to propagate backwards."
            )

    @staticmethod
    def _check_step(delta_z: float) -> None:
        """Reject a step the propagation loop cannot take.

        Args:
            delta_z (float): Step, asked of out_field or returned by a callback.

        Raises:
            TypeError: If delta_z is complex. Imaginary time would need the step limits,
                the propagator cache and the kernels to take a complex step, and
                none of them do.
            ValueError: If delta_z is zero or not finite. A zero step never reaches the
                end of the run, and a NaN one ends it at once.
        """
        if np.iscomplexobj(delta_z):
            raise TypeError(
                f"delta_z={delta_z!r} is complex: imaginary-time evolution is "
                "not supported. Pass a real step; a negative one propagates "
                "backwards."
            )
        if delta_z == 0 or not math.isfinite(delta_z):
            raise ValueError(
                f"delta_z={delta_z!r} is not a step: it must be finite and not zero."
            )

    # Plotting helpers.
    def _to_plot_array(self, A_plot: np.ndarray, target_ndim: int) -> np.ndarray:
        """Reduce dimensions and convert to numpy for plotting."""
        while A_plot.ndim > target_ndim:
            A_plot = A_plot[0]
        if not isinstance(A_plot, np.ndarray):
            A_plot = self._backend.to_numpy(A_plot)
        return A_plot

    def _plot_title(self, z: float) -> str:
        """Return the figure title, in this solver's axis and units."""
        return (
            rf"Field at ${self._plot_axis_symbol}$ = "
            rf"{z:{self._plot_axis_format}} {self._plot_axis_unit}"
        )
