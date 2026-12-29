"""Backend-agnostic helpers for the solver tests."""

import contextlib
import ctypes
import functools

import numpy as np
import pytest
from NLSE import (
    CNLSE,
    DDGPE,
    GPE,
    NLSE,
    CNLSE_1d,
    Method,
    NLSE_1d,
    NLSE_3d,
    NLSE_radial,
    Splitting,
)
from NLSE.backends import get_backend, list_available_backends, pass_tuning
from NLSE.kernels import fused_axis as fa
from NLSE.kernels.fused_axis import MediumTerms, PassShape
from NLSE.solvers.parameter import GridAttribute
from scipy.constants import atomic_mass, c, epsilon_0

PRECISION_COMPLEX = np.complex64
AVAILABLE_BACKENDS = list_available_backends()
# A run's steps in one launch against one launch a step, over the peak, where
# libnlse_metal's FFT program steps it (MLX, not a radial line): the program adds
# a linear step's increment in the next step's nonlinear pass (submit in
# native/metal/step.cpp), rounded otherwise than in a pass of its own. Measured
# at most 1.3e-9 (test_slabs_in_one_launch_are_the_field_a_step_a_call_gives's
# plane), 6.1e-9 in tests/solvers/test_callbacks.py (one float32 ulp, Yoshida, M3
# Max); 0 on CPU, CL and the radial Hankel program. About three times the most.
METAL_LAUNCH_ATOL = 2e-8
# The same where its passes of one axis step the plane: a launch's inner steps
# round otherwise than its ends. Measured at most 1.1e-7 in
# tests/solvers/test_callbacks.py (one float32 ulp, 1 to 16 columns, M3 Max).
# About three times the most.
METAL_PASSES_ATOL = 3e-7
LINE_STEPS = fa.FusedAxisPasses.line_steps  # before any test notes its launches
# Of the cavity's dispersion, given to the exciton by the curved DDGPEs, unitless.
EXCITON_SHARE = 0.5


# Convergence order of each splitting and of RK4: the slope
# tests/solvers/test_rabi_coupling.py measures and the README's table states.
ORDERS = {Splitting.LIE: 1, Splitting.STRANG: 2, Splitting.YOSHIDA: 4, Method.RK4: 4}

# What a command buffer failing_runs marked reports: nlse_mlx.cpp's INJECTED_FAILURE.
INJECTED = "injected by _fail_next_runs"
# What a pass failing_passes marked reports: step.cpp's INJECTED_FAILURE.
INJECTED_PASS = "injected by nlse_metal_fail_next_passes"
# MLX's error for a failed command buffer (its CommandEncoder::commit's completed
# handler), as the tests' stand-in for it raises it.
MLX_FAILURE = "[METAL] Command buffer execution failed: injected."
# Points a thread the stood-for fused-axis tuner runs with: any gives the same field.
TUNER_SLOTS = 8


def fixed_choice(
    kind, device, *, step=pass_tuning.Step.PASSES, slots=TUNER_SLOTS, tile=1
):
    """Stand for the tuner: these passes serve in this shape, wherever they can."""
    if step not in pass_tuning.families(kind):
        return pass_tuning.LIBRARY
    *others, n = kind.shape[-kind.axes :]
    line = PassShape(n, slots, kind.stepped.lines, pad_shift=0)
    columns = (PassShape(n, slots, tile, pad_shift=0) for n in reversed(others))
    return pass_tuning.Choice(step, line, *columns)


def stub_tuner(monkeypatch):
    """Stand for the fused-axis passes' tuner, CUPY's and CL's: nothing is measured."""
    monkeypatch.setattr(pass_tuning, "choice", fixed_choice)


def spy_open_segment(backend, seg, *, serve, taken):
    """Open the segment in the passes, noting whether they took it."""
    stepper = serve(backend, seg)
    taken.append(stepper is not None)
    return stepper


def run_segment(backend, segment):
    """Return a segment's field after one closed run of its steps, None if declined."""
    stepper = backend.open_segment(segment)
    if stepper is None:
        return None
    else:
        return stepper.advance(
            segment.field, segment.n_steps, opening=True, closing=True
        )


def noted_kernel(passes, name, *, kernel, builds, **defines):
    """Return the passes' kernel, noting the terms of a medium's build."""
    if "HAS_LOSS_" in defines:
        builds.add((defines["HAS_LOSS_"], defines["HAS_SAT_"]))
    return kernel(passes, name, **defines)


def noted_line_steps(passes, src, dst, run, medium, steps, *, launched, **ends):
    """Launch as line_steps does, noting the launch's steps."""
    launched.append(steps)
    LINE_STEPS(passes, src, dst, run, medium, steps, **ends)


def note_launches(monkeypatch, **limits):
    """Return the list each launch of lines adds its steps to, under these limits."""
    launched = []
    for name, value in limits.items():
        monkeypatch.setattr(fa, name, value)
    spy = functools.partialmethod(noted_line_steps, launched=launched)
    monkeypatch.setattr(fa.FusedAxisPasses, "line_steps", spy)
    return launched


def full_terms(alpha, Isat):
    """Stand for medium_terms: both terms, whatever the medium's constants."""
    return MediumTerms()


class Ahead:
    """A callback recording each call's (z, i), asking steps ahead (None: every step)."""

    def __init__(self, steps):
        self.steps = steps
        self.seen = []

    def __call__(self, simu, A, z, i):
        self.seen.append((z, i))

    def steps_ahead(self, simu, z, i):
        return self.steps


def as_numpy(simu, array):
    """Return a backend array as numpy so assertions can be backend-agnostic.

    Args:
        simu (NLSE): Solver owning the backend the array lives on.
        array (Any): Array on the host or on a device.

    Returns:
        np.ndarray: The array on the host.
    """
    if array is None or isinstance(array, np.ndarray):
        return array
    return simu._backend.to_numpy(array)


class Crossings:
    """Every host-device crossing NLSE makes inside NonlocalChi._set_chi, by name."""

    def __init__(self, set_chi):
        self.set_chi = set_chi
        self.inside = False
        self.names = []

    def __call__(self, *args):
        self.inside = True
        try:
            return self.set_chi(*args)
        finally:
            self.inside = False

    def watch(self, name, crossing, crosses=lambda *_: True):
        """Return crossing, recording name inside _set_chi where crosses(its args)."""
        return functools.partial(self.crossed, name, crossing, crosses)

    def crossed(self, name, crossing, crosses, *args, **kwargs):
        """Record name if inside _set_chi and crosses(args); return crossing's result."""
        if self.inside and crosses(*args):
            self.names.append(name)
        else:
            pass  # outside _set_chi, or no crossing: a view of a device array
        return crossing(*args, **kwargs)


def watch_crossings(monkeypatch, backend, adapter):
    """Return the Crossings of adapter's _set_chi: what NLSE takes through the host.

    alkalichi's own copies (cuda.host_copy) are not seen.
    """
    cupy = pytest.importorskip("cupy")
    crossings = Crossings(adapter._set_chi)
    monkeypatch.setattr(adapter, "_set_chi", crossings)
    monkeypatch.setattr(
        backend, "to_numpy", crossings.watch("to_numpy", backend.to_numpy)
    )
    monkeypatch.setattr(
        backend,
        "from_numpy",
        crossings.watch(
            "from_numpy", backend.from_numpy, lambda a: isinstance(a, np.ndarray)
        ),
    )
    monkeypatch.setattr(cupy, "asnumpy", crossings.watch("asnumpy", cupy.asnumpy))
    return crossings


def device_chi_mark(cuda_library):
    """Return the mark of a test for a CUPY solver with alkalichi's CUDA solve."""
    return pytest.mark.skipif(
        "CUPY" not in AVAILABLE_BACKENDS or not cuda_library.available(),
        reason="needs CuPy and alkalichi's CUDA solve",
    )


def relative_error(got, expected):
    """Return ``max |got - expected| / max |expected|``."""
    return float(np.max(np.abs(got - expected)) / np.max(np.abs(expected)))


def relative_l2(got, expected):
    """Return the relative L2 distance of ``got`` from ``expected``."""
    return np.linalg.norm(got - expected) / np.linalg.norm(expected)


def whole_propagator(simu, propagator, dtype=PRECISION_COMPLEX):
    """Return P, on the host, from what ``_build_propagator`` built for ``dtype``.

    It builds ``P - 1`` where the field steps by increment (``_steps_by_increment``).

    Args:
        simu (NLSE): Solver that built it.
        propagator (Any): The propagator, on the host or on a device.
        dtype (np.dtype): Complex dtype it was built for.

    Returns:
        np.ndarray: The propagator P.
    """
    host = as_numpy(simu, propagator)
    return host + 1 if simu._steps_by_increment(dtype) else host


def mlx_field(values, shape):
    """Return values broadcast to shape: an evaluated, row-major complex64 MLX array."""
    import mlx.core as mx  # only where MLX is: the Metal tests skip without it

    rows = np.ascontiguousarray(np.broadcast_to(values, shape), dtype=np.complex64)
    field = mx.array(rows)
    mx.eval(field)
    return field


def native_run(step, field, params, chi=(), maps=()):
    """Return field after a run of params on a libnlse_metal context, evaluated.

    The run goes through the MLX extension, as a segment's does, on the
    context's own propagators.

    Args:
        step (metal_step.MetalStep): The context.
        field (mx.array): ``(batch, *step.shape)``; it keeps its values.
        params (metal_step.RunParams): The run's program.
        chi (sequence of mx.array): A chi run's table, below and peak; none else.
        maps (sequence of tuple): ``(metal_step.MAP_*, mx.array)``, the maps the run reads.

    Returns:
        mx.array: The field after the run, a new array.

    Raises:
        RuntimeError: If the library refuses the run; nothing is issued.
    """
    import mlx.core as mx  # only where MLX is: the Metal tests skip without it
    from NLSE._native import load_mlx_extension

    out, *_ = load_mlx_extension().run(
        field, step.handle, ctypes.addressof(params), [], list(chi), list(maps)
    )
    mx.eval(out)
    return out


@contextlib.contextmanager
def failing_runs(count):
    """Mark the command buffers of the next count native runs failed, inside the block.

    The MLX extension's stand-in for a GPU hang (``_fail_next_runs``): each
    such buffer completes, and its check (``failed_runs``) reads its status as
    Error. Disarmed when the block ends, however many it marked.

    Args:
        count (int): Runs to mark, in the order this thread issues them.

    Yields:
        ModuleType: The extension, ``_nlse_mlx``.
    """
    from NLSE._native import load_mlx_extension

    extension = load_mlx_extension()
    extension._fail_next_runs(count)
    try:
        yield extension
    finally:
        extension._fail_next_runs(0)


@contextlib.contextmanager
def failing_passes(count):
    """Mark the command buffers of the next count profiled passes failed, inside the block.

    libnlse_metal's stand-in for a GPU hang (``nlse_metal_fail_next_passes``):
    ``MetalStep.profile`` reads each such buffer's status as Error once it
    completes. Disarmed when the block ends, however many it marked.

    Args:
        count (int): Passes to mark, in the order this thread commits them.
    """
    from NLSE.kernels import metal_step

    lib = metal_step._library()
    lib.nlse_metal_fail_next_passes(count)
    try:
        yield
    finally:
        lib.nlse_metal_fail_next_passes(0)


def assert_c_contiguous(array, message):
    """Assert C-contiguity for array types that expose the concept.

    Args:
        array (Any): Array to check.
        message (str): Assertion message.
    """
    if hasattr(array, "flags"):
        assert array.flags.c_contiguous, message


def random_field(shape, dtype=PRECISION_COMPLEX):
    """Return a random complex field as numpy.

    Args:
        shape (tuple): Shape of the field.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        np.ndarray: Random complex field.
    """
    rng = np.random.default_rng(0)
    return (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)


def assert_components_in_order(simu, shape):
    """Assert ``_take_components`` hands back the first component, then the second.

    Each component holds its own random values, so a swap or a wrong axis fails.

    Args:
        simu (NLSE): A two-component solver.
        shape (tuple): Field shape, the component axis third from the end.
    """
    field = random_field(shape)
    first, second = simu._take_components(simu._backend.from_numpy(field))
    np.testing.assert_array_equal(as_numpy(simu, first), field[..., 0, :, :])
    np.testing.assert_array_equal(as_numpy(simu, second), field[..., 1, :, :])


# ── Building a solver ────────────────────────────────────────────────────────
# The physics is stated once here; a module states only what differs.
# NLSE_3d, GPE and DDGPE keep their own parameters, which really differ.

WAIST = 2.23e-3
WAIST2 = 70e-6  # the second component's, deliberately not the first's
WINDOW = 4 * WAIST

PHYSICS = {
    "alpha": 20,
    "power": 1.05,
    "window": WINDOW,
    "n2": -1.6e-9,
    "n12": -1e-10,
    "V": None,
    "L": 1e-3,
    "Isat": 10e4,
}

# Component 2's parameters, as multiples of component 1's. The constructor
# makes them equal -- alpha2 = alpha, n22 = n2, I_sat2 = I_sat, k2 = k -- so a
# test that leaves them alone cannot see a kernel reading the wrong one of the
# pair. Five such mutations survived the suite before this.
ASYMMETRY = {"alpha2": 0.5, "n22": 0.4, "I_sat2": 0.25}
WAVELENGTH2 = 795e-9
# Solvers on a line, whose power is per unit length.
LINE_SOLVERS = (NLSE_1d, CNLSE_1d)
# W/m, 375.7: a Gaussian of WAIST on a line peaks at sqrt(2/pi) P / w, so this
# gives it the peak intensity of the 2D beam, 2 P / (pi w^2), at PHYSICS power.
LINE_POWER = PHYSICS["power"] * np.sqrt(2 / np.pi) / WAIST


# Every constructor argument of every solver, each nonzero so that one taken
# in the wrong unit changes the solver. A grid of SMALL points keeps a run
# short. GPE's are SI; DDGPE's are its tests' ps and um (hbar 0.654 meV ps).
SMALL = 16
_OPTICS = {
    **{k: v for k, v in PHYSICS.items() if k != "n12"},
    "V": np.full((SMALL, SMALL), 1e-6, dtype=np.float32),
    "NX": SMALL,
    "NY": SMALL,
    "nl_length": 1e-5,
    "wvl": WAVELENGTH2,
    "backend": "CPU",
}
_LINE = {
    **{k: v for k, v in _OPTICS.items() if k != "NY"},
    "power": LINE_POWER,
    "V": _OPTICS["V"][0],
}
_RABI = {"n12": PHYSICS["n12"], "omega": 1e3}
ARGUMENTS = {
    NLSE: _OPTICS,
    NLSE_1d: _LINE,
    NLSE_radial: _LINE,
    NLSE_3d: {
        **{k: v for k, v in _OPTICS.items() if k != "power"},
        "energy": 1e-6,
        "window": (WINDOW, WINDOW, 1e-12),
        "D0": 1e-26,
        "vg": 2e8,
        "V": np.full((SMALL, SMALL, SMALL), 1e-6, dtype=np.float32),
        "NZ": SMALL,
    },
    CNLSE: {**_OPTICS, **_RABI},
    CNLSE_1d: {**_LINE, **_RABI},
    GPE: {
        "gamma": 0.1,
        "N": 1e5,
        "window": 100e-6,
        "g": 1e-12,
        "V": np.full((SMALL, SMALL), 1e2, dtype=np.float32),
        "m": 87 * atomic_mass,
        "NX": SMALL,
        "NY": SMALL,
        "sat": 1e15,
        "nl_length": 1e-6,
        "backend": "CPU",
    },
    DDGPE: {
        "gamma": 0.07 / 0.654,
        "power": 1.0,
        "window": 256.0,
        "g": 1e-2 / 0.654,
        "omega": 5.07 / 0.654,
        "T": 1.0,
        "omega_exc": 1484.44 / 0.654,
        "omega_cav": 1482.76 / 0.654,
        "detuning": 0.17 / 0.654,
        "k_z": 27.0,
        "V": np.full((SMALL, SMALL), 1e-2, dtype=np.float32),
        "g12": 1e-3,
        "gamma_in": 1e-3,
        "gamma_r": 2e-3,
        "g_r": 3e-3,
        "NX": SMALL,
        "NY": SMALL,
        "Isat": 1e3,
        "nl_length": 1.0,
        "backend": "CPU",
    },
}
# Each solver's short run, (z, delta_z), ten steps.
RUNS = dict.fromkeys(ARGUMENTS, (0.001, 0.0001)) | {
    GPE: (1e-4, 1e-5),
    DDGPE: (0.1, 0.01),
}
# Samples of DDGPE's temporal drive: one per asked step (ddgpe.py,
# _drive_sample), and RUNS[DDGPE] asks for 10, so twice that is to spare.
DRIVE_SAMPLES = 20


def ten_steps(simu, field, **options):
    """Return the field a short run of this solver gives.

    Args:
        simu (NLSE): The solver.
        field (np.ndarray): The input field.
        **options: Passed on to `out_field`.

    Returns:
        np.ndarray: The output field.
    """
    z, delta_z = RUNS[type(simu)]
    if isinstance(simu, DDGPE):
        flat = np.ones(field.shape[-2:], dtype=field.dtype)
        pulse = np.ones(DRIVE_SAMPLES, dtype=field.dtype)
        drive = [(flat, pulse, flat, pulse)]
        return simu.out_field(
            field.copy(),
            z,
            None,
            delta_z,
            verbose=False,
            callback_args=drive,
            **options,
        )
    return simu.out_field(field.copy(), z, delta_z, verbose=False, **options)


# The second component's parameter that CNLSE's constructor, or DDGPE's, sets
# from the first's.
TWINS = {
    "alpha": "alpha2",
    "n2": "n22",
    "I_sat": "I_sat2",
    "power": "power2",
    "gamma": "gamma2",
    "g": "g2",
}
# What DDGPE's constructor works omega_pump out from, besides the detuning.
PUMP_SOURCES = ("omega", "omega_exc", "omega_cav")


def assign_as_built(simu, name, value, built):
    """Assign an attribute, and those its constructor argument sets along with it.

    Args:
        simu (NLSE): The solver to change.
        name (str): The attribute.
        value (Any): Its new value.
        built (NLSE): A solver built with that value, to read the others from.
    """
    setattr(simu, name, value)
    twin = TWINS.get(name)
    if twin is not None and hasattr(simu, twin):
        setattr(simu, twin, getattr(built, twin))
    if isinstance(simu, DDGPE) and name in PUMP_SOURCES:
        simu.omega_pump = built.omega_pump


def public_state(simu):
    """Return a solver's public attributes, its read-only grid ones included.

    Args:
        simu (NLSE): The solver.

    Returns:
        dict: Attribute name to value.
    """
    state = {k: v for k, v in vars(simu).items() if not k.startswith("_")}
    cls = type(simu)
    grid = [k for k in dir(cls) if isinstance(getattr(cls, k), GridAttribute)]
    return {**state, **{name: getattr(simu, name) for name in grid}}


def assert_same_state(simu, other, rtol=0.0):
    """Assert two solvers hold the same public attributes.

    Args:
        simu (NLSE): The solvers.
        other (NLSE): The solvers.
        rtol (float): Relative tolerance; 0 asks for equal values.
    """
    mine = public_state(simu)
    theirs = public_state(other)
    assert mine.keys() == theirs.keys()
    for name, value in mine.items():
        if value is None:
            assert theirs[name] is None, name
        else:
            np.testing.assert_allclose(theirs[name], value, rtol=rtol, err_msg=name)


def make(cls, backend="CPU", n=None, symmetric=True, **overrides):
    """Return a solver of this class with the shared optical parameters.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        n (int, optional): Grid points along every spatial axis.
        symmetric (bool):
            Whether the two components of a coupled solver share one set of
            parameters, as the constructor leaves them. Pass False to give them
            their own, which is what makes a kernel reading the wrong one of a
            pair visible; the default matches the constructor so that converting
            a test to this factory does not change what it runs.
        **overrides: Any constructor argument, by keyword. A 1D solver's ``power``
            defaults to `LINE_POWER`, in W/m.

    Returns:
        NLSE: The solver.
    """
    import inspect

    accepted = set(inspect.signature(cls.__init__).parameters)
    params = {k: v for k, v in PHYSICS.items() if k in accepted}
    if n is not None:
        for axis in ("NX", "NY"):
            if axis in accepted:
                params[axis] = n
    params["backend"] = backend
    if issubclass(cls, LINE_SOLVERS) and cls is not NLSE_radial:
        params["power"] = LINE_POWER
    params.update(overrides)
    solver = cls(**params)
    if hasattr(solver, "n22") and not symmetric:
        for name, factor in ASYMMETRY.items():
            setattr(solver, name, factor * getattr(solver, name))
        solver.k2 = 2 * np.pi / WAVELENGTH2
    return solver


def gaussian_beam(r_sq, waist, k, z, dims):
    """Return the paraxial Gaussian beam, the closed form of free diffraction.

    Args:
        r_sq (np.ndarray): Squared distance to the axis, in m^2.
        waist (float): 1/e radius of the field at ``z = 0``, in m.
        k (float): Wavenumber, in 1/m.
        z (float): Distance from the waist, in m.
        dims (int): Number of transverse dimensions, 1 or 2.

    Returns:
        np.ndarray: The complex field, unit amplitude on axis at the waist.
    """
    q = 1 + 2j * z / (k * waist**2)
    return q ** (-dims / 2) * np.exp(-r_sq / (waist**2 * q))


def gaussian(shape, waists=(WAIST, WAIST2), window=WINDOW, dtype=PRECISION_COMPLEX):
    """Return a smooth field of this shape, one Gaussian per component.

    Args:
        shape (tuple): Field shape, with a leading 2 for a coupled field.
        waists (tuple): Beam waist per component.
        window (float): Extent of the grid.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        np.ndarray: The field.
    """
    coupled = len(shape) > 1 and shape[0] == 2
    grid = shape[1:] if coupled else shape
    axes = [np.linspace(-window / 2, window / 2, n) for n in grid]
    r2 = (
        sum(a**2 for a in np.meshgrid(*axes, indexing="ij"))
        if len(axes) > 1
        else axes[0] ** 2
    )
    if not coupled:
        return np.exp(-r2 / waists[0] ** 2).astype(dtype)
    return np.stack([np.exp(-r2 / w**2) for w in waists[:2]]).astype(dtype)


def elliptic_profile(XX, YY, centre, waists):
    """Return an elliptic Gaussian amplitude, peak 1, at centre (x, y), m."""
    (x0, y0), (wx, wy) = centre, waists
    return np.exp(-(((XX - x0) / wx) ** 2) - ((YY - y0) / wy) ** 2)


def field_shape(simu):
    """Return the shape of one field of this solver: components, then grid.

    Args:
        simu (NLSE): Solver of any of the seven classes.

    Returns:
        tuple: The shape, with a leading 2 for a coupled solver.
    """
    grid = (simu.NX,) if len(simu._last_axes) == 1 else simu.XX.shape
    return (2,) * simu._component_axes + grid


def exact_power(simu, A):
    """Return each field's power, from the grid cell and float64 sums.

    Args:
        simu (NLSE): Solver of any of the seven classes.
        A (np.ndarray): Field on the host.

    Returns:
        np.ndarray: Power, or energy or atoms, of each field in ``A``.
    """
    if isinstance(simu, NLSE_radial):
        cell = simu.node_area  # the quadrature's weights, one per node
    else:
        steps = (
            simu.delta_X,
            getattr(simu, "delta_Y", 1.0),
            getattr(simu, "delta_T", 1.0),
        )
        cell = np.prod(steps[: len(simu._last_axes)])
    # A condensate's integral counts atoms; a beam's is a power, c eps_0 |E|^2 / 2.
    scale = 1.0 if isinstance(simu, GPE) else c * epsilon_0 / 2
    intensity = np.abs(A.astype(np.complex128)) ** 2
    return scale * np.sum(cell * intensity, axis=simu._last_axes)


def skip_without_double(backend, dtype):
    """Skip a complex128 run on a backend without double precision.

    Args:
        backend (str): Name of the backend the run is on.
        dtype (np.dtype): Complex dtype of the field.
    """
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision")


class CurvedExciton(DDGPE):
    """A DDGPE whose exciton disperses too: its propagator is not flat."""

    def _branches(self):
        """Return DDGPE's branches, the exciton's curved."""
        return curve_exciton(super()._branches())


def curve_exciton(operator):
    """Return the operator with a share of the cavity's added to the exciton's."""
    curved = operator.copy()
    curved[..., 0, :, :] += EXCITON_SHARE * curved[..., 1, :, :]
    return curved


class CurvedOnGrid(DDGPE):
    """A DDGPE whose exciton disperses on the grid's operator alone."""

    def _operator_on_grid(self):
        """Return DDGPE's operator, the exciton's curved."""
        return curve_exciton(super()._operator_on_grid())


def curved_rk4(own):
    """Return ``own()``, a _compute_propagator_rk4, the exciton's curved."""
    return curve_exciton(own())


def set_curved_rk4(simu):
    """Return simu with a curved _compute_propagator_rk4 set on the instance."""
    simu._compute_propagator_rk4 = functools.partial(
        curved_rk4, simu._compute_propagator_rk4
    )
    return simu
