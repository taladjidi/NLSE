"""What every solver class does alike: propagator, plans, buffers, a step, a run.

One test per contract, parametrized over the classes and the backends. The
contracts particular to one class stay in that class's module.
"""

import numpy as np
import pytest
from helpers import (
    ARGUMENTS,
    AVAILABLE_BACKENDS,
    LINE_SOLVERS,
    PRECISION_COMPLEX,
    WINDOW,
    as_numpy,
    assert_c_contiguous,
    exact_power,
    field_shape,
    gaussian_beam,
    make,
    random_field,
    whole_propagator,
)
from NLSE import (
    CNLSE,
    DDGPE,
    GPE,
    NLSE,
    CNLSE_1d,
    NLSE_1d,
    NLSE_3d,
    NLSE_radial,
    Splitting,
)
from scipy.constants import c, hbar

if "CUPY" in AVAILABLE_BACKENDS:
    import cupy as cp
    from NLSE.backends.cupy_backend import _CuFFTPlan

N = 256  # grid points per spatial axis
# Step of the propagator check and of the optical runs, in the solver's unit of
# z: m for the optical solvers, s for GPE, ps for DDGPE.
DZ_TEST = 1e-4
# Pulse length of NLSE_3d's grid, in s: the time window holds 8 of them.
PULSE = 2e-6
# NLSE_3d's dispersion, in s^2/m, whose phase over DZ_TEST is about a radian at
# the band edge (Omega = 2.49e7 rad/s on this grid). A physical D0 gives
# 3.1e-6 rad, which np.allclose cannot tell from its opposite.
D0_VISIBLE = 3.2e-11
# Condensate of the GPE cases: atoms, and g in rad/s m^2 for g n = 1e3 rad/s
# at the mean density over a 1 mm window.
GPE_ATOMS = 1e6
GPE_WINDOW = 1e-3
# DDGPE's polariton physics, helpers.ARGUMENTS's (the example's: ps, um, energies
# in meV over hbar = 0.654 meV ps), on this module's grid and without its V.
POLARITON = {
    key: ARGUMENTS[DDGPE][key]
    for key in (
        "window",
        "g",
        "omega",
        "T",
        "omega_exc",
        "omega_cav",
        "detuning",
        "k_z",
    )
}
# What helpers.PHYSICS leaves out of the classes with parameters of their own:
# test_nlse_3d.py's and test_gpe.py's values, and POLARITON lossless.
SOLVER_ARGUMENTS = {
    NLSE_3d: {
        "energy": 1.05 * PULSE,  # J
        "window": [WINDOW, 8 * PULSE],  # m transverse, s in time
        "D0": D0_VISIBLE,  # s^2/m
        "vg": 0.1 * c,  # m/s
        "NZ": 128,  # time points
        # 4 cells across BEAM_WAIST, whose spectrum is exp(-39) at the band
        # edge; N points took 9.5 s of FFTW planning on the CPU.
        "NX": 64,
        "NY": 64,
    },
    GPE: {
        "gamma": 0,  # 1/s
        "N": GPE_ATOMS,  # atoms
        "window": GPE_WINDOW,  # m
        "g": 1e3 / (GPE_ATOMS / GPE_WINDOW**2),  # rad/s m^2
    },
    DDGPE: {
        **POLARITON,
        "gamma": 0,  # 1/ps
        # Pumped at the density where g n meets the detuning, as test_ddgpe.py.
        "power": POLARITON["detuning"] / POLARITON["g"],
    },
}
ALL_SOLVERS = [NLSE, NLSE_1d, NLSE_radial, NLSE_3d, CNLSE, CNLSE_1d, GPE, DDGPE]
# NLSE_radial's transform is a matrix product: it builds no FFT plan.
FFT_SOLVERS = [cls for cls in ALL_SOLVERS if cls is not NLSE_radial]
# A window extent no solver is built with, in the solver's unit of length.
EDITED_EXTENT = 9.0
# Saturations no solver takes: np.inf is the one that saturates nothing.
NOT_POSITIVE = (0.0, -1.0, np.nan, None)
# The attributes a saturation is assigned to after construction, where a
# solver has them.
SATURATIONS = ("I_sat", "I_sat2", "sat")
# The paraxial optical solvers, whose linear step has the Gaussian beam as its
# closed form.
OPTICAL_SOLVERS = [NLSE, NLSE_1d, NLSE_radial, NLSE_3d, CNLSE, CNLSE_1d]
# The solvers whose lossless run has nothing but the norm to keep.
CONSERVATIVE_SOLVERS = [*OPTICAL_SOLVERS, GPE]
# A beam well inside the window and well resolved: 16 waists across the
# window, 16 cells across the waist (on N = 256 points).
WAISTS_PER_WINDOW = 16
BEAM_WAIST = WINDOW / WAISTS_PER_WINDOW
# Absolute tolerance of the one-step Gaussian beam check, unit peak; the
# step lands within 3.6e-7 on CPU and MLX (float32).
BEAM_ATOL = 1e-5
# Steps of the norm check, each of the solver's RUN_STEP (DZ_TEST by default).
# GPE's is in s, short against its 1 ms nonlinear time 1/(g n); NLSE_3d's, in m,
# is under the 9.99e-5 m its split-step accuracy cap takes from the beam.
RUN_STEPS = 10
RUN_STEP = {GPE: 1e-8, NLSE_3d: 5e-5}
# Normalization and the norm a run keeps, relative, float32.
NORM_RTOL = 1e-4
# Field rescaled by normalization, against the field given: float32 round-off.
SHAPE_RTOL = 1e-4
SHAPE_ATOL = 1e-6
# The parameters test_retrieve_arrays_from_gpu batches, per class: the copies
# each class's module carried.
BATCHED_PARAMETERS = {
    NLSE: ("alpha", "n2", "I_sat"),
    NLSE_3d: ("alpha", "n2", "I_sat"),
    CNLSE: ("alpha", "n2", "n12", "I_sat"),
    DDGPE: ("gamma", "g", "omega", "omega_cav", "omega_exc"),
}
# Members of that batch.
BATCH_MEMBERS = 2
# Amplitude of its random potential, in the solver's unit of V: any value.
POTENTIAL_SCALE = 1e-4


def solver(cls, backend, **overrides):
    """Return a solver of ``cls`` on an N grid, with this module's parameters.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        **overrides: Any argument of `helpers.make`, by keyword.

    Returns:
        NLSE: The solver.
    """
    return make(cls, backend, n=N, **{**SOLVER_ARGUMENTS.get(cls, {}), **overrides})


def per_component(simu, values):
    """Return one array per component, stacked for a coupled solver.

    Args:
        simu (NLSE): Solver.
        values (list): One array per component, the first alone used uncoupled.

    Returns:
        np.ndarray: The array the solver's field layout holds.
    """
    return np.stack(values) if simu._component_axes else values[0]


def wavenumbers(simu):
    """Return the wavenumber of each component, in 1/m."""
    return (simu.k, simu.k2) if simu._component_axes else (simu.k,)


def transverse_k_sq(simu):
    """Return the squared transverse wavenumber on the grid, in 1/m^2."""
    if isinstance(simu, LINE_SOLVERS):
        return simu.Kx**2
    return simu.Kxx**2 + simu.Kyy**2


def transverse_r_sq(simu):
    """Return the squared distance to the axis on the grid, in m^2."""
    if isinstance(simu, LINE_SOLVERS):
        return simu.X**2
    return simu.XX**2 + simu.YY**2


def paraxial_propagator(simu, dz):
    """Return free diffraction over ``dz``, at each component's wavenumber."""
    k_sq = transverse_k_sq(simu)
    return per_component(
        simu, [np.exp(-0.5j * k_sq / k * dz) for k in wavenumbers(simu)]
    )


def dispersive_propagator(simu, dz):
    """Return diffraction and group-velocity dispersion over ``dz``."""
    return paraxial_propagator(simu, dz) * np.exp(0.5j * simu.D0 * simu.Omega**2 * dz)


def matter_wave_propagator(simu, dz):
    """Return the free evolution of a condensate over ``dz`` seconds."""
    return np.exp(-0.5j * hbar * transverse_k_sq(simu) / simu.m * dz)


def polariton_propagator(simu, dz):
    """Return the flat exciton and dispersive cavity phases over ``dz``."""
    k_sq = transverse_k_sq(simu)
    exciton = np.exp(-1j * (simu.omega_exc - simu.omega_pump) * dz)
    cavity = simu.omega_cav * np.sqrt(1 + k_sq / simu.k_z**2) - simu.omega_pump
    return np.stack([np.broadcast_to(exciton, k_sq.shape), np.exp(-1j * cavity * dz)])


PROPAGATORS = {
    NLSE: paraxial_propagator,
    NLSE_1d: paraxial_propagator,
    NLSE_radial: paraxial_propagator,
    NLSE_3d: dispersive_propagator,
    CNLSE: paraxial_propagator,
    CNLSE_1d: paraxial_propagator,
    GPE: matter_wave_propagator,
    DDGPE: polariton_propagator,
}


def beams(simu, z):
    """Return the Gaussian beam of BEAM_WAIST at ``z``, one per component."""
    # NLSE_radial's line is a radius: its beam is the plane's.
    line = isinstance(simu, LINE_SOLVERS) and not isinstance(simu, NLSE_radial)
    dims = 1 if line else 2
    r_sq = transverse_r_sq(simu)
    return per_component(
        simu, [gaussian_beam(r_sq, BEAM_WAIST, k, z, dims) for k in wavenumbers(simu)]
    )


def waist_field(simu):
    """Return a Gaussian WAISTS_PER_WINDOW times narrower than the window."""
    waist = simu.window[0] / WAISTS_PER_WINDOW
    field = np.exp(-transverse_r_sq(simu) / waist**2)
    return per_component(simu, [field] * (1 + simu._component_axes))


def linear(cls):
    """Return the arguments that make ``cls`` linear and lossless."""
    linear = {"n2": 0, "alpha": 0}
    return {**linear, "n12": 0} if issubclass(cls, CNLSE) else linear


@pytest.mark.parametrize("cls", ALL_SOLVERS, ids=lambda cls: cls.__name__)
def test_build_propagator(backend, cls) -> None:
    """The split-step propagator is the class's closed form."""
    simu = solver(cls, backend)
    prop = whole_propagator(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
    assert np.allclose(prop, PROPAGATORS[cls](simu, DZ_TEST)), (
        f"{cls.__name__}: the propagator is not its closed form. (Backend {backend})"
    )


@pytest.mark.parametrize("cls", FFT_SOLVERS, ids=lambda cls: cls.__name__)
def test_build_fft_plan(backend, cls) -> None:
    """One plan, over the solver's spatial (and time) axes."""
    simu = solver(cls, backend)
    A = random_field(field_shape(simu))
    plans = simu._build_fft_plan(A)
    assert len(plans) == 1, f"{cls.__name__}: {len(plans)} plans. (Backend {backend})"
    if backend == "CPU":
        axes = plans[0].axes
    elif backend == "CL":
        assert plans[0]._spec["shape"] == A.shape, f"{cls.__name__}: plan shape"
        axes = plans[0]._spec["axes"]
    elif backend == "MLX":
        axes = plans[0]
    elif backend == "CUPY":
        assert isinstance(plans[0], _CuFFTPlan), f"{cls.__name__}: plan type"
        axes = plans[0]._axes
    else:
        pytest.fail(f"no plan check for backend {backend}")
    assert tuple(axes) == simu._last_axes, (
        f"{cls.__name__}: the plan transforms {axes}. (Backend {backend})"
    )


@pytest.mark.parametrize("cls", ALL_SOLVERS, ids=lambda cls: cls.__name__)
def test_prepare_output_array(backend, cls) -> None:
    """The buffers are contiguous, and normalization only rescales each field."""
    simu = solver(cls, backend)
    A = random_field(field_shape(simu))
    out, out_sq = simu._prepare_output_array(A, normalize=True)
    for name, array in (("field", out), ("intensity", out_sq)):
        assert_c_contiguous(array, f"the {name} buffer is not C-contiguous")
        if backend == "CPU":
            assert isinstance(array, np.ndarray), f"the {name} buffer left numpy"
            assert array.flags.aligned, f"the {name} buffer is not aligned"
    out = as_numpy(simu, out)
    assert out.shape == A.shape, f"{cls.__name__}: {out.shape}. (Backend {backend})"
    peak = {"axis": simu._last_axes, "keepdims": True}
    np.testing.assert_allclose(
        out / np.max(np.abs(out), **peak),
        A / np.max(np.abs(A), **peak),
        rtol=SHAPE_RTOL,
        atol=SHAPE_ATOL,
        err_msg=f"{cls.__name__}: normalization reshaped a field. (Backend {backend})",
    )


@pytest.mark.parametrize("cls", OPTICAL_SOLVERS, ids=lambda cls: cls.__name__)
def test_split_step(backend, cls) -> None:
    """One linear step of a Rayleigh length lands each component on its beam."""
    simu = solver(cls, backend, symmetric=False, **linear(cls))
    z_rayleigh = simu.k * BEAM_WAIST**2 / 2
    E = beams(simu, 0).astype(PRECISION_COMPLEX)
    A, A_sq = simu._prepare_output_array(E, normalize=False)
    simu.plans = simu._build_fft_plan(A)
    simu.propagator = simu._build_propagator(PRECISION_COMPLEX, z_rayleigh)
    # out_field sends the arrays for a device backend; a step by hand must too.
    if simu._backend.is_device_backend:
        simu._send_arrays_to_gpu()
    A = simu.split_step(
        A,
        A_sq,
        simu.V,
        simu.propagator,
        simu.plans,
        z_rayleigh,
        splitting=Splitting.STRANG,
    )
    np.testing.assert_allclose(
        as_numpy(simu, A),
        beams(simu, z_rayleigh),
        rtol=0,
        atol=BEAM_ATOL,
        err_msg=f"{cls.__name__}: one step is not the beam at zR. (Backend {backend})",
    )


@pytest.mark.parametrize("cls", CONSERVATIVE_SOLVERS, ids=lambda cls: cls.__name__)
def test_a_lossless_run_keeps_the_norm(backend, cls) -> None:
    """A run with no loss ends with the power (energy, atoms) it was normalized to.

    A beam, not a plane wave: a plane wave has no transverse wavenumber for a
    propagator to lose norm at.
    """
    simu = solver(cls, backend, **({} if cls is GPE else {"alpha": 0}))
    E = waist_field(simu).astype(PRECISION_COMPLEX)
    step = RUN_STEP.get(cls, DZ_TEST)
    out = as_numpy(
        simu,
        simu.out_field(
            E,
            RUN_STEPS * step,
            delta_z=step,
            verbose=False,
            plot=False,
            splitting=Splitting.LIE,
        ),
    )
    assert out.shape == E.shape, f"{cls.__name__}: {out.shape}. (Backend {backend})"
    power = exact_power(simu, out)
    np.testing.assert_allclose(
        power,
        simu._norm_target(power.ndim),
        rtol=NORM_RTOL,
        err_msg=f"{cls.__name__}: the norm was not kept. (Backend {backend})",
    )


# DDGPE's out_field needs a drive and takes no method: test_ddgpe.py covers it.
@pytest.mark.parametrize(
    "cls",
    [cls for cls in ALL_SOLVERS if cls is not DDGPE],
    ids=lambda cls: cls.__name__,
)
@pytest.mark.parametrize(
    "option,value", [("splitting", "strang"), ("method", "split_step")]
)
def test_out_field_refuses_a_string_scheme(backend, cls, option, value) -> None:
    """Every solver refuses a scheme given as a string, even a member's value."""
    simu = solver(cls, backend)
    with pytest.raises(TypeError, match=f"{option} must be a"):
        simu.out_field(waist_field(simu), DZ_TEST, verbose=False, **{option: value})


def saturation_argument(cls):
    """Name of this class's saturation argument: GPE's is a density, ``sat``."""
    return "sat" if cls is GPE else "Isat"


@pytest.mark.parametrize("cls", ALL_SOLVERS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("value", NOT_POSITIVE, ids=repr)
def test_a_saturation_that_is_not_positive_is_refused(cls, value) -> None:
    """Built with it or assigned it afterwards, every solver refuses it."""
    with pytest.raises(ValueError, match="positive"):
        cls(**{**ARGUMENTS[cls], saturation_argument(cls): value})
    simu = cls(**ARGUMENTS[cls])
    for name in (name for name in SATURATIONS if hasattr(simu, name)):
        with pytest.raises(ValueError, match="positive"):
            setattr(simu, name, value)


@pytest.mark.parametrize("cls", ALL_SOLVERS, ids=lambda cls: cls.__name__)
def test_an_infinite_saturation_reads_back_as_infinity(cls) -> None:
    """np.inf is taken, built with or assigned, and I_sat reads back as np.inf."""
    simu = cls(**{**ARGUMENTS[cls], saturation_argument(cls): np.inf})
    for name in (name for name in SATURATIONS if hasattr(simu, name)):
        setattr(simu, name, np.inf)
    assert simu.I_sat == np.inf, f"{cls.__name__}: I_sat is {simu.I_sat}"


@pytest.mark.parametrize("cls", ALL_SOLVERS, ids=lambda cls: cls.__name__)
def test_the_grid_is_read_only_once_built(cls) -> None:
    """Assigning a grid size or extent raises, naming the fix: a new solver.

    The window cannot be edited in place either, through the solver or
    through the list the caller built it from.
    """
    window = ARGUMENTS[cls]["window"]
    caller = list(window) if isinstance(window, tuple) else [window, window]
    simu = cls(**{**ARGUMENTS[cls], "window": caller})
    built = tuple(caller[:2])
    caller[0] = EDITED_EXTENT
    with pytest.raises(TypeError):
        simu.window[0] = EDITED_EXTENT
    assert simu.window == built, f"{cls.__name__}.window followed an edit"
    names = ["NX", "NY", "window", *(["NZ", "window_t"] if cls is NLSE_3d else [])]
    for name in names:
        held = getattr(simu, name)
        with pytest.raises(AttributeError, match="Build a new solver"):
            setattr(simu, name, held)
        assert getattr(simu, name) is held, f"{cls.__name__}.{name} changed"


def test_a_grid_attribute_read_before_the_constructor_names_itself() -> None:
    """The error names the public attribute, not the slot behind it."""
    with pytest.raises(AttributeError, match=r"NLSE\.NX is read before"):
        _ = object.__new__(NLSE).NX


@pytest.mark.skipif("CUPY" not in AVAILABLE_BACKENDS, reason="CuPy not available")
@pytest.mark.parametrize("cls", list(BATCHED_PARAMETERS), ids=lambda cls: cls.__name__)
def test_retrieve_arrays_from_gpu(cls) -> None:
    """The step's arrays go to the device and come back; batched scalars stay."""
    names = BATCHED_PARAMETERS[cls]
    simu = solver(cls, "CUPY")
    grid = field_shape(simu)[-len(simu._last_axes) :]
    simu.V = (POTENTIAL_SCALE * np.random.random(grid)).astype(np.float32)
    # The propagator is built while the parameters are still scalars.
    simu.propagator = simu._build_propagator(np.complex64, DZ_TEST)
    batch = (BATCH_MEMBERS,) + (1,) * len(field_shape(simu))
    for name in names:
        setattr(simu, name, np.full(batch, getattr(simu, name)))
    simu._send_arrays_to_gpu()
    for name in ("propagator", "V"):
        assert isinstance(getattr(simu, name), cp.ndarray), f"{name} not on the GPU"
    # Batched parameters stay on the host: the kernels take one member's
    # scalars per launch.
    for name in names:
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} left the host"
    simu._retrieve_arrays_from_gpu()
    back = ("propagator", *names, *(("V",) if cls in OPTICAL_SOLVERS else ()))
    for name in back:
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} not back on host"
