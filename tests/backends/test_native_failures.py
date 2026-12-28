"""A failure that a call of libnlse_cpu returns is raised, not stepped past."""

import ctypes
import importlib.util

import numpy as np
import pytest
from NLSE import _native
from NLSE.backends import cpu_fft, get_backend
from NLSE.kernels import cpu, cpu_blocked, cpu_line, cpu_spectral
from NLSE.kernels.chi import PEAK_DTYPE
from NLSE.kernels.pair_peak import host_terms

COUNT = 8  # elements of a field, and the nodes of a radial one
SIDE = 64  # points a side of a planned step's grid: the least a spectral step takes
STEP = (0.1, 0.0, 1.0, np.inf)  # dz, alpha, g, Isat
MEDIUM = STEP[1:]
PAIR = (1.0, 0.5, np.inf, np.inf, 0.0)  # g11, g12, Isat1, Isat2, alpha2
# A plan's end, called by a finalizer, which cannot raise, and the probe only
# tests call (tests/backends/test_cpu_native_kernels.py).
UNCHECKED = {"nlse_cpu_fft_plan_destroy", "_FMA_PROBE"}
# Each kernel whose grain the import times, and the table it calls.
GRAINS = {
    "propagator": "PROPAGATOR",
    "square_mod": "SQUARE_MOD",
    "axpy": "AXPY",
    "slope": "RHS",
    "rabi": "RABI",
}


def refuse(*args):
    """Stand in for a function of the library: it refuses its arguments."""
    return cpu.CPU_BAD_ARGUMENT


def ones(A):
    """Return an array of ones of A's shape, real at A's width."""
    return np.ones(A.shape, A.real.dtype)


def coupled_step(A):
    """Call nl_prop_c on A, no potential."""
    dz, alpha = STEP[:2]
    cpu._nl_prop_c(A, ones(A), ones(A), dz, alpha, None, *PAIR)


def chi_medium(A):
    """Call chi_medium on A with a table of ones."""
    table, peak = np.ones(COUNT, A.dtype), np.zeros(1, PEAK_DTYPE)
    cpu.chi_medium(A, None, STEP[0], table, table[:1], 0.0, 1.0, peak)


def chi_noise_scales(A):
    """Call chi_noise_scales on A with a table of ones."""
    cpu.chi_noise_scales(A, ones(A), ones(A)[:1], 0.0, 1.0, ones(A))


def grid_step(A):
    """Call the grid medium's step on A."""
    cpu._grid_step("step", A, ones(A), None, None, STEP[0], scalar_grids(A))


def grid_slope(A):
    """Call the grid medium's RK4 slope on A."""
    cpu._grid_slope("slope", A, A.copy(), ones(A), None, None, scalar_grids(A)[:5])


def scalar_grids(A):
    """Return a grid medium of one component: alpha, g11, g12, Isat1, Isat2, alpha2."""
    return (ones(A), ones(A), None, ones(A), None, None)


def pair_peak(A):
    """Call pair_peak on a pair of A."""
    terms = host_terms([np.ones((1, 1))] * 6, (), A.shape)
    cpu.pair_peak(np.stack([A, A]), terms)


def radial_multiply(A):
    """Call radial_multiply on A, its Hankel matrix a new one."""
    matrix = np.ones((COUNT, COUNT), A.real.dtype)
    cpu.radial_multiply(A, A.copy(), matrix, ones(A), False)


def increment_step(A):
    """Call the linear increment step on A, through a plan of its shape."""
    plan = get_backend("CPU").build_fft(A.shape, (0,), A.dtype)[0]
    cpu._increment_in_place(A, A.copy(), plan)


def increment_grid(A):
    """Call increment_grid on one plane of as many rows and columns as A's points."""
    grids, wide = np.ones((1, COUNT, COUNT), A.dtype), A.astype(np.complex128)
    cpu.increment_grid(grids, 0, wide, wide, wide)


def grain(name):
    """Return the call by which the import times a kernel's grain."""
    return lambda A: cpu._GRAIN_KERNELS[name][1](A, A.copy(), ones(A))


# A table of functions of kernels/cpu.py, and a call that takes one of them.
CALLS = [
    ("NL", lambda A: cpu._square_mod_nl_prop(A, *STEP)),
    ("NL_V", lambda A: cpu._square_mod_nl_prop_v(A, ones(A), *STEP)),
    ("NL_GIVEN", lambda A: cpu._nl_prop_without_V(A, ones(A), *STEP)),
    ("NL_COUPLED", coupled_step),
    ("CHI", chi_medium),
    ("PROPAGATOR", lambda A: cpu._apply_propagator(A, A.copy())),
    ("SQUARE_MOD", lambda A: cpu.square_mod(A, ones(A))),
    ("MOMENTS", lambda A: cpu.intensity_moments(A, 1)),
    ("PAIR_PEAK", pair_peak),
    ("AXPY", lambda A: cpu.rk4_axpy(A, A.copy(), 0.5, A.copy())),
    ("AXPY", lambda A: cpu.rk4_accumulate(A, 0.5, A.copy())),
    ("RHS", lambda A: cpu._square_mod_rk4_nl_rhs(A, A.copy(), *MEDIUM)),
    ("GRID_NL", grid_step),
    ("GRID_RHS", grid_slope),
    ("RABI", lambda A: cpu._rabi_coupling(A, A.copy(), STEP[0], 1.0)),
    ("RESERVOIR", lambda A: cpu._reservoir_step(A, A.copy(), ones(A), *[1.0] * 5)),
    ("NOISE", lambda A: cpu.add_noise(A, 1, ones(A), 0, 0)),
    ("NOISE_SCALES", chi_noise_scales),
    ("RADIAL", radial_multiply),
    ("RADIAL_PACK", radial_multiply),
    ("INCREMENT", increment_step),
    ("INCREMENT_GRID", increment_grid),
    *((table, grain(name)) for name, table in GRAINS.items()),
]


@pytest.mark.parametrize(
    ("table", "call"), CALLS, ids=[f"{i}-{table}" for i, (table, _) in enumerate(CALLS)]
)
def test_a_kernel_that_fails_raises(monkeypatch, table, call):
    """Catches a call whose status is dropped: the run would go on from its field."""
    name = f"_NATIVE_{table}"
    native = getattr(cpu, name)
    failing = dict.fromkeys(native, refuse) if isinstance(native, dict) else refuse
    call(np.ones(COUNT, np.complex64))  # these arguments, it takes
    monkeypatch.setattr(cpu, name, failing)
    with pytest.raises(RuntimeError, match="libnlse_cpu returned -2"):
        call(np.ones(COUNT, np.complex64))


def returns_status(value):
    """Return whether a value is a function of the library that returns an int."""
    return getattr(value, "restype", None) is ctypes.c_int


def bound(module):
    """Return the names under which a module holds functions whose status it checks."""
    names = {
        name
        for name, value in vars(module).items()
        if returns_status(value)
        or (isinstance(value, dict) and any(map(returns_status, value.values())))
    }
    return names - UNCHECKED


def test_every_kernel_of_the_library_is_made_to_fail():
    """A function bound later needs its line in CALLS, PLANNED or TRANSFORMS."""
    assert bound(cpu) == {f"_NATIVE_{table}" for table, _ in CALLS}
    assert GRAINS.keys() == cpu._GRAIN_KERNELS.keys()
    for module in (cpu_line, cpu_spectral, cpu_blocked):
        assert bound(module) == {name for owner, name, _ in PLANNED if owner is module}
    # One library holds the kernels too.
    bound_fft = {name for name in bound(cpu_fft._library()) if "_fft_" in name}
    assert bound_fft == {name for name, _ in TRANSFORMS}


def line_run(field):
    """Step the rows of a field on the line step."""
    step = cpu_line.LineStep(SIDE, field.dtype, [(None, MEDIUM)] * len(field), 1)
    factor = step.ordered(np.ones(SIDE, field.dtype))
    program = cpu_spectral.Program((factor,), ((0.1, 0.0),), 0.0, (0.1, 0.0))
    step.run(field, program, 1)


def spectral_run(field):
    """Take a split step of a field on the spectral step."""
    step = cpu_spectral.SpectralStep(field.shape, field.dtype, 1)
    step(field, unit_factors(field), None, STEP)


def spectral_rk4(field):
    """Take an RK4 step of a field on the spectral step."""
    step = cpu_spectral.SpectralStep(field.shape, field.dtype, 1)
    program = cpu_spectral.RK4Program(unit_factors(field)[:2], STEP[0])
    step.rk4(field, program, None, MEDIUM, 1)


def blocked_run(field):
    """Take a step of a field on the blocked step."""
    step = cpu_blocked.BlockedStep(field.shape, field.dtype, SIDE, 1)
    step(field, unit_factors(field), None, STEP)


def blocked_linear(field):
    """Take the linear part of the blocked step on a field."""
    step = cpu_blocked.BlockedStep(field.shape, field.dtype, SIDE, 1)
    step.linear(field, unit_factors(field))


def unit_factors(field):
    """Return the complex64 step's three factors, of ones."""
    return tuple(np.ones(n, field.dtype) for n in (*field.shape, SIDE))


# A step that holds a plan, its function, and a run that calls it.
PLANNED = [
    (cpu_line, "_ORDER", line_run),
    (cpu_line, "_EXECUTE", line_run),
    (cpu_spectral, "_EXECUTE", spectral_run),
    (cpu_spectral, "_RK4", spectral_rk4),
    (cpu_blocked, "_STEP", blocked_run),
    (cpu_blocked, "_LINEAR", blocked_linear),
]


@pytest.mark.parametrize(
    ("module", "name", "call"),
    PLANNED,
    ids=[f"{module.__name__.rpartition('.')[-1]}{name}" for module, name, _ in PLANNED],
)
def test_a_planned_step_that_fails_raises(monkeypatch, module, name, call):
    """As the kernels, for the steps that hold a plan."""
    native = getattr(module, name)
    failing = dict.fromkeys(native, refuse) if isinstance(native, dict) else refuse
    call(np.ones((SIDE, SIDE), np.complex64))
    monkeypatch.setattr(module, name, failing)
    with pytest.raises(RuntimeError, match="libnlse_cpu returned -2"):
        call(np.ones((SIDE, SIDE), np.complex64))


def transform():
    """Plan and run a transform."""
    shape = (SIDE,)
    plan = cpu_fft.NativeTransform(shape, (1,), (0,), np.complex64, True, 1)
    plan(np.ones(shape, np.complex64))


TRANSFORMS = [
    ("nlse_cpu_fft_plan_create", transform),
    ("nlse_cpu_fft_execute", transform),
    ("nlse_cpu_fft_version", cpu_fft.version),
]


@pytest.mark.parametrize(("name", "call"), TRANSFORMS)
def test_a_transform_that_fails_raises(monkeypatch, name, call):
    """As the kernels, for FFTW's plans."""
    call()
    monkeypatch.setattr(cpu_fft._library(), name, refuse)
    with pytest.raises(RuntimeError, match=cpu_fft.STATUS_NAMES[refuse()]):
        call()


class Refusing:
    """The library, one of its functions refusing."""

    def __init__(self, library, name):
        self._library, self._name = library, name

    def __getattr__(self, name):
        """Return the library's function, the refusing one for the name."""
        return refuse if name == self._name else getattr(self._library, name)


def test_a_thread_count_the_library_refuses_stops_the_import(monkeypatch):
    """The import sets the pool's threads, and does not go on without them."""
    library = Refusing(cpu._LIB, "nlse_cpu_set_threads")
    monkeypatch.setattr(_native, "load_library", lambda name: library)
    spec = importlib.util.find_spec("NLSE.kernels.cpu")
    with pytest.raises(RuntimeError, match="set_threads: libnlse_cpu returned -2"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
