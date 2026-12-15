"""Cross-backend correctness tests."""

import matplotlib
from helpers import AVAILABLE_BACKENDS
from NLSE import Method, Splitting

matplotlib.use("Agg")  # non-interactive backend for plot tests

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import PRECISION_COMPLEX, as_numpy, exact_power, make, random_field
from NLSE import CNLSE, GPE, NLSE, CNLSE_1d, NLSE_1d, NLSE_3d
from NLSE.backends import get_backend
from scipy.constants import c, epsilon_0

GPU_BACKENDS = [b for b in AVAILABLE_BACKENDS if b != "CPU"]

# Physical parameters matching reference
N = 128
waist = 2.23e-3
window = 4 * waist
L = 1e-3
n12 = 0.5e-9

# Step used wherever a test builds a propagator or takes a step by hand.
DZ_TEST = 1e-4
# Smallest change, relative to the field's peak, that a potential of height
# V_HEIGHT must make in one RK4 step of DZ_TEST (measured: 4e-2).
V_STEP_MIN = 1e-2
# Small grid for fast tests
S = 64
# The test potential: a Gaussian bump of this height (a.u., as V is documented
# at NLSE/solvers/cnlse.py:53) and 1/e radius (m), as the tests this file
# replaced built it.
V_HEIGHT = 1e-4
V_RADIUS = 2e-3
# Weak nonlinearities (m^2/W) and the step (m) at which CNLSE split step and RK4
# agree, from the test this file replaced.
N2_WEAK = -1e-10
N12_WEAK = 1e-10
DZ_FINE = 1e-5
# A loss with alpha*L = 1 (1/m), and the relative error allowed on the power
# left: measured 9.9e-6 (split step) and 1.4e-7 (RK4); 5.1e-2 if the loss is
# 5% off. At alpha*L = 0.01 half the loss passed a 1% tolerance.
DECAY_ALPHA = 1e3
DECAY_RTOL = 1e-4
# A backend against the CPU, over the peak amplitude: measured 3.9e-6 at most
# (NLSE on MLX), and 6.0e-3 for a coupling 5% off. Relative to each point, the
# wings' float32 noise used 0.40 of a tolerance that coupling used 2.3 times.
VS_CPU_PEAK_FRACTION = 1e-4
# Lie against RK4 on NLSE: the two schemes use 0.16 of it, an n2 5% off 7.4.
SCHEMES_RTOL = 5e-3
SCHEMES_ATOL = 1e-4  # V/m
# Lie against RK4 on CNLSE, over the peak amplitude: measured 3.7e-5 at most
# (MLX), and 1.2e-3 for a cross coupling 5% off. Relative to each point, the
# float32 noise of the wings hid a 20% error.
CNLSE_SCHEMES_PEAK_FRACTION = 2e-4
# What a code path's name says of its precision: complex128 where it holds this,
# complex64 otherwise. Runs on a backend without fp64 are skipped.
DOUBLE_PRECISION = "double_precision"
# No saturation, so the loss is linear and the power a run keeps is
# exp(-alpha z) of what it started with (docs/physics_problem.md:18), and the
# relative error allowed on it: measured 8.4e-7 at most on the CPU; a loss 5%
# off is 1.0e-4 off after one DZ_TEST step, 1.0e-3 after L.
UNSATURATED = {"Isat": np.inf}
LOSS_RTOL = 1e-5
# Fields in the batch the plot test hands plot_field: more than one, so that
# drawing another member than the first shows.
PLOT_BATCH = 3
# A transform and its inverse against the field, as the round-trip tests this
# replaced allowed it on the CPU and MLX.
FFT_RTOL = 1e-5
FFT_ATOL = 1e-6
# The RK4 dispersion propagator against its closed form, both in float32
# (relative, dimensionless; the cast of the reference is its only error).
PROPAGATOR_RTOL = 1e-5
# Whether each backend runs complex128. CL's depends on its device
# (NLSE/backends/opencl.py:356-362), so it is not listed.
FP64_SUPPORT = {"CPU": True, "CUPY": True, "MLX": False}
# What each allocation gives, and an array of each dtype the backends carry.
ALLOCATIONS = {"allocate_field": np.complex64, "allocate_real_field": np.float32}
TRANSFERRED = {
    "complex64": random_field((S, S)),
    "float32": np.ascontiguousarray(random_field((S, S)).real),
}
# A device kernel against the CPU's (pinned to closed forms by
# test_cpu_native_kernels.py), |A|^2 in [0, 2), 2 alpha dz = 0.04 (the solved
# branch, nlse_cpu.h:69-70). Kerr and the potential turn the phase by up to
# 0.5 rad, cross-Kerr 0.24 rad, Rabi 1.11 rad: each term is far past the tolerance.
KERNEL_N = 256  # points per side
KERNEL_DZ, KERNEL_ALPHA = 1e-2, 2.0  # m, 1/m
KERNEL_G, KERNEL_G12 = 50.0, -20.0  # 1/m per unit of |A|^2
KERNEL_ISAT, KERNEL_ISAT2 = 2.0, 3.0  # units of |A|^2
KERNEL_V_PEAK = 50.0  # 1/m
KERNEL_OMEGA = 111.0  # 1/m, omega dz = 1.11 rad
# Two fields and the potential's shape, then the fields' |A|^2.
KERNEL_A1, KERNEL_A2, KERNEL_V_SHAPE = random_field((3, KERNEL_N, KERNEL_N))
KERNEL_V = (KERNEL_V_PEAK * KERNEL_V_SHAPE.real).astype(np.float32)
KERNEL_SQ1 = (np.abs(KERNEL_A1) ** 2).astype(np.float32)
KERNEL_SQ2 = (np.abs(KERNEL_A2) ** 2).astype(np.float32)
# The eight split-step kernels among test_capabilities.py's REQUIRED_METHODS and
# their arguments, in signature order; square_mod's second is the array it writes.
KERNEL_SQ = (KERNEL_SQ1, KERNEL_SQ2)
KERNEL_STEP = (KERNEL_DZ, KERNEL_ALPHA)
KERNEL_ONE = (KERNEL_G, KERNEL_ISAT)
KERNEL_TWO = (KERNEL_G, KERNEL_G12, KERNEL_ISAT, KERNEL_ISAT2)
KERNEL_CASES = {
    "square_mod": (KERNEL_A1, np.zeros_like(KERNEL_SQ1)),
    "nl_prop": (KERNEL_A1, KERNEL_SQ1, *KERNEL_STEP, KERNEL_V, *KERNEL_ONE),
    "nl_prop_without_V": (KERNEL_A1, KERNEL_SQ1, *KERNEL_STEP, *KERNEL_ONE),
    "nl_prop_c": (KERNEL_A1, *KERNEL_SQ, *KERNEL_STEP, KERNEL_V, *KERNEL_TWO),
    "nl_prop_without_V_c": (KERNEL_A1, *KERNEL_SQ, *KERNEL_STEP, *KERNEL_TWO),
    "square_mod_nl_prop": (KERNEL_A1, *KERNEL_STEP, *KERNEL_ONE),
    "square_mod_nl_prop_v": (KERNEL_A1, KERNEL_V, *KERNEL_STEP, *KERNEL_ONE),
    "rabi_coupling": (KERNEL_A1, KERNEL_A2, KERNEL_DZ, KERNEL_OMEGA),
}
# Their grid twins, and the RK4 slopes', each term a grid of two or three values
# along the points: 2 alpha dz is 0, 0.04 (solved) and 0.4 (frozen) in turn.
KERNEL_ALPHA_GRID = KERNEL_ALPHA * np.resize([0.0, 1.0, 10.0], KERNEL_SQ1.shape)
KERNEL_TERMS = (KERNEL_G, KERNEL_G12, KERNEL_ISAT, KERNEL_ISAT2)
KERNEL_TWO_GRID = tuple(
    np.resize([v, 2 * v], KERNEL_SQ1.shape).astype(np.float32) for v in KERNEL_TERMS
)
KERNEL_ONE_GRID = KERNEL_TWO_GRID[0], KERNEL_TWO_GRID[2]
KERNEL_STEP_GRID = (KERNEL_DZ, KERNEL_ALPHA_GRID.astype(np.float32))
KERNEL_SLOPE = (KERNEL_A2, KERNEL_A1)
KERNEL_ALPHA_ONLY = KERNEL_STEP_GRID[1:]
GRID_KERNEL_CASES = {
    "grid_nl_prop": (
        KERNEL_A1,
        KERNEL_SQ1,
        *KERNEL_STEP_GRID,
        KERNEL_V,
        *KERNEL_ONE_GRID,
    ),
    "grid_nl_prop_without_V": (
        KERNEL_A1,
        KERNEL_SQ1,
        *KERNEL_STEP_GRID,
        *KERNEL_ONE_GRID,
    ),
    "grid_nl_prop_c": (
        KERNEL_A1,
        *KERNEL_SQ,
        *KERNEL_STEP_GRID,
        KERNEL_V,
        *KERNEL_TWO_GRID,
    ),
    "grid_nl_prop_without_V_c": (
        KERNEL_A1,
        *KERNEL_SQ,
        *KERNEL_STEP_GRID,
        *KERNEL_TWO_GRID,
    ),
    "grid_rk4_nl_rhs": (
        *KERNEL_SLOPE,
        KERNEL_SQ1,
        *KERNEL_ALPHA_ONLY,
        *KERNEL_ONE_GRID,
    ),
    "grid_rk4_nl_rhs_v": (
        *KERNEL_SLOPE,
        KERNEL_SQ1,
        KERNEL_V,
        *KERNEL_ALPHA_ONLY,
        *KERNEL_ONE_GRID,
    ),
    "grid_rk4_nl_rhs_c": (
        *KERNEL_SLOPE,
        *KERNEL_SQ,
        *KERNEL_ALPHA_ONLY,
        *KERNEL_TWO_GRID,
    ),
    "grid_rk4_nl_rhs_c_v": (
        *KERNEL_SLOPE,
        *KERNEL_SQ,
        KERNEL_V,
        *KERNEL_ALPHA_ONLY,
        *KERNEL_TWO_GRID,
    ),
}
# A device kernel against the CPU's: rtol is square_mod's in the test this
# replaced; atol covers the float32 rounding
# where rabi_coupling's two terms cancel (the CPU reference is in double). Worst
# |got - ref| / (atol + rtol |ref|), seeds 0-99: 0.19 on Apple OpenCL, 0.19 on MLX.
KERNEL_RTOL = 1e-6
KERNEL_ATOL = 1e-6
# An RK4 slope adds g |A|^2 A and V A to A_prop, where the two can cancel:
# worst |got - ref| 1.6e-6 on Apple OpenCL (M3 Max), past KERNEL_ATOL.
KERNEL_SLOPE_ATOL = 1e-5
# A batch of grid kernel calls: members of their own fields and alpha grid, the
# other terms and V shared, so each member is a launch at its offset whose
# alpha block starts past the buffer's first element.
KERNEL_MEMBERS = 3
KERNEL_FIELDS = (KERNEL_A1, KERNEL_A2, KERNEL_SQ1, KERNEL_SQ2)
# The grid twins that take V, by the plain kernel each is the twin of, and an
# absorbing potential for them: the imaginary part a loss of KERNEL_V_PEAK / 2.
V_GRID_KERNELS = {
    "grid_nl_prop": "nl_prop",
    "grid_nl_prop_c": "nl_prop_c",
    "grid_rk4_nl_rhs_v": "rk4_nl_rhs_v",
    "grid_rk4_nl_rhs_c_v": "rk4_nl_rhs_c_v",
}
KERNEL_COMPLEX_V = (KERNEL_V * (1 + 0.5j)).astype(np.complex64)


def make_nlse(backend="CPU", n=N, **overrides):
    """Return an NLSE with this module's parameters."""
    return make(NLSE, backend, n=n, **overrides)


def make_cnlse(backend="CPU", n=N, **overrides):
    """Return a CNLSE with this module's parameters."""
    return make(CNLSE, backend, n=n, **{"n12": n12, **overrides})


def beam(simu):
    """Return the Gaussian test field on the solver's grid."""
    XX, YY = np.meshgrid(simu.X, simu.Y)
    return np.exp(-(XX**2 + YY**2) / waist**2).astype(PRECISION_COMPLEX)


def beam_pair(simu):
    """Return the coupled test field: two Gaussians of different widths."""
    XX, YY = np.meshgrid(simu.X, simu.Y)
    E_in = np.zeros((2, *XX.shape), dtype=PRECISION_COMPLEX)
    E_in[0] = np.exp(-(XX**2 + YY**2) / waist**2)
    E_in[1] = 0.5 * np.exp(-(XX**2 + YY**2) / (1.5 * waist) ** 2)
    return E_in


def precision_of(case):
    """Return the complex dtype a code path's name asks for.

    Args:
        case (str): The code path's name.

    Returns:
        type: np.complex128 if the name holds DOUBLE_PRECISION, else complex64.
    """
    return np.complex128 if DOUBLE_PRECISION in case else PRECISION_COMPLEX


def skip_without_fp64(backend, dtype):
    """Skip the test if a solver's backend cannot run ``dtype``."""
    if dtype == np.complex128 and not backend.supports_double_precision():
        pytest.skip(f"{backend.name} has no fp64, so a complex128 field cannot run")


def assert_matches_the_cpu(got, expected, label):
    """Assert a backend's field is the CPU's, to VS_CPU_PEAK_FRACTION of its peak.

    Args:
        got (np.ndarray): The backend's field, on the host.
        expected (np.ndarray): The CPU's.
        label (str): Backend and code path, for the message.
    """
    np.testing.assert_allclose(
        got,
        expected,
        rtol=0,
        atol=VS_CPU_PEAK_FRACTION * np.max(np.abs(expected)),
        err_msg=f"{label} does not match the CPU",
    )


def bump(n):
    """Return the test potential on an n x n grid spanning the window, float64."""
    x = np.linspace(-window / 2, window / 2, n)
    XX, YY = np.meshgrid(x, x)
    return V_HEIGHT * np.exp(-(XX**2 + YY**2) / V_RADIUS**2)


def grid_bump(simu):
    """Return the test potential on the solver's own grid, float32."""
    V = V_HEIGHT * np.exp(-(simu.XX**2 + simu.YY**2) / V_RADIUS**2)
    return V.astype(np.float32)


def rk4_step(simu, field, V):
    """Return the field after one RK4 step of DZ_TEST, with the potential V.

    Args:
        simu (NLSE): The solver, on the CPU.
        field (np.ndarray): The field to step.
        V (np.ndarray | None): The potential, or None for no potential.

    Returns:
        np.ndarray: The stepped field.
    """
    A, _ = simu._prepare_output_array(field, normalize=True)
    plans = simu._build_fft_plan(A)
    prop = simu._dispersion_on_device(np.complex64)
    simu.split_step_RK4(A, V, prop, plans, DZ_TEST)
    return A


def total_power(simu, field):
    """Return the power a field carries, summed over its components.

    Args:
        simu (NLSE): The solver.
        field (np.ndarray): The field, on the host.

    Returns:
        float: Its power, in W.
    """
    return float(np.sum(exact_power(simu, field)))


def power_in(simu, field, run):
    """Return the power a run starts with, normalized as the run asks.

    Args:
        simu (NLSE): The solver, on the CPU.
        field (np.ndarray): The field given to the run.
        run (dict): The run's out_field keywords.

    Returns:
        float: The power of the field the run steps, in W.
    """
    A, _ = simu._prepare_output_array(field, normalize=run.get("normalize", True))
    return total_power(simu, A)


def test_fft_roundtrip(backend):
    """The FFT is np.fft.fft2, and the IFFT returns the original array."""
    simu = make_nlse(backend)
    A_orig = random_field((N, N))
    A, _ = simu._prepare_output_array(A_orig.copy(), normalize=False)
    plans = simu._build_fft_plan(A)
    A_hat = simu._backend.fft(A, plans)
    np.testing.assert_allclose(
        as_numpy(simu, A_hat),
        np.fft.fft2(A_orig),
        rtol=FFT_RTOL,
        atol=FFT_ATOL * N,
        err_msg=f"{backend}: the forward FFT is not np.fft.fft2",
    )
    A = simu._backend.ifft(A_hat, plans)
    np.testing.assert_allclose(
        as_numpy(simu, A),
        A_orig,
        rtol=FFT_RTOL,
        atol=FFT_ATOL,
        err_msg=f"{backend}: FFT roundtrip failed to recover the original array",
    )


def test_power_conservation(backend):
    """Propagation with alpha=0 conserves the norm."""
    simu = make_nlse(backend, alpha=0)
    E_in = beam(simu)
    E_out = simu.out_field(E_in, L, verbose=False, plot=False, splitting=Splitting.LIE)
    norm = np.sum(np.abs(E_out) ** 2 * simu.delta_X * simu.delta_Y)
    norm *= c * epsilon_0 / 2
    np.testing.assert_allclose(
        norm,
        simu.power,
        rtol=1e-4,
        err_msg=f"Norm not conserved on {backend} (alpha=0)",
    )


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
def test_power_decay(method):
    """Propagation with alpha>0 gives expected exponential power decay."""
    simu = make_nlse("CPU", n=S, alpha=DECAY_ALPHA, n2=1e-10, Isat=1e20)
    E_in = beam(simu)
    E_out = simu.out_field(
        E_in,
        L,
        delta_z=DZ_FINE,
        verbose=False,
        plot=False,
        normalize=False,
        method=method,
    )
    power_start = np.sum(np.abs(E_in) ** 2) * simu.delta_X * simu.delta_Y
    power_out = np.sum(np.abs(E_out) ** 2) * simu.delta_X * simu.delta_Y
    expected_ratio = np.exp(-DECAY_ALPHA * L)
    rel_error = np.abs(power_out / power_start - expected_ratio) / expected_ratio
    assert rel_error < DECAY_RTOL, (
        f"{method}: the power left is {rel_error:.2e} off exp(-alpha L)"
    )


@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("with_V", [False, True], ids=["no_V", "V"])
def test_nlse_matches_the_cpu(backend, method, with_V):
    """NLSE on each backend matches the CPU reference."""
    V = bump(N) if with_V else None
    simu_ref = make_nlse("CPU", V=V)
    simu_test = make_nlse(backend, V=V)
    E_in = beam(simu_ref)
    E_ref = simu_ref.out_field(E_in.copy(), L, verbose=False, plot=False, method=method)
    E_test = simu_test.out_field(
        E_in.copy(), L, verbose=False, plot=False, method=method
    )
    np.testing.assert_allclose(
        E_test,
        E_ref,
        rtol=0,
        atol=VS_CPU_PEAK_FRACTION * np.max(np.abs(E_ref)),
        err_msg=f"{method} {backend} does not match CPU reference (V: {with_V})",
    )


CNLSE_VS_CPU = {
    "coupled_propagation": ({}, {}, False),
    "cnlse_rk4": ({}, {"method": Method.RK4}, False),
    "cnlse_rk4_with_potential": ({}, {"method": Method.RK4}, True),
    "coupled_propagation_with_potential": ({}, {}, True),
    "coupled_propagation_with_omega": ({"omega": 1e3}, {}, False),
    "coupled_propagation_double_split_step": (
        {},
        {"splitting": Splitting.STRANG},
        False,
    ),
}


@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("case", sorted(CNLSE_VS_CPU))
def test_cnlse_matches_the_cpu(backend, case):
    """CNLSE on each backend matches the CPU reference."""
    overrides, run, with_V = CNLSE_VS_CPU[case]
    if with_V:
        overrides = {**overrides, "V": bump(S)}
    simu_ref = make_cnlse("CPU", n=S, **overrides)
    simu_test = make_cnlse(backend, n=S, **overrides)
    E_in = beam_pair(simu_ref)
    E_ref = simu_ref.out_field(E_in.copy(), L, verbose=False, plot=False, **run)
    E_test = simu_test.out_field(E_in.copy(), L, verbose=False, plot=False, **run)
    assert not np.any(np.isnan(E_test)), (
        f"{backend} returned NaN: the propagator dtype no longer matches "
        f"the field, so the kernels are reading it at the wrong width"
    )
    np.testing.assert_allclose(
        E_test,
        E_ref,
        rtol=0,
        atol=VS_CPU_PEAK_FRACTION * np.max(np.abs(E_ref)),
        err_msg=f"CNLSE {backend} does not match CPU reference ({case})",
    )


@pytest.mark.parametrize("with_V", [False, True], ids=["no_V", "V"])
def test_split_step_vs_rk4(backend, with_V):
    """Split-step and RK4 converge to same result."""
    V = bump(N) if with_V else None
    simu_ss = make_nlse(backend, V=V)
    simu_rk = make_nlse(backend, V=V)
    E_in = beam(simu_ss)
    E_ss = simu_ss.out_field(
        E_in.copy(), L, verbose=False, plot=False, splitting=Splitting.LIE
    )
    E_rk = simu_rk.out_field(
        E_in.copy(), L, verbose=False, plot=False, method=Method.RK4
    )
    np.testing.assert_allclose(
        E_rk,
        E_ss,
        rtol=SCHEMES_RTOL,
        atol=SCHEMES_ATOL,
        err_msg=f"RK4 vs split_step mismatch on {backend} (V: {with_V})",
    )


@pytest.mark.parametrize("with_V", [False, True], ids=["no_V", "V"])
def test_cnlse_split_step_vs_rk4(backend, with_V):
    """CNLSE split-step and RK4 converge to same result, at weak nonlinearity."""
    overrides = {"n2": N2_WEAK, "n12": N12_WEAK}
    if with_V:
        overrides["V"] = bump(S)
    simu_ss = make_cnlse(backend, n=S, **overrides)
    simu_rk = make_cnlse(backend, n=S, **overrides)
    E_in = beam_pair(simu_ss)
    run = {"verbose": False, "plot": False, "delta_z": DZ_FINE}
    E_ss = simu_ss.out_field(E_in.copy(), L, splitting=Splitting.LIE, **run)
    E_rk = simu_rk.out_field(E_in.copy(), L, method=Method.RK4, **run)
    np.testing.assert_allclose(
        E_rk,
        E_ss,
        rtol=0,
        atol=CNLSE_SCHEMES_PEAK_FRACTION * np.max(np.abs(E_ss)),
        err_msg=f"CNLSE RK4 vs split_step mismatch on {backend} (V: {with_V})",
    )


class TestCPUBackendMethods:
    """Tests for CPUBackend methods not covered by propagation tests."""

    def test_from_numpy(self):
        """from_numpy returns contiguous array."""
        from NLSE.backends.cpu import CPUBackend

        backend = CPUBackend()
        # Create non-contiguous array via transpose
        arr = np.ones((4, 8), dtype=np.float32).T
        assert not arr.flags.c_contiguous
        result = backend.from_numpy(arr)
        assert result.flags.c_contiguous

    def test_to_numpy_passthrough(self):
        """to_numpy is identity for CPU arrays."""
        from NLSE.backends.cpu import CPUBackend

        backend = CPUBackend()
        arr = np.ones((S, S))
        assert backend.to_numpy(arr) is arr


def test_a_backend_is_named_as_it_was_asked(backend):
    """get_backend gives the backend of that name."""
    assert get_backend(backend).name == backend


@pytest.mark.parametrize(
    "backend_name", [b for b in AVAILABLE_BACKENDS if b in FP64_SUPPORT]
)
def test_double_precision_support_is_declared(backend_name):
    """A backend says whether it runs complex128, as FP64_SUPPORT has it."""
    device = get_backend(backend_name)
    assert device.supports_double_precision() is FP64_SUPPORT[backend_name]


@pytest.mark.parametrize("allocation", sorted(ALLOCATIONS))
def test_an_allocation_is_zeros_of_its_shape_and_dtype(backend, allocation):
    """allocate_field and allocate_real_field give zeros, on the device."""
    device = get_backend(backend)
    got = device.to_numpy(getattr(device, allocation)((S, S), ALLOCATIONS[allocation]))
    assert got.shape == (S, S)
    assert got.dtype == ALLOCATIONS[allocation]
    assert not got.any()


@pytest.mark.parametrize("dtype", sorted(TRANSFERRED))
def test_an_array_round_trips_through_the_backend(backend, dtype):
    """from_numpy then to_numpy gives a numpy array of the same values."""
    device = get_backend(backend)
    host = TRANSFERRED[dtype]
    got = device.to_numpy(device.from_numpy(host.copy()))
    assert isinstance(got, np.ndarray)
    assert got.dtype == host.dtype
    np.testing.assert_array_equal(got, host)


def host_copies(args):
    """Return a kernel's arguments with each array copied, the scalars as they are.

    Args:
        args (tuple): Arrays on the host, and scalars.

    Returns:
        list: The arguments, none sharing memory with ``args``.
    """
    return [a.copy() if isinstance(a, np.ndarray) else a for a in args]


def as_outputs(result):
    """Return a kernel's result as a tuple of its arrays.

    Args:
        result (Any): One array, or rabi_coupling's pair.

    Returns:
        tuple: The arrays.
    """
    return result if isinstance(result, tuple) else (result,)


def skip_a_broadcasting_graph(broadcasts_natively, backend_name, kernel):
    """Skip a grid twin on a backend that broadcasts the medium in its graph (MLX).

    Every other backend has the twins: one missing fails the test.

    Args:
        broadcasts_natively (bool): Whether the backend broadcasts the medium in
            its graph.
        backend_name (str): Its name.
        kernel (str): The kernel the test calls.
    """
    if kernel in GRID_KERNEL_CASES and broadcasts_natively:
        pytest.skip(f"{backend_name} broadcasts the medium in its graph: no {kernel}")


@pytest.mark.parametrize("backend_name", GPU_BACKENDS)
@pytest.mark.parametrize("kernel", sorted(KERNEL_CASES | GRID_KERNEL_CASES))
def test_a_kernel_matches_the_cpus(backend_name, kernel):
    """A device kernel steps its inputs as the CPU's, to KERNEL_RTOL and KERNEL_ATOL."""
    device = get_backend(backend_name)
    skip_a_broadcasting_graph(
        device.broadcasts_parameters_natively, backend_name, kernel
    )
    cases = KERNEL_CASES | GRID_KERNEL_CASES
    args = host_copies(cases[kernel])
    expected = as_outputs(getattr(get_backend("CPU").kernels, kernel)(*args))
    on_device = [
        device.from_numpy(a) if isinstance(a, np.ndarray) else a
        for a in host_copies(cases[kernel])
    ]
    got = as_outputs(getattr(device.kernels, kernel)(*on_device))
    assert len(got) == len(expected)
    for out, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(
            device.to_numpy(out),
            reference,
            rtol=KERNEL_RTOL,
            atol=KERNEL_SLOPE_ATOL if "rk4" in kernel else KERNEL_ATOL,
            err_msg=f"{backend_name}.{kernel} differs from the CPU's",
        )


def member_argument(arg, member):
    """Return a grid kernel's argument for one member of KERNEL_MEMBERS.

    Args:
        arg (Any): An argument of GRID_KERNEL_CASES.
        member (int): The member.

    Returns:
        Any: A field rolled by ``member`` points, alpha's grid times
            ``member + 1``, anything else as it is.
    """
    if any(arg is field for field in KERNEL_FIELDS):
        return np.roll(arg, member, axis=-1)
    elif arg is KERNEL_STEP_GRID[1]:
        return (arg * (member + 1)).astype(np.float32)
    else:
        return arg


def batched_argument(arg):
    """Return a grid kernel's argument over KERNEL_MEMBERS: member_argument's, stacked.

    Args:
        arg (Any): An argument of GRID_KERNEL_CASES.

    Returns:
        Any: The members' arrays stacked when they differ, else ``arg``.
    """
    members = [member_argument(arg, member) for member in range(KERNEL_MEMBERS)]
    return arg if members[1] is arg else np.stack(members)


@pytest.mark.parametrize("backend_name", GPU_BACKENDS)
@pytest.mark.parametrize("kernel", sorted(GRID_KERNEL_CASES))
def test_a_batched_grid_kernel_matches_the_cpus_members(backend_name, kernel):
    """Each member's launch reads its own alpha block and the shared grids' start."""
    device = get_backend(backend_name)
    skip_a_broadcasting_graph(
        device.broadcasts_parameters_natively, backend_name, kernel
    )
    args = GRID_KERNEL_CASES[kernel]
    cpu_kernel = getattr(get_backend("CPU").kernels, kernel)
    expected = np.stack(
        [
            cpu_kernel(*host_copies([member_argument(a, b) for a in args]))
            for b in range(KERNEL_MEMBERS)
        ]
    )
    on_device = [
        device.from_numpy(a) if isinstance(a, np.ndarray) else a
        for a in host_copies([batched_argument(a) for a in args])
    ]
    got = getattr(device.kernels, kernel)(*on_device)
    np.testing.assert_allclose(
        device.to_numpy(got),
        expected,
        rtol=KERNEL_RTOL,
        atol=KERNEL_SLOPE_ATOL if "rk4" in kernel else KERNEL_ATOL,
        err_msg=f"{backend_name}.{kernel} differs from the CPU's members",
    )


def plain_argument(arg):
    """Return a grid kernel's argument for its plain twin: a grid term's number.

    Args:
        arg (Any): An argument of GRID_KERNEL_CASES.

    Returns:
        Any: KERNEL_ALPHA or KERNEL_TERMS' number for a grid term, the complex
            potential for KERNEL_V, anything else as it is.
    """
    numbers = [(KERNEL_STEP_GRID[1], KERNEL_ALPHA)]
    numbers += list(zip(KERNEL_TWO_GRID, KERNEL_TERMS, strict=True))
    found = [number for grid, number in numbers if arg is grid]
    if found:
        return found[0]
    elif arg is KERNEL_V:
        return KERNEL_COMPLEX_V
    else:
        return arg


def constant_argument(arg):
    """Return a grid kernel's argument with each grid term one number throughout.

    Args:
        arg (Any): An argument of GRID_KERNEL_CASES.

    Returns:
        Any: plain_argument's, spread to KERNEL_SQ1's shape for a grid term.
    """
    plain = plain_argument(arg)
    if isinstance(arg, np.ndarray) and not isinstance(plain, np.ndarray):
        return np.full(KERNEL_SQ1.shape, plain, np.float32)
    else:
        return plain


@pytest.mark.parametrize("backend_name", GPU_BACKENDS)
@pytest.mark.parametrize("kernel", sorted(V_GRID_KERNELS))
def test_a_complex_potential_s_grid_twin_is_the_plain_kernel(backend_name, kernel):
    """A grid twin with a complex V and constant grids steps as its plain kernel."""
    device = get_backend(backend_name)
    skip_a_broadcasting_graph(
        device.broadcasts_parameters_natively, backend_name, kernel
    )
    runs = []
    for name, of in (
        (kernel, constant_argument),
        (V_GRID_KERNELS[kernel], plain_argument),
    ):
        args = [of(a) for a in GRID_KERNEL_CASES[kernel]]
        on_device = [
            device.from_numpy(a) if isinstance(a, np.ndarray) else a
            for a in host_copies(args)
        ]
        runs.append(device.to_numpy(getattr(device.kernels, name)(*on_device)))
    np.testing.assert_allclose(
        runs[0],
        runs[1],
        rtol=KERNEL_RTOL,
        atol=KERNEL_SLOPE_ATOL if "rk4" in kernel else KERNEL_ATOL,
        err_msg=f"{backend_name}.{kernel} with a complex V is not its plain kernel",
    )


class TestNLSEConstructor:
    """Tests for NLSE constructor branches."""

    def test_window_as_tuple(self):
        """Window parameter accepts tuple for asymmetric grids."""
        win = (window, window * 1.5)
        simu = make_nlse("CPU", n=S, window=win)
        assert simu.window[0] == win[0]
        assert simu.window[1] == win[1]
        # X and Y grids should span different ranges
        assert not np.isclose(simu.X[-1] - simu.X[0], simu.Y[-1] - simu.Y[0])

    def test_window_as_list(self):
        """Window parameter accepts list."""
        win = [window, window * 2]
        simu = make_nlse("CPU", n=S, window=win)
        assert simu.window[0] == win[0]
        assert simu.window[1] == win[1]

    def test_backend_property(self):
        """Backend property returns name string."""
        simu = make_nlse("CPU", n=S)
        assert simu.backend == "CPU"

    def test_nl_length_positive(self):
        """Positive nl_length is kept, and its response keeps the total."""
        simu = make_nlse("CPU", n=S, nl_length=1e-3)
        assert simu.nl_length == 1e-3
        # R(K = 0) = 1: the smoothing redistributes the intensity only.
        assert simu._nonlocal_response()[0, 0] == 1.0


class TestNLSEPropagator:
    """Tests for propagator building and caching."""

    def test_propagator_caching(self):
        """Propagator is cached and reused."""
        simu = make_nlse("CPU", n=S)
        prop1 = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
        prop2 = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
        assert prop1 is prop2  # same object from cache

    def test_propagator_double_precision(self):
        """Double precision propagator has complex128 dtype."""
        simu = make_nlse("CPU", n=S)
        prop = as_numpy(simu, simu._build_propagator(np.complex128, DZ_TEST))
        assert prop.dtype == np.complex128

    def test_propagator_rk4(self):
        """RK4 propagator does not include delta_z exponential."""
        simu = make_nlse("CPU", n=S)
        prop = simu._dispersion_on_device(np.complex64)
        expected = -1j * 0.5 * (simu.Kxx**2 + simu.Kyy**2) / simu.k
        np.testing.assert_allclose(
            prop,
            expected.astype(np.complex64),
            rtol=PROPAGATOR_RTOL,
            err_msg="RK4 propagator is wrong",
        )


NLSE_SPLIT_STEPS = {
    "double_precision_without_V": ({}, False, Splitting.STRANG),
    "double_precision_with_V": ({}, True, Splitting.STRANG),
    "single_precision_with_V": ({}, True, Splitting.LIE),
    "nonlocal_propagation": ({"nl_length": 1e-3}, False, Splitting.LIE),
    "nonlocal_with_V": ({"nl_length": 1e-3}, True, Splitting.LIE),
    "nonlocal_double_precision": ({"nl_length": 1e-3}, False, Splitting.STRANG),
}


def nlse_split_step(backend, case, **solver_args):
    """Return one split step of the test beam on one code path, on the host.

    Args:
        backend (str): Backend name.
        case (str): A key of NLSE_SPLIT_STEPS.
        **solver_args: Constructor arguments besides the case's, by keyword.

    Returns:
        np.ndarray: The field after the step.
    """
    overrides, with_V, splitting = NLSE_SPLIT_STEPS[case]
    dtype = precision_of(case)
    simu = make_nlse(backend, n=S, **overrides, **solver_args)
    skip_without_fp64(simu._backend, dtype)
    if with_V:
        simu.V = grid_bump(simu)
    A, A_sq = simu._prepare_output_array(beam(simu).astype(dtype), normalize=True)
    simu.plans = simu._build_fft_plan(A)
    simu.propagator = simu._build_propagator(dtype, DZ_TEST)
    # out_field sends the arrays for a device backend; a step by hand must too.
    if simu._backend.is_device_backend:
        simu._send_arrays_to_gpu()
    A = simu.split_step(
        A, A_sq, simu.V, simu.propagator, simu.plans, DZ_TEST, splitting=splitting
    )
    return as_numpy(simu, A)


@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("case", sorted(NLSE_SPLIT_STEPS))
def test_nlse_split_step_matches_the_cpu(backend, case):
    """One split step on each code path matches the CPU's."""
    got = nlse_split_step(backend, case)
    assert_matches_the_cpu(got, nlse_split_step("CPU", case), f"{backend} {case}")


@pytest.mark.parametrize("case", sorted(NLSE_SPLIT_STEPS))
def test_nlse_split_step_keeps_what_the_loss_leaves(case):
    """One CPU split step on each code path leaves exp(-alpha dz) of the power."""
    simu = make_nlse("CPU", n=S, **NLSE_SPLIT_STEPS[case][0], **UNSATURATED)
    expected = power_in(simu, beam(simu), {}) * np.exp(-simu.alpha * DZ_TEST)
    got = total_power(simu, nlse_split_step("CPU", case, **UNSATURATED))
    assert got == pytest.approx(expected, rel=LOSS_RTOL), case


NLSE_RUNS = {
    "propagation_with_potential": ({}, True, {}),
    "rk4_propagation": ({}, False, {"method": Method.RK4}),
    "rk4_nonlocal": ({"nl_length": 1e-3}, False, {"method": Method.RK4}),
    "normalize_false": ({}, False, {"normalize": False}),
    "double_precision_out_field": ({}, False, {"splitting": Splitting.STRANG}),
    "double_precision_with_potential": ({}, True, {"splitting": Splitting.STRANG}),
}


def nlse_run(backend, case, **solver_args):
    """Return a run of the test beam over L on one code path, on the host.

    Args:
        backend (str): Backend name.
        case (str): A key of NLSE_RUNS.
        **solver_args: Constructor arguments besides the case's, by keyword.

    Returns:
        np.ndarray: The field out.
    """
    overrides, with_V, run = NLSE_RUNS[case]
    dtype = precision_of(case)
    simu = make_nlse(backend, n=S, **overrides, **solver_args)
    skip_without_fp64(simu._backend, dtype)
    if with_V:
        simu.V = grid_bump(simu)
    E_in = beam(simu).astype(dtype)
    return as_numpy(simu, simu.out_field(E_in, L, verbose=False, plot=False, **run))


@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("case", sorted(NLSE_RUNS))
def test_nlse_run_matches_the_cpu(backend, case):
    """A run on each code path matches the CPU's."""
    assert_matches_the_cpu(nlse_run(backend, case), nlse_run("CPU", case), backend)


@pytest.mark.parametrize("case", sorted(NLSE_RUNS))
def test_nlse_run_keeps_what_the_loss_leaves(case):
    """A CPU run on each code path ends with exp(-alpha L) of its power."""
    overrides, _, run = NLSE_RUNS[case]
    simu = make_nlse("CPU", n=S, **overrides, **UNSATURATED)
    expected = power_in(simu, beam(simu), run) * np.exp(-simu.alpha * L)
    got = total_power(simu, nlse_run("CPU", case, **UNSATURATED))
    assert got == pytest.approx(expected, rel=LOSS_RTOL), case


CNLSE_RUNS = {
    "coupled_propagation": ({}, False, {}),
    "cnlse_rk4_propagation": ({}, False, {"method": Method.RK4}),
    "cnlse_rk4_nonlocal": ({"nl_length": 1e-3}, False, {"method": Method.RK4}),
    "double_precision_without_V": ({}, False, {"splitting": Splitting.STRANG}),
    "single_precision_with_V": ({}, True, {"splitting": Splitting.LIE}),
    "double_precision_with_V": ({}, True, {"splitting": Splitting.STRANG}),
    "rabi_coupling": ({"omega": 1e3}, False, {"splitting": Splitting.LIE}),
    "nonlocal_propagation": ({"nl_length": 1e-3}, False, {}),
    "nonlocal_double_precision": (
        {"nl_length": 1e-3},
        False,
        {"splitting": Splitting.STRANG},
    ),
    "nonlocal_with_V": ({"nl_length": 1e-3}, True, {}),
}


def cnlse_run(backend, case, **solver_args):
    """Return a run of the test beam pair over L on one code path, on the host.

    Args:
        backend (str): Backend name.
        case (str): A key of CNLSE_RUNS.
        **solver_args: Constructor arguments besides the case's, by keyword.

    Returns:
        np.ndarray: Both components out.
    """
    overrides, with_V, run = CNLSE_RUNS[case]
    dtype = precision_of(case)
    simu = make_cnlse(backend, n=S, **overrides, **solver_args)
    skip_without_fp64(simu._backend, dtype)
    if with_V:
        simu.V = grid_bump(simu)
    E_in = beam_pair(simu).astype(dtype)
    return as_numpy(simu, simu.out_field(E_in, L, verbose=False, plot=False, **run))


@pytest.mark.parametrize("backend", GPU_BACKENDS)
@pytest.mark.parametrize("case", sorted(CNLSE_RUNS))
def test_cnlse_run_matches_the_cpu(backend, case):
    """A CNLSE run on each code path matches the CPU's, both components."""
    assert_matches_the_cpu(cnlse_run(backend, case), cnlse_run("CPU", case), backend)


@pytest.mark.parametrize("case", sorted(CNLSE_RUNS))
def test_cnlse_run_keeps_what_the_loss_leaves(case):
    """A CPU CNLSE run on each code path ends with exp(-alpha L) of its power."""
    overrides, _, run = CNLSE_RUNS[case]
    simu = make_cnlse("CPU", n=S, **overrides, **UNSATURATED)
    expected = power_in(simu, beam_pair(simu), run) * np.exp(-simu.alpha * L)
    got = total_power(simu, cnlse_run("CPU", case, **UNSATURATED))
    assert got == pytest.approx(expected, rel=LOSS_RTOL), case


class TestNLSERK4:
    """Tests for RK4 propagation scheme."""

    def test_rk4_single_step_with_potential(self):
        """An RK4 step with a potential differs from the same step without."""
        simu = make_nlse("CPU", n=S)
        with_V = rk4_step(simu, beam(simu), grid_bump(simu))
        without_V = rk4_step(simu, beam(simu), None)
        assert np.max(np.abs(with_V - without_V)) > V_STEP_MIN * np.max(np.abs(with_V))

    def test_rk4_power_conservation(self):
        """RK4 with alpha=0 conserves the norm."""
        simu = make_nlse("CPU", n=S, alpha=0)
        E_in = np.ones((S, S), dtype=PRECISION_COMPLEX)
        E_out = simu.out_field(E_in, L, verbose=False, plot=False, method=Method.RK4)

        norm = np.sum(np.abs(E_out) ** 2 * simu.delta_X * simu.delta_Y)
        norm *= c * epsilon_0 / 2

        np.testing.assert_allclose(
            norm,
            simu.power,
            rtol=1e-4,
            err_msg="Norm not conserved with RK4 (alpha=0)",
        )

    def test_splitting_rk4_is_rejected_like_an_unknown_splitting(self):
        """RK4 is a Method, not a Splitting: it raises as any other non-member."""
        simu = make_nlse("CPU", n=S)
        E_in = beam(simu)
        with pytest.raises(TypeError, match="splitting must be a Splitting member"):
            simu.out_field(
                E_in.copy(), L, verbose=False, plot=False, splitting=Method.RK4
            )


class TestCNLSERK4:
    """Tests for CNLSE RK4 propagation scheme."""

    def test_cnlse_rk4_with_potential(self):
        """A CNLSE RK4 step with a potential differs from the same step without."""
        simu = make_cnlse("CPU", n=S)
        with_V = rk4_step(simu, beam_pair(simu), grid_bump(simu))
        without_V = rk4_step(simu, beam_pair(simu), None)
        assert np.isfinite(with_V).all(), "CNLSE RK4 with V produced NaN/Inf"
        assert np.max(np.abs(with_V - without_V)) > V_STEP_MIN * np.max(np.abs(with_V))


class TestNLSEOutField:
    """Tests for out_field code paths."""

    def test_verbose_output(self, capsys):
        """Verbose mode prints timing info."""
        simu = make_nlse("CPU", n=S)
        simu.out_field(beam(simu), L, verbose=True, plot=False)
        captured = capsys.readouterr()
        assert "Time spent to solve" in captured.out

    def test_callback_single(self):
        """Single callback is invoked during propagation."""
        call_count = [0]

        def my_callback(solver, A, z, i):
            call_count[0] += 1

        simu = make_nlse("CPU", n=S)
        simu.out_field(beam(simu), L, verbose=False, plot=False, callback=my_callback)
        assert call_count[0] > 0, "Callback was never called"

    def test_callback_list(self):
        """List of callbacks is invoked during propagation."""
        counts = [0, 0]

        def cb1(solver, A, z, i, idx):
            counts[idx] += 1

        def cb2(solver, A, z, i, idx):
            counts[idx] += 1

        simu = make_nlse("CPU", n=S)
        simu.out_field(
            beam(simu),
            L,
            verbose=False,
            plot=False,
            callback=[cb1, cb2],
            callback_args=[(0,), (1,)],
        )
        assert counts[0] > 0, "First callback was never called"
        assert counts[1] > 0, "Second callback was never called"

    def test_callback_invalid_raises(self):
        """Invalid callback type raises ValueError."""
        simu = make_nlse("CPU", n=S)
        E_in = np.ones((S, S), dtype=PRECISION_COMPLEX)

        with pytest.raises(ValueError, match="callbacks should be a callable"):
            simu.out_field(
                E_in,
                L,
                verbose=False,
                plot=False,
                callback="not_a_callable",
            )


class TestCNLSEExtended:
    """Extended CNLSE coverage tests on CPU."""

    def test_build_propagator(self):
        """CNLSE propagator has two components."""
        simu = make_cnlse("CPU", n=S)
        prop = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
        assert prop.shape == (2, S, S)
        assert np.isfinite(prop).all()

    def test_propagator_caching(self):
        """CNLSE propagator is cached."""
        simu = make_cnlse("CPU", n=S)
        prop1 = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
        prop2 = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
        assert prop1 is prop2

    def test_propagator_rk4(self):
        """CNLSE RK4 propagator."""
        simu = make_cnlse("CPU", n=S)
        prop = simu._dispersion_on_device(np.complex64)
        K2 = simu.Kxx**2 + simu.Kyy**2
        expected = -0.5j * K2 * np.array([1 / simu.k, 1 / simu.k2])[:, None, None]
        np.testing.assert_allclose(
            prop,
            expected.astype(np.complex64),
            rtol=PROPAGATOR_RTOL,
            err_msg="the CNLSE RK4 propagator is wrong",
        )

    def test_take_components_cpu(self):
        """_take_components returns views on CPU."""
        simu = make_cnlse("CPU", n=S)
        A = np.ones((2, S, S), dtype=PRECISION_COMPLEX)
        A[0] *= 2.0
        A[1] *= 3.0
        A1, A2 = simu._take_components(A)
        assert A1.shape == (S, S)
        assert A2.shape == (S, S)
        np.testing.assert_allclose(A1, 2.0)
        np.testing.assert_allclose(A2, 3.0)

    def test_cnlse_prepare_output_normalize(self):
        """CNLSE _prepare_output_array normalizes both components."""
        simu = make_cnlse("CPU", n=S)
        E_in = np.ones((2, S, S), dtype=PRECISION_COMPLEX)
        out, out_sq = simu._prepare_output_array(E_in, normalize=True)

        assert out.shape == (2, S, S)
        assert out_sq.shape == (2, S, S)
        # Check normalization for each component
        integral = (
            (out.real * out.real + out.imag * out.imag) * simu.delta_X * simu.delta_Y
        ).sum(axis=simu._last_axes)
        integral *= c * epsilon_0 / 2
        np.testing.assert_allclose(
            integral,
            [simu.power, simu.power2],
            rtol=1e-4,
            err_msg="CNLSE normalization failed",
        )

    def test_cnlse_power_conservation(self):
        """CNLSE with alpha=0 conserves total power."""
        simu = make_cnlse("CPU", n=S, alpha=0)
        E_in = np.ones((2, S, S), dtype=PRECISION_COMPLEX)
        E_out = simu.out_field(E_in, L, verbose=False, plot=False)

        norm = np.sum(
            np.abs(E_out) ** 2 * simu.delta_X * simu.delta_Y,
            axis=simu._last_axes,
        )
        norm *= c * epsilon_0 / 2
        np.testing.assert_allclose(
            norm,
            [simu.power, simu.power2],
            rtol=1e-4,
            err_msg="CNLSE norm not conserved (alpha=0)",
        )


# Solvers that take a method argument, with a field carrying only its spatial
# axes -- which is exactly the shape the whole-step fused RK4 path claims.
RK4_SOLVERS = {
    "NLSE": (NLSE, (32, 32)),
    "NLSE_1d": (NLSE_1d, (32,)),
    "CNLSE": (CNLSE, (2, 16, 16)),
    "CNLSE_1d": (CNLSE_1d, (2, 32)),
}


@pytest.mark.parametrize("backend_name", GPU_BACKENDS)
@pytest.mark.parametrize("solver_name", sorted(RK4_SOLVERS))
def test_rk4_agrees_with_the_cpu(solver_name, backend_name):
    """RK4 must integrate the same equation on every backend.

    Args:
        solver_name (str): Which solver to integrate.
        backend_name (str): Backend to compare against the CPU.
    """
    cls, shape = RK4_SOLVERS[solver_name]
    field = np.exp(-(np.linspace(-2, 2, int(np.prod(shape))) ** 2))
    field = field.reshape(shape).astype(PRECISION_COMPLEX)

    def run(backend):
        simu = make(cls, backend, n=shape[-1])
        return as_numpy(
            simu,
            simu.out_field(
                field.copy(),
                5e-4,
                verbose=False,
                plot=False,
                delta_z=5e-6,
                method=Method.RK4,
            ),
        )

    got, expected = run(backend_name), run("CPU")
    np.testing.assert_allclose(
        got,
        expected,
        rtol=1e-4,
        atol=1e-4 * float(np.max(np.abs(expected))),
        err_msg=f"{solver_name} RK4 on {backend_name} disagrees with the CPU",
    )


# Every solver that plots, which is every solver. NLSE_3d and GPE need their
# own construction -- one takes a window per axis and the other is written in
# atoms rather than watts -- so they cannot come through `make`, which is why
# they are easy to leave out of a sweep and were left out of this one.
PLOTTABLE = {
    "NLSE": (
        lambda b: make(NLSE, b, n=S),
        lambda simu: (simu.NY, simu.NX),
    ),
    "NLSE_1d": (
        lambda b: make(NLSE_1d, b, n=S),
        lambda simu: (simu.NX,),
    ),
    "CNLSE": (
        lambda b: make(CNLSE, b, n=S),
        lambda simu: (2, simu.NY, simu.NX),
    ),
    "CNLSE_1d": (
        lambda b: make(CNLSE_1d, b, n=S),
        lambda simu: (2, simu.NX),
    ),
    "NLSE_3d": (
        lambda b: NLSE_3d(
            alpha=0.0,
            energy=1e-6,
            window=np.array([4 * 2.23e-3, 8e-6]),
            n2=-1.6e-9,
            D0=1e-27,
            vg=2e8,
            V=None,
            L=L,
            NX=16,
            NY=16,
            NZ=16,
            Isat=1e5,
            backend=b,
        ),
        lambda simu: (simu.NX, simu.NY, simu.NZ),
    ),
    "GPE": (
        lambda b: GPE(
            gamma=0.0,
            N=1e6,
            window=4 * 2.23e-3,
            g=1e-3,
            V=None,
            m=1e-26,
            NX=S,
            NY=S,
            backend=b,
        ),
        lambda simu: (simu.NY, simu.NX),
    ),
}


def drawn(axes):
    """Return the data of every image, then of every line, a figure draws.

    Args:
        axes (list of matplotlib.axes.Axes): The figure's axes.

    Returns:
        list of np.ndarray: Each image's array and each line's y data.
    """
    images = [np.asarray(image.get_array()) for ax in axes for image in ax.images]
    return images + [np.asarray(line.get_ydata()) for ax in axes for line in ax.lines]


def drawn_by(simu, field):
    """Return what ``plot_field`` draws of a field, its figure closed.

    Args:
        simu (NLSE): The solver.
        field (Any): The field, on the host or on the solver's backend.

    Returns:
        list of np.ndarray: As ``drawn`` returns it.
    """
    try:
        simu.plot_field(field, L)
        return drawn(plt.gcf().axes)
    finally:
        plt.close("all")


def assert_same_drawing(got, expected):
    """Assert two drawings hold the same data, and that something was drawn."""
    assert expected, "plot_field drew nothing"
    assert len(got) == len(expected)
    for got_data, expected_data in zip(got, expected):
        np.testing.assert_array_equal(got_data, expected_data)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("solver_name", sorted(PLOTTABLE))
def test_plot_field_accepts_the_field_the_backend_holds(solver_name, backend_name):
    """plot_field draws the running field as it draws a numpy copy of it.

    Args:
        solver_name (str): Which solver to plot.
        backend_name (str): Backend to run on.
    """
    build, shape_of = PLOTTABLE[solver_name]
    simu = build(backend_name)
    field = random_field(shape_of(simu))
    held = drawn_by(simu, simu._backend.from_numpy(field))
    assert_same_drawing(held, drawn_by(simu, field))


class TestPlotField:
    """Tests for plot_field methods (uses Agg backend)."""

    def test_nlse_plot_field_3d(self):
        """NLSE plot_field with >2D array draws the first field of the batch."""
        simu = make_nlse("CPU", n=S)
        A = random_field((PLOT_BATCH, S, S))
        assert_same_drawing(drawn_by(simu, A), drawn_by(simu, A[0]))

    def test_nlse_out_field_with_plot(self):
        """out_field with plot=True draws the field it returns."""
        simu = make_nlse("CPU", n=S)
        try:
            E_out = simu.out_field(beam(simu), L, verbose=False, plot=True)
            shown = drawn(plt.gcf().axes)
        finally:
            plt.close("all")
        assert_same_drawing(shown, drawn_by(simu, E_out))


class TestPropagatorMatchesFieldDtype:
    """The propagator must carry the same dtype as the field it multiplies."""

    def test_propagator_follows_a_single_precision_field(self, backend):
        """A complex64 field must not produce a complex128 propagator."""
        simu = make_nlse(backend, n=64)
        E = np.ones((64, 64), dtype=np.complex64)
        simu.out_field(E, L, verbose=False, plot=False, splitting=Splitting.STRANG)
        prop = simu.propagator
        prop = prop if isinstance(prop, np.ndarray) else simu._backend.to_numpy(prop)
        assert np.asarray(prop).dtype == np.complex64, (
            f"{backend}: splitting=Splitting.STRANG built a "
            f"{np.asarray(prop).dtype} propagator for a complex64 field. The "
            f"kernels read it at the field's width, so it comes back NaN."
        )

    def test_precision_double_needs_no_fp64(self, backend):
        """The double-order split step must run on a device without fp64."""
        simu = make_nlse(backend, n=64)
        E = np.exp(-(simu.XX**2 + simu.YY**2) / (2.23e-3) ** 2).astype(np.complex64)
        out = simu.out_field(
            E.copy(), L, verbose=False, plot=False, splitting=Splitting.STRANG
        )
        out = out if isinstance(out, np.ndarray) else simu._backend.to_numpy(out)
        assert np.all(np.isfinite(np.asarray(out))), (
            f"{backend}: the double-order split step produced non-finite "
            f"values on a complex64 field"
        )

    def test_a_double_precision_field_gets_a_double_propagator(self, backend):
        """Real fp64: a complex128 field must get a complex128 propagator."""
        simu = make_nlse(backend, n=64)
        if not simu._backend.supports_double_precision():
            pytest.skip(f"{backend} has no fp64, so a complex128 field cannot run")
        E = np.ones((64, 64), dtype=np.complex128)
        simu.out_field(E, L, verbose=False, plot=False, splitting=Splitting.STRANG)
        prop = simu.propagator
        prop = prop if isinstance(prop, np.ndarray) else simu._backend.to_numpy(prop)
        assert np.asarray(prop).dtype == np.complex128, (
            f"{backend}: a complex128 field got a "
            f"{np.asarray(prop).dtype} propagator, losing the precision the "
            f"caller asked for"
        )
