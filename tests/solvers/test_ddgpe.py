import itertools
from typing import Any

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, PRECISION_COMPLEX, as_numpy, assert_c_contiguous
from NLSE import CNLSE, DDGPE
from NLSE.kernels import metal_step

if DDGPE.__CUPY_AVAILABLE__:
    import cupy as cp


N = 256
T = 1
h_bar = 0.654  # (meV*ps)
omega = 5.07 / h_bar  # (meV/h_bar) linear coupling (Rabi split)
omega_exc = 1484.44 / h_bar  # (meV/h_bar) exciton energy
omega_cav = 1482.76 / h_bar  # (meV/h_bar) cavity energy
detuning = 0.17 / h_bar
k_z = 27
gamma = 0 * 0.07 / h_bar
waist = 50
window = 256
g = 1e-2 / h_bar
puiss = detuning / g

# Step used wherever a test builds a propagator or takes a step by hand.
DZ_TEST = 1e-4

# Batched noise test: a 32 x 32 grid (points), three members, a step of 1e-3 time
# units (a test setting), the seed fixed for repeatability. Tolerances are counted
# in sampling errors (NOISE_SIGMAS of them): a false failure at 5 sigma is ~6e-7.
NOISE_N = 32
NOISE_MEMBERS = 3
NOISE_DT = 1e-3
NOISE_SEED = 7
NOISE_SIGMAS = 5
NOISE_COMPONENTS = 2  # the two components of a DDGPE field
# Var(s^2) = 2 sigma^4 / n for n Gaussian draws (sample variance of a normal).
GAUSSIAN_VAR_OF_VAR = 2

# Uniform runs with no Rabi coupling and the pump at both components' energy,
# so only the interaction or the damping acts. Units of time and density.
UNIFORM_N = 16
UNIFORM_W = 2.0  # exciton and cavity energy, rad per unit time
UNIFORM_T = 1.0
# Steps of 0.04: the cavity's kernel loss u = 2 (CAVITY_GAMMA / 2) 0.04 = 0.024,
# inside the solved range (u < 0.1); float32 error grows with the step count,
# measured 1.5e-6 at 25 steps and 1.4e-5 at 100 (MLX).
UNIFORM_STEPS = 25
EXCITON_DENSITY = 1.0
CAVITY_DENSITY = 2.0
# Cross coupling, rad per unit time and density: phases of 0.5 and 1 rad.
CROSS_G = 0.5
# Damping rates, per unit time, distinct so each component's own is checked.
EXCITON_GAMMA = 0.2
CAVITY_GAMMA = 0.6
# Measured worst case 1.5e-6 (float32, CPU and MLX). Smallest effects guarded:
# the cavity damped at the exciton's rate, 49% of its density, and a cross
# phase of the wrong sign on one component, 2 in relative terms.
UNIFORM_RTOL = 1e-5
UNIFORM_PARAMS = {
    "window": UNIFORM_N,
    "gamma": 0,
    "g": 0,
    "omega": 0,
    "T": UNIFORM_T,
    "omega_exc": UNIFORM_W,
    "omega_cav": UNIFORM_W,
    "detuning": 0,
    "k_z": 1.0,
}
# Probe amplitude, field per unit time, and the step it is applied over.
PROBE = 3.0
PROBE_DT = 1e-3
# Pump amplitude of the probe-and-pump check, in the same units as PROBE.
PUMP = 5.0

# Driven steady state: a uniform pump on the cavity and no interaction, so the
# closed form of two coupled, damped, driven modes applies.
# 20 times the example's decay (0.07 meV), so that the transient, exp(-10.7)
# by DRIVEN_T, is under the tolerance in a short run.
DRIVEN_GAMMA = 20 * 0.07 / h_bar  # 1/ps
DRIVEN_T = 10.0  # ps
DRIVEN_STEPS = 1600
DRIVE = 1.0  # field per ps
# The Lie step with a drive is first order: measured 8.0e-3 at 1600 steps and
# 4.0e-3 at 3200 (CPU, CL, MLX). Smallest convention error guarded: the
# detuning's sign in the solver, measured 0.46; gamma for gamma / 2 gives 0.49.
DRIVEN_RTOL = 1.5e-2

# A batch of random two-component fields, Rabi coupled (omega, rad per unit
# time), interacting (g, per unit density) and damped: MLX steps it as the CPU
# does. Measured 5.2e-6 relative L2 on an M3 Max, float32 round-off; 10 times that.
BATCH_FIELDS = 3
BATCH_G = 0.3
BATCH_OMEGA = 2.0
BATCH_RTOL = 5e-5
# A loss per member, per unit time: OpenCL launches each member with its own.
# Measured 3.1e-6 relative L2 against the CPU on an M3 Max, within BATCH_RTOL.
MEMBER_GAMMAS = np.array([0.1, 0.2, 0.4]).reshape(BATCH_FIELDS, 1, 1, 1)
# A Rabi rate per member, rad per unit time, which also sets each member's pump
# frequency (the lower polariton's). Worst member measured 5.4e-6 relative L2
# (MLX) and 2.6e-6 (CL) against its own CPU run on an M3 Max, within BATCH_RTOL.
MEMBER_OMEGAS = BATCH_OMEGA * np.array([0.5, 1.0, 2.0])
# A drive added in MLX's native step against the callback path, relative L2.
# Measured 2.4e-6 on an M3 Max (float32 round-off); 10 times that, as BATCH_RTOL.
DRIVE_NATIVE_RTOL = 2.5e-5
# The same comparison over 301 steps: float32 accumulates, so the error grows
# with the steps (2.4e-6 at 25 steps, 1.5e-5 at 301, M3 Max). 3 times the 301-step
# measurement, as the owner set; a failure is reported, not loosened further.
LONG_STEPS = 301
LONG_DRIVE_NATIVE_RTOL = 4.5e-5

# Nonlinear steady state: a uniform pump, the exciton interacting (g, rad/ps per
# unit density). Measured 1.4e-2 at 1600 steps and 7.1e-3 (exciton), 2.2e-3
# (cavity) at 3200 (CPU, CL, MLX), within DRIVEN_RTOL. Smallest convention error
# guarded: g's sign, 1.08.
NONLINEAR_G = 1.0
NONLINEAR_DENSITY = 2.0
NONLINEAR_STEPS = 3200


def make_solver(backend="CPU", n=N, **overrides):
    """Return a DDGPE with this module's parameters.

    Args:
        backend (str): Backend name.
        n (int): Grid size, square.
        **overrides: Any constructor argument, by keyword.

    Returns:
        DDGPE: The solver.
    """
    params = {
        "gamma": gamma,
        "power": puiss,
        "window": window,
        "g": g,
        "omega": omega,
        "T": T,
        "omega_exc": omega_exc,
        "omega_cav": omega_cav,
        "detuning": detuning,
        "k_z": k_z,
        "NX": n,
        "NY": n,
        "backend": backend,
    }
    params.update(overrides)
    return DDGPE(**params)


def test_prepare_output_array(backend) -> None:
    simu = make_solver(backend)
    A = np.ones((2, N, N), dtype=PRECISION_COMPLEX)
    out, out_sq = simu._prepare_output_array(A, normalize=False)
    assert_c_contiguous(out, f"Output array is not C-contiguous. (Backend {backend})")
    assert_c_contiguous(
        out_sq, f"Output array is not C-contiguous. (Backend {backend})"
    )
    out = as_numpy(simu, out)
    assert out.shape == (
        2,
        N,
        N,
    ), f"Output array has wrong shape. (Backend {backend})"
    np.testing.assert_allclose(
        out / np.max(np.abs(out)),
        A / np.max(np.abs(A)),
        rtol=1e-4,
        atol=1e-6,
        err_msg=f"Output array does not match input array. (Backend {backend})",
    )


@pytest.mark.skipif(not DDGPE.__CUPY_AVAILABLE__, reason="CuPy not available")
def test_retrieve_arrays_from_gpu() -> None:
    omega_exc_s = 1484.44 / h_bar
    omega_cav_s = 1482.76 / h_bar
    detuning_s = 0.17 / h_bar
    k_z_s = 27
    gamma_s = 0 * 0.07 / h_bar
    omega_s = 5.07 / h_bar
    g_s = 1e-2 / h_bar
    V = 1e-4 * np.random.random((N, N)).astype(np.float32)
    simu = DDGPE(
        gamma=gamma_s,
        power=puiss,
        window=window,
        g=g_s,
        omega=omega_s,
        T=T,
        omega_exc=omega_exc_s,
        omega_cav=omega_cav_s,
        detuning=detuning_s,
        k_z=k_z_s,
        V=V,
        NX=N,
        NY=N,
        backend="CUPY",
    )
    # Build propagator while params are still scalars
    simu.propagator = simu._build_propagator(np.complex64, DZ_TEST)
    # Now broadcast params for GPU transfer test
    simu.gamma = np.repeat(gamma_s, 2)[..., np.newaxis, np.newaxis, np.newaxis]
    simu.g = np.repeat(g_s, 2)[..., np.newaxis, np.newaxis, np.newaxis]
    simu.omega = np.repeat(omega_s, 2)[..., np.newaxis, np.newaxis, np.newaxis]
    simu.omega_exc = np.repeat(omega_exc_s, 2)[..., np.newaxis, np.newaxis, np.newaxis]
    simu.omega_cav = np.repeat(omega_cav_s, 2)[..., np.newaxis, np.newaxis, np.newaxis]
    simu._send_arrays_to_gpu()
    for name in ("propagator", "V"):
        assert isinstance(getattr(simu, name), cp.ndarray), f"{name} not on the GPU"
    # Batched parameters stay on the host: the kernels take one member's
    # scalars per launch.
    for name in ("gamma", "g", "omega", "omega_cav", "omega_exc"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} left the host"
    simu._retrieve_arrays_from_gpu()
    for name in ("propagator", "gamma", "g", "omega", "omega_cav", "omega_exc"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} not back on host"


def test_build_propagator(backend) -> None:
    simu = make_solver()
    prop = as_numpy(simu, simu._build_propagator(np.complex64, DZ_TEST))
    assert np.allclose(
        prop[0],
        np.exp(
            -1j * (simu.omega_exc * (1 + 0 * simu.Kxx**2) - simu.omega_pump) * DZ_TEST
        ),
    ), f"Propagator1 is wrong. (Backend {backend})"
    # The cavity branch is dispersive, unlike the exciton one. This used to
    # assert the exciton formula for both, which only passed because the step
    # was small enough to make either of them indistinguishable from 1.
    assert np.allclose(
        prop[1],
        np.exp(
            -1j
            * (
                simu.omega_cav * np.sqrt(1 + (simu.Kxx**2 + simu.Kyy**2) / simu.k_z**2)
                - simu.omega_pump
            )
            * DZ_TEST
        ),
    ), f"Propagator2 is wrong. (Backend {backend})"


def test_take_components(backend) -> None:
    simu = make_solver(backend)
    # create a larger array to test the fancy indexing
    A = np.ones((3, 2, N, N), dtype=PRECISION_COMPLEX)
    A1, A2 = simu._take_components(A)
    assert A1.shape[-2:] == (
        N,
        N,
    ), f"A1 has wrong last dimensions. (Backend {backend})"
    assert A2.shape[-2:] == (
        N,
        N,
    ), f"A2 has wrong last dimensions. (Backend {backend})"
    assert A1.shape == A2.shape, f"A1 and A2 have different shapes. (Backend {backend})"
    assert A1.shape[0] == 3, f"A1 has wrong first dimensions. (Backend {backend})"
    assert A2.shape[0] == 3, f"A2 has wrong first dimensions. (Backend {backend})"


def callback_sample(
    simu: DDGPE,
    A: np.ndarray,
    z: float,
    i: int,
    save_every: int,
    sample1: list,
    sample2: list,
    sample3: list,
) -> None:
    if i % save_every == 0:
        # Convert CL arrays to numpy for computation
        if hasattr(A, "get"):
            A_np = A.get()
        else:
            A_np = A
        sum_exc = (A_np[..., 0, :, :].real ** 2 + A_np[..., 0, :, :].imag ** 2).sum()
        sum_cav = (A_np[..., 1, :, :].real ** 2 + A_np[..., 1, :, :].imag ** 2).sum()
        sum_tot = sum_exc + sum_cav
        sample1[i // save_every] = sum_exc
        sample2[i // save_every] = sum_cav
        sample3[i // save_every] = sum_tot


def turn_on(
    F_laser_t: np.ndarray,
    time: np.ndarray,
    t_up=10,
):
    """Turn on the pump more or less adiabatically.

    Args:
        F_laser_t (np.ndarray): self.F_pump_t as defined in class ggpe,
            cp.ones((int(self.t_max//self.dt)), dtype=cp.complex64)
        time (np.ndarray): array with the value of the time at each discretized
            step.
        t_up (int, optional): time taken to reach the maximum intensity (=F).
            Defaults to 10.
    """
    F_laser_t[time < t_up] = np.exp(
        -1 * (time[time < t_up] - t_up) ** 2 / (t_up / 2) ** 2
    )
    F_laser_t[time >= t_up] = 1


# Every backend: excluding CL as too slow once hid laser_excitation
# destroying the cavity component there.
@pytest.mark.parametrize("ddgpe_backend", AVAILABLE_BACKENDS)
def test_out_field(ddgpe_backend) -> None:
    backend = ddgpe_backend
    simu = make_solver(backend)
    dt = 0.1 / 32
    time = np.arange(0, T + dt, step=dt, dtype=np.float32)
    save_every = 1  # np.argwhere(time == 1)[0][0]
    sample1 = np.zeros(time.size // save_every, dtype=np.float32)
    sample2 = np.zeros(time.size // save_every, dtype=np.float32)
    sample3 = np.zeros(time.size // save_every, dtype=np.float32)
    E0 = np.zeros((2, simu.NY, simu.NX), dtype=np.complex64)
    F_pump = 0
    F_pump_r = F_pump * np.exp(-((simu.XX**2 + simu.YY**2) / waist**2)).astype(
        np.complex64
    )
    F_pump_t = np.zeros(time.shape, dtype=np.complex64)
    F_probe = 0
    F_probe_r = F_probe * np.exp(-((simu.XX**2 + simu.YY**2) / waist**2)).astype(
        np.complex64
    )
    F_probe_t = np.zeros(time.shape, dtype=np.complex64)
    turn_on(F_pump_t, time, t_up=20)
    callback = [callback_sample]
    if backend == "CUPY" and DDGPE.__CUPY_AVAILABLE__:
        callback_args = [
            [
                cp.asarray(F_pump_r),
                F_pump_t,
                cp.asarray(F_probe_r),
                F_probe_t,
            ],
            [save_every, sample1, sample2, sample3],
        ]
    else:
        callback_args = [
            [
                F_pump_r,
                F_pump_t,
                F_probe_r,
                F_probe_t,
            ],
            [save_every, sample1, sample2, sample3],
        ]
    simu.out_field(
        E0,
        T,
        simu.laser_excitation,
        plot=False,
        callback=callback,
        callback_args=callback_args,
        delta_z=0.1 / 32,  # need to be adjusted automatically,
    )
    # test stationarity here


def test_the_dispersion_operator_is_a_pair_of_grids(backend) -> None:
    """Both branches of the dispersion operator are grids, the flat one too."""
    simu = make_solver(backend)
    operator = as_numpy(simu, simu._dispersion_on_device(PRECISION_COMPLEX))
    assert operator.shape == (2, N, N), (
        f"the dispersion operator is {operator.shape}, not a pair of grids"
    )
    assert np.all(np.isfinite(operator.view(np.float32)))
    # The exciton branch is flat, which is why it needed broadcasting at all.
    assert np.allclose(operator[0], operator[0].flat[0])
    assert not np.allclose(operator[1], operator[1].flat[0]), (
        "the cavity branch should vary across the grid"
    )


def test_the_propagator_is_the_exponential_of_the_operator(backend) -> None:
    """The propagator is the exponential of the dispersion operator."""
    simu = make_solver(backend)
    operator = as_numpy(simu, simu._dispersion_on_device(PRECISION_COMPLEX))
    propagator = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
    assert np.allclose(propagator, np.exp(operator * DZ_TEST), atol=1e-6), (
        f"the propagator is not exp(operator * dz). (Backend {backend})"
    )


def test_add_noise_reaches_the_field(backend) -> None:
    """The noise callback must actually perturb the field on every backend.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=32, gamma=0.07 / h_bar)
    simu._current_delta_z = 1e-3
    added = {}
    for label, amplitude in (("quiet", 0.0), ("noisy", 1.0)):
        np.random.seed(99)
        field = simu._backend.from_numpy(np.zeros((2, 32, 32), dtype=PRECISION_COMPLEX))
        DDGPE.add_noise(simu, field, 0.0, 0, amplitude)
        added[label] = np.abs(np.asarray(as_numpy(simu, field))).max()

    assert added["quiet"] == 0.0, (
        f"asking for no noise perturbed the field anyway. (Backend {backend})"
    )
    assert added["noisy"] > 1e-6, (
        f"add_noise left the field unchanged on {backend}: it ran without "
        f"raising and wrote nothing, which is what an in-place add on a slice "
        f"does on a backend that quietly drops it"
    )


def check_quadrature(sample: np.ndarray, expected_var: float) -> None:
    """Check a quadrature's mean is zero and its variance is the one specified.

    Args:
        sample (np.ndarray): Every draw of one quadrature, all members pooled.
        expected_var (float): The variance add_noise specifies per draw.
    """
    count = sample.size
    mean_error = NOISE_SIGMAS * np.sqrt(expected_var / count)
    assert abs(sample.mean()) < mean_error, f"mean {sample.mean():.3e} is not zero"
    var_error = NOISE_SIGMAS * np.sqrt(GAUSSIAN_VAR_OF_VAR / count)
    ratio = sample.var() / expected_var
    assert abs(ratio - 1) < var_error, f"variance ratio {ratio:.4f} off 1"


@pytest.mark.parametrize("backend", AVAILABLE_BACKENDS)
def test_batched_members_get_independent_gaussian_noise(backend) -> None:
    """Each member of a batch draws its own noise, with the specified statistics.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=NOISE_N, gamma=0.07 / h_bar)
    simu._current_delta_z = NOISE_DT
    np.random.seed(NOISE_SEED)
    shape = (NOISE_MEMBERS, 2, NOISE_N, NOISE_N)
    batch = simu._backend.from_numpy(np.zeros(shape, dtype=PRECISION_COMPLEX))
    DDGPE.add_noise(simu, batch, 0.0, 0, 1.0)
    got = np.asarray(as_numpy(simu, batch))

    for first, second in itertools.combinations(range(NOISE_MEMBERS), 2):
        assert not np.allclose(got[first], got[second]), (
            f"members {first} and {second} drew the same noise ({backend})"
        )
    # Independent draws: the sample correlation of two independent Gaussian
    # samples of n points has deviation 1 / sqrt(n).
    samples = NOISE_N * NOISE_N
    bound = NOISE_SIGMAS / np.sqrt(samples)
    pairs = [
        ((first, 0), (second, 0))
        for first, second in itertools.combinations(range(NOISE_MEMBERS), 2)
    ] + [((member, 0), (member, 1)) for member in range(NOISE_MEMBERS)]
    for (first, first_c), (second, second_c) in pairs:
        corr = np.corrcoef(
            got[first, first_c].real.ravel(), got[second, second_c].real.ravel()
        )[0, 1]
        assert abs(corr) < bound, (
            f"({first},{first_c}) and ({second},{second_c}) correlate: "
            f"{corr:.3e}, bound {bound:.3e} ({backend})"
        )
    # add_noise's variance per quadrature: noise**2 gamma dt / (4 dX dY), noise 1.
    area = 4 * simu.delta_X * simu.delta_Y
    for component, gamma in ((0, simu.gamma), (1, simu.gamma2)):
        expected_var = gamma * NOISE_DT / area
        part = got[:, component]
        check_quadrature(part.real.ravel(), expected_var)
        check_quadrature(part.imag.ravel(), expected_var)


@pytest.mark.skipif("CL" not in AVAILABLE_BACKENDS, reason="OpenCL not installed")
def test_a_batched_noise_on_opencl_matches_the_cpu() -> None:
    """OpenCL adds each member's own draw to each component, as the CPU does."""
    shape = (NOISE_MEMBERS, NOISE_COMPONENTS, NOISE_N, NOISE_N)
    start = np.ones(shape, dtype=PRECISION_COMPLEX)
    got = {}
    for backend in ("CPU", "CL"):
        simu = make_solver(backend, n=NOISE_N, gamma=0.07 / h_bar)
        # Unequal losses, so that a swap of the components shows.
        simu.gamma2 = 2 * simu.gamma
        simu._current_delta_z = NOISE_DT
        simu._random = np.random.default_rng(NOISE_SEED).normal
        batch = simu._backend.from_numpy(start.copy())
        DDGPE.add_noise(simu, batch, 0.0, 0, 1.0)
        got[backend] = np.asarray(as_numpy(simu, batch))
    assert not np.allclose(got["CPU"], start), "the CPU added no noise"
    np.testing.assert_array_equal(got["CL"], got["CPU"])


@pytest.mark.parametrize("name", ["gamma", "g", "g12", "Isat", "omega", "V"])
def test_a_list_parameter_is_refused_under_its_own_name(name) -> None:
    """DDGPE refuses a list at construction, naming its own parameter."""
    with pytest.raises(TypeError, match=f"{name} is a list"):
        make_solver(**{name: [1.0, 1.0]})


def test_laser_excitation_of_zero_leaves_the_field_alone(backend) -> None:
    """Subtracting a pump of zero must not change anything.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=32)
    simu._current_delta_z = 1e-3
    before = np.ones((2, 32, 32), dtype=PRECISION_COMPLEX)
    field = simu._backend.from_numpy(before.copy())
    flat_r = np.zeros((32, 32), dtype=PRECISION_COMPLEX)
    flat_t = np.zeros(4, dtype=PRECISION_COMPLEX)

    DDGPE.laser_excitation(simu, field, 0.0, 0, flat_r, flat_t, flat_r, flat_t)

    after = np.asarray(as_numpy(simu, field))
    np.testing.assert_allclose(
        after,
        before,
        err_msg=(
            f"a zero pump changed the field on {backend}; the cavity "
            f"component is what an in-place subtract on a slice destroys"
        ),
    )


def test_the_total_density_decays_at_the_damping_rate(backend) -> None:
    """The total density decays at the damping rate of the analytic answer.

    Args:
        backend (str): Backend to run on.
    """
    gamma = 0.07 / h_bar
    total_time = 1e-2
    n = 32

    simu = make_solver(backend, n=n, gamma=gamma)
    simu.gamma2 = gamma
    field = np.full((2, n, n), 0.9, dtype=PRECISION_COMPLEX)
    steps = np.arange(0, total_time, 1e-3, dtype=np.float32)
    flat_r = np.zeros((n, n), dtype=PRECISION_COMPLEX)
    flat_t = np.zeros(steps.shape, dtype=PRECISION_COMPLEX)

    before = float(np.sum(np.abs(field) ** 2))
    out = simu.out_field(
        field.copy(),
        total_time,
        simu.laser_excitation,
        plot=False,
        verbose=False,
        delta_z=1e-3,
        callback=[],
        callback_args=[[flat_r, flat_t, flat_r, flat_t]],
    )
    after = float(np.sum(np.abs(np.asarray(as_numpy(simu, out))) ** 2))

    assert after / before == pytest.approx(np.exp(-gamma * total_time), rel=1e-5), (
        f"total density fell to {after / before:.8f} of its value where "
        f"{np.exp(-gamma * total_time):.8f} was due. (Backend {backend})"
    )


def uniform_run(backend, duration=UNIFORM_T, **overrides):
    """Run two uniform components for a duration and return them on the host.

    Args:
        backend (str): Backend name.
        duration (float):
            Time to run for, a whole number of UNIFORM_T / UNIFORM_STEPS steps.
        **overrides: Constructor arguments; ``gamma2`` is set after construction.

    Returns:
        np.ndarray: The exciton and cavity values at one point.
    """
    gamma2 = overrides.pop("gamma2", None)
    simu = make_solver(backend, n=UNIFORM_N, **(UNIFORM_PARAMS | overrides))
    if gamma2 is not None:
        simu.gamma2 = gamma2
    field = np.empty((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    field[0] = np.sqrt(EXCITON_DENSITY)
    field[1] = np.sqrt(CAVITY_DENSITY)
    zero_r = np.zeros((UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    steps = round(UNIFORM_STEPS * duration / UNIFORM_T)
    zero_t = np.zeros(steps, dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        field,
        duration,
        None,
        delta_z=UNIFORM_T / UNIFORM_STEPS,
        verbose=False,
        callback_args=[(zero_r, zero_t, zero_r, zero_t)],
    )
    return np.asarray(as_numpy(simu, out))[:, 0, 0]


def test_the_cross_interaction_is_mutual(backend) -> None:
    """Each component is phased by g12 times the other's density."""
    exciton, cavity = uniform_run(backend, g12=CROSS_G)
    per_density = (
        np.angle(exciton) / CAVITY_DENSITY,
        np.angle(cavity) / EXCITON_DENSITY,
    )
    assert per_density[0] == pytest.approx(per_density[1], rel=UNIFORM_RTOL), (
        f"the exciton turns by {per_density[0]:+.6f} and the cavity by "
        f"{per_density[1]:+.6f} rad per unit of the other's density over T. "
        f"(Backend {backend})"
    )
    # The documented sign: i dt psi_X = -g12 |psi_C|^2 psi_X turns it forward.
    assert per_density[0] == pytest.approx(CROSS_G * UNIFORM_T, rel=UNIFORM_RTOL)


def test_each_component_decays_at_its_own_rate(backend) -> None:
    """The exciton density falls as exp(-gamma t), the cavity's as exp(-gamma2 t)."""
    out = uniform_run(backend, gamma=EXCITON_GAMMA, gamma2=CAVITY_GAMMA)
    densities = np.abs(out) ** 2 / np.array([EXCITON_DENSITY, CAVITY_DENSITY])
    for density, rate in zip(densities, (EXCITON_GAMMA, CAVITY_GAMMA), strict=True):
        assert density == pytest.approx(np.exp(-rate * UNIFORM_T), rel=UNIFORM_RTOL), (
            f"a component damped at {rate} kept {density:.6f} of its density. "
            f"(Backend {backend})"
        )


def test_neither_component_decays_past_t(backend) -> None:
    """Past T both losses stop: a run to 2 T keeps what was left at T."""
    out = uniform_run(
        backend, duration=2 * UNIFORM_T, gamma=EXCITON_GAMMA, gamma2=CAVITY_GAMMA
    )
    densities = np.abs(out) ** 2 / np.array([EXCITON_DENSITY, CAVITY_DENSITY])
    for density, rate in zip(densities, (EXCITON_GAMMA, CAVITY_GAMMA), strict=True):
        assert density == pytest.approx(np.exp(-rate * UNIFORM_T), rel=UNIFORM_RTOL), (
            f"a component damped at {rate} until T kept {density:.6f} of its "
            f"density at 2 T. (Backend {backend})"
        )


def test_the_probe_reaches_the_cavity(backend) -> None:
    """A probe and no pump adds ``-i F dt`` to the cavity, nothing to the exciton.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=UNIFORM_N)
    simu._current_delta_z = PROBE_DT
    shape = (UNIFORM_N, UNIFORM_N)
    field = simu._backend.from_numpy(np.zeros((2, *shape), dtype=PRECISION_COMPLEX))
    zero_r = np.zeros(shape, dtype=PRECISION_COMPLEX)
    probe_r = np.full(shape, PROBE, dtype=PRECISION_COMPLEX)
    profile_t = np.ones(1, dtype=PRECISION_COMPLEX)

    DDGPE.laser_excitation(
        simu, field, 0.0, 0, zero_r, 0 * profile_t, probe_r, profile_t
    )

    after = np.asarray(as_numpy(simu, field))
    expected = np.stack([zero_r, -1j * PROBE * PROBE_DT * np.ones(shape)])
    np.testing.assert_allclose(after, expected, rtol=UNIFORM_RTOL, atol=0)


def test_a_uniform_pump_reaches_the_linear_steady_state(backend) -> None:
    """Both components settle on the fixed point of the driven linear system.

    ``i dX/dt = (d_x - i gamma / 2) X + (omega / 2) C`` and
    ``i dC/dt = (d_c - i gamma / 2) C + (omega / 2) X + F``, with ``d`` each
    component's frequency less the pump's, give
    ``C = -F / (d_c - i gamma / 2 - (omega / 2)^2 / (d_x - i gamma / 2))`` and
    ``X = -(omega / 2) C / (d_x - i gamma / 2)``.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=UNIFORM_N, gamma=DRIVEN_GAMMA, g=0, T=DRIVEN_T)
    shape = (UNIFORM_N, UNIFORM_N)
    pump_r = np.full(shape, DRIVE, dtype=PRECISION_COMPLEX)
    pump_t = np.ones(DRIVEN_STEPS, dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        np.zeros((2, *shape), dtype=PRECISION_COMPLEX),
        DRIVEN_T,
        simu.laser_excitation,
        plot=False,
        verbose=False,
        delta_z=DRIVEN_T / DRIVEN_STEPS,
        callback=[],
        callback_args=[[pump_r, pump_t, pump_r, 0 * pump_t]],
    )
    out = np.asarray(as_numpy(simu, out))

    lower_polariton = (omega_exc + omega_cav) / 2 - 0.5 * np.hypot(
        omega_exc - omega_cav, omega
    )
    pump = lower_polariton + detuning
    exciton_rate = omega_exc - pump - 0.5j * DRIVEN_GAMMA
    cavity_rate = omega_cav - pump - 0.5j * DRIVEN_GAMMA
    cavity = -DRIVE / (cavity_rate - (omega / 2) ** 2 / exciton_rate)
    exciton = -(omega / 2) * cavity / exciton_rate
    for got, want, name in zip(
        out, (exciton, cavity), ("exciton", "cavity"), strict=True
    ):
        np.testing.assert_allclose(
            got,
            want,
            rtol=DRIVEN_RTOL,
            atol=0,
            err_msg=f"the {name} is off its steady state. (Backend {backend})",
        )


@pytest.mark.skipif("MLX" not in AVAILABLE_BACKENDS, reason="MLX not available")
def test_a_batched_run_stays_on_mlx_and_matches_cpu() -> None:
    """MLX steps a batch of coupled fields itself, as the CPU does."""
    rng = np.random.default_rng(0)
    shape = (BATCH_FIELDS, 2, UNIFORM_N, UNIFORM_N)
    field = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        PRECISION_COMPLEX
    )
    zero_r = np.zeros((UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    zero_t = np.zeros(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    out = {}
    for backend in ("CPU", "MLX"):
        simu = make_solver(
            backend,
            n=UNIFORM_N,
            **(
                UNIFORM_PARAMS
                | {"g": BATCH_G, "g12": CROSS_G, "omega": BATCH_OMEGA}
                | {"gamma": EXCITON_GAMMA}
            ),
        )
        got = simu.out_field(
            field,
            UNIFORM_T,
            None,
            delta_z=UNIFORM_T / UNIFORM_STEPS,
            verbose=False,
            callback_args=[(zero_r, zero_t, zero_r, zero_t)],
        )
        assert simu._backend.name == backend, f"the batch moved off {backend}"
        out[backend] = np.asarray(as_numpy(simu, got))
    error = np.linalg.norm(out["MLX"] - out["CPU"]) / np.linalg.norm(out["CPU"])
    assert error <= BATCH_RTOL, f"MLX's batch is {error:.2e} off the CPU's"


@pytest.mark.skipif("CL" not in AVAILABLE_BACKENDS, reason="OpenCL not available")
def test_a_driven_batch_stays_on_opencl_and_matches_cpu() -> None:
    """OpenCL steps a pumped batch with a loss per member, as the CPU does."""
    rng = np.random.default_rng(0)
    shape = (BATCH_FIELDS, 2, UNIFORM_N, UNIFORM_N)
    field = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        PRECISION_COMPLEX
    )
    pump_r = np.full((UNIFORM_N, UNIFORM_N), PUMP, dtype=PRECISION_COMPLEX)
    pump_t = np.ones(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    zero_t = np.zeros(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    out = {}
    for backend in ("CPU", "CL"):
        simu = make_solver(
            backend,
            n=UNIFORM_N,
            **(
                UNIFORM_PARAMS
                | {"g": BATCH_G, "g12": CROSS_G, "omega": BATCH_OMEGA}
                | {"gamma": MEMBER_GAMMAS}
            ),
        )
        got = simu.out_field(
            field,
            UNIFORM_T,
            None,
            delta_z=UNIFORM_T / UNIFORM_STEPS,
            verbose=False,
            callback_args=[(pump_r, pump_t, pump_r, zero_t)],
        )
        assert simu._backend.name == backend, f"the batch moved off {backend}"
        out[backend] = np.asarray(as_numpy(simu, got))
    error = np.linalg.norm(out["CL"] - out["CPU"]) / np.linalg.norm(out["CPU"])
    assert error <= BATCH_RTOL, f"OpenCL's batch is {error:.2e} off the CPU's"


def run_uniform(backend: str, omega: Any, field: np.ndarray) -> np.ndarray:
    """Run an undriven, interacting field on backend; return it on the host.

    Args:
        backend (str): Backend to run on, which the run must stay on.
        omega (Any): The Rabi rate, one value or one per member.
        field (np.ndarray): The input field, one or a batch.

    Returns:
        np.ndarray: The output field.
    """
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        **(UNIFORM_PARAMS | {"g": BATCH_G, "g12": CROSS_G, "omega": omega}),
    )
    zero_r = np.zeros((UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    zero_t = np.zeros(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    got = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=UNIFORM_T / UNIFORM_STEPS,
        verbose=False,
        callback_args=[(zero_r, zero_t, zero_r, zero_t)],
    )
    assert simu._backend.name == backend, f"the run moved off {backend}"
    return np.asarray(as_numpy(simu, got))


def test_a_batched_omega_runs_each_member_at_its_own(backend) -> None:
    """Each member of an omega batch steps as its own run with that omega does."""
    rng = np.random.default_rng(0)
    shape = (2, UNIFORM_N, UNIFORM_N)
    field = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        PRECISION_COMPLEX
    )
    batch = np.stack([field] * MEMBER_OMEGAS.size)
    got = run_uniform(backend, MEMBER_OMEGAS.reshape(-1, 1, 1, 1), batch)
    for member, omega in enumerate(MEMBER_OMEGAS):
        alone = run_uniform("CPU", float(omega), field.copy())
        error = np.linalg.norm(got[member] - alone) / np.linalg.norm(alone)
        assert error <= BATCH_RTOL, f"member {member} is {error:.2e} off its own run"


def noop_callback(simu, A, z, i) -> None:
    """Do nothing: its presence keeps a run on the callback path."""


def counting_run(original, counts: list) -> Any:
    """Return a MetalStep.run that appends each run's drive steps to counts.

    Args:
        original (Callable): The MetalStep.run it wraps.
        counts (list): Receives ``params.drive * params.n_steps`` per run.

    Returns:
        Callable: The wrapped run, called as a method.
    """

    def run(self, params, buffer):
        counts.append(params.drive * params.n_steps)
        return original(self, params, buffer)

    return run


@pytest.mark.parametrize("splitting", ["lie", "strang"])
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize(
    ("steps", "rtol"),
    [(UNIFORM_STEPS, DRIVE_NATIVE_RTOL), (LONG_STEPS, LONG_DRIVE_NATIVE_RTOL)],
    ids=["25-steps", "301-steps"],
)
def test_mlx_adds_the_drive_in_its_native_step(
    monkeypatch, splitting, batched, steps, rtol
) -> None:
    """A drive-only MLX run is stepped natively with the drive, as the callback path."""
    if "MLX" not in AVAILABLE_BACKENDS or not metal_step.available():
        pytest.skip("MLX's native Metal step is not available")
    counts: list = []
    monkeypatch.setattr(
        metal_step.MetalStep,
        "run",
        counting_run(metal_step.MetalStep.run, counts),
    )
    rng = np.random.default_rng(0)
    batch_shape = (2,) if batched else ()
    shape = (*batch_shape, 2, UNIFORM_N, UNIFORM_N)
    field = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        PRECISION_COMPLEX
    )
    spatial = (rng.standard_normal((UNIFORM_N, UNIFORM_N)) + 0j).astype(
        PRECISION_COMPLEX
    )
    ramp = np.linspace(0, 1, steps).astype(PRECISION_COMPLEX)
    args = (spatial, ramp, spatial.T.copy(), ramp)
    total = UNIFORM_T * steps / UNIFORM_STEPS
    out = {}
    for route in ("native", "callback"):
        simu = make_solver(
            "MLX",
            n=UNIFORM_N,
            **(
                UNIFORM_PARAMS
                | {"g": BATCH_G, "g12": CROSS_G, "omega": BATCH_OMEGA}
                | {"gamma": EXCITON_GAMMA}
            ),
        )
        kwargs = {} if route == "native" else {"callback": noop_callback}
        extra = [] if route == "native" else [()]
        got = simu.out_field(
            field,
            total,
            None,
            delta_z=UNIFORM_T / UNIFORM_STEPS,
            splitting=splitting,
            verbose=False,
            callback_args=[args, *extra],
            **kwargs,
        )
        out[route] = np.asarray(as_numpy(simu, got))
    assert sum(counts) == steps, f"the drive ran in {sum(counts)} steps"
    error = np.linalg.norm(out["native"] - out["callback"]) / np.linalg.norm(
        out["callback"]
    )
    assert error <= rtol, f"native drive is {error:.2e} off the callback's over {steps}"


def test_a_pump_and_a_probe_both_drive_the_cavity(backend) -> None:
    """Both drive terms in one call: both add to the cavity, nothing to the exciton.

    Args:
        backend (str): Backend to run on.
    """
    simu = make_solver(backend, n=UNIFORM_N)
    simu._current_delta_z = PROBE_DT
    shape = (UNIFORM_N, UNIFORM_N)
    field = simu._backend.from_numpy(np.zeros((2, *shape), dtype=PRECISION_COMPLEX))
    pump_r = np.full(shape, PUMP, dtype=PRECISION_COMPLEX)
    probe_r = np.full(shape, PROBE, dtype=PRECISION_COMPLEX)
    profile_t = np.ones(1, dtype=PRECISION_COMPLEX)

    DDGPE.laser_excitation(simu, field, 0.0, 0, pump_r, profile_t, probe_r, profile_t)

    after = np.asarray(as_numpy(simu, field))
    expected = np.stack(
        [np.zeros(shape), -1j * (PUMP + PROBE) * PROBE_DT * np.ones(shape)]
    )
    np.testing.assert_allclose(after, expected, rtol=UNIFORM_RTOL, atol=0)


def test_an_undriven_run_is_cnlse(backend) -> None:
    """With both drives zero, DDGPE's run is CNLSE's, natively stepped where it can be."""
    rng = np.random.default_rng(0)
    shape = (2, UNIFORM_N, UNIFORM_N)
    parts = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    field = parts.astype(PRECISION_COMPLEX)
    zero_r = np.zeros(shape[1:], dtype=PRECISION_COMPLEX)
    zero_t = np.zeros(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        **(UNIFORM_PARAMS | {"g": BATCH_G, "g12": CROSS_G, "omega": BATCH_OMEGA})
        | {"gamma": EXCITON_GAMMA},
    )
    dz = UNIFORM_T / UNIFORM_STEPS
    driven = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=dz,
        verbose=False,
        callback_args=[(zero_r, zero_t, zero_r, zero_t)],
    )
    plain = CNLSE.out_field(
        simu, field, UNIFORM_T, delta_z=dz, verbose=False, normalize=False
    )
    driven, plain = (np.asarray(as_numpy(simu, x)) for x in (driven, plain))
    error = np.linalg.norm(driven - plain) / np.linalg.norm(plain)
    # Measured 0 (CPU, CL) and 2.5e-6 (MLX, native); 1.46 on MLX with _g converted.
    assert error <= BATCH_RTOL, f"{error:.2e} off CNLSE's run"


def test_a_uniform_pump_reaches_the_nonlinear_steady_state(backend) -> None:
    """The driven, damped, interacting pair settles where the closed form says.

    With d = omega - omega_pump, the exciton X = sqrt(density) gives
    C = -(2 / Omega) (d_x + g |X|^2 - i gamma / 2) X and
    F = -((d_c - i gamma / 2) C + Omega X / 2). |F|^2 is monotone in the
    density here, so this is the only steady state.
    """
    simu = make_solver(
        backend, n=UNIFORM_N, gamma=DRIVEN_GAMMA, g=NONLINEAR_G, T=DRIVEN_T
    )
    exciton = np.sqrt(NONLINEAR_DENSITY)
    exciton_rate = omega_exc - simu.omega_pump - 0.5j * DRIVEN_GAMMA
    cavity_rate = omega_cav - simu.omega_pump - 0.5j * DRIVEN_GAMMA
    cavity = -(2 / omega) * (exciton_rate + NONLINEAR_G * NONLINEAR_DENSITY) * exciton
    drive = -(cavity_rate * cavity + (omega / 2) * exciton)
    shape = (UNIFORM_N, UNIFORM_N)
    pump_r = np.full(shape, drive, dtype=PRECISION_COMPLEX)
    pump_t = np.ones(NONLINEAR_STEPS, dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        np.zeros((2, *shape), dtype=PRECISION_COMPLEX),
        DRIVEN_T,
        None,
        delta_z=DRIVEN_T / NONLINEAR_STEPS,
        verbose=False,
        callback_args=[(pump_r, pump_t, pump_r, 0 * pump_t)],
    )
    out = np.asarray(as_numpy(simu, out))
    for got, want in zip(out, (exciton, cavity), strict=True):
        np.testing.assert_allclose(got, want, rtol=DRIVEN_RTOL, atol=0)
