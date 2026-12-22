"""The Rabi coupling, under every splitting and RK4."""

import functools
import warnings

import numpy as np
import pytest
from helpers import ORDERS, spy_open_segment, stub_tuner
from NLSE import CNLSE, DDGPE, CNLSE_1d, Method, Splitting
from scipy.linalg import expm

# CNLSE: coupling in rad/m and distance in m, giving omega z / 2 = 1 rad.
OMEGA = 200.0
Z = 1e-2
WINDOW = 1e-3  # m
# DDGPE, in the units of its rates: coupling, total time, cavity and exciton
# energy W, with detuning = OMEGA_DD / 2 putting the pump at W.
OMEGA_DD = 2.0
T_DD = 1.0
W_DD = 2.0
EXACT_RATIO = float(np.tan(1.0) ** 2)  # tan(omega z / 2)**2 at omega z / 2 = 1
# Measured spread of P2 / P1 around EXACT_RATIO, float32 on MLX the widest.
RATIO_RTOL = 1e-5
# Plane-wave index along x: it sits well inside the band of either grid.
MODE_CNLSE = 6
MODE_DDGPE = 4
# The measured slope is within ORDER_TOL of each method's ORDERS entry.
ORDER_TOL = 0.1
# Step counts for the order: Yoshida reaches its asymptotic order from 16.
STEPS = {
    Splitting.LIE: (8, 16),
    Splitting.STRANG: (8, 16),
    Splitting.YOSHIDA: (16, 32),
    Method.RK4: (8, 16),
}
# The driven solver's split step is held to 1 rad of dispersion plus coupling a
# step, 9.1 rad over T_DD here, so it takes at least 10.
DDGPE_STEPS = STEPS | {Splitting.LIE: (16, 32), Splitting.STRANG: (16, 32)}
METHODS = [
    (Splitting.LIE, Method.SPLIT_STEP),
    (Splitting.STRANG, Method.SPLIT_STEP),
    (Splitting.YOSHIDA, Method.SPLIT_STEP),
    (Splitting.LIE, Method.RK4),
]
# Steps of the lower-polariton test, and its tolerance: measured worst case
# 5.4e-7 (MLX, float32). A pump frame off by omega / 4 turns the mode by
# 0.5 rad over T_DD, a change of 0.49 in each unit amplitude.
POLARITON_STEPS = 8
POLARITON_ATOL = 5e-6
# A batch of two couplings: omega z / 2 = 1 and 0.5 rad.
BATCH_OMEGAS = (OMEGA, OMEGA / 2)
# The switched coupling: a grid the fused-axis passes serve, a run's steps, those
# before the switch, and the share's tolerance: measured worst 8e-7 (float32);
# a switch taken a step late or early moves it by 0.04.
SWITCH_N = 256
SWITCH_WIDER = 10  # windows: the grid's dispersion then allows the step
SWITCH_STEPS = 20
SWITCH_AT = 10
SWITCH_ATOL = 1e-5


def coupled(cls, backend, n, omega=OMEGA, window=WINDOW):
    """Return a CNLSE-type solver with only the Rabi coupling and dispersion."""
    shape = {"NX": n} if cls is CNLSE_1d else {"NX": n, "NY": n}
    return cls(
        alpha=0,
        power=1,
        window=window,
        n2=0,
        n12=0,
        V=None,
        L=Z,
        omega=omega,
        backend=backend,
        **shape,
    )


def ddgpe(backend, detuning=OMEGA_DD / 2, n=32, window=32):
    """Return a lossless, undriven, interaction-free DDGPE.

    Args:
        backend (str): Backend name.
        detuning (float): Pump detuning from the lower polariton, in rad per unit time.
        n (int): Points per axis.
        window (float): The grid's extent, in the solver's unit of length.

    Returns:
        DDGPE: The solver.
    """
    return DDGPE(
        gamma=0,
        power=1,
        window=window,
        g=0,
        omega=OMEGA_DD,
        T=T_DD,
        omega_exc=W_DD,
        omega_cav=W_DD,
        detuning=detuning,
        k_z=1.0,
        NX=n,
        NY=n,
        backend=backend,
    )


def no_drive(simu, steps):
    """Return laser_excitation arguments that add nothing, one sample a step."""
    zero = np.zeros((simu.NY, simu.NX), np.complex64)
    return [(zero, np.zeros(steps), zero, np.zeros(steps))]


def run_coupled(simu, field, steps, splitting, method):
    """Propagate over Z and return the field on the host."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            field,
            Z,
            delta_z=Z / steps,
            splitting=splitting,
            method=method,
            verbose=False,
            normalize=False,
        )
    return np.asarray(simu._backend.to_numpy(out)).astype(np.complex128)


def run_ddgpe(simu, field, steps, splitting):
    """Propagate over T_DD and return the field on the host."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            field,
            T_DD,
            None,
            delta_z=T_DD / steps,
            splitting=splitting,
            verbose=False,
            callback_args=no_drive(simu, steps),
        )
    return np.asarray(simu._backend.to_numpy(out)).astype(np.complex128)


def ratio(field):
    """Return the power of the second component over the first's."""
    return float(np.mean(np.abs(field[1]) ** 2) / np.mean(np.abs(field[0]) ** 2))


def plane_wave(n, m):
    """Return the (n, n) Fourier mode of index (0, m), modulus one."""
    spectrum = np.zeros((n, n), complex)
    spectrum[0, m] = n * n
    return np.fft.ifft2(spectrum)


def field_dtype(simu):
    """Complex128 where the backend has it, so round-off does not hide the order."""
    return np.complex128 if simu._backend.supports_double_precision() else np.complex64


def relative_error(got, reference):
    """Relative L2 difference."""
    return float(np.linalg.norm(got - reference) / np.linalg.norm(reference))


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
@pytest.mark.parametrize("splitting, method", METHODS)
def test_power_exchange_matches_tan_squared(backend, cls, splitting, method):
    """A uniform field in component 1 ends with P2 / P1 = tan(omega z / 2)**2."""
    simu = coupled(cls, backend, 32)
    grid = (32,) if cls is CNLSE_1d else (32, 32)
    field = np.zeros((2, *grid), np.complex64)
    field[0] = 1
    out = run_coupled(simu, field, 100, splitting, method)
    assert ratio(out) == pytest.approx(EXACT_RATIO, rel=RATIO_RTOL), (
        f"{splitting}/{method} skips or misapplies the Rabi coupling"
    )


@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_ddgpe_power_exchange_matches_tan_squared(backend, splitting):
    """A uniform cavity field ends with exciton / cavity = tan(omega t / 2)**2."""
    simu = ddgpe(backend)
    field = np.zeros((2, 32, 32), np.complex64)
    field[1] = 1
    out = run_ddgpe(simu, field, 100, splitting)
    assert 1 / ratio(out) == pytest.approx(EXACT_RATIO, rel=RATIO_RTOL), (
        f"{splitting} skips or misapplies the Rabi coupling"
    )


def cnlse_reference(simu, mode):
    """Return the exact coupled plane wave after Z, component 1 lit at the start."""
    q2 = (simu.Kxx**2 + simu.Kyy**2)[0, MODE_CNLSE]
    H = np.array([[q2 / (2 * simu.k), OMEGA / 2], [OMEGA / 2, q2 / (2 * simu.k2)]])
    a1, a2 = expm(-1j * Z * H) @ np.array([1, 0])
    return np.stack([a1 * mode, a2 * mode])


@pytest.mark.parametrize("splitting, method", METHODS)
def test_coupled_order_against_closed_form(backend, splitting, method):
    """Halving the step divides the error by 2**order."""
    name = Method.RK4 if method == Method.RK4 else splitting
    errors = []
    for steps in STEPS[name]:
        simu = coupled(CNLSE, backend, 16)
        if name == Splitting.YOSHIDA and not simu._backend.supports_double_precision():
            pytest.skip("fourth-order error is under float32 round-off here")
        simu.k2 = simu.k / 2
        mode = plane_wave(16, MODE_CNLSE)
        field = np.stack([mode, 0 * mode]).astype(field_dtype(simu))
        out = run_coupled(simu, field, steps, splitting, method)
        errors.append(relative_error(out, cnlse_reference(simu, mode)))
    order = np.log2(errors[0] / errors[1])
    assert order == pytest.approx(ORDERS[name], abs=ORDER_TOL), (
        f"{name} converges at order {order:.2f}, errors {errors}"
    )


def ddgpe_reference(simu, mode):
    """Return the exact polariton plane wave after T_DD, cavity lit at the start."""
    q2 = (simu.Kxx**2 + simu.Kyy**2)[0, MODE_DDGPE]
    exciton = simu.omega_exc - simu.omega_pump
    cavity = simu.omega_cav * np.sqrt(1 + q2 / simu.k_z**2) - simu.omega_pump
    H = np.array([[exciton, OMEGA_DD / 2], [OMEGA_DD / 2, cavity]])
    a1, a2 = expm(-1j * T_DD * H) @ np.array([0, 1])
    return np.stack([a1 * mode, a2 * mode])


@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
def test_ddgpe_order_against_closed_form(backend, splitting):
    """Halving the step divides the error by 2**order, cavity dispersion on."""
    errors = []
    for steps in DDGPE_STEPS[splitting]:
        simu = ddgpe(backend)
        if (
            splitting == Splitting.YOSHIDA
            and not simu._backend.supports_double_precision()
        ):
            pytest.skip("fourth-order error is under float32 round-off here")
        mode = plane_wave(32, MODE_DDGPE)
        field = np.stack([0 * mode, mode]).astype(field_dtype(simu))
        out = run_ddgpe(simu, field, steps, splitting)
        errors.append(relative_error(out, ddgpe_reference(simu, mode)))
    order = np.log2(errors[0] / errors[1])
    assert order == pytest.approx(ORDERS[splitting], abs=ORDER_TOL), (
        f"{splitting} converges at order {order:.2f}, errors {errors}"
    )


def test_the_lower_polariton_is_at_rest_in_the_pump_frame(backend):
    """At zero detuning the pump turns at the lower polariton's frequency."""
    simu = ddgpe(backend, detuning=0.0)
    mode = plane_wave(simu.NX, 0)
    field = (np.stack([mode, -mode]) / np.sqrt(2)).astype(field_dtype(simu))
    out = run_ddgpe(simu, field.copy(), POLARITON_STEPS, Splitting.STRANG)
    np.testing.assert_allclose(out, field, rtol=0, atol=POLARITON_ATOL)


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
@pytest.mark.parametrize("splitting, method", METHODS)
def test_a_one_value_omega_exchanges_power_as_its_scalar(
    backend, cls, splitting, method
):
    """A one-value array omega ends with P2 / P1 = tan(omega z / 2)**2."""
    simu = coupled(cls, backend, 32, omega=np.array([OMEGA]))
    grid = (32,) if cls is CNLSE_1d else (32, 32)
    field = np.zeros((2, *grid), np.complex64)
    field[0] = 1
    out = run_coupled(simu, field, 100, splitting, method)
    assert ratio(out) == pytest.approx(EXACT_RATIO, rel=RATIO_RTOL)


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
@pytest.mark.parametrize("splitting, method", METHODS)
def test_each_member_of_a_batched_omega_exchanges_at_its_own_rate(
    backend, cls, splitting, method
):
    """Member m of an omega batch ends with P2 / P1 = tan(omega_m z / 2)**2."""
    grid = (32,) if cls is CNLSE_1d else (32, 32)
    omega = np.array(BATCH_OMEGAS).reshape((len(BATCH_OMEGAS), 1, *(1,) * len(grid)))
    simu = coupled(cls, backend, 32, omega=omega)
    field = np.zeros((len(BATCH_OMEGAS), 2, *grid), np.complex64)
    field[:, 0] = 1
    out = run_coupled(simu, field, 100, splitting, method)
    for member, rate in enumerate(BATCH_OMEGAS):
        exact = float(np.tan(rate * Z / 2) ** 2)
        assert ratio(out[member]) == pytest.approx(exact, rel=RATIO_RTOL), member


def set_omega(simu, A, z, i, value):
    """Give the coupling a value after SWITCH_AT steps."""
    if i == SWITCH_AT - 1:
        simu.omega = value


@pytest.mark.parametrize("turned_on", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d, DDGPE])
def test_a_coupling_set_in_a_callback_counts_from_the_next_step(
    cls, splitting, turned_on, backend, monkeypatch
):
    """The second component's share is sin(omega z_on / 2)**2, z_on coupled."""
    rate, length = (OMEGA_DD, T_DD) if cls is DDGPE else (OMEGA, Z)
    before, after = (0.0, rate) if turned_on else (rate, 0.0)
    shape = (SWITCH_N,) if cls is CNLSE_1d else (SWITCH_N, SWITCH_N)
    field = np.zeros((2, *shape), np.complex64)
    field[0] = 1
    options = {"delta_z": length / SWITCH_STEPS, "splitting": splitting}
    if cls is DDGPE:
        simu = ddgpe(backend, n=SWITCH_N, window=32 * SWITCH_WIDER)
        options |= {"laser_excitation": None, "callback": set_omega}
        options |= {"callback_args": [*no_drive(simu, SWITCH_STEPS), (after,)]}
    else:
        simu = coupled(cls, backend, SWITCH_N, window=WINDOW * SWITCH_WIDER)
        options |= {"callback": set_omega, "callback_args": (after,)}
        options |= {"normalize": False}
    simu.omega = before
    # The GPUs' tuners may give the run to the FFT library: stood for, so the
    # passes' own handling is what runs.
    gpu, taken = simu._backend, []
    passes = backend in ("CUPY", "CL") and gpu._fused_axis is not None
    if passes:
        stub_tuner(monkeypatch, backend)
        spy = functools.partialmethod(
            spy_open_segment, serve=type(gpu).open_segment, taken=taken
        )
        monkeypatch.setattr(type(gpu), "open_segment", spy)
    out = np.asarray(gpu.to_numpy(simu.out_field(field, length, **options)))
    assert not passes or (taken and all(taken)), "the passes did not step it"
    powers = np.sum(np.abs(out) ** 2, axis=tuple(range(1, out.ndim)))
    steps_on = SWITCH_STEPS - SWITCH_AT if turned_on else SWITCH_AT
    expected = np.sin(rate * length * steps_on / SWITCH_STEPS / 2) ** 2
    assert powers[1] / powers.sum() == pytest.approx(expected, abs=SWITCH_ATOL)
