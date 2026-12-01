"""Tests that the rates reduced on the device are the rates."""

import warnings
from unittest import mock

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make
from NLSE import CNLSE, NLSE, CNLSE_1d, Method, NLSE_1d, Splitting

N = 64
L = 1e-3
WAIST = 2.23e-3
WINDOW = 4 * WAIST
SOLVERS = [NLSE, NLSE_1d, CNLSE, CNLSE_1d]
# Index change of the potential that is -SIGNED_V on one half of the window
# and +SIGNED_V on the other: its mean over a centred beam vanishes.
SIGNED_V = 1e-3
# Its rate against its magnitude's: equal but for float32 sums (measured
# below 1e-6, CPU).
SIGNED_RTOL = 1e-5
# Short enough that a call is a handful of steps on any backend.
CALL_DISTANCE = L / 100
# Saturation intensity of every solver here, W/m^2: far above the normalized
# beam's, so the medium is Kerr unless a test batches it.
ISAT = 1e6
# Device against host rates: equal but for float32 sums.
RATES_RTOL = 1e-5
# Half the window, and the second component's amplitude against the first's.
HALF = 0.5
# Amplitude of each member of a batched field, against the first.
MEMBER_AMPLITUDES = (1.0, 0.5, 0.25)
# One parameter per entry with a value for each of three simulations: Isat
# spans the saturated to the unsaturated regime of the normalized beam.
BATCH_AXIS = (3, 1, 1)
# Isat arrays with more axes than an unbatched field: MLX broadcasts the field
# up to them, so the rates take the host path, which broadcasts both.
WIDER_ISAT = {
    "one value": np.array([1e4]).reshape(1, 1, 1),
    "three values": np.array([1e2, 1e4, 1e6]).reshape(BATCH_AXIS),
}
BATCHED = {
    "n2": {"n2": -1e-9 * np.arange(1.0, 4.0).reshape(BATCH_AXIS)},
    "Isat": {"Isat": np.array([1e2, 1e4, 1e6]).reshape(BATCH_AXIS)},
    "alpha": {"alpha": np.array([0.0, 1.0, 5.0]).reshape(BATCH_AXIS)},
}


def one_dimensional(cls):
    """Whether this solver works on a line."""
    return cls in (NLSE_1d, CNLSE_1d)


def coupled(cls):
    """Whether this solver carries two components."""
    return cls in (CNLSE, CNLSE_1d)


def grid_shape(cls):
    """Shape of one component's grid."""
    return (N,) if one_dimensional(cls) else (N, N)


def gaussian(cls):
    """Return a centred Gaussian beam on this solver's grid."""
    x = np.linspace(-WINDOW * HALF, WINDOW * HALF, N)
    if one_dimensional(cls):
        r2 = x**2
    else:
        X, Y = np.meshgrid(x, x)
        r2 = X**2 + Y**2
    return np.exp(-r2 / WAIST**2).astype(np.complex64)


def ready(solver, field):
    """Normalize the field and set the solver up for the rates."""
    prepared_field, _ = solver._prepare_output_array(field, normalize=True)
    solver._precompute_step_constants(solver.V, np.complex64)
    solver.plans = solver._build_fft_plan(prepared_field)
    return solver, prepared_field


def prepared(cls, backend, potential=None):
    """Return a solver and a normalized field, ready for the rates."""
    solver = make(cls, backend, n=N, window=WINDOW, L=L, Isat=ISAT, V=potential)
    beam = gaussian(cls)
    return ready(solver, np.stack([beam, beam * HALF]) if coupled(cls) else beam)


def batched(backend, parameter):
    """Return a solver with one parameter batched, and a field of the batch."""
    params = {"Isat": ISAT, **BATCHED[parameter]}
    solver = make(NLSE, backend, n=N, window=WINDOW, L=L, **params)
    return ready(solver, np.stack([gaussian(NLSE) * a for a in MEMBER_AMPLITUDES]))


def signed_potential(cls):
    """Return a potential of both signs, antisymmetric across the window."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    step = np.where(x < 0, -SIGNED_V, SIGNED_V).astype(np.float32)
    return np.broadcast_to(step, grid_shape(cls)).copy()


def worst_disagreement(device, host):
    """Largest relative difference between two sets of rates."""
    return max(
        abs(device[key] - host[key]) / max(abs(host[key]), 1e-30) for key in device
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("kind", ["none", "real", "complex", "signed"])
def test_the_device_rates_are_the_host_rates(backend_name, cls, kind):
    """Every rate, every solver, every kind of potential."""
    shape = grid_shape(cls)
    potential = {
        "none": None,
        "real": (np.ones(shape) * 1e-3).astype(np.float32),
        "complex": (np.ones(shape) * 1e-3 + 1j * np.ones(shape) * 1e-4).astype(
            np.complex64
        ),
        "signed": signed_potential(cls),
    }[kind]
    solver, field = prepared(cls, backend_name, potential)
    device = NLSE._energy_rates_on_device(solver, field)
    host = NLSE._energy_rates_on_host(solver, field)
    assert worst_disagreement(device, host) < RATES_RTOL, (
        f"{cls.__name__} on {backend_name} with a {kind} potential: the rates "
        f"differ between the device and host paths by "
        f"{worst_disagreement(device, host):.2e}\n  device {device}\n  host   {host}"
    )


@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_a_signed_potential_counts_by_its_magnitude(cls):
    """A potential whose mean over the beam vanishes still sets the rate."""
    signed = signed_potential(cls)
    rates = [
        solver._energy_rates(field)["potential"]
        for solver, field in (
            prepared(cls, "CPU", signed),
            prepared(cls, "CPU", np.abs(signed)),
        )
    ]
    assert rates[1] > 0, "precondition: the potential turns the phase"
    assert rates[0] == pytest.approx(rates[1], rel=SIGNED_RTOL), (
        f"{cls.__name__}: a signed potential rates {rates[0]:.3e} rad/m, its "
        f"magnitude {rates[1]:.3e}"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_device_path_leaves_the_field_alone(backend_name):
    """The device path transforms a copy and leaves the field alone."""
    solver, field = prepared(NLSE, backend_name)
    before = np.asarray(solver._backend.to_numpy(field)).copy()
    NLSE._energy_rates_on_device(solver, field)
    after = np.asarray(solver._backend.to_numpy(field))
    assert np.array_equal(before, after), "the rates transformed the live field"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("parameter", sorted(BATCHED))
def test_a_batched_parameter_rates_on_the_device_as_on_the_host(
    backend_name, parameter
):
    """A parameter with a value per simulation keeps the device path."""
    solver, field = batched(backend_name, parameter)
    assert solver._can_rate_on_device(field)
    device = solver._energy_rates(field)
    host = NLSE._energy_rates_on_host(solver, field)
    assert worst_disagreement(device, host) < RATES_RTOL, (
        f"batched {parameter} on {backend_name}: the rates differ by "
        f"{worst_disagreement(device, host):.2e}\n  device {device}\n  host   {host}"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("Isat", list(WIDER_ISAT), ids=str)
def test_an_isat_wider_than_the_field_takes_the_host_path(backend_name, Isat):
    """An Isat with more axes than the field is left to the host."""
    solver = make(NLSE, backend_name, n=N, window=WINDOW, L=L, Isat=WIDER_ISAT[Isat])
    solver, field = ready(solver, gaussian(NLSE))
    assert not solver._can_rate_on_device(field)
    rates = solver._energy_rates(field)
    assert rates == NLSE._energy_rates_on_host(solver, field)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_rates_before_the_transforms_are_planned_take_the_host_path(backend_name):
    """It uses the plan the run already has, and may be asked before there is one."""
    solver, field = prepared(NLSE, backend_name)
    solver.plans = None
    assert not solver._can_rate_on_device(field)
    rates = solver._energy_rates(field)
    assert set(rates) == {"kinetic", "potential", "interaction", "loss"}
    assert all(np.isfinite(value) for value in rates.values())


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    ("method", "splitting"),
    [
        (Method.SPLIT_STEP, Splitting.LIE),
        (Method.RK4, Splitting.LIE),
        (Method.SPLIT_STEP, Splitting.YOSHIDA),
    ],
)
@pytest.mark.parametrize("delta_z", [None, CALL_DISTANCE / 4], ids=["default", "given"])
def test_a_call_reduces_the_rates_once(backend_name, cls, method, splitting, delta_z):
    """The field does not change before the run starts, so neither do its rates.

    The default step, the method's cap and Yoshida's span all read them. Each
    used to reduce them again, and on the coupled solver every reduction
    brings the whole field back to the host.
    """
    solver, field = prepared(cls, backend_name)
    host_field = np.asarray(solver._backend.to_numpy(field))
    with (
        mock.patch.object(
            cls, "_energy_rates", autospec=True, side_effect=cls._energy_rates
        ) as rates,
        warnings.catch_warnings(),
    ):
        # Yoshida in single precision warns that it is not worth it.
        warnings.simplefilter("ignore")
        solver.out_field(
            host_field,
            CALL_DISTANCE,
            delta_z=delta_z,
            method=method,
            splitting=splitting,
            verbose=False,
        )
    assert rates.call_count == 1, (
        f"{cls.__name__} {method}/{splitting} on {backend_name} reduced the "
        f"rates {rates.call_count} times in one call"
    )
