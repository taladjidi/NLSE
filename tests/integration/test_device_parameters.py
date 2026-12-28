"""A parameter given as a device array runs as the NumPy array of its values."""

import numpy as np
import pytest
from helpers import (
    ARGUMENTS,
    AVAILABLE_BACKENDS,
    RUNS,
    as_numpy,
    field_shape,
    random_field,
    ten_steps,
)
from NLSE import CNLSE, DDGPE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d, Splitting
from NLSE.callbacks import adapt_delta_z_to_error

MEMBERS = 3
# A parameter its constructor leaves unset, and the one whose value it takes here.
UNSET = {"g2": "g", "n21": "n12", "power2": "power"}
# What a run reads once, as it is set up, by solver. DDGPE's field is not normalized.
SET_UP = {
    NLSE: ("power",),
    NLSE_1d: ("power",),
    NLSE_3d: ("energy",),
    CNLSE: ("power", "power2"),
    CNLSE_1d: ("power", "power2"),
    DDGPE: ("omega_pump",),
}
# Each scheme a run may take, with the precision of its field: a complex128 one
# leaves a backend without double precision for another.
RUNS_AS = {
    "strang": ({}, np.complex64),
    "yoshida": ({"splitting": Splitting.YOSHIDA}, np.complex64),
    "rk4": ({"method": Method.RK4}, np.complex64),
    "double": ({}, np.complex128),
}
SPREAD = (0.5, 1.5)  # the members' values, over the solver's own
FEED = 0.1  # 1/ps, DDGPE's conversion into the reservoir where nothing else is lost
SEED = 0
NOISE = 0.1  # DDGPE's noise, over its vacuum amplitude

pytestmark = [
    # omega_pump spread over the members shortens DDGPE's step.
    pytest.mark.filterwarnings("ignore:delta_z=:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*backend does not support double"),
    # The advice on what each scheme is worth at each precision, and with loss.
    pytest.mark.filterwarnings("ignore:splitting=:UserWarning"),
]


def batched_parameters(cls):
    """Return the attributes of a solver that take one value per member.

    Args:
        cls (type): Solver class.

    Returns:
        list: Their names. V is left out: it is a grid per member.
    """
    names = [name for name in cls.BATCHABLE_PARAMETERS if name != "V"]
    return [*names, *SET_UP.get(cls, ())]


def spread(value, shape):
    """Return values around one, in single precision.

    Args:
        value (float): The value.
        shape (tuple of int): The shape returned.

    Returns:
        np.ndarray: The values.
    """
    factors = np.random.default_rng(SEED).uniform(*SPREAD, shape)
    return (value * factors).astype(np.float32)


def given(simu, values, on_device):
    """Return values as the array a caller holds: the backend's, or NumPy's."""
    return simu._backend.from_numpy(values) if on_device else values


def run_with(cls, backend, name, run_as, *, on_device, **changed):
    """Run a batch, one parameter an array on the host or on the device.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        name (str): The parameter's attribute.
        run_as (str): The run, one of `RUNS_AS`.
        on_device (bool): Whether the array is the backend's.
        **changed: Constructor arguments other than `ARGUMENTS`'.

    Returns:
        tuple of (np.ndarray, NLSE): The output field, and the solver.
    """
    options, dtype = RUNS_AS[run_as]
    simu = cls(**{**ARGUMENTS[cls], "backend": backend, **changed})
    grid = field_shape(simu)
    value = getattr(simu, name) or getattr(simu, UNSET[name])
    values = spread(value, (MEMBERS, *(1,) * len(grid)))
    setattr(simu, name, given(simu, values, on_device))
    out = ten_steps(simu, random_field((MEMBERS, *grid), dtype), **options)
    return as_numpy(simu, out), simu


@pytest.mark.parametrize(
    ("cls", "name", "run_as"),
    [
        pytest.param(cls, name, run_as, id=f"{cls.__name__}-{name}-{run_as}")
        for cls in ARGUMENTS
        for name in batched_parameters(cls)
        for run_as in RUNS_AS
        if (cls, run_as) != (DDGPE, "rk4")  # DDGPE has no RK4
    ],
)
def test_a_device_array_runs_as_its_host_values(backend, cls, name, run_as) -> None:
    """The run reads one value a member on the host, wherever it was given."""
    host, _ = run_with(cls, backend, name, run_as, on_device=False)
    device, simu = run_with(cls, backend, name, run_as, on_device=True)
    np.testing.assert_array_equal(device, host)
    assert isinstance(getattr(simu, name), np.ndarray)


def test_a_feed_on_the_device_is_seen_as_a_loss(backend) -> None:
    """Yoshida asks for the losses before the steps: here the reservoir's feed alone."""
    runs = [
        run_with(
            DDGPE,
            backend,
            "gamma_in",
            "yoshida",
            on_device=on_device,
            gamma=0.0,
            gamma_in=FEED,
        )[0]
        for on_device in (False, True)
    ]
    np.testing.assert_array_equal(runs[1], runs[0])


@pytest.mark.parametrize("name", ["n2", "V"])
def test_a_map_on_the_device_follows_the_run_to_another_backend(backend, name) -> None:
    """A complex128 run may leave the backend whose device holds the map."""
    fields = []
    for on_device in (False, True):
        simu = NLSE(**{**ARGUMENTS[NLSE], "backend": backend})
        grid = field_shape(simu)
        values = spread(np.max(getattr(simu, name)), grid)
        setattr(simu, name, given(simu, values, on_device))
        out = ten_steps(simu, random_field(grid, np.complex128))
        fields.append(as_numpy(simu, out))
    np.testing.assert_array_equal(fields[1], fields[0])


@pytest.mark.parametrize("other", AVAILABLE_BACKENDS)
def test_a_device_array_follows_an_assigned_backend(backend, other) -> None:
    """The arrays of the backend left behind are read before it goes."""
    fields = []
    for on_device in (False, True):
        simu = NLSE(**{**ARGUMENTS[NLSE], "backend": backend})
        grid = field_shape(simu)
        simu.n2 = given(simu, spread(simu.n2, grid), on_device)
        simu.backend = other
        fields.append(as_numpy(simu, ten_steps(simu, random_field(grid))))
    np.testing.assert_array_equal(fields[1], fields[0])


def test_a_detuning_on_the_device_keeps_double_precision(backend) -> None:
    """The pump's frequency is worked out on the host, from either array."""
    pumps = []
    for on_device in (False, True):
        simu = DDGPE(**{**ARGUMENTS[DDGPE], "backend": backend})
        values = spread(simu.detuning, MEMBERS)
        simu.detuning = given(simu, values, on_device)
        pumps.append(simu.omega_pump)
    assert pumps[1].dtype == np.float64
    np.testing.assert_array_equal(pumps[1], pumps[0])


class SetOmega:
    """A callback setting the Rabi coupling once, after the first step."""

    def __init__(self, omega):
        self.omega = omega
        self.seen = None

    def __call__(self, simu, A, z, i):
        if i == 0:
            simu.omega = self.omega
        else:
            self.seen = simu.omega


@pytest.mark.parametrize(
    "then", [(), (adapt_delta_z_to_error,)], ids=["alone", "then a trial step"]
)
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d], ids=lambda cls: cls.__name__)
def test_a_callback_may_set_omega_to_a_device_array(backend, cls, then) -> None:
    """The steps after the callback turn each pair by its own coupling."""
    fields = []
    for on_device in (False, True):
        simu = cls(**{**ARGUMENTS[cls], "backend": backend})
        grid = field_shape(simu)
        omega = np.arange(1, MEMBERS + 1).reshape(MEMBERS, *(1,) * len(grid))
        omega = (simu.omega * omega).astype(np.float32)
        set_omega = SetOmega(given(simu, omega, on_device))
        callbacks = [set_omega, *then]
        out = ten_steps(
            simu,
            random_field((MEMBERS, *grid)),
            callback=callbacks,
            callback_args=[()] * len(callbacks),
        )
        fields.append(as_numpy(simu, out))
    np.testing.assert_array_equal(fields[1], fields[0])
    # MLX steps from the device array; the others read it on the host.
    on_device = not isinstance(set_omega.seen, np.ndarray)
    assert on_device == simu._backend.broadcasts_parameters_natively


def test_an_excitation_may_set_omega_to_a_device_array(backend) -> None:
    """A drive of one's own runs before a step, which reads the new coupling."""
    z, delta_z = RUNS[DDGPE]
    fields = []
    for on_device in (False, True):
        simu = DDGPE(**{**ARGUMENTS[DDGPE], "backend": backend})
        grid = field_shape(simu)
        omega = spread(simu.omega, (MEMBERS, *(1,) * len(grid)))
        omega = given(simu, omega, on_device)
        field = random_field((MEMBERS, *grid))
        out = simu.out_field(field, z, SetOmega(omega), delta_z)
        fields.append(as_numpy(simu, out))
    np.testing.assert_array_equal(fields[1], fields[0])


class SetRate:
    """A callback setting a rate after the first step, and asking for a step."""

    def __init__(self, name, value, delta_z):
        self.name, self.value, self.delta_z = name, value, delta_z

    def __call__(self, simu, A, z, i):
        if i == 0:
            setattr(simu, self.name, self.value)
        return self.delta_z


def no_drive(simu, A, t, i):
    """Excite nothing."""


@pytest.mark.parametrize("cut", [1, 2], ids=["step kept", "step halved"])
@pytest.mark.parametrize("name", ["gamma", "gamma2", "gamma_in", "gamma_r", "g_r"])
def test_a_callback_may_set_a_rate_to_a_device_array(backend, name, cut) -> None:
    """The noise reads it at each step, the reservoir's step where its length changes."""
    z, delta_z = RUNS[DDGPE]
    fields = []
    for on_device in (False, True):
        simu = DDGPE(**{**ARGUMENTS[DDGPE], "backend": backend})
        simu.seed(SEED)
        grid = field_shape(simu)
        rates = spread(simu.gamma, (MEMBERS, *(1,) * len(grid)))
        set_rate = SetRate(name, given(simu, rates, on_device), delta_z / cut)
        out = simu.out_field(
            random_field((MEMBERS, *grid)),
            z,
            no_drive,
            delta_z,
            callback=[set_rate, DDGPE.add_noise],
            callback_args=[(), (), (NOISE,)],
            verbose=False,
        )
        fields.append(as_numpy(simu, out))
    np.testing.assert_array_equal(fields[1], fields[0])
