"""A parameter given as a device array runs as the NumPy array of its values."""

import numpy as np
import pytest
from helpers import ARGUMENTS, as_numpy, field_shape, random_field, ten_steps
from NLSE import CNLSE, DDGPE, CNLSE_1d, Method

MEMBERS = 3
# A parameter its constructor leaves unset, and the one whose value it takes here.
UNSET = {"g2": "g", "n21": "n12"}
SEED = 0


def batched_parameters(cls):
    """Return the attributes of a solver that take one value per member.

    Args:
        cls (type): Solver class.

    Returns:
        list: Their names. V is left out: it is a grid per member.
    """
    names = [name for name in cls.BATCHABLE_PARAMETERS if name != "V"]
    return [*names, "omega_pump"] if cls is DDGPE else names


def run_with(cls, backend, name, method, *, on_device):
    """Run a batch, one parameter an array on the host or on the device.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        name (str): The parameter's attribute.
        method (Method): The scheme.
        on_device (bool): Whether the array is the backend's.

    Returns:
        np.ndarray: The output field.
    """
    simu = cls(**{**ARGUMENTS[cls], "backend": backend})
    grid = field_shape(simu)
    factors = np.random.default_rng(SEED).uniform(0.5, 1.5, MEMBERS)
    value = getattr(simu, name) or getattr(simu, UNSET[name])
    values = (value * factors).reshape(MEMBERS, *(1,) * len(grid)).astype(np.float32)
    setattr(simu, name, simu._backend.from_numpy(values) if on_device else values)
    options = {} if cls is DDGPE else {"method": method}  # DDGPE has no RK4
    return as_numpy(simu, ten_steps(simu, random_field((MEMBERS, *grid)), **options))


@pytest.mark.parametrize(
    ("cls", "name", "method"),
    [
        pytest.param(cls, name, method, id=f"{cls.__name__}-{name}-{method.name}")
        for cls in ARGUMENTS
        for name in batched_parameters(cls)
        for method in ((Method.SPLIT_STEP,) if cls is DDGPE else Method)
    ],
)
# omega_pump spread over the members shortens DDGPE's step.
@pytest.mark.filterwarnings("ignore:delta_z=:UserWarning")
def test_a_device_array_runs_as_its_host_values(backend, cls, name, method) -> None:
    """The kernels read one value a member on the host, wherever it was given."""
    host = run_with(cls, backend, name, method, on_device=False)
    device = run_with(cls, backend, name, method, on_device=True)
    np.testing.assert_array_equal(device, host)


class SetOmega:
    """A callback setting the Rabi coupling once, after the first step."""

    def __init__(self, omega):
        self.omega = omega

    def __call__(self, simu, A, z, i):
        if i == 0:
            simu.omega = self.omega


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d], ids=lambda cls: cls.__name__)
def test_a_callback_may_set_omega_to_a_device_array(backend, cls) -> None:
    """The steps after the callback turn each pair by its own coupling."""
    fields = []
    for on_device in (False, True):
        simu = cls(**{**ARGUMENTS[cls], "backend": backend})
        grid = field_shape(simu)
        omega = np.arange(1, MEMBERS + 1).reshape(MEMBERS, *(1,) * len(grid))
        omega = (simu.omega * omega).astype(np.float32)
        given = simu._backend.from_numpy(omega) if on_device else omega
        out = ten_steps(simu, random_field((MEMBERS, *grid)), callback=SetOmega(given))
        fields.append(as_numpy(simu, out))
    np.testing.assert_array_equal(fields[1], fields[0])
