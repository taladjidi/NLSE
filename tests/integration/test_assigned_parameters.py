"""A parameter assigned after a run counts as if the solver were built with it."""

import inspect

import numpy as np
import pytest
from helpers import (
    ARGUMENTS,
    as_numpy,
    assign_as_built,
    field_shape,
    random_field,
    relative_l2,
    ten_steps,
)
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
)

# Arguments under which each parameter moves the field of a short run by MOVES.
NONLOCAL = {"nl_length": 1e-3}
MOVING = {
    **dict.fromkeys((NLSE, NLSE_1d, NLSE_radial, CNLSE, CNLSE_1d), NONLOCAL),
    NLSE_3d: {"energy": 1e-12, "nl_length": 1e-3},
    GPE: {"gamma": 1e3, "sat": 1e13, "nl_length": 1e-5},
    DDGPE: {
        "gamma_in": 0.5,
        "gamma_r": 5.0,
        "g_r": 5.0,
        "Isat": 1.0,
        "nl_length": 10.0,
        "g12": 0.1,
    },
}
MOVES = 1e-4  # relative L2; the least is NLSE_3d's
HALF = 0.5  # the new value of a parameter, over the old
# The grid, which refuses to be assigned, and the backend, assigned in
# tests/solvers/test_backend_switch.py. A chi table is no argument: every test
# of one assigns it (tests/physics/test_chi_medium.py).
FIXED = {"NX", "NY", "NZ", "window", "backend"}
# Those no step reads.
UNREAD = {
    NLSE_3d: {"vg"},  # the frame moves with the pulse
    # Its field is not normalized, T is its run's default length, and it steps on
    # g2 and its operator where CNLSE steps on n22 and k2.
    DDGPE: {"power", "T", "n22", "k2", "power2"},
}
# Attributes with no constructor argument: their new value, where half the old
# one is no change (n21 and g2 start unset) or moves the run out of its step.
CROSS = 1e-9  # m^2/W
EXCITON = 1.0  # rad um^2/ps
DETUNED = 1.0001  # of the pump's frequency: 0.2 rad/ps, twice the linewidth
ASSIGNED = {
    "n21": lambda simu: CROSS,
    "g2": lambda simu: EXCITON,
    "V2": lambda simu: HALF * simu.V,
    "omega_pump": lambda simu: DETUNED * simu.omega_pump,
}


def parameters(cls):
    """Return the names of a solver's parameters: arguments, then attributes."""
    return [
        name
        for name in (*inspect.signature(cls).parameters, *cls._attribute_parameters)
        if name not in FIXED
    ]


def half(simu, name):
    """Return half the value of an attribute."""
    return HALF * getattr(simu, name)


def fresh_run(simu, field, method):
    """Return the field a run gives, DDGPE's reservoir starting from empty."""
    options = {"method": method}
    if isinstance(simu, DDGPE):
        simu.reservoir = None
        options = {}  # its out_field takes no method
    return np.array(as_numpy(simu, ten_steps(simu, field, **options)))


def both_ways(cls, backend, name, method):
    """Run a solver built with a new value, and one it is assigned to after a run.

    Args:
        cls (type): Solver class.
        backend (str): Backend name.
        name (str): The parameter.
        method (Method): The scheme of every run.

    Returns:
        tuple: The fields of the old value, of the new one, and of it assigned.
    """
    arguments = {**ARGUMENTS[cls], **MOVING[cls], "backend": backend}
    simu, attribute = cls(**arguments), cls._argument_attributes.get(name, name)
    field = random_field(field_shape(simu))
    before = fresh_run(simu, field, method)
    if name in cls._attribute_parameters:
        built = cls(**arguments)
        value = ASSIGNED[name](built) if name in ASSIGNED else half(built, name)
        setattr(built, name, value)
    else:
        value = HALF * arguments[name]
        built = cls(**{**arguments, name: value})
    assign_as_built(simu, attribute, value, built)
    return before, fresh_run(built, field, method), fresh_run(simu, field, method)


@pytest.mark.parametrize(
    ("cls", "name", "method"),
    [
        pytest.param(cls, name, method, id=f"{cls.__name__}-{name}-{method.name}")
        for cls in ARGUMENTS
        for name in parameters(cls)
        for method in Method
        if (cls, method) != (DDGPE, Method.RK4)
    ],
)
# A parameter scaled for its effect may shorten the step, the same both ways.
@pytest.mark.filterwarnings("ignore:delta_z=:UserWarning")
def test_a_parameter_assigned_after_a_run_is_as_built(
    backend, cls, name, method
) -> None:
    """Catches a value kept from the first run: a scalar, an array or a propagator.

    An argument added to a solver is tested here, or fails for want of a value.
    """
    before, built, assigned = both_ways(cls, backend, name, method)
    moved = relative_l2(before, built)
    if name in UNREAD.get(cls, ()):
        assert moved == 0, "a run reads it: take it out of UNREAD"
    else:
        assert moved > MOVES, "the run is too short to tell"
    np.testing.assert_array_equal(assigned, built)
