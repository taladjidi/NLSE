"""Backends are shared between solvers rather than reopened per solver."""

import pytest
from helpers import AVAILABLE_BACKENDS
from NLSE import NLSE
from NLSE.backends import get_backend

N = 32
WAIST = 2.23e-3
BASE = {
    "alpha": 0.0,
    "power": 1.05,
    "window": 4 * WAIST,
    "n2": -1.6e-9,
    "V": None,
    "L": 10e-3,
    "NX": N,
    "NY": N,
    "Isat": 10e4,
}


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_get_backend_returns_the_same_instance(backend_name):
    """Repeated lookups must not build a second backend."""
    assert get_backend(backend_name) is get_backend(backend_name)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_solvers_share_one_backend(backend_name):
    """Building many solvers must not open a device connection each time."""
    solvers = [NLSE(backend=backend_name, **BASE) for _ in range(25)]
    backends = {id(solver._backend) for solver in solvers}
    assert len(backends) == 1, (
        f"{len(solvers)} solvers hold {len(backends)} distinct {backend_name} "
        f"backends; each one is a device context that is never released"
    )
