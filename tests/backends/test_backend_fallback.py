"""Naming a backend is a preference; naming a wrong one is a typo."""

import importlib.util
import warnings

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import NLSE
from NLSE.backends import (
    CPUBackend,
    backends_by_speed,
    fastest_backend_supporting,
    get_backend,
    list_available_backends,
)
from NLSE.utils import __CUPY_AVAILABLE__, __MLX_AVAILABLE__, __PYOPENCL_AVAILABLE__

ALL_NAMES = ("CPU", "CUPY", "CL", "MLX")
# The ranking's order, as CHANGELOG.md and docs/migration.md give it.
SPEED_ORDER = ("CUPY", "MLX", "CL", "CPU")
# Grid side, in points, of the solver below: any grid runs.
N = 64
MISSING = [n for n in ALL_NAMES if n not in list_available_backends()]
DEVICES = [n for n in list_available_backends() if n != "CPU"]
# What each device backend needs, seen from outside NLSE.backends: the package
# and, for OpenCL, a device (NLSE/utils.py), and the transform's package.
USABLE = {
    "CUPY": __CUPY_AVAILABLE__,
    "CL": __PYOPENCL_AVAILABLE__ and importlib.util.find_spec("pyvkfft") is not None,
    "MLX": __MLX_AVAILABLE__,
}


@pytest.mark.parametrize("name", USABLE)
def test_a_usable_backend_is_listed(name):
    """A backend that fails to import leaves the list, and its tests with it: none may."""
    assert (name in list_available_backends()) == USABLE[name]


@pytest.mark.skipif(not MISSING, reason="every backend is installed here")
@pytest.mark.parametrize("name", MISSING)
def test_an_uninstalled_backend_falls_back_and_says_so(name):
    """The run happens, on something that exists, and the swap is announced."""
    with pytest.warns(UserWarning, match=f"{name} backend is not installed"):
        backend = get_backend(name)
    assert backend.name in list_available_backends()


@pytest.mark.skipif(not MISSING, reason="every backend is installed here")
def test_the_fallback_is_the_fastest_available():
    """The fallback is the fastest available backend, in the ranking's order."""
    with pytest.warns(UserWarning):
        backend = get_backend(MISSING[0])
    assert backend.name == backends_by_speed()[0]


@pytest.mark.skipif(
    not MISSING or not DEVICES, reason="needs a missing backend and a device"
)
def test_the_fallback_reaches_a_device_and_not_the_host():
    """The whole point, end to end: the symptom was a run on the CPU."""
    with pytest.warns(UserWarning, match="fastest one available"):
        backend = get_backend(MISSING[0])
    assert backend.name != "CPU", (
        f"asked for {MISSING[0]} with {DEVICES} installed and got the host"
    )


def test_a_name_that_is_not_a_backend_still_raises():
    """Guessing at a typo hides the typo."""
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("CUDA")


@pytest.mark.parametrize("name", ["auto", "AUTO"])
def test_auto_is_no_longer_a_backend(name):
    """The benchmark that chose is gone: the name raises and lists the real ones."""
    with pytest.raises(ValueError, match="CPU, CUPY, CL, MLX"):
        get_backend(name)


def test_an_environment_asking_for_auto_raises_too(monkeypatch):
    """NLSE_BACKEND is a name like the argument: auto is not one."""
    monkeypatch.setenv("NLSE_BACKEND", "auto")
    with pytest.raises(ValueError, match="Unknown backend: AUTO"):
        get_backend("CPU")


@pytest.mark.skipif(not DEVICES, reason="no device backend installed here")
def test_the_environment_wins_over_the_name(monkeypatch):
    """NLSE_BACKEND replaces the name asked for, whatever its case."""
    monkeypatch.setenv("NLSE_BACKEND", "cpu")
    assert get_backend(DEVICES[0]).name == "CPU"


@pytest.mark.skipif(not MISSING, reason="every backend is installed here")
def test_an_environment_naming_a_missing_backend_falls_back_once(monkeypatch):
    """The fallback does not read NLSE_BACKEND again: one warning, no recursion."""
    monkeypatch.setenv("NLSE_BACKEND", MISSING[0])
    with pytest.warns(UserWarning, match="backend is not installed") as caught:
        backend = get_backend("CPU")
    assert backend.name == backends_by_speed()[0]
    assert len(caught) == 1


@pytest.mark.skipif(not DEVICES, reason="no device backend installed here")
def test_a_requirement_is_tried_on_the_backend_named(monkeypatch):
    """NLSE_BACKEND does not replace the backends a requirement is tried on."""
    monkeypatch.setenv("NLSE_BACKEND", "CPU")
    backend = fastest_backend_supporting(lambda backend: True)
    assert backend is not None
    assert backend.name == backends_by_speed()[0]


@pytest.mark.skipif(not MISSING, reason="every backend is installed here")
def test_a_solver_asking_for_a_missing_backend_still_propagates():
    """The end of the story is a field, not an exception."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simu = NLSE(
            alpha=0,
            power=1.05,
            window=4 * 2.23e-3,
            n2=-1e-9,
            V=None,
            L=1e-3,
            NX=64,
            NY=64,
            Isat=1e5,
            backend=MISSING[0],
        )
        field = np.ones((64, 64), dtype=np.complex64)
        out = simu.out_field(field, 1e-3, verbose=False, plot=False)
    assert np.all(np.isfinite(np.asarray(simu._backend.to_numpy(out)).view(np.float32)))


def test_the_ranking_is_the_documented_order():
    """Every available backend, in the order the docs give."""
    available = list_available_backends()
    assert backends_by_speed() == [name for name in SPEED_ORDER if name in available]


def test_a_requirement_nothing_meets_returns_nothing():
    """The caller has to be able to tell 'none' from 'the first one'."""
    assert fastest_backend_supporting(lambda backend: False) is None


class CPUWithoutDouble(CPUBackend):
    """The CPU backend, answering as MLX does that it has no float64."""

    def supports_double_precision(self) -> bool:
        """Say there is no float64 here."""
        return False


def test_a_complex128_run_leaves_a_backend_without_float64():
    """A complex128 field is not rounded to complex64: the run moves, and says so."""
    simu = NLSE(
        alpha=0,
        power=1.05,
        window=4 * 2.23e-3,
        n2=-1e-9,
        V=None,
        L=1e-3,
        NX=N,
        NY=N,
        backend="CPU",
    )
    simu._backend = CPUWithoutDouble()
    field = np.ones((N, N), dtype=np.complex128)
    with pytest.warns(UserWarning, match="does not support double precision"):
        out = simu.out_field(field, 1e-3, verbose=False, plot=False)
    assert simu._backend.supports_double_precision()
    assert as_numpy(simu, out).dtype == np.complex128
