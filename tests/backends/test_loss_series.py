"""Each function of the loss series against its closed form, at the end of its range.

``loss_series.h`` is built for the host and its MLX twins run on numpy arrays,
both in float64. Every bound fails when any one term of a series is dropped.
"""

import ctypes
import itertools
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from NLSE.kernels import templating

from .test_cuda_source_on_host import (
    COMPILE_FLAGS,
    COMPILER,
    CUDA_ON_HOST,
    pytestmark as needs_compiler,
)

pytestmark = needs_compiler

# |u| at the end of the series' range: the kernels' NLSE_LOSS_SOLVED_LIMIT.
REACH = 0.1
INTENSITIES = (0, 1 / 3, 1, 3, 100)  # |A|^2 / Isat
STEPS = tuple(t for t in np.linspace(-1, 1, 9) if t)  # of REACH
PAIR_STEPS = (-1, -0.35, 0.35, 1)  # of REACH

# Largest relative error. Measured (Apple clang, arm64), the same for both.
BOUNDS = {
    "loss_saturation": 1.4e-6,  # measured 1.06e-6
    "loss_root": 5.5e-7,  # measured 4.34e-7
    "mean_decay": 1.1e-6,  # measured 8.61e-7
    "half_decay": 7e-8,  # measured 5.29e-8
    "pair_saturation": 1.7e-7,  # measured 1.30e-7
}

# Number of arguments of each function.
ARITIES = {
    "loss_saturation": 2,
    "loss_root": 1,
    "mean_decay": 1,
    "half_decay": 1,
    "pair_saturation": 5,
}

DRIVER = """
extern "C" double drive_{name}({parameters}) {{ return nlse_{name}({arguments}); }}
"""


def _driver(name, arity):
    """Return the C entry point of one function of the header."""
    names = [f"x{i}" for i in range(arity)]
    return DRIVER.format(
        name=name,
        parameters=", ".join(f"double {x}" for x in names),
        arguments=", ".join(names),
    )


def _bound_function(library, name, arity):
    """Return one driver of the library as a function of numpy arrays."""
    function = getattr(library, f"drive_{name}")
    function.argtypes = [ctypes.c_double] * arity
    function.restype = ctypes.c_double
    return np.vectorize(function, otypes=[np.float64])


def _header_series(folder):
    """Build loss_series.h for the host and return its functions."""
    source = folder / "loss_series.cpp"
    header = templating.fill_types(
        templating.loss_source("CUDA"), np.dtype("complex128"), "CUDA"
    )
    drivers = "".join(_driver(name, arity) for name, arity in ARITIES.items())
    source.write_text(CUDA_ON_HOST + header + drivers)
    library = folder / "loss_series.so"
    built = subprocess.run(
        [COMPILER, *COMPILE_FLAGS, "-o", library, source],
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        pytest.fail(f"{COMPILER} did not build the loss series:\n{built.stderr}")
    else:
        loaded = ctypes.CDLL(str(library))
    return SimpleNamespace(
        **{
            name: _bound_function(loaded, name, arity)
            for name, arity in ARITIES.items()
        }
    )


def _mlx_series():
    """Return the MLX twins, which are plain arithmetic."""
    pytest.importorskip("mlx.core")
    from NLSE.kernels import mlx_kernels

    return SimpleNamespace(
        **{name: getattr(mlx_kernels, f"_{name}") for name in ARITIES}
    )


@pytest.fixture(scope="module", params=["header", "mlx"])
def series(request, tmp_path_factory):
    """Return the five functions of one source."""
    match request.param:
        case "header":
            return _header_series(tmp_path_factory.mktemp("loss_series"))
        case "mlx":
            return _mlx_series()


def _saturation_case():
    """Return the arguments of loss_saturation and its exact values."""
    y0, t = np.array(list(itertools.product(INTENSITIES, STEPS))).T
    sat = 1 / (1 + y0)
    x = REACH * sat * t
    u = y0 * x - np.log1p(-x)
    return (sat, u), x / u


def _pair_case():
    """Return the arguments of pair_saturation and its exact values."""
    grid = itertools.product(INTENSITIES, INTENSITIES, PAIR_STEPS, PAIR_STEPS)
    x1, x2, t1, t2 = np.array(list(grid)).T
    sat = 1 / (1 + x1 + x2)
    w1, w2 = REACH * sat * t1, REACH * sat * t2
    mean1, mean2 = -np.expm1(-w1) / w1, -np.expm1(-w2) / w2
    exact = 1 / (1 + x1 * mean1 + x2 * mean2)
    return (sat, x1, x2, w1 / exact, w2 / exact), exact


def _case(name):
    """Return the arguments of a function and its exact values."""
    v = REACH * np.array(STEPS)
    match name:
        case "loss_saturation":
            return _saturation_case()
        case "loss_root":
            return (v,), np.expm1(np.log1p(-v) / 2)
        case "mean_decay":
            return (v,), -np.expm1(-v) / v
        case "half_decay":
            return (v,), np.expm1(-v / 2)
        case "pair_saturation":
            return _pair_case()


@pytest.mark.parametrize("name", ARITIES)
def test_series_matches_closed_form(series, name):
    arguments, exact = _case(name)
    error = np.max(np.abs(getattr(series, name)(*arguments) / exact - 1))
    assert error <= BOUNDS[name], f"{name}: relative error {error:.3e}"


def test_series_is_exact_without_loss(series):
    y0 = np.array(INTENSITIES, dtype=np.float64)
    x1, x2 = np.array(list(itertools.product(INTENSITIES, repeat=2))).T
    sat, shared = 1 / (1 + y0), 1 / (1 + x1 + x2)
    zero, zeros = np.zeros_like(sat), np.zeros_like(shared)
    np.testing.assert_array_equal(series.loss_saturation(sat, zero), sat)
    np.testing.assert_array_equal(
        series.pair_saturation(shared, x1, x2, zeros, zeros), shared
    )
    np.testing.assert_array_equal(series.loss_root(zero), 0)
    np.testing.assert_array_equal(series.mean_decay(zero), 1)
    np.testing.assert_array_equal(series.half_decay(zero), 0)
