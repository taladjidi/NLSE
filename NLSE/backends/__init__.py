"""Backend implementations for NLSE solvers."""

import os
import warnings
from collections.abc import Callable

from ..utils import say
from .backend import Backend
from .benchmark import BenchmarkResults
from .cpu import CPUBackend, tune_cpu_step

__all__ = [
    "Backend",
    "CPUBackend",
    "backends_by_speed",
    "fastest_backend_supporting",
    "get_backend",
    "list_available_backends",
    "tune_cpu_step",
]

# Conditional imports
try:
    from .cupy_backend import CUPYBackend

    __all__.append("CUPYBackend")
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False

try:
    from .opencl import OpenCLBackend

    __all__.append("OpenCLBackend")
    _OPENCL_AVAILABLE = True
except ImportError:
    _OPENCL_AVAILABLE = False

try:
    from .mlx_backend import MLXBackend

    __all__.append("MLXBackend")
    _MLX_AVAILABLE = True
except ImportError:
    _MLX_AVAILABLE = False


# One backend instance per resolved name, shared by every solver. A backend
# holds a device connection and compiled kernels, not simulation state; one per
# solver leaked an OpenCL context each and ran sweeps out of file descriptors.
_BACKEND_CACHE: dict[str, Backend] = {}


def _backend_builders() -> dict:
    """Return each backend name with whether it is installed, its class and a hint.

    Read from the availability flags on every call, so that a test can mark a
    backend missing by setting its flag.

    Returns
    -------
    dict
        Name to ``(installed, class or None, what to install)``.
    """
    builders: dict = {"CPU": (True, CPUBackend, "")}
    if _CUPY_AVAILABLE:
        builders["CUPY"] = (True, CUPYBackend, "")
    else:
        builders["CUPY"] = (False, None, "install cupy")
    if _OPENCL_AVAILABLE:
        builders["CL"] = (True, OpenCLBackend, "")
    else:
        builders["CL"] = (False, None, "install pyopencl")
    if _MLX_AVAILABLE:
        builders["MLX"] = (True, MLXBackend, "")
    else:
        builders["MLX"] = (False, None, "install mlx")
    return builders


def _installed_backend(name: str) -> Backend:
    """Return the shared instance of one installed backend, built on first use.

    Exactly the backend named: no ``NLSE_BACKEND`` override and no fallback.
    What the benchmark times and what a requirement is checked against must
    be the backend it is recorded under.

    Parameters
    ----------
    name : str
        Upper-case backend name.

    Returns
    -------
    Backend
        The cached instance.

    Raises
    ------
    ValueError
        If ``name`` is not an installed backend.
    """
    installed, build, _ = _backend_builders().get(name, (False, None, ""))
    if not installed:
        raise ValueError(f"The {name} backend is not installed here")
    if name not in _BACKEND_CACHE:
        _BACKEND_CACHE[name] = build()
    return _BACKEND_CACHE[name]


def get_backend(name: str, grid_size: tuple = (2048, 2048)) -> Backend:
    """Get backend instance by name.

    Instances are cached per backend name, so repeated calls hand back the
    same object rather than opening another device context. ``NLSE_BACKEND``
    replaces ``name`` once, here; the fallback to an installed backend does
    not read it again.

    Parameters
    ----------
    name : str
        Backend name ("CPU", "CUPY", "CL", "MLX", or "auto")
    grid_size : tuple
        Grid size for auto-benchmarking (only used if name="auto")

    Returns
    -------
    Backend
        Backend instance

    Raises
    ------
    TypeError
        If ``grid_size`` is not a tuple or list of two integers.
    ValueError
        If backend not available

    """
    from .benchmark import check_grid_size, get_fastest_backend

    check_grid_size(grid_size)
    # Read per call, like the other NLSE_* variables: one set after the import
    # counts.
    forced = os.environ.get("NLSE_BACKEND", "").upper()
    if forced and forced != "AUTO":
        name = forced

    name = name.upper()

    # Auto-select optimal backend
    if name == "AUTO":
        force = os.environ.get("NLSE_FORCE_BENCHMARK", "0") == "1"
        name = get_fastest_backend(grid_size, force_benchmark=force)
        say(f"Auto-selected FFT backend: {name}")

    # A backend that is not installed falls back to the fastest one that is: the
    # backend is how a run goes, not what it computes. An unknown name is a typo
    # and still raises.
    builders = _backend_builders()
    if name not in builders:
        raise ValueError(f"Unknown backend: {name}")
    installed, _, how = builders[name]
    if not installed:
        replacement = backends_by_speed(grid_size)[0]
        warnings.warn(
            f"The {name} backend is not installed here, so {replacement} will "
            f"be used instead — the fastest one available. {how.capitalize()} "
            f"to use {name}, or pass backend='{replacement}' to silence this.",
            stacklevel=2,
        )
        return _installed_backend(replacement)
    return _installed_backend(name)


def list_available_backends() -> list[str]:
    """List available backend names.

    Returns
    -------
    list[str]
        List of available backend names

    """
    backends = ["CPU"]
    if _CUPY_AVAILABLE:
        backends.append("CUPY")
    if _OPENCL_AVAILABLE:
        backends.append("CL")
    if _MLX_AVAILABLE:
        backends.append("MLX")
    return backends


# Fastest first, a prior for when nothing is measured (docs/optimization-log.md):
# a device beats the host and a vendor runtime beats a portable layer. It is
# what a fallback lands on, so it must not open with CPU.
_ASSUMED_SPEED_ORDER = ("CUPY", "MLX", "CL", "CPU")


def _rank_by_speed(record: BenchmarkResults | None) -> list[str]:
    """Return the available backends, fastest first by one benchmark record.

    The one ranking by speed: ``backends_by_speed`` passes it the cached
    record, ``benchmark.get_fastest_backend`` the record it trusts or has
    just measured. Timed backends come first, by time; the others follow in
    ``_ASSUMED_SPEED_ORDER``, which also breaks ties.

    Parameters
    ----------
    record : BenchmarkResults or None
        One grid's record, as ``benchmark.load_benchmark_cache`` returns
        it; None where nothing is measured.

    Returns
    -------
    list[str]
        Available backend names, fastest first where that is known.
    """
    results = {} if record is None else record["results"]
    times = {
        name: entry.get("time_ms")
        for name, entry in results.items()
        if entry.get("time_ms") is not None
    }
    return sorted(
        list_available_backends(),
        key=lambda name: (
            name not in times,
            times.get(name, 0.0),
            _ASSUMED_SPEED_ORDER.index(name),
        ),
    )


def backends_by_speed(grid_size: tuple = (2048, 2048)) -> list[str]:
    """Return the available backends, fastest first.

    Read from the benchmark cache when there is one, so asking this question is
    free in the common case. Without a cache the order is ``_ASSUMED_SPEED_ORDER``
    above, which is a prior and does not pretend to be a measurement:
    benchmarking every backend to answer a fallback would cost more than the
    fallback saves, and the cache fills the first time anything asks for
    ``backend="auto"``.

    The prior also breaks ties among backends the cache has no time for, so a
    half-filled cache cannot strand a device backend behind the host either.

    Parameters
    ----------
    grid_size : tuple
        Grid the cached measurement must have been taken at to be used.

    Returns
    -------
    list[str]
        Available backend names, fastest first where that is known.
    """
    from .benchmark import load_benchmark_cache

    return _rank_by_speed(load_benchmark_cache(grid_size))


def fastest_backend_supporting(
    supports: Callable[[Backend], bool], grid_size: tuple = (2048, 2048)
) -> Backend | None:
    """Return the fastest available backend that can serve a requirement.

    Parameters
    ----------
    supports : Callable
        Called with each candidate backend; True if it can serve the run.
    grid_size : tuple
        Grid size, used to pick the right cached ranking.

    Returns
    -------
    Backend or None
        The fastest backend that passes, or None if none does.
    """
    for name in backends_by_speed(grid_size):
        try:
            candidate = _installed_backend(name)
        except Exception:  # pragma: no cover - a backend that will not build
            continue
        if supports(candidate):
            return candidate
    return None
