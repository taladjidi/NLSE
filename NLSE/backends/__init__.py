"""Backend implementations for NLSE solvers."""

import os
import warnings
from collections.abc import Callable

from .backend import Backend, DeviceError
from .cpu import CPUBackend, tune_cpu_step

__all__ = [
    "Backend",
    "CPUBackend",
    "DeviceError",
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
# solver would hold an OpenCL context each and run sweeps out of file descriptors.
_BACKEND_CACHE: dict[str, Backend] = {}


def _backend_builders() -> dict:
    """Return each backend name with whether it is installed, its class and a hint.

    Read from the availability flags on every call, so that a test can mark a
    backend missing by setting its flag.

    Returns:
        dict: Name to ``(installed, class or None, what to install)``.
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
    What a requirement is checked against must be the backend named.

    Args:
        name (str): Upper-case backend name.

    Returns:
        Backend: The cached instance.

    Raises:
        ValueError: If ``name`` is not an installed backend.
    """
    installed, build, _ = _backend_builders().get(name, (False, None, ""))
    if not installed:
        raise ValueError(f"The {name} backend is not installed here")
    if name not in _BACKEND_CACHE:
        _BACKEND_CACHE[name] = build()
    return _BACKEND_CACHE[name]


def get_backend(name: str) -> Backend:
    """Get backend instance by name.

    Instances are cached per backend name, so repeated calls hand back the
    same object rather than opening another device context. ``NLSE_BACKEND``
    replaces ``name`` once, here; the fallback to an installed backend does
    not read it again.

    Args:
        name (str): Backend name: "CPU", "CUPY", "CL" or "MLX".

    Returns:
        Backend: Backend instance

    Raises:
        ValueError: If backend not available

    """
    # Read per call, like the other NLSE_* variables: one set after the import
    # counts.
    forced = os.environ.get("NLSE_BACKEND", "").upper()
    name = (forced or name).upper()

    # A backend that is not installed falls back to the fastest one that is: the
    # backend is how a run goes, not what it computes. An unknown name is a typo
    # and still raises.
    builders = _backend_builders()
    if name not in builders:
        raise ValueError(
            f"Unknown backend: {name}. Choose one of {', '.join(builders)}."
        )
    installed, _, how = builders[name]
    if not installed:
        replacement = backends_by_speed()[0]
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

    Returns:
        list[str]: List of available backend names

    """
    backends = ["CPU"]
    if _CUPY_AVAILABLE:
        backends.append("CUPY")
    if _OPENCL_AVAILABLE:
        backends.append("CL")
    if _MLX_AVAILABLE:
        backends.append("MLX")
    return backends


# Fastest first, a prior (docs/optimization-log.md): a device beats the host and a
# vendor runtime beats a portable layer. A fallback takes the first one installed,
# so it must not open with CPU.
_ASSUMED_SPEED_ORDER = ("CUPY", "MLX", "CL", "CPU")


def backends_by_speed() -> list[str]:
    """Return the available backends, fastest first.

    The order is ``_ASSUMED_SPEED_ORDER``: a prior, not a measurement of this machine.

    Returns:
        list[str]: Available backend names, fastest first.
    """
    available = list_available_backends()
    return [name for name in _ASSUMED_SPEED_ORDER if name in available]


def fastest_backend_supporting(
    supports: Callable[[Backend], bool],
) -> Backend | None:
    """Return the fastest available backend that can serve a requirement.

    Args:
        supports (Callable):
            Called with each candidate backend; True if it can serve the run.

    Returns:
        Backend or None: The fastest backend that passes, or None if none does.
    """
    for name in backends_by_speed():
        try:
            candidate = _installed_backend(name)
        except Exception:  # pragma: no cover - a backend that will not build
            continue
        if supports(candidate):
            return candidate
    return None
