"""Load the native libraries built from ``native/``, through ctypes.

Each library exports a plain C ABI and ``int nlse_<name>_abi_version(void)``,
which is checked against :data:`ABI_VERSIONS` on load, so that a library left
over from an older build is refused rather than called with the wrong
arguments.
"""

import ctypes
import functools
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import sys
import sysconfig
from pathlib import Path
from types import ModuleType

# The ABI each library must report, as #define NLSE_<NAME>_ABI_VERSION in
# native/<name>/include/nlse_<name>.h. Raised together with the header.
ABI_VERSIONS = {"cpu": 14, "metal": 18}
# The MLX primitive (native/mlx): a CPython extension CMake installs beside
# libnlse_metal, which it links through @loader_path.
MLX_EXTENSION = "_nlse_mlx"
# Searched instead of the package when set: a build of one's own.
LIB_DIR_ENV = "NLSE_NATIVE_LIB_DIR"
# Where CMake installs the libraries in the package (NLSE_LIB_INSTALL_DIR in
# native/CMakeLists.txt).
LIB_SUBDIR = "_lib"
# The package whose __path__ is searched: wheel.packages in pyproject.toml.
PACKAGE = "NLSE"
# CMake's CMAKE_SHARED_LIBRARY_SUFFIX on the two supported systems.
LIB_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
# How to build the libraries: the install pages and docs/contributing.md
# ("The native library") give the same commands.
BUILD_HINT = (
    "Build it from the source tree with `uv sync` (or `pip install .`), "
    "which needs a C++20 compiler and CMake; or build it alone with "
    "`cmake -S native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release "
    "-DPython_EXECUTABLE=.venv/bin/python && cmake --build build/native && cmake --install build/native --prefix .` "
    f"and point {LIB_DIR_ENV} at the NLSE/_lib it writes."
)


def library_filename(name: str) -> str:
    """Return the file name CMake gives the library of backend ``name``.

    Args:
        name (str): Backend, a key of :data:`ABI_VERSIONS`.

    Returns:
        str: For example ``libnlse_cpu.so`` on Linux, ``libnlse_cpu.dylib`` on macOS.
    """
    return f"libnlse_{name}{LIB_SUFFIX}"


def search_dirs() -> list[Path]:
    """Return the directories searched for a library, in order.

    Returns:
        list of Path:
            ``$NLSE_NATIVE_LIB_DIR`` alone when it is set and not empty. Otherwise
            ``_lib`` under every directory the package is imported from: an
            editable install has two, the source tree and the tree CMake
            installed into, so ``Path(__file__).parent`` alone can miss it.
    """
    override = _override_dir()
    if override:
        return [Path(override)]
    package = importlib.import_module(PACKAGE)
    return [Path(entry) / LIB_SUBDIR for entry in package.__path__]


def _override_dir() -> str:
    """Return ``$NLSE_NATIVE_LIB_DIR``, or ``""`` when it is unset or empty."""
    return os.environ.get(LIB_DIR_ENV, "")


def _missing_hint() -> str:
    """Return what to do about a library that is not where it was looked for.

    Returns:
        str: When ``$NLSE_NATIVE_LIB_DIR`` decided the search, how to fix it;
            otherwise how to build the library.
    """
    override = _override_dir()
    if override:
        return (
            f"{LIB_DIR_ENV} is set to {override!r}, the only directory searched: "
            "unset it to use the package's own library, or point it at a "
            "directory that holds the library."
        )
    return BUILD_HINT


def find_library(filename: str, dirs: list[Path]) -> Path:
    """Return the first ``dirs / filename`` that exists.

    Args:
        filename (str): File name of the library.
        dirs (list of Path): Directories to look in, in order.

    Returns:
        Path: The library found.

    Raises:
        FileNotFoundError: If no directory has it; the message says what to do (see
            :func:`_missing_hint`).
    """
    for directory in dirs:
        path = directory / filename
        if path.is_file():
            return path
    searched = ", ".join(str(directory) for directory in dirs)
    raise FileNotFoundError(
        f"NLSE's native library {filename} is not in {searched}. {_missing_hint()}"
    )


def _open_library(path: Path) -> ctypes.CDLL:
    """Load the shared library at ``path``.

    Args:
        path (Path): The library file.

    Returns:
        ctypes.CDLL: The library loaded.

    Raises:
        ImportError:
            If the system loader refuses it: not a library, another architecture,
            or a dependency missing.
    """
    try:
        return ctypes.CDLL(str(path))
    except OSError as error:
        raise ImportError(f"{path} cannot be loaded: {error}. {BUILD_HINT}") from error


def check_abi(library: ctypes.CDLL, name: str, path: Path) -> None:
    """Refuse a library whose ABI is not the one this package calls.

    Args:
        library (ctypes.CDLL): The library loaded.
        name (str): Its backend, a key of :data:`ABI_VERSIONS`.
        path (Path): Where it was loaded from, for the message.

    Raises:
        ImportError:
            If it does not export ``nlse_<name>_abi_version`` or reports another
            version than :data:`ABI_VERSIONS` holds.
    """
    symbol = f"nlse_{name}_abi_version"
    try:
        abi_version = getattr(library, symbol)
    except AttributeError:
        raise ImportError(
            f"{path} does not export {symbol}: it is not an NLSE library. {BUILD_HINT}"
        ) from None
    abi_version.argtypes = []
    abi_version.restype = ctypes.c_int
    found = abi_version()
    if found != ABI_VERSIONS[name]:
        raise ImportError(
            f"{path} has ABI version {found} and this NLSE calls version "
            f"{ABI_VERSIONS[name]}: it is a stale build, rebuild it. {BUILD_HINT}"
        )


@functools.cache
def load_library(name: str) -> ctypes.CDLL:
    """Load the native library of backend ``name``, once per process.

    Args:
        name (str): ``"cpu"`` or ``"metal"``.

    Returns:
        ctypes.CDLL: The library, its ABI version checked.

    Raises:
        ValueError: If ``name`` is not a backend with a native library.
        FileNotFoundError:
            If the library is not built (see :func:`search_dirs` for where it is
            looked for).
        ImportError: If it cannot be loaded or is a build of another ABI version.
    """
    if name not in ABI_VERSIONS:
        raise ValueError(
            f"no native library is called {name!r}; there are {sorted(ABI_VERSIONS)}"
        )
    path = find_library(library_filename(name), search_dirs())
    library = _open_library(path)
    check_abi(library, name, path)
    return library


@functools.cache
def load_mlx_extension() -> ModuleType:
    """Import the MLX primitive from the directory libnlse_metal is loaded from, once.

    It links libnlse_metal through ``@loader_path``: imported from any other
    directory, it would load a second copy, whose contexts the first's handles
    are not.

    Returns:
        ModuleType: ``_nlse_mlx``, built against the MLX installed.

    Raises:
        FileNotFoundError: If it is not beside libnlse_metal (see
            :func:`_missing_hint`).
        ImportError:
            If it cannot be loaded, or was built against another MLX than the
            one installed: MLX has no stable C++ ABI.
    """
    directory = find_library(library_filename("metal"), search_dirs()).parent
    path = directory / f"{MLX_EXTENSION}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not path.is_file():
        raise FileNotFoundError(
            f"NLSE's MLX extension {path.name} is not in {directory}. {_missing_hint()}"
        )
    else:
        load_library("metal")  # the copy the extension links, its ABI checked
    loader = importlib.machinery.ExtensionFileLoader(MLX_EXTENSION, str(path))
    spec = importlib.machinery.ModuleSpec(MLX_EXTENSION, loader, origin=str(path))
    spec.has_location = True  # module_from_spec then sets __file__ from origin
    module = importlib.util.module_from_spec(spec)
    try:
        loader.exec_module(module)
    except ImportError as error:
        raise ImportError(f"{path} cannot be loaded: {error}. {BUILD_HINT}") from error
    built, installed = module.built_against(), importlib.metadata.version("mlx")
    if built != installed:
        raise ImportError(
            f"{path} was built against mlx {built} and mlx {installed} is "
            f"installed: install mlx=={built}, or rebuild. {BUILD_HINT}"
        )
    else:
        return module
