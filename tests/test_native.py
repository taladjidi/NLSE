"""The loader of the native libraries, NLSE/_native.py."""

import importlib.metadata
import re
import sys
from pathlib import Path

import pytest
from NLSE import _native
from NLSE.kernels import moments, vortices

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The header that fixes the C ABI the CPU library exports.
CPU_HEADER = PROJECT_ROOT / "native" / "cpu" / "include" / "nlse_cpu.h"
ABI_DEFINE = r"^#define NLSE_CPU_ABI_VERSION (\d+)$"
MOMENT_DEFINE = r"^#define NLSE_CPU_MOMENT_(\w+) (\d+)"
MOMENTS_DEFINE = r"^#define NLSE_CPU_MOMENTS (\d+)$"
VORTEX_DEFINE = r"^#define NLSE_CPU_VORTEX_(\w+) (\d+)"
# An MLX no extension is built against.
OTHER_MLX = "0.0.0"


@pytest.fixture(autouse=True)
def fresh_loader():
    """Load again in every test: each sets its own environment."""
    _native.load_library.cache_clear()
    yield
    _native.load_library.cache_clear()


def header_abi_version() -> int:
    """Return the ABI version ``native/cpu/include/nlse_cpu.h`` defines."""
    found = re.findall(ABI_DEFINE, CPU_HEADER.read_text(encoding="utf-8"), re.M)
    assert len(found) == 1, f"expected one NLSE_CPU_ABI_VERSION, found {found}"
    return int(found[0])


def test_the_cpu_library_reports_the_header_s_abi_version():
    """The library loads, and the header, the build and the loader agree."""
    library = _native.load_library("cpu")
    assert library.nlse_cpu_abi_version() == header_abi_version()
    assert _native.ABI_VERSIONS["cpu"] == header_abi_version()


def test_the_header_s_moment_columns_are_the_package_s():
    """libnlse_cpu writes each moment in the column NLSE.kernels.moments reads."""
    header = CPU_HEADER.read_text(encoding="utf-8")
    columns = {name: int(i) for name, i in re.findall(MOMENT_DEFINE, header, re.M)}
    assert columns == moments.COLUMNS
    assert [int(n) for n in re.findall(MOMENTS_DEFINE, header, re.M)] == [
        moments.MOMENTS
    ]


def test_the_header_s_vortex_columns_are_the_package_s():
    """libnlse_cpu writes each vortex column where NLSE.kernels.vortices reads it."""
    header = CPU_HEADER.read_text(encoding="utf-8")
    columns = {name: int(i) for name, i in re.findall(VORTEX_DEFINE, header, re.M)}
    assert columns == {**vortices.COLUMN_INDEX, "COLUMNS": vortices.COLUMNS}


def test_the_package_s_own_library_is_found(monkeypatch):
    """Without the override, the package finds the library it was built with.

    Under ``uv sync`` the package is an editable install, whose library is in
    site-packages and not next to ``NLSE/__init__.py``.
    """
    monkeypatch.delenv(_native.LIB_DIR_ENV, raising=False)
    assert _native.load_library("cpu").nlse_cpu_abi_version() == header_abi_version()


def test_a_missing_library_says_how_to_build_it(monkeypatch, tmp_path):
    """The error names where it looked and the command that builds it."""
    monkeypatch.delenv(_native.LIB_DIR_ENV, raising=False)
    monkeypatch.setattr(_native, "search_dirs", lambda: [tmp_path])
    with pytest.raises(FileNotFoundError, match="uv sync") as error:
        _native.load_library("cpu")
    assert str(tmp_path) in str(error.value)


def test_a_missing_library_under_the_override_names_the_override(monkeypatch, tmp_path):
    """When the variable decided the search, the error points at it, not a build."""
    monkeypatch.setenv(_native.LIB_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match=_native.LIB_DIR_ENV) as error:
        _native.load_library("cpu")
    assert str(tmp_path) in str(error.value)
    assert "unset it" in str(error.value)
    assert "uv sync" not in str(error.value)


def test_a_file_that_is_not_a_library_is_refused(monkeypatch, tmp_path):
    """The system loader's error becomes an ImportError naming the file."""
    fake = tmp_path / _native.library_filename("cpu")
    fake.write_text("not a shared library\n", encoding="utf-8")
    monkeypatch.setenv(_native.LIB_DIR_ENV, str(tmp_path))
    with pytest.raises(ImportError, match="cannot be loaded") as error:
        _native.load_library("cpu")
    assert str(fake) in str(error.value)


def test_a_stale_library_is_refused(monkeypatch):
    """A build of another ABI version raises rather than being called."""
    monkeypatch.setitem(_native.ABI_VERSIONS, "cpu", header_abi_version() + 1)
    with pytest.raises(ImportError, match="stale build"):
        _native.load_library("cpu")


def test_an_unknown_library_is_refused():
    """Only the backends with a native library can be loaded."""
    with pytest.raises(ValueError, match="no native library"):
        _native.load_library("cuda")


def other_mlx(name):
    """Report OTHER_MLX as the version installed."""
    return OTHER_MLX


@pytest.mark.skipif(sys.platform != "darwin", reason="_nlse_mlx is built on macOS")
def test_an_extension_built_against_another_mlx_is_refused(monkeypatch):
    """MLX has no stable C++ ABI: the extension loads with its own MLX only."""
    pytest.importorskip("mlx.core")
    monkeypatch.setattr(importlib.metadata, "version", other_mlx)
    _native.load_mlx_extension.cache_clear()
    try:
        with pytest.raises(ImportError, match=f"and mlx {OTHER_MLX} is installed"):
            _native.load_mlx_extension()
    finally:
        _native.load_mlx_extension.cache_clear()
