"""Tests that the built distribution contains what the package needs at runtime."""

import email
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

import pytest
from NLSE._native import ABI_VERSIONS, LIB_DIR_ENV, library_filename

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Kernel templates read at runtime via Path(__file__).parent / ... .read_text(encoding="utf-8").
# Every one of these must survive packaging or the matching backend dies with
# FileNotFoundError on a non-editable install.
REQUIRED_DATA_FILES = [
    "NLSE/kernels/cl_source/kernels.cl",
    "NLSE/kernels/cuda_source/fft_callbacks.cu",
    "NLSE/kernels/cuda_source/kernels.cu",
    "NLSE/kernels/cuda_source/nonlinear_step.cuh",
]

# The extras a user can install: the backends, and pint for units. The dev and
# docs tools are dependency groups (PEP 735), which stay out of the metadata.
PUBLISHED_EXTRAS = {"gpu", "mlx", "opencl", "units"}

# Where CMake installs the native libraries in the wheel (NLSE_LIB_INSTALL_DIR
# in native/CMakeLists.txt), and the libraries every platform ships.
NATIVE_LIB_DIR = "NLSE/_lib"
# The Metal step is built on macOS only (native/CMakeLists.txt).
ON_MACOS = sys.platform == "darwin"
NATIVE_LIBRARIES = ["cpu", *(["metal"] if ON_MACOS else [])]
# What a source install needs from native/: the build and the public headers,
# and on macOS all of native/metal/, which compiles VkFFT around its own step.
METAL_SOURCES = [
    f"native/metal/{name}"
    for name in (
        "CMakeLists.txt",
        "abi.cpp",
        "exports.txt",
        "include/nlse_metal.h",
        "kernels.metal",
        "kernels_source.h.in",
        "step.cpp",
        "vkfft.cmake",
        "vkfft_metal_autorelease.patch",
    )
]
REQUIRED_NATIVE_SOURCES = [
    "native/CMakeLists.txt",
    "native/cpu/CMakeLists.txt",
    "native/cpu/include/nlse_cpu.h",
    "native/cpu/include/nlse_cpu_fft.h",
    "native/cpu/fft.cpp",
    "native/cpu/fftw.cmake",
    *(METAL_SOURCES if ON_MACOS else []),
]
# The licences of the third-party code compiled into a library, installed
# beside it: FFTW's GPL from its release tarball (native/cpu/fftw.cmake),
# VkFFT's and metal-cpp's (native/metal/CMakeLists.txt).
NATIVE_LICENCES = [
    "FFTW-COPYING",
    *(["LICENSE.VkFFT", "LICENSE.metal-cpp"] if ON_MACOS else []),
]
# The libraries are loaded with ctypes, so the wheel suits any Python 3 and
# no Python ABI (wheel.py-api in pyproject.toml), but only this platform.
WHEEL_PYTHON_TAG, WHEEL_ABI_TAG = "py3", "none"


def _build_wheel_command(outdir: Path) -> list[str]:
    """Return the command that builds a wheel straight from the source tree."""
    if shutil.which("uv"):
        return [
            "uv",
            "build",
            "--wheel",
            "--no-build-isolation",
            "--out-dir",
            str(outdir),
            str(PROJECT_ROOT),
        ]
    return [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--no-build-isolation",
        "--wheel-dir",
        str(outdir),
        str(PROJECT_ROOT),
    ]


def _require_build_backend() -> None:
    """Fail, rather than skip, when the build backend is missing."""
    try:
        import scikit_build_core  # noqa: F401
    except ImportError:
        pytest.fail(
            "scikit-build-core is missing, so the packaging tests cannot build "
            "anything to inspect. It is in the dev dependency group: run "
            "`uv sync`."
        )


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory) -> Path:
    """Build a wheel from the project root and return its path."""
    _require_build_backend()

    outdir = tmp_path_factory.mktemp("wheel")
    command = _build_wheel_command(outdir)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(
            f"wheel build failed ({' '.join(command)}):\n"
            f"{result.stdout}\n{result.stderr}"
        )

    wheels = list(outdir.glob("*.whl"))
    assert len(wheels) == 1, f"expected exactly one wheel, got {wheels}"
    return wheels[0]


@pytest.fixture(scope="module")
def wheel_contents(wheel_path) -> list[str]:
    """Return the member names of the wheel built from the project root."""
    with zipfile.ZipFile(wheel_path) as zf:
        return zf.namelist()


def _run(command: list[str], what: str) -> None:
    """Run a build command from the project root, failing loudly."""
    result = subprocess.run(command, capture_output=True, text=True, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        pytest.fail(
            f"{what} failed ({' '.join(str(c) for c in command)}):\n"
            f"{result.stdout}\n{result.stderr}"
        )


def _build_sdist_and_wheel(outdir: Path) -> None:
    """Build an sdist into outdir, then a wheel from that sdist."""
    if shutil.which("uv"):
        _run(
            ["uv", "build", "--out-dir", str(outdir), str(PROJECT_ROOT)],
            "building an sdist and then a wheel from it",
        )
        return

    _run(
        [
            sys.executable,
            "-c",
            "import sys, scikit_build_core.build as b; b.build_sdist(sys.argv[1])",
            str(outdir),
        ],
        "building an sdist",
    )
    sdists = list(outdir.glob("*.tar.gz"))
    assert len(sdists) == 1, f"expected one sdist, got {sdists}"
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(outdir),
            str(sdists[0]),
        ],
        "building a wheel from the sdist",
    )


@pytest.fixture(scope="module")
def sdist_build(tmp_path_factory):
    """Build an sdist and then a wheel from it; return (sdist names, wheel names)."""
    _require_build_backend()

    outdir = tmp_path_factory.mktemp("sdist")
    _build_sdist_and_wheel(outdir)

    sdists = list(outdir.glob("*.tar.gz"))
    wheels = list(outdir.glob("*.whl"))
    assert len(sdists) == 1, f"expected one sdist, got {sdists}"
    assert len(wheels) == 1, f"expected one wheel, got {wheels}"
    with tarfile.open(sdists[0]) as tf:
        sdist_names = tf.getnames()
    with zipfile.ZipFile(wheels[0]) as zf:
        wheel_names = zf.namelist()
    return sdist_names, wheel_names


@pytest.mark.parametrize("data_file", REQUIRED_DATA_FILES)
def test_sdist_carries_the_kernel_templates(sdist_build, data_file):
    """Kernel templates must survive the sdist too, not just the wheel."""
    sdist_names, _ = sdist_build
    assert any(n.endswith(data_file) for n in sdist_names), (
        f"{data_file} is missing from the sdist, so a source install would "
        f"produce a package whose backend cannot load its kernels."
    )


@pytest.mark.parametrize("source", REQUIRED_NATIVE_SOURCES)
def test_sdist_carries_the_native_sources(sdist_build, source):
    """A source install compiles the libraries, so native/ must be in the sdist."""
    sdist_names, _ = sdist_build
    assert any(n.endswith(source) for n in sdist_names), (
        f"{source} is missing from the sdist: pip cannot build the native "
        f"library from it. Check sdist.exclude in pyproject.toml."
    )


@pytest.mark.parametrize("name", NATIVE_LIBRARIES)
def test_wheel_built_from_sdist_ships_the_native_library(sdist_build, name):
    """The sdist builds: the wheel made from it has the library CMake built."""
    _, wheel_names = sdist_build
    library = f"{NATIVE_LIB_DIR}/{library_filename(name)}"
    assert library in wheel_names, f"{library} is not in the wheel built from the sdist"


@pytest.mark.parametrize("name", NATIVE_LICENCES)
def test_wheel_built_from_sdist_ships_the_licences(sdist_build, name):
    """The licences of what the libraries compile in ship beside them."""
    _, wheel_names = sdist_build
    assert f"{NATIVE_LIB_DIR}/{name}" in wheel_names


def test_wheel_built_from_sdist_is_clean(sdist_build):
    """A wheel built via the sdist must have the same contents as a direct one."""
    _, wheel_names = sdist_build
    top_level = {
        n
        for n in wheel_names
        if n.startswith("NLSE/") and n.count("/") == 1 and n.endswith(".py")
    }
    assert top_level == {
        "NLSE/__init__.py",
        "NLSE/_native.py",
        "NLSE/utils.py",
        "NLSE/callbacks.py",
    }, f"unexpected top-level modules via the sdist path: {sorted(top_level)}"


@pytest.mark.parametrize("data_file", REQUIRED_DATA_FILES)
def test_kernel_templates_are_packaged(wheel_contents, data_file):
    """Kernel source templates must ship in the wheel."""
    assert data_file in wheel_contents, (
        f"{data_file} is missing from the wheel. The backend that loads it will "
        f"raise FileNotFoundError on a non-editable install. Check "
        f"wheel.packages under [tool.scikit-build] in pyproject.toml."
    )


def test_the_wheel_is_tagged_for_any_python_on_this_platform(wheel_path):
    """``py3-none-<platform>``: one wheel per platform, whatever the Python."""
    python_tag, abi_tag, platform_tag = wheel_path.stem.split("-")[-3:]
    assert (python_tag, abi_tag) == (WHEEL_PYTHON_TAG, WHEEL_ABI_TAG), (
        f"{wheel_path.name} is tagged {python_tag}-{abi_tag}; check "
        f"wheel.py-api under [tool.scikit-build] in pyproject.toml"
    )
    assert platform_tag.endswith(platform.machine()), (
        f"{wheel_path.name} is not tagged for this {platform.machine()} machine"
    )


@pytest.mark.parametrize("name", NATIVE_LIBRARIES)
def test_the_wheel_ships_the_native_library(wheel_contents, name):
    """CMake installs each library into the package, where the loader looks."""
    library = f"{NATIVE_LIB_DIR}/{library_filename(name)}"
    assert library in wheel_contents, (
        f"{library} is not in the wheel; check the install() destination in "
        f"native/{name}/CMakeLists.txt"
    )


@pytest.mark.parametrize("name", NATIVE_LICENCES)
def test_the_wheel_ships_the_licences(wheel_contents, name):
    """The licences of what the libraries compile in ship beside them."""
    assert f"{NATIVE_LIB_DIR}/{name}" in wheel_contents, (
        f"{name} is not in the wheel; check the install() beside its library"
    )


@pytest.mark.parametrize("licence", NATIVE_LICENCES)
def test_the_wheel_built_from_sdist_ships_the_licences(sdist_build, licence):
    _, wheel_names = sdist_build
    assert f"{NATIVE_LIB_DIR}/{licence}" in wheel_names


def test_the_wheel_s_library_loads(wheel_path, tmp_path):
    """The library the wheel ships is the one its package finds and loads.

    The wheel is unpacked ahead of this environment's site-packages and run
    from there, under ``-S``: no .pth file runs, so an editable install of the
    source tree cannot redirect the import, and the package imported is the
    wheel's.
    """
    with zipfile.ZipFile(wheel_path) as zf:
        zf.extractall(tmp_path)
    site_dirs = sorted({sysconfig.get_paths()[key] for key in ("purelib", "platlib")})
    env = {k: v for k, v in os.environ.items() if k != LIB_DIR_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), *site_dirs])
    script = (
        "import NLSE, NLSE._native as n; "
        "print(NLSE.__file__); print(n.load_library('cpu').nlse_cpu_abi_version())"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    package_file, abi_version = result.stdout.split()
    assert Path(package_file).resolve().is_relative_to(tmp_path.resolve()), (
        f"imported {package_file}, not the wheel's package"
    )
    assert int(abi_version) == ABI_VERSIONS["cpu"]


def test_wheel_top_level_modules_match_source(wheel_contents):
    """Only the real top-level NLSE modules should be present."""
    top_level = {
        name
        for name in wheel_contents
        if name.startswith("NLSE/") and name.count("/") == 1 and name.endswith(".py")
    }
    assert top_level == {
        "NLSE/__init__.py",
        "NLSE/_native.py",
        "NLSE/utils.py",
        "NLSE/callbacks.py",
    }, f"unexpected top-level modules in wheel: {sorted(top_level)}"


def test_the_wheel_holds_the_package_and_its_metadata_only(wheel_contents):
    """Tests, docs or examples in the wheel would install as top-level names."""
    roots = {name.split("/")[0] for name in wheel_contents}
    stray = sorted(root for root in roots - {"NLSE"} if not root.endswith(".dist-info"))
    assert not stray, f"the wheel carries {stray} next to NLSE/"


def test_the_wheel_publishes_only_the_user_extras(wheel_path):
    """The dev and docs tools must not come back as extras of the package."""
    with zipfile.ZipFile(wheel_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
        assert len(names) == 1, f"expected one METADATA file, got {names}"
        metadata = email.message_from_bytes(zf.read(names[0]))
    extras = set(metadata.get_all("Provides-Extra", []))
    assert extras == PUBLISHED_EXTRAS, (
        f"the wheel declares the extras {sorted(extras)}; the development "
        f"tools belong in [dependency-groups] of pyproject.toml"
    )


def ignored_package_dirs() -> tuple[str, ...]:
    """Return the .gitignore entries under NLSE/, which the build leaves out.

    Returns
    -------
    tuple of str
        Entries such as ``NLSE/kernels/metal/``, as written in .gitignore.
    """
    # shortcut: literal NLSE/ prefixes only; use pathspec if globs appear there.
    lines = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    return tuple(line.strip() for line in lines if line.startswith("NLSE/"))


def test_every_source_module_is_packaged(wheel_contents):
    """Every source module is in the wheel, not only in the editable install."""
    source = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in (PROJECT_ROOT / "NLSE").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    source = {name for name in source if not name.startswith(ignored_package_dirs())}
    missing = sorted(source - set(wheel_contents))
    assert not missing, f"left out of the wheel: {missing}"


def test_cache_dir_is_outside_the_installed_package(tmp_path, monkeypatch):
    """The runtime cache must never be written inside the package directory."""
    import NLSE
    from NLSE.utils import get_cache_dir

    package_dir = Path(NLSE.__file__).resolve().parent

    # The platform default, under a home of this test's own: the real one
    # holds the user's benchmark cache.
    home = tmp_path / "home"
    monkeypatch.delenv("NLSE_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    cache_dir = get_cache_dir().resolve()
    assert cache_dir.is_relative_to(home.resolve())
    assert package_dir not in cache_dir.parents and cache_dir != package_dir, (
        f"cache directory {cache_dir} is inside the installed package {package_dir}"
    )

    monkeypatch.setenv("NLSE_CACHE_DIR", str(tmp_path / "custom"))
    assert get_cache_dir().resolve() == (tmp_path / "custom").resolve()


def test_the_package_version_matches_the_project_metadata():
    """``__version__`` and the build's version have to be the same string."""
    from NLSE import __version__

    text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    # A regex, not tomllib: tomllib is 3.11+ and the package supports 3.10.
    found = re.findall(r'^version *= *"([^"]+)"', text, re.MULTILINE)
    assert len(found) == 1, (
        f"expected exactly one top-level version in pyproject.toml, found "
        f"{found}; this test can no longer tell which one ships"
    )
    declared = found[0]

    assert __version__ == declared, (
        f"NLSE.__version__ is {__version__} and pyproject.toml declares "
        f"{declared}; an install built from this tree would report the latter "
        f"while the package says the former"
    )
