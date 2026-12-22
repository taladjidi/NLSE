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
from NLSE._native import ABI_VERSIONS, LIB_DIR_ENV, MLX_EXTENSION, library_filename

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRE_COMMIT_CONFIG = PROJECT_ROOT / ".pre-commit-config.yaml"
HOOK_START = "- id: "
HOOK_FILES = re.compile(r"^\s*files: (.+)$", re.MULTILINE)
# What starts a child Python, which pytest-testmon does not trace.
CHILD_PYTHON = re.compile(r"sys\.executable|os\.fork\(|multiprocessing\.")
# A module-level pytestmark or a decorator carrying the mark, on a line of code.
UNTRACED_MARK = re.compile(
    r"^(?:pytestmark\s*=.*\bmark\.untraced\b|\s*@pytest\.mark\.untraced\b)",
    re.MULTILINE,
)
PUSH_HOOKS = {
    "pytest-whole": ("--testmon-noselect", "fail_fast: true"),
    "pytest-affected": ("pytest tests/ -q --testmon\n", "always_run: true"),
    "pytest-untraced": ("-p no:testmon -m untraced", "always_run: true"),
}

# The kernel templates and the examples' matplotlib style, read at runtime.
# Every one of these must survive packaging or the matching backend dies with
# FileNotFoundError on a non-editable install.
REQUIRED_DATA_FILES = [
    "NLSE/lkb.mplstyle",
    "NLSE/kernels/cl_source/kernels.cl",
    "NLSE/kernels/cl_source/noise.cl",
    "NLSE/kernels/cuda_source/fft_callbacks.cu",
    "NLSE/kernels/shared_source/fused_axis.h",
    "NLSE/kernels/cuda_source/kernels.cu",
    "NLSE/kernels/cuda_source/noise.cu",
    "NLSE/kernels/cuda_source/nonlinear_step.cuh",
    "NLSE/kernels/mlx_source/noise.metal",
    "NLSE/kernels/mlx_source/rotation.metal",
    "NLSE/kernels/shared_source/intensity_moments.h",
    "NLSE/kernels/shared_source/pair_peak.h",
    "NLSE/kernels/shared_source/loss_series.h",
    "NLSE/kernels/shared_source/radial_product.h",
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
        "fused_axis.metal",
        "include/nlse_metal.h",
        "kernels.metal",
        "kernels_source.h.in",
        "step.cpp",
        "vkfft.cmake",
        "vkfft_metal_autorelease.patch",
        "vkfft_metal_launch_offset.patch",
    )
]
# And native/mlx/, the MLX primitive built beside libnlse_metal.
MLX_SOURCES = ["native/mlx/CMakeLists.txt", "native/mlx/nlse_mlx.cpp"]
REQUIRED_NATIVE_SOURCES = [
    "native/CMakeLists.txt",
    "native/cpu/CMakeLists.txt",
    "native/cpu/include/nlse_cpu.h",
    "native/cpu/include/nlse_cpu_fft.h",
    "native/cpu/fft.cpp",
    "native/cpu/fftw.cmake",
    *(METAL_SOURCES if ON_MACOS else []),
    *(MLX_SOURCES if ON_MACOS else []),
]
# The licences of the third-party code compiled into a library, installed
# beside it: FFTW's GPL from its release tarball (native/cpu/fftw.cmake),
# VkFFT's and metal-cpp's (native/metal/CMakeLists.txt).
NATIVE_LICENCES = [
    "FFTW-COPYING",
    *(["LICENSE.VkFFT", "LICENSE.metal-cpp"] if ON_MACOS else []),
]
# The libraries are loaded with ctypes, so the Linux wheel suits any Python 3
# and no Python ABI (wheel.py-api in pyproject.toml), but only this platform.
# macOS's also carries _nlse_mlx, a CPython extension: one wheel per Python.
CPYTHON_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
WHEEL_PYTHON_TAG, WHEEL_ABI_TAG = (
    (CPYTHON_TAG, CPYTHON_TAG) if ON_MACOS else ("py3", "none")
)
# The MLX primitive in the macOS wheel: a CPython extension of this Python.
MLX_EXTENSIONS = (
    [f"{MLX_EXTENSION}{sysconfig.get_config_var('EXT_SUFFIX')}"] if ON_MACOS else []
)
# A directory holding an sdist and the wheel built from it, such as the
# wheels workflow's dist/: when set, the tests inspect those, building nothing.
DIST_DIR_ENV = "NLSE_DIST_DIR"


def _require_build_backend() -> None:
    """Fail, rather than skip, when the build backend or its tools are missing.

    The build runs without isolation, so it uses the dev group's
    scikit-build-core, cmake and ninja rather than fetching them.
    """
    try:
        import cmake  # noqa: F401
        import ninja  # noqa: F401
        import scikit_build_core  # noqa: F401
    except ImportError as missing:
        pytest.fail(
            f"{missing.name} is missing, so the packaging tests cannot build "
            "anything to inspect. It is in the dev dependency group: run "
            "`uv sync`."
        )


def _run(command: list[str], what: str) -> None:
    """Run a build command from the project root, failing loudly."""
    result = subprocess.run(command, capture_output=True, text=True, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        pytest.fail(
            f"{what} failed ({' '.join(str(c) for c in command)}):\n"
            f"{result.stdout}\n{result.stderr}"
        )


def _only(outdir: Path, pattern: str) -> Path:
    """Return the one file in outdir matching pattern, failing on none or several."""
    found = list(outdir.glob(pattern))
    assert len(found) == 1, f"expected one {pattern} in {outdir}, got {found}"
    return found[0]


def _build_sdist_and_wheel(outdir: Path) -> None:
    """Build an sdist into outdir, then a wheel from that sdist."""
    if shutil.which("uv"):
        _run(
            # The dev group's build backend, as the fallback below: offline.
            [
                "uv",
                "build",
                "--no-build-isolation",
                "--python",
                sys.executable,
                "--out-dir",
                str(outdir),
                str(PROJECT_ROOT),
            ],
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
            str(_only(outdir, "*.tar.gz")),
        ],
        "building a wheel from the sdist",
    )


@pytest.fixture(scope="module")
def dist_dir(tmp_path_factory) -> Path:
    """Build an sdist, then a wheel from it, and return the directory of both.

    The wheel is built from the sdist rather than from the tree, as a source
    install builds it, so a file the sdist leaves out is missing from the
    wheel too. One build serves every test below. When ``NLSE_DIST_DIR``
    names a directory, its sdist and wheel are returned and nothing is built.
    """
    given = os.environ.get(DIST_DIR_ENV)
    if given:
        return Path(given).resolve()
    _require_build_backend()
    outdir = tmp_path_factory.mktemp("dist")
    _build_sdist_and_wheel(outdir)
    return outdir


@pytest.fixture(scope="module")
def sdist_names(dist_dir) -> list[str]:
    """Return the member names of the sdist."""
    with tarfile.open(_only(dist_dir, "*.tar.gz")) as tf:
        return tf.getnames()


@pytest.fixture(scope="module")
def wheel_path(dist_dir) -> Path:
    """Return the path of the wheel built from the sdist for this Python.

    cibuildwheel builds one macOS wheel per Python into the same directory.
    """
    return _only(dist_dir, f"*-{WHEEL_PYTHON_TAG}-{WHEEL_ABI_TAG}-*.whl")


@pytest.fixture(scope="module")
def wheel_contents(wheel_path) -> list[str]:
    """Return the member names of the wheel built from the sdist."""
    with zipfile.ZipFile(wheel_path) as zf:
        return zf.namelist()


def _in_sdist(names: list[str], path: str) -> bool:
    """Return whether the sdist holds ``path`` under its one root directory.

    Args:
        names (list[str]): Member names of the sdist, each ``<root>/<path>``.
        path (str): Path from the project root.

    Returns:
        bool: True when ``<root>/<path>`` is a member.
    """
    return any(name.partition("/")[2] == path for name in names)


@pytest.mark.parametrize("data_file", REQUIRED_DATA_FILES)
def test_sdist_carries_the_kernel_templates(sdist_names, data_file):
    """Kernel templates must survive the sdist too, not just the wheel."""
    assert _in_sdist(sdist_names, data_file), (
        f"{data_file} is missing from the sdist, so a source install would "
        f"produce a package whose backend cannot load its kernels."
    )


@pytest.mark.parametrize("source", REQUIRED_NATIVE_SOURCES)
def test_sdist_carries_the_native_sources(sdist_names, source):
    """A source install compiles the libraries, so native/ must be in the sdist."""
    assert _in_sdist(sdist_names, source), (
        f"{source} is missing from the sdist: pip cannot build the native "
        f"library from it. Check sdist.exclude in pyproject.toml."
    )


@pytest.mark.parametrize("data_file", REQUIRED_DATA_FILES)
def test_kernel_templates_are_packaged(wheel_contents, data_file):
    """Kernel source templates must ship in the wheel."""
    assert data_file in wheel_contents, (
        f"{data_file} is missing from the wheel. The backend that loads it will "
        f"raise FileNotFoundError on a non-editable install. Check "
        f"wheel.packages under [tool.scikit-build] in pyproject.toml."
    )


def test_the_wheel_is_tagged_for_this_platform(wheel_path):
    """``py3-none-<platform>`` on Linux; ``cpXY-cpXY-<platform>`` on macOS."""
    python_tag, abi_tag, platform_tag = wheel_path.stem.split("-")[-3:]
    assert (python_tag, abi_tag) == (WHEEL_PYTHON_TAG, WHEEL_ABI_TAG), (
        f"{wheel_path.name} is tagged {python_tag}-{abi_tag}; check "
        f"wheel.py-api under [tool.scikit-build] in pyproject.toml"
    )
    assert platform_tag.endswith(platform.machine()), (
        f"{wheel_path.name} is not tagged for this {platform.machine()} machine"
    )
    # A wheel built for distribution must be repaired (auditwheel, delocate).
    if os.environ.get(DIST_DIR_ENV):
        assert platform_tag.startswith(("manylinux", "macosx")), (
            f"{wheel_path.name} was not repaired to a portable platform tag"
        )


@pytest.mark.parametrize("name", NATIVE_LIBRARIES)
def test_the_wheel_ships_the_native_library(wheel_contents, name):
    """CMake installs each library into the package, where the loader looks."""
    library = f"{NATIVE_LIB_DIR}/{library_filename(name)}"
    assert library in wheel_contents, (
        f"{library} is not in the wheel; check the install() destination in "
        f"native/{name}/CMakeLists.txt"
    )


@pytest.mark.parametrize("name", MLX_EXTENSIONS)
def test_the_wheel_ships_the_mlx_extension(wheel_contents, name):
    """The MLX backend steps through it: it ships beside libnlse_metal."""
    assert f"{NATIVE_LIB_DIR}/{name}" in wheel_contents, (
        f"{name} is not in the wheel; check native/mlx/CMakeLists.txt"
    )


@pytest.mark.parametrize("name", NATIVE_LICENCES)
def test_the_wheel_ships_the_licences(wheel_contents, name):
    """The licences of what the libraries compile in ship beside them."""
    assert f"{NATIVE_LIB_DIR}/{name}" in wheel_contents, (
        f"{name} is not in the wheel; check the install() beside its library"
    )


@pytest.mark.parametrize("name", NATIVE_LIBRARIES)
def test_the_wheel_s_library_loads(wheel_path, tmp_path, name):
    """Each library the wheel ships is the one its package finds and loads.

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
        f"print(NLSE.__file__); "
        f"print(n.load_library('{name}').nlse_{name}_abi_version())"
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
    assert int(abi_version) == ABI_VERSIONS[name]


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
        "NLSE/progress.py",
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


def test_every_source_module_is_packaged(wheel_contents):
    """Every source module is in the wheel, not only in the editable install."""
    source = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in (PROJECT_ROOT / "NLSE").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    missing = sorted(source - set(wheel_contents))
    assert not missing, f"left out of the wheel: {missing}"


def test_cache_dir_is_outside_the_installed_package(tmp_path, monkeypatch):
    """The runtime cache must never be written inside the package directory."""
    import NLSE
    from NLSE.utils import get_cache_dir

    package_dir = Path(NLSE.__file__).resolve().parent

    # The platform default, under a home of this test's own: the real one
    # holds the user's cache.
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


def hook_text(hook_id):
    """Return the text of one hook of the pre-commit configuration.

    Args:
        hook_id (str): The hook's ``id``.

    Returns:
        str: The lines from its ``id`` to the next hook's.
    """
    hooks = PRE_COMMIT_CONFIG.read_text().split(HOOK_START)
    (found,) = [hook for hook in hooks if hook.startswith(f"{hook_id}\n")]
    return found


@pytest.mark.parametrize(
    ("path", "whole"),
    [
        ("NLSE/callbacks.py", False),
        ("tests/conftest.py", False),
        ("tests/solvers/test_nlse.py", False),
        ("examples/gpe.py", False),
        ("benchmarks/table.py", False),
        ("docs/conf.py", False),
        ("docs/how-to/data/reference.npz", False),
        ("README.md", False),
        ("paper/paper.md", False),
        (".github/workflows/ci.yml", False),
        (".gitignore", False),
        (".pre-commit-config.yaml", False),
        ("LICENSE", False),
        ("ty-baseline.json", False),
        ("native/cpu/fft.cpp", True),
        ("NLSE/lkb.mplstyle", True),
        ("NLSE/kernels/cl_source/kernels.cl", True),
        ("NLSE/py.typed", True),
        ("pyproject.toml", True),
        ("uv.lock", True),
        (".python-version", True),
        ("examples/README.rst", True),
        ("tests/data/golden.json", True),
    ],
)
def test_push_runs_the_whole_suite_for_what_testmon_cannot_follow(path, whole):
    """A pushed file outside the Python testmon traces runs every test."""
    pattern = re.compile(HOOK_FILES.search(hook_text("pytest-whole")).group(1))
    assert bool(pattern.search(path)) == whole


@pytest.mark.parametrize("hook_id", sorted(PUSH_HOOKS))
def test_a_push_hook_runs_at_the_push_and_names_its_own_paths(hook_id):
    """Each push hook is a push hook, takes no file names and keeps its flags."""
    hook = hook_text(hook_id)
    wanted = ("stages: [pre-push]", "pass_filenames: false", *PUSH_HOOKS[hook_id])
    assert [text for text in wanted if text not in hook] == []


def test_a_test_file_that_starts_a_child_python_marks_it_untraced():
    """Testmon traces the parent only: such a test must run on every push."""
    tests = (PROJECT_ROOT / "tests").rglob("test_*.py")
    spawning = [path for path in tests if CHILD_PYTHON.search(path.read_text())]
    assert spawning
    assert [
        path.name for path in spawning if not UNTRACED_MARK.search(path.read_text())
    ] == []


@pytest.mark.parametrize(
    ("text", "marked"),
    [
        ("pytestmark = pytest.mark.untraced\n", True),
        ("pytestmark = [pytest.mark.untraced]\n", True),
        ("@pytest.mark.untraced\ndef test_a():\n", True),
        ("# pytestmark = pytest.mark.untraced\n", False),
        ('NAME = "mark.untraced"\n', False),
    ],
)
def test_the_untraced_mark_is_read_from_code_not_from_a_mention(text, marked):
    """A comment or a string that names the mark does not mark the file."""
    assert bool(UNTRACED_MARK.search(text)) is marked


def test_import_loads_scipy_linalg_alone_of_the_slow_modules(tmp_path):
    """Load scipy.linalg alone of pyplot and SciPy's slow submodules at import.

    scipy.linalg is the exception: its first load in one thread and another SciPy
    submodule's in a second one deadlock.

    CuPy hidden and the CPU backend, so that a GPU package's own imports do not
    decide it.
    """
    script = (
        "import sys; sys.modules['cupy'] = None; import NLSE; "
        "print([name for name in ('matplotlib.pyplot', 'scipy.interpolate', "
        "'scipy.special', 'scipy.linalg', 'scipy.fft') if name in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=os.environ | {"NLSE_BACKEND": "CPU", "NLSE_QUIET": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['scipy.linalg']"
