"""Example scripts must write through ``examples/_output.output_path``."""

import ast
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

ROOT_DIR = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT_DIR / "examples"
SCRIPTS = sorted(EXAMPLES.glob("*.py"))
# The scripts sphinx-gallery runs; the underscore ones are imported modules.
GALLERY_SCRIPTS = [p for p in SCRIPTS if not p.name.startswith("_")]
KERR_N2 = 1e-11  # m^2/W, an arbitrary Kerr index for the closed form
KERR_INTENSITY = 1e6  # W/m^2, an arbitrary intensity for the closed form
KERR_RIPPLE = 1e-3  # relative change of the intensity, for the differences

# Calls that put a file on disk at a caller-chosen path.
WRITERS = {"save", "savez", "savez_compressed", "savefig", "to_csv", "write_image"}
# The keywords those calls name their path by, when it is not passed first.
PATH_KEYWORDS = {"fname", "file", "path_or_buf"}
# Calls that build a path from their arguments without choosing the directory.
LITERAL_PATH_BUILDERS = {"Path", "pathlib.Path", "os.path.join"}

# A package's first file, its version, and a native source, for the digest tests.
INIT_SOURCE = '__version__ = "{version}"\nVALUE = {value}\n'
VERSION_A = "1.0.0"
VERSION_B = "1.0.1"
NATIVE_SOURCE = "int step() { return 0; }\n"
NATIVE_EDITED = "int step() { return 1; }\n"
GITIGNORE = ".DS_Store\n_lib/\n"
KERNEL_SOURCE = "__kernel void f() {}\n"


def writes_in_module(tree: ast.Module) -> list[tuple[int, str, ast.expr]]:
    """Return ``(line, func_name, path_argument)`` for each writing call."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        paths = node.args[:1] + [
            k.value for k in node.keywords if k.arg in PATH_KEYWORDS
        ]
        if name in WRITERS and paths:
            found.append((node.lineno, name, paths[0]))
    return found


def is_bare_path(arg: ast.expr) -> bool:
    """Return whether a path argument is built from literals, not ``output_path``.

    Args:
        arg (ast.expr): First argument of a writing call.

    Returns:
        bool: True for a literal, an f-string, a concatenation, or a ``Path`` or
            ``os.path.join`` call on literals.
    """
    if isinstance(arg, (ast.Constant, ast.JoinedStr, ast.BinOp)):
        return True
    if not isinstance(arg, ast.Call):
        return False
    return ast.unparse(arg.func) in LITERAL_PATH_BUILDERS and all(
        isinstance(part, ast.Constant) for part in arg.args
    )


def imports_output_path(tree: ast.Module) -> bool:
    """Return whether a module has ``from _output import output_path``."""
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "_output"
        and any(alias.name == "output_path" for alias in node.names)
        for node in ast.walk(tree)
    )


def test_there_are_scripts_to_check():
    """A glob that matches nothing would make every test below vacuous."""
    assert len(SCRIPTS) > 5, f"only found {[p.name for p in SCRIPTS]}"


@pytest.mark.parametrize(
    ("expression", "bare"),
    [
        ("'a.npy'", True),
        ("f'a{n}.npy'", True),
        ("'a' + n", True),
        ("Path('a.npy')", True),
        ("os.path.join('a', 'b')", True),
        ("output_path('a.npy')", False),
        ("Path(name)", False),
        ("os.path.join(d, 'b')", False),
        ("name", False),
    ],
)
def test_is_bare_path_tells_literal_paths_from_helper_ones(expression, bare):
    """Each form that builds a path from literals is flagged, the helper is not."""
    assert is_bare_path(ast.parse(expression, mode="eval").body) is bare


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_output_goes_through_output_path(script):
    """A literal filename is written to the caller's working directory."""
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    offenders = [
        f"{script.name}:{line} {func}({ast.unparse(arg)})"
        for line, func, arg in writes_in_module(tree)
        if is_bare_path(arg)
    ]
    assert not offenders, "writes a bare filename to the cwd:\n  " + "\n  ".join(
        offenders
    )


@pytest.mark.parametrize("script", GALLERY_SCRIPTS, ids=lambda p: p.name)
def test_no_gallery_script_reads_dunder_file(script):
    """sphinx-gallery runs a page without ``__file__``."""
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "__file__"
    ]
    assert not lines, f"{script.name} reads __file__ at lines {lines}"


@pytest.mark.parametrize("script", GALLERY_SCRIPTS, ids=lambda p: p.name)
def test_a_script_that_writes_imports_the_helper(script):
    """And it must be that helper, not a local of the same name."""
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    if not writes_in_module(tree):
        pytest.skip("writes nothing")
    assert imports_output_path(tree), (
        f"{script.name} writes files without importing output_path"
    )


def test_the_helper_stays_out_of_the_working_directory(tmp_path, monkeypatch):
    """The resolved path does not depend on the working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import _output

    assert _output.OUTPUT_DIR == EXAMPLES / "output"
    assert not _output.OUTPUT_DIR.is_relative_to(tmp_path)
    monkeypatch.setattr(_output, "OUTPUT_DIR", tmp_path / "output")
    assert _output.output_path("probe.npy") == tmp_path / "output" / "probe.npy"
    assert (tmp_path / "output").is_dir(), "output_path did not create the directory"


def package_tree(root):
    """Write a package and a native source under ``root``; return the package."""
    package = root / "NLSE"
    package.mkdir()
    (package / "__init__.py").write_text(INIT_SOURCE.format(version=VERSION_A, value=1))
    (root / "native").mkdir()
    (root / "native" / "step.cpp").write_text(NATIVE_SOURCE)
    return package


def clear_git_environment(monkeypatch):
    """Keep ``git`` in a temporary directory from reaching a hook's repository."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)


def test_the_digest_of_a_checkout_leaves_ignored_files_out(tmp_path, monkeypatch):
    """Ignored files and the version line change nothing; a source does."""
    clear_git_environment(monkeypatch)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import _output

    package = package_tree(tmp_path)
    (tmp_path / ".gitignore").write_text(GITIGNORE)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "NLSE", "native"], cwd=tmp_path, check=True)
    base = _output.sources_digest(package)
    (package / ".DS_Store").write_bytes(b"junk")
    (package / "_lib").mkdir()
    (package / "_lib" / "libnlse_cpu.so").write_bytes(b"stale")
    assert _output.sources_digest(package) == base, "an ignored file changed it"
    init = package / "__init__.py"
    init.write_text(INIT_SOURCE.format(version=VERSION_B, value=1))
    assert _output.sources_digest(package) == base, "the version line changed it"
    init.write_text(INIT_SOURCE.format(version=VERSION_B, value=2))
    edited = _output.sources_digest(package)
    assert edited != base, "an edit to a tracked file left it unchanged"
    (tmp_path / "native" / "step.cpp").write_text(NATIVE_EDITED)
    changed = _output.sources_digest(package)
    assert changed not in (base, edited), "an edit under native/ left it unchanged"
    (package / "kernel.cl").write_text(KERNEL_SOURCE)
    assert _output.sources_digest(package) != changed, (
        "a new, unstaged source left it unchanged"
    )


def test_the_digest_outside_a_checkout_covers_every_file(tmp_path, monkeypatch):
    """With no git index, every file of the package counts but the version."""
    clear_git_environment(monkeypatch)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import _output

    package = package_tree(tmp_path)
    base = _output.sources_digest(package)
    (package / "kernel.cl").write_text(KERNEL_SOURCE)
    with_kernel = _output.sources_digest(package)
    assert with_kernel != base, "a new file left the digest unchanged"
    (package / "__init__.py").write_text(INIT_SOURCE.format(version=VERSION_B, value=1))
    assert _output.sources_digest(package) == with_kernel, "the version line counted"


def test_the_digest_needs_no_git(tmp_path, monkeypatch):
    """With no git on the PATH every file of the package is hashed."""
    clear_git_environment(monkeypatch)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import _output

    package = package_tree(tmp_path)
    with_git = _output.sources_digest(package)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert _output.sources_digest(package) == with_git, "no git, another digest"


# sphinx-gallery builds the gallery from examples/, so only the header can be
# wrong: an example with no reStructuredText title renders unnamed.

# The docstring may be raw: a page whose text carries LaTeX needs it.
TITLE_RULE = re.compile(r'^(?:#![^\n]*\n)?r?"""\n(.+)\n(=+)\n', re.M)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_example_has_a_gallery_title(script):
    """A title and its underline, or the thumbnail comes out unlabelled."""
    helpers = (
        "_output.py",
        "_twa.py",
        "_figures.py",
        "_fluid_time.py",
        "_held_fluid.py",
    )
    if script.name in helpers:
        pytest.skip("a helper, excluded from the gallery")
    found = TITLE_RULE.match(script.read_text(encoding="utf-8"))
    assert found, (
        f"{script.name} does not open with a docstring whose first line is a "
        f"title underlined by ===, which is what sphinx-gallery reads as the "
        f"name of the page"
    )
    title, underline = found.group(1), found.group(2)
    assert len(underline) == len(title), (
        f"{script.name}: the underline is {len(underline)} characters against "
        f"a {len(title)}-character title, which reStructuredText rejects"
    )


def test_the_gallery_header_exists():
    """sphinx-gallery needs it, and it introduces the grid."""
    readme = ROOT_DIR / "examples" / "README.rst"
    assert readme.exists(), f"{readme} is missing; the gallery will not build"


def kerr_chi_map(medium, intensity, method):
    """Stand in for ``chi_map``: a Kerr medium, chi = -2 abs(n2) I."""
    return (-2 * KERR_N2 * intensity,)


@pytest.mark.parametrize(
    "pattern",
    [np.ones(16), np.cos(2 * np.pi * np.arange(16) / 16)],
    ids=["uniform", "cosine"],
)
@pytest.mark.parametrize(
    "weight",
    [1.0, np.outer(np.arange(1, 17), np.arange(1, 17))],
    ids=["flat", "map"],
)
def test_the_sound_speed_of_a_kerr_medium(pattern, weight):
    """In a Kerr medium I dn/dI is abs(n2) I, for any pattern and weight."""
    # The helper imports alkalichi, so its one function is compiled alone.
    path = EXAMPLES / "_fluid_time.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (function,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "sound_speed_squared"
    ]
    names = {
        "np": np,
        "RIPPLE": KERR_RIPPLE,
        "CHI_TO_INDEX": 0.5,  # n - 1 = chi / 2
        "SIDES": 2,  # the change is read up and down
        "chi_map": kerr_chi_map,
    }
    exec(compile(ast.Module([function], type_ignores=[]), str(path), "exec"), names)
    found = names["sound_speed_squared"](None, KERR_INTENSITY, pattern, weight)
    assert found == pytest.approx(KERR_N2 * KERR_INTENSITY, rel=1e-9)
