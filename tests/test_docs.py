"""The documentation's code examples have to work."""

import ast
import contextlib
import io
import json
import os.path
import re
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib
import matplotlib.style
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

ROOT = Path(__file__).resolve().parent.parent
# Generated trees (sphinx-gallery, myst-nb, autosummary) are skipped: a finding
# there repeats one in a file nobody edits.
GENERATED = (
    ".ipynb_checkpoints",
    ".cache",
    "auto_examples",
    "_build",
    "jupyter_execute",
    "generated",
)
# Every page under docs/, the how-to guides' folder included, and the README.
DOC_FILES = [
    *sorted(
        p
        for p in (ROOT / "docs").rglob("*.md")
        if not any(part in GENERATED for part in p.parts)
    ),
    ROOT / "README.md",
]
# Notebooks are documentation too.
NOTEBOOKS = [
    p
    for p in sorted(ROOT.rglob("*.ipynb"))
    if not any(part in GENERATED for part in p.parts)
]

SOLVER_CALLS = (
    "NLSE(",
    "CNLSE(",
    "GPE(",
    "NLSE_1d(",
    "NLSE_radial(",
    "CNLSE_1d(",
    "NLSE_3d(",
    "DDGPE(",
)

# API that no longer exists. A doc mentioning any of it is telling a reader to
# write something that will not run.
REMOVED_API = {
    r"\.delta_z\s*=(?!=)": "assigns delta_z, which is an out_field argument now",
    r"\.delta_t\s*=(?!=)": "assigns delta_t, which no longer exists",
    r"\w+\.delta_z(?!\s*=)": "reads delta_z, which is not an attribute",
    r"""backend\s*=\s*["']GPU["']""": 'backend="GPU" is not a backend name',
    r"\bpuiss\b": "puiss was renamed to power",
    r"""(?:splitting|method)\s*=\s*["']\w+["']""": (
        "passes a string where out_field takes a Splitting or Method member"
    ),
}

# Shrunk so the suite stays quick; the docs quote sizes worth running for real.
SMALLER = [
    ("N = 2048", "N = 64"),
    ("N = 1024", "N = 64"),
    ("N = 4096", "N = 64"),
    ("NX = 1024", "NX = 64"),
    ("NY = 1024", "NY = 64"),
    ("NX=512", "NX=64"),
    ("NY=512", "NY=64"),
    ("(2, 512, 512)", "(2, 64, 64)"),
    ("plot=True", "plot=False"),
    ("verbose=True", "verbose=False"),
    # tune_cpu_step measures for seconds a grid at the page's sizes
    ("for n in (1024, 2048, 4096):", "for n in (64,):"),
]

# The how-to pages run whole, top to bottom, every block in one namespace.
HOW_TO_PAGES = sorted((ROOT / "docs" / "how-to").glob("*.md"))
# A python block, and the ```text block right after it showing what it prints.
BLOCK_AND_OUTPUT = re.compile(r"```python\n(.*?)```(?:\n+```text\n(.*?)```)?", re.S)
# A line stating its output: `print(expr)  # what it prints`.
STATED_PRINT = re.compile(r"^([ \t]*)print\((.*)\)  # (.*)$", re.MULTILINE)
# A line of shown output that stands for any lines printed there.
ELIDED = "..."

# docs/api/index.md's rST blocks, where the autosummary directives are.
RST_BLOCK = re.compile(r"```\{eval-rst\}\n(.*?)```", re.S)
# An autosummary entry: a bare name, indented, after the directive's options.
AUTOSUMMARY_ENTRY = re.compile(r"^ {3}(\w+)$", re.MULTILINE)
# A class without a page, as a bullet that opens with its name in backticks.
LISTED_CLASS = re.compile(r"^- `(\w+)`", re.MULTILINE)

ENVIRONMENT_PAGE = ROOT / "docs" / "environment.md"
ENVIRON_METHODS = {"get", "pop", "setdefault"}
# A row of environment.md's variables table.
VARIABLE_ROW = re.compile(r"^\| `(\w+)` \|", re.MULTILINE)
# Read, and left out of environment.md on purpose.
UNDOCUMENTED_VARIABLES = {
    # utils.get_cache_dir's win32 branch: Windows is not a target
    "LOCALAPPDATA",
}


def blocks(path):
    """Return the python code blocks in a markdown file."""
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


def notebook_sources(path):
    """Return every cell's text from a notebook, code and markdown alike."""
    cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    out = []
    for cell in cells:
        src = cell.get("source")
        out.append("".join(src) if isinstance(src, list) else (src or ""))
    return out


def self_contained(block):
    """Whether a block builds its own solver and propagates it."""
    return "out_field" in block and any(s in block for s in SOLVER_CALLS)


# The one page whose job is to show the API that was removed. Every other
# page mentioning it is out of date; this one is out of date the day it stops.
MIGRATION_GUIDE = ROOT / "docs" / "migration.md"


def _cases(predicate, skip=()):
    out = []
    for path in DOC_FILES:
        if path in skip:
            continue
        for i, block in enumerate(blocks(path)):
            if predicate(block):
                out.append(pytest.param(block, id=f"{path.name}:{i}"))
    return out


def test_the_docs_were_found():
    """Guard against the checks below passing because they looked nowhere."""
    assert len(DOC_FILES) > 5, f"only found {DOC_FILES}"
    assert sum(len(blocks(p)) for p in DOC_FILES) > 20, "no code blocks found"
    assert NOTEBOOKS, "no notebooks found"


@pytest.mark.parametrize(
    "path", NOTEBOOKS, ids=lambda p: p.name if hasattr(p, "name") else str(p)
)
def test_notebooks_use_current_api(path):
    """No notebook cell may reference API that has been removed."""
    for i, text in enumerate(notebook_sources(path)):
        for pattern, why in REMOVED_API.items():
            found = re.search(pattern, text)
            assert found is None, (
                f"{path.name} cell {i}: {found.group(0).strip()!r}: {why}"
            )


@pytest.mark.parametrize("block", _cases(lambda b: True))
def test_blocks_parse(block):
    """Every block must at least be Python."""
    ast.parse(block)


@pytest.mark.parametrize("block", _cases(lambda b: True, skip=(MIGRATION_GUIDE,)))
def test_blocks_use_current_api(block):
    """No block may reference API that has been removed."""
    for pattern, why in REMOVED_API.items():
        found = re.search(pattern, block)
        assert found is None, f"{found.group(0).strip()!r}: {why}"


def inline_code(path):
    """Return the inline code spans of a markdown file, fenced blocks left out.

    Args:
        path (Path): Markdown file.

    Returns:
        list of str: The text between each pair of single backticks.
    """
    prose = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    return re.findall(r"`([^`\n]+)`", prose)


@pytest.mark.parametrize(
    "path", [p for p in DOC_FILES if p != MIGRATION_GUIDE], ids=lambda p: p.name
)
def test_inline_code_uses_current_api(path):
    """Prose quotes code too, and a removed call quoted there misleads as much."""
    stale = [
        f"{span!r}: {why}"
        for span in inline_code(path)
        for pattern, why in REMOVED_API.items()
        if re.search(pattern, span)
    ]
    assert not stale, f"{path.name}: " + "; ".join(stale)


def test_the_migration_guide_shows_the_api_it_migrates_from():
    """The migration guide still shows the removed calls it migrates from."""
    text = MIGRATION_GUIDE.read_text(encoding="utf-8")
    unmentioned = [
        why for pattern, why in REMOVED_API.items() if re.search(pattern, text) is None
    ]
    assert not unmentioned, (
        f"{MIGRATION_GUIDE.name} does not show, and so does not help anyone "
        f"past: {unmentioned}"
    )


def imported_modules(block):
    """Return the top-level modules a block imports.

    Args:
        block (str): Python source.

    Returns:
        set of str: The first component of each imported module's name.
    """
    names = set()
    for node in ast.walk(ast.parse(block)):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def stated_print(stated, *values):
    """Print ``values`` as print does, and check they read as the page says.

    Args:
        stated (str): The output the page's comment gives.
        *values: What the page prints.
    """
    printed = " ".join(map(str, values))
    print(printed)
    assert printed == stated, f"prints {printed!r}, the page says {stated!r}"


def run_block(code, namespace, name):
    """Run a doc block, shrunk, checking each print that states its output.

    Args:
        code (str): The block.
        namespace (dict): Its globals, kept from the blocks run before it.
        name (str): What a traceback calls it.

    Returns:
        str: What it printed.
    """
    for old, new in SMALLER:
        code = code.replace(old, new)
    code = STATED_PRINT.sub(lambda m: f"{m[1]}_stated_print({m[3]!r}, {m[2]})", code)
    namespace["_stated_print"] = stated_print
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, name, "exec"), namespace)
    return printed.getvalue()


def shown_pattern(shown):
    """Return a regex for the output a page shows, ``...`` standing for any lines.

    Args:
        shown (str): The text block under a python block.

    Returns:
        str: A pattern its printed output has to match whole.
    """
    return "\n".join(
        r"(?:.*\n)*.*" if line == ELIDED else re.escape(line)
        for line in shown.strip().splitlines()
    )


def skip_if_not_installed(codes):
    """Skip the test where a block imports a package not installed here.

    Args:
        codes (list of str): The blocks to run.
    """
    missing = sorted(
        {m for code in codes for m in imported_modules(code) if find_spec(m) is None}
    )
    if missing:
        pytest.skip(f"needs {missing}, not installed")
    else:
        matplotlib.use("Agg")


@pytest.mark.parametrize("block", _cases(self_contained, skip=HOW_TO_PAGES))
def test_self_contained_examples_run(block, monkeypatch):
    """A block a reader could copy and run has to run."""
    monkeypatch.setenv("NLSE_QUIET", "1")
    skip_if_not_installed([block])
    run_block(block, {}, "<doc example>")


@pytest.mark.parametrize("path", HOW_TO_PAGES, ids=lambda p: p.name)
def test_how_to_pages_run(path, monkeypatch):
    """A how-to page runs top to bottom, and prints what it shows."""
    monkeypatch.setenv("NLSE_QUIET", "1")
    found = BLOCK_AND_OUTPUT.findall(path.read_text(encoding="utf-8"))
    skip_if_not_installed([code for code, _ in found])
    namespace = {}
    for i, (code, shown) in enumerate(found):
        printed = run_block(code, namespace, f"<{path.name} block {i}>")
        if shown:
            assert re.fullmatch(shown_pattern(shown), printed.strip()), (
                f"block {i} printed\n{printed}\nwhere the page shows\n{shown}"
            )


# ── Maths, and where MathJax comes from ─────────────────────────────────────
# Sphinx renders .md and notebooks alike through MyST (under mkdocs the
# tutorial's formulas shipped as raw LaTeX); these hold the two settings.

CONF = ROOT / "docs" / "conf.py"


def test_dollar_maths_is_enabled():
    """``dollarmath`` is what makes $...$ work in .md *and* in the notebook."""
    text = CONF.read_text(encoding="utf-8")
    assert '"dollarmath"' in text, (
        "myst_enable_extensions does not list dollarmath, so $...$ is plain "
        "text again -- on the tutorial and on every markdown page at once"
    )


def test_mathjax_is_served_from_here():
    """MathJax is served from the vendored copy, not from a CDN."""
    text = CONF.read_text(encoding="utf-8")
    assert 'mathjax_path = "mathjax/' in text, (
        "mathjax_path does not point at the vendored copy, so Sphinx will "
        "fetch MathJax from a CDN"
    )
    bundle = ROOT / "docs" / "_static" / "mathjax" / "tex-mml-chtml.js"
    assert bundle.exists(), f"{bundle} is missing, so that path 404s"


def test_the_build_draws_the_table_charts_and_stops_on_failure():
    """docs/conf.py draws the charts at builder-inited; a failure stops it."""
    text = CONF.read_text(encoding="utf-8")
    assert 'app.connect("builder-inited", draw_table_charts)' in text
    assert "subprocess.run([sys.executable, str(TABLE_CHARTS)], check=True)" in text


@pytest.mark.parametrize(
    "path", NOTEBOOKS, ids=lambda p: p.name if hasattr(p, "name") else str(p)
)
def test_notebook_images_exist(path):
    """A notebook's images have to be files, or the page shows a broken icon."""
    referenced = [
        target
        for source in notebook_sources(path)
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", source)
        if not target.startswith(("http://", "https://", "data:"))
    ]
    missing = [t for t in referenced if not (path.parent / t).exists()]
    assert not missing, f"{path.name} references images that do not exist: {missing}"


EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
# A gallery page is generated into docs/auto_examples/; a path that starts
# with "/" is read from docs/.
EXAMPLE_FIGURE = re.compile(r"^# \.\. figure:: (\S+)$", re.MULTILINE)


def example_figure_path(target):
    """Return the file a gallery page's figure directive names."""
    if target.startswith("/"):
        return ROOT / "docs" / target[1:]
    # Folded as text: docs/auto_examples/ is generated, a fresh clone has none.
    return Path(os.path.normpath(ROOT / "docs" / "auto_examples" / target))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_figures_exist(path):
    """An example's figure has to be a file, or its page shows a broken icon."""
    targets = EXAMPLE_FIGURE.findall(path.read_text())
    missing = [t for t in targets if not example_figure_path(t).exists()]
    assert not missing, f"{path.name} names figures that do not exist: {missing}"


EXAMPLE_STYLE = "matplotlib.style.use(_figures.STYLE)"
# Every example but the helpers: the one that names the output directory, the
# one that holds what the two cosmological-particle pages share, the one that
# holds Nature's figure rules, the one that reads the fluid's sound speed, and
# the one that holds the held fluid's vapour and beams.
HELPERS = {
    "_output.py",
    "_twa.py",
    "_figures.py",
    "_fluid_time.py",
    "_held_fluid.py",
}
STYLED_EXAMPLES = [path for path in EXAMPLES if path.name not in HELPERS]
STYLE_KEYS = {"color", "markeredgecolor", "markerfacecolor"}
STYLE_ENTRIES = 10  # the group's ten colours, NLSE/lkb.mplstyle


def test_the_group_style_loads():
    """The style file is found through the package and carries the cycle."""
    with matplotlib.style.context("NLSE.lkb"):
        cycle = list(matplotlib.rcParams["axes.prop_cycle"])
    assert len(cycle) == STYLE_ENTRIES
    assert set(cycle[0]) == STYLE_KEYS


@pytest.mark.parametrize("path", STYLED_EXAMPLES, ids=lambda p: p.name)
def test_examples_draw_with_the_group_style(path):
    """One cycle for the gallery: loaded from the package, never copied."""
    source = path.read_text(encoding="utf-8")
    assert EXAMPLE_STYLE in source, f"{path.name} does not load Nature's style"
    assert "prop_cycle=" not in source, f"{path.name} sets a cycle of its own"


# ── The drawings on the backends page ───────────────────────────────────────
# The docs build has no TeX, so each source's SVG is committed beside it, and
# records the digest of the sources it was drawn from.

FIGURE_SCRIPT = ROOT / "docs" / "make_performance_figures.py"
PERFORMANCE_FIGURES = ROOT / "docs" / "img" / "performance"
BACKENDS_PAGE = ROOT / "docs" / "backends.md"
FIGURE_DIRECTIVE = ":::{{figure}} img/performance/{}.svg\n"


def docs_script(path):
    """Return a script of docs/ as a module, as its page loads it: main not run.

    Args:
        path (Path): The script.

    Returns:
        module: The script, under its file's name.
    """
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Nature's figure rules ───────────────────────────────────────────────────
FIGURE_RULES = docs_script(ROOT / "docs" / "figure_rules.py")
FIGURES = docs_script(ROOT / "examples" / "_figures.py")
FIGURE_HEIGHT = 2  # inches, of the two-panel figure the rules are tried on
MM_PER_INCH = 25.4


def test_the_nature_style_loads():
    """The style beside the examples carries the group's cycle."""
    with matplotlib.style.context(FIGURES.STYLE):
        cycle = list(matplotlib.rcParams["axes.prop_cycle"])
    assert len(cycle) == STYLE_ENTRIES
    assert set(cycle[0]) == STYLE_KEYS


@pytest.fixture
def two_panels():
    """A figure that keeps the rules but for its letters, and its axes."""
    with matplotlib.style.context(FIGURES.STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(FIGURES.WIDE_COLUMN, FIGURE_HEIGHT))
        image = axes[0].imshow(np.eye(4))
        fig.colorbar(image, ax=axes[0])
        axes[1].plot([0, 1], [0, 1], marker="o", label="curve")
        axes[1].legend()
        axes[1].set_xlabel("x (mm)")
        yield fig, axes
        plt.close(fig)


def test_a_figure_that_keeps_the_rules_passes(two_panels):
    """No line for a lettered figure in the style."""
    fig, axes = two_panels
    FIGURES.letter_panels(axes)
    assert FIGURE_RULES.problems(fig) == []


def test_a_tick_out_of_range_is_not_a_cut_label(two_panels):
    """Matplotlib keeps its label, off the page, and never draws it."""
    fig, axes = two_panels
    FIGURES.letter_panels(axes)
    axes[1].secondary_xaxis("top").set_xticks([0, 1, 9])
    axes[1].set_xlim(0, 1)
    axes[1].set_yticks([0, 1], labels=["0", "1"])
    axes[1].set_yticks([9], labels=["far"], minor=True)
    axes[1].set_ylim(0, 1)
    assert FIGURE_RULES.problems(fig) == []


def test_the_layout_checked_is_the_one_saved():
    """Panels of a fixed aspect move at each draw: a label left the page unseen."""
    with matplotlib.style.context(FIGURES.STYLE):
        fig, axes = plt.subplots(
            2, 3, figsize=(FIGURES.TWO_COLUMNS, 4.4), sharex=True, sharey=True
        )
        for ax in axes.flat:
            image = ax.imshow(np.eye(4), extent=(-2, 2, -2, 2))
            ax.set(xticks=[-1, 0, 1], yticks=[-1, 0, 1], title="z = 1 cm")
        axes[0, 0].set_ylabel("y (mm)")
        axes[1, 0].set_xlabel("x (mm)")
        fig.colorbar(image, ax=axes, label="intensity")
        FIGURE_RULES.problems(fig)
        label = axes[0, 0].yaxis.label
        checked = label.get_window_extent().x0
        fig.canvas.draw()
        assert label.get_window_extent().x0 == pytest.approx(checked, abs=0.5)
        plt.close(fig)


def unletter(fig, axes):
    """Take the panel letters away."""
    for ax in axes:
        ax.set_title("", loc="left")


def one_letter_for_two_curves(fig, axes):
    """Make the image panel a second curve panel, with one letter for the two."""
    axes[0].images[0].remove()
    axes[1].set_title("", loc="left")


def loose_unit_on_a_secondary_axis(fig, axes):
    """Write a unit outside parentheses on a secondary axis."""
    axes[1].secondary_xaxis("top").set_xlabel("x in mm")


def too_wide(fig, axes):
    """Make the figure 100 mm wide."""
    fig.set_size_inches(100 / MM_PER_INCH, FIGURE_HEIGHT)


def too_high(fig, axes):
    """Make the figure 180 mm high."""
    fig.set_size_inches(FIGURES.WIDE_COLUMN, 180 / MM_PER_INCH)


@pytest.mark.parametrize(
    "fault,named",
    [
        (unletter, "letters"),
        (too_wide, "mm wide"),
        (too_high, "mm high"),
        (lambda fig, axes: fig.text(0.5, 0.5, "note", fontsize=9), "9 pt"),
        (lambda fig, axes: axes[1].plot([0, 1], [1, 0], linewidth=1.5), "stroke"),
        (lambda fig, axes: axes[1].set_xlabel("x in mm"), "unit"),
        (lambda fig, axes: axes[0].images[0].set_cmap("jet"), "colour map jet"),
        (lambda fig, axes: axes[1].grid(True), "grid"),
        (lambda fig, axes: fig.text(0.98, 0.5, "a long sentence"), "runs out"),
        (one_letter_for_two_curves, "letters"),
        (loose_unit_on_a_secondary_axis, "unit"),
    ],
    ids=[
        "letters",
        "width",
        "height",
        "text",
        "stroke",
        "unit",
        "map",
        "grid",
        "cut",
        "one-letter",
        "secondary-unit",
    ],
)
def test_each_fault_in_a_figure_is_named(two_panels, fault, named):
    """One fault, and a line that says which."""
    fig, axes = two_panels
    FIGURES.letter_panels(axes)
    fault(fig, axes)
    found = FIGURE_RULES.problems(fig)
    assert any(named in line for line in found), found


def test_a_refused_figure_is_closed(two_panels):
    """A page that breaks a rule does not fail the pages built after it."""
    with pytest.raises(ValueError, match=r"page\.py, block at line 3"):
        FIGURE_RULES.checked_scraper(("code", "", 3), {"src_file": "page.py"}, {})
    assert not plt.get_fignums()


def test_a_figure_that_cannot_be_drawn_is_closed(two_panels):
    """A figure whose drawing raises does not fail the pages built after it."""
    two_panels[1][0].set_xlabel(r"$\nosuch$")
    with pytest.raises(ValueError):
        FIGURE_RULES.checked_scraper(("code", "", 3), {"src_file": "page.py"}, {})
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    "label",
    [
        "x in mm",
        "Time in ps",
        "x / mm",
        "E [V]",
        r"Time in $\mu$s",
        "Frequency in GHz",
        "T / K",
    ],
)
def test_a_unit_outside_parentheses_is_found(label):
    """Nature writes a unit in parentheses."""
    assert FIGURE_RULES.LOOSE_UNIT.search(label)


@pytest.mark.parametrize(
    "label",
    [
        "x (mm)",
        r"$r / \xi$",
        "change in density",
        "phase in the frame of the fluid",
        "Intensity (W/cm$^2$)",
        "Temperature (°C)",
    ],
)
def test_a_label_without_a_loose_unit_passes(label):
    """Words after "in" and a ratio are not units."""
    assert not FIGURE_RULES.LOOSE_UNIT.search(label)


def test_performance_figures_are_current_and_shown():
    """Every drawing's SVG is drawn from its sources as they are, and shown."""
    script = docs_script(FIGURE_SCRIPT)
    sources = sorted(PERFORMANCE_FIGURES.glob("*.tex"))
    assert sources, f"no TikZ source in {PERFORMANCE_FIGURES}"
    page = BACKENDS_PAGE.read_text(encoding="utf-8")
    stale = [
        s.name
        for s in sources
        if not s.with_suffix(".svg").exists()
        or script.DIGEST_COMMENT.format(script.source_digest(s))
        not in s.with_suffix(".svg").read_text(encoding="utf-8")
    ]
    unshown = [s.stem for s in sources if FIGURE_DIRECTIVE.format(s.stem) not in page]
    assert not stale, (
        f"run `uv run python {FIGURE_SCRIPT.relative_to(ROOT)}`: "
        f"no SVG drawn from these sources as they are: {stale}"
    )
    assert not unshown, f"backends.md has no figure directive for {unshown}"


TABLE_CHART_SCRIPT = ROOT / "docs" / "make_table_charts.py"


def collapsed(text, at):
    """Whether a position of a page is inside a <details> element.

    Args:
        text (str): The page.
        at (int): The position.

    Returns:
        bool: True if the last <details> before it is still open there.
    """
    return text.rfind("<details>", 0, at) > text.rfind("</details>", 0, at)


def test_every_chart_marker_draws_and_is_shown(monkeypatch, tmp_path):
    """Every marker on a page has its chart, which draws, shown above its table.

    The page shows the chart and keeps the table, its numbers' only source,
    collapsed under it. A chart is drawn again only when its sources change:
    a second run draws none.
    """
    script = chart_script(monkeypatch)
    marked = sorted(
        (page.relative_to(ROOT / "docs").as_posix(), name)
        for page in DOC_FILES
        if page.is_relative_to(ROOT / "docs")
        for name in script.MARKER_PATTERN.findall(page.read_text(encoding="utf-8"))
    )
    assert marked, "no chart marker found"
    drawn = script.draw_charts(tmp_path, script.DOCS)
    unshown, open_tables = [], []
    for page, name in marked:
        text = (script.DOCS / page).read_text(encoding="utf-8")
        if f":::{{figure}} {script.figure_target(name, page)}\n" not in text:
            unshown.append(name)
        if not collapsed(text, text.index(script.MARKER.format(name))):
            open_tables.append(name)
    assert sorted(drawn) == sorted(name for _, name in marked)
    assert sorted(svg.stem for svg in tmp_path.glob("*.svg")) == sorted(drawn)
    assert not script.draw_charts(tmp_path, script.DOCS), "a current chart redrawn"
    assert not unshown, f"no figure directive for these charts: {unshown}"
    assert not open_tables, f"these tables are not in a <details>: {open_tables}"


def test_a_marker_with_no_chart_stops_the_drawing(monkeypatch, tmp_path):
    """A marker with no chart raises before anything is drawn: the build stops.

    The build's own folders (``_build``...) hold copies, not pages.
    """
    script = chart_script(monkeypatch)
    docs = tmp_path / "docs"
    (docs / "_build").mkdir(parents=True)
    (docs / "page.md").write_text("<!-- chart: nowhere -->\n| a |\n", "utf-8")
    (docs / "_build" / "copy.md").write_text("<!-- chart: copied -->\n", "utf-8")
    figures = tmp_path / "charts"
    with pytest.raises(ValueError, match=r"page\.md: <!-- chart: nowhere -->") as error:
        script.draw_charts(figures, docs)
    assert "copied" not in str(error.value)
    assert not figures.exists()


@pytest.mark.parametrize(
    ("cell", "sides", "ratio"),
    [
        ("1.714 ms", [(1.714, 1.714, 1.714, None)], None),
        ("0.692\u20130.804", [(None, 0.692, 0.804, None)], None),  # a plain range
        ("4.138 [3.860-4.483]", [(4.138, 3.860, 4.483, None)], None),
        ("1.564 [1.463, 2.422]", [(1.564, 1.463, 2.422, None)], None),
        ("6.66 [5.37..7.96]", [(6.66, 5.37, 7.96, None)], None),
        ("10.04 (9.92-10.08)", [(10.04, 9.92, 10.08, None)], None),
        ("1.03 (3.7)", [(1.03, 1.03, 1.03, 3.7)], None),
        ("1.92 (24%)", [(1.92, 1.92, 1.92, 24)], None),
        ("0.158 (split)", [(0.158, 0.158, 0.158, None)], None),
        ("(176.5)", [(176.5, 176.5, 176.5, None)], None),
        ("6.3-6.6 / 1.75", [(None, 6.3, 6.6, None), (1.75, 1.75, 1.75, None)], None),
        ("5.84 → 1.95, 2.99x", [(5.84,) * 3 + (None,), (1.95,) * 3 + (None,)], 2.99),
        ("\u2013", None, None),  # an en dash
        ("not run", None, None),
        ("swaps (309 → 162, 261% spread)", None, None),
    ],
)
def test_table_chart_cells_read_as_documented(monkeypatch, cell, sides, ratio):
    """A table's cell gives the numbers make_table_charts.py's docstring lists."""
    monkeypatch.syspath_prepend(ROOT / "docs")
    script = docs_script(TABLE_CHART_SCRIPT)
    read = script.parse_cell(cell)
    if sides is None:
        assert read is None
    else:
        got = [x for side in read.sides for x in (side.value, side.low, side.high)]
        assert got == pytest.approx([x for side in sides for x in side[:3]])
        asides = [side.aside and side.aside.value for side in read.sides]
        assert asides == [side[3] for side in sides]
        assert (read.ratio.value if read.ratio else None) == ratio


@pytest.mark.parametrize(
    "cell", ["1.0 (2 3)", "1.0 [fast]", "1.0, 2.0", "1.0 ms ms", "1.0-2.0 (3)"]
)
def test_table_chart_cells_that_cannot_be_read_raise(monkeypatch, cell):
    """A drawn cell in no listed form stops the script, not a bar dropped."""
    monkeypatch.syspath_prepend(ROOT / "docs")
    script = docs_script(TABLE_CHART_SCRIPT)
    with pytest.raises(ValueError, match=r"cannot read|not a ratio|square|no bracket"):
        script.parse_cell(cell)


# Bars typed from the tables by hand: (panel, group, series label) to
# (value, low, high). A plain range has no value; two rounds' range has its
# midpoint, opted into by nonlocalchi-metal alone of these.
TYPED_BARS = {
    "nonlocal-chi-solve": (
        30,  # 6 rows: 3 bars in the time panel, 2 in the memory panel
        {
            (0, "1024², 1", "CPU solve"): (3.7, 3.7, 3.7),
            (0, "1024², 1", "Metal solve"): (1.02, 1.02, 1.02),
            (0, "2048², 8", "propagation, a slab"): (0.16, 0.16, 0.16),
            (1, "1024², 2", "CPU solve"): (4.4, 4.4, 4.4),
            (1, "2048², 4", "Metal solve"): (5.6, 5.6, 5.6),
        },
    ),
    "nonlocalchi-metal": (
        48,  # 6 rows, 4 panels, CPU and Metal
        {
            (0, "1024², 1", "CPU solve"): (3.63, 3.54, 3.72),
            (0, "1024², 1", "Metal solve"): (1.23, 1.23, 1.23),
            (1, "1024², 4", "CPU solve"): (0.395, 0.39, 0.40),
            (2, "2048², 2", "Metal solve"): (9.15, 9.0, 9.3),
            (3, "2048², 2", "Metal solve"): (18.8, 17.6, 20.0),
        },
    ),
    "cupy-passes-gain": (
        30,  # the non-blank cells
        {
            (0, "256²", "Lie"): (1.97, 1.97, 1.97),
            (0, "256²", "callbacks off"): (None, 1.43, 1.85),
            (0, "the same, V", "Yoshida"): (9.57, 9.57, 9.57),
            (0, "2048²", "callbacks off"): (2.45, 2.45, 2.45),
            (0, "1 line of 1024", "callbacks off"): (0.90, 0.90, 0.90),
        },
    ),
}


@pytest.mark.parametrize("name", sorted(TYPED_BARS))
def test_table_chart_bars_are_the_tables_numbers(monkeypatch, name):
    """chart_bars gives the numbers a reader reads off the table."""
    monkeypatch.syspath_prepend(ROOT / "docs")
    script = docs_script(TABLE_CHART_SCRIPT)
    chart = script.CHARTS[name]
    table = script.marked_table((script.DOCS / chart.page).read_text("utf-8"), name)
    got = {
        (p, bar.group, bar.series.label): tuple(bar.reading[:3])
        for p, panel in enumerate(
            script.chart_bars(name, chart, script.chart_facets(chart, table))
        )
        for placed in panel
        for bar in placed.bars
    }
    count, typed = TYPED_BARS[name]
    assert len(got) == count
    for key, numbers in typed.items():
        assert got[key] == pytest.approx(numbers), key


def chart_script(monkeypatch):
    """Return make_table_charts.py as a module, bar_charts importable.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's.

    Returns:
        module: The script.
    """
    monkeypatch.syspath_prepend(ROOT / "docs")
    return docs_script(TABLE_CHART_SCRIPT)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("| a |\n", "0 markers"),
        ("<!-- chart: x -->\n| a |\n<!-- chart: x -->\n| a |\n", "2 markers"),
        ("<!-- chart: x -->\n\ntext\n", "no table"),
    ],
)
def test_marked_table_raises_without_one_marked_table(monkeypatch, text, error):
    """A chart's marker is on its page once, a table under it."""
    with pytest.raises(ValueError, match=error):
        chart_script(monkeypatch).marked_table(text, "x")


def test_marker_pattern_finds_what_marked_table_reads(monkeypatch):
    """The test's marker search and the script's agree on padded markers."""
    script = chart_script(monkeypatch)
    text = "  <!-- chart: x -->\t\n| a |\n|---|\n| 1 |\nsee <!-- chart: y -->\n| b |\n"
    assert script.MARKER_PATTERN.findall(text) == ["x"]
    assert script.marked_table(text, "x") == "| a |\n|---|\n| 1 |\n"
    with pytest.raises(ValueError, match="0 markers"):
        script.marked_table(text, "y")


def test_fill_down_raises_on_an_empty_first_label(monkeypatch):
    """A first row with no label has none above it to take."""
    script = chart_script(monkeypatch)
    rows = [{"grid": "1024²"}, {"grid": ""}]
    assert script.fill_down(rows, ("grid",))[1]["grid"] == "1024²"
    with pytest.raises(ValueError, match="first row"):
        script.fill_down(rows[::-1], ("grid",))


def test_aside_raises_unless_its_row_is_exempt(monkeypatch):
    """A cell without its series' aside raises, but in a row the series exempts."""
    script = chart_script(monkeypatch)
    series = script.Series("c", "c", part=script.Part.ASIDE, exempt=("same",))
    assert script.reading({"c": "1.0 (2.0)"}, series, "other", "x").text == "2.0"
    assert script.reading({"c": "1.0"}, series, "same", "x") is None
    with pytest.raises(ValueError, match="x, row 'other', column 'c': no aside"):
        script.reading({"c": "1.0"}, series, "other", "x")


def test_every_chart_figure_has_a_chart_and_an_alt(monkeypatch):
    """Every chart figure on a page names a chart and has an alt text.

    The SVGs are not committed: a figure whose chart is gone shows one left
    in the ignored folder here, and nothing on a fresh clone.
    """
    script = chart_script(monkeypatch)
    figure = re.compile(r"^:::\{figure\} \S*img/charts/(\S+)\.svg\n(.*)$", re.MULTILINE)
    figures = [
        (page.relative_to(ROOT).as_posix(), name, line)
        for page in DOC_FILES
        for name, line in figure.findall(page.read_text(encoding="utf-8"))
    ]
    assert figures, "no chart figure found"
    chartless = [
        f"{page}: {name}" for page, name, _ in figures if name not in script.CHARTS
    ]
    altless = [name for _, name, line in figures if not line.startswith(":alt: ")]
    assert not chartless, f"these chart figures have no chart in CHARTS: {chartless}"
    assert not altless, f"these chart figures have no :alt: line: {altless}"


# ── The ddGPE migration page's metric ───────────────────────────────────────
# relative_difference reads the states from T_STATIONARY on, inside the pump's
# disc: a change anywhere else must not move it.

DDGPE_REFERENCE_SCRIPT = ROOT / "docs" / "make_ddgpe_reference.py"
# Added to one point of fields equal to 1, so the relative difference is it,
# exactly in binary; unitless.
PERTURBATION = 0.5
# Frames one DT_FRAME before T_STATIONARY, at it and after it.
BEFORE, AT, AFTER = range(3)
# (frame, point as a fraction of the grid, expected difference): the centre is
# inside the disc, the corner outside it, and 0.7 along the diagonal is 71.8 um
# out: past PUMP_RADIUS less EDGE_MARGIN grid steps (66.9 um), short of 75 um.
PERTURBED = {
    "inside the disc at t_stationary": (AT, 0.5, PERTURBATION),
    "outside the disc": (AFTER, 0.0, 0.0),
    "in the disc's margin": (AFTER, 0.7, 0.0),
    "before t_stationary": (BEFORE, 0.5, 0.0),
}


@pytest.mark.parametrize("field", ["exciton", "cavity", "reservoir"])
@pytest.mark.parametrize(
    ("frame", "where", "expected"), PERTURBED.values(), ids=PERTURBED
)
def test_the_ddgpe_metric_reads_the_disc_from_t_stationary(
    field, frame, where, expected
):
    """One point changed moves the metric only inside the disc, from t_stationary."""
    script = docs_script(DDGPE_REFERENCE_SCRIPT)
    t = script.T_STATIONARY + script.DT_FRAME * np.array([BEFORE - AT, 0, AFTER - AT])
    shape = (len(t), script.POINTS, script.POINTS)
    theirs = {name: np.ones(shape, dtype=np.complex64) for name in script.FIELDS}
    ours = {name: frames.copy() for name, frames in theirs.items()}
    point = round(where * (script.POINTS - 1))
    ours[field][frame, point, point] += PERTURBATION
    assert script.relative_difference(ours, theirs, t) == expected


# ruff's google convention lets a numpy section ("Parameters" over dashes)
# through, so this is what holds the docstrings to Google style.
NUMPY_SECTIONS = (
    "Parameters|Other Parameters|Returns|Yields|Receives|Raises|Warns|"
    "Warnings|See Also|Notes|References|Examples|Attributes|Methods"
)
# A gallery page's own rST subheadings ("Usage" over dashes) stay allowed.
NUMPY_SECTION = re.compile(
    rf"^[ \t]*({NUMPY_SECTIONS})[ \t]*\n[ \t]*-{{3,}}[ \t]*$", re.MULTILINE
)
PYTHON_DIRS = ("NLSE", "tests", "examples", "benchmarks", "docs")


def test_docstrings_have_no_numpy_sections():
    """No Python source underlines a docstring section numpy's way."""
    offenders = [
        f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, m.start()) + 1}"
        for folder in PYTHON_DIRS
        for path in sorted((ROOT / folder).rglob("*.py"))
        if not any(part in GENERATED for part in path.parts)
        for text in [path.read_text(encoding="utf-8")]
        for m in NUMPY_SECTION.finditer(text)
    ]
    offenders += [
        f"{path.relative_to(ROOT)} cell {i}"
        for path in NOTEBOOKS
        for i, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"])
        if cell["cell_type"] == "code" and NUMPY_SECTION.search("".join(cell["source"]))
    ]
    assert not offenders, "numpy-style sections, use Google's: " + ", ".join(offenders)


def _backends_all() -> set[str]:
    """``NLSE.backends.__all__`` as written, the names appended on import too.

    Read from the source, not imported: CUPYBackend, OpenCLBackend and
    MLXBackend join ``__all__`` only where their library imports.
    """
    tree = ast.parse((ROOT / "NLSE" / "backends" / "__init__.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            names |= {element.value for element in node.value.elts}
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "__all__"
        ):
            names.add(node.args[0].value)
    return names


def test_the_api_reference_lists_every_public_name():
    """docs/api/index.md names everything ``NLSE`` and ``NLSE.backends`` export."""
    import inspect

    import NLSE

    public = {
        name
        for name, value in vars(NLSE).items()
        if not name.startswith("_") and not inspect.ismodule(value)
    }
    text = (ROOT / "docs" / "api" / "index.md").read_text(encoding="utf-8")
    rst = "".join(RST_BLOCK.findall(text))
    listed = set(AUTOSUMMARY_ENTRY.findall(rst)) | set(LISTED_CLASS.findall(text))
    missing = sorted((public | _backends_all()) - listed)
    assert not missing, f"docs/api/index.md does not list {missing}"


# ── Environment variables ───────────────────────────────────────────────────


def _is_environ(node):
    """Whether an AST node is ``os.environ`` or a bare ``environ``."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and node.id == "environ"
    )


def _name_of(node, constants):
    """Return the string a key node holds, a module constant's included, or None.

    Args:
        node (ast.AST): The key read from the environment.
        constants (dict): The module's names assigned a string.

    Returns:
        str or None: The variable's name, None where it is computed.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    elif isinstance(node, ast.Name):
        return constants.get(node.id)
    else:
        return None


def _environ_reads(path):
    """Return the environment variables a module reads, by name.

    A read is ``os.environ.get``, ``.pop``, ``.setdefault``, ``os.environ[...]``,
    ``... in os.environ`` or ``os.getenv``, of a string or of a name assigned a
    string in the module.

    Args:
        path (Path): Python source file.

    Returns:
        set of str: The variables read.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = {
        node.targets[0].id: node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    keys = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            environ_call = func.attr in ENVIRON_METHODS and _is_environ(func.value)
            if (environ_call or func.attr == "getenv") and node.args:
                keys.append(node.args[0])
        elif isinstance(node, ast.Subscript) and _is_environ(node.value):
            keys.append(node.slice)
        elif isinstance(node, ast.Compare) and any(
            _is_environ(c) for c in node.comparators
        ):
            keys.append(node.left)
    return {name for key in keys if (name := _name_of(key, constants))}


def test_every_environment_variable_is_documented():
    """docs/environment.md's variables table has a row for each one NLSE reads."""
    read = {
        name
        for path in sorted((ROOT / "NLSE").rglob("*.py"))
        for name in _environ_reads(path)
    }
    assert {"NLSE_BACKEND", "NLSE_NATIVE_LIB_DIR"} <= read, (
        f"the search found only {sorted(read)}"
    )
    rows = set(VARIABLE_ROW.findall(ENVIRONMENT_PAGE.read_text(encoding="utf-8")))
    missing = sorted(read - rows - UNDOCUMENTED_VARIABLES)
    assert not missing, f"{ENVIRONMENT_PAGE.name} has no row for {missing}"


# ── Links between pages ─────────────────────────────────────────────────────
# A dead fragment does not fail the Sphinx build: the page opens at its top.

# docs/conf.py's myst_heading_anchors: the deepest heading level with an anchor.
HEADING_ANCHOR_LEVEL = 3
# myst_parser.slugs.github_slugify, MyST's default and GitHub's: what is not a
# word character, a CJK ideograph, a hyphen or a space goes, spaces become
# hyphens. Underscores stay, and "a -- b" is "a----b".
SLUG_DROPPED = re.compile(r"[^\w一-鿿\- ]")
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)


def markdown_of(path):
    """Return a page's markdown, a notebook's markdown cells joined.

    Args:
        path (Path): A .md page or a notebook.

    Returns:
        str: The markdown.
    """
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n\n".join(
        "".join(c["source"]) for c in cells if c["cell_type"] == "markdown"
    )


def heading_text(title):
    """Return a heading's text as rendered: no backticks, link text for links.

    Args:
        title (str): The heading's markdown.

    Returns:
        str: Its text.
    """
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    return re.sub(r"[`*]", "", title)


def anchors(path):
    """Return the anchors MyST gives a page's headings.

    Args:
        path (Path): A .md page or a notebook.

    Returns:
        set of str: Each heading's slug, duplicates suffixed -1, -2, ...
    """
    found = set()
    for level, title in HEADING.findall(FENCE.sub("", markdown_of(path))):
        if len(level) > HEADING_ANCHOR_LEVEL:
            continue
        slug = SLUG_DROPPED.sub("", heading_text(title).lower().replace(" ", "-"))
        unique, n = slug, 1
        while unique in found:
            unique, n = f"{slug}-{n}", n + 1
        found.add(unique)
    return found


def relative_links(path):
    """Return a page's links to files of this repository, code left out.

    Args:
        path (Path): A .md page or a notebook.

    Returns:
        list of str: Each link's target, fragment included.
    """
    prose = re.sub(r"`[^`\n]*`", "", FENCE.sub("", markdown_of(path)))
    return [
        target
        for target in LINK.findall(prose)
        if not re.match(r"[a-z][a-z0-9+.-]*:", target)
    ]


@pytest.mark.parametrize(
    "path", [*DOC_FILES, *NOTEBOOKS], ids=lambda p: str(p.relative_to(ROOT))
)
def test_relative_links_resolve(path):
    """Every link to a page here opens that page, at a heading if it names one."""
    dead = []
    for link in relative_links(path):
        target, _, fragment = link.partition("#")
        page = (path.parent / target).resolve() if target else path
        if any(part in GENERATED for part in page.parts):
            continue
        if not page.exists() and page.with_suffix(".md").exists():
            page = page.with_suffix(".md")  # a document name, as in a toctree
        if not page.exists():
            dead.append(f"{link}: no such file")
        elif fragment and page.suffix in (".md", ".ipynb"):
            if fragment not in anchors(page):
                dead.append(f"{link}: no heading of {page.name} has that anchor")
    assert not dead, f"{path.name}: " + "; ".join(dead)


# pyplot names that make or show a figure, or read or set defaults: all that
# code here may call. Drawing goes through the Figure and Axes it made.
PYPLOT_ALLOWED = {
    "subplots",
    "show",
    "close",
    "rc",
    "rcParams",
    "get_backend",
    "cm",
}
# docs/figure_rules.py visits the figures an example leaves open.
PYPLOT_FOR_CHECKER = {"figure", "get_fignums", "switch_backend"}
PYPLOT_MODULES = ("matplotlib.pyplot", "matplotlib.pylab", "pylab")
PYPLOT_ALIAS = "plt"  # the one name pyplot is imported under, so the gate sees it
PLOTTING_DIRS = ("NLSE", "examples", "benchmarks", "docs")
# A notebook cell's IPython line (%config, %%time, !pip): not Python, left out.
MAGIC_LINE = re.compile(r"^[ \t]*[%!].*$", re.MULTILINE)


def pyplot_misuse(tree, allowed=PYPLOT_ALLOWED):
    """Return what a module does with pyplot beyond making and showing figures."""
    found = []
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                found += [
                    f"import {alias.name} as {alias.asname}"
                    for alias in names
                    if alias.name in PYPLOT_MODULES and alias.asname != PYPLOT_ALIAS
                ]
            case ast.ImportFrom(module=module, names=names):
                found += [
                    f"from {module} import {alias.name}"
                    for alias in names
                    if f"{module}.{alias.name}" in PYPLOT_MODULES
                    or module in PYPLOT_MODULES
                ]
            case ast.Attribute(value=ast.Name(id=name), attr=attr) if (
                name == PYPLOT_ALIAS and attr not in allowed
            ):
                found.append(f"{PYPLOT_ALIAS}.{attr}")
            case _:
                continue
    return found


def notebook_code(path):
    """Return a notebook's code cells as one module, their IPython lines blank.

    Args:
        path (Path): The notebook.

    Returns:
        str: The cells' code, in order.
    """
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n".join(
        MAGIC_LINE.sub("", "".join(cell["source"]))
        for cell in cells
        if cell["cell_type"] == "code"
    )


def test_plots_draw_on_their_own_axes():
    """Nothing draws through pyplot's current figure: it may be the solver's."""
    sources = {
        path: path.read_text(encoding="utf-8")
        for folder in PLOTTING_DIRS
        for path in (ROOT / folder).rglob("*.py")
        if not any(part in GENERATED for part in path.parts)
    }
    assert all(
        any(path.is_relative_to(ROOT / folder) for path in sources)
        for folder in PLOTTING_DIRS
    ), "no source found in a folder of PLOTTING_DIRS: it is stale"
    sources |= {path: notebook_code(path) for path in NOTEBOOKS}
    offenders = sorted(
        f"{path.relative_to(ROOT)}: {misuse}"
        for path, code in sources.items()
        for misuse in pyplot_misuse(
            ast.parse(code),
            PYPLOT_ALLOWED | PYPLOT_FOR_CHECKER
            if path == ROOT / "docs" / "figure_rules.py"
            else PYPLOT_ALLOWED,
        )
    )
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize(
    "source",
    [
        "import matplotlib.pyplot as pyplot",
        "from matplotlib import pyplot",
        "from matplotlib.pyplot import plot",
        "import pylab",
        "import matplotlib.pyplot as plt\nplt.plot([0])",
        "import matplotlib.pyplot as plt\nplt.figure()",
    ],
)
def test_the_pyplot_gate_sees_each_way_in(source):
    """An alias, a direct import or pylab cannot carry a drawing call past it."""
    assert pyplot_misuse(ast.parse(source))


def test_the_pyplot_gate_reads_notebook_code_cells(tmp_path):
    """A notebook's code cells go through the gate; its IPython lines do not."""
    cells = [
        {"cell_type": "markdown", "source": "plt.title('x')"},
        {"cell_type": "code", "source": ["%matplotlib inline\n", "import pylab\n"]},
        {"cell_type": "code", "source": ["!pip list\n", "plt.plot([0])\n"]},
    ]
    path = tmp_path / "plots.ipynb"
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    found = pyplot_misuse(ast.parse(notebook_code(path)))
    assert sorted(found) == ["import pylab as None", "plt.plot"]


def test_the_pyplot_gate_reads_code_not_text():
    """A comment or a string naming a pyplot call is not a call."""
    source = 'import matplotlib.pyplot as plt\n# plt.plot\nNOTE = "plt.plot"\n'
    assert not pyplot_misuse(ast.parse(source))
