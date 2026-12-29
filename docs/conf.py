"""Sphinx configuration for the NLSE documentation.

Built with MyST, so every narrative page stays markdown rather than being
rewritten as reStructuredText, and the tutorial notebook is a page like any
other. The API pages are autosummary stubs of what ``api/index.md`` lists,
imported on the backend NLSE picks on the build machine (CuPy, then MLX, then
CPU, unless ``NLSE_BACKEND`` is set; the gallery imports the package anyway);
the look follows JAX's site, sphinx-book-theme with Google docstrings. The
bar charts of the pages' tables are drawn before any page is read.

Maths is handled in one place for every kind of page. That is not a detail:
under the previous toolchain markdown and notebooks went through different
renderers with different delimiters, and the tutorial published every one of
its formulas as LaTeX source for as long as the page existed.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

from docutils import nodes

ROOT = Path(__file__).resolve().parent.parent
# sphinx-gallery imports the figure scraper by name.
sys.path.insert(0, str(ROOT / "docs"))

# The benchmark examples read this and take a short sweep, so the gallery
# can show the graph they draw without the build taking minutes on it.
os.environ.setdefault("NLSE_DOCS_BUILD", "1")

# Where sphinx-gallery reads the examples and writes their pages, from docs/.
EXAMPLES_DIR = "../examples"
GALLERY_DIR = "auto_examples"
# Lines of a code block above which a page shows it folded (owner, 2026-12-05:
# "collapse large code sections by default").
FOLDED_CODE_LINES = 50
# The languages of what a page printed, sphinx-gallery's and myst-nb's: never folded.
OUTPUT_LANGUAGES = frozenset({"none", "myst-ansi"})
# Draws the charts of the tables marked <!-- chart: name --> into docs/img/charts/.
TABLE_CHARTS = ROOT / "docs" / "make_table_charts.py"


def drop_pages_of_deleted_examples(examples: Path, gallery: Path) -> None:
    """Delete what sphinx-gallery wrote for an example that is gone.

    The page of an example deleted or renamed since is a document in no
    toctree, which fails the build under ``-W``. Its images go with it.

    Args:
        examples (Path): Directory of the example scripts.
        gallery (Path): Directory sphinx-gallery writes the pages to.
    """
    for script in sorted(gallery.glob("*.py")):
        if (examples / script.name).exists():
            continue
        stem = re.escape(script.stem)
        written = re.compile(rf"{stem}\.|sphx_glr_{stem}_(\d+|thumb)\.")
        for leftover in sorted(gallery.rglob("*")):
            if written.match(leftover.name):
                leftover.unlink()


drop_pages_of_deleted_examples(
    ROOT / "docs" / EXAMPLES_DIR, ROOT / "docs" / GALLERY_DIR
)


def draw_table_charts(app) -> None:
    """Draw the charts of the pages' marked tables, before any page is read.

    The SVGs are not committed. The script draws only the charts whose table,
    script or style changed, so the pages showing the others are not read
    again, and it raises on a marker with no chart: the build stops, with or
    without ``-W``. A child process keeps its matplotlib settings out of the
    gallery's.

    Args:
        app (sphinx.application.Sphinx): The build.
    """
    subprocess.run([sys.executable, str(TABLE_CHARTS)], check=True)


def fold_long_code(app, doctree) -> None:
    """Fold a page's long code blocks: each opens on a click, in HTML.

    Runs when the page is read, before sphinx-gallery's post-transform
    replaces its code blocks; other builders drop the raw HTML.

    Args:
        app (sphinx.application.Sphinx): The build.
        doctree (docutils.nodes.document): The page, just read.
    """
    for block in list(doctree.findall(nodes.literal_block)):
        lines = block.astext().count("\n") + 1
        if (
            lines <= app.config.folded_code_lines
            or block.get("language") in OUTPUT_LANGUAGES
        ):
            continue
        summary = f"<details><summary>Code, {lines} lines</summary>"
        # Not replace_self, which copies the block's classes and ids onto the
        # first node: Sphinx would then wrap the opening tag alone in a div.
        block.parent.replace(
            block,
            [
                nodes.raw("", summary, format="html"),
                block,
                nodes.raw("", "</details>", format="html"),
            ],
        )


def setup(app) -> None:
    """Connect this file's hooks to the build.

    Args:
        app (sphinx.application.Sphinx): The build.
    """
    # A config value of the environment: changing it reads every page again.
    app.add_config_value("folded_code_lines", FOLDED_CODE_LINES, "env")
    app.connect("builder-inited", draw_table_charts)
    app.connect("doctree-read", fold_long_code)


project = "NLSE"
author = "Tangui Aladjidi"
copyright = "2026, Tangui Aladjidi"

# Read from the package rather than repeating it. tests/test_packaging.py
# holds __init__.py and pyproject.toml to the same string.
_version = re.search(
    r'__version__\s*=\s*"([^"]+)"',
    (ROOT / "NLSE" / "__init__.py").read_text(encoding="utf-8"),
)
release = version = _version.group(1)

extensions = [
    "myst_nb",  # markdown and notebook pages, and brings in myst_parser
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",  # the Google docstrings ruff enforces
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    # Writes .nojekyll into the build. GitHub Pages otherwise runs the
    # output through Jekyll, which drops every directory beginning with
    # an underscore -- _static and _images, so the site would deploy
    # with no stylesheet, no MathJax and no figures.
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
]

# The gallery runs the examples and keeps the figures they produced, rather
# than figures committed months ago. An example runs again when its source
# changes; run_stale_examples=True runs them all. CI passes plot_gallery=0 and
# runs none: it takes the pages docs/push_gallery.sh pushed.
sphinx_gallery_conf = {
    "examples_dirs": EXAMPLES_DIR,
    "gallery_dirs": GALLERY_DIR,
    # sphinx-gallery's default pattern runs only plot_* files: every example
    # runs. The benchmark sweeps read NLSE_DOCS_BUILD and take a short range.
    "filename_pattern": r".*",
    "ignore_pattern": r"_output\.py|_twa\.py|_figures\.py|_fluid_time\.py|_held_fluid\.py",
    # A figure that breaks Nature's rules fails the build. The name, not the
    # function, or Sphinx cannot pickle the configuration.
    "image_scrapers": ("figure_rules.checked_scraper",),
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    # (True, "html5") writes an mp4 through ffmpeg. The alternative, jshtml,
    # embeds every frame as base64 inside the page, and matplotlib drops the
    # frames past its animation.embed_limit, 20 MB (commit 7eb968f5: 78 MB for
    # one animation of the tutorial notebook).
    "matplotlib_animations": (True, "html5"),
    "thumbnail_size": (400, 280),
    # A block that ends in legend() or suptitle() would print the object returned.
    "ignore_repr_types": r"matplotlib",
}

# dollarmath is what makes $...$ and $$...$$ work in markdown *and* in the
# notebook, through one renderer. amsmath covers align/gather environments.
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "attrs_inline",
]
myst_heading_anchors = 3

# The tutorial ships with its outputs and is not re-run at build time: it
# takes minutes and needs a GPU to be interesting.
nb_execution_mode = "off"

autosummary_generate = True
# The default class template tabulates members as NLSE.NLSE.<name>, which
# autosummary cannot import: the class has the package's name.
templates_path = ["_templates"]
# The solvers document their arguments in __init__ and inherit out_field.
autoclass_content = "both"
autodoc_default_options = {"members": True, "inherited-members": True}
# Defaults as written: __BACKEND__ would show the build machine's backend.
autodoc_preserve_defaults = True
autodoc_typehints = "description"
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    # A second inventory: docs.scipy.org timed out from the CI runners, and one
    # unreachable inventory is a warning, which -W makes the build's failure.
    "scipy": (
        "https://docs.scipy.org/doc/scipy/",
        (None, "https://scipy.github.io/devdocs/objects.inv"),
    ),
}

# GitHub draws a file's lines with script, so linkcheck finds no "L26" anchor
# in a blob page and reports every line link broken. The page itself, and so
# the pinned commit and the file, is still checked. A PDF's "page=42" is read
# by the viewer, not an anchor of the file: five such links read as broken on
# 2026-12-09.
linkcheck_anchors_ignore_for_url = [
    r"https://github\.com/[^/]+/[^/]+/blob/",
    r".*\.pdf$",
]

# myst-nb registers .ipynb as a source suffix, and sphinx-gallery writes one
# next to every .rst it generates, so Sphinx sees two candidate documents
# per example. The notebooks are downloads, not pages.
exclude_patterns = [
    "_build",
    "auto_examples/**/*.ipynb",
    "auto_examples/*.ipynb",
]

html_theme = "sphinx_book_theme"
html_title = f"NLSE {version}"
html_static_path = ["_static"]
html_css_files = ["gallery.css"]

# MathJax is served from here, not from a CDN, and that is the point rather
# than a detail: a <script> pointed at someone else's host runs whatever that
# host decides to serve in the browser of everyone who reads these pages. The
# entry this replaced was polyfill.io, which was sold in 2024 and began
# serving malware. See _static/mathjax/VENDORED.md for the version and how to
# update it. Sphinx would otherwise load MathJax from jsdelivr.
mathjax_path = "mathjax/tex-mml-chtml.js"
html_theme_options = {
    "repository_url": "https://github.com/taladjidi/NLSE",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
}

suppress_warnings = ["myst.header"]
