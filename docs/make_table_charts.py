"""Draw the docs' large tables of numbers as bar charts.

The docs build runs it before it reads a page (a ``builder-inited`` hook in
docs/conf.py). Alone, from anywhere:

    uv run python docs/make_table_charts.py

A chart's numbers are the markdown table right after its marker, the HTML
comment ``<!-- chart: <name> -->`` in the page its CHARTS entry names. The
script reads that table, draws it as the entry says and writes
docs/img/charts/<name>.svg, which git ignores; the page shows the figure, the
table under it in a collapsed ``<details>``. Each SVG records the digest of
its table, this file and docs/bar_charts.py, and is drawn again only when that
digest changes, so a build that changed none reads no chart's page again. A
marker with no chart, or a chart with no marker, raises before anything is
drawn.

How a cell reads (``**`` and backticks dropped first):

- ``1.714 ms``, ``26%``, ``1.16x``: a value; the unit is dropped.
- ``3.54-3.72``, ``0.692-0.804`` (or an en dash): a range, drawn as a bar
  floating from its low end to its high end; a Series with ``midpoint``, for
  a range of two rounds, draws its middle with the range as an error bar.
- ``4.138 [3.860-4.483]``, ``1.564 [1.463, 2.422]``, ``6.66 [5.37..7.96]``,
  ``10.04 (9.92-10.08)``: a value with its range, an error bar.
- ``1.03 (3.7)``, ``1.92 (24%)``: a value and an aside, the number in round
  brackets; a Series reads one or the other (Part).
- ``1.94 (bits differ)``: a value and a note; the note stays in the table.
- ``(176.5)``: a value the page puts in brackets, drawn as one.
- ``0.15 / 0.064``, ``4900 → 4852``: sides, read by their index.
- ``5.84 → 1.95, **2.99x**``: sides and a ratio after the comma (Part.RATIO).
- an en dash, ``-``, ``not run``, ``swaps (...)``: no leading number, no bar.

A bar's label is its number as the table writes it. Anything else in a drawn
cell raises, naming the chart, row and column.
"""

import enum
import math
import os
import pathlib
import re
from itertools import chain
from operator import attrgetter
from typing import NamedTuple

import bar_charts
import matplotlib
import numpy as np
from bar_charts import (
    BAR_FILL,
    CEILING,
    CEILING_WIDTH,
    COLOURS,
    GROUP,
    LABEL_PAD,
    LABEL_SIZE,
    TEXT_WIDTH,
    save_svg,
    style,
)
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, StrMethodFormatter

DOCS = pathlib.Path(__file__).resolve().parent
FIGURES = DOCS / "img" / "charts"
STYLE = pathlib.Path(bar_charts.__file__)
MARKER = "<!-- chart: {} -->"
# A marker is a line of its own; marked_table strips the line the same way.
MARKER_PATTERN = re.compile(r"^[ \t]*<!-- chart: (\S+) -->[ \t]*$", re.MULTILINE)
LOG = "optimization-log.md"  # the page most charts are on, relative to docs/
# A folder of docs/ whose name starts so holds no page: _build, _static...
NO_PAGES = ("_", ".")
PANEL_HEIGHT = 2.5  # inches, a row of panels
LEGEND_HEIGHT = 0.4  # inches, the legend's row above the panels
SLANTED_HEIGHT = 0.9  # inches, added under a row whose group names slant
LOG_SPAN = 10  # a panel whose values span more than this factor goes log
DECADE = 10  # a log axis's base: its bottom is a power of it
LABEL_SLOT = 0.3  # inches, the narrowest bar slot that takes its value above it
CHAR_WIDTH = 0.075  # inches, a character of a small label, for the layout
LABEL_CHAR_WIDTH = 0.055  # inches, a character of a bar's 7 pt value label
SWATCH_WIDTH = 0.6  # inches, a legend entry's swatch and gaps
ROTATION = 40  # degrees, the slant of group names
BASE_ALPHA = 0.3  # fill opacity of a reference bar (before, main, upstream)
BASE_HATCH = "////"  # its hatching, in its series' colour
EDGE_WIDTH = 0.6  # pt, a reference bar's outline
ERROR_WIDTH = 0.8  # pt, an error bar's line
ERROR_CAP = 2  # pt, its caps
BASELINE_WIDTH = 0.8  # pt, the solid line bars of a ratio grow from
LOG_FLOOR = 2  # the lowest bar of a log axis stands this factor above its bottom
MIDDLE = 0.5  # the fraction of the way across that is the middle
SHORT_BAR = 0.025  # of a ratio axis's span: a bar from 1 this short gets a stroke
SHORT_STROKE = 2.0  # pt, the stroke marking a short bar's value
RATIO_FORMAT = "{:.2f}"  # a ratio the script works out, the tables' 2 decimals
NEUTRAL = "dimgray"  # a legend's series swatch where colour is the row's
SWEEP_STEPS = 5  # an ordered sweep's colours run step0 to step5
VIRIDIS_SPAN = 0.9  # of viridis, its yellow end left out (too pale on white)
# Okabe and Ito's colour-blind-safe set (https://jfly.uni-koeln.de/color/),
# for series that are not backends, and viridis for ordered settings. One
# key, one colour, on every chart.
PALETTE = {
    **COLOURS,
    "grey": "#999999",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    **{
        f"step{i}": matplotlib.colormaps["viridis"](i / SWEEP_STEPS * VIRIDIS_SPAN)
        for i in range(SWEEP_STEPS + 1)
    },
}
CPU_GPU = ("CPU solve", "CUDA solve")
CPU_METAL = ("CPU solve", "Metal solve")
# Ordered settings take the sweep's colours: tiles of rows, VkFFT's
# coalescedMemory in bytes, grids.
TILES = {1: "step0", 8: "step2", 16: "step3", 32: "step4"}
COALESCED = (("8 B", "step0"), ("16 B", "step1"), ("32 B", "step3"), ("64 B", "step5"))
GRIDS = (("1024²", "step0"), ("2048²", "step2"), ("4096²", "step4"))
ROOFLINE_COLUMNS = 2  # panels a row of a roofline chart
# Between the sides of a cell, and before the ratio that may end it.
SIDE_SEPARATOR = re.compile(r" (?:→|->|/) ")
RATIO_SEPARATOR = ", "
NUMBER = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
RANGE = rf"(?P<low>{NUMBER})\s*(?:-|\u2013|\.\.)\s*(?P<high>{NUMBER})"
SIDE = re.compile(
    rf"(?:\((?P<bracketed>{NUMBER})\)|{RANGE}|(?P<value>{NUMBER}))"
    r"\s*(?P<unit>ms|%|x)?"
    r"(?:\s*\((?P<round>[^)]*)\)|\s*\[(?P<square>[^\]]*)\])?"
)
BRACKET_RANGE = re.compile(
    rf"(?P<low>{NUMBER})\s*(?:-|\u2013|\.\.|,)\s*(?P<high>{NUMBER})\s*(?:ms|%|x)?"
)
ASIDE = re.compile(rf"(?P<value>{NUMBER})\s*(?P<unit>ms|%|x)?")
LEADING_NUMBER = re.compile(r"^\(?[-+]?\d")


class Part(enum.Enum):
    """Which number of a cell a series draws."""

    VALUE = "the side's value, its range an error bar"
    ASIDE = "the number in round brackets after the side's value"
    RATIO = "the ratio after the comma, or a lone side in x or without a unit"


class Reading(NamedTuple):
    """One number of a cell, as a bar draws it."""

    value: float | None  # None for a plain range: a bar from low to high
    low: float  # the range's ends, or the value twice
    high: float
    unit: str  # "ms", "%", "x" or ""
    aside: "Reading | None"  # the number in round brackets after it
    text: str  # the number as the table writes it: the bar's label


class Cell(NamedTuple):
    """A cell's numbers: its sides and the ratio that may end it."""

    sides: tuple
    ratio: Reading | None


class Series(NamedTuple):
    """Bars from one column: one a group."""

    column: str  # the table's header; a repeated one gets " (2)", " (3)"...
    label: str  # the legend's entry; empty for none, as a lone ratio's
    colour: str = ""  # a PALETTE key; empty takes the row's (Chart.colour_by)
    base: bool = False  # the reference side (before, main, upstream): hatched
    part: Part = Part.VALUE
    side: int = 0  # which of the cell's sides
    spread: str = ""  # a column holding the value's range, an error bar
    midpoint: bool = False  # a plain range is two rounds: its middle, an error bar
    reference: str = ""  # a column drawn over this one's: reference / this, from 1
    exempt: tuple = ()  # groups whose cell has no aside, so no bar, by design


class Panel(NamedTuple):
    """One quantity, on its own axes."""

    series: tuple  # of Series; one, labelled by the pivot, under a pivot
    ylabel: str  # with its unit
    title: str = ""
    baseline: float = 0  # where the bars start: 1 for a ratio
    ceiling: float | None = None  # a dashed line, such as CEILING


class Chart(NamedTuple):
    """How one table is drawn."""

    page: str  # relative to docs/
    groups: tuple  # the columns that name a group of bars
    panels: tuple  # of Panel
    facet: str = ""  # a column whose values each take a column of panels
    pivot: str = ""  # a column whose values are the series, coloured by name
    colour_by: str = ""  # a column whose first word colours the row's bars
    columns: int = 1  # panels a row, where there is no facet
    facet_format: str = ""  # a facet's title, "{}" its value; empty for the rule


def roofline(page_columns):
    """Return the chart of a roofline table: each backend at each grid.

    Args:
        page_columns (set): Its optional columns it has, of "range" and
            "dispatch".

    Returns:
        Chart: Step time, then each ceiling's share, a bar a backend.
    """
    spread = "range" if "range" in page_columns else ""
    shares = (
        ("memory", "memory bandwidth"),
        ("flops", "FP32 flops"),
        ("sin+cos+exp", "sin+cos+exp"),
    )
    panels = (
        Panel((Series("step", "", spread=spread),), "ms", "One step"),
        *(
            Panel((Series(column, ""),), "% of the ceiling", title, ceiling=CEILING)
            for column, title in shares
        ),
    )
    if "dispatch" in page_columns:
        panels = (
            *panels,
            Panel(
                (Series("dispatch", ""),),
                "% of the step",
                "Dispatch: a 64² step over this one",
            ),
        )
    else:
        pass  # this run did not time the dispatch
    return Chart(LOG, ("grid",), panels, pivot="backend", columns=ROOFLINE_COLUMNS)


def before_after(before, after, ylabel, colour="", labels=("before", "after")):
    """Return the panel of a before-and-after pair of columns.

    Args:
        before (str): The reference column, hatched.
        after (str): The changed column.
        ylabel (str): The quantity and its unit.
        colour (str): A PALETTE key; empty for the row's (Chart.colour_by).
        labels (tuple): The two legend entries.

    Returns:
        Panel: The pair.
    """
    return Panel(
        (
            Series(before, labels[0], colour, base=True),
            Series(after, labels[1], colour),
        ),
        ylabel,
    )


def sides(column, labels, colours, ylabel, title):
    """Return the panel of a column whose cells hold two sides, "a / b".

    Args:
        column (str): The column.
        labels (tuple): The sides' legend entries.
        colours (tuple): Their PALETTE keys.
        ylabel (str): The quantity and its unit.
        title (str): The panel's title.

    Returns:
        Panel: A bar a side.
    """
    return Panel(
        tuple(
            Series(column, label, colour, side=i)
            for i, (label, colour) in enumerate(zip(labels, colours, strict=True))
        ),
        ylabel,
        title,
    )


def ratios(columns, ylabel, title=""):
    """Return the panel of ratio columns, the bars growing from 1.

    Args:
        columns (tuple): (column, legend entry, PALETTE key) a series.
        ylabel (str): What over what.
        title (str): The panel's title.

    Returns:
        Panel: A bar a column, a line at 1.
    """
    return Panel(
        tuple(
            Series(column, label, colour, part=Part.RATIO)
            for column, label, colour in columns
        ),
        ylabel,
        title,
        baseline=1,
    )


def relative_to(reference, columns, ylabel):
    """Return the panel of columns each drawn as a reference column over it.

    Args:
        reference (str): The column every other is compared with.
        columns (tuple): (column, legend entry, PALETTE key) a series.
        ylabel (str): What over what.

    Returns:
        Panel: A bar a column, growing from 1, above 1 where it is faster.
    """
    return Panel(
        tuple(
            Series(column, label, colour, reference=reference)
            for column, label, colour in columns
        ),
        ylabel,
        baseline=1,
    )


def two_rounds(chart):
    """Return a chart whose plain ranges are each two rounds of one reading.

    Args:
        chart (Chart): The chart.

    Returns:
        Chart: The same, every series drawing a range's middle, with the
        range as an error bar.
    """
    return chart._replace(
        panels=tuple(
            panel._replace(
                series=tuple(one._replace(midpoint=True) for one in panel.series)
            )
            for panel in chart.panels
        )
    )


CHARTS = {
    "nonlocal-chi-solve": Chart(
        "how-to/nonlocal-chi.md",
        ("N², f",),
        (
            Panel(
                (
                    Series("chi_map s / solve", "CPU solve", "CPU", part=Part.ASIDE),
                    Series("chi_map s / solve", "Metal solve", "MLX"),
                    Series("propagation s / slab", "propagation, a slab", "grey"),
                ),
                "s",
                "A chi_map solve; a slab's propagation",
            ),
            Panel(
                (
                    Series("peak memory GB", "CPU solve", "CPU", part=Part.ASIDE),
                    Series("peak memory GB", "Metal solve", "MLX"),
                ),
                "GB",
                "The run's peak memory",
            ),
        ),
    ),
    "roofline-9b685c3": roofline(set()),
    "roofline-63d6378": roofline({"range", "dispatch"}),
    "roofline-4ed7e5b": roofline({"range", "dispatch"}),
    "roofline-67d5b6e": roofline(set()),
    "roofline-ed35283": roofline({"range", "dispatch"}),
    "roofline-3700df4-m3-max": roofline({"range", "dispatch"}),
    "roofline-3700df4-rtx-3050": roofline({"range", "dispatch"}),
    "upstream-m3-max": Chart(
        LOG,
        ("grid", "splitting"),
        (
            Panel(
                (
                    Series("upstream CPU", "upstream CPU", "CPU", base=True),
                    Series("CPU", "CPU", "CPU"),
                    Series("upstream CL", "upstream CL", "CL", base=True),
                    Series("CL", "CL", "CL"),
                    Series("MLX (Metal)", "MLX (Metal)", "MLX"),
                ),
                "ms a step",
            ),
        ),
    ),
    "upstream-rtx-3050": Chart(
        LOG,
        ("grid", "splitting"),
        (
            Panel(
                (
                    Series("upstream CPU", "upstream CPU", "CPU", base=True),
                    Series("CPU", "CPU", "CPU"),
                    Series("upstream GPU", "upstream GPU", "CUPY", base=True),
                    Series("CUPY", "CUPY", "CUPY"),
                ),
                "ms a step",
            ),
        ),
    ),
    "strang-merge-3d": Chart(
        LOG,
        ("grid",),
        (
            before_after(
                "unmerged", "merged", "ms a step", labels=("unmerged", "merged")
            ),
        ),
        facet="backend",
        colour_by="backend",
    ),
    "ddgpe-noise": Chart(
        LOG,
        ("backend", "grid, batch"),
        (
            before_after(
                "base ms", "branch ms", "ms, add_noise", labels=("base", "branch")
            ),
            before_after(
                "share", "share (2)", "% of a noisy step", labels=("base", "branch")
            ),
        ),
        facet="machine",
        colour_by="backend",
    ),
    "nonlocalchi-coarse": Chart(
        LOG,
        ("beam", "N²", "f"),
        (
            Panel(
                (
                    Series("run s", "run", "blue"),
                    Series("chi_map / solve s", "chi_map, a solve", "orange"),
                    Series("propagation / slab s", "propagation, a slab", "grey"),
                ),
                "s",
                "Time",
            ),
            Panel((Series("peak GB", "", "purple"),), "GB", "Peak memory"),
            Panel(
                (
                    Series("L2", "relative L2", "green"),
                    Series("phase rad", "largest phase difference, rad", "sky"),
                ),
                "against f = 1",
                "The output against f = 1",
            ),
        ),
    ),
    "nonlocalchi-metal": two_rounds(
        Chart(
            LOG,
            ("N²", "f"),
            (
                Panel(
                    (
                        Series("CPU s / solve", "CPU solve", "CPU"),
                        Series("Metal s / solve", "Metal solve", "MLX"),
                    ),
                    "s",
                    "A solve",
                ),
                sides(
                    "first solve s, CPU / Metal",
                    CPU_METAL,
                    ("CPU", "MLX"),
                    "s",
                    "The first solve",
                ),
                sides("run s, CPU / Metal", CPU_METAL, ("CPU", "MLX"), "s", "The run"),
                sides(
                    "peak GB, CPU / Metal",
                    CPU_METAL,
                    ("CPU", "MLX"),
                    "GB",
                    "Peak memory",
                ),
            ),
            columns=2,
        )
    ),
    "nonlocalchi-weak-27a46d3": Chart(
        LOG,
        ("power",),
        (
            Panel(
                (
                    Series("CPU run s", "CPU solve", "CPU"),
                    Series("Metal run s, 0a0bb78", "Metal, 0a0bb78", "MLX", base=True),
                    Series("Metal run s, 27a46d3", "Metal, 27a46d3", "MLX"),
                ),
                "s, a run",
            ),
            sides(
                "last solve s, CPU / Metal at 27a46d3",
                ("CPU solve", "Metal, 27a46d3"),
                ("CPU", "MLX"),
                "s, the last solve",
                "",
            ),
        ),
        facet="f",
    ),
    "nonlocalchi-weak-cfced2b": Chart(
        LOG,
        ("power",),
        (
            before_after(
                "Metal run s, 27a46d3",
                "Metal run s, cfced2b",
                "s, a run",
                "MLX",
                ("Metal, 27a46d3", "Metal, cfced2b"),
            ),
            sides(
                "last solve s, CPU / Metal at cfced2b",
                ("CPU solve", "Metal, cfced2b"),
                ("CPU", "MLX"),
                "s, the last solve",
                "",
            ),
        ),
        facet="f",
    ),
    "nonlocalchi-cuda": two_rounds(
        Chart(
            LOG,
            ("N²", "f"),
            (
                Panel(
                    (
                        Series("CPU s / solve", "CPU solve", "CPU"),
                        Series("CUDA s / solve", "CUDA solve", "CUPY"),
                    ),
                    "s",
                    "A solve",
                ),
                sides(
                    "first solve s, CPU / CUDA",
                    CPU_GPU,
                    ("CPU", "CUPY"),
                    "s",
                    "The first solve",
                ),
                sides("run s, CPU / CUDA", CPU_GPU, ("CPU", "CUPY"), "s", "The run"),
                sides(
                    "propagation s / slab, CPU / CUDA",
                    CPU_GPU,
                    ("CPU", "CUPY"),
                    "s",
                    "A slab's propagation",
                ),
                sides(
                    "host peak GB, CPU / CUDA",
                    CPU_GPU,
                    ("CPU", "CUPY"),
                    "GB",
                    "Host peak memory",
                ),
                sides(
                    "card peak MiB, CPU / CUDA",
                    CPU_GPU,
                    ("CPU", "CUPY"),
                    "MiB",
                    "Card peak memory",
                ),
            ),
            columns=2,
        )
    ),
    "fft-libraries-ryzen": Chart(
        LOG,
        ("",),
        (
            Panel(
                (
                    Series("scipy 1.18.1", "scipy 1.18.1", "grey", base=True),
                    Series("ducc0 0.42.0 wheel", "ducc0 0.42.0 wheel", "green"),
                    Series("mkl_fft 2.4.0", "mkl_fft 2.4.0", "orange"),
                    Series("pyfftw 0.15.1", "pyfftw 0.15.1", "purple"),
                ),
                "ms, fft2 + ifft2",
            ),
            Panel(
                tuple(
                    Series(column, label, colour, part=Part.ASIDE)
                    for column, label, colour in (
                        ("ducc0 0.42.0 wheel", "ducc0 0.42.0 wheel", "green"),
                        ("mkl_fft 2.4.0", "mkl_fft 2.4.0", "orange"),
                        ("pyfftw 0.15.1", "pyfftw 0.15.1", "purple"),
                    )
                ),
                "scipy's time over the library's",
                baseline=1,
            ),
        ),
    ),
    "fftw-native": Chart(
        LOG,
        ("",),
        (
            *(
                Panel(
                    (
                        Series(f"{machine}, scipy {scipy}", "scipy", "grey", base=True),
                        Series(f"{machine}, FFTW t={threads}", "FFTW", "CPU"),
                    ),
                    "ms, fft2 + ifft2",
                    title,
                )
                for machine, scipy, threads, title in (
                    ("Ryzen", "1.18.1", 8, "Ryzen 3 4100, 8 threads"),
                    ("M3 Max", "1.18.0", 16, "M3 Max, 16 threads"),
                )
            ),
            Panel(
                tuple(
                    Series(column, label, colour, part=Part.ASIDE)
                    for column, label, colour in (
                        ("Ryzen, FFTW t=8", "Ryzen 3 4100", "vermilion"),
                        ("M3 Max, FFTW t=16", "M3 Max", "blue"),
                    )
                ),
                "scipy's time over FFTW's",
                baseline=1,
            ),
        ),
    ),
    "cpu-blocking-tuned": Chart(
        LOG,
        ("grid", "dtype"),
        (
            before_after(
                "unblocked", "as tuned", "ms a step", "CPU", ("unblocked", "as tuned")
            ),
        ),
        facet="machine",
    ),
    "colmove": Chart(
        LOG,
        ("machine, grid, layout",),
        (
            relative_to(
                "today",
                (
                    ("pad 128 B", "pad 128 B", "sky"),
                    ("numba tiles of 16", "numba, tiles of 16", "grey"),
                    ("C, today's order", "C, today's order", TILES[1]),
                    ("C, tiles of 16", "C, tiles of 16", TILES[16]),
                ),
                "today's move over the variant's",
            ),
        ),
    ),
    "cpu-pad-sweep": Chart(
        LOG,
        ("grid", "layout"),
        (
            relative_to(
                "0",
                tuple(
                    (pad, f"pad {pad} B", f"step{i}")
                    for i, pad in enumerate(("64", "128", "256", "384", "512"), 1)
                ),
                "pad 0's move over the pad's",
            ),
        ),
        facet="machine",
    ),
    "cpu-pad-duel": Chart(
        LOG,
        ("grid",),
        (
            Panel(
                (
                    Series("unblocked", "unblocked", "grey", base=True),
                    Series("blocked", "blocked", "CPU"),
                    Series("blocked padded", "blocked padded", "sky"),
                ),
                "ms a step",
            ),
        ),
        facet="machine",
    ),
    "cpu-native-step": Chart(
        LOG,
        ("grid",),
        (
            ratios(
                (
                    ("U", "unblocked (U)", "grey"),
                    ("B1", "native, row by row (B1)", TILES[1]),
                    ("B8", "native, tiles of 8 (B8)", TILES[8]),
                    ("B16", "native, tiles of 16 (B16)", TILES[16]),
                ),
                "over numba's step N",
            ),
        ),
        facet="machine",
    ),
    "cpu-gather-tile": Chart(
        LOG,
        ("grid",),
        (
            Panel(
                (
                    Series("numba", "numba", "grey"),
                    Series("C row by row", "C row by row", TILES[1]),
                    Series("tiles of 8", "tiles of 8", TILES[8]),
                    Series("16", "tiles of 16", TILES[16]),
                    Series("32", "tiles of 32", TILES[32]),
                ),
                "µs, the gather",
            ),
        ),
        facet="machine",
    ),
    "cpu-tuned-native": Chart(
        LOG,
        ("grid",),
        (
            before_after(
                "before",
                "after",
                "ms a step",
                "CPU",
                ("before (6904d53)", "after (native step)"),
            ),
        ),
        facet="machine",
    ),
    "cpu-column-pass": Chart(
        LOG,
        ("grid", "dtype", "split"),
        (before_after("before", "after", "ms a step", "CPU"),),
    ),
    "cpu-store-ab": Chart(
        LOG,
        ("grid",),
        (
            before_after("main", "patch", "ms a step", "CPU", ("main", "patch")),
            ratios((("gain", "", "CPU"),), "main over patch"),
        ),
    ),
    "cpu-pool-wake": Chart(
        LOG,
        ("grid",),
        (before_after("before", "after", "µs a step", "CPU"),),
        facet="machine",
    ),
    "chi-kernel-profile": Chart(
        LOG,
        ("1 thread, 1024², ms",),
        tuple(
            Panel(
                tuple(
                    Series(column, label, colour, part=part, exempt=("unchanged",))
                    for column, label, colour in (
                        ("M3 Max c64", "M3 Max, complex64", "blue"),
                        ("M3 Max c128", "M3 Max, complex128", "sky"),
                        ("Ryzen 4100 c64", "Ryzen 3 4100, complex64", "vermilion"),
                        ("Ryzen 4100 c128", "Ryzen 3 4100, complex128", "orange"),
                    )
                ),
                ylabel,
                title,
            )
            for part, ylabel, title in (
                (Part.VALUE, "ms", "The kernel, or what removing a piece saves"),
                (Part.ASIDE, "% of the kernel", "That saving's share"),
            )
        ),
    ),
    "chi-kernel-gain": Chart(
        LOG,
        ("cell",),
        (
            ratios(
                (
                    ("gain", "main over patched", "blue"),
                    ("main again", "main over main", "grey"),
                ),
                "ratio of the times",
            ),
        ),
        facet="machine, threads",
        facet_format="{} threads",
    ),
    **{
        name: Chart(
            LOG,
            ("cell",),
            (
                ratios(
                    (
                        ("march", "march", "blue"),
                        ("lto", "lto", "vermilion"),
                        ("fftwn", "fftwn", "green"),
                        ("all", "all", "purple"),
                    ),
                    "over main's step",
                ),
            ),
        )
        for name in ("builds-m3-max", "builds-ryzen")
    },
    "cl-rk4-stage": Chart(
        LOG,
        ("solver", "grid"),
        (
            before_after("before", "after", "ms a step", "CL"),
            ratios((("gain [range]", "", "CL"),), "before over after"),
        ),
    ),
    "cl-two-vectors": Chart(
        LOG,
        ("grid",),
        (
            before_after(
                "grid (2)", "two vectors", "ms a step", "CL", ("grid", "two vectors")
            ),
            ratios((("gain [range]", "", "CL"),), "grid over two vectors"),
        ),
        facet="device",
    ),
    "cl-typed-arguments": Chart(
        LOG,
        ("form",),
        tuple(
            ratios(
                tuple(
                    (column, grid, colour)
                    for column, (grid, colour) in zip(columns, GRIDS, strict=True)
                ),
                "branch over main",
                title,
            )
            for title, columns in (
                ("M3 Max", ("M3 Max 1024²", "2048²", "4096²")),
                ("RTX 3050", ("RTX 3050 1024²", "2048² (2)", "4096² (2)")),
            )
        ),
    ),
    "mlx-coupled-batch": Chart(
        LOG,
        ("run", "splitting"),
        (before_after("main", "patched", "ms a step", "MLX", ("main", "patched")),),
        facet="grid",
    ),
    "mlx-tuner-batch": Chart(
        LOG,
        ("grid", "batch"),
        (
            Panel(
                tuple(Series(column, column, colour) for column, colour in COALESCED),
                "ms a step a member",
            ),
        ),
    ),
    "mlx-setting": Chart(
        LOG,
        ("grid",),
        (
            Panel(
                (
                    *(Series(column, column, colour) for column, colour in COALESCED),
                    Series("VkFFT's own", "VkFFT's own", "grey"),
                ),
                "ms a step",
            ),
        ),
    ),
    "mlx-rk4-native": Chart(
        LOG,
        ("form (steps)",),
        (before_after("MLX", "native", "ms a member-step", "MLX", ("MLX", "native")),),
    ),
    "mlx-two-vectors": Chart(
        LOG,
        ("case",),
        (
            ratios(
                tuple((grid, grid, colour) for grid, colour in GRIDS),
                "grid over two vectors",
            ),
        ),
    ),
    "ddgpe-drive": Chart(
        LOG,
        ("grid, batch", "steps", "field"),
        (before_after("main", "branch", "ms a step", labels=("main", "branch")),),
        facet="backend",
        colour_by="backend",
    ),
    "cupy-store-callback": Chart(
        LOG,
        ("grid",),
        (
            Panel(
                (
                    Series("no callback", "no callback", "grey"),
                    Series("propagator", "propagator", "sky"),
                    Series("both", "both", "CUPY"),
                ),
                "ms a step",
            ),
            ratios(
                (
                    ("both / none", "both over no callback", "grey"),
                    ("both / propagator", "both over propagator", "sky"),
                ),
                "speed-up",
            ),
        ),
    ),
    "rabi-coupled": Chart(
        LOG,
        ("backend, scheme", "grid"),
        (
            before_after("before", "after", "ms a step"),
            ratios((("gain [range]", "", ""),), "before over after"),
        ),
        colour_by="backend, scheme",
    ),
    "cupy-batched": Chart(
        LOG,
        ("solver, method", "N"),
        (
            Panel(
                tuple(
                    Series(
                        f"batch {b}",
                        f"batch {b}, {label}",
                        colour,
                        base=side == 0,
                        side=side,
                    )
                    for b, colour in (("4", "step0"), ("8", "step2"), ("16", "step4"))
                    for side, label in ((0, "old"), (1, "new"))
                ),
                "ms a step",
            ),
            ratios(
                tuple(
                    (f"batch {b}", f"batch {b}, new", colour)
                    for b, colour in (("4", "step0"), ("8", "step2"), ("16", "step4"))
                ),
                "old over new",
            ),
        ),
    ),
    "cupy-passes-gain": Chart(
        LOG,
        ("cell",),
        (
            ratios(
                (
                    ("Lie", "Lie", "blue"),
                    ("Strang", "Strang", "sky"),
                    ("Yoshida", "Yoshida", "green"),
                    ("callbacks off", "callbacks off", "grey"),
                ),
                "cuFFT path over the passes",
            ),
        ),
    ),
    "cupy-real-space": Chart(
        LOG,
        ("cell",),
        (
            Panel(
                (
                    Series("base", "base", "CUPY", base=True),
                    Series("tile", "tile", "sky"),
                    Series("tile + real space", "tile + real space", "CUPY"),
                ),
                "µs a step",
            ),
            ratios((("base → both", "", "CUPY"),), "base over both"),
        ),
    ),
    "cupy-shared-rows": Chart(
        LOG,
        ("shared",),
        (
            ratios(
                (
                    ("base/final", "callbacks on, base / final", "blue"),
                    ("ac62b46", "callbacks on, base / ac62b46", "vermilion"),
                    ("callbacks off: base/final", "callbacks off, base / final", "sky"),
                    ("ac62b46 (2)", "callbacks off, base / ac62b46", "orange"),
                ),
                "base's step over the commit's",
            ),
        ),
    ),
    "cupy-python-cost": Chart(
        LOG,
        ("run",),
        (
            Panel(
                (
                    Series("no callback: wall", "no callback, wall", "blue"),
                    Series("host", "no callback, host", "sky"),
                    Series("no-op callback: wall", "no-op callback, wall", "vermilion"),
                    Series("host (2)", "no-op callback, host", "orange"),
                ),
                "µs a step",
            ),
        ),
    ),
}


def marked_table(text, name):
    """Return the table after a chart's marker.

    Args:
        text (str): The page.
        name (str): The chart's name.

    Returns:
        str: The table's lines, a newline after each.

    Raises:
        ValueError: The page has no such marker, or no table under it.
    """
    lines = text.splitlines(keepends=True)
    marker = MARKER.format(name)
    starts = [i for i, line in enumerate(lines) if line.strip(" \t\n") == marker]
    if len(starts) != 1:
        raise ValueError(f"{len(starts)} markers {marker!r}, not one")
    else:
        start = starts[0] + 1
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    if end == start:
        raise ValueError(f"no table after {marker!r}")
    else:
        return "".join(lines[start:end])


def cells(line):
    """Return a table row's cells, stripped of padding and of ** and backticks.

    Args:
        line (str): The row, between its outer pipes.

    Returns:
        list: Its cells, as str.
    """
    return [
        c.strip().replace("**", "").replace("`", "")
        for c in line.strip().strip("|").split("|")
    ]


def unique_headers(headers):
    """Return the headers, a repeated one numbered from its second time.

    Args:
        headers (list): The header row's cells.

    Returns:
        tuple: Each header, or "<header> (n)" where it is its n-th.
    """
    seen = {}
    out = []
    for header in headers:
        seen[header] = seen.get(header, 0) + 1
        out.append(header if seen[header] == 1 else f"{header} ({seen[header]})")
    return tuple(out)


def table_rows(table):
    """Return a table's rows as dicts keyed by header.

    Args:
        table (str): The table, from marked_table.

    Returns:
        list: A dict a body row, header to cell.
    """
    header, _rule, *body = table.splitlines()
    headers = unique_headers(cells(header))
    return [dict(zip(headers, cells(line), strict=True)) for line in body]


def fill_down(rows, columns):
    """Fill empty cells of label columns from the row above, as a reader does.

    Args:
        rows (list): The table's rows, from table_rows.
        columns (tuple): The label columns.

    Returns:
        list: The rows, the empty label cells filled.

    Raises:
        ValueError: The first row leaves a label empty, with none above it.
    """
    out = []
    for row in rows:
        filled = dict(row)
        for column in columns:
            if filled[column]:
                pass  # its own label
            elif out:
                filled[column] = out[-1][column]
            else:
                raise ValueError(f"the first row has no {column!r} to fill down")
        out.append(filled)
    return out


def split_top(text, separator):
    """Split text at a separator, but not inside brackets.

    Args:
        text (str): A cell.
        separator (str): What to split at.

    Returns:
        list: The pieces.
    """
    pieces, depth, start, i = [], 0, 0, 0
    while i < len(text):
        match text[i]:
            case "(" | "[":
                depth += 1
            case ")" | "]":
                depth -= 1
            case _ if depth == 0 and text.startswith(separator, i):
                pieces.append(text[start:i])
                start = i + len(separator)
                i = start
                continue
            case _:
                pass  # inside brackets, or not the separator
        i += 1
    pieces.append(text[start:])
    return pieces


def bracket_range(content, value):
    """Read a bracket after a value: a range, an aside or a note.

    Args:
        content (str): What the brackets hold.
        value (float): The value before them.

    Returns:
        tuple: (low, high, aside): the range's ends, or the value twice; the
        aside's Reading, or None.

    Raises:
        ValueError: The bracket holds numbers that are neither.
    """
    if match := BRACKET_RANGE.fullmatch(content):
        return float(match["low"]), float(match["high"]), None
    elif match := ASIDE.fullmatch(content):
        aside = float(match["value"])
        number = Reading(aside, aside, aside, match["unit"] or "", None, match["value"])
        return value, value, number
    elif re.search(r"[A-Za-z]", content):
        return value, value, None  # a note, such as "(split)": it stays in the table
    else:
        raise ValueError(f"cannot read the bracket ({content})")


def parse_side(text):
    """Read one side of a cell.

    Args:
        text (str): The side.

    Returns:
        Reading: Its value (None for a plain range), range, unit and aside.

    Raises:
        ValueError: The side is not one of the forms the module lists.
    """
    side = text.strip()
    match = SIDE.fullmatch(side)
    if match is None:
        raise ValueError(f"cannot read {text!r}")
    elif match["low"] is None:
        number = match["value"] or match["bracketed"]
        value = low = high = float(number)
    elif match["round"] is None and match["square"] is None:
        number = side[match.start("low") : match.end("high")]
        value, low, high = None, float(match["low"]), float(match["high"])
    else:
        raise ValueError(f"a range takes no bracket after it: {text!r}")
    aside = None
    if match["round"] is not None:
        low, high, aside = bracket_range(match["round"], value)
    elif match["square"] is not None:
        spread = BRACKET_RANGE.fullmatch(match["square"])
        if spread is None:
            raise ValueError(f"square brackets hold a range, not {text!r}")
        else:
            low, high = float(spread["low"]), float(spread["high"])
    else:
        pass  # a bare value or range
    if value is not None:
        low, high = min(low, value), max(high, value)
    else:
        pass  # a plain range: its ends are the bar
    return Reading(value, low, high, match["unit"] or "", aside, number)


def parse_cell(text):
    """Read a cell, or return None if it holds no number to draw.

    Args:
        text (str): The cell, from cells.

    Returns:
        Cell | None: Its sides and ratio; None for a cell that does not open
        with a number, such as a dash or "not run".

    Raises:
        ValueError: What follows the last comma is not a ratio.
    """
    if not LEADING_NUMBER.match(text):
        return None
    else:
        *head, last = split_top(text, RATIO_SEPARATOR)
    ratio = None
    if head:
        ratio = parse_side(last)
        text = RATIO_SEPARATOR.join(head)
        if ratio.unit != "x":
            raise ValueError(f"{last!r} after a comma is not a ratio")
        else:
            pass  # sides, then their ratio
    else:
        pass  # no ratio after a comma
    sides = tuple(parse_side(side) for side in SIDE_SEPARATOR.split(text))
    return Cell(sides, ratio)


def pick(cell, part, index):
    """Return the reading a series draws from a cell.

    Args:
        cell (Cell): The cell.
        part (Part): Which of its numbers.
        index (int): Which of its sides.

    Returns:
        Reading: The value and its range.

    Raises:
        ValueError: The cell has no such part.
    """
    sides, ratio = cell
    side = sides[index]
    match part:
        case Part.VALUE:
            return side
        case Part.ASIDE if side.aside is not None:
            return side.aside
        case Part.RATIO if ratio is not None:
            return ratio
        case Part.RATIO if len(sides) == 1 and side.unit in ("x", ""):
            return side
        case _:
            raise ValueError(f"no {part.name.lower()} in the cell")


def cell_reading(text, series, group):
    """Return the reading a series draws from one cell, or None for no bar.

    Args:
        text (str): The cell.
        series (Series): The series.
        group (str): The row's group, which its exemptions name.

    Returns:
        Reading | None: The number; None for a cell without one, or a cell
        the series exempts from its aside.

    Raises:
        ValueError: The cell cannot be read as the series asks.
    """
    cell = parse_cell(text)
    if cell is None:
        return None
    elif (
        series.part is Part.ASIDE
        and group in series.exempt
        and cell.sides[series.side].aside is None
    ):
        return None  # no aside here, as the series says
    else:
        value = pick(cell, series.part, series.side)
    if value.value is None and series.midpoint:
        return value._replace(value=(value.low + value.high) * MIDDLE)
    else:
        return value


def relative(reference, value):
    """Return a reference reading over a value, a ratio without a range.

    Args:
        reference (Reading | None): The reference cell's number.
        value (float | None): The compared cell's value; None for a range.

    Returns:
        Reading: reference / value, labelled to RATIO_FORMAT.

    Raises:
        ValueError: Either is a plain range, or the reference has no number.
    """
    if reference is None or reference.value is None or value is None:
        raise ValueError("a ratio needs two values, not a range or a blank")
    else:
        ratio = reference.value / value
    return Reading(ratio, ratio, ratio, "x", None, RATIO_FORMAT.format(ratio))


def reading(row, series, group, name):
    """Return the reading a series draws from a row, or None for no bar.

    Args:
        row (dict): The row.
        series (Series): The series.
        group (str): The row's group.
        name (str): The chart's, for an error's message.

    Returns:
        Reading | None: The number, its range from the spread column if the
        series names one, over the reference column if it names one.

    Raises:
        ValueError: A cell cannot be read as the series asks.
    """
    try:
        value = cell_reading(row[series.column], series, group)
        if value is None:
            return None
        elif series.spread:
            low, high = parse_side(row[series.spread])[1:3]
            value = value._replace(low=low, high=high)
        elif series.reference:
            reference = cell_reading(row[series.reference], series, group)
            value = relative(reference, value.value)
        else:
            pass  # the cell's own number and range
    except (ValueError, IndexError) as error:
        where = f"{name}, row {group!r}, column {series.column!r}"
        raise ValueError(f"{where}: {error}") from error
    else:
        return value


def chart_digest(table):
    """Return the sha256 of a chart's sources: its table, this file, the style.

    Args:
        table (str): The table, from marked_table.

    Returns:
        str: The hex digest.
    """
    return bar_charts.digest(
        table.encode(),
        pathlib.Path(__file__).read_bytes(),
        STYLE.read_bytes(),
    )


def figure_target(name, page):
    """Return the path a page's figure directive gives a chart's SVG.

    Args:
        name (str): The chart.
        page (str): The page, relative to docs/.

    Returns:
        str: The SVG's path relative to the page's folder.
    """
    svg = FIGURES / f"{name}.svg"
    return pathlib.Path(os.path.relpath(svg, (DOCS / page).parent)).as_posix()


class Bar(NamedTuple):
    """One bar, placed."""

    x: float
    group: str  # the row's group cells, joined by ", "
    slot: int  # its series' place in the panel, the legend's order
    reading: Reading
    colour: str  # a PALETTE key
    series: Series


class Placed(NamedTuple):
    """A panel's bars in one facet."""

    bars: list  # of Bar
    slots: int  # its series, so bars a group


def unique(values):
    """Return values without repeats, in the order they first come.

    Args:
        values (iterable): Hashable values.

    Returns:
        tuple: Each value once.
    """
    return tuple(dict.fromkeys(values))


def group_key(groups, row):
    """Return the cells naming a row's group.

    Args:
        groups (tuple): The columns that name a group.
        row (dict): The row.

    Returns:
        tuple: Its cells in those columns.
    """
    return tuple(row[column] for column in groups)


def panel_series(pivot, series, rows):
    """Return a panel's series: its own, or one a pivot value.

    Args:
        pivot (str): The chart's pivot column, or empty.
        series (tuple): The panel's Series; one, the template, under a pivot.
        rows (list): The rows it draws.

    Returns:
        tuple: Its Series; under a pivot each is labelled and coloured by its
        value.
    """
    if not pivot:
        return series
    else:
        return tuple(
            series[0]._replace(label=value, colour=value)
            for value in unique(row[pivot] for row in rows)
        )


def bar_colour(colour, colour_by, row):
    """Return the PALETTE key of a bar: its series', or its row's.

    Args:
        colour (str): The series' key, or empty.
        colour_by (str): The column whose first word colours a row.
        row (dict): The bar's row.

    Returns:
        str: The key.
    """
    if colour:
        return colour
    else:
        return re.split(r"[\s,]", row[colour_by], maxsplit=1)[0]


def panel_bars(name, chart, series, rows):
    """Place a panel's bars: one a series in each group, none where missing.

    Args:
        name (str): The chart's name, for an error's message.
        chart (Chart): The chart.
        series (tuple): The panel's Series.
        rows (list): The rows of its facet.

    Returns:
        Placed: Its Bars.
    """
    keys = unique(group_key(chart.groups, row) for row in rows)
    series = panel_series(chart.pivot, series, rows)
    width = GROUP / len(series)
    centre = (len(series) - 1) * MIDDLE
    bars = []
    for row in rows:
        key = group_key(chart.groups, row)
        group = ", ".join(key)
        for slot, one in enumerate(series):
            if chart.pivot and row[chart.pivot] != one.label:
                continue
            else:
                value = reading(row, one, group, name)
            if value is not None:
                x = keys.index(key) + (slot - centre) * width
                colour = bar_colour(one.colour, chart.colour_by, row)
                bars.append(Bar(x, group, slot, value, colour, one))
            else:
                pass  # a missing cell: its slot stays empty
    return Placed(bars, len(series))


def chart_facets(chart, table):
    """Return a table's rows, label cells filled down, by facet.

    Args:
        chart (Chart): How the table is drawn.
        table (str): The table, from marked_table.

    Returns:
        dict: Each facet's rows by its value; one, "", without a facet.
    """
    labels = tuple(
        column
        for column in (*chart.groups, chart.facet, chart.pivot, chart.colour_by)
        if column
    )
    facets = {}
    for row in fill_down(table_rows(table), labels):
        facets.setdefault(row[chart.facet] if chart.facet else "", []).append(row)
    return facets


def chart_bars(name, chart, facets):
    """Return every bar of a chart, nothing drawn.

    Args:
        name (str): The chart's name, for an error's message.
        chart (Chart): How to draw it.
        facets (dict): Its rows by facet, from chart_facets.

    Returns:
        list: A list a panel, of a Placed a facet.
    """
    return [
        [panel_bars(name, chart, panel.series, rows) for rows in facets.values()]
        for panel in chart.panels
    ]


def is_log(row):
    """Whether a row of panels spans more than LOG_SPAN, and so goes log.

    Args:
        row (list): Each of its facets' Placed.

    Returns:
        bool: True for a log axis.
    """
    ends = [end for one in row for bar in one.bars for end in bar.reading[1:3]]
    return bool(ends) and min(ends) > 0 and max(ends) / min(ends) > LOG_SPAN


def bar_bottom(baseline, row):
    """Return where a row of panels' bars start, and whether it is log.

    Args:
        baseline (float): The panel's baseline: 0, or 1 for a ratio.
        row (list): Each of its facets' Placed.

    Returns:
        tuple: (bottom, log): on a log axis the baseline if it has one, else
        the power of DECADE at least LOG_FLOOR under the lowest bar; on a
        linear one the baseline.
    """
    if not is_log(row):
        return baseline, False
    elif baseline:
        return baseline, True
    else:
        lowest = min(bar.reading.low for one in row for bar in one.bars)
        return DECADE ** math.floor(math.log(lowest / LOG_FLOOR, DECADE)), True


def row_span(baseline, row):
    """Return the lowest and highest a row of panels reaches.

    Args:
        baseline (float): Where its bars grow from.
        row (list): Each of its facets' Placed.

    Returns:
        tuple: (lowest, highest) of the bars' ends and the baseline.
    """
    ends = [end for one in row for bar in one.bars for end in bar.reading[1:3]]
    return min(*ends, baseline), max(*ends, baseline)


class Look(NamedTuple):
    """How a panel's bars are drawn, worked out from its whole row."""

    width: float  # a bar's width, in groups
    log: bool  # whether the axis is log
    slanted: bool  # whether the group names slant
    bottom: float  # where bars start: the baseline, or a log axis's bottom
    labelled: bool  # whether every bar has its value above it
    baseline: float  # where the bars grow from: 1 labels the bars near it anyway
    ceiling: float | None  # a dashed line, or None
    span: tuple  # (lowest, highest) of the row's bars and baseline


def is_short(value, look):
    """Whether a ratio bar is too short to see, so marked by a stroke.

    Args:
        value (float | None): The bar's value; None for a plain range.
        look (Look): Its panel's look.

    Returns:
        bool: True for a bar of a ratio panel, growing from 1, shorter than
        SHORT_BAR of the axis's span.
    """
    low, high = look.span
    if look.baseline != 1 or value is None:
        return False
    elif look.log:
        return abs(math.log(value)) <= SHORT_BAR * math.log(high / low)
    else:
        return abs(value - 1) <= SHORT_BAR * (high - low)


def draw_series(ax, bars, look):
    """Draw one series' bars, their error bars and their value labels.

    A plain range floats from its low end to its high end; any other bar
    grows from the look's bottom.

    Args:
        ax (Axes): The panel.
        bars (list): The series' Bars.
        look (Look): The panel's look.
    """
    colours = [PALETTE[bar.colour] for bar in bars]
    base = bars[0].series.base
    readings = [bar.reading for bar in bars]
    starts = [look.bottom if r.value is not None else r.low for r in readings]
    ends = [r.value if r.value is not None else r.high for r in readings]
    drawn = ax.bar(
        [bar.x for bar in bars],
        np.subtract(ends, starts),
        look.width,
        bottom=starts,
        color=[to_rgba(c, BASE_ALPHA) for c in colours] if base else colours,
        edgecolor=colours,
        linewidth=EDGE_WIDTH if base else 0,
        hatch=BASE_HATCH if base else None,
    )
    ranged = [
        b
        for b in bars
        if b.reading.value is not None and b.reading.low < b.reading.high
    ]
    if ranged:
        ax.errorbar(
            [bar.x for bar in ranged],
            [bar.reading.value for bar in ranged],
            yerr=np.array(
                [
                    [b.reading.value - b.reading.low for b in ranged],
                    [b.reading.high - b.reading.value for b in ranged],
                ]
            ),
            fmt="none",
            ecolor="black",
            elinewidth=ERROR_WIDTH,
            capsize=ERROR_CAP,
        )
    else:
        pass  # no error bar in this series
    if look.labelled:
        ax.bar_label(
            drawn,
            labels=[r.text for r in readings],
            fontsize=LABEL_SIZE,
            padding=LABEL_PAD,
        )
    else:
        mark_short_bars(ax, bars, colours, look)


def mark_short_bars(ax, bars, colours, look):
    """Mark the value of each bar too short to see with a stroke its width.

    Labels would pile up in a narrow slot; the table holds the digits.

    Args:
        ax (Axes): The panel.
        bars (list): The series' Bars.
        colours (list): Each bar's colour.
        look (Look): The panel's look.
    """
    short = [
        (bar, colour)
        for bar, colour in zip(bars, colours, strict=True)
        if is_short(bar.reading.value, look)
    ]
    if short:
        ax.hlines(
            [bar.reading.value for bar, _ in short],
            [bar.x - look.width / 2 for bar, _ in short],
            [bar.x + look.width / 2 for bar, _ in short],
            colors=[colour for _, colour in short],
            linewidth=SHORT_STROKE,
        )
    else:
        pass  # every bar of the series shows


def group_names(groups, rows, slanted):
    """Return a facet's group names, one line a column, or one line if slanted.

    Args:
        groups (tuple): The columns that name a group.
        rows (list): The facet's rows.
        slanted (bool): Whether the names slant.

    Returns:
        list: The names, in the groups' order.
    """
    joiner = ", " if slanted else "\n"
    return [joiner.join(key) for key in unique(group_key(groups, r) for r in rows)]


def is_slanted(groups, facets, widths):
    """Whether the group names, upright, would be wider than a facet's panel.

    Args:
        groups (tuple): The columns that name a group.
        facets (dict): Each facet's rows, by value.
        widths (list): Each facet's panel width, inches.

    Returns:
        bool: True if the chart slants every name.
    """
    for rows, width in zip(facets.values(), widths, strict=True):
        names = group_names(groups, rows, False)
        widest = max(len(line) for name in names for line in name.splitlines())
        if widest * CHAR_WIDTH * len(names) > width:
            return True
        else:
            pass  # this facet's names fit upright
    return False


def facet_title(facet, form, value):
    """Return a facet's title.

    Args:
        facet (str): The facet column.
        form (str): The chart's facet_format, or empty.
        value (str): The facet's value.

    Returns:
        str: The value in the chart's form; else, a bare number named by
        its column; else the value.
    """
    if form:
        return form.format(value)
    elif re.fullmatch(NUMBER, value):
        return f"{facet} = {value}"
    else:
        return value


class Layout(NamedTuple):
    """What every row of panels shares, worked out from the whole chart."""

    names: list  # each facet's group names
    titles: list  # each facet's title, over the top row
    widths: list  # each facet's panel width, inches
    counts: list  # each facet's number of groups
    slanted: bool  # whether the group names slant


def draw_panel(ax, bars, look, names):
    """Draw one panel: its bars, group names, lines and look.

    Args:
        ax (Axes): The panel's axes.
        bars (list): Its Bars, from panel_bars.
        look (Look): How its axis, bars and lines are drawn.
        names (list): Its group names, from group_names.
    """
    if look.log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        pass  # linear
    for slot in sorted(unique(bar.slot for bar in bars)):
        draw_series(ax, [bar for bar in bars if bar.slot == slot], look)
    ax.set_xticks(
        range(len(names)),
        names,
        rotation=ROTATION if look.slanted else 0,
        ha="right" if look.slanted else "center",
        rotation_mode="anchor",
        fontsize="small",
    )
    if look.baseline:
        ax.axhline(look.baseline, color="black", linewidth=BASELINE_WIDTH)
    else:
        pass  # the bars start at the axis
    if look.ceiling is not None:
        ax.axhline(
            look.ceiling, color="tab:gray", linewidth=CEILING_WIDTH, linestyle="--"
        )
    else:
        pass  # no ceiling on this quantity
    style(ax)


def legend_entries(colour_by, bars):
    """Return the legend: a swatch a series, and a backend under colour_by.

    The series come in their panels' order, as the bars are given.

    Args:
        colour_by (str): The column whose first word colours a row, or empty.
        bars (list): Every Bar of the chart, a panel's bars in slot order.

    Returns:
        dict: Label to Patch.
    """
    entries = {}
    for bar in (bar for bar in bars if bar.series.label):
        colour = NEUTRAL if colour_by else PALETTE[bar.colour]
        entries.setdefault(bar.series.label, swatch(colour, bar.series.base))
    if colour_by:
        for key in unique(bar.colour for bar in bars):
            entries[key] = swatch(PALETTE[key], False)
    else:
        pass  # the series' swatches carry the colours
    return entries


def swatch(colour, base):
    """Return a legend swatch drawn as a bar of a series.

    Args:
        colour: The swatch's colour.
        base (bool): Whether it is a reference series' (hatched).

    Returns:
        Patch: The swatch.
    """
    if base:
        return Patch(
            facecolor=to_rgba(colour, BASE_ALPHA),
            edgecolor=colour,
            linewidth=EDGE_WIDTH,
            hatch=BASE_HATCH,
        )
    else:
        return Patch(facecolor=colour)


def legend_columns(labels):
    """Return how many legend entries fit a row of the page's width.

    Args:
        labels (list): The entries' labels.

    Returns:
        int: Entries a row.
    """
    entry = max(len(label) for label in labels) * CHAR_WIDTH + SWATCH_WIDTH
    return max(1, min(len(labels), int(TEXT_WIDTH // entry)))


def chart_grid(chart, counts, slanted):
    """Return the panels' axes: a row a panel and a column a facet, or wrapped.

    Args:
        chart (Chart): The chart.
        counts (list): Each facet's number of groups.
        slanted (bool): Whether the group names slant, which takes height.

    Returns:
        tuple: (Figure, 2D array of Axes). The figure is not pyplot's: drawing
        a chart leaves pyplot's figures as they were.
    """
    if chart.facet:
        shape = (len(chart.panels), len(counts))
    else:
        shape = (math.ceil(len(chart.panels) / chart.columns), chart.columns)
    row = PANEL_HEIGHT + (SLANTED_HEIGHT if slanted else 0)
    fig = Figure(
        figsize=(TEXT_WIDTH, LEGEND_HEIGHT + shape[0] * row), layout="constrained"
    )
    axes = fig.subplots(
        *shape,
        squeeze=False,
        sharey="row" if chart.facet else False,
        width_ratios=counts if chart.facet else None,
    )
    return fig, axes


def is_labelled(bars, slot):
    """Whether a facet's bar slots are wide enough for their value labels.

    Args:
        bars (list): The panel's Bars in the facet.
        slot (float): A bar's slot, inches.

    Returns:
        bool: True if the widest label fits its slot, level.
    """
    texts = [len(bar.reading.text) for bar in bars]
    return bool(texts) and slot >= max(LABEL_SLOT, max(texts) * LABEL_CHAR_WIDTH)


def draw_row(axes, panel, row, layout, first):
    """Draw one quantity in every facet, on one y scale.

    Args:
        axes (list): The row's Axes, one a facet.
        panel (Panel): The quantity.
        row (list): Each facet's Placed, from chart_bars.
        layout (Layout): What the chart's rows share.
        first (bool): Whether this is the top row, titled by its facets.
    """
    bottom, log = bar_bottom(panel.baseline, row)
    span = row_span(panel.baseline, row)
    for f, (ax, placed) in enumerate(zip(axes, row, strict=True)):
        slot = layout.widths[f] / layout.counts[f] * GROUP / placed.slots
        look = Look(
            width=BAR_FILL * GROUP / placed.slots,
            log=log,
            slanted=layout.slanted,
            bottom=bottom,
            labelled=is_labelled(placed.bars, slot),
            baseline=panel.baseline,
            ceiling=panel.ceiling,
            span=span,
        )
        draw_panel(ax, placed.bars, look, layout.names[f])
        title = [layout.titles[f]] if layout.titles[f] and first else []
        ax.set_title(
            ": ".join([*title, panel.title] if panel.title else title),
            fontsize="medium",
        )
        if f == 0:
            ax.set_ylabel(panel.ylabel)
        else:
            pass  # the row shares its y axis and label
    if log and not panel.baseline:
        axes[-1].set_ylim(bottom=bottom)  # once every facet's bars set the top
    else:
        pass  # the margins set it


def chart_layout(chart, facets):
    """Return what a chart's rows of panels share.

    Args:
        chart (Chart): The chart.
        facets (dict): Its rows by facet, from chart_facets.

    Returns:
        Layout: Group names, titles, widths, counts and slant.
    """
    counts = [
        len(unique(group_key(chart.groups, r) for r in rows))
        for rows in facets.values()
    ]
    if chart.facet:
        widths = [TEXT_WIDTH * count / sum(counts) for count in counts]
        titles = [facet_title(chart.facet, chart.facet_format, v) for v in facets]
    else:
        widths = [TEXT_WIDTH / chart.columns]
        titles = [""]
    slanted = is_slanted(chart.groups, facets, widths)
    names = [group_names(chart.groups, rows, slanted) for rows in facets.values()]
    return Layout(names, titles, widths, counts, slanted)


def draw_chart(name, chart, table):
    """Draw one table as its chart says.

    Args:
        name (str): The chart's name, for an error's message.
        chart (Chart): How to draw it.
        table (str): The table, from marked_table.

    Returns:
        Figure: The chart, to save.
    """
    facets = chart_facets(chart, table)
    bars = chart_bars(name, chart, facets)
    layout = chart_layout(chart, facets)
    fig, axes = chart_grid(chart, layout.counts, layout.slanted)
    for p, (panel, row) in enumerate(zip(chart.panels, bars, strict=True)):
        row_axes = axes[p] if chart.facet else [axes.flat[p]]
        draw_row(row_axes, panel, row, layout, p == 0)
    for ax in axes.flat[len(chart.panels) :] if not chart.facet else ():
        ax.set_visible(False)
    ordered = [
        bar
        for row in bars
        for bar in sorted(
            chain.from_iterable(one.bars for one in row), key=attrgetter("slot")
        )
    ]
    entries = legend_entries(chart.colour_by, ordered)
    fig.legend(
        list(entries.values()),
        list(entries),
        loc="outside upper center",
        ncols=legend_columns(list(entries)),
        frameon=False,
        fontsize="small",
    )
    return fig


def chart_markers(docs):
    """Return every chart marker on the pages of a docs folder.

    Args:
        docs (Path): The folder. Its folders whose name starts with a NO_PAGES
            prefix are skipped.

    Returns:
        set: (page relative to docs, chart name) pairs.
    """
    pages = (
        page
        for page in docs.rglob("*.md")
        if not any(
            part.startswith(NO_PAGES) for part in page.relative_to(docs).parent.parts
        )
    )
    return {
        (page.relative_to(docs).as_posix(), name)
        for page in pages
        for name in MARKER_PATTERN.findall(page.read_text(encoding="utf-8"))
    }


def unmatched_markers(markers):
    """Return the markers with no chart and the charts with no marker.

    Args:
        markers (set): (page, chart name) pairs, from chart_markers.

    Returns:
        list: One line each; empty when every marker has its chart.
    """
    charted = {(chart.page, name) for name, chart in CHARTS.items()}
    return [
        *(
            f"{page}: {MARKER.format(name)} has no chart in CHARTS"
            for page, name in sorted(markers - charted)
        ),
        *(
            f"{page}: CHARTS[{name!r}] has no marker there"
            for page, name in sorted(charted - markers)
        ),
    ]


def draw_charts(figures, docs):
    """Draw each chart whose SVG was not drawn from its sources as they are.

    Args:
        figures (Path): The folder of the SVGs, made if missing.
        docs (Path): The folder of the pages.

    Returns:
        list: The charts drawn, in CHARTS' order; empty if all were current.

    Raises:
        ValueError: A marker has no chart, a chart has no marker, or a table
            has a cell its chart cannot read.
    """
    unmatched = unmatched_markers(chart_markers(docs))
    if unmatched:
        raise ValueError("\n".join(unmatched))
    figures.mkdir(parents=True, exist_ok=True)
    drawn = []
    for name, chart in CHARTS.items():
        table = marked_table((docs / chart.page).read_text(encoding="utf-8"), name)
        svg = figures / f"{name}.svg"
        source = chart_digest(table)
        if svg.exists() and source in svg.read_text(encoding="utf-8"):
            continue
        save_svg(draw_chart(name, chart, table), svg, source)
        drawn.append(name)
    return drawn


def main():
    """Draw the charts of docs/ into docs/img/charts that are not current."""
    draw_charts(FIGURES, DOCS)


if __name__ == "__main__":
    main()
