"""Draw the docs' large tables of numbers as bar charts.

Run from anywhere:

    uv run python docs/make_table_charts.py

A chart's numbers are the markdown table right after its marker, the HTML
comment ``<!-- chart: <name> -->`` in the page its CHARTS entry names. The
script reads that table, draws it as the entry says and writes
docs/img/charts/<name>.svg; the page shows the figure, the table under it in
a collapsed ``<details>``. Each SVG records the digest of its table, this file
and docs/bar_charts.py, which tests/test_docs.py checks.

How a cell reads (``**`` and backticks dropped first):

- ``1.714 ms``, ``26%``, ``1.16x``: a value; the unit is dropped.
- ``3.54-3.72``, ``0.692-0.804`` (or an en dash): a range, drawn at its middle (the median of
  the two readings it spans) with the range as an error bar.
- ``4.138 [3.860-4.483]``, ``1.564 [1.463, 2.422]``, ``6.66 [5.37..7.96]``,
  ``10.04 (9.92-10.08)``: a value with its range, an error bar.
- ``1.03 (3.7)``, ``1.92 (24%)``: a value and an aside, the number in round
  brackets; a Series reads one or the other (Part).
- ``1.94 (bits differ)``: a value and a note; the note stays in the table.
- ``(176.5)``: a value the page puts in brackets, drawn as one.
- ``0.15 / 0.064``, ``4900 → 4852``: sides, read by their index.
- ``5.84 → 1.95, **2.99x**``: sides and a ratio after the comma (Part.RATIO).
- an en dash, ``-``, ``not run``, ``swaps (...)``: no leading number, no bar.

Anything else in a drawn cell raises, naming the chart, row and column.
"""

import enum
import math
import os
import pathlib
import re
from typing import NamedTuple

import bar_charts
import matplotlib.pyplot as plt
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
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, StrMethodFormatter

DOCS = pathlib.Path(__file__).resolve().parent
FIGURES = DOCS / "img" / "charts"
STYLE = pathlib.Path(bar_charts.__file__)
MARKER = "<!-- chart: {} -->"
MARKER_PATTERN = re.compile(r"^<!-- chart: (\S+) -->$", re.MULTILINE)
PANEL_HEIGHT = 2.5  # inches, a row of panels
LEGEND_HEIGHT = 0.4  # inches, the legend's row above the panels
SLANTED_HEIGHT = 0.9  # inches, added under a row whose group names slant
LOG_SPAN = 10  # a panel whose values span more than this factor goes log
LABEL_SLOT = 0.3  # inches, the narrowest bar slot that takes its value above it
CHAR_WIDTH = 0.075  # inches, a character of a small label, for the layout
SWATCH_WIDTH = 0.6  # inches, a legend entry's swatch and gaps
ROTATION = 40  # degrees, the slant
BASE_ALPHA = 0.3  # fill opacity of a reference bar (before, main, upstream)
BASE_HATCH = "////"  # its hatching, in its series' colour
EDGE_WIDTH = 0.6  # pt, a reference bar's outline
ERROR_WIDTH = 0.8  # pt, an error bar's line
ERROR_CAP = 2  # pt, its caps
BASELINE_WIDTH = 0.8  # pt, the solid line bars of a ratio grow from
LABEL_FORMAT = "{:.3g}"  # a bar's value label under 1000
LOG_FLOOR = 2  # the lowest bar of a log axis stands this factor above its bottom
NEUTRAL = "dimgray"  # a legend's series swatch where colour is the row's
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
        f"step{i}": plt.get_cmap("viridis")(i / 5 * 0.9)
        for i in range(6)  # six settings at most in a sweep
    },
}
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
ASIDE = re.compile(rf"(?P<value>{NUMBER})\s*(?:ms|%|x)?")
LEADING_NUMBER = re.compile(r"^\(?[-+]?\d")


class Part(enum.Enum):
    """Which number of a cell a series draws."""

    VALUE = "the side's value, its range an error bar"
    ASIDE = "the number in round brackets after the side's value"
    RATIO = "the ratio after the comma, or a lone side in x or without a unit"


class Reading(NamedTuple):
    """One side of a cell."""

    value: float
    low: float  # the range's ends, or the value twice
    high: float
    unit: str  # "ms", "%", "x" or ""
    aside: float | None  # the number in round brackets after it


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
    return Chart(LOG, ("grid",), panels, pivot="backend", columns=2)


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


LOG = "optimization-log.md"
CPU_GPU = ("CPU solve", "CUDA solve")
CPU_METAL = ("CPU solve", "Metal solve")
# Ordered settings take the sweep's colours: tiles of rows, VkFFT's
# coalescedMemory in bytes.
TILES = {1: "step0", 8: "step2", 16: "step3", 32: "step4"}
COALESCED = (("8 B", "step0"), ("16 B", "step1"), ("32 B", "step3"), ("64 B", "step5"))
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
    "nonlocalchi-metal": Chart(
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
                "peak GB, CPU / Metal", CPU_METAL, ("CPU", "MLX"), "GB", "Peak memory"
            ),
        ),
        columns=2,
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
    "nonlocalchi-cuda": Chart(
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
    "cpu-pad-sweep": Chart(
        LOG,
        ("grid", "layout"),
        (
            Panel(
                tuple(
                    Series(pad, f"pad {pad} B", f"step{i}")
                    for i, pad in enumerate(("0", "64", "128", "256", "384", "512"))
                ),
                "ms, the column move",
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
                "before", "after", "ms a step", "CPU", ("numba", "native step")
            ),
        ),
        facet="machine",
    ),
    "cpu-column-pass": Chart(
        LOG,
        ("grid", "dtype", "split"),
        (before_after("before", "after", "ms a step", "CPU"),),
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
                (
                    Series("M3 Max c64", "M3 Max, complex64", "blue", part=part),
                    Series("M3 Max c128", "M3 Max, complex128", "sky", part=part),
                    Series(
                        "Ryzen 4100 c64",
                        "Ryzen 3 4100, complex64",
                        "vermilion",
                        part=part,
                    ),
                    Series(
                        "Ryzen 4100 c128",
                        "Ryzen 3 4100, complex128",
                        "orange",
                        part=part,
                    ),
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
                "main's time over",
            ),
        ),
        facet="machine, threads",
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
    "cl-typed-arguments": Chart(
        LOG,
        ("form",),
        tuple(
            ratios(
                tuple(
                    (column, grid, colour)
                    for column, grid, colour in zip(
                        columns,
                        ("1024²", "2048²", "4096²"),
                        ("step0", "step2", "step4"),
                        strict=True,
                    )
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
                "base's step over",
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
    starts = [i for i, line in enumerate(lines) if line.strip() == marker]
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
    """
    out = []
    for row in rows:
        filled = dict(row)
        for column in columns:
            if not filled[column] and out:
                filled[column] = out[-1][column]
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
        if text[i] in "([":
            depth += 1
        elif text[i] in ")]":
            depth -= 1
        elif depth == 0 and text.startswith(separator, i):
            pieces.append(text[start:i])
            start = i + len(separator)
            i = start
            continue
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
        aside's number, or None.

    Raises:
        ValueError: The bracket holds numbers that are neither.
    """
    if match := BRACKET_RANGE.fullmatch(content):
        return float(match["low"]), float(match["high"]), None
    elif match := ASIDE.fullmatch(content):
        return value, value, float(match["value"])
    elif re.search(r"[A-Za-z]", content):
        return value, value, None  # a note, such as "(split)": it stays in the table
    else:
        raise ValueError(f"cannot read the bracket ({content})")


def parse_side(text):
    """Read one side of a cell.

    Args:
        text (str): The side.

    Returns:
        Reading: Its value, range, unit and aside.

    Raises:
        ValueError: The side is not one of the forms the module lists.
    """
    match = SIDE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"cannot read {text!r}")
    elif match["low"] is not None:
        low, high = float(match["low"]), float(match["high"])
        value = (low + high) / 2
    else:
        value = float(match["value"] or match["bracketed"])
        low = high = value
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
    return Reading(value, min(low, value), max(high, value), match["unit"] or "", aside)


def parse_cell(text):
    """Read a cell, or return None if it holds no number to draw.

    Args:
        text (str): The cell, from cells.

    Returns:
        Cell | None: Its sides and ratio; None for a cell that does not open
        with a number, such as a dash or "not run".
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


def pick(cell, series):
    """Return the reading a series draws from a cell.

    Args:
        cell (Cell): The cell.
        series (Series): The series.

    Returns:
        Reading | None: The value and its range; None for an aside series on
        a cell without one.

    Raises:
        ValueError: The cell has no such part.
    """
    side = cell.sides[series.side]
    match series.part:
        case Part.VALUE:
            return side
        case Part.ASIDE if side.aside is None:
            return None  # a cell without an aside has no bar in an aside series
        case Part.ASIDE:
            return Reading(side.aside, side.aside, side.aside, "", None)
        case Part.RATIO if cell.ratio is not None:
            return cell.ratio
        case Part.RATIO if len(cell.sides) == 1 and side.unit in ("x", ""):
            return side
        case _:
            raise ValueError(f"no {series.part.name.lower()} in the cell")


def reading(row, series, where):
    """Return the reading a series draws from a row, or None for no bar.

    Args:
        row (dict): The row.
        series (Series): The series.
        where (str): The chart and row, for an error's message.

    Returns:
        Reading | None: The value and its range, from the spread column if
        the series names one.

    Raises:
        ValueError: The cell cannot be read as the series asks.
    """
    try:
        cell = parse_cell(row[series.column])
        value = None if cell is None else pick(cell, series)
        if value is None:
            return None
        elif series.spread:
            low, high = parse_side(row[series.spread])[1:3]
            value = value._replace(low=low, high=high)
        else:
            pass  # the range, if any, is the cell's own
    except (ValueError, IndexError) as error:
        raise ValueError(f"{where}, column {series.column!r}: {error}") from error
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
    reading: Reading
    colour: str  # a PALETTE key
    series: Series


def unique(values):
    """Return values without repeats, in the order they first come.

    Args:
        values (iterable): Hashable values.

    Returns:
        tuple: Each value once.
    """
    return tuple(dict.fromkeys(values))


def group_key(chart, row):
    """Return the cells naming a row's group.

    Args:
        chart (Chart): The chart.
        row (dict): The row.

    Returns:
        tuple: Its cells in chart.groups.
    """
    return tuple(row[column] for column in chart.groups)


def panel_series(chart, panel, rows):
    """Return a panel's series: its own, or one a pivot value.

    Args:
        chart (Chart): The chart.
        panel (Panel): The panel.
        rows (list): The rows it draws.

    Returns:
        tuple: Its Series; under a pivot each is labelled and coloured by its
        value.
    """
    if not chart.pivot:
        return panel.series
    else:
        template = panel.series[0]
        return tuple(
            template._replace(label=value, colour=value)
            for value in unique(row[chart.pivot] for row in rows)
        )


def bar_colour(chart, series, row):
    """Return the PALETTE key of a bar: its series', or its row's.

    Args:
        chart (Chart): The chart.
        series (Series): The bar's series.
        row (dict): The bar's row.

    Returns:
        str: The key.
    """
    if series.colour:
        return series.colour
    else:
        return re.split(r"[\s,]", row[chart.colour_by], maxsplit=1)[0]


def panel_bars(chart, panel, rows, where):
    """Place a panel's bars: one a series in each group, none where missing.

    Args:
        chart (Chart): The chart.
        panel (Panel): The panel.
        rows (list): The rows of its facet.
        where (str): The chart's name, for an error's message.

    Returns:
        list: Its Bars.
    """
    keys = unique(group_key(chart, row) for row in rows)
    series = panel_series(chart, panel, rows)
    slot = GROUP / len(series)
    centre = (len(series) - 1) / 2
    bars = []
    for row in rows:
        for i, one in enumerate(series):
            if chart.pivot and row[chart.pivot] != one.label:
                continue
            else:
                value = reading(row, one, f"{where}, row {group_key(chart, row)}")
            if value is not None:
                x = keys.index(group_key(chart, row)) + (i - centre) * slot
                bars.append(Bar(x, value, bar_colour(chart, one, row), one))
            else:
                pass  # a missing cell: its slot stays empty
    return bars


def is_log(panel_rows):
    """Whether a row of panels spans more than LOG_SPAN, and so goes log.

    Args:
        panel_rows (list): The Bars of each of its panels.

    Returns:
        bool: True for a log axis.
    """
    ends = [end for bars in panel_rows for bar in bars for end in bar.reading[1:3]]
    return bool(ends) and min(ends) > 0 and max(ends) / min(ends) > LOG_SPAN


def bar_bottom(panel, panel_rows):
    """Return where a row of panels' bars start, or None for a linear axis.

    Args:
        panel (Panel): The row's quantity.
        panel_rows (list): The Bars of each of its panels.

    Returns:
        float | None: On a log axis the baseline if it has one, else the
        decade at least LOG_FLOOR under the lowest bar; None on a linear one.
    """
    if not is_log(panel_rows):
        return None
    elif panel.baseline:
        return panel.baseline
    else:
        lowest = min(bar.reading.low for bars in panel_rows for bar in bars)
        return 10 ** math.floor(math.log10(lowest / LOG_FLOOR))


def value_label(value):
    """Return a bar's value as its label: 3 significant digits, no exponent.

    Args:
        value (float): The bar's value.

    Returns:
        str: The label.
    """
    return f"{value:.0f}" if abs(value) >= 1000 else LABEL_FORMAT.format(value)


def draw_series(ax, bars, width, bottom, labelled):
    """Draw one series' bars, their error bars and, if asked, their values.

    Args:
        ax (Axes): The panel.
        bars (list): The series' Bars.
        width (float): A bar's width.
        bottom (float): Where the bars start.
        labelled (bool): Whether to write each value above its bar.
    """
    colours = [PALETTE[bar.colour] for bar in bars]
    base = bars[0].series.base
    drawn = ax.bar(
        [bar.x for bar in bars],
        [bar.reading.value - bottom for bar in bars],
        width,
        bottom=bottom,
        color=[to_rgba(c, BASE_ALPHA) for c in colours] if base else colours,
        edgecolor=colours,
        linewidth=EDGE_WIDTH if base else 0,
        hatch=BASE_HATCH if base else None,
    )
    ranged = [bar for bar in bars if bar.reading.low < bar.reading.high]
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
        pass  # no range in this series
    if labelled:
        ax.bar_label(
            drawn,
            labels=[value_label(bar.reading.value) for bar in bars],
            fontsize=LABEL_SIZE,
            padding=LABEL_PAD,
        )
    else:
        pass  # too many bars to label: the table has the numbers


def group_names(chart, rows, slanted):
    """Return a facet's group names, one line a column, or one line if slanted.

    Args:
        chart (Chart): The chart.
        rows (list): The facet's rows.
        slanted (bool): Whether the names slant.

    Returns:
        list: The names, in the groups' order.
    """
    joiner = ", " if slanted else "\n"
    return [joiner.join(key) for key in unique(group_key(chart, r) for r in rows)]


def is_slanted(chart, facets, widths):
    """Whether the group names, upright, would be wider than a facet's panel.

    Args:
        chart (Chart): The chart.
        facets (dict): Each facet's rows, by value.
        widths (list): Each facet's panel width, inches.

    Returns:
        bool: True if the chart slants every name.
    """
    for rows, width in zip(facets.values(), widths, strict=True):
        names = group_names(chart, rows, False)
        widest = max(len(line) for name in names for line in name.splitlines())
        if widest * CHAR_WIDTH * len(names) > width:
            return True
        else:
            pass  # this facet's names fit upright
    return False


class Look(NamedTuple):
    """What a row of panels shares, worked out from the whole chart."""

    name: str  # the chart's, for an error's message
    counts: list  # each facet's number of groups
    widths: list  # each facet's panel width, inches
    slanted: bool  # whether the group names slant
    first: bool = False  # whether this is the top row, titled by its facets
    bottom: float | None = None  # where bars start on a log axis
    labelled: bool = False  # whether values stand above the bars


def draw_panel(ax, chart, panel, rows, bars, look):
    """Draw one panel: its bars, group names, lines and look.

    Args:
        ax (Axes): The panel's axes.
        chart (Chart): The chart.
        panel (Panel): The panel.
        rows (list): The rows of its facet.
        bars (list): Its Bars, from panel_bars.
        look (Look): Its axis, labels and names.
    """
    if look.bottom is not None:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        pass  # linear
    width = BAR_FILL * GROUP / len(panel_series(chart, panel, rows))
    bottom = panel.baseline if look.bottom is None else look.bottom
    for label in unique(bar.series.label for bar in bars):
        mine = [bar for bar in bars if bar.series.label == label]
        draw_series(ax, mine, width, bottom, look.labelled)
    names = group_names(chart, rows, look.slanted)
    ax.set_xticks(
        range(len(names)),
        names,
        rotation=ROTATION if look.slanted else 0,
        ha="right" if look.slanted else "center",
        rotation_mode="anchor",
        fontsize="small",
    )
    if panel.baseline:
        ax.axhline(panel.baseline, color="black", linewidth=BASELINE_WIDTH)
    else:
        pass  # the bars start at the axis
    if panel.ceiling is not None:
        ax.axhline(
            panel.ceiling, color="tab:gray", linewidth=CEILING_WIDTH, linestyle="--"
        )
    else:
        pass  # no ceiling on this quantity
    style(ax)


def facet_title(chart, value):
    """Return a facet's title: its value, named if it is a bare number.

    Args:
        chart (Chart): The chart.
        value (str): The facet's value.

    Returns:
        str: The title.
    """
    if re.fullmatch(NUMBER, value):
        return f"{chart.facet} = {value}"
    else:
        return value


def legend_entries(chart, bars):
    """Return the legend: a swatch a series, and a backend under colour_by.

    Args:
        chart (Chart): The chart.
        bars (list): Every Bar of the chart.

    Returns:
        dict: Label to Patch, in the order they first come.
    """
    entries = {}
    for bar in (bar for bar in bars if bar.series.label):
        colour = NEUTRAL if chart.colour_by else PALETTE[bar.colour]
        entries.setdefault(bar.series.label, swatch(colour, bar.series.base))
    if chart.colour_by:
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
        tuple: (Figure, 2D array of Axes).
    """
    if chart.facet:
        shape = (len(chart.panels), len(counts))
    else:
        shape = (math.ceil(len(chart.panels) / chart.columns), chart.columns)
    row = PANEL_HEIGHT + (SLANTED_HEIGHT if slanted else 0)
    return plt.subplots(
        *shape,
        squeeze=False,
        figsize=(TEXT_WIDTH, LEGEND_HEIGHT + shape[0] * row),
        layout="constrained",
        sharey="row" if chart.facet else False,
        width_ratios=counts if chart.facet else None,
    )


def draw_row(axes, chart, panel, facets, look):
    """Draw one quantity in every facet, on one y scale.

    Args:
        axes (list): The row's Axes, one a facet.
        chart (Chart): The chart.
        panel (Panel): The quantity.
        facets (dict): Each facet's rows, by value.
        look (Look): Its look; its bottom and labelled are set here.

    Returns:
        list: The Bars drawn.
    """
    bars = [panel_bars(chart, panel, rows, look.name) for rows in facets.values()]
    bottom = bar_bottom(panel, bars)
    for f, (ax, (value, rows)) in enumerate(zip(axes, facets.items(), strict=True)):
        slot = look.widths[f] / look.counts[f] * GROUP
        labelled = slot / len(panel_series(chart, panel, rows)) >= LABEL_SLOT
        draw_panel(
            ax,
            chart,
            panel,
            rows,
            bars[f],
            look._replace(bottom=bottom, labelled=labelled),
        )
        title = [facet_title(chart, value)] if chart.facet and look.first else []
        ax.set_title(
            ": ".join([*title, panel.title] if panel.title else title),
            fontsize="medium",
        )
        if f == 0:
            ax.set_ylabel(panel.ylabel)
        else:
            pass  # the row shares its y axis and label
    if bottom is not None and not panel.baseline:
        axes[-1].set_ylim(bottom=bottom)  # once every facet's bars set the top
    else:
        pass  # the margins set it
    return [bar for facet in bars for bar in facet]


def draw_chart(name, chart, table):
    """Draw one table as its chart says.

    Args:
        name (str): The chart's name, for an error's message.
        chart (Chart): How to draw it.
        table (str): The table, from marked_table.

    Returns:
        Figure: The chart, to save.
    """
    labels = tuple(
        column
        for column in (*chart.groups, chart.facet, chart.pivot, chart.colour_by)
        if column
    )
    rows = fill_down(table_rows(table), labels)
    facets = {}
    for row in rows:
        facets.setdefault(row[chart.facet] if chart.facet else "", []).append(row)
    counts = [
        len(unique(group_key(chart, r) for r in mine)) for mine in facets.values()
    ]
    if chart.facet:
        widths = [TEXT_WIDTH * count / sum(counts) for count in counts]
    else:
        widths = [TEXT_WIDTH / chart.columns]
    slanted = is_slanted(chart, facets, widths)
    fig, axes = chart_grid(chart, counts, slanted)
    look = Look(name, counts, widths, slanted)
    every = []
    for p, panel in enumerate(chart.panels):
        row_axes = axes[p] if chart.facet else [axes.flat[p]]
        every += draw_row(row_axes, chart, panel, facets, look._replace(first=p == 0))
    for ax in axes.flat[len(chart.panels) :] if not chart.facet else ():
        ax.set_visible(False)
    entries = legend_entries(chart, every)
    fig.legend(
        list(entries.values()),
        list(entries),
        loc="outside upper center",
        ncols=legend_columns(list(entries)),
        frameon=False,
        fontsize="small",
    )
    return fig


def main():
    """Write every chart's SVG, its sources' digest in its metadata."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, chart in CHARTS.items():
        table = marked_table((DOCS / chart.page).read_text(encoding="utf-8"), name)
        fig = draw_chart(name, chart, table)
        save_svg(fig, FIGURES / f"{name}.svg", chart_digest(table))


if __name__ == "__main__":
    main()
