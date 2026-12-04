"""Draw the bar charts of backends.md's Measured speed.

Run from anywhere:

    uv run python docs/make_speed_figures.py

It writes docs/img/speed/<machine>.svg from the medians below, which
benchmarks/roofline.py measured; docs/optimization-log.md has them with their
ranges. Each SVG records the digest of this file and docs/bar_charts.py, which
tests/test_docs.py checks.
"""

import pathlib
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

FIGURES = pathlib.Path(__file__).resolve().parent / "img" / "speed"
GRIDS = (1024, 2048, 4096)  # points a side: the grids roofline.py times
FIGSIZE = (TEXT_WIDTH, 5.8)  # inches
LONE_BAR = 0.7  # bar width where a panel has one bar per backend


class Series(NamedTuple):
    """One backend on one machine, a value per grid of GRIDS."""

    backend: str
    path: str  # the way the step ran
    bytes_per_point: int  # its compulsory traffic, B per grid point
    step_ms: tuple  # one split step, ms
    memory: tuple  # % of the memory bandwidth ceiling
    flops: tuple  # % of the FP32 FMA ceiling
    sincos: tuple  # % of the sin+cos+exp ceiling


# Medians of 5 runs, docs/optimization-log.md "What the machine allows":
# the M3 Max at commit 4ed7e5b, the RTX 3050 and Ryzen 3 4100 at ed35283,
# both on 2026-12-03.
MACHINES = {
    "m3-max": (
        Series(
            "CPU",
            "blocked",
            48,
            (0.627, 2.609, 12.877),
            (33, 32, 27),
            (24, 25, 22),
            (25, 24, 19),
        ),
        Series(
            "MLX",
            "convolution",
            72,
            (0.128, 0.514, 3.967),
            (166, 163, 85),
            (19, 21, 12),
            (11, 11, 6),
        ),
        Series(
            "CL",
            "separate",
            104,
            (0.187, 0.982, 6.133),
            (162, 124, 80),
            (13, 11, 7),
            (8, 6, 4),
        ),
    ),
    "rtx-3050-ryzen-4100": (
        Series(
            "CUPY",
            "fused",
            32,
            (0.215, 0.958, 4.628),
            (75, 67, 56),
            (13, 13, 12),
            (6, 5, 4),
        ),
        Series(
            "CL",
            "separate",
            104,
            (0.599, 3.345, 18.643),
            (88, 63, 45),
            (5, 4, 3),
            (2, 1, 1),
        ),
        Series(
            "CPU",
            "blocked",
            48,
            (3.219, 12.604, 58.564),
            (49, 51, 43),
            (14, 15, 14),
            (21, 21, 18),
        ),
    ),
}
# The share panels: a Series field and the ceiling's name.
SHARES = (
    ("memory", "memory bandwidth"),
    ("flops", "FP32 flops"),
    ("sincos", "sin+cos+exp"),
)


def source_digest():
    """Return the sha256 of this file, which holds the data, and bar_charts.py."""
    return bar_charts.digest(
        pathlib.Path(__file__).read_bytes(),
        pathlib.Path(bar_charts.__file__).read_bytes(),
    )


def legend_name(one):
    """Return a Series' legend entry.

    Args:
        one (Series): A backend on a machine.

    Returns:
        str: Its backend, path and bytes per point.
    """
    return f"{one.backend}: {one.path}, {one.bytes_per_point} B/point"


def draw_step_time(ax, series, grid):
    """Draw one grid's step times in ms, a bar per backend, each labelled.

    Args:
        ax (Axes): The panel.
        series (tuple): The machine's Series, in the order of the bars.
        grid (int): Index in GRIDS.
    """
    times = [one.step_ms[grid] for one in series]
    bars = ax.bar(
        [one.backend for one in series],
        times,
        LONE_BAR,
        color=[COLOURS[one.backend] for one in series],
        label=[legend_name(one) for one in series],
    )
    ax.bar_label(bars, labels=[f"{t:.3f}" for t in times], fontsize=LABEL_SIZE)
    ax.set_title(f"One step at {GRIDS[grid]}²", fontsize="medium")
    style(ax)


def draw_share(ax, series, field, ceiling):
    """Draw each step's share of one ceiling, grouped by grid.

    Args:
        ax (Axes): The panel.
        series (tuple): The machine's Series, in the order of the bars.
        field (str): The Series field holding the shares, in %.
        ceiling (str): The ceiling's name, for the title.
    """
    slot = GROUP / len(series)
    centre = (len(series) - 1) / 2
    for i, one in enumerate(series):
        x = np.arange(len(GRIDS)) + (i - centre) * slot
        bars = ax.bar(
            x, getattr(one, field), BAR_FILL * slot, color=COLOURS[one.backend]
        )
        ax.bar_label(bars, fontsize=LABEL_SIZE, padding=LABEL_PAD)
    ax.set_xticks(np.arange(len(GRIDS)), [f"{n}²" for n in GRIDS])
    ax.axhline(CEILING, color="tab:gray", linewidth=CEILING_WIDTH, linestyle="--")
    ax.set_title(f"Share of {ceiling}", fontsize="medium")
    style(ax)


def draw_machine(series):
    """Draw one machine: step times above, ceiling shares below.

    Args:
        series (tuple): The machine's Series, in the order of the bars.

    Returns:
        Figure: The figure, to save and close.
    """
    fig, (time_axes, share_axes) = plt.subplots(
        2, len(GRIDS), figsize=FIGSIZE, layout="constrained"
    )
    for grid, ax in enumerate(time_axes):
        draw_step_time(ax, series, grid)
    time_axes[0].set_ylabel("ms")
    for ax, (field, ceiling) in zip(share_axes, SHARES, strict=True):
        ax.sharey(share_axes[0])
        draw_share(ax, series, field, ceiling)
        ax.label_outer()
    share_axes[0].set_ylabel("% of the ceiling")
    fig.legend(
        *time_axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(series),
        frameon=False,
    )
    return fig


def main():
    """Write every machine's SVG, its sources' digest in its metadata."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, series in MACHINES.items():
        save_svg(draw_machine(series), FIGURES / f"{name}.svg", source_digest())


if __name__ == "__main__":
    main()
