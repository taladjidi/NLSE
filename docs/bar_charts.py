"""The look every bar chart of the docs shares, and how one is saved.

docs/make_table_charts.py draws with it, so a backend has one colour, and a panel
one style, on every chart. A chart's SVG records the digest of what it was drawn
from, so the docs build draws again only a chart whose sources changed.
"""

import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_WIDTH = 8.0  # inches, the page's text width
# Matplotlib's tableau cycle in its order, one colour per backend on every
# figure. Orange and green are close for red-blind readers: the bars also keep
# the legend's order in every group.
COLOURS = {
    "CPU": "tab:blue",
    "MLX": "tab:orange",
    "CL": "tab:green",
    "CUPY": "tab:red",
}
GROUP = 0.81  # of the distance between two groups: the width of a group of bars
BAR_FILL = 0.92  # of a bar's slot in its group, the rest a gap
LABEL_SIZE = 7  # pt, the value above a bar
LABEL_PAD = 2  # pt between a bar and its value
HEADROOM = 0.12  # of the y range, left above the tallest bar for its value
GRID_WIDTH = 0.4  # pt, the y grid's lines
GRID_ALPHA = 0.5  # their opacity
CEILING_WIDTH = 0.8  # pt, the dashed line at a ceiling
CEILING = 100  # %: a step running at the rate the hardware measured
HASH_SALT = "nlse-speed"  # fixes the ids matplotlib writes, so a redraw is equal


def digest(*parts):
    """Return the sha256 of what a chart is drawn from.

    Args:
        *parts (bytes): The sources, in a fixed order.

    Returns:
        str: The hex digest of their concatenation.
    """
    return hashlib.sha256(b"".join(parts)).hexdigest()


def style(ax):
    """Give a panel its look: no top or right spine, a faint y grid.

    Args:
        ax (Axes): The panel, its bars drawn.
    """
    ax.tick_params(axis="x", bottom=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=GRID_WIDTH, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    ax.margins(y=HEADROOM)


def save_svg(fig, path, source):
    """Write a figure as an SVG that records its sources' digest, and close it.

    Args:
        fig (Figure): The chart.
        path (Path): Where the SVG goes.
        source (str): The digest of what it was drawn from.
    """
    matplotlib.rcParams["svg.hashsalt"] = HASH_SALT
    fig.savefig(path, metadata={"Date": None, "Source": f"sha256:{source}"})
    plt.close(fig)
