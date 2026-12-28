"""Hold every gallery figure to Nature's rules, as the gallery is built.

``docs/conf.py`` names ``checked_scraper`` as the gallery's scraper: a figure that
breaks a rule fails the build. By hand, on one example, its figures saved beside:

    python docs/figure_rules.py examples/gpe.py OUTDIR

The rules: https://www.nature.com/documents/nature-final-artwork.pdf and
https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
"""

import os
import re
import runpy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axis import Axis
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

MM_PER_INCH = 25.4
WIDTHS = (89, 120, 136, 183)  # mm: one, one and a half (two sizes), two columns
MAX_HEIGHT = 170  # mm
SIZE_TOLERANCE = 0.5  # mm
TEXT_SIZES = (5, 7)  # points, smallest and largest
LETTER_SIZE = 8  # points, a panel letter, bold
STROKES = (0.25, 1)  # points, thinnest and widest
# Each draw lays the panels out again; those of a fixed aspect stop within 0.1 pixel
# after 5 (matplotlib 3.11), and a label can leave the page on the second.
DRAWS = 6
# Maps that rank hues, not lightness, or set red against green.
REFUSED_MAPS = {
    "Accent",
    "RdYlGn",
    "brg",
    "gist_ncar",
    "gist_rainbow",
    "hsv",
    "jet",
    "nipy_spectral",
    "prism",
    "rainbow",
    "turbo",
}
# A unit outside parentheses: "x in mm", "x / mm", "x [mm]".
UNITS = r"(?:[mcnpµu]?m|[mnpµ]?s|m?W|m?rad|V|%|\\mu|[kMGT]?Hz|K|°C|J)"
LOOSE_UNIT = re.compile(rf"(?:\bin|\s/)\s+\$?{UNITS}(?![a-z])[^()]*$|\[[^\]]+\]\s*$")


def is_drawn(artist):
    """Return whether an artist and the axes it sits in are visible."""
    axes = getattr(artist, "axes", None)
    return artist.get_visible() and (axes is None or axes.get_visible())


def size_problems(fig):
    """Return what is wrong with the figure's width and height."""
    width, height = fig.get_size_inches() * MM_PER_INCH
    found = []
    if min(abs(width - allowed) for allowed in WIDTHS) > SIZE_TOLERANCE:
        found.append(f"{width:.0f} mm wide, not one of {WIDTHS}")
    if height > MAX_HEIGHT + SIZE_TOLERANCE:
        found.append(f"{height:.0f} mm high, over {MAX_HEIGHT}")
    return found


def is_letter(text):
    """Return whether a text is a panel letter: one bold lowercase letter."""
    return (
        re.fullmatch("[a-z]", text.get_text()) is not None
        and text.get_fontweight() in ("bold", 700)
        and text.get_fontsize() == LETTER_SIZE
    )


def undrawn_labels(fig):
    """Return the labels of the ticks outside their axis's limits, never drawn."""
    labels = set()
    for axis in fig.findobj(Axis):
        low, high = sorted(axis.get_view_interval())
        for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
            if not low <= tick.get_loc() <= high:
                labels |= {tick.label1, tick.label2}
    return labels


def text_problems(fig):
    """Return the texts of a wrong size or cut off, and units outside parentheses."""
    low, high = TEXT_SIZES
    found = []
    page = fig.bbox.padded(1)
    undrawn = undrawn_labels(fig)
    for text in fig.findobj(Text):
        words = text.get_text().strip()
        if not words or not is_drawn(text) or is_letter(text) or text in undrawn:
            continue
        if not low <= text.get_fontsize() <= high:
            found.append(f"{words!r} in {text.get_fontsize():g} pt")
        box = text.get_window_extent()
        corners = (box.min, box.max)
        if not all(page.contains(*xy) for xy in corners):
            found.append(f"{words!r} runs out of the figure")
    # Every Axis: fig.axes leaves out the secondary and inset axes.
    for label in sorted({axis.get_label_text() for axis in fig.findobj(Axis)}):
        if LOOSE_UNIT.search(label):
            found.append(f"unit outside parentheses in {label!r}")
    return found


def widths_of(artist):
    """Return the widths of the strokes an artist draws, in points."""
    if isinstance(artist, Line2D):
        line = [] if artist.get_linestyle() == "None" else [artist.get_linewidth()]
        marked = artist.get_marker() not in ("None", None, "", " ")
        return line + [artist.get_markeredgewidth()] * marked
    if isinstance(artist, Collection):
        drawn = len(artist.get_edgecolor()) > 0
        return list(artist.get_linewidth()) if drawn else []
    drawn = artist.get_edgecolor()[3] > 0
    return [artist.get_linewidth()] if drawn else []


def stroke_problems(fig):
    """Return the strokes drawn thinner or wider than the rules allow."""
    low, high = STROKES
    artists = (
        artist
        for kind in (Line2D, Collection, Patch)
        for artist in fig.findobj(kind)
        if is_drawn(artist)
    )
    return sorted(
        {
            f"{type(artist).__name__} {artist.get_label()!r}: stroke of {width:g} pt"
            for artist in artists
            for width in widths_of(artist)
            if width and not low <= width <= high
        }
    )


def panels_of(fig):
    """Return the figure's panels: its visible axes less colorbars and insets."""
    inset = {child for ax in fig.axes for child in ax.child_axes}
    return [
        ax
        for ax in fig.axes
        if ax.get_visible() and ax.get_label() != "<colorbar>" and ax not in inset
    ]


def has_image(ax):
    """Return whether a panel is an image or a colour-mapped collection."""
    return bool(ax.images) or any(c.get_array() is not None for c in ax.collections)


def panel_problems(fig):
    """Return the panels without a name, the grids and the refused colour maps.

    Letters run a, b, c with none missing, at least as many as the panels without
    an image; one may stand for a row of images. The solvers' own ``plot=True``
    figures name each panel by its title instead.
    """
    panels = panels_of(fig)
    found = []
    letters = sorted(t.get_text() for t in fig.findobj(Text) if is_letter(t))
    named = all(ax.get_title() for ax in panels) and fig.get_suptitle()
    expected = [chr(ord("a") + i) for i in range(len(letters))]
    needed = max(1, sum(not has_image(ax) for ax in panels))
    unnamed = len(panels) > 1 and len(letters) < needed and not named
    if letters != expected or unnamed:
        found.append(f"{len(panels)} panels, letters {letters}")
    for ax in fig.axes:
        if any(
            line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()
        ):
            found.append(f"grid on {ax.get_title() or ax.get_ylabel()!r}")
        for mappable in [*ax.images, *ax.collections]:
            name = mappable.get_cmap().name.removesuffix("_r")
            if mappable.get_array() is not None and name in REFUSED_MAPS:
                found.append(f"colour map {name}")
    return found


def problems(fig):
    """Return every rule a figure breaks, one line each.

    Args:
        fig (matplotlib.figure.Figure): The figure, as the example leaves it.

    Returns:
        list of str: Empty for a figure that keeps the rules.
    """
    for _ in range(DRAWS):
        fig.canvas.draw()
    checks = (size_problems, text_problems, stroke_problems, panel_problems)
    return list(dict.fromkeys(line for check in checks for line in check(fig)))


def checked_scraper(block, block_vars, gallery_conf, **kwargs):
    """Scrape a block's figures as sphinx-gallery does, once each keeps the rules.

    Raises:
        ValueError: Naming the example, its line and every rule broken.
    """
    try:
        broken = [
            line
            for number in plt.get_fignums()
            for line in problems(plt.figure(number))
        ]
        if broken:
            where = f"{Path(block_vars['src_file']).name}, block at line {block[2]}"
            raise ValueError(
                "\n".join([f"{where} breaks Nature's figure rules:", *broken])
            )
    except Exception:
        # Left open, the figures would fail every later page too.
        plt.close("all")
        raise
    # Here, as the tests import this module without the docs group.
    from sphinx_gallery.scrapers import matplotlib_scraper

    return matplotlib_scraper(block, block_vars, gallery_conf, **kwargs)


def main(arguments):
    """Run one example, save each of its figures as a PNG and check it.

    Args:
        arguments (list of str): The example's path and the directory to save in.

    Returns:
        int: 1 when a figure breaks a rule, else 0.
    """
    script, out = Path(arguments[0]).resolve(), Path(arguments[1]).resolve()
    plt.switch_backend("Agg")
    os.chdir(script.parent)
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    out.mkdir(parents=True, exist_ok=True)
    broken = False
    for number in plt.get_fignums():
        fig = plt.figure(number)
        # The check draws first, so what is saved is the settled layout it read.
        found = problems(fig)
        fig.savefig(out / f"{script.stem}_{number}.png")
        broken = broken or bool(found)
        print(f"{script.stem}_{number}: {'; '.join(found) or 'ok'}")
    return int(broken)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
