"""Nature's figure rules for the examples: the style, the widths, the panel letters.

``nature.mplstyle``, beside this file, sets the type, the strokes and the group's
colours. ``docs/figure_rules.py`` checks each figure when the gallery is built.
"""

import string
from pathlib import Path

STYLE = Path(__file__).resolve().with_name("nature.mplstyle")
# Inches, from the 89, 120, 136 and 183 mm of
# https://www.nature.com/documents/nature-final-artwork.pdf; at most 170 mm high.
ONE_COLUMN = 89 / 25.4
MIDDLE_COLUMN = 120 / 25.4
WIDE_COLUMN = 136 / 25.4
TWO_COLUMNS = 183 / 25.4
LETTER = {"loc": "left", "fontsize": 8, "fontweight": "bold"}


def letter_panels(axes):
    """Write a, b, c over the top left corner of each axes, in the order given.

    Args:
        axes (iterable): The panels, or the first of each row of images.
    """
    for letter, ax in zip(string.ascii_lowercase, axes):
        ax.set_title(letter, **LETTER)
