"""A one-line text progress bar, and the pacer that sizes runs between redraws."""

import math
import sys
import time
from typing import TextIO

# Seconds a run lasts, and the longest a run holds off Ctrl-C: Python's handler
# runs only between native calls.
PROGRESS_SECONDS = 0.1
# Steps of the first run, before one has been timed: one, the cheapest probe.
FIRST_RUN_STEPS = 1
# Characters between the brackets; a choice: with the label, 58 columns.
BAR_WIDTH = 40
# The bar's label: what out_field does.
LABEL = "Propagation"
# The clock's own tick, in s: a run timed at 0 is timed at this instead.
CLOCK_RESOLUTION = time.get_clock_info("perf_counter").resolution


class ProgressBar:
    """A bar on one line of a stream, redrawn in place."""

    def __init__(self, enabled: bool, stream: TextIO | None = None) -> None:
        self._enabled = enabled
        self._stream = stream if stream is not None else sys.stderr
        self._drawn = -math.inf
        self._width = 0  # of the line drawn, which close blanks

    def due(self) -> bool:
        """Return whether PROGRESS_SECONDS have passed since the last draw."""
        return self._enabled and time.perf_counter() - self._drawn >= PROGRESS_SECONDS

    def update(self, fraction: float) -> None:
        """Draw the bar at fraction, clamped to [0, 1]."""
        if not self._enabled:
            return
        fraction = min(max(fraction, 0.0), 1.0)
        filled = int(fraction * BAR_WIDTH)
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        line = f"{LABEL} {int(fraction * 100):3d}% [{bar}]"
        self._stream.write("\r" + line)
        self._stream.flush()
        self._width = len(line)
        self._drawn = time.perf_counter()

    def close(self) -> None:
        """Blank the bar's line and return to its start, as tqdm's leave=False does."""
        if self._width:
            self._stream.write("\r" + " " * self._width + "\r")
            self._stream.flush()
            self._width = 0


class Pacer:
    """Sizes each run to about PROGRESS_SECONDS from the last one's time."""

    def __init__(self) -> None:
        self._steps = 0
        self._seconds = 0.0

    def next(self, left: int) -> int:
        """Return the steps of the next run, at most left."""
        if left < 1:
            raise ValueError(f"no steps left to pace, got {left}")
        elif self._steps == 0:
            return min(FIRST_RUN_STEPS, left)
        else:
            return min(
                left, max(1, int(self._steps * PROGRESS_SECONDS / self._seconds))
            )

    def record(self, steps: int, seconds: float) -> None:
        """Note that a run of steps took seconds."""
        if steps < 1:
            raise ValueError(f"a run takes a step at least, got {steps}")
        else:
            self._steps = steps
            self._seconds = max(seconds, CLOCK_RESOLUTION)
