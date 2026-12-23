"""The pacer that sizes a propagation's runs of steps, so Ctrl-C stops it between two."""

import time

# Seconds a run lasts, and the longest a run holds off Ctrl-C: Python's handler
# runs only between native calls.
PROGRESS_SECONDS = 0.1
# Steps a run is a multiple of.
# Even: passes of one axis begin each run on the lines, so a cut after an odd
# number of steps would swap the axes' order, and the field's round-off with it.
STEPS_MULTIPLE = 2
# Steps of the first run, before one has been timed: the cheapest probe.
FIRST_RUN_STEPS = STEPS_MULTIPLE
# The clock's own tick, in s: a run timed at 0 is timed at this instead.
CLOCK_RESOLUTION = time.get_clock_info("perf_counter").resolution


class Pacer:
    """Sizes each run to about ``seconds`` from the last one's time."""

    def __init__(self, seconds: float = PROGRESS_SECONDS) -> None:
        """Start a pacer with no run timed.

        Args:
            seconds (float): How long a run lasts, about.
        """
        self._seconds_a_run = seconds
        self._steps = 0
        self._seconds = 0.0

    def next(self, left: int) -> int:
        """Return the steps of the next run, at most left: even, but for the last."""
        if left < 1:
            raise ValueError(f"no steps left to pace, got {left}")
        elif self._steps == 0:
            return min(FIRST_RUN_STEPS, left)
        else:
            steps = int(self._steps * self._seconds_a_run / self._seconds)
            return min(left, max(STEPS_MULTIPLE, steps - steps % STEPS_MULTIPLE))

    def record(self, steps: int, seconds: float) -> None:
        """Note that a run of steps took seconds."""
        if steps < 1:
            raise ValueError(f"a run takes a step at least, got {steps}")
        else:
            self._steps = steps
            self._seconds = max(seconds, CLOCK_RESOLUTION)
