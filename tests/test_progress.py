import io

import pytest
from NLSE import progress
from NLSE.progress import BAR_WIDTH, PROGRESS_SECONDS, Pacer, ProgressBar

FAKE_STEP_SECONDS = 0.01
FAKE_CHUNKS = [1, 10, 10, 4]


def paced(total):
    pacer, chunks, left = Pacer(), [], total
    while left:
        steps = pacer.next(left)
        pacer.record(steps, steps * FAKE_STEP_SECONDS)
        chunks.append(steps)
        left -= steps
    return chunks


def test_runs_hold_about_progress_seconds():
    assert paced(sum(FAKE_CHUNKS)) == FAKE_CHUNKS


def test_a_run_timed_at_zero_is_timed_at_the_clock_s_tick(monkeypatch):
    monkeypatch.setattr(progress, "CLOCK_RESOLUTION", 1e-3)
    pacer = Pacer()
    pacer.record(1, 0.0)
    assert pacer.next(10**12) == 100  # PROGRESS_SECONDS / 1e-3


def test_no_steps_left_raises():
    with pytest.raises(ValueError, match="no steps left"):
        Pacer().next(0)


def test_a_run_of_no_step_raises():
    with pytest.raises(ValueError, match="a step at least"):
        Pacer().record(0, 1.0)


@pytest.mark.parametrize(
    ("fraction", "percent", "filled"),
    [(0.0, 0, 0), (0.42, 42, 16), (1.0, 100, 40), (1.5, 100, 40), (-0.1, 0, 0)],
)
def test_the_bar_draws_the_fraction(fraction, percent, filled):
    out = io.StringIO()
    ProgressBar(True, out).update(fraction)
    assert (
        out.getvalue()
        == f"\rPropagation {percent:3d}% ["
        + "#" * filled
        + "-" * (BAR_WIDTH - filled)
        + "]"
    )


def test_close_blanks_the_line_drawn():
    out = io.StringIO()
    bar = ProgressBar(True, out)
    bar.update(1.0)
    drawn = out.getvalue()
    bar.close()
    assert out.getvalue() == drawn + "\r" + " " * (len(drawn) - 1) + "\r"


def test_close_of_a_bar_never_drawn_writes_nothing():
    out = io.StringIO()
    ProgressBar(True, out).close()
    assert out.getvalue() == ""


def test_a_disabled_bar_writes_nothing_and_is_never_due():
    out = io.StringIO()
    bar = ProgressBar(False, out)
    bar.update(0.5)
    bar.close()
    assert out.getvalue() == "" and not bar.due()


def test_the_bar_is_due_progress_seconds_after_a_draw(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(progress.time, "perf_counter", lambda: now[0])
    bar = ProgressBar(True, io.StringIO())
    assert bar.due()
    bar.update(0.1)
    assert not bar.due()
    now[0] += PROGRESS_SECONDS
    assert bar.due()
