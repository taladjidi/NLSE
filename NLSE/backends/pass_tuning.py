"""Measure, once per device, field shape and scheme, which step serves a run.

The candidates are the fused-axis passes and the passes of one axis each, where
they take the step (``families``), each with its fastest
``kernels/fused_axis.PassShape``, and the step of the backend's own transform
library. A shape is the points a thread holds, the columns a col_pass group
takes, whether a line's real and imaginary parts cross local memory at once or
in turn, and its padding. None is fastest everywhere: on an RTX 3050 one line
of 256 is fastest at 2 points a thread and one of 4096 at 8, and on an M3 Max a
4096 grid's lines ran in 1.5 ms in turn against 2.9 at once, a 1024 grid's
fastest at once (``docs/optimization-log.md``, CUDA and OpenCL).

CUPY and OpenCL are tuned here, what differs between them being
``FusedAxisDevice``'s. Each keeps its choices in a file of its own in the cache
directory for ``tuning_cache.CACHE_LIFETIME``, under the lock and with the
helpers of ``tuning_cache``. ``NLSE_FORCE_TUNING=1`` measures again.
"""

import dataclasses
import enum
import functools
import itertools
import math
import os
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..kernels.fused_axis import GRID_AXES, VOLUME_AXES, PassShape
from ..utils import CACHE_DIR_ENV, say
from . import tuning_cache
from .steady_step import (
    AXIS_PASSES,
    Body,
    FusedPasses,
    Scheme,
    SteadyStep,
    StepKind,
    VolumePasses,
)
from .tuning_cache import TUNE_STEPS, WARMUP_STEPS

if TYPE_CHECKING:
    from .fused_axis import FusedAxisDevice

# Points per thread tried; the tiles and the layouts are the device's.
SLOTS = (16, 8, 4, 2)
# Bumped whenever a cached entry stops meaning what it meant. Both files take it:
# "8" timed CUDA's non-local columns while they spilled registers, and a pair with a
# Rabi coupling as one without.
CACHE_VERSION = "9"
# Rounds over all the candidates, every other one in reverse order so a drifting
# load favours none.
TUNE_ROUNDS = 2
# Seconds a timing of the race between shapes lasts at least: a line's step is a few us,
# and the launch and wait around it tens (M3 Max, OpenCL).
TUNE_SECONDS = 5e-3
# The last race, against the library's step: seconds a timing lasts at least, as
# a GPU just woken runs a line's step in 45 us and a busy one in 27 (M3 Max), and
# the share of the library's time to stay under, past the rounds' noise.
FINAL_SECONDS = 0.1
FINAL_SHARE = 0.95
# s to wait for another process's measurement: three times the longest of a grid
# (at most 69 s, RK4 at 4096² in OpenCL on an RTX 3050, the driver's cache empty).
LOCK_WAIT = 200.0

# Choices settled in this process, by cache directory and key: measured, even
# uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}
# Cache files whose lock was waited for in vain in this process.
_WAITED: set = set()
# Failures of the passes warned about in this process, by message.
_FAILED: set = set()


class Step(enum.Enum):
    """The steps raced, by the name a cache entry gives the winner."""

    LIBRARY = "library"  # the backend's own, on its transform library
    PASSES = "passes"  # a line pass, after a column pass on a grid
    AXES = "axes"  # passes of one axis each, shared by the steps next to them


# What the messages call the passes.
WINNERS = {Step.PASSES: "the fused-axis passes", Step.AXES: "the one-axis passes"}


@dataclasses.dataclass(frozen=True)
class Choice:
    """The step that serves a shape, and its passes' shapes."""

    step: Step
    line: PassShape | None = None
    column: PassShape | None = None  # None for a batch of lines too
    middle: PassShape | None = None  # a volume's first axis's
    # False where a step had no room to be timed: kept out of the cache.
    raced: bool = dataclasses.field(default=True, compare=False, kw_only=True)


LIBRARY = Choice(Step.LIBRARY)


def families(kind: StepKind) -> tuple[Step, ...]:
    """Return the passes raced against the library's step, the first the fallback."""
    fused = ()
    if kind.scheme is Scheme.LOCAL and kind.axes <= GRID_AXES:
        fused = (Step.PASSES,)
    return (*fused, Step.AXES) if kind.per_axis else fused


def _passes_of(kind: StepKind, device: "FusedAxisDevice") -> list[tuple]:
    """Return each pass a step takes: ``Choice``'s name of it, its length, its tiles.

    Args:
        kind (StepKind): What is stepped.
        device (FusedAxisDevice): Whose tiles they are.
    """
    names = ("line", "column", "middle")[: kind.axes]
    # a non-local pair's line passes take its two fields in turn, not in two halves
    lines = 1 if kind.scheme is Scheme.NONLOCAL else kind.stepped.lines
    tiles = ((lines,), device.tiles, device.tiles)
    return list(zip(names, reversed(kind.shape), tiles))


def choice(kind: StepKind, device: "FusedAxisDevice") -> Choice | None:
    """Return the fastest step of a kind.

    A failed measurement settles on the library's for this process, except one
    out of memory: the next run may have it.

    Args:
        kind (StepKind): What is stepped.
        device (FusedAxisDevice): Whose steps are timed.

    Returns:
        Choice or None: None while another process measures: the library steps then.
    """
    settled = (os.environ.get(CACHE_DIR_ENV), _cache_key(kind, device))
    if settled in _SETTLED:
        return _SETTLED[settled]
    path = tuning_cache.cache_path(device.tuning_path, device.label)
    best = _cached(path, kind, device)
    if best is None:
        try:
            best = _measured_in_turn(path, kind, device)
        except device.errors as e:
            if not isinstance(e, device.out_of_memory):
                _SETTLED[settled] = LIBRARY
            raise
    if best is not None:
        _SETTLED[settled] = best
    return best


def _cache_name(label: str) -> str:
    """Return what the messages call a device's cache."""
    return f"{label} tuning"


def _cache_key(kind: StepKind, device: "FusedAxisDevice") -> str:
    """Return what an entry is a statement about: the step and the device.

    The axes tell a plane of lines from a batch of lines of the same shape;
    " V" a run with a potential, which reads it every step; ``stepped`` the
    passes; " fused" the library's step raced, where it has two; ``scheme`` the
    step; " per axis" a race the one-axis passes are in; " twice" two N a step;
    " turned" a Rabi rotation after N.
    """
    words = (" V" if kind.potential else "") + kind.stepped.value
    words += " fused" if kind.fused else ""
    words += kind.scheme.value + (" per axis" if kind.per_axis else "")
    words += (" twice" if kind.twice else "") + (" turned" if kind.turned else "")
    return f"{'x'.join(map(str, kind.shape))} {kind.axes}D{words} {device.identity()}"


def _cached(
    path: Path | None, kind: StepKind, device: "FusedAxisDevice"
) -> Choice | None:
    """Return the choice the cache file holds; None where it has none, or is not asked."""
    if path is None or tuning_cache.forced_tuning():
        return None
    name = _cache_name(device.label)
    entries = tuning_cache.read_entries(path, CACHE_VERSION, name)
    return _usable(entries.get(_cache_key(kind, device)), kind, device)


def _usable(entry: Any, kind: StepKind, device: "FusedAxisDevice") -> Choice | None:
    """Return a cached entry's choice if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.
        kind (StepKind): What is stepped.
        device (FusedAxisDevice): Whose limits the shapes must be within.

    Returns:
        Choice or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict) or not tuning_cache.fresh(entry):
        return None
    if entry.get("step") == Step.LIBRARY.value:
        return LIBRARY
    named = [step for step in families(kind) if step.value == entry.get("step")]
    if not named:
        return None
    shapes = [
        _shape_of(entry.get(name), n, tiles, device)
        for name, n, tiles in _passes_of(kind, device)
    ]
    return None if None in shapes else Choice(named[0], *shapes)


def _shape_of(
    values: Any, n: int, tiles: tuple, device: "FusedAxisDevice"
) -> PassShape | None:
    """Return the shape a cached list spells if it is a candidate here, else None."""
    if not isinstance(values, list) or [type(v) for v in values] != [int] * len(
        PassShape._fields
    ):
        return None
    shape = PassShape(*values)
    known = (
        shape.n == n
        and shape.slots in SLOTS
        and shape.tile in tiles
        and (shape.planes, shape.pad_shift) in device.layouts
    )
    return shape if known and device.fits(shape) else None


def _entry(best: Choice) -> dict:
    """Return the cache entry of a measured choice, stamped now."""
    return tuning_cache.stamped(
        {
            "step": best.step.value,
            "line": best.line and list(best.line),
            "column": best.column and list(best.column),
            "middle": best.middle and list(best.middle),
        }
    )


def _measured_in_turn(
    path: Path | None, kind: StepKind, device: "FusedAxisDevice"
) -> Choice | None:
    """Measure under the lock, unless its last holder cached the choice.

    Waiting leaves the device to the process that measures. A wait that ran
    out is not made again: a run asks at each segment it opens.

    Args:
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        kind (StepKind): What is stepped.
        device (FusedAxisDevice): Whose steps are timed.

    Returns:
        Choice or None: None without measuring while another process holds the
            lock past ``LOCK_WAIT``.
    """
    if path is None:
        return _measured(kind, device)
    label, wait = device.label, 0.0 if path in _WAITED else LOCK_WAIT
    with tuning_cache.measuring(path.with_suffix(".lock"), label, wait=wait) as held:
        if not held:
            if path not in _WAITED:
                say(f"It is tuning still: {device.library} steps meanwhile.")
                _WAITED.add(path)
            return None
        best = _cached(path, kind, device)
        if best is None:
            best = _measured(kind, device)
            if best.raced:
                added = {_cache_key(kind, device): _entry(best)}
                name = _cache_name(label)
                tuning_cache.store(path, added, CACHE_VERSION, name, label)
    return best


def _measured(kind: StepKind, device: "FusedAxisDevice") -> Choice:
    """Measure a kind of step, saying so before and after."""
    name = "x".join(map(str, kind.shape)) + kind.scheme.value
    say(f"Tuning the {device.label} passes for {name}, once for this device...")
    steady = SteadyStep(device, kind)
    steps, failures, short = {}, [], False  # raced against the library's step
    for step in families(kind):
        try:
            steps.update(_candidate(step, steady, device))
        except device.errors as e:
            say(f"{WINNERS[step]} were not timed ({type(e).__name__}: {e}).")
            # its frames hold the arrays it was timed on
            failures.append((WINNERS[step], e.with_traceback(None)))
    if failures and not steps:
        raise failures[-1][1]  # a failure is not a win for the library
    for passes, error in failures:
        if isinstance(error, device.out_of_memory):
            short = True
        else:
            _warn_failure(passes, error, device)
    best = _winner(steps, steady, device) if steps else LIBRARY
    if short:
        best = dataclasses.replace(best, raced=False)
    winner = WINNERS.get(best.step, f"{device.library}'s step")
    say(f"{device.label} step on {name}: {winner}.")
    return best


def _warn_failure(passes: str, error: Exception, device: "FusedAxisDevice") -> None:
    """Warn that passes failed while they were timed, once a process and message."""
    message = (
        f"On {device.label}, {passes} failed while they were timed "
        f"({type(error).__name__}: {error})."
    )
    if message not in _FAILED:
        _FAILED.add(message)
        warnings.warn(message)


def _candidate(
    step: Step, steady: SteadyStep, device: "FusedAxisDevice"
) -> dict[Choice, Body]:
    """Return a family of passes in its fastest shapes, its body run once.

    Args:
        step (Step): Which passes.
        steady (SteadyStep): The step they take.
        device (FusedAxisDevice): Whose passes are timed.

    Returns:
        dict: What a run repeats, by the ``Choice`` of it; empty where no shape fits.
    """
    kind = steady.kind
    if step is Step.PASSES:
        passes = FusedPasses(steady)
    elif kind.axes == VOLUME_AXES:
        passes = VolumePasses(steady)
    else:
        passes = AXIS_PASSES[kind.scheme](steady)
    shapes = []
    for name, n, tiles in _passes_of(kind, device):
        shape = _fastest(n, tiles, device, getattr(passes, name), steady.line_steps)
        if shape is None:
            return {}
        shapes.append(shape)
    body = passes.body(*map(device.built, shapes))
    device.seconds_of(body.launch, 1, warmup=0)
    return {Choice(step, *shapes): body}


def _winner(steps: dict, steady: SteadyStep, device: "FusedAxisDevice") -> Choice:
    """Return the fastest of the steps where it clearly beats the library's.

    The library's plans and buffers come on top of the passes': where the device
    has no room for them, or no plan, the first of the steps, not ``raced``. Where
    a step fails in the race, the library's, not ``raced`` either.

    Args:
        steps (dict): The ``Body`` of each ``Choice`` raced.
        steady (SteadyStep): The step they take, for the library's.
        device (FusedAxisDevice): Whose steps they are.
    """
    plans, raced = [], steps
    try:
        plans = steady.plans()
        raced = {**steps, LIBRARY: steady.on_library(plans[0])}
        times = _best_times(raced, device, FINAL_SECONDS)
    except device.errors as e:
        if LIBRARY in raced and not isinstance(e, device.out_of_memory):
            _warn_failure("the steps raced last", e, device)
            return dataclasses.replace(LIBRARY, raced=False)
        say(f"{device.library}'s step was not timed ({type(e).__name__}: {e}).")
        return dataclasses.replace(next(iter(steps)), raced=False)
    finally:
        device.backend.release_run_buffers(plans)
    limit = FINAL_SHARE * times.pop(LIBRARY)
    fastest = min(times, key=times.__getitem__)
    return fastest if times[fastest] < limit else LIBRARY


def _fastest(
    n: int,
    tiles: tuple,
    device: "FusedAxisDevice",
    step_of: Callable[[Any], Callable],
    steps: int = 1,
) -> PassShape | None:
    """Return the fastest shape of a pass of length n, None where none runs.

    The slots and layouts together, each at the widest tile that runs: the padding
    decides which planes win. Then, in that layout, the slots and tiles together: a
    CUDA kernel that spills registers at its widest tile may be the fastest at another.

    Args:
        n (int): The length.
        tiles (tuple of int): Tiles to try, widest first.
        device (FusedAxisDevice): Whose passes are timed.
        step_of (Callable): Returns the launch to time, of a shape's passes: a
            family's own, as another's fastest shape is not its.
        steps (int): Whole steps the launch takes.

    Raises:
        Exception: One of ``device.errors``, the last refusal, where every
            shape that fits was refused.
    """
    widest, refused = {}, []
    for slots, layout in itertools.product(SLOTS, device.layouts):
        shapes = [PassShape(n, slots, tile, *layout) for tile in tiles]
        running = _running(shapes, device, step_of, refused, steps)
        widest.update(itertools.islice(running, 1))
    if not widest:
        if refused:
            raise refused[-1]  # a failure is not a win for the library
        else:
            return None
    best = _race(widest, device)
    if len(tiles) == 1:
        return best
    crossed = [
        best._replace(slots=slots, tile=tile)
        for slots, tile in itertools.product(SLOTS, tiles)
    ]
    running = dict(_running(crossed, device, step_of, refused, steps))
    return _race(running, device) if running else best


def _running(
    shapes: list,
    device: "FusedAxisDevice",
    step_of: Callable[[Any], Callable],
    refused: list,
    steps: int,
) -> Iterator[tuple[PassShape, Body]]:
    """Yield the shapes the device runs, each with its launch, run once.

    A refused shape's error is appended to ``refused``.
    """
    for shape in shapes:
        if device.fits(shape):
            step = step_of(device.built(shape))
            try:
                device.seconds_of(step, 1, warmup=0)
            except device.errors as e:
                refused.append(e)
                continue  # refused by this device: not a candidate
            yield shape, Body(step, steps)


def _race(steps: dict, device: "FusedAxisDevice") -> Any:
    """Return the key of the fastest step."""
    if len(steps) == 1:
        return next(iter(steps))
    best = _best_times(steps, device, TUNE_SECONDS)
    return min(best, key=best.__getitem__)


def _best_times(steps: dict, device: "FusedAxisDevice", seconds: float) -> dict:
    """Return the seconds a step takes in its best round.

    Args:
        steps (dict): The ``Body`` of each to time.
        device (FusedAxisDevice): Where they launch.
        seconds (float): What a timing lasts at least.
    """
    return tuning_cache.best_times(
        list(steps), TUNE_ROUNDS, lambda key: _timed(steps[key], device, seconds)
    )


def _timed(body: Body, device: "FusedAxisDevice", seconds: float) -> float:
    """Return the seconds a step takes.

    The launches of ``TUNE_STEPS`` steps, at least one, then, where they were shorter
    than ``seconds``, enough more to last that long: those are timed instead.
    """
    timed = functools.partial(
        device.seconds_of, body.launch, warmup=WARMUP_STEPS, looped=body.looped
    )
    first = max(1, TUNE_STEPS // body.steps)
    each = timed(first) / first
    calls = math.ceil(seconds / each)
    if calls > first:
        each = timed(calls) / calls
    return each / body.steps
