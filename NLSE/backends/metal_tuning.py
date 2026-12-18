"""Measure, once per device and grid, the Metal step's fastest settings.

A grid is ``(ny, nx)`` for a plane, ``(1, nx)`` for a line, ``(ny, nx, nz)``
for a volume: the context's, measured at batch 1.

VkFFT's ``coalescedMemory`` decides how its Metal kernels read memory, and the
fastest differs by grid: 32 B at 1024x1024, 16 B at 2048x2048 and 8 B at
4096x4096 on an M3 Max, where its own 64 B cost 0.35 ms a step at 2048x2048
(docs/optimization-log.md, "The tuner's batch"). So it is measured, on MLX's
command buffer as a segment runs, a lone plane on its convolution where the
setting lets VkFFT make one, and kept in ``metal_tuning.json`` in the cache
directory for ``tuning_cache.CACHE_LIFETIME``, under the lock and with the
helpers of ``tuning_cache``. ``NLSE_FORCE_TUNING=1`` measures again.

A radial line's run (``Segment.hankel``) has no VkFFT setting: what is measured
there, per rows and nodes and kept alike, is whether libnlse_metal's Hankel
product (kernels.metal hankel_gemm) steps faster than MLX's own matrix product,
which steps it otherwise: on an M3 Max 9 rows at 2304 and 3072 nodes ran 9 to
24% slower natively, 1 to 12 rows at 512 to 1024 nodes 15 to 57% faster
(docs/optimization-log.md, "Which product steps a radial line").
"""

import ctypes
import functools
import math
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from .. import _native
from ..kernels.metal_step import (
    PROPAGATOR_GRID,
    PROPAGATOR_SEPARABLE,
    MetalStep,
    device_name,
    new_serial,
    raise_failed_runs,
    run_params,
    vkfft_version,
    working_set_bytes,
)
from ..utils import CACHE_DIR_ENV, get_metal_tuning_cache_path, say
from . import tuning_cache

# Bytes of VkFFT's coalescedMemory measured: its own 64 and below, the
# fastest of each grid among them.
COALESCED_BYTES = (8, 16, 32, 64)
# coalescedMemory that leaves VkFFT's own choice; used, uncached, where all fail.
VKFFT_DEFAULT = 0
# 3: measured on MLX's command buffer, without the queue depth of 2's own queue;
# 4: on a lone plane's convolution where the setting lets it run; 5: the step by
# increment, out of place, its nonlinear pass reading the increment too.
CACHE_VERSION = "5"
CACHE_NAME = "Metal tuning"
LOCK_NAME = "metal_tuning.lock"
LABEL = "Metal"
# Steps run before and while timing a candidate, and passes over all of them,
# the second in reverse order so a drifting load favours none.
WARMUP_STEPS = 2
TUNE_STEPS = 20
TUNE_PASSES = 2
# Steps a radial product's candidate is timed over: 20 take 1 to 10 ms, near a
# run's fixed cost, and spread 16 to 80% run to run; 100 spread 1 to 13%
# (M3 Max, 515 to 2048 nodes, 9 and 16 rows).
PRODUCT_STEPS = 100
# Share of the device's recommendedMaxWorkingSetSize the contexts not in use
# may hold, a memory policy: a dropped one costs a rebuild, 3 to 9 ms at 1024²
# to 4096², and the rest is left to the arrays of the solver, MLX and the user.
# 1/8 is 4.7 GiB on a 40 GB M3 Max (six 4096² Yoshida contexts of 768 MiB).
CONTEXT_SHARE = 8


class Setting(NamedTuple):
    """What a grid's context is made with."""

    coalesced_bytes: int


class Product(NamedTuple):
    """Which matrix product steps a radial line: libnlse_metal's, or MLX's."""

    native: bool


# Where nothing is measured: VkFFT's own.
UNTUNED = Setting(VKFFT_DEFAULT)
# Where nothing is measured, and first on a tie: MLX's, the initial implementation.
MLX_PRODUCT = Product(native=False)

# Settings chosen in this process, by cache directory and ``_cache_key``:
# measured, even uncached or forced, or read from the cache, once a process.
_SETTLED: dict = {}


# The contexts kept, by thread, batch size, kind (a radial line's or not) and grid, the least recently used
# first, and their lock. One a thread: a context's last run is an MLX array, which
# MLX evaluates only in the thread that made it, and the next fill waits for it.
_contexts: OrderedDict = OrderedDict()
_contexts_lock = threading.Lock()


def tuned_step(grid: tuple, batch: int = 1, *, hankel: bool = False) -> MetalStep:
    """Return the grid's context, made with its measured setting, kept while it fits.

    Args:
        grid (tuple): The context grid, as MetalStep takes it.
        batch (int, optional): Fields a run propagates together.
        hankel (bool, optional): A radial line's context, which has no VkFFT
            setting to measure.

    Returns:
        MetalStep: Shared by every run on this grid and batch size in this
        thread while it is kept.
    """
    key = (threading.get_ident(), batch, hankel, *grid)
    with _contexts_lock:
        step = _contexts.pop(key, None)
        if step is None and hankel:
            step = MetalStep(grid, batch=batch, hankel=True)
        elif step is None:
            step = MetalStep(grid, *setting(grid), batch)
        _contexts[key] = step
        _drop_over_budget()
    return step


def _name(grid: tuple) -> str:
    """Return a grid as the cache and the messages write it: ``64x64x32``."""
    return "x".join(map(str, grid))


def trim_contexts() -> None:
    """Drop the least recent contexts while those kept exceed the budget.

    Called after a run as well, since a run's buffers are made on first use.
    """
    with _contexts_lock:
        _drop_over_budget()


def forget_contexts() -> None:
    """Drop every context kept; one still in use is freed once its user is done."""
    with _contexts_lock:
        _contexts.clear()


def _drop_over_budget() -> None:
    """Drop references, least recent first, never the last used; the lock held.

    A context is never closed here: a thread still running on it holds its
    own reference, and the context is freed with the last one.
    """
    budget = working_set_bytes() // CONTEXT_SHARE
    while (
        len(_contexts) > 1
        and sum(step.context_bytes() for step in _contexts.values()) > budget
    ):
        _contexts.popitem(last=False)


def setting(grid: tuple) -> Setting:
    """Return the grid's fastest setting, cached or measured.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.

    Returns:
        Setting: ``UNTUNED`` while another process measures it, or where every
            candidate failed, which is not cached.
    """
    chosen = _chosen(_cache_key(grid), functools.partial(_measured, grid), _usable)
    return UNTUNED if chosen is None else chosen


def hankel_product(nodes: int, rows: int) -> Product:
    """Return which product steps a radial line's run faster, cached or measured.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a run steps: the context's batch.

    Returns:
        Product: ``MLX_PRODUCT`` while another process measures, or where both
            failed, which is not cached.
    """
    import mlx.core as mx  # the MLX backend's alone: imported once it tunes

    key = f"{device_name()} hankel {rows}x{nodes} MLX {mx.__version__}"
    measure = functools.partial(_measured_product, nodes, rows)
    chosen = _chosen(key, measure, _usable_product)
    return MLX_PRODUCT if chosen is None else chosen


def _chosen(key: str, measure: Any, usable: Any) -> Any:
    """Return the choice ``key`` names: settled this process, cached, or measured.

    Args:
        key (str): The cache's key.
        measure (Callable[[], Any]): Measures; None where nothing was.
        usable (Callable[[Any], Any]): A cached entry's choice, None where unusable.

    Returns:
        Any: The choice, or None where it is not measured (another process
            measures, or every candidate failed), asked again next time.
    """
    path = tuning_cache.cache_path(get_metal_tuning_cache_path, LABEL)
    settled = (os.environ.get(CACHE_DIR_ENV), key)
    if settled in _SETTLED:
        return _SETTLED[settled]
    cached = (
        None
        if tuning_cache.forced_tuning() or path is None
        else tuning_cache.read_entries(path, CACHE_VERSION, CACHE_NAME).get(key)
    )
    chosen = usable(cached)
    if chosen is None:
        chosen = _measure_and_store(measure, path, key)
    if chosen is not None:
        _SETTLED[settled] = chosen
    return chosen


def _cache_key(grid: tuple) -> str:
    """Return what an entry is a statement about: device, grid and VkFFT."""
    return f"{device_name()} {_name(grid)} VkFFT {vkfft_version()}"


def _usable_product(entry: Any) -> Product | None:
    """Return a cached entry's product if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.

    Returns:
        Product or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict) or type(entry.get("native")) is not bool:
        return None
    return Product(entry["native"]) if tuning_cache.fresh(entry) else None


def _usable(entry: Any) -> Setting | None:
    """Return a cached entry's setting if ``_entry`` could have made it, fresh.

    Args:
        entry (Any): What the cache holds under a key.

    Returns:
        Setting or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    coalesced = entry.get("coalesced_bytes")
    if type(coalesced) is not int or coalesced not in COALESCED_BYTES:
        return None
    return Setting(coalesced) if tuning_cache.fresh(entry) else None


def _entry(value: Setting | Product) -> dict:
    """Return the cache entry of a measured choice, stamped now.

    Args:
        value (Setting or Product): From ``_measure`` or ``_measured_product``.

    Returns:
        dict: The choice's fields and ``timestamp``.
    """
    return {
        **value._asdict(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _measure_and_store(measure: Any, path: Path | None, key: str) -> Any:
    """Measure under the lock, and cache what was chosen.

    Args:
        measure (Callable[[], Any]): Measures; None where every candidate failed.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): The cache's key.

    Returns:
        Any: The choice; None without measuring while another process holds the
            lock (shortcut: this process keeps the default for it), and
            uncached where every candidate failed.
    """
    if path is None:
        return measure()
    with tuning_cache.measuring(path.with_name(LOCK_NAME), LABEL) as held:
        if not held:
            say(
                "Another process is tuning the Metal step: this one keeps the defaults."
            )
            return None
        best = measure()
        if best is not None:  # every candidate failed: measured again next time
            added = {key: _entry(best)}
            tuning_cache.store(path, added, CACHE_VERSION, CACHE_NAME, LABEL)
    return best


def _measured(grid: tuple) -> Setting | None:
    """Measure a grid, saying so before and after; None if every candidate failed."""
    say(f"Tuning the Metal step for {_name(grid)}, once for this device...")
    best = _measure(grid)
    if best is None:
        say(f"Metal step on {_name(grid)}: every candidate failed, the defaults kept.")
    else:
        say(
            f"Metal step on {_name(grid)}: VkFFT coalescedMemory"
            f" {best.coalesced_bytes} B."
        )
    return best


def _measure(grid: tuple) -> Setting | None:
    """Return the fastest of ``COALESCED_BYTES``, best of ``TUNE_PASSES`` each.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.

    Returns:
        Setting or None:
            The smaller value on a tie; None if every ``coalescedMemory`` failed.
    """
    candidates = [Setting(c) for c in COALESCED_BYTES]
    return _fastest(candidates, functools.partial(_time_candidate, grid))


def _measured_product(nodes: int, rows: int) -> Product | None:
    """Time both products, saying so before and after; None if both failed."""
    shape = f"{rows} rows of {nodes} nodes"
    say(f"Timing the radial product on {shape}, once for this device...")
    candidates = [MLX_PRODUCT, Product(native=True)]
    best = _fastest(candidates, functools.partial(_time_product, nodes, rows))
    if best is None:
        say(f"Radial product on {shape}: both failed, MLX's kept.")
    else:
        say(f"Radial product on {shape}: {'native' if best.native else 'MLX'}.")
    return best


def _fastest(candidates: list, time_candidate: Any) -> Any:
    """Return the fastest of ``candidates``, the first on a tie; None if all fail.

    Args:
        candidates (list): What is timed.
        time_candidate (Callable[[Any], float]): Seconds a candidate takes,
            inf where it fails.

    Raises:
        DeviceError: If a native run this thread issued before failed: checked
            first, so its failure is never taken for a candidate's.
    """
    raise_failed_runs(_native.load_mlx_extension())
    best = dict.fromkeys(candidates, math.inf)
    for p in range(TUNE_PASSES):
        order = candidates if p % 2 == 0 else candidates[::-1]
        for candidate in order:
            seconds = time_candidate(candidate)
            best[candidate] = min(best[candidate], seconds)
    ran = [c for c in candidates if math.isfinite(best[c])]
    return min(ran, key=best.__getitem__) if ran else None


def _time_candidate(grid: tuple, candidate: Setting) -> float:
    """Return the seconds ``TUNE_STEPS`` steps take, or inf where they fail.

    A Lie step without nonlinearity or potential, whose cost does not depend
    on the setting, on a zeroed MLX field, run as a segment's: one primitive of
    ``_nlse_mlx`` in MLX's command buffer, on the context's own propagator of
    ones. A refusal raises when the run is issued, a Metal failure when it is
    evaluated or checked (``failed_runs``).

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.
        candidate (Setting): What the context is made with.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    import mlx.core as mx  # the MLX backend's alone: imported once it tunes

    try:
        step = MetalStep(grid, *candidate)
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    try:
        step.rows()[...] = 1
        step.columns()[...] = 1
        step.offsets()[...] = 0
        field = mx.zeros((1, *grid), mx.complex64)
        return _time_native(step, field, {}, TUNE_STEPS)
    except RuntimeError as e:
        say(f"Metal step on {_name(grid)}: {candidate} fails ({e}).")
        return math.inf
    finally:
        step.close()


def _time_product(nodes: int, rows: int, candidate: Product) -> float:
    """Return the seconds ``PRODUCT_STEPS`` radial steps take, or inf where they fail.

    A Lie step without nonlinearity: natively ``_time_candidate``'s on a radial
    context; on MLX, the solver's kernels (mlx_kernels.radial_multiply, then
    square_mod_nl_prop). Zeros throughout: the time is the shape's.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a step takes.
        candidate (Product): Which product.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    import mlx.core as mx  # the MLX backend's alone: imported once it tunes

    from ..kernels.mlx_kernels import radial_multiply, square_mod_nl_prop

    matrix = mx.zeros((nodes, nodes), mx.float32)
    scale = mx.ones((nodes,), mx.float32)
    field = mx.zeros((rows, 1, nodes), mx.complex64)
    if not candidate.native:
        multiplier = mx.zeros((nodes,), mx.complex64)
        mx.eval(field, matrix, scale, multiplier)
        start = 0.0
        for k in range(WARMUP_STEPS + PRODUCT_STEPS):
            if k == WARMUP_STEPS:
                mx.eval(field)
                start = time.perf_counter()
            field = radial_multiply(field, multiplier, matrix, scale, True)
            field = square_mod_nl_prop(field, 1.0, 0.0, 0.0, 1.0)
        mx.eval(field)
        return time.perf_counter() - start
    try:
        step = MetalStep((1, nodes), batch=rows, hankel=True)
    except RuntimeError as e:
        say(f"Radial product on {rows}x{nodes}: native fails ({e}).")
        return math.inf
    try:
        step.grid()[...] = 1
        return _time_native(step, field, {"hankel": [matrix, scale]}, PRODUCT_STEPS)
    except (RuntimeError, ValueError) as e:
        say(f"Radial product on {rows}x{nodes}: native fails ({e}).")
        return math.inf
    finally:
        step.close()


def _time_native(step: MetalStep, field: Any, bound: dict, steps: int) -> float:
    """Return the seconds steps Lie steps of step's take, after ``WARMUP_STEPS``.

    One primitive of ``_nlse_mlx`` each, in MLX's command buffer. A refusal
    raises when the run is issued, a Metal failure when it is evaluated or
    checked (``failed_runs``).

    Args:
        step (MetalStep): The context, filled.
        field (mx.array): Zeros, ``(batch, *grid)`` complex64.
        bound (dict): The run's keyword arrays: a radial line's ``hankel``.
        steps (int): Steps timed.

    Raises:
        RuntimeError: If the library refuses a run, or a command buffer failed.
    """
    import mlx.core as mx  # the MLX backend's alone: imported once it tunes

    extension = _native.load_mlx_extension()
    # alive while the runs copy them; one serial, as the rows stay put
    serial = new_serial()
    propagator = PROPAGATOR_GRID if step.hankel else PROPAGATOR_SEPARABLE
    warmup = run_params(
        WARMUP_STEPS, after=(1.0,), propagator=propagator, serial=serial
    )
    timed = run_params(steps, after=(1.0,), propagator=propagator, serial=serial)
    # each run holds the field's only reference: MLX donates its buffer
    address = ctypes.addressof(warmup)
    (field,) = extension.run(field, step.handle, address, [], [], **bound)
    mx.eval(field)
    start = time.perf_counter()
    address = ctypes.addressof(timed)
    (field,) = extension.run(field, step.handle, address, [], [], **bound)
    mx.eval(field)
    seconds = time.perf_counter() - start
    failure = extension.failed_runs()  # a failed buffer's time is not the step's
    if failure:
        raise RuntimeError(f"a command buffer failed: {failure}")
    return seconds
