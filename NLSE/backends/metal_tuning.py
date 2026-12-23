"""Measure, once per device and grid, the Metal step's fastest settings.

A grid is ``(ny, nx)`` for a plane, ``(1, nx)`` for a line, ``(ny, nx, nz)``
for a volume: the context's, measured at batch 1, and again at
``BATCHED_PLANES`` for a batch of planes the fused passes may step.

VkFFT's ``coalescedMemory`` decides how its Metal kernels read memory, and the
fastest differs by grid: 32 B at 1024x1024, 16 B at 2048x2048 and 8 B at
4096x4096 on an M3 Max, where its own 64 B cost 0.35 ms a step at 2048x2048
(docs/optimization-log.md, "The tuner's batch"). So it is measured, on MLX's
command buffer as a segment runs, a lone plane on its convolution where the
setting lets VkFFT make one, and kept in ``metal_tuning.json`` in the cache
directory for ``tuning_cache.CACHE_LIFETIME``, under the lock and with the
helpers of ``tuning_cache``. ``NLSE_FORCE_TUNING=1`` measures again.

Then whether a plane of powers of two steps its split runs on the two fused
passes (native/metal/fused_axis.metal) rather than VkFFT, and how many columns
a group of the first takes: 4 at 1024x1024 and 2048x2048, 2 at 4096x4096 on an
M3 Max, where a Kerr step takes 0.78, 0.48 and 0.50 of VkFFT's time
(docs/optimization-log.md, "A split step in two fused passes on Metal").

Then the first local RK4 run of a plane that takes them, and its first scalar
non-local split run, each time their own columns, in passes of one axis, against
VkFFT's step (``rk4_setting``, ``nonlocal_setting``): on an M3 Max RK4 keeps VkFFT
on a lone 1024x1024 plane and takes 2 to 4 columns at 2048x2048 and 1 at
4096x4096, a non-local run the most columns that fit from 512x512 up.

A radial line's run (``Segment.hankel``) has no VkFFT setting: what is measured
there, per rows, nodes and non-locality and kept alike, is whether libnlse_metal's
Hankel product (kernels.metal hankel_gemm) steps at least ``NATIVE_MARGIN``
faster than MLX's own matrix product, which steps it otherwise
(docs/optimization-log.md, "Which product steps a radial line").
"""

import contextlib
import ctypes
import functools
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator
from enum import Enum
from pathlib import Path
from typing import NamedTuple, TypeVar

import mlx.core as mx

from .. import _native
from ..kernels.metal_step import (
    PROPAGATOR_AXES,
    PROPAGATOR_GRID,
    PROPAGATOR_SEPARABLE,
    MetalStep,
    RunParams,
    device_name,
    most_fused_columns,
    new_serial,
    raise_failed_runs,
    rk4_params,
    run_params,
    vkfft_version,
    working_set_bytes,
)
from ..kernels.mlx_kernels import (
    nl_prop_without_V,
    radial_multiply,
    square_mod_nl_prop,
)
from ..utils import CACHE_DIR_ENV, get_metal_tuning_cache_path, say
from . import tuning_cache
from .tuning_cache import TUNE_STEPS, WARMUP_STEPS

# Bytes of VkFFT's coalescedMemory measured: its own 64 and below, the
# fastest of each grid among them.
COALESCED_BYTES = (8, 16, 32, 64)
# Columns a group of the fused column pass takes, measured where they fit.
FUSED_COLUMNS = (1, 2, 4, 8, 16)
# coalescedMemory that leaves VkFFT's own choice; used, uncached, where all fail.
VKFFT_DEFAULT = 0
# Bumped whenever a cached entry stops meaning what it meant; "7" added RK4's
# settings.
CACHE_VERSION = "7"
CACHE_NAME = "Metal tuning"
LOCK_NAME = "metal_tuning.lock"
LABEL = "Metal"
# Steps an RK4 candidate is timed over: an RK4 step holds four transform pairs
# where Lie's holds one, so half of TUNE_STEPS keeps the race under 10 s at
# 4096x4096 (M3 Max).
RK4_TUNE_STEPS = 10
# Planes a batch is measured on: VkFFT steps several by separate transforms and
# a lone one by a convolution, so the fused passes gain more on a batch.
BATCHED_PLANES = 2
# Passes over all the candidates, every other one reversed so a drifting load favours
# none. Beside a process stepping 2048² on the GPU, 2 picked a coalescedMemory 12 to
# 50% slower 8 times of 20 at 1024² and at 2048², 8 did 0 and 2 times (M3 Max).
TUNE_PASSES = 8
# Steps a radial product's candidate is timed over: 20 take 1 to 10 ms, near a
# run's fixed cost, and spread 16 to 80% run to run; 100 spread 1 to 13%
# (M3 Max, 515 to 2048 nodes, 9 and 16 rows).
PRODUCT_STEPS = 100
# Share of the replaced step's time a native product or passes of one axis must
# save to step instead: one measurement's native/MLX ratio strays 1.3 to 4.8%
# from the median of ten at 1536 to 4096 nodes (M3 Max, MLX 0.32,
# docs/optimization-log.md "Which product steps a radial line").
NATIVE_MARGIN = 0.05
# Share of the device's recommendedMaxWorkingSetSize the contexts not in use
# may hold, a memory policy: a dropped one costs a rebuild, 3 to 9 ms at 1024²
# to 4096², and the rest is left to the arrays of the solver, MLX and the user.
# 1/8 is 4.7 GiB on a 40 GB M3 Max (six 4096² Yoshida contexts of 768 MiB).
CONTEXT_SHARE = 8


class Setting(NamedTuple):
    """What a grid's context is made with."""

    coalesced_bytes: int
    fused_columns: int = 0  # 0 keeps VkFFT's step


class Product(Enum):
    """Which matrix product steps a radial line."""

    MLX = "mlx"  # MLX's (mlx_kernels.radial_multiply): where nothing is measured
    NATIVE = "native"  # libnlse_metal's hankel_gemm, inside the native run


# What a tuner chooses: a grid's setting, or a radial line's product.
Choice = TypeVar("Choice", Setting, Product)

# Where nothing is measured: VkFFT's own.
UNTUNED = Setting(VKFFT_DEFAULT)

# Choices made in this process, by cache directory and key: measured, even
# uncached or forced, or read from the cache, once a process.
_SETTLED: dict[tuple[str | None, str], Setting | Product] = {}


# The contexts kept, by thread, batch size, kind (a radial line's, the setting's
# tuner) and grid, the least recently used first, and their lock. One a thread: a
# context's last run is an MLX array, which MLX evaluates only in the thread that
# made it, and the next fill waits for it.
_contexts: OrderedDict = OrderedDict()
_contexts_lock = threading.Lock()


def tuned_step(
    grid: tuple,
    batch: int = 1,
    *,
    hankel: bool = False,
    choose: Callable[[tuple, int], Setting] | None = None,
) -> MetalStep:
    """Return the grid's context, made with its measured setting, kept while it fits.

    Args:
        grid (tuple): The context grid, as MetalStep takes it.
        batch (int, optional): Fields a run propagates together.
        hankel (bool, optional): A radial line's context, which has no VkFFT
            setting to measure.
        choose (Callable[[tuple, int], Setting], optional): What measures the setting
            of a plane's run: ``rk4_setting``, ``nonlocal_setting``, or None for
            ``setting``.

    Returns:
        MetalStep: Shared by every run on this grid and batch size in this
        thread while it is kept.
    """
    # without fused columns every setting is the split step's: one context
    if choose is None or not _fused_columns(grid):
        choose = setting
    key = (threading.get_ident(), batch, hankel, choose, *grid)
    with _contexts_lock:
        step = _contexts.pop(key, None)
        if step is None and hankel:
            step = MetalStep(grid, batch=batch, hankel=True)
        elif step is None:
            step = MetalStep(grid, *choose(grid, batch), batch=batch)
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


def setting(grid: tuple, batch: int = 1) -> Setting:
    """Return the grid's fastest setting, cached or measured.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.
        batch (int, optional): Fields a run propagates together.

    Returns:
        Setting: ``UNTUNED`` while another process measures it, or where every
            candidate failed, which is not cached.
    """
    planes = min(batch, BATCHED_PLANES) if _fused_columns(grid) else 1
    measure = functools.partial(_measured, grid, planes)
    key = _cache_key(grid, planes)
    chosen = _chosen(key, measure, functools.partial(_usable, grid))
    return UNTUNED if chosen is None else chosen


def rk4_setting(grid: tuple, batch: int = 1) -> Setting:
    """Return what a local RK4 run of a plane is made with, cached or measured.

    Its fused columns take the operator's term per axis in passes of one axis, a
    column count of its own: at 4096x4096 on an M3 Max RK4 steps 25% slower on
    the split step's. With none, RK4 runs on the full operator by VkFFT.

    Args:
        grid (tuple): As ``setting`` takes it.
        batch (int, optional): Fields a run propagates together.

    Returns:
        Setting: The split step's coalescedMemory and no fused columns where the grid
            takes none, while another process measures, or where every
            candidate failed, which is not cached.
    """
    return _own_setting(grid, batch, "RK4", _time_rk4)


def nonlocal_setting(grid: tuple, batch: int = 1) -> Setting:
    """Return what a scalar non-local split run of a plane is made with, as ``rk4_setting``.

    Its passes smooth the intensity along each axis too, and take columns of their
    own: at 512x512 on an M3 Max a batch steps 14% faster on 16 than on the 8 of
    the split step's. With none, VkFFT smooths and steps.

    Args:
        grid (tuple): As ``setting`` takes it.
        batch (int, optional): Fields a run propagates together.

    Returns:
        Setting: As ``rk4_setting`` returns it.
    """
    time_run = functools.partial(_time_candidate, nonlocal_response=1)
    return _own_setting(grid, batch, "A non-local step", time_run)


def _own_setting(
    grid: tuple, batch: int, run: str, time_run: Callable[[tuple, int, Setting], float]
) -> Setting:
    """Return the setting of a run that times columns of its own, cached or measured.

    Args:
        grid (tuple): As ``setting`` takes it.
        batch (int): Fields a run propagates together.
        run (str): The run, as the messages and the cache's key name it.
        time_run (Callable[[tuple, int, Setting], float]): Its seconds on a grid, of
            planes, with a candidate: ``_time_rk4``.

    Returns:
        Setting: As ``rk4_setting`` returns it.
    """
    whole = setting(grid, batch)._replace(fused_columns=0)
    if whole == UNTUNED or not _fused_columns(grid):
        return whole
    planes = min(batch, BATCHED_PLANES)
    measure = functools.partial(_measured_own, run, time_run, grid, planes, whole)
    key = f"{_cache_key(grid, planes)} {run}"
    chosen = _chosen(key, measure, functools.partial(_usable, grid))
    return whole if chosen is None else chosen


def hankel_product(nodes: int, rows: int, *, non_local: bool) -> Product:
    """Return which product steps a radial line's run, cached or measured.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a run steps: the context's batch.
        non_local (bool): Whether the run smooths the intensity: two products
            more a step, which change the choice (``_product_key``).

    Returns:
        Product: ``Product.MLX`` while another process measures, or where both
            failed, which is not cached.
    """
    measure = functools.partial(_measured_product, nodes, rows, non_local)
    key = _product_key(nodes, rows, non_local)
    chosen = _chosen(key, measure, _usable_product)
    return Product.MLX if chosen is None else chosen


def _product_key(nodes: int, rows: int, non_local: bool) -> str:
    """Return what a radial line's entry is a statement about.

    The device, rows and nodes, the non-locality (whole runs on an M3 Max take
    0.58 to 0.94 of MLX's time natively non-local, 0.64 to 1.05 local, 2048 x
    64, 3072 x 9 and 4096 x 16 changing sides), MLX's version, and
    libnlse_metal's ABI version (``_native.ABI_VERSIONS``, the only one it
    loads). Not the method: an RK4 run's ratio is 0.01 to 0.14 below a Lie
    run's at each of 9 shapes, no more than the Lie timing's own 2 to 7% from
    whole Lie runs (docs/optimization-log.md, "Which product steps a radial
    line").
    """
    locality = "non-local" if non_local else "local"
    return (
        f"{device_name()} hankel {rows}x{nodes} {locality} MLX {mx.__version__}"
        f" libnlse_metal ABI {_native.ABI_VERSIONS['metal']}"
    )


def _chosen(
    key: str,
    measure: Callable[[], Choice | None],
    usable: Callable[[object], Choice | None],
) -> Choice | None:
    """Return the choice ``key`` names: settled this process, cached, or measured.

    Args:
        key (str): The cache's key.
        measure (Callable[[], Choice | None]): Measures; None where nothing was.
        usable (Callable[[object], Choice | None]): A cached entry's choice,
            None where unusable.

    Returns:
        Choice or None: The choice, or None where it is not measured (another
            process measures, or every candidate failed), asked again next time.
    """
    path = tuning_cache.cache_path(get_metal_tuning_cache_path, LABEL)
    settled = (os.environ.get(CACHE_DIR_ENV), key)
    if settled in _SETTLED:
        # a key's choice is this measure's: a setting's keys and a product's differ
        return _SETTLED[settled]  # ty: ignore[invalid-explicit-return]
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


def _cache_key(grid: tuple, planes: int) -> str:
    """Return what an entry is a statement about: device, shape, VkFFT and libnlse_metal."""
    return (
        f"{device_name()} {_name(grid)} x{planes} VkFFT {vkfft_version()}"
        f" libnlse_metal ABI {_native.ABI_VERSIONS['metal']}"
    )


def _usable_product(entry: object) -> Product | None:
    """Return a cached entry's product if ``_entry`` could have made it, fresh.

    Args:
        entry (object): What the cache holds under a key.

    Returns:
        Product or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    product = entry.get("product")
    if not isinstance(product, str) or product not in {p.value for p in Product}:
        return None
    return Product(product) if tuning_cache.fresh(entry) else None


def _usable(grid: tuple, entry: object) -> Setting | None:
    """Return a cached entry's setting if ``_entry`` could have made it, fresh.

    Args:
        grid (tuple): The entry's grid.
        entry (object): What the cache holds under a key.

    Returns:
        Setting or None: None where the entry is missing, malformed or stale.
    """
    if not isinstance(entry, dict):
        return None
    coalesced, columns = entry.get("coalesced_bytes"), entry.get("fused_columns")
    if type(coalesced) is not int or coalesced not in COALESCED_BYTES:
        return None
    if type(columns) is not int or columns not in (0, *_fused_columns(grid)):
        return None
    return Setting(coalesced, columns) if tuning_cache.fresh(entry) else None


def _entry(value: Setting | Product) -> dict:
    """Return the cache entry of a measured choice, stamped now.

    Args:
        value (Setting or Product): From ``_measure`` or ``_measured_product``.

    Returns:
        dict: The choice's fields (a product's ``product``, its value) and
            ``timestamp``.
    """
    fields = value._asdict() if isinstance(value, Setting) else {"product": value.value}
    return tuning_cache.stamped(fields)


def _measure_and_store(
    measure: Callable[[], Choice | None], path: Path | None, key: str
) -> Choice | None:
    """Measure under the lock, and cache what was chosen.

    Args:
        measure (Callable[[], Choice | None]): Measures; None where every
            candidate failed.
        path (Path or None):
            The cache file; None where it cannot be made, and nothing is cached.
        key (str): The cache's key.

    Returns:
        Choice or None: The choice; None without measuring while another
            process holds the lock (shortcut: this process keeps the default
            for it), and uncached where every candidate failed.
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


def _measured(grid: tuple, planes: int) -> Setting | None:
    """Measure a grid, saying so before and after; None if every candidate failed."""
    shape = f"a batch of {_name(grid)}" if planes > 1 else _name(grid)
    say(f"Tuning the Metal step for {shape}, once for this device...")
    best = _measure(grid, planes)
    if best is None:
        say(f"Metal step on {shape}: every candidate failed, the defaults kept.")
    else:
        fused = best.fused_columns
        passes = f"fused passes, {fused} columns a group" if fused else "VkFFT's step"
        say(
            f"Metal step on {shape}: VkFFT coalescedMemory"
            f" {best.coalesced_bytes} B, {passes}."
        )
    return best


def _fused_columns(grid: tuple) -> list[int]:
    """Return the ``FUSED_COLUMNS`` the grid's context takes; [] where none."""
    return [c for c in FUSED_COLUMNS if c <= most_fused_columns(grid)]


def _measure(grid: tuple, planes: int) -> Setting | None:
    """Return the fastest of ``COALESCED_BYTES``, then the fastest fused step beside it.

    Best of ``TUNE_PASSES`` each, the fused step where it takes ``NATIVE_MARGIN``
    less time. The fused step does not read ``coalescedMemory``, which the
    grid's other runs (on a full propagator) do.

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.
        planes (int): Fields a step takes.

    Returns:
        Setting or None:
            The smaller bytes on a tie; None if every ``coalescedMemory`` failed.
    """
    time_candidate = functools.partial(_time_candidate, grid, planes)
    best = _fastest([Setting(c) for c in COALESCED_BYTES], time_candidate)
    if best is None:
        return None
    chosen = _with_columns(best, grid, time_candidate)
    return best if chosen is None else chosen


def _with_columns(
    whole: Setting, grid: tuple, time_candidate: Callable[[Setting], float]
) -> Setting | None:
    """Return ``whole``, or a fused step taking ``NATIVE_MARGIN`` less time.

    Args:
        whole (Setting): What steps without fused columns.
        grid (tuple): The context grid.
        time_candidate (Callable[[Setting], float]): As ``_best_times`` takes it.

    Returns:
        Setting or None: ``whole`` untimed where the grid takes no fused columns;
            None where every candidate failed.
    """
    fused = [whole._replace(fused_columns=c) for c in _fused_columns(grid)]
    if not fused:
        return whole
    seconds = _best_times([whole, *fused], time_candidate)
    fastest = min(fused, key=seconds.__getitem__)
    if _clearly_faster(seconds[fastest], seconds[whole]):
        return fastest
    return whole if math.isfinite(seconds[whole]) else None


def _clearly_faster(new: float, replaced: float) -> bool:
    """Return whether ``new`` seconds, inf for a failure, are ``NATIVE_MARGIN`` under ``replaced``."""
    return math.isfinite(new) and new <= (1 - NATIVE_MARGIN) * replaced


def _measured_product(nodes: int, rows: int, non_local: bool) -> Product | None:
    """Time both products, saying so before and after; None if both failed."""
    locality = "non-local" if non_local else "local"
    shape = f"{rows} {locality} rows of {nodes} nodes"
    say(f"Timing the radial product on {shape}, once for this device...")
    time_product = functools.partial(_time_product, nodes, rows, non_local)
    best = _faster_product(_best_times(list(Product), time_product))
    if best is None:
        say(f"Radial product on {shape}: both failed, MLX's kept.")
    else:
        say(f"Radial product on {shape}: {best.value}.")
    return best


def _faster_product(seconds: dict[Product, float]) -> Product | None:
    """Return the native product where it takes ``NATIVE_MARGIN`` less time, else MLX's.

    Args:
        seconds (dict): Each product's seconds, inf where it failed.

    Returns:
        Product or None: None where both failed.
    """
    native, mlx = seconds[Product.NATIVE], seconds[Product.MLX]
    if math.isinf(native) and math.isinf(mlx):
        return None
    return Product.NATIVE if _clearly_faster(native, mlx) else Product.MLX


def _measured_own(
    run: str,
    time_run: Callable[[tuple, int, Setting], float],
    grid: tuple,
    planes: int,
    whole: Setting,
) -> Setting | None:
    """Time a run on each column count, saying so before and after; None if all fail."""
    shape = f"a batch of {_name(grid)}" if planes > 1 else _name(grid)
    say(f"{run}: timing the Metal step for {shape}, once for this device...")
    best = _with_columns(whole, grid, functools.partial(time_run, grid, planes))
    if best is None:
        say(f"{run} on {shape}: every candidate failed, VkFFT's step kept.")
    elif best.fused_columns:
        columns = best.fused_columns
        say(f"{run} on {shape}: passes of one axis, {columns} columns a group.")
    else:
        say(f"{run} on {shape}: VkFFT's step.")
    return best


def _fastest(
    candidates: list[Choice], time_candidate: Callable[[Choice], float]
) -> Choice | None:
    """Return the fastest of ``candidates``, the first on a tie; None if all fail.

    Args:
        candidates (list): What is timed.
        time_candidate (Callable[[Choice], float]): Seconds a candidate takes,
            inf where it fails.

    Raises:
        DeviceError: As ``_best_times``.
    """
    best = _best_times(candidates, time_candidate)
    ran = [c for c in candidates if math.isfinite(best[c])]
    return min(ran, key=best.__getitem__) if ran else None


def _best_times(
    candidates: list[Choice], time_candidate: Callable[[Choice], float]
) -> dict[Choice, float]:
    """Return each candidate's least seconds over ``TUNE_PASSES``, inf where it fails.

    Args:
        candidates (list): What is timed, in this order on even passes and
            reversed on odd ones, so a drifting load favours none.
        time_candidate (Callable[[Choice], float]): Seconds a candidate takes,
            inf where it fails.

    Raises:
        DeviceError: If a native run this thread issued before failed: checked
            first, so its failure is never taken for a candidate's.
    """
    raise_failed_runs(_native.load_mlx_extension())
    return tuning_cache.best_times(candidates, TUNE_PASSES, time_candidate)


@contextlib.contextmanager
def _reporting_failure(failure: str, *errors: type[Exception]) -> Generator[None]:
    """Say ``failure`` where one of ``errors`` leaves the block, which it ends."""
    try:
        yield
    except errors as e:
        say(f"{failure} ({e}).")


def _time_candidate(
    grid: tuple, planes: int, candidate: Setting, nonlocal_response: int = 0
) -> float:
    """Return the seconds ``TUNE_STEPS`` steps of one plane take, or inf where they fail.

    A Lie step without nonlinearity or potential, whose cost does not depend
    on the setting, on a zeroed MLX field, run as a segment's: one primitive of
    ``_nlse_mlx`` in MLX's command buffer, on the context's own propagator of
    ones. A refusal raises when the run is issued, a Metal failure when it is
    evaluated or checked (``failed_runs``).

    Args:
        grid (tuple): ``(ny, nx)``, ``(1, nx)`` or ``(ny, nx, nz)``.
        planes (int): Fields a step takes; the steps are divided by it.
        candidate (Setting): What the context is made with.
        nonlocal_response (int, optional): 1 for a step on the smoothed intensity.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    failure = f"Metal step on {_name(grid)}: {candidate} fails"
    with (
        _reporting_failure(failure, RuntimeError),
        contextlib.closing(MetalStep(grid, *candidate, batch=planes)) as step,
    ):
        step.rows()[...] = 1
        step.columns()[...] = 1
        step.offsets()[...] = 0
        if nonlocal_response:
            step.response()[...] = 1
        field = mx.zeros((planes, *grid), mx.complex64)
        program = _lie_program(nonlocal_response=nonlocal_response)
        return _time_native(step, field, {}, TUNE_STEPS // planes, program)
    return math.inf


def _time_rk4(grid: tuple, planes: int, candidate: Setting) -> float:
    """Return the seconds ``RK4_TUNE_STEPS`` steps of one plane take, inf where they fail.

    ``_time_candidate``'s run, RK4's: no potential, loss or interaction to read,
    which every candidate would alike.

    Args:
        grid (tuple): ``(ny, nx)``.
        planes (int): Fields a step takes; the steps are divided by it.
        candidate (Setting): What the context is made with: with fused columns a
            term per axis, else the full operator.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    axes = candidate.fused_columns > 0
    program = functools.partial(
        rk4_params,
        rk4_dz=1.0,
        propagator=PROPAGATOR_AXES if axes else PROPAGATOR_GRID,
    )
    failure = f"RK4 on {_name(grid)}: {candidate} fails"
    with (
        _reporting_failure(failure, RuntimeError),
        contextlib.closing(MetalStep(grid, *candidate, batch=planes)) as step,
    ):
        for factor in (step.rows(), step.columns()) if axes else (step.grid(),):
            factor[...] = 1
        field = mx.zeros((planes, *grid), mx.complex64)
        return _time_native(step, field, {}, RK4_TUNE_STEPS // planes, program)
    return math.inf


def _time_product(nodes: int, rows: int, non_local: bool, candidate: Product) -> float:
    """Return the seconds ``PRODUCT_STEPS`` radial Lie steps take, inf where they fail.

    A Lie step without nonlinearity, smoothing the intensity where non-local.
    Zeros throughout: the time is the shape's.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a step takes.
        non_local (bool): Whether a step smooths the intensity.
        candidate (Product): Which product.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    if candidate is Product.NATIVE:
        return _time_native_product(nodes, rows, non_local)
    else:
        return _time_mlx_product(nodes, rows, non_local)


def _time_mlx_product(nodes: int, rows: int, non_local: bool) -> float:
    """Return the seconds ``PRODUCT_STEPS`` steps take on MLX's, or inf where MLX fails.

    MLX raises RuntimeError where it cannot allocate (``metal::malloc``, an
    array over the device's largest buffer) or run.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a step takes.
        non_local (bool): Whether a step smooths the intensity.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    try:
        matrix = mx.zeros((nodes, nodes), mx.float32)
        scale = mx.ones((nodes,), mx.float32)
        multiplier = mx.zeros((nodes,), mx.complex64)
        field = mx.zeros((rows, 1, nodes), mx.complex64)
        mx.eval(field, matrix, scale, multiplier)
        start = 0.0
        for k in range(WARMUP_STEPS + PRODUCT_STEPS):
            if k == WARMUP_STEPS:
                mx.eval(field)
                start = time.perf_counter()
            field = _mlx_step(field, multiplier, matrix, scale, non_local)
        mx.eval(field)
        return time.perf_counter() - start
    except RuntimeError as e:
        say(f"Radial product on {rows}x{nodes}: MLX's fails ({e}).")
        return math.inf


def _mlx_step(
    field: mx.array,
    multiplier: mx.array,
    matrix: mx.array,
    scale: mx.array,
    non_local: bool,
) -> mx.array:
    """Return one Lie step of field on MLX's product, by the solver's kernels.

    ``mlx_kernels.radial_multiply``, then ``square_mod_nl_prop``; non-local,
    the intensity smoothed by two products more first, as
    ``NLSE._nonlocal_intensity`` smooths it, and ``nl_prop_without_V``.

    Args:
        field (mx.array): ``(rows, 1, nodes)`` complex64.
        multiplier (mx.array): The propagator, and the response, ``(nodes,)``.
        matrix (mx.array): The Hankel matrix, ``(nodes, nodes)``.
        scale (mx.array): Its scale, ``(nodes,)``.
        non_local (bool): Whether the step smooths the intensity.

    Returns:
        mx.array: The stepped field, unevaluated.
    """
    field = radial_multiply(field, multiplier, matrix, scale, True)
    if not non_local:
        return square_mod_nl_prop(field, 1.0, 0.0, 0.0, 1.0)
    else:
        intensity = field * mx.conj(field)
        smoothed = radial_multiply(intensity, multiplier, matrix, scale, False)
        return nl_prop_without_V(field, mx.real(smoothed), 1.0, 0.0, 0.0, 1.0)


def _time_native_product(nodes: int, rows: int, non_local: bool) -> float:
    """Return the seconds ``PRODUCT_STEPS`` native steps take, or inf where they fail.

    ``_time_candidate``'s step on a radial context, reading its response where
    non-local.

    Args:
        nodes (int): The line's nodes.
        rows (int): Rows a step takes.
        non_local (bool): Whether a step smooths the intensity.

    Returns:
        float: Seconds, after ``WARMUP_STEPS``.
    """
    failure = f"Radial product on {rows}x{nodes}: native fails"
    with (
        _reporting_failure(failure, RuntimeError, ValueError),
        contextlib.closing(MetalStep((1, nodes), batch=rows, hankel=True)) as step,
    ):
        step.grid()[...] = 1
        if non_local:
            step.response()[...] = 1
        matrix = mx.zeros((nodes, nodes), mx.float32)
        scale = mx.ones((nodes,), mx.float32)
        field = mx.zeros((rows, 1, nodes), mx.complex64)
        bound = {"hankel": [matrix, scale]}
        program = _lie_program(PROPAGATOR_GRID, int(non_local))
        return _time_native(step, field, bound, PRODUCT_STEPS, program)
    return math.inf


def _lie_program(
    propagator: int = PROPAGATOR_SEPARABLE, nonlocal_response: int = 0
) -> Callable[[int], RunParams]:
    """Return the program of a number of Lie steps, one serial: the rows stay put.

    Args:
        propagator (int, optional): As ``run_params`` takes it.
        nonlocal_response (int, optional): 1 where a step reads the intensity
            smoothed by the context's response.
    """
    return functools.partial(
        run_params,
        after=(1.0,),
        propagator=propagator,
        nonlocal_response=nonlocal_response,
        serial=new_serial(),
    )


def _time_native(
    step: MetalStep,
    field: mx.array,
    bound: dict,
    steps: int,
    program: Callable[[int], RunParams],
) -> float:
    """Return the seconds steps steps of step's take, after ``WARMUP_STEPS``.

    One primitive of ``_nlse_mlx`` each, in MLX's command buffer. A refusal
    raises when the run is issued, a Metal failure when it is evaluated or
    checked (``failed_runs``).

    Args:
        step (MetalStep): The context, filled.
        field (mx.array): Zeros, ``(batch, *grid)`` complex64.
        bound (dict): The run's keyword arrays: a radial line's ``hankel``.
        steps (int): Steps timed.
        program (Callable[[int], RunParams]): The run of that many steps.

    Raises:
        RuntimeError: If the library refuses a run, or a command buffer failed.
    """
    extension = _native.load_mlx_extension()
    # alive while the runs copy them
    warmup, timed = program(WARMUP_STEPS), program(steps)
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
