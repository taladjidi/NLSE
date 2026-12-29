"""The Metal step's settings: measured once, cached, under a lock."""

import functools
import json
import math
import time
from datetime import datetime, timedelta

import numpy as np
import pytest
from helpers import INJECTED, failing_runs, mlx_field, native_run
from NLSE._native import load_library
from NLSE.utils import __MLX_AVAILABLE__

# A module-level skip, not a mark: a run steps an MLX array's buffer.
if not __MLX_AVAILABLE__:
    pytest.skip("MLX not available", allow_module_level=True)

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.backends import DeviceError, metal_tuning, tuning_cache
from NLSE.kernels import metal_step
from NLSE.kernels.metal_step import device_name
from NLSE.utils import get_metal_tuning_cache_path

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

NY, NX = 32, 64
# A volume's third axis, contiguous.
NZ = 8
# What the fake measurement chooses: a candidate, not the default.
FAKE_BEST = metal_tuning.Setting(16)
# A setting with fused columns, which RK4's passes of one axis run on.
FUSED = metal_tuning.Setting(16, 4)
# Grids run in turn, as a sweep over three resolutions would.
TURNS = ((32, 64), (64, 64), (64, 32))
ROUNDS = 3
# Least |change| of a field of ones turned by one radian: |exp(1j) - 1| = 0.96.
MOVED = 0.5
# A radial line's rows and nodes, timed: hankel_gemm's narrow class.
RADIAL_ROWS, RADIAL_NODES = 2, 64
# One day past the cache's lifetime.
STALE = tuning_cache.CACHE_LIFETIME + timedelta(days=1)


@pytest.fixture(autouse=True)
def fresh_contexts():
    """Forget the contexts kept, before and after each test."""
    metal_tuning.forget_contexts()
    metal_tuning._SETTLED.clear()
    yield
    metal_tuning.forget_contexts()
    metal_tuning._SETTLED.clear()


@pytest.fixture
def measures(monkeypatch):
    """Replace the measurement by one choosing ``FAKE_BEST``; yield its calls."""
    calls = []
    monkeypatch.setattr(
        metal_tuning,
        "_measure",
        lambda grid, planes: calls.append((grid, planes)) or FAKE_BEST,
    )
    return calls


def entries() -> dict:
    """Return the cache file's entries."""
    return json.loads(get_metal_tuning_cache_path().read_text())["entries"]


def test_a_grid_is_measured_once_then_read(measures):
    """The first call measures and caches; the next reads the cache."""
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert len(entries()) == 1
    metal_tuning._SETTLED.clear()  # as a new process
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert measures == [((NY, NX), 1)]


def test_a_batch_of_planes_is_measured_as_its_own(measures):
    """Every batch shares one entry beside the lone plane's; a line has one for all."""
    for grid in ((NY, NX), (1, NX)):
        for batch in (1, 2, 8):
            metal_tuning.setting(grid, batch)
    assert measures == [((NY, NX), 1), ((NY, NX), 2), ((1, NX), 1)]
    assert len(entries()) == 3


@pytest.mark.parametrize("age", [STALE, -STALE], ids=["stale", "from the future"])
def test_an_entry_out_of_its_time_is_measured_again(measures, age):
    """An entry past the cache's lifetime, or later than now, is not trusted."""
    metal_tuning.setting((NY, NX))
    stamp = (datetime.now() - age).isoformat(timespec="seconds")
    rewrite_entries(lambda entry: entry.update(timestamp=stamp))
    metal_tuning.setting((NY, NX))
    assert len(measures) == 2


def test_an_unreadable_cache_is_measured_again(measures):
    """A cache file that is not JSON is ignored, then written anew."""
    get_metal_tuning_cache_path().write_text("{")
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert len(measures) == 1
    assert len(entries()) == 1


def test_force_tuning_measures_again(measures, monkeypatch):
    """``NLSE_FORCE_TUNING=1`` measures a grid the cache holds."""
    metal_tuning.setting((NY, NX))
    metal_tuning._SETTLED.clear()  # as a new process
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    metal_tuning.setting((NY, NX))
    assert len(measures) == 2


def test_force_tuning_measures_a_grid_once_a_process(measures, monkeypatch):
    """Forced, a grid is measured once, however many contexts ask for it."""
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert measures == [((NY, NX), 1)]


def test_a_grid_another_process_tunes_keeps_the_defaults(measures):
    """While another process holds the lock, nothing is measured or cached."""
    lock = get_metal_tuning_cache_path().with_name(metal_tuning.LOCK_NAME)
    lock.write_text("another-host 1 1")
    assert metal_tuning.setting((NY, NX)) == metal_tuning.UNTUNED
    assert measures == []
    assert not get_metal_tuning_cache_path().exists()
    assert lock.read_text() == "another-host 1 1"


def test_the_tuned_step_uses_the_measured_values():
    """A real measurement picks candidates, and the context is made with them."""
    step = metal_tuning.tuned_step((NY, NX))
    assert step.coalesced_bytes in metal_tuning.COALESCED_BYTES
    measured = metal_tuning.setting((NY, NX))
    assert measured == (step.coalesced_bytes, step.fused_columns)
    assert metal_tuning.tuned_step((NY, NX)) is step


def test_a_grid_every_candidate_fails_on_is_not_cached(monkeypatch):
    """The defaults are used, nothing is stored, and the next call measures again."""
    timed = []
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda grid, planes, candidate: timed.append(candidate) or math.inf,
    )
    assert metal_tuning.setting((NY, NX)) == metal_tuning.UNTUNED
    assert not get_metal_tuning_cache_path().exists()
    metal_tuning.setting((NY, NX))
    passes = metal_tuning.TUNE_PASSES * len(metal_tuning.COALESCED_BYTES)
    assert len(timed) == 2 * passes


def test_a_candidate_takes_less_time_than_the_call_that_times_it():
    """The seconds are a duration: positive, and part of the whole measurement's."""
    start = time.perf_counter()
    seconds = metal_tuning._time_candidate((NY, NX), 1, metal_tuning.UNTUNED)
    assert 0 < seconds < time.perf_counter() - start


def test_a_candidate_whose_buffer_fails_times_as_infinite():
    """A failed command buffer's time is not the step's: the candidate is inf."""
    with failing_runs(1) as extension:
        seconds = metal_tuning._time_candidate((NY, NX), 1, metal_tuning.UNTUNED)
        left = extension.failed_runs()  # the tuner's check took the failure
    assert seconds == math.inf
    assert left == ""


def test_a_failure_left_unchecked_raises_before_tuning():
    """An earlier run's failure is that run's: the tuner raises it, no candidate's inf."""
    step = metal_step.MetalStep((NY, NX))
    params = metal_step.run_params(0, after=(0.0,), open_dz=1.0)
    try:
        with failing_runs(1):
            native_run(step, mlx_field(1, (1, NY, NX)), params)  # evaluated, unchecked
        with pytest.raises(DeviceError, match=INJECTED):
            time_candidate = functools.partial(
                metal_tuning._time_candidate, (NY, NX), 1
            )
            metal_tuning._fastest([metal_tuning.UNTUNED], time_candidate)
    finally:
        step.close()


@pytest.mark.parametrize("columns", [0, 4], ids=["VkFFT's step", "fused"])
def test_every_other_pass_times_the_candidates_in_reverse(monkeypatch, columns):
    """Every ``coalescedMemory``, then its best against each fused step; the fastest wins."""
    fastest = FAKE_BEST._replace(fused_columns=columns)
    timed = []
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda grid, planes, candidate: (
            timed.append(candidate) or fake_seconds(candidate, fastest)
        ),
    )
    assert metal_tuning._measure((NY, NX), 1) == fastest
    plain = [metal_tuning.Setting(c) for c in metal_tuning.COALESCED_BYTES]
    fused = [FAKE_BEST._replace(fused_columns=c) for c in metal_tuning.FUSED_COLUMNS]
    second = [FAKE_BEST, *fused]
    assert timed == [
        candidate
        for stage in (plain, second)
        for p in range(metal_tuning.TUNE_PASSES)
        for candidate in (stage if p % 2 == 0 else stage[::-1])
    ]


@pytest.mark.parametrize(
    ("share", "columns"), [(0.94, 4), (0.96, 0)], ids=["faster", "a tie"]
)
def test_a_fused_step_within_the_margin_keeps_vkfft(monkeypatch, share, columns):
    """The fused passes replace VkFFT's step where they take ``NATIVE_MARGIN`` less time."""
    monkeypatch.setattr(
        metal_tuning,
        "_time_candidate",
        lambda grid, planes, candidate: share if candidate.fused_columns == 4 else 1.0,
    )
    assert metal_tuning._measure((NY, NX), 1).fused_columns == columns


def fake_seconds(candidate, fastest) -> float:
    """Return a time least at ``fastest``."""
    return sum(abs(a - b) for a, b in zip(candidate, fastest, strict=True))


@pytest.mark.parametrize(
    ("grid", "columns"),
    [
        ((1024, 1024), [1, 2, 4, 8]),
        ((4096, 32), [1, 2]),
        ((32, 8192), []),
        ((48, 64), []),
        ((1, 64), []),
        ((64, 64, 64), []),
    ],
    ids=["1024", "4096 along y", "8192 along x", "48", "line", "volume"],
)
def test_the_fused_steps_timed_are_those_a_context_takes(grid, columns):
    """A group's columns within 8192 points; none on a line, a volume or other lengths."""
    assert metal_tuning._fused_columns(grid) == columns


@pytest.mark.parametrize(
    "columns", [None, "4", 3, 256], ids=["missing", "text", "three", "past the grid"]
)
def test_an_entry_of_no_candidate_is_measured_again(measures, columns):
    """Fused columns ``_measure`` could not have chosen are not used."""
    metal_tuning.setting((NY, NX))
    metal_tuning._SETTLED.clear()  # as a new process
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        entry["fused_columns"] = columns
    path.write_text(json.dumps(cache))
    assert metal_tuning.setting((NY, NX)) == FAKE_BEST
    assert len(measures) == 2


@pytest.fixture
def made(monkeypatch):
    """Pin the setting to the defaults; yield the grids a context is made for."""
    grids = []
    monkeypatch.setattr(
        metal_tuning, "setting", lambda grid, batch: metal_tuning.UNTUNED
    )
    monkeypatch.setattr(
        metal_tuning, "MetalStep", functools.partial(counted_step, grids)
    )
    return grids


def counted_step(grids, grid, *setting, **options):
    """``MetalStep``, its grid appended to ``grids`` first."""
    grids.append(tuple(grid))
    return metal_step.MetalStep(grid, *setting, **options)


def budget(monkeypatch, nbytes):
    """Make the contexts' budget ``nbytes``."""
    monkeypatch.setattr(
        metal_tuning, "working_set_bytes", lambda: metal_tuning.CONTEXT_SHARE * nbytes
    )


def test_three_grids_in_turn_keep_their_contexts(made):
    """Within the budget, no context is made twice."""
    for _ in range(ROUNDS):
        for ny, nx in TURNS:
            metal_tuning.tuned_step((ny, nx))
    assert made == list(TURNS)


def test_over_the_budget_the_least_recent_goes(made, monkeypatch):
    """Two contexts that do not fit together: the older is dropped, not closed."""
    first = metal_tuning.tuned_step((NY, NX))
    budget(monkeypatch, first.context_bytes())
    second = metal_tuning.tuned_step((NX, NY))
    assert metal_tuning.tuned_step((NX, NY)) is second
    ones = mlx_field(1, (1, NY, NX))
    first.members()[:, 1] = 1.0
    params = metal_step.run_params(0, after=(0.0,), open_dz=1.0)
    out = native_run(first, ones, params)
    assert np.all(np.abs(np.array(out) - 1) > MOVED)
    assert metal_tuning.tuned_step((NY, NX)) is not first
    assert made == [(NY, NX), (NX, NY), (NY, NX)]


def test_a_context_over_the_budget_alone_is_kept(made, monkeypatch):
    """The context in use is never dropped, whatever its size."""
    budget(monkeypatch, 0)
    step = metal_tuning.tuned_step((NY, NX))
    metal_tuning.trim_contexts()
    assert metal_tuning.tuned_step((NY, NX)) is step
    assert made == [(NY, NX)]


def test_buffers_made_by_a_run_count_once_it_is_done(made, monkeypatch):
    """A context grown past the budget drops the older one at the next trim."""
    first = metal_tuning.tuned_step((NY, NX))
    second = metal_tuning.tuned_step((NX, NY))
    budget(monkeypatch, first.context_bytes() + second.context_bytes())
    metal_tuning.trim_contexts()
    assert metal_tuning.tuned_step((NX, NY)) is second
    second.grid(0)
    metal_tuning.trim_contexts()
    assert metal_tuning.tuned_step((NY, NX)) is not first


def test_a_line_and_a_volume_are_measured_and_kept_as_their_own(monkeypatch):
    """``1 x nx`` and ``ny x nx x nz``: cached under their own keys, own contexts."""
    calls = []
    monkeypatch.setattr(
        metal_tuning,
        "_measure",
        lambda grid, planes: calls.append((grid, planes)) or FAKE_BEST,
    )
    line, volume = (1, NX), (NY, NX, NZ)
    for grid in (line, volume, line, volume):
        assert metal_tuning.setting(grid) == FAKE_BEST
    assert [grid for grid, _ in calls] == [line, volume]
    assert len(entries()) == 2
    for grid in (f"1x{NX}", f"{NY}x{NX}x{NZ}"):
        assert sum(f" {grid} x1 " in key for key in entries()) == 1
    step = metal_tuning.tuned_step((NY, NX, NZ))
    assert (step.batch, *step.shape) == (1, *volume)
    assert metal_tuning.tuned_step((NY, NX, NZ)) is step
    assert metal_tuning.tuned_step((NY, NX)) is not step


@pytest.fixture
def products(monkeypatch):
    """Time MLX's product 1 s and the native one ``native_seconds`` s; yield the calls.

    Set ``products.native_seconds`` before the first call; 1.0 by default.
    """
    timed = []

    def time_product(nodes, rows, non_local, candidate):
        timed.append((non_local, candidate))
        native = candidate is metal_tuning.Product.NATIVE
        return time_product.native_seconds if native else 1.0

    time_product.native_seconds = 1.0
    time_product.timed = timed
    monkeypatch.setattr(metal_tuning, "_time_product", time_product)
    return time_product


@pytest.mark.parametrize(
    ("native_seconds", "product"),
    [
        (0.5, metal_tuning.Product.NATIVE),
        (1 - metal_tuning.NATIVE_MARGIN, metal_tuning.Product.NATIVE),
        (0.97, metal_tuning.Product.MLX),
        (1.0, metal_tuning.Product.MLX),
    ],
    ids=["faster", "by-the-margin", "within-the-margin", "tie"],
)
def test_a_radial_shape_steps_on_the_faster_product_timed_once(
    products, native_seconds, product
):
    """Both timed each pass, cached under the shape; native by NATIVE_MARGIN alone."""
    products.native_seconds = native_seconds
    chosen = metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    assert chosen is product
    metal_tuning._SETTLED.clear()  # as a new process
    assert (
        metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
        is chosen
    )
    assert len(products.timed) == metal_tuning.TUNE_PASSES * 2
    assert [entry["product"] for entry in entries().values()] == [product.value]
    assert f"hankel {RADIAL_ROWS}x{RADIAL_NODES} local" in next(iter(entries()))


def test_a_local_and_a_non_local_line_are_measured_and_kept_as_their_own(products):
    """Non-locality changes the choice: each is timed, and cached, on its own."""
    for non_local in (False, True, False, True):
        metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=non_local)
    passes = metal_tuning.TUNE_PASSES * 2
    assert [timed[0] for timed in products.timed] == [False] * passes + [True] * passes
    shape = f"hankel {RADIAL_ROWS}x{RADIAL_NODES} "
    localities = sorted(key.split(shape)[1].split()[0] for key in entries())
    assert localities == ["local", "non-local"]


def rewrite_entries(change) -> None:
    """Apply change to each cached entry, as a new process finds them."""
    metal_tuning._SETTLED.clear()
    path = get_metal_tuning_cache_path()
    cache = json.loads(path.read_text())
    for entry in cache["entries"].values():
        change(entry)
    path.write_text(json.dumps(cache))


@pytest.mark.parametrize(
    "change",
    [
        lambda entry: entry.update(
            timestamp=(datetime.now() - STALE).isoformat(timespec="seconds")
        ),
        lambda entry: entry.update(product="faster"),
        lambda entry: entry.update(product=True),
        lambda entry: entry.pop("product"),
    ],
    ids=["stale", "unknown-product", "not-a-string", "missing"],
)
def test_an_unusable_radial_entry_is_measured_again(products, change):
    """A stale or malformed entry is not used: the shape is timed anew, and kept."""
    products.native_seconds = 0.5
    metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    rewrite_entries(change)
    chosen = metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    assert chosen is metal_tuning.Product.NATIVE
    assert len(products.timed) == 2 * metal_tuning.TUNE_PASSES * 2
    assert [entry["product"] for entry in entries().values()] == ["native"]


@pytest.mark.parametrize("changed", ["MLX", "ABI"])
def test_a_radial_shape_is_measured_again_under_another_mlx_or_library(
    products, monkeypatch, changed
):
    """Another MLX, or another libnlse_metal ABI, is another key: measured again."""
    metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    metal_tuning._SETTLED.clear()  # as a new process
    if changed == "MLX":
        monkeypatch.setattr(metal_tuning.mx, "__version__", "0.0.0")
    else:
        abi = metal_tuning._native.ABI_VERSIONS["metal"] + 1
        monkeypatch.setitem(metal_tuning._native.ABI_VERSIONS, "metal", abi)
    metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    assert len(products.timed) == 2 * metal_tuning.TUNE_PASSES * 2
    assert len(entries()) == 2


@pytest.mark.parametrize("non_local", [False, True], ids=["local", "non-local"])
@pytest.mark.parametrize("product", list(metal_tuning.Product))
def test_both_radial_products_time_a_shape(product, non_local):
    """Each product's steps run and take a finite time."""
    seconds = metal_tuning._time_product(RADIAL_NODES, RADIAL_ROWS, non_local, product)
    assert 0 < seconds < math.inf


def test_an_mlx_product_that_fails_times_as_infinite(monkeypatch):
    """MLX's RuntimeError (an allocation over the device's buffer) is inf: native wins."""

    def fail(*args):
        raise RuntimeError("[metal::malloc] Attempting to allocate")

    monkeypatch.setattr(metal_tuning, "radial_multiply", fail)
    product = metal_tuning.Product.MLX
    seconds = metal_tuning._time_product(RADIAL_NODES, RADIAL_ROWS, False, product)
    assert seconds == math.inf
    chosen = metal_tuning.hankel_product(RADIAL_NODES, RADIAL_ROWS, non_local=False)
    assert chosen is metal_tuning.Product.NATIVE


@pytest.fixture
def rk4_times(monkeypatch):
    """Time RK4 on each column count as ``seconds`` says, else 1 s; yield the calls.

    Fill ``rk4_times.seconds``, by fused columns, before the first call. The split
    step's setting is pinned to ``FUSED``.
    """
    timed = []

    def time_rk4(grid, planes, candidate):
        timed.append((grid, planes, candidate))
        return time_rk4.seconds.get(candidate.fused_columns, 1.0)

    time_rk4.seconds = {}
    time_rk4.timed = timed
    monkeypatch.setattr(metal_tuning, "_time_rk4", time_rk4)
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: FUSED)
    return time_rk4


def rk4_passes() -> int:
    """Return the timings one RK4 race of the plane takes."""
    candidates = 1 + len(metal_tuning._fused_columns((NY, NX)))
    return metal_tuning.TUNE_PASSES * candidates


WHOLE = FUSED._replace(fused_columns=0)


@pytest.mark.parametrize(
    ("seconds", "columns"),
    [
        ({2: 0.5}, 2),
        ({2: 0.6, 8: 0.5}, 8),
        ({1: 1 - metal_tuning.NATIVE_MARGIN}, 1),
        ({1: 0.97}, 0),
        ({}, 0),
        (dict.fromkeys(metal_tuning.FUSED_COLUMNS, math.inf), 0),
    ],
    ids=["faster", "fastest", "by-the-margin", "within-the-margin", "tie", "failed"],
)
def test_rk4_takes_its_fastest_columns_timed_once(rk4_times, seconds, columns):
    """Each candidate is timed each pass, then the entry is obeyed."""
    rk4_times.seconds.update(seconds)
    chosen = WHOLE._replace(fused_columns=columns)
    assert metal_tuning.rk4_setting((NY, NX)) == chosen
    metal_tuning._SETTLED.clear()  # as a new process
    assert metal_tuning.rk4_setting((NY, NX)) == chosen
    assert len(rk4_times.timed) == rk4_passes()
    assert [entry["fused_columns"] for entry in entries().values()] == [columns]


@pytest.mark.parametrize(
    "change",
    [
        lambda entry: entry.update(
            timestamp=(datetime.now() - STALE).isoformat(timespec="seconds")
        ),
        lambda entry: entry.update(fused_columns=3),
        lambda entry: entry.update(fused_columns=True),
        lambda entry: entry.pop("fused_columns"),
    ],
    ids=["stale", "unknown-columns", "not-an-int", "missing"],
)
def test_an_unusable_rk4_entry_is_measured_again(rk4_times, change):
    """A stale or malformed entry is not used: all are timed anew, and one kept."""
    rk4_times.seconds[2] = 0.5
    metal_tuning.rk4_setting((NY, NX))
    rewrite_entries(change)
    assert metal_tuning.rk4_setting((NY, NX)).fused_columns == 2
    assert len(rk4_times.timed) == 2 * rk4_passes()
    assert [entry["fused_columns"] for entry in entries().values()] == [2]


def test_rk4_on_a_batch_of_planes_is_measured_as_its_own(rk4_times):
    """Every batch shares one entry beside the lone plane's, as the settings do."""
    for batch in (1, 2, 4):
        metal_tuning.rk4_setting((NY, NX), batch)
    planes = [timed[1] for timed in rk4_times.timed]
    passes = rk4_passes()
    assert planes == [1] * passes + [metal_tuning.BATCHED_PLANES] * passes
    assert len(entries()) == 2


def test_an_rk4_entry_stands_beside_the_split_steps(monkeypatch):
    """The two counts of one grid have a key each: neither replaces the other."""
    monkeypatch.setattr(
        metal_tuning, "_time_candidate", lambda grid, planes, c: fake_seconds(c, FUSED)
    )
    monkeypatch.setattr(
        metal_tuning,
        "_time_rk4",
        lambda grid, planes, c: 0.5 if c.fused_columns == 2 else 1.0,
    )
    split = metal_tuning.setting((NY, NX))
    rk4 = metal_tuning.rk4_setting((NY, NX))
    metal_tuning._SETTLED.clear()  # as a new process
    assert metal_tuning.setting((NY, NX)) == split
    assert metal_tuning.rk4_setting((NY, NX)) == rk4
    assert rk4.fused_columns == 2 != split.fused_columns
    assert len(entries()) == 2


def test_a_non_local_run_has_an_entry_of_its_own(monkeypatch):
    """Beside the split step's and RK4's of the grid, timed on the smoothed step."""

    def time_candidate(grid, planes, candidate, nonlocal_response=0):
        best = 8 if nonlocal_response else 4
        return 0.5 if candidate.fused_columns == best else 1.0

    monkeypatch.setattr(metal_tuning, "_time_candidate", time_candidate)
    monkeypatch.setattr(
        metal_tuning,
        "_time_rk4",
        lambda grid, planes, c: 0.5 if c.fused_columns == 2 else 1.0,
    )
    tuners = (
        metal_tuning.setting,
        metal_tuning.nonlocal_setting,
        metal_tuning.rk4_setting,
    )
    chosen = [tuner((NY, NX)) for tuner in tuners]
    assert [setting.fused_columns for setting in chosen] == [4, 8, 2]
    metal_tuning._SETTLED.clear()  # as a new process
    assert [tuner((NY, NX)) for tuner in tuners] == chosen
    assert len(entries()) == len(tuners)


def test_a_grid_without_fused_columns_times_no_rk4(rk4_times):
    """A volume takes none: the full operator, nothing timed or cached."""
    assert metal_tuning.rk4_setting((NY, NX, NZ)) == WHOLE
    assert rk4_times.timed == []
    assert not get_metal_tuning_cache_path().exists()


def test_rk4_keeps_the_full_operator_while_another_process_tunes(rk4_times):
    """The lock held elsewhere: nothing is timed or cached."""
    lock = get_metal_tuning_cache_path().with_name(metal_tuning.LOCK_NAME)
    lock.write_text("another-host 1 1")
    assert metal_tuning.rk4_setting((NY, NX)) == WHOLE
    assert rk4_times.timed == []
    assert not get_metal_tuning_cache_path().exists()


def test_rk4_keeps_the_full_operator_where_every_candidate_fails(rk4_times):
    """Nothing is stored, and the next call measures again."""
    columns = (0, *metal_tuning.FUSED_COLUMNS)
    rk4_times.seconds.update(dict.fromkeys(columns, math.inf))
    for _ in range(2):
        assert metal_tuning.rk4_setting((NY, NX)) == WHOLE
    assert len(rk4_times.timed) == 2 * rk4_passes()
    assert not get_metal_tuning_cache_path().exists()


def test_a_per_axis_context_is_made_of_rk4_s_setting_and_kept(monkeypatch):
    """Its own context, beside the split step's on the same grid."""
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: FUSED)
    monkeypatch.setattr(metal_tuning, "rk4_setting", lambda grid, batch: WHOLE)
    step = metal_tuning.tuned_step((NY, NX), choose=metal_tuning.rk4_setting)
    assert step.fused_columns == 0
    assert metal_tuning.tuned_step((NY, NX), choose=metal_tuning.rk4_setting) is step
    split = metal_tuning.tuned_step((NY, NX))
    assert split is not step
    assert split.fused_columns == FUSED.fused_columns


def test_a_grid_without_fused_columns_keeps_one_context(monkeypatch):
    """Its RK4 runs share the split step's: the same setting, held once."""
    monkeypatch.setattr(metal_tuning, "setting", lambda grid, batch: WHOLE)
    split = metal_tuning.tuned_step((48, 40))
    assert metal_tuning.tuned_step((48, 40), choose=metal_tuning.rk4_setting) is split


@pytest.mark.parametrize("planes", [1, metal_tuning.BATCHED_PLANES])
@pytest.mark.parametrize("candidate", [metal_tuning.Setting(8), FUSED])
def test_both_rk4_operators_time_a_plane(candidate, planes):
    """Each operator's steps run and take a finite time."""
    seconds = metal_tuning._time_rk4((NY, NX), planes, candidate)
    assert 0 < seconds < math.inf


@pytest.mark.parametrize("planes", [1, metal_tuning.BATCHED_PLANES])
@pytest.mark.parametrize("candidate", [metal_tuning.Setting(8), FUSED])
def test_both_non_local_steps_time_a_plane(candidate, planes):
    """VkFFT's smoothing and the passes' run and take a finite time."""
    seconds = metal_tuning._time_candidate((NY, NX), planes, candidate, 1)
    assert 0 < seconds < math.inf


def test_an_rk4_candidate_whose_buffer_fails_times_as_infinite():
    """A failed command buffer's time is not the step's: the candidate is inf."""
    with failing_runs(1) as extension:
        seconds = metal_tuning._time_rk4((NY, NX), 1, FUSED)
        left = extension.failed_runs()  # the tuner's check took the failure
    assert seconds == math.inf
    assert left == ""
