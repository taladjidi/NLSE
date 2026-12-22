"""The refusals and fallbacks no other test reaches, one test per module.

Each case drives one branch: a guard that refuses, or a fallback that hands
back a value of its own.
"""

import os
import sys
from functools import partial
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from helpers import ARGUMENTS, SMALL, make, random_field
from NLSE import DDGPE, GPE, NLSE, NLSE_1d, callbacks, progress
from NLSE._native import check_abi
from NLSE.backends import cpu_wisdom, tuning_cache
from NLSE.callbacks import _after, adapt_delta_z_to_error
from NLSE.solvers.chi_medium import ChiTable
from NLSE.solvers.units import object_array_to_units, to_units
from NLSE.utils import get_cache_dir, write_text_atomically

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# A log-spaced table a ChiTable takes: 5 intensities in W/m^2 over 4
# decades, chi 0 at each, the case each refused one alters.
TABLE_INTENSITY = np.geomspace(1.0, 1e4, 5)
TABLE_CHI = np.zeros(TABLE_INTENSITY.size, dtype=np.complex128)
# Rows of a 2-D field NLSE_1d draws one line each.
PLOT_ROWS = 3
# A step in m for the error estimate of a zero field, any positive one.
ANY_STEP = 1e-5
# Points of the row a wisdom plan is measured for, and its thread count.
WISDOM_ROW = 16
WISDOM_THREADS = 1
WISDOM_DTYPE = np.complex64
# The wisdom text stored, any.
WISDOM_TEXT = "wisdom"
# The profiles of a drive never sampled: it is refused first.
NO_DRIVE = dict.fromkeys(("F_pump_r", "F_pump_t", "F_probe_r", "F_probe_t"))
# s since the epoch of a lock long past tuning_cache.LOCK_STALE_AFTER.
STALE_MTIME = 0
# What release_lock says of a lock another process took over (tuning_cache.py).
TAKEN_OVER = "taken over meanwhile"
# A drive's time profile: _drive_args checks only that it is 1-D, so any length.
DRIVE_PROFILE = np.zeros(SMALL, dtype=np.complex64)
# A drive the backend can take: pump and probe, each a profile in time.
DRIVE = (None, DRIVE_PROFILE, None, DRIVE_PROFILE)
# Plain numbers in m, any: an object array of them holds no quantity.
PLAIN_LENGTHS = (1.0, 2.0)


def run_past_the_steps_left(monkeypatch):
    """Run a CPU NLSE whose pacer asks one step more than are left."""
    monkeypatch.setattr(progress.Pacer, "next", lambda self, left: left + 1)
    simu = make(NLSE, n=SMALL)
    simu.out_field(random_field((SMALL, SMALL)), simu.L)


def chi_arguments_without_a_table(monkeypatch):
    """Ask a solver with no chi table for the table's arguments."""
    make(NLSE, n=SMALL)._chi_arguments(random_field((SMALL, SMALL)))


@pytest.mark.parametrize(
    ("refused", "error", "match"),
    [
        (run_past_the_steps_left, ValueError, "steps with"),
        (chi_arguments_without_a_table, RuntimeError, "needs a chi table"),
    ],
)
def test_nlse_refuses(refused, error, match, monkeypatch):
    """A run past its steps, and chi arguments without a table, are refused."""
    with pytest.raises(error, match=match):
        refused(monkeypatch)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"points_per_decade": 0}, "points_per_decade must be >= 1"),
        ({"intensity": TABLE_INTENSITY[:1]}, "1-D with >= 2"),
        ({"intensity": -TABLE_INTENSITY}, "positive and finite"),
    ],
)
def test_chi_table_refuses(change, match):
    """A density below 1, or intensities not a positive axis, are refused."""
    arguments = {"intensity": TABLE_INTENSITY, "chi": TABLE_CHI, "chi_zero": 0j}
    with pytest.raises(ValueError, match=match):
        ChiTable.from_arrays(**{**arguments, **change})


def error_step_of_a_zero_field(monkeypatch):
    """Return the step the error control proposes on a field of zeros."""
    # Trials of a zero field are zero: no step to take for that.
    monkeypatch.setattr(callbacks, "_trial_propagation", lambda simu, A, *_: A)
    simu = make(NLSE, n=SMALL)
    simu._step_in_force = ANY_STEP
    field = np.zeros((SMALL, SMALL), dtype=np.complex64)
    return adapt_delta_z_to_error(simu, field, 0.0, 0, update_every=1)


def callbacks_of_a_list_without_arguments(monkeypatch):
    """Return two callbacks given no arguments, with one added after."""
    return _after([print, len], (), abs)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (error_step_of_a_zero_field, None),
        (callbacks_of_a_list_without_arguments, ([print, len, abs], [(), (), ()])),
    ],
)
def test_callbacks_fall_back(case, expected, monkeypatch):
    """No error to scale from proposes no step; listed callbacks get empty arguments."""
    assert case(monkeypatch) == expected


def default_step_with_nothing_bounding_it(monkeypatch):
    """Return the default step with no rate and no distance, and its fallback."""
    simu = make(NLSE, n=SMALL)
    rates = {"potential": 0.0, "interaction": 0.0, "peak": 0.0}
    field = random_field((SMALL, SMALL))
    got = simu._default_delta_z(field, z=0.0, rates=rates)
    return got, simu.k * min(simu.window) ** 2


def rk4_limit_with_no_rate(monkeypatch):
    """Return the RK4 limit of a lossless solver with no potential and no dispersion."""
    simu = make(NLSE, n=SMALL, alpha=0)
    monkeypatch.setattr(simu, "_max_dispersion_rate", lambda: 0.0)
    return simu._rk4_max_dz(), np.inf


@pytest.mark.parametrize(
    "case", [default_step_with_nothing_bounding_it, rk4_limit_with_no_rate]
)
def test_step_size_falls_back(case, monkeypatch):
    """With nothing to bound it, a step falls back to its own value."""
    got, expected = case(monkeypatch)
    assert got == expected


@pytest.mark.parametrize(
    "callback", [DDGPE.add_noise, partial(DDGPE.laser_excitation, **NO_DRIVE)]
)
def test_ddgpe_callbacks_refuse_before_a_step(callback):
    """A step's noise or drive is refused before any step was taken."""
    simu = DDGPE(**ARGUMENTS[DDGPE])
    field = random_field((2, SMALL, SMALL))
    with pytest.raises(TypeError, match="no step was taken"):
        callback(simu, field, 0.0, 0)


@pytest.mark.parametrize(
    ("callback_args", "expected"), [([DRIVE], DRIVE), ([DRIVE, DRIVE], None)]
)
def test_ddgpe_drive_needs_one_argument_tuple(callback_args, expected):
    """A drive-only run's one tuple goes to the segment; two take the callback path."""
    simu = DDGPE(**ARGUMENTS[DDGPE])
    assert simu._drive_args([DDGPE.laser_excitation], callback_args) is expected


@pytest.mark.parametrize(
    ("shape", "lines"), [((SMALL,), 1), ((PLOT_ROWS, SMALL), PLOT_ROWS)]
)
def test_nlse_1d_plots_one_line_per_row(shape, lines):
    """A line is one curve per panel, and a 2-D field one per row."""
    simu = NLSE_1d(**ARGUMENTS[NLSE_1d])
    plt.close("all")
    simu.plot_field(random_field(shape), 0.0)
    drawn = [len(axes.lines) for axes in plt.gcf().axes]
    plt.close("all")
    assert drawn == [lines, lines]


def arguments_without_pint(monkeypatch):
    """Return the arguments to_units hands back when pint is not imported."""
    monkeypatch.delitem(sys.modules, "pint", raising=False)
    given = {"L": 1.0}
    return to_units(NLSE.UNITS, given), given


def object_array_of_numbers(monkeypatch):
    """Return an object array of plain numbers, converted, and itself."""
    pint = pytest.importorskip("pint")
    given = np.array(PLAIN_LENGTHS, dtype=object)
    return object_array_to_units(given, "m", "window", pint), given


@pytest.mark.parametrize("case", [arguments_without_pint, object_array_of_numbers])
def test_units_hand_back_what_holds_no_quantity(case, monkeypatch):
    """Arguments with nothing to convert come back as the same object."""
    got, given = case(monkeypatch)
    assert got is given


@pytest.mark.parametrize("name", ["gamma", "N", "m"])
def test_parameter_read_on_the_class_is_the_descriptor(name):
    """A Parameter read on its class is itself, as a property is."""
    assert getattr(GPE, name) is vars(GPE)[name]


def test_native_refuses_a_library_without_its_abi():
    """A library that does not export its ABI version is not an NLSE library."""
    with pytest.raises(ImportError, match="does not export nlse_cpu_abi_version"):
        check_abi(SimpleNamespace(), "cpu", "libstub")


@pytest.mark.parametrize(
    ("platform", "variable", "parts"),
    [
        ("win32", "LOCALAPPDATA", ("NLSE", "Cache")),
        ("win32", None, ("AppData", "Local", "NLSE", "Cache")),
        ("darwin", None, ("Library", "Caches", "NLSE")),
        ("linux", "XDG_CACHE_HOME", ("NLSE",)),
        ("linux", None, (".cache", "NLSE")),
    ],
)
def test_cache_dir_per_platform(platform, variable, parts, tmp_path, monkeypatch):
    """Without NLSE_CACHE_DIR the cache is the platform's, under its variable or home."""
    for name in ("NLSE_CACHE_DIR", "LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("HOME", str(tmp_path))
    if variable is not None:
        monkeypatch.setenv(variable, str(tmp_path))
    assert get_cache_dir() == tmp_path.joinpath(*parts)


def test_a_failed_atomic_write_leaves_no_partial_file(tmp_path):
    """A write that cannot replace its target raises and removes what it wrote."""
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(OSError):
        write_text_atomically(target, WISDOM_TEXT)
    assert list(tmp_path.iterdir()) == [target]


def read_a_directory(directory):
    """Read wisdom from a path that is a directory."""
    return cpu_wisdom._read(directory)


def store_in_a_missing_directory(directory):
    """Store wisdom in a directory that does not exist."""
    return cpu_wisdom._store(directory / "missing" / "wisdom.txt", WISDOM_TEXT)


@pytest.mark.parametrize(
    ("case", "said"),
    [
        (read_a_directory, "unreadable FFTW wisdom"),
        (store_in_a_missing_directory, "FFTW wisdom cannot be kept"),
    ],
)
def test_cpu_wisdom_survives_a_file_it_cannot_use(
    case, said, tmp_path, monkeypatch, capsys
):
    """Wisdom that cannot be read or kept is said, and the plan measured."""
    monkeypatch.setenv("NLSE_QUIET", "0")
    assert case(tmp_path) is None
    assert said in capsys.readouterr().out


def lock_the_wisdom_file(tmp_path, monkeypatch):
    """Make the lock another process measuring into the wisdom file holds."""
    path = cpu_wisdom.wisdom_path(np.dtype(WISDOM_DTYPE), WISDOM_THREADS)
    path.with_name(path.name + cpu_wisdom.LOCK_SUFFIX).write_text(WISDOM_TEXT)


def make_the_cache_a_file(tmp_path, monkeypatch):
    """Point the cache at a file, where no wisdom directory can be made."""
    cache = tmp_path / "cache"
    cache.write_text(WISDOM_TEXT)
    monkeypatch.setenv("NLSE_CACHE_DIR", str(cache))


@pytest.mark.usefixtures("own_wisdom")
@pytest.mark.parametrize("setup", [lock_the_wisdom_file, make_the_cache_a_file])
def test_cpu_wisdom_measures_what_it_cannot_store(setup, tmp_path, monkeypatch):
    """Locked by another process, or with no cache, a plan is measured, not stored."""
    setup(tmp_path, monkeypatch)
    layout = cpu_wisdom._row_layout(WISDOM_ROW)
    dtype = np.dtype(WISDOM_DTYPE)
    assert cpu_wisdom.planned(layout, dtype, True, WISDOM_THREADS) is not None
    assert not list(tmp_path.rglob("*.txt"))


def wisdom_parent():
    """Return the directory the current cache keeps wisdom in, links followed."""
    path = cpu_wisdom.wisdom_path(np.dtype(WISDOM_DTYPE), WISDOM_THREADS)
    return path.parent.resolve()


def test_the_session_s_wisdom_reaches_every_test_s_cache(request, wisdom_directory):
    """The session's directory serves each cache, until ``own_wisdom``."""
    assert wisdom_parent() == wisdom_directory.resolve()
    request.getfixturevalue("own_wisdom")
    own = wisdom_parent()
    assert own != wisdom_directory.resolve()
    assert not list(own.iterdir())


def held_lock(lock):
    """Try to take a lock another process made just now."""
    lock.write_text(WISDOM_TEXT)
    return tuning_cache.may_measure(lock, "CPU")


def stale_lock(lock):
    """Try to take a lock left long past its staleness, then check it is ours."""
    lock.write_text(WISDOM_TEXT)
    os.utime(lock, (STALE_MTIME, STALE_MTIME))
    taken = tuning_cache.may_measure(lock, "CPU")
    return taken and lock.read_text() == tuning_cache._lock_token()


def released_after_a_takeover(lock):
    """Release a lock that is gone; True if that is silent."""
    tuning_cache.release_lock(lock, "CPU")
    return not lock.exists()


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (held_lock, False),
        (stale_lock, True),
        (released_after_a_takeover, True),
        (tuning_cache._is_stale, True),
    ],
)
def test_tuning_lock(case, expected, tmp_path, monkeypatch, capsys):
    """A fresh lock is waited for, a stale one replaced, a gone one left alone."""
    monkeypatch.setenv("NLSE_QUIET", "0")
    assert case(tmp_path / "lock") == expected
    assert capsys.readouterr().out == ""


def test_a_lock_another_process_took_over_is_left_to_it(tmp_path, monkeypatch, capsys):
    """Releasing a lock that holds another process's token leaves it, and says so."""
    monkeypatch.setenv("NLSE_QUIET", "0")
    lock = tmp_path / "lock"
    lock.write_text(WISDOM_TEXT)
    tuning_cache.release_lock(lock, "CPU")
    assert lock.read_text() == WISDOM_TEXT
    assert TAKEN_OVER in capsys.readouterr().out


@pytest.mark.parametrize(
    "case",
    [
        partial(tuning_cache.may_measure, label="CPU"),
        lambda path: tuning_cache.store(path, {}, "1", "test", "CPU"),
    ],
)
def test_tuning_cache_warns_where_it_cannot_write(case, tmp_path):
    """A lock or a cache in a directory that does not exist warns and goes on."""
    with pytest.warns(UserWarning, match="cannot be cached"):
        case(tmp_path / "missing" / "file")
