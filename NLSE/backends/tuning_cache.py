"""The tuning caches' shared parts: reading, writing, freshness and the lock.

Each tuner (``cpu_tuning``, ``metal_tuning``, and ``pass_tuning`` for CUDA and
for OpenCL) keeps its measurements in a JSON file of its own in the cache directory,
``{"version": ..., "entries": {key: entry}}``, each entry stamped with the
local time it was measured at. One process measures at a time, through a
lock file beside the cache; ``cpu_wisdom`` takes the same lock for FFTW's
wisdom files. ``NLSE_FORCE_TUNING=1`` asks every tuner, and the native CPU
kernels' task sizes, to measure again whatever the cache holds.
"""

import json
import math
import os
import socket
import threading
import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..utils import say, write_json_atomically

# The variable that forces every tuning to measure again (docs/environment.md),
# and the value that does.
FORCE_TUNING_VARIABLE = "NLSE_FORCE_TUNING"
FORCE_TUNING_ON = "1"
# Points a warning at the tuner that called warn_unwritable.
WARN_STACKLEVEL = 2

# Launches a CUDA or OpenCL tuner makes before timing a candidate (steps on Metal), and
# the steps it is timed over.
WARMUP_STEPS = 2
TUNE_STEPS = 20

# Age past which an entry is measured again.
CACHE_LIFETIME = timedelta(days=30)

# Age in s past which a lock was left by a process that died: 2.5 times the
# longest tuning measured (4096x4096 complex128 CPU step from an empty cache:
# 168 s on a Ryzen 3 4100).
LOCK_STALE_AFTER = 420.0
# s between two looks at a lock waited for: a glance costs a file's stat.
LOCK_POLL = 0.5


def forced_tuning() -> bool:
    """Whether ``NLSE_FORCE_TUNING=1`` asks for a measurement whatever is cached.

    Read at each call, so that a change of the variable takes effect.
    """
    return os.environ.get(FORCE_TUNING_VARIABLE) == FORCE_TUNING_ON


def warn_unwritable(reason: object, label: str) -> None:
    """Warn that measurements cannot be kept, so every process measures again.

    Args:
        reason (object): What the cache directory raised, or why it cannot be written.
        label (str): The step tuned: ``"CPU"``, ``"Metal"``, ``"CUDA"`` or
            ``"OpenCL"``.
    """
    warnings.warn(
        f"The {label} step's tuning cannot be cached ({reason}), so every process "
        "measures it again. Set NLSE_CACHE_DIR to a writable directory.",
        stacklevel=WARN_STACKLEVEL,
    )


def cache_path(get_path: Callable[[], Path], label: str) -> Path | None:
    """Return the cache file's path, or None after a warning where it cannot be made.

    Args:
        get_path (Callable[[], Path]): The ``utils`` getter of this cache's path.
        label (str): The step tuned: ``"CPU"``, ``"Metal"``, ``"CUDA"`` or
            ``"OpenCL"``.

    Returns:
        Path or None: ``get_path()``; None after a warning.
    """
    try:
        return get_path()
    except OSError as e:
        warn_unwritable(e, label)
        return None


def read_entries(path: Path, version: str, name: str) -> dict:
    """Return the cached entries, or none where the file is missing or unreadable.

    Args:
        path (Path): The cache file.
        version (str): The ``version`` its writer records.
        name (str): What it caches, for the messages.

    Returns:
        dict: Entries by cache key.
    """
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            cache = json.load(f)
    # OSError: unreadable. ValueError: not JSON. RecursionError: nested too deep.
    except (OSError, ValueError, RecursionError) as e:
        say(f"Warning: Invalid {name} cache, ignoring it: {e}")
        return {}
    if (
        not isinstance(cache, dict)
        or cache.get("version") != version
        or not isinstance(cache.get("entries"), dict)
    ):
        say(f"{name} cache is not a record this version writes, ignoring it.")
        return {}
    return cache["entries"]


def fresh(entry: dict) -> bool:
    """Whether an entry's timestamp is a local time within ``CACHE_LIFETIME`` past."""
    try:
        age = datetime.now() - datetime.fromisoformat(entry.get("timestamp", ""))
    # TypeError: not a string, or a time zone. ValueError: not a date.
    except (TypeError, ValueError):
        return False
    return timedelta(0) <= age <= CACHE_LIFETIME


def stamped(fields: dict) -> dict:
    """Return a cache entry of ``fields`` with the ``timestamp`` ``fresh`` reads."""
    return {**fields, "timestamp": datetime.now().isoformat(timespec="seconds")}


def best_times(
    candidates: list, rounds: int, seconds_of: Callable[[Any], float]
) -> dict:
    """Return each candidate's least seconds over ``rounds`` of all of them.

    Args:
        candidates (list): What is timed, hashable, in this order on even rounds
            and reversed on odd ones, so a drifting load favours none.
        rounds (int): Timings of each.
        seconds_of (Callable): Seconds a candidate takes, inf where it fails.
    """
    best = dict.fromkeys(candidates, math.inf)
    for r in range(rounds):
        for candidate in candidates if r % 2 == 0 else candidates[::-1]:
            best[candidate] = min(best[candidate], seconds_of(candidate))
    return best


def store(path: Path, added: dict, version: str, name: str, label: str) -> None:
    """Add entries to the cache file, keeping the others.

    Args:
        path (Path): The cache file.
        added (dict): Entries by key.
        version (str): The ``version`` recorded, as ``read_entries`` takes it.
        name (str): What it caches, for the messages.
        label (str): The step tuned, as ``warn_unwritable`` takes it.
    """
    entries = read_entries(path, version, name)
    entries.update(added)
    try:
        write_json_atomically(path, {"version": version, "entries": entries})
        say(f"{name} cached to {path}")
    except OSError as e:
        warn_unwritable(e, label)


def _lock_token() -> str:
    """Return what a lock made by this thread holds: host, process and thread."""
    return f"{socket.gethostname()} {os.getpid()} {threading.get_ident()}"


def _create_lock(lock: Path) -> bool:
    """Make the lock file, holding ``_lock_token``, unless it exists.

    Args:
        lock (Path): The lock file.

    Returns:
        bool: True if this call made it.
    """
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as f:
        f.write(_lock_token())
    return True


def release_lock(lock: Path, label: str) -> None:
    """Remove the lock if it is still the one this thread made.

    A tuning that outlived ``LOCK_STALE_AFTER`` has had its lock taken over;
    removing that one would let a third process measure beside the second.

    Args:
        lock (Path): The lock file.
        label (str): The step tuned, as ``warn_unwritable`` takes it.
    """
    try:
        held = lock.read_text()
    except FileNotFoundError:
        return  # removed by the process that took it over, then released
    except (OSError, ValueError):
        held = None  # unreadable, so not provably ours: called from a finally
    if held == _lock_token():
        # shortcut: a takeover between the read and the unlink is lost; it
        # needs this tuning past LOCK_STALE_AFTER, then a microsecond race.
        lock.unlink(missing_ok=True)
    else:
        say(
            f"The {label} tuning lock was taken over meanwhile: leaving it to its owner."
        )


def _is_stale(lock: Path) -> bool:
    """Whether a lock file is older than ``LOCK_STALE_AFTER``, or gone.

    Args:
        lock (Path): The lock file.

    Returns:
        bool: True if it may be replaced.
    """
    try:
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:
        return True  # released since it was found
    return age > LOCK_STALE_AFTER


@contextmanager
def measuring(
    lock: Path, label: str, *, warn: bool = True, wait: float = 0.0
) -> Generator[bool]:
    """Hold the lock while the block measures, if ``may_measure`` gives it.

    Args:
        lock (Path): The lock file, beside the cache.
        label (str): The step tuned, as ``warn_unwritable`` takes it.
        warn (bool): As ``may_measure`` takes it.
        wait (float): Seconds to wait for another process to release the lock.

    Yields:
        bool: Whether this process may measure; the lock, if it made one, is
            released as the block ends. False while another process holds it.
    """
    held = may_measure(lock, label, warn=warn)
    if not held and wait > 0:
        say(f"Another process is tuning the {label} step: waiting up to {wait:g} s.")
        deadline = time.monotonic() + wait
        while not held and time.monotonic() < deadline:
            time.sleep(LOCK_POLL)
            held = may_measure(lock, label, warn=warn)
    if not held:
        yield False
    else:
        try:
            yield True
        finally:
            release_lock(lock, label)


def may_measure(lock: Path, label: str, *, warn: bool = True) -> bool:
    """Take the lock, replacing a stale one; False if another process holds it.

    Args:
        lock (Path): The lock file.
        label (str): The step tuned, as ``warn_unwritable`` takes it.
        warn (bool): Whether a directory no lock can be made in is warned of:
            False for a caller that keeps nothing there silently.

    Returns:
        bool: True if this process may measure: it holds the lock, or no lock can
            be made in the directory, so there is no one to wait for.
    """
    try:
        if _create_lock(lock):
            return True
        if not _is_stale(lock):
            return False
        # shortcut: two processes replacing one stale lock at once can both
        # measure; it takes a tuning process killed, then a microsecond race.
        lock.unlink(missing_ok=True)
        return _create_lock(lock)
    except OSError as e:
        if warn:
            warn_unwritable(e, label)
        return True
