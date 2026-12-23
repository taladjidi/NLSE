"""Time the transposition of a chi plane on the host by block size and threads.

        uv run python benchmarks/chi_turn.py 1024 2048 4096

Runs NonlocalChi's own _turn with other values of its block size and thread count,
interleaved in one process, against one numpy call on the whole plane and against
the same subtraction with no transposition (the floor). Checks every result to the
bit. Prints one line a case: median and range, ms.
"""

import platform
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
from NLSE import callbacks
from NLSE.backends.cpu_tuning import available_threads

BLOCKS = (32, 64, 128, 256, 512)  # points a side
THREADS = (1, 4, 8, 12, 16)  # those past the machine's own count are left out
DTYPES = (np.complex64, np.complex128)  # of the solved chi, written to complex64
ROUNDS = 15  # interleaved
SHIFT = -1.3e-5  # 1, a chi(0) of the usual size
MS = 1e3  # ms per s


def turned(plane, out, block, threads):
    """Turn a plane with _turn in blocks of ``block`` points on ``threads`` threads."""
    with (
        patch.object(callbacks, "TURN_BLOCK", block),
        patch.object(callbacks, "available_threads", lambda: threads),
    ):
        callbacks._turn(plane, SHIFT, out)


def whole(plane, out):
    """Turn a plane in one numpy call."""
    np.subtract(plane.T, SHIFT, out=out)


def straight(plane, out):
    """Subtract with no transposition."""
    np.subtract(plane, SHIFT, out=out)


def timed(function, *arguments):
    """Return a call's time, ms."""
    start = time.perf_counter()
    function(*arguments)
    return MS * (time.perf_counter() - start)


def measure(plane, out):
    """Return each case's times over ROUNDS interleaved rounds, ms."""
    expected = np.subtract(plane.T, SHIFT, out=np.empty_like(out))
    threads = [count for count in THREADS if count <= available_threads()]
    cases = [(block, count) for block in BLOCKS for count in threads]
    times = {name: [] for name in ("one call", "no transposition", *cases)}
    for _ in range(ROUNDS):
        times["one call"].append(timed(whole, plane, out))
        times["no transposition"].append(timed(straight, plane, out))
        for case in cases:
            out[:] = 0
            times[case].append(timed(turned, plane, out, *case))
            np.testing.assert_array_equal(out, expected)
    return times


def label(case):
    """Return a case's name in the printed table."""
    if isinstance(case, str):
        return case
    block, threads = case
    return f"block {block}, threads {threads}"


def main():
    """Print the times of each grid size given on the command line."""
    print(f"{platform.platform()}, {available_threads()} threads", flush=True)
    rng = np.random.default_rng(1)
    for side in map(int, sys.argv[1:]):
        for dtype in DTYPES:
            plane = (rng.normal(size=(side, side, 2)) @ np.array([1, 1j])).astype(dtype)
            for case, values in measure(
                plane, np.empty_like(plane, np.complex64)
            ).items():
                print(
                    f"{side} {dtype.__name__:10} {label(case):24} "
                    f"{statistics.median(values):8.3f} "
                    f"({min(values):.3f} to {max(values):.3f})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
