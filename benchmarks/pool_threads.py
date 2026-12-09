"""Time the CPU unblocked step and each kernel on several pool sizes.

        uv run python benchmarks/pool_threads.py 16 12 8        # the step a run takes
        NLSE_CPU_BLOCKING=0 uv run python benchmarks/pool_threads.py 16 12 8

The counts are interleaved in one process (the order rotates every round), the
pool resized through nlse_cpu_set_threads. The kernels' task size stays the one
tuned for the pool the process started with. Prints a configuration line, then
one JSON line per grid and count: the step through the solver (best and median
round) and each kernel alone (best call of all rounds), in ms.
"""

import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import profile_kernels
import roofline
from NLSE import Method, Splitting
from NLSE.backends import cpu_tuning
from NLSE.kernels import cpu as cpu_kernels

SIZES = (1024, 2048, 4096)  # the owner's typical grids
ROUNDS = 7  # interleaved rounds, as the tuner's block comparison
STEPS = 20  # steps of one timed propagation
MS = 1e3  # ms per s
DIGITS = 3  # decimals of a printed ms
FIRST_COUNT = 1  # argv index of the first pool size
DTYPE = np.complex64
AXES = (-2, -1)  # the transformed axes
PAIR = 2  # components of a coupled field


def kernel_calls(backend, n):
    """Return profile_kernels' arrays and calls on ``backend`` at n x n."""
    arrays = profile_kernels.make_arrays(backend, n)
    plan = backend.build_fft((n, n), AXES, DTYPE, array=arrays["A"])[0]
    pair = backend.build_fft((PAIR, n, n), AXES, DTYPE, array=arrays["pair"])[0]
    return arrays, profile_kernels.kernel_calls(backend.kernels, arrays, plan, pair)


def timed_step(simu, field):
    """Return the ms per step of one propagation of STEPS steps."""
    start = time.perf_counter()
    roofline.propagate(simu, field, STEPS, Method.SPLIT_STEP, Splitting.LIE)
    return MS * (time.perf_counter() - start) / STEPS


def resize(count):
    """Set the pool's thread count."""
    cpu_kernels._check(cpu_kernels._LIB.nlse_cpu_set_threads(count), "set_threads")


def timed_kernels(backend, arrays, calls):
    """Return each kernel's best ms."""
    return {
        name: MS * profile_kernels.timed(call, backend, lambda: arrays["A"])[0]
        for name, call in calls.items()
    }


def measure(n, counts):
    """Return the step's ms per round and the kernels' best ms, per count."""
    simu, field = roofline.build_solver("CPU", n)
    backend = simu._backend
    arrays, calls = kernel_calls(backend, n)
    for count in counts:  # warm: plans, tuning, page faults
        resize(count)
        timed_step(simu, field)
        timed_kernels(backend, arrays, calls)
    steps = {count: [] for count in counts}
    best = {count: dict.fromkeys(calls, float("inf")) for count in counts}
    for i in range(ROUNDS):
        shift = i % len(counts)
        for count in counts[shift:] + counts[:shift]:
            resize(count)
            steps[count].append(timed_step(simu, field))
            kernels = timed_kernels(backend, arrays, calls)
            best[count] = {k: min(best[count][k], v) for k, v in kernels.items()}
    return steps, best, roofline.step_path(simu, Method.SPLIT_STEP)


def report(n, count, steps, kernels, path):
    """Print one grid and count's line."""
    resize(count)
    print(json.dumps({
        "n": n, "threads": count, "path": path,
        "fft_threads": cpu_tuning.fft_threads((n, n), np.dtype(DTYPE)),
        "step_ms_best": round(min(steps), DIGITS),
        "step_ms_median": round(statistics.median(steps), DIGITS),
        "kernels_ms": {k: round(v, DIGITS) for k, v in kernels.items()},
    }), flush=True)  # fmt: skip


def main():
    """Print the configuration, then every grid's lines."""
    counts = [int(value) for value in sys.argv[FIRST_COUNT:]]
    if not counts:
        sys.exit(__doc__)
    print(json.dumps({
        "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "load_average": [round(x, DIGITS) for x in os.getloadavg()],
        "pool_at_start": cpu_kernels._LIB.nlse_cpu_threads(), "counts": counts,
        "rounds": ROUNDS, "steps": STEPS, "dtype": np.dtype(DTYPE).name,
        "blocking": os.environ.get("NLSE_CPU_BLOCKING"),
    }), flush=True)  # fmt: skip
    for n in SIZES:
        steps, best, path = measure(n, counts)
        for count in counts:
            report(n, count, steps[count], best[count], path)


if __name__ == "__main__":
    main()
