#!/usr/bin/env python3
"""Time each pass of the native Metal step on the GPU, and the step without the profiler.

    python benchmarks/metal_passes.py --sizes 1024 2048 --batches 1 8
    python benchmarks/metal_passes.py --sizes 2048 --batches 1 --steps 100 --json

A Lie split step of NLSE on one ``libnlse_metal`` context (its tuned VkFFT setting,
``metal_tuning.setting``), its propagator separable and a run serial set, as a
segment's is: the fused passes, or VkFFT's, where a lone plane, and planes of
1024^2 or more, convolve. ``MetalStep.profile`` runs each pass in its
own command buffer and reads its GPU start and end; the first step, which fills
the convolution's kernel, is dropped. ``encoded`` is the same run as segments
encode it, all passes in one encoder each step on MLX's command buffer, timed on
the host as the slope between ``steps`` and ``2 steps``: the per-pass sum less
``encoded`` is what the profiler adds (one command buffer per pass).

The tree measured is the one imported: set ``PYTHONPATH`` and
``NLSE_NATIVE_LIB_DIR`` to time another (docs/contributing.md).
"""

import argparse
import ctypes
import json
import statistics
import time

import mlx.core as mx
import numpy as np
from NLSE._native import load_mlx_extension
from NLSE.backends import metal_tuning
from NLSE.kernels import metal_step

DZ = 1e-3  # the nonlinear length of each step; its value does not change the work
NL_G = 1.0  # the members' g and 1 / Isat: kernels.metal's nl_step reads both
NL_INV_ISAT = 0.1
STEPS = 60  # steps per profiled run, the first dropped
ENCODED_REPEATS = 5  # host timings of the encoded run, the least kept
PASS_SLOTS = 8  # passes a step may have at most: capacity per step
MS_PER_SECOND = 1e3  # the tables' unit, ms
SIZES = [
    1024,
    2048,
]  # grid sides, points: the log's per-pass table (docs/optimization-log.md)
BATCHES = [1, 8]  # members per context: the same table's


def fill_propagator(step):
    """Fill the context's separable propagator: P = rows[y] columns[x], unit phases.

    A tree that steps by increment reads P - 1 as (rows + offsets) columns.
    """
    rng = np.random.default_rng(0)
    ny, nx = step.shape[:2]
    rows = np.exp(2j * np.pi * rng.random(ny))
    columns = np.exp(2j * np.pi * rng.random(nx))
    n = ny * nx
    if hasattr(step, "offsets"):
        step.rows()[...] = (rows - 1) / n
        step.columns()[...] = columns
        step.offsets()[...] = (1 - 1 / columns) / n
    else:
        step.rows()[...] = rows / n
        step.columns()[...] = columns
    step.members()[...] = (0.0, NL_G, NL_INV_ISAT)


def field_values(step):
    """Return a unit-modulus random field of the context's batch and shape."""
    rng = np.random.default_rng(1)
    shape = (step.batch, *step.shape)
    return np.exp(2j * np.pi * rng.random(shape)).astype(np.complex64)


def profiled(step, values, steps):
    """Return ``{pass name: [seconds per step]}`` past the first step, and the sums."""
    params = metal_step.run_params(steps, after=(DZ,), serial=metal_step.new_serial())
    seconds, kinds, _ = step.profile(params, values, PASS_SLOTS * (steps + 1))
    per_kind = {}
    for kind in sorted(set(kinds.tolist())):
        name = metal_step.PASS_NAMES[kind]
        times = seconds[kinds == kind].tolist()
        per_kind[name] = times[1:] if len(times) == steps else times
    return per_kind


def encoded_seconds(step, values, steps):
    """Return the least host seconds of ``steps`` encoded steps, as a segment runs them."""
    run = load_mlx_extension().run
    best = float("inf")
    for _ in range(ENCODED_REPEATS):
        params = metal_step.run_params(
            steps, after=(DZ,), serial=metal_step.new_serial()
        )
        field = mx.array(values)
        mx.eval(field)
        start = time.perf_counter()
        out, *_ = run(field, step.handle, ctypes.addressof(params), [], [])
        mx.eval(out)
        best = min(best, time.perf_counter() - start)
    return best


def measure(n, batch, steps, coalesced=None, fused=0):
    """Return one grid and batch's per-pass statistics and its encoded step, ms.

    ``coalesced`` and ``fused`` pin the setting; ``None`` takes the tuned one.
    """
    if coalesced is None:
        setting = metal_tuning.setting((n, n), batch)
    else:
        setting = metal_tuning.Setting(coalesced, fused)
    step = metal_step.MetalStep((n, n), *setting, batch=batch)
    fill_propagator(step)
    values = field_values(step)
    passes = profiled(step, values, steps)
    slope = encoded_seconds(step, values, 2 * steps) - encoded_seconds(
        step, values, steps
    )
    uploads, convolution_uploads = step.transform_uploads()
    step.close()
    stats = {
        name: (
            MS_PER_SECOND * min(t),
            MS_PER_SECOND * statistics.median(t),
            MS_PER_SECOND * (max(t) - min(t)),
        )
        for name, t in passes.items()
        if name != "rest"
    }
    total = sum(median for _, median, _ in stats.values())
    return {
        "n": n,
        "batch": batch,
        "passes": stats,
        "sum_median_ms": total,
        "encoded_ms": MS_PER_SECOND * slope / steps,
        "uploads": uploads,
        "convolution_uploads": convolution_uploads,
        "setting": list(setting),
    }


def print_result(result):
    """Print one measurement as a table."""
    print(
        f"{result['n']}^2 x {result['batch']}: encoded {result['encoded_ms']:.4f} ms/step, "
        f"per-pass medians sum {result['sum_median_ms']:.4f}; VkFFT uploads "
        f"{result['uploads']}, convolution {result['convolution_uploads']}; "
        f"tuning {result['setting']}"
    )
    for name, (low, median, spread) in result["passes"].items():
        print(
            f"    {name:12s} min {low:.4f}  median {median:.4f}  spread {spread:.4f} ms"
        )


def main(argv=None):
    """Parse arguments and print each grid and batch's passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    parser.add_argument("--batches", nargs="*", type=int, default=BATCHES)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--coalesced", type=int, help="pin VkFFT's coalesced bytes")
    parser.add_argument(
        "--fused",
        type=int,
        help="with --coalesced, pin the fused passes' columns a group, 0 VkFFT's step",
    )
    parser.add_argument("--json", action="store_true", help="one JSON line each")
    args = parser.parse_args(argv)
    if args.fused is not None and args.coalesced is None:
        parser.error("--fused pins the setting with --coalesced, which is missing")
    for n in args.sizes:
        for batch in args.batches:
            result = measure(n, batch, args.steps, args.coalesced, args.fused or 0)
            if args.json:
                print(json.dumps(result))
            else:
                print_result(result)


if __name__ == "__main__":
    main()
