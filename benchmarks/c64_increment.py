#!/usr/bin/env python3
r"""The complex64 linear step as an increment: its error and its cost, two trees.

    python benchmarks/c64_increment.py error --tree main=DIR --tree patched=DIR
    python benchmarks/c64_increment.py cost --tree main=DIR --tree patched=DIR \\
        --sizes 1024 2048 --batches 1 8

Each tree is a directory holding an ``NLSE`` package with its native libraries
built into ``NLSE/_lib``; each is measured in a child process of its own, with
its own cache directory, the sides interleaved round by round.

``error``: a plane wave (Fourier bin PLANE_BIN along x, an exact mode of the
grid) and a Gaussian propagated linearly over STEPS steps to one Rayleigh
length, against their closed forms: the largest phase error, and the plane
wave's relative L2 error. Unblocked, then forced through the blocked step.

``cost``: ms per step as the slope between two run lengths (min and median of
the rounds), on each tree's tuned CPU step, the child's peak resident memory and,
on macOS, the device memory Metal holds for the process at the end of the
longer run, its solver alive (OpenCL's buffers included: the host peak does not
see them); on MLX also MLX's peak device memory and the bytes of the Metal
contexts the run kept. ``--steps`` sets the two run lengths.

``--backend`` picks the backend (CPU by default); the blocked rows and the
CPU tuning apply to CPU only. ``--n`` sets the error's grid, ``--splitting``
and ``--solver`` the cost's step. ``--path graph`` forces MLX's graph kernels by
refusing every native segment (``MLXBackend.open_segment``); ``native`` is the
default, and the error rows say how many Metal contexts the run made.

    python benchmarks/c64_increment.py error --backend MLX --n 256 --path graph \
        --tree main=DIR --tree patched=DIR
    python benchmarks/c64_increment.py cost --backend MLX --rounds 7 \
        --splitting strang --solver CNLSE --sizes 1024 --tree ...
"""

import argparse
import ctypes
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
from profile_backends import (
    build,
    check_step_kept,
    input_field,
    interleave,
    load_package,
    step_for,
)

# The error problem, as in the design note's prototype (proto/decompose.py).
ERROR_N = 128  # points a side
WINDOW = 4e-3  # m
WAIST = 200e-6  # m, of the Gaussian
WAVELENGTH = 780e-9  # m
STEPS = 10_000  # steps to one Rayleigh length
PLANE_BIN = 5  # Fourier bin of the plane wave along x
# Points of the Gaussian whose phase is compared: intensity above this
# fraction of the peak, where the phase is defined to better than rounding.
GAUSS_MASK = 1e-2
# The blocked step forced for the error: rows per block and shares, a split
# every grid in the table divides (tests/backends/test_cpu_blocked_step.py).
FORCED_ROWS, FORCED_THREADS = 8, 2
# Run lengths of the cost slope, steps; rounds of the interleaving. A GPU
# step is 0.03-1 ms: 200 steps between the two keep the slope above launch noise.
COST_LOW, COST_HIGH = 4, 24
GPU_COST_LOW, GPU_COST_HIGH = 20, 220
ROUNDS = 3
SOLVER = "NLSE"
# ru_maxrss's unit: bytes on macOS, KiB on Linux (getrusage(2) of each).
MAXRSS_BYTES = 1 if sys.platform == "darwin" else 1024
MIB = 2**20
# MTLDevice.currentAllocatedSize, through the Objective-C runtime: what Metal,
# under Apple's OpenCL too, holds for this process (macOS only).
METAL_FRAMEWORK = "/System/Library/Frameworks/Metal.framework/Metal"
OBJC_RUNTIME = "/usr/lib/libobjc.dylib"


def forced_step(rows, threads, backend, shape, dtype):
    """Stand in for ``cpu_tuning.blocked_step``: always blocked, on one split."""
    from NLSE.kernels.cpu_blocked import BlockedStep

    return BlockedStep(shape, dtype, rows, threads)


def no_segment(backend, segment):
    """Stand in for ``MLXBackend.open_segment``: no native step, the graph runs."""
    return None


def force_path(backend, path):
    """Force MLX's graph kernels where path is "graph"; the native step is the default."""
    if backend == "MLX" and path == "graph":
        from NLSE.backends.mlx_backend import MLXBackend

        MLXBackend.open_segment = no_segment
    else:
        pass  # the backend picks its own step


def metal_contexts():
    """Return the Metal contexts kept and their bytes, or (0, 0) without MLX's step."""
    try:
        from NLSE.backends import metal_tuning
    except ImportError:
        return 0, 0
    steps = list(metal_tuning._contexts.values())
    return len(steps), sum(step.context_bytes() for step in steps)


def phase_errors(out, exact, mask):
    """Return the largest phase error over ``mask`` and the relative L2 error."""
    ratio = out[mask] / exact[mask]
    relative = np.linalg.norm(out - exact) / np.linalg.norm(exact)
    return float(np.max(np.abs(np.angle(ratio)))), float(relative)


def linear_solver(nlse_module, n, backend):
    """Return a lossless, linear NLSE of n x n points over WINDOW."""
    return nlse_module.NLSE(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=0,
        V=None,
        L=1,
        NX=n,
        NY=n,
        Isat=1e30,
        wvl=WAVELENGTH,
        backend=backend,
    )


def measure_error(nlse_module, blocked, backend, n, path):
    """Return the plane wave's and the Gaussian's errors over STEPS steps."""
    force_path(backend, path)
    if blocked:
        from NLSE.backends import cpu_tuning

        cpu_tuning.blocked_step = partial(forced_step, FORCED_ROWS, FORCED_THREADS)
    else:
        pass  # NLSE_CPU_BLOCKING=0 in the child's environment
    simu = linear_solver(nlse_module, n, backend)
    z = simu.k * WAIST**2 / 2
    kx = simu.Kxx[0, PLANE_BIN]
    r_sq = simu.XX**2 + simu.YY**2
    q = 1 + 2j * z / (simu.k * WAIST**2)
    cases = {
        "plane": (
            np.exp(1j * kx * simu.XX),
            np.exp(1j * kx * simu.XX - 1j * kx**2 / (2 * simu.k) * z),
        ),
        "gauss": (np.exp(-r_sq / WAIST**2), np.exp(-r_sq / (WAIST**2 * q)) / q),
    }
    results = {}
    for name, (start, exact) in cases.items():
        out = simu.out_field(
            start.astype(np.complex64),
            z,
            delta_z=z / STEPS,
            verbose=False,
            plot=False,
            normalize=False,
        )
        out = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
        mask = np.abs(exact) ** 2 > GAUSS_MASK * np.max(np.abs(exact) ** 2)
        results[name] = phase_errors(out, exact, mask)
    results["contexts"] = metal_contexts()[0]
    return results


def time_steps(nlse_module, args, field, steps):
    """Return seconds of a run of ``steps`` steps on a fresh solver, and MiB held."""
    simu = build(nlse_module, args.solver, args.backend, args.n)
    delta_z = step_for(simu)
    splitting = getattr(nlse_module.Splitting, args.splitting.upper())
    start = time.perf_counter()
    out = simu.out_field(
        field.copy(),
        steps * delta_z,
        delta_z=delta_z,
        splitting=splitting,
        verbose=False,
        plot=False,
    )
    simu._backend.to_numpy(out)  # MLX is lazy: the run ends when its field is read
    seconds = time.perf_counter() - start
    check_step_kept(simu, delta_z)
    return seconds, device_held_mib()


def device_held_mib():
    """Return the MiB Metal holds for this process, or None off macOS."""
    if sys.platform != "darwin":
        return None
    else:
        objc = ctypes.cdll.LoadLibrary(OBJC_RUNTIME)
        metal = ctypes.cdll.LoadLibrary(METAL_FRAMEWORK)
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_msgSend.restype = ctypes.c_uint64
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        device = metal.MTLCreateSystemDefaultDevice()
        selector = objc.sel_registerName(b"currentAllocatedSize")
        return objc.objc_msgSend(device, selector) / MIB


def measure_cost(nlse_module, args):
    """Return ms per step, the path the step took, and the memory in MiB."""
    from NLSE.backends import tune_cpu_step

    backend, n, batch = args.backend, args.n, args.batch
    force_path(backend, args.path)
    if backend == "CPU":
        tune_cpu_step((n, n), np.complex64)  # cached by an earlier round
        low_steps, high_steps = COST_LOW, COST_HIGH
    else:
        low_steps, high_steps = GPU_COST_LOW, GPU_COST_HIGH
    low_steps, high_steps = args.steps or (low_steps, high_steps)
    simu = build(nlse_module, args.solver, backend, n)
    field = input_field(simu, args.solver, np)
    if batch > 1:
        field = np.broadcast_to(field, (batch, *field.shape)).copy()
    else:
        pass  # one field
    time_steps(nlse_module, args, field, low_steps)  # plans and propagators warm
    low, _ = time_steps(nlse_module, args, field, low_steps)
    high, held = time_steps(nlse_module, args, field, high_steps)
    path = cpu_path(simu, n) if backend == "CPU" else f"{backend} {args.path}"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * MAXRSS_BYTES / MIB
    result = {
        "ms": (high - low) / (high_steps - low_steps) * 1e3,
        "path": path if batch == 1 or backend != "CPU" else "unblocked (batch)",
        "peak_mib": peak,
        "held_mib": held,
    }
    if backend == "MLX":
        import mlx.core as mx

        result["device_peak_mib"] = mx.get_peak_memory() / MIB
        result["context_mib"] = metal_contexts()[1] / MIB
    else:
        pass  # the host's peak is the device's
    return result


def cpu_path(simu, n):
    """Return which CPU step a batch-1 grid took: blocked (rows x shares) or not."""
    step = simu._backend.build_fft((n, n), (-2, -1), np.complex64)[0].blocked_step()
    return "unblocked" if step is None else f"blocked {step.rows}x{step.threads}"


def child(args):
    """Measure in this process, from the tree given, and print JSON."""
    nlse_module = load_package(args.package_root)
    if args.command == "child-error":
        result = measure_error(
            nlse_module, args.blocked, args.backend, args.n, args.path
        )
    else:
        result = measure_cost(nlse_module, args)
    print(json.dumps(result))


def run_child(name, root, cache, extra):
    """Run one measurement of the tree ``root`` in a child, its cache ``cache``."""
    environment = dict(
        os.environ,
        PYTHONPATH=root,
        NLSE_NATIVE_LIB_DIR=str(Path(root) / "NLSE" / "_lib"),
        NLSE_CACHE_DIR=cache,
        NLSE_QUIET="1",
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *extra,
        "--package-root",
        root,
    ]
    print(f"  {name}: {' '.join(extra)}", file=sys.stderr, flush=True)
    done = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, text=True, env=environment
    )
    return json.loads(done.stdout)


def trees(args):
    """Return ``{name: (root, cache directory)}`` of the --tree arguments."""
    cache_root = Path(tempfile.mkdtemp(prefix="nlse-c64-increment-"))
    found = {}
    for entry in args.tree:
        name, root = entry.split("=", 1)
        found[name] = (root, str(cache_root / name))
    return found


def error_table(args):
    """Print the errors of each tree, unblocked and blocked."""
    for blocked in (False, True) if args.backend == "CPU" else (False,):
        os.environ["NLSE_CPU_BLOCKING"] = "1" if blocked else "0"
        for name, (root, cache) in trees(args).items():
            extra = ["child-error", "--backend", args.backend, "--n", str(args.n)]
            extra += ["--path", args.path]
            extra += ["--blocked"] if blocked else []
            got = run_child(name, root, cache, extra)
            label = "blocked" if blocked else "unblocked"
            plane, gauss = got["plane"], got["gauss"]
            print(
                f"{name:10s} {args.n}^2 {label:9s} {args.path:6s} "
                f"plane max|dphi| {plane[0]:.3e} rad relL2 {plane[1]:.3e}  "
                f"gauss max|dphi| {gauss[0]:.3e} rad  contexts {got['contexts']}",
                flush=True,
            )


def cost_table(args):
    """Print ms per step and peak memory per tree, size and batch, interleaved."""
    found = trees(args)
    for n in args.sizes:
        for batch in args.batches:
            extra = ["child-cost", "--backend", args.backend, "--n", str(n)]
            extra += ["--batch", str(batch), "--path", args.path]
            extra += ["--splitting", args.splitting, "--solver", args.solver]
            extra += ["--steps", *map(str, args.steps)] if args.steps else []
            sides = {
                name: partial(run_child, name, root, cache, extra)
                for name, (root, cache) in found.items()
            }
            taken = interleave(sides, args.rounds)
            for name, results in taken.items():
                print(cost_line(name, n, batch, args, results), flush=True)


def cost_line(name, n, batch, args, results):
    """Return one tree's cost row: min and median ms per step, peaks in MiB."""
    ms = [result["ms"] for result in results]
    # The least round's: the first also tunes, the rest read the cache.
    peak = min(result["peak_mib"] for result in results)
    line = (
        f"{args.solver} {args.splitting} {n}^2 batch {batch} {name:10s} "
        f"min {min(ms):8.4f} median {statistics.median(ms):8.4f} ms/step "
        f"({len(ms)} rounds) host peak {peak:7.0f} MiB "
        f"held {results[-1]['held_mib'] or 0:7.0f} MiB  {results[-1]['path']}"
    )
    if "device_peak_mib" in results[-1]:
        device = min(result["device_peak_mib"] for result in results)
        contexts = results[-1]["context_mib"]
        line += f"  device peak {device:7.1f} MiB contexts {contexts:7.1f} MiB"
    else:
        pass  # a CPU row
    return line


def parse(argv):
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", choices=("error", "cost", "child-error", "child-cost")
    )
    parser.add_argument("--tree", action="append", default=[], help="NAME=DIR")
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 1024, 2048])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--package-root")
    parser.add_argument("--blocked", action="store_true")
    parser.add_argument("--backend", default="CPU")
    parser.add_argument("--n", type=int, default=ERROR_N)
    parser.add_argument("--path", choices=("native", "graph"), default="native")
    parser.add_argument("--splitting", choices=("lie", "strang"), default="lie")
    parser.add_argument("--solver", default=SOLVER)
    parser.add_argument("--steps", type=int, nargs=2, default=None)
    parser.add_argument("--batch", type=int, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    """Parse arguments and run."""
    args = parse(argv)
    if args.command == "error":
        error_table(args)
    elif args.command == "cost":
        cost_table(args)
    else:
        child(args)


if __name__ == "__main__":
    main()
