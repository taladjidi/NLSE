#!/usr/bin/env python3
"""What the machine allows, and how close a step gets to it.

    python benchmarks/roofline.py
    python benchmarks/roofline.py --sizes 1024 2048 --backends MLX

`profile_kernels.py` reports each kernel against the best rate seen in its own
table, which says whether a kernel is the odd one out but not whether the whole
table is slow. This asks the other question: given the hardware, how fast could
a step possibly be?

Three ceilings, each measured rather than taken from a spec sheet, because the
achievable fraction of a rated figure is what a step actually gets:

- streaming bandwidth,
- fused-multiply-add throughput,
- sine, cosine and exponential throughput, which is what the nonlinear
  kernels spend themselves on.

Bandwidth is measured in the DRAM regime, on arrays far larger than a grid,
and one number is used at every size. A grid small enough to sit in cache is
fed faster than that, so its memory share can come out **above 100%**: that
is the reading, not an error -- it says the grid fitted in cache and beat
DRAM, and that bandwidth is no longer what limits it. Making the ceiling
size-dependent instead was tried and is worse: the probe's working set is a
third of a step's, so it reports cache rates a step cannot reach, and the
percentages then swing with the probe rather than with the code.

Ceilings belong to the device, not the framework, so they are probed through
whatever gets closest to the metal -- libnlse_cpu on the CPU, OpenCL or CUDA C on
the GPU -- and every backend on that device is then held to the same number.
MLX cannot be driven to its own hardware's peak from Python, which is a fact
about the probe, not about MLX.

A step is charged for compulsory traffic only: every array it must read and
write, counted once, on the path the step took (`step_path`). Real traffic can
only be larger, so each floor is a true lower bound. A row gives the measured
step's share of each ceiling and names the largest, the ceiling the step
would meet first: only a share near 100% says the step is bound by it.
"""

import argparse
import functools
import math
import os
import platform
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np

# What a 2D transform costs per grid point: rows then columns, each pass
# reading and writing the array, and 5 N log2 N flops per 1D transform.
FFT_PASSES = 4  # array-sized reads and writes per 2D transform
# Field-sized reads a complex64 split step adds on every backend: it steps by
# A + IFFT((P - 1) FFT(A)), transformed in a buffer the pass that follows reads
# beside A (docs/optimization-log.md, "adds its change"; on CUDA, "The
# complex64 linear step adds its change on CUDA").
INCREMENT_READS = 1
# Array-sized reads and writes of CUPY's add of the increment without callbacks:
# it reads the field and the buffer and writes the field (`linear_increment_step`
# in NLSE/kernels/cupy_kernels.py).
ACCUMULATE_PASS = 3
# Array-sized reads and writes of a whole blocked CPU step: three passes, each
# reading and writing the field once (NLSE/kernels/cpu_blocked.py).
BLOCKED_STEP_PASSES = 6
# Array-sized reads and writes of a CPU step inside a run in the mixed domain: its
# two passes, the increment added in place (NLSE/kernels/cpu_spectral.py). The
# run's opening and closing passes are not counted.
MIXED_STEP_PASSES = 4
# The same of an RK4 step there, eight passes: what each stage's pass over the rows
# then the columns reads and writes, the field u, the stage's y, the slope k and
# the sum s (native/cpu/spectral_isa.cpp, finish_stage).
MIXED_RK4_PASSES = (
    (2 + 4)  # u to s; u and s to s and y
    + 2 * (2 + 6)  # y to k; y, k, u and s to s and y, twice
    + (3 + 4)  # y and s to s; y, s and u to u
)
# Array-sized reads and writes of a fused-axis step (CUPY, CL) before the
# increment's read: the column pass and the line pass, each reading and writing the field
# (kernels/shared_source/fused_axis.h).
FUSED_AXIS_PASSES = 4
# The same of a split step in passes of one axis each (CUPY, CL): one pass a step,
# the run's one more not counted (kernels/shared_source/fused_axis.h, axis_pass).
ONE_AXIS_PASSES = 2
# The same of an RK4 step there and on MLX's fused columns, four passes: what each
# stage reads and writes of the field u, the stage's y, the sum s and the open slope p
# (kernels/shared_source/fused_axis.h, rk4_pass).
ONE_AXIS_RK4_PASSES = (
    (2 + 2)  # u and p to s and p
    + (3 + 3)  # u, s and p to s, y and p
    + (4 + 3)  # y, p, u and s to u, y and p
    + (3 + 2)  # y, p and u to u and p
)
# The same of the Metal step's two passes in place, the add inside
# (native/metal/fused_axis.metal).
METAL_FUSED_PASSES = 4
# Array-sized reads and writes of a Metal step (native/metal/step.cpp): the
# nonlinear pass, four 1D transforms and the propagator, 2 each; as a
# convolution the y transforms and the propagator are one pass that also reads
# its kernel (docs/optimization-log.md, "A lone plane's linear sub-steps").
METAL_STEP_PASSES = 12
METAL_CONVOLUTION_PASSES = 9
# What one split step does per grid point besides its transforms: a complex
# multiply by the propagator, and the nonlinear step's flops and its one
# sin+cos+exp, as this tool has always charged them (not re-derived here).
PROPAGATOR_FLOPS = 6
NONLINEAR_FLOPS = 14.0
SLOPE_FLOPS = 12  # of the nonlinear term of an RK4 slope, charged as before
RK4_STAGES = 4
NONLINEAR_TRANSCENDENTALS = 1.0
# The CPU's sine, cosine and exponential probe: the native step's frozen lossy
# branch, one exp and one sincos an element. alpha (1/m) alternates in sign so
# the field keeps its size; |2 alpha dz| > cpu._LOSS_SOLVED_LIMIT picks the branch.
TRANS_ALPHA = 0.1
TRANS_DZ = 1.0  # m
GIGA = 1e9  # the ceilings are in G per second
MS_PER_S = 1e3
PERCENT = 100
# The timed beam, SI units: 1.05 W in a defocusing medium saturating at
# 1e5 W/m^2, in an 8 mm window over a 10 mm cell; a Gaussian of BEAM_WAIST (m).
BEAM = {
    "alpha": 0.0,
    "power": 1.05,
    "window": 8e-3,
    "n2": -1.6e-9,
    "L": 10e-3,
    "Isat": 1e5,
}
BEAM_WAIST = 2e-3
# Step every timed run takes (m): under the split-step dispersion limit of
# BEAM's window up to 4096x4096, at least 3.11e-6 m there (`_dispersion_max_dz`).
# A grid where the solver lowers it fails its measurement.
STEP_DZ = 1e-6
WARMUP_STEPS = 2  # steps run before timing, which build plans and kernels
TIMING_REPEATS = 3  # a timing is the fastest of this many runs
TIMED_STEPS = 12  # steps of the shorter of a slope's two runs, to begin with
SLOPE_STEPS_RATIO = 2  # steps of a slope's longer run over its shorter run's
# Share of the shorter run the added steps must take, or the steps double: at
# 0.5 they take as long as the run's fixed cost (docs/optimization-log.md).
SLOPE_SHARE = 0.5
MAX_DOUBLINGS = 7  # of the shorter run's steps: a slope still hidden then is an error
# Seconds of a run past which a hidden slope is an error too: 58 times the
# largest fixed cost measured, 86 ms (docs/optimization-log.md).
MAX_RUN_SECONDS = 5.0
# The import names of the packages a timing depends on, named in its header.
TIMED_PACKAGES = ("numpy", "scipy", "cupy", "pyopencl", "mlx")


def fft_bytes(itemsize):
    """Bytes per grid point for one 2D transform."""
    return FFT_PASSES * itemsize


def fft_flops(n):
    """Flops per grid point for one 2D transform of an n x n grid."""
    return 10 * math.log2(n)


def charge_of(charges, path):
    """Return the bytes ``charges`` holds for ``path``.

    Raises:
        ValueError: For a path with no charge.
    """
    if path not in charges:
        raise ValueError(f"path must be one of {sorted(charges)}, got {path!r}")
    return charges[path]


def step_cost(method, splitting, n, itemsize, path):
    """Return (bytes, flops, transcendentals) per grid point for one step.

    Args:
        method (Method): How the step integrates.
        splitting (Splitting):
            ``Splitting.LIE`` or ``Splitting.STRANG``. Strang is charged as
            Lie: with no callback and no potential or a real one, the solver
            merges its half steps (`_merges_strang_halves`); a complex
            potential would not merge.
        n (int): Points per axis.
        itemsize (int): Bytes of a complex element.
        path (str): How the step ran, as `step_path` names it ("accumulated"
            is complex64 only). RK4 takes "separate", "mixed" or "one-axis".

    Returns:
        tuple of float: Bytes, flops and sin+cos+exp evaluations per grid point.

    Raises:
        ValueError: For a splitting or a path this has no charge for.
    """
    c = itemsize  # a complex element
    f = fft_bytes(itemsize)
    ffts = fft_flops(n)

    from NLSE import Method, Splitting

    if method is Method.SPLIT_STEP:
        if splitting not in (Splitting.LIE, Splitting.STRANG):
            raise ValueError(f"no charge for splitting {splitting.value!r}")
        nl_b = 2 * c
        # shortcut: charged at every itemsize though complex128 steps by a
        # product; only complex64 is timed, split the charge when 128 is.
        # "accumulated" is complex64 only.
        added = INCREMENT_READS * c
        moved = {
            # fft, propagator multiply, ifft, nonlinear step: a pass each.
            "separate": 2 * f + 3 * c + nl_b + added,
            # cuFFT store callbacks: the propagator in the forward transform's
            # store, the nonlinear step in the inverse's.
            "callbacks": 2 * f + added,
            # CUPY complex64 on cuFFT without callbacks: the add is a pass of its own.
            "accumulated": 2 * f + 3 * c + ACCUMULATE_PASS * c + nl_b,
            "blocked": BLOCKED_STEP_PASSES * c + added,
            "mixed": MIXED_STEP_PASSES * c,
            "fused": FUSED_AXIS_PASSES * c + added,
            "one-axis": ONE_AXIS_PASSES * c,
            "in place": METAL_FUSED_PASSES * c,
            "native": METAL_STEP_PASSES * c + added,
            "convolution": METAL_CONVOLUTION_PASSES * c + added,
        }
        flops = 2 * ffts + PROPAGATOR_FLOPS + NONLINEAR_FLOPS
        return charge_of(moved, path), flops, NONLINEAR_TRANSCENDENTALS

    # RK4: four right-hand sides, each a transform pair plus an additive
    # nonlinear term, and the stage updates between them.
    rhs_b = 2 * f + 3 * c + 3 * c
    stages = 5 * c + 6 * c + 6 * c + 5 * c
    moved = {
        "separate": RK4_STAGES * rhs_b + stages,
        "mixed": MIXED_RK4_PASSES * c,
        "one-axis": ONE_AXIS_RK4_PASSES * c,
    }
    flops = RK4_STAGES * (2 * ffts + PROPAGATOR_FLOPS + SLOPE_FLOPS)
    return charge_of(moved, path), flops, float(RK4_STAGES)


# ── Ceiling probes ───────────────────────────────────────────────────────────

GPU_C = """
KERNEL void copy_k(GLOBAL const float4* a, GLOBAL float4* b, int n, int reps) {
    int i = TID; int s = NTHREADS;
    for (int j = i; j < n; j += s) b[j] = a[j];
}
// Scalars, not float4: CUDA's float4 is a plain struct with no arithmetic
// operators, so the vector spelling compiles only under OpenCL. Eight
// independent chains give the pipeline enough to keep busy without them.
KERNEL void fma_k(GLOBAL const float* a, GLOBAL float* b, int n, int reps) {
    int i = TID;
    float x0 = a[i], x1 = x0 + 1.0f, x2 = x0 + 2.0f, x3 = x0 + 3.0f;
    float x4 = x0 + 4.0f, x5 = x0 + 5.0f, x6 = x0 + 6.0f, x7 = x0 + 7.0f;
    for (int r = 0; r < reps; ++r) {
        x0 = x0 * 1.0000001f + 1e-7f; x1 = x1 * 1.0000001f + 1e-7f;
        x2 = x2 * 1.0000001f + 1e-7f; x3 = x3 * 1.0000001f + 1e-7f;
        x4 = x4 * 1.0000001f + 1e-7f; x5 = x5 * 1.0000001f + 1e-7f;
        x6 = x6 * 1.0000001f + 1e-7f; x7 = x7 * 1.0000001f + 1e-7f;
    }
    b[i] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}
KERNEL void trans_k(GLOBAL const float* a, GLOBAL float* b, int n, int reps) {
    int i = TID;
    float x = a[i], acc = 0.0f;
    for (int r = 0; r < reps; ++r) {
        float s = SIN(x + (float)r), c = COS(x + (float)r);
        acc += s * c * EXP(-FABS(x) * 1e-3f);
    }
    b[i] = acc;
}
"""

COPY_TRIALS = 9  # timings of one copy, of which the best is kept
CUDA_BLOCK = 256  # threads per block of the probe launches
SLOPE_TRIALS = 5  # timings of one run length, of which the best is kept
FMA_CHAINS = 8  # independent accumulators per work item in the GPU fma_k
# FMAs per float in the shorter of the slope's two runs. By slope libnlse_cpu's
# probe gave 1516 GFLOP/s from 3000 and 1522 from 30000 on an M3 Max, 524 and
# 522 on a Ryzen 3 4100; from 300, where a call is near its launch, 2567 on the
# M3. Measured 2026-11-29.
CPU_FMA_REPEATS = 3000
# Arrays rk4_axpy streams per element, a += c k in place: two reads, one write.
CPU_STREAM_ACCESSES = 3
# Arrays a copy streams per element: one read, one write. The CPU stream ceiling
# is this copy, not libnlse_cpu's own kernels, which would grade themselves.
CPU_COPY_ACCESSES = 2

CL_DIALECT = {
    "KERNEL": "__kernel",
    "GLOBAL": "__global",
    "TID": "get_global_id(0)",
    "NTHREADS": "get_global_size(0)",
    "SIN": "sin",
    "COS": "cos",
    "EXP": "exp",
    "FABS": "fabs",
}
CUDA_DIALECT = {
    "KERNEL": 'extern "C" __global__',
    "GLOBAL": "",
    "TID": "(blockIdx.x * blockDim.x + threadIdx.x)",
    "NTHREADS": "(gridDim.x * blockDim.x)",
    "SIN": "sinf",
    "COS": "cosf",
    "EXP": "expf",
    "FABS": "fabsf",
}


def _render(dialect):
    """Substitute one dialect's spellings into the probe source."""
    src = GPU_C
    for key, value in dialect.items():
        src = src.replace(key, value)
    return src


def _best_of(fn, reps, sync):
    """Return the best of SLOPE_TRIALS wall times of ``fn(reps)`` and a sync."""
    best = float("inf")
    for _ in range(SLOPE_TRIALS):
        t = time.perf_counter()
        fn(reps)
        sync()
        best = min(best, time.perf_counter() - t)
    return best


def slope(fn, k, sync):
    """Seconds for one call, with launch overhead cancelled by a slope."""
    for _ in range(2):
        fn(k)
        sync()

    return (_best_of(fn, 2 * k, sync) - _best_of(fn, k, sync)) / k


def stream_rate(copy_at, elements, element_bytes=8):
    """GB/s from the slope between two array sizes, ``element_bytes`` moved per element.

    A fixed number of repeats cannot be used here: every form of it either
    leaves the launch cost in (at 8 MiB it is twice the copy) or lets the
    compiler keep a thread's elements in registers across the repeats, which
    reported 24 TB/s on a machine rated for 400 GB/s. Growing the array
    instead cancels the launch cost and leaves nothing to fold.

    Fitted over four sizes rather than differenced over two: at these sizes a
    single difference sits close to the timer's own noise, and the noisiest
    sample is the one that looks fastest.
    """
    sizes = [elements * m for m in (1, 2, 3, 4)]
    times = [copy_at(s) for s in sizes]
    x = np.array(sizes, dtype=float)
    y = np.array(times, dtype=float)
    seconds_per_element = ((x - x.mean()) * (y - y.mean())).sum() / (
        (x - x.mean()) ** 2
    ).sum()
    return element_bytes / seconds_per_element / 1e9 if seconds_per_element > 0 else 0.0


def _native_trans(field, reps):
    """Step a complex64 field ``reps`` times in libnlse_cpu's frozen lossy branch."""
    from NLSE.kernels import cpu

    for i in range(reps):
        alpha = TRANS_ALPHA if i % 2 == 0 else -TRANS_ALPHA
        cpu._square_mod_nl_prop(field, TRANS_DZ, alpha, 1.0, math.inf)


def _axpy_time(rng, elements):
    """Seconds for rk4_axpy over ``elements`` complex64 in place, the fastest of 9."""
    from NLSE.kernels import cpu

    axpy = cpu._NATIVE_AXPY[np.dtype(np.complex64)]
    a, k = (rng.random(2 * elements, dtype=np.float32).view(np.complex64) for _ in "ak")
    args = (a.ctypes.data, a.ctypes.data, 0.0, k.ctypes.data, elements)
    cpu._check(axpy(*args), "rk4_axpy")
    return min(_wall(functools.partial(axpy, *args)) for _ in range(9))


def _copy_share(dst, src, share):
    """Copy one share of ``src`` into ``dst``; numpy releases the GIL for it."""
    np.copyto(dst[share], src[share])


def _map_all(pool, fn, items):
    """Run ``fn`` over ``items`` on ``pool`` and wait for all of them."""
    list(pool.map(fn, items))


def _copy_time(elements):
    """Seconds for a copy of ``elements`` complex64 by one thread per CPU, fastest of 9.

    The independent stream ceiling: numpy's copy, split over the CPUs the
    process may run on, moves the memory traffic of a copy without any of the
    kernels being graded.
    """
    threads = os.cpu_count() or 1
    src = np.ones(elements, np.complex64)
    dst = np.empty_like(src)
    bounds = np.linspace(0, elements, threads + 1, dtype=np.int64)
    shares = [slice(a, b) for a, b in pairwise(bounds)]
    copy = functools.partial(_copy_share, dst, src)
    with ThreadPoolExecutor(threads) as pool:
        run = functools.partial(_map_all, pool, copy, shares)
        return min(_wall(run) for _ in range(9))


def cpu_axpy_rate(working_bytes):
    """GB/s of libnlse_cpu's rk4_axpy in place, the kernel row against the ceiling."""
    n = max(working_bytes // np.dtype(np.complex64).itemsize, 1 << 16)
    return stream_rate(
        functools.partial(_axpy_time, np.random.default_rng(0)),
        n,
        CPU_STREAM_ACCESSES * np.dtype(np.complex64).itemsize,
    )


def _fma_run(chains, reps):
    """Run libnlse_cpu's FMA probe ``reps`` FMAs deep on every float of ``chains``."""
    from NLSE.kernels import cpu

    cpu._check(cpu._FMA_PROBE(chains.ctypes.data, chains.size, reps), "fma_probe")


def cpu_ceilings(working_bytes):
    """Measure the CPU's three ceilings, streaming at the given size.

    Stream is a copy of complex64 split over the CPUs (CPU_COPY_ACCESSES arrays
    an element), not a libnlse_cpu kernel: those are rated against it, by
    ``cpu_axpy_rate``. fma is nlse_cpu_fma_probe, independent chains x = x +
    x PROBE_EPS (native/cpu/kernels.h) of nlse_cpu_fma_probe_floats() floats a
    task, through libnlse_cpu on its pool, in its dispatched ISA; trans the
    frozen lossy step.
    """
    from NLSE.kernels import cpu

    n = max(working_bytes // np.dtype(np.complex64).itemsize, 1 << 16)
    rng = np.random.default_rng(0)
    noop = lambda: None  # noqa: E731
    stream = stream_rate(
        _copy_time,
        n,
        CPU_COPY_ACCESSES * np.dtype(np.complex64).itemsize,
    )

    # Compute ceilings are a property of the machine, not of the working set,
    # so they are measured once at a size that keeps the units busy.
    big = rng.random(1 << 22, dtype=np.float32)
    small = big[: 1 << 20].copy()

    # Per repeat, by slope: on all cores one call is under a ms, near its launch.
    t = slope(functools.partial(_fma_run, small), CPU_FMA_REPEATS, noop)
    floats = small.size // cpu._FMA_PROBE_FLOATS * cpu._FMA_PROBE_FLOATS
    fma = floats * 2 / t / 1e9 if t > 0 else 0.0

    field = big.astype(np.complex64)
    t = slope(functools.partial(_native_trans, field), 4, noop)
    return {"stream": stream, "fma": fma, "trans": big.size / t / 1e9 if t > 0 else 0.0}


def _wall(fn):
    """Seconds for one call."""
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def _cl_copy_once(q, copy_k, args):
    """Launch the copy kernel once and wait for it."""
    copy_k(*args, np.int32(1))
    q.finish()


def _cl_copy_time(q, copy_k, rng, elements):
    """Return the best seconds of a copy of ``elements`` floats through OpenCL."""
    import pyopencl.array as cla

    a = cla.to_device(q, rng.random(elements, dtype=np.float32))
    b = cla.empty_like(a)
    args = (q, (elements // 4,), None, a.data, b.data, np.int32(elements // 4))
    once = functools.partial(_cl_copy_once, q, copy_k, args)
    once()
    return min(_wall(once) for _ in range(COPY_TRIALS))


def cl_ceilings(working_bytes):
    """Measure the GPU's ceilings through OpenCL."""
    import pyopencl as cl
    import pyopencl.array as cla

    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)
    prog = cl.Program(ctx, _render(CL_DIALECT)).build(options="-cl-mad-enable")
    kern = {n: cl.Kernel(prog, n) for n in ("copy_k", "fma_k", "trans_k")}

    n = max(working_bytes // 4, 1 << 16)
    rng = np.random.default_rng(0)
    sync = q.finish

    stream = stream_rate(functools.partial(_cl_copy_time, q, kern["copy_k"], rng), n)

    n = 1 << 24
    a = cla.to_device(q, rng.random(n, dtype=np.float32))
    b = cla.empty_like(a)
    reps = np.int32(512)
    m_fma = n // 8
    t = slope(
        lambda r: [
            kern["fma_k"](q, (m_fma,), None, a.data, b.data, np.int32(m_fma), reps)
            for _ in range(r)
        ],
        2,
        sync,
    )
    fma = m_fma * FMA_CHAINS * int(reps) * 2 / t / 1e9

    tr = np.int32(64)
    m = n // 16
    t = slope(
        lambda r: [
            kern["trans_k"](q, (m,), None, a.data, b.data, np.int32(m), tr)
            for _ in range(r)
        ],
        2,
        sync,
    )
    return {"stream": stream, "fma": fma, "trans": m * int(tr) / t / 1e9}


def _cupy_launch(kern, name, count, *args):
    """Launch kernel ``name`` over ``count`` threads in blocks of CUDA_BLOCK."""
    kern[name]((max(count // CUDA_BLOCK, 1),), (CUDA_BLOCK,), args)


def _cupy_copy_once(launch, elements, a, b):
    """Launch the copy kernel once and wait for it."""
    import cupy as cp

    launch("copy_k", elements // 4, a, b, np.int32(elements // 4), np.int32(1))
    cp.cuda.runtime.deviceSynchronize()


def _cupy_copy_time(launch, elements):
    """Return the best seconds of a copy of ``elements`` floats through CUDA."""
    import cupy as cp

    a = cp.random.random(elements, dtype=cp.float32)
    b = cp.empty_like(a)
    once = functools.partial(_cupy_copy_once, launch, elements, a, b)
    once()
    return min(_wall(once) for _ in range(COPY_TRIALS))


def cupy_ceilings(working_bytes):
    """Measure the GPU's ceilings through CUDA C."""
    import cupy as cp

    mod = cp.RawModule(code=_render(CUDA_DIALECT))
    kern = {n: mod.get_function(n) for n in ("copy_k", "fma_k", "trans_k")}
    sync = cp.cuda.runtime.deviceSynchronize
    launch = functools.partial(_cupy_launch, kern)
    # np.int32 rather than Python ints: a Python int reaches the kernel as 64
    # bits and does not match an `int` parameter.
    i32 = np.int32

    stream = stream_rate(
        functools.partial(_cupy_copy_time, launch), max(working_bytes // 4, 1 << 16)
    )

    n = 1 << 24
    a = cp.random.random(n, dtype=cp.float32)
    b = cp.empty_like(a)
    reps = 512
    m_fma = n // 8
    t = slope(
        lambda r: [
            launch("fma_k", m_fma, a, b, i32(m_fma), i32(reps)) for _ in range(r)
        ],
        2,
        sync,
    )
    fma = m_fma * FMA_CHAINS * reps * 2 / t / 1e9

    tr, m = 64, n // 16
    t = slope(
        lambda r: [launch("trans_k", m, a, b, i32(m), i32(tr)) for _ in range(r)],
        2,
        sync,
    )
    return {"stream": stream, "fma": fma, "trans": m * tr / t / 1e9}


# A ceiling belongs to the device, so every framework that can reach it is
# tried and the best rate wins -- but only for the metrics that framework can
# be trusted on. MLX cannot be driven near the GPU's FMA peak from Python, and
# Apple's OpenCL carries a launch cost that swamps a small copy: at 2 MiB it
# read 150 GB/s where an MLX step demonstrably moved 252.
PROBES = {
    "cpu": [("libnlse_cpu", cpu_ceilings, {"stream", "fma", "trans"})],
    "gpu": [
        ("opencl", cl_ceilings, {"stream", "fma", "trans"}),
        ("cuda", cupy_ceilings, {"stream", "fma", "trans"}),
    ],
}

# Where the streaming ceiling is measured. Not at the working set size: below
# about 32 MiB the copy is shorter than the launch that carries it and the
# rate that comes back is the launch, not the memory system. A step at those
# sizes cannot reach the ceiling either, and the dispatch column is what says
# so.
CEILING_BYTES = 128 * 1024**2

DEVICE_OF = {"CPU": "cpu", "CL": "gpu", "MLX": "gpu", "CUPY": "gpu"}


_CEILINGS: dict = {}


def measure_ceilings(device, verbose=False):
    """Return the best {stream, fma, trans} the probes reach, or None if one is zero."""
    if device in _CEILINGS:
        return _CEILINGS[device]
    best = {"stream": 0.0, "fma": 0.0, "trans": 0.0}
    for name, probe, trusted in PROBES.get(device, ()):
        try:
            got = probe(CEILING_BYTES)
        except Exception as exc:  # pragma: no cover - depends what is installed
            if verbose:
                print(f"    ({name}: {type(exc).__name__})")
            continue
        if verbose:
            print(
                f"    {name:7s} {got['stream']:7.0f} GB/s "
                f"{got['fma'] / 1e3:6.2f} TFLOP/s {got['trans']:6.1f} G/s"
                f"   trusted for {', '.join(sorted(trusted))}"
            )
        for key in trusted:
            best[key] = max(best[key], got.get(key, 0.0))
    # Every share divides by its ceiling: one that reads zero is no ceiling.
    _CEILINGS[device] = best if min(best.values()) > 0 else None
    return _CEILINGS[device]


# ── Step timing ──────────────────────────────────────────────────────────────


def time_step(backend_name, n, method, splitting):
    """Seconds per step, measured as a slope so setup cancels, and its path.

    Returns:
        tuple of (float, str):
            Seconds per step, and the path the step took (`step_path`).

    Raises:
        RuntimeError:
            If the solver lowered the step, which the slope cannot divide out, if
            the path changed while the step was timed, or if no pair of runs
            shows the slope (`slope_runs`).
    """
    simu, E = build_solver(backend_name, n)
    propagate(simu, E, WARMUP_STEPS, method, splitting)
    # The slope divides by the steps asked for: a lowered step takes more.
    if simu._current_delta_z != STEP_DZ:
        raise RuntimeError(
            f"the solver lowered the step to {simu._current_delta_z:.2e} m "
            f"from {STEP_DZ:.2e} m at {n}x{n}"
        )
    path = step_path(simu, method)
    longer, shorter, steps = slope_runs(simu, E, method, splitting, TIMED_STEPS)
    seconds = (longer - shorter) / ((SLOPE_STEPS_RATIO - 1) * steps)
    if step_path(simu, method) != path:
        raise RuntimeError(f"the step left the {path} path while it was timed")
    return seconds, path


def slope_runs(simu, E, method, splitting, steps):
    """Time runs of steps steps and SLOPE_STEPS_RATIO times as many, until the slope shows.

    The steps double while the added ones take under SLOPE_SHARE of the shorter
    run, whose time is the longer run of the pair before.

    Returns:
        tuple of (float, float, int): Seconds of the longer run and of the
            shorter, and the steps of the shorter.

    Raises:
        RuntimeError:
            If the slope still hides after MAX_DOUBLINGS doublings or in a run
            of MAX_RUN_SECONDS: a disturbed machine, not a step time.
    """
    last = steps * SLOPE_STEPS_RATIO**MAX_DOUBLINGS
    shorter = fastest_run(simu, E, steps, method, splitting)
    while True:
        longer = fastest_run(simu, E, SLOPE_STEPS_RATIO * steps, method, splitting)
        if longer - shorter >= SLOPE_SHARE * shorter:
            return longer, shorter, steps
        if steps >= last or longer >= MAX_RUN_SECONDS:
            raise RuntimeError(
                f"{SLOPE_STEPS_RATIO * steps} steps took {longer:.3g} s and {steps} "
                f"took {shorter:.3g} s: the timing was disturbed"
            )
        steps, shorter = SLOPE_STEPS_RATIO * steps, longer


class StepperLog:
    """A solver's ``_stepper``, keeping the last stepper's class name and propagator.

    It holds its solver weakly: a solver in a cycle is freed by the collector,
    which did so inside a later row's timed run (docs/optimization-log.md).
    """

    def __init__(self, simu):
        self._simu = weakref.ref(simu)
        self._open = type(simu)._stepper
        self.last = None
        self.propagator = None

    def __call__(self, steps, segment):
        stepper = self._open(self._simu(), steps, segment)
        self.last = type(stepper).__name__
        self.propagator = (
            stepper._params.propagator if self.last == "MetalStepper" else None
        )
        return stepper


def build_solver(backend_name, n):
    """Return the timed solver on an n x n grid of ``backend_name``, and its beam.

    Its ``_stepper`` is a `StepperLog`, which `step_path` reads.
    """
    from NLSE import NLSE

    simu = NLSE(**BEAM, V=None, NX=n, NY=n, backend=backend_name)
    simu._stepper = StepperLog(simu)
    E = np.exp(-(simu.XX**2 + simu.YY**2) / BEAM_WAIST**2).astype(np.complex64)
    return simu, E


def propagate(simu, E, steps, method, splitting):
    """Propagate a copy of E by ``steps`` steps of STEP_DZ, and wait for it."""
    out = simu.out_field(
        E.copy(),
        steps * STEP_DZ,
        verbose=False,
        plot=False,
        normalize=False,
        delta_z=STEP_DZ,
        method=method,
        splitting=splitting,
    )
    simu._backend.synchronize(out)


def fastest_run(simu, E, steps, method, splitting):
    """Seconds of the fastest of TIMING_REPEATS propagations of ``steps`` steps."""
    return min(
        _wall(lambda: propagate(simu, E, steps, method, splitting))
        for _ in range(TIMING_REPEATS)
    )


def step_path(simu, method):
    """Name the passes the solver's split step takes, for `step_cost`.

    Args:
        simu (NLSE): A solver of `build_solver` that has propagated.
        method (Method): How the step integrates.

    Returns:
        str: "mixed" where the CPU ran in the mixed domain, either method,
            "one-axis" where CUPY or CL stepped in passes of one axis each, either
            method, or RK4 in the Metal step's (`metal_rk4_path`), "in place"
            where the Metal step took two passes (`metal_path`),
            "blocked" where it takes its three-pass split step, "fused" where
            the fused-axis passes of CUPY or CL stepped the last run, "callbacks"
            where CUPY's cuFFT store callbacks carry the propagator (forward
            transform) and the nonlinear step (inverse transform), "accumulated" for its
            complex64 cuFFT step without them, "convolution" or "native"
            where the Metal step ran (`metal_path`), "separate" everywhere else.
            A native stepper that hands a run back after a failure, which it
            warns of, is still named: such a row's charge is too low.

    Raises:
        RuntimeError: If CUPY built one of those two callbacks and not the other.
    """
    from NLSE import Method

    path = "separate"
    match simu._backend.name, simu._stepper.last:
        case _, "SpectralStepper":
            path = "mixed"
        case _, "OneAxisStepper" | "Rk4Stepper":
            path = "one-axis"
        case _, "MetalStepper" if method is Method.RK4:
            path = metal_rk4_path(simu._stepper.propagator)
        case _ if method is not Method.SPLIT_STEP:
            pass  # the callbacks in CUPY's slopes are not counted
        case "CPU", _ if simu.plans[0].blocked_step() is not None:
            path = "blocked"
        case _, "MetalStepper":
            path = metal_path(simu.NY)
        case _, "FusedAxisStepper":
            path = "fused"
        case "CUPY", _:
            path = cufft_path(simu.plans[0])
    return path


def cufft_path(plan):
    """Name a CUPY step on cuFFT: "callbacks", "accumulated" or "separate".

    The pair of store callbacks depends on the plan's dtype: complex64 builds
    the increment ones. Without them, complex64 adds its change in a pass of
    its own ("accumulated") and complex128 steps by a product ("separate").

    Raises:
        RuntimeError: If the plan holds one of the two store callbacks alone.
    """
    from NLSE.kernels import templating

    increments = plan._dtype == np.complex64
    if increments:
        forward = templating.INCREMENT_SEPARABLE_CALLBACK
        inverse = templating.INCREMENT_NONLINEAR_CALLBACK
    else:
        forward = templating.SEPARABLE_CALLBACK
        inverse = templating.NONLINEAR_CALLBACK
    # Plans are cached per shape, so `_fused` also holds what an RK4 case built.
    # The potential twins of the inverse carry a suffix.
    found = [k for k in plan._fused if k == forward or k.startswith(inverse)]
    has_forward = forward in found
    if has_forward and len(found) > 1:
        return "callbacks"
    if found:
        raise RuntimeError(f"CUPY fused only {sorted(found)}: no charge for that step")
    return "accumulated" if increments else "separate"


def metal_path(ny):
    """Name the Metal step of a lone ny x ny plane.

    "in place" where the grid's tuned setting, settled by the run just timed,
    takes the two passes in place; else "convolution" or "native": the library
    convolves a lone plane whose y length is a power of two (``convolves`` and
    ``make_convolution`` in native/metal/step.cpp) and does not report it, so
    this repeats its rule for the square grids timed here.
    """
    from NLSE.backends import metal_tuning

    if metal_tuning.setting((ny, ny)).fused_columns:
        return "in place"
    # shortcut: misses a y axis VkFFT splits into uploads under the grid's tuned
    # setting (none on an M3 Max up to 4096); ask the library once it reports it.
    return "convolution" if ny & (ny - 1) == 0 else "native"


def metal_rk4_path(propagator):
    """Name the Metal RK4 step run on ``propagator``: "one-axis" or "separate".

    ``propagator``, a ``metal_step.PROPAGATOR_*``, is read from what the run
    just timed stepped on.
    """
    from NLSE.kernels import metal_step

    return "one-axis" if propagator == metal_step.PROPAGATOR_AXES else "separate"


def ceiling_shares(cost, points, ceiling, fixed, measured):
    """Return the time each ceiling allows a step, over the time it took.

    Args:
        cost (tuple of float):
            Bytes, flops and sin+cos+exp per grid point, from `step_cost`.
        points (int): Grid points.
        ceiling (dict): ``stream`` in GB/s, ``fma`` in GFLOP/s, ``trans`` in G/s.
        fixed (float): Seconds a step costs before it touches data (`overhead`).
        measured (float): Seconds the step took (`time_step`).

    Returns:
        dict: ``memory``, ``flops``, ``sincos`` and ``dispatch``: 1.0 is a step
            running at that ceiling.
    """
    nbytes, flops, trans = cost
    floors = {
        "memory": nbytes * points / (ceiling["stream"] * GIGA),
        "flops": flops * points / (ceiling["fma"] * GIGA),
        "sincos": trans * points / (ceiling["trans"] * GIGA),
        "dispatch": fixed,
    }
    return {name: floor / measured for name, floor in floors.items()}


def configuration():
    """Return one line naming what every timing ran on, the commit excepted.

    Returns:
        str: Platform, Python, the CPU threads the blocked step may use, and the
            version of each of TIMED_PACKAGES that is installed.
    """
    from importlib.metadata import packages_distributions, version

    from NLSE.backends.cpu_tuning import available_threads

    dists = packages_distributions()
    installed = [f"{d} {version(d)}" for m in TIMED_PACKAGES for d in dists.get(m, ())]
    return (
        f"{platform.platform()}, Python {platform.python_version()}, "
        f"{available_threads()} CPU threads, " + ", ".join(installed)
    )


_OVERHEAD: dict = {}


def overhead(backend_name, method, splitting):
    """Seconds a step costs before it touches any data.

    Measured as a step on a 64x64 grid, where the arrays are a few tens of
    kilobytes and everything but dispatch has vanished. On a GPU at 512^2 this
    is most of the step, which is why fusing kernels pays there and bandwidth
    tricks do not.
    """
    key = (backend_name, method, splitting)
    if key not in _OVERHEAD:
        _OVERHEAD[key] = time_step(backend_name, 64, method, splitting)[0]
    return _OVERHEAD[key]


def main(argv=None):
    """Print the machine's ceilings and each step against them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="*", type=int, default=[512, 1024, 2048])
    parser.add_argument("--backends", nargs="*")
    parser.add_argument(
        "--cases",
        nargs="*",
        default=["split_step:lie", "split_step:strang", "RK4:lie"],
    )
    parser.add_argument(
        "--probes", action="store_true", help="show each probe, not just the best"
    )
    args = parser.parse_args(argv)

    from NLSE import Method, Splitting
    from NLSE.backends import list_available_backends

    backends = args.backends or list_available_backends()
    itemsize = 8  # complex64
    print(configuration())

    for n in args.sizes:
        working = n * n * itemsize
        print(f"\n=== {n}x{n}   ({working / 1024**2:.0f} MiB per array) ===")

        ceilings = {}
        for device in dict.fromkeys(DEVICE_OF[b] for b in backends):
            got = measure_ceilings(device, verbose=args.probes)
            if got:
                ceilings[device] = got
                print(
                    f"  {device:3s} ceiling: {got['stream']:6.0f} GB/s   "
                    f"{got['fma'] / 1e3:6.2f} TFLOP/s   "
                    f"{got['trans']:6.1f} Gsincos+exp/s"
                )
                if device == "cpu":
                    axpy = cpu_axpy_rate(CEILING_BYTES)
                    print(
                        f"  rk4_axpy {axpy:6.0f} GB/s   "
                        f"{axpy / got['stream']:.0%} of the copy ceiling"
                    )

        print(
            f"\n  {'backend':<7} {'case':<20} {'path':<11} {'B/pt':>5}"
            f" {'measured':>9} {'memory':>7} {'flops':>7} {'sincos':>7}"
            f" {'dispatch':>8}  nearest"
        )
        for backend_name in backends:
            device = DEVICE_OF[backend_name]
            if device not in ceilings:
                print(
                    f"  {backend_name:<7} no {device} ceiling: no probe read all three"
                )
                continue
            ceiling = ceilings[device]
            for case in args.cases:
                method, splitting = case.split(":")
                method, splitting = Method(method), Splitting(splitting)
                try:
                    fixed = overhead(backend_name, method, splitting)
                    got, path = time_step(backend_name, n, method, splitting)
                    cost = step_cost(method, splitting, n, itemsize, path=path)
                except Exception as exc:
                    print(f"  {backend_name:<7} {case:<20} {type(exc).__name__}: {exc}")
                    continue
                shares = ceiling_shares(cost, n * n, ceiling, fixed, got)
                # The largest share, not their sum: a GPU overlaps dispatch
                # with the traffic of the kernel before it, so adding them is
                # not a bound the hardware has to respect.
                nearest = max(shares, key=shares.get)
                print(
                    f"  {backend_name:<7} {case:<20} {path:<11} {cost[0]:5.0f}"
                    f" {got * MS_PER_S:8.3f}m {PERCENT * shares['memory']:6.0f}%"
                    f" {PERCENT * shares['flops']:6.0f}%"
                    f" {PERCENT * shares['sincos']:6.0f}%"
                    f" {PERCENT * shares['dispatch']:7.0f}%  {nearest}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
