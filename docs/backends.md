# Backends

NLSE supports multiple compute backends to run on different hardware. Each backend provides array operations, FFT planning and execution, and numerical kernels.

## Available Backends

| Backend | Name | Library | Hardware | FFT |
|---------|------|---------|----------|-----|
| CPU | `"CPU"` | NumPy + C++ (`libnlse_cpu`) | Any CPU | FFTW 3.3.11 (native) |
| CUPY | `"CUPY"` | CuPy | NVIDIA GPU (CUDA) | cuFFT |
| OpenCL | `"CL"` | PyOpenCL | Any GPU/CPU with OpenCL | VkFFT |
| MLX | `"MLX"` | Apple MLX | Apple Silicon | MLX FFT |

## Backend Selection

### Auto-detection

By default, NLSE picks the best available backend at import time:

1. **CUPY** if CuPy imports (no device is probed)
2. **MLX** if `mlx.core` imports (Apple silicon)
3. **CPU** (always available)

```python
from NLSE import NLSE

# Uses the auto-detected default backend
simu = NLSE(alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3)
print(simu.backend)  # e.g., "CUPY"
```

### Explicit selection

Specify a backend at creation:

```python
# The medium of the example above, as keywords.
medium = {
    "alpha": 20,
    "power": 1.0,
    "window": 8e-3,
    "n2": -1.6e-9,
    "V": None,
    "L": 10e-3,
}
simu = NLSE(**medium, backend="CPU")
simu = NLSE(**medium, backend="CUPY")
simu = NLSE(**medium, backend="CL")
simu = NLSE(**medium, backend="MLX")
```

### Auto-benchmarking

Use `backend="auto"` to benchmark all available backends and select the fastest for your grid size. It times a pair of transforms, not a whole step:

```python
simu = NLSE(**medium, backend="auto")
```

Benchmark results are cached to disk, in `fft_benchmark.json`, so subsequent runs reuse them. It keeps one record per grid size, so alternating grids do not evict each other; a file of an older version is replaced, and a record that timed other backends than the ones installed is measured again. The file goes in `NLSE_CACHE_DIR` if it is set, and otherwise in the platform's cache directory: `~/Library/Caches/NLSE` on macOS, `$XDG_CACHE_HOME/NLSE` (by default `~/.cache/NLSE`) on Linux, `%LOCALAPPDATA%\NLSE\Cache` on Windows.

### Switching at runtime

You can change the backend after creating a solver:

```python
simu.backend = "CL"
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `NLSE_BACKEND` | Force a specific backend (e.g., `"CPU"`, `"CUPY"`, `"CL"`, `"MLX"`) |
| `NLSE_QUIET` | Suppress NLSE's backend, benchmark and tuning messages when set to `1` |
| `NLSE_FORCE_BENCHMARK` | Re-run FFT benchmarks even if cache exists |
| `NLSE_CACHE_DIR` | Directory for the backend benchmark, the CPU and Metal steps' and the CUDA fused-axis passes' tuning, the native CPU kernels' task sizes and FFTW's wisdom, instead of the platform's cache directory |
| `NLSE_CPU_BLOCKING` | Set to `0` to never block the CPU split step, and never measure it |
| `NLSE_FORCE_TUNING` | Set to `1` to measure the CPU blocked step and FFTW's plans, or the Metal step's or the CUDA fused-axis passes' settings, again, once per grid per process, and the native CPU kernels' task sizes at import, whatever the cache holds |
| `NLSE_CPU_THREADS` | Threads of the native CPU kernels, read at import; by default the CPUs the process may run on. Not an integer from 1 to 2³¹ − 1: `ValueError` |

`cpu_blocking.json`, beside `fft_benchmark.json`, is
`{"version": "6", "entries": {key: entry}}`. The key is
`system/machine/cpu/NYxNX/dtype/threads/isa/<FFTW version>`, for example
`Darwin/arm64/Apple-M3-Max/4096x4096/complex64/16/neon/fftw-3.3.11-neon`, where
`cpu` is the processor's name as the system gives it (`sysctl
machdep.cpu.brand_string` on macOS, `model name` in `/proc/cpuinfo` on
Linux), `threads` the size of the native pool the blocked step runs on
(`NLSE_CPU_THREADS`), `isa` the instruction set libnlse_cpu dispatched
(`nlse_cpu_isa`), and the FFTW version names its SIMD flavours. An entry is
`{"rows": int | null, "threads": int | null, "pad_bytes": int | null,
"tile": int | null, "unblocked_ms": float, "blocked_ms": float | null,
"timestamp": ISO 8601}`; null rows, threads, pad and tile mean the usual
step; `tile` is the rows of the field the column pass gathers at a time. The thread count the grid's
2D transforms split over has an entry of its own,
`{"fft_threads": int, "timestamp": ISO 8601}`, under
`system/machine/cpu/NYxNX/dtype/fft-pool-P/<FFTW version>`, `P` being the
size of the native pool (the `NLSE_CPU_THREADS` cap) it was measured on. It
is the fastest of the usual step timed on the pool's threads, 3/4 of them
and, on macOS, the fastest cores'; never more than the pool. A grid without
that entry plans on the pool. Entries older than 30 days,
dated in the future, of another version, or not of that form are measured
again. The best block is timed with its scratch rows padded by 128 B
(`pad_bytes`, else 0) and without, side by side; the padded one must win by
10% to be kept. Then the blocked step must win by 10% to be chosen;
`blocked_ms` is its time. `cpu_blocking.lock` exists while a process
measures and names it (host, process, thread); one older than 7 minutes is
taken over, and the process that made it then leaves it to the new owner. A
process that finds the lock held runs the usual step and looks again every
3 s.

`cpu_kernels.json`, beside it, holds the task size of each streaming native
CPU kernel, measured at the first import on a machine: `{key: {kernel:
elements}}`, the key `system/machine/host/isa/threads`, for example
`Darwin/arm64/my-mac/neon/16`, where `isa` is the one libnlse_cpu runs and
`threads` its pool's (`NLSE_CPU_THREADS`). The kernels are `propagator`,
`square_mod`, `rabi`, `axpy` and `slope`. An entry that does not name each
of them at a size the measurement picks from is measured again, as is the
import's own under `NLSE_FORCE_TUNING=1`.

Example:

```bash
export NLSE_BACKEND=CPU
export NLSE_QUIET=1
python my_simulation.py
```

## Backend Capabilities

| Feature | CPU | CUPY | CL | MLX |
|---------|-----|------|----|-----|
| Single precision | Yes | Yes | Yes | Yes |
| Double precision | Yes | Yes | Device-dependent | No |
| Non-local interactions | Yes | Yes | Yes | Yes |
| Broadcasting | Yes | Yes | Yes | Yes |

Every backend broadcasts, but not in the same way: MLX hands the batched
parameters to its kernels, while CPU, OpenCL and CUPY take one simulation's
values per launch and loop, so their gain is in the transforms rather than
in the kernels. Every backend takes a batch of every solver, the coupled
ones included. A `complex128` field on a backend without double precision
(MLX, an OpenCL device without fp64) is the exception: the solver moves it
to the fastest backend that has double precision, with a warning, raises
`NotImplementedError` if none is installed, and stays there for its later
runs.

## Threads and processes on CPU

The CPU kernels run on libnlse_cpu's own pool of `NLSE_CPU_THREADS` threads.
Python threads may call them at once, each call waiting for its own work, and
a child forked from a process that has run one runs them too.

## Performance Tips

### Grid sizes

Use grid sizes that are powers of 2 (e.g., 256, 512, 1024, 2048) or have low prime factors. FFT performance drops significantly with large prime factors. On CUPY the split step's cuFFT store callbacks make a 2D step 1.36-1.38x faster at 512 to 2048 points and 1.24-1.34x faster at 1280 to 3072 (RTX 3050, complex64; `docs/optimization-log.md`, CUDA). CUPY's fused-axis passes serve only 256, 512, 1024, 2048 and 4096 points per axis; on those a complex64 2D step is a further 1.65-2.23x faster (256² to 4096²).

### The CPU transform

[FFTW 3.3.11](https://www.fftw.org/), built from source into the native
library `libnlse_cpu` with every SIMD flavour of the processor (SSE2, AVX and
AVX2 on x86-64, NEON on arm64), picked at run time, on the library's threads.
A grid's transform is planned with `FFTW_MEASURE` the first time it runs on
a machine: 1 to 37 s, by grid and machine. What FFTW learned, its wisdom, is
kept in `fftw_wisdom/` in the cache directory, and later processes plan from
it in milliseconds, to the same plan and so the same bits. The blocked step
copies each row into a buffer of its thread and transforms it from there back
into the field, which reads the field in order; its row plans are measured
when the step is tuned, five times, and the fastest in the step is kept in a
wisdom file of its own. FFTW replaced `scipy.fft`, which it beats by up to
1.35x on a Ryzen 3 4100 and 1.31x on an M3 Max (`docs/optimization-log.md`,
CPU). Other dtypes, such as `clongdouble`, still go to `scipy.fft`.

### Tuning the CPU step

On CPU, a 2D split step can run in blocks sized to the processor's caches.
Whether that is faster, and at which block size, depends on the processor,
so it is measured: the first run on a grid times the usual step against
blocked ones, five block sizes each on all the threads, on half of them and,
on macOS, on the fastest cores' (12 of 16 on an M3 Max), the best of them
gathering its columns 8 and 16 field rows at a time, the usual step's
transforms on all the native pool's threads, 3/4 of them and the fastest
cores', and keeps
the answer in `cpu_blocking.json` in the cache directory. From an empty
cache, FFTW's planning included, that takes 3.1-5.0 s at 1024² and 34-58 s at
4096² on an M3 Max, 12.2-13.9 s and 176-189 s on a Ryzen 3 4100
(`docs/optimization-log.md`). While one process measures, the others take the
usual step and do not wait.

To measure ahead of time, for example before a batch of runs:

```python
from NLSE.backends import tune_cpu_step

for n in (1024, 2048, 4096):
    print(tune_cpu_step((n, n), "complex64"))
```

Each call returns the entry it keeps: `rows`, `threads`, `pad_bytes` and
`tile` of the blocked step, or `None` where the usual step was faster, the transforms'
`fft_threads`, with both timings; or
`None` while another process is measuring.

- After a hardware or library change, the key changes and the grid is
  measured again. To measure again anyway, call
  `tune_cpu_step(shape, dtype, force=True)` or set `NLSE_FORCE_TUNING=1`.
- To never block or measure, set `NLSE_CPU_BLOCKING=0`.
- To stop runs from measuring, set
  `NLSE.backends.cpu_tuning.TUNE_ON_FIRST_RUN = False` before the first
  run; unmeasured grids then take the usual step until `tune_cpu_step`
  measures them.
- `NLSE_CPU_THREADS` sizes the native pool, which the kernels and the
  blocked step run on.
- `python benchmarks/cpu_blocked_step.py` shows what the tuning gains end
  to end on this machine.

### CUPY

CuPy runs hand-written CUDA kernels (`kernels/cuda_source/kernels.cu`) and cuFFT, applies the propagator and, where it can, the nonlinear step from cuFFT store callbacks, and replays a step from a CUDA graph. A batch whose parameters differ between members, or that shares one potential, is launched one member at a time inside that graph; its transforms stay one batched plan. A local complex64 segment of 1D lines or 2D grids of 256 to 4096 points per axis, under Lie, Strang or Yoshida, with no potential or a real one on the field's grid and alpha, n2 and Isat shared by the batch, runs instead in CUPY's own fused-axis passes (`kernels/cuda_source/fused_axis.cu`, compiled by NVRTC like `kernels.cu`): the field stays transformed along its last axis between steps, so a 2D step reads and writes it twice and a 1D step once, against four times through cuFFT. The points each thread holds are measured once per device, shape, transformed axes and whether the run has a potential, as is, for a batch of lines, whether the passes beat cuFFT at all, and kept in `cuda_tuning.json` (`{"version": "1", "entries": {"<device> <shape> <axes>D[ V] CUDA <runtime>": {"line": int, "column": int | null, "serve": bool, "timestamp": ISO 8601}}}`) and for the rest of the process. The first run on a new length also waits while NVRTC compiles the passes, about 6 s on an RTX 3050, once per CuPy kernel cache. A pass that fails to compile or launch leaves the run to cuFFT, after one warning a process.

### OpenCL

The OpenCL backend uses native C kernels (in `NLSE/kernels/cl_source/kernels.cl`) for maximum performance. These replace PyOpenCL array expressions to avoid implicit kernel launches and temporary buffer allocations. They are built with `-cl-mad-enable` and nothing else: relaxed math
lets the compiler reassociate, and a kernel that reads a potential and its
generated no-V twin are not the same expression to reassociate, so a *zero*
potential changed the result on POCL. DDGPE's noise
(`NLSE/kernels/cl_source/noise.cl`) is a program of its own, built with no
option and `FP_CONTRACT OFF`, so that it draws the bits of every other backend.

### MLX

The MLX backend leverages Apple Silicon's unified memory architecture. It uses lazy evaluation -- computations are deferred and batched for efficiency.

On macOS, a complex64 split-step segment of a line (`NLSE_1d`), a plane or a
volume (`NLSE_3d`) runs on the native Metal step (`libnlse_metal`, VkFFT): Lie,
Strang and Yoshida splittings, with or without loss, a real or complex
potential, a separable or full propagator, a local or non-local response, and
a batch of fields in any batch shape the solver broadcasts, with n2, alpha,
Isat and the potential shared or one per member. Classic RK4
(`method=Method.RK4`) runs there too, on the full dispersion operator, for the same
lines, planes, volumes, potentials, losses, responses and batches. `CNLSE` and
`CNLSE_1d` run there as well, split or RK4, each pair of components as two
members, on full propagators. Runs with a callback step there too, a step a call, each into a fresh MLX buffer,
so a callback may keep the field it is handed. A `DDGPE` run whose only callback is
`DDGPE.laser_excitation` with one-dimensional pump and probe profiles has its drive
added in the native step. Subclasses overriding the split step or RK4 stay on
MLX, as does any segment once the library fails, with one warning. MLX draws
`DDGPE.add_noise` in the backend's own kernel, as every backend does, seeded by `DDGPE.seed`. Every backend cuts a run without a callback into calls of about
0.1 s, and a run with one takes a step a call, so Ctrl-C stops it between two calls. Each grid and batch
size keeps its context while the contexts fit in an eighth of the GPU's
recommended working set; past that the least recent is dropped.
