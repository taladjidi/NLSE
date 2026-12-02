# Backends

NLSE supports multiple compute backends to run on different hardware. Each backend provides array operations, FFT planning and execution, and numerical kernels.

## Available Backends

| Backend | Name | Library | Hardware | FFT |
|---------|------|---------|----------|-----|
| CPU | `"CPU"` | NumPy + C++ (`libnlse_cpu`) | Any CPU | FFTW 3.3.11 (native) |
| CUPY | `"CUPY"` | CuPy | NVIDIA GPU (CUDA) | cuFFT |
| OpenCL | `"CL"` | PyOpenCL | Any GPU/CPU with OpenCL | VkFFT |
| MLX | `"MLX"` | Apple MLX | Apple Silicon | VkFFT in the native Metal step, MLX FFT elsewhere |

## Environment Variables

The variables, and the cache files the backends keep, are listed in
[Environment variables and cache files](environment.md).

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

## Measured speed

One split step (complex64, no potential, Lie splitting), timed by
[`benchmarks/roofline.py`](https://github.com/taladjidi/NLSE/blob/main/benchmarks/roofline.py) at the usual grid sizes
against ceilings the same script measures on the same machine. A percentage is
the time the hardware would need for the step's compulsory traffic or work at
that ceiling, over the time the step took: 100% is running at the ceiling, and
a step far below it on all three is limited by none of them. Bold marks the
largest share of a row (and any within 15% of it): the ceiling the step would
meet first. Bytes per point is the compulsory traffic of the path the step
took. Each figure is the median of 5 runs, after a first one that is
discarded.

**Apple M3 Max (40 GPU cores)**, 2026-11-28, commit [9b685c3](https://github.com/taladjidi/NLSE/commit/9b685c3):
macOS 27.2.1 (arm64), Python 3.13.18, 16 CPU threads; numpy 2.4.6, scipy
1.18.0, numba 0.66.0, pyopencl 2026.1.2, mlx 0.32.0. Ceilings: memory 351–366
GB/s (GPU), 243–247 GB/s (CPU); FP32 FMA 9.48–9.63 TFLOP/s (GPU), 0.62–0.63
TFLOP/s (CPU); sin+cos+exp 74.2–77.7 G/s (GPU), 3.0–3.3 G/s (CPU).

| Backend | Grid | Bytes/point | Step | Memory | FP32 flops | sin+cos+exp |
|---|---|---|---|---|---|---|
| CPU | 1024² | 104 | 1.714 ms | **26%** | 21% | 19% |
| CPU | 2048² | 104 | 5.774 ms | **31%** | **28%** | 23% |
| CPU | 4096² | 48 | 22.034 ms | 15% | **32%** | 24% |
| MLX | 1024² | 104 | 0.301 ms | **99%** | 8% | 5% |
| MLX | 2048² | 104 | 1.821 ms | **67%** | 6% | 3% |
| MLX | 4096² | 104 | 7.049 ms | **69%** | 6% | 3% |

**NVIDIA GeForce RTX 3050 + AMD Ryzen 3 4100**, 2026-11-27, commit
[67d5b6e](https://github.com/taladjidi/NLSE/commit/67d5b6e): Linux 7.3.4 (Fedora 44, x86_64), Python 3.12.16, CUDA
13.2, driver 620.70.06, 8 CPU threads; numpy 2.5.5, scipy 1.18.1, numba
0.68.1, cupy-cuda13x 14.2.0, pyopencl 2026.1.5. Ceilings: memory 208 GB/s
(GPU), 32 GB/s (CPU); FP32 FMA 8.12–8.22 TFLOP/s (GPU), 0.46 TFLOP/s (CPU);
sin+cos+exp 84.7–86.0 G/s (GPU), 0.7–1.0 G/s (CPU).

| Backend | Grid | Bytes/point | Step | Memory | FP32 flops | sin+cos+exp |
|---|---|---|---|---|---|---|
| CUPY | 1024² | 64 | 0.390 ms | **83%** | 7% | 3% |
| CUPY | 2048² | 64 | 1.598 ms | **81%** | 8% | 3% |
| CUPY | 4096² | 64 | 8.832 ms | **59%** | 6% | 2% |
| CL | 1024² | 104 | 0.601 ms | **87%** | 5% | 2% |
| CL | 2048² | 104 | 3.337 ms | **63%** | 4% | 1% |
| CL | 4096² | 104 | 18.736 ms | **45%** | 3% | 1% |
| CPU | 1024² | 48 | 8.087 ms | **20%** | 6% | **17%** |
| CPU | 2048² | 48 | 30.967 ms | **21%** | 7% | 17% |
| CPU | 4096² | 48 | 139.606 ms | **18%** | 7% | 15% |

Strang splitting was timed in the same runs and takes the same time to within
6%: its half steps merge.

Why. A split step does 220–260 flops per grid point: two FFTs, the propagator
and the nonlinear phase. What it must move depends on how it runs:
104 B per point when each stage is its own pass, about 2.3 flops per byte.
The GPUs can do 26.6 (M3 Max) and 39.1 (RTX 3050) flops per byte they move,
far more than the step asks, so memory bandwidth is the ceiling CUPY, CL and
MLX meet first. CuPy moves
only 64 B per point: cuFFT store callbacks carry the propagator in the forward
transform and the nonlinear step in the inverse one. Only one row is at its
ceiling: MLX at 1024² (99% of bandwidth); CL reaches 87% at that size on the
RTX 3050. Going faster there means moving fewer bytes, or launching less,
since the fixed cost
of a step (the time of one on a 64² grid) is 18% of the CL step at that size,
and between 24% and 47%
of the MLX step over the five runs (median 27%). CuPy reaches 83%, 81% and 59%
of bandwidth at 1024², 2048² and 4096², CL 63% and 45% at 2048² and 4096²,
MLX 67% and 69%: they move more than the compulsory bytes or wait on
something else. The M3 Max
CPU's tuning picks its step per grid: the three-pass blocked step (48 B per
point, about 5 flops per byte) at 4096², the plain one (104 B, about 2.3) at
1024² and 2048², against a balance of 2.6 flops per byte. It is far from all
three ceilings (largest 32%, FP32 flops, at 4096²): the hardware allows that
step about three times faster, so none of them is what limits it. The Ryzen
3 4100 CPU
takes its three-pass blocked step at every size, 48 B per point, 4.6–5.4
flops per byte, against a balance of 14.4, and is further still from them
(largest 21%, memory bandwidth). The
[optimization log](optimization-log.md#what-the-machine-allows) has the
method and its history.

Earlier figure, June 2024 (RTX 4090 and Ryzen 7950X, the solver as it was
then): [`examples/benchmarks.py`](https://github.com/taladjidi/NLSE/blob/main/examples/benchmarks.py) against a plain
numpy split step, and the vortex precession of
[`FourierGPE.jl`](https://github.com/AshtonSBradley/FourierGPE.jl/blob/master/examples/2dvortexprecession.jl).
![benchmarks](../img/benchmarks.png)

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
