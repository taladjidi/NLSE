# Backends

NLSE supports multiple compute backends to run on different hardware. Each backend provides array operations, FFT planning and execution, and numerical kernels.

The backends, their libraries and what each supports are tabled in the
[API reference](api/index.md#backends);
[How to choose or force a backend](how-to/choose-a-backend.md) picks one.
This page says how they differ and what they cost.

## Batches and double precision

Every backend runs a batch, but not in the same way: MLX hands the batched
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
meet first. Path is the way the step ran, and bytes per point its compulsory
traffic. A step time is the slope between a run of 2N steps and one of N, N
doubled until the added steps take half the shorter run. Each figure is the
median of 5 runs, after a first one that is discarded.

**Apple M3 Max (40 GPU cores)**, 2026-12-03, commit [63d6378](https://github.com/taladjidi/NLSE/commit/63d6378):
macOS 27.2.1 (arm64), Python 3.13.13, 16 CPU threads; numpy 2.4.6, scipy
1.18.0, pyopencl 2026.1.2, mlx 0.32.0. Ceilings: memory 354–359 GB/s (GPU),
222–245 GB/s (CPU); FP32 FMA 9.44–9.60 TFLOP/s (GPU), 1.51–1.52 TFLOP/s
(CPU); sin+cos+exp 73.5–75.8 G/s (GPU), 6.8–7.0 G/s (CPU).

| Backend | Grid | Path | Bytes/point | Step | Memory | FP32 flops | sin+cos+exp |
|---|---|---|---|---|---|---|---|
| CPU | 1024² | blocked | 48 | 0.699 ms | **30%** | 22% | 22% |
| CPU | 2048² | blocked | 48 | 3.391 ms | **24%** | 20% | 18% |
| CPU | 4096² | blocked | 48 | 13.561 ms | **25%** | 21% | 18% |
| MLX | 1024² | convolution | 72 | 0.131 ms | **162%** | 19% | 11% |
| MLX | 2048² | convolution | 72 | 0.507 ms | **167%** | 21% | 11% |
| MLX | 4096² | convolution | 72 | 3.705 ms | **91%** | 12% | 6% |
| CL | 1024² | separate | 104 | 0.187 ms | **163%** | 13% | 8% |
| CL | 2048² | separate | 104 | 0.984 ms | **124%** | 11% | 6% |
| CL | 4096² | separate | 104 | 6.194 ms | **79%** | 7% | 4% |

**NVIDIA GeForce RTX 3050 + AMD Ryzen 3 4100**, 2026-12-03, commit
[ed35283](https://github.com/taladjidi/NLSE/commit/ed35283): Linux 7.3.6 (Fedora 44, x86_64), Python 3.12.16, CUDA
13.2, driver 620.70.10, 8 CPU threads; numpy 2.5.5, scipy 1.18.1,
cupy-cuda13x 14.2.0, pyopencl 2026.1.5. Ceilings: memory 208 GB/s (GPU),
31–32 GB/s (CPU); FP32 FMA 8.16–8.19 TFLOP/s (GPU), 0.52 TFLOP/s (CPU);
sin+cos+exp 84.9–85.7 G/s (GPU), 1.6 G/s (CPU).

| Backend | Grid | Path | Bytes/point | Step | Memory | FP32 flops | sin+cos+exp |
|---|---|---|---|---|---|---|---|
| CUPY | 1024² | fused | 32 | 0.215 ms | **75%** | 13% | 6% |
| CUPY | 2048² | fused | 32 | 0.958 ms | **67%** | 13% | 5% |
| CUPY | 4096² | fused | 32 | 4.628 ms | **56%** | 12% | 4% |
| CL | 1024² | separate | 104 | 0.599 ms | **88%** | 5% | 2% |
| CL | 2048² | separate | 104 | 3.345 ms | **63%** | 4% | 1% |
| CL | 4096² | separate | 104 | 18.643 ms | **45%** | 3% | 1% |
| CPU | 1024² | blocked | 48 | 3.219 ms | **49%** | 14% | 21% |
| CPU | 2048² | blocked | 48 | 12.604 ms | **51%** | 15% | 21% |
| CPU | 4096² | blocked | 48 | 58.564 ms | **43%** | 14% | 18% |

Strang splitting was timed in the same runs and takes the same time to within
3%: its half steps merge. Three M3 Max rows are further apart, the Lie and
Strang ranges of each overlapping over its five runs: CPU at 1024² (0.764 against 0.699 ms), MLX
at 1024² (0.123 against 0.131 ms) and at 4096² (3.957 against 3.705 ms).

Why. A split step does 220–260 flops per grid point: two FFTs, the propagator
and the nonlinear phase. What it must move depends on how it runs, the Path
column: 104 B per point when each stage is its own pass (about 2.3 flops per
byte), 72 B where the Metal step convolves a lone plane, 48 B for the CPU's
three-pass blocked step and 32 B for CUPY's fused-axis step (7–8 flops per
byte). CUPY off the fused sizes runs from cuFFT store callbacks (64 B), or from
separate kernels (104 B) where the plan holds no callback, and
Metal off a power-of-two y length takes its separable step (96 B); neither is
in these tables. The GPUs can do 26.7 (M3 Max) and 39.3 (RTX 3050) flops per
byte they move, more than any of these paths asks, so memory bandwidth is the
ceiling CUPY, CL and MLX meet first. On the RTX 3050, CUPY is at 75%, 67% and
56% of it at 1024², 2048² and 4096², and CL at 88%, 63% and 45%: the larger
grids move more than the compulsory bytes or wait on something else. On the
M3 Max, MLX and CL read above 100% at 1024² and 2048²: the ceiling is a rate
measured on 128 MiB arrays, and these steps beat it, so bandwidth as the
probe measures it is not what limits them
([optimization log](optimization-log.md#what-the-machine-allows)). At 4096²
they are at 91% and 79%. Going faster there means moving fewer bytes. A step
on a 64² grid takes 26 us (MLX) and 37 us (CL) on the M3 Max, but the host
pays that while the GPU works: MLX costs 0.12 ns a point at 1024² and at
2048² alike, so the larger steps hold no such fixed cost
([optimization log](optimization-log.md#what-the-machine-allows)). Both CPUs take the blocked
step at every size, 4.6–5.4 flops per byte, against a balance of 6.2 (M3 Max)
and 16.5 (Ryzen 3 4100). The M3 Max CPU is far from all three ceilings
(largest 30%, memory bandwidth, at 1024²): the hardware allows that step
three to four times faster, so none of them is what limits it. Since the
table, its pool wakes only the workers a job uses and its blocking was tuned
again: 0.637, 2.741 and 13.381 ms at 1024², 2048² and 4096², 33%, 30% and 25%
of memory bandwidth
([optimization log](optimization-log.md#the-pool-wakes-only-the-workers-a-job-can-use-2026-12-03)).
The Ryzen is
at 43–51% of memory bandwidth, about half of what its memory allows. The
[optimization log](optimization-log.md#what-the-machine-allows) has the
method and its history, the tables of 2026-11-28 and 2026-11-27 included.

Earlier figure, June 2024 (RTX 4090 and Ryzen 7950X, the solver as it was
then): [`examples/benchmarks.py`](https://github.com/taladjidi/NLSE/blob/main/examples/benchmarks.py) against a plain
numpy split step, and the vortex precession of
[`FourierGPE.jl`](https://github.com/AshtonSBradley/FourierGPE.jl/blob/master/examples/2dvortexprecession.jl).
![benchmarks](../img/benchmarks.png)

## Performance Tips

### Grid sizes

Use grid sizes that are powers of 2 (e.g., 256, 512, 1024, 2048) or have low prime factors. FFT performance drops significantly with large prime factors. On CUPY the split step's cuFFT store callbacks make a 2D step 1.36-1.38x faster at 512 to 2048 points and 1.24-1.34x faster at 1280 to 3072 (RTX 3050, complex64; [optimization log](optimization-log.md#cuda-cupy)). CUPY's fused-axis passes serve only 256, 512, 1024, 2048 and 4096 points per axis; on those a complex64 2D step is a further 1.65-2.23x faster (256² to 4096²).

### The CPU transform

[FFTW 3.3.11](https://www.fftw.org/), built from source into the native
library `libnlse_cpu` with every SIMD flavour of the processor (SSE2, AVX and
AVX2 on x86-64, NEON on arm64), picked at run time, on the library's threads.
A grid's transform is planned with `FFTW_MEASURE` the first time it runs on
a machine: 1 to 37 s, by grid and machine. What FFTW learned, its wisdom, is
kept in `fftw_wisdom/` in the cache directory, and later processes plan from
it in milliseconds, to the same plan and so the same bits. The blocked step
stages each row (below), which reads the field in order; its row plans are measured
when the step is tuned, five times, and the fastest in the step is kept in a
wisdom file of its own. FFTW replaced `scipy.fft`, which it beats by up to
1.35x on a Ryzen 3 4100 and 1.31x on an M3 Max
([optimization log](optimization-log.md#cpu-numba--scipyfft)). Other dtypes,
such as `clongdouble`, still go to `scipy.fft`.

:::{figure} img/performance/cpu-staged-row.svg
:alt: A row of the field is copied into its thread's aligned buffer, then FFTW transforms the buffer out of place, writing the result back into that row.

A staged row: copied into a buffer of its thread, then transformed from
there back into the field.
:::

### Tuning the CPU step

On CPU, a 2D split step can run in blocks sized to the processor's caches.

:::{figure} img/performance/cpu-blocked-step.svg
:alt: Above, the unblocked step with each stage its own pass over the whole field: row FFTs, column FFTs, the propagator, inverse column FFTs, inverse row FFTs and the nonlinear step, 16 B a point each but the propagator's 24. Below, the blocked step's three passes, 16 B a point each: the forward FFT of each row of a thread's share; a band of columns gathered into the thread's scratch block, transformed along y there and scattered back; the inverse FFT of a block of rows followed by its nonlinear step.

The unblocked step makes a pass over the whole field for each stage; the
blocked one makes three passes over blocks that stay in cache
([optimization log](optimization-log.md#cpu-numba--scipyfft)), 48 B a point
against 104 ([what the machine allows](optimization-log.md#what-the-machine-allows)).
:::

:::{figure} img/performance/cpu-column-band.svg
:alt: A band of three columns at the field's right edge is gathered, a tile of field rows at a time, into a scratch block whose rows are the band's columns, each padded at its end where the tuner keeps a pad. Each scratch row is transformed along y by a staged plan, multiplied by the y factor and transformed back, then the band is scattered into the field a field row at a time, times the x factor.

The column pass, one band: each column becomes a row of the thread's scratch
block, padded where the tuner keeps a pad, gathered 8 or 16 field rows at a
time, and is transformed there by staged plans.
:::

Whether that is faster, and at which block size, depends on the processor,
so it is measured: the first run on a grid times the usual step against
blocked ones, five block sizes each on all the threads, on half of them and,
on macOS, on the fastest cores' (12 of 16 on an M3 Max), the best of them
gathering its columns 8 and 16 field rows at a time; on x86-64 all of that
twice, writing the columns back past the caches and not, the faster of the
two layouts kept; the usual step's
transforms on all the native pool's threads, 3/4 of them and the fastest
cores', and keeps
the answer in `cpu_blocking.json` in the cache directory. From an empty
cache, FFTW's planning included, that takes 3.1-5.0 s at 1024² and 34-58 s at
4096² on an M3 Max, 12.2-13.9 s and 176-189 s on a Ryzen 3 4100
([optimization log](optimization-log.md#cpu-numba--scipyfft)). While one
process measures, the others take the usual step and do not wait.

[How to tune the CPU step](how-to/tune-the-cpu-step.md) measures ahead of
time, measures again, or turns the tuning off.

### CUPY

CuPy runs hand-written CUDA kernels (`kernels/cuda_source/kernels.cu`) and cuFFT, applies the propagator and, where it can, the nonlinear step from cuFFT store callbacks, and replays a step from a CUDA graph.

:::{figure} img/performance/cufft-store-callbacks.svg
:alt: Above, a step as four separate passes, forward FFT, propagator multiply, inverse FFT and nonlinear step, moving 32, 24, 32 and 16 B a point to and from memory, the propagator a grid. Below, the same step as two transforms, 32 B each: the forward transform's store multiplies by two factor vectors held in cache, the inverse transform's store applies the nonlinear step.

Store callbacks fold the propagator into the forward transform and the
nonlinear step into the inverse: 64 B a point instead of 104
([what the machine allows](optimization-log.md#what-the-machine-allows),
[optimization log](optimization-log.md#cuda-cupy)).
:::

A batch whose parameters differ between members, or that shares one potential, is launched one member at a time inside that graph; its transforms stay one batched plan. A local complex64 segment of 1D lines or 2D grids of 256 to 4096 points per axis, under Lie, Strang or Yoshida, with no potential or a real one on the field's grid and alpha, n2 and Isat shared by the batch, runs instead in CUPY's own fused-axis passes (`kernels/cuda_source/fused_axis.cu`, compiled by NVRTC like `kernels.cu`): the field stays in real space between steps, so a 2D step reads and writes it twice and a 1D step once, against four times through cuFFT. A run opens with a pass of its own only for Strang's and Yoshida's opening half nonlinear step, so a run of one step, as each step is beside a callback, costs a Lie step no extra pass.

:::{figure} img/performance/cupy-fused-axis.svg
:alt: Above, a step through cuFFT as four sweeps of the field, two per transform. Below, the fused-axis step: from the field in real space, col_pass transforms each column along y, multiplies by the propagator's row factor and transforms back; line_pass transforms each line along x, multiplies by the column factor, transforms back and applies the nonlinear step, leaving the field in real space for the next step.

A 2D step in fused-axis passes: one sweep down the columns, one along the
lines ([optimization log](optimization-log.md#cuda-cupy)).
:::

:::{figure} img/performance/cupy-thread-placement.svg
:alt: A line of 16 points coloured by thread: thread j holds points j, j + 4, j + 8 and j + 12 in its registers, so the four threads read four adjacent points at a time. Below, the shared memory the stages exchange through: a real and an imaginary plane of 16 floats, each followed by one float of padding. At right, col_pass: a block of two adjacent columns, thread j·C + c holding points j + m·T of column c.

Slot m of thread j holds point j + m·T of its line
([`fused_axis.cu`](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L54), loaded at
[line 176](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L176) and [line 223](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L223)), T = N/E threads holding
E = 2 to 16 points each ([optimization log](optimization-log.md#cuda-cupy));
col_pass gives a block 4, 2 or 1 columns (`COLUMN_TILES`), the fastest as measured. Drawn with N = 16,
E = 4.
:::

The points each thread holds, and the columns a col_pass block takes, are measured once per device, shape, transformed axes and whether the run has a potential, as is, for a batch of lines, whether the passes beat cuFFT at all, and kept in `cuda_tuning.json` ([Cache files](environment.md#cache-files)) and for the rest of the process. The first run on a new length also waits while NVRTC compiles the passes, about 6 s on an RTX 3050, once per CuPy kernel cache. A pass that fails to compile or launch leaves the run to cuFFT, after one warning a process.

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
members, on full propagators. A lone plane on the separable propagator runs
each linear sub-step as one VkFFT convolution, the transforms and the product
fused, on a full propagator grid per sub-step (128 MiB at 4096 x 4096, counted
in the context's size) filled once per step size: by a run of several steps, or by
the second of a callback's one-step runs on that step, a callback that changes the
step at every run keeping the separable step. A grid whose y length
is not a power of two keeps it too, or whose x length has a prime factor above 13,
as does one whose y axis VkFFT splits at the grid's tuned
`coalescedMemory` (4096 x 4096 convolves at 8 B, the fastest there, and not above). Runs with a callback step there too, a step a call, each into a fresh MLX buffer,
so a callback may keep the field it is handed. A `DDGPE` run whose only callback is
`DDGPE.laser_excitation` with one-dimensional pump and probe profiles has its
drive's half kicks between steps added in the native step, and its first step's
opening half on MLX. Subclasses overriding the split step or RK4 stay on
MLX, as does any segment once the library fails, with one warning. MLX draws
`DDGPE.add_noise` in the backend's own kernel, as every backend does, seeded by `DDGPE.seed`. Every backend cuts a run without a callback into calls of about
0.1 s, and a run with one takes a step a call, so Ctrl-C stops it between two calls. Each grid and batch
size keeps its context while the contexts fit in an eighth of the GPU's
recommended working set; past that the least recent is dropped.
