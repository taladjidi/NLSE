# Performance

What a split step costs on the machines it was timed on, and why.
[Backends](backends.md) says how each backend runs; the
[optimization log](optimization-log.md) keeps every measurement with its date,
these ones included.

## How a step is timed

[`benchmarks/roofline.py`](https://github.com/taladjidi/NLSE/blob/main/benchmarks/roofline.py)
times one step (complex64, no potential) at each grid, and measures three
ceilings on the same machine: memory bandwidth, FP32 fused multiply-add and
sin+cos+exp. A step time is the slope between a run of 2N steps and one of N,
N doubled until the added steps take half the shorter run, each run the
fastest of three. A share is the time the hardware would need for the step's
compulsory traffic or work at that ceiling, over the time the step took: 100%
is running at the ceiling, and a step far below all three is limited by none
of them. The bytes charged are those of the step's path
([below](#what-a-step-moves)). `dispatch` is the time of a step on a 64² grid
over the step's.

## NVIDIA GeForce RTX 3050 + AMD Ryzen 3 4100

2026-12-08, commit [3f8a5db](https://github.com/taladjidi/NLSE/commit/3f8a5db),
one run of `roofline.py` at 1024², 2048² and 4096²: no median and no range.
Linux 7.3.7 (Fedora 44, x86_64), Python 3.12.16, driver 620.70.10, 8 CPU
threads; numpy 2.5.5, scipy 1.18.1, cupy-cuda13x 14.2.0, pyopencl 2026.1.5.
Ceilings, the same at every grid: memory 208 GB/s (GPU), 31 GB/s (CPU); FP32
FMA 8.19 TFLOP/s (GPU), 0.52 TFLOP/s (CPU); sin+cos+exp 85.7 G/s (GPU),
1.6 G/s (CPU). Shares are Lie's. CL's rows are one run of 2026-12-22, on its
fused-axis passes (memory 208 GB/s, FP32 FMA 8.16 TFLOP/s, sin+cos+exp
85.1 G/s); its RK4 is of 2026-12-08.

| backend | grid | path | B/pt | Lie | Strang | memory | flops | sin+cos+exp | dispatch |
|---|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | fused | 40 | 0.260 ms | 0.259 ms | 78% | 11% | 5% | 5% |
| CUPY | 2048² | fused | 40 | 1.065 ms | 1.058 ms | 76% | 12% | 5% | 1% |
| CUPY | 4096² | fused | 40 | 5.492 ms | 5.587 ms | 59% | 10% | 4% | 0% |
| CL | 1024² | fused | 40 | 0.260 ms | 0.260 ms | 78% | 11% | 5% | 26% |
| CL | 2048² | fused | 40 | 1.039 ms | 1.039 ms | 78% | 12% | 5% | 6% |
| CL | 4096² | fused | 40 | 5.351 ms | 5.363 ms | 60% | 10% | 4% | 1% |
| CPU | 1024² | blocked | 56 | 4.005 ms | 4.039 ms | 48% | 11% | 17% | 1% |
| CPU | 2048² | blocked | 56 | 16.059 ms | 16.087 ms | 47% | 12% | 17% | 0% |
| CPU | 4096² | blocked | 56 | 66.830 ms | 73.523 ms | 46% | 13% | 16% | 0% |

Strang is within 2% of Lie but on the CPU at 4096², 1.10 of it in this one
run. Classic RK4 (`method=Method.RK4`), in the same run, separate passes,
624 B a point:

| backend | 1024² | 2048² | 4096² | memory |
|---|---|---|---|---|
| CUPY | 2.450 ms | 9.941 ms | 49.192 ms | 129%, 127%, 102% |
| CL | 2.904 ms | 15.441 ms | 82.681 ms | 108%, 82%, 61% |
| CPU | 39.867 ms | 170.240 ms | 734.366 ms | 53%, 50%, 46% |

## Apple M3 Max (40 GPU cores)

2026-12-04, commit [3700df4](https://github.com/taladjidi/NLSE/commit/3700df4),
median of 5 runs after a discarded first, each started with the load average
under 3; 16 CPU threads, pyopencl 2026.1.2, mlx 0.32.0 ([optimization
log](optimization-log.md#what-the-machine-allows)). Not run again since, but for
CL: the fused-axis passes of 2026-12-22, median of 5 interleaved rounds under a
load of 14 to 19, its memory share against the ceilings of 2026-12-04, the
others from one roofline run of 2026-12-22. Ceilings: memory 353–403 GB/s (GPU),
231–246 GB/s (CPU); FP32 FMA 8.55–9.54 TFLOP/s (GPU), 1.43–1.52 TFLOP/s (CPU);
sin+cos+exp 73.9–77.0 G/s (GPU), 6.1–7.0 G/s (CPU).

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch |
|---|---|---|---|---|---|---|---|---|---|
| MLX | 1024² | convolution | 80 | 0.148 ms | 0.131–0.185 | 159% | 16% | 9% | 22% |
| MLX | 2048² | convolution | 80 | 0.786 ms | 0.716–0.857 | 106% | 14% | 7% | 3% |
| MLX | 4096² | convolution | 80 | 4.230 ms | 3.754–4.389 | 79% | 11% | 5% | 1% |
| CL | 1024² | fused | 40 | 0.141 ms | 0.141–0.142 | 83% | 17% | 9% | 24% |
| CL | 2048² | fused | 40 | 0.593 ms | 0.589–0.594 | 80% | 18% | 9% | 6% |
| CL | 4096² | fused | 40 | 2.832 ms | 2.830–2.833 | 67% | 16% | 7% | 1% |
| CPU | 1024² | blocked | 56 | 0.687 ms | 0.616–0.740 | 36% | 22% | 22% | 6% |
| CPU | 2048² | blocked | 56 | 3.315 ms | 3.252–3.983 | 29% | 20% | 18% | 1% |
| CPU | 4096² | blocked | 56 | 14.801 ms | 14.160–16.331 | 28% | 21% | 18% | 0% |

Strang's medians are within 4% of Lie's, except MLX at 1024² (0.129 against
0.148 ms) and 2048² (0.751 against 0.786 ms); the ranges overlap.

## NLSE_radial

2026-12-12,
[`benchmarks/radial_step.py`](https://github.com/taladjidi/NLSE/blob/main/benchmarks/radial_step.py),
two rows of 2048 nodes, Lie, 4000 steps of 50 µm a run; ms a step, min /
median of 5 runs, at 98eb4454, each machine shared with other jobs (load
average 5 to 10 on the M3 Max, 3 to 7 on the Ryzen); where a row was timed
twice, the run of the lower median. The M3 Max's CPU runs 16 threads, the
Ryzen 3 4100's 8. The MLX row is the native radial step, 2026-12-18, the
lowest median of 3 rounds interleaved with dc9ece3d (0.120 / 0.121 there).

| backend | M3 Max | Ryzen 3 4100 + RTX 3050 |
|---|---|---|
| CPU, complex128 | 0.291 / 0.299 | 1.301 / 1.328 |
| CPU, complex64 | 0.251 / 0.259 | 0.853 / 0.859 |
| MLX | 0.068 / 0.069 | |
| CUPY | | 0.229 / 0.230 |
| CL | 0.155 / 0.157 | 0.224 / 0.226 |

The bars these were held to, the CPU product's tiles and the hand kernel
against each vendor's product: [optimization log](optimization-log.md#nlse_radial).

## What a step moves

A split step does 220, 240 and 260 flops a point at 1024², 2048² and 4096²:
two FFTs, the propagator and the nonlinear phase. What it must move depends on
its path, complex64, the increment's read included (`step_cost` in
`benchmarks/roofline.py`):

| path | where | B a point | flops a byte |
|---|---|---|---|
| separate | each stage its own pass: CL on VkFFT, and any backend off the paths below | 112 | 1.96–2.32 |
| native | the Metal step | 104 | 2.12–2.50 |
| convolution | the Metal step convolving a lone plane | 80 | 2.75–3.25 |
| accumulated | CUPY's cuFFT step without callbacks | 128 | 1.72–2.03 |
| callbacks | CUPY's cuFFT step with store callbacks | 72 | 3.06–3.61 |
| fused | CUPY's and CL's fused-axis passes, two a step | 40 | 5.50–6.50 |
| one-axis | their passes of one axis each, n + 1 for n steps between callbacks | 16 | 13.75–16.25 |
| in place | the Metal step's two passes, planes of powers of two | 32 | 6.88–8.13 |
| blocked | the CPU's three-pass blocked step | 56 | 3.93–4.64 |
| mixed | the CPU's step in the mixed domain, powers of two from 64 | 32 | 6.88–8.13 |

Classic RK4 is charged its separate passes, 624 B and 872 to 1032 flops a
point; in the CPU's mixed domain it moves 232 B, in CUPY's and CL's passes of one
axis each 176 B.

## Why

The GPUs can do 39 (RTX 3050: 8.19 TFLOP/s over 208 GB/s) and 21–27 (M3 Max:
8.55–9.54 TFLOP/s over 353–403 GB/s) flops a byte they move, more than any of
these paths asks, so memory bandwidth is the ceiling CUPY, CL and MLX meet
first. On the RTX 3050, CUPY is at 78%, 76% and 59% of it at 1024², 2048² and
4096², and CL at 78%, 78% and 60%: at 4096² they move more than the
compulsory bytes or wait on something else. On the M3 Max, MLX reads above
100% at 1024² and 2048²: the ceiling is a rate measured on 128 MiB arrays, and
these steps beat it, so bandwidth as the probe measures it is not what limits
them. At 4096² it is at 79%, and CL is at 83%, 80% and 67%. Going faster there
means moving fewer bytes. A 64² step took 25.7 us (MLX) and 37.2 us (CL) on
the M3 Max on 2026-12-03
([optimization log](optimization-log.md#what-the-machine-allows)): a floor the
host pays while the GPU works, not a cost inside the larger steps.

The CPU rows of both machines predate the mixed-domain step, which grids of
powers of two, 64 or more a side, take since 2026-12-21 ([optimization
log](optimization-log.md#the-cpu-split-step-held-in-the-mixed-domain-2026-12-21)
has its times). The CUPY, CL and MLX rows predate two newer steps, taken where
faster: a pass an axis on CUPY and CL
([times](optimization-log.md#a-pass-an-axis-and-no-potential-to-test-for-2026-12-22))
and two passes in place on Metal
([times](optimization-log.md#a-split-step-in-two-fused-passes-on-metal-2026-12-22)).
In those rows both CPUs take the blocked step at every size, 3.9–4.6 flops a
byte, against a balance of 5.8–6.6 (M3 Max: 1.43–1.52 TFLOP/s over 231–246 GB/s)
and 17 (Ryzen 3 4100: 0.52 TFLOP/s over 31 GB/s). The M3 Max CPU is far from all
three ceilings (largest 36%, memory bandwidth, at 1024²): the hardware allows
that step about three times faster, so none of them is what limits it. The Ryzen
is at 46–48% of memory bandwidth, about half of what its memory allows.

## CUPY callbacks and fused passes

RTX 3050, complex64, Lie, median of 7 rounds, 2026-12-04
([optimization log](optimization-log.md#the-complex64-linear-step-adds-its-change-on-cuda-2026-12-04)):

| step | 1024² | 2048² | 4096² |
|---|---|---|---|
| cuFFT, no callbacks | 0.694 ms | 2.772 ms | 13.20 ms |
| cuFFT + store callbacks | 0.444 ms | 1.728 ms | 9.460 ms |
| fused-axis passes | 0.266 ms | 1.087 ms | 5.519 ms |

The callbacks make the step 1.56, 1.60 and 1.40 times faster, and the fused
passes a further 1.67, 1.59 and 1.71 times.

## One-time costs

- FFTW plans a grid with `FFTW_MEASURE` the first time it runs on a machine:
  1 to 37 s, by grid and machine (2026-11-28,
  [optimization log](optimization-log.md#cpu-native-kernels-and-fftw)).
- The first CPU run on a grid, from an empty cache, FFTW's planning included,
  took 5.0, 15.1 and 57.9 s at complex64 1024², 2048² and 4096² on an M3 Max
  (3.1, 10.5 and 33.6 s at complex128), and 12.2, 35.9 and 175.9 s on a Ryzen
  3 4100 (13.9, 48.1 and 188.5 s), measured 2026-11-29
  ([optimization log](optimization-log.md#cpu-native-kernels-and-fftw)). On
  2026-12-03 the M3 Max read 7.3, 17.8 and 58.2 s, dtype not recorded
  ([optimization log](optimization-log.md#the-tuner-caches-nothing-another-process-disturbed-2026-12-03)).
- The first CUPY run on a new length waits while NVRTC compiles the fused-axis
  passes, once per CuPy kernel cache. On an RTX 3050 at 2a22d0b (2026-12-09), the
  first 4 steps of a fresh process took 19.8 s at complex64 1024² and 20.6 s at
  2048² with that cache empty (3 processes each, 19.75-19.83 and 20.55-20.61 s),
  against 0.35-0.36 and 0.67-0.95 s with it filled (2 each); with the tuning cache
  empty too, the first run on the machine, 52.2 and 53.7 s (1 each).
- The first CL run on a grid measures the fused-axis passes against VkFFT's
  step: 9 to 20 s on the RTX 3050 with the driver's build cache empty, 1 to 7 s
  on the M3 Max (2026-12-22,
  [optimization log](optimization-log.md#fused-axis-passes-on-opencl-2026-12-22)).

## FFTW against scipy.fft

`fft2` and `ifft2` in place, min of 7 rounds, on every usable thread,
complex64 and complex128 at 1024² to 4096²: scipy takes 0.99 to 1.35 times
FFTW's time on a Ryzen 3 4100 and 1.06 to 1.31 times on an M3 Max, 2026-11-28
([optimization log](optimization-log.md#cpu-native-kernels-and-fftw)).

## Earlier figure

June 2024 (RTX 4090 and Ryzen 7950X, the solver as it was then):
[`examples/benchmarks.py`](https://github.com/taladjidi/NLSE/blob/main/examples/benchmarks.py)
against a plain numpy split step, and the vortex precession of
[`FourierGPE.jl`](https://github.com/AshtonSBradley/FourierGPE.jl/blob/master/examples/2dvortexprecession.jl).
![benchmarks](../img/benchmarks.png)
