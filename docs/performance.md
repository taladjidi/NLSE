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
([below](#what-a-step-moves)), so a share says how well that path uses the
machine, not how fast a step can get: a path that moves fewer bytes can be
faster at a lower share. `dispatch` is the time of a step on a 64² grid
over the step's.

## NVIDIA GeForce RTX 3050 + AMD Ryzen 3 4100

2026-12-22, commit [0e7458f6](https://github.com/taladjidi/NLSE/commit/0e7458f6),
median of 3 runs of `roofline.py` after a discarded first, load average 1 to 4.
Linux 7.3.9 (Fedora 45, x86_64), Python 3.13.13, driver 620.70.10, 8 CPU
threads; numpy 2.4.6, scipy 1.18.0, cupy-cuda13x 14.2.0, pyopencl 2026.1.2.
Ceilings: memory 208 GB/s (GPU), 31–32 GB/s (CPU); FP32 FMA 8.16–8.20 TFLOP/s
(GPU), 0.52 TFLOP/s (CPU); sin+cos+exp 85.4–85.7 G/s (GPU), 1.6 G/s (CPU). Shares
are Lie's.

| backend | grid | path | B/pt | Lie | range | Strang | memory | flops | sin+cos+exp | dispatch |
|---|---|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | one-axis | 16 | 0.158 ms | 0.158–0.158 | 0.149 ms | 51% | 18% | 8% | 8% |
| CUPY | 2048² | one-axis | 16 | 0.656 ms | 0.656–0.658 | 0.659 ms | 49% | 19% | 7% | 2% |
| CUPY | 4096² | one-axis | 16 | 3.688 ms | 3.293–12.087 | 3.714 ms | 35% | 14% | 5% | 0% |
| CL | 1024² | one-axis | 16 | 0.146 ms | 0.146–0.146 | 0.146 ms | 55% | 19% | 8% | 49% |
| CL | 2048² | one-axis | 16 | 0.709 ms | 0.707–0.709 | 0.707 ms | 46% | 17% | 7% | 10% |
| CL | 4096² | one-axis | 16 | 3.769 ms | 3.765–3.801 | 3.768 ms | 34% | 14% | 5% | 2% |
| CPU | 1024² | mixed | 32 | 1.711 ms | 1.689–1.711 | 1.683 ms | 62% | 26% | 39% | 1% |
| CPU | 2048² | mixed | 32 | 8.345 ms | 8.307–8.644 | 8.333 ms | 51% | 23% | 32% | 0% |
| CPU | 4096² | mixed | 32 | 35.877 ms | 35.655–36.172 | 36.000 ms | 47% | 23% | 30% | 0% |

Classic RK4 (`method=Method.RK4`) in the same runs, but CUPY's: measured the same
way at commit [dcaefe2d](https://github.com/taladjidi/NLSE/commit/dcaefe2d),
from 37.2 to 42.5 ms at 4096²:

| backend | path | B/pt | 1024² | 2048² | 4096² | memory |
|---|---|---|---|---|---|---|
| CUPY | one-axis | 176 | 1.274 ms | 6.421 ms | 41.561 ms | 70%, 55%, 34% |
| CL | one-axis | 176 | 1.320 ms | 6.511 ms | 40.512 ms | 67%, 55%, 35% |
| CPU | mixed | 232 | 11.250 ms | 47.092 ms | 272.096 ms | 69%, 66%, 45% |

## Apple M3 Max (40 GPU cores)

2026-12-22, commit [0df1ca1e](https://github.com/taladjidi/NLSE/commit/0df1ca1e),
median of 5 runs of `roofline.py` after a discarded first, load average 7 to 16;
16 CPU threads, pyopencl 2026.1.2, mlx 0.32.0. Ceilings: memory 349–356 GB/s
(GPU), 191–198 GB/s (CPU); FP32 FMA 9.54–9.63 TFLOP/s (GPU), 1.33–1.52 TFLOP/s
(CPU); sin+cos+exp 75.4–76.7 G/s (GPU), 7.2–7.8 G/s (CPU). Shares are Lie's.

| backend | grid | path | B/pt | Lie | range | Strang | memory | flops | sin+cos+exp | dispatch |
|---|---|---|---|---|---|---|---|---|---|---|
| MLX | 1024² | in place | 32 | 0.112 ms | 0.110–0.120 | 0.110 ms | 85% | 21% | 12% | 12% |
| MLX | 2048² | in place | 32 | 0.385 ms | 0.349–0.393 | 0.391 ms | 99% | 27% | 14% | 4% |
| MLX | 4096² | in place | 32 | 2.157 ms | 2.137–2.169 | 2.184 ms | 71% | 21% | 10% | 1% |
| CL | 1024² | one-axis | 16 | 0.100 ms | 0.098–0.107 | 0.101 ms | 48% | 24% | 14% | 43% |
| CL | 2048² | one-axis | 16 | 0.396 ms | 0.389–0.421 | 0.396 ms | 48% | 27% | 14% | 11% |
| CL | 4096² | one-axis | 16 | 2.226 ms | 2.193–2.319 | 2.230 ms | 34% | 20% | 10% | 2% |
| CPU | 1024² | mixed | 32 | 0.558 ms | 0.545–0.573 | 0.554 ms | 31% | 27% | 26% | 1% |
| CPU | 2048² | mixed | 32 | 2.134 ms | 2.051–2.223 | 2.135 ms | 32% | 32% | 27% | 0% |
| CPU | 4096² | mixed | 32 | 9.404 ms | 9.155–9.831 | 9.417 ms | 29% | 31% | 24% | 0% |

Classic RK4 in the same runs, but MLX's: measured the same way later that day at
commit [21ee243c](https://github.com/taladjidi/NLSE/commit/21ee243c), its 1024²
step from 0.85 to 0.99 ms between runs:

| backend | path | B/pt | 1024² | 2048² | 4096² | memory |
|---|---|---|---|---|---|---|
| MLX | separate, then one-axis | 624, 176, 176 | 0.954 ms | 4.138 ms | 19.986 ms | 193%, 51%, 43% |
| CL | one-axis | 176 | 0.597 ms | 3.276 ms | 16.657 ms | 88%, 64%, 50% |
| CPU | mixed | 232 | 2.509 ms | 11.918 ms | 53.747 ms | 50%, 42%, 37% |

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
| one-axis | their passes of one axis each, n + 1 for n steps between callbacks; the Metal step's RK4 from 2048² | 16 | 13.75–16.25 |
| in place | the Metal step's two passes, planes of powers of two | 32 | 6.88–8.13 |
| blocked | the CPU's three-pass blocked step | 56 | 3.93–4.64 |
| mixed | the CPU's step in the mixed domain, powers of two from 64 | 32 | 6.88–8.13 |

Classic RK4 is charged its separate passes, 624 B and 872 to 1032 flops a
point; in the CPU's mixed domain it moves 232 B, in passes of one axis each, on
CUPY, CL and the Metal step, 176 B.

## Why

The GPUs can do 39 (RTX 3050: 8.16–8.20 TFLOP/s over 208 GB/s) and 27–28 (M3
Max: 9.54–9.63 TFLOP/s over 349–356 GB/s) flops a byte they move, more than any
of these paths asks, so memory bandwidth is the ceiling CUPY, CL and MLX meet
first. On the RTX 3050 a Lie step is at 51%, 49% and 35% of it on CUPY and 55%,
46% and 34% on CL (1024², 2048², 4096²): at that ceiling the 16 B a point of its
passes would take two to three times less. On the M3 Max, MLX is at 85%, 99% and
71%, and CL, which moves half the bytes in about the same time, at 48%, 48% and
34%: MLX's share is its path's and no floor, and what holds CL has not been
found. MLX's RK4 reads above 100% at 1024²: it is charged the 624 B of separate
passes, more than its kernels can have moved. A 64² step took 25.7 us
(MLX) and 37.2 us (CL) on the M3 Max on 2026-12-03 ([optimization
log](optimization-log.md#what-the-machine-allows)): a floor the host pays while
the GPU works, not a cost inside the larger steps.

The CPUs take the mixed-domain step at these sizes, 6.9–8.1 flops a byte,
against a balance of 6.7–8.0 (M3 Max: 1.33–1.52 TFLOP/s over 191–198 GB/s) and
16–17 (Ryzen 3 4100: 0.52 TFLOP/s over 31–32 GB/s). The M3 Max CPU is far from
all three ceilings (largest 32%, memory bandwidth, at 2048²): the hardware
allows that step about three times faster, so none of them is what limits it.
The Ryzen is at 62%, 51% and 47% of its memory bandwidth, the nearest of its
three.

## CUPY callbacks and fused passes

RTX 3050, complex64, Lie, median of 7 rounds, 2026-12-04
([optimization log](optimization-log.md#the-complex64-linear-step-adds-its-change-on-cuda-2026-12-04)),
and the passes of one axis each on 2026-12-22
([optimization log](optimization-log.md#a-pass-an-axis-and-no-potential-to-test-for-2026-12-22)):

| step | 1024² | 2048² | 4096² |
|---|---|---|---|
| cuFFT, no callbacks | 0.694 ms | 2.772 ms | 13.20 ms |
| cuFFT + store callbacks | 0.444 ms | 1.728 ms | 9.460 ms |
| fused-axis passes, two a step | 0.266 ms | 1.087 ms | 5.519 ms |
| one axis a pass | 0.169 ms | 0.737 ms | 3.546 ms |

The callbacks make the step 1.56, 1.60 and 1.40 times faster, the fused passes a
further 1.67, 1.59 and 1.71 times, and one axis a pass 1.57, 1.47 and 1.56 times
more.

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
