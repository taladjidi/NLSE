# Optimization log

What has been tried on each backend, what was kept, what was rejected, and the
numbers behind each verdict. The point of writing the rejections down is that
they can be challenged: every entry says what would make it worth re-testing.

An entry is **deployed** (in the tree when the entry was written; entries
naming numba or pyFFTW describe code removed since), **rejected** (measured,
does not pay), or **open** (measured as promising, not yet built). An entry
measured with a one-off script says that the script was not kept, and its text
says what was measured; the scripts that were kept are in `benchmarks/`.

All timings are an Apple M3 Max (16 CPU threads, 40 GPU cores, rated 400 GB/s)
unless stated. Numbers from another machine are worth little here — arm64 and
x86 disagree about several of these, and the entries say where. The latest
step times of each machine are in [Performance](performance.md).

| section | subject | backend | dates |
|---|---|---|---|
| [How to measure](#how-to-measure) | tools, noise, protocol | all | 2026-11-29 |
| [What the machine allows](#what-the-machine-allows) | roofline, bytes per point | all | 2026-07-31 to 2026-12-08 |
| [Against upstream](#against-upstream) | this fork against the published package | CPU, CL, CUPY | 2026-02-12 to 2026-12-04 |
| [Where the time goes](#where-the-time-goes) | per-kernel and per-byte accounting | CUDA, Metal | 2026-12-04 |
| [Doing less work](#doing-less-work) | step size | all | 2026-11-28 to 2026-12-08 |
| [Solving the lossy real-space step](#solving-the-lossy-real-space-step) | the lossy step in closed form, one component and two | all | 2026-08-01 to 2026-12-22 |
| [Cross-cutting](#cross-cutting) | DDGPE noise, NonlocalChi, batched rates | all | 2026-07-31 to 2026-12-08 |
| [CPU (native kernels and FFTW)](#cpu-native-kernels-and-fftw) | native CPU kernels, FFTW, tuning; numba and scipy.fft before them | CPU | 2026-07-31 to 2026-12-04 |
| [OpenCL (PyOpenCL + VkFFT)](#opencl-pyopencl--vkfft) | CL kernels, VkFFT, fused-axis passes | OpenCL | 2026-11-28 to 2026-12-22 |
| [MLX (Metal)](#mlx-metal) | MLX and the native Metal step | MLX | 2026-07-31 to 2026-12-04 |
| [CUDA (CuPy)](#cuda-cupy) | cuFFT callbacks, fused-axis passes | CUPY | 2026-08-01 to 2026-12-22 |
| [NLSE_radial](#nlse_radial) | the radial solver's Hankel product and step | all | 2026-12-12 to 2026-12-18 |
| [Open](#open) | what is measured and not built | all | 2026-12-04 to 2026-12-18 |

## How to measure

Ad-hoc timing loops have misled this project more than once: on the GPU they
showed 21–90% spread and gave two contradictory answers on the same question.
Use the tools, and interleave variants rather than running them in sequence.

- `benchmarks/profile_backends.py --baseline <rev>` — the end-to-end guard.
  Runs the same workload against the working tree and a git worktree of `<rev>`
  in a subprocess. It measures the *slope* between two step counts, so setup
  (FFT planning, propagator build, transfers) cancels instead of being divided
  out. This is the one that decides whether a change ships. It runs lossless
  by default, which is the case every revision has in common; `--alpha 20`
  measures the solved real-space step instead, and the two answer differently
  on MLX.
- `benchmarks/profile_kernels.py` — per-kernel roofline when the change is
  inside a kernel. Reproduces to 2–5%. Percentages are against the best rate
  observed in the same table, not a synthetic ceiling.
- `benchmarks/roofline.py` — what the hardware allows, and how much of it a
  step gets. Ask this *before* optimizing: a kernel already at 80% of a bound
  has under 1.25x in it however it is rewritten.
- `benchmarks/vs_upstream.py --upstream-python <python> --backend <CPU|CL|CUPY>`
  — this package against the published one, Quantum-Optics-LKB/NLSE, on the
  workload of "Against upstream" below. Each side is one process for the whole
  run, the two taking turns a round at a time; per cell it prints both medians
  and ranges and the speedup round by round.
- A kernel-level win is not a step-level win. Check what share of a step the
  kernel actually holds before investing — see the roofline below.

Never `git stash push <file>` to verify a regression; monkeypatch the old
implementation from a scratch script instead. Stashing has twice stranded the
change when a following command timed out.

**Know the floor of each tool before trusting a number against it.** Both
benchmarks compare across processes, and on a laptop they scatter more than
many of the effects they are asked about.

- `profile_backends.py --baseline` used to measure the working tree in its own
  process and the baseline in a subprocess, each side through to the end before
  the other began, so process state and drift both landed on one side. With
  *identical code* on both sides it reported 3 of 6 cells more than 10% slower,
  up to 1.19x, reproducibly. Fixed: both sides now run in the same kind of
  subprocess, alternating a round at a time and swapping which goes first, and
  the table reports per cell how much that cell moved between rounds of the
  same code. Identical code now gives 0.96-1.02x with nothing flagged, and an
  injected slowdown is still caught at 1.51x against 11.5% scatter.
- What the fix removes is the *bias*, not the scatter. Cells still move 3-13%
  between rounds on this machine, and the table says so on every line. Nothing
  under a cell's own noise figure is a result, however many times it is rerun.
- `profile_kernels.py` reproduces to 2-5% *within* a process. Between processes
  it is far worse: the same untouched kernel measured 1.695 ms and 1.198 ms in
  two runs an hour apart, a 40% swing.
- **The floor is per cell, not per machine, and the two boxes differ by an
  order of magnitude.** On the NVIDIA box the CUPY cells scatter 0.2-3.2%
  between rounds of identical code while its CPU cells scatter 20-36% in the
  same run — so a CUPY result there resolves a few percent and a CPU result
  resolves almost nothing. Read the noise column per line before reading the
  ratio; a 1.21x CPU cell on 32% scatter is not a slower cell.
- **A CPU cell can have two speeds, one per process, and the best of the
  rounds then compares the states, not the code** (2026-11-29, M3 Max). The
  coupled step against `fa7aa59` read 1.14x-1.17x slower twice, to 1%, at
  2048² RK4 and at 4096², under 15-23% scatter. Twelve fresh processes a tree
  at 2048² RK4 give 64.3-65.5 or 74.7-75.0 ms a step on `5611c17` (9 fast)
  and 64.5-66.6 or 73.5-75.4 on `fa7aa59` (7 fast, one at 70.3). Only scipy's
  transform moves, 34.2-35.2 or 44.3-44.9 ms for the eight of a step; the
  rest is 30.2 against 30.4 ms. These are the two speeds of `fft2` under "The
  tuner" below, and the cause is still not established. A reading that
  repeats is not a result under that noise either: count the processes in
  each state, per function.

So for anything smaller than the reported noise -- which is most kernel-level
work -- build both variants in one process and interleave them, as the `_sincos`
entry under CPU was measured (that function no longer exists). When the change is inside a kernel, compile a twin that
differs in *only* the thing under test, **matching the fast-math flags too**.
Comparing a restricted-fastmath kernel against a `fastmath=True` twin measures
the flags, not the change: it made an exact polynomial look like it had error
growing to 3e-8, when against a matched twin it was 3.5e-16 flat.

## What the machine allows

`benchmarks/roofline.py`. Measured ceilings on the M3 Max, and what one step
must pay whatever it does. The point is to know how much room is left before
spending effort on a kernel.

| ceiling | GPU | CPU |
|---|---|---|
| streaming bandwidth | 351–366 GB/s | 243–247 GB/s |
| fp32 fused multiply-add | 9.48–9.63 TFLOP/s | 0.62–0.63 TFLOP/s |
| sin + cos + exp | 74.2–77.7 G/s | 3.0–3.3 G/s |

These are the runs of 2026-11-28 tabled below. On 2026-07-31 (eedccbb) the
same probes read 357–416 GB/s, 10.2 TFLOP/s and 87–89 G/s on the GPU, and
235–242 GB/s, 0.55 TFLOP/s and 2.5–2.9 G/s on the CPU.

The GPU bandwidth is 88-92% of the 400 GB/s rating; in July it bracketed it,
read then as part of the working set being served by cache rather than DRAM.
The FMA figure is within 16% of the hardware limit (40 cores x 128 lanes x 2
at ~1.1 GHz); a float4 probe read 12.1 in July, but scalar is what CUDA can
also compile. The transcendental gap is the one that matters: **the GPU did
sin, cos and exp 24x faster than the CPU** on these probes, which is why the
nonlinear kernels dominated a CPU step and not a GPU one.

The bandwidth ceiling itself moved about 15% between runs in July and 4% in
these five. The tables keep the wider figure: nothing under ~15% apart is a
difference.

On 2026-12-03 (63d6378, tabled below) the GPU read 354–359 GB/s, 9.44–9.60
TFLOP/s and 73.5–75.8 G/s, as before. The CPU read 222–245 GB/s (222 in one
run of five, 241–245 in the others), 1.51–1.52 TFLOP/s and 6.8–7.0 G/s. All
three of its probes changed in between: 81b9511 measures the FMA peak without
a mov per fmla, ef01cd4 runs the two rate probes in libnlse_cpu, on its pool
and in its dispatched ISA, and the stream is numpy's threaded copy since
ad8b75e (2026-11-29). So none of the CPU's shares of the two dates compare, and the GPU's lead on sin, cos and exp is 11x on these
probes, not 24x.

Compulsory traffic per grid point, counted on the path the step took
(`step_path`): **104 B** for a single-precision split step done as separate
passes; **64 B** where CuPy's cuFFT store callbacks carry the propagator in
the forward transform and the nonlinear step in the inverse one; **48 B** for
the CPU's three-pass blocked step, whose propagator is two vectors, not a
grid; **32 B** for CUPY's fused-axis step, a column pass and a line pass that
each read and write the field once, the transforms inside them; **96 B** for
the Metal step (the nonlinear pass, four 1D transforms and the propagator,
each reading and writing the field) and **72 B** where it convolves a lone
plane, the y transforms and the propagator being one pass that also reads its
kernel; **624 B** for RK4. Strang is charged as Lie: with no callback and no
potential or a real one, its half steps merge.

The tool used to charge every backend the separate path. Runs of it from
d28d9aa (2026-08-04, which limits the split step by dispersion) until 13345a4
also timed a 1e-5 m step that the solver lowered at 4096² (to 2.8e-6 m
on the tool's beam), so their 4096² column counted about 3.6 steps per step;
the tool now steps 1e-6 m and fails a run whose step was lowered. The
2026-07-31 tables this replaces (eedccbb, 92f9133) predate that limit.

Two faults of the timer were found on 2026-12-03, once the fused-axis step
had made a 4096² step on the RTX 3050 4.6 ms, and both are fixed. A step time
is the slope between a run of 2N steps and one of N. N was 12, and a run
there costs 86 ms before its first step (12 steps take 0.142 s at 4.63 ms a
step): the added steps took 55 ms of it, and the 2048² and 4096² GPU rows
came out bimodal on an idle box. N now doubles until the added steps take
half the shorter run, which is as long as its fixed cost (`slope_runs`,
84cf19f); a slope that never shows fails the row since 63d6378, after the
box's runs, in which every row resolved. The
tool also wrapped each timed solver's `_stepper` in a way that left the
solver in a reference cycle, so Python freed it, and its 0.44 GiB of device
memory at 4096², whenever the collector next ran: inside a later row's timed
run. CUPY's 4096² Strang row read 9.1–10.7 ms in five runs out of five for a
step that takes 4.61 ms; four rows timed in a row with a collection before
each all read 4.61 ms. The wrapper now holds its solver weakly (ed35283).
With the doubling alone every row but that one read steady; which of the two
faults made the earlier rows bimodal was not separated, and 84cf19f's message
blames a 0.8 s fixed cost that was the collector's. Rows from before these two commits were not re-derived. A Lie and Strang pair
that disagrees among them (MLX at 2048² on 2026-11-28, below) may be this
fault and not the step: that was not checked.

Share of each ceiling, complex64, no potential, Lie, median of 5 runs on
2026-11-28, commit 9b685c3, macOS-27.2.1-arm64-arm-64bit-Mach-O, Python
3.13.18, 16 CPU threads, numpy 2.4.6, scipy 1.18.0, numba 0.66.0, pyopencl
2026.1.2, mlx-metal 0.32.0, mlx 0.32.0. The ceilings in these runs: 351–366
GB/s, 9.48–9.63 TFLOP/s and 74.2–77.7 G/s on the GPU; 243–247 GB/s, 0.62–0.63
TFLOP/s and 3.0–3.3 G/s on the CPU.

:::{figure} img/charts/roofline-9b685c3.svg
:alt: Bar chart of the table below: each backend's step time and its share of the memory, flops and sin+cos+exp ceilings at 1024², 2048² and 4096².

Apple M3 Max, complex64, Lie, no potential, median of 5 runs, 2026-11-28 at 9b685c3. The dashed line is a step at the ceiling.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-9b685c3 -->

| backend | grid | path | B/pt | step | memory | flops | sin+cos+exp | nearest |
|---|---|---|---|---|---|---|---|---|
| CPU | 1024² | separate | 104 | 1.714 ms | 26% | 21% | 19% | memory |
| CPU | 2048² | separate | 104 | 5.774 ms | 31% | 28% | 23% | memory / flops (within noise) |
| CPU | 4096² | blocked | 48 | 22.034 ms | 15% | 32% | 24% | flops |
| MLX | 1024² | separate | 104 | 0.301 ms | 99% | 8% | 5% | memory |
| MLX | 2048² | separate | 104 | 1.821 ms | 67% | 6% | 3% | memory |
| MLX | 4096² | separate | 104 | 7.049 ms | 69% | 6% | 3% | memory |

</details>

Strang was timed in the same runs and equals Lie within 2.5%, except MLX at
2048², where it is 5% faster (1.723 against 1.821 ms, the two ranges apart).
That one is not explained.

Re-run on 2026-12-03 with the timer fixed (above), commit 63d6378, median of
5 runs after a discarded first, each started with the Mac's 1-minute load
under 3 (macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.13.13, 16 CPU threads,
numpy 2.4.6, scipy 1.18.0, pyopencl 2026.1.2, mlx-metal 0.32.0, mlx 0.32.0).
The ceilings in these runs are the paragraph above. `dispatch` is the time of
a step on a 64² grid over the step's.

:::{figure} img/charts/roofline-63d6378.svg
:alt: Bar chart of the table below: each backend's step time with its range, its share of each ceiling, and its dispatch share at 1024², 2048² and 4096².

Apple M3 Max, complex64, Lie, no potential, median of 5 runs after a discarded first, error bars their range, 2026-12-03 at 63d6378. The dashed line is a step at the ceiling.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-63d6378 -->

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU | 1024² | blocked | 48 | 0.699 ms | 0.692–0.804 | 30% | 22% | 22% | 23% | memory |
| CPU | 2048² | blocked | 48 | 3.391 ms | 3.355–3.514 | 24% | 20% | 18% | 5% | memory |
| CPU | 4096² | blocked | 48 | 13.561 ms | 13.381–13.635 | 25% | 21% | 18% | 1% | memory |
| MLX | 1024² | convolution | 72 | 0.131 ms | 0.124–0.136 | 162% | 19% | 11% | 20% | memory |
| MLX | 2048² | convolution | 72 | 0.507 ms | 0.470–0.564 | 167% | 21% | 11% | 5% | memory |
| MLX | 4096² | convolution | 72 | 3.705 ms | 3.566–4.019 | 91% | 12% | 6% | 1% | memory |
| CL | 1024² | separate | 104 | 0.187 ms | 0.159–0.201 | 163% | 13% | 8% | 22% | memory |
| CL | 2048² | separate | 104 | 0.984 ms | 0.983–0.988 | 124% | 11% | 6% | 4% | memory |
| CL | 4096² | separate | 104 | 6.194 ms | 6.103–6.322 | 79% | 7% | 4% | 1% | memory |

</details>

Strang was timed in the same runs and equals Lie within 3%, except CPU at
1024² (0.764 against 0.699 ms), MLX at 1024² (0.123 against 0.131 ms) and MLX
at 4096² (3.957 against 3.705 ms). In each of the three the Lie and Strang
ranges overlap; they were not looked into further.

Re-run the same day at 4ed7e5b, same method and versions, after the pool's
wake changed
([below](#the-pool-wakes-only-the-workers-a-job-can-use-2026-12-03)) and the
CPU blocking was tuned again (2048²: 64 rows and 16 FFT threads to 16 and 12;
4096²: tile 8 to 16, FFT threads 16 to 12). Ceilings in these runs: GPU
355–360 GB/s, 9.50–9.55 TFLOP/s, 73.6–75.1 G/s; CPU 233–246 GB/s, 1.51–1.52
TFLOP/s, 6.8–7.0 G/s. One run started with Spotlight's indexer on two cores.

:::{figure} img/charts/roofline-4ed7e5b.svg
:alt: Bar chart of the table below: each backend's step time with its range, its share of each ceiling, and its dispatch share at 1024², 2048² and 4096².

Apple M3 Max, as above, re-run at 4ed7e5b after the pool's wake change and a fresh CPU tuning; error bars are the range of 5 runs.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-4ed7e5b -->

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU | 1024² | blocked | 48 | 0.627 ms | 0.588–0.659 | 33% | 24% | 25% | 7% | memory |
| CPU | 2048² | blocked | 48 | 2.609 ms | 2.547–2.732 | 32% | 25% | 24% | 2% | memory |
| CPU | 4096² | blocked | 48 | 12.877 ms | 12.638–13.153 | 27% | 22% | 19% | 0% | memory |
| MLX | 1024² | convolution | 72 | 0.128 ms | 0.116–0.138 | 166% | 19% | 11% | 19% | memory |
| MLX | 2048² | convolution | 72 | 0.514 ms | 0.492–0.542 | 163% | 21% | 11% | 5% | memory |
| MLX | 4096² | convolution | 72 | 3.967 ms | 3.458–4.167 | 85% | 12% | 6% | 1% | memory |
| CL | 1024² | separate | 104 | 0.187 ms | 0.154–0.209 | 162% | 13% | 8% | 22% | memory |
| CL | 2048² | separate | 104 | 0.982 ms | 0.951–1.002 | 124% | 11% | 6% | 4% | memory |
| CL | 4096² | separate | 104 | 6.133 ms | 6.016–6.138 | 80% | 7% | 4% | 1% | memory |

</details>

The CPU step takes 0.90, 0.77 and 0.95 of the morning's (1024², 2048², 4096²);
its 2048² row had been measured on a blocking entry a fresh tuning beats. Its
`dispatch` at 1024² reads 7%, not 23%. MLX and CL moved inside their ranges.
Strang equals Lie within 2%, except the CPU at 1024² again (0.678 against
0.627 ms, 1.08; 1.09 in the morning): the ranges overlap both times. It is
not the step. Timed in turn in one process at cda29dd (same machine and
versions, blocked path, 40 repetitions), the slope between runs of 200 and 400
steps is 621.4 us for Lie and 622.0 us for Strang at the fastest (medians 637.3
and 638.7). `time_step` itself, called 12 times for each in turn, has medians
of 674.6 and 676.5 us, its single readings going from 638 to 778 us: a row at
1024² scatters by more than the gap, and moves by 4% between sessions: 8
fresh solvers, 6 slopes in a row each, read medians of 646 to 664 us at every
position, so a solver's first slope reads like its later ones.

Against 2026-11-28 the CPU step takes 0.41, 0.59 and 0.62 of what it took
(1024², 2048², 4096²): it left numba and scipy.fft for libnlse_cpu and takes
the blocked step at every size, where it stepped unblocked up to 2048². The
MLX step takes 0.44, 0.28 and 0.53: it runs on the native Metal step, a lone
plane's linear sub-steps as one convolution each (72 B for 104). Its 2048²
ratio leans on the November row whose Lie and Strang disagreed, so it may
flatter the change. The runs do not say how much each change gave. CL was not
in the November table.

Three things follow, from the table of 2026-12-03.

**The GPU backends read above the memory ceiling up to 2048² and 80-85% of it
at 4096².** Above 100% the probe's rate is not what limits the step (see the
DRAM regime below); at 4096² the headroom on these paths is under 1.3x, and
going further means a path that moves fewer bytes, as CUPY's 32 B fused-axis
step does on the box.
**The CPU is at 27-33% of its nearest ceiling, memory at every size, so no
ceiling limits it** (24-30% before the pool change and the re-tuning): the
hardware allows those steps three to four times faster. Flops are at 22-25%
and sin+cos+exp at 19-25%, on ceilings that the
new probes read 2.4x and 2.2x higher than November's. The last column was
headed `bound` until 2026-11-28, and the README called it the limit: at a
third of a ceiling it is not one. The owner reaches 80-90% of the flops
ceiling on other projects, so a CPU pass is still open.

**The 64² step is a floor, not a share of a 1024² step.** The `dispatch`
column read 20-23% at 1024² in these runs, but a size scan on 2026-12-03
(`time_step`, Lie, median of 5 rounds) finds no fixed cost inside the larger
steps. MLX takes 25.7, 29.4, 29.8, 45.0, 128.5 and 501.7 us from 64² to 2048²:
0.12 ns a point at 1024² and at 2048² alike, where 26 us added to every step
would make 1024² 0.02 ns a point dearer. CL takes 37.2, 43.0, 40.9, 62.0,
192.1 and 1002.4 us (0.18 then 0.24 ns a point). On the box CUPY stays at
0.19-0.23 ns a point from 256² to 2048² and CL sits on 58 us up to 256². The
host's launches overlap the device's work, so the floor shows only where the
device finishes first: read the column as an upper bound. On the CPU the 64²
step is bimodal, 36.9 to 176.0 us over the five rounds with a median of 39.8,
and the 23% was one slow reading. What the CPU did pay at every size was its
pool's wake ([below](#the-pool-wakes-only-the-workers-a-job-can-use-2026-12-03)).
The floor was 0.44 ms for CL and 0.05 ms for MLX on 2026-07-31.

Bandwidth is measured in the DRAM regime and one number is used at every size,
so a grid small enough to sit in cache can come out **above 100%**. That is the
reading rather than an error: the grid beat DRAM and bandwidth is no longer
what limits it. A size-dependent ceiling was tried and is worse — the probe's
working set is a third of a step's, so it reports cache rates a step cannot
reach and the percentages move with the probe instead of the code.

On 2026-12-03 that covers 2048² too, a 32 MiB field: 72 B a point in 0.507 ms
is 596 GB/s for MLX and 104 B in 0.984 ms is 443 GB/s for CL, both above the
400 GB/s rating as well as the 354–359 GB/s the probe read. Either part of
that traffic never reaches DRAM or the step moves fewer bytes than it is
charged; no counter was read to tell which.

Re-run on 2026-12-04 at 3700df4, same method (median of 5 runs after a
discarded first, each started with the load average under 3; pyopencl
2026.1.2, mlx 0.32.0), now that the complex64 linear step adds its change on
the three backends
([CPU](#the-complex64-linear-step-adds-its-change-2026-12-03),
[OpenCL](#the-complex64-linear-step-adds-its-change-on-opencl-2026-12-04),
[MLX](#mlx-the-complex64-linear-step-adds-its-change-2026-12-04)) and
`roofline.py` charges the increment's read: 56 B a point blocked, 112
separate, 80 for Metal's convolution. Ceilings in these runs: GPU 353–403
GB/s, 8.55–9.54 TFLOP/s, 73.9–77.0 G/s; CPU 231–246 GB/s, 1.43–1.52 TFLOP/s,
6.1–7.0 G/s.

:::{figure} img/charts/roofline-3700df4-m3-max.svg
:alt: Bar chart of the table below: each backend's step time with its range, its share of each ceiling, and its dispatch share at 1024², 2048² and 4096².

Apple M3 Max, as above, re-run at 3700df4 with the complex64 increment step; error bars are the range of 5 runs.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-3700df4-m3-max -->

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU | 1024² | blocked | 56 | 0.687 ms | 0.616–0.740 | 36% | 22% | 22% | 6% | memory |
| CPU | 2048² | blocked | 56 | 3.315 ms | 3.252–3.983 | 29% | 20% | 18% | 1% | memory |
| CPU | 4096² | blocked | 56 | 14.801 ms | 14.160–16.331 | 28% | 21% | 18% | 0% | memory |
| MLX | 1024² | convolution | 80 | 0.148 ms | 0.131–0.185 | 159% | 16% | 9% | 22% | memory |
| MLX | 2048² | convolution | 80 | 0.786 ms | 0.716–0.857 | 106% | 14% | 7% | 3% | memory |
| MLX | 4096² | convolution | 80 | 4.230 ms | 3.754–4.389 | 79% | 11% | 5% | 1% | memory |
| CL | 1024² | separate | 112 | 0.198 ms | 0.185–0.209 | 166% | 14% | 7% | 19% | memory |
| CL | 2048² | separate | 112 | 1.266 ms | 1.152–1.445 | 105% | 8% | 4% | 3% | memory |
| CL | 4096² | separate | 112 | 6.412 ms | 6.232–6.752 | 83% | 7% | 3% | 1% | memory |

</details>

Strang's medians are within 4% of Lie's, except MLX at 1024² (0.129 against
0.148 ms) and at 2048² (0.751 against 0.786); the ranges overlap. Against
4ed7e5b the step takes 1.10, 1.27 and 1.15 of what it took on the CPU (1024²,
2048², 4096²), 1.16, 1.53 and 1.07 on MLX and 1.06, 1.29 and 1.05 on CL. The
three entries linked above timed the increment with both trees alternating in
one process and found less at 2048²: 1.13 (CPU), 1.23 (CL) and 1.40 (MLX);
these rows were taken a day apart under a load near 3, and seven of their
nine ranges are 1.7 to 5.7 times wider than at 4ed7e5b (CL at 1024² and MLX at
4096² are narrower). With the increment's read charged,
MLX and CL at 2048² read 105-106% of the memory ceiling where they read
124-163%, and the CPU stays at 28-36% of its nearest.

### What is left on macOS

Per-kernel attribution at 2048² on 2026-11-28, with the numba kernels and
against that date's ceilings: the CPU's sin+cos+exp ceiling reads 6.8–7.0 G/s
on the probes of 2026-12-03, so "at the ceiling" below is November's reading.

| | time | share of step | of its own floor |
|---|---|---|---|
| CPU transform pair | 4.04 ms | 60% | 39% |
| CPU `square_mod_nl_prop` | 1.31 ms | 19% | **at the sincos ceiling** |
| CPU `apply_propagator` | 0.53 ms | 8% | 77% |
| MLX transform pair | 1.31 ms | 68% | 58% |
| MLX elementwise kernels | — | — | 85–94% |

**The nonlinear kernels are finished on both.** The CPU one runs at
3.2 Gelem/s against a machine ceiling of 3.0 — the polynomial `_sincos` and
`_exp` took it to the bound, and no further arithmetic trick can help. MLX's
elementwise kernels sit at 85–94% of bandwidth.

**What is left on both is the transform, and every substitute measured is
worse.** MLX's own CPU device is **11x slower** than scipy (57.6 ms against
5.3 ms at 2048²). pyFFTW was rejected earlier for being unvectorized on arm64.
Thread count is not it either — `workers=-1` beats every setting from 1 to 16
(7.3x scaling on 12P+4E cores).

**Apple Accelerate / vDSP — rejected, measured.** It is correct through ctypes
(`vDSP_fft2d_zip`, split-complex, max rel error 3.5e-7 against numpy) and
genuinely **1.37x faster than scipy (pocketfft then) on one thread**, 26.4 ms against
36.1 ms. It loses anyway, because vDSP has no threading of its own and
scipy's does: **5.5 ms against 26.4 ms, so scipy wins by 4.8x** in the
configuration actually used.

Threading it by hand does not rescue it. Splitting rows and columns across a
pool and calling `vDSP_fftm_zip` per chunk is *catastrophic* — 26.3 ms on one
thread becomes 249 ms on two and never recovers (105 ms at 16). The strided
column pass is what does it; giving each thread its own `FFTSetup` changes
nothing, so it is the access pattern and not setup contention. The
transpose-based way out fails on arithmetic: the contiguous row pass scales
only 2.38x (1.97 → 0.83 ms), so four of them cost 3.3 ms, and the eight plane
transposes a roundtrip needs cost more than scipy's entire roundtrip — 2.99 ms
each naive, and even a perfect blocked transpose only ties. That is all before
the split-complex conversion each step would need and before rewriting every
kernel to match.

*Challenge this* only with an FFT that is both faster per thread **and**
threads itself. Per-thread speed alone is not enough, which is the thing this
measurement settles.

### Lowering the floor instead of chasing it

Being at 60% of a floor is not the same as being finished, because the floor is
a property of the algorithm we chose. What a step must move is 104 B/point:
64 for the transform pair, 24 for the propagator multiply, 16 for the nonlinear
kernel. The transform is closed, but the other 40 are ours.

**A separable propagator — open, measured, not built.** (2026-11-28: built
since on the CPU, inside the blocked step, in CUPY's callbacks, and in MLX's
fused graph; see those sections. Measured since on OpenCL, rejected.) The
linear propagator is `exp(-i(kx²+ky²)dz/2k)`, which factors into
`exp(-i·kx²dz/2k) · exp(-i·ky²dz/2k)` — verified rank-1 to 6.7e-8, float32 eps.
So the N² array every step reads could be two N-vectors: **8 MiB → 16 KiB at
1024², 32 MiB → 32 KiB at 2048²**, and the kernel drops from 24 B/point to 16.

Measured on a prototype kernel, `A *= P` against `A *= py[i]*px[j]`:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CPU | 0.91x | **2.76x** | 1.93x |
| MLX | 1.16x | **1.44x** | 1.41x |

The 2048² CPU figure is larger than the 1.5x traffic ratio allows, because
losing a whole grid puts the rest in cache: that kernel reads 345 GB/s against
a 248 GB/s DRAM ceiling. At 1024² there is nothing to win — the propagator
already fits — and it costs 9%.

At the step level that is ~5% on CPU and ~8% on MLX at 2048², plus whatever the
freed grid does for the transform, which is not measured. The work is not
small: `apply_propagator` on four backends, the fused split-step and RK4 paths,
the `1/N` currently folded into the propagator, the RK4 operator (a *sum*, so
separable differently), NLSE_3d, and the batched paths.

**Already built, so not a lever:** merging the Strang half-steps of adjacent
steps. `_merges_strang_halves` and the bracket pair do it, which is why double
precision costs about the same as single rather than twice.

**Rejected this round**, all on the MLX fused nonlinear kernel, which reads
110 GB/s against a 356 GB/s ceiling and looked like it had something wrong:

- Spelling `|A|²` as `A.real² + A.imag²` or `abs(A)²` instead of
  `(A·conj A).real` — 0.89x and 0.98x, inside 7–13% noise.
- Writing the rotation out as `cos + i sin` instead of a complex `mx.exp` —
  1.01x. Emitting it as a stacked real array instead: 0.29x.
- **A hand-written Metal kernel** via `mx.fast.metal_kernel`, one pass, correct
  to 4.4e-8 — **0.99x**. `mx.compile` was already matching raw Metal.

That last one also kills the inference that made the kernel look wrong: 110 GB/s
against the ceiling implied about three passes, and a kernel that provably makes
one is no faster. The apparent gap was an artefact of comparing traffic models —
`nl_prop` scores 237 GB/s only by counting a precomputed `A_sq` it did not have
to compute, and the fused kernel does less total work than the pair it replaces
(0.63 ms against 0.71 ms).

So: **the only measured lever left on macOS is the separable propagator.**

**Folding the propagator into the transform (cuFFT callbacks) — open, probe
written, nothing measured.** (2026-11-28: deployed since, see "CUDA (CuPy)";
the store callbacks of both transforms carry the propagator and the nonlinear
step, 64 B/point and not the 88 and 72 estimated here.) Better arithmetic than
the separable propagator,
because it removes the pass rather than shrinking it. cuFFT can run a store
callback as it writes each element, which absorbs the propagator multiply
entirely: **104 B/point becomes 88**, and a load callback on the inverse could
take the nonlinear step too, for **72**. On a backend already at the bandwidth
bound that is close to a straight 15–30%.

[`benchmarks/cufft_callback_probe.py`](https://github.com/taladjidi/NLSE/blob/0f03ad7ddf4b7344d30d8a12d4a8cb1388440283/benchmarks/cufft_callback_probe.py)
(deleted since) asked the four questions
that decide whether it can be built, none of which can be answered on a
machine without an NVIDIA GPU:

1. Is `cupy.fft.config.set_cufft_callbacks` there at all? It is experimental,
   compiles the callback with nvcc and links cufft statically, so it needs a
   full toolkit rather than a driver.
2. Does a store callback compute the right thing?
3. **Does the callback see new values written into the aux array without the
   plan being rebuilt?** The one that decides the design. Callbacks bind at
   plan creation and the propagator changes whenever an adaptive step does, so
   if the array can be overwritten in place the plan is built once per run —
   and if not, every step change costs a plan and the idea is probably dead.
4. Is it actually faster than the separate multiply?

Two things to weigh before building on a green probe. It is CUDA-only, so it
widens the gap between CUPY and the other three rather than lifting them
together. And it puts a toolkit in the install path for anyone who wants it,
which is a reasonable ask of this audience but not free.

### The NVIDIA box

Same tool, `CPU CUPY`, run 2026-07-31. **The CUDA and OpenCL probes agree to
within 1% on all three ceilings** — 208 GB/s against 208, 8.10 TFLOP/s against
8.11, 83.0 G/s against 84.1. Two independent implementations landing on the
same numbers is what makes them the hardware rather than the framework.

| ceiling | GPU | CPU |
|---|---|---|
| streaming bandwidth | 208 GB/s | 32 GB/s |
| fp32 fused multiply-add | 8.1 TFLOP/s | 0.46 TFLOP/s |
| sin + cos + exp | 84 G/s | 1.3 G/s |

Re-run on 2026-11-27 with `CPU CUPY CL`, commit 67d5b6e, median of 5 runs
(Linux-7.3.4-200.fc44.x86_64-x86_64-with-glibc2.43, Python 3.12.16, 8 CPU
threads, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, cupy-cuda13x 14.2.0,
pyopencl 2026.1.5). The ceilings in these runs: 208 GB/s, 8.12–8.22 TFLOP/s
and 84.7–86.0 G/s on the GPU; 32 GB/s, 0.46 TFLOP/s and 0.7–1.0 G/s on the
CPU, whose sin+cos+exp probe reads lower than the 1.3 above and moves between
runs. That is not explained.

:::{figure} img/charts/roofline-67d5b6e.svg
:alt: Bar chart of the table below: each backend's step time and its share of the memory, flops and sin+cos+exp ceilings at 1024², 2048² and 4096².

RTX 3050 and Ryzen 3 4100 (8 threads), complex64, Lie, no potential, median of 5 runs, 2026-11-27 at 67d5b6e. The dashed line is a step at the ceiling.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-67d5b6e -->

| backend | grid | path | B/pt | step | memory | flops | sin+cos+exp | nearest |
|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | callbacks | 64 | 0.390 ms | 83% | 7% | 3% | memory |
| CUPY | 2048² | callbacks | 64 | 1.598 ms | 81% | 8% | 3% | memory |
| CUPY | 4096² | callbacks | 64 | 8.832 ms | 59% | 6% | 2% | memory |
| CL | 1024² | separate | 104 | 0.601 ms | 87% | 5% | 2% | memory |
| CL | 2048² | separate | 104 | 3.337 ms | 63% | 4% | 1% | memory |
| CL | 4096² | separate | 104 | 18.736 ms | 45% | 3% | 1% | memory |
| CPU | 1024² | blocked | 48 | 8.087 ms | 20% | 6% | 17% | memory / sin+cos+exp (within noise) |
| CPU | 2048² | blocked | 48 | 30.967 ms | 21% | 7% | 17% | memory |
| CPU | 4096² | blocked | 48 | 139.606 ms | 18% | 7% | 15% | memory |

</details>

Double precision and RK4 were not re-run; their 2026-07-31 figures are in
92f9133.

**CuPy is at 83%, 81% and 59% of the bandwidth ceiling at 1024², 2048² and
4096²**, on the 64 B per point of its callbacks path; the drop at 4096² is not
explained. A step on a 64² grid takes 0.011 ms there, forty times less than
the 0.44 ms of Apple's OpenCL on 2026-07-31.

Re-run on 2026-12-03 with the timer fixed (above), commit ed35283, median of
5 runs after a discarded first, each started with the box's load under 0.7
(Linux-7.3.6-200.fc44.x86_64-x86_64-with-glibc2.43, Python 3.12.16, CUDA
13.2, driver 620.70.10, 8 CPU threads, numpy 2.5.5, scipy 1.18.1,
cupy-cuda13x 14.2.0, pyopencl 2026.1.5). The ceilings in these runs: 208
GB/s, 8.16–8.19 TFLOP/s and 84.9–85.7 G/s on the GPU; 31–32 GB/s, 0.52
TFLOP/s and 1.6 G/s on the CPU, whose rate probes run in libnlse_cpu since
ef01cd4 and 81b9511 and read within 1 GB/s and 1% in all five runs.
`dispatch` is the time of a step on a 64² grid over the step's.

:::{figure} img/charts/roofline-ed35283.svg
:alt: Bar chart of the table below: each backend's step time with its range, its share of each ceiling, and its dispatch share at 1024², 2048² and 4096².

RTX 3050 and Ryzen 3 4100 (8 threads), complex64, Lie, no potential, median of 5 runs after a discarded first, error bars their range, 2026-12-03 at ed35283.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-ed35283 -->

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | fused | 32 | 0.215 ms | 0.212–0.216 | 75% | 13% | 6% | 5% | memory |
| CUPY | 2048² | fused | 32 | 0.958 ms | 0.957–0.962 | 67% | 13% | 5% | 1% | memory |
| CUPY | 4096² | fused | 32 | 4.628 ms | 4.597–4.636 | 56% | 12% | 4% | 0% | memory |
| CL | 1024² | separate | 104 | 0.599 ms | 0.595–0.602 | 88% | 5% | 2% | 10% | memory |
| CL | 2048² | separate | 104 | 3.345 ms | 3.318–3.358 | 63% | 4% | 1% | 2% | memory |
| CL | 4096² | separate | 104 | 18.643 ms | 18.595–18.741 | 45% | 3% | 1% | 0% | memory |
| CPU | 1024² | blocked | 48 | 3.219 ms | 3.163–3.266 | 49% | 14% | 21% | 2% | memory |
| CPU | 2048² | blocked | 48 | 12.604 ms | 10.737–12.709 | 51% | 15% | 21% | 1% | memory |
| CPU | 4096² | blocked | 48 | 58.564 ms | 58.219–59.012 | 43% | 14% | 18% | 0% | memory |

</details>

Strang was timed in the same runs and equals Lie within 2% on every row
(CUPY at 4096²: 4.636 against 4.628 ms). The rows are steady but one: CPU at
2048² read 10.737 ms in one run of five and 12.6–12.7 in the others.

**CuPy's fused-axis step takes 0.55, 0.60 and 0.52 of its callbacks step**
(1024², 2048², 4096², against the table of 2026-11-27) and sits at 75%, 67%
and 56% of the bandwidth ceiling on half the bytes. The share falls with the
grid as it did on the callbacks path, and that is still not explained.
**The CPU step takes 0.40, 0.41 and 0.42 of what it took.** Between the two
commits it left numba and scipy.fft for libnlse_cpu (FFTW 3.3.11 on the
library's pool) and its column pass streams its scatter (eecc7da);
the runs do not say how much each gave. It is at 43–51% of memory bandwidth,
its nearest ceiling, so the hardware allows it about twice faster.
**CL did not move** (0.599, 3.345 and 18.643 ms against 0.601, 3.337 and
18.736): none of the 49 commits to its kernels and backend in between moved it, which
also says the box and the timer read as they did.

On 2026-12-03 memory is the nearest ceiling on every CPU row of both machines,
and the two are not equally far from it. That box streams **31–32 GB/s
against the M3 Max's 222–245**, a desktop's dual-channel DDR against unified
memory, and its blocked step is at 43-51% of that; the Mac's is at 24-30%.
Its FMA rate is a third of the Mac's (0.52 against 1.51 TFLOP/s, 8 threads
against 16) and its sin+cos+exp rate a quarter (1.6 against 6.8–7.0 G/s). In
November flops were nearest on the Mac at 4096² and the shares were 18-21%
there and 26-32% on the Mac; the explanation given then for the box's
sin+cos+exp rate (numba's `USING_SVML` false, under
[CPU (native kernels and FFTW)](#cpu-native-kernels-and-fftw)) no longer applies, the kernels
being libnlse_cpu's on both.
How far a CPU step is from its ceiling does not transfer between them.

Re-run on 2026-12-04, library af992a5 with the benchmarks of 3700df4, same
method and versions (median of 5 runs after a discarded first, each started
with the box's load under 1), now that the complex64 linear step adds its
change on the three backends
([CPU](#the-complex64-linear-step-adds-its-change-2026-12-03),
[OpenCL](#the-complex64-linear-step-adds-its-change-on-opencl-2026-12-04),
[CUDA](#the-complex64-linear-step-adds-its-change-on-cuda-2026-12-04)) and
`roofline.py` charges the increment's read: 40 B a point fused, 112 separate,
56 blocked. Ceilings in these runs: GPU 207–208 GB/s, 8.10–8.19 TFLOP/s,
84.3–85.8 G/s; CPU 30.0 GB/s, 0.52–0.53 TFLOP/s, 1.4–1.5 G/s. The box had
0.2–0.5 GB of its 16 GB free and 5.0 GB of its 8 GB of swap in use.

:::{figure} img/charts/roofline-3700df4-rtx-3050.svg
:alt: Bar chart of the table below: each backend's step time with its range, its share of each ceiling, and its dispatch share at 1024² and 2048².

RTX 3050 and Ryzen 3 4100 (8 threads), as above, re-run at 3700df4 with the complex64 increment step; error bars are the range of 5 runs.
:::

<details>
<summary>The numbers</summary>

<!-- chart: roofline-3700df4-rtx-3050 -->

| backend | grid | path | B/pt | step | range | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | fused | 40 | 0.261 ms | 0.258–0.264 | 78% | 11% | 5% | 5% | memory |
| CUPY | 2048² | fused | 40 | 1.138 ms | 1.085–1.586 | 71% | 11% | 4% | 1% | memory |
| CL | 1024² | separate | 112 | 0.635 ms | 0.631–0.660 | 89% | 4% | 2% | 10% | memory |
| CL | 2048² | separate | 112 | 3.704 ms | 3.528–6.633 | 61% | 3% | 1% | 2% | memory |
| CPU | 1024² | blocked | 56 | 4.568 ms | 4.494–4.853 | 42% | 10% | 15% | 1% | memory |
| CPU | 2048² | blocked | 56 | 19.093 ms | 16.974–20.847 | 40% | 10% | 14% | 0% | memory |

</details>

**The 4096² rows are not published.** Short of memory as above, the five runs
read 9.1 to 54.2 ms for CUPY (4.628 at ed35283), 18.0 to 41.9 for CL and 78.9
to 115.4 for the CPU, on an idle box as on a loaded one: a set taken an hour
earlier at a load of 3 to 6 read 5.2 to 17.9 for CUPY. The same shows in two
2048² ranges (CUPY up to 1.586, CL up to 6.633); that earlier set read 0.263
and 1.090 (1.083–1.099) for CUPY, 0.633 and 3.479 for CL, 4.728 and 18.887
for the CPU. The kernels' own time is not touched: per launch, nsys gives
0.262, 1.074 and 5.446 ms for the CUDA step (see
[the CUDA step by kernel](#the-cuda-step-on-the-rtx-3050-by-kernel-and-by-byte-2026-12-04)).
Strang reads 0.259 / 1.090 (CUPY), 0.640 / 3.219 (CL) and 4.722 / 18.641 ms
(CPU).

Against ed35283 the step takes 1.21 and 1.19 of what it took on CUPY (1024²,
2048²) and 1.06 and 1.11 on CL: the increment's read. The CPU rows take 1.42
and 1.51, more than that read explains (56 against 48 B a point; 1.10 to 1.27
on the M3 Max). The whole-run slopes of [Against upstream](#against-upstream)
read 3.96 and 15.9 ms the same day, 1.23 and 1.26 of ed35283's rows; the
other 1.15 to 1.20 was not explained, and that step no longer runs there.

Run once on 2026-12-08 at 3f8a5db8: `roofline.py` at 1024², 2048² and 4096²,
one run, so no median and no range
(Linux-7.3.7-200.fc44.x86_64-x86_64-with-glibc2.43, Python 3.12.16, driver
620.70.10, 8 CPU threads, numpy 2.5.5, scipy 1.18.1, cupy-cuda13x 14.2.0,
pyopencl 2026.1.5). Ceilings, the same at every size: GPU 208 GB/s, 8.19
TFLOP/s, 85.7 G/s; CPU 31 GB/s, 0.52 TFLOP/s, 1.6 G/s, the RK4 update
(`rk4_axpy`) at 29–30 GB/s, 95–96% of the copy. Not charted.

| backend | grid | path | B/pt | step | Strang | memory | flops | sin+cos+exp | dispatch | nearest |
|---|---|---|---|---|---|---|---|---|---|---|
| CUPY | 1024² | fused | 40 | 0.260 ms | 0.259 | 78% | 11% | 5% | 5% | memory |
| CUPY | 2048² | fused | 40 | 1.065 ms | 1.058 | 76% | 12% | 5% | 1% | memory |
| CUPY | 4096² | fused | 40 | 5.492 ms | 5.587 | 59% | 10% | 4% | 0% | memory |
| CL | 1024² | separate | 112 | 0.628 ms | 0.630 | 90% | 4% | 2% | 10% | memory |
| CL | 2048² | separate | 112 | 3.541 ms | 3.533 | 64% | 3% | 1% | 2% | memory |
| CL | 4096² | separate | 112 | 19.314 ms | 19.157 | 47% | 3% | 1% | 0% | memory |
| CPU | 1024² | blocked | 56 | 4.005 ms | 4.039 | 48% | 11% | 17% | 1% | memory |
| CPU | 2048² | blocked | 56 | 16.059 ms | 16.087 | 47% | 12% | 17% | 0% | memory |
| CPU | 4096² | blocked | 56 | 66.830 ms | 73.523 | 46% | 13% | 16% | 0% | memory |
| CUPY RK4 | 1024² | separate | 624 | 2.450 ms | | 129% | 5% | 2% | 2% | memory |
| CUPY RK4 | 2048² | separate | 624 | 9.941 ms | | 127% | 5% | 2% | 0% | memory |
| CUPY RK4 | 4096² | separate | 624 | 49.192 ms | | 102% | 4% | 2% | 0% | memory |
| CL RK4 | 1024² | separate | 624 | 2.904 ms | | 108% | 4% | 2% | 8% | memory |
| CL RK4 | 2048² | separate | 624 | 15.441 ms | | 82% | 3% | 1% | 1% | memory |
| CL RK4 | 4096² | separate | 624 | 82.681 ms | | 61% | 3% | 1% | 0% | memory |
| CPU RK4 | 1024² | separate | 624 | 39.867 ms | | 53% | 4% | 7% | 1% | memory |
| CPU RK4 | 2048² | separate | 624 | 170.240 ms | | 50% | 4% | 6% | 0% | memory |
| CPU RK4 | 4096² | separate | 624 | 734.366 ms | | 46% | 5% | 6% | 0% | memory |

Against ed35283 the split step takes 1.21, 1.11 and 1.19 of what it took on
CUPY (1024², 2048², 4096²), 1.05, 1.06 and 1.04 on CL and 1.24, 1.27 and 1.14
on the CPU; against the rows of 2026-12-04 above, 1.00 and 0.94 on CUPY, 0.99
and 0.96 on CL and 0.88 and 0.84 on the CPU (1024², 2048²). Strang is within
2% of Lie on every row but the CPU at 4096², 1.10 of it. Whether the 4096²
rows hold over five runs is not measured.

Run again on 2026-12-22 at 0e7458f6, a discarded run then three, load average 1 to 4:
the table is in [Performance](performance.md#nvidia-geforce-rtx-3050--amd-ryzen-3-4100).
Against the rows of 2026-12-08 a Lie step takes 0.61, 0.62 and 0.67 of the time on
CUPY (1024², 2048², 4096²), 0.23, 0.20 and 0.20 on CL and 0.43, 0.52 and 0.54 on the
CPU: the passes of one axis each on the GPU, the mixed domain on the CPU. At 4096²
the split step's rows hold within 2% on CL and the CPU, RK4's within 4 and 6%.
CUPY's do not: one Lie run of the three read 12.1 ms where the others read 3.3 and
3.7, and one RK4 run 53.1 where the others read 39.7 and 41.0. Why is not known.

## Against upstream

This fork against the published package,
[Quantum-Optics-LKB/NLSE `b4987de`](https://github.com/Quantum-Optics-LKB/NLSE/tree/b4987dedfd02848fab15b7c14f0d5b5be9261c57)
(2026-02-12), measured 2026-12-04 at
[`af992a5`](https://github.com/taladjidi/NLSE/tree/af992a5f86e4bf24740488fd203da6663d4f6e57)
(the tables of 2026-12-01 at f74c6e7:
[this page at 3700df4](https://github.com/taladjidi/NLSE/blob/3700df41c6898e5dd223775bf4ccf4e60e69def4/docs/optimization-log.md#against-upstream)).
`NLSE` 2D, complex64, no potential, `alpha = 0`, the workload of
`benchmarks/profile_backends.py` (waist 2.23 mm, window 4 waists, 1.05 W,
n2 = -1.6e-9 m²/W, Isat = 1e5 W/m²) with a fixed step of 1e-6 m. Per-step cost
is the slope between 10 and 60 steps, after a warm run at both counts; median
of 9 (3 rounds of 3), the two sides alternating in separate processes, order
swapped each round. Both sides took exactly the steps asked (counted by a
callback). Upstream's `precision="single"` is Lie, `"double"` Strang.
`benchmarks/vs_upstream.py` reruns a table: it checks the upstream commit out
as a temporary git worktree and runs it in the interpreter `--upstream-python`
names, such as the environments below.
Not compared: the fields themselves, RK4, the coupled solvers, complex128.

**M3 Max**, ms per step. Upstream's CPU path segfaults with current numba and
pyFFTW, so it ran in a 2024 environment (Python 3.10, numba 0.59.1, pyFFTW
0.13.1, numpy 1.26.4, scipy 1.14.1); its OpenCL path fails there
(pyopencl has no `axpb`) and ran on Python 3.13.13 instead. This fork: the
project `.venv` (Python 3.13.13). Load average 2.7 for the CPU columns and
6.7 for CL (another session's jobs); the sides were interleaved, so the
ratios hold better than the absolute times. `vs_upstream.py` has no MLX side:
that column is `roofline.py`'s median at 3700df4
([above](#what-the-machine-allows)), a step timed inside a run, not this
slope.

:::{figure} img/charts/upstream-m3-max.svg
:alt: Bar chart of the table below: milliseconds a step of upstream's CPU and CL paths and of this fork's CPU, CL and MLX, Lie and Strang at each grid.

M3 Max, ms per step on a log scale: upstream hatched, this fork solid, each backend in its colour.
:::

<details>
<summary>The numbers</summary>

<!-- chart: upstream-m3-max -->

| grid | splitting | upstream CPU | CPU | × | upstream CL | CL | × | MLX (Metal) |
|---|---|---|---|---|---|---|---|---|
| 1024² | Lie | 6.68 | 0.762 | 8.8 | 2.42 | 0.193 | 12.5 | 0.148 |
| 1024² | Strang | 7.22 | 0.780 | 9.2 | 4.70 | 0.188 | 25.0 | 0.129 |
| 2048² | Lie | 38.1 | 3.49 | 10.9 | 9.26 | 1.24 | 7.5 | 0.786 |
| 2048² | Strang | 40.6 | 3.74 | 10.9 | 17.4 | 1.23 | 14.2 | 0.751 |
| 4096² | Lie | 182 | 15.8 | 11.5 | 42.8 | 6.60 | 6.5 | 4.23 |
| 4096² | Strang | 183 | 14.9 | 12.3 | 77.9 | 6.59 | 11.8 | 4.34 |

</details>

Upstream has no Metal backend; against its fastest Mac backend (CL) the MLX
column is 10-36x. Upstream's own columns moved by 4% at most since
2026-12-01, so the method repeats. This fork's CPU step takes 1.06, 1.22 and
1.08 of what it took then (Lie; 1024², 2048², 4096²), the increment's read;
its CL step is within 5%.

**RTX 3050 + Ryzen 3 4100 (4 cores)**, ms per step. Upstream: Python 3.12.13,
numba 0.66.0, pyFFTW 0.15.1, CuPy 14.1.1, numpy 2.4.6. This fork: Python
3.12.16, CuPy 14.2.0, numpy 2.5.5. Load average 1.1.

:::{figure} img/charts/upstream-rtx-3050.svg
:alt: Bar chart of the table below: milliseconds a step of upstream's CPU and GPU paths and of this fork's CPU and CUPY, Lie and Strang at each grid.

RTX 3050 and Ryzen 3 4100 (4 cores), ms per step on a log scale: upstream hatched, this fork solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: upstream-rtx-3050 -->

| grid | splitting | upstream CPU | CPU | × | upstream GPU | CUPY | × |
|---|---|---|---|---|---|---|---|
| 1024² | Lie | 15.4 | 3.96 | 3.9 | 0.677 | 0.254 | 2.7 |
| 1024² | Strang | 18.4 | 4.10 | 4.5 | 0.846 | 0.256 | 3.3 |
| 2048² | Lie | 48.9 | 15.9 | 3.1 | 2.63 | 1.09 | 2.4 |
| 2048² | Strang | 59.1 | 15.9 | 3.7 | 3.32 | 1.08 | 3.1 |
| 4096² | Lie | 210 | 67.2 | 3.1 | 12.5 | 5.66 | 2.2 |
| 4096² | Strang | 252 | 74.6 | 3.4 | 15.2 | 5.48 | 2.8 |

</details>

Strang costs this fork what Lie does (the touching half steps merge) and
upstream up to 1.9x. On the box the CUDA gap is now the smallest, 2.2-3.3x
against 3.1-4.5x for the x86 CPU: the CuPy step takes 1.07, 1.17 and 1.21 of
what it took on 2026-12-01 (Lie; 0.254, 1.09 and 5.66 ms against 0.237, 0.935
and 4.67), where the increment's own alternating run read 1.22, 1.15 and 1.21
([CUDA](#the-complex64-linear-step-adds-its-change-on-cuda-2026-12-04)): the
two disagree at 1024² and were not reconciled. The CPU step takes 0.95, 0.84
and 0.85 of what it took then, increment included. Upstream's GPU column moved by 2.5% at most and its
CPU column by up to 11%. The 4096² CUPY rows are slopes taken on a box short
of memory (5.0 GB of 8 in swap), where a ten-step run takes 4 to 9 s to set
up: the first run's are kept, a repeat two hours later read 12.7 (10.5-14)
against 5.68 (1.4-7.22) for Lie and 15.4 (11.6-17.3) against 5.94
(5.43-8.57) for Strang, and one in between read 13.6 (-16.9-59.5) against
3.86 (-18.7-24), which is no measurement.

## Where the time goes

`profile_kernels.py --backends CPU`, 2048², complex64. The split-step kernels
are elementwise: they read a couple of arrays, do a few flops and write one
back, and none of it fits in cache, so the floor is how fast the machine moves
bytes. Best observed rate in this table: 250 GB/s.

| kernel | time | GB/s | of best |
|---|---|---|---|
| `fft_roundtrip` | 4.240 ms | 31.7 | (not a streaming read) |
| `rabi_coupling` | 0.537 ms | 250.1 | 100% |
| `apply_propagator` | 0.522 ms | 192.7 | 77% |
| `square_mod` | 0.285 ms | 176.6 | 71% |
| `rk4_accumulate` | 0.521 ms | 193.3 | 77% |
| `nl_prop` | 2.707 ms | 37.2 | **15%** |
| `square_mod_nl_prop` | 1.825 ms | 36.8 | **15%** |

Two facts follow, and they drive most of what is below. The transform is the
single largest item in a CPU step. And the nonlinear kernels are the only ones
far from bandwidth — they are compute-bound on transcendentals, not memory-bound,
so bandwidth tricks do nothing for them and vice versa.

### The whole step on the Mac, by kernel and by byte (2026-12-04)

M3 Max, 16 threads, 48 GB, complex64, mlx 0.32.0, commit 9666318. Step times
from `roofline.py --probes`; kernels from `profile_kernels.py`; phases from
`trace_solvers.py --per-call`, 200 steps; Metal's passes from
`metal_passes.py`; memory from `/usr/bin/time -l` on
`trace_solvers.py --plain 100` and from tracemalloc by line. The probes give
the CPU 244 GB/s, 1.52 TFLOP/s and 6.9 G sincos+exp a second, the GPU (OpenCL
probe) 356 GB/s, 9.43 TFLOP/s and 74.2 G.

One scalar step, ms, Lie / Strang / RK4:

| backend | 1024² | 2048² | 4096² |
|---|---|---|---|
| CPU | 0.741 / 0.780 / 5.26 | 3.21 / 3.25 / 27.8 | 16.2 / 17.4 / 146 |
| OpenCL | 0.190 / 0.220 / 0.872 | 1.24 / 1.19 / 6.10 | 6.50 / 6.63 / 29.5 |
| MLX | 0.131 / 0.134 / 0.781 | 0.677 / 0.721 / 5.34 | 4.08 / 4.36 / 29.5 |

One coupled step (`CNLSE`), ms, Lie / RK4:

| backend | 1024² | 2048² | 4096² |
|---|---|---|---|
| CPU | 3.89 / 17.7 | 14.3 / 65.5 | 70.1 / 312 |
| OpenCL | 0.533 / 2.53 | 3.33 / 14.9 | 14.4 / 62.8 |
| MLX | 0.357 / 2.26 | 2.53 / 12.5 | 12.7 / 61.7 |

Where it goes. The CPU scalar step is one call, the blocked step, 98 % of the
trace; its memory share falls from 28 to 20 % of the copy rate and its flops
from 21 to 18 % of the peak between 1024² and 4096². The CPU coupled step is
4.3 to 5.2 scalar steps, not two: `linear_increment_step` is 85 to 89 % of it,
and it runs FFTW's whole-plane transforms (33.6 ms a plane at 4096², against
31.1 ms for `fft_roundtrip` alone and 16.2 ms for a whole blocked scalar step).
CPU RK4 is its eight transforms: 69 to 70 % at 4096², 12.7 to 13.0 ms each, the
same unblocked plans, with 6 to 8 % in array work between the kernels. On
OpenCL the fused step is 93 to 94 % of a scalar step and the Python around it
6 %. An encoded Metal step is its convolution pass (FFT, multiply, inverse) and
its nonlinear pass, median ms:

| grid × batch | step | convolution | nonlinear |
|---|---|---|---|
| 1024² × 1 | 0.137 | 0.099 | 0.025 |
| 1024² × 8 | 1.58 | 1.08 | 0.52 |
| 2048² × 1 | 0.729 | 0.496 | 0.224 |
| 2048² × 8 | 6.89 | 4.73 | 2.18 |
| 4096² × 1 | 4.31 | 3.16 | 1.14 |
| 4096² × 8 | 34.9 | 25.9 | 8.74 |

The chi-table kernel (`chi_step.py`, best ms at 1024² / 2048²): CPU 0.62 /
2.28, OpenCL 0.40 / 0.64, MLX 0.62 / 0.59.

Memory of a 100-step scalar run, process peak (max RSS, and in planes of one
complex64 field):

| backend | 1024² | 2048² | 4096² |
|---|---|---|---|
| CPU | 296 MB | 695 MB | 2.38 GB (17.2 planes) |
| OpenCL | 258 MB | 559 MB | 1.77 GB (13.1) |
| MLX | 328 MB | 790 MB | 2.72 GB (17.7) |

At 4096² the CPU run keeps 7.5 planes live (three in the four meshgrids, one
each for the input, the float64 dispersion, the increment and the field) and
peaks at 14.0 traced: the rest is the one build of the increment, from a
complex128 exponent. MLX keeps 5.0 live and OpenCL 6.5 on the host.
None of it limits a run at these sizes.

What this leaves, in order:

1. The coupled CPU linear step through the blocked passes: about half of a
   coupled step. Done: "The coupled linear step takes the blocked passes".
2. RK4's CPU transforms through the same passes: up to a third of an RK4 step.
   Not taken up: split-step matches RK4's error for a sixth of the cost (see
   "Doing less work").
3. The transient complex128 exponent and the meshgrids (`XX`, `YY`, `Kxx`,
   `Kyy`, public attributes): host memory, no step time.

### The CPU step on the Ryzen, by kernel and by byte (2026-12-04)

Ryzen 3 4100 (4 cores, 8 threads, 16 GB DDR4), complex64, commit 9666318, the
same tools as the Mac entry above; memory from `/usr/bin/time -v`. The probes
give 32 GB/s, 0.52 TFLOP/s and 1.6 G sincos+exp a second: a seventh of the
M3 Max's memory rate, a third of its flops.

One scalar step, ms (the coupled step: see "The coupled linear step takes the
blocked passes"):

| splitting | 1024² | 2048² | 4096² |
|---|---|---|---|
| Lie | 4.02 | 15.9 | 66.7 |
| Strang | 4.05 | 15.9 | 65.1 |
| RK4 | 39.8 | 172 | 699 |

Where it goes. The split step is one call, the blocked step, 97 % of the
trace. At 56 B a point it moves 14.6 / 14.7 / 14.1 GB/s, 46 to 44 % of the
copy rate, with flops at 11 to 13 % of the peak and sincos at 16 to 17 %:
memory is the nearest ceiling here, where on the M3 Max none is near (28 to
20 %). Blocking is worth more than on the Mac: FFTW's whole-plane pair alone
(`fft_roundtrip`) takes 6.01 / 29.9 / 126 ms, 1.5 to 1.9 times the whole
blocked step. The streaming kernels are at the memory rate (`nl_prop` 100 %
of the best kernel's 29-30 GB/s, `rabi_coupling` 85-87 %, `square_mod`
77-78 %, `rk4_axpy` 71-73 %). RK4 is its transforms, 54 to 64 % of a step,
with 3.08 / 10.2 / 39.8 ms (7 / 6 / 5 %) in the copy before each one (see
"RK4's copy before each CPU transform" under Open).

Memory of a 100-step scalar run, process peak (max RSS): 474 MB, 802 MB and
2.12 GB (15.8 planes of one complex64 field) at 1024², 2048², 4096²: the
Mac's 17.2 planes less the page-size difference, and no limit on 16 GB.

What this leaves: the same list as on the Mac. The scalar step would need
less traffic per point, not faster kernels; RK4's transforms through the
blocked passes would gain more here than there (up to about 40 % of an RK4
step at 4096², from the ratio above, not measured).

### The CUDA step on the RTX 3050, by kernel and by byte (2026-12-04)

RTX 3050 8 GB, driver 620.70.10, CUDA runtime 13.2, CuPy 14.2.0, Python
3.12.16, Ryzen 3 4100, complex64, commit af992a5. Kernel times from `nsys
profile --cuda-graph-trace=node` on a 60-step run, the average of a kernel's
launches (without the flag a replayed graph shows no kernel);
`benchmarks/nsys_summary.py` names them. Device memory from CuPy's pool and
`Device.mem_info` around a run. The probe gives 208 GB/s, so one pass over a
complex64 field takes 0.0403 / 0.1613 / 0.6453 ms at 1024² / 2048² / 4096²:
the floor a kernel's share is taken of, by the fields it reads and writes.

The fused-axis Lie step, ms a launch (share of its floor):

| kernel | 1024² | 2048² | 4096² |
|---|---|---|---|
| `col_pass` (2 fields) | 0.108 (75 %) | 0.511 (63 %) | 3.071 (42 %) |
| `line_pass` (3 fields) | 0.154 (78 %) | 0.563 (86 %) | 2.375 (82 %) |
| step (5 fields) | 0.262 (77 %) | 1.074 (75 %) | 5.446 (59 %) |

The launches are steady: at 4096² `col_pass` reads 3.026 to 3.140 ms over
the 60 (standard deviation 0.024) and `line_pass` 2.341 to 2.705 (0.060).
**The fall of the step's share with the grid, unexplained in the rooflines
above, is the column pass alone**: the line pass holds 78 to 86 % at every
size (see "Open: the column pass at 4096" under CUDA). Strang at 2048² is the
same two launches (0.567 + 0.513 = 1.080 ms) after one opening half step
(0.327 ms, once a run). The CUDA increment entry's own nsys run read
0.631 + 0.499 = 1.130 ms at 2048², 5 % above this step with its `line_pass` 12 %
above: two runs, not reconciled.

The other steps, ms a launch × launches a step:

| step | grid | kernels | step | transforms |
|---|---|---|---|---|
| RK4 | 1024² | stage 0.214 ×4, cuFFT 0.098 ×8 + 0.123 ×4 + 0.081 ×4 | 2.46 | 65 % |
| RK4 | 2048² | stage 0.852 ×4, cuFFT 0.413 ×8 + 0.489 ×4 + 0.327 ×4 | 9.97 | 66 % |
| `CNLSE` Lie | 1024² | cuFFT 0.246 ×2 + 0.194 ×2, `coupled_nl_prop_c` 0.163 | 1.04 | 84 % |
| `CNLSE` Lie | 2048² | cuFFT 0.970 ×2 + 0.822 ×2, `coupled_nl_prop_c` 0.651 | 4.23 | 85 % |
| `CNLSE` Strang | 2048² | cuFFT 0.969 ×2 + 0.823 ×2, `coupled_nl_prop_c` 0.652 ×2 | 4.89 | 73 % |
| complex128 Lie | 2048² | cuFFT 3.14 + 7.81 (callbacks) + 3.11 ×2 | 17.2 | all, the callbacks' work included |

RK4's stage kernel (`square_mod_rk4_stage`) is a third of its step and its
four launches differ (0.661 to 1.010 ms at 2048²). The coupled nonlinear
kernel is at 99 % of its floor on the 64 MiB pair, so a coupled step is its
transforms; its Strang step takes 1.15 of its Lie step, the second
`coupled_nl_prop_c` (merged [since](#solving-the-coupled-lossy-step)). A complex128 step takes 16 times
the complex64 fused step.

The host: `cudaGraphLaunch` takes 4.0 to 5.4 µs a fused-axis launch (median),
8.2 for the coupled Strang step, 7.5 at complex128 and 19.5 for RK4. A
60-step run moves the field across three times, none inside the loop: one
upload from pinned memory (6.6 GB/s), one copy on the device (102 GB/s) and
one download at the end into pageable memory, at 6.5 GB/s for 8 MiB, 5.1 for
32 MiB and 0.4 to 1.0 GB/s from 64 MiB up (187 ms for the 128 MiB of a 4096²
field), measured while the box was short of free memory (0.2 to 0.5 GB free; see
the re-run of 2026-12-04 under
[What the machine allows](#what-the-machine-allows)).

Device memory of a run, in fields (8 / 32 / 128 MiB at the three sizes): the
pool holds 7.5 after a split-step run (60 / 240 / 960 MiB, 2.5 still in use, 3.5 at
complex128), coupled and complex128 alike on their own field size, and 9.0 after RK4 (5.5
in use); the device's own count agrees within 12 MiB. The peak in use
during a run was not read. A scalar 4096² run holds under 1 GB of the
card's 8.

What this leaves, in order:

1. The column pass at 4096²: 56 % of the step at 42 % of its floor. At
   2048²'s 63 % the step would take 4.42 ms, 19 % less. Open under CUDA, every
   launch shape tried.
2. A coupled Strang step that merges its half steps: 13 % of that step. Done since,
   without a Rabi coupling or a complex potential.
3. RK4: two thirds cuFFT, which nothing here reaches.

## Doing less work

Worth more than every kernel below put together, and measured with
`benchmarks/work_precision.py`, which scores wall clock against error rather
than against a step count.

**The default step is the measured optimum — REVERTED, and the reason is
worth more than the entry.** In complex64
split-step is not limited by the splitting but by round-off accumulating over
steps, so refining past the optimum costs time and accuracy together. Measured
on a self-focusing beam, 256², Strang:

| rad/step | 0.05 | 0.1 (default) | 0.2 | **0.4** | 0.8 | 1.5 |
|---|---|---|---|---|---|---|
| time | 117 ms | 59 ms | 30 ms | **16 ms** | 8.5 ms | 5.2 ms |
| rel. error | 2.1e-4 | 1.0e-4 | 5.5e-5 | **3.3e-5** | 4.3e-5 | 1.2e-4 |

The optimum sits at 0.4–0.8 rad across a 16x range of propagation distance
(0.4, 0.4, 0.8 at L = 1.25e-3, 5e-3, 2e-2), so it is not an artefact of one
problem. Against the 0.1 default, 0.4 is **3.4–4x faster and 1.8–3.8x more
accurate at the same time** — there is no trade being made.

**Since the complex64 increment step (2026-12-03) the table above no longer
holds.** The same beam, complex64, Strang, rerun on 2026-12-08 at 3f8a5db8
(`benchmarks/work_precision.py --backends CPU CUPY --size 256` on the Linux
box of [The NVIDIA box](#the-nvidia-box), Ryzen 3 4100 and RTX 3050): the
error is smallest at the 0.1 rad default on the CPU and at 0.2 rad on CUPY,
and 0.4 rad carries 5.1 (CPU) and 2.3 (CUPY) times that smallest error.

| rad/step | 0.05 | 0.1 (default) | 0.2 | 0.4 |
|---|---|---|---|---|
| CPU time | 56.7 ms | 29.7 ms | 16.8 ms | 17.7 ms |
| CPU rel. error | 2.32e-6 | 1.69e-6 | 2.77e-6 | 8.67e-6 |
| CUPY time | 6.0 ms | 4.2 ms | 3.5 ms | 3.0 ms |
| CUPY rel. error | 3.34e-6 | 2.17e-6 | 1.95e-6 | 4.48e-6 |

Round-off isolated as |E64 − E128| / |E128| at the same step (CPU backend, M3
Max, numpy 2.4.6, 2026-12-08): under Strang 1.45e-6 at 125 steps (0.1 rad),
2.26e-6 at 250, 7.28e-6 at 1249 and 2.89e-5 at 2497; about the same under
Lie, and up to 3.3 times that under Yoshida. At 0.1 rad and finer, the
complex64 error is mostly round-off
([Round-off in `complex64`](numerical_methods.md#round-off-in-complex64)).

Both errors per splitting, same run (256², the problem of
`benchmarks/work_precision.py` run in `complex64` and in `complex128` at
the same step; "splitting" is the `complex128` run against a Strang
`complex128` reference of 4994 steps, self-consistent to 2.4e-10, and
"round-off" the `complex64` run against the `complex128` one):

| rad/step | 0.005 | 0.01 | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|---|
| steps | 2497 | 1249 | 250 | 125 | 63 | 32 | 16 |
| Lie, splitting | 5.46e-6 | 1.09e-5 | 5.44e-5 | 1.09e-4 | 2.15e-4 | 4.27e-4 | 8.29e-4 |
| Lie, round-off | 2.83e-5 | 7.36e-6 | 2.11e-6 | 1.53e-6 | 1.08e-6 | 1.15e-6 | 8.91e-7 |
| Strang, splitting | 1.19e-9 | 5.00e-9 | 1.27e-7 | 5.06e-7 | 2.02e-6 | 8.07e-6 | 3.17e-5 |
| Strang, round-off | 2.89e-5 | 7.28e-6 | 2.26e-6 | 1.45e-6 | 1.22e-6 | 1.16e-6 | 8.73e-7 |
| Yoshida, splitting | 8.10e-11 | 7.82e-11 | 7.70e-11 | 7.68e-11 | 7.27e-11 | 3.06e-11 | 1.08e-9 |
| Yoshida, round-off | 2.70e-5 | 1.14e-5 | 4.62e-6 | 3.33e-6 | 2.47e-6 | 2.85e-6 | 2.88e-6 |

Lie's splitting error stays above its round-off down to 0.01 rad and falls
under it at 0.005; Strang's crosses between 0.1 and 0.2 rad; Yoshida's is
under its round-off at every step, up to the 1.21e-8 of the largest step
the solver lets it take (9 steps, round-off 1.03e-6).

**RK4 wants the opposite step, and shares the constant.** Its optimum is
~0.02 rad; at the shared 0.1 default it returns 5.6e-4 where 0.02 returns
2.3e-6. So the one default is four times too fine for split-step and five times
too coarse for RK4. It also means RK4 at its default is worse than split-step
at *any* step, for six times the cost: split-step at 0.4 matches RK4 at 0.05 to
within 2% of error and runs 42x faster.

**It does not generalise, and shipping it broke an example.** The sweep above
varied the propagation distance sixteenfold and never varied the *physics*.
`examples/fig2_turbulence.py` carries `KP_REF = 2 * np.pi * 5e3` — spectral content of its
own — and aliases far below the pi-per-step cap that the criterion is written
against:

| phase/step | steps | max abs A | rel. error |
|---|---|---|---|
| 0.400 | 333 | 3034 | **1.401** |
| 0.100 | 1331 | 2860 | 0.115 |
| 0.010 | 13310 | 2853 | 0.027 |

A cliff, not a slope: 11% error becomes 140%, with the peak amplitude and the
total power both visibly wrong. `DEFAULT_PHASE_PER_STEP` is back to 0.1. The
adaptive floor went with it — a controller stopped at 0.4 rad on this problem
would report success at 140% error, which is worse than a slow run.

`RK4_PHASE_PER_STEP` stays at 0.02: that change makes the step *finer*, and
error that only falls is safe to ship.

**What a step criterion would have to measure.** The phase per step counts the
potential and the interaction, on the reasoning that split-step applies the
linear part exactly. True for a linear problem, but the splitting error goes
as the commutator of the two parts, and a field with high-k content has a large
one at a nonlinear phase per step that looks modest. Adding the kinetic rate
does not fix it — here it is 70 against an interaction of 531. The quantity
that predicts the cliff is spectral headroom, which nothing currently measures.

The rest of that batch was kept, and the consequences it had to handle:

- **The adaptive controller is held to a band**, `[optimum, 2 × optimum]`, in
  complex64. Its own error estimate goes blind above ~0.8 rad — one step and
  two halves then differ by round-off rather than by splitting error, which
  reads as "no error" and doubles the step until the answer is unrecognisable.
  Starting it at the optimum without a cap returned 28% error.
- **A `min_step` below the optimum raises** rather than being honoured or
  silently ignored. Both of those are worse than saying why.
- **`DEFAULT_MIN_STEPS` binds more often**, so on short problems the step is
  set by the sampling floor rather than by the physics. That is the floor
  doing its job, but it means a test asking whether the step tracks the field
  has to propagate far enough that the phase target is what binds.

**A step that grows must still land on `z` — fixed, and it was a real bug.**
The loop divides `z` into steps before it starts, so a callback that *grows*
the step left it taking one that did not fit. A run whose step doubled
propagated 1.1e-3 for a requested 1.0e-3 and came back with a phase error to
match — 0.283 relative, with the amplitude still correct to five figures, which
is exactly the shape of wrongness nobody notices. Trimming the last step gives
2.96e-06 on the same run. It predates all of this work; a shrinking step
overshoots by at most one small step, which is why only raising the default
exposed it.

**The adaptive controller floored at the optimum — deployed.**
`adapt_delta_z_to_error` used to shrink toward an absolute `L/1e5`, which in
complex64 means shrinking past the optimum into pure round-off. A tolerance it
cannot meet therefore bought error with time, and bought a great deal of both:

| tolerance | floor | time | rel. error |
|---|---|---|---|
| 1e-6 | optimum | **18.2 ms** | **3.11e-05** |
| 1e-6 | old `L/1e5` | 32.5 ms | 3.50e-01 |
| 1e-8 | optimum | **23.2 ms** | **3.01e-05** |
| 1e-8 | old `L/1e5` | 54,178 ms | 6.57e-02 |

At 1e-8 that is **2,300x the speed and 2,200x the accuracy**. The floor is
derived from the same rate as the π-per-step cap, so it tracks a self-focusing
beam rather than being a fixed distance. An explicit `min_step` still wins:
naming one is deliberate, often for sampling.

**Yoshida for complex128 — deployed.** Three Strang sub-steps composed to
O(dz⁴) for three transform pairs, built out of the existing step. In complex64
it buys nothing, for the reason above, and warns. In complex128 the round-off
floor is gone and it dominates outright, measured at 256²:

| | rad/step | time | rel. error |
|---|---|---|---|
| yoshida | 0.8 | **31 ms** | 1.08e-09 |
| strang | 0.005 | 1202 ms | 1.19e-09 |

**38x the speed at equal accuracy**, and at the coarse end still 2x faster and
65x more accurate than Strang's nearest point. Below ~1e-10 the table stops
resolving it — that is the reference's own floor, not Yoshida's.

Rerun on 2026-12-08 at 3f8a5db8
(`benchmarks/work_precision.py --backends CPU --field complex128`, best of
three, M3 Max): the errors are unchanged, 1.08e-09 for Yoshida at 0.8 rad and
1.19e-09 for Strang at 0.005 rad, and the times are not, 9.2 ms against
278.0 ms: 30 times. Yoshida at 0.4 rad reads 3.06e-11, under the reference's
own self-consistency (2.38e-10), which that row therefore does not resolve.

The earlier entry here rejected higher-order splitting outright. That was right
about complex64 and wrong to stop there: the argument reverses entirely with
the round-off floor removed, which is the whole reason the scheme is keyed to
the float width rather than offered as a default.

**`NLSE_3d` merges its Strang half steps — deployed** (2026-11-28). It never
did: the merge declined for a solver with an `omega`, meant for a Rabi
coupling, and `NLSE_3d` calls its frequency grid `omega`. The coupled solvers
opt out by their class flag, so the check is gone. Merged against unmerged,
same process, interleaved, slope between 20 and 60 steps, 5 rounds, complex64,
lossy saturable medium (`benchmarks/strang_merge_3d.py`; M3 Max, numpy 2.4.6,
scipy 1.18.0, numba 0.66.0, mlx 0.32.0, pyopencl 2026.1.2; CUPY on an RTX
3050, CuPy 14.2.0, repeated three times at 128³ and twice at 256²×64 with
ratios within 0.01):

:::{figure} img/charts/strang-merge-3d.svg
:alt: Bar chart of the table below: NLSE_3d's Strang step unmerged and merged on each backend at 128³ and 256²×64.

NLSE_3d, complex64, lossy saturable medium, slope between 20 and 60 steps over 5 rounds: unmerged hatched, merged solid. CPU, MLX and CL on the M3 Max, CUPY on the RTX 3050.
:::

<details>
<summary>The numbers</summary>

<!-- chart: strang-merge-3d -->

| backend | grid | unmerged | merged | ratio |
|---|---|---|---|---|
| CPU | 128³ | 4.44 ms | 3.59 ms | 0.81 |
| CPU | 256²×64 | 8.97 ms | 6.97 ms | 0.78 |
| MLX | 128³ | 1.21 ms | 1.10 ms | 0.91 |
| MLX | 256²×64 | 2.84 ms | 2.71 ms | 0.96 |
| CL | 128³ | 1.61 ms | 0.91 ms | 0.57 |
| CL | 256²×64 | 2.06 ms | 1.31 ms | 0.64 |
| CUPY | 128³ | 1.38 ms | 1.22 ms | 0.88 |
| CUPY | 256²×64 | 2.78 ms | 2.46 ms | 0.89 |

</details>

The two runs differ by 3e-6 to 5e-6 of the peak after 20 steps, the rounding
of complex64. Not run on CuPy.

## Solving the lossy real-space step

Not an optimization, but it belongs with them: it is the largest change in
accuracy-per-unit-work in this file, and it was found by a benchmark.

`benchmarks/work_precision.py --problem turbulence` draws the work-precision
table for examples/fig2_turbulence.py, which is lossy (`alpha = 20` over 20 cm).
Every splitting on it converged at **first order** — Strang and Yoshida
included, both returning a drift ratio of 2.00 under step halving where their
orders are 4 and 16. Switching the loss off on the same field recovered 3.57 and
13.63, so it was the loss and not the turbulence.

**The cause.** The real-space step applies `exp(-alpha*s*dz + i*g*|A|^2*s*dz)`
with `|A|^2` read once, entering. That is the exact solution of the real-space
equation only while the step preserves `|A|^2`: a pure rotation does, loss does
not. The amplitude decays *inside* the step while the interaction keeps turning
the phase at the rate the step began with, which is a local error of O(dz^2) —
and no composition wrapped around a first-order step is better than first order,
however many sub-steps it takes.

**The fix.** Two exact facts. With `y = |A|^2`, `s(y) = 1/(1 + y/Isat)` and
`u = 2*alpha*dz`, `dy/dz = -2*alpha*s*y` and `dphi/dz = g*y*s` give
`dphi/dy = -g/(2*alpha)`, so the phase over a step is
`(g/(2*alpha))*(y0 - y_end)` whatever the saturation does in between, and
`y_end` is fixed by `ln y + y/Isat` falling by `u`. The kernels solve for
`P = (1 - y_end/y0)/u` with three passes of a fixed-point iteration -- about 18
flops and a sqrt, no transcendentals -- and apply `g*y0*P*dz` for the phase and
`sqrt(1 - P*u)` for the amplitude. See `loss_factor` in native/cpu/kernels_math.h.

At `u = 0` the iteration returns `sat` and the amplitude factor is exactly 1, so
**a lossless run is unchanged to the bit** and takes the same branch it always
did. `profile_backends.py --baseline HEAD` finds no lossless cell slower beyond
this machine's scatter.

That last sentence held on the backends that branch at runtime and **not on
MLX**, where both arms of an `mx.where` are evaluated and a lossless step came
out 1.45x slower. Fixed by compiling a lossless graph — see *MLX (Metal)*.
The lesson generalizes past this change: "the branch is not taken" is a
statement about C-like backends, and on a graph backend it has to be measured
rather than argued.

**What it bought**, on the turbulence problem at 256², complex128, against an
RK4 reference self-consistent to 3e-11 (`--problem turbulence --field
complex128`):

| method | best error before | best error after | at matched cost |
|---|---|---|---|
| lie | 4.05e-3 | 3.42e-3 | 1.2x |
| strang | 1.35e-3 | **1.96e-5** | **69x** |
| yoshida | 8.82e-3 | **1.26e-6** | **7000x** |
| RK4 | 5.08e-10 | 5.08e-10 | unchanged, as it must be |

Yoshida floors at ~1.3e-6 there, which is not its own error: the splittings are
scored against a reference built by a different method, so on a chaotic problem
the floor is where uncorrelated round-off amplification lands. The RK4 rows are
scored against RK4 and see their own round-off instead, which is why they go
lower. That is a property of the table, not of the methods.

The splittings were 14x behind RK4 at matched accuracy on this problem and are
now within ~1.5x of it.

**What it cost.** Sequential rather than interleaved, so read these as
approximate: on a lossy run at 256², roughly +16% per step for Lie and +25% for
Yoshida (the extra flops in a kernel that is already transcendental-bound), and
~11% *faster* for Strang, because merging its touching half steps is now valid
with loss and saves a nonlinear application per step. Against 69x and 7000x in
accuracy, none of that is a trade.

**Measured again with the interleaved guard** (2026-08-01), `--alpha 20`
against `--alpha 0` on the same revision, which is what `--alpha` was added to
`profile_backends.py` for. The +16% does not survive it on the backends that
branch at runtime:

| backend | cost of the solved step | scatter |
|---|---|---|
| CUPY | **nothing measurable** (0.106 → 0.106 ms at 512²) | 0.7–2.7% |
| CL | nothing measurable | 1.4–4.7% |
| CPU | ~9% at 512² | 2.3% |
| MLX | ~1.5x, **since fixed to ~1.05x** | 5–7% |

The CPU figure is the only one near the original estimate, and it is under the
10% floor the guard reports against. MLX was the outlier for the reason in
*MLX (Metal)* — it cannot branch per element, and `mx.compile` would not fuse
the iteration — and a hand-written Metal kernel has since brought it back in
line with the rest. So the solved step is now free on every backend, which
makes the accuracy it buys unpriced rather than cheap.

**Where it does not reach.** The identity holds for one decay channel and a real
potential. An absorbing (complex) potential is a second channel and is still
applied frozen, so it still costs the order — and still blocks the Strang merge.
Two components decaying at their own rates do not give `dphi/dy = const`
either: they take the step of [the next entry](#solving-the-coupled-lossy-step).

**A ceiling came with it.** The iteration is a contraction only while the step
takes out a small fraction of the intensity, and past `u ~ 1` it diverges and
returns a *larger* field than it was given. `LOSS_PER_STEP_LIMIT` caps a
propagation at `u <= 0.05`, and the kernels fall back to the frozen step above
`u = 0.1` so that a kernel called directly cannot amplify either.

**Where this has actually been run.** Everything above — this entry, the
propagator fusion, and the potential-width fix — was written and measured on an
**RTX 3050 box with CPU, CUPY and OpenCL**, not on the Mac the rest of this file
is written from. That matters twice over.

The numbers are that machine's. Its OpenCL is NVIDIA's and has fp64; Apple's has
neither the doubles nor the dispatch cost, so no CL figure here transfers.

The MLX kernels were written by transcription and **could not be run at all**.
That is not a small caveat: the first Mac run of this work failed 52 tests, 49 of
them one line of numpy dtype introspection in a shared code path (see *MLX
(Metal)* above), and the other three tests of mine that assumed a backend has
double precision. All four are fixed; none of the four is verified on Metal.
Anyone picking this up on a Mac should run the suite first and treat a green run
as the first evidence that the MLX side of it works.

**Answered on an M3 Max, 2026-08-01.** The suite is green there (1199 passed).
The two questions this paragraph left open are now measured, and the second
one's answer was no: `mx.compile` does **not** fold the extra iteration in for
free. It cost a lossless run 1.45x, which is a regression the NVIDIA guard
could not see, and it costs a lossy MLX step ~1.5x where CPU and CL pay
nothing measurable. Both are written up under *MLX (Metal)*; the lossless half
is fixed and pinned by a test, the lossy half stands.

### Solving the coupled lossy step

**Deployed**, 2026-12-22, every backend. `CNLSE`, `CNLSE_1d` and `DDGPE` read
both intensities frozen at the step's start until this change, so with a loss
every splitting of theirs was first order.

**Method.** The two intensities decay on one clock, the integral of the shared
saturation, which leaves one scalar equation for its mean P over the step
([Loss and the order of a
splitting](numerical_methods.md#loss-and-the-order-of-a-splitting)). The guess
`P = s (1 + s^2 (x1 u1 + x2 u2) / 2)`, `x = I/Isat`, `u = 2 alpha dz`, is exact to
first order in u; one Newton pass, with the inverse of its slope expanded to
first order, leaves an error in u^4 without a division. `u` is at most 0.05 / 2
in a run, and past 0.1 a kernel called directly freezes the step, as the scalar
one does. Without loss the old path runs: the lossless CPU runs that do not merge
keep their bits (`complex64` and `complex128`, with and without a potential and a
Rabi coupling).

**Errors.** Relative L2 distance to 512 Yoshida steps, `CNLSE`, 32²,
`complex128`, CPU, alpha 20 and 7 1/m over 1 cm, 16 / 32 / 64 steps:

| medium | splitting | frozen | solved | ratio at the last halving |
|---|---|---|---|---|
| no saturation | Lie | 3.4e-2 / 1.7e-2 / 8.3e-3 | 7.5e-4 / 3.4e-4 / 1.7e-4 | 2.0 to 2.0 |
| no saturation | Strang | 1.6e-2 / 8.3e-3 / 4.1e-3 | 1.8e-4 / 4.2e-5 / 1.0e-5 | 2.0 to 4.1 |
| no saturation | Yoshida | 1.0e-1 / 5.4e-2 / 2.7e-2 | 4.7e-6 / 3.6e-7 / 2.2e-8 | 2.0 to 16.3 |
| Isat 5e4 W/m² | Lie | 2.9e-3 / 1.5e-3 / 7.3e-4 | 7.3e-4 / 3.7e-4 / 1.8e-4 | 2.0 to 2.0 |
| Isat 5e4 W/m² | Strang | 1.4e-3 / 7.2e-4 / 3.6e-4 | 1.0e-5 / 2.5e-6 / 6.4e-7 | 2.0 to 4.0 |
| Isat 5e4 W/m² | Yoshida | 9.5e-3 / 4.7e-3 / 2.4e-3 | 1.1e-8 / 6.6e-10 / 4.1e-11 | 2.0 to 16.0 |

An undriven `DDGPE` (64², losses 0.1 and 0.2 1/ps, 1 ps in 128 steps) goes from
5.4e-4 to 3.6e-8 under Yoshida, fourth order again; its Strang error was already
the splitting's own (4.9e-5, now 5.8e-5).

**The halves merge.** A Strang run of `CNLSE` or `CNLSE_1d` with no callback, no
Rabi coupling and no complex potential takes one real-space step between two
linear ones, as `NLSE` does. The solved step makes that exact with a loss: two
steps of dz/2 are one of dz. `DDGPE` never merges, its drive standing between the
halves.

**What it costs and saves.** ms a step at 1024², `complex64`, medians of 5
interleaved rounds; "series" is the step of the entry below, measured against
the solved one in a second A/B:

| case | M3 Max CPU, solved / frozen | with the series | M3 Max OpenCL | with the series | RTX 3050 CUPY | with the series |
|---|---|---|---|---|---|---|
| no loss, Lie | 2.147 / 2.022 = 1.06 | x 0.99 | 0.322 / 0.304 = 1.06 | x 0.96 | 0.591 / 0.571 = 1.04 | x 1.00 |
| no loss, Strang | 1.962 / 2.517 = 0.78 | x 1.00 | 0.324 / 0.305 = 1.06 | x 0.97 | 0.583 / 0.572 = 1.02 | x 1.00 |
| loss, Lie | 2.469 / 1.900 = 1.30 | x 0.92 | 0.323 / 0.305 = 1.06 | x 0.97 | 0.601 / 0.572 = 1.05 | x 0.98 |
| loss, Strang | 2.489 / 2.508 = 0.99 | x 0.93 | 1.00 | x 0.97 | 0.601 / 0.609 = 0.99 | x 0.98 |
| loss, Rabi, Strang | 4.054 / 2.877 = 1.41 | x 0.95 | 0.378 / 0.324 = 1.17 | x 0.94 | 0.675 / 0.613 = 1.10 | x 0.95 |
| `DDGPE`, Strang | 6.544 / 6.740 = 0.97 | x 1.00 | 0.305 / 0.259 = 1.18 | x 0.89 | 0.460 / 0.448 = 1.03 | x 0.99 |

NVIDIA's OpenCL (RTX 3050, 4 rounds), the solved step to the series, 1024² and
2048²: loss, Lie 0.612 to 0.594 and 2.77 to 2.58 ms; loss, Strang 0.611 to 0.595 and
2.64 to 2.56; `NLSE` with loss 0.164 to 0.154 and 0.705 to 0.672; `DDGPE` 0.440 to
0.455 and 1.83 to 1.78. Loss with a Rabi coupling, Strang, went from 1.180 to 0.662
and 5.26 to 2.93: the solved step alone was twice CUPY's there, for a reason not
looked into.

At 2048² the CPU's lossy Lie step costs 1.16 times the frozen one, and 1.33
with a Rabi coupling, before the series takes 6 % of each back. The solved step
was taken without a switch: its error is 4 to 50 times smaller under Lie, 90
times or more under Strang and Yoshida (the table above).

**Rejected.** A constant `dphi/dy`, as in the scalar step: it needs one decay
rate. Solving the complex potential's step too: its decay does not follow the
saturation, so the clock is not shared.

**Both lossy steps from their series in u (2026-12-22).** CPU kernels. `u = 2 alpha dz`, `s` the starting saturation, `m_k = x1 u1^k + x2 u2^k`, `a = s^2 m1/2`, `b = s^3 m2/6`, `c = s^4 m3/24`, `w = s u`:
a pair takes `P = s (1 + a + (2a^2 - b) + (5a^3 - 5ab + c))`, one field `P = s (1 + s w (-1/2 + w (s/2 - 1/3) + w^2 (-1/4 + s (5/6 - 5s/8))))`.
Largest relative error of P (x1, x2 in 0..100, loss ratios -1..1, double): one field 4.43e-5 -> 8.6e-7 at u = 0.1, 2.3e-6 -> 5.3e-8 at 0.05; pair 1.31e-7 and 8.2e-9, unchanged; pair's amplitude 4.3e-8 -> 4.5e-9 at 0.1.
The CUDA, OpenCL and Metal kernels take the same series from one shared header, `NLSE/kernels/shared_source/loss_series.h`. On the CPU, `sqrt(1 - z) - 1` became a polynomial in `z` too.
ns an element, before -> after; one thread, 4096 points in cache, best of 15, M3 Max NEON and Ryzen 3 4100 AVX2:

| | M3 Max c64 | M3 Max c128 | Ryzen c64 | Ryzen c128 |
|---|---|---|---|---|
| one of a pair | 3.20 -> 1.96 | 7.39 -> 5.67 | 2.72 -> 2.29 | 5.87 -> 5.09 |
| single field | 2.22 -> 1.50 | 4.99 -> 3.41 | 2.54 -> 1.85 | 5.49 -> 4.27 |
| (lossless pair) | 1.02 | 2.56 | 1.27 | 3.10 |
| (lossless single) | 0.96 | 2.36 | 1.30 | 3.32 |

Whole steps, ms before -> after at 1024² / 2048², `complex64`, medians of 5
interleaved rounds:

| case | M3 Max CPU | M3 Max OpenCL | RTX 3050 CUPY, 1024² |
|---|---|---|---|
| `NLSE` Lie, loss | 0.710 -> 0.639 / 2.636 -> 2.385 | 0.113 -> 0.105 / 0.457 -> 0.419 | 0.168 -> 0.152 |
| `NLSE` Lie, no loss | 0.578 -> 0.580 / 2.113 -> 2.180 (ranges overlap) | 0.113 -> 0.105 / 0.457 -> 0.414 | 0.180 -> 0.152 |
| `CNLSE` Lie, loss | 2.350 -> 2.169 / 9.659 -> 9.089 | 0.318 -> 0.307 / 1.562 -> 1.501 | 0.589 -> 0.577 |
| `CNLSE` Strang, loss, Rabi | 3.618 -> 3.452 / 14.84 -> 13.89 | 0.359 -> 0.338 / 1.784 -> 1.664 | 0.650 -> 0.620 |
| `DDGPE` Strang | 6.310 -> 6.306 / 23.51 -> 23.29 | 0.288 -> 0.257 / 1.224 -> 1.130 | 0.450 -> 0.447 |

On OpenCL and CUDA a step without loss gains as well: the solve was compiled
into its kernel and kept registers busy. The native Metal step does not move (M3
Max, the same cases: 0.99 to 1.01 of the time before at 1024², 0.96 to 1.00 at
2048²). CUPY's times at 2048² spread too far for a figure.

## Cross-cutting

**Propagator caching — deployed.** Linear propagators are cached by
`(grid_size, delta_z, k, precision)`. Rebuilt when an adaptive callback moves
the step.

**Propagator fused with its normalization — deployed** (`8d5fa30`). The
inverse transform's `1/N` is folded into the propagator once at build time
rather than applied per step. Backends that can skip the normalization declare
`supports_unnormalized_ifft`; on scipy that is `norm="forward"`, verified
elementwise against pyfftw's `normalise_idft=False`.

**Deployed: a batched parameter keeps the device rates** (2026-11-29). Any
parameter with a value per simulation (`n2`, `Isat`, `alpha`) sent
`_energy_rates` to the host: the field copied back and a numpy FFT of every
member. The device path already reduced `g` and the loss with `max` on the
host; only `Isat` was read as a float, so a batched one is now stretched to
the field's shape on the device (uncached: it is not in the cache key, and
pyopencl does not broadcast). An `Isat` with more simulations than the
field (MLX broadcasts the field up to it) still takes the host path. The rates
are the host's (a test per batched parameter and backend,
`tests/solvers/test_energy_rates.py`).

One reduction of a batched `n2`, median of 7 after one warm call
(a script not kept, `NLSE`, complex64,
Gaussian beam), before and after:

| backend | 2048², B 4 | 4096², B 4 | 4096², unbatched |
|---|---|---|---|
| MLX | 348.9 → 29.6 ms | 1701 → 107.1 ms | 29.9 → 28.7 ms |
| OpenCL | 354.4 → 25.0 ms | 1823 → 106.3 ms | 26.0 → 24.6 ms |
| CPU | 339.8 → 50.4 ms | 1709 → 216.0 ms | 53.6 → 53.3 ms |

M3 Max, macOS 27.2.1, MLX 0.32.0, PyOpenCL 2026.1.2, scipy 1.18.0, numpy
2.4.6; load 4.8-7.4. CuPy was not timed. `CNLSE` still brings the field back
for its per-component rates.

**Kernel twins generated, not written — deployed.** `kernels/templating.py`
generates the no-V / real-V / complex-V variants from one VBLOCK-marked kernel,
shared between the OpenCL and CUDA C sources, guarded by
`tests/backends/test_kernel_templating.py`.

**The audit fixes cost no step time — measured** (2026-11-26).
`profile_backends.py --baseline 38a8704 --rounds 4`, complex64, lossless, NLSE
and CNLSE, split step and RK4 at 1024² and 2048²: 4.1.0 (`38a8704`) against
`4ac2bb2`. No cell is slower by more than it moved between rounds of the same
code.

| | NLSE | CNLSE | moved between rounds |
|---|---|---|---|
| CUPY, RTX 3050 | 1.00x | 1.00–1.01x | 0.1–1% |
| MLX, M3 Max | 1.00x | 0.99–1.00x | 0.4–4.6% |
| CPU, M3 Max | 0.99–1.06x | 0.96–1.04x | 2.7–13.9% |

RK4, in ms per step, 1024² then 2048²: CUPY 2.439 → 2.444 and 9.869 → 9.887
(NLSE), 4.855 → 4.892 and 19.836 → 19.916 (CNLSE); MLX 1.594 → 1.600 and
8.779 → 8.786 (NLSE), 6.219 → 6.213 and 27.745 → 27.735 (CNLSE). The CNLSE
cell at 1024² on CUPY is +0.8% here and was +0.4% in an earlier campaign
(4.856 → 4.877): under what that box resolves, and the only cell that leaned
the same way twice.

**The tool timed more steps than it asked for — fixed.** Two cases, both the
solver lowering the step it was given. Split-step at 1024² and above: the
limit at the tool's window is 6.19e-5 m at 1024² and falls as 1/N², so
`DELTA_Z = 1e-4` became 5.57e-5 and a cell ran 1.79 steps per step asked (7.18
at 2048² before the step shrank with the grid). Both revisions lower alike,
so the ratios above stand, but a split-step "ms per step" from this tool at
1024² or above is per step asked, not per step taken: the split-step figures
behind the table are not quoted for that reason. RK4 at 2048²: 4.1.0 took
the step asked and returned NaN, its successor bounds the step and took 2.56
times as many, which read as "2.56x slower". `step_for` now shrinks the step
as `(512/N)²` past 512², under both limits: no cell of NLSE, CNLSE or NLSE_1d
from 256 to 2048 has its step lowered, on either revision.
`trace_solvers.py` and `propagator_fusion.py` asked 1e-4 at every size until
2026-11-28: both take `step_for`'s step now and raise if the solver lowers it.
The fusion table further down is from 2026-07-31, before the dispersion limit
(2026-08-04, `d28d9aa`), so its figures are per step taken: the fixed tool
reads 0.126, 0.557 and 2.242 ms unfused at 512², 1024² and 2048² on the same
box, against that table's 0.125, 0.556 and 2.269.

**A call costs less than in 4.1.0, and is still worth many steps — measured**
(2026-11-26). One `out_field` call of one step asked, on a solver that has
run before, CUPY on the RTX 3050, complex64, fastest of 7 calls in 3
alternating rounds:

| 2048² | 4.1.0 | `4ac2bb2` |
|---|---|---|
| NLSE split step | 93.3 ms | 37.7 ms |
| NLSE split step, `V` set | 107.5 ms | 57.1 ms |
| NLSE split step, default step | 133.3 ms | 56.2 ms |
| NLSE RK4 | 102.9 ms | 54.4 ms |
| CNLSE split step | 170.1 ms | 109.8 ms |
| CNLSE RK4 | 234.9 ms | 181.3 ms |

All 48 cells (512² too, both solvers, cut and whole runs) are at 0.40–0.98x.
A split step taken at 2048² is about 1.95 ms there (13.97 ms per step asked,
7.18 taken), so the NLSE call is still worth about 19 steps. What it is made
of is not broken down yet.

### A new step is built from its axis factors (2026-12-21)

**Problem.** A step size not in the cache cost a full-grid complex128 `expm1` on
the host, then an upload: 57 ms at 2048² on the M3 Max against a step of 1 ms,
paid at every change of an adaptive run. The operator behind it was written three
times a solver (full grid, eigenvalues for the limits, axis factors for the fused
passes), the last two checked against the first at each construction.

**Change.** A solver gives one rate per axis (`_axis_rates`), and the grid, the
limits and the factors are read from it. A new step takes one exponential per
axis, and `P - 1 = (r[y] + u[x]) s[x]` is multiplied out on the device: in
complex128 on CUDA, in double precision and rounded once on an OpenCL device that
has it, in `float32` on Apple's OpenCL and on MLX, in complex128 slabs of 16 rows
on the CPU (`libnlse_cpu`). An operator that does not split takes the old path.

**Numbers**, complex64 Lie, 60 steps, best of 3, ms a new step beyond a step at a
known size:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CUPY, RTX 3050 | 38.4 → 0.59 | 165.8 → 1.04 | |
| CL, RTX 3050 | 38.3 → 5.04 | 163.1 → 18.9 | |
| MLX, M3 Max | 14.2 → 0.12 | 56.7 → 0.32 | 1.79 |
| CL, M3 Max | 15.1 → 3.23 | 59.6 → 12.0 | 32.9 |
| CPU, M3 Max | 14.6 → 2.86 | 59.5 → 9.16 | 21.3 |

The CL and CPU cells are one queued run each, from before the grid was multiplied
out in OpenCL and in the native library. On MLX the grid's evaluation is
started and not waited for: an adaptive step takes 3.34 ms at 2048² against 3.77
with a lazy graph and 5.74 with a wait (loaded machine). A new solver no longer
builds the full grid to check its factors: 21 ms less at 2048², 84 ms at 4096².

### A call's work around its steps (2026-12-21)

**Problem.** One `out_field` call of one step cost many steps: the field was
normalized on the host, copied in and out, and the propagator folded with `1/N`
again at each call.

**Change.** The field is scaled where it is, in one pass; the last run's folded
propagator is kept; the step limit reads the peak without a transform; MLX hands
its result over without a copy.

**Numbers**, one-step call, complex64, M3 Max, ms, prototype of the same change:
MLX 5.36 → 1.65 at 1024² and 16.52 → 3.34 at 2048², CL 8.67 → 3.43 and 25.19 →
7.67, CPU 5.42 → 3 and 22.05 → 8.6. A complex64 field is no longer normalized bit
for bit as in 6.0.1: 1.5e-7 of the peak at most. A complex64 field of subnormal
values (1e-40) is flushed to zero on the GPUs.

### A real potential stays on the device (2026-12-22)

**Problem.** A run with a real potential copied it back to the host to take its
real part and its magnitude for the step limits, then sent the result to the
device again: more than the rest of a one-step call.

**Change.** Both are taken where the potential is. A pair's two potentials are
stacked on the device, and one shared by a batch is spread there
(`_component_potentials`, `_built_on_device`). A pair whose potentials differ in
shape still goes through the host; so did a complex potential and RK4's limit,
until the next entry.

**Numbers**, fixed cost of a call, `complex64`, split step, RTX 3050, ms (the
pairs: medians of 3 interleaved runs):

| run | grid | before | after | without V |
|---|---|---|---|---|
| CUPY, one field | 1024² | 10.10 | 5.83 | |
| CUPY, one field | 2048² | 39.29 | 21.77 | 16.34 |
| OpenCL, one field | 2048² | 37.53 | 23.39 | |
| CUPY, a pair | 2048² | 90.90 | 37.69 | 31.95 |
| OpenCL, a pair | 2048² | 85.84 | 42.29 | 31.66 |

The steps themselves take the same time.

### A complex potential and RK4's limit stay on the device (2026-12-22)

**Problem.** The entry above left three reads on the host: a complex potential's
two parts for the step limits, the search for gain in its imaginary part, and
the largest `|V|` RK4's limit takes.

**Change.** Each is a peak over the grid, reduced where the potential is by the
kernel that reads the field's intensity moments (`_member_peak`). Gain is the
peak of `|loss| - loss`, zero but where the loss is negative; a NaN counts as
gain. `NLSE_radial` still reduces its potential on the host: its grid is one
line.

**Numbers**, fixed cost of a call, `complex64`, RTX 3050, ms (lowest of 3
interleaved runs, the host being loaded in some):

| run | grid | before | after |
|---|---|---|---|
| CUPY, complex potential | 1024² | 16.5 | 7.4 |
| CUPY, complex potential | 2048² | 78.9 | 31.1 |
| CUPY, a pair, complex potentials | 2048² | 154.0 | 47.1 |
| CUPY, RK4, real potential | 2048² | 32.9 | 23.2 |
| OpenCL, complex potential | 2048² | 82.8 | 36.3 |
| OpenCL, RK4, real potential | 2048² | 44.5 | 30.2 |

The steps take the same time.

### The step in force builds its grid when read (2026-12-22)

Each new step built a grid and its 1/N twin that the fused passes never read.
It now holds the factors, and builds the grid at the first read. Propagators
held after three step sizes at 4096², complex64 (M3 Max): MLX 512 to 0.4 MiB,
OpenCL 640 to 384 MiB, whose last, shorter step still reads its grid.

### An adapted step reads the field once, on the device (2026-12-22)

`adapt_delta_z` asks two things of the field at each call: its peak interaction
rate, for the step's cap, and its three energy rates, for the step. Each came
from a reduction of its own, and a coupled field was copied to the host for the
first.

- **One reduction.** `intensity_moments` holds the peak beside the sums, so the
  scalar solvers take both answers from one launch.
- **The pair's peak on the device.** The coupled rate, max(|g11| I1 + |g12| I2,
  |g21| I1 + |g22| I2) / (1 + I1/Isat1 + I2/Isat2), need not peak where either
  intensity does, so no moment gives it: `pair_peak` reduces it point by point,
  with the moments' 64 groups a member, and a batch and its members alone agree
  to the bit. The GPUs carry the rate's square root, scaled by the point's
  largest part, so |A|² may leave float32's range. They are within 2.1e-7 of the
  float64 host result, the CPU within 4.1e-16. The RK4 limit reads it too. At
  1024² `complex64` on the M3 Max: 4.7 to 0.93 ms on MLX, 5.9 to 1.0 on OpenCL,
  4.4 to 0.44 on the CPU.
- **The propagator from its factors.** A new step size uploads one factor an
  axis, and the grid is built only where a kernel reads it.
- **Small OpenCL uploads.** PyOpenCL's `to_device` waited 0.72 ms on the M3 Max
  for a factor of 8 KB, behind the work in the queue. Where the device shares the
  host's memory, an array of 8 MB or less goes in at the buffer's creation, which
  copies it at once ([`CL_MEM_COPY_HOST_PTR`](https://registry.khronos.org/OpenCL/sdk/3.0/docs/man/html/clCreateBuffer.html)):
  0.010 to 0.015 ms. On the RTX 3050 creation was no faster (0.25 against 0.21 ms
  for 8 KB, 68 to 70 against 23 for 128 MB), so `to_device` stays there.

**Result.** `adapt_delta_z` called every step at 1024², `complex64`, on the
M3 Max, ms a step, median of three runs, the two versions one after the other:

| solver | backend | 6.0.1 | now | gain |
|---|---|---|---|---|
| `NLSE` | MLX | 0.886 | 0.693 | 1.28x |
| `NLSE` | OpenCL | 1.475 | 0.763 | 1.93x |
| `NLSE` | CPU | 1.158 | 1.041 | 1.11x |
| `CNLSE` | MLX | 7.346 | 1.412 | 5.20x |
| `CNLSE` | OpenCL | 9.751 | 1.822 | 5.35x |
| `CNLSE` | CPU | 7.730 | 2.708 | 2.85x |

The same case on the RTX 3050 and its Ryzen 3 4100, median of two rounds of three.
The two versions do not take the same steps: with the split step's limit in closed
form (next section) a step covers 4.6 of the steps asked for on `NLSE` and 5.7 on
`CNLSE`, 2.5 before. Hence the last column, the time over the same distance:

| solver | backend | 6.0.1, ms a step | now | gain a step | gain a distance |
|---|---|---|---|---|---|
| `NLSE` | CUPY | 0.732 | 0.918 | 0.80x | 1.49x |
| `NLSE` | OpenCL | 1.141 | 1.117 | 1.02x | 1.88x |
| `NLSE` | CPU | 5.530 | 4.026 | 1.37x | 2.59x |
| `CNLSE` | CUPY | 31.85 | 2.232 | 14.3x | 32.7x |
| `CNLSE` | OpenCL | 30.62 | 3.509 | 8.73x | 20.1x |
| `CNLSE` | CPU | 41.91 | 12.40 | 3.38x | 7.78x |

On the M3 Max the gains over a distance are 2.4, 3.6 and 2.4 times for `NLSE` (MLX,
OpenCL, CPU) and 12, 12 and 6.6 for `CNLSE`. A step of `NLSE` on CUPY takes longer
than before: part of it is the grid's increment factors, about 0.09 ms, built for
every step size and read by no pass of one axis.

### A trial steps as a run does (2026-12-22)

`adapt_delta_z_to_error` marches a copy of the field twice, one step and two halves,
and `NonlocalChi` carries one to a slab's middle. Both went through a Python loop that
made the same kernel calls whatever the backend's tuner had picked for the run. They now
hand their steps to the backend as a segment, as `out_field` does, so a trial takes the
fused passes, the native Metal step or the CPU's blocked one.

**Numbers.** One error measurement (three steps and the comparison), `complex64`, M3 Max,
ms, median of three interleaved rounds:

| grid | MLX | OpenCL | CPU |
|---|---|---|---|
| 64² | 1.07 → 1.64 | 1.32 → 1.34 | 0.22 → 0.23 |
| 256² | 1.25 → 1.80 | 1.50 → 1.61 | 0.57 → 0.53 |
| 1024² | 4.05 → 3.70 | 3.36 → 3.37 | 4.78 → 4.79 |
| 2048² | 38.7 → 28.7 | not timed | 49.3 → 46.7 |

On MLX a measurement is now three native segments instead of one lazy evaluation, 0.55 ms
more whatever the grid. It is kept on small grids too: one path, and the grids of use are
1024² and up.

Vapour runs, each stage waited for, median of three rounds: on MLX the carries of a
one-beam run take 82 → 20 ms at 1024² and 11.8 → 8.2 at 512², those of a radial run of
101 slabs 127 → 83. A whole run hardly moves, the solve being most of it: 0.82 → 0.83 s
for the 512² one, 0.295 → 0.288 s for the radial one, 0.364 → 0.370 s for that on the CPU.

### The split step's limit in closed form (2026-12-22)

**Problem.** The limit of 1 rad of linear phase at the grid's corner set the step
on fine grids, not the interaction: `examples/cnlse.py` took 12,586 steps of 0.02
rad of nonlinear phase. It also missed the Rabi coupling: at `omega` three times
the grid's fastest dispersion rate `CNLSE` was unstable at its own default step.

**The threshold.** A plane wave is stable while `phi + 2 atan(theta) + omega dz <
pi`, `phi` the linear and `theta` the nonlinear phase of a step ([Weideman and
Herbst 1986](https://doi.org/10.1137/0723033)). The first `phi` that grows, found
by scanning, against that form: 3.2/3.07, 2.7/2.62 and 1.9/1.85 rad on `NLSE`,
3.1/3.04, 2.5/2.43 and 1.7/1.60 on `CNLSE`. Vortices at 256² stay clean at 3.0
rad, are off by 1.8e-3 at 3.1 and are destroyed at 3.3. The 1.3 to 1.6 rad of
4.1.0 does not reproduce.

**Change.** The limit solves `linear dz + 2 atan(peak dz) = 2.5` with `peak` the
interaction rate at the brightest point of any batch member, `omega` counted in
the linear rate. Runs with gain or a drive also keep 1 rad, their density rising
after the step is settled; loss is gain on a backward run. A first version on the
mean rate blew up on a batch with one member 24 times brighter.

**What it costs.** Up to 2.5 times fewer steps, and their step error, after 40
nonlinear lengths: Lie 1.0e-4 → 3.6e-4 and Strang 7.8e-6 → 4.1e-5 on vortices, Lie
6e-3 → 3e-2 on a strongly uneven 1D fluid. The accuracy target (0.1 rad of
interaction phase) is unchanged. `DDGPE` counts `omega` under 1 rad: 0.176 → 0.070
ps at a detuning of 5.11 and a coupling of 7.75 /ps. Yoshida's threshold is not
lower than Lie's (3.2, 2.6, 2.1), so dividing by its span is on the safe side.

### A non-local Strang run merges its half steps (2026-12-23)

**Problem.** A Strang run with a non-local response took both half steps in every step,
each with a smoothing of the intensity of its own: 1.6 to 1.8 times a Lie step.

**Change.** Without a callback, the touching half steps of consecutive steps are one step,
as in a local run. That is exact where the loss scales the whole intensity by one number,
the smoothed one with it: no loss, or one that neither saturates nor varies over the grid
(`NLSE._decays_uniformly`). Any other lossy non-local run keeps its half steps apart.

**Numbers.** ms a Strang step, half steps apart → merged, `complex64`, uniform loss, no
saturation, no potential, no callback:

| run | grid | MLX | OpenCL | CPU | CUPY |
|---|---|---|---|---|---|
| one field | 1024² | 0.360 → 0.234, 1.54x | 0.208 → 0.206, 1.01x | 4.02 → 2.28, 1.76x | 0.379 → 0.380, 1.00x |
| one field | 2048² | 1.39 → 0.886, 1.57x | 0.876 → 0.876, 1.00x | 19.7 → 11.0, 1.79x | 1.78 → 1.80, 0.99x |
| one field | 4096² | 9.68 → 5.91, 1.64x | 5.05 → 5.04, 1.00x | 92.0 → 51.0, 1.80x | 9.25 → 9.26, 1.00x |
| two fields | 1024² | 0.681 → 0.415, 1.64x | 5.51 → 3.07, 1.80x | 10.7 → 5.92, 1.81x | 4.84 → 2.86, 1.69x |
| two fields | 2048² | 3.91 → 2.22, 1.76x | 24.1 → 13.6, 1.77x | 41.9 → 23.6, 1.78x | 19.5 → 11.6, 1.69x |
| two fields | 4096² | 21.1 → 11.9, 1.77x | 107 → 60.8, 1.76x | 187 → 103, 1.82x | 90.7 → 56.0, 1.62x |
| one field, `n2` on the grid | 1024² | not timed | not timed | not timed | 0.748 → 0.458, 1.64x |
| one field, `n2` on the grid | 2048² | not timed | not timed | not timed | 3.32 → 2.19, 1.52x |
| one field, `n2` on the grid | 4096² | not timed | not timed | not timed | 19.3 → 10.6, 1.82x |

Merged, Strang takes the time of Lie on every backend, within 5 % (13 % on the `n2` row at
4096², whose merged runs spread from 9.2 to 14.4 ms). One field on OpenCL and CUPY gains
nothing: their passes of one axis joined the half steps already, but not for two fields,
nor for a medium with `n2` on the grid. MLX, OpenCL and the CPU on an M3 Max, mean of two
processes a side, each the median of 5; CUPY on an RTX 3050, median of 5, both sides in one
process.

### DDGPE noise on the device

`DDGPE.add_noise` drew its normals on the host with numpy in float64 (CPU, CL),
with cupy in float64 (CUDA) or with `mx.random` (MLX), then added them per
component. One counter-based generator now runs where the field is:
Philox4x32-10 (Random123's), a word pair to a complex normal by Box-Muller in
`+` and `*` only, added in place with one scale per grid. The CPU kernel is in
`libnlse_cpu` (`native/cpu/noise.cpp`, its loops vectorized over blocks of 256
pairs); the others are `cl_source/noise.cl`, `cuda_source/noise.cu` and
`mlx_source/noise.metal`. None contracts a multiply-add, so every backend gives
the oracle's bits (`tests/noise_reference.py`, `tests/backends/test_noise.py`).

Host float32 draws were measured first: with the fastest numpy bit generator
(SFC64 or PCG64) they kept 76-89% of a noisy step on CPU and CL, so they were
not taken.

`add_noise` alone, and its share of a noisy step, `add_noise / (step +
add_noise)`, from `benchmarks/ddgpe_noise_share.py` (at the base, without its
`simu.seed` call): complex64, `DT=1e-4`, the step from a 5-step run with a
no-op callback, best of 5 after one warm-up, the timing lock held. Base 6ead02a. Mac:
M3 Max, 16 threads, numpy 2.4.6, mlx 0.32.0, pyopencl 2026.1.2. Box: Ryzen 3
4100 (8 threads), RTX 3050 (driver 620.70.10), numpy 2.5.5, cupy 14.2.0, GCC
16.2.1.

:::{figure} img/charts/ddgpe-noise.svg
:alt: Bar chart of the table below: add_noise's milliseconds and its share of a noisy step at the base and on the branch, per backend, grid and batch, on the Mac and the box.

add_noise at the base (6ead02a, hatched) and on the branch (solid), complex64, DT = 1e-4, best of 5: alone, and its share of a noisy step. Mac: M3 Max; box: Ryzen 3 4100 and RTX 3050.
:::

<details>
<summary>The numbers</summary>

<!-- chart: ddgpe-noise -->

| machine | backend | grid, batch | base ms | share | branch ms | share |
|---|---|---|---|---|---|---|
| Mac | CPU | 1024², 1 | 53.47 | 92% | 0.82 | 16% |
| Mac | CPU | 1024², 4 | 225.94 | 92% | 3.02 | 13% |
| Mac | CPU | 2048², 1 | 211.65 | 88% | 3.24 | 17% |
| Mac | CPU | 2048², 4 | 837.70 | 91% | 11.96 | 13% |
| Mac | CL | 1024², 1 | 55.14 | 96% | 0.97 | 29% |
| Mac | CL | 1024², 4 | 209.68 | 96% | 1.71 | 16% |
| Mac | CL | 2048², 1 | 211.32 | 96% | 1.86 | 17% |
| Mac | CL | 2048², 4 | 834.70 | 96% | 6.17 | 14% |
| Mac | MLX | 1024², 1 | 1.28 | 36% | 0.31 | 12% |
| Mac | MLX | 1024², 4 | 6.22 | 41% | 0.58 | 6% |
| Mac | MLX | 2048², 1 | 6.23 | 40% | 0.63 | 6% |
| Mac | MLX | 2048², 4 | 26.84 | 42% | 1.74 | 4% |
| Box | CPU | 1024², 1 | 96.84 | 81% | 3.72 | 14% |
| Box | CPU | 1024², 4 | 415.75 | 79% | 14.92 | 12% |
| Box | CPU | 2048², 1 | 415.61 | 82% | 15.03 | 14% |
| Box | CPU | 2048², 4 | 1628.01 | 77% | 61.29 | 13% |
| Box | CUPY | 1024², 1 | 4.54 | 52% | 0.25 | 6% |
| Box | CUPY | 1024², 4 | 18.01 | 50% | 0.73 | 4% |
| Box | CUPY | 2048², 1 | 18.01 | 53% | 0.73 | 4% |
| Box | CUPY | 2048², 4 | 71.88 | 50% | 2.67 | 4% |

</details>

Written pair by pair, the CPU kernel took 3.07 ms (Mac) and 9.80 ms (box) at
1024², batch 1. Split into a Philox loop, a normal loop and an add loop over
blocks, it vectorizes: 0.82 and 3.72 ms. clang needs `vectorize(enable)` on the
Philox loop (15% of the kernel on the Mac); GCC needs `-fno-trapping-math` on
`noise.cpp` to make the float selects vector selects, and keeps Philox scalar
on SSE2.

### LossNoise: one scale per element (2026-12-13)

`kernels.add_noise` takes a map, one scale per element, through the same
kernels with one element a scale. On the CPU that run of one element paid
`add_normals`' per-run setup each element: 2.72 ms against 1.49 ms per grid
(best of 40 interleaved calls, 2048², complex64, batch 1, M3 Max, 16 threads),
1.83 times. A loop of its own for runs of one (`add_mapped_normals`,
`native/cpu/noise.cpp`) takes it to 1.50 ms against 1.51 ms, 0.99 times.

The map comes from `kernels.chi_noise_scales`, a kernel of its own
(`shared_source/chi_medium.h`, `native/cpu/noise.cpp`), before `add_noise`
rather than fused into it, which would save at most its own time. At 2048²
complex64, synchronized each call, median of 10 interleaved rounds (M3 Max):
the map 1.06 / 0.42 / 0.43 ms on CPU / CL / MLX, against `chi_medium`'s 1.98 /
0.54 / 0.61 ms; the whole `LossNoise` call 2.76 / 0.59 / 0.69 ms. The map as
array expressions took 41.5 ms in numpy and 2.99 ms in MLX ops, 21 and 4.9
times `chi_medium`, so it is native on every backend.

### NonlocalChi on a coarse medium (2026-12-03)

`chi_map`'s solve costs its box's pixels, and the box follows the medium's
pixel. alkalichi 5b46354 reads chi out on a grid finer than its medium's
window, so `NonlocalChi` takes a medium on `plane_grid(simu.X[::f],
simu.Y[::f], R)` and does no resampling of its own: it hands `chi_map` the
solver's intensity and takes chi back on the solver's grid.

alkalichi's figures, its own ([`docs/how-to/nonlocal-slab.md`](https://github.com/taladjidi/alkalichi/blob/5b463549e9b37fd8b8b13428a720afb12ced09a8/docs/how-to/nonlocal-slab.md), "Read chi out
on a finer grid"; M3 Max, 12 threads, tolerance 1e-5, 1024² of 12.5 µm): a
warm call 1.15 / 0.32 / 0.086 s at f = 2 / 4 / 8 against 4.4 s on the fine
grid, peak memory 4.0 / 1.3 / 0.68 GB against 8.7 GB; max |chi - chi_fine|
over max |chi_fine - chi(0)| on a vortex plane 4 cm in 8.8e-3 / 1.8e-2 /
3.4e-2, 12 cm in 3.0e-4 / 3.8e-3 / 6.1e-2; a 20 cm vortex march at f = 2
ends with the pair at +50.42° against +51.04°.

Our side: `benchmarks/nonlocal_chi_coarse.py run N f` under `/usr/bin/time -l`, one
run a process, timed after an untimed run: the example's tier two (1 W, waist
2.23 mm, 12.8 mm window, 150 C, -2 GHz, the 1-inch cell, 5 slabs of 1 mm, 6
solves), complex64 on MLX, M3 Max (16 cores, 48 GB), alkalichi 5b46354. chi_map
per solve is the run's chi_map time over its 6 solves, the propagation per
slab over the 5 slabs; peak memory is the process's maximum resident set size,
two runs and the solver included. The output against f = 1 at 1024²:
`benchmarks/nonlocal_chi_coarse.py compare` on the two runs' outputs, the relative L2 distance and the largest phase
difference on the pixels lit above 1e-3 of the peak.

:::{figure} img/charts/nonlocalchi-coarse.svg
:alt: Bar chart of the table below: seconds a chi_map solve and a slab's propagation, the peak memory, and the output's distance to f = 1, per beam, grid and f.

NonlocalChi on a coarse medium: M3 Max (48 GB), complex64 on MLX, the example's tier two, 6 solves and 5 slabs, alkalichi 5b46354. The distances are against f = 1 at 1024²; f = 1 has none.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocalchi-coarse -->

| beam | N² | f | box | run s | chi_map / solve s | propagation / slab s | peak GB | L2 | phase rad |
|---|---|---|---|---|---|---|---|---|---|
| Gaussian | 1024² | 1 | 2250² | 24.5 | 4.04 | 0.047 | 15.0 | – | – |
| Gaussian | 1024² | 2 | 1152² | 6.45 | 1.03 | 0.056 | 4.38 | 1.05e-4 | 2.9e-4 |
| Gaussian | 1024² | 4 | 576² | 1.87 | 0.288 | 0.028 | 1.77 | 1.03e-4 | 2.9e-4 |
| vortex pair | 1024² | 1 | 2250² | 27.4 | 4.54 | 0.043 | 16.1 | – | – |
| vortex pair | 1024² | 2 | 1152² | 7.48 | 1.22 | 0.039 | 4.69 | 1.05e-4 | 1.3e-3 |
| vortex pair | 1024² | 4 | 576² | 2.00 | 0.308 | 0.032 | 1.82 | 6.17e-4 | 1.9e-2 |
| Gaussian | 2048² | 2 | 2250² | 25.8 | 4.13 | 0.198 | 15.5 | – | – |
| Gaussian | 2048² | 4 | 1152² | 7.04 | 1.07 | 0.129 | 5.83 | – | – |

</details>

The vortex pair: `--pair`, 200 µm apart along x, cores of 50 µm
(tanh(r / 50 µm) e^{iθ} each), on the beam's axis. 2048² at f = 1 is not run:
its box is 4500², four times 1024²'s 15 GB, past the 48 GB. chi_map is 99 %
of a run at f = 1 and 91-92 % at f = 4: coarsening is the whole saving. The
Gaussian's L2 is the same at f = 2 and 4, 1e-4: a floor that does not depend
on f, not measured here. alkalichi sees one on chi (3.7e-5 of the contrast at
f = 2, 4 and 8 alike at tolerance 1e-5, 5.1e-6 with both solves at 1e-8) and
puts it on the solve's tolerance.

The vortex pair remeasured at alkalichi 8e939f0 (2026-12-18; 1024², CPU solve,
pair 200 µm apart, cores 50 µm, against f = 1): the output is 1.2e-5 / 1.6e-3
rad (L2 / phase) off at f = 2 and 7.1e-4 / 2.4e-2 rad at f = 4. The machine and
the run's output were not recorded.

The overview's solve times are `run 128 1` and `run 256 1`, `first_solve_s`:
0.080 s and 0.384 s for the z = 0 solve, from a zero start (boxes of 288² and
576²); the mean of the run's 6 solves is 0.051 s and 0.212 s.

f = 1 is main's code: the example's tier two at 128², alone and as a batch of
2, on CPU and MLX, is bit for bit main's `NonlocalChi` with the history fix
below applied to it (`test_at_a_factor_of_one_v_is_chi_less_chi_zero_off_the_mask` keeps the
mask's rule). The fix: the march now starts from the first middle's state
without its extrapolation history, which held the z = 0 solve and the first
middle's carries, not a slab apart. It moves the start guess only: against
main as it was, the output differs by at most 3.7e-6 (CPU) and 9.8e-6 (MLX)
of the peak (the architect's scratch comparison, not kept in the repo); the
solve's residual tolerance is 1e-5.

### NonlocalChi solves chi on Metal (2026-12-04)

alkalichi 0a0bb78's `chi_map`, asked for its `"metal"` method, takes a fine
intensity: the slab is solved in float32 on the GPU on the medium's window, chi read out on
the solver's grid by the CPU library, the state float64 on the host as the
CPU solve's. `NonlocalChi` asks for it wherever alkalichi built it
(`SLAB_LIBRARIES["metal"].available()`), and names the CPU solve elsewhere
("native", or "jax" where the library is not built: since 2026-12-04, as
`chi_map`'s own default may be a GPU solve). No keyword: one solve per machine.

Measured before the change, the method forced through `chi_map` (the
benchmark's `--cpu` is the CPU column since): the entry
above's runs (`benchmarks/nonlocal_chi_coarse.py run N f` under
`/usr/bin/time -l`, Gaussian beam, 6 solves, complex64 on MLX, M3 Max, 16
cores, 48 GB), CPU solve then Metal, two rounds of the six cells, one run at a
time in the queue. Ranges are the two rounds; the last columns are the output
field of the Metal run against the CPU run's.

:::{figure} img/charts/nonlocalchi-metal.svg
:alt: Bar chart of the table below: seconds a solve, a first solve and a run, and the peak memory, CPU solve beside Metal solve, per grid and f.

CPU solve against Metal solve: M3 Max, complex64 on MLX, Gaussian beam, 6 solves; a bar is the middle of two rounds, its error bar their range.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocalchi-metal -->

| N² | f | box | CPU s / solve | Metal s / solve | | first solve s, CPU / Metal | run s, CPU / Metal | peak GB, CPU / Metal | L2 | phase rad |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024² | 1 | 2250² | 3.54-3.72 | 1.23 | 2.9-3.0x | 6.3-6.6 / 1.75 | 21.5-22.5 / 7.5-7.6 | 15.0 / 18.7 | 3.3e-6 | 6.7e-5 |
| 1024² | 2 | 1152² | 0.896 | 0.271-0.274 | 3.3x | 1.57 / 0.37 | 5.52 / 1.73-1.76 | 4.39 / 5.32 | 3.1e-6 | 7.3e-5 |
| 1024² | 4 | 576² | 0.228-0.233 | 0.089 | 2.6x | 0.39-0.40 / 0.12 | 1.51-1.53 / 0.65 | 1.77 / 2.02 | 3.2e-6 | 8.8e-5 |
| 2048² | 2 | 2250² | 3.78-3.80 | 1.36-1.40 | 2.7-2.8x | 6.55 / 1.87 | 23.5-23.7 / 9.0-9.3 | 16.4 / 17.6-20.0 | 4.2e-6 | 1.1e-4 |
| 2048² | 4 | 1152² | 0.99-1.00 | 0.353-0.356 | 2.8x | 1.65 / 0.45 | 6.6-6.8 / 2.8-3.0 | 5.83 / 6.76 | 4.1e-6 | 1.2e-4 |
| 2048² | 8 | 576² | 0.303-0.309 | 0.159-0.160 | 1.9x | 0.46-0.48 / 0.19 | 2.5-2.7 / 1.8-1.9 | 3.20 / 3.44 | 4.3e-6 | 1.1e-4 |

</details>

The two outputs are 3e-6 to 4e-6 apart, under the solve's tolerance (1e-5)
and far under what coarsening costs: against f = 1 at 1024² the Metal runs are
1.04e-4 / 2.9e-4 rad off at f = 2 and 1.03e-4 / 2.9e-4 rad at f = 4, the CPU
runs 1.05e-4 / 2.9e-4 rad and 1.03e-4 / 2.9e-4 rad (the benchmark's `compare`
on the stored outputs). Peak memory grows by 8 to 25 %: a fine Metal call builds the
CPU slab too, for the readout. At 2048² the propagation (0.14-0.18 s a slab,
5 slabs) is 9 % of a Metal run at f = 2, 28 % at f = 4 and 49 % at f = 8.

On a complex128 run the choice is the same: a uniform plane wave through 5
slabs on the CPU backend (`test_a_plane_wave_bleaches_as_the_uniform_chi_says`)
transmits 1.3e-8 more or less of its power with one solve than with the other.

Metal certifies a solve to the tolerance itself, the CPU library to ten times
it (alkalichi's `RESIDUAL_SLACK`), and Metal raises where it cannot. No such
solve was met; if one is, `NonlocalChi` warns and hands that slab and the rest
of the march to the CPU solve (`NonlocalChi._solved`).

Not measured: the vortex pair, a batch, the CPU backend as the solver, a
window of 128² (alkalichi's own figure there: 17.0 ms a slab with either
solve). The Metal solve accepts a class on its float32 residual plus a
measured margin of 1e-6; alkalichi's `metal.configure(host_check=True)`
certifies every class in float64 at about twice the time. On the NVIDIA box
`chi_map`'s `"cuda"` method refuses a fine intensity at 0a0bb78: the CPU solve
stays there.

**Weak beams, pin moved to 27a46d3 (2026-12-04).** At 0a0bb78 that fixed
margin could accept a class above the tolerance in a weak beam (alkalichi's
finding, below about 0.2 W in its beams); 27a46d3 scales the margin per class
and sends the weak ones to the float64 check on the CPU. The outputs here did
not show it: Metal against CPU is 1.7e-6 to 3.2e-6 (L2) at 1, 0.1 and 0.01 W
at both commits. What moves is the time of a faint slab. The vapour example
(`examples/alkalichi_vapour.py`) at 1024², 6 solves, best of 3 runs, M3 Max,
a reviewer's jobs alive beside the queue (read to about 10 %):

:::{figure} img/charts/nonlocalchi-weak-27a46d3.svg
:alt: Bar chart of the table below: a run's seconds on the CPU solve and on Metal at 0a0bb78 and 27a46d3, and the last solve's, by beam power at f = 4 and 2.

The vapour example at 1024², 6 solves, best of 3 runs, M3 Max: the CPU solve, Metal at 0a0bb78 (hatched; not run below 10 mW) and at 27a46d3.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocalchi-weak-27a46d3 -->

| power | f | CPU run s | Metal run s, 0a0bb78 | Metal run s, 27a46d3 | last solve s, CPU / Metal at 27a46d3 |
|---|---|---|---|---|---|
| 1 W | 4 | 1.58 | 0.60 | 0.57 | 0.15 / 0.064 |
| 1 W | 2 | 5.81 | 1.72 | 1.56 | 0.55 / 0.19 |
| 0.1 W | 4 | 1.63 | 0.59 | 0.58 | 0.20 / 0.084 |
| 0.1 W | 2 | 5.98 | 1.72 | 1.66 | 0.74 / 0.26 |
| 10 mW | 4 | 1.66 | 0.57 | 0.84 | 0.16 / 0.16 |
| 10 mW | 2 | 5.57 | 1.74 | 2.35 | 0.55 / 0.40 |
| 1 mW | 4 | 1.50 | - | 1.14 | 0.13 / 0.18 |
| 1 mW | 2 | 5.62 | - | 3.60 | 0.50 / 0.57 |
| 0.1 mW | 4 | 1.48 | - | 1.49 | 0.12 / 0.24 |
| 0.1 mW | 2 | 5.63 | - | 4.64 | 0.45 / 0.74 |

</details>

Metal keeps its lead down to 0.1 W, loses a third of it at 10 mW and is level
with the CPU solve over a run at 0.1 mW, where its last slabs take twice the
CPU's. `NonlocalChi` still asks for Metal wherever it is built: which solve
suits a weak class is alkalichi's to choose inside `chi_map`, and the
timings went to its session.

**Weak beams fixed in alkalichi, pin moved to cfced2b (2026-12-04).** Its Metal
drive is now interpolated from a difference formed in float64, so it no
longer cancels in a weak beam: the per-class margin is gone and no class goes
to the CPU check. Same example, grid and machine, nothing beside the queue;
the CPU runs here are 1.48 to 1.59 s (f = 4) and 5.54 to 5.68 s (f = 2):

:::{figure} img/charts/nonlocalchi-weak-cfced2b.svg
:alt: Bar chart of the table below: a run's seconds on Metal at 27a46d3 and cfced2b, and the last solve's on the CPU and on Metal, by beam power at f = 4 and 2.

The vapour example at 1024², 6 solves, best of 3 runs, M3 Max: Metal at 27a46d3 (hatched) and at cfced2b.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocalchi-weak-cfced2b -->

| power | f | Metal run s, 27a46d3 | Metal run s, cfced2b | last solve s, CPU / Metal at cfced2b | Metal against CPU (L2) |
|---|---|---|---|---|---|
| 1 W | 4 | 0.57 | 0.62 | 0.15 / 0.069 | 3.4e-6 |
| 1 W | 2 | 1.56 | 1.60 | 0.54 / 0.19 | 3.2e-6 |
| 0.1 W | 4 | 0.58 | 0.60 | 0.19 / 0.085 | 1.8e-6 |
| 0.1 W | 2 | 1.66 | 1.63 | 0.72 / 0.23 | 1.8e-6 |
| 10 mW | 4 | 0.84 | 0.59 | 0.15 / 0.071 | 1.7e-6 |
| 10 mW | 2 | 2.35 | 1.58 | 0.56 / 0.19 | 1.7e-6 |
| 1 mW | 4 | 1.14 | 0.58 | 0.13 / 0.065 | 1.7e-6 |
| 1 mW | 2 | 3.60 | 1.58 | 0.49 / 0.18 | 1.7e-6 |
| 0.1 mW | 4 | 1.49 | 0.58 | 0.12 / 0.062 | 1.7e-6 |
| 0.1 mW | 2 | 4.64 | 1.59 | 0.45 / 0.17 | 1.7e-6 |

</details>

A run now costs the same from 1 W to 0.1 mW, 2.5 to 2.6 times less than on the
CPU solve at f = 4 and 3.5 at f = 2.

**The fine chi map read out on the GPU, pin moved to c90e71a (2026-12-04).**
alkalichi's Metal solve now interpolates its coarse solution onto the fine
intensity on the GPU, in float32; the CPU solve's readout is unchanged. Same
example and machine, the alkalichi session's jobs taking turns in the queue,
run s at cfced2b → c90e71a (best of 3) and the process's peak RSS:

| grid, f | power | Metal run s | peak RSS GB |
|---|---|---|---|
| 1024², 4 | 1 W | 0.62 → 0.50 | 2.24 → 2.32 |
| 1024², 4 | 0.1 W to 0.1 mW | 0.58–0.60 → 0.46–0.49 | |
| 1024², 2 | 1 W | 1.58 → 1.49 | 5.54 → 5.70 |
| 1024², 2 | 0.1 W to 0.1 mW | 1.58–1.63 → 1.46–1.51 | |
| 2048², 4 | 1 W | 2.65 → 2.25 | 7.54 → 7.87 |
| 2048², 2 | 1 W | 8.25 → 7.63 | 17.8 → 19.6 (see below) |

A 2048², f = 4 solve falls from 0.26–0.43 to 0.19–0.35 s, and Metal against
CPU outputs stay at 1.7e-6 to 3.2e-6 (L2) at 1024² and read 4.4e-6 at 2048²,
f = 4. `nonlocal_chi_coarse.py run N f` at this pin, s a solve and peak RSS
GB, against the CPU solve's figures of the table above: 1024² f = 1 1.08 and
18.7, f = 2 0.23 and 5.5, f = 4 0.069 and 2.1; 2048² f = 2 1.23 and 20.3,
f = 4 0.25 and 7.0, f = 8 0.089 and 3.6. So 3.1 to 4.0 times the CPU solve
for 7 to 25 % more memory.

The peak of the 2048², f = 2 run is not a cost of the readout: each figure is
one process's max RSS, and that row already read 17.6 to 20.0 GB over its
repeats at 0a0bb78 (table above), so 19.6 and 20.3 GB are inside its scatter.
The alkalichi session measured the readout's own buffers per stage, one
process a case, same table (115 populations a pixel): +0.64 GB at 2048²
f = 2, +0.27 GB at 2048² f = 4, +0.19 GB at 1024² f = 2, nothing more on a
fourth call. The other rows here agree with it (+0.33, +0.16 GB).

**The Metal solve's state in float32, pin moved to 60b6422 (2026-12-04).**
alkalichi's "metal" `SlabState` (deviation and history) is float32 at
tolerances above 1e-6 and its start is formed inside the solve (its ABI 17);
`NonlocalChi` keeps the state opaque and changes nothing. Same example and
machine, one queue job (Spotlight on about one core throughout), Metal at 1 W,
run s and one process's peak RSS, c90e71a once → 60b6422 twice:

| grid, f | Metal run s | peak RSS GB |
|---|---|---|
| 1024², 4 | 0.54 → 0.52 / 0.52 | 2.32 → 1.96 / 1.93 |
| 1024², 2 | 1.49 → 1.40 / 1.41 | 5.70 → 4.22 / 4.23 |
| 2048², 4 | 2.12 → 2.03 / 2.00 | 7.78 → 6.38 / 6.35 |
| 2048², 2 | 7.82 → 7.32 / 7.33 | 18.9 → 15.4 / 15.4 |

Runs are 4 to 6 % shorter and peak 16 to 26 % lower; from 0.1 W to 0.1 mW a
1024² run takes 0.50–0.51 s at f = 4 and 1.38–1.45 s at f = 2. Metal against
CPU outputs are as before: 1.7e-6 to 3.2e-6 (L2) at 1024², 4.4e-6 at 2048²,
f = 4. `nonlocal_chi_coarse.py run N f` at this pin, both solves read in the
same hour, s a solve and peak RSS GB, Metal / CPU (`--cpu`): 1024² f = 1
1.06 / 3.69 and 12.7 / 14.9, f = 2 0.22 / 0.91 and 4.0 / 4.4, f = 4 0.065 /
0.23 and 1.7 / 1.8; 2048² f = 2 1.11 / 3.78 and 14.6 / 16.4, f = 4 0.24 /
1.02 and 5.5 / 5.8, f = 8 0.082 / 0.30 and 3.2 / 3.2. So 3.4 to 4.3 times
the CPU solve at 85 to 102 % of its peak memory: the Metal solve no longer
costs memory. Not re-measured: the how-to's coarse-grid errors (f against
f = 1), which do not depend on the solve.

**The Metal solve prepares its next class while the GPU runs, pin moved to
b2038e3 (2026-12-04).** Same benchmark, cells and machine, one queue job,
60b6422 and b2038e3 alternated, two runs each (Spotlight held one core
throughout), s a solve and peak RSS GB: 1024² f = 1 1.045 / 1.056 and 12.72
→ 1.024 / 1.027 and 12.84, f = 2 0.219 / 0.222 and 4.01 → 0.211 / 0.213 and
4.04, f = 4 0.066 / 0.066 and 1.74 → 0.059 / 0.061 and 1.76; 2048² f = 2
1.111 / 1.124 and 14.64 → 1.071 / 1.081 and 14.77, f = 4 0.245 / 0.246 and
5.55 → 0.222 / 0.220 and 5.58, f = 8 0.081 / 0.084 and 3.21 → 0.068 / 0.070
and 3.22. A solve is 2 to 4 % faster at a 2250² box, 4 to 10 % at 1152² and
9 to 16 % at 576², for 0.1 GB more at most. Against the CPU solve as measured
at 60b6422 (same CPU solve), 3.5 to 4.6 times faster at 86 to 102 % of its
peak memory. Propagation, median of a row's four runs: 0.026 to 0.034 s a
slab at 1024², 0.14 to 0.16 s at 2048²; it does not depend on the pin.

**Pin moved to 0581e1f (2026-12-04): the Metal solve up to 20 % faster.**
`benchmarks/nonlocal_chi_coarse.py run N f`, same cells and machine, one queue
job, b2038e3 (a `PYTHONPATH` overlay) and 0581e1f alternated, two rounds, s a
solve and peak RSS GB (`/usr/bin/time -l`, 1e9 B): 1024² f = 1 1.029 / 1.029
and 13.06 → 1.021 / 1.024 and 13.04-13.12, f = 2 0.212 / 0.213 and 4.29-4.33
→ 0.202 / 0.204 and 4.30-4.31, f = 4 0.060 / 0.061 and 1.94-1.96 → 0.048 /
0.049 and 2.09-2.13; 2048² f = 2 1.106 / 1.152 and 14.85-14.88 → 1.083 /
1.099 and 14.82, f = 4 0.240 / 0.242 and 5.68-5.71 → 0.230 / 0.229 and
5.68-5.78, f = 8 0.081 / 0.083 and 3.28-3.29 → 0.068 / 0.068 and 3.45-3.56.
A solve is 0.5 to 2 % faster at a 2250² box, 4 to 5 % at 1152², 16 to 20 % at
576² (alkalichi 9a293de solves up to four classes at once), for 0.15 to 0.27
GB more at 576². Outputs 7.9e-7 to 1.2e-6 apart (relative L2), 3.1e-5 rad at
most. The b2038e3 runs here are up to 17 % slower than the entry above at
2048² (another day's load): the how-to takes today's 0581e1f solve times and
the above memory plus the paired difference. Against the CPU solve, 3.5 to 4.8
times faster at 86 to 106 % of its peak memory.

### NonlocalChi solves chi on CUDA (2026-12-04)

alkalichi bf10c9a's `chi_map` (the pin was b2038e3, whose changes are Metal's; 0581e1f since, below), asked for its `"cuda"` method, takes a fine
intensity and reads chi out on the device; given a device intensity
(`__cuda_array_interface__`: float64, C-contiguous, `[ix, iy]`) it returns
chi as a device array. `NonlocalChi` asks for it where alkalichi built it and
not Metal (`SLAB_LIBRARIES["cuda"].available()`), whatever the solver's
backend. Under a CUPY solver NLSE keeps everything in `_set_chi` on the
device: the intensity in, `cupy.asarray` of chi out, the wall's mask and `set_medium`
(`test_the_cuda_solve_sets_chi_on_the_device` fails on any
`to_numpy`, `cupy.asnumpy` or host `from_numpy` inside it). Chi still crosses
once a slab outside it: the solver's step caps read each new V on the host
(`_potential_magnitude`, `_potential_absorption` in `solvers/step_size.py`)
and send `|Re V|` and `|Im V|` back, on every device backend; and twice a
run before the march, when settling the first slab's step hands the solver's
arrays back to the host (`_settled_delta_z`). Not timed, and left as it is:
kept on the device across runs, V broke its readers between runs on OpenCL
and MLX. The CPU solve
under CUPY (`--cpu`, or after a GPU solve raised) now takes the intensity
down and puts chi back up member by member, float64 down and complex128 up.

Measured with `benchmarks/nonlocal_chi_coarse.py run N f` on the NVIDIA box
(RTX 3050 8 GB, Ryzen 3 4100, 4 cores), `NLSE_BACKEND=CUPY`, Gaussian beam,
6 solves, complex64, one run at a time in the queue, CUDA then CPU solve
(`--cpu`): peak host RSS from `/usr/bin/time -v`, peak device memory from
`nvidia-smi --query-gpu=memory.used` sampled every 50 ms (the whole card,
350 to 371 MiB of it in use before a run), the outputs compared by the
benchmark's `compare`. Two rounds of the four cells; ranges are the two rounds
(the first cell's CUDA run is the second round's: the first ran another tree).

:::{figure} img/charts/nonlocalchi-cuda.svg
:alt: Bar chart of the table below: seconds a solve, a first solve and a run, the propagation, and host and card memory, CPU solve beside CUDA solve, per grid and f.

CPU solve against CUDA solve under CUPY: RTX 3050 (8 GB), Ryzen 3 4100 (4 cores), complex64, Gaussian beam, 6 solves; a bar is the middle of two rounds, its error bar their range. Card memory is the whole card's, with the 350-371 MiB in use before a run.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocalchi-cuda -->

| N² | f | box | CPU s / solve | CUDA s / solve | | first solve s, CPU / CUDA | run s, CPU / CUDA | propagation s / slab, CPU / CUDA | host peak GB, CPU / CUDA | card peak MiB, CPU / CUDA | L2 | phase rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024² | 2 | 1152² | 4.95-5.05 | 0.552 | 9.0-9.1x | 8.40-8.46 / 0.83 | 30.1-30.8 / 3.42 | 0.085-0.096 / 0.022 | 4.52 / 1.10 | 662-663 / 4228 | 3.5e-6 | 5.5e-5 |
| 1024² | 4 | 576² | 1.22-1.30 | 0.182-0.183 | 6.7-7.1x | 2.03-2.15 / 0.24 | 7.5-8.0 / 1.19-1.20 | 0.040-0.041 / 0.020-0.021 | 1.95 / 1.08-1.09 | 652-663 / 1560-1561 | 3.1e-6 | 5.8e-5 |
| 2048² | 4 | 1152² | 5.61-5.69 | 0.755-0.757 | 7.4-7.5x | 8.78-8.97 / 0.97 | 35.0-35.5 / 5.00 | 0.269-0.272 / 0.093-0.094 | 5.00-5.01 / 1.39 | 1241-1437 / 4832-4853 | 4.1e-6 | 9.6e-5 |
| 2048² | 8 | 576² | 1.59-1.67 | 0.384 | 4.1-4.3x | 2.47-2.58 / 0.39 | 10.6-11.1 / 2.76 | 0.212-0.213 / 0.090-0.092 | 2.43-2.44 / 1.37 | 1241-1243 / 2134-2143 | 4.0e-6 | 8.7e-5 |

</details>

The CUDA solve is 4.1 to 9.1 times faster a solve and the run 3.8 to 9.0
times shorter, on 24 to 56 % of the CPU solve's host memory and 1.2 to 4.5 GB
of the card above what was in use (3.9 to 4.5 GB for a 1152² box, of 8). The
propagation is faster too, chi being set where the field is.

The L2 column is the complex64 run's rounding floor, not the two solves'
difference: with the CPU solve on both sides, 532181d and this change, whose
first chi are 6e-16 apart, give outputs 2.8e-6 to 2.9e-6 apart at 1024²
(f = 2 and 4). A 128² march of 2 slabs in the cell, complex64, is 1.39e-5
(f = 1) and 1.40e-5 (f = 2) from the CPU solve's: the test's bound is 5e-5.

The CPU solve under CUPY lost nothing to the device assembly: against
532181d, two alternated rounds of the four cells, its runs are 1 to 15 %
shorter (2048², f = 4: 37.9-38.0 s to 34.0-34.8 s).

**Pin moved to 0581e1f (2026-12-04): the CUDA solve 9 to 44 % faster.**
Same box, benchmark and cells, NLSE 0a844cf, one queue job, CUDA solve only,
b2038e3 and 0581e1f alternated, two rounds (a solve's time repeats to the ms),
s a solve: 1024² f = 2 0.551 → 0.503, f = 4 0.182
→ 0.139; 2048² f = 4 0.760 → 0.586, f = 8 0.388 → 0.216. Against the CPU
solve above, 7.4 to 10.0 times faster. Host peak 1.09-1.43 GB and card peak
1349-4635 MiB (153-173 in use before) unchanged within 0.1 GB. The outputs
are 7.1e-7 to 1.1e-6 apart (relative L2), 2.7e-5 rad at most: the new
float32 readout, below the complex64 run's floor. NonlocalChi's tests on the
box: 153 passed. The propagation, 0.022-0.024 s a slab at 1024² and
0.21-0.44 s at 2048², varied between rounds with either pin.

Not measured: a 2250² box (f = 1 at 1024²), which the table's card memory
puts past 8 GB; 4096²; a batch; the solve's own kernels (alkalichi's
profile); a CL solver on the CUDA solve, whose intensity comes from the host.

**Two beams take the GPU solve (2026-12-08, alkalichi 5ba9511): a march 4.9
to 9.1 times shorter.** `NonlocalChi` hands `chi_maps` the method it hands
`chi_map` (Metal, else CUDA, else the CPU library). The case: a 4.5 W, 1.7 mm
D2 fluid tilted by 3.98 mrad and a 100 mW, 80 um D1 defect through 20 cm at
150 C, window 7.65 mm, 101 slabs of 2 mm, complex64, NLSE 01972ec3 plus this
change. One queue job a machine, the CPU march then the GPU one; the solver's
backend is the default on the Mac (M3 Max) and CUPY on the box (Ryzen 3 4100,
RTX 3050). Whole march in s, and s a slab after the first:

| machine, solve | 256² | 512² |
|---|---|---|
| Mac, CPU library | 101.0 (0.966) | 481.3 (4.660) |
| Mac, Metal | 20.7 (0.182) | 85.8 (0.808) |
| box, CPU library | 455.4 (4.439) | 2171.8 (21.040) |
| box, CUDA | 59.7 (0.567) | 239.4 (2.293) |

The solve is still the march: 89 to 97 % of it on a GPU, 97 to 99 % on the
CPU. NonlocalChi's tests: 171 passed, 12 skipped on the Mac; 183 passed on
the box under CUPY and under CL.

One slab solved both ways from the same intensities (the input beams, then
each march's exit fields; Mac, cold, tolerance 1e-5): the two chi are 1.0e-7
to 4.3e-7 of chi's swing apart. Over the march the exit fields part further.
Overlap |<a, b>| / (|a| |b|) of the GPU march's field with the CPU march's:
at 256² 1.0000 for the fluid and 0.9997 (Mac) or 1.0000 (box) for the defect;
at 512² 0.9998 or 0.9999 for the fluid and 0.559 (Mac) or 0.953 (box) for the
defect. That is the case, not the solve: two Metal marches whose input
fields differ by 1e-6 overlap by 0.9992 (256²) and 0.435 (512²) in the
defect. The powers hold: the fluid's transmission 0.3309 in every run, the
defect's 0.0655 to 0.0656 at 256² and 0.0712 to 0.0737 at 512².

Not measured: the device path (CuPy intensities in, chi set on the device),
which two beams lack; other sizes; a batch.

### NonlocalChi leaves dark slabs unsolved (2026-12-19)

A march whose beam the vapour has absorbed kept calling `chi_map` on a field
at rounding level. alkalichi's probe of the phase-front page's march at
-0.25 GHz (`examples/nonlinear_phase_front.py`: 5 W, waist 1.0 mm, 150 C,
2048 radial nodes, 98 slabs of 2 mm; alkalichi 72b9f37, Ryzen 3 4100 and
RTX 3050) reads the slab's power over the entrance's at 1.12e-3 in slab 37,
1.25e-5 in slab 38, then 1.44e-15 to 1.22e-15 from slab 39 to the exit: a
floor that no longer decays, where chi is chi(0) to 6e-13 and a solve takes
2.8 times a lit slab's operator calls.

The rule, in `NonlocalChi._set_chi`: a member keeps its power at the run's
first solve, and a slab whose power is under `DARK_SHARE = 1e-12` of it takes
chi(0) without a solve, its slab state kept. The share sits three decades
above the floor and seven under the last lit slab; the chi it gives up is at
most 1.5e-6 |chi(0)| for a slab shaped like the entrance beam (alkalichi's
bound from the table's linear response at that point, an upper estimate). It
is the power, not the peak: `test_a_slab_is_dark_by_its_power_not_its_peak`.
One reduction and one read of the members' powers a slab, on the host or the
device (`_powers`).

Measured on the same machine, NLSE ce572f99 against the rule, alkalichi
5844853, `complex64` on CUPY, three marches a process and the two warm ones
kept: at -0.25 GHz the march makes 39 `chi_map` calls instead of 98 and takes
3.66 and 3.68 s against 10.75 and 10.77 s with the CUDA solve (-66 %), 14.57
and 14.43 s against 69.39 and 70.71 s with the CPU solve (-79 %). The page's
numbers there (phase, transmission, aliased share) are the same to every
digit; the step and the jump differ in their last one. At -2.5 GHz, lit to
the exit (transmission 7.7e-5, 98 calls either way), the rule costs nothing
that shows: rule on and off interleaved in one process, 6 pairs, medians
3.145 and 3.135 s, the pairs spread from 3.13 to 3.21 s.

The phase-front page discards its points under a transmission of 1e-3, so
what it gains is the time of the scan's dead points, not a figure.

Two beams (`_set_chi_maps`, 2026-12-20): dark only when both lines are,
each under `DARK_SHARE` of its own entrance power; either lit solves the
slab, and a dark slab takes chi(0) for both lines, state kept. Measured
on the experiment's beams (150 C, fluid -8 GHz, 4.5 W, waist 1.7 mm;
defect +2 GHz, 0.1 W, waist 80 um; 128², 4 mm, CPU, alkalichi ff84cfc):
all 5 `chi_maps` calls (4 slabs + entrance) still made, fluid keeping
0.978 and defect 0.938 of their entrance power: no dark slab, no saving
at these detunings. The rule pays only on a two-beam march the vapour
has absorbed, as the one-beam rule does.

### NonlocalChi: the host work around a slab's solve (2026-12-22)

**Problem.** A two-beam slab at 2048² spent 125 ms on the host around its solve
(M3 Max, MLX, complex64, solve replaced by a constant): chi transposed 57 ms,
points past the table's top masked 9 to 15, chi(0) subtracted 14, the potential
scaled 11, powers 7, intensity 5.5, narrowing 4.4.

**Change.** chi is built at the field's width in one pass; no plane is turned on a
square grid read out where it is solved, chi being symmetric there under x ↔ y (to
1e-13 on the CPU solve, 4e-7 on Metal); the mask is taken only where a point is
past the table. A finer readout keeps its transposition. **Numbers**: 125 → 21 to
36 ms on MLX, 131 → 24 to 43 on the CPU, the higher ends on a loaded machine.

### Two beams' chi is set on the device under CUPY (2026-12-22)

**Problem.** A two-beam run at 2048² (9 slabs, medium four times coarser) took 30
to 42 s on the box, against 1.1 for one beam. Of 43 s under cProfile, 22 were
`np.take` in alkalichi's restriction, reading transposed views of the intensities;
the potentials then went through the host at each slab.

**Change.** The restriction gets contiguous arrays, and `V` and `V2` are built and
kept on the device, as one beam's already were. **Numbers** (RTX 3050, 8 threads,
CUPY, CUDA solve, `complex64`, whole run, median of three processes a side, old and
new interleaved): 2048² 38.6 → 11.8 s (32.3 to 42.3 against 11.5 to 12.6), 1024²
4.61 → 3.12 s (4.58 to 5.37 against 2.98 to 3.45). The solve is still about four
fifths of the run.

### Two beams' chi no longer passes the host (2026-12-29)

alkalichi 4ce4573's `chi_maps` answers a device intensity with a device chi, as
`chi_map` did, and `NonlocalChi` hands it to CuPy as it is. **No gain in time**: the
solve is over 99 % of the run. Two Gaussian beams, medium on the solver's grid, 5 slabs
of 1 mm, `complex64`, RTX 3050, whole run, median (lowest to highest), old and new
interleaved in one process: 512² 7.28 → 7.25 s (7.26 to 7.31 against 7.24 to 7.25, six
runs a side), 1024² 41.8 → 42.6 s (41.8 to 46.5 against 41.7 to 42.6, three a side).
Same field to the bit. alkalichi still copies each intensity to the host to sum it, once
a solve: 0.62 ms at 512², 2.1 at 1024², 14.9 at 2048², against 0.04, 0.07 and 0.23 for
CuPy's sum on the GPU.

### A finer readout of chi keeps its transposition (2026-12-22, rejected)

`NonlocalChi` hands alkalichi transposed planes, except on a square grid whose chi is
read out where it is solved: there chi of a transposed intensity is chi's transpose.
Dropping the turn on every square grid fails the turned-plane tests at 32² with a medium
twice coarser, one beam and two (4 failed, 286 passed, M3 Max): the chi of two beams
moves by up to 5.7 % of its local value in `complex128`. The readout interpolates along
one axis, then the other, with only the stencil points inside the cell wall, so near the
wall the order of the axes shows. The turn stays.

### NonlocalChi turns its host planes over threads (2026-12-22)

**Problem.** On a grid that is turned for alkalichi, each slab transposed two planes a
beam in one numpy call each, chi on the way out and the intensity on the way in (inside
alkalichi, which copies a strided view). Such a call reads a column a row, a cache miss
a point: at 2048² chi took 65 ms a slab for two beams, a sixth of the run.

**Change.** The host turns a plane in blocks of 256 points, rows of blocks shared by the
threads, to the same bits; the intensity reaches alkalichi contiguous. A plane on the
device is turned there, as before. The threads are plain ones: an executor takes no work
once Python is exiting, and costs a grid of one block 0.1 ms. One plane into
`complex64`, median of 15 (range), ms, by `benchmarks/chi_turn.py`:

| | 2048², `complex64` | 2048², `complex128` | 4096², `complex64` |
|---|---|---|---|
| one numpy call | 12.4 (11.6 to 16.9) | 28.9 (15.3 to 69.8) | 82.2 (65.2 to 131.5) |
| blocks of 256, 1 thread | 6.37 (6.17 to 6.99) | 11.8 (9.2 to 14.2) | 31.2 (30.2 to 34.1) |
| 4 threads | 3.21 (3.14 to 3.97) | 3.80 (3.64 to 5.89) | 12.9 (11.6 to 13.7) |
| 8 threads | 2.30 (1.78 to 3.25) | 2.86 (2.44 to 3.53) | 7.21 (6.62 to 7.65) |
| 16 threads, the default | 2.27 (1.87 to 2.72) | 2.85 (2.42 to 4.42) | 7.38 (6.38 to 7.61) |
| no transposition, 1 thread | 0.71 (0.63 to 1.73) | 2.53 (2.51 to 2.55) | 2.43 (2.41 to 4.11) |

**Numbers**, whole runs, `complex64`, medium four times coarser, median of three
processes a side (range), old and new interleaved, both on uv's Python 3.13.18 (timed
again on 2026-12-23: the first table had the old side on a slower Python):

| | before | after | |
|---|---|---|---|
| two beams, 2048², MLX, Metal solve | 3.54 s (3.32 to 4.12) | 2.73 (2.71 to 2.75) | 1.30x |
| two beams, 1024², MLX, Metal solve | 0.719 (0.719 to 0.721) | 0.680 (0.677 to 0.682) | 1.06x |
| one beam, 2048², MLX, Metal solve | 1.28 (1.25 to 1.32) | 1.02 (1.00 to 1.03) | 1.26x |
| one beam, 2048², CPU, native solve | 2.10 (2.07 to 2.11) | 1.90 (1.88 to 2.05) | 1.11x |

For two beams at 2048², setting chi goes from 582 to 163 ms over 9 slabs and the solve,
with alkalichi's copies, from 2235 to 1947. M3 Max.

### NonlocalChi solves a radius on the CPU, not on Metal (2026-12-28)

**Problem.** `NonlocalChi` took Metal wherever alkalichi built it. That order was measured
on planes; on a radius the system is a few thousand nodes and, once the first slab is
solved, the CPU library solves it sooner than Metal, at every size tried.

**Change.** A radial medium skips Metal. CUDA stays first where it is built: it wins on the
box.

**Numbers.** One warm solve (`chi_map` alone), ms, median over a 2.5 cm march of 0.5 mm
slabs, two or three marches a cell; 5 W, 1 mm beam at 150 °C, alkalichi `2a3f7bd`, the
field stepped on the CPU backend in `complex128`:

| nodes | trapped, native | trapped, Metal | no trapping, native | no trapping, Metal |
|---|---|---|---|---|
| 512 | 17.8 | 36.7 | 1.1 | 2.3 |
| 1024 | 27.8 | 52.6 | 2.0 | 3.3 |
| 2048 | 52.3 | 83.0 | 3.9 | 5.4 |
| 4096 | 123.5 | 142.8 | 10.4 | 12.7 |

M3 Max. "Trapped" is a table with radiation trapping. Slab by slab, both solves stay within
3e-5 (relative L2) of one at a tolerance of 1e-10: 1024 to 4096 nodes without trapping, 2048
with it. On the box (RTX 3050, Ryzen 3 4100), 2048 nodes: CUDA 182.5 against 287.2 native,
trapped; 10.1 against 16.5 without.

The whole trapped march, Metal then native: 2.41 and 1.33 s on 512 nodes, 3.47 and 2.13
on 1024, 5.51 and 4.07 on 2048, 10.46 and 9.72 on 4096. Only a run's first solve can
be sooner on Metal: at 4096 nodes 1460 ms against 1670 native, 22 against 36 without
trapping. Several runs side by side share the CPU's cores: 12 points of
`examples/nonlinear_phase_front.py`, field on MLX, take 20.5 s one at a time and 9.5
four at a time, against 21.8 and 8.6 on Metal, so the page keeps its four threads.

### A grid medium: what it costs, and what a scalar run pays for it (2026-12-09)

`alpha`, `n2`, `Isat` and their coupled twins may be arrays of the grid's shape. Each
backend steps them in kernels of their own (`grid_*` on CPU, OpenCL and CUDA, the
`GRID_MEDIUM` pipelines on Metal), so a scalar run takes the kernels it took. It costs
what it did: branch over main between 0.986 and 1.002 on the RTX 3050 (CuPy and OpenCL,
split step and RK4, 1024² to 4096²), and on the M3 Max, at 1024² split step, CPU 0.78 to
0.80 ms on main against 0.77 to 0.81, OpenCL 0.20 to 0.22 against 0.21 to 0.22, MLX 0.13
to 0.15 on both.

A grid medium costs more than a scalar one, ms a step, grid over scalar in brackets:

| machine, backend | method | 1024² | 2048² | 4096² |
|---|---|---|---|---|
| RTX 3050, CuPy | split step | 0.256 → 0.667 (2.6) | 1.15 → 2.67 (2.3) | 5.71 → 13.09 (2.3) |
| RTX 3050, CuPy | RK4 | 2.45 → 3.70 (1.5) | 9.91 → 14.9 (1.5) | 49.1 → 68.8 (1.4) |
| RTX 3050, OpenCL | split step | 0.639 → 0.861 (1.35) | 3.55 → 4.35 (1.2) | 19.2 → 23.0 (1.2) |
| RTX 3050, OpenCL | RK4 | 2.90 → 4.21 (1.45) | 15.4 → 20.7 (1.35) | 81.8 → over the 300 s limit |
| M3 Max, CPU | split step | | 4.03 → 5.23 (1.3) | |
| M3 Max, CPU | RK4 | | 33.3 → 37.8 (1.1) | |
| M3 Max, OpenCL | split step | | 1.26 → 1.88 (1.5) | 6.55 → 8.82 (1.35) |
| M3 Max, OpenCL | RK4 | | 6.19 → 8.86 (1.4) | 29.4 → 42.4 (1.4) |
| M3 Max, MLX | split step | | 0.753 → 0.940 (1.25) | |
| M3 Max, MLX | RK4 | | 5.50 → 6.09 (1.1) | |

On main MLX stepped a grid medium on the graph: 3.36 ms a split step and 9.42 ms an RK4
step at 2048², 3.6 and 1.5 times the native step above. CuPy's split step paid the most:
a grid medium left the fused-axis passes for cuFFT and the `grid_*` kernels. It no longer
does ([next entry](#cupys-fused-axis-passes-step-a-grid-medium-2026-12-09)); the table
keeps what it cost then.

Configuration: `complex64`, a Gaussian beam with `n2`, `alpha` and `Isat` set, no
potential; the grid medium ramps the three by 0.5 to 1.5 across the grid. Slope between
runs of 10 and 60 steps asked, best of 3, one process a cell. The solver caps the step
asked at the grid's dispersion bound, so a step asked is 1.8 / 7.18 / 28.7 split steps and
1.0 / 2.54 / 10.14 RK4 steps at 1024² / 2048² / 4096², the same for a scalar and a grid
medium (counted with a callback, MLX, M3 Max); the table divides by these. Box: main
`e32db943` against `990279b7`, two rounds, six at 2048² CuPy. M3 Max: `eb57c33d`, one
round for the table; the scalar comparison is 3 to 4 alternating rounds of main in a
worktree against the branch (CPU: 2000 steps asked, 5 repetitions). One job on each
machine, through the job queue. The 4096² cells missing on the M3 Max were not run: the
Mac ran short of memory.

The first comparison on the M3 Max read the branch 7% slower on the CPU at 1024². It was
the interpreter: main's checkout runs miniforge's Python 3.13.13, a worktree Homebrew's
3.13.18, and main in a worktree times as the branch does. The disassembly of the two
libraries gives the same instructions for the blocked step, the scalar kernels, the
propagator, the pool and FFTW.

### CuPy's fused-axis passes step a grid medium (2026-12-09)

`line_pass` has a third build, `-DGRID_=1`: alpha, g and Isat read at the point from three
float32 maps of whole lines, each map's line `l % its lines` as the potential's, compiled
at a grid medium's first step as the sweep's is. A local complex64 split step with the
three on the grid now stays in the passes (`_grid_kerr_medium` in
`backends/cupy_backend.py`); RK4, complex128 and the lengths the passes do not hold keep
the `grid_*` kernels (one field under RK4 no longer: two entries below). RTX 3050, ms a
split step:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| scalar, main | 0.257 | 1.13 to 1.16 | 5.74 to 5.77 |
| scalar, branch | 0.254 to 0.257 | 1.14 to 1.17 | 5.71 to 5.82 |
| grid, main | 0.664 | 2.62 to 2.68 | 12.0 to 12.4 |
| grid, branch | 0.298 to 0.299 | 1.24 to 1.26 | 6.53 to 7.13 |
| grid over scalar, main | 2.6 | 2.3 | 2.1 |
| grid over scalar, branch | 1.17 | 1.08 | 1.14 to 1.23 |

A scalar run costs what it did and builds the modules it built. The maps add 12 B a
point to a 2D step's 80 B (two passes of 40 B). The slots are those tuned for a scalar
step: the tuner's cache has no entry for a grid medium, and none was tried.

Configuration: as the entry above (`complex64`, n2, alpha and Isat ramped by 0.5 to 1.5
across the grid, no potential, slope between 10 and 60 steps asked, best of 3, one
process a cell, divided by 1.8 / 7.18 / 28.7 split steps a step asked). Main `a08322e5`,
two rounds; branch `3d1c25b7` two rounds and `f8357fb6` two more (the same kernels), one
job on the box through its queue.

What this entry left unmeasured is in the next one.

### The grid medium in the passes, the cases left: nothing taken (2026-12-09)

A line, a batch, a potential beside the maps, the line slots, the maps packed in one
array and the first run. RTX 3050, ms a split step, grid over scalar from the same round:

| | scalar | grid | grid over scalar |
|---|---|---|---|
| 1024² | 0.255 to 0.257 | 0.299 to 0.302 | 1.17 to 1.18 |
| 2048² | 1.13 to 1.17 | 1.25 | 1.07 to 1.11 |
| 4096² | 5.72 to 5.82 | 6.00 to 6.99 | 1.05 to 1.22 |
| 1024², a potential | 0.255 to 0.268 | 0.320 to 0.325 | 1.22 to 1.25 |
| 2048², a potential | 1.11 to 1.23 | 1.35 to 1.46 | 1.19 to 1.22 |
| 4096², a potential | 6.09 to 6.11 | 7.45 to 7.62 | 1.22 to 1.25 |
| 8 x 1024², the batch | 1.83 | 2.24 to 2.25 | 1.22 to 1.23 |
| 8 x 2048², the batch | 8.05 to 8.96 | 9.77 | 1.09 to 1.21 |
| one line of 1024 | 0.0049 | 0.0055 | 1.12 |
| 1024 lines of 1024 | 0.106 | 0.108 to 0.110 | 1.02 to 1.04 |
| 1024 lines of 4096 | 0.443 to 0.445 | 0.478 to 0.479 | 1.08 |

One line of 4096 is cuFFT's (the tuner's race): 11.0 us, 12.1 us on the `grid_*` kernels.
The 4096² grid cell ran at 6.00 once in five rounds and at 6.83 to 6.99 in the others.

*Line slots — the scalar step's serve.* The grid build at each, the column's as tuned
(16; "none" has no kernels and steps on cuFFT):

| line slots | 1024² | 2048² | 4096² |
|---|---|---|---|
| 16 | 0.405 to 0.412 | 1.47 to 1.50 | 8.49 to 9.53 |
| 8 (tuned) | 0.299 to 0.302 | 1.25 to 1.26 | 6.00 to 6.99 |
| 4 | 0.289 to 0.290 | 1.31 to 1.36 | 7.33 to 7.45 |
| 2 | 0.496 to 0.498 | 2.62 to 2.64 | none |

A scalar step orders them alike (1024²: 0.346 to 0.348, 0.255 to 0.257, 0.249 to 0.251,
0.486 to 0.506), so the tuner needs no key per medium. At 1024² 4 is ahead of the tuned 8
for both, by 2% scalar and 4% grid. The tuner times a lossless line pass alone and the
step here is lossy; whether that is why was not checked. Left open. One round of five at
2048² gave 1.20 at 16 slots, never again.

*The three maps packed in one array — rejected.* `line_pass` reading alpha, g and Isat of
a point from one interleaved array, against the three maps and against one map read for
all three (4 B a point, a lower bound), three rounds interleaved in one job:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| three maps | 0.299 to 0.302 | 1.25 | 6.83 to 6.92 |
| packed | 0.301 to 0.303 | 1.26 | 6.80 to 6.85 |
| one map for all three | 0.268 to 0.273 | 1.12 to 1.13 | 6.66 to 6.74 |

The packed kernel gave the three maps' field (power and summed real part, ten digits
after 10 steps asked at 1024²; the one-map run differs in the fourth). It reads the same
12 B a point and costs the same: the overhead is the bytes, not the arrays. Packing would
also spread a map shared by a batch to the widest of the three.

*The first run.* Wall time of the first `out_field` (10 steps asked), slots already
tuned, one sample each: with CuPy's kernel cache empty 20.5 s scalar and 27.0 s grid at
1024², 26.3 s and 36.5 s at 4096², so the grid build compiles for 6.5 to 10 s, once a
machine. With the cache filled 0.50 s and 0.54 s at 1024², 4.6 s and 7.6 s at 4096²: 3 s
more for the grid, of which the steps are about 0.3 s. Where the rest goes was not looked at.

Configuration: main `a88d1b72`, the workload of the entry above with the step read from
the solver (1.79 / 7.18 / 28.7 split steps a step asked in 2D, 1 at a line of 1024, 14.35
at 4096), slope between 10 and 60 steps asked (200 and 1200 for the lines), best of 3,
one process a cell, two rounds (five for the first three rows, three for the packed
table, five for the 2048² slots), one job on the box through its queue. The potential is
a float32 paraboloid; the batch is 8 fields sharing the maps; the lines share theirs.

### A grid medium off the passes: RK4's fused stage, and a map inside the batch (2026-12-09)

The cases the two entries above left on the `grid_*` kernels, on CuPy. Three were
measured; two had a gap and lost it, one had none.

*RK4, one field.* A scalar medium takes one kernel a stage (`square_mod_rk4_stage`); a
grid medium took the unfused stage: a copy, the transform, `square_mod`,
`grid_rk4_nl_rhs` and the stage update. The stage kernel now has a `grid_` twin from the
template's `GRID_BLOCK` (CUDA and OpenCL), `grid_rk4_stage_fused`, which
`NLSE._can_fuse` admits for a medium with no batch axis. (A batch takes it too since
2026-12-10: "A batch on RK4's fused stage", below.) RTX 3050, ms an RK4 step:

| complex64 | 1024² | 2048² | 4096² |
|---|---|---|---|
| scalar | 2.45 | 9.92 to 9.96 | 49.2 |
| grid, main | 3.71 to 3.72 | 13.4 to 14.9 | 66.8 to 68.4 |
| grid, branch | 2.69 | 10.9 | 52.4 to 53.4 |
| grid over scalar, main | 1.51 | 1.35 to 1.51 | 1.36 to 1.39 |
| grid over scalar, branch | 1.10 | 1.10 | 1.07 to 1.08 |

| complex128 | 1024² | 2048² |
|---|---|---|
| scalar | 13.5 | 54.0 to 54.4 |
| grid, main | 15.7 | 62.0 to 63.6 |
| grid, branch | 13.8 | 55.8 to 55.9 |
| grid over scalar, main | 1.16 | 1.15 to 1.17 |
| grid over scalar, branch | 1.03 | 1.03 |

With a potential at 2048², complex64: scalar 10.3, grid 15.2 on main and 11.2 on the
branch (1.49 to 1.10). The run also no longer holds the real intensity buffer (4 or 8 B a
point). The fields are main's: power and summed real part after 10 steps at 1024² agree
to the 13 digits printed, complex64, complex128 and with the potential. What is left of
the gap (the maps' 12 B a point, read at each of four stages) was not taken apart. A
batch in a grid medium kept the unfused stage under RK4 until 2026-12-10 ("A batch on
RK4's fused stage", below).

*complex128, split step — nothing to take.* The scalar step is cuFFT's with the store
callback, the grid one cuFFT and `grid_nl_prop`: 4.60 to 4.62 against 4.58 to 4.63 at
1024², 18.5 to 18.6 against 18.5 to 18.7 at 2048², the same with a potential (18.5 to
18.6 both). Double precision on this card is the transform's cost. 4096² was not timed
(about 12 minutes a cell).

*A map inside the batch.* Fields `(2, 4, n, n)` with maps `(2, 1, n, n)`: the maps' lead
is not the field's last leading axes, so the passes declined and cuFFT stepped the
members one launch each. `_map_over_batch` now spreads such a map over the field's shape
and the passes take it. ms a split step of the 8 fields, complex64:

| | 1024² | 2048² |
|---|---|---|
| scalar, a batch of 8 | 1.83 | 8.14 to 8.98 |
| maps shared by the batch of 8 | 2.24 | 9.42 to 9.78 |
| maps `(2, 1)`, main | 5.23 | 21.3 |
| maps `(2, 1)`, branch | 2.23 to 2.24 | 8.44 to 9.06 |

The spread maps are copied at the field's size, 12 B a point a member where shared maps
are 12 B a point for the batch, at every segment opened; at 8 members that costs nothing
measurable against the shared maps. More members, and a run cut into segments by a
callback, were not timed. The sums agree with main's to 1e-10. A potential batched
inside the batch was still declined here; the passes take it since 2026-12-10 (CHANGELOG,
"CUPY's fused-axis passes take a potential batched inside the batch").

Configuration: main `54e3b1a2`, branch `b4a77ce6` (the timings) and `129e5225` (the
sums; it changes the allocation only). n2 -1.6e-9 m²/W, alpha 0.5 /m and Isat 1e5 W/m²,
each ramped by 0.5 to 1.5 across the grid for a grid medium, the inner maps' second
member 1.1 times the first; a Gaussian of waist 2.23 mm in a window of four waists, step
asked 1e-4 m; ms a step taken (1.8 / 7.18 split steps a step asked at 1024² / 2048²,
1 / 2.54 / 10.1 RK4 steps), slope between 10 and 60 steps asked, best of 3, one process a
cell, two rounds, one job a tree on the box through its queue.

### A batch on RK4's fused stage (2026-12-10)

A batch stepped off the fused stage: `NLSE._can_fuse` refused any batch axis, so a scalar
batch took `rk4_rhs_fused` and the stage update apart, and a batch in a grid medium the
unfused stage (a copy, the transform, `square_mod`, `grid_rk4_nl_rhs`, the update).
`_can_fuse` is now `nl_length == 0`: the stage transforms the whole batch once and runs
its kernel once per member, with that member's numbers, maps and potential (`per_member`
on CUPY; `_member_launches` and a `global_offset` on OpenCL). `rk4_rhs_fused` and
`has_fused_rk4_rhs` are deleted. RTX 3050, ms an RK4 step taken by 8 fields, main to the
branch, the better of two interleaved rounds:

| CUPY | 1024², complex64 | 1024², complex128 | 2048², complex64 |
|---|---|---|---|
| scalar | 22.24 to 19.37 | 108.4 to 100.7 | 90.5 to 79.1 |
| scalar, a potential | 22.93 to 20.08 | 109.2 to 101.4 | 91.4 to 81.7 |
| grid medium | 29.30 to 21.38 | 113.4 to 103.3 | 107.2 to 85.5 |
| grid medium, a potential | 30.03 to 22.03 | 119.6 to 104.4 | 122.5 to 89.2 |
| maps inside a batch `(2, 4)` | 29.29 to 21.34 | 118.3 to 103.2 | 115.6 to 82.5 |

| OpenCL | 1024², complex64 | 1024², complex128 | 2048², complex64 |
|---|---|---|---|
| scalar | 26.38 to 22.84 | 114.1 to 103.9 | 129.8 to 115.7 |
| scalar, a potential | 27.04 to 23.52 | 114.1 to 104.6 | 132.4 to 118.7 |
| grid medium | 33.60 to 24.80 | 123.5 to 106.7 | 154.7 to 124.9 |
| grid medium, a potential | 34.23 to 25.45 | 124.8 to 107.7 | 161.3 to 126.4 |
| maps inside a batch `(2, 4)` | 33.59 to 24.81 | 123.8 to 106.3 | 152.6 to 124.6 |

The two rounds agree within 2 % on the branch; main's spread up to 12 % in the grid cells
(107.2 and 120.0 at 2048² on CUPY), so the table holds its better round. One field alone
steps in 2.448 ms on CUPY before and after (1024², complex64, one round): the batch of 8
now costs what 8 single fields cost (19.6 ms), and a grid medium 1.10 times the scalar
batch on CUPY, 1.09 on OpenCL (1.32 and 1.27 before). In complex128 the stage's
arithmetic is most of the step and the gain is 8 to 16 %. The outputs' sums are main's
to the 13 digits printed in the 28 cells compared at 256² (both backends, complex64 and
complex128, with and without a potential, maps and a potential inside the batch);
against the CPU the new value tests agree to 3.7e-7 (complex64) and 3.6e-16
(complex128). 2048² in complex128 was not timed (about 5 minutes a cell).

*A potential batched inside the batch, split step.* `_map_over_batch` spread a medium's
maps over the field's shape (the entry above); a potential `(2, 1, n, n)` for fields
`(2, 4, n, n)` now takes the same way into CUPY's fused-axis passes. ms a split step of
the 8 fields, complex64, two rounds:

| | 1024² | 2048² |
|---|---|---|
| main | 4.28, 4.27 | 16.2, 18.4 |
| branch | 1.92, 1.91 | 7.41, 8.26 |
| branch, one potential shared by the 8 | 1.89 to 1.92 | 6.76 to 8.92 |

The sums agree with main's to 4e-10 in complex64 and are identical in complex128.

Configuration: RK4: main `1f8d1093` against the branch's `7ab6f6a0`; the
potential: main `29543955` against `2cbb65b0`. The workload of the entry above (n2
-1.6e-9 m²/W, alpha 0.5 /m, Isat 1e5 W/m², ramped by 0.5 to 1.5 across the grid for a
grid medium; a Gaussian of waist 2.23 mm in a window of four waists, step asked 1e-4 m);
ms a step taken, slope between 10 and 60 steps asked, best of 3, one process a cell, one
job a tree on the box through its queue.

(cpu-numba-scipy-fft)=
## CPU (native kernels and FFTW)

The earlier entries below describe numba kernels on `scipy.fft` (pyFFTW
before it): FFTW 3.3.11 replaced the transform on 2026-11-28 and libnlse_cpu's
kernels replaced numba on 2026-11-29, both below.

**scipy.fft instead of pyFFTW — deployed** (`b69a42e`). Per step, best of 5 on
the slope between 20 and 220 steps:

| case | pyFFTW | scipy | |
|---|---|---|---|
| 512 split_step | 1.778 ms | 0.681 ms | 0.38x |
| 1024 split_step | 6.528 ms | 1.846 ms | 0.28x |
| 1024 RK4 | 27.637 ms | 11.540 ms | 0.42x |

FFTW only wins where it is vectorized, and on arm64 no prebuilt pyfftw is —
neither the PyPI wheel nor conda-forge ships NEON codelets. Deleting it also
removed disk wisdom and its staleness check, the `FFTW_MEASURE` save/restore,
the vector-codelet detector, and
[`benchmarks/check_fftw.py`](https://github.com/taladjidi/NLSE/blob/10102cf307c01a74e00b3e40452cac9450955f25/benchmarks/check_fftw.py); `backends/cpu.py`
went 402 → 132 lines.

*Challenged on x86 on 2026-11-27*, in the next entry: pyFFTW is ahead only at
512². The transform stays behind the `Backend` interface all the same.

**The transform libraries, measured again — nothing taken** (2026-11-27). The
two rejections, pyFFTW above and vDSP under "What is left on macOS", were
measured on arm64 only and against older libraries. `scipy.fft` changed
underneath in the meantime: from scipy 1.18 its transform is ducc, the
successor of pocketfft ([release notes](https://docs.scipy.org/doc/scipy/release/1.18.0-notes.html#scipy-fft-improvements)).

*x86.* Ryzen 3 4100 (4 cores, 8 threads, AVX2, L3 4 MiB), `fft2` + `ifft2` in
place, min over 15 × 5, interleaved in one process, each library at its best
thread count; numpy 2.5.5, pyFFTW planned with `FFTW_MEASURE`:

:::{figure} img/charts/fft-libraries-ryzen.svg
:alt: Bar chart of the table below: milliseconds of fft2 + ifft2 for scipy, the ducc0 wheel, mkl_fft and pyFFTW, and scipy's time over each, per dtype and grid, on the Ryzen 3 4100.

Ryzen 3 4100, fft2 + ifft2 in place, min over 15 × 5, each library at its best thread count: ms (scipy hatched), then scipy's time over each library's. mkl_fft has no bar at complex64 2048², where it returned a wrong result.
:::

<details>
<summary>The numbers</summary>

<!-- chart: fft-libraries-ryzen -->

| | scipy 1.18.1 | ducc0 0.42.0 wheel | mkl_fft 2.4.0 | pyfftw 0.15.1 |
|---|---|---|---|---|
| complex64 512² | 1.330 ms | 1.189 (1.12x) | 0.610 (2.18x) | 0.740 (1.80x) |
| complex64 1024² | 7.694 ms | 6.256 (1.23x) | 4.947 (1.56x) | 8.048 (0.96x) |
| complex64 2048² | 28.657 ms | 29.291 (0.98x) | **wrong** | 28.630 (1.00x) |
| complex128 512² | 2.165 ms | 1.354 (1.60x) | 1.457 (1.49x) | 1.781 (1.22x) |
| complex128 1024² | 13.894 ms | 11.732 (1.18x) | 11.940 (1.16x) | 13.986 (0.99x) |
| complex128 2048² | 46.922 ms | 42.413 (1.11x) | 51.356 (0.91x) | 59.316 (0.79x) |

</details>

- The `ducc0` wheel is a newer release of the library scipy carries (0.42.0
  against 0.40) and a different build: its binary holds AVX and AVX-512 code
  (357k `ymm` and 140k `zmm` instructions under `objdump -d`), scipy's none.
  Which of the two gives the lead was not isolated, nor why the lead is gone
  at complex64 2048².
- pyFFTW stays rejected, now on x86 too: it is ahead at 512² only. The runs
  move by more than the gaps at 1024²: an earlier run of the same script had
  pyFFTW at 7.316 ms against scipy's 7.370 there, and scipy's 512² at 1.080 ms.
- `mkl_fft` is the fastest for complex64 at 512² and 1024², and **returns a
  wrong result** for complex64 2048² on 4 or 8 threads (`ifft2(fft2(a))` off
  by 1.4; one thread, 1024², 4096² and complex128 are right).
- 4096² was not timed on the box.

*vDSP threaded by hand, through the interleaved API.*
`vDSP_DFT_Interleaved_Execute` takes interleaved complex, so the split-complex
conversion the earlier entry counted is not needed. M3 Max, rows of an n × n
complex64 array in place, ns per point per 1D transform, min of 15, against
ducc0 0.42.0, machine under load (load average 4 to 6):

| | ducc0, 1 thread | vDSP, 1 thread | ducc0, 12 threads | vDSP, `prange` on 12 |
|---|---|---|---|---|
| 1024² | 1.079 | 0.706 | 0.205 | 0.303 |
| 2048² | 1.250 | 0.704 | 0.188 | 0.241 |
| 4096² | 1.701 | 0.890 | 0.220 | 0.282 |

vDSP is 1.5 to 1.9x faster on one thread and loses on twelve, by 1.5x at
1024² and 1.3x at 2048² and 4096². It stops scaling after two threads even
when each thread has its own 1 MiB buffer and shares only the setup: 0.684 ns
per point per thread on one or two threads, 2.442 on twelve, where ducc0 goes
1.290 → 1.564. The cause was not identified. Rejected again, on rows alone;
the column pass was not reached.

*Decision.* Nothing taken. `mkl_fft` is rejected for the wrong result alone:
where it is right it is ahead for complex64, by 1.56x at 1024². pyFFTW is
ahead at 512² only. The `ducc0` wheel is right everywhere and gives 1.18x to
1.23x of the transform at 1024² and 0.98x to 1.11x at 2048²; it is not taken
as it stands, a second copy of what scipy ships for that much on one machine,
with 4096² and arm64 not timed. It is the one to time first if x86 CPU runs
matter.

**FFTW 3.3.11 built from source, in the native core — deployed** (2026-11-28).
`native/cpu/fftw.cmake` builds FFTW with every SIMD flavour of the
architecture, chosen at run time (AVX2 codelets on the Ryzen, NEON on the M3
Max, read back with `fftw_print_plan`); pyFFTW's wheels had none on arm64.
`fft2` + `ifft2` in place, interleaved against `scipy.fft` (`workers=-1`) in
one process, min of 7 rounds, `FFTW_MEASURE` on every usable thread:

:::{figure} img/charts/fftw-native.svg
:alt: Bar chart of the table below: milliseconds of fft2 + ifft2 for scipy and the native FFTW on the Ryzen 3 4100 and the M3 Max, and scipy's time over FFTW's, per dtype and grid.

fft2 + ifft2 in place, min of 7 rounds, FFTW_MEASURE on every usable thread: scipy (hatched) against FFTW on each machine, then scipy's time over FFTW's; both machines loaded (see below).
:::

<details>
<summary>The numbers</summary>

<!-- chart: fftw-native -->

| | Ryzen, scipy 1.18.1 | Ryzen, FFTW t=8 | M3 Max, scipy 1.18.0 | M3 Max, FFTW t=16 |
|---|---|---|---|---|
| complex64 1024² | 8.61 ms | 7.52 (1.14x) | 0.986 ms | 0.927 (1.06x) |
| complex64 2048² | 33.29 ms | 24.66 (1.35x) | 4.47 ms | 4.13 (1.08x) |
| complex64 4096² | 139.6 ms | 140.7 (0.99x) | 21.81 ms | 18.27 (1.19x) |
| complex128 1024² | 10.71 ms | 9.99 (1.07x) | 1.70 ms | 1.55 (1.09x) |
| complex128 2048² | 50.66 ms | 48.77 (1.04x) | 7.91 ms | 6.46 (1.23x) |
| complex128 4096² | 248.6 ms | 236.3 (1.05x) | 36.14 ms | 27.53 (1.31x) |

</details>

- The Ryzen ran at load 2-8, the M3 Max at 3-16. On the Ryzen, 4 threads
  beat 8 at 4096² in that run (1.26x and 1.41x scipy); timed again by count,
  interleaved in one process (a script timing the transforms alone by thread
  count, not kept; load 1.8-2.3), 8 beat 4 at
  4096² complex64 (116.5-116.8 ms against 124.8-128.0): the count is the
  tuner's, measured in the step (below).
- `FFTW_ESTIMATE` is rejected for the 2D transform: its column pass ran 5-25x
  slower than scipy (Ryzen, 4096² complex64: 491 ms of columns against 13.7 ms
  of rows). `FFTW_MEASURE` costs 1-37 s of planning per grid, once per
  machine: its wisdom is kept in `fftw_wisdom/` in the cache directory.
- Data off FFTW's alignment runs on a second `FFTW_MEASURE` plan, made with
  each plan (`FFTW_UNALIGNED`) from its wisdom and kept in the same file
  (2026-11-29). FFTW 3.3.11 aligns on 16 B in both builds
  (`fftw_alignment_of`, NEON and SSE2/AVX2). numpy's arrays and the solvers'
  fields sit on it; off it lie a view 8 B off, the odd grids of a contiguous
  complex64 batch of odd NY·NX, and every other staged complex64 row of odd
  length. Until then a view and a row ran on an `FFTW_ESTIMATE` plan made on
  their first call, under the planner's lock; only the batch had a measured
  one. `fft2` + `ifft2` in place on data 8 B off, against the same plan on
  aligned data, best of 7 rounds interleaved in one process
  (a script not kept; 16 threads on the M3 Max, 8 on the Ryzen): with
  that `ESTIMATE` plan (e02e8ee), copying through an aligned buffer in C (a
  variant, not kept), and the measured plan (this library). Ryzen at load
  1.1-4.6, M3 Max at 3.5-5.9 where recorded:

  | | Ryzen: ESTIMATE | copy | measured | M3 Max: ESTIMATE | copy | measured |
  |---|---|---|---|---|---|---|
  | complex64 1024² | 2.58x | 1.42x | 1.03x | 1.50x | 1.53x | 1.12x |
  | complex64 2048² | 6.09x | 1.66x | 1.04x | 11.07x | 1.57x | 1.10x |
  | complex64 4096² | 9.82x | 1.89x | 1.22x | 5.15x | 1.43x | 0.95x |
  | complex128 1024² | 3.68x | 1.67x | 0.91x | 7.79x | 1.58x | 1.15x |
  | complex128 2048² | 4.90x | 1.69x | 1.06x | 6.93x | 1.76x | 1.13x |
  | complex128 4096² | 9.78x | 2.15x | 1.30x | 7.08x | 1.73x | 1.31x |

  On the same data dfff965's `scipy.fft` takes 0.81-1.20x the measured
  plan's time on the Ryzen and 0.95-1.19x on the M3 Max; the Ryzen's 0.81x,
  at 1024² complex64, is FFTW on 8 threads losing there on aligned data too
  (6.91 ms against scipy's 5.82), where the tuner keeps 6. The first call
  off the alignment plans nothing (0.00-0.20 s, its execution included). The
  first run on a grid, from an empty cache, e02e8ee's library then this one,
  interleaved by grid, s (M3 Max at load 3.3-12.8, Ryzen at 1.2-4.0):

  | | Ryzen c64 | Ryzen c128 | M3 Max c64 | M3 Max c128 |
  |---|---|---|---|---|
  | 1024² | 7.5 → 12.1 | 8.8 → 12.7 | 3.2 → 5.2 | 3.8 → 3.9 |
  | 2048² | 22.0 → 35.5 | 29.7 → 45.9 | 9.8 → 16.9 | 11.8 → 12.0 |
  | 4096² | 84.9 → 147.7 | 113.3 → 168.2 | 35.7 → 65.4 | 37.9 → 38.1 |

  On the M3 Max the complex128 plan of data off the alignment costs next to
  nothing once the aligned one's wisdom is loaded: 10.1 s for both at 4096²,
  where without that wisdom (a variant) they took 10.5 and 10.6 s; why was
  not looked into. The lock a
  tuning holds goes stale after 420 s, 2.5 times the longest of these.
  Rejected: planning that plan on the first call off the alignment, then
  writing its wisdom from Python: it spares the first run that plan for data
  that rarely comes, at the cost of a new export and a second wisdom write.
- The blocked step's rows are staged (`NLSE_CPU_FFT_STAGED`): each row is
  copied into its thread's aligned buffer and transformed out of place from
  there back into the field, one single-threaded `FFTW_MEASURE` plan of one
  row. The first pass is bound by memory bandwidth on the Ryzen; FFTW looping
  over the rows in place reads them out of order and lost to scipy's rows at
  every block (2048² complex128, 4 threads: 6.38-6.97 ms against 6.05-6.64).
  Staged, it wins at each grid, both machines, both directions. First pass
  alone, interleaved in one process, median of 3 runs, each side at its best
  block (rows per block), ms forward / inverse:

  | | Ryzen, scipy | Ryzen, staged | M3 Max, scipy | M3 Max, staged |
  |---|---|---|---|---|
  | complex64 1024² | 1.335 / 1.332 | 0.886 / 0.916 | 0.480 / 0.493 | 0.390 / 0.409 |
  | complex64 2048² | 3.322 / 3.350 | 2.797 / 2.739 | 1.044 / 1.066 | 0.811 / 0.802 |
  | complex64 4096² | 12.81 / 12.92 | 10.64 / 11.06 | 3.548 / 3.642 | 2.889 / 2.838 |
  | complex128 1024² | 1.647 / 1.647 | 1.480 / 1.458 | 0.627 / 0.636 | 0.504 / 0.480 |
  | complex128 2048² | 6.045 / 6.088 | 5.360 / 5.319 | 1.637 / 1.624 | 1.423 / 1.389 |
  | complex128 4096² | 25.04 / 25.24 | 21.84 / 21.39 | 6.259 / 6.238 | 4.891 / 5.027 |

  The Ryzen on 4 threads, the M3 Max on 12 (16 at 4096² complex64), at load
  6-7. Staged in place (copy in, transform, copy back) loses on the M3 Max at
  4096² complex64 (6.27 ms against 3.55); `FFTW_DESTROY_INPUT` gains nothing
  consistent; `FFTW_PATIENT` plans 8-10x longer for the same spread.
- One row's `FFTW_MEASURE` plan differs from one planning to the next, and
  the plans' times in the threaded pass by up to 4.1-5.0% (Ryzen, 4096²
  complex64, 5 plans), against 0.3-0.6% for one plan timed again; the time
  of a plan on one thread does not rank them. So the tuner measures 5 row
  plans, 0.1-0.3 s each on the Ryzen and 0.02-0.05 s on the M3 Max, times
  each in the step, and keeps the fastest's wisdom in a file of its own: the
  same plan, and the same bits, for every later process on the machine.
  This replaced the buffered/unbuffered choice of the earlier row plans.
- The steady step at each side's tuner choice, against the kernels tip
  (`dfff965`, scipy.fft), interleaved in one process, each side with its own
  cache; paired median of native/kernels over 7 rounds (15 at the M3 Max's
  1024²), Ryzen at load 1.9-3.8, M3 Max at 5.9-11.3:

  | | Ryzen c64 | Ryzen c128 | M3 Max c64 | M3 Max c128 |
  |---|---|---|---|---|
  | 1024² | 0.852 | 0.852 | 0.971 | 0.965 |
  | 2048² | 0.845 | 0.865 | 0.859 | 0.798 |
  | 4096² | 0.849 | 0.884 | 0.887 | 0.884 |

  The Ryzen blocks everywhere, on 4 threads; the M3 Max steps unblocked at
  1024² and 2048² complex128. Unblocked on the Ryzen at 4096², 5 rounds:
  0.975 (complex64) and 0.826 (complex128). With the 2D transforms' count
  tuned (next item), Ryzen at load 2.6-3.9, M3 Max at 6.3-9.9: 0.844, 0.842,
  0.847 and 0.857, 0.815, 0.863 on the Ryzen; 0.749, 0.868, 0.886 and 0.888,
  0.848, 0.890 on the M3 Max (1024² to 4096², complex64 then complex128).
- The 2D transforms' thread count is the tuner's: it times the unblocked
  step with the plans on the pool, 3/4 of it and the fastest cores' count
  (Ryzen: 8 and 6; M3 Max: 16 and 12), and keeps the fastest. The count
  kept, and the unblocked step on it against the pool, paired median of 7
  rounds interleaved in one process (a script not kept), Ryzen at load
  3.3-7.3, M3 Max at 6.7-10.4:

  | | Ryzen c64 | Ryzen c128 | M3 Max c64 | M3 Max c128 |
  |---|---|---|---|---|
  | 1024² | 6: 1.119x | 6: 1.042x | 12: 1.321x | 12: 1.078x |
  | 2048² | 8, the pool | 6: 1.059x | 12: 1.185x | 16, the pool |
  | 4096² | 8, the pool | 8, the pool | 12: 1.023x | 16, the pool |

  The transforms alone (the thread-count script above) pick the same count but at 2048²
  complex128: on the Ryzen 8, by 1.03x (44.3 ms against 45.7), where the
  step is 1.059x faster on 6; on the M3 Max 12, by 1.13-1.17x (6.50-6.55 ms
  against 7.43-7.59), where two tunings of the step kept 16 and 12. The
  first run on a grid, from an empty cache, before and after, s (M3 Max at
  load 1.6-9.6, the earlier runs' load unrecorded; Ryzen at 1.9-4.6):

  | | Ryzen c64 | Ryzen c128 | M3 Max c64 | M3 Max c128 |
  |---|---|---|---|---|
  | 1024² | 5.0 → 7.6 | 6.2 → 8.1 | 1.7 → 3.0 | 2.6 → 4.0 |
  | 2048² | 14.2 → 24.8 | 19.8 → 29.1 | 6.0 → 9.8 | 8.0 → 11.4 |
  | 4096² | 54.4 → 120.0 | 79.6 → 107.5 | 21.7 → 34.3 | 26.3 → 36.9 |

  Each count is planned with `FFTW_MEASURE`, once per machine.
- Re-test if scipy's transform gains SIMD codelets, or the core moves the
  blocked step into C.

*Challenge this* if Accelerate documents how the DFT routines are meant to be
called from several threads, if a `mkl_fft` release fixes the 2048² result, or
if scipy's wheels come with the AVX code the `ducc0` wheel has.

**numba threads started before any vendored OpenMP loads — deployed**
(`87b3b4e`). Two OpenMP runtimes in one process segfault at the first `prange`.
The guard lived in `NLSE/kernels/cpu.py` until its last parallel kernel moved
to libnlse_cpu, whose own pool owns no OpenMP runtime.

**`alpha == 0` rotation instead of a complex exponential — deployed.** When
lossless, the exponent is purely imaginary, so the step is a rotation computed
with `cos`/`sin` on a real angle instead of `exp` on a complex one. Worth
1.33x on the kernel (`nl_prop` 2.707 ms → `nl_prop_without_V` 1.695 ms at
2048², though that pair also differs by the `V` read).

**A polynomial sine and cosine, so the lossless kernels vectorize — deployed**
(2026-07-31). `np.sin`/`np.cos` lower to a call to `___sincos_stret` per
element, and an opaque call in the loop body stops LLVM vectorizing at all —
which is the whole reason the nonlinear kernels sat at 15% of bandwidth.
`_sincos` in `kernels/cpu.py` does Cody-Waite reduction into [-π/4, π/4] and
fdlibm's minimax polynomials instead, branchlessly.

Interleaved in one process, min-of-15, on the shipped kernel body:

| | complex64 1024²/2048² | complex128 1024²/2048² |
|---|---|---|
| libm (before) | 0.531 / 1.716 ms | 0.498 / 1.651 ms |
| polynomial | 0.399 / 1.188 ms — **1.33x / 1.44x** | 0.380 / 1.231 ms — **1.31x / 1.34x** |

End to end that is ~1.05–1.07x on a 2048² step here and within noise at 1024²,
the kernel holding only ~17% of a step on this machine.

**Confirmed on x86, and it is worth more there** (NVIDIA box, Linux, 2026-07-31,
`--baseline main --rounds 4`, the fixed guard). `1024/split_step` 9.600 → 7.850 ms,
**1.22x**, the only cell to clear its own 10.1% noise, and 0.79x on an earlier
independent run. The reason is that `numba.core.config.USING_SVML` is `False`
there too, so libm sincos is scalar on that box as well, while its FFT is
relatively much faster across many cores — for a ~1.4x kernel to give 1.22x
end to end, the nonlinear kernel must hold roughly three quarters of a step
rather than the sixth it holds here.

The RK4 cells are an unplanned control and they behave: 1.00–1.07x across both
runs, never clearing their floor. `split_step` goes through
`square_mod_nl_prop` and so through `_sincos`; RK4 goes through `rk4_nl_rhs*`,
which computes the right-hand side with no exponential at all and was not
touched. Noise does not sort itself by which kernel was edited. Accuracy: 1.5 ulp against numpy, flat from
|θ| < π/4 to |θ| < 5e8; against a libm twin with identical arithmetic, 3.5e-16
in complex128 and bit-identical in complex64. The complex128 work-precision
table is unchanged to six significant figures except the 6th digit of the two
finest steps, where the solver's own error is already within 5x of the
reference's self-consistency floor.

Two things this depends on, both easy to undo by accident. The kernels calling
`_sincos` carry a fast-math set that omits `reassoc`, because reassociation
rewrites `(x - k·P1) - k·P2` into `x - k·(P1+P2)` and collapses the split that
makes the reduction exact — with it on, the error grows with the argument
(4e-11 by |θ| = 1e6 instead of 3e-16). numba inlines `_sincos` into its caller,
so it is the *caller's* flags that reach LLVM. Isolating that flag change on
its own measured 0.97–1.02x, so it costs nothing; the win is all polynomial.

**The same treatment for the lossy kernels — deployed** (2026-07-31). `_sincos`
only reached the `alpha == 0` branch; with losses the exponent is complex and
numba calls libm, which is why `nl_prop` stayed at 15% of bandwidth against
`nl_prop_without_V`'s 28%. `_cexp` splits it as `exp(a+ib) = exp(a)(cos b + i sin b)`
— the split the OpenCL kernel has always used — over a new `_exp`, at all six
complex-exponential sites. Written through the complex argument rather than
against `alpha`, so it holds for a real or a complex potential.

| | complex64 1024²/2048² | complex128 1024²/2048² |
|---|---|---|
| libm (before) | 0.756 / 2.676 ms | 0.784 / 2.827 ms |
| polynomial | 0.534 / 1.730 ms — **1.42x / 1.55x** | 0.580 / 1.938 ms — **1.35x / 1.46x** |

1 ulp against numpy across the full double range; 5.1e-16 against a libm twin
with matched arithmetic and flags in complex128, bit-identical in complex64;
the work-precision table with losses on is unchanged to every printed digit.

Two traps worth keeping. `math.ldexp` is the obvious way to apply the `2**k`
and is *also a call*, which is the entire problem — with it the kernel measures
0.85x, slower than the libm it replaced, while writing the exponent field
directly gives 1.5x. And that write must happen in two halves: a single
`(k + 1023) << 52` overflows the field for large `|k|`, and the wrap turned
`exp(-1e4)` into `inf` instead of `0` — the opposite answer, which would spread
through the field as NaN. The argument is clamped to where `exp` saturates
anyway; clamping `k` instead would leave the polynomial an argument it is not
valid on.

**Why this stays on the CPU and is not shared C — considered, rejected.** The
tempting move is one C implementation of `_sincos`/`_exp` for all four
backends. It does not pay, and the reason is that the CPU's problem was never
the arithmetic:

- The **structure** is already shared. `cl_source/kernels.cl` splits the complex
  exponential into `exp` and `sincos` exactly as `_cexp` now does, and that C is
  already shared with CUDA through `kernels/templating.py`.
- On the **GPUs there is no call to break**. OpenCL, CUDA and Metal lower `exp`
  and `sincos` to hardware, and SIMT execution needs no auto-vectorization. A
  hand-rolled polynomial there only adds registers, and register pressure is
  the measured CL bottleneck. The ceiling is known: removing the CL exponential
  *entirely* gains ~1.3x, and `native_exp`/`native_sin`/`native_cos` gained 2%,
  inside the noise.
- **numba cannot consume C** cheaply. Reaching a C routine per element means
  ctypes/cffi — a call in the loop body, which is precisely what made the CPU
  kernels slow. The LLVM-level route (`@intrinsic`) takes llvmlite IR, not C.

So the duplication is one screenful of coefficients, and it buys each backend
the form its own compiler wants. Revisit only if a backend ever loses its
hardware transcendental.

**Grid-stride and blocked loops — rejected** (2026-07-31). The idea was that
`prange` over a flat range lets a thread start off a vector boundary and leaves
a scalar remainder per chunk, so an explicitly blocked loop would let every
thread start aligned. Measured on the memory-bound kernels, interleaved,
min-of-9, complex64:

| variant | 1024² | 2048² |
|---|---|---|
| `apply_propagator` flat (shipped) | 0.157 ms | 0.522 ms |
| rows (`prange` outer, serial inner) | 0.170 (0.93x) | 0.573 (0.91x) |
| blocked, 256–16384 elements | 0.183–0.193 (0.82–0.86x) | 0.567–0.578 (0.90–0.92x) |
| `rk4_axpy` flat (shipped) | 0.161 ms | 0.555 ms |
| blocked, 1024–16384 | 0.187–0.203 (0.79–0.86x) | 0.594–0.603 (0.92–0.94x) |

Every variant is slower. numba's default scheduling already does the right
thing and the block bookkeeping is pure overhead.

The premise is also wrong for the kernels that most need help. The nonlinear
kernels cannot be vectorized by any loop shape: the arm64 assembly shows an
indirect call to `___sincos_stret` per element (`blr` through the GOT — a
`bl _sin` search misses it). An opaque scalar call in the loop body blocks
vectorization regardless of alignment. Loop shape governs vector load/store
efficiency, which is exactly what these kernels are *not* limited by.

*Challenge this* if the nonlinear kernels ever stop calling libm — see the open
entry below — because then vectorization becomes possible and alignment starts
to matter. Note also that `backends/cpu.py` allocates with plain `np.zeros`
since pyFFTW's aligned allocator went away with `b69a42e`; restoring alignment
is one line if it ever matters.

**complex64 kernels compute in float32 — deployed** (2026-11-26). numba widens
a float32 that meets a Python float, a float64 argument or an int literal. The
solver passes `dz`, `alpha`, `g` and `Isat` as Python floats and the polynomial
constants were float64, so every nonlinear and RK4 right-hand-side kernel ran
its complex64 loop in double, on half as many lanes, and converted back at the
store. The scalars are now cast to the field's real type at kernel entry, the
shared constants are exact in float32, and a float32 angle or exponent gets its
own polynomial ([cephes `sinf.c`](https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/sinf.c#L108-L122),
[`expf.c`](https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/expf.c#L70-L122)),
picked by `numba.extending.overload` on the type. complex128 keeps its code:
bit-identical per kernel and through nine solver runs.

A script not kept, 40 rounds (Mac) and 30 (box), 1024², min over rounds × 5
calls, `main`'s kernels and the branch's interleaved in one process. Mac: M3
Max, 16 threads, numba 0.66.0. Box: Ryzen 3 4100, 8 threads, AVX2, numba 0.68.1.

| kernel | Mac, `main` → branch | box, `main` → branch |
|---|---|---|
| `_square_mod_nl_prop`, lossless | 0.423 → 0.298 ms (1.42x) | 0.942 → 0.585 ms (1.61x) |
| `_square_mod_nl_prop`, lossy | 0.694 → 0.496 (1.40x) | 1.536 → 0.696 (2.21x) |
| `_square_mod_nl_prop_v` | 0.713 → 0.496 (1.44x) | 1.599 → 0.735 (2.18x) |
| `_square_mod_rk4_nl_rhs` | 0.184 → 0.126 (1.45x) | 0.846 → 0.848 (1.00x) |
| `rk4_axpy` | 0.153 → 0.134 (1.14x) | 0.855 → 0.865 (0.99x) |
| `rk4_accumulate` | 0.132 → 0.118 (1.12x) | 0.850 → 0.865 (0.98x) |
| `_rabi_coupling` | 0.182 → 0.180 (1.01x) | 1.324 → 1.324 (1.00x) |
| complex128 `_square_mod_nl_prop` | 0.429 → 0.427 (1.01x) | 1.344 → 1.319 (1.02x) |
| complex128 `_square_mod_nl_prop_v` | 0.868 → 0.864 (1.00x) | 1.684 → 1.697 (0.99x) |

The RK4 kernels are traffic on the four-core box and do not move there. A whole
lie step (a script not kept, 30 rounds: both transforms, the propagator multiply and the
fused kernel) gains less, since the transforms are most of it:

| size, case | Mac, `main` → branch | box, `main` → branch |
|---|---|---|
| 512², lossless | 0.617 → 0.551 ms (1.12x) | 1.076 → 0.980 ms (1.10x) |
| 512², lossy with `V` | 0.642 → 0.588 (1.09x) | 1.591 → 1.404 (1.13x) |
| 1024², lossless | 1.688 → 1.572 (1.07x) | 8.655 → 6.833 (1.27x) |
| 1024², lossy with `V` | 2.056 → 1.860 (1.11x) | 9.478 → 7.159 (1.32x) |
| 2048², lossless | 6.277 → 5.815 (1.08x) | 35.970 → 35.015 (1.03x) |
| 2048², lossy with `V` | 7.377 → 6.755 (1.09x) | 38.702 → 35.095 (1.10x) |

On the box a step costs 3.7 ns a point at 512² and 8.3 at 2048²: past its
4 MiB of L3 the transforms are bound on memory, and they are nine tenths of the
step.

*Rounding.* In units of 2^-24 relative to the value (one rounding of a float32),
against the complex128 kernel on float32-representable inputs. `main` computed
in double and rounded once at the store, which is the best a complex64 kernel
can do: 1.0 at most, 0.42 rms.

- **Lossless rotation.** `a * (cos + i sin)` with a float32 cosine does not
  reach that: the cosine is rounded next to 1 and `|a|^2` shrinks by 0.04 a
  step on average, always the same way. `_rotate32` writes it as a sum,
  `a + a * ((cos r - 1) + i sin r)`, then multiplies by `i**k` with a swap and
  two signs. The increment is small, so is its rounding, and `a` is rounded
  once. Up to 0.1 rad a step, which is what the solver takes by default, the
  result has `main`'s rounding: 0.99 at most (1.03 on the box), 0.42 rms, and a
  mean change of `|a|^2` under 0.0001 (the script that timed the kernels above,
  2^20 points).
- **Phases near 1 rad.** 2.1 at most on the Mac and 2.9 on the box, where
  `main` gives 1.5; through the kernels that take a potential, up to 3.9 with a
  mean change of `|a|^2` of -0.01 to -0.03 a step (a check script, not kept; 256²). The
  angle is reduced in float32, and that rounding is not in sum form.
- **Large phases.** The error grows as the phase times the relative error of
  the phase, on `main` too, where `|A|^2` was already a float32: 10.8 at 10 rad.
  The branch gives 12.7 on the Mac and 28.5 on the box. The difference is the
  saturation division: under `arcp`, LLVM divides float32 vectors on x86 with
  `vrcpps` and one Newton step (three `vrcpps` in the loop, no `vdivps`).
  Dropping `arcp` was not tried: at 0.1 rad it moves the maximum from 0.99 to
  1.03. Past 8192 rad the float32 reduction itself stops being exact, and past
  about 3e7 rad the result is no longer bounded, where `main`'s was: a float32
  phase is already worth nothing there, its spacing being 2 rad.
- **Decay.** cephes states 1.7e-7 for its `expf`, which is 2.9, and a decay
  multiplies the whole value. The lossy, frozen-loss and complex-potential
  branches reach 2.3 to 4.5 at most, 0.66 to 1.11 rms, with a mean change of
  `|a|^2` within 0.013 (lossy, `alpha dz` = 0.02) and of +0.03 to +0.09
  (frozen, `alpha dz` = 0.74). The RK4 right-hand sides reach 2.4 to 5.1 on
  `k`, which enters the field multiplied by the step. Not put in sum form:
  nothing is conserved there, and see the end-to-end table.
- **Rabi coupling stays in double**, on purpose. Rounded to float32, `cos` and
  `sin` leave the unit circle by up to 2^-24 and every step then moves the total
  power the same way, by up to 1. In double the mean change is 0.002, and the
  loop times the same as on `main` (table above).

End to end (two scripts not kept, one running and one comparing: 512², default step, complex64 against
the complex128 run from the same float32-representable input), `main` and the
branch:

| run | steps | field error, rel. L2 | power drift per step |
|---|---|---|---|
| Kerr, lossless, lie | 176 | 4900 → 4852 | -2.77 → -2.75 |
| Kerr, lossless, strang | 176 | 4815 → 4880 | -2.75 → -2.78 |
| Kerr, lossless, yoshida | 176 | 14489 → 14401 | -8.28 → -8.25 |
| saturable, lossless, V | 96 | 666 → 678 | -2.38 → -2.43 |
| saturable, lossy | 95 | 669 → 676 | -2.45 → -2.49 |
| saturable, lossy, V, strang | 96 | 666 → 669 | -2.46 → -2.47 |
| Kerr, lossless, RK4 | 220 | 10.0 → 10.0 | 0.000 → 0.000 |
| coupled, lossless | 263 | 11180 → 11188 | -2.89 → -2.90 |
| coupled, Rabi, lossless | 263 | 11511 → 11542 | -2.93 → -2.93 |

The kernels are not what sets the complex64 error: the transforms are. One
complex64 `fft2` + `ifft2` round trip does not conserve power, by an amount
fixed by the size and the library (a script not kept: white noise, per round trip):

| size | scipy 1.18.0 | numpy 2.4.6 |
|---|---|---|
| 256² | -2.89 | -1.25 |
| 512² | -2.78 | -1.22 |
| 1024² | -2.82 | -1.29 |
| 2048² | -3.61 | -1.67 |
| 1000² | +2.04 | +4.06 |
| 1536² | -3.72 | -0.21 |

A split step pays it on the whole field every step (three times for yoshida),
and the lost power then turns into a phase error through the nonlinearity. RK4
transforms the field too, but adds the result as an increment times the step,
which is why its row reads 10 where the others read thousands. See *Open* for
the split step written the same way.

The regression test is `tests/backends/test_cpu_kernel_precision.py`: every
parallel loop of every kernel vectorized and free of double arithmetic for
complex64 with Python-float scalars, the rotation's rounding and modulus, and
the Rabi power. The scripts were not kept.

**Three-pass blocked split step — deployed, tuned per machine** (2026-11-27).
The unblocked step reads the field five times: row FFTs, column FFTs, the
propagator, the inverse, the nonlinear step. The blocked step
(`NLSE/kernels/cpu_blocked.py`) makes three passes over blocks that stay in
cache: forward row FFTs; column bands gathered, transformed, multiplied by the
y factor, transformed back and scattered times the x factor; inverse row FFTs
with the nonlinear step on each block. Python threads take static shares, and
everything inside runs without the GIL (`scipy.fft` with `workers=1`, `nogil`
numba kernels). It covers the 2D `NLSE` and `GPE` split step without a batch.

The best block is not a property of the code. On the Ryzen 3 4100 (lossless
Kerr, 8 rounds, before the tuner existed) the best block is 256 to 512 KiB, a
core's L2 (512 KiB): at 4096² complex64 16 rows give 1.46x, 8 rows 1.26x and
32 rows (1 MiB) 0.56x, and eight logical threads lose to four by 1.17 to
1.30x, a pair sharing one L2. On the M3 Max the best block is 1 MiB and 1024²
loses at every block. So the block (`BLOCK_BYTES`, 128 KiB to 2 MiB), the
threads (all, or half) and whether to block at all are measured per machine,
grid and dtype by `NLSE/backends/cpu_tuning.py` the first time a grid runs,
and kept in `cpu_blocking.json`.

`benchmarks/cpu_blocked_step.py`, NLSE lie with loss and saturation, 3 rounds
interleaved in one process, ms a step from the 10 to 60 step slope:

:::{figure} img/charts/cpu-blocking-tuned.svg
:alt: Bar chart of the table below: milliseconds a step unblocked and as tuned per grid and dtype, on the Ryzen and the M3 Max.

NLSE Lie with loss and saturation, ms a step from the 10 to 60 step slope, 3 rounds: unblocked hatched, the tuned blocked step solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-blocking-tuned -->

| machine | grid | dtype | chosen | unblocked | as tuned | gain |
|---|---|---|---|---|---|---|
| Ryzen 3 4100 | 1024² | complex64 | 64 rows x 4 | 8.158 | 7.158 | 1.14x |
| | 2048² | complex64 | 32 rows x 4 | 35.372 | 26.992 | 1.31x |
| | 4096² | complex64 | 16 rows x 4 | 145.085 | 109.630 | 1.32x |
| | 1024² | complex128 | 16 rows x 4 | 14.922 | 11.155 | 1.34x |
| | 2048² | complex128 | 16 rows x 4 | 60.808 | 45.344 | 1.34x |
| | 4096² | complex128 | 8 rows x 4 | 283.722 | 193.778 | 1.46x |
| M3 Max | 4096² | complex64 | 32 rows x 16 | 29.727 | 25.399 | 1.17x |
| | 4096² | complex128 | 32 rows x 16 | 50.917 | 40.770 | 1.25x |

</details>

Ryzen: 8 threads, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, with the scratch
mapped apart (below; on malloc scratch 2048² complex64 read 34.597, 1.02x).
The rounds at 4096² complex64 spread by 4.4% there, and fresh processes read
106.3-106.5 ms (1.37x). M3 Max: 16
threads, numpy 2.4.6, scipy 1.18.0, numba 0.66.0, Spotlight holding one core;
1024² and 2048² stay unblocked there. `main` against the branch in alternating
fresh processes agrees, median ms a step: Ryzen 1024² 7.64-8.61 to 7.19-7.68
(complex64) and 14.07-16.05 to 11.93-12.25 (complex128), 2048² complex128
60.76-61.26 to 45.14-45.24, 4096² 145.1-145.6 to 106.6-107.6 and 286.3-287.4
to 197.1-197.2; M3 Max 4096² 30.4-39.1 to 25.4-25.8 and 52.3-52.5 to 40.6. The
gain grows with background load: with a second core of the Mac held by a
video player the same cells read 1.45x and 1.53x, and 2048² 1.10x and 1.27x.

After 20 steps (lie, strang, yoshida, 2048² and 4096²) the blocked field is
within 6e-6 of the peak of the unblocked one in complex64 and 1e-14 in
complex128, and the unblocked field equals the previous one bit for bit, on
both machines. The CuPy step, which shares the hook, did not move: medians
over 6, 6 and 12 alternating pairs on the RTX 3050, complex64, 0.387-0.391
against 0.385-0.393 ms at 1024², 1.565-1.583 against 1.560-1.576 at 2048²,
8.45-8.67 against 8.49-8.69 at 4096².

The nonlinear kernels became a serial span body and a `prange` driver over
4096-element spans, so the blocked pass and the unblocked kernel run one body:
bit-identical to the previous kernel. Both trees' `square_mod_nl_prop`
interleaved in one process on the M3 Max read 0.996-1.004, and with blocking
off the whole step on the Ryzen, `main` against the branch in four alternating
fresh processes each, takes 35.41-35.58 against 35.44-35.60 ms at 2048²
complex64 and 61.03-61.21 against 60.69-61.03 at complex128 (at 1024² the
processes spread by 5-9% and the two overlap). A
span indexed `range(start, stop)` did not vectorize (4.1 against 1.6 ns a
point); slicing first did.

*The tuner.* It ranks the blocked candidates by the best of 3 interleaved
rounds of 4 steps, then times the first against the unblocked step in 5
rounds, taking turns, and blocks only for a win over 10% (`MARGIN`). Ranking
about 10 candidates and reading the winner against 3 windows of the unblocked
step compared the best of 30 with the best of 3, and chose a losing layout on
a loaded Mac. A 5% margin was tried and withdrawn: at 1024² complex128 on the
M3 Max the tuner read 1.08x inside the benchmark process for a layout that
loses 10-18% in fresh processes (lossless, 2.55-2.57 against 3.01-3.04 ms).
The plain step's `fft2` at that size has two speeds in a long-lived process,
0.84-0.87 or 1.03-1.09 ms a transform: it flips after a tuning at another
size, only when interleaved with the numba kernels, and stays. The cause is
not established (thread placement over the P and E clusters is a guess). The
10% margin gives up a real 1.07x at 2048² complex128 on the Mac (11.66-11.80
to 10.92-11.04 ms). Repeated tunings on the Ryzen, eight a cell at 1024², six at
2048² and two at 4096², with the scratch mapped apart (below): 1.21-1.25x at
1024² complex64, 64 rows every time (on malloc scratch 0.97-1.29x, and one in
eight unblocked); 1.34-1.55x elsewhere, with 16 and 32 rows and 4 and 8
threads near ties at 2048² complex64. A tuning takes 0.4-0.9 s at 1024² and 12.1-12.5 s
at 4096² complex128 on the M3 Max; 1.2-2.4 s and 21-40 s on the Ryzen.

*The scratch is a mapping of its own — fixed* (2026-11-27). The benchmark's
own tuning on the Ryzen chose 32 rows at 2048² complex64 (512 KiB, the whole
L2) on a 1.39x reading; the solver's step with that block then ran at 1.02x in
the same process, and at 27.0 to 40.0 ms from one fresh process to the next,
against 35.3-35.8 unblocked. The block was not the cause. Each thread's
scratch came from `np.empty`, and the solver builds its step late, after
arrays of up to 32 MiB have been allocated and freed: glibc has then raised
its mmap threshold (`M_MMAP_THRESHOLD` in
[mallopt(3)](https://man7.org/linux/man-pages/man3/mallopt.3.html)) and
serves the scratch from the recycled heap, on pages in the order earlier
arrays left them, where the tuner had measured on fresh ones. The same layout
on scratch allocated before anything else, or mapped apart, runs at its tuned
speed every time. That it is the physical order of the pages (a block as
large as an 8-way L2 missing on conflicts in some orders) is inferred, not
read from a counter.

`_scratch` now cuts every thread's block from one fresh private anonymous
mapping. Alternating fresh processes on the cached 32 rows, median ms a step:
`main` 36.3, 27.1, 28.3, 27.4, 27.1, the fix 27.0-27.9 five times of five,
and 26.95-27.29 ten times of ten on its two earlier forms. The same bug
reached 4096² complex64 (16 rows, 512 KiB) once another grid had run in the
process: `main` 106.4-115.8 and once 145.8 ms, as slow as unblocked, the fix
106.6-108.2 in every run. Where the block is smaller than the L2 nothing
moves (2048² complex128 45.1-45.3 against 45.3-45.6, 4096² complex128
198.5-201.0 against 197.1-197.6, 1024² at 16 and 32 rows within 0.2 ms), and
those cells do not move on `main` after another grid ran either, so the
factors and the field stay where numpy puts them. Tuning times, the first call (2.10-2.11 s at 4096² complex64) and the
peak (2124 MiB) are unchanged, the fields are those of before (2.1e-6 to
2.7e-6 of the peak in complex64, 5e-15 in complex128, unblocked equal to
`main` bit for bit). On the M3 Max the 4096² step is the same (25.1-25.5 to
25.4-25.7 ms and 40.5-40.7 to 40.4-40.6), and so are the tuner's verdicts but
one: 2048² complex128 reads 1.07-1.11x against the 10% margin and blocked
once in two tunings (`main` 1.08-1.09x, never).
The mapping is private (`ACCESS_COPY`): mmap's default is shared, and a
forked child would write its parent's scratch.

*Huge pages for the scratch — rejected* (2026-11-27). The first form of the
fix asked for them (`MADV_HUGEPAGE`, from a 2 MiB boundary; kernel 7.3.4,
transparent huge pages on `madvise`). Against the same mapping on plain pages
no layout the tuner picks moved (2048² complex64 at 32 rows 26.96-27.29
against 26.95-27.26 ms, 4096² complex64 107.1-108.3 against 106.4-108.7), and
a 4096² complex64 tuning took 26.3-26.8 s instead of 21.4-22.0, with no
compaction stall: on huge pages a block larger than the L2 runs 2.3x slower
(4 threads: 32 rows 248-249 against 108-110 ms, 64 rows 288-304 against 134;
8 threads 143-147 against 121-129). Inferred: the column pass walks across
the block's rows at a power-of-two stride, and on physically contiguous
memory every row past what the L2's sets hold evicts another, where scattered
4 KiB pages spread them. The logs were not kept.

*Open: the first step.* Where the blocked step is taken (and on CUPY) the
first step of a solver builds the separable factors: 4096² complex64, 1.86-2.03
to 2.09-2.12 s for the first call and 1736 to 2124 MiB peak on the Ryzen,
about 0.17 s and 530 MiB on the M3 Max. A declined call of the hook costs
1.8-3.9 us on the M3 Max and 2.4 us on the Ryzen.

*Open: thread counts.* On the M3 Max (12 P and 4 E cores) the numba kernels
are 21-34% faster on 12 threads than on 16 at every size and dtype (4096²
complex64: 2.36 against 3.60 ms), and the unblocked step on 12 against 16
threads takes 1.18 against 1.54 ms at 1024² complex64 and 2.12 against 2.40 at
complex128, while 2048² and 4096² complex64 prefer 16 (5.85 against 5.58,
27.8 against 26.0), because `fft2` alone does (11.4 against 9.6 ms at 4096²).
Kernel threads and transform workers want separate counts per machine and
grid, and the blocked candidates only try all and half the threads. The scripts and the box log of these numba timings were not kept.
*Measured on 2026-12-09, one lead left.* The blocked step's thread count and
the unblocked step's 2D transforms' are measured ([`_thread_counts`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/backends/cpu_tuning.py#L201-L213),
[`_fft_thread_counts`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/backends/cpu_tuning.py#L216-L229)); the kernels outside the blocked passes run on the
whole pool, `NLSE_CPU_THREADS` or every usable CPU ([`_pool_threads`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/kernels/cpu.py#L409-L433)),
with their task size tuned ([`_GRAIN_SPANS`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/kernels/cpu.py#L189-L193)). The step through the solver
on several pool sizes (`benchmarks/pool_threads.py`: complex64, Lie, 20 steps
a round, 7 rounds interleaved in one process, best round, ms per step; the CPU
code of 2a22d0b, which dc0ee607 has unchanged; M3 Max at a load average of 0.6
to 0.7 at the start, Ryzen 3 4100 at 4.2; the blocked step was not timed on
the Ryzen):

| grid | M3 Max unblocked, 16 / 12 / 8 | M3 Max blocked, 16 / 12 | Ryzen 3 4100 unblocked, 8 / 6 / 4 |
|---|---|---|---|
| 1024² | 1.388 / 1.247 / 1.769 | 0.838 / 0.879 | 10.07 / 9.61 / 9.66 |
| 2048² | 7.249 / 7.067 / 9.800 | 3.722 / 3.755 | 43.1 / 42.4 / 42.0 |
| 4096² | 30.19 / 35.75 / 37.59 | 16.991 / 17.197 | 206 / 205 / 203 |

Unblocked (`NLSE_CPU_BLOCKING=0`), the M3 Max's step takes 10 % less time on
12 threads than on 16 at 1024² and 18 % more at 4096²; 2048² is a tie (3 %
less between the best rounds, 1 % between the medians), where the numba
kernels had it prefer 16. The Ryzen's three sizes are within 5 %. On the M3
Max a scalar 2D run takes the blocked step, which takes 5 %, 1 % and 1 % less
time on the whole pool than on 12: the tuner had put its passes on 12 threads
at the three sizes (blocks of 16 rows), which is consistent with the pool's
size reaching only what runs outside them (at 4096² the transforms follow the
pool too, 16 parts against 12). Left: coupled, batched, non-local and chi(I)
runs block their linear step alone and run their other kernels on the whole
pool, so the 12-thread lead at 1024² on the M3 Max may reach them: they were
not timed, its cause is not established, and the pool stays every usable CPU.

**The blocked candidates add the fastest cores' count — deployed.** On macOS
`sysctlbyname("hw.perflevel0.logicalcpu")` gives the logical CPUs of the
fastest cores, 12 of 16 on the M3 Max, and every block size is measured on
that count too, after all and half the threads
(`_thread_counts` in `cpu_tuning.py`; cache version 2). Per step through the
solver, ms, best of 7 rounds interleaved in one process, two runs (M3 Max, 16
threads, numpy 2.4.6, scipy 1.18.0, numba 0.66.0):

| grid | fcfba4a's step | ms | new step | ms | gain |
|---|---|---|---|---|---|
| 2048² complex128 | unblocked | 11.57, 11.49 | 32 rows × 12 | 9.77, 9.82 | 1.18x, 1.17x |
| 2048² complex128 | 64 rows × 16 | 10.99, 10.75 | 32 rows × 12 | 9.77, 9.82 | 1.13x, 1.09x |
| 4096² complex64 | 32 rows × 16 | 25.46, 23.68 | 32 rows × 12 | 23.45, 23.34 | 1.09x, 1.02x |
| 4096² complex128 | 32 rows × 16 | 39.49, 40.23 | 16 rows × 12 | 36.66, 35.06 | 1.08x, 1.15x |

At 2048² complex128 the gain is the count's: 32 rows on 16 threads took 11.12
and 10.77 ms, no faster than 64 on 16. 1024², and 2048² complex64, stay
unblocked on both; the same step timed twice there differed by up to 6%, the
runs' resolution. fcfba4a tuned 2048² complex128 unblocked twice (64 × 16
once on 402601a, the same tuner); the new tuner took 32 × 12 four times. Forced tuning, s,
two runs each, alternated:

| grid | complex64 | complex128 |
|---|---|---|
| 1024² | 0.5 → 0.6-1.0 | 0.7-0.8 → 1.0-1.7 |
| 2048² | 1.7 → 2.4-3.0 | 2.9-3.2 → 4.1-4.2 |
| 4096² | 6.8-7.9 → 9.1-9.3 | 12.0-13.0 → 17.0-18.1 |

A third run (2026-11-28, same script and machine, 7 rounds, while a macOS
indexing daemon held one core at 70-99%, which favours 12 threads): 2048²
complex128 10.70 (64 × 16) and 10.64 (32 × 16) → 9.80 ms, 1.09x; 4096²
complex64 24.99 → 24.31, 1.03x; 4096² complex128 39.25 (32 × 16) and 40.34
(16 × 16) → 37.26, 1.05x and 1.08x; 2048² complex64 unblocked on both, 6.45
and 6.44. The rounds spread 6 to 10%: the complex128 rows are a difference,
the complex64 one is not.

Scripts, not kept: one timed the step through the solver on each layout
named (2048² complex128 at 64 and 32 rows on 16 threads, 4096² complex64 at
32 on 16, 4096² complex128 at 32 and 16 on 16) against the tuner's, the other
the forced tunings. Linux hybrids are not read: they
list their fast cores in `/sys/devices/cpu_core/cpus`, unmeasured here.

*Open: the unblocked step's thread count.* Its 2D transforms' count is now
the tuner's ("FFTW 3.3.11" above); its numba kernels stay on all 16 threads
(numba's default). A tight loop of it is 1.37x faster on 12 at
1024² complex64 (1.56 against 1.14 ms, a probe not kept), but
through the solver it is 1.06x (1.82 against 1.71 ms, on the arrays the
solver hands it, a second probe not kept), and the cause is not
established. *Measured on 2026-12-09:* the numba kernels are gone, the native ones run on
the whole pool, and the table under "thread counts" above has the unblocked
step on 16, 12 and 8 threads: on the M3 Max 12 take 10 % less time at 1024²,
tie at 2048² and take 18 % more at 4096², and a scalar run's blocked step
shows no lead. Left: the runs that take the unblocked kernels at 1024² on
that machine (see there).

**Padded column-pass scratch rows — tuned per machine; tiled gather and
scatter — rejected in numba, measured in C** (2026-11-28).
The column pass moves 32 B per point at complex64 (gather, then scatter with
the factor). It ran at 37-42% of the Ryzen 3 4100's measured copy bandwidth
(32 GB/s) and at 29% of the M3 Max's (53 of 181 GB/s at 4096², loaded). Move
only, best of 9 rounds interleaved in one process, ms (a script timing the move alone, not kept; Ryzen: 8
threads, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, load 1.1-2.2; M3 Max: 16
threads, numpy 2.4.6, scipy 1.18.0, numba 0.66.0, load 10.4, to re-run quiet):

:::{figure} img/charts/colmove.svg
:alt: Bar chart of the table below: today's column move over each alternative's (pad 128 B, numba tiles of 16, C in today's order, C tiles of 16), per machine, grid and layout.

The column move alone, best of 9 rounds: today's time over each alternative's, above 1 faster. numba's tiles differ from today's move in the last bits; the M3 Max was loaded (10.4).
:::

<details>
<summary>The numbers</summary>

<!-- chart: colmove -->

| machine, grid, layout | today | pad 128 B | numba tiles of 16 | C, today's order | C, tiles of 16 |
|---|---|---|---|---|---|
| Ryzen 1024², 32 × 8 | 2.83 | 2.12 | 1.94 (bits differ) | 2.27 | 1.96 |
| Ryzen 2048², 16 × 8 | 10.29 | 10.60 | 8.60 (bits differ) | 9.08 | 8.51 |
| Ryzen 4096², 16 × 8 | 40.47 | 40.99 | 33.76 (bits differ) | 36.18 | 33.59 |
| M3 Max 2048², 32 × 12 | 3.12 | 2.31 | 2.80 (bits differ) | 3.04 | 2.54 |
| M3 Max 4096², 32 × 12 | 10.10 | 6.42 | 8.66 (bits differ) | 9.61 | 8.22 |

</details>

*Pad sweep*, move only, best of 9 rounds, ms by pad in B (the same script;
Ryzen load 4.8-5.6; M3 Max load 10.8-11.0, to re-run quiet):

:::{figure} img/charts/cpu-pad-sweep.svg
:alt: Bar chart of the table below: pad 0's column move over each pad's, from 64 to 512 B, per grid, dtype and layout, on the Ryzen and the M3 Max.

The column move alone, best of 9 rounds: pad 0's time over each pad's, above 1 the pad is faster; Ryzen 3 4100 and M3 Max, both loaded (see the table's last column).
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-pad-sweep -->

| machine | grid | layout | 0 | 64 | 128 | 256 | 384 | 512 | load |
|---|---|---|---|---|---|---|---|---|---|
| Ryzen | 1024² complex64 | 32x8 | 2.71 | 2.02 | 2.05 | 2.06 | 2.06 | 2.03 | 4.83-4.83 |
| Ryzen | 1024² complex64 | 16x4 | 2.88 | 2.79 | 2.83 | 2.82 | 2.81 | 2.83 | 4.83-4.83 |
| Ryzen | 2048² complex64 | 32x8 | 11.71 | 8.53 | 8.39 | 8.59 | 8.47 | 8.63 | 4.83-5.08 |
| Ryzen | 2048² complex64 | 16x4 | 11.09 | 10.82 | 10.88 | 10.80 | 10.87 | 10.90 | 4.83-5.08 |
| Ryzen | 4096² complex64 | 32x8 | 52.99 | 42.33 | 42.10 | 42.31 | 40.78 | 44.11 | 5.08-5.48 |
| Ryzen | 4096² complex64 | 16x4 | 43.93 | 43.70 | 43.29 | 43.38 | 42.84 | 43.34 | 5.08-5.48 |
| Ryzen | 1024² complex128 | 32x8 | 4.66 | 4.55 | 4.55 | 4.63 | 4.59 | 4.68 | 5.50-5.50 |
| Ryzen | 1024² complex128 | 16x4 | 3.90 | 3.90 | 3.98 | 4.00 | 3.96 | 3.94 | 5.50-5.50 |
| Ryzen | 2048² complex128 | 32x8 | 20.67 | 19.70 | 19.72 | 19.97 | 19.73 | 20.64 | 5.14-5.50 |
| Ryzen | 2048² complex128 | 16x4 | 15.07 | 15.29 | 15.14 | 15.47 | 15.25 | 15.30 | 5.14-5.50 |
| Ryzen | 4096² complex128 | 32x8 | 84.17 | 79.76 | 79.81 | 80.54 | 79.95 | 83.89 | 4.81-5.59 |
| Ryzen | 4096² complex128 | 16x4 | 62.60 | 63.37 | 62.77 | 62.27 | 61.18 | 61.64 | 4.81-5.59 |
| M3 Max | 1024² complex64 | 32x12 | 1.10 | 1.42 | 1.52 | 1.49 | 1.48 | 1.43 | 10.95-10.95 |
| M3 Max | 2048² complex64 | 32x12 | 2.97 | 2.18 | 2.08 | 2.18 | 1.98 | 2.23 | 10.95-10.95 |
| M3 Max | 4096² complex64 | 32x12 | 9.16 | 5.64 | 5.77 | 5.99 | 5.83 | 5.70 | 10.95-10.95 |
| M3 Max | 1024² complex128 | 32x12 | 1.09 | 0.94 | 0.86 | 0.74 | 0.84 | 0.76 | 10.84-10.84 |
| M3 Max | 2048² complex128 | 32x12 | 3.07 | 2.28 | 2.36 | 2.45 | 2.38 | 2.42 | 10.84-10.84 |
| M3 Max | 4096² complex128 | 32x12 | 9.97 | 8.83 | 8.78 | 8.49 | 8.98 | 9.01 | 10.84-10.84 |

</details>

Pads of 64-384 B moved the pass within 10% of each other at 2048² and 4096²
(27% apart at the M3 Max's 1024² complex128), so the pad is one constant,
`PAD_BYTES = 128`. Whether to pad is not: on the Ryzen it helps the
8-thread layouts (32 × 8) more than the 4-thread ones its tuner takes, and
at 1024² complex64 it cost the M3 Max 38% of the move.

*Hypotheses, not verified* (no hardware counters read): on the M3 Max, at a
power-of-two NY, every row of a band starts on the same cache sets, which the
pad breaks; on the Ryzen the cost is the field side, 128 B read per field row
at a stride of NX. A band-major field layout reached 23.6 GB/s there (74%),
but its two extra traversals made the whole step 11-30% slower on both
machines.

*Bits.* In today's loop shape numba's scatter rounds the complex product as
`fma(a, c, -(b d))`, `fma(a, d, b c)` (arm64 asm); tiled over rows, its bits
move. C with explicit `fmaf` is bit-identical in both orders. The padded and
unpadded steps are main's (97ee1c7) to the bit: 288 cases each on each machine
(square, non-square and non-power-of-two grids, both widths, 9 forced
layouts; a script not kept).

*The tuner's choice.* The tuner times its best block with and without the
pad, side by side (`DUEL_ROUNDS`), keeps the pad if it wins by `MARGIN`, then
blocks only if that step beats the unblocked one by `MARGIN`. Kept per entry
(`pad_bytes`). After one forced tuning, one in-process A/B of the three steps,
best of 15 interleaved rounds, ms a step (a script not kept, the same on both
machines; where the tuner ran unblocked, the block its ranking takes first in
that process; M3 Max on 7465343, load 5.8 before the run, no other job;
Ryzen load 5.6-5.9, its own tuning's threads):

:::{figure} img/charts/cpu-pad-duel.svg
:alt: Bar chart of the table below: milliseconds a step unblocked, blocked and blocked padded, per grid, on the M3 Max and the Ryzen.

One in-process A/B after a forced tuning, best of 15 interleaved rounds, ms a step; the table names the step the tuner kept.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-pad-duel -->

| machine | grid | block | tuner kept | unblocked | blocked | blocked padded |
|---|---|---|---|---|---|---|
| M3 Max | 1024² complex64 | 64 × 8 | unblocked | 1.44 | 1.96 | 1.52 |
| M3 Max | 2048² complex64 | 64 × 12 | blocked padded | 6.24 | 6.12 | 5.16 |
| M3 Max | 4096² complex64 | 32 × 12 | blocked padded | 26.59 | 21.72 | 18.95 |
| M3 Max | 2048² complex128 | 32 × 12 | blocked | 10.58 | 8.65 | 8.00 |
| M3 Max | 4096² complex128 | 16 × 12 | blocked | 46.03 | 32.58 | 32.87 |
| Ryzen | 1024² complex64 | 64 × 4 | blocked | 8.11 | 6.66 | 6.17 |
| Ryzen | 2048² complex64 | 32 × 4 | blocked | 34.42 | 25.50 | 24.21 |
| Ryzen | 4096² complex64 | 16 × 4 | blocked | 144.97 | 97.62 | 97.92 |
| Ryzen | 2048² complex128 | 16 × 4 | blocked | 58.73 | 41.14 | 41.19 |
| Ryzen | 4096² complex128 | 8 × 4 | blocked | 278.26 | 178.40 | 178.98 |

</details>

The choice moves with load: under another job (M3 Max, load 14.2-15.7) the
same tool left 2048² and 4096² complex64 unblocked, its A/B there reading the
padded step 1.05x and 1.18x the unblocked one (6.47 and 6.18 ms, 25.46 and
21.65 ms). A padded step under 10% ahead of the unpadded one is also dropped
where the unpadded one is under 10% ahead of the unblocked step. Forced
tuning, main and this tree alternated twice: 4096² complex128, 17.3-17.8 s
and 18.5-19.0 s (M3 Max, 7465343), 40.4-43.0 s and 47.7-47.9 s (Ryzen,
97ee1c7); 2048² complex64 on the M3 Max, 2.5-3.8 s and 2.7 s, the pad's duel
there being 41 steps of 5-6 ms. Cache version 3. *Open:* gathering in tiles of 16
field rows is bit-safe (no arithmetic) and took the M3 Max's 4096² step a
further 1 ms; unmeasured on the Ryzen. The scripts and their results were not kept.

**The blocked step in C++ on the native pool; numba removed — deployed**
(2026-11-29). numba ran the blocked step's three column-pass kernels, and a
Python thread pool its passes. Three ways out were measured on a prototype
against that step (N) (a script not kept): (a) the same Python step calling
the three kernels as C exports, slower than N on the M3 Max at 1024² and
2048² complex64 (1.124, 1.023); (b) the whole step in `libnlse_cpu` on the
native pool; (c) no blocked step, the unblocked step alone. (b) is kept, in
`native/cpu/blocked.cpp`; numba, the Python pool and the four span exports
are deleted. The step as shipped against N, in one process, each on its own
`libnlse_cpu` (6904d53's and this one): every step on the block numba's
tuner ranks first, the five interleaved with the first rotating each round,
4 steps a timing, 11 rounds; paired median of each over N, and N's median in
ms (a second script, not kept; M3 Max: 16 threads, FFTW 3.3.11 NEON, numpy 2.4.6,
numba 0.66.0, load 4.7-8.9; Ryzen 3 4100: 8 threads, FFTW 3.3.11
SSE2/AVX/AVX2, numpy 2.5.5, numba 0.68.1, load 0.7-4.7). U is the unblocked
step at its fastest transform thread count; B1, B8 and B16 the native step
gathering its columns row by row, in tiles of 8 and in tiles of 16 field rows:

:::{figure} img/charts/cpu-native-step.svg
:alt: Bar chart of the table below: the unblocked step and the native step row by row and in tiles of 8 and 16, over numba's step N, per grid, on the M3 Max and the Ryzen.

Each step over numba's N (below 1 is faster), paired medians of 11 rounds: U unblocked, B1, B8 and B16 the native step gathering row by row and in tiles of 8 and 16 rows.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-native-step -->

| machine | grid | block | N ms | U | B1 | B8 | B16 |
|---|---|---|---|---|---|---|---|
| M3 Max | 1024² complex64 | 128 × 8, pad 128 | 1.588 | 0.943 | 0.690 | 0.693 | 0.710 |
| M3 Max | 2048² complex64 | 64 × 16, pad 128 | 5.063 | 1.134 | 0.793 | 0.751 | 0.770 |
| M3 Max | 4096² complex64 | 32 × 12, pad 128 | 18.955 | 1.348 | 1.037 | 0.946 | 0.868 |
| M3 Max | 1024² complex128 | 64 × 8, pad 128 | 2.605 | 0.932 | 0.792 | 0.792 | 0.772 |
| M3 Max | 2048² complex128 | 32 × 16 | 9.457 | 1.039 | 0.886 | 0.821 | 0.799 |
| M3 Max | 4096² complex128 | 32 × 16 | 34.407 | 1.197 | 1.040 | 0.959 | 0.961 |
| Ryzen | 1024² complex64 | 64 × 4 | 5.431 | 1.375 | 0.953 | 0.837 | 0.871 |
| Ryzen | 2048² complex64 | 16 × 8 | 20.872 | 1.512 | 0.862 | 0.797 | 0.806 |
| Ryzen | 4096² complex64 | 8 × 8 | 94.123 | 1.620 | 1.050 | 0.925 | 0.955 |
| Ryzen | 1024² complex128 | 16 × 4 | 9.143 | 1.450 | 1.108 | 0.917 | 0.948 |
| Ryzen | 2048² complex128 | 8 × 8 | 35.218 | 1.617 | 0.955 | 0.901 | 0.916 |
| Ryzen | 4096² complex128 | 8 × 4 | 157.837 | 1.431 | 1.014 | 0.961 | 1.444 |

</details>

The tuner keeps the faster of B8 and B16: 0.693-0.959 of N's time on the M3
Max and 0.797-0.961 on the Ryzen, 1.04-1.44x and 1.04-1.25x as fast. U takes
longer than N on 10 of the 12 grids; on the M3 Max's 1024² it takes 0.93-0.94
of N, where B8 and B16 take 0.69-0.79. Row by row, B1 takes longer than N at
4096² on both machines (1.014-1.050) and on the Ryzen's 1024² complex128
(1.108), so the tiles are what puts the native step ahead there.

*The tile.* The column pass's gather, single-threaded, one band, µs, median
(a micro-benchmark not kept, load unrecorded):

:::{figure} img/charts/cpu-gather-tile.svg
:alt: Bar chart of the table below: the column pass's gather in microseconds for numba, C row by row and tiles of 8, 16 and 32, per grid, on the M3 Max and the Ryzen.

The column pass's gather, single-threaded, one band, µs, median.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-gather-tile -->

| machine | grid | numba | C row by row | tiles of 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| M3 Max | 2048² complex64 | 112.7 | 111.5 | 75.2 | 60.1 | 76.7 |
| M3 Max | 4096² complex64 | 130.7 | 130.0 | 101.0 | 77.5 | 85.7 |
| M3 Max | 2048² complex128 | 69.5 | 69.3 | 54.9 | 48.3 | 51.2 |
| M3 Max | 4096² complex128 | 77.9 | 77.5 | 59.4 | 50.3 | 54.0 |
| Ryzen | 2048² complex64 | 385.4 | 269.9 | 231.5 | 279.5 | 402.9 |
| Ryzen | 4096² complex64 | 456.9 | 414.7 | 319.5 | 396.5 | 3087.9 |
| Ryzen | 2048² complex128 | 247.0 | 203.2 | 168.7 | 218.6 | 2835.5 |
| Ryzen | 4096² complex128 | 302.0 | 278.4 | 300.4 | 886.8 | 1972.4 |

</details>

The best tile is the machine's, so it is measured: `TILES = (8, 16)` in
`cpu_blocked.py`, and the tuner times its best block on each
(`_fastest_tile`) and keeps the faster as the entry's `tile`. In the A/B
above 8 was the faster on all six of the Ryzen's grids, 16 taking 1.51x its
step at 4096² complex128, and 16 on four of the M3 Max's six. Tiling the
scatter too was slower on the M3 Max, 1.09-1.25x in tiles of 8 and 4.4-5.6x
in 16 and 32 (414.6 against 75.7 µs at 2048² complex64, tiles of 16), and
no faster on the Ryzen, so it scatters row by row. Every tile is the same step to
the bit (`test_every_tile_is_the_same_step_to_the_bit`).

*As tuned.* One forced tuning per grid, before (numba, 6904d53) and after,
separate processes, so not an A/B: the tuner's own duel, ms a step, the step
it kept, unblocked where it kept that (a script not kept, on an earlier build
of this step, the same to the bit; M3 Max load 6.3-8.7,
Spotlight on two cores; Ryzen load 0.6-5.6, its own tuning's threads):

:::{figure} img/charts/cpu-tuned-native.svg
:alt: Bar chart of the table below: milliseconds a step as tuned before (6904d53) and after (the native step), per grid, on the M3 Max and the Ryzen.

One forced tuning per grid, the tuner's own duel, ms a step, separate processes: before (6904d53, hatched) is the step the tuner kept then, the blocked numba step or, where the table says "(unblocked)", the unblocked one; after is the native step.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-tuned-native -->

| machine | grid | before | after | after's block × threads, tile |
|---|---|---|---|---|
| M3 Max | 1024² complex64 | 1.447 (unblocked) | 0.716 | 16 × 12, 8 |
| M3 Max | 2048² complex64 | 4.214 | 3.213 | 32 × 12, 16 |
| M3 Max | 4096² complex64 | 16.770 | 13.799 | 16 × 12, 16 |
| M3 Max | 1024² complex128 | 2.434 (unblocked) | 1.487 | 8 × 12, 8 |
| M3 Max | 2048² complex128 | 8.981 (unblocked) | 6.235 | 16 × 12, 16 |
| M3 Max | 4096² complex128 | 29.727 | 25.296 | 16 × 12, 16 |
| Ryzen | 1024² complex64 | 6.506 | 4.595 | 32 × 8, 16 |
| Ryzen | 2048² complex64 | 20.034 | 17.108 | 16 × 8, 8 |
| Ryzen | 4096² complex64 | 85.616 | 70.556 | 16 × 8, 8 |
| Ryzen | 1024² complex128 | 8.741 | 6.481 | 8 × 8, 16 |
| Ryzen | 2048² complex128 | 34.735 | 31.337 | 8 × 8, 8 |
| Ryzen | 4096² complex128 | 155.806 | 145.881 | 8 × 8, 8 |

</details>

The first run on a grid, from an empty cache, FFTW's planning included, s
(a script not kept: one process and one empty cache a grid; M3 Max load
3.2-6.6, Ryzen 1.8-5.6):

| machine | 1024² c64 | 2048² c64 | 4096² c64 | 1024² c128 | 2048² c128 | 4096² c128 |
|---|---|---|---|---|---|---|
| M3 Max | 5.0 | 15.1 | 57.9 | 3.1 | 10.5 | 33.6 |
| Ryzen | 12.2 | 35.9 | 175.9 | 13.9 | 48.1 | 188.5 |

This page quoted 3.9-5.2 s at 1024² and 38-65 s at 4096² on the M3 Max, and
12.1-12.7 s and 148-168 s on the Ryzen, before; the tile adds one duel. The tile kept
moves between tunings where the two are close (the Ryzen's 4096² complex64
kept 8, then 16).

*Bits.* The native step differs from N by 6.6e-7 of the peak at most in
complex64 and 1.8e-15 in complex128, and equals it on two of the Ryzen's
grids (the second script above). On the Ryzen the difference is FFTW's: planned on
N's wisdom, the native step is N to the bit (2048² complex64 and 1024²
complex128, two blocks each; a script not kept). On the M3 Max it is
not: on N's wisdom it still differs, by 3.8e-7 and 6.1e-16, as numba's
kernels round differently from the C ones there (cause not traced).

*The key.* `cpu_blocking.json` is at version 6 (8 since 2026-12-03, below), keyed
`system/machine/cpu/NYxNX/dtype/pool/<FFTW version>`: the pool's size, as
the step runs on it, and FFTW's version with its SIMD flavours, instead of
`NUMBA_NUM_THREADS` and scipy's and numba's releases, which no longer time
anything. `cpu` is the system's name for the processor (`sysctl
machdep.cpu.brand_string`, `/proc/cpuinfo`'s `model name`), LLVM's having
gone with numba; FFTW's wisdom files take the same name, so each machine
plans its grids once again.

*The roofline probes.* `benchmarks/roofline.py` measures the CPU's ceilings
through `libnlse_cpu` on its pool, in its dispatched ISA, except the stream.
Stream: numpy's copy of complex64, split over one thread per CPU (16 B an
element, a read and a write). It was `rk4_axpy` until that graded the library
against itself; `rk4_axpy` is now a kernel row against this copy, with its
own 24 B an element. FMA: numba's fastmath chains became
`nlse_cpu_fma_probe`, the same independent chains `x = x + x 1e-7`
(`PROBE_EPS`), 96 floats a task (`PROBE_FLOATS`, which
`nlse_cpu_fma_probe_floats` returns), at 3000 FMAs a float, from where its
slope is steady: by slope 2567 GFLOP/s from 300, 1516 from 3000 and 1522
from 30000 on the M3 Max, 484, 524 and 522 on the Ryzen (a script not kept;
load 4.2 and 0.6). Trans: the frozen lossy step, as before.

Copy ceiling and `rk4_axpy`, 2026-11-29, a probe not kept
([`benchmarks/roofline.py`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/benchmarks/roofline.py) measures both today),
three runs each under the Mac's timing lock (load: one Transmission process
at 35%) and under the box's on the Ryzen 3 4100 (load 0.8); the outputs were
not kept:

| machine | copy, GB/s | rk4_axpy, GB/s | rk4_axpy / copy |
|---|---|---|---|
| M3 Max | 239-244 | 185-187 | 77-78% |
| Ryzen 3 4100 | 31.3-31.7 | 30.0-30.3 | 95-96% |

The Mac's figures are against numba's copy of 233.3 GB/s (its earlier
stream); `rk4_axpy` read 185.6 there, the same as now. On the Ryzen the
axpy's traffic is 96% of the copy's: the kernel is at the ceiling this copy
sets, and the copy is the one number here that is not a kernel's.

*Re-test* if a processor's best gather tile is outside (8, 16) (add it to
`TILES`), or if a copy in `libnlse_cpu` streams faster than numpy's. The scripts and results were not kept.

### The column pass: streamed scatter, bands dealt round the shares (2026-12-02, Ryzen 3 4100)

**Deployed.** The blocked step's column pass held 64-65% of the step on the
Ryzen, and its gather and scatter 42-48%, each 3-5x its bandwidth
floor. Two changes, each a gain alone and more together:
`scatter_columns` stores past the caches on x86-64 (`_mm_stream_si64`, an
`sfence` before it returns), and `column_bands` gives share k bands k,
k + parts, ... instead of one run of neighbouring bands. arm64 keeps its
plain stores; the band order is common code. The step is the same to the
bit (`test_every_share_count_is_the_same_step_to_the_bit`, which fails when
the band stride skips one). `cpu_blocking.json` goes to version 7 (8 once the
store is tuned per grid, below).

*Configuration.* Ryzen 3 4100 (4 cores, 8 threads, AVX2),
Linux, GCC 16.2.1, `-O3` Release, `-ffp-contract=off -fno-math-errno`, the
AVX2 kernels, FFTW 3.3.11 (sse2-avx-avx2-avx2_128), pool of 8 threads,
`nlse_env_both` Python. Ceilings from this page (2026-11-29): copy
31.3-31.7 GB/s, FMA 0.48-0.52 TFLOP/s. Floor of the blocked step: 48 B a
point at complex64 (96 at complex128) at 31.5 GB/s, i.e. 1.60, 6.39 and
25.6 ms at 1024², 2048² and 4096² complex64. Every timing under
the box's timing lock, with no test run alive (rounds during one are redone;
the 4096² complex64 run that overlapped another project's pytest at 22:21
was thrown away and re-taken).

*Profile of the base step* (bb2b26e, its library that of 2abf7b9),
instrumented copy with a per-pass and per-operation clock, complex64, Lie,
lossless, the layout the tuner kept (cache of 2026-12-01), median of 5 runs
of 60 steps; operation times are per-thread means inside the pass, ms a
step. Share of ceiling: a pass's compulsory 16 B a point (read and write of
the field) at 31.5 GB/s; the gather's and the scatter's 8 B each.

| grid | layout | step | row FFTs (pass 1) | column pass | rows inv + nonlinear (pass 3) |
|---|---|---|---|---|---|
| 1024² | 16 × 8, tile 16 | 3.89 | 0.61 (16%), 87% of copy | 2.54 (65%), 21% | 0.74 (19%), 73% |
| 2048² | 32 × 4, tile 8 | 19.0 | 2.76 (15%), 77% | 11.90 (63%), 18% | 4.39 (23%), 49% |
| 4096² | 16 × 8, tile 16 | 75.5 | 11.01 (15%), 77% | 48.74 (65%), 17% | 15.80 (21%), 54% |

| grid | gather | column FFTs (fwd + inv) | propagate | scatter | row inv FFTs | nonlinear |
|---|---|---|---|---|---|---|
| 1024² | 0.93 (29% of its floor) | 0.44 | 0.08 | 0.94 (28%) | 0.36 | 0.33 |
| 2048² | 3.31 (32%) | 2.62 | 0.47 | 4.74 (22%) | 2.09 | 1.93 |
| 4096² | 14.06 (30%) | 10.43 | 1.41 | 20.25 (21%) | 8.85 | 5.71 |

The column FFTs run at 240 GFLOP/s at 1024² (5 N log2 N a transform, two a
column), half the FMA ceiling; the row passes sit at 73-87% of the copy.
The gap is the gather and the scatter: 1.9, 8.0 and 34.3 ms of a step,
1.3, 5.9 and 25.8 ms above their floors.

*Variants, one process* (instrumented copy, switches read per step, 5
rounds alternated, 50 steps, 30 at 4096²; ms a step, median [range]; every
variant the same field to the bit):

| variant | 1024² | 2048² | 4096² |
|---|---|---|---|
| base | 4.032 [3.483-4.068] | 19.475 [18.523-19.875] | 73.168 [73.083-80.520] |
| streamed scatter | 3.377 | 17.361 | 61.394 |
| bands dealt round | 3.415 | 18.634 | 66.564 |
| both (deployed) | 3.024 [2.960-3.055] | 16.576 [16.462-16.903] | 57.159 [56.933-58.020] |

*Before and after*, the solver's step (`benchmarks/cpu_blocked_step.py`'s
workload: loss and saturation, Gaussian beam), base and patched trees in
alternate subprocesses at the same layout (the base's tuned one, given to
both), 6 rounds (5 at 4096² complex128), per-step cost from the 10->60 step
slope, ms, median [range]; share of the 48 B (96 B) floor:

:::{figure} img/charts/cpu-column-pass.svg
:alt: Bar chart of the table below: milliseconds a step before and after, with their ranges, per grid, dtype and splitting.

Ryzen 3 4100, the solver's step with loss and saturation, base (hatched) and patched in alternate subprocesses, 6 rounds, median with its range.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-column-pass -->

| grid | dtype | split | layout | before | after | gain | floor share before -> after |
|---|---|---|---|---|---|---|---|
| 1024² | complex64 | Lie | 16 × 8, 16 | 4.138 [3.860-4.483] | 3.383 [3.254-3.463] | 1.22x | 39% -> 47% |
| 1024² | complex64 | Strang | 16 × 8, 16 | 4.368 [3.809-4.471] | 3.368 [3.249-3.419] | 1.30x | |
| 2048² | complex64 | Lie | 32 × 4, 8 | 21.009 [20.141-21.646] | 18.303 [17.574-18.685] | 1.15x | 30% -> 35% |
| 2048² | complex64 | Strang | 32 × 4, 8 | 20.809 [19.826-21.182] | 18.190 [17.874-18.887] | 1.14x | |
| 4096² | complex64 | Lie | 16 × 8, 16 | 77.077 [73.826-79.804] | 59.488 [59.250-59.916] | 1.30x | 33% -> 43% |
| 4096² | complex64 | Strang | 16 × 8, 16 | 77.460 [76.382-84.908] | 62.144 [57.165-70.127] | 1.25x | |
| 1024² | complex128 | Lie | 8 × 8, 16 | 8.670 [7.766-9.030] | 6.515 [6.415-6.688] | 1.33x | 37% -> 49% |
| 1024² | complex128 | Strang | 8 × 8, 16 | 8.644 [8.486-9.297] | 6.565 [6.534-6.585] | 1.32x | |
| 2048² | complex128 | Lie | 8 × 8, 8 | 36.525 [33.716-39.695] | 32.847 [25.984-34.014] | 1.11x | 35% -> 39% |
| 4096² | complex128 | Lie | 8 × 8, 8 | 162.682 [154.596-171.247] | 126.529 [111.278-145.707] | 1.29x | 31% -> 40% |

</details>

2048² complex128 and 4096² complex128 ran beside a Nextcloud media scan
(load 3.9-4.9): their ranges are wide and overlap at 2048², where 1.11x is
not resolved.

The complex128 layouts are the ones the tuner kept on this machine
(2026-11, "As tuned" above); the cache held no complex128 entry tonight.

*As tuned.* The patched tree tuned afresh into an empty version-7 cache
(FFTW wisdom kept), against the base on its tuning of 2026-12-01, same
method (6 rounds, 5 at 4096²):

| grid | before: kept, ms | after: kept, ms | gain |
|---|---|---|---|
| 1024² complex64 | 16 × 8, 16: 4.432 [4.359-4.809] | 16 × 8, 16: 3.419 [3.381-4.386] | 1.30x |
| 2048² complex64 | 32 × 4, 8: 20.901 [20.169-21.295] | 16 × 8, 16: 13.263 [13.088-13.358] | 1.58x |
| 4096² complex64 | 16 × 8, 16: 75.461 [53.246-78.147] | 16 × 8, 8: 56.949 [56.646-57.798] | 1.33x |

One base round at 4096² read 53.2 ms, below every patched round; the other
four read 74.0-78.1. A slope is the difference of two runs, and one slow
10-step run makes it read low; that round is not explained further.

At 2048² part of that is the base's tuning: at the patched step's layout,
16 × 8 tile 16, the base takes 18.089 [17.938-18.396] ms and the patch
13.219 [13.165-13.361], 1.37x. The base's kept 32 × 4 is 1.16x slower than
that layout on its own code, a duel the tuner lost on 2026-12-01.

*On arm64* only the band order changes (plain stores). M3 Max, complex64,
pool of 16, 2026-12-03: main's library and the patched one in alternate
processes at one layout for both, `benchmarks/cpu_blocked_step.py`, 8 rounds,
load 9-14 with another project holding one core. Patched over base, median
of the per-round ratios [range]:

| grid | layout | patched / base |
|---|---|---|
| 1024² | 16 × 8, 8 | 1.017 [0.987-1.082] |
| 1024² | 16 × 12, 8 | 0.992 [0.785-1.086] |
| 2048² | 64 × 12, 16 | 0.954 [0.909-1.041] |
| 2048² | 16 × 12, 16 | 1.012 [0.706-1.194] |
| 4096² | 16 × 12, 16 (3 rounds) | 0.990 [0.961-1.002] |

Not resolved from 1: the dealt bands neither gain nor cost there. Tuned
afresh under that load, the patch kept 16 × 8 at 2048² and the base 64 × 12
(4.57 against 4.10 ms): a duel the tuner lost to the load, since both
libraries take 3.9-4.1 ms at 64 × 12.

*Reading.* A normal store to a line the core does not hold reads it first
(read for ownership), so the scatter moved 16 B a point for 8; the stream
writes whole lines without the read, and the field the scatter writes is read
from memory by the next pass anyway. With one run of bands per share the
threads gathered from columns NX/parts apart, each row's lines touched by one
thread only; dealt round, the shares read neighbouring columns of the same
rows at once. The two gains overlap (1.17-1.33x together against 1.05-1.19x
each in the variant table). The step is still at 35-49% of its 48 B floor:
after the change the gather is 0.69, 2.9 and 12.9 ms against floors of 0.27,
1.07 and 4.3 ms, the largest gap left.

*Rejected* (same one-process variant script, ms a step, median [range]):
- Software prefetch in the gather (`_mm_prefetch`, T0), a tile ahead or
  two. On the base: 3.957 and 4.025 against 3.952 [3.430-4.015] at 1024²,
  18.902 and 19.095 against 19.079 [18.985-19.583] at 2048². With the
  streamed scatter: 3.408 against 3.410 and 16.750 against 16.728. With the
  deployed pair: 2.966 and 2.994 against 2.947 at 1024², 16.368 and 16.646
  against 17.149 [16.339-17.787] at 2048². All inside the spread. The fields
  are on transparent huge pages (`AnonHugePages`), so the TLB is not what
  the gather waits on.
- `prefetchw` on the scatter's destination, normal stores: 3.926
  [3.370-4.118] against 3.952 at 1024², 18.579 [17.971-19.242] against
  19.079 at 2048², inside the spread; the streamed store removes the read it
  would hide.
- The gather row by row inside a tile (each row's `columns` points, then the
  next row) instead of column by column, with the deployed pair: 3.402
  against 2.947 ms at 1024², 19.816 against 17.149 at 2048², 1.15x slower.

*Re-test* if a processor's write-allocate is cheap (the streamed store then
buys only the fence), or if the gather is rewritten: it is now the column
pass's largest item.

*The store per grid (2026-12-03).* Streamed everywhere, the step lost 1.12x
at 512² complex64 (0.605-0.625 ms against main's 0.530-0.552, six alternated
rounds): the grid fits the caches, and each store wants its own layout. Same
box, solver context, 32 × 8, tile 8, ms a step:

| scratch | streamed | plain | main's library |
|---|---|---|---|
| unpadded | 0.59-0.60 | 0.645-0.66 | 0.63-0.70 |
| padded 128 B | 0.58-1.07 (erratic) | 0.526-0.535 | 0.52-0.54 |

So `streamed` is an argument of the native step and a field of the cache
entry (version 8, ABI 11), and the tuner lays the step out once per store
(block, tile, pad), duels the two layouts with no margin, then ranks the row
plans on the winner. A first version chose the layout streamed and only the
pad again plain: it kept 64 rows at 512² and still lost (0.715-0.844 ms
against main's 0.613-0.674, plain wanting 32). Where
`nlse_cpu_blocked_streams()` is 0 (arm64) one layout is timed and the entry
is plain. The two stores are the same step to the bit
(`test_both_stores_are_the_same_step_to_the_bit`).

Main's library (813b83a) against the patched one, each tuned afresh into an
empty cache, alternated rounds in separate processes (a shell script, not kept),
complex64, the tuned step, ms a step, median [range]. Main: rounds 2-6 of
the run of 03:17 (load 3.6-5.1 from the runs themselves, no foreign
process). Patch: rounds 2-4 of the run of 03:42; its rounds 5-6 ran beside
another user's `ffprobe` on a core and are left out, round 1 warms.

:::{figure} img/charts/cpu-store-ab.svg
:alt: Bar chart of the table below: milliseconds a step for main and the patch with their ranges, and main over patch, per grid.

Main's library (813b83a, hatched) against the patched one, each tuned afresh, complex64, the tuned step: median ms a step with the rounds' range, then main over patch. 256² and 512² sit inside the spread of two runs.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-store-ab -->

| grid | main: rows × threads | main | patch: rows × threads, store | patch | gain |
|---|---|---|---|---|---|
| 256² | unblocked | 0.276 [0.275-0.283] | unblocked | 0.285 [0.278-0.286] | 0.97x |
| 512² | 32 × 8 | 0.623 [0.613-0.674] | 32 × 8, plain | 0.633 [0.622-0.640] | 0.98x |
| 1024² | 16 × 8 | 4.309 [4.275-4.582] | 16 × 8, streamed | 3.401 [3.381-3.476] | 1.27x |
| 2048² | 16 × 8 | 17.974 [17.643-18.005] | 16 × 8, streamed | 13.254 [13.252-13.264] | 1.36x |
| 4096² | 16 × 8 | 74.182 [72.931-75.989] | 16 × 8, streamed | 58.235 [57.624-58.837] | 1.27x |

</details>

256² and 512² are inside the spread of two runs 25 minutes apart: level.
In the run of 03:42 main's tuner kept 4 threads, not 8, at 512² and 4096²
and read 1.015-1.047 and 80.1-86.6 ms in the same rounds, a duel it lost
while the box warmed (its first 256² round read 0.83 ms); against those the
patch is 1.6x and 1.4x faster, which is the tuning, not the store. The
thread-count duel is that fragile on both trees.

*clang on x86-64* did not stream at AVX2: built with Apple clang 21 for
x86-64, the scatter's `_mm_stream_si64` words came out as plain vector stores
there (`vmovlpd` for a `complex128`), no `movnti`, and 2 at the scalar and
SSE4.1 sets where the box's GCC 16 library has 3 per set. A `#pragma` and a
two-loop form did not bring it back. Fixed on 2026-12-03: an empty `asm` that
takes each word in a general register before the store (`store_streamed`,
under `__clang__` only, so GCC's code is the same) gives 3 `movnti` per
instruction set in the cross-compiled assembly, one for a `complex64` and two
for a `complex128`. Not timed: no x86-64 machine with clang was at hand, and
the duel keeps the plain store where it wins.

### The pool wakes only the workers a job can use (2026-12-03)

Every `parallel_for` raised one counter, woke every worker and waited for each
to join and leave, sleepers included, and a worker slept after 20 us of
polling. After a serial gap of 50 us or more a region of empty tasks cost
42-54 us on the M3 Max's 16 threads (18-39 us on 12), about 110 us with 100 us
tasks, against 2-5 us back to back. A blocked step has three regions, and its
tuned 12 parts leave 4 of the 16 workers without work in each.

Now each worker has its own signal. The caller raises `count - 1` of them,
makes the system call only for a worker that sleeps (a flag set before the
sleeper reads its counter again), and waits only for the workers that entered
the job. Workers poll 300 us before they sleep. A region of empty tasks now
costs 3-4 us after a gap of 50 or 200 us, and after 1000 us, every worker
asleep and woken one call each, 35 us on 16 threads against 54 before (22
against 33 on 12).

Lie step, `complex64`, us, median of 3 interleaved processes of 5 rounds
(`time_step`), each pool on a tuning measured for it at 1024² and above:

:::{figure} img/charts/cpu-pool-wake.svg
:alt: Bar chart of the table below: a Lie step's microseconds before and after, per grid, on the M3 Max and the Ryzen.

Lie step, complex64, µs, median of 3 interleaved processes of 5 rounds: before hatched, after solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cpu-pool-wake -->

| machine | grid | before | after | change |
|---|---|---|---|---|
| M3 Max, 16 threads | 256² | 255.3 | 127.0 | -50% |
| | 512² | 307.8 | 218.7 | -29% |
| | 1024² | 709.0 | 636.6 | -10% |
| | 2048² | 2825.5 | 2741.3 | -3% |
| | 4096² | 13342.8 | 13380.9 | 0% |
| Ryzen 3 4100, 8 threads | 256² | 195.0 | 193.8 | -1% |
| | 512² | 527.1 | 520.0 | -1% |
| | 1024² | 3216.9 | 3234.6 | +1% |
| | 2048² | 12745.1 | 12668.6 | -1% |

</details>

The tuner picks the same rows, threads and FFT threads for both pools. The
Mac's cached tuning of 2048² was 19% off for either (64 rows and 16 FFT
threads, 3.42 ms; measured again, 16 rows and 12 threads, 2.77 ms), so the
2048² CPU row of the table above is that much too slow; why the tuner kept it
was not traced. The box
does not gain: its 8 threads all work in every region and its step is 5 times
longer, so its workers rarely slept.

Measured and rejected on the way, M3 Max at 1024²:

- A longer poll in the old protocol: 300 us gave 981 us against 761, 2000 us
  gave 1810. Every worker joined every job, so the four without work polled on
  cores the twelve needed.
- Waiting only for the workers that entered, one counter and a wake of all
  kept: 2.2x at 256² (134 us against 296), nothing reproducible at 1024².
- A signal per worker with a system call per raise: as fast on the Mac, 4%
  slower at 256² on the box (200.4 us against 193.4), one futex call per
  worker there. The flag removed it.
- The poll length with signals per worker: 20 us gives 718 us, 100 to 2000 us
  621-638; 2000 us read 14532 us at 4096² against 13797 for 300.

Single readings up to 70% above the median exist in every variant (1388 us
once at 1024²), so only differences seen in each interleaved round count.

### The tuner caches nothing another process disturbed (2026-12-03)

The 2048² entry above was a disturbed tuning, and nothing checked. Logging
every round of forced tunings on the M3 Max (16 threads, complex64, FFTW
wisdom warm, other sessions running) showed bursts of 30-180 ms that double
the 12-thread runs and leave the 16-thread unblocked step, gated by the
efficiency cores, nearly untouched. In 3 of 26 tunings that moved the choice:
16 transform threads where 12 are faster (u12 at 1.71-1.80 ms against 0.90
at 1024², 6.04 against 4.9 at 2048²), or 32x8 blocks (0.85 ms against 0.62).
A disturbed duel only inflated both times.

Now the tuner ranks the unblocked step on every transform count again at the
end, as at the start (best of `ROUNDS`), and `control_drift` is the largest
move either way. Past `CONTROL_DRIFT` = 15%, its process takes what it chose
and nothing is cached, so the next process measures; the file moves to
version 9. Measured with `ts`-serialised forced tunings, burners being
single-threaded numpy FFT loops at 1024²:

| tunings | drift | caught |
|---|---|---|
| quiet, 5 at 1024² and 2048², 3 at 4096² (1 disturbed by another session) | 0.7-8.1%; 87% | the disturbed one |
| 2 burners until 0.2 s (1024²) or 0.5 s (2048²), 3 each | 109-121%; 44-69% | 6 of 6, all on 16 transform threads |
| 2 burners from 2.2 s, 2048², 3 | 50-55% | 3 of 3, blocked 5.0 ms against 2.6 |
| 2 burners throughout, 2048², 3 | 1.1%, 15.4%, 1.6% | 1 of 3, all 3 wrong |
| 2 burners 0.15 s in 0.5 s, 2048², 3 | 1.4-7.6% | none, all 3 right |

A steady load, or one confined to the block and row-plan rankings between
the two controls, still goes unseen. Nothing bounds the retries: processes
started together disturb each other and each tunes at its start until one is
quiet, and a machine whose own step time moves past 15% within a tuning
(unmeasured off the M3 Max) would never cache. Re-measuring at once was rejected (a
burst often outlasts a tuning, and it doubles the stall), as were the load
average (a minute late, and it counts the tuner's own threads) and the spread
of each candidate's rounds (single rounds up to 2x in quiet tunings).

Forced tuning wall time, medians, base then patched (5, 5, 3 interleaved
runs): 1.50 → 1.53 s at 1024², 2.97 → 3.11 s at 2048², 8.69 → 9.13 s at
4096²: the control's 24 steps. From an empty cache (7.3, 17.8 and 58.2 s)
that is under 1%.

### The chi kernel reads both table nodes in one load a lane (2026-12-03)

The chi(I) step (`chi_medium`, RK4 in s = ln |A|² over the table) read its two
nodes a stage lane by lane: each lane's node converted to an integer, its two
(re, im) pairs copied to the stack, the vectors loaded back with
`load_complex`. On NEON that was about 29 instructions a vector and a
store-to-load forward, two 64-bit stores read by one `ld2`.

**Profile.** Removal variants of `kernels_isa.cpp` at b23c3c8, each one piece
replaced, timed against the unchanged library in one process (min ms):
lookup (nodes broadcast from the first), log (its exponent times ln 2), the
exp under the table (its argument), the final exp and sincos (two
multiplies), one stage of four, and the memory alone (no stage, no log, a
trivial final step). The rest is RK4's and `chi_at`'s arithmetic and selects.
Each variant was written, built and timed by scripts not kept (commands
below).

:::{figure} img/charts/chi-kernel-profile.svg
:alt: Bar chart of the table below: the chi kernel's milliseconds unchanged and what removing each piece saves, and its share, on the M3 Max and the Ryzen in complex64 and complex128.

One thread at 1024², min ms: the unchanged kernel, then what each removal variant saves, and that saving's share of the unchanged time.
:::

<details>
<summary>The numbers</summary>

<!-- chart: chi-kernel-profile -->

| 1 thread, 1024², ms | M3 Max c64 | M3 Max c128 | Ryzen 4100 c64 | Ryzen 4100 c128 |
|---|---|---|---|---|
| unchanged | 8.05 | 15.28 | 14.89 | 23.80 |
| lookup | 1.92 (24%) | 1.89 (12%) | 3.43 (23%) | 6.34 (27%) |
| log | 0.72 (9%) | 1.55 (10%) | 1.38 (9%) | 3.12 (13%) |
| exp under the table | 0.57 (7%) | 1.82 (12%) | 1.35 (9%) | 3.42 (14%) |
| final exp and sincos | 1.40 (17%) | 3.64 (24%) | 3.30 (22%) | 5.18 (22%) |
| memory alone | 0.42 (5%) | 0.83 (5%) | 0.85 (6%) | 1.78 (7%) |
| the rest | 3.02 (38%) | 5.55 (36%) | 4.58 (31%) | 3.96 (17%) |

</details>

One RK4 stage instead of four leaves 4.13, 8.56, 7.85 and 11.69 ms, so a
stage costs 1.31, 2.24, 2.34 and 4.03 ms, its lookup included.

On all threads at 2048² (16 on the Mac, 8 on the box) the lookup is a larger
share: 0.85 of 2.79 ms (30%) and 3.89 of 11.05 ms (35%) for c64, 0.71 of 4.99
and 6.18 of 18.76 for c128. The memory alone runs at 220 GB/s on the Mac
(0.305 ms for 64 MB) and 26 GB/s on the box (2.62 ms), near both floors, so
the kernel is compute-bound: 9x and 4x above them.

Counters. On the box, `perf stat` (user space, 1 thread, 1024², 4 s of steps
with the harness's setup included): 120 instructions, 80 cycles and 231
FLOPs (`fp_ret_sse_avx_ops.all`, an FMA two) an element for c64, 215, 129 and
221 for c128; 1.6 and 2.8 L1 misses an element, the c64 table (45 KB) being
over the 32 KiB L1. On the Mac, Instruments' CPU Counters template
(`xctrace record --template 'CPU Counters'`, its guided bottleneck mode) puts
42% of cycles as useful, 31% instruction processing, 17% delivery and 10%
discarded (c64; c128 45, 27, 19, 10); named events need a custom
configuration in Instruments, not used here.

**Change.** `load_nodes` in `kernels_simd.h`, one per ISA, replaces
`gather_nodes`: one 128-bit row per lane holds node and node + 1 (f32; two
rows for f64), transposed in registers. NEON uses `trn1/trn2` and `zip1/zip2`;
AVX2 loads 8 rows into 4 registers with `vinsertf128` and transposes with
`unpacklo/hi`; SSE4.1 unpacks and `movelh/movehl`; scalar reads the four
reals in place. The table's layout, `kernel_arguments` and the ABI are
unchanged. The indices are the truncated nodes, as before, and the moves only
move bits: `benchmarks/chi_libraries.py` checks main's and the new library
bit for bit on every shared ISA (avx2, sse41, scalar on the box; neon, scalar
on the Mac), both widths, no, real and complex potential, dz = 1e-4, -1e-4,
1e-2, on 65669 elements: 20011 intensities log-uniform in each of
1e-9-1e-3, 1e-3-1e8 and 1e8-1e12 W/m² (the table spans 1e-3-1e8), then the
table's 5633 nodes, 0, inf and NaN. Field and peak are identical, 54 cases of
54 on the box and 36 of 36 on the Mac.

**Timing.** `chi_libraries.py`, main and patched loaded side by side, the
order reversed every other round, the best of 3 calls a round, min over 20
rounds; main loaded twice gives the noise (last column). Main is b23c3c8,
patched b406f76. Release build (-O3 -ffp-contract=off -fno-math-errno, avx2
adds -mavx2 -mfma); Apple clang 21.0.0 on the Mac, GCC 16.2.1 on the box;
dispatched ISA neon and avx2.

:::{figure} img/charts/chi-kernel-gain.svg
:alt: Bar chart of the table below: main's time over the patched library's and over main's again, per cell, on the M3 Max with 16 threads and the Ryzen with 8.

The chi kernel, min over 20 rounds of the best of 3 calls: main's time over the patched library's (gain), and over main's again (the noise).
:::

<details>
<summary>The numbers</summary>

<!-- chart: chi-kernel-gain -->

| machine, threads | cell | main ms | patched ms | gain | main again |
|---|---|---|---|---|---|
| M3 Max, 16 | c64 1024² | 0.694 | 0.599 | 1.160x | 1.017x |
| | c64 2048² | 2.728 | 2.276 | 1.199x | 1.034x |
| | c64 4096² | 10.842 | 8.994 | 1.205x | 0.985x |
| | c128 1024² | 1.288 | 1.112 | 1.158x | 1.000x |
| | c128 2048² | 4.903 | 4.466 | 1.098x | 0.995x |
| | c128 4096² | 19.505 | 17.752 | 1.099x | 0.995x |
| Ryzen 3 4100, 8 | c64 1024² | 2.823 | 2.361 | 1.196x | 1.011x |
| | c64 2048² | 11.087 | 9.267 | 1.196x | 1.000x |
| | c64 4096² | 44.230 | 36.909 | 1.198x | 1.000x |
| | c128 1024² | 4.740 | 4.339 | 1.093x | 1.006x |
| | c128 2048² | 18.683 | 17.122 | 1.091x | 0.999x |
| | c128 4096² | 74.468 | 68.250 | 1.091x | 0.999x |

</details>

SSE4.1 on the box, 8 threads (8 rounds): 1.129x for c64 at 1024² and 2048²,
1.011x and 1.004x for c128; scalar 0.994-1.038x, a tie. On one thread the Mac
gains 1.125x (c64) and 1.091x (c128) at 1024²; the box's instructions an
element fall from 120 to 98 (c64) and from 215 to 198 (c128).

**Against the peak.** At 2048² on all threads, with the box's FLOP count
(about 230 an element for c64, 220 for c128, the same algorithm on both):
the Mac steps 1.84 G elements/s for c64 (main 1.54), about 430 GFLOP/s,
28% of its 1.51 TFLOP/s FMA peak (main 24%), and 12% of the 15 G elements/s
that 240 GB/s allow at 16 B an element; c128 0.94 G/s, 28% of the fp64 peak
(half the fp32 one) and 13% of 7.5 G/s. The box steps 0.45 G elements/s for
c64 (main 0.38), 105 GFLOP/s, 20% of its 0.52 TFLOP/s (main 17%), and 23% of
the 1.97 G/s that 31.5 GB/s allow; c128 0.25 G/s, 21% of the fp64 peak and
25% of 0.98 G/s.
The FMA figure counts an add as a FLOP and an FMA as two, so the
issue slots used are more than these shares; selects, conversions and the
lookup's moves count none.

Measured and rejected:

- AVX2 hardware gathers (`vgatherdps` x4 at scale 8 for f32, `vgatherqpd` x4
  on 64-bit indices for f64), box, 8 threads, 15 rounds: 0.767x and 0.793x
  main for c64 at 1024² and 2048², 0.904x for c128, against 1.208x, 1.203x,
  1.090x and 1.091x for the row loads.
- NEON `vld4q_lane` (four lanes into four registers): a tie with the
  transpose, 1.124x against 1.125x (c64) and 1.089x against 1.091x (c128) on
  one thread at 1024², 1.260x against 1.273x on 16 threads.
- `CHI_VECTORS` 4 or 12 with the new lookup (box, 2048², 15 rounds): 1.200x
  and 1.175x against 1.174x for 8 (c64), 1.106x and 1.082x against 1.092x
  (c128). 4 is 2% ahead on c64 only, under one run's spread, and the Mac was
  not measured: 8 stays.

What is left, by the profile: the final exp and sincos (17-24%), RK4's and
`chi_at`'s arithmetic (17-38%), the exp under the table, computed for a
whole vector when one lane is below (7-14%), the log (9-13%), and the
remaining lookup (7.12 ms on the Mac's one thread at 1024² against 6.13 with
none, about 14%). Not tried: a slope table (node + 1 less node, computed once
a call) would save two subtractions a stage and vector, at a copy of the
table a call.

Commands, each queued (`ts`/`tsp -L nlse5-w2-<what> -nf`). `MAIN` and `NEW`
are the `NLSE/_lib` of builds at b23c3c8 and b406f76, `MAIN2` a copy of
`MAIN`:

```bash
python benchmarks/chi_libraries.py $MAIN $NEW --check-only
python benchmarks/chi_libraries.py $MAIN $NEW $MAIN2 --time-only --rounds 20
python benchmarks/chi_libraries.py $MAIN $NEW --time-only --sizes 1024 2048 --rounds 8 --isa sse41
```

The variants were profiled by scripts not kept: each library's chi step looped
on one thread at 1024² for 3-4 s, under `perf stat` on the box (cycles,
instructions, FP operations, L1 data accesses and misses) and under `xctrace`'s
CPU Counters template on the Mac, its trace reduced to useful, processing,
delivery and discarded shares.

### Machine-specific builds: nothing to gain (2026-12-03)

Rejected. Each candidate below makes a source build target the machine it is
installed on. They were measured on the M3 Max (Apple clang 21.0.0) and the
Ryzen 3 4100 (Zen 2, 8 threads, gcc 16.2.1) against main at b23c3c8. None
gained above the floor on any cell of either machine, so nothing ships and
the build keeps its runtime ISA dispatch.

The candidates, each one alone and then all together:

| name | build |
|---|---|
| march | `-DCMAKE_CXX_FLAGS=-mcpu=native` (arm64) or `-march=native` (x86-64): every `libnlse_cpu` source and every ISA object, plus Metal and `_nlse_mlx` on the Mac |
| lto | `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON` |
| fftwn | FFTW's `CPPFLAGS` set to `-fvisibility=hidden -mcpu=native` (or `-march=native`), which keeps its maxopt `CFLAGS` (setting `CFLAGS` would drop them), under a key of its own |
| all | the three together |

What each compiler resolved:

- On the M3 Max, `-mcpu=native` resolves to `apple-m3` (v8.6a: adds bf16,
  i8mm, hcx, fpac) in place of the default `apple-m1` (v8.5a).
- On the Ryzen, `-march=native` resolves to `-march=znver2 -mtune=znver2`.
  Beyond the `-mavx2 -mfma` that the AVX2 kernel object already has, it adds
  abm, adx, aes, bmi, bmi2, clflushopt, clwb, clzero, f16c, lzcnt, movbe,
  pclmul, rdrnd, rdseed, sha, sse4a and xsave*.
- Neither machine has AVX-512, so FFTW's `--enable-avx512` does not apply.
- FFTW's cycle-counter options change nothing on either machine. `cycle.h`
  already reads `CNTVCT_EL0` on Apple arm64 and `rdtsc` on x86-64.

Why the flags have so little to work on:

- **march.** The kernels are written in explicit vector types for each ISA
  (`kernels_isa.cpp`), compiled once per ISA with that ISA's flags, and
  chosen at load. A native flag adds no vector width. The extensions it does
  add (bf16, i8mm, BMI, SHA) do no float or double complex arithmetic. What is
  left is the scheduling model and the common sources (pool, blocked driver,
  ABI), and none of those holds a hot loop. `-ffp-contract=off` keeps the
  bits as they were.
- **lto.** The kernels are reached through each ISA's table of function
  pointers (`kernels.h`), so nothing inlines across the dispatch. FFTW is
  linked as a finished static archive, not as LTO objects.
- **fftwn.** FFTW's SIMD codelets are already compiled with their ISA's flags.
  A native flag reaches only the scalar codelets, the planner and the
  twiddles.
- **Metal and MLX host side.** Measured once, as a slope of 20 to 220 MLX
  steps, `complex64`, 7 rounds alternating main and march, medians. Host CPU
  time is 0.011 ms of a 0.128 ms step at 1024² (march 0.011 of 0.127) and
  about 0 of 0.50 ms at 2048². The host side does not show in the profile.
- **`-fno-semantic-interposition`, `-fno-plt` and visibility.** Not measured:
  - Everything but the C ABI is hidden already, in `libnlse_cpu` and in FFTW.
  - The box's PLT holds libc and pthread calls (`memcpy`, `sem_*`) plus one
    symbol of the library's own, `nlse_cpu_fft_execute`. The blocked step
    makes one such call per row transform, about 8000 a step at 2048². At a
    few ns each that is some 0.1% of the 17.5 ms step, below every floor.
  - Mach-O binds directly to its own symbols.
- **PGO.** Not measured. The hot loops are the explicit-vector kernels and
  FFTW's codelets, whose instructions a profile does not change. It would
  also need a training run at every install.

Bits, 58 arrays: every ISA, both precisions, NLSE Lie, Strang and RK4, CNLSE,
the chi step, the noise and the FFT. On the Ryzen, march and lto are
bit-identical to main. fftwn and all differ in 21 arrays, because gcc
contracts FFTW's C code into FMAs (`-ffp-contract=fast` is its default)
once the native flag enables FMA. On the M3 Max all four are bit-identical to main in its 40 arrays (scalar and NEON): FMA is in both the default `apple-m1` target and `apple-m3`, so the contraction is the same. A shipped fftwn
would need `-mno-fma` (x86) and a key that names the CPU.

How it was measured:

- Every library was built from b23c3c8:
  `cmake -S native -G Ninja -DCMAKE_BUILD_TYPE=Release <flags>`, then
  installed into a prefix of its own.
- Each process loads one library through `NLSE_NATIVE_LIB_DIR`, with
  `NLSE_BACKEND=CPU`.
- Each round runs every library in a fresh process, and the rounds rotate
  which library goes first. There are 7 rounds on each machine. On the box,
  CNLSE ran in jobs of its own, one round each, `ts`-serialised.
- The cells:
  - The 2D step as tuned (`alpha=1`, `Isat=1e5`, a slope over 40, 20 and 8
    steps at 1024², 2048² and 4096², with `dz` scaled as 1/N²).
  - FFTW forward plus inverse alone (min of 15).
  - `benchmarks/chi_step.py`'s step.
  - CNLSE at 2048² (a slope over 20 steps).

The cache decides what such a comparison measures. With a cache per library
(what an install sees), each library tunes the blocked step and plans FFTW
with `FFTW_MEASURE` itself. Cells then move by up to 24% either way, and lto
and march move the FFT cells as much as fftwn does, although neither can
change FFTW's code:

- At 4096² on the box, `complex128` ran at 0.76-0.78 of main for all four.
- At 4096² on the Mac, `complex64` ran at 1.12-1.17 for all four.
- At 2048² on the box, main tuned `complex64` to 64 rows on 4 threads and
  march and lto to 16 on 8. Their step ran at 0.77-0.78 of main.

That is plan and tuning luck, not code. So the verdict comes from every
library reading a fresh copy of main's cache: the same wisdom, hence the same
plans, and the same blocking. Medians of 7 rounds, the candidate's over main's
(below 1 is faster). The spread is main's max/min - 1 over the rounds, and a
round disturbed by another session's job sets most of the wide ones.

M3 Max, 16 threads:

:::{figure} img/charts/builds-m3-max.svg
:alt: Bar chart of the table below: each build's step over main's, per cell.

M3 Max, 16 threads, medians of 7 rounds, each candidate over main (below 1 is faster), every library reading a copy of main's cache.
:::

<details>
<summary>The numbers</summary>

<!-- chart: builds-m3-max -->

| cell | main ms (spread) | march | lto | fftwn | all |
|---|---|---|---|---|---|
| chi c64 1024 | 0.74 (16.4%) | 1.018 | 1.055 | 1.000 | 0.996 |
| chi c64 2048 | 2.92 (24.7%) | 1.044 | 1.101 | 1.002 | 0.946 |
| cnlse c128 2048 | 314.84 (3.3%) | 1.006 | 1.000 | 1.010 | 1.011 |
| cnlse c64 2048 | 190.44 (4.0%) | 0.989 | 0.996 | 0.988 | 0.989 |
| fft c128 1024 | 1.36 (21.9%) | 0.992 | 0.995 | 0.988 | 0.992 |
| fft c128 2048 | 7.48 (4.5%) | 0.996 | 1.004 | 1.007 | 0.991 |
| fft c128 4096 | 31.85 (7.7%) | 0.982 | 0.955 | 0.992 | 0.982 |
| fft c64 1024 | 0.70 (20.5%) | 0.991 | 0.985 | 0.989 | 0.984 |
| fft c64 2048 | 3.77 (6.5%) | 1.001 | 0.992 | 1.000 | 1.001 |
| fft c64 4096 | 21.25 (4.3%) | 0.999 | 0.998 | 0.996 | 0.993 |
| step lie c128 1024 | 1.66 (77.9%) | 1.006 | 1.006 | 1.005 | 1.006 |
| step lie c128 2048 | 7.24 (4.6%) | 0.997 | 0.990 | 1.004 | 1.006 |
| step lie c128 4096 | 29.07 (74.2%) | 1.021 | 1.061 | 0.975 | 0.978 |
| step lie c64 1024 | 0.80 (16.6%) | 0.993 | 1.012 | 1.011 | 1.041 |
| step lie c64 2048 | 3.40 (10.6%) | 0.998 | 1.010 | 0.976 | 1.026 |
| step lie c64 4096 | 15.65 (10.7%) | 0.975 | 0.991 | 1.002 | 1.028 |
| step strang c128 1024 | 1.68 (17.5%) | 0.984 | 0.981 | 0.993 | 0.998 |
| step strang c128 2048 | 7.27 (6.6%) | 0.991 | 1.018 | 1.001 | 0.974 |
| step strang c128 4096 | 28.48 (20.6%) | 1.002 | 1.019 | 1.013 | 1.029 |
| step strang c64 1024 | 0.81 (32.8%) | 1.024 | 0.988 | 1.027 | 1.011 |
| step strang c64 2048 | 3.35 (5.6%) | 1.019 | 1.011 | 1.008 | 1.009 |
| step strang c64 4096 | 15.63 (8.3%) | 0.992 | 1.021 | 0.981 | 0.986 |

</details>

Ryzen 3 4100, 8 threads:

:::{figure} img/charts/builds-ryzen.svg
:alt: Bar chart of the table below: each build's step over main's, per cell.

Ryzen 3 4100, 8 threads, medians of 7 rounds, each candidate over main (below 1 is faster), every library reading a copy of main's cache.
:::

<details>
<summary>The numbers</summary>

<!-- chart: builds-ryzen -->

| cell | main ms (spread) | march | lto | fftwn | all |
|---|---|---|---|---|---|
| chi c64 1024 | 2.89 (23.0%) | 0.992 | 0.995 | 0.998 | 0.993 |
| chi c64 2048 | 11.16 (0.4%) | 0.999 | 0.999 | 1.001 | 1.000 |
| cnlse c128 2048 | 1994.78 (7.3%) | 0.987 | 0.987 | 0.988 | 0.990 |
| cnlse c64 2048 | 1098.93 (13.2%) | 1.001 | 0.997 | 1.015 | 1.009 |
| fft c128 1024 | 10.70 (2.8%) | 1.002 | 0.995 | 0.989 | 0.991 |
| fft c128 2048 | 44.60 (2.6%) | 1.000 | 1.002 | 1.024 | 1.023 |
| fft c128 4096 | 228.52 (8.3%) | 0.981 | 0.985 | 1.000 | 1.002 |
| fft c64 1024 | 5.70 (12.5%) | 0.965 | 0.975 | 0.995 | 0.977 |
| fft c64 2048 | 25.90 (5.8%) | 0.988 | 1.005 | 0.988 | 0.988 |
| fft c64 4096 | 108.68 (3.8%) | 0.996 | 0.997 | 0.999 | 1.000 |
| step lie c128 1024 | 7.61 (30.2%) | 0.997 | 0.997 | 0.999 | 0.987 |
| step lie c128 2048 | 27.39 (24.0%) | 0.976 | 0.975 | 0.982 | 0.977 |
| step lie c128 4096 | 129.56 (38.6%) | 0.985 | 1.008 | 0.981 | 0.990 |
| step lie c64 1024 | 4.06 (34.0%) | 1.017 | 1.003 | 1.008 | 1.011 |
| step lie c64 2048 | 17.64 (51.9%) | 1.006 | 0.998 | 0.987 | 1.031 |
| step lie c64 4096 | 58.40 (27.3%) | 0.986 | 0.983 | 0.985 | 0.985 |
| step strang c128 1024 | 7.66 (21.7%) | 0.987 | 0.989 | 0.989 | 0.980 |
| step strang c128 2048 | 27.37 (26.2%) | 0.981 | 0.976 | 0.985 | 0.982 |
| step strang c128 4096 | 127.07 (16.7%) | 1.002 | 0.999 | 1.004 | 0.996 |
| step strang c64 1024 | 4.18 (33.2%) | 0.996 | 0.988 | 0.988 | 0.993 |
| step strang c64 2048 | 17.53 (36.3%) | 1.018 | 0.996 | 0.996 | 1.013 |
| step strang c64 4096 | 58.44 (27.7%) | 0.996 | 0.984 | 0.978 | 1.006 |

</details>

No ratio moves past its floor, and no paired ratio stays on one side of 1 by
more than it.

Worth re-testing when:

- a hot loop is left to the compiler's auto-vectorisation rather than written
  in vector types;
- a machine has AVX-512. Then add an AVX-512 ISA object and FFTW's
  `--enable-avx512` to the dispatch, not `-march=native`.

Open: the same library's tuning and FFTW plans differ by up to 24% from one
cache to the next (main's 64x4 against 16x8 at 2048² on the box).

### The complex64 linear step adds its change (2026-12-03)

**Problem.** A complex64 step multiplied the whole spectrum by P and took it
back: the FFT round trip rounds the whole field each step, a phase error that
grows with the steps whatever P is. **Change.** complex64 now steps by
A + IFFT((P - 1) FFT(A)): the rounding falls on the small term only. P - 1 is
built on the host in complex128 (NumPy's complex `expm1`, expm1 and sin² forms)
and rounded once; the separable factors become (r, s, u) with
(P - 1)/N = (r[y] + u[x]) s[x], declined (the step takes the grid) where one
passes `INCREMENT_FACTOR_BOUND`, 2^23: the column pass multiplies spectra by
r + u. (Since 2026-12-21 the grid is
[built from the factors](#a-new-step-is-built-from-its-axis-factors-2026-12-21).)
Unblocked, one native call copies, transforms, multiplies,
transforms back and adds, on a scratch of the batch's size;
blocked, the transforms run on a field-sized buffer and the third pass adds it
(7 field transfers a step instead of 6). complex128 and RK4 are unchanged to
the bit (36 runs, 7 solvers x 3 splittings, unblocked and blocked, one shared
plan cache). ABI 12, `cpu_blocking.json` version 10.

**Error**, NLSE linear, 128², 10^4 steps over one Rayleigh length, M3 Max,
max |phase error| against the closed form (plane wave on Fourier bin 5; a
Gaussian beam where |A| > 1e-2 max):

| tree | path | plane wave rad | plane rel. L2 | Gaussian rad |
|---|---|---|---|---|
| f7a81bd | unblocked | 1.360e-4 | 2.643e-4 | 2.877e-4 |
| f7a81bd | blocked 8x2 | 4.191e-4 | 3.286e-4 | 5.654e-4 |
| main 6602876 | unblocked | 1.360e-4 | 2.643e-4 | 2.877e-4 |
| main 6602876 | blocked 8x2 | 3.460e-4 | 3.140e-4 | 7.021e-4 |
| patched | unblocked | 2.576e-6 | 8.128e-7 | 9.151e-6 |
| patched | blocked 8x2 | 2.334e-6 | 7.236e-7 | 9.754e-6 |

Ryzen 3 4100, unblocked: main 2.200e-4 rad (rel. L2 2.947e-4, Gaussian
3.368e-4), patched 2.081e-6 (7.886e-7, 9.239e-6).

**Cost**, M3 Max (16 threads, tuned per tree), ms a step and peak RSS, min of
3 interleaved rounds of 4 and 24 steps, n2 != 0:

| grid | batch | path | main ms | patched ms | main MiB | patched MiB |
|---|---|---|---|---|---|---|
| 256² | 1 | unblocked | 0.13 | 0.15 | 129 | 131 |
| 256² | 8 | unblocked | 0.52 | 0.55 | 149 | 151 |
| 1024² | 1 | blocked 16x12 | 0.56 | 0.51 | 295 | 296 |
| 1024² | 8 | unblocked | 11.59 | 13.39 | 551 | 631 |
| 2048² | 1 | blocked 16x12 | 2.78 | 3.18 | 753 | 817 |
| 2048² | 8 | unblocked | 43.88 | 50.84 | 1814 | 2133 |

Up to 1.16x main's time where the field is large, by the extra pass; the batch
scratch costs a batch's field (256 MiB at 2048² x 8). The accuracy is the
owner's call (2026-12-01): no switch back. The tuner's candidates share one
increment buffer: each its own held 15 fields at once, 480 MiB at 2048².
Ryzen 3 4100 (8 threads, GCC, avx2), same script and rounds:

| grid | batch | path (main / patched) | main ms | patched ms | main MiB | patched MiB |
|---|---|---|---|---|---|---|
| 256² | 1 | blocked 64x4 | 0.11 | 0.12 | 343 | 343 |
| 256² | 8 | unblocked | 2.73 | 3.55 | 361 | 367 |
| 1024² | 1 | blocked 16x8 | 3.06 | 3.86 | 494 | 496 |
| 1024² | 8 | unblocked | 66.13 | 85.21 | 712 | 808 |
| 2048² | 1 | blocked 16x8 / 8x8 | 12.05 | 14.75 | 899 | 962 |
| 2048² | 8 | unblocked | 247.97 | 322.21 | 1824 | 2208 |

The box pays more, 1.09-1.30x; its 31.5 GB/s against the Mac's 240 would make
the extra field pass dearer, not verified. Left: an out-of-place forward plan would save the
unblocked step's copy pass.

Checked again on the whole branch (2026-12-04, M3 Max, b1c4447 against main
846f297): `benchmarks/roofline.py --sizes 1024 2048 4096 --backends CPU`, six
pairs in one queue job, a tuning cache per tree, the first pair discarded,
median of the paired ratios [range]. Lie 1.12x [1.05, 1.40] at 1024² (0.709
to 0.772 ms), 1.13x [1.01, 1.23] at 2048² (2.85 to 3.23), 1.05x [1.01, 1.09]
at 4096² (13.8 to 14.8); Strang 1.09x, 1.16x, 1.05x; RK4 0.99x to 1.02x.
The roofline charges the step 56 B a point for 48 (`INCREMENT_READS`).

Not tried, by arithmetic: P - 1 at the field's width (exp, then minus 1)
keeps only the rounding of the 1 near K = 0, no better than P.

Commands (`ts -L nlse5-i1-<what> -nf`), trees built with
`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release` (Apple clang 21.0.0, neon):

```bash
python benchmarks/c64_increment.py error --tree main=$MAIN --tree patched=$NEW
python benchmarks/c64_increment.py error --tree f7a81bd=$F7A
python benchmarks/c64_increment.py cost --tree main=$MAIN --tree patched=$NEW \
  --sizes 256 --batches 1 8 --rounds 3   # then 1024, then 2048
```

### The coupled linear step takes the blocked passes (2026-12-04)

**Problem.** The blocked step fuses the nonlinear step into its third pass, so
only a scalar 2D field took it. A coupled field (`CNLSE`), a batch, a
non-local or chi(I) medium stepped their linear part unblocked: a transform
pair over the whole stack, then the multiply. **Change — deployed.** The same
three passes with no nonlinear step, `nlse_cpu_blocked_linear_c64/_c128`
(`BlockedStep.linear`), run plane by plane, each plane on its own factors:
`CNLSE`'s two components each split into (rows, columns), or (rows, columns,
offsets) at complex64. Taken wherever the tuner chose blocking for the
plane's grid (a stack's plan asks for its grid's step), on that step's
scratch and increment buffer; unblocked elsewhere, as before. `DDGPE`'s
cavity dispersion has a cross term and stays unblocked; 1D and 3D solvers are
not 2D. ABI 13 at the time; 14 now. No second tuning: the linear step takes the split step's.
Where blocking loses, it loses here too: at 64² complex64 the blocked linear
step took 26-34 us for two planes against 19 us unblocked (best of 7).

**Behaviour change.** A coupled or batched run now tunes its grid and dtype on
its first run, as a scalar 2D run already did: 0.26 s of a 0.37 s 256²
`CNLSE` run on a fresh cache. `NLSE_CPU_BLOCKING=0` skips it, and the
blocking with it.

**Rejected:** the split step with a null nonlinear part (g = 0, no loss) for
the linear step. The same bits, but its third pass still runs the nonlinear
kernel: per 2-plane linear step, ms, min of 7, M3 Max, 16 threads, on the
tuner's steps below, against 1.306 / 5.846 / 27.118 native at 1024² / 2048² /
4096² complex64 and 10.490 at 2048² complex128, it took 1.514 / 6.535 /
29.346 and 12.250 (1.08-1.17x). Unblocked: 2.991 / 12.147 / 61.112 and
15.836. Only this cost tells the two apart: no test asserts it.

**Cost**, M3 Max (16 threads), ms a step, base 9666318 against the patch,
7 interleaved rounds, one process per side and round, slope of 5 to 25
steps, min / median. Loss and saturation, one Gaussian per component; dz
5e-5 m at 1024², times (1024/n)² at n², so 1.25e-5 m at 2048² and
3.125e-6 m at 4096². The tuner's choice for
every grid: 16 rows x 12 threads (tile 8 at 1024², 16 above), complex64; 8 x
12, tile 16, at 2048² complex128.

| solver | splitting | grid | dtype | base ms | patched ms | gain |
|---|---|---|---|---|---|---|
| `CNLSE` | Lie | 1024² | complex64 | 3.59 / 3.71 | 1.62 / 1.78 | **2.21x** |
| `CNLSE` | Lie | 2048² | complex64 | 14.20 / 14.45 | 7.52 / 8.03 | **1.89x** |
| `CNLSE` | Lie | 4096² | complex64 | 69.73 / 70.83 | 33.82 / 35.97 | **2.06x** |
| `CNLSE` | Strang | 1024² | complex64 | 3.95 / 4.16 | 2.17 / 2.35 | **1.82x** |
| `CNLSE` | Strang | 2048² | complex64 | 16.02 / 16.58 | 9.42 / 9.87 | **1.70x** |
| `CNLSE` | Strang | 4096² | complex64 | 76.57 / 77.68 | 41.50 / 42.30 | **1.85x** |
| `CNLSE` | Strang | 2048² | complex128 | 24.35 / 24.75 | 19.25 / 19.57 | **1.26x** |
| `CNLSE`, batch of 2 | Strang | 1024² | complex64 | 11.47 / 11.66 | 7.59 / 7.97 | **1.51x** |
| `NLSE` | Strang | 1024² | complex64 | 0.78 / 0.90 | 0.78 / 0.92 | 1.00x |
| `NLSE` | Strang | 2048² | complex64 | 3.61 / 3.87 | 3.58 / 3.82 | 1.01x |
| `NLSE` | Strang | 4096² | complex64 | 16.68 / 17.01 | 14.94 / 16.96 | 1.00x (medians) |

The scalar step runs the same code before and after; its 4096² minimum moved
by noise, its median did not. Blocked and unblocked coupled runs agree within
the blocked step tests' bound (50 eps of the width times max |A|), each
splitting, both widths, batched or not. Not measured: RK4, which this leaves
unblocked: its stages need the linear step out of place (read A, write the
stage) and no increment sum.

The same cells on the Ryzen 3 4100 (8 threads, DDR4), base 9666318 against
7e6c79c, the same script from a directory outside both trees, each side on
its own library; the tuner chose 16 rows x 8 threads, tile 16, at 1024² and
8 x 8, tile 8, above. ms a step, min / median:

| solver | splitting | grid | dtype | base ms | patched ms | gain |
|---|---|---|---|---|---|---|
| `CNLSE` | Lie | 1024² | complex64 | 22.27 / 22.35 | 10.58 / 10.78 | **2.10x** |
| `CNLSE` | Lie | 2048² | complex64 | 83.21 / 91.70 | 34.77 / 39.45 | **2.39x** |
| `CNLSE` | Lie | 4096² | complex64 | 361.9 / 380.8 | 157.3 / 196.0 | **2.30x** |
| `CNLSE` | Strang | 1024² | complex64 | 25.24 / 25.39 | 13.52 / 13.56 | **1.87x** |
| `CNLSE` | Strang | 2048² | complex64 | 100.8 / 101.3 | 53.71 / 54.07 | **1.88x** |
| `CNLSE` | Strang | 4096² | complex64 | 401.1 / 407.2 | 205.4 / 221.0 | **1.95x** |
| `CNLSE` | Strang | 2048² | complex128 | 145.2 / 149.6 | 82.24 / 90.31 | **1.77x** |
| `CNLSE`, batch of 2 | Strang | 1024² | complex64 | 71.45 / 72.12 | 47.65 / 48.38 | **1.50x** |
| `NLSE` | Strang | 1024² | complex64 | 4.06 / 4.09 | 4.05 / 4.10 | 1.00x |
| `NLSE` | Strang | 2048² | complex64 | 16.05 / 16.20 | 16.06 / 16.16 | 1.00x |
| `NLSE` | Strang | 4096² | complex64 | 67.13 / 68.12 | 67.68 / 68.40 | 0.99x |

The gains are the M3 Max's or larger (complex128: 1.77x against 1.26x), on a
machine whose memory is seven times slower: the passes save traffic there too.

Measured by a script not kept: each tree's venv built from its own checkout,
one fresh process per cell and round, the two trees alternating which goes
first, the per-step cost the slope between two step counts, `NLSE_CACHE_DIR`
on one cache holding the grids' tunings.

### The CPU split step held in the mixed domain (2026-12-21)

The blocked step reads and writes the field three times a step: the rows
forward, the columns there and back with the propagator between, the rows back
with the nonlinear step. On the Ryzen 3 4100 that is 56 B a point against
31 GB/s, under half of its time; the rest was FFTW's transforms, the gathers and
scatters around them, and passes that left L2.

A run on a grid of powers of two (64 and up) now holds the field transformed
along x from one step to the next, in a buffer of the plan's own, and takes two
passes a step, 32 B a point:

- the columns: forward along y, the propagator, back;
- the rows: back along x, the nonlinear step, forward along x.

Only the run's first and last passes touch the field itself, so a run of one
step (a callback reading the field every step) still takes three. The buffer
lives as long as the run: the solver frees it with the others of `out_field`.

What makes that cheaper than FFTW's blocked passes:

- **Own transforms, across vectors.** Radix 4, one radix 8 where the length is
  no power of 4; the levels run across SIMD vectors, on split real and
  imaginary parts. Forward leaves the frequencies in bit-reversed order and
  inverse takes them so: the propagator's factors are put in that order once a
  run, and nothing is reordered in between. FFTW's plans cannot leave the order
  out.
- **No gather or scatter.** The column pass's first level reads the state and
  its last writes it.
- **The rows take the columns' outermost level.** A whole column of a 4096 grid,
  a few cache lines wide, is 1 MB and leaves the Ryzen's 512 KB L2. The row pass
  joins rows j, j + NY/4, ... (NY/8 where NY is no power of 4) and does that level
  on them, so the column pass works on a quarter or an eighth of a column:
  256 KB at most up to 4096 rows. This took 4096² from 63.3 to 37.5 ms a step, 2048² from 9.13
  to 8.6 and 1024² from 2.31 to 1.84 (complex64, 4 threads, Lie, long runs).
- **The nonlinear step on split vectors, in L1.** The row pass steps a chunk of
  each leg between the two outer butterflies along x, so its load and store
  passes go. The kernel itself turns by a polynomial sine and cosine without the
  range reduction's shuffles: 3.89 to 1.34 ns a point with loss on one Ryzen
  core.

complex64 keeps adding its change (`A + IFFT((P - 1) FFT(A))`): a run adds each
increment to the transformed field, the nonlinear one included. Coming back to
space it adds the field the change of its transform since it left
(`A + IFFT(U - FFT(A))`), a row transform more in the last pass: there and back
alone, a complex64 field loses 3e-8 of its norm, always the same way, which a
callback every second step added up to -7.3e-5 over 4000 steps (128²). Added so,
the norm of a lossless Kerr beam moves by +1.4e-5 to +1.6e-5 over those 4000 steps
in runs of 2, 8 or 64, against -1.7e-5 with the unblocked step (`out_field`, Lie,
the same on both machines): 4e-9 a step, float32's rounding. Against complex128, its error is up to 1.5 times the blocked step's on a
lossless Lie run of tens of steps, 2.2 times at 100 steps, and stays under the tests'
bound of 50 eps of the width times max |A|; complex128 agrees to 1e-14.

The tuner measures the thread count and the unblocked step
(`cpu_blocking.json`, version 11: one more measure a grid), not the three FFTW
passes: they never win where both can run. On the Ryzen, at the threads each
tuner picked, they take 3.90, 15.7 and 68.1 ms at 1024², 2048² and 4096²,
the new passes 1.82, 8.26 and 37.3. A run opens and closes with
a pass of its own, so short ones gain less: 2.75 and 12.1 ms a step at 1024² and
2048² in runs of one step, 2.11 and 9.59 in runs of 4 (4 threads, best median of 5
rounds, load 5 to 8).
FFTW and the three blocked passes keep the other lengths. The linear step of
coupled, non-local and chi(I) runs goes through the same passes, one step at a time.

**A run on the CPU goes 0.5 s between two chances to stop** (2026-12-22).
`out_field` cut a run into native calls of 0.1 s so that Ctrl-C lands between two:
at 4096² on the Ryzen that is two steps a call, each call paying its opening and
closing passes, about 12 ms. ms a step by the length of a call, `complex64`, loss
and saturation in the medium, minimum and median of 4 rounds in one process (time
of 2n steps less that of n, load 9 to 10):

| run | grid | 0.1 s | 0.25 s | 0.5 s | 1 s |
|---|---|---|---|---|---|
| Lie | 1024² | 1.79, 1.79 | 1.79, 1.89 | 1.76, 1.76 | 1.75, 1.76 |
| Lie | 2048² | 8.53, 8.50 | 8.18, 8.20 | 8.06, 8.07 | 8.02, 8.05 |
| Lie | 4096² | 44.8, 44.6 | 38.6, 39.1 | 36.3, 37.3 | 35.8, 35.0 |
| RK4 | 2048² | 53.8, 55.0 | 48.2, 48.4 | 47.7, 47.8 | 47.1, 47.1 |
| RK4 | 4096² | 265, 280 | 261, 284 | 274, 279 | 249, 265 |

At 0.5 s a Lie step is within 7 % of the 1 s one at 4096² and Ctrl-C still answers
in half a second; RK4 at 4096² takes one step a call up to 0.5 s. The GPU
backends keep 0.1 s, since a longer launch holds the display.

`out_field` on the Ryzen 3 4100, `complex64`, loss and saturation in the medium, each
tree on its own tuning, ms a step (time of 2n steps less that of n, median of 5
interleaved rounds, minimum and maximum in brackets). The rows marked † ran in calls
of 0.1 s, the others in calls of 0.5 s:

| run | grid | 6.0.1 | mixed domain | times faster |
|---|---|---|---|---|
| Lie | 1024² | 4.20 [4.19, 4.27] | 1.85 [1.83, 1.94] | 2.28 |
| Lie | 2048² | 21.3 [20.7, 21.4] | 9.50 [8.45, 9.54] | 2.24 |
| Lie | 4096² | 70.4 [66.5, 85.0] | 43.3 [43.0, 51.8] † | 1.63 |
| Strang | 1024² | 4.25 [4.17, 4.27] | 1.83 [1.83, 1.85] | 2.32 |
| Strang | 2048² | 21.3 [21.0, 21.7] | 9.36 [8.41, 9.50] | 2.28 |
| Yoshida | 1024² | 15.3 [15.0, 15.5] | 6.80 [6.77, 6.87] | 2.24 |
| Lie, a potential | 1024² | 4.21 [4.20, 4.27] | 1.91 [1.91, 1.93] | 2.20 |
| Lie, a callback every step | 1024² | 4.25 [4.20, 6.02] | 3.42 [2.88, 3.51] | 1.24 |
| Lie, a callback every step | 2048² | 20.9 [16.4, 21.1] | 13.1 [11.8, 13.3] | 1.59 |
| Lie, a callback every step | 4096² | 71.1 [70.1, 83.8] | 48.4 [48.2, 52.1] † | 1.47 |
| Lie, a callback every other step | 1024² | 4.22 [4.20, 6.10] | 3.02 [2.46, 3.12] | 1.40 |
| Lie, a callback every other step | 2048² | 20.9 [16.5, 21.0] | 12.2 [11.1, 12.3] | 1.71 |
| Lie, a callback every other step | 4096² | 70.5 [65.5, 84.8] | 43.4 [43.3, 45.4] † | 1.62 |
| Strang, a batch of 2 powers | 1024² | 9.27 [9.19, 9.35] | 3.59 [3.55, 3.66] † | 2.58 |

What was tried and dropped, ms a step on the Ryzen at 4 threads, complex64:

| tried | 1024² | 2048² | 4096² |
|---|---|---|---|
| as merged: bands of 4 lines, 4 groups prefetched ahead in each row | 1.81 | 8.57 | 37.3 |
| prefetching the next row instead | 1.84 | 8.61 | 37.5 |
| no prefetch in the row pass | 1.78 | 9.03 | 37.7 |
| bands of 8 lines | 1.86 | 8.61 | 43.2 |
| bands of 2 lines | 1.89 | 8.86 | 37.2 |

Also dropped: four vectors a butterfly at once (up to twice slower on the M3
Max, which runs out of registers); a state without the padding of each row (36
against 25 ms, one thread, 2048²: the rows' starts share cache sets); updating U
itself in the mixed domain at complex64 instead of adding increments, whose
rounding is what "The complex64 linear step adds its change" removed.

What this leaves: at the Ryzen's 31 GB/s
(`docs/performance.md`), moving 32 bytes a point takes 1.08, 4.33 and 17.3 ms at
1024², 2048² and 4096²: 59, 46 and 40 % of the Lie step above. There are no
AVX-512 kernels in the library, so none here; neither machine has the
instructions. From 16384 rows on, an eighth of a column leaves a 512 KB L2 again:
a second outer level would be the way.

### RK4 in the mixed domain on the CPU (2026-12-22)

An RK4 step ran its eight transforms unblocked, each slope opening on a
single-threaded copy of the field: 624 B a point. On the grids of the mixed-domain
split step (above), with one value of each parameter a field, the native library
now runs whole RK4 runs on the same passes. Stage by stage, with y the stage's
field, k its slope, s the slopes' weighted sum and u the step's field, all held
transformed along x:

- the row pass takes y back along x, evaluates the nonlinear slope there and
  leaves its transform;
- the column pass adds the linear slope (the operator times y, along y) to it and,
  in the same pass, updates s and writes the next y, or u at the last stage.

That is eight passes and 232 B a point, no copy, and three more fields in the
plan, allocated by the first RK4 run. A batch's members run one after the other.
Non-local, chi(I) and coupled runs, parameters that vary over the grid, and other
lengths keep the slopes through FFTW.

`out_field` on the Ryzen 3 4100, as the split step's table:

| run | grid | 6.0.1 | mixed domain | times faster |
|---|---|---|---|---|
| RK4 | 1024² | 39.7 [38.1, 40.6] | 11.2 [11.2, 11.3] | 3.54 |
| RK4 | 2048² | 193 [171, 196] | 49.2 [46.5, 57.1] | 3.93 |
| RK4 | 4096² | 814 [805, 841] | 270 [270, 273] † | 3.01 |
| RK4, a callback every step | 1024² | 42.0 [38.1, 47.0] | 15.3 [13.0, 15.8] | 2.74 |
| RK4, a batch of 2 powers | 1024² | 86.5 [77.2, 101] | 23.3 [23.2, 23.5] † | 3.71 |

**The slope takes one vector at a time** (2026-12-22). The nonlinear step's
kernels take two vectors together; the slope, written the same way, lost to 6.0.1's
kernel wherever it ran on one thread. Nanoseconds a point, no potential, 65536 points
(the largest call that stays on one thread), median:

| machine, width | 6.0.1 | two vectors | one vector |
|---|---|---|---|
| Ryzen 3 4100 (avx2), complex64 | 0.789 | 1.666 | 0.788 |
| Ryzen 3 4100 (avx2), complex128 | 1.505 | 3.328 | 1.506 |
| M3 Max, complex64 | 0.363 | 0.404 | 0.362 |
| M3 Max, complex128 | 0.656 | 0.738 | 0.657 |

At 1 M points, on every thread, the three are level on the Ryzen (0.84, 0.85 and
0.82 ns), and so is the whole mixed-domain RK4 step at 1024² (11.36 ms either way).
Why two vectors cost the Ryzen twice the time in the slope and not in the step was
not looked into.

**Two trees are compared on one FFTW wisdom** (2026-12-22). 256 lines of 4096 on the
M3 Max read 0.90 times 6.0.1's speed non-local and 0.92 with RK4: each tree had
planned the transform for itself, and `FFTW_MEASURE` had kept another plan. With the
one wisdom file both take 3.6 ms a step non-local and 8.8 with RK4, with the other
4.1 and 9.5.

Not done: low-storage forms of classic RK4 with three registers (Blum's) save
one field of traffic in some stages and add a combination to each; and an
out-of-place FFTW plan for the runs left on the host path, whose copy stays.

### A line stays in its core (2026-12-22)

A step of `NLSE_1d` or `CNLSE_1d` was a call from Python for each stage, over the
whole batch: two transforms, the propagator, the nonlinear step. A line of 1024
points holds 8 KB, less than a core's first cache, and its step cost more in calls and in
waking threads than in arithmetic.

A run now hands the native library all its steps up to the next callback
(`native/cpu/line.cpp`). The threads share out the lines of the batch, one at a
time, and each takes its line through every step, on the transforms of the
mixed-domain step ("The CPU split step held in the mixed domain"): frequencies in
bit-reversed order, the propagator put in that order once a run. The two lines of a
`CNLSE_1d` pair are stepped together, so the coupled nonlinear step reads both
densities from registers, and the Rabi rotation stands between the two nonlinear
lengths around it. complex64 adds each step's change to the field in space, as the
solver's own step does; complex128 takes the propagator whole.

It takes lines of a power of two points from 64 up, split step, one value of each
parameter a line, V real or complex. A pair's loss is solved in closed form where
the solver's step solves it (`pair_solved`, `native/cpu/kernels_isa.cpp`). RK4, non-local and chi(I) runs and the other
lengths keep the solver's steps.

Accuracy, against the solver's own steps: complex128 within 1e-13 relative. complex64
within 1e-6 a linear sub-step (Yoshida has three): Yoshida reads 1.07e-6, where each
is about 1e-6 from complex128 (lossy: 8.8e-7 here, 1.1e-6 for the solver's steps).
Over 1e5 lossless complex64 steps at 64 points the norm stays within 2e-5; the
solver's own drifts by 1.2e-5, and taking the propagator whole at complex64 by 2.1e-3.

With at least as many lines as threads, each thread has a line and nothing is
measured. With fewer, threads are idle, and a long enough line runs faster on the
solver's steps, whose transforms share it out: no length is written down for that,
the first run races the two (`cpu_tuning.line_threads`), by the rounds, the control
and the margin of the blocked step's race, and caches the answer by members,
components, points, dtype and threads. A round covers at least the points of 4 steps
of a 64 x 64 grid, 256 steps of a line of 64: 4 of those are over in microseconds.

M3 Max, 16 threads, lossless, no potential, no callback, the solver's own steps ->
a run on the lines, µs a step, medians of interleaved rounds:

| run | 64 points | 256 | 1024 | 4096 | 16384 | 65536 |
|---|---|---|---|---|---|---|
| `NLSE_1d` Lie, 1 line | 8.0 -> 0.14 | 20 -> 0.60 | 25 -> 2.6 | 36 -> 11 | 61 -> 50 | 172 -> 222 |
| 8 lines | 14 -> 0.16 | 18 -> 0.68 | 33 -> 3.0 | 67 -> 14 | 189 -> 60 | 560 -> 255 |
| 64 lines | 32 -> 0.96 | 45 -> 3.9 | 149 -> 18 | 335 -> 71 | 1392 -> 297 | |
| 512 lines | 72 -> 7.0 | 146 -> 29 | 491 -> 150 | | | |
| 1 line, `complex128` | 10 -> 0.26 | 23 -> 1.1 | 30 -> 4.9 | 48 -> 22 | 77 -> 120 | 217 -> 529 |
| 1 line, Yoshida | | 68 -> 1.7 | 89 -> 7.1 | 129 -> 33 | | |
| `CNLSE_1d` Lie, 1 pair | 22 -> 0.26 | 24 -> 1.1 | 32 -> 4.7 | 52 -> 22 | 128 -> 109 | 476 -> 478 |
| 8 pairs | 37 -> 0.27 | 49 -> 1.2 | 71 -> 5.0 | 173 -> 24 | 455 -> 120 | 2210 -> 542 |
| 64 pairs | 58 -> 1.4 | 97 -> 5.9 | 294 -> 26 | 774 -> 122 | | |

With a callback at every step, a run the lines take is still 1.4 to 7.2 times faster:
a call into the library costs 5.5 µs for one line. The race of one line took the lines
up to 4096 points (a pair at `complex128`: 1024) and the solver's steps above, the same
answer 7 times of 7 in each of 56 cases, in 0.01 to 1.24 s. With 8 lines or pairs it took the lines at
every length to 262144. The Ryzen is not timed yet.

The transform's leaf (8 to 64 KB) and the piece of a line stepped at once (1 to 4 KB)
move a step by less than 3 %, `NLSE_1d` and `CNLSE_1d`, 1024 to 131072 points: they
stay at 16 KB and 2 KB.

Not done: RK4 on a line, which needs a loop over the stages, three more arrays a
thread and an entry of its own, about 100 lines; and one long line split over
threads.

### Twiddles that keep the norm (2026-12-22)

A lossless `complex64` run of the mixed-domain step lost 2 to 3.5e-8 of its norm a
step under a nonlinearity, always the same way, where the unblocked step loses under
1e-9. Each step adds the transform of what the medium changed, `F(N(x) - x)`. A
rounded twiddle has `|w|² = 1 + e`, so the transform and its inverse multiply a
frequency by `1 + e(k)`: the norm moves by `e(k) (1 - cos φ)` a step, φ the step's
nonlinear phase, and the phase by an error that grows as the square of the steps.
Two constants did it:

- **The twiddles.** Each was rounded to nearest. Now the three of a radix-4
  butterfly (or those of one lane of the level across lanes) are rounded together,
  each to the neighbour that brings the sum of their excesses nearest 0
  (`put_turns`, `native/cpu/twiddles.h`). A butterfly's mean excess falls from
  1.5e-8 to 3.6e-9 rms, and a twiddle's own error grows from 2.1e-8 to 3.1e-8.
- **1/√2**, in the radix-8 level of the lengths that are no power of 4 (128, 512,
  2048; with AVX2, of every length). The nearest float32's square is 3.4e-8 low. It is
  now applied as two terms, 181/256 and the rest, which needs no fused
  multiply-add. That costs 8 operations in an 8-point butterfly at `complex64`;
  `complex128` keeps the one product.

A plane wave in a Kerr medium turning it by 1 rad a step, neon, change of its modulus
a step, for the waves (1, 0), (0, 1), (3, 5) and (7, 2) of the grid:

| grid | before | after |
|---|---|---|
| 64² | -2.4e-8, -1.5e-9, -2.1e-8, -2.3e-8 | -4.1e-9, -2.2e-9, -1.8e-9, -1.8e-9 |
| 128² | -3.1e-8, -8.9e-9, -2.4e-8, -3.0e-8 | -4.8e-9, -1.4e-9, -1.0e-9, -2.8e-10 |
| 256² | -3.4e-8, -1.5e-9, -3.2e-8, -2.6e-8 | +2.1e-9, -1.4e-9, -1.4e-9, -2.0e-9 |

The step's time is unchanged: 0.98 to 1.01 of the old for `NLSE` and `CNLSE`, lossless
Lie, `complex64` at 512², 1024² and 2048² and `complex128` at 512² and 2048² (M3 Max,
medians of 7 interleaved rounds). The Ryzen is not timed. The fused-axis passes of
CUDA and OpenCL lose 1.5e-9 a step at 256² whichever way their table is rounded
(OpenCL, M3 Max), so theirs is left alone.

## OpenCL (PyOpenCL + VkFFT)

**Native OpenCL C kernels instead of PyOpenCL array expressions — deployed.**
Array expressions launch an implicit kernel per operation and allocate
temporaries. `rabi_coupling` became one launch instead of six plus a buffer
allocation; `apply_propagator` one launch instead of an implicit `A *= prop`
with a temporary. Both now run at 100% and 77% of best observed bandwidth.

**A program cache — deployed.** Keyed by `(context_hash, precision)`.

**`-cl-fast-relaxed-math` — rejected on correctness; `-cl-mad-enable` alone.**
It implies `-cl-unsafe-math-optimizations`, which permits reassociation, and a
V-reading kernel and its generated no-V twin are not the same expression to
reassociate: `g * A_sq * sat + V` against `g * A_sq * sat`. POCL ordered the
multiplies differently in the two, so a potential of *exactly zero* moved the
result by about an ulp. Over 20 steps that accumulates coherently into the
nonlinear phase and reached 8.3e-7, eight times the tolerance in
`tests/integration/test_zero_potential.py` — a red CI for months. Apple and
NVIDIA compiled both twins alike and stayed bit-identical, which is why
nothing local reproduced it.

Measured on POCL 7.1, launching the two twins on one field: 1256 of 4096
elements differ under `-cl-unsafe-math-optimizations` or
`-cl-fast-relaxed-math`; none differ under `-cl-mad-enable`, under
`-cl-finite-math-only`, or under no flags. Contraction is not the problem —
`mad` is one rounding of the *same* expression.

`-cl-finite-math-only` went too: it promises no infinity reaches the kernels,
and `Isat` defaults to `np.inf`.

Free on Apple within a noisy machine's resolution — 1.05x, 0.99x, 0.86x, 0.98x
on 1024 split_step single and double, 2048 split_step and 1024 RK4, against
per-cell noise of 23%, 12%, 25%, 7%. *Challenge this* on a quiet machine, but
the correctness argument stands whatever the timing says: a relaxed flag can
only come back with something that keeps the twins on the same bits.

**Reproducing a POCL-only failure.** `conda create -n poclrepro -c conda-forge
pocl pyopencl pyvkfft matplotlib numba scipy pytest`, then run with
`PYTHONPATH` set to the repo. POCL is the only platform visible inside that
env, so the CI backend runs locally without disturbing the Apple one. Two
hypotheses were refuted from CI alone before this was tried, a full round trip
each. Note arm64 POCL shows the ulp divergence but not the test failure, and
fails `test_double_precision` for unrelated reasons.

**Strided work-items — rejected** (branch `perf/cl-strided-kernels`,
`406ed45`, `b9b9a36`, unmerged). CL is at parity with MLX on bandwidth and on
`apply_propagator`, and faster on the FFT; the one deficit is the nonlinear
kernels, 2.0–2.4x slower at every size, because the transcendentals raise
register use, occupancy falls, and memory latency stops being hidden. Giving
each work-item four consecutive elements took a probe kernel from 80 to
228 GB/s — the rate `apply_propagator` already reaches.

It fails because the optimum is per *kernel* and per *size* together. Per
kernel at fixed size the measurement does not reproduce (three trials at 1024²
agreed on one kernel of ten). Per size, timing a whole step, it reproduces
cleanly — 1 at 256², 2 at 512², 4 at 1024² and 2048² — but that answer is
measured on the split-step kernels and mis-serves the RK4 accumulate family,
which striding slows badly (`rk4_set_and_axpy` −30% at stride 4,
`rk4_acc_and_axpy` −67% at 8). End to end: 0.88x at 1024 split_step but
**1.19x slower** at 2048 split_step and 1.12x slower at 2048 RK4.

*Challenge this* with a per-kernel *and* per-size calibration table rather than
one constant — the branch has the calibration harness. It was judged not worth
the complexity for a win that only appears at one size.

**`native_exp` / `native_sin` / `native_cos` — rejected.** 2%, inside the
tool's spread. Apple's compiler already lowers `exp`/`sincos` under
`-cl-fast-relaxed-math`.

**A lossless `alpha == 0` path for CL — rejected.** Removing the exponential
entirely gains only ~1.3x on this backend, so the branch the CPU kernels carry
is not worth adding here.

**Whole-stage RK4 kernels — deployed** (2026-11-28). RTX 3050 8 GB, driver
620.70.06, pyopencl 2026.1.5. An RK4 stage was a transform pair, then
`square_mod_rk4_nl_rhs` writing the slope, then `rk4_acc_and_axpy` reading it
back to update the accumulator and form the next argument. The CUDA backend
fused the last two (`has_fused_rk4_stage`); OpenCL now has the same kernels,
`square_mod_rk4_stage` and `coupled_rk4_stage_c`, the slope finished in
registers and never written. The slope and the stage update are inline
functions (`rk4_nl_slope`, `rk4_stage_carry`, `rk4_axpy_element`) that the
per-pass kernels call too, so each sum is written once. The stage's mode is
an `Rk4StageMode` rendered as `#define RK4_*` ahead of both backends'
sources.

Per step, complex64, lossless, no potential, `step_for` step. One process,
before and after side by side, the order alternating over 8 rounds; slope
between 10 and 60 steps, median, [min, max] of the per-round gain
(a script not kept):

:::{figure} img/charts/cl-rk4-stage.svg
:alt: Bar chart of the table below: milliseconds a step before and after and the gain with its range, per solver and grid.

OpenCL on an RTX 3050, complex64, lossless, RK4, 8 alternating rounds: before hatched, after solid; the gain's error bar spans the rounds.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cl-rk4-stage -->

| solver | grid | before | after | gain [range] |
|---|---|---|---|---|
| `NLSE` | 1024² | 3.344 ms | 2.895 ms | **1.16x** [1.14, 1.16] |
| `NLSE` | 2048² | 17.20 ms | 15.42 ms | **1.12x** [1.11, 1.12] |
| `NLSE` | 4096² | 89.85 ms | 83.03 ms | **1.08x** [1.08, 1.09] |
| `CNLSE` | 1024² | 6.626 ms | 5.755 ms | **1.15x** [1.15, 1.15] |
| `CNLSE` | 2048² | 32.70 ms | 29.34 ms | **1.11x** [1.09, 1.12] |
| `CNLSE` | 4096² | 178.2 ms | 165.4 ms | **1.09x** [1.05, 1.13] |
| `CNLSE`, `omega` = 1e4 | 1024² | 20.29 ms | 5.755 ms | **3.53x** [3.52, 3.53] |
| `CNLSE`, `omega` = 1e4 | 2048² | 80.51 ms | 29.24 ms | **2.75x** [2.74, 2.77] |

</details>

Without `omega` the results are identical to the bit after 60 steps (these
runs: complex64, lossless, no potential). With it, RK4 on OpenCL took the
generic path; it is fused here for the first time, through the coupling's
slope in `coupled_rk4_stage_c`, and moves by 9e-7 of the peak.
The gain falls with the grid as the transforms, which this does not touch,
take more of the step. Not measured: complex128, other OpenCL devices.

**The propagator as two vectors — rejected** (2026-11-28). The CPU's blocked
step and CUPY's forward callback read the propagator as one factor per axis;
`apply_propagator` here reads the grid. A kernel multiplying by
`rows[iy] * columns[ix]` instead, put into the solver's Lie step (`NLSE`,
complex64, lossless, no potential, `step_for` step; one process, the two sides
alternating over 8 rounds, slope between 10 and 60 steps; medians, and the
median and [min, max] of the per-round gain; a script not kept):

:::{figure} img/charts/cl-two-vectors.svg
:alt: Bar chart of the table below: milliseconds a step with the propagator as a grid and as two vectors, and the gain with its range, per grid, on the RTX 3050 and the Apple M3 Max.

OpenCL, NLSE Lie step, complex64, 8 alternated rounds: medians, the grid hatched, then the median gain with the [min, max] of the per-round gains.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cl-two-vectors -->

| device | grid | grid | two vectors | gain [range] |
|---|---|---|---|---|
| RTX 3050 | 1024² | 0.593 ms | 0.554 ms | 1.03x [0.87, 1.08] |
| RTX 3050 | 2048² | 3.333 ms | 3.183 ms | 1.05x [0.89, 1.05] |
| RTX 3050 | 4096² | 18.67 ms | 18.09 ms | 1.03x [0.92, 1.04] |
| Apple M3 Max | 1024² | 0.757 ms | 0.884 ms | 0.85x [0.63, 0.88] |
| Apple M3 Max | 2048² | 1.561 ms | 1.551 ms | 1.02x [0.94, 1.30] |
| Apple M3 Max | 4096² | 6.691 ms | 6.449 ms | 1.03x [1.02, 1.07] |

</details>

The multiply alone is 1.47 to 1.48 times faster on the RTX 3050, and the step
does not follow: one row in six gains more than its rounds spread, by 3%, and
1024² loses on Apple. Not built. RTX 3050 8 GB, driver 620.70.06, pyopencl
2026.1.5; M3 Max, macOS 27.2.1, Apple's OpenCL 1.2, pyopencl 2026.1.2;
pyvkfft 2025.1.1 on both.

**Typed scalar arguments, and the Rabi rotation inside `coupled_nl_prop_c` —
deployed** (2026-11-29). pyopencl packs a scalar argument whose type it was
not told through a generic path at every launch: 130 to 150 µs a launch on
Apple's OpenCL and 10 to 14 µs on NVIDIA's, against about 1.3 µs once typed
(Mac). Every kernel's types are now set once, when the program is built
(`Kernel.set_scalar_arg_dtypes`). They are read from the expanded source
(`templating.kernel_arg_dtypes`), not from the driver, which reports them only
for a program built from source while pyopencl loads a cached binary on most
platforms; a count that differs from `kernel.num_args` raises. In the same
merge the coupled kernel takes the Rabi rotation as CUPY's does
(`RabiPlacement`), and `rabi_coupling_interleaved` is gone.

Whole `out_field` calls through the solver, complex64, per step from the slope
between 20 and 120 steps; `main` against `1b2f473`, each tree in a process of
its own, the order alternating over 5 rounds. Step time of the branch over
`main`'s, ratio of the medians (below 1 is faster); the outputs after 10 steps
are the same to the bit in all 60 cells:

:::{figure} img/charts/cl-typed-arguments.svg
:alt: Bar chart of the table below: the branch's step over main's, per form and grid, on the M3 Max and the RTX 3050.

OpenCL, whole out_field calls, complex64, ratio of medians over 5 rounds, below 1 faster.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cl-typed-arguments -->

| form | M3 Max 1024² | 2048² | 4096² | RTX 3050 1024² | 2048² | 4096² |
|---|---|---|---|---|---|---|
| `NLSE` Lie | 0.236 | 0.649 | 0.944 | 1.001 | 1.000 | 1.000 |
| `NLSE` Strang, `V` | 0.232 | 0.694 | 0.916 | 0.998 | 1.001 | 1.000 |
| `NLSE` RK4 | 0.227 | 0.686 | 0.900 | 1.000 | 1.000 | 1.000 |
| `NLSE` non-local | 0.626 | 0.910 | 0.999 | 0.980 | 0.996 | 0.999 |
| `NLSE` Yoshida | 0.145 | 0.548 | 0.865 | 1.000 | 1.001 | 1.000 |
| `CNLSE` Lie | 0.232 | 0.680 | 0.905 | 1.001 | 0.999 | 1.000 |
| `CNLSE` Strang | 0.141 | 0.544 | 0.821 | 1.000 | 1.000 | 1.000 |
| `CNLSE` Lie, `omega` | 0.187 | 0.580 | 0.791 | 0.878 | 0.905 | 0.934 |
| `CNLSE` Strang, `omega` | 0.109 | 0.434 | 0.676 | 0.804 | 0.841 | 0.884 |
| `CNLSE` Strang, `omega`, `V` | 0.113 | 0.450 | 0.688 | 0.811 | 0.848 | 0.893 |

</details>

The Lie step goes from 0.806 to 0.190 ms at 1024² on the M3 Max, 1.664 to
1.080 at 2048² and 6.728 to 6.349 at 4096², and stays at 0.595, 3.338 and
18.60 ms on the RTX 3050. There the card bounds the step and the typing
changes nothing: the same tree against itself reads 0.999 to 1.001 at 1024²
and 2048² (single rounds 0.9955 to 1.0117), which is where the forms without
`omega` sit, but for the non-local one at 1024² (0.980, rounds 0.978 to
0.998); with `omega`, the fused rotation saves a launch a step. On
Apple the host bounds a 1024² step, and the gain falls with the grid; the
non-local form at 4096² is a tie there ([0.945, 1.090] over its rounds).

The RTX 3050's 4096² column comes from a second run that keeps one simulation
alive at a time. With the ten forms alive together on the 8 GB card, single
rounds of the forms without `omega` read from 0.70 to 1.35, and with one
alive from 0.995 to 1.001; why is not established. The two scripts (the forms alive together, and one
at a time) and their results were not kept. Same machines and libraries as the
entry above; CI runs the typed kernels on POCL. Not measured: complex128.

**A potential's start as an int argument — deployed.** A member's block of a
batched V starts past its buffer's start, and pyopencl's `.data` refuses such a
view, so each launch copied it. Each potential now comes with `V_start`, the
index of its first element in its buffer, which every read adds. That is an int
argument in an index, which commit 41fa968 had ruled out for the launch's
offset (3x on `apply_propagator` at 1024², unbatched). For the potential it
costs nothing measurable. `square_mod_nl_prop_v` was timed with and without
the start, complex64, a real V. The batch launches once per member at its global
offset; without the start, each member reads its own buffer. Each figure is the
median, in ms per batch step, with the range over 9 interleaved runs of 50 steps:

| grid | M3 Max with | without | RTX 3050 with | without |
|---|---|---|---|---|
| 1 x 1024² | 0.0845 [0.0835-0.0854] | 0.0840 [0.0837-0.0842] | 0.1033 [0.1027-0.1039] | 0.1031 [0.1026-0.1036] |
| 2 x 2048² | 0.6054 [0.6035-0.6065] | 0.6037 [0.6005-0.6047] | 0.8113 [0.8105-0.8117] | 0.8112 [0.8105-0.8116] |

The script was not kept. A reviewer
measured 0.294 ms with and without the start for a batched `square_mod_nl_prop_v`
at 2048². The whole step, unbatched at 64², is within main's spread on both
machines (commit 02f404e).

**PoCL loses a cast of the local id across a barrier (2026-12-03).** CI's
PoCL 6.0 jobs failed now and then on `intensity_moments`: a sum about 256 times
too small. In a container on the Ryzen box, 8 fresh one-thread processes at a
time, 27 of 2400 processes were wrong, each on every launch and every group,
and all 27 held the same compiled kernel (one for complex64, one for
complex128): the compile has two outcomes. The wrong one keeps no per-item
copy of `(long)lid`, the index of `shared[k][lid]`, and after the first barrier
uses the last item's, so every item merges into slot 255 and item 0's own
partial comes out. PoCL saves across a barrier only what its uniformity
analysis calls varying
([WorkitemLoops.cc](https://github.com/pocl/pocl/blob/v6.0/lib/llvmopencl/WorkitemLoops.cc#L1342-L1348)),
and caches that verdict by the instruction's address
([VariableUniformityAnalysis.cc](https://github.com/pocl/pocl/blob/v6.0/lib/llvmopencl/VariableUniformityAnalysis.cc#L449-L450));
a stale entry at a reused address would explain the rate, which is a guess.
Loads of the local id are redone in each region and never saved
([same file](https://github.com/pocl/pocl/blob/v6.0/lib/llvmopencl/WorkitemLoops.cc#L1324-L1329)),
so the fix keeps the id in `get_local_id`'s own `size_t` in OpenCL (the `LID`
word of `MOMENTS_DIALECTS`): no cast of it exists to lose. 0 of 2400 after it.
What else crosses a barrier (`width`, the group size) is the same for every
item, so right whether saved or not.
`chi_medium`'s peak reduction has the same loop and the same change. Rejected
on the way: a tree with no barrier in a loop (10 of 5200 wrong on CI), one PoCL
thread (9 of 960), forced inlining (4 of 960). A serial merge by item 0 was
0 of 3760 but costs a GPU 255 merges against 8 levels. CUDA and Metal compile
the code they did (`LID` is `int`). The OpenCL kernel alone, old against new in
turn, complex64, one member, min of 9 rounds of 40 launches, in us per launch:

| grid | M3 Max old | new | RTX 3050 old | new |
|---|---|---|---|---|
| 1024² | 45.7 | 45.3 | 48.9 | 48.8 |
| 2048² | 127.6 | 129.6 | 170.2 | 170.2 |
| 4096² | 510.9 | 510.5 | 647.5 | 646.8 |

The medians at 2048² on the M3 Max are both 130.3. The scripts, the container file
and the compiled caches (one good, two wrong) were not kept.

### The complex64 linear step adds its change on OpenCL (2026-12-04)

**Problem.** A complex64 step multiplied the spectrum by P and took it back:
the VkFFT round trip rounds the whole field each step, a phase error that grows
with the steps (6.2e-4 rad at 256² after 10^4 steps). **Change.** complex64
steps by A + IFFT((P - 1) FFT(A)), with P - 1 built on the host (the CPU entry
above). VkFFT transforms A out of place into a field-sized buffer, the
propagator multiplies it there and the inverse runs in place; the `+ A` is
folded into the fused nonlinear kernels (the increment twins of
`square_mod_nl_prop` and `coupled_nl_prop_c`, generated from their one body by
`templating.expand_increment_blocks`), and a bare linear step adds it with
`rk4_accumulate`. The buffer is one per (shape, dtype) on `OpenCLKernels`,
allocated on a shape's first step and kept for the last `INCREMENT_BUFFERS`
(2) shapes stepped. complex128 and RK4 branch away from the new code: on PoCL
7.1 (CPU, fp64) the 24 complex128 runs (7 solvers x lie/strang/rk4, a batch of
2) hash the same on 00e8159 and patched, and the same twice on each.

**Error**, NLSE linear, 10^4 steps over one Rayleigh length, M3 Max GPU
(Apple OpenCL 1.2), max |phase error| against the closed form (plane wave on
Fourier bin 5):

| grid | main 6602876 | 00e8159 | patched |
|---|---|---|---|
| 128² | 7.791e-4 | 7.791e-4 | 1.899e-6 |
| 250² | 1.179e-3 | 1.179e-3 | 2.097e-6 |
| 256² | 6.190e-4 | 6.190e-4 | 2.283e-6 |

Gaussian at 256²: 1.759e-3 -> 1.134e-5 rad. 250² has a 1/N that float32 does
not hold exactly (the `_propagator_fft` twin multiplies P - 1 by it): no harm.

**Cost**, M3 Max GPU, ms a step (min / median of 7 interleaved rounds, the
slope between 20 and 220 steps), n2 != 0; the buffer holds one field more
(32 MiB at 2048², 256 MiB at 2048² x8):

| case | main | patched |
|---|---|---|
| 256² lie | 0.057 / 0.066 | 0.060 / 0.066 |
| 256² lie x8 | 0.203 / 0.223 | 0.216 / 0.222 |
| 256² strang | 0.046 / 0.063 | 0.043 / 0.061 |
| 256² strang x8 | 0.213 / 0.222 | 0.217 / 0.228 |
| 1024² lie | 0.183 / 0.190 | 0.186 / 0.210 |
| 1024² lie x8 | 2.758 / 2.771 | 3.154 / 3.170 |
| 1024² strang | 0.169 / 0.185 | 0.197 / 0.213 |
| 1024² strang x8 | 2.757 / 2.786 | 3.153 / 3.173 |
| 2048² lie | 0.987 / 0.997 | 1.212 / 1.239 |
| 2048² lie x8 | 12.716 / 12.765 | 13.493 / 13.551 |
| 2048² strang | 1.003 / 1.017 | 1.203 / 1.232 |
| 2048² strang x8 | 12.755 / 12.807 | 13.558 / 13.612 |
| CNLSE 1024² lie | 0.361 / 0.370 | 0.426 / 0.452 |

00e8159 (the CPU change, host-built P - 1) times as main.

**Where the cost goes**, per kernel at 2048², `benchmarks/profile_kernels.py`
(OpenCL events, min of 15): `split_step_fused` 1.29 -> 1.60 ms, of which the
out-of-place forward transform is 0.15 (`fft_oop_roundtrip` 1.02 against
`fft_roundtrip` 0.90) and reading the buffer in the nonlinear kernel 0.10
(the `increment_nl_prop` case 0.42 against `square_mod_nl_prop` 0.32);
`split_step_coupled_fused` 3.05 -> 3.43; `linear_step` 1.09 ->
`linear_increment_step` 1.50. Rejected: copy then in-place transforms (copy
0.43 + round trip 0.90 = 1.33 ms against 1.02), and a separate add after the
linear step (1.50 + 0.32 = 1.82 ms against 1.60 fused).

Commands, `MAIN`, `BASE` and `WORK` checkouts at 6602876, 00e8159 and the
patched tree, each with its native libraries built into `NLSE/_lib`:

```bash
python benchmarks/c64_increment.py error --backend CL --n 256 \
  --tree main=$MAIN --tree 00e8159=$BASE --tree patched=$WORK   # then --n 128, 250
python benchmarks/c64_increment.py cost --backend CL --rounds 7 --steps 20 220 \
  --sizes 2048 --splitting lie --solver NLSE --batches 1 8 \
  --tree main=$MAIN --tree 00e8159=$BASE --tree patched=$WORK   # each case of the table
python benchmarks/profile_kernels.py --sizes 2048 --backends CL   # in each tree, twice
```

The complex128 hashes came from a script not kept, which printed a SHA-256 of
each solver's complex128 OpenCL output (Lie, Strang, RK4), run twice on each
tree on PoCL.

### Fused-axis passes on OpenCL (2026-12-22)

**A complex64 step takes the CUDA backend's fused-axis passes on an OpenCL
GPU — deployed** (2026-12-22). OpenCL stepped a grid with VkFFT's transforms
and two kernels between them, 112 bytes a point; CUPY's passes move 40
([Performance](performance.md#what-a-step-moves)). `fused_axis.cu` is now
`kernels/shared_source/fused_axis.h`, which `templating.fused_axis_source`
turns into CUDA C or OpenCL C, and `backends/fused_axis.py` steps both. The
passes take what they took on CUDA: complex64, axes of 256 to 4096 points that
are powers of two, one or two of them, Lie, Strang and Yoshida, batches, a real
potential, a medium per member or on a grid. RK4, complex128, the
coupled solvers and 3D keep VkFFT.

`benchmarks/profile_backends.py`'s case is lossless; this one is the lossy,
saturable step (alpha 20 /m, Isat 1e5 W/m²), base (6680d443) and patch
alternating as processes, ms a step, median of 5 rounds [min-max], 1500, 400
and 250 steps a run, RTX 3050 and Ryzen 3 4100, driver 620.70.10, load 1 to 3:

| grid | CL before | CL after | gain | CUPY before | CUPY after |
|---|---|---|---|---|---|
| 1024² | 0.633 [0.633-0.634] | 0.258 [0.258-0.258] | 2.45x | 0.262 [0.262-0.262] | 0.259 [0.259-0.260] |
| 2048² | 3.507 [3.454-3.508] | 1.052 [1.046-1.054] | 3.33x | 1.163 [1.148-1.167] | 1.152 [1.151-1.157] |
| 4096² | 19.37 [19.14-19.56] | 5.69 [5.49-5.72] | 3.40x | 5.656 [5.612-5.685] | 5.591 [5.562-5.615] |

The other cases, with the passes off and on in one process, ms a step, median
of 5 interleaved rounds, load 1 to 3 on the RTX 3050 and 2 to 19 on the M3 Max:

| case | RTX 3050 VkFFT | passes | gain | M3 Max VkFFT | passes | gain |
|---|---|---|---|---|---|---|
| 1024² | 0.633 | 0.258 | 2.45x | 0.213 | 0.141 | 1.51x |
| 2048² | 3.507 | 1.052 | 3.33x | 1.290 | 0.593 | 2.17x |
| 4096² | 19.37 | 5.69 | 3.40x | 6.582 | 2.832 | 2.32x |
| 256² | 0.0659 | 0.0249 | 2.64x | 0.0392 | 0.0261 | 1.50x |
| 512² | 0.141 | 0.0665 | 2.12x | 0.0589 | 0.0491 | 1.20x |
| 512 x 2048 | 0.610 | 0.241 | 2.53x | 0.174 | 0.133 | 1.31x |
| 1024², V | 0.653 | 0.268 | 2.44x | 0.220 | 0.151 | 1.46x |
| 1024², Strang | 0.633 | 0.259 | 2.45x | 0.213 | 0.141 | 1.50x |
| 1024², Yoshida | 2.147 | 0.778 | 2.76x | 0.756 | 0.415 | 1.82x |
| 1024², 4 fields | 2.522 | 0.986 | 2.56x | 1.319 | 0.480 | 2.74x |
| 512², 8 fields | 1.173 | 0.436 | 2.69x | 0.491 | 0.199 | 2.47x |
| 256², 32 fields | 1.509 | 0.411 | 3.67x | 0.924 | 0.180 | 5.14x |
| line of 1024 | 0.0551 | 0.0144 | 3.82x | 0.0254 | 0.0162 | 1.56x |
| line of 4096 | 0.0571 | 0.0144 | 3.96x | 0.0303 | 0.0311 | 0.97x, VkFFT kept |
| 64 lines of 4096 | 2.77 | 0.0450 | 62x | 1.162 | 0.0333 | 35x |
| 512 lines of 1024 | 21.06 | 0.0528 | 399x | 8.960 | 0.0363 | 247x |

(The first three RTX 3050 rows are the table above's.) The last two gains are not the
transforms': VkFFT's path launches its kernels once per member where a grid is shared by
the batch (`_member_launches`), 41 us a line on the RTX 3050, and the passes take the
batch in one launch. What stayed on VkFFT kept that cost until members that share their
numbers and grids took one launch (2026-12-22).

**Error**, relative L2 against the complex128 CPU field after 200 steps of the
same 16 cases: the passes are at 0.85 to 1.01 times VkFFT's on the RTX 3050
(7.1e-7 to 1.4e-6 against 8.0e-7 to 1.7e-6), and at 0.84 to 1.05 on the M3
Max, the most on lines of 4096 (8.4e-7 against 8.0e-7). That one is scatter:
over 36 more lines (four waists, three amplitudes, 50, 200 and 800 steps) the
ratio runs from 0.95 to 1.09 with a median of 0.99. CUPY's error with the
shared source is the old source's to 1e-9 at the three grids.

**The shapes are measured.** A pass is built with the points a work-item
holds, the columns a group takes, whether the real and imaginary parts cross
local memory together or in turn, and a padding of the local array
(`kernels/fused_axis.PassShape`). Local memory (49152 B on the RTX 3050, 32768
on the M3 Max) and the device's group size (1024, 256 work-items) rule shapes
out; `backends/cl_tuning.py` races the rest, then the winners against VkFFT's
step, once per device, driver, field shape and potential, and keeps the choice
in `cl_tuning.json`. Chosen, as (points an item, columns, planes, padding
shift):

| length | RTX 3050 line | column | M3 Max line | column |
|---|---|---|---|---|
| 1024 | 8, 1, 1, 4 | 16, 4, 2, 4 | 4, 1, 2, 0 | 8, 2, 2, 0 |
| 2048 | 8, 1, 2, 4 | 16, 4, 1, 4 | 8, 1, 2, 0 | 16, 2, 2, 0 |
| 4096 | 8, 1, 2, 4 | 16, 2, 1, 4 | 16, 1, 1, 0 | 16, 1, 2, 0 |

Tuning a grid takes 9 to 20 s on the RTX 3050 with the driver's build cache
empty, 0.1 to 1.5 s once it holds the kernels, and 1 to 7 s on the M3 Max.
These, and every table here, predate the last race's longer timings (below),
which add up to about 0.4 s.

**Rejected:**

- Refusing a group larger than `CL_KERNEL_WORK_GROUP_SIZE`. NVIDIA's driver
  answers 256 for every one of these kernels and runs groups of 512 and 1024
  correctly under `reqd_work_group_size`; kept to 256, the 4096² passes take
  7.30 ms against 5.52. A driver that cannot run a size must refuse the launch
  ([clEnqueueNDRangeKernel](https://registry.khronos.org/OpenCL/sdk/3.0/docs/man/html/clEnqueueNDRangeKernel.html)),
  as Apple's does (`INVALID_WORK_ITEM_SIZE`), and the tuner drops the shape.
- Serving the passes on any win of a 20-launch race. On the M3 Max a line of
  4096 takes 27.9 us a step in the passes and 27.2 on VkFFT over 3000 steps,
  but 44.8 and 46.8 over 20, the GPU's clock still rising: the tuner kept the
  passes, 3% slower. The last race's timings now last 0.1 s and the passes must
  take under 95% of VkFFT's time, so what gains less stays on VkFFT.
- Racing the planes before the padding: the tuner then kept the slower planes at
  2048 and 4096. Slots, planes and padding are raced together.
- Other shapes on the RTX 3050, a column pass of 2048 in us, best 520: 8 points
  an item 690, 4 points 895, 16 points in tiles of two 583. A line pass of
  4096, best 2420: planes together at 16 points 3312, no padding 2739.
- `-cl-nv-maxrregcount=80`: 520 us against 522.
- The column index in 64 bits: CUDA's column pass at 1024² took 105 us against
  100 with the old source, and 99 in 32 bits.
- A bound of one launch in flight on CUDA's line pass: 626 us against 554 at
  2048², 3283 against 2648 at 4096².
- CPU devices: PoCL's barriers are not trusted here (above, 2026-12-03).

The scripts were not kept.

### Short lines cost 1-2 µs more on the host (2026-12-22)

Lines on OpenCL against 6.0.1, `complex64`, no callbacks, µs a step, medians of five
interleaved rounds of one process a tree, each the median of seven slopes, M3 Max:

| run | splitting | 6.0.1 | now |
|---|---|---|---|
| `NLSE_1d`, 8192 | Lie / Strang | 35.0 / 35.2 | 36.5 / 36.8 |
| `NLSE_1d`, 16384 | Lie / Strang | 36.0 / 36.1 | 36.4 / 38.0 |
| `NLSE_1d`, 32768 | Lie / Strang | 40.5 / 40.7 | 42.5 / 42.2 |
| `CNLSE_1d`, 16384 | Lie / Strang | 45.3 / 53.9 | 49.6 / 48.9 |

Four times the points add 6 µs: these steps wait on Python, not on the GPU. cProfile
names what a step now does more: `LockedKernel` around each launch, which lets two threads
share a kernel, and for a pair `rabi_rotation_terms`, which keeps the rotation's precision
at `complex64`. Both are there for correct results, and both stay. Taking the terms with
`math.sin` where the angle is one float gives the same bits in 0.10 µs against 0.89: not
taken, 0.8 µs of a 49 µs step and nothing on a plane.

The 1.7-3.3 % that `NLSE_1d` at 2^20 on the CPU had read slower than 6.0.1 did not repeat:
4,086 → 4,051 µs (Lie) and 4,069 → 3,988 (Strang) in the same rounds.

## MLX (Metal)

**A coupled batch with one potential per pair on the Metal step — deployed**
(2026-12-03). `_batch_shape` refused a potential with batch axes on a coupled
segment, and one over part of a single-field batch (V of `(2, 1, N, N)` on a
`(2, 3)` batch): both stepped on MLX. The library already reads one potential
grid a member, a pair's two side by side (`pair_v_stride` in
`native/metal/step.cpp`), so `_fill_potential` now broadcasts the potential
over the batch into that buffer; no native change. Measured with
a timing script not kept (a shell script ran each round): main (`b23c3c8`) and the patched tree (`fc2ef94`) in
separate processes, a
round each, the first side swapped every round, 4 rounds of 3 samples, each
sample the slope between `out_field` runs of 10 and 60 steps, complex64,
`CNLSE` with `k2` at 795 nm so that the components' potentials differ, the
same `metal_tuning.json` for both; M3 Max, one-minute load 1.0-17.9 from other
sessions' jobs. ms a step, median (range) of 12:

:::{figure} img/charts/mlx-coupled-batch.svg
:alt: Bar chart of the table below: milliseconds a step on main and patched, with their ranges, per run and splitting, at 1024² and 2048².

CNLSE on the Metal step, complex64, M3 Max, median and range of 12 samples: main (b23c3c8) hatched, patched (fc2ef94) solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: mlx-coupled-batch -->

| grid | run | splitting | main | patched | |
|---|---|---|---|---|---|
| 1024² | 8 pairs, V per pair | Lie | 10.04 (9.92-10.08) | 4.50 (4.40-4.75) | 2.23x |
| 1024² | 8 pairs, V per pair | Strang | 14.75 (14.55-14.87) | 4.59 (4.56-4.75) | 3.21x |
| 1024² | 8 pairs, V shared | Lie | 4.30 (4.27-4.36) | 4.31 (4.26-4.49) | 1.00x |
| 1024² | 8 pairs, V shared | Strang | 4.34 (4.31-4.38) | 4.36 (4.33-4.54) | 1.00x |
| 1024² | a pair | Lie | 0.333 (0.305-0.363) | 0.334 (0.228-0.355) | 1.00x |
| 1024² | a pair | Strang | 0.346 (0.327-0.366) | 0.343 (0.333-0.367) | 1.01x |
| 1024² | 8 fields, V per member | Lie | 1.88 (1.82-1.94) | 1.90 (1.81-2.00) | 0.99x |
| 1024² | 8 fields, V per member | Strang | 1.90 (1.85-1.94) | 1.93 (1.87-1.99) | 0.98x |
| 1024² | a field | Lie | 0.127 (0.079-0.138) | 0.125 (0.099-0.133) | 1.02x |
| 1024² | a field | Strang | 0.130 (0.119-0.142) | 0.128 (0.123-0.135) | 1.02x |
| 2048² | 8 pairs, V per pair | Lie | 41.01 (40.52-41.48) | 19.15 (18.88-20.21) | 2.14x |
| 2048² | 8 pairs, V per pair | Strang | 59.74 (59.48-60.32) | 20.36 (19.92-21.56) | 2.93x |
| 2048² | 8 pairs, V shared | Lie | 18.53 (18.36-18.96) | 18.66 (18.41-19.56) | 0.99x |
| 2048² | 8 pairs, V shared | Strang | 19.04 (18.50-19.67) | 19.39 (18.96-20.22) | 0.98x |
| 2048² | a pair | Lie | 2.16 (2.06-2.19) | 2.17 (2.05-2.27) | 1.00x |
| 2048² | a pair | Strang | 2.22 (2.19-2.25) | 2.19 (2.14-2.24) | 1.01x |
| 2048² | 8 fields, V per member | Lie | 9.46 (9.25-9.54) | 9.43 (9.29-9.72) | 1.00x |
| 2048² | 8 fields, V per member | Strang | 9.56 (9.51-9.66) | 9.51 (9.39-9.68) | 1.01x |
| 2048² | a field | Lie | 0.551 (0.458-0.577) | 0.540 (0.465-0.557) | 1.02x |
| 2048² | a field | Strang | 0.567 (0.534-0.585) | 0.544 (0.539-0.578) | 1.04x |

</details>

Every row but the first two of each grid runs the same code on both sides, and
each of their medians is inside the other side's range, but one patched
median just below main's (9.509 for 9.512-9.663, 2048² Strang). Memory, a 10-step
Lie run a process (the same script's memory mode, not kept): MLX's
`get_peak_memory` above the field, and the native contexts' `context_bytes`,
MiB:

| grid | run | main: MLX peak / context | patched: MLX peak / context |
|---|---|---|---|
| 1024² | 8 pairs, V per pair | 4896 / 0 | 736 / 256 |
| 1024² | 8 pairs, V shared | 708 / 144 | 708 / 144 |
| 2048² | 8 pairs, V per pair | 10112 / 0 | 2944 / 1024 |
| 2048² | 8 pairs, V shared | 3056 / 576 | 2832 / 576 |

MLX's active memory after the run is the same on both sides (352 and 1408
MiB). The context holds one potential grid a member instead of a pair's two,
14 N² x 8 bytes more (112 MiB at 1024², 448 at 2048²): the buffer is sized
for a complex potential, so a real one uses half of it. The patched run's
peak, both counted, is 992 MiB for main's 4896 at 1024² and 3968 for 10112 at
2048². The native result is 8.5e-6 from MLX's split and 1.9e-7 from MLX's
RK4 (`test_a_coupled_batch_is_as_close_to_cpu_as_mlx`).

*The tuner's batch* (item 69). `metal_tuning.py` times each `coalescedMemory`
on one field (`_time_candidate`, batch 1), which convolves where it can;
batches step separably. A script not kept (on `b23c3c8`) times
each candidate as
`_time_candidate` does but at batches 1, 8 and 16, 40 steps after 2, the
candidates interleaved, median of 7, ms a step a member:

:::{figure} img/charts/mlx-tuner-batch.svg
:alt: Bar chart of the table below: milliseconds a step a member by coalescedMemory setting, per grid and batch.

M3 Max, 40 steps after 2, median of 7, ms a step a member, by coalescedMemory.
:::

<details>
<summary>The numbers</summary>

<!-- chart: mlx-tuner-batch -->

| grid | batch | 8 B | 16 B | 32 B | 64 B |
|---|---|---|---|---|---|
| 1024² | 1 | 0.135 | 0.135 | **0.129** | 0.157 |
| 1024² | 8 | 0.214 | 0.212 | **0.210** | 0.296 |
| 1024² | 16 | 0.272 | 0.272 | **0.270** | 0.354 |
| 2048² | 1 | 0.645 | **0.525** | 0.826 | 0.837 |
| 2048² | 8 | 1.258 | **1.141** | 1.482 | 1.481 |
| 2048² | 16 | 1.264 | **1.141** | 1.510 | 1.501 |
| 4096² | 1 | **3.952** | 5.773 | 5.772 | 5.761 |
| 4096² | 8 | **5.283** | 6.122 | 6.107 | 6.077 |

</details>

The setting picked at batch 1 is the fastest at every batch measured,
and the reverse holds, so the tuning stays keyed on the grid alone. Unchanged.
At 1024² the 8, 16 and 32 B settings are within 2% of each other once
batched.

*Left, closed on 2026-12-09* (`bd1c833d`, `2d6c7076`, `b1b9334a`). A run now binds
the grids it reads per point straight from MLX's arrays: `_nlse_mlx.run` takes
them as maps (`NLSE_METAL_MAP_POTENTIAL`, `_POTENTIAL2`, `_DRIVE`; metal ABI 18,
then 19), each one grid that every member reads, or one per member (per pair when
coupled), and `nlse_metal_prepare` refuses a map the run does not read, one it
reads that is missing, and one of any other size. The context no longer copies
the potential (`_fill_potential`, `nlse_metal_potential` and its buffer are gone)
and a real potential is bound as float32, not in a complex-sized buffer. A
coupled pair's two potentials are bound separately, so either one can be shared
while the other is per member. The drive's buffer has left the context too. The
native step now adds a drive on every coupled split-step run, local or not, with
each profile either shared or one per pair (`_native_drive_ok`, `_drive_map`).
On a non-local run `encode_nonlinear` passes each application its own bit of the
drive. A drive always follows an `after[]` application and never one that
rotates first, so the rotation pass never adds it. Refused, by design: a drive
with RK4 cannot be reached, because only DDGPE builds a `Drive`
(`DDGPE._segment_drive`) and DDGPE has no `method`. `nlse_metal_prepare` still
says "a drive takes a coupled split run" and `_native_drive_ok` still sends such
a segment to MLX. The same holds for an uncoupled drive. A map that is a view at
an offset into its buffer raises in `eval_gpu`, after the launch has returned,
and no test reaches that branch. The backend hands none over: a potential map is
the product `V * k_half`, a new array, and `_drive_map` builds the drive's from
numpy. Still open: an alpha, n2 or Isat that varies over the grid steps on MLX
([`_member_values`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/backends/mlx_backend.py#L707-L734)).
That work is a change of its own, whose grids join as further `NLSE_METAL_MAP_*`
kinds.

<details>
<summary>The cases this changes, before (dc0ee607) and after (b1b9334a): M3 Max, MLX, 4 members, complex64, 50 steps, ms/step, best of 2 runs of 3 rounds, the two trees alternated</summary>

`uv run python benchmarks/coupled_batch.py --backend MLX --n 512 1024 --cases ss ss-v dd dd-pump dd-nonlocal`

| n | case | batched before | batched after | loop before | loop after |
|---|---|---|---|---|---|
| 512 | ss | 0.501 | 0.508 | 0.619 | 0.625 |
| 512 | ss-v | 0.546 | 0.552 | 0.722 | 0.694 |
| 512 | dd | 0.934 | 0.980 | 1.219 | 1.262 |
| 512 | dd-pump | 3.626 | 1.011 | 1.249 | 1.218 |
| 512 | dd-nonlocal | 5.749 | 1.499 | 5.402 | 1.933 |
| 1024 | ss | 8.018 | 7.953 | 6.508 | 6.147 |
| 1024 | ss-v | 8.635 | 8.467 | 7.165 | 6.653 |
| 1024 | dd | 13.789 | 13.693 | 11.157 | 10.685 |
| 1024 | dd-pump | 43.843 | 14.218 | 10.942 | 10.693 |
| 1024 | dd-nonlocal | 67.529 | 21.525 | 60.760 | 17.200 |

The `dd` rows are not ms per solver step: the benchmark asked for 1e-3 ps, which the
solver lowered to its limit (1.58e-4 ps at 1024², 6.3 steps for one), in both trees
alike. It asks for 2e-5 ps since 2026-12-23.

The same command with `--memory`, one run a tree (MiB; contexts 0.0: the run was MLX's, with no context)

| n | case | contexts before | contexts after | peak before | peak after |
|---|---|---|---|---|---|
| 512 | ss-v | 48.0 | 32.0 | 112 | 112 |
| 512 | dd | 36.0 | 32.0 | 318 | 318 |
| 512 | dd-pump | 0.0 | 32.0 | 3996 | 320 |
| 512 | dd-nonlocal | 0.0 | 40.5 | 4172 | 454 |
| 1024 | ss-v | 192.0 | 128.0 | 1168 | 1168 |
| 1024 | dd | 144.0 | 128.0 | 1272 | 1272 |
| 1024 | dd-pump | 0.0 | 128.0 | 3936 | 1280 |
| 1024 | dd-nonlocal | 0.0 | 162.1 | 4400 | 1816 |

</details>

Batched, the drive per pair (dd-pump) now steps natively: 3.63 to 1.01 ms/step
at 512² and 43.8 to 14.2 at 1024² (x3.6 and x3.1); the non-local driven run
(dd-nonlocal) goes from 5.75 to 1.50 and from 67.5 to 21.5 (x3.8 and x3.1), and
its loop from 5.40 to 1.93 and from 60.8 to 17.2 (x2.8 and x3.5). Their peak
memory falls from about 4 GiB to 320 and 454 MiB at 512², 1280 and 1816 MiB at
1024². ss, ss-v and dd move by at most 7 % (ss-v's loop at 1024², faster; dd
batched at 512² is 5 % slower in both runs), below what two alternated runs
resolve. The contexts give back the copies: ss-v 16 MiB at 512² and 64 MiB at 1024² (4
members x 2 x n² x 8 B), dd 4 and 16 MiB (2 x n² x 8 B).

**A lone plane's linear sub-steps as one VkFFT convolution — deployed**
(2026-12-03, `3c2a8fc`, `8566e70`, `b998b52`, `5fc4dbd`). An unbatched 2D split run on the
separable propagator (`NLSE` and `GPE`; Lie, Strang with its merged halves,
Yoshida; local or non-local) takes each linear sub-step as VkFFT's convolution:
forward along x, then along y the forward transform, the product with the
propagator and the inverse fused in one kernel, then the inverse along x. A
sub-step moves 72 bytes a point against the separable step's 96 (nonlinear pass
16, the x transforms 16 each, the fused y pass 16 plus its 8-byte kernel read).
Batches, `CNLSE`, lines, volumes, RK4 and grids VkFFT cannot convolve (below)
keep the separable step, and so does a run whose propagator the host cannot vouch for
(below). A script not kept timed it (one process, main's library and the patched
one alternated each round, per-step slope between two run lengths, median of 5,
M3 Max, MLX and VkFFT as vendored at `b998b52`), load
1.0-1.8 with no process above a quarter of a core; the batch and coupled rows
from 11 rounds, 5 not resolving them:

| row | main ms/step | patched ms/step | patched / main |
|---|---|---|---|
| 1024² Lie / Strang / Yoshida | 0.125 / 0.127 / 0.366 | 0.110 / 0.115 / 0.317 | 0.884 / 0.902 / 0.867 |
| 2048² Lie / Strang / Yoshida | 0.596 / 0.602 / 1.762 | 0.506 / 0.517 / 1.494 | 0.848 / 0.858 / 0.848 |
| 4096² Lie / Strang / Yoshida | 5.204 / 5.208 / 15.626 | 3.935 / 3.948 / 11.742 | 0.756 / 0.758 / 0.751 |
| one-step runs, one propagator, 1024² / 2048² / 4096² | 0.145 / 0.671 / 5.220 | 0.136 / 0.527 / 3.956 | 0.938 / 0.786 / 0.758 |
| one-step runs, two propagators alternating (separable, 96 B a point) | 0.145 / 0.673 / 5.219 | 0.145 / 0.674 / 5.221 | 0.998 / 1.002 / 1.000 |
| 1024², batch of 2, Lie (not moved) | 0.253 | 0.254 | 1.002 |
| 1024², `CNLSE` pair, Lie (not moved) | 0.274 | 0.273 | 0.997 |

At 4096² both sides move 305-309 GB/s, 86-87% of the 356 GB/s the card
streams (`benchmarks/roofline.py`): the gain there is the 24 bytes a point no
longer moved. At 1024² and 2048² the same count reads 164-232% of that
figure on both sides: the stream does not bind there, and the count is not
what a step moves through memory.

Through the solver, `out_field` with a callback, one tree a process
(the same script, the trees alternated, 3 rounds, 2 at 4096², each
the median of 3 runs),
ms per step:

| row | main | patched |
|---|---|---|
| 1024² / 2048² / 4096² Lie, no-op callback | 0.169 / 0.617 / 5.24 | 0.155 / 0.521 / 3.96 |
| 1024² / 2048² / 4096² Strang, no-op callback | 0.183 / 0.683 / 5.98 | 0.166 / 0.590 / 4.70 |
| 1024² / 2048² / 4096² Lie, step changed every call | 0.173 / 0.622 / 5.24 | 0.173 / 0.622 / 5.24 |

The two step the same field to 0.98e-6-3.8e-6 of its peak (the same script,
50 steps at 1024², 10 at 4096²); against a float64 NumPy split step the
patched error is 0.98-1.05 times main's. A batch of two, a coupled pair and
one-step runs alternating two propagators are bitwise main's.

*The 1/ny trap.* VkFFT's fused inverse always divides by the size of the last
axis, y, whatever `normalize` says (`vkFFT_RadixShuffle.h`, `convolutionStep`),
so the kernel is ny rows[y] columns[x]. The prototype scaled by nx, right only
on its square grids; a 32 x 64 round trip in the tests catches it (a factor 2
a step).

*How the kernel is known valid.* Each sub-step keeps its propagator as a full
complex64 grid. The run's rows and columns are MLX arrays bound per run, may not
exist yet when the run is encoded, and the allocator reuses buffers, so neither
their content nor their pointer can say on the host whether the grid is current.
The host's promise does: each entry of `MetalStepper`'s run cache gets a serial
(`metal_step.new_serial`, one count a process, never reused; an entry made again
after a drop gets a new one), whose bindings never change, passed in
`nlse_metal_run_params.serial` (ABI 14). At encode, which is GPU order on the
one stream, the context compares it with the serial its grids were filled from:
equal, the run convolves with no extra dispatch; different, a run of more than
one step, or one repeating the previous run's serial, fills the grids (one
`propagator_outer` dispatch a sub-step) and convolves; any other run takes the
separable step and fills nothing. Serial 0 (a raw native run
without one) is no promise: separable. So a callback on one propagator pays one
separable run, then convolves (calls-same); a callback alternating propagators,
or changing the step every call, steps as main does (calls-alt, wobble). Tests
fail a kernel held across serials, a fill made once, and serial 0 convolving; a
policy that never fills shows only in the bitwise and timing rows.

*Rejected: a GPU watch.* The first version decided on the GPU: one threadgroup
a run compared the bound rows and columns bitwise with those the grid came from
and wrote `propagator_outer`'s indirect dispatch count, 0 where nothing changed.
Its fixed cost and its refill on every alternation lost to main where the
propagator changes each run: calls-same 1.010 / 0.852 / 0.763 and calls-alt
1.179 / 1.024 / 0.837 of main at 1024² / 2048² / 4096², and the solver's
wobble row 0.185-0.188 against main's 0.161-0.169 ms at 1024², 0.63-0.65
against 0.61-0.62 at 2048². The serial costs nothing on the GPU and cannot be
fooled by a reused buffer.

*Memory.* A kernel a sub-step, n² x 8 bytes, made at its first fill: 8.4 MB at
1024² Lie, 134 MB at 4096², 403 MB for Yoshida at 4096²
(`nlse_metal_context_bytes`, measured by `check`), freed with the context. Runs
that never fill (alternating one-step runs) allocate none.

*Grids VkFFT cannot convolve* keep the separable step, marked once a context.
A length with a prime factor above 13 is refused before anything is compiled
(`VKFFT_RADICES`): VkFFT's Rader and Bluestein paths either fail to compile
the convolution (34 x 34, error 4031) or, for a ny that is a Rader prime or
twice one (47, 59, 83, 94), compile it and return garbage (relative error 12
to 250 against numpy), which the first version ran. So is an axis VkFFT
splits into several uploads, which depends on `coalescedMemory`.

So is a y length that is not a power of two. On its own radices VkFFT 1.3.4
still generates, for some lengths of the fused axis, a convolution shader
with unclosed braces (`error: expected '}'`, the guards
`if (thread_position_in_threadgroup.y < 1) {` and `if (tempInt2 < ny) {`):
the context falls back, correct, but VkFFT prints the compiler's errors, 40
lines of them, on stdout. Which lengths is not a rule on the factors and moves
with `coalescedMemory` (scripts not kept, ny against nx = 64, each
checked against numpy, worst error 9.6e-7):

| ny | setting | lengths | fail to compile |
|---|---|---|---|
| 2-520, a factor 7, 11 or 13 | VkFFT's own | 102 | 39 (21, 22, 26, 33, 39, 44, 52, ...) |
| 2-4096, factors 2, 3, 5 | 8 B | 136 | 2 (3125, 4050) |
| | 16 B | 136 | 2 |
| | 32 B | 136 | 5 (486, 625, 729, ...) |
| | 64 B | 136 | 0 |
| 2-4096, powers of two | 8, 16, 32, 64 B | 12 | 0 |

Along x no length failed: 172 products of the radices up to 520 at VkFFT's
own setting, 320 from 521 to 4096 at 8 B. Before this rule 63 of the 102
lengths with a 7, 11 or 13 and all but those few on 2, 3, 5 convolved, and
correctly (a review's sweep of 145 grids): they are back on the separable
step, as on main, until VkFFT's generator is fixed or its failures can be
told ahead.

*The setting.* `metal_tuning.py` measures `coalescedMemory` on the lone plane's
run, so on the convolution where the setting allows one (cache version 4).
One setting serves all three shapes of run (a script not kept,
20 steps after 2, ms a step):

:::{figure} img/charts/mlx-setting.svg
:alt: Bar chart of the table below: milliseconds a step by coalescedMemory setting and with VkFFT's own, per grid and shape of run.

M3 Max, 20 steps after 2, ms a step, by coalescedMemory; the table marks the settings where VkFFT splits the y axis.
:::

<details>
<summary>The numbers</summary>

<!-- chart: mlx-setting -->

| grid | 8 B | 16 B | 32 B | 64 B | VkFFT's own |
|---|---|---|---|---|---|
| 1024² separable | 0.169 | 0.168 | **0.141** | 0.163 | 0.160 |
| 1024² lone plane | 0.133 | 0.138 | **0.128** | 0.158 (split) | 0.155 (split) |
| 1024² batch of 2 | 0.315 | 0.319 | **0.278** | 0.315 | 0.316 |
| 2048² separable | 0.832 | **0.615** | 0.785 | 0.799 | 0.796 |
| 2048² lone plane | 0.649 | **0.511** | 0.819 (split) | 0.789 (split) | 0.799 (split) |
| 2048² batch of 2 | 2.096 | **1.779** | 2.367 | 2.389 | 2.386 |
| 4096² separable | **5.206** | 5.745 | 5.764 | 5.749 | 5.798 |
| 4096² lone plane | **3.939** | 5.751 (split) | 5.742 (split) | 5.754 (split) | 5.767 (split) |
| 4096² batch of 2 | **10.419** | 11.730 | 11.758 | 11.762 | 11.754 |

</details>

"split": VkFFT splits the y axis at that setting and the plane steps
separably. The fastest setting of the separable step is the one that
convolves, at each grid, so the tuning stays keyed on the grid alone.

*Left.* Batches: VkFFT selects its kernel per launch, so M members need M kernel
copies (M n² x 8 bytes) or M launches offset into the field, neither tried.
`CNLSE` could go from 208 to 160 bytes a pair-point with a kernel a component,
not done: two kernels and a convolution per component. Lines of 2^20 split
their axis into several uploads, where VkFFT's convolution does not apply.
Whether an alternating one-step run should refill is a per-grid question the
watch's numbers answer both ways (1.179 at 1024², 0.837 at 4096²): a measured
threshold, as the tuner keeps for tiles, is not done; the rule above never
refills on alternation.

*Not confirmed: the fixed cost of a run* (candidate 2). An empty run costs
0.026 ms on the GPU, but a chain of one-step runs overlaps it: one-step runs,
lazy, minus a whole run's step read 0.005 ms at 1024² and nothing above
(a profile not kept), under the 10% of a step it needed. Dropping MLX's
barriers in `native/mlx/nlse_mlx.cpp` risks VkFFT's ordering for that.

Challenge this: the kernel is only as valid as the promise. A path that
rebinds a cache entry's arrays, or a native caller reusing a serial across
propagators, convolves with a stale kernel and nothing on the GPU notices. A
4096² Yoshida run of several steps still pays 403 MB with no way out.

**Coupled runs on the Metal step — deployed** (2026-12-01). `CNLSE` and
`CNLSE_1d` segments run natively (ABI 9), each pair of components as two
members (2q, 2q + 1) of one context. A nonlinear length is one
`coupled_step` kernel: both components' phase through the shared saturation
1/(1 + I1/Isat1 + I2/Isat2) and the cross terms, the loss frozen, then the
Rabi rotation by omega/2 times the length, first for a before or open length
and last for an after or close one; a non-local length that rotates first is
rotated, smoothed, then interacted. The linear step is
`propagator_grid_pair_mul`, each component on its own grid propagator. An RK4
stage is `rk4_stage_coupled`, the single-field slope plus -i omega/2 times
the other component, on C2's three buffers. Whole `out_field` calls, the arms
alternating in one process, MLX / native, median of 5, ms per step (per
pair-step for a batch; outputs not kept), load 1.0-6.2:

| form | 10 steps | 50 steps |
|---|---|---|
| 1024², Lie / Strang / Yoshida / RK4 | 1.60 / 2.18 / 3.39 / 2.10x | 2.71 / 4.25 / 5.65 / 2.85x |
| 1024², complex V, Lie | 1.41x | 2.28x |
| 1024², non-local, Lie / Strang / RK4 | 1.94 / 2.36 / 2.38x | 3.34 / 3.92 / 3.17x |
| 2048², Lie / Strang / Yoshida / RK4 | 1.51 / 2.15 / 2.55 / 1.86x | 2.20 / 3.63 / 4.09 / 2.20x |
| 2048², complex V, Lie | 1.29x | 1.89x |
| 2048², non-local, Lie / Strang / RK4 | 1.85 / 2.24 / 2.16x | 2.53 / 2.99 / 2.53x |
| 8 pairs at 2048², Lie / RK4 | 1.55 / 1.83x | 2.12 / 2.13x |
| 4096², Lie / Strang / RK4 | 1.69 / 2.49 / 1.70x | 1.94 / 2.90 / 1.72x |
| 4096 pairs of lines of 4096, Lie / RK4 | 1.40 / 1.65x | 1.91 / 2.01x |

Without omega the gain is the same (1024² Lie 2.56x, RK4 2.76x at 50
steps): the rotation is a few multiplies in the pass that interacts. The two
arms differ by 1.1e-4 of the peak at most (split, 50 steps at 4096²) and
1.0e-6 (RK4). A batch of pairs moved to the CPU before: 4096 pairs of lines
of 4096 took 0.0268 ms a pair-step there, 0.0029 natively.

`DDGPE` stays on MLX: its drive is a callback, applied on the host in numpy
each step. At 1024² a driven step costs 5.9 ms against 1.3 with a no-op
excitation, at 2048² 33 against 6.4 (load 7.5-8.1),
so the drive, not the step, is the cost; a native drive needs its time
samples on the device and a kernel term per step, a follow-up (built since,
checked on 2026-12-09: [`850b08a`](https://github.com/taladjidi/NLSE/commit/850b08a7166fb991f23cd5b3ab0501429472863f)
routes a drive-only coupled run to the native step, see
[DDGPE drive on the device (D3)](#ddgpe-drive-on-the-device-d3) and
[`_native_drive_ok`](https://github.com/taladjidi/NLSE/blob/2a22d0b9922091550690f29795b57faaf4cce154/NLSE/backends/mlx_backend.py#L843-L870)). No MLX coupled kernel is
dead: callbacks (every DDGPE run), the remainder step, a library failure, a
separable propagator, RK4 with a parameter batch wider than the field and a
subclass overriding a bypassed step all reach them. Single-field runs read
0.98-1.02x of before, every median inside the other's range: the split step
at 1024² (Lie, Strang, Yoshida), 2048² non-local (Lie, Strang), 4096² (Lie,
Strang) and on 4096 lines of 4096, RK4 at 1024², 2048² and 4096², and DDGPE
at 1024² and 2048² (scripts and outputs not kept;
RK4 at 4096² from six processes an arm, after two read
0.983x at 10 steps with disjoint ranges).

**RK4 runs on the Metal step — deployed** (2026-12-01). `method=Method.RK4` runs
natively (ABI 8) for every form the split step takes there: lines, planes,
volumes and batches in complex64, with or without loss, a real or complex
potential, local or non-local. A stage is the smoothing (non-local), a
transform pair on the full dispersion operator (`self.propagator` in an RK4
run, with MLX's 1/N), and one `rk4_stage` kernel that adds the nonlinear
slope, accumulates the weighted sum and writes the next stage's argument; the
fourth writes A + h/6 (k1 + 2k2 + 2k3 + k4). A context that runs it holds
three more fields per member (the state, the stage's argument and the sum),
3·B·N·8 bytes: 384 MiB at 4096². Whole `out_field` calls, the arms
alternating in one process, ms per member-step, median of 5 [range], load
1.4-3.8 (a script not kept):

:::{figure} img/charts/mlx-rk4-native.svg
:alt: Bar chart of the table below: RK4's milliseconds per member-step on the native Metal step and on MLX, with their ranges, per form.

RK4 on the M3 Max, whole out_field calls, median of 5 with its range: MLX hatched, the native Metal step solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: mlx-rk4-native -->

| form (steps) | native | MLX | MLX / native |
|---|---|---|---|
| 1024² (10) | 1.564 [1.463, 2.422] | 2.386 [2.276, 2.429] | 1.53x |
| 1024² (50) | 0.934 [0.927, 0.949] | 1.687 [1.656, 1.771] | 1.81x |
| 2048² (10) | 7.424 [7.288, 7.498] | 10.664 [10.473, 11.155] | 1.44x |
| 2048² (50) | 5.658 [5.651, 5.719] | 8.976 [8.922, 9.009] | 1.59x |
| 4096² (10) | 37.56 [36.81, 39.44] | 43.26 [42.93, 44.86] | 1.15x |
| 4096² (50) | 30.70 [30.61, 30.86] | 37.69 [36.93, 38.22] | 1.23x |
| 4096 lines of 4096 (10) | 0.0064 [0.0063, 0.0067] | 0.0072 [0.0071, 0.0073] | 1.13x |
| 4096 lines of 4096 (50) | 0.0048 [0.0048, 0.0049] | 0.0057 [0.0057, 0.0058] | 1.19x |
| 256³ (10) | 40.80 [39.72, 41.69] | 56.89 [56.64, 57.99] | 1.39x |
| 256³ (50) | 32.90 [32.77, 33.01] | 50.39 [49.99, 50.84] | 1.53x |
| 8 fields at 2048² (10) | 8.483 [8.382, 8.624] | 11.638 [11.534, 12.088] | 1.37x |
| 8 fields at 2048² (50) | 6.909 [6.794, 6.928] | 10.299 [10.044, 10.479] | 1.49x |
| 2048², non-local (10) | 9.511 [9.310, 9.537] | 20.286 [20.147, 20.432] | 2.13x |
| 2048², non-local (50) | 7.727 [7.685, 7.777] | 18.710 [18.703, 18.730] | 2.42x |

</details>

The two answers differ by 9.3e-7 of the peak at most. The full grid is
filled from MLX's array once per segment: 2.1 ms at 4096²
(a script not kept), under one step, so it is not cached. RK4 stays
on MLX for the coupled solvers, a subclass overriding one of
`RK4_BYPASSED`, a callback, the remainder step, and a parameter batch wider
than the field (which MLX refuses too). No MLX RK4 code is dead: each of
those reaches it. A split-step run
reads 0.99-1.03x of before, every median inside the other's range: Lie,
Strang and Yoshida at 1024² and 2048² (local, and non-local at 2048²), Lie
and Strang at 4096², on 4096 lines of 4096 and at 256³ (a script not
kept; load 1.5-3.5).

**Non-local runs on the Metal step — deployed** (2026-12-01). A segment with
`nl_length > 0` runs natively (ABI 7): before each nonlinear pass a kernel
writes |A|² into a real buffer, VkFFT smooths it by the response (one for
every member, carrying 1/N), and the pass reads the smoothed intensity. Lines
and planes use an in-place R2C/C2R on the field's own grid and the response's
half spectrum. A volume's response depends on (Kx, Ky) alone, and VkFFT
cannot omit axis 0 of a real transform, so a C2C across (y, x) alone reads
the `nz/2` pairs of adjacent t planes as complex planes: a real, even
response smooths both halves at once, and `nz` must be even. Against a
(y, x, t) R2C it is 1.06-1.23x faster at 128³, 256²x128 and 256³ and holds
a 0.26 MB response instead of 33.8 MB at 256³ (outputs not kept). Two lengths
pending in one pass smooth twice, each on the field it reads. Whole
`out_field` calls, the arms rotated in one process, ms per member-step,
median of 5, MLX over native (a script not kept; load 1.4-5.4):

| grid (steps) | Lie | Strang | Yoshida | Strang, V and loss |
|---|---|---|---|---|
| 1024² (100) | 2.45x | 2.69x | 3.01x | 3.41x |
| 2048² (100) | 3.19x | 3.60x | 3.81x | 4.05x |
| 4096² (30) | 1.80x | 2.01x | 2.10x | 2.38x |
| 4096 lines of 4096 (30) | 1.46x | 1.66x | 1.79x | 2.43x |
| 256³ (30) | 2.26x | 2.80x | 3.15x | 3.16x |

A smoothing costs, per step taken, native non-local against native local:
0.11 / 0.23 / 0.65 ms (Lie / Strang / Yoshida) at 1024², 0.45 / 0.96 / 3.00
at 2048², 3.11 / 7.04 / 21.3 at 4096², 1.82 / 4.38 / 13.4 on the lines and
2.25 / 4.65 / 13.8 at 256³ (the same files). The forms
still on MLX (RK4, complex128, an overridden `_nonlocal_intensity`, CNLSE,
CNLSE_1d) now step in the callback-free loop: 0.993-1.005x of before. A local run reads 0.98-1.02x of before
(outputs not kept).

**One host copy of the field around the Metal step, not two — deployed**
(2026-12-01). `run_segment` no longer fills the context's field through numpy
and copies it out with `mx.array`: it copies the field once into a fresh MLX
array and binds that array's `MTLBuffer` (DLPack) to `nlse_metal_run`, whose
new third argument is the buffer it steps (ABI 6). A context holds no field of
its own, so one call's peak footprint drops by the field: 2653 to 2525 MiB at
4096², 2394 to 2268 MiB at 256³. A
per-context `MTLFence` orders the command buffers, because MLX allocates its
buffers untracked. Whole calls, main -> new, 10 steps (Lie): one line of 4096
+2.6% (inside both ranges), 256² -2.5%, 1024² -3.6%, 2048² -3.0%, 4096² -1.3%,
4096 lines of 4096 -2.3%, 64³ -2.4%, 256³ -1.8% (M3 Max, 21 interleaved rounds;
the table was not kept). Rejected: a GPU
copy (`mx.array` of the MLX field), whose 0.14-0.19 ms round trip made grids
under 1024² 3-9% slower than main; `newBufferWithBytesNoCopy` (it needs
page-aligned memory, which MLX's buffers under 16 KiB are not); donating the
input (it writes the caller's array); the copy inside the native command buffer
(MLX has no uninitialized array to write into: `mx.empty` is `mx.zeros`).

**Lines and volumes on the Metal step — deployed** (2026-11-30). `NLSE_1d`
and `NLSE_3d` segments, and batches of them, run natively (ABI 5). A context
is `ny x nx x nz`, `z` contiguous, and VkFFT transforms the axes longer than
1: a line is a `1 x nx x 1` context on a 1D transform with the propagator
whole; a volume is a 3D transform with the propagator as rows by `(x, t)`
planes, which the 2D kernels already apply. Whole `out_field` calls, native
against MLX in one process, the order swapped each round, 5 rounds, MLX's
median over native's at the short / long step count (a script
not kept; load 3.5-3.7):

| grid (steps) | Lie | Strang |
|---|---|---|
| line of 2048 (20 / 100) | 1.04 / 1.08x | 1.00 / 1.02x |
| line of 16384 (20 / 100) | 1.06 / 1.08x | 1.02 / 1.05x |
| line of 131072 (20 / 100) | **1.25 / 1.56x** | **1.17 / 1.50x** |
| 1024 lines of 1024 (10 / 50) | 1.05 / 1.20x | **1.38 / 2.39x** |
| 2048 lines of 2048 (10 / 50) | **1.17 / 1.58x** | **1.80 / 3.24x** |
| 4096 lines of 4096 (10 / 50) | 0.95 / 1.01x | **1.65 / 2.26x** |
| 128³ (10 / 50) | **1.75 / 3.13x** | **1.58 / 2.58x** |
| 256² x 128 (10 / 50) | **1.62 / 2.26x** | **1.55 / 1.99x** |
| 256³ (10 / 50) | **1.54 / 2.18x** | **1.36 / 1.75x** |

On lines, Lie is lossless with no potential and Strang lossy with a real one;
on volumes, Lie is lossy with a complex potential and Strang lossless. A short
line is dispatch-bound: its step costs 0.020-0.035 ms either way. At 4096
lossless lines of 4096 the transform sets the step, 2.85 against 2.98 ms, and
the call's two field copies, about 4 ms, leave 10 steps 0.95x, inside the
scatter (MLX 63.7-83.4 ms, native 69.8-79.0): accepted, the copies go next. A volume's propagator in
factors is 5-12% faster a step than the whole grid at 128³ to 256³
(outputs not kept). The fills now take views of MLX's arrays, not
copies (5.2 ms saved at 4096²), and a context sizes its first call from its
last step: 2D calls gain 5-15% at 10 steps and 1-8% at 50 at 1024² to 4096²
(load 3.2).

*Challenge this* if long batched lines matter: VkFFT's `omitDimension` could
transform a batch of lines as one 2D plan along x only, untried.

**Batches and array parameters on the Metal step — deployed** (2026-11-29).
A 2D complex64 segment runs natively for a batch of fields in any batch
shape, with `n2`, `alpha`, `Isat` and the potential shared or one per member
(a `members` buffer the kernels index, ABI 4); a context is kept per batch
size and grid. Lie, lossless; calls of 10 steps (29 at 4096²), native against
MLX in one process, the order swapped each round, 5 rounds, per member and
step, MLX's median over native's (a prototype
script, not kept):

| form | 1024² (B 2, 8, 32) | 2048² (B 2, 8) | 4096² (B 2) |
|---|---|---|---|
| scalar parameters | **1.90-2.95x** | **1.88-2.57x** | **1.46x** |
| one potential per member | **1.54-2.70x** | **1.52-1.89x** | **1.36x** |
| one `n2` per member | **1.25-1.55x** | **1.20-1.42x** | **1.12x** |
| unbatched, `n2` of shape `(1, 1, 1)` | **1.46x** | **1.33x** | **1.21x** |

Every form's native median is under MLX's minimum, on the call and on the
slope between its two step counts. The one-value `n2` at 4096² needed 15
rounds to show it on the slope: 4.94 (4.00-6.53) against 7.07 (6.19-9.18) ms,
where 5 rounds gave 5.16 (3.60-7.04) against a minimum of 4.19. The unbatched
scalar form is not slower than before: 18.48 against 18.82, 80.9 against 79.8
and 1629 against 1626 ms per 100-step call, each inside the earlier build's
range. B 32 at 2048² and B 8 at 4096² were not run (host memory). M3 Max,
macOS 27.2.1, MLX 0.32.0, VkFFT 1.3.4; load 4.0-4.7 for the 15 rounds.

The `n2` rows gain least because an array parameter costs the call, not the
step: the step-size setup then takes `_energy_rates_on_host` (removed since)
(`solvers/step_size.py`: the field copied back, a numpy FFT) instead of the
device path. A 10-step call at 2048² takes 94.6 ms against 16.4 ms with a
scalar `n2` (cProfile, MLX). Fixed since: see "Deployed: a batched parameter
keeps the device rates" under "Cross-cutting".

**The remainder as a second native program — rejected** (2026-11-29). When
`z` is not a multiple of the step, the last partial step runs on MLX after the
native segment. Run natively instead (`perf/metal-remainder-native`,
`80f2142`, 160 lines), whole 100.5-step calls, one process per round, the two
trees alternating, 5 rounds (a shell script, not kept; load
4.2-5.4), per-round time ratio, median (min-max):

| grid | with / without | the same code on both sides |
|---|---|---|
| 1024² | 0.983 (0.908-1.048) | 0.998 (0.991-1.009) |
| 2048² | 0.971 (0.967-1.024) | 0.995 (0.993-1.005) |
| 4096² | 0.9995 (0.990-1.004) | 1.000 (0.999-1.002) |

About 2.4 ms a call at 2048² (83.5 to 81.1 ms), nothing resolvable at 4096².
The rule set beforehand, its median under the other side's minimum at 2048²
and 4096², fails at both (81.10 against 79.43; 1617.76 against 1613.20 ms).
Not merged.

**The Metal step by default, every 2D split-step form — deployed**
(2026-11-28). `NLSE_METAL_STEP` is gone: an unbatched 2D complex64 segment with
host scalars runs natively whatever its loss, potential (real or complex),
splitting (Lie, Strang, Yoshida) or propagator (separable or full grid). One
`nl_step` kernel, specialised by a function constant on the potential, applies
up to two pending nonlinear half steps in one memory pass. Whole `out_field`
calls, native against MLX in one process, order alternating, median of 5,
M3 Max, load 2-6: **1.77-2.45x** at 1024², **1.91-2.65x** at 2048²,
**1.27-1.85x** at 4096² (Yoshida 1.41x; complex V the most, 1.85-2.65x). Every
form's native median is under MLX's minimum at every grid. Lossless Lie
against S1's build, one process per round, the trees alternating: 1.00x at
1024² (5 rounds), 1.02x at 2048² (9 rounds, spreads overlapping), 1.01x at
4096² (5 rounds). Cutting a run into calls of 0.1 s, so Ctrl-C lands between
two, costs -0.4% to +0.2% (500 steps, median of 7).

**The Metal step — opt-in** (2026-11-28). With `NLSE_METAL_STEP=1`, a
lossless 2D complex64 run with a real or no potential and Lie or Strang
splitting leaves MLX and runs on `libnlse_metal`: VkFFT 1.3.4 on Metal, one
command buffer a step, the field in shared memory. Whole `out_field` calls,
native against MLX, interleaved in one process, median of 7, M3 Max, load 3.4
to 4.7: **1.60-1.79x** at 1024², **1.99-2.23x** at 2048², **1.29-1.47x** at
4096² (287 steps there: the step limiter shortened dz). The answers differ by
5e-5 to 2e-4 of the peak, two float32 FFTs apart; against complex128 CPU the
native step's error is half MLX's (`tests/backends/test_metal_segment.py`).

The ring of command buffers in flight stays at Metal's default of 64: 8, 64
and 1024 time within 4% at 256², 1024² and 2048², 6 rounds in rotating order,
and none is fastest at every grid.

**A lossless graph for a lossless run — deployed** (2026-08-01). The solved
lossy step made a *lossless* MLX split step **1.45x slower** — 0.104 → 0.153
ms/step at 512², 0.043 → 0.063 at 256², against 4-8% noise, while CPU and CL
were unmoved at 1.00-1.07x. Nothing was wrong with the answer: at `u = 0` the
iteration returns `sat` and the decay is exactly 1. What it cost was that
`_nl_factor` chooses between the solved and the frozen step with `mx.where`,
**and MLX evaluates both arms** — so every lossless step paid three
fixed-point iterations, a `sqrt`, and the frozen arm's `exp`. The other
backends branch at runtime in C and skip all of it, which is why only this one
regressed and why the NVIDIA-box guard never saw it.

`alpha` is read on the host, so the factor can be chosen when the graph is
compiled instead of per element. `_make_split_step` takes the loss as a
compile key and `_is_lossless` decides it; the lossless graph is bit-identical
to the general one, which `tests/backends/test_mlx.py` pins on all four
splitting × potential cases. Back to **0.93-0.96x**, 0 of 6 cells slower.

A device scalar is never called lossless — reading one costs a
synchronization, and the general kernel is correct at any `alpha`.

**Choosing the lossy arm on the host too — rejected, measured** (2026-08-01).
`u = 2*alpha*dz` is a host scalar whenever `alpha` is, so the solved arm could
be emitted alone, dropping two selects and the frozen arm's exponential. It
measured **1.54x against 1.51x** on 5-7% noise: nothing. What the solved step
costs MLX is the iteration itself, not the arm it carries alongside it.

**The solved step as a Metal kernel — deployed** (2026-08-01), which is what
that rejection said to try next, and it was right. `mx.compile` does **not**
fuse the iteration: at 512², chained so the queue pipelines, the nonlinear
kernel costs 10.3 µs lossless, 19.2 µs frozen and **66.8 µs** solved. Cost
tracks the *number of elementwise ops* rather than the flops in them — one
pass already costs 2.25x and each further pass adds ~45 µs, which is what ~9
materialized 1 MB intermediates cost at this machine's bandwidth. Horner form
and folding the leading multiply recover 11% and 20% of it, so the arithmetic
is not free either, but neither is the fix.

`mx.fast.metal_kernel` is. The same iteration in registers, with `sincos` as
one instruction instead of two passes over memory, is **25.1 µs** — and a
whole split step goes from 1.62x lossless to **1.18x**. End to end against the
graph version, `--alpha 20`: **0.73x at 512² and 0.68x at 256²**, with the
lossless guard unmoved (0.92-1.07x, nothing flagged). So the lossy penalty on
MLX is now within noise of a lossless step, where it was 1.5x.

Three things bound it, all decided on the host, all falling back to the graph:
a batched or device `alpha`, an absorbing potential (the kernel writes a real
phase), and `|u|` outside the iteration's range, where the frozen arm applies
and only the graph has one. `_loss_mode` is where that is decided and the
compile cache is keyed on it.

It is a sixth copy of one formula, and the test that keeps the other five
together skips MLX for want of fp64, so `tests/backends/test_mlx.py` scores it
against the MLX graph in float32 instead.

**What the solved lossy step costs on the M3 Max** (2026-08-01), the question
left open below. Against `main` at `alpha = 20`, `--alpha 20` on the guard:

| backend | 256² | 512² |
|---|---|---|
| CPU | 1.02x | 0.98-1.09x |
| CL | 1.00x | 0.96-1.03x |
| MLX | **1.54x** | **1.51x** |

CPU and CL are inside their own noise — the ~16% the NVIDIA box measured for
Lie does not appear here. MLX pays much more than any of them, for the reason
in the rejection above. Against 69x and 7000x in accuracy it is still not a
trade, but it is the one backend where the choice is worth making
deliberately.

The NVIDIA box has since answered the same question for CUPY, and the answer
is the same as CL's: nothing measurable, 0.106 ms at 512² with and without
loss, on 0.7% scatter. So MLX is not merely the most expensive backend for the
solved step — it is the only one that pays at all. See *Solving the lossy
real-space step* for the four backends side by side.

**Rabi scalars computed on the host — deployed.** `cos_val =
_to_mx(float(mx.cos(...)))` evaluated a single number on the GPU and dragged it
back, stalling the queue twice per call. `math.cos` instead: **1.60x** on
`rabi_coupling` at 2048² (1.200 → 0.752 ms, 112 → 178 GB/s) against 12.9%
noise, at three sites including both fused coupled steps. Only reaches CNLSE
and DDGPE with `omega` set, so the NLSE guard shows nothing — 0 of 18 cells
moved.

**One traced closure per physics case, not per signature — deployed**
(`1ba3adf`). `_make_split_step_coupled` wrote six full bodies for
potential/no-potential × Rabi/no-Rabi × single/double. Now three shared
closures; six signatures are kept because `mx.compile` traces the arguments it
is handed, so an absent potential cannot be `None`.

**pyvkfft for the MLX transform — rejected** (2026-07-31). pyvkfft 2025.1.1
ships `cuda` and `opencl` backends only; there is no Metal backend.

The workaround does run, and is numerically correct. MLX→numpy is zero-copy
(`np.asarray(mlx_array)` shares memory; the reverse copies), so an MLX array's
memory can be aliased into an OpenCL buffer with `CL_MEM_USE_HOST_PTR` and
VkFFT run on it **in place**, no copies. Wrapping costs 0.6 µs. Verified
against numpy and against `mx.fft`, roundtrip exact, MLX keeps operating on the
array afterwards. In isolation it wins: 2048² VkFFT-on-MLX-memory 1.09 ms vs
native CL buffer 1.15 ms vs `mx.fft` 1.35 ms — the host pointer costs nothing.

It still loses end to end, because Metal and OpenCL share no timeline: every
transform needs `mx.eval` before and `queue.finish` after, twice per step. Over
a 20-step split-step loop:

| grid | all-MLX (lazy) | all-MLX, eval per step | VkFFT on MLX memory |
|---|---|---|---|
| 512² | 0.211 ms/step | 0.390 | 1.043 — **0.20x** |
| 2048² | 2.666 ms/step | 2.899 | 3.846 — **0.69x** |

The barrier *call* is 0.4 µs; what it costs is MLX's overlap. VkFFT saves
~0.27 ms on the transform at 2048² and gives back ~1.2 ms in lost pipelining.
It loses even against a baseline that already syncs every step, so no usage
pattern rescues it. The solver's no-callback path syncs once after the whole
loop (`solvers/nlse.py`), which is the lazy column — MLX's best case and
interop's worst.

*Challenge this* if pyvkfft gains a Metal or Vulkan backend, which would remove
the cross-API barrier entirely, or if MLX exposes an interop primitive that
lets another API's queue wait on its own without a CPU round trip.

**Alternative spellings of the MLX transform — rejected.** Successive 1D
transforms are slower than `fftn` at 512/1024/2048 (e.g. 1.396 vs 1.329 ms at
2048²). Non-power-of-2 costs ~1.3x (1020² 0.361 ms vs 1024² 0.282 ms), which is
the usual advice to keep grid sizes at low prime factors, not a lever.

**`np.dtype()` cannot read an MLX dtype, and raises rather than comparing.**
MLX names its dtypes in its own namespace, so `np.dtype(array.dtype)` on an
`mx.array` is `TypeError: Cannot interpret 'mlx.core.float32' as a data type`.
Any width check written the obvious way is therefore a landmine that only goes
off on a Mac: one line of it in `_scale_potential` broke **every MLX run that
had a potential** — 49 failing tests, and none of them reachable from a machine
without MLX. Compare through `_as_host_array` where a real comparison is
needed, and let the device path fall through where it is not.

The same asymmetry bites a test rather than the code: MLX is single precision
throughout and Apple's OpenCL ships no fp64, so any check that scores a backend
against a double-precision reference has to skip both, or it scores them against
a reference of another width. `supports_double_precision()` is the question to
ask, and both answer no.

**The propagator as two vectors — deployed** (2026-11-28). The fused MLX step
multiplies by one vector per axis, `A * rows[:, None] * columns`, wherever the
dispersion is a sum of one term per axis (`_dispersion_axes`). That covers
every graph `split_step_fused` compiles: Lie and Strang, each with no
potential, a real one or a complex one; each loss mode; the remainder's and
Yoshida's propagators; GPE; and a batch, which broadcasts one grid's rows. The
vectors come through the CUDA callback's route, `_propagator_factors` and
`_separable_propagator`, without the 1/N that MLX's inverse transform applies
itself. `_built_step` vouches for them: a propagator the solver did not build,
or a dispersion with a cross term, keeps the grid, bit-identical to before.

The measurement ran through the solver. The base commit's `NLSE.split_step` was
bound against the new one on the same solver in one process
(a script not kept: 8 rounds, the two sides alternating, the per-step cost
taken as the slope between 10 and 60 steps). Field and step were complex64 and
the `benchmarks/profile_backends.py` beam and step, on an M3 Max with macOS
27.2.1 and mlx 0.32.0, with no other process above 20% CPU. Per-step time in
ms, grid → two vectors, median gain [range]:

:::{figure} img/charts/mlx-two-vectors.svg
:alt: Bar chart of the table below: the step with the propagator as a grid over the step with two vectors, with its range, per case and grid.

MLX on an M3 Max, complex64, 8 alternated rounds: the median of the per-round gains, grid over two vectors, with their [min, max]; the times are in the table.
:::

<details>
<summary>The numbers</summary>

<!-- chart: mlx-two-vectors -->

| case | 1024² | 2048² | 4096² |
|---|---|---|---|
| Lie, lossless | 0.294 → 0.284, 1.04x [0.92, 1.21] | 1.743 → 1.659, 1.05x [1.02, 1.11] | 6.969 → 6.641, 1.05x [1.02, 1.12] |
| Lie, real V | 0.358 → 0.338, 1.07x [0.96, 1.20] | 2.047 → 1.958, 1.05x [1.01, 1.08] | 8.332 → 7.966, 1.05x [1.02, 1.10] |
| Strang (halves merged) | 0.297 → 0.283, 1.05x [1.01, 1.16] | 1.754 → 1.645, 1.07x [1.04, 1.12] | 7.063 → 6.631, 1.06x [1.00, 1.13] |
| Strang, complex V | 0.496 → 0.465, 1.06x [1.01, 1.12] | 2.733 → 2.646, 1.03x [1.00, 1.08] | 11.490 → 11.107, 1.04x [1.01, 1.07] |
| Lie, alpha = 20/m (solved kernel) | 0.305 → 0.294, 1.02x [0.97, 1.24] | 1.775 → 1.704, 1.05x [1.00, 1.08] | 7.053 → 6.687, 1.05x [0.99, 1.09] |
| Yoshida | 0.987 → 0.931, 1.05x [1.02, 1.12] | 5.381 → 5.093, 1.05x [1.01, 1.08] | 24.085 → 23.100, 1.04x [1.03, 1.06] |
| GPE | 0.275 → 0.265, 1.05x [0.95, 1.12] | 1.744 → 1.623, 1.08x [0.98, 1.11] | 7.059 → 6.712, 1.07x [1.00, 1.13] |
| batch of 4 | 1.818 → 1.807, 1.00x [0.96, 1.04] | 7.564 → 7.492, 1.01x [0.97, 1.05] | 30.869 → 30.444, 1.01x [0.88, 1.03] |

</details>

Two earlier passes, taken with one or two other processes at 100% CPU, agree:
every median at 1.00x or above but one batch run at 4096² (0.98x [0.89, 1.07];
its repeat gave 1.01x). The batch barely gains, since its grid is read once for
four fields. It is kept for the memory, and so that no shape picks the path.
Below the range it loses: 0.93x at 256², a few µs of dispatch a step, and
1.00x at 512². The two answers differ by 2.4e-6 to 4.7e-6 of the peak after
60 steps, and by 6.8e-6 to 9.2e-6 for Yoshida, which applies three propagators
a step. The lookup costs 1.5 µs a step. The vectors' host build runs once per
configuration and takes 6, 30 and 127 ms at 1024², 2048² and 4096².

Device memory at 4096² (`mx.get_active_memory`, after a 10-step run, with the
result dropped): what a run holds falls from 320 to 192 MiB, the propagator's
128 MiB, which is never evaluated now. With Yoshida's three it falls from 448
to 192 MiB. The peak over the run falls from 6208 to 6080 MiB. Reading
`simu.propagator` still builds the grid, back to 320 MiB. The device dispersion
operator, the other 128 MiB, stays: that grid is built from it.

Left out:
- The coupled graphs (CNLSE, DDGPE): the operator is one grid per component,
  which `_dispersion_axes` declines.
- RK4: its operator is a sum, not a product.
- NLSE_1d and NLSE_3d (`FUSED_TRANSFORM_AXES`).
- The nonlocal path's `linear_step`: not measured, and its signature is shared
  by all four backends.

`tests/backends/test_mlx.py::TestMLXPropagatorFactors` pins four things: the
agreement with the grid, on white noise at 0.9 rad a step on the shortest wave
(0.24 of the round-off bound at most); the fallback; that a zeroed grid is not
read; and that a propagator the solver did not build is the one applied.

*Challenge this* if the largest grids need the memory more than a read of
`simu.propagator` needs speed. The device dispersion operator could then be
dropped once the vectors stand, and the grid built from the host's copy when
asked for.

### DDGPE drive on the device (D3)

The drive, the pump and probe of `DDGPE.laser_excitation`, was a callback: the
profiles were converted and added from the host on every step, and
`DDGPE.add_noise` drew its noise on the host. Now the profiles are converted once
per run on the backend's device, the rates are sampled once per segment, the
native Metal coupled step adds the drive (`libnlse_metal` ABI 10), and MLX draws
the noise on the device. Drive-only runs go to the native step; noisy and
other-callback runs keep the callback path.

Measured against `main` (f74c6e7), one process per tree, case and round, the
trees alternated base, branch, branch, base, twice, each process one warm-up and
3 timed runs, `NLSE_QUIET=1`, the timing lock held. Ms per step, median of the
6 runs per tree with the min..max range. Load (1-minute average, read before each
process) ranged 1.45 to 13.43: one round overlapped another job. Every case's
ranges are disjoint, base above branch.

:::{figure} img/charts/ddgpe-drive.svg
:alt: Bar chart of the table below: milliseconds a step on main and on the branch, with their ranges, per grid, steps and field, on MLX and the CPU.

DDGPE's drive, M3 Max, median of 6 runs with its range: main (f74c6e7) hatched, the branch solid.
:::

<details>
<summary>The numbers</summary>

<!-- chart: ddgpe-drive -->

| backend | grid, batch | steps | field | main | branch | ratio | native steps (branch) |
|---|---|---|---|---|---|---|---|
| MLX | 1024², 1 | 10 | driven | 6.66 [5.37..7.96] | 1.47 [1.41..1.55] | 0.22 | 10 |
| MLX | 1024², 1 | 10 | noisy | 61.8 [59.9..62.8] | 4.09 [4.04..4.17] | 0.066 | 0 |
| MLX | 1024², 1 | 50 | driven | 5.94 [5.83..6.63] | 0.539 [0.536..0.546] | 0.091 | 50 |
| MLX | 1024², 1 | 50 | noisy | 60.9 [60.8..61.0] | 2.84 [2.83..2.85] | 0.047 | 0 |
| MLX | 2048², 1 | 10 | driven | 47.1 [46.5..48.1] | 8.94 [8.89..9.21] | 0.19 | 16 |
| MLX | 2048², 1 | 10 | noisy | 438 [436..439] | 26.8 [26.8..26.9] | 0.061 | 0 |
| MLX | 2048², 1 | 50 | driven | 42.5 [42.4..42.6] | 4.61 [4.58..4.62] | 0.108 | 80 |
| MLX | 2048², 1 | 50 | noisy | 412 [410..423] | 22.1 [22.0..22.2] | 0.054 | 0 |
| MLX | 512², 4 | 50 | driven | 2.59 [2.34..2.66] | 0.449 [0.443..0.461] | 0.173 | 50 |
| MLX | 512², 4 | 50 | noisy | 16.8 [16.5..17.3] | 2.24 [2.24..2.25] | 0.133 | 0 |
| CPU | 1024², 1 | 10 | driven | 9.55 [9.27..10.08] | 6.00 [5.97..6.15] | 0.63 | 0 |
| CPU | 1024², 1 | 10 | noisy | 65.6 [65.1..65.6] | 61.5 [61.2..61.8] | 0.94 | 0 |
| CPU | 1024², 1 | 50 | driven | 8.71 [8.66..8.75] | 4.91 [4.88..5.04] | 0.56 | 0 |
| CPU | 1024², 1 | 50 | noisy | 64.3 [63.5..64.9] | 60.6 [60.2..60.7] | 0.94 | 0 |
| CPU | 2048², 1 | 10 | driven | 65.0 [64.5..68.3] | 35.9 [35.8..36.8] | 0.55 | 0 |
| CPU | 2048², 1 | 10 | noisy | 455 [454..461] | 432 [431..433] | 0.95 | 0 |
| CPU | 2048², 1 | 50 | driven | 58.6 [58.2..58.9] | 31.3 [29.6..32.4] | 0.53 | 0 |
| CPU | 2048², 1 | 50 | noisy | 429 [429..433] | 403 [403..405] | 0.94 | 0 |
| CPU | 512², 4 | 50 | driven | 8.66 [8.51..8.74] | 7.09 [7.05..7.14] | 0.82 | 0 |
| CPU | 512², 4 | 50 | noisy | 24.0 [23.7..24.5] | 22.5 [22.4..22.6] | 0.94 | 0 |

</details>

Native steps count the steps the Metal step ran in the last timed run. At
2048² the branch ran 16 native steps for 10 asked steps and 80 for 50, 1.6 per
asked step. The step limit that sets this count (`_split_step_max_dz` in
`NLSE/solvers/nlse.py`) was not measured here, so no cause is given; the timings
are per asked step on both trees.
The CPU driven gains come from the cached drive; the split between the cache
and the other changes was not measured. The script and its output were not kept.
CUDA was not timed.

### DDGPE drive beside a callback: one upload per run

D3 kept the profiles' device copies for a run only where DDGPE's own callbacks
ran alone. Beside a callback of the user's they were sent to the device at
every step, in case that callback had changed one in place: a host to device transfer inside the step loop. They
now go once per run on every path, and the NumPy arrays are read-only for the
run, so a write raises; a drive that changes in space is a `laser_excitation`
of the user's.

CUPY on the RTX 3050 (Ryzen 3 4100), complex64, pump on, a no-op callback,
`NLSE_QUIET=1`, the timing lock held. Ms per step from the slope between the
fastest of 5 runs of 10 steps and of 110 steps, two passes (they agree to
0.003 ms):

| grid | splitting | per-step upload (311c546) | pump given on the device | once per run (15e9b7c) | drive-only |
|---|---|---|---|---|---|
| 1024² | lie | 2.807 | 1.537 | 1.537 | 1.25 |
| 1024² | strang | 2.970 | 1.701 | 1.702 | |
| 2048² | lie | 11.247 | 6.198 | 6.199 | 5.06 |
| 2048² | strang | 11.897 | 6.849 | 6.848 | |

The upload was 45% of the step. What is left over a drive-only run (x1.23) is
the two adds and the Python call per step: not pursued, the owner does not
rank DDGPE's step time. For scale, `split_step` of
[Quantum-Optics-LKB/ddGPE](https://github.com/Quantum-Optics-LKB/ddGPE/tree/1b880df),
reservoir off, takes 3.908 and 15.552 ms per step on the same card. The Mac
backends were not re-timed.

A batch at one rate per member (`F_pump_t` of shape `(samples, B, 1, 1)`) took
`profile * rate` on the host, downloading a device profile first, and sent B
grids at every half step. `add_to_component` now takes the profile and its
scales and multiplies on the device: OpenCL's kernel reads `scales[member]`
from a buffer of B numbers, sent when the set differs from the last one added,
and takes a single scale as a launch argument; CPU, CuPy and MLX broadcast B
numbers sent with each add. No grid crosses in a step. Not timed: the tests
count the conversions (one, the pump's), and the outputs keep their bits on
CPU, OpenCL and MLX.

### MLX: the complex64 linear step adds its change (2026-12-04)

**Problem.** As on the CPU (above): multiplying the whole spectrum by P and
taking it back rounds the whole field each step. **Change.** MLX steps by
A + IFFT((P - 1) FFT(A)) on both paths (`MLXBackend.linear_increment`). The
graph's `_propagate`, `linear_increment_step` and the coupled `linear` add A
after the inverse; factors are the CPU's (r, s, u), (r[y] + u[x]) s[x] = P - 1.
The native step transforms out of place, the field into a context-owned
increment of the field's size, allocated with the context; the nonlinear pass
that follows (`nl_step`, `coupled_step`, `chi_step`, the non-local
`intensity`) adds it as it reads A, so no pass is added. Where no nonlinear
pass follows (a Yoshida sub-step with no nonlinear length, the end of a run)
`increment_add` adds it. RK4 reads its dispersion term from the increment and
stays a product. VkFFT's out-of-place inverse reads the app's input buffer,
not its own (`vkFFT_UpdateBuffers.h`, `VkFFTConfigureDescriptors`): each
launch names its input, the field forward and the increment inverse. A lone
plane, and uncoupled planes of 8 MiB or more (`MEMBER_CONVOLUTION_BYTES`),
convolve plane by plane: one VkFFT app planned for one plane, launched at each
member's byte offset (`vkfft_metal_launch_offset.patch`, below). ABI 17,
`metal_tuning` cache version 5.

**Error**, NLSE linear, 10^4 steps over one Rayleigh length, M3 Max, max
|phase error| against the closed form (plane wave on Fourier bin 5; a Gaussian
beam where |A| > 1e-2 max). The graph path is forced by refusing every native
segment (`MLXBackend.open_segment`):

| grid | path | main rad | patched rad | main rel. L2 | patched rel. L2 | main Gaussian | patched Gaussian |
|---|---|---|---|---|---|---|---|
| 128² | native | 7.818e-4 | 1.687e-6 | 4.999e-4 | 7.149e-7 | 1.139e-3 | 8.686e-6 |
| 128² | graph | 3.994e-4 | 1.767e-6 | 1.157e-3 | 7.711e-7 | 3.259e-3 | 9.915e-6 |
| 256² | native | 6.267e-4 | 2.460e-6 | 5.477e-4 | 9.760e-7 | 1.877e-3 | 1.355e-5 |
| 256² | graph | 3.570e-4 | 2.050e-6 | 8.885e-4 | 9.666e-7 | 3.278e-3 | 1.187e-5 |

**Cost**, native step, M3 Max (40 GPU cores, 48 GiB), ms a step as the slope
between two run lengths (`c64_increment.py cost`), min and median of 7
interleaved rounds, n2 != 0; contexts are the native contexts' bytes, which
`mx.get_peak_memory` does not see:

| solver | splitting | grid | batch | main min / median | patched min / median | ratio (min) | contexts main -> patched MiB |
|---|---|---|---|---|---|---|---|
| NLSE | Lie | 256² | 1 | 0.045 / 0.065 | 0.032 / 0.058 | 0.71 | 1.0 -> 1.5 |
| NLSE | Lie | 256² | 8 | 0.052 / 0.075 | 0.060 / 0.087 | 1.16 | 4 -> 8 |
| NLSE | Lie | 1024² | 1 | 0.117 / 0.124 | 0.131 / 0.166 | 1.12 | 16 -> 24 |
| NLSE | Lie | 1024² | 8 | 1.562 / 1.587 | 1.570 / 1.603 | 1.01 | 64 -> 136 |
| NLSE | Lie | 2048² | 1 | 0.502 / 0.503 | 0.702 / 0.732 | 1.40 | 64 -> 96 |
| NLSE | Lie | 2048² | 8 | 8.970 / 9.134 | 6.859 / 6.927 | 0.76 | 256 -> 544 |
| NLSE | Lie | 4096² | 1 | 3.895 / 3.930 | 4.260 / 4.295 | 1.09 | 256 -> 384 |
| NLSE | Strang | 256² | 1 | 0.033 / 0.071 | 0.032 / 0.044 | 0.96 | 1.0 -> 1.5 |
| NLSE | Strang | 256² | 8 | 0.054 / 0.071 | 0.067 / 0.076 | 1.23 | 4 -> 8 |
| NLSE | Strang | 1024² | 1 | 0.124 / 0.129 | 0.140 / 0.156 | 1.12 | 16 -> 24 |
| NLSE | Strang | 1024² | 8 | 1.565 / 1.607 | 1.603 / 1.621 | 1.02 | 64 -> 136 |
| NLSE | Strang | 2048² | 1 | 0.491 / 0.502 | 0.705 / 0.718 | 1.44 | 64 -> 96 |
| NLSE | Strang | 2048² | 8 | 8.986 / 9.088 | 6.878 / 6.947 | 0.77 | 256 -> 544 |
| CNLSE | Lie | 1024² | 1 | 0.310 / 0.329 | 0.290 / 0.320 | 0.94 | 16 -> 32 |

The context grows by one field of the batch, ny nx 8 B x batch (x 2 for a
pair), and, where a batch convolves, by the convolution's kernel, one plane
a sub-step (8 MiB at 1024², 32 MiB at 2048²). The 256² rows are noise at
0.03-0.07 ms (their medians move 0.04 ms between runs).

**Where the time goes**, `benchmarks/metal_passes.py` (`MetalStep.profile`,
`nlse_metal_profile`: each pass in its own command buffer, its
`GPUEndTime - GPUStartTime`; 60 steps, min / median of the 7 rounds' medians
in ms; encoded is the step without the profiler, timed on the host, which the
per-pass sum matches within 4 % from 1024²). Before this entry's last change (84b75f2):

| grid x batch | tree | encoded min | forward | propagator | inverse | convolution | nonlinear |
|---|---|---|---|---|---|---|---|
| 1024² x 1 | main | 0.119 | | | | 0.090 / 0.099 | 0.017 / 0.017 |
| 1024² x 1 | out of place | 0.125 | | | | 0.098 / 0.112 | 0.024 / 0.025 |
| 1024² x 8 | main | 1.561 | 0.494 / 0.502 | 0.304 / 0.314 | 0.533 / 0.545 | | 0.213 / 0.216 |
| 1024² x 8 | out of place | 2.095 | 0.654 / 0.662 | 0.303 / 0.327 | 0.545 / 0.564 | | 0.564 / 0.569 |
| 2048² x 1 | main | 0.506 | | | | 0.417 / 0.429 | 0.063 / 0.064 |
| 2048² x 1 | out of place | 0.717 | | | | 0.485 / 0.497 | 0.215 / 0.222 |
| 2048² x 8 | main | 8.997 | 3.036 | 1.483 | 3.040 | | 1.438 |
| 2048² x 8 | out of place | 9.818 | 3.044 | 1.485 | 3.046 | | 2.221 |
| 4096² x 1 | main | 3.918 | | | | 3.173 / 3.188 | 0.724 / 0.729 |
| 4096² x 1 | out of place | 4.296 | | | | 3.141 / 3.157 | 1.134 / 1.140 |

The cost is the nonlinear pass reading A back from DRAM. It reads A and the
increment and writes A: 24 B a point against main's 16. At 2048² x 8 and
4096² x 1 both trees run it from DRAM and it grows by that ratio (1.54x,
1.57x). At 2048² x 1 main's 32 MiB field stays in the GPU's system-level
cache (64 MiB in 0.064 ms, 1050 GB/s) while A plus the increment, 64 MiB, do
not (96 MiB in 0.215 ms, 470 GB/s). A sweep of sizes, batch 1, coalesced 16 B,
3 rounds, finds the knee: the nonlinear pass's ratio to main is 1.3-1.7x from
1024² to 1664² (A + increment 16-42 MiB), 2.4x at 1792² (49 MiB), 3.1x at
1920², 3.4x at 2048². The out-of-place transforms pay under the same pressure
(the convolution 0.43 -> 0.50 ms at 2048² x 1, the forward 0.50 -> 0.65 ms at
1024² x 8 with the coalesced bytes pinned to 32 in both trees), not where both
spill (equal at 2048² x 8) or below the knee. Ruled out, each alone: the
factor pass (+0-4 %), the Metal tuning (pinned to main's 32 B at 1024² x 8:
2.085 against 1.543 ms, the same 1.35x), the pass count (VkFFT uploads
[1, 1] per axis in both trees).

**Variants**, encoded min in ms (main / variant):

| variant | 1024² x 8 | 2048² x 1 | 2048² x 8 | kept |
|---|---|---|---|---|
| out of place, one batched transform (84b75f2) | 1.561 / 2.095 | 0.506 / 0.717 | 8.997 / 9.818 | no |
| in place on the increment, the nonlinear pass writing both | 1.561 / 2.186 | 0.506 / 0.728 | 8.997 / 10.511 | no |
| launch offsets (`specifyOffsetsAtLaunch`) | - | - | - | no: VkFFT 1.3.4's Metal shaders do not compile with it |
| one convolution app a member, offsets planned | 1.581 / 1.655 | - | 9.028 / 6.951 | no: 62 ms of planning a member |
| one convolution app, launched at each member's offset | 1.584 / 1.533 | 0.500 / 0.712 | 9.021 / 6.854 | yes |

A member's plane and increment (16 MiB at 1024²) fit the cache, so each
plane's convolution, multiply included, beats the batch's separable step,
and at 2048² x 8 it beats main's. Below 1024² it does not: at 512² x 8
0.293 against the separable step's 0.265 ms, hence the 8 MiB threshold
(1024² x 2: 0.253 against 0.319). `vkfft_metal_launch_offset.patch` binds
a launch's `bufferOffset` as the Metal buffer offset; the batch matches its
members run alone bitwise (1024² x 8 and x 2, 5 steps; in
`test_metal_step.py`, 1024² x 2, x 3 under Yoshida, 1024x2048 x 2, 2 steps).

**Floor.** 2048² x 1 stays at 1.40x: the step must keep A until the
increment is added, so A and the increment, 64 MiB, are both live through
the convolution and the cache keeps neither; main's one field fits. 4096² x 1
(1.09x) is the nonlinear pass's extra 8 B a point at DRAM speed:
128 MiB more read, +0.41 ms measured. 1024² x 1 (1.09x by
`metal_passes.py`, 1.12x by the slope) is the same read, cached:
+0.007 ms nonlinear, +0.008 ms convolution.

Graph kernels, `profile_kernels.py --backends MLX --sizes 2048`, 2 interleaved
rounds: `split_step_fused` 2.299 / 2.269 ms -> 2.478 / 2.499 ms (1.09x, the
add); `linear_step`, the product, unchanged (1.819 / 1.826 -> 1.809 / 1.889).

The native error is now complex64 round-off, like MLX's graph, and the two
differ by chance. A 20-step CNLSE_1d run gives native 0.4-4.7x the graph's
error against complex128 CPU; at 80 steps it is 0.7-1.2x. Main was 0.39-0.82x.
`tests/backends/test_metal_segment.py` therefore bounds the native error by
twice the larger of the graph's error and a floor of two roundings a step
(`ROUND_OFF_FLOOR`).

Commands (`ts -L nlse5-i2-<what> -nf`), trees built with
`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release`:

```bash
python benchmarks/c64_increment.py error --backend MLX --n 128 --path native \
  --tree main=$MAIN --tree patched=$NEW              # then --path graph, --n 256
python benchmarks/c64_increment.py cost --backend MLX --rounds 7 --splitting lie \
  --sizes 256 1024 2048 --batches 1 8 --tree main=$MAIN --tree patched=$NEW
python benchmarks/c64_increment.py cost --backend MLX --rounds 7 --solver CNLSE \
  --sizes 1024 --batches 1 --tree main=$MAIN --tree patched=$NEW
python benchmarks/c64_increment.py cost --backend MLX --rounds 7 \
  --sizes 4096 --batches 1 --tree main=$MAIN --tree patched=$NEW
python benchmarks/profile_kernels.py --backends MLX --sizes 2048   # in each tree
python benchmarks/metal_passes.py --json --steps 60 --sizes 1024 2048 \
  --batches 1 2 8                     # in each tree, alternated, 7 rounds
python benchmarks/metal_passes.py --json --steps 60 --coalesced 16 --batches 1 \
  --sizes 1024 1152 1280 1408 1536 1664 1792 1920 2048   # the sweep, 3 rounds
```

### A split step in two fused passes on Metal (2026-12-22)

**A plane of powers of two steps in two passes in place, where that is 5% faster —
deployed** (2026-12-22). VkFFT's convolution moves 80 bytes a point and a step; the two
passes of `native/metal/fused_axis.metal` move 32
([Performance](performance.md#what-a-step-moves)). The columns take
A += IFFTy((R - 1) FFTy A), then the lines A += IFFTx((C - 1) FFTx A), R and C the
propagator's two factors; the last add takes the Kerr interaction with it.
`metal_tuning.setting` times 1 to 16 columns a group against VkFFT's step.

VkFFT's step / the fastest passes, ms a step, `complex64`, a segment of 4 to 300 steps on
MLX's command buffer, median of 7 rounds interleaved in one process, M3 Max, load 12 (512²)
to 5 (4096²):

| step | 512² | 1024² | 2048² | 4096² |
|---|---|---|---|---|
| linear | 0.037 / 0.032 (1.17x) | 0.143 / 0.108 (1.32x) | 0.844 / 0.407 (2.07x) | 4.457 / 2.219 (2.01x) |
| Kerr | 0.031 / 0.032 (0.98x) | 0.137 / 0.107 (1.28x) | 0.843 / 0.404 (2.09x) | 4.445 / 2.208 (2.01x) |
| chi table | 0.043 / 0.043 (0.98x) | 0.164 / 0.163 (1.01x) | 0.845 / 0.623 (1.36x) | 4.442 / 3.065 (1.45x) |
| non-local | 0.063 / 0.068 (0.93x) | 0.257 / 0.229 (1.12x) | 1.476 / 1.054 (1.40x) | 7.936 / 6.098 (1.30x) |
| coupled pair | 0.066 / 0.056 (1.18x) | 0.362 / 0.243 (1.49x) | 2.529 / 1.284 (1.97x) | 11.459 / 5.901 (1.94x) |
| 2 fields | 0.069 / 0.049 (1.39x) | 0.296 / 0.201 (1.47x) | 1.819 / 0.895 (2.03x) | 8.872 / 4.499 (1.97x) |
| 8 fields | 0.317 / 0.168 (1.89x) | 1.630 / 0.816 (2.00x) | 7.371 / 3.786 (1.95x) | not run |

The passes take 4 columns a group at 1024² and 2048² (8 columns within 4% for one field at
1024²) and 2 at 4096².
A chi table, a non-local response and a pair keep their interaction in a pass of its own
(a scalar non-local run no longer does, [below](#non-local-steps-in-passes-of-one-axis-on-metal-2026-12-23)).
The tuner races linear steps only, so at 512² it may take the passes for a Kerr run that
gains nothing. A whole `NLSE` Lie step through `out_field` went
from 0.168, 0.748 and 4.30 ms to 0.124, 0.400 and 2.13 at 1024², 2048² and 4096² (median of
5 rounds, before the change of constants below).

**The norm.** Change of the norm after 2000 lossless Lie steps of a Gaussian with 10%
noise, at most 0.01 rad of Kerr phase a step, in units of 1e-5: VkFFT / the passes with
constants rounded to the nearest / as deployed:

| grid | no interaction | Kerr |
|---|---|---|
| 512² | -1.0 / -1.7 / -0.5 | -2.2 / -8.5 / -2.6 |
| 1024² | -1.1 / -2.0 / -0.2 | -2.6 / -9.3 / -0.9 |
| 2048² | -1.5 / -1.9 / -0.4 | -3.9 / -8.0 / -1.7 |
| 4096² | -1.9 / -1.6 / +0.1 | -4.9 / -6.5 / +0.4 |

cos(π/4) and cos(π/8) both round down in float32, and the forward and the inverse
transform took the same float: each pass lost 2e-7 to 3e-7 of the norm. The inverse now
takes the float above, and the three twiddles of a radix-16 stage come from the table, not
from products of one. The CPU's transform had the same fault ([Twiddles that keep the
norm](#twiddles-that-keep-the-norm-2026-12-22)).

**What the passes needed**, ms a pass, median of 5 rounds, without it and with it:

- `fma` written out in the complex product: the line pass at 4096² 1.65 to 1.19, the column
  pass at 1024² 0.069 to 0.058.
- One pipeline per number of nonlinear lengths a line pass takes, not a loop to a count read
  at run time: 0.063 to 0.057 at 1024².
- The loss compiled out where alpha is 0: 0.057 to 0.050 at 1024², 1.19 to 0.91 at 4096².
- (C - 1) / nx filled once a run by a kernel of its own: the product in the line pass cost
  25% of it at 1024².
- One compute encoder for a whole run: one a step cost 10 µs more at 1024².

**The tuner times each setting over 8 passes, not 2.** With another process on the GPU, 2
passes picked a setting 12 to 50% slower in 8 of 20 tunings. A tuning takes 0.26, 1.0 and
4.7 s at 1024², 2048² and 4096².

**Not taken:** lines (`NLSE_1d`, 23 to 41 µs a step, mostly launch), volumes, RK4,
`complex64` planes with an axis under 32 or over 4096 points, a full propagator. The
passes lose to VkFFT on a 4096 x 32 plane (0.51x): the tuner keeps VkFFT there.

The scripts were not kept.

### RK4 in passes of one axis on Metal (2026-12-22)

**Problem.** MLX's RK4 step took 1.67 times OpenCL's at 2048². It applied the
full propagator at each of its four stages by VkFFT, where OpenCL and CUPY
transform one axis a pass and join a stage's last pass to the next one's first.

**Change.** The same scheme on the Metal step's fused columns: 4n + 1 passes for
n steps between callbacks. It does not win everywhere, so at a grid's first
local RK4 run the tuner times it on each column count and takes the fastest
where it is 5% faster than the full operator (`metal_tuning.rk4_setting`).

**Its own columns.** The first version ran RK4 on the split step's column count.
The tuner's timing on each count, ms a step, lone planes (a group of `c` columns
fits up to 8192 points; bold: the split step's):

| grid | 1 | 2 | 4 | 8 | full operator |
|---|---|---|---|---|---|
| 1024² | 1.134 | 1.083 | **0.998** | 1.013 | 0.88–0.91 |
| 2048² | 5.241 | 4.099 | **4.158** | | 5.41–5.44 |
| 4096² | 19.52 | **24.36** | | | 28.82–28.84 |

At 4096² the split step's 2 columns cost RK4 25%, and one later race kept the
full operator there.

**Numbers**, `complex64`, a lossy saturable medium, M3 Max, ms a step: medians of
8 whole runs (100, 30, 8 and 30 steps), interleaved in one process (bold: what the
tuner picked; the ratio is its pick's to the full operator):

| grid | full operator | on the split step's columns | on its own | ratio | the race, once |
|---|---|---|---|---|---|
| 1024² | **0.984** | 1.026 (4) | | 1 | 0.8 s |
| 2048² | 5.769 | 4.343 (4) | **4.240** (2) | 0.73 | 2.3 s |
| 4096² | 31.13 | 26.48 (2) | **20.97** (1) | 0.67 | 8.0 s |
| 4 of 1024² | 5.136 | **3.878** (8) | the same | 0.76 | 0.8 s |

`roofline.py`'s 1024² row read 0.95 ms here against 0.84 on the tree before, on the
full operator both: with VkFFT's `coalescedMemory` set alike the two trees take the
same time (8 B: 0.92 and 0.93 ms; 32 B: 0.90 and 0.90, medians of 4 processes). The
split step's race, which sets it, is within 7% between 8 and 32 B at 1024², and RK4
orders the sizes as Lie does at 2048² and 4096²: no race of its own.

### Non-local steps in passes of one axis on Metal (2026-12-23)

**A scalar non-local split run smooths its intensity inside the fused passes: deployed.**
Its step was the two passes of the linear sub-step, then a real transform pair by VkFFT for
the smoothing and a pass for the interaction, 106 bytes a point. Now `intensity_pass` ends a
linear sub-step and writes the half spectrum of |A|² along the same axis, `smooth_pass`
takes it along the other one with the response between its two transforms, and
`nonlocal_pass` inverts it, applies the interaction and begins the next sub-step: 48 bytes.
The next interaction takes the other axis, so each of a sub-step's two transforms shares its
pass with an interaction. Two lengths that meet (Strang's halves) are one where the medium allows it, else one smoothing apart.

ms a step, `complex64`, lossy saturable medium (its Strang halves stay apart), no
potential, whole `out_field` runs, M3 Max; each cell the medians of two processes of 5
rounds, the four processes in the order main, branch, branch, main; OpenCL alternated with
MLX in each, as the reference:

| grid | step | before | after | after / before | MLX / OpenCL before | after |
|---|---|---|---|---|---|---|
| 256² | Lie | 0.043, 0.041 | 0.039, 0.037 | 0.89 | 1.10, 1.00 | 0.97, 0.91 |
| 256² | Strang | 0.070, 0.074 | 0.056, 0.059 | 0.80 | 1.08, 1.07 | 0.85, 0.88 |
| 512² | Lie | 0.078, 0.077 | 0.060, 0.060 | 0.77 | 1.12, 1.09 | 0.86, 0.84 |
| 512² | Strang | 0.121, 0.120 | 0.089, 0.091 | 0.75 | 1.07, 1.07 | 0.81, 0.82 |
| 1024² | Lie | 0.230, 0.233 | 0.234, 0.233 | 1.01 | 1.10, 1.11 | 1.13, 1.12 |
| 1024² | Strang | 0.342, 0.375 | 0.330, 0.331 | 0.92 | 1.08, 1.15 | 1.03, 1.03 |
| 2048² | Lie | 0.907, 0.980 | 0.924, 0.994 | 1.02 | 1.03, 1.04 | 1.05, 1.07 |
| 2048² | Strang | 1.403, 1.613 | 1.295, 1.446 | 0.91 | 1.06, 1.15 | 0.97, 1.02 |
| 4096² | Lie | 5.99, 6.36 | 4.61, 4.86 | 0.77 | 1.20, 1.22 | 0.91, 0.93 |
| 4096² | Strang | 9.67, 10.81 | 6.76, 7.37 | 0.69 | 1.21, 1.29 | 0.84, 0.86 |
| 8 of 256² | Lie | 0.110, 0.119 | 0.118, 0.117 | 1.03 | 1.26, 1.34 | 1.35, 1.34 |
| 8 of 256² | Strang | 0.176, 0.174 | 0.154, 0.153 | 0.88 | 1.26, 1.23 | 1.08, 1.08 |
| 8 of 512² | Lie | 0.367, 0.376 | 0.335, 0.353 | 0.93 | 1.34, 1.31 | 1.23, 1.24 |
| 8 of 512² | Strang | 0.568, 0.602 | 0.471, 0.510 | 0.84 | 1.35, 1.38 | 1.13, 1.15 |
| 8 of 1024² | Lie | 2.08, 2.22 | 1.66, 1.92 | 0.83 | 1.47, 1.39 | 1.19, 1.17 |
| 8 of 1024² | Strang | 3.40, 3.56 | 2.41, 2.66 | 0.73 | 1.55, 1.46 | 1.10, 0.95 |

A Lie step of one 1024² or 2048² field, or of 8 of 256², takes as long as before: 1 to 3%
more, less than two processes differ by. There the bytes saved are worth little, and each
real intensity takes a complex transform where VkFFT's was real.

**A column count of its own.** The two passes of a local step and these three do not want
the same columns a group. ms a Lie step by columns, 0 being VkFFT's step, the mean of two
processes' medians:

| grid | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 256² | 0.043 | 0.043 | 0.038 | 0.039 | 0.038 | 0.039 |
| 512² | 0.076 | 0.079 | 0.069 | 0.070 | 0.063 | 0.060 |
| 1024² | 0.274 | 0.283 | 0.258 | 0.238 | 0.233 | - |
| 2048² | 1.34 | 1.07 | 0.97 | 0.92 | - | - |
| 4096² | 9.76 | 4.71 | 4.57 | - | - | - |
| 8 of 256² | 0.125 | 0.174 | 0.132 | 0.126 | 0.118 | 0.118 |
| 8 of 512² | 0.445 | 0.453 | 0.445 | 0.404 | 0.381 | 0.327 |
| 8 of 1024² | 2.819 | 2.037 | 2.003 | 1.818 | 1.639 | - |

So the first scalar non-local run of a grid times them (`metal_tuning.nonlocal_setting`), as
RK4's does, against VkFFT's step. It times a lossless Lie step, for a Strang run or a lossy
medium too: on the count Lie picks, Strang took a similar share of VkFFT's time in these runs
(0.50 against Lie's 0.47 at 4096², 0.87 against 0.85 at 1024²).

**Not tried:** two real lines in one complex transform. Coupled and RK4 non-local runs keep
VkFFT's smoothing.

### MLX: two solved half steps are not compiled together (2026-12-22)

A coupled Strang step whose loss varies over the grid holds two of the solved
lossy steps. `mx.compile` fused them into one graph and raised `IndexError:
unordered_map::at: key not found` at the first run (MLX 0.32.0,
[mlx#3165](https://github.com/ml-explore/mlx/issues/3165)). The half step is
compiled alone there and the step around it is not; every other step keeps its
one graph.

### MLX: the coupled graph step in one top-level body (2026-12-09)

`_make_split_step_coupled` (`NLSE/kernels/mlx_kernels.py`) lost its nested closures: one
top-level body takes the values it uses, and the step's constants have names. The graph
MLX builds is the same, and so is the step time: new over base between 0.998 and 1.019,
the largest at 1024², where one side's repetitions spread by a factor of 2.

Configuration: M3 Max, MLX, `complex64`, two coupled fields, base `3f8a5db8` against
`b4531dee`, both factories in one process (the base's read from git and run in the new
module's namespace), 9 repetitions of 20 chained steps evaluated once, every (grid,
variant, side) once per repetition in a shuffled order, medians in ms a step; spread is
a side's slowest repetition over its fastest. One job on the machine, through the job queue.

| grid | splitting | V | Rabi | base ms | new ms | new/base | spread base | spread new |
|---|---|---|---|---|---|---|---|---|
| 1024² | LIE | False | False | 1.211 | 1.223 | 1.010 | 1.69 | 2.13 |
| 1024² | LIE | False | True | 1.333 | 1.335 | 1.001 | 1.53 | 1.44 |
| 1024² | LIE | True | False | 1.241 | 1.242 | 1.001 | 1.61 | 2.23 |
| 1024² | LIE | True | True | 1.354 | 1.357 | 1.002 | 1.41 | 1.58 |
| 1024² | STRANG | False | False | 1.524 | 1.554 | 1.019 | 1.56 | 2.07 |
| 1024² | STRANG | True | False | 1.740 | 1.762 | 1.012 | 1.02 | 1.56 |
| 2048² | LIE | False | False | 5.424 | 5.433 | 1.002 | 1.11 | 1.09 |
| 2048² | LIE | False | True | 5.962 | 5.969 | 1.001 | 1.03 | 1.04 |
| 2048² | LIE | True | False | 5.512 | 5.521 | 1.002 | 1.03 | 1.03 |
| 2048² | LIE | True | True | 6.045 | 6.043 | 1.000 | 1.01 | 1.02 |
| 2048² | STRANG | False | False | 7.085 | 7.077 | 0.999 | 1.02 | 1.02 |
| 2048² | STRANG | True | False | 7.722 | 7.711 | 0.998 | 1.02 | 1.03 |
| 4096² | LIE | False | False | 22.052 | 22.031 | 0.999 | 1.02 | 1.01 |
| 4096² | LIE | False | True | 24.213 | 24.252 | 1.002 | 1.01 | 1.09 |
| 4096² | LIE | True | False | 22.431 | 22.430 | 1.000 | 1.01 | 1.02 |
| 4096² | LIE | True | True | 24.567 | 24.600 | 1.001 | 1.02 | 1.01 |
| 4096² | STRANG | False | False | 28.961 | 28.946 | 0.999 | 1.00 | 1.03 |
| 4096² | STRANG | True | False | 31.525 | 31.507 | 0.999 | 1.01 | 1.01 |


**A callback run's memory (2026-12-18).** With a callback or an excitation
and no `steps_ahead`, `_step_whole` takes one step a run and nothing evaluates
the field unless the callback reads it: each run's output is one more lazy
node on the last, kept to the end. A 2D run with a callback that does nothing
(M3 Max, complex64, Lie; peak resident memory over a 200-step warm-up's and
time a step, 3 rounds), the field given to `mx.async_eval` every N runs:

| grid, steps | path | never | N = 1 | N = 4 | N = 16 |
|---|---|---|---|---|---|
| 256², 20000 | libnlse_metal | +811 MiB, 85 us | +4, 103 | +22, 74 | +88, 77 |
| 256², 20000 | MLX graph | +108, 59 | +2 to 5, 59 to 65 | | +3, 48 |
| 1024², 4000 | libnlse_metal | +60, 170 | +24, 207 | +26, 164 | +93, 152 |
| 2048², 1000 | libnlse_metal | +64, 1236 to 1487 | +64, 1647 to 1834 | +64, 1340 to 1448 | +64, 1260 to 1369 |

A callback that reads the field never grew (+1 to 3 MiB) and its step does not
change (256² 318 to 339 us against 355 at N = 1, 1024² 515 to 526 against 509
to 515, 2048² 2491 to 2982 against 2496 to 2629). `run.LAZY_RUNS = 16`:
`Backend.start_evaluation` (`mx.async_eval` on MLX, nothing elsewhere) every 16
runs, 10% less time a step at 256² and 1024² and nothing past the spread at
2048²; every run would cost 21 to 33%. The 16 is measured on this machine, not
tuned. `tests/backends/test_mlx_callback_memory.py` bounds the peak at 256²
(300 MiB native, 40 on the graph: +697 and +66 before, +87 and +4 after). This
is the run "Open" held as 3.3 KB a step of resident memory.

## CUDA (CuPy)

Not measured on the Mac this file is otherwise written from — CuPy is not
installed there. The backend uses raw cuFFT plans and hand-written CUDA C
kernels (`kernels/cuda_source/kernels.cu`), not the VkFFT plans and
`cupy.fuse` kernels this section used to describe, and captures a step into a
CUDA graph. Entries below say which machine they were run on.

**Deployed: the propagator applied from a cuFFT store callback.** RTX 3050,
CUDA 13.3, CuPy 14.1.1. A split step touched the field four times — the
transform pair, the propagator multiply, the nonlinear step — and cuFFT will
run a store callback as it writes each element of a transform's output. The
multiply moves there: the pass that read the field, read the propagator and
wrote the field back becomes one extra read inside a write that was already
happening. Of the ~104 bytes per grid point a step moved, 24 were that pass and
16 of them are gone.

`benchmarks/propagator_fusion.py`, per-step cost from the 20→220 step slope,
sides interleaved, noise measured as how far a side moved between rounds:

| grid | unfused | fused | gain | noise |
|---|---|---|---|---|
| 256² | 0.020 ms | 0.018 ms | 1.12x | 15.3% |
| 512² | 0.125 ms | 0.106 ms | **1.19x** | 3.8% |
| 1024² | 0.556 ms | 0.482 ms | **1.15x** | 2.0% |
| 2048² | 2.269 ms | 1.969 ms | **1.15x** | 1.1% |

Also 1.13x for RK4 (512², 1024²) and 1.17x for CNLSE. The 256² cell is inside
its own noise and claims nothing: at that size the step is launch-bound, which
is what the CUDA graph already fixed. The isolated linear step — transform,
multiply, transform — moves 1.19–1.21x at 512²–2048², so the step-level number
is most of the kernel-level one rather than a fraction of it.

**Confirmed by the other tool** (2026-08-01), by accident: a
`profile_backends.py --baseline main` run against a *stale* local `main` —
one that predated the merge — measured the whole merge rather than the branch
it was pointed at, and returned 0.85x at 512² split_step and 0.89x for RK4
against 0.9–1.2% scatter. That is 1.18x and 1.12x, which is the table above
reproduced end to end by an independent tool, and 1.00x at 256², which is the
launch-bound cell claiming nothing again. Re-run against a current `main` the
same comparison is 1.00x on every CUPY cell to within 0.7%.

**Four things had to be true, and the fourth is the design.** (1) The callback
machinery has to be reachable: CuPy's *legacy* callbacks are not, on this
machine or any pip-installed CuPy — they compile with nvcc against the static
cuFFT and the wheels ship no `cufft.h`. The `cb_ver="jit"` route needs only
nvrtc and nvJitLink, both present, and is what is used. (2) The result agrees
with the separate multiply *bit for bit*, not to a tolerance, on every solver
and method (at most grid sizes: the nonlinear callback's entry below lists the
exceptions). (3) A callback plan captures into a CUDA graph and replays, so the
fusion and the graph compose rather than exclude each other. (4) **cuFFT binds
the callback's argument when the plan is created, and no propagator lives that
long** — an adaptive step rebuilds it, Yoshida cycles three, the solver's cache
hands back a different array whenever the step length changes. Bound directly,
every one of those costs a plan: nvrtc, nvJitLink and cuFFT planning, tens of
milliseconds, against a step of one. So the callback is handed a pointer to a
16-byte block that points at the propagator, and the plan is built once per
(shape, dtype) for the whole run. The block is rewritten by a one-thread kernel
rather than a host copy, because a Yoshida step changes propagator part way
through and a pageable host copy during a graph capture is not allowed.

Two plans, not one: a callback fires in both directions, so a plan that applied
the propagator on the way out would apply it again on the way back. The second
plan measured no extra workspace at 2048².

**What it does not cover.** CuPy reaches the callback machinery for
multi-dimensional plans only — its 1D path raises `AttributeError` on
`cb_load_aux_arr` inside `get_fft_plan`, a CuPy bug rather than a cuFFT limit —
so `NLSE_1d` and `CNLSE_1d` keep the separate multiply. Everything reports
whether it fused rather than assuming, and a run that cannot fuse loses the
pass and nothing else.

[`benchmarks/cufft_callback_probe.py`](https://github.com/taladjidi/NLSE/blob/0f03ad7ddf4b7344d30d8a12d4a8cb1388440283/benchmarks/cufft_callback_probe.py)
asked whether this was possible before any
of it was written; it is deleted rather than left to claim the question is
still open. Its four questions are the four answered above.

**Deployed: the kernels are built without `--use_fast_math`.** RTX 3050, CUDA
13.3, CuPy 14.2.0. The flag turns `sincosf` into `__sincosf`, which is accurate
on [-pi, pi] only
([CUDA Programming Guide, 5.6.9](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#use-fast-math-effect)).
`nl_prop` with a pure potential returns `exp(i V)`: over a million phases in
[-1e3, 1e3] rad its largest error was 1.36e-4 with the flag and 9.3e-8 without
(`tests/backends/test_cuda_phase_accuracy.py`).

It bought no speed. Two campaigns, both sides interleaved, complex64:

| case | with the flag | without | ratio |
|---|---|---|---|
| split step and RK4, 1024² and 2048² | — | — | 0.999 to 1.002 |
| NLSE split step, 2048², `V` set | 15.585 ms | 15.583 ms | 1.000 |
| NLSE RK4, 2048², `V` set | 18.405 ms | 18.480 ms | 1.004 |
| CNLSE split step, 1024², `omega` set | 3.788 ms | 3.791 ms | 1.001 |

The last three rows are medians of 7 pairs of 100 asked steps, each cut by the
step limit, so a row is comparable with itself only. RK4 was slower without the
flag in 7 pairs of 7, by 0.4%: under the 1.1% this box resolves at 2048², and
the price of a phase that is right.

**Deployed: the nonlinear step applied from the inverse transform's store
callback** (2026-11-27). RTX 3050 8 GB, driver 620.70.06, CuPy 14.2.0, CUDA
runtime 13.2, cuFFT 12.3.0. The other pass a split step made outside its
transforms is gone: `square_mod_nl_prop` runs as cuFFT writes each element of
the inverse transform. `NLSE` and `GPE`, 2D, local, every splitting. The
formula lives once, `nlse_nonlinear_element` in
`kernels/cuda_source/nonlinear_step.cuh`, and is compiled into the kernels and
into the callback.

Per step in ms, lie, complex64, lossless, no potential. One process, the three
sides rotating, slope between 20 and 220 steps, median of 6 rounds; "spread" is
the widest side's max minus min over its median:

:::{figure} img/charts/cupy-store-callback.svg
:alt: Bar chart of the table below: milliseconds a step with no callback, the propagator callback and both, and the two gains, per grid.

RTX 3050, Lie, complex64, lossless, median of 6 rounds.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-store-callback -->

| grid | no callback | propagator | both | both / none | both / propagator | spread |
|---|---|---|---|---|---|---|
| 256² | 0.021 | 0.020 | 0.023 | 0.89x | 0.89x | 15.7% |
| 512² | 0.138 | 0.120 | 0.102 | **1.36x** | 1.18x | 2.4% |
| 1024² | 0.559 | 0.481 | 0.405 | **1.38x** | 1.19x | 2.9% |
| 2048² | 2.294 | 1.975 | 1.658 | **1.38x** | 1.19x | 0.4% |
| 1280² | 0.953 | 0.833 | 0.714 | 1.34x | 1.17x | 4.2% |
| 1536² | 1.366 | 1.192 | 1.019 | 1.34x | 1.17x | 0.4% |
| 2560² | 4.409 | 3.981 | 3.548 | 1.24x | 1.12x | 0.6% |
| 3000² | 6.194 | 5.544 | 4.936 | 1.25x | 1.12x | 0.9% |
| 3072² | 5.588 | 4.871 | 4.168 | 1.34x | 1.17x | 0.3% |

</details>

Propagator callback → both, other cells (same method, two sides): lossy
1024² 0.480 → 0.405 and 2048² 1.946 → 1.629 (1.19x); lossy with a real `V`
0.503 → 0.432 and 2.014 → 1.715 (1.16x, 1.17x); 1024×2048 0.950 → 0.793
(1.20x); 4096² 12.95 → 11.88 (1.09x, the first side ranging 12.6 to 15.9);
complex128 4.152 → 4.168 at 1024² and 16.79 → 16.81 at 2048² (1.00x: 8.6 times
the complex64 step for twice the bytes, so traffic is not what binds it).

Where the bytes go, 1024² (`ncu --set full`, 8 steps after 5 warm ones, the
CUDA graph replaced by a plain loop so that `ncu` sees each launch; DRAM bytes
per grid point):

| | kernel | per step | ms | read | written |
|---|---|---|---|---|---|
| before | `regular_fft` (first pass of a transform) | 2 | 0.100 | 8.0 | 8.0 |
| | `vector_fft` (inverse, last pass) | 1 | 0.081 | 8.0 | 7.8 |
| | forward last pass, propagator callback | 1 | 0.124 | 16.0 | 7.9 |
| | `square_mod_nl_prop` | 1 | 0.082 | 8.0 | 7.9 |
| | **step** | | 0.487 | | **87.6 in all** |
| after | `regular_fft` | 2 | 0.100 | 8.0 | 7.9 |
| | forward last pass, propagator callback | 1 | 0.124 | 16.0 | 7.9 |
| | inverse last pass, nonlinear callback | 1 | 0.087 | 8.0 | 7.8 |
| | **step** | | 0.411 | | **71.6 in all** |

88 bytes per point become 72, and the inverse transform's last pass carries
the nonlinear step for 0.006 ms more than it cost alone. Against the 208 GB/s
this card streams, the untraced step moves 191 GB/s before and 185 after at
1024² (92% and 89%), 187 and 182 at 2048² (90% and 87%): it was at the ceiling
and still is, with fewer bytes to move.

**The callback calls the step out of line, and nothing else separates a gain
from a loss.** Inlined, the first implementation ran at 0.84x of the
propagator callback alone (0.499 → 0.594 ms at 1024²). cuFFT's callback kernel
holds sixteen elements per thread, and with the whole formula inlined they no
longer fit in registers. `ncu` on that one kernel, inlined against out of line:

| | inlined | out of line |
|---|---|---|
| registers per thread | 80 | 56 |
| local-memory store requests per launch | 933 888 | 0 |
| local-memory load requests per launch | 98 304 | 0 |
| DRAM written | 37.9 MB (36 B/pt) | 8.2 MB (7.8 B/pt) |
| duration | 266 µs | 87 µs |

The cost is in what is compiled, not in what runs. On a scratch tree, same
cell, propagator callback → both: an early return for `alpha == 0`, or the
exponential, the square root or the loss iteration removed one at a time,
stayed at 0.83 to 0.84x; only the square root left, 1.19x; the exponential or
the loss iteration alone, 0.83x; `__forceinline__` on the helpers, no change;
`__noinline__` on the step, 1.18x. The prototype had gained because its
formula was shorter, and its 20 to 26% loss at 1280, 1536, 2560, 3000 and 3072
points was this same spill: the table above has none.
`tests/backends/test_kernel_templating.py` pins the `__noinline__`, which no
test can time.

**Bit for bit, where cuFFT plans the same transform.** 36 runs at 256² (lie,
strang, yoshida; no, real and complex `V`; lossless and lossy; both widths)
are identical to the commit before, with callbacks on and with
`NLSE_FUSE_PROPAGATOR=0` (a variable removed since). Against the unfused path the callbacks are identical
at 100, 243, 1000, 1009, 1280, 1536, 2187, 3125 and 4096 points. At 2560,
3000, 3072 and 3600 a plan that carries a callback is another cuFFT plan, and
every element differs by rounding: 2e-7 of the peak after one complex64 step,
4e-15 after seven complex128 ones. The propagator callback did that already,
so claim (2) of its entry above holds at the other sizes only.

**What it does not cover.** 256² loses 3 µs a step, twice in two campaigns and
inside that cell's spread; not explained. 1D and 3D runs, non-local ones (the
response is applied between the transform and the step), the coupled solvers
and RK4 keep the kernel.

Reproduce none against both with `benchmarks/propagator_fusion.py`. The
three-way table, the `ncu` tables and the bitwise runs came from scripts not
kept.

**Deployed: the forward callback builds the propagator from one factor per
axis.** RTX 3050, CUDA 13.3, CuPy 14.2.0. The dispersion operator of `NLSE`
and `GPE` is one term in `kx` plus one in `ky`, so the propagator is a product
`rows[iy] * columns[ix]`. The forward transform's store callback read it from
a grid-sized array, 8 bytes per point in complex64; it now reads two vectors
that stay in cache and multiplies them. The solver checks that the operator is
such a sum (to 1e-12 of its largest element; NLSE's and GPE's are within
3e-16) and hands the factors over only for the very array the kernel would
otherwise read, found by identity. In any doubt the callback reads the array,
as before.

DRAM bytes per point per step (`ncu --set full`, 10 steps after the warm
ones, plain loop), full array → factors: 73.2 → 65.2 at 1024², 73.5 → 65.7 at
2048², 74.9 → 67.0 at 4096² in complex64; 147.5 → 131.7 at 2048² in
complex128. At 2048² the forward last pass reads 12.0 → 8.1 bytes per point
and takes 0.409 → 0.375 ms.

Per step, untraced, complex64, lie, lossless, the two sides interleaved in
one process over 12 rounds, from the 20→220 step slope (a script not kept):

| grid | full array | factors | ratio | spread | of 208 GB/s |
|---|---|---|---|---|---|
| 1024² | 0.404 | 0.388 | **1.04x** | 8.5% | 91% → 85% |
| 2048² | 1.639 | 1.562 | **1.05x** | 1.1% | 90% → 85% |
| 4096² | 9.042 | 8.675 | **1.04x** | 2.2% | 67% → 62% |

Other cells: 512² 0.089 → 0.081 (1.10x, spread 8.8%), 256² 0.023 → 0.026
(0.90x, 7.4%). complex128 4.168 → 4.233 at 1024², 16.762 → 17.002 at 2048²,
72.69 → 74.93 at 4096² (0.98x, 0.99x, 0.97x; spreads 2.2%, 1.1%, 11.3%): 16
bytes fewer per point and no faster, because that step moves 37 GB/s, 18% of
what the card streams. Arithmetic binds it, and the callback now does a
second complex multiply. One path at every size and width, as for the
callbacks above: the typical runs, 1024² to 4096² in complex64, gain 4 to 5%.

A tenth fewer bytes buys half as much time: the step was at 90% of the memory
peak and is at 85%. A 32-bit divide for the row index, in place of the 64-bit
one, changed nothing (1.04x and 1.04x, then 1.02x and 1.05x, at 1024² and
2048², against 1.02x and 1.05x without; 0.98x and 0.99x in complex128):
rejected.

Not bit for bit: the product of two factors rounds differently from the
exponential of the sum. Against the full array after 220 steps, 8e-6 of
max|A| in complex64 and 1.4e-14 in complex128.
`tests/backends/test_fft_propagator_fusion.py` holds the callback against the
full array, and `tests/solvers/test_nonlinear_in_transform.py` the factors
against a closed form.

**4096² is not at the ceiling, and the gap is inside cuFFT.** The step moves
130 GB/s there, 62% of the peak, against 85% at 1024² and 2048². In the `ncu`
table the first pass of each transform (`regular_fft`) takes 2.89 ms for 16.6
bytes per point, 96 GB/s, where the same pass runs at 161 GB/s at 2048²; the
last pass with its callback runs at 188 GB/s. Two launches a step: 5.8 of its
8.9 ms.

That pass is the transform down the columns, the strided axis, and its cost
follows the length of a column, not the stride between its elements. Each axis
alone, in place, complex64, ns per point (RTX 3050, CuPy 14.2.0, best of 8
rounds of 20 transforms, a script not kept):

| rows x columns | both axes | along rows | down columns |
|---|---|---|---|
| 1024 x 1024 | 0.173 | 0.079 | 0.095 |
| 2048 x 2048 | 0.176 | 0.077 | 0.097 |
| 2048 x 4096 | 0.177 | 0.077 | 0.100 |
| 2048 x 8192 | 0.177 | 0.077 | 0.100 |
| 4096 x 2048 | 0.238 | 0.077 | 0.161 |
| 4096 x 4096 | 0.242 | 0.077 | 0.166 |
| 8192 x 2048 | 0.349 | 0.077 | 0.272 |

A row costs the same at every length. A column of 4096 costs 1.7 times a
column of 2048 whether its elements are 16 or 32 KiB apart.

**Rejected: padding the rows at 4096².** The same transform inside rows padded
by 1 to 512 columns (cuFFT's advanced layout, `inembed`), so that the stride
is no longer a power of two: 0.250 to 0.263 ns per point against 0.240
unpadded (a script not kept). The stride was not the cause.

**Rejected: a transposed layout at 4096².** Transforming rows, transposing and
transforming rows again would replace the pass down the columns, 0.166 ns per
point, by a pass along rows, 0.077, plus one transposing copy. That copy takes
0.157 ns per point (`cp.copyto(out, a.T)`), more than the
0.089 it would save. Nothing in cuFFT's interface reaches the column pass
itself.

**Deployed: the Rabi coupling inside the fused coupled kernels**
(2026-11-28). RTX 3050 8 GB, driver 620.70.06, CuPy 14.2.0, CUDA runtime
13.2, cuFFT 12.3.0; pyopencl 2026.1.5 on the same card. With `omega` set, the
fused coupled split step rotated the components afterwards in a launch of
its own (`rabi_coupling_interleaved`, Lie) or through `_take_components`
copies on each side (Strang), and `CNLSE` kept RK4 off the whole-stage
kernels. `coupled_nl_prop_c` now takes the rotation's cosine and sine and a
`RabiPlacement` (`kernels/templating.py`, rendered as `#define RABI_*` ahead
of the source): before the nonlinear step to open a Strang step, after it to
close a Lie or Strang one. `coupled_rk4_stage_c` adds `-1j * omega/2` times
the other component to each slope. OpenCL and MLX keep their kernels and
rotate the interleaved field around a Strang step: OpenCL in place, MLX
restacking it. (Since 2026-11-29 OpenCL rotates inside its own coupled
kernel: "Typed scalar arguments" under OpenCL.)

`CNLSE`, complex64, `omega` = 1e4 rad/m, lossless, no potential, the
benchmark field (`benchmarks/profile_backends.py`, `step_for` step). One
process, base and patched trees side by side, the order alternating over 8
rounds; per step from the 10→60 step slope, median of the per-round values,
[min, max] of the per-round gain (a script not kept):

:::{figure} img/charts/rabi-coupled.svg
:alt: Bar chart of the table below: milliseconds a step before and after and the gain with its range, per backend, scheme and grid.

CNLSE with omega = 1e4 rad/m, complex64, RTX 3050 (CUPY, and CL on the same card), 8 alternating rounds: before hatched, after solid; the gain's error bar is the [min, max] of the rounds. Lie at 4096² on CUPY and Strang at 4096² on CL vary more between rounds than they gain and claim nothing.
:::

<details>
<summary>The numbers</summary>

<!-- chart: rabi-coupled -->

| backend, scheme | grid | before | after | gain [range] |
|---|---|---|---|---|
| CUPY, Strang | 1024² | 2.096 ms | 1.114 ms | **1.88x** [1.80, 1.89] |
| CUPY, Strang | 2048² | 8.611 ms | 4.560 ms | **1.89x** [1.55, 2.02] |
| CUPY, Strang | 4096² | 41.36 ms | 22.68 ms | **1.85x** [1.74, 2.03] |
| CUPY, Lie | 1024² | 1.113 ms | 0.950 ms | **1.17x** [1.09, 1.18] |
| CUPY, Lie | 2048² | 4.550 ms | 3.902 ms | **1.17x** [1.16, 1.17] |
| CUPY, Lie | 4096² | 24.38 ms | 19.56 ms | 1.21x [0.90, 1.47] |
| CUPY, RK4 | 1024² | 10.95 ms | 4.888 ms | **2.24x** [2.22, 2.25] |
| CUPY, RK4 | 2048² | 43.95 ms | 19.93 ms | **2.21x** [2.20, 2.21] |
| CUPY, RK4 | 4096² | 198.9 ms | 97.14 ms | **2.01x** [1.86, 2.21] |
| CL, Strang | 1024² | 3.325 ms | 1.666 ms | **2.00x** [1.92, 2.05] |
| CL, Strang | 2048² | 13.57 ms | 8.187 ms | **1.66x** [1.57, 1.68] |
| CL, Strang | 4096² | 66.19 ms | 48.48 ms | 1.24x [0.71, 2.54] |

</details>

In these runs (complex64, lossless, no potential, 60 steps) the CUPY Lie and
Strang outputs and the OpenCL Strang output equal the base's to the bit
(`max_rel_diff` 0 in that script). Only these cases were compared, and
other steps may differ in the last bit: the old CUDA Lie rotation took its
angle from `params[0]`, the step rounded to float32, where the kernel now
rotates by the double `dz`. RK4 differs by 9.3e-7 of the peak, the slope's
sum taken in another order. Lie at 4096² on CUPY and Strang at 4096² on OpenCL vary more
between rounds than they gain and claim nothing. Closed form: a linear
`CNLSE` started in one component keeps `cos²(omega z / 2)` of its power
there; Lie, Strang and RK4 follow it to 1e-5 in complex64 over 200 steps
(`test_a_linear_rabi_run_follows_its_closed_form`). Not measured:
MLX, complex128, a batched `omega` (still the generic path).

**Deployed: the energy rates reduced once per `out_field` call**
(2026-11-28). RTX 3050 8 GB, driver 620.70.06, CuPy 14.2.0, CUDA runtime
13.2. Not a per-step cost: `out_field` sets the step from the field's energy
rates, and each limit reduced them again: `_capped_delta_z` and
`_rk4_max_dz` both for RK4, `_default_delta_z` once more without a given
step, the Yoshida cap once more. The field does not change before the
run starts, so `out_field` reduces once and passes the result down; the
limits still reduce for themselves when called alone.

One reduction, after one warm call, median and [min, max] over 7 rounds of
20 (a script not kept, complex64, the benchmark field):

| solver | 1024² | 2048² | 4096² |
|---|---|---|---|
| `NLSE` | 0.922 [0.920, 0.926] ms | 3.169 [3.165, 3.177] ms | 13.30 [13.28, 13.32] ms |
| `CNLSE` | 9.220 [9.210, 9.269] ms | 42.87 [42.75, 43.13] ms | 172.8 [172.6, 178.1] ms |

A `CNLSE` reduction brings the field back to the host for its per-component
means, hence the tenfold cost. A 10-step RK4 call with a given step, before
and after in one process over 8 alternating rounds (a second script not kept; 2 → 1
reductions counted in each call):

| solver | grid | before | after | gain [range] |
|---|---|---|---|---|
| `NLSE` | 1024² | 34.87 ms | 33.88 ms | 1.03x [1.02, 1.07] |
| `NLSE` | 2048² | 143.5 ms | 140.1 ms | 1.02x [1.02, 1.03] |
| `NLSE` | 4096² | 663.1 ms | 650.2 ms | 1.02x [1.02, 1.02] |
| `CNLSE` | 1024² | 83.38 ms | 74.07 ms | **1.13x** [1.12, 1.18] |
| `CNLSE` | 2048² | 352.0 ms | 313.6 ms | **1.12x** [1.12, 1.13] |

The saving is the one reduction each time: 1.0, 3.4, 12.8 ms and 9.3, 38.4
ms. The per-step cost does not move (0.999 to 1.002x) and the results are
identical. Without a given step or with Yoshida the call saves one reduction
more each; not timed. The cost of the `CNLSE` reduction itself is open.

**Deployed: the propagator left on the device after a run** (2026-11-28).
RTX 3050 8 GB, driver 620.70.06, CuPy 14.2.0, CUDA runtime 13.2. After every
run `_retrieve_arrays_from_gpu` copied `simu.propagator` back to the host, a
grid-sized transfer nothing in the solver reads: the next run builds its own.
`propagator` is now a property that copies the device array back the first
time it is read after a run, once; a solver that is never asked pays nothing.

A 10-step lie call, complex64, `step_for` step, before and after in one
process over 8 alternating rounds (the same script):

| solver | grid | before | after | gain [range] |
|---|---|---|---|---|
| `NLSE` | 1024² | 10.95 ms | 9.58 ms | **1.14x** [1.14, 1.25] |
| `NLSE` | 2048² | 49.26 ms | 41.54 ms | **1.19x** [1.18, 1.19] |
| `NLSE` | 4096² | 212.8 ms | 185.3 ms | **1.15x** [1.14, 1.17] |
| `CNLSE` | 1024² | 30.53 ms | 27.86 ms | 1.10x [1.02, 1.10] |
| `CNLSE` | 2048² | 140.9 ms | 126.5 ms | **1.12x** [1.11, 1.12] |

The per-step cost does not move (0.999 to 1.005x) and the results are
identical. A caller that reads `propagator` after each run pays the transfer
as before, at the read. OpenCL and MLX take the same path; not timed.

**Deployed: a batch runs the raw kernels once per member** (2026-11-29).
A batch whose parameters differ between members went to the `cupy.fuse`
twins in [`kernels/cupy.py`](https://github.com/taladjidi/NLSE/blob/d8980183be6f72d1d4c1292db7ff37229af2f900/NLSE/kernels/cupy.py),
which took the parameters as device arrays. It
now launches the `kernels.cu` kernels once per member with that member's
scalars (`per_member` in `kernels/batching.py`, with the split rules shared
with OpenCL, tested on the host by `tests/backends/test_batching.py`), and the
parameters stay on the host, as on OpenCL. `kernels/cupy.py` is deleted.

Configuration: NVIDIA GeForce RTX 3050 8 GB, driver 620.70.10 (CUDA 13.5),
CUDA runtime 13.2, CuPy 14.2.0, Python 3.12.16, 15 GB host RAM; code at
af67630 against the change, cuFFT callbacks on (the default then, the only
path since). `NLSE` and `CNLSE`, complex64 field of shape (batch, N, N),
one `n2` per member, the rest scalar, no potential. Time per step from the
slope of `out_field` between 10 and 110 steps (5 and 45 at 4096²); both
sides imported in one process and alternated over 3 rounds (4 for `NLSE`
Lie at 4096²); the median is shown, old → new, in ms:

:::{figure} img/charts/cupy-batched.svg
:alt: Bar chart of the table below: milliseconds a step old and new at batches of 4, 8 and 16, per solver, method and grid.

CUPY on an RTX 3050, complex64, median over 3 rounds (4 for NLSE Lie at 4096²): old hatched, new solid; no bar where the old side swapped or did not run. CNLSE Lie at 2048², batch 16, spread 41% between rounds.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-batched -->

| solver, method | N | batch 4 | batch 8 | batch 16 |
|---|---|---|---|---|
| `NLSE` Lie | 1024 | 5.84 → 1.95, **2.99x** | 11.52 → 3.80, **3.03x** | 23.07 → 7.60, **3.04x** |
| `NLSE` Lie | 2048 | 23.33 → 7.86, **2.97x** | 47.07 → 16.39, **2.87x** | 99.0 → 31.7, **3.12x** |
| `NLSE` Lie | 4096 | 101.5 → 39.2, **2.59x** | swaps | old side out of GPU memory |
| `NLSE` RK4 | 1024 | 16.37 → 11.20, **1.46x** | 32.48 → 22.28, **1.46x** | 64.90 → 44.52, **1.46x** |
| `NLSE` RK4 | 2048 | 65.97 → 45.38, **1.45x** | 131.9 → 90.8, **1.45x** | 264.0 → 181.6, **1.45x** |
| `NLSE` RK4 | 4096 | 299.3 → 218.9, **1.37x** | not run | not run |
| `CNLSE` Lie | 1024 | 14.61 → 6.19, **2.36x** | 29.34 → 12.69, **2.31x** | 58.03 → 24.75, **2.34x** |
| `CNLSE` Lie | 2048 | 59.10 → 25.31, **2.34x** | 118.2 → 51.35, **2.30x** | 235.2 → 121.5, 1.94x (41% spread) |
| `CNLSE` Lie | 4096 | swaps (309 → 162, 261% spread) | not run | not run |

</details>

Spread between rounds of the same code 0.1-9.6% where not noted, 24%
(`NLSE` Lie) and 2.2% (RK4) at 4096²; "swaps" is the host paging the two
sides' copies of the batch, which no reading survives. Results agree to
8.2e-6 of the peak (`NLSE`) and 1.4e-5 (`CNLSE`) at the end of a run:
single-precision round-off.

**Rejected: one launch for the whole batch, the parameters per member in
device arrays.** It saves the launches and nothing else, and under the
CUDA graph a launch is cheap: `square_mod_nl_prop` over a complex64 batch
of 4 to 16, B launches against one, replayed 50 times in a graph on the
same card, costs 1.009-1.011x at 1024², 1.002-1.003x at 2048² and 1.001x at
4096². Under the 10% floor; not worth a second kernel set. (It holds for the
raw kernels; the fused-axis passes read per-member constants since 2026-12-03,
below, where the gain was the path, not the launches.)


**Deployed: a propagator shared by a batch of lines applied in one launch**
(2026-12-01). `apply_propagator` launched once per line where the
propagator was one line of the field's length and the field many lines; the
kernel now reads `propagator[idx % P]`, and `batching.wraps` says when one
launch covers the field. 4096 lines of 4096, Lie, callbacks off, the median
of 6 interleaved rounds: 8.995 → 5.204 ms a step, **1.73x**; 8 lines of 4096:
16.8 → 11.7 us. Configuration as in the next entry.

**Deployed: local segments stepped in fused-axis passes** (2026-12-01).
`kernels/cuda_source/fused_axis.cu`, compiled by NVRTC through
`cp.RawModule` like `kernels.cu` rather than as a ctypes library, so it
needs no toolchain and no library per CUDA major beyond CuPy's. One thread
block takes a line of 256 to 4096 points and does a Stockham FFT in shared
memory, each thread holding 2 to 16 points; the line pass transforms the
last axis, applies its propagator factor, transforms back and applies the
nonlinear step and a real potential; the column pass does the same along
the other axis without the nonlinear step. The field stayed transformed
along its last axis between passes (in real space since 2026-12-02, below),
so a 2D step reads and writes it twice and a 1D step once, against four
times through cuFFT and its callbacks.
Lie, Strang and Yoshida share one schedule (`NONLINEAR_SHARES` in
`backends/backend.py`), replayed from a CUDA graph.

The points per thread are timed per device, shape, transformed axes and
potential (`cuda_tuning.py`), once a process and then from the cache, each
candidate as one step captured in a CUDA graph, replayed 20 times. In 1D the
tuned step is also raced against cuFFT's (fft, `apply_propagator`, ifft,
`square_mod_nl_prop`, the 1D plan taking no callback), the faster serving the
shape; 2D is not raced. A run with a potential is timed with one of the
field's shape on both sides (`square_mod_nl_prop_v` on cuFFT's), under its
own entry: it sends 8 lines of 4096 to cuFFT, which the passes win without
one. Race on the card below, us a step, passes against
cuFFT: one line of 256, 3.6 against 6.3; of 1024, 5.5 against 7.2; of 4096,
12.8 against 11.1; 2 lines of 4096, 12.8 against 11.4; 4, 12.9 against
11.9; 8, 13.0 against 13.1. So 1, 2 and 4 lines of 4096 stay on cuFFT. Those
small batches cannot be won by more threads: one block a line leaves the
card idle and splitting a line over blocks needs a grid-wide barrier per
stage.

Configuration: NVIDIA GeForce RTX 3050 8 GB, driver 620.70.10, CUDA runtime
13.2, CuPy 14.2.0, Python 3.12.16. `NLSE` (2D) or `NLSE_1d` (lines),
complex64, a Gaussian of 2 mm waist in an 8 mm window, n2 = -1.6e-9, Isat =
1e5, dz = 1 um; "V" a real harmonic potential of 1e-4 at the window's edge.
Time per step from the slope of `out_field` between 10 and 110 steps; the
cuFFT path (with T0) and the passes alternated in one process over 6 rounds,
then one round with cuFFT's callbacks off; median, cuFFT → passes, in ms:

:::{figure} img/charts/cupy-passes-gain.svg
:alt: Bar chart of the table below: the cuFFT path's step over the passes' for Lie, Strang, Yoshida and with callbacks off, per cell.

RTX 3050, complex64, median of 6 rounds; callbacks off, one round, floats over the range the table gives.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-passes-gain -->

| cell | Lie | Strang | Yoshida | callbacks off |
|---|---|---|---|---|
| 256² | 0.0257 → 0.0130, **1.97x** | **2.23x** | | 1.43-1.85x |
| 1024² | 0.384 → 0.232, **1.65x** | **1.65x** | 1.395 → 0.699, **2.00x** | 2.41-2.77x |
| 1024², V | 0.409 → 0.256, **1.60x** | **1.59x** | 1.533 → 0.769, **1.99x** | 2.26-2.66x |
| 2048² | 1.565 → 0.933, **1.68x** | **1.68x** | | 2.45x |
| 4096² | 8.63 → 4.68, **1.85x** | **1.79x** | | 2.43-2.44x |
| 4096 lines of 4096 | 5.205 → 1.606, **3.24x** | **3.23x** | 19.50 → 4.89, **3.99x** | 3.22-3.99x |
| the same, V | 10.10 → 1.71, **5.91x** | | 49.0 → 5.12, **9.57x** | 6.00-9.51x |
| 8 lines of 4096 | 0.0112 → 0.0111, 1.02x | | | 1.07x |
| 1 line of 1024 | 0.0060 → 0.0037, 1.55x | | | 0.90x |
| 1 line of 256 | 0.0056 → 0.0027, 1.75x | | | 2.81x |

</details>

1D has no callback, so its two columns differ by noise. The cuFFT path with
a shared potential launches the potential per member, hence its 5.91x.
Cells under 20 us spread 0.6-8x between rounds. Fields agree to 9.5e-6 to
5.3e-5 relative L2 after 110 steps: single-precision round-off. A 256³
volume is declined and unchanged (1.00x).

**Deployed: the fused-axis step stays in real space, and the column tile is
measured** (2026-12-02). Beside a callback every step is a run of its own,
and a run opened with a forward line pass because the field lived
transformed along its last axis: a Lie step with a no-op callback took three
passes against two, 24-35% more. The column pass now multiplies by the row
factor only, and the line pass transforms forward, multiplies by the column
factor, transforms back and applies the nonlinear step: a step goes from real
space to real space, and a run opens with a pass only for Strang's and
Yoshida's half nonlinear step. Separately, the columns a `col_pass` block
takes were the widest that fit, unmeasured; `cuda_tuning.py` now times 4, 2
and 1 at the chosen points per thread and caches the winner (version 2 then; 3 now).

Configuration: NVIDIA GeForce RTX 3050 8 GB (20 SMs), driver 620.70.10, CUDA
runtime 13.2, CuPy 14.2.0, Python 3.12.16, Ryzen 3 4100. `NLSE` 2D,
complex64, `profile_backends.py`'s Gaussian and step. Ceiling: an in-place
`a *= c` reaches 207.5-207.8 GB/s; a pass reading and writing the field must
move 16 B a point, 80.8 us at 1024², 323 us at 2048², 1292 us at 4096². Each
pass alone, 7 rounds, median, and its share of that ceiling:

| grid | col_pass, before → after | line_pass, before → after |
|---|---|---|
| 1024² | 133.7 us, 60% → 118.3 us, 68% | 95.0 us, 85% → 97.6 us, 83% |
| 2048² | 588.1 us, 55% → 572.8 us, 56% | 349.0 us, 93% → 374.2 us, 86% |
| 4096² | 3156.6 us, 41% → 3051.5 us, 42% | 1688.5 us, 77% → 1581.9 us, 82% |

Before, a step with a callback also paid an opening line pass (83.8, 327.4,
1305.6 us: 96-99% of the ceiling) and closed with a slower line pass (100.5,
387.7, 1722.1 us). Per step, the slope of `out_field` between 20 and 220 steps
(10 and 110, or 10 and 60, at 4096²); base, the tile commit alone and both
alternated in one process, 7 rounds (5 at 4096²), median [min, max]; the
1024² row repeated with cuFFT's callbacks off, which the passes do not use,
moved under 0.5%:

:::{figure} img/charts/cupy-real-space.svg
:alt: Bar chart of the table below: microseconds a step at the base, with the tile and with both changes, and the gain, per cell.

RTX 3050, complex64, µs a step, 7 rounds (5 at 4096²), median; error bars span the rounds where the table gives them.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-real-space -->

| cell | base | tile | tile + real space | base → both |
|---|---|---|---|---|
| 1024² Lie | 232.7 [232.5, 233.2] | 216.2 | 214.7 | **1.085x** [1.080, 1.090] |
| 1024² Strang | 232.9 | 216.0 | 214.3 | **1.087x** [1.084, 1.090] |
| 1024² Lie + callback | 313.1 | 296.2 | 216.1 | **1.450x** [1.448, 1.457] |
| 1024² Strang + callback | 315.0 | 298.6 | 299.7 | **1.052x** |
| 2048² Lie | 934.6 [933.2, 940.1] | 933.7 | 952.7 | 0.981x [0.981, 0.985] |
| 2048² Strang | 933.2 | 933.8 | 953.4 | 0.978x [0.978, 0.979] |
| 2048² Lie + callback | 1253.8 | 1254.1 | 950.1 | **1.320x** [1.319, 1.320] |
| 2048² Strang + callback | 1256.2 | 1256.2 | 1281.4 | 0.980x [0.980, 0.981] |
| 4096² Lie | 4683.6 [4656.2, 4735.0] | 4681.6 | 4614.2 | 1.013x [1.009, 1.028] |
| 4096² Lie + callback | 5830.4 | 5834.6 | 4611.3 | **1.265x** [1.263, 1.267] |
| 4096² Strang + callback | 5852.0 | 5867.3 | 5885.8 | 0.993x [0.990, 0.996] |

</details>

us a step; spread 0.1-1.0% at 1024² and 2048², up to 2.8% at 4096². The tile
commit is bit-identical to base; the real-space layout differs by 0.9e-6 to
1.9e-6 relative L2 after the run, round-off of another transform order.

**Reading.** A Lie step with a callback now costs what one without costs.
Strang with a callback keeps three passes on both sides: its opening half
nonlinear step is a pass of its own. The tile is the 1024² gain; 2048² and
4096² keep their widest tile. **2048² without a callback loses 2% (0.981x
Lie, 0.978x Strang).** The line pass that transforms first is slower at 8
points a thread: the same kernels, both orders alternated, take 373 against
345 us at 2048², 99.3 against 93.8 at 1024², but 1592 against 1618 at 4096²
(at 16 points, 161 against 127 at 1024²). The tuner already takes the fastest
points per thread for the new order. ncu's single launch, caches flushed,
times it the other way (353 against 365 us at 2048²), with the same 40
registers and 81% occupancy; the cause was not found, and the loss was kept
for the callback's gain.

**The column pass, again.** 128 registers a thread, 33% occupancy, one block
a multiprocessor at 2048² and 4096², no eligible warp in 78-84% of cycles,
DRAM 38-58% busy (ncu): latency, not bandwidth. Every launch shape (16, 8, 4
and 2 points a thread, 4, 2 and 1 columns a block, 1 or 2 blocks a
multiprocessor) was timed alone; none beats the tuned one at 2048² or 4096².

**Not done.** Fusing Strang's opening half step into the column pass (three
passes to two beside a callback, about 1.4x by the Lie row): the column pass
is register-bound already and would carry the medium. Not measured: Yoshida,
Strang at 4096² without a callback, a potential, batches, 1D lines, and the
host's share, settled at 2-16 us before. On the cuFFT paths, unchanged:
`CNLSE` steps at 85% of its five-pass floor (955.6 us at 1024², two fields)
and its Strang does not merge its half steps (13-17% more than Lie); complex128
reaches 12-21% of the bandwidth ceiling, bound by the card's FP64 rate; and
`NLSE_1d` at 2^20 points at 87% of its six-pass floor.

**Open: the column pass at 4096.** It holds 16 points a thread and reaches
about 40% of its memory floor (42% since the entry above); the tuner keeps 16
because 8 is slower, and no launch shape does better. A
twiddle by `sincospif` rather than from the table took a line of 4096 at 8
points from 12.15 to 11.21 us and slowed 1024; not deployed. 3D (a third,
strided pass: about 4 passes at 55% of the floor, about 9 against 10 ms at
256³) is not served.

**Deployed: a parameter sweep steps in the fused-axis passes** (2026-12-03).
A batch whose members have their own n2, alpha or Isat left the passes for
cuFFT: `_medium` declined it and the store callback refuses batched
parameters, so a step was the forward transform with the propagator callback,
the inverse, and `square_mod_nl_prop` once per member. `line_pass` now also
takes a float32 `(members, 3)` array of alpha, g and Isat, uploaded once when
the segment opens (`_device_medium`), and line l reads row l / lines per
member. That reading is a second build of the module (`SWEEP_` 1), compiled
at a sweep's first step; a shared batch launches the first, base's kernel,
the three as arguments. A parameter varying along a transformed axis stays on cuFFT, as does a
coupled pair (`_eligible` now checks `coupling`; the solvers never asked).

Where the sweep lost (base `b23c3c8`, 1024² batch of 8, Lie, 20 steps in an
NVTX range; `nsys --cuda-graph-trace=node`, then `ncu` on 4 steps):

| per step | kernels | device time | DRAM read + write |
|---|---|---|---|
| shared, passes | `col_pass`, `line_pass` | 931 + 821 us | 136 + 135 MB |
| swept, cuFFT | 2 `regular_fft`, callback entry, `vector_fft`, 8 `square_mod_nl_prop` | 2 × 776 + 972 + 649 + 8 × 83 us | about 670 MB |
| swept, passes (this entry) | `col_pass`, `line_pass` | 930 + 832 us | 135 + 134 MB |

The swept kernels sum to 3.9 ms against 3.81 ms measured a step: no idle
device, 17 `cudaGraphLaunch` for 20 steps, the host blocked in
`cudaStreamSynchronize`. The loss was the path (four transform sweeps, the
callback's reading the propagator too, 134.8 MB, and a nonlinear sweep, 8 ×
16 MB), not the launches. After, one more 96-byte host-to-device copy a segment,
the constants; none inside the loop.

Configuration: NVIDIA GeForce RTX 3050 8 GB, driver 620.70.10, CUDA runtime
13.2, CuPy 14.2.0, Python 3.12.16. `NLSE`, complex64, a Gaussian of 2.23 mm
waist, 1.05 W, alpha 0.5/m and n2 -1.6e-9 m²/W, both times 1 to 1.5 across
the members ("swept"), dz 3 um, Isat infinite.
`benchmarks/parameter_sweep.py`, per step from the slope between 10 and 60
steps, CUDA events; base and patch alternated one process each a round, 3
rounds (4 for the shared rows with callbacks), the minimum, ms a step:

| sweep | callbacks on: base → patch | callbacks off |
|---|---|---|
| 1024², 8, Lie / Strang | 3.807 → 1.754, **2.17x** / **2.25x** | 4.452 → 1.742, **2.56x** / **2.62x** |
| 1024², 32 | 15.181 → 6.761, **2.25x** / **2.25x** | 17.796 → 6.824, **2.61x** / **2.61x** |
| 2048², 8 | 15.645 → 7.685, **2.04x** / **2.03x** | 18.244 → 7.616, **2.40x** / **2.38x** |
| 2048², 32 | 62.59 → 29.89, **2.09x** / **2.10x** | 72.99 → 29.60, **2.47x** / **2.46x** |

Shared rows, after the two builds (below): base `6602876`, the first form
`ac62b46` and the final one, one process each a round, order rotated, 7
rounds, Lie; min / median ms a step, spread max/min - 1 over the rounds, and
base / final on the medians:

:::{figure} img/charts/cupy-shared-rows.svg
:alt: Bar chart of the table below: the base's step over the final form and over ac62b46, callbacks on and off, per shared row.

RTX 3050, Lie, 7 rounds, ratios of medians.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-shared-rows -->

| shared | callbacks on: base, final (spread) | base/final | ac62b46 | callbacks off: base/final | ac62b46 |
|---|---|---|---|---|---|
| 1024², one grid | 0.2157/0.2277 (6.2%), 0.2165/0.2280 (5.7%) | 0.999x | 0.984x | 1.003x | 0.985x |
| 1024², 8 | 1.680/1.749 (4.7%), 1.679/1.740 (4.2%) | 1.005x | 0.994x | 1.007x | 0.993x |
| 2048², one grid | 0.9905/0.9932 (0.7%), 0.9859/0.9913 (0.8%) | 1.002x | 0.992x | 1.000x | 0.990x |
| 2048², 8 | 7.774/7.803 (0.5%), 7.747/7.786 (0.9%) | 1.002x | 0.994x | 1.000x | 0.993x |
| 4096², one grid | 5.162/5.240 (1.8%), 5.116/5.232 (2.9%) | 1.002x | 1.120x | 0.998x | 1.117x |
| 4096², 8 | 38.72/38.97 (2.2%), 38.60/38.94 (1.9%) | 1.001x | 1.048x | 1.001x | 1.051x |

</details>

The swept fields match cuFFT's per-member run to 8.6e-7 relative L2 after
20 steps (Lie, Strang, Lie in a well; 2.3e-6 Yoshida); each member is
bit-identical to a batch of its own values (`tests/backends/test_cuda_fused_axis.py`).

**The kernel's form, and what the shared batch pays.** One `line_pass` a
step at 1024² batch of 8 under `ncu` (clocks locked; base 823 us, 34
registers): the constants always from the array, read at the kernel's start,
873 us (and at 4096², 14.6 and 17.0 ms against 14.1-14.4); read where used,
861 us (`__ldg` in the medium, 32-bit member index); arguments or array
chosen into one medium, 841 us; each with its own `line_steps` (kept), 839 us,
40 registers, 0.8% more instructions, 2.80-2.84 ms against 2.80-2.81 at
2048² and 13.59 against 14.06-14.23 ms at 4096². In steps, interleaved three
ways, the array-only form read where used loses 2.1-4.5% at 1024² and gains
6% at 2048² (base/form 0.955-0.984x and 1.057-1.064x), the kept one 0.5-2.0%
and 0.8-1.4% at 1024² and 2048²; both gain at 4096². **Kept: two builds of one source.** `SWEEP_` 0, the module every shared batch
and the tuner use, compiles to base's cubin byte for byte (six lengths and
slots); `SWEEP_` 1, the sweep's `line_pass`, is built at a sweep's first step.
`ac62b46`'s 4-12% at 4096² goes with it: same tuned slots and tiles in every
tree, so not the tuner. ncu on `line_pass` at 4096² (one grid, 4 launches
each): with locked clocks base 2.01 ms, `ac62b46` 1.99 ms, final 2.02 ms; with
free clocks base 1.87-2.18 ms, `ac62b46` 1.73-1.76 ms, final 1.80-1.90 ms.
`ac62b46`'s kernel held 58 registers a thread against 40, which limits an SM
to 2 blocks of 512 threads instead of 3; under free clocks the 3-block kernel
spends 3.35-3.89 M cycles on the same instructions, the 2-block one 3.10-3.14
M. A lead for the tuner (fewer blocks an SM at 4096²), not followed here. The
sweep itself, `ac62b46` against final over 7 more rounds: 0.991-0.994x at
1024² (8 members), 1.000-1.005x at 2048². A 1D sweep where the tuner
declines the shared batch (2x4096 to 4x8192) gains at most 1.16x in the
passes: below 1.2x, it stays on cuFFT. Not timed: Yoshida,
potentials, 1D lines, CNLSE (a coupled pair is not served; its swept and
shared batches both take cuFFT at 1.00x, 7.59 and 31.3 ms at 1024² and 2048²,
batch of 8).

Reproduce: `python benchmarks/parameter_sweep.py --sizes 1024 2048 --batches
8 32` (sweeps; `--no-callbacks` for the right column), `--sides shared
--sizes 1024 2048 4096 --batches 0 8` (shared); each base and patch process
`--rounds 1`, alternated. Profiles: `nsys profile -t cuda,nvtx
--cuda-graph-trace=node` and `ncu --nvtx --nvtx-include "timed/" --metrics
gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum` on a run
warmed 10 steps, then 20 (nsys) or 4 (ncu) in an NVTX range `timed`.

### One tuner for the fused-axis passes (2026-12-22)

`backends/pass_tuning.py` replaces `cuda_tuning.py` and `cl_tuning.py`. CUDA
gains OpenCL's last race: the fastest passes against the step the run would
take on cuFFT, for grids and coupled pairs too, where it raced lines only.
Kept only under 0.95 of the library's time. Both files went to version 5
here, and to 7 with the passes of one axis below.

Each tree tuned each case 3 times from an empty cache, then every shape either
chose was raced again, 7 rounds of 0.1 s or more, medians. No potential, no
constants of a member's own. RTX 3050, CuPy 14.2.0; M3 Max, OpenCL. ms a step,
library / passes:

| field | CUPY, RTX 3050 | OpenCL, RTX 3050 | OpenCL, M3 Max |
|---|---|---|---|
| 1024² | 0.434 / 0.274 | 0.635 / 0.247 | 0.209 / 0.146 |
| 1024² pair | 1.032 / 0.579 | 1.254 / 0.498 | 0.514 / 0.301 |
| 2048² | 1.749 / 1.115 | 3.472 / 1.037 | 1.283 / 0.582 |
| 2048² pair | 4.214 / 2.588 | 6.598 / 2.410 | 3.171 / 1.434 |
| 4096² | 9.159 / 5.726 | 19.22 / 5.286 | 6.696 / 2.823 |
| 4096² pair | 21.62 / 17.64 | 38.33 / 16.75 | VkFFT chosen |

Both trees chose the same step in every row, and the same shapes on CUPY. On
OpenCL shapes differ between rounds of one tree as between trees, by 0.2% on a
2048² pair (RTX 3050).

**Building the candidates' kernels on threads — rejected.** The first `out_field` on
a grid builds every candidate. On 4 threads at 1024², from empty caches (RTX 3050), it
takes 10.3 s instead of 14.5 on CUPY and 32 to 33 instead of 41.3 on OpenCL, a pair 5.4
instead of 7.2 and 14.5 to 15.8 instead of 18.5 to 19.5; 8 threads do no better. A
quarter off a cost paid once a grid does not carry the pool.

### Coupled pairs in the fused-axis passes (2026-12-22)

**One group takes a line of both components — deployed**, since the medium and the
Rabi rotation mix them at each point. Steady times: the pairs of the table above.
Whole `DDGPE` runs on CUPY before the merge onto the shared source, 1024²,
`complex64`, RTX 3050, medians of 5, ms a step, cuFFT / passes: driven Lie 1.331 /
0.476, driven Strang 1.489 / 0.554, Lie beside a callback that does nothing 1.035 /
0.652.

**One component after the other — rejected.** Best shape of each, ms a pass, median
of 5 (RTX 3050), together / in turn: 0.274 / 0.308 at 1024² and 1.548 / 1.713 at
2048² with one medium step, 0.334 / 0.363 and 1.859 / 2.028 with two and the Rabi
rotation between them.

**A non-local pair in three passes of one axis — deployed (2026-12-23).** One complex
transform smooths both intensities: the response is real and even, so the real and
imaginary parts of the inverse are the two smoothed fields. `CNLSE`, `complex64`, uniform
loss, no potential, RTX 3050 (CuPy 14.2.0, pyvkfft 2025.1.1), ms a step, library / passes,
mean of two processes a tree, each the median of 5 runs, trees interleaved:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CUPY, Lie | 2.86 / 0.72 | 11.5 / 3.65 | 55.7 / 20.5 |
| CUPY, Strang with a Rabi coupling | 5.50 / 1.18 | 22.1 / 6.05 | 103 / 34.4 |
| OpenCL, Lie | 5.13 / 0.69 | 21.6 / 3.50 | 105 / 21.0 |
| OpenCL, Strang with a Rabi coupling | 10.7 / 1.09 | 42.2 / 5.54 | 187 / 34.1 |

A Strang run without a Rabi coupling takes a Lie run's time. With one, its half steps do not
merge and each step smooths twice. In the same runs one non-local field on CUPY goes from
0.383 to 0.343, 1.80 to 1.67 and 9.1 to 9.0 ms; on OpenCL that field and a local pair stay
within 1.5 %, and so does CUPY's local pair at 2048² and 4096². At 1024² it lost 5 %: next
entry.

**The shapes of a pass are timed on one factor table — deployed (2026-12-23).** Tuned after a
non-local pair, CUPY's local pair at 1024² took 16 points a thread and 0.638 ms a step, tuned
alone 8 points and 0.606. Each shape raced had a table of its own, and on the RTX 3050 the
address of that table alone moves the 8-point line pass from 282 to 324 µs; the 16-point one
stays at 307 to 312. The shapes of a length now read one table (`SteadyStep.factors`), as they
do in a run. Tuned 12 times since, 6 of them after a non-local pair, it took 8 points each
time.

*Left:* the address of that one table still weighs. In the sweep against 6.0.1 the same pair
took 16 points again, 0.586 ms a step against 0.566 with 8. A run's own table lands elsewhere,
so only a race over several tables would settle it, for 3.5 % between two shapes near a tie.

**A column kernel is built for the bound that spills less — deployed (2026-12-23).** For two
blocks an SM a thread gets half the registers of one. A CUDA column kernel that spills over
64 bytes a thread at two is built for one as well, and the one that spills less is kept. It
replaces a list of kernels: `pair_nonlocal_col` spilled 400 bytes at two, a step of 1024²
22 % longer, and was not on it.

**The tuner races points and columns together — deployed (2026-12-23).** It chose the points
a thread at the widest tile, then the tile at those points; a kernel that spills at its
widest tile lost there and was never timed at the tile where it wins. Tuner before both
changes / after, one process, 5 interleaved rounds, medians, ms a step, `complex64`, RTX 3050:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CUPY, one non-local field | 0.381 / 0.342 | 1.783 / 1.665 | 9.2, unchanged |
| CUPY, a non-local pair | 0.803 / 0.723 | 4.85 / 3.68 | 26.8 / 20.4 |
| OpenCL, a local pair | 0.596 / 0.556 | 2.57, unchanged | 15.8 / 15.5, within the spread |
| OpenCL, a pair with a Rabi coupling | 0.668 / 0.595 | 2.83, unchanged | 20.9 / 20.5, within the spread |
| OpenCL, chi(I) | 0.462, unchanged | 2.092 / 1.817 | 6.0 / 5.9, within the spread |

A non-local CUPY field with a potential gains 8 % at 1024² and 1 % at 2048², OpenCL's RK4 2 %
at 2048². A 256³ volume on CUPY loses 2 %: its race takes 8 points by 4 columns for 16 by 8.
The other steps change by 1 % or less at 1024² and 2048², but for a local CUPY pair at 1024²,
whose two best shapes win in turn (above). At 4096² a round spreads by up to 10 % on OpenCL, more for
one field with a potential, and only the CUPY pair resolves. The first run of a grid takes up
to 14 s longer, once.

**A step is timed with its rotation and its two N — deployed (2026-12-23).** The tuner timed
one N and no rotation for every pair. With a Rabi coupling a pair turns after its N, and
under Strang or Yoshida two steps meet in N(a) R N(b). At 1024² on CUPY the two best shapes
tie without the rotation (0.577 and 0.588 ms a step), and the Strang run takes 0.620 ms with
one and 1.228 with the other. A non-local step whose loss saturates smooths twice in the same
way. `StepKind.turned` and `StepKind.twice` say so, each with cache entries of its own. A
driven polariton's kick, and the second rotation after it, stay untimed. The line pass
alone on CUPY, ms, N / N R / N R N (`CNLSE`, `complex64`, RTX 3050):

| points a thread | 1024² | 2048² | 4096² |
|---|---|---|---|
| 16 | 0.265 / 0.265 / 0.965 | 1.22 / 1.20 / 4.63 | 10.3 / 10.3 / 18.3 |
| 8 | 0.270 / 0.273 / 0.290 | 1.40 / 1.41 / 1.57 | 15.4 / 15.4 / 15.5 |

Timed with N alone, 16 points win every grid; with N R N they lose every one. Lie's one
rotation costs 1 % or less there. A pair with a Rabi coupling under Strang, ms a step, tuner
blind to both / told, one process, 7 interleaved rounds, medians, `complex64`:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CUPY, local | 0.622, unchanged | 2.78, unchanged | 25.0 / 22.0 |
| OpenCL, local | 0.624 / 0.602 | 3.56 / 2.80 | 20.3 / 16.4 |
| CUPY, non-local | 1.18, unchanged | 6.09, unchanged | 37.1 / 34.4 |
| OpenCL, non-local | 1.09, unchanged | 5.50, unchanged | 34, within the spread |

Lie and `DDGPE` runs keep their times: within 2 % at 1024² and 2048², within the spread at
4096².

**A callback at every step pays both passes of an axis — left (2026-12-23).** The tuner races
steady steps. One field at 2048² on CUPY with a callback that does nothing takes 1.12 ms a
step against 1.05 to 1.09 in 6.0.1; at 1024² it is 1.05 times faster. A callback with
`steps_ahead` pays it only where it acts.

**A local pair in passes of one axis — rejected.** One field gains from closing a step
and opening the next in one pass; a prototype did the same for a pair. Speedup over the two
passes above at 1024², 2048² and 4096² (RTX 3050, `complex64`): CUPY 1.03, 1.12 and 0.89,
OpenCL 1.15, 1.06 and 0.97. The largest grid loses on both.

### A pass an axis, and no potential to test for (2026-12-22)

**A run of n steps on a grid takes n + 1 passes of one axis each — deployed.**
The linear steps along y and along x commute, so a pass closes one step and
opens the next along the same axis: 16 bytes a point a step, against 40 for the
two passes of a step ([Backends](backends.md#fused-axis-passes)). A non-local step takes
three passes and an RK4 step four, on the same grounds. The tuner races them
against the two passes and the library's step.

First timings fell short of the prototype, 0.184 against 0.173 ms at 1024² and
0.973 against 0.735 at 2048². The cause was the test, at run time, for a
potential the run did not have. `HAS_V_`, set when a pass is built, takes it
out. One pass alone, lossy saturable, no potential, ms, median of 5 (RTX 3050,
CuPy 14.2.0):

| pass | with the test | without | and divisions at 2 ulp |
|---|---|---|---|
| lines of 1024 | 0.301 | 0.123 | 0.114 |
| columns of 1024 | 0.323 | 0.197 | 0.199 |
| lines of 2048 | 1.295 | 0.483 | 0.441 |
| columns of 2048 | 1.377 | 0.950 | 0.912 |
| lines of 4096 | 4.893 | 2.207 | 1.921 |
| columns of 4096 | 6.256 | 4.720 | 4.613 |

The field is the same bit for bit without the test, 1e-7 off with the faster
divisions, which were not taken. The step then, complex64 Lie, lossy saturable,
medians, two passes / a pass an axis, ms a step on the RTX 3050; in one-step runs,
as beside a callback, each step pays both of its passes:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| CUPY | 0.265 / 0.169 | 1.172 / 0.737 | 6.171 / 3.546 |
| CUPY, one-step runs | 0.348 / 0.270 | 1.501 / 1.211 | 7.454 / 5.992 |
| CUPY, a potential | 0.277 / 0.208 | 1.160 / 0.924 | 6.028 / 4.230 |
| CUPY, a potential, one-step runs | 0.360 / 0.326 | 1.485 / 1.278 | 7.299 / 6.541 |
| OpenCL | 0.249 / 0.164 | 1.068 / 0.708 | 5.695 / 3.826 |
| OpenCL, one-step runs | 0.333 / 0.253 | 1.393 / 1.148 | 6.921 / 5.382 |

Error after 1000 steps at 1024² against complex128, library / two passes / a
pass an axis: CUPY 2.34e-6 / 2.10e-6 / 2.42e-6 under Lie, 2.37e-6 / 2.17e-6 /
2.54e-6 under Strang; OpenCL 5.83e-6 / 5.36e-6 / 6.08e-6 and 5.71e-6 / 5.82e-6 /
5.69e-6.

**Non-local and RK4 steps**, the prototype's times, CUPY 14.2.0, RTX 3050, lossy
saturable, `complex64`, medians of 7, ms a step, cuFFT / a pass an axis:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| non-local, Lie | 1.219 / 0.351 | 4.882 / 1.635 | 24.23 / 9.12 |
| RK4 | 2.449 / 1.519 | 9.916 / 7.115 | 49.10 / 31.78 |

*Rejected:* the non-local step with one rounding a pass (0.379, 1.761 and 9.87 ms),
and three other cuts of the RK4 step (1.55 to 1.79, 7.4 to 8.1, 33 to 39 ms).

**A loss and a saturation the medium lacks are compiled out too — deployed.**
`HAS_LOSS_` and `HAS_SAT_` work as `HAS_V_` does (`medium_terms` in
`kernels/fused_axis.py`). A run whose `alpha` is 0 took the loss's branch point
by point, and one whose `Isat` is infinite a division. Lie, no potential,
`complex64`, medians of 7 interleaved rounds, ms a step, built with both terms /
without the loss / without both:

| | 1024² | 2048² | 4096² |
|---|---|---|---|
| OpenCL, M3 Max, one field, a pass an axis | 0.108 / 0.102 / 0.096 | 0.423 / 0.402 / 0.376 | 2.304 / 2.175 / 2.023 |
| OpenCL, M3 Max, a pair, two passes | 0.306 / 0.293 / 0.277 | 1.501 / 1.452 / 1.396 | no such pass fits |
| CUPY, RTX 3050, one field, a pass an axis | 0.153 / 0.150 / 0.146 | 0.675 / 0.650 / 0.630 | 3.916 / 3.774 / 3.047 |
| CUPY, RTX 3050, a pair, two passes | 0.568 / 0.564 / 0.561 | 2.592 / 2.533 / 2.441 | 16.73 / 15.24 / 14.98 |
| OpenCL, RTX 3050, one field, a pass an axis | 0.155 / 0.147 / 0.145 | 0.684 / 0.652 / 0.645 | 3.748 / 3.797 / 3.879 |
| OpenCL, RTX 3050, a pair, two passes | 0.552 / 0.542 / 0.521 | 2.529 / 2.490 / 2.437 | 15.55 / 15.42 / 15.12 |

One cell of twelve loses: one field at 4096² on the RTX 3050's OpenCL, 1 to 3%.

A batch builds a term if one member has it. Maps held on the device always have
both: reading them would cost a round trip. The tuner times the full build.

**RK4's columns at one block an SM — deployed** (2026-12-22). `launch_bounds` asked every
column kernel for two blocks an SM, which caps it at 128 registers a thread. RK4's column
pass wants about 240, so NVRTC spilled 520 to 640 bytes a thread to memory. Asking for one
block lifts the cap; the tuner then takes a narrower tile. Column shapes raced in one
process, 5 rounds, median [min, max], `complex64`, loss and saturation, no potential (RTX
3050, CuPy 14.2.0):

| grid | points a thread, columns a block | blocks asked | ms a step | registers, bytes spilled (two kernels) |
|---|---|---|---|---|
| 1024² | 16, 8 (tuned before, one run) | 2 | 1.827 [1.824, 1.835] | 128, 616 and 128, 488 |
| 1024² | 16, 4 | 1 | **1.301** [1.298, 1.305] | 234, 0 and 255, 0 |
| 1024² | 16, 2 (tuned before, another run) | 1 | 1.506 [1.502, 1.508] | 234, 0 and 255, 0 |
| 1024² | 8, 4 | 1 | 1.416 [1.412, 1.419] | 127, 32 and 128, 48 |
| 2048² | 16, 4 (tuned before) | 2 | 8.548 [8.518, 8.563] | 128, 640 and 128, 520 |
| 2048² | 16, 2 | 1 | **6.498** [6.484, 6.506] | 244, 0 and 255, 0 |
| 2048² | 8, 2 | 1 | 6.583 [6.496, 6.653] | 128, 16 and 128, 24 |

At 1024² the old tuner took 8 columns in one run and 2 in another; 2 columns do not spill
under either bound (1.511 ms at two blocks, one timing), so its loss there was 14 % or 29 %.

The other kernels keep their bound: Lie at 2048² spills 32 to 48 bytes and loses 10 % at
one block (0.758 against 0.685 ms), a pair at 1024² and 2048² changes by 1 % or less. (Since
2026-12-23 no list names the kernels: one that spills more than 64 bytes is built for one
block too, and the build that spills less is kept.) Whole
runs, each tree on its own tuning, 3 alternated rounds, medians: RK4 1024² 1.492 → 1.291 ms,
2048² 8.483 → 6.458 ms; 4096² 39.0 against 39.8 ms, inside its spread (30 to 47 ms), so
unresolved. Lie at 1024² and 2048² and a pair at 1024² change by less than 1 %. The lazy increment grid, with a step resized after every step
(`adapt_delta_z`): 1024² 0.99 → 0.87 ms a step (one round of three at 1.02), 2048² 2.19 → 1.99.

**`--prec-div=false` on the passes — rejected.** RK4 2048² takes 9.999 ms instead of 8.489
(before the bound above), a Lie step and a pair change by less than their spread.

**The field in tiles in memory between the passes — rejected** (2026-12-23). The column
pass takes twice the line pass's time (0.950 against 0.483 ms at 2048² above), so a
prototype stored the field in H x W tiles, W the column pass's columns, for each pass to
read whole cache lines. Of 27 variants (six tiles from 2 x 4 to 8 x 4, 8 or 16 points a
thread), the four fastest of a first timing were raced against row-major, 7 interleaved
rounds of 400 steps, median [min, max], Lie, `complex64`, 2048² (RTX 3050, CuPy 14.2.0):

| layout | ms a step |
|---|---|
| row-major (deployed) | **0.674** [0.650, 0.784] |
| tiles of 2 x 4 | 0.851 [0.820, 0.878] |
| tiles of 4 x 2 | 0.966 [0.823, 1.024] |
| tiles of 4 x 4 | 1.327 [1.234, 1.385] |

Fields within 4.3e-6 of the deployed one's. 1024² and 4096² were not timed.

### A paced run keeps its CUDA graph (2026-12-23)

**One graph a run, not one a cut — deployed.** `out_field` cuts a run into calls of about
0.1 s so that Ctrl-C lands between two, and each call captured its CUDA graph again, or none
below 3 steps. `Backend.loop` now returns a loop the run keeps, and CUPY's (`GraphLoop`)
replays the graph its first calls captured. A callback or a changed step size starts a new
one. The fused-axis passes still capture at each cut: 2 to 5 launches, cheap. RK4, `complex64`,
RTX 3050, CuPy 14.2.0, ms a step past the first two, mean of two processes a tree, each the
minimum of 3 runs, 6.0.1 / a graph a cut / a graph a run:

| run | 10 steps | 40 steps | 400 steps |
|---|---|---|---|
| `NLSE_1d`, 256 lines of 4096 with their own `n2` | 18.5 / 31.9 / 6.60 | 13.3 / 32.4 / 4.06 | 10.3 / 32.3 / 3.33 |
| `CNLSE_1d`, 128 pairs of lines of 4096 | 6.20 / 7.19 / 3.77 | 3.95 / 4.19 / 2.75 | 3.27 / 3.31 / 2.45 |

Cut every 2 steps, the first never captured; the second paid 24 ms at each cut.

### Many steps of a line in one launch (2026-12-22)

**A 1D run takes up to 64 linear sub-steps a launch on CUPY and OpenCL —
deployed** (2026-12-22). A line, or a coupled pair's two, fits in local memory
from one step to the next, so `line_pass` and `pair_pass` loop there instead of
writing the field out and reading it back, and a launch's fixed cost is shared
by its steps. The field is that of one step a launch, bit for bit, on both
backends and for every splitting, medium and pair
(`tests/backends/test_fused_axis_lines.py`).

`NLSE_1d.out_field`, Strang, complex64, lossless and saturable, us a step from
the slope between a tenth of the steps and all, base (00cf1d3f) and patch
interleaved in two processes, median of 7:

| CUPY, RTX 3050: members x points | base | patch | gain | with V, base | patch | gain |
|---|---|---|---|---|---|---|
| 1 x 256 | 3.49 | 2.18 | 1.60 | 3.73 | 2.22 | 1.68 |
| 1 x 1024 | 5.48 | 3.78 | 1.45 | 5.85 | 3.82 | 1.53 |
| 1 x 4096 | 11.21 | 11.25 | 1.00 | 11.26 | 11.23 | 1.00 |
| 64 x 256 | 4.51 | 2.74 | 1.65 | 4.99 | 2.82 | 1.77 |
| 64 x 1024 | 11.13 | 7.54 | 1.48 | 11.75 | 8.45 | 1.39 |
| 64 x 4096 | 45.98 | 40.34 | 1.14 | 48.18 | 40.42 | 1.19 |
| 512 x 256 | 13.54 | 9.90 | 1.37 | 13.68 | 10.03 | 1.36 |
| 512 x 1024 | 58.08 | 48.33 | 1.20 | 59.08 | 49.01 | 1.21 |
| 512 x 4096 | 294.54 | 262.31 | 1.12 | 270.34 | 261.66 | 1.03 |

The gain is largest where the launch weighs most, short and few lines. CUPY's
base already replayed its steps from a captured graph, hence less than the 1.3
to 5 times of a test kernel. On the same GPU's OpenCL only that kernel is
measured, alone, 1 to 64 steps a launch: 11.99 to 1.71 us a step for one line of
256, 48.62 to 24.31 for 64 of 4096, 300.6 to 150.4 for 512 of 4096.

- **Length of a launch.** 64 sub-steps are within 5% of 512 (RTX 3050, 1 to 512
  lines of 256 to 4096); 8 give most of the gain. A launch also stops at 2^27
  points times sub-steps, 14 ms at the RTX 3050's 0.1 ns each: Windows resets a
  GPU after [2 s](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery).
- **Yoshida and Strang.** The nonlinear lengths are a table on the device, a row
  a sub-step, then the closing one: a launch holds whole Yoshida steps (21), and
  the opening and closing halves of a merged Strang run cost no launch.
- **Potential.** Read at each step, not held in registers: it costs 0 to 3% of a
  step in eight of the nine cells above, 12% at 64 x 1024.
- **Two flags fewer.** The kernel took one flag for each transform, always equal: a
  null P now says both. A launch of 64 steps takes 0.84 to 0.94 of its time on CUPY and
  0.91 to 0.95 on OpenCL, a grid's line pass 0.99 to 1.00 (RTX 3050, medians of
  interleaved rounds, 1 to 1024 lines of 1024 or 4096).
- **Grids.** Their line pass does not loop (`PART_` 1): the PTX of 40
  builds (five lengths, 8 and 16 slots, three media and the pair) is the base's.
  The half step that opens a Strang or Yoshida run on a grid uses the looping
  build (`PART_` 0) once a run: its PTX is not the base's, and it is not timed.

- **The tuner** times a line's shape, and the passes against the library's step, at
  the steps a run launches at once (64), each for 5 ms at least. At one step a launch
  one line of 4096 on the M3 Max's OpenCL kept a shape of 31.5 to 32.0 us a step in
  4 rounds of 6 and one of 12.8 in the others; now 12.7 to 12.9 in all 6. One line of
  1024 takes 2.7 to 2.8 us, one pair of 4096 37 to 40, 128 pairs 155 to 163.

**Open:** a run with a callback at every step takes one step a launch, where the
passes can be about 10% slower than the library's step the tuner measured them
against at 64.

### Volumes in passes of one axis (2026-12-22)

**`NLSE_3d` steps in passes of one axis on CUPY and OpenCL — deployed**
(2026-12-22), for a local medium, `complex64` and lengths of 64 to 4096. The
linear step is three one-axis increments in any order. The passes along x and t
are the ones of a 2D grid, each closing a step, taking the nonlinear step and
opening the next; the increment along y goes between them alone. That is 2 n + 1
passes for n steps, 32 B a point and a step. No kernel is new: the pass along y
is the column pass of the same buffer read as `(NY, NX * NZ)`.

The solver's Lie step on the M3 Max's OpenCL, before and after in ms (medians of
7 interleaved rounds, complex64, lossy saturable medium, load 9 to 13):

| run | 128³ | 256² x 64 | 256³ |
|---|---|---|---|
| a step of a long run | 0.451 / 0.173 | 1.043 / 0.365 | 6.481 / 1.698 |
| a step with a no-op callback | 0.503 / 0.263 | 1.220 / 0.671 | 8.608 / 4.722 |
| a run of one step | 3.522 / 3.563 | 6.224 / 6.289 | 23.062 / 22.008 |

The solver's Lie step on the RTX 3050, before and after in ms (medians of 7
interleaved rounds, the same medium, load 2 to 3; relative L2 distance to
`complex128` after 10 steps 1.42e-7 to 1.45e-7 before, 1.82e-7 to 1.84e-7 after):

| run | 128³ | 256² x 64 | 256³ |
|---|---|---|---|
| CUPY 14.2.0, a step of a long run | 1.302 / 0.376 | 2.628 / 0.836 | 10.724 / 2.676 |
| CUPY, a step with a no-op callback | 1.324 / 0.518 | 2.676 / 1.058 | 11.167 / 4.396 |
| CUPY, a run of one step | 2.214 / 1.556 | 3.934 / 2.461 | 14.184 / 7.532 |
| OpenCL (PyOpenCL 2026.1.2), a step of a long run | 1.491 / 0.372 | 3.291 / 0.812 | 13.242 / 2.609 |
| OpenCL, a step with a no-op callback | 1.524 / 0.553 | 3.388 / 1.167 | 14.236 / 5.235 |
| OpenCL, a run of one step | 3.991 / 4.000 | 6.584 / 5.628 | 21.962 / 14.654 |

CUPY takes column passes of up to 8 tiles: with 4 at most, 256³ took 3.490 ms.
The step alone, tiles to 4 and to 8, ms (7 interleaved rounds):

| 1024² | 2048² | 4096² | 128³ | 256² x 64 | 256³ |
|---|---|---|---|---|---|
| 0.1525 / 0.1526 | 0.6810 / 0.6808 | 3.952 / 3.964 | 0.3819 / 0.3801 | 0.8554 / 0.8411 | 3.536 / 2.906 |

The wider race makes the first run on a shape longer, once a machine: 1.1 to
3.2 s at 1024², 1.3 to 6.2 s at 256² x 64, 3.2 to 3.3 s at 256³.

The prototype's, which the design rests on: one Lie step in ms, the library's
then the passes', and the relative L2 distance to `complex128` after 10 steps;
the same medium, slope between two run lengths:

| device | 128³ | 256² x 64 | 256³ | distance |
|---|---|---|---|---|
| CUPY 14.2.0, RTX 3050 | 1.301 / 0.349 | 2.627 / 0.687 | 10.701 / 2.738 | 1.42e-7 / 1.82e-7 |
| OpenCL, RTX 3050 (driver 620.70.10) | 1.484 / 0.347 | 3.285 / 0.680 | 13.247 / 2.683 | 1.45e-7 / 1.84e-7 |
| OpenCL, M3 Max | 0.457 / 0.231 | 1.041 / 0.437 | 6.415 / 1.892 | 1.47e-7 / 1.85e-7 |

- **The axis in the middle is y, a fixed rule.** With y / x / t between the other
  two, ms a step: fastest or within 2% of it in all nine cells, so the tuner
  settles three shapes, y's among them, and not an order.

  | device | 128³ | 256² x 64 | 256³ |
  |---|---|---|---|
  | CUPY, RTX 3050 | 0.352 / 0.349 / 0.350 | 0.687 / 0.703 / 0.729 | 2.738 / 2.769 / 2.853 |
  | OpenCL, RTX 3050 | 0.350 / 0.349 / 0.347 | 0.683 / 0.680 / 0.682 | 2.684 / 2.683 / 2.711 |
  | OpenCL, M3 Max | 0.235 / 0.231 / 0.240 | 0.437 / 0.500 / 0.476 | 1.892 / 1.924 / 2.067 |

- **The tuner** races the passes against the library's step for each device,
  shape and dtype, as on a grid. A cached entry has one more key, `middle`; the
  files keep version 7, since no volume had an entry and the others read the same.
- **Left on the library's step.** RK4: a stage's slope would take three passes,
  none written. A non-local medium: its response smooths x and y, and the
  smoothing passes take the last two axes, x and t here. A propagator with a
  cross term between axes, or one per member of a batch: the x pass counts
  planes, not volumes. A complex potential, as on a grid: the passes read a
  real one.

**Open:** axes of 32 points, and of 512 or more, are not measured on a volume;
the first stay on the library's step, the second are the tuner's to settle.

### What Python costs a CuPy step

A CPU or Metal run steps in a native loop; a CuPy run issues its launches
from Python, or replays a captured CUDA graph (`execute_loop`). Measured, to
settle whether a `native/cuda` loop would recover anything: per step of
`out_field`, the wall time and "host", the part of it not spent blocked in a
stream synchronize (Python and CuPy issuing the launches).

Configuration (2026-12-02): RTX 3050 8 GB, driver 620.70.10, CUDA runtime
13.2, CuPy 14.2.0, Python 3.12.16, Ryzen 3 4100; library at `2abf7b9`,
complex64, Lie unless said, `NLSE_QUIET=1`, the timing lock held, load
0.5-0.7. Slope between two run lengths, median of 5 rounds, in us per step:

:::{figure} img/charts/cupy-python-cost.svg
:alt: Bar chart of the table below: microseconds a step, wall and host, with no callback and a no-op callback, per run.

RTX 3050, Ryzen 3 4100, complex64, Lie unless said, median of 5 rounds, µs per step; bracketed host figures in the table are drawn as they are.
:::

<details>
<summary>The numbers</summary>

<!-- chart: cupy-python-cost -->

| run | no callback: wall | host | no-op callback: wall | host |
|---|---|---|---|---|
| `NLSE` 256² | 10.8 | 4.0 | 36.3 | 36.3 |
| `NLSE` 512² | 48.4 | 1.9 | 66.4 | 38.5 |
| `NLSE` 1024² | 233.0 | 2.2 | 311.7 | 35.2 |
| `NLSE` 2048² | 938.4 | 5.6 | 1251.7 | 33.1 |
| `NLSE` 4096² | 4693.9 | 10.9 | 5846.7 | 36.9 |
| `NLSE` 1024², RK4 | 2457.4 | 15.6 | 2472.1 | (1957.0) |
| `NLSE_1d` 4096 | 10.0 | 5.3 | 48.5 | 48.5 |
| `NLSE_1d` 65536 | 22.5 | 8.8 | 53.7 | 53.7 |
| `NLSE_1d` 2^20 | 606.6 | 3.8 | 609.3 | (118.2) |
| `CNLSE` 256² | 38.3 | 14.1 | 45.4 | 45.4 |
| `CNLSE` 1024² | 956.9 | 5.3 | 958.5 | 47.0 |
| `CNLSE` 2048² | 3925.2 | 15.7 | 3927.1 | 42.5 |
| `DDGPE` 256², pump | 129.5 | 129.5 | 236.1 | 236.1 |
| `DDGPE` 512², pump | 311.5 | (176.5) | 386.3 | (343.3) |
| `DDGPE` 1024², pump | 1249.6 | 136.2 | 1537.2 | (892.1) |
| `DDGPE` 2048², pump | 5060.4 | 140.7 | 6207.8 | 249.7 |
| `DDGPE` 256², pump and reservoir | 224.5 | 224.5 | | |
| `DDGPE` 1024², pump and reservoir | 1787.1 | 241.5 | | |
| `DDGPE` 2048², pump and reservoir | 7189.3 | 261.8 | | |

</details>

In brackets: host figures above the run's own dispatch cost at the other
grids, where a launch blocked on a full queue. cProfile on the RK4 and the
`DDGPE` 1024² callback runs puts that time inside cuFFT's exec and the
elementwise launches, with 3-6 `.get` and 1-2 `cupy.array` calls per 200-step
run: no transfer per step. The other three are read the same way, unprofiled.

- **Graph replay (no callback, no drive):** the host is 2-16 us at every grid,
  0.2-1.1% of a step at 1024²-4096². A native loop has nothing to recover.
- **A callback** makes each step one Python call: 33-39 us of dispatch for
  `NLSE`, 42-47 for `CNLSE`, 48-54 for `NLSE_1d`, constant in the grid. It
  bounds the step only at 256² and on short lines. The 25-34% a callback
  costs `NLSE` at 1024²-4096² is device work (each step closed in real
  space), which a native loop would run too.
- **`DDGPE`'s drive** makes every run one Python call per step: 130-141 us,
  225-262 with the reservoir. It bounds the step at 256² (129.5 us against
  `CNLSE`'s 38.3) and weighs at 512² (311.5 against 231.2); from 1024² the
  GPU does (11% host, 2.8% at 2048²).

**Not built: a `native/cuda` loop.** At 1024²-4096² the host is at most 1.1%
of a step. What Python still costs is `DDGPE` at 256²-512² and callback runs
at 256² or on short lines; for `DDGPE` the lever is the drive and the
reservoir inside the captured graph (kicks read from a device array by a
device step counter), not a native library. Not decided.


### The complex64 linear step adds its change on CUDA (2026-12-04)

**Problem.** A complex64 step multiplied the spectrum by P and took it back:
the round trip rounds the whole field each step, 5.4e-4 to 8.8e-4 rad of phase
error on a plane wave after 10^4 steps (128²-256²). **Change.** complex64 steps
by A + IFFT((P - 1)/N FFT(A)), P - 1 built on the host (the CPU entry above).
cuFFT transforms A out of place into `_CuFFTPlan.increment`, one field-sized
buffer per cached plan, allocated by a run's first step (before a graph
capture) and freed as the run ends: cuFFT's own work area for these plans is
0 bytes (CuPy's `PlanNd.work_area`, 1024² to 4096², batch 1 and 8) against the
buffer's 8 to 256 MiB, so the plan holds nothing as large for as long; the
forward store callback multiplies by M (the full grid, or the separable
`nlse_store_increment_separable`, (r[ky] + u[kx]) s[kx]); the inverse runs in
place on it, its store callback writing the field: `A = NL(A + B)`
(`nlse_store_nonlinear_increment`) or `A += B` (`nlse_store_increment`, a bare
linear step); without callbacks, `rk4_accumulate` adds. The fused-axis grid
step stays two passes: `col_pass` writes B = IFFTy(r FFTy(A)) out of place into
the stepper's `_part`, and `line_pass` takes IFFTx(s (FFTx(B) + ny u FFTx(A)))
and adds the line it read, kept in registers. complex128, RK4 and the non-local
response branch away from all of it.

Configuration: RTX 3050 8 GB, driver 620.70.10, CUDA runtime 13.2, CuPy
14.2.0, Python 3.12.16, Ryzen 3 4100; 8ead645 against it with the change; NLSE,
lossless, one process a side a round, 7 rounds, the order alternated, slope
between 20 and 220 steps by CUDA events, median ms per step, before / after:

| step | 1024² | 1024² x8 | 2048² | 2048² x8 | 4096² |
|---|---|---|---|---|---|
| fused-axis, Lie | 0.218 / 0.266 | 1.642 / 1.833 | 0.944 / 1.087 | 7.495 / 8.019 | 4.579 / 5.519 |
| fused-axis, Strang | 0.219 / 0.266 | 1.644 / 1.837 | 0.942 / 1.081 | 7.500 / 8.033 | 4.581 / 5.575 |
| cuFFT + callbacks, Lie | 0.380 / 0.444 | 2.967 / 3.327 | 1.579 / 1.728 | 12.42 / 13.76 | 8.491 / 9.460 |
| cuFFT + callbacks, Strang | 0.377 / 0.437 | 2.972 / 3.320 | 1.578 / 1.741 | 12.42 / 13.76 | 8.495 / 9.747 |
| cuFFT, no callbacks, Lie | 0.572 / 0.694 | 4.453 / 5.416 | 2.286 / 2.772 | 18.23 / 22.09 | 11.47 / 13.20 |

The swept batch of 8 at 1024² (`benchmarks/parameter_sweep.py --sides swept`)
goes from 1.713 to 1.761 (+2.8%), `CNLSE` at 1024² from 0.956 to 1.040 (Lie,
+8.8%) and 1.109 to 1.193 (Strang, +7.6%). The cupy pool holds one field more
at batch 8 (+64 MiB at 1024², +256 at 2048², +1024 at 4096²); at batch 1 its
high-water mark does not move. 4096² x8 runs (7.1 GB in use with cuFFT) but
its timing on 8 GB is noise, unreported. Per launch at 2048² (nsys),
`line_pass` goes from 0.350 to 0.631 ms (two forward transforms) and `col_pass`
from 0.587 to 0.499 (out of place); 0.937 to 1.130 ms a step.

**Rejected, measured.** `line_pass` reading the line again for `+ A` instead
of keeping it: 0.289 against 0.267 at 1024², 2.076 against 1.840 at 1024² x8,
9.11 against 8.03 at 2048² x8, and the sweep at +20% instead of +2.8%. The add
by `rk4_accumulate` instead of the inverse's callback (`CNLSE`'s bare linear
step): 1.199 against 1.041 (Lie) and 1.353 against 1.193 (Strang) at 1024².
**Not built:** the three passes of the planning notes' design, which was not
kept (FFTx; FFTy, x M, IFFTy; IFFTx + A)
move seven field-sized arrays a step against these two passes' five, for one
transform fewer; the passes are bound by memory, not by the transforms.

**A line's kernel without the grid's registers.** `line_pass` and
`line_pass_chi` are templates on PART, built for a line and for a grid's lines:
held in every launch, the grid's y[] cost the others registers. Per launch, the
three sources in one process, 21 interleaved rounds of 40 launches, median ms,
8 slots, 8ead645 / before / after: the Kerr opening pass 0.0864 / 0.0855 /
0.0859 at 1024² and 0.3305 / 0.3299 / 0.3295 at 2048²; `line_pass_chi`'s
opening 0.0877 / 0.0879 / 0.0881 and 0.3309 / 0.3334 / 0.3316; its step on a
line 0.1039 / 0.1073 / 0.1068 and 0.4038 / 0.4477 / 0.4228, the 4.7% left at
2048² the step's own `+ A` (reading the line again: 0.4927). At 16 slots the
chi opening had lost 10-14% (0.3473 / 0.3793 at 2048²), now 0.3465. A grid's
step is unchanged (0.7043 / 0.6767 at 2048²).

## NLSE_radial

### Its step against the fit tool's bars (2026-12-12)

`benchmarks/radial_step.py` on 220dbb4 with `NLSE_radial`'s change: two rows of
2048 nodes, a Kerr medium with loss, Lie, 4000 steps of 50 µm a run, the field
back on the host, after one warm run; ms a step, min / median of 5 runs. The
bars are the fit tool's own march (`radial_native_2026-12-12`, a fused native
loop at `-O3 -ffast-math -march=native` on a spin-barrier pool).

| machine | backend | complex128 | complex64 | bar |
|---|---|---|---|---|
| M3 Max | CPU, 16 threads | 0.413 / 0.426 | 0.367 / 0.372 | 0.343 |
| M3 Max | MLX | | 0.119 / 0.123 | 0.188 |
| M3 Max | CL | | 0.157 / 0.159 | |
| Ryzen 3 4100 + RTX 3050 | CPU, 8 threads | 2.146 / 2.158 | 1.928 / 1.988 | 1.374 |
| Ryzen 3 4100 + RTX 3050 | CUPY | | 0.227 / 0.230 | 0.320 |
| Ryzen 3 4100 + RTX 3050 | CL | | 0.228 / 0.231 | |

The GPUs pass their bars; the CPUs miss them, by 20% on the M3 Max and 56% on
the Ryzen. What a step costs outside the product, Python and the nonlinear
step, is about 0.04-0.06 ms on the M3 Max and 0.18 ms on the Ryzen.

### The CPU product: shares and registers (2026-12-12)

`libnlse_cpu`'s product reads T's upper triangle once for both halves of the
sum, in a fixed count of shares (`SHARES`, `native/cpu/radial.cpp`), each
share's sums added in its order: the bits do not depend on the thread count.
At the base flags GCC built `scalar * 32-byte vector` by storing the scalar 8
times and loading it back, a store-forwarding stall a multiply-add: the Ryzen's
step took 8.84 ms (complex64). Working each node in parts of a register's
width (16 bytes, 32 under `__AVX__`) took the product alone from 7.77 to 1.57
ms (complex128, 8 threads); clang on the M3 Max had not done it.

The product alone at N = 2048, two rows, by share count, ms:

| shares | 8 | 12 | 16 | 24 | 48 | 96 |
|---|---|---|---|---|---|---|
| M3 Max, 16 threads | 0.471 | 0.378 | 0.725 | 0.588 | | 0.92 |
| Ryzen 3 4100, 8 threads | 1.47-1.56 | 1.79-1.82 | | 1.57-1.69 | 1.86 | |

12 is one share per M3 Max performance core: at 24 its efficiency cores take
shares and finish last. The Ryzen's step is 22% slower at 12 than at 24 (2.15
against 1.76 ms, complex128). AVX2 and FMA took the Ryzen's product to
1.26-1.67 ms and changed nothing on the M3 Max: not kept. The tiles below
replaced the shares and closed both CPU bars.

### The CPU product: tiles (2026-12-12)

T's upper triangle is cut into tiles of 256 nodes a side, packed once a matrix
in tile order (`nlse_cpu_radial_pack`; `cpu.py` keeps each T's packing while
that T lives). Each tile writes partial sums of its own, `T_IJ
in_J` and `T_JI in_I`, and a node's partials are added in block order: only
the node count fixes the sums' order, so no share count is left to choose or
measure. A tile's rows go four at a time through `radial_rows`, compiled per
ISA with `mad()` (FMA on AVX2 and NEON), each node of the input and of the
transposed sums loaded once for the four: the loads bounded the row-at-a-time
product, 2 cycles an entry on one M3 Max core. The second product takes the
tiles last first, the first's last still in cache, and the first scales the
field inside its tiles: four passes a call, five before. The bits now follow
the ISA, so two machines may differ in the last bits; the thread count and a
row's place in a batch still change none (`tests/physics/test_radial.py`).

`benchmarks/radial_step.py` as above, aeef464d before and with the tiles
after, interleaved in one job; ms a step, min of 5, over 2 rounds (Ryzen
complex64: 1):

| machine | dtype | before | after | bar |
|---|---|---|---|---|
| M3 Max, 16 threads | complex128 | 0.423-0.448 | 0.270-0.273 | 0.343 |
| M3 Max, 16 threads | complex64 | 0.387-0.395 | 0.232-0.233 | |
| Ryzen 3 4100, 8 threads | complex128 | 1.936-2.037 | 1.284-1.326 | 1.374 |
| Ryzen 3 4100, 8 threads | complex64 | 1.831 | 0.885 | |

Both bars pass with the product alone: it takes 0.233-0.237 ms a call on the
M3 Max and 1.18-1.28 on the Ryzen, the rest of a step 0.04 and 0.10 ms, so no
fused native step was built (decision 14). The Ryzen's step reads T's packed
triangle twice, 33.6 MB, 0.97 ms at the 34.7 GB/s it reads 1 GB at through the
pool: its product runs at 76-82% of that. Tried and not kept, the product
alone at 2048 nodes, two rows, complex128, ms a call:

- tiles over T row-major, unpacked: 0.51-0.61 on the M3 Max, 0.38 packed (both
  a row at a time);
- each thread's tiles dealt up front, round-robin: 0.52-0.55 against 0.34-0.36
  taken as threads free up (M3 Max);
- each thread taking its own tile first, a pool change: 0.354 against
  0.355-0.367, within the drift;
- tiles of 128 or 512 nodes: 0.21 and 0.25 against 0.20 at 256 on the M3 Max
  (12 threads), 1.68-1.78 and 1.33-1.45 against 1.21-1.52 on the Ryzen, a busy
  box where 256 and 512 are within the noise;
- 12 threads on the M3 Max, its performance cores: 0.20 against 0.23-0.25 at
  16, not taken: the bar passes at the pool's count, and a pass of its own
  count would need the pool to cap it.

At 98eb4454, with the chunks below, on shared machines: 0.277-0.291 ms a step
on the M3 Max (load average 5 to 10) and 1.301-1.330 on the Ryzen (3 to 7),
complex128, min of 5 over 2 runs; both bars hold.

The tiles against the commit before them (7292984a), the product alone,
complex128, M3 Max, ms a call (min of 5, 2 rounds): one tile, which one thread
takes, is still faster than the shares.

| N | rows | 7292984a | tiles |
|---|---|---|---|
| 256 | 64 | 0.95 | 0.74 |
| 1024 | 2 | 0.121 | 0.072 |
| 1024 | 64 | 4.78-4.84 | 1.75-1.77 |
| 2048 | 64 | 13.9-14.0 | 4.94-5.56 |
| 4096 | 2 | 2.22 | 1.66-1.71 |

### The CPU product: rows in chunks (2026-12-12)

A tile's partial sums take a block count times the field (8 times at 2048
nodes): 16 MiB at 64 rows of 2048 nodes, complex128, 64 MiB at 256 rows, held
for the process's life. The four passes now take a batch 32 row groups at a
time (`CHUNK_GROUPS`, `native/cpu/radial.cpp`; a group is 2 rows at complex128,
4 at complex64): the scratch follows the node count alone, about 4 N² bytes,
16 MiB at 2048 nodes and 64 MiB at 4096, the packed T's size at complex128. A
row's bits do not change (`tests/physics/test_radial.py`, 131 rows against
each alone).

A chunk reads T again, which is what a smaller chunk costs. The product alone,
complex128, each chunk size built apart and timed in turn, ms a call (min of
5, 2 or 3 rounds; at 64 rows 32 groups are the whole batch):

| machine | N | rows | 8 | 16 | 32 | 64 | unbounded |
|---|---|---|---|---|---|---|---|
| Ryzen 3 4100 | 2048 | 64 | 20.4-21.2 | 17.1-18.5 | 15.9-17.1 | | 16.0-17.6 |
| Ryzen 3 4100 | 1024 | 64 | 5.0-5.2 | 4.5-5.2 | 4.6-5.1 | | 4.4-5.1 |
| Ryzen 3 4100 | 2048 | 256 | | 67.2-68.1 | 63.3-63.4 | 61.7-61.9 | 60.7-61.3 |
| Ryzen 3 4100 | 1024 | 256 | | 17.9-18.8 | 17.8-18.4 | 18.0-18.1 | 16.8-17.7 |
| M3 Max | 2048 | 64 | 5.5-7.2 | 5.1-7.1 | 5.2-6.2 | | 4.9-6.5 |
| M3 Max | 1024 | 64 | 1.83-2.01 | 1.78-1.83 | 1.74-1.91 | | 1.75-2.02 |
| M3 Max | 2048 | 256 | | 21.4-22.2 | 20.4-20.9 | 19.9-20.5 | 20.0-20.3 |
| M3 Max | 1024 | 256 | | 7.20-7.36 | 7.07-7.10 | 6.96-6.98 | 6.95-7.14 |

Both machines were shared (load average 3 to 8 on the Ryzen, 4 to 16 on the M3
Max). 8 groups cost the Ryzen 20% at 64 rows and 16 groups 5 to 10%; 32 cost
nothing up to 64 rows and 4% at 256 (2% on the M3 Max), 64 groups 1.5% for
twice the scratch. A larger chunk is never slower, so the constant is a bound
on memory and no size to tune per machine.

### A hand kernel against the vendor's product (2026-12-12)

The transform at N nodes and a batch of rows, one product a step, ms (min):
`radial_product.h`'s group per output node against MLX's matrix product over
the real and imaginary parts as rows, and against cuBLAS through
`cupy.matmul`.

| N | rows | MLX hand | MLX product | CuPy hand | cuBLAS |
|---|---|---|---|---|---|
| 1024 | 1 | 0.048 | 0.068 | 0.059 | 0.162 |
| 1024 | 2 | 0.066 | 0.070 | 0.068 | 0.166 |
| 1024 | 16 | 0.379 | 0.076 | 0.366 | 0.177 |
| 1024 | 64 | 1.469 | 0.118 | 1.585 | 0.181 |
| 2048 | 1 | 0.110 | 0.114 | 0.185 | 0.199 |
| 2048 | 2 | 0.164 | 0.120 | 0.225 | 0.183 |
| 2048 | 16 | 1.043 | 0.134 | 1.490 | 0.304 |
| 2048 | 64 | 4.200 | 0.294 | 5.921 | 0.485 |
| 4096 | 1 | 0.406 | 0.390 | 0.686 | 0.679 |
| 4096 | 2 | 0.540 | 0.395 | 0.985 | 0.656 |
| 4096 | 16 | 3.632 | 0.436 | 5.553 | 0.708 |
| 4096 | 64 | 14.576 | 0.957 | 22.252 | 1.604 |

MLX's product is 5 to 15 times the hand kernel from 16 rows, and 42% slower
at one row of 1024 nodes (0.068 against 0.048 ms): MLX takes neither, and steps
by a tile product in its native run (below). CuPy keeps the hand kernel:
cuBLAS is faster from 2 rows at 2048 nodes, but a run captures its steps in a
CUDA graph from the third, and CuPy raises `NotImplementedError: calling
cuBLAS API during stream capture is currently unsupported` there.

### MLX's tile product, in the native step (2026-12-18)

`hankel_gemm` (`native/metal/kernels.metal`) runs T on simdgroup 8x8 tiles, the
rows' real and imaginary parts as columns (a complex row is two, a smoothing's
real row one). A group computes TM nodes by TJ columns; WM x WJ simdgroups
share a K tile, staged with the columns' tile from registers loaded a tile
ahead, and SK slices of them each sum a contiguous range of K's tiles and
reduce through the staging memory. `hankel_class` (`native/metal/step.cpp`)
takes one of four, by the columns and the nodes:

| class | columns | nodes | TM x TJ | BK | WM x WJ x SK | T | aligned at |
|---|---|---|---|---|---|---|---|
| narrow | 1-16 | any | 16 x 8 | 32 | 2 x 1 x 4 | from device memory | 128 |
| mid | 17-32 | up to 3072 | 32 x 32 | 32 | 4 x 1 x 2 | from device memory | 64 |
| mid_staged | 17-32 | over 3072 | 64 x 32 | 32 | 4 x 1 x 2 | staged | 64 |
| wide | over 32 | any | 32 x 32 | 16 | 2 x 2 x 1 | staged | 32 |

A node count that is a multiple of the class's alignment (BK SK, TM and 4) loads
by float4 with no guard; any other guards its loads, past the nodes read as
zeros. Every class is 256 threads at most: a 512-thread mid class (0.122 ms a
step at 2048 nodes) would fail to build on a device with fewer threads a
pipeline.

**Precision.** The first kernel (a4e31ca1) gave each of the SK slices an
interleaved part of every K tile. That aliases with T's oscillation: each
slice's sum is large, the others' cancels it, and the float32 error lands in
the spectrum's tail. RK4 showed it (9 rows, error of the peak against the
complex128 CPU's): 4.5e-6, 1.8e-5, 1.9e-5 and 5.1e-5 at 2304, 4000, 4096 and 6144
nodes, against MLX's product's 1.2e-6, 5.8e-6, 8.1e-6 and 9.6e-6. A float32
emulation of one product (4096 nodes, a Gaussian) put the tail's error at
7.9e-9 of the peak summed in order, 4.8e-8 to 6.6e-8 interleaved over 2
slices, and 7.8e-9 to 7.9e-9 in 2 or 4 contiguous ranges; the GPU's agreed
(4e-9 with one slice, 3e-8 to 1.2e-7 interleaved). With contiguous ranges,
local RK4 at 9 rows reads 2.0e-6, 6.8e-6 and 1.3e-5 at 2304, 4096 and 6144
nodes against MLX's 1.2e-6, 8.1e-6 and 9.6e-6: 0.53 to 1.62 times MLX's at 8
and 9 rows from 1024 to 6144 nodes, local or not. One slice (SK = 1) is as exact
but 20 to 50% slower at 4096 nodes.

A split non-local run is 1.06 to 2.61 times MLX's error, by its loss
factor's rounding: see "Which product steps a radial line" below.

**Speed.** `benchmarks/radial_step.py`'s run (a lossy saturable Kerr medium,
Lie, complex64, the field back on the host) at 12.5 µm steps over 25 mm,
2000 steps: its 50 µm exceeds the step cap from 4096 nodes. M3 Max, MLX
0.32.0, ms a step, the min of 3 runs after a warm one; a4e31ca1 and this
kernel interleaved over 2 rounds, MLX's product (the native step declined)
one round.

| nodes x rows | class | a4e31ca1 | contiguous | MLX's product |
|---|---|---|---|---|
| 1024 x 1 | narrow | 0.0299 | 0.0321 | 0.0725 |
| 2048 x 1 | narrow | 0.0720 | 0.0747 | 0.1207 |
| 2048 x 8 | narrow | 0.0872 | 0.0904 | 0.1254 |
| 2048 x 9 | mid | 0.1280 | 0.1355 | 0.1401 |
| 2048 x 16 | mid | 0.1323 | 0.1408 | 0.1421 |
| 2048 x 64 | wide | 0.3113 | 0.3152 | 0.3077 |
| 2304 x 9 | mid | 0.2060 | 0.1837 | 0.1586 |
| 3072 x 9 | mid | 0.2679 | 0.2814 | 0.2474 |
| 4096 x 1 | narrow | 0.3762 | 0.3762 | 0.4069 |
| 4096 x 9 | mid_staged | 0.3928 | 0.4534 | 0.5553 |
| 4096 x 16 | mid_staged | 0.4098 | 0.4726 | 0.4651 |

The contiguous ranges cost 0 to 7%, 15% on mid_staged at 4096 nodes; mid's
limit moved from 2048 to 3072 nodes, so 2304 is 11% faster. Narrow's slices
sum 32 nodes a tile: at 16 it was 26% slower at 1024 nodes. Of five mid_staged shapes at 3584 and 4096 nodes (TM 32 or 64,
BK 16 or 32, WM x WJ 4 x 1, 2 x 1 or 2 x 2), none was faster at both 9 and 16
rows.

At 64 rows of 2048 nodes the native step is behind MLX's product: 2% here, 3
to 14% on a4e31ca1. So are 9 rows at 2304 to 3072 nodes (14 to 16%) and 16
rows at 4096 (2%). The owner's ruling (2026-12-18): native only where it is
faster at no precision cost, MLX's product elsewhere (next section).

### Which product steps a radial line (2026-12-18)

**Precision.** `tests/backends/test_metal_segment.py`'s radial run (a lossy
saturable Kerr medium, 20 steps over 0.5 mm, capped from 4000 nodes, beams of
waists down to a quarter): the error is the most of the beams' relative
error to the complex128 CPU run, native over MLX's product's (the native step
declined). M3 Max, MLX 0.32.0, this kernel; CPU complex64's over MLX's beside
it, as a second float32 implementation's spread. Local Lie and Strang runs are
0.89 to 1.17 times MLX's (1.31 with per-member parameters, CPU complex64 0.29
to 0.94); RK4's error is ten times smaller, and its ratio 0.53 to 2.10,
geometric mean 1.0, where CPU complex64's is 0.23 to 1.64; at 80 steps
1536 x 9's 2.10 is 0.60, and 2304 x 9's 1.62 is 0.93: RK4's is a draw of
round-off, not a bias. RK4 takes no square root of the loss (kernels.metal
`rk4_stage` adds `-alpha sat a` to the slope), so the split runs' rounding
below does not reach it.

A split non-local run is 1.06 to 2.61 times MLX's at every shape, growing
with the steps (at 1024 x 9 Lie, 6.9e-6 at 40 steps and 4.0e-5 at 320, MLX's
2.9e-6 and 2.9e-5). 6b7e97a2 routed it to MLX's product as an unexplained
bias; it is the rounding of the loss factor `sqrt(max(1 - P u, 0))` the
solved step multiplies by. Near 1 the square root halves float32's spacing,
so half its results are near-ties: a correctly rounded one (numpy, `mx.sqrt`,
MLX's graph) takes them down, a mean -0.21 ulp of 1 over sqrt(1 - k 2^-24),
k = 1 to 4000 (all 2000 odd k down, -0.46); Metal's, compiled with the
default fast math (libnlse_metal's `step.cpp`, MLX's `_LOSSY_BODY`), +0.29
(1000 down, 1000 up). The factor is close to 1 whatever alpha while the step
is solved, so the drift is the steps': 2000 x 0.21 x 2^-24 = 2.5e-5. MLX
takes the graph's where non-local (`_nl_factor` by `nl_prop_without_V`) and
the kernel's where local; the native step takes Metal's for both, so a local
run ties and a non-local one does not. 515 x 1, 2000 Lie steps against the
complex128 CPU, mean amplitude error (no Kerr, 1e-5 m length, alpha 200 /m):
native +3.18e-5, MLX -2.96e-5, MLX on Metal's sqrt +3.18e-5 (native's to the
digit), MLX with a factor that does not round near 1 (A + A d, d = -x / (1 +
sqrt(1 - x))) -8.8e-8. With the test's Kerr phase (alpha 20 /m, 1e-4 m),
native errs 9.63e-5 and MLX 4.31e-5: MLX's -0.21 ulp cancels a second drift
of about +2.7e-5 that both show with alpha 0 (native +2.83e-5, MLX +2.72e-5),
the rotation's ("The rotation adds its change", below). Neither is the product's order of sums (every product at one
slice, SK = 1, left Strang at 1024 x 9 at 1.72 and 2304 x 9 at 1.64, 1.73
and 1.66 as built), nor the smoothing (one Lie step of a 1e-12 m length errs
5.2e-8 natively and 5.4e-8 on MLX at 1024 nodes). The native run rounds as a
local MLX run does, so it steps natively; the test holds it within
`RADIAL_SPREAD` of MLX's plus 2^-24 a step (`LOSS_ROUNDING`).

**The loss factor adds its change (2026-12-18).** Every backend's solved step
now rotates the field and adds `r d`, `d = -x / (1 + sqrt(1 - x))`, with one
fma, instead of multiplying by `sqrt(1 - x)`; the frozen and lossless steps
keep their bits. `tests/physics/test_loss_rounding.py` (`NLSE_1d`, 512 points,
2000 Lie steps, alpha 200 /m, n2 0, complex64 against CPU complex128): mean
amplitude drift before / after, local and nl 1e-5 m, CPU -2.95e-5 / +4.9e-7
and -3.00e-5 / +7.0e-7, CL the same, MLX +2.86e-5 / +4.9e-7 and
+2.89e-5 / +6.9e-7; CUDA passes on the box. The residual ~6e-7 is the same on
every backend, so not this factor's. `LOSS_ROUNDING` is gone: the radial
tests pass within `RADIAL_SPREAD` alone. Step time, base 9bb243dc / new, 4
alternating rounds of `benchmarks/profile_backends.py --alpha 10` (M3 Max,
`NLSE`, complex64, split step, round spread 1.01-1.06): CPU 1024² 1.010,
2048² 1.014; MLX 0.991, 0.996; CL 0.974, 1.013. No change past the spread.

**The rotation adds its change (2026-12-18).** A float32 cosine of a small
phase rounds near 1, to 2^-24, so a turn by `cos + i sin` moves the amplitude
at every step: Apple's `sincos` (Metal and its OpenCL) lands 0.2 to 0.43 ulp
high and the error has a mean, NVIDIA's rounds nearly right and it has a spread
alone. Every GPU dialect now turns a field as itself plus its change,
`cos - 1 = -2 sin^2(phase / 2)` and `sin = 2 sin(phase / 2) cos(phase / 2)`
added with one fma, as the CPU's float32 `rotate` did: `nlse_rotate` in
`NLSE/kernels/mlx_source/rotation.metal` (inlined in `kernels.metal` by
`native/metal/CMakeLists.txt`, the header of MLX's `_LOSSY_BODY` and
`_ROTATE_BODY`), in `cl_source/kernels.cl` and in
`cuda_source/nonlinear_step.cuh`, and `chi_advance` in
`shared_source/chi_medium.h`, the chi(I) step of the three. The decay
multiplies the turned field, the solved loss's fma stays last, and the Rabi
turn takes `cos - 1` from the host in float64 on CL, CUDA and MLX's graph
(`templating.rabi_rotation_terms`, one for the three) and from `nlse_turn`'s
half angle in the native Metal step. Fast math keeps the form.

`tests/physics/test_rotation_rounding.py` (512 points, 2000 Lie steps, alpha 0,
complex64 against CPU complex128, points above 5% of the peak; mean / rms of
`|A| / |A_ref| - 1`; M3 Max and RTX 3050), before to after:

| case | backend | before | after |
|---|---|---|---|
| `NLSE_1d`, Kerr 5e-3 rad a step | Metal | +2.99e-5 / 5.54e-5 | +4.7e-8 / 1.87e-6 |
| | MLX graph | +2.90e-5 / 5.41e-5 | +1.1e-7 / 1.92e-6 |
| | Apple CL | +2.9e-5 / 5.4e-5 | +6.5e-8 / 1.91e-6 |
| | CUDA | +4.0e-6 / 2.0e-5 | +4.4e-8 / 1.91e-6 |
| | NVIDIA CL | | +5.2e-8 / 1.94e-6 |
| | CPU complex64 | +1.2e-7 / 1.91e-6 | unchanged |
| Kerr 5e-4 rad | Metal | +4.01e-5 / 6.01e-5 | -2.27e-6 / 8.50e-6 |
| | CPU complex64 | -2.27e-6 / 8.49e-6 | unchanged |
| `CNLSE_1d`, Kerr 5e-3 rad, half its cross phase | Metal | +1.70e-5 / 5.29e-5 | -5.1e-8 / 1.89e-6 |
| | Apple CL, CUDA, NVIDIA CL | | -6.2e-8, -4.5e-8, -3.4e-8 / 1.9e-6 |
| Rabi 1e-2 rad a step, n2 0 | Metal | -3.39e-5 / 3.40e-5 | -8.8e-8 / 1.59e-6 |
| | Apple CL, CUDA, NVIDIA CL | -3.4e-5 mean | -8.3e-8, -7.7e-8, -7.4e-8 / 1.5e-6 |
| | CPU complex64 | -1.06e-7 / 1.52e-6 | unchanged |
| Rabi 3.3e-2 rad | Metal | -1.49e-4 mean | -1.7e-8 |
| chi(I), a lossless Kerr table, 5e-3 rad | Metal, Apple CL | +2.87e-5 / 5.4e-5 | +5.9e-8, +6.1e-8 / 1.9e-6 |
| | CUDA, NVIDIA CL | | +1.6e-7, -2.3e-9 / 1.85e-6 |
| chi(I), 5e-4 rad | Metal, Apple CL | +3.68e-5 / 5.61e-5 | -2.27e-6 / 8.50e-6, as CPU |

The radial drift this section's "Open" held (515 x 1, Kerr, MLX +2.01e-5) was
this rounding: -7.3e-7 after, native -7.2e-7. Split `RADIAL_SPREAD` goes 1.4
to 1.6: native/MLX over the 20 split shapes of `test_metal_segment.py` was
0.86-1.11 and is 0.63-1.46, mid-staged Strang (4000 x 9) native 3.85e-5 to
1.64e-5 and MLX 4.47e-5 to 1.12e-5, the product's round-off now alone; RK4
keeps its bits.

Step time, fix / base 3f0b2b67, 4 alternating rounds of
`benchmarks/profile_backends.py` (complex64, Lie split step, 1024² then 2048²;
the rounds of one side spread 0.1 to 9%, the cells marked * 13 to 40%):

| step | MLX (Metal) | Apple CL | CUDA | NVIDIA CL |
|---|---|---|---|---|
| `NLSE` | 0.996, 1.019 | 0.996, 1.005 | 0.997, 0.980 | 1.000, 1.000 |
| `NLSE`, alpha 10 | 0.992, 1.014 | 1.003, 1.007 | 0.995, 0.977 | 1.000, 1.001 |
| `CNLSE` | 0.997, 1.002 | 0.997, 1.000 | 0.999, 1.004 | 1.001, 1.035* |
| chi(I), a Kerr table | 0.991, 1.034* | 1.020, 1.017* | not timed | not timed |

No cell moves past its spread; `NLSE` on Metal at 2048² reads 1.4 to 1.9% up
in both of its cells, inside it (1.4 to 3.8%). MLX's graph (libnlse_metal
off, 100 Lie steps, the best of 5 runs) pays. As MLX ops the turn took a
lossless step from 0.794 to 0.920 ms at 1024² and 16.9 to 19.8 ms at 2048²
(1.158, 1.170) and a coupled step with a Rabi term from 3.05 to 2.98 and 54.6
to 52.9 ms (0.976, 0.969). As one Metal kernel (`_ROTATE_BODY`, the native
step's arithmetic; kept) the lossless step is 0.771 to 0.861 and 16.6 to 18.4
ms (1.116, 1.105) and the coupled one 3.00 to 3.07 and 55.1 to 57.8 ms (1.026,
1.049). The solved loss's kernel turns inside itself: 0.998, 0.994. See
"Open".

**Speed.** The native product steps where it is at least `NATIVE_MARGIN`
faster, measured per device: `metal_tuning.hankel_product` times each after a
warm-up, `TUNE_PASSES` passes the second reversed, takes the native one where
it needs at most 0.95 of MLX's time, and caches the choice per device, rows,
nodes, non-locality, MLX version and libnlse_metal ABI. The native step is
the Lie step the coalescedMemory tuner times on a radial context, its
nonlinear pass included; MLX's, the solver's kernels for the same step
(`mlx_kernels.radial_multiply`, then `square_mod_nl_prop`; non-local, the
intensity smoothed by two products more and `nl_prop_without_V`), over
`PRODUCT_STEPS` = 100 steps: at 20 the run's fixed cost spread the times 16
to 80% run to run, at 100 by 1 to 13%. An MLX failure (a `RuntimeError`,
such as an allocation over the largest buffer) times as inf.

The margin is the spread of one measurement: native/MLX, local, 10
measurements each the min of `TUNE_PASSES` (M3 Max, MLX 0.32):

| nodes x rows | median | min-max | most from the median |
|---|---|---|---|
| 1024 x 9 | 0.828 | 0.801-0.968 | 0.169 (one of 10) |
| 1536 x 9 | 1.020 | 0.971-1.051 | 0.048 |
| 2048 x 9 | 1.003 | 0.998-1.016 | 0.013 |
| 2048 x 16 | 1.030 | 1.006-1.048 | 0.023 |
| 2048 x 64 | 1.042 | 1.037-1.062 | 0.019 |
| 3072 x 9 | 1.109 | 1.106-1.144 | 0.031 |
| 4096 x 16 | 1.074 | 1.055-1.088 | 0.017 |

Non-locality changes the choice, the method does not. Whole runs
(`benchmarks/radial_step.py`'s medium, 200 steps of 10 µm, the min of 3
after a warm one), native/MLX:

| nodes x rows | Lie local | Lie non-local | RK4 local | RK4 non-local |
|---|---|---|---|---|
| 515 x 64 | 0.67 | 0.65 | 0.64 | 0.69 |
| 1024 x 9 | 0.85 | 0.58 | 0.71 | 0.60 |
| 1536 x 9 | 0.96 | 0.72 | 0.89 | 0.74 |
| 2048 x 9 | 0.93 | 0.76 | 0.92 | 0.80 |
| 2048 x 16 | 0.96 | 0.78 | 0.89 | 0.82 |
| 2048 x 64 | 1.02 | 0.85 | 1.00 | 0.86 |
| 3072 x 9 | 1.05 | 0.90 | 1.03 | 0.93 |
| 4096 x 9 | 0.84 | 0.75 | 0.79 | 0.76 |
| 4096 x 16 | 1.03 | 0.92 | 0.99 | 0.94 |

Non-local, 2048 x 64, 3072 x 9 and 4096 x 16 go native. RK4's ratio is 0.01
to 0.14 below Lie's, and crosses the margin only at 1536 x 9 and 2048 x 16:
no further than the tuner's Lie step reads above whole Lie runs (1.02 against
0.96, 1.00 against 0.93, 1.03 against 0.96), so the key leaves the method out.

**Shapes.** Error ratios as above, "bench" `benchmarks/radial_step.py`'s ms
a step from the speed table above, "tuner" `_time_product`'s ms a step (the
min of 3), and the product `hankel_product` chose for a local split or RK4
run on the M3 Max, before the margin (at 0.95, 1536 x 9 and 64 go to MLX's
by these times); "-" not measured, at 2048 x 16 the product already routed
to MLX's.

| nodes x rows | class | Lie | Strang | RK4 | RK4 non-local | split non-local | bench a4e31ca1 / native / MLX | tuner native / MLX | product |
|---|---|---|---|---|---|---|---|---|---|
| 512 x 1 | narrow | 0.97 | 0.99 | 0.82 | 1.14 | 1.26-2.01 | - | 0.0293 / 0.0689 | native |
| 515 x 9 | mid | 1.10 | 0.97 | 1.21 | 1.02 | - | - | 0.0518 / 0.0772 | native |
| 515 x 64 | wide | 1.02 | 1.00 | 0.98 | 0.75 | 1.06-1.87 | - | 0.0633 / 0.0877 | native |
| 1024 x 1 | narrow | 0.95 | 1.01 | 1.09 | 1.02 | - | 0.0299 / 0.0321 / 0.0725 | 0.0314 / 0.0705 | native |
| 1024 x 9 | mid | 1.15 | 1.10 | 0.97 | 1.09 | 1.73-2.61 | - | 0.0647 / 0.0766 | native |
| 1024 x 12 | mid | 0.89 | 0.92 | 0.94 | 1.46 | - | - | 0.0648 / 0.0762 | native |
| 1536 x 9 | mid | 0.94 | 1.09 | 2.10 | 0.74 | 1.24-1.28 | - | 0.1048 / 0.0991 | native |
| 1536 x 64 | wide | 0.99 | 1.08 | 1.35 | 1.15 | 1.07-1.56 | - | 0.1845 / 0.1918 | native |
| 2048 x 1 | narrow | 1.17 | 1.03 | 1.44 | 0.26 | - | 0.0720 / 0.0747 / 0.1207 | 0.0726 / 0.1157 | native |
| 2048 x 8 | narrow | 0.97 | 1.01 | 1.48 | 0.72 | 1.40-1.51 | 0.0872 / 0.0904 / 0.1254 | 0.0874 / 0.1163 | native |
| 2048 x 9 | mid | 1.01 | 1.12 | 0.96 | 0.68 | - | 0.1280 / 0.1355 / 0.1401 | 0.1317 / 0.1283 | MLX |
| 2048 x 16 | mid | - | - | - | - | - | 0.1323 / 0.1408 / 0.1421 | 0.1353 / 0.1281 | MLX |
| 2048 x 64 | wide | 1.01 | 0.94 | 0.81 | 0.87 | 1.38-1.43 | 0.3113 / 0.3152 / 0.3077 | 0.3096 / 0.2971 | MLX |
| 2304 x 9 | mid | 0.97 | 0.97 | 1.62 | 0.81 | 1.32-1.66 | 0.2060 / 0.1837 / 0.1586 | 0.1811 / 0.1466 | MLX |
| 3072 x 9 | mid | 0.92 | 1.01 | 1.07 | 0.85 | 1.33-1.36 | 0.2679 / 0.2814 / 0.2474 | 0.2409 / 0.2200 | MLX |
| 4000 x 9 | mid_staged | 0.99 | 1.00 | 0.92 | 1.79 | 1.12-1.38 | - | 0.4855 / 0.4461 | MLX |
| 4096 x 1 | narrow | 0.99 | 1.02 | 0.53 | 1.56 | - | 0.3762 / 0.3762 / 0.4069 | 0.2923 / 0.3169 | native |
| 4096 x 9 | mid_staged | 0.99 | 0.99 | 0.84 | 0.72 | - | 0.3928 / 0.4534 / 0.5553 | 0.4265 / 0.4875 | native |
| 4096 x 16 | mid_staged | 1.05 | 1.00 | 0.84 | 0.94 | 1.23-1.63 | 0.4098 / 0.4726 / 0.4651 | 0.4390 / 0.4064 | MLX |

The tuner and the benchmark agree on every choice they share but 2048 x 9
and 16, within 1 to 6% either way. Not reached: a4e31ca1's speed at 4096 x 9
and 16 (13% less time), which came from the interleaved slices that cost RK4
its precision; native stays 12 to 18% ahead of MLX's at 4096 x 9 and leaves
4096 x 16 to it.

## Open

**A radial tuner that times whole runs.** `_time_product`'s Lie step reads 2
to 7% above a whole Lie run's native/MLX at 1536 to 2048 nodes (above), and
one of 10 measurements at 1024 x 9 strayed 0.17 from the median. Timing a
segment's own run would drop that bias; not done.

**Decay factors near 1.** `exp(-dz Im V)` and the frozen loss's
`exp(-alpha sat dz)` round near 1 as the cosine did (2^-24, the exp's bias),
on every backend; unchanged.

**MLX's graph turn costs a lossless step 11%.** `_rotated`'s kernel is a pass
of its own after the graph's ("The rotation adds its change"). A lossless
kernel that computes its own phase, as `_LOSSY_BODY` does, would be one pass
for scalar parameters; a batched parameter or a broadcast potential would keep
two. Not done: libnlse_metal steps these runs unless it declines the segment.

**What the interpreter costs a short step.** The same tree and library run the blocked
CPU split step at 1024² 7% slower under Homebrew's Python 3.13.18 than under miniforge's
3.13.13 (0.78 to 0.80 against 0.72 to 0.74 ms a step, M3 Max, `complex64`, 3 rounds),
and one OpenCL sample read 0.13 ms under miniforge against 0.20 to 0.22. The unblocked
step and RK4 do not differ. Not looked into; until it is, compare trees under one
interpreter.

**The absorbing-potential half of the lossy step.** The solved real-space steps
cover the medium's losses against a real potential. A complex potential adds a
decay that saturation does not touch, so it is applied with `|A|^2` frozen, and
such a run is still first order and does not merge its Strang halves.

**Whether a 1D plan can be made to take a callback.** `NLSE_1d` and `CNLSE_1d`
cannot fuse, because CuPy's one-dimensional plan path raises on the way into
`get_fft_plan` (`_JITCallbackManager` has no `cb_load_aux_arr`) — a CuPy bug,
not a cuFFT limit, so it may fix itself. Reaching `PlanNd` for a rank-1
transform, if it accepts one, would sidestep it without waiting.

**RK4's copy before each CPU transform.** Closed for the grids of powers of two
("RK4 in the mixed domain on the CPU"); left for the other lengths and for coupled,
non-local and chi(I) runs. A slope starts with `k[:] = A_in`
(`_RK4_rhs` in `solvers/rk4.py`), a single-threaded numpy copy, because the
CPU plans transform in place; CUPY and OpenCL transform inside their fused stage and
never run this slope when `nl_length` is 0 (a non-local run still does), and MLX's
whole-step kernel skips it for a plain field. It is
what the per-call trace leaves "outside kernels" (the split step leaves 0.01 ms
there): four copies a step, 0.56 / 2.26 / 9.31 ms at 1024² / 2048² / 4096²
complex64 on the M3 Max (10 / 8 / 6 % of a step) and 3.08 / 10.2 / 39.8 ms on
the Ryzen 3 4100 (7 / 6 / 5 %), `benchmarks/trace_solvers.py --methods RK4
--per-call`, 200 steps, 2026-12-04. An out-of-place forward FFTW plan (read
`A_in`, write `k`) would remove it, and would also save the unblocked
complex64 split step its copy pass. Not built. The transforms themselves are
55 to 69 % of the step: blocking them is the larger gain, and needs the same
out-of-place linear step.

**Whether alignment matters once the nonlinear loops vectorize.** Grid-stride
was rejected against loops that could not vectorize at all (see above). Now
that the lossless ones do, the question is live again, and `backends/cpu.py`
allocates with plain `np.zeros` since pyFFTW's aligned allocator went away.
