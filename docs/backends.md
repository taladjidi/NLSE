# Backends

NLSE supports multiple compute backends to run on different hardware. Each backend provides array operations, FFT planning and execution, and numerical kernels.

The backends, their libraries and what each supports are tabled in the
[API reference](api/index.md#backends);
[How to choose or force a backend](how-to/choose-a-backend.md) picks one.
This page says how they differ; [Performance](performance.md) measures what
they cost.

## Batches and double precision

Every backend takes a batch of every solver, the coupled ones included;
how each runs it, and what it costs, is in
[What a batch costs](how-to/broadcasting.md#what-a-batch-costs). A
`complex128` field on a backend without double precision (MLX, an OpenCL
device without fp64) is the exception: the solver moves it to the fastest
backend that has double precision, with a warning, raises
`NotImplementedError` if none is installed, and stays there for its later
runs.

## Threads and processes on CPU

The CPU kernels run on libnlse_cpu's own pool of `NLSE_CPU_THREADS` threads.
Python threads may call them at once, but the pool takes one call at a time:
the calls queue, each running on every thread of the pool, so Python threads
add no parallelism. A child forked from a process that has run one runs them
too.

## Threads on a GPU

Python threads may run solvers on one GPU backend at once, each its own
solver, and get the fields each run gives alone. CUPY takes one run at a
time, callbacks included: the others wait, so a callback must not wait for
a run in another thread. OpenCL and MLX interleave the runs' launches.

## Long runs

Every backend cuts a run into calls of about 0.1 s (0.5 s on the CPU), so Ctrl-C
stops it between two calls. Without a callback each call takes an even number of
steps, but for the last: a step in passes of one axis begins each call on the
lines, and a cut after an odd number would swap the axes.

Where the clock cuts a run can still change its field at round-off: with
`Splitting.YOSHIDA` on MLX, and on the CPU for an uncoupled 2D field on a grid of
powers of two (5e-7 of the peak over 60 steps at 256x256 in `complex64`). Two
identical runs may then differ, by more where the propagation itself amplifies
round-off. With `NLSE_CPU_BLOCKING=0` the CPU gives the same field each time.

With a callback a call is one step, unless every callback says how many it can
skip ([`steps_ahead`](callbacks.md#skipping-steps-steps_ahead)). An excitation of
your own makes every call one step. So does `DDGPE.laser_excitation` beside
another callback, or with time profiles that are not 1D NumPy arrays.

## NLSE_radial's transform

`NLSE_radial` transforms by a product with a dense matrix, not an FFT
([the Hankel transform](numerical_methods.md#the-quasi-discrete-hankel-transform)),
each backend its own way:

- CPU: `libnlse_cpu` reads the matrix's upper triangle in tiles of 256 nodes,
  packed once, each tile's sums its own, so a result's bits do not depend on
  `NLSE_CPU_THREADS` nor on a row's place in a batch. They depend on the
  instruction set (`nlse_cpu_isa`, FMA on AVX2 and NEON): two machines may
  differ in the last bits.
- CUPY and CL: one hand kernel, `NLSE/kernels/shared_source/radial_product.h`,
  a group per output node. cuBLAS is faster from 2 rows at 2048 nodes, but
  CuPy refuses it inside the CUDA graph a run's steps are captured in.
- MLX: libnlse_metal's own matrix product, inside the step's native run (a chi
  table's too). MLX's matrix product steps the line instead, within float32
  precision of it, where the native step cannot take the run (a drive; an
  alpha, n2 or Isat array that does not broadcast to the field, or a
  non-positive Isat; a non-local run of one node; an RK4 run whose parameters
  batch wider than the field; a subclass with its own product; libnlse_metal
  missing or failing, warned once a process), and where the native product is
  not at least 5 % faster on this device. That is timed once per device, rows,
  nodes, non-locality, MLX version and libnlse_metal ABI and cached with the
  Metal tuning; `NLSE_FORCE_TUNING=1` times again, and MLX's product steps
  while another process times
  ([optimization log](optimization-log.md#which-product-steps-a-radial-line-2026-12-18)).

  A complex128 field never reaches it: MLX has no float64, so the run moves
  to the CPU and says so.

The measurements are in the [optimization log](optimization-log.md#nlse_radial).

## Measured speed

The step times on an Apple M3 Max and on an RTX 3050 with a Ryzen 3 4100,
their share of each ceiling, the bytes each path moves and why are in
[Performance](performance.md).

## Performance Tips

### Grid sizes

Use grid sizes that are powers of 2 (e.g., 256, 512, 1024, 2048) or have low prime factors. FFT performance drops significantly with large prime factors. On CUPY the
split step's cuFFT store callbacks carry the propagator and the nonlinear
step, and CUPY's fused-axis passes serve only 256, 512, 1024, 2048 and 4096
points per axis (64 to 4096 on a volume); what each gains is in
[Performance](performance.md#cupy-callbacks-and-fused-passes).

### The CPU transform

[FFTW 3.3.11](https://www.fftw.org/), built from source into the native
library `libnlse_cpu` with every SIMD flavour of the processor (SSE2, AVX and
AVX2 on x86-64, NEON on arm64), picked at run time, on the library's threads.
A grid's transform is planned with `FFTW_MEASURE` the first time it runs on
a machine ([how long](performance.md#one-time-costs)). What FFTW learned, its wisdom, is
kept in `fftw_wisdom/` in the cache directory, and later processes plan from
it in milliseconds, to the same plan and so the same bits. The blocked step
stages each row (below), which reads the field in order; its row plans are measured
when the step is tuned, five times, and the fastest in the step is kept in a
wisdom file of its own. FFTW replaced `scipy.fft`
([how much faster](performance.md#fftw-against-scipyfft)). Other dtypes,
such as `clongdouble`, still go to `scipy.fft`.

:::{figure} img/performance/cpu-staged-row.svg
:alt: A row of the field is copied into its thread's aligned buffer, then FFTW transforms the buffer out of place, writing the result back into that row.

A staged row: copied into a buffer of its thread, then transformed from
there back into the field.
:::

### Tuning the CPU step

On a 2D grid whose two lengths are powers of two, 64 or more, the CPU split
step keeps the field transformed along x from one step to the next, so a step
is two passes over the field where the unblocked one makes seven: the columns,
forward, times the propagator and back; then the rows, back to space, stepped and
forward again. A run opens and closes on a pass over the rows of its own. The
transforms there are the library's own: they leave the frequencies out of order,
which the propagator is put in too, so nothing is reordered
([optimization log](optimization-log.md#the-cpu-split-step-held-in-the-mixed-domain-2026-12-21)).
Only its thread count is measured, against the unblocked step it must beat by
10%. It takes the split and RK4 steps of uncoupled fields, one or a batch, in a
Kerr medium of one value a field. A coupled, non-local or chi(I) run takes its
linear steps in the same passes. While it
lasts, a run holds one more field in memory, four with RK4.

A line of a power of two points, 64 or more (`NLSE_1d`, and the pairs of
`CNLSE_1d`, with their Rabi coupling), fits in one core's cache. In a split step
of a local Kerr medium, a thread takes one line, or one pair, through all the
steps of a run, or up to the next callback, with the same transforms, then takes
the next of the batch ([optimization
log](optimization-log.md#a-line-stays-in-its-core-2026-12-22)). With as many
lines as threads, or more, nothing is tuned. With fewer, threads are left idle
that FFTW and the kernels would use, so the first run on that many lines of that
length and dtype races the two and keeps the usual step unless a line to a
thread beats it by 10%. A pair is raced as one: its line step, coupled, against
the usual step of as many uncoupled lines, which costs less. Each parameter must
have one value a line; V may vary along it.

On the other grids, a 2D split step can run in blocks sized to the processor's
caches.

:::{figure} img/performance/cpu-blocked-step.svg
:alt: Above, the unblocked step with each stage its own pass over the whole field: row FFTs, column FFTs, the propagator, inverse column FFTs, inverse row FFTs and the nonlinear step, 16 B a point each but the propagator's and the nonlinear step's 24. Below, the blocked step's three passes, 16 B a point each but the last one's 24: the forward FFT of each row of a thread's share; a band of columns gathered into the thread's scratch block, transformed along y there and scattered back; the inverse FFT of a block of rows followed by its nonlinear step.

The unblocked step makes a pass over the whole field for each stage; the
blocked one makes three passes over blocks that stay in cache
([optimization log](optimization-log.md#cpu-native-kernels-and-fftw)): 56 B a
point against 112, the complex64 increment's read included
([what a step moves](performance.md#what-a-step-moves)).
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
gathering its columns 8 and 16 field rows at a time. The best block is timed
with its scratch rows padded by 128 B and without, side by side, and the
padded one must win by 10% to be kept. Where libnlse_cpu can stream (x86-64),
the block, its tile and its pad are chosen once writing the columns back past
the caches and once plain, the two timed side by side and the faster kept.
Then the blocked step must win by 10% to be chosen. The usual step's
transforms are timed on all the native pool's threads, 3/4 of them and, on
macOS, the fastest cores', and the fastest count is kept. The answer goes to
`cpu_blocking.json` in the cache directory
([Cache files](environment.md#cache-files));
[Performance](performance.md#one-time-costs) says how long all that takes.

While one process measures, the others take the usual step, do not wait, and
look again every 3 s. Last, the usual step is timed again on each count:
where its best time moved by more than 15%, another process was busy, so the
tuning process takes what it chose, nothing is written, and the next process
measures again. Processes started together load the machine for each other
that way, so none of their tunings is kept.

[How to tune the CPU step](how-to/tune-the-cpu-step.md) measures ahead of
time, measures again, or turns the tuning off.

### CUPY

CuPy runs hand-written CUDA kernels (`kernels/cuda_source/kernels.cu`) and cuFFT, applies the propagator and, where it can, the nonlinear step from cuFFT store callbacks, and replays a step from a CUDA graph. A process keeps its compiled kernels and cuFFT plans for the first GPU it runs on: choose another with `CUDA_VISIBLE_DEVICES`.

:::{figure} img/performance/cufft-store-callbacks.svg
:alt: Above, a step as four separate passes, forward FFT, propagator multiply, inverse FFT and nonlinear step, moving 32, 24, 32 and 24 B a point to and from memory, the propagator a grid. Below, the same step as two transforms, 32 and 40 B: the forward transform's store multiplies by two factor vectors held in cache, the inverse transform's store applies the nonlinear step.

Store callbacks fold the propagator into the forward transform and the
nonlinear step into the inverse: 72 B a point instead of 112, the
complex64 increment's read included
([what a step moves](performance.md#what-a-step-moves),
[what the machine allows](optimization-log.md#what-the-machine-allows),
[optimization log](optimization-log.md#cuda-cupy)).
:::

A batch whose parameters differ between members, or that shares one potential,
is launched one member at a time inside that graph; its transforms stay one
batched plan.

### Fused-axis passes

CUPY and OpenCL step `complex64` lines and grids of 256 to 4096 points an axis,
and volumes of 64 to 4096, all powers of two, in passes of their own
(`kernels/shared_source/fused_axis.h`, one source for both), where the tuner
finds them faster. The field stays in real space between steps: a pass
transforms one axis there and back, multiplies by the propagator's factor in
between, and the last pass of a step takes the nonlinear step too. Through
cuFFT, a 2D step sweeps the field four times.

| Run | Passes a linear sub-step | Conditions |
|-----|--------------------------|------------|
| One field on a line | 1, many a launch | |
| One field on a grid | 2 | |
| One field on a grid, axes in turn | 1, and one more a launch | a propagator that is a product of one factor per axis (`NLSE`, `GPE`) |
| One field on a grid, non-local | 3 | as above, for the response too; Kerr medium |
| A `CNLSE` pair on a grid, non-local | 3 | as above, the constants shared by the batch or one per pair |
| One field on a grid, RK4 | 4 a step | as above; Kerr medium, local |
| One field on a volume (`NLSE_3d`) | 2, and one more a launch | a propagator that is a product of one factor per axis; local medium |
| A `CNLSE` or `CNLSE_1d` pair | as one field, 1 or 2 | Kerr medium, constants shared by the batch or one per pair |
| A `DDGPE` pair | 2 | the drive of `laser_excitation` included |

All of them take a batch, a potential that is absent or real, and every
splitting. One field's `alpha`, `n2` and `Isat` are shared, one per member, or
maps over the grid; its medium may be a chi(I) table. Everything else steps
through cuFFT or VkFFT: `complex128`, other lengths, a complex potential, a
reservoir, a pair with a constant on the grid, RK4 on a pair, a non-local
response on a `DDGPE` pair, and either on a line, on a volume or in a chi(I)
medium.

With the axes in turn, a step shares its passes with its neighbours: the linear
steps along the two axes commute, so a pass closes one step and opens the next,
and n steps take n + 1 passes of 16 B a point, against 40 B a point for the two
passes of a step. A launch of one step, as beside a callback, has no neighbour
to share with. On a volume, the passes along x and t are those of a grid, and
one along y, a linear step alone, goes between them: 32 B a point and a step.
With two passes a step, the half nonlinear step that opens a Strang or Yoshida
run takes one more. A `DDGPE` pair transforms its cavity alone, since its
exciton's propagator is one number.

On lines, one launch takes many steps: a line, or a pair's two, goes back to
local memory after its nonlinear step instead of being written out. A launch
holds up to 64 linear sub-steps (`STEPS_A_LAUNCH`; a Yoshida step has three) or
14 ms of an RTX 3050 (`LAUNCH_POINT_STEPS`), the shorter, and ends where a
callback looks. The field has the bits of one step a launch.

:::{figure} img/performance/cupy-fused-axis.svg
:alt: Above, a step through cuFFT as four sweeps of the field, two per transform. Below, the fused-axis step: from the field in real space, col_pass transforms each column along y, multiplies by the propagator's row factor and transforms back; line_pass transforms each line along x, multiplies by the column factor, transforms back and applies the nonlinear step, leaving the field in real space for the next step.

A 2D step in fused-axis passes: one sweep down the columns, one along the
lines ([optimization log](optimization-log.md#cuda-cupy)).
:::

:::{figure} img/performance/cupy-thread-placement.svg
:alt: A line of 16 points coloured by thread: thread j holds points j, j + 4, j + 8 and j + 12 in its registers, so the four threads read four adjacent points at a time. Below, the shared memory the stages exchange through: a real and an imaginary plane of 16 floats, each followed by one float of padding. At right, col_pass: a block of two adjacent columns, thread j·C + c holding points j + m·T of column c.

Slot m of thread j holds point j + m·T of its line
([`fused_axis.cu`](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L54) at commit 93d69b7, loaded at
[line 176](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L176) and [line 223](https://github.com/taladjidi/NLSE/blob/93d69b7963cee8da28d7572d314da09e648c6401/NLSE/kernels/cuda_source/fused_axis.cu#L223)), T = N/E threads holding
E = 2 to 16 points each ([optimization log](optimization-log.md#cuda-cupy));
col_pass gives a block 4, 2 or 1 columns, the fastest as measured. Drawn with N = 16,
E = 4.
:::

The points each thread holds and the columns a group takes are measured once
per device, grid and kind of run ([Cache files](environment.md#cache-files)).
The fastest two passes, and the fastest passes of one axis each, are then raced
against the step the run would take on cuFFT, and the winner is kept in
`cuda_tuning.json` and for the rest of the process. Where cuFFT's step fails or
finds no memory beside the passes, they serve for the rest of the process and
nothing is cached. A process that finds another one measuring waits up to 200 s
for it and takes what it cached; past that, it steps on cuFFT and does not wait
again. The first run on a new length also waits while NVRTC compiles the passes
([how long](performance.md#one-time-costs)), once per CuPy kernel cache. A pass
that fails to compile or launch leaves the run to cuFFT, after one warning a
process.

### OpenCL

The OpenCL backend uses native C kernels (in `NLSE/kernels/cl_source/kernels.cl`) for maximum performance. These replace PyOpenCL array expressions to avoid implicit kernel launches and temporary buffer allocations. They are built with `-cl-mad-enable` and nothing else: relaxed math
lets the compiler reassociate, and a kernel that reads a potential and its
generated no-V twin are not the same expression to reassociate, so a *zero*
potential changed the result on POCL. DDGPE's noise
(`NLSE/kernels/cl_source/noise.cl`) is a program of its own, built with no
option and `FP_CONTRACT OFF`, so that it draws the bits of every other backend.

On a GPU, OpenCL steps the same runs in the same passes as CUPY ([the
table](#fused-axis-passes)), built from the same source. What a pass
is built with follows from what the device reports, its local memory and
work-group size: the points a work-item holds, the columns a group takes,
whether the real and imaginary parts cross local memory at once or in turn
(half the local memory, twice the barriers), and the padding of a line. The
tuner is CUPY's (`backends/pass_tuning.py`): it measures these once per device,
driver and VkFFT version, races the fastest against VkFFT's step, and keeps the winner in
`cl_tuning.json` ([Cache files](environment.md#cache-files)). A `CNLSE` pair takes two lines in one
group, so its longest lines need twice the local memory of a field's: with the
32 KiB of an M3 Max, a local pair 4096 points wide keeps VkFFT's path. OpenCL
on a CPU (PoCL) always does.

### MLX

The MLX backend leverages Apple Silicon's unified memory architecture. It uses lazy evaluation -- computations are deferred and batched for efficiency.

On macOS, a complex64 split-step segment of a line (`NLSE_1d`), a plane or a
volume (`NLSE_3d`) runs on the native Metal step (`libnlse_metal`, VkFFT, and
the `_nlse_mlx` extension beside it, built against MLX 0.32.0: the `mlx` extra
pins it, and another MLX raises `ImportError`): Lie, Strang and Yoshida
splittings, with or without loss, a real or complex potential, a separable or
full propagator, a local or non-local response, and a batch of fields in any
batch shape the solver broadcasts, with n2, alpha and Isat shared or one per
member, and the potential shared or broadcast over the batch.

Classic RK4 (`method=Method.RK4`) runs there too, for the same lines, planes,
volumes, potentials, losses, responses and batches, on the full dispersion
operator or on a term per axis (below). `CNLSE` and `CNLSE_1d` run there as
well, split or RK4, each pair of components as two members, the potential shared
by every pair or one per pair: a `CNLSE` split step on each component's separable
propagator, the rest on full ones.

A local RK4 run of a plane of powers of two from 32 to 4096 a side, whatever its
split step takes, on an operator that is a sum of a term per axis (one the solver
built, with no cross term), may step in four passes of one axis, the columns and
the lines in turn, each ending a stage and opening the next. The tuner times them against the full
operator at the first such run, once per grid for a lone plane and once for a
batch, and takes them where they are 5% faster. That timing takes 0.8 s at
1024x1024, 2.3 s at 2048x2048 and 8 s at 4096x4096 on an M3 Max. Any other RK4
run, a pair's or a non-local one's among them, keeps the full operator.

A plane of powers of two from 32 to 4096 a side, on the separable propagator,
runs each linear sub-step as two passes in place, the columns then the lines,
each a transform, its product, the inverse and the add. The second takes the
Kerr interaction too (its saturation, loss and potential); a `chi` table and a
pair of components keep it in a pass of its own. A scalar non-local run takes
three passes a length of the interaction: the first ends a linear sub-step and
transforms the intensity along the same axis, the second smooths it along the
other axis, the third inverts it, applies the interaction and begins the next
sub-step. Consecutive sub-steps swap the two axes, so none is transformed twice. The
tuner times the two passes against VkFFT's step without interaction, once per grid for a
lone plane and once for a batch, and takes them where they are 5% faster
(`metal_tuning.NATIVE_MARGIN`). At the first scalar non-local run it times the three
passes in the same way, on column counts of their own.

Elsewhere a lone plane on the separable propagator runs each linear sub-step as
one VkFFT convolution, the transforms and the product fused, on a full propagator
grid per sub-step (128 MiB at 4096 x 4096, counted in the context's size) filled
once per step size: by a run of several steps, or by the second of a
callback's one-step runs on that step, a callback that changes the step at
every run keeping the separable step. A grid whose y length is not a power of
two keeps it too, or whose x length has a prime factor above 13, as does one
whose y axis VkFFT splits at the grid's tuned `coalescedMemory` (4096 x 4096
convolves at 8 B, the fastest there, and not above).

Runs with a callback step there too, each launch into a fresh MLX buffer, so a
callback may keep the field it is handed.

A `DDGPE` run whose only callback is `DDGPE.laser_excitation`, its pump and
probe time profiles one-dimensional arrays, has its drive's half kicks between
steps added in the native step (each spatial profile shared or one per member,
the medium local or not), and its first step's opening half on MLX.
Subclasses overriding the split step or RK4 stay on MLX, as does any segment
once the library refuses a run, with one warning. MLX draws `DDGPE.add_noise` in the
backend's own kernel, as every backend does, seeded by `DDGPE.seed`.

A Metal command buffer that fails after a native run was encoded into it (a GPU
hang, or another process's, whose recovery discards the buffers in flight)
leaves the field wrong, and MLX raises for only some failed buffers. The run
raises `NLSE.backends.DeviceError` with Metal's error instead, at the backend's
next evaluation on the thread that issued it (at the latest the end of
`out_field`), as does any error MLX raises evaluating a native run already
issued; nothing steps on MLX in its place, the solver stays usable, and its
next run starts afresh.

Each thread, grid and batch size keeps its context (a context's last result is
an MLX array, which only the thread that made it can evaluate) while the
contexts fit in an eighth of the GPU's recommended working set; past that the
least recent is dropped.
