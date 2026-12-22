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

## Long runs

Every backend cuts a run into calls of about 0.1 s, so Ctrl-C stops it between
two calls. With a callback a call is one step, unless every callback says how
many it can skip ([`steps_ahead`](callbacks.md#skipping-steps-steps_ahead)).
With an excitation the run calls itself, a call is one step: a custom one, or
`DDGPE`'s `laser_excitation` beside another callback or with time profiles that
are not 1D NumPy arrays.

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
points per axis; what each gains is in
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
10%. It takes uncoupled fields, one or a batch, in a Kerr medium of one value a
field; the linear step of the other runs goes through its passes too. While it
lasts, a run holds one more field in memory, four with RK4.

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

CuPy runs hand-written CUDA kernels (`kernels/cuda_source/kernels.cu`) and cuFFT, applies the propagator and, where it can, the nonlinear step from cuFFT store callbacks, and replays a step from a CUDA graph.

:::{figure} img/performance/cufft-store-callbacks.svg
:alt: Above, a step as four separate passes, forward FFT, propagator multiply, inverse FFT and nonlinear step, moving 32, 24, 32 and 24 B a point to and from memory, the propagator a grid. Below, the same step as two transforms, 32 and 40 B: the forward transform's store multiplies by two factor vectors held in cache, the inverse transform's store applies the nonlinear step.

Store callbacks fold the propagator into the forward transform and the
nonlinear step into the inverse: 72 B a point instead of 112, the
complex64 increment's read included
([what a step moves](performance.md#what-a-step-moves),
[what the machine allows](optimization-log.md#what-the-machine-allows),
[optimization log](optimization-log.md#cuda-cupy)).
:::

A batch whose parameters differ between members, or that shares one potential, is launched one member at a time inside that graph; its transforms stay one batched plan. A local, undriven, one-component complex64 segment of 1D lines or 2D grids of 256 to 4096 points per axis, under Lie, Strang or Yoshida, with no potential or a real one that broadcasts to the field and alpha, n2 and Isat each shared by the batch or one per member, or all three on the grid, read from maps at each point, runs instead in CUPY's own fused-axis passes (`kernels/shared_source/fused_axis.h`, one source for CUDA and OpenCL, compiled by NVRTC like `kernels.cu`): the field stays in real space between steps, so a 2D step takes two passes, col_pass reading the field and writing the increment's buffer and line_pass reading both and writing the field, 40 B a point, and a 1D step one, against four sweeps through cuFFT. Where its propagator is a product of one factor per axis, as `NLSE`'s and `GPE`'s are, a 2D step of one field may share its passes with its neighbours: the linear step along each axis commutes with the other's, so a pass transforms one axis there and back and adds its increment in place, closing one step and opening the next, and n steps take n + 1 passes of 16 B a point. A non-local step then takes three passes, the intensity smoothed between two transforms of the field along one axis, and an RK4 step four, one a stage; both are for a Kerr medium on a grid, the non-local one split and with a response made of products of one factor per axis, the RK4 one local. The tuner says which of these a grid takes. A coupled pair (`CNLSE`) of the same precision, lengths and splittings takes the same two passes: col_pass takes both components in one launch, each by its own propagator's row factor, and pair_pass transforms a line of each component in one block, so that the two meet at every point for the coupled nonlinear step and the Rabi rotation; its potentials are real and its constants numbers, shared by the batch or one per pair. A `DDGPE` pair, whose exciton's propagator is one number and whose cavity's is no product of row and column factors, transforms the cavity alone: polariton_col takes its whole propagator down the columns of its line transform, and polariton_pass brings the lines back, steps both components and takes the cavity's lines forward again. The drive of `DDGPE.laser_excitation` is added in that pass, between two steps; a run beside another callback opens and closes at each step, at the cost of one more line pass. A pair with a constant on the grid or under RK4, and a reservoir, step through cuFFT. Elsewhere a run opens with a pass of its own only for Strang's and Yoshida's opening half nonlinear step, so a run of one step, as each step is beside a callback, costs a Lie step of a field or of a `CNLSE` pair no extra pass.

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

The points each thread holds, and the columns a col_pass block takes, are measured once per device name, grid shape, number of transformed axes, potential or none, one field, a `CNLSE` pair or a `DDGPE` pair, cuFFT's step, a split step, a non-local one or an RK4 one, whether passes of one axis each can take it, and versions of the driver, the CUDA runtime, cuFFT and CuPy. The fastest column and line passes, and the fastest passes of one axis each, are then raced against the step the run would take on cuFFT's path, its nonlinear step in a store callback or in a kernel of its own (a line's, a chi(I) or gridded medium's, a parameter sweep's, a potential shared by a batch's), and the winner is kept in `cuda_tuning.json` ([Cache files](environment.md#cache-files)) and for the rest of the process. Where cuFFT's step fails or finds no memory beside the passes, they serve for the rest of the process and nothing is cached. A process that finds another one measuring waits up to 60 s for it and takes what it cached; past that, it steps on cuFFT and does not wait again. The first run on a new length also waits while NVRTC compiles the passes ([how long](performance.md#one-time-costs)), once per CuPy kernel cache. A pass that fails to compile or launch leaves the run to cuFFT, after one warning a process.

### OpenCL

The OpenCL backend uses native C kernels (in `NLSE/kernels/cl_source/kernels.cl`) for maximum performance. These replace PyOpenCL array expressions to avoid implicit kernel launches and temporary buffer allocations. They are built with `-cl-mad-enable` and nothing else: relaxed math
lets the compiler reassociate, and a kernel that reads a potential and its
generated no-V twin are not the same expression to reassociate, so a *zero*
potential changed the result on POCL. DDGPE's noise
(`NLSE/kernels/cl_source/noise.cl`) is a program of its own, built with no
option and `FP_CONTRACT OFF`, so that it draws the bits of every other backend.

On a GPU, the complex64 segments CUPY's fused-axis passes serve
([CUPY](#cupy)) run in the same passes here, built from the same source
(`kernels/shared_source/fused_axis.h`), a `CNLSE` or a `DDGPE` pair and its
drive included: two passes a 2D step, one a 1D step, against VkFFT's separate transforms and the kernels between them. What a pass
is built with follows from what the device reports, its local memory and
work-group size: the points a work-item holds, the columns a group takes,
whether the real and imaginary parts cross local memory at once or in turn
(half the local memory, twice the barriers), and the padding of a line. The
tuner is CUPY's (`backends/pass_tuning.py`): it measures these once per device,
driver and VkFFT version, races the fastest against VkFFT's step, and keeps the winner in
`cl_tuning.json` ([Cache files](environment.md#cache-files)). A `CNLSE` pair takes two lines in one
group, so its longest lines need twice the local memory of a field's: with the
32 KiB of an M3 Max, a pair 4096 points wide keeps VkFFT's path. So does
everything else: complex128, other lengths, volumes, OpenCL on a CPU (PoCL), and
RK4 or a non-local response on a line, in a pair, in a chi(I) medium, together, or
where the propagator or the response is no product of one factor per axis.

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

Classic RK4 (`method=Method.RK4`) runs there too, on the full dispersion
operator, for the same lines, planes, volumes, potentials, losses, responses
and batches. `CNLSE` and `CNLSE_1d` run there as well, split or RK4, each pair
of components as two members, the potential shared by every pair or one per
pair: a `CNLSE` split step on each component's separable propagator, the rest on
full ones.

A plane of powers of two from 32 to 4096 a side, on the separable propagator,
runs each linear sub-step as two passes in place, the columns then the lines,
each a transform, its product, the inverse and the add. The second takes the
Kerr interaction too (its saturation, loss and potential); a `chi` table, a
non-local response and a pair of components keep it in a pass of its own. The
tuner times them against VkFFT's step without interaction, once per grid for a
lone plane and once for a batch, and takes them where they are 5% faster
(`metal_tuning.NATIVE_MARGIN`).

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
