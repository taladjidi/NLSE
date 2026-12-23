# Environment variables and cache files

What NLSE reads from the environment, and what it keeps on disk between
runs. The build's own variables (`NLSE_FFTW_URL`, `NLSE_FFTW_PREFIX`,
`NLSE_VKFFT_URL`, `NLSE_VKFFT_DOWNLOAD_DIR`) are in
[Installation](installation.md).

## Variables

| Variable | Description |
|----------|-------------|
| `NLSE_BACKEND` | The backend of every solver built while it is set (`"CPU"`, `"CUPY"`, `"CL"`, `"MLX"`), over the `backend=` argument. A backend that is not installed is replaced by the fastest one that is, with a warning; a name that is not a backend raises `ValueError` |
| `NLSE_QUIET` | Set to `1` to silence NLSE's progress messages: tuning, FFTW planning, the CPU kernels' timing, a cuFFT fallback. Warnings (a backend replaced, a field moved to another backend) are Python warnings, filtered with `warnings`, and `verbose=True` prints its timing whatever this says |
| `NLSE_CACHE_DIR` | The cache directory, instead of the platform's (below) |
| `XDG_CACHE_HOME` | On Linux, the base of the cache directory when `NLSE_CACHE_DIR` is unset; `~/.cache` if unset |
| `NLSE_CPU_BLOCKING` | Set to `0` to take neither the blocked nor the mixed-domain CPU step, nor a line to a thread in 1D, for any run, and to measure none. Otherwise the first run tunes each 2D grid and dtype, and each batch of fewer lines than threads. An explicit `tune_cpu_step` call still measures |
| `NLSE_FORCE_TUNING` | Set to `1` to measure the CPU step and FFTW's plans, or the Metal step's or the CUDA and OpenCL fused-axis passes' settings, again, once per grid per process, and the native CPU kernels' task sizes at import, whatever the cache holds |
| `NLSE_CPU_THREADS` | Threads of the native CPU kernels, read at import; by default the CPUs the process may run on. Not an integer from 1 to 2³¹ − 1: `ValueError` |
| `NLSE_NATIVE_LIB_DIR` | A directory to load the native libraries (`libnlse_cpu`, `libnlse_metal`) from instead of the package's `_lib`: a build of one's own. It is the only directory searched; `_nlse_mlx` (macOS) is loaded from it too, and a library of another ABI version than this NLSE calls is refused |

## The cache directory

`NLSE_CACHE_DIR` if it is set. Otherwise `~/Library/Caches/NLSE` on macOS
and `$XDG_CACHE_HOME/NLSE` (by default `~/.cache/NLSE`) on Linux. It is
created when first needed.

## Cache files

| File | Holds | Written |
|------|-------|---------|
| `cpu_blocking.json` | The CPU step's measured blocking, and its transforms' thread count, per grid | By the first CPU run on a grid, or `tune_cpu_step` |
| `cpu_blocking.lock` | The process measuring `cpu_blocking.json` | While it measures |
| `cpu_kernels.json` | The native CPU kernels' task sizes | At the first import on a machine |
| `cpu_kernels.lock` | The process measuring `cpu_kernels.json` | While it measures |
| `cuda_tuning.json` | The CUDA fused-axis passes' shapes, or that cuFFT is faster, per device and grid | By the first CUPY run on a grid the passes serve |
| `cuda_tuning.lock` | The process measuring `cuda_tuning.json` | While it measures |
| `cl_tuning.json` | The OpenCL fused-axis passes' shapes, or that VkFFT is faster, per device and grid | By the first OpenCL run on a GPU of a grid the passes serve |
| `cl_tuning.lock` | The process measuring `cl_tuning.json` | While it measures |
| `metal_tuning.json` | The Metal step's VkFFT settings per grid, which operator steps RK4 there, and which matrix product steps NLSE_radial | By the first run of the native Metal step on a grid, its first local RK4 run, or the first `NLSE_radial` run on MLX |
| `metal_tuning.lock` | The process measuring `metal_tuning.json` | While it measures |
| `fftw_wisdom/` | FFTW's wisdom: one file per FFTW version, dtype, thread count and machine, and per row length for the blocked step's row plans | By the first CPU transform of a grid on a machine, at `FFTW_MEASURE` |
| `fftw_wisdom/*.lock` | The process planning a grid's 2D transform | While it plans |

Deleting a file measures again; so does `NLSE_FORCE_TUNING=1`.

`cpu_blocking.json` is
`{"version": "11", "entries": {key: entry}}`. The key is
`system/machine/cpu/NYxNX/dtype/threads/isa/<FFTW version>`, for example
`Darwin/arm64/Apple-M3-Max/4096x4096/complex64/16/neon/fftw-3.3.11-neon`, where
`cpu` is the processor's name as the system gives it (`sysctl
machdep.cpu.brand_string` on macOS, `model name` in `/proc/cpuinfo` on
Linux), `threads` the size of the native pool the blocked step runs on
(`NLSE_CPU_THREADS`), `isa` the instruction set libnlse_cpu dispatched
(`nlse_cpu_isa`), and the FFTW version names its SIMD flavours. An entry holds:

- `rows`, `threads` (int or null): the block's rows and the threads it runs
  on; both null, with the three below, means the usual step. On a grid of powers
  of two, 64 or more, `threads` alone is set: the step in the mixed domain. Lines
  have entries too, `MxCxNX` in the key (batch, components, points), with
  `threads` alone for a line to a thread.
- `pad_bytes` (int or null): the padding of each scratch row, 128 or 0.
- `tile` (int or null): the rows of the field the column pass gathers at a
  time.
- `streamed` (bool or null): whether the column pass writes back past the
  caches.
- `unblocked_ms`, `blocked_ms` (float, the second null where no block could be
  tried): the usual step's time and that of the best step raced against it.
- `control_drift` (float): how far the usual step's best time moved between
  the start and the end of the measurement; past 0.15 nothing is written.
- `timestamp` (ISO 8601).

The thread count the grid's 2D transforms split over has an entry of its own,
`{"fft_threads": int, "timestamp": ISO 8601}`, under
`system/machine/cpu/NYxNX/dtype/fft-pool-P/<FFTW version>`, `P` being the
size of the native pool (the `NLSE_CPU_THREADS` cap) it was measured on;
never more than the pool. A grid without that entry plans on the pool.
Entries older than 30 days, dated in the future, of another version, or not
of that form are measured again. What is measured, and the margins an answer
must win by, are in [Tuning the CPU step](backends.md#tuning-the-cpu-step).

`cpu_blocking.lock` exists while a process measures and names it (host,
process, thread); one older than 7 minutes is taken over, and the process
that made it then leaves it to the new owner. A process that finds the lock
held runs the usual step and looks again every 3 s.

`cpu_kernels.json` holds the task size of each streaming native
CPU kernel, measured at the first import on a machine: `{key: {kernel:
elements}}`, the key `system/machine/host/isa/threads`, for example
`Darwin/arm64/my-mac/neon/16`, where `isa` is the one libnlse_cpu runs and
`threads` its pool's (`NLSE_CPU_THREADS`). The kernels are `propagator`,
`square_mod`, `rabi`, `axpy` and `slope`. An entry that does not name each
of them at a size the measurement picks from is measured again, as is the
import's own under `NLSE_FORCE_TUNING=1`. A process that finds
`cpu_kernels.lock` held runs on the kernels' default task sizes for its whole
lifetime: it measures at import only, and does not try again.

`cuda_tuning.json` and `cl_tuning.json` are `{"version": "9", "entries": {key:
entry}}`, the key `<shape> <axes>D[ V][ pair| polariton][ fused][ non-local|
RK4][ per axis][ twice][ turned] <device>`: the field's shape, the transformed axes, ` V` when the
run has a potential, what a coupled run is, ` fused` where cuFFT's step takes the
nonlinear step in a store callback, the scheme unless a local split step,
` per axis` where passes of one axis each can take the step, ` twice` where a step applies the real-space terms twice, ` turned` where a Rabi rotation follows them, and the device: `<name> driver <version> CUDA <runtime> cuFFT <version> CuPy
<version>`, or `<platform> <name> driver <version> VkFFT <version> pyvkfft
<version>` for OpenCL. An entry is `{"step": "passes" | "axes" | "library", "line":
shape | null, "column": shape | null, "middle": shape | null, "timestamp": ISO
8601}`, the shapes of the passes along the last axis, the one before it and a
volume's first. `step` names the fastest: the fused-axis passes, the passes of one axis each, or the backend's own
step on cuFFT or VkFFT, whose shapes are null. A shape is `[length, points per thread, columns per
group, planes, pad shift]`: planes is 2 where the real and imaginary parts cross
local memory at once, 1 in turn; the pad shift is s for one float of padding
every 2^s, 0 for none. `column` is null for a batch of lines too, `middle` for all
but a volume. A shape past the device's limits, a file of another version or an entry older than 30 days is
measured again. A process that finds `cuda_tuning.lock` or `cl_tuning.lock` held
waits up to 200 s, once, then reads the file again.

`metal_tuning.json` is `{"version": "7", "entries": {key: entry}}`, the key
`<device> <grid> x<planes> VkFFT <version> libnlse_metal ABI <version>`: the GPU's
name, the grid of the Metal step (`NYxNX`, `1xNX` for a line, `NYxNXxNZ`), the fields
it was timed on (2 for a batch of planes the fused passes may step, 1 for all else),
VkFFT's version as an integer and the library's ABI, for example
`Apple M3 Max 1024x1024 x1 VkFFT 10304 libnlse_metal ABI 25` for VkFFT 1.3.4. An entry is
`{"coalesced_bytes": int, "fused_columns": int, "timestamp": ISO 8601}`: VkFFT's
`coalescedMemory`, 8, 16, 32 or 64 B, the fastest as measured, and the columns a
group of the fused column pass takes, 0 where the fused passes take over 95% of
VkFFT's time or the grid has none. Entries older than 30 days, of
another version, or not of that form are measured again.
An entry for RK4 on a plane has that key followed by ` RK4`, and one for a non-local
split step ` A non-local step`. Both have the same form: their `fused_columns` are those
of the run's passes of one axis, 0 where they take over 95% of the time of VkFFT's step.
A radial line's entry has the key
`<device> hankel <rows>x<nodes> local|non-local MLX <version> libnlse_metal ABI <n>`
and reads `{"product": "mlx" | "native", "timestamp": ISO 8601}`.
