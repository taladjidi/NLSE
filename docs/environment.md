# Environment variables and cache files

What NLSE reads from the environment, and what it keeps on disk between
runs. The build's own variables (`NLSE_FFTW_URL`, `NLSE_FFTW_PREFIX`,
`NLSE_VKFFT_URL`, `NLSE_VKFFT_DOWNLOAD_DIR`) are in
[Installation](installation.md).

## Variables

| Variable | Description |
|----------|-------------|
| `NLSE_BACKEND` | The backend of every solver built while it is set (`"CPU"`, `"CUPY"`, `"CL"`, `"MLX"`), over the `backend=` argument; `auto` is ignored. A backend that is not installed is replaced by the fastest one that is, with a warning; a name that is not a backend raises `ValueError` |
| `NLSE_QUIET` | Suppress NLSE's backend, benchmark and tuning messages when set to `1` |
| `NLSE_FORCE_BENCHMARK` | Re-run the backend benchmark of `backend="auto"` even if the cache holds one |
| `NLSE_CACHE_DIR` | The cache directory, instead of the platform's (below) |
| `XDG_CACHE_HOME` | On Linux, the base of the cache directory when `NLSE_CACHE_DIR` is unset; `~/.cache` if unset |
| `NLSE_CPU_BLOCKING` | Set to `0` to never block the CPU split step, nor the linear step of a coupled, batched, non-local or chi(I) run, and never measure them. Otherwise the first run on a 2D grid and dtype, of any of these, tunes it |
| `NLSE_FORCE_TUNING` | Set to `1` to measure the CPU blocked step and FFTW's plans, or the Metal step's or the CUDA fused-axis passes' settings, again, once per grid per process, and the native CPU kernels' task sizes at import, whatever the cache holds |
| `NLSE_CPU_THREADS` | Threads of the native CPU kernels, read at import; by default the CPUs the process may run on. Not an integer from 1 to 2³¹ − 1: `ValueError` |
| `NLSE_NATIVE_LIB_DIR` | A directory to load the native libraries (`libnlse_cpu`, `libnlse_metal`) from instead of the package's `_lib`: a build of one's own |

## The cache directory

`NLSE_CACHE_DIR` if it is set. Otherwise `~/Library/Caches/NLSE` on macOS
and `$XDG_CACHE_HOME/NLSE` (by default `~/.cache/NLSE`) on Linux. It is
created when first needed.

## Cache files

| File | Holds | Written |
|------|-------|---------|
| `fft_benchmark.json` | The timings `backend="auto"` chooses from, one record per grid size | By the first `backend="auto"` solver on a grid |
| `cpu_blocking.json` | The CPU step's measured blocking, and its transforms' thread count, per grid | By the first CPU run on a grid, or `tune_cpu_step` |
| `cpu_blocking.lock` | The process measuring `cpu_blocking.json` | While it measures |
| `cpu_kernels.json` | The native CPU kernels' task sizes | At the first import on a machine |
| `cpu_kernels.lock` | The process measuring `cpu_kernels.json` | While it measures |
| `cuda_tuning.json` | The CUDA fused-axis passes' points per thread and column tile, per device and grid | By the first CUPY run on a grid the passes serve |
| `cuda_tuning.lock` | The process measuring `cuda_tuning.json` | While it measures |
| `metal_tuning.json` | The Metal step's VkFFT settings, per grid | By the first run of the native Metal step on a grid |
| `metal_tuning.lock` | The process measuring `metal_tuning.json` | While it measures |
| `fftw_wisdom/` | FFTW's wisdom: one file per FFTW version, dtype, thread count and machine, and per row length for the blocked step's row plans | By the first CPU transform of a grid on a machine, at `FFTW_MEASURE` |
| `fftw_wisdom/*.lock` | The process planning a grid's 2D transform | While it plans |

Deleting a file measures again; so does `NLSE_FORCE_TUNING=1` for the tuning
files and `NLSE_FORCE_BENCHMARK=1` for `fft_benchmark.json`.

`fft_benchmark.json` keeps one record per grid size, so alternating grids do
not evict each other; a file of an older version is replaced, and a record
that timed other backends than the ones installed is measured again.

`cpu_blocking.json` is
`{"version": "10", "entries": {key: entry}}`. The key is
`system/machine/cpu/NYxNX/dtype/threads/isa/<FFTW version>`, for example
`Darwin/arm64/Apple-M3-Max/4096x4096/complex64/16/neon/fftw-3.3.11-neon`, where
`cpu` is the processor's name as the system gives it (`sysctl
machdep.cpu.brand_string` on macOS, `model name` in `/proc/cpuinfo` on
Linux), `threads` the size of the native pool the blocked step runs on
(`NLSE_CPU_THREADS`), `isa` the instruction set libnlse_cpu dispatched
(`nlse_cpu_isa`), and the FFTW version names its SIMD flavours. An entry is
`{"rows": int | null, "threads": int | null, "pad_bytes": int | null,
"tile": int | null, "streamed": bool | null, "unblocked_ms": float,
"blocked_ms": float | null, "control_drift": float, "timestamp": ISO 8601}`;
null rows, threads, pad,
tile and streamed mean the usual step; `tile` is the rows of the field the
column pass gathers at a time, `streamed` whether it writes them back past
the caches. The thread count the grid's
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
10% to be kept. Where libnlse_cpu can stream (`nlse_cpu_blocked_streams`,
x86-64), the block, its tile and its pad are chosen once streamed and once
plain, the two timed side by side and the faster kept; elsewhere the
step is plain. Then the blocked step must win by 10% to
be chosen; `blocked_ms` is its time. Last, the usual step is timed again on
each count, and `control_drift` is how far its best time moved on any of
them, either way: past 15%, another process disturbed the tuning, so its
process takes what it chose and nothing is written; the next process
measures again. Processes started together load the machine for each other,
so none of their tunings may be kept, each paying one at its start: measure
once with `tune_cpu_step` before such a batch
([how-to](how-to/tune-the-cpu-step.md)). `cpu_blocking.lock` exists while a process
measures and names it (host, process, thread); one older than 7 minutes is
taken over, and the process that made it then leaves it to the new owner. A
process that finds the lock held runs the usual step and looks again every
3 s.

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

`cuda_tuning.json` is `{"version": "2", "entries": {key: entry}}`, the key
`<device> <shape> <axes>D[ V] CUDA <runtime>`: the device's name, the grid,
the transformed axes, ` V` when the run has a potential, and the CUDA
runtime's version. An entry is `{"line": int, "column": int | null, "tile": int | null,
"serve": bool, "timestamp": ISO 8601}`: the points each thread holds along a
line and along a column, the columns a col_pass block takes (both null for a
batch of lines), and, for a batch of lines, whether the passes serve it rather
than cuFFT. An entry of version 1, which has no tile, is measured again.
