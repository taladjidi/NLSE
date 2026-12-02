# Environment variables and cache files

What NLSE reads from the environment, and what it keeps on disk between
runs. The build's own variables (`NLSE_FFTW_URL`, `NLSE_FFTW_PREFIX`,
`NLSE_VKFFT_URL`, `NLSE_VKFFT_DOWNLOAD_DIR`) are in
[Installation](installation.md).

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

