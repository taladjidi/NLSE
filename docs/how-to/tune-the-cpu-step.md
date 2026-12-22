# How to tune the CPU step

The first run on a grid measures how the CPU steps fastest there, and keeps the
answer; [Tuning the CPU step](../backends.md#tuning-the-cpu-step)
says what is measured and how long it takes. To control when that happens:

## Measure ahead of time

Before a batch of runs, say:

```python
from NLSE.backends import tune_cpu_step

for n in (1024, 1000):
    print(tune_cpu_step((n, n), "complex64"))
```

1024, a power of two, only has its threads measured, while 1000 has its blocks
measured.

Each call returns the entry it keeps: `rows`, `threads`, `pad_bytes`, `tile`
and `streamed` of the blocked step (`threads` alone on a grid of powers of two,
stepped in the mixed domain), or `None` where the usual step was faster, the
transforms' `fft_threads`, with both timings and `control_drift`, how far
the usual step's time moved between the measurement's start and end; or
`None` while another process is measuring. Before a batch of processes started
together (a sweep, MPI ranks), run this once: they load the machine for each
other, and nothing is cached when the machine was busy during the measurement
([Tuning the CPU step](../backends.md#tuning-the-cpu-step)).

## Measure again

After a hardware or library change, the key changes and the grid is measured
again on its own. To measure again anyway, call
`tune_cpu_step(shape, dtype, force=True)`, or set `NLSE_FORCE_TUNING=1` for
every tuning of a process.

## Stop measuring

- To stop runs from blocking or measuring, set `NLSE_CPU_BLOCKING=0` (an
  explicit `tune_cpu_step` still measures).
- To stop runs from measuring, set `NLSE.backends.cpu_tuning.TUNE_ON_FIRST_RUN =
  False` before the first run; unmeasured grids then take the usual step until
  `tune_cpu_step` measures them. So do fewer lines than threads (`NLSE_1d`,
  `CNLSE_1d`), which `tune_cpu_step` cannot measure; as many lines as threads
  need no measurement.

## Size the thread pool

`NLSE_CPU_THREADS` sizes the native pool, which the kernels and the blocked
step run on. Set it before `import NLSE`: it is read at import
([Environment variables](../environment.md)).

## See what it gains

From a checkout of the repository, `python benchmarks/cpu_blocked_step.py`
times the tuned step against the usual one, end to end, on this machine.
