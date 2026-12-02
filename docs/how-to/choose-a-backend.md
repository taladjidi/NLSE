# How to choose or force a backend

The backends, and what each supports, are in [Backends](../backends.md).

## Leave it to the default

By default, NLSE picks the best available backend at import time:

1. **CUPY** if CuPy imports (no device is probed)
2. **MLX** if `mlx.core` imports (Apple silicon)
3. **CPU** (always available)

```python
from NLSE import NLSE

# Uses the auto-detected default backend
simu = NLSE(alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3)
print(simu.backend)  # e.g., "CUPY"
```

## Explicit selection

Specify a backend at creation:

```python
# The medium of the example above, as keywords.
medium = {
    "alpha": 20,
    "power": 1.0,
    "window": 8e-3,
    "n2": -1.6e-9,
    "V": None,
    "L": 10e-3,
}
simu = NLSE(**medium, backend="CPU")
simu = NLSE(**medium, backend="CUPY")
simu = NLSE(**medium, backend="CL")
simu = NLSE(**medium, backend="MLX")
```

## Auto-benchmarking

Use `backend="auto"` to benchmark all available backends and select the fastest for your grid size. It times a pair of transforms, not a whole step:

```python
simu = NLSE(**medium, backend="auto")
```

Benchmark results are cached to disk, in `fft_benchmark.json`, so subsequent runs reuse them. It keeps one record per grid size, so alternating grids do not evict each other; a file of an older version is replaced, and a record that timed other backends than the ones installed is measured again. The file goes in `NLSE_CACHE_DIR` if it is set, and otherwise in the platform's cache directory: `~/Library/Caches/NLSE` on macOS, `$XDG_CACHE_HOME/NLSE` (by default `~/.cache/NLSE`) on Linux, `%LOCALAPPDATA%\NLSE\Cache` on Windows.

## Switching at runtime

You can change the backend after creating a solver:

```python
simu.backend = "CL"
```

## For every solver of a process: `NLSE_BACKEND`

NLSE picks its default backend when it is imported: CUPY if CuPy imports,
otherwise MLX if MLX imports, otherwise CPU. It checks only that the library
imports, not that it finds a device. Set `NLSE_BACKEND` to a backend name to
choose it for every solver built while it is set; it takes precedence over the
`backend=` argument. `NLSE_BACKEND=auto` is ignored, so each
solver keeps its own `backend=`:

```bash
export NLSE_BACKEND=CPU   # force CPU backend
```

A backend that is named but not installed is replaced by the fastest one that
is, with a warning. A name that is not a backend raises `ValueError`. Choosing one per solver is above.
