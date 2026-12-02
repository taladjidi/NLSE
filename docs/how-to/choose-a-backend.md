# How to choose or force a backend

The backends, the default order and what each supports are in the
[API reference](../api/index.md#backends); [Backends](../backends.md) says
how they differ.

## Leave it to the default

Leave `backend` out: the solver takes the default chosen at import.
`simu.backend` names it.

```python
from NLSE import NLSE

simu = NLSE(alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3)
print(simu.backend)  # "CUPY", "MLX" or "CPU", by what is installed
```

## Choose one per solver

Pass its name, `"CPU"`, `"CUPY"`, `"CL"` or `"MLX"`:

```python
from NLSE import NLSE

simu = NLSE(
    alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3, backend="CPU"
)
```

## Let a benchmark choose

`backend="auto"` times a pair of transforms on every installed backend, at
the solver's grid size, and takes the fastest. It times transforms, not a
whole step:

```python
simu = NLSE(
    alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3, backend="auto"
)
```

The timings are kept in `fft_benchmark.json` in the cache directory, so
later solvers on that grid reuse them
([Cache files](../environment.md#cache-files)).

## Switch an existing solver

Assign the name; the next run uses it:

```python
simu.backend = "CL"
```

## Force one for a whole process

Set `NLSE_BACKEND` to a backend name. Every solver built while it is set
takes it, whatever its `backend=` argument
([Environment variables](../environment.md#variables)):

```bash
export NLSE_BACKEND=CPU
```
