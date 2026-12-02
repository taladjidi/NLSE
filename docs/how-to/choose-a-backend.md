# How to choose or force a backend

The backends, the default order and what each supports are in the
[API reference](../api/index.md#backends); [Backends](../backends.md) says
how they differ.

## Leave it to the default

Leave `backend` out: the solver takes the default chosen at import, and
`simu.backend` names it, `"CUPY"`, `"MLX"` or `"CPU"` by what is installed:

```python
from NLSE import NLSE

simu = NLSE(alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3)
print(simu.backend)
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
whole step. With `NLSE` imported as above:

```python
simu = NLSE(
    alpha=20, power=1.0, window=8e-3, n2=-1.6e-9, V=None, L=10e-3, backend="auto"
)
```

The timings are kept in `fft_benchmark.json` in the cache directory, so
later solvers on that grid reuse them
([Cache files](../environment.md#cache-files)).

## Switch an existing solver

Assign the name to the solver built above; the next run uses it:

```python
simu.backend = "CL"
```

## Force one for a whole process

Set `NLSE_BACKEND` to a backend name. NLSE reads it each time a backend is
chosen, so while it is set every solver takes it, whatever its `backend=`
argument, and so does every assignment to `simu.backend`: with
`NLSE_BACKEND=CL`, `simu.backend = "CPU"` leaves the solver on CL
([Environment variables](../environment.md#variables)):

```bash
export NLSE_BACKEND=CPU
```
