# How to scan a parameter with broadcasting

Run the scan as one batch: give the field one leading axis per scanned
quantity, and each scanned parameter a shape that broadcasts against it
([Batches and broadcasting](../conventions.md#batches-and-broadcasting)).
Every backend runs a batch; [Backends](../backends.md#batches-and-double-precision) says how.

## Set up

The examples below share this solver and beam:

```python
import numpy as np
from NLSE import NLSE

NX = NY = 128
waist, L = 0.5e-3, 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=NX, NY=NY
)
field = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(np.complex64)
E_out = simu.out_field(field, L)
```

## Several fields at once

Stack the fields along a leading axis. Here, four realizations of the beam,
each with its own noise:

```python
rng = np.random.default_rng(0)
noise = rng.normal(scale=1e-3, size=(4, NY, NX))
E_in = (field + noise).astype(np.complex64)  # noise is float64: cast back
E_out = simu.out_field(E_in, L)
print(E_out.shape)  # (4, 128, 128)
```

## One parameter

Give the parameter one value per member, on axes of length 1 over the grid,
and the field the same leading axis:

```python
simu.n2 = np.linspace(-2e-11, -1e-11, 5).reshape(5, 1, 1)
E_in = np.broadcast_to(field, (5, NY, NX)).copy()
E_out = simu.out_field(E_in, L)
```

## Two parameters

One leading axis each, so a scan over two parameters on a 2D grid is a
four-dimensional field:

```python
N_n2, N_alpha = 5, 3
simu.n2 = np.linspace(-2e-11, -1e-11, N_n2).reshape(N_n2, 1, 1, 1)
simu.alpha = np.linspace(0, 20, N_alpha).reshape(1, N_alpha, 1, 1)
E_in = np.broadcast_to(field, (N_n2, N_alpha, NY, NX)).copy()
E_out = simu.out_field(E_in, L)
print(E_out.shape)  # (5, 3, 128, 128)
```

## The power

`power` takes one value per member too. Set the parameters of the previous
scan back to scalars first: a batch is the broadcast of every parameter's
shape with the field's.

```python
simu.n2, simu.alpha = -1.6e-11, 0
simu.power = np.linspace(0.1, 1, 4)  # W
E_in = np.broadcast_to(field, (4, NY, NX)).copy()
E_out = simu.out_field(E_in, L)
```

The power also takes the shape `n2` and `alpha` take in a batch, `(4, 1, 1)` here.
On a coupled solver `power` and `power2` each take one value per member, in either
shape.

The parameters that hold a batch are `power`, `n2`, `alpha`, `Isat` and `V`;
the coupled solvers add `power2`, `n12`, `n21`, `n22`, `alpha2`, `I_sat2` and
`omega`, and `DDGPE` `gamma_in`, `gamma_r` and `g_r`. `wvl`, `k2`,
`nl_length`, `L` and the grid's `window`, `NX` and `NY` are one value for the
whole batch. A Python list is refused with `TypeError`: pass a NumPy or
backend array.

## A medium on the grid

`n2`, `alpha` and `Isat` also take the grid's own axes, a value per point,
on every backend:

```python
simu.power = 1.05  # W
x = np.linspace(-1, 1, NX)
simu.n2 = -1.6e-11 * (1 + 0.5 * x)  # (NX,): a profile along x
simu.alpha = np.full((NY, NX), 20.0)  # (NY, NX): a value per point
E_out = simu.out_field(field, L)
```

Both shapes combine with a batch: `(5, 1, NX)` or `(5, NY, NX)` is one grid
per member. On the coupled solvers a grid per component goes to each
component's own parameter: `n2` and `n22`, `alpha` and `alpha2`, `Isat` and
`I_sat2`.

## What a batch costs

The transforms are planned over the whole batched shape, so each runs as one
call on every backend. The nonlinear step differs. On CPU, OpenCL and CUPY it
is one call for the batch while the members share their parameters, and one
call or launch per member once a batched parameter differs between them or
one potential grid is shared by all; a coupled solver on OpenCL or CUPY
launches once per member in any batch. MLX hands the batched parameters to
its kernels as arrays, one launch for the batch. Memory is the limit: every
member of the batch holds its own field.
