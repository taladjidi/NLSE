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
E_out = simu.out_field(field, L, verbose=False)
```

## Several fields at once

Stack the fields along a leading axis. Here, four realizations of the beam,
each with its own noise:

```python
rng = np.random.default_rng(0)
noise = rng.normal(scale=1e-3, size=(4, NY, NX))
E_in = (field + noise).astype(np.complex64)  # noise is float64: cast back
E_out = simu.out_field(E_in, L, verbose=False)
print(E_out.shape)  # (4, 128, 128)
```

## One parameter

Give the parameter one value per member, on axes of length 1 over the grid,
and the field the same leading axis:

```python
simu.n2 = np.linspace(-2e-11, -1e-11, 5).reshape(5, 1, 1)
E_in = np.broadcast_to(field, (5, NY, NX)).copy()
E_out = simu.out_field(E_in, L, verbose=False)
```

## Two parameters

One leading axis each, so a scan over two parameters on a 2D grid is a
four-dimensional field:

```python
N_n2, N_alpha = 5, 3
simu.n2 = np.linspace(-2e-11, -1e-11, N_n2).reshape(N_n2, 1, 1, 1)
simu.alpha = np.linspace(0, 20, N_alpha).reshape(1, N_alpha, 1, 1)
E_in = np.broadcast_to(field, (N_n2, N_alpha, NY, NX)).copy()
E_out = simu.out_field(E_in, L, verbose=False)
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
E_out = simu.out_field(E_in, L, verbose=False)
```

The power also takes the shape `n2` and `alpha` take in a batch, `(4, 1, 1)` here.
On a coupled solver `power` and `power2` each take one value per member, in either
shape.

Every physical parameter can hold a batch; the grid's, `window`, `NX` and
`NY`, cannot. Memory is the limit: every member of the batch holds its own
field.
