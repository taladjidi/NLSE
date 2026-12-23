# How to add or change a potential

The potential `V` is on the solver's grid: dimensionless for the optical
solvers, a rate with the opposite sign for `GPE` and `DDGPE`. Its units and
signs are in [Conventions](../conventions.md#signs-and-units).

## Before a run

Pass it to the constructor, or assign `simu.V` before calling `out_field`. For
the 2D solvers it has shape `(NY, NX)`, or a shape that broadcasts to it: a
scalar, or `(B, 1, 1)` for one value per member of a batch of `B`. `None` is
free propagation. The coupled solvers take `(NY, NX)` or `(1, NY, NX)` for one
potential and `(B, 1, NY, NX)` for one per pair of a batch of `B`, broadcast
against a batch of several axes as numpy does.

```python
import numpy as np
from NLSE import NLSE

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2).astype(np.complex64)

# A Gaussian dip of the index, 70 µm wide
V = -1e-4 * np.exp(-(simu.XX**2 + simu.YY**2) / 70e-6**2)
simu.V = V
E_out = simu.out_field(E_in, L)
```

## During a run

Call `simu.set_medium(V)` from a callback: the run's next step applies the
new potential. Assigning `simu.V` inside a callback does not reach the run,
which scaled the potential when it set up. With `simu`, `E_in`, `L` and `V`
from the block above:

```python
def switch_on(simu, A, z, i, V_on):
    """Apply V_on from the middle of the medium on."""
    if i == 200:
        simu.set_medium(V_on)


simu.V = None
E_out = simu.out_field(
    E_in, L, delta_z=L / 400, callback=switch_on, callback_args=(V,)
)
```

`set_medium(None)` removes it. A `CNLSE` takes a second potential,
`set_medium(V, V2)`, for its second component; `set_medium(V)` alone sets
`V2` back to `None`, and both components see `V` again.

## A complex potential: gain or loss

`V` may be complex. Its real part shifts the phase, as a refractive index
change does; its **imaginary part is gain or loss**, entering the real part of
the exponent rather than the phase. That is how an absorbing boundary is built:

```python
import numpy as np
from NLSE import NLSE

waist = 2.23e-3
simu = NLSE(alpha=0, power=1.05, window=4 * waist, n2=-1.6e-9, V=None,
            L=10e-3, NX=256, NY=256, Isat=10e4)

# A ring of loss around the beam, to stop light wrapping around the window
r = np.hypot(simu.XX, simu.YY)
absorber = 1j * 2e2 * np.exp(-((r - 2e-3) ** 2) / (3e-4) ** 2)
simu.V = absorber.astype(np.complex64)

E_in = np.exp(-r**2 / waist**2).astype(np.complex64)
E_out = simu.out_field(E_in, 2e-3)
```

The potential is transferred at the field's precision, so a `complex64` field
carries a `complex64` potential and a `complex128` one carries `complex128`.
