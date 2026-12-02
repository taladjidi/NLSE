# How to add or change a potential

The potential `V` is dimensionless, on the solver's grid; its units and
signs are in [Conventions](../conventions.md).

## Before a run

The potential can be set at initialization or later:

```python
# At initialization
simu = NLSE(alpha=20, power=1.05, window=8e-3, n2=-1.6e-9, V=my_potential, L=10e-3)

# After initialization
simu.V = my_potential
```

For 2D solvers, the potential has shape `(NY, NX)`, or a shape that
broadcasts to it: a scalar, or `(B, 1, 1)` for one value per member of a
batch of `B`, is spread over the grid once, when a run sets up. Set to `None`
for free propagation.

## The same input under a potential

A potential is dimensionless and lives on the solver's grid. It is twice the
change of refractive index, `V = 2 * dn` (see
[Conventions](../conventions.md)). Assign it to `simu.V` and propagate the
same input again:

```python
# Define a potential landscape
waist_V = 70e-6
V = -1e-4 * np.exp(-(simu.XX**2 + simu.YY**2) / waist_V**2)
simu.V = V

E_out = simu.out_field(E_in, L, splitting=Splitting.LIE)
```

`E_out` has the same shape.

## During a run

Call `simu.set_medium(V)` from a callback: the run's next step applies the
new potential. Assigning `simu.V` inside a callback does not reach the run,
which scaled the potential when it set up.

```python
def switch_on(simu, A, z, i, V_on):
    """Apply V_on from the middle of the medium on."""
    if i == 50:
        simu.set_medium(V_on)


E_out = simu.out_field(E_in, L, delta_z=L / 100, callback=switch_on, callback_args=(V,))
```

`set_medium(None)` removes it.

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

The sign of the imaginary part is in
[Conventions](../conventions.md#signs-and-units). The potential is
transferred at the field's precision, so a `complex64` field carries a
`complex64` potential and a `complex128` one carries `complex128`.

