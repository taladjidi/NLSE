# How to run a first 2D simulation

Propagate a Gaussian beam through 1 cm of a Kerr medium and read the field
that comes out. It assumes you have [installed](../installation.md) NLSE.

1. Build an `NLSE` with the medium's parameters, by keyword, each in the unit
   [Conventions](../conventions.md#signs-and-units) gives it.
2. Build the input field on the solver's grid, `simu.XX` and `simu.YY` in m,
   as a `complex64` array: its dtype sets the precision of the run.
3. Call `simu.out_field(E_in, L)`. It returns the field at `L`, in V/m; the
   solver chooses the step ([Step Size](../numerical_methods.md#step-size)).
4. Read the result: the intensity is $c\epsilon_0\lvert E\rvert^2/2$, in W/m².

```python
import numpy as np
from scipy.constants import c, epsilon_0

from NLSE import NLSE

N = 2048  # grid points per axis
waist = 2.23e-3  # m
L = 10e-3  # m
simu = NLSE(
    alpha=20,  # 1/m
    power=1.05,  # W
    window=4 * waist,  # m
    n2=-1.6e-9,  # m^2/W
    V=None,
    L=L,
    NX=N,
    NY=N,
    Isat=10e4,  # W/m^2
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(np.complex64)
E_out = simu.out_field(E_in, L)

intensity = c * epsilon_0 / 2 * np.abs(E_out) ** 2  # W/m^2
power_out = intensity.sum() * simu.delta_X * simu.delta_Y  # W
print(f"{power_out:.2f} W")  # 0.92 W
```

`out_field` scales `E_in` to `power` first, so only its profile and phase
matter.

## Next

- [How to write a callback](write-a-callback.md), to follow the field along
  the medium
- [Solvers Overview](../solvers_overview.md), for the 1D solver `NLSE_1d`, the
  coupled solvers and `GPE`
- [How to propagate two coupled fields](coupled-fields.md), for `CNLSE`'s
  second component
- [The tutorial](../nlse_tutorial.ipynb), two beams colliding, from the
  solver to the turbulent field
