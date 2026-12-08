# How to propagate two coupled fields

`CNLSE`, `CNLSE_1d` and `DDGPE` propagate two components at once. The
equations are on [Physics Background](../physics_problem.md#coupled-nlse-cnlse)
for `CNLSE` and `CNLSE_1d`, in
[Solvers Overview](../solvers_overview.md#the-ddgpe-class) for `DDGPE`.
The field has one more axis, the components', before the grid's:

```python
import numpy as np
from NLSE import CNLSE, Splitting

waist, L = 2.23e-3, 10e-3
simu = CNLSE(
    alpha=20, power=1.05, window=8e-3,
    n2=-1.6e-9, V=None, L=10e-3,
    NX=512, NY=512,
    n12=-0.5e-9,   # cross-interaction coefficient, m^2/W
    omega=1e3,     # Rabi coupling, rad/m
)

# Input: shape (2, NY, NX)
E_in = np.zeros((2, 512, 512), dtype=np.complex64)
E_in[0] = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2)  # component 1
E_in[1] = 0  # component 2 starts empty

E_out = simu.out_field(E_in, L, splitting=Splitting.LIE)
# E_out.shape == (2, 512, 512)
```

## The second component's parameters

For `CNLSE` and `CNLSE_1d`, the constructor's `n2`, `alpha`, `Isat` and `V`
are the first component's. The second's are attributes, set after
construction: `n22`, `alpha2`, `I_sat2` and `V2`, listed with their defaults in
[Conventions](../conventions.md#signs-and-units), and `k2`, which follows `k`
until it is set. `DDGPE` has no `n22`: its cavity self-interaction is `g2`
([Solvers Overview](../solvers_overview.md#the-ddgpe-class)).

`n12` is the cross index of both equations until `simu.n21` is set. Then
component 1 gains the phase rate `k n12 I2` and component 2 `k2 n21 I1`. Near
resonance the two can differ, even in sign (two beams on two different atomic
lines).

`omega=None`, the default, leaves the Rabi coupling out.
