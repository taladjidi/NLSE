# How to pass quantities with units

A plain number is in the unit the solver's `UNITS` table gives the argument:
SI for the optical solvers, SI with rates in rad/s for `GPE`, and ps and µm,
with rates in rad/ps, for `DDGPE`
([Conventions](../conventions.md#signs-and-units) lists them, and its
[`GPE` and `DDGPE`](../conventions.md#gpe-and-ddgpe) section those two solvers'
own; `DDGPE`'s `power` is never read and has no unit). With the `units` extra (`pip install
"NLSE[units]"`), every argument in `UNITS` also takes a
[pint](https://pint.readthedocs.io) quantity of that unit's dimension:

```python
import pint
from NLSE import NLSE

ureg = pint.UnitRegistry()
simu = NLSE(
    alpha=0.2 / ureg.cm,
    power=1.05 * ureg.W,
    window=8 * ureg.mm,
    n2=-1.6e-5 * ureg.cm**2 / ureg.W,
    V=None,
    L=1 * ureg.cm,
    Isat=10 * ureg.W / ureg.cm**2,
    wvl=780 * ureg.nm,
)
assert simu.alpha == 20.0  # in 1/m, as NLSE.UNITS["alpha"] says
```

Each constructor of the chain converts each quantity to its unit and strips
it before its body runs, a subclass's first, so the base class gets plain
numbers and every attribute holds one. A quantity of the wrong dimension
raises `pint.DimensionalityError` naming the argument and its unit, and one
for an argument without a unit (`NX`, `NY`, `NZ`, `backend`, `DDGPE`'s
`power`) raises `TypeError`. An attribute assigned after construction,
`simu.alpha = 30`, is not converted: it takes a plain number in that unit.

## Frequencies

Hz is not refused. pint counts a radian as 1, so `5 * ureg.Hz` has the
dimension of rad/s and becomes 5 rad/s, not 10π rad/s: where `UNITS` says
rad/s or rad/ps, pass the angular frequency, `2 * np.pi * f`. Without the
extra nothing imports pint, and plain numbers work as before.
