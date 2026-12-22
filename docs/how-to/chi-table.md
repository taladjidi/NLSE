# How to use a tabulated chi(I) medium

Hand the solver the medium's total susceptibility as a table against
intensity, in place of `n2`, `alpha` and `Isat`:

1. Build a `ChiTable` with `ChiTable.from_arrays(intensity, chi, chi_zero,
   wavelength=None)`, or read a model's `.npz` with `ChiTable.from_npz(path)`.
2. Build an `NLSE`, `NLSE_1d` or `NLSE_radial` with no medium of its own
   (`n2=0`, `alpha=0`, `Isat` and `nl_length` left at their defaults) at the
   table's wavelength, and assign `simu.chi = table`.
3. Run with split-step, the default, and read `simu.chi_max_intensity` to
   check the run stayed inside the table.

A saturable absorber, run on a uniform field of 1e4 W/m², which the
absorption only lowers, so the highest intensity the table met is the
entrance's:

```python
import numpy as np
from NLSE import NLSE, ChiTable
from scipy.constants import c, epsilon_0

wavelength = 780e-9  # m
k = 2 * np.pi / wavelength
alpha, Isat = 100.0, 2e4  # 1/m and W/m^2: a saturable absorber
intensity = np.logspace(-3, 8, 11 * 256 + 1)  # W/m^2
table = ChiTable.from_arrays(
    intensity,
    1j * alpha / k / (1 + intensity / Isat),
    1j * alpha / k,
    wavelength=wavelength,
    points_per_decade=256,
)
simu = NLSE(alpha=0, power=1, window=4e-3, n2=0, V=None, L=5e-3,
            NX=64, NY=64, wvl=wavelength)
simu.chi = table
E_in = np.full((64, 64), np.sqrt(2 * 1e4 / (c * epsilon_0)), np.complex64)
E_out = simu.out_field(E_in, 5e-3, normalize=False)
print(f"{simu.chi_max_intensity:.4g} W/m^2")  # 1e+04 W/m^2
```

What the table holds, how it is resampled and stepped, and what the solver
refuses: [`ChiTable`](../solvers_overview.md#chitable-a-tabulated-susceptibility).
