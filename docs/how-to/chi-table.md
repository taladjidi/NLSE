# How to use a tabulated chi(I) medium

A model of the medium, a thermal vapour say, can hand the solver its total
susceptibility as a table against intensity instead of `n2`, `alpha` and
`Isat`. Each pixel then follows $dI/dz = -k\,\mathrm{Im}\,\chi(I)\,I$ and
$d\phi/dz = \tfrac{k}{2}\,\mathrm{Re}\,\chi(I)$, stepped by RK4 in $\ln I$
(exact for a constant $\chi$) on every backend.

- `ChiTable.from_arrays(intensity, chi, chi_zero, wavelength)` takes
  log-spaced intensities in W/m², $\chi$ at each (one row per simulation of a
  batch) and $\chi(0)$; `ChiTable.from_npz(path)` reads the same arrays,
  `intensity`, `chi`, `chi_zero` and `wavelength`, from a model's `.npz`.
  The table is resampled to `points_per_decade` (512 by default) by PCHIP in
  $\ln I$, which adds no gain, and $\mathrm{Re}\,\chi(0)$, a phase common to
  the whole beam, is subtracted. Below its first node $\chi$ is the line in
  $I$ down to $\chi(0)$; above its last it is held there.
- `simu.chi = table` makes the table the whole medium: `n2`, `alpha` must be
  0, `Isat` infinite and `nl_length` 0, and a table that records its
  wavelength must match the solver's. `NLSE` and `NLSE_1d` take one, with
  split-step only.
- `simu.chi_max_intensity` is the largest intensity the last run's steps read;
  a run that went past the table's last node warns.
- `simu.set_medium(V)` sets a potential, a complex $\chi(x, y)$ on the grid,
  next to the table; a callback may call it, and the next step applies it.
- The automatic step reads the table: the phase it puts on the brightest
  pixel, and how fast $\chi$ changes as $\ln I$ drifts, not the absorption
  itself.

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
E_out = simu.out_field(E_in, 5e-3, normalize=False, verbose=False)
print(simu.chi_max_intensity)  # 1e4 W/m^2, the entrance
```

