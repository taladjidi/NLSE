# How to propagate a round beam on its radius

A beam that keeps its cylindrical symmetry, a Gaussian or a ring in a round
medium, is a function of the radius alone. `NLSE_radial` propagates it on
`NX` nodes of the radius in place of `NX²` pixels of the plane.

1. Build `NLSE_radial` with `NLSE_1d`'s arguments: `window` is the disc's
   diameter, `NX` its nodes, and `power` the whole beam's, in W.
2. Build the field on `simu.X`, the nodes' radii, which are not evenly spaced
   ([the Hankel transform](../numerical_methods.md#the-quasi-discrete-hankel-transform)).
   The field is `(..., NX)`, its leading axes a batch.
   `simu.X` is float32: a complex128 field built from it carries a relative error
   of about 3e-8 (measured against the Gaussian's closed form); build such a
   field on float64 radii.
3. Integrate over the disc with the nodes' areas, `simu.node_area`, in m².

```python
import numpy as np
from NLSE import NLSE, NLSE_radial
from scipy.constants import c, epsilon_0

L = 4e-2  # m
waist = 0.1e-3  # m: a Rayleigh length of 4.0 cm at 780 nm
simu = NLSE_radial(alpha=0, power=1.05, window=2e-3, n2=0, V=None, L=L, NX=256)
E_in = np.exp(-simu.X**2 / waist**2).astype(np.complex64)
E_out = simu.out_field(E_in, L, verbose=False)

# The Gaussian beam's closed form at its spread waist, in W/m^2
I_out = c * epsilon_0 / 2 * np.abs(E_out) ** 2
z_r = simu.k * waist**2 / 2
w = waist * np.sqrt(1 + (L / z_r) ** 2)
peak = 2 * simu.power / (np.pi * w**2)  # I0 = 2 P / (pi w^2)
closed_form = peak * np.exp(-2 * simu.X**2 / w**2)
print(np.abs(I_out - closed_form).max() / peak < 8e-6)
power = np.sum(I_out * simu.node_area)  # W
print(round(power, 2))
```

```text
True
1.05
```

The departure is 2.0e-6 (complex64, 256 nodes).

The same beam in a Kerr medium, at 20 mW, follows `NLSE` on 256² pixels
along the row through the axis:

```python
kerr = {"alpha": 0, "power": 0.02, "window": 2e-3, "n2": -1.6e-11, "V": None, "L": L}
radial = NLSE_radial(**kerr, NX=256)
E_radial = radial.out_field(E_in, L, verbose=False)
plane = NLSE(**kerr, NX=256, NY=256)
E_plane = plane.out_field(
    np.exp(-(plane.XX**2 + plane.YY**2) / waist**2).astype(np.complex64),
    L,
    verbose=False,
)
row = np.abs(E_plane[plane.NY // 2]) ** 2  # y = 0
on_row = np.interp(np.abs(plane.X), radial.X, np.abs(E_radial) ** 2)
print(np.abs(on_row - row).max() / row.max() < 1e-3)
```

```text
True
```

What the radius carries:

- One field. There is no radial `CNLSE`, and a two-beam alkalichi medium is
  refused; a one-beam one runs: [one beam on a
  radius](nonlocal-chi.md#one-beam-on-a-radius).
- No vortex: a vortex breaks the symmetry.
- `V`, one value per node, `alpha`, `n2`, `Isat`, `nl_length` and a
  [`ChiTable`](chi-table.md) as on a line; `nl_length`'s kernel is taken at
  the Hankel wavenumbers.
- A transform is a dense product, `NX²` multiply-adds a row, not an FFT:
  what a step costs is in [Performance](../performance.md#nlse_radial).

[Fitting a fluid of light's exit profile](../auto_examples/fluid_profile_fit)
runs the solver inside an optimiser: about a hundred propagations of a 20 cm
vapour cell, a second each.

[The largest nonlinear phase of a vapour cell](../auto_examples/nonlinear_phase_front)
runs it over a scan of a few hundred points.
