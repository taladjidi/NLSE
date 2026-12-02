# How to drive a nonlocal chi with alkalichi

Where atoms carry their optical pumping across the beam, $\chi$ at a pixel
depends on the whole intensity map, not on the pixel's own $I$. alkalichi's
tier 2 solves for it one slab at a time, and `NonlocalChi` runs the solver in
it: it holds the medium at the $\chi(x, y)$ of the intensity each slab of
`slab_length` starts with, and applies $V = \chi - \mathrm{Re}\,\chi(0)$
through `simu.set_medium`. alkalichi is not on PyPI:
`uv sync --group alkalichi` installs it here, or
`pip install git+https://github.com/taladjidi/alkalichi`.

```python
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import CELL_RADIUS, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from NLSE import NonlocalChi

table = build_pumping_table(423.15, -2e9)  # Rb87 D2 at 150 C, -2 GHz
# simu: an NLSE built with n2=0, alpha=0, Isat=np.inf, wvl=table.wavelength
grid = plane_grid(simu.X, simu.Y, CELL_RADIUS)
medium = nonlocal_medium(grid, table, default_transport(table, CELL_RADIUS))
slabs = NonlocalChi(medium, slab_length=1e-3)  # m
E_out = slabs.out_field(simu, E_in, simu.L)  # simu.out_field's arguments
```

- `slabs.out_field` takes `simu.out_field`'s arguments and runs it. It solves
  the first slab from the field the run starts from, scaled to `simu.power`
  unless `normalize=False`, in V/m ($I = c\epsilon_0 |E|^2 / 2$), and a new
  one at the first step end `slab_length` past the last, whatever the step.
- The solver is `NLSE`, a plane, with no medium of its own: no n2, alpha,
  Isat, nl_length, V or chi table (each is the whole medium), at the
  medium's wavelength.
- Each member of a batch keeps its own slab state, the next solve's warm
  start, and the potential is batched.
- Outside the cell, where the window passes the wall, $\chi = 0$: no vapour.
  Past `L`, and when the run ends, however it ends, the potential is cleared.
- `chi_map` runs synchronously inside the run's callback, while the
  propagation waits: the two must not overlap, so it takes the cores the
  solver leaves idle and needs no thread setting.
- A slab costs about 0.8 s at 128² on 100 µm pixels, 3 s on 50 µm (M3 Max,
  3 Doppler classes): the box `plane_grid` builds holds the whole cell, so
  the pixel size, not the window, sets its size (288² and 576² here).
  `chi_map` raises `RuntimeError` when a slab's solve does not converge.

