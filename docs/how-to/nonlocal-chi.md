# How to drive a nonlocal chi with alkalichi

Where atoms carry their optical pumping across the beam, $\chi$ at a pixel
depends on the whole intensity map. alkalichi's tier 2 solves for it one slab
at a time, and `NonlocalChi` runs the solver through those slabs.

1. Install alkalichi, which is not on PyPI: `uv sync --group alkalichi` here,
   or `pip install git+https://github.com/taladjidi/alkalichi`.
2. Build an `NLSE` with no medium of its own (`n2=0`, `alpha=0`, `Isat`,
   `nl_length`, `V` and `chi` left unset) at the pumping table's wavelength.
3. Build alkalichi's medium on the solver's grid, wrap it in `NonlocalChi`
   with a `slab_length`, and call its `out_field` with `simu` and
   `simu.out_field`'s arguments.

```python
import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import CELL_RADIUS, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from NLSE import NLSE, NonlocalChi

table = build_pumping_table(423.15, -2e9)  # Rb87 D2 at 150 C, -2 GHz
L = 5e-3  # m
# No medium of its own, at the table's wavelength: the table is the medium
simu = NLSE(alpha=0, power=1, window=12.8e-3, n2=0, V=None, L=L,
            NX=128, NY=128, wvl=table.wavelength)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 2.23e-3**2).astype(np.complex64)

grid = plane_grid(simu.X, simu.Y, CELL_RADIUS)
medium = nonlocal_medium(grid, table, default_transport(table, CELL_RADIUS))
slabs = NonlocalChi(medium, slab_length=1e-3)  # m
E_out = slabs.out_field(simu, E_in, L, verbose=False)  # simu.out_field's arguments
```

The gallery's [rubidium vapour from
alkalichi](../auto_examples/alkalichi_vapour) runs this beam beside
alkalichi's local chi(I) table, and plots what the transport changes.

What `NonlocalChi` does with each slab, at the wall and when the run ends,
and what a slab costs:
[`NonlocalChi`](../solvers_overview.md#nonlocalchi-a-susceptibility-from-alkalichi).
