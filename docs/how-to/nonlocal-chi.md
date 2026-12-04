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

## Solve chi on a coarser grid

A solve costs about its box's pixels, and the box follows the medium's pixel.
Build the medium on every f-th point of the solver's axes: `chi_map` solves
the populations on that window, from every f-th pixel of the intensity, and
reads chi out at each of the solver's pixels (alkalichi's
`docs/how-to/nonlocal-slab.md`, "Read chi out on a finer grid"):

```python
grid = plane_grid(simu.X[::2], simu.Y[::2], CELL_RADIUS)  # f = 2: 64^2 points
medium = nonlocal_medium(grid, table, default_transport(table, CELL_RADIUS))
E_out = NonlocalChi(medium, slab_length=1e-3).out_field(simu, E_in, L, verbose=False)
```

f is the ratio of the solver's points to the medium's along each axis, and
may differ between x and y. `out_field` refuses, before any solve, a medium
whose points do not divide the solver's (`simu.X[::3]` of 128 points) or that
is off `simu.X[::f]` (`simu.X[1::2]`, which alkalichi would take, and its chi
would be one solver pixel off). f = 1 is the solver's own grid.

Pick f from the finest structure of the intensity, not from the beam's width:

- f = 2 is safe on vortex planes;
- f = 4 is about a per cent off at the vortex cores;
- f = 8 is for smooth beams only;
- keep f = 1 while the beam is still lit at the window's edge.

alkalichi's own figures (its page above; M3 Max, 12 threads, tolerance 1e-5,
1024² of 12.5 µm), against the same plane solved on the fine grid: a warm
call takes 1.15, 0.32 and 0.086 s at f = 2, 4 and 8 against 4.4 s, at a peak
memory of 4.0, 1.3 and 0.68 GB against 8.7 GB; max |chi - chi_fine| over
max |chi_fine - chi(0)| is

| plane | f = 2 | f = 4 | f = 8 |
|---|---|---|---|
| vortex, 4 cm in | 8.8e-3 | 1.8e-2 | 3.4e-2 |
| vortex, 12 cm in | 3.0e-4 | 3.8e-3 | 6.1e-2 |

and a 20 cm vortex march at f = 2 ends with the pair at +50.42° against
+51.04° on the fine grid.

A whole run, `NonlocalChi` on the gallery example's beam at 1024² (12.5 µm
pixels) and 2048² (6.25 µm), per solve and per slab, and the output against f = 1 at 1024²
(relative L2, largest phase difference on the pixels lit above 1e-3 of the
peak). On an Apple GPU `NonlocalChi` runs alkalichi's Metal solve, on an
NVIDIA GPU its CUDA solve (under a CUPY solver, on the device's intensity),
elsewhere its CPU solve, in brackets; the configuration is in the log linked below:

:::{figure} ../img/charts/nonlocal-chi-solve.svg
:alt: Bar chart of the table below: chi_map's seconds a solve, Metal solve beside the CPU solve, with a slab's propagation in grey, and the run's peak memory, at each grid and f.

A whole run of `NonlocalChi` on the gallery example's beam: a solve of chi, the Metal solve beside the CPU solve (in brackets in the table), a slab's propagation (grey), and the run's peak memory. The configuration is in the log linked below.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocal-chi-solve -->

| N², f | box | chi_map s / solve | propagation s / slab | peak memory GB | L2 / phase (rad) |
|---|---|---|---|---|---|
| 1024², 1 | 2250² | 1.03 (3.7) | 0.034 | 12.8 (14.9) | – |
| 1024², 2 | 1152² | 0.21 (0.91) | 0.026 | 4.0 (4.4) | 1.0e-4 / 2.9e-4 |
| 1024², 4 | 576² | 0.060 (0.23) | 0.030 | 1.8 (1.8) | 1.0e-4 / 2.9e-4 |
| 2048², 2 | 2250² | 1.08 (3.8) | 0.15 | 14.8 (16.4) | – |
| 2048², 4 | 1152² | 0.22 (1.0) | 0.14 | 5.6 (5.8) | – |
| 2048², 8 | 576² | 0.069 (0.30) | 0.16 | 3.2 (3.2) | – |

</details>

The Metal solve is 3.5 to 4.6 times faster at 86 to 102 % of the CPU solve's
peak memory, and its
output is 2e-6 to 4e-6 from the CPU solve's. It keeps that lead in a weak
beam: a run of the vapour example costs the same from 1 W down to 0.1 mW.

On an RTX 3050 (8 GB) under a CUPY solver, the CUDA solve takes 0.55 s a
solve at 1024², f = 2, 0.18 s at f = 4, 0.76 s at 2048², f = 4, and 0.38 s at
f = 8: 4.1 to 9.1 times faster than the CPU solve on its Ryzen 3 4100 (4
cores), on 1.1 to 1.4 GB of host memory (2.0 to 5.0 GB for the CPU solve) and
1.2 to 4.5 GB of the card's.

With a vortex pair 200 µm apart on the beam (cores of 50 µm), the output at
1024² (CPU solve) is 1.1e-4 / 1.3e-3 rad off at f = 2 and 6.2e-4 / 1.9e-2 rad at f = 4.
2048² at f = 1 needs a box of 4500², about 60 GB: not run.

All the measurements: optimization log, [the coarse
medium](../optimization-log.md#nonlocalchi-on-a-coarse-medium-2026-12-03), [the Metal
solve](../optimization-log.md#nonlocalchi-solves-chi-on-metal-2026-12-04) and [the CUDA
solve](../optimization-log.md#nonlocalchi-solves-chi-on-cuda-2026-12-04).

The gallery's [rubidium vapour from
alkalichi](../auto_examples/alkalichi_vapour) runs this beam beside
alkalichi's local chi(I) table, and plots what the transport changes.

What `NonlocalChi` does with each slab, at the wall and when the run ends,
and what a slab costs:
[`NonlocalChi`](../solvers_overview.md#nonlocalchi-a-susceptibility-from-alkalichi).
