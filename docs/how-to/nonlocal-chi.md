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
E_out = slabs.out_field(simu, E_in, L)  # simu.out_field's arguments
```

Build the table past the beam's peak intensity (`intensity_max`; `fluid_range`
and `defect_range` for two beams): alkalichi reads chi of a brighter intensity
at the table's top node, and `NonlocalChi` warns at the first solve of a run
where that happens.

A run with noise or fine structure needs a short slab: chi held over 1 mm or more
amplifies waves of a few tens of micrometres ([the lagged
midpoint](../numerical_methods.md#the-lagged-midpoint-of-nonlocalchi)). Compare a
run with one at half the slab.

## Solve chi on a coarser grid

A solve costs about its box's pixels, and the box follows the medium's pixel.
Build the medium on every f-th point of the solver's axes: `chi_map` solves
the populations on that window, from every f-th pixel of the intensity, and
reads chi out at each of the solver's pixels (alkalichi's
`docs/how-to/nonlocal-slab.md`, "Read chi out on a finer grid"):

```python
grid = plane_grid(simu.X[::2], simu.Y[::2], CELL_RADIUS)  # f = 2: 64^2 points
medium = nonlocal_medium(grid, table, default_transport(table, CELL_RADIUS))
E_out = NonlocalChi(medium, slab_length=1e-3).out_field(simu, E_in, L)
```

f is the ratio of the solver's points to the medium's along each axis, and
may differ between x and y. `out_field` refuses, before any solve, a medium
whose points do not divide the solver's (`simu.X[::3]` of 128 points) or that
is off `simu.X[::f]` (`simu.X[1::2]`, which alkalichi would take, and its chi
would be one solver pixel off). f = 1 is the solver's own grid.

Pick f from the finest structure of the intensity, not from the beam's width:

- f = 2 is safe on vortex planes;
- f = 4 is 0.4 to 1.8 per cent off at the vortex cores (the table below);
- f = 8 is for smooth beams only;
- keep f = 1 while the beam is still lit at the window's edge.

f = 2, 4 and 8 solve about 4, 14 and 50 times faster than the fine grid on the CPU.

## One beam on a radius

A round beam in the round cell is a function of the radius alone: build the
medium on alkalichi's `radial_grid` at `NLSE_radial`'s nodes,
`radial_grid(disc.NX, disc.window[0] / 2)`, and run it as on the plane.
alkalichi wants the disc past the cell's wall, at 12.7 mm; this disc, 60 mm
across, reaches 30 mm:

```python
from alkalichi.ballistic import radial_grid
from NLSE import NLSE_radial
from scipy.constants import c, epsilon_0

disc = NLSE_radial(alpha=0, power=1, window=60e-3, n2=0, V=None, L=L,
                   NX=256, wvl=table.wavelength)
E_r = np.exp(-disc.X**2 / 2.23e-3**2).astype(np.complex64)
on_radius = nonlocal_medium(radial_grid(disc.NX, disc.window[0] / 2), table,
                            default_transport(table, CELL_RADIUS))
E_r_out = NonlocalChi(on_radius, slab_length=1e-3).out_field(disc, E_r, L)

# The power out of the radius, and of the coarse plane's run above
radial_power = c * epsilon_0 / 2 * np.sum(np.abs(E_r_out) ** 2 * disc.node_area)
plane_power = c * epsilon_0 / 2 * np.sum(np.abs(E_out) ** 2) * simu.delta_X**2
print(f"{radial_power:.3f} W, {plane_power:.3f} W")
```

```text
0.698 W, 0.698 W
```

The radius, 256 nodes, solves in 0.03 s where the plane of 128² at f = 1 takes
0.35 s (L = 5 mm in 1 mm slabs, complex64, M3 Max, MLX, the least of 5 solves
after a first). `out_field` refuses, before any solve, a radial medium on
`NLSE`, a plane one on `NLSE_radial`, a radial medium off the solver's nodes,
and a two-beam medium on a radius: `NLSE_radial` carries one beam.

[A gallery page](../auto_examples/fluid_profile_fit) fits this model's power,
waist and temperature to a measured exit profile.

[Another](../auto_examples/nonlinear_phase_front) scans it for the largest
nonlinear phase a 5 W beam picks up.

## Two beams in a CNLSE

alkalichi's two-beam medium is a D2 fluid beam and a D1 defect beam in one
cell, each beam's $\chi$ set by both intensities. `NonlocalChi` runs it in a
`CNLSE`: the fluid is the first component, at the table's D2 wavelength, the
defect the second, with `k2` at D1, and neither has a medium of its own:

```python
from alkalichi.nonlocal_chi import two_beam_medium
from alkalichi.pumping import build_two_beam_table
from NLSE import CNLSE

# 150 C; the fluid 8 GHz red of D2, the defect 2 GHz blue of D1; the fluid's
# table (W/m²) reaches past its peak, 1.0e6 here
pair = build_two_beam_table(423.15, -8e9, 2e9, fluid_range=(1e2, 3e6))
coupled = CNLSE(alpha=0, power=1, window=3.2e-3, n2=0, n12=0, V=None, L=L,
                NX=128, NY=128, wvl=pair.wavelength["D2"])
coupled.k2 = 2 * np.pi / pair.wavelength["D1"]
fluid = 2.7e4 * np.exp(-(coupled.XX**2 + coupled.YY**2) / 1.7e-3**2)  # 4.5 W, V/m
defect = 8.7e4 * np.exp(-(coupled.XX**2 + coupled.YY**2) / 80e-6**2)  # 0.1 W
E_pair = np.stack((fluid, defect)).astype(np.complex64)

beams = two_beam_medium(plane_grid(coupled.X, coupled.Y, np.inf), pair,
                        default_transport(pair, np.inf))
E_pair_out = NonlocalChi(beams, slab_length=1e-3).out_field(
    coupled, E_pair, L, normalize=False)
```

Each slab sets `V` from the D2 $\chi$ and `V2` from the D1 one; the medium
is wall-less here (`np.inf`). Its grid, its solve and what crosses the host:
[`NonlocalChi`](../solvers_overview.md#nonlocalchi-a-susceptibility-from-alkalichi).

Two beams are coarsened by an option, not by the medium's grid: keep the
medium on the solver's and pass `undersampling`,

```python
NonlocalChi(beams, slab_length=1e-3, undersampling=2)
```

which solves the populations on every second point and reads both $\chi$
out on the solver's grid ([alkalichi's
`chi_maps(..., undersampling=f)`](https://github.com/taladjidi/alkalichi/blob/a9954077a72d388dd7429f132a4dafbf857b6660/docs/how-to/nonlocal-slab.md)).
`f` divides `NX` and `NY`. Keep the coarse pixel at or below half the
narrowest waist: alkalichi measures an error under 0.5 % of the contrast
there, 1 to 6 % at one coarse pixel a waist. The last `f - 1` pixels of each
axis lie past the coarse window, so keep the beams dark at the window's edge.
On this page's beams (25 µm pixels and an 80 µm defect, 1.6 coarse pixels a
waist at `f = 2`) the first slab's `V` and `V2` move by 0.26 % and 0.44 % of
their largest value; by 0.09 % and 0.12 % with a 200 µm defect.

The coarse solve takes each intensity at its own points. A beam about one
coarse pixel wide then sees a medium that depends on where it sits between
two of them, and a long propagation moves it: `restriction="averaged"`
gives the solve the mean of each intensity about every coarse point
instead, and the readout still uses the solver's own. On a 23 µm filament
with 20 µm coarse pixels (`f = 4`, 200 mm of vapour), alkalichi measures
the filament 15 µm off its node on each axis sampled, and within 1.2 µm
averaged with its peak 8 % above the full solve's (one run; [alkalichi's
how-to](https://github.com/taladjidi/alkalichi/blob/a9954077a72d388dd7429f132a4dafbf857b6660/docs/how-to/nonlocal-slab.md)).
On one slab the averaged solve does not lower the error, so `"sampled"`
stays alkalichi's default and this one's.

The gallery's [rubidium vapour from
alkalichi](../auto_examples/alkalichi_vapour) runs this beam beside
alkalichi's local chi(I) table, and plots what the transport changes.

What `NonlocalChi` does with each slab, at the wall and when the run ends,
and what a slab costs:
[`NonlocalChi`](../solvers_overview.md#nonlocalchi-a-susceptibility-from-alkalichi).

[A gallery page](../auto_examples/trapped_fluid) holds a fluid inside a ring of
the second beam.
[Another](../auto_examples/prethermal_fluid) puts noise on a fluid that nothing holds and measures how far it is from thermal.
[A third](../auto_examples/melting_lattice) launches vortex lattices into the held fluid and follows them as they melt.

## Timings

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
peak). On an Apple GPU `NonlocalChi` runs alkalichi's Metal solve on a plane and
its CPU solve on a radius, where that one is faster, on an NVIDIA GPU its CUDA
solve (under a CUPY solver, on the device's intensity), elsewhere its CPU solve,
in brackets; the configuration is in the log linked below:

:::{figure} ../img/charts/nonlocal-chi-solve.svg
:alt: Bar chart of the table below: chi_map's seconds a solve, Metal solve beside the CPU solve, with a slab's propagation in grey, and the run's peak memory, at each grid and f.

A whole run of `NonlocalChi` on the gallery example's beam: a solve of chi, the Metal solve beside the CPU solve (in brackets in the table), a slab's propagation (grey), and the run's peak memory. The configuration is in the log linked below.
:::

<details>
<summary>The numbers</summary>

<!-- chart: nonlocal-chi-solve -->

| N², f | box | chi_map s / solve | propagation s / slab | peak memory GB | L2 / phase (rad) |
|---|---|---|---|---|---|
| 1024², 1 | 2250² | 1.02 (3.7) | 0.034 | 12.8 (14.9) | – |
| 1024², 2 | 1152² | 0.20 (0.91) | 0.026 | 4.0 (4.4) | 1.0e-4 / 2.9e-4 |
| 1024², 4 | 576² | 0.048 (0.23) | 0.030 | 1.9 (1.8) | 1.0e-4 / 2.9e-4 |
| 2048², 2 | 2250² | 1.09 (3.8) | 0.15 | 14.8 (16.4) | – |
| 2048², 4 | 1152² | 0.23 (1.0) | 0.14 | 5.6 (5.8) | – |
| 2048², 8 | 576² | 0.068 (0.30) | 0.16 | 3.4 (3.2) | – |

</details>

The Metal solve is 3.5 to 4.8 times faster at 86 to 106 % of the CPU solve's
peak memory (M3 Max, 48 GB, `benchmarks/nonlocal_chi_coarse.py run N f`,
complex64 on MLX, 2026-12-04), and its output is 1.7e-6 to 4.4e-6
(relative L2) from the CPU solve's
([the log](../optimization-log.md#nonlocalchi-solves-chi-on-metal-2026-12-04)).
It keeps that lead in a weak beam: a run of the vapour example costs the same
from 1 W down to 0.1 mW.

On an RTX 3050 (8 GB) under a CUPY solver, the CUDA solve takes 0.50 s a
solve at 1024², f = 2, 0.14 s at f = 4, 0.59 s at 2048², f = 4, and 0.22 s at
f = 8: 7.4 to 10 times faster than the CPU solve on its Ryzen 3 4100 (4
cores), on 1.1 to 1.4 GB of host memory (2.0 to 5.0 GB for the CPU solve) and
1.2 to 4.5 GB of the card's.

With a vortex pair 200 µm apart on the beam (cores of 50 µm), the output at
1024² (CPU solve) is 1.2e-5 / 1.6e-3 rad off at f = 2 and
7.1e-4 / 2.4e-2 rad at f = 4. 2048² at f = 1 needs a box of 8640², over 200 GB:
not run.

All the measurements: optimization log, [the coarse
medium](../optimization-log.md#nonlocalchi-on-a-coarse-medium-2026-12-03), [the Metal
solve](../optimization-log.md#nonlocalchi-solves-chi-on-metal-2026-12-04) and [the CUDA
solve](../optimization-log.md#nonlocalchi-solves-chi-on-cuda-2026-12-04).
