# Solvers Overview

All solvers share a common interface inherited from the base `NLSE` class. This page covers the solver hierarchy, features, and usage patterns.

## Inheritance

All solver classes inherit from the main `NLSE` class to minimize code duplication:

```
NLSE (2D base class)
├── NLSE_1d          - 1D specialization
│   └── NLSE_radial  - a cylindrically symmetric beam, on its radius
├── NLSE_3d          - 3D+1 paraxial propagation
├── CNLSE            - Coupled NLSE (two-component)
│   ├── CNLSE_1d     - 1D coupled
│   └── DDGPE        - Driven-dissipative GPE
└── GPE              - Gross-Pitaevskii equation
```

## Solver Comparison

| Solver | Dimensions | Components | Unit system | Non-locality | GVD |
|--------|-----------|------------|-------------|-------------|-----|
| `NLSE` | 2D | 1 | Optics (SI) | Yes | No |
| `NLSE_1d` | 1D | 1 | Optics (SI) | Yes | No |
| `NLSE_radial` | 1D, the radius | 1 | Optics (SI) | Yes | No |
| `NLSE_3d` | 3D | 1 | Optics (SI) | Transverse | Yes |
| `CNLSE` | 2D | 2 | Optics (SI) | Yes | No |
| `CNLSE_1d` | 1D | 2 | Optics (SI) | Yes | No |
| `GPE` | 2D | 1 | Atomic (SI) | Yes | No |
| `DDGPE` | 2D | 2 | Polariton | Yes | No |

## The equation each solver integrates

`NLSE` itself is the 2D paraxial equation set out in
[Physics Background](physics_problem.md); the rest specialise or extend it.

- `NLSE_1d`: the same equation with $\partial_x^2$ in place of
  $\nabla_\perp^2$, for a beam uniform along $y$: `power` is then per unit
  length ([Conventions](conventions.md#signs-and-units)).
- `NLSE_3d`: the same equation with the dispersion term $D_0$. The field holds
  every time sample of every transverse point, so memory grows with
  `NX * NY * NZ`.
- `CNLSE`, and `CNLSE_1d` in 1D: two coupled components, in
  [Coupled NLSE](physics_problem.md#coupled-nlse-cnlse).
- `GPE`: the Gross-Pitaevskii equation, in
  [Gross-Pitaevskii Equation](physics_problem.md#gross-pitaevskii-equation-gpe).
- `DDGPE`: below.

### The `DDGPE` class

The DDGPE class allows to solve the temporal evolution of two coupled fields in a driven-dissipative context.

It was designed to study problems like the evolution of exciton polaritons in microcavities.

Its equations are Eq. (1.87)-(1.88) of K. Guerrero-Feuillet's thesis,
[*Rotational superradiance in a polariton quantum fluid*](https://theses.hal.science/tel-05677012)
(Sorbonne Université, 2026, [p. 42](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=42)), with a cross term `g12`
and a saturation added, and a dark exciton reservoir $n$ as LKB's
[ddGPE](https://github.com/Quantum-Optics-LKB/ddGPE/blob/1b880dfa17ce7fc0dfc71bd5aba5be6bc5beb840/README.md#L152) adds it, after the thesis's Eq. (1.91)
([p. 43](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=43)). Its arguments are in the thesis's units, which
[Conventions](conventions.md#gpe-and-ddgpe) lists:

- `T`, `window`, `nl_length`, the rates `gamma`, `gamma_in` and `gamma_r`,
  and `g` and `g_r` as in [Table 2.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=78), a linewidth in meV over
  [ħ = 0.6582 meV·ps](https://physics.nist.gov/cgi-bin/cuu/Value?hbarev)
  being a rate (ħg = 0.01 meV·µm² is a `g`);
- `omega`, `omega_exc`, `omega_cav` and `detuning` as the energies of
  [Table 3.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=120) over ħ;
- `k_z` as in [Eq. (1.10)-(1.11)](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=15);
- `V`, `g12` and `Isat`, which the thesis does not give: a rate like the ω's,
  `g`'s unit, and a density, since $g|\psi|^2$ is a rate.

It works in the frame turning at the pump frequency $\omega_p$:

$$
\begin{split}
i\partial_t\psi_X &= \left(\omega_X - \omega_p + V + g|\psi_X|^2 s
  - g_{12}|\psi_C|^2 s + g_r n - \frac{i\gamma_X}{2}s
  - \frac{i\gamma_\text{in}}{2}\right)\psi_X + \frac{\Omega}{2}\psi_C \\
i\partial_t\psi_C &= \left(\omega_C\sqrt{1 - \nabla^2/k_z^2} - \omega_p + V
  - g_{12}|\psi_X|^2 s - g_2|\psi_C|^2 s - \frac{i\gamma_C}{2}s
  - \frac{i\gamma_\text{in}}{2}\right)\psi_C + \frac{\Omega}{2}\psi_X + F_p \\
\partial_t n &= \gamma_\text{in}\left(|\psi_X|^2 + |\psi_C|^2\right) - \gamma_r n
\end{split}
$$

where

- $\psi_X$ and $\psi_C$ are the exciton and cavity fields
- $\omega_X$, $\omega_C$ are `omega_exc` and `omega_cav`; $k_z$ is `k_z`
- $\omega_p = \omega_{LP} + \delta$, with $\delta$ the `detuning` and
  $\omega_{LP} = \frac{\omega_X + \omega_C}{2}
  - \frac{1}{2}\sqrt{(\omega_X - \omega_C)^2 + \Omega^2}$ the lower polariton
- $\Omega$ is `omega`, the Rabi coupling
- $g$ and $g_{12}$ are `g` and `g12`; $\gamma_X$ and $\gamma_C$ are the losses:
  `gamma` the exciton's, `gamma2` the cavity's (an alias of `alpha2`), both
  starting at the constructor's `gamma`
- $g_2$ is `g2`, the cavity field's own interaction, an attribute that starts
  at 0. It has the cross term's sign, not $g$'s: a positive `g2` is attractive
- $V$ is the potential, on both fields unless `V2` is set
- $s = 1/(1 + |\psi_X|^2/I_\text{sat} + |\psi_C|^2/I_\text{sat})$, 1 by default
- $F_p$ is the pump, applied by the `laser_excitation` argument of `out_field`
- $n$ is the dark exciton reservoir's density, `simu.reservoir`, in 1/µm²;
  $\gamma_\text{in}$, $\gamma_r$ and $g_r$ are `gamma_in`, its feeding rate
  and the loss it adds to each field, `gamma_r`, its decay, and `g_r`, the
  exciton's shift per unit density. All three default to 0, which leaves the
  reservoir out ([Migrate from LKB's ddGPE](how-to/migrate_from_ddgpe.ipynb)
  maps their parameters onto these)

## Common Interface

All solvers are imported from the top-level package:

```python
from NLSE import NLSE, NLSE_1d, NLSE_radial, NLSE_3d, CNLSE, CNLSE_1d, GPE, DDGPE
```

### Constructor arguments

Each solver takes its physical parameters at construction, by keyword only: a
positional argument raises `TypeError`. `NLSE`'s signature:

```text
NLSE(*, alpha, power, window, n2, V, L, NX=1024, NY=1024, Isat=inf,
     nl_length=0, wvl=7.8e-07, backend=__BACKEND__)
```

`alpha`, `power`, `window`, `n2`, `V` and `L` have no default. `window` is
one width or `(wx, wy)`, `V` an array or `None`, and `backend` defaults to the
backend NLSE picked when it was imported (`NLSE.utils.__BACKEND__`). The unit
of each is in [Conventions](conventions.md#signs-and-units).

The grid, `NX`, `NY` and `window`, and `NLSE_3d`'s `NZ` and `window_t`, is
read-only once the solver is built: assigning one raises `AttributeError`.
Build a new solver for another grid.

### Saving and Rebuilding

`simu.to_dict()` returns the constructor arguments as the solver now runs,
read back from its attributes (`Isat` from `I_sat`, `wvl` from `wl`), with
the attributes no argument sets (the second component's `n21`, `n22`,
`alpha2`, `power2`, `I_sat2` and `V2`, and `k2` once it was assigned;
`DDGPE`'s `g2` and `omega_pump`) and `k`, the wavenumber in force.
`NLSE.from_dict(params)` builds a solver that propagates identically, whose
`k2` follows `k` exactly when the original's did. `chi` and `DDGPE`'s
`reservoir` are not saved; assign them again:

```python
params = simu.to_dict()
same = NLSE.from_dict(params)
```

The values are plain numbers in the units of `UNITS`, and arrays such as `V`
are the solver's own, not copies; the `window` is a tuple. The keys no
argument has are not in `UNITS`: each holds the attribute as the run reads
it, in the unit of the first component's attribute it mirrors (`n21` as
`n12`, `n22` as `n2`, `alpha2` as `alpha`, `power2` as `power`, `I_sat2` as
`I_sat`, `V2` as `V`, `k2` as `k`), `g2` in that of `g` and `omega_pump` in
rad/ps. `k` is in rad/m; in kg for `GPE`, where it holds `m`; and for
`DDGPE` $2\pi/10^{-30}$, from the placeholder wavelength it builds its base
class with.

`wvl` is `2 pi / k`, and the constructor's `k = 2 pi / wvl` can miss `k`'s
last bit (`GPE`'s `m` likewise), so `from_dict` puts the saved `k` back when
it agrees with the rebuilt one to that round-off. When it does not, as after
editing `wvl` or `m` in the dict, it raises `ValueError`: remove the `k` key
to build from the edited argument alone.
`json.dumps(params)` works when no value is an array or a float32; an infinite
`Isat` is written `Infinity`, which Python's `json` reads back but a strict
JSON parser does not. A subclass's own constructor arguments come back if it
stores each as an attribute of the same name; its `*args` and `**kwargs` are
left out, so one that hands its base's arguments on through `**kwargs`
cannot be rebuilt from its dict: `from_dict` raises `TypeError` for the
missing ones.

### Propagation

The main entry point is `out_field()`:

```python
E_out = simu.out_field(
    E_in,                # input field, rescaled to `power` when normalize=True
    z,                   # propagation distance
    delta_z=None,        # step; None derives one from the field
    splitting=Splitting.STRANG,  # LIE O(dz), STRANG O(dz^2), YOSHIDA O(dz^4)
    method=Method.SPLIT_STEP,  # SPLIT_STEP or RK4
    callback=None,       # callback function(s)
    callback_args=(),    # additional callback arguments
    plot=False,          # plot results
    verbose=False,       # print the time the run took
    normalize=True,      # normalize to total power
)
```

The returned field `E_out` is in physical units (V/m for optical solvers). It
is a NumPy array when `E_in` was one, and stays on the device when `E_in` was a
device array; `simu.to_numpy(E_out)` copies either to a NumPy array.

`DDGPE.out_field(E_in, t, laser_excitation, ...)` differs. The time `t`
replaces `z`, and the pump is a required third argument (`None` for
`DDGPE.laser_excitation`). There is no `method` and no `normalize`: the field
is never rescaled. `callback_args` is a list of tuples, the pump's first,
then one per callback; with `None` the pump's is `DDGPE.laser_excitation`'s
`(F_pump_r, F_pump_t, F_probe_r, F_probe_t)`, the pump's and the probe's
profiles in space and in time. `examples/ddgpe.py` is a complete run.

The drive is split as Strang splits a step, $D(\Delta t/2)\,S(\Delta t)\,D(\Delta t/2)$:
half of each step's pump and probe is added before the step and half after,
each half sampled at its own midpoint, so a driven run is second order in
$\Delta t$ under `Splitting.STRANG`, the default (`Splitting.LIE` stays first
order). The callbacks see the field after the second half, at a whole step.

With `DDGPE.laser_excitation` as the only callback and one-dimensional time
profiles, the pump and probe are sampled when each medium segment starts (a run
with no medium change has one), and the run adds the half kicks from those
samples, the two that meet between steps as one add, inside the step where
MLX's native step or CUPY's and OpenCL's passes take the run. Otherwise
`out_field` calls the excitation itself on each half of every step, with
`simu._current_delta_z` the half step and `t` where that half ends,
and `DDGPE.add_noise` with a callback of your own runs after it. Either way
`DDGPE.laser_excitation`'s spatial profiles go to the device once per run and
are read-only until it ends, so a callback that writes to one raises; a drive
that changes in space during a run is a `laser_excitation` of your own, which
converts what it adds.

A run with the reservoir on (`simu.reservoir` set or a `gamma_in` not 0) steps
on the host path, not MLX's native Metal step or CUPY's and OpenCL's
fused-axis passes,
whatever its callbacks.

### Coordinate Grids

After initialization, the solver provides coordinate arrays:

```python
# 2D solvers (NLSE, CNLSE, GPE, DDGPE)
simu.X       # 1D x-coordinate array
simu.Y       # 1D y-coordinate array
simu.XX      # 2D meshgrid (x)
simu.YY      # 2D meshgrid (y)
simu.delta_X # grid spacing in x
simu.delta_Y # grid spacing in y

# 1D solvers (NLSE_1d, CNLSE_1d)
simu.X       # 1D coordinate array
simu.delta_X # grid spacing

# Radial solver (NLSE_radial): the Hankel transform's nodes, no delta_X
simu.X         # the nodes' radii, not evenly spaced
simu.node_area # each node's area in m^2: sum(node_area * f) integrates f
simu.Kx        # the nodes' wavenumbers in rad/m

# 3D solver (NLSE_3d): the 2D arrays, every meshgrid of shape (NY, NX, NZ)
simu.T       # NZ samples over window[2], the end point left out: the axis is periodic
simu.delta_T # time spacing
simu.TT      # meshgrid (t)
simu.Omega   # meshgrid of angular frequencies (t)

# Fourier space
simu.Kx      # x spatial frequencies
simu.Ky      # y spatial frequencies
simu.Kxx     # 2D meshgrid of frequencies (x)
simu.Kyy     # 2D meshgrid of frequencies (y)
```

A 1D solver holds its line alone: `X`, `delta_X` and `Kx`, with `NY` equal
to 1. It has no `Y`, `XX`, `YY`, `delta_Y`, `Ky`, `Kxx` or `Kyy`, as
meshgrids against a y axis would cost 24 bytes per point for every row.

### `ChiTable`: a tabulated susceptibility

A model of the medium, a thermal vapour say, can hand the solver its total
susceptibility as a table against intensity instead of `n2`, `alpha` and
`Isat`. Each pixel then follows $dI/dz = -k\,\mathrm{Im}\,\chi(I)\,I$ and
$d\phi/dz = \tfrac{k}{2}\,\mathrm{Re}\,\chi(I)$, stepped by RK4 in $\ln I$
(exact for a constant $\chi$) on every backend.
[How to use a tabulated chi(I) medium](how-to/chi-table.md) runs one.

- `ChiTable.from_arrays(intensity, chi, chi_zero, wavelength=None)` takes
  log-spaced intensities in W/m², $\chi$ at each (one row per simulation of a
  batch) and $\chi(0)$; `ChiTable.from_npz(path)` reads the same arrays,
  `intensity`, `chi`, `chi_zero` and `wavelength`, from a model's `.npz`.
  The table is resampled to `points_per_decade` (512 by default) by PCHIP in
  $\ln I$, which adds no gain, and $\mathrm{Re}\,\chi(0)$, a phase common to
  the whole beam, is subtracted. Below its first node $\chi$ is the line in
  $I$ down to $\chi(0)$; above its last it is held there.
- `chi_em=`, keyword only, takes $\mathrm{Im}\,\chi_{em}$ at each intensity,
  the part of the response that emits, real and $\geq 0$, resampled as
  $\mathrm{Im}\,\chi$ and 0 at zero intensity; `from_npz` reads it when the
  file holds `chi_em`. Only `LossNoise` reads it
  ([Callbacks](callbacks.md)).
- `simu.chi = table` makes the table the whole medium: `n2`, `alpha` must be 0,
  `Isat` infinite and `nl_length` 0, and a table that records its wavelength
  must match the solver's. `NLSE`, `NLSE_1d` and `NLSE_radial` take one, with
  split-step only.
- `simu.chi_max_intensity` is the largest intensity the last run's steps read;
  a run that went past the table's last node warns.
- `simu.set_medium(V)` sets a potential, a complex $\chi(x, y)$ on the grid,
  next to the table; a callback may call it, and the next step applies it.
- The automatic step reads the table: the phase it puts on the brightest
  pixel, and how fast $\chi$ changes as $\ln I$ drifts, not the absorption
  itself.

### `NonlocalChi`: a susceptibility from alkalichi

`NonlocalChi(medium, slab_length, undersampling=1, restriction="sampled",
n_threads=None)` holds the
medium, over each slab of `slab_length`, at the $\chi(x, y)$ alkalichi's tier 2 solves for the intensity
at the slab's middle, and applies $V = \chi - \mathrm{Re}\,\chi(0)$ through
`simu.set_medium`. This is the
[lagged midpoint](numerical_methods.md#the-lagged-midpoint-of-nonlocalchi) of
alkalichi's `reference.march`: second order in the slab the steps make, for
one solve a slab.
[How to drive a nonlocal chi with alkalichi](how-to/nonlocal-chi.md) runs
one.

- `NonlocalChi.out_field(simu, E_in, z, ...)` takes `simu.out_field`'s
  arguments after the solver and runs it. A slab ends at the first step end
  `slab_length` or more past its start, whatever the step; `math.inf` makes
  the run one slab. A step that does not divide `slab_length` makes the slab
  whole steps long: 0.3 mm steps make 1 mm slabs 1.2 mm.
- The copy of the field that predicts a slab's middle is carried half the
  slab, cut at `L` or the run's end, and callbacks see the run's steps alone,
  not the copy's. The first slab's previous $\chi$ is solved from the field
  the run starts from, scaled to `simu.power` unless `normalize=False`, in
  V/m ($I = c\epsilon_0 |E|^2 / 2$).
- The run's step is settled once, as `simu.out_field` settles it, under the
  first slab's previous $\chi$, then under its own: where that caps the step
  lower, the first middle is carried again at the lower step (one more solve
  each time), so that the run takes the step the middle was carried at. A
  later slab's $\chi$ does not lower the step: the run settles it once. At
  `z = 0` nothing is solved; a keyword `simu.out_field` does not take is
  refused before any solve.
- Halving `slab_length` and the step with it divides the error by about 4
  ([the lagged midpoint](numerical_methods.md#the-lagged-midpoint-of-nonlocalchi)
  gives the order and the test that holds it). At a step kept while
  `slab_length` halves, the ratio falls under 4 once the slab is a few steps
  long.
- A step a callback asks for, `adapt_delta_z`'s or another, comes in after
  the run's callbacks: asked for at a slab's last step, it moves the slab's
  end but not its middle, and costs that slab its second order.
  `adapt_delta_z` asks for none here: it reads the phase rate n2 sets, and
  n2 is 0. A backward run (`delta_z < 0`) carries the copy backward as well.
- The solver is `NLSE` (`NLSE_radial` on a radius), with no medium of its own:
  no n2, alpha, Isat, nl_length, V or chi table (each is the whole medium), at
  the medium's wavelength.
- A two-beam medium (alkalichi's `two_beam_medium`) runs a `CNLSE` the same
  way, its fluid the first component at `wvl` (D2), its defect the second at
  `k2` (D1): each slab sets `V` from $\chi_{D2}$ and `V2` from
  $\chi_{D1}$, both solved from the two intensities, each less its
  $\mathrm{Re}\,\chi(0)$. The second component has no medium of its own
  either (n22, n12, alpha2 zero, I_sat2 infinite), and the medium is on the
  solver's own grid: `undersampling=f` solves the populations on every f-th
  point and reads both $\chi$ out on the grid (`f` divides `NX` and `NY`;
  [how-to](how-to/nonlocal-chi.md#two-beams-in-a-cnlse)).
  `restriction="averaged"` gives the coarse solve the intensities' average about
  each point in place of their value there. Each slab's solve is
  alkalichi's Metal or CUDA one where built, else the CPU's; the intensities
  and both $\chi$ cross the host once a slab. With the CUDA solve under a CUPY
  solver $\chi$ of an untrapped medium stays on the GPU, and NLSE takes nothing
  through the host; alkalichi copies the intensities there, to sum or average
  them.
- Each member of a batch keeps its own slab state, the next solve's warm
  start, and the potential is batched. The march starts from the first
  middle's state without its history: `chi_map` extrapolates a start through
  the solves before, as if a slab apart, and the z = 0 solve is not.
- A medium on `plane_grid(simu.X[::f], simu.Y[::f], cell_radius)` is solved
  f times coarser a side, f the ratio of the solver's points to the medium's
  along each axis: `chi_map` takes the solver's intensity, solves the
  populations on the medium's window and reads $\chi$ out at the solver's
  pixels. A medium whose points do not divide the solver's, or off
  `simu.X[::f]` (on `simu.X[1::f]`, $\chi$ would be one pixel off), is
  refused before any solve
  ([how to pick f](how-to/nonlocal-chi.md#solve-chi-on-a-coarser-grid)).
- Outside the cell, where the window passes the wall, $\chi = 0$: no vapour,
  at the solver's pixels on a coarse medium too.
  Past `L`, and when the run ends, however it ends, the potential is cleared.
- `chi_map` runs synchronously inside the run's callback, while the
  propagation waits: the two must not overlap, so it takes the cores the
  solver leaves idle. `n_threads` caps the host threads of each solve (default:
  alkalichi's, one per CPU), for runs side by side; the `"jax"` solve ignores it.
- A slab whose power over the window is under $10^{-12}$ of its member's at the
  run's start (each batch member its own) is not solved: it takes $\chi(0)$,
  the linear medium (two beams: only when both are that dim).
- A slab costs one solve and half a slab of steps on the copy, and the run
  one solve more, the first slab's previous $\chi$. The solve dominates,
  about 0.08 s at 128² on 100 µm pixels, 0.38 s on 50 µm (M3 Max,
  CPU solve, its default 23 Doppler classes, from zero:
  [the log](optimization-log.md#nonlocalchi-on-a-coarse-medium-2026-12-03)):
  the box `plane_grid` builds holds the whole cell, so the pixel size, not
  the window, sets its size (288² and 576² here). On an Apple GPU a plane's
  solve runs on Metal and a radius's on the CPU; on an NVIDIA GPU both run on CUDA
  ([their times](how-to/nonlocal-chi.md#solve-chi-on-a-coarser-grid)).
  `chi_map` raises `RuntimeError` when a slab's solve does not converge.

### Non-locality

`nl_length` models a diffusive non-locality: the interaction and the
saturation read the intensity smoothed by `1 / (1 + nl_length**2 * K**2)` in
Fourier space ([Non-local interactions](physics_problem.md#non-local-interactions)).
The product is taken on the periodic grid, so the length is not rounded to
whole cells and the two axes keep their own spacing.

## Plotting

`simu.plot_field(A, z)`, on every solver, draws the field `A` at distance `z`
(a time for `GPE` and `DDGPE`). For `NLSE` that is three panels: the
density, the phase, and the magnitude of the Fourier transform; the coupled,
1D and 3D solvers draw their own components and axes.
`out_field(..., plot=True)` calls it on the output.

(units)=
(potentials)=
(step-size)=
(coupled-solvers-cnlse-cnlse-1d-ddgpe)=
(broadcasting-parallel-simulations)=
## Elsewhere

- Quantities with units: [How to pass quantities with units](how-to/units.md)
- Potentials: [How to add or change a potential](how-to/potential.md), with
  their signs and units in [Conventions](conventions.md#signs-and-units)
- The step: [Step Size](numerical_methods.md#step-size)
- Two components: [How to propagate two coupled fields](how-to/coupled-fields.md)
- Batches: [How to scan a parameter with broadcasting](how-to/broadcasting.md)
