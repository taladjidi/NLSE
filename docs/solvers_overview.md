# Solvers Overview

All solvers share a common interface inherited from the base `NLSE` class. This page covers the solver hierarchy, features, and usage patterns.

## Inheritance

All solver classes inherit from the main `NLSE` class to minimize code duplication:

```
NLSE (2D base class)
├── NLSE_1d          - 1D specialization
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
| `NLSE_3d` | 3D | 1 | Optics (SI) | Transverse | Yes |
| `CNLSE` | 2D | 2 | Optics (SI) | Yes | No |
| `CNLSE_1d` | 1D | 2 | Optics (SI) | Yes | No |
| `GPE` | 2D | 1 | Atomic (SI) | Yes | No |
| `DDGPE` | 2D | 2 | Polariton | Yes | No |

## The equation each solver integrates

`NLSE` itself is the 2D paraxial equation set out in
[Physics Background](physics_problem.md); the rest specialise or extend it.

- `NLSE_1d`: the same equation with $\partial_x^2$ in place of
  $\nabla_\perp^2$. The beam is uniform along $y$, so `power` is per unit
  length, in W/m; `CNLSE_1d` takes it so too.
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
([p. 43](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=43)). Its arguments are in the thesis's units:

- from [Table 2.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=78): `T` in ps, `window` and `nl_length` in
  µm, `gamma`, `gamma_in` and `gamma_r` in 1/ps (a linewidth in meV over
  [ħ = 0.6582 meV·ps](https://physics.nist.gov/cgi-bin/cuu/Value?hbarev)) and `g` and
  `g_r` in rad·µm²/ps (ħg = 0.01 meV·µm²);
- from [Table 3.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=120): `omega`, `omega_exc`, `omega_cav` and
  `detuning` in rad/ps, the energies it gives in meV over ħ;
- from [Eq. (1.10)-(1.11)](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=15): `k_z` in 1/µm;
- derived, as the thesis does not state them: `V` in rad/ps, a rate like the
  ω's; `g12`, not in the thesis, in the unit of `g`; and `Isat` in 1/µm²,
  since $g|\psi|^2$ is a rate and so $|\psi|^2$ a density in 1/µm².

It works in the frame turning at the pump frequency $\omega_p$:

$$
\begin{split}
i\partial_t\psi_X &= \left(\omega_X - \omega_p + V + g|\psi_X|^2 s
  - g_{12}|\psi_C|^2 s + g_r n - \frac{i\gamma_X}{2}s
  - \frac{i\gamma_\text{in}}{2}\right)\psi_X + \frac{\Omega}{2}\psi_C \\
i\partial_t\psi_C &= \left(\omega_C\sqrt{1 - \nabla^2/k_z^2} - \omega_p + V
  - g_{12}|\psi_X|^2 s - \frac{i\gamma_C}{2}s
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
- $V$ is the potential, on both fields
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
from NLSE import NLSE, NLSE_1d, NLSE_3d, CNLSE, CNLSE_1d, GPE, DDGPE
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

### Units

A plain number is in the unit the solver's `UNITS` table gives the argument:
SI for the optical solvers, SI with rates in rad/s for `GPE`, and ps and µm,
with rates in rad/ps, for `DDGPE` (see [The `DDGPE` class](#the-ddgpe-class);
its `power` is never read and has no unit). With the `units` extra (`pip
install "NLSE[units]"`), every argument in `UNITS` also takes a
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

Hz is not refused. pint counts a radian as 1, so `5 * ureg.Hz` has the
dimension of rad/s and becomes 5 rad/s, not 10π rad/s: where `UNITS` says
rad/s or rad/ps, pass the angular frequency, `2 * np.pi * f`. Without the
extra nothing imports pint, and plain numbers work as before.

### Saving and Rebuilding

`simu.to_dict()` returns the constructor arguments as the solver now runs,
read back from its attributes (`Isat` from `I_sat`, `wvl` from `wl`), with
the attributes no argument sets (the second component's `n22`, `alpha2`,
`power2` and `I_sat2`, and `k2` once it was assigned; `DDGPE`'s `g2` and
`omega_pump`) and `k`, the wavenumber in force. `NLSE.from_dict(params)`
builds a solver that propagates identically, whose `k2` follows `k` exactly
when the original's did:

```python
params = simu.to_dict()
same = NLSE.from_dict(params)
```

The values are plain numbers in the units of `UNITS`, and arrays such as `V`
are the solver's own, not copies; the `window` is a tuple. The keys no
argument has are not in `UNITS`: each holds the attribute as the run reads
it, in the unit of the first component's attribute it mirrors (`n22` as
`n2`, `alpha2` as `alpha`, `power2` as `power`, `I_sat2` as `I_sat`, `k2` as
`k`), `g2` in that of `g` and `omega_pump` in rad/ps; `k` is in rad/m, and
in kg for `GPE`, where it holds `m`.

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
    splitting=Splitting.LIE,  # LIE O(dz), STRANG O(dz^2), YOSHIDA O(dz^4)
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
is never rescaled. `callback_args` is a list with one tuple per callback, the
pump's first. `examples/ddgpe.py` is a complete run.

The drive is split as Strang splits a step, $D(\Delta t/2)\,S(\Delta t)\,D(\Delta t/2)$:
half of each step's pump and probe is added before the step and half after,
each half sampled at its own midpoint, so a driven run is second order in
$\Delta t$ under `Splitting.STRANG` (`Splitting.LIE` stays first order). The
callbacks see the field after the second half, at a whole step.

With `DDGPE.laser_excitation` as the only callback and one-dimensional time
profiles, the pump and probe are sampled when each medium segment starts (a run
with no medium change has one), and the run adds the half kicks from those
samples, the two that meet between steps as one add: on MLX, in the native
step. Otherwise `out_field` calls the excitation itself on each half of every
step, with `simu._current_delta_z` the half step and `t` where that half ends,
and `DDGPE.add_noise` with a callback of your own runs after it. Either way
`DDGPE.laser_excitation`'s spatial profiles go to the device once per run and
are read-only until it ends, so a callback that writes to one raises; a drive
that changes in space during a run is a `laser_excitation` of your own, which
converts what it adds.

A run with the reservoir on (`simu.reservoir` set or a `gamma_in` not 0) steps
on the host path, not MLX's native Metal step or CUPY's fused-axis passes,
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

# Fourier space
simu.Kx      # x spatial frequencies
simu.Ky      # y spatial frequencies
simu.Kxx     # 2D meshgrid of frequencies (x)
simu.Kyy     # 2D meshgrid of frequencies (y)
```

A 1D solver holds its line alone: `X`, `delta_X` and `Kx`, with `NY` equal
to 1. It has no `Y`, `XX`, `YY`, `delta_Y`, `Ky`, `Kxx` or `Kyy`, as
meshgrids against a y axis would cost 24 bytes per point for every row.

### Potentials

`V` is set at construction or by assigning `simu.V` before a run, and from a
callback by `simu.set_medium(V)`; its signs and units are in
[Conventions](conventions.md#signs-and-units).
[How to add or change a potential](how-to/potential.md) has examples, a
complex one among them.

### `ChiTable`: a tabulated susceptibility

A model of the medium, a thermal vapour say, can hand the solver its total
susceptibility as a table against intensity instead of `n2`, `alpha` and
`Isat`. Each pixel then follows $dI/dz = -k\,\mathrm{Im}\,\chi(I)\,I$ and
$d\phi/dz = \tfrac{k}{2}\,\mathrm{Re}\,\chi(I)$, stepped by RK4 in $\ln I$
(exact for a constant $\chi$) on every backend.
[How to use a tabulated chi(I) medium](how-to/chi-table.md) runs one.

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

### `NonlocalChi`: a susceptibility from alkalichi

`NonlocalChi(medium, slab_length)` holds the medium, over each slab of
`slab_length`, at the $\chi(x, y)$ alkalichi's tier 2 solves for the intensity
at the slab's middle, and applies $V = \chi - \mathrm{Re}\,\chi(0)$ through
`simu.set_medium`. This is the lagged midpoint of alkalichi's
`reference.march`: second order in the slab the steps make, for
one solve a slab.
[How to drive a nonlocal chi with alkalichi](how-to/nonlocal-chi.md) runs
one.

- `NonlocalChi.out_field(simu, E_in, z, ...)` takes `simu.out_field`'s
  arguments after the solver and runs it. A slab ends at the first step end
  `slab_length` or more past its start, whatever the step; `math.inf` makes
  the run one slab. A step that does not divide `slab_length` makes the slab
  whole steps long: 0.3 mm steps make 1 mm slabs 1.2 mm.
- At a slab's start, a copy of the field is carried half the slab, cut at `L`
  or the run's end, under the previous slab's $\chi$, Strang at the step in
  force, and the slab's $\chi$ is solved from its intensity; the copy is then
  dropped, and callbacks see the run's steps alone. The first slab's previous
  $\chi$ is solved from the field the run starts from, scaled to
  `simu.power` unless `normalize=False`, in V/m ($I = c\epsilon_0 |E|^2 / 2$).
- The run's step is settled once, as `simu.out_field` settles it, under the
  first slab's previous $\chi$, then under its own: where that caps the step
  lower, the first middle is carried again at the lower step (one more solve
  each time), so that the run takes the step the middle was carried at. A
  later slab's $\chi$ does not lower the step: the run settles it once. At
  `z = 0` nothing is solved; a keyword `simu.out_field` does not take is
  refused before any solve.
- Halving `slab_length` and the step with it divides the error by about 4: 3.6
  to 3.7 from 1 mm to 0.5 mm on a saturable absorber, at steps of 0.5, 0.3
  and 0.45 of a slab, on runs whole slabs long (3.4 to 3.6 over 4 mm, the
  last slab cut by `L`). A $\chi$ frozen at each slab's start gives 2. The
  order is in the slab stepped over, whole steps past `slab_length`: at a
  step kept while `slab_length` halves, the ratio falls under 4 once the
  slab is a few steps long.
- A step a callback asks for, `adapt_delta_z`'s or another, comes in after
  the run's callbacks: asked for at a slab's last step, it moves the slab's
  end but not its middle, carried at the step before. Each change of step
  costs that slab its second order. `adapt_delta_z` asks for none here: it
  reads the phase rate n2 sets, and n2 is 0. A backward run (`delta_z < 0`)
  carries the copy backward as well.
- The solver is `NLSE`, a plane, with no medium of its own: no n2, alpha,
  Isat, nl_length, V or chi table (each is the whole medium), at the
  medium's wavelength.
- A two-beam medium (alkalichi's `two_beam_medium`) runs a `CNLSE` the same
  way, its fluid the first component at `wvl` (D2), its defect the second at
  `k2` (D1): each slab sets `V` from $\chi_{D2}$ and `V2` from
  $\chi_{D1}$, both solved from the two intensities, each less its
  $\mathrm{Re}\,\chi(0)$. The second component has no medium of its own
  either (n22, n12, alpha2 zero, I_sat2 infinite), and the medium is on the
  solver's own grid: `chi_maps` has no finer readout. Each slab's solve is
  alkalichi's Metal or CUDA one where built, else the CPU's; the intensities
  and both $\chi$ cross the host once a slab, on every backend.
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
  refused before any solve. f = 2 is safe on vortex planes, f = 4 about a
  per cent off at the cores, f = 8 for smooth beams only; keep f = 1 while
  the beam is lit at the window's edge
  ([how to pick f](how-to/nonlocal-chi.md#solve-chi-on-a-coarser-grid)).
- Outside the cell, where the window passes the wall, $\chi = 0$: no vapour,
  at the solver's pixels on a coarse medium too.
  Past `L`, and when the run ends, however it ends, the potential is cleared.
- `chi_map` runs synchronously inside the run's callback, while the
  propagation waits: the two must not overlap, so it takes the cores the
  solver leaves idle and needs no thread setting.
- A slab costs one solve and half a slab of steps on the copy, and the run
  one solve more, the first slab's previous $\chi$. The solve dominates,
  about 0.08 s at 128² on 100 µm pixels, 0.38 s on 50 µm (M3 Max,
  alkalichi 5b46354's CPU solve, its default 23 Doppler classes, from
  zero; on an Apple GPU the solve runs on Metal, 3.5 to 4.8 times faster on
  boxes of 576² and more, on an NVIDIA GPU on CUDA): the box `plane_grid` builds holds the whole cell, so the pixel size,
  not the window, sets its size (288² and 576² here).
  `chi_map` raises `RuntimeError` when a slab's solve does not converge.

### Non-locality

`nl_length` models a diffusive non-locality: the interaction reads the
intensity smoothed by `1 / (1 + nl_length**2 * K**2)` in Fourier space, the
transform of the diffusion equation's Green function. The product is taken on
the periodic grid, so the length is not rounded to whole cells and the two
axes keep their own spacing. Every backend runs it. In 3D only the transverse
wavenumbers enter: the index diffuses across the beam, not along the pulse.

### Step Size

`delta_z` is an argument to `out_field`: left out, the solver chooses the
step, and either way caps it to the method's limit. The rule, the limits and
how to pass a step are in [Step Size](numerical_methods.md#step-size).

## Coupled Solvers (CNLSE, CNLSE_1d, DDGPE)

Coupled solvers propagate two field components simultaneously. The input field has an extra leading dimension:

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

`n12` is the cross index of both equations until `simu.n21` is set. Then
component 1 gains the phase rate `k n12 I2` and component 2 `k2 n21 I1`. Near
resonance the two can differ, even in sign (two beams on two different atomic
lines).

`omega=None`, the default, leaves the Rabi coupling out.

## Broadcasting (Parallel Simulations)

A batch of fields, or of parameters, runs as one simulation: see
[How to scan a parameter with broadcasting](how-to/broadcasting.md).

## Plotting

`simu.plot_field(A, z)`, on every solver, draws the field `A` at distance `z`
(a time for `GPE` and `DDGPE`). For `NLSE` that is three panels: the
density, the phase, and the magnitude of the Fourier transform; the coupled,
1D and 3D solvers draw their own components and axes.
`out_field(..., plot=True)` calls it on the output.
