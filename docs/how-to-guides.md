# How-to guides

One task each, from the first run to an upgrade.

- [Install](installation.md): NLSE built from a clone, the extras for each
  backend, and the fixes for a CUDA install that fails.
- [Run a first simulation](how-to/first-simulation.md): a Gaussian beam
  propagated through 1 cm of a Kerr medium, and the field read back.
- [Choose a backend](how-to/choose-a-backend.md): the default kept, a backend
  chosen per solver, switched on an existing solver or forced for a process.
- [Tune the CPU step](how-to/tune-the-cpu-step.md): the blocked CPU step
  measured ahead of time, measured again or never, and the thread pool sized.
- [Scan a parameter](how-to/broadcasting.md): one batched run over several
  fields or parameter values, and what a batch costs.
- [Pass quantities with units](how-to/units.md): constructor arguments given
  as pint quantities rather than plain numbers in the solver's units.
- [Add a potential](how-to/potential.md): a potential set before a run,
  changed during it, or made complex for gain or loss.
- [Propagate two coupled fields](how-to/coupled-fields.md): a two-component
  run with `CNLSE`, `CNLSE_1d` or `DDGPE`, and the second component's
  parameters.
- [Propagate a round beam on its radius](how-to/radial-solver.md): a
  cylindrically symmetric beam on `NLSE_radial`'s nodes, against the plane.
- [Use a chi(I) table](how-to/chi-table.md): a medium given as a table of its
  susceptibility against intensity, in place of `n2`, `alpha` and `Isat`.
- [Drive a nonlocal chi](how-to/nonlocal-chi.md): alkalichi's susceptibility,
  which depends on the whole intensity map, applied slab by slab with
  `NonlocalChi`.
- [Write a callback](how-to/write-a-callback.md): your own function run after
  every step, kept cheap enough not to slow the run.
- [Find vortices](how-to/find-vortices.md): the vortices of one field, of
  every plane during a run, and of batches and coupled fields.
- [Choose precision](how-to/precision.md): single or double precision, set by
  the field's dtype.
- [Reproduce a noisy run](how-to/reproducible-noise.md): a `DDGPE` run with
  noise, seeded so that it repeats.
- [Check the step size](how-to/step-size.md): a result checked by halving the
  step, a step that follows the field, and when a finer step makes it worse.
- [Migrate from ddGPE](how-to/migrate_from_ddgpe.ipynb): a script for LKB's
  ddGPE rewritten for `DDGPE`.
- [Upgrade](migration.md): a script taken from one NLSE release to the next.

```{toctree}
:hidden:
:maxdepth: 1

Install </installation>
Run a first simulation </how-to/first-simulation>
Choose a backend </how-to/choose-a-backend>
Tune the CPU step </how-to/tune-the-cpu-step>
Scan a parameter </how-to/broadcasting>
Pass quantities with units </how-to/units>
Add a potential </how-to/potential>
Propagate two coupled fields </how-to/coupled-fields>
Propagate a round beam on its radius </how-to/radial-solver>
Use a chi(I) table </how-to/chi-table>
Drive a nonlocal chi </how-to/nonlocal-chi>
Write a callback </how-to/write-a-callback>
Find vortices </how-to/find-vortices>
Choose precision </how-to/precision>
Reproduce a noisy run </how-to/reproducible-noise>
Check the step size </how-to/step-size>
Migrate from ddGPE </how-to/migrate_from_ddgpe>
Upgrade </migration>
```
