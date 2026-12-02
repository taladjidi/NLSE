# Conventions

The unit and sign of each parameter as the solvers take it, and the terms
these pages use. The equations themselves, and where they come from, are on
[Physics Background](physics_problem.md).

## Units

The optical solvers, `NLSE`, `NLSE_1d`, `NLSE_3d`, `CNLSE` and `CNLSE_1d`,
take SI units. `GPE` and `DDGPE` do not: see [below](#gpe-and-ddgpe).

## Signs and units

For the optical solvers, the symbols of the
[equation](physics_problem.md):

| Parameter | Symbol | Unit | Sign |
|---|---|---|---|
| field `E` | $E$ | V/m, with intensity $I = c\epsilon_0\lvert E\rvert^2/2$ in W/m² | |
| `power` | | W; W/m in `NLSE_1d` and `CNLSE_1d` | |
| `energy` (`NLSE_3d`) | | J | |
| `wvl` | $\lambda$, with $k_0 = 2\pi/\lambda$ | m | |
| `n2` | $n_2$ | m²/W | $n_2 > 0$ is self-focusing |
| `alpha` | $\alpha$ | 1/m, intensity loss: $I = I_0e^{-\alpha z}$ below saturation | $\alpha > 0$ removes power |
| `V` | $\delta n$ | dimensionless, twice the index change: $V = 2\Delta n$, which adds the phase $k_0\Delta n\,z$ | $\mathrm{Re}\,V > 0$ raises the index; $\mathrm{Im}\,V > 0$ removes power, as $\lvert E\rvert^2 \propto e^{-k_0\,\mathrm{Im}\,V z}$; $< 0$ adds it |
| `Isat` | $I_\text{sat}$ | W/m², saturates the interaction and the loss | positive; `np.inf` (the default) for none |
| `nl_length` | $\ell$ | m, the length of the [non-local kernel](physics_problem.md#non-local-interactions) | 0 (the default) for a local response |
| `D0` (`NLSE_3d`) | $D_0$ | s²/m | |
| `window`, `L`, `delta_z` | | m; the last entry of `NLSE_3d`'s `window` is in s | |

In `NLSE_1d` and `CNLSE_1d` the beam is uniform along $y$, so `power` is a
power per unit length, $\int I\,\mathrm{d}x$ in W/m: a Gaussian of waist $w$
peaks at $\sqrt{2/\pi}\,P/w$, whatever `NX`.

## Batches and broadcasting

A **batch** is a set of fields run together: the field takes leading axes
before the grid's, and each index along them, a **member** of the batch, is
propagated on its own. **Broadcasting** is numpy's rule that gives each
member its parameters: a parameter of shape `(5, 1, 1)` against a field of
shape `(5, NY, NX)` holds one value per member. A batch is the broadcast of
the field's shape with every parameter's;
[How to scan a parameter](how-to/broadcasting.md) shows one.

## `GPE` and `DDGPE`

The exceptions. `GPE` integrates in time, in s: `V` and `g` are energies
divided by ħ, in rad/s and rad/s·m², and `gamma` is in 1/s. `DDGPE` takes ps
and µm. Both take $V$ with the opposite sign to `NLSE`, so there a positive
imaginary part is gain. Their equations are on
[Physics Background](physics_problem.md#gross-pitaevskii-equation-gpe) and,
for `DDGPE`, in [Solvers Overview](solvers_overview.md#the-ddgpe-class).
