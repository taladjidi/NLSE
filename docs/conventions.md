# Conventions

The unit and sign of each parameter as the solvers take it, and the terms
these pages use. The equations themselves, and where they come from, are on
[Physics Background](physics_problem.md).

## Units

The optical solvers, `NLSE`, `NLSE_1d`, `NLSE_radial`, `NLSE_3d`, `CNLSE` and
`CNLSE_1d`,
take SI units. `GPE` and `DDGPE` do not: see [below](#gpe-and-ddgpe).

## Signs and units

For the optical solvers, the symbols of the
[equation](physics_problem.md):

| Parameter | Symbol | Unit | Sign |
|---|---|---|---|
| field `E` | $E$ | V/m, with intensity $I = c\epsilon_0\lvert E\rvert^2/2$ in W/m² | |
| `power` | | W; W/m in `NLSE_1d` and `CNLSE_1d`; W in `NLSE_radial`, the whole beam's | |
| `energy` (`NLSE_3d`) | | J | |
| `wvl` | $\lambda$, with $k_0 = 2\pi/\lambda$ | m | |
| `n2` | $n_2$ | m²/W | $n_2 > 0$ is self-focusing |
| `alpha` | $\alpha$ | 1/m, intensity loss: $I = I_0e^{-\alpha z}$ below saturation | $\alpha > 0$ removes power |
| `V` | $\delta n$ | dimensionless, twice the index change: $V = 2\Delta n$, which adds the phase $k_0\Delta n\,z$ | $\mathrm{Re}\,V > 0$ raises the index; $\mathrm{Im}\,V > 0$ removes power, as $\lvert E\rvert^2 \propto e^{-k_0\,\mathrm{Im}\,V z}$; $< 0$ adds it |
| `Isat` | $I_\text{sat}$ | W/m², saturates the interaction and the loss | positive; `np.inf` (the default) for none |
| `nl_length` | $\ell$ | m, the length of the [non-local kernel](physics_problem.md#non-local-interactions) | 0 (the default) for a local response |
| `D0` (`NLSE_3d`) | $D_0$ | s²/m | |
| `vg` (`NLSE_3d`) | $v_g$, the group velocity, kept as `simu.vg`: no term of the equation reads it | m/s | |
| `n12` (`CNLSE`, `CNLSE_1d`) | the cross nonlinear index | m²/W | |
| `omega` (`CNLSE`, `CNLSE_1d`) | $\Omega$, the Rabi coupling per unit length | rad/m | `None` (the default) for none |
| `n22`, `alpha2`, `I_sat2`, `V2` (`CNLSE`, `CNLSE_1d`) | the second component's $n_2^{22}$, $\alpha_2$, $I_\text{sat2}$, $\delta n_2$ | as `n2`, `alpha`, `Isat`, `V` | attributes: the first three start at the first component's values, and `V2` follows `V` while it is `None` |
| `n21` (`CNLSE`, `CNLSE_1d`) | the cross index of the second equation | m²/W | an attribute, equal to `n12` until it is set |
| `k2` (`CNLSE`, `CNLSE_1d`) | $k_2$, the second component's wavenumber | rad/m | an attribute, equal to $k_0$ until it is set |
| `chi` (`NLSE`, `NLSE_1d`, `NLSE_radial`) | $\chi(I)$, a [`ChiTable`](solvers_overview.md#chitable-a-tabulated-susceptibility) | dimensionless, against $I$ in W/m² | $\mathrm{Im}\,\chi > 0$ removes power |
| `window`, `L`, `delta_z` | | m; the last entry of `NLSE_3d`'s `window` is in s; `NLSE_radial`'s `window` is its disc's diameter | |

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

The medium's terms, `n2`, `alpha` and `Isat` (and the coupled solvers' and
`DDGPE`'s own), broadcast against the grid too, on every backend, as numpy
lines shapes up from the right: `(5, 1, 1)` against one field gives five
members, `(NY, NX)` is a medium that varies over the grid, and `(NX,)` is a
profile along x, the same as its `(NY, NX)` grid. A shape that lines up with
neither the batch nor the grid raises `ValueError`.

## `GPE` and `DDGPE`

The exceptions. `GPE` integrates in time, in s, on a grid in m; `DDGPE` in
ps, on a grid in µm. Both take $V$ with the opposite sign to `NLSE`, so there
a positive imaginary part is gain.

| Parameter | `GPE` | `DDGPE` |
|---|---|---|
| `gamma` | 1/s, the atom loss rate | 1/ps, the exciton loss |
| `N` | atoms, the total number | |
| `power` | | not read, no unit |
| `window` | m | µm |
| `g` | rad·m²/s, the interaction energy over ħ; $g > 0$ is repulsive | rad·µm²/ps |
| `g12` | | rad·µm²/ps, between the components |
| `g2` | | rad·µm²/ps, the cavity field's own interaction, an attribute (0 by default); it has `g12`'s sign, so $g_2 > 0$ is attractive |
| `gamma_in` | | 1/ps, the conversion into the reservoir |
| `gamma_r` | | 1/ps, the reservoir decay |
| `g_r` | | rad·µm²/ps, the exciton shift per reservoir density |
| `V` | rad/s, the potential energy over ħ | rad/ps |
| `m` | kg, the mass of one atom | |
| `sat`, `Isat` | `sat`: 1/m², the saturation density | `Isat`: 1/µm² |
| `nl_length` | m | µm |
| `omega` | | rad/ps, the Rabi coupling |
| `T` | | ps, the duration of the run |
| `omega_exc`, `omega_cav` | | rad/ps, the exciton and cavity frequencies |
| `detuning` | | rad/ps, from the lower polariton |
| `k_z` | | 1/µm, the longitudinal wavevector |

`GPE`'s `gamma`, `N`, `m` and `g` are the base class's `alpha`, `power`, `k`
and `n2` under its own names: `simu.gamma` and `simu.alpha` read one value.
Its `sat` is held as `I_sat` $= c\epsilon_0\,\mathrm{sat}/2$. `DDGPE` holds
`gamma`, `gamma2`, `g12` and `T` as `alpha`, `alpha2`, `n12` and `L`, and `g`
as `n2` $= -g$.

Their equations are on
[Physics Background](physics_problem.md#gross-pitaevskii-equation-gpe) and,
for `DDGPE`, in [Solvers Overview](solvers_overview.md#the-ddgpe-class).
