# Conventions

The equations as the solvers integrate them, and the unit and sign of each
parameter.

## The equation `NLSE` solves

In NLSE, we solve in the formalism of the propagation of a pulse of light in a nonlinear medium.
Within the [paraxial approximation](https://en.wikipedia.org/wiki/Paraxial_approximation), the propagation equation for the field $E$ in V/m is:

$$
i\partial_{z}E = -\frac{1}{2k_0}\nabla_{\perp}^2 E +
\frac{D_0}{2}\partial^2_t E
-\frac{k_0}{2}\delta n(r) E - \frac{k_0}{2}n_2 c\epsilon_0 s|E|^2E
- \frac{i\alpha}{2}sE,
\qquad s = \frac{1}{1 + I/I_\text{sat}},\quad I = \frac{c\epsilon_0}{2}|E|^2
$$

The constants are:

- $k_0$: electric field [wavenumber](https://en.wikipedia.org/wiki/Wavenumber) in $m^{-1}$
- $D_0$: [group velocity dispersion](https://en.wikipedia.org/wiki/Group-velocity_dispersion) (GVD) in $s^2/m$
- $\delta n(\mathbf{r})$: the potential `V`, dimensionless: twice the local change of the linear index of refraction, so a uniform index change $\Delta n$ is $\delta n = 2\Delta n$ and adds the phase $k_0\Delta n\,z$; an imaginary part absorbs, as $|E|^2 \propto e^{-k_0\,\mathrm{Im}\,\delta n\,z}$
- $n_2$: [nonlinear index of refraction](https://en.wikipedia.org/wiki/Kerr_effect) in $m^2/W$; $n_2 > 0$ is self-focusing
- $\alpha$: intensity loss in $m^{-1}$, so that $I = I_0e^{-\alpha z}$ when $I \ll I_\text{sat}$
- $I_\text{sat}$: saturation intensity in $W/m^2$, which saturates the interaction and the loss
- $c, \epsilon_0$: speed of light and electric permittivity of vacuum

The `NLSE` class solves the 2D transverse equation ($\nabla_\perp^2 = \partial_x^2 + \partial_y^2$), while `NLSE_1d` solves the 1D version and `NLSE_3d` includes the GVD term $D_0$.

In `NLSE_1d` and `CNLSE_1d` the beam is uniform along $y$, so `power` is a power per unit length, $\int I\,\mathrm{d}x$ in $W/m$: a Gaussian of waist $w$ peaks at $\sqrt{2/\pi}\,P/w$, whatever `NX`.

All NLSE solvers use **SI units** throughout.

## Signs and units

For `NLSE`, `NLSE_1d`, `NLSE_3d`, `CNLSE` and `CNLSE_1d`, in SI units:

| Parameter | Unit | Sign |
|---|---|---|
| field `E` | V/m, with $I = c\epsilon_0\lvert E\rvert^2/2$ | |
| `power` | W; W/m in `NLSE_1d` and `CNLSE_1d` | |
| `n2` | m²/W | $n_2 > 0$ is self-focusing |
| `alpha` | 1/m, intensity loss: $I = I_0e^{-\alpha z}$ below saturation | $\alpha > 0$ removes power |
| `V` | dimensionless, twice the index change: $V = 2\Delta n$ | $\mathrm{Re}\,V > 0$ raises the index; $\mathrm{Im}\,V > 0$ removes power, $< 0$ adds it |
| `Isat` | W/m², saturates the interaction and the loss | positive; `np.inf` (the default) for none |

## `GPE` and `DDGPE`

The exceptions. `GPE` integrates in time, in s: `V` and `g` are energies
divided by ħ, in rad/s and rad/s·m². `DDGPE` takes ps and µm. Both take $V$
with the opposite sign to `NLSE`, so there a positive imaginary part is gain.
Their equations are on [Physics Background](physics_problem.md#gross-pitaevskii-equation-gpe)
and, for `DDGPE`, in [Solvers Overview](solvers_overview.md#the-ddgpe-class).
