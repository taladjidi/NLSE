# Numerical Methods

NLSE implements two numerical methods for solving the propagation equation: the Split-Step Fourier method and the explicit Runge-Kutta 4 (RK4) method.

## Split-Step Fourier Method

The default method. It exploits the fact that the propagation equation has a linear part (diffraction/dispersion) and a nonlinear part (Kerr effect, potential, losses) that can be applied separately in Fourier and real space.

### Algorithm

Each propagation step of size $\delta z$:

1. **Fourier transform** the field $E$
2. **Apply the linear propagator** (multiplication by $e^{-i \frac{K_x^2 + K_y^2}{2k_0} \delta z}$ in Fourier space)
3. **Inverse Fourier transform**
4. **Apply nonlinear terms** in real space (potential $V$, Kerr effect $n_2|E|^2$, losses $\alpha$, saturation $I_\text{sat}$)

### From the equation to the split step

Take a general NLSE-type equation:

$$
i\frac{\partial\psi}{\partial z} = -\frac{1}{2k_0}\nabla^2\psi + V\psi + g|\psi|^2\psi
$$

#### Split-step

Written as a first-order equation in $z$,

$$
\frac{\mathrm{d}\psi}{\psi} = \left(\frac{i}{2k_0}\nabla^2 -iV -i g|\psi|^2\right)\mathrm{d}z,
$$

and integrated over a small step $\delta z$, holding $|\psi|^2$ fixed over it:

$$
\psi(z+\delta z) = e^{\left(\frac{i}{2k_0}\nabla^2 -iV -i g|\psi|^2\right)\delta z}\psi(z)
= e^{(L+N)\delta z}\psi(z),
$$

with $L = \frac{i}{2k_0}\nabla^2$ and $N = -iV - ig|\psi|^2$.

The exponential of a sum is not the product of the exponentials: on the
discrete grid $r_{ij} = (x_i, y_j)$, $L$ and $N$ are matrices that do not
commute. By the Baker-Campbell-Hausdorff formula,
$e^{(L+N)\delta z} = e^{L\delta z}e^{N\delta z}$ only up to a term in
$\delta z^2 [L, N]$, so the product is right to leading order in $\delta z$.
Applying the two factors one after the other is the split step.

#### Spectral

$e^{N\delta z}$ is a multiplication at each grid point. $e^{L\delta z}$ is one
in Fourier space, where $\nabla \to i\mathbf{k}$:

$$
e^{\frac{i}{2k_0}\nabla^2\delta z} = \mathcal{F}^{-1}\,e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z}\,\mathcal{F}
$$

Together:

$$
\psi(z+\delta z) = e^{\left(-iV-ig|\psi|^2\right)\delta z}\,
\mathcal{F}^{-1}\left(e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z}\,\mathcal{F}\left(\psi(z)\right)\right)
$$

This is the **split-step spectral method**: each step makes an
$O(\delta z^2)$ error, so a run of $L/\delta z$ steps ends $O(\delta z)$ off.
Applying half the nonlinear step before the linear one and half after makes
the splitting symmetric: $O(\delta z^3)$ per step, $O(\delta z^2)$ over a run.

In `complex64` every backend takes the same linear step as
$\psi + \mathcal{F}^{-1}\left((e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z} - 1)\,\mathcal{F}(\psi)\right)$:
the transforms then round only the change, not the whole field: 50 to 450
times less phase error over $10^4$ steps (CHANGELOG.md has each backend's).
The propagator it builds, `simu.propagator` and what `split_step` takes, is then
$e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z} - 1$, computed in `complex128` with
`expm1` and rounded once: a propagator assigned or passed by hand there has to
be that difference too, or the field comes out about doubled.

#### Cost

A step is 2 FFTs and 2 elementwise multiplications, 3 for the symmetric
splitting. An FFT costs $O(N\log N)$ for $N$ grid points. A multiplication
is $O(N)$, one pass over the field, so its cost is the memory it moves, and a
`complex128` field moves twice the bytes of a `complex64` one.

### Choosing a splitting

`out_field` alternates the linear step, applied in Fourier space, with the
real-space terms (potential, losses and interactions). Its `splitting` argument
picks how the two are composed:

| `splitting` | error | transform pairs |
|---|---|---|
| `Splitting.LIE` (default) | $\mathcal{O}(\delta z)$ | 1 |
| `Splitting.STRANG` | $\mathcal{O}(\delta z^2)$ | 1 |
| `Splitting.YOSHIDA` | $\mathcal{O}(\delta z^4)$ | 3 |

With $L$ and $N$ as above, one step of length $\delta z$ applies, from right
to left:

$$
\begin{aligned}
\text{Lie:}\quad & e^{N\delta z}\,e^{L\delta z} \\
\text{Strang:}\quad & S(\delta z) = e^{N\delta z/2}\,e^{L\delta z}\,e^{N\delta z/2} \\
\text{Yoshida:}\quad & S(w_1\delta z)\,S(w_0\delta z)\,S(w_1\delta z)
\end{aligned}
$$

with $w_1 = 1/(2 - 2^{1/3}) \approx 1.351$ and $w_0 = 1 - 2w_1 \approx -1.702$
([Yoshida 1990](https://doi.org/10.1016/0375-9601(90)90092-3)). Where
consecutive Strang steps merge their touching halves, $n$ steps are

$$
S(\delta z)^n = e^{N\delta z/2}\,\left(e^{L\delta z}\,e^{N\delta z}\right)^{n-1}
e^{L\delta z}\,e^{N\delta z/2}
$$

one real-space pass more than Lie takes over the whole run.

**Lie or Strang suit a `complex64` field, Yoshida a `complex128` one**, and
the solver warns when the splitting does not suit the field's precision. The
splitting is not the floating-point width, which follows the dtype of the
field: the two are chosen separately
([How to choose precision](how-to/precision.md)). In `complex128`, on a
self-focusing beam at $256^2$, `Splitting.YOSHIDA` reached 1.08e-09 in 31 ms
where `Splitting.STRANG` needed 1202 ms for the same accuracy
([measurements](optimization-log.md)).

Lie applies the nonlinear operator once per step. Strang puts a half
nonlinear step either side of the linear one, for the same transform pair;
consecutive steps also merge their touching half steps into one real-space
pass, except with a callback, a non-local interaction, a complex potential, or
in the coupled solvers (`CNLSE`, `CNLSE_1d`, `DDGPE`). Yoshida composes three
Strang sub-steps, the middle one backwards. It is only worth it with a
`complex128` field: in `complex64`, round-off accumulating over steps sets the
error long before the splitting does. It is valid with loss, and fourth order
there, but its backward sub-step *amplifies* a lossy field on the way through:
the answer is right, the intermediate field is not physical and can overflow
if the loss per step is large, and the solver warns.

### Loss and the order of a splitting

A splitting composes exponentials of the two parts of the equation, and its
order is only what its real-space step deserves. That step applies

$$\exp\left[\left(-\frac{\alpha}{2} s - i g |\psi|^2 s\right)\delta z\right], \qquad
s = \frac{1}{1 + |\psi|^2/I_\text{sat}}$$

with $g$ the interaction of the [equation above](#from-the-equation-to-the-split-step)
(for `NLSE`, $g = -\tfrac{k_0}{2} n_2 c\epsilon_0$; the kernels carry $-g$),
$\alpha$ the intensity loss of the constructor, in 1/m, and $I_\text{sat}$
the saturation intensity, in the units of $|\psi|^2$. Reading $|\psi|^2$ once, on entry, is the exact
solution only while the step leaves $|\psi|^2$ alone. Loss does not: the
amplitude decays inside the step while the interaction turns the phase.
Frozen like that, the step is first order over a run, and so is every
splitting built on it.

So the solver solves that step, from two exact facts. With
$y = |\psi|^2$, the phase over a step is
$\frac{g}{\alpha}\left(y_\text{out} - y_\text{in}\right)$ whatever the
saturation does in between, and $y_\text{out}$ follows from
$\ln y + y/I_\text{sat}$ falling by $\alpha\,\delta z$. Each splitting keeps
its order with loss. The coupled solvers and a complex potential still freeze
the step (see [Physical validation](physical_validation.md#what-this-does-not-cover)).

A step may take out only a few percent of the intensity: $2\alpha\,\delta z$
stays under `LOSS_PER_STEP_LIMIT` = 0.05. A coarser step is lowered, like
every other step limit here: with a warning if you passed it.

## RK4 Method

An explicit 4th-order Runge-Kutta method that integrates the full equation (linear + nonlinear) together. Selected with `method=Method.RK4`; with `simu`, `E_in` and `L` from
[How to run a first 2D simulation](how-to/first-simulation.md):

```python
from NLSE import Method

E_out = simu.out_field(E_in, L, method=Method.RK4)
```

RK4 is the one method here that is not a splitting, which makes it the
independent check on one. Each step costs 4 transform pairs, against 1 for Lie
and Strang and 3 for Yoshida, and its step is bounded by the stability limit
below, dispersion included.

## Step Size

$\delta z$ is an argument to `out_field`, not a property of the solver: the same
medium can be propagated at different steps, and a step chosen for one run does
not silently carry into the next.

### Automatic computation

Left to itself, the solver chooses a step that imprints a fixed phase per step,
against the energy the field actually carries in each term:

$$
\delta z = \frac{\phi}{\sum_\text{terms} \langle\psi|\hat{O}|\psi\rangle / \langle\psi|\psi\rangle}
$$

The two methods aim at different phases:

- `DEFAULT_PHASE_PER_STEP` = 0.1 rad, for split-step.
- `RK4_PHASE_PER_STEP` = 0.02 rad, for RK4, whose truncation error is still
  falling steeply where split-step's has flattened.

Those expectation values are the same quantities the stability and accuracy
limits below are built from, rather than an arbitrary fraction of a length
scale. Split-step applies the linear part exactly in Fourier space, so only
the real-space terms enter its default, while RK4 approximates the whole
right-hand side and takes all of them. The split-step limit does count
dispersion, so a default can come out above it, and is then lowered like any
other step. A default run takes at least `DEFAULT_MIN_STEPS` = 10 steps.

These are defaults, not guarantees. They are written against the phase the
potential and the interaction imprint, on the reasoning that split-step applies
the linear part exactly — but the splitting error goes as the commutator of the
linear and nonlinear parts, and a field carrying strong spatial frequencies of
its own has a large one at a phase per step that looks modest. A turbulent or
sharply structured field can be badly under-resolved at the default; check it
against a finer step, or drive the step from a measured error with
[`adapt_delta_z_to_error`](callbacks.md).

Weighting by the field matters. A tall potential in a corner the beam never
reaches, or a high-$K$ corner with no spectral weight, would otherwise set the
step for a run it has no effect on.

### Manual override

Pass the step you want; with `simu` and `E_in` from
[How to run a first 2D simulation](how-to/first-simulation.md):

```python
E = simu.out_field(E_in, 1e-3, delta_z=1e-5)  # in m (in s for GPE, ps for DDGPE)
```

### Automatic step limit enforcement

Every step is checked against the method's limit, whether you passed it or
the solver chose it. Inside the limit it is used as given. Past it, it is
lowered to `CAPPED_STEP_FRACTION` = 0.9 of the limit. A step you passed is
lowered with a warning naming which limit bound; the default is lowered
silently, since nobody chose it. On a fine grid the dispersion limit sits
below the split-step default: the run of
[How to run a first 2D simulation](how-to/first-simulation.md), at $2048^2$, is
lowered that way.

**Split-step limit**: the smallest of four steps.

- The step at which the potential and the interaction, weighted by the field,
  imprint $\pi$ of phase. The potential counts by its magnitude: one of both
  signs whose mean over the beam vanishes still turns the phase where the
  beam is.
- The step at which the shortest wave on the grid turns by
  `SPLIT_STEP_DISPERSION_PHASE_LIMIT` = 1 rad. On a vortex dipole the
  density stops converging between 1.3 and 1.6 rad (4.1.0 in the
  [changelog](changelog.md)).
- The loss ceiling above.
- With a $\chi(I)$ table, the step over which $\chi$'s drift, as the
  absorption lowers the intensity, turns the phase by
  `CHI_CHANGE_PER_STEP` = 0.1 rad. The table's kernel is exact for a
  constant $\chi$, so the absorption alone sets no limit.

**RK4 stability limit**: $\lambda\,\delta z$ stays within
`RK4_STABILITY_RADIUS` = 2.83, the reach of RK4's stability region along the
imaginary axis, for $\lambda$ the sum of every rate RK4 integrates. Dispersion
and the potential count at their largest on the grid, because past the radius
RK4 amplifies whatever a mode holds and round-off puts something in every
mode. The interaction counts at its peak as well, and against
`RK4_CUBIC_RADIUS` = 1.5 rather than the linear radius: on the cubic term
alone, $\psi' = -i|\psi|^2\psi$, RK4 diverges from a phase of 1.547 rad per
step. The loss counts weighted by the field.

A batch steps together, at the smallest of its members' limits, each summed
from that member's own rates: it steps as its stiffest member would alone. A
member batched with a stiffer one takes that member's steps, and differs from
its run alone by RK4's error at the two steps. Below every member's limit the
two agree to round-off.

## Propagator Caching

The linear propagator matrix $e^{-i \frac{K_x^2 + K_y^2}{2k_0} \delta z}$ is cached by `(grid_size, delta_z, k, precision)`, so calling `out_field` again with the same step reuses it.

Every step size gets its own entry, up to `PROPAGATOR_CACHE_SIZE` = 8, and the
operators, nonlocal responses and step-size grids they are built from up to
`DISPERSION_CACHE_SIZE` = 16, the least recently used dropped first. When an adaptive callback changes the step, the
propagator is rebuilt to match before the next step, and a step still in the
cache costs nothing.

## Propagation distance

The loop takes whole steps of $\delta z$ and then covers whatever is left at
its own size, so a run lands on $z$ rather than up to a step past it. This is
not a rounding detail: the error an overshoot leaves is the phase the medium
imprints over the excess, and a step derived from the physics is an arbitrary
real number that rarely divides $z$.
