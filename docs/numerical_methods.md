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

In `complex64` the linear factor is applied as an increment instead, the
same step in exact arithmetic
([The linear step as an increment](#the-linear-step-as-an-increment)).

#### Cost

A step is 2 FFTs and 2 elementwise multiplications, 3 for the symmetric
splitting. An FFT costs $O(N\log N)$ for $N$ grid points. A multiplication
is $O(N)$, one pass over the field, so its cost is the memory it moves, and a
`complex128` field moves twice the bytes of a `complex64` one. The `complex64`
increment adds a field-sized buffer and, where no other pass adds it to the
field, one pass more.

### The linear step as an increment

In `complex64` every backend takes the linear step as

$$
\psi + \mathcal{F}^{-1}\left(
\left(e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z} - 1\right)\mathcal{F}(\psi)
\right)
$$

rather than $\mathcal{F}^{-1}\left(e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z}\,
\mathcal{F}(\psi)\right)$. The two are equal in exact arithmetic, so the
order of every splitting and the step limits below are unchanged. In single
precision they are not: the transform pair rounds what it carries at each of
its passes, and as a product it carries the whole field, every step, whatever
the step. As an increment it carries the change, which is small on the modes
the field fills, and the field itself is rounded once a step, where the change
is added. On a plane wave over $10^4$ steps that is 50 to 450 times less phase
error, by backend (the table is in the [changelog](changelog.md)).

The factor $e^{-i\frac{\mathbf{k}^2}{2k_0}\delta z} - 1$ is built from factors
per axis, computed on the host in `complex128` with `expm1`. The backend
multiplies them out over the grid, within 5 `float32` eps of the two terms. The
CPU, CUDA and the OpenCL devices with double precision multiply in double and
round once; MLX and the other OpenCL devices (Apple's) multiply in `float32`.
Computed at the field's width, $e^{x} - 1$ would keep only the rounding of the 1 near
$\mathbf{k} = 0$. So `simu.propagator`, and what `split_step` takes, hold
$P - 1$ in `complex64`, not $P$: a propagator assigned or passed by hand there
has to be that difference too, built the same way, or the field comes out
about doubled. Where the blocked and fused passes take the factor as one term
per axis, $P - 1$ is split into small terms the same way, and a factor past
$2^{23}$ (`INCREMENT_FACTOR_BOUND`) makes the step take the whole grid instead.

`complex128` keeps the product, unchanged bit for bit. What the increment costs
and saves on each backend is in the optimization log, under
[The complex64 linear step adds its change](optimization-log.md#the-complex64-linear-step-adds-its-change-2026-12-03)
and the entries for OpenCL, MLX and CUDA.

### Choosing a splitting

`out_field` alternates the linear step, applied in Fourier space, with the
real-space terms (potential, losses and interactions). Its `splitting` argument
picks how the two are composed:

| `splitting` | error | transform pairs |
|---|---|---|
| `Splitting.LIE` | $\mathcal{O}(\delta z)$ | 1 |
| `Splitting.STRANG` (default) | $\mathcal{O}(\delta z^2)$ | 1 |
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

one real-space pass more than Lie takes over the whole run. The halves stay
apart in a run with a callback, a Rabi coupling or a complex potential, in
`DDGPE`, and in a non-local run whose loss saturates or varies over the grid:
each step then applies the real-space terms twice. Where `nl_length` is above
0, each application also smooths the intensity, which takes a transform pair:
3 pairs a step then, where Lie takes 2.

**Lie or Strang suit a `complex64` field, Yoshida a `complex128` one**, and
the solver warns when the splitting does not suit the field's precision. The
splitting is not the floating-point width, which follows the dtype of the
field: the two are chosen separately
([How to choose precision](how-to/precision.md)). In `complex128`, on the
self-focusing beam of `benchmarks/work_precision.py` at $256^2$, Yoshida
reached Strang's accuracy at its finest step, about $10^{-9}$, in a thirtieth
of the time (CPU backend, M3 Max, at 3f8a5db8, 2026-12-08;
[measurements](optimization-log.md#doing-less-work)).

Lie applies the nonlinear operator once per step. Strang puts a half
nonlinear step either side of the linear one, for the same transform pair;
consecutive steps of one launch also merge their touching half steps into one
real-space pass where the two compose exactly. They do not across a callback,
with a complex potential, with a Rabi coupling, in `DDGPE`, or with a non-local
response whose loss saturates or varies over the grid. Yoshida
composes three Strang sub-steps, the middle one backwards. It is only worth it
with a
`complex128` field: in `complex64`, round-off accumulating over steps sets the
error long before the splitting does
([Round-off in `complex64`](#round-off-in-complex64)). It is valid with loss,
and fourth order
there, but its backward sub-step *amplifies* a lossy field on the way through:
the answer is right, the intermediate field is not physical and can overflow
if the loss per step is large, and the solver warns.

### Round-off in `complex64`

A `complex64` run carries two errors: the splitting's, which falls as the step
shrinks, and round-off, which grows with the number of steps the run takes.
What comes out is the larger of the two. On the self-focusing beam of
`benchmarks/work_precision.py` ($256^2$, against a converged `complex128`
reference; CPU backend on an M3 Max, CPU and CUPY on the Linux box, at
3f8a5db8, 2026-12-08, with the increment step above):

- round-off, the `complex64` run against the `complex128` one at the same
  step, grows with the number of steps past a few tens; at a given number it
  is about the same under Lie and Strang, and up to 3.3 times that under
  Yoshida, which takes three sub-steps a step;
- Strang's splitting error falls under it between 0.1 and 0.2 rad per step,
  around the default: a finer step than that adds error and time together;
- Lie's stays above it down to about 0.01 rad per step;
- Yoshida's stays under it at every step the solver lets it take, so its
  `complex64` error is the round-off of the steps it takes, whatever its order.

That is one smooth problem: a field with spectral content of its own has a
larger splitting error at the same phase per step
([Automatic computation](#automatic-computation)). Past the point where a finer
step stops helping, a `complex128` field, whose round-off sits orders lower,
goes further ([How to choose precision](how-to/precision.md)). The figures are
in the [optimization log](optimization-log.md#doing-less-work).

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
its order with loss. A complex potential is still applied with $|\psi|^2$ frozen
(see [Physical validation](physical_validation.md#what-this-does-not-cover)).

The coupled solvers have two intensities $y_c$, losses $\alpha_c$ and
saturation intensities $I_c$ under one saturation,
$s = 1/(1 + y_1/I_1 + y_2/I_2)$, so the phase is no longer a
function of one intensity. Both still decay on the same clock,
$\tau = \int s\,dz$: $y_c = y_{c,0}\,e^{-\alpha_c\tau}$. With
$P = \tau/\delta z$ the mean saturation over the step,
$u_c = \alpha_c\,\delta z$ and $q(v) = (1 - e^{-v})/v$, integrating
$d\tau/dz = s$ leaves one equation for $P$:

$$P\left[1 + \frac{y_{1,0}}{I_1}\,q(P u_1) + \frac{y_{2,0}}{I_2}\,q(P u_2)\right] = 1.$$

Each component then loses the share $P u_c\,q(P u_c)$ of its intensity, and
$\int y_c s\,dz = y_{c,0}\,q(P u_c)\,P\,\delta z$ is what the interaction reads.
The kernels take its series in $u$, to third order. The amplitude's change over
the step, $d = \sqrt{1 - z} - 1$ with $z = P u$, is the polynomial of the root
up to $z^5$, off by $21 z^6/1024$.

A step may take out only a few percent of the intensity: $2\alpha\,\delta z$
stays under `LOSS_PER_STEP_LIMIT` = 0.05. A coarser step is lowered, like
every other step limit here: with a warning if you passed it.

### The lagged midpoint of `NonlocalChi`

`NonlocalChi` sets the medium from alkalichi's solve of $\chi(x, y)$ for the
field's intensity ([How to drive a nonlocal chi with
alkalichi](how-to/nonlocal-chi.md)). A solve costs far more than a step, so it
holds $\chi$ frozen over a slab of `slab_length`, $\ell$, and solves once a
slab. Freezing a medium that follows the field is a splitting of its own, with
an order of its own. Frozen at the slab's start, $\chi$ is $O(\ell)$ off across
the slab, and the run is first order in $\ell$. Frozen at its middle, the error
is odd about the middle and cancels at first order, as in the midpoint rule:
second order.

The middle's intensity is what the slab is about to compute, so it is
predicted. At a slab's start a copy of the field is carried half the slab
under the previous slab's $\chi$ (Strang, at the step in force), the slab's
$\chi$ is solved from that copy's intensity, and the copy is dropped. The
previous $\chi$ lags the slab's by $O(\ell)$ over half a slab, so the predicted
intensity, and the $\chi$ solved from it, are $O(\ell^2)$ off; applied over a
slab that is $O(\ell^3)$, and the run stays second order for one solve a slab,
with the copy's half slab of steps beside it. The first slab has no previous
one: its previous $\chi$ is solved from the field the run starts from, one
solve more a run.

The order is in the slab the steps make, which ends at the first step end
`slab_length` or more past its start. A step a callback changes inside a run
moves the slab's end, not its middle, and costs that slab its second order.
`test_halving_the_slab_quarters_the_error`
(`tests/physics/test_nonlocal_chi.py`) holds it: on plane waves in a
saturable absorber, against the closed form (Lambert W), halving the slab
and the step divides the error by 3.5 to 4.5, forward and backward. A $\chi$
frozen at each slab's start divided it by about 2 (measured, in the test's
notes).

A slab is also a period, and a periodic medium amplifies a wave that diffraction
turns by $\pi$ over one period: $q^2\ell/2k = \pi$, a transverse wavelength of
$\sqrt{\lambda\ell}$, 39 µm for 2 mm at 780 nm. The order above does not show it:
the growth starts from noise, at one wavelength. On a uniform beam with noise of
$10^{-3}$ in amplitude, whose density should stay flat, the contrast of the density
(its standard deviation over its mean) reached:

| `slab_length` | $\sqrt{\lambda\ell}$ | grows first | contrast at 7.5 cm | at 10 cm | at 20 cm |
|---|---|---|---|---|---|
| 4 mm | 56 µm | 50 to 100 µm | 0.27 | 0.76 | 0.97 |
| 2 mm | 39 µm | 25 to 50 µm | 0.43 | 0.62 | 0.95 |
| 1 mm | 28 µm | 25 to 50 µm | 0.10 | 0.59 | 0.98 |
| 0.5 mm | 20 µm | under 25 µm | 0.0012 | 0.0012 | 0.014 |
| 0.25 mm | 14 µm | under 25 µm | 0.0013 | 0.0013 | 0.0031 |

(Rubidium at 140 °C, 3 GHz below resonance, at the intensity of 5 W over a disc of
1 mm radius; 512 × 512 pixels of 6.25 µm, 2,787 steps over 20 cm; measured once, on
2026-12-24, with NLSE 6.1.0.) So a run whose fine structure matters, such as
turbulence or anything started with noise, takes a slab of 0.5 mm or less there, and is checked against half that slab. A smooth beam without noise has
little at that wavelength to amplify, and 2 mm can do.

## The quasi-discrete Hankel transform

`NLSE_radial` takes the linear step of a cylindrically symmetric field with the
order-0 quasi-discrete Hankel transform (Guizar-Sicairos and Gutiérrez-Vega,
J. Opt. Soc. Am. A 21, 53 (2004)), on the grid alkalichi's radial solver uses.
With $j_n$ the zeros of $J_0$, $R$ the disc's radius and $N$ the nodes:

- node $n$ sits at $r_n = j_n R / j_N$, its wavenumber is $k_n = j_n / R$;
- $T_{nm} = 2 J_0(j_n j_m / j_N) / (j_N \lvert J_1(j_n) J_1(j_m)\rvert)$ is
  real and symmetric, and $T^2 \approx 1$;
- $s_n = R / \lvert J_1(j_n)\rvert$, and node $n$'s area is
  $a_n = 4\pi s_n^2 / j_N^2$: $\sum_n a_n f(r_n)$ integrates $f$ over the disc,
  which is how the power is taken.

A step diagonal in $k$, the multiplier $m_n$, is $A \to s^{-1} T\,(m\,(T\,(s A)))$:
two products with $T$, $N^2$ multiply-adds a row each, where the plane takes
two FFTs. $T$ is built once a node count, float64 on the host ($8N^2$ bytes,
32 MiB at 2048 nodes), and sent at the field's width to a device; no operator
of the whole step is built. On the CPU the product reads $T$'s upper triangle
in fixed tiles, so a result's bits do not depend on the thread count; they
may differ between machines whose instruction sets differ.
`tests/physics/test_radial.py` holds the step against the Gaussian
beam's closed form, Beer-Lambert and the Kerr phase.

## RK4 Method

An explicit 4th-order Runge-Kutta method that integrates the full equation
(linear + nonlinear) together, selected by `out_field`'s
`method=Method.RK4`.

RK4 is the one method here that is not a splitting, which makes it the
independent check on one. Each step costs 4 transform pairs, against 1 for Lie
and Strang and 3 for Yoshida, and its step is bounded by the stability limit
below, dispersion included.

## Step Size

$\delta z$ is an argument to `out_field`, not a property of the solver: the same
medium can be propagated at different steps, and a step chosen for one run does
not silently carry into the next.

The step is a stability condition, not only an accuracy choice. Split step
solves the linear part exactly at any step, but on a finite-amplitude
background the real-space step couples pairs of waves, and they grow out of
round-off unless the linear phase a step $\phi$ and the nonlinear one at the
peak intensity, $\theta = g|A|^2 \delta z$, keep

$$
\phi + 2 \arctan \theta < \pi
$$

([Weideman and Herbst 1986](https://doi.org/10.1137/0723033)). A Rabi coupling
$\Omega$ adds $|\Omega|\,\delta z$ to $\phi$. It reads as turbulence, not as a
numerical fault. The dispersion bound
[below](#automatic-step-limit-enforcement) holds a split step under it for the
density the run starts with, whatever the accuracy asked for, and it falls as
$\delta x^2$ as the grid gets finer. It is settled once: a density that rises
afterwards (a focus, a collision) is not covered. RK4 has a stability limit of
its own.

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
With nothing in real space to turn the phase the default is the distance over
that many steps, and with no distance either, $k \min(\text{window})^2$.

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

Pass the step as `out_field`'s `delta_z`, in m (in s for `GPE`, ps for
`DDGPE`); [How to check a result that moves with the step
size](how-to/step-size.md) does.

### Automatic step limit enforcement

Every step is checked against the method's limit, whether you passed it or
the solver chose it. Inside the limit it is used as given. Past it, it is
lowered to `CAPPED_STEP_FRACTION` = 0.9 of the limit. A step you passed is
lowered with a warning giving the method's limit and the step it was lowered
to; it does not say which term bound. The default is lowered silently, since
nobody chose it. Under Yoshida the limits hold for its longest sub-step,
$|w_0|\,\delta z \approx 1.70\,\delta z$, so the step is then held to the
split-step limit over 1.70 as well, without a warning. On a fine grid the
dispersion limit sits
below the split-step default: the run of
[How to run a first 2D simulation](how-to/first-simulation.md), at $2048^2$, is
lowered that way.

**Split-step limit**: the smallest of four steps.

- The step at which the potential and the interaction, weighted by the field,
  imprint $\pi$ of phase. The potential counts by its magnitude: one of both
  signs whose mean over the beam vanishes still turns the phase where the
  beam is.
- The stability bound [above](#step-size), solved at the peak intensity:
  $\phi + 2\arctan\theta$ is held to `SPLIT_STEP_DISPERSION_PHASE_LIMIT` = 2.5
  rad. $\phi$ is the phase of the shortest wave on the grid plus that of the
  Rabi coupling; the potential does not count. Under gain, a drive, or loss
  with a negative `delta_z`, which raise the density after the step is settled,
  $\phi$ is also held to `SPLIT_STEP_PUMPED_PHASE_LIMIT` = 1 rad. With a Rabi
  coupling and Strang splitting the closed form is sufficient: growth may start
  later.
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
step. The loss counts at its peak, $\alpha/2$, plus the absorption of a
complex potential weighted by the field.

A batch steps together, at the smallest of its members' limits, each summed
from that member's own rates: it steps as its stiffest member would alone. A
member batched with a stiffer one takes that member's steps, and differs from
its run alone by RK4's error at the two steps. Below every member's limit the
two agree to round-off.

### A step driven by a measured error

`adapt_delta_z_to_error` ([Callbacks](callbacks.md)) takes the same distance
once whole and once in two halves, both Strang, and sets the next step from
their difference. Three things bound the tolerance it can meet:

- In `complex64` the most accurate step is not the smallest
  ([Round-off in `complex64`](#round-off-in-complex64)).
- Below that step the whole step and the two halves differ by round-off, not
  by the splitting, so a tolerance under that floor is never met: the
  controller shrinks the step down to `min_step`, by default a
  hundred-thousandth of `L` (of the run, for a solver without one), and the
  run takes about `L / min_step` steps. Only where the two trial results
  agree exactly does the step grow instead, up to the limit of the scheme
  above.
- The error it measures is Strang's whatever the run takes: under Yoshida or
  RK4 only that limit follows the scheme.

## Propagator Caching

The linear propagator matrix $e^{-i \frac{K_x^2 + K_y^2}{2k_0} \delta z}$ is cached by `(grid_size, delta_z, k, precision)`, so calling `out_field` again with the same step reuses it.

Every step size gets its own entry, up to `PROPAGATOR_CACHE_SIZE` = 8, and the
operators, nonlocal responses and step-size grids they are built from up to
`DISPERSION_CACHE_SIZE` = 16, the least recently used dropped first. When an adaptive callback changes the step, the
propagator is rebuilt to match before the next step, and a step still in the
cache costs nothing.

An entry holds one factor per axis, and the matrix itself only once a kernel or
`simu.propagator` reads it: the GPUs' fused passes over a 2D field never do. An
array assigned to `simu.propagator` in a callback is what the steps after it take,
until a callback returns a new step.

## Propagation distance

The loop takes whole steps of $\delta z$ and then covers whatever is left at
its own size, so a run lands on $z$ rather than up to a step past it. This is
not a rounding detail: the error an overshoot leaves is the phase the medium
imprints over the excess, and a step derived from the physics is an arbitrary
real number that rarely divides $z$.
