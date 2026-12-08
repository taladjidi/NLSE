# Physical validation

Most of a solver's test suite can pass while the physics is wrong. Tests that
compare the backends against each other pass when all of them are wrong in the
same way. Tests that measure convergence order pass when the answer converges
beautifully to the wrong number — order is a statement about how the error
*shrinks*, not about what it shrinks towards. And a test that checks the
propagator by writing the same formula a second time and comparing catches a
typo in one of the two copies, never the formula itself.

So there is a separate suite, `tests/physics/`, whose assertions come from
outside the package: solutions of the same equation that were known before
this code existed. The solver-level ones are in
`tests/physics/test_closed_forms.py`; each isolates a different term, and the
last one isolates none of them.

![Solver against closed form](img/validation.png)

Curves are the analytic solutions, markers are what the solver returns. The
residuals in the titles are what the figure cannot show; these are from an M3
Max, CPU backend, NLSE at `3f8a5db8`, complex64 in the first two panels and
complex128 for the soliton. The soliton panel runs ten $kx_0^2$ against a
control with $n_2 = 0$; the test runs one $kx_0^2$ against the profile 1.5x
too wide. `uv run python docs/make_validation_figure.py` draws it, from the
same closed forms.

## The equation, and the conventions it fixes

$$
i\frac{\partial A}{\partial z}
  = -\frac{1}{2k}\nabla^2 A
  - k\,n_2\,\frac{I}{1 + I/I_{sat}}\,A,
\qquad I = \frac{c\varepsilon_0}{2}|A|^2
$$

Two conventions follow from it, and the tests pin both:

- **$n_2 > 0$ is self-focusing.** A positive nonlinear index raises the index
  where the beam is brightest, which is what makes the bright soliton below
  exist at that sign and not the other.
- **`alpha` attenuates the intensity**, not the amplitude: $I = I_0e^{-\alpha z}$.
  A factor of two here is invisible to every other kind of test.

## What each check isolates

| Check | Closed form | Isolates | Asserted to |
|---|---|---|---|
| Gaussian diffraction | $w(z) = w_0\sqrt{1 + (z/z_R)^2}$, $z_R = kw_0^2/2$ | the propagator, its normalization, the $k$ grid, the wavelength | relative $2\times10^{-3}$ |
| Gouy phase | $\varphi(0,z) = -\arctan(z/z_R)$ | the *sign* and scale of the dispersion relation | $2\times10^{-3}$ rad |
| Talbot revival | $z_T = kd^2/\pi$ | the propagator at a finite transverse wavenumber | mismatch $10^{-3}$ |
| Beer's law | $I(z) = I_0e^{-\alpha z}$ | the loss term, and its convention | relative $10^{-4}$ |
| Saturated self-phase modulation | $\varphi = k n_2 I z / (1 + I/I_{sat})$ | the interaction term and the saturation model | relative $10^{-3}$ |
| The lossy identity | $\varphi = \dfrac{k n_2}{\alpha}\left(I_0 - I_{end}\right)$ | loss and interaction *together* | relative $6\times10^{-5}$, $2\times10^{-4}$ rad |
| Bright soliton | $x_0^2 = 1/(k g A_0^2)$, $g = kn_2c\varepsilon_0/2$ | nothing separately — only the balance | shape $10^{-4}$ |

The same file also checks a uniform complex potential, the potential with loss
and interaction, a new wavenumber and a new wavelength, a chirped pulse in
`NLSE_3d`, the step RK4 picks for itself, a complex64 plane wave's phase over
10 000 steps, the `expm1` rows of the complex64 linear step, and the peak
intensity a power per unit length gives on any grid. The rest of
`tests/physics/`: `test_gpe_closed_forms.py` holds the `GPE` closed forms,
`test_nonlocal_response.py` the non-local response, `test_chi_medium.py` a
chi(I) medium, `test_nonlocal_chi.py` and `test_two_beam_chi.py` alkalichi's
chi(x, y) through `NonlocalChi` (skipped without the `alkalichi` group), and
`test_adapt_delta_z.py` the `adapt_delta_z` callback against the nonlinear
length.

### Why three checks on the propagator

A beam diffracts at roughly the right rate under a surprising range of
mistakes, and a second moment is a blunt instrument. The Gouy phase is the
sharp one: flipping the sign of the dispersion operator still produces a
beam that spreads at the right rate and a grating that revives, and only the
tests that read a phase (Gouy, a plane wave over 10 000 steps, the chirped
pulse) and the soliton notice. The Talbot distance
covers what neither can — both Gaussian tests concentrate their power near
$K = 0$, where a wrong dispersion relation hides, while a grating puts all of
it at one finite $K$ and revives only at the distance that $K^2/2k$ predicts.

### The lossy identity

This one is worth stating in full, because it is the physics behind the
solved real-space step ([Loss and the order of a
splitting](numerical_methods.md#loss-and-the-order-of-a-splitting)) rather than
a property of the numerics. With $I$ the intensity and
$s = 1/(1 + I/I_{sat})$,

$$
\frac{\mathrm{d}I}{\mathrm{d}z} = -\alpha s I,
\qquad
\frac{\mathrm{d}\varphi}{\mathrm{d}z} = k n_2 I s
\qquad\Longrightarrow\qquad
\frac{\mathrm{d}\varphi}{\mathrm{d}I} = -\frac{k n_2}{\alpha}
$$

so the phase accumulated over any distance depends only on how much intensity
was lost, whatever the saturation did in between — and the intensity that
remains is fixed implicitly by $\ln I + I/I_{sat}$ falling by $\alpha z$. Both
halves are asserted. Elsewhere the suite measures the *order* of that step;
here it is measured against the answer.

### The soliton, and its control

$A_0\,\mathrm{sech}(x/x_0)$ propagates unchanged only when diffraction and
self-focusing cancel exactly. Every other check above passes if the two terms
are individually right; this is the one that fails if a sign or a factor sits
*between* them. It is asserted alongside a control — the same profile 1.5x too
wide, which is not a soliton and visibly spreads — because "the shape barely
changed" means nothing without something that changed.

## What breaking the physics does

The checks were verified by breaking the solver on purpose. Each mutation is a
plausible slip in a constant that no other test in the suite reads against
anything external. Each was injected alone, by scaling what the solver hands
its kernels (the dispersion operator, `alpha / 2`, the saturation intensity),
and the table lists the tests of `tests/physics/test_closed_forms.py` that
failed on the CPU backend (M3 Max, NLSE at `3f8a5db8`; the patch is not kept in
the repository):

| Injected fault | Caught by |
|---|---|
| dispersion off by a factor of two | diffraction, Gouy, Talbot, the plane wave's phase, the new wavenumber and wavelength, RK4's own step, the chirped pulse, the soliton |
| dispersion sign flipped | Gouy, the plane wave's phase, the chirped pulse, the soliton |
| `alpha` applied whole instead of halved | Beer, loss with interaction and potential, the lossy identity |
| saturation off by a factor of two, either way | saturated self-phase modulation, the lossy identity |

## What this does not cover

- **Vortex dynamics.** A vortex–antivortex pair should translate at
  $v = \hbar/(md)$, which is the natural closed form for a periodic box since
  net circulation must vanish there. A first attempt reproduced it to 7% at
  one separation and not at two others; the initial state was not relaxed and
  the core positions came out quantized to the grid. Doing it properly needs
  imaginary-time relaxation and sub-pixel core fitting, and a test that passes
  at one separation is worse than none. The gallery's
  [precessing pair](auto_examples/vortex_precession_animation) is animated,
  not asserted.
- **The absorbing potential and the coupled solvers.** Their real-space step is
  still frozen: see [Open](optimization-log.md#open).
- **Whether the grid resolves your problem.** Every check here is
  self-consistent on its own grid. None of them says that the grid you chose is
  fine enough for the physics you are running.
