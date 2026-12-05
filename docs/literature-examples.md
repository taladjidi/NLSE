# Examples from the literature

The gallery shows what the solvers *do*. These pages are about what they are
*for*: the experiments the LKB quantum optics group runs on paraxial fluids of
light, one example per result, each one a page in the gallery with the figure
the script drew.

All seven are in the gallery. Take the parameters from the papers rather than
reconstructing them from the physics.

The **dimensionless form of the equation** — which is how these problems are
usually posed, and the natural way to write an example that is about a
regime rather than about one vapour cell — is set out in the Jones-Roberts
soliton paper below.

The framework these all sit in is the review, [Paraxial fluids of
light](https://arxiv.org/abs/2504.06262) (Glorieux, Piekarski, Schibler,
Aladjidi, Baker-Rasooli), which sets out the mapping from the paraxial NLSE to
a 2D+1 Gross-Pitaevskii equation.

## The budget every one of these has to fit

A gallery example is executed when the documentation builds, so it has to be
worth seconds rather than minutes. Two relations make that predictable rather
than a matter of trying:

- **Steps ≈ 10 × $L/z_{nl}$.** The nonlinear length $z_{nl} = 1/(k\Delta n)$ is
  by definition one radian of nonlinear phase, and it is the same quantity as
  $\xi/c_s$, since $\xi = 1/(kc_s)$ and $c_s^2 = \Delta n$. The solver aims at
  0.1 rad per step, so a run of 20 $z_{nl}$ is about 200 steps whatever the
  medium — the two scales are the same number, which is what makes the cost of
  one of these examples answerable before it is written.
  Sizing $z$ against the window instead made one attempt ~30× too long.
- **The window has to hold the wake.** These are periodic grids. A wake that
  wraps round and re-enters the obstacle is not the physics being modelled.
- **A phase ramp has to close on the grid.** `exp(i k_x x)` needs
  $k_x = 2\pi m / W$ on a window $W$; any other $k_x$ leaves a phase jump at
  the wrap, which seeds vortices along the seam: 85 000 phase singularities
  on a 512² grid, none of them physical.

## 1. Swimming against the flow — `CNLSE`

[Swimming against a superfluid flow: self-propulsion via vortex-antivortex
shedding in a quantum fluid of light](https://arxiv.org/abs/2512.09028) —
Baker-Rasooli, Aladjidi, Ferreira, Bramati, Albert, Larré, Glorieux.

A mobile impurity in a flowing 2D superfluid of light sheds vortex-antivortex
pairs once it is above the critical velocity, and is displaced *upstream*: in
the LKB defect experiment its exit position moves against the fluid's
walk-off, in the lab frame. The example reproduces the impenetrable defect and
the shedding, not the upstream motion.

The impurity is the second component, not a potential: a static `V` cannot
recoil, so it could never swim. A static Gaussian
potential tried in its place is an obstacle — the density at its centre falls
to 0.006 of the mean at Mach 0.3 and fills back to 0.52 at Mach 2.0 — but it
sheds no clean pairs: too short and nothing sheds, longer and the whole box
goes turbulent. So

- **component 1** is the fluid: broad, defocusing, carrying a transverse
  velocity from a phase ramp;
- **component 2** is the defect: a small, **self-focusing** beam, which holds
  itself together and therefore has a finite mass;
- `n12` couples the defect into the fluid's equation, which is what makes it
  an obstacle at all, and `n21` the fluid into the defect's: one medium, so
  both are the fluid's `n2`. The defect is impenetrable, as measured: the
  fluid under it is empty.

The example runs the eight tilts of the measured scan and images the exit:
the fluid density with the shed pairs circled, the hole the defect digs
against the fluid propagated alone, the pair count against $\beta$, and the
defect's displacement in the lab frame beside the measured points. The
defect's self-focusing `n22` is fitted to its width at the exit; its
upstream displacement is not reproduced: the model drags it downstream.

Built as `examples/vortex_shedding.py`.

## 2. An analogue horizon — `DDGPE`

[Polariton fluids as quantum field theory simulators on tailored curved
spacetimes](https://physics.aps.org/articles/v18/s92) — Falque, Delhom,
Glorieux, Giacobino, Bramati, Jacquet, Phys. Rev. Lett. **135**, 023401 (2025).

A polariton fluid crossing from subsonic to supersonic flow carries an
acoustic horizon, and shaping the drive shapes the spacetime it stands in.
`DDGPE` is the solver for this: it is driven and dissipative by construction.

What the figures should show: $v(x)$ and $c_s(x)$ crossing, with the horizon
marked where they meet; then the excitation spectra up and down the flow, as in
Fig. 2(c)–(f) of the paper, under the Bogoliubov branches of the uniform fluid:
leaning by the Doppler shift, with the ghost (negative-norm) branch and,
downstream, the negative-energy modes. The spectra come from one weak kick of
the stationary state and its free ring-down, and the simulated positive-norm
branch is asserted against the closed form, column by column and in its slope.

One caveat belongs with this one. The coupled solvers still apply their lossy
real-space step frozen rather than solved, so they are first order in a lossy
medium — see *Open* in the [optimization log](optimization-log.md). DDGPE is
where that matters most, and an example that leans on it is also a reason to
fix it.

Built as `examples/ddgpe_horizon.py`.

## 3. Spin and density modes — `CNLSE`

[Spin and density modes in a binary fluid of
light](https://arxiv.org/abs/2412.08718) — Piekarski, Cherroret, Aladjidi,
Glorieux, Phys. Rev. Lett. **134**, 223403 (2025).

A two-component fluid has two Bogoliubov branches: the components moving
together, and against each other, at different speeds set by $g \pm g_{12}$.

Perturb in phase and out of phase, and measure how fast each spreads. This is
the most *quantitative* of the five: the two speeds have closed forms.

Built as `examples/spin_and_density_modes.py`.

## 4. Rayleigh-Taylor fingers — `CNLSE`

Two immiscible components — $g_{12}^2 > g_{11}g_{22}$ — with the heavier
pushed into the lighter. The interface is unstable and breaks into fingers.

Built as `examples/rayleigh_taylor.py`, without a flat interface. A flat
interface driven by an index ramp cannot be made to finger in an affordable
window: keeping the density positive caps the drive at $g<\mu/X$,
and a free beam dilutes as it expands, which together leave under two
e-foldings however large the beam. The example instead lets a harmonic trap
supply the gravity — the dense component in an outer shell falling inward
through a light core — which makes the acceleration $Cr_0$ and hands the mode
number to the circumference. Seven fingers against a predicted 8.2, growing at
11 m⁻¹ against 16.

## 5. Jones-Roberts solitons — `NLSE`

[Observation of Jones-Roberts solitons in a paraxial quantum fluid of
light](https://arxiv.org/abs/2501.08383) — Baker-Rasooli, Aladjidi, Krause,
Bradley, Glorieux, Phys. Rev. Lett. **134**, 233401 (2025).

Single component, and the easiest to start with: the initial condition is a
known ansatz and the result is that it propagates without changing shape,
which is a sharp thing for a figure to show and a sharp thing to assert.

Built as `examples/jones_roberts_solitons.py`.

## 6. Analogue cosmological particles — `NLSE`, truncated Wigner

[Analogue cosmological particle creation in an ultracold quantum fluid of
light](https://arxiv.org/abs/2102.08279) — Steinhauer, Abuzarli, Aladjidi,
Bienaimé, Piekarski, Liu, Giacobino, Bramati, Glorieux, Nat. Commun. **13**,
2890 (2022).

The interactions switch on at the cell's entrance and off at its exit; each
quench turns the vacuum into pairs of phonons, which show as rings in the
density noise spectrum $S(k)$. Quantum noise is the one thing a classical
solver lacks, and the truncated Wigner approximation supplies it: half a photon
per mode of noise on the input beam, many realisations, one batch. The
realisations are the members of the batch, so the whole ensemble is one
`out_field` call.

Built as `examples/cosmological_particle_creation.py`, asserted shell by shell
against the Bogoliubov $S(k)$ of the two quenches.

A second page runs the same experiment through the vapour itself, the 85Rb
cell's $\chi(I, t)$ from [alkalichi](https://github.com/taladjidi/alkalichi)
over the 100 ns pulse: absorption and the vacuum it lets in, optical pumping
and radiation trapping, under a 10 ns rise the paper does not give. The pulse
runs as time slices, each asserted against the moment equations of its medium,
and the camera's $S(k)$ is their sum weighted by photons. The medium is asserted
against the Voigt lines of the vapour, the trapping against the cell that lets
no light out and the pumping time against rate equations on those lines, which
say why it is not the paper's. Built as
`examples/cosmological_particle_creation_vapour.py`.

## 7. Turbulence of colliding fluids — `NLSE`

[Turbulent dynamics in a two-dimensional paraxial fluid of
light](https://arxiv.org/abs/2211.08441) — Baker-Rasooli, Liu, Aladjidi,
Bramati, Glorieux, Phys. Rev. A **108**, 063512 (2023).

The two halves of one beam stream against each other through a rubidium cell
and break up into vortices as the effective time $\tau$ grows. The medium is
the saturable index fitted in the first author's thesis, its loss unsaturated
in `V`; the paper's printed Kerr numbers make a shock and no vortex. The
twenty realizations of each $\tau$ are one batch; `track_vortices` counts the
vortices along the cell, `detect_vortices` and `classify_vortices` sort the
exit's into dipoles and clusters.

Built as `examples/colliding_fluids_turbulence.py`, asserted against the
diffraction of the two halves at $\tau = 0$ (Faddeeva), the Bradley-Anderson
spectra of one vortex, a dipole and a pair, and the paper's $k^{-3}$ and pair
over single vortex ratio; it ends with what the model does not reproduce, and
says how it reaches $\tau = 200$: at 2.4 W, where the laser gives 500 mW.
