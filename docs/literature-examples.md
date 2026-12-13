# Examples from the literature

The gallery shows what the solvers *do*. This page is about what they are
*for*: published results, most of them experiments of the LKB quantum optics
group on paraxial fluids of light, each rebuilt as a page of the gallery. The
page of a paper shows the paper's figure beside the ones the script drew;
section 4 has no paper.

Each example takes its parameters from the paper where the paper gives them,
and says where it does not.

The **dimensionless form of the equation** — which is how these problems are
usually posed, and the natural way to write an example that is about a
regime rather than about one vapour cell — is Eq. (2) of the [Jones-Roberts
soliton paper](https://arxiv.org/abs/2501.08383), section 5 below.

The framework these all sit in is the review, [Paraxial fluids of
light](https://arxiv.org/abs/2504.06262) (Glorieux, Piekarski, Schibler,
Aladjidi, Baker-Rasooli), [Adv. At. Mol. Opt. Phys. **74**, 157
(2025)](https://doi.org/10.1016/bs.aamop.2025.04.002), which sets out the
mapping from the paraxial NLSE to a 2D+1 Gross-Pitaevskii equation.

(the-budget-every-one-of-these-has-to-fit)=
## Sizing an example

A gallery page runs again only when its script changes ([Building the
documentation](contributing.md#building-the-documentation)), so a slow paper
replication is paid once per change. Three rules make its cost known before
it is written and keep the periodic grid out of the physics:

- **Steps ≈ 10 × $L/z_{nl}$.** The nonlinear length $z_{nl} = 1/(k\Delta n)$ is
  by definition one radian of nonlinear phase, and the split-step default aims
  at 0.1 rad of real-space phase per step (`DEFAULT_PHASE_PER_STEP` in
  `NLSE/solvers/step_size.py`), so a run of 20 $z_{nl}$ is about 200 steps
  whatever the medium. In a Kerr medium $z_{nl}$ is also $\xi/c_s$, since
  $\xi = 1/(kc_s)$ and $c_s^2 = \Delta n$; with saturation
  $c_s^2 = \Delta n/(1 + I/I_{sat})$, so $\xi/c_s = (1 + I/I_{sat})\,z_{nl}$.
- **The window has to hold the wake.** These are periodic grids. A wake that
  wraps round and re-enters the obstacle is not the physics being modelled.
- **A phase ramp has to close on the grid.** `exp(i k_x x)` needs
  $k_x = 2\pi m / W$ on a window $W$; any other $k_x$ leaves a phase jump at
  the wrap, which seeds vortices along the seam, none of them physical.

## 1. Swimming against the flow — `CNLSE`

[Swimming against a superfluid flow: self-propulsion via vortex-antivortex
shedding in a quantum fluid of light](https://arxiv.org/abs/2512.09028) —
Baker-Rasooli, Aladjidi, Ferreira, Bramati, Albert, Larré, Glorieux.

A mobile impurity in a flowing 2D superfluid of light sheds vortex-antivortex
pairs once it is above the critical velocity, and is displaced *upstream*: in
the LKB defect experiment its exit position moves against the fluid's
walk-off, in the lab frame. The example reproduces the impenetrable defect,
the shedding and the upstream motion, side by side with one measured scan.

The impurity is the second component, not a potential: it deforms and
exchanges energy with the fluid as it goes, and a static `V` could do neither.
So

- **component 1** is the fluid, red of the rubidium D2 line, carrying a
  transverse velocity from a phase ramp;
- **component 2** is the defect, blue of the D1 line, a small beam that digs
  its own hole in the fluid and sits in it;
- no nonlinear index couples them: `NonlocalChi` applies the susceptibility
  each beam sees in a vapour that [alkalichi](https://github.com/taladjidi/alkalichi)
  solves under both, nonlocal, saturating and absorbing. Its parameters are
  fitted to the run at rest only.

The example runs the twelve tilts of an unpublished scan of the LKB defect
experiment, not the paper's, and reads the measured exit fields beside the
model's on one window, each relative to the fluid alone at its tilt: the
paper's density and vorticity panels, the fluid's velocity past the impurity,
the momentum distributions upstream, the hole against the fluid alone, the
vortex count against $\beta$ and the impurity's displacement, with one
estimator on both sides. Its scan stops at $\beta = 0.76$. The page says
where the two differ: the model sheds its first pair at $\beta = 0.25$, the
experiment at 0.33; the model holds fewer vortices at the largest tilts,
moves further upstream at every tilt, and its hole is wider.

Built as `examples/vortex_shedding.py`: [its gallery
page](auto_examples/vortex_shedding).

## 2. An analogue horizon — `DDGPE`

[Polariton fluids as quantum field theory simulators on tailored curved
spacetimes](https://arxiv.org/abs/2311.01392) — Falque, Delhom, Glorieux,
Giacobino, Bramati, Jacquet, [Phys. Rev. Lett. **135**, 023401
(2025)](https://doi.org/10.1103/t5dh-rx6w).

A polariton fluid crossing from subsonic to supersonic flow carries an
acoustic horizon, and shaping the drive shapes the spacetime it stands in.
`DDGPE` is the solver for this: it is driven and dissipative by construction.

The page draws $v(x)$ and $c_s(x)$ crossing, with the horizon marked where
they meet; then the excitation spectra up and down the flow, as in Fig.
2(c)–(f) of [the arXiv version](https://arxiv.org/abs/2311.01392v2), under the
Bogoliubov branches of the uniform fluid:
leaning by the Doppler shift, with the ghost (negative-norm) branch and,
downstream, the negative-energy modes. The spectra come from one weak kick of
the stationary state and its free ring-down, and the simulated positive-norm
branch is asserted against the closed form, column by column and in its slope.

DDGPE's lossy real-space step is still frozen, so it is first order in a
lossy medium: see [Open](optimization-log.md#open).

Built as `examples/ddgpe_horizon.py`: [its gallery
page](auto_examples/ddgpe_horizon).

(spin-and-density-modes-cnlse)=
## 3. Spin and density modes — `CNLSE_1d`

[Spin and density modes in a binary fluid of
light](https://arxiv.org/abs/2412.08718) — Piekarski, Cherroret, Aladjidi,
Glorieux, [Phys. Rev. Lett. **134**, 223403
(2025)](https://doi.org/10.1103/s58b-3mmx).

A two-component fluid has two Bogoliubov branches, the components moving
together and against each other. At low intensity the density mode is the
faster; saturation lowers it faster than the spin mode (its denominator comes
back squared), and the branches cross at
$I_0/I_{sat} = 2|n_{12}|/(|n_2| - |n_{12}|)$, 0.94 for the measured ratio
$|n_{12}|/|n_2| = 0.32$. The example measures each speed from the oscillation
of a fringe's contrast along the cell and prints it against the closed form;
it keeps the paper's ratio and saturation intensity, with a stronger $n_2$ so
that several oscillations fit in the cell.

Built as `examples/spin_and_density_modes.py`: [its gallery
page](auto_examples/spin_and_density_modes).

## 4. Rayleigh-Taylor fingers — `CNLSE`

Two immiscible components, the dense one in an outer shell of a harmonic trap
and the light one in its core: the trap supplies the gravity, the shell falls
inward and the core rises through it in fingers. There is no paper. The trap
is not accessible in the experiment for now, so this is a numerical
demonstration, not a simulation of a measurement; why a flat interface would
not do, and the mode number and growth rate it measures against linear
theory, are on its page.

Built as `examples/rayleigh_taylor.py`: [its gallery
page](auto_examples/rayleigh_taylor).

## 5. Jones-Roberts solitons — `NLSE`

[Observation of Jones-Roberts solitons in a paraxial quantum fluid of
light](https://arxiv.org/abs/2501.08383) — Baker-Rasooli, Aladjidi, Krause,
Bradley, Glorieux, [Phys. Rev. Lett. **134**, 233401
(2025)](https://doi.org/10.1103/PhysRevLett.134.233401).

Single component. A vortex pair is imprinted on the beam, as the experiment
does with a spatial light modulator. The pair drifts together and
annihilates, leaving a rarefaction pulse with no circulation: one soliton
travels from the vortex-pair half of the Jones-Roberts family to the
rarefaction half. The example runs past the cell to $\tau = 100$ and prints
where the circulation is absent.

Built as `examples/jones_roberts_solitons.py`: [its gallery
page](auto_examples/jones_roberts_solitons).

## 6. Analogue cosmological particles — `NLSE`, truncated Wigner

[Analogue cosmological particle creation in an ultracold quantum fluid of
light](https://arxiv.org/abs/2102.08279) — Steinhauer, Abuzarli, Aladjidi,
Bienaimé, Piekarski, Liu, Giacobino, Bramati, Glorieux, [Nat. Commun. **13**,
2890 (2022)](https://doi.org/10.1038/s41467-022-30603-1).

The interactions switch on at the cell's entrance and off at its exit; each
quench turns the vacuum into pairs of phonons, which show as rings in the
density noise spectrum $S(k)$. Quantum noise is the one thing a classical
solver lacks, and the truncated Wigner approximation supplies it: half a photon
per mode of noise on the input beam, many realisations, one batch. The
realisations are the members of the batch, so the whole ensemble is one
`out_field` call.

Built as `examples/cosmological_particle_creation.py` ([its gallery
page](auto_examples/cosmological_particle_creation)), compared shell by shell
with the Bogoliubov $S(k)$ of the two quenches and asserted on the mean $z^2$
over all shells and times.

[A second page](auto_examples/cosmological_particle_creation_vapour) runs the
same experiment through the vapour itself, the 85Rb
cell's $\chi(I, t)$ from [alkalichi](https://github.com/taladjidi/alkalichi)
over the 100 ns pulse: absorption, the vacuum it lets in and the light the
excited atoms emit, optical pumping and radiation trapping, under a 10 ns rise
the paper does not give. The pulse
runs as time slices, each asserted against the moment equations of its medium,
and the camera's $S(k)$ is their sum weighted by photons. The medium is asserted
against the Voigt lines of the vapour, the trapping against the cell that lets
no light out and the pumping time against rate equations on those lines, which
say why it is not the paper's. Built as
`examples/cosmological_particle_creation_vapour.py`; it needs the `alkalichi`
dependency group, `uv sync --group alkalichi` ([Optional
extras](installation.md#optional-extras)). [A third
page](auto_examples/alkalichi_vapour), `examples/alkalichi_vapour.py`, runs
alkalichi's two tiers, a chi(I) table and `NonlocalChi`, through an 87Rb cell.

## 7. Turbulence of colliding fluids — `NLSE`

[Turbulent dynamics in a two-dimensional paraxial fluid of
light](https://arxiv.org/abs/2211.08441) — Baker-Rasooli, Liu, Aladjidi,
Bramati, Glorieux, [Phys. Rev. A **108**, 063512
(2023)](https://doi.org/10.1103/PhysRevA.108.063512).

The two halves of one beam stream against each other through a rubidium cell
and break up into vortices as the effective time $\tau$ grows. The medium is
the saturable index fitted in the first author's thesis, its loss unsaturated
in `V`; the paper's printed Kerr numbers make a shock and no vortex. The
twenty realizations of each $\tau$ are one batch; a `track_vortices` callback
counts the vortices along the cell, and PhaseUtils' `detect_vortices` and
`classify_vortices` sort the exit's into dipoles and clusters ([How to find
vortices](how-to/find-vortices.md)).

Built as `examples/colliding_fluids_turbulence.py` ([its gallery
page](auto_examples/colliding_fluids_turbulence)), asserted against the
diffraction of the two halves at $\tau = 0$ (Faddeeva), the Bradley-Anderson
spectra of one vortex, a dipole and a pair, and the paper's $k^{-3}$ and pair
over single vortex ratio; it ends with what the model does not reproduce, and
says how it reaches $\tau = 200$: at 2.4 W, where the laser gives 500 mW.

## 8. Breathers of a 2D Bose gas — `GPE`

[Dynamical symmetry and breathers in a two-dimensional Bose
gas](https://arxiv.org/abs/1903.04528) — Saint-Jalm, Castilho, Le Cerf,
Bakkali-Hassani, Ville, Nascimbène, Beugnon, Dalibard, [Phys. Rev. X **9**,
021035 (2019)](https://doi.org/10.1103/PhysRevX.9.021035).

A cold-atom result rather than a fluid of light. A two-dimensional condensate
released from a triangular box into a harmonic trap comes back to its starting
shape, a breather; a disk comes back too. `GPE` runs the clouds of the paper's
Figs. 2 and 5 in SI units, with thermal noise and the camera's pixels and
counts, and checks two closed forms on the noiseless member of each batch:
$\langle r^2\rangle$ oscillates at exactly $2\omega$, and the wave function
returns.

Built as `examples/gpe.py`: [its gallery page](auto_examples/gpe).

## 9. The NLSE paper's Figure 2 — `NLSE`

Figure 2 of the package's own paper, [NLSE: A Python package to solve the
nonlinear Schrödinger equation](https://doi.org/10.21105/joss.06607) —
Aladjidi, Piekarski, Glorieux, J. Open Source Softw. **9**, 6607 (2024): two
halves of one beam streaming past each other in a lossy, saturable vapour,
here swept over 21 velocities in one batch, from rest to twice the paper's.

Built as `examples/fig2_turbulence.py`: [its gallery
page](auto_examples/fig2_turbulence).
