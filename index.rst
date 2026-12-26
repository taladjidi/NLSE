:orphan:

Example gallery
===============

Every script here but the five helpers, ``_output.py``, ``_twa.py``,
``_figures.py``, ``_fluid_time.py`` and ``_held_fluid.py``, is run by the
documentation build, and the figures below are the ones it produced. A script runs again when its source changes, so a figure
can predate the latest change to the NLSE package itself. Each page carries the
source, so the code you read is the code that made the plot. To run a script
alone, keep ``_figures.py`` and ``nature.mplstyle`` beside it.

The benchmark sweeps run over a short range of grid sizes here; run them
yourself and they cover the full range.

They are drawn on a developer's machine, with the backends it has, so a
comparison between backends shows that machine's. Run them on your own
hardware for yours -- the figures say which backends they found.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="alkalichi computes the susceptibility of a hot rubidium vapour; NLSE propagates the beam through it. The same beam crosses the same cell twice. Tier 1 is local: a chi(I) table, ChiTable, applied at each pixel. Tier 2 carries the optically pumped atoms across the beam: NonlocalChi has alkalichi solve chi(x, y) from the whole intensity map once per slab of the cell, at the slab&#x27;s middle. What separates the two curves is that transport.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_alkalichi_vapour_thumb.png
    :alt:

  :doc:`/auto_examples/alkalichi_vapour`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A rubidium vapour from alkalichi</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Every backend available here against a hand-rolled numpy split step, over a range of grid sizes. The figure shows each one&#x27;s execution time: lower is better.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_benchmarks_thumb.png
    :alt:

  :doc:`/auto_examples/benchmarks`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Benchmarking every backend</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A batched parameter turns one run into a sweep, without a Python loop over simulations. Here n2 holds ten values, from -1.6e-9 to -1e-10 m²/W, and one out_field call sends the same Gaussian beam through all ten media. These are the orders of magnitude of a hot rubidium vapour: cnlse runs a measured -6e-10 m²/W.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_broadcasting_thumb.png
    :alt:

  :doc:`/auto_examples/broadcasting`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Many simulations at once</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A callback that records the total power as it goes, and one that moves the step to track the physics.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_callbacks_thumb.png
    :alt:

  :doc:`/auto_examples/callbacks`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Sampling a run, and adapting its step</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A model of the medium writes chi(I) to an .npz; ChiTable.from_npz reads it and NLSE.chi propagates through it, in place of n2, alpha and Isat. Here the model is a two-level atom off resonance, saturable in both its index and its absorption.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_chi_medium_thumb.png
    :alt:

  :doc:`/auto_examples/chi_medium`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A medium given by its susceptibility</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="CNLSE propagates two fields that see each other&#x27;s intensity: here a wide fluid of light and a narrow impurity beam on the other rubidium line, at rest, after Baker-Rasooli et al., in a 10 cm cell. The medium is a saturable Kerr one: a nonlinear index and a saturation intensity. The impurity&#x27;s self-focusing n22 is the one side fluorescence gives on this cell. vortex_shedding sets such a pair in motion, in a model of the vapour itself.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_cnlse_thumb.png
    :alt:

  :doc:`/auto_examples/cnlse`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Two coupled components</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The coupled solver on a line.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_cnlse_1d_thumb.png
    :alt:

  :doc:`/auto_examples/cnlse_1d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Two coupled components in one dimension</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Two halves of one beam stream against each other through a hot rubidium cell and break up into a turbulent fluid of vortices, after Baker-Rasooli et al., &quot;Turbulent dynamics in a two-dimensional paraxial fluid of light&quot;, Phys. Rev. A 108, 063512 (2023).">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_colliding_fluids_turbulence_thumb.png
    :alt:

  :doc:`/auto_examples/colliding_fluids_turbulence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Turbulence of two colliding fluids of light</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Pairs of phonons torn out of the vacuum by a quench of the interactions, after Steinhauer et al., Nat. Commun. 13, 2890 (2022), computed with the truncated Wigner approximation: a batch of noisy realisations run as one simulation.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_cosmological_particle_creation_thumb.png
    :alt:

  :doc:`/auto_examples/cosmological_particle_creation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analogue cosmological particles</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The experiment of cosmological_particle_creation, after Steinhauer et al., Nat. Commun. 13, 2890 (2022), run through the vapour instead of a uniform Kerr medium: the 85Rb cell of the paper&#x27;s Fig. 2 as alkalichi models it. The cell absorbs most of the beam, and while the 100 ns pulse crosses it the atoms are optically pumped and reabsorb the light they scatter, so the medium changes along z with the beam and along the pulse with time.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_cosmological_particle_creation_vapour_thumb.png
    :alt:

  :doc:`/auto_examples/cosmological_particle_creation_vapour`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analogue cosmological particles in a vapour</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="DDGPE adds a drive and a decay, which is what an exciton-polariton fluid needs. A Gaussian pump is turned on over 10 ps and the exciton and cavity populations rise and oscillate toward their driven steady state.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_ddgpe_thumb.png
    :alt:

  :doc:`/auto_examples/ddgpe`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Driven-dissipative polaritons</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A fluid that flows from slower to faster than its own speed of sound has a sonic horizon where the two speeds meet: sound waves downstream of it are swept away and cannot come back, as light cannot leave a black hole. This page makes one in a polariton fluid the way the LKB group does, after Falque et al. [F], Phys. Rev. Lett. 135, 023401 (2025), from the work of K. Falque&#x27;s thesis (Sorbonne Université, 2025).">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_ddgpe_horizon_thumb.png
    :alt:

  :doc:`/auto_examples/ddgpe_horizon`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Sonic horizon in a polariton fluid</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="One Gaussian beam, its lower half tilted by +k_p along x and its upper half by -k_p: two halves of one fluid of light that stream past each other at \pm v, v = k_p/k_0, with a shear layer along y = 0. The medium is a lossy, saturable, defocusing vapour with a weak attractive well at the centre. Twenty-one simulations, one batched run: k_p goes from 0 to twice the 2\pi \times 5\ \mathrm{mm^{-1}} of the problem in Figure 2 of the NLSE paper, which is the middle frame. Each frame is the exit plane of one of them, at 20 cm.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_fig2_turbulence_thumb.png
    :alt:

  :doc:`/auto_examples/fig2_turbulence`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Counter-streaming beams at rising velocity</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The data are the exit intensity of the fluid beam alone in the experiment of Baker-Rasooli et al., Swimming against a superfluid flow: a 20 cm cell of 87Rb at about 150 C. They are a radial profile of two runs; the data file&#x27;s header says how it was reduced.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_fluid_profile_fit_thumb.png
    :alt:

  :doc:`/auto_examples/fluid_profile_fit`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Fitting a fluid of light's exit profile</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A two-dimensional condensate held in a triangular box, then released into a harmonic trap, comes back to its starting shape after half a trap period T: a breather, found by Saint-Jalm et al., Phys. Rev. X 9, 021035 (2019). Halfway there it is a triangle again, larger and upside down, and in between it focuses into a dense star. A disk comes back too, after 2T, nearly so every 2T/7 on the way. Squares, pentagons and hexagons do not.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_gpe_thumb.png
    :alt:

  :doc:`/auto_examples/gpe`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Breathers in a two-dimensional Bose gas: a triangle and a disk</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The soliton family of a 2D superfluid, and the trip along it, after Baker-Rasooli et al., Phys. Rev. Lett. 134, 233401 (2025).">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_jones_roberts_solitons_thumb.png
    :alt:

  :doc:`/auto_examples/jones_roberts_solitons`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Jones-Roberts solitons</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Each vortex of a fluid of light moves with the flow of all the others. On a square lattice whose charges alternate, plus next to minus, these flows cancel at every site: the lattice is at rest, though not stably. Give the same charge to small patches of neighbours instead and their flows add up: the patches turn, shear each other, and the lattice melts.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_melting_lattice_thumb.png
    :alt:

  :doc:`/auto_examples/melting_lattice`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Vortex lattices that melt in a held fluid</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The 2D solver on its own: a beam propagating through a saturable, lossy nonlinear medium.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_nlse_thumb.png
    :alt:

  :doc:`/auto_examples/nlse`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A Gaussian beam in a Kerr medium</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="NLSE_3d adds group velocity dispersion, so a pulse spreads in time as well as space.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_nlse3d_thumb.png
    :alt:

  :doc:`/auto_examples/nlse3d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Three dimensions, with dispersion</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="NLSE_1d propagates the 2D example&#x27;s saturable, lossy beam on a line, with power in W/m, a power per unit length.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_nlse_1d_thumb.png
    :alt:

  :doc:`/auto_examples/nlse_1d`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Propagation in one dimension</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="How much nonlinear phase can the fit page&#x27;s cell, 20 cm of 87Rb, give a beam of 5 W, and at what transmission? The page scans the vapour&#x27;s temperature, the laser&#x27;s detuning and the beam&#x27;s waist, and keeps the front: the points no other beats on both the phase and the transmission.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_nonlinear_phase_front_thumb.png
    :alt:

  :doc:`/auto_examples/nonlinear_phase_front`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">The largest nonlinear phase of a vapour cell</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="nl_length convolves the intensity with a kernel before it reaches the phase.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_nonlocality_thumb.png
    :alt:

  :doc:`/auto_examples/nonlocality`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A non-local interaction</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Launch a fluid of light with noise on it, and two simple theories say what it becomes. If the waves of the noise cross without acting on each other, each keeps the energy it entered with: this is the linear limit, Bogoliubov&#x27;s. If they trade energy for long enough, every wave ends up with the same share: this is the thermal limit. A real fluid lies between the two, and the vapour absorbs it on the way.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_prethermal_fluid_thumb.png
    :alt:

  :doc:`/auto_examples/prethermal_fluid`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A noisy fluid between its linear and thermal limits</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A heavy fluid resting on a light one is unstable, and the fluid of light is no exception: the interface corrugates, the corrugations sharpen into fingers, and the fingers roll up into mushrooms. This page grows seven of them.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_rayleigh_taylor_thumb.png
    :alt:

  :doc:`/auto_examples/rayleigh_taylor`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Rayleigh-Taylor instability</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The two Bogoliubov branches of a binary fluid of light, after Piekarski et al., Phys. Rev. Lett. 134, 223403 (2025).">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_spin_and_density_modes_thumb.png
    :alt:

  :doc:`/auto_examples/spin_and_density_modes`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Spin and density modes</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A beam on the red side of rubidium&#x27;s D2 line is a fluid of light: it lowers its own index, and so pushes itself outwards. Here a hollow beam near the D1 line surrounds it. The hollow beam pumps the atoms it meets out of the ground state that gives the fluid its index. The index falls there, and light keeps away from a lower index: the ring is the wall of a box.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_trapped_fluid_thumb.png
    :alt:

  :doc:`/auto_examples/trapped_fluid`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A fluid held by a ring of light</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Animate a vortex pair precessing around each other.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_vortex_precession_animation_thumb.gif
    :alt:

  :doc:`/auto_examples/vortex_precession_animation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">A precessing vortex pair, animated</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Time a vortex-pair propagation across grid sizes.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_vortex_precession_benchmark_thumb.png
    :alt:

  :doc:`/auto_examples/vortex_precession_benchmark`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Vortex precession, timed across grid sizes</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A mobile impurity in a flowing superfluid of light, after Baker-Rasooli et al., against one tilt scan of the LKB defect experiment, side by side: its fields are read from examples/data.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_vortex_shedding_thumb.png
    :alt:

  :doc:`/auto_examples/vortex_shedding`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Vortex shedding past a mobile impurity</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:

   /auto_examples/alkalichi_vapour
   /auto_examples/benchmarks
   /auto_examples/broadcasting
   /auto_examples/callbacks
   /auto_examples/chi_medium
   /auto_examples/cnlse
   /auto_examples/cnlse_1d
   /auto_examples/colliding_fluids_turbulence
   /auto_examples/cosmological_particle_creation
   /auto_examples/cosmological_particle_creation_vapour
   /auto_examples/ddgpe
   /auto_examples/ddgpe_horizon
   /auto_examples/fig2_turbulence
   /auto_examples/fluid_profile_fit
   /auto_examples/gpe
   /auto_examples/jones_roberts_solitons
   /auto_examples/melting_lattice
   /auto_examples/nlse
   /auto_examples/nlse3d
   /auto_examples/nlse_1d
   /auto_examples/nonlinear_phase_front
   /auto_examples/nonlocality
   /auto_examples/prethermal_fluid
   /auto_examples/rayleigh_taylor
   /auto_examples/spin_and_density_modes
   /auto_examples/trapped_fluid
   /auto_examples/vortex_precession_animation
   /auto_examples/vortex_precession_benchmark
   /auto_examples/vortex_shedding



.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
