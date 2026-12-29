# Changelog

## Unreleased

### Added

- **A gallery page holds a fluid in a ring of light** (`examples/trapped_fluid.py`):
  a hollow D1 beam round a flat-top D2 beam, its Thomas-Fermi profile, and the
  fluid's time against z.
- **A gallery page launches vortex lattices into that fluid**
  (`examples/melting_lattice.py`): their order, vortices and energy spectra as
  they melt into turbulence.
- **A gallery page adds noise to a fluid that nothing holds**
  (`examples/prethermal_fluid.py`): how far it stands from its linear and thermal
  limits along a 20 cm cell, and its coherence beside the measurement of
  arXiv:2203.07399.

### Changed

- **`plot=True` figures follow the style in force.** Their width is a multiple of
  `figure.figsize` (13.2 or 9.8 in by default, 15 or 10 before), units are in
  parentheses, and the Fourier panel is drawn in `inferno`, not a rainbow map.
- **The gallery's figures follow Nature's rules**, checked at the build
  (`docs/figure_rules.py`).
- **A `NonlocalChi` march in a vapour with radiation trapping is 2.2 to 2.8 times
  shorter on an Apple GPU, 6.7 to 9.4 on CUDA**, with alkalichi `2a3f7bd`
  (`uv.lock` pins the later `4ce4573`). At 5 W and 150 °C chi moves by less than
  4e-6 (relative L2), and 2.5 cm on 2048 radii goes from 15.5 to 5.5 s, 5 mm on a
  512² plane from 19.2 to 8.8 s (M3 Max). Rebuild a `TrappedTable` pickled before it.
- **On an Apple GPU `NonlocalChi` solves a radial medium with alkalichi's CPU
  library, not Metal**: with radiation trapping, 2.5 cm in 0.5 mm slabs goes from 3.5
  to 2.1 s on 1024 nodes, 5.5 to 4.1 s on 2048 and 10.5 to 9.7 s on 4096 (M3 Max).
- **Two beams' chi stays on the GPU.** Under a CUPY solver with alkalichi's CUDA
  solve, `NonlocalChi` on a `CNLSE` no longer brings each slab's two maps to the host
  and back.

### Fixed

- **A long `NonlocalChi` march in a cell without a wall no longer turns to NaN
  in silence.** `uv.lock` pins alkalichi `4ce4573` (`15eac4a` in 6.1.0): the
  total population of a velocity class, which chi divides by, drifted from slab
  to slab. alkalichi now brings it back to 1, and raises where it is lost or
  where the intensity is NaN. The same pin makes two-beam slabs converge that
  stopped short of the tolerance under a strong defect.
- `DDGPE.plot_field` draws its window, which is in µm, in µm: the axes read 1000
  times too large, labelled mm.
- `DDGPE` with a one-value `omega` or `detuning` given as an array of ones'
  shape, such as `(1, 1, 1, 1)`, no longer raises `ValueError` on the CPU for a
  batch: the CPU kernels spread the propagator over the field, as numpy does.
- `CNLSE_1d` refusing a batched parameter names the shape it takes, `(count, 1, 1)`,
  not `CNLSE`'s `(count, 1, 1, 1)`, which it refuses too.
- **One value a member may be given as a device array on every backend.** A
  batch whose `n2`, `alpha`, `Isat` or another physical parameter was an OpenCL
  or CuPy array raised at the first step, on every solver, and `DDGPE`'s
  `gamma_in` on MLX too; so did `power`, `power2`, `energy` and the drive's
  frequency. The run now reads such a parameter before the steps and leaves it
  as a NumPy array. A callback may set `omega`, or `DDGPE`'s `gamma`, `gamma2`,
  `gamma_in`, `gamma_r` and `g_r`, to such an array too, and the callbacks after
  it may step with it; setting `omega` to one at every step copies it to the
  host at every step, except on MLX. Assigning `simu.backend`, or a `complex128`
  run that leaves a backend without double precision, keeps the device arrays
  given before it, maps included.

## 6.1.0 — 2026-12-24

Against 6.0.1, the caches and libraries end at: `cpu_blocking.json` version 11
(10 in 6.0.1), `cuda_tuning.json` version 9 (3), `metal_tuning.json` version 7
(5), `cl_tuning.json` version 9, new; `libnlse_cpu` ABI 26 (19) and
`libnlse_metal` ABI 25 (20). Each grid is measured once more, at its first run.

### Added

- **A callback may skip steps.** An optional `steps_ahead(simu, z, i, *args)`
  says how many steps pass before it acts next, and the run may take them in one
  launch ([Callbacks](docs/callbacks.md#skipping-steps-steps_ahead)). `sample`
  and `norm` have it: a run that saves every 100 steps calls back once in 100.
- **`DDGPE.laser_excitation` takes a pump and a probe of any shape that
  broadcasts** to the grid, or to one grid per member: one row, one value.
  Another shape raises a `ValueError` naming both.

### Changed

- **The default splitting is `Splitting.STRANG`** (breaking), on every solver:
  `out_field` and `split_step` took `Splitting.LIE` in 6.0.1. The splitting
  error falls as the step squared instead of the step, so **results change**
  where a call names no splitting. A run whose half steps merge costs what a Lie
  run does. **The others are slower**, the real-space terms applied twice a
  step: a run with a callback, a Rabi coupling or a complex potential, `DDGPE`,
  and a non-local run whose loss saturates or varies over the grid. Where such a
  run is non-local it takes 3 transform pairs a step instead of 2.
  `splitting=Splitting.LIE` gives the old results and cost back
  ([Migration](docs/migration.md#from-601-to-610)).
- **Ctrl-C stops a run without a callback after two steps at the least**, not one:
  `out_field` cuts a run by elapsed time, now after an even number of steps, so
  that a cut does not swap the axes of a step in passes of one axis.
- **The CPU's blocked step frees its increment when a run ends**, as the step of a
  power-of-two grid does: one `complex64` field (128 MiB at 4000²) no longer stays
  held after it.
- **A lossy coupled run converges at its splitting's order.** `CNLSE`,
  `CNLSE_1d` and `DDGPE` solve their real-space step instead of freezing both
  intensities through it, which made Strang and Yoshida first order: 64 steps
  over 1 cm at alpha = 20 and 7 1/m go from 4.1e-3 to 1.0e-5 under Strang and
  from 2.7e-2 to 2.2e-8 under Yoshida. **Results of lossy coupled runs change**,
  towards the exact ones ([Loss and the order of a
  splitting](docs/numerical_methods.md#loss-and-the-order-of-a-splitting)).
  A subclass of `CNLSE` whose real-space step does not compose (two half steps
  are not one step) sets `_lie_step_is_strang_body = False`, as `DDGPE` does;
  `CNLSE` no longer sets it.
- **A local coupled Strang run without a callback, a Rabi coupling or a complex
  potential merges its touching half steps**, as the scalar solvers do: same
  results to round-off, 22 and 24 % less a step on the CPU at 1024² and 2048²
  (M3 Max, `complex64`).
- **A non-local Strang run without a callback takes the time of a Lie run**: its
  touching half steps merge where its loss, if any, neither saturates nor varies
  over the grid. At 2048², `complex64`, one field goes from 1.39 to 0.89 ms a step
  on MLX and 19.7 to 11.0 on the CPU, two fields from 3.9 to 2.2 on MLX, 24.1 to
  13.6 on OpenCL, 41.9 to 23.6 on the CPU (M3 Max) and 19.5 to 11.6 on CUPY (RTX
  3050). One field on OpenCL or CUPY already did, but for an `n2` map ([the
  log](docs/optimization-log.md#a-non-local-strang-run-merges-its-half-steps-2026-12-23)).
- **A lossy step takes less time and is nearer the exact one.** Its decay comes
  from a series, not an iteration, on every backend: at 1024², `complex64`,
  0.710 to 0.639 ms an `NLSE` step on the CPU and 0.113 to 0.105 on OpenCL (M3
  Max), 0.168 to 0.152 on CUPY (RTX 3050). The error of one field's decay at the
  largest step the solvers take falls 40 times; lossy results move by as much
  ([Solving the lossy real-space
  step](docs/optimization-log.md#solving-the-lossy-real-space-step)).
- **MLX steps a plane of powers of two (32 to 4096 points a side) in two passes
  in place** where that is 5% faster: a Kerr Lie step, `complex64`, 0.137 to
  0.107 ms at 1024², 0.84 to 0.40 at 2048² and 4.4 to 2.2 at 4096² (M3 Max); a
  coupled pair 0.36 to 0.24, 2.5 to 1.3 and 11.5 to 5.9 ([A split step in two
  fused passes on
  Metal](docs/optimization-log.md#a-split-step-in-two-fused-passes-on-metal-2026-12-22)).
  Its tuner times each setting over 8 passes, not 2.
- **A local RK4 run on MLX steps a plane of powers of two in passes of one
  axis** where that is 5% faster than the full operator, timed at the first such
  run of a grid and kept: 5.8 to 4.2 ms a step at 2048², 31 to 21 at 4096² and
  5.1 to 3.9 for four fields at 1024² (`complex64`, M3 Max). A lone 1024² plane
  keeps the full operator, 0.98 ms against 1.03. The timing takes 0.8 s at
  1024², 2.3 at 2048² and 8 at 4096², once ([RK4 in passes of one axis on
  Metal](docs/optimization-log.md#rk4-in-passes-of-one-axis-on-metal-2026-12-22)).
- **`NLSE_radial` on MLX steps in libnlse_metal** where that is faster (2048
  nodes, one row: 0.120 to 0.070 ms a Lie step, M3 Max).
- **A non-local `CNLSE` pair on a grid steps in passes of one axis on CUPY and
  OpenCL** where that is 5% faster than cuFFT or VkFFT, timed at the first such
  run of a grid and kept: `complex64`, 256 to 4096 points a side, powers of two,
  a real potential or none, with or without a Rabi coupling. `DDGPE` keeps the
  library's step. A Lie step at 1024², 2048² and 4096²: 2.86 to 0.72 ms, 11.5 to
  3.65 and 55.7 to 20.5 on CUPY, 5.13 to 0.69, 21.6 to 3.50 and 105 to 21.0 on
  OpenCL (RTX 3050) ([Coupled pairs in the fused-axis
  passes](docs/optimization-log.md#coupled-pairs-in-the-fused-axis-passes-2026-12-22)).
- **A long run on CUPY without a callback keeps one CUDA graph** where each cut for
  Ctrl-C captured another, or none. RK4 of 256 lines with their own `n2` takes 3.3
  ms a step instead of 10.3 in 6.0.1, of 128 `CNLSE_1d` pairs 2.45 instead of 3.27
  (400 steps, `complex64`, RTX 3050) ([A paced run keeps its CUDA
  graph](docs/optimization-log.md#a-paced-run-keeps-its-cuda-graph-2026-12-23)).
- **CUPY and OpenCL choose their steps with one tuner**: CUPY now races the
  fused-axis passes against cuFFT's step on grids and coupled pairs too.
- **An RK4 step on CUPY spills fewer registers**: a column kernel that spills more
  than 64 bytes a thread is compiled again for one block a multiprocessor, and the
  build that spills less is kept. 1.49 to 1.29 ms a step at 1024² and 8.48 to 6.46
  at 2048²; 4096² is unresolved (RTX 3050, `complex64`) ([A pass an
  axis, and no potential to test
  for](docs/optimization-log.md#a-pass-an-axis-and-no-potential-to-test-for-2026-12-22)).
- **A run with a potential no longer copies it back to the host**, real or
  complex, for one or several fields or pairs, under a split step or RK4
  (`NLSE_radial` still does). The fixed cost of a call at 2048² with a real
  potential goes from 39 to 22 ms on CUPY and from 38 to 23 on OpenCL; for a
  pair, from 91 to 38 and from 86 to 42; for one field with a complex potential,
  from 79 to 31 and from 83 to 36 (RTX 3050, `complex64`) ([A real potential stays
  on the device](docs/optimization-log.md#a-real-potential-stays-on-the-device-2026-12-22),
  [so do a complex one and RK4's
  limit](docs/optimization-log.md#a-complex-potential-and-rk4s-limit-stay-on-the-device-2026-12-22)).
- **A new step size costs a fraction of what it did.** The propagator is
  multiplied out on the device from one factor per axis, not exponentiated
  over the whole grid on the host: at 2048², `complex64`, 56.7 to 0.32 ms on
  MLX and 59.5 to 9.2 on the CPU (M3 Max), 166 to 1.04 ms on CUPY and 163 to
  18.9 on OpenCL (RTX 3050). An `adapt_delta_z` run gains it at every change.
  A new solver takes 21 ms less at 2048².
- **`adapt_delta_z` reads the field once a call, on the device** (`NLSE_radial`:
  on the host). The peak rate and the energy rates come from one reduction, the
  coupled peak's from another; the RK4 step limit reads the same. A `CNLSE` step
  adapted every step at 1024², `complex64`, takes 1.4 ms instead of 7.3 on MLX,
  1.8 instead of 9.8 on OpenCL and 2.7 instead of 7.7 on the CPU; an `NLSE` one
  0.69 instead of 0.89, 0.76 instead of 1.48 and 1.04 instead of 1.16 (M3 Max).
  Its steps are also longer (next entry): over the same distance `NLSE` is 1.5 to
  2.6 times faster on an RTX 3050 and its Ryzen 3 4100, and `CNLSE` 7.8 to 33
  ([An adapted step reads the field once, on the
  device](docs/optimization-log.md#an-adapted-step-reads-the-field-once-on-the-device-2026-12-22)).
- **`adapt_delta_z_to_error`'s trials and `NonlocalChi`'s carry to a slab's middle
  take the backend's own step**: one error measurement on MLX, `complex64`, 38.7 to
  28.7 ms at 2048² and 4.05 to 3.70 at 1024², but 1.25 to 1.80 at 256² (M3 Max);
  OpenCL and the CPU within 7 % ([A trial steps as a run
  does](docs/optimization-log.md#a-trial-steps-as-a-run-does-2026-12-22)).
- **A split step on a fine grid may be up to 2.5 times longer** (shorter past
  0.93 rad of peak nonlinear phase a step). The stability limit comes from its
  closed form: 2.5 rad a step for the linear phase at the grid's shortest wave
  plus the interaction's at the field's peak, instead of 1 rad for the first
  alone; runs with gain or a drive keep 1. A run whose step that limit sets
  takes fewer steps, and its result moves by its step error (on vortices after
  40 nonlinear lengths 1e-4 becomes 3.6e-4 under Lie, 7.8e-6 becomes 4.1e-5
  under Strang); pass `delta_z` to keep the old step where it was the shorter.
  The threshold of 1.3 to 1.6 rad that 4.1.0 quotes does not reproduce.
- **A short `out_field` call costs less around its steps**: one step at 2048²,
  `complex64`, 16.5 to 3.3 ms on MLX, 25.2 to 7.7 on OpenCL, 22 to 8.6 on the
  CPU (M3 Max). The field is normalized on the backend in one pass, so a
  `complex64` result may differ from 6.0.1's by 1.5e-7 of its peak.
- **Two beams' chi is set on the device under CUPY** (`NonlocalChi`): a run of
  9 slabs solved four times coarser goes from 38.6 to 11.8 s at 2048², 4.6 to
  3.1 at 1024² (RTX 3050, `complex64`). A callback then reads `simu.V` and
  `simu.V2` as CuPy arrays, as with one beam.
- **`NonlocalChi` does a fifth to a third of the host work around a two-beam
  solve**: 125 to 21-36 ms a slab at 2048² (MLX, M3 Max).
- **A vapour run on a grid finer than its medium takes less time on the Mac and the
  CPU** (`NonlocalChi`): the planes it exchanges with alkalichi are transposed over
  threads, to the same bits. At 2048², medium four times coarser, two beams go from
  3.54 to 2.73 s and one from 1.28 to 1.02 on MLX, one from 2.10 to 1.90 on the CPU
  (M3 Max, `complex64`; [the
  log](docs/optimization-log.md#nonlocalchi-turns-its-host-planes-over-threads-2026-12-22)).
- **`import NLSE` takes 0.20 s instead of 0.46** (M3 Max): pyplot loads at the
  first plot, most of SciPy at its first use. A script that relied on it to
  import `matplotlib.pyplot` or `matplotlib.style` has to import them itself.
- **A non-local split step on MLX takes less time**: at 4096², `complex64`, a
  saturable medium, Lie goes from 6.2 to 4.7 ms a step and Strang from 10.2 to 7.1; at
  512² from 0.077 to 0.060 and 0.120 to 0.090. A Lie step of one 1024² or 2048² field
  takes as long as before (M3 Max; [the
  log](docs/optimization-log.md#non-local-steps-in-passes-of-one-axis-on-metal-2026-12-23)).
  The first such run of a grid times its passes, once for the device.
- **OpenCL steps in fused-axis passes on a GPU**, as CUPY does: a complex64
  Lie, Strang or Yoshida step of a line or a grid of 256 to 4096 points per
  axis runs in passes that transform and step at once instead of VkFFT's separate
  transforms: a Lie step goes from 0.632 to 0.146, 3.57 to 0.70 and 19.4 to 3.8 ms
  at 1024², 2048² and 4096² on an RTX 3050, and from 0.216 to 0.100, 1.27 to 0.40
  and 6.57 to 2.15 on an M3 Max. One source serves
  both (`kernels/shared_source/fused_axis.h`, in place of
  `cuda_source/fused_axis.cu`); CUPY's step takes the time it did. The first
  run on a grid measures the passes against VkFFT's step and keeps the faster
  in `cl_tuning.json` (`docs/optimization-log.md`, "Fused-axis passes on
  OpenCL").
- **The CPU split step of a grid of powers of two, 64 points or more a side,
  moves 32 bytes a point instead of 56**, where it beats the unblocked step by
  10 %. `libnlse_cpu` holds the field transformed along x between the steps of a
  run and transforms it with its own kernels; FFTW and the three blocked passes
  keep the other lengths. A Lie step of `complex64` takes 1.85, 9.50 and 43.3 ms
  at 1024², 2048² and 4096² where 6.0.1 takes 4.20, 21.3 and 70.4 (Ryzen 3 4100)
  (`docs/optimization-log.md`, "The CPU split step held in the mixed domain"). A
  run holds one more field, freed at its end.
- **The CPU runs without a callback in calls of about 0.5 s**, 0.1 before, so
  Ctrl-C waits up to that long: a Lie step takes 36.3 ms instead of 44.8 at
  4096² and 8.06 instead of 8.53 at 2048² (Ryzen 3 4100, 8 threads).
- **RK4 on the CPU runs whole in the native library on the same grids**, 232
  bytes a point instead of 624 and no copy a slope, where each parameter has one
  value a field. A step takes 11.2, 49.2 and 270 ms at 1024², 2048² and 4096²
  where 6.0.1 takes 39.7, 193 and 814 (Ryzen 3 4100), and 2.5 and 12.2 ms at
  1024² and 2048² where it takes 6.2 and 32.5 (M3 Max), all `complex64`
  (`docs/optimization-log.md`, "RK4 in the mixed domain on the CPU"). Such a run
  holds four more fields.
- **A run on a grid takes one pass an axis on CUPY and OpenCL**, n + 1 for n
  steps, where that is faster: 0.253 to 0.149 and 1.09 to 0.65 ms
  a step at 1024² and 2048² (CUPY, RTX 3050, `complex64`; OpenCL's times are
  above). Non-local and RK4 runs step so too.
  Passes are built without the tests for a potential, a loss or a saturation the
  medium lacks: a lossless step with no saturation takes 11 to 12 % less
  (OpenCL, M3 Max) (`docs/optimization-log.md`, "A pass an axis, and no
  potential to test for").
- **`CNLSE` and `DDGPE` step in the fused-axis passes on CUPY and OpenCL**, Rabi
  coupling and drive included, where those are faster. A step of a grid pair takes
  1.8, 1.6 and 1.2 times less than with cuFFT at 1024², 2048² and 4096², 2.5, 2.7
  and 2.3 times less than with VkFFT (RTX 3050, `complex64`), and 1.7 and 2.2 times
  less at 1024² and 2048² on an M3 Max, which keeps VkFFT at 4096².
- **OpenCL steps a batch in one launch a kernel, not one a member**, where its
  members share the parameters and the grids.
- **The propagator's grid is built only when something reads it**: three step
  sizes at 4096², `complex64`, on MLX hold 0.4 MiB instead of 512.
  `simu.propagator` reads as before.
- **`NLSE_3d` steps in passes of one axis on CUPY and OpenCL** where the tuner
  finds them faster: `complex64`, a local medium, 64 to 4096 points an axis, in
  powers of two ([Fused-axis passes](docs/backends.md#fused-axis-passes)). Each
  volume is measured once. OpenCL on an M3 Max, Lie: 0.451 → 0.173 ms a step at
  128³, 6.48 → 1.70 at 256³; with a callback 0.503 → 0.263 and 8.61 → 4.72.
  On an RTX 3050: 1.30 → 0.38 and 10.7 → 2.7 on CUPY, 1.49 → 0.37 and 13.2 → 2.6
  on OpenCL.
- **A 1D run takes many steps in one launch on CUPY and OpenCL**, up to 64
  linear sub-steps (`NLSE_1d`, `CNLSE_1d` and batches of them, complex64, 256
  to 4096 points): the lines stay in the GPU's local memory between steps. A
  Strang step of one field goes
  from 3.49 to 2.18 us for one line of 256 points, 11.1 to 7.5 for 64 of 1024
  and 295 to 262 for 512 of 4096; one line of 4096 gains nothing (CUPY, RTX
  3050); pairs are not timed. The field is the same bit for bit.
- **`NLSE_1d` and `CNLSE_1d` on the CPU take each line through a whole run on one
  thread**, on a power of two points from 64, split step.
  Fewer lines than threads are raced against the usual step, once, at their first
  run. A step of 1024 points takes 2.6 µs instead of 25 for one line and 18 instead
  of 149 for 64 (M3 Max, `complex64`; `docs/optimization-log.md`, "A line stays in
  its core").
- **The phase-front example's scan runs its points side by side on Metal**
  (`examples/nonlinear_phase_front.py`, `SCAN_THREADS = 4`; serial on CPU,
  where four attempts oversubscribe FFTW's and alkalichi's thread pools, and on
  CuPy, whose workers have no stream).
- **`NonlocalChi` takes `n_threads`** for alkalichi's `chi_map` and `chi_maps`
  solves (one beam and two), defaulting to alkalichi's own.
- **`NonlocalChi` no longer solves chi under a beam that is gone.** A slab
  whose power is under 1e-12 of its batch member's at the run's start takes
  chi(0), the linear medium, without a `chi_map` call (two beams: only
  when both lines are). The phase-front page's march at -0.25 GHz, dark from
  slab 39 of 98, takes 3.7 s instead of 10.8 s with the CUDA solve and 14.5 s
  instead of 70 s with the CPU solve (Ryzen 3 4100, RTX 3050), its numbers
  unchanged; a march lit to the exit costs the same
  (`docs/optimization-log.md`, "NonlocalChi leaves dark slabs unsolved").

### Fixed

- **The time axis of `NLSE_3d` is periodic, as the transform takes it**: its step
  is `window / NZ`, where 6.0.1 put a point on both ends of the window
  (`window / (NZ - 1)`). Times and frequencies were off by one part in `NZ`:
  **results of `NLSE_3d` change** by about that much. `T` and `TT` are `float32`,
  as `X` and `Y` are: a field built from `TT` alone is now `complex64`, where it
  was `complex128`.
- **A potential without the component axis runs on a coupled pair**: `(1, NY, NX)`
  on a single pair, and `(3, 1, NY, NX)` under RK4 on a (2, 3) batch of them,
  raised a `ValueError`. So does a gridded `n2`, `alpha` or `Isat` of shape
  `(1, NY, NX)` on a single pair, which raised on OpenCL.
- **A transposed device array given as a potential or as a gridded `n2`, `alpha`
  or `Isat` is read in its logical order.** `V.T` on OpenCL was read as `V`,
  without an error, in 6.0.1 too: **results of such runs change**. Host arrays
  were never affected.
- **`nl_length` set by a callback applies from the next step on every backend**:
  MLX and the fused passes of CUPY and OpenCL kept the run's first one.
- **A propagator or an `omega` assigned in a callback is stepped with from the
  next step on**: every backend kept the run's first propagator until a callback
  returned a new step, MLX and OpenCL its first `omega`.
- **The step limit counts the Rabi coupling.** With `omega` three times the
  grid's fastest dispersion rate `CNLSE` was unstable at its own default step.
  `DDGPE` counts it too: its default step goes from 0.176 to 0.070 ps at a
  detuning of 5.11 and a coupling of 7.75 /ps. A run with a negative `delta_z`
  counts its loss as gain.
- **A batch of `DDGPE` runs with one `detuning` or one `omega` a member keeps
  its phase on MLX.** The pump's frequency went to the device as float32: the
  members were 1.7 and 2.3 mrad off after 20 ps, growing with time, in 6.0.1
  too; **results of such runs change**.
- **Assigning `detuning` to a built `DDGPE` takes effect**: it was ignored;
  during a run it raises.
- **A linear operator given as one row or one column is broadcast over the
  grid**: it raised on the CPU, and gave a field 22 to 32 % off on OpenCL and
  2 % off on MLX.
- **A failed Metal command buffer raises `NLSE.backends.DeviceError`** (not a
  `RuntimeError`) instead of returning a wrong field.
- **The solved lossy step adds its change too**, on every backend, so a lossy
  `complex64` field no longer drifts from that rounding.
- **A process forked while a thread steps an `NLSE_radial` on the CPU can step
  in the child.** The matrix product held a lock across its passes, which the
  child inherited locked; each calling thread now has its own scratch, kept
  until it exits (about 70 MiB at 4096 nodes in `complex128`).
- **The Fourier panel of `plot_field` is labelled as the amplitude it draws**,
  not an intensity.
- **A `complex64` field no longer drifts in amplitude on the GPU backends.**
  The rotation by the nonlinear phase, the Rabi turn and the chi(I) step add
  the field's change instead of multiplying by `cos + i sin`, whose cosine
  rounds near 1: over 2000 lossless steps on Metal the amplitude's mean error
  goes from 3e-5 to 5e-8 (`docs/optimization-log.md`, "The rotation adds its
  change"). MLX's fallback graph pays up to 12% of a lossless step for it.
- **A called-back MLX run no longer keeps every step's graph.** With a
  callback that does not read the field, 20000 steps at 256² peaked 811 MiB
  above the warm-up; the field's evaluation now starts every 16 runs (88 MiB).
- **`NonlocalChi` no longer takes an unsolved slab for a converged one where
  the beam is absorbed.** `uv.lock` pins alkalichi `15eac4a` (`8e939f0` in
  6.0.1): on a slab whose drive is tiny
  (down to 1e-19 in a dark march) the float32 residual of its Metal plane
  and CUDA solves underflowed to 0 and was accepted, returning the thermal
  populations' chi. A table at a new shape also compiles 2 kernels instead
  of 26 (0.218 to 0.018 s a scan point); the graded velocity mesh and the
  CUDA solve's coarse block land in the same pin, and so does a large plane
  slab solved on the window's pixels alone on the CPU and CUDA (alkalichi's
  timing, two beams at 256², M3 Max, CPU: 887 to 682 ms a marched slab) and a
  host intensity averaged over strided views (alkalichi's timing, turned
  2048² `float64` four times coarser: 61.5 to 5.3 ms on the M3 Max).
- **The vapour's velocity mesh is smaller near resonance**, in the same pin: 34 to
  89 classes instead of 42 to 119 between -1.5 and +1.5 GHz at 150 °C, and a
  marched slab 17 to 36% faster (alkalichi's timing, 256², RTX 3050). chi moves
  by up to 1e-5 of its saturable part there. The first slab of a one-beam medium
  solved on its window takes 380 ms instead of 730 (same card) and 142 instead of
  183 (M3 Max, CPU). A `TrappedTable` pickled with an earlier alkalichi must be
  rebuilt: its trapping-rate axis changed.
- **`NonlocalChi` under CUPY no longer raises at the first slab.** It took a
  `TypeError` on a window-sized CuPy intensity in 6.0.0 and 6.0.1: alkalichi
  `5844853` reads a device intensity through `ak_cuda_copy` instead of
  `np.asarray`, one host copy of the window per slab.
- **A thread may be the first to use MLX kernels that another one loaded.**
  Python aborted: `There is no Stream(gpu, 0) in current thread`.
- **Two threads may run solvers on the OpenCL or the CUPY backend at once.**
  They shared kernel objects and FFT plans whose arguments and buffers one run
  writes and the other reads: a split step could return a wrong field, RK4
  could crash Python. Every OpenCL launch now holds one lock; CUPY takes one
  run at a time.
- **`copy.deepcopy` of a solver works on every backend**, after a run too: it
  raised a `TypeError` or `ValueError` once a CPU run had built its plans. The
  copy shares the backend and builds its own plans and propagators.
- **A hand RK4 step after a run takes a field of another shape or dtype**: it
  raised a `ValueError` on the run's scratch buffers.
- **A radial step that runs out of memory raises `MemoryError`** on the CPU, not
  a `RuntimeError` about the thread pool.
- **A row or a column given as a potential on the device steps in passes on
  OpenCL**, as on CUPY: it kept the run on VkFFT's step.

## 6.0.1 — 2026-12-18

### Added

- **Example: the largest nonlinear phase of a vapour cell.**
  `examples/nonlinear_phase_front.py` scans the temperature, the detuning and
  the waist of a 5 W beam in a one-beam alkalichi vapour, marched by
  `NLSE_radial` through `NonlocalChi`, and shows the front of the on-axis
  nonlinear phase against the transmission, and the power and the phase along
  the cell for points of equal phase and different transmission.

### Fixed

- **CUDA: a failed step capture no longer poisons the device.** The CUDA
  tuner's timed step ends its CUDA graph capture on every path, so a step
  that raises while captured leaves later synchronizing calls working.
- **Metal tuning is settled once a process.** The Metal step's tuned
  settings are measured or read from the cache once per cache directory and
  grid in a process, not on every solver.

## 6.0.0 — 2026-12-13

The performance-critical code moves to compiled libraries, one part at a
time, with Python as the interface. The solvers' API changes in one place:
`splitting` and `method` take enum members, not strings.

Against 5.0.0, the caches and libraries end at: `cpu_blocking.json` version 10
(3 in 5.0.0); `cuda_tuning.json` version 3 and `metal_tuning.json` version 5,
both new; `libnlse_cpu` ABI 19 and `libnlse_metal` ABI 20, both new. The
intermediate versions the entries below name were never released.

### Changed (breaking)

- **NLSE has no vortex code.** Detection and classification of vortices
  live in [PhaseUtils](https://taladjidi.github.io/PhaseUtils/)
  (`PhaseUtils.vortices`): the examples and the callbacks page call it, the
  `docs` dependency group installs it, and NLSE itself does not import it.
- **`DDGPE`'s drive is second order: half before each step, half after.**
  `out_field` splits the pump and probe as Strang splits a step,
  `D(dt/2) S(dt) D(dt/2)`, in place of one add after each step: a driven
  Strang run's error now falls by 4 per halving of `dt` (2 before), and every
  driven run's output changes; an undriven one keeps its bits. The
  `laser_excitation` callable keeps its signature and adds what falls over
  `simu._current_delta_z` ending at `t`, but is now called twice per step,
  over each half, `t` at the half's end; callbacks see the field after the
  second half. A run with a callback of its own pays one more add per step.
  A drive-only run's drive goes to the stepper on every backend (it was MLX's
  only); on CUPY it steps on cuFFT, not the fused-axis passes.
- **`DDGPE.laser_excitation`'s spatial profiles are fixed for a run.**
  `out_field` sends them to the device once per run, also beside a callback of
  your own (it sent them at every step there, in case the callback had changed
  one), and holds the NumPy arrays read-only until the run ends: a callback
  that writes to one now raises NumPy's read-only `ValueError`. A drive that
  changes in space during a run is a `laser_excitation` of your own. CUPY
  (RTX 3050), 1024² with a no-op callback: 2.81 → 1.54 ms per step. A batch
  driven at one rate per member is scaled on the device too: it took
  `profile * rate` on the host and sent a grid per member at every half step.
- **A solver's grid is read-only once built.** Assigning `NX`, `NY` or
  `window` (and `NLSE_3d`'s `NZ` and `window_t`) raises `AttributeError`:
  it used to leave the coordinates, wavenumbers and cached operators on the
  old grid. Build a new solver for a new grid. `window` is now a tuple, so
  `simu.window[0] = ...` raises `TypeError`, and editing the list a solver
  was built from no longer reaches it; `to_dict` returns the tuple.
- `splitting="RK4"` is no longer accepted; pass `method=Method.RK4`.
- `libnlse_metal`'s ABI is 12: `nlse_metal_run`, the library's own command
  queue and `queue_depth` are gone; the Metal step runs only through the MLX
  extension `_nlse_mlx`. `metal_tuning.json` moves to version 3, so each grid
  is tuned once more.
- `libnlse_metal`'s ABI is 13: `nlse_metal_run_params` ends with the chi
  fields (`chi` to `chi_peak`), and `_nlse_mlx.run` takes the chi arrays and
  returns a list. A chi table now steps inside the native Metal step on MLX
  (kernels.metal's `chi_step`, rendered from `chi_medium.h`) rather than in
  MLX kernels between FFTs; the peak intensity comes back with the field.
- `libnlse_metal`'s ABI is 14: `nlse_metal_run_params` gains `serial`, after
  `linear`: a nonzero serial promises that every run of it binds the same,
  unchanged propagators, which a lone plane's convolution kernels are filled
  from; 0, the default of `metal_step.run_params`, keeps the separable step.
  `metal_step.new_serial` returns one no earlier call returned.
  `metal_tuning.json` moves to version 4, a lone plane's grid being measured
  on its convolution, so each grid is tuned once more.
- `libnlse_cpu`'s ABI is 10: `nlse_cpu_reservoir_step_c64` and
  `nlse_cpu_reservoir_step_c128` are new, the DDGPE reservoir's exact
  sub-flow at each point, in double at either width.
- **A complex64 linear step adds its change to the field, on every backend.**
  The split step computes `A + ifft((P - 1) fft(A))` in place of
  `ifft(P fft(A))`, so the FFT round trip rounds the small change, not the
  whole field. A plane wave's phase after 10^4 steps over one Rayleigh length
  (M3 Max; CUDA on an RTX 3050):

  | backend | grid | before, rad | after, rad |
  |---|---|---|---|
  | CPU | 128² | 1.4e-4 (unblocked), 3.5e-4 (blocked) | 2.6e-6 |
  | OpenCL | 256² | 6.2e-4 | 2.3e-6 |
  | MLX | 128² | 7.8e-4 (native), 4.0e-4 (graph) | 1.7e-6, 1.8e-6 |
  | CUDA | 128², 256² | 5.4e-4 to 8.8e-4 | 2.1e-6 to 2.6e-6 |

  complex128 is unchanged, bit for bit (CPU, OpenCL on PoCL 7.1, CUDA), and
  RK4 keeps the product. The complex64 propagator a solver builds
  (`propagator`, and the separable factors) is now `P - 1`, from `expm1` in
  double, so a propagator assigned by hand, or passed to `split_step`, or
  returned by a subclass's `_build_propagator`, is read as `P - 1`: a P there
  comes out about doubled, with no error. Migrate by passing `P - 1` built in
  complex128: `np.expm1(exponent.astype(np.complex128)).astype(np.complex64)`,
  not `np.exp(exponent) - 1`. What a step costs (docs/optimization-log.md has
  the tables):
  - CPU: one more pass over the field, up to 1.16x main's step at 2048² (M3
    Max), and a field-sized buffer per grid (a batch's size unblocked).
  - OpenCL: up to +24 % a step (2048² Lie: 0.997 to 1.239 ms) and a
    field-sized buffer for each of the last two shapes stepped.
  - MLX: 0.76x main's step at 2048² x 8, 1.40x at 2048² x 1; the native
    context holds one more field of the batch (32 MiB at 2048²).
  - CUDA: +7 to +22 % a step on the RTX 3050 (1024² to 4096², batch 1 and
    8), and one field-sized buffer per cuFFT plan, freed when the run ends.

  `libnlse_cpu`'s ABI is 13: `nlse_cpu_blocked_step_c64` and `_c128` take
  `increment` and `offset` after `potential`; `nlse_cpu_linear_increment_c64`
  and `nlse_cpu_blocked_linear_c64` and `_c128` are new. `libnlse_metal`'s ABI
  is 17: `nlse_metal_offsets`, `nlse_metal_profile` and
  `nlse_metal_transform_uploads` are new, and the separable propagator reads
  `(rows[y] + offsets[x]) * columns[x]`. `cpu_blocking.json` moves to version
  10, the Metal tuning cache to 5 and `cuda_tuning.json` to 3, so each grid is
  tuned once more.
- **A coupled or batched 2D run on CPU takes its linear step in the blocked
  passes** (`nlse_cpu_blocked_linear_c64` and `_c128`), plane by plane:
  `CNLSE` steps 1.26 to 2.21 times faster on an M3 Max and 1.50 to 2.39 times
  on a Ryzen 3 4100 (1024² to 4096²). Such a run now tunes its grid on its
  first run, as a scalar 2D run did (0.26 s of a 0.37 s 256² `CNLSE` run on a
  fresh cache); `NLSE_CPU_BLOCKING=0` skips it, and the blocking with it.
- **`splitting` and `method` take `Splitting` and `Method` members, not
  strings.** `out_field` and `split_step` (`NLSE`'s and `CNLSE`'s) raise
  `TypeError` for anything else, a member's value included, and name the
  members. Migrate with `from NLSE import Method, Splitting`, then
  `splitting="strang"` becomes `splitting=Splitting.STRANG` and `method="RK4"`
  becomes `method=Method.RK4`. An unknown `method` used to run split-step under
  the name it was given. `out_field` now steps through the private
  `_split_step`, so a subclass that overrides `split_step` no longer changes a
  run.
- **`DDGPE.add_noise` draws from the solver's own generator, seeded by
  `DDGPE.seed(seed)`.** `np.random.seed`, `cupy.random.seed` and
  `mx.random.seed` no longer reach the noise, and an unseeded solver takes its
  key from the operating system. The generator is Philox4x32-10 with a
  Box-Muller transform, run where the field is on every backend (in
  `libnlse_cpu` on CPU), so one seed gives the same noise, bit for bit, on CPU,
  CL, CUDA and MLX and across a switch of backend. The normals are float32,
  added in double to a complex128 field, and stop at 5.77 sigma. One
  `add_noise` call takes one draw for the whole field, each batch member on
  its own range of counters, so a batch member's noise is not that of a solo
  run with the same seed. The bits are the same on every backend for one field
  shape and dtype; complex64 and complex128 draw the same normals but differ
  in the add. `libnlse_cpu`'s ABI is 7:
  `nlse_cpu_add_noise_c64` and `nlse_cpu_add_noise_c128` are new. One
  `add_noise` call on a complex64 field, 1024² batch 1 to 2048² batch 4: CPU
  53.5-838 ms to 0.82-12.0 ms and CL 55.1-835 ms to 0.97-6.17 ms on an M3
  Max, MLX 1.28-26.8 ms to 0.31-1.74 ms, CUDA 4.54-71.9 ms to 0.25-2.67 ms on
  an RTX 3050 (docs/optimization-log.md, *DDGPE noise on the device*).
- **A source install needs a C++20 compiler and CMake.** The package builds
  with scikit-build-core, which compiles `native/` into `NLSE/_lib/`; it
  fetches CMake and Ninja itself when the machine has none recent enough.
  The Linux wheel serves every Python; macOS has one wheel per Python, as it
  carries the `_nlse_mlx` extension. See [Installation](docs/installation.md).
- **Windows is not supported yet.** Its classifier and its CI jobs are gone
  until the native library builds there.
- **`NLSE_FUSE_PROPAGATOR` is gone.** CUPY folds the propagator and the
  nonlinear step into its cuFFT callbacks wherever cuFFT takes them, and
  runs them as kernels of their own where it refuses; nothing switches the
  callbacks off.
- **`backend="auto"` and its benchmark are gone.** A solver's
  `backend="auto"`, `get_backend("auto")` and `NLSE_BACKEND=auto` raise
  `ValueError` naming the four backends. With them go the module
  `NLSE.backends.benchmark` (`get_fastest_backend`, `BackendResult`,
  `BenchmarkResults`), `NLSE.backends.get_optimal_backend`,
  `NLSE.utils.get_benchmark_cache_path`, `NLSE_FORCE_BENCHMARK` and the cache
  `fft_benchmark.json`, which nothing reads any more. The default backend is
  unchanged: CuPy, then MLX, then the CPU, whichever is installed. `get_backend`,
  `backends_by_speed` and `fastest_backend_supporting` lose their `grid_size`
  argument: `backends_by_speed()` is the installed backends in the fixed order
  CUPY, MLX, CL, CPU, a prior and not a measurement.
- **`out_field` is quiet by default.** `verbose` defaults to `False` on
  `NLSE.out_field` and `DDGPE.out_field`; pass `verbose=True` for the line
  giving the time the run took.
- **The `evaluate_delta_n` callback is gone.** The index change is
  `n2 * I / (1 + I / I_sat)` with `I = c * epsilon_0 / 2 * abs(E)**2`, from the
  fields `sample` keeps.
- **The solver classes no longer carry `__CUPY_AVAILABLE__`,
  `__PYOPENCL_AVAILABLE__` and `__MLX_AVAILABLE__`.** Ask
  `NLSE.backends.list_available_backends()`.
- **Seven helpers nothing outside their module read are private:**
  `NLSE.kernels.batching._is_batched_param`, `NLSE.kernels.chi._numpy_dtype`,
  `NLSE.solvers.units._to_unit` and `_sequence_to_units`,
  `NLSE._native._override_dir`, `_missing_hint` and `_open_library`.
- **Kernels nothing called are removed:** `rk4_rhs_coupled_fused` on CUPY
  and OpenCL, with the `coupled_rk4_nl_rhs_c` kernel it launched; neither
  backend declares `has_fused_coupled_rk4_rhs` any more. The whole-stage
  kernel always ran in its place. MLX's `apply_propagator` goes too: MLX
  multiplies by the propagator inside `linear_step`.
- **`NLSE.kernels_cpu`, `NLSE.kernels_gpu` and `NLSE.kernels_cl` are
  removed.** These aliases of `NLSE.kernels.cpu`, `NLSE.kernels.cupy` and
  `NLSE.kernels.cl` made `import NLSE` load the OpenCL and CuPy kernel
  modules whether a run used them or not. Import `NLSE.kernels.cpu` or
  `NLSE.kernels.cl`, or take `get_backend(name).kernels`; CUPY's kernels are
  `get_backend("CUPY").kernels`, a `NLSE.kernels.cupy_kernels.CUDAKernels`,
  as `NLSE.kernels.cupy` is gone (below).
- **`NLSE.kernels.cupy` is removed, and CUPY runs a batch through its CUDA
  kernels, one launch per member,** as OpenCL does, keeping the batched
  parameters on the host. The module held the `cupy.fuse` twins of the
  kernels that served batches; take `get_backend("CUPY").kernels`. Where a
  batch splits into launches, those kernels raise `ValueError` on a field
  argument that is not C-contiguous; `out_field` passes contiguous arrays
  only. Per step on an RTX 3050, complex64, one `n2` per member, batches of
  4 to 16: a Lie split step is 2.87 to 3.12x faster at 1024² and 2048² and
  2.59x at 4096² (batch of 4), RK4 1.45 to 1.46x (1.37x at 4096²), `CNLSE`
  Lie 2.30 to 2.36x (1.94x for 16 at 2048², under 41% scatter). Results
  move by single-precision round-off, 1.4e-5 of the peak at most. Figures
  in `docs/optimization-log.md`.

- **numba is no longer a dependency: the CPU blocked split step runs in
  `libnlse_cpu`,** on the native pool, rows, column bands and nonlinear step
  in C++. `NUMBA_NUM_THREADS` no longer caps it; it runs on the pool
  `NLSE_CPU_THREADS` sizes. `NLSE.kernels.cpu_blocked.BlockedStep` takes a
  `tile`, one of `TILES`. `cpu_blocking.json` moved to version 8: its key ends
  with the pool's size and FFTW's version (`.../complex64/16/fftw-3.3.11-neon`)
  instead of scipy's and numba's releases and names the processor as the
  system does, and an entry keeps the `tile` the tuner chose. A file of an
  older version is measured again, and FFTW's wisdom files, which take the
  same processor name, are planned again once. `libnlse_cpu`'s ABI is 6: the
  four span exports are gone; `nlse_cpu_blocked_step_c64`,
  `nlse_cpu_blocked_step_c128`, `nlse_cpu_fma_probe` and
  `nlse_cpu_fma_probe_floats` are new, and a null array or a bad size
  returns `NLSE_CPU_BAD_ARGUMENT` (-2), a failed transform
  `NLSE_CPU_TRANSFORM_FAILED` (-3).
  `benchmarks/roofline.py` measures the CPU's ceilings through `libnlse_cpu`.
- **A list is no longer accepted for a physical parameter.** `n2`, `V`, `alpha`,
  `I_sat`, and on the coupled solvers `n12`, `n22`, `alpha2`, `I_sat2` and
  `omega`, given a list or tuple, raise `TypeError` naming the parameter when
  `out_field` runs (`DDGPE` already in its constructor). Pass a numpy or
  backend array, or a scalar.
- **`NLSE_1d` and `CNLSE_1d` hold their line alone.** They built the 2D grid
  of `NLSE` at its default `NY` of 1024: `XX`, `YY` (float32) and `Kxx`,
  `Kyy` (float64), 24 bytes per point and row, so a line of 2^20 points held
  24 GiB and crashed a 16 GB machine. A line now holds `X`, `delta_X` and
  `Kx`, and `NY` is 1; `Y`, `delta_Y`, `Ky`, `XX`, `YY`, `Kxx` and `Kyy` are
  gone from the 1D solvers, which never used them (`X` and `Kx` are the same
  coordinates on the line's own shape). Building a line of 2^20 points on an
  M3 Max (macOS, CPU backend) went from a 22.7 GiB peak RSS in 1.8 s to
  146 MiB, 28 MiB over the import, in 3 ms.

### Added

- **`NLSE_radial`: a cylindrically symmetric beam on its radius.** `NLSE_1d`'s
  arguments, `window` the disc's diameter and `power` the whole beam's in W, on the
  nodes of the order-0 quasi-discrete Hankel transform, alkalichi's radial grid to the
  bit. The transform is a product with a dense matrix on every backend: `libnlse_cpu`'s,
  in tiles of T packed once, a batch taken 32 row groups at a time on a scratch the node
  count bounds (bits independent of the thread count and of the batch; its ABI is 17), a
  shared OpenCL/CUDA kernel, MLX's matrix product. `NonlocalChi` runs a one-beam
  alkalichi medium on it and refuses a two-beam one. [How to propagate a round beam on
  its radius](docs/how-to/radial-solver.md).
- **Example: a fit to a measured profile.** `examples/fluid_profile_fit.py`
  fits the power, waist and temperature of a one-beam alkalichi vapour,
  marched by `NLSE_radial` through `NonlocalChi`, to the measured exit
  profile of the fluid of [arXiv:2512.09028](https://arxiv.org/abs/2512.09028)
  (`examples/data/fluid_exit_profiles.csv`), at two detunings that fit alike.
- **A medium on the grid: `alpha`, `n2` and `Isat` broadcast against the
  field.** Leading axes are a batch, trailing ones the grid, `(NX,)` a profile
  along x; the coupled solvers take `alpha2`, `n12`, `n21`, `n22` (`g2` on
  `DDGPE`) and `Isat2` the same way, a grid per component as each component's
  own parameter. The CPU, OpenCL and CUDA step such a medium with grid twins
  of their nonlinear kernels (`libnlse_cpu`'s ABI is 15), except where
  CUPY's fused-axis passes take the step (local, complex64, split step):
  `line_pass` reads it from maps, one a term, at 1.08 to 1.2 times a scalar
  step on an RTX 3050 where the twins cost 2.1 to 2.6. The native Metal
  step reads it from maps, one a term (`libnlse_metal`'s ABI is 20), and a
  grid `omega` steps on MLX's graph. A scalar or per-member run launches
  the kernels it did, and the
  step-size bound takes `Isat`'s maximum over the grid. `I_sat` is restored
  when a run ends, as `n2` and `alpha` are: a callback's assignment does not
  outlive the run.
- **The turbulence of two colliding fluids of light, as a gallery page.**
  `examples/colliding_fluids_turbulence.py` rebuilds Baker-Rasooli et al.,
  Phys. Rev. A 108, 063512 (2023), in the thesis's saturable medium: twenty
  realizations at tau = 30, 85, 140, 169 and 200, the exit's density and
  phase, the density and incompressible spectra, and the vortices' dipoles
  and clusters from PhaseUtils. It asserts the solve at tau = 0 against the Faddeeva
  closed form, the spectra against Bradley and Anderson's vortex, and the
  paper's k^-3 and pair over single ratio, and lists what it does not
  reproduce. `cached_run` and `cache_path` move from the vortex shedding page
  to `examples/_output.py`, with the same cache keys.

- **`CNLSE.n21`.** The second equation's cross index in m^2/W, apart from
  `n12` in the first's: component 2 gains `k2 * n21 * I1`. `None`, the default,
  follows `n12`, so a run that never sets it keeps its bits. It is batchable
  and in `to_dict`; `DDGPE` and `CNLSE_1d` take it too.
- **`CNLSE.V2` and `CNLSE.set_medium(V, V2)`.** A potential of the second
  component's own, scaled by `k2 / 2`; `None`, the default, follows `V`, each
  component at its own k as before. `set_medium(V)` alone sets `V2` back to
  `None`. `to_dict` carries `"V2"`.
- **A two-beam `NonlocalChi`.** alkalichi's `two_beam_medium` (a D2 fluid and a
  D1 defect in one cell) runs in a `CNLSE`, the fluid the first component and
  the defect the second, with `k2` at D1: each slab sets `V` and `V2` from the
  two intensities, solved as one beam's is (alkalichi's Metal or CUDA solve
  where built, else the CPU's), from the host on every backend. Any other
  solver, a medium of the component's own (`n12`, `n21`, `n22`, `alpha2`,
  `I_sat2`), a potential or a wavelength off the table's is refused. It needs
  alkalichi at `7895d6d` or later (`chi_maps`' Metal and CUDA methods);
  `uv.lock` pins `75c5cd8` (`e13af42`, `5ba9511` and `0581e1f` before): with
  it `examples/alkalichi_vapour.py`'s tier 2 transmits 0.721 (0.701 at
  `0581e1f`) and `examples/cosmological_particle_creation_vapour.py`'s frozen
  index change is -3.11e-6 (-2.70e-6), both as since `5ba9511`. At `75c5cd8` a
  beam far below the table's first node gets a response linear in its
  intensity (alkalichi's float64 drive table).
- **`NonlocalChi(medium, slab_length, undersampling=f, restriction="sampled")`**
  for two beams: the
  medium stays on the solver's grid, alkalichi solves the populations on
  every f-th point and reads both chi out on the grid (`chi_maps`'
  `undersampling`, alkalichi `0999e58`). `f` divides
  `NX` and `NY`; one beam keeps its coarser medium grid and refuses the
  option. At 2048² with `f = 4` alkalichi's Metal solve takes 0.22 s a warm
  slab and its readout 0.05 s (M3 Max, alkalichi's measurement).
  `restriction="averaged"` (alkalichi `a995407`, which `uv.lock` now pins)
  solves the coarse medium on the
  intensities' average about each point: a beam about one coarse pixel wide
  then keeps its place through a propagation. One beam takes the name and
  ignores it.
- **`NLSE.lkb`.** A matplotlib style with the group's colour and marker cycle,
  which every gallery example loads.
- **`simu.to_numpy(array)`.** A NumPy copy of a field on any backend, for a
  callback's `A` and for the result of a run given a device array:
  `np.asarray` raises on a CuPy array and wraps a PyOpenCL one as an object
  array. The examples used the private `simu._backend.to_numpy`.

- **`DDGPE`'s dark exciton reservoir.** Three arguments, each one value or
  one per member: `gamma_in` (1/ps) feeds a reservoir density `n` from both
  components, a density loss of each; `gamma_r` (1/ps) is its decay and `g_r`
  (rad·µm²/ps) the exciton shift per unit density. All default to 0, which
  keeps every run's bits. The state is `simu.reservoir`, in 1/µm²: a run
  starts from it (zeros if None and `gamma_in` is not 0), holds it on the
  device, where callbacks read it, and leaves it as a NumPy array the next
  run continues from. Each step applies the reservoir's flow exactly, from
  one 3×3 matrix exponential per step size: after the step under Lie, in
  halves around it under Strang and Yoshida. `add_noise` counts `gamma_in`
  in each component's loss. A run with the reservoir on steps on the host
  path, not MLX's native Metal step or CUPY's fused-axis passes, and
  `split_step` outside `out_field` refuses it.
- **[Migrate from LKB's ddGPE](docs/how-to/migrate_from_ddgpe.ipynb).** A
  how-to page that maps ddGPE's parameters onto `DDGPE`'s, runs their
  Example 2 on a 64 × 64 grid and checks it against the states their code
  wrote at commit 1b880df (`docs/how-to/data/`), within 2%.
- **A medium given by its susceptibility, `NLSE.chi`.** A `ChiTable` of
  chi(I) on log-spaced intensities, from arrays (`ChiTable.from_arrays`) or a
  model's `.npz` (`ChiTable.from_npz`: `intensity`, `chi`, `chi_zero`,
  `wavelength`), replaces `n2`, `alpha` and `Isat` in `NLSE` and `NLSE_1d`.
  Each pixel steps `dI/dz = -k Im chi I` and `dphi/dz = k/2 Re chi` by RK4 in
  `ln I`, in one native kernel per backend (CUDA, OpenCL and Metal from
  `kernels/shared_source/chi_medium.h`, the CPU's in SIMD on each ISA), in
  the field's precision. The
  table is resampled by PCHIP to 512 points a decade, which keeps it within
  pi/5000 rad of a 1024-point one over 0.2 m of an alkali vapour (measured
  2.8e-4 rad), and refuses gain it would add. One table row per member steps a
  batch; a field with no batch is spread over the table's, and a one-row
  table steps any batch. Example: `examples/chi_medium.py`.
- **`NLSE.set_medium(V)`** sets the potential beside a chi table; a callback
  may call it between steps.
- **`NonlocalChi(medium, slab_length).out_field(simu, E_in, z, ...)`** runs
  `simu.out_field` in alkalichi's tier-2 nonlocal chi(x, y): one `chi_map`
  solve per slab of `slab_length` in z, at the slab's middle (see Changed),
  and one more for the first, one warm-start state per batch member,
  `V = chi - Re chi(0)` inside the cell and `-Re chi(0)` outside it. The first
  solve reads the field the run starts from, normalized or not, and V is
  cleared however the run ends. alkalichi, not on PyPI, is the `alkalichi`
  dependency group. Example: `examples/alkalichi_vapour.py`.
- **`NonlocalChi` takes a medium on a coarser grid**,
  `plane_grid(simu.X[::f], simu.Y[::f], cell_radius)`, f the ratio of the
  solver's points to the medium's per axis: alkalichi's `chi_map` solves on
  the medium's window and reads chi out at the solver's pixels. A medium off
  `simu.X[::f]` is refused. The march now starts from the first slab's middle
  with no extrapolation history (the solves before it are not a slab apart):
  on the solver's own grid the output moves by up to 3.7e-6 (CPU) and 9.8e-6
  (MLX) of its peak (measured at alkalichi 5b46354). alkalichi is pinned at
  0581e1f (`fine_mask` and `SlabState.restart`, which the adapter calls, came
  with 0a0bb78; cfced2b keeps the Metal solve's speed in weak beams,
  c90e71a reads the fine chi map out on the GPU, 60b6422 keeps the Metal
  solve's state in float32, bf10c9a reads chi out on the CUDA device for a
  fine intensity, b2038e3 prepares the Metal solve's next class while the
  GPU runs; 0581e1f makes the CUDA solve 9 to 44 % faster, Metal's up to 20 %). How to
  pick f:
  `docs/how-to/nonlocal-chi.md`; `benchmarks/nonlocal_chi_coarse.py` times a
  run and compares its output.
- **`NonlocalChi` solves chi on the Apple GPU** where alkalichi built its
  Metal solve (`chi_map(method="metal")`), else its CUDA solve (next entry),
  else the CPU solve; there is no keyword. A solve is 3.5 to 4.8 times faster (1024², f = 2: 0.91 to 0.20 s;
  2048², f = 4: 1.0 to 0.23 s, M3 Max) at 86 to 106 % of the CPU solve's
  peak memory, and
  the output field moves by 2e-6 to 4e-6 (relative L2), under the solve's
  tolerance of 1e-5. The lead holds in a weak beam: the vapour example's
  run costs the same from 1 W down to 0.1 mW.
- **`NonlocalChi` solves chi on an NVIDIA GPU** where alkalichi built its
  CUDA solve (`chi_map(method="cuda")`) and not its Metal one, whatever the
  solver's backend. Under a CUPY solver the intensity is read and chi set on
  the device: setting chi moves nothing across (the solver's step caps still
  read each new chi on the host). On an RTX 3050 a solve is 4.1 to 9.1
  times faster than on its 4-core Ryzen 3 4100 (1024² and 2048², f = 2 to
  8), on 24 to 56 % of the host memory. If a GPU solve raises, `NonlocalChi`
  warns and the CPU solve takes that slab and the rest of the march.
- **`NonlocalChi` warns where a beam passes the pumping table's top node.**
  alkalichi clamps a brighter intensity to that node without a word, so chi
  stops saturating; the first such solve of a run now warns, inside the cell
  wall, with the peak and the node. Build the table past the beams' peaks.
- **A two-beam `NonlocalChi` takes the same GPU solve** (alkalichi's
  `chi_maps(method="metal")` or `"cuda"`), with the same fall back to the CPU
  solve. A two-beam march of 101 slabs is 4.9 (256²) and 5.6 (512²) times
  shorter on an M3 Max, 7.6 and 9.1 times on an RTX 3050 against its Ryzen 3
  4100 (`docs/optimization-log.md`). The intensities and both chi still cross
  the host once a slab. A medium whose collisions redraw v_z
  (`Transport.axial_redistribution`) takes alkalichi's JAX solve, with one
  beam or two: no other solve has it, and alkalichi refuses them.
- **`NLSE.chi_max_intensity`**: the largest intensity the last chi run read,
  with a warning when it passed the table's last node, where chi is held.
- **The automatic step reads a chi table**: besides the phase at the peak, it
  is bounded by how fast chi changes as `ln I` drifts, not by the absorption
  itself. An alkali vapour at 1e2 W/m^2 over 0.2 m takes 271 steps for 829.
- **`benchmarks/chi_step.py`** times one chi step per backend and size.
  At 2048^2 on an M-series Mac: CPU 10.8 ms, OpenCL 1.0 ms, MLX 0.7 ms.
- **`NLSE_CPU_THREADS`** sizes libnlse_cpu's thread pool, which runs the CPU
  kernels and FFTW's threads. It is read at import; by default the pool takes
  the CPUs the process may run on. A value that is not an integer from 1 to
  2³¹ − 1 raises `ValueError` naming it.
- **`NLSE_NATIVE_LIB_DIR`**: when set, the only directory the native
  libraries (`libnlse_cpu`, `libnlse_metal`) are loaded from, in place of
  the package's `_lib`: a build of one's own.
- **`cpu_kernels.json`**, in the cache directory: the task size of each
  streaming native CPU kernel, measured at the first import on a machine and
  again under `NLSE_FORCE_TUNING=1`
  ([environment variables](docs/environment.md)).
- **`out_field` takes an MLX array as `E_in`** on the MLX backend, and returns
  one. An MLX array given to a solver on another backend raises `TypeError`.

- **`Splitting` and `Method`**, importable from `NLSE`: the enums
  `out_field`'s `splitting` and `method` take. `Splitting.LIE`,
  `Splitting.STRANG` and `Splitting.YOSHIDA` compose a split step;
  `Method.SPLIT_STEP` and `Method.RK4` integrate one.
- **A native Metal step.** On macOS the MLX backend runs every 2D complex64
  split step in `libnlse_metal`, on VkFFT's Metal backend: Lie, Strang and
  Yoshida, with or without loss, with no potential, a real one or a complex
  one, a separable or full propagator, and a batch of fields in any batch
  shape, with `n2`, `alpha` and `Isat` shared or one per member and the
  potential shared or broadcast over the batch (one per member, or over a
  part of the batch shape). A run the library fails on steps on MLX, after
  one warning. Whole `out_field` calls of 100 steps on an M3 Max,
  against MLX, unbatched: 1.77-2.45x at 1024², 1.91-2.65x at 2048²,
  1.27-1.85x at 4096². Batched calls of 10 steps (29 at 4096²), per member
  and step, at 1024² (batches of 2, 8 and 32), 2048² (2 and 8) and 4096²
  (2): 1.90-2.95x, 1.88-2.57x and 1.46x with scalar parameters; 1.54-2.70x,
  1.52-1.89x and 1.36x with one potential per member; 1.25-1.55x, 1.20-1.42x
  and 1.12x with one `n2` per member. Ctrl-C stops a native run within
  about 0.1 s. On macOS the build downloads VkFFT 1.3.4 once per machine;
  see [Installation](docs/installation.md).
- **Lines and volumes on the native Metal step.** `NLSE_1d` and `NLSE_3d`
  runs, and batches of them, take the native step too: a line on VkFFT's 1D
  transform with the propagator whole, a volume on its 3D transform with the
  propagator in factors. Whole `out_field` calls on an M3 Max, MLX against
  native at 10 and 50 steps (20 and 100 for one line): 1.17-1.56x on a line
  of 131072 points, 1.17-3.24x on 2048 lines of 2048 points, 1.65-2.26x on
  4096 lossy lines of 4096 points, and 1.36-3.13x on volumes of 128³ to 256³.
  Lines of 2048 and 16384 points gain 0-8%; 4096 lossless lines of 4096
  points read 0.95x at 10 steps, inside the scatter, and 1.01x at 50. 2D
  calls of 10 steps gain 5-15%: the fills read MLX's arrays without copying
  them.
- **Non-local runs on the native Metal step.** A run with `nl_length > 0`
  smooths |A|² with VkFFT inside `libnlse_metal`: a real transform on
  lines and planes, a complex one across (y, x) alone in a volume of even
  `nt` (an odd one stays on MLX), and batches of them, under Lie, Strang and
  Yoshida. Per step on an M3 Max, MLX against native: 2.45-3.41x at 1024²,
  3.19-4.05x at 2048², 1.80-2.38x at 4096², 1.46-2.43x on 4096 lines of 4096
  points and 2.26-3.16x at 256³.
- **RK4 on the native Metal step.** `method=Method.RK4` runs in `libnlse_metal`
  for the complex64 lines, planes, volumes and batches the split step takes
  there, with or without loss, a real or complex potential and a local or
  non-local response; each stage is a transform pair on the full dispersion
  operator and one kernel. Whole `out_field` calls on an M3 Max, MLX against
  native at 10 and 50 steps: 1.53-1.81x at 1024², 1.44-1.59x at 2048²,
  1.15-1.23x at 4096², 1.13-1.19x on 4096 lines of 4096 points, 1.39-1.53x at
  256³, 1.37-1.49x for 8 fields at 2048² and 2.13-2.42x non-local at 2048².
  A context that runs it holds three more fields per member, 384 MiB at
  4096². `libnlse_metal`'s ABI is 8.
- **Coupled runs on the native Metal step.** `CNLSE` and `CNLSE_1d` segments
  run in `libnlse_metal`, each pair of components as two members: Lie,
  Strang, Yoshida and RK4, local or non-local, with the Rabi coupling, the
  cross-phase, each component's loss, saturation and potential, one pair or
  a batch of them, the potential shared by every pair or one per pair. A
  batch of 8 pairs with one potential each stepped on MLX before: on an M3
  Max a step now takes 2.1-3.2x less time at 1024² and 2048², and the run's
  peak, MLX's and the native context's, is 992 MiB for 4896 at 1024² and
  3968 for 10112 at 2048². Whole `out_field` calls on an M3 Max, MLX against native
  at 10 and 50 steps: 1.41-5.65x at 1024², 1.29-4.09x at 2048², 1.69-2.90x
  at 4096² and 1.40-2.01x on 4096 pairs of lines of 4096 points. A separable
  propagator and an RK4 run whose parameters are batched wider than its
  field step on MLX. `libnlse_metal`'s ABI is 9: the run parameters end with `coupled`,
  and `nlse_metal_grid2` and `nlse_metal_coupling` are new.

### Changed

- **A batch takes RK4's fused stage on CUPY and OpenCL**, a medium on the grid
  or not: one launch where the batch shares nothing that varies over it, else
  one a member, after one transform of the batch. A grid batch of 8 at 1024²
  on an RTX 3050 steps in 21.4 ms on CUPY (29.3 before) and 24.8 ms on
  OpenCL (33.6), 1.10 and 1.09 times a scalar batch, itself 19.4 (22.2) and
  22.8 (26.4) ms, in complex64; the outputs' sums are unchanged to the 13 digits compared.
  `rk4_rhs_fused` and `has_fused_rk4_rhs` are gone: no run reaches them.
- **The vortex shedding page sets the model beside the LKB defect experiment,
  figure by figure.** The fluid and the impurity are the two beams of a
  rubidium vapour, solved by alkalichi under `NonlocalChi`, fitted to the run
  at rest, in place of fitted `n2`, `n12`, `n21` and `n22`. Thirteen measured
  exit fields of the scan (rest and the twelve tilts) are committed reduced, in
  `examples/data/shedding_exit_fields_08291809.npz`: the fluid with and
  without the impurity, and the impurity registered onto the fluid camera.
  The tilts are the shift of the fluid alone's spectrum against the frame at
  rest, 0.30 to 4.31 mrad; the barycentre of the spectrum's modulus reads
  9 % less, held back by a floor that does not move with the tilt.
  Both sides are read relative to the fluid alone at their tilt, on one
  window, by one set of functions: density and vorticity with streamlines
  (the paper's Fig. 2a, b), the fluid's velocity past the impurity (2c), the
  momentum distribution upstream (2e), the hole and its radius, the vortex
  count and the impurity's displacement, the centroid of its intensity above
  a tenth of its maximum. The model now moves the impurity upstream, with the
  experiment; the page prints every number it states and says where the two
  differ. The measured displacements and hole radii the page held as
  constants are gone: it reads them from the fields. Each run is cached in
  `examples/output/`, the fluid alone too.
- **`NonlocalChi` solves each slab's chi at the slab's middle**, the lagged
  midpoint of `alkalichi.reference.march`, in place of the intensity the slab
  starts with: second order in the slab stepped over, still one
  `chi_map` solve a slab, and one more before the run, the first slab's
  previous chi. At a slab's start a copy of the field is carried half the
  slab stepped over (whole steps past `slab_length`, cut at L or the run's
  end) under the previous chi, Strang at the step in force, and dropped;
  callbacks see the same steps. The step is settled first, as
  `simu.out_field` settles it, and the first middle carried again at a lower
  step its own chi caps it to; a step a callback asks for at a slab's end
  moves that slab's end, not its middle. Halving the slab from 1 mm to 0.5 mm
  divides the error on a saturable absorber by 3.6-3.7 at steps of 0.5, 0.3
  and 0.45 of a slab (2.0, 1.9-2.1 and 2.0 before).
  `examples/alkalichi_vapour.py`'s tier 2 transmits 0.701 (0.702). Its
  `NonlocalChi(medium, 1e-3).out_field(simu, gaussian(simu), 5e-3)`, 128² on
  100 µm pixels, 5 slabs, complex64, MLX, M3 Max, the medium and pumping
  table built beforehand: 0.40-0.43 s warm, the median of 5 calls (0.30 s),
  0.56-0.57 s cold (0.45 s), each commit timed in turn twice in one session;
  the one more solve is the difference.

- **Performance has its own page.** [Performance](docs/performance.md) holds each
  machine's step times and ceiling shares, out of `docs/backends.md`; the numbers,
  with their ranges, stay in the
  [optimization log](docs/optimization-log.md#what-the-machine-allows).
  `docs/make_speed_figures.py` and `docs/img/speed/` are removed.

- **The README is a landing page.** Install in three commands, one run and links into
  the docs; its requirements and CUDA troubleshooting are in
  [Installation](docs/installation.md#troubleshooting), and its step times are in
  [Performance](docs/performance.md).

- **The table charts are drawn at docs build.** `docs/img/charts/` is no longer
  tracked: `docs/conf.py` runs `docs/make_table_charts.py`, which draws again only a
  chart whose sources changed.

- **The CPU tuner caches nothing another process disturbed.** It times the
  usual step on each transform thread count again at the end of a tuning;
  where its best time moved by more than 15% (`CONTROL_DRIFT`) either way,
  the process takes what it chose but writes nothing, and the next process
  measures again. An M3 Max had cached 64-row blocks and 16 transform
  threads at 2048², 3.42 ms a step where 16 rows and 12 threads take 2.77;
  another process's load makes the same choices.
  `cpu_blocking.json` moves to version 9, its entries gain `control_drift`,
  and each grid is measured again once. Processes started together disturb
  each other's tunings, and then none is cached: call `tune_cpu_step` once
  before such a batch. Figures in `docs/optimization-log.md`.

- **Callbacks keep the native engine on MLX.** A run with a callback steps on
  `libnlse_metal`, a step a call, where it fell back to MLX operations. Every
  backend cuts a run without a callback into calls of about 0.1 s, and a run
  with one takes a step a call, so Ctrl-C stops any run between two calls. `libnlse_metal`'s ABI
  is 11: `nlse_metal_prepare` and `nlse_metal_encode` serve `_nlse_mlx`, an MLX
  extension built against `mlx==0.32.0`, which the `mlx` extra now pins; macOS
  wheels are one per Python.
- **The `norm` and `adapt_delta_z` callbacks and the
  step-size probes reduce the field where it is,** in one fused pass
  (`kernels.intensity_moments`, per member): native on CPU in float64; on
  OpenCL, CUDA and Metal one kernel of shared source, its sums kept over the
  running peak |A| so that no float32 |A|^2 or sum under- or overflows,
  folded in float64. Only the
  moments cross to the host. The split-step limit no longer transforms the field, and the
  kinetic rate transforms into cached scratch. Added cost per call, NLSE 2D
  complex64, M-series Mac, ms before/after, at 1024² and 2048²: CPU norm
  0.87/0.16 and 3.3/1.0, adapt_delta_z 3.8/0.4 and 16.8/2.1; CL norm 1.6/0.5
  and 6.8/0.6, adapt_delta_z 6.1/1.0 and 18.1/1.2; MLX norm 1.6/0.9 and
  6.6/2.1, adapt_delta_z 5.6/1.9 and 17.1/3.4. In NLSE,
  NLSE_1d and NLSE_3d an Isat or potential with more simulations than the
  field rates the field broadcast to them, as the MLX run propagates it (the
  other backends' runs refuse such a field); the coupled solvers' rates raise
  ValueError, as their runs do. Axes of length 1, which hold no simulation,
  add none: the field is rated as it is.
- **An Isat that is not positive raises ValueError,** 0, negative, NaN or
  None, when the solver is built and when `I_sat` or `I_sat2` is assigned;
  `np.inf` is no saturation. Isat = 0 gave NaN fields.

- **CUPY runs local 1D and 2D complex64 segments in two passes over the
  field, or one,** where cuFFT and its callbacks take four
  (`kernels/cuda_source/fused_axis.cu`). Per step on an RTX 3050 against
  the cuFFT path: 1.97-2.23x at 256², 1.65x at 1024², 1.68x at 2048²,
  1.79-1.85x at 4096² (Lie and Strang) and 2.00x at 1024² under Yoshida;
  3.23x for 4096 lines of 4096 (3.99x Yoshida), 5.91x with a shared potential
  (9.57x Yoshida), with cuFFT's callbacks on; 2.41-2.45x at 1024² to 4096²
  with them off. It applies to 256 to 4096 points per axis, Lie, Strang and
  Yoshida, no potential or a real one on the field's grid, and alpha, n2 and
  Isat the batch shares. Which points per thread, and for a batch of lines
  whether the passes beat cuFFT at all, is measured once per device and
  shape, with a potential where the run has one, and kept in
  `cuda_tuning.json` in the cache directory; on that card 1, 2 and 4 lines
  of 4096 stay on cuFFT, and 8 with a potential. The first run on a new
  length waits about 6 s on that card while NVRTC compiles the passes, one
  per candidate (CuPy keeps them on disk after), and about 0.1 s while they
  are timed. A pass that fails to compile or launch leaves the run to cuFFT,
  after one warning a process. Every other run takes the cuFFT path, which
  is unchanged. The field differs from cuFFT's by float32
  round-off: 9.5e-6 to 5.3e-5 relative L2 after 110 steps. Figures in
  `docs/optimization-log.md`.
- **A CUPY parameter sweep steps in the fused-axis passes.** A batch whose
  members have their own n2, alpha or Isat took cuFFT and a nonlinear kernel
  per member; the passes now read each member's constants from a small device
  array sent once per segment: 2.0x to 2.3x faster per step at 1024² and 2048²,
  batches of 8 and 32 (2.4x to 2.6x without callbacks; RTX 3050, complex64).
  A shared batch or one grid runs the kernel it ran before, unchanged (within
  0.7% in the median of 7 rounds); the sweep's is a second build, compiled at
  its first step. Each member's field is unchanged to 8.6e-7 relative L2; a coupled
  pair stays on cuFFT. Figures in `docs/optimization-log.md`.
- **CUPY's fused-axis passes take a potential batched inside the batch,**
  such as `(2, 1, NY, NX)` for fields `(2, 4, NY, NX)`: 2.2x faster per split
  step at 1024² and 2048² (4.28 to 1.92 ms and 16.2-18.4 to 7.41-8.26 ms, 8
  fields, RTX 3050, complex64), the step of a batch that shares one potential.
- **CUPY's fused-axis passes keep the field in real space between steps,**
  so a step with a callback takes two passes, not three: a Lie step with a
  no-op callback is 1.45x, 1.32x and 1.27x faster at 1024², 2048² and 4096²
  (RTX 3050, complex64), and 1024² 1.09x faster without one, from the
  columns a block takes, now measured; 2048² without a callback is 2% slower.
  `cuda_tuning.json` moves to version 2, its entries gaining `"tile"`, so
  each grid is measured again once.
- **A lone plane's linear sub-steps are one VkFFT convolution each on Metal.**
  An unbatched 2D `NLSE` or `GPE` on the separable propagator, Lie, Strang or
  Yoshida, transforms, multiplies and transforms back in one fused pass along
  y: 72 bytes a point per sub-step, not 96 (M3 Max: 1.11x to 1.15x faster at
  1024², 1.17x at 2048², 1.32x at 4096²). Each sub-step keeps its propagator
  as a full complex64 grid (128 MiB at 4096², counted in the context's budget),
  filled on the GPU for a step size's propagator: by a run of several steps,
  or by the second of a callback's one-step runs on it, the rest of which
  convolve without refilling. A callback that changes the step at every run
  keeps the separable step and fills nothing, so it is never slower than
  before. Batches, `CNLSE`, lines and volumes keep the separable step, as does
  a grid whose y length is not a power of two or whose x length has a prime
  factor above 13, or one whose y axis VkFFT splits at the grid's tuned
  `coalescedMemory`: at 4096² it convolves at 8 B, the fastest there, and not
  above.
- **The CPU blocked step's column pass streams its scatter where that wins,
  and deals its bands round the threads.** On x86-64 the copy back to the
  field skips the caches on the grids the tuner finds it faster on (at 512²
  it lost 1.12x, each store wanting its own block and pad, so the tuner lays
  the step out once for each and keeps the faster), and on every machine the threads
  gather neighbouring bands of columns at once (level on an M3 Max, where
  only that changes). Ryzen 3 4100, complex64, as tuned: 1.27x, 1.36x and
  1.27x faster at 1024², 2048² and 4096², level at 256² and 512²; the same
  results to the bit. `BlockedStep` takes `streamed`, by keyword, an
  entry of `cpu_blocking.json` keeps it, and the file moves to version 8, so
  each grid is measured again once. `libnlse_cpu`'s ABI is 11:
  `nlse_cpu_blocked_step_c64`/`_c128` take `streamed` after
  `complex_potential`, and `nlse_cpu_blocked_streams` says whether the library
  can. Figures in `docs/optimization-log.md`.
- **A batched coupled run stays on MLX.** A batched `CNLSE`, `CNLSE_1d` or
  `DDGPE` run steps on MLX instead of moving to the CPU with a warning; a
  `CNLSE`'s or `CNLSE_1d`'s `omega` may be a one-value or batched array there.
- **A batched coupled run stays on OpenCL.** A batched `CNLSE`, `CNLSE_1d`
  or `DDGPE` run, with a value per member of its parameters, steps on
  OpenCL, one launch per member, instead of moving to another backend with
  a warning; every backend now takes one.
  `DDGPE.add_noise`, which raised `NotImplementedError` on an OpenCL batch,
  and the drive of `laser_excitation` work there, a spatial profile already
  on the device with a rate per member included (it raised `TypeError`).
  `Backend.supports_coupled_batch`, which every backend now set, is gone.
  OpenCL also runs a
  potential that differs between simulations whose parameters differ, which
  it refused since 5.0.0; it copies each member's potential at each launch.
  Unbatched OpenCL runs gain from the kernels this added, which add the
  drive and the noise in place and the Rabi term to an RK4 slope in one
  pass. Medians of five interleaved runs on an M3 Max, against fd6e5b6: a
  pumped 1024² `DDGPE` 1.45x as fast, with noise at 256² 1.04x; a non-local
  512² `CNLSE` 1.34x (RK4) and 1.09x (split step); local `NLSE` and `CNLSE`
  within 1%. A local batch takes the same fused kernels as one simulation
  on every backend, one launch per member on OpenCL and CUDA. Against the
  same members run one by one, 4 members, complex64, best of 3 interleaved
  rounds of 50 steps (`benchmarks/coupled_batch.py`), split step, RK4 and
  pumped `DDGPE`: at 512² on an M3 Max 0.83x, 1.17x and 0.76x (OpenCL),
  0.73x, 0.96x and 0.68x (MLX), 0.84x, 0.96x and 0.79x (CPU); on an RTX
  3050 0.85x, 0.97x and 0.77x (OpenCL), 0.96x, 1.05x and 0.90x (CUDA). At
  1024² the M3 Max takes 1.16x to 1.72x on every backend, where a step over
  the whole batch outgrows its cache; the RTX 3050 0.90x to 1.01x.
- **Docstrings are Google style, and the site looks like JAX's.** ruff's
  pydocstyle convention is `google`, and a test rejects numpy-style
  sections, which ruff accepts. The site uses sphinx-book-theme, and the
  [API reference](docs/api/index.md) is autosummary pages of the public
  solvers, callbacks and backends, in place of sphinx-autoapi's pages of
  every module.
- **A batched parameter no longer sends the step-size setup to the host.**
  With `n2`, `Isat` or `alpha` carrying a value per simulation, `out_field`
  reduced the field's energy rates on the host (a copy back and a numpy FFT);
  it now reduces them where the field is, 12 to 17x faster at 4 members on
  MLX, OpenCL and CPU (M3 Max, 2048² and 4096²; optimization log).
- **The CPU blocked step is 1.04 to 1.44x as fast on an M3 Max and 1.04 to
  1.25x on a Ryzen 3 4100,** at the same block, against numba's in one
  process (paired medians, 1024² to 4096², complex64 and complex128). It
  gathers the column pass in tiles of field rows, 8 or 16 as the tuner
  measures. It moves by round-off, 6.6e-7 of the peak in complex64 and
  1.8e-15 in complex128 at most: on the Ryzen from FFTW's plans alone, the
  same step to the bit on numba's wisdom. Figures in
  `docs/optimization-log.md`.
- **OpenCL tells pyopencl the type of every scalar kernel argument,** read
  from the kernel source when the program is built. Untyped, each launch
  packed them through a generic path, 130 to 150 µs a launch on Apple's
  OpenCL. On an M3 Max a complex64 step is 1.6 to 9.2x faster at 1024², 1.10
  to 2.30x at 2048² and 1.00 to 1.48x at 4096², over ten forms (`NLSE` Lie,
  Strang with a potential, Yoshida, RK4 and non-local; `CNLSE` Lie and
  Strang, with and without `omega`). On an RTX 3050 the card bounds the step
  and nothing moves. Results are the same to the bit. Figures in
  `docs/optimization-log.md`.
- **OpenCL rotates the Rabi coupling inside the coupled kernel,** as CUPY
  does; the launch of its own and the rotation around a Strang step are
  gone. A `CNLSE` split step with `omega` on an RTX 3050 is 1.14 to 1.24x
  faster at 1024², 1.10 to 1.19x at 2048² and 1.07 to 1.13x at 4096²
  (complex64), same results to the bit.
- A Strang run no longer copies the potential back from the GPU to ask
  whether it is complex: 14 ms less per `out_field` call at 4096² on CUPY.
- A run over an array `n2` (a batch) takes the same loop as a scalar one,
  so its Strang half steps merge: per member and step at 2048², batch of 4,
  on an RTX 3050, 78.8 to 48.8 ms on CUPY and 31.2 to 28.8 ms on OpenCL. A
  Strang result moves by single-precision round-off (3e-5 at most over 50
  steps, 8e-15 in complex128); a Lie result is the same bit for bit.
- The OpenCL and CUDA kernel sources take their float types from one table,
  `templating.FLOAT_TYPES`, by dialect and width; the generated source is the
  same byte for byte. CUPY's `rk4_rhs_fused` shares `_linear_into` with the
  stage kernels.
- The MLX backend copies the field once around a native Metal step, not twice:
  the step propagates a fresh MLX copy in place, and a context holds no field
  of its own (128 MiB less at 4096² and 256³). Whole calls are up to 3.6%
  faster from 256² to 4096², on lines and on volumes (M3 Max; optimization
  log). `libnlse_metal`'s ABI is 6.

- **DDGPE's drive is cached, and drive-only MLX runs take the native Metal
  step.** The pump and probe are converted once per run on the backend's device,
  and MLX draws `DDGPE.add_noise` on the device. A drive-only run on MLX goes to
  `libnlse_metal` (ABI 10, which adds the drive). Per step against `main`
  (f74c6e7), MLX 1024² 10 steps: driven 6.66 → 1.47 ms, noisy 61.8 → 4.09 ms;
  2048² 10 steps: driven 47.1 → 8.94 ms, noisy 438 → 26.8 ms. CPU 1024² 50 steps
  driven 8.71 → 4.91 ms. Every case is faster; `docs/optimization-log.md` has
  the table. Not run on CUDA here.
- **The CPU backend transforms with FFTW 3.3.11 in `libnlse_cpu`, not
  `scipy.fft`.** FFTW is built from source with every SIMD flavour of the
  processor and runs on the native pool. A grid's transform is planned with
  `FFTW_MEASURE` the first time it runs on a machine, 1 to 37 s by grid and
  machine, and the plan is kept as wisdom in `fftw_wisdom/` in the cache
  directory. It beats `scipy.fft` by up to 1.35x on a Ryzen 3 4100, where it ties
  at 4096² (0.99x), and 1.31x on an M3 Max ([Backends](docs/backends.md#the-cpu-transform)). Other dtypes,
  such as `clongdouble`, still go to `scipy.fft`.
- **The MLX backend keeps its native Metal contexts within a memory budget:**
  the contexts not in use hold at most 1/8 of the device's
  `recommendedMaxWorkingSetSize`, and the least recently used is dropped
  first. The last one used is always kept.

### Fixed

- **A batched `power` in the shape of `n2`.** `simu.power` of shape `(B, 1, 1)`
  made `out_field(normalize=True)` raise a broadcasting `ValueError`; each member
  is now normalized to its own power, as with shape `(B,)`. The coupled solvers,
  which refused a batched `power` or `power2` in any shape, take both.
- **The coupled solvers' loss rate counts each component's own potential.**
  The larger of the two sets the RK4 step; a `CNLSE` with an absorbing `V` and
  a derived step may take a slightly different step than before.

- **Group reductions on PoCL.** PoCL 6.0 compiled `intensity_moments` wrong now
  and then (27 of 2400 processes on a loaded machine): after the first barrier every work item used
  the last item's index, so each group returned its first item's partial sum
  (a norm about 256 times too small). The local id keeps `get_local_id`'s own
  type in OpenCL, so that no cast of it crosses a barrier; `chi_medium`'s peak
  reduction has the same shape and gets the same change. CUDA and Metal compile
  the code they did.

- **A PyOpenCL field into `out_field`.** A run given a device array raised
  `TypeError: a bytes-like object is required, not 'Array'` on the OpenCL
  backend, where CuPy and MLX ran it; it runs and returns a device array.

- **A batched wavelength raises `ValueError`.** A `wvl` array passed the
  constructor and failed later with a `TypeError`. A run builds its
  propagator from one wavenumber, so `wvl` and `k` are one number per run.
- **The CPU backend refuses a field whose leading axis is neither 1 nor the
  batch** with a `ValueError` naming both shapes; it raised a bare
  `IndexError`. A leading axis of 1 broadcasts, as in numpy; it raised the
  same `IndexError`.
- **A batch's RK4 step limit is its stiffest member's own.** The limit added
  each term's maximum over the batch, so two members stiff in different
  terms stepped below either one's limit; the batch now steps as its
  stiffest member alone.
- **`DDGPE.add_noise` takes a per-member loss rate shaped against the field.**
  A batched `gamma` or `gamma2` of shape `(B, 1, 1, 1)`, the shape every other
  batched parameter takes, raised `ValueError` at the first noisy step; only
  `(B, 1, 1)` worked. Both now draw each member's noise from its own rate.
- **`set_medium` in a callback reaches every component and both methods.**
  The coupled solvers (`CNLSE`, `CNLSE_1d`, `DDGPE`) kept their second
  component on the potential the run started with, and RK4 chose its kernel
  from that potential too, so a switch between no potential and one ran the
  wrong kernel; the steps after the callback now apply the new potential.
- **The dispersion cache is bounded.** The operators, nonlocal responses
  and step-size grids a solver sends to the device were kept for every
  nonlocal length and wavenumber it had run; they now keep the
  `DISPERSION_CACHE_SIZE` = 16 most recently used, enough for a run that
  alternates widths, batch shapes and methods to rebuild none of them.
- **A `DDGPE` batch with a loss or a pump rate per member runs on CUPY.**
  `add_noise` with one `gamma` per member, and a pump already on the device
  with one rate per member, raised `TypeError` on CUPY, which takes no numpy
  operand; each member now gets its own noise and its own drive.
- **A `DDGPE` takes a batched `omega`.** One `omega` per member raised
  `TypeError` on every backend, as the pump frequency it sets was read as
  one number; each member now runs at its own pump frequency and Rabi rate.
- **A batched `omega` runs on CUPY.** A `CNLSE` or `CNLSE_1d` with one
  `omega` per member raised on CUPY, `ValueError` in the split step and
  `TypeError` in RK4; each member now exchanges at its own rate.
- **CUPY applies a propagator shared by a batch of lines in one launch.**
  `apply_propagator` launched once per line where the propagator was one
  line and the field many, so a 1D step on 4096 lines of 4096 cost 9.00 ms
  on an RTX 3050; it now reads the propagator modulo its length, 5.20 ms
  (1.73x). Other shapes launch as before.

- **A zero potential gives the bits of no potential on CPU.** The native
  kernels' potential branches rounded the phase (and, in complex128, the
  lossy decay) in another order than the bare ones, so `V = 0` drifted by an
  ulp on some points, which saturation amplified past the zero-potential
  test's tolerance in about one Ubuntu CI run in four.

- **A potential narrower than the grid is spread over it.** A scalar `V`,
  or one of shape `(B, 1, 1)` (one value per member of a batch), takes the
  grid's extent once, when a run sets up, on every backend and solver;
  batch axes keep their length, so a shared potential stays one grid. The
  CPU and CL kernels read a `(2, 1, 1)` potential past its end (garbage or
  NaN on CPU; a 2 x 32 x 32 field of peak 1.0e4 came out 2.8e3 off on CL),
  CUDA launched once per point and CL once per `B` points, and MLX left its
  native step for the graph. A scalar `V` passed to a hand-called
  `split_step` on the CPU raised. A potential that already spans the grid
  runs as before, bit for bit; one that does not broadcast against it
  raises `ValueError`.
- `NLSE.split_step` called by hand, outside `out_field`, on the CPU backend
  with a float64 `V` and a complex64 field scales `V` at float32, as
  `out_field` does (so do the coupled `split_step`, `_RK4_rhs` and
  `_RK4_fused_stage`); it stepped with a float64 potential, which moved the
  result by about 1e-7 relative (8.3e-8 on a 32 x 32 field). Runs through
  `out_field` are unchanged.
- `NLSE_3d.plot_field` labels its `xt` colorbars "Intensity (W/cm^2)" and
  "Phase (rad)", as its `xy` ones; both read "Intensity (a.u.)", though the
  intensity is drawn in W/cm^2.
- `DDGPE.add_noise` draws on the backend the solver runs on at the time, and
  a switch of backend continues its sequence; it kept the generator picked at
  construction, so a DDGPE built on CUPY and switched to another backend went
  on drawing its noise with cupy.

### Removed

- The progress bar and the `tqdm` dependency: `verbose=True` prints only the
  time the run took. Redrawing the bar waited for the device, which on MLX
  broke a callback run's lazy queue; a run with callbacks now issues its steps
  without a wait until its end. `benchmarks/perf_acceptance.py` drops its
  verbose runs and retires criterion 1 (verbose/quiet).
- The pytest-benchmark suite (`tests/benchmarks/`), its CI job and the
  `benchmark` marker: its alerts were noise; `benchmarks/profile_backends.py
  --baseline` decides a regression.
- `examples/profile_cupy.py`; `benchmarks/trace_solvers.py` profiles instead.
- The gallery page "Against FourierGPE.jl" (`examples/juliaGPE_vs_NLSE.py`,
  `examples/vortex_precession.jl`). The Julia script never changes grid: it
  sets `sim.N` but keeps its 256² fields, so it took 20.7, 20.8 and 20.6 s at
  128², 512² and 1024². The two sides also solve different problems: a trapped
  condensate with adaptive Vern6 to t = 4 in Julia, a Gaussian beam in 230
  fixed split steps in Python.
- The gallery page "Backends compared" (`examples/fig1_benchmarks.py`): it ran
  the sweep of "Benchmarking every backend" (`examples/benchmarks.py`) a second
  time, with RK4 curves in place of the numpy baseline. The paper's link goes
  to `benchmarks.py`, which draws its figure.

## 5.0.0 — 2026-11-28

Corrected physics, safer stepping and a stricter API. Several changes alter
what a run returns or what the API accepts, so the major number moves;
[Upgrading from 4.1.0](docs/migration.md#from-410-to-500) takes a 4.1.0 script
through them. The breaking changes come first.

### Changed (breaking)

- **Every solver takes its arguments by keyword only.** `NLSE`, `NLSE_1d`,
  `NLSE_3d`, `CNLSE`, `CNLSE_1d`, `GPE` and `DDGPE` raise `TypeError` on a
  positional argument: a dozen of them in a fixed order, several floats of
  similar size, were easy to give in the wrong place without an error. Name
  each one; the keywords are the 4.1.0 parameter names, unchanged:

  ```python
  simu = NLSE(20, 1.05, 8e-3, -1.6e-9, None, 1e-2, NX=256, NY=256)  # before
  simu = NLSE(alpha=20, power=1.05, window=8e-3, n2=-1.6e-9, V=None, L=1e-2, NX=256, NY=256)  # after
  simu = GPE(0.1, 1e5, 1e-4, 1e-12, None, NX=256, NY=256)  # before
  simu = GPE(gamma=0.1, N=1e5, window=1e-4, g=1e-12, V=None, NX=256, NY=256)  # after
  simu = DDGPE(0.1, 1.0, 256.0, 0.015, 7.75, 100.0, 2270.0, 2267.4, 0.26, 27.0, NX=256, NY=256)  # before
  simu = DDGPE(gamma=0.1, power=1.0, window=256.0, g=0.015, omega=7.75, T=100.0, omega_exc=2270.0, omega_cav=2267.4, detuning=0.26, k_z=27.0, NX=256, NY=256)  # after
  ```

  A subclass whose `__init__` calls `super().__init__` with positional
  arguments raises the same `TypeError`. Each `__init__` is now wrapped by a
  decorator (`functools.wraps`, so its name, docstring and
  `inspect.signature` are unchanged). The classes gain the public names
  `UNITS`, `to_dict` and `from_dict` (below): a subclass that defines one of
  them for itself changes what its constructor converts or what saving
  returns.
- **NumPy 2 is required** (`numpy>=2`). The normalization keeps a
  `complex64` field's bits through NumPy 2's promotion rules (NEP 50): on
  NumPy 1.x a float32 scalar times a Python float is float64.

- **`GPE` takes `V` and `g` as rates, in rad/s.** They went through the
  optical conversion, with a wavenumber `GPE` only passes to satisfy the base
  constructor: `g` reached the kernels 2e-28 times too small and with the
  optical sign. `GPE` integrates
  `i ħ ∂ψ/∂t = −ħ²/(2m) ∇²ψ + ħ V ψ + ħ g |ψ|² ψ`, so `V` is in rad/s and `g`
  in rad/s·m², the unit the kinetic term and `gamma` already used; `V > 0`
  repels and `g > 0` is repulsive. 4.1.0 asked for them in Hz and Hz·m², so
  a run that passed rates keeps its values and now gets the potential and
  the interaction it asked for: one that only passed `g` saw almost no
  interaction before and sees it now. Only a run that passed energies, in J,
  divides them by ħ.
- **`NLSE_3d` applies the dispersion with the documented sign.** The operator
  was `−i (D0/2) Ω²`, the opposite of `i ∂E/∂z = (D0/2) ∂²E/∂t²`. Every run
  with `D0 ≠ 0` changes the sign of its chirp; the pulse width does not move.
- **`DDGPE`'s potential advances the phase by `−V t`,** as its documented
  equation asks; it gave `+V t`. The imaginary part flips with it: a positive
  imaginary part is now gain.
- **The non-local response is a product in Fourier space,**
  `1/(1 + nl_length² K²)`, on every backend and every solver, split step and
  RK4. It was a real-space convolution with a truncated, renormalised K0
  kernel, on CPU and CuPy only. The response is periodic, like the
  propagator, where the old kernel was zero-padded, so results with
  `nl_length > 0` change. `Backend.convolution` and the `nl_profile`
  attribute are gone. 100 steps at 512² on CPU: 0.40–0.45 s → 0.16 s.
- **The medium acts over exactly `L`.** The in-medium step count was rounded
  up, so the nonlinearity and the loss acted past `L` by up to one step. The
  run is now split at `L` and each part ends on a partial step. Results
  change for every run whose `L` is not a whole number of steps.
- **A complex `delta_z` raises `TypeError`, and `z < 0` raises `ValueError`.**
  Imaginary time was never implemented; its branches and the claims about it
  are removed. A backward run is a negative real `delta_z`. A zero or
  non-finite `delta_z`, also one a callback returns, and a non-finite `z`
  raise `ValueError`.
- **`evaluate_delta_n` returns the saturated Kerr index,**
  `n2 I / (1 + I / I_sat)` with `I = c ε0 |A|² / 2`. It divided `|A|²`
  (V²/m²) by `I_sat` (W/m²). Its values change wherever `I_sat` is finite.
- **Kernels nothing called are removed:** `NLSE.kernels.cpu.vortex`,
  `backend.kernels.vortex_cp` on CuPy and OpenCL, and from
  `NLSE.kernels.cupy` (alias `NLSE.kernels_gpu`) `rabi_coupling`,
  `vortex_cp`, `apply_propagator`, `square_mod`, `rk4_axpy`, `rk4_accumulate`
  and their `_fused` twins.
- **`DDGPE` drive and noise.** `F_pump_t` and `F_probe_t` hold one sample per
  asked step, taken at the step's midpoint, and a profile shorter than the
  run raises `ValueError`. The noise is a Wiener increment, `√|dt|` per step,
  so the intensity it adds per unit time no longer depends on the step.
- **`NLSE_1d` and `CNLSE_1d` take `power` per unit length, in W/m.** The
  field was scaled as if the beam were one cell, `delta_X`, thick, so at a
  given `power` the peak intensity doubled with `NX`, and with it `n2 I`, the
  saturation and the step limits. `power` is now `c ε0/2 Σ|E|² delta_X`, the
  intensity integrated across x: a Gaussian of waist `w` peaks at
  `√(2/π) power / w` on any grid. To keep the field an old run had, divide
  its `power` (and a `CNLSE_1d`'s `power2`) by its `delta_X`, `window / NX`.

- **`backends.clear_backend_cache` is removed.** Nothing called it.

### Fixed

- **`normalize=True` sets the power to the field's precision.** The grid
  and `c epsilon_0 / 2` factors were float32, so a `complex128` field was
  normalized only to 2.5e-9 to 8.0e-8 of its power; it now lands within 2
  float64 epsilons (4.4e-16, the worst over the seven solvers, batched or
  not). A `complex64` field is normalized bit for bit as before.

- **`get_backend` and `get_fastest_backend` refuse a grid size that is not
  two integers.** `get_backend("CPU", grid_size=256)`, `"256"`, `(256, 256.0)`
  or `None` returned a backend; a backend that is not installed crashed on
  `256` in its fallback, and `get_fastest_backend` crashed on `256` or
  `(256,)` or returned a backend for `"256"` without benchmarking anything.
  Each now raises a `TypeError` that names the argument.

- **Setting `wl` sets `k`.** `simu.wl = ...` stored a wavelength nothing
  read: runs went on at the old `k`. `wl` is now `2 pi / k`, read and
  written through it. On `CNLSE` and `CNLSE_1d`, `k2` follows `k` until it
  is assigned, so `wl` moves both components unless `k2` was set.

- **The RK4 step limit holds on the nonlinear term.** `method="RK4"` counted
  the interaction weighted by the field and against the linear stability
  radius, 2.83. RK4 diverges on the cubic term from 1.547 rad per step at
  the peak, so a Gaussian beam was allowed a step about four times too
  long and came back NaN. The interaction now counts at its peak, against
  `RK4_CUBIC_RADIUS` = 1.5.

- **`adapt_delta_z` and `adapt_delta_z_to_error` hold to the limit of the
  scheme that runs.** Both stopped at the Lie and Strang limit whatever the
  run: under Yoshida or RK4 they could ask for a step past the one
  `out_field` itself would have refused. An RK4 run given
  `splitting="yoshida"`, which it ignores, is no longer cut to the Yoshida
  limit as well.

- **A potential of both signs limits the step.** The step limits took the
  potential's mean over the beam, which vanishes for a potential as
  positive on one side as negative on the other. They take its magnitude.

- **`callback=[]` runs without a callback**, and a tuple of callables is
  taken as a list is. An empty list raised `IndexError` at the first step.

- **`backend="auto"` measures again when the installed backends changed.**
  A cached benchmark that timed other backends than the ones installed,
  one added since or a cache directory shared between machines, was
  believed.

- **A coupled Strang run without a callback keeps its cross coupling.**
  `CNLSE` and `CNLSE_1d` run with `splitting="strang"` and no callback took
  the merged path of the scalar solver, whose opening and closing half steps
  apply neither `n12` nor the second component's loss. 4.0.0 and 4.1.0 both
  do it: on 4.1.0 a ten-step run at 64² differs by 20% from the same run
  stepped under a callback. Runs with a callback, a non-local interaction, a
  Rabi coupling or a complex potential never merged and were right. The
  coupled solvers no longer merge, so such a run does one more real-space
  pass per step and still one transform pair.
- **An RK4 run ignores `splitting`.** Given `splitting="strang"`, no callback
  and a real potential, the fast loop bracketed the RK4 steps with the merged
  split step's opening and closing half nonlinear steps, which nothing
  closes: the field differed from the same run under `splitting="lie"`.
  4.1.0 does it too. An RK4 run is no longer warned about a splitting it does
  not use either.
- **The second component's loss counts wherever the first's does.** The step
  ceiling (`alpha2`, DDGPE's `gamma2`), RK4's stability bound and the
  "Yoshida with loss" warning read `alpha` alone. A `CNLSE` lossy on its
  second component stepped past the ceiling (4% off the closed-form decay
  where the capped run is 0.2% off), and its RK4 bound was 6.4 times
  looser than with the same loss on the first (`alpha2` = 5e3 /m, 16² grid:
  6.15e-3 m against 9.56e-4 m).
- **`adapt_delta_z` returns a step everywhere.** Past the medium, or with no
  interaction, the peak phase rate is zero and the callback divided by it;
  it now keeps the step in force. It also never asks for a step past the
  split-step limit (it asked for 8.6e-5 m where a lossy medium is solved to
  2.5e-5 m), and in the coupled solvers it counts the cross coupling.
- **DDGPE's cavity loss stops at the end of the medium**, like the exciton's:
  it kept damping to the end of the run. See "Changed" for `alpha2`.
- **GPE leaves a saturation array alone.** A `sat` array passed to the
  constructor was rescaled in place, so the caller's array changed.
- **`backend="auto"` times MLX's transform.** The backend benchmark waited on
  the array it had passed in, and MLX's transforms are lazy and return a new
  one, so MLX was timed computing nothing (under 0.01 ms for a 2048²
  complex64 transform pair on an Apple M3 Max, where the pair takes 1.4 ms)
  and ranked first whatever its speed. The benchmark now waits on what each
  transform returns.
- **A batch over two parameters runs on CPU and OpenCL.** `n2` along one
  batch axis and `alpha` along the next, the grid search in Solvers Overview,
  raised `ValueError` on CPU and `IndexError` on OpenCL while CuPy and MLX
  ran it: both loops peeled one batch axis. They now follow numpy's
  broadcasting rules over any number of them. With it, an array parameter
  holding one value (shape `(1, 1, 1)`) reaches every field of a batch; on
  CPU it moved the first and returned the others as they came in. On OpenCL
  a parameter that varied over two batch axes took its first value along the
  second. A parameter that does not broadcast against the field raises
  `ValueError`. That includes a flat array of one value per member, shape
  `(3,)` or `(3, 1)` against a `(3, N, N)` field, which the CPU and OpenCL
  loops used to accept while CuPy and MLX refused it: give it the field's
  trailing axes, `(3, 1, 1)`. OpenCL also refuses, with `ValueError`, a
  potential that differs between simulations whose parameters differ (`V` of
  shape `(3, N, N)` with `n2` of shape `(3, 1, 1)`): it used to give every
  simulation the first potential, silently. The other backends run it.
- **A batch over two axes is right on CuPy without the cuFFT callbacks.** With
  `NLSE_FUSE_PROPAGATOR=0`, or where cuFFT refuses the store callbacks, a
  field of shape `(B1, B2, N, N)` came back with NaN or another member's
  values: the propagator kernel walked the first batch axis only and read
  past the end of the shared propagator. With the callbacks on, the default,
  the plan applies the propagator and the result was right.
- **The Rabi coupling is applied by every scheme.** `CNLSE`, `CNLSE_1d` and
  `DDGPE` applied it in the `lie` step only: `strang`, `yoshida` and RK4 ran
  as if `omega` were zero.
- **A `DDGPE` run with a potential takes the step asked.** The step estimate
  read `k V / 2` with an optical `k` and capped the step near 1e-30, so the
  run never finished.
- **`DDGPE`'s cavity saturates on its own density first,** `(I_sat2, I_sat)`;
  the pair was swapped. Results change when the two differ.
- **A backward run stays backward.** The partial last step, the step cap and
  the adaptive callbacks each turned a negative `delta_z` forward.
- **Callbacks see the step just taken,** also when it was cut to land on `L`
  or `z`, so a `DDGPE` pump integrates over the right length.
  `adapt_delta_z_to_error` scales the step the loop takes next, not a cut one.
- **`adapt_delta_z_to_error` has a floor on `GPE` too.** Its default floor is
  a fraction of the medium's length, which `GPE` does not have: the floor was
  zero and a run whose error never met the tolerance shrank its step without
  end. There it is now the same fraction of the run.
- **A long run takes the steps it was asked for.** With a callback, a
  non-local medium or an array `n2`, the position was a plain running sum,
  which drifts with the number of steps: 10000 steps of `L / 10000` could end
  2e-16 m short and take a 10001st step of that length, one row more than an
  array sized for the run has (`sample` raised `IndexError`). The sum is
  compensated now. A local run with a scalar `n2` and no callback counts its
  steps by division and was not affected.
- **RK4 bounds its step by the grid's fastest linear rate.** The limit
  averaged the dispersion and the potential over the beam, and RK4 amplifies
  round-off in any mode it is unstable for: a run left to choose its step on
  a fine grid returned NaN. Such a run is now lowered to the bound (a
  `delta_z` passed in warns). In the coupled solvers the bound takes the
  faster of the two potentials and adds the Rabi coupling, `omega / 2`,
  which no bound counted.
- **The default step follows the potential of the run.** The rate estimate
  kept the first potential's grids, so a second run on the same solver took
  the step of the first one's `V`.
- **`NLSE_3d.plot_field` draws the x–t panels from a row of the field.** It
  took a column: the wrong plane, and an `IndexError` for `NX < NY`.
- **CuPy: the captured loop waits for the work queued before it.** Without
  that a Strang bracket could read a field still being written; one test
  failed 11 isolated runs of 12 on an RTX 3050.
- **CUDA kernels are built without `--use_fast_math`.** Its `sincos` is
  accurate on [−π, π] only: the error of `exp(i V)` reached 1.4e-4 for
  `|V| ≤ 1e3` rad and is 9.3e-8 now, at no cost in step time.
- **Changing a solver's backend drops what the old one built** (propagator,
  plans, RK4 buffers, caches), and what a run precomputes is cleared when it
  ends. A propagator left behind made a later `split_step` use the previous
  run's step.
- **`adapt_delta_z` reads the solver's own nonlinear rate.** For a `GPE` it
  returned 4e23 s instead of `1/(12 g n)`.
- **The benchmark cache cannot break backend selection.** A cache of another
  shape, with a wrong-typed field, naming a backend this install lacks, or in
  a directory that cannot be made, counts as no cache. It is written beside
  itself and renamed, so a failed write keeps the previous one.
- **`out_field` raises `ValueError` for a wrong shape and `TypeError` for a
  wrong dtype;** they were asserts. A callback list without `callback_args`
  gets empty arguments for each. `DDGPE.out_field` no longer changes the
  caller's callback list or, on CPU, the input field.
- **`NLSE_BACKEND` naming a backend that is not installed falls back once,**
  with a warning; it raised `RecursionError`. `benchmark_backend` times the
  backend it is given, not the override.
- **The benchmark cache keeps one record per grid size,** so two grids used
  in turn no longer benchmark again at every switch.
- **A CPU tuning that outlives its lock leaves it to the process that took
  it over,** instead of removing it, and a forked child no longer inherits
  its parent's tuning waits. A lock that cannot be read is left alone.
- **`MLXBackend.ifft(..., normalize=False)` raises `ValueError`,** also
  under `python -O`; it returned a normalized result.
- **A one-value array parameter no longer sends the CPU kernels through the
  field row by row.** `alpha=np.array([0.1])`, 100 steps at 256², complex64,
  M3 Max: 2.69 s, now 52 ms, the time of the scalar.
- **A coupled `split_step` called directly on a `complex128` field keeps the
  potential's scale in double precision.** It rounded `k / 2` to float32,
  2.8e-8 relative on the phase the potential gives; a run through `out_field`
  was not affected.
- **The `ddgpe` example pumps its cavity.** It ran with no pump and no loss
  since 2024 and plotted zeros; the pump (3) and the decay (a linewidth of 0.07 meV)
  it was written with are back.
- **`examples/vortex_precession_benchmark.py` and `vortex_precession.jl` leave
  the first run of each size out of their timings.** It compiled the kernels
  and planned the transform, and the mean counted it as propagation.
- **`benchmarks/profile_kernels.py` times the coupled fused kernels.** It
  passed one cross constant where they take two, and reported a `TypeError`
  for both.
- **The GPE benchmark times a condensate that interacts.** `test_gpe` passed
  the NLSE's `n2` as `g`, so it timed a linear run; it now takes `g n` = 1e3
  rad/s at the mean density, as `examples/gpe.py` does, and checks that the
  interaction turns the centre's phase.

### Added

- **Constructor arguments as pint quantities.** With the `units` extra
  (`pip install "NLSE[units]"`), every argument with a unit also takes a
  [pint](https://pint.readthedocs.io) quantity, such as
  `alpha=0.2 / ureg.cm`. Each constructor of the chain checks its dimension,
  converts it to the unit the solver's `UNITS` table gives and strips it
  before its body runs, so the attributes hold plain numbers as before. A
  plain number is taken in that unit, as it always was, and nothing imports
  pint without the extra. What a 4.1.0 script can notice, once it imports
  pint:
  - a quantity, which 4.1.0 stored as given, arrives as a plain number in
    the `UNITS` unit;
  - a wrong dimension raises `pint.DimensionalityError` naming the argument
    and its unit, and a quantity for an argument without a unit (`NX`, `NY`,
    `NZ`, `backend`, `DDGPE`'s `power`) raises `TypeError`;
  - a list or tuple holding a quantity comes back a new list, or a plain
    tuple (a namedtuple included); one holding none is passed on as it is;
  - Hz is not refused: pint counts a radian as 1, so `5 * ureg.Hz` becomes
    5 rad/s, without its 2π. Pass `2 * np.pi * f` where `UNITS` says rad/s
    or rad/ps;
  - an attribute assigned after construction is not converted: it takes a
    plain number in the `UNITS` unit.

  `DDGPE`'s units are ps and µm, those of the
  [thesis](https://theses.hal.science/tel-05677012) it follows (its
  [Table 2.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=78), [Table 3.1](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=120) and
  [Eq. (1.10)-(1.11)](https://theses.hal.science/tel-05677012/file/158335_GUERRERO_FEUILLET_2026_archivage.pdf#page=15); `V` and `Isat` derived, see
  [The `DDGPE` class](docs/solvers_overview.md#the-ddgpe-class)): its
  docstrings, which said s, m and rad/s, now say ps, µm and rad/ps. A plain
  number reaches the equation as before, so no run changes.

  A window may also be a length-2 array, so that `[4, 2] * ureg.mm` works;
  it is stored as a list. A list or an object array of quantities is
  converted element by element.
- **`to_dict()` and `from_dict()`.** `simu.to_dict()` returns the constructor
  arguments, read back from the solver as it now runs (`Isat` from `I_sat`,
  `wvl` from `wl`), plus the attributes no argument sets (the coupled
  solvers' `n22`, `alpha2`, `power2`, `I_sat2`, and `k2` once assigned;
  DDGPE's `g2` and `omega_pump`); `type(simu).from_dict(d)` builds a solver
  that propagates identically, whose `k2` follows `k` exactly when the
  original's did. Values are plain numbers in the units of `UNITS`; the
  attribute keys, which have no `UNITS` entry, hold the attribute as the run
  reads it, in the unit of the one they mirror (`n22` as `n2`, `alpha2` as
  `alpha`, `power2` as `power`, `I_sat2` as `I_sat`, `g2` as `g`;
  `omega_pump` in rad/ps). Arrays are the solver's own, the `window` list a
  copy, so the dict goes through `json` only without arrays. The dict also
  holds `k`, which `from_dict` restores to its last bit, lost by
  `wvl = 2 pi / k` (or `GPE`'s `m`); an edited `wvl` or `m` with the old `k`
  raises `ValueError`, and a dict without `k` builds from `wvl` or `m` alone.
  A subclass's own arguments come back when it stores each as an attribute
  of the same name; its `*args` and `**kwargs` are left out, so one that
  forwards its base's arguments through `**kwargs` cannot be rebuilt from
  its dict. No public attribute is added for it.

### Changed

- **A step the solver chose is held under the method's limit without a
  warning.** The default aims at 0.1 rad of potential and interaction phase
  per step, and where the limit binds, the dispersion bound of a fine grid
  for one, the run warned about a `delta_z` nobody passed (at 2048², the
  README run's 2.11e-4 m and the quick-start's 2.12e-4 m, both lowered to
  1.39e-5 m). It is still lowered, now silently; a `delta_z` passed in
  still warns. The steps run are the same, and `DDGPE` still samples its
  drive at the default before the cap.

- **`omega=0` costs the coupled solvers nothing.** A scalar zero Rabi
  coupling went through two identity rotations per Strang step (one per Lie
  step), fused or not; it is now skipped as `None` is, which saves 13 to 22%
  of a Strang step at 512² on an Apple M3 Max (CPU, CL on its GPU, MLX). An
  array `omega` rotates as before.

- **`NLSE_BACKEND` and `NLSE_FORCE_BENCHMARK` are read when a backend is asked
  for**, not once when NLSE is imported, like the other `NLSE_*` variables: one
  set after the import now counts.

- **A `complex128` field on a backend without double precision moves to the
  fastest backend that has it, with a warning** (MLX, an OpenCL device
  without fp64). It was computed in `complex64` without a word. The solver
  stays on the backend it moved to.
- **`DDGPE.gamma2` and `DDGPE.alpha2` are one value, the cavity loss.**
  `alpha2` was inherited from `CNLSE` and read by nothing; setting it now
  sets the cavity loss, and the cavity noise of `add_noise` stops past `T`
  with it.
- **`adapt_delta_z` may return a smaller step than before**, in a lossy or
  dispersive medium where the split-step limit is the tighter, and in a
  coupled run with `n12`. Each call now costs about one step (it measures
  the rates the limit needs, one transform).
- **Backend benchmark caches are measured again, once.** The CuPy timing now
  waits on the stream instead of copying the result to the host, so a cached
  timing no longer compares with a new one, and the file holds one record
  per grid size; `CACHE_VERSION` 4 discards an older one.
- **The README has a Performance section.** One split step per backend at
  1024², 2048² and 4096², as a share of the memory, flops and sin+cos+exp
  ceilings `benchmarks/roofline.py` measures on the same machine, on an M3
  Max and on an RTX 3050 with a Ryzen 3 4100. The June 2024 figure moves to
  the section's end.
- **The README links to the guide instead of summarising it.** Its copies of
  the physics, the solvers, the callbacks, the step size and the backends had
  drifted from the pages they copied: it said the CUPY backend transforms
  with PyVkFFT, where it uses cuFFT, and dated the empty `site-packages/NLSE/`
  left by an uninstall to versions before 2.4, not 4.0.0. It keeps the
  splitting table. `docs/installation.md` no longer says the CPU backend is
  the default, or that `scipy.fft.set_workers` caps the threads a run uses:
  NLSE passes `workers=-1`, which overrides it.
- **Development tooling runs from the lock.** The `dev` and `docs` extras are
  now dependency groups, so they no longer appear in the published metadata.
  `uv sync` installs the package with the dev tools on the Python in
  `.python-version`, and `uv sync --group docs` adds Sphinx. ty replaces mypy
  and checks all of `NLSE/`, where mypy skipped the solvers and kernels. The
  99 diagnostics present at the switch are recorded in `ty-baseline.json`,
  and only new ones fail. The pre-commit hooks and CI run every tool through
  `uv run --locked`, so they use the versions in `uv.lock` from the project's
  `.venv`. A push no longer runs another Python's pytest against an older
  installed NLSE, and a `pyproject.toml` change without `uv lock` fails both
  the hooks and CI.
- `adapt_delta_z_to_error` is exported from the package.
- **The CPU complex64 kernels compute in float32.** They ran in double: numba
  widened the float32 field next to `dz`, `alpha`, `g` and `Isat`, which the
  solver passes as Python floats. The nonlinear kernels are 1.4x faster on an
  M3 Max and 1.6 to 2.2x on an AVX2 machine; a whole split step gains 7 to 12%
  and 3 to 32%. complex128 results are bit-identical. complex64 results move
  at the 2^-24 level; a lossless step keeps the rounding it had up to the
  default 0.1 rad per step. Figures in `docs/optimization-log.md`.
- **CUPY runs the nonlinear step inside the inverse transform.** A 2D local
  `NLSE` or `GPE` split step applied it in a pass of its own; a cuFFT store
  callback now applies it as the transform writes each element, as the
  propagator already was. A step moves 72 bytes per grid point instead of 88
  and is 1.17 to 1.19x faster at 512² to 3072² in complex64 (RTX 3050; 1.12x
  at 2560² and 3000², 0.89x at 256², unchanged in complex128). Results are
  bit-identical wherever cuFFT plans the same transform with a callback as
  without; `NLSE_FUSE_PROPAGATOR=0` now switches both callbacks off. Figures
  in `docs/optimization-log.md`.
- **CUPY builds the propagator from one factor per axis.** In a 2D `NLSE` or
  `GPE` split step the forward transform's callback read the propagator from a
  grid-sized array; it now multiplies a row factor by a column factor. A step
  moves 65 bytes per grid point instead of 73 and is 1.04 to 1.05x faster at
  1024², 2048² and 4096² in complex64 (RTX 3050; 1.10x at 512², 0.90x at 256²,
  0.97 to 0.99x in complex128, where arithmetic and not memory binds the
  step). Results move at rounding level: 8e-6 of the peak after 220 complex64
  steps, 1.4e-14 in complex128. `NLSE_FUSE_PROPAGATOR=0` still switches every
  callback off. Figures in `docs/optimization-log.md`.
- **MLX builds the propagator from one factor per axis.** In a 2D `NLSE` or
  `GPE` split step the fused graph multiplied the transformed field by a
  grid-sized propagator; it now multiplies a row vector by a column vector,
  and the grid is not evaluated unless `simu.propagator` is read. A step is
  1.02 to 1.08x faster at 1024², 2048² and 4096² in complex64 (M3 Max; Lie,
  Strang and Yoshida, with a potential, with loss, and GPE; 1.00 to 1.01x for
  a batch of four, 0.93x at 256²), and a run holds 128 MiB less at 4096²,
  256 MiB less with Yoshida. Results move at rounding level: 2.4e-6 to 4.7e-6
  of the peak after 60 steps, 9.2e-6 with Yoshida. A dispersion with a cross
  term keeps the grid. Figures in `docs/optimization-log.md`.
- **The Rabi coupling runs inside the fused coupled kernels.** With `omega`
  set, a `CNLSE` split step took the fused coupled kernel and then rotated the
  components in a launch of its own (Lie), or through two component copies
  around it (Strang); RK4 was never fused. CUPY now rotates inside the
  nonlinear kernel and adds the coupling's slope inside the whole-stage RK4
  kernel; around a Strang step OpenCL rotates the interleaved field in
  place, and MLX rotates and restacks it. On an RTX 3050 in complex64 at `omega` = 1e4 rad/m, a CUPY
  step is 1.85 to 1.89x faster in Strang, 1.17 to 1.21x in Lie and 2.0 to
  2.2x in RK4 at 1024², 2048² and 4096², and an OpenCL Strang step 2.0x and
  1.66x at 1024² and 2048². In those runs (lossless, no potential, 60
  steps) the CUPY Lie and Strang and the OpenCL Strang outputs match the old
  ones to the bit, which is not promised in general: the old CUDA Lie
  rotation took its angle from the step rounded to float32. RK4 moves by 9e-7
  of the peak. A `DDGPE` Strang run no longer copies its components twice a
  step. Batched `omega` runs as before. Figures in
  `docs/optimization-log.md`.
- **`out_field` reduces the field's energy rates once per call.** The step
  limits each reduced them again: twice for RK4 with a given step, once more
  with the default step and once more for Yoshida. A reduction transforms
  the field, and a `CNLSE` one also brings it back to the host: 0.9, 3.2 and
  13 ms for an `NLSE` and 9, 43 and 173 ms for a `CNLSE` at 1024², 2048²
  and 4096² on CUPY (RTX 3050, complex64). A 10-step RK4 call with a given
  step is 1.02x faster for an `NLSE` and 1.12x for a `CNLSE`; the steps and
  results are unchanged. Figures in `docs/optimization-log.md`.
- **The propagator stays on the device after a GPU run until it is read.**
  Every run on CUPY, CL or MLX copied it back to the host at the end, a
  grid-sized transfer; `simu.propagator` now copies it back the first time it
  is read, once. A 10-step CUPY lie call is 1.14 to 1.19x faster for an
  `NLSE` at 1024², 2048² and 4096² and 1.10 to 1.12x for a `CNLSE` at 1024²
  and 2048² (RTX 3050, complex64); the steps are unchanged. Figures in
  `docs/optimization-log.md`.
- **OpenCL runs each RK4 stage in one kernel.** The stage formed its slope in
  one pass and spent it on the accumulator and the next argument in another;
  `square_mod_rk4_stage` and `coupled_rk4_stage_c` now do both in registers,
  as CUPY's whole-stage kernels already did, with the Rabi coupling's slope
  in the coupled one. On an RTX 3050 in complex64 an OpenCL RK4 step is
  1.16x, 1.12x and 1.08x faster for an `NLSE` at 1024², 2048² and 4096², and
  1.15x, 1.11x and 1.09x for a `CNLSE`, identical results; a `CNLSE` with
  `omega`, fused for the first time, is 3.5x and 2.8x faster at 1024² and
  2048² and moves by 9e-7 of the peak. The RK4 stage modes are named,
  `Rk4StageMode` in `kernels/templating.py`, in both backends' kernels.
  Figures in `docs/optimization-log.md`.
- One-step `out_field` at 2048² (M3 Max): CPU 73 → 47 ms, MLX 70 → 41 ms; the
  dispersion eigenvalues are kept and the normalization writes in place. The
  per-step time is unchanged.
- The test suite keeps its benchmark cache in each test's own directory and
  no longer touches the user's.
- **The CPU split step runs in blocked passes where that is faster on this
  machine.** A 2D local `NLSE` or `GPE` step transformed the rows and columns
  over the whole field, then applied the nonlinear step in a pass of its own.
  It now transforms blocks of rows and bands of columns sized to stay in
  cache, and applies the nonlinear step to each block as its inverse transform
  finishes. Whether to block, and how, is measured the first time a grid runs
  (under 2 s at 1024², 9 to 18 s at 4096² on an M3 Max; 1 to 2 s and 21 to
  40 s on a Ryzen 3 4100) and kept in `cpu_blocking.json` in the cache
  directory, as the backend benchmark is. On a Ryzen 3 4100 a step is 1.14x,
  1.31x and 1.32x to 1.37x faster at 1024², 2048² and 4096² in complex64, and
  1.34x, 1.34x and 1.46x in complex128. On an idle M3 Max it is 1.17x
  faster at 4096² in complex64 and 1.25x in complex128; 1024² and 2048² do
  not win by the 10% asked for there and stay as they were. Results move at
  the rounding level only: 6e-6 of the peak in complex64 and 1e-14 in
  complex128 over 20 steps. Each thread's scratch is cut from a private
  mapping of the step's own, so a step's time does not depend on what the
  process allocated before.
  `NLSE_CPU_BLOCKING=0` turns it off, `NLSE_FORCE_TUNING=1` re-measures, and
  `NLSE.backends.tune_cpu_step(shape, dtype)` measures ahead of a run.
  Batches, array-valued parameters, non-local responses, 1D and 3D grids,
  coupled solvers and RK4 run as before. Figures in `docs/optimization-log.md`.
- **The CPU tuner also tries the blocked step with its column-pass scratch
  rows padded by 128 B**: the best block is timed with and without the pad,
  side by side, the pad kept if it wins by 10%, and that step then has to
  beat the unblocked one by 10% as before, so a grid can block only padded.
  Same results to the bit either way. Entries in `cpu_blocking.json` from
  before are measured again (cache version 3). On an M3 Max 2048² and
  4096² complex64 block padded, 1.21x and 1.40x the unblocked step (2048²
  ran unblocked before); complex128 blocks unpadded and 1024² complex64
  stays unblocked. Under another job (load 14-15) the same tuner left both
  complex64 grids unblocked. On a Ryzen 3 4100 the five grids measured, of
  1024²-4096², blocked and refused the pad, which read up to 7.9% faster or
  0.3% slower. Times in `docs/optimization-log.md`. Forced tuning at 4096²
  complex128 takes 19 s instead of 17-18 s on the M3 Max and 48 s instead of
  40-43 s on the Ryzen.
- **On macOS the CPU tuner also measures the blocked step on the fastest
  cores' threads** (`hw.perflevel0.logicalcpu`, 12 of 16 on an M3 Max), after
  all and half the threads. Entries in
  `cpu_blocking.json` from before are measured again (cache version 2). On an
  M3 Max, through the solver, two interleaved runs: 2048² complex128 now
  blocks 32 rows on 12 threads, 1.17-1.18x faster than the unblocked step it
  took in two tunings here and 1.09-1.13x faster than the 64 rows on 16 it
  once took; 4096² complex128 blocks 16 rows on 12 threads, 1.08-1.15x faster
  than 32 on 16; 4096² complex64 blocks 32 rows on 12, 1.02-1.09x, inside
  what the runs resolve (6%). 1024² and 2048² complex64 take the same step as
  before. Tuning takes longer: 0.6-1.7 s at 1024² and 17-18 s at 4096²
  complex128, from 0.5-0.8 s and 12-13 s. Other systems measure as before.
- **`NLSE_3d` merges the half steps of consecutive Strang steps,** like
  `NLSE` and `NLSE_1d`: a run without a callback, a non-local response or a
  complex potential takes one real-space pass a step instead of two. It
  never did, because the merge took the solver's frequency grid, `omega`,
  for a Rabi coupling. A step takes 0.78 to 0.81 of its time on CPU, 0.91
  to 0.96 on MLX and 0.57 to 0.64 on OpenCL (128³ and 256²×64, complex64);
  the result moves by the rounding of the float width.
- `Backend.has_nonlinear_store_callback` is renamed
  `has_linear_nonlinear_step`; it is now set on CPU as well as CUPY. The CPU
  backend's FFT plan is a `CPUPlan` with an `axes` attribute instead of the
  bare axes tuple.
- **The documentation build keeps the gallery it executed.** CI restores
  `docs/auto_examples/` from its last run and sphinx-gallery runs only the
  examples whose source changed, so a push that changes no example executes
  none, where every push spent 57 of the job's 58 minutes running all of them.
  A weekly run, or one started by hand, executes every example against the
  current code, and so does a push that changes `uv.lock` or
  `examples/_output.py`.

## 4.1.0 — 2026-08-05

30 commits since 4.0.0. Nothing in the API moved, but two things change the
number a run comes back with: the step is now bounded for stability as well as
accuracy, and a coupled run whose two components have different wavelengths
was using the wrong constant for one of them.

### Fixed

- **Each coupled component now carries its own wavenumber in the cross term.**
  `CNLSE` scaled both components' cross-coupling by `k`, when the index one
  component writes becomes a phase rate for the *other* at that other's
  wavenumber. Right only while the two beams share a wavelength, which is the
  case `k2 = k` the constructor defaults to — so the suite never saw it, and
  neither did cross-backend comparison, all four backends sharing the same
  wrong constant. A two-line experiment, 780 and 795 nm say, was off by 1.9%
  in that term. Small, and not always: it moved a quench-ring amplitude by
  38%.
- **The split-step step is bounded by dispersion, for stability.** This is the
  change most likely to be noticed, because **existing runs on fine grids will
  get slower** — the bound goes as `1/dx^2`, and a run that now emits
  `exceeds split-step accuracy limit ... Reducing to` was previously at or
  near the unstable regime.

  The limit used to leave the kinetic term out, reasoning that split-step
  applies the linear part exactly in Fourier space so a purely linear problem
  is solved exactly at any step. True, and not enough: on a finite-amplitude
  background the real-space step couples modes, and the linear phase at the
  shortest resolved wave resonates with that coupling — the conditional
  instability of Weideman and Herbst, SIAM J. Numer. Anal. **23**, 485 (1986).

  It does not present as a numerical fault. The background fills with density
  fluctuations of order the density itself and thousands of phase
  singularities, which reads as the fluid going turbulent. It was found by a
  gallery example destroying its own background twice.

  The bound is 1 rad of linear phase per step at the grid's maximum, measured
  rather than assumed: on a vortex dipole in a uniform defocusing background,
  the density fluctuation after 40 nonlinear lengths runs 0.99, 0.97, 0.93,
  0.87 at 3.95, 2.63, 1.97, 1.58 rad and then 0.044 at 1.32 and below, where
  it stops moving. Note the threshold is well under pi — raising the existing
  pi ceiling would not have helped.
- **The tutorial's equations render.** `nlse_tutorial.ipynb` is rendered by
  mkdocs-jupyter through nbconvert, not through the mkdocs markdown pipeline,
  so its maths never reached `pymdownx.arithmatex`: it arrived in the page as
  literal `$...$` inside `class="jp-MarkdownCell"`. The MathJax configuration
  processed the `arithmatex` class alone and declared only the `\(...\)`
  delimiters, so it walked straight past all of it — six display and
  twenty-two inline formulas were published as their own LaTeX source, for as
  long as the page has existed and including in 4.0.0.

  `tests/test_docs.py` now pins, for each renderer the docs use, that the
  configuration processes the class that renderer emits and accepts the
  delimiters it leaves behind; the docs CI job checks the built HTML as well,
  because a source-level test cannot see a renderer changing its markup.
- **The tutorial's stored outputs were from an old version.** They still
  carried `No FFT wisdom found, starting over ...`, a message pyFFTW printed
  and which no longer exists in the package, and the pre-4.0.0 wording of the
  backend fallback. The notebook has been re-run against 4.0.0.

### Added

- **Every backend can do non-local interactions.** MLX and OpenCL had no
  convolution, and `nl_length > 0` is gated on one, so both handed those runs
  to another backend. Both now have an FFT convolution matching
  `scipy.signal.oaconvolve`'s signature, agreeing with it to 2e-5 and 3.7e-7
  respectively over 1D, 2D and 3D, full and same, square grids and not. The
  capability table reads Yes across the row.

  OpenCL needed more than the transform: PyOpenCL will neither copy nor assign
  into a non-contiguous slice, which is what zero-padding a grid into a larger
  one is, so the padding and the crop go through `clEnqueueCopyBufferRect`.
  Transform sizes are rounded to products of small radices — a 1024 grid's
  exact support is 2047, which is 23 x 89.
- **Three examples from the literature**, each reproducing published numbers
  rather than illustrating an API: Jones-Roberts solitons, where a vortex pair
  annihilates into a rarefaction pulse and recovers; spin and density modes in
  a binary fluid, where the two Bogoliubov branches are measured to 0.2% and
  cross because saturation gives them different powers of its denominator; and
  a mobile impurity shedding vortices, read in the fluid's frame rather than
  the lab's.

### Changed

- **The documentation is built with Sphinx**, not MkDocs. MkDocs 2.0 removes
  the plugin system that every plugin this site used depends on. The pages
  stayed markdown (MyST), the API reference is generated from the source by
  sphinx-autoapi, and maths now goes through one renderer for markdown and
  notebooks alike -- which is the bug above deleted rather than fixed.
- **The examples are a gallery.** Every script runs when the docs are built
  and the figure on its page is the one it produced, so a broken example fails
  the build instead of rotting quietly. Two benchmark sweeps are listed
  without being executed.

## 4.0.0 — 2026-08-01

174 commits since 3.0.0. The major number is not optional: `out_field` no
longer takes the argument it used to take, the step is chosen differently, and
a lossy run returns a different — correct — answer.

Note that 3.0.0 and every release before it reported themselves as `2.3.0`:
the version lived in two files and neither was bumped. Both are now, and a
test fails if they ever disagree again.

### Breaking

- **`out_field(precision=...)` is now `out_field(splitting=...)`**, and its
  values are `"lie"`, `"strang"` and `"yoshida"` rather than `"single"` and
  `"double"`. The old names counted nonlinear applications per step, and
  readers took them for the float width — which the *field's* dtype decides,
  separately and at the same time. There is no compatibility shim: passing
  `precision=` raises `TypeError`.
- **The step is passed to `out_field`, not set on the solver.** `delta_z` is
  a parameter now; assigning `simu.delta_z` before a run no longer does
  anything.
- **The default step changed.** Given no `delta_z`, the solver derives one
  from the field's own energy, aiming at a fixed phase per step rather than
  running just under a stability ceiling. Runs that relied on the old default
  will take a different number of steps.
- **A lossy run gives a different answer**, because the previous one was
  wrong. See below.

### Fixed

- **The lossy real-space step is solved rather than frozen.** It applied
  `exp(-alpha*s*dz + i*g*|A|^2*s*dz)` with `|A|^2` read once on entry, which
  is exact only while the step preserves `|A|^2` — true of a pure rotation,
  false with loss. Every splitting came out **first order** on a lossy
  problem, Strang and Yoshida included. On the turbulence example at 256²,
  best error at matched cost improved **69x for Strang and 7000x for
  Yoshida**. A lossless run is unchanged to the bit.
- **Constants follow the field's width, not the splitting's name.** A
  complex64 Strang or Yoshida run scaled the potential by a float64 scalar and
  handed it to a kernel reading `float*`: NaN from the first step above 128²,
  and a field 30% wrong below it.
- **`NLSE_3d` can be non-local at all.** It has accepted `nl_length` since it
  existed and could never run with one: the kernel was built transverse and
  the solver convolves over three axes. The non-locality is transverse — the
  index diffuses across the beam, not along the pulse.
- **Batched runs work with `nl_length > 0`.** Both convolutions require equal
  rank of their arguments, and a batch carries axes the shared kernel does
  not, so any such run raised out of the convolution.
- **Absorption stops at the end of the medium.** Leaving `L` used to zero the
  nonlinear coupling alone, so a beam past the medium stopped self-phase
  modulating and went on being absorbed by something it was no longer in.
  `alpha` (and `alpha2`) now stop with `n2`. GPE passes `L=0` and DDGPE sets
  `L=T`, so neither reaches the cutoff.
- DDGPE on OpenCL: the laser no longer destroys the cavity field, and
  `add_noise` adds noise.
- The built-in callbacks (`sample`, `norm`, `evaluate_delta_n`) work on every
  backend, not only the CPU one.
- A batched coupled run applies its real-space step.
- OpenCL no longer reassociates the two halves of a kernel pair apart under
  `-cl-fast-relaxed-math`, and no longer asks for a division it is allowed to
  get wrong.
- MLX runs with a potential no longer fail on numpy dtype introspection.

### Added

- **`splitting="yoshida"`**, a fourth-order composition, for fields wide
  enough to use the order. It warns on complex64, where round-off sets the
  error long before the splitting does, and on a lossy medium, where its
  backward middle sub-step amplifies.
- **An adaptive step.** `adapt_delta_z` and `adapt_delta_z_to_error` move the
  step during a run; the solver holds it inside the convergence region of the
  method and of the loss iteration.
- **Closed-form physics tests** (`tests/physics/`): Gaussian diffraction, the
  Gouy phase, the Talbot distance, Beer's law, saturated self-phase
  modulation, the identity the lossy step is derived from, and a bright
  soliton. Until now nothing compared a returned number against anything from
  outside the package.
- `benchmarks/profile_backends.py --alpha`, which measures the lossy step
  rather than only the lossless one the tool built by default.

### Performance

- **CUDA: the propagator is folded into the transform that writes the field**,
  through a cuFFT store callback. **1.19x** per step at 512², 1.15x at 2048²,
  and it composes with the CUDA graph rather than excluding it.
- **Metal: a lossless run stopped paying for the loss.** MLX evaluates both
  arms of an `mx.where`, so the solved step cost a *lossless* MLX run 1.45x
  even though its answer was unchanged. The graph is now chosen on the host.
- **Metal: the solved lossy step is a hand-written kernel.** `mx.compile` does
  not fuse the iteration — each op materialized a full array — so it went to
  `mx.fast.metal_kernel`: **0.69x** at 512², bringing a lossy step back within
  noise of a lossless one.
- **CPU: the transform is `scipy.fft`.** pyFFTW is faster only where FFTW is
  vectorized, which on arm64 no prebuilt wheel is. The nonlinear kernels use
  polynomial `sincos` and `exp` and now run at the machine's transcendental
  ceiling.
- The solved lossy step costs nothing measurable on CUDA, OpenCL or CPU.

### Documentation

- `docs/optimization-log.md` records what was tried on each backend, what was
  kept, what was rejected, and the numbers behind each verdict — including the
  rejections, so they can be challenged.
- The docs are served with their own MathJax rather than from a third party.
