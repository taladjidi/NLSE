# How to upgrade

Each section takes a script from one release to the next. The newest comes
first. A script written for LKB's ddGPE has a page of its own:
[Migrate from LKB's ddGPE](how-to/migrate_from_ddgpe.ipynb).

## From 6.0.1 to 6.1.0

### The default splitting is Strang

`out_field` and `split_step` take `Splitting.STRANG` where a call names no
splitting, on every solver; 6.0.1 took `Splitting.LIE`. The splitting error
falls as the step squared instead of the step, so **results change**, towards
the exact ones ([Choosing a
splitting](numerical_methods.md#choosing-a-splitting)).

A run without a callback mostly costs what it did. A run with a callback, a
Rabi coupling or a complex potential, a `DDGPE` run, and a non-local run whose
loss saturates or varies over the grid **take longer a step**: they apply the
real-space terms twice, and take 3 transform pairs instead of 2 where
`nl_length` is above 0. Give them a longer `delta_z`, which Strang's smaller
error often allows, or `splitting=Splitting.LIE`, which gives the old results
and cost back.

### `NLSE_3d`'s time axis leaves its end point out

The time axis is periodic, as the transform takes it and as `X` and `Y` already
were: `delta_T` is `window[-1] / NZ`, where 6.0.1 took `window[-1] / (NZ - 1)`
and put a point on both ends. Times, frequencies and results move by about one
part in `NZ`. A field saved from 6.0.1 is on the old axis: build it again from
`simu.TT`. `T` is `float32`, as `X` and `Y` are.

### The default step has another length

- **On a fine grid it may be up to 2.5 times longer**: the limit is the closed
  form of the splitting's instability, 2.5 rad a step for the linear phase at
  the grid's shortest wave plus the interaction's at the field's peak. Past
  0.93 rad of peak nonlinear phase a step it is shorter.
- **With a Rabi coupling it is shorter**, since the limit counts `omega`: a
  `DDGPE` run at a detuning of 5.11 and a coupling of 7.75 /ps goes from 0.176
  to 0.070 ps, so it takes 2.5 times the steps.

Pass `delta_z` to `out_field` to keep the step of 6.0.1.

### Three more results change

- **Lossy coupled runs** (`CNLSE`, `CNLSE_1d`, `DDGPE`) move towards the exact
  ones: Strang and Yoshida now converge at their order with loss
  ([Loss and the order of a splitting](numerical_methods.md#loss-and-the-order-of-a-splitting)).
- **A transposed device array** given as `V`, or as a gridded `n2`, `alpha` or
  `Isat`, is read as it prints. On OpenCL 6.0.1 read `V.T` as `V`, without an
  error. Host arrays were never affected.
- **What a callback assigns to `nl_length`, `omega` or the propagator** applies
  from the next step on, on every backend.

### A failed Metal run raises `DeviceError`

**This one raises.** `NLSE.backends.DeviceError` replaces a wrong field returned
without a word. It is not a `RuntimeError`: name it in the `except`.

### Import `matplotlib.pyplot` yourself

**This one may raise** `AttributeError`. `import NLSE` no longer loads pyplot
nor `matplotlib.style`, which it loads at the first plot: a script that used
them without importing them has to.

### Subclasses of `CNLSE`

`CNLSE` no longer sets `_lie_step_is_strang_body = False`, so a Strang run
merges its touching half steps. A subclass whose real-space step does not
compose, two half steps not being one step, sets it to `False`, as `DDGPE` does.

### Each grid is measured once more

`cpu_blocking.json` goes to version 11, `cuda_tuning.json` to 9 and
`metal_tuning.json` to 7, and `cl_tuning.json` is new: the first run of each
grid times its steps again, once a machine.

### `NLSE_3d`'s time axis leaves its end point out

The time axis is periodic, as the transform takes it and as `X` and `Y` already
were: `delta_T` is `window[-1] / NZ`, where 6.0.1 took `window[-1] / (NZ - 1)`
and put a point on both ends. Times, frequencies and results move by about one
part in `NZ`. A field saved from 6.0.1 is on the old axis: build it again from
`simu.TT`. `T` is `float32`, as `X` and `Y` are.

### The default step has another length

- **On a fine grid it may be up to 2.5 times longer**: the limit is the closed
  form of the splitting's instability, 2.5 rad a step for the linear phase at
  the grid's shortest wave plus the interaction's at the field's peak. Past
  0.93 rad of peak nonlinear phase a step it is shorter.
- **With a Rabi coupling it is shorter**, since the limit counts `omega`: a
  `DDGPE` run at a detuning of 5.11 and a coupling of 7.75 /ps goes from 0.176
  to 0.070 ps, so it takes 2.5 times the steps.

Pass `delta_z` to `out_field` to keep the step of 6.0.1.

### Three more results change

- **Lossy coupled runs** (`CNLSE`, `CNLSE_1d`, `DDGPE`) move towards the exact
  ones: Strang and Yoshida now converge at their order with loss
  ([Loss and the order of a splitting](numerical_methods.md#loss-and-the-order-of-a-splitting)).
- **A transposed device array** given as `V`, or as a gridded `n2`, `alpha` or
  `Isat`, is read as it prints. On OpenCL 6.0.1 read `V.T` as `V`, without an
  error. Host arrays were never affected.
- **What a callback assigns to `nl_length`, `omega` or the propagator** applies
  from the next step on, on every backend.

### A failed Metal run raises `DeviceError`

**This one raises.** `NLSE.backends.DeviceError` replaces a wrong field returned
without a word. It is not a `RuntimeError`: name it in the `except`.

### Import `matplotlib.pyplot` yourself

**This one may raise** `AttributeError`. `import NLSE` no longer loads pyplot
nor `matplotlib.style`, which it loads at the first plot: a script that used
them without importing them has to.

### Subclasses of `CNLSE`

`CNLSE` no longer sets `_lie_step_is_strang_body = False`, so a Strang run
merges its touching half steps. A subclass whose real-space step does not
compose, two half steps not being one step, sets it to `False`, as `DDGPE` does.

### Each grid is measured once more

`cpu_blocking.json` goes to version 11, `cuda_tuning.json` to 9 and
`metal_tuning.json` to 7, and `cl_tuning.json` is new: the first run of each
grid times its steps again, once a machine.

## From 5.0.0 to 6.0.0

The [changelog](changelog.md) lists all that 6.0.0 changes; this section
keeps what changes a script you already have.

### `splitting` and `method` take enum members

**This one raises.** `out_field` and `split_step` refuse a string, even a
member's value, with `TypeError`. Before, an unknown `method` ran split-step
without a word: `method="rk4"` was not RK4. `splitting="RK4"` is refused
too: RK4 is `method=Method.RK4`.

```python
# 5.0.0
simu.out_field(E, z, splitting="strang", method="RK4")

# 6.0.0
from NLSE import Method, Splitting
simu.out_field(E, z, splitting=Splitting.STRANG, method=Method.RK4)
```

A subclass that overrides `split_step` no longer changes a run, because
the steps call `_split_step`: override that instead.

### The 1D solvers hold their line alone

**This one raises** `AttributeError`. `NLSE_1d` and `CNLSE_1d` no longer have
`Y`, `delta_Y`, `Ky`, `XX`, `YY`, `Kxx` or `Kyy`: they built the 2D grid of
`NLSE` at its default `NY` of 1024 and never used it. Use `X`, `delta_X` and
`Kx`, the same coordinates on the line's own shape; `NY` is 1.

### The grid is fixed at construction

**This one raises** `AttributeError`. `NX`, `NY` and `window`, and
`NLSE_3d`'s `NZ` and `window_t`, are read-only once the solver is built: the
coordinates, the wavenumbers and every array sized from them were computed
then, and assigning a new size left them describing the old grid. The message
ends "Build a new solver with the <name> you want."

```python
# 5.0.0
simu.NX = 512

# 6.0.0
simu = NLSE(**params, NX=512)  # params: every other argument, as before
```

`window` is a tuple, so changing one entry, `simu.window[0] = 2e-3`, raises
`TypeError`; build a new solver for that too.

### `verbose` is off by default and draws no progress bar

`out_field` prints nothing unless it is given `verbose=True`, which prints
only the time the run took; the progress bar and the `tqdm` dependency are
gone. To follow a run as it goes, print from a callback
([How to write a callback](how-to/write-a-callback.md)).

### `backend="auto"` is gone

**This one raises.** A solver's `backend="auto"`, `get_backend("auto")` and
`NLSE_BACKEND=auto` raise `ValueError`. Nothing times the backends any more:
`NLSE.backends.benchmark`, `NLSE_FORCE_BENCHMARK` and
`NLSE.utils.get_benchmark_cache_path` are gone, and `fft_benchmark.json` in
the cache directory can be deleted. Leave `backend` out for the default
(CuPy, then MLX, then the CPU, whichever is installed), or name one
([How to choose a backend](how-to/choose-a-backend.md)).

```python
# 5.0.0
simu = NLSE(..., backend="auto")
fastest = get_backend("auto", grid_size=(2048, 2048))

# 6.0.0
simu = NLSE(...)
fastest = get_backend(backends_by_speed()[0])
```

`get_backend`, `backends_by_speed` and `fastest_backend_supporting` no longer
take `grid_size`: the order is fixed, CUPY, MLX, CL, CPU.

### `DDGPE` noise has a seed of its own

`np.random.seed`, `cupy.random.seed` and `mx.random.seed` no longer reach
`DDGPE`'s noise: seed it with `simu.seed(seed)`, an integer in `[0, 2**64)`.
An unseeded solver takes its key from the operating system, so a script that
relied on `np.random.seed` now draws different noise on every run.
[How to make a DDGPE noisy run reproducible](how-to/reproducible-noise.md)
says what the seed covers.

### A driven `DDGPE` run gives a different answer

`out_field` now adds half of each step's pump and probe before the step and
half after it, where it added the whole drive after the step. A driven run
under `Splitting.STRANG` is second order in $\Delta t$, and the output of
every driven run changes; a run with no drive keeps its bits. A
`laser_excitation` of your own keeps its signature, but it is called twice
per step, each time over half the step: `simu._current_delta_z` is the half
step and `t` the time at which that half ends.
[Solvers overview](solvers_overview.md#propagation) has the details.

`DDGPE.laser_excitation`'s spatial profiles are read-only while a run lasts.
A callback that writes to one raises NumPy's read-only `ValueError`; write a
`laser_excitation` of your own for a drive that changes in space during a run.

### A `complex64` propagator is `P - 1`

On a `complex64` field the split step adds its change to the field,
`A + ifft((P - 1) fft(A))`, on every backend, so that the transforms round
the change and not the whole field. The propagator a solver builds for such a
step, `simu.propagator` and its separable factors, is therefore `P - 1`, and a
propagator passed to `split_step` or returned by a subclass's
`_build_propagator` is read as `P - 1` too: a P there gives a field about
doubled, with no error. Build the difference in `complex128` and round it once,
`np.expm1(exponent.astype(np.complex128)).astype(np.complex64)`, not
`np.exp(exponent) - 1`. A `complex128` field keeps P. A script that touches
neither gets the same physics with less round-off
([Numerical Methods](numerical_methods.md#from-the-equation-to-the-split-step)).

### Calls that now raise

- A list or tuple given for `n2`, `V`, `alpha`, `I_sat`, or on the coupled
  solvers `n12`, `n22`, `alpha2`, `I_sat2` and `omega`, raises `TypeError`
  naming the parameter when `out_field` runs, whether it was given to the
  constructor or assigned later; `DDGPE` refuses one in its constructor
  already. Pass a NumPy or backend array, or a scalar.
- An `Isat` that is not positive (0, negative, NaN or None) raises
  `ValueError`, when the solver is built and when `I_sat` or `I_sat2` is
  assigned. `Isat=0` gave NaN fields; `np.inf` is no saturation.
- An array of wavelengths, `wvl` with more than one value, raises
  `ValueError`: a run builds its propagator from one wavenumber.
- On the coupled solvers, a batched parameter that does not broadcast
  against the batch raises `ValueError` before any step: an `n2` of shape
  `(3, 1, 1, 1)` against a `(2, N, N)` field, or a flat `(count,)` `omega`.
  A batch is `(count, 1, 1, 1)`.

### The medium broadcasts against the grid

`n2`, `alpha` and `Isat`, and the coupled solvers' terms, broadcast against
the field as numpy does, the same on every backend
([Batches and broadcasting](conventions.md#batches-and-broadcasting)). Two
calls that raised now run:

- A term with the grid's axes, `(NY, NX)` or the x profile `(NX,)`: the CPU
  raised `ValueError`.
- A term with leading axes on a field without them, an `n2` of shape
  `(5, 1, 1)` against a `(NY, NX)` field, runs five members: CPU, OpenCL and
  CUDA raised `ValueError`.

### Removed names

- `NLSE.backends.get_optimal_backend` and
  `NLSE.backends.benchmark.get_fastest_backend`: `backends_by_speed()[0]`
  names the first installed backend of the fixed order.
- The `evaluate_delta_n` callback: compute
  `n2 * I / (1 + I / I_sat)`, with `I = c * epsilon_0 / 2 * abs(E)**2`, from
  the fields `sample` keeps.
- `__CUPY_AVAILABLE__`, `__PYOPENCL_AVAILABLE__` and `__MLX_AVAILABLE__` on
  the solver classes: call `NLSE.backends.list_available_backends()`.
- Nine helpers are private, under the same name with a leading underscore:
  `is_batched_param` (`NLSE.kernels.batching`), `numpy_dtype`
  (`NLSE.kernels.chi`), `to_unit` and `sequence_to_units`
  (`NLSE.solvers.units`), `override_dir`, `missing_hint` and `open_library`
  (`NLSE._native`).
- `NLSE.kernels_cpu`, `NLSE.kernels_gpu` and `NLSE.kernels_cl`: import
  `NLSE.kernels.cpu` or `NLSE.kernels.cl`, or take `get_backend(name).kernels`.
- `NLSE.kernels.cupy`: take `get_backend("CUPY").kernels`.
- `NLSE_FUSE_PROPAGATOR`: nothing switches CUPY's cuFFT callbacks off.
- `Backend.supports_coupled_batch`: every backend runs a coupled batch.
- The kernels nothing called: `rk4_rhs_coupled_fused` and
  `has_fused_coupled_rk4_rhs`, `rk4_rhs_fused` and `has_fused_rk4_rhs` on CUPY
  and OpenCL, and MLX's `apply_propagator`, which `linear_step` does.

### Installing and caches

- **A source install needs a C++20 compiler and CMake**, and no wheels are
  published: see [Installation](installation.md#requirements).
- **Windows is not supported yet:** the native library has no build for it.
- **numba is no longer a dependency.** `NUMBA_NUM_THREADS` no longer caps the
  CPU step; `NLSE_CPU_THREADS` sizes its pool
  ([environment variables](environment.md)).
- **`cpu_blocking.json` is at version 11** (5.0.0 wrote version 3), so a
  file written before is measured again, once. The other cache files are new;
  [Environment variables](environment.md#cache-files) lists them all.

## From 4.1.0 to 5.0.0

5.0.0 corrects the physics of several solvers, bounds the step and tightens
the API. A 4.1.0 script will notice three kinds of change: calls that now
raise, results that move because the old ones were wrong, and results that
move because a quantity changed its meaning. The last kind is silent, so
read those sections first if you use `NLSE_1d`, `CNLSE_1d`, `GPE`, `DDGPE` or
`NLSE_3d`.

### Constructors take keywords only

**This one raises.** All seven solvers refuse a positional argument with
`TypeError`: a dozen floats of similar size in a fixed order, different for
each solver, were easy to give in the wrong place without an error.

```python
# 4.1.0
simu = NLSE(alpha, power, window, n2, V, L, NX=2048, NY=2048)

# 5.0.0
simu = NLSE(alpha=alpha, power=power, window=window, n2=n2, V=V, L=L,
            NX=2048, NY=2048)
```

The keywords are the 4.1.0 parameter names, unchanged: `wvl` and `Isat`
(`sat` on `GPE`), where the attributes are `wl` and `I_sat`. The order no
longer matters. Check the names against the solver you call, because the
orders differed: `GPE(gamma, N, window, g, V, m, ...)`,
`CNLSE(alpha, power, window, n2, n12, V, L, ...)`,
`DDGPE(gamma, power, window, g, omega, T, omega_exc, omega_cav, detuning,
k_z, V, g12, ...)`.

A subclass whose `__init__` calls `super().__init__` with positional
arguments raises the same `TypeError`.

Two additions come with it, and neither changes a script that does not use
them:

- **Units.** A plain number is in the unit the solver's `UNITS` table gives
  the argument, as before. With the `units` extra
  (`pip install ".[units]"` in a clone) an argument may also be a
  [pint](https://pint.readthedocs.io) quantity, `alpha=0.2 / ureg.cm`: it is
  checked, converted and stripped in the constructor, and the attributes
  hold plain numbers as before. pint counts a radian as 1, so
  `5 * ureg.Hz` becomes 5 rad/s, without its 2π: pass `2 * np.pi * f` where
  `UNITS` says rad/s or rad/ps. An attribute assigned after construction is
  not converted: it takes a plain number in the `UNITS` unit.
- **`to_dict()` and `from_dict()`.** `simu.to_dict()` returns the arguments
  of the solver as it now runs; `type(simu).from_dict(d)` rebuilds one that
  propagates identically.

### NumPy 2 is required

5.0.0 depends on `numpy>=2`, so an environment that pins NumPy 1.x cannot
install it. The normalization keeps a `complex64` field's bits through
NumPy 2's promotion rules, which NumPy 1.x does not have.

### 1D solvers: `power` is per unit length

**This one is silent.** `NLSE_1d` and `CNLSE_1d` take `power` in W/m, the
intensity integrated across x. In 4.1.0 the field was scaled as if the beam
were one cell thick, so the peak intensity at a given `power` doubled with
`NX`. A Gaussian of waist `w` now peaks at `sqrt(2/pi) * power / w` on any
grid.

To keep the field a 4.1.0 run had, divide its `power` (and a `CNLSE_1d`'s
`power2`) by the cell, `window / NX`:

```python
# 4.1.0
simu = NLSE_1d(alpha, power, window, n2, V, L, NX=NX)

# 5.0.0
simu = NLSE_1d(alpha=alpha, power=power / (window / NX), window=window,
               n2=n2, V=V, L=L, NX=NX)
```

### `GPE`: `V` and `g` are rates

**Silent as well.** `GPE` integrates
`i ħ ∂ψ/∂t = −ħ²/(2m) ∇²ψ + ħ V ψ + ħ g |ψ|² ψ`: `V` is in rad/s and `g` in
rad/s·m², `V > 0` repels and `g > 0` is repulsive. 4.1.0 asked for them in
Hz and Hz·m², then sent both through the optical conversion: `g` reached the
kernels 2e-28 times too small and with the optical sign. A script that passed
rates keeps its values (a frequency `f` in Hz is `2π f` rad/s) and now gets
the potential and the interaction it asked for: a run that only passed `g`
saw almost no interaction before and sees it now. Only a script that passed
energies, in J, divides them by ħ.

### Two signs

- **`NLSE_3d` dispersion.** The operator follows the documented equation,
  `i ∂E/∂z = (D0/2) ∂²E/∂t²`; it had the opposite sign. A run with `D0 ≠ 0`
  changes the sign of its chirp; the pulse width does not move.
- **`DDGPE` potential.** It advances the phase by `−V t`, as the documented
  equation asks; it gave `+V t`. A positive imaginary part is now gain.

### Non-local runs give different numbers

With `nl_length > 0` the response is a product in Fourier space,
`1/(1 + nl_length² K²)`, on every backend and solver, split step and RK4. It
was a real-space convolution with a truncated kernel, on CPU and CuPy only.
The response is periodic now, like the propagator. `Backend.convolution` and
the `nl_profile` attribute are gone.

### The medium acts over exactly `L`

The in-medium step count was rounded up, so the nonlinearity and the loss
acted past `L` by up to one step. Results change for every run whose `L` is
not a whole number of steps.

### Calls that now raise

- A complex `delta_z` raises `TypeError`: imaginary time was never
  implemented. A backward run is a negative real `delta_z`.
- `z < 0`, a zero or non-finite `delta_z` (also one a callback returns) and a
  non-finite `z` raise `ValueError`.
- A `DDGPE` drive profile (`F_pump_t`, `F_probe_t`) shorter than the run
  raises `ValueError`. Profiles hold one sample per asked step, taken at the
  step's midpoint.
- A batch parameter that does not broadcast against the field raises
  `ValueError`. That includes one value per member as a flat array, shape
  `(3,)` against a `(3, N, N)` field, which CPU and OpenCL accepted: give it
  the field's trailing axes, `(3, 1, 1)`.
- `out_field` raises `ValueError` for a field of the wrong shape and
  `TypeError` for a wrong dtype; both were `AssertionError`.
- `get_backend` and `get_fastest_backend` raise `TypeError` for a `grid_size`
  that is not two integers, such as `256`.

### Coupled and RK4 runs that were wrong in 4.1.0

No call changes; the numbers do.

- `CNLSE` and `CNLSE_1d` with `splitting="strang"` and no callback dropped
  the cross coupling `n12` and the second component's loss in the opening
  and closing half steps: 20% on a ten-step run at 64².
- The Rabi coupling `omega` was applied by the `lie` step only; `strang`,
  `yoshida` and RK4 ran as if it were zero.
- `method="RK4"` could take a step past its stability limit and return NaN.
  The step is lowered to the bound now: a `delta_z` you passed warns, one
  the solver chose does not.

### Also worth knowing

- **`evaluate_delta_n` returns the saturated Kerr index,**
  `n2 I / (1 + I / I_sat)` with `I = c ε0 |A|² / 2`. Its values change
  wherever `I_sat` is finite.
- **Setting `wl` sets `k`.** `simu.wl = ...` stored a wavelength nothing
  read, and the run went on at the old `k`. It now moves `k`, and a coupled
  solver's `k2` unless that was assigned.
- **`DDGPE` noise is a Wiener increment,** `√|dt|` per step, so the intensity
  it adds per unit time no longer depends on the step. `DDGPE.gamma2` and
  `DDGPE.alpha2` are one value, the cavity loss.
- **A `complex128` field on a backend without double precision** (MLX, an
  OpenCL device without fp64) moves the run to the fastest backend that has
  it, with a warning. It was computed in `complex64` without a word.
- **`NLSE_BACKEND` and `NLSE_FORCE_BENCHMARK` are read when a backend is asked
  for,** not once at import.
- **Removed, nothing called them:** `backends.clear_backend_cache`,
  `NLSE.kernels.cpu.vortex`, `backend.kernels.vortex_cp`, and six kernels of
  `NLSE.kernels.cupy` with their `_fused` twins. The [changelog](changelog.md)
  has the list.

### Coming from 3.0.0

Four things changed in 4.0.0 that a 3.0.0 script will notice. One of them
raises, one is silent, and two change your numbers without changing your
code.

#### `precision` is now `splitting`

The old names counted how many non-linear applications a step made. Readers
took them for the float width — which the *field's* dtype decides, separately
and at the same time — so the argument is named for the scheme instead.

```python
# 3.0.0
E = simu.out_field(E_in, L, precision="single")
E = simu.out_field(E_in, L, precision="double")

# 4.0.0
E = simu.out_field(E_in, L, splitting="lie")     # was "single"
E = simu.out_field(E_in, L, splitting="strang")  # was "double"
```

There is no compatibility shim: `precision=` raises `TypeError`. There is also
a third scheme now, `splitting="yoshida"`, which is fourth order. These
strings raise in 6.0.0: write `Splitting.LIE`, `Splitting.STRANG` and
`Splitting.YOSHIDA` ([above](#splitting-and-method-take-enum-members)).

The float width is, and always was, the dtype of the array you pass in:

```python
E = simu.out_field(E_in.astype(np.complex128), L, splitting=Splitting.STRANG)
```

#### The step belongs to the call, not to the solver

```python
# 3.0.0
simu.delta_z = 1e-4
E = simu.out_field(E_in, L)

# 4.0.0
E = simu.out_field(E_in, L, delta_z=1e-4)
```

**This one is silent.** Assigning `simu.delta_z` no longer does anything, and
nothing will tell you: the run simply uses a step the solver chose. If your
results move after upgrading and you used to set `delta_z` this way, that is
where to look first.

#### The default step is derived from the field

Given no `delta_z`, the solver now picks one from the field's own energy,
aiming at a fixed phase per step rather than running just under a stability
ceiling. It is a better default — it tracks the physics, so a stronger
non-linearity shortens the step on its own — but it is a *different* default,
so a run that relied on the old one takes a different number of steps.

Pass `delta_z` explicitly to reproduce an old run exactly.

#### A lossy run gives a different answer

If `alpha > 0`, your results will change, because the old ones were wrong.

The real-space step applied `exp(-alpha*s*dz + i*g*|A|^2*s*dz)` with `|A|^2`
read once on entry, which is exact only while the step preserves `|A|^2` —
true of a pure rotation and false the moment there is loss. Every splitting
came out **first order** on a lossy problem, Strang and Yoshida included. The
step is solved rather than frozen now, which on the turbulence example is
worth about 69x in accuracy for Strang and 7000x for Yoshida at matched cost.

Nothing about how you call it changes, and a **lossless run is unchanged to
the bit**. See [Physical Validation](physical_validation.md) for the closed
form this is checked against.

#### Also worth knowing, from 3.0.0

- **Absorption stops at the end of the medium.** Propagation past `L` used to
  switch off `n2` and leave `alpha` running, so a beam that had left the medium
  went on being absorbed by it. Both stop now. This only affects runs that
  propagate beyond `L` with loss.
- **`splitting="yoshida"` warns in two cases** rather than wasting your time
  quietly: on a `complex64` field, where round-off sets the error long before
  the splitting does, and in a lossy medium, where its backward middle sub-step
  amplifies instead of decaying.

## Older renames

If you are coming from further back than 3.0.0, three more names changed. They
are listed here because this is the page people find, not because they are new:

| Old | New |
|---|---|
| `puiss=` | `power=` |
| `backend="GPU"` | `backend="CUPY"` |
| `simu.delta_t = ...` | gone; the step is `out_field(..., delta_z=...)` |

## The full list

Everything else is in the [changelog](changelog.md).
