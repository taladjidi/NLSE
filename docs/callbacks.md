# Callbacks

Callbacks allow you to monitor, record, or modify the simulation during propagation. They are executed after every step inside the main solver loop, unless each says it can skip steps ([`steps_ahead`](#skipping-steps-steps_ahead)).

## Callback Signature

All callbacks have the signature:

```python
def my_callback(simu, A, z, i, *args):
    ...
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `simu` | solver instance | The solver object (access all attributes) |
| `A` | backend array | The current field: NumPy on CPU, else a CuPy, PyOpenCL or MLX array; `simu.to_numpy(A)` copies it to a NumPy array on every backend. On CPU it is the solver's own buffer, the same object at every call: keep `simu.to_numpy(A)`, not `A` |
| `z` | `float` | Current propagation distance or time |
| `i` | `int` | The number of steps before the one just taken: 0 after the first step |
| `*args` | any | Additional arguments passed via `callback_args` |

A callback normally returns nothing. Returning a number asks the solver to
**use its size as the step** from here on, with the run's sign; see
`adapt_delta_z` below. Unlike `delta_z`, it is not shortened to the method's
limit. A value equal to the step in force is ignored; otherwise 0, NaN or an
infinity raises `ValueError` and a complex number `TypeError`. With several
callbacks, the last number returned wins.

## Passing Callbacks to `out_field`

### Single callback

```python
E_out = simu.out_field(
    E_in, L,
    delta_z=L / 1000,
    callback=my_callback,
    callback_args=(arg1, arg2),
)
```

### Multiple callbacks

Pass a list of callbacks and a list of argument tuples, one per callback: a
shorter list raises `ValueError`, and without `callback_args` each callback
gets no extra argument.

```python
E_out = simu.out_field(
    E_in, L,
    delta_z=L / 1000,
    callback=[callback_a, callback_b],
    callback_args=[(args_a1, args_a2), (args_b1,)],
)
```

## Skipping steps: `steps_ahead`

A run that calls back after every step issues its steps one at a time, and
a cheap step then costs mostly the call. A callback that acts after some steps
only can say when it next does, through an optional attribute
`steps_ahead(simu, z)`: the number of whole steps from `z`, where the next step
starts, to the one after which it acts next, at least 1; or `None` where it
needs the next one. A class with `__call__` and a `steps_ahead` method is such
a callback.

The run takes the fewest steps its callbacks ask for (and at most what is
left to `L`, then to `z`, and about 0.1 s of them, so that Ctrl-C stops it
between two) without calling back, as one launch on the device, then calls
every callback, with the `z` and `i` of the step just taken, as a run of one
step a call would have them. One callback without the attribute, a `None`, or a
solver with an excitation (`DDGPE`'s `laser_excitation`) keeps the run at one
step a call; a value that is not a whole number of at least 1 raises
`ValueError`. The run waits for the device only where the 0.1 s cap, not the
callbacks, sized it, so a `steps_ahead` of 1 costs what no `steps_ahead` does.

`steps_ahead` is asked before each run, the callbacks in their list's order,
until one has no attribute or returns `None`: the later ones are not asked
that time. It should only count, from `z` and what `__call__` kept: changing
the callback's state there would depend on whether it was asked.

The field is the one a step a call gives, bit for bit, on CPU, on CL and for
`NLSE_radial` on MLX. Elsewhere a launch's steps round as the backend's
multi-step program does, within float32's precision: libnlse_metal (MLX)
adds a linear step's result in the next step's nonlinear pass, measured within
$1.3 \times 10^{-9}$ of the peak, and CuPy's fused-axis passes join the
nonlinear halves of consecutive Strang and Yoshida steps.

`NonlocalChi`'s callback asks for the steps to its next slab's end;
[How to write a callback](how-to/write-a-callback.md#performance-considerations)
writes one that samples every N steps.

## Built-in Callbacks

Import built-in callbacks from the top-level package:

```python
from NLSE import sample, norm, adapt_delta_z, adapt_delta_z_to_error
from NLSE import LossNoise
```

`NonlocalChi`, which runs `out_field` with a callback of its own setting
alkalichi's nonlocal $\chi(x, y)$ slab by slab, is described in
[How to drive a nonlocal chi with alkalichi](how-to/nonlocal-chi.md).

The arrays in the examples below are sized for the step that is asked. A
step beyond the method's limit is shortened (see
[Step Size](numerical_methods.md#step-size)): with a warning if you passed it,
silently if the solver chose it. The run then takes more steps than
`z / delta_z`, and a callback writing into an array sized for that count
raises `IndexError`: append to a list instead. A `delta_z` that does not
divide the distance does so too, its last, shorter step being one more call:
`delta_z=3e-5` over `L=1e-2` makes 334 calls, `i` from 0 to 333.

### `sample` -- Save field snapshots

Saves the full field every `save_every` steps into a pre-allocated array.

```python
from NLSE import sample

delta_z = L / 1000          # 1000 steps, if the solver keeps this step
n_steps = round(L / delta_z)
save_every = 100
n_samples = n_steps // save_every
E_samples = np.zeros((n_samples, NY, NX), dtype=np.complex64)

E_out = simu.out_field(
    E_in, L,
    delta_z=delta_z,
    callback=sample,
    callback_args=(save_every, E_samples),
)
# E_samples now contains field snapshots at every 100th step
```

### `norm` -- Track field norm

Records $\sum |A|^2$ every `save_every` steps: the sum over the whole array,
batch members and components included, in the field's unit squared, without
the cell area.

```python
from NLSE import norm

delta_z = L / 1000          # 1000 steps, if the solver keeps this step
n_steps = round(L / delta_z)
save_every = 50
norms = np.zeros(n_steps // save_every)

E_out = simu.out_field(
    E_in, L,
    delta_z=delta_z,
    callback=norm,
    callback_args=(save_every, norms),
)
```

### `adapt_delta_z` -- Adaptive step sizing

Sets the step to a twelfth of the distance over which the peak nonlinear phase
rate turns the phase by one radian, never past the limit of the scheme that
runs: the split-step limit, divided by 1.7 under Yoshida, whose longest
sub-step is that much longer than the step, and the RK4 stability limit
under `method=Method.RK4`. Coupled
solvers count the cross coupling. Where nothing turns the phase (no
interaction, or past the medium) it returns nothing and the step in force
stands. Updates every `update_every` steps.

It changes the step by **returning** it. The solver rebuilds the linear
propagator to match before taking the next step, so the two halves of a split
step always advance by the same distance — assigning the step somewhere would
leave the propagator built from the previous one, and the linear part would
quietly advance by the wrong distance.

```python
delta_z = L / 1000     # the starting step: the callback changes it

from NLSE import adapt_delta_z

delta_z_history = []

E_out = simu.out_field(
    E_in, L,
    delta_z=delta_z,
    callback=adapt_delta_z,
    callback_args=(100, delta_z_history),
)
# delta_z_history contains the step size at each step
```

Writing your own adaptive callback, make sure it settles on a value rather than
adjusting on every step: one that shrinks the step unconditionally will never
reach the end of the propagation.

```python
def refine_past_halfway(simu, A, z, i, dz_fine):
    """Switch to a finer step once past the middle of the medium."""
    return dz_fine if z >= simu.L / 2 else None
```

Inside a callback, the internal attribute `simu._current_delta_z` holds the
step just taken: the shorter one when a step was cut to land on `L` or on `z`.
Inside `DDGPE`'s `laser_excitation`, called on each half of a step, it holds
that half.
The built-in callbacks read it; it is not part of the API, and may change.

### `adapt_delta_z_to_error` -- step sizing from a measured error

`adapt_delta_z` reads the step off the peak nonlinear phase rate, divides by
twelve and caps it at the limit of the scheme. That is a *rate*: it says how
fast the phase turns and nothing about how much of the answer the splitting
is losing. This one measures instead —
every `update_every` steps it takes the same distance once whole and once in
two halves and compares, then solves for the step that would have hit the
tolerance.

```python
from NLSE.callbacks import adapt_delta_z_to_error

steps = []
E_out = simu.out_field(
    E_in, L,
    callback=adapt_delta_z_to_error,
    callback_args=(1e-6, 20, (0.5, 2.0), 0.9, None, steps),
)
```

The arguments are `(tolerance, update_every, bounds, safety, min_step,
delta_z)`, by default `(1e-4, 20, (0.5, 2.0), 0.9, None, None)`: each update
scales the step by a factor within `bounds`, `min_step=None` stands for
$10^{-5}$ of `L` (of the run's distance for `GPE`), and a `delta_z` list gets
the step in force at every call. It costs three extra steps each time it
fires, so `update_every` trades that overhead against how quickly the step
follows the physics.

Three things bound the tolerance it can meet:
[A step driven by a measured error](numerical_methods.md#a-step-driven-by-a-measured-error).

Pass `min_step` to stop it shrinking past a step you know is enough.

### `track_vortices` -- Record the vortices

NLSE has no vortex code; [PhaseUtils](https://taladjidi.github.io/PhaseUtils/) detects them. This callback, which
you write once in your script, appends `(z, positions, charges, planes)` to a
list every `save_every` steps; `planes` tells a batch's members and a coupled
solver's components apart, a flat index into the field's `shape[:-2]`:

```python
from PhaseUtils.vortices import classify_vortices, detect_vortices

def track_vortices(simu, A, z, i, save_every, found, smoothing, floor=0.1):
    """Save the vortices of the field every save_every steps (a callback)."""
    if i % save_every == 0:
        width, height = (float(e) for e in simu.window)
        field = simu.to_numpy(A)
        found.append(
            (
                z,
                *detect_vortices(
                    field,
                    smoothing,
                    floor,
                    spacing=(width / simu.NX, height / simu.NY),
                    origin=(-width / 2, -height / 2),
                    periodic=True,
                ),
            )
        )


found = []
E_out = simu.out_field(
    E_in, L,
    callback=track_vortices,
    # save_every, list, smoothing in m; an optional floor (default 0.1) follows
    callback_args=(10, found, 4 * healing_length),
)
z, positions, charges, planes = found[-1]
clusters = classify_vortices(positions[planes == 0], charges[planes == 0])
```

[How to find the vortices of a field](how-to/find-vortices.md) runs a complete example.

A vortex is a plaquette of four neighbouring points round which the phase
winds, kept where `|A|^2`, averaged over a square box of half side `smoothing`
(in m) about it, is at least `floor` (default 0.1) times the plane's mean
intensity. The rule, `classify_vortices` (Reeves et al.,
[arXiv:1209.5824](https://arxiv.org/abs/1209.5824)) and the cost are in
[PhaseUtils' documentation](https://taladjidi.github.io/PhaseUtils/).

### `LossNoise` -- the noise of a chi table's loss

A medium that absorbs also adds the vacuum's noise, and one that emits adds
its bath's: over a step of transmission $T = e^{-a\,dz}$, $a = k\,\mathrm{Im}\,\chi(I)$,
onto $n = a_{em}/a$ photons a mode, $a_{em} = k\,\mathrm{Im}\,\chi_{em}(I)$,
the Wigner field gains a complex normal of $(n + \tfrac12)(1 - T)$ photons
(`NLSE.solvers.chi_medium.loss_noise_variance`). `LossNoise(sigma, seed)` adds
it at each pixel's own intensity, after each step of a `simu.chi` table:

```python
from NLSE import ChiTable, LossNoise

simu.chi = ChiTable.from_arrays(intensity, chi, chi_zero, chi_em=im_chi_em)
E_out = simu.out_field(E_in, L, callback=LossNoise(sigma, 7))
```

`sigma` is the vacuum's rms amplitude in field units, `sigma**2` the
$\langle|A|^2\rangle$ of half a photon a mode (each quadrature's deviation is
`sigma / sqrt(2)`): one value, or one per simulation, broadcastable to the batch
axes. `chi_em` is optional: without it the bath is the vacuum, and a lossy
coherent beam stays coherent. Step i draws `kernels.add_noise`'s draw i of
`seed`: the normals are the same bits on every backend, the deviations each
device's own reading of the table (MLX within one rounding of the others). A
second run draws from i = 0 again: give each run of a continued propagation its
own seed. The variance is tabulated at the table's nodes on the host, at a run's
first step and when the step size changes; the device reads it at each pixel's
intensity at the end of the step, as the chi step reads $\chi$, and hands the
map of deviations to `add_noise`: the field and the map never leave the device.
It needs a table and a step
(`TypeError` otherwise), refuses `NLSE_radial`, whose cells are not of one
area, and adds nothing past the medium.

## Writing your own

[How to write a callback](how-to/write-a-callback.md) builds one, and says
what keeps it cheap.
