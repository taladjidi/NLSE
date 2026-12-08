# Callbacks

Callbacks allow you to monitor, record, or modify the simulation during propagation. They are executed at every step inside the main solver loop.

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
| `i` | `int` | The number of earlier calls: 0 at the first, which comes after the first step |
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

## Built-in Callbacks

Import built-in callbacks from the top-level package:

```python
from NLSE import sample, norm, adapt_delta_z, adapt_delta_z_to_error
from NLSE import track_vortices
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

Three limits apply to the tolerance:

- **The step that minimises the error is not the smallest one.** In `complex64`
  the round-off accumulating over steps eventually grows faster than the
  splitting error falls, so past some step size a finer one costs time and
  accuracy together.
- **The estimate has a floor of its own.** Below that same scale, one step and
  two halves differ by round-off rather than by splitting error, so a tolerance
  under the floor is never met and the step shrinks to `min_step`. Where the
  two runs agree exactly, the step grows to the cap, the limit of the scheme
  that runs (see [Step Size](numerical_methods.md#step-size)).
- **The error it measures is Strang's.** The two trial runs are Strang steps
  whatever the run takes, so under Yoshida or RK4 the estimate and the
  exponent of the rule are those of another scheme: only the cap follows.

Pass `min_step` to stop it shrinking past a step you know is enough.

### `track_vortices` -- Record the vortices

Every `save_every` steps it appends `(z, positions, charges, planes)` to a
list: the field's vortices as `detect_vortices` finds them, on the device,
with only the list brought to the host. It takes `NLSE`, `GPE`, `CNLSE` and
`DDGPE`, batches and both components included; `planes` tells them apart, a
flat index into the field's `shape[:-2]`. A 1D or 3D solver raises
`ValueError`.

```python
from NLSE import track_vortices, classify_vortices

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
winds (periodic at the grid's edges), decided from the signs of products of
the corner values, so every backend and width finds the same windings. It is
kept where `|A|^2`, averaged over a square box of half side `smoothing` (in m,
rounded to whole cells, at least 1 and at most half the grid) about it, is at
least `floor` (default 0.1) times the plane's mean intensity:
in the noise outside a beam, windings are everywhere and none is the beam's.
Its position is the zero of the field's bilinear interpolant on that
plaquette, in float64 on the host.

`classify_vortices(positions, charges)` sorts one plane's vortices into
dipoles and clusters by the two rules of Reeves et al.
([arXiv:1209.5824](https://arxiv.org/abs/1209.5824)): opposite-sign mutual
nearest neighbours pair off, round after round, then same-sign vortices
closer to each other than either is to an opposite-sign one are linked; a
vortex left in neither is a cluster of one. Distances are Euclidean, without
periodic images; equal ones go to the lowest indices. It runs on the host, in
about 11 ms for 2000 vortices of random sign (M3 Max, NumPy 2.4.6).

## Writing your own

[How to write a callback](how-to/write-a-callback.md) builds one, and says
what keeps it cheap.
