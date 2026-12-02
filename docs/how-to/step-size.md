# How to check a result that moves with the step size

The default step is a phase per step, not an error bound: [Step
Size](../numerical_methods.md#step-size) says why a field with strong spatial
frequencies of its own can be under-resolved at it.

## Halve the step and compare

Run again at half the step the first run took, and compare the two outputs.
`simu._current_delta_z` holds the step a run took last:

```python
E_out = simu.out_field(E_in, L)
dz = simu._current_delta_z
E_half = simu.out_field(E_in, L, delta_z=dz / 2)
print(np.linalg.norm(E_half - E_out) / np.linalg.norm(E_half))
```

If the difference is larger than you can accept, keep halving, or let the step
follow the field.

## Let the step follow the field

The step is an argument of `out_field`, not a property of the solver:

```python
E_out = simu.out_field(E, L, delta_z=1e-4, verbose=False, plot=False)
```

Leave it out and the solver picks one from the field itself, aiming at a fixed
phase per step rather than at whatever a stability limit allows. That is
usually what you want: the step then tracks the physics, so a stronger
non-linearity shortens it without you noticing.

If the field changes character during the propagation — as it does in the
[tutorial](../nlse_tutorial.ipynb)'s colliding beams, which start smooth and
do not stay that way —
the step can follow it:

```python
from NLSE import adapt_delta_z

E_out = simu.out_field(E, L, callback=adapt_delta_z, verbose=False, plot=False)
```

There is also `adapt_delta_z_to_error`, which measures the error of the step
it just took instead of inferring it from the field.

[Callbacks](../callbacks.md#adapt-delta-z-to-error-step-sizing-from-a-measured-error)
gives `adapt_delta_z_to_error`'s arguments, and the limits on its tolerance.

## When a finer step makes it worse

In `complex64`, round-off accumulating over steps eventually grows faster
than the splitting error falls: on a lossless beam, going from 0.1 to 0.005
rad per step made the answer nine times worse for twenty times the steps.
Past that point, give the run a `complex128` field
([How to choose precision](precision.md)) rather than a smaller step.
