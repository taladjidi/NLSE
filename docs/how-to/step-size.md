# How to check a result that moves with the step size

The default step is a phase per step, not an error bound: [Step
Size](../numerical_methods.md#step-size) says why a field with strong spatial
frequencies of its own can be under-resolved at it.

## Halve the step and compare

Run at a step you choose, run again at half of it, and compare the two
outputs. A step above the split-step limit is cut to it, with a warning, so
choose one below:

```python
import numpy as np
from NLSE import NLSE

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2).astype(np.complex64)

dz = L / 400
E_out = simu.out_field(E_in, L, delta_z=dz, verbose=False)
E_half = simu.out_field(E_in, L, delta_z=dz / 2, verbose=False)
print(np.linalg.norm(E_half - E_out) / np.linalg.norm(E_half))
```

If the difference is larger than you can accept, keep halving, or let the step
follow the field.

To start from the step the solver picks for itself, read `simu._current_delta_z`
after a run without `delta_z`. It is internal, not part of the API, and may
change: after a run it holds the nominal step, not the shorter last step that
lands the run on `L`.

## Let the step follow the field

Leave `delta_z` out and the solver picks one from the field itself, aiming at
a fixed phase per step rather than at whatever a stability limit allows. The
step then tracks the physics, so a stronger non-linearity shortens it.

If the field changes character during the propagation, as the
[tutorial](../nlse_tutorial.ipynb)'s colliding beams do, pass the
`adapt_delta_z` callback, which sets the step again every `update_every`
steps and records each step it takes:

```python
import numpy as np
from NLSE import NLSE, adapt_delta_z

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2).astype(np.complex64)

steps = []  # adapt_delta_z appends the step size it sets
E_out = simu.out_field(
    E_in,
    L,
    delta_z=L / 1000,  # the starting step: the callback changes it
    callback=adapt_delta_z,
    callback_args=(100, steps),  # update_every, the list of steps
    verbose=False,
)
```

`adapt_delta_z_to_error` measures the error of the step it just took instead
of inferring it from the field;
[Callbacks](../callbacks.md#adapt_delta_z_to_error----step-sizing-from-a-measured-error)
gives its arguments and the limits on its tolerance.

## When a finer step makes it worse

In `complex64`, round-off accumulating over steps eventually grows faster
than the splitting error falls: on a lossless beam, going from 0.1 to 0.005
rad per step made the answer nine times worse for twenty times the steps.
Past that point, give the run a `complex128` field
([How to choose precision](precision.md)) rather than a smaller step.
