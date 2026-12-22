# How to write a callback

A callback is a function `f(simu, A, z, i, *args)` that `out_field` calls
after every step; [Callbacks](../callbacks.md) has the signature and the
built-in ones.

Since the solver instance is passed to the callback, you have access to all
solver attributes. A complete run, which prints the peak intensity,
$I = c\epsilon_0\lvert A\rvert^2/2$ in W/m² ([Conventions](../conventions.md#signs-and-units)),
every 25 steps:

```python
import numpy as np
from scipy.constants import c, epsilon_0

from NLSE import NLSE

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2).astype(np.complex64)


def print_progress(simu, A, z, i):
    """Print the peak intensity every 25 steps."""
    if i % 25 == 0:
        peak = c * epsilon_0 / 2 * (A.real**2 + A.imag**2).max()
        print(f"Step {i}: z={z:.6f} m, peak intensity={peak:.3e} W/m^2")


E_out = simu.out_field(E_in, L, callback=print_progress)
```

```text
Step 0: z=0.000108 m, peak intensity=2.674e+06 W/m^2
Step 25: z=0.002818 m, peak intensity=2.660e+06 W/m^2
Step 50: z=0.005527 m, peak intensity=2.621e+06 W/m^2
Step 75: z=0.008236 m, peak intensity=2.558e+06 W/m^2
```

On the CL backend `A` is a PyOpenCL array, which has no `.max()`: copy it to
NumPy first with `A.get()`. Scale a `complex64` field with a NumPy scalar,
`A *= np.float32(0.5)`: PyOpenCL keeps the plain `A *= 0.5` in double precision,
which raises an `AttributeError` on a device without it, such as Apple's.

A callback may set `simu.nl_length` or a coupled solver's `omega`, or call
`simu.set_medium(V)` ([potential](potential.md)): the next step applies it.
Assigning `n2`, `alpha` or `I_sat` in a callback does not change the run's
step, and the run puts the old values back when it ends.

## Performance considerations

Callbacks run inside the main solver loop at every step, so they should be lightweight. Use a modulo check (`if i % N == 0`) to run expensive operations only periodically.

Avoid transferring data from GPU to CPU inside callbacks unless necessary, as this forces synchronization and reduces throughput.

A callback that acts every N steps can let the run take the steps between in
one launch: give it a `steps_ahead(simu, z, i, *args)` that counts the steps to
its next act ([Callbacks](../callbacks.md#skipping-steps-steps_ahead)). This one
keeps the field after every 25th step:

```python
def keep_field(simu, A, z, i, every, fields):
    """Keep the field after every `every`-th step."""
    if i % every == 0:
        fields.append(simu.to_numpy(A))


def steps_to_keep(simu, z, i, every, fields):
    """Return the steps from step i to the next one kept, itself counted."""
    return -i % every + 1


keep_field.steps_ahead = steps_to_keep
fields = []
E_out = simu.out_field(E_in, L, callback=keep_field, callback_args=(25, fields))
print(len(fields))
```

```text
4
```
