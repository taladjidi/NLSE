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
        print(f"Step {i}: z={z:.6f} m, peak intensity={peak:.4e} W/m^2")


E_out = simu.out_field(E_in, L, callback=print_progress, verbose=False)
```

```text
Step 0: z=0.000045 m, peak intensity=2.6741e+06 W/m^2
Step 25: z=0.001166 m, peak intensity=2.6718e+06 W/m^2
...
Step 200: z=0.009012 m, peak intensity=2.5361e+06 W/m^2
```

On the CL backend `A` is a PyOpenCL array, which has no `.max()`: copy it to
NumPy first with `A.get()`.

## Performance considerations

Callbacks run inside the main solver loop at every step, so they should be lightweight. Use a modulo check (`if i % N == 0`) to run expensive operations only periodically.

Avoid transferring data from GPU to CPU inside callbacks unless necessary, as this forces synchronization and reduces throughput.
