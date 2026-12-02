# How to choose precision

The field's dtype selects the precision of the run: pass a `complex64` field
for single precision, a `complex128` one for double.

```python
import numpy as np
from NLSE import NLSE, Splitting

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256,
    backend="CPU",  # MLX has no double precision: see the last point below
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2)
E_in = E_in.astype(np.complex128)  # double precision
E_out = simu.out_field(E_in, L, splitting=Splitting.YOSHIDA, verbose=False)
print(E_out.dtype)  # complex128
```

- **Pair the splitting with it.** `Splitting.LIE` or `Splitting.STRANG` for
  `complex64`, `Splitting.YOSHIDA` for `complex128`; the solver warns when the
  two do not suit each other
  ([Choosing a splitting](../numerical_methods.md#choosing-a-splitting)).
- **Keep the width you chose.** A `float64` array added to a `complex64` field
  makes it `complex128`: cast the sum back with `.astype(np.complex64)`.
- **Check the backend.** MLX, and an OpenCL device without fp64, have no
  double precision: a `complex128` field moves to the fastest backend that has
  it, with a warning ([Backend Capabilities](../api/index.md#backend-capabilities)).
