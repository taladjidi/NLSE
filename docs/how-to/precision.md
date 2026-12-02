# How to choose precision

The field's dtype selects the precision of the run: pass a `complex64` field
for single precision, a `complex128` one for double.

```python
E_in = E_in.astype(np.complex128)  # double precision
E_out = simu.out_field(E_in, L, splitting=Splitting.YOSHIDA)
```

- **Pair the splitting with it.** `Splitting.LIE` or `Splitting.STRANG` for
  `complex64`, `Splitting.YOSHIDA` for `complex128`; the solver warns when the
  two do not suit each other
  ([Choosing a splitting](../numerical_methods.md#choosing-a-splitting)).
- **Keep the width you chose.** A `float64` array added to a `complex64` field
  makes it `complex128`: cast the sum back with `.astype(np.complex64)`.
- **Check the backend.** MLX, and an OpenCL device without fp64, have no
  double precision: a `complex128` field moves to the fastest backend that has
  it, with a warning ([Backend Capabilities](../backends.md#backend-capabilities)).
