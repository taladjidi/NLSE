# How to make a noisy run reproducible

`DDGPE.add_noise` draws from the solver's own generator. Seed it before each
run you want to repeat:

```python
simu.seed(1234)  # an integer in [0, 2**64)
```

- `seed` restarts the sequence, so two runs that each start with
  `simu.seed(1234)` add the same noise.
- One seed gives the same noise, bit for bit, on every backend and across a
  switch of backend, for one field shape and dtype; `complex64` and
  `complex128` differ in the add.
- `np.random.seed`, `cupy.random.seed` and `mx.random.seed` do not reach it.
  An unseeded solver, or `simu.seed()`, takes its key from the operating
  system.
- `copy.copy` and `copy.deepcopy` keep the seed and the draw counter, so a
  solver and its copy draw the same noise from there on; calling `seed` on one
  of them separates them.
- A batch member's noise is not that of a solo run with the same seed: one
  `add_noise` call takes one draw for the whole field.

`examples/ddgpe.py` is a complete `DDGPE` run.
