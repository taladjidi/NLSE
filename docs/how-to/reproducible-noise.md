# How to make a `DDGPE` noisy run reproducible

Only `DDGPE` adds noise, through its `add_noise` callback, and only `DDGPE`
has a `seed` method. `add_noise` draws from the solver's own generator: seed
it with `simu.seed(n)`, an integer in `[0, 2**64)`, before each run you want
to repeat. A complete run, repeated:

```python
import numpy as np

from NLSE import DDGPE

h_bar = 0.654  # meV ps
simu = DDGPE(
    gamma=0.07 / h_bar,  # 1/ps
    power=1e-30,
    window=256,  # µm
    g=1e-2 / h_bar,
    omega=5.07 / h_bar,  # rad/ps
    T=1,  # ps
    omega_exc=1484.44 / h_bar,
    omega_cav=1482.76 / h_bar,
    detuning=0.17 / h_bar,
    k_z=27,  # 1/µm
    NX=64,
    NY=64,
)
dt = 1 / 32  # ps
time = np.arange(0, simu.T + dt, dt, dtype=np.float32)
pump_r = np.exp(-(simu.XX**2 + simu.YY**2) / 50**2).astype(np.complex64)
pump_t = np.ones(time.shape, dtype=np.complex64)
probe_r = np.zeros_like(pump_r)
probe_t = np.zeros_like(pump_t)
E0 = np.zeros((2, simu.NY, simu.NX), dtype=np.complex64)


def run():
    """Pump for 1 ps with noise of amplitude 1, and return the field."""
    return simu.out_field(
        E0,
        simu.T,
        simu.laser_excitation,
        delta_z=dt,
        callback=[DDGPE.add_noise],
        callback_args=[[pump_r, pump_t, probe_r, probe_t], (1.0,)],
        verbose=False,
    )


simu.seed(1234)
first = run()
simu.seed(1234)
second = run()
print(np.array_equal(first, second))  # True: the same noise
```

What the seed covers:

- `seed` restarts the sequence, so two runs that each start with
  `simu.seed(1234)` add the same noise.
- One seed gives the same noise, bit for bit, on every backend and across a
  switch of backend, for one field shape and dtype. The draw is added at the
  field's precision, so a `complex64` run and a `complex128` run with one seed
  differ by rounding.
- `np.random.seed`, `cupy.random.seed` and `mx.random.seed` do not reach it.
  An unseeded solver, or `simu.seed()`, takes its key from the operating
  system.
- `copy.copy` and `copy.deepcopy` keep the seed and the draw counter, so a
  solver and its copy draw the same noise from there on; calling `seed` on one
  of them separates them.
- A batch member's noise is not that of a solo run with the same seed: one
  `add_noise` call takes one draw for the whole field, each member on its own
  range of counters.

`examples/ddgpe.py` is a longer `DDGPE` run, with a pump turned on over 10 ps.
