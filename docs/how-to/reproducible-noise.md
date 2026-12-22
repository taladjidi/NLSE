# How to make a `DDGPE` noisy run reproducible

`DDGPE` adds noise through its `add_noise` callback, seeded by its `seed`
method; the chi table's [`LossNoise`](../callbacks.md) takes its seed as an
argument. This page is about `DDGPE`. `add_noise` draws from the solver's own
generator: seed it with `simu.seed(n)`, an integer in `[0, 2**64)`, before each
run you want to repeat. A complete run, repeated:

```python
import numpy as np

from NLSE import DDGPE

h_bar = 0.6582  # meV ps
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
    )


simu.seed(1234)
first = run()
simu.seed(1234)
second = run()
print(np.array_equal(first, second))  # True
```

The first tuple of `callback_args` is `laser_excitation`'s
`(F_pump_r, F_pump_t, F_probe_r, F_probe_t)`. `add_noise`'s `1.0` is the
noise amplitude as a multiple of $\sqrt{\gamma/(4\,dx\,dy)}$, $\gamma$ a
component's loss rate with `gamma_in`: each step adds a Wiener increment of
that amplitude times $\sqrt{dt}$ per quadrature.

The two runs add the same noise because `seed` restarts the sequence. Seed
the solver itself: numpy's, CuPy's and MLX's global seeds do not reach it.
What one seed reproduces across backends, precisions, copies and batches is
in {py:meth}`DDGPE.seed <NLSE.DDGPE.seed>`.

`examples/ddgpe.py` is a longer `DDGPE` run, with a pump turned on over 10 ps.
