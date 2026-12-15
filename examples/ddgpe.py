"""
Driven-dissipative polaritons
=============================

``DDGPE`` adds a drive and a decay, which is what an exciton-polariton fluid needs.
A Gaussian pump is turned on over 10 ps and the exciton and cavity populations
rise and oscillate toward their driven steady state.

The stationary flow such a pump sustains can hold a sonic horizon:
:ref:`sphx_glr_auto_examples_ddgpe_horizon.py` makes one.
"""

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from NLSE import DDGPE

matplotlib.style.use("NLSE.lkb")

# Propagation step, passed to out_field and used by the plots below.
DELTA_Z = 0.1 / 32


def turn_on(
    F_laser_t: np.ndarray,
    time: np.ndarray,
    t_up=10,
):
    """Turn on the pump more or less adiabatically.

    Args:
        F_laser_t (np.ndarray): self.F_pump_t as defined in class ggpe,
            np.ones(int(self.t_max // self.dt), dtype=np.complex64)
        time (np.ndarray): array with the value of the time at each discretized
            step
        t_up (int, optional): time taken to reach the maximum intensity (=F).
            Defaults to 10.
    """
    F_laser_t[time < t_up] = np.exp(
        -1 * (time[time < t_up] - t_up) ** 2 / (t_up / 2) ** 2
    )
    F_laser_t[time >= t_up] = 1


def callback_sample(
    simu: DDGPE,
    A: np.ndarray,
    z: float,
    i: int,
    save_every: int,
    sample1: list,
    sample2: list,
    sample3: list,
) -> None:
    if i % save_every == 0:
        sum_exc = (A[..., 0, :, :].real ** 2 + A[..., 0, :, :].imag ** 2).sum()
        sum_cav = (A[..., 1, :, :].real ** 2 + A[..., 1, :, :].imag ** 2).sum()
        sum_tot = sum_exc + sum_cav
        sample1[i // save_every] = sum_exc
        sample2[i // save_every] = sum_cav
        sample3[i // save_every] = sum_tot


def main():
    h_bar = 0.654  # (meV*ps)
    omega = 5.07 / h_bar  # (meV/h_bar) linear coupling (Rabi split)
    omega_exc = 1484.44 / h_bar  # (meV/h_bar) exciton energy
    omega_cav = 1482.76 / h_bar  # (meV/h_bar) cavity energy
    detuning = 0.17 / h_bar
    k_z = 27
    gamma = 0.07 / h_bar  # (1/ps) decay of both components
    waist = 50
    window = 256
    g = 1e-2 / h_bar
    puiss = 1e-30
    T = 100

    dd = DDGPE(
        gamma=gamma,
        power=puiss,
        window=window,
        g=g,
        omega=omega,
        T=T,
        omega_exc=omega_exc,
        omega_cav=omega_cav,
        detuning=detuning,
        k_z=k_z,
        NX=256,
        NY=256,
        backend="CPU",
    )

    time = np.arange(0, T + DELTA_Z, step=DELTA_Z, dtype=np.float32)
    save_every = 1  # np.argwhere(time == 1)[0][0]
    steps = round(T / DELTA_Z)
    sample1 = np.zeros(steps // save_every, dtype=np.float32)
    sample2 = np.zeros(steps // save_every, dtype=np.float32)
    sample3 = np.zeros(steps // save_every, dtype=np.float32)
    E0 = np.zeros((2, dd.NY, dd.NX), dtype=np.complex64)

    F_pump = 3  # pump amplitude, field per ps
    F_pump_r = F_pump * np.exp(-((dd.XX**2 + dd.YY**2) / waist**2)).astype(np.complex64)
    F_pump_t = np.zeros(time.shape, dtype=np.complex64)
    F_probe = 0
    F_probe_r = F_probe * np.exp(-((dd.XX**2 + dd.YY**2) / waist**2)).astype(
        np.complex64
    )
    F_probe_t = np.zeros(time.shape, dtype=np.complex64)
    turn_on(F_pump_t, time, t_up=10)

    callback = [callback_sample]
    callback_args = [
        [
            np.asarray(F_pump_r),
            F_pump_t,
            np.asarray(F_probe_r),
            F_probe_t,
        ],
        [save_every, sample1, sample2, sample3],
    ]
    dd.out_field(
        E0,
        T,
        dd.laser_excitation,
        plot=True,
        callback=callback,
        callback_args=callback_args,
        delta_z=DELTA_Z,  # need to be adjusted automatically,
    )

    _, ax = plt.subplots(num="pump and field norm sum", layout="constrained")
    ax.plot(time[:steps], sample1 / (np.max(sample3) + 1e-30), label="exciton")
    ax.plot(time[:steps], sample2 / (np.max(sample3) + 1e-30), label="cavity")
    ax.plot(time[:steps], sample3 / (np.max(sample3) + 1e-30), label="total")
    ax.set(xlabel="time (ps)", ylabel="population over the total's maximum")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
