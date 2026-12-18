"""
Sampling a run, and adapting its step
=====================================

A callback that records the total power as it goes, and one that moves the step to track the physics.
"""

import matplotlib.style
import numpy as np
from NLSE import NLSE, Splitting, callbacks

matplotlib.style.use("NLSE.lkb")

PRECISION_COMPLEX = np.complex64

N = 512
n2 = -1.6e-9
waist = 2.23e-3
waist2 = 70e-6
window = 4 * waist
puiss = 1.05
Isat = 10e4  # saturation intensity in W/m^2
L = 10e-2
alpha = 20


def sample_norm(simu, A, z, i, save_every, zs, norms):
    """Record the distance and the field's norm every ``save_every`` steps (callback).

    Args:
        simu (NLSE): The solver.
        A (array): The field.
        z (float): The distance reached, in m.
        i (int): The step's index.
        save_every (int): Record one step in this many.
        zs (list): Appended with ``z``.
        norms (list): Appended with the sum of the squared modulus.
    """
    if i % save_every == 0:
        A_host = simu._as_host_array(A)
        zs.append(z)
        norms.append((A_host.real**2 + A_host.imag**2).sum())


def main():
    import matplotlib.pyplot as plt
    from scipy.constants import c, epsilon_0

    simu = NLSE(
        alpha=alpha,
        power=puiss,
        window=window,
        n2=n2,
        V=None,
        L=L,
        NX=N,
        NY=N,
        Isat=Isat,
        backend="CUPY",
    )
    # callbacks.norm writes into norms[i // save_every], so it needs the number
    # of steps up front. Letting the solver choose the step means not knowing
    # that until the run is over, so collect instead of preallocating, and keep
    # the distance the solver actually reached alongside each sample.
    zs = []
    norms = []

    E_0 = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(PRECISION_COMPLEX)
    simu.V = -1e-4 * np.exp(-(simu.XX**2 + simu.YY**2) / waist2**2).astype(
        PRECISION_COMPLEX
    )
    simu.out_field(
        E_0,
        L,
        verbose=True,
        plot=True,
        splitting=Splitting.LIE,
        callback=sample_norm,
        callback_args=(1, zs, norms),
    )
    norms = np.array(norms) * simu.delta_X * simu.delta_Y * c * epsilon_0 / 2
    _, ax_power = plt.subplots(layout="constrained")
    ax_power.plot(np.array(zs) * 1e3, norms)
    ax_power.set(
        xlabel="Propagation distance in mm",
        ylabel="Total power in W",
        title="Total power of the field",
    )
    plt.show()
    dzs = []
    simu.out_field(
        E_0,
        L,
        verbose=True,
        plot=True,
        splitting=Splitting.LIE,
        callback=callbacks.adapt_delta_z,
        callback_args=(10, dzs),
    )
    _, ax_step = plt.subplots(layout="constrained")
    ax_step.plot(dzs)
    ax_step.set(xlabel="Iteration", ylabel="Step size", title="Adaptive step size")
    plt.show()


if __name__ == "__main__":
    main()
