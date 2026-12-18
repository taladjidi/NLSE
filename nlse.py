"""
A Gaussian beam in a Kerr medium
================================

The 2D solver on its own: a beam propagating through a saturable, lossy nonlinear medium.
"""

import matplotlib.style
import numpy as np
from NLSE import NLSE, Splitting

matplotlib.style.use("NLSE.lkb")

PRECISION_COMPLEX = np.complex64


N = 2048
n2 = -1.6e-9
waist = 2.23e-3
window = 4 * waist
puiss = 1.05
Isat = 10e4  # saturation intensity in W/m^2
L = 10e-3
alpha = 20


def main():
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
    E_0 = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(PRECISION_COMPLEX)
    simu.out_field(E_0, L, verbose=True, plot=True, splitting=Splitting.LIE)


if __name__ == "__main__":
    main()
