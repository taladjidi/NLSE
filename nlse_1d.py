"""
Propagation in one dimension
============================

``NLSE_1d`` propagates the 2D example's saturable, lossy beam on a line, with
``power`` in W/m, a power per unit length.
"""

import matplotlib.style
import numpy as np
from NLSE import NLSE_1d, Splitting

matplotlib.style.use("NLSE.lkb")

PRECISION_COMPLEX = np.complex64
N = 2048
n2 = -1.6e-9
waist = 2.23e-3
window = 4 * waist
puiss = 376  # W/m, per unit length: gives the 2D example's peak intensity
Isat = 10e4  # saturation intensity in W/m^2
L = 1e-3
alpha = 20


def main() -> None:
    simu = NLSE_1d(
        alpha=alpha,
        power=puiss,
        window=window,
        n2=n2,
        V=None,
        L=L,
        NX=N,
        Isat=Isat,
        backend="CUPY",
    )
    E_0 = np.exp(-(simu.X**2) / waist**2).astype(PRECISION_COMPLEX)
    simu.out_field(E_0, L, verbose=True, plot=True, splitting=Splitting.LIE)


if __name__ == "__main__":
    main()
