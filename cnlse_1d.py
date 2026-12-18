"""
Two coupled components in one dimension
=======================================

The coupled solver on a line.
"""

import matplotlib.style
import numpy as np
from NLSE import CNLSE_1d, Splitting

matplotlib.style.use("NLSE.lkb")

PRECISION_COMPLEX = np.complex64

N = 2048
n2 = -1.6e-9
n12 = -1e-10
waist = 2.23e-3
waist2 = 70e-6
window = 4 * waist
# W/m, per unit length: gives the first component, of waist, the 2D example's
# peak intensity. The second, of waist2, peaks 32 times higher at this power.
puiss = 376
Isat = 10e4  # saturation intensity in W/m^2
L = 1e-3
alpha = 20


def main() -> None:
    simu_c = CNLSE_1d(
        alpha=alpha,
        power=puiss,
        window=window,
        n2=n2,
        n12=n12,
        V=None,
        L=L,
        NX=N,
        Isat=Isat,
        omega=1,
        backend="CUPY",
    )
    simu_c.n22 = 1e-10
    simu_c.k2 = 2 * np.pi / 795e-9
    E_0 = np.exp(-(simu_c.X**2) / waist**2).astype(PRECISION_COMPLEX)
    E_2 = np.exp(-(simu_c.X**2) / waist2**2).astype(PRECISION_COMPLEX)
    simu_c.out_field(
        np.array([E_0, E_2]),
        L,
        verbose=True,
        plot=True,
        splitting=Splitting.LIE,
    )


if __name__ == "__main__":
    main()
