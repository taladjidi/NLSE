import numpy as np
from NLSE import GPE
from scipy.constants import atomic_mass

N = 256
N_at = 1e6
g = 1e3 / (N_at / 1e-3**2)
window = 1e-3
m = 87 * atomic_mass

# A batch of saturation densities, at/m^2: any two distinct finite values.
SATURATION_DENSITIES = np.array([1e10, 2e10])
# Round trip through the epsilon_0 c / 2 scale and back, float64.
SAT_RTOL = 1e-12


def test_the_saturation_array_is_left_as_given() -> None:
    """The constructor converts its own copy, not the caller's array."""
    sat = SATURATION_DENSITIES.copy()
    simu = GPE(
        gamma=0,
        N=N_at,
        window=window,
        g=g,
        V=None,
        m=m,
        NX=N,
        NY=N,
        sat=sat,
        backend="CPU",
    )
    np.testing.assert_array_equal(sat, SATURATION_DENSITIES)
    np.testing.assert_allclose(simu.sat, SATURATION_DENSITIES, rtol=SAT_RTOL)
