import numpy as np
import pytest
from helpers import (
    PRECISION_COMPLEX,
    as_numpy,
)
from NLSE import Method, NLSE_3d, Splitting
from scipy.constants import c

if NLSE_3d.__CUPY_AVAILABLE__:
    import cupy as cp

N = 256
NZ = 128
n2 = -1.6e-9
D0 = 1e-16
vg = 1e-1 * c
waist = 2.23e-3
duration = 2e-6
window = np.array([4 * waist, 8 * duration])  # 4*waist transverse, 10e-6 s temporal
energy = 1.05 * duration
Isat = 10e4  # saturation intensity in W/m^2
L = 1e-2
alpha = 20

# Step used wherever a test builds a propagator or takes a step by hand.
DZ_TEST = 1e-4


def make_solver(backend="CPU", n=N, **overrides):
    """Return an NLSE_3d with this module's parameters.

    Args:
        backend (str): Backend name.
        n (int): Transverse grid size, square. The temporal axis stays NZ.
        **overrides: Any constructor argument, by keyword.

    Returns:
        NLSE_3d: The solver.
    """
    params = {
        "alpha": alpha,
        "energy": energy,
        "window": window,
        "n2": n2,
        "D0": D0,
        "vg": vg,
        "V": None,
        "L": L,
        "NX": n,
        "NY": n,
        "NZ": NZ,
        "Isat": Isat,
        "backend": backend,
    }
    params.update(overrides)
    return NLSE_3d(**params)


def test_a_linear_run_does_not_depend_on_the_step_count(backend) -> None:
    """With no nonlinearity there is nothing for the splitting to get wrong."""
    x = np.linspace(-window[0] / 2, window[0] / 2, 16)
    t = np.linspace(-window[1] / 2, window[1] / 2, 16)
    X, Y, T = np.meshgrid(x, x, t)
    field = np.exp(-(X**2 + Y**2) / waist**2 - (T / duration) ** 2).astype(
        PRECISION_COMPLEX
    )

    def run(steps):
        solver = make_solver(backend, n=16, NZ=16, n2=0.0, alpha=0)
        return as_numpy(
            solver,
            solver.out_field(
                field.copy(),
                L,
                delta_z=L / steps,
                verbose=False,
                plot=False,
                splitting=Splitting.STRANG,
                method=Method.SPLIT_STEP,
            ),
        )

    coarse, fine = run(4), run(16)
    difference = np.max(np.abs(coarse - fine)) / np.max(np.abs(fine))
    assert difference < 1e-5, (
        f"a linear run changed by {difference:.3e} when the step count did, "
        f"so something in the propagator is not scaled by the step. "
        f"(Backend {backend})"
    )


@pytest.mark.skipif(not NLSE_3d.__CUPY_AVAILABLE__, reason="CuPy not available")
def test_retrieve_arrays_from_gpu() -> None:
    alpha = 20
    Isat = 10e4
    n2 = -1.6e-9
    V = 1e-4 * np.random.random((N, N, NZ)).astype(np.float32)
    alpha = np.repeat(alpha, 2)
    alpha = alpha[..., np.newaxis, np.newaxis]
    n2 = np.repeat(n2, 2)
    n2 = n2[..., np.newaxis, np.newaxis]
    Isat = np.repeat(Isat, 2)
    Isat = Isat[..., np.newaxis, np.newaxis]
    simu = make_solver("CUPY", alpha=alpha, n2=n2, V=V, Isat=Isat)
    simu.propagator = simu._build_propagator(np.complex64, DZ_TEST)
    simu._send_arrays_to_gpu()
    for name in ("propagator", "V"):
        assert isinstance(getattr(simu, name), cp.ndarray), f"{name} not on the GPU"
    # Batched parameters stay on the host: the kernels take one member's
    # scalars per launch.
    for name in ("alpha", "n2", "I_sat"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} left the host"
    simu._retrieve_arrays_from_gpu()
    for name in ("propagator", "V", "alpha", "n2", "I_sat"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} not back on host"
