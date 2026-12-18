"""The solved lossy step keeps the amplitude's mean, to the last rounding."""

import numpy as np
import pytest
from NLSE import Method, NLSE_1d, Splitting
from scipy.constants import c, epsilon_0

NX = 512
WINDOW = 6e-3  # m
WAIST = 0.5e-3  # m
POWER = 1.0  # W/m, the line's power per unit length
ALPHA = 200.0  # 1/m
LENGTH = 5e-4  # m
STEPS = 2000
# The field is where the intensity is above this part of its peak.
BRIGHT = 0.05
# Bound on |mean(|out| / |ref| - 1)|: 7 times the float32 rounding floor, whose
# std is 4.3e-7 over 24 amplitude scales of this run (CPU, 2026-12-18). A
# sqrt(1 - x) that rounds with a bias near 1 drifts by 3e-5 over STEPS steps.
LOSS_DRIFT_BOUND = 3e-6
# Isat in units of the peak intensity: saturation is felt, not dominant.
ISAT_OVER_PEAK = 2.0
# The field's intensity is c eps0 |E|^2 / 2 (NLSE's convention), whence the 2.
INTENSITY_FACTOR = 2.0
# The Gaussian line's intensity exp(-2 x^2 / w^2) has the 1/e^2 radius w, and
# integrates to peak * w * sqrt(pi / 2).
GAUSSIAN_AREA = np.sqrt(np.pi / 2)


def run_field(backend, dtype, nl_length):
    """Return the field after the run, as complex128 numpy."""
    peak = POWER / (WAIST * GAUSSIAN_AREA)  # W/m^2
    simu = NLSE_1d(
        alpha=ALPHA,
        power=POWER,
        window=WINDOW,
        n2=0,
        V=None,
        L=LENGTH,
        NX=NX,
        Isat=ISAT_OVER_PEAK * peak,
        nl_length=nl_length,
        backend=backend,
    )
    amplitude = np.sqrt(INTENSITY_FACTOR * peak / (c * epsilon_0))
    field = (amplitude * np.exp(-((simu.X.astype(np.float64) / WAIST) ** 2))).astype(
        dtype
    )
    out = simu.out_field(
        field,
        LENGTH,
        delta_z=LENGTH / STEPS,
        method=Method.SPLIT_STEP,
        splitting=Splitting.LIE,
        normalize=False,
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128).reshape(-1)


@pytest.mark.parametrize("nl_length", [0.0, 1e-5])
def test_the_loss_does_not_drift_the_amplitude(backend, nl_length):
    ref = run_field("CPU", np.complex128, nl_length)
    out = run_field(backend, np.complex64, nl_length)
    bright = np.abs(ref) ** 2 > BRIGHT * np.abs(ref).max() ** 2
    drift = (np.abs(out) / np.abs(ref))[bright].mean() - 1
    assert abs(drift) < LOSS_DRIFT_BOUND, f"{backend}: drift {drift:+.2e}"
