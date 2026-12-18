"""Every rotation of the field adds its change: the amplitude keeps to float32's floor."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS
from NLSE import ChiTable, CNLSE_1d, Method, NLSE_1d, Splitting
from scipy.constants import c, epsilon_0

NX = 512
WINDOW = 6e-3  # m
WAIST = 0.5e-3  # m
POWER = 1.0  # W/m, the line's power per unit length
LENGTH = 5e-4  # m
STEPS = 2000
WAVELENGTH = 780e-9  # m
# The field is where the intensity is above this part of its peak.
BRIGHT = 0.05
# Kerr phase a step at the peak, rad: n2 < 0 turns it by this much.
KERR_PHASE = 5e-3
# omega dz, rad, of the Rabi case (the solver turns the pair by half of it a step).
RABI_ANGLE = 1e-2
# n12 over n2, and the second component's amplitude over the first's.
CROSS_RATIO = 0.5
SECOND_AMPLITUDE = 0.5
# Bound on the rms over the bright points of |out| / |ref| - 1. CPU float32, which
# adds its change, errs 1.9e-6 (its float32 floor); a cosine rounded near 1 errs
# 1.6e-5 to 5.5e-5 on every GPU backend (docs/optimization-log.md, "The rotation
# adds its change").
ROTATION_RMS_BOUND = 6e-6
# The field's intensity is c eps0 |E|^2 / 2 (NLSE's convention), whence the 2.
INTENSITY_FACTOR = 2.0
# The Gaussian line's intensity exp(-2 x^2 / w^2) has the 1/e^2 radius w, and
# integrates to peak * w * sqrt(pi / 2).
GAUSSIAN_AREA = np.sqrt(np.pi / 2)
PEAK = POWER / (WAIST * GAUSSIAN_AREA)  # W/m^2
# n2 (m^2/W) that turns the peak by KERR_PHASE a step: k n2 I dz.
KERR_N2 = -KERR_PHASE * STEPS / (2 * np.pi / WAVELENGTH * PEAK * LENGTH)
TABLE_DECADES = (-3, 8)  # the table's intensities, 1e-3 to 1e8 W/m^2: PEAK is inside
TABLE_POINTS_PER_DECADE = 1024
# Cases: the solver, n2 (m^2/W), omega (1/m), and whether n2 is given as a chi(I) table.
CASES = {
    "kerr": (NLSE_1d, KERR_N2, None, False),
    "coupled-kerr": (CNLSE_1d, KERR_N2, None, False),
    "rabi": (CNLSE_1d, 0.0, RABI_ANGLE * STEPS / LENGTH, False),
    "chi": (NLSE_1d, KERR_N2, None, True),
}


def kerr_table(n2):
    """Return the lossless Kerr medium ``chi = 2 n2 I`` as a ChiTable."""
    low, high = TABLE_DECADES
    grid = np.logspace(low, high, (high - low) * TABLE_POINTS_PER_DECADE + 1)
    return ChiTable.from_arrays(
        grid,
        (2 * n2 * grid).astype(complex),
        0j,
        wavelength=WAVELENGTH,
        points_per_decade=TABLE_POINTS_PER_DECADE,
    )


def run_amplitude(backend, dtype, case):
    """Return the amplitude after the run, sqrt of the components' |A|^2 summed."""
    solver, n2, omega, as_table = CASES[case]
    coupled = solver is CNLSE_1d
    extra = {"n12": CROSS_RATIO * n2, "omega": omega} if coupled else {}
    simu = solver(
        alpha=0,
        power=POWER,
        window=WINDOW,
        n2=0.0 if as_table else n2,
        V=None,
        L=LENGTH,
        NX=NX,
        wvl=WAVELENGTH,
        backend=backend,
        **extra,
    )
    if as_table:
        simu.chi = kerr_table(n2)
    amplitude = np.sqrt(INTENSITY_FACTOR * PEAK / (c * epsilon_0))
    line = amplitude * np.exp(-((simu.X.astype(np.float64) / WAIST) ** 2))
    field = np.stack([line, SECOND_AMPLITUDE * line]) if coupled else line
    out = simu.out_field(
        field.astype(dtype),
        LENGTH,
        delta_z=LENGTH / STEPS,
        method=Method.SPLIT_STEP,
        splitting=Splitting.LIE,
        normalize=False,
    )
    out = np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)
    if coupled:
        out = np.sqrt((np.abs(out) ** 2).sum(axis=0))
    return np.abs(out).reshape(-1)


def rms_error(backend, case):
    """Return the rms over the bright points of the float32 run's amplitude error."""
    ref = run_amplitude("CPU", np.complex128, case)
    out = run_amplitude(backend, np.complex64, case)
    bright = ref**2 > BRIGHT * ref.max() ** 2
    error = (out / ref)[bright] - 1
    return np.sqrt((error**2).mean())


@pytest.mark.parametrize("case", CASES)
def test_the_rotation_does_not_drift_the_amplitude(backend, case):
    rms = rms_error(backend, case)
    assert rms < ROTATION_RMS_BOUND, f"{backend} {case}: rms {rms:.2e}"


@pytest.mark.skipif("MLX" not in AVAILABLE_BACKENDS, reason="MLX's own graph")
@pytest.mark.parametrize("case", CASES)
def test_the_mlx_graph_rotation_does_not_drift_the_amplitude(case, monkeypatch):
    from NLSE.kernels import metal_step

    # Without libnlse_metal, MLX steps the run with mlx_kernels' graph.
    monkeypatch.setattr(metal_step, "available", lambda: False)
    rms = rms_error("MLX", case)
    assert rms < ROTATION_RMS_BOUND, f"MLX graph {case}: rms {rms:.2e}"
