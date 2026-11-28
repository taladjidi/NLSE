"""libnlse_metal through its numpy wrapper, against numpy and closed forms."""

import numpy as np
import pytest
from NLSE._native import load_library

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.kernels.metal_step import MetalStep, device_name

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

# What needs the library but no device is in test_metal_build.py.
# Rows and columns of unequal length, so that swapping them shows.
NY, NX = 32, 64
# The nonlinear step's constants: its phase stays below pi on the seeded field.
NL_DZ, NL_G, NL_INV_ISAT = 0.3, 0.7, 0.1
# Relative error of one nonlinear step: sin and cos each within 2^-13 on
# [-pi, pi] with fast math (Metal Shading Language 4.1, Table 8.2); 2.1e-7
# measured on an M3 Max.
NL_TOL = 2 * 2.0**-13
# Relative errors of the transforms, 10 times those measured on an M3 Max:
# 4.6e-7 after 3 round trips, 4.9e-7 for the plane wave's one step.
ROUND_TRIP_TOL = 5e-6
PLANE_WAVE_TOL = 5e-6
# The plane wave's wavenumbers, in bins along y and x.
KY, KX = 3, 5
# Grids with a prime factor above 13, which VkFFT transforms by Bluestein's
# (17, 39 = 3 x 13 aside) or Rader's algorithm, whose set-up released
# autoreleased objects twice before vkfft_metal_autorelease.patch: 34x34 and
# 170x170 crashed. 2.5e-7 to 3.6e-7 against complex128 measured on an M3 Max.
NON_SMOOTH_GRIDS = [(34, 34), (170, 170), (17, 39)]
NON_SMOOTH_TOL = 5e-6
# Phases about 50 rad, far past the [-pi, pi] the fast sin and cos are
# specified on: held to that range's bound, each device reducing the argument
# its own way (1.7e-7 measured on an M3 Max, 6.3e-6 on GitHub's macOS runner).
# The solver's step limit keeps such phases to where the field is weak.
LARGE_PHASE, LARGE_PHASE_SPREAD = 50.0, 0.1
LARGE_PHASE_TOL = NL_TOL


def random_field(seed: int = 0) -> np.ndarray:
    """Return a seeded complex64 field of standard normal parts."""
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, NY, NX))
    return (parts[0] + 1j * parts[1]).astype(np.complex64)


def nonlinear_reference(field: np.ndarray, potential: np.ndarray | None) -> tuple:
    """Return one nonlinear step in complex128, and its largest phase."""
    a = field.astype(np.complex128)
    intensity = np.abs(a) ** 2
    phase = NL_DZ * NL_G * intensity / (1 + NL_INV_ISAT * intensity)
    if potential is not None:
        phase = phase + NL_DZ * potential
    return a * np.exp(1j * phase), float(np.max(np.abs(phase)))


def relative_error(got: np.ndarray, expected: np.ndarray) -> float:
    """Return ``max |got - expected| / max |expected|``."""
    return float(np.max(np.abs(got - expected)) / np.max(np.abs(expected)))


@pytest.fixture
def step():
    """Yield a step on the test grid, freed afterwards."""
    step = MetalStep(NY, NX)
    yield step
    step.close()


def test_a_nonlinear_step_matches_numpy(step):
    """``A exp(i dz (g I / (1 + I / Isat) + V))``, the opening half step alone."""
    field = random_field()
    potential = np.random.default_rng(1).random((NY, NX), dtype=np.float32)
    expected, largest = nonlinear_reference(field, potential)
    assert largest < np.pi
    step.field[...] = field
    step.potential[...] = potential
    step.run(0, 0.0, NL_DZ, 0.0, NL_G, NL_INV_ISAT, True)
    assert relative_error(step.field, expected) <= NL_TOL


def test_a_phase_of_50_radians_matches_numpy(step):
    """``A exp(i dz V)`` with dz V about 50 rad: the sine and cosine still hold."""
    rng = np.random.default_rng(4)
    field = np.exp(2j * np.pi * rng.random((NY, NX))).astype(np.complex64)
    spread = rng.uniform(1 - LARGE_PHASE_SPREAD, 1 + LARGE_PHASE_SPREAD, (NY, NX))
    potential = (LARGE_PHASE * spread).astype(np.float32)
    expected = field.astype(np.complex128) * np.exp(1j * potential.astype(np.float64))
    step.field[...] = field
    step.potential[...] = potential
    step.run(0, 0.0, 1.0, 0.0, 0.0, 0.0, True)
    assert relative_error(step.field, expected) <= LARGE_PHASE_TOL


def test_without_a_potential_its_buffer_is_not_read(step):
    """``has_v=False`` ignores the potential, NaN as it is here."""
    field = random_field()
    expected, _ = nonlinear_reference(field, None)
    step.field[...] = field
    step.potential[...] = np.nan
    step.run(0, 0.0, NL_DZ, 0.0, NL_G, NL_INV_ISAT, False)
    assert np.isfinite(step.field).all()
    assert relative_error(step.field, expected) <= NL_TOL


def test_a_round_trip_returns_the_field(step):
    """Factors of 1/N and 1 and no nonlinearity: three steps change nothing."""
    field = random_field()
    step.field[...] = field
    step.rows[...] = 1 / (NY * NX)
    step.columns[...] = 1
    step.run(3, 1.0, 0.0, 0.0, 0.0, 0.0, False)
    assert relative_error(step.field, field) <= ROUND_TRIP_TOL


def test_the_propagator_is_rows_times_columns(step):
    """A plane wave in bin (KY, KX) is multiplied by ``rows[KY] columns[KX]``."""
    y, x = np.mgrid[0:NY, 0:NX]
    wave = np.exp(2j * np.pi * (KY * y / NY + KX * x / NX))
    rng = np.random.default_rng(2)
    rows = np.exp(2j * np.pi * rng.random(NY))
    columns = np.exp(2j * np.pi * rng.random(NX))
    step.field[...] = wave
    step.rows[...] = rows / (NY * NX)
    step.columns[...] = columns
    step.run(1, 1.0, 0.0, 0.0, 0.0, 0.0, False)
    expected = wave * rows[KY] * columns[KX]
    assert relative_error(step.field, expected) <= PLANE_WAVE_TOL


@pytest.mark.parametrize(("ny", "nx"), NON_SMOOTH_GRIDS)
def test_a_non_smooth_grid_steps_as_numpy_does(ny, nx):
    """Bluestein and Rader grids: one linear step against complex128 numpy."""
    rng = np.random.default_rng(3)
    field = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    rows = np.exp(2j * np.pi * rng.random(ny))
    columns = np.exp(2j * np.pi * rng.random(nx))
    expected = np.fft.ifft2(np.fft.fft2(field) * rows[:, None] * columns[None, :])
    step = MetalStep(ny, nx)
    try:
        step.field[...] = field
        step.rows[...] = rows / (ny * nx)
        step.columns[...] = columns
        step.run(1, 1.0, 0.0, 0.0, 0.0, 0.0, False)
        assert relative_error(step.field, expected) <= NON_SMOOTH_TOL
    finally:
        step.close()


def test_negative_steps_raise(step):
    """A negative number of steps is refused, and the context still runs."""
    with pytest.raises(RuntimeError, match="n_steps"):
        step.run(-1, 1.0, 0.0, 0.0, 0.0, 0.0, False)
    step.run(0, 1.0, 0.0, 0.0, 0.0, 0.0, False)


def test_the_library_names_its_device():
    """A device name, since this module runs only where there is one."""
    assert device_name() != ""
