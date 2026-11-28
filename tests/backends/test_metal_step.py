"""libnlse_metal through its numpy wrapper, against numpy and closed forms."""

import numpy as np
import pytest
from NLSE._native import find_library, library_filename, load_library, search_dirs

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.kernels.metal_step import MetalStep, device_name, vkfft_version

if device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

# Installed beside the library by native/metal/CMakeLists.txt, with the first
# line each licence file starts with.
LICENCES = {"LICENSE.VkFFT": "MIT License", "LICENSE.metal-cpp": "Apache License"}
# Rows and columns of unequal length, so that swapping them shows.
NY, NX = 32, 64
# VkFFTGetVersion() of the VkFFT native/metal/vkfft.cmake fetches, 1.3.4.
VKFFT_1_3_4 = 10304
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


def test_the_licences_of_what_is_compiled_in_ship_beside_the_library():
    """VkFFT's and metal-cpp's licences are installed where the library is."""
    library = find_library(library_filename("metal"), search_dirs())
    for name, start in LICENCES.items():
        assert (library.parent / name).read_text().lstrip().startswith(start)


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


def test_an_empty_grid_raises():
    """The library refuses a grid without points, and says so."""
    with pytest.raises(RuntimeError, match="grid must be"):
        MetalStep(0, NX)


def test_negative_steps_raise(step):
    """A negative number of steps is refused, and the context still runs."""
    with pytest.raises(RuntimeError, match="n_steps"):
        step.run(-1, 1.0, 0.0, 0.0, 0.0, 0.0, False)
    step.run(0, 1.0, 0.0, 0.0, 0.0, 0.0, False)


def test_the_library_names_its_device_and_vkfft():
    """A device name, and the VkFFT release the build fetched."""
    assert device_name() != ""
    assert vkfft_version() == VKFFT_1_3_4
