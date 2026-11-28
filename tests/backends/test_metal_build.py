"""libnlse_metal as built: what needs the library but no Metal device.

No module-level skip: macOS always builds the library (native/CMakeLists.txt),
so there a missing one fails, and a runner without a device still runs these.
"""

import sys

import pytest
from NLSE._native import find_library, library_filename, load_library, search_dirs

# Installed beside the library by native/metal/CMakeLists.txt, with the first
# line each licence file starts with.
LICENCES = {"LICENSE.VkFFT": "MIT License", "LICENSE.metal-cpp": "Apache License"}
# VkFFTGetVersion() of the VkFFT native/metal/vkfft.cmake fetches, 1.3.4.
VKFFT_1_3_4 = 10304


@pytest.fixture
def metal_step():
    """Return the wrapper module once the library loads; fail on macOS if not."""
    try:
        load_library("metal")
    except (FileNotFoundError, ImportError) as error:
        if sys.platform == "darwin":
            pytest.fail(f"libnlse_metal is not built on macOS: {error}")
        pytest.skip(f"libnlse_metal is built on macOS only: {error}")
    from NLSE.kernels import metal_step

    return metal_step


def test_the_licences_of_what_is_compiled_in_ship_beside_the_library(metal_step):
    """VkFFT's and metal-cpp's licences are installed where the library is."""
    library = find_library(library_filename("metal"), search_dirs())
    for name, start in LICENCES.items():
        assert (library.parent / name).read_text().lstrip().startswith(start)


def test_the_library_names_the_vkfft_it_compiles_in(metal_step):
    """The VkFFT release the build fetched."""
    assert metal_step.vkfft_version() == VKFFT_1_3_4


def test_an_empty_grid_raises(metal_step):
    """The library refuses a grid without points, before it looks for a device."""
    with pytest.raises(RuntimeError, match="grid must be"):
        metal_step.MetalStep(0, 8)
