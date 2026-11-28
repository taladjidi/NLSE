"""libnlse_metal: what ships beside it."""

import pytest
from NLSE._native import find_library, library_filename, load_library, search_dirs

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

# Installed beside the library by native/metal/CMakeLists.txt, with the first
# line each licence file starts with.
LICENCES = {"LICENSE.VkFFT": "MIT License", "LICENSE.metal-cpp": "Apache License"}


def test_the_licences_of_what_is_compiled_in_ship_beside_the_library():
    """VkFFT's and metal-cpp's licences are installed where the library is."""
    library = find_library(library_filename("metal"), search_dirs())
    for name, start in LICENCES.items():
        assert (library.parent / name).read_text().lstrip().startswith(start)
