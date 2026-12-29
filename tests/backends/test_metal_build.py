"""libnlse_metal as built: what needs the library but no Metal device.

No module-level skip: macOS always builds the library (native/CMakeLists.txt),
so there a missing one fails, and a runner without a device still runs these.
"""

import ctypes
import sys

import pytest
from NLSE._native import find_library, library_filename, load_library, search_dirs

# Installed beside the library by native/metal/CMakeLists.txt, with the first
# line each licence file starts with.
LICENCES = {"LICENSE.VkFFT": "MIT License", "LICENSE.metal-cpp": "Apache License"}
# VkFFTGetVersion() of the VkFFT native/metal/vkfft.cmake fetches, 1.3.4.
VKFFT_1_3_4 = 10304
# Bytes of the error buffers handed to the library.
ERROR_BYTES = 256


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


def test_the_device_is_the_one_mlx_names(metal_step):
    """An empty name makes every Metal test module skip itself."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    assert metal_step.device_name() == mx.device_info()["device_name"]


def test_an_empty_grid_raises(metal_step):
    """The library refuses a grid without points, before it looks for a device."""
    with pytest.raises(RuntimeError, match="grid must be"):
        metal_step.MetalStep((0, 8))


def test_an_empty_batch_raises(metal_step):
    """The library refuses a batch without fields, before it looks for a device."""
    with pytest.raises(RuntimeError, match="batch must be"):
        metal_step.MetalStep((8, 8), batch=0)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("nlse_metal_rows", (1,)),
        ("nlse_metal_columns", (1,)),
        ("nlse_metal_grid", (1,)),
        ("nlse_metal_members", ()),
        ("nlse_metal_response", ()),
    ],
)
def test_a_buffer_of_a_null_step_is_null(metal_step, name, args):
    """Each sub-step, members and response accessor answers nullptr."""
    assert getattr(metal_step._library(), name)(None, *args) is None


def test_the_calls_on_a_null_step_fail_without_raising(metal_step):
    """The size, response shape, prepare, encode, error and destroy of a null step: no throw."""
    lib = metal_step._library()
    params = ctypes.byref(metal_step.run_params(1, after=(0.0,)))
    assert lib.nlse_metal_context_bytes(None) == -1
    assert lib.nlse_metal_response_shape(None, None) == 1
    assert lib.nlse_metal_prepare(None, params, ctypes.c_longlong(0)) == 1
    assert lib.nlse_metal_encode(None, params, None, None, None) == 1
    assert lib.nlse_metal_last_error(None) == b"null step"
    lib.nlse_metal_destroy(None)


def test_a_request_without_somewhere_to_write_fails(metal_step):
    """A create without ``out``, and a device name without room, return 1."""
    lib = metal_step._library()
    error = ctypes.create_string_buffer(ERROR_BYTES)
    assert lib.nlse_metal_create(1, 8, 8, 1, 0, 0, None, error, ERROR_BYTES) == 1
    assert error.value == b"out is null"
    assert lib.nlse_metal_device_name(None, ERROR_BYTES) == 1
    assert lib.nlse_metal_device_name(error, 0) == 1
