"""DDGPE's noise kernel on every backend: Philox4x32-10 and Box-Muller, bit for bit."""

import noise_reference
import numpy as np
import pytest
from NLSE.backends import get_backend

# Random123's known answers for Philox4x32-10 (tests/kat_vectors of
# github.com/DEShawResearch/random123): four counter words, two key words, then
# the four output words.
PHILOX_KNOWN_ANSWERS = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF,) * 4,
        (0xFFFFFFFF,) * 2,
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]
# Fields the kernel must add the oracle's noise to: shape and grid rank. A batch
# of coupled fields; an odd count, whose last pair of words has one element; one
# element; 29997 pairs, over the CPU's 4096-pair tasks, in grids of 9999 elements,
# so pairs and 256-pair blocks straddle grids (native/cpu/noise.cpp).
NOISE_SHAPES = [
    ((3, 2, 32, 32), 2),
    ((3, 5, 7), 2),
    ((1,), 1),
    ((3, 2, 101, 99), 2),
]
# A key and a draw with both 32-bit words nonzero, so a dropped or swapped word shows.
NOISE_SEED = 2**64 - 5
NOISE_DRAW = 2**33 + 7
# Each quadrature's deviation, per grid: from SCALE_LOW up, distinct per grid.
SCALE_LOW = 0.5
# The oracle's statistics test: complex normals drawn, then the tolerance in
# sampling errors. A false failure at 5 sigma is ~6e-7 per check.
STAT_COUNT = 2**21
STAT_SEED = 12345
SIGMAS = 5
# Var(x^2) = 2 and Var(x^4) = E x^8 - 9 = 96 for a standard normal x.
VAR_OF_SQUARE = 2
VAR_OF_FOURTH = 96
NORMAL_FOURTH_MOMENT = 3
# The largest |x| the generator reaches: sqrt(-2 ln 2^-24), its smallest u being 2^-24.
TAIL_LIMIT = np.sqrt(-2 * np.log(2.0**-24))


@pytest.mark.parametrize("counter, key, expected", PHILOX_KNOWN_ANSWERS)
def test_the_reference_philox_gives_random123s_known_answers(counter, key, expected):
    """The oracle's Philox4x32-10 is Random123's, word for word."""
    words = noise_reference.philox4x32(*counter, *key)
    assert tuple(int(w) for w in words) == expected


def test_the_reference_draws_standard_normals():
    """Each quadrature has mean 0, variance 1 and fourth moment 3, within 5 sigma."""
    real, imag = noise_reference.normals(STAT_COUNT, STAT_SEED, 0)
    x = np.concatenate([real, imag]).astype(np.float64)
    n = x.size
    assert abs(x.mean()) < SIGMAS / np.sqrt(n)
    assert abs(x.var() - 1) < SIGMAS * np.sqrt(VAR_OF_SQUARE / n)
    fourth = np.mean(x**4)
    assert abs(fourth - NORMAL_FOURTH_MOMENT) < SIGMAS * np.sqrt(VAR_OF_FOURTH / n)
    assert np.abs(x).max() <= TAIL_LIMIT
    np.testing.assert_allclose(
        np.corrcoef(real, imag)[0, 1], 0, atol=SIGMAS / np.sqrt(n)
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape, grid_rank", NOISE_SHAPES)
def test_the_kernel_adds_the_reference_noise(backend, shape, grid_rank, dtype):
    """Every backend adds the oracle's noise, scaled per grid, bit for bit."""
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    rng = np.random.default_rng(0)
    start = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    scales = SCALE_LOW + rng.random(shape[:-grid_rank])
    A = device.from_numpy(start.copy())
    device.kernels.add_noise(A, grid_rank, scales, NOISE_SEED, NOISE_DRAW)
    expected = noise_reference.add_noise(
        start, grid_rank, scales, NOISE_SEED, NOISE_DRAW
    )
    np.testing.assert_array_equal(np.asarray(device.to_numpy(A)), expected)


def test_the_kernel_refuses_scales_that_are_not_one_per_grid(backend):
    """A scale per member of a coupled field, the components forgotten, is refused."""
    device = get_backend(backend)
    A = device.from_numpy(np.zeros((3, 2, 8, 8), np.complex64))
    with pytest.raises(ValueError, match="one scale per grid"):
        device.kernels.add_noise(A, 2, np.ones(3), NOISE_SEED, NOISE_DRAW)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_kernel_takes_scales_changed_between_calls(backend, dtype):
    """Scales changed in place after a call are the next call's scales."""
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    shape, grid_rank = NOISE_SHAPES[0]
    start = np.zeros(shape, dtype)
    scales = np.full(shape[:-grid_rank], SCALE_LOW)
    A = device.from_numpy(start.copy())
    device.kernels.add_noise(A, grid_rank, scales, NOISE_SEED, NOISE_DRAW)
    expected = noise_reference.add_noise(
        start, grid_rank, scales, NOISE_SEED, NOISE_DRAW
    )
    scales *= 2
    device.kernels.add_noise(A, grid_rank, scales, NOISE_SEED, NOISE_DRAW + 1)
    expected = noise_reference.add_noise(
        expected, grid_rank, scales, NOISE_SEED, NOISE_DRAW + 1
    )
    np.testing.assert_array_equal(np.asarray(device.to_numpy(A)), expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape, grid_rank", NOISE_SHAPES)
def test_a_map_of_each_grids_scale_adds_its_bits(backend, shape, grid_rank, dtype):
    """One scale per grid, its map on the host and on the device: the same bits."""
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    rng = np.random.default_rng(1)
    start = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    scales = (SCALE_LOW + rng.random(shape[:-grid_rank])).astype(start.real.dtype)
    host_map = np.ascontiguousarray(
        np.broadcast_to(scales.reshape(scales.shape + (1,) * grid_rank), shape)
    )
    got = []
    for given in (scales, host_map, device.from_numpy(host_map)):
        A = device.from_numpy(start.copy())
        device.kernels.add_noise(A, grid_rank, given, NOISE_SEED, NOISE_DRAW)
        got.append(np.asarray(device.to_numpy(A)))
    expected = noise_reference.add_noise(
        start, grid_rank, scales, NOISE_SEED, NOISE_DRAW
    )
    for field in got:
        np.testing.assert_array_equal(field, expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape, grid_rank", NOISE_SHAPES)
def test_the_kernel_adds_the_reference_noise_scaled_per_element(
    backend, shape, grid_rank, dtype
):
    """A map of distinct scales, on the host and on the device, scales each element."""
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    rng = np.random.default_rng(2)
    start = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    scales = (SCALE_LOW + rng.random(shape)).astype(start.real.dtype)
    expected = noise_reference.add_noise(
        start, grid_rank, scales, NOISE_SEED, NOISE_DRAW
    )
    for given in (scales, device.from_numpy(scales)):
        A = device.from_numpy(start.copy())
        device.kernels.add_noise(A, grid_rank, given, NOISE_SEED, NOISE_DRAW)
        np.testing.assert_array_equal(np.asarray(device.to_numpy(A)), expected)


def test_the_kernel_refuses_a_map_not_of_the_fields_shape(backend):
    """A map of one member's grid, under a batch of three, is refused."""
    device = get_backend(backend)
    A = device.from_numpy(np.zeros((3, 8, 8), np.complex64))
    with pytest.raises(ValueError, match="one per element"):
        device.kernels.add_noise(A, 2, np.ones((8, 8)), NOISE_SEED, NOISE_DRAW)


def test_the_kernel_refuses_a_device_map_off_the_fields_width(backend):
    """An int32 map on the device, under a complex64 field, is not converted."""
    device = get_backend(backend)
    if not device.is_device_backend:
        pytest.skip(f"{backend} converts a host map")
    A = device.from_numpy(np.zeros((3, 8, 8), np.complex64))
    scales = device.from_numpy(np.ones((3, 8, 8), np.int32))
    with pytest.raises(TypeError, match="device map"):
        device.kernels.add_noise(A, 2, scales, NOISE_SEED, NOISE_DRAW)
