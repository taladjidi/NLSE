"""DDGPE's reservoir kernel on every backend, against the map in NumPy float64."""

import numpy as np
import pytest
from NLSE.backends import get_backend

# One component of a 3-member batch.
SHAPE = (3, 8, 8)
# amplitude, decay, gain, phase_n, phase_i: distinct, so a swapped pair shows.
UNBATCHED = (0.97, 0.9, 0.05, -0.3, -0.02)
# The same five, one value per member.
BATCHED = tuple(
    value * np.array([1.0, 0.8, 1.3]).reshape(3, 1, 1) for value in UNBATCHED
)
# Only phase_n per member: the others stay one value for the batch.
ONE_BATCHED = (*UNBATCHED[:3], BATCHED[3], UNBATCHED[4])
# Relative error against the float64 map: about 10x the largest over 200 seeds,
# 2.5e-7 (CL, M3 Max; MLX 2.2e-7, CUPY 1.9e-7 on an RTX 3050, CPU 6.0e-8) in
# complex64 and 5.7e-16 (CPU; CL and CUPY in double on the RTX 3050's box) in
# complex128.
RTOL = {np.complex64: 3e-6, np.complex128: 1e-14}
# i, dimensionless: the exciton's phase factor is exp(i theta).
IMAGINARY_UNIT = 1j
# Operands a kernel must refuse: the argument replaced (1 is A2, 2 is n), its
# shape and dtype, and the error. A2 or n of one member, n of another batch,
# a real A2, a complex n.
FAULTS = {
    "second_shape": (1, SHAPE[1:], np.complex64, ValueError),
    "density_shape": (2, SHAPE[1:], np.float32, ValueError),
    "density_members": (2, (SHAPE[0] + 1, *SHAPE[1:]), np.float32, ValueError),
    "second_real": (1, SHAPE, np.float32, TypeError),
    "density_complex": (2, SHAPE, np.complex64, TypeError),
}


def reference(a1, a2, n, coefficients):
    """Map one step of the reservoir sub-flow in complex128 and float64.

    Args:
        a1 (np.ndarray): Exciton component.
        a2 (np.ndarray): Cavity component.
        n (np.ndarray): Reservoir density.
        coefficients (tuple):
            amplitude (on both components), decay (of the reservoir), gain
            (reservoir per unit of intensity), phase_n and phase_i (exciton
            phase per unit of reservoir and of intensity), floats or arrays.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The mapped a1, a2 and n.
    """
    amplitude, decay, gain, phase_n, phase_i = coefficients
    a1 = a1.astype(np.complex128)
    a2 = a2.astype(np.complex128)
    n = n.astype(np.float64)
    intensity = np.abs(a1) ** 2 + np.abs(a2) ** 2
    theta = phase_n * n + phase_i * intensity
    return (
        amplitude * np.exp(IMAGINARY_UNIT * theta) * a1,
        amplitude * a2,
        decay * n + gain * intensity,
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "coefficients",
    [UNBATCHED, BATCHED, ONE_BATCHED],
    ids=["scalar", "per_member", "one_per_member"],
)
def test_reservoir_step_is_the_map(backend, dtype, coefficients):
    """Every backend maps the exciton, the cavity and the reservoir as the reference."""
    device = get_backend(backend)
    if dtype == np.complex128 and not device.supports_double_precision():
        pytest.skip(f"{backend} has no complex128 here")
    rng = np.random.default_rng(0)
    a1 = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(dtype)
    a2 = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(dtype)
    n = rng.random(SHAPE).astype(a1.real.dtype)
    expected = reference(a1, a2, n, coefficients)
    mapped = device.kernels.reservoir_step(
        device.from_numpy(a1.copy()),
        device.from_numpy(a2.copy()),
        device.from_numpy(n.copy()),
        *coefficients,
    )
    for got, want in zip(mapped, expected, strict=True):
        np.testing.assert_allclose(
            np.asarray(device.to_numpy(got)), want, rtol=RTOL[dtype]
        )


@pytest.mark.parametrize("fault", FAULTS)
def test_reservoir_step_refuses_operands_it_cannot_map(backend, fault):
    """An A2 or n of another shape or width is refused before any write."""
    device = get_backend(backend)
    position, shape, dtype, error = FAULTS[fault]
    operands = [
        np.zeros(SHAPE, np.complex64),
        np.zeros(SHAPE, np.complex64),
        np.zeros(SHAPE, np.float32),
    ]
    operands[position] = np.zeros(shape, dtype)
    uploaded = [device.from_numpy(operand) for operand in operands]
    with pytest.raises(error, match="reservoir_step"):
        device.kernels.reservoir_step(*uploaded, *UNBATCHED)


def test_reservoir_step_refuses_one_array_as_both_components(backend):
    """A1 passed as A2 too would be written twice: it is refused."""
    device = get_backend(backend)
    field = device.from_numpy(np.zeros(SHAPE, np.complex64))
    density = device.from_numpy(np.zeros(SHAPE, np.float32))
    with pytest.raises(ValueError, match="reservoir_step"):
        device.kernels.reservoir_step(field, field, density, *UNBATCHED)
