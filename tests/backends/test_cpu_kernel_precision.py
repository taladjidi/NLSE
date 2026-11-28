"""The complex64 CPU kernels round like double: rotations and the Rabi coupling."""

import numpy as np
import pytest
from NLSE.kernels import cpu
from NLSE.solvers.step_size import DEFAULT_PHASE_PER_STEP

# One rounding of a float32, relative to the value: half an ulp just above 1.
UNIT = 2.0**-24
# Points per side. 2**18 points put the statistical error of a mean rounding
# error (about 0.6 UNIT a point) near 0.001 UNIT.
GRID = 512
# Step (m) and saturation (W/m^2) of the rotation tests: the phase is then
# g * |A|^2, and |A| <= 1 holds it to the largest the solver takes by default.
DELTA_Z = 1.0
I_SAT = np.inf
G = float(np.float32(DEFAULT_PHASE_PER_STEP))
# Smallest |A| sampled, so that an error relative to |A| stays meaningful.
MODULUS_MIN = 0.1
# Largest error of a rotation, in UNIT * |A|. Rounding A once is 1; the phase's
# own rounding adds its relative error times the phase. Measured 1.02.
ROTATION_ERROR_MAX = 1.5
# Largest mean of |out|^2 / |in|^2 - 1 over the grid, in UNIT. Measured 0.003;
# multiplying by a float32 cosine instead gives -0.04.
MODULUS_BIAS_MAX = 0.01
# Rabi angle (rad) of the power test, and the largest mean change of the total
# power it may leave, in UNIT. Measured 0.002; cos and sin rounded to float32
# move it by up to 1.
RABI_ANGLE = 1.11
RABI_POWER_BIAS_MAX = 0.01


def _unit_disc_field(seed):
    """Return a complex64 field with MODULUS_MIN <= |A| <= 1 and any phase."""
    rng = np.random.default_rng(seed)
    modulus = rng.uniform(MODULUS_MIN, 1.0, (GRID, GRID))
    direction = rng.standard_normal((GRID, GRID, 2)).view(np.complex128)[..., 0]
    return (modulus * direction / np.abs(direction)).astype(np.complex64)


def _power(field):
    """Return |field|^2 in float64."""
    return np.abs(field.astype(np.complex128)) ** 2


def _rotated_fused(field):
    """Turn a field by its Kerr phase with the kernel that reads |A|^2 itself."""
    return cpu._square_mod_nl_prop(field.copy(), DELTA_Z, 0.0, G, I_SAT)


def _rotated_split(field):
    """Turn a field by its Kerr phase with the kernel that is handed |A|^2."""
    intensity = cpu.square_mod(field, np.empty(field.shape, dtype=np.float32))
    return cpu._nl_prop_without_V(field.copy(), intensity, DELTA_Z, 0.0, G, I_SAT)


@pytest.mark.parametrize("rotated", [_rotated_fused, _rotated_split])
def test_lossless_rotation_rounds_once_and_keeps_the_modulus(rotated):
    """A * exp(i g |A|^2 dz) in float32 is the double result, rounded once."""
    field = _unit_disc_field(seed=0)
    out = rotated(field)
    assert out.dtype == np.complex64
    exact = field * np.exp(1j * G * DELTA_Z * _power(field))
    error = np.abs(out - exact) / np.abs(exact) / UNIT
    assert error.max() <= ROTATION_ERROR_MAX
    bias = np.mean(_power(out) / _power(field) - 1) / UNIT
    assert abs(bias) <= MODULUS_BIAS_MAX


def test_rabi_coupling_keeps_the_total_power():
    """The Rabi rotation of two complex64 fields leaves |A1|^2 + |A2|^2 alone."""
    first, second = _unit_disc_field(seed=1), _unit_disc_field(seed=2)
    before = _power(first) + _power(second)
    out_1, out_2 = cpu._rabi_coupling(first, second, DELTA_Z, RABI_ANGLE)
    bias = np.mean((_power(out_1) + _power(out_2)) / before - 1) / UNIT
    assert abs(bias) <= RABI_POWER_BIAS_MAX
