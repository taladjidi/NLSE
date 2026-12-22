"""Tests that every backend's coupled peak rate is float64 numpy's, member by member."""

from unittest import mock

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make, random_field
from NLSE import CNLSE, DDGPE
from NLSE.backends import get_backend
from NLSE.kernels import moments, pair_peak

# Members of the batch, and a component's grid: odd, so no group holds as many
# points as another.
MEMBERS = 3
GRID = (129, 65)
# g11, g12, g21, g22, Isat1 and Isat2 of each member, in the field's units: the
# second component's rate is the faster in member 1, the first's in the others,
# and each saturation is finite in one member and infinite in another.
MEDIUM = np.array(
    [
        [1.0, 0.3, 0.2, 0.5, 0.7, 3.0],
        [0.1, 0.2, 2.0, 1.5, np.inf, 0.4],
        [4e-3, 5e-3, 1e-3, 2e-3, 2.0, np.inf],
    ]
)
# The peak against float64 numpy, over the epsilon of the float it is computed in:
# the field's on a device (measured under 4 on Metal and OpenCL), double on the CPU.
PEAK_EPS = 16
# A component's points under one group (moments.GROUP) and under MLX's 8 elements.
SMALL_GRIDS = [(1, 1), (1, 3), (1, 7)]
# The solvers' grid, and a DDGPE on it: energies over hbar in rad/ps, lengths in um.
N = 64
H_BAR = 0.654  # meV ps
DDGPE_PARAMS = {
    "gamma": 0.1,
    "power": 1.0,
    "window": 256,
    "g": 1e-2 / H_BAR,
    "g12": 3e-3 / H_BAR,
    "omega": 5.07 / H_BAR,
    "T": 1,
    "omega_exc": 1484.44 / H_BAR,
    "omega_cav": 1482.76 / H_BAR,
    "detuning": 0.17 / H_BAR,
    "k_z": 27,
    "V": None,
    "NX": N,
    "NY": N,
}
# Amplitudes whose |A|^2, 1e-50 and 1e60, is outside float32's range (1.2e-38 to
# 3.4e38), and the factor on the saturations that keeps them in play.
OUTSIDE_FLOAT32 = {1e-25: 1e-37, 1e30: 1e30}


def constants(medium, grid=GRID):
    """Return the medium's rows as host_terms takes them, one value per member."""
    ones = (1,) * len(grid)
    return [column.reshape(-1, *ones) for column in medium.T]


def numpys(field, values):
    """Return each member's peak rate in float64 numpy, the formula written out."""
    A = field.astype(np.complex128)
    I1, I2 = np.abs(A[:, 0]) ** 2, np.abs(A[:, 1]) ** 2
    g11, g12, g21, g22, Isat1, Isat2 = values
    rate = np.maximum(g11 * I1 + g12 * I2, g21 * I1 + g22 * I2)
    return (rate / (1 + I1 / Isat1 + I2 / Isat2)).max(axis=(-2, -1))


def reduced(backend, field, values):
    """Return a backend's peak rates of a host batch of pairs."""
    terms = pair_peak.host_terms(values, field.shape[:-3], field.shape[-2:])
    if backend.is_device_backend:
        real = np.finfo(field.dtype).dtype
        terms = terms._replace(values=backend.from_numpy(terms.values.astype(real)))
    return backend.kernels.pair_peak(backend.from_numpy(field), terms)


def rtol(backend, dtype):
    """Return the tolerance of a backend's peak of a field."""
    computed = dtype if backend.is_device_backend else np.float64
    return PEAK_EPS * np.finfo(computed).eps


@pytest.fixture(params=AVAILABLE_BACKENDS)
def backend(request):
    """Each backend this machine has."""
    return get_backend(request.param)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("grid", [GRID, *SMALL_GRIDS], ids=str)
def test_the_peak_is_numpys_alone_and_in_a_batch(backend, grid, dtype):
    """Each member's peak is numpy's, and to the bit what it is alone."""
    if dtype == np.complex128 and not backend.supports_double_precision():
        pytest.skip("no double precision")
    field = random_field((MEMBERS, 2, *grid), dtype)
    got = reduced(backend, field, constants(MEDIUM))
    np.testing.assert_allclose(
        got, numpys(field, constants(MEDIUM)), rtol(backend, dtype)
    )
    for m in range(MEMBERS):
        alone = reduced(backend, field[m : m + 1], constants(MEDIUM[m : m + 1]))
        assert alone[0] == got[m]


def test_a_peak_anywhere_is_found(backend):
    """The first, the last and a middle point each hold the peak of a member."""
    field = 1e-3 * random_field((MEMBERS, 2, *GRID))
    for m, point in enumerate([(0, 0), (64, 31), (-1, -1)]):
        field[m, m % 2][point] = 1.0
    values = constants(MEDIUM)
    got = reduced(backend, field, values)
    np.testing.assert_allclose(got, numpys(field, values), rtol(backend, field.dtype))


@pytest.mark.parametrize("sets", [1, MEMBERS])
def test_a_medium_on_the_grid_is_read_point_by_point(backend, sets):
    """Constants that vary over the grid, shared by the members or each its own."""
    rng = np.random.default_rng(1)
    values = [0.1 + rng.random((sets, *GRID)) for _ in range(pair_peak.TERMS)]
    values[4][:, ::2] = np.inf
    field = random_field((MEMBERS, 2, *GRID))
    got = reduced(backend, field, values)
    np.testing.assert_allclose(got, numpys(field, values), rtol(backend, field.dtype))


@pytest.mark.parametrize("scale", OUTSIDE_FLOAT32, ids=str)
@pytest.mark.parametrize("saturated", [False, True])
def test_an_intensity_outside_float32(backend, scale, saturated):
    """|A|^2 under or over float32's range: the peak is still numpy's."""
    medium = MEDIUM.copy()
    medium[:, 4:] = medium[:, 4:] * OUTSIDE_FLOAT32[scale] if saturated else np.inf
    field = (scale * random_field((MEMBERS, 2, *GRID))).astype(np.complex64)
    want = numpys(field, constants(medium))
    assert np.all(np.isfinite(want)) and np.all(want > 0)
    got = reduced(backend, field, constants(medium))
    np.testing.assert_allclose(got, want, rtol(backend, field.dtype))


@pytest.mark.parametrize(
    "row, amplitudes, want",
    [
        ([2.0, 0.0, 0.0, 0.0, 1e-20, np.inf], (2.0**50, 2.0**50), 2e-20),
        ([0.0, 0.0, 0.0, 2.0, 1e-20, np.inf], (0.0, 2.0**50), 2.0**101),
    ],
    ids=["saturated", "empty_saturable"],
)
def test_a_saturation_far_under_the_intensity(backend, row, amplitudes, want):
    """I / Isat over float32's range, of a component that is there or is 0."""
    field = np.empty((1, 2, *GRID), np.complex64)
    field[:] = np.reshape(amplitudes, (2, 1, 1))
    got = reduced(backend, field, constants(np.array([row])))
    np.testing.assert_allclose(got, [want], rtol(backend, field.dtype))


@pytest.mark.parametrize("column", range(pair_peak.COUPLINGS))
def test_a_nan_coupling_is_kept(backend, column):
    """A NaN in any coupling makes its member's peak NaN, and no other's."""
    medium = MEDIUM.copy()
    medium[1, column] = np.nan
    field = np.ones((MEMBERS, 2, *GRID), np.complex64)
    got = reduced(backend, field, constants(medium))
    want = numpys(field, constants(medium))
    assert np.isnan(got[1])
    np.testing.assert_allclose(got[[0, 2]], want[[0, 2]], rtol(backend, field.dtype))


@pytest.mark.parametrize("bad", [np.nan, np.inf, complex(0, np.nan)], ids=str)
@pytest.mark.parametrize("component", [0, 1])
@pytest.mark.parametrize("rest", [0.0, 1.0])
def test_a_nan_spoils_its_member_alone(backend, bad, component, rest):
    """A NaN or inf element makes its member's peak numpy's NaN, and no other's."""
    field = rest * random_field((MEMBERS, 2, *GRID))
    field[1, component, 64, 32] = bad
    medium = np.where(np.isinf(MEDIUM), 5.0, MEDIUM)
    with np.errstate(invalid="ignore"):
        want = numpys(field, constants(medium))
    got = reduced(backend, field, constants(medium))
    assert np.isnan(want[1])
    np.testing.assert_allclose(got, want, rtol(backend, field.dtype))


def test_no_field_and_no_coupling_have_no_rate(backend):
    """0 for a field of zeros, and for a member whose couplings are all 0."""
    medium = MEDIUM.copy()
    medium[1, :4] = 0
    field = random_field((MEMBERS, 2, *GRID))
    field[0] = 0
    got = reduced(backend, field, constants(medium))
    assert got[0] == 0 and got[1] == 0 and got[2] > 0


def test_a_field_of_other_members_is_refused(backend):
    """The kernel would read past the field's end."""
    terms = pair_peak.host_terms(constants(MEDIUM), (MEMBERS,), GRID)
    with pytest.raises(ValueError, match="pair_peak reads 3 pairs"):
        backend.kernels.pair_peak(np.ones((2, *GRID), np.complex64), terms)


def coupled_solver(cls, name):
    """Return a coupled solver and a batch of pairs peaking in different places."""
    if cls is DDGPE:
        simu = DDGPE(**DDGPE_PARAMS, backend=name)
        simu.g2 = 0.2 * simu.n2
    else:
        simu = make(cls, name, n=N, symmetric=False)
    x = np.linspace(-3, 3, N)
    beam = np.exp(-(x**2) - x[:, None] ** 2)
    pair = np.stack([beam, 0.7 * np.roll(beam, 9, axis=-1)])
    field = np.stack([(m + 1) * pair for m in range(MEMBERS)]).astype(np.complex64)
    return simu, field


@pytest.mark.parametrize("name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [CNLSE, DDGPE], ids=lambda c: c.__name__)
@pytest.mark.parametrize("per_grid", [False, True])
def test_the_solver_s_peaks_are_the_pointwise_maximum(name, cls, per_grid):
    """Each coupled solver's own constants reach the kernel, member by member."""
    simu, field = coupled_solver(cls, name)
    slot = "_Isat_conv"
    simu._precompute_step_constants(None, np.complex64)
    shape = (MEMBERS, N, N) if per_grid else (MEMBERS, 1, 1)
    # Between a tenth and all of the field's largest intensity.
    setattr(simu, slot, 9 * np.linspace(0.1, 1, np.prod(shape)).reshape(shape))
    names = ("_g11", "_g12", "_g21", "_g22", slot, "_Isat_conv2")
    values = [np.asarray(simu._constant(term), np.float64) for term in names]
    values[:4] = [np.abs(g) for g in values[:4]]
    got = np.reshape(simu._interaction_peaks(field), -1)
    np.testing.assert_allclose(
        got, numpys(field, values), rtol(simu._backend, field.dtype)
    )


@pytest.mark.parametrize("name", AVAILABLE_BACKENDS)
def test_a_batched_constant_outside_a_run(name):
    """A constant shaped against the field loses its component axis with no run."""
    simu, field = coupled_solver(CNLSE, name)
    n2 = simu.n2
    factors = np.array([1.0, 2.0, 3.0])
    simu.n2 = n2 * factors.reshape(MEMBERS, 1, 1, 1)
    got = np.reshape(simu._interaction_peaks(field), -1)
    for m in range(MEMBERS):
        simu.n2 = n2 * factors[m]
        alone = simu._interaction_peaks(field[m])
        np.testing.assert_allclose(got[m], alone, rtol(simu._backend, field.dtype))


@pytest.mark.parametrize("name", AVAILABLE_BACKENDS)
def test_the_peaks_bring_no_field_to_the_host(name):
    """No array of the field's grid crosses, and a run sends its medium once."""
    simu, field = coupled_solver(CNLSE, name)
    simu._precompute_step_constants(None, np.complex64)
    backend = simu._backend
    on_device = backend.from_numpy(field)
    with (
        mock.patch.object(backend, "to_numpy", wraps=backend.to_numpy) as brought,
        mock.patch.object(backend, "from_numpy", wraps=backend.from_numpy) as sent,
    ):
        for _ in range(3):
            simu._interaction_peaks(on_device)
    sizes = [np.size(call.args[0]) for call in brought.call_args_list]
    assert max(sizes, default=0) <= MEMBERS * moments.GROUPS
    media = [c for c in sent.call_args_list if c.args[0] is not on_device]
    assert len(media) == int(backend.is_device_backend)


@pytest.mark.parametrize("name", AVAILABLE_BACKENDS)
def test_a_new_run_s_medium_is_read_again(name):
    """The terms kept for one run are not the next one's."""
    simu, field = coupled_solver(CNLSE, name)
    simu._precompute_step_constants(None, np.complex64)
    before = simu._max_interaction_rate(field)
    for coupling in ("n2", "n12", "n22"):  # n21 follows n12 unless set
        setattr(simu, coupling, 2 * getattr(simu, coupling))
    simu._k_half = None
    simu._precompute_step_constants(None, np.complex64)
    assert simu._max_interaction_rate(field) == pytest.approx(2 * before, rel=1e-6)
