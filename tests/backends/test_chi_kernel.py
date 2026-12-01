"""Tests that every backend's chi_medium kernel is a float64 numpy RK4 of the table."""

import numpy as np
import pytest
from NLSE import ChiTable
from NLSE.backends import get_backend
from NLSE.kernels.chi import PEAK_DTYPE

# A batch of two members of an odd grid, so that no launch fills its groups.
MEMBERS = 2
GRID = (65, 129)
# Half the wavenumber in 1/m (780 nm) and I / |A|^2 (c epsilon_0 / 2, W/m^2).
K_HALF = np.pi / 780e-9
NORM = 1.3e-3
# The table spans 1e-2 to 1e6 W/m^2 at 64 nodes per decade; the field's
# intensities, log-uniform from 1e-4 to 1e8, read below, inside and above it.
TABLE_DECADES = (-2, 6)
POINTS_PER_DECADE = 64
FIELD_DECADES = (-4, 8)
# Saturation intensity of the tables' hump, W/m^2, one per member.
ISAT = np.array([1e2, 1e4])
# Peak chi of the hump, which turns the field by about 1 rad over DZ.
CHI_PEAK = 1e-6
DZ = 1e-3  # m
# Element-wise relative error against float64 numpy, measured worst cases (M3
# Max): the CPU steps in double at either width, 5.9e-8 in complex64 (its
# rounded result) and 4.6e-16 in complex128; OpenCL steps in float32, 2.7e-7.
RTOL = {np.complex64: 2e-6, np.complex128: 1e-12}


def hump_table():
    """Return a batched table: chi = CHI_PEAK (1 + i) x e^{1 - x}, x = I / Isat."""
    low, high = TABLE_DECADES
    grid = np.logspace(low, high, (high - low) * POINTS_PER_DECADE + 1)
    x = grid / ISAT[:, None]
    chi = CHI_PEAK * (1 + 1j) * x * np.exp(1 - x) + 1j * CHI_PEAK
    return ChiTable.from_arrays(
        grid, chi, np.full(MEMBERS, 1j * CHI_PEAK), points_per_decade=POINTS_PER_DECADE
    )


def field(dtype):
    """Return a random field over FIELD_DECADES with one zero pixel."""
    rng = np.random.default_rng(7)
    low, high = FIELD_DECADES
    intensity = 10 ** rng.uniform(low, high, (MEMBERS, *GRID))
    phase = rng.uniform(0, 2 * np.pi, intensity.shape)
    A = np.sqrt(intensity / NORM) * np.exp(1j * phase)
    A[0, 0, 0] = 0
    return A.astype(dtype)


def potential(kind, dtype):
    """Return a grid potential, k/2-scaled, of a kind: None, real or complex."""
    if kind is None:
        return None
    else:
        rng = np.random.default_rng(11)
        V = K_HALF * CHI_PEAK * rng.uniform(-1, 1, GRID)
        if kind == "complex":
            V = V + 1j * K_HALF * CHI_PEAK * rng.uniform(0, 1, GRID)
            return V.astype(dtype)
        else:
            return V.astype(np.dtype(dtype).type(0).real.dtype)


def reference(A, V, chi):
    """Return A stepped by RK4 in ln |A|^2 in float64, as the kernels step it."""
    A = A.astype(np.complex128)
    w0 = np.zeros(A.shape) if V is None else np.broadcast_to(V, A.shape)
    with np.errstate(divide="ignore"):
        s = np.log(np.abs(A) ** 2)

    def rate(s):
        w = K_HALF * chi.susceptibility(NORM * np.exp(s)) + w0
        return -2 * w.imag, w.real

    k1 = rate(s)
    k2 = rate(s + DZ / 2 * k1[0])
    k3 = rate(s + DZ / 2 * k2[0])
    k4 = rate(s + DZ * k3[0])
    ds, phase = (DZ / 6 * (a + 2 * (b + c) + d) for a, b, c, d in zip(k1, k2, k3, k4))
    return A * np.exp(ds / 2 + 1j * phase)


def stepped(backend, A, V, chi):
    """Return the backend's chi_medium of A, and the peak it raised."""
    table, below, offset, step = chi.kernel_arguments(K_HALF, NORM)
    dtype = A.dtype
    peak = backend.from_numpy(np.zeros(1, PEAK_DTYPE))
    out = backend.kernels.chi_medium(
        backend.from_numpy(A.copy()),
        None if V is None else backend.from_numpy(V),
        DZ,
        backend.from_numpy(np.ascontiguousarray(table, dtype)),
        backend.from_numpy(np.ascontiguousarray(below.reshape(-1), dtype)),
        offset,
        step,
        peak,
    )
    return backend.to_numpy(out), backend.to_numpy(peak)


def usable(backend_name, dtype):
    """Return the backend, or skip where it cannot step this width."""
    backend = get_backend(backend_name)
    if dtype == np.complex128 and not backend.supports_double_precision():
        pytest.skip(f"{backend_name} has no double precision")
    elif not hasattr(backend.kernels, "chi_medium"):
        pytest.skip(f"{backend_name} has no chi(I) kernel yet")
    else:
        return backend


@pytest.mark.parametrize("kind", [None, "real", "complex"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_kernel_is_the_float64_rk4(backend, dtype, kind):
    """Below, inside and above the table, each member on its own table."""
    backend = usable(backend, dtype)
    chi = hump_table()
    A = field(dtype)
    V = potential(kind, dtype)
    got, peak = stepped(backend, A, V, chi)
    want = reference(A, V, chi)
    np.testing.assert_allclose(got, want, rtol=RTOL[dtype], atol=0)
    largest = np.max(np.abs(A.astype(np.complex128)) ** 2)
    assert peak[0] == pytest.approx(largest, rel=float(np.finfo(PEAK_DTYPE).eps))


def test_one_table_steps_every_member(backend):
    """An unbatched table is read by every member, as each member alone."""
    backend = usable(backend, np.complex64)
    batched = hump_table()
    one = ChiTable(
        batched.ln_intensity_min, batched.ln_step, batched.chi[1], batched.chi_zero[1]
    )
    A = field(np.complex64)
    got, _ = stepped(backend, A, None, one)
    for member in range(MEMBERS):
        alone, _ = stepped(backend, A[member], None, one)
        np.testing.assert_array_equal(got[member], alone)


def test_a_nan_wins_the_peak(backend):
    """A NaN pixel stays NaN and makes the run's peak NaN, as numpy's max."""
    backend = usable(backend, np.complex64)
    A = field(np.complex64)
    A[1, 3, 5] = np.nan
    got, peak = stepped(backend, A, None, hump_table())
    assert np.isnan(got[1, 3, 5])
    assert np.isnan(peak[0])


def test_the_kernel_refuses_arguments_it_would_misread(backend):
    """A table of another width or batch, or a V that is not a suffix of A."""
    backend = usable(backend, np.complex64)
    chi = hump_table()
    table, below, offset, step = chi.kernel_arguments(K_HALF, NORM)
    A = backend.from_numpy(field(np.complex64))
    peak = backend.from_numpy(np.zeros(1, PEAK_DTYPE))
    good = (backend.from_numpy(table.astype(np.complex64)),)
    flat = backend.from_numpy(below.astype(np.complex64))
    for args in (
        (None, backend.from_numpy(table), backend.from_numpy(below), peak),
        (None, *good, backend.from_numpy(below[:1].astype(np.complex64)), peak),
        (None, *good, flat, backend.from_numpy(np.zeros(1))),
        (backend.from_numpy(np.ones(GRID[0], np.float32)), *good, flat, peak),
    ):
        V, table_arg, below_arg, peak_arg = args
        with pytest.raises(ValueError):
            backend.kernels.chi_medium(
                A, V, DZ, table_arg, below_arg, offset, step, peak_arg
            )
