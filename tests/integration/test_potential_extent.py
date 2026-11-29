"""The scaled potential spans the grid, whatever shape V broadcasts from."""

import numpy as np
import pytest
from helpers import ARGUMENTS, AVAILABLE_BACKENDS, as_numpy
from NLSE import CNLSE, NLSE
from NLSE.kernels.batching import grid_depth

N = 32
COUNT = 2  # members of the batch
WAIST = 2.23e-3  # m
BASE = {
    "alpha": 0.0,
    "power": 1.05,
    "window": 4 * WAIST,
    "n2": -1.6e-9,
    "L": 1e-3,
    "NX": N,
    "NY": N,
    "Isat": 1e5,
}
Z = 1e-3  # m
DELTA_Z = 1e-4  # m, ten steps
# V/m: the runs do not normalize, and at this amplitude n2 matters.
FIELD_AMPLITUDE = 1e4
# One uniform potential per member, dimensionless: k V Z / 2 is -0.40 and
# -0.12 rad at the default 780 nm.
MEMBER_POTENTIALS = np.array([-1e-4, -3e-5], dtype=np.float32)
# Measured: CPU 8.9e-7, CL 8.0e-7, MLX 1.2e-6 of the peak amplitude.
PHASE_ATOL_FRACTION = 1e-5
# The forms a potential that is one value along every grid axis may take
# (``narrow_form``), in sorted order.
NARROW_FORMS = ("ones", "python_float", "zero_d")
# Field widths a run takes, and a real and an absorbing potential's dtype.
FIELD_DTYPES = (np.complex64, np.complex128)
V_DTYPES = (np.float32, np.complex64)
# Rows of a potential that does not broadcast against the N x N grid.
HALF_N = N // 2
# Every solver, in a stable order.
SOLVERS = sorted(ARGUMENTS, key=lambda cls: cls.__name__)


def narrow_form(form, value, rank):
    """Return ``value`` as a potential of one value along ``rank`` grid axes.

    Parameters
    ----------
    form : str
        One of ``NARROW_FORMS``.
    value : float
        The value of the potential.
    rank : int
        Number of grid axes.

    Returns
    -------
    Any
        A Python float, a 0-d array or an array of ``rank`` axes of length 1.

    Raises
    ------
    ValueError
        If ``form`` is not one of ``NARROW_FORMS``.
    """
    if form == "python_float":
        return float(value)
    if form == "zero_d":
        return np.array(value)
    if form == "ones":
        return np.full((1,) * rank, value)
    raise ValueError(f"form must be one of {NARROW_FORMS}, got {form!r}")


def batch_field():
    """Return a Gaussian field, the same for every member, on the host."""
    probe = NLSE(V=None, backend="CPU", **BASE)
    profile = np.exp(-(probe.XX**2 + probe.YY**2) / WAIST**2)
    field = (FIELD_AMPLITUDE * profile).astype(np.complex64)
    return np.broadcast_to(field, (COUNT, N, N)).copy()


def propagate(backend_name, V, **overrides):
    """Propagate the batch field over ``Z`` and return it on the host.

    Parameters
    ----------
    backend_name : str
        Backend the solver runs on.
    V : np.ndarray or None
        The potential.
    **overrides
        Constructor arguments overriding ``BASE``.

    Returns
    -------
    np.ndarray
        The field after ``Z``, shape ``(COUNT, N, N)``.
    """
    simu = NLSE(V=V, backend=backend_name, **{**BASE, **overrides})
    out = simu.out_field(
        batch_field(),
        Z,
        delta_z=DELTA_Z,
        verbose=False,
        plot=False,
        normalize=False,
    )
    return np.asarray(as_numpy(simu, out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_potential_per_member_runs_as_it_does_spread_over_the_grid(backend_name):
    """A ``(COUNT, 1, 1)`` potential runs as ``(COUNT, N, N)`` of its values.

    CPU and CL read the narrow one past its end, CUDA launched once per point
    (``grid_depth`` of it is 3) and MLX left its native step for the graph.
    """
    narrow = MEMBER_POTENTIALS.reshape(COUNT, 1, 1)
    wide = np.ascontiguousarray(np.broadcast_to(narrow, (COUNT, N, N)))
    np.testing.assert_array_equal(
        propagate(backend_name, narrow), propagate(backend_name, wide)
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_uniform_potential_per_member_adds_its_phase(backend_name):
    """Without interaction a uniform V is the phase ``k V Z / 2``, member by member.

    The closed form: a uniform potential commutes with diffraction.
    """
    narrow = MEMBER_POTENTIALS.reshape(COUNT, 1, 1)
    got = propagate(backend_name, narrow, n2=0.0)
    free = propagate(backend_name, None, n2=0.0)
    k = NLSE(V=None, backend="CPU", **BASE).k
    expected = free * np.exp(1j * k * narrow.astype(np.float64) * Z / 2)
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=PHASE_ATOL_FRACTION * float(np.max(np.abs(free)))
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("form", NARROW_FORMS)
@pytest.mark.parametrize("field_dtype", FIELD_DTYPES)
@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_the_scaled_potential_spans_the_grid(
    backend_name, cls, form, field_dtype, v_dtype
):
    """A uniform V given as one value is scaled to the uniform V of the grid."""
    if backend_name == "MLX" and field_dtype == np.complex128:
        pytest.skip("MLX has no double precision")
    full = ARGUMENTS[cls]["V"].astype(v_dtype)
    simu = cls(**{**ARGUMENTS[cls], "backend": backend_name})
    names = ("_V_scaled", "_V2_scaled") if isinstance(simu, CNLSE) else ("_V_scaled",)
    simu._precompute_step_constants(full, field_dtype)
    expected = [as_numpy(simu, getattr(simu, name)) for name in names]
    V = narrow_form(form, full.flat[0], len(simu._grid_shape))
    simu._precompute_step_constants(V, field_dtype)
    for name, wide in zip(names, expected):
        got = np.asarray(as_numpy(simu, getattr(simu, name)))
        assert got.shape == simu._grid_shape, name
        assert got.flags.c_contiguous, name
        np.testing.assert_array_equal(got, wide, err_msg=name)


@pytest.mark.parametrize(
    ("V_shape", "depth"),
    [
        ((COUNT, 1, 1), 0),  # one grid per member: one launch for the batch
        ((COUNT, N, N), 0),
        ((1, 1), 1),  # one grid shared by the batch: one launch per member
        ((), 1),
        ((N, N), 1),
    ],
)
def test_the_prepared_potential_takes_a_launch_per_member_at_most(V_shape, depth):
    """``grid_depth`` of the scaled potential: what the CL and CUDA loops read."""
    V = np.full(V_shape, MEMBER_POTENTIALS[0], dtype=np.float32)
    simu = NLSE(V=V, backend="CPU", **BASE)
    simu._precompute_step_constants(simu.V, np.complex64)
    assert grid_depth(simu._V_scaled.shape, (COUNT, N, N)) == depth


def test_a_potential_that_does_not_broadcast_against_the_grid_is_refused():
    """Half the grid along y is refused at setup, not read past its end."""
    V = np.full((HALF_N, N), MEMBER_POTENTIALS[0], dtype=np.float32)
    simu = NLSE(V=V, backend="CPU", **BASE)
    with pytest.raises(ValueError, match="broadcast"):
        simu._precompute_step_constants(simu.V, np.complex64)
