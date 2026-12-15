"""Batch forms of the CPU kernels no other test runs: each member as run alone."""

import numpy as np
import pytest
from helpers import WAIST
from NLSE import NLSE

N = 64
COUNT = 3
DELTA_Z, Z = 1e-4, 1e-3  # m
WELL_WAIST = 70e-6  # m
BASE = {"power": 1.05, "window": 4 * WAIST, "L": 10e-3, "NX": N, "NY": N}
N2, ALPHA, ISAT = -1.6e-9, 5.0, 1e5  # m^2/W, 1/m, W/m^2
ISAT_VALUES = np.array([1e4, 1e5, 1e6])  # W/m^2, around the beam's peak
SCALES = np.linspace(1.0, 0.25, COUNT)  # one potential depth per member
# float32 runs of the same graph, as tests/integration/test_broadcasting.py.
RTOL, ATOL_FRACTION = 1e-4, 1e-5
# form: (potential kind, potential per member, Isat per member, alpha)
FORMS = {
    "own_V_scalar_constants": ("real", True, False, 0.0),
    "own_absorbing_V": ("complex", True, False, ALPHA),
    "shared_absorbing_V": ("complex", False, False, 0.0),
    "batched_Isat_local": (None, False, True, 0.0),
    "batched_Isat_lossy_V": ("real", False, True, ALPHA),
    "one_axis_V": ("row", False, False, 0.0),
}


def beam(simu):
    """Return a Gaussian beam, as test_broadcasting's grids()."""
    profile = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    return (1e4 * profile).astype(np.complex64)


def well(simu, kind):
    """Return a Gaussian well: real, absorbing, or its (1, NX) middle row.

    5.0.0 read past the end of a (1, NX) potential; the native kernel broadcasts it.
    """
    depth = -1e-4 * np.exp(-(simu.XX**2 + simu.YY**2) / WELL_WAIST**2)
    if kind == "complex":
        return (depth * (1 - 0.01j)).astype(np.complex64)
    elif kind == "row":
        return depth[N // 2 : N // 2 + 1].astype(np.float32)
    else:
        return depth.astype(np.float32)


def potential(simu, kind, per_member, b):
    """Return member b's potential, or the batch's one when b is None."""
    if kind is None:
        return None
    elif not per_member:
        return well(simu, kind)
    elif b is None:
        V = well(simu, kind)
        return V * SCALES.reshape(-1, 1, 1).astype(V.real.dtype)
    else:
        return well(simu, kind) * SCALES[b]


def isat(per_member, b):
    """Return member b's Isat, or the batch's one when b is None."""
    if not per_member:
        return ISAT
    elif b is None:
        return ISAT_VALUES.reshape(-1, 1, 1)
    else:
        return float(ISAT_VALUES[b])


def run(simu, E):
    """Propagate a copy of E."""
    return simu.out_field(
        E.copy(), Z, delta_z=DELTA_Z, verbose=False, plot=False, normalize=False
    )


def solver(probe, form, b):
    """Return member b's solver, or the batch's one when b is None."""
    kind, own_V, own_isat, alpha = FORMS[form]
    return NLSE(
        alpha=alpha,
        n2=N2,
        V=potential(probe, kind, own_V, b),
        Isat=isat(own_isat, b),
        backend="CPU",
        **BASE,
    )


@pytest.mark.parametrize("form", FORMS)
def test_a_batch_form_matches_its_members_alone(form):
    """Every member of the batch steps as it does alone."""
    probe = NLSE(alpha=0.0, n2=N2, V=None, Isat=ISAT, backend="CPU", **BASE)
    E = beam(probe)
    got = run(solver(probe, form, None), np.broadcast_to(E, (COUNT, N, N)))
    for b in range(COUNT):
        expected = run(solver(probe, form, b), E)
        assert np.isfinite(got[b]).all(), f"{form}: member {b} is not finite"
        np.testing.assert_allclose(
            got[b],
            expected,
            rtol=RTOL,
            atol=ATOL_FRACTION * float(np.abs(expected).max()),
            err_msg=f"{form}: member {b}",
        )
