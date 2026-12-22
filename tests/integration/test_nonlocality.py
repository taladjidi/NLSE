import warnings

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, PRECISION_COMPLEX
from NLSE import GPE, NLSE, Method, NLSE_1d, NLSE_3d
from NLSE.backends import get_backend
from scipy.constants import atomic_mass

# About a radian of nonlinear phase over the cell: enough for the smoothing to
# matter, not so much that backends diverge (at 1 W they differ by 100%).
RESPONSE_WINDOW = 1e-3  # m
RESPONSE_N = 64
RESPONSE_PARAMS = {
    "alpha": 0,
    "power": 1e-3,
    "window": RESPONSE_WINDOW,
    "n2": -5e-9,
    "V": None,
    "L": 1e-3,
    "NX": RESPONSE_N,
    "NY": RESPONSE_N,
    "Isat": 1e10,
}
# The input Gaussian's waist, in m: well inside the window.
RESPONSE_WAIST = RESPONSE_WINDOW / 6
# W/m: 12 rad of phase at the peak, sqrt(2/pi) P / w, over L, where the run
# test's 1.97 below was measured. The 2D beam's radian (4.79 W/m) puts the two
# runs only 0.30 apart (measured), under RUN_APART_FLOOR.
RESPONSE_LINE_POWER = 64.0
# Non-local lengths of one and five cells, in m: 0.41 of the peak apart in the
# output (measured, CPU and MLX), so the smoothing changes the answer.
SHORT_LENGTH = RESPONSE_WINDOW / RESPONSE_N
LONG_LENGTH = 5 * RESPONSE_WINDOW / RESPONSE_N
# One backend run twice at one length: measured 0 apart.
RESPONSE_ATOL_FRACTION = 1e-6
# A run whose callback changes nl_length after step CHANGE_AFTER (from 0), of STEPS
# steps of L / STEPS.
STEPS = 6
CHANGE_AFTER = 2
# It is the two runs at one length each to RESPONSE_ATOL_FRACTION of the peak: 2.1e-7
# measured at most (CPU), 0 on CL and MLX. Against the run that keeps its length it
# is at least 0.205 of the peak apart (CPU, CL, MLX): the floor is half of that.
CHANGE_APART_FLOOR = 0.1

# NLSE_1d and GPE through out_field with a response five cells long. The GPE:
# rubidium 87, 1e5 atoms in a Gaussian a sixth of the window wide, 2 rad of
# interaction phase at its centre over the run.
GPE_WINDOW = 100e-6  # m
GPE_ATOMS = 1e5
GPE_G = 1e-11  # rad/s*m^2
GPE_MASS = 87 * atomic_mass  # kg
GPE_TIME = 1e-3  # s
RUN_CELLS = 5
# Smoothed against local, over the peak: measured 1.97 (NLSE_1d) and 1.10
# (GPE). The norm of the two: 1.3e-6 apart at most (MLX), no loss in either.
RUN_APART_FLOOR = 0.5
RUN_NORM_RTOL = 1e-5
# NLSE_3d's 1 mm response against none, over the peak: 1.3e-3 measured (CPU), a
# pulse with little nonlinear phase; a response ignored gives 0.
THREE_D_APART_FLOOR = 1e-4


def test_a_non_local_run_stays_on_the_backend_asked_for(backend):
    """No backend lacks what non-locality needs, so none is swapped, silently or not."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simu = NLSE(
            alpha=0,
            power=1.05,
            window=4 * 2.23e-3,
            n2=-1e-9,
            V=None,
            L=2e-4,
            NX=256,
            NY=256,
            Isat=10e4,
            nl_length=60e-6,
            backend=backend,
        )
    assert simu._backend.name == backend
    assert simu.nl_length == 60e-6


def test_a_length_below_one_cell_is_kept(backend):
    """The response is exact at any length, so a sub-cell one is not dropped."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simu = NLSE(
            alpha=0,
            power=1.05,
            window=4 * 2.23e-3,
            n2=-1e-9,
            V=None,
            L=2e-4,
            NX=64,
            NY=64,
            Isat=10e4,
            nl_length=60e-6,  # smaller than this grid's 139 um cell
            backend=backend,
        )
    assert simu.nl_length == 60e-6, "the sub-cell length was dropped"


def run_1d(backend, cells):
    """Return NLSE_1d's output for a Gaussian, the response ``cells`` cells long."""
    params = {key: RESPONSE_PARAMS[key] for key in ("alpha", "n2", "V", "L")}
    simu = NLSE_1d(
        power=RESPONSE_LINE_POWER,
        window=RESPONSE_WINDOW,
        NX=RESPONSE_N,
        Isat=RESPONSE_PARAMS["Isat"],
        nl_length=cells * RESPONSE_WINDOW / RESPONSE_N,
        backend=backend,
        **params,
    )
    field = np.exp(-(simu.X**2) / RESPONSE_WAIST**2).astype(PRECISION_COMPLEX)
    out = simu.out_field(field, simu.L, verbose=False, plot=False)
    return np.asarray(simu._backend.to_numpy(out))


def run_gpe(backend, cells):
    """Return GPE's output for a Gaussian, the response ``cells`` cells long."""
    simu = GPE(
        gamma=0,
        N=GPE_ATOMS,
        window=GPE_WINDOW,
        g=GPE_G,
        V=None,
        m=GPE_MASS,
        NX=RESPONSE_N,
        NY=RESPONSE_N,
        nl_length=cells * GPE_WINDOW / RESPONSE_N,
        backend=backend,
    )
    waist = GPE_WINDOW / 6
    field = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(PRECISION_COMPLEX)
    out = simu.out_field(field, GPE_TIME, verbose=False, plot=False)
    return np.asarray(simu._backend.to_numpy(out))


@pytest.mark.parametrize("run", [run_1d, run_gpe], ids=["NLSE_1d", "GPE"])
def test_a_non_local_run_moves_the_field_and_keeps_its_norm(backend, run):
    """The response changes the phase a run puts on, and only the phase."""
    local, smoothed = run(backend, 0), run(backend, RUN_CELLS)
    apart = np.max(np.abs(smoothed - local)) / np.max(np.abs(local))
    assert apart > RUN_APART_FLOOR, f"the non-local run is the local one to {apart:.2e}"
    assert np.sum(np.abs(smoothed) ** 2) == pytest.approx(
        np.sum(np.abs(local) ** 2), rel=RUN_NORM_RTOL
    )


def run_3d(backend, nl_length):
    """Return NLSE_3d's output for a Gaussian pulse, the response ``nl_length`` long.

    Args:
        backend (str): Backend name.
        nl_length (float): Response length, in m.

    Returns:
        numpy.ndarray: The output field.
    """
    simu = NLSE_3d(
        alpha=0,
        energy=1e-6,
        window=(4 * 2.23e-3, 4 * 2.23e-3, 1e-9),
        n2=-1e-9,
        D0=1e-27,
        vg=3e8 / 1.5,
        V=None,
        L=2e-4,
        NX=32,
        NY=32,
        NZ=16,
        Isat=10e4,
        nl_length=nl_length,
        backend=backend,
    )
    field = np.exp(
        -(simu.XX**2 + simu.YY**2) / (2.23e-3) ** 2 - simu.TT**2 / (1e-9 / 4) ** 2
    ).astype(PRECISION_COMPLEX)
    out = simu.out_field(field, 2e-4, verbose=False, plot=False, delta_z=1e-5)
    return np.asarray(get_backend(backend).to_numpy(out))


def test_a_three_dimensional_run_can_be_non_local(backend):
    """NLSE_3d's response changes the output a local run gives."""
    local, smoothed = run_3d(backend, 0), run_3d(backend, 1e-3)
    assert np.all(np.isfinite(smoothed)), "the non-local 3D run is not finite"
    apart = np.max(np.abs(smoothed - local)) / np.max(np.abs(local))
    assert apart > THREE_D_APART_FLOOR, (
        f"the non-local 3D run is the local one to {apart:.2e}"
    )


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("backend", [b for b in AVAILABLE_BACKENDS if b != "CPU"])
def test_a_non_local_run_agrees_with_the_cpu(backend, method):
    """Each backend's smoothing has to be the same smoothing."""
    fields = [
        smoothed_run(
            NLSE(backend=name, nl_length=LONG_LENGTH, **RESPONSE_PARAMS), method=method
        )
        for name in ("CPU", backend)
    ]
    cpu, other = fields
    difference = np.max(np.abs(other - cpu)) / np.max(np.abs(cpu))
    assert difference < 2e-4, (
        f"{backend} non-local run differs from the CPU by {difference:.2e}, "
        f"which is more than single precision explains"
    )


def smoothed_run(simu, method=Method.SPLIT_STEP):
    """Propagate a Gaussian over L and return the field on the host.

    Args:
        simu (NLSE): Solver built from RESPONSE_PARAMS.
        method (Method): ``method`` for ``out_field``.

    Returns:
        np.ndarray: The output field.
    """
    E = np.exp(-(simu.XX**2 + simu.YY**2) / RESPONSE_WAIST**2)
    out = simu.out_field(
        E.astype(PRECISION_COMPLEX), simu.L, verbose=False, method=method
    )
    return np.asarray(simu._backend.to_numpy(out))


def test_a_new_length_is_a_new_response(backend):
    """Changing ``nl_length`` between runs smooths at the new length."""
    simu = NLSE(backend=backend, nl_length=SHORT_LENGTH, **RESPONSE_PARAMS)
    smoothed_run(simu)
    simu.nl_length = LONG_LENGTH
    got = smoothed_run(simu)

    expected = smoothed_run(
        NLSE(backend=backend, nl_length=LONG_LENGTH, **RESPONSE_PARAMS)
    )
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=RESPONSE_ATOL_FRACTION * np.abs(expected).max()
    )


def set_length(simu, A, z, i, nl_length):
    """Set ``nl_length`` after step CHANGE_AFTER, as a callback."""
    if i == CHANGE_AFTER:
        simu.nl_length = nl_length


def stepped_run(backend, nl_length, field, n_steps, method, **options):
    """Return the host field a run of n_steps steps of L / STEPS gives.

    Args:
        backend (str): Backend name.
        nl_length (float): Response length the solver is built with, in m.
        field (np.ndarray or None): Input field, None for the Gaussian of
            RESPONSE_WAIST.
        n_steps (int): Steps taken.
        method (Method): ``method`` for ``out_field``.
        **options: Further arguments of ``out_field``.

    Returns:
        np.ndarray: The output field.
    """
    simu = NLSE(backend=backend, nl_length=nl_length, **RESPONSE_PARAMS)
    if field is None:
        field = np.exp(-(simu.XX**2 + simu.YY**2) / RESPONSE_WAIST**2)
    dz = simu.L / STEPS
    out = simu.out_field(
        field.astype(PRECISION_COMPLEX),
        n_steps * dz,
        delta_z=dz,
        method=method,
        verbose=False,
        plot=False,
        **options,
    )
    return np.asarray(simu._backend.to_numpy(out))


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize(
    ("first", "second"),
    [(SHORT_LENGTH, LONG_LENGTH), (LONG_LENGTH, 0.0), (0.0, LONG_LENGTH)],
    ids=["longer", "to local", "from local"],
)
def test_a_callback_s_new_length_is_the_next_step_s(backend, method, first, second):
    """A run changed mid-way is one at each length, one after the other."""
    changed = stepped_run(
        backend,
        first,
        None,
        STEPS,
        method,
        callback=set_length,
        callback_args=(second,),
    )
    before = CHANGE_AFTER + 1
    half = stepped_run(backend, first, None, before, method)
    expected = stepped_run(
        backend, second, half, STEPS - before, method, normalize=False
    )
    peak = np.abs(expected).max()
    np.testing.assert_allclose(
        changed, expected, rtol=0, atol=RESPONSE_ATOL_FRACTION * peak
    )
    kept = stepped_run(backend, first, None, STEPS, method)
    assert np.max(np.abs(changed - kept)) / peak > CHANGE_APART_FLOOR
