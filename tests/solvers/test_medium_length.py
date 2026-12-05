"""The medium acts over exactly its length L, whatever the step."""

import math
import warnings

import numpy as np
import pytest
from NLSE import CNLSE, NLSE, Method, Splitting
from scipy.constants import c, epsilon_0

N = 16
WINDOW = 1e-2  # m; coarse enough that dispersion does not cap the steps below
WAVELENGTH = 780e-9  # m, the constructor's default
K = 2 * np.pi / WAVELENGTH  # 1/m
L = 1e-2  # m, length of the medium
Z = 2e-2  # m, twice the medium
N2 = 1e-9  # m^2/W, focusing
# Total nonlinear phase over the medium, rad. Small enough that RK4's own
# truncation error at 0.1 rad per step stays below the tolerance.
PHASE = 0.25
INTENSITY = PHASE / (K * N2 * L)  # W/m^2
AMPLITUDE = math.sqrt(2 * INTENSITY / (c * epsilon_0))  # V/m
# 1/m, intensity absorption. Its step ceiling, LOSS_PER_STEP_LIMIT / (2 * ALPHA)
# = 1.25e-2 m (NLSE/solvers/step_size.py, _loss_max_dz), is above 4e-3 m.
ALPHA = 2.0
N21 = 1e-9  # m^2/W, the second equation's cross index of the test below
SHORT_WAVELENGTH = 390e-9  # m, component 2's, so that k2 = 2 K
GROWN_STEP = 5e-3  # m, what the callback below grows a 1e-3 m step to
# L = 0 is no finite medium (NLSE._medium_ends), so the phase builds over all of
# Z: Z / L times PHASE, 0.05 rad a step. Measured at most 2.5e-6 off (yoshida,
# complex64), under PHASE_RTOL.
NO_END_STEP = 2e-3  # m
NO_END_PHASE = PHASE * Z / L  # rad
GROW_AT = 7  # step index after which it grows: at z = 8e-3 m, 2e-3 m short of L
SCHEMES = {
    Splitting.LIE: {"splitting": Splitting.LIE},
    Splitting.STRANG: {"splitting": Splitting.STRANG},
    Splitting.YOSHIDA: {"splitting": Splitting.YOSHIDA},
    Method.RK4: {"method": Method.RK4},
}
# Relative error of the phase and of the intensity. Measured at most 9.1e-6
# (RK4, dz = 4e-3, its truncation error) and 2.9e-6 (yoshida, complex64).
PHASE_RTOL = 2e-5
BEER_RTOL = 1e-5


def propagate(backend, scheme, delta_z, n2=N2, alpha=0.0, length=L, **kwargs):
    """Propagate a uniform field over Z and return it with the solver.

    Args:
        backend (str): Backend to run on.
        scheme (str): Key of SCHEMES.
        delta_z (float): Step, negative for a backward run.
        n2 (float): Nonlinear index in m^2/W.
        alpha (float): Intensity absorption in 1/m.
        length (float): Length of the medium in m; 0 for a medium without end.
        **kwargs: Passed on to out_field (callbacks).

    Returns:
        tuple: The output field on the host and the solver.
    """
    simu = NLSE(
        alpha=alpha,
        power=1.0,
        window=WINDOW,
        n2=n2,
        V=None,
        L=length,
        NX=N,
        NY=N,
        backend=backend,
    )
    double = simu._backend.supports_double_precision()
    field = np.full((N, N), AMPLITUDE, dtype=np.complex128 if double else np.complex64)
    # Yoshida warns on complex64 and with loss; neither is what is tested here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = simu.out_field(
            field,
            Z,
            delta_z=delta_z,
            verbose=False,
            normalize=False,
            **SCHEMES[scheme],
            **kwargs,
        )
    return np.asarray(simu._backend.to_numpy(out)), simu


def grow_once(simu, A, z, i, seen):
    """Record the position and grow the step once, a little short of L."""
    seen.append(z)
    return math.copysign(GROWN_STEP, simu._current_delta_z) if i == GROW_AT else None


def record_step(simu, A, z, i, steps):
    """Record the step the callbacks are shown."""
    steps.append(simu._current_delta_z)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("delta_z", [3e-3, 4e-3, 1e-3, -3e-3])
def test_the_medium_imprints_its_phase_over_l(backend, scheme, delta_z):
    """Phase k * n2 * I * L after a run to 2L, signed by the direction."""
    out, simu = propagate(backend, scheme, delta_z)
    assert simu._current_delta_z == delta_z, "the step was capped, not tested"
    got = float(np.angle(out[N // 2, N // 2]))
    expected = math.copysign(PHASE, delta_z)
    assert got == pytest.approx(expected, rel=PHASE_RTOL), (
        f"{scheme}, dz={delta_z:g}: phase {got:.5f} rad, but a medium {L:g} m "
        f"long imprints {expected:.5f} rad ({got / expected:.3f} times)"
    )


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("delta_z", [1e-3, -1e-3])
def test_a_step_grown_by_a_callback_is_cut_at_l(backend, scheme, delta_z):
    """A callback that grows the step must not carry the medium past L."""
    seen = []
    out, _ = propagate(
        backend, scheme, delta_z, callback=grow_once, callback_args=(seen,)
    )
    got = float(np.angle(out[N // 2, N // 2]))
    expected = math.copysign(PHASE, delta_z)
    assert got == pytest.approx(expected, rel=PHASE_RTOL), (
        f"{scheme}, dz={delta_z:g} grown to {GROWN_STEP:g}: phase {got:.5f} "
        f"rad, expected {expected:.5f} rad"
    )
    assert abs(seen[-1]) == pytest.approx(Z, rel=1e-12), (
        f"the run stopped at {seen[-1]:.6e} m instead of {Z:g} m"
    )


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("delta_z", [3e-3, -3e-3])
def test_callbacks_see_the_step_just_taken(backend, scheme, delta_z):
    """The steps the callbacks are shown add up to the distance run."""
    steps = []
    propagate(backend, scheme, delta_z, callback=record_step, callback_args=(steps,))
    assert sum(steps) == pytest.approx(math.copysign(Z, delta_z), rel=1e-12), (
        f"{scheme}, dz={delta_z:g}: the callbacks were shown steps adding up to "
        f"{sum(steps):.6e} m over a run of {Z:g} m"
    )


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("delta_z", [3e-3, 4e-3])
def test_absorption_stops_at_l(backend, scheme, delta_z):
    """Beer's law over the medium and nothing after it: I0 * exp(-alpha L)."""
    out, simu = propagate(backend, scheme, delta_z, n2=0.0, alpha=ALPHA)
    assert simu._current_delta_z == delta_z, "the step was capped, not tested"
    got = float(np.abs(out[N // 2, N // 2]) ** 2) / AMPLITUDE**2
    expected = math.exp(-ALPHA * L)
    assert got == pytest.approx(expected, rel=BEER_RTOL), (
        f"{scheme}, dz={delta_z:g}: transmission {got:.6f}, Beer's law over "
        f"{L:g} m gives {expected:.6f}"
    )


@pytest.mark.parametrize("scheme", SCHEMES)
def test_zero_l_is_a_medium_without_end(backend, scheme):
    """L = 0 leaves the nonlinearity on over the whole run, not off."""
    out, simu = propagate(backend, scheme, NO_END_STEP, length=0.0)
    assert simu._current_delta_z == NO_END_STEP, "the step was capped, not tested"
    got = float(np.angle(out[N // 2, N // 2]))
    assert got == pytest.approx(NO_END_PHASE, rel=PHASE_RTOL), (
        f"{scheme}, L=0: phase {got:.5f} rad over {Z:g} m, but a medium "
        f"without end imprints {NO_END_PHASE:.5f} rad"
    )


def test_a_run_past_l_gives_the_medium_back(backend):
    """Past L the run zeroes n2 and alpha (NLSE._leave_medium), then restores them."""
    _, simu = propagate(backend, Splitting.LIE, 3e-3, alpha=ALPHA)
    assert (simu.n2, simu.alpha) == (N2, ALPHA), (
        f"after a run past L the solver has n2={simu.n2}, alpha={simu.alpha}; "
        f"it was built with n2={N2}, alpha={ALPHA}"
    )


def test_the_cross_phase_of_component_2_stops_at_l(backend) -> None:
    """Past L the run zeroes n21 too: component 2 phases k2 n21 I1 L, then n21 returns."""
    simu = CNLSE(
        alpha=0.0,
        power=1.0,
        window=WINDOW,
        n2=0.0,
        n12=0.0,
        V=None,
        L=L,
        NX=N,
        NY=N,
        backend=backend,
    )
    simu.n22, simu.alpha2 = 0.0, 0.0
    simu.k2 = 2 * np.pi / SHORT_WAVELENGTH
    simu.n21 = N21
    double = simu._backend.supports_double_precision()
    dtype = np.complex128 if double else np.complex64
    field = np.full((2, N, N), AMPLITUDE, dtype=dtype)
    out = simu.out_field(
        field,
        Z,
        delta_z=4e-3,
        splitting=Splitting.STRANG,
        verbose=False,
        normalize=False,
    )
    out = np.asarray(simu._backend.to_numpy(out))
    expected = simu.k2 * N21 * INTENSITY * L
    got = float(np.angle(out[1, N // 2, N // 2]))
    assert got == pytest.approx(expected, rel=PHASE_RTOL), (
        f"component 2 phased {got:.5f} rad over {Z:g} m, but the medium "
        f"is {L:g} m long and imprints {expected:.5f} rad"
    )
    assert simu.n21 == N21, f"after the run simu.n21 is {simu.n21}, not {N21}"
