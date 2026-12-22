"""DDGPE's dark exciton reservoir: its exact sub-step, its state, its noise."""

import functools

import numpy as np
import pytest
from helpers import ORDERS, PRECISION_COMPLEX, as_numpy
from NLSE import CNLSE, DDGPE, Splitting
from NLSE.callbacks import adapt_delta_z_to_error
from NLSE.solvers.ddgpe import reservoir_coefficients

from .test_ddgpe import (
    BATCH_FIELDS,
    BATCH_G,
    BATCH_OMEGA,
    BATCH_RTOL,
    CAVITY_DENSITY,
    DRIVEN_GAMMA,
    DRIVEN_RTOL,
    DRIVEN_T,
    EXCITON_DENSITY,
    NONLINEAR_DENSITY,
    NONLINEAR_G,
    NONLINEAR_STEPS,
    UNIFORM_N,
    UNIFORM_PARAMS,
    UNIFORM_RTOL,
    UNIFORM_STEPS,
    UNIFORM_T,
    make_solver,
    omega,
    omega_cav,
    omega_exc,
)

# Rates of the uniform runs: conversion and decay in 1/ps, shift in rad µm²/ps.
GAMMA_IN = 0.3
GAMMA_R = 0.7
G_R = 0.8
RESERVOIR_DENSITY = 0.5  # 1/µm², the reservoir every uniform run starts from
UNIFORM_DT = UNIFORM_T / UNIFORM_STEPS
SPLITTINGS = (Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA)
# T4: a lossless random pair, the reservoir fed and never drained.
CONSERVED_GAMMA_IN = 0.5
CONSERVED_SEED = 0
# Drift of the total over UNIFORM_T, complex128, measured on the CPU (M3 Max;
# CL and MLX have no complex128 here): 2.9e-15 Lie, 4.4e-16 Strang, 1.3e-14
# Yoshida. 10 times the largest; a reservoir that dropped its gain is off by 1e-1.
CONSERVED_RTOL = 1.4e-13
# T5: the reservoir's rates and shift against DRIVEN_GAMMA, the owner's model.
STEADY_GAMMA_IN = DRIVEN_GAMMA / 4
STEADY_GAMMA_R = DRIVEN_GAMMA
STEADY_G_R = 0.1
# The closed form's steady reservoir, the root steady_state() computes: n* in
# 1/µm², pinned to the six digits printed here.
STEADY_RESERVOIR = 2.354097
STEADY_RESERVOIR_RTOL = 1e-6  # its six printed digits
# T6: (gamma_in, gamma_r, g_r, h), every branch and degenerate rate.
COEFFICIENT_POINTS = [
    (0.3, 0.7, 1.3, 0.25),
    (0.3, 0.7, 1.3, -0.25),
    (0.3, 0.7, 1.3, 0.0144),
    (0.3, 0.3, 1.3, 0.25),
    (0.3, 0.0, 1.3, 0.25),
    (0.0, 0.7, 1.3, 0.25),
    (0.0, 0.0, 1.3, 0.25),
    (0.00038518, 0.0022936, 0.01 / 0.654, 0.0123469),
    (0.3, 0.7, 1.3, 30.0),
]
MEMBER_GAMMA_IN = np.array([0.1, 0.3, 0.5]).reshape(BATCH_FIELDS, 1, 1, 1)
# expm measured <= 3.2e-15 and the stable forms <= 2.9e-16, once, against a 50-digit
# mpmath evaluation of the same closed forms; the gamma_in = 0 zeros are exact.
COEFFICIENT_RTOL = 1e-14
# phi1's divided difference: its series where both arguments are small, the
# quotient where they are far apart. Terms: 30 of 1/(k+1)! put the tail under
# 1e-30 at |x|, |y| <= 1.
SERIES_RADIUS = 1.0
QUOTIENT_GAP = 1.0
SERIES_TERMS = 30
# T7: a uniform pump on the cavity, field per ps.
BATCH_PUMP = 1.0
BATCH_SEED = 1
# T7: the rates given per member, the others staying GAMMA_IN, GAMMA_R and G_R;
# one_value is a batched shape holding one value for every member.
MEMBER_RATES = {
    "gamma_in": {"gamma_in": MEMBER_GAMMA_IN},
    "gamma_r": {"gamma_r": MEMBER_GAMMA_IN},
    "g_r": {"g_r": MEMBER_GAMMA_IN},
    "all": {
        "gamma_in": MEMBER_GAMMA_IN,
        "gamma_r": MEMBER_GAMMA_IN[::-1],
        "g_r": G_R + MEMBER_GAMMA_IN,
    },
    "one_value": {"gamma_in": MEMBER_GAMMA_IN[:1]},
}
# T11: R against a step it does not commute with (Rabi coupling, interaction,
# a Gaussian pair and reservoir), complex128 on the CPU. ORDER_STEPS is the
# coarse run's; the fine one takes ORDER_REFINEMENT times as many.
ORDER_PARAMS = UNIFORM_PARAMS | {"omega": BATCH_OMEGA, "g": BATCH_G}
ORDER_WAIST = UNIFORM_N / 4  # µm, the Gaussians' 1/e radius in amplitude
ORDER_REFINEMENT = 2
ORDER_REFERENCE_STEPS = 1024  # of Yoshida
# Yoshida's longest sub-step is held to 1 rad of dispersion plus coupling, which
# takes at least 18 steps over UNIFORM_T.
ORDER_STEPS = {Splitting.LIE: 32, Splitting.STRANG: 32, Splitting.YOSHIDA: 20}
# Measured (M3 Max): orders 1.003, 2.000 and 4.00; Strang with one whole R
# beside S gives 1.43, and Yoshida built on it 0.2.
ORDER_ATOL = 0.1
# The coarse runs' errors, measured 4.35e-3, 4.35e-5 and 3.32e-7, plus 5%:
# truncation, the same on any machine. Lie as R then S gives 5.08e-3.
ORDER_ERROR = {
    Splitting.LIE: 4.6e-3,
    Splitting.STRANG: 4.6e-5,
    Splitting.YOSHIDA: 3.5e-7,
}
# T8c: adapt_delta_z_to_error's tolerance, measured every step.
TRIAL_TOLERANCE = 1e-4
TRIAL_EVERY = 1
# T9: rates per unit time and the noise, a multiple of sqrt(gamma / 4 dX dY).
NOISE_GAMMA = 0.1
NOISE_GAMMA2 = 0.4
NOISE = 3.0
NOISE_DT = 1e-3
NOISE_SEED = 0
NOISE_N = 32


def phi1(z: float) -> float:
    """Return expm1(z) / z, 1 at 0."""
    return float(np.expm1(z) / z) if z != 0 else 1.0


def phi1_divided(x: float, y: float) -> float:
    """Return phi1's divided difference (phi1(x) - phi1(y)) / (x - y).

    Raises:
        ValueError: Where neither the series nor the quotient is accurate.
    """
    if max(abs(x), abs(y)) <= SERIES_RADIUS:
        # sum_k h_{k-1}(x, y) / (k + 1)!, h_k the complete homogeneous polynomial.
        total, h, factorial = 0.0, 1.0, 2.0
        for k in range(1, SERIES_TERMS + 1):
            total += h / factorial
            h = y * h + x**k
            factorial *= k + 2
        return total
    elif abs(y - x) >= QUOTIENT_GAP:
        return (phi1(x) - phi1(y)) / (x - y)
    else:
        raise ValueError(f"no accurate form of phi1[{x}, {y}]")


def stable_coefficients(h, gamma_in, gamma_r, g_r) -> tuple:
    """Return R(h)'s five coefficients from their stable closed forms."""
    x, y = -gamma_r * h, -gamma_in * h
    return (
        np.exp(-gamma_in * h / 2),
        np.exp(x),
        gamma_in * h * np.exp(y) * phi1(x - y),
        -g_r * h * phi1(x),
        -g_r * gamma_in * h**2 * phi1_divided(x, y),
    )


def uniform_field(dtype=PRECISION_COMPLEX, exciton=EXCITON_DENSITY):
    """Return a uniform exciton and cavity on the uniform runs' grid."""
    field = np.empty((2, UNIFORM_N, UNIFORM_N), dtype=dtype)
    field[0] = np.sqrt(exciton)
    field[1] = np.sqrt(CAVITY_DENSITY)
    return field


def undriven(steps=UNIFORM_STEPS, dtype=PRECISION_COMPLEX):
    """Return the laser excitation's arguments for no pump at all."""
    zero_r = np.zeros((UNIFORM_N, UNIFORM_N), dtype=dtype)
    zero_t = np.zeros(steps, dtype=dtype)
    return (zero_r, zero_t, zero_r, zero_t)


def uniform_solver(backend, **overrides):
    """Return a uniform runs' DDGPE, the reservoir at RESERVOIR_DENSITY."""
    simu = make_solver(backend, n=UNIFORM_N, **(UNIFORM_PARAMS | overrides))
    simu.reservoir = np.full((UNIFORM_N, UNIFORM_N), RESERVOIR_DENSITY)
    return simu


def run(simu, field, splitting=Splitting.LIE, callback=None, args=None):
    """Run ``simu`` undriven over UNIFORM_T and return its field on the host."""
    out = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=UNIFORM_DT,
        verbose=False,
        splitting=splitting,
        callback=callback,
        callback_args=[undriven(), *(args or [])],
    )
    return np.asarray(as_numpy(simu, out))


def decaying_run(backend, splitting=Splitting.LIE, callback=None, args=None):
    """Run an empty field against a reservoir that decays, and return the solver."""
    simu = uniform_solver(backend, gamma_in=GAMMA_IN, gamma_r=GAMMA_R)
    field = np.zeros((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    run(simu, field, splitting, callback, args)
    return simu


@pytest.mark.parametrize("splitting", SPLITTINGS)
def test_an_empty_field_leaves_the_reservoir_to_decay(backend, splitting) -> None:
    """T1: with nothing to feed it, n(T) = n0 exp(-gamma_r T), at every splitting."""
    simu = decaying_run(backend, splitting)
    # Measured on an M3 Max, Lie, Strang, Yoshida: 4.9e-8, 1.7e-7, 1.1e-7 (CPU),
    # 5.5e-7, 1.2e-6, 8.3e-7 (CL and MLX alike), float32 round-off. R is exact.
    np.testing.assert_allclose(
        simu.reservoir,
        RESERVOIR_DENSITY * np.exp(-GAMMA_R * UNIFORM_T),
        rtol=UNIFORM_RTOL,
        atol=0,
    )


def test_a_frozen_reservoir_shifts_the_exciton_only(backend) -> None:
    """T2: no feed nor decay: the exciton turns by g_r n0 T, the rest stays."""
    simu = uniform_solver(backend, g_r=G_R)
    field = uniform_field()
    out = run(simu, field)[:, 0, 0]
    turned = field[0, 0, 0] * np.exp(-1j * G_R * RESERVOIR_DENSITY * UNIFORM_T)
    np.testing.assert_allclose(out, (turned, field[1, 0, 0]), rtol=UNIFORM_RTOL)
    np.testing.assert_allclose(simu.reservoir, RESERVOIR_DENSITY, rtol=0, atol=0)


def test_the_reservoir_takes_what_the_components_lose(backend) -> None:
    """T3: R commutes with the uniform step, so the run is R(T) exactly."""
    simu = uniform_solver(backend, gamma_in=GAMMA_IN, gamma_r=GAMMA_R, g_r=G_R)
    field = uniform_field()
    out = run(simu, field)[:, 0, 0]
    amplitude, decay, gain, phase_n, phase_i = stable_coefficients(
        UNIFORM_T, GAMMA_IN, GAMMA_R, G_R
    )
    intensity = EXCITON_DENSITY + CAVITY_DENSITY
    theta = phase_n * RESERVOIR_DENSITY + phase_i * intensity
    want = amplitude * field[:, 0, 0] * np.array([np.exp(1j * theta), 1.0])
    np.testing.assert_allclose(out, want, rtol=UNIFORM_RTOL)
    np.testing.assert_allclose(
        simu.reservoir,
        decay * RESERVOIR_DENSITY + gain * intensity,
        rtol=UNIFORM_RTOL,
        atol=0,
    )


@pytest.mark.parametrize("splitting", SPLITTINGS)
def test_without_decay_the_reservoir_keeps_the_total(backend, splitting) -> None:
    """T4: S is unitary and R(h) keeps I + n at gamma_r = 0: the sum stays."""
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        **UNIFORM_PARAMS | {"omega": BATCH_OMEGA, "g": BATCH_G},
        gamma_in=CONSERVED_GAMMA_IN,
    )
    if not simu._backend.supports_double_precision():
        pytest.skip(f"{backend} has no complex128")
    simu.gamma2 = 0
    rng = np.random.default_rng(CONSERVED_SEED)
    shape = (2, UNIFORM_N, UNIFORM_N)
    field = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    out = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=UNIFORM_DT,
        verbose=False,
        splitting=splitting,
        callback_args=[undriven(dtype=np.complex128)],
    )
    total = np.sum(np.abs(np.asarray(as_numpy(simu, out))) ** 2) + np.sum(
        simu.reservoir
    )
    start = np.sum(np.abs(field) ** 2)
    assert total == pytest.approx(start, rel=CONSERVED_RTOL)


def steady_state() -> tuple:
    """Return n*, the exciton and the cavity at NONLINEAR_DENSITY, and the pump.

    n = kappa (x + |C|^2) at rest; |C|^2 from the exciton's equation makes it a
    quadratic in n, whose smaller root is the state the run reaches from n = 0.
    """
    simu = make_solver(n=UNIFORM_N, gamma=DRIVEN_GAMMA, g=NONLINEAR_G, T=DRIVEN_T)
    x, width = NONLINEAR_DENSITY, omega / 2
    loss = (DRIVEN_GAMMA + STEADY_GAMMA_IN) / 2
    shift = omega_exc - simu.omega_pump + NONLINEAR_G * x
    q = (STEADY_GAMMA_IN / STEADY_GAMMA_R) * x / width**2
    a = q * STEADY_G_R**2
    b = 2 * q * STEADY_G_R * shift - 1
    c = (STEADY_GAMMA_IN / STEADY_GAMMA_R) * x + q * (shift**2 + loss**2)
    reservoir = 2 * c / (-b + np.sqrt(b**2 - 4 * a * c))
    exciton = np.sqrt(x)
    cavity = -(shift + STEADY_G_R * reservoir - 1j * loss) * exciton / width
    pump = -((omega_cav - simu.omega_pump - 1j * loss) * cavity + width * exciton)
    return reservoir, exciton, cavity, pump


def test_a_uniform_pump_settles_with_its_reservoir(backend) -> None:
    """T5: the driven pair and its reservoir reach the closed form's steady state."""
    reservoir, exciton, cavity, pump = steady_state()
    assert reservoir == pytest.approx(STEADY_RESERVOIR, rel=STEADY_RESERVOIR_RTOL)
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        gamma=DRIVEN_GAMMA,
        g=NONLINEAR_G,
        T=DRIVEN_T,
        gamma_in=STEADY_GAMMA_IN,
        gamma_r=STEADY_GAMMA_R,
        g_r=STEADY_G_R,
    )
    shape = (UNIFORM_N, UNIFORM_N)
    pump_r = np.full(shape, pump, dtype=PRECISION_COMPLEX)
    pump_t = np.ones(NONLINEAR_STEPS, dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        np.zeros((2, *shape), dtype=PRECISION_COMPLEX),
        DRIVEN_T,
        None,
        delta_z=DRIVEN_T / NONLINEAR_STEPS,
        verbose=False,
        callback_args=[(pump_r, pump_t, pump_r, 0 * pump_t)],
    )
    out = np.asarray(as_numpy(simu, out))
    # Measured on an M3 Max, exciton, cavity, reservoir: 6.8e-3, 6.6e-5, 3.4e-3
    # (CPU), 6.8e-3, 5.0e-5, 3.3e-3 (CL), 6.8e-3, 5.2e-5, 3.3e-3 (MLX): Lie's
    # O(dt), as the precedent without a reservoir (7.1e-3 on the exciton).
    for got, want in zip(
        (*out, simu.reservoir), (exciton, cavity, reservoir), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=DRIVEN_RTOL, atol=0)


@pytest.mark.parametrize("point", COEFFICIENT_POINTS)
def test_the_coefficients_are_the_stable_forms(point) -> None:
    """T6: one expm per member gives the stable closed forms, to round-off."""
    gamma_in, gamma_r, g_r, h = point
    np.testing.assert_allclose(
        reservoir_coefficients(h, gamma_in, gamma_r, g_r),
        stable_coefficients(h, gamma_in, gamma_r, g_r),
        rtol=COEFFICIENT_RTOL,
        atol=0,
    )


def test_batched_coefficients_are_each_members() -> None:
    """T6: a rate per member gives each member's coefficients, in its shape."""
    _, gamma_r, g_r, h = COEFFICIENT_POINTS[0]
    batched = reservoir_coefficients(h, MEMBER_GAMMA_IN, gamma_r, g_r)
    for got in batched:
        assert got.shape == MEMBER_GAMMA_IN.shape
    for member, rate in enumerate(MEMBER_GAMMA_IN.ravel()):
        np.testing.assert_allclose(
            [c[member, 0, 0, 0] for c in batched],
            stable_coefficients(h, rate, gamma_r, g_r),
            rtol=COEFFICIENT_RTOL,
            atol=0,
        )


def batch_run(backend, field, reservoir, rates):
    """Run a pumped pair from ``reservoir`` under Strang; return field and reservoir."""
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        **UNIFORM_PARAMS | {"omega": BATCH_OMEGA, "g": BATCH_G},
        **{"gamma_in": GAMMA_IN, "gamma_r": GAMMA_R, "g_r": G_R} | rates,
    )
    simu.reservoir = reservoir
    pump_r = np.full((UNIFORM_N, UNIFORM_N), BATCH_PUMP, dtype=PRECISION_COMPLEX)
    pump_t = np.ones(UNIFORM_STEPS, dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=UNIFORM_DT,
        verbose=False,
        splitting=Splitting.STRANG,
        callback_args=[(0 * pump_r, 0 * pump_t, pump_r, pump_t)],
    )
    return np.asarray(as_numpy(simu, out)), simu.reservoir


@pytest.mark.parametrize("batched", MEMBER_RATES)
def test_a_batch_runs_each_member_with_its_own_rate(backend, batched) -> None:
    """T7: a rate per member steps each member as its own run would."""
    rng = np.random.default_rng(BATCH_SEED)
    shape = (BATCH_FIELDS, 2, UNIFORM_N, UNIFORM_N)
    field = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        PRECISION_COMPLEX
    )
    reservoir = rng.random((BATCH_FIELDS, UNIFORM_N, UNIFORM_N))
    rates = MEMBER_RATES[batched]
    batch = batch_run(backend, field, reservoir, rates)
    for member in range(BATCH_FIELDS):
        own = {
            name: float(np.broadcast_to(rate, MEMBER_GAMMA_IN.shape).ravel()[member])
            for name, rate in rates.items()
        }
        solo = batch_run(backend, field[member], reservoir[member], own)
        for got, want in zip(batch, solo, strict=True):
            error = np.linalg.norm(got[member] - want) / np.linalg.norm(want)
            assert error <= BATCH_RTOL, f"member {member}: {error:.2e} off its own run"


def record_reservoir(simu, A, z, i, seen) -> None:
    """Append the reservoir a callback sees after step i, on the host."""
    seen.append(np.array(as_numpy(simu, simu.reservoir)))


def test_the_run_holds_its_own_reservoir(backend) -> None:
    """T8: the caller's array stays; the run's comes back as NumPy, to go on from."""
    simu = uniform_solver(backend, gamma_in=GAMMA_IN, gamma_r=GAMMA_R)
    given = simu.reservoir
    kept = given.copy()
    seen = []
    run(
        simu,
        np.zeros((2, UNIFORM_N, UNIFORM_N), PRECISION_COMPLEX),
        callback=record_reservoir,
        args=[(seen,)],
    )
    np.testing.assert_array_equal(given, kept)
    assert isinstance(simu.reservoir, np.ndarray)
    steps = np.arange(1, len(seen) + 1).reshape(-1, 1, 1)
    want = RESERVOIR_DENSITY * np.exp(-GAMMA_R * UNIFORM_DT * steps)
    np.testing.assert_allclose(
        seen,
        np.broadcast_to(want, np.shape(seen)),
        rtol=UNIFORM_RTOL,
        atol=0,
    )
    assert len(seen) == UNIFORM_STEPS
    run(simu, np.zeros((2, UNIFORM_N, UNIFORM_N), PRECISION_COMPLEX))
    np.testing.assert_allclose(
        simu.reservoir,
        RESERVOIR_DENSITY * np.exp(-2 * GAMMA_R * UNIFORM_T),
        rtol=UNIFORM_RTOL,
        atol=0,
    )


@pytest.mark.parametrize(
    ("reservoir", "error"),
    [
        (np.zeros((UNIFORM_N + 1, UNIFORM_N)), ValueError),
        (np.zeros((UNIFORM_N, UNIFORM_N), complex), TypeError),
    ],
    ids=["shape", "complex"],
)
def test_a_reservoir_of_the_wrong_kind_is_refused(reservoir, error) -> None:
    """T8: one that does not broadcast to a component, or a complex one."""
    simu = uniform_solver("CPU", gamma_in=GAMMA_IN)
    simu.reservoir = reservoir
    with pytest.raises(error, match="reservoir"):
        run(simu, np.zeros((2, UNIFORM_N, UNIFORM_N), PRECISION_COMPLEX))


def step_by_hand(simu, cls):
    """Take one ``cls.split_step`` of a uniform field by hand, outside a run."""
    A = uniform_field()
    A_sq = np.zeros(A.shape, np.float32)
    propagator = simu._build_propagator(np.complex64, UNIFORM_DT)
    plans = simu._build_fft_plan(A)
    return cls.split_step(simu, A, A_sq, None, propagator, plans, UNIFORM_DT)


@pytest.mark.parametrize(
    ("gamma_in", "reservoir"),
    [(0.0, np.zeros((UNIFORM_N, UNIFORM_N))), (GAMMA_IN, None)],
    ids=["reservoir", "gamma_in"],
)
def test_a_step_by_hand_refuses_the_reservoir(gamma_in, reservoir) -> None:
    """T8b: the reservoir is a run's, so a hand step with one on is refused."""
    simu = make_solver(n=UNIFORM_N, **UNIFORM_PARAMS, gamma_in=gamma_in)
    simu.reservoir = reservoir
    with pytest.raises(RuntimeError, match="inside out_field"):
        step_by_hand(simu, DDGPE)


def test_a_step_by_hand_without_the_reservoir_is_cnlse() -> None:
    """T8b: with the reservoir off, the hand step is CNLSE's."""
    simu = make_solver(n=UNIFORM_N, **UNIFORM_PARAMS)
    np.testing.assert_array_equal(step_by_hand(simu, DDGPE), step_by_hand(simu, CNLSE))


def test_trial_steps_leave_the_reservoir(backend) -> None:
    """T8c: adapt_delta_z_to_error's trial steps do not step the run's reservoir.

    The field is empty, so each call takes its three trial steps and returns
    None: a reservoir they stepped would take 2h more per step, decaying three
    times as fast (measured 75% off n(T) with the trials on the run's own).
    """
    simu = decaying_run(
        backend,
        Splitting.STRANG,
        adapt_delta_z_to_error,
        [(TRIAL_TOLERANCE, TRIAL_EVERY)],
    )
    np.testing.assert_allclose(
        simu.reservoir,
        RESERVOIR_DENSITY * np.exp(-GAMMA_R * UNIFORM_T),
        rtol=UNIFORM_RTOL,
        atol=0,
    )


def record_trial_copy(simu, A, z, i, seen) -> None:
    """Append what a trial steps: whether it is the run's array, and its values."""
    held = simu.reservoir
    with simu._trial_state_kept():
        seen.append((simu.reservoir is held, np.array(as_numpy(simu, simu.reservoir))))


def test_trial_steps_start_from_the_runs_reservoir(backend) -> None:
    """T8c: a trial steps a copy of the reservoir, holding the run's values."""
    seen = []
    decaying_run(backend, callback=record_trial_copy, args=[(seen,)])
    steps = np.arange(1, UNIFORM_STEPS + 1)
    want = RESERVOIR_DENSITY * np.exp(-GAMMA_R * UNIFORM_DT * steps)
    assert not any(same for same, _ in seen)
    np.testing.assert_allclose(
        [copy[0, 0] for _, copy in seen], want, rtol=UNIFORM_RTOL, atol=0
    )


def gaussian_state():
    """Return a Gaussian exciton and cavity, and a reservoir, in double."""
    x = np.arange(UNIFORM_N) - UNIFORM_N / ORDER_REFINEMENT
    bump = np.exp(-(x[:, None] ** 2 + x**2) / ORDER_WAIST**2)
    field = np.array(
        [np.sqrt(EXCITON_DENSITY) * bump, np.sqrt(CAVITY_DENSITY) * bump**2],
        dtype=np.complex128,
    )
    return field, RESERVOIR_DENSITY * bump


@functools.cache
def composed_run(splitting, steps):
    """Return the field and reservoir after UNIFORM_T in ``steps`` steps, as one."""
    simu = make_solver(
        "CPU", n=UNIFORM_N, **ORDER_PARAMS, gamma_in=GAMMA_IN, gamma_r=GAMMA_R, g_r=G_R
    )
    field, simu.reservoir = gaussian_state()
    out = simu.out_field(
        field,
        UNIFORM_T,
        None,
        delta_z=UNIFORM_T / steps,
        verbose=False,
        splitting=splitting,
        callback_args=[undriven(steps, np.complex128)],
    )
    return np.concatenate([np.ravel(out), np.ravel(simu.reservoir)])


def composition_error(splitting, steps):
    """Return the relative error of ``steps`` steps against the fine Yoshida run."""
    reference = composed_run(Splitting.YOSHIDA, ORDER_REFERENCE_STEPS)
    error = composed_run(splitting, steps) - reference
    return np.linalg.norm(error) / np.linalg.norm(reference)


@pytest.mark.parametrize("splitting", SPLITTINGS)
def test_the_composition_keeps_the_splittings_order(splitting) -> None:
    """T11: R sits where the scheme's order needs it, against a step it does not commute with."""
    coarse = composition_error(splitting, ORDER_STEPS[splitting])
    fine = composition_error(splitting, ORDER_REFINEMENT * ORDER_STEPS[splitting])
    order = np.log(coarse / fine) / np.log(ORDER_REFINEMENT)
    assert abs(order - ORDERS[splitting]) <= ORDER_ATOL, f"order {order:.2f}"
    assert coarse <= ORDER_ERROR[splitting], f"error {coarse:.2e}"


def noise_drawn(backend, shape, gamma, gamma_in):
    """Return the noise one seeded add_noise call adds to a zero field."""
    simu = DDGPE(
        gamma=gamma,
        power=1,
        window=float(NOISE_N),
        g=0,
        omega=0,
        T=UNIFORM_T,
        omega_exc=0,
        omega_cav=0,
        detuning=0,
        k_z=1.0,
        gamma_in=gamma_in,
        NX=NOISE_N,
        NY=NOISE_N,
        backend=backend,
    )
    simu.gamma2 = NOISE_GAMMA2 + gamma - NOISE_GAMMA
    simu.seed(NOISE_SEED)
    simu._current_delta_z = NOISE_DT
    A = simu._backend.from_numpy(np.zeros(shape, PRECISION_COMPLEX))
    DDGPE.add_noise(simu, A, NOISE_DT, 0, NOISE)
    return np.asarray(simu._backend.to_numpy(A))


@pytest.mark.parametrize(
    ("shape", "gamma_in"),
    [
        ((2, NOISE_N, NOISE_N), GAMMA_IN),
        ((BATCH_FIELDS, 2, NOISE_N, NOISE_N), MEMBER_GAMMA_IN),
    ],
    ids=["one", "batch"],
)
def test_the_noise_counts_the_conversion_as_loss(backend, shape, gamma_in) -> None:
    """T9: gamma_in on top of gamma draws what their sum as gamma draws."""
    np.testing.assert_array_equal(
        noise_drawn(backend, shape, NOISE_GAMMA, gamma_in),
        noise_drawn(backend, shape, NOISE_GAMMA + gamma_in, 0.0),
    )


def test_the_reservoir_rates_go_through_to_dict() -> None:
    """T10: from_dict(to_dict()) keeps gamma_in, gamma_r and g_r."""
    simu = make_solver(n=UNIFORM_N, gamma_in=GAMMA_IN, gamma_r=GAMMA_R, g_r=G_R)
    rebuilt = DDGPE.from_dict(simu.to_dict())
    assert (rebuilt.gamma_in, rebuilt.gamma_r, rebuilt.g_r) == (GAMMA_IN, GAMMA_R, G_R)
