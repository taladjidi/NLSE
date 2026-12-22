"""A callback's set_medium: the steps after it apply the new potential.

A run whose callback sets V after its first step must end where a run built
with that V ends, but for the one step taken on the old one. Every solver
with a potential per component, on both schemes and both interactions, then
one axis at a time around the split-step base case; and a uniform V switched
on mid-run against its closed form.
"""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, as_numpy, make
from NLSE import CNLSE, DDGPE, NLSE, CNLSE_1d, Method, Splitting

STEPS = 20  # a stale potential errs over all of them, the tolerance one
# Phase in rad a potential step adds per step: small enough that the one
# missed step stays first order, large enough to sit far above float32.
PHASE_PER_STEP = 0.02
# Remaining steps are unitary but for Kerr, loss and the Rabi term: the error
# measured at most 0.96 of the one-step quantity, 0.48 of the bound (complex V;
# 0.88 for the rest; CPU, CL, MLX); a stale potential's is about STEPS times it.
GROWTH_MARGIN = 2
GAUSSIAN_WIDTH = 0.25  # of the window
# Centres of the two potentials' bumps, of the window: apart, so that the
# switch moves the field's shape and not only its phase.
FIRST_CENTRE = 0.1
SECOND_CENTRE = -0.1
NONLOCAL_WIDTH = 1 / 16  # nl_length, of the window
N = 32  # points per axis
# A transposed device grid against the host's: a length (m) and field amplitude
# (V/m, unnormalized) at which V = 1e-3 or n2 = -1e-9 m^2/W moves the field.
TRANSPOSED_LENGTH = 1e-3
TRANSPOSED_AMPLITUDE = 1e3
TRANSPOSED_STEPS = 100
TRANSPOSED_RTOL = 1e-6  # of the peak
# DDGPE: a uniform cavity with weak Rabi coupling and interaction, in its units.
DDGPE_ARGS = {
    "gamma": 0,
    "power": 1,
    "window": 16.0,
    "g": 0.5,
    "omega": 1.0,
    "T": 1.0,
    "omega_exc": 2.0,
    "omega_cav": 2.0,
    "detuning": 0,
    "k_z": 1.0,
    "NX": N,
    "NY": N,
}
SOLVERS = [NLSE, CNLSE, CNLSE_1d, DDGPE]
SWITCHES = ["None->V", "V->V'", "V->None"]
# The base case the variants step off: split step, local, one V for another.
BASE = {
    "method": Method.SPLIT_STEP,
    "nl_length": 0,
    "switch": "V->V'",
    "splitting": Splitting.LIE,
    "tilt": 0,
    "batch": None,
    "dtype": np.complex64,
}
ABSORPTION_TILT = 0.5  # Im V over Re V of the complex variant: it absorbs
BATCH = 3  # fields in the batched variant
# One axis at a time around BASE. STRANG merges the halves of consecutive
# steps in the scalar solvers; complex128 runs where the backend has fp64.
VARIANTS = {
    "strang": {"splitting": Splitting.STRANG},
    "yoshida": {"splitting": Splitting.YOSHIDA},
    "complex-V": {"tilt": ABSORPTION_TILT},
    "batch": {"batch": BATCH},
    "complex128": {"dtype": np.complex128},
}
# The closed-form case: V on after SWITCH_STEP + 1 steps, worth TOTAL_PHASE rad
# over the rest of the run at the largest of the solver's rates.
SWITCH_STEP = STEPS // 2 - 1
TOTAL_PHASE = 1.0
# Off the closed form by round-off alone, V commuting with every other term:
# measured at most 1.0e-6 (complex64, CPU, CL and MLX).
CLOSED_FORM_RTOL = 1e-5


def build(cls, backend, nl_length):
    """Return a solver of cls with no potential and nl_length a fraction of its window."""
    if cls is DDGPE:
        window = DDGPE_ARGS["window"]
        return DDGPE(**DDGPE_ARGS, nl_length=nl_length * window, backend=backend)
    simu = make(cls, backend, n=N, symmetric=False)
    simu.nl_length = nl_length * simu.window[0]
    return simu


def step_of(simu):
    """Return the step that takes the run over the solver's L (DDGPE: T) in STEPS."""
    return simu.L / STEPS if hasattr(simu, "L") else DDGPE_ARGS["T"] / STEPS


def gaussian(simu, width, centre=0.0):
    """Return a Gaussian of the grid, of width and centre fractions of the window."""
    window = simu.window[0]
    axes = (simu.XX, simu.YY) if hasattr(simu, "XX") else (simu.X,)
    r_sq = sum((x / window - centre) ** 2 for x in axes)
    return np.exp(-r_sq / width**2)


def potentials(simu, delta_z, switch, tilt=0):
    """Return the potentials before and after the switch, and the larger scale.

    Each is ``PHASE_PER_STEP`` at its peak, two bumps of different centres
    and signs, so the switch changes the field's shape and not only its phase.
    A tilt adds ``1j * tilt`` times each, an absorbing part.
    """
    scales = [
        abs(v)
        for k, v in simu._step_constants().items()
        if k in ("_k_half", "_k2_half")
    ]
    amplitude = PHASE_PER_STEP / (max(scales) * delta_z)
    amplitude, dtype = (
        (amplitude * (1 + 1j * tilt), np.complex64) if tilt else (amplitude, np.float32)
    )
    first = (amplitude * gaussian(simu, GAUSSIAN_WIDTH, FIRST_CENTRE)).astype(dtype)
    second = (-amplitude * gaussian(simu, GAUSSIAN_WIDTH, SECOND_CENTRE)).astype(dtype)
    return {
        "None->V": (None, second),
        "V->V'": (first, second),
        "V->None": (first, None),
    }[switch], max(scales)


def field(simu, dtype=np.complex64, batch=None):
    """Return the initial field, one Gaussian per component, batch of them if given."""
    beam = gaussian(simu, GAUSSIAN_WIDTH).astype(dtype)
    beam = np.stack([beam, beam]) if isinstance(simu, CNLSE) else beam
    return beam if batch is None else np.stack([beam] * batch)


def components(simu, A):
    """Return A's components along the first axis: one for a scalar solver."""
    if isinstance(simu, CNLSE):
        return np.moveaxis(A, -3 if hasattr(simu, "XX") else -2, 0)
    return [A]


def run(simu, E, delta_z, method, switch_to, splitting=Splitting.LIE, step=0):
    """Propagate E over STEPS steps, setting the potential switch_to after step.

    A switch_to of False sets nothing. DDGPE runs with a pump and probe of zero.
    """
    callbacks = [] if switch_to is False else [set_medium_after_step]
    args = [(switch_to, step)] if callbacks else []
    if isinstance(simu, DDGPE):
        zero = np.zeros(simu.XX.shape, dtype=E.dtype)
        silent = np.zeros(STEPS + 1, dtype=E.dtype)
        out = simu.out_field(
            E,
            STEPS * delta_z,
            None,
            delta_z=delta_z,
            splitting=splitting,
            verbose=False,
            callback=callbacks,
            callback_args=[(zero, silent, zero, silent), *args],
        )
    else:
        out = simu.out_field(
            E,
            STEPS * delta_z,
            delta_z=delta_z,
            splitting=splitting,
            method=method,
            verbose=False,
            callback=callbacks,
            callback_args=args,
        )
    return as_numpy(simu, out)


def set_medium_after_step(simu, A, z, i, V, step):
    """Set the potential V after the run's step (0 for its first)."""
    if i == step:
        simu.set_medium(V)


def check_one_step_off(backend, cls, case):
    """Run case's switch and the run built with its V; assert the one-step bound.

    The first step multiplied the field by ``exp(i s V_old dz)`` instead of
    ``exp(i s V_new dz)``, ``s`` the solver's scale, so it is off by at most
    ``|s| max|V_new - V_old| dz`` of the field's norm, each component's.
    """
    probe = build(cls, backend, case["nl_length"])
    delta_z = step_of(probe)
    (before, after), scale = potentials(probe, delta_z, case["switch"], case["tilt"])
    switched = build(cls, backend, case["nl_length"])
    switched.V = before
    built = build(cls, backend, case["nl_length"])
    built.V = after
    E = field(probe, case["dtype"], case["batch"])
    method, splitting = case["method"], case["splitting"]
    got = run(switched, E, delta_z, method, after, splitting)
    expected = run(built, E, delta_z, method, False, splitting)
    change = np.max(
        np.abs((0 if after is None else after) - (0 if before is None else before))
    )
    one_step = scale * change * delta_z
    pairs = zip(components(probe, got), components(probe, expected))
    for component, (g, e) in enumerate(pairs):
        error = np.linalg.norm(g - e) / np.linalg.norm(e)
        assert error <= GROWTH_MARGIN * one_step, (
            f"{cls.__name__} {case}, component {component}: {error:.3g} off the "
            f"run built with V, over the one-step bound {one_step:.3g} x "
            f"{GROWTH_MARGIN}. (Backend {backend})"
        )


def phase_rates(simu):
    """Return each component's phase rate per unit V, in physical variables.

    NLSE's V is twice an index change, so it adds ``k V / 2`` per metre, each
    component at its own k; DDGPE's is an energy rate, ``-V`` per ps.
    """
    if isinstance(simu, DDGPE):
        return [-1.0, -1.0]
    elif isinstance(simu, CNLSE):
        return [simu.k / 2, simu.k2 / 2]
    else:
        return [simu.k / 2]


CASES = [
    (cls, method)
    for cls in SOLVERS
    for method in (Method.SPLIT_STEP, Method.RK4)
    # DDGPE.out_field takes no method: it splits.
    if not (cls is DDGPE and method is Method.RK4)
]


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("nl_length", [0, NONLOCAL_WIDTH], ids=["local", "nonlocal"])
@pytest.mark.parametrize(
    "cls,method", CASES, ids=[f"{c.__name__}-{m.name}" for c, m in CASES]
)
def test_a_callback_set_medium_gives_the_run_built_with_it(
    backend, cls, method, nl_length, switch
):
    """set_medium at step 0 ends a step's potential away from a run built with V."""
    case = {**BASE, "method": method, "nl_length": nl_length, "switch": switch}
    check_one_step_off(backend, cls, case)


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA with loss")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.LIE on a complex128")
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda cls: cls.__name__)
def test_one_axis_off_the_base_case(backend, cls, variant):
    """The bound holds for each splitting, a complex V, a batch and complex128."""
    case = {**BASE, **VARIANTS[variant]}
    if case["dtype"] == np.complex128 and backend != "CPU":
        pytest.skip(f"{backend} has no fp64 here")
    check_one_step_off(backend, cls, case)


@pytest.mark.parametrize("cls", SOLVERS, ids=lambda cls: cls.__name__)
def test_a_uniform_v_switched_on_mid_run_adds_its_closed_form_phase(backend, cls):
    """A uniform V on after SWITCH_STEP adds ``rate V (z - z_switch)`` to each component.

    A uniform V commutes with every other term, so the run is the run without
    it times that phase, each component at its own rate.
    """
    simu = build(cls, backend, 0)
    plain = build(cls, backend, 0)
    delta_z = step_of(simu)
    rates = phase_rates(simu)
    remaining = (STEPS - SWITCH_STEP - 1) * delta_z
    V = np.full(
        gaussian(simu, 1).shape, TOTAL_PHASE / (max(map(abs, rates)) * remaining)
    )
    E = field(simu)
    got = run(simu, E, delta_z, Method.SPLIT_STEP, V, step=SWITCH_STEP)
    without = run(plain, E, delta_z, Method.SPLIT_STEP, False)
    pairs = zip(components(simu, got), components(simu, without), rates)
    for component, (g, w, rate) in enumerate(pairs):
        expected = w * np.exp(1j * rate * V.flat[0] * remaining)
        error = np.linalg.norm(g - expected) / np.linalg.norm(expected)
        assert error <= CLOSED_FORM_RTOL, (
            f"{cls.__name__}, component {component}: {error:.3g} off the closed "
            f"form, over {CLOSED_FORM_RTOL}. (Backend {backend})"
        )


def _transposed_run(backend, name, peak_value, transposed):
    """Run with a grid medium set, from the host or as a transposed device view."""
    x = np.linspace(-1, 1, N)
    bump = np.exp(-8 * ((x[:, None] - 0.3) ** 2 + 4 * x[None, :] ** 2))
    grid = (peak_value * bump).astype(np.float32)
    field = np.exp(-4 * ((x[:, None] - 0.2) ** 2 + 3 * x[None, :] ** 2))
    field = (TRANSPOSED_AMPLITUDE * field).astype(np.complex64)
    simu = make(
        NLSE,
        backend,
        n=N,
        n2=0.0,
        alpha=0.0,
        power=1.0,
        window=1e-3,
        L=TRANSPOSED_LENGTH,
    )
    if transposed:
        grid = simu._backend.from_numpy(np.ascontiguousarray(grid.T)).T
    setattr(simu, name, grid)
    out = simu.out_field(
        field,
        TRANSPOSED_LENGTH,
        delta_z=TRANSPOSED_LENGTH / TRANSPOSED_STEPS,
        normalize=False,
        verbose=False,
    )
    return as_numpy(simu, out)


@pytest.mark.parametrize(
    "backend", [name for name in AVAILABLE_BACKENDS if name != "CPU"]
)
@pytest.mark.parametrize("name, peak_value", [("V", 1e-3), ("n2", -1e-9)])
def test_a_transposed_device_grid_is_read_in_its_logical_order(
    backend, name, peak_value
):
    """A device grid with Fortran strides runs as the same values on the host."""
    expected = _transposed_run(backend, name, peak_value, transposed=False)
    got = _transposed_run(backend, name, peak_value, transposed=True)

    np.testing.assert_allclose(
        got, expected, rtol=0, atol=TRANSPOSED_RTOL * np.abs(expected).max()
    )
