"""A callback's set_medium: the steps after it apply the new potential.

A run whose callback sets V after its first step must end where a run built
with that V ends, but for the one step taken on the old one. Every solver
with a potential per component, on both schemes and both interactions.
"""

import numpy as np
import pytest
from helpers import as_numpy, make
from NLSE import CNLSE, DDGPE, NLSE, CNLSE_1d, Method

STEPS = 20  # a stale potential errs over all of them, the tolerance one
# Phase in rad a potential step adds per step: small enough that the one
# missed step stays first order, large enough to sit far above float32.
PHASE_PER_STEP = 0.02
# Remaining steps are unitary but for Kerr, loss and the Rabi term: the error
# measured at most 0.88 of the bound (every case, CPU, CL and MLX); a stale
# potential's is about STEPS times it.
GROWTH_MARGIN = 2
GAUSSIAN_WIDTH = 0.25  # of the window
NONLOCAL_WIDTH = 1 / 16  # nl_length, of the window
N = 32  # points per axis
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


def build(cls, backend, nl_length):
    """Return a solver of cls with no potential and nl_length a fraction of its window."""
    if cls is DDGPE:
        window = DDGPE_ARGS["window"]
        return DDGPE(**DDGPE_ARGS, nl_length=nl_length * window, backend=backend)
    simu = make(cls, backend, n=N, symmetric=False)
    simu.nl_length = nl_length * simu.window[0]
    return simu


def gaussian(simu, width, centre=0.0):
    """Return a Gaussian of the grid, of width and centre fractions of the window."""
    window = simu.window[0]
    axes = (simu.XX, simu.YY) if hasattr(simu, "XX") else (simu.X,)
    r_sq = sum((x / window - centre) ** 2 for x in axes)
    return np.exp(-r_sq / width**2)


def potentials(simu, delta_z, switch):
    """Return the potentials before and after the switch, and the larger scale.

    Each is ``PHASE_PER_STEP`` at its peak, two bumps of different centres
    and signs, so the switch changes the field's shape and not only its phase.
    """
    scales = [
        abs(v)
        for k, v in simu._step_constants().items()
        if k in ("_k_half", "_k2_half")
    ]
    amplitude = PHASE_PER_STEP / (max(scales) * delta_z)
    first = (amplitude * gaussian(simu, GAUSSIAN_WIDTH, 0.1)).astype(np.float32)
    second = (-amplitude * gaussian(simu, GAUSSIAN_WIDTH, -0.1)).astype(np.float32)
    return {
        "None->V": (None, second),
        "V->V'": (first, second),
        "V->None": (first, None),
    }[switch], max(scales)


def field(simu):
    """Return the initial field, one Gaussian per component."""
    beam = gaussian(simu, GAUSSIAN_WIDTH).astype(np.complex64)
    return np.stack([beam, beam]) if isinstance(simu, CNLSE) else beam


def run(simu, E, delta_z, method, switch_to):
    """Propagate E over STEPS steps, setting the potential switch_to after the first.

    A switch_to of False sets nothing. DDGPE runs with a pump and probe of zero.
    """
    callbacks = [] if switch_to is False else [set_medium_after_first_step]
    args = [(switch_to,)] if callbacks else []
    if isinstance(simu, DDGPE):
        zero = np.zeros(simu.XX.shape, dtype=np.complex64)
        silent = np.zeros(STEPS + 1, dtype=np.complex64)
        out = simu.out_field(
            E,
            STEPS * delta_z,
            None,
            delta_z=delta_z,
            verbose=False,
            callback=callbacks,
            callback_args=[(zero, silent, zero, silent), *args],
        )
    else:
        out = simu.out_field(
            E,
            STEPS * delta_z,
            delta_z=delta_z,
            method=method,
            verbose=False,
            callback=callbacks,
            callback_args=args,
        )
    return as_numpy(simu, out)


def set_medium_after_first_step(simu, A, z, i, V):
    """Set the potential V after the run's first step."""
    if i == 0:
        simu.set_medium(V)
    else:
        pass  # once is the switch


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
    """set_medium at step 0 ends a step's potential away from a run built with V.

    The bound: the first step multiplied the field by ``exp(i s V_old dz)``
    instead of ``exp(i s V_new dz)``, ``s`` the solver's scale, so it is off by
    at most ``|s| max|V_new - V_old| dz`` of the field's norm, each component's.
    """
    probe = build(cls, backend, nl_length)
    delta_z = probe.L / STEPS if hasattr(probe, "L") else DDGPE_ARGS["T"] / STEPS
    (before, after), scale = potentials(probe, delta_z, switch)
    switched = build(cls, backend, nl_length)
    switched.V = before
    built = build(cls, backend, nl_length)
    built.V = after
    E = field(probe)
    got = run(switched, E, delta_z, method, after)
    expected = run(built, E, delta_z, method, False)
    change = np.max(
        np.abs((0 if after is None else after) - (0 if before is None else before))
    )
    one_step = scale * change * delta_z
    pairs = zip(got, expected) if isinstance(probe, CNLSE) else [(got, expected)]
    for component, (g, e) in enumerate(pairs):
        error = np.linalg.norm(g - e) / np.linalg.norm(e)
        assert error <= GROWTH_MARGIN * one_step, (
            f"{cls.__name__} {method.name} {switch}, component {component}: "
            f"{error:.3g} off the run built with V, over the one-step "
            f"bound {one_step:.3g} x {GROWTH_MARGIN}. (Backend {backend})"
        )
