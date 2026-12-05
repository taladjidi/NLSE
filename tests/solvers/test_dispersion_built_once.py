"""The dispersion eigenvalues are built once, not on every call."""

import numpy as np
import pytest
from helpers import make
from NLSE import CNLSE, NLSE, Method
from NLSE.solvers.nlse import DISPERSION_CACHE_SIZE, PROPAGATOR_CACHE_SIZE
from NLSE.solvers.step_size import (
    COMPONENT_ABSORPTIONS,
    COMPONENT_POTENTIALS,
    POTENTIAL_GRIDS,
)

N = 32
WAIST = 2.23e-3  # m
DELTA_Z = 1e-4  # m
# out_field calls per test: a rebuild on any call after the first counts.
RUNS = 3
# Factor the wavenumber is changed by between two runs of one solver.
WAVENUMBER_CHANGE = 0.5
# The rate against K^2 / (2 k), both float64 on the host: measured 0 apart
# (CPU, MLX). The previous wavenumber's rate is off by 1 / WAVENUMBER_CHANGE.
DISPERSION_RATE_RTOL = 1e-12
# Runs of distinct nonlocal lengths, each a response of its own: two caches' worth.
SWEEP_RUNS = 2 * DISPERSION_CACHE_SIZE
# Bound each cache is held to.
CACHE_SIZES = {
    "_dispersion_cache": DISPERSION_CACHE_SIZE,
    "_propagator_cache": PROPAGATOR_CACHE_SIZE,
    "_separable_cache": PROPAGATOR_CACHE_SIZE,
}
# The alternating run: every width and batch, both methods, a step chosen per run.
WIDTHS = (np.complex64, np.complex128)
BATCH = 3  # fields in the batched run
METHODS = (Method.SPLIT_STEP, Method.RK4)
NONLOCAL_POINTS = 2  # nl_length, in grid steps
POTENTIAL_PEAK = 1e-3  # V's peak, twice an index change
POTENTIAL_TILT = 0.5j  # Im V over Re V: an absorbing V needs a grid of its own
# Grids dropped when a run starts, since the potential may have changed.
PER_RUN = (*POTENTIAL_GRIDS, COMPONENT_POTENTIALS, COMPONENT_ABSORPTIONS)


def make_solver(backend):
    """Return the small solver both tests run.

    Args:
        backend (str): Backend name, one of ``AVAILABLE_BACKENDS``.

    Returns:
        NLSE: A 2D solver on that backend.
    """
    return NLSE(
        alpha=0,
        power=1.05,
        window=4 * WAIST,
        n2=-1.6e-9,
        V=None,
        L=1e-2,
        NX=N,
        NY=N,
        Isat=1e5,
        backend=backend,
    )


@pytest.mark.parametrize("delta_z", [None, DELTA_Z])
def test_repeated_runs_build_the_dispersion_eigenvalues_once(
    backend, delta_z, monkeypatch
):
    """``RUNS`` calls, with the step chosen or given, build them once."""
    simu = make_solver(backend)
    builds = []
    build = simu._dispersion_operator
    monkeypatch.setattr(
        simu, "_dispersion_operator", lambda: builds.append(1) or build()
    )
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    for _ in range(RUNS):
        simu.out_field(field, DELTA_Z, delta_z=delta_z, verbose=False, plot=False)
    assert len(builds) == 1


def test_a_new_wavenumber_rebuilds_them(backend):
    """Built once per wavenumber: after k changes, the rate is ``K^2 / (2 k)``."""
    simu = make_solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    simu.out_field(field, DELTA_Z, delta_z=DELTA_Z, verbose=False, plot=False)
    simu.k = simu.k * WAVENUMBER_CHANGE
    expected = float(np.max(simu.Kxx**2 + simu.Kyy**2)) / (2 * simu.k)
    assert simu._max_dispersion_rate() == pytest.approx(
        expected, rel=DISPERSION_RATE_RTOL
    ), "the dispersion rate kept the eigenvalues of the previous wavenumber"


def test_a_sweep_of_lengths_keeps_the_caches_bounded(backend):
    """``SWEEP_RUNS`` nonlocal lengths leave each cache within its bound."""
    simu = make_solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    for run in range(SWEEP_RUNS):
        simu.nl_length = (run + 1) * simu.window[0] / N
        simu.out_field(field, DELTA_Z, delta_z=DELTA_Z, verbose=False, plot=False)
    for name, size in CACHE_SIZES.items():
        held = len(getattr(simu, name))
        assert held <= size, (
            f"{name} holds {held} entries after {SWEEP_RUNS} lengths, over "
            f"{size}. (Backend {backend})"
        )


def alternating_run(simu, beam):
    """Run beam through every width, batched or not, and both methods.

    Args:
        simu (CNLSE): The solver.
        beam (np.ndarray): One field, components stacked.
    """
    for width in WIDTHS:
        for E in (beam, np.stack([beam] * BATCH)):
            for method in METHODS:
                simu.out_field(E.astype(width), DELTA_Z, method=method, verbose=False)


@pytest.mark.filterwarnings("ignore:The .* backend does not support double")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.LIE on a complex128")
def test_an_alternating_run_rebuilds_nothing(backend):
    """A second pass of the alternating run finds every entry the first built.

    The run is coupled and nonlocal, with a complex V, and cycles widths,
    batches and methods: the cache's largest working set.
    """
    simu = make(CNLSE, backend, n=N, symmetric=False)
    simu.nl_length = NONLOCAL_POINTS * simu.window[0] / N
    bump = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    simu.V = (POTENTIAL_PEAK * (1 + POTENTIAL_TILT) * bump).astype(np.complex64)
    beam = np.stack([bump, bump]).astype(np.complex64)
    alternating_run(simu, beam)
    built = {k: v for k, v in simu._dispersion_cache.items() if k[-1] not in PER_RUN}
    alternating_run(simu, beam)
    rebuilt = [k for k, v in built.items() if simu._dispersion_cache.get(k) is not v]
    assert not rebuilt, (
        f"{len(rebuilt)} of {len(built)} entries rebuilt on the second pass, "
        f"the cache holding {DISPERSION_CACHE_SIZE}. (Backend {backend})"
    )
