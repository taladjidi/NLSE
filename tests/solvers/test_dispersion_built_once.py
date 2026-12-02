"""The dispersion eigenvalues are built once, not on every call."""

import numpy as np
import pytest
from NLSE import NLSE
from NLSE.solvers.nlse import PROPAGATOR_CACHE_SIZE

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
# Runs of distinct nonlocal lengths, each a response of its own: three caches' worth.
SWEEP_RUNS = 3 * PROPAGATOR_CACHE_SIZE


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
    """``SWEEP_RUNS`` nonlocal lengths leave at most PROPAGATOR_CACHE_SIZE entries."""
    simu = make_solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    for run in range(SWEEP_RUNS):
        simu.nl_length = (run + 1) * simu.window[0] / N
        simu.out_field(field, DELTA_Z, delta_z=DELTA_Z, verbose=False, plot=False)
    for name in ("_dispersion_cache", "_propagator_cache", "_separable_cache"):
        held = len(getattr(simu, name))
        assert held <= PROPAGATOR_CACHE_SIZE, (
            f"{name} holds {held} entries after {SWEEP_RUNS} lengths, over "
            f"{PROPAGATOR_CACHE_SIZE}. (Backend {backend})"
        )
