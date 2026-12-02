"""Integration tests for automatic backend selection."""

from unittest.mock import Mock

import NLSE.backends as backends
import numpy as np
import pytest
from helpers import as_numpy, random_field
from NLSE import NLSE
from NLSE.backends import benchmark

# Every solver in this file is the same one; the tests differ in backend and,
# in two of them, grid size: OTHER_N, a grid the others do not benchmark, and
# RUN_N, the auto run's, small so that its benchmark stays short.
N = 256
OTHER_N = 128
RUN_N = 64
alpha = 0
power = 1
window = 1e-3
n2 = 1e-20
L = 1e-2
# What a benchmark that should not have run answers with: get_backend raises
# on it, so the run cannot pass by benchmarking and happening to pick CPU.
NOT_A_BACKEND = "NO_SUCH_BACKEND"


def make_solver(backend="CPU", n=N, **overrides):
    """Return an NLSE with this module's parameters.

    Args:
        backend (str): Backend name.
        n (int): Grid size, square.
        **overrides: Any constructor argument, by keyword.

    Returns:
        NLSE: The solver.
    """
    params = {
        "alpha": alpha,
        "power": power,
        "window": window,
        "n2": n2,
        "V": None,
        "L": L,
        "NX": n,
        "NY": n,
        "backend": backend,
    }
    params.update(overrides)
    return NLSE(**params)


class TestAutoBackendSelection:
    """Test NLSE initialization with auto backend."""

    def test_auto_backend_adapts_to_grid_size(self):
        """Test that auto backend considers actual grid size."""
        # Create solver with specific grid size
        simu = make_solver("auto", n=OTHER_N)

        # The backend picked is the fastest at this grid, as the cache ranks them
        assert simu.backend == backends.backends_by_speed((OTHER_N, OTHER_N))[0]
        cache = benchmark.load_benchmark_cache((OTHER_N, OTHER_N))
        assert cache["grid_size"] == [OTHER_N, OTHER_N]

    def test_manual_backend_override(self):
        """Test that manual backend selection still works."""
        simu_cpu = make_solver()

        assert simu_cpu.backend == "CPU"

    def test_backend_property_with_auto(self):
        """Test setting backend property to 'auto'."""
        simu = make_solver()

        # Change to auto
        simu.backend = "auto"

        assert simu.backend == backends.backends_by_speed((N, N))[0]


class TestEnvironmentVariables:
    """Test environment variable control."""

    def test_env_backend_override(self, monkeypatch):
        """NLSE_BACKEND wins over "auto", which then benchmarks nothing."""
        monkeypatch.setenv("NLSE_BACKEND", "cpu")
        monkeypatch.setattr(
            benchmark,
            "get_fastest_backend",
            lambda *args, **kwargs: NOT_A_BACKEND,
        )
        assert backends.get_backend("auto").name == "CPU"

    def test_env_backend_not_installed_falls_back_once(self, monkeypatch):
        """NLSE_BACKEND naming a missing backend falls back, not recurses."""
        monkeypatch.setenv("NLSE_BACKEND", "CUPY")
        monkeypatch.setattr(backends, "_CUPY_AVAILABLE", False)
        with pytest.warns(UserWarning, match="CUPY backend is not installed"):
            backend = backends.get_backend("CPU", (N, N))
        assert backend.name == backends.backends_by_speed((N, N))[0]

    def test_env_force_benchmark(self, monkeypatch):
        """NLSE_FORCE_BENCHMARK=1 measures again although a cache fits."""
        benchmark.get_fastest_backend((N, N), force_benchmark=True)
        spy = Mock(wraps=benchmark.benchmark_all_backends)
        monkeypatch.setattr(benchmark, "benchmark_all_backends", spy)
        monkeypatch.setenv("NLSE_FORCE_BENCHMARK", "1")
        backends.get_backend("auto", (N, N))
        spy.assert_called_once_with((N, N))


class TestBackendConsistency:
    """Test that auto-selected backend works correctly."""

    def test_auto_backend_runs_simulation(self):
        """A run on the backend auto picked is the run on that backend by name."""
        auto = make_solver("auto", n=RUN_N)
        named = make_solver(auto.backend, n=RUN_N)
        field = random_field((RUN_N, RUN_N))
        got = as_numpy(auto, auto.out_field(field.copy(), L, verbose=False))
        expected = as_numpy(named, named.out_field(field.copy(), L, verbose=False))
        np.testing.assert_array_equal(got, expected)


class TestCacheManagement:
    """Test cache management with NLSE integration."""

    def test_cache_invalidation_forces_rebenchmark(self):
        """Test that cache invalidation works in full workflow."""
        from NLSE.utils import get_benchmark_cache_path

        # Create solver with auto backend to populate cache
        simu1 = make_solver("auto")
        assert simu1.backend == backends.backends_by_speed((N, N))[0]

        # Invalidate cache
        benchmark.invalidate_cache()
        cache_path = get_benchmark_cache_path()
        assert not cache_path.exists(), "Cache should be invalidated"

        # Create new solver (should re-benchmark and recreate cache)
        simu2 = make_solver("auto")

        # Should select the fastest backend and recreate cache
        assert simu2.backend == backends.backends_by_speed((N, N))[0]
        assert cache_path.exists(), "Cache should be recreated after invalidation"

    def test_view_benchmark_results(self):
        """Test viewing benchmark results after auto selection."""
        # Create solver with auto backend
        simu = make_solver("auto")

        # Load and verify benchmark results
        results = benchmark.load_benchmark_cache((N, N))
        assert results["grid_size"] == [N, N]
        assert backends.backends_by_speed((N, N))[0] == simu.backend
