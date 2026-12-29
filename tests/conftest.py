"""Shared test configuration and fixtures."""

import contextlib
import os

import pytest
from helpers import AVAILABLE_BACKENDS
from NLSE.backends import cpu_wisdom, fused_axis, pass_tuning

if "MLX" in AVAILABLE_BACKENDS:
    from NLSE.backends import mlx_backend

# Name of each test's cache directory, kept out of its tmp_path.
CACHE_NAME = "nlse_cache"

# Dropped before any test module is imported, since several build their
# parameters from get_backend: an exported NLSE_BACKEND would run every
# backend's tests on one. An exported NLSE_QUIET would hide what tests read.
os.environ.pop("NLSE_BACKEND", None)
os.environ.pop("NLSE_QUIET", None)


@pytest.fixture(scope="session")
def wisdom_directory(tmp_path_factory):
    """Return the directory the session's tests keep FFTW wisdom in."""
    return tmp_path_factory.mktemp("fftw_wisdom")


@pytest.fixture(autouse=True)
def private_cache(tmp_path_factory, wisdom_directory, monkeypatch):
    """Give every test a cache directory of its own, holding the session's FFTW wisdom.

    Its tuning caches are empty at the start. A test that counts or corrupts
    the plans measured takes ``own_wisdom`` too.
    """
    cache = tmp_path_factory.mktemp(CACHE_NAME)
    # Windows may refuse a link: the test then measures its own plans.
    with contextlib.suppress(OSError):
        (cache / cpu_wisdom.WISDOM_DIR).symlink_to(
            wisdom_directory, target_is_directory=True
        )
    monkeypatch.setenv("NLSE_CACHE_DIR", str(cache))
    return cache


@pytest.fixture
def own_wisdom(private_cache):
    """Take the session's FFTW wisdom away: the test starts from none."""
    (private_cache / cpu_wisdom.WISDOM_DIR).unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def unblocked_cpu_step(monkeypatch):
    """Keep the CPU step unblocked, so that no test measures a grid by accident."""
    monkeypatch.setenv("NLSE_CPU_BLOCKING", "0")


def forget_native_failures():
    """Return whether NLSE warned that a native step failed, and let it warn again."""
    failed = bool(fused_axis._WARNED or pass_tuning._FAILED)
    fused_axis._WARNED.clear()
    pass_tuning._FAILED.clear()
    if "MLX" in AVAILABLE_BACKENDS:
        failed = failed or mlx_backend._warned_native_failure
        mlx_backend._warned_native_failure = False
    return failed


@pytest.fixture(autouse=True)
def native_steps_hold(request):
    """Fail a test in which a native step failed, but for one marked native_failure.

    The library steps instead and the field is right, so nothing else shows it.
    NLSE's flags are read and not its warning, which a test may ignore. What a
    wider fixture left counts for the first test that uses it.
    """
    failed_before = forget_native_failures()
    yield
    failed = forget_native_failures() or failed_before
    expected = request.node.get_closest_marker("native_failure") is not None
    assert expected or not failed, (
        "a native step failed or the tuner dropped its family: the warning says why"
    )


@pytest.fixture(params=AVAILABLE_BACKENDS)
def backend(request):
    """Yield each available backend as a test parameter."""
    return request.param
