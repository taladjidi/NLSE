"""FFT plans are built once per transform, not once per propagation."""

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, as_numpy, random_field
from NLSE import NLSE
from NLSE.backends import get_backend

N = 32
WAIST = 2.23e-3
BASE = {
    "alpha": 0.0,
    "power": 1.05,
    "window": 4 * WAIST,
    "n2": -1.6e-9,
    "V": None,
    "L": 10e-3,
    "Isat": 10e4,
}
# Fields of the fft_into test: members, grid side in points.
FFT_INTO_MEMBERS = 3
FFT_INTO_SIDE = 64
# fft_into against float64 numpy: float32 data and transform. The largest error is
# 6.2e-8 of the spectrum peak on CPU, CL and MLX (3 members, side 64).
FFT_INTO_RTOL = 1e-6


def solver(backend_name, n=N):
    """Return a solver on an n x n grid."""
    return NLSE(NX=n, NY=n, backend=backend_name, **BASE)


def gaussian(simu):
    """Return a Gaussian input field for this solver's grid."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_same_transform_is_planned_once(backend_name):
    """Repeated builds of one transform must return the same plan."""
    backend = get_backend(backend_name)
    backend.clear_fft_plans()
    first = backend.build_fft((N, N), (-2, -1), np.complex64)
    second = backend.build_fft((N, N), (-2, -1), np.complex64)
    assert first is second, (
        f"{backend_name} rebuilt a plan for a transform it had already planned"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_different_transforms_get_different_plans(backend_name):
    """Shape, axes and dtype must each separate cache entries."""
    backend = get_backend(backend_name)
    backend.clear_fft_plans()
    base = backend.build_fft((N, N), (-2, -1), np.complex64)
    assert backend.build_fft((2 * N, N), (-2, -1), np.complex64) is not base
    assert backend.build_fft((N, N), (-1,), np.complex64) is not base
    if backend.supports_double_precision():
        assert backend.build_fft((N, N), (-2, -1), np.complex128) is not base


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_propagation_reuses_the_plan(backend_name):
    """A second out_field must not plan again."""
    simu = solver(backend_name)
    E = gaussian(simu)
    simu.out_field(E.copy(), 1e-3, verbose=False, plot=False, delta_z=1e-4)
    first = simu.plans
    simu.out_field(E.copy(), 1e-3, verbose=False, plot=False, delta_z=1e-4)
    assert simu.plans is first, (
        f"{backend_name} planned again on the second propagation"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_solvers_on_one_grid_share_a_plan(backend_name):
    """A parameter sweep must plan once, not once per point."""
    a, b = solver(backend_name), solver(backend_name)
    E = gaussian(a)
    for simu in (a, b):
        simu.out_field(E.copy(), 1e-3, verbose=False, plot=False, delta_z=1e-4)
    assert a.plans is b.plans, (
        f"{backend_name}: two solvers on the same grid hold different plans, "
        f"so a sweep pays the planning cost per point"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_shared_plan_does_not_couple_solvers(backend_name):
    """Sharing a plan must not let one solver's field reach another."""
    strong = solver(backend_name)
    weak = NLSE(NX=N, NY=N, backend=backend_name, **{**BASE, "n2": -1e-12})
    E = gaussian(strong)

    together_strong = as_numpy(
        strong,
        strong.out_field(E.copy(), 2e-3, verbose=False, plot=False, delta_z=1e-4),
    )
    together_weak = as_numpy(
        weak, weak.out_field(E.copy(), 2e-3, verbose=False, plot=False, delta_z=1e-4)
    )

    alone = NLSE(NX=N, NY=N, backend=backend_name, **BASE)
    get_backend(backend_name).clear_fft_plans()
    expected = as_numpy(
        alone, alone.out_field(E.copy(), 2e-3, verbose=False, plot=False, delta_z=1e-4)
    )

    np.testing.assert_allclose(
        np.asarray(together_strong),
        np.asarray(expected),
        rtol=1e-5,
        atol=1e-6 * float(np.max(np.abs(expected))),
        err_msg=f"{backend_name}: sharing a cached plan changed the result",
    )
    assert not np.allclose(together_strong, together_weak), (
        "precondition: the two solvers should disagree, so the check above "
        "is not trivially satisfied"
    )


@pytest.mark.skipif("CL" not in AVAILABLE_BACKENDS, reason="OpenCL not available")
def test_vkfft_apps_are_built_on_demand():
    """Only the apps a run actually uses may be compiled."""
    backend = get_backend("CL")
    backend.clear_fft_plans()
    plan = backend.build_fft((N, N), (-2, -1), np.complex64)[0]

    assert plan._app is None and plan._app_oop is None, (
        "a freshly built plan should have compiled nothing yet"
    )

    from pyopencl import array as cla

    A = cla.zeros(backend.queue, (N, N), np.complex64)
    plan.fft(A, A)
    assert plan._app is not None, "the in-place app should now exist"
    assert plan._app_oop is None, (
        "a forward transform must not have compiled the out-of-place app"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_fft_into_leaves_its_input_alone(backend_name):
    """fft_into returns the transform of the field, which it leaves as it was."""
    backend = get_backend(backend_name)
    host = random_field((FFT_INTO_MEMBERS, FFT_INTO_SIDE, FFT_INTO_SIDE))
    field = backend.from_numpy(host)
    plans = backend.build_fft(field.shape, (-2, -1), field.dtype, array=field)
    out = backend.fft_into(field, backend.allocate_field(host.shape, host.dtype), plans)
    np.testing.assert_allclose(
        np.asarray(backend.to_numpy(out)),
        np.fft.fft2(host.astype(np.complex128)),
        rtol=FFT_INTO_RTOL,
        atol=FFT_INTO_RTOL * FFT_INTO_SIDE**2,
    )
    assert np.array_equal(np.asarray(backend.to_numpy(field)), host)
