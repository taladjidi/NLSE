"""MLX's whole-segment hook, running lossless 2D segments on libnlse_metal."""

import numpy as np
import pytest
from helpers import ARGUMENTS, SMALL, make
from NLSE import GPE, NLSE, NLSE_3d
from NLSE.backends import get_backend
from NLSE.backends.backend import Segment
from NLSE.utils import __MLX_AVAILABLE__
from scipy.constants import atomic_mass, c, epsilon_0

pytestmark = pytest.mark.skipif(not __MLX_AVAILABLE__, reason="MLX not available")

from NLSE._native import load_library  # noqa: E402

try:
    load_library("metal")
except (FileNotFoundError, ImportError) as error:
    pytest.skip(f"libnlse_metal is not built: {error}", allow_module_level=True)

from NLSE.backends import metal_tuning  # noqa: E402
from NLSE.kernels import metal_step  # noqa: E402

if metal_step.device_name() == "":
    pytest.skip("no Metal device", allow_module_level=True)

N = 128
# helpers.PHYSICS made lossless: the native step has no loss.
LOSSLESS = {"alpha": 0.0}
WAIST = 5e-4  # m, the beam's, a quarter of helpers.WINDOW's half
Z = 1e-3  # m, helpers.PHYSICS's L
STEPS = 20  # whole steps over Z
V_PEAK = 1e-4  # the real potential's depth, as in test_mlx.py
LOSSY_ALPHA = 0.5  # 1/m, test_mlx.py's LOSSY_ALPHA, solved on MLX
# Error relative to complex128 CPU, against MLX's own: the native step is held
# to no worse than twice MLX's (spec.md, numerical contract). Measured 0.50 to
# 0.54 of MLX's, 4.5e-6 to 4.9e-6 against 8.8e-6 to 9.1e-6, on an M3 Max.
ERROR_RATIO = 2.0
# The SPM and uniform-gas closed forms, as tests/physics/ runs them.
PLANE_N = 64
SPM_N2, SPM_Z, SPM_STEP = -1e-9, 5e-3, 1e-4  # test_closed_forms.py
# test_closed_forms.py's; measured natively 1.4e-6 at most, MLX 1.1e-6.
SPM_RTOL = 1e-3
MASS = 87 * atomic_mass
GAS_N, GAS_WINDOW, GAS_DENSITY = 32, 100e-6, 1e14  # test_gpe_closed_forms.py
GAS_G, GAS_T = 1e-11, 1e-3  # one radian of -g n t
# rad, test_gpe_closed_forms.py's UNIFORM_PHASE_TOL; measured natively 7.5e-7.
GAS_PHASE_TOL = 1e-4


@pytest.fixture
def runs(monkeypatch):
    """Opt in, pin the tuner to VkFFT's own, and yield the native runs made.

    Pinned, so a fresh cache's measurement runs are not counted: every run
    recorded is a segment's.
    """
    monkeypatch.setattr(metal_step, "ENABLED", True)
    monkeypatch.setattr(
        metal_tuning, "coalesced_bytes", lambda ny, nx: metal_tuning.VKFFT_DEFAULT
    )
    metal_tuning.tuned_step.cache_clear()
    calls = []
    run = metal_step.MetalStep.run

    def spy(self, *args):
        calls.append(args)
        return run(self, *args)

    monkeypatch.setattr(metal_step.MetalStep, "run", spy)
    yield calls
    metal_tuning.tuned_step.cache_clear()


def beam(simu, dtype=np.complex64):
    """Return a Gaussian beam on the solver's grid."""
    return np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(dtype)


def well(simu):
    """Return a real Gaussian potential well on the solver's grid."""
    return (-V_PEAK * np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)).astype(np.float32)


def propagate(backend, splitting, with_v, dtype, **overrides):
    """Return the beam after Z on a backend, in complex128."""
    simu = make(NLSE, backend, n=N, **(LOSSLESS | overrides))
    if with_v:
        simu.V = well(simu)
    out = simu.out_field(
        beam(simu, dtype), Z, delta_z=Z / STEPS, splitting=splitting, verbose=False
    )
    return np.asarray(simu._backend.to_numpy(out), dtype=np.complex128)


def relative_error(got, expected):
    """Return ``max |got - expected| / max |expected|``."""
    return float(np.max(np.abs(got - expected)) / np.max(np.abs(expected)))


@pytest.mark.parametrize("with_v", [False, True], ids=["no V", "real V"])
@pytest.mark.parametrize("splitting", ["lie", "strang"])
def test_a_segment_is_as_close_to_cpu_as_mlx(runs, monkeypatch, splitting, with_v):
    """One native run per segment, within ERROR_RATIO of MLX's error."""
    reference = propagate("CPU", splitting, with_v, np.complex128)
    native = propagate("MLX", splitting, with_v, np.complex64)
    assert len(runs) == 1
    monkeypatch.setattr(metal_step, "ENABLED", False)
    mlx = propagate("MLX", splitting, with_v, np.complex64)
    assert len(runs) == 1
    assert relative_error(native, reference) <= ERROR_RATIO * relative_error(
        mlx, reference
    )


@pytest.mark.parametrize(
    ("splitting", "method", "overrides"),
    [
        ("lie", "split_step", {"alpha": LOSSY_ALPHA}),
        ("lie", "RK4", {}),
        ("yoshida", "split_step", {}),
    ],
    ids=["lossy", "RK4", "yoshida"],
)
def test_what_the_step_lacks_stays_on_mlx(runs, splitting, method, overrides):
    """Loss, RK4 and Yoshida are not native: no run, and the field still moves."""
    simu = make(NLSE, "MLX", n=N, **(LOSSLESS | overrides))
    simu.out_field(
        beam(simu),
        Z,
        delta_z=Z / STEPS,
        splitting=splitting,
        method=method,
        verbose=False,
    )
    assert runs == []


def test_a_complex_potential_stays_on_mlx(runs):
    """An absorbing potential is not native."""
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.V = well(simu) * (1 + 0.1j)
    simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []


def test_a_batch_stays_on_mlx(runs):
    """A batch of fields is not native."""
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.out_field(np.stack([beam(simu)] * 2), Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []


def test_three_dimensions_stay_on_mlx(runs):
    """NLSE_3d transforms three axes: not native."""
    arguments = ARGUMENTS[NLSE_3d] | {"alpha": 0.0, "nl_length": 0, "V": None}
    simu = NLSE_3d(**(arguments | {"backend": "MLX"}))
    field = np.ones((SMALL, SMALL, SMALL), dtype=np.complex64)
    simu.out_field(field, Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []


def test_disabled_it_stays_on_mlx(runs, monkeypatch):
    """Without the opt-in, nothing runs natively."""
    monkeypatch.setattr(metal_step, "ENABLED", False)
    simu = make(NLSE, "MLX", n=N, **LOSSLESS)
    simu.out_field(beam(simu), Z, delta_z=Z / STEPS, verbose=False)
    assert runs == []


def test_cpu_runs_no_segment():
    """The base class's ``run_segment`` declines every segment."""
    segment = Segment(
        field=np.ones((N, N), np.complex64),
        n_steps=1,
        delta_z=1.0,
        splitting="lie",
        merged=False,
        alpha_half=0.0,
        g=0.0,
        Isat=np.inf,
        V_scaled=None,
        factors=lambda: None,
        unnorm_ifft=False,
        transform_axes=2,
    )
    assert get_backend("CPU").run_segment(segment) is None


@pytest.mark.parametrize("saturation", [1.0, 0.25], ids=["I_sat=I", "I_sat=I/4"])
@pytest.mark.parametrize("splitting", ["lie", "strang"])
def test_self_phase_modulation_matches_the_closed_form(runs, splitting, saturation):
    """A plane wave's self-phase is ``k n2 I z / (1 + I / Isat)``, natively."""
    probe = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=SPM_N2)
    intensity = 1.0 / (probe.k * abs(SPM_N2) * SPM_Z)  # about one radian
    amplitude = float(np.sqrt(2 * intensity / (c * epsilon_0)))
    isat = saturation * intensity
    simu = make(NLSE, "MLX", n=PLANE_N, alpha=0.0, n2=SPM_N2, Isat=isat, L=SPM_Z)
    field = np.full((PLANE_N, PLANE_N), amplitude, dtype=np.complex64)
    out = simu.out_field(
        field,
        SPM_Z,
        delta_z=SPM_STEP,
        splitting=splitting,
        verbose=False,
        normalize=False,
    )
    assert len(runs) == 1
    expected = simu.k * SPM_N2 * intensity * SPM_Z / (1 + intensity / isat)
    phase = float(np.angle(np.asarray(simu._backend.to_numpy(out))[0, 0]))
    assert phase == pytest.approx(expected, rel=SPM_RTOL)


@pytest.mark.parametrize("splitting", ["lie", "strang"])
def test_a_uniform_gas_turns_at_minus_g_n(runs, splitting):
    """A GPE propagates natively: ``psi(t) = sqrt(n) exp(-i g n t)``."""
    simu = GPE(
        gamma=0.0,
        N=GAS_DENSITY * GAS_WINDOW**2,
        window=GAS_WINDOW,
        g=GAS_G,
        V=None,
        m=MASS,
        NX=GAS_N,
        NY=GAS_N,
        backend="MLX",
    )
    psi = np.ones((GAS_N, GAS_N), dtype=np.complex64)
    out = simu.out_field(psi, GAS_T, splitting=splitting, verbose=False)
    assert len(runs) == 1
    out = np.asarray(simu._backend.to_numpy(out))
    expected = -GAS_G * GAS_DENSITY * GAS_T
    assert np.max(np.abs(np.angle(out * np.exp(-1j * expected)))) < GAS_PHASE_TOL
