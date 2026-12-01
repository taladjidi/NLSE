from unittest.mock import Mock

import numpy as np
import pytest
from helpers import (
    PRECISION_COMPLEX,
    WAVELENGTH2,
    as_numpy,
    assert_c_contiguous,
    gaussian_beam,
    make,
)
from NLSE import CNLSE, CNLSE_1d
from scipy.constants import c, epsilon_0

if CNLSE.__CUPY_AVAILABLE__:
    import cupy as cp

N = 256
n12 = -1e-10
waist = 2.23e-3
window = 4 * waist
L = 1e-3

# Step used wherever a test builds a propagator or takes a step by hand.
DZ_TEST = 1e-4
# A beam well inside the window and well resolved: 16 waists across the
# window, 16 cells across the waist.
BEAM_WAIST = window / 16
# Absolute tolerance of the one-step Gaussian beam check, unit peak; the
# step lands within 3.6e-7 on CPU and MLX (float32).
BEAM_ATOL = 1e-5
# Second wavelength for the per-component tests, in m: half the solver's
# default 780 nm, so k2 = 2 k. helpers.WAVELENGTH2, 795 nm, is within 2% of
# 780 nm, too close for a test to tell k2 from k.
SHORT_WAVELENGTH = 390e-9
# A uniform field on this grid: nothing diffracts, so any size will do.
UNIFORM_N = 32
# Loss of the per-component decay test, in 1/m: alpha L = 0.2, and the helper's
# asymmetry gives component 2 half of it.
DECAY_ALPHA = 200.0
# Float32 phases and intensities after ten steps: measured worst case 1.6e-6
# (MLX split-step decay) over the two per-component tests, CPU and MLX. Smallest
# effect guarded: component 2 losing at alpha, 10% of its intensity.
COMPONENT_RTOL = 1e-5
# Rabi coupling, in 1/m: any nonzero one, to show the rotations are counted.
RABI_RATE = 1.0
# Steps of the Rabi rotation test: enough to take both rotations of a step.
RABI_STEPS = 4


def make_solver(backend="CPU", n=N, **overrides):
    """Return a CNLSE with this module's parameters."""
    return make(CNLSE, backend, n=n, **overrides)


def test_prepare_output_array(backend) -> None:
    simu = make_solver(backend)
    A = np.ones((2, N, N), dtype=PRECISION_COMPLEX)
    out, out_sq = simu._prepare_output_array(A, normalize=True)
    assert_c_contiguous(out, f"Output array is not C-contiguous. (Backend {backend})")
    assert_c_contiguous(
        out_sq, f"Output array is not C-contiguous. (Backend {backend})"
    )
    out = as_numpy(simu, out)
    integral = (
        (out.real * out.real + out.imag * out.imag) * simu.delta_X * simu.delta_Y
    ).sum(axis=simu._last_axes)
    integral *= c * epsilon_0 / 2
    assert np.allclose(
        integral,
        np.array([simu.power, simu.power2]),
        rtol=1e-4,
    ), f"Normalization failed. (Backend {backend})"
    assert out.shape == (
        2,
        N,
        N,
    ), f"Output array has wrong shape. (Backend {backend})"
    np.testing.assert_allclose(
        out / np.max(np.abs(out)),
        A / np.max(np.abs(A)),
        rtol=1e-4,
        atol=1e-6,
        err_msg=f"Output array does not match input array. (Backend {backend})",
    )


def test_each_component_normalizes_to_its_own_power(backend) -> None:
    """Each component normalizes to its own power, ``power2`` unlike ``power``."""
    simu = make_solver(backend)
    simu.power2 = 4 * simu.power
    A = np.ones((2, N, N), dtype=PRECISION_COMPLEX)

    out = as_numpy(simu, simu._prepare_output_array(A, normalize=True)[0])
    integral = (
        (out.real * out.real + out.imag * out.imag) * simu.delta_X * simu.delta_Y
    ).sum(axis=simu._last_axes) * (c * epsilon_0 / 2)

    np.testing.assert_allclose(
        integral,
        [simu.power, simu.power2],
        rtol=1e-4,
        err_msg=f"each component must carry its own power (backend {backend})",
    )


@pytest.mark.skipif(not CNLSE.__CUPY_AVAILABLE__, reason="CuPy not available")
def test_retrieve_arrays_from_gpu() -> None:
    alpha = 20
    Isat = 10e4
    n2 = -1.6e-9
    n12 = -1e-10
    V = 1e-4 * np.random.random((N, N)).astype(np.float32)
    alpha = np.repeat(alpha, 2)
    alpha = alpha[..., np.newaxis, np.newaxis, np.newaxis]
    n2 = np.repeat(n2, 2)
    n2 = n2[..., np.newaxis, np.newaxis, np.newaxis]
    n12 = np.repeat(n2, 2)
    n12 = n12[..., np.newaxis, np.newaxis, np.newaxis]
    Isat = np.repeat(Isat, 2)
    Isat = Isat[..., np.newaxis, np.newaxis, np.newaxis]
    simu = make_solver("CUPY", alpha=alpha, n2=n2, n12=n12, V=V, Isat=Isat)
    simu.propagator = simu._build_propagator(np.complex64, DZ_TEST)
    simu._send_arrays_to_gpu()
    for name in ("propagator", "V"):
        assert isinstance(getattr(simu, name), cp.ndarray), f"{name} not on the GPU"
    # Batched parameters stay on the host: the kernels take one member's
    # scalars per launch.
    for name in ("alpha", "n2", "n12", "I_sat"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} left the host"
    simu._retrieve_arrays_from_gpu()
    for name in ("propagator", "V", "alpha", "n2", "n12", "I_sat"):
        assert isinstance(getattr(simu, name), np.ndarray), f"{name} not back on host"


def test_take_components(backend) -> None:
    simu = make_solver(backend)
    # create a larger array to test the fancy indexing
    A = np.ones((3, 2, N, N), dtype=PRECISION_COMPLEX)
    A1, A2 = simu._take_components(A)
    assert A1.shape[-2:] == (
        N,
        N,
    ), f"A1 has wrong last dimensions. (Backend {backend})"
    assert A2.shape[-2:] == (
        N,
        N,
    ), f"A2 has wrong last dimensions. (Backend {backend})"
    assert A1.shape == A2.shape, f"A1 and A2 have different shapes. (Backend {backend})"
    assert A1.shape[0] == 3, f"A1 has wrong first dimensions. (Backend {backend})"
    assert A2.shape[0] == 3, f"A2 has wrong first dimensions. (Backend {backend})"


def test_split_step(backend) -> None:
    """One linear step lands each component on its own Gaussian beam."""
    simu = make_solver(backend, symmetric=False, n2=0, n12=0, alpha=0)
    r_sq = simu.XX**2 + simu.YY**2
    z_rayleigh = simu.k * BEAM_WAIST**2 / 2
    E = np.stack([gaussian_beam(r_sq, BEAM_WAIST, simu.k, 0, 2)] * 2)
    A, A_sq = simu._prepare_output_array(E.astype(PRECISION_COMPLEX), normalize=False)
    simu.plans = simu._build_fft_plan(A)
    simu.propagator = simu._build_propagator(np.complex64, z_rayleigh)
    if simu._backend.is_device_backend:
        simu._send_arrays_to_gpu()
    A = simu.split_step(
        A, A_sq, simu.V, simu.propagator, simu.plans, z_rayleigh, splitting="strang"
    )
    np.testing.assert_allclose(
        as_numpy(simu, A),
        [
            gaussian_beam(r_sq, BEAM_WAIST, simu.k, z_rayleigh, 2),
            gaussian_beam(r_sq, BEAM_WAIST, simu.k2, z_rayleigh, 2),
        ],
        rtol=0,
        atol=BEAM_ATOL,
        err_msg=f"One step is not the Gaussian beams at zR. (Backend {backend})",
    )


# tests for convergence of the solver : the norm of the field should be
# conserved
def test_out_field(backend) -> None:
    E = np.ones((2, N, N), dtype=PRECISION_COMPLEX)
    simu = make_solver(backend, alpha=0)
    E = simu.out_field(
        E, L, verbose=False, plot=False, splitting="lie", delta_z=DZ_TEST
    )
    norm = np.sum(
        np.abs(E) ** 2 * simu.delta_X * simu.delta_Y * c * epsilon_0 / 2,
        axis=simu._last_axes,
    )
    assert np.allclose(norm, [simu.power, simu.power2], rtol=1e-4), (
        "Norm not conserved."
    )


def test_components_round_trip_when_taken_by_copy(monkeypatch) -> None:
    """Components taken by copy must be written back."""
    from NLSE.backends.backend import Backend

    simu = make_solver("CPU")
    monkeypatch.setattr(Backend, "is_device_backend", property(lambda self: True))

    for shape in ((2, N, N), (3, 2, N, N)):
        A = np.zeros(shape, dtype=PRECISION_COMPLEX)
        A1, A2 = simu._take_components(A)
        assert not np.shares_memory(A1, A), "expected copies on a device backend"

        A1[:] = 1.0
        A2[:] = 2.0
        simu._set_components(A, A1, A2)

        got1, got2 = simu._take_components(A)
        assert np.all(got1 == 1.0), f"component 1 was not written back for {shape}"
        assert np.all(got2 == 2.0), f"component 2 was not written back for {shape}"


def record_shape(seen, convert, array):
    """Log the shape of an array a backend converts, then convert it."""
    seen.append(np.shape(array))
    return convert(array)


def test_an_array_norm_target_reaches_the_backend(monkeypatch) -> None:
    """A per-component target must be moved to the device before it is used."""
    simu = make_solver("CPU")
    seen = []
    original = simu._backend.from_numpy
    # On the class: the backend is cached per name (see test_a_stepped_zero_coupling).
    monkeypatch.setattr(
        type(simu._backend),
        "from_numpy",
        lambda self, array: record_shape(seen, original, array),
    )
    simu._prepare_output_array(
        np.ones((2, N, N), dtype=PRECISION_COMPLEX), normalize=True
    )

    assert (2,) in seen, (
        f"the per-component target never went through the backend; "
        f"shapes converted were {seen}"
    )


def test_each_component_propagates_at_its_own_wavenumber(backend) -> None:
    """Both propagators must read the wavenumber of their own component."""
    simu = make_solver(backend)
    simu.k2 = 2 * np.pi / 795e-9
    assert simu.k2 != simu.k, "the components must differ for this to test anything"

    split = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
    assert np.allclose(
        split[1], np.exp(-1j * 0.5 * (simu.Kxx**2 + simu.Kyy**2) / simu.k2 * DZ_TEST)
    ), f"the split-step propagator ignores k2. (Backend {backend})"

    rk4 = as_numpy(simu, simu._dispersion_on_device(PRECISION_COMPLEX))
    assert np.allclose(rk4[1], -1j * 0.5 * (simu.Kxx**2 + simu.Kyy**2) / simu.k2), (
        f"the RK4 dispersion operator ignores k2. (Backend {backend})"
    )


@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
@pytest.mark.parametrize("assigned", [False, True], ids=["k2 unset", "k2 set"])
def test_a_new_wavelength_moves_k2_until_k2_is_set(backend, cls, assigned) -> None:
    """``wl`` moves both components' diffraction, only the first once k2 is set."""
    simu = make(cls, backend, n=UNIFORM_N)
    if assigned:
        simu.k2 = 2 * np.pi / WAVELENGTH2
    k2 = 2 * np.pi / (WAVELENGTH2 if assigned else SHORT_WAVELENGTH)
    simu.wl = SHORT_WAVELENGTH
    k_sq = simu._transverse_k_squared()
    split = as_numpy(simu, simu._build_propagator(PRECISION_COMPLEX, DZ_TEST))
    rk4 = as_numpy(simu, simu._dispersion_on_device(PRECISION_COMPLEX))
    for i, k in enumerate((2 * np.pi / SHORT_WAVELENGTH, k2)):
        assert np.allclose(split[i], np.exp(-1j * 0.5 * k_sq / k * DZ_TEST)), (
            f"{cls.__name__}, {backend}: component {i + 1}'s split-step "
            f"propagator is not at k = {k:.6e} rad/m"
        )
        assert np.allclose(rk4[i], -1j * 0.5 * k_sq / k), (
            f"{cls.__name__}, {backend}: component {i + 1}'s RK4 operator "
            f"is not at k = {k:.6e} rad/m"
        )


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_each_component_cross_phases_at_its_own_wavenumber(backend, method) -> None:
    """The index one component writes must phase the other at that other's k."""
    simu = make_solver(backend, n2=0.0, alpha=0.0, Isat=np.inf)
    simu.n22 = 0.0
    simu.alpha2 = 0.0
    simu.I_sat2 = np.inf
    simu.power2 = simu.power
    simu.k2 = 2 * np.pi / 390e-9
    assert simu.k2 != simu.k, "the components must differ for this to test anything"

    E = np.ones((2, N, N), dtype=PRECISION_COMPLEX)
    out = as_numpy(
        simu,
        simu.out_field(E, L, delta_z=DZ_TEST, method=method, verbose=False, plot=False),
    )

    # Losses are off and the terms left are pure phase, so the amplitudes are
    # the ones propagation started from and the intensity can be read off the
    # output rather than re-deriving what normalization did.
    intensity = 0.5 * c * epsilon_0 * np.abs(out) ** 2
    for i, k in ((0, simu.k), (1, simu.k2)):
        other = 1 - i
        expected = k * n12 * intensity[other].mean() * L
        assert np.allclose(np.angle(out[i]), expected, rtol=1e-3), (
            f"component {i + 1} cross-phases at the wrong wavenumber: got "
            f"{np.angle(out[i]).mean():.6e}, expected {expected:.6e} from "
            f"component {other + 1}. (Backend {backend}, {method})"
        )


def uniform_run(simu, method, normalize=True):
    """Propagate two uniform components over L and return them on the host.

    Args:
        simu (CNLSE): Solver, UNIFORM_N points a side.
        method (str): ``method`` for ``out_field``.
        normalize (bool): Whether to normalize each component to its power first.

    Returns:
        np.ndarray: The two components, shape (2, UNIFORM_N, UNIFORM_N).
    """
    E = np.ones((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    out = simu.out_field(
        E,
        L,
        delta_z=DZ_TEST,
        method=method,
        normalize=normalize,
        verbose=False,
        plot=False,
    )
    return as_numpy(simu, out)


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_each_component_self_phases_at_its_own_constants(backend, method) -> None:
    """Component i's self-phase is ``k_i n_ii I_i L / (1 + I1/I_sat + I2/I_sat2)``."""
    simu = make_solver(backend, n=UNIFORM_N, symmetric=False, n12=0.0, alpha=0.0)
    simu.alpha2 = 0.0
    simu.k2 = 2 * np.pi / SHORT_WAVELENGTH
    out = uniform_run(simu, method)

    intensity = 0.5 * c * epsilon_0 * np.abs(out[:, 0, 0]) ** 2
    sat = 1 / (1 + intensity[0] / simu.I_sat + intensity[1] / simu.I_sat2)
    for i, (k, n) in enumerate(((simu.k, simu.n2), (simu.k2, simu.n22))):
        expected = k * n * intensity[i] * L * sat
        assert np.angle(out[i, 0, 0]) == pytest.approx(expected, rel=COMPONENT_RTOL), (
            f"component {i + 1} self-phases by {np.angle(out[i, 0, 0]):.6e} "
            f"rad, not {expected:.6e}. (Backend {backend}, {method})"
        )


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_each_component_decays_at_its_own_rate(backend, method) -> None:
    """Each component's intensity falls as ``exp(-alpha_i L)``, linear medium."""
    simu = make_solver(
        backend,
        n=UNIFORM_N,
        symmetric=False,
        n2=0.0,
        n12=0.0,
        alpha=DECAY_ALPHA,
    )
    simu.n22 = 0.0
    out = uniform_run(simu, method, normalize=False)

    for i, alpha_i in enumerate((simu.alpha, simu.alpha2)):
        expected = np.exp(-alpha_i * L)
        got = np.abs(out[i, 0, 0]) ** 2
        assert got == pytest.approx(expected, rel=COMPONENT_RTOL), (
            f"component {i + 1} kept {got:.6f} of its intensity, not "
            f"{expected:.6f}. (Backend {backend}, {method})"
        )


@pytest.mark.parametrize("omega, rotates", [(0.0, False), (RABI_RATE, True)])
def test_a_stepped_zero_coupling_takes_no_rabi_rotation(
    backend, monkeypatch, omega, rotates
):
    """A scalar zero ``omega`` skips the Strang rotations, fused or not.

    The backend's own steps, its whole-segment hook declined: a native
    segment turns inside its nonlinear pass, which no kernel spy sees.
    """
    simu = make(CNLSE, backend, n=UNIFORM_N, omega=omega)
    # On the class: the backend is cached per name, and an instance patch of an
    # inherited method is left behind by monkeypatch, shadowing the class.
    monkeypatch.setattr(type(simu._backend), "run_segment", lambda self, segment: None)
    kernels = simu._backend.kernels
    rabi = Mock(wraps=kernels.rabi_coupling)
    monkeypatch.setattr(kernels, "rabi_coupling", rabi)
    fused = Mock(wraps=getattr(kernels, "split_step_coupled_fused", None))
    if simu._backend.has_fused_coupled_split_step:
        monkeypatch.setattr(kernels, "split_step_coupled_fused", fused)
    field = np.ones((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    simu.out_field(
        field,
        RABI_STEPS * DZ_TEST,
        delta_z=DZ_TEST,
        splitting="strang",
        verbose=False,
        plot=False,
    )
    fused_rotations = [
        call for call in fused.call_args_list if call.kwargs["omega"] is not None
    ]
    turned = rabi.call_count > 0 or len(fused_rotations) > 0
    assert turned == rotates, (
        f"{backend}: omega = {omega} took {rabi.call_count} Rabi rotations and "
        f"{len(fused_rotations)} fused steps with one"
    )


# Batch of the coupled-batch tests: three members, each with its own Isat.
BATCH_COUNT = 3
ISAT_VALUES = np.array([1e4, 2e4, 3e4])  # W/m^2, around the field's intensity
# One omega per member, in rad/m (CNLSE's unit, cnlse.py "units" table): distinct, small.
BATCH_OMEGA_VALUES = np.array([1.0, 2.0, 3.0])
# Float32 runs of one graph, batched and alone: as test_broadcasting's tolerance.
BATCH_RTOL = 1e-4
BATCH_ATOL_FRACTION = 1e-5
# Field amplitude of the batched Isat test. At 1e2 the members agree to 5e-6;
# at 1e4 they split by 2-5%, which the test's separation guard needs.
BATCH_AMPLITUDE = 1e4
# Steps of the batched Isat test: enough for the saturation to act on the field.
BATCH_STEPS = 4
# Random-field batch: n2 per member (m^2/W) and the potential's scale.
RANDOM_N2_VALUES = np.array([-1e-9, -3e-9, -5e-9])
RANDOM_V_SCALE = 1e-3
# A pair stiff in different terms: member 0 has the large potential and the
# small n2 (m^2/W), member 1 the reverse; member 0's limit is the smaller.
STIFF_N2_VALUES = np.array([-1e-12, -5e-9])
STIFF_V_SCALES = np.array([1e-3, 1e-7])
# Step between the pair's limit when each term counted at its batch maximum,
# 1.36e-4 at a09e74b, and member 0's own, 2.04e-4 (both m, measured).
STIFF_DZ = 1.8e-4
# Members' limits match the batch's to the field's precision: a scalar
# parameter is rounded to it, an array of one per member is not.
LIMIT_RTOL = float(np.finfo(PRECISION_COMPLEX).eps)


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_a_bare_batched_omega_is_refused_on_every_path(backend, method):
    """A ``(count,)`` omega lines up with the grid axis, so it is refused.

    Both steppers raise the same ValueError, before any step runs.
    """
    simu = make_solver(backend, n=UNIFORM_N, omega=BATCH_OMEGA_VALUES)
    field = np.ones((BATCH_COUNT, 2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    with pytest.raises(ValueError, match="does not broadcast"):
        simu.out_field(
            field,
            DZ_TEST,
            delta_z=DZ_TEST,
            method=method,
            verbose=False,
            plot=False,
        )


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_a_batch_the_field_does_not_have_is_refused(backend, method):
    """An n2 per member of three, against one pair, would grow the field.

    The coupled kernels' single launch failed deep in its casts instead.
    """
    n2 = RANDOM_N2_VALUES.reshape(-1, 1, 1, 1)
    simu = make_solver(backend, n=UNIFORM_N, n2=n2)
    field = np.ones((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX)
    with pytest.raises(ValueError, match=r"n2 of shape .* does not broadcast"):
        simu.out_field(
            field,
            DZ_TEST,
            delta_z=DZ_TEST,
            method=method,
            verbose=False,
            plot=False,
        )


@pytest.mark.parametrize("method", ["split_step", "RK4"])
def test_a_batched_isat_reaches_every_member(backend, method):
    """An Isat of shape ``(count, 1, 1, 1)`` saturates each member its own way.

    Each member of the batch matches its own run, with its Isat as a scalar.
    """
    field = (
        np.ones((2, UNIFORM_N, UNIFORM_N), dtype=PRECISION_COMPLEX) * BATCH_AMPLITUDE
    )
    batch_field = np.broadcast_to(field, (BATCH_COUNT, 2, UNIFORM_N, UNIFORM_N))
    batched = make_solver(backend, n=UNIFORM_N, Isat=ISAT_VALUES.reshape(-1, 1, 1, 1))
    got = as_numpy(
        batched,
        batched.out_field(
            batch_field.copy(),
            BATCH_STEPS * DZ_TEST,
            delta_z=DZ_TEST,
            method=method,
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )
    for index in range(BATCH_COUNT):
        alone = make_solver(backend, n=UNIFORM_N, Isat=float(ISAT_VALUES[index]))
        expected = as_numpy(
            alone,
            alone.out_field(
                field.copy(),
                BATCH_STEPS * DZ_TEST,
                delta_z=DZ_TEST,
                method=method,
                verbose=False,
                plot=False,
                normalize=False,
            ),
        )
        np.testing.assert_allclose(
            got[index],
            expected,
            rtol=BATCH_RTOL,
            atol=BATCH_ATOL_FRACTION * float(np.max(np.abs(expected))),
            err_msg=f"{backend}/{method}: member {index} not run with its Isat",
        )
    assert not np.allclose(got[0], got[-1], rtol=BATCH_RTOL), (
        f"{backend}/{method}: the Isat values did not separate the members"
    )


def random_batch(backend, n2_values=RANDOM_N2_VALUES, v_scales=RANDOM_V_SCALE):
    """Return a batch with n2 and a random potential per member, and its field.

    Random fields fill every mode, which smooth ones leave empty: a member
    stepped differently from its run alone shows there first.

    Args:
        backend (str): Backend name.
        n2_values (np.ndarray): One n2 per member, in m^2/W.
        v_scales (float or np.ndarray): The potential's scale, shared or per member.
    """
    rng = np.random.default_rng(0)
    grid = (UNIFORM_N, UNIFORM_N)
    count = len(n2_values)
    field = BATCH_AMPLITUDE * (
        rng.standard_normal((count, 2, *grid))
        + 1j * rng.standard_normal((count, 2, *grid))
    )
    V = np.reshape(v_scales, (-1, 1, 1)) * rng.standard_normal((count, *grid))
    batched = make_solver(backend, n=UNIFORM_N, n2=n2_values.reshape(-1, 1, 1, 1), V=V)
    members = [
        make_solver(backend, n=UNIFORM_N, n2=float(n2), V=V[index])
        for index, n2 in enumerate(n2_values)
    ]
    return batched, members, field.astype(PRECISION_COMPLEX)


def rk4_limits(batched, members, field):
    """Return the batch's RK4 limit and each member's, with the constants of a run.

    A run scales V and lays the constants out before it takes the limit.
    """
    for simu in (batched, *members):
        simu._precompute_step_constants(simu.V, PRECISION_COMPLEX)
    limits = [alone._rk4_max_dz(field[i]) for i, alone in enumerate(members)]
    return batched._rk4_max_dz(field), limits


def rk4_run(simu, field, dz=DZ_TEST):
    """Return ``BATCH_STEPS`` RK4 steps of dz from field, on the host."""
    return as_numpy(
        simu,
        simu.out_field(
            field.copy(),
            BATCH_STEPS * dz,
            delta_z=dz,
            method="RK4",
            verbose=False,
            plot=False,
            normalize=False,
        ),
    )


def test_a_batched_rk4_run_matches_its_members_on_a_random_field(backend):
    """Each member of a batch with its own n2 and V matches its run alone.

    The step is under every member's stability limit, so neither run caps it.
    """
    batched, members, field = random_batch(backend)
    got = rk4_run(batched, field)
    for index, alone in enumerate(members):
        expected = rk4_run(alone, field[index])
        error = np.linalg.norm(got[index] - expected) / np.linalg.norm(expected)
        assert error < BATCH_RTOL, f"{backend}: member {index} off by {error:.1e}"


@pytest.mark.parametrize(
    "n2_values, v_scales",
    [(RANDOM_N2_VALUES, RANDOM_V_SCALE), (STIFF_N2_VALUES, STIFF_V_SCALES)],
    ids=["random", "stiff-pair"],
)
def test_a_batch_steps_at_its_stiffest_members_rk4_limit(backend, n2_values, v_scales):
    """The step is shared, and the batch's limit is its stiffest member's own."""
    batched, members, field = random_batch(backend, n2_values, v_scales)
    limit, limits = rk4_limits(batched, members, field)
    assert limit == pytest.approx(min(limits), rel=LIMIT_RTOL), (
        f"{backend}: batch limit {limit:.4e}, members' {limits}"
    )
    assert min(limits) < max(limits), "the members' limits did not differ"


def test_a_pair_stiff_in_different_terms_steps_as_its_members(backend):
    """A batch steps at its stiffest member's limit, not under it.

    Summing each term's maximum over the batch put the pair's limit at
    1.36e-4 m, under member 0's 2.04e-4: a step between them was cut for the
    batch and not for the member alone, which then differed by 9%.
    """
    batched, members, field = random_batch(backend, STIFF_N2_VALUES, STIFF_V_SCALES)
    limit, _ = rk4_limits(batched, members, field)
    assert STIFF_DZ < limit, f"{backend}: the step {STIFF_DZ} is past {limit:.4e}"
    got = rk4_run(batched, field, STIFF_DZ)
    for index, alone in enumerate(members):
        expected = rk4_run(alone, field[index], STIFF_DZ)
        error = np.linalg.norm(got[index] - expected) / np.linalg.norm(expected)
        assert error < BATCH_RTOL, f"{backend}: member {index} off by {error:.1e}"
