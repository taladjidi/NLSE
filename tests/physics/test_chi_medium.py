"""A chi(I) medium against its closed forms, in physical variables (NLSE.chi).

The runs go through every backend, each with its own chi(I) kernel.
"""

import dataclasses
import math

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import CNLSE, NLSE, ChiTable, Method, NLSE_1d, NLSE_3d, Splitting
from NLSE.backends import get_backend
from NLSE.solvers.nlse import CHI_PEAK_RTOL
from scipy.constants import c, epsilon_0
from scipy.special import lambertw

WAVELENGTH = 780e-9  # m
K = 2 * np.pi / WAVELENGTH  # 1/m
PLANE_N = 32  # a plane wave has no transverse structure to resolve
WINDOW = 4e-3  # m
DISTANCE = 5e-3  # m
STEP = 1e-4  # m
# A table from 1e-3 to 1e8 W/m^2: every intensity below is inside it.
TABLE_DECADES = (-3, 8)
TABLE_POINTS_PER_DECADE = 1024
I0 = 1e4  # W/m^2, a plane wave's entrance intensity
# The constant table: 0.5 e-folds of intensity and 1 rad over DISTANCE.
CONSTANT_ABSORPTION = 0.5
CONSTANT_PHASE = 1.0  # rad
# Saturable absorber and Kerr medium: alpha in 1/m, Isat in W/m^2.
ALPHA = 100.0
ISAT = 2e4
N2 = -1e-10  # m^2/W: k |n2| I0 DISTANCE is 4 rad
# A saturable-absorber table whose first node is above the field: the run reads
# the line in I below it alone. W/m^2.
BELOW_I_MIN = 1e2
BELOW_I0 = 50.0
# Its line is the absorber's chord from 0 to BELOW_I_MIN, off the curve by up
# to alpha (BELOW_I_MIN / ISAT)^2 / 4: 3.1e-6 of I over alpha DISTANCE = 0.5.
CHORD_RTOL = 1e-5
# A uniform complex V a callback switches on halfway (dimensionless, as chi).
SWITCHED_V = 2e-4 + 1e-5j
SWITCH_Z = DISTANCE / 2  # m
# Relative tolerances over measured worst cases (M3 Max; CPU, OpenCL, MLX), in
# complex64 then complex128: constant chi 1.2e-5 (float32 exp, sin, cos over 50
# steps), 1.2e-15; Lambert W 3.8e-6, 2.3e-8 (linear between nodes); Kerr table
# vs Kerr kernel 1.1e-5 (MLX, outside its native step), 9.2e-9; switch 7.7e-7.
CONSTANT_RTOL = {np.complex64: 3e-5, np.complex128: 1e-12}
LAMBERT_RTOL = {np.complex64: 1e-5, np.complex128: 1e-7}
KERR_RTOL = {np.complex64: 3e-5, np.complex128: 1e-7}
SWITCH_RTOL = {np.complex64: 3e-6, np.complex128: 1e-9}
# rad, the phase chi's change over one step may put on a pixel: the default
# step's phase per step, 0.1 rad, the same accuracy target (step_size.py:63-67).
CHI_PHASE_PER_STEP = 0.1

# Lie splitting is all a plane wave needs: it has no linear step to split.
pytestmark = pytest.mark.filterwarnings("ignore:splitting=Splitting.LIE")


def intensities():
    """Return the table's log-spaced intensities in W/m^2."""
    low, high = TABLE_DECADES
    return np.logspace(low, high, (high - low) * TABLE_POINTS_PER_DECADE + 1)


def table(chi_of_intensity, chi_zero):
    """Return a ChiTable of ``chi_of_intensity`` at the module's nodes."""
    grid = intensities()
    return ChiTable.from_arrays(
        grid,
        chi_of_intensity(grid),
        chi_zero,
        wavelength=WAVELENGTH,
        points_per_decade=TABLE_POINTS_PER_DECADE,
    )


def saturable_absorber(intensity):
    """Return chi of a saturable absorber: ``i alpha / k / (1 + I / Isat)``."""
    return 1j * ALPHA / K / (1 + intensity / ISAT)


def lambert_w_intensity(entrance, alpha, distance):
    """Return a plane wave's intensity after distance in a saturable absorber, W/m^2.

    ``dI/dz = -alpha I / (1 + I / ISAT)`` integrates to
    ``ln(I/I0) + (I - I0)/ISAT = -alpha z``, whose solution is Lambert W's.

    Args:
        entrance: Intensity I0 at z = 0, W/m^2.
        alpha: Unsaturated absorption, 1/m; negative for a gain, or a backward run.
        distance: z, m.

    Returns:
        The intensity at z, W/m^2, broadcast over the arguments.
    """
    s = entrance / ISAT
    return ISAT * np.real(lambertw(s * np.exp(s - alpha * distance)))


def kerr(intensity):
    """Return chi of the solver's saturable Kerr medium (NLSE._step_constants)."""
    return (2 * N2 * intensity + 1j * ALPHA / K) / (1 + intensity / ISAT)


def chi_solver(cls=NLSE, **kwargs):
    """Return a lossless, linear plane-wave solver, on the CPU by default."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": DISTANCE,
        "NX": PLANE_N,
        "wvl": WAVELENGTH,
        "backend": "CPU",
    }
    if cls is not NLSE_1d:
        base["NY"] = PLANE_N
    return cls(**{**base, **kwargs})


def width_or_skip(backend, dtype):
    """Skip a complex128 run on a backend without double precision."""
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision")
    else:
        pass  # the backend runs the field at this width


def plane_wave(simu, intensity, dtype):
    """Return a plane wave of ``intensity`` W/m^2, or one per entry of an array."""
    amplitude = np.sqrt(2 * np.asarray(intensity) / (c * epsilon_0))
    grid = simu.XX.shape if len(simu._last_axes) == 2 else simu.X.shape
    shape = (*np.shape(amplitude), *grid)
    return (
        np.reshape(amplitude, (*np.shape(amplitude), *(1,) * len(grid)))
        * np.ones(shape)
    ).astype(dtype)


def run(simu, field, distance=DISTANCE, delta_z=STEP, **kwargs):
    """Propagate unnormalized, quietly; return the field and its intensity.

    By STEP, or by the solver's automatic step for ``delta_z=None``.
    """
    out = simu.out_field(
        field, distance, delta_z=delta_z, verbose=False, normalize=False, **kwargs
    )
    out = as_numpy(simu, out)
    return out, c * epsilon_0 / 2 * np.abs(out) ** 2


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("cls", [NLSE, NLSE_1d])
def test_a_constant_chi_is_beer_lambert_and_a_linear_phase(backend, cls, dtype):
    """``I = I0 exp(-k Im chi z)``, ``phi = k/2 (Re chi - Re chi(0)) z``."""
    width_or_skip(backend, dtype)
    im = CONSTANT_ABSORPTION / (K * DISTANCE)
    re_zero = 1e-3
    re = re_zero + 2 * CONSTANT_PHASE / (K * DISTANCE)
    chi = table(lambda grid: np.full(grid.shape, re + 1j * im), re_zero + 1j * im)
    simu = chi_solver(cls, backend=backend)
    simu.chi = chi
    out, intensity = run(simu, plane_wave(simu, I0, dtype))
    got_i = float(intensity.flat[0])
    got_phase = float(np.angle(out.flat[0]))
    assert got_i == pytest.approx(
        I0 * np.exp(-CONSTANT_ABSORPTION), rel=CONSTANT_RTOL[dtype]
    )
    assert got_phase == pytest.approx(CONSTANT_PHASE, rel=CONSTANT_RTOL[dtype])
    assert simu.chi_max_intensity == pytest.approx(I0, rel=CHI_PEAK_RTOL)


@pytest.mark.parametrize("delta_z", [STEP, None])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_saturable_absorber_follows_the_lambert_w_transmission(
    backend, dtype, delta_z
):
    """``ln(I/I0) + (I - I0)/Isat = -alpha z``, one batch member per I0.

    At STEP and at the automatic step, which chi's change bounds
    (``_chi_max_dz``), not its absorption.
    """
    width_or_skip(backend, dtype)
    entrance = np.array([1e2, 1e4, 1e5])  # W/m^2: unsaturated to saturated
    simu = chi_solver(backend=backend)
    simu.chi = table(saturable_absorber, 1j * ALPHA / K)
    _, intensity = run(simu, plane_wave(simu, entrance, dtype), delta_z=delta_z)
    got = intensity[:, 0, 0]
    expected = lambert_w_intensity(entrance, ALPHA, DISTANCE)
    np.testing.assert_allclose(got, expected, rtol=LAMBERT_RTOL[dtype])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_an_n2_saturable_table_matches_the_kerr_kernel(backend, dtype):
    """The table (2 n2 I + i alpha/k) / (1 + I/Isat) is NLSE(n2, alpha, Isat), on a beam."""
    width_or_skip(backend, dtype)
    kerr_solver = NLSE(
        alpha=ALPHA,
        power=1,
        window=WINDOW,
        n2=N2,
        V=None,
        L=DISTANCE,
        NX=64,
        NY=64,
        Isat=ISAT,
        wvl=WAVELENGTH,
        backend=backend,
    )
    r_sq = kerr_solver.XX**2 + kerr_solver.YY**2
    beam = np.sqrt(2 * I0 / (c * epsilon_0)) * np.exp(-r_sq / (WINDOW / 6) ** 2)
    beam = beam.astype(dtype)
    want, _ = run(kerr_solver, beam.copy())
    simu = chi_solver(NX=64, NY=64, backend=backend)
    simu.chi = table(kerr, 1j * ALPHA / K)
    got, _ = run(simu, beam.copy())
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert error < KERR_RTOL[dtype]


def stacked(tables):
    """Return one ChiTable batching ``tables``, which share their nodes."""
    return ChiTable(
        ln_intensity_min=tables[0].ln_intensity_min,
        ln_step=tables[0].ln_step,
        chi=np.stack([t.chi for t in tables]),
        chi_zero=np.stack([t.chi_zero for t in tables]),
        wavelength=WAVELENGTH,
    )


def test_a_table_per_member_steps_each_member_by_its_own(backend):
    """A (2, points) table on a (2, N, N) field is each table on its own field."""
    width_or_skip(backend, np.complex64)
    tables = [table(saturable_absorber, 1j * ALPHA / K), table(kerr, 1j * ALPHA / K)]
    batched = stacked(tables)
    simu = chi_solver(backend=backend)
    field = plane_wave(simu, np.array([I0, I0]), np.complex64)
    simu.chi = batched
    together, _ = run(simu, field.copy())
    for member, one in enumerate(tables):
        simu.chi = one
        alone, _ = run(simu, field[member].copy())
        np.testing.assert_allclose(together[member], alone, rtol=1e-14)


def turn_on(simu, A, z, i):
    """Callback: set the medium to SWITCHED_V at SWITCH_Z."""
    if abs(z - SWITCH_Z) < STEP / 2:
        simu.set_medium(np.full(simu.XX.shape, SWITCHED_V))


def record_rates(simu, A, z, i, rates):
    """Callback: append the split-step rates, chi limit and peak intensity of A."""
    peak = c * epsilon_0 / 2 * float(np.max(np.abs(as_numpy(simu, A)) ** 2))
    rates.append((simu._real_space_rates(A), simu._chi_max_dz(), peak))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_below_the_first_node_the_line_in_i_is_a_logistic_decay(backend, dtype):
    """Below I_min, Im chi = a - b I: the logistic, and Lambert W to the chord.

    ``dI/dz = -k (a - b I) I`` gives ``I = a I0 / (b I0 + (a - b I0) e^(k a z))``.
    """
    width_or_skip(backend, dtype)
    grid = np.logspace(np.log10(BELOW_I_MIN), 8, 6 * TABLE_POINTS_PER_DECADE + 1)
    simu = chi_solver(backend=backend)
    simu.chi = ChiTable.from_arrays(
        grid,
        saturable_absorber(grid),
        1j * ALPHA / K,
        wavelength=WAVELENGTH,
        points_per_decade=TABLE_POINTS_PER_DECADE,
    )
    _, intensity = run(simu, plane_wave(simu, BELOW_I0, dtype))
    got = float(intensity.flat[0])
    a = ALPHA / K
    b = (a - saturable_absorber(BELOW_I_MIN).imag) / BELOW_I_MIN
    logistic = (
        a * BELOW_I0 / (b * BELOW_I0 + (a - b * BELOW_I0) * np.exp(K * a * DISTANCE))
    )
    assert got == pytest.approx(logistic, rel=LAMBERT_RTOL[dtype])
    lambert = lambert_w_intensity(BELOW_I0, ALPHA, DISTANCE)
    assert got == pytest.approx(lambert, rel=CHORD_RTOL)


def test_a_batched_table_broadcasts_an_unbatched_field(backend):
    """A (2, points) table on an (N, N) field: two members, each its table's."""
    width_or_skip(backend, np.complex64)
    tables = [table(saturable_absorber, 1j * ALPHA / K), table(kerr, 1j * ALPHA / K)]
    simu = chi_solver(backend=backend)
    field = plane_wave(simu, I0, np.complex64)
    simu.chi = stacked(tables)
    together, _ = run(simu, field.copy())
    assert together.shape == (2, *field.shape)
    for member, one in enumerate(tables):
        simu.chi = one
        alone, _ = run(simu, field.copy())
        np.testing.assert_allclose(together[member], alone, rtol=1e-14)


def test_a_one_member_table_steps_a_whole_batch(backend):
    """A (1, points) table on a (2, N, N) field is the unbatched table."""
    width_or_skip(backend, np.complex64)
    one = table(saturable_absorber, 1j * ALPHA / K)
    simu = chi_solver(backend=backend)
    field = plane_wave(simu, np.array([1e2, 1e4]), np.complex64)
    simu.chi = one
    want, _ = run(simu, field.copy())
    simu.chi = stacked([one])
    got, _ = run(simu, field.copy())
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_table_with_a_length_one_axis_adds_it_to_the_field(backend):
    """A (1, 2, points) table on a (2, N, N) field is the (2, points) table."""
    width_or_skip(backend, np.complex64)
    tables = [table(saturable_absorber, 1j * ALPHA / K), table(kerr, 1j * ALPHA / K)]
    batched = stacked(tables)
    simu = chi_solver(backend=backend)
    field = plane_wave(simu, np.array([I0, I0]), np.complex64)
    simu.chi = batched
    want, _ = run(simu, field.copy())
    simu.chi = dataclasses.replace(
        batched, chi=batched.chi[None], chi_zero=batched.chi_zero[None]
    )
    got, _ = run(simu, field.copy())
    assert got.shape == (1, *want.shape)
    np.testing.assert_array_equal(got[0], want)


def test_the_chi_arguments_follow_the_batch_of_the_field_they_step(backend):
    """In a run, a field of another batch gets the table broadcast to its own."""
    width_or_skip(backend, np.complex64)
    tables = [table(saturable_absorber, 1j * ALPHA / K), table(kerr, 1j * ALPHA / K)]
    simu = chi_solver(backend=backend)
    simu.chi = stacked(tables)
    simu._chi_peak = simu._new_chi_peak()  # as a run sets it
    points = simu.chi.chi.shape[-1]
    for batch in [(2,), (3, 2), (2,)]:
        field = plane_wave(simu, np.full(batch, I0), np.complex64)
        on_device = simu._backend.from_numpy(field)
        table_rows = simu._chi_arguments(on_device)[0]
        assert table_rows.size == math.prod(batch) * points, batch


def test_a_continuation_reads_the_loss_set_medium_added(backend):
    """A run, set_medium(complex V), a run: the second does not merge its halves.

    No user code runs inside a run without callbacks, so set_medium can only
    change V between runs, and each run decides afresh (_merges_strang_halves,
    _has_loss). The continuation equals a solver built with that V.
    """
    width_or_skip(backend, np.complex128)
    beam_solver = {"n2": N2, "NX": 64, "NY": 64, "backend": backend}
    simu = chi_solver(**beam_solver, V=np.zeros((64, 64)))
    r_sq = simu.XX**2 + simu.YY**2
    amplitude = np.sqrt(2 * I0 / (c * epsilon_0))
    beam = (amplitude * np.exp(-r_sq / (WINDOW / 6) ** 2)).astype(np.complex128)
    lossy = np.full((64, 64), SWITCHED_V)
    middle, _ = run(simu, beam, splitting=Splitting.STRANG, delta_z=None)
    simu.set_medium(lossy)
    got, _ = run(simu, middle.copy(), splitting=Splitting.STRANG, delta_z=None)
    fresh = chi_solver(**beam_solver, V=lossy)
    want, _ = run(fresh, middle.copy(), splitting=Splitting.STRANG, delta_z=None)
    # Merging its halves anyway moves the field by 8.3e-5 of its peak (measured).
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_callback_sets_the_medium_the_next_steps_apply(backend, dtype):
    """set_medium mid-run: a uniform complex V acts over the distance left."""
    width_or_skip(backend, dtype)
    simu = chi_solver(backend=backend)
    out, _ = run(simu, plane_wave(simu, I0, dtype), callback=turn_on)
    expected = np.sqrt(2 * I0 / (c * epsilon_0)) * np.exp(
        1j * K / 2 * SWITCHED_V * (DISTANCE - SWITCH_Z)
    )
    np.testing.assert_allclose(out[0, 0], expected, rtol=SWITCH_RTOL[dtype])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_callback_sets_the_medium_beside_a_chi_table(backend, dtype):
    """set_medium mid-run on a chi table: the stepper reopens on the new V.

    A constant chi and V switched on at SWITCH_Z: the amplitude is
    ``A0 exp(i k/2 (chi - Re chi(0)) z + i k/2 V (z - SWITCH_Z))``.
    """
    width_or_skip(backend, dtype)
    im = CONSTANT_ABSORPTION / (K * DISTANCE)
    re = 2 * CONSTANT_PHASE / (K * DISTANCE)
    simu = chi_solver(backend=backend)
    simu.chi = table(lambda grid: np.full(grid.shape, re + 1j * im), 1j * im)
    out, _ = run(simu, plane_wave(simu, I0, dtype), callback=turn_on)
    expected = np.sqrt(2 * I0 / (c * epsilon_0)) * np.exp(
        1j * K / 2 * ((re + 1j * im) * DISTANCE + SWITCHED_V * (DISTANCE - SWITCH_Z))
    )
    np.testing.assert_allclose(out[0, 0], expected, rtol=CONSTANT_RTOL[dtype])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_table_batch_broadcasts_against_the_field_batch(backend, dtype):
    """A (3, 1) table on a (3, 2) field: Lambert W for each row's alpha.

    Each row is a saturable absorber of its own alpha, each column an entrance
    intensity; a (3,) table on a (2,) field is refused before the run.
    """
    width_or_skip(backend, dtype)
    alphas = ALPHA * np.array([0.5, 1.0, 2.0])  # 1/m
    entrance = np.array([1e2, 1e4])  # W/m^2
    grid = intensities()
    rows = [
        ChiTable.from_arrays(
            grid,
            1j * alpha / K / (1 + grid / ISAT),
            1j * alpha / K,
            wavelength=WAVELENGTH,
            points_per_decade=TABLE_POINTS_PER_DECADE,
        )
        for alpha in alphas
    ]
    batched = stacked(rows)
    simu = chi_solver(backend=backend)
    simu.chi = dataclasses.replace(
        batched, chi=batched.chi[:, None], chi_zero=batched.chi_zero[:, None]
    )
    field = plane_wave(simu, np.broadcast_to(entrance, (3, 2)), dtype)
    _, intensity = run(simu, field)
    expected = lambert_w_intensity(entrance, alphas[:, None], DISTANCE)
    np.testing.assert_allclose(intensity[..., 0, 0], expected, rtol=LAMBERT_RTOL[dtype])
    reached = simu.chi_max_intensity
    simu.chi = batched
    with pytest.raises(ValueError, match="does not broadcast"):
        run(simu, field[:2, 0])
    assert simu.chi_max_intensity == reached  # the refused run did not start


def test_a_run_past_the_table_warns_and_reports_its_peak(backend):
    """The table is held past its last node; the run says how far past it went."""
    width_or_skip(backend, np.complex64)
    simu = chi_solver(backend=backend)
    simu.chi = table(saturable_absorber, 1j * ALPHA / K)
    with pytest.warns(UserWarning, match="last node"):
        run(simu, plane_wave(simu, 1e9, np.complex64), distance=STEP)
    # The kernels keep the peak in a float32 (NLSE.kernels.chi.PEAK_DTYPE).
    assert simu.chi_max_intensity == pytest.approx(1e9, rel=CHI_PEAK_RTOL)


def test_a_chi_run_refuses_what_it_cannot_take():
    """RK4, a Kerr medium besides the table, another wavelength, a coupled solver."""
    chi = table(saturable_absorber, 1j * ALPHA / K)
    field = plane_wave(chi_solver(), I0, np.complex64)
    for kwargs, error in (
        ({"n2": N2}, ValueError),
        ({"wvl": 2 * WAVELENGTH}, ValueError),
    ):
        simu = chi_solver(**kwargs)
        simu.chi = chi
        with pytest.raises(error):
            run(simu, field.copy())
    simu = chi_solver()
    simu.chi = chi
    with pytest.raises(NotImplementedError):
        run(simu, field.copy(), method=Method.RK4)
    volume = NLSE_3d(
        alpha=0,
        energy=1,
        window=[WINDOW, WINDOW, 1e-9],
        n2=0,
        D0=0,
        vg=0,
        V=None,
        L=DISTANCE,
        NX=8,
        NY=8,
        NZ=8,
        wvl=WAVELENGTH,
        backend="CPU",
    )
    volume.chi = chi
    with pytest.raises(ValueError, match="continuous-wave"):
        volume.out_field(np.ones((8, 8, 8), np.complex64), DISTANCE, verbose=False)
    coupled = CNLSE(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=0,
        n12=0,
        V=None,
        L=DISTANCE,
        NX=PLANE_N,
        NY=PLANE_N,
        wvl=WAVELENGTH,
        backend="CPU",
    )
    coupled.chi = chi
    with pytest.raises(NotImplementedError):
        coupled.out_field(
            np.stack([field, field]), DISTANCE, delta_z=STEP, verbose=False
        )


def test_the_table_subtracts_re_chi_zero_and_keeps_shared_nodes():
    """Resampling 1024 to 512 per decade keeps every other node exactly."""
    grid = np.logspace(0, 2, 2 * 1024 + 1)
    chi = (1 + 1j) / (1 + grid) + 0.5
    fine = ChiTable.from_arrays(grid, chi, 1.5 + 1j, points_per_decade=1024)
    coarse = ChiTable.from_arrays(grid, chi, 1.5 + 1j, points_per_decade=512)
    np.testing.assert_allclose(fine.chi, chi - 1.5, rtol=0, atol=1e-15)
    np.testing.assert_allclose(coarse.chi, fine.chi[::2], rtol=0, atol=1e-15)
    assert coarse.chi_zero == 1j
    np.testing.assert_allclose(coarse.susceptibility(grid), chi - 1.5, rtol=1e-6)


@pytest.mark.parametrize("points_per_decade", [8, 16, 32])
def test_the_resampling_puts_no_gain_where_the_model_has_none(points_per_decade):
    """Im chi falling to 0 at 1e3 W/m^2 and staying there, resampled to 64.

    A cubic spline overshoots that kink below zero (-2.2e-5 to -5.6e-6 of the
    1e-3 peak, measured); PCHIP holds Im chi >= 0, and the check runs again.
    """
    grid = np.logspace(0, 6, 6 * points_per_decade + 1)
    absorption = 1e-3 * np.maximum(0.0, 1 - grid / 1e3)
    read = ChiTable.from_arrays(grid, 1j * absorption, 1e-3j, points_per_decade=64)
    assert np.min(read.chi.imag) >= 0


@pytest.mark.parametrize(
    "intensity, chi, chi_zero",
    [
        (np.linspace(1, 10, 11), np.ones(11), 1),  # not log-spaced
        (np.logspace(0, 1, 11), np.ones(11) - 1e-9j, 1),  # gain
        (np.logspace(0, 1, 11), np.ones(10), 1),  # shapes disagree
        (np.logspace(0, 1, 11), np.full(11, np.nan), 1),  # not finite
    ],
)
def test_the_table_refuses_what_it_cannot_read(intensity, chi, chi_zero):
    """A table the kernels would misread is refused when it is built."""
    with pytest.raises(ValueError):
        ChiTable.from_arrays(intensity, chi, chi_zero)


def test_the_table_reads_from_a_model_file(tmp_path):
    """from_npz takes the arrays and the wavelength a model wrote."""
    path = tmp_path / "chi.npz"
    grid = intensities()
    np.savez(
        path,
        intensity=grid,
        chi=saturable_absorber(grid),
        chi_zero=1j * ALPHA / K,
        wavelength=WAVELENGTH,
    )
    read = ChiTable.from_npz(path, points_per_decade=TABLE_POINTS_PER_DECADE)
    assert read.wavelength == WAVELENGTH
    np.testing.assert_allclose(read.chi, saturable_absorber(grid), rtol=1e-12)


def test_the_table_reports_its_fastest_phase_and_absorption():
    """largest_phase is the running max of |Re chi| up to the peak, in closed form."""
    grid = intensities()
    # Re chi rises to its maximum 1/e at I = ISAT, then falls.
    hump = table(
        lambda i: i / ISAT * np.exp(-i / ISAT) + 1j * ALPHA / K, 1j * ALPHA / K
    )
    peaks = np.array([0.0, ISAT / 2, ISAT, 10 * ISAT, 10 * grid[-1]])
    expected = np.array([0.0, 0.5 * np.exp(-0.5), np.exp(-1), np.exp(-1), np.exp(-1)])
    np.testing.assert_allclose(hump.largest_phase(peaks), expected, rtol=1e-6)
    assert hump.largest_absorption == pytest.approx(ALPHA / K, rel=1e-12)


def test_the_step_limits_read_the_table_at_the_field_peak(backend):
    """Interaction k/2 max|Re chi| up to the peak; chi limit from its slope."""
    width_or_skip(backend, np.complex64)
    simu = chi_solver(backend=backend)
    simu.chi = table(kerr, 1j * ALPHA / K)
    rates = []
    run(
        simu,
        plane_wave(simu, I0, np.complex64),
        callback=record_rates,
        callback_args=(rates,),
    )
    first, chi_dz, peak = rates[0]
    # |Re chi| of the Kerr table rises with I: its largest is at the peak.
    assert first["interaction"] == pytest.approx(K / 2 * abs(kerr(peak).real), rel=1e-6)
    # ln I drifts at k max Im chi = ALPHA (at I = 0); d chi / d ln I of the
    # Kerr table is x (2 n2 Isat - i alpha/k) / (1 + x)^2, x = I / Isat, at
    # most a quarter of that at x = 1. The table's node differences hold it
    # to second order in ln_step, (ln 10 / 1024)^2 = 5e-6.
    slope = abs(2 * N2 * ISAT - 1j * ALPHA / K) / 4
    expected = np.sqrt(CHI_PHASE_PER_STEP / (ALPHA * K / 2 * slope))
    assert chi_dz == pytest.approx(expected, rel=1e-5)
