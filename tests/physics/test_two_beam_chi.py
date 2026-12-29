"""alkalichi's two-beam tier-2 chi(x, y) in a CNLSE, through NonlocalChi.

The fluid is the D2 beam, the solver's first component at k; the defect is the
D1 beam, its second at k2. Skipped without alkalichi (``uv sync --group
alkalichi``). The table is small (9 Doppler classes, 4 nodes a decade) so that
it builds in 2 s.
"""

import dataclasses
import math
import warnings
from functools import partial

import numpy as np
import pytest
from helpers import (
    as_numpy,
    elliptic_profile,
    has_device_chi,
    relative_l2,
    watch_crossings,
)
from NLSE import CNLSE, DDGPE, NLSE, CNLSE_1d, NonlocalChi
from NLSE.backends import get_backend
from NLSE.callbacks import GPU_METHODS, JAX_METHOD, NATIVE_METHOD
from scipy.constants import c, epsilon_0

ballistic = pytest.importorskip("alkalichi.ballistic")
nonlocal_chi = pytest.importorskip("alkalichi.nonlocal_chi")
pumping = pytest.importorskip("alkalichi.pumping")

# The experiment of arXiv:2512.09028 at round settings: a 150 C cell, the
# fluid 8 GHz red of D2 F=2 -> F'=3, the defect 2 GHz blue of D1 F=2 -> F'=2,
# and its two beams.
TEMPERATURE = 423.15  # K
FLUID_DETUNING = -8e9  # Hz
DEFECT_DETUNING = 2e9  # Hz
FLUID_POWER, FLUID_WAIST = 4.5, 1.7e-3  # W, m
DEFECT_POWER, DEFECT_WAIST = 0.1, 80e-6  # W, m
POINTS_PER_DECADE = 4
N_VELOCITY = 9

INTENSITY_PER_E_SQ = c * epsilon_0 / 2
N = 128
WINDOW = 3.2e-3  # m; pixels of 25 um, 3 across the defect's waist
LENGTH = 4e-3  # m
STEP = 5e-4  # m
SLAB_LENGTH = 1e-3  # m
RADIAL_REACH = 0.03  # m; past the 1-inch cell by alkalichi's RADIAL_WALL_MARGIN
LINES = ("D2", "D1")
# Where the device tests run: a CUPY solver and alkalichi's CUDA solve.
needs_device_chi = pytest.mark.skipif(
    not has_device_chi(nonlocal_chi),
    reason="needs CuPy and alkalichi's CUDA solve",
)

# Closed forms: plane waves, so that nothing diffracts and the lagged
# midpoint is exact while each line's chi stays uniform along z.
ABSORPTION = {"D2": 5e-6, "D1": 1.5e-5}  # Im chi; k Im chi LENGTH = 0.16 and 0.47
FLUID_INTENSITY = 1e5  # W/m^2
DEFECT_INTENSITY = 1e3  # W/m^2
UNDERSAMPLED_DEFECT_WAIST = 200e-6  # m; four coarse 50 um pixels a waist at f = 2
UNDERSAMPLING_BOUND = 2.5e-3
# Measured averaged errors at f = 2 (D2 2.6e-3, D1 3.6e-3), rounded up to one digit.
AVERAGED_BOUND = 4e-3
# of the largest V: about twice the 1.2e-3 measured for D1 (8.7e-4 for D2), Metal solve
CROSS_SATURATION = 5e4  # W/m^2; the fluid saturates the defect's absorption 3 times
# complex64 over 8 steps of a phase-free exponential; complex128 to rounding.
BEER_RTOL = {np.complex64: 1e-5, np.complex128: 1e-12}

# A cell wall whose circle holds the window's centre but not its corners: the
# corners lie 0.707 window from the centre, the radius is 0.45 of it.
CELL_RADIUS = 0.45 * WINDOW  # m
BATCH_RTOL = 1e-10  # each batch member against its single run, complex128
# A CUPY march on the CUDA solve against one on the CPU solve, complex64, relative
# L2: measured 1.3e-7 on both lines over 4 slabs (RTX 3050, alkalichi 4ce4573).
CUDA_MARCH_RTOL = 1e-6
NORMALIZE_RTOL = 1e-10  # a rescaled field, normalized, against the original
NORMALIZE_SCALE = 2  # a power of 2, so that the rescaling is exact: 3 leaves 2e-8
NORMALIZE_VISIBLE_RTOL = 1e-3  # normalize=True must differ from False by more
N21 = 1e-10  # m^2/W; n12 stays 0, any non-zero n21 is refused
# The smallest DDGPE of tests/solvers/test_ddgpe.py (its module values, meV ps)
H_BAR = 0.654
DDGPE_POWER = 17  # detuning / g of the same module, dimensionless
DDGPE_PARAMS = {
    "gamma": 0,
    "window": 256,
    "g": 1e-2 / H_BAR,
    "omega": 5.07 / H_BAR,
    "T": 1,
    "omega_exc": 1484.44 / H_BAR,
    "omega_cav": 1482.76 / H_BAR,
    "detuning": 0.17 / H_BAR,
    "k_z": 27,
    "NX": N,
    "NY": N,
}


# _set_chi against chi_maps on the transposed intensities: elliptic beams off
# centre, a wall at CELL_RADIUS; (NX, NY, window in m, undersampling), square,
# not, and square undersampled, which keeps the turn.
TURNED_GRIDS = [
    (32, 32, (WINDOW, WINDOW), 1),
    (32, 16, (WINDOW, WINDOW / 2), 1),
    (32, 32, (WINDOW, WINDOW), 2),
]
ELLIPSE_CENTRES = ((0.3e-3, -0.2e-3), (-0.4e-3, 0.1e-3))  # m, fluid and defect
ELLIPSE_WAISTS = ((0.8e-3, 0.3e-3), (0.3e-3, 0.6e-3))  # m
DARK_AMPLITUDE = 1e-7  # 1, a field's scale: its power 1e-14, under DARK_SHARE
# complex128, over chi's own V; complex64, over max|chi - chi(0)|.
TURNED_RTOL = 1e-10
TURNED_SINGLE_ATOL = 1e-6


@pytest.fixture(scope="module")
def table():
    """Return a small two-beam table of the experiment's cell."""
    return pumping.build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=N_VELOCITY,
    )


@pytest.fixture(scope="module")
def medium(table):
    """Return the two-beam medium on the module's window, wall-less."""
    return medium_on(solver(table), table)


def medium_on(simu, table, factor=1, cell_radius=math.inf):
    """Return the two-beam medium on the solver's every factor-th point, in a cell.

    The cell's radius is cell_radius, m: infinite, there is no wall.
    """
    grid = ballistic.plane_grid(simu.X[::factor], simu.Y[::factor], cell_radius)
    transport = nonlocal_chi.default_transport(table, cell_radius)
    return nonlocal_chi.two_beam_medium(grid, table, transport)


def solver(table, backend="CPU", cls=CNLSE, **kwargs):
    """Return a solver with no medium of its own, k at D2 and, coupled, k2 at D1."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": LENGTH,
        "NX": N,
        "NY": N,
        "wvl": table.wavelength["D2"],
        "Isat": np.inf,
        "backend": backend,
    }
    if cls is CNLSE:
        base["n12"] = 0
    simu = cls(**{**base, **kwargs})
    if cls is CNLSE:
        simu.k2 = 2 * np.pi / table.wavelength["D1"]
    return simu


def amplitude(intensity):
    """Return the field of an intensity, ``I = c epsilon_0 / 2 |E|^2``, in V/m."""
    return np.sqrt(intensity / INTENSITY_PER_E_SQ)


def plane_waves(dtype):
    """Return the fluid and the defect, uniform at their intensities, in V/m."""
    field = np.ones((2, N, N))
    field[0] *= amplitude(FLUID_INTENSITY)
    field[1] *= amplitude(DEFECT_INTENSITY)
    return field.astype(dtype)


def gaussian(simu, power, waist):
    """Return a Gaussian beam of power W and 1/e^2 intensity radius waist m, in V/m."""
    peak = 2 * power / (math.pi * waist**2)
    return amplitude(peak) * np.exp(-(simu.XX**2 + simu.YY**2) / waist**2)


def elliptic_beams(simu):
    """Return the fluid and the defect as two ellipses off centre, complex128."""
    return np.stack(
        [
            amplitude(peak) * elliptic_profile(simu.XX, simu.YY, centre, waists)
            for peak, centre, waists in zip(
                (FLUID_INTENSITY, DEFECT_INTENSITY), ELLIPSE_CENTRES, ELLIPSE_WAISTS
            )
        ]
    )


def run(simu, adapter, field, distance=LENGTH, **kwargs):
    """Propagate unnormalized in the adapter's medium; return the field on the host."""
    out = adapter.out_field(
        simu,
        field,
        distance,
        verbose=False,
        **{"normalize": False, "delta_z": STEP, **kwargs},
    )
    return as_numpy(simu, out)


def first_slab(simu, medium, field, centre, undersampling=1, restriction="sampled"):
    """Return the first slab's ``V`` and ``V2`` at the pixel centre (None: all)."""
    seen = []
    run(
        simu,
        NonlocalChi(
            medium, SLAB_LENGTH, undersampling=undersampling, restriction=restriction
        ),
        field.astype(np.complex128),
        STEP,
        callback=lambda s, *_: seen.append(
            (s.V[centre], s.V2[centre]) if centre else (s.V, s.V2)
        ),
    )
    return np.array(seen[0])


def kept(out, field):
    """Return each component's intensity at the origin pixel over its entrance's."""
    return np.abs(out[:, 0, 0]) ** 2 / np.abs(field[:, 0, 0].astype(complex)) ** 2


def stateless():
    """Return a SlabState a stand-in solve returns: nothing to warm-start from."""
    return nonlocal_chi.SlabState(deviation=None, residual=0.0)


def host_values(array):
    """Return an intensity's values on the host, from CuPy or NumPy."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def absorbers(medium, fluid, defect, **_options):
    """chi_maps' stand-in: Re chi(0) and a uniform absorber of each line."""
    shape = fluid.shape
    return {
        line: np.full(shape, medium.chi_zero[line].real + 1j * ABSORPTION[line])
        for line in LINES
    }, stateless()


def cross_saturated(medium, fluid, defect, **_options):
    """chi_maps' stand-in: D2 at Re chi(0); D1 absorbs, saturated by the fluid alone."""
    fluid = host_values(fluid)
    return {
        "D2": np.full(fluid.shape, medium.chi_zero["D2"].real + 0j),
        "D1": medium.chi_zero["D1"].real
        + 1j * ABSORPTION["D1"] / (1 + fluid / CROSS_SATURATION),
    }, stateless()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_each_line_absorbs_its_own_beam_at_its_own_k(
    table, medium, monkeypatch, backend, dtype
):
    """The fluid keeps ``exp(-k Im chi_D2 L)``, the defect ``exp(-k2 Im chi_D1 L)``."""
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision")
    monkeypatch.setattr(nonlocal_chi, "chi_maps", absorbers)
    simu = solver(table, backend)
    field = plane_waves(dtype)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    want = [
        math.exp(-k * ABSORPTION[line] * LENGTH)
        for k, line in zip((simu.k, simu.k2), LINES, strict=True)
    ]
    np.testing.assert_allclose(kept(out, field), want, rtol=BEER_RTOL[dtype])


def test_the_defect_line_reads_the_fluid_intensity(table, medium, monkeypatch):
    """The defect keeps ``exp(-k2 Im chi_D1 L / (1 + I_f / I_x))``, I_f the fluid's in W/m^2."""
    monkeypatch.setattr(nonlocal_chi, "chi_maps", cross_saturated)
    simu = solver(table)
    field = plane_waves(np.complex128)
    out = run(simu, NonlocalChi(medium, SLAB_LENGTH), field)
    rate = simu.k2 * ABSORPTION["D1"] / (1 + FLUID_INTENSITY / CROSS_SATURATION)
    want = [1.0, math.exp(-rate * LENGTH)]
    np.testing.assert_allclose(kept(out, field), want, rtol=BEER_RTOL[np.complex128])


def test_a_defect_past_its_table_top_warns(table, medium):
    """A defect brighter than its axis's last node warns, naming that beam only."""
    simu = solver(table)
    field = plane_waves(np.complex128)
    field[1] *= math.sqrt(2 * table.defect_intensities[-1] / DEFECT_INTENSITY)
    with pytest.warns(UserWarning, match="top node") as caught:
        run(simu, NonlocalChi(medium, SLAB_LENGTH), field, STEP)
    text = str(caught[0].message)
    assert text.count("W/m^2 past") == 1
    assert "defect " in text and "fluid " not in text


def test_the_experiments_beams_repel_the_fluid_and_attract_the_defect(table, medium):
    """Each beam's index change from the other, on the defect's axis, at the first slab.

    The defect lowers the fluid's index where it is (a repulsive obstacle),
    the fluid raises the defect's (it attracts it), both of order 1e-5 (the
    two-beam table's tier 2 at the page's beams).
    """
    simu = solver(table)
    fluid = gaussian(simu, FLUID_POWER, FLUID_WAIST)
    defect = gaussian(simu, DEFECT_POWER, DEFECT_WAIST)
    centre = (N // 2, N // 2)

    both = first_slab(simu, medium, np.stack((fluid, defect)), centre)
    no_defect = first_slab(simu, medium, np.stack((fluid, 0 * defect)), centre)
    no_fluid = first_slab(simu, medium, np.stack((0 * fluid, defect)), centre)
    fluid_index = (both[0] - no_defect[0]).real / 2
    defect_index = (both[1] - no_fluid[1]).real / 2
    assert fluid_index < 0, f"the defect raises the fluid's index by {fluid_index:.3e}"
    assert defect_index > 0, (
        f"the fluid lowers the defect's index by {-defect_index:.3e}"
    )


def k2_at_d2(table):
    """Return a CNLSE whose second component is left at the fluid's wavelength."""
    simu = solver(table)
    simu.k2 = 2 * np.pi / table.wavelength["D2"]
    return simu


def with_zero_grid(table, potential):
    """Return a CNLSE whose potential, "V" or "V2", is a real zero grid."""
    simu = solver(table)
    setattr(simu, potential, np.zeros((N, N)))
    return simu


def with_n21(table):
    """Return a CNLSE whose second equation has a cross index of its own."""
    simu = solver(table)
    simu.n21 = N21
    return simu


def one_dimensional(table):
    """Return a CNLSE_1d, which has no plane to read I(x, y) on."""
    return CNLSE_1d(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=0,
        n12=0,
        V=None,
        L=LENGTH,
        NX=N,
        Isat=np.inf,
        wvl=table.wavelength["D2"],
        omega=None,
        backend="CPU",
    )


def exciton_polaritons(table):
    """Return the smallest DDGPE of tests/solvers/test_ddgpe.py."""
    return DDGPE(**DDGPE_PARAMS, power=DDGPE_POWER, backend="CPU")


@pytest.mark.parametrize(
    "build, error, match",
    [
        (lambda table: solver(table, cls=NLSE), NotImplementedError, None),
        (lambda table: solver(table, n12=1e-10), ValueError, None),
        (lambda table: solver(table, wvl=table.wavelength["D1"]), ValueError, None),
        (k2_at_d2, ValueError, "second component"),
        (lambda table: with_zero_grid(table, "V"), ValueError, "whole medium"),
        (lambda table: with_zero_grid(table, "V2"), ValueError, "whole medium"),
        (with_n21, ValueError, "n21"),
        (lambda table: solver(table, n2=1e-10), ValueError, "nl_length=0"),
        (lambda table: solver(table, alpha=1.0), ValueError, "nl_length=0"),
        (lambda table: solver(table, Isat=1e5), ValueError, "nl_length=0"),
        (lambda table: solver(table, nl_length=1e-4), ValueError, "nl_length=0"),
        (one_dimensional, ValueError, "no plane"),
        (exciton_polaritons, NotImplementedError, None),
    ],
    ids=[
        "scalar solver",
        "a Kerr cross term",
        "the fluid at D1",
        "k2 at D2",
        "a V",
        "a V2",
        "an n21",
        "an n2",
        "an alpha",
        "an Isat",
        "a nl_length",
        "a 1D solver",
        "a DDGPE",
    ],
)
def test_two_beams_refuse_a_solver_they_are_not_the_whole_medium_of(
    table, medium, build, error, match
):
    """NLSE, DDGPE, CNLSE_1d, a Kerr term or a V besides chi, or a component off its line."""
    simu = build(table)
    with pytest.raises(error, match=match):
        NonlocalChi(medium, SLAB_LENGTH).out_field(
            simu, plane_waves(np.complex128), STEP
        )


def test_a_batch_is_each_member_run_alone(table, medium):
    """A (2, 2, N, N) field gives, member by member, the single runs."""
    simu = solver(table)
    members = [plane_waves(np.complex128), 2 * plane_waves(np.complex128)]
    batched = run(simu, NonlocalChi(medium, SLAB_LENGTH), np.stack(members))
    for out, member in zip(batched, members, strict=True):
        alone = run(simu, NonlocalChi(medium, SLAB_LENGTH), member)
        np.testing.assert_allclose(out, alone, rtol=BATCH_RTOL, atol=0)


@pytest.mark.parametrize("undersampling", [1, 2])
def test_outside_the_cell_wall_chi_is_zero(table, undersampling):
    """At a corner of the window past the wall V is ``-Re chi(0)``; at the centre not."""
    simu = solver(table)
    walled = medium_on(simu, table, cell_radius=CELL_RADIUS)
    field = np.stack(
        (
            gaussian(simu, FLUID_POWER, FLUID_WAIST),
            gaussian(simu, DEFECT_POWER, DEFECT_WAIST),
        )
    )
    V, V2 = first_slab(simu, walled, field, None, undersampling=undersampling)
    want = (-walled.chi_zero["D2"].real, -walled.chi_zero["D1"].real)
    centre = (N // 2, N // 2)
    assert (V[0, 0], V2[0, 0]) == want
    assert V[centre] != want[0]
    assert V2[centre] != want[1]


def test_normalize_removes_the_scale_of_each_component(table, medium):
    """Normalized, a scaled field and ``field`` give one output; unnormalized not."""
    simu = solver(table)
    field = np.stack(
        (
            gaussian(simu, FLUID_POWER, FLUID_WAIST),
            gaussian(simu, DEFECT_POWER, DEFECT_WAIST),
        )
    ).astype(np.complex128)

    adapter = NonlocalChi(medium, SLAB_LENGTH)
    unit = run(simu, adapter, field, normalize=True)
    scaled = run(simu, adapter, NORMALIZE_SCALE * field, normalize=True)
    np.testing.assert_allclose(scaled, unit, rtol=NORMALIZE_RTOL)
    raw = run(simu, adapter, field, normalize=False)
    assert not np.allclose(raw, unit, rtol=NORMALIZE_VISIBLE_RTOL)


def test_two_beams_refuse_a_coarser_medium(table):
    """chi_maps has no fine readout: the medium is on the solver's grid."""
    simu = solver(table)
    with pytest.raises(ValueError, match="solver's own grid"):
        NonlocalChi(medium_on(simu, table, 2), SLAB_LENGTH).out_field(
            simu, plane_waves(np.complex128), STEP
        )


def test_undersampling_reaches_every_chi_maps_call(table, medium, monkeypatch):
    """chi_maps gets the adapter's undersampling, 1 by default, at every slab."""
    for adapter_kwargs, expected in (({"undersampling": np.int64(2)}, {2}), ({}, {1})):
        recorder = Recorder()
        monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
        adapter = NonlocalChi(medium, SLAB_LENGTH, **adapter_kwargs)
        run(solver(table), adapter, plane_waves(np.complex64))
        assert recorder.undersamplings
        assert set(recorder.undersamplings) == expected


def test_restriction_reaches_every_chi_maps_call(table, medium, monkeypatch):
    """chi_maps gets the adapter's restriction, "sampled" by default, at every slab."""
    cases = (
        ({"undersampling": 2, "restriction": "averaged"}, {"averaged"}),
        ({}, {"sampled"}),
    )
    for adapter_kwargs, expected in cases:
        recorder = Recorder()
        monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
        adapter = NonlocalChi(medium, SLAB_LENGTH, **adapter_kwargs)
        run(solver(table), adapter, plane_waves(np.complex64))
        assert recorder.restrictions
        assert set(recorder.restrictions) == expected


@pytest.mark.parametrize("undersampling", [0, 1.5, True])
def test_undersampling_is_a_whole_number_of_at_least_one(medium, undersampling):
    """A zero, a fraction and a bool are refused at construction."""
    with pytest.raises(ValueError, match="whole number"):
        NonlocalChi(medium, SLAB_LENGTH, undersampling=undersampling)


def test_an_unknown_restriction_is_refused(medium):
    """A name outside alkalichi's RESTRICTIONS is refused at construction."""
    with pytest.raises(ValueError, match="restriction must be one of"):
        NonlocalChi(medium, SLAB_LENGTH, undersampling=2, restriction="mean")


def test_undersampling_divides_the_solvers_sizes(table, medium):
    """3 does not divide 128: the run is refused."""
    with pytest.raises(ValueError, match="does not divide"):
        run(
            solver(table),
            NonlocalChi(medium, SLAB_LENGTH, undersampling=3),
            plane_waves(np.complex64),
        )


def test_an_undersampled_solve_stays_near_the_full_one(table, medium):
    """Undersampling 2 at a coarse pixel half the defect's waist: V and V2 within 0.5 %."""
    simu = solver(table)
    field = np.stack(
        (
            gaussian(simu, FLUID_POWER, FLUID_WAIST),
            gaussian(simu, DEFECT_POWER, UNDERSAMPLED_DEFECT_WAIST),
        )
    )
    full = first_slab(simu, medium, field, None)
    coarse = first_slab(simu, medium, field, None, undersampling=2)
    errors = [np.abs(coarse[n] - full[n]).max() / np.abs(full[n]).max() for n in (0, 1)]
    assert all(error < UNDERSAMPLING_BOUND for error in errors), f"D2, D1: {errors}"
    assert max(errors) > 0, "the option did not reach the solve"


def test_an_averaged_solve_stays_near_the_full_one(table, medium):
    """Averaged at undersampling 2: V, V2 within AVERAGED_BOUND of the full solve's.

    They are not the sampled solve's maps.
    """
    simu = solver(table)
    field = np.stack(
        (
            gaussian(simu, FLUID_POWER, FLUID_WAIST),
            gaussian(simu, DEFECT_POWER, UNDERSAMPLED_DEFECT_WAIST),
        )
    )
    full = first_slab(simu, medium, field, None)
    sampled = first_slab(simu, medium, field, None, undersampling=2)
    averaged = first_slab(
        simu, medium, field, None, undersampling=2, restriction="averaged"
    )
    errors = [
        np.abs(averaged[n] - full[n]).max() / np.abs(full[n]).max() for n in (0, 1)
    ]
    assert all(error < AVERAGED_BOUND for error in errors), f"D2, D1: {errors}"
    assert all(np.abs(averaged[n] - sampled[n]).max() > 0 for n in (0, 1)), (
        "the option did not reach the solve"
    )


def test_two_beams_refuse_a_radial_grid(table):
    """NLSE_radial carries one beam: a two-beam medium takes a plane grid alone."""
    radial = nonlocal_chi.two_beam_medium(
        ballistic.radial_grid(N, RADIAL_REACH),
        table,
        nonlocal_chi.default_transport(table),
    )
    with pytest.raises(ValueError, match="carries one beam"):
        NonlocalChi(radial, SLAB_LENGTH)


class Recorder:
    """chi_maps that records each call's method, then answers as absorbers."""

    def __init__(self):
        self.methods = []  # chi_maps' method, a call
        self.undersamplings = []  # chi_maps' undersampling, a call
        self.restrictions = []  # chi_maps' restriction, a call
        self.thread_counts = []  # chi_maps' n_threads, a call; None if not passed

    def __call__(self, medium, fluid, defect, **options):
        self.methods.append(options.get("method"))
        self.undersamplings.append(options.get("undersampling"))
        self.restrictions.append(options.get("restriction"))
        self.thread_counts.append(options.get("n_threads"))
        return absorbers(medium, fluid, defect, **options)


class RefusingChiMaps(Recorder):
    """Recorder, whose GPU solves past the first are never certified."""

    def __init__(self):
        super().__init__()
        self.certified = 1  # GPU solves left before the refusals

    def __call__(self, medium, fluid, defect, **options):
        method = options.get("method")
        if method in GPU_METHODS:
            if self.certified == 0:
                raise RuntimeError(f"{method} slab solve not certified")
            self.certified -= 1
        return super().__call__(medium, fluid, defect, **options)


class IntensityRecorder(Recorder):
    """Recorder, keeping the intensities chi_maps is given."""

    def __init__(self):
        super().__init__()
        self.intensities = []  # chi_maps' two intensities, call after call

    def __call__(self, medium, fluid, defect, **options):
        self.intensities += [fluid, defect]
        return super().__call__(medium, fluid, defect, **options)


def record_media(set_medium, media, V, V2=None):
    """Append V and V2 to media and set them: a CNLSE's set_medium, recorded."""
    media.append((V, V2))
    set_medium(V, V2)


def test_cupy_sets_two_beams_chi_on_the_device(table, medium, monkeypatch):
    """Under CUPY, chi_maps gets device intensities and set_medium device V and V2."""
    cupy = pytest.importorskip("cupy")
    # A GPU method: the CPU solve is handed the intensities on the host.
    cuda = nonlocal_chi.SLAB_LIBRARIES["cuda"]
    monkeypatch.setattr(cuda, "available", lambda: True)
    recorder = IntensityRecorder()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    simu = solver(table, "CUPY")
    media = []
    monkeypatch.setattr(
        simu, "set_medium", partial(record_media, simu.set_medium, media)
    )
    run(simu, NonlocalChi(medium, SLAB_LENGTH), plane_waves(np.complex64))
    set_media = [pair for pair in media if pair[0] is not None]  # None: cleared
    assert set_media and recorder.intensities
    assert all(isinstance(V, cupy.ndarray) for pair in set_media for V in pair)
    assert all(isinstance(i, cupy.ndarray) for i in recorder.intensities)


@needs_device_chi
def test_the_cuda_solve_sets_both_chi_on_the_device(table, medium, monkeypatch):
    """Under a CUPY solver NLSE takes neither chi nor an intensity through the host."""
    cupy = pytest.importorskip("cupy")
    simu = solver(table, "CUPY")
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    crossings = watch_crossings(monkeypatch, simu._backend, adapter)
    media = []
    monkeypatch.setattr(
        simu, "set_medium", partial(record_media, simu.set_medium, media)
    )
    field = simu._on_backend(plane_waves(np.complex64))
    adapter.out_field(simu, field, LENGTH, delta_z=STEP, normalize=False, verbose=False)
    assert adapter._method == "cuda"
    set_media = [pair for pair in media if pair[0] is not None]  # None: cleared
    assert set_media
    assert all(isinstance(V, cupy.ndarray) for pair in set_media for V in pair)
    assert crossings.names == []


@needs_device_chi
def test_a_cupy_march_of_two_beams_on_the_cuda_solve_is_the_cpu_solves(
    table, monkeypatch
):
    """Two ellipses off centre, CUPY: each line's output is the CPU solve's.

    A line swapped with the other, or an axis with the other, shows.
    """
    simu = solver(table, "CUPY")
    medium = medium_on(simu, table, cell_radius=CELL_RADIUS)
    field = elliptic_beams(simu).astype(np.complex64)
    on_gpu = NonlocalChi(medium, SLAB_LENGTH)
    got = run(simu, on_gpu, field, 2 * SLAB_LENGTH)
    assert on_gpu._method == "cuda"
    monkeypatch.setattr(nonlocal_chi.SLAB_LIBRARIES["cuda"], "available", lambda: False)
    on_cpu = NonlocalChi(medium, SLAB_LENGTH)
    want = run(simu, on_cpu, field, 2 * SLAB_LENGTH)
    assert on_cpu._method is None
    for line, ours, theirs in zip(LINES, got, want):
        assert relative_l2(ours, theirs) < CUDA_MARCH_RTOL, line


@pytest.mark.parametrize(
    ("metal", "cuda", "native", "method"),
    [
        (True, True, True, "metal"),
        (True, False, True, "metal"),
        (False, True, True, "cuda"),
        (False, False, True, "native"),
        (False, False, False, "jax"),
    ],
)
def test_two_beams_take_the_first_gpu_solve_alkalichi_has(
    table, medium, monkeypatch, metal, cuda, native, method
):
    """chi_maps gets "metal", else "cuda", else "native"; "jax" if none is built."""
    names = (*GPU_METHODS, NATIVE_METHOD)
    for name, built in zip(names, (metal, cuda, native), strict=True):
        library = nonlocal_chi.SLAB_LIBRARIES[name]
        monkeypatch.setattr(library, "available", lambda built=built: built)
    recorder = Recorder()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    run(solver(table), NonlocalChi(medium, SLAB_LENGTH), plane_waves(np.complex64))
    assert recorder.methods and set(recorder.methods) == {method}


def test_n_threads_reaches_chi_maps(table, medium, monkeypatch):
    """A set n_threads is passed to every chi_maps call; None passes none."""
    recorder = Recorder()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    run(
        solver(table),
        NonlocalChi(medium, SLAB_LENGTH, n_threads=2),
        plane_waves(np.complex64),
    )
    assert recorder.thread_counts and set(recorder.thread_counts) == {2}
    recorder.thread_counts.clear()
    run(solver(table), NonlocalChi(medium, SLAB_LENGTH), plane_waves(np.complex64))
    assert recorder.thread_counts and set(recorder.thread_counts) == {None}


@pytest.mark.parametrize("refused", GPU_METHODS)
def test_the_cpu_solve_takes_two_beams_where_a_gpus_fails(
    table, medium, monkeypatch, refused
):
    """A failed GPU solve warns once; that slab and the rest go to the CPU's."""
    for name in GPU_METHODS:
        library = nonlocal_chi.SLAB_LIBRARIES[name]
        monkeypatch.setattr(library, "available", lambda name=name: name == refused)
    native = nonlocal_chi.SLAB_LIBRARIES[NATIVE_METHOD]
    monkeypatch.setattr(native, "available", lambda: True)
    recorder = RefusingChiMaps()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    simu = solver(table)
    field = plane_waves(np.complex64)
    adapter = NonlocalChi(medium, SLAB_LENGTH, undersampling=2, restriction="averaged")
    with pytest.warns(UserWarning, match=f"{refused} solve failed.*CPU solve takes"):
        run(simu, adapter, field)
    assert recorder.methods[0] == refused
    assert set(recorder.methods[1:]) == {NATIVE_METHOD}
    assert set(recorder.undersamplings) == {2}
    assert set(recorder.restrictions) == {"averaged"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(simu, adapter, field)


def test_a_redrawn_v_z_takes_the_jax_solve(table, medium, monkeypatch):
    """A medium whose collisions redraw v_z gets "jax", whatever is built."""
    for name in (*GPU_METHODS, NATIVE_METHOD):
        library = nonlocal_chi.SLAB_LIBRARIES[name]
        monkeypatch.setattr(library, "available", lambda: True)
    redrawn = dataclasses.replace(
        medium,
        transport=dataclasses.replace(medium.transport, axial_redistribution=True),
    )
    recorder = Recorder()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    run(solver(table), NonlocalChi(redrawn, SLAB_LENGTH), plane_waves(np.complex64))
    assert recorder.methods and set(recorder.methods) == {JAX_METHOD}


def dark_two_beams(table, medium, monkeypatch, backend):
    """Return a run adapter whose entrance powers are set, with a recording chi_maps."""
    recorder = Recorder()
    monkeypatch.setattr(nonlocal_chi, "chi_maps", recorder)
    simu = solver(table, backend)
    adapter = NonlocalChi(medium, SLAB_LENGTH)
    run(simu, adapter, plane_waves(np.complex64), STEP)
    assert recorder.methods, "the first slab solves"
    return simu, adapter, recorder


def test_both_dark_lines_take_chi_zero_unsolved(table, medium, monkeypatch, backend):
    """Both lines under DARK_SHARE of their entrance's: no chi_maps call, chi(0) both lines."""
    simu, adapter, recorder = dark_two_beams(table, medium, monkeypatch, backend)
    dim = plane_waves(np.complex64) * math.sqrt(1e-13)  # intensity 1e-13 of entrance
    calls = len(recorder.methods)
    adapter._set_chi_maps(simu, simu._on_backend(dim))
    assert len(recorder.methods) == calls
    assert all(state is not None for state in adapter._states)  # dark keeps state
    np.testing.assert_allclose(
        as_numpy(simu, simu.V), 1j * medium.chi_zero["D2"].imag, rtol=1e-6
    )
    np.testing.assert_allclose(
        as_numpy(simu, simu.V2), 1j * medium.chi_zero["D1"].imag, rtol=1e-6
    )


def test_one_lit_line_solves_the_slab(table, medium, monkeypatch, backend):
    """Either line lit, however dim the other: the slab is solved."""
    simu, adapter, recorder = dark_two_beams(table, medium, monkeypatch, backend)
    for dim_line in (0, 1):
        field = plane_waves(np.complex64)
        field[dim_line] *= math.sqrt(1e-13)  # this line dark, the other at entrance
        calls = len(recorder.methods)
        adapter._set_chi_maps(simu, simu._on_backend(field))
        assert len(recorder.methods) == calls + 1, f"line {dim_line} dark, other lit"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("nx, ny, window, undersampling", TURNED_GRIDS)
def test_v_and_v2_are_chi_maps_of_the_transposed_intensities(
    table, nx, ny, window, undersampling, dtype
):
    """V, V2 are chi_maps(I1.T, I2.T) turned back, less Re chi(0); dark, chi(0)'s."""
    simu = solver(table, NX=nx, NY=ny, window=window)
    medium = medium_on(simu, table, cell_radius=CELL_RADIUS)
    adapter = NonlocalChi(medium, SLAB_LENGTH, undersampling=undersampling)
    field = elliptic_beams(simu).astype(dtype)
    run(simu, adapter, field, STEP)
    adapter._method, adapter._states = None, [None]  # the CPU solve, cold
    adapter._set_chi(simu, field)
    intensity = INTENSITY_PER_E_SQ * np.abs(field.astype(np.complex128)) ** 2
    maps = nonlocal_chi.chi_maps(
        medium,
        intensity[0].T,
        intensity[1].T,
        method=adapter._cpu_method,
        undersampling=undersampling,
    )[0]
    inside = np.hypot(simu.XX, simu.YY) < CELL_RADIUS
    for V, line in zip((simu.V, simu.V2), LINES):
        zero = medium.chi_zero[line]
        want = np.where(inside, np.asarray(maps[line]).T - zero.real, -zero.real)
        assert V.dtype == dtype
        if dtype == np.complex128:
            np.testing.assert_allclose(V, want, rtol=TURNED_RTOL)
        else:
            atol = TURNED_SINGLE_ATOL * np.abs(want + zero.real - zero)[inside].max()
            np.testing.assert_allclose(V, want.astype(dtype), rtol=0, atol=atol)
    adapter._set_chi(simu, DARK_AMPLITUDE * field)
    for V, line in zip((simu.V, simu.V2), LINES):
        zero = medium.chi_zero[line]
        dark = np.where(inside, zero - zero.real, -zero.real)
        np.testing.assert_allclose(V, dark, rtol=1e-6)
