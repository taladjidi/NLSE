"""alkalichi's tier-2 chi(x, y) through NonlocalChi, in physical variables.

Skipped without alkalichi (``uv sync --group alkalichi``). The table is small
(3 Doppler classes, 3 intensity nodes) so that it builds in 2 s; the limits
checked hold at any size.
"""

import math

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import GPE, NLSE, ChiTable, NLSE_1d, NonlocalChi
from NLSE.backends import get_backend
from scipy.constants import c, epsilon_0

ballistic = pytest.importorskip("alkalichi.ballistic")
nonlocal_chi = pytest.importorskip("alkalichi.nonlocal_chi")
pumping = pytest.importorskip("alkalichi.pumping")

TEMPERATURE = 423.15  # K; the owner regime, 150 C (alkalichi tests)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (alkalichi tests)
N_VELOCITY = 3  # Doppler nodes; the limits hold at any count
NODES = (1e3, 1e5)  # W/m^2; the table's first and last positive nodes
NX, NY = 32, 16  # unequal, so that chi read as [iy, ix] fails chi_map's shape check
WINDOW = (4e-3, 2e-3)  # m; square pixels of 125 um
WAIST = 0.7e-3  # m
LENGTH = 4e-3  # m; k Im chi(0) LENGTH is 1.19 e-folds of intensity
STEP = 5e-4  # m; 8 steps
SLAB_EVERY = 2  # steps; slabs at the start and after steps 2, 4, 6
# A weak beam's peak, W/m^2: 1e-6 of the first node, below which chi is linear
# in I down to chi(0), so V is i Im chi(0) to that fraction (measured 5.4e-7).
WEAK_PEAK = 1e-6 * NODES[0]
WEAK_V_RTOL = WEAK_PEAK / NODES[0]
STRONG_PEAK = 5e4  # W/m^2, between the nodes
# Beer's law on the power, in complex64 then complex128: measured worst cases
# (M3 Max; CPU, OpenCL, MLX) 4.9e-7 (float32 sums over 8 steps), 1.7e-9 (the
# weak beam's own saturation, WEAK_V_RTOL of Im chi(0) over 1.2 e-folds).
BEER_RTOL = {np.complex64: 2e-6, np.complex128: 1e-8}
# A batch against its members run alone, complex64: measured 7.0e-7 of the peak
# on CPU (float32 rounding of the batched transform), 0 on OpenCL and MLX.
BATCH_RTOL = 1e-5
# The 128^2 run: the owner's beam on 100 um pixels, so a box of 288^2 holds
# the 1-inch cell; one slab after the start one.
PLANE_N = 128
PLANE_WINDOW = 12.8e-3  # m
PLANE_WAIST = 2.23e-3  # m; the owner's beam (alkalichi tests)
PLANE_SLAB_EVERY = 8  # steps, of STEP: 16 over 2 LENGTH

# Beer's law holds on the power whatever the splitting: Lie is enough.
pytestmark = pytest.mark.filterwarnings("ignore:splitting=Splitting.LIE")


@pytest.fixture(scope="module")
def table():
    """Return a small pumping table of Rb87 D2 at the owner regime."""
    return pumping.build_pumping_table(
        TEMPERATURE,
        DETUNING,
        intensity_min=NODES[0],
        intensity_max=NODES[1],
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )


@pytest.fixture(scope="module")
def medium(table):
    """Return the medium on the module's window, wall-less: the box is the window."""
    simu = solver()
    grid = ballistic.plane_grid(simu.X, simu.Y, math.inf)
    return nonlocal_chi.nonlocal_medium(
        grid, table, nonlocal_chi.default_transport(table, math.inf)
    )


def solver(backend="CPU", cls=NLSE, **kwargs):
    """Return a solver with no medium of its own, at alkalichi's D2 wavelength."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": LENGTH,
        "NX": NX,
        "wvl": 780.2412096861554e-9,  # m; the D2 centroid (ChiTable.from_npz)
        "Isat": np.inf,
        "backend": backend,
    }
    if cls is not NLSE_1d:
        base["NY"] = NY
    return cls(**{**base, **kwargs})


def beam(simu, peak, dtype, x0=0.0):
    """Return a Gaussian of peak intensity ``peak`` W/m^2 at x = x0, in V/m."""
    amplitude = np.sqrt(2 * peak / (c * epsilon_0))
    r_sq = (simu.XX - x0) ** 2 + simu.YY**2
    return (amplitude * np.exp(-r_sq / WAIST**2)).astype(dtype)


def run(simu, adapter, field, distance=LENGTH, delta_z=STEP):
    """Start the adapter on field, propagate unnormalized; return the field on the host."""
    adapter.start(simu, field)
    out = simu.out_field(
        field,
        distance,
        delta_z=delta_z,
        verbose=False,
        normalize=False,
        callback=adapter,
    )
    return as_numpy(simu, out)


def power(field, simu):
    """Return the power of a field in V/m, in W."""
    pixel = (simu.X[1] - simu.X[0]) * (simu.Y[1] - simu.Y[0])
    intensity = c * epsilon_0 / 2 * np.abs(field.astype(np.complex128)) ** 2
    return float(np.sum(intensity, axis=(-2, -1)).sum() * pixel)


def width_or_skip(backend, dtype):
    """Skip a complex128 run on a backend without double precision."""
    if dtype == np.complex128 and not get_backend(backend).supports_double_precision():
        pytest.skip(f"{backend} has no double precision")
    else:
        pass  # the backend runs the field at this width


class Recorder:
    """chi_map that records the state each call was given and returned."""

    def __init__(self, chi_map):
        self.chi_map = chi_map
        self.calls = []  # (initial, returned state)

    def __call__(self, medium, intensity, initial=None):
        chi, state = self.chi_map(medium, intensity, initial=initial)
        self.calls.append((initial, state))
        return chi, state


def test_a_weak_beam_sees_i_im_chi_zero(medium):
    """At I -> 0 the applied V is i Im chi(0): Re chi(0) is subtracted."""
    simu = solver()
    NonlocalChi(medium, SLAB_EVERY).start(simu, beam(simu, WEAK_PEAK, np.complex128))
    np.testing.assert_allclose(
        simu.V,
        1j * medium.chi_zero.imag,
        rtol=0,
        atol=WEAK_V_RTOL * medium.chi_zero.imag,
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("distance", [LENGTH, 1.5 * LENGTH])
def test_a_weak_beam_follows_beer_law_inside_the_medium(
    medium, backend, dtype, distance
):
    """``P(z) = P0 exp(-k Im chi(0) min(z, L))``: no vapour past L."""
    width_or_skip(backend, dtype)
    simu = solver(backend)
    field = beam(simu, WEAK_PEAK, dtype)
    out = run(simu, NonlocalChi(medium, SLAB_EVERY), field, distance)
    expected = math.exp(-simu.k * medium.chi_zero.imag * LENGTH)
    assert power(out, simu) / power(field, simu) == pytest.approx(
        expected, rel=BEER_RTOL[dtype]
    )
    assert simu.V is None  # cleared where the medium ends


def test_chi_is_chi_map_of_the_intensity_on_its_x_y_axes(medium):
    """The applied V is chi_map's chi of I[ix, iy], back on [iy, ix], less Re chi(0)."""
    simu = solver()
    field = beam(simu, STRONG_PEAK, np.complex128, x0=WINDOW[0] / 5)
    NonlocalChi(medium, SLAB_EVERY).start(simu, field)
    intensity = c * epsilon_0 / 2 * np.abs(field) ** 2
    chi, _ = nonlocal_chi.chi_map(medium, intensity.T)
    np.testing.assert_array_equal(simu.V, np.asarray(chi).T - medium.chi_zero.real)
    assert np.abs(simu.V - 1j * medium.chi_zero.imag).max() > 0  # a nonlinear chi


def test_each_member_threads_its_own_state_and_a_run_starts_fresh(medium, monkeypatch):
    """Each slab's initial is the same member's last state; start() resets them."""
    recorder = Recorder(nonlocal_chi.chi_map)
    monkeypatch.setattr(nonlocal_chi, "chi_map", recorder)
    simu = solver()
    adapter = NonlocalChi(medium, SLAB_EVERY)
    field = np.stack(
        [beam(simu, STRONG_PEAK, np.complex64), beam(simu, WEAK_PEAK, np.complex64)]
    )
    for _ in range(2):
        recorder.calls.clear()
        run(simu, adapter, field)
        # start, and after steps 2, 4 and 6 of 8: none after the last
        slabs = round(LENGTH / STEP) // SLAB_EVERY
        assert len(recorder.calls) == 2 * slabs
        initials = [initial for initial, _ in recorder.calls]
        assert initials[:2] == [None, None]
        for n in range(2, len(recorder.calls)):
            assert initials[n] is recorder.calls[n - 2][1]
    with pytest.raises(RuntimeError, match="start"):
        simu.out_field(field, LENGTH, delta_z=STEP, verbose=False, callback=adapter)


def test_a_batch_is_its_members_run_alone(medium, backend):
    """A batch's batched V steps each member as a run of its own would."""
    members = [(WEAK_PEAK, 0.0), (STRONG_PEAK, WINDOW[0] / 8)]
    simu = solver(backend)
    fields = [beam(simu, peak, np.complex64, x0) for peak, x0 in members]
    out = run(simu, NonlocalChi(medium, SLAB_EVERY), np.stack(fields))
    for n, field in enumerate(fields):
        alone = solver(backend)
        want = run(alone, NonlocalChi(medium, SLAB_EVERY), field)
        np.testing.assert_allclose(
            out[n], want, rtol=0, atol=BATCH_RTOL * np.abs(want).max()
        )


def test_a_plane_of_128_squared_in_the_cell_bleaches(table, backend):
    """At 128^2 in a walled cell, saturation leaves more power than Beer's law."""
    simu = solver(backend, window=PLANE_WINDOW, NX=PLANE_N, NY=PLANE_N, L=2 * LENGTH)
    grid = ballistic.plane_grid(simu.X, simu.Y, nonlocal_chi.CELL_RADIUS)
    medium = nonlocal_chi.nonlocal_medium(
        grid, table, nonlocal_chi.default_transport(table)
    )
    amplitude = np.sqrt(2 * NODES[1] / 2 / (c * epsilon_0))
    r_sq = simu.XX**2 + simu.YY**2
    field = (amplitude * np.exp(-r_sq / PLANE_WAIST**2)).astype(np.complex64)
    adapter = NonlocalChi(medium, PLANE_SLAB_EVERY)
    out = run(simu, adapter, field, 2 * LENGTH)
    linear = math.exp(-simu.k * medium.chi_zero.imag * 2 * LENGTH)
    assert np.all(np.isfinite(out))
    assert linear < power(out, simu) / power(field, simu) < 1


def test_tier_two_refuses_what_it_cannot_be_the_whole_medium_of(medium, table):
    """A line, a chi table, n2, another wavelength, GPE, a slab of no step."""
    weak = beam(solver(), WEAK_PEAK, np.complex64)
    adapter = NonlocalChi(medium, SLAB_EVERY)
    line = solver(cls=NLSE_1d)
    with pytest.raises(ValueError, match="plane"):
        adapter.start(line, weak[0])
    tabled = solver()
    tabled.chi = ChiTable.from_arrays(np.array(NODES), np.full(2, 1j * 1e-6), 1j * 1e-6)
    with pytest.raises(ValueError, match="whole medium"):
        adapter.start(tabled, weak)
    with pytest.raises(ValueError, match="whole medium"):
        adapter.start(solver(n2=-1e-9), weak)
    with pytest.raises(ValueError, match="chi is for"):
        adapter.start(solver(wvl=795e-9), weak)
    with pytest.raises(NotImplementedError):
        adapter.start(
            GPE(gamma=0, N=1, m=1e-27, window=1e-4, g=0, V=None, NX=NX, NY=NY),
            weak,
        )
    with pytest.raises(ValueError, match="slab_every"):
        NonlocalChi(medium, 0)
