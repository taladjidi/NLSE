"""alkalichi's two-beam tier-2 chi(x, y) in a CNLSE, through NonlocalChi.

The fluid is the D2 beam, the solver's first component at k; the defect is the
D1 beam, its second at k2. Skipped without alkalichi (``uv sync --group
alkalichi``). The table is small (9 Doppler classes, 4 nodes a decade) so that
it builds in 2 s.
"""

import math

import numpy as np
import pytest
from helpers import as_numpy
from NLSE import CNLSE, NLSE, NonlocalChi
from NLSE.backends import get_backend
from scipy.constants import c, epsilon_0

ballistic = pytest.importorskip("alkalichi.ballistic")
nonlocal_chi = pytest.importorskip("alkalichi.nonlocal_chi")
pumping = pytest.importorskip("alkalichi.pumping")

# The experiment of examples/vortex_shedding.py (arXiv:2512.09028): a 150 C
# cell, the fluid 8 GHz red of D2 F=2 -> F'=3, the defect 2 GHz blue of
# D1 F=2 -> F'=2, and the page's beams.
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
LINES = ("D2", "D1")

# Closed forms: plane waves, so that nothing diffracts and the lagged
# midpoint is exact while each line's chi stays uniform along z.
ABSORPTION = {"D2": 5e-6, "D1": 1.5e-5}  # Im chi; k Im chi LENGTH = 0.16 and 0.47
FLUID_INTENSITY = 1e5  # W/m^2
DEFECT_INTENSITY = 1e3  # W/m^2
CROSS_SATURATION = 5e4  # W/m^2; the fluid saturates the defect's absorption 3 times
# complex64 over 8 steps of a phase-free exponential; complex128 to rounding.
BEER_RTOL = {np.complex64: 1e-5, np.complex128: 1e-12}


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


def medium_on(simu, table, factor=1):
    """Return the two-beam medium on the solver's every factor-th point, wall-less."""
    grid = ballistic.plane_grid(simu.X[::factor], simu.Y[::factor], math.inf)
    transport = nonlocal_chi.default_transport(table, math.inf)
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


def kept(out, field):
    """Return each component's intensity at the origin pixel over its entrance's."""
    return np.abs(out[:, 0, 0]) ** 2 / np.abs(field[:, 0, 0].astype(complex)) ** 2


def stateless():
    """Return a SlabState a stand-in solve returns: nothing to warm-start from."""
    return nonlocal_chi.SlabState(deviation=None, residual=0.0)


def absorbers(medium, fluid, defect, initial=None, tolerance=None, method=None):
    """chi_maps' stand-in: Re chi(0) and a uniform absorber of each line."""
    shape = np.shape(fluid)
    return {
        line: np.full(shape, medium.chi_zero[line].real + 1j * ABSORPTION[line])
        for line in LINES
    }, stateless()


def cross_saturated(medium, fluid, defect, initial=None, tolerance=None, method=None):
    """chi_maps' stand-in: D2 at Re chi(0); D1 absorbs, saturated by the fluid alone."""
    fluid = np.asarray(fluid)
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

    def first_slab(field):
        seen = []
        run(
            simu,
            NonlocalChi(medium, SLAB_LENGTH),
            field.astype(np.complex128),
            STEP,
            callback=lambda s, *_: seen.append((s.V[centre], s.V2[centre])),
        )
        return np.array(seen[0])

    both = first_slab(np.stack((fluid, defect)))
    no_defect = first_slab(np.stack((fluid, 0 * defect)))
    no_fluid = first_slab(np.stack((0 * fluid, defect)))
    fluid_index = (both[0] - no_defect[0]).real / 2
    defect_index = (both[1] - no_fluid[1]).real / 2
    assert fluid_index < 0, f"the defect raises the fluid's index by {fluid_index:.3e}"
    assert defect_index > 0, (
        f"the fluid lowers the defect's index by {-defect_index:.3e}"
    )


@pytest.mark.parametrize(
    "build, error",
    [
        (lambda table: solver(table, cls=NLSE), NotImplementedError),
        (lambda table: solver(table, n12=1e-10), ValueError),
        (lambda table: solver(table, wvl=table.wavelength["D1"]), ValueError),
    ],
    ids=["scalar solver", "a Kerr cross term", "the fluid at D1"],
)
def test_two_beams_refuse_a_solver_they_are_not_the_whole_medium_of(
    table, medium, build, error
):
    """NLSE, a Kerr term besides chi, or a component off its line."""
    simu = build(table)
    with pytest.raises(error):
        NonlocalChi(medium, SLAB_LENGTH).out_field(
            simu, plane_waves(np.complex128), STEP
        )


def test_two_beams_refuse_a_coarser_medium(table):
    """chi_maps has no fine readout: the medium is on the solver's grid."""
    simu = solver(table)
    with pytest.raises(ValueError, match="own grid alone"):
        NonlocalChi(medium_on(simu, table, 2), SLAB_LENGTH).out_field(
            simu, plane_waves(np.complex128), STEP
        )
