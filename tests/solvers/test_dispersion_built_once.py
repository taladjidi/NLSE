"""The dispersion eigenvalues are built once, not on every call."""

import functools

import numpy as np
import pytest
from helpers import ARGUMENTS, make
from NLSE import CNLSE, GPE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d
from NLSE.solvers.propagator import DISPERSION_CACHE_SIZE, PROPAGATOR_CACHE_SIZE
from NLSE.solvers.step_size import (
    COMPONENT_ABSORPTIONS,
    COMPONENT_POTENTIALS,
    POTENTIAL_GRIDS,
)
from scipy.constants import hbar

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
# Runs of distinct nonlocal lengths, each a response of its own: two caches' worth.
SWEEP_RUNS = 2 * DISPERSION_CACHE_SIZE
# Bound each cache is held to.
CACHE_SIZES = {
    "_dispersion_cache": DISPERSION_CACHE_SIZE,
    "_propagator_cache": PROPAGATOR_CACHE_SIZE,
    "_separable_cache": PROPAGATOR_CACHE_SIZE,
}
# The alternating run: every width and batch, both methods, a step chosen per run.
WIDTHS = (np.complex64, np.complex128)
BATCH = 3  # fields in the batched run
METHODS = (Method.SPLIT_STEP, Method.RK4)
NONLOCAL_POINTS = 2  # nl_length, in grid steps
POTENTIAL_PEAK = 1e-3  # V's peak, twice an index change
POTENTIAL_TILT = 0.5j  # Im V over Re V: an absorbing V needs a grid of its own
# Grids dropped when a run starts, since the potential may have changed.
PER_RUN = (*POTENTIAL_GRIDS, COMPONENT_POTENTIALS, COMPONENT_ABSORPTIONS)
# Points per axis, unequal on a plane so a swapped axis shows.
NX, NY = 15, 9
WAVELENGTH2 = 795e-9  # m, the second component's, so that k2 != k
# Factor a subclass scales a wavenumber grid by.
GRID_SCALE = 0.5
# Cross term on a solver, over Kxx^2 Kyy^2 / k^3. Dimensionless.
CROSS_SCALE = 1e-3
# Split steps of the broadcast operators, and their distance from the whole grid's,
# over the field's peak: single-precision rounding.
BROADCAST_STEPS = 4
BROADCAST_DZ = 0.1  # m, long enough that diffraction on the wrong axis shows
BROADCAST_RTOL = 1e-6
# Rounding of an operator summed from its axes against its closed form.
ROUNDING = 4 * np.finfo(np.float64).eps
PLANES_AND_VOLUMES = (NLSE, GPE, CNLSE, NLSE_3d)
SOLVERS = (*PLANES_AND_VOLUMES, NLSE_1d, CNLSE_1d)


def unequal_solver(cls):
    """Return a CPU solver with NX != NY and, where coupled, k2 != k.

    Args:
        cls (type): Solver class.

    Returns:
        NLSE: The solver.
    """
    base = ARGUMENTS.get(cls, ARGUMENTS[NLSE])  # ScaledGrid has none of its own
    arguments = base | {"backend": "CPU", "V": None, "NX": NX}
    if "NY" in arguments:
        arguments["NY"] = NY
    simu = cls(**arguments)
    if isinstance(simu, CNLSE):
        simu.k2 = 2 * np.pi / WAVELENGTH2
    return simu


def closed_operator(simu):
    """Return the linear operator written from the solver's wavenumber grids.

    Args:
        simu (NLSE): Solver.

    Returns:
        np.ndarray: The operator, one grid per component.
    """
    on_line = len(simu._last_axes) == 1
    k_sq = simu.Kx**2 if on_line else simu.Kxx**2 + simu.Kyy**2
    match simu:
        case GPE():
            return -1j * hbar * k_sq / (2 * simu.m)
        case CNLSE():
            return np.array([-1j * k_sq / (2 * k) for k in (simu.k, simu.k2)])
        case NLSE_3d():
            return -1j * k_sq / (2 * simu.k) + 1j * simu.D0 / 2 * simu.Omega**2
        case _:
            return -1j * k_sq / (2 * simu.k)


def refuse_to_check(*_):
    """Stand for the separability check, which a split from the axes never runs."""
    raise AssertionError("the operator was built whole and checked")


@pytest.mark.parametrize("cls", SOLVERS)
def test_the_operator_is_its_closed_form(cls):
    """The RK4 grid and the largest rate, both summed from the axis rates."""
    simu = unequal_solver(cls)
    expected = closed_operator(simu)
    got = simu._compute_propagator_rk4()
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() <= ROUNDING * np.abs(expected).max()
    largest = np.abs(simu._dispersion_operator()).max()
    assert simu._max_dispersion_rate() == pytest.approx(largest, rel=ROUNDING, abs=0)


@pytest.mark.parametrize("cls", PLANES_AND_VOLUMES)
def test_the_split_is_read_from_the_axis_rates(cls, monkeypatch):
    """No grid is built and checked, and each split rebuilds the operator."""
    monkeypatch.setattr(NLSE, "_separable_residual", refuse_to_check)
    simu = unequal_solver(cls)
    split = simu._dispersion_planes()
    assert split is not None
    lead, planes = split
    expected = closed_operator(simu)
    grids = [np.add.outer(first, rest) for first, rest in planes]
    got = functools.reduce(np.append, grids).reshape(*lead, *grids[0].shape)
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() <= ROUNDING * np.abs(expected).max()


class ScaledGrid(NLSE):
    """An NLSE whose K_y grid is not the meshgrid of its K_y axis."""

    def _build_grid(self) -> None:
        """Build NLSE's grid, then scale Kyy."""
        super()._build_grid()
        self.Kyy = self.Kyy * GRID_SCALE


def scaled_volume():
    """Return an NLSE_3d with its Kyy and Omega grids scaled.

    Returns:
        NLSE_3d: The solver.
    """
    simu = unequal_solver(NLSE_3d)
    simu.Kyy = simu.Kyy * GRID_SCALE
    simu.Omega = simu.Omega * GRID_SCALE
    return simu


@pytest.mark.parametrize(
    "build",
    [functools.partial(unequal_solver, ScaledGrid), scaled_volume],
    ids=["plane", "volume"],
)
def test_the_rates_are_read_from_the_grids(build):
    """A grid scaled by a subclass scales the operator."""
    simu = build()
    expected = closed_operator(simu)
    got = simu._compute_propagator_rk4()
    assert np.abs(got - expected).max() <= ROUNDING * np.abs(expected).max()


def test_an_operator_set_on_the_solver_is_checked(monkeypatch):
    """A hook assigned on the instance is not split from NLSE's axis rates."""
    simu = unequal_solver(NLSE)
    own = simu._compute_propagator_rk4
    cross = CROSS_SCALE * simu.Kxx**2 * simu.Kyy**2 / simu.k**3
    monkeypatch.setattr(simu, "_compute_propagator_rk4", lambda: own() - 1j * cross)
    assert simu._dispersion_planes() is None


def row_operator(simu):
    """Return the x term alone, one row of NX."""
    return -0.5j * simu.Kx**2 / simu.k


def wide_row_operator(simu):
    """Return the x term alone, as (1, NX)."""
    return row_operator(simu)[np.newaxis, :]


def column_operator(simu):
    """Return the y term alone, as (NY, 1)."""
    return -0.5j * simu.Ky[:, np.newaxis] ** 2 / simu.k


def whole_grid(operator, simu):
    """Return a broadcastable operator on the whole grid."""
    return np.broadcast_to(operator(simu), (simu.NY, simu.NX)).copy()


def stepped(backend, operator):
    """Return a field after BROADCAST_STEPS split steps under this operator.

    Args:
        backend (str): Backend name.
        operator (Callable): Takes the solver, returns its RK4 operator.

    Returns:
        np.ndarray: The field.
    """
    simu = make(NLSE, backend, n=NX, NY=NY)
    simu._compute_propagator_rk4 = functools.partial(operator, simu)
    # A beam of a few points, so that diffraction over L shows.
    r_sq = simu.XX**2 + simu.YY**2
    field = np.exp(-r_sq / (2 * simu.delta_X) ** 2).astype(np.complex64)
    z = BROADCAST_STEPS * BROADCAST_DZ
    return simu.out_field(field, z, delta_z=BROADCAST_DZ, verbose=False, plot=False)


@pytest.mark.parametrize("operator", [row_operator, wide_row_operator, column_operator])
def test_a_row_or_a_column_steps_as_its_grid(backend, operator):
    """An operator that broadcasts is not split along the wrong axis."""
    got = stepped(backend, operator)
    expected = stepped(backend, functools.partial(whole_grid, operator))
    assert np.abs(got - expected).max() <= BROADCAST_RTOL * np.abs(expected).max()


def make_solver(backend):
    """Return the small solver the tests run.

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
    assert simu._dispersion_eigenvalues().max() == pytest.approx(
        expected, rel=DISPERSION_RATE_RTOL
    ), "the eigenvalue grid is the previous wavenumber's"


def test_a_sweep_of_lengths_keeps_the_caches_bounded(backend):
    """``SWEEP_RUNS`` nonlocal lengths leave each cache within its bound."""
    simu = make_solver(backend)
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    for run in range(SWEEP_RUNS):
        simu.nl_length = (run + 1) * simu.window[0] / N
        simu.out_field(field, DELTA_Z, delta_z=DELTA_Z, verbose=False, plot=False)
    for name, size in CACHE_SIZES.items():
        held = len(getattr(simu, name))
        assert held <= size, (
            f"{name} holds {held} entries after {SWEEP_RUNS} lengths, over "
            f"{size}. (Backend {backend})"
        )


def alternating_run(simu, beam):
    """Run beam through every width, batched or not, and both methods.

    Args:
        simu (CNLSE): The solver.
        beam (np.ndarray): One field, components stacked.
    """
    for width in WIDTHS:
        for E in (beam, np.stack([beam] * BATCH)):
            for method in METHODS:
                simu.out_field(E.astype(width), DELTA_Z, method=method, verbose=False)


@pytest.mark.filterwarnings("ignore:The .* backend does not support double")
@pytest.mark.filterwarnings("ignore:splitting=Splitting.LIE on a complex128")
def test_an_alternating_run_rebuilds_nothing(backend):
    """A second pass of the alternating run finds every entry the first built.

    The run is coupled and nonlocal, with a complex V, and cycles widths,
    batches and methods: the cache's largest working set.
    """
    simu = make(CNLSE, backend, n=N, symmetric=False)
    simu.nl_length = NONLOCAL_POINTS * simu.window[0] / N
    bump = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    simu.V = (POTENTIAL_PEAK * (1 + POTENTIAL_TILT) * bump).astype(np.complex64)
    beam = np.stack([bump, bump]).astype(np.complex64)
    alternating_run(simu, beam)
    built = {k: v for k, v in simu._dispersion_cache.items() if k[-1] not in PER_RUN}
    alternating_run(simu, beam)
    rebuilt = [k for k, v in built.items() if simu._dispersion_cache.get(k) is not v]
    assert not rebuilt, (
        f"{len(rebuilt)} of {len(built)} entries rebuilt on the second pass, "
        f"the cache holding {DISPERSION_CACHE_SIZE}. (Backend {backend})"
    )
