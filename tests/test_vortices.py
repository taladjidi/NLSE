"""Tests of detect_vortices and track_vortices on every backend and plane solver."""

import numpy as np
import pytest
from helpers import ARGUMENTS, AVAILABLE_BACKENDS, field_shape, make
from NLSE import (
    CNLSE,
    DDGPE,
    GPE,
    NLSE,
    CNLSE_1d,
    NLSE_1d,
    NLSE_3d,
    Vortices,
    detect_vortices,
    track_vortices,
)
from NLSE.backends import get_backend

WIDTHS = (np.complex64, np.complex128)
# A beam of waist an eighth of the window, so that its edge is dark (e^-16),
# with four vortices well inside it, at (x, y) in waists, and their charges.
GRID = 256
WAIST_IN_WINDOWS = 1 / 8
IMPRINTED = ((0.31, 0.22, 1), (-0.27, 0.35, -1), (0.12, -0.41, -1), (-0.38, -0.19, 1))
# Noise everywhere: past 2.6 waists it outshines the beam, whose box mean is
# there under 1e-6 of the plane's; the mask's floor, 0.1, is at 1.7 waists.
NOISE = 1e-3
# The mask box's half side, in cells.
BOX_CELLS = 3
# Windings in the noise without a mask: about a third of the 40 % of the
# plane the noise outshines, 1.4e4 on GRID^2; a tenth of it is plenty.
NOISE_WINDINGS = 1000
# A linear vortex off the grid, in cells from the centre, and how far from it
# the bilinear zero may be, in cells: round-off of corners of size one cell
# at each width (eps 1.2e-7 and 2.2e-16), with room.
OFF_GRID = (3.3, -2.6)
ROUND_OFF = {np.complex64: 1e-5, np.complex128: 1e-13}
PLANE_SOLVERS = (NLSE, GPE, CNLSE, DDGPE)
# A batch of plane fields.
BATCH = 3
SAVE_EVERY = 2
# Steps of the propagation run inside out_field.
STEPS = 8
# Propagation length of the run inside out_field, in m.
LENGTH = 1e-3


def width_or_skip(backend_name, dtype):
    """Skip a complex128 case on a backend without double precision."""
    if (
        dtype == np.complex128
        and not get_backend(backend_name).supports_double_precision()
    ):
        pytest.skip(f"{backend_name} has no double precision")


def grid(simu):
    """Return the grid's x and y in float64, as detect_vortices places vortices."""
    width, height = simu.window
    x = -width / 2 + np.arange(simu.NX) * (width / simu.NX)
    y = -height / 2 + np.arange(simu.NY) * (height / simu.NY)
    return np.meshgrid(x, y)


def imprinted_beam(simu):
    """Return the beam with its four vortices and noise, and the vortices in m."""
    xx, yy = grid(simu)
    waist = simu.window[0] * WAIST_IN_WINDOWS
    field = np.exp(-(xx**2 + yy**2) / waist**2).astype(np.complex128)
    where = []
    for x0, y0, charge in IMPRINTED:
        z = (xx - x0 * waist) + 1j * charge * (yy - y0 * waist)
        field *= z / np.abs(z)
        where.append((x0 * waist, y0 * waist, charge))
    rng = np.random.default_rng(2)
    field += NOISE * (
        rng.standard_normal(xx.shape) + 1j * rng.standard_normal(xx.shape)
    )
    return field, np.array(where)


def plane_solver(cls, backend_name):
    """Return a small solver of a plane class on this backend."""
    return cls(**{**ARGUMENTS[cls], "backend": backend_name})


def noise(shape):
    """Return complex white noise."""
    rng = np.random.default_rng(3)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_imprinted_vortices_are_found_and_noise_is_masked(backend_name, dtype):
    """The four vortices, each in its cell with its sign; none in the noise."""
    width_or_skip(backend_name, dtype)
    simu = make(NLSE, backend_name, n=GRID)
    field, where = imprinted_beam(simu)
    smoothing = BOX_CELLS * float(simu.delta_X)
    got = detect_vortices(simu, field.astype(dtype), smoothing)
    assert isinstance(got, Vortices)
    assert len(got.charges) == len(where)
    for x0, y0, charge in where:
        near = np.flatnonzero(
            (np.abs(got.positions[:, 0] - x0) <= simu.delta_X)
            & (np.abs(got.positions[:, 1] - y0) <= simu.delta_Y)
        )
        assert len(near) == 1
        assert got.charges[near[0]] == charge
    unmasked = detect_vortices(simu, field.astype(dtype), smoothing, floor=0)
    assert len(unmasked.charges) > NOISE_WINDINGS


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_linear_vortex_is_placed_to_round_off(backend_name, dtype):
    """(x - x0) + i (y - y0) is bilinear: its zero is (x0, y0) itself."""
    width_or_skip(backend_name, dtype)
    simu = make(NLSE, backend_name, n=64)
    xx, yy = grid(simu)
    x0, y0 = OFF_GRID[0] * simu.delta_X, OFF_GRID[1] * simu.delta_Y
    field = ((xx - x0) + 1j * (yy - y0)).astype(dtype)
    got = detect_vortices(simu, field, float(simu.delta_X), floor=0)
    nearest = np.argmin(np.hypot(got.positions[:, 0] - x0, got.positions[:, 1] - y0))
    assert got.charges[nearest] == 1
    np.testing.assert_allclose(
        got.positions[nearest], (x0, y0), rtol=0, atol=ROUND_OFF[dtype] * simu.delta_X
    )


@pytest.mark.parametrize("cls", PLANE_SOLVERS)
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_batch_finds_what_each_plane_finds_alone(backend_name, cls):
    """Every plane solver, batch and components: plane by plane, the same."""
    simu = plane_solver(cls, backend_name)
    stack = noise((BATCH, *field_shape(simu)))
    smoothing = 2 * float(simu.delta_X)
    got = detect_vortices(simu, stack, smoothing)
    assert len(got.charges) > 0
    for p, plane in enumerate(stack.reshape(-1, simu.NY, simu.NX)):
        alone = detect_vortices(simu, plane, smoothing)
        mine = got.planes == p
        np.testing.assert_array_equal(got.positions[mine], alone.positions)
        np.testing.assert_array_equal(got.charges[mine], alone.charges)
    assert got.planes.max() < np.prod(stack.shape[:-2])


@pytest.mark.parametrize("cls", (NLSE_1d, CNLSE_1d, NLSE_3d))
def test_a_solver_off_the_plane_raises(cls):
    """A line or a volume has no plaquettes to wind round."""
    simu = plane_solver(cls, "CPU")
    with pytest.raises(ValueError, match="detect_vortices takes the planes"):
        detect_vortices(simu, np.zeros(field_shape(simu), np.complex64), 1e-5)


def test_a_field_off_the_grid_raises():
    """A field whose last axes are not the solver's grid."""
    simu = plane_solver(NLSE, "CPU")
    with pytest.raises(ValueError, match="is not on the"):
        detect_vortices(simu, np.zeros((simu.NY, simu.NX + 1), np.complex64), 1e-5)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_list_over_the_capacity_is_launched_again(backend_name):
    """A capacity of one: the second launch brings back all of them."""
    simu = make(NLSE, backend_name, n=GRID)
    field = imprinted_beam(simu)[0].astype(np.complex64)
    smoothing = BOX_CELLS * float(simu.delta_X)
    want = detect_vortices(simu, field, smoothing, floor=0)
    got = detect_vortices(simu, field, smoothing, floor=0, capacity=1)
    for mine, theirs in zip(got, want, strict=True):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_track_vortices_appends_every_save_every_steps(backend_name):
    """Called as a callback: (z, positions, charges, planes) on every other step."""
    simu = make(NLSE, backend_name, n=GRID)
    field = simu._backend.from_numpy(imprinted_beam(simu)[0].astype(np.complex64))
    smoothing = BOX_CELLS * float(simu.delta_X)
    found: list = []
    for i in range(2 * SAVE_EVERY):
        track_vortices(simu, field, 0.1 * i, i, SAVE_EVERY, found, smoothing)
    assert [entry[0] for entry in found] == [0.0, 0.1 * SAVE_EVERY]
    want = detect_vortices(simu, field, smoothing)
    for entry in found:
        for mine, theirs in zip(entry[1:], want, strict=True):
            np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_track_vortices_runs_inside_out_field(backend_name):
    """As out_field's callback: steps 0 and 4 of 8 are saved, z increasing."""
    simu = make(NLSE, backend_name, n=64)
    field = imprinted_beam(simu)[0].astype(np.complex64)
    smoothing = BOX_CELLS * float(simu.delta_X)
    samples: list = []
    simu.out_field(
        field,
        LENGTH,
        delta_z=LENGTH / STEPS,
        callback=track_vortices,
        callback_args=(STEPS // 2, samples, smoothing),
        verbose=False,
    )
    assert len(samples) == 2
    assert all(len(entry) == 4 for entry in samples)
    assert samples[0][0] < samples[1][0]
