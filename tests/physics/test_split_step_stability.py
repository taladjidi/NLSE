"""Split-step on a perturbed background: stable at its limit, not past the closed form.

Linearized, a step grows pairs of waves once ``phi + 2 atan(theta) >= pi``
(Weideman and Herbst 1986), phi the linear phase a step, Rabi coupling included,
and theta the background's interaction phase.
"""

import numpy as np
import pytest
from NLSE import NLSE, CNLSE_1d, NLSE_1d
from NLSE.backends.backend import Splitting
from NLSE.solvers.step_size import (
    CAPPED_STEP_FRACTION,
    SPLIT_STEP_DISPERSION_PHASE_LIMIT,
    StepSize,
)
from scipy.constants import c, epsilon_0
from scipy.optimize import brentq

WAVELENGTH = 780e-9  # m, the Rb D2 line
N2 = -1e-9  # m^2/W, self-defocusing
INTENSITY = 1e5  # W/m^2
WAVENUMBER = 2 * np.pi / WAVELENGTH  # 1/m
NONLINEAR_LENGTH = 1 / (WAVENUMBER * abs(N2) * INTENSITY)  # m
HEALING_LENGTH = np.sqrt(NONLINEAR_LENGTH / WAVENUMBER)  # m
DISTANCE = 40 * NONLINEAR_LENGTH  # m, long enough for the growth to show
NOISE = 1e-6  # relative, the perturbation the instability grows from
SEED = 3  # of the noise
STABLE_FLUCTUATION = 1e-4  # std / mean of the density, a stable run stays under
GROWN_FLUCTUATION = 1e-3  # and an unstable one goes over
SPACING = 5e-6  # m, of the batch and gain grids
BATCH = 256  # members and points of the batch run
BRIGHT = 24  # times the others' intensity, the batch's one bright member
BRIGHT_PHASE = 0.45  # its interaction rate over the fastest dispersion rate
BATCH_LENGTH = 200  # in units of 1 / D, D the fastest dispersion rate
GAIN = 80  # intensity gain over the gain run
GAIN_PHASE = 0.005  # initial interaction rate over D
GAIN_LENGTH = 600  # in units of 1 / D

# (solver class, grid points per axis, healing length in pixels, omega over the
# grid's fastest dispersion rate)
PLAIN = [
    pytest.param(NLSE_1d, 128, 3, 0.0, id="nlse_1d-3px"),
    pytest.param(NLSE_1d, 128, 1, 0.0, id="nlse_1d-1px"),
    pytest.param(NLSE_1d, 128, 0.7, 0.0, id="nlse_1d-0.7px"),
    pytest.param(NLSE, 64, 3, 0.0, id="nlse-3px"),
    pytest.param(CNLSE_1d, 128, 3, 0.0, id="cnlse_1d"),
]
STABLE = [
    *PLAIN,
    pytest.param(CNLSE_1d, 128, 3, 0.5, id="cnlse_1d-rabi0.5"),
    pytest.param(CNLSE_1d, 128, 3, 1.0, id="cnlse_1d-rabi1"),
    pytest.param(CNLSE_1d, 128, 3, 3.0, id="cnlse_1d-rabi3"),
]
# The 2D grid needs 256 points to grow past the threshold in DISTANCE.
GROWING = [
    pytest.param(NLSE_1d, 128, 3, 0.0, Splitting.LIE, id="nlse_1d-3px-lie"),
    pytest.param(NLSE_1d, 128, 3, 0.0, Splitting.STRANG, id="nlse_1d-3px-strang"),
    pytest.param(NLSE_1d, 128, 1, 0.0, Splitting.LIE, id="nlse_1d-1px-lie"),
    pytest.param(NLSE_1d, 128, 1, 0.0, Splitting.STRANG, id="nlse_1d-1px-strang"),
    pytest.param(NLSE_1d, 128, 0.7, 0.0, Splitting.LIE, id="nlse_1d-0.7px-lie"),
    pytest.param(NLSE_1d, 128, 0.7, 0.0, Splitting.STRANG, id="nlse_1d-0.7px-strang"),
    pytest.param(NLSE, 256, 3, 0.0, Splitting.LIE, id="nlse-3px-lie"),
    pytest.param(NLSE, 256, 3, 0.0, Splitting.STRANG, id="nlse-3px-strang"),
    pytest.param(CNLSE_1d, 128, 3, 0.0, Splitting.LIE, id="cnlse_1d-lie"),
    pytest.param(CNLSE_1d, 128, 3, 0.0, Splitting.STRANG, id="cnlse_1d-strang"),
    pytest.param(CNLSE_1d, 128, 3, 1.0, Splitting.LIE, id="cnlse_1d-rabi1-lie"),
    pytest.param(CNLSE_1d, 128, 3, 3.0, Splitting.LIE, id="cnlse_1d-rabi3-lie"),
]


def perturbed(intensity: float, shape: tuple) -> np.ndarray:
    """Return a plane wave of that intensity with seeded noise on it.

    Args:
        intensity (float): In W/m^2.
        shape (tuple): Of the field.

    Returns:
        np.ndarray: ``complex128`` field in V/m.
    """
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    amplitude = np.sqrt(2 * intensity / (c * epsilon_0))
    return (amplitude * (1 + NOISE * noise)).astype(np.complex128)


def plane_wave(cls: type, points: int, pixels: float, rabi: float) -> tuple:
    """Build a solver and its perturbed plane wave.

    The coupled field is the antiphase state, the stable one under Rabi coupling.

    Args:
        cls (type): ``NLSE``, ``NLSE_1d`` or ``CNLSE_1d``.
        points (int): Grid points per axis.
        pixels (float): Healing length in pixels.
        rabi (float): Rabi coupling over the grid's fastest dispersion rate.

    Returns:
        tuple: ``(solver, field)``.
    """
    medium = {
        "alpha": 0,
        "power": 1.0,
        "window": points * HEALING_LENGTH / pixels,
        "n2": N2,
        "V": None,
        "L": 1,
        "NX": points,
        "backend": "CPU",
    }
    shape = (points,)
    if cls is NLSE:
        medium["NY"] = points
        shape = (points, points)
    elif cls is CNLSE_1d:
        medium |= {"n12": N2 / 2, "omega": None}
        shape = (2, points)
    simu = cls(**medium)
    if rabi:
        simu.omega = rabi * float(np.max(simu._max_dispersion_rate()))
    field = perturbed(INTENSITY, shape)
    if cls is CNLSE_1d:
        field[1] *= -1
    return simu, field


def density_fluctuation(
    simu, field, distance: float, step: float | None, splitting: Splitting
) -> float:
    """Propagate and return the output density's std over its mean, the worst member's.

    Args:
        simu (NLSE): The solver.
        field (np.ndarray): Input field, the grid on its last axes.
        distance (float): In m.
        step (float or None): Step in m, None for the default.
        splitting (Splitting): Splitting scheme.

    Returns:
        float: ``std / mean`` of ``|A|^2`` at ``distance``.
    """
    out = simu.out_field(
        field,
        distance,
        delta_z=step,
        normalize=False,
        splitting=splitting,
        verbose=False,
    )
    density = np.abs(np.asarray(out)) ** 2
    axes = simu._last_axes
    return float(np.max(density.std(axis=axes) / density.mean(axis=axes)))


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
@pytest.mark.parametrize("cls, points, pixels, rabi", STABLE)
def test_step_limit_is_stable(cls, points, pixels, rabi, splitting):
    """At the limit the solver enforces, the perturbation does not grow."""
    simu, field = plane_wave(cls, points, pixels, rabi)
    # The limit reads the constants out_field sets before its first step.
    simu.out_field(field, 0, delta_z=1e-9, normalize=False, verbose=False)
    step = CAPPED_STEP_FRACTION * simu._split_step_max_dz(field)

    got = density_fluctuation(simu, field, DISTANCE, step, splitting)

    assert got < STABLE_FLUCTUATION


@pytest.mark.parametrize("cls, points, pixels, rabi, splitting", GROWING)
def test_grows_past_the_closed_form(cls, points, pixels, rabi, splitting, monkeypatch):
    """In the middle of the unstable band, ``phi + atan(theta) = pi``, it grows."""
    monkeypatch.setattr(StepSize, "_split_step_max_dz", lambda *args, **kwargs: np.inf)
    simu, field = plane_wave(cls, points, pixels, rabi)
    linear = float(np.max(simu._max_dispersion_rate())) * (1 + rabi)
    background = (1.5 if cls is CNLSE_1d else 1) / NONLINEAR_LENGTH
    # Under Rabi coupling the pairs that grow see one component's rate over 2.
    if rabi:
        background = 0.5 / NONLINEAR_LENGTH
    step = brentq(
        lambda dz: linear * dz + np.arctan(background * dz) - np.pi,
        0,
        np.pi / linear,
    )

    got = density_fluctuation(simu, field, DISTANCE, step, splitting)

    assert got > GROWN_FLUCTUATION


def test_a_batch_with_one_bright_member_is_stable():
    """The default step is set by the brightest member's peak, not the mean."""
    simu = NLSE_1d(
        alpha=0,
        power=1.0,
        window=BATCH * SPACING,
        n2=N2,
        V=None,
        L=1,
        NX=BATCH,
        backend="CPU",
    )
    dispersion = float(np.max(simu._max_dispersion_rate()))
    mean = BRIGHT_PHASE * dispersion / (WAVENUMBER * abs(N2)) / BRIGHT
    intensity = np.full((BATCH, 1), mean)
    intensity[0] *= BRIGHT
    field = perturbed(intensity, (BATCH, BATCH))

    got = density_fluctuation(
        simu, field, BATCH_LENGTH / dispersion, None, Splitting.LIE
    )

    assert got < STABLE_FLUCTUATION


@pytest.mark.parametrize("case", ["forward-gain", "backward-loss", "backward-V"])
def test_a_field_with_gain_is_stable(case):
    """The capped step holds while the density grows, loss going backward too."""
    window = BATCH * SPACING
    dispersion = (np.pi / SPACING) ** 2 / (2 * WAVENUMBER)
    distance = GAIN_LENGTH / dispersion
    rate = np.log(GAIN) / distance  # of the intensity, 1/m
    alpha = {"forward-gain": -rate, "backward-loss": rate, "backward-V": 0.0}[case]
    V = None
    if case == "backward-V":
        V = np.full(BATCH, 1j * rate / (2 * WAVENUMBER / 2), dtype=np.complex64)
    simu = NLSE_1d(
        alpha=alpha,
        power=1.0,
        window=window,
        n2=N2,
        V=V,
        L=distance,
        NX=BATCH,
        backend="CPU",
    )
    intensity = GAIN_PHASE * dispersion / (WAVENUMBER * abs(N2))
    field = perturbed(intensity, (BATCH,))
    # Past every limit, so that the backward step is the capped one.
    step = None if case == "forward-gain" else -distance

    if step is None:
        got = density_fluctuation(simu, field, distance, step, Splitting.LIE)
    else:
        with pytest.warns(UserWarning, match="exceeds split-step"):
            got = density_fluctuation(simu, field, distance, step, Splitting.LIE)

    assert got < STABLE_FLUCTUATION
    output = simu.out_field(
        field, distance, step and simu._current_delta_z, normalize=False
    )
    growth = np.mean(np.abs(output) ** 2) / np.mean(np.abs(field) ** 2)
    assert growth == pytest.approx(GAIN, rel=0.05)


def test_the_limit_solves_the_closed_form():
    """Without interaction 2.5 rad; with it, a root approached from below."""
    simu, field = plane_wave(NLSE_1d, 128, 3, 0.0)
    simu.out_field(field, 0, delta_z=1e-9, normalize=False, verbose=False)
    linear = float(np.max(simu._max_dispersion_rate()))

    bare = simu._dispersion_max_dz(0.0)
    step = simu._dispersion_max_dz(linear)

    limit = SPLIT_STEP_DISPERSION_PHASE_LIMIT
    assert bare * linear == pytest.approx(limit)
    phase = linear * step + 2 * np.arctan(linear * step)
    assert limit * (1 - 1e-6) <= phase <= limit * (1 + 1e-12)


@pytest.mark.parametrize("cls", [NLSE_1d, CNLSE_1d])
def test_the_peak_rate_covers_the_interaction_peaks(cls):
    """``rates["peak"]`` is the peak rate of a batch of unequal beams, or above it."""
    simu, field = plane_wave(cls, 128, 3, 0.0)
    envelope = np.exp(-((np.linspace(-3, 3, 128)) ** 2))
    field = np.stack([field * envelope, 2 * field * np.roll(envelope, 20)])
    if cls is CNLSE_1d:
        field[:, 1] = np.roll(field[:, 1], 30, axis=-1)
    simu.out_field(field, 0, delta_z=1e-9, normalize=False, verbose=False)

    peak = simu._real_space_rates(field)["peak"]
    pointwise = float(np.max(simu._interaction_peaks(field)))

    assert peak >= pointwise * (1 - 1e-12)
    if cls is NLSE_1d:
        assert peak == pytest.approx(pointwise, rel=1e-12)
