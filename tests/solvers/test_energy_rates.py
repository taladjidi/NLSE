"""Tests that the rates reduced where the field is are the rates."""

import warnings
from unittest import mock

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make
from NLSE import CNLSE, DDGPE, NLSE, CNLSE_1d, Method, NLSE_1d, Splitting, adapt_delta_z
from NLSE.solvers.chi_medium import ChiTable

N = 64
L = 1e-3
WAIST = 2.23e-3
WINDOW = 4 * WAIST
SOLVERS = [NLSE, NLSE_1d, CNLSE, CNLSE_1d]
# Index change of the potential that is -SIGNED_V on one half of the window
# and +SIGNED_V on the other: its mean over a centred beam vanishes.
SIGNED_V = 1e-3
# Its rate against its magnitude's: equal but for float32 sums (measured
# below 1e-6, CPU).
SIGNED_RTOL = 1e-5
# Short enough that a call is a handful of steps on any backend.
CALL_DISTANCE = L / 100
# Saturation intensity of every solver here, W/m^2: far above the normalized
# beam's, so the medium is Kerr unless a test batches it.
ISAT = 1e6
# Rates against the float64 numpy reference below: equal but for the field's
# float32 intensity.
RATES_RTOL = 1e-5
# Half the window, and the second component's amplitude against the first's.
HALF = 0.5
# Complex potential of the loss tests (dimensionless, like a susceptibility).
ABSORBING = 1e-4 + 2e-3j
# Scaled absorption in rad/m both components of the RK4 test share.
ABSORPTION = 1e3
# Agreement of the RK4 steps of the two cases (relative).
STEP_RTOL = 1e-3
# Amplitude of each member of a batched field, against the first.
MEMBER_AMPLITUDES = (1.0, 0.5, 0.25)
# One parameter per entry with a value for each of three simulations: Isat
# spans the saturated to the unsaturated regime of the normalized beam.
BATCH_AXIS = (3, 1, 1)
# Isat arrays with more axes than an unbatched field: the run broadcasts the
# field up to them, and so do the rates.
WIDER_ISAT = {
    "one value": np.array([1e4]).reshape(1, 1, 1),
    "three values": np.array([1e2, 1e4, 1e6]).reshape(BATCH_AXIS),
}
BATCHED = {
    "n2": -1e-9 * np.arange(1.0, 4.0),
    "Isat": np.array([1e2, 1e4, 1e6]),
    "alpha": np.array([0.0, 1.0, 5.0]),
}
# The coupled solvers batched, each by a parameter of its own.
COUPLED_BATCHED = [(CNLSE, "n2"), (CNLSE_1d, "Isat"), (DDGPE, "g")]
# hbar in meV ps, and a polariton condensate of tests/solvers/
# test_parameter_names.py, its energies in meV over hbar: 1/ps.
H_BAR = 0.654
DDGPE_PARAMS = {
    "gamma": 0.1,
    "power": 1.0,
    "window": 256,
    "g12": 3e-3 / H_BAR,
    "omega": 5.07 / H_BAR,
    "T": 1,
    "omega_exc": 1484.44 / H_BAR,
    "omega_cav": 1482.76 / H_BAR,
    "detuning": 0.17 / H_BAR,
    "k_z": 27,
    "V": None,
    "NX": N,
    "NY": N,
}
# Its coupling per simulation, in 1/(µm^2 ps).
DDGPE_G = np.array([1e-2, 2e-2, 4e-2]) / H_BAR
# Index change of each of three simulations' potentials, wider than the field.
WIDER_V = np.array([1e-4, 1e-3, 1e-2])


def one_dimensional(cls):
    """Whether this solver works on a line."""
    return cls in (NLSE_1d, CNLSE_1d)


def coupled(cls):
    """Whether this solver carries two components."""
    return issubclass(cls, CNLSE)


def grid_shape(cls):
    """Shape of one component's grid."""
    return (N,) if one_dimensional(cls) else (N, N)


def gaussian(cls):
    """Return a centred Gaussian beam on this solver's grid."""
    x = np.linspace(-WINDOW * HALF, WINDOW * HALF, N)
    if one_dimensional(cls):
        r2 = x**2
    else:
        X, Y = np.meshgrid(x, x)
        r2 = X**2 + Y**2
    return np.exp(-r2 / WAIST**2).astype(np.complex64)


def ready(solver, field, normalize=True):
    """Normalize the field, unless told not to, and set the solver up for the rates."""
    prepared_field, _ = solver._prepare_output_array(field, normalize=normalize)
    solver._precompute_step_constants(solver.V, np.complex64)
    solver.plans = solver._build_fft_plan(prepared_field)
    return solver, prepared_field


def prepared(cls, backend, potential=None):
    """Return a solver and a normalized field, ready for the rates."""
    solver = make(cls, backend, n=N, window=WINDOW, L=L, Isat=ISAT, V=potential)
    return ready(solver, one_field(cls))


def batch_axis(cls):
    """Shape of a value per simulation, against this solver's grid."""
    return (len(MEMBER_AMPLITUDES), *(1,) * len(grid_shape(cls)))


def one_field(cls):
    """Return this solver's field of one simulation: a pair where it is coupled."""
    beam = gaussian(cls)
    return np.stack([beam, beam * HALF]) if coupled(cls) else beam


def batched(backend, parameter, cls=NLSE):
    """Return a solver with one parameter batched, and a field of the batch."""
    values = DDGPE_G if cls is DDGPE else BATCHED[parameter]
    params = {parameter: values.reshape(batch_axis(cls))}
    if cls is DDGPE:
        solver = DDGPE(**{**DDGPE_PARAMS, "backend": backend, **params})
    else:
        solver = make(cls, backend, n=N, window=WINDOW, L=L, **{"Isat": ISAT, **params})
    field = np.stack([one_field(cls) * a for a in MEMBER_AMPLITUDES])
    # DDGPE's power is its pump's, not a norm its field is scaled to.
    return ready(solver, field, normalize=cls is not DDGPE)


def signed_potential(cls):
    """Return a potential of both signs, antisymmetric across the window."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    step = np.where(x < 0, -SIGNED_V, SIGNED_V).astype(np.float32)
    return np.broadcast_to(step, grid_shape(cls)).copy()


def reference_rates(solver, field):
    """Return the rates in float64 numpy, from the field on the host.

    The formulas of ``_energy_rates``, written out: the kinetic term over the
    spectral density, the rest over the intensity, and, for the coupled
    solvers, each component's potential and interaction over its own.
    """
    A = np.asarray(solver._backend.to_numpy(field)).astype(np.complex128)
    weight = np.abs(A) ** 2
    total = np.sum(weight)
    spectrum = np.abs(np.fft.fftn(A, axes=solver._last_axes)) ** 2
    kinetic = np.sum(spectrum * solver._dispersion_eigenvalues()) / np.sum(spectrum)
    V = solver._as_host_array(solver._V_scaled)
    if V is None:
        potential = absorbed = 0.0
    else:
        V = solver._component_layout(V, A.shape)
        potential = np.sum(weight * np.abs(np.real(V))) / total
        absorbed = np.sum(weight * np.abs(np.imag(V)))
    g = np.abs(solver._as_host_array(solver._constant("_g")))
    Isat = solver._component_layout(
        solver._as_host_array(solver._constant("_Isat_conv")), A.shape
    )
    saturated = np.sum(weight * weight / (1 + weight / Isat)) / total
    rates = {
        "kinetic": abs(kinetic),
        "potential": abs(potential),
        "interaction": float(np.max(g) * saturated),
        "loss": solver._peak_loss_half() + absorbed / total,
        "peak": peak_reference(solver, weight),
    }
    if coupled(solver_class(solver)):
        rates.update(coupled_reference(solver, weight))
        rates["loss"] = solver._peak_loss_half() + coupled_absorption(solver, weight)
    return rates


def peak_reference(solver, weight):
    """Return the fastest interaction rate at any simulation's peak intensity.

    The coupled solvers' is the largest over the corners of ``[0, I1] x [0, I2]``,
    I_i the peak of each simulation's component.
    """
    axes = solver._last_axes
    if not coupled(solver_class(solver)):
        g, Isat = (
            np.abs(solver._as_host_array(solver._constant(name)))
            for name in ("_g", "_Isat_conv")
        )
        peak = weight.max(axis=axes, keepdims=True)
        return float(np.max(g * peak / (1 + peak / Isat)))
    I1, I2 = (
        weight[solver._component(c)].max(axis=axes, keepdims=True) for c in (0, 1)
    )
    g11, g12, g21, g22 = (
        np.abs(solver._as_host_array(solver._constant(name)))
        for name in ("_g11", "_g12", "_g21", "_g22")
    )
    Isat1, Isat2 = (
        solver._as_host_array(solver._constant(name))
        for name in ("_Isat_conv", "_Isat_conv2")
    )
    return float(
        max(
            np.max(
                np.maximum(g11 * a + g12 * b, g22 * b + g21 * a)
                / (1 + a / Isat1 + b / Isat2)
            )
            for a, b in ((I1, I2), (I1, 0 * I2), (0 * I1, I2))
        )
    )


def coupled_absorption(solver, weight):
    """Return the larger component's own ``sum w |Im V| / sum w``, 0 without V."""
    absorptions = []
    for c, V in enumerate((solver._V_scaled, solver._V2_scaled)):
        w = weight[solver._component(c)]
        if V is not None:
            absorptions.append(
                np.sum(w * np.abs(np.imag(solver._as_host_array(V)))) / np.sum(w)
            )
    return max(absorptions, default=0.0)


def coupled_reference(solver, weight):
    """Return the coupled solvers' potential and interaction, each component's own.

    Component i turns at ``(|g_ii| I_i + |g_ij| I_j) / (1 + I1/Isat1 +
    I2/Isat2)``, I_i its own density-weighted intensity over the batch.
    """
    w = [weight[solver._component(c)] for c in (0, 1)]
    t = [np.sum(x) for x in w]
    Vs = (solver._V_scaled, solver._V2_scaled)
    potentials = [
        np.sum(x * np.abs(np.real(solver._as_host_array(V)))) / total
        for x, total, V in zip(w, t, Vs)
        if V is not None
    ]
    I1, I2 = (np.sum(x * x) / total for x, total in zip(w, t))
    g11, g12, g21, g22 = (
        np.abs(solver._as_host_array(solver._constant(name)))
        for name in ("_g11", "_g12", "_g21", "_g22")
    )
    Isat1, Isat2 = (
        solver._as_host_array(solver._constant(name))
        for name in ("_Isat_conv", "_Isat_conv2")
    )
    rates = np.maximum(g11 * I1 + g12 * I2, g22 * I2 + g21 * I1) / (
        1 + I1 / Isat1 + I2 / Isat2
    )
    return {
        "potential": max(potentials, default=0.0),
        "interaction": float(np.max(rates)),
    }


def solver_class(solver):
    """Return which of SOLVERS a solver is."""
    return next(cls for cls in reversed(SOLVERS) if isinstance(solver, cls))


def worst_disagreement(got, want):
    """Largest relative difference between two sets of rates."""
    return max(abs(got[key] - want[key]) / max(abs(want[key]), 1e-30) for key in got)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("kind", ["none", "real", "complex", "signed"])
def test_the_rates_are_the_reference_rates(backend_name, cls, kind):
    """Every rate, every solver, every kind of potential."""
    shape = grid_shape(cls)
    potential = {
        "none": None,
        "real": (np.ones(shape) * 1e-3).astype(np.float32),
        "complex": (np.ones(shape) * 1e-3 + 1j * np.ones(shape) * 1e-4).astype(
            np.complex64
        ),
        "signed": signed_potential(cls),
    }[kind]
    solver, field = prepared(cls, backend_name, potential)
    got = solver._energy_rates(field)
    want = reference_rates(solver, field)
    assert worst_disagreement(got, want) < RATES_RTOL, (
        f"{cls.__name__} on {backend_name} with a {kind} potential: the rates "
        f"differ from the reference by {worst_disagreement(got, want):.2e}\n"
        f"  got  {got}\n  want {want}"
    )


@pytest.mark.parametrize("cls", SOLVERS, ids=lambda c: c.__name__)
def test_a_signed_potential_counts_by_its_magnitude(cls):
    """A potential whose mean over the beam vanishes still sets the rate."""
    signed = signed_potential(cls)
    rates = [
        solver._energy_rates(field)["potential"]
        for solver, field in (
            prepared(cls, "CPU", signed),
            prepared(cls, "CPU", np.abs(signed)),
        )
    ]
    assert rates[1] > 0, "precondition: the potential turns the phase"
    assert rates[0] == pytest.approx(rates[1], rel=SIGNED_RTOL), (
        f"{cls.__name__}: a signed potential rates {rates[0]:.3e} rad/m, its "
        f"magnitude {rates[1]:.3e}"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_rates_leave_the_field_alone(backend_name):
    """The kinetic rate transforms a scratch copy and leaves the field alone."""
    solver, field = prepared(NLSE, backend_name)
    before = np.asarray(solver._backend.to_numpy(field)).copy()
    solver._energy_rates(field)
    after = np.asarray(solver._backend.to_numpy(field))
    assert np.array_equal(before, after), "the rates transformed the live field"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("parameter", sorted(BATCHED))
def test_a_batched_parameter_rates_as_the_reference(backend_name, parameter):
    """A parameter with a value per simulation: one Isat per member."""
    solver, field = batched(backend_name, parameter)
    got = solver._energy_rates(field)
    want = reference_rates(solver, field)
    assert worst_disagreement(got, want) < RATES_RTOL, (
        f"batched {parameter} on {backend_name}: the rates differ by "
        f"{worst_disagreement(got, want):.2e}\n  got  {got}\n  want {want}"
    )


def wider(cls, backend_name, held):
    """Return a solver whose Isat or potential holds simulations the field lacks."""
    if held == "V":
        shape = (len(WIDER_V), *grid_shape(cls))
        values = {
            "V": (WIDER_V.reshape(batch_axis(cls)) * np.ones(shape)).astype(np.float32)
        }
    else:
        values = {"Isat": WIDER_ISAT[held].reshape(-1, *(1,) * len(grid_shape(cls)))}
    solver = make(
        cls, backend_name, n=N, window=WINDOW, L=L, **{"Isat": ISAT, **values}
    )
    return ready(solver, one_field(cls))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("held", [*WIDER_ISAT, "V"], ids=str)
def test_a_wider_isat_or_potential_rates_the_broadcast_field(backend_name, held):
    """More simulations in Isat or V than in the field: numpy's, broadcast to them."""
    solver, field = wider(NLSE, backend_name, held)
    got = solver._real_space_rates(field)
    host = np.asarray(solver._backend.to_numpy(field))
    batch = np.broadcast_shapes(
        *(
            np.shape(x)[:-2]
            for x in (
                solver._as_host_array(solver._constant("_Isat_conv")),
                solver._as_host_array(solver._V_scaled),
            )
            if x is not None
        )
    )
    want = reference_rates(solver, np.broadcast_to(host, (*batch, *host.shape)).copy())
    assert worst_disagreement(got, want) < RATES_RTOL, (
        f"{held} on {backend_name}: {got} for the field, {want} numpy's"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d], ids=lambda c: c.__name__)
@pytest.mark.parametrize("held", ["three values", "V"], ids=str)
def test_a_coupled_field_without_all_the_simulations_is_refused(
    backend_name, cls, held
):
    """The coupled run refuses a field Isat or V holds more simulations than; so do its rates."""
    solver, field = wider(cls, backend_name, held)
    host = np.asarray(solver._backend.to_numpy(field))
    with pytest.raises(ValueError, match="does not"):
        solver._real_space_rates(field)
    with pytest.raises(ValueError), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver.out_field(host, CALL_DISTANCE, verbose=False)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, CNLSE, CNLSE_1d], ids=lambda c: c.__name__)
def test_an_isat_of_length_one_axes_rates_and_runs_the_field_as_it_is(
    backend_name, cls
):
    """An axis of length 1 holds no simulation: the field needs none added."""
    solver, field = wider(cls, backend_name, "one value")
    got = solver._energy_rates(field)
    want = reference_rates(solver, field)
    assert worst_disagreement(got, want) < RATES_RTOL, (
        f"{cls.__name__} on {backend_name}: {got} for the field, {want} numpy's"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver.out_field(
            np.asarray(solver._backend.to_numpy(field)), CALL_DISTANCE, verbose=False
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize(("cls", "parameter"), COUPLED_BATCHED, ids=str)
def test_a_batched_coupled_solver_rates_as_the_reference(backend_name, cls, parameter):
    """A coupled batch: each component's rates over the whole batch, numpy's."""
    solver, field = batched(backend_name, parameter, cls)
    got = solver._energy_rates(field)
    want = reference_rates(solver, field)
    assert worst_disagreement(got, want) < RATES_RTOL, (
        f"batched {cls.__name__} {parameter} on {backend_name}: the rates differ "
        f"by {worst_disagreement(got, want):.2e}\n  got  {got}\n  want {want}"
    )


def uniform_pair(backend, V, V2):
    """Return a lossless CNLSE with these potentials and equal uniform fields."""
    solver = make(CNLSE, backend, n=N, window=WINDOW, L=L, alpha=0.0, V=V)
    solver.alpha2 = 0.0
    solver.set_medium(V, V2)
    return ready(solver, np.ones((2, N, N), dtype=np.complex64))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_each_component_loses_at_its_own_potential(backend_name):
    """A uniform field loses at ``|Im(k_i / 2 V_i)|``, its own component's."""
    grid = np.full((N, N), ABSORBING)
    zeros = np.zeros((N, N))
    solver, field = uniform_pair(backend_name, None, grid)
    want = abs((solver.k2 / 2 * ABSORBING).imag)
    got = solver._real_space_rates(field)["loss"]
    np.testing.assert_allclose(got, want, rtol=RATES_RTOL)
    solver, field = uniform_pair(backend_name, grid, zeros)
    want = abs((solver.k / 2 * ABSORBING).imag)
    got = solver._real_space_rates(field)["loss"]
    np.testing.assert_allclose(got, want, rtol=RATES_RTOL)


# Batch axes of the pairs' field, and each simulation's share of the potential.
BATCH = (len(MEMBER_AMPLITUDES),)
PAIR_BATCHES = {
    "one pair": ((), np.ones(())),
    "shared": (BATCH, np.ones(())),
    "per pair": (BATCH, np.array(MEMBER_AMPLITUDES)),
}


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("held", [0, 1])
@pytest.mark.parametrize("batch", PAIR_BATCHES)
def test_each_component_turns_at_its_own_potential(backend_name, held, batch):
    """Components on opposite halves: the rate is ``k_i V_i / 2`` of the one with a V."""
    lead, shares = PAIR_BATCHES[batch]
    left = np.zeros((N, N))
    left[:, : N // 2] = 1
    halves = np.stack([left, 1 - left])
    V = np.multiply.outer(shares, SIGNED_V * halves[held])
    potentials = [np.zeros_like(V), np.zeros_like(V)]
    potentials[held] = V
    solver = make(CNLSE, backend_name, n=N, window=WINDOW, L=L, alpha=0.0, V=None)
    solver.alpha2 = 0.0
    solver.k2 = 2 * solver.k
    solver.set_medium(*potentials)
    field = np.broadcast_to(halves, (*lead, *halves.shape)).astype(np.complex64)
    solver, field = ready(solver, field)
    want = (solver.k, solver.k2)[held] / 2 * SIGNED_V * np.mean(shares)
    got = solver._real_space_rates(field)["potential"]
    np.testing.assert_allclose(got, want, rtol=RATES_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_rk4_steps_the_same_whichever_component_absorbs(backend_name):
    """With the same scaled absorption in either component, the RK4 step is one."""
    zeros = np.zeros((N, N))
    steps = []
    for first in (True, False):
        solver, field = uniform_pair(backend_name, None, None)
        k = solver.k if first else solver.k2
        grid = np.full((N, N), 2 / k * ABSORPTION * 1j)
        solver.set_medium(*((grid, zeros) if first else (zeros, grid)))
        solver, field = ready(solver, np.ones((2, N, N), dtype=np.complex64))
        steps.append(solver._default_delta_z(field, Method.RK4))
    np.testing.assert_allclose(steps[0], steps[1], rtol=STEP_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_grid_isat_rates_at_its_largest_value(backend_name):
    """One Isat per simulation bounds the rate: the grid's largest, not its first.

    Isat is ISAT but at one corner, where the beam is dark: the rate is ISAT's.
    """
    isat = np.full(grid_shape(NLSE), ISAT)
    isat[0, 0] = ISAT / 1e4
    solver = make(NLSE, backend_name, n=N, window=WINDOW, L=L, Isat=isat)
    solver, field = ready(solver, one_field(NLSE))
    uniform, uniform_field = prepared(NLSE, backend_name)
    got = solver._real_space_rates(field)["interaction"]
    want = uniform._real_space_rates(uniform_field)["interaction"]
    assert got == pytest.approx(want, rel=RATES_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_interaction_peak_is_the_pointwise_maximum(backend_name):
    """f(max I) per simulation is numpy's max over the grid of f(I), f increasing."""
    solver, field = batched(backend_name, "Isat")
    w = np.abs(np.asarray(solver._backend.to_numpy(field)).astype(np.complex128)) ** 2
    g = np.abs(solver._as_host_array(solver._constant("_g")))
    Isat = solver._as_host_array(solver._constant("_Isat_conv"))
    want = np.max(g * w / (1 + w / Isat), axis=(-2, -1))
    got = np.reshape(solver._interaction_peaks(field), -1)
    np.testing.assert_allclose(got, want, rtol=RATES_RTOL)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=lambda c: c.__name__)
def test_a_host_field_rates_as_the_device_field(backend_name, cls):
    """The peaks take a field on the host as the same field where the run keeps it."""
    solver, field = prepared(cls, backend_name)
    host = np.asarray(solver._backend.to_numpy(field))
    for probe in (solver._max_interaction_rate, solver._rk4_max_dz):
        assert probe(host) == probe(field), f"{probe.__name__} on {backend_name}"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_coupled_rates_take_one_reduction(monkeypatch, backend_name):
    """The base class's own reduction runs only for an empty field, whose rates are 0."""
    solver, field = prepared(CNLSE, backend_name)
    kernels = solver._backend.kernels
    reduction = mock.Mock(wraps=kernels.intensity_moments)
    monkeypatch.setattr(kernels, "intensity_moments", reduction)
    rates = solver._real_space_rates(field)
    assert reduction.call_count == 1
    empty = solver._real_space_rates(field * 0)
    assert set(rates) == set(empty) == {"potential", "interaction", "loss", "peak"}
    assert rates["interaction"] > 0
    assert empty["interaction"] == empty["peak"] == empty["potential"] == 0


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_rates_before_the_transforms_are_planned_plan_their_own(backend_name):
    """It uses the plan the run already has, and may be asked before there is one."""
    solver, field = prepared(NLSE, backend_name)
    planned = solver._energy_rates(field)
    solver.plans = None
    rates = solver._energy_rates(field)
    assert set(rates) == {"kinetic", "potential", "interaction", "loss", "peak"}
    assert worst_disagreement(rates, planned) < RATES_RTOL, (
        f"{backend_name}: {rates} before planning, {planned} after"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    ("method", "splitting"),
    [
        (Method.SPLIT_STEP, Splitting.LIE),
        (Method.RK4, Splitting.LIE),
        (Method.SPLIT_STEP, Splitting.YOSHIDA),
    ],
)
@pytest.mark.parametrize("delta_z", [None, CALL_DISTANCE / 4], ids=["default", "given"])
def test_a_call_reduces_the_rates_once(backend_name, cls, method, splitting, delta_z):
    """The field does not change before the run starts, so neither do its rates.

    The default step, the method's cap and Yoshida's span all read them. Each
    used to reduce them again, and on the coupled solver every reduction
    brings the whole field back to the host.
    """
    solver, field = prepared(cls, backend_name)
    host_field = np.asarray(solver._backend.to_numpy(field))
    with (
        mock.patch.object(
            cls, "_real_space_rates", autospec=True, side_effect=cls._real_space_rates
        ) as rates,
        mock.patch.object(
            cls, "_kinetic_rate", autospec=True, side_effect=cls._kinetic_rate
        ) as kinetic,
        warnings.catch_warnings(),
    ):
        # Yoshida in single precision warns that it is not worth it.
        warnings.simplefilter("ignore")
        solver.out_field(
            host_field,
            CALL_DISTANCE,
            delta_z=delta_z,
            method=method,
            splitting=splitting,
            verbose=False,
        )
    assert rates.call_count == 1, (
        f"{cls.__name__} {method}/{splitting} on {backend_name} reduced the "
        f"rates {rates.call_count} times in one call"
    )
    # RK4's limits alone read the kinetic rate, which costs a transform.
    assert kinetic.call_count == (1 if method is Method.RK4 else 0), (
        f"{cls.__name__} {method}/{splitting} on {backend_name} took the "
        f"kinetic rate {kinetic.call_count} times in one call"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_adapt_delta_z_reduces_the_field_once(backend_name):
    """The peak and the step's ceilings come from one pass over the field.

    Args:
        backend_name (str): Backend to run on.
    """
    simu, field = prepared(NLSE, backend_name, signed_potential(NLSE))
    simu._current_delta_z = L / 100
    with (
        mock.patch.object(
            NLSE, "_field_moments", autospec=True, side_effect=NLSE._field_moments
        ) as reductions,
        mock.patch.object(
            NLSE,
            "_interaction_peaks",
            autospec=True,
            side_effect=NLSE._interaction_peaks,
        ) as peaks,
    ):
        assert adapt_delta_z(simu, field, 0.0, 0, 1, []) is not None
    assert reductions.call_count == 1
    assert peaks.call_count == 0


def assert_reduced_alike(simu, field):
    """``_peak_and_rates`` is the two reductions it replaces, to the bit."""
    apart = simu._max_interaction_rate(field), simu._real_space_rates(field)
    assert simu._peak_and_rates(field) == apart


@pytest.mark.parametrize("batch", [False, True], ids=["one", "batch"])
@pytest.mark.parametrize("cls", [NLSE, CNLSE])
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_peak_and_rates_are_those_reduced_apart(backend_name, cls, batch):
    """One simulation and a batch of ``n2``.

    Args:
        backend_name (str): Backend to run on.
        cls (type): Solver class.
        batch (bool): Whether ``n2`` carries a batch axis.
    """
    if batch:
        assert_reduced_alike(*batched(backend_name, "n2", cls))
    else:
        assert_reduced_alike(*prepared(cls, backend_name))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_peak_leaves_out_the_chi_table_s_phase(backend_name):
    """With a chi(I) table too, whose phase only the rates' ``peak`` holds.

    Args:
        backend_name (str): Backend to run on.
    """
    simu, field = prepared(NLSE, backend_name)
    chi = np.full(2, 1e-6 + 0j)
    simu.chi = ChiTable(
        ln_intensity_min=0.0, ln_step=1.0, chi=chi, chi_zero=np.array(1e-6 + 0j)
    )
    assert_reduced_alike(simu, field)
    peak, rates = simu._peak_and_rates(field)
    assert rates["peak"] > peak
