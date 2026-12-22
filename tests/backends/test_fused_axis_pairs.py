"""Coupled pairs in the fused-axis passes, on CUPY and on OpenCL.

Their closed forms, the backend's own FFT path's answer, their batches and joins:
CNLSE's pairs and DDGPE's, driven or not. The segments are built on the host.
The stepper's contract (runs cut, closed, retargeted, opened twice) is tested
here for a lone field too.
"""

import dataclasses
import functools
import math
import warnings

import numpy as np
import pytest
from helpers import (
    CurvedExciton,
    CurvedOnGrid,
    set_curved_rk4,
    spy_open_segment,
    stub_tuner,
)
from NLSE import CNLSE, DDGPE, CNLSE_1d, Splitting
from NLSE.backends import fused_axis, get_backend, list_available_backends
from NLSE.backends.backend import Coupling, Drive, LinearStep, Method, Segment
from NLSE.kernels import fused_axis as fused_kernels

N = 256  # the shortest of LENGTHS
STEPS = 5
DZ = 1e-4  # m
MODE = (5, 9)  # (row, column) Fourier mode of the plane-wave field
KERR = 2e3  # g, rad per unit intensity per m: 1 rad over STEPS * DZ at |A| = 1
RABI = 2e3  # rad/m, a pair's Rabi frequency: it turns by 0.5 rad over STEPS * DZ
# A real potential's phase over STEPS * DZ, at most, in rad.
POTENTIAL_TURN = 1.0
ISAT_2 = 2.0  # |A|^2, a saturation intensity of the fields' order
# The Coupling's fields that are 0 in a vacuum.
COUPLED_ZEROS = ("alpha_half", "g", "g12", "g21", "omega")
# Closed forms, max error over max amplitude, after STEPS steps.
CLOSED_RTOL = 1e-5
# The passes against the backend's FFT path through out_field, relative L2.
FFT_PATH_RTOL = 5e-6
# Steps of the segment the stepper tests cut into runs, and a run opened and
# closed at each against one run, relative L2: each close splits a join.
CALLBACK_RUNS = 7
CALLBACK_RUNS_RTOL = 1e-5
RETARGET_AFTER = 3  # steps taken before a retarget
# Relative factors of a parameter across a sweep's members.
SWEEP_FACTORS = np.array([1.0, 1.5, 2.0])
MEMBERS = SWEEP_FACTORS.size
MEMBER_ROWS = SWEEP_FACTORS.reshape(-1, 1, 1, 1)  # over a batch of 2D pairs
NON_SQUARE = ((N, 4 * N), (4 * N, N))  # (NY, NX)
N2 = -1.6e-9  # m^2/W, the solvers' Kerr index
ISAT = 1e5  # W/m^2, the solvers' saturation intensity
WELL_DEPTH, WELL_WAIST = 1e-4, 2e-3  # 1, m
FAILED_RUNS = 3  # runs of a segment whose passes fail to build
RNG = np.random.default_rng(0)
SPLITTINGS = pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
AXES = pytest.mark.parametrize("axes", [1, 2])


def pytest_generate_tests(metafunc):
    """Run a test of the passes on each backend that may have them."""
    if "backend_name" in metafunc.fixturenames:
        metafunc.parametrize("backend_name", ["CUPY", "CL"])


@pytest.fixture
def gpu(backend_name, monkeypatch):
    """Yield each backend that has the passes, its tuner stood for."""
    if backend_name not in list_available_backends():
        pytest.skip(f"no {backend_name} here")
    backend = get_backend(backend_name)
    if backend._fused_axis is None:
        pytest.skip("the passes serve GPUs alone")
    stub_tuner(monkeypatch)
    return backend


@pytest.fixture
def no_failure(monkeypatch):
    """Fail the test where a fused-axis pass handed its step back."""
    monkeypatch.setattr(fused_axis, "_warn_fused_axis_failure", fail_on_hand_back)


def fail_on_hand_back(error, *_):
    """Refuse the hand-back of a pass that failed."""
    raise AssertionError(f"a fused-axis pass failed: {error}")


def random_field(shape):
    """Return a complex64 field of unit-variance entries."""
    values = RNG.standard_normal((2, *shape))
    return (values[0] + 1j * values[1]).astype(np.complex64)


def random_potential(shape):
    """Return a real potential that turns a field by at most POTENTIAL_TURN."""
    return RNG.uniform(0, POTENTIAL_TURN / (STEPS * DZ), shape).astype(np.float32)


def phases(shape):
    """Return complex64 unit phases, uniform in [0, 2 pi)."""
    return np.exp(1j * RNG.uniform(0, 2 * np.pi, shape)).astype(np.complex64)


def max_error(got, expected):
    """Largest difference over the largest expected amplitude."""
    return np.max(np.abs(got - expected)) / np.max(np.abs(expected))


def relative_l2(got, expected):
    """Relative L2 distance."""
    return np.linalg.norm(got - expected) / np.linalg.norm(expected)


def put(gpu, value):
    """Return a host array on the backend, a tuple's each, anything else as it is."""
    if isinstance(value, tuple):
        return tuple(put(gpu, v) for v in value)
    else:
        return gpu.from_numpy(value) if isinstance(value, np.ndarray) else value


def on_device(gpu, seg):
    """Return a host segment with its arrays on the backend, as a solver gives them."""
    steps = tuple(
        dataclasses.replace(
            step,
            linear=put(gpu, step.propagator),
            # a flat exciton's factor stays on the host
            factors=step.factors if is_flat(step) else put(gpu, step.factors),
        )
        for step in seg.linear()
    )
    pair = seg.coupling
    return dataclasses.replace(
        seg,
        field=put(gpu, seg.field),
        V_scaled=put(gpu, seg.V_scaled),
        coupling=None
        if pair is None
        else dataclasses.replace(pair, V_scaled=put(gpu, pair.V_scaled)),
        linear=lambda: steps,
    )


def is_flat(step):
    """Whether a sub-step is DDGPE's: the exciton's propagator one number."""
    return step.factors is not None and step.factors[-1] is None


def run(gpu, seg):
    """Return a host segment's field after its steps in the passes, on the host."""
    out = gpu.run_segment(on_device(gpu, seg))
    assert out is not None, "the segment was not served"
    return gpu.to_numpy(out)


def segment(field, second, axes, step, **changes):
    """Return a lossless, unsaturated coupled Segment of STEPS steps over a field.

    ``second`` holds the Coupling's fields that differ from a vacuum's.
    """
    vacuum = {**dict.fromkeys(COUPLED_ZEROS, 0.0), "Isat": np.inf, "V_scaled": None}
    base = Segment(
        field=field,
        n_steps=STEPS,
        delta_z=DZ,
        splitting=Splitting.LIE,
        merged=False,
        alpha_half=0.0,
        g=0.0,
        Isat=np.inf,
        V_scaled=None,
        linear=lambda: (step,),
        transform_axes=axes,
        coupling=Coupling(**{**vacuum, **second}),
    )
    return dataclasses.replace(base, **changes)


def pair_segment(planes, field, second, **changes):
    """Return a coupled segment, ``planes`` each component's P (1/N left out).

    Args:
        planes (tuple): Per component, a line's n phases, or a grid's (rows, cols).
        field (np.ndarray): ``(*batch, 2, [ny,] nx)``.
        second (dict): As ``segment``'s.
        **changes (Any): The Segment's fields, as ``segment`` takes them.
    """
    if isinstance(planes[0], tuple):
        full, factors = zip(*(increment(*plane) for plane in planes))
        step, axes = LinearStep(DZ, np.stack(full), True, factors), 2
    else:
        full = np.stack([(P.astype(complex) - 1) / P.size for P in planes])
        step, axes = LinearStep(DZ, full.astype(np.complex64), True, None), 1
    return segment(field, second, axes, step, **changes)


def increment(rows, cols):
    """Return (P - 1)/N, P = rows x cols, on the grid and in its factors.

    ``(r + u) s``, as ``NLSE._separable_factors`` gives it: ``r = (rows - 1)/N``,
    ``s = cols``, ``u = (1 - 1/cols)/N``, in complex128, then complex64.
    """
    n = rows.size * cols.size
    s = cols.astype(complex)
    r, u = (rows.astype(complex) - 1) / n, (1 - 1 / s) / n
    full = (r[:, None] + u[None, :]) * s[None, :]
    return full.astype(np.complex64), tuple(f.astype(np.complex64) for f in (r, s, u))


def still(axes):
    """Return a pair's identity propagators, for lines or for a grid."""
    ones = np.ones(N, np.complex64)
    return (ones, ones) if axes == 1 else ((ones, ones),) * 2


def fourier_mode():
    """Return the grid's Fourier mode MODE."""
    ky, kx = MODE
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(2j * np.pi * (ky * y + kx * x) / N).astype(np.complex64)


@SPLITTINGS
@AXES
def test_each_component_turns_by_its_own_propagator(axes, splitting, gpu):
    """Each component's Fourier mode gains the phase of its own propagator there."""
    ky, kx = MODE
    if axes == 1:
        wave = np.exp(2j * np.pi * kx * np.arange(N) / N).astype(np.complex64)
        planes = (phases(N), phases(N))
        turns = [P[kx] ** STEPS for P in planes]
    else:
        wave = fourier_mode()
        planes = ((phases(N), phases(N)), (phases(N), phases(N)))
        turns = [(r[ky] * c[kx]) ** STEPS for r, c in planes]
    field = np.stack([wave, 2 * wave])
    out = run(gpu, pair_segment(planes, field, {}, splitting=splitting))
    expected = np.stack([f * t for f, t in zip(field, turns, strict=True)])
    assert max_error(out, expected) < CLOSED_RTOL


@SPLITTINGS
@AXES
def test_a_pair_turns_by_both_intensities_and_its_own_potential(axes, splitting, gpu):
    """Without dispersion, component i turns by (sum_j gij Ij / (1 + sum Ij/Isj) + Vi) z.

    The four couplings, the two saturations and the two potentials all differ, so
    a constant read in another's place shows.
    """
    grid = (N,) * axes
    field = random_field((2, *grid))
    V1, V2 = random_potential(grid), random_potential(grid)
    g11, g12, g21, g22 = KERR * np.array([1.0, 0.5, -0.25, 0.75])
    Isat1, Isat2 = 2.0, 3.0
    second = {"g": g22, "g12": g12, "g21": g21, "Isat": Isat2, "V_scaled": V2}
    first = {"g": g11, "Isat": Isat1, "V_scaled": V1}
    seg = pair_segment(still(axes), field, second, splitting=splitting, **first)
    I1, I2 = np.abs(field.astype(complex)) ** 2
    sat = 1 / (1 + I1 / Isat1 + I2 / Isat2)
    turns = np.stack(
        [(g11 * I1 + g12 * I2) * sat + V1, (g21 * I1 + g22 * I2) * sat + V2]
    )
    expected = field * np.exp(1j * turns * STEPS * DZ)
    assert max_error(run(gpu, seg), expected) < CLOSED_RTOL


@SPLITTINGS
@AXES
def test_the_rabi_coupling_rotates_a_pair_by_half_omega_z(axes, splitting, gpu):
    """Without a medium or dispersion, a1 becomes a1 cos(t) - i a2 sin(t), t = omega z/2."""
    field = random_field((2, *(N,) * axes))
    seg = pair_segment(still(axes), field, {"omega": RABI}, splitting=splitting)
    t = RABI / 2 * STEPS * DZ
    expected = field * math.cos(t) - 1j * field[::-1] * math.sin(t)
    assert max_error(run(gpu, seg), expected) < CLOSED_RTOL


@SPLITTINGS
@AXES
def test_a_batch_of_pairs_steps_each_as_it_steps_alone(axes, splitting, gpu):
    """Each pair of a batch reads its own constants, rotation and potential."""
    grid = (N,) * axes
    field = random_field((MEMBERS, 2, *grid))
    factors = SWEEP_FACTORS.reshape((MEMBERS,) + (1,) * axes)
    planes = tuple(phases(N) if axes == 1 else (phases(N), phases(N)) for _ in range(2))
    shared, own = random_potential(grid), random_potential((MEMBERS, *grid))
    second = {"g12": KERR / 2, "g21": KERR / 4, "Isat": ISAT_2}
    batch = pair_segment(
        planes,
        field,
        {**second, "V_scaled": own, **swept(factors)},
        g=-KERR * factors,
        V_scaled=shared,
        splitting=splitting,
    )
    together = run(gpu, batch)
    for i, f in enumerate(map(float, SWEEP_FACTORS)):
        alone = pair_segment(
            planes,
            field[i],
            {**second, "V_scaled": own[i], **swept(f)},
            g=-KERR * f,
            V_scaled=shared,
            splitting=splitting,
        )
        assert np.array_equal(together[i], run(gpu, alone))


def swept(f):
    """Return the second component's constants a sweep's factor f scales."""
    return {"g": KERR * f, "alpha_half": 1e2 * f, "omega": RABI * f}


def polariton_segment(exciton, cavity, field, second, **changes):
    """Return a coupled segment whose first component's propagator is flat, as DDGPE's.

    Args:
        exciton (np.ndarray): The first component's phase a step, one or one per member.
        cavity (np.ndarray): The second's propagator, ``([members,] N, N)``, 1/N left out.
        field (np.ndarray): ``([members,] 2, N, N)``.
        second (dict): As ``segment``'s.
        **changes (Any): The Segment's fields, as ``segment`` takes them.
    """
    flat = np.reshape(exciton, (*cavity.shape[:-2], 1, 1))
    planes = np.stack([np.broadcast_to(flat, cavity.shape), cavity], axis=-3)
    full = ((planes - 1) / math.prod(cavity.shape[-2:])).astype(np.complex64)
    step = LinearStep(DZ, full, True, ((exciton - 1,), None))
    return segment(field, second, 2, step, **changes)


def random_drive(profiles, n_steps=STEPS):
    """Return a drive of random kicks of two profiles."""
    values = RNG.uniform(-1, 1, (2, 2 * n_steps, 2))
    halves = values[0] + 1j * values[1]
    opening, kicks = halves[0::2], halves[1::2].copy()
    kicks[:-1] += opening[1:]
    return Drive(profiles, opening, kicks, add=never_added)


def never_added(A, row):
    """Fail the test where a drive is added on the host's path."""
    raise AssertionError("the host path added the drive")


@pytest.mark.parametrize("driven", [False, True])
@SPLITTINGS
def test_a_polariton_pair_turns_and_is_driven_by_its_propagators(
    splitting, driven, gpu
):
    """The exciton turns by one phase, a cavity mode by its own, each kick added.

    A mode's amplitude follows a -> P a between kicks; the flat profile's, P's at
    zero frequency.
    """
    exciton, cavity, mode = phases(1), phases((N, N)), fourier_mode()
    drive = random_drive((mode, np.complex64(1))) if driven else None
    field = random_field((2, N, N))
    field[1] = 2 * mode
    seg = polariton_segment(
        exciton, cavity, field, {}, splitting=splitting, drive=drive
    )
    turns = cavity.astype(complex)[(MODE[0], 0), (MODE[1], 0)]
    amplitudes = np.array([2.0, 0.0], complex)
    if driven:
        amplitudes += drive.opening[0]
    for k in range(STEPS):
        amplitudes = turns * amplitudes + (drive.kicks[k] if driven else 0)
    expected = np.stack(
        [
            field[0] * complex(exciton[0]) ** STEPS,
            amplitudes[0] * mode + amplitudes[1],
        ]
    )
    assert max_error(run(gpu, seg), expected) < CLOSED_RTOL


@SPLITTINGS
def test_a_batch_of_polaritons_steps_each_as_it_steps_alone(splitting, gpu):
    """Each member reads its own propagators, potentials, constants and pump.

    The probe is one profile for all; the pump, one per member.
    """
    field = random_field((MEMBERS, 2, N, N))
    exciton, cavity = phases(MEMBERS), phases((MEMBERS, N, N))
    V1, V2 = random_potential((MEMBERS, N, N)), random_potential((MEMBERS, N, N))
    drive = random_drive((random_field((MEMBERS, N, N)), random_field((N, N))))
    pump, probe = drive.profiles
    factors = SWEEP_FACTORS.reshape(-1, 1, 1)
    batch = polariton_segment(
        exciton,
        cavity,
        field,
        {"V_scaled": V2, **swept(factors)},
        V_scaled=V1,
        drive=drive,
        splitting=splitting,
    )
    together = run(gpu, batch)
    for i, f in enumerate(map(float, SWEEP_FACTORS)):
        alone = polariton_segment(
            exciton[i : i + 1],
            cavity[i],
            field[i],
            {"V_scaled": V2[i], **swept(f)},
            V_scaled=V1[i],
            drive=dataclasses.replace(drive, profiles=(pump[i], probe)),
            splitting=splitting,
        )
        assert np.array_equal(together[i], run(gpu, alone))


def lossy_segment(kind, splitting, n_steps=CALLBACK_RUNS):
    """Return a lossy segment: a lone field, or a Rabi-coupled pair or polariton."""
    second = {"g12": KERR / 2, "alpha_half": 1e2, "omega": RABI}
    changes = {"g": KERR, "alpha_half": 2e2, "splitting": splitting, "n_steps": n_steps}
    match kind:
        case "a field":
            field = random_field((N, N))
            full, factors = increment(phases(N), phases(N))
            step = LinearStep(DZ, full, True, factors)
            return segment(field, {}, 2, step, coupling=None, **changes)
        case "lines":
            planes, field = (phases(N), phases(N)), random_field((2, N))
            return pair_segment(planes, field, second, **changes)
        case "a pair":
            field = random_field((2, N, N))
            planes = tuple((phases(N), phases(N)) for _ in range(2))
            return pair_segment(planes, field, second, **changes)
        case "driven" | "a polariton":
            field = random_field((2, N, N))
            if kind == "driven":
                drive = random_drive((fourier_mode(), np.complex64(1)), n_steps)
                changes["drive"] = drive
            return polariton_segment(
                phases(1), phases((N, N)), field, second, **changes
            )
        case _:
            raise ValueError(f"unknown kind {kind!r}")


KINDS = pytest.mark.parametrize(
    "kind", ["a field", "a pair", "lines", "a polariton", "driven"]
)


@KINDS
@SPLITTINGS
def test_runs_cut_at_their_joins_give_one_run(splitting, kind, gpu):
    """Runs left open between them take each step's own kick, as one run does."""
    seg = lossy_segment(kind, splitting)
    placed = on_device(gpu, seg)
    stepper = gpu.open_segment(placed)
    out = stepper.advance(placed.field, 1, opening=True, closing=False)
    out = stepper.advance(out, 4, opening=False, closing=False)
    out = stepper.advance(out, 2, opening=False, closing=True)
    assert np.array_equal(gpu.to_numpy(out), run(gpu, seg))


@KINDS
@SPLITTINGS
def test_a_run_closed_at_each_step_matches_one_run(splitting, kind, gpu):
    """A run closed early takes back the next step's half kick, which its opening adds."""
    seg = lossy_segment(kind, splitting)
    placed = on_device(gpu, seg)
    stepper = gpu.open_segment(placed)
    out = placed.field
    for _ in range(CALLBACK_RUNS):
        out = stepper.advance(out, 1, opening=True, closing=True)
    assert relative_l2(gpu.to_numpy(out), run(gpu, seg)) < CALLBACK_RUNS_RTOL


@KINDS
def test_a_stepper_refuses_a_second_open(kind, gpu):
    """A run cannot open on a stepper whose run is open."""
    placed = on_device(gpu, lossy_segment(kind, Splitting.LIE))
    stepper = gpu.open_segment(placed)
    out = stepper.advance(placed.field, 1, opening=True, closing=False)
    with pytest.raises(ValueError, match="opened twice"):
        stepper.advance(out, 1, opening=True, closing=False)


@pytest.mark.parametrize("taken", [0, RETARGET_AFTER])
@KINDS
def test_a_retargeted_stepper_matches_one_opened_on_the_new_step(kind, taken, gpu):
    """A retarget takes the new propagators and kicks with the step, at any point."""
    first = lossy_segment(kind, Splitting.STRANG)
    placed = on_device(gpu, first)
    stepper = gpu.open_segment(placed)
    field = placed.field
    if taken:
        field = stepper.advance(field, taken, opening=True, closing=True)
    other = lossy_segment(kind, Splitting.STRANG, STEPS)
    step = dataclasses.replace(other.linear()[0], delta_z=DZ / 2)
    second = dataclasses.replace(
        other, field=gpu.to_numpy(field), delta_z=DZ / 2, linear=lambda: (step,)
    )
    stepper.retarget(on_device(gpu, second))
    out = stepper.advance(field, STEPS, opening=True, closing=True)
    assert np.array_equal(gpu.to_numpy(out), run(gpu, second))


def declined_cases():
    """Return the coupled segments the passes hand back, each with why."""
    pair = random_field((2, N, N))
    flat = pair_segment(still(2), pair, {})
    return {
        # The coupled step's constants are one per pair.
        "a constant on the grid": pair_segment(
            still(2), pair, {"g12": np.full((N, N), KERR, np.float32)}
        ),
        "a complex potential": pair_segment(
            still(2), pair, {"V_scaled": np.ones((N, N), np.complex64)}
        ),
        "three components": dataclasses.replace(flat, field=random_field((3, N, N))),
        "RK4": dataclasses.replace(flat, method=Method.RK4),
        # as a coupled solver's own propagator that is not separable
        "no factors": with_step(flat, factors=None),
        "two members' excitons on one pair": with_step(
            flat, factors=((np.zeros(2),), None)
        ),
        # Only the polariton passes add a drive.
        "a driven pair of separable propagators": dataclasses.replace(
            flat, drive=random_drive((np.complex64(1), np.complex64(1)))
        ),
    }


def with_step(seg, **changes):
    """Return a segment with its one sub-step changed."""
    step = dataclasses.replace(seg.linear()[0], **changes)
    return dataclasses.replace(seg, linear=lambda: (step,))


DECLINED = (
    "a constant on the grid",
    "a complex potential",
    "three components",
    "RK4",
    "no factors",
    "two members' excitons on one pair",
    "a driven pair of separable propagators",
)


@pytest.mark.parametrize("case", DECLINED)
def test_what_the_passes_do_not_serve_is_handed_back(case, gpu):
    """Each pair the passes cannot step returns None, for the FFT path to step."""
    seg = declined_cases()[case]
    pair = seg.coupling
    placed = on_device(gpu, seg)
    if isinstance(pair.g12, np.ndarray):
        coupling = dataclasses.replace(placed.coupling, g12=put(gpu, pair.g12))
        placed = dataclasses.replace(placed, coupling=coupling)
    assert gpu.run_segment(placed) is None


def refuse_build(passes, name, defines, *, attempts):
    """Stand for a driver that refuses every kernel, noting which were asked."""
    attempts.append((name, *defines.items()))
    raise RuntimeError(f"no build of {name}")


@pytest.mark.parametrize("kind", ["a pair", "a polariton"])
def test_a_pass_that_does_not_build_is_asked_once(kind, gpu, monkeypatch):
    """The runs then go to the FFT path, warned about once."""
    attempts = []
    if gpu.name == "CUPY":
        from NLSE.kernels import cupy_fused_axis

        passes = cupy_fused_axis.FusedAxisKernels
        monkeypatch.setattr(cupy_fused_axis, "_KERNELS", {})
    else:
        from NLSE.kernels import cl_fused_axis

        passes = cl_fused_axis.OpenCLPasses
        monkeypatch.setattr(gpu, "_fused_axis", type(gpu._fused_axis)(gpu))
    refusing = functools.partialmethod(refuse_build, attempts=attempts)
    monkeypatch.setattr(passes, "_build", refusing)
    monkeypatch.setattr(fused_axis, "_WARNED", set())
    seg = on_device(gpu, lossy_segment(kind, Splitting.LIE))
    with pytest.warns(UserWarning, match="fused-axis passes failed"):
        assert gpu.run_segment(seg) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(FAILED_RUNS):
            assert gpu.run_segment(seg) is None
    assert attempts
    assert len(attempts) == len(set(attempts)), attempts


def solver_runs(gpu, make_solver, field, splitting, monkeypatch, **options):
    """Return the passes' field and the FFT path's, the passes checked taken.

    ``options`` holds what out_field takes besides.
    """
    taken, results = [], []
    serve = type(gpu).open_segment
    for hook in (
        functools.partialmethod(spy_open_segment, serve=serve, taken=taken),
        hand_back,
    ):
        monkeypatch.setattr(type(gpu), "open_segment", hook)
        out = make_solver(gpu.name).out_field(
            field, STEPS * DZ, delta_z=DZ, splitting=splitting, verbose=False, **options
        )
        results.append(np.asarray(gpu.to_numpy(out)))
    assert taken and all(taken), "the passes did not step it"
    return results


def hand_back(backend, seg):
    """Decline every segment: the FFT path steps it."""
    return None


def polariton_solver(
    backend, grid=(N, N), well_depth=0.0, gamma2=None, cls=DDGPE, **medium
):
    """Return DDGPE in units that turn it by about 1 rad over STEPS * DZ."""
    simu = cls(
        power=1,
        window=N,
        T=STEPS * DZ,
        omega_exc=1.5 * KERR,
        omega_cav=KERR,
        k_z=1.0,
        NX=grid[1],
        NY=grid[0],
        backend=backend,
        **{"gamma": 0.0, "g": KERR, "omega": RABI, "detuning": 0.0, **medium},
    )
    if gamma2 is not None:
        simu.gamma2 = gamma2
    if np.any(well_depth):
        r2 = simu.XX**2 + simu.YY**2
        simu.V = (-well_depth * np.exp(-r2 / (N / 8) ** 2)).astype(np.float32)
    return simu


def polariton_field(simu):
    """Return an exciton and a cavity of unlike shapes, so one stepped as the other shows."""
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / (N / 6) ** 2)
    return np.stack([beam, beam**2 * np.exp(0.3j * simu.X)]).astype(np.complex64)


def pump_and_probe(simu):
    """Return laser_excitation's arguments, every sample of both in use."""
    beam = np.exp(-(simu.XX**2 + simu.YY**2) / (N / 5) ** 2)
    pump = (KERR * beam).astype(np.complex64)
    probe = (KERR / 2 * beam * np.exp(0.2j * simu.X)).astype(np.complex64)
    t = np.arange(STEPS + 1)
    return pump, np.exp(-0.3j * t), probe, np.where(t == 1, 0.0, 1.0 + t)


def own_excitation(simu, A, t, i, *args):
    """Drive as laser_excitation does, by a callback the passes cannot hold."""
    return DDGPE.laser_excitation(simu, A, t, i, *args)


# DDGPE runs the passes serve, by case: what ``polariton_solver`` takes.
POLARITON_RUNS = {
    "bare": {"omega": 0.0},
    "Rabi": {},
    "everything": {"gamma": 200.0, "gamma2": 50.0, "g12": KERR / 4, "Isat": 3.0}
    | {"well_depth": KERR},
    "wide": {"grid": NON_SQUARE[0]},
    "tall": {"grid": NON_SQUARE[1]},
    "a sweep": {"g": KERR * MEMBER_ROWS, "gamma": 100.0 * MEMBER_ROWS},
    "a detuning sweep": {"detuning": KERR * MEMBER_ROWS},
    "a potential sweep": {"well_depth": KERR * SWEEP_FACTORS.reshape(-1, 1, 1)},
}


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.parametrize("excitation", [None, own_excitation], ids=["drive", "own"])
@pytest.mark.parametrize("case", POLARITON_RUNS)
def test_a_driven_polariton_run_matches_the_fft_path(
    case, excitation, splitting, gpu, no_failure, monkeypatch
):
    """DDGPE in the passes gives the FFT path's field, its drive in the joins or not."""
    make_solver = functools.partial(polariton_solver, **POLARITON_RUNS[case])
    simu = make_solver(gpu.name)
    field = polariton_field(simu)
    if "sweep" in case:
        field = np.stack([field] * MEMBERS)
    passes, fft = solver_runs(
        gpu,
        make_solver,
        field,
        splitting,
        monkeypatch,
        laser_excitation=excitation,
        callback_args=[pump_and_probe(simu)],
    )
    assert relative_l2(passes, fft) < FFT_PATH_RTOL


# Profiles of other shapes than the grid's, by name: the batch, what of the grid's
# pump they keep, and whether they are on the device.
SHAPED_PUMPS = {
    "leading ones": ((), lambda p: p[None, None], False),
    "a row": ((), lambda p: p[N // 2], False),
    "a row a member": (
        (3,),
        lambda p: np.stack([p[N // 2 + k] for k in range(3)])[:, None],
        False,
    ),
    "a device grid behind 1": ((), lambda p: p[None], True),
    "a device row": ((), lambda p: p[N // 2], True),
    "a device column": ((), lambda p: np.ascontiguousarray(p[:, N // 2, None]), True),
}


@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("case", SHAPED_PUMPS)
def test_a_shaped_pump_matches_the_fft_path(case, gpu, no_failure, monkeypatch):
    """A pump and probe that only broadcast to the field drive the passes too."""
    batch, shaped, device = SHAPED_PUMPS[case]
    simu = polariton_solver(gpu.name)
    field = np.broadcast_to(polariton_field(simu), (*batch, 2, N, N)).copy()
    pump, pump_t, probe, probe_t = pump_and_probe(simu)
    pump, probe = shaped(pump), shaped(probe)
    if device:
        pump, probe = gpu.from_numpy(pump), gpu.from_numpy(probe)
    passes, fft = solver_runs(
        gpu,
        polariton_solver,
        field,
        Splitting.STRANG,
        monkeypatch,
        laser_excitation=None,
        callback_args=[(pump, pump_t, probe, probe_t)],
    )
    assert relative_l2(passes, fft) < FFT_PATH_RTOL


def curved_rk4_solver(backend):
    """Return DDGPE with a curved _compute_propagator_rk4 set on the instance."""
    return set_curved_rk4(polariton_solver(backend))


# Solvers whose exciton disperses, by what was overridden.
DISPERSING_EXCITONS = {
    "branches": functools.partial(polariton_solver, cls=CurvedExciton),
    "operator on grid": functools.partial(polariton_solver, cls=CurvedOnGrid),
    "instance rk4": curved_rk4_solver,
}


@pytest.mark.parametrize("case", [None, *DISPERSING_EXCITONS])
def test_only_a_flat_exciton_is_said_to_be_flat(case, gpu):
    """A solver whose exciton disperses says nothing of a flat one."""
    make_solver = DISPERSING_EXCITONS.get(case, polariton_solver)
    simu = make_solver(gpu.name)
    step = simu._built_step(np.dtype(np.complex64), DZ)
    assert (simu._linear_step(step, DZ, N).factors is None) == (case is not None)


@pytest.mark.parametrize("case", ["operator on grid", "instance rk4"])
def test_a_dispersing_exciton_keeps_its_dispersion(case, gpu, monkeypatch):
    """With the passes allowed, a curved exciton gives the CPU's complex128 field."""
    make_solver = DISPERSING_EXCITONS[case]
    taken = []
    spy = functools.partialmethod(
        spy_open_segment, serve=type(gpu).open_segment, taken=taken
    )
    monkeypatch.setattr(type(gpu), "open_segment", spy)
    simu = make_solver(gpu.name)
    field = polariton_field(simu)
    args = {"delta_z": DZ, "splitting": Splitting.LIE, "verbose": False}
    args |= {"laser_excitation": None, "callback_args": [pump_and_probe(simu)]}
    got = gpu.to_numpy(simu.out_field(field, STEPS * DZ, **args))
    reference = make_solver("CPU").out_field(
        field.astype(np.complex128), STEPS * DZ, **args
    )
    assert relative_l2(got, reference) < FFT_PATH_RTOL
    assert taken and not any(taken), f"passes taken: {taken}"


def pair_solver(backend, axes=2, grid=(N, N), wells=False, **medium):
    """Return CNLSE or CNLSE_1d, with a well per component where asked."""
    shape = {"NX": grid[1]} if axes == 1 else {"NX": grid[1], "NY": grid[0]}
    omega = medium.pop("omega", None)
    alpha2 = medium.pop("alpha2", None)
    simu = (CNLSE_1d if axes == 1 else CNLSE)(
        power=1.05,
        window=8e-3,
        V=None,
        L=10e-3,
        omega=omega,
        backend=backend,
        **shape,
        **{"alpha": 0.0, "n2": N2, "n12": N2 / 2, "Isat": ISAT, **medium},
    )
    simu.k2 = 1.1 * simu.k  # each component its own dispersion
    if alpha2 is not None:
        simu.alpha2 = alpha2
    if wells:
        r2 = radius_squared(simu, axes)
        well = -WELL_DEPTH * np.exp(-r2 / WELL_WAIST**2)
        simu.V = well.astype(np.float32)
        simu.V2 = -simu.V / 2
    return simu


def radius_squared(simu, axes):
    """Return the squared distance to the centre of a solver's grid, or line."""
    return simu.X**2 if axes == 1 else simu.XX**2 + simu.YY**2


# Pairs the passes serve, by case: what ``pair_solver`` takes.
PAIR_RUNS = {
    "bare": {},
    "Rabi": {"omega": RABI},
    "everything": {"alpha": 20.0, "alpha2": 5.0, "omega": RABI, "wells": True},
    "wide": {"grid": NON_SQUARE[0], "omega": RABI},
    "tall": {"grid": NON_SQUARE[1], "omega": RABI},
    "a sweep": {"n2": N2 * MEMBER_ROWS, "alpha": 20.0 * MEMBER_ROWS, "omega": RABI},
    "lines": {"axes": 1, "alpha": 20.0, "omega": RABI, "wells": True},
}


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize(
    "splitting", [Splitting.LIE, Splitting.STRANG, Splitting.YOSHIDA]
)
@pytest.mark.parametrize("case", PAIR_RUNS)
def test_a_coupled_run_matches_the_fft_path(
    case, splitting, gpu, no_failure, monkeypatch
):
    """CNLSE in the passes gives the FFT path's field, within float32 round-off."""
    make_solver = functools.partial(pair_solver, **PAIR_RUNS[case])
    simu = make_solver(gpu.name)
    r2 = radius_squared(simu, PAIR_RUNS[case].get("axes", 2))
    beam = np.exp(-r2 / 2e-3**2)
    # components of unlike shapes, so one stepped as the other shows
    field = np.stack([beam, beam**2 * np.exp(2e3j * simu.X)]).astype(np.complex64)
    if case == "a sweep":
        field = np.stack([field] * MEMBERS)
    passes, fft = solver_runs(gpu, make_solver, field, splitting, monkeypatch)
    assert relative_l2(passes, fft) < FFT_PATH_RTOL


def noted_kernel(passes, name, *, kernel, builds, **defines):
    """Return the passes' kernel, noting the terms of a medium's build."""
    if "HAS_LOSS_" in defines:
        builds.add((defines["HAS_LOSS_"], defines["HAS_SAT_"]))
    return kernel(passes, name, **defines)


def full_terms(alpha, Isat):
    """Stand for medium_terms: both terms, whatever the medium's constants."""
    return fused_kernels.MediumTerms()


# A pair's medium, and the (loss, saturation) of its build.
BARE_PAIRS = {
    "lossless": ({}, (0, 1)),
    "unsaturated": ({"alpha": 20.0, "Isat": np.inf}, (1, 0)),
    "neither": ({"Isat": np.inf}, (0, 0)),
}


@pytest.mark.parametrize("wells", [False, True], ids=["no V", "V"])
@pytest.mark.parametrize("medium", BARE_PAIRS)
@SPLITTINGS
def test_a_pair_s_build_without_a_term_gives_the_full_build_s_field(
    splitting, medium, wells, gpu, no_failure, monkeypatch
):
    """A term left out of the build is one that changes nothing."""
    changes, terms = BARE_PAIRS[medium]
    make_solver = functools.partial(pair_solver, wells=wells, omega=RABI, **changes)
    r2 = radius_squared(make_solver(gpu.name), 2)
    beam = np.exp(-r2 / 2e-3**2)
    field = np.stack([beam, beam**2]).astype(np.complex64)
    builds = set()
    noted = functools.partialmethod(
        noted_kernel, kernel=fused_kernels.FusedAxisPasses._kernel, builds=builds
    )
    monkeypatch.setattr(fused_kernels.FusedAxisPasses, "_kernel", noted)
    outs = []
    for expected in (terms, (1, 1)):
        simu = make_solver(gpu.name)
        out = simu.out_field(
            field,
            STEPS * DZ,
            delta_z=DZ,
            splitting=splitting,
            plot=False,
            verbose=False,
        )
        outs.append(np.asarray(gpu.to_numpy(out)))
        assert builds == {expected}
        builds.clear()
        monkeypatch.setattr(fused_kernels, "medium_terms", full_terms)
    assert relative_l2(*outs) < FFT_PATH_RTOL
