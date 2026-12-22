"""What each step limit is for, checked against what it protects.

The limits live in NLSE/solvers/step_size.py and NLSE/solvers/nlse.py. Each
test below states the bound a run must keep, as a closed form or as a literal
with its reason, rather than reading the package's constant back.
"""

import functools

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make
from NLSE import CNLSE, NLSE, CNLSE_1d, NLSE_1d
from NLSE.backends.backend import Method, Splitting
from NLSE.solvers.chi_medium import ChiTable
from NLSE.solvers.nlse import YOSHIDA_SPAN
from NLSE.solvers.step_size import (
    SPLIT_STEP_PUMPED_PHASE_LIMIT,
    StepSize,
)

# A uniform field on this grid: nothing diffracts, so any size will do.
N = 16
# Components of a coupled field.
PAIR = 2
# Fields, or pairs, of a batched run.
BATCH_SIZE = 3
# 1/m, intensity loss: the loss ceiling, 2.5% of the intensity per step at most,
# is a step of 1e-5 m, far under every other limit at n2 = 0.
ALPHA = 2.5e3
# m, ten steps at that ceiling, so that the run is many steps of it.
LOSSY_LENGTH = 1e-4
# A real-space step takes out at most 2.5% of the intensity.
MAX_INTENSITY_LOST_PER_STEP = 0.025
# A step past the cap is lowered to this fraction of the limit, a margin under it:
# a design choice, the 0.9 the cap has used since commit c6449e4.
CAPPED_FRACTION = 0.9
# Times the limit the step a test asks for is: far past it, so it is capped.
PAST_THE_LIMIT = 10
# rad, the linear phase per step the shortest resolved wave may take without
# interaction: growth starts at pi (tests/physics/test_split_step_stability.py).
MAX_SHORTEST_WAVE_PHASE = 2.5
# Relative slack on a step compared with its closed form: float32 grids.
STEP_RTOL = 1e-6
# Index change, unitless, at the far end of a potential's ramp: a weak one.
WEAK_POTENTIAL = 1e-6
# A run of 229 steps of 9.4e-6 m, its distance written as a decimal: in floats
# distance / step is 229.00000000000003, and the leftover 4.6e-14 of a step.
WHOLE_STEPS = 229
STEP = 9.4e-6
ROUND_OFF_DISTANCE = 0.0021526
# A leftover of this fraction of a step is real propagation: the round-off of
# distance / step is ~1e-16, far under it.
REAL_LEFTOVER = 1e-6


def record_z(simu, A, z, i, steps):
    """Callback: record where each step ends."""
    steps.append(z)


def steps_of(simu, distance, **run):
    """Return the length of each step of a run of a uniform field.

    Args:
        simu (NLSE): The solver.
        distance (float): Distance to propagate, m.
        **run: Any other out_field keyword.

    Returns:
        np.ndarray: Each step's length in m, in order.
    """
    ends = []
    simu.out_field(
        np.ones((simu.NY, simu.NX), dtype=np.complex64),
        distance,
        verbose=False,
        plot=False,
        callback=record_z,
        callback_args=(ends,),
        **run,
    )
    return np.diff(ends, prepend=0.0)


def lossy_solver():
    """Return a lossy NLSE with no nonlinearity, so the loss sets the step."""
    return make(NLSE, n=N, alpha=ALPHA, n2=0.0)


def test_a_step_takes_out_at_most_2_5_percent_of_the_intensity():
    """A step asked for across the whole lossy run loses at most 2.5% per step.

    Passed by the caller: the default step, a phase per step, is at the ceiling.
    """
    simu = lossy_solver()
    with pytest.warns(UserWarning, match="Reducing"):
        steps = steps_of(simu, LOSSY_LENGTH, delta_z=LOSSY_LENGTH)
    lost = 1 - np.exp(-ALPHA * steps)
    assert np.max(lost) <= MAX_INTENSITY_LOST_PER_STEP, (
        f"a step of {np.max(steps):.3e} m takes out {np.max(lost):.2%} of the intensity"
    )


def test_a_step_past_a_limit_is_lowered_to_nine_tenths_of_it():
    """A step the caller passes past the limit becomes CAPPED_FRACTION of it."""
    simu = lossy_solver()
    limit = MAX_INTENSITY_LOST_PER_STEP / ALPHA
    with pytest.warns(UserWarning, match="Reducing"):
        steps = steps_of(simu, LOSSY_LENGTH, delta_z=PAST_THE_LIMIT * limit)
    assert steps[0] == pytest.approx(CAPPED_FRACTION * limit, rel=STEP_RTOL)


def test_the_shortest_wave_turns_by_at_most_2_5_radians_per_step():
    """A capped split step puts at most 2.5 rad of linear phase on the Nyquist wave."""
    simu = make(NLSE, n=N, alpha=0.0, n2=0.0)
    # Both axes at their Nyquist wavenumber pi / dx: the grid's largest K^2.
    rate = 2 * (np.pi / simu.delta_X) ** 2 / (2 * simu.k)
    distance = PAST_THE_LIMIT / rate
    simu.L = distance
    with pytest.warns(UserWarning, match="Reducing"):
        steps = steps_of(simu, distance, delta_z=distance)
    phase = rate * np.max(steps)
    assert phase <= MAX_SHORTEST_WAVE_PHASE, f"{phase:.3f} rad per step"


@pytest.mark.parametrize(
    "distance, expected",
    [
        (ROUND_OFF_DISTANCE, WHOLE_STEPS),
        ((WHOLE_STEPS + REAL_LEFTOVER) * STEP, WHOLE_STEPS + 1),
    ],
    ids=["round_off", "real_leftover"],
)
def test_a_leftover_is_a_step_unless_it_is_round_off(distance, expected):
    """The round-off of distance / step adds no step; a millionth of a step does."""
    simu = make(NLSE, n=N, alpha=0.0, n2=0.0, L=distance)
    assert len(steps_of(simu, distance, delta_z=STEP)) == expected


def counted_has_gain(calls: list, has_gain, simu, V_scaled, backward) -> bool:
    """Note the call, then answer as ``has_gain`` does."""
    calls.append(V_scaled)
    return has_gain(simu, V_scaled, backward)


def test_the_potential_is_searched_for_gain_once_per_potential(monkeypatch):
    """A step loop asks again and again; only another V is searched again."""
    calls = []
    counted = functools.partialmethod(
        functools.partial(counted_has_gain, calls, StepSize._has_gain)
    )
    simu = make(NLSE, n=N, alpha=0.0)
    absorbing = np.full((N, N), 1e-6j, dtype=np.complex64)
    simu._precompute_step_constants(absorbing, np.complex64)
    field = np.ones((N, N), dtype=np.complex64)
    monkeypatch.setattr(StepSize, "_has_gain", counted)

    for _ in range(3):
        simu._split_step_max_dz(field)
        simu._split_step_max_dz(field, backward=True)

    # Once forward, once backward.
    assert len(calls) == 2
    assert not simu._density_is_pumped()
    assert simu._density_is_pumped(backward=True)
    simu._precompute_step_constants(-absorbing, np.complex64)
    assert simu._density_is_pumped()
    assert not simu._density_is_pumped(backward=True)


def test_the_second_potential_alone_pumps_a_coupled_solver():
    """V2's gain counts while V absorbs."""
    simu = make(CNLSE_1d, n=N)
    absorbing = np.full(N, 1e-6j, dtype=np.complex64)
    simu.set_medium(absorbing, -absorbing)
    simu._precompute_step_constants(simu.V, np.complex64)

    assert simu._density_is_pumped()


def test_an_absorbing_chi_table_pumps_a_backward_run_only():
    """Im chi > 0 takes light out forward, so it puts it back going backward."""
    simu = make(NLSE, n=N)
    chi = np.full(2, 1e-6j)
    simu.chi = ChiTable(ln_intensity_min=0.0, ln_step=1.0, chi=chi, chi_zero=1e-6j)

    assert not simu._density_is_pumped()
    assert simu._density_is_pumped(backward=True)


@pytest.mark.filterwarnings("ignore:delta_z")
def test_a_backward_yoshida_step_counts_loss_as_gain():
    """The longest Yoshida sub-step stays under the pumped limit going backward."""
    simu = make(NLSE_1d, n=128, alpha=ALPHA, n2=0.0, L=1.0)
    field = np.ones(128, dtype=np.complex64)
    step = simu._settled_delta_z(field, 1.0, -1.0, Method.SPLIT_STEP, Splitting.YOSHIDA)
    dispersion = float(np.max(simu._max_dispersion_rate()))

    assert YOSHIDA_SPAN * abs(step) * dispersion <= SPLIT_STEP_PUMPED_PHASE_LIMIT


def _noting_download(seen, download, array):
    """Note an array's shape and dtype in seen, then download it."""
    seen.append((array.shape, array.dtype))
    return download(array)


@pytest.mark.parametrize(
    "backend", [name for name in AVAILABLE_BACKENDS if name != "CPU"]
)
@pytest.mark.parametrize("cls", [NLSE, CNLSE], ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    "batch, held",
    [((), ()), ((BATCH_SIZE,), ()), ((BATCH_SIZE,), (BATCH_SIZE,))],
    ids=["one", "shared V", "a V each"],
)
def test_a_real_potential_stays_on_the_device(batch, held, cls, backend, monkeypatch):
    """Split step, one or several fields or pairs: a real V's run downloads no real grid.

    RK4 runs, and a pair whose two potentials differ in shape, still download V.
    """
    V = np.linspace(0.0, WEAK_POTENTIAL, N * N, dtype=np.float64).reshape(N, N)
    simu = make(
        cls,
        backend,
        n=N,
        V=np.broadcast_to(V, (*held, N, N)).copy(),
        L=LOSSY_LENGTH,
    )
    seen = []
    noting = functools.partial(_noting_download, seen, simu._backend.to_numpy)
    monkeypatch.setattr(simu._backend, "to_numpy", noting)
    shape = (N, N) if cls is NLSE else (PAIR, N, N)
    field = np.ones((*batch, *shape), dtype=np.complex64)
    simu.out_field(field, LOSSY_LENGTH, delta_z=None)

    real = [
        shape
        for shape, dtype in seen
        if np.prod(shape) >= N * N and "complex" not in str(dtype)
    ]
    assert not real
