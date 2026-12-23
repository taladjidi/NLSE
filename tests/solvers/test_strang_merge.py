"""Tests for merging the half steps of consecutive Strang steps."""

import functools

import numpy as np
import pytest
from helpers import AVAILABLE_BACKENDS, make
from NLSE import CNLSE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d, Splitting
from scipy.constants import c

N = 64
L = 1e-3
WAIST = 2.23e-3
WINDOW = 4 * WAIST
# Relative. The coupled runs: merged against stepped, at most 6e-7 apart
# on the CPU. One half step's loss left out is alpha dz / 4 = 2.5e-4.
COUPLED_TOLERANCE = 1e-5
COUPLED_STEPS = 20
# Loss of the first component (1/m), and the second one's over it: unequal, so
# that a component losing at the other's rate shows.
COUPLED_ALPHA = 20
COUPLED_LOSS_RATIO = 0.35
# Each component's loss over COUPLED_ALPHA (COUPLED_LOSS_RATIO times it for the
# second), one per batch member: unequal, one gain, one lossless each.
BATCH_LOSS_1 = np.array([1, 0, -0.5]).reshape(3, 1, 1, 1)
BATCH_LOSS_2 = np.array([-1, 1, 0]).reshape(3, 1, 1, 1)
RABI = 1e3  # rad/m
# A potential well for both components, dimensionless.
COUPLED_POTENTIAL = 1e-4 * np.exp(
    -(np.linspace(-1, 1, N)[:, None] ** 2 + np.linspace(-1, 1, N) ** 2) / 0.1
).astype(np.float32)
# The 3D case: points per axis, steps over L, the pulse's window (s) and its
# 1/e half-width as a fraction of it, energy (J) and saturation (W/m^2) (about
# 5 rad at the peak over L: k*n2*I*L/(1 + I/Isat) with I = 6e5 W/m^2), and
# dispersion (s^2/m).
N_3D = 16
STEPS_3D = 20
WINDOW_T = 1e-12
PULSE_FRACTION = 6
ENERGY_3D = 1e-12
ISAT_3D = 1e6
D0 = 1e-26
# Relative. Merged and unmerged 3D runs are 2e-6 to 5e-6 apart in complex64
# (CPU, CL and MLX, measured 2026-11-28); a wrong half step is 1e-2 and more.
MERGE_TOLERANCE_3D = 1e-4
# The batch over n2 (m^2/W, one per member) and its whole steps over L.
N2_BATCH = np.linspace(-1.6e-9, -1e-10, 3).reshape(3, 1, 1)
N2_BATCH_STEPS = 10
# Relative. Merged and unmerged batches are 1e-6 to 2e-6 apart in complex64
# (CPU, CL and MLX, measured 2026-11-28), at up to 0.16 rad per step.
N2_BATCH_TOLERANCE = 1e-3
NL_LENGTH = 5 * WINDOW / N  # m, five grid steps
# A potential with an imaginary part (m^-1), which the merge cannot telescope.
COMPLEX_POTENTIAL = (np.ones((N, N)) * 1e-3 + 1j * np.ones((N, N)) * 1e-4).astype(
    np.complex64
)


def beam(coupled=False, dtype=np.complex64):
    """Return a Gaussian beam, two components if coupled."""
    x = np.linspace(-WINDOW / 2, WINDOW / 2, N)
    X, Y = np.meshgrid(x, x)
    single = np.exp(-(X**2 + Y**2) / WAIST**2)
    if coupled:
        return np.stack([single, np.exp(-(X**2 + Y**2) / (WAIST / 3) ** 2)]).astype(
            dtype
        )
    return single.astype(dtype)


def build(backend, cls=NLSE, **overrides):
    """Return a lossless solver, which is what the merge needs."""
    params = {"alpha": 0, "window": WINDOW, "L": L, "Isat": 1e6}
    params.update(overrides)
    return make(cls, backend, n=N, **params)


def propagate(solver, phase=0.1):
    """Run one propagation at a step giving this phase, in Strang splitting."""
    A = beam()
    prepared, _ = solver._prepare_output_array(A.copy(), normalize=True)
    solver._precompute_step_constants(solver.V, np.complex64)
    rates = solver._energy_rates(prepared)
    delta_z = phase / (rates["potential"] + rates["interaction"])
    out = solver.out_field(
        A.copy(),
        L,
        delta_z=delta_z,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        method=Method.SPLIT_STEP,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_merging_does_not_change_the_answer(backend_name):
    """The merged run must agree with the unmerged one it stands for."""
    merged = propagate(build(backend_name))
    plain = build(backend_name)
    plain._lie_step_is_strang_body = False
    unmerged = propagate(plain)
    difference = np.max(np.abs(merged - unmerged)) / np.max(np.abs(unmerged))
    assert difference < 1e-3, (
        f"{backend_name}: merging changed the answer by {difference:.3e}, "
        f"which is more than the round-off it should cost"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_merging_keeps_the_accuracy_of_the_step_it_replaces(backend_name):
    """Merged and unmerged runs sit the same distance from a converged reference."""
    reference = propagate(build(backend_name), phase=2e-3).astype(np.complex128)

    def distance(solver):
        return float(
            np.linalg.norm(propagate(solver).astype(np.complex128) - reference)
            / np.linalg.norm(reference)
        )

    plain = build(backend_name)
    plain._lie_step_is_strang_body = False
    merged_error = distance(build(backend_name))
    plain_error = distance(plain)
    assert merged_error == pytest.approx(plain_error, rel=0.2), (
        f"{backend_name}: merged error {merged_error:.3e} against "
        f"{plain_error:.3e} unmerged -- the merge changed the method"
    )


def recorded_split_step(
    self,
    split_step,
    seen,
    A,
    A_sq,
    V,
    propagator,
    plans,
    delta_z,
    splitting=Splitting.LIE,
):
    """``_split_step``, its splitting appended to ``seen`` first."""
    seen.append(splitting)
    return split_step(self, A, A_sq, V, propagator, plans, delta_z, splitting)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_the_loop_body_becomes_a_lie_step(backend_name):
    """A merged run must actually take the cheaper body."""
    solver = build(backend_name)
    seen = []
    original = type(solver)._split_step
    type(solver)._split_step = functools.partialmethod(
        recorded_split_step, original, seen
    )
    try:
        propagate(solver)
    finally:
        type(solver)._split_step = original
    assert seen, "the solver never took a split step"
    assert seen.count(Splitting.LIE) > 1, (
        f"a merged run should take Lie steps between its two half steps; "
        f"the body ran {sorted(set(seen))}"
    )
    # The distance left over after the whole steps is covered outside the
    # bracket, so it is a Strang step of its own. There is at most one.
    assert seen.count(Splitting.STRANG) <= 1, (
        f"only the remainder may fall outside the merged run; "
        f"{seen.count(Splitting.STRANG)} steps did"
    )


def run_n2_batch(backend_name, merged, seen):
    """Run a Strang batch over ``n2``, its splittings appended to ``seen``."""
    solver = build(backend_name, n2=N2_BATCH)
    solver._lie_step_is_strang_body = merged
    # An instance attribute, so a backend's native segment steps aside.
    solver._split_step = functools.partial(
        recorded_split_step, solver, NLSE._split_step, seen
    )
    field = np.broadcast_to(beam(), (N2_BATCH.size, N, N)).copy()
    out = solver.out_field(
        field,
        L,
        delta_z=L / N2_BATCH_STEPS,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_batch_over_n2_merges_its_half_steps(backend_name):
    """An array ``n2`` takes the merged loop, as a scalar one does."""
    seen, seen_unmerged = [], []
    merged = run_n2_batch(backend_name, True, seen)
    unmerged = run_n2_batch(backend_name, False, seen_unmerged)
    assert seen.count(Splitting.LIE) > 1, (
        f"a batch over n2 should take Lie steps between its two half steps; "
        f"the body ran {sorted(set(seen))}"
    )
    assert Splitting.LIE not in seen_unmerged, "the reference run merged as well"
    difference = np.max(np.abs(merged - unmerged)) / np.max(np.abs(unmerged))
    assert difference < N2_BATCH_TOLERANCE, (
        f"{backend_name}: merging changed a batch over n2 by {difference:.3e}"
    )


@pytest.mark.parametrize(
    "reason,overrides",
    [
        ("a complex potential", {"V": COMPLEX_POTENTIAL}),
        ("a non-local saturable loss", {"nl_length": NL_LENGTH, "alpha": 20}),
        (
            "a non-local loss on the grid",
            {"nl_length": NL_LENGTH, "Isat": np.inf, "alpha": COMPLEX_POTENTIAL.real},
        ),
    ],
)
def test_the_merge_declines_where_it_is_not_exact(reason, overrides):
    """N(a) N(b) is N(a+b) only while N solves its own step exactly."""
    solver = build("CPU", **overrides)
    solver._precompute_step_constants(solver.V, np.complex64)
    assert not solver._merges_strang_halves(Splitting.STRANG), (
        f"the merge must decline with {reason}"
    )


def test_the_merge_is_taken_with_loss():
    """The merge is taken with loss, and costs nothing against the unmerged run."""
    solver = build("CPU", alpha=20)
    solver._precompute_step_constants(solver.V, np.complex64)
    assert solver._merges_strang_halves(Splitting.STRANG), (
        "a lossy Strang run should merge now that its half steps telescope"
    )

    merged = propagate(solver).astype(np.complex128)

    unmerged = build("CPU", alpha=20)
    unmerged._merges_strang_halves = lambda splitting: False
    separate = propagate(unmerged).astype(np.complex128)

    reference = propagate(build("CPU", alpha=20), phase=2e-3).astype(np.complex128)

    def distance(field):
        return float(np.linalg.norm(field - reference) / np.linalg.norm(reference))

    # Not bit-for-bit: each solved step carries its own O(u^5) truncation, and
    # a half plus a half is not the same rounding as a whole. Far below the
    # step error either way, which is what "costs nothing" has to mean.
    assert distance(merged) == pytest.approx(distance(separate), rel=0.05), (
        f"merging a lossy run should cost nothing: merged {distance(merged):.3e} "
        f"against separate {distance(separate):.3e}"
    )


def run_3d(backend, merged):
    """Run a Gaussian pulse over L on a lossy NLSE_3d in Strang splitting.

    Args:
        backend (str): Backend name.
        merged (bool): Whether the run may merge its half steps.

    Returns:
        tuple: The solver and the propagated field.
    """
    solver = make(
        NLSE_3d,
        backend,
        n=N_3D,
        NZ=N_3D,
        energy=ENERGY_3D,
        window=[WINDOW, WINDOW, WINDOW_T],
        D0=D0,
        vg=c,
        L=L,
        Isat=ISAT_3D,
    )
    solver._lie_step_is_strang_body = merged
    X, Y, T = np.meshgrid(solver.X, solver.Y, solver.T)
    duration = WINDOW_T / PULSE_FRACTION
    pulse = np.exp(-(X**2 + Y**2) / WAIST**2 - T**2 / duration**2)
    delta_z = L / STEPS_3D
    out = solver.out_field(
        pulse.astype(np.complex64),
        L,
        delta_z=delta_z,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
    )
    assert solver._current_delta_z == delta_z, "the solver lowered the step"
    return solver, np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_3d_run_merges_its_half_steps(backend_name):
    """NLSE_3d's ``omega`` is its frequency grid, not a Rabi coupling."""
    solver, merged = run_3d(backend_name, merged=True)
    assert solver._merges_strang_halves(Splitting.STRANG), (
        "NLSE_3d should merge its Strang half steps: it has no Rabi coupling"
    )
    _, unmerged = run_3d(backend_name, merged=False)
    difference = np.max(np.abs(merged - unmerged)) / np.max(np.abs(unmerged))
    assert 0 < difference < MERGE_TOLERANCE_3D, (
        f"{backend_name}: merging changed the 3D answer by {difference:.3e}: "
        f"more than the round-off it should cost, or 0 if the two runs were "
        f"the same one"
    )


def test_the_merge_declines_for_lie_splitting():
    """Lie splitting has no halves to merge."""
    solver = build("CPU")
    solver._precompute_step_constants(solver.V, np.complex64)
    assert not solver._merges_strang_halves(Splitting.LIE)


def no_callback(simu, A, z, i):
    """Do nothing: any callback keeps a run off the merged path."""


def run_coupled(backend_name, cls, callback, **overrides):
    """Return a two-component Strang run of a class, stepped under this callback."""
    solver = build(backend_name, cls=cls, symmetric=False, **overrides)
    solver.alpha2 = COUPLED_LOSS_RATIO * solver.alpha
    A = beam(coupled=True)
    A = A[:, N // 2].copy() if cls is CNLSE_1d else A
    out = solver.out_field(
        A,
        L,
        delta_z=L / COUPLED_STEPS,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        callback=callback,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [CNLSE, CNLSE_1d])
@pytest.mark.parametrize(
    "overrides",
    [
        {"alpha": 0},
        {"alpha": COUPLED_ALPHA},
        {"alpha": COUPLED_ALPHA, "V": COUPLED_POTENTIAL},
        {"alpha": COUPLED_ALPHA, "Isat": np.inf, "nl_length": NL_LENGTH},
    ],
    ids=["lossless", "lossy", "lossy with V", "lossy, non-local"],
)
def test_a_coupled_strang_run_merges_its_halves(backend_name, cls, overrides):
    """Merged halves keep the cross coupling and both losses, the run its answer."""
    if cls is CNLSE_1d and "V" in overrides:
        overrides = {**overrides, "V": COUPLED_POTENTIAL[N // 2]}
    solver = build(backend_name, cls=cls, **overrides)
    solver._precompute_step_constants(solver.V, np.complex64)
    assert solver._merges_strang_halves(Splitting.STRANG)
    stepped = run_coupled(backend_name, cls, no_callback, **overrides)
    merged = run_coupled(backend_name, cls, None, **overrides)
    difference = np.max(np.abs(merged - stepped)) / np.max(np.abs(stepped))
    assert difference < COUPLED_TOLERANCE, (
        f"{backend_name}: a merged coupled Strang run differs by {difference:.3e} "
        f"from the same run stepped under a callback"
    )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("cls", [NLSE, NLSE_1d])
@pytest.mark.parametrize(
    "overrides",
    [{"alpha": 0}, {"alpha": COUPLED_ALPHA, "Isat": np.inf}],
    ids=["saturable", "lossy"],
)
def test_a_non_local_strang_run_merges_its_halves(backend_name, cls, overrides):
    """A loss that scales the whole intensity leaves the run its answer merged."""
    field = beam() if cls is NLSE else beam()[N // 2].copy()
    runs = []
    for callback in (None, no_callback):
        solver = build(backend_name, cls=cls, nl_length=NL_LENGTH, **overrides)
        out = solver.out_field(
            field.copy(),
            L,
            delta_z=L / COUPLED_STEPS,
            verbose=False,
            plot=False,
            splitting=Splitting.STRANG,
            callback=callback,
        )
        assert solver._merges_strang_halves(Splitting.STRANG)
        runs.append(np.asarray(solver._backend.to_numpy(out)))
    merged, stepped = runs
    difference = np.max(np.abs(merged - stepped)) / np.max(np.abs(stepped))
    assert difference < COUPLED_TOLERANCE, (
        f"{backend_name}: a merged non-local Strang run differs by {difference:.3e} "
        f"from the same run stepped under a callback"
    )


def run_losses(backend_name, A, alpha, alpha2, callback):
    """Return a CNLSE Strang run of ``A`` with these two losses."""
    solver = build(backend_name, cls=CNLSE, symmetric=False, alpha=alpha)
    solver.alpha2 = alpha2
    solver._precompute_step_constants(solver.V, np.complex64)
    assert solver._merges_strang_halves(Splitting.STRANG)
    out = solver.out_field(
        A.copy(),
        L,
        delta_z=L / COUPLED_STEPS,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
        callback=callback,
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("callback", [None, no_callback], ids=["merged", "called back"])
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_coupled_batch_keeps_each_members_losses(backend_name, callback):
    """Each member of a batch, merged or not, is its own run, stepped under a callback."""
    alpha = COUPLED_ALPHA * BATCH_LOSS_1
    alpha2 = COUPLED_LOSS_RATIO * COUPLED_ALPHA * BATCH_LOSS_2
    A = beam(coupled=True)
    batch = np.stack([A] * len(alpha))
    stepped = run_losses(backend_name, batch, alpha, alpha2, callback)
    for k in range(len(alpha)):
        alone = run_losses(
            backend_name, A, alpha[k].item(), alpha2[k].item(), no_callback
        )
        difference = np.max(np.abs(stepped[k] - alone)) / np.max(np.abs(alone))
        assert difference < COUPLED_TOLERANCE, (
            f"{backend_name}: member {k} of a coupled batch differs by "
            f"{difference:.3e} from the same run alone"
        )


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_a_merged_coupled_run_takes_lie_steps(backend_name):
    """On the solver's own path, a merged coupled run's body is a Lie step."""
    solver = build(backend_name, cls=CNLSE, alpha=COUPLED_ALPHA)
    seen = []
    # An instance attribute, so a backend's native segment steps aside.
    solver._split_step = functools.partial(
        recorded_split_step, solver, CNLSE._split_step, seen
    )
    solver.out_field(
        beam(coupled=True),
        L,
        delta_z=L / COUPLED_STEPS,
        verbose=False,
        plot=False,
        splitting=Splitting.STRANG,
    )
    assert set(seen) == {Splitting.LIE}
    # CUPY calls the step to warm up and to capture it, then replays the graph.
    if backend_name != "CUPY":
        assert len(seen) >= COUPLED_STEPS - 1


@pytest.mark.parametrize(
    "omega,V2,merges",
    [(None, None, True), (0, None, True), (RABI, None, False), (None, "Im", False)],
)
def test_a_coupled_merge_declines_where_it_is_not_exact(omega, V2, merges):
    """A Rabi rotation stands between two halves; a complex V2 is applied frozen."""
    solver = build("CPU", cls=CNLSE, omega=omega)
    solver.V2 = None if V2 is None else COMPLEX_POTENTIAL
    solver._precompute_step_constants(solver.V, np.complex64)
    assert solver._merges_strang_halves(Splitting.STRANG) is merges


@pytest.mark.parametrize("I_sat2,merges", [(np.inf, True), (1e6, False)])
def test_a_coupled_non_local_merge_reads_the_second_loss(I_sat2, merges):
    """One component's saturable loss reshapes the intensity both smooth."""
    solver = build("CPU", cls=CNLSE, nl_length=NL_LENGTH, Isat=np.inf)
    solver.alpha2, solver.I_sat2 = 20, I_sat2
    solver._precompute_step_constants(solver.V, np.complex64)
    assert solver._merges_strang_halves(Splitting.STRANG) is merges


def run_rk4(backend_name, splitting):
    """Return an RK4 run of the solver's own step, asked for this splitting."""
    solver = build(backend_name)
    out = solver.out_field(
        beam(), L, verbose=False, plot=False, splitting=splitting, method=Method.RK4
    )
    return np.asarray(solver._backend.to_numpy(out))


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_an_rk4_run_ignores_the_splitting(backend_name):
    """RK4 does not split, so no half step may bracket its run."""
    assert np.array_equal(
        run_rk4(backend_name, Splitting.STRANG), run_rk4(backend_name, Splitting.LIE)
    )


def test_a_driven_solver_opts_out():
    """DDGPE's step drives and adds noise, so it is not such a product."""
    from NLSE import DDGPE

    assert not DDGPE._lie_step_is_strang_body
    assert NLSE._lie_step_is_strang_body
