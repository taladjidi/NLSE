"""The step folded into the transforms: same answer, and actually folded."""

from functools import partial, partialmethod

import numpy as np
import pytest
from helpers import WAIST, gaussian, make
from NLSE import CNLSE, NLSE, Method, NLSE_1d, Splitting
from NLSE.backends import get_backend, list_available_backends
from NLSE.kernels.templating import (
    INCREMENT_SEPARABLE_CALLBACK,
    NONLINEAR_CALLBACK,
    SEPARABLE_CALLBACK,
    STORE_CALLBACKS,
)

pytestmark = pytest.mark.skipif(
    "CUPY" not in list_available_backends(),
    reason="folding the propagator into the transform is a CUPY path",
)

N = 64
HALVES = 2  # a "shape" refusal keeps the first half of each row
# Enough steps that execute_loop captures a CUDA graph and replays it, so the
# callback is exercised inside a graph and not only outside one.
STEPS = 5
DELTA_Z = 1e-4
STOP_AT_LAUNCH = 3  # a graph replay with two before it queued on the side stream
STOP_RUN_STEPS = 40  # steps a stopped run asks for: its loops reach the graph
POOL_RUNS = 5  # the first run fills the pool; the others must not add to it

# A potential on the grid, writing about 0.04 rad per step at k = 2 pi/780 nm:
# enough to tell a twin that drops it from one that reads it.
_AXIS = np.linspace(-2 * WAIST, 2 * WAIST, N, endpoint=False)
REAL_V = (
    1e-4 * np.exp(-(_AXIS[None, :] ** 2 + _AXIS[:, None] ** 2) / WAIST**2)
).astype(np.float32)
# Imaginary part of a complex potential against its real part: an absorbing
# one, which is also what stops Strang merging its halves.
ABSORPTION = 0.1
ABSORBING = 1 + 1j * ABSORPTION  # a complex potential per unit of real one
COMPLEX_V = (REAL_V * ABSORBING).astype(np.complex64)
# 1/m, the order of k/2 at 780 nm (4.0e6), by which the solver scales V.
K_HALF = 1e6


def no_separable_propagator(dtype, delta_z, rows, unnorm_ifft):
    """Stand-in for ``NLSE._separable_propagator`` that offers no factors."""
    return None


def refuse_every_callback(self, symbol):
    """Stand in for ``_CuFFTPlan._callback_plan``: no plan takes a callback.

    How a plan runs where cuFFT refuses them all: the propagator and the
    nonlinear step stay in kernels of their own.

    Args:
        self (_CuFFTPlan): The plan asking.
        symbol (str): The callback it asks for.

    Returns:
        bool: False: the plan runs without the callback.
    """
    return False


def propagate(
    fuse,
    cls=NLSE,
    shape=(N, N),
    dtype=np.complex64,
    physics=(),
    separable=False,
    **kw,
):
    """Propagate with the fusion allowed or not, and report what fused.

    Args:
        fuse (bool): Whether to allow the fusion.
        cls (type): Solver class.
        shape (tuple): Shape of the input field.
        dtype (np.dtype): Complex width of the field.
        physics (dict): Constructor arguments to override.
        separable (bool):
            Whether the propagator may be read as one factor per axis. Off by
            default, so that the comparisons here stay bitwise.
        **kw: Passed on to ``out_field``.

    Returns:
        tuple: ``(result, fused)`` -- the field, and the callbacks the plan built.

    """
    from NLSE.backends.cupy_backend import _CuFFTPlan

    try:
        get_backend("CUPY").clear_fft_plans()
        with pytest.MonkeyPatch.context() as patch:
            if not fuse:
                patch.setattr(_CuFFTPlan, "_callback_plan", refuse_every_callback)
            simu = make(cls, "CUPY", n=N, **dict(physics))
            if not separable:
                simu._separable_propagator = no_separable_propagator
            out = simu.out_field(
                gaussian(shape, dtype=dtype),
                STEPS * DELTA_Z,
                delta_z=DELTA_Z,
                verbose=False,
                plot=False,
                **kw,
            )
        return np.asarray(out), dict(getattr(simu.plans[0], "_fused", {}))
    finally:
        get_backend("CUPY").clear_fft_plans()


CASES = [
    ("split step", NLSE, (N, N), {}),
    ("strang", NLSE, (N, N), {"splitting": Splitting.STRANG}),
    ("RK4", NLSE, (N, N), {"method": Method.RK4}),
    ("coupled", CNLSE, (2, N, N), {}),
    ("coupled RK4", CNLSE, (2, N, N), {"method": Method.RK4}),
    ("batched", NLSE, (3, N, N), {}),
    ("two-axis batch", NLSE, (3, 2, N, N), {}),
    ("lossless", NLSE, (N, N), {"physics": {"alpha": 0.0}}),
    ("real V", NLSE, (N, N), {"physics": {"V": REAL_V}}),
    ("complex V", NLSE, (N, N), {"physics": {"V": COMPLEX_V}}),
    (
        "strang real V",
        NLSE,
        (N, N),
        {"splitting": Splitting.STRANG, "physics": {"V": REAL_V}},
    ),
    (
        "strang complex V",
        NLSE,
        (N, N),
        {"splitting": Splitting.STRANG, "physics": {"V": COMPLEX_V}},
    ),
    ("double", NLSE, (N, N), {"dtype": np.complex128}),
]


@pytest.mark.parametrize("label,cls,shape,kw", CASES, ids=[case[0] for case in CASES])
def test_fusing_the_propagator_changes_nothing(label, cls, shape, kw):
    """Every path that fuses must return what it returned unfused."""
    unfused, _ = propagate(False, cls, shape, **kw)
    fused, kinds = propagate(True, cls, shape, **kw)
    assert kinds, f"{label} fused nothing, so this compares one path with itself"
    assert np.array_equal(fused, unfused), (
        f"{label} differs once fused, by at most "
        f"{np.max(np.abs(fused - unfused)):.3e}: a callback is not computing "
        f"its kernel's arithmetic in its order"
    )


def test_a_batch_shares_one_propagator():
    """A batched field takes the callback that wraps the propagator round it."""
    _, kinds = propagate(True, NLSE, (3, N, N))
    assert STORE_CALLBACKS[True] in kinds and STORE_CALLBACKS[False] not in kinds, (
        f"a batch of three fields against one propagator built {kinds}, and the "
        f"direct callback would read past the end of it"
    )


def test_yoshida_cycles_three_propagators():
    """Yoshida's three propagators in one step pass through one plan unchanged."""
    kw = {
        "splitting": Splitting.YOSHIDA,
        "dtype": np.complex128,
        "physics": {"alpha": 0.0},
    }
    unfused, _ = propagate(False, **kw)
    fused, kinds = propagate(True, **kw)
    assert NONLINEAR_CALLBACK in kinds, (
        "yoshida did not fuse the nonlinear step, so this compares one path with itself"
    )
    assert np.array_equal(fused, unfused), (
        "yoshida differs once fused: a step whose propagator changes part way "
        "is not being told about the change"
    )


def refuse_nonlinear(self, A, *args):
    """Stand in for the nonlinear kernels on a run that has fused them in."""
    raise AssertionError("a nonlinear kernel ran on a run that had fused it in")


@pytest.mark.parametrize("V", [None, REAL_V], ids=["no V", "real V"])
def test_the_fused_path_is_taken(monkeypatch, V):
    """A fused Lie run must reach neither apply_propagator nor a nonlinear kernel."""
    from NLSE.kernels.cupy_kernels import CUDAKernels

    def refuse(self, A, propagator):
        raise AssertionError("apply_propagator ran on a run that had fused it in")

    monkeypatch.setattr(CUDAKernels, "apply_propagator", refuse)
    monkeypatch.setattr(CUDAKernels, "square_mod_nl_prop", refuse_nonlinear)
    monkeypatch.setattr(CUDAKernels, "square_mod_nl_prop_v", refuse_nonlinear)
    result, kinds = propagate(True, physics={"V": V})
    assert kinds, "nothing fused, so nothing was under test"
    assert np.isfinite(result).all(), "the fused run returned a field with holes in it"


def test_disabling_the_fusion_restores_the_pass(monkeypatch):
    """A plan that takes no callback must put both steps back in their kernels."""
    from NLSE.kernels.cupy_kernels import CUDAKernels

    calls = []
    nonlinear_calls = []
    for name, seen in (
        ("apply_propagator", calls),
        ("square_mod_nl_prop", nonlinear_calls),
    ):
        method = partialmethod(counted, getattr(CUDAKernels, name), seen)
        monkeypatch.setattr(CUDAKernels, name, method)
    _, kinds = propagate(False)
    assert not kinds, "a plan built with the fusion switched off fused anyway"
    assert calls, "the unfused path never applied the propagator"
    assert nonlinear_calls, "the unfused path never ran the nonlinear kernel"


def counted(self, original, seen, A, *args):
    """Stand in for a CUDAKernels method: note the field's shape, then run it."""
    seen.append(A.shape)
    return original(self, A, *args)


def refuse_nonlinear_plan(self, build, symbol):
    """Stand in for ``_build_callback_plan``: cuFFT refusing the nonlinear step.

    ``build`` is the real one, for every other callback.
    """
    if symbol.startswith(NONLINEAR_CALLBACK):
        raise RuntimeError("refused for the test")
    return build(self, symbol)


def test_a_refused_callback_leaves_the_others_fused(monkeypatch):
    """A callback cuFFT refuses must cost its own pass and nothing else."""
    from NLSE.backends.cupy_backend import _CuFFTPlan

    build = partialmethod(refuse_nonlinear_plan, _CuFFTPlan._build_callback_plan)
    monkeypatch.setattr(_CuFFTPlan, "_build_callback_plan", build)
    unfused, _ = propagate(False)
    fused, kinds = propagate(True)
    assert STORE_CALLBACKS[False] in kinds, (
        "refusing the nonlinear callback took the propagator callback with it"
    )
    assert not any(kind.startswith(NONLINEAR_CALLBACK) for kind in kinds)
    assert np.array_equal(fused, unfused)


def test_a_second_propagator_is_seen():
    """A plan must answer to whichever propagator it is handed."""
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    rng = np.random.default_rng(0)
    host = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))).astype(np.complex64)
    a = cp.asarray(host)
    transform = np.fft.fft2(host)
    out = cp.empty_like(a)
    plan = _CuFFTPlan(a, axes=(-2, -1))

    # Complex factors, not real ones: against a real propagator the multiply
    # cannot get the imaginary part wrong, and this becomes a weaker test of
    # the arithmetic than of the pointer it was written for.
    for factor in (2 + 3j, -5 + 0.5j):
        propagator = cp.asarray(np.full((N, N), factor, dtype=np.complex64))
        if not plan.fft_propagate(a, out, propagator):
            pytest.skip("this cuFFT will not fold the propagator into a transform")
        assert np.allclose(
            cp.asnumpy(out),
            transform * np.complex64(factor),
            rtol=1e-4,
            atol=1e-3 * np.abs(transform).max(),
        ), (
            f"the propagator {factor} did not reach the callback: the plan is "
            f"bound to the array it was built with rather than to the block "
            f"that points at it"
        )


def test_one_dimension_still_propagates():
    """A 1D run must come out right whether or not it can fuse."""
    unfused, _ = propagate(False, NLSE_1d, (N,))
    fused, _ = propagate(True, NLSE_1d, (N,))
    assert np.array_equal(fused, unfused), (
        "a 1D run changed once the fusion was allowed, so the fallback is not "
        "falling back to the same arithmetic"
    )


# (dz, alpha) for the kernel-level comparison, by u = 2*alpha*dz: lossless,
# inside NLSE_LOSS_SOLVED_LIMIT (0.1, nonlinear_step.cuh) where the loss is
# solved, and past it where it is frozen. All three run on one plan, so the
# block's rewrite between them is under test too.
STEP_PARAMETERS = [(1e-4, 0.0), (2e-4, 25.0), (1e-4, 1000.0)]
# Largest ratio of the separable propagator's error to the full one's, both
# against complex128. Measured 0.92-1.10 (numpy emulation, see the test).
SEPARABLE_ERROR_RATIO = 1.5
G = 1e3  # about 0.1 rad per 1e-4 step on a unit field
ISAT = 1.0  # saturation at the field's own scale, so it is not the identity


def potential(kind, dtype):
    """Return the potential of a kind at a field's width, or None."""
    if kind == "none":
        return None
    real = np.finfo(dtype).dtype
    V = REAL_V.astype(real) * K_HALF
    return V if kind == "real" else (V * ABSORBING).astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_the_nonlinear_callback_is_the_kernel(dtype, kind):
    """linear_nonlinear_step against the linear step and the kernel, to the bit.

    At complex64 the propagator is read as the increment, as both steps read it.
    """
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    kernels = get_backend("CUPY").kernels
    rng = np.random.default_rng(0)
    host = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))).astype(dtype)
    phase = rng.uniform(0, 2 * np.pi, size=(N, N))
    propagator = cp.asarray((np.exp(1j * phase) / (N * N)).astype(dtype))
    V = potential(kind, dtype)
    V = None if V is None else cp.asarray(V)
    plan = _CuFFTPlan(cp.asarray(host), axes=(-2, -1))
    for dz, alpha in STEP_PARAMETERS:
        expected = cp.asarray(host)
        if dtype == np.complex64:
            kernels.linear_increment_step(expected, propagator, plan, unnorm_ifft=True)
        else:
            kernels.linear_step(expected, propagator, plan, unnorm_ifft=True)
        if V is None:
            kernels.square_mod_nl_prop(expected, dz, alpha, G, ISAT)
        else:
            kernels.square_mod_nl_prop_v(expected, V, dz, alpha, G, ISAT)
        got = cp.asarray(host)
        if not kernels.linear_nonlinear_step(
            got, propagator, plan, V, dz, alpha, G, ISAT
        ):
            symbol = plan._nonlinear_symbol(V)
            if symbol in plan._refused:
                pytest.skip(f"this cuFFT will not link {symbol} into a transform")
            else:
                pytest.fail(f"declined although cuFFT did not refuse {symbol}")
        assert cp.array_equal(got, expected), (
            f"dz={dz}, alpha={alpha}: the callback differs from the kernel by "
            f"{float(cp.abs(got - expected).max()):.3e}"
        )


@pytest.mark.parametrize(
    "kw",
    [{}, {"splitting": Splitting.YOSHIDA, "physics": {"alpha": 0.0}}],
    ids=["lie", "yoshida"],
)
def test_the_separable_propagator_is_as_accurate(kw):
    """One propagator factor per axis costs no accuracy against complex128."""
    reference, _ = propagate(True, dtype=np.complex128, **kw)
    full, _ = propagate(True, **kw)
    separable, kinds = propagate(True, separable=True, **kw)
    # complex64's: the increment's three factors (NLSE._steps_by_increment)
    assert INCREMENT_SEPARABLE_CALLBACK in kinds, (
        "the separable propagator was not taken"
    )
    scale = np.abs(reference).max()
    err_full = np.abs(full - reference).max() / scale
    err_separable = np.abs(separable - reference).max() / scale
    assert err_separable <= SEPARABLE_ERROR_RATIO * err_full, (
        f"separable error {err_separable:.2e} against full {err_full:.2e}"
    )


# Rows of the field the separable callback is checked on: half its columns, so
# a callback that swaps the two axes reads past the end of one of its factors.
NY = N // 2
BATCH = 3  # fields on one plan, over which the row factors repeat
# Largest difference between the separable and the full propagator's forward
# transform, in eps of its largest element. Closed form: 2 for the factors'
# product, rounded with or without a fused multiply-add, and 2 for the multiply
# by the element that follows; doubled, since neither side is exact.
SEPARABLE_ULPS = 8
SENTINEL = 7 + 7j  # what a refused transform must leave in its output
# How each refused call departs from one the plan takes.
REFUSALS = [
    "field shape",
    "field dtype",
    "field not contiguous",
    "factor dtype",
    "factor not 1D",
    "factor not contiguous",
    "columns size",
    "offsets size",
    "rows size",
    "fusion off",
]


def separable_arguments(cp, shape, dtype):
    """Return a random field and random factors of its rows and its columns.

    Args:
        cp (module): CuPy.
        shape (tuple): Shape of the field, its last two axes the transformed ones.
        dtype (np.dtype): Complex width of the field and the factors.

    Returns:
        tuple: ``(a, rows, columns)`` on the device; ``rows`` carries 1/N and
            repeats over the batch, as ``NLSE._separable_propagator``'s does.
    """
    rng = np.random.default_rng(0)
    host = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    n_fft = shape[-2] * shape[-1]
    row_phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=shape[-2])) / n_fft
    column_phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=shape[-1]))
    rows = np.tile(row_phase, int(np.prod(shape[:-2], dtype=int)))
    return (
        cp.asarray(host.astype(dtype)),
        cp.asarray(rows.astype(dtype)),
        cp.asarray(column_phase.astype(dtype)),
    )


@pytest.mark.parametrize("increment", [False, True], ids=["product", "increment"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(NY, N), (BATCH, NY, N)], ids=["one", "batch"])
def test_the_separable_callback_is_the_full_propagator(dtype, shape, increment):
    """The forward transform with the factors, against the one with their product.

    Not bitwise: the callback forms each element's product itself. The
    increment's offsets are added to the rows first, as cupy adds them.
    """
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    a, rows, columns = separable_arguments(cp, shape, dtype)
    if increment:
        offsets = columns[::-1] / (shape[-2] * shape[-1])  # a phase each, and 1/N
        full = ((rows[:, None] + offsets[None, :]) * columns[None, :]).reshape(shape)
        symbol = INCREMENT_SEPARABLE_CALLBACK
    else:
        offsets = None
        full = (rows[:, None] * columns[None, :]).reshape(shape)
        symbol = SEPARABLE_CALLBACK
    plan = _CuFFTPlan(a, axes=(-2, -1))
    expected = cp.empty_like(a)
    got = cp.empty_like(a)
    if not plan.fft_propagate(a, expected, full):
        pytest.skip("this cuFFT will not fold the propagator into a transform")
    if not plan.fft_propagate_separable(a, got, rows, columns, offsets):
        if symbol in plan._refused:
            pytest.skip(f"this cuFFT will not link {symbol}")
        else:
            pytest.fail(f"declined although cuFFT did not refuse {symbol}")
    bound = SEPARABLE_ULPS * np.finfo(dtype).eps * float(cp.abs(expected).max())
    difference = float(cp.abs(got - expected).max())
    assert difference <= bound, f"differs by {difference:.3e}, bound {bound:.3e}"


def refused_arguments(cp, refusal, dtype):
    """Return ``(a, rows, columns, offsets)`` departing from a taken call as named.

    Args:
        cp (module): CuPy.
        refusal (str): One of REFUSALS.
        dtype (np.dtype): Complex width of the field the plan is built for.

    Returns:
        tuple: ``(a, rows, columns, offsets)`` on the device, offsets None but
            where their size is the refusal.
    """
    a, rows, columns = separable_arguments(cp, (NY, N), dtype)
    offsets = None
    wide = np.complex128
    if refusal == "field shape":
        a, rows, columns = separable_arguments(cp, (NY, N // 2), dtype)
    elif refusal == "field dtype":
        a, rows, columns = a.astype(wide), rows.astype(wide), columns.astype(wide)
    elif refusal == "field not contiguous":
        a = cp.asfortranarray(a)
    elif refusal == "factor dtype":
        rows = rows.astype(wide)
    elif refusal == "factor not 1D":
        rows = rows.reshape(NY, 1)
    elif refusal == "factor not contiguous":
        rows = cp.repeat(rows, 2)[::2]
    elif refusal == "columns size":
        columns = cp.ascontiguousarray(columns[1:])
    elif refusal == "offsets size":
        offsets = cp.ascontiguousarray(columns[1:])
    elif refusal == "rows size":
        rows = cp.ascontiguousarray(rows[1:])
    elif refusal == "fusion off":
        pass
    else:
        raise ValueError(f"no refusal named {refusal}")
    return a, rows, columns, offsets


@pytest.mark.parametrize("refusal", REFUSALS)
def test_the_separable_callback_refuses_what_it_cannot_read(refusal):
    """Declined, with the output untouched, so the caller's fallback is whole."""
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    # complex64, so that "field dtype" and "factor dtype" can widen to differ.
    plan = _CuFFTPlan(cp.zeros((NY, N), np.complex64), axes=(-2, -1))
    if refusal == "fusion off":
        plan._off = True
    a, rows, columns, offsets = refused_arguments(cp, refusal, np.complex64)
    out = cp.full(a.shape, SENTINEL, dtype=a.dtype)
    assert not plan.fft_propagate_separable(a, out, rows, columns, offsets), (
        f"took a call with its {refusal}"
    )
    assert bool(cp.all(out == SENTINEL)), f"wrote the output with its {refusal}"


# How each refused ifft_add departs from one the plan takes.
ADD_REFUSALS = [
    "increment shape",
    "increment dtype",
    "increment not contiguous",
    "field shape",
    "field dtype",
    "field not contiguous",
    "fusion off",
]


def add_arguments(cp, refusal):
    """Return ``(a, field)`` departing from an ``ifft_add`` the plan takes as named.

    Args:
        cp (module): CuPy.
        refusal (str): One of ADD_REFUSALS.

    Returns:
        tuple: ``(a, field)`` on the device, for a complex64 ``(NY, N)`` plan.
    """
    a = separable_arguments(cp, (NY, N), np.complex64)[0]
    field = a.copy()
    half = (slice(None), slice(N // HALVES))
    match refusal:
        case "increment shape":
            a = cp.ascontiguousarray(a[half])
        case "increment dtype":
            a = a.astype(np.complex128)
        case "increment not contiguous":
            a = cp.asfortranarray(a)
        case "field shape":
            field = cp.ascontiguousarray(field[half])
        case "field dtype":
            field = field.astype(np.complex128)
        case "field not contiguous":
            field = cp.asfortranarray(field)
        case "fusion off":
            pass
        case _:
            raise ValueError(f"no refusal named {refusal}")
    return a, field


@pytest.mark.parametrize("refusal", ADD_REFUSALS)
def test_the_add_callback_refuses_what_it_cannot_read(refusal):
    """Declined, both arrays untouched, so the caller's ifft and add are whole."""
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    plan = _CuFFTPlan(cp.zeros((NY, N), np.complex64), axes=(-2, -1))
    if refusal == "fusion off":
        plan._off = True
    a, field = add_arguments(cp, refusal)
    a_before, field_before = a.copy(), field.copy()
    assert not plan.ifft_add(a, field), f"took a call with its {refusal}"
    assert bool(cp.all(a == a_before)), f"wrote the increment with its {refusal}"
    assert bool(cp.all(field == field_before)), f"wrote the field with its {refusal}"


def test_the_nonlinear_callback_refuses_the_field_as_its_buffer():
    """At complex64 the store reads the field: transforming it in place is refused."""
    cp = pytest.importorskip("cupy")
    from NLSE.backends.cupy_backend import _CuFFTPlan

    a = cp.zeros((NY, N), np.complex64)
    plan = _CuFFTPlan(a, axes=(-2, -1))
    with pytest.raises(ValueError, match="increment's buffer"):
        plan.ifft_nonlinear(a, a, None, DELTA_Z, 0.0, G, ISAT)


def one_step(simu, field):
    """Return ``field`` after one complex64 step of ``simu``."""
    return simu.out_field(
        field, DELTA_Z, delta_z=DELTA_Z, verbose=False, plot=False, normalize=False
    )


def test_two_solvers_stepping_in_turn_share_the_plan():
    """Two solvers of one shape, one cached plan and increment buffer between them.

    Stepped in turn, each comes out bitwise as it does stepped alone: a step
    leaves nothing in the buffer, or in the callbacks' blocks, the next one reads.
    Each run frees the buffer as it ends, and the next one's first step makes it.
    """
    get_backend("CUPY").clear_fft_plans()
    try:
        # alpha apart, so the callbacks' blocks are rewritten at each turn
        solvers = (make(NLSE, "CUPY", n=N), make(NLSE, "CUPY", n=N, alpha=0.0))
        start = gaussian((N, N), dtype=np.complex64)
        alone = []
        for simu in solvers:
            field = start
            for _ in range(STEPS):
                field = one_step(simu, field)
            alone.append(field)
        in_turn = [start, start]
        for _ in range(STEPS):
            in_turn = [one_step(simu, f) for simu, f in zip(solvers, in_turn)]
        assert solvers[0].plans[0] is solvers[1].plans[0], "the plan is not shared"
        assert solvers[0].plans[0]._increment is None, "a run kept its increment"
    finally:
        get_backend("CUPY").clear_fft_plans()
    for name, single, turned in zip(("first", "second"), alone, in_turn):
        assert np.array_equal(single, turned), f"the {name} solver changed in turn"


class StoppingGraph:
    """A captured graph that raises at its STOP_AT_LAUNCH-th replay.

    Its earlier replays are queued on execute_loop's side stream, so the stop
    leaves launches in flight, as a Ctrl-C there does. It notes first whether a
    plan held an increment, which is what the run's end must free.
    """

    def __init__(self, graph, plans):
        self.graph, self.plans, self.launches, self.held = graph, plans, 0, None

    def launch(self, stream):
        """Replay the graph, or raise at the STOP_AT_LAUNCH-th call."""
        self.launches += 1
        if self.launches == STOP_AT_LAUNCH:
            self.held = any(plan._increment is not None for plan in self.plans)
            raise KeyboardInterrupt
        else:
            self.graph.launch(stream)


def stopping_capture(stream, step_fn, real, plans, graphs):
    """Capture as execute_loop does, into a StoppingGraph kept in graphs."""
    graph = StoppingGraph(real(stream, step_fn), plans)
    graphs.append(graph)
    return graph


@pytest.mark.parametrize(
    "cls,shape", [(NLSE, (N, N)), (CNLSE, (2, N, N))], ids=["NLSE", "CNLSE"]
)
def test_a_run_stopped_in_its_graph_frees_its_increment(monkeypatch, cls, shape):
    """A run stopped among its graph's replays frees the increment it held.

    The next run comes out bitwise as the one before the stop.
    """
    from NLSE.backends import cupy_backend

    get_backend("CUPY").clear_fft_plans()
    try:
        simu = make(cls, "CUPY", n=N)
        start = gaussian(shape, dtype=np.complex64)
        length = STOP_RUN_STEPS * DELTA_Z
        whole = simu.out_field(start, length, delta_z=DELTA_Z, verbose=False)
        graphs = []
        capture = partial(
            stopping_capture,
            real=cupy_backend._captured,
            plans=simu.plans,
            graphs=graphs,
        )
        with monkeypatch.context() as patch:
            patch.setattr(cupy_backend, "_captured", capture)
            with pytest.raises(KeyboardInterrupt):
                simu.out_field(start, length, delta_z=DELTA_Z, verbose=False)
        assert graphs and graphs[-1].held, "the stop came before any increment"
        assert all(plan._increment is None for plan in simu.plans), "a stop kept it"
        again = simu.out_field(start, length, delta_z=DELTA_Z, verbose=False)
    finally:
        get_backend("CUPY").clear_fft_plans()
    assert np.array_equal(whole, again), "the run after a stop changed"


def test_runs_do_not_grow_the_pool():
    """Each run makes and frees its increment: the pool reuses one block."""
    import cupy as cp

    get_backend("CUPY").clear_fft_plans()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    simu = make(NLSE, "CUPY", n=N)
    start = gaussian((N, N), dtype=np.complex64)
    totals = []
    for _ in range(POOL_RUNS):
        simu.out_field(start, STEPS * DELTA_Z, delta_z=DELTA_Z, verbose=False)
        assert all(plan._increment is None for plan in simu.plans), "a run kept it"
        totals.append(pool.total_bytes())
    assert len(set(totals[1:])) == 1, f"the pool grew run after run: {totals}"


def _record_wait(devices, plans, order):
    """Note a wait and whether every plan still held its increment then."""
    order.append(("wait", all(plan._increment is not None for plan in plans)))


def _failed_wait(devices):
    """Stand for a sticky CUDA error raised by the device's wait."""
    raise RuntimeError("sticky CUDA error")


def test_a_release_waits_for_the_device_before_it_frees(monkeypatch):
    """The wait comes while the plans still hold their buffers, then they go."""
    from NLSE.backends import cupy_backend

    backend = get_backend("CUPY")
    simu = make(NLSE, "CUPY", n=N)
    simu.out_field(gaussian((N, N), dtype=np.complex64), DELTA_Z, verbose=False)
    for plan in simu.plans:
        plan.increment  # the property makes the buffer
    order = []
    wait = partial(_record_wait, plans=simu.plans, order=order)
    monkeypatch.setattr(cupy_backend, "_wait_for_devices", wait)
    backend.release_run_buffers(simu.plans)
    assert order == [("wait", True)], "freed before the wait, or no wait"
    assert all(plan._increment is None for plan in simu.plans)


def test_a_release_frees_even_if_the_wait_raises(monkeypatch):
    """A failed wait still hands every buffer back, and its error goes up."""
    from NLSE.backends import cupy_backend

    backend = get_backend("CUPY")
    simu = make(NLSE, "CUPY", n=N)
    simu.out_field(gaussian((N, N), dtype=np.complex64), DELTA_Z, verbose=False)
    for plan in simu.plans:
        plan.increment  # the property makes the buffer
    monkeypatch.setattr(cupy_backend, "_wait_for_devices", _failed_wait)
    with pytest.raises(RuntimeError, match="sticky"):
        backend.release_run_buffers(simu.plans)
    assert all(plan._increment is None for plan in simu.plans), "a raise kept it"


def _to_cpu(simu, A, z, i):
    """Move the solver to the CPU backend at the run's first callback."""
    if i == 0:
        simu.backend = "CPU"
    else:
        pass  # moved already


def test_a_run_frees_its_own_plans_when_a_callback_swaps_the_backend():
    """The release takes the plans the run started with, not the solver's at exit."""
    get_backend("CUPY").clear_fft_plans()
    try:
        simu = make(NLSE, "CUPY", n=N)
        start = gaussian((N, N), dtype=np.complex64)
        simu.out_field(start, STEPS * DELTA_Z, delta_z=DELTA_Z, verbose=False)
        plans = simu.plans
        for plan in plans:
            plan.increment  # the property makes the buffer, as a stopped run leaves it
        # No run survives its backend going; its own plans are still freed.
        with pytest.raises(TypeError):
            simu.out_field(
                start, STEPS * DELTA_Z, delta_z=DELTA_Z, verbose=False, callback=_to_cpu
            )
        assert all(plan._increment is None for plan in plans), "the run kept it"
    finally:
        get_backend("CUPY").clear_fft_plans()
