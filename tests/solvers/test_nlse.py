import numpy as np
import pytest
from helpers import (
    AVAILABLE_BACKENDS,
    PRECISION_COMPLEX,
    as_numpy,
    exact_power,
    field_shape,
    make,
    random_field,
    whole_propagator,
)
from NLSE import CNLSE, DDGPE, GPE, NLSE, CNLSE_1d, Method, NLSE_1d, NLSE_3d, Splitting
from scipy.constants import c, epsilon_0

N = 256
# A list is refused before any step runs, so the grid and step only need to be valid.
LIST_TEST_N = 16
LIST_TEST_STEP = 1e-4  # time units, as the solvers' delta_z
# Physical parameters a batch may give per member, by class (solver attribute names).
NLSE_PARAMETERS = NLSE.BATCHABLE_PARAMETERS
CNLSE_PARAMETERS = CNLSE.BATCHABLE_PARAMETERS
WAIST = 2.23e-3
WINDOW = 4 * WAIST
L = 10e-3
# The lossy kernel step: |A| falls by exp(-LOSSY_DZ * LOSSY_ALPHA / (1 + |A|^2 / Isat)),
# 0.7165 here for |A|^2 = 1 (0.6065 without saturation, far outside LOSSY_RTOL).
LOSSY_DZ = 1e-2  # m
LOSSY_ALPHA = 50.0  # 1/m
LOSSY_ISAT = 2.0  # in the unit of |A|^2: saturation 1/1.5 at |A|^2 = 1
LOSSY_RTOL = 1e-5  # float32 round-off, 1.2e-7 each, over the exponential

# Step used wherever a test builds a propagator or takes a step by hand.
DZ_TEST = 1e-4
# The propagator cache is keyed by the step, the dtype and k (with the grid):
# each case changes one of the three, by these factors or to this dtype.
CACHE_N = 32  # grid points: any grid has a propagator to cache
# m: turns the fastest mode of that grid, 15.8 rad/m (measured), by 0.79 rad,
# so that a propagator built for a stale step or k is far from the closed form.
CACHE_DZ = 5e-2
SAME = 1.0  # factor that leaves the step or k as it is
STEP_CHANGE = 2.0
# A volume whose first axis spans three slabs of two rows, the last one short.
SLAB_VOLUME = (5, 3, 4)
SLAB_ROWS = 2
CROSS_TERM = 1e-3  # added at one point of the last, short slab
WAVENUMBER_CHANGE = 1.5
OTHER_DTYPE = np.complex128
# Round-off allowed the normalized power, in units of the field's epsilon: over
# the seven solvers, batched or not, it lands within 1.7 (complex64, every
# backend) and 2.0 (complex128, CPU) of them (measured); float32 constants left
# complex128 up to 2.5e8 off.
NORM_EPS = 10
# What the shared physics in helpers.make leaves out of the three solvers with
# parameters of their own; any values normalize. NLSE_3d's window is
# (space in m, time in s), its pulse energy in J; GPE's N is atoms.
NORM_PARAMETERS = {
    NLSE_3d: {
        "energy": 1e-6,
        "D0": 0.0,
        "vg": 1e8,
        "window": [WINDOW, 1e-12],
        "NZ": CACHE_N,
    },
    GPE: {"gamma": 0.0, "N": 1e5, "g": 1e-3},
    DDGPE: {
        "gamma": 0.0,
        "g": 0.0,
        "omega": 1.0,
        "T": 1.0,
        "omega_exc": 1.0,
        "omega_cav": 1.0,
        "detuning": 0.0,
        "k_z": 1.0,
    },
}
NORM_SOLVERS = [NLSE, NLSE_1d, NLSE_3d, CNLSE, CNLSE_1d, GPE, DDGPE]
RUN_STEPS = 4  # steps of DZ_TEST: a run short enough to repeat
CUT_STEPS = 4.5  # a run that ends on half a step
WEAK_AMPLITUDE = 1e-36  # V/m: its factor to the power is past float32's range
NORM_BATCH = 3  # fields side by side in a batched run
NORM_POWER2_RATIO = 0.25  # second component's power over the first's
CACHE_CHANGES = [
    (SAME, WAVENUMBER_CHANGE, PRECISION_COMPLEX),
    (STEP_CHANGE, SAME, PRECISION_COMPLEX),
    (SAME, SAME, OTHER_DTYPE),
]


def make_solver(backend="CPU", n=N, **overrides):
    """Return a NLSE with this module's parameters."""
    return make(NLSE, backend, n=n, **{"L": L, **overrides})


@pytest.mark.parametrize(
    "step_factor, k_factor, dtype", CACHE_CHANGES, ids=["k", "step", "dtype"]
)
def test_a_new_step_dtype_or_k_gets_its_own_propagator(
    backend, step_factor, k_factor, dtype
) -> None:
    """Each of the three builds a propagator of its own; the first stays cached.

    Args:
        backend (str): Backend to run on.
        step_factor (float): Factor on ``CACHE_DZ`` for the second propagator.
        k_factor (float): Factor on the wavenumber for the second propagator.
        dtype (np.dtype): Complex dtype of the second propagator.
    """
    simu = make_solver(backend, n=CACHE_N)
    wider = np.dtype(dtype).itemsize > np.dtype(PRECISION_COMPLEX).itemsize
    if wider and not simu._backend.supports_double_precision():
        pytest.skip(f"{backend} has no double precision")
    cached = simu._build_propagator(PRECISION_COMPLEX, CACHE_DZ)
    k = simu.k
    simu.k = k * k_factor
    step = CACHE_DZ * step_factor
    built = simu._build_propagator(dtype, step)
    expected = np.exp(-1j * (simu.Kxx**2 + simu.Kyy**2) * step / (2 * simu.k))
    simu.k = k
    assert built is not cached, "the changed parameter got the cached propagator"
    assert np.allclose(whole_propagator(simu, built, dtype), expected), (
        "not the new closed form"
    )
    assert simu._build_propagator(PRECISION_COMPLEX, CACHE_DZ) is cached


@pytest.mark.skipif("CUPY" not in AVAILABLE_BACKENDS, reason="CuPy not available")
def test_cuda_graph() -> None:
    """CUPY backend (graph-accelerated) must conserve norm for all methods."""
    E = np.ones((N, N), dtype=PRECISION_COMPLEX)
    V = -1e-4 * np.ones((N, N), dtype=np.float32)

    for has_V in [False, True]:
        potential = V if has_V else None
        for method in [Method.SPLIT_STEP, Method.RK4]:
            simu = make_solver("CUPY", alpha=0, V=potential)
            E_out = simu.out_field(
                E.copy(),
                L,
                verbose=False,
                plot=False,
                splitting=Splitting.LIE,
                method=method,
                delta_z=DZ_TEST,
            )
            norm = np.sum(np.abs(E_out) ** 2 * simu.delta_X * simu.delta_Y)
            norm *= c * epsilon_0 / 2
            assert np.allclose(norm, simu.power, rtol=1e-4), (
                f"Norm not conserved with CUDA graph "
                f"(V={'yes' if has_V else 'no'}, method={method})"
            )


def test_lossless_kernels_match_the_general_formula():
    """The lossless kernel branch (alpha == 0) matches the general formula."""
    from NLSE.kernels import cpu as cpu_kernels

    n = 128
    rng = np.random.default_rng(0)
    field = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))).astype(
        np.complex64
    )
    A_sq = (np.abs(field) ** 2).astype(np.float32)
    dz, g, Isat = np.float32(1e-4), np.float32(1e-3), np.float32(1e5)

    got = cpu_kernels.nl_prop_without_V(
        field.copy(), A_sq, dz, np.float32(0.0), g, Isat
    )

    sat = 1.0 / (1.0 + A_sq.astype(np.float64) / np.float64(Isat))
    expected = field.astype(np.complex128) * np.exp(
        np.float64(dz) * 1j * np.float64(g) * A_sq.astype(np.float64) * sat
    )

    scale = float(np.max(np.abs(expected)))
    assert np.max(np.abs(got - expected)) / scale < 1e-6, (
        "the lossless branch does not agree with the exponential it replaces"
    )


def test_a_lossy_run_still_loses_power():
    """And the branch must not be taken when there are losses to apply."""
    from NLSE.kernels import cpu as cpu_kernels

    n = 64
    field = np.ones((n, n), dtype=np.complex64)
    A_sq = np.ones((n, n), dtype=np.float32)
    args = (np.float32(LOSSY_DZ), np.float32(1e-3), np.float32(LOSSY_ISAT))

    lossless = cpu_kernels.nl_prop_without_V(
        field.copy(), A_sq, args[0], np.float32(0.0), *args[1:]
    )
    lossy = cpu_kernels.nl_prop_without_V(
        field.copy(), A_sq, args[0], np.float32(LOSSY_ALPHA), *args[1:]
    )

    assert np.abs(lossless[0, 0]) == pytest.approx(1.0, rel=1e-5), (
        "a lossless step must preserve the amplitude"
    )
    saturation = 1 / (1 + 1 / LOSSY_ISAT)  # |A|^2 = 1
    decay = np.exp(-LOSSY_DZ * LOSSY_ALPHA * saturation)
    assert np.abs(lossy[0, 0]) == pytest.approx(decay, rel=LOSSY_RTOL), (
        f"a lossy step must decay the amplitude to {decay}, got {np.abs(lossy[0, 0])}"
    )


def test_a_field_with_no_power_survives_normalization(backend) -> None:
    """Normalizing a zero field must leave it zero, not make it NaN."""
    import warnings

    simu = make_solver(backend, n=32)
    empty = np.zeros((32, 32), dtype=PRECISION_COMPLEX)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = as_numpy(simu, simu.out_field(empty, 1e-3, verbose=False, plot=False))
    assert np.all(np.isfinite(out.view(np.float32))), (
        f"an empty field came back with non-finite values. (Backend {backend})"
    )
    assert np.all(out == 0), f"an empty field should stay empty. (Backend {backend})"


def normalized_field(simu, batched, dtype):
    """Return a random field for ``simu``, normalized, on the host.

    Args:
        simu (NLSE): Solver of any of the seven classes.
        batched (bool): Whether the field has a leading batch axis of ``NORM_BATCH``.
        dtype (np.dtype): Complex dtype of the field.

    Returns:
        np.ndarray: The field ``normalize=True`` returns.
    """
    field = random_field((NORM_BATCH,) * batched + field_shape(simu), dtype)
    return as_numpy(simu, simu._prepare_output_array(field, True)[0])


@pytest.mark.parametrize("batched", [False, True], ids=["one", "batched"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("cls", NORM_SOLVERS, ids=lambda cls: cls.__name__)
def test_normalization_holds_the_power_to_the_field_precision(
    backend, cls, dtype, batched
):
    """``normalize=True`` sets the power to the precision of the field's dtype."""
    simu = make(cls, backend, n=CACHE_N, **NORM_PARAMETERS.get(cls, {}))
    if dtype == np.complex128 and not simu._backend.supports_double_precision():
        pytest.skip(f"{backend} has no fp64")
    if isinstance(simu, CNLSE):
        simu.power2 = NORM_POWER2_RATIO * simu.power  # one target per component
    power = exact_power(simu, normalized_field(simu, batched, dtype))
    target = np.broadcast_to(simu._norm_target(power.ndim), power.shape)
    rtol = float(NORM_EPS * np.finfo(dtype).eps)
    assert power == pytest.approx(target, rel=rtol), (
        f"{backend}, {cls.__name__}, {np.dtype(dtype).name}: normalized to "
        f"{power} against the {target} asked, off by more than "
        f"{rtol:.1e}"
    )


def test_a_very_weak_field_is_normalized(backend):
    """A factor past float32's range still scales the field to its power."""
    simu = make_solver(backend, n=CACHE_N)
    gaussian = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2)
    field = (WEAK_AMPLITUDE * gaussian).astype(np.complex64)
    got = as_numpy(simu, simu._prepare_output_array(field, True)[0])
    assert np.all(np.isfinite(got))
    rtol = float(NORM_EPS * np.finfo(np.complex64).eps)
    assert exact_power(simu, got) == pytest.approx(simu.power, rel=rtol)


def test_the_separability_residual_reads_every_slab(monkeypatch):
    """Slabs of two rows over five: zero when separable, the cross term when not."""
    from NLSE.solvers import nlse

    ny, *rest_shape = SLAB_VOLUME
    monkeypatch.setattr(nlse, "SEPARABLE_SLAB_POINTS", SLAB_ROWS * np.prod(rest_shape))
    rng = np.random.default_rng(0)
    first = rng.standard_normal(ny) + 1j * rng.standard_normal(ny)
    rest = rng.standard_normal(rest_shape) + 1j * rng.standard_normal(rest_shape)
    operator = first[:, None, None] + rest[None]
    residual, largest = NLSE._separable_residual(operator, first, rest)
    assert residual == pytest.approx(0, abs=1e-15)
    assert largest == pytest.approx(np.abs(operator).max())
    operator[-1, -1, -1] += CROSS_TERM
    residual, _ = NLSE._separable_residual(operator, first, rest)
    assert residual == pytest.approx(CROSS_TERM)


@pytest.mark.parametrize(
    ("cls", "name"),
    [(NLSE, name) for name in NLSE_PARAMETERS]
    + [(CNLSE, name) for name in CNLSE_PARAMETERS],
)
def test_a_list_parameter_is_a_type_error(cls, name) -> None:
    """A list for any physical parameter is refused by name, as it is not an array.

    Args:
        cls (type): Solver class.
        name (str): The parameter given a list.
    """
    simu = make(cls, "CPU", n=LIST_TEST_N)
    setattr(simu, name, [1.0, 1.0])
    shape = (2, LIST_TEST_N, LIST_TEST_N) if cls is CNLSE else (LIST_TEST_N,) * 2
    field = np.ones(shape, dtype=PRECISION_COMPLEX)
    with pytest.raises(TypeError, match=f"{name} is a list"):
        simu.out_field(field, LIST_TEST_STEP, delta_z=LIST_TEST_STEP, verbose=False)


def short_run(simu, field, steps=RUN_STEPS, delta_z=DZ_TEST, **options):
    """Return the field after ``steps`` steps of ``delta_z``."""
    return simu.out_field(
        field, steps * delta_z, delta_z=delta_z, verbose=False, **options
    )


@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "as-is"])
def test_a_fortran_ordered_field_runs_as_its_row_major_copy(backend, normalize):
    """The memory order of the caller's field does not reach the result."""
    simu = make_solver(backend, n=CACHE_N)
    field = random_field(simu.XX.shape)
    expected = short_run(simu, field, normalize=normalize)
    layouts = [np.asfortranarray(field)]
    if backend == "CL":
        import pyopencl.array as cla

        layouts.append(cla.to_device(simu._backend.queue, np.asfortranarray(field)))
    for given in layouts:
        got = short_run(simu, given, normalize=normalize)
        np.testing.assert_array_equal(as_numpy(simu, got), expected)


@pytest.mark.parametrize("on_device", [False, True], ids=["numpy", "backend-array"])
def test_a_normalized_run_leaves_the_callers_field(backend, on_device):
    """The run scales a copy, whether the field is on the host or on the backend."""
    simu = make_solver(backend, n=CACHE_N)
    field = random_field(simu.XX.shape)
    given = field.copy()
    if on_device:
        given = simu._backend.from_numpy(given)
    short_run(simu, given)
    np.testing.assert_array_equal(as_numpy(simu, given), field)


@pytest.mark.parametrize("steps", [RUN_STEPS, CUT_STEPS], ids=["whole", "cut"])
def test_runs_at_changing_steps_equal_those_of_fresh_solvers(backend, steps):
    """What one solver keeps between runs follows the run's own propagator."""
    kept = make_solver(backend, n=CACHE_N)
    field = random_field(kept.XX.shape)
    for delta_z in (DZ_TEST, DZ_TEST, STEP_CHANGE * DZ_TEST, DZ_TEST):
        got = short_run(kept, field, steps, delta_z)
        fresh = make_solver(backend, n=CACHE_N)
        expected = short_run(fresh, field, steps, delta_z)
        np.testing.assert_array_equal(got, expected, err_msg=f"step {delta_z}")


class RefillingNLSE(NLSE):
    """A subclass that builds every propagator into one array of its own."""

    _buffer = None

    def _build_propagator(self, dtype, delta_z):
        built = super()._build_propagator(dtype, delta_z)
        if self._buffer is None:
            self._buffer = self._backend.copy_field(built)
        else:
            self._buffer[:] = built
        return self._buffer


def test_a_refilled_propagator_buffer_is_read_again(backend):
    """The same array with new values is not the kept propagator."""
    kept = make(RefillingNLSE, backend, n=CACHE_N, L=L)
    field = random_field(kept.XX.shape)
    short_run(kept, field)
    got = short_run(kept, field, delta_z=STEP_CHANGE * DZ_TEST)
    fresh = make(RefillingNLSE, backend, n=CACHE_N, L=L)
    expected = short_run(fresh, field, delta_z=STEP_CHANGE * DZ_TEST)
    np.testing.assert_array_equal(got, expected)


def test_a_result_is_writeable_and_outlives_the_next_run(backend):
    """The returned array is the caller's: nothing of the solver's writes in it."""
    simu = make_solver(backend, n=CACHE_N)
    field = random_field(simu.XX.shape)
    first = short_run(simu, field)
    assert first.flags.writeable
    held = first.copy()
    short_run(simu, field, delta_z=STEP_CHANGE * DZ_TEST)
    np.testing.assert_array_equal(first, held)


def keep_field(simu, A, z, i, kept):
    """Keep the field the callback is handed."""
    kept.append(A)


def test_a_field_a_callback_kept_misses_the_callers_writes(backend):
    """The returned array shares no memory with what a callback holds."""
    simu = make_solver(backend, n=CACHE_N)
    if not simu._backend.is_device_backend:
        pytest.skip("a host run returns the field itself, which is what was kept")
    kept = []
    out = short_run(
        simu, random_field(simu.XX.shape), callback=keep_field, callback_args=(kept,)
    )
    before = np.array(simu._backend.to_numpy(kept[-1]))
    assert np.any(before != 0)
    out[...] = 0
    np.testing.assert_array_equal(simu._backend.to_numpy(kept[-1]), before)
