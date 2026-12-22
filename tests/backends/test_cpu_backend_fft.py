"""The CPU backend's transforms, on the native FFTW, against numpy's and 5.0.0's."""

import threading
from functools import partial

import numpy as np
import pytest
import scipy.fft
from NLSE.backends import cpu_fft, cpu_wisdom, get_backend
from NLSE.backends.cpu import CPUBackend

from .test_cpu_fft import DTYPES, TOLERANCE, WISDOM_GRID, error, field

# Shapes and axes the solvers transform: 1D, batched 1D, 2D, batched 2D, 3D,
# batched 3D, and a two-axis batch of the coupled solvers' two components.
LAYOUTS = [
    ((64,), (-1,)),
    ((3, 40), (-1,)),
    ((32, 48), (-2, -1)),
    ((2, 16, 24), (-2, -1)),
    ((8, 12, 10), (-3, -2, -1)),
    ((2, 8, 12, 10), (-3, -2, -1)),
    ((3, 2, 16, 24), (-2, -1)),
]
# Dtypes no FFTW build here serves, which scipy.fft transformed in 5.0.0 at
# their own width: long double where it is wider than double (x86-64; on
# arm64 macOS it is double, served), and object arrays.
UNSERVED_DTYPES = [
    dtype
    for dtype in (np.longdouble, np.clongdouble, np.object_)
    if np.result_type(dtype, np.complex64) not in cpu_fft.PRECISIONS
]
# A grid of the layouts above, and its axes: an even column count, so that
# every other column is a strided view.
GRID, GRID_AXES = (12, 10), (-2, -1)
# Distinct values of the test arrays of other dtypes: 0, 1 and 2, which bools
# hold as 0 and 1 and every other dtype exactly.
LEVELS = 3
# Axes scipy.fft refused for a 2D array in 5.0.0, and with what.
REFUSED_AXES = [
    ((2,), "axes exceeds dimensionality"),
    ((-3,), "axes exceeds dimensionality"),
    ((0, 0), "all axes must be unique"),
    ((1, -1), "all axes must be unique"),
]
# Threads asking for one plan's transforms at once.
PLANNERS = 4
# Input dtypes scipy.fft took in 5.0.0 besides the two complex ones.
OTHER_DTYPES = [
    np.bool_,
    np.int8,
    np.uint16,
    np.int32,
    np.float16,
    np.float32,
    np.float64,
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("shape", "axes"), LAYOUTS)
def test_the_backend_transforms_as_numpy(shape, axes, dtype):
    """Forward as numpy's fftn; the inverse unnormalized or normalized as asked."""
    backend = get_backend("CPU")
    plans = backend.build_fft(shape, axes, dtype)
    A = field(shape, dtype)
    expected = np.fft.fftn(A, axes=axes)
    forward = backend.fft(A.copy(), plans)
    assert forward.dtype == dtype
    assert error(forward, expected) < TOLERANCE[dtype]
    size = np.prod([shape[a] for a in axes])
    unnormalized = backend.ifft(forward.copy(), plans, normalize=False)
    assert error(unnormalized, A * size) < TOLERANCE[dtype]
    assert error(backend.ifft(forward, plans), A) < TOLERANCE[dtype]


def test_a_writeable_contiguous_field_is_transformed_in_place():
    backend = get_backend("CPU")
    A = field(GRID, np.complex64)
    plans = backend.build_fft(A.shape, GRID_AXES, A.dtype)
    assert backend.fft(A, plans) is A


@pytest.mark.parametrize(
    "make",
    [lambda A: A[:, ::2], np.asfortranarray],
    ids=["strided", "fortran"],
)
def test_a_writeable_view_fftw_cannot_take_is_overwritten_as_scipy_did(make):
    """In place, as scipy's overwrite_x wrote strided and Fortran views in 5.0.0."""
    backend = get_backend("CPU")
    A = make(field(GRID, np.complex64))
    kept = A.copy()
    plans = backend.build_fft(A.shape, GRID_AXES, np.complex64)
    got = backend.fft(A, plans)
    assert got is A
    assert error(A, np.fft.fft2(kept)) < TOLERANCE[np.complex64]


@pytest.mark.parametrize("dtype", OTHER_DTYPES, ids=lambda d: np.dtype(d).name)
def test_another_dtype_is_left_alone_and_transformed_in_scipys_dtype(dtype):
    """Bools and integers come back complex128, float16 complex64, as in 5.0.0."""
    backend = get_backend("CPU")
    A = (np.arange(np.prod(GRID)).reshape(GRID) % LEVELS).astype(dtype)
    kept = A.copy()
    plans = backend.build_fft(A.shape, GRID_AXES, np.complex128)
    forward = backend.fft(A, plans)
    inverse = backend.ifft(A, plans)
    assert np.array_equal(A, kept)
    assert forward.dtype == scipy.fft.fftn(kept).dtype
    assert inverse.dtype == scipy.fft.ifftn(kept).dtype
    width = forward.dtype.type
    assert error(forward, np.fft.fft2(kept.astype(np.float64))) < TOLERANCE[width]
    assert error(inverse, np.fft.ifft2(kept.astype(np.float64))) < TOLERANCE[width]


def test_a_read_only_array_is_copied():
    backend = get_backend("CPU")
    A = field(GRID, np.complex128)
    A.flags.writeable = False
    plans = backend.build_fft(A.shape, GRID_AXES, A.dtype)
    assert error(backend.fft(A, plans), np.fft.fft2(A)) < TOLERANCE[np.complex128]


@pytest.mark.parametrize("dtype", UNSERVED_DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_dtype_fftw_does_not_serve_goes_to_scipy(dtype):
    """5.0.0's result, dtype and all, where no FFTW precision matches.

    As 5.0.0 called scipy: in place, which rounds otherwise in long double.
    """
    backend = get_backend("CPU")
    A = (np.arange(np.prod(GRID)).reshape(GRID) % LEVELS).astype(dtype)
    plans = backend.build_fft(A.shape, GRID_AXES, np.complex128)
    as_5 = {"axes": GRID_AXES, "overwrite_x": True, "workers": -1}
    for got, want in [
        (backend.fft(A.copy(), plans), scipy.fft.fftn(A.copy(), **as_5)),
        (backend.ifft(A.copy(), plans), scipy.fft.ifftn(A.copy(), **as_5)),
    ]:
        assert got.dtype == want.dtype
        assert np.array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_empty_batch_comes_back_empty_as_from_scipy(dtype):
    backend = get_backend("CPU")
    A = np.zeros((0, *GRID), dtype)
    plans = backend.build_fft(A.shape, GRID_AXES, dtype)
    got = backend.fft(A, plans)
    want = scipy.fft.fftn(A, axes=GRID_AXES)
    assert (got.shape, got.dtype) == (want.shape, want.dtype)


@pytest.mark.parametrize(("axes", "message"), REFUSED_AXES)
def test_axes_scipy_refused_raise_what_it_raised(axes, message):
    """No silent wrapping of an axis out of range: scipy's ValueError."""
    backend = get_backend("CPU")
    A = field(GRID, np.complex64)
    plans = backend.build_fft(A.shape, axes, A.dtype)
    with pytest.raises(ValueError, match=message):
        scipy.fft.fftn(A.copy(), axes=axes)
    with pytest.raises(ValueError, match=message):
        backend.fft(A, plans)
    with pytest.raises(ValueError, match=message):
        backend.ifft(A, plans)


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_axes_return_the_array_as_scipy_did(dtype):
    """``axes=()`` transforms nothing: scipy.fft's array, not FFTW's refusal."""
    backend = get_backend("CPU")
    A = field(GRID, dtype)
    plans = backend.build_fft(A.shape, (), A.dtype)
    for got in (backend.fft(A.copy(), plans), backend.ifft(A.copy(), plans)):
        assert np.array_equal(got, A)


@pytest.mark.usefixtures("own_wisdom")
def test_a_truncated_wisdom_file_is_measured_again(monkeypatch):
    """Half a file, as a full disk leaves it: planned anew and rewritten whole."""
    fresh_forward(np.complex64)
    path = cpu_wisdom.wisdom_path(np.dtype(np.complex64), cpu_fft.pool_threads())
    whole = path.read_text()
    path.write_text(whole[: len(whole) // 2])
    calls = []
    monkeypatch.setattr(
        cpu_wisdom, "_measured", partial(counted, calls, cpu_wisdom._measured)
    )
    A = field(WISDOM_GRID, np.complex64)
    assert (
        error(fresh_forward(np.complex64)(A.copy()), np.fft.fft2(A))
        < TOLERANCE[np.complex64]
    )
    assert len(calls) == 1
    assert path.read_text().startswith("(fftw-3.3.11") and path.read_text().endswith(
        ")\n"
    )


def test_an_empty_transform_axis_raises_what_scipy_raised():
    backend = get_backend("CPU")
    A = np.zeros((GRID[0], 0), np.complex64)
    plans = backend.build_fft(A.shape, GRID_AXES, A.dtype)
    with pytest.raises(ValueError, match="invalid number of data points"):
        scipy.fft.fftn(A, axes=GRID_AXES)
    with pytest.raises(ValueError, match="invalid number of data points"):
        backend.fft(A, plans)


def counted(calls, function, *arguments):
    """Call ``function``, appending its arguments to ``calls`` first."""
    calls.append(arguments)
    return function(*arguments)


def count_plans(monkeypatch):
    """Count cpu_wisdom.planned's calls, returning the list they append to."""
    calls = []
    monkeypatch.setattr(
        cpu_wisdom, "planned", partial(counted, calls, cpu_wisdom.planned)
    )
    return calls


def ask_forward(plan, barrier, got):
    """Wait at ``barrier``, then ask ``plan`` for its forward transform."""
    barrier.wait()
    got.append(plan.forward)


def test_threads_asking_for_a_plan_at_once_plan_it_once(monkeypatch):
    calls = count_plans(monkeypatch)
    plan = CPUBackend().build_fft(WISDOM_GRID, GRID_AXES, np.complex64)[0]
    barrier = threading.Barrier(PLANNERS)
    got = []
    threads = [
        threading.Thread(target=ask_forward, args=(plan, barrier, got))
        for _ in range(PLANNERS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert all(transform is got[0] for transform in got)


def fresh_forward(dtype):
    """Return the forward transform a new backend plans for ``WISDOM_GRID``."""
    return CPUBackend().build_fft(WISDOM_GRID, GRID_AXES, dtype)[0].forward


def refuse_measuring(*arguments):
    """Stand in for cpu_wisdom._measured where the file must serve the plan."""
    raise AssertionError("measured a transform the wisdom file holds")


@pytest.mark.usefixtures("own_wisdom")
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_plan_is_taken_from_the_wisdom_file_to_the_same_bits(dtype, monkeypatch):
    """Planned once, then from the file, as a second process would."""
    first = fresh_forward(dtype)
    path = cpu_wisdom.wisdom_path(np.dtype(dtype), cpu_fft.pool_threads())
    assert path is not None and path.read_text().startswith("(fftw-3.3.11")
    monkeypatch.setattr(cpu_wisdom, "_measured", refuse_measuring)
    second = fresh_forward(dtype)
    A = field(WISDOM_GRID, dtype)
    assert np.array_equal(first(A.copy()), second(A.copy()))


@pytest.mark.usefixtures("own_wisdom")
def test_forced_tuning_measures_again(monkeypatch):
    fresh_forward(np.complex64)
    calls = []
    monkeypatch.setattr(
        cpu_wisdom, "_measured", partial(counted, calls, cpu_wisdom._measured)
    )
    monkeypatch.setenv("NLSE_FORCE_TUNING", "1")
    fresh_forward(np.complex64)
    assert len(calls) == 1


@pytest.mark.usefixtures("own_wisdom")
def test_a_large_planning_is_announced(monkeypatch, capsys):
    """Catches seconds of planning without a word, NLSE_QUIET unset whatever the caller's."""
    monkeypatch.delenv("NLSE_QUIET", raising=False)
    monkeypatch.setattr(cpu_wisdom, "ANNOUNCE_POINTS", np.prod(WISDOM_GRID))
    fresh_forward(np.complex64)
    assert "once for this machine" in capsys.readouterr().out
