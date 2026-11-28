"""The native transforms of NLSE/backends/cpu_fft.py against numpy's."""

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from NLSE._native import LIB_DIR_ENV, library_filename
from NLSE.backends import cpu_fft
from NLSE.backends.cpu_fft import NativeTransform, contiguous_strides, version

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Largest error, relative to max|reference|: a few ulp of each width times log2 N.
TOLERANCE = {np.complex64: 1e-5, np.complex128: 1e-13}
DTYPES = list(TOLERANCE)
THREADS = 4  # concurrent callers of one plan
# A grid one element off a 16-byte boundary in every row: 30 columns.
UNALIGNED_GRID = (16, 30)
# Rows of the blocked step's scratch: 8 of 64 points, padded by 16 elements.
PADDED_ROWS, PADDED_NY, PAD = 8, 64, 16
# A batch of rows several threads transform through one plan.
SHARED_GRID = (64, 128)
# Points one FFTW execution covers at most (CHUNK_POINTS in native/cpu/fft.cpp).
CHUNK_POINTS = 2**20
# Rows of half a chunk: 6 split into FFTW loops of 2 and 3 executions; 3, a
# prime past the 2 a chunk holds, into 3 executions of one row.
HALF_CHUNK = CHUNK_POINTS // 2
SPLIT_BATCHES = (6, 3)
# A 2D batch: transforms of 64x64, 5 of them, threaded.
BATCH_GRID = (5, 64, 64)
BATCH_THREADS = 2
# Elements no allocation can hold: 2^60, 8 EiB in complex64.
HUGE_GRID = (2**30, 2**30)
# The grid the wisdom tests measure: small, so MEASURE takes milliseconds.
WISDOM_GRID = (64, 96)
# Staged rows: a row length off FFTW's alignment, as UNALIGNED_GRID's.
STAGED_ROWS, STAGED_NY = 5, 30
# The last ABI without the transforms, the kernels' next stage (native/cpu/include/nlse_cpu.h).
ABI_WITHOUT_TRANSFORMS = 3
# How long the fork test may take: it forks while MEASURE plans 256x256 on
# every thread, a few seconds in all; a deadlock never returns.
FORK_GRID = 256
FORK_PLANS = 20
FORK_TIMEOUT_S = 120
# A batch of 2 rows of CHUNK_POINTS, an execution each, 2^20 + 1 elements
# apart: the second row of complex64 lies 8 B off FFTW's 16 B alignment.
ODD_ROW, ODD_STRIDE = CHUNK_POINTS, CHUNK_POINTS + 1
# A layout of 2^22 axes, whose list of looped axes (16 B each) the library
# cannot grow within 32 MiB more address space than the process has mapped.
MANY_AXES, HEADROOM_BYTES = 2**22, 2**25
ENOMEM = -3  # NLSE_CPU_FFT_ENOMEM, native/cpu/include/nlse_cpu_fft.h


def field(shape, dtype, seed=0):
    """Return a complex random array of ``shape`` and ``dtype``."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def error(got, expected):
    """Return the largest difference, relative to max|expected|."""
    return np.abs(got - expected).max() / np.abs(expected).max()


def plan_of(shape, axes, dtype, threads=1, planner=cpu_fft.ESTIMATE, wisdom=None):
    """Return the plan of a C-contiguous array of ``shape``."""
    strides = contiguous_strides(shape)
    return NativeTransform(shape, strides, axes, dtype, True, threads, planner, wisdom)


def test_the_version_names_fftw():
    assert version().startswith("fftw-3.3.11")


@pytest.mark.parametrize("dtype", DTYPES)
def test_data_off_the_planned_alignment_is_transformed_alike(dtype):
    """Data one element off FFTW's alignment takes the unaligned plan, to the same result."""
    plan = plan_of(UNALIGNED_GRID, (0, 1), dtype)
    A = field(UNALIGNED_GRID, dtype)
    aligned = A.copy()
    plan(aligned)
    storage = np.zeros(A.size + 1, dtype)
    shifted = storage[1:].reshape(UNALIGNED_GRID)
    shifted[...] = A
    plan(shifted)
    assert error(shifted, aligned) < TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_strided_rows_transform_as_contiguous_ones(dtype):
    """Rows a pad apart, as the blocked step's scratch, transform as packed rows."""
    rows, ny = PADDED_ROWS, PADDED_NY
    storage = np.zeros((rows, ny + PAD), dtype)
    padded = storage[:, :ny]
    A = field((rows, ny), dtype)
    padded[...] = A
    NativeTransform((rows, ny), (ny + PAD, 1), (1,), dtype, True, 1)(padded)
    assert error(padded, np.fft.fft(A, axis=-1)) < TOLERANCE[dtype]
    assert np.all(storage[:, ny:] == 0), "the transform wrote into the pad"


def transform_into(plan, arrays, index, barrier):
    """Wait at ``barrier``, then transform ``arrays[index]`` with ``plan``."""
    barrier.wait()
    plan(arrays[index])


def test_threads_executing_one_plan_get_the_serial_result():
    """FFTW's new-array execute, called from several threads at once."""
    plan = plan_of(SHARED_GRID, (1,), np.complex64)
    inputs = [field(SHARED_GRID, np.complex64, seed) for seed in range(THREADS)]
    expected = [plan(A.copy()) for A in inputs]
    arrays = [A.copy() for A in inputs]
    barrier = threading.Barrier(THREADS)
    threads = [
        threading.Thread(target=transform_into, args=(plan, arrays, i, barrier))
        for i in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for got, want in zip(arrays, expected, strict=True):
        assert np.array_equal(got, want)


@pytest.mark.parametrize("batch", SPLIT_BATCHES)
def test_a_batch_past_one_chunk_is_split_and_transformed_whole(batch):
    """Rows past CHUNK_POINTS run as several executions, every row transformed."""
    shape = (batch, HALF_CHUNK)
    A = field(shape, np.complex64)
    got = plan_of(shape, (1,), np.complex64)(A.copy())
    assert error(got, np.fft.fft(A, axis=-1)) < TOLERANCE[np.complex64]


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_measured_batch_is_planned_per_transform(dtype):
    """A MEASURE plan of a batch of 2D grids, threaded, as numpy's fftn."""
    A = field(BATCH_GRID, dtype)
    plan = plan_of(BATCH_GRID, (1, 2), dtype, BATCH_THREADS, cpu_fft.MEASURE)
    assert error(plan(A.copy()), np.fft.fftn(A, axes=(1, 2))) < TOLERANCE[dtype]


def test_an_empty_batch_is_planned_and_left_empty():
    """A looped length of 0, as scipy took it: nothing to transform."""
    empty = np.zeros((0, *UNALIGNED_GRID), np.complex64)
    assert plan_of(empty.shape, (1, 2), np.complex64)(empty).shape == empty.shape


def test_no_memory_to_plan_with_says_so():
    """A scratch no allocation holds raises MemoryError, not 'no plan'."""
    with pytest.raises(MemoryError, match="no memory"):
        plan_of(HUGE_GRID, (0, 1), np.complex64)


@pytest.mark.parametrize("dtype", DTYPES)
def test_plans_from_the_same_wisdom_give_the_same_bits(dtype):
    """What MEASURE learned plans again, from wisdom alone, to the same bits."""
    measured = plan_of(WISDOM_GRID, (0, 1), dtype, BATCH_THREADS, cpu_fft.MEASURE)
    assert measured.learned is not None
    wise = [
        plan_of(WISDOM_GRID, (0, 1), dtype, BATCH_THREADS, cpu_fft.WISDOM_ONLY, w)
        for w in (measured.learned, measured.learned)
    ]
    A = field(WISDOM_GRID, dtype)
    results = [plan(A.copy()) for plan in (measured, *wise)]
    assert np.array_equal(results[0], results[1])
    assert np.array_equal(results[1], results[2])


def test_wisdom_without_the_transform_is_a_lookup_error():
    """WISDOM_ONLY plans nothing it was not given: the caller measures then."""
    with pytest.raises(LookupError, match="no wisdom"):
        plan_of(WISDOM_GRID, (0, 1), np.complex64, 1, cpu_fft.WISDOM_ONLY, "")


def test_wisdom_of_another_build_is_ignored():
    """A file FFTW cannot import is planned without, rather than failing."""
    plan = plan_of(WISDOM_GRID, (0, 1), np.complex64, 1, cpu_fft.MEASURE, "(junk")
    A = field(WISDOM_GRID, np.complex64)
    assert error(plan(A.copy()), np.fft.fftn(A)) < TOLERANCE[np.complex64]


def test_an_unsupported_dtype_is_refused():
    with pytest.raises(ValueError, match="complex64 or complex128"):
        NativeTransform((8,), (1,), (0,), np.float64, True, 1)


@pytest.mark.parametrize(
    ("shape", "strides", "axes"),
    [
        ((4, 0), (8, 1), (1,)),
        ((4, 8), (8, 0), (1,)),
        ((4, 8), (8, 1), (2,)),
        ((4, 8), (8, 1), (1, 1)),
    ],
    ids=["empty transform", "zero stride", "axis out of range", "axis twice"],
)
def test_a_bad_layout_is_refused(shape, strides, axes):
    with pytest.raises(RuntimeError, match="an argument out of range"):
        NativeTransform(shape, strides, axes, np.complex64, True, 1)


def staged_rows(dtype, offset):
    """Return padded rows starting ``offset`` elements into their storage."""
    storage = np.zeros(offset + STAGED_ROWS * (STAGED_NY + PAD), dtype)
    rows = storage[offset:].reshape(STAGED_ROWS, STAGED_NY + PAD)[:, :STAGED_NY]
    rows[...] = field(rows.shape, dtype)
    return storage, rows


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("forward", [True, False], ids=["forward", "inverse"])
@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "unaligned"])
def test_staged_rows_transform_as_numpy_and_leave_the_pad(dtype, forward, offset):
    """Rows copied through the thread's buffer: numpy's result, the pad untouched."""
    storage, rows = staged_rows(dtype, offset)
    A = rows.copy()
    planner = cpu_fft.ESTIMATE | cpu_fft.STAGED
    strides = (STAGED_NY + PAD, 1)
    NativeTransform(rows.shape, strides, (1,), dtype, forward, 1, planner)(rows)
    expected = (
        np.fft.fft(A, axis=-1) if forward else np.fft.ifft(A, axis=-1) * STAGED_NY
    )
    assert error(rows, expected) < TOLERANCE[dtype]
    pads = storage[offset:].reshape(STAGED_ROWS, STAGED_NY + PAD)[:, STAGED_NY:]
    assert np.all(pads == 0), "the transform wrote into the pad"


@pytest.mark.parametrize("dtype", DTYPES)
def test_staged_plans_from_the_same_wisdom_give_the_same_bits(dtype):
    """A staged MEASURE plan's wisdom plans it again, staged, to the same bits."""
    shape, strides = (STAGED_ROWS, STAGED_NY), (STAGED_NY, 1)
    measure = cpu_fft.MEASURE | cpu_fft.STAGED
    measured = NativeTransform(shape, strides, (1,), dtype, True, 1, measure)
    assert measured.learned is not None
    wise = NativeTransform(
        shape,
        strides,
        (1,),
        dtype,
        True,
        1,
        cpu_fft.WISDOM_ONLY | cpu_fft.STAGED,
        measured.learned,
    )
    A = field(shape, dtype)
    assert np.array_equal(measured(A.copy()), wise(A.copy()))


def test_threads_executing_one_staged_plan_get_the_serial_result():
    """Each thread stages its rows through a buffer of its own."""
    planner = cpu_fft.ESTIMATE | cpu_fft.STAGED
    plan = plan_of(SHARED_GRID, (1,), np.complex64, 1, planner)
    inputs = [field(SHARED_GRID, np.complex64, seed) for seed in range(THREADS)]
    expected = [plan(A.copy()) for A in inputs]
    arrays = [A.copy() for A in inputs]
    barrier = threading.Barrier(THREADS)
    threads = [
        threading.Thread(target=transform_into, args=(plan, arrays, i, barrier))
        for i in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for got, want in zip(arrays, expected, strict=True):
        assert np.array_equal(got, want)


@pytest.mark.parametrize(
    ("shape", "strides", "axes"),
    [((4, 8), (8, 1), (0, 1)), ((4, 8), (8, 1), (0,)), ((4, 8), (16, 2), (1,))],
    ids=["two axes", "a strided axis", "a strided row"],
)
def test_a_staged_plan_off_one_contiguous_axis_is_refused(shape, strides, axes):
    planner = cpu_fft.ESTIMATE | cpu_fft.STAGED
    with pytest.raises(RuntimeError, match="an argument out of range"):
        NativeTransform(shape, strides, axes, np.complex64, True, 1, planner)


# Run in a child: plans MEASURE on one thread while the main one forks.
FORK_SCRIPT = f"""
import os, threading, warnings
import numpy as np
from NLSE.backends import cpu_fft
warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads running
shape = ({FORK_GRID}, {FORK_GRID})
strides = cpu_fft.contiguous_strides(shape)
threads = os.cpu_count()  # not the pool's count: asking for it would make the pool first
done = threading.Event()
def plan():
    for forward in [True, False] * {FORK_PLANS // 2}:
        cpu_fft.NativeTransform(shape, strides, (0, 1), np.complex64, forward,
                                threads, cpu_fft.MEASURE)
    done.set()
planner = threading.Thread(target=plan)
planner.start()
while not done.is_set():
    child = os.fork()
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
planner.join()
print("forked through planning")
"""


def test_a_fork_during_threaded_planning_does_not_deadlock():
    """The fork handlers take the planner's lock before the pool's (fft.cpp)."""
    result = subprocess.run(
        [sys.executable, "-c", FORK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=FORK_TIMEOUT_S,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "forked through planning" in result.stdout


# A library of the ABI before the transforms: exports only its version.
STUB_SOURCE = f"int nlse_cpu_abi_version(void) {{ return {ABI_WITHOUT_TRANSFORMS}; }}\n"


def test_a_library_without_the_transforms_is_refused_as_stale(tmp_path):
    """The loader's message, not ctypes' AttributeError, in a fresh process."""
    compiler = shutil.which("cc") or shutil.which("c++")
    assert compiler is not None, "the native build needs a C compiler"
    source = tmp_path / "stub.c"
    source.write_text(STUB_SOURCE)
    stub = tmp_path / library_filename("cpu")
    subprocess.run(
        [compiler, "-shared", "-fPIC", str(source), "-o", str(stub)], check=True
    )
    result = subprocess.run(
        [sys.executable, "-c", "from NLSE.backends import cpu_fft; cpu_fft.version()"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={**os.environ, LIB_DIR_ENV: str(tmp_path)},
    )
    assert result.returncode != 0
    assert "stale build" in result.stderr
    assert "AttributeError" not in result.stderr


def odd_batch_plan(planner, wisdom=None):
    """Return the complex64 plan of the batch of rows ODD_STRIDE apart."""
    return NativeTransform(
        (2, ODD_ROW), (ODD_STRIDE, 1), (1,), np.complex64, True, 1, planner, wisdom
    )


def test_a_batch_stepping_off_the_alignment_plans_its_unaligned_plan_into_wisdom():
    """Planned with the aligned one and kept, not measured on the first call.

    The aligned row's wisdom alone plans no such batch; the batch's own does,
    to numpy's result.
    """
    row = plan_of((ODD_ROW,), (0,), np.complex64, 1, cpu_fft.MEASURE)
    with pytest.raises(LookupError, match="no wisdom"):
        odd_batch_plan(cpu_fft.WISDOM_ONLY, row.learned)
    measured = odd_batch_plan(cpu_fft.MEASURE)
    plan = odd_batch_plan(cpu_fft.WISDOM_ONLY, measured.learned)
    batch = field(2 * ODD_STRIDE, np.complex64).reshape(2, ODD_STRIDE)[:, :ODD_ROW]
    expected = np.fft.fft(batch, axis=1)
    assert error(plan(batch), expected) < TOLERANCE[np.complex64]


# Plans a layout of argv[1] axes within argv[2] B more address space than the
# process has mapped, and prints the status.
BOUNDED_SCRIPT = """
import ctypes, os, resource, sys
import numpy as np
from NLSE.backends import cpu_fft

library = cpu_fft._library()
ndim = int(sys.argv[1])
ones = np.ones(ndim, np.int64)
lengths = ones.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
pages = int(open("/proc/self/statm").read().split()[0])
mapped = pages * os.sysconf("SC_PAGE_SIZE")
_, hard = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (mapped + int(sys.argv[2]), hard))
handle = ctypes.c_void_p()
status = library.nlse_cpu_fft_plan_create(
    0, ndim, lengths, lengths, 1, (ctypes.c_int * 1)(0), cpu_fft.FORWARD,
    cpu_fft.ESTIMATE, 1, None, None, ctypes.byref(handle),
)
print("status", status)
"""


@pytest.mark.skipif(
    sys.platform != "linux", reason="RLIMIT_AS bounds allocations on Linux only"
)
def test_an_allocation_failing_in_the_library_is_a_status():
    """No exception crosses the C boundary: std::bad_alloc is ENOMEM, not abort."""
    result = subprocess.run(
        [sys.executable, "-c", BOUNDED_SCRIPT, str(MANY_AXES), str(HEADROOM_BYTES)],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["status", str(ENOMEM)]
