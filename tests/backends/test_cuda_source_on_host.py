"""The CUDA nonlinear step and store callbacks, compiled for the host.

No CI machine has a CUDA device, so the source the device compiles is built
here as C++ behind a few definitions and held to the CPU kernels.
"""

import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest
from NLSE.kernels import cpu as cpu_kernels, moments, pair_peak, templating

COMPILER = shutil.which("c++")

pytestmark = pytest.mark.skipif(
    COMPILER is None or sys.platform == "win32",
    reason="needs a C++ compiler that builds a shared library ctypes can load",
)
# A shared library at any standard from C++11 (static_assert, brace returns).
COMPILE_FLAGS = ("-std=c++17", "-O1", "-shared", "-fPIC")

# What CUDA defines and a host compiler does not. The headers come first:
# libstdc++ uses __noinline__ as an attribute name.
CUDA_ON_HOST = """
#include <cmath>
#define __device__
#define __noinline__
struct float2 { float x, y; };
struct double2 { double x, y; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline double2 make_double2(double x, double y) { return {x, y}; }
static inline void host_sincosf(float a, float *s, float *c) {
    *s = sinf(a);
    *c = cosf(a);
}
static inline void host_sincos(double a, double *s, double *c) {
    *s = sin(a);
    *c = cos(a);
}
#define sincosf host_sincosf
#define sincos host_sincos
"""

# Calls one store callback over a whole array, as cuFFT does per element.
DRIVER = """
extern "C" void drive_{name}(void *out, unsigned long long n, void *info,
                             const {{{{FP2_TYPE}}}} *in) {{
    for (unsigned long long i = 0; i < n; ++i) {name}(out, i, in[i], info, 0);
}}
"""
SIZEOF_NONLINEAR = """
extern "C" unsigned long long sizeof_nonlinear() { return sizeof(NlseNonlinear); }
extern "C" unsigned long long sizeof_increment_nonlinear() {
    return sizeof(NlseIncrementNonlinear);
}
"""

V_SUFFIXES = (
    ("none", ""),
    ("real", templating.REAL_V_SUFFIX),
    ("complex", templating.COMPLEX_V_SUFFIX),
)
NONLINEAR_TWINS = {
    kind: templating.NONLINEAR_CALLBACK + suffix for kind, suffix in V_SUFFIXES
}
# The twins that add the increment to the field first (complex64's step).
INCREMENT_TWINS = {
    kind: templating.INCREMENT_NONLINEAR_CALLBACK + suffix
    for kind, suffix in V_SUFFIXES
}
CALLBACKS = (
    *templating.STORE_CALLBACKS.values(),
    templating.SEPARABLE_CALLBACK,
    templating.INCREMENT_SEPARABLE_CALLBACK,
    templating.INCREMENT_CALLBACK,
    *NONLINEAR_TWINS.values(),
    *INCREMENT_TWINS.values(),
)

NY, NX = 12, 20  # points; unequal, so a swapped row and column index shows
SEED = 0

# (dz, alpha, g, Isat): no loss, loss far from and on either side of the limit
# that picks how it is solved (2 * alpha * dz of 0.09 and 0.12 against
# _LOSS_SOLVED_LIMIT), gain and a backward step, with and without saturation.
STEPS = [
    (0.3, 0.0, 0.5, np.inf),
    (0.3, 0.05, 0.5, np.inf),
    (0.3, 0.05, 0.5, 2.0),
    (0.3, -0.05, 0.5, 2.0),
    (0.3, 0.15, 0.5, 2.0),
    (0.3, 0.2, 0.5, 2.0),
    (0.3, 1.0, 0.5, np.inf),
    (0.3, 1.0, 0.5, 2.0),
    (-0.3, 0.05, 0.5, 2.0),
    (-0.3, 1.0, 0.5, 2.0),
]

# Relative to the largest output, in units of the width's epsilon. Measured
# worst over every case here: 1.6 (Apple clang 21, arm64). A limit of 0.5 for
# 0.1 is 1.9e12 in the 0.12 case.
STEP_EPS = 50
# One or two complex products, against numpy's: measured 0.75.
PRODUCT_EPS = 8


@pytest.fixture(scope="module", params=["complex64", "complex128"])
def host(request, tmp_path_factory):
    """Build the callbacks at one width and return the library and the width."""
    dtype = np.dtype(request.param)
    drivers = "".join(DRIVER.format(name=name) for name in CALLBACKS)
    folder = tmp_path_factory.mktemp(f"cuda_{dtype.name}")
    source = folder / "callbacks.cpp"
    source.write_text(
        CUDA_ON_HOST
        + templating.store_callbacks_source(dtype)
        + templating.fill_types(drivers, dtype, "CUDA")
        + SIZEOF_NONLINEAR
    )
    library = folder / "callbacks.so"
    built = subprocess.run(
        [COMPILER, *COMPILE_FLAGS, "-o", library, source],
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        pytest.fail(f"{COMPILER} did not build the CUDA source:\n{built.stderr}")
    else:
        return ctypes.CDLL(str(library)), dtype


def drive(library, name, info, field):
    """Run one store callback over a field and return what it stored."""
    out = np.zeros_like(field)
    function = getattr(library, f"drive_{name}")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    function.restype = None
    function(out.ctypes.data, field.size, ctypes.addressof(info), field.ctypes.data)
    return out


def block(*words):
    """Return a callback's block of words, as the backend's kernel writes it."""
    return (ctypes.c_uint64 * templating.INFO_WORDS)(*words)


def random_complex(rng, shape, dtype):
    """Return a complex array of unit-variance parts."""
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)


def worst_eps(got, want):
    """Return the largest error over the largest value, in epsilons."""
    return np.abs(got - want).max() / np.abs(want).max() / np.finfo(got.dtype).eps


def potential(rng, kind, dtype):
    """Return a potential of one kind for a field of one width, or None."""
    real = np.finfo(dtype).dtype
    if kind == "none":
        return None
    if kind == "real":
        return (3 * rng.normal(size=(NY, NX))).astype(real)
    return (3 * rng.normal(size=(NY, NX)) + 0.3j * rng.normal(size=(NY, NX))).astype(
        dtype
    )


def test_the_block_is_the_size_of_the_struct(host):
    """The words the host packs fill the struct the device reads, exactly."""
    library, dtype = host
    library.sizeof_nonlinear.restype = ctypes.c_ulonglong
    library.sizeof_increment_nonlinear.restype = ctypes.c_ulonglong
    words = templating.nonlinear_words(0, dtype, dz=0.0, alpha=0.0, g=0.0, Isat=1.0)
    assert library.sizeof_nonlinear() == templating.WORD_BYTES * len(words)
    # and the field's address after them
    with_field = templating.WORD_BYTES * (len(words) + 1)
    assert library.sizeof_increment_nonlinear() == with_field


@pytest.mark.parametrize("kind", list(NONLINEAR_TWINS))
@pytest.mark.parametrize(("dz", "alpha", "g", "Isat"), STEPS)
def test_the_nonlinear_callback_is_the_cpu_step(host, kind, dz, alpha, g, Isat):
    """Each twin of the CUDA step gives what the CPU kernel gives."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = 1.5 * random_complex(rng, (NY, NX), dtype)
    V = potential(rng, kind, dtype)
    words = templating.nonlinear_words(
        0 if V is None else V.ctypes.data, dtype, dz=dz, alpha=alpha, g=g, Isat=Isat
    )
    got = drive(library, NONLINEAR_TWINS[kind], block(*words), field)
    want = field.copy()
    if V is None:
        cpu_kernels.square_mod_nl_prop(want, dz, alpha, g, Isat)
    else:
        cpu_kernels.square_mod_nl_prop_v(want, V, dz, alpha, g, Isat)
    assert worst_eps(got, want) < STEP_EPS


@pytest.mark.parametrize("kind", list(INCREMENT_TWINS))
@pytest.mark.parametrize(("dz", "alpha", "g", "Isat"), STEPS)
def test_the_increment_callback_steps_the_sum(host, kind, dz, alpha, g, Isat):
    """Each twin writes the CPU step of the field plus the increment to the field."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = 1.5 * random_complex(rng, (NY, NX), dtype)
    increment = 0.1 * random_complex(rng, (NY, NX), dtype)
    V = potential(rng, kind, dtype)
    words = templating.nonlinear_words(
        0 if V is None else V.ctypes.data, dtype, dz=dz, alpha=alpha, g=g, Isat=Isat
    )
    want = field + increment
    got = field.copy()
    out = drive(
        library, INCREMENT_TWINS[kind], block(*words, got.ctypes.data), increment
    )
    if V is None:
        cpu_kernels.square_mod_nl_prop(want, dz, alpha, g, Isat)
    else:
        cpu_kernels.square_mod_nl_prop_v(want, V, dz, alpha, g, Isat)
    assert worst_eps(got, want) < STEP_EPS
    assert not out.any(), "the transform's own output was written"


def test_the_increment_is_added_to_the_field(host):
    """The plain increment callback adds each element to the field, exactly."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = random_complex(rng, (NY, NX), dtype)
    increment = random_complex(rng, (NY, NX), dtype)
    got = field.copy()
    out = drive(
        library, templating.INCREMENT_CALLBACK, block(got.ctypes.data), increment
    )
    assert np.array_equal(got, field + increment)
    assert not out.any(), "the transform's own output was written"


@pytest.mark.parametrize("batch", [1, 3])
def test_the_propagator_callbacks_multiply_by_the_propagator(host, batch):
    """The plain callback indexes the field's shape, the batched one a member's."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = random_complex(rng, (batch, NY, NX), dtype)
    propagator = random_complex(rng, (NY, NX), dtype)
    info = block(propagator.ctypes.data, propagator.size)
    got = drive(library, templating.STORE_CALLBACKS[batch > 1], info, field)
    assert worst_eps(got, field * propagator) < PRODUCT_EPS


@pytest.mark.parametrize("batch", [1, 3])
def test_the_separable_callback_is_the_outer_product(host, batch):
    """Rows run over the batch and the first axis, columns over the last."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = random_complex(rng, (batch, NY, NX), dtype)
    rows = random_complex(rng, (batch, NY), dtype)
    columns = random_complex(rng, NX, dtype)
    info = block(rows.ctypes.data, columns.ctypes.data, NX)
    got = drive(library, templating.SEPARABLE_CALLBACK, info, field)
    assert worst_eps(got, field * rows[:, :, None] * columns) < PRODUCT_EPS


@pytest.mark.parametrize("batch", [1, 3])
def test_the_increment_separable_callback_is_its_sum_times_columns(host, batch):
    """(rows + offsets) columns: rows over the batch and the first axis."""
    library, dtype = host
    rng = np.random.default_rng(SEED)
    field = random_complex(rng, (batch, NY, NX), dtype)
    rows = random_complex(rng, (batch, NY), dtype)
    columns = random_complex(rng, NX, dtype)
    offsets = random_complex(rng, NX, dtype)
    info = block(rows.ctypes.data, columns.ctypes.data, offsets.ctypes.data, NX)
    got = drive(library, templating.INCREMENT_SEPARABLE_CALLBACK, info, field)
    want = field * (rows[:, :, None] + offsets) * columns
    assert worst_eps(got, want) < PRODUCT_EPS


# What the chi_medium kernel uses besides (shared_source/chi_medium.h): a
# launch's ids, a group's memory and barrier, and the 32-bit atomic max, as
# one host thread runs a launch of one-item groups.
CHI_ON_HOST = """
#include <cstring>
#define __global__
#define __shared__ static
struct uint3 { unsigned x, y, z; };
static uint3 threadIdx, blockIdx, blockDim, gridDim;
static inline void __syncthreads() {}
static inline unsigned __float_as_uint(float v) {
    unsigned u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}
static inline unsigned atomicMax(unsigned *p, unsigned v) {
    unsigned old = *p;
    *p = old > v ? old : v;
    return old;
}
"""

# Launches chi_medium over count elements, one group of one item each.
CHI_DRIVER = """
extern "C" void drive_chi({{FP2_TYPE}} *A, const {{FP_TYPE}} *potential,
                          const {{FP2_TYPE}} *table, const {{FP2_TYPE}} *below,
                          unsigned int *peak, {{FP_TYPE}} dz, {{FP_TYPE}} offset,
                          {{FP_TYPE}} step, int potential_kind, long long potential_size,
                          long long size, int points, int table_batched, long long count) {
    blockDim.x = 1;
    threadIdx.x = 0;
    for (long long b = 0; b < count; ++b) {
        blockIdx.x = (unsigned)b;
        chi_medium(A, potential, table, below, peak, dz, offset, step,
                   potential_kind, potential_size, size, points, table_batched,
                   count);
    }
}
"""

# The chi table's nodes, ln I from 1e-2 to 1e6 W/m^2 at 64 per decade, k/2 chi
# a hump of HUMP_RATE in 1/m peaking at I = 1e2 and 1e4, one per member, and
# the field's |A|^2 log-uniform over 1e-4 to 1e8, below, inside and above it.
CHI_NODES = np.linspace(np.log(1e-2), np.log(1e6), 8 * 64 + 1)
HUMP_RATE = 4.0
CHI_PEAKS = np.array([1e2, 1e4])
CHI_FIELD_DECADES = (-4, 8)
CHI_DZ = 0.3
# Against the CPU kernel, both stepping in the field's width with their own
# log and exp: relative, element-wise, measured worst (Apple clang 21, arm64)
# 2.8e-7 at complex64 and 6.9e-16 at complex128.
CHI_RTOL = {"complex64": 1e-5, "complex128": 1e-12}


@pytest.fixture(scope="module", params=["complex64", "complex128"])
def chi_host(request, tmp_path_factory):
    """Build chi_medium at one width and return the library and the width."""
    dtype = np.dtype(request.param)
    folder = tmp_path_factory.mktemp(f"cuda_chi_{dtype.name}")
    source = folder / "chi.cpp"
    source.write_text(
        CUDA_ON_HOST
        + CHI_ON_HOST
        + templating.chi_source(dtype, "CUDA")
        + templating.fill_types(CHI_DRIVER, dtype, "CUDA")
    )
    library = folder / "chi.so"
    built = subprocess.run(
        [COMPILER, *COMPILE_FLAGS, "-o", library, source],
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        pytest.fail(f"{COMPILER} did not build the CUDA chi source:\n{built.stderr}")
    else:
        return ctypes.CDLL(str(library)), dtype


def chi_inputs(dtype, kind):
    """Return a batched field, a potential of one kind, and the chi table's."""
    rng = np.random.default_rng(SEED)
    low, high = CHI_FIELD_DECADES
    sq = 10 ** rng.uniform(low, high, (len(CHI_PEAKS), NY, NX))
    field = (np.sqrt(sq) * np.exp(2j * np.pi * rng.uniform(size=sq.shape))).astype(
        dtype
    )
    field[0, 0, 0] = 0
    x = np.exp(CHI_NODES) / CHI_PEAKS[:, None]
    table = (HUMP_RATE * (1 + 1j) * x * np.exp(1 - x)).astype(dtype)
    below = (-table[:, 0]).astype(dtype)
    return field, potential(rng, kind, dtype), table, below


def drive_chi(library, field, V, table, below, offset, step):
    """Run the CUDA chi_medium over a field; return it and the peak's float."""
    out = field.copy()
    peak = np.zeros(1, np.uint32)
    real = ctypes.c_float if field.dtype == np.complex64 else ctypes.c_double
    function = library.drive_chi
    function.argtypes = (
        [ctypes.c_void_p] * 5
        + [real] * 3
        + [
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
    )
    function.restype = None
    kind = 0 if V is None else 2 if np.iscomplexobj(V) else 1
    function(
        out.ctypes.data,
        table.ctypes.data if V is None else V.ctypes.data,
        table.ctypes.data,
        below.ctypes.data,
        peak.ctypes.data,
        CHI_DZ,
        offset,
        step,
        kind,
        1 if V is None else V.size,
        field[0].size,
        table.shape[-1],
        1,
        field.size,
    )
    return out, peak.view(np.float32)


@pytest.mark.parametrize("kind", ["none", "real", "complex"])
def test_the_chi_kernel_is_the_cpu_step(chi_host, kind):
    """The CUDA chi_medium, batched table and peak, gives what the CPU's gives."""
    library, dtype = chi_host
    field, V, table, below = chi_inputs(dtype, kind)
    step = CHI_NODES[1] - CHI_NODES[0]
    offset = -CHI_NODES[0] / step
    got, peak = drive_chi(library, field, V, table, below, offset, step)
    want = field.copy()
    want_peak = np.zeros(1, np.float32)
    cpu_kernels.chi_medium(want, V, CHI_DZ, table, below, offset, step, want_peak)
    np.testing.assert_allclose(got, want, rtol=CHI_RTOL[dtype.name], atol=0)
    assert peak[0] == pytest.approx(want_peak[0], rel=float(np.finfo(np.float32).eps))


# Launches pair_peak, its groups of one item each, as the backend launches it.
PAIR_DRIVER = """
extern "C" void drive_pair_peak(const {{FP2_TYPE}} *A, const {{FP_TYPE}} *terms,
                                {{FP_TYPE}} *partials, int size, int set_step,
                                int point_step, int groups, int members) {
    blockDim.x = 1;
    threadIdx.x = 0;
    gridDim.x = (unsigned)groups;
    for (int m = 0; m < members; ++m) {
        blockIdx.y = (unsigned)m;
        for (int g = 0; g < groups; ++g) {
            blockIdx.x = (unsigned)g;
            pair_peak(A, terms, partials, size, set_step, point_step);
        }
    }
}
"""
# The pair's peak against the CPU's, in epsilons of the field's float: the root of
# a dozen roundings, squared.
PAIR_EPS = 16


@pytest.mark.parametrize("name", ["complex64", "complex128"])
@pytest.mark.parametrize("points", [(1, 1), (NY, NX)], ids=["members", "grid"])
def test_the_pair_peak_is_the_cpus(tmp_path, name, points):
    """CUDA's pair_peak kernel reduces a batch of pairs as the CPU's does."""
    dtype = np.dtype(name)
    source = tmp_path / "pair_peak.cpp"
    source.write_text(
        CUDA_ON_HOST
        + CHI_ON_HOST
        + templating.pair_peak_source(dtype, "CUDA")
        + templating.fill_types(PAIR_DRIVER, dtype, "CUDA")
    )
    library = tmp_path / "pair_peak.so"
    built = subprocess.run(
        [COMPILER, *COMPILE_FLAGS, "-o", library, source],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    rng = np.random.default_rng(SEED)
    members = 3
    field = random_complex(rng, (members, 2, NY, NX), dtype)
    constants = [0.1 + rng.random((members, *points)) for _ in range(pair_peak.TERMS)]
    terms = pair_peak.host_terms(constants, (members,), (NY, NX))
    values = terms.values.astype(np.finfo(dtype).dtype)
    partials = np.empty((members, moments.GROUPS), values.dtype)
    drive_pair = ctypes.CDLL(str(library)).drive_pair_peak
    drive_pair.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5
    drive_pair.restype = None
    drive_pair(
        *(array.ctypes.data for array in (field, values, partials)),
        NY * NX,
        *terms.steps,
        moments.GROUPS,
        members,
    )
    got = pair_peak.fold_roots(partials, terms.scale)
    want = cpu_kernels.pair_peak(field, terms)
    np.testing.assert_allclose(got, want, rtol=PAIR_EPS * np.finfo(dtype).eps)
