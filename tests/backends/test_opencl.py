"""Test optimized OpenCL kernels for correctness and performance."""

import functools
import gc
import weakref

import numpy as np
import pytest
from NLSE import NLSE, Splitting
from NLSE.backends import list_available_backends
from NLSE.kernels import templating

pytestmark = pytest.mark.skipif(
    "CL" not in list_available_backends(), reason="OpenCL not available"
)
# Skips the module where PyOpenCL is missing, which its import refuses.
OpenCLBackend = pytest.importorskip("NLSE.backends.opencl").OpenCLBackend
cl = pytest.importorskip("pyopencl")
cla = pytest.importorskip("pyopencl.array")
cl_kernels = pytest.importorskip("NLSE.kernels.cl")

# Contexts made after the first's is dropped: on Apple's OpenCL, 20 contexts
# made and dropped in turn, none of them holding a program, had one address.
RECREATED_CONTEXTS = 3
# Relative error of add_to_component against numpy: float32 rounding of one
# complex product and one add, which the device may fuse.
ADD_RTOL = 1e-6


class TestOptimizedKernelCorrectness:
    """Verify optimized kernels produce identical results to original."""

    def setup_method(self):
        """Set up OpenCL backend and test arrays."""
        self.backend = OpenCLBackend()
        self.queue = self.backend.queue
        self.N = 256

        # Create test data
        rng = np.random.RandomState(42)
        self.A_host = (
            rng.randn(self.N, self.N) + 1j * rng.randn(self.N, self.N)
        ).astype(np.complex64)
        self.A_sq_host = (np.abs(self.A_host) ** 2).astype(np.float32)
        self.V_host = rng.randn(self.N, self.N).astype(np.float32)

        # Test parameters
        self.dz = 1e-4
        self.alpha = 20.0
        self.g = 1e-3
        self.Isat = 1e4

    def test_nl_prop_correctness(self):
        """Test nl_prop optimized kernel vs CPU reference."""
        from NLSE.kernels import cpu as cpu_kernels
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        # Run CPU reference
        A_cpu = self.A_host.copy()
        cpu_kernels.nl_prop(
            A_cpu, self.A_sq_host, self.dz, self.alpha, self.V_host, self.g, self.Isat
        )

        # Run optimized OpenCL kernel
        A_opt = cla.to_device(self.queue, self.A_host.copy())
        A_sq = cla.to_device(self.queue, self.A_sq_host)
        V = cla.to_device(self.queue, self.V_host)
        opt_kernels = OpenCLKernels(self.backend.context, self.queue)

        opt_kernels.nl_prop(A_opt, A_sq, self.dz, self.alpha, V, self.g, self.Isat)
        result_opt = A_opt.get()

        # Compare results
        np.testing.assert_allclose(
            A_cpu,
            result_opt,
            rtol=1e-5,
            atol=1e-7,
            err_msg="Optimized nl_prop differs from CPU reference",
        )

    def test_nl_prop_without_v_correctness(self):
        """Test nl_prop_without_V optimized kernel vs CPU reference."""
        from NLSE.kernels import cpu as cpu_kernels
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        # Run CPU reference
        A_cpu = self.A_host.copy()
        cpu_kernels.nl_prop_without_V(
            A_cpu, self.A_sq_host, self.dz, self.alpha, self.g, self.Isat
        )

        # Run optimized OpenCL kernel
        A_opt = cla.to_device(self.queue, self.A_host.copy())
        A_sq = cla.to_device(self.queue, self.A_sq_host)
        opt_kernels = OpenCLKernels(self.backend.context, self.queue)

        opt_kernels.nl_prop_without_V(
            A_opt, A_sq, self.dz, self.alpha, self.g, self.Isat
        )
        result_opt = A_opt.get()

        # Compare results
        np.testing.assert_allclose(
            A_cpu,
            result_opt,
            rtol=1e-5,
            atol=1e-7,
            err_msg="Optimized nl_prop_without_V differs from CPU reference",
        )

    def test_square_mod_correctness(self):
        """Test square_mod optimized kernel vs CPU reference."""
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        # Compute CPU reference
        A_sq_cpu = np.abs(self.A_host) ** 2

        # Run optimized OpenCL kernel
        A = cla.to_device(self.queue, self.A_host)
        A_sq_opt = cla.zeros(self.queue, (self.N, self.N), np.float32)
        opt_kernels = OpenCLKernels(self.backend.context, self.queue)

        opt_kernels.square_mod(A, A_sq_opt)
        result_opt = A_sq_opt.get()

        # Compare results
        np.testing.assert_allclose(
            A_sq_cpu,
            result_opt,
            rtol=1e-6,
            atol=1e-8,
            err_msg="Optimized square_mod differs from CPU reference",
        )

    def test_nl_prop_c_correctness(self):
        """Test nl_prop_c optimized coupled kernel vs CPU reference."""
        from NLSE.kernels import cpu as cpu_kernels
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        # Create second component
        rng = np.random.RandomState(43)
        A2_host = (rng.randn(self.N, self.N) + 1j * rng.randn(self.N, self.N)).astype(
            np.complex64
        )
        A_sq_2_host = (np.abs(A2_host) ** 2).astype(np.float32)

        g11 = 1e-3
        g12 = 5e-4
        Isat1 = 1e4
        Isat2 = 2e4

        # Run CPU reference
        A1_cpu = self.A_host.copy()
        cpu_kernels.nl_prop_c(
            A1_cpu,
            self.A_sq_host,
            A_sq_2_host,
            self.dz,
            self.alpha,
            self.V_host,
            g11,
            g12,
            Isat1,
            Isat2,
        )

        # Run optimized OpenCL kernel
        A1_opt = cla.to_device(self.queue, self.A_host.copy())
        A_sq_1 = cla.to_device(self.queue, self.A_sq_host)
        A_sq_2 = cla.to_device(self.queue, A_sq_2_host)
        V = cla.to_device(self.queue, self.V_host)
        opt_kernels = OpenCLKernels(self.backend.context, self.queue)

        opt_kernels.nl_prop_c(
            A1_opt, A_sq_1, A_sq_2, self.dz, self.alpha, V, g11, g12, Isat1, Isat2
        )
        result_opt = A1_opt.get()

        # Compare results
        np.testing.assert_allclose(
            A1_cpu,
            result_opt,
            rtol=1e-5,
            atol=1e-7,
            err_msg="Optimized nl_prop_c differs from CPU reference",
        )

    def test_rabi_coupling_correctness(self):
        """Test native CL rabi_coupling kernel vs CPU reference."""
        from NLSE.kernels import cpu as cpu_kernels
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        # Create second component
        rng = np.random.RandomState(43)
        A2_host = (rng.randn(self.N, self.N) + 1j * rng.randn(self.N, self.N)).astype(
            np.complex64
        )

        dz = 1e-3
        omega = 5.0

        # Run CPU reference
        A1_cpu = self.A_host.copy()
        A2_cpu = A2_host.copy()
        cpu_kernels.rabi_coupling(A1_cpu, A2_cpu, dz, omega)

        # Run native OpenCL kernel
        A1_cl = cla.to_device(self.queue, self.A_host.copy())
        A2_cl = cla.to_device(self.queue, A2_host.copy())
        opt_kernels = OpenCLKernels(self.backend.context, self.queue)

        opt_kernels.rabi_coupling(A1_cl, A2_cl, dz, omega)

        # Compare results
        np.testing.assert_allclose(
            A1_cpu,
            A1_cl.get(),
            rtol=1e-5,
            atol=1e-7,
            err_msg="Native CL rabi_coupling A1 differs from CPU reference",
        )
        np.testing.assert_allclose(
            A2_cpu,
            A2_cl.get(),
            rtol=1e-5,
            atol=1e-7,
            err_msg="Native CL rabi_coupling A2 differs from CPU reference",
        )


class TestSharedGridBroadcast:
    """A grid shared by a batch is addressed with the launch's global offset."""

    # Named by their V-reading base; every twin of each is checked, since the
    # twins are generated from one body and must all carry the offset.
    SHARED_GRID_BASES = [
        "nl_prop",
        "square_mod_nl_prop",
        "rk4_nl_rhs",
        "square_mod_rk4_nl_rhs",
        "nl_prop_c",
        "rk4_nl_rhs_c",
        "coupled_nl_prop_c",
        "coupled_rk4_stage_c",
        templating.INCREMENT_PREFIX + "square_mod_nl_prop",
        templating.INCREMENT_PREFIX + "coupled_nl_prop_c",
    ]

    def test_shared_grid_reads_use_the_launch_offset(self):
        """Every kernel reading a shared grid must subtract the offset."""
        import re

        from NLSE.kernels.cl import COMPLEX_V_SUFFIX, REAL_V_SUFFIX, _get_kernel_source

        source = _get_kernel_source(np.complex64)
        assert "{{" not in source, "unsubstituted placeholder left in the source"
        bodies = dict(re.findall(r"__kernel void (\w+)\((.*?)\n\}", source, re.DOTALL))

        names = ["apply_propagator"] + [
            base + suffix
            for base in self.SHARED_GRID_BASES
            for suffix in (REAL_V_SUFFIX, COMPLEX_V_SUFFIX)
        ]
        for name in names:
            assert "get_global_offset(0)" in bodies[name], (
                f"{name} indexes its shared grid without the launch offset, so "
                f"a batched run reads the wrong slice"
            )

    def test_a_potentials_start_is_the_only_offset_a_kernel_takes(self):
        """No kernel takes a launch's offset; a potential comes with its start.

        A launch finds its slice of a grid from get_global_offset(0): the offset
        as an int argument cost apply_propagator its wide loads, 3x at 1024^2
        unbatched (commit 41fa968). A potential's start is the one exception,
        measured free (docs/optimization-log.md): OpenCL passes no pointer into
        a buffer, so a member's block of a batched V is its buffer and its
        start, which every read of that potential adds.
        """
        import re

        from NLSE.kernels.cl import _get_kernel_source

        source = _get_kernel_source(np.complex64)
        signatures = "".join(
            re.findall(r"__kernel void \w+\((.*?)\)\s*\{", source, re.DOTALL)
        )
        offsets = [
            name
            for name in re.findall(r"\bint (\w+)", signatures)
            if re.search("offset|start", name)
        ]
        assert not offsets, (
            f"kernels take {offsets} as arguments; a launch's offset comes from "
            f"get_global_offset(0), which keeps the index provably contiguous"
        )
        passed = re.findall(r"#define V_ARG\(v\) (.+)", source)
        assert passed and all("const int v##_start," in v for v in passed), (
            f"a potential is passed without its start: {passed}"
        )
        reads = re.findall(r"#define V_(?:PHASE|LOSS)\(v, i\) (.+)", source)
        assert reads and all("[(i) + v##_start]" in v for v in reads), (
            f"a potential's read does not add its start: {reads}"
        )
        bodies = dict(re.findall(r"__kernel void (\w+)\((.*?)\n\}", source, re.DOTALL))
        direct = [name for name, body in bodies.items() if re.search(r"\bV\d?\[", body)]
        assert bodies and not direct, (
            f"{direct} read a potential without V_PHASE or V_LOSS, so without its start"
        )

    def test_a_shared_grid_broadcasts_across_the_batch(self):
        """The batched launches must reproduce a numpy broadcast exactly."""
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        backend = OpenCLBackend()
        kernels = OpenCLKernels(backend.context, backend.queue)

        count, n = 3, 64
        rng = np.random.default_rng(0)
        field = (rng.random((count, n, n)) + 1j * rng.random((count, n, n))).astype(
            np.complex64
        )
        propagator = (rng.random((n, n)) + 1j * rng.random((n, n))).astype(np.complex64)

        A = cla.to_device(backend.queue, field.copy())
        kernels.apply_propagator(A, cla.to_device(backend.queue, propagator))

        np.testing.assert_allclose(
            A.get(),
            field * propagator,
            rtol=1e-6,
            err_msg="a shared propagator was not broadcast across the batch",
        )

    def test_an_unbatched_run_is_a_single_launch(self):
        """No batch axis means one launch at offset 0, as before broadcasting."""
        from NLSE.kernels.cl import OpenCLKernels
        from pyopencl import array as cla

        backend = OpenCLBackend()
        kernels = OpenCLKernels(backend.context, backend.queue)
        n = 64
        A = cla.to_device(backend.queue, np.ones((n, n), dtype=np.complex64))
        grid = cla.to_device(backend.queue, np.ones((n, n), dtype=np.complex64))

        launches = list(kernels._launches(A, grid=grid))
        assert len(launches) == 1, (
            f"an unbatched field produced {len(launches)} launches; it must "
            f"stay a single whole-field launch"
        )
        offset, global_size, _, _ = launches[0]
        assert offset == 0
        assert global_size == (n * n,)


# Expected argument types of one kernel per shape of signature, float32 written
# as FP and int32 as INT; complex128 has float64 for FP. From kernels.cl.
FP, INT = np.float32, np.int32
EXPECTED_ARG_DTYPES = {
    "rk4_axpy": [None, None, FP, None],
    "square_mod_nl_prop": [None, FP, FP, FP, FP],
    "square_mod_nl_prop_v": [None, None, INT, FP, FP, FP, FP],
    "square_mod_rk4_stage_cv": [None] * 3 + [INT] + [None] * 3 + [FP] * 5 + [INT],
    "coupled_nl_prop_c": [None, INT] + [FP] * 11 + [INT],
    "coupled_rk4_stage_c": [None] * 5 + [INT] + [FP] * 11 + [INT],
    "coupled_rk4_stage_c_v": [None] * 6 + [INT, None, INT, INT] + [FP] * 11 + [INT],
}


def _record_types(kernel, seen, original, dtypes):
    """Kernel.set_scalar_arg_dtypes that also records what it was given."""
    seen[kernel.function_name] = (list(dtypes), kernel.num_args)
    original(kernel, dtypes)


class TestTypedScalarArguments:
    """Every kernel takes its scalars typed, which pyopencl passes cheaply."""

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_every_kernel_is_typed_from_its_source(self, monkeypatch, dtype):
        """Each kernel gets one type per argument, the named ones as stated."""
        import pyopencl as cl
        from NLSE.kernels import templating
        from NLSE.kernels.cl import KERNEL_DECL, OpenCLKernels, _get_kernel_source

        backend = OpenCLBackend()
        kernels = OpenCLKernels(backend.context, backend.queue)
        if dtype == np.complex128 and not kernels._double_supported:
            pytest.skip("the device has no double precision")
        seen = {}
        original = cl.Kernel.set_scalar_arg_dtypes
        recorder = functools.partialmethod(_record_types, seen, original)
        monkeypatch.setattr(cl.Kernel, "set_scalar_arg_dtypes", recorder)
        kernels._get_kernels(dtype)

        names = templating.kernel_names(_get_kernel_source(dtype), KERNEL_DECL)
        assert sorted(seen) == sorted(names), "a kernel was left untyped"
        for name, (dtypes, num_args) in seen.items():
            assert len(dtypes) == num_args, f"{name}: {dtypes} for {num_args}"
        real = np.float32 if dtype == np.complex64 else np.float64
        for name, expected in EXPECTED_ARG_DTYPES.items():
            widened = [real if t is FP else t for t in expected]
            assert seen[name][0] == widened, f"{name}: {seen[name][0]}"

    def test_an_unmapped_parameter_type_is_refused(self):
        """A scalar type with no numpy twin raises rather than run untyped."""
        from NLSE.kernels import templating

        source = "__kernel void k(__global float* a, const long n) {}"
        with pytest.raises(ValueError, match="long n"):
            templating.kernel_arg_dtypes(source, "__kernel void")

    def test_a_count_mismatch_is_refused(self):
        """Types for fewer arguments than the kernel takes raise."""
        import pyopencl as cl
        from NLSE.kernels.cl import _typed_kernel

        backend = OpenCLBackend()
        source = "__kernel void k(__global float* a, const float b) {}"
        program = cl.Program(backend.context, source).build()
        with pytest.raises(RuntimeError, match="takes 2 arguments"):
            _typed_kernel(program, "k", [None])


# One field, a batch of 2d fields and a (2, 3) batch of 1d fields.
@pytest.mark.parametrize(
    ("shape", "grid_rank"), [((2, 8, 4), 2), ((3, 2, 8, 4), 2), ((2, 3, 2, 8), 1)]
)
@pytest.mark.parametrize("component", [0, 1])
def test_a_component_round_trips_through_the_device(shape, grid_rank, component):
    """take_component and put_component move the same block numpy indexes."""
    backend = OpenCLBackend()
    index = (..., component) + (slice(None),) * grid_rank
    rng = np.random.default_rng(0)
    host = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )
    field = backend.from_numpy(host.copy())

    part = backend.take_component(field, component, grid_rank)
    np.testing.assert_array_equal(part.get(), host[index])

    new = (2 * host[index]).astype(np.complex64)
    backend.put_component(field, component, grid_rank, backend.from_numpy(new))
    expected = host.copy()
    expected[index] = new
    np.testing.assert_array_equal(field.get(), expected)


# One field and a shared grid, a batch and a shared grid, a batch and a grid
# per member, a batch of rank 2 and a shared grid.
@pytest.mark.parametrize(
    ("shape", "profile_shape"),
    [
        ((2, 8, 4), (8, 4)),
        ((3, 2, 8, 4), (8, 4)),
        ((3, 2, 8, 4), (3, 8, 4)),
        ((2, 3, 2, 8, 4), (8, 4)),
    ],
)
@pytest.mark.parametrize("per_member", [False, True], ids=["one_scale", "per_member"])
@pytest.mark.parametrize("component", [0, 1])
def test_add_to_component_adds_what_numpy_adds(
    shape, profile_shape, per_member, component
):
    """The kernel adds each member's scale times the profile to the one component."""
    backend = OpenCLBackend()
    rng = np.random.default_rng(0)
    host = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )
    profile = (
        rng.standard_normal(profile_shape) + 1j * rng.standard_normal(profile_shape)
    ).astype(np.complex64)
    batch = shape[:-3] if per_member else ()
    scales = (rng.standard_normal(batch) + 1j * rng.standard_normal(batch)).astype(
        np.complex64
    )
    field = backend.from_numpy(host.copy())

    backend.add_to_component(field, component, 2, backend.from_numpy(profile), scales)
    expected = host.copy()
    expected[..., component, :, :] += scales[..., None, None] * profile
    np.testing.assert_allclose(field.get(), expected, rtol=ADD_RTOL)


def test_add_to_component_uploads_nothing_for_one_scale(monkeypatch):
    """One scale is a launch argument: no buffer goes to the device for it."""
    backend = OpenCLBackend()
    uploads = []
    monkeypatch.setattr(
        backend.kernels, "_upload_scales", lambda *args: uploads.append(args)
    )
    field = backend.from_numpy(np.zeros((2, 8, 4), np.complex64))
    profile = backend.from_numpy(np.ones((8, 4), np.complex64))
    backend.add_to_component(field, 1, 2, profile, np.asarray(2j, np.complex64))
    assert uploads == []
    np.testing.assert_array_equal(field.get()[1], np.full((8, 4), 2j, np.complex64))


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_add_to_component_casts_another_dtype(dtype):
    """A real or wider profile is added at the field's precision, as numpy adds it."""
    backend = OpenCLBackend()
    if dtype == np.complex128 and not backend.kernels._double_supported:
        pytest.skip("the device has no double precision")
    rng = np.random.default_rng(0)
    host = (rng.standard_normal((2, 8, 4)) * (1 + 1j)).astype(np.complex64)
    profile = backend.from_numpy(rng.standard_normal((8, 4)).astype(dtype))
    scale = np.asarray(complex(0.5, 0.25), np.complex64)
    field = backend.from_numpy(host.copy())

    backend.add_to_component(field, 1, 2, profile, scale)
    expected = host.copy()
    expected[1] += scale * profile.get()
    np.testing.assert_allclose(field.get(), expected, rtol=ADD_RTOL)


def refuse_to_build(context, dtype):
    """Stand in for _compile_kernels where no test should reach it."""
    raise AssertionError(f"built kernels.cl's program for {dtype}")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_add_noise_builds_only_the_noise_program(monkeypatch, dtype):
    """add_noise checks the device's width without building kernels.cl's program."""
    backend = OpenCLBackend()
    if dtype == np.complex128 and not backend.kernels._double_supported:
        pytest.skip("the device has no double precision")
    monkeypatch.setattr(backend.kernels, "_kernels", {})
    monkeypatch.setattr(backend.kernels, "_noise_kernels", {})
    monkeypatch.setattr("NLSE.kernels.cl._compile_kernels", refuse_to_build)
    field = backend.from_numpy(np.zeros((2, 8, 8), dtype))

    backend.kernels.add_noise(field, 2, np.ones(2), 1, 0)
    assert np.all(field.get() != 0), "add_noise added no noise"


def test_add_noise_refuses_complex128_without_double_precision(monkeypatch):
    """A device without fp64 refuses a complex128 field, as the other kernels do."""
    backend = OpenCLBackend()
    monkeypatch.setattr(backend.kernels, "_double_supported", False)
    monkeypatch.setattr(backend.kernels, "_noise_kernels", {})
    field = backend.from_numpy(np.zeros((2, 8, 8), np.complex128))

    with pytest.raises(RuntimeError, match="Double precision"):
        backend.kernels.add_noise(field, 2, np.ones(2), 1, 0)


def program_builders():
    """Return cl.py's three cached builders, each taking (context, dtype)."""
    shared = functools.partial(
        cl_kernels._compile_shared, render=templating.moments_source
    )
    return [cl_kernels._compile_kernels, cl_kernels._compile_noise, shared]


@pytest.mark.parametrize(
    "build", program_builders(), ids=["kernels", "noise", "shared"]
)
def test_a_program_cache_keeps_the_context_it_keys_on(build):
    """A dropped context stays alive in the cache; each new one gets its own program.

    Kept alive, its address cannot go to a context made later, which would
    then be served a program of the dead one.
    """
    context = cl.create_some_context(interactive=False)
    kept = weakref.ref(context)
    build(context, np.complex64)
    del context
    gc.collect()
    assert kept() is not None
    for _ in range(RECREATED_CONTEXTS):
        context = cl.create_some_context(interactive=False)
        program = build(context, np.complex64)
        assert program.get_info(cl.program_info.CONTEXT) == context
        del context, program
        gc.collect()


# The increment kernels' problem: a batch of two on a shared grid, so each
# member takes a launch at its offset, and a lossy, saturating step with every
# term of the nonlinear step on. dz, alpha, g, Isat; no unit, no source.
INCREMENT_SHAPE = (2, 16, 16)
INCREMENT_PHYSICS = (0.05, 3.0, 0.7, 2.0)
# The coupled pair's alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 and half
# Rabi coupling, as split_step_coupled_fused takes them.
COUPLED_PHYSICS = (3.0, 1.5, 0.7, 0.4, 0.3, 0.9, 2.0, 5.0, 4.0)
# linear_increment_step against numpy in complex128: complex64 round-off of
# two transforms, relative to the field's largest value.
INCREMENT_STEP_ATOL = 1e-5
# Field grids of the linear step: square, (2, 8, 32) not square, whose N_fft
# no one axis squared gives, and (2, 12, 20) of no power of two, whose 1/N
# float32 rounds.
INCREMENT_GRIDS = [INCREMENT_SHAPE, (2, 8, 32), (2, 12, 20)]
# The solver run: NY x NX neither square nor a power of two, a batch of two
# under a shared real potential. The window and step turn k-space's corner by
# 0.59 rad (|P - 1|); the potential's phase is k/2 V dz, 0.1 rad a step.
SOLVER_GRID = (20, 24)
SOLVER_BATCH = 2
SOLVER_WINDOW = 100e-6  # m
SOLVER_STEP = 1e-5  # m
SOLVER_STEPS = 8
SOLVER_V = 2.5e-3  # dimensionless, the potential's standard deviation
# Relative to the field's largest value, against CPU at complex128: measured
# 5.0e-7 (Lie) and 7.4e-7 (Strang) on an M3 Max. A doubled field, NY^2 for
# N and 1/N rounded to a power of two each fail it.
SOLVER_RTOL = 1e-5


def _noise(rng, shape, dtype=np.complex64):
    """Return complex normal noise of a shape and dtype."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def _potential(queue, rng, kind, shape):
    """Return a real or complex potential on the device, or None for none."""
    if kind is None:
        return None
    else:
        dtype = np.float32 if kind == "real" else np.complex64
        values = rng.standard_normal(shape) if kind == "real" else _noise(rng, shape)
        return cla.to_device(queue, values.astype(dtype))


class TestIncrementKernels:
    """complex64's fused kernels step A + increment as the plain ones step a sum.

    The increment twins share their plain twins' body
    (``templating.expand_increment_blocks``): bit-equal results check the add.
    """

    def setup_method(self):
        """Take the backend's kernels and a seeded generator."""
        self.backend = OpenCLBackend()
        self.kernels = self.backend.kernels
        self.queue = self.backend.queue
        self.rng = np.random.default_rng(3)

    @pytest.mark.parametrize("kind", [None, "real", "complex"])
    def test_increment_nl_prop_steps_the_sum(self, kind):
        """increment_nl_prop(A, B) is _nonlinear_step of A + B, to the bit."""
        A, B = (_noise(self.rng, INCREMENT_SHAPE) for _ in range(2))
        V = _potential(self.queue, self.rng, kind, INCREMENT_SHAPE[1:])
        fused = cla.to_device(self.queue, A)
        increment = cla.to_device(self.queue, B)
        self.kernels.increment_nl_prop(fused, increment, V, *INCREMENT_PHYSICS)
        plain = cla.to_device(self.queue, A + B)
        self.kernels._nonlinear_step(plain, V, *INCREMENT_PHYSICS)
        np.testing.assert_array_equal(fused.get(), plain.get())

    @pytest.mark.parametrize("kind", [None, "real"])
    @pytest.mark.parametrize("placement", list(templating.RabiPlacement))
    def test_the_coupled_increment_steps_the_sum(self, kind, placement):
        """coupled_nl_prop_c's increment twin of A, B is its plain one of A + B."""
        shape = (2, 2, *INCREMENT_SHAPE[1:])
        A, B = (_noise(self.rng, shape) for _ in range(2))
        V1, V2 = (_potential(self.queue, self.rng, kind, shape[2:]) for _ in range(2))
        step = (V1, V2, INCREMENT_PHYSICS[0], COUPLED_PHYSICS, placement, 2)
        fused = cla.to_device(self.queue, A)
        increment = cla.to_device(self.queue, B)
        self.kernels._coupled_nonlinear(fused, *step, increment)
        plain = cla.to_device(self.queue, A + B)
        self.kernels._coupled_nonlinear(plain, *step)
        np.testing.assert_array_equal(fused.get(), plain.get())

    @pytest.mark.parametrize("shape", INCREMENT_GRIDS)
    @pytest.mark.parametrize("unnorm_ifft", [False, True])
    def test_linear_increment_step_adds_the_increment(self, unnorm_ifft, shape):
        """A + IFFT(M FFT(A)), M divided by the points where the inverse is not."""
        A = _noise(self.rng, shape)
        M = (0.1 * _noise(self.rng, shape[1:])).astype(np.complex64)
        points = np.prod(shape[1:])
        given = M / points if unnorm_ifft else M
        plan = self.backend.build_fft(A.shape, (-2, -1), A.dtype)[0]
        field = cla.to_device(self.queue, A)
        increment = cla.to_device(self.queue, given.astype(np.complex64))
        self.kernels.linear_increment_step(field, increment, plan, unnorm_ifft)
        exact = A + np.fft.ifft2(M.astype(np.complex128) * np.fft.fft2(A))
        np.testing.assert_allclose(
            field.get(), exact, atol=INCREMENT_STEP_ATOL * np.abs(A).max()
        )

    def test_linear_increment_step_refuses_complex128(self):
        """complex128 multiplies by P: an increment there is a caller's mistake."""
        plan = self.backend.build_fft((4, 4), (-2, -1), np.complex64)[0]
        A = cla.empty(self.queue, (4, 4), np.complex128)
        with pytest.raises(ValueError, match="complex64"):
            self.kernels.linear_increment_step(A, A, plan)

    def test_the_buffer_is_allocated_once_per_shape(self):
        """Steps reuse one field-sized buffer; nothing is allocated in a step."""
        plan = self.backend.build_fft(INCREMENT_SHAPE, (-2, -1), np.complex64)[0]
        field = cla.to_device(self.queue, _noise(self.rng, INCREMENT_SHAPE))
        M = cla.zeros(self.queue, INCREMENT_SHAPE[1:], np.complex64)
        kernels = cl_kernels.OpenCLKernels(self.backend.context, self.queue)
        kernels.linear_increment_step(field, M, plan)
        (first,) = kernels._increments.values()
        kernels.linear_increment_step(field, M, plan)
        (second,) = kernels._increments.values()
        assert second is first

    def test_only_the_latest_buffers_are_kept(self):
        """A shape stepped once does not hold its field for the backend's life."""
        kernels = cl_kernels.OpenCLKernels(self.backend.context, self.queue)
        grids = INCREMENT_GRIDS * 2
        for shape in grids:
            plan = self.backend.build_fft(shape, (-2, -1), np.complex64)[0]
            field = cla.to_device(self.queue, _noise(self.rng, shape))
            M = cla.zeros(self.queue, shape[1:], np.complex64)
            kernels.linear_increment_step(field, M, plan)
        held = [key[0] for key in kernels._increments]
        assert held == grids[-cl_kernels.INCREMENT_BUFFERS :]


@pytest.mark.filterwarnings("ignore:splitting=Splitting.* on a complex128 field")
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_batch_under_a_potential_steps_as_complex128_does(splitting):
    """complex64 on OpenCL follows CPU's complex128 run of the same solver.

    Catches a step that adds A twice (P in place of P - 1) and a 1/N not
    the grid's, which a square grid of a power of two hides.
    """
    rng = np.random.default_rng(5)
    shape = (SOLVER_BATCH, *SOLVER_GRID)
    field = _noise(rng, shape, np.complex128)
    V = SOLVER_V * rng.standard_normal(SOLVER_GRID)
    runs = {}
    for backend, dtype, real in (
        ("CL", np.complex64, np.float32),
        ("CPU", np.complex128, np.float64),
    ):
        simu = NLSE(
            alpha=20,
            power=1,
            window=SOLVER_WINDOW,
            n2=0,
            V=V.astype(real),
            L=SOLVER_STEPS * SOLVER_STEP,
            NX=SOLVER_GRID[1],
            NY=SOLVER_GRID[0],
            Isat=1e4,
            backend=backend,
        )
        out = simu.out_field(
            field.astype(dtype),
            simu.L,
            delta_z=SOLVER_STEP,
            splitting=splitting,
            verbose=False,
            normalize=False,
        )
        runs[backend] = np.asarray(out)
    np.testing.assert_allclose(
        runs["CL"], runs["CPU"], atol=SOLVER_RTOL * np.abs(runs["CPU"]).max()
    )
