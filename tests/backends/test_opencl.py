"""Test optimized OpenCL kernels for correctness and performance."""

import functools
import gc
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import helpers
import numpy as np
import pytest
from helpers import stub_tuner
from NLSE import NLSE, Method, NLSE_radial, Splitting
from NLSE.backends import get_backend, list_available_backends
from NLSE.kernels import templating

pytestmark = pytest.mark.skipif(
    "CL" not in list_available_backends(), reason="OpenCL not available"
)
# Skips the module where PyOpenCL is missing, which its import refuses.
OpenCLBackend = pytest.importorskip("NLSE.backends.opencl").OpenCLBackend
cl = pytest.importorskip("pyopencl")
cla = pytest.importorskip("pyopencl.array")
cl_kernels = pytest.importorskip("NLSE.kernels.cl")
cl_fused_axis = pytest.importorskip("NLSE.kernels.cl_fused_axis")
cl_backend = pytest.importorskip("NLSE.backends.opencl")
VkFFTApp = pytest.importorskip("pyvkfft.opencl").VkFFTApp

# Relative error of add_to_component against numpy: float32 rounding of one
# complex product and one add, which the device may fuse.
ADD_RTOL = 1e-6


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
        """Every kernel reading a shared grid must read it at GRID_ID."""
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
            assert "GRID_ID" in bodies[name], (
                f"{name} indexes its shared grid without the launch offset, so "
                f"a batched run reads the wrong slice"
            )
        for name, body in bodies.items():
            assert "get_global_offset" not in body, (
                f"{name} reads the launch offset itself: a grid is read at GRID_ID"
            )

    def test_a_potentials_start_is_the_only_offset_a_kernel_takes(self):
        """No kernel takes a launch's offset; a potential comes with its start.

        A launch finds its slice of a grid from get_global_offset(0): the offset
        as an int argument cost apply_propagator its wide loads, 3x at 1024^2
        unbatched (commit 41fa968). A potential's start is the one exception,
        measured free (docs/optimization-log.md): OpenCL passes no pointer into
        a buffer, so a member's block of a batched V is its buffer and its
        start, which every read of that potential adds. A grid twin's medium
        terms are read as V is, each with its start.
        """
        import re

        from NLSE.kernels.cl import _get_kernel_source

        source = _get_kernel_source(np.complex64)
        signatures = "".join(
            re.findall(r"__kernel void \w+\((.*?)\)\s*\{", source, re.DOTALL)
        )
        terms = set(re.findall(r"const \w+\* (\w+), const int \1_start", signatures))
        offsets = [
            name
            for name in re.findall(r"\bint (\w+)", signatures)
            if re.search("offset|start", name) and name[: -len("_start")] not in terms
        ]
        assert terms == {"alpha", "alpha2", "g", "g11", "g12", "Isat", "Isat1", "Isat2"}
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
    "grid_square_mod_rk4_stage": [None] * 5 + [None, INT] * 3 + [FP] * 2 + [INT],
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
        source = "__kernel void k(__global float* a, const long n) {}"
        with pytest.raises(ValueError, match="long n"):
            templating.kernel_arg_dtypes(source, "__kernel void")

    def test_a_count_mismatch_is_refused(self):
        """Types for fewer arguments than the kernel takes raise."""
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
        ((2, 8, 4), (4,)),
        ((2, 8, 4), (8, 1)),
        ((2, 8, 4), (1, 1)),
        ((3, 2, 8, 4), (1, 4)),
        ((3, 2, 8, 4), (3, 1, 4)),
        ((3, 2, 8, 4), (3, 8, 1)),
        ((2, 3, 2, 8, 4), (3, 8, 4)),
        ((2, 3, 2, 8, 4), (2, 1, 1, 4)),
        # As many points as one grid, its members' rows.
        ((8, 2, 8, 4), (8, 1, 4)),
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


def test_add_to_component_refuses_a_profile_that_does_not_broadcast():
    """Two grids for three members raise."""
    backend = OpenCLBackend()
    field = backend.from_numpy(np.zeros((3, 2, 8, 4), np.complex64))
    profile = backend.from_numpy(np.ones((2, 8, 4), np.complex64))
    with pytest.raises(ValueError, match="does not broadcast"):
        backend.add_to_component(field, 1, 2, profile, np.asarray(1j, np.complex64))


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


def test_a_dropped_backend_frees_its_context():
    """No program outlives its backend, so a dropped backend's context is freed.

    A module cache of programs kept every context alive: 16 fds each on NVIDIA,
    which ran the box's suite into its limit of 1024 open files.
    """
    backend = OpenCLBackend()
    kernels = backend.kernels
    kernels._get_kernels(np.complex64)
    kernels._moments_kernel(np.complex64)
    kernels._chi_kernel(np.complex64)
    kernels.add_noise(
        backend.from_numpy(np.zeros((2, 8, 8), np.complex64)), 2, np.ones(2), 1, 0
    )
    context = weakref.ref(backend.context)
    del backend, kernels
    gc.collect()
    assert context() is None, "a dropped backend kept its context alive"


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
        self.kernels._launch_coupled_nonlinear(fused, *step, increment)
        plain = cla.to_device(self.queue, A + B)
        self.kernels.coupled_nonlinear_step(plain, *step)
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


RADIAL_WINDOW = 6e-3  # m, the disc's diameter
RADIAL_NODES = 64
RADIAL_PEAK_TOL = 2.2e-5  # of the peak, BACKEND_TOL of tests/physics/test_radial.py
RADIAL_ROWS = (1, 2, 3, 4)


def radial_solver(backend):
    """Return an NLSE_radial on a backend, on RADIAL_NODES nodes."""
    return NLSE_radial(
        alpha=0.0,
        power=1.0,
        window=RADIAL_WINDOW,
        n2=0.0,
        V=None,
        L=1.0,
        NX=RADIAL_NODES,
        backend=backend,
    )


def radial_run(simu, multiplier, fields):
    """Apply NLSE_radial's multiplier to each field, one after the other.

    Args:
        simu (NLSE_radial): The solver.
        multiplier (np.ndarray): (RADIAL_NODES,) complex64 multiplier.
        fields (list): complex64 fields (rows, RADIAL_NODES).

    Returns:
        list: Each field's result on the host, taken before the next field runs.
    """
    backend = simu._backend
    return [
        backend.to_numpy(
            simu._radial_multiply(
                backend.from_numpy(field.copy()), backend.from_numpy(multiplier), False
            )
        )
        for field in fields
    ]


class HeldAtScratch:
    """_field_scratch of a kernels object, noting if the launch lock is held."""

    def __init__(self, kernels):
        self.scratch = kernels._field_scratch
        self.held = []

    def __call__(self, A):
        self.held.append(cl_kernels.LAUNCH_LOCK._is_owned())
        return self.scratch(A)


def radial_fields():
    """Return a complex64 multiplier and one random field per RADIAL_ROWS."""
    rng = np.random.default_rng(0)
    multiplier = np.exp(1j * rng.uniform(0, 2 * np.pi, RADIAL_NODES))
    fields = [
        (rng.standard_normal((rows, RADIAL_NODES)) + 0j).astype(np.complex64)
        for rows in RADIAL_ROWS
    ]
    return multiplier.astype(np.complex64), fields


def test_the_radial_spectrum_is_one_of_the_recent_buffers():
    """Fields of 1 to 4 rows keep INCREMENT_BUFFERS buffers, and match the CPU's."""
    multiplier, fields = radial_fields()
    simu = radial_solver("CL")
    on_cl = radial_run(simu, multiplier, fields)
    on_cpu = radial_run(radial_solver("CPU"), multiplier, fields)
    held = [key[0] for key in simu._backend.kernels._increments]
    recent = [(rows, RADIAL_NODES) for rows in RADIAL_ROWS]
    assert held == recent[-cl_kernels.INCREMENT_BUFFERS :]
    for cl_result, cpu_result in zip(on_cl, on_cpu, strict=True):
        np.testing.assert_allclose(
            cl_result, cpu_result, atol=RADIAL_PEAK_TOL * np.abs(cpu_result).max()
        )


def test_the_radial_spectrum_is_taken_under_the_lock(monkeypatch):
    """Every field's spectrum buffer is chosen with the lock held."""
    multiplier, fields = radial_fields()
    simu = radial_solver("CL")
    kernels = simu._backend.kernels
    spy = HeldAtScratch(kernels)
    monkeypatch.setattr(kernels, "_field_scratch", spy)
    radial_run(simu, multiplier, fields)
    assert spy.held == [True] * len(fields)


LOCK_GRID = 32
LOCK_STEP = 1e-4  # m
LOCK_NL_LENGTH = 1e-4  # m
PASSES_GRID = 256  # the shortest the fused passes take


def _record_launch(kernel, seen, original, *args, **kwargs):
    """cl.Kernel.__call__ that also notes whether the launch lock is held."""
    seen.append((kernel.function_name, cl_kernels.LAUNCH_LOCK._is_owned()))
    return original(kernel, *args, **kwargs)


def _record_transform(app, seen, name, original, *args):
    """A VkFFTApp transform that also notes whether the launch lock is held."""
    seen.append((name, cl_kernels.LAUNCH_LOCK._is_owned()))
    return original(app, *args)


def _record_upload(seen, original, values, device):
    """_upload_scales that also notes whether the launch lock is held."""
    seen.append(("upload", cl_kernels.LAUNCH_LOCK._is_owned()))
    return original(values, device)


def _split_step(size, **changes):
    """Run one complex64 split step of an NLSE on a size x size grid."""
    simu = NLSE(
        alpha=20.0,
        power=1.0,
        window=4e-3,
        n2=-1.6e-9,
        V=None,
        L=LOCK_STEP,
        NX=size,
        NY=size,
        backend="CL",
        **changes,
    )
    field = np.ones((size, size), np.complex64)
    simu.out_field(field, LOCK_STEP, LOCK_STEP, verbose=False)


def _record_launches(monkeypatch, backend):
    """Return the list every launch, transform and upload is noted in from now on."""
    seen = []
    # The backend is shared: kernels and passes built before are dropped.
    monkeypatch.setattr(backend, "_kernels", None)
    launch = functools.partialmethod(_record_launch, seen, cl.Kernel.__call__)
    monkeypatch.setattr(cl.Kernel, "__call__", launch)
    for name in ("fft", "ifft"):
        transform = functools.partialmethod(
            _record_transform, seen, name, getattr(VkFFTApp, name)
        )
        monkeypatch.setattr(VkFFTApp, name, transform)
    upload = functools.partial(_record_upload, seen, backend.kernels._upload_scales)
    monkeypatch.setattr(backend.kernels, "_upload_scales", upload)
    return seen


def test_every_launch_holds_the_lock(monkeypatch):
    """Kernels, array kernels, transforms and uploads all run with the lock held."""
    backend = get_backend("CL")
    seen = _record_launches(monkeypatch, backend)

    simu = NLSE(
        alpha=20.0,
        power=1.0,
        window=4e-3,
        n2=-1.6e-9,
        V=None,
        L=LOCK_STEP,
        NX=LOCK_GRID,
        NY=LOCK_GRID,
        backend="CL",
    )
    field = np.ones((LOCK_GRID, LOCK_GRID), np.complex64)
    for method in (Method.SPLIT_STEP, Method.RK4):
        simu.out_field(field, LOCK_STEP, LOCK_STEP, method=method, verbose=False)
    _split_step(LOCK_GRID, nl_length=LOCK_NL_LENGTH)
    if backend._fused_axis is not None:
        stub_tuner(monkeypatch)
        _split_step(PASSES_GRID)
        assert any("pass" in name for name, _ in seen), "the passes did not serve"
    plan = backend.build_fft(field.shape, (-2, -1), np.complex64)[0]
    source, dest = backend.from_numpy(field), backend.from_numpy(field.copy())
    plan.fft(source, source)
    plan.ifft(source, source)
    plan.ifft_unnorm(source, source)
    plan.fft_oop(source, dest)
    (source * source.conj()).real
    backend.norm(source)
    pair = backend.from_numpy(np.stack([field, field]))
    backend.kernels.add_noise(pair, 2, np.ones(2, np.float32), 0, 0)
    backend.add_to_component(pair, 1, 2, source, np.asarray(1j, np.complex64))
    batch = backend.from_numpy(np.zeros((3, 2, *field.shape), np.complex64))
    backend.add_to_component(batch, 1, 2, source, np.ones(3, np.complex64))

    names = {name for name, _ in seen}
    assert {"fft", "ifft", "upload", "add_noise", "add_to_component"} <= names
    assert [name for name, held in seen if not held] == []
    assert not cl_kernels.LAUNCH_LOCK._is_owned()


def _record_hook(held, kernel, queue, global_size, local_size, *args, wait_for=None):
    """A user's array-kernel hook that notes whether the launch lock is held."""
    held.append(cl_kernels.LAUNCH_LOCK._is_owned())
    return kernel(queue, global_size, local_size, *args, wait_for=wait_for)


def test_a_hook_set_before_ours_runs_under_the_lock(monkeypatch):
    """The array-kernel hook NLSE found at import is still called, lock held."""
    held = []
    hook = functools.partial(_record_hook, held)
    monkeypatch.setattr(cl_kernels, "_ARRAY_KERNEL_HOOK", hook)
    field = get_backend("CL").from_numpy(np.ones(4, np.complex64))
    field * field
    assert held == [True]


class HoldCounter:
    """A re-entrant lock counting the times it is taken from free; one thread only."""

    def __init__(self):
        self.lock = threading.RLock()
        self.depth = 0
        self.holds = 0

    def __enter__(self):
        """Take the lock, counting a new hold where it was free."""
        self.lock.acquire()
        self.holds += self.depth == 0
        self.depth += 1

    def __exit__(self, *exc):
        """Release one level."""
        self.depth -= 1
        self.lock.release()


def _record_hold(counter, transfers, original, *args, **kwargs):
    """A transfer that also notes the hold it runs in, 0 where in none."""
    transfers.append(counter.holds if counter.depth else 0)
    return original(*args, **kwargs)


def _scratch_call(method, backend, value):
    """Return a kernels method, bound to arguments that make it launch.

    Args:
        method (str): Name of the OpenCLKernels method.
        backend (OpenCLBackend): The backend.
        value (float): The held scales' value: a new one is uploaded again.

    Returns:
        functools.partial: The call.
    """
    kernels = backend.kernels
    grid = (LOCK_GRID, LOCK_GRID)
    pair = backend.from_numpy(np.ones((2, *grid), np.complex64))
    field = backend.from_numpy(np.ones(grid, np.complex64))
    zeros = backend.from_numpy(np.zeros(grid, np.complex64))
    plan = backend.build_fft(grid, (-2, -1), np.complex64)[0]
    pair_plan = backend.build_fft((2, *grid), (-2, -1), np.complex64)[0]
    match method:
        case "linear_increment_step":
            args = (field, zeros, plan)
        case "intensity_moments":
            args = (pair, 2)
        case "split_step_fused":
            args = (field, zeros, None, *INCREMENT_PHYSICS, Splitting.LIE, plan)
        case "split_step_coupled_fused":
            physics = COUPLED_PHYSICS[:-1]
            args = (pair, zeros, None, None, LOCK_STEP, *physics, Splitting.LIE)
            args = (*args, pair_plan)
        case "radial_multiply":
            real = np.ones(grid, np.float32)
            matrix, scale = backend.from_numpy(real), backend.from_numpy(real[0].copy())
            multiplier = backend.from_numpy(np.ones(LOCK_GRID, np.complex64))
            args = (field, multiplier, matrix, scale, False)
        case "add_to_component":
            batch = backend.from_numpy(np.zeros((3, 2, *grid), np.complex64))
            scales = np.full(3, value, np.complex64)
            args = (batch, 1, 2, field, scales)
        case "add_noise":
            args = (pair, 2, np.full(2, value, np.float32), 0, 0)
    return functools.partial(getattr(kernels, method), *args)


@pytest.mark.parametrize(
    "method",
    [
        "linear_increment_step",
        "intensity_moments",
        "split_step_fused",
        "split_step_coupled_fused",
        "radial_multiply",
        "add_to_component",
        "add_noise",
    ],
)
def test_a_scratch_buffer_is_filled_and_read_in_one_hold(monkeypatch, method):
    """No other thread gets in between the launches that share a held buffer."""
    backend = get_backend("CL")
    # Built before counting: only the launches' holds are left.
    _scratch_call(method, backend, 1.0)()
    call = _scratch_call(method, backend, 2.0)
    counter, transfers = HoldCounter(), []
    for module in (cl_kernels, cl_fused_axis, cl_backend):
        monkeypatch.setattr(module, "LAUNCH_LOCK", counter)
    # The host transfers take no lock of their own, so the count alone misses
    # them where there is one launch: the scales' upload, and the moments'
    # saturation written and partials read back.
    match method:
        case "add_to_component" | "add_noise":
            owner, name, expected = backend.kernels, "_upload_scales", [1]
        case "intensity_moments":
            owner, name, expected = cl_kernels.cl, "enqueue_copy", [1, 1]
        case _:
            owner, name, expected = backend.kernels, "_upload_scales", []
    transfer = functools.partial(_record_hold, counter, transfers, getattr(owner, name))
    monkeypatch.setattr(owner, name, transfer)
    call()
    assert counter.holds == 1
    assert transfers == expected


# Run in a child Python: a race here is a segfault, which would take pytest down.
TWO_THREADS = """
import functools
import sys
import threading

import numpy as np
from helpers import fixed_choice, spy_open_segment
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.backends import pass_tuning
from NLSE.backends.opencl import OpenCLBackend

N, STEPS, STEP, ROUNDS, RTOL = 128, 100, 1e-4, 3, 1e-6
case, dtype = sys.argv[1], np.dtype(sys.argv[2])
method = Method.RK4 if case == "rk4" else Method.SPLIT_STEP
splitting = Splitting.STRANG if case == "coupled" else Splitting.LIE
nl_length = 1e-4 if case == "nonlocal" else 0


opened = []

if case == "passes":
    N, STEPS = 256, 50
    pass_tuning.choice = fixed_choice
    OpenCLBackend.open_segment = functools.partialmethod(
        spy_open_segment, serve=OpenCLBackend.open_segment, taken=opened
    )


def build(power):
    kwargs = dict(alpha=20.0, power=power, window=4e-3, n2=-1.6e-9, V=None,
                  L=STEPS * STEP, NX=N, NY=N, backend="CL",
                  nl_length=nl_length)
    if case == "coupled":
        return CNLSE(n12=-1e-10, **kwargs)
    return NLSE(**kwargs)


def run(simu):
    x = np.linspace(-1, 1, N)
    beam = np.exp(-(x**2 + x[:, None] ** 2) * 8).astype(dtype)
    field = np.stack([beam, beam]) if case == "coupled" else beam
    return simu.out_field(field, STEPS * STEP, STEP, splitting=splitting,
                          method=method, verbose=False)


def run_into(results, i, simu, barrier):
    barrier.wait()
    results[i] = run(simu)


solvers = [build(1.05), build(2.0)]
alone = [run(simu) for simu in solvers]
again = [run(simu) for simu in solvers]
exact = all(np.array_equal(a, b) for a, b in zip(alone, again))
for _ in range(ROUNDS):
    results = [None, None]
    barrier = threading.Barrier(2)
    threads = [
        threading.Thread(target=run_into, args=(results, i, simu, barrier))
        for i, simu in enumerate(solvers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for got, expected in zip(results, alone):
        assert got is not None, "a thread raised"
        tol = 0 if exact else RTOL * np.abs(expected).max()
        error = np.abs(got - expected).max()
        assert error <= tol, f"off by {error} (tolerance {tol})"
if case == "passes":
    assert opened and all(opened), f"the passes did not serve: {opened}"
"""


@pytest.mark.untraced
@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        ("split", "complex64"),
        ("rk4", "complex64"),
        ("coupled", "complex64"),
        ("nonlocal", "complex64"),
        ("passes", "complex64"),
        ("rk4", "complex128"),
    ],
)
def test_two_threads_share_one_backend(case, dtype):
    """Two solvers on one CL backend, run at once, give what each gives alone."""
    if case == "passes" and get_backend("CL")._fused_axis is None:
        pytest.skip("this device has no fused passes")
    if dtype == "complex128" and not OpenCLBackend().supports_double_precision():
        pytest.skip("the device has no double precision")
    child = subprocess.run(
        [sys.executable, "-c", TWO_THREADS, case, dtype],
        capture_output=True,
        text=True,
        cwd=Path(helpers.__file__).parent,  # where the child finds helpers too
    )
    assert child.returncode == 0, child.stderr[-2000:]


BATCH, ROWS, COLUMNS = 3, 8, 64  # members, and a member's grid
GRID_RANK = 2  # axes of a grid
NL_NUMBERS = (1e-2, 3.0, 2.0, 5.0)  # dz, alpha, g, Isat: each acts on the field
# id: (field shape, propagator or V shape, alpha shape or None, launches).
BATCH_CASES = {
    "shared propagator": ((BATCH, ROWS, COLUMNS), (ROWS, COLUMNS), None, 1),
    "shared V": ((BATCH, ROWS, COLUMNS), (ROWS, COLUMNS), (), 1),
    "V per member": ((BATCH, ROWS, COLUMNS), (BATCH, ROWS, COLUMNS), (), 1),
    "V on the first of two batch axes": (
        (BATCH, 2, ROWS, COLUMNS),
        (BATCH, 1, ROWS, COLUMNS),
        (),
        BATCH,
    ),
    "V on the second of two batch axes": (
        (BATCH, 2, ROWS, COLUMNS),
        (1, 2, ROWS, COLUMNS),
        (),
        1,
    ),
    "alpha per member": ((BATCH, ROWS, COLUMNS), (ROWS, COLUMNS), (BATCH, 1, 1), BATCH),
    "alpha on the first of two batch axes": (
        (BATCH, 2, ROWS, COLUMNS),
        (ROWS, COLUMNS),
        (BATCH, 1, 1, 1),
        BATCH,
    ),
    "64 lines of 1000": ((64, 1000), (1000,), None, 1),
    "a shared grid padded with ones": (
        (BATCH, ROWS, COLUMNS),
        (1, ROWS, COLUMNS),
        None,
        1,
    ),
}


def _complex64(rng, shape):
    """Return a complex64 host array of entries with parts in [0, 1)."""
    return (rng.random(shape) + 1j * rng.random(shape)).astype(np.complex64)


def _nl_step(kernels, queue, field, V, alpha):
    """Return ``field`` after one nonlinear step with the potential ``V``."""
    A = cla.to_device(queue, field.copy())
    dz, _, g, Isat = NL_NUMBERS
    kernels.square_mod_nl_prop_v(A, cla.to_device(queue, V), dz, alpha, g, Isat)
    return A.get()


def _propagated(kernels, queue, field, propagator):
    """Return ``field`` times ``propagator``."""
    A = cla.to_device(queue, field.copy())
    kernels.apply_propagator(A, cla.to_device(queue, propagator))
    return A.get()


@pytest.mark.parametrize("case", list(BATCH_CASES))
def test_a_batch_takes_one_launch_where_its_members_share(case, monkeypatch):
    """Launches are counted, and each member equals the member stepped alone."""
    shape, grid_shape, alpha_shape, expected = BATCH_CASES[case]
    backend = get_backend("CL")
    seen = _record_launches(monkeypatch, backend)
    kernels, queue = backend.kernels, backend.queue
    rng = np.random.default_rng(0)
    field, grid = _complex64(rng, shape), _complex64(rng, grid_shape)
    batch = shape[:-GRID_RANK] if len(shape) > GRID_RANK else shape[:1]
    member_grids = np.broadcast_to(grid, shape)

    if alpha_shape is None:
        result = _propagated(kernels, queue, field, grid)
        alone = [
            _propagated(kernels, queue, field[i], member_grids[i].copy())
            for i in np.ndindex(batch)
        ]
    else:
        V = grid.real.copy()
        member_grids = np.broadcast_to(V, shape)
        alpha = NL_NUMBERS[1]
        if alpha_shape:
            count = alpha_shape[0]
            alpha = alpha * np.arange(1, count + 1).reshape(alpha_shape)
        alphas = np.broadcast_to(alpha, shape)
        result = _nl_step(kernels, queue, field, V, alpha)
        alone = [
            _nl_step(
                kernels,
                queue,
                field[i],
                member_grids[i].copy(),
                float(alphas[i].flat[0]),
            )
            for i in np.ndindex(batch)
        ]

    name = "apply_propagator" if alpha_shape is None else "square_mod_nl_prop_v"
    launches = [kernel for kernel, _ in seen if kernel == name]
    assert len(launches) - len(alone) == expected
    np.testing.assert_array_equal(result, np.reshape(alone, shape))


def test_a_coupled_batch_sharing_its_grids_takes_one_launch(monkeypatch):
    """Its pairs are strided by two components in the one launch."""
    backend = get_backend("CL")
    seen = _record_launches(monkeypatch, backend)
    queue = backend.queue
    rng = np.random.default_rng(0)
    field = _complex64(rng, (BATCH, 2, ROWS, COLUMNS))
    potentials = [rng.random((ROWS, COLUMNS)).astype(np.float32) for _ in range(2)]
    V1, V2 = (cla.to_device(queue, V) for V in potentials)
    # alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2, half the Rabi coupling
    physics = (3.0, 2.0, 2.0, 1.0, 1.0, 1.5, 5.0, 4.0, 7.0)
    after = templating.RabiPlacement.AFTER

    results = []
    for members in (field, *field[:, np.newaxis]):
        A = cla.to_device(queue, members.copy())
        backend.kernels.coupled_nonlinear_step(A, V1, V2, 1e-2, physics, after, 2)
        results.append(A.get())

    names = [kernel for kernel, _ in seen]
    assert names == ["coupled_nl_prop_c_v"] * (1 + BATCH)
    np.testing.assert_array_equal(results[0], np.concatenate(results[1:]))


def test_an_empty_batch_launches_nothing():
    """A batch of no members has no launch, whatever it shares."""
    backend = get_backend("CL")
    grid = cla.to_device(backend.queue, np.ones((ROWS, COLUMNS), np.complex64))
    assert backend.kernels._member_launches((0, ROWS, COLUMNS), (), (grid,)) == []
