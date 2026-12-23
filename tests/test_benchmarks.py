"""Tests of the tools in benchmarks/.

ddgpe_noise_share, nsys_summary, perf_acceptance,
pool_threads, profile_backends, propagator_fusion, roofline, strang_merge_3d and
trace_solvers.
"""

import gc
import importlib
import json
import os
import sys
import types
import weakref
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from NLSE import NLSE, Method, Splitting
from NLSE.backends import cpu_tuning, get_backend, list_available_backends
from NLSE.backends.cpu import CPUBackend
from NLSE.kernels import cpu as cpu_kernels, templating

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

nsys_summary = pytest.importorskip("nsys_summary")
# A plain import: the repository's own tool failing to import is a failure.
ddgpe_noise_share = importlib.import_module("ddgpe_noise_share")
perf_acceptance = importlib.import_module("perf_acceptance")
pool_threads = importlib.import_module("pool_threads")
profile_backends = importlib.import_module("profile_backends")
propagator_fusion = importlib.import_module("propagator_fusion")
roofline = importlib.import_module("roofline")
strang_merge_3d = importlib.import_module("strang_merge_3d")
trace_solvers = importlib.import_module("trace_solvers")

# What `nsys stats --report cuda_gpu_kern_sum --format csv` actually emits:
# a heading, a blank line, then a quoted CSV table.
SAMPLE = """ ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

"Time (%)","Total Time (ns)","Instances","Avg (ns)","Name"
"48.3","412,000,000","1600","257500.0","void cufft::vector_fft<...>(...)"
"21.7","185,000,000","800","231250.0","void nlse_apply_propagator<float2>(float2*)"
"9.4","80,000,000","400","200000.0","void nlse_square_mod_nl_prop<float2>(float2*)"
"""

# `nsys stats --report cuda_api_sum --format csv`, cut to two calls: 1000 ms.
API_SAMPLE = """ ** CUDA API Summary (cuda_api_sum):

"Time (%)","Total Time (ns)","Num Calls","Avg (ns)","Name"
"90.0","900,000,000","1600","562500.0","cudaStreamSynchronize"
"10.0","100,000,000","800","125000.0","cudaLaunchKernel"
"""
# The smallest grid the tracer is run on in the tests (points per side).
TRACED_N = 64
POOL_N = 64  # grid side of the pool benchmark's test
POOL_PATH = "separate"  # the step a 64x64 run takes with blocking off
POOL_COUNTS = [2, 1]  # pool sizes it compares
# Every backend the package knows (NLSE/backends/__init__.py).
BACKEND_NAMES = ("CPU", "CUPY", "CL", "MLX")

# Hand counts of a complex64 step per grid point, each array read or written
# once: c = 8 B a complex element, v = 4 B a float32 potential. The step adds
# its change to the field, which it reads once more: + c (CUPY's cuFFT step
# without callbacks adds it in a pass of its own, 3c).
COMPLEX64 = 8  # B per complex64 element
SEPARATE_BYTES = 112  # 2 transforms of 4c, propagator 3c, nonlinear 2c, + c: 14c
ACCUMULATED_BYTES = 128  # 2 transforms of 4c, increment 3c, add 3c, nonlinear 2c: 16c
CALLBACK_BYTES = 72  # the 2 transforms, + c: 9c
BLOCKED_BYTES = 56  # 3 passes, each reading and writing the field, + c: 7c
# 29c: u to s, u s to s y; y to k, y k u s to s y, twice; y s to s, y s u to u.
MIXED_RK4_BYTES = 232
MIXED_BYTES = 32  # a column and a row pass, each reading and writing: 4c
FUSED_BYTES = 40  # CUPY's column and line passes, each reading and writing, + c: 5c
# Metal: the nonlinear pass, 4 transforms of one axis and the propagator, + c:
# 13c; convolved, the y transforms and the propagator are one pass and its
# kernel: 10c.
ONE_AXIS_BYTES = 16  # one pass, reading and writing the field: 2c
IN_PLACE_BYTES = 32  # Metal's two passes, each reading and writing: 4c
# 22c: u p to s p; u s p to s y p; y p u s to u y p; y p u to u p.
ONE_AXIS_RK4_BYTES = 176
NATIVE_BYTES = 104
CONVOLUTION_BYTES = 80
# The store callbacks a cuFFT plan builds (NLSE/kernels/templating.py).
POTENTIAL_SUFFIX = templating.v_suffix(np.zeros(1, np.float32))
INCREMENT_FORWARD = templating.INCREMENT_SEPARABLE_CALLBACK
INCREMENT_INVERSE = templating.INCREMENT_NONLINEAR_CALLBACK
PRODUCT_FORWARD = templating.SEPARABLE_CALLBACK
PRODUCT_INVERSE = templating.NONLINEAR_CALLBACK
SPLIT_STEP_FLOPS_1024 = 220.0  # 2 transforms of 10 log2(1024), then 6 + 14
RK4_BYTES = 624  # docs/optimization-log.md, "What the machine allows"
RK4_FLOPS_1024 = 872.0  # 4 slopes of 2 transforms (200), 6 and 12
# A step far past the split-step limit of a 64x64 grid, 1.3e-2 m (m).
OVERSIZED_STEP = 1.0
# The 3D merge benchmark's grid in the tests (points per axis), and how far
# its two sides may be apart, relative: 3e-6 measured, 1e-2 for a wrong step.
MERGE_3D_N = 16
MERGED_3D_APART = 1e-4
# The noise-share benchmark's grid in the tests (points per axis).
NOISE_SHARE_N = 16
# What both run lengths are made to take, so that the slope is zero (s).
DISTURBED_RUN_SECONDS = 1.0
# Seconds of a slope's three runs: the untimed first, the 10 and the 35 steps'
# (25 steps in 2.5 s: 100 ms per step).
PRIMED_RUN_SECONDS = (100.0, 1.0, 3.5)
# A stubbed run costs a fixed time plus a time per step (s), so the slope is exact.
STUB_FIXED_SECONDS = 0.5
STUB_SECONDS_PER_STEP = 0.01
FLAT_SECONDS_PER_STEP = 0.0  # a run whose length does not show in its time
# Longest run the stub is asked for: 12, 24 and 48 added steps take 0.12, 0.24
# and 0.48 s, under half the shorter run (0.31, 0.37, 0.49 s); 96 take 0.96 s,
# over half of 1.46 s, so the last pair is 192 and 96 steps.
STUB_LONGEST_RUN = 192
# A made-up step for ceiling_shares, each share a different fraction by hand:
# memory 100 B x 1000 / 1 GB/s = 1e-4 s, flops 5e-5 s, sin+cos+exp 2.5e-5 s,
# dispatch 2e-5 s, each over the 2e-4 s measured.
SHARES_COST = (100.0, 100.0, 1.0)  # B, flops, sin+cos+exp per point
SHARES_POINTS = 1000
SHARES_CEILING = {"stream": 1.0, "fma": 2.0, "trans": 0.04}  # GB/s, GFLOP/s, G/s
SHARES_FIXED = 2e-5  # s
SHARES_MEASURED = 2e-4  # s
SHARES_EXPECTED = {"memory": 0.5, "flops": 0.25, "sincos": 0.125, "dispatch": 0.1}
# A made-up run for step_slope: a fixed cost and a cost per step (s), powers
# of two so that the slope between the two lengths comes out exact.
SLOPE_FIXED = 0.25
SLOPE_PER_STEP = 0.125
SLOPE_LOW, SLOPE_HIGH = 10, 60  # steps
# Rounds the interleave test asks for, and the order the sides then go in:
# a first in the even rounds, b first in the odd one.
INTERLEAVE_ROUNDS = 3
INTERLEAVED_ORDER = ["a", "b", "b", "a", "a", "b"]
# T9's matrix, quiet only (criterion 1 retired): 4 solvers x 3 sizes x 3
# methods (2 for DDGPE) x 2 callbacks = 66, plus adapt_delta_z every 1 and 10
# steps at 1024² and 4096² on MLX and CUPY; MLX without the 2 longer lines
# (12 configurations).
ACCEPTANCE_CONFIGS = {"CPU": 66, "CL": 66, "CUPY": 70, "MLX": 58}
# The acceptance runs in the tests: a grid and a line (points), and the
# configurations they make on CPU (22 = 66 / 3 sizes).
ACCEPTANCE_GRID = 16
ACCEPTANCE_LINE = 64
ACCEPTANCE_SMALL_CONFIGS = 22
# A made-up reference figure for the criteria (ms/step) and its spread (max/min).
REFERENCE_MS = 1.0
REFERENCE_SPREAD = 1.05
FAR_Z = 1.0  # m, 100 times profile_backends.build's L


class LinearRun:
    """A stand-in run taking SLOPE_FIXED plus SLOPE_PER_STEP for each step."""

    def __init__(self):
        self.lengths = []

    def __call__(self, steps):
        """Record the length asked for and return the time it would take."""
        self.lengths.append(steps)
        return SLOPE_FIXED + SLOPE_PER_STEP * steps


def record_side(order, name):
    """Note that side ``name`` was measured; return how many have been so far."""
    order.append(name)
    return float(len(order))


def test_the_heading_is_skipped():
    """Nsys puts a title and a blank line before the table."""
    rows = nsys_summary.parse(SAMPLE)
    assert len(rows) == 3, f"expected 3 kernel rows, got {len(rows)}"
    assert rows[0]["Time (%)"] == "48.3"


def test_thousands_separators_are_understood():
    """412,000,000 ns is 412 ms, not 412."""
    rows = nsys_summary.parse(SAMPLE)
    assert nsys_summary.as_float(rows[0]["Total Time (ns)"]) == 412_000_000.0


def test_a_table_that_is_not_there_is_not_invented():
    """A missing report must give no rows rather than a plausible empty one."""
    assert nsys_summary.parse("no tables here\njust prose\n") == []


@pytest.mark.parametrize(
    "kernel,expected",
    [
        ("void cufft::vector_fft<32>(...)", "transform"),
        ("void nlse_apply_propagator<float2>(float2*)", "linear"),
        ("void nlse_linear_step<float2>(float2*)", "linear (fused)"),
        ("void nlse_square_mod_nl_prop<float2>(float2*)", "nonlinear"),
        ("void nlse_rk4_axpy<float2>(float2*)", "RK4 stage"),
        ("void nlse_rk4_nl_rhs<float2>(float2*)", "RK4 rhs"),
        ("void nlse_split_step_coupled_fused<float2>(float2*)", "whole step (fused)"),
        # extern "C" in kernels.cu, so unmangled; it runs in the real-space half.
        ("rabi_coupling", "nonlinear"),
        # The RTX 3050's kernels of 2026-12-04 under nsys's names, but for two: the
        # cub name is shortened, and line_pass_chi follows line_pass (not in those runs).
        ("void line_pass<(bool)1>(const float2 *, float2 *)", "fused-axis line pass"),
        ("void line_pass_chi<(bool)0>(const float2 *)", "fused-axis line pass"),
        ("void pair_pass<(bool)1>(const float2 *)", "fused-axis line pass"),
        ("void polariton_pass<(bool)0>(const float2 *)", "fused-axis line pass"),
        ("col_pass", "fused-axis column pass"),
        ("axis_line", "fused-axis line pass"),
        ("axis_col", "fused-axis column pass"),
        ("polariton_col", "fused-axis column pass"),
        ("intensity_line", "fused-axis line pass"),
        ("intensity_col", "fused-axis column pass"),
        ("pair_intensity_col", "fused-axis column pass"),
        ("smooth_line", "fused-axis line pass"),
        ("nonlocal_line", "fused-axis line pass"),
        ("rk4_line", "fused-axis line pass"),
        ("smooth_col", "fused-axis column pass"),
        ("nonlocal_col", "fused-axis column pass"),
        ("rk4_col", "fused-axis column pass"),
        (
            "entrypoint_nx2048_ny1_prec0_trp14_lyt0_twd0_eptx16_1_1_bpb1_mincta5",
            "transform",
        ),
        ("intensity_moments", "moments"),
        ("pair_peak", "moments"),
        (
            "void cub::CUB_300102_SM_750::detail::reduce::DeviceFixedSizeSegmentedReduceKernel<int>()",
            "cupy reduction",
        ),
        ("cupy_multiply__float64_complex64_complex64", "cupy elementwise"),
        ("some_unrelated_kernel", "other"),
    ],
)
def test_kernel_names_map_to_phases(kernel, expected):
    """The names are mangled C++; the phases have to survive that."""
    assert nsys_summary.phase_of(kernel) == expected


def test_a_more_specific_rule_wins():
    """square_mod_rk4_nl_rhs is an RK4 right-hand side, not a plain nonlinear."""
    assert nsys_summary.phase_of("nlse_square_mod_rk4_nl_rhs<float2>") == "RK4 rhs"


def test_the_columns_nsys_renamed_are_both_accepted():
    """Older releases say Num Calls where newer ones say Instances."""
    old = {"Total Time": "1000", "Num Calls": "4", "Kernel Name": "k"}
    assert nsys_summary.column(old, "Total Time (ns)", "Total Time") == "1000"
    assert nsys_summary.column(old, "Instances", "Num Calls", "Count") == "4"
    assert nsys_summary.column(old, "Name", "Kernel Name", "Operation") == "k"


def _stats_without_kernels(report, names):
    """Stand in for `nsys stats` on a report that has only its API table."""
    return API_SAMPLE if "cuda_api_sum" in names else None


def test_no_ratio_is_given_without_a_kernel_table(monkeypatch, capsys):
    """A missing kernel table is zero kernel time only by default: say so."""
    monkeypatch.setattr(nsys_summary.shutil, "which", lambda name: "/usr/bin/nsys")
    monkeypatch.setattr(nsys_summary, "run_stats", _stats_without_kernels)
    assert nsys_summary.main(["report.nsys-rep"]) == 0
    out = capsys.readouterr().out
    assert "CUDA API time: 1000.00 ms" in out
    assert "GPU kernel time / CUDA API time" not in out
    assert "GPU is waiting" not in out


@pytest.mark.parametrize("method", [Method.SPLIT_STEP, Method.RK4])
@pytest.mark.parametrize("backend", list_available_backends())
def test_the_tracer_follows_a_run_step_by_step(backend, method):
    """A step asked is a step taken, and the tracer sees what each one calls."""
    _, _, recorder = trace_solvers.trace("NLSE", backend, TRACED_N, method, False)
    steps = recorder.calls[trace_solvers.STEP_KEY]
    assert steps == trace_solvers.STEPS
    assert recorder.calls.total() - steps >= trace_solvers.STEPS


def refused_loop(self, step_fn):
    """A backend's own loop, which stepping from Python must not reach."""
    raise AssertionError("the backend's own loop was taken")


def test_stepping_without_a_graph_takes_no_loop_of_the_backend(monkeypatch):
    """Under ``without_cuda_graph``, every step of a loop is a Python call."""
    monkeypatch.setattr(CPUBackend, "loop", refused_loop)
    backend, calls = get_backend("CPU"), []
    with trace_solvers.without_cuda_graph(backend):
        backend.execute_loop(partial(calls.append, None), 3)
    assert len(calls) == 3


def test_the_tracer_refuses_a_run_whose_step_was_lowered(monkeypatch):
    """A lowered step takes more steps than the per-step figures divide by."""
    monkeypatch.setattr(trace_solvers, "step_for", lambda simu: OVERSIZED_STEP)
    simu = trace_solvers.build("NLSE", "CPU", TRACED_N)
    field = trace_solvers.input_field(simu, "NLSE")
    with pytest.warns(UserWarning, match="Reducing"):
        with pytest.raises(RuntimeError, match="lowered the step"):
            trace_solvers.run(simu, field, Method.SPLIT_STEP, steps=2)


def test_the_fusion_benchmark_times_the_steps_it_asks(monkeypatch):
    """Its slope is per step only while the solver keeps the step."""
    monkeypatch.setattr(propagator_fusion, "BACKEND", "CPU")
    assert propagator_fusion.time_run(NLSE, TRACED_N, 2, np.complex64) > 0
    monkeypatch.setattr(propagator_fusion, "step_for", lambda simu: OVERSIZED_STEP)
    with pytest.warns(UserWarning, match="Reducing"):
        with pytest.raises(RuntimeError, match="lowered the step"):
            propagator_fusion.time_run(NLSE, TRACED_N, 2, np.complex64)


def test_the_tracer_refuses_a_backend_that_is_not_installed():
    """The solver falls back to another backend, and the row would carry the name."""
    missing = sorted(set(BACKEND_NAMES) - set(list_available_backends()))
    if not missing:
        pytest.skip("every backend is installed here")
    with pytest.warns(UserWarning, match="not installed"):
        with pytest.raises(RuntimeError, match="built on"):
            trace_solvers.build("NLSE", missing[0], TRACED_N)


def test_the_tracer_takes_only_the_methods_the_solver_has(capsys):
    """Any other name runs split-step, under a label that says otherwise."""
    with pytest.raises(SystemExit):
        trace_solvers.main(["--methods", "rk4"])
    assert "invalid choice" in capsys.readouterr().err


def _failing_trace(*args):
    """Stand in for a case that cannot be traced."""
    raise TypeError("not traceable")


def test_a_case_that_fails_is_a_failed_run(monkeypatch, capsys):
    """The error under a case header must not come with exit code 0."""
    monkeypatch.setattr(trace_solvers, "trace", _failing_trace)
    args = ["--backends", "CPU", "--solvers", "NLSE", "--methods", "split_step"]
    assert trace_solvers.main(args) == 1
    assert "FAILED: TypeError: not traceable" in capsys.readouterr().out


@pytest.mark.parametrize(
    "path,expected",
    [
        ("separate", SEPARATE_BYTES),
        ("callbacks", CALLBACK_BYTES),
        ("accumulated", ACCUMULATED_BYTES),
        ("blocked", BLOCKED_BYTES),
        ("mixed", MIXED_BYTES),
        ("fused", FUSED_BYTES),
        ("native", NATIVE_BYTES),
        ("convolution", CONVOLUTION_BYTES),
        ("one-axis", ONE_AXIS_BYTES),
        ("in place", IN_PLACE_BYTES),
    ],
)
@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_split_step_is_charged_what_its_path_moves(path, expected, splitting):
    """Strang is charged as Lie: a run with no callback merges its halves."""
    cost = roofline.step_cost(Method.SPLIT_STEP, splitting, 1024, COMPLEX64, path=path)
    assert cost == (expected, SPLIT_STEP_FLOPS_1024, 1.0)


@pytest.mark.parametrize(
    "path,expected",
    [
        ("separate", RK4_BYTES),
        ("mixed", MIXED_RK4_BYTES),
        ("one-axis", ONE_AXIS_RK4_BYTES),
    ],
)
def test_rk4_is_charged_its_passes(path, expected):
    """Four slopes and the stage updates; in the mixed domain, two passes a stage."""
    cost = roofline.step_cost(Method.RK4, Splitting.LIE, 1024, COMPLEX64, path=path)
    assert cost == (expected, RK4_FLOPS_1024, 4.0)


@pytest.mark.parametrize(
    "splitting,path,message",
    [
        (Splitting.YOSHIDA, "separate", "no charge for splitting"),
        (Splitting.LIE, "merged", "path must be one of"),
    ],
)
def test_a_step_with_no_charge_is_refused(splitting, path, message):
    """A charge for another step would be a floor for the wrong one."""
    with pytest.raises(ValueError, match=message):
        roofline.step_cost(Method.SPLIT_STEP, splitting, 1024, COMPLEX64, path=path)


def test_an_rk4_path_with_no_charge_is_refused():
    """RK4 has no "fused" passes: they must not be charged as separate ones."""
    with pytest.raises(ValueError, match="path must be one of"):
        roofline.step_cost(Method.RK4, Splitting.LIE, 1024, COMPLEX64, path="fused")


@pytest.mark.parametrize(
    "backend,stepper,method,path",
    [
        ("CUPY", "OneAxisStepper", Method.SPLIT_STEP, "one-axis"),
        ("CL", "Rk4Stepper", Method.RK4, "one-axis"),
        ("CL", "FusedAxisStepper", Method.SPLIT_STEP, "fused"),
    ],
)
def test_the_path_is_named_after_the_stepper(backend, stepper, method, path):
    """The stepper that ran the last run says which passes to charge."""
    simu = types.SimpleNamespace(
        _backend=types.SimpleNamespace(name=backend),
        _stepper=types.SimpleNamespace(last=stepper),
    )
    assert roofline.step_path(simu, method) == path


def test_the_metal_path_follows_the_grid_setting(monkeypatch):
    """Fused columns take the step in place; without them, VkFFT's convolution."""
    pytest.importorskip("mlx.core")
    from NLSE.backends import metal_tuning

    for columns, path in ((4, "in place"), (0, "convolution")):
        chosen = metal_tuning.Setting(8, columns)
        monkeypatch.setattr(metal_tuning, "setting", lambda grid, c=chosen: c)
        assert roofline.metal_path(1024) == path


@pytest.mark.parametrize(
    "name,path", [("PROPAGATOR_AXES", "one-axis"), ("PROPAGATOR_GRID", "separate")]
)
def test_a_metal_rk4_step_is_charged_the_passes_it_takes(name, path):
    """RK4 is charged for the propagator the run stepped on."""
    pytest.importorskip("mlx.core")
    from NLSE.kernels import metal_step

    simu = types.SimpleNamespace(
        _backend=types.SimpleNamespace(name="MLX"),
        _stepper=types.SimpleNamespace(
            last="MetalStepper", propagator=getattr(metal_step, name)
        ),
    )
    assert roofline.step_path(simu, Method.RK4) == path


class StubRuns:
    """A `fastest_run` of a fixed cost and a cost per step, keeping the steps asked."""

    def __init__(self, fixed=STUB_FIXED_SECONDS, per_step=STUB_SECONDS_PER_STEP):
        self.fixed = fixed
        self.per_step = per_step
        self.asked = []

    def __call__(self, _simu, _E, steps, *_):
        self.asked.append(steps)
        return self.fixed + steps * self.per_step


def test_a_lowered_step_fails_the_timing(monkeypatch):
    """The slope divides by the steps asked for, so a capped run cannot count."""
    monkeypatch.setattr(roofline, "STEP_DZ", OVERSIZED_STEP)
    with (
        pytest.warns(UserWarning, match="exceeds"),
        pytest.raises(RuntimeError, match="lowered the step"),
    ):
        roofline.time_step("CPU", 64, Method.SPLIT_STEP, Splitting.LIE)


def test_a_timing_that_is_not_a_slope_fails(monkeypatch):
    """Twice the steps in no more time is a disturbed machine, not a step time."""
    monkeypatch.setattr(roofline, "fastest_run", lambda *run: DISTURBED_RUN_SECONDS)
    with pytest.raises(RuntimeError, match="disturbed"):
        roofline.time_step("CPU", 64, Method.SPLIT_STEP, Splitting.LIE)


def test_the_tool_step_is_timed_on_its_path(monkeypatch):
    """The tests run the CPU unblocked (conftest.py), so the path is separate.

    The runs are stubbed to a fixed cost per step, so the slope is exact and
    the machine's load cannot move it.
    """
    runs = StubRuns()
    monkeypatch.setattr(roofline, "fastest_run", runs)
    seconds, path = roofline.time_step("CPU", 64, Method.SPLIT_STEP, Splitting.LIE)
    assert seconds == pytest.approx(STUB_SECONDS_PER_STEP)
    assert path == "separate"
    # The steps doubled until the added ones took half the shorter run.
    assert max(runs.asked) == STUB_LONGEST_RUN


def test_the_timed_solver_is_freed_with_its_last_reference():
    """No cycle through its stepper log: the collector would free it in a later timing."""
    gc.disable()  # a collection before the assert would hide a cycle
    try:
        simu, E = roofline.build_solver("CPU", 64)
        roofline.propagate(
            simu, E, roofline.WARMUP_STEPS, Method.SPLIT_STEP, Splitting.LIE
        )
        alive = weakref.ref(simu)
        del simu
        assert alive() is None
    finally:
        gc.enable()


def test_a_slope_never_resolved_fails_at_the_last_doubling(monkeypatch):
    """A run that costs the same at any length is timed once per length, then fails."""
    runs = StubRuns(DISTURBED_RUN_SECONDS, FLAT_SECONDS_PER_STEP)
    monkeypatch.setattr(roofline, "fastest_run", runs)
    with pytest.raises(RuntimeError, match="disturbed"):
        roofline.slope_runs(
            None, None, Method.SPLIT_STEP, Splitting.LIE, roofline.TIMED_STEPS
        )
    doublings = roofline.MAX_DOUBLINGS + 1
    assert runs.asked == [
        roofline.TIMED_STEPS * roofline.SLOPE_STEPS_RATIO**k
        for k in range(doublings + 1)
    ]


def test_a_slope_hidden_in_a_long_run_fails_without_doubling(monkeypatch):
    """A pair of runs past the time allowed is not doubled into hours."""
    runs = StubRuns(roofline.MAX_RUN_SECONDS, FLAT_SECONDS_PER_STEP)
    monkeypatch.setattr(roofline, "fastest_run", runs)
    with pytest.raises(RuntimeError, match="disturbed"):
        roofline.slope_runs(
            None, None, Method.SPLIT_STEP, Splitting.LIE, roofline.TIMED_STEPS
        )
    assert runs.asked == [
        roofline.TIMED_STEPS,
        roofline.SLOPE_STEPS_RATIO * roofline.TIMED_STEPS,
    ]


def test_each_ceiling_share_is_its_floor_over_the_time_taken():
    """Every share differs, so a wrong floor or a swapped key shows."""
    shares = roofline.ceiling_shares(
        SHARES_COST, SHARES_POINTS, SHARES_CEILING, SHARES_FIXED, SHARES_MEASURED
    )
    assert shares == pytest.approx(SHARES_EXPECTED)


@pytest.mark.parametrize("dead", [None, *sorted(SHARES_CEILING)])
def test_a_ceiling_that_reads_zero_is_no_ceiling(monkeypatch, dead):
    """A probe's slope that was not positive reads 0, which no share can divide by."""
    reading = SHARES_CEILING if dead is None else {**SHARES_CEILING, dead: 0.0}
    monkeypatch.setattr(roofline, "_CEILINGS", {})
    monkeypatch.setattr(
        roofline, "PROBES", {"cpu": [("stub", lambda _: reading, set(reading))]}
    )
    assert roofline.measure_ceilings("cpu") == (reading if dead is None else None)


def test_the_cpu_path_is_blocked_when_the_tuner_gives_a_step(monkeypatch):
    """The solver's own plan asks cpu_tuning, so its answer names the path."""
    simu, E = roofline.build_solver("CPU", 64)
    roofline.propagate(simu, E, roofline.WARMUP_STEPS, Method.SPLIT_STEP, Splitting.LIE)
    monkeypatch.setattr(cpu_tuning, "blocked_step", lambda *_: object())
    assert roofline.step_path(simu, Method.SPLIT_STEP) == "blocked"
    assert roofline.step_path(simu, Method.RK4) == "separate"


@pytest.mark.parametrize(
    "backend,opened,ny,columns,path",
    [
        ("CPU", "SpectralStepper", 64, 0, "mixed"),
        ("CUPY", "FusedAxisStepper", 64, 0, "fused"),
        ("MLX", "MetalStepper", 64, 0, "convolution"),
        ("MLX", "MetalStepper", 64, 2, "in place"),
        ("MLX", "MetalStepper", 48, 0, "native"),
        ("MLX", "HostStepper", 64, 0, "separate"),
        ("CL", "HostStepper", 64, 0, "separate"),
    ],
)
def test_the_path_is_the_opened_steppers(
    backend, opened, ny, columns, path, monkeypatch
):
    """Catches a native step charged the passes of the one it took the place of.

    ``columns`` is the Metal tuner's choice, pinned: timed, it varies from run to run.
    """
    if opened == "MetalStepper":
        pytest.importorskip("mlx.core")
        from NLSE.backends import metal_tuning

        tuned = metal_tuning.Setting(8, columns)
        monkeypatch.setattr(metal_tuning, "setting", lambda grid: tuned)
    simu = types.SimpleNamespace(
        _backend=types.SimpleNamespace(name=backend),
        _stepper=types.SimpleNamespace(last=opened),
        NY=ny,
    )
    assert roofline.step_path(simu, Method.SPLIT_STEP) == path


def stub_plan(dtype, symbols):
    """Return what `cufft_path` reads of a plan: its dtype and fused symbols."""
    return types.SimpleNamespace(_dtype=np.dtype(dtype), _fused=dict.fromkeys(symbols))


@pytest.mark.parametrize(
    "dtype,symbols,path",
    [
        (np.complex64, [INCREMENT_FORWARD, INCREMENT_INVERSE], "callbacks"),
        (
            np.complex64,
            [INCREMENT_FORWARD, INCREMENT_INVERSE + POTENTIAL_SUFFIX],
            "callbacks",
        ),
        (np.complex64, [PRODUCT_FORWARD], "accumulated"),
        (np.complex64, [], "accumulated"),
        (np.complex128, [PRODUCT_FORWARD, PRODUCT_INVERSE], "callbacks"),
        (np.complex128, [], "separate"),
    ],
)
def test_a_cufft_step_is_named_by_its_plans_callbacks(dtype, symbols, path):
    """Catches complex64 looked up under complex128's names, or charged no add."""
    assert roofline.cufft_path(stub_plan(dtype, symbols)) == path


def test_a_cufft_plan_with_one_store_callback_has_no_charge():
    with pytest.raises(RuntimeError, match="no charge for that step"):
        roofline.cufft_path(stub_plan(np.complex64, [INCREMENT_FORWARD]))


def test_the_timed_solver_notes_the_stepper_each_run_opens():
    """Catches a log the solver's runs go around, which would name no path."""
    simu, E = roofline.build_solver("CPU", 64)
    assert simu._stepper.last is None
    roofline.propagate(simu, E, roofline.WARMUP_STEPS, Method.SPLIT_STEP, Splitting.LIE)
    assert simu._stepper.last == "HostStepper"


def test_the_3d_merge_benchmark_compares_a_merged_run_with_an_unmerged_one():
    """Its two sides differ by rounding: by more they are not the same method."""
    times, apart = strang_merge_3d.measure("CPU", MERGE_3D_N, MERGE_3D_N, rounds=1)
    assert set(times) == {"unmerged", "merged"}
    assert 0 < apart < MERGED_3D_APART


@pytest.mark.parametrize("batch", [1, 2])
def test_the_noise_benchmark_times_a_step_with_and_without_the_noise(batch, capsys):
    """Each of its three times is taken, and the share is printed."""
    ddgpe_noise_share.main(
        ["--n", str(NOISE_SHARE_N), "--batch", str(batch), "--repeats", "1"]
    )
    out = capsys.readouterr().out
    assert f"CPU N={NOISE_SHARE_N} B={batch}: step_no_noise=" in out
    assert "add_noise=" in out and "share=" in out


@pytest.mark.parametrize(
    "warm_up,lengths",
    [(True, [SLOPE_LOW, SLOPE_LOW, SLOPE_HIGH]), (False, [SLOPE_LOW, SLOPE_HIGH])],
)
def test_the_slope_cancels_what_a_run_pays_once(warm_up, lengths):
    """The fixed cost drops out, and only the warm-up run is untimed."""
    run = LinearRun()
    got = profile_backends.step_slope(run, SLOPE_LOW, SLOPE_HIGH, warm_up=warm_up)
    assert got == SLOPE_PER_STEP, f"slope {got} s, the run costs {SLOPE_PER_STEP} s"
    assert run.lengths == lengths


def test_the_sides_take_turns_going_first():
    """Each round swaps the order, so being first is worth nothing overall."""
    order = []
    sides = {name: partial(record_side, order, name) for name in ("a", "b")}
    taken = profile_backends.interleave(sides, INTERLEAVE_ROUNDS)
    assert order == INTERLEAVED_ORDER
    assert taken == {"a": [1.0, 4.0, 5.0], "b": [2.0, 3.0, 6.0]}


def acceptance_report(backend, figures):
    """Return a perf_acceptance report holding each (median, spread) given.

    Args:
        backend (str): The report's backend.
        figures (dict): Per perf_acceptance.Config, its (median ms, spread).

    Returns:
        dict: The report, as perf_acceptance writes it.
    """
    configs = {
        config.key: {**config._asdict(), "reps": [], "median_ms": ms, "spread": spread}
        for config, (ms, spread) in figures.items()
    }
    return {
        "label": backend,
        "backend": backend,
        "nlse": "",
        "load": [],
        "configs": configs,
    }


@pytest.mark.parametrize("backend", sorted(ACCEPTANCE_CONFIGS))
def test_the_acceptance_matrix_is_t9s(backend):
    """Every configuration once; DDGPE, whose out_field has no method, no RK4."""
    configs = perf_acceptance.matrix(
        backend, perf_acceptance.DEFAULT_GRIDS, perf_acceptance.DEFAULT_LINES
    )
    assert len({config.key for config in configs}) == ACCEPTANCE_CONFIGS[backend]
    assert not [c for c in configs if c.solver == "DDGPE" and c.method == "rk4"]


def test_an_acceptance_run_writes_every_repetition(monkeypatch, tmp_path):
    """Each configuration gets a slope per repetition, from the steps counted."""
    monkeypatch.setattr(perf_acceptance, "SLOPE_STEP_POINTS", 0)
    monkeypatch.setattr(perf_acceptance, "SLOPE_CHUNKS", 0)
    out = tmp_path / "report.json"
    perf_acceptance.main(
        [
            *("--backend", "CPU", "--baseline", "test", "--repetitions", "1"),
            *("--grids", str(ACCEPTANCE_GRID), "--lines", str(ACCEPTANCE_LINE)),
            *("--out", str(out)),
        ]
    )
    configs = json.loads(out.read_text())["configs"]
    assert len(configs) == ACCEPTANCE_SMALL_CONFIGS
    for key, entry in configs.items():
        (rep,) = entry["reps"]
        assert "ms_per_step" in rep, f"{key}: {rep}"
        assert (rep["low_steps"], rep["high_steps"]) == tuple(entry["steps"])


def test_adapt_delta_z_runs_count_the_steps_it_took(monkeypatch):
    """adapt_delta_z changes the step, so the steps are its calls, not those asked."""
    monkeypatch.setattr(perf_acceptance, "SLOPE_STEP_POINTS", 0)
    config = perf_acceptance.Config("NLSE", ACCEPTANCE_GRID, "lie", "adapt1")
    nlse_module = perf_acceptance.load_package(None)
    asked = perf_acceptance.run_lengths(config)
    with open(os.devnull, "w") as sink:
        rep = perf_acceptance.measure_once(nlse_module, "CPU", config, asked, sink)
    assert 0 < rep["low_steps"] < rep["high_steps"]
    assert (rep["low_steps"], rep["high_steps"]) != asked


def test_a_slope_is_timed_on_one_solver_after_an_untimed_run(monkeypatch):
    """A solver's first run is not timed: its fixed cost would swamp the slope."""
    config = perf_acceptance.Config("NLSE", ACCEPTANCE_GRID, "lie", "none")
    built, ran = [], []
    seconds = iter(PRIMED_RUN_SECONDS)
    monkeypatch.setattr(
        perf_acceptance, "make_solver", lambda *args: built.append(args) or len(built)
    )
    monkeypatch.setattr(
        perf_acceptance,
        "timed_run",
        lambda module, config, prepared, steps, sink: (
            ran.append((prepared, steps)) or next(seconds),
            steps,
        ),
    )
    rep = perf_acceptance.measure_once(None, "CPU", config, (10, 35), None)
    assert len(built) == 1
    assert ran == [(1, 10), (1, 10), (1, 35)]
    assert (rep["low_s"], rep["high_s"]) == PRIMED_RUN_SECONDS[1:]
    assert rep["ms_per_step"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    "span,extra,growth",
    [
        (0.6, 30, None),  # long enough on both counts
        (0.1, 30, 6.0),  # 0.5 s x 1.2 margin / 0.1 s
        (0.6, 5, 5.0),  # 25 steps / 5
        (0.45, 30, 2),  # at least doubled
        (-0.1, 30, 100),  # a slope lost in the noise: the most growth
    ],
)
def test_the_slope_grows_to_half_a_second_and_25_steps(span, extra, growth):
    """The runs are lengthened until they differ by slope_seconds and 25 steps."""
    rep = {
        "low_s": 1.0,
        "high_s": 1.0 + span,
        "low_steps": 10,
        "high_steps": 10 + extra,
    }
    seconds = perf_acceptance.slope_seconds("MLX")
    assert perf_acceptance.growth_needed(rep, seconds) == pytest.approx(growth)


@pytest.mark.parametrize("backend,seconds", [("CPU", 2.5), ("CUPY", 0.5)])
def test_the_slope_lasts_five_calls_of_the_backend(backend, seconds):
    """The CPU's call is 0.5 s, a GPU's 0.1 s."""
    assert perf_acceptance.slope_seconds(backend) == pytest.approx(seconds)


def test_criterion_1_is_said_retired_and_the_others_judged(tmp_path, capsys):
    """The comparison prints criterion 1 as retired, and judges 2 to 4 alone."""
    config = perf_acceptance.Config("NLSE", 1024, "lie", "none")
    paths = []
    for side in perf_acceptance.COMPARED:
        path = tmp_path / f"{side}.json"
        path.write_text(json.dumps(acceptance_report("CPU", {config: (1.0, 1.0)})))
        paths.append(path)
    assert perf_acceptance.compare(*paths) == 0
    out = capsys.readouterr().out
    assert f"criterion 1: {perf_acceptance.RETIRED_1}" in out
    assert "verbose/quiet <=" not in out


@pytest.mark.parametrize("factor,verdict", [(1.04, "PASS"), (1.06, "FAIL")])
def test_no_callback_may_not_be_slower_than_its_spread(factor, verdict):
    """Criterion 3: the larger side's spread is the tolerance."""
    config = perf_acceptance.Config("CNLSE", 2048, "rk4", "none")
    base = acceptance_report("CL", {config: (REFERENCE_MS, REFERENCE_SPREAD)})
    patched = acceptance_report("CL", {config: (REFERENCE_MS * factor, 1.0)})
    assert perf_acceptance.criterion_3(base, patched) == verdict


def test_no_baseline_is_skipped_and_said(capsys):
    """Criterion 3 counts and prints a configuration the baseline lacks."""
    config = perf_acceptance.Config("NLSE", 1024, "lie", "none")
    other = config._replace(points=2048)
    base = acceptance_report("CPU", {config: (REFERENCE_MS, 1.0)})
    patched = acceptance_report(
        "CPU", {config: (REFERENCE_MS, 1.0), other: (REFERENCE_MS, 1.0)}
    )
    assert perf_acceptance.criterion_3(base, patched) == "PASS"
    assert "1 skipped" in capsys.readouterr().out


def test_a_configuration_failed_on_both_trees_is_skipped():
    """Criterion 3 fails only a patched failure the baseline did not share."""
    config = perf_acceptance.Config("NLSE", 1024, "lie", "none")
    failed = acceptance_report("CPU", {config: (None, None)})
    assert perf_acceptance.criterion_3(failed, failed) == "N/A"
    measured = acceptance_report("CPU", {config: (REFERENCE_MS, 1.0)})
    assert perf_acceptance.criterion_3(measured, failed) == "FAIL"


def test_a_run_stays_in_the_medium():
    """The benchmark L would end the medium inside a long run; none does."""
    config = perf_acceptance.Config("NLSE", ACCEPTANCE_GRID, "lie", "none")
    nlse_module = perf_acceptance.load_package(None)
    prepared = perf_acceptance.make_solver(nlse_module, "CPU", config)
    assert prepared.simu._medium_ends(FAR_Z) == (FAR_Z,)


@pytest.mark.parametrize(
    "backend,ms,verdict",
    [
        ("MLX", 0.155, "PASS"),
        ("MLX", 0.156, "FAIL"),
        ("CUPY", 0.40, "PASS"),
        ("CUPY", 0.41, "FAIL"),
        ("CPU", 9.0, "N/A"),
    ],
)
def test_a_callback_step_is_held_to_section_1(backend, ms, verdict):
    """Criterion 2 at 1024²: MLX 0.149 x 0.140 / 0.134 and 0.31, CUPY 0.407 (§1)."""
    noop = perf_acceptance.Config("NLSE", 1024, "lie", "noop")
    none = noop._replace(callback="none")
    report = acceptance_report(backend, {noop: (ms, 1.01), none: (ms, 1.0)})
    assert perf_acceptance.criterion_2(report, report) == verdict


@pytest.mark.parametrize("factor,verdict", [(1.0, "PASS"), (1.1, "FAIL")])
def test_a_step_change_may_not_be_slower_than_the_baseline(factor, verdict):
    """Criterion 4: adapt_delta_z every step, at both grids."""
    figures = {}
    for n in perf_acceptance.ADAPT_GRIDS:
        noop = perf_acceptance.Config("NLSE", n, "lie", "noop")
        figures[noop] = (REFERENCE_MS, 1.0)
        figures[noop._replace(callback="adapt1")] = (REFERENCE_MS, REFERENCE_SPREAD)
    base = acceptance_report("MLX", figures)
    slower = {c: (ms * factor, spread) for c, (ms, spread) in figures.items()}
    patched = acceptance_report("MLX", slower)
    assert perf_acceptance.criterion_4(base, patched) == verdict


def test_the_pool_benchmark_times_the_step_and_kernels_on_each_count():
    """Every count gets one step time per round and a time per kernel."""
    threads = cpu_kernels._LIB.nlse_cpu_threads()
    try:
        pool_threads.resize(POOL_COUNTS[0])
        assert cpu_kernels._LIB.nlse_cpu_threads() == POOL_COUNTS[0]
        steps, best, path = pool_threads.measure(POOL_N, POOL_COUNTS)
    finally:
        pool_threads.resize(threads)
    assert {count: len(times) for count, times in steps.items()} == dict.fromkeys(
        POOL_COUNTS, pool_threads.ROUNDS
    )
    assert all(
        0 < ms < float("inf") for count in POOL_COUNTS for ms in best[count].values()
    )
    assert path == POOL_PATH
