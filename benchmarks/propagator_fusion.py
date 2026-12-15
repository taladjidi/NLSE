#!/usr/bin/env python3
"""Measure what folding the propagator into the transform is worth.

    python benchmarks/propagator_fusion.py
    python benchmarks/propagator_fusion.py --sizes 1024 2048 --solver NLSE

The CUPY backend can apply the propagator from a cuFFT store callback, as the
forward transform writes each element, instead of in a pass of its own
(NLSE/kernels/cuda_source/fft_callbacks.cu). What that saves is traffic: a step
that read the field, read the propagator and wrote the field back now reads the
propagator inside a write that was happening anyway. On a backend at the
bandwidth bound, that is the whole of the difference.

Both sides run in this process, alternating which goes first, because the
machine drifts by more than the effect. Per-step cost is the slope between two
step counts, so planning, the propagator build and the transfers cancel rather
than being divided by the step count -- the same reason profile_backends.py
does it that way.

The unfused side is the path a plan takes where cuFFT refuses every
callback (``fusion_allowed`` below), and a plan settles what it fuses as it
runs, so each side starts from the backend's plans cleared.
"""

import argparse
import contextlib
import statistics
import sys
import time
from functools import partial
from unittest import mock

import numpy as np
from NLSE import CNLSE, NLSE, Method, Splitting
from NLSE.backends import get_backend
from profile_backends import WAIST, check_step_kept, interleave, step_for, step_slope

POWER = 1.05
N2 = -1.6e-9
ISAT = 1e5
BACKEND = "CUPY"  # the only backend with a store callback
STEPS_LOW = 20
STEPS_HIGH = 220
ROUNDS = 4

SOLVERS = {"NLSE": NLSE, "CNLSE": CNLSE}


def build(cls, n):
    """Return a solver of this class on an n x n grid."""
    kwargs = {
        "alpha": 1.0,
        "power": POWER,
        "window": 4 * WAIST,
        "n2": N2,
        "V": None,
        "L": 10e-3,
        "Isat": ISAT,
        "NX": n,
        "NY": n,
        "backend": BACKEND,
    }
    if cls is CNLSE:
        kwargs["n12"] = N2 / 10
    return cls(**kwargs)


def field(cls, n, dtype):
    """Return a smooth field of the shape this solver takes."""
    x = np.linspace(-2 * WAIST, 2 * WAIST, n)
    xx, yy = np.meshgrid(x, x)
    beam = np.exp(-(xx**2 + yy**2) / WAIST**2).astype(dtype)
    return np.stack([beam, beam]) if cls is CNLSE else beam


def time_run(cls, n, steps, dtype, **kw):
    """Return the wall time of a propagation of this many steps.

    Raises if the solver lowered the step: the slope would then be the cost
    of more than one step.
    """
    simu = build(cls, n)
    E = field(cls, n, dtype)
    delta_z = step_for(simu)
    start = time.perf_counter()
    simu.out_field(E, steps * delta_z, delta_z=delta_z, verbose=False, plot=False, **kw)
    elapsed = time.perf_counter() - start
    check_step_kept(simu, delta_z)
    return elapsed


def refuse_every_callback(plan, symbol):
    """Stand in for ``_CuFFTPlan._callback_plan``: no plan takes a callback.

    Args:
        plan (_CuFFTPlan): The plan asking.
        symbol (str): The callback it asks for.

    Returns:
        bool: False: the plan runs without the callback.
    """
    return False


def fusion_allowed(fuse):
    """Return a context in which new CUPY plans may take their callbacks, or not.

    Args:
        fuse (bool): Whether a plan built inside may fold steps into its transforms.

    Returns:
        contextlib.AbstractContextManager:
            Nothing to undo when ``fuse``; otherwise the patch of
            ``_CuFFTPlan._callback_plan`` that declines every callback.
    """
    if fuse:
        return contextlib.nullcontext()
    # Imported here: it needs CuPy, and the tests import this file without.
    from NLSE.backends.cupy_backend import _CuFFTPlan

    return mock.patch.object(_CuFFTPlan, "_callback_plan", refuse_every_callback)


def per_step(cls, n, fuse, dtype, **kw):
    """Return the cost of one step, as the slope between two step counts."""
    get_backend(BACKEND).clear_fft_plans()
    with fusion_allowed(fuse):
        run = partial(time_run, cls, n, dtype=dtype, **kw)
        # The warm-up: the first run of a size compiles the kernels and the
        # callback, which belongs to neither point on the line.
        return step_slope(run, STEPS_LOW, STEPS_HIGH, warm_up=True)


def fused_kinds(cls, n, dtype, **kw):
    """Return what the plan ended up fusing, to prove the run took the path."""
    get_backend(BACKEND).clear_fft_plans()
    simu = build(cls, n)
    delta_z = step_for(simu)
    simu.out_field(
        field(cls, n, dtype),
        3 * delta_z,
        delta_z=delta_z,
        verbose=False,
        plot=False,
        **kw,
    )
    fused = getattr(simu.plans[0], "_fused", {})
    return ",".join(fused) or "none"


def measure(cls, n, dtype, **kw):
    """Return per-step costs for both sides, alternating which goes first."""
    return interleave(
        {
            "unfused": partial(per_step, cls, n, False, dtype, **kw),
            "fused": partial(per_step, cls, n, True, dtype, **kw),
        },
        ROUNDS,
    )


def main(argv=None):
    """Time the fused and unfused linear step, and say what moved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="*", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument("--solver", choices=sorted(SOLVERS), default="NLSE")
    parser.add_argument(
        "--method",
        choices=[member.value for member in Method],
        default=Method.SPLIT_STEP.value,
    )
    parser.add_argument(
        "--splitting",
        choices=(Splitting.LIE.value, Splitting.STRANG.value),
        default=Splitting.LIE.value,
    )
    parser.add_argument("--double", action="store_true", help="propagate complex128")
    args = parser.parse_args(argv)

    cls = SOLVERS[args.solver]
    dtype = np.complex128 if args.double else np.complex64
    method = Method(args.method)
    kw = {"method": method, "splitting": Splitting(args.splitting)}
    if method is Method.RK4:
        kw.pop("splitting")

    print(
        f"{args.solver}, {args.method}, {np.dtype(dtype).name}, "
        f"{ROUNDS} rounds, per-step cost from the "
        f"{STEPS_LOW}->{STEPS_HIGH} step slope"
    )
    print(
        f"\n{'grid':>7s} {'fused what':11s} {'unfused':>9s} {'fused':>9s} "
        f"{'gain':>6s} {'noise':>6s}"
    )
    for n in args.sizes:
        kinds = fused_kinds(cls, n, dtype, **kw)
        sides = measure(cls, n, dtype, **kw)
        unfused, fused = min(sides["unfused"]), min(sides["fused"])
        # How much a side moved between rounds of the same code, which is the
        # smallest difference this machine can be said to have resolved.
        noise = max(max(v) / min(v) - 1 for v in sides.values())
        print(
            f"{n:5d}^2 {kinds:11s} {unfused * 1e3:8.3f}ms {fused * 1e3:8.3f}ms "
            f"{unfused / fused:5.2f}x {noise:5.1%}"
        )
        if statistics.mean(sides["fused"]) > statistics.mean(sides["unfused"]):
            print("        the fused side was slower here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
