#!/usr/bin/env python3
"""Time a batch whose members have their own n2 and alpha against a shared one.

    python benchmarks/parameter_sweep.py
    python benchmarks/parameter_sweep.py --sizes 1024 2048 --batches 8 32
    python benchmarks/parameter_sweep.py --sides shared --batches 0 8 --no-callbacks

CUPY only. A sweep of n2 and alpha over the batch's members ("swept") and the
same batch at one n2 and alpha ("shared"), alternated over rounds; per-step
cost from the slope of ``out_field`` between two step counts, the minimum over
rounds. Each cell says whether each side took the fused-axis passes. A batch
of 0 is one unbatched grid. One JSON line per cell, after one of configuration.
"""

import argparse
import contextlib
import json
import platform
import sys
from functools import partial, partialmethod
from unittest import mock

import cupy as cp
import numpy as np
from NLSE import CNLSE, NLSE, Splitting
from NLSE.backends import cupy_backend, get_backend
from profile_backends import check_step_kept, interleave, step_slope

WAIST = 2.23e-3  # m
POWER = 1.05  # W
N2 = -1.6e-9  # m^2/W
ALPHA = 0.5  # 1/m, the first member's intensity loss
DELTA_Z = 3e-6  # m, under the split-step limit at 4096^2 (3.87e-6, NLSE warns)
SPREAD = 0.5  # the members' n2 and alpha run from 1 to 1 + SPREAD times these
STEPS_LOW, STEPS_HIGH = 10, 60
ROUNDS = 3
SOLVERS = {"NLSE": NLSE, "CNLSE": CNLSE}
SIDES = ("shared", "swept")
UNBATCHED = 0  # --batches value of one grid, no batch axis
SERVE = cupy_backend.CUPYBackend.open_segment


def factors(batch: int) -> np.ndarray:
    """Return each member's factor on n2 and alpha, shaped to broadcast over its grid."""
    values = 1 + SPREAD * np.arange(batch) / max(batch - 1, 1)
    return values.reshape(-1, 1, 1)


def build(cls: type, n: int, batch: int, swept: bool):
    """Return the solver on an n x n grid, n2 and alpha swept over the batch or shared."""
    coupled = cls is CNLSE
    scale = factors(batch) if swept else 1.0
    kwargs = {
        "alpha": ALPHA * scale,
        "power": POWER,
        "window": 4 * WAIST,
        "n2": N2 * scale,
        "V": None,
        "L": STEPS_HIGH * DELTA_Z,
        "NX": n,
        "NY": n,
        "backend": "CUPY",
    }
    if coupled:
        kwargs["n12"] = N2 / 10
    return cls(**kwargs)


def field(cls: type, n: int, batch: int):
    """Return a Gaussian of the solver's shape, one per member, complex64 on the device."""
    x = np.linspace(-2 * WAIST, 2 * WAIST, n)
    xx, yy = np.meshgrid(x, x)
    beam = np.exp(-(xx**2 + yy**2) / WAIST**2).astype(np.complex64)
    one = np.stack([beam, beam]) if cls is CNLSE else beam
    lead = () if batch == UNBATCHED else (batch,)
    return cp.asarray(np.broadcast_to(one, (*lead, *one.shape)).copy())


def spy(backend, segment, *, taken: list):
    """Open the segment as the backend does, noting whether the passes took it."""
    stepper = SERVE(backend, segment)
    taken.append(stepper is not None)
    return stepper


def time_run(simu, E, splitting: Splitting, steps: int) -> float:
    """Return the device seconds of a run of this many steps, the step checked kept."""
    with get_backend("CUPY").timed() as timing:
        simu.out_field(
            E,
            steps * DELTA_Z,
            delta_z=DELTA_Z,
            splitting=splitting,
            normalize=False,
            verbose=False,
        )
    check_step_kept(simu, DELTA_Z)
    return timing.device


def per_step(cls: type, n: int, batch: int, splitting: Splitting, swept: bool, taken):
    """Return one side's per-step cost, noting in ``taken`` which path it ran."""
    simu, E = build(cls, n, batch, swept), field(cls, n, batch)
    with mock.patch.object(
        cupy_backend.CUPYBackend, "open_segment", partialmethod(spy, taken=taken)
    ):
        run = partial(time_run, simu, E, splitting)
        cost = step_slope(run, STEPS_LOW, STEPS_HIGH, warm_up=True)
    del simu, E
    cp.get_default_memory_pool().free_all_blocks()
    return cost


def refuse_callback(plan, symbol: str) -> bool:
    """Stand for a cuFFT that takes no store callback."""
    return False


def callbacks(enabled: bool):
    """Return a context in which cuFFT plans take their store callbacks, or not."""
    if enabled:
        return contextlib.nullcontext()
    return mock.patch.object(cupy_backend._CuFFTPlan, "_callback_plan", refuse_callback)


def cell(cls: type, n: int, batch: int, splitting: Splitting, args) -> dict:
    """Return one cell's row: each side's best per-step cost and path, and the ratio."""
    taken = {side: [] for side in args.sides}
    get_backend("CUPY").clear_fft_plans()
    costs = interleave(
        {
            side: partial(
                per_step, cls, n, batch, splitting, side == "swept", taken[side]
            )
            for side in args.sides
        },
        args.rounds,
    )
    row = {"solver": cls.__name__, "n": n, "batch": batch, "splitting": splitting.value}
    for side in args.sides:
        row[f"{side}_ms"] = round(min(costs[side]) * 1e3, 4)
        row[f"{side}_spread"] = round(max(costs[side]) / min(costs[side]) - 1, 4)
        row[f"{side}_passes"] = bool(taken[side]) and all(taken[side])
    if set(SIDES) <= set(args.sides):
        row["swept_over_shared"] = round(row["swept_ms"] / row["shared_ms"], 3)
    else:
        pass  # one side: no ratio
    return row


def configuration(args) -> dict:
    """Return the device, driver, library versions and settings of the run."""
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return {
        "gpu": device["name"].decode(),
        "driver": cp.cuda.runtime.driverGetVersion(),
        "runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
        "python": platform.python_version(),
        "callbacks": not args.no_callbacks,
        "rounds": args.rounds,
        "steps": [STEPS_LOW, STEPS_HIGH],
        "delta_z": DELTA_Z,
    }


def main(argv=None) -> int:
    """Time each cell and print it as a JSON line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 2048])
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 32])
    parser.add_argument(
        "--solvers", nargs="+", choices=sorted(SOLVERS), default=["NLSE"]
    )
    parser.add_argument(
        "--splittings",
        nargs="+",
        choices=(Splitting.LIE.value, Splitting.STRANG.value),
        default=[Splitting.LIE.value, Splitting.STRANG.value],
    )
    parser.add_argument("--sides", nargs="+", choices=SIDES, default=list(SIDES))
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--no-callbacks", action="store_true")
    args = parser.parse_args(argv)
    if UNBATCHED in args.batches and "swept" in args.sides:
        parser.error("one grid (--batches 0) has no sweep: pass --sides shared")
    else:
        pass  # every cell has its sides
    print(json.dumps(configuration(args)), flush=True)
    with callbacks(not args.no_callbacks):
        for name in args.solvers:
            for n in args.sizes:
                for batch in args.batches:
                    for splitting in args.splittings:
                        row = cell(SOLVERS[name], n, batch, Splitting(splitting), args)
                        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
