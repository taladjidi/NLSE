#!/usr/bin/env python3
"""Time NLSE_radial's step: two beams, LIE, a Kerr medium with loss.

    python benchmarks/radial_step.py --backend CPU --dtype complex128
    python benchmarks/radial_step.py --backend MLX --nodes 1024 2048 --rows 2

0.2 m at 50 um steps, the march the fit tool's bars were timed on
(docs/optimization-log.md, "NLSE_radial"): each run's wall time over its 4000
steps, field back on the host, after one warm run; min and median of the runs.
"""

import argparse
import statistics
import time
import warnings

import numpy as np

DISTANCE = 0.2  # m
STEP = 50e-6  # m
# A disc wide enough that 50 um stays under the split-step limit at 4096
# nodes: it is under 1 rad of k_max^2 / 2k a step there (step_size.py
# _dispersion_max_dz allows 2.5 with a weak nonlinearity).
WINDOW = 25e-3  # m, the diameter
WAIST = 1e-3  # m, of the first beam; each next one 0.8 times the last's
POWER = 1.0  # W
N2 = -1e-9  # m^2/W
ALPHA = 5.0  # 1/m


def beams(simu, rows, dtype):
    """Return ``rows`` Gaussians on the solver's nodes."""
    radii = simu.X.astype(np.float64)
    fields = [np.exp(-(radii**2) / (WAIST * 0.8**i) ** 2) for i in range(rows)]
    return np.stack(fields).astype(dtype)


def time_steps(backend, nodes, rows, dtype, runs):
    """Return each run's time a step, in ms, after one warm run.

    Args:
        backend (str): Backend name.
        nodes (int): ``NX``.
        rows (int): Beams in the batch.
        dtype (np.dtype): Complex dtype of the field.
        runs (int): Timed runs.

    Returns:
        list[float]: ms a step, one per run.
    """
    from NLSE import Method, NLSE_radial, Splitting

    simu = NLSE_radial(
        alpha=ALPHA,
        power=POWER,
        window=WINDOW,
        n2=N2,
        V=None,
        L=DISTANCE,
        NX=nodes,
        backend=backend,
    )
    field = beams(simu, rows, dtype)
    steps = round(DISTANCE / STEP)
    times = []
    with warnings.catch_warnings():
        # A capped step would time another march.
        warnings.filterwarnings("error", message="delta_z=")
        for _ in range(runs + 1):
            start = time.perf_counter()
            out = simu.out_field(
                field,
                DISTANCE,
                delta_z=STEP,
                method=Method.SPLIT_STEP,
                splitting=Splitting.LIE,
                verbose=False,
                plot=False,
                normalize=False,
            )
            if not isinstance(out, np.ndarray):
                simu._backend.to_numpy(out)
            times.append(1e3 * (time.perf_counter() - start) / steps)
    return times[1:]


def main():
    """Print min and median ms a step for each node count."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="CPU")
    parser.add_argument("--nodes", type=int, nargs="+", default=[2048])
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--dtype", default="complex64")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    dtype = np.dtype(args.dtype)
    for nodes in args.nodes:
        times = time_steps(args.backend, nodes, args.rows, dtype, args.runs)
        print(
            f"{args.backend} {dtype} N={nodes} rows={args.rows}: "
            f"min {min(times):.4f} ms, median {statistics.median(times):.4f} ms a step"
        )


if __name__ == "__main__":
    main()
