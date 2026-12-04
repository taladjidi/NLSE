#!/usr/bin/env python3
"""NonlocalChi on a coarse medium: a run timed, chi_map's share, its output.

    python benchmarks/nonlocal_chi_coarse.py run 1024 2 --out out/g_1024_2.npz
    python benchmarks/nonlocal_chi_coarse.py run 1024 2 --pair --out out/p_1024_2.npz
    python benchmarks/nonlocal_chi_coarse.py compare out/g_1024_1.npz out/g_1024_2.npz

``run``: the example's tier two (``examples/alkalichi_vapour.py``: 1 W,
waist 2.23 mm, 12.8 mm window, 150 C, -2 GHz, 5 slabs of 1 mm) at N^2 on a
medium f times coarser a side, timed after an untimed run: the whole run,
chi_map's mean over the run's solves (the z = 0 solve and one a slab), the
z = 0 solve alone (from a zero start) and the propagation per slab. Run it under ``/usr/bin/time -l`` for
the peak memory, one run a process. ``--pair`` imprints a vortex pair on the
beam (PAIR_SEPARATION apart, cores PAIR_CORE). ``compare``: the relative L2
distance of two outputs, and their largest phase difference on the lit pixels.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

# alkalichi's vortex plane (docs/how-to/nonlocal-slab.md, "Read chi out on a
# finer grid"): a pair 200 um apart along x, cores 50 um, on the beam's axis.
PAIR_SEPARATION = 200e-6  # m
PAIR_CENTRES = (-PAIR_SEPARATION / 2, PAIR_SEPARATION / 2)  # m, along x
PAIR_CORE = 50e-6  # m
# Lit pixels: I over the peak above this (alkalichi's error metric, same page).
LIT = 1e-3
DECIMALS = 3  # of the seconds printed: ms


def beam(simu, pair):
    """Return the example's beam, with a vortex pair on it if pair."""
    import alkalichi_vapour as ex

    field = ex.gaussian(simu)
    if pair:
        for x0 in PAIR_CENTRES:
            r = np.hypot(simu.XX - x0, simu.YY)
            angle = np.arctan2(simu.YY, simu.XX - x0)
            field = field * np.tanh(r / PAIR_CORE) * np.exp(1j * angle)
    else:
        pass  # the example's Gaussian
    return field.astype(np.complex64)


def run(args):
    """Time the example's tier two at N^2 on a medium f times coarser."""
    import alkalichi_vapour as ex
    from alkalichi.nonlocal_chi import chi_map
    from NLSE import NonlocalChi

    table = ex.build_pumping_table(ex.TEMPERATURE, ex.DETUNING)
    ex.N = args.n  # the example's solver, at N^2
    simu = ex.solver(table.wavelength)
    grid = ex.plane_grid(simu.X[:: args.f], simu.Y[:: args.f], ex.CELL_RADIUS)
    medium = ex.nonlocal_medium(
        grid, table, ex.default_transport(table, ex.CELL_RADIUS)
    )
    slabs = NonlocalChi(medium, slab_length=ex.SLAB_LENGTH)
    slabs._method = None if args.cpu else slabs._method
    field = beam(simu, args.pair)
    slabs.out_field(simu, field, ex.LENGTH, verbose=False)  # untimed: builds all
    spent = []
    slabs._chi_map = partial(timed_chi_map, chi_map, spent)
    start = time.perf_counter()
    out = simu.to_numpy(slabs.out_field(simu, field, ex.LENGTH, verbose=False))
    total = time.perf_counter() - start
    count = round(ex.LENGTH / ex.SLAB_LENGTH)
    if args.out:
        np.savez(args.out, field=out)
    else:
        pass  # timing only
    print(
        json.dumps(
            {
                "N": args.n,
                "f": args.f,
                "pair": args.pair,
                "box": medium.grid.box_shape,
                "backend": type(simu._backend).__name__,
                "solves": len(spent),
                "run_s": round(total, DECIMALS),
                "chi_map_per_solve_s": round(sum(spent) / len(spent), DECIMALS),
                "first_solve_s": round(spent[0], DECIMALS),
                "propagation_per_slab_s": round((total - sum(spent)) / count, DECIMALS),
            }
        )
    )


def timed_chi_map(chi_map, spent, *args, **kwargs):
    """Return chi_map's result, its seconds appended to spent."""
    start = time.perf_counter()
    result = chi_map(*args, **kwargs)
    spent.append(time.perf_counter() - start)
    return result


def compare(args):
    """Print the relative L2 distance and the largest lit phase difference."""
    want = np.load(args.reference)["field"].astype(np.complex128)
    got = np.load(args.other)["field"].astype(np.complex128)
    intensity = np.abs(want) ** 2
    lit = intensity > LIT * intensity.max()
    phase = np.abs(np.angle(got[lit] * np.conj(want[lit])))
    print(
        json.dumps(
            {
                "relative_l2": float(np.linalg.norm(got - want) / np.linalg.norm(want)),
                "max_lit_phase_rad": float(phase.max()),
            }
        )
    )


def main(argv=None):
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("run")
    command.add_argument("n", type=int)
    command.add_argument("f", type=int)
    command.add_argument("--pair", action="store_true")
    command.add_argument("--cpu", action="store_true", help="the CPU chi solve")
    command.add_argument("--out")
    command.set_defaults(call=run)
    command = commands.add_parser("compare")
    command.add_argument("reference")
    command.add_argument("other")
    command.set_defaults(call=compare)
    args = parser.parse_args(argv)
    args.call(args)


if __name__ == "__main__":
    main()
