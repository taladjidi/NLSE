"""Time NLSE_3d's Strang step with its half steps merged and unmerged.

One process, the two sides interleaved, the time per step taken as the slope
between two run lengths so that the bracket and the setup drop out.

    python benchmarks/strang_merge_3d.py --backend CPU --nx 128 --nt 128
"""

import argparse
import statistics
import time
from functools import partial

import numpy as np
from NLSE import NLSE_3d, Splitting
from profile_backends import check_step_kept, interleave, step_slope
from scipy.constants import c

WINDOW = 5e-3  # m, transverse
WINDOW_T = 1e-12  # s
WAIST = 1e-3  # m
PULSE_FRACTION = 6  # the pulse's 1/e half-width is the time window over this
LENGTH = 1e-2  # m
ALPHA = 10.0  # 1/m, so that the solved lossy step is in the run
ENERGY = 1e-6  # J
N2 = 1e-20  # m^2/W
ISAT = 1e10  # W/m^2
D0 = 1e-26  # s^2/m
STEPS_IN_LENGTH = 2000  # the step asked is LENGTH over this, under both limits
STEPS_LOW = 20
STEPS_HIGH = 60
ROUNDS = 5
MS_PER_S = 1e3


def build(backend, nx, nt, merged):
    """Return a lossy, saturable NLSE_3d that merges its half steps or not."""
    simu = NLSE_3d(
        alpha=ALPHA,
        energy=ENERGY,
        window=[WINDOW, WINDOW, WINDOW_T],
        n2=N2,
        D0=D0,
        vg=c,
        V=None,
        L=LENGTH,
        NX=nx,
        NY=nx,
        NZ=nt,
        Isat=ISAT,
        backend=backend,
    )
    simu._lie_step_is_strang_body = merged
    return simu


def pulse(simu):
    """Return a Gaussian pulse on the solver's grid, in complex64."""
    X, Y, T = np.meshgrid(simu.X, simu.Y, simu.T)
    envelope = np.exp(
        -(X**2 + Y**2) / WAIST**2 - T**2 / (WINDOW_T / PULSE_FRACTION) ** 2
    )
    return envelope.astype(np.complex64)


def run(simu, field, steps):
    """Return the seconds of a Strang run of ``steps`` steps, and its result."""
    delta_z = LENGTH / STEPS_IN_LENGTH
    start = time.perf_counter()
    out = simu.out_field(
        field,
        steps * delta_z,
        delta_z=delta_z,
        splitting=Splitting.STRANG,
        verbose=False,
    )
    out = np.asarray(simu._backend.to_numpy(out))  # forces a lazy or queued result
    elapsed = time.perf_counter() - start
    check_step_kept(simu, delta_z)
    return elapsed, out


def per_step_ms(simu, field):
    """Return the milliseconds a step takes, from the slope between two runs."""
    seconds = step_slope(
        lambda steps: run(simu, field, steps)[0], STEPS_LOW, STEPS_HIGH, warm_up=False
    )
    return seconds * MS_PER_S


def measure(backend, nx, nt, rounds):
    """Time both sides and compare their results.

    Args:
        backend (str):
            Backend name; the run is refused if the solver falls back to another.
        nx (int): Points along x and y, and along time.
        nt (int): Points along x and y, and along time.
        rounds (int): Interleaved timings of each side.

    Returns:
        tuple: Per side (``"unmerged"``, ``"merged"``) the step times in ms, and the
            largest difference between the two results over the peak.
    """
    sides = {
        name: build(backend, nx, nt, merged)
        for name, merged in (("unmerged", False), ("merged", True))
    }
    for name, simu in sides.items():
        if simu._backend.name != backend:
            raise RuntimeError(f"asked {backend}, got {simu._backend.name}")
        if simu._merges_strang_halves(Splitting.STRANG) != (name == "merged"):
            raise RuntimeError(f"the {name} side does not run as its name says")
    field = pulse(sides["merged"])
    results = {name: run(simu, field, STEPS_LOW)[1] for name, simu in sides.items()}
    apart = np.max(np.abs(results["merged"] - results["unmerged"])) / np.max(
        np.abs(results["unmerged"])
    )
    per_step = {name: partial(per_step_ms, simu, field) for name, simu in sides.items()}
    return interleave(per_step, rounds), float(apart)


def main(argv=None):
    """Print the step time of both sides and how far their results are apart."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="CPU")
    parser.add_argument("--nx", type=int, default=128, help="points along x and y")
    parser.add_argument("--nt", type=int, default=128, help="points along time")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args(argv)

    times, apart = measure(args.backend, args.nx, args.nt, args.rounds)
    median = {name: statistics.median(values) for name, values in times.items()}
    spread = {name: max(values) - min(values) for name, values in times.items()}
    print(
        f"{args.backend} {args.nx}x{args.nx}x{args.nt} complex64 strang, slope "
        f"{STEPS_LOW}->{STEPS_HIGH} steps, {args.rounds} rounds: "
        f"unmerged {median['unmerged']:.3f} ms (spread {spread['unmerged']:.3f}), "
        f"merged {median['merged']:.3f} ms (spread {spread['merged']:.3f}), "
        f"ratio {median['merged'] / median['unmerged']:.3f}; "
        f"results {apart:.2e} of the peak apart after {STEPS_LOW} steps"
    )


if __name__ == "__main__":
    main()
