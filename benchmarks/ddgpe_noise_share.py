"""Time DDGPE's noise: a step without it, a step with it, and add_noise alone.

The share is add_noise over a step plus add_noise: what the noise costs a noisy
run. Each time is the best of a few runs after a warm-up;
docs/optimization-log.md, "DDGPE noise on the device", holds the measurements.

    python benchmarks/ddgpe_noise_share.py --backend CPU --n 1024 --batch 1
"""

import argparse
import time
from functools import partial

import numpy as np
from NLSE import DDGPE, Splitting

# The polariton of examples/ddgpe.py: energies in meV over hbar, so rates in 1/ps.
H_BAR = 0.654  # meV ps
PARAMS = {
    "gamma": 0.07 / H_BAR,
    "power": 1.0,
    "window": 256.0,  # um
    "g": 1e-2 / H_BAR,
    "omega": 5.07 / H_BAR,
    "T": 1.0,  # ps
    "omega_exc": 1484.44 / H_BAR,
    "omega_cav": 1482.76 / H_BAR,
    "detuning": 0.17 / H_BAR,
    "k_z": 27.0,
}
DELTA_T = 1e-4  # ps
STEPS = 5
REPEATS = 5
NOISE = 1.0  # add_noise's amplitude, in its own unit
SEED = 1
COMPONENTS = 2  # exciton and cavity
MS_PER_S = 1e3


def no_noise(simu, A, t, i):
    """Do nothing: the callback of the run without noise."""


def best_seconds(run, repeats):
    """Return the shortest of ``repeats`` timed calls of ``run``, after one untimed.

    Args:
        run (callable): Takes no argument and returns once its work is done.
        repeats (int): Timed calls.

    Returns:
        float: Seconds.
    """
    run()
    taken = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        taken.append(time.perf_counter() - start)
    return min(taken)


def propagate(simu, shape, callback, callback_args):
    """Run STEPS steps of a zero field with no excitation and one more callback."""
    field = np.zeros(shape, np.complex64)
    profile = np.zeros(shape[-2:], np.complex64)
    pulse = np.zeros(STEPS + 2)
    simu.out_field(
        field,
        STEPS * DELTA_T,
        None,
        delta_z=DELTA_T,
        splitting=Splitting.LIE,
        verbose=False,
        callback=callback,
        callback_args=[(profile, pulse, profile, pulse), callback_args],
    )


def add_noise_once(simu, A):
    """Add one step's noise to A and wait for it."""
    DDGPE.add_noise(simu, A, 0.0, 0, NOISE)
    simu._backend.synchronize(A)


def measure(backend, n, batch, repeats):
    """Time a step without noise, a step with it and add_noise alone.

    Args:
        backend (str):
            Backend name; the run is refused if the solver falls back to another.
        n (int): Points along x and along y.
        batch (int): Fields propagated together; 1 is an unbatched field.
        repeats (int): Timed runs of each, the best taken.

    Returns:
        dict of str to float: Milliseconds of ``"step"``, ``"noisy step"`` and
            ``"add_noise"``.
    """
    simu = DDGPE(**PARAMS, NX=n, NY=n, backend=backend)
    if simu._backend.name != backend:
        raise RuntimeError(f"asked {backend}, got {simu._backend.name}")
    simu.seed(SEED)
    grids = (COMPONENTS, n, n)
    shape = grids if batch == 1 else (batch, *grids)
    step = partial(propagate, simu, shape, no_noise, ())
    noisy = partial(propagate, simu, shape, DDGPE.add_noise, (NOISE,))
    times = {
        "step": best_seconds(step, repeats) / STEPS,
        "noisy step": best_seconds(noisy, repeats) / STEPS,
    }
    A = simu._backend.from_numpy(np.zeros(shape, np.complex64))
    simu._current_delta_z = DELTA_T  # what a step sets before its callbacks
    times["add_noise"] = best_seconds(partial(add_noise_once, simu, A), repeats)
    return {name: seconds * MS_PER_S for name, seconds in times.items()}


def main(argv=None):
    """Print the three times and the noise's share of a noisy step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="CPU")
    parser.add_argument("--n", type=int, default=1024, help="points along x and y")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args(argv)

    ms = measure(args.backend, args.n, args.batch, args.repeats)
    share = ms["add_noise"] / (ms["step"] + ms["add_noise"])
    print(
        f"{args.backend} N={args.n} B={args.batch}: "
        f"step_no_noise={ms['step']:.2f}ms step_with_noise={ms['noisy step']:.2f}ms "
        f"add_noise={ms['add_noise']:.2f}ms share={share:.0%}"
    )


if __name__ == "__main__":
    main()
