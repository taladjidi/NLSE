"""Time a batched coupled run against its members run one by one, same backend.

Each round times the batch, then the members one after the other, so drift
hits both sides alike; the time per step is the best round's. A ratio under 1
means the batch is the faster way to run its members.

    python benchmarks/coupled_batch.py --backend CL --n 512 1024

Cases: ``ss`` and ``rk4`` are a CNLSE split step and RK4 step with n2 per
member, ``ss-v`` the split step with a potential per member too; ``dd`` is a
pumped DDGPE with gamma per member, ``dd-pump`` the same with a pump per member,
``dd-nonlocal`` with a non-local medium. complex64 throughout.

``--memory`` (MLX) times nothing: it runs the batch alone and prints the bytes
its Metal contexts hold and MLX's peak over the run.
"""

import argparse
import time
import warnings
from functools import partial

import numpy as np
from NLSE import CNLSE, DDGPE, Method, Splitting

MEMBERS = 4
N2 = -1.6e-9  # m^2/W, the first member's; the rest scale by MEMBER_FACTORS
MEMBER_FACTORS = np.array([1.0, 1.5, 2.0, 2.5])
N12 = -1e-10  # m^2/W
ALPHA = 20.0  # 1/m
POWER = 1.05  # W
WINDOW = 2e-3  # m
LENGTH = 1e-2  # m
ISAT = 1e4  # W/m^2
POTENTIAL = 1e-6  # index change at the beam's peak, the first member's
OMEGA = 50.0  # rad/m, Rabi coupling
DELTA_Z = 1e-5  # m, CNLSE's step
HBAR_MEV_PS = 0.654  # hbar in meV ps: DDGPE's energies are given in meV
DD_GAMMA = 0.07 / HBAR_MEV_PS  # 1/ps, the first member's
DD_WINDOW = 50.0  # um
# DDGPE's step (ps), under its cap at every grid, or a run takes more steps than
# its time is divided by: the solver lowers 1e-3 ps to 1.58e-4 / 6.83e-5 / 3.17e-5
# ps at 1024² / 2048² / 4096² (measured at 8d57727; 2e-5 kept at 4096² at 7e96335 too).
DD_DELTA_T = 2e-5
DD_NL_LENGTH = 1.0  # um, the dd-nonlocal case's smoothing length
GAUSSIAN_WIDTH = 0.2  # the beam's 1/e width squared, in units of the half window
WARMUP_STEPS = 5
MS_PER_S = 1e3
MIB = 2**20


def beam(n):
    """Return a Gaussian on an n x n grid spanning [-1, 1], complex64."""
    x = np.linspace(-1, 1, n)
    return np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / GAUSSIAN_WIDTH).astype(
        np.complex64
    )


def cnlse(backend, n, n2, V=None):
    """Return a CNLSE with this module's parameters and the given n2 and potential."""
    return CNLSE(
        alpha=ALPHA,
        power=POWER,
        window=WINDOW,
        n2=n2,
        n12=N12,
        V=V,
        L=LENGTH,
        NX=n,
        NY=n,
        Isat=ISAT,
        omega=OMEGA,
        backend=backend,
    )


def ddgpe(backend, n, gamma, nl_length=0.0):
    """Return a pumped DDGPE with this module's parameters and the given gamma."""
    return DDGPE(
        nl_length=nl_length,
        window=DD_WINDOW,
        gamma=gamma,
        g=1e-3 / HBAR_MEV_PS,
        omega=5.0 / HBAR_MEV_PS,
        T=1.0,
        omega_exc=1484.0 / HBAR_MEV_PS,
        omega_cav=1482.0 / HBAR_MEV_PS,
        detuning=0.17 / HBAR_MEV_PS,
        k_z=27.0,
        power=1,
        NX=n,
        NY=n,
        backend=backend,
    )


def run_cnlse(simu, field, method, steps):
    """Run steps of DELTA_Z and wait for the result."""
    simu.out_field(
        field,
        steps * DELTA_Z,
        delta_z=DELTA_Z,
        verbose=False,
        plot=False,
        method=method,
        splitting=Splitting.LIE,
    )


def run_ddgpe(simu, field, pump, steps):
    """Run steps of DD_DELTA_T under a constant pump and wait for the result."""
    on = np.ones(steps, np.complex64)
    off = np.zeros(steps, np.complex64)
    simu.out_field(
        field,
        steps * DD_DELTA_T,
        None,
        delta_z=DD_DELTA_T,
        splitting=Splitting.LIE,
        verbose=False,
        callback_args=[(pump, on, pump, off)],
    )


def runs(backend, n, case):
    """Return the batch's run and its members' runs, each taking a step count."""
    pair = np.stack([beam(n)] * 2)
    batch = np.stack([pair] * MEMBERS)
    shape = (MEMBERS, 1, 1, 1)
    if case.startswith("dd"):
        gammas = DD_GAMMA * MEMBER_FACTORS
        nl = DD_NL_LENGTH if case == "dd-nonlocal" else 0.0
        factors = MEMBER_FACTORS if case == "dd-pump" else np.ones(MEMBERS)
        pumps = [beam(n) * float(f) for f in factors]
        pump = np.stack(pumps) if case == "dd-pump" else beam(n)
        simu = ddgpe(backend, n, gammas.reshape(shape), nl)
        whole = partial(run_ddgpe, simu, batch, pump)
        alone = [
            partial(run_ddgpe, ddgpe(backend, n, float(g), nl), pair, p)
            for g, p in zip(gammas, pumps, strict=True)
        ]
        return whole, alone
    method = Method.RK4 if case == "rk4" else Method.SPLIT_STEP
    n2s = N2 * MEMBER_FACTORS
    vs = [None] * MEMBERS
    whole_v = None
    if case == "ss-v":
        vs = [
            (POTENTIAL * f * np.abs(beam(n))).astype(np.float32) for f in MEMBER_FACTORS
        ]
        whole_v = np.stack(vs)[:, None]
    simu = cnlse(backend, n, n2s.reshape(shape), whole_v)
    whole = partial(run_cnlse, simu, batch, method)
    alone = [
        partial(run_cnlse, cnlse(backend, n, float(n2), v), pair, method)
        for n2, v in zip(n2s, vs, strict=True)
    ]
    return whole, alone


def timed(run, steps):
    """Return the seconds a run of steps takes."""
    start = time.perf_counter()
    run(steps)
    return time.perf_counter() - start


def compare(backend, n, case, steps, rounds):
    """Return the batch's and the members' best ms per step, interleaved."""
    whole, alone = runs(backend, n, case)
    for run in (whole, *alone):
        run(WARMUP_STEPS)
    batched, looped = [], []
    for _ in range(rounds):
        batched.append(timed(whole, steps))
        looped.append(sum(timed(run, steps) for run in alone))
    return MS_PER_S * min(batched) / steps, MS_PER_S * min(looped) / steps


def memory(backend, n, case, steps):
    """Return the batch's Metal contexts' bytes after a run of steps, and MLX's peak over it."""
    import mlx.core as mx
    from NLSE.backends import metal_tuning

    metal_tuning.forget_contexts()
    whole, _ = runs(backend, n, case)
    whole(WARMUP_STEPS)
    mx.reset_peak_memory()
    whole(steps)
    held = sum(step.context_bytes() for step in metal_tuning._contexts.values())
    return held, mx.get_peak_memory()


def main():
    """Print one line per grid and case: batch, loop and their ratio, or the bytes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="CPU")
    parser.add_argument("--n", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--cases", nargs="+", default=["ss", "rk4", "dd"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if args.memory:
        print(
            f"# {args.backend}, {MEMBERS} members, complex64, {args.steps} steps, MiB"
        )
        for n in args.n:
            for case in args.cases:
                held, peak = memory(args.backend, n, case, args.steps)
                print(
                    f"{args.backend} {n} {case} contexts {held / MIB:.1f} "
                    f"peak {peak / MIB:.1f}",
                    flush=True,
                )
        return
    print(
        f"# {args.backend}, {MEMBERS} members, complex64, {args.steps} steps, "
        f"best of {args.rounds} interleaved rounds, ms/step"
    )
    for n in args.n:
        for case in args.cases:
            batched, looped = compare(args.backend, n, case, args.steps, args.rounds)
            print(
                f"{args.backend} {n} {case} batched {batched:.3f} "
                f"loop {looped:.3f} ratio {batched / looped:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
