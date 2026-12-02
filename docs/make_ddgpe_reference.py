"""Record the LKB ddGPE package's Example 2 as the migration page's reference.

Run on a CUDA machine, against a clone of their package at PINNED_COMMIT (it is
never installed here and never a docs dependency):

    python docs/make_ddgpe_reference.py --ddgpe-root PATH [--out PATH]

It runs their Example 2 on a 64 x 64 grid at cst = 4 and at cst = 8 (half the
time step), keeps FRAMES states of the first run, and writes them with the pump,
the absorbing border and the parameters to
docs/how-to/data/ddgpe_1b880df_example2.npz. The difference between the two
runs, by the metric of docs/how-to/migrate_from_ddgpe.ipynb, is their own
sensitivity to the time step.
"""

import argparse
import importlib
import pathlib
import subprocess
import sys

import numpy as np

OUT = (
    pathlib.Path(__file__).resolve().parent
    / "how-to"
    / "data"
    / "ddgpe_1b880df_example2.npz"
)
# https://github.com/Quantum-Optics-LKB/ddGPE at the commit the page describes.
PINNED_COMMIT = "1b880dfa17ce7fc0dfc71bd5aba5be6bc5beb840"
# Example 2, examples/simu_examples.py#L118-L178 at PINNED_COMMIT, but for the
# grid: 64 points per side instead of 256, over the same 256 um.
POINTS = 64
LENGTH = 256  # um
EDGE = LENGTH / 2  # um: their axes run from -EDGE to EDGE
DETUNING = 0.2  # meV, of the pump from the lower polariton at k = 0
F_PUMP = 0.45  # pump amplitude, their units
F_PROBE = 0
T_MAX = 1500  # ps
T_STATIONARY = 950  # ps
T_OBS = 0  # ps
DT_FRAME = 10  # ps, 1 / 0.1
T_NOISE = 1e9  # ps: never
PUMP_RADIUS = 75  # um, tophat
T_UP = 400  # ps, to_turning_point
T_DOWN = 400  # ps, to_turning_point
# Their dt is 1 / (omega_max cst), ddGPE/ddgpe2d.py#L138-L153: 4 is Example 2's,
# 8 halves the step.
CST = 4
CST_HALVED = 8
STEP_RATIO = CST_HALVED // CST  # steps of the halved run per step of the first
STEPS = 30372  # len(simu.time) at CST on this grid, asserted before the runs
FRAMES = 16  # states kept, evenly spaced over the run
FIELDS = ("exciton", "cavity", "reservoir")
# The comparison keeps the points this far inside the pump's edge, in grid steps.
EDGE_MARGIN = 2
SIZE_BUDGET = 1_500_000  # bytes, of the file written
DT_RTOL = 1e-12  # of dt at CST_HALVED against half of dt at CST


def their_modules(root):
    """Import their solver, field functions and constants from a clone.

    Args:
        root (pathlib.Path): The clone, which must be at PINNED_COMMIT.

    Returns:
        tuple: Their ``ddgpe2d``, ``field_creation_functions`` and
        ``physical_constants`` modules.
    """
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != PINNED_COMMIT:
        raise SystemExit(f"{root} is at {commit}, not at {PINNED_COMMIT}")
    else:
        sys.path[:0] = [str(root), str(root / "examples")]
    names = ("ddGPE.ddgpe2d", "ddGPE.field_creation_functions", "physical_constants")
    return tuple(importlib.import_module(name) for name in names)


def example_2(modules, cst):
    """Build their Example 2 on the reduced grid, with its pump profiles.

    Args:
        modules (tuple): What ``their_modules`` returns.
        cst (float): Their time step is 1 / (omega_max cst).

    Returns:
        ddgpe2d.ggpe: The simulation, ready for ``evolution``.
    """
    ddgpe2d, fc, cte = modules
    simu = ddgpe2d.ggpe(
        cte.omega_exc,
        cte.omega_cav,
        cte.gamma_exc,
        cte.gamma_cav,
        cte.gamma_res,
        True,
        cte.g0,
        cte.rabi,
        cte.k_z,
        DETUNING / cte.h_bar,
        F_PUMP,
        F_PROBE,
        cst,
        T_MAX,
        T_STATIONARY,
        T_OBS,
        DT_FRAME,
        T_NOISE,
        LENGTH,
        LENGTH,
        POINTS,
        POINTS,
    )
    fc.tophat(simu.F_pump_r, simu.R, radius=PUMP_RADIUS)
    fc.to_turning_point(simu.F_pump_t, simu.time, T_UP, T_DOWN)
    return simu


def record(simu, phi, k, t, store):
    """Keep the state after step k when k is a frame step.

    The signature is their callback's, ddGPE/ddgpe2d.py#L542-L548.

    Args:
        simu (ddgpe2d.ggpe): Their simulation, which holds the reservoir.
        phi (cp.ndarray): The exciton and the cavity fields.
        k (int): The step just taken.
        t (float): Their time of that step, unused.
        store (dict): The "steps" to keep, and the lists of states kept under
            "exciton", "cavity" and "reservoir".
    """
    if k in store["steps"]:
        store["exciton"].append(phi[0].get())
        store["cavity"].append(phi[1].get())
        store["reservoir"].append(simu.den_reservoir.real.get())


def frames_of(simu, frame_steps):
    """Run their simulation and return the states after the frame steps.

    Args:
        simu (ddgpe2d.ggpe): What ``example_2`` returns.
        frame_steps (np.ndarray): The steps to keep, increasing.

    Returns:
        dict: "exciton" and "cavity" (complex64) and "reservoir" (float32),
        each of shape (len(frame_steps), POINTS, POINTS).
    """
    store = {"steps": frozenset(frame_steps.tolist())}
    store |= {name: [] for name in FIELDS}
    simu.evolution(save=False, callback=record, callback_args=(store,))
    return {name: np.stack(store[name]) for name in FIELDS}


def relative_difference(ours, theirs, t):
    """Return the largest difference of two runs' frames, relative to the second.

    The page's metric: over the frames at t >= T_STATIONARY and the three
    fields, max|ours - theirs| / max|theirs| inside the pump, EDGE_MARGIN grid
    steps away from its edge.

    Args:
        ours (dict): "exciton", "cavity" and "reservoir" frames.
        theirs (dict): The same fields of the reference run.
        t (np.ndarray): The frames' times in ps.

    Returns:
        float: The largest relative difference.
    """
    axis, step = np.linspace(-EDGE, EDGE, POINTS, retstep=True)
    inside = np.hypot(*np.meshgrid(axis, axis)) < PUMP_RADIUS - EDGE_MARGIN * step
    return max(
        np.abs(ours[name][frame] - theirs[name][frame])[inside].max()
        / np.abs(theirs[name][frame])[inside].max()
        for name in FIELDS
        for frame in np.flatnonzero(t >= T_STATIONARY)
    )


def parameters_of(dt, cte):
    """Return the scalars the page needs to build the same run.

    Args:
        dt (float): Their time step at CST, in ps.
        cte (module): Their ``physical_constants``.

    Returns:
        dict: Rates and energies in 1/ps, lengths in um, times in ps.
    """
    return {
        "commit": PINNED_COMMIT,
        "dt": dt,
        "omega_exc": cte.omega_exc,
        "omega_cav": cte.omega_cav,
        "gamma_exc": cte.gamma_exc,
        "gamma_cav": cte.gamma_cav,
        "gamma_res": cte.gamma_res,
        "g0": cte.g0,
        "rabi": cte.rabi,
        "k_z": cte.k_z,
        "detuning": DETUNING / cte.h_bar,
        "length": LENGTH,
        "t_stationary": T_STATIONARY,
        "pump_radius": PUMP_RADIUS,
        "t_up": T_UP,
        "t_down": T_DOWN,
    }


def main():
    """Run Example 2 at both time steps and write the reference file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ddgpe-root", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=OUT, help="npz to write")
    args = parser.parse_args()
    modules = their_modules(args.ddgpe_root.resolve())
    simu, halved = example_2(modules, CST), example_2(modules, CST_HALVED)
    if len(simu.time) != STEPS:
        raise SystemExit(f"{len(simu.time)} steps at cst = {CST}, not {STEPS}")
    elif not np.isclose(halved.dt * STEP_RATIO, simu.dt, rtol=DT_RTOL, atol=0):
        raise SystemExit(f"dt {halved.dt} at cst = {CST_HALVED}, against {simu.dt}")
    else:
        frame_steps = np.round(np.linspace(0, STEPS - 1, FRAMES)).astype(int)
    # The state after step k is at (k + 1) dt; the halved run is there after
    # its step STEP_RATIO (k + 1) - 1.
    t = (frame_steps + 1) * simu.dt
    frames = frames_of(simu, frame_steps)
    halved_frames = frames_of(halved, STEP_RATIO * (frame_steps + 1) - 1)
    self_difference = relative_difference(halved_frames, frames, t)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        t=t,
        pump_r=(simu.F_pump * simu.F_pump_r).get(),
        v_gamma=simu.v_gamma.get(),
        self_difference=self_difference,
        **frames,
        **parameters_of(simu.dt, modules[-1]),
    )
    size = args.out.stat().st_size
    print(f"cst {CST} against {CST_HALVED}: {self_difference:.3%}")
    print(f"{args.out}: {size} bytes")
    if size > SIZE_BUDGET:
        raise SystemExit(f"{size} bytes, over the {SIZE_BUDGET} budget")


if __name__ == "__main__":
    main()
