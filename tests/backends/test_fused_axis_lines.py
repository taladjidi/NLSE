"""Long runs of lines in the fused-axis passes, many steps a launch, on CUPY and OpenCL.

One launch a step's field to the bit, a pair's closed form, and the launch's length.
"""

import functools

import numpy as np
import pytest
from NLSE import NLSE_1d, Splitting
from NLSE.kernels import fused_axis as fa
from NLSE.solvers.chi_medium import ChiTable

from .test_fused_axis_pairs import (
    DZ,
    ISAT,
    KERR,
    MEMBERS,
    N2,
    RABI,
    SWEEP_FACTORS,
    WELL_DEPTH,
    WELL_WAIST,
    N,
    gpu as gpu,
    no_failure as no_failure,
    pair_segment,
    pair_solver,
    phases,
    pytest_generate_tests as pytest_generate_tests,
    relative_l2,
    run,
)

# Whole steps: a first launch, enough whole ones for CUDA to replay from a graph and
# a shorter last.
LONG_RUN = 5 * fa.STEPS_A_LAUNCH + 7
LOOK_EVERY = fa.STEPS_A_LAUNCH + 36  # steps between a callback's looks
MODE = 9  # Fourier mode of the plane waves
ALPHA = 20.0  # 1/m
WINDOW = 8e-3  # m, the line solver's window
POWER = 1.05  # W, its beam's power
LENGTH = 10e-3  # m, its medium's length
WAIST = 2e-3  # m, a line's Gaussian waist at its batch's first member
TILT = 2e3  # rad/m, a line's tilt per unit of its narrowing
CUT_STEP = 0.6  # of DZ, the step a callback changes to
CHI_NODES = np.logspace(0, 9, 451)  # W/m^2, 50 nodes a decade
MEMBER_LINES = SWEEP_FACTORS.reshape(-1, 1)  # over a batch of lines
MEMBER_PAIRS = SWEEP_FACTORS.reshape(-1, 1, 1)  # over a batch of pairs of lines
# LONG_RUN steps of a pair against its closed form, relative L2: 1e-6 of float32's
# round-off a step (4e-7 measured on an RTX 3050); one kick is 6e-3 rad.
LONG_RTOL = 1e-6 * LONG_RUN
# A cut Strang or Yoshida run against the uncut one, relative L2: each cut adds a
# rounding, as a step does.
CUT_RTOL = LONG_RTOL
# g of that pair: a few rad over the run, or the waves' own modulation instability
# grows the round-off by exp(g I z).
LONG_KERR = KERR / 100
LINE_STEPS = fa.FusedAxisPasses.line_steps  # before any test notes its launches


def line_solver(backend, *, well=False, n2=N2, alpha=ALPHA, chi=False):
    """Return NLSE_1d, in a well, or a chi(I) medium of its Kerr index, where asked."""
    simu = NLSE_1d(
        alpha=0.0 if chi else alpha,
        power=POWER,
        window=WINDOW,
        n2=0.0 if chi else n2,
        V=None,
        L=LENGTH,
        NX=N,
        Isat=np.inf if chi else ISAT,
        backend=backend,
    )
    if well:
        depth = -WELL_DEPTH * np.exp(-(simu.X**2) / WELL_WAIST**2)
        simu.V = depth.astype(np.float32)
    if chi:
        loss = 1j * alpha / simu.k
        simu.chi = ChiTable(
            ln_intensity_min=np.log(CHI_NODES[0]),
            ln_step=np.log(CHI_NODES[1] / CHI_NODES[0]),
            chi=(2 * n2 * CHI_NODES + loss) / (1 + CHI_NODES / ISAT),
            chi_zero=np.array(loss),
            wavelength=2 * np.pi / simu.k,
        )
    return simu


# Runs of lines, by case: the solver, what it takes and the field's batch.
LINE_RUNS = {
    "Kerr": (line_solver, {}, ()),
    "a potential": (line_solver, {"well": True}, (MEMBERS,)),
    "a sweep": (line_solver, {"n2": N2 * MEMBER_LINES}, (MEMBERS,)),
    "a medium on the grid": (line_solver, {"n2": N2 * np.linspace(0.5, 1.5, N)}, ()),
    "a chi medium": (line_solver, {"chi": True, "well": True}, (MEMBERS,)),
    "a pair": (pair_solver, {"axes": 1, "alpha": ALPHA}, (2,)),
    "a Rabi pair": (pair_solver, {"axes": 1, "omega": RABI, "wells": True}, (2,)),
    "a sweep of pairs": (
        pair_solver,
        {"axes": 1, "n2": N2 * MEMBER_PAIRS, "omega": RABI * MEMBER_PAIRS},
        (MEMBERS, 2),
    ),
}


def line_run(case, backend):
    """Return a case's solver and its field, a line each of a batch of its own."""
    make_solver, options, batch = LINE_RUNS[case]
    simu = make_solver(backend, **options)
    narrow = 1 + np.arange(np.prod(batch, dtype=int)).reshape(*batch, 1) / 4
    beam = np.exp(-((narrow * simu.X / WAIST) ** 2) + TILT * 1j * (narrow - 1) * simu.X)
    return simu, beam.astype(np.complex64).reshape(*batch, N)


def noted(passes, src, dst, run, medium, steps, *, launched, **ends):
    """Launch as line_steps does, noting the launch's steps."""
    launched.append(steps)
    LINE_STEPS(passes, src, dst, run, medium, steps, **ends)


def note_launches(monkeypatch, **limits):
    """Return the list each launch of lines adds its steps to, under these limits."""
    launched = []
    for name, value in limits.items():
        monkeypatch.setattr(fa, name, value)
    spy = functools.partialmethod(noted, launched=launched)
    monkeypatch.setattr(fa.FusedAxisPasses, "line_steps", spy)
    return launched


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("case", LINE_RUNS)
def test_many_steps_a_launch_give_one_a_launch_s_field(
    case, splitting, gpu, no_failure, monkeypatch
):
    """To the bit, the largest intensity a chi run read too, a cut last step included."""
    outs, peaks, longest = [], [], []
    for most in (fa.STEPS_A_LAUNCH, 1):
        launched = note_launches(monkeypatch, STEPS_A_LAUNCH=most)
        simu, field = line_run(case, gpu.name)
        z = (LONG_RUN + 0.5) * DZ
        out = simu.out_field(field, z, delta_z=DZ, splitting=splitting, verbose=False)
        outs.append(gpu.to_numpy(out))
        peaks.append(simu.chi_max_intensity)
        longest.append(max(launched))
    assert longest[0] > 1 == longest[1]
    assert np.array_equal(*outs)
    assert peaks[0] == peaks[1]


def look(simu, A, z, i, seen):
    """A callback that only notes the step."""
    seen.append(i)


def look_seldom(simu, A, z, i, seen):
    """``look`` at every LOOK_EVERY steps."""
    look(simu, A, z, i, seen)


look_seldom.steps_ahead = lambda simu, z, i, seen: LOOK_EVERY - i % LOOK_EVERY


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("callback", [look, look_seldom])
@pytest.mark.parametrize("case", ["a potential", "a sweep of pairs"])
def test_callbacks_cut_a_run_of_lines_and_keep_its_field(
    case, callback, splitting, gpu, no_failure, monkeypatch
):
    """A run cut at each step, or at more steps than a launch takes, is one run."""
    seen, outs = [], []
    for given in ({}, {"callback": callback, "callback_args": (seen,)}):
        launched = note_launches(monkeypatch)
        simu, field = line_run(case, gpu.name)
        z = LONG_RUN * DZ
        out = simu.out_field(
            field, z, delta_z=DZ, splitting=splitting, verbose=False, **given
        )
        outs.append(gpu.to_numpy(out))
    # a run's first step is always looked at, and its last
    seldom = [0, *range(LOOK_EVERY - 1, LONG_RUN, LOOK_EVERY), LONG_RUN - 1]
    assert seen == (list(range(LONG_RUN)) if callback is look else seldom)
    assert max(launched) == 1 if callback is look else max(launched) > 1
    if splitting is Splitting.LIE:
        assert np.array_equal(*outs)
    else:
        # a cut splits a merged step in two: the same to round-off, not to the bit
        assert relative_l2(outs[1], outs[0]) < CUT_RTOL


def shorten(simu, A, z, i, seen):
    """Note the step, and change to a shorter one at the first look after the start."""
    seen.append(i)
    return CUT_STEP * DZ if i == LOOK_EVERY - 1 else None


shorten.steps_ahead = look_seldom.steps_ahead


@pytest.mark.filterwarnings("ignore:splitting=Splitting.YOSHIDA on a complex64")
@pytest.mark.filterwarnings("ignore:delta_z=.* exceeds split-step accuracy limit")
@pytest.mark.parametrize("splitting", list(Splitting))
@pytest.mark.parametrize("case", ["a potential", "a sweep of pairs"])
def test_a_step_changed_in_a_run_of_lines_goes_on_many_a_launch(
    case, splitting, gpu, no_failure, monkeypatch
):
    """To the bit of one step a launch, with the new step."""
    outs, looks, longest = [], [], []
    for most in (fa.STEPS_A_LAUNCH, 1):
        launched = note_launches(monkeypatch, STEPS_A_LAUNCH=most)
        simu, field = line_run(case, gpu.name)
        seen = []
        out = simu.out_field(
            field,
            LONG_RUN * DZ,
            delta_z=DZ,
            splitting=splitting,
            verbose=False,
            callback=shorten,
            callback_args=(seen,),
        )
        outs.append(gpu.to_numpy(out))
        looks.append(seen)
        longest.append(max(launched))
    assert longest[0] > 1 == longest[1]
    assert np.array_equal(*outs)
    assert looks[0] == looks[1]
    # shorter steps: more of them than LONG_RUN reach the same z
    assert looks[0][-1] >= LONG_RUN


@pytest.mark.parametrize("splitting", [Splitting.LIE, Splitting.STRANG])
def test_a_long_run_of_a_pair_follows_its_closed_form(splitting, gpu, no_failure):
    """A plane wave turns by its propagator and by both intensities, at each step."""
    wave = np.exp(2j * np.pi * MODE * np.arange(N) / N)
    planes = (phases(N), phases(N))
    second = {"g": -LONG_KERR, "g12": LONG_KERR / 2, "g21": LONG_KERR / 4}
    field = np.stack([wave, 2 * wave]).astype(np.complex64)
    segment = pair_segment(
        planes, field, second, g=LONG_KERR, n_steps=LONG_RUN, splitting=splitting
    )
    out = run(gpu, segment)
    I1, I2 = 1.0, 4.0
    turns = (LONG_KERR * I1 + LONG_KERR / 2 * I2, LONG_KERR / 4 * I1 - LONG_KERR * I2)
    kicks = [P[MODE] * np.exp(1j * t * DZ) for P, t in zip(planes, turns, strict=True)]
    expected = np.stack([a * wave * k**LONG_RUN for a, k in zip((1, 2), kicks)])
    assert relative_l2(out, expected) < LONG_RTOL


@pytest.mark.parametrize("subs", [1, 3])
def test_a_launch_takes_whole_steps_and_ends_soon(subs):
    """At most STEPS_A_LAUNCH sub-steps and LAUNCH_POINT_STEPS point steps, one at least."""
    line = fa.LineRun(None, subs, None)
    assert line.steps_a_launch(N) == fa.STEPS_A_LAUNCH // subs
    points = fa.LAUNCH_POINT_STEPS // 8
    assert line.steps_a_launch(points) == 8 // subs
    assert line.steps_a_launch(2 * fa.LAUNCH_POINT_STEPS) == 1
