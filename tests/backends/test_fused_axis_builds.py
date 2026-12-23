"""Which build of a fused pass a launch takes, without a device."""

from typing import Any

import numpy as np
import pytest
from NLSE.kernels import fused_axis as fa

N = fa.LENGTHS[0]  # points of a line
LINES = 8  # lines of the grid
SLOTS = 8  # points a thread holds
HALF = N // 2 + 1  # columns of a real field's transform
SUBSTEP_SIZES = np.zeros(6, np.float32)  # a line run's, not read here


class RecordingPasses(fa.FusedAxisPasses):
    """Passes that keep the builds' defines and the launches' arguments."""

    def __init__(self) -> None:
        super().__init__(fa.PassShape(N, SLOTS), np.zeros(N, np.complex64))
        self.builds: list = []
        self.launches: list = []

    def _build(self, name: str, defines: dict) -> Any:
        self.builds.append(defines)
        return defines

    def _launch(self, name: str, kernel: Any, groups: tuple, args: tuple) -> None:
        self.launches.append((kernel, args))


def kerr(V: Any) -> fa.KerrMedium:
    """Return a Kerr medium of one member."""
    return fa.KerrMedium(V, np.zeros((1, fa.KERR_CONSTANTS), np.float32))


def pair(V: Any) -> fa.PairMedium:
    """Return a pair's medium, V for both components."""
    return fa.PairMedium(V, V, np.zeros((1, fa.PAIR_CONSTANTS), np.float32))


def field(*shape: int) -> np.ndarray:
    """Return a complex64 field of zeros."""
    return np.zeros(shape, np.complex64)


def line_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch line_pass."""
    A = field(LINES, N)
    passes.line_pass(A, A, None, kerr(V), pre_dz=1.0)


def line_steps(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch line_steps on a pair."""
    A = field(fa.COMPONENTS, N)
    run = fa.LineRun(field(fa.COMPONENTS * N), 1, SUBSTEP_SIZES)
    passes.line_steps(A, A, run, pair(V), 1)


def axis_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch axis_pass."""
    A = field(LINES, N)
    passes.axis_pass(A, A, kerr(V), column=False, before=field(N))


def nonlocal_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch nonlocal_pass."""
    A = field(LINES, N)
    smoothing = fa.Smoothing(field(LINES * N), HALF, None, None)
    passes.nonlocal_pass(A, A, kerr(V), smoothing, column=False, dz=1.0)


def pair_nonlocal_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch pair_nonlocal_pass."""
    A = field(fa.COMPONENTS, LINES, N)
    smoothing = fa.Smoothing(field(LINES * N), N, None, None, pair=True)
    passes.pair_nonlocal_pass(A, A, pair(V), smoothing, column=False, dz=1.0)


def rk4_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch rk4_pass."""
    fields = fa.Rk4Fields(*(field(LINES, N) for _ in fa.Rk4Fields._fields))
    passes.rk4_pass(fields, kerr(V), field(N), column=False, stage=1, dz=1.0)


def polariton_pass(passes: fa.FusedAxisPasses, V: Any) -> None:
    """Launch polariton_pass."""
    A = field(fa.COMPONENTS, LINES, N)
    step = fa.PolaritonStep(field(1), field(fa.COMPONENTS, LINES, N))
    join = fa.PairJoin(1.0, None, 0.0)
    passes.polariton_pass(A, A, field(LINES, N), step, pair(V), join, fa.Kick())


MEDIUM_PASSES = [
    line_pass,
    line_steps,
    axis_pass,
    nonlocal_pass,
    pair_nonlocal_pass,
    rk4_pass,
    polariton_pass,
]


@pytest.mark.parametrize("launch", MEDIUM_PASSES)
@pytest.mark.parametrize("given", [True, False], ids=["V", "none"])
def test_the_build_reads_a_potential_where_one_is_passed(launch, given):
    """Catches a potential silently dropped by a build without one."""
    passes = RecordingPasses()
    V = np.zeros(LINES * N, np.float32) if given else None
    launch(passes, V)
    [(kernel, args)] = passes.launches
    assert kernel["HAS_V_"] == any(V is not None and a is V for a in args) == given


@pytest.mark.parametrize("launch", MEDIUM_PASSES)
def test_a_potential_and_none_take_two_builds(launch):
    """Catches a build cached without its potential and reused."""
    passes = RecordingPasses()
    V = np.zeros(LINES * N, np.float32)
    for potential in (V, None, V):
        launch(passes, potential)
    assert [built["HAS_V_"] for built in passes.builds] == [1, 0]


# (loss, saturation) of a medium's terms
TERMS = [fa.MediumTerms(a, b) for a in (True, False) for b in (True, False)]


@pytest.mark.parametrize("launch", MEDIUM_PASSES)
@pytest.mark.parametrize("terms", TERMS, ids=str)
def test_the_build_follows_the_medium_s_terms(launch, terms, monkeypatch):
    """Catches a pass that leaves the terms out of its build, or swaps them."""
    for medium in (fa.KerrMedium, fa.PairMedium):
        defaults = medium._field_defaults | {"terms": terms}
        monkeypatch.setattr(medium.__new__, "__defaults__", tuple(defaults.values()))
    passes = RecordingPasses()
    launch(passes, None)
    [(kernel, _)] = passes.launches
    built = (kernel["HAS_LOSS_"], kernel["HAS_SAT_"])
    assert built == (terms.loss, terms.saturation)


def test_a_medium_of_unsaid_terms_is_built_with_both():
    """A tuner's medium, and a map's, keep the terms read at run time."""
    media = (kerr(None), pair(None), fa.GridKerrMedium(None, None, None, None))
    for medium in media:
        defines = fa.medium_defines(medium)
        assert (defines["HAS_LOSS_"], defines["HAS_SAT_"]) == (1, 1)


@pytest.mark.parametrize(
    ("alpha", "Isat", "expected"),
    [
        ([0.0, 0.0], [np.inf, np.inf], (False, False)),
        ([0.0, 1.0, 0.0], [np.inf] * 3, (True, False)),
        ([0.0] * 3, [np.inf, 1.0, np.inf], (False, True)),
        ([np.nan], [np.inf], (True, False)),
        ([0.0], [np.nan], (False, True)),
    ],
    ids=["none", "one lossy", "one saturated", "NaN alpha", "NaN Isat"],
)
def test_a_term_is_left_out_where_no_member_has_it(alpha, Isat, expected):
    """Catches a term left out of a build one member needs it in."""
    assert fa.medium_terms(np.array(alpha), np.array(Isat)) == expected
