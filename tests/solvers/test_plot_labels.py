"""Each solver plots its own quantity, in its own units."""

import re

import matplotlib
import numpy as np
import pytest
from helpers import ARGUMENTS, field_shape

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from NLSE import CNLSE, DDGPE, GPE, NLSE, NLSE_3d
from scipy.constants import atomic_mass, c, epsilon_0

N = 32
H_BAR = 0.654
# |E|^2 in V^2/m^2 to an intensity in W/cm^2: c eps0 / 2, times 1e-4 m^2/cm^2.
W_PER_CM2 = c * epsilon_0 / 2 * 1e-4
# The drawn panel is float32: |E|^2 = 1 exactly, times the scale.
PANEL_RTOL = 1e-6


def nlse():
    """Return a small NLSE."""
    return NLSE(
        alpha=0,
        power=1.05,
        window=8.92e-3,
        n2=-1.6e-9,
        V=None,
        L=1e-2,
        NX=N,
        NY=N,
        Isat=1e5,
        backend="CPU",
    )


def gpe():
    """Return a small GPE."""
    return GPE(
        gamma=0.1,
        N=1e5,
        window=100e-6,
        g=1e3,
        V=None,
        m=87 * atomic_mass,
        NX=N,
        NY=N,
        backend="CPU",
    )


def cnlse():
    """Return a small CNLSE."""
    return CNLSE(
        alpha=0,
        power=1.05,
        window=8.92e-3,
        n2=-1.6e-9,
        n12=-1e-10,
        V=None,
        L=1e-2,
        NX=N,
        NY=N,
        Isat=1e5,
        backend="CPU",
    )


def ddgpe():
    """Return a small DDGPE."""
    return DDGPE(
        gamma=0.1,
        power=1.0,
        window=256,
        g=1e-2 / H_BAR,
        g12=0,
        omega=5.07 / H_BAR,
        T=1,
        omega_exc=1484.44 / H_BAR,
        omega_cav=1482.76 / H_BAR,
        detuning=0.17 / H_BAR,
        k_z=27,
        V=None,
        NX=N,
        NY=N,
        backend="CPU",
    )


def nlse_3d():
    """Return a small NLSE_3d."""
    return NLSE_3d(**{**ARGUMENTS[NLSE_3d], "backend": "CPU"})


def draw(simu):
    """Plot a flat field and return (suptitle, all axis titles, all labels)."""
    plt.close("all")
    simu.plot_field(np.ones(field_shape(simu), dtype=np.complex64), 0.5)
    fig = plt.gcf()
    titles = [a.get_title() for a in fig.axes]
    labels = [a.get_ylabel() for a in fig.axes] + [a.get_xlabel() for a in fig.axes]
    return fig._suptitle.get_text(), titles, labels


@pytest.mark.parametrize(
    "build,symbol,unit",
    [
        (nlse, "z", "m"),
        (nlse_3d, "z", "m"),
        (gpe, "t", "s"),
        (cnlse, "z", "m"),
        (ddgpe, "t", "ps"),
    ],
    ids=["NLSE", "NLSE_3d", "GPE", "CNLSE", "DDGPE"],
)
def test_the_axis_is_named_and_given_units(build, symbol, unit):
    """A polariton run is a time evolution; the title has to say so."""
    suptitle, _, _ = draw(build())
    assert f"${symbol}$" in suptitle, f"expected ${symbol}$ in {suptitle!r}"
    # The whole unit after the value: "m" is not the end of "mm", "s" not of "ps".
    assert re.search(rf" {re.escape(unit)}\s*$", suptitle), (
        f"expected {unit!r} in {suptitle!r}"
    )


@pytest.mark.parametrize(
    "build,expected",
    [
        (nlse, "Intensity"),
        (nlse_3d, "Intensity"),
        (gpe, "Density"),
        (cnlse, "Intensity"),
        (ddgpe, "Density"),
    ],
    ids=["NLSE", "NLSE_3d", "GPE", "CNLSE", "DDGPE"],
)
def test_the_density_is_labelled_for_what_it_is(build, expected):
    """An optical intensity and a particle density are not the same quantity."""
    _, _, labels = draw(build())
    assert any(expected in x for x in labels), (
        f"no axis labelled {expected!r}; got {[x for x in labels if x]}"
    )


@pytest.mark.parametrize(
    "build,expected",
    [(cnlse, (r"\psi_1", r"\psi_2")), (ddgpe, (r"\psi_x", r"\psi_c"))],
    ids=["CNLSE", "DDGPE"],
)
def test_coupled_components_are_named(build, expected):
    """DDGPE's two components are an exciton and a cavity, not 1 and 2."""
    _, titles, _ = draw(build())
    joined = " ".join(titles)
    for name in expected:
        assert name in joined, f"{name!r} missing from panel titles {titles}"


def test_the_optical_density_is_converted_and_the_quantum_one_is_not():
    """The optical density is drawn in W/cm^2, the quantum one as it stands."""
    assert nlse()._plot_density_scale == pytest.approx(c * epsilon_0 / 2 * 1e-4)
    assert gpe()._plot_density_scale == 1.0
    assert cnlse()._plot_density_scale == pytest.approx(c * epsilon_0 / 2 * 1e-4)
    assert ddgpe()._plot_density_scale == 1.0


def test_the_optical_intensity_panel_is_drawn_in_w_per_cm2():
    """The panel's values carry the scale, not only the declaration above."""
    draw(nlse())
    panel = plt.gcf().axes[0].images[0].get_array()
    np.testing.assert_allclose(panel, W_PER_CM2, rtol=PANEL_RTOL)


def test_the_fourier_panel_is_labelled_as_an_amplitude():
    """The panel draws |FFT(A)|, which is not an intensity."""
    _, _, labels = draw(nlse())
    # Three panels, then their three colorbars.
    assert labels[5] == "Amplitude (a.u.)"


def test_a_figure_is_shown_where_it_can_be(monkeypatch):
    """The guard must skip only the backends that cannot show anything."""
    from NLSE.solvers.nlse import show_if_possible

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))

    monkeypatch.setattr(plt, "get_backend", lambda: "Agg")
    assert show_if_possible() is False
    monkeypatch.setattr(plt, "get_backend", lambda: "pdf")
    assert show_if_possible() is False
    assert not shown, "a non-interactive backend was asked to show a figure"

    for name in ("TkAgg", "QtAgg", "macosx", "module://ipympl.backend_nbagg"):
        monkeypatch.setattr(plt, "get_backend", lambda n=name: n)
        assert show_if_possible() is True, f"{name} should show"
    assert len(shown) == 4


def test_the_plot_width_follows_the_style():
    """A style 89 mm wide gives a three-panel plot 183 mm wide."""
    with matplotlib.rc_context({"figure.figsize": (3.504, 2.4)}):
        draw(nlse())
    assert plt.gcf().get_size_inches()[0] * 25.4 == pytest.approx(183, abs=0.5)
    draw(nlse())
    assert plt.gcf().get_size_inches()[0] == pytest.approx(6.4 * 183 / 89, abs=0.01)


def test_the_fourier_panel_is_not_drawn_in_a_rainbow_map():
    """A rainbow map ranks hues, not values."""
    draw(nlse())
    assert plt.gcf().axes[2].images[0].get_cmap().name != "nipy_spectral"


def test_ddgpe_plots_its_window_in_micrometres():
    """A window in um is drawn in um: the axes end at X's ends and say so."""
    simu = ddgpe()
    _, _, labels = draw(simu)
    extents = [a.images[0].get_extent() for a in plt.gcf().axes if a.images]
    window = [simu.X.min(), simu.X.max(), simu.Y.min(), simu.Y.max()]
    assert len(extents) == 4
    for extent in extents:
        np.testing.assert_allclose(extent, window)
    assert {"x (µm)", "y (µm)"} <= set(labels)
