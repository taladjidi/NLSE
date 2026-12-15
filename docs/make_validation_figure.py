"""Draw the figure on physical_validation.md, from the same closed forms.

Run from anywhere:

    uv run python docs/make_validation_figure.py [--output PATH]

It writes docs/img/validation.png unless --output names another file.

The curves are the analytic solutions and the markers are what the solver
returns; the point of the figure is that they lie on top of each other, so
nothing here fits anything. The tolerances the test suite asserts are tighter
than a plot can show -- see tests/physics/test_closed_forms.py -- which is why
the residuals go in the panel titles.
"""

import argparse
import pathlib

import matplotlib
from NLSE import Splitting

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from NLSE import NLSE, NLSE_1d

OUT = pathlib.Path(__file__).resolve().parent / "img" / "validation.png"

WINDOW = 4e-3
WAIST = 200e-6
N = 256
# Saturation intensity (W/m^2) so large that the medium never saturates.
ISAT = 1e30
# Beer's law: the intensity absorption coefficient (m^-1) and the grid it runs on.
ALPHA = 20.0
BEER_N = 64
# The soliton's 1D grid, in points.
SOLITON_NX = 2048

# The soliton runs SOLITON_LENGTHS of k x0^2, x0 its sech width (the test runs
# one), in steps of k x0^2 / SOLITON_STEPS: 5.9e-6 m, under the split-step
# limit of 6.2e-6 m that this field sets, so the step written is the one taken.
SOLITON_LENGTHS = 10
SOLITON_STEPS = 1000


def linear_solver(**kwargs):
    """Return a lossless, linear 2D solver unless told otherwise."""
    base = {
        "alpha": 0,
        "power": 1,
        "window": WINDOW,
        "n2": 0,
        "V": None,
        "L": 1.0,
        "NX": N,
        "NY": N,
        "Isat": ISAT,
        "backend": "CPU",
    }
    return NLSE(**{**base, **kwargs})


def diffraction():
    """Return the beam radius beside w0 sqrt(1 + (z/zR)^2)."""
    simu = linear_solver()
    field = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
    rayleigh = simu.k * WAIST**2 / 2
    ratios = np.linspace(0, 2.5, 11)
    measured = []
    for ratio in ratios:
        out = np.asarray(
            simu.out_field(
                field.copy(),
                max(ratio, 1e-9) * rayleigh,
                verbose=False,
                plot=False,
                normalize=False,
            )
        )
        intensity = np.abs(out) ** 2
        measured.append(
            np.sqrt(
                2 * np.sum(intensity * (simu.XX**2 + simu.YY**2)) / np.sum(intensity)
            )
        )
    exact = WAIST * np.sqrt(1 + ratios**2)
    return ratios, np.array(measured) * 1e6, exact * 1e6


def beer():
    """Return transmitted intensity beside exp(-alpha z)."""
    distances = np.linspace(0, 0.1, 11)
    simu = linear_solver(alpha=ALPHA, NX=BEER_N, NY=BEER_N)
    field = np.ones((BEER_N, BEER_N), dtype=np.complex64)
    measured = [
        float(
            np.abs(
                np.asarray(
                    simu.out_field(
                        field.copy(),
                        max(z, 1e-9),
                        delta_z=1e-4,
                        verbose=False,
                        plot=False,
                        normalize=False,
                    )
                )[BEER_N // 2, BEER_N // 2]
            )
            ** 2
        )
        for z in distances
    ]
    return distances, np.array(measured), np.exp(-ALPHA * distances)


def soliton_solver(n2):
    """Return the lossless 1D solver of the soliton run.

    Args:
        n2 (float): The nonlinear index, m^2/W.

    Returns:
        NLSE_1d: The solver.
    """
    return NLSE_1d(
        alpha=0,
        power=1,
        window=WINDOW,
        n2=n2,
        V=None,
        L=1.0,
        NX=SOLITON_NX,
        Isat=ISAT,
        backend="CPU",
    )


def soliton():
    """Return a sech profile that diffraction and self-focusing hold in place."""
    simu = soliton_solver(+1e-9)
    amplitude = 4000.0
    width = 1 / (amplitude * np.sqrt(simu.k * simu._constant("_g")))
    field = (amplitude / np.cosh(simu.X / width)).astype(np.complex128)
    out = np.asarray(
        simu.out_field(
            field.copy(),
            SOLITON_LENGTHS * simu.k * width**2,
            delta_z=simu.k * width**2 / SOLITON_STEPS,
            verbose=False,
            plot=False,
            normalize=False,
            splitting=Splitting.STRANG,
        )
    )
    # The same profile with no nonlinearity, to show what it is being held against.
    linear = soliton_solver(0)
    spread = np.asarray(
        linear.out_field(
            field.copy(),
            SOLITON_LENGTHS * simu.k * width**2,
            delta_z=simu.k * width**2 / SOLITON_STEPS,
            verbose=False,
            plot=False,
            normalize=False,
            splitting=Splitting.STRANG,
        )
    )
    return simu.X * 1e6, np.abs(field), np.abs(out), np.abs(spread), width


def main():
    """Draw the three panels and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=pathlib.Path, default=OUT, help="PNG to write")
    output = parser.parse_args().output
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    ratios, measured, exact = diffraction()
    residual = np.max(np.abs(measured - exact) / exact)
    axes[0].plot(ratios, exact, "-", lw=2, label=r"$w_0\sqrt{1+(z/z_R)^2}$")
    axes[0].plot(ratios, measured, "o", ms=5, mfc="none", label="solver")
    axes[0].set_xlabel(r"$z / z_R$")
    axes[0].set_ylabel(r"beam radius ($\mu$m)")
    axes[0].set_title(f"Gaussian diffraction\nmax error {residual:.1e}")

    distances, transmitted, law = beer()
    residual = np.max(np.abs(transmitted - law))
    axes[1].semilogy(distances * 100, law, "-", lw=2, label=r"$e^{-\alpha z}$")
    axes[1].semilogy(
        distances * 100, transmitted, "o", ms=5, mfc="none", label="solver"
    )
    axes[1].set_xlabel("z (cm)")
    axes[1].set_ylabel(r"$I/I_0$")
    axes[1].set_title(
        f"Beer's law, $\\alpha$ = {ALPHA:g} m$^{{-1}}$\nmax error {residual:.1e}"
    )

    x, start, kept, spread, width = soliton()
    residual = np.max(np.abs(kept - start)) / start.max()
    window = np.abs(x) < 8 * width * 1e6
    axes[2].plot(x[window], start[window], "-", lw=2, label="input sech")
    axes[2].plot(
        x[window],
        kept[window],
        "o",
        ms=4,
        mfc="none",
        label=rf"after ${SOLITON_LENGTHS}\,kx_0^2$",
    )
    axes[2].plot(x[window], spread[window], "--", lw=1, label="same, without $n_2$")
    axes[2].set_xlabel(r"x ($\mu$m)")
    axes[2].set_ylabel(r"$|A|$")
    axes[2].set_title(f"Bright soliton\nshape change {residual:.1e}")

    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
