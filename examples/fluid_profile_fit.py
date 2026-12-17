"""
Fitting a fluid of light's exit profile
=======================================

The data are the exit intensity of the fluid beam alone in the experiment of
Baker-Rasooli et al., `Swimming against a superfluid flow
<https://arxiv.org/abs/2512.09028>`_: a 20 cm cell of 87Rb at about 150 C.
They are a radial profile of two runs; the data file's header says how it was
reduced.

The model is alkalichi's one-beam vapour with transport, solved once per slab
by ``NonlocalChi`` on the nodes of ``NLSE_radial``. The fit is Nelder-Mead on
the beam's power, its waist and the cell's temperature, inside the bounds the
laser and the beam's measurement allow, with one free amplitude since the
camera's units are arbitrary. A fit is about a hundred solves of a second
each.

The detuning is not fitted. The fit runs at two detunings, and the last table
shows they fit alike with different parameters: this profile does not tell
these two detunings apart.

alkalichi is installed by ``uv sync --group alkalichi``. The fits are kept in
``examples/output`` and redone when an input changes.
"""

import importlib.metadata
import time

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _output import OUTPUT_DIR, cache_path, cached_run, files_digest
from alkalichi.ballistic import radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from NLSE import NLSE_radial, NonlocalChi
from scipy.optimize import minimize

matplotlib.style.use("NLSE.lkb")

L_CELL = 0.2  # m of vapour: a 20 cm cell (the paper)
# Hz from F = 2 to F' = 3 of the 87Rb D2 line: two values that fit alike; the
# detuning is not fitted.
DETUNINGS = (-3.6423e9, -4.0e9)
# W, mm, C. 5 W is the laser's maximum; 1.27 to 1.7 mm is what the beam's
# measurement allows; 130 to 160 C brackets the cell's 150 C.
BOUNDS = ((1.0, 5.0), (1.27, 1.7), (130.0, 160.0))
START = (4.0, 1.5, 147.0)  # W, mm, C: inside the bounds
# nodes of the radius; the check on FINE below prints what finer numerics move
NODES = 1024
REACH = 16e-3  # m, the disc's radius: past the cell's 12.7 mm wall
WINDOW = 2 * REACH  # m, the disc's diameter
SLAB = 2e-3  # m: chi is solved again every slab
SUBSTEP = 100e-6  # m, the split step
FINE = (2048, 0.5e-3, 50e-6)  # nodes, slab in m, substep in m of the check
# W/m^2, the pumping table's top: 2 P / (pi w^2) = 2.0e6 at 5 W, 1.27 mm
TABLE_TOP = 3e6
# m^2: sigma_vc the lab profiles were fitted with, alkalichi's default before
# its ebd268a (which took 1.0e-18, Rb self-diffusion)
VELOCITY_CHANGING_CROSS_SECTION = 2.5e-17
MAX_SOLVES = 150  # Nelder-Mead's budget
XATOL = 1e-3  # Nelder-Mead's stop, in the parameters' units
FATOL = 1e-5  # Nelder-Mead's stop, in rms
REFINED_TOL = 6e-3  # max change on FINE: twice the 3.1e-3 the page prints
MM = 1e3  # mm per m
GHZ = 1e9  # Hz per GHz
KELVIN = 273.15  # K at 0 C
FIGSIZE = (8, 7)  # inches: profile above, residual below
HISTORY_FIGSIZE = (7, 4)  # inches
BAND_ALPHA = 0.3  # opacity of the runs' spread band
# sphinx-gallery defines no __file__: the page names its own source.
SOURCE = OUTPUT_DIR.parent / "fluid_profile_fit.py"
DATA = SOURCE.parent / "data" / "fluid_exit_profiles.csv"
# alkalichi's commit as uv installed it: a repin redoes the runs.
ALKALICHI_BUILD = (
    importlib.metadata.distribution("alkalichi").read_text("direct_url.json") or ""
).encode()


def measured():
    """Read the two runs' profiles.

    Returns:
        tuple: The radii in m, and the two runs' profiles, shape (2, n).
    """
    r, *runs = np.loadtxt(DATA, delimiter=",").T
    return r, np.array(runs)


def exit_profile(power, waist_mm, temperature_c, detuning, numerics):
    """Propagate the beam through the cell and return its exit intensity.

    Args:
        power (float): The beam's power in W.
        waist_mm (float): The Gaussian's 1/e^2 radius in mm.
        temperature_c (float): The vapour's temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.
        numerics (tuple): Nodes, slab length in m and substep in m.

    Returns:
        tuple: The nodes' radii in m and the exit intensity there.
    """
    nodes, slab, substep = numerics
    table = build_pumping_table(
        temperature_c + KELVIN, detuning, intensity_max=TABLE_TOP
    )
    simu = NLSE_radial(
        alpha=0,
        power=power,
        window=WINDOW,
        n2=0,
        V=None,
        L=L_CELL,
        NX=nodes,
        wvl=table.wavelength,
    )
    field = np.exp(-np.square(simu.X) / np.square(waist_mm / MM)).astype(np.complex64)
    medium = nonlocal_medium(
        radial_grid(nodes, REACH),
        table,
        default_transport(
            table,
            CELL_RADIUS,
            velocity_changing_cross_section=VELOCITY_CHANGING_CROSS_SECTION,
        ),
    )
    out = NonlocalChi(medium, slab_length=slab).out_field(
        simu, field, L_CELL, delta_z=substep
    )
    return np.asarray(simu.X, dtype=float), np.square(np.abs(np.asarray(out)))


def scaled(model, data):
    """Return the model times the amplitude that fits it best to the data.

    Args:
        model (numpy.ndarray): The profile in arbitrary units.
        data (numpy.ndarray): The measured profile.

    Returns:
        numpy.ndarray: ``model`` times ``(data @ model) / (model @ model)``.
    """
    return model * (data @ model) / (model @ model)


def misfit(parameters, detuning, r, data, history):
    """Return the rms between the data and the scaled model, and keep it.

    Args:
        parameters (numpy.ndarray): Power in W, waist in mm, temperature in C.
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.
        r (numpy.ndarray): The data's radii in m.
        data (numpy.ndarray): The measured profile.
        history (list): The rms of every solve so far; this one is appended.

    Returns:
        float: The rms of ``scaled(model, data) - data``.
    """
    radii, intensity = exit_profile(*parameters, detuning, (NODES, SLAB, SUBSTEP))
    model = np.interp(r, radii, intensity)
    rms = float(np.sqrt(np.mean(np.square(scaled(model, data) - data))))
    history.append(rms)
    return rms


def fit(detuning):
    """Fit power, waist and temperature to the measured profile.

    Args:
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.

    Returns:
        dict: ``parameters`` (power in W, waist in mm, temperature in C),
        ``history`` (the rms of every solve), ``seconds`` (the fit's wall
        time), and the profiles on the data's
        rings, scaled: ``model`` at the fit, ``start`` at ``START``, ``fine``
        at the fit with the ``FINE`` numerics.
    """
    r, runs = measured()
    data = runs.mean(axis=0)
    history = []
    began = time.perf_counter()
    found = minimize(
        misfit,
        START,
        args=(detuning, r, data, history),
        method="Nelder-Mead",
        bounds=BOUNDS,
        options={"maxfev": MAX_SOLVES, "xatol": XATOL, "fatol": FATOL},
    )
    elapsed = time.perf_counter() - began
    cases = {
        "model": (found.x, (NODES, SLAB, SUBSTEP)),
        "start": (START, (NODES, SLAB, SUBSTEP)),
        "fine": (found.x, FINE),
    }
    profiles = {}
    for name, (parameters, numerics) in cases.items():
        radii, intensity = exit_profile(*parameters, detuning, numerics)
        profiles[name] = scaled(np.interp(r, radii, intensity), data)
    return {
        "parameters": found.x,
        "history": np.array(history),
        "seconds": np.array(elapsed),
        **profiles,
    }


def fit_cache_path(detuning):
    """Return where the fit at this detuning is kept.

    Args:
        detuning (float): Hz from F = 2 to F' = 3 of the D2 line.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    inputs = (
        detuning,
        L_CELL,
        *np.ravel(BOUNDS),
        *START,
        NODES,
        REACH,
        SLAB,
        SUBSTEP,
        *FINE,
        TABLE_TOP,
        VELOCITY_CHANGING_CROSS_SECTION,
        MAX_SOLVES,
        XATOL,
        FATOL,
        KELVIN,
    )
    return cache_path(
        "fluid_profile_fit", inputs, ALKALICHI_BUILD + files_digest([SOURCE, DATA])
    )


# %%
# The two fits, each kept once made.
fits = [cached_run(fit_cache_path(d), fit, d) for d in DETUNINGS]
r, runs = measured()
data = runs.mean(axis=0)
spread = float(np.sqrt(np.mean(np.square(runs[0] - runs[1]))))
assert 2 * BOUNDS[0][1] / (np.pi * np.square(BOUNDS[1][0] / MM)) < TABLE_TOP, (
    "the bounds' top intensity is past the pumping table"
)

# %%
# The profiles above, what the fits leave of the runs' mean below: inside the
# band, the fits do no worse than the runs differ from each other.
fig, axs = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE)
for detuning, found in zip(DETUNINGS, fits):
    axs[0].plot(r * MM, found["model"], label=f"fit at {detuning / GHZ:.4g} GHz")
    axs[1].plot(r * MM, found["model"] - data)
axs[0].plot(r * MM, fits[0]["start"], "--", label="start")
# the runs last and underneath: a gray line takes a place in the cycle too
axs[0].plot(r * MM, runs.T, color="gray", zorder=1, label=["the two runs", "_"])
axs[1].axhspan(-spread, spread, color="gray", alpha=BAND_ALPHA, label="between runs")
axs[1].set_xlabel("r (mm)")
axs[0].set_ylabel("intensity (top ring = 1)")
axs[1].set_ylabel("fit - data")
axs[0].legend()
axs[1].legend()

# %%
# The rms of every solve: Nelder-Mead goes under the runs' own spread.
fig, ax = plt.subplots(figsize=HISTORY_FIGSIZE)
for detuning, found in zip(DETUNINGS, fits):
    ax.plot(found["history"], label=f"{detuning / GHZ:.4g} GHz")
ax.axhline(spread, color="gray", label="between the two runs")
ax.set_yscale("log")
ax.set_xlabel("solve")
ax.set_ylabel("rms")
ax.legend()

# %%
# The fits side by side: alike in rms, apart in parameters.
print(
    "detuning (GHz)  power (W)  waist (mm)  temperature (C)       rms  solves  s / solve"
)
for detuning, found in zip(DETUNINGS, fits):
    power, waist, temperature = found["parameters"]
    print(
        f"{detuning / GHZ:14.4f}  {power:9.3f}  {waist:10.3f}  {temperature:15.2f}"
        f"  {found['history'].min():8.4f}  {len(found['history']):6d}"
        f"  {float(found['seconds']) / len(found['history']):9.2f}"
    )
print(f"rms between the two runs: {spread:.4f}")

for found in fits:
    rms = np.sqrt(np.mean(np.square(found["model"] - data)))
    assert rms < spread, f"rms {rms:.4f} is not under the runs' spread {spread:.4f}"
    for value, (low, high) in zip(found["parameters"], BOUNDS):
        assert low < value < high, f"{value} is not inside ({low}, {high})"
    refined = np.abs(found["fine"] - found["model"]).max()
    print(f"largest change on the finer numerics: {refined:.2e}")
    assert refined < REFINED_TOL, f"the fine solve moves the profile by {refined:.2e}"

plt.show()
