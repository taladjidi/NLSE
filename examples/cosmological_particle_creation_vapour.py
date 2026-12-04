r"""
Analogue cosmological particles in a vapour
===========================================

The experiment of :doc:`cosmological_particle_creation`, after
`Steinhauer et al. <https://arxiv.org/abs/2102.08279>`_, Nat. Commun. **13**,
2890 (2022), run through the vapour instead of a uniform Kerr medium: the
85Rb cell of the paper's Fig. 2 as
`alkalichi <https://github.com/taladjidi/alkalichi>`_ models it. The cell
absorbs most of the beam, and while the 100 ns pulse crosses it the atoms are
optically pumped and reabsorb the light they scatter, so the medium changes
along :math:`z` with the beam and along the pulse with time.

**The pulse.** The paper gives no rise time. This page assumes the power rises
linearly over the first 10 ns, stays flat to 100 ns, then stops at once.

**The medium.** alkalichi's optical Bloch equations, every Zeeman sublevel of
the D2 line, are stepped in time for each Doppler class under the pulse
(``trajectory.advance``, exact over each step of constant field), at a set of
peak intensities: :math:`\chi(I, t)` holds the switch-on transient and the
optical pumping. Radiation trapping adds the light the atoms scatter and
reabsorb: alkalichi's Holstein operator of the cylinder
(``trapping.cylinder_operator``), driven in time by the beam, sets the trapping
rate fed back into the equations. That rate is computed on the axis at the
entrance and taken as proportional to the local intensity elsewhere, a
shortcut: trapped light comes from the whole beam.

**The run.** The pulse is cut into time slices, each a plane wave at its own
intensity through ``ChiTable.from_arrays`` of :math:`\chi(I, t)` read at the
slice's middle. The truncated Wigner approximation of the lossless page gains
one thing: each step's absorption removes a fraction of every mode, and the
vacuum gives back that fraction of half a photon, a noise callback on
``simu._backend.kernels.add_noise`` (a private kernel: NLSE has no public API
for it). The camera integrates over the pulse, so its :math:`S(k)` is the
slices' weighted by the photons each brings to it.

alkalichi is not on PyPI: ``uv sync --group alkalichi`` installs it.
"""

import itertools
import time

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import (
    CELL_RADIUS,
    DETUNING_REFERENCES,
    RB85,
    transition_frequency,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    linear_susceptibility,
    rabi_frequency,
)
from alkalichi.trajectory import advance, readout, thermal_states
from NLSE import NLSE, ChiTable
from scipy.constants import c, epsilon_0, hbar
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.linalg import expm

matplotlib.style.use("NLSE.lkb")

# %%
# The experiment, from the paper. The section names are those of
# `arXiv:2102.08279 <https://arxiv.org/abs/2102.08279>`_: its main text for
# the pulse and the cell, its Supplementary Material for the rest.

TEMPERATURE = 423.15  # K, the cell at 150 °C (main text)
# Hz from the 85Rb cooling transition, F = 3 to F' = 4 ("The determination of dn")
DETUNING = -1.5e9
POWER = 0.1  # W entering the cell ("The determination of dn")
WAIST = 4e-3  # m, 1/e^2 intensity radius (same section)
L_CELL = 10e-3  # m (same section)
PULSE = 100e-9  # s (main text)
RISE = 10e-9  # s of linear rise: an assumption, the paper gives none
WINDOW = (
    6e-3  # m, side of the analysed square ("Spontaneous and superradiant emission")
)
TAUS = np.array([0, 20, 53, 87, 153]) * 1e-12  # s after the exit, five of Fig. 2's
DN_PAPER = -8.6e-6  # its Eq. (S6) at the entrance ("The determination of dn")
T_PAPER = 0.2  # the cell's transmission (same section)
XI = 60e-6  # m, the healing length of the lossless page (Supplementary Material)
# 1/m, the minimum past the first peak of S(k) in Fig. 2(b), by eye, at 87, 153 ps
MINIMA_TAUS = np.array([87, 153]) * 1e-12
MINIMA_BY_EYE = np.array([0.045, 0.033]) * 1e6

# %%
# The vapour and its numerics. The medium's three were cut from a finer build
# (493 Doppler classes, 6 intensities a decade, 2.5 ns steps after the rise):
# against it, :math:`\Delta n` moves by at most 1.1 % at the intensities and
# times the slices read, its slope in :math:`\ln I` by at most 8.4 %. With 121
# classes or 2 intensities a decade, :math:`\Delta n` moves by 6.1 % or 3.0 %.

LINE = "D2"
REFERENCE = "Rb85_co"  # alkalichi's name for the cooling transition
N_VELOCITY = 161  # Doppler classes
NODES_PER_DECADE = 3  # peak intensities a decade
NODE_DECADES = 1  # nodes from I0 / 10 to I0: the beam leaves at 0.2 I0
NODES_ABOVE = 1  # past I0: the vacuum lifts a few pixels above the mean
RAMP_STEPS = 40  # steps over the rise: 10 move dn at 2.5 ns by 66 %
WEAK = 1e-2  # W/m^2, the history read as chi(0): linear, far below I_sat
TABLE_NODES_PER_DECADE = 16  # the pumping table's, read by interpolation
RADIAL_POINTS = 128  # the trapping operator's radial grid
TIME_DECIMALS = 12  # s rounded to the ps, so that equal times compare equal
# s, the slices of the run, and those of the refinement: each cut in two
SLICE_EDGES = np.array([0, 10, 40, 70, 100]) * 1e-9

N_PTS = 512  # grid points per side, as the lossless page
N_SHOTS = 32  # realisations, as the lossless page
SEED = 2022  # any fixed integer
DELTA_Z = 1e-4  # m: 100 steps through the cell
K_MAX = 0.15e6  # 1/m, the largest k compared, the edge of Fig. 2(b)
GRID_RANK = 2  # axes of a realisation
CHI2_SIGMAS = 5  # the band of the pooled z^2, as the lossless page
CLOSED_FORM_TOLERANCE = 1e-6  # of S, the moment equations at Im chi = 0
LEVEL_BAND = (0.03e6, 0.15e6)  # 1/m, where the level of S is read
ODE_RTOL, ODE_ATOL = 1e-9, 1e-11  # the moment equations' tolerances
PER_UM = 1e-6  # 1/m to 1/um
NS = 1e9  # s to ns
PS = 1e12  # s to ps
PER_MILLION = 1e6  # dn in units of 1e-6
FIG_SIZE = (13, 3.6)  # inches, the S(k) row
DN_FIG_SIZE = (6.4, 4)  # inches
LEGEND_FONT_SIZE = 8  # points
REFERENCE_LINE_WIDTH = 0.8  # points

I0 = 2 * POWER / (np.pi * WAIST**2)  # W/m^2, peak intensity at the entrance
CELL_AREA = (WINDOW / N_PTS) ** 2  # m^2
TOP = -1 - NODES_ABOVE  # the node at the entrance intensity


def ramp(t):
    """Return the pulse's power over its peak at times t in s."""
    return np.clip(t / RISE, 0, 1)


def slices(edges):
    """Return the middles and the lengths, in s, of the slices between edges."""
    return (edges[1:] + edges[:-1]) / 2, np.diff(edges)


def halved(edges):
    """Return the edges with every slice cut in two."""
    return np.sort(np.concatenate([edges, slices(edges)[0]]))


def step_edges(record):
    """Return the ends of the constant-field steps: the rise's and the records."""
    times = np.concatenate([np.linspace(0, RISE, RAMP_STEPS + 1), record])
    return np.unique(np.round(times, TIME_DECIMALS))


def vapour_model():
    """Return alkalichi's 85Rb D2 vapour of the paper, every Zeeman sublevel.

    Returns:
        dict: basis, superoperators, rates, core detuning (rad/s), the
        Doppler mesh, its weights normalised to 1, and the steady linear chi.
    """
    basis = build_basis("Rb85", (LINE,), "zeeman")
    laser = (
        transition_frequency(RB85, LINE, 3, 4)
        - DETUNING_REFERENCES[REFERENCE].frequency
        + DETUNING
    )
    # No transit: an atom takes microseconds to cross the 4 mm beam.
    rates = collision_rates(basis, LINE, TEMPERATURE, WAIST)._replace(transit=0.0)
    nodes, weights = doppler_mesh(N_VELOCITY)
    sup = build_superoperators(basis)
    delta = float(core_detuning(basis, laser, REFERENCE))
    mesh = (nodes, weights / weights.sum())
    linear = linear_susceptibility(
        basis=basis, sup=sup, line=LINE, delta=delta, rates=rates, mesh=mesh
    )
    return {
        "basis": basis,
        "sup": sup,
        "rates": rates,
        "laser": laser,
        "delta": delta,
        "mesh": mesh,
        "chi_linear": complex(linear),
    }


def trapping_rate(edges, vapour):
    """Return the trapped light's excitation rate on the axis at the entrance.

    The beam leaves an excited population n_d(r) at the rate a fraction p of
    its absorption gives (p the collisional share, the rest being scattered
    coherently); its fluorescence, reabsorbed through alkalichi's Holstein
    operator M of the cylinder, makes the trapped one n_t(r):

        dn_d/dt = Gamma (r(t) s(r) - n_d),
        dn_t/dt = Gamma (M - 1) n_t + Gamma M n_d,

    solved exactly over each step with the step's middle r(t). The rate is
    Gamma M (n_d + n_t) on the axis.

    Args:
        edges (np.ndarray): Ends of the steps, s.
        vapour (dict): From vapour_model.

    Returns:
        np.ndarray: The rate in 1/s at I0, the mean over each step's ends.
    """
    basis, rates = vapour["basis"], vapour["rates"]
    gamma = float(basis.decay_rate[LINE])
    k0 = 2 * np.pi / float(basis.wavelength[LINE])
    hyperfine = build_basis("Rb85", (LINE,), "hyperfine")
    hyperfine_rates = collision_rates(hyperfine, LINE, TEMPERATURE, WAIST)
    spectrum = trapping.absorption_spectrum(
        hyperfine, build_superoperators(hyperfine), LINE, hyperfine_rates
    )
    radius = np.asarray(radial_grid(RADIAL_POINTS, CELL_RADIUS).r)
    operator = trapping.cylinder_operator(
        radius, CELL_RADIUS, spectrum.absorption, trapping.voigt_emission(spectrum)
    )
    reabsorbed = np.asarray(trapping.reabsorbed(operator, np.eye(radius.size)))
    collisional = float(rates.self_broadening) / (gamma + float(rates.self_broadening))
    absorbed = k0 * vapour["chi_linear"].imag * I0 * np.exp(-2 * radius**2 / WAIST**2)
    source = collisional * absorbed / (float(rates.density) * hbar * k0 * c * gamma)
    size = radius.size
    generator = np.zeros((2 * size + 1, 2 * size + 1))
    generator[:size, :size] = gamma * (reabsorbed - np.eye(size))
    generator[:size, size:-1] = gamma * reabsorbed
    generator[size:-1, size:-1] = -gamma * np.eye(size)
    populations = np.zeros(2 * size + 1)
    populations[-1] = 1.0
    on_axis = [0.0]
    for start, end in itertools.pairwise(edges):
        generator[size:-1, -1] = gamma * source * ramp((start + end) / 2)
        populations = expm(generator * (end - start)) @ populations
        on_axis.append(
            gamma * reabsorbed[0] @ (populations[:size] + populations[size:-1])
        )
    return (np.array(on_axis[1:]) + np.array(on_axis[:-1])) / 2


def chi_history(peak, edges, trapped, vapour):
    """Return chi after each step, for atoms under the pulse of peak intensity peak.

    Args:
        peak (float): The pulse's flat intensity at these atoms, W/m^2.
        edges (np.ndarray): Ends of the steps, s.
        trapped (np.ndarray): Trapping rate at I0 over each step, 1/s.
        vapour (dict): From vapour_model.

    Returns:
        np.ndarray: chi at the end of each step, complex.
    """
    basis, sup, rates = vapour["basis"], vapour["sup"], vapour["rates"]
    velocity, weights = vapour["mesh"]
    doppler = -float(rates.doppler_width) * velocity
    dipole = basis.reduced_dipole[LINE]
    prefactor = complex(chi_prefactor(rates.density, dipole))
    states = thermal_states(sup, velocity.size)
    chi = []
    for (start, end), rate in zip(itertools.pairwise(edges), trapped, strict=True):
        rabi = float(rabi_frequency(peak * ramp((start + end) / 2), dipole))
        # shortcut: the trapping rate is local in I, (I / I0) times its value on
        # the axis at the entrance; upgrade by driving the Holstein operator with
        # the beam's I(r, z) once the medium is solved across the beam.
        step_rates = rates._replace(trapping=rate * peak / I0)
        states = advance(
            states,
            np.full(velocity.size, rabi),
            doppler,
            end - start,
            sup=sup,
            line=LINE,
            detuning=vapour["delta"],
            rates=step_rates,
        )
        chi.append(
            prefactor * np.sum(weights * np.asarray(readout(states, sup, LINE))) / rabi
        )
    return np.array(chi)


def pumping_table_chi(intensities, vapour):
    """Return alkalichi's pumping-table chi: ground frozen, and pumped for PULSE.

    The table keeps the ground populations alone, the excited state and the
    coherences following them, and starts at full power.

    Args:
        intensities (np.ndarray): Where to read the frozen chi, W/m^2, within
            [I0 / 10, I0].
        vapour (dict): From vapour_model.

    Returns:
        tuple: Frozen chi at each intensity, frozen chi at 0, and chi at I0
        after PULSE of pumping.
    """
    table = build_pumping_table(
        TEMPERATURE,
        vapour["laser"],
        basis=vapour["basis"],
        detuning_reference=REFERENCE,
        rates=collision_rates(vapour["basis"], LINE, TEMPERATURE, WAIST),
        local_rate=0.0,
        intensity_min=I0 / 10**NODE_DECADES,
        intensity_max=I0,
        points_per_decade=TABLE_NODES_PER_DECADE,
        n_velocity=N_VELOCITY,
        use_reflection=False,
    )
    if not np.isclose(table.intensities[-1], I0):
        raise ValueError(f"the table's last node is {table.intensities[-1]}, not I0")
    else:
        thermal = table.thermal
        frozen = np.sum(table.readout @ thermal / (table.trace @ thermal), axis=-1)
        pumped = np.stack(
            [expm(generator * PULSE) @ thermal for generator in table.generator[-1]]
        )
        at_i0 = np.sum(
            np.sum(table.readout[-1] * pumped, -1)
            / np.sum(table.trace[-1] * pumped, -1)
        )
        ln_nodes = np.log(table.intensities[1:])
        read = np.interp(
            np.log(intensities), ln_nodes, frozen[1:].real
        ) + 1j * np.interp(np.log(intensities), ln_nodes, frozen[1:].imag)
        return read, frozen[0], at_i0


def field_amplitude(intensity):
    """Return the field in V/m of an intensity in W/m^2."""
    return np.sqrt(2 * intensity / (c * epsilon_0))


def vacuum_sigma(duration, photon_energy):
    """Return the field, V/m, of half a photon in each mode of the grid over a slice."""
    return field_amplitude(photon_energy / (2 * CELL_AREA * duration))


def vacuum_shots(intensity, sigma, seed):
    """Return the realisations of one slice: its plane wave plus the vacuum.

    Args:
        intensity (float): The slice's intensity, W/m^2.
        sigma (float): Half a photon a mode, V/m, from vacuum_sigma.
        seed (int): The slice's seed.

    Returns:
        np.ndarray: The fields in V/m, shape (N_SHOTS, N_PTS, N_PTS), complex64.
    """
    generators = np.random.default_rng(seed).spawn(N_SHOTS)
    noise = np.stack(
        [rng.standard_normal((2, N_PTS, N_PTS)) for rng in generators], axis=1
    )
    shots = field_amplitude(intensity) + sigma * (noise[0] + 1j * noise[1]) / np.sqrt(2)
    return shots.astype(np.complex64)


def loss_noise(simu, A, z, i, beam, absorption, sigma, seed, draws):
    """Give back the vacuum a step's loss took: 1 - exp(-alpha dz) of half a photon.

    Args:
        simu (NLSE): The solver.
        A: The field on the device, V/m.
        z (float): Position, m.
        i (int): Step index.
        beam: The slice's intensity along z, from beam_along.
        absorption: k0 Im chi in ln I, 1/m, from beam_along.
        sigma (float): Half a photon a mode, V/m.
        seed (int): The noise's key.
        draws (itertools.count): The draw's index, one per call.
    """
    alpha = absorption(np.log(beam(z)[0]))
    lost = -np.expm1(-alpha * abs(simu._current_delta_z))
    scales = np.full(A.shape[:-GRID_RANK], sigma * np.sqrt(lost / 2))
    simu._backend.kernels.add_noise(A, GRID_RANK, scales, seed, next(draws))


def structure_factor(fields, duration, photon_energy):
    """Return S(k) on the grid, averaged over the batch: |dN(k)|^2 / N.

    Args:
        fields (np.ndarray): The realisations in V/m, batch on the first axis.
        duration (float): The slice's length, s.
        photon_energy (float): J.

    Returns:
        np.ndarray: S for each wavevector, numpy's FFT order.
    """
    photons = np.abs(fields) ** 2 * (c * epsilon_0 / 2) * duration / photon_energy
    photons = photons * CELL_AREA  # photons in each cell
    spectrum = np.abs(np.fft.fft2(photons)) ** 2
    return np.mean(spectrum / photons.sum(axis=(-2, -1), keepdims=True), axis=0)


def make_solver(wavelength):
    """Return a solver on the page's grid, its medium set by its chi."""
    return NLSE(
        alpha=0,
        power=POWER,
        window=WINDOW,
        n2=0,
        V=None,
        L=L_CELL,
        NX=N_PTS,
        NY=N_PTS,
        wvl=wavelength,
    )


def beam_rhs(z, intensity, absorption):
    """Return dI/dz = -k0 Im chi(I) I, absorption the PCHIP of k0 Im chi in ln I."""
    return -absorption(np.log(intensity)) * intensity


def moments_rhs(z, moments, free, k0, beam, absorption, slope):
    """Return the derivatives of (Cuu, Cuv, Cvv), the quadratures' variances.

    Normalised to the vacuum; loss damps them at alpha and the vacuum refills
    them at the same rate. Inside, eps_k + 2 k0 |dn| with |dn| = -(1/2) dRe
    chi / d ln I at the local intensity.

    Args:
        z (float): Position, m.
        moments (np.ndarray): Cuu, Cuv, Cvv for every k, concatenated.
        free (np.ndarray): eps_k = k^2 / 2 k0, rad/m.
        k0 (float): Wavenumber, 1/m.
        beam: Dense solution of the intensity along z.
        absorption: PCHIP of k0 Im chi in ln I, 1/m.
        slope: Derivative of the PCHIP of Re chi in ln I.

    Returns:
        np.ndarray: The derivatives, 1/m.
    """
    cuu, cuv, cvv = moments.reshape(3, -1)
    ln_intensity = np.log(beam(z)[0])
    alpha = absorption(ln_intensity)
    inside = free - k0 * slope(ln_intensity)
    return np.concatenate(
        [
            -alpha * cuu + 2 * free * cuv + alpha,
            -alpha * cuv + free * cvv - inside * cuu,
            -alpha * cvv - 2 * inside * cuv + alpha,
        ]
    )


def beam_along(k0, intensity, chi):
    """Return a slice's intensity along the cell and its absorption.

    Args:
        k0 (float): Wavenumber of the light, 1/m.
        intensity (np.ndarray): The slice's table nodes, W/m^2, the one at TOP
            its entrance intensity.
        chi (np.ndarray): chi at each.

    Returns:
        tuple: The dense solution of I(z), and the PCHIP of k0 Im chi in ln I.
    """
    absorption = PchipInterpolator(np.log(intensity), k0 * chi.imag)
    beam = solve_ivp(
        beam_rhs,
        (0, L_CELL),
        [intensity[TOP]],
        args=(absorption,),
        dense_output=True,
        rtol=ODE_RTOL,
    ).sol
    return beam, absorption


def exit_moments(k, k0, intensity, chi):
    """Return (Cuu, Cuv, Cvv) at the exit of one slice, its transmission and |dn| in.

    Args:
        k (np.ndarray): Wavenumbers, 1/m.
        k0 (float): Wavenumber of the light, 1/m.
        intensity (np.ndarray): The slice's table nodes, W/m^2, the one at TOP
            its entrance intensity.
        chi (np.ndarray): chi at each.

    Returns:
        tuple: The moments, shape (3, k.size); the transmission; |dn| at the
        entrance.
    """
    ln_nodes = np.log(intensity)
    beam, absorption = beam_along(k0, intensity, chi)
    slope = PchipInterpolator(ln_nodes, chi.real).derivative()
    free = k**2 / (2 * k0)
    start = np.concatenate([np.ones_like(k), np.zeros_like(k), np.ones_like(k)])
    moments = solve_ivp(
        moments_rhs,
        (0, L_CELL),
        start,
        args=(free, k0, beam, absorption, slope),
        method="DOP853",
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
    ).y[:, -1]
    transmission = beam(L_CELL)[0] / intensity[TOP]
    return moments.reshape(3, -1), transmission, -slope(ln_nodes[TOP]) / 2


def after_free_space(k, k0, tau, moments):
    """Return S(k) a time tau after the exit, from the moments at the exit."""
    cuu, cuv, cvv = moments
    phi = k**2 / (2 * k0) * c * tau
    return np.cos(phi) ** 2 * cuu + np.sin(2 * phi) * cuv + np.sin(phi) ** 2 * cvv


def lossless_structure_factor(k, k0, tau, delta_n):
    """Return the lossless page's closed form: S(k, tau) of a uniform |dn|."""
    free = k**2 / (2 * k0)
    inside = np.sqrt(free**2 + k**2 * delta_n)
    sin_over = L_CELL * np.sinc(inside * L_CELL / np.pi)
    cos_l = np.cos(inside * L_CELL)
    cos_t, sin_t = np.cos(free * c * tau), np.sin(free * c * tau)
    density = cos_t * cos_l - sin_t * (free + 2 * k0 * delta_n) * sin_over
    phase = cos_t * free * sin_over + sin_t * cos_l
    return density**2 + phase**2


def shell_mean(values, shells, count):
    """Return the mean of values over each of the first count shells."""
    sums = np.bincount(shells.ravel(), weights=values.ravel(), minlength=count)
    return sums[:count] / np.bincount(shells.ravel(), minlength=count)[:count]


def shell_error(predicted, shells, count):
    """Return the standard error of the shell means of S(k) over the batch.

    |dn(k)|^2 is exponentially distributed and dn(-k) is the conjugate of
    dn(k): each shell holds half as many independent values as wavevectors.
    """
    modes = np.bincount(shells.ravel(), minlength=count)[:count]
    squares = np.bincount(
        shells.ravel(), weights=predicted.ravel() ** 2, minlength=count
    )[:count]
    return np.sqrt(2 * squares / N_SHOTS) / modes


def first_minimum(values, start=0):
    """Return the index of the first local minimum of a curve past index start."""
    inner = np.logical_and(values[1:-1] < values[:-2], values[1:-1] <= values[2:])
    inner[:start] = False
    if not inner.any():
        raise ValueError("the curve has no local minimum")
    else:
        return int(np.argmax(inner)) + 1


def ring_minimum(values):
    """Return the index of a curve's first local minimum past its first peak."""
    return first_minimum(values, first_minimum(-values))


def shell_layout(simu):
    """Return the shells of the solver's grid up to K_MAX, and its distinct |k|.

    Args:
        simu (NLSE): A solver on the page's grid.

    Returns:
        dict: |k| on the grid, each wavevector's shell, the shells counted,
        the wavevectors inside K_MAX, their distinct |k| and its inverse
        index, and each shell's mean |k| past k = 0.
    """
    k_grid = np.hypot(simu.Kxx, simu.Kyy)
    spacing = 2 * np.pi / WINDOW  # 1/m between shells
    shells = np.rint(k_grid / spacing).astype(int)
    count = int(K_MAX / spacing) + 1
    inside = shells < count
    unique, inverse = np.unique(k_grid[inside], return_inverse=True)
    return {
        "k": k_grid,
        "shells": shells,
        "count": count,
        "inside": inside,
        "unique": unique,
        "inverse": inverse,
        "k_shells": shell_mean(k_grid, shells, count)[1:],
    }


def on_grid(values, layout):
    """Return values given at the distinct |k| on the whole grid, 1 past K_MAX."""
    full = np.ones_like(layout["k"])
    full[layout["inside"]] = values[layout["inverse"]]
    return full


def shells_of(values, layout):
    """Return the shell means of values on the grid, past k = 0."""
    return shell_mean(values, layout["shells"], layout["count"])[1:]


def slice_columns(edges_of_run, medium):
    """Return the middles and lengths of the slices and the record of each."""
    middles, durations = slices(edges_of_run)
    columns = np.searchsorted(medium["record"], np.round(middles, TIME_DECIMALS))
    return middles, durations, columns


def slice_moments(edges_of_run, medium, layout, k0):
    """Return each slice's exit moments and transmission, and its photons.

    Args:
        edges_of_run (np.ndarray): The slices' edges, s.
        medium (dict): record times, scale, nodes, chi and chi(0).
        layout (dict): From shell_layout.
        k0 (float): Wavenumber, 1/m.

    Returns:
        tuple: Lists of the moments, the transmissions and |dn| at the
        entrance, and the photons each slice brings to the camera, their sum 1.
    """
    middles, durations, columns = slice_columns(edges_of_run, medium)
    results = [
        exit_moments(
            layout["unique"],
            k0,
            medium["nodes"] * medium["scale"][column],
            medium["chi"][:, column],
        )
        for column in columns
    ]
    moments, transmissions, delta_ns = (list(part) for part in zip(*results))
    # The ramp is linear: its mean over a slice is its value at the middle.
    photons = durations * ramp(middles) * np.array(transmissions)
    return moments, transmissions, delta_ns, photons / photons.sum()


def run_slice(table, intensity, along, duration, seed, optics):
    """Return S(k) at each of TAUS after one slice, and its transmission.

    Args:
        table (ChiTable): The slice's medium.
        intensity (float): Its intensity at the entrance, W/m^2.
        along (tuple | None): beam_along's beam and absorption, which set the
            loss noise; None, no loss noise.
        duration (float): Its length, s.
        seed (int): Its seed: the shots draw from it, the loss from seed + 1.
        optics (dict): wavelength (m), k0 (1/m), photon energy (J).

    Returns:
        tuple: S(k) on the grid at each of TAUS, and the transmission.
    """
    cell = make_solver(optics["wavelength"])
    cell.chi = table
    sigma = vacuum_sigma(duration, optics["photon_energy"])
    shots = vacuum_shots(intensity, sigma, seed)
    if along is None:
        callback, callback_args = None, ()
    else:
        callback = loss_noise
        callback_args = (*along, sigma, seed + 1, itertools.count())
    out = cell.to_numpy(
        cell.out_field(
            shots,
            L_CELL,
            delta_z=DELTA_Z,
            normalize=False,
            verbose=False,
            callback=callback,
            callback_args=callback_args,
        )
    )
    transmission = np.mean(np.abs(out) ** 2) / np.mean(np.abs(shots) ** 2)
    free_space = make_solver(optics["wavelength"])
    spectra = [structure_factor(out, duration, optics["photon_energy"])]
    for step in np.diff(TAUS) * c:
        out = free_space.to_numpy(
            free_space.out_field(out, step, normalize=False, verbose=False)
        )
        spectra.append(structure_factor(out, duration, optics["photon_energy"]))
    return spectra, transmission


# %%
# The medium: :math:`\chi` read at the middle of every slice of the run and of
# its refinement, and at the ends of the rise and of the pulse. One history per
# peak intensity, from :math:`I_0/10` to one past :math:`I_0`, one at a weak
# intensity for :math:`\chi(0)`, and one at :math:`I_0` without trapping, to
# show what trapping adds.

vapour = vapour_model()
wavelength = float(vapour["basis"].wavelength[LINE])  # m
k0 = 2 * np.pi / wavelength  # 1/m
photon_energy = hbar * c * k0  # J
run_edges, refined_edges = SLICE_EDGES, halved(SLICE_EDGES)
record = np.unique(
    np.round(
        np.concatenate([slices(run_edges)[0], slices(refined_edges)[0], [RISE, PULSE]]),
        TIME_DECIMALS,
    )
)
edges = step_edges(record)
read = np.searchsorted(edges, record) - 1  # the step that ends at each record
# chi read at a record is that of the step ending there: of its intensity.
scale = ramp(slices(edges)[0])[read]
nodes = I0 * 10 ** (
    np.arange(-NODE_DECADES * NODES_PER_DECADE, NODES_ABOVE + 1) / NODES_PER_DECADE
)

start = time.perf_counter()
trapped = trapping_rate(edges, vapour)
chi_zero = chi_history(WEAK, edges, trapped, vapour)[read]
chi = np.stack([chi_history(peak, edges, trapped, vapour)[read] for peak in nodes])
untrapped = chi_history(I0, edges, np.zeros_like(trapped), vapour)[read]
print(
    f"medium: {N_VELOCITY} Doppler classes, {nodes.size} intensities, "
    f"{edges.size - 1} steps, built in {time.perf_counter() - start:.0f} s"
)
frozen, frozen_zero, table_at_pulse = pumping_table_chi(I0 * scale, vapour)

dn_frozen = (frozen - frozen_zero).real / 2
dn_pumped = (untrapped - chi_zero).real / 2
dn_trapped = (chi[TOP] - chi_zero).real / 2
dn_table = (table_at_pulse - frozen_zero).real / 2
gamma = float(vapour["basis"].decay_rate[LINE])
broadening = (gamma + float(vapour["rates"].self_broadening)) / gamma
print(
    f"dn at the entrance at {PULSE * NS:.0f} ns: frozen {dn_frozen[-1]:.2e}, "
    f"+ pumping {dn_pumped[-1]:.2e}, + trapping {dn_trapped[-1]:.2e}; "
    f"the paper's Eq. (S6) {DN_PAPER:.1e}, {DN_PAPER / dn_frozen[-1]:.2f} times "
    f"the frozen value; (Gamma + Gamma_sb) / Gamma = {broadening:.2f}"
)
pumped_gap = (dn_pumped[-1] - dn_frozen[-1]) / (dn_table - dn_frozen[-1]) - 1
print(
    f"pumping table at {PULSE * NS:.0f} ns: {dn_table:.2e}, against "
    f"{dn_pumped[-1]:.2e} for the Bloch equations without trapping: the pumped "
    f"parts differ by {pumped_gap:.0%}"
)

# %%
# :math:`\Delta n` at the entrance, on the axis, through the pulse. The frozen
# curve is the atoms' instantaneous response with their ground populations
# thermal: what Eq. (S6) of the paper describes. It is weaker than the
# paper's :math:`-8.6\times10^{-6}` by the ratio printed above, mostly by the
# broadening printed beside it: Eq. (S6) takes the self-broadened linewidth :math:`\Gamma + \Gamma_{sb}` as
# the excited state's decay, while in alkalichi's model collisions dephase the
# coherence and leave the decay at :math:`\Gamma`, so that far off resonance
# the saturation parameter is
#
# .. math::
#
#    s = \frac{I}{I_\mathrm{sat}}\,\frac{\Gamma\gamma_\perp}{2(\Delta^2 +
#    \gamma_\perp^2)},\qquad \gamma_\perp = \frac{\Gamma + \Gamma_{sb}}{2},
#
# smaller than Eq. (S6)'s by :math:`(\Gamma + \Gamma_{sb})/\Gamma`. Optical
# pumping and the light trapped in the cell each deepen :math:`\Delta n` as the pulse goes on.
# alkalichi's pumping table, which keeps the ground populations alone and
# starts the pulse at full power, pumps less than these equations do, by the
# share printed above; the gap is not resolved here.

fig, ax = plt.subplots(figsize=DN_FIG_SIZE, layout="constrained")
ax.axvspan(0, RISE * NS, color="0.9", label="the rise (assumed)")
ax.plot(record * NS, dn_frozen * PER_MILLION, "o-", label="frozen ground")
ax.plot(record * NS, dn_pumped * PER_MILLION, "o-", label="+ pumping")
ax.plot(record * NS, dn_trapped * PER_MILLION, "o-", label="+ trapping")
ax.axhline(DN_PAPER * PER_MILLION, color="k", ls="--", label="Eq. (S6) of the paper")
ax.set_xlabel(r"$t$ (ns)")
ax.set_ylabel(r"$\Delta n$ at the entrance ($10^{-6}$)")
ax.set_xlim(0, PULSE * NS)
ax.legend(fontsize=LEGEND_FONT_SIZE)
plt.show()

# %%
# The run: one batch of realisations per slice of the pulse, each through its
# own :math:`\chi(I, t)`, then on through free space to each imaging time.
# During the rise the atoms' polarisation lags the growing field, and
# :math:`\mathrm{Im}\,\chi` gains a part that is energy stored and given back
# (the pulse's group delay through the cell), not loss. That part is the same
# at every intensity, so the run keeps :math:`\chi(I) - \chi(0)` and takes the
# steady linear :math:`\chi` for :math:`\chi(0)`.
# Each slice is checked, shell by shell, against the moment equations of the
# same medium: the quadratures' variances, damped by the absorption and
# refilled by the vacuum, with the local :math:`|\Delta n| = -\frac12
# \partial\mathrm{Re}\chi/\partial\ln I` along :math:`z`.

rising = record <= RISE
lag = chi_zero.imag / vapour["chi_linear"].imag
print(
    "rise: the weak history's Im chi is "
    + ", ".join(f"{x:.2f}" for x in lag[rising])
    + " times the steady one at "
    + ", ".join(f"{t * NS:.1f}" for t in record[rising])
    + f" ns, {np.max(np.abs(lag[~rising] - 1)):.1%} from it after the rise"
)
chi = chi - chi_zero + vapour["chi_linear"]
chi_zero = np.full_like(chi_zero, vapour["chi_linear"])
medium = {
    "record": record,
    "scale": scale,
    "nodes": nodes,
    "chi": chi,
    "chi_zero": chi_zero,
}
optics = {"wavelength": wavelength, "k0": k0, "photon_energy": photon_energy}
layout = shell_layout(make_solver(wavelength))
moments, transmissions, delta_ns, photons = slice_moments(run_edges, medium, layout, k0)
middles, durations, columns = slice_columns(run_edges, medium)
start = time.perf_counter()
measured, predicted, z_squared = [], [], []
for index, (column, duration) in enumerate(zip(columns, durations, strict=True)):
    intensity = nodes * scale[column]
    table = ChiTable.from_arrays(
        intensity, chi[:, column], chi_zero[column], wavelength=wavelength
    )
    spectra, transmitted = run_slice(
        table,
        intensity[TOP],
        beam_along(k0, intensity, chi[:, column]),
        duration,
        SEED + 2 * index,
        optics,
    )
    line = []
    for tau, spectrum in zip(TAUS, spectra, strict=True):
        exact = on_grid(
            after_free_space(layout["unique"], k0, tau, moments[index]), layout
        )
        measured.append(shells_of(spectrum, layout))
        predicted.append(shells_of(exact, layout))
        error = shell_error(exact, layout["shells"], layout["count"])[1:]
        z_squared.append(((measured[-1] - predicted[-1]) / error) ** 2)
        line.append(f"{np.mean(z_squared[-1]):.2f}")
    print(
        f"slice at {middles[index] * NS:4.1f} ns: T = {transmitted:.3f} "
        f"(moments {transmissions[index]:.3f}, the paper {T_PAPER}), |dn| in "
        f"{delta_ns[index]:.2e}, mean z^2 "
        f"{', '.join(line)} at {', '.join(f'{t * PS:.0f}' for t in TAUS)} ps"
    )
print(f"run: {columns.size} slices in {time.perf_counter() - start:.0f} s")

chi2 = np.mean(z_squared)
band = CHI2_SIGMAS * np.sqrt(2 / np.size(z_squared))
print(f"all slices and times: mean z^2 = {chi2:.3f}, 1 within +-{band:.3f}")
assert abs(chi2 - 1) < band, f"S(k) is off the moment equations: {chi2:.3f}"

# %%
# The lossless limit: the last slice again with :math:`\mathrm{Im}\,\chi = 0`
# and no loss noise, against the lossless page's closed form at the slice's
# :math:`|\Delta n|`; the moment equations first, then the realisations.

column = columns[-1]
lossless = chi[:, column].real.astype(complex)
lossless_moments, _, lossless_dn = exit_moments(
    layout["unique"], k0, nodes * scale[column], lossless
)
z_lossless = []
gap = 0.0
spectra, _ = run_slice(
    ChiTable.from_arrays(
        nodes * scale[column],
        lossless,
        complex(chi_zero[column].real),
        wavelength=wavelength,
    ),
    I0 * scale[column],
    None,
    durations[-1],
    SEED - 1,
    optics,
)
for tau, spectrum in zip(TAUS, spectra, strict=True):
    closed = lossless_structure_factor(layout["unique"], k0, tau, lossless_dn)
    ode = after_free_space(layout["unique"], k0, tau, lossless_moments)
    gap = max(gap, np.max(np.abs(ode - closed)))
    exact = on_grid(closed, layout)
    error = shell_error(exact, layout["shells"], layout["count"])[1:]
    z_lossless.append(
        ((shells_of(spectrum, layout) - shells_of(exact, layout)) / error) ** 2
    )
band = CHI2_SIGMAS * np.sqrt(2 / np.size(z_lossless))
print(
    f"lossless limit: moment equations within {gap:.1e} of the closed form; "
    f"realisations mean z^2 = {np.mean(z_lossless):.3f}, 1 within +-{band:.3f}"
)
assert gap < CLOSED_FORM_TOLERANCE, f"moment equations off the closed form: {gap}"
assert abs(np.mean(z_lossless) - 1) < band, "the lossless limit is off"

# %%
# The camera: the slices' :math:`S(k)` weighted by their photons. Cut each
# slice in two and the moment equations' :math:`S(k)` moves by the printed
# amount.

weighted = np.reshape(measured, (columns.size, TAUS.size, -1))
weighted = np.einsum("s,stk->tk", photons, weighted)
expected = np.einsum(
    "s,stk->tk", photons, np.reshape(predicted, (columns.size, TAUS.size, -1))
)
fine_moments, _, _, fine_photons = slice_moments(refined_edges, medium, layout, k0)
refined = np.einsum(
    "s,stk->tk",
    fine_photons,
    np.array(
        [
            [
                shells_of(
                    on_grid(after_free_space(layout["unique"], k0, tau, m), layout),
                    layout,
                )
                for tau in TAUS
            ]
            for m in fine_moments
        ]
    ),
)
print(
    f"{columns.size} slices to {fine_photons.size}: S(k) moves by at most "
    f"{np.max(np.abs(refined - expected)):.4f}"
)
band_k = (layout["k_shells"] >= LEVEL_BAND[0]) * (layout["k_shells"] <= LEVEL_BAND[1])
for tau, curve in zip(TAUS, weighted, strict=True):
    print(f"{tau * PS:4.0f} ps: S over the band, mean {curve[band_k].mean():.3f}")
delta_n_lossless = 1 / (k0 * XI) ** 2
for tau, eye in zip(MINIMA_TAUS, MINIMA_BY_EYE, strict=True):
    row = int(np.argmin(np.abs(TAUS - tau)))
    lossless_curve = shells_of(
        on_grid(
            lossless_structure_factor(layout["unique"], k0, tau, delta_n_lossless),
            layout,
        ),
        layout,
    )
    vapour_minimum = layout["k_shells"][ring_minimum(expected[row])]
    lossless_minimum = layout["k_shells"][ring_minimum(lossless_curve)]
    print(
        f"{tau * PS:.0f} ps: minimum past the first peak at "
        f"{vapour_minimum * PER_UM:.4f} /um, "
        f"lossless page {lossless_minimum * PER_UM:.4f}, "
        f"Fig. 2(b) by eye {eye * PER_UM:.3f}"
    )

# %%
# :math:`S(k)` at five of the paper's times: the realisations weighted by
# their photons, the moment equations weighted alike (black), and the lossless
# page's closed form at the paper's healing length (grey); the dotted line is
# Fig. 2(b)'s minimum past the first peak, read by eye. The level stays about 1, as the
# printed band means show, where the paper's measured :math:`S` reads 2.3 to 3
# (Fig. 2(b), shown on the lossless page): a level the paper accounts for with
# a background this page does not model. Left out of the run: the scattering
# of the beam by the atoms' random positions, a noise in :math:`\chi` itself,
# which an estimate puts at :math:`S \approx 9` averaged over the square, with
# its rings at the measured :math:`k`.

fig, axes = plt.subplots(
    1, TAUS.size, figsize=FIG_SIZE, layout="constrained", sharey=True
)
for ax, tau, curve, ode in zip(axes, TAUS, weighted, expected, strict=True):
    ax.plot(layout["k_shells"] * PER_UM, curve, label="truncated Wigner")
    ax.plot(
        layout["k_shells"] * PER_UM,
        ode,
        color="k",
        lw=REFERENCE_LINE_WIDTH,
        label="moment equations",
    )
    lossless_curve = shells_of(
        on_grid(
            lossless_structure_factor(layout["unique"], k0, tau, delta_n_lossless),
            layout,
        ),
        layout,
    )
    ax.plot(
        layout["k_shells"] * PER_UM,
        lossless_curve,
        color="0.6",
        lw=REFERENCE_LINE_WIDTH,
        label="lossless page",
    )
    ax.set_title(f"{tau * PS:.0f} ps")
    ax.set_xlabel(r"$k$ (µm$^{-1}$)")
for row, eye in zip(np.searchsorted(TAUS, MINIMA_TAUS), MINIMA_BY_EYE, strict=True):
    axes[row].axvline(eye * PER_UM, color="0.6", ls=":", label="Fig. 2(b), by eye")
axes[0].set_ylabel(r"$S(k)$")
axes[-1].legend(fontsize=LEGEND_FONT_SIZE)
plt.show()
