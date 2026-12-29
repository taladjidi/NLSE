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
slice's middle. The truncated Wigner approximation gains the medium's noise,
``NLSE.callbacks.LossNoise``: each step's absorption removes a fraction
:math:`1 - e^{-a\,dz}` of every mode and the medium gives back that fraction of
:math:`n + \frac12` photons, :math:`n = \mathrm{Im}\,\chi_\mathrm{em} /
\mathrm{Im}\,\chi` the occupancy of the light the excited atoms emit into the
mode (alkalichi's ``trajectory.emission_readout``: the absorption's line shapes
with the excited populations in place of the ground ones); the emission is
small here, under 1 % of the largest :math:`|S - 1|`. Ground (Raman)
coherences and the Mollow line of saturated atoms are left out, and the
coherent part of the excited population is counted, so the term is an upper
bound. The camera integrates over the pulse, so its :math:`S(k)` is the
slices' weighted by the photons each brings to it.

alkalichi is not on PyPI: ``uv sync --group alkalichi`` installs it.
"""

import itertools
import time

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from _twa import (
    bogoliubov_structure_factor,
    make_solver,
    shell_error,
    shell_index,
    shell_mean,
    spectra_after_the_cell,
    vacuum_shots,
    vacuum_sigma,
)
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
from alkalichi.trajectory import advance, emission_readout, readout, thermal_states
from NLSE import ChiTable, LossNoise, Splitting
from scipy.constants import c, hbar
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.linalg import expm
from scipy.special import wofz

matplotlib.style.use(_figures.STYLE)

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
# S_FF' of the D2 line, (F, F'): D. A. Steck, "Rubidium 85 D Line Data", Table 8,
# https://steck.us/alkalidata/rubidium85numbers.pdf
STRENGTHS = {
    (3, 4): 9 / 14,
    (3, 3): 5 / 18,
    (3, 2): 5 / 63,
    (2, 3): 14 / 45,
    (2, 2): 7 / 18,
    (2, 1): 3 / 10,
}
GROUND_STATES = 12  # 2 (2I + 1) for the nuclear spin I = 5/2 of 85Rb
F_LOWER, F_UPPER = 2, 3  # the ground hyperfine levels of 85Rb
EXCITED_OVER_GROUND = 2  # (2J' + 1) / (2J + 1) of the D2 line, J = 1/2 to J' = 3/2

# %%
# The vapour and its numerics.

LINE = "D2"
REFERENCE = "Rb85_co"  # alkalichi's detuning origin: the F = 3 -> F' = 2, 3 crossover
# Against a build of 493 classes, 6 intensities a decade and 2.5 ns steps past the
# rise (alkalichi on MLX, Apple M3 Max): dn within 1.1 %, its slope in ln I within
# 8.4 %; 121 classes move dn by 6.1 %, 2 intensities a decade by 3.0 %.
N_VELOCITY = 161  # Doppler classes
NODES_PER_DECADE = 3  # peak intensities a decade
NODE_DECADES = 1  # nodes from I0 / 10 to I0: the beam leaves at 0.2 I0
NODES_ABOVE = 1  # past I0: the vacuum lifts a few pixels above the mean
# 80 steps move dn by at most 1.8 % (at 2.5 ns), 0.03 % past the rise; the weak
# history's Im chi during the rise by up to 58 %, which the run does not use
# (this page's 161 classes, MLX, Apple M3 Max).
RAMP_STEPS = 40  # steps over the rise
WEAK = 1e-2  # W/m^2, the history read as chi(0): linear, far below I_sat
TABLE_NODES_PER_DECADE = 16  # the pumping table's, read by interpolation
RADIAL_POINTS = 128  # the trapping operator's radial grid
TIME_DECIMALS = 12  # s rounded to the ps, so that equal times compare equal
# s, the slices of the run, and those of the refinement: each cut in two
SLICE_EDGES = np.array([0, 10, 40, 70, 100]) * 1e-9
# s, past the pulse and the switch-on transient, some six lifetimes: where the
# pumping time is looked for and the two routes to the pumping are compared
PUMPING_RECORD = np.arange(150, 451, 50) * 1e-9
PUMPING_FACTOR = 2  # the pumping time: pumping has doubled the frozen dn
# The Bloch equations' slope past 150 ns doubles the frozen dn in 334 ns at I0
# and in 328 ns at I0 / 10 (alkalichi 8119616): the intensity does not set it.
# Relative, the rate equations' doubling time against the Bloch equations':
# 9 % measured, 374 against 344 ns (alkalichi 8119616); they average over the
# velocity classes.
PUMPING_TOLERANCE = 0.2
# Relative, the pumping table's rate against the Bloch equations' over
# PUMPING_RECORD: 0.4 % measured (alkalichi 8119616).
TABLE_TOLERANCE = 0.05
DERIVATIVE_STEP = 1e6  # Hz, the central difference of chi in frequency
# Relative, the closed form's chi against alkalichi's: adding the ground
# relaxation R_SE / 2 to gamma_perp would move Im chi by R_SE / (2 gamma_perp), 9e-4.
LINE_TOLERANCE = 1e-4

N_PTS = 512  # grid points per side, as the lossless page
N_SHOTS = 32  # realisations, as the lossless page
SEED = 2022  # any fixed integer
# m: 100 steps through the cell. The lossless limit's z^2 below, over five seeds:
# 1.040 here, 1.057 at 2.5e-5 m, 1.151 with Lie splitting (MLX, Apple M3 Max).
DELTA_Z = 1e-4
K_MAX = 0.15e6  # 1/m, the largest k compared, the edge of Fig. 2(b)
QUADRATURES = 3  # Cuu, Cuv, Cvv: the moments of one wavevector
CHI2_SIGMAS = 5  # the band of the pooled z^2, as the lossless page
CLOSED_FORM_TOLERANCE = 1e-6  # of S, the moment equations at Im chi = 0
LEVEL_BAND = (0.03e6, 0.15e6)  # 1/m, where the level of S is read
ODE_RTOL, ODE_ATOL = 1e-9, 1e-11  # the moment equations' tolerances
# The emitted occupancy against its closed form: the beam equation's global
# error at ODE_RTOL.
CLOSED_FORM_RTOL = 1e-6
EMISSION_SHARE_MAX = 0.05  # of the largest |S - 1|: the emission is a correction
# Photons a mode in the bath of the emission check, far above the vapour's:
# S - 1 = 2 n (1 - T), many times a shell's error.
PROBE_OCCUPANCY = 0.1
PER_UM = 1e-6  # 1/m to 1/um
NS = 1e9  # s to ns
US = 1e6  # s to us
MM = 1e3  # m to mm
PS = 1e12  # s to ps
PER_MILLION = 1e6  # dn in units of 1e-6
FIG_SIZE = (_figures.TWO_COLUMNS, 1.9)  # inches, the S(k) row
REFERENCE_LINE_WIDTH = 0.8  # points

I0 = 2 * POWER / (np.pi * WAIST**2)  # W/m^2, peak intensity at the entrance
CELL_AREA = (WINDOW / N_PTS) ** 2  # m^2
TOP = -1 - NODES_ABOVE  # the node at the entrance intensity
# The grid and the cell, as make_solver takes them; normalize=False throughout.
CELL = {"power": POWER, "window": WINDOW, "points": N_PTS, "length": L_CELL}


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
        dict: basis, superoperators, rates, the laser's detuning from REFERENCE
        (Hz), the core detuning (rad/s), the Doppler mesh, its weights
        normalised to 1, and the steady linear chi.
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


def thermal_share(level):
    """Return the share of the thermal atoms in the ground level F = level.

    Args:
        level (int): F.

    Returns:
        float: (2F + 1) / 12.
    """
    return (2 * level + 1) / GROUND_STATES


def voigt_lines(detuning, vapour):
    """Return the weak-field chi of each hyperfine line of the thermal vapour.

    Each line F -> F' holds the thermal share (2F + 1) / 12 of the atoms and
    the strength S_FF' of the reduced dipole; its Doppler-broadened
    Lorentzian of half-width gamma_perp = (Gamma + Gamma_sb) / 2 is

        chi = (2 pi N Gamma / k0^3) (2F + 1) / 12 S_FF' i sqrt(pi) w(z) / (k u),
        z = (delta_FF' + i gamma_perp) / (k u),

    w the Faddeeva function and delta_FF' the laser's detuning from the line.

    Args:
        detuning (float): The laser's, Hz from F = 3 to F' = 4.
        vapour (dict): From vapour_model.

    Returns:
        dict: (F, F') to the line's complex chi.
    """
    basis, rates = vapour["basis"], vapour["rates"]
    gamma = float(basis.decay_rate[LINE])
    gamma_perp = (gamma + float(rates.self_broadening)) / 2
    doppler = float(rates.doppler_width)  # k u, rad/s
    k0 = 2 * np.pi / float(basis.wavelength[LINE])
    scale = 2 * np.pi * float(rates.density) * gamma / k0**3
    lines = {}
    for (ground, excited), strength in STRENGTHS.items():
        offset = transition_frequency(RB85, LINE, 3, 4) - transition_frequency(
            RB85, LINE, ground, excited
        )
        z = (2 * np.pi * (detuning + offset) + 1j * gamma_perp) / doppler
        share = thermal_share(ground) * strength
        lines[ground, excited] = complex(
            scale * 1j * np.sqrt(np.pi) * share * wofz(z) / doppler
        )
    return lines


def doppler_chi(detuning, vapour):
    """Return the weak-field chi of the thermal vapour: its six Voigt lines.

    Args:
        detuning (float): The laser's, Hz from F = 3 to F' = 4.
        vapour (dict): From vapour_model.

    Returns:
        complex: chi.
    """
    return sum(voigt_lines(detuning, vapour).values())


def branching(ground, excited):
    """Return the share of the decays of F' = excited that end in F = ground.

    (2J' + 1) / (2J + 1) (2F + 1) / (2F' + 1) S_FF', which sums to 1 over F.

    Args:
        ground (int): F.
        excited (int): F'.

    Returns:
        float: The share, 0 for a forbidden decay.
    """
    strength = STRENGTHS.get((ground, excited), 0.0)
    return EXCITED_OVER_GROUND * (2 * ground + 1) / (2 * excited + 1) * strength


def pumping_rates(vapour):
    """Return the rate equations of the hyperfine pumping at I0, ground thermal.

    Every absorbed photon is scattered, so an atom scatters on the line
    F -> F' at the rate R_FF' = Im chi_FF' I0 / (N hbar c), and the branching
    ratio b(F' -> F) is the share of those decays that end in F. The
    population of F = 2 and chi then grow as

        dP_2/dt = sum_F' [R_3F' b(F' -> 2) - R_2F' b(F' -> 3)],
        dchi/dt = dP_2/dt (chi_2 / p_2 - chi_3 / p_3),

    chi_F the Voigt lines of F and p_F = (2F + 1) / 12 its thermal share. Both
    factors are averages over the velocity classes, although the classes
    nearest resonance pump most and carry the larger index per atom.

    Args:
        vapour (dict): From vapour_model.

    Returns:
        tuple: The scattering rate per atom and dP_2/dt, 1/s, then dchi/dt,
        complex, 1/s.
    """
    lines = voigt_lines(DETUNING, vapour)
    photons = I0 / (float(vapour["rates"].density) * hbar * c)  # 1/s per Im chi
    scattering = photons * sum(line.imag for line in lines.values())
    transfer = photons * sum(
        line.imag
        * (
            branching(F_LOWER, excited)
            if ground == F_UPPER
            else -branching(F_UPPER, excited)
        )
        for (ground, excited), line in lines.items()
    )
    per_atom = {
        level: sum(line for (ground, _), line in lines.items() if ground == level)
        / thermal_share(level)
        for level in (F_LOWER, F_UPPER)
    }
    return scattering, transfer, transfer * (per_atom[F_LOWER] - per_atom[F_UPPER])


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
        dict: rate, in 1/s at I0, the mean over each step's ends; stored,
        n_d + n_t on the axis at the last edge; feed, Gamma s on the axis, 1/s;
        leak, the share of the beam's profile that M does not give back on the
        axis, 1 - (M g)(0) / g(0).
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
    profile = np.exp(-2 * radius**2 / WAIST**2)
    absorbed = k0 * vapour["chi_linear"].imag * I0 * profile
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
    return {
        "rate": (np.array(on_axis[1:]) + np.array(on_axis[:-1])) / 2,
        "stored": populations[0] + populations[size],
        "feed": gamma * source[0],
        "leak": 1 - reabsorbed[0] @ profile / profile[0],
    }


def chi_history(peak, edges, trapped, vapour):
    """Return chi and Im chi_em after each step, for atoms under the pulse of peak I.

    Args:
        peak (float): The pulse's flat intensity at these atoms, W/m^2.
        edges (np.ndarray): Ends of the steps, s.
        trapped (np.ndarray): Trapping rate at I0 over each step, 1/s.
        vapour (dict): From vapour_model.

    Returns:
        tuple: chi at the end of each step, complex, and Im chi_em, the emission
        the excited atoms put into the mode, real, >= 0.
    """
    basis, sup, rates = vapour["basis"], vapour["sup"], vapour["rates"]
    velocity, weights = vapour["mesh"]
    doppler = -float(rates.doppler_width) * velocity
    dipole = basis.reduced_dipole[LINE]
    prefactor = complex(chi_prefactor(rates.density, dipole))
    states = thermal_states(sup, velocity.size)
    chi, chi_em = [], []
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
        emitted = emission_readout(
            states,
            doppler,
            sup=sup,
            line=LINE,
            detuning=vapour["delta"],
            rates=step_rates,
        )
        chi_em.append(prefactor.real * np.sum(weights * np.asarray(emitted)))
    return np.array(chi), np.array(chi_em)


def pumping_table_chi(intensities, times, vapour):
    """Return alkalichi's pumping-table chi: ground frozen, and pumped at I0.

    The table keeps the ground populations alone, the excited state and the
    coherences following them, and starts at full power. Its transit is its
    local_rate, 0 here, as in vapour_model.

    Args:
        intensities (np.ndarray): Where to read the frozen chi, W/m^2, within
            [I0 / 10, I0].
        times (np.ndarray): When to read the pumped chi at I0, s.
        vapour (dict): From vapour_model.

    Returns:
        tuple: Frozen chi at each intensity, frozen chi at 0, and chi at I0
        after each of times.
    """
    if intensities.min() < I0 / 10**NODE_DECADES or intensities.max() > I0:
        raise ValueError("pumping_table_chi reads within [I0 / 10, I0] only")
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
        pumped = []
        for duration in times:
            ground = np.stack(
                [expm(g * duration) @ thermal for g in table.generator[-1]]
            )
            pumped.append(
                np.sum(
                    np.sum(table.readout[-1] * ground, -1)
                    / np.sum(table.trace[-1] * ground, -1)
                )
            )
        ln_nodes = np.log(table.intensities[1:])
        read = np.interp(
            np.log(intensities), ln_nodes, frozen[1:].real
        ) + 1j * np.interp(np.log(intensities), ln_nodes, frozen[1:].imag)
        return read, frozen[0], np.array(pumped)


def beam_rhs(z, state, absorption, emission):
    """Return d(I, n_b)/dz of a slice's beam and the light the medium emits into it.

    dI/dz = -a I and dn_b/dz = -a n_b + a_em, a = k0 Im chi and a_em = k0 Im
    chi_em the PCHIPs in ln I.
    """
    intensity, emitted = state
    ln_intensity = np.log(intensity)
    alpha = absorption(ln_intensity)
    return [-alpha * intensity, -alpha * emitted + emission(ln_intensity)]


def moments_rhs(z, moments, free, k0, beam, absorption, emission, slope):
    """Return the derivatives of (Cuu, Cuv, Cvv), the quadratures' variances.

    Normalised to the vacuum; loss damps them at alpha, the vacuum refills
    them at alpha and the emission adds 2 a_em. Inside, eps_k + 2 k0 |dn| with
    |dn| = -(1/2) dRe chi / d ln I at the local intensity.

    Args:
        z (float): Position, m.
        moments (np.ndarray): Cuu, Cuv, Cvv for every k, concatenated.
        free (np.ndarray): eps_k = k^2 / 2 k0, rad/m.
        k0 (float): Wavenumber, 1/m.
        beam: Dense solution of the intensity along z.
        absorption: PCHIP of k0 Im chi in ln I, 1/m.
        emission: PCHIP of k0 Im chi_em in ln I, 1/m.
        slope: Derivative of the PCHIP of Re chi in ln I.

    Returns:
        np.ndarray: The derivatives, 1/m.
    """
    cuu, cuv, cvv = moments.reshape(QUADRATURES, -1)
    ln_intensity = np.log(beam(z)[0])
    alpha = absorption(ln_intensity)
    refill = alpha + 2 * emission(ln_intensity)  # the vacuum's and the emitted
    inside = free - k0 * slope(ln_intensity)
    return np.concatenate(
        [
            -alpha * cuu + 2 * free * cuv + refill,
            -alpha * cuv + free * cvv - inside * cuu,
            -alpha * cvv - 2 * inside * cuv + refill,
        ]
    )


def beam_along(k0, intensity, chi, chi_em):
    """Return a slice's beam along the cell, its absorption and its emission.

    Args:
        k0 (float): Wavenumber of the light, 1/m.
        intensity (np.ndarray): The slice's table nodes, W/m^2, the one at TOP
            its entrance intensity.
        chi (np.ndarray): chi at each.
        chi_em (np.ndarray): Im chi_em at each, the emission, >= 0.

    Returns:
        tuple: The dense solution of (I, n_b)(z), and the PCHIPs of k0 Im chi
        and k0 Im chi_em in ln I.
    """
    absorption = PchipInterpolator(np.log(intensity), k0 * chi.imag)
    emission = PchipInterpolator(np.log(intensity), k0 * chi_em)
    beam = solve_ivp(
        beam_rhs,
        (0, L_CELL),
        [intensity[TOP], 0.0],
        args=(absorption, emission),
        dense_output=True,
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
    ).sol
    return beam, absorption, emission


def exit_moments(k, k0, intensity, chi, chi_em):
    """Return (Cuu, Cuv, Cvv) at the exit of one slice, its transmission, |dn| in, n_b.

    Args:
        k (np.ndarray): Wavenumbers, 1/m.
        k0 (float): Wavenumber of the light, 1/m.
        intensity (np.ndarray): The slice's table nodes, W/m^2, the one at TOP
            its entrance intensity.
        chi (np.ndarray): chi at each.
        chi_em (np.ndarray): Im chi_em at each, the emission, >= 0.

    Returns:
        tuple: The moments, shape (3, k.size); the transmission; |dn| at the
        entrance; the photons a mode the medium emitted by the exit, n_b.
    """
    ln_nodes = np.log(intensity)
    beam, absorption, emission = beam_along(k0, intensity, chi, chi_em)
    slope = PchipInterpolator(ln_nodes, chi.real).derivative()
    free = k**2 / (2 * k0)
    start = np.concatenate([np.ones_like(k), np.zeros_like(k), np.ones_like(k)])
    moments = solve_ivp(
        moments_rhs,
        (0, L_CELL),
        start,
        args=(free, k0, beam, absorption, emission, slope),
        method="DOP853",
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
    ).y[:, -1]
    exit_intensity, emitted = beam(L_CELL)
    transmission = exit_intensity / intensity[TOP]
    return (
        moments.reshape(QUADRATURES, -1),
        transmission,
        -slope(ln_nodes[TOP]) / 2,
        emitted,
    )


def after_free_space(k, k0, tau, moments):
    """Return S(k) a time tau after the exit, from the moments at the exit."""
    cuu, cuv, cvv = moments
    phi = k**2 / (2 * k0) * c * tau
    return np.cos(phi) ** 2 * cuu + np.sin(2 * phi) * cuv + np.sin(phi) ** 2 * cvv


def moment_spectra(moments, layout, k0):
    """Return one slice's S(k) from its exit moments, on the grid, at each of TAUS."""
    return [
        on_grid(after_free_space(layout["unique"], k0, tau, moments), layout)
        for tau in TAUS
    ]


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
    shells = shell_index(k_grid, 2 * np.pi / WINDOW)
    count = int(K_MAX * WINDOW / (2 * np.pi)) + 1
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


def z_squared_of(spectrum, exact, layout):
    """Return each shell's squared z of the batch's S(k) against exact, on the grid."""
    error = shell_error(exact, layout["shells"], layout["count"], N_SHOTS)[1:]
    return ((shells_of(spectrum, layout) - shells_of(exact, layout)) / error) ** 2


def slice_columns(edges_of_run, medium):
    """Return the middles and lengths of the slices and the record of each."""
    middles, durations = slices(edges_of_run)
    columns = np.searchsorted(medium["record"], np.round(middles, TIME_DECIMALS))
    return middles, durations, columns


def slice_moments(edges_of_run, medium, layout, k0):
    """Return each slice's exit moments, transmission and emission, and its photons.

    Args:
        edges_of_run (np.ndarray): The slices' edges, s.
        medium (dict): record times, scale, nodes, chi and chi_em.
        layout (dict): From shell_layout.
        k0 (float): Wavenumber, 1/m.

    Returns:
        tuple: Lists of the moments, the transmissions and |dn| at the
        entrance, the photons each slice brings to the camera, their sum 1, and
        the emitted photons a mode at each slice's exit.
    """
    _, durations, columns = slice_columns(edges_of_run, medium)
    results = [
        exit_moments(
            layout["unique"],
            k0,
            medium["nodes"] * medium["scale"][column],
            medium["chi"][:, column],
            medium["chi_em"][:, column],
        )
        for column in columns
    ]
    moments, transmissions, delta_ns, emitted = (list(part) for part in zip(*results))
    # The slice's power is the one its chi was computed at: the run's too.
    photons = durations * medium["scale"][columns] * np.array(transmissions)
    return moments, transmissions, delta_ns, photons / photons.sum(), emitted


def run_slice(table, intensity, noisy, photons_per_intensity, seed, wavelength):
    """Return S(k) at each of TAUS after one slice, and its transmission.

    Args:
        table (ChiTable): The slice's medium.
        intensity (float): Its intensity at the entrance, W/m^2.
        noisy (bool): Whether LossNoise adds the medium's loss and emission noise.
        photons_per_intensity (float): The slice's length over the photon
            energy, s/J.
        seed (int): Its seed: the shots draw from it, the noise from seed + 1.
        wavelength (float): m.

    Returns:
        tuple: S(k) on the grid at each of TAUS, and the transmission.
    """
    cell = make_solver(0.0, wavelength, **CELL)
    cell.chi = table
    sigma = vacuum_sigma(photons_per_intensity, CELL_AREA)
    shots = vacuum_shots(intensity, sigma, (N_SHOTS, N_PTS, N_PTS), seed)
    callback = LossNoise(sigma, seed + 1) if noisy else None
    out = cell.to_numpy(
        cell.out_field(
            shots,
            L_CELL,
            delta_z=DELTA_Z,
            normalize=False,
            verbose=False,
            splitting=Splitting.STRANG,
            callback=callback,
            callback_args=(),
        )
    )
    transmission = np.mean(np.abs(out) ** 2) / np.mean(np.abs(shots) ** 2)
    spectra = spectra_after_the_cell(
        make_solver(0.0, wavelength, **CELL),
        out,
        TAUS,
        photons_per_intensity,
        CELL_AREA,
    )
    return spectra, transmission


# %%
# The vapour, checked first where it has a closed form: far below saturation
# and with the ground populations thermal, :math:`\chi` is the sum of the six
# hyperfine lines, each a Lorentzian of half-width
# :math:`\gamma_\perp = (\Gamma + \Gamma_{sb})/2` averaged over the Maxwell
# velocities (a Voigt profile), weighted by the share of atoms in its ground
# level and by its strength.

vapour = vapour_model()
wavelength = float(vapour["basis"].wavelength[LINE])  # m
k0 = 2 * np.pi / wavelength  # 1/m
photon_energy = hbar * c * k0  # J
voigt = doppler_chi(DETUNING, vapour)
re_gap = vapour["chi_linear"].real / voigt.real - 1
im_gap = vapour["chi_linear"].imag / voigt.imag - 1
print(
    f"steady weak-field chi {vapour['chi_linear']:.4e}, off the Voigt lines by "
    f"{re_gap:.1e} in Re, {im_gap:.1e} in Im"
)
assert max(abs(re_gap), abs(im_gap)) < LINE_TOLERANCE, "chi is off the Voigt lines"

# %%
# The medium: :math:`\chi` read at the middle of every slice of the run and of
# its refinement, at the end of the rise and at the end of the pulse. One
# history per peak intensity, from :math:`I_0/10` to one past :math:`I_0`; one
# at a weak intensity for :math:`\chi(0)`; one at :math:`I_0` without
# trapping, to show what trapping adds, run on past the pulse, where the
# pumping time is measured and the two routes to the pumping are compared.
#
# The trapping is checked against the cell that lets no light out: the
# excitation stored on the axis by the end of the pulse is then the source
# :math:`\Gamma s(0)` times :math:`T - t_r/2`, :math:`T` the pulse and
# :math:`t_r` the rise. The cell gives back on the axis all but a share
# :math:`\varepsilon` of the beam's profile, so to first order the stored
# excitation, held for :math:`(T - t_r/2)/2` on average, loses
# :math:`\varepsilon\Gamma(T - t_r/2)/2` of itself; the next order is below
# :math:`(\varepsilon\Gamma T)^2`.
#
# The trapping's cell is alkalichi's: an infinite cylinder of the radius
# printed below, filled with :sup:`85`\ Rb alone, a modelling choice and not
# the paper's cell, which is 10 mm long.

run_edges, refined_edges = SLICE_EDGES, halved(SLICE_EDGES)
record = np.unique(
    np.round(
        np.concatenate([slices(run_edges)[0], slices(refined_edges)[0], [RISE, PULSE]]),
        TIME_DECIMALS,
    )
)
edges = step_edges(record)
# The same steps, then on past the pulse: the first edges are those above.
long_edges = step_edges(np.concatenate([record, PUMPING_RECORD]))
read = np.searchsorted(edges, record) - 1  # the step that ends at each record
late = np.searchsorted(long_edges, np.round(PUMPING_RECORD, TIME_DECIMALS)) - 1
# chi read at a record is that of the step ending there: of its intensity.
scale = ramp(slices(edges)[0])[read]
nodes = I0 * 10 ** (
    np.arange(-NODE_DECADES * NODES_PER_DECADE, NODES_ABOVE + 1) / NODES_PER_DECADE
)

start = time.perf_counter()
# shortcut: the trapping is alkalichi's Holstein operator of an infinite cylinder
# of radius CELL_RADIUS, alkalichi's modelling choice, in 85Rb alone; the paper's
# cell is 10 mm long. Upgrade with the measured cell's geometry and isotopes.
trapped = trapping_rate(edges, vapour)
untrapped_steps = np.zeros(long_edges.size - 1)
weak, _ = chi_history(WEAK, long_edges, untrapped_steps, vapour)
untrapped, _ = chi_history(I0, long_edges, untrapped_steps, vapour)
histories = [chi_history(peak, edges, trapped["rate"], vapour) for peak in nodes]
chi = np.stack([h[0][read] for h in histories])
chi_em = np.stack([h[1][read] for h in histories])
print(
    f"medium: {N_VELOCITY} Doppler classes, {nodes.size} intensities, "
    f"{edges.size - 1} steps, built in {time.perf_counter() - start:.0f} s"
)

gamma = float(vapour["basis"].decay_rate[LINE])
held = PULSE - RISE / 2  # s, the pulse's energy over its peak power
no_escape = trapped["feed"] * held
first_order = 1 - trapped["leak"] * gamma * held / 2
print(
    f"trapping: 85Rb alone, {float(vapour['rates'].density):.2e} atoms/m^3, in an "
    f"infinite cylinder of radius {CELL_RADIUS * MM:.1f} mm; excitation stored "
    f"on the axis at {PULSE * NS:.0f} ns {trapped['stored']:.4e}, "
    f"{trapped['stored'] / no_escape:.5f} of the no-escape limit "
    f"{no_escape:.4e}; first order in the escape {first_order:.5f}"
)
assert (
    abs(trapped["stored"] / no_escape - first_order)
    < (trapped["leak"] * gamma * PULSE) ** 2
), "the trapping is off its closed form"

frozen, frozen_zero, table_pumped = pumping_table_chi(
    I0 * scale, PUMPING_RECORD[[0, -1]], vapour
)
chi_zero = weak[read]
dn_frozen = (frozen - frozen_zero).real / 2
dn_pumped = (untrapped[read] - chi_zero).real / 2
dn_trapped = (chi[TOP] - chi_zero).real / 2
broadening = (gamma + float(vapour["rates"].self_broadening)) / gamma
print(
    f"dn at the entrance at {PULSE * NS:.0f} ns: frozen {dn_frozen[-1]:.2e}, "
    f"+ pumping {dn_pumped[-1]:.2e}, + trapping {dn_trapped[-1]:.2e}; "
    f"the paper's Eq. (S6) {DN_PAPER:.1e}, {DN_PAPER / dn_frozen[-1]:.2f} times "
    f"the frozen value; (Gamma + Gamma_sb) / Gamma = {broadening:.2f}"
)

# The pumping time: when pumping alone has doubled the frozen dn at I0.
dn_late = (untrapped[late] - weak[late]).real / 2
doubled = dn_late / dn_frozen[-1]
if not doubled[0] < PUMPING_FACTOR < doubled[-1]:
    raise ValueError(f"PUMPING_RECORD misses the pumping time: {doubled}")
else:
    pumping_time = np.interp(PUMPING_FACTOR, doubled, PUMPING_RECORD)
scattering, transfer, chi_rate = pumping_rates(vapour)
by_rates = (PUMPING_FACTOR - 1) * dn_frozen[-1] / (chi_rate.real / 2)
print(
    f"rate equations at I0: an atom scatters a photon every "
    f"{US / scattering:.0f} us, a net {transfer / scattering:.2f} of them "
    f"moving it from F = 3 to F = 2, a rate at which F = 3 would empty in "
    f"{US * thermal_share(F_UPPER) / transfer:.0f} us; the frozen dn is "
    f"{abs(dn_frozen[-1]) / (vapour['chi_linear'].real / 2):.1e} of n - 1"
)
print(
    f"pumping alone doubles the frozen dn at I0 in {pumping_time * NS:.0f} ns, "
    f"the rate equations in {by_rates * NS:.0f} ns; the paper's optical pumping "
    "time is a few microseconds"
)
assert abs(by_rates / pumping_time - 1) < PUMPING_TOLERANCE, (
    "the pumping time is off the rate equations"
)

# The two routes past the switch-on, at full power, with the same transit (0).
by_equations = dn_late[-1] - dn_late[0]
by_table = np.diff(table_pumped.real)[0] / 2
print(
    f"pumping from {PUMPING_RECORD[0] * NS:.0f} to {PUMPING_RECORD[-1] * NS:.0f} ns "
    f"at I0: Bloch equations {by_equations:.2e}, pumping table {by_table:.2e}, "
    f"{by_table / by_equations:.3f} times as much"
)
assert abs(by_table / by_equations - 1) < TABLE_TOLERANCE, (
    "the pumping table is off the Bloch equations"
)

# %%
# :math:`\Delta n` at the entrance, on the axis, through the pulse. The frozen
# curve is the atoms' instantaneous response with their ground populations
# thermal: what Eq. (S6) of the paper describes. It is weaker than the
# paper's :math:`-8.6\times10^{-6}` by the ratio printed above, mostly by the
# broadening printed beside it: Eq. (S6) takes the self-broadened linewidth
# :math:`\Gamma + \Gamma_{sb}` as the excited state's decay, while in
# alkalichi's model collisions dephase the coherence and leave the decay at
# :math:`\Gamma`, so that far off resonance the saturation parameter is
#
# .. math::
#
#    s = \frac{I}{I_\mathrm{sat}}\,\frac{\Gamma\gamma_\perp}{2(\Delta^2 +
#    \gamma_\perp^2)},\qquad \gamma_\perp = \frac{\Gamma + \Gamma_{sb}}{2},
#
# smaller than Eq. (S6)'s by :math:`(\Gamma + \Gamma_{sb})/\Gamma`.
#
# Optical pumping and the light trapped in the cell each deepen
# :math:`\Delta n` as the pulse goes on. The paper neglects pumping "into the
# dark ground state": it finds an optical pumping time of a few microseconds,
# long against the pulse. This model pumps an atom more slowly still: by the
# rate equations printed above, where every absorbed photon is scattered and
# the branching ratios share the decays, an atom waits tens of microseconds
# for a photon and :math:`F = 3` would take longer to empty. Yet pumping
# alone doubles :math:`\Delta n` within a few hundred nanoseconds. The two
# times measure different things. The frozen :math:`\Delta n` is itself a
# small share of the vapour's index, the share of :math:`n - 1` printed above;
# moving about that share of the atoms to :math:`F = 2`, further from the
# laser by the ground hyperfine splitting, 3.0 GHz, changes the index as
# much. Both shares grow as the intensity, so
# the doubling time does not depend on it: it is of the order of that share
# times the time to pump an atom, a number of lifetimes that the branching
# ratios and the detunings set, and the rate equations give it within
# ``PUMPING_TOLERANCE``: they average over the velocity classes, while the
# classes nearest resonance pump most and carry the larger index per atom. A
# pumping time long against the pulse therefore says
# that few atoms are pumped, not that their :math:`\Delta n` is small against
# the frozen one. The pumping and trapping curves below are what the model
# gives, not a measured fact; nothing is tuned to the paper.
#
# alkalichi's pumping table, which keeps the ground populations alone and
# starts at full power, pumps at the equations' rate once the switch-on is
# over (the ratio printed last). It has no switch-on, so the page draws the
# equations' curve and takes only the frozen :math:`\Delta n` from the table.
#
# Over the first tens of nanoseconds the pumping curve lies above the frozen
# one: the frozen curve is the steady state at each instant's intensity, which
# the atoms take about the excited state's lifetime, 26 ns, to reach.

fig, ax = plt.subplots(layout="constrained")
ax.axvspan(0, RISE * NS, color="0.9", label="the rise (assumed)")
ax.plot(record * NS, dn_frozen * PER_MILLION, "o-", label="frozen ground")
ax.plot(record * NS, dn_pumped * PER_MILLION, "o-", label="+ pumping")
ax.plot(record * NS, dn_trapped * PER_MILLION, "o-", label="+ trapping")
ax.axhline(DN_PAPER * PER_MILLION, color="k", ls="--", label="Eq. (S6) of the paper")
ax.set_xlabel(r"$t$ (ns)")
ax.set_ylabel(r"$\Delta n$ at the entrance ($10^{-6}$)")
ax.set_xlim(0, PULSE * NS)
ax.legend()
plt.show()

# %%
# The run: one batch of realisations per slice of the pulse, each through its
# own :math:`\chi(I, t)`, then on through free space to each imaging time.
#
# The slices are read in the pulse's own time. The pulse crosses the cell at
# the group velocity, the delay printed below, comparable with the rise; an
# atom deep in the cell meets the pulse that much later than one at the
# entrance, and meets each slice that much later too, so both have seen the
# same history when the slice reaches them. During the rise the atoms'
# polarisation lags the growing field: :math:`\mathrm{Im}\,\chi` of the weak
# history gains a part that is that delay's stored energy, given back, not
# loss. It is the same at every intensity, and the rise's steps do not resolve
# it (the comment at ``RAMP_STEPS``), so the run keeps
# :math:`\chi(I) - \chi(0)` and takes the steady linear :math:`\chi` for
# :math:`\chi(0)`.
#
# Each slice is checked, shell by shell, against the moment equations of the
# same medium: the quadratures' variances, damped by the absorption and
# refilled by the vacuum and the emission, with the local
# :math:`|\Delta n| = -\frac12 \partial\mathrm{Re}\chi/\partial\ln I` along
# :math:`z`; and its transmission against the beam's along the same :math:`z`,
# plus the vacuum's half photon a cell, which crosses whole:
# :math:`(1 - T)/(2n + 1)` for :math:`n` photons a cell, and the emitted
# :math:`2 n_b / (2n + 1)`, within 5 times the spread of that ratio,
# :math:`\sqrt{T(1 - T)/(nN)}` over the batch's :math:`N` cells: the entering
# noise is common to both of its sums.

slope = (
    doppler_chi(DETUNING + DERIVATIVE_STEP, vapour)
    - doppler_chi(DETUNING - DERIVATIVE_STEP, vapour)
).real / (4 * np.pi * DERIVATIVE_STEP)  # dRe chi / domega, s
group_index = 1 + vapour["chi_linear"].real / 2 + c * k0 * slope / 2
lag = chi_zero.imag / vapour["chi_linear"].imag
print(
    f"group delay through the cell: {L_CELL * (group_index - 1) / c * NS:.1f} ns "
    f"(group index {group_index:.0f}), against the {RISE * NS:.0f} ns rise; "
    f"past the rise, the weak history's Im chi is within "
    f"{np.max(np.abs(lag[record > RISE] - 1)):.1%} of the steady one"
)
chi = chi - chi_zero + vapour["chi_linear"]
chi_zero = np.full_like(chi_zero, vapour["chi_linear"])
medium = {"record": record, "scale": scale, "nodes": nodes, "chi": chi}
medium["chi_em"] = chi_em
layout = shell_layout(make_solver(0.0, wavelength, **CELL))
moments, transmissions, delta_ns, photons, emitted = slice_moments(
    run_edges, medium, layout, k0
)
middles, durations, columns = slice_columns(run_edges, medium)
# shortcut: each slice is a plane wave at the beam's peak intensity, the 4 mm
# Gaussian's fall across the 6 mm square dropped; upgrade with the profile on
# the grid and the trapping across the beam, together.
# shortcut: every z reads chi at the slice's time, so the rise crosses the cell
# delayed by the group delay printed above but unchanged in shape; upgrade by
# propagating the pulse in time for a rise whose spectrum nears the detuning.
shots_cells = N_SHOTS * N_PTS**2  # cells in a batch
start = time.perf_counter()
measured, predicted, z_squared = [], [], []
emission_shares, emitted_pairs = [], []
for index, (column, duration) in enumerate(zip(columns, durations, strict=True)):
    intensity = nodes * scale[column]
    table = ChiTable.from_arrays(
        intensity,
        chi[:, column],
        chi_zero[column],
        wavelength=wavelength,
        chi_em=chi_em[:, column],
    )
    spectra, transmitted = run_slice(
        table,
        intensity[TOP],
        True,
        duration / photon_energy,
        SEED + 2 * index,
        wavelength,
    )
    line = []
    for spectrum, exact in zip(
        spectra, moment_spectra(moments[index], layout, k0), strict=True
    ):
        measured.append(shells_of(spectrum, layout))
        predicted.append(shells_of(exact, layout))
        z_squared.append(z_squared_of(spectrum, exact, layout))
        line.append(f"{np.mean(z_squared[-1]):.2f}")
    # The vacuum's half photon a cell, n photons beside it, crosses whole.
    photons_per_cell = intensity[TOP] * duration / photon_energy * CELL_AREA
    vacuum = (1 - transmissions[index]) / (2 * photons_per_cell + 1)
    # The emitted photons 2 n_b beside the vacuum's, and against max |S - 1|.
    emission_share = 2 * emitted[index] / (2 * photons_per_cell + 1)
    deviation = max(np.max(np.abs(shell - 1)) for shell in predicted[-len(TAUS) :])
    emission_shares.append(2 * emitted[index] / deviation)
    emitted_pairs.append(2 * emitted[index])
    # A ratio of two sums that share the entering noise: only the loss's remains.
    spread = np.sqrt(
        transmissions[index]
        * (1 - transmissions[index])
        / (photons_per_cell * shots_cells)
    )
    print(
        f"slice at {middles[index] * NS:4.1f} ns: T = {transmitted:.4f}, the "
        f"beam's {transmissions[index]:.4f} + the vacuum's {vacuum:.1e} + the "
        f"emission's {emission_share:.1e} within "
        f"{abs(transmitted - transmissions[index] - vacuum - emission_share):.0e} "
        f"(the paper "
        f"{T_PAPER}), |dn| in {delta_ns[index]:.2e}, mean z^2 "
        f"{', '.join(line)} at {', '.join(f'{t * PS:.0f}' for t in TAUS)} ps"
    )
    off = abs(transmitted - transmissions[index] - vacuum - emission_share)
    assert off < CHI2_SIGMAS * spread, (
        f"the realisations' transmission is off the beam's: {transmitted:.4f}"
    )
print(f"run: {columns.size} slices in {time.perf_counter() - start:.0f} s")

share = max(emission_shares)
print(
    f"emission: largest 2 n_b = {max(emitted_pairs):.2e}, at most "
    f"{share:.2%} of a slice's largest |S - 1|"
)
assert 0 < share < EMISSION_SHARE_MAX, f"the emission is {share:.2%} of S - 1"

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
lossless_moments, _, lossless_dn, _ = exit_moments(
    layout["unique"], k0, nodes * scale[column], lossless, np.zeros(nodes.size)
)
spectra, _ = run_slice(
    ChiTable.from_arrays(
        nodes * scale[column],
        lossless,
        complex(chi_zero[column].real),
        wavelength=wavelength,
    ),
    I0 * scale[column],
    False,
    durations[-1] / photon_energy,
    SEED - 1,
    wavelength,
)
z_lossless = []
gap = 0.0
for tau, spectrum in zip(TAUS, spectra, strict=True):
    closed = bogoliubov_structure_factor(layout["unique"], tau, k0, lossless_dn, L_CELL)
    ode = after_free_space(layout["unique"], k0, tau, lossless_moments)
    gap = max(gap, np.max(np.abs(ode - closed)))
    z_lossless.append(z_squared_of(spectrum, on_grid(closed, layout), layout))
band = CHI2_SIGMAS * np.sqrt(2 / np.size(z_lossless))
print(
    f"lossless limit: moment equations within {gap:.1e} of the closed form; "
    f"realisations mean z^2 = {np.mean(z_lossless):.3f}, 1 within +-{band:.3f}"
)
assert gap < CLOSED_FORM_TOLERANCE, f"moment equations off the closed form: {gap}"
assert abs(np.mean(z_lossless) - 1) < band, "the lossless limit is off"

# %%
# The emission alone: the last slice's entrance :math:`\chi` at every
# intensity, so no Kerr term, and a bath of ``PROBE_OCCUPANCY`` photons a mode,
# far above the vapour's, which the shells resolve. The beam's
# :math:`n_b = n (1 - e^{-aL})` and the moment equations' :math:`S = 1 + 2 n_b`
# at every :math:`k` and time are closed forms; the realisations carry
# ``LossNoise``'s emission against them, and miss :math:`S = 1`.

flat = np.full(nodes.size, chi[TOP, column])
flat_em = PROBE_OCCUPANCY * flat.imag
flat_moments, _, _, flat_emitted = exit_moments(
    layout["unique"], k0, nodes * scale[column], flat, flat_em
)
closed_emitted = PROBE_OCCUPANCY * -np.expm1(-k0 * flat[0].imag * L_CELL)
assert np.isclose(flat_emitted, closed_emitted, rtol=CLOSED_FORM_RTOL), (
    f"n_b is off its closed form: {flat_emitted:.4e} against {closed_emitted:.4e}"
)
bath = 1 + 2 * closed_emitted
gap = np.max(np.abs(flat_moments - np.array([[bath], [0.0], [bath]])))
assert gap < CLOSED_FORM_TOLERANCE, f"moment equations off 1 + 2 n_b: {gap}"
spectra, _ = run_slice(
    ChiTable.from_arrays(
        nodes * scale[column],
        flat,
        flat[0],
        wavelength=wavelength,
        chi_em=flat_em,
    ),
    I0 * scale[column],
    True,
    durations[-1] / photon_energy,
    SEED - 3,
    wavelength,
)
with_bath = on_grid(np.full(layout["unique"].size, bath), layout)
z_bath = [z_squared_of(spectrum, with_bath, layout) for spectrum in spectra]
z_vacuum = [
    z_squared_of(spectrum, np.ones_like(with_bath), layout) for spectrum in spectra
]
band = CHI2_SIGMAS * np.sqrt(2 / np.size(z_bath))
print(
    f"emission alone: 2 n_b = {2 * closed_emitted:.3f}, moment equations within "
    f"{gap:.1e}; realisations mean z^2 = {np.mean(z_bath):.3f}, 1 within "
    f"+-{band:.3f} (against S = 1: {np.mean(z_vacuum):.0f})"
)
assert abs(np.mean(z_bath) - 1) < band, "the emission is off its bath"
assert np.mean(z_vacuum) - 1 > band, "the shells do not resolve the emission"

# %%
# The camera: the slices' :math:`S(k)` weighted by their photons. Cut each
# slice in two and the moment equations' :math:`S(k)` moves by the printed
# amount.

weighted = np.reshape(measured, (columns.size, TAUS.size, -1))
weighted = np.einsum("s,stk->tk", photons, weighted)
expected = np.einsum(
    "s,stk->tk", photons, np.reshape(predicted, (columns.size, TAUS.size, -1))
)
fine_moments, _, _, fine_photons, _ = slice_moments(refined_edges, medium, layout, k0)
fine = [
    [shells_of(e, layout) for e in moment_spectra(m, layout, k0)] for m in fine_moments
]
refined = np.einsum("s,stk->tk", fine_photons, np.array(fine))
print(
    f"{columns.size} slices to {fine_photons.size}: S(k) moves by at most "
    f"{np.max(np.abs(refined - expected)):.4f}"
)
band_k = (layout["k_shells"] >= LEVEL_BAND[0]) * (layout["k_shells"] <= LEVEL_BAND[1])
for tau, curve in zip(TAUS, weighted, strict=True):
    print(f"{tau * PS:4.0f} ps: S over the band, mean {curve[band_k].mean():.3f}")

# %%
# :math:`S(k)` at five of the paper's times: the realisations weighted by
# their photons, the moment equations weighted alike (black), and the lossless
# page's closed form at the paper's healing length (grey); the dotted line is
# Fig. 2(b)'s minimum past the first peak, read by eye. The level stays about
# 1, as the printed band means show, where the paper's measured :math:`S`
# reads 2.3 to 3 by eye (Fig. 2(b), shown on the lossless page): a level the paper
# accounts for with a background this page does not model. The run also
# leaves out the light the atoms scatter elastically from their random
# positions.

delta_n_lossless = 1 / (k0 * XI) ** 2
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
    lossless_curve = bogoliubov_structure_factor(
        layout["unique"], tau, k0, delta_n_lossless, L_CELL
    )
    ax.plot(
        layout["k_shells"] * PER_UM,
        shells_of(on_grid(lossless_curve, layout), layout),
        color="0.6",
        lw=REFERENCE_LINE_WIDTH,
        label="lossless page",
    )
    ax.set_title(f"{tau * PS:.0f} ps")
    ax.set_xlabel(r"$k$ (µm$^{-1}$)")
for row, eye in zip(np.searchsorted(TAUS, MINIMA_TAUS), MINIMA_BY_EYE, strict=True):
    axes[row].axvline(eye * PER_UM, color="0.6", ls=":", label="Fig. 2(b), by eye")
axes[0].set_ylabel(r"$S(k)$")
axes[0].legend(*axes[-1].get_legend_handles_labels(), loc="upper left", handlelength=1)
_figures.letter_panels(axes)
plt.show()
