r"""
Sonic horizon in a polariton fluid
==================================

A fluid that flows from slower to faster than its own speed of sound has a
sonic horizon where the two speeds meet: sound waves downstream of it are swept
away and cannot come back, as light cannot leave a black hole. This page makes
one in a polariton fluid the way the LKB group does, after
`Falque et al. <https://arxiv.org/abs/2311.01392>`_ [F],
Phys. Rev. Lett. **135**, 023401 (2025), from the work of K. Falque's thesis
(`Sorbonne Université, 2025 <https://theses.hal.science/tel-05238306>`_).

**Only the pump's phase changes.** Its intensity is uniform over a flat top,
and its phase :math:`\theta_p(x)` has a gradient that steps from
:math:`k_u = 0.11` to :math:`k_d = 0.63\,\mathrm{µm^{-1}}` over
:math:`w_H = 20` µm, the tanh of [F] Eq. (6). The fluid takes the pump's
wavevector, so it flows at :math:`v = \hbar k_p / m^*`, and the wavevector also
sets its density, through the detuning :math:`\delta(k_p) = \omega_p -
\omega_{LP}(k_p)` of the pump from the lower polariton. Upstream the detuning is
above the bistability threshold :math:`\sqrt{3}\gamma/2` ([F] Sec. I) and the
pump holds the fluid on the upper branch of its hysteresis loop; downstream the
kinetic energy has used the detuning up, and the same pump holds a third of the
density. Faster and thinner, the flow turns supersonic. To reach the upper branch
the pump first rises past the loop's jump, then comes down to its working point.

**The dark exciton reservoir** is that of ddGPE, the LKB group's own code
(`its constants <https://github.com/Quantum-Optics-LKB/ddGPE/blob/1b880dfa17ce7fc0dfc71bd5aba5be6bc5beb840/examples/physical_constants.py#L10-L20>`_).
Both fields feed it at :math:`\gamma_{in} = \beta X_0^2 \gamma_X`, a loss of
each, with :math:`\beta = 0.49` its target share of the blueshift and
:math:`X_0^2` the exciton fraction; it decays at the exciton's rate
:math:`\gamma_r = \gamma_X` and shifts the exciton by :math:`g n_R`. The cavity
decays at the rate that keeps the polariton's at [F]'s 80 µeV. The reservoir
shifts the polaritons without following their sound waves, so the sound speed
is :math:`c_s = \sqrt{\hbar g n / m^*}` of the coherent density alone ([F]
Sec. I, Eq. (3)), and the reservoir's share of the blueshift lowers it.

**The check** is the uniform steady state of the three equations ``DDGPE``
integrates: an exciton density :math:`n_X` at pump wavevector :math:`k` holds
the reservoir :math:`n_R = (\gamma_{in}/\gamma_r)(n_X + n_C)`, a quadratic in
:math:`n_R` since :math:`n_C` depends on it, and needs
:math:`|F|^2 = n_X\,|a\,(g n_X + g n_R) + b|^2`, with :math:`a` and :math:`b`
from the exciton and cavity detunings, the Rabi coupling and the decays
(``response`` below). Its largest root at the working :math:`|F|^2` is printed
against the simulated densities 60 µm up and down the flow, with the sound
speed it gives.

**The reservoir is slow**: it settles over :math:`1/\gamma_r`, hundreds of ps,
where the fluid takes tens. So after the ramp the reservoir is put, every
5 ps for 100 ps, at the balance of its own equation,
:math:`\gamma_r n_R = \gamma_{in}(n_X + n_C)` with the fields of the moment;
then it is left free for 200 ps, and both densities have to end on the closed form.

**The excitation spectra** are those of [F] Fig. 2(c) to (f), which a weak
probe laser scans in wavevector and frequency ([F] Sec. III): the light it
transmits peaks on the positive-norm Bogoliubov branch, and four-wave mixing
with the pump lights the negative-norm, or ghost, branch at the mirror
wavevector. Here one weak kick of the stationary cavity field does the whole
scan: plane waves on the cut's wavevectors on one side of the pump's, then on
the other, in a batch of two beside an unkicked copy. The light they
leave rings down at the losses, and its Fourier transform over 50 µm up and
down the flow and over 200 ps is the spectrum. Over it is the closed form: the
two fields linearised about the uniform steady state at :math:`k_p \pm \delta k`,
the reservoir held, which a parabolic lower polariton reduces to [F] Eq. (7),
:math:`\omega_B^\pm = -i\gamma/2 + v\,\delta k \pm \sqrt{(\hbar\delta k^2/2m^*
- \delta(k_p) + 2gn + g_r n_r)^2 - (gn)^2}`, Doppler term, detuning and losses
in. The simulated positive-norm branch is asserted against the linearised one,
column by column and in the slope of its part odd in :math:`\delta k`.

The sample is [F]'s where it gives a number (linewidth, detuning, wavevectors,
photon fraction), ddGPE's for the reservoir and ``examples/ddgpe.py``'s
elsewhere. The last line printed sets the reservoir's share of the blueshift
against ddGPE's target and the 1.84 [F] measured on their sample.
"""

import _figures
import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from NLSE import DDGPE, Splitting
from scipy.optimize import brentq

matplotlib.style.use(_figures.STYLE)

# %%
# The sample and the pump. [F] is https://arxiv.org/abs/2311.01392v2; [G] is
# https://theses.hal.science/tel-05677012, whose units DDGPE takes (Table 2.1);
# [D] is ddGPE, https://github.com/Quantum-Optics-LKB/ddGPE/blob/1b880dfa17ce7fc0dfc71bd5aba5be6bc5beb840/examples/physical_constants.py#L10-L20

HBAR = 0.6582  # meV ps, https://physics.nist.gov/cgi-bin/cuu/Value?hbarev
RABI = 5.07 / HBAR  # rad/ps, Rabi splitting, [G] Table 3.1 (examples/ddgpe.py)
OMEGA_EXC = 1484.44 / HBAR  # rad/ps, exciton energy, [G] Table 3.1
K_Z = 27.0  # 1/um, cavity's longitudinal wavevector, [G] Eq. (1.10)-(1.11)
G = 0.01 / HBAR  # rad um^2/ps, exciton interaction, [G] Table 2.1
PHOTON_FRACTION = 0.51  # cavity share of the lower polariton, [F] App. B.2
GAMMA = 0.080 / HBAR  # 1/ps, polariton decay rate at k = 0 (80 ueV), [F] App. B.1
GAMMA_EXC = 0.0015 / HBAR  # 1/ps, exciton decay rate (1.5 ueV), [D] line 10
BETA = 0.49  # reservoir over coherent blueshift, k = 0 polariton, [D] line 17
DETUNING = 0.2 / HBAR  # rad/ps, pump above the k = 0 lower polariton, [F] Sec. IV.A
K_UP = 0.11  # 1/um, pump wavevector upstream, [F] App. B.2
K_DOWN = 0.63  # 1/um, pump wavevector downstream, [F] App. B.2
HORIZON_WIDTH = 20.0  # um, w_H of the tanh profile, [F] Eq. (6) and Sec. IV.A
X_HORIZON = 0.0  # um, centre x_H of the tanh profile
PAPER_MASS = 7.0e-35  # kg, effective polariton mass, [F] Sec. III
PAPER_SOUND_SPEED = 0.40  # um/ps, upstream, [F] Sec. IV.A
PAPER_RESERVOIR_SHARE = 1.84  # g_r n_r / g n, [F] App. B.1, Eq. (B3)
HBAR_SI = 1.054571817e-34  # J s, https://physics.nist.gov/cgi-bin/cuu/Value?hbar
M2_PER_UM2 = 1e-12
S_PER_PS = 1e-12

# Cavity energy giving PHOTON_FRACTION at k = 0: the Hopfield coefficient
# C^2 = (1 + d / sqrt(d^2 + RABI^2)) / 2, d = OMEGA_EXC - OMEGA_CAV, solved for d.
HOPFIELD_S = 2 * PHOTON_FRACTION - 1
OMEGA_CAV = OMEGA_EXC - RABI * HOPFIELD_S / np.sqrt(1 - HOPFIELD_S**2)  # rad/ps
EXCITON_FRACTION = 1 - PHOTON_FRACTION
# ddGPE's dark reservoir: fed from both fields at GAMMA_IN ([D] line 20), decaying
# at the exciton's own rate and shifting the exciton by its own G (ddGPE's
# ddgpe2d.py line 72 and kernels.py line 80, at the commit of [D]).
GAMMA_IN = BETA * EXCITON_FRACTION * GAMMA_EXC  # 1/ps
GAMMA_R = GAMMA_EXC  # 1/ps
G_R = G  # rad um^2/ps
# Cavity rate keeping the k = 0 polariton's decay at GAMMA, its Hopfield-weighted
# losses X^2 GAMMA_EXC + C^2 GAMMA_CAV + GAMMA_IN; printed below from the 2x2 problem.
GAMMA_CAV = (GAMMA - GAMMA_IN - EXCITON_FRACTION * GAMMA_EXC) / PHOTON_FRACTION
# hbar / m* of the lower polariton, its curvature at k = 0: C^2 OMEGA_CAV / K_Z^2.
HBAR_OVER_MASS = PHOTON_FRACTION * OMEGA_CAV / K_Z**2  # um^2/ps

# The grid: the pump fills a flat top, the fluid decays outside it, so the
# periodic window has no flow to join up.
WINDOW = (256.0, 128.0)  # um, along x (the flow) and y
NX, NY = 512, 128
PUMP_HALF_LENGTH = 100.0  # um, flat top along x
PUMP_HALF_WIDTH = 50.0  # um, flat top along y
PUMP_ORDER = 10  # super-Gaussian exponent, exp(-(x / L)^(2 ORDER))
X_PROBE = 60.0  # um, the probes sit this far up and down the flow from x_H
# um, the cut is plotted this far from x_H: past it, the pump's edges.
PLOT_HALF_SPAN = 85.0
# The closed form's loop is sampled up to SCAN_SPAN times the exciton density
# whose blueshift G X^2 n_x alone is DETUNING, finely enough to bracket its roots.
SCAN_SPAN = 2.0
SCAN_POINTS = 20_000

# The pump's history: up past the bistability threshold, so the upstream fluid
# jumps to the upper branch, then down to its working point on that branch.
# ps, under the split-step accuracy limit the solver reports here, 1.27e-2 ps;
# halving it moved the densities below by 2e-4 (M3 Max, MLX).
DELTA_T = 0.01
CHUNK = 5.0  # ps between two looks at the field
T_UP = 100.0  # ps, rise to the peak
T_DOWN = 100.0  # ps, fall to the working intensity
# ps, held there with the reservoir put in balance every CHUNK: by its end both
# densities change by less than 4e-3 per CHUNK (M3 Max, MLX).
T_SETTLE = 100.0
T_HOLD = 200.0  # ps, then held with the reservoir free
# Relative, simulated over closed-form densities at the probes; the run reads
# 8e-4 at most (M3 Max, MLX, 2026-12-04).
STEADY_TOLERANCE = 5e-3
PEAK_OVER_JUMP = 1.4  # peak |F|^2 over the jump up's threshold, reservoir empty
WORKING_OVER_TURN = 2.3  # working |F|^2 over the steady loop's upper turning point

# The excitation spectra, [F] Fig. 2(c)-(f): one weak kick of the stationary
# cavity field, every wavevector on one side of the pump's at once, then the free
# ring-down; [F] Sec. III scans a probe laser in k and frequency instead.
KICK = 1e-2  # kick over the stationary cavity field; its second order is 1e-4
CUT_LENGTH = 50.0  # um, each spectrum's cut along x, centred on a probe
CUT_DK = 2 * np.pi / CUT_LENGTH  # 1/um, the cut's wavevector step and resolution
KICK_WAVES = 20  # plane waves per side, at j CUT_DK for j = 1..KICK_WAVES
KICK_SEED = 1  # their random phases, which spread the kick over the cut
SIDES = (1, -1)  # the kicks' sides of the pump's wavevector: above, then below
BAND_HALF_WIDTH = 40.0  # um, the field is averaged over |y| below it: k_y = 0
T_RING = 200.0  # ps, ring-down recorded; the frequency resolution is 1 / T_RING
SAMPLE_EVERY = 25  # steps between samples: Nyquist 2 THz, past the upper polariton
TIME_PAD = 4  # zero padding of the record in time, for a smoother picture
GHZ_PER_INV_PS = 1e3  # GHz per 1/ps
GHZ_PER_RAD_PS = GHZ_PER_INV_PS / (2 * np.pi)  # GHz per rad/ps
RIDGE_SPAN = RABI / 2 * GHZ_PER_RAD_PS  # GHz, ridges sought below the upper polariton
COLOUR_FLOOR = 1e-3  # colour scale's floor, relative to each column's peak
PAPER_DK_XI = 5.0  # [F] Fig. 2(c)-(f): delta k xi spans +-5
PAPER_F_SPAN = 200.0  # GHz, [F] Fig. 2(c)-(f): f - f_pump spans +-200 GHz
BRANCHES = 2  # lower-polariton Bogoliubov branches: ghost and positive norm
REGIONS = ("upstream", "downstream")  # the two probes, at -+X_PROBE
CURVE_POINTS = 401  # samples of each closed-form curve across a panel
SPECTRA_FIGSIZE = (_figures.WIDE_COLUMN, 2.6)  # in, the two spectra side by side


def lower_polariton(k):
    """Return the lower-polariton frequency the solver's two branches give.

    Args:
        k (float or np.ndarray): Wavevector in 1/um.

    Returns:
        float or np.ndarray: Frequency in rad/ps.
    """
    cavity = cavity_frequency(k)
    return (OMEGA_EXC + cavity) / 2 - np.sqrt((OMEGA_EXC - cavity) ** 2 + RABI**2) / 2


def cavity_frequency(k):
    """Return the cavity's frequency at wavevector k, [G] Eq. (1.10)-(1.11).

    Args:
        k (float or np.ndarray): Wavevector in 1/um.

    Returns:
        float or np.ndarray: Frequency in rad/ps.
    """
    return OMEGA_CAV * np.sqrt(1 + k**2 / K_Z**2)


def exciton_detuning(omega_pump):
    """Return the exciton's complex detuning from the pump, half its losses as -i.

    Args:
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        complex: Detuning in rad/ps.
    """
    # A field decays at half its density's rate: docs, "The DDGPE class".
    return OMEGA_EXC - omega_pump - 0.5j * (GAMMA_EXC + GAMMA_IN)


def cavity_detuning(k, omega_pump):
    """Return the cavity's complex detuning from the pump at k, half its losses as -i.

    Args:
        k (float or np.ndarray): Wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        complex or np.ndarray: Detuning in rad/ps.
    """
    # A field decays at half its density's rate: docs, "The DDGPE class".
    return cavity_frequency(k) - omega_pump - 0.5j * (GAMMA_CAV + GAMMA_IN)


def pump_wavevector(x):
    """Return the pump's local wavevector, the tanh of [F] Eq. (6).

    Args:
        x (np.ndarray): Position along the flow in um.

    Returns:
        np.ndarray: Wavevector in 1/um, K_UP upstream and K_DOWN downstream.
    """
    step = np.tanh((x - X_HORIZON) / HORIZON_WIDTH)
    return (K_DOWN - K_UP) / 2 * step + (K_DOWN + K_UP) / 2


def pump_phase(x):
    """Return the pump's phase, the integral of pump_wavevector over x.

    Args:
        x (np.ndarray): Position along the flow in um.

    Returns:
        np.ndarray: Phase in rad.
    """
    bend = HORIZON_WIDTH * np.log(np.cosh((x - X_HORIZON) / HORIZON_WIDTH))
    return (K_DOWN - K_UP) / 2 * bend + (K_DOWN + K_UP) / 2 * x


def polariton_decay():
    """Return the k = 0 lower polariton's decay rate, from the linear 2x2 problem.

    Returns:
        float: Decay rate in 1/ps, -2 Im of the lower eigenfrequency.
    """
    matrix = [
        [exciton_detuning(0.0), RABI / 2],
        [RABI / 2, cavity_detuning(0.0, 0.0)],
    ]
    eigenvalues = np.linalg.eigvals(matrix)
    return -2 * eigenvalues[np.argmin(eigenvalues.real)].imag


def response(k, omega_pump):
    """Return (a, b) of the uniform steady state, F = (a (G n_x + G_R n_r) + b) psi_x.

    From the solver's stationary equations at wavevector k (docs, "The DDGPE
    class"), each field losing its own rate and GAMMA_IN:
    psi_c = -(2 / RABI)(d_x + G n_x + G_R n_r) psi_x and
    F = -d_c psi_c - (RABI / 2) psi_x, with d_x and d_c complex.

    Args:
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        tuple: Two complex numbers, a, unitless, and b, in rad/ps.
    """
    d_x = exciton_detuning(omega_pump)
    d_c = cavity_detuning(k, omega_pump)
    a = 2 / RABI * d_c
    return a, a * d_x - RABI / 2


def reservoir_density(n_x, omega_pump):
    """Return the steady reservoir density, GAMMA_IN / GAMMA_R (n_x + n_c).

    n_c = (2 / RABI)^2 |D + G_R n_r - i w|^2 n_x, D = OMEGA_EXC - omega_pump
    + G n_x, w the exciton's half width, makes it a quadratic in n_r,
    q G_R^2 n_r^2 + (2 q G_R D - 1) n_r + kappa n_x + q (D^2 + w^2) = 0 with
    kappa = GAMMA_IN / GAMMA_R and q = kappa n_x (2 / RABI)^2: its smaller
    root, the one that vanishes with kappa. The exciton has no dispersion, so
    it does not depend on k.

    Args:
        n_x (float or np.ndarray): Exciton density in 1/um^2.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float or np.ndarray: Reservoir density in 1/um^2; NaN where no
            reservoir balances n_x, the quadratic having no real root.
    """
    kappa = GAMMA_IN / GAMMA_R
    q = kappa * n_x * (2 / RABI) ** 2
    shift = OMEGA_EXC - omega_pump + G * n_x
    half_width = (GAMMA_EXC + GAMMA_IN) / 2
    a = q * G_R**2
    b = 2 * q * G_R * shift - 1
    c = kappa * n_x + q * (shift**2 + half_width**2)
    return 2 * c / (-b + np.sqrt(b**2 - 4 * a * c))


def pump_intensity(n_x, n_r, k, omega_pump):
    """Return |F|^2 that holds an exciton density n_x uniformly at wavevector k.

    Args:
        n_x (float or np.ndarray): Exciton density in 1/um^2.
        n_r (float or np.ndarray): Reservoir density in 1/um^2, held fixed.
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float or np.ndarray: |F|^2 in 1/(um^2 ps^2).
    """
    a, b = response(k, omega_pump)
    return n_x * np.abs(a * (G * n_x + G_R * n_r) + b) ** 2


def steady_intensity(n_x, k, omega_pump):
    """Return pump_intensity with the reservoir at its steady density too.

    Args:
        n_x (float or np.ndarray): Exciton density in 1/um^2.
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float or np.ndarray: |F|^2 in 1/(um^2 ps^2).
    """
    return pump_intensity(n_x, reservoir_density(n_x, omega_pump), k, omega_pump)


def density_scan():
    """Return the exciton densities the closed form's loops are sampled at.

    Returns:
        np.ndarray: Densities in 1/um^2, above 0.
    """
    top = SCAN_SPAN * DETUNING / (G * EXCITON_FRACTION)
    return np.linspace(0, top, SCAN_POINTS + 1)[1:]


def turning_points(densities, loop):
    """Return the exciton densities where d|F|^2/dn_x = 0: the bistable loop's ends.

    Args:
        densities (np.ndarray): Exciton densities in 1/um^2, ascending.
        loop (np.ndarray): The |F|^2 that holds each.

    Returns:
        np.ndarray: The densities in 1/um^2 to the scan's resolution, ascending:
            two where the loop is bistable, none where it is not.
    """
    turns = np.diff(np.sign(np.diff(loop)))
    return densities[1:][np.flatnonzero(np.isfinite(turns) & (turns != 0))]


def upper_branch(intensity, k, omega_pump):
    """Return the largest uniform exciton density a pump |F|^2 holds at k.

    Args:
        intensity (float): |F|^2 in 1/(um^2 ps^2).
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float: Exciton density in 1/um^2.

    Raises:
        ValueError: If the scan holds no density at that intensity.
    """
    densities = density_scan()
    above = steady_intensity(densities, k, omega_pump) > intensity
    roots = np.flatnonzero(np.diff(above))
    if roots.size == 0:
        raise ValueError(f"no density up to {densities[-1]:.3g}/um^2 holds {intensity}")
    i = roots[-1]
    return brentq(
        lambda n: steady_intensity(n, k, omega_pump) - intensity,
        densities[i],
        densities[i + 1],
    )


def sound_speed(n_x):
    """Return the lower polariton's sound speed, sqrt(hbar g n / m*) of [F] Sec. I.

    The polariton interaction energy is G X^2 n_x, X^2 the exciton fraction.
    The reservoir's shift is not in it: in [F] Eq. (3) it shifts the detuning.

    Args:
        n_x (np.ndarray): Exciton density in 1/um^2.

    Returns:
        np.ndarray: Sound speed in um/ps.
    """
    return np.sqrt(HBAR_OVER_MASS * G * EXCITON_FRACTION * n_x)


def flow_velocity(cavity, dx):
    """Return the flow velocity (hbar / m*) d(theta)/dx of [F] Sec. III.

    Args:
        cavity (np.ndarray): Cavity field along x.
        dx (float): Grid step in um.

    Returns:
        np.ndarray: Velocity in um/ps.
    """
    return HBAR_OVER_MASS * np.gradient(np.unwrap(np.angle(cavity)), dx)


def crossing(x, v, c):
    """Return where v - c changes sign from negative to positive, interpolated.

    Args:
        x (np.ndarray): Positions in um.
        v (np.ndarray): Flow velocity in um/ps.
        c (np.ndarray): Sound speed in um/ps.

    Returns:
        float: Horizon position in um.

    Raises:
        ValueError: If the flow never turns supersonic.
    """
    mach = v - c
    up = np.flatnonzero((mach[:-1] < 0) & (mach[1:] >= 0))
    if up.size == 0:
        raise ValueError("the flow never turns supersonic: no horizon")
    i = up[0]
    return x[i] - mach[i] * (x[i + 1] - x[i]) / (mach[i + 1] - mach[i])


def envelope(times, peak):
    """Return the pump's amplitude over time, relative to its working value.

    Args:
        times (np.ndarray): Step midpoints in ps.
        peak (float): Peak amplitude over the working one.

    Returns:
        np.ndarray: complex64 amplitudes, sin^2 up, cos^2 down, then 1.
    """
    rise = peak * np.sin(np.pi / 2 * np.clip(times / T_UP, 0, 1)) ** 2
    fall_phase = np.clip((times - T_UP) / T_DOWN, 0, 1)
    fall = 1 + (peak - 1) * np.cos(np.pi / 2 * fall_phase) ** 2
    return np.where(times < T_UP, rise, fall).astype(np.complex64)


def balanced_reservoir(field):
    """Return the reservoir in balance with a field: GAMMA_IN / GAMMA_R (n_x + n_c).

    Args:
        field (np.ndarray): Exciton and cavity fields, (2, NY, NX).

    Returns:
        np.ndarray: float32 reservoir density in 1/um^2, (NY, NX).
    """
    return (GAMMA_IN / GAMMA_R * np.sum(np.abs(field) ** 2, axis=0)).astype(np.float32)


def evolve(simu, pump, amplitude, probes, settle):
    """Run the pump's history chunk by chunk, sampling the densities at the probes.

    Args:
        simu (DDGPE): The solver.
        pump (np.ndarray): Spatial pump profile, complex64.
        amplitude (np.ndarray): Temporal profile, one sample per step.
        probes (tuple): (row, columns) of the points to sample.
        settle (range): Steps at which a chunk that starts there puts the
            reservoir in balance with the field first.

    Returns:
        tuple: The final field (2, NY, NX), and the exciton and reservoir
            densities at the probes after each chunk, (chunks, 2, probes).
    """
    field = np.zeros((2, NY, NX), dtype=np.complex64)
    no_probe = np.zeros_like(pump)
    steps = round(CHUNK / DELTA_T)
    samples = []
    for start in range(0, amplitude.size, steps):
        if start in settle:
            simu.reservoir = balanced_reservoir(field)
        part = amplitude[start : start + steps]
        field = simu.out_field(
            field,
            CHUNK,
            None,
            delta_z=DELTA_T,
            splitting=Splitting.STRANG,
            verbose=False,
            callback_args=[(pump, part, no_probe, np.zeros_like(part))],
        )
        field = simu.to_numpy(field)
        samples.append((np.abs(field[0][probes]) ** 2, simu.reservoir[probes]))
    return field, np.array(samples)


def pump_profile(simu, amplitude):
    """Return the pump: a flat top along x and y, with the phase of [F] Eq. (6).

    Args:
        simu (DDGPE): The solver, for its grid.
        amplitude (float): Working amplitude |F| in 1/(um ps).

    Returns:
        np.ndarray: complex64 pump, (NY, NX).
    """
    top = np.exp(
        -((simu.XX / PUMP_HALF_LENGTH) ** (2 * PUMP_ORDER))
        - (simu.YY / PUMP_HALF_WIDTH) ** (2 * PUMP_ORDER)
    )
    return (amplitude * top * np.exp(1j * pump_phase(simu.XX))).astype(np.complex64)


def bogoliubov_branches(dk, k, n_x, n_r, omega_pump):
    """Return the lower-polariton Bogoliubov branches of the uniform steady state.

    The two fields linearised about the state pumped at k, reservoir held:
    a 4x4 problem on (u_x, u_c, v_x, v_c) at k +- dk, in the pump's frame. Its
    upper-polariton pair sits near +-RABI; the two eigenvalues nearest 0 are the
    lower polariton's.

    Args:
        dk (np.ndarray): Wavevector from the pump's, in 1/um.
        k (float): Pump wavevector in 1/um.
        n_x (float): Exciton density in 1/um^2.
        n_r (float): Reservoir density in 1/um^2.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        np.ndarray: complex frequencies in rad/ps, (dk.size, 2): the
            negative-norm (ghost) branch, then the positive-norm one.
    """
    zero = np.zeros(np.shape(dk), dtype=complex)
    # G |psi_x|^2 psi_x linearised: 2 G n_x on u_x and G n_x from v_x;
    # RABI / 2 couples the fields as in response.
    u_x = zero + exciton_detuning(omega_pump) + 2 * G * n_x + G_R * n_r
    pair, rabi = zero + G * n_x, zero + RABI / 2
    u_c = cavity_detuning(k + dk, omega_pump)
    v_c = -np.conj(cavity_detuning(k - dk, omega_pump))
    matrix = np.stack(
        [
            np.stack([u_x, rabi, pair, zero], axis=-1),
            np.stack([rabi, u_c, zero, zero], axis=-1),
            np.stack([-pair, zero, -np.conj(u_x), -rabi], axis=-1),
            np.stack([zero, zero, -rabi, v_c], axis=-1),
        ],
        axis=-2,
    )
    eigenvalues = np.linalg.eigvals(matrix)
    nearest = np.argsort(np.abs(eigenvalues.real), axis=-1)[..., :BRANCHES]
    lower = np.take_along_axis(eigenvalues, nearest, axis=-1)
    return np.take_along_axis(lower, np.argsort(lower.real, axis=-1), axis=-1)


def paper_branches(dk, k, n_x, n_r, omega_pump):
    """Return [F] Eq. (7), the branches of a parabolic lower polariton.

    omega = -i gamma / 2 + v dk +- sqrt((hbar dk^2 / 2m* - delta + 2gn + g_r n_r)^2
    - (gn)^2), with gn = G X^2 n_x, g_r n_r = G_R X^2 n_R, v = hbar k / m* and
    delta the pump's detuning from the lower polariton at k.

    Args:
        dk (np.ndarray): Wavevector from the pump's, in 1/um.
        k (float): Pump wavevector in 1/um.
        n_x (float): Exciton density in 1/um^2.
        n_r (float): Reservoir density in 1/um^2.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        np.ndarray: complex frequencies in rad/ps, (dk.size, 2), ghost first.
    """
    gn = G * EXCITON_FRACTION * n_x
    delta = omega_pump - lower_polariton(k)
    shift = HBAR_OVER_MASS * dk**2 / 2 - delta + 2 * gn  # [F] Eq. (7)
    root = np.sqrt((shift + G_R * EXCITON_FRACTION * n_r) ** 2 - gn**2 + 0j)
    centre = HBAR_OVER_MASS * k * dk - 0.5j * GAMMA  # [F] Eq. (7)
    return np.stack([centre - root, centre + root], axis=-1)


def healing_length(k, n_x, n_r, omega_pump):
    """Return [F] Eq. (A7), xi = hbar / sqrt(m* (2gn + g_r n_r - delta)).

    Args:
        k (float): Pump wavevector in 1/um.
        n_x (float): Exciton density in 1/um^2.
        n_r (float): Reservoir density in 1/um^2.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float: Healing length in um.
    """
    blueshift = EXCITON_FRACTION * (2 * G * n_x + G_R * n_r)  # [F] Eq. (A7)
    return np.sqrt(HBAR_OVER_MASS / (blueshift - (omega_pump - lower_polariton(k))))


def kicked(x, field):
    """Return the batch to ring down: kicked above the pump's k, below, not at all.

    Each kick is KICK times the stationary cavity field times KICK_WAVES plane
    waves of random phases, all on one side of the pump's wavevector.

    Args:
        x (np.ndarray): Positions along the flow in um.
        field (np.ndarray): Stationary exciton and cavity fields, (2, NY, NX).

    Returns:
        np.ndarray: complex64 fields, (len(SIDES) + 1, 2, NY, NX), the
            unkicked field last.
    """
    rng = np.random.default_rng(KICK_SEED)
    waves = CUT_DK * np.arange(1, KICK_WAVES + 1)[:, None]
    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, waves.shape))
    members = []
    for side in SIDES:
        comb = np.sum(phases * np.exp(1j * side * waves * x), axis=0)
        kick = np.zeros_like(field)
        kick[1] = KICK / np.sqrt(KICK_WAVES) * field[1] * comb
        members.append(field + kick)
    return np.stack([*members, field]).astype(np.complex64)


def band_rows(y):
    """Return the rows within BAND_HALF_WIDTH of the axis, as a slice.

    Args:
        y (np.ndarray): Positions across the flow in um.

    Returns:
        slice: The rows averaged over, which keeps k_y = 0.
    """
    band = np.flatnonzero(np.abs(y) <= BAND_HALF_WIDTH)
    return slice(band[0], band[-1] + 1)


def record(simu, A, t, i, every, rows, samples):
    """Store the cavity field averaged over rows, every few steps.

    Args:
        simu (DDGPE): The solver.
        A: The fields on the device, (members, 2, NY, NX).
        t (float): Time in ps.
        i (int): Step count.
        every (int): Steps between two samples.
        rows (slice): Rows averaged over.
        samples (np.ndarray): Filled in place, (samples, members, NX).
    """
    if i % every == 0:
        samples[i // every] = simu.to_numpy(A[..., 1, rows, :].mean(axis=-2))


def ring_down(simu, batch, pump, rows):
    """Record the batch's free ring-down for T_RING, the pump held.

    Args:
        simu (DDGPE): The solver, its reservoir as the run left it.
        batch (np.ndarray): complex64 fields, (members, 2, NY, NX).
        pump (np.ndarray): Spatial pump profile, complex64.
        rows (slice): Rows the cavity field is averaged over.

    Returns:
        np.ndarray: Samples of the averaged cavity field,
            (T_RING / (SAMPLE_EVERY DELTA_T), members, NX).
    """
    steps = round(T_RING / DELTA_T)
    held = np.ones(steps, dtype=np.complex64)
    samples = np.zeros(
        (-(-steps // SAMPLE_EVERY), batch.shape[0], NX), dtype=np.complex64
    )
    simu.out_field(
        batch,
        T_RING,
        None,
        delta_z=DELTA_T,
        splitting=Splitting.STRANG,
        verbose=False,
        callback=record,
        callback_args=[
            (pump, held, np.zeros_like(pump), np.zeros_like(held)),
            (SAMPLE_EVERY, rows, samples),
        ],
    )
    return samples


def spectrum(x, dx, samples, start, reference, centre):
    """Return the excitation spectrum of the cut centred on x = centre.

    The unkicked member is subtracted and the stationary phase taken off, so
    dk falls on the cut's grid; a rectangular window in x, a half cos^2 in time.

    Args:
        x (np.ndarray): Positions along the flow in um.
        dx (float): Grid step along x in um.
        samples (np.ndarray): Ring-down of the batch, (times, members, NX).
        start (np.ndarray): The batch at the kick, averaged as samples, (members, NX).
        reference (np.ndarray): Stationary cavity field averaged as samples, (NX,).
        centre (float): Centre of the cut in um.

    Returns:
        tuple: dk in 1/um, f - f_pump in GHz, the kicked members' transforms
            (f.size, len(SIDES), dk.size), and the kicks' own (len(SIDES),
            dk.size); both axes in increasing order.
    """
    first = np.searchsorted(x, centre - CUT_LENGTH / 2)
    cut = slice(first, first + round(CUT_LENGTH / dx))
    phase = np.exp(-1j * np.angle(reference[cut]))
    kicks = len(SIDES)
    response = (samples[:, :kicks, cut] - samples[:, kicks:, cut]) * phase
    kick = (start[:kicks, cut] - start[kicks:, cut]) * phase
    times = samples.shape[0]
    # cos^2 from 1 at the kick down to 0 at T_RING: a quarter period.
    taper = np.cos(np.pi / 2 * np.arange(times) / times)[:, None, None] ** 2
    along_x = np.fft.fft(response * taper, axis=-1)
    transform = np.fft.ifft(along_x, TIME_PAD * times, axis=0)
    points = kick.shape[-1]
    dk = CUT_DK * np.fft.fftshift(np.fft.fftfreq(points, 1 / points))
    f = np.fft.fftshift(np.fft.fftfreq(TIME_PAD * times, SAMPLE_EVERY * DELTA_T))
    return (
        dk,
        f * GHZ_PER_INV_PS,
        np.fft.fftshift(transform, axes=(0, -1)),
        np.fft.fftshift(np.fft.fft(kick, axis=-1), axes=-1),
    )


def column_scaled(transform):
    """Return the kicked members' powers, each over its own column peak, averaged.

    The ghost, which a kick lights mostly through the idler on the other side,
    then shows as bright as the line the kick drives: summed as they are, it
    would sink under the colour scale's floor downstream.

    Args:
        transform (np.ndarray): Members' transforms, (f, members, dk).

    Returns:
        np.ndarray: Relative power, (f, dk).
    """
    power = np.abs(transform) ** 2
    return np.mean(power / power.max(axis=0), axis=1)


def positive_ridge(f, transform, kick, dk):
    """Return the positive-norm branch's frequency in each column.

    Each column is read in the member kicked there. The response over the kick
    is a sum of lines whose real parts carry the sign of their branch's norm,
    so its largest positive real part, short of the upper polariton, lies on
    the positive-norm branch.

    Args:
        f (np.ndarray): f - f_pump in GHz.
        transform (np.ndarray): Kicked members' transforms, (f.size, 2, dk.size).
        kick (np.ndarray): The kicks' own transforms, (2, dk.size).
        dk (np.ndarray): Wavevector from the pump's in 1/um, kicked columns only.

    Returns:
        np.ndarray: Frequencies in GHz, (dk.size,).
    """
    above = dk > 0  # SIDES: the first member is kicked above the pump's k
    own = np.where(above, transform[:, 0] / kick[0], transform[:, 1] / kick[1])
    signed = np.where(np.abs(f)[:, None] < RIDGE_SPAN, own.real, -np.inf)
    return f[np.argmax(signed, axis=0)]


def odd_slope(dk, f):
    """Return the least-squares slope of a branch's part odd in dk.

    For [F] Eq. (7) it is the flow's v = hbar k / m*; for the lower polariton,
    flatter than a parabola, it is less.

    Args:
        dk (np.ndarray): Wavevectors in 1/um, symmetric about 0, without 0.
        f (np.ndarray): The branch there, in GHz.

    Returns:
        float: Slope in um/ps.
    """
    odd = (f - f[::-1]) / 2 / GHZ_PER_RAD_PS
    return np.sum(dk * odd) / np.sum(dk**2)


def closed_curves(state, xi):
    """Return the closed forms' branches across the panel.

    Args:
        state (tuple): (k, n_x, n_r, omega_pump) of the uniform steady state.
        xi (float): Healing length in um.

    Returns:
        tuple: dk in 1/um, then the linearised and [F] Eq. (7) branches in GHz,
            each (dk.size, 2), ghost first.
    """
    dk = np.linspace(-PAPER_DK_XI, PAPER_DK_XI, CURVE_POINTS) / xi
    exact = bogoliubov_branches(dk, *state).real * GHZ_PER_RAD_PS
    return dk, exact, paper_branches(dk, *state).real * GHZ_PER_RAD_PS


def draw_spectrum(ax, dk_xi, f, image, curves):
    """Draw a spectrum on [F] Fig. 2(c)-(f)'s axes, the closed forms over it.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        dk_xi (np.ndarray): The spectrum's columns, dk xi.
        f (np.ndarray): f - f_pump in GHz.
        image (np.ndarray): Relative power, (f.size, dk_xi.size).
        curves (tuple): closed_curves's output, its dk times xi.

    Returns:
        matplotlib.collections.QuadMesh: The spectrum, for the colour bar.
    """
    image = np.where(dk_xi == 0, np.nan, image)  # the kicks leave dk = 0 alone
    mesh = ax.pcolormesh(
        dk_xi, f, image, shading="nearest", norm="log", vmin=COLOUR_FLOOR, vmax=1
    )
    line, exact, parabolic = curves
    ax.plot(line, exact[:, 1], "k--", label="linearised, closed form")
    ax.plot(line, exact[:, 0], "k--")
    ax.plot(line, parabolic[:, 1], ":", c="0.5", label="[F] Eq. (7)")
    ax.plot(line, parabolic[:, 0], ":", c="0.5")
    ax.set(xlabel=r"$\delta k\,\xi$", xlim=(-PAPER_DK_XI, PAPER_DK_XI))
    ax.set_ylim(-PAPER_F_SPAN, PAPER_F_SPAN)
    return mesh


def on_screen_gap(exact, parabolic):
    """Return how far apart the two closed forms come within the panel.

    Args:
        exact (np.ndarray): Linearised branches in GHz, (points, 2).
        parabolic (np.ndarray): [F] Eq. (7)'s, (points, 2).

    Returns:
        float: Largest |difference| in GHz where both are inside +-PAPER_F_SPAN.
    """
    inside = (np.abs(exact) < PAPER_F_SPAN) & (np.abs(parabolic) < PAPER_F_SPAN)
    return np.max(np.where(inside, np.abs(exact - parabolic), 0))


def ridge_checks(dk, ridge, state):
    """Return the ridge against the linearised positive-norm branch.

    Both tolerances take the ridge within the line's half width, |Im omega|,
    in each column: the other branch's tail and the cut's uneven flow pull a
    line's peak by up to that much, the frequency grid by far less.

    Args:
        dk (np.ndarray): Wavevectors of the ridge in 1/um, symmetric about 0.
        ridge (np.ndarray): Its frequencies in GHz.
        state (tuple): (k, n_x, n_r, omega_pump) of the uniform steady state.

    Returns:
        tuple: RMS distance and its tolerance in GHz, then the odd slopes of
            the ridge and of the closed form and their tolerance, in um/ps.
    """
    closed = bogoliubov_branches(dk, *state)[:, 1]
    branch = closed.real * GHZ_PER_RAD_PS
    half_width = np.mean(np.abs(closed.imag)) * GHZ_PER_RAD_PS
    rms = np.sqrt(np.mean((ridge - branch) ** 2))
    slope_tolerance = half_width / GHZ_PER_RAD_PS * np.sum(np.abs(dk)) / np.sum(dk**2)
    return rms, half_width, odd_slope(dk, ridge), odd_slope(dk, branch), slope_tolerance


# %%
# The solver, and the closed form of the uniform steady state on either side.

simu = DDGPE(
    gamma=GAMMA_EXC,
    power=0.0,
    window=WINDOW,
    g=G,
    omega=RABI,
    T=T_UP + T_DOWN + T_SETTLE + T_HOLD,
    omega_exc=OMEGA_EXC,
    omega_cav=OMEGA_CAV,
    detuning=DETUNING,
    k_z=K_Z,
    gamma_in=GAMMA_IN,
    gamma_r=GAMMA_R,
    g_r=G_R,
    NX=NX,
    NY=NY,
)
simu.gamma2 = GAMMA_CAV
omega_pump = simu.omega_pump
x_probes = np.array([X_HORIZON - X_PROBE, X_HORIZON + X_PROBE])
k_probes = pump_wavevector(x_probes)
# The ramp is fast against the reservoir, which it leaves nearly empty: the jump
# is the empty reservoir's. The working point must stay on the steady branch.
scan = density_scan()
n_jump = turning_points(scan, pump_intensity(scan, 0, K_UP, omega_pump))[0]
n_turn = turning_points(scan, steady_intensity(scan, K_UP, omega_pump))[-1]
turn = steady_intensity(n_turn, K_UP, omega_pump)
intensity = WORKING_OVER_TURN * turn
peak = PEAK_OVER_JUMP * pump_intensity(n_jump, 0, K_UP, omega_pump)
n_expected = np.array([upper_branch(intensity, k, omega_pump) for k in k_probes])
r_expected = reservoir_density(n_expected, omega_pump)
print(
    f"polariton decay at k = 0: {polariton_decay() * HBAR * 1e3:.2f} ueV"
    f" ([F]: {GAMMA * HBAR * 1e3:.0f}), cavity {GAMMA_CAV * HBAR * 1e3:.1f} ueV,"
    f" reservoir lifetime 1/gamma_r = {1 / GAMMA_R:.0f} ps"
)
print(
    f"m* = {HBAR_SI * S_PER_PS / (HBAR_OVER_MASS * M2_PER_UM2):.2e} kg ([F]: {PAPER_MASS:.1e}),"
    f" delta(k) = {(omega_pump - lower_polariton(k_probes)) * HBAR * 1e3} ueV"
    f" up and down, bistable above {np.sqrt(3) / 2 * GAMMA * HBAR * 1e3:.0f} ueV"
)

# %%
# The run: up past the jump, down to the working point, then held.

times = (np.arange(round(simu.T / DELTA_T)) + 0.5) * DELTA_T
amplitude = envelope(times, np.sqrt(peak / intensity))
row = NY // 2
columns = np.searchsorted(simu.X, x_probes)
settle = range(*(round(t / DELTA_T) for t in (T_UP + T_DOWN, T_UP + T_DOWN + T_SETTLE)))
pump = pump_profile(simu, np.sqrt(intensity))
field, history = evolve(simu, pump, amplitude, (row, columns), settle)
n_x = np.abs(field[0, row]) ** 2
n_r = simu.reservoir[row]
velocity = flow_velocity(field[1, row], simu.delta_X)
speed = sound_speed(n_x)
between = slice(columns[0], columns[1] + 1)
x_h = crossing(simu.X[between], velocity[between], speed[between])
print(
    f"exciton density, simulated {n_x[columns]} 1/um^2, closed form {n_expected}"
    f" (relative {n_x[columns] / n_expected - 1})"
)
print(
    f"reservoir density, simulated {n_r[columns]} 1/um^2, closed form {r_expected}"
    f" (relative {n_r[columns] / r_expected - 1})"
)
for name, simulated, expected in (
    ("exciton", n_x[columns], n_expected),
    ("reservoir", n_r[columns], r_expected),
):
    assert np.all(np.abs(simulated / expected - 1) < STEADY_TOLERANCE), (
        f"{name} density off the closed form: {simulated} against {expected}"
    )
print(
    f"sound speed {speed[columns]} um/ps, closed form {sound_speed(n_expected)}"
    f" ([F] upstream: {PAPER_SOUND_SPEED}); Mach number"
    f" {velocity[columns] / speed[columns]}; horizon at x = {x_h:.1f} um"
)
print(
    f"reservoir share of the blueshift, g_r n_r / g n_X:"
    f" {G_R * n_r[columns] / (G * n_x[columns])} (up, down);"
    f" ddGPE's target {BETA}, [F]'s {PAPER_RESERVOIR_SHARE}"
)

# %%
# Steadiness: the exciton and reservoir densities at the two probes over the run.

fig, (ax_pump, ax_n, ax_r) = plt.subplots(
    3, 1, sharex=True, figsize=(_figures.ONE_COLUMN, 4.3), layout="constrained"
)
_figures.letter_panels((ax_pump, ax_n, ax_r))
chunk_end = CHUNK * np.arange(1, history.shape[0] + 1)
ax_pump.plot(times, intensity * np.abs(amplitude) ** 2)
ax_pump.axhline(turn, ls=":", c="k", label="turning point")
ax_pump.axhline(peak / PEAK_OVER_JUMP, ls="--", c="k", label="jump, reservoir empty")
ax_pump.set(ylabel=r"$|F|^2$ (µm$^{-2}$ ps$^{-2}$)")
ax_pump.legend()
for j, (name, colour) in enumerate(zip(REGIONS, ("C0", "C1"))):
    ax_n.plot(chunk_end, history[:, 0, j], c=colour, label=name)
    ax_n.axhline(n_expected[j], ls="--", c=colour)
    ax_r.plot(chunk_end, history[:, 1, j], c=colour)
    ax_r.axhline(r_expected[j], ls="--", c=colour)
ax_n.set(ylabel=r"$n_X$ (µm$^{-2}$)")
ax_n.legend(title="dashed: closed form", loc="upper right")
ax_r.axvspan(T_UP + T_DOWN, T_UP + T_DOWN + T_SETTLE, color="0.9", label="balanced")
ax_r.set(xlabel="time (ps)", ylabel=r"$n_R$ (µm$^{-2}$)")
ax_r.legend(loc="center right")

# %%
# The stationary fluid: density and phase of the cavity field.

extent = (simu.X[0], simu.X[-1], simu.Y[0], simu.Y[-1])
fig, (ax_d, ax_p) = plt.subplots(
    2, 1, sharex=True, figsize=(_figures.ONE_COLUMN, 3.6), layout="constrained"
)
_figures.letter_panels((ax_d, ax_p))
im = ax_d.imshow(np.abs(field[1]) ** 2, origin="lower", extent=extent)
fig.colorbar(im, ax=ax_d, label=r"$|\psi_C|^2$ (µm$^{-2}$)")
im = ax_p.imshow(
    np.angle(field[1]), origin="lower", extent=extent, cmap="twilight_shifted"
)
fig.colorbar(im, ax=ax_p, label="phase (rad)")
ax_d.set(ylabel="y (µm)")
ax_p.set(xlabel="x (µm)", ylabel="y (µm)")

# %%
# Flow velocity and sound speed along y = 0: they cross at the horizon. The
# measured ones are panel (b) below, solid and dot-dashed, for three downstream
# Mach numbers; (a) is the measured phase, (c) to (f) the excitation spectra,
# simulated in the last figure of the page.
#
# .. figure:: /img/papers/falque_2025_fig2.png
#    :alt: A measured phase map, the flow velocity and sound speed across the horizon, and four excitation spectra.
#    :width: 100%
#
#    Fig. 2 of Falque et al., `arXiv:2311.01392v2
#    <https://arxiv.org/abs/2311.01392v2>`_, `CC BY-NC-ND 4.0
#    <https://creativecommons.org/licenses/by-nc-nd/4.0/>`_.

inside = np.abs(simu.X - X_HORIZON) < PLOT_HALF_SPAN
fig, (ax, ax_density) = plt.subplots(
    2, 1, sharex=True, figsize=(_figures.ONE_COLUMN, 3.4), layout="constrained"
)
_figures.letter_panels((ax, ax_density))
ax.plot(simu.X[inside], velocity[inside], label=r"$v = (\hbar/m^*)\,\partial_x\theta$")
ax.plot(simu.X[inside], speed[inside], label=r"$c_s = \sqrt{\hbar g n / m^*}$")
ax.plot(x_probes, sound_speed(n_expected), "kx", mec="k", label="closed form")
ax.axvline(x_h, ls=":", c="k", label=rf"horizon, $x = {x_h:.1f}$ µm")
ax.set(ylabel="speed (µm/ps)")
ax.legend(loc="center right", bbox_to_anchor=(1, 0.62))
ax_density.plot(simu.X[inside], n_x[inside], c="C2", label="exciton, $n_X$")
ax_density.plot(simu.X[inside], n_r[inside], c="C3", label="reservoir, $n_R$")
ax_density.plot(x_probes, n_expected, "kx", mec="k", label="closed form")
ax_density.plot(x_probes, r_expected, "kx", mec="k")
ax_density.axvline(x_h, ls=":", c="k")
ax_density.set(xlabel="x (µm)", ylabel=r"density (µm$^{-2}$)")
ax_density.legend()

# %%
# The bistability loops of the two regions, closed form, and where the run sits.

fig, ax = plt.subplots(layout="constrained")
densities = np.linspace(0, 1.3 * n_expected.max(), 400)
for j, name in enumerate(REGIONS):
    loop = steady_intensity(densities, k_probes[j], omega_pump)
    ax.plot(loop, densities, label=f"{name}, k = {k_probes[j]:.2f} µm$^{{-1}}$")
ax.set_prop_cycle(None)  # each dot in its loop's colour
for column in columns:
    ax.plot(intensity, n_x[column], "o")
ax.set_prop_cycle(None)  # the empty-reservoir loop is the upstream one
empty = pump_intensity(densities, 0, K_UP, omega_pump)
ax.plot(empty, densities, ":", label="upstream, reservoir empty")
ax.set(xlabel=r"$|F|^2$ (µm$^{-2}$ ps$^{-2}$)", ylabel=r"$n_X$ (µm$^{-2}$)")
ax.set_xlim(0, 1.2 * peak)
ax.legend(title="dots: simulation")

# %%
# The excitation spectra up and down the flow, on the axes of [F] Fig. 2(c) to
# (f): wavevector from the pump's in units of the healing length, frequency
# from the pump's. Colour is the power each kick leaves, over its own peak in
# each column, the two averaged: the ghost, lit through the idler, shows as
# bright as the driven line, which it is not. Black dashed, the two fields
# linearised about the closed-form steady state; gray dotted, [F] Eq. (7).
# The upper curve is the positive-norm branch, [F]'s up-triangles, the lower one
# the ghost, its down-triangles. Both lean by the Doppler term, Eq. (7)'s more
# steeply than the linearised form's, whose lower polariton bends below a
# parabola: the printed ratio of their odd slopes, and the most the two curves
# part on screen. Downstream, where the flow is supersonic as in (e) and
# (f), the lean tips the positive-norm branch below the pump's frequency over a
# range of wavevectors: the negative-energy modes. Upstream the branches keep a
# gap at 0 that (c) nearly closes: the working point sits well above the loop's
# turning point. The positive-norm ridge is asserted against the linearised
# branch, column by column and in its odd slope.

batch = kicked(simu.X, field)
rows = band_rows(simu.Y)
start = batch[:, 1, rows].mean(axis=-2)
samples = ring_down(simu, batch, pump, rows)
reference = field[1, rows].mean(axis=0)
mach = velocity[columns] / speed[columns]
fig, axes = plt.subplots(
    1, len(REGIONS), sharey=True, figsize=SPECTRA_FIGSIZE, layout="constrained"
)
_figures.letter_panels(axes)
for j, (name, ax) in enumerate(zip(REGIONS, axes)):
    state = (k_probes[j], n_expected[j], r_expected[j], omega_pump)
    xi = healing_length(*state)
    dk, f, transform, kick = spectrum(
        simu.X, simu.delta_X, samples, start, reference, x_probes[j]
    )
    line, exact, parabolic = closed_curves(state, xi)
    mesh = draw_spectrum(
        ax, dk * xi, f, column_scaled(transform), (line * xi, exact, parabolic)
    )
    ax.set_title(f"{name}, M = {mach[j]:.2f}")
    shown = (np.abs(dk * xi) <= PAPER_DK_XI) & (dk != 0)
    ridge = positive_ridge(f, transform[..., shown], kick[:, shown], dk[shown])
    rms, rms_tolerance, slope, expected, tolerance = ridge_checks(
        dk[shown], ridge, state
    )
    below = line[exact[:, 1] < 0] * xi
    print(
        f"{name}: xi = {xi:.2f} um ([F] Eq. (A7)); resolution {CUT_DK:.3f} 1/um"
        f" (delta k xi {CUT_DK * xi:.2f}) over a {CUT_LENGTH:.0f} um cut and"
        f" {GHZ_PER_INV_PS / T_RING:.0f} GHz over {T_RING:.0f} ps; positive-norm"
        f" ridge {rms:.1f} GHz RMS from the closed form (tolerance, the line's"
        f" half width: {rms_tolerance:.1f}); odd slope {slope:.4f} um/ps, closed"
        f" form {expected:.4f} (tolerance {tolerance:.4f})"
    )
    print(
        f"  [F] Eq. (7)'s Doppler slope hbar k / m* = {HBAR_OVER_MASS * state[0]:.4f}"
        f" um/ps, {HBAR_OVER_MASS * state[0] / expected:.2f} times the linearised"
        f" odd slope; on screen the two curves part by up to"
        f" {on_screen_gap(exact, parabolic):.1f} GHz; negative-energy modes at"
        f" delta k xi"
        f" {np.round(below[[0, -1]], 2) if below.size else 'none'} (closed form),"
        f" {np.round(dk[shown][ridge < 0] * xi, 2)} (simulated ridge)"
    )
    # Wrong closed forms fail: without G_R n_R the ridge sits 26.0 and 10.1 GHz
    # RMS off, with G n_x doubled 80.7 and 30.5 (up, down; M3 Max, MLX).
    assert rms < rms_tolerance, f"{name} ridge {rms} GHz RMS off the closed form"
    assert abs(slope - expected) < tolerance, (
        f"{name} odd slope {slope} um/ps against the closed form's {expected}"
    )
axes[0].set(ylabel=r"$f - f_p$ (GHz)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
fig.colorbar(mesh, ax=axes, label="power, each kick over its column peak")
plt.show()
