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

The sample is [F]'s where it gives a number (linewidth, detuning, wavevectors,
photon fraction), ddGPE's for the reservoir and ``examples/ddgpe.py``'s
elsewhere. The last line printed sets the reservoir's share of the blueshift
against ddGPE's target and the 1.84 [F] measured on their sample.
"""

import matplotlib.pyplot as plt
import matplotlib.style
import numpy as np
from NLSE import DDGPE, Splitting
from scipy.optimize import brentq

matplotlib.style.use("NLSE.lkb")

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


def lower_polariton(k):
    """Return the lower-polariton frequency the solver's two branches give.

    Args:
        k (float or np.ndarray): Wavevector in 1/um.

    Returns:
        float or np.ndarray: Frequency in rad/ps.
    """
    cavity = OMEGA_CAV * np.sqrt(1 + k**2 / K_Z**2)
    return (OMEGA_EXC + cavity) / 2 - np.sqrt((OMEGA_EXC - cavity) ** 2 + RABI**2) / 2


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
        [OMEGA_EXC - 0.5j * (GAMMA_EXC + GAMMA_IN), RABI / 2],
        [RABI / 2, OMEGA_CAV - 0.5j * (GAMMA_CAV + GAMMA_IN)],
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
    d_x = OMEGA_EXC - omega_pump - 0.5j * (GAMMA_EXC + GAMMA_IN)
    d_c = (
        OMEGA_CAV * np.sqrt(1 + k**2 / K_Z**2)
        - omega_pump
        - 0.5j * (GAMMA_CAV + GAMMA_IN)
    )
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

fig, (ax_pump, ax_n, ax_r) = plt.subplots(3, 1, sharex=True, layout="constrained")
chunk_end = CHUNK * np.arange(1, history.shape[0] + 1)
ax_pump.plot(times, intensity * np.abs(amplitude) ** 2)
ax_pump.axhline(turn, ls=":", c="k", label="turning point")
ax_pump.axhline(peak / PEAK_OVER_JUMP, ls="--", c="k", label="jump, reservoir empty")
ax_pump.set(ylabel=r"$|F|^2$ (µm$^{-2}$ ps$^{-2}$)")
ax_pump.legend()
for j, (name, colour) in enumerate((("upstream", "C0"), ("downstream", "C1"))):
    ax_n.plot(chunk_end, history[:, 0, j], c=colour, label=name)
    ax_n.axhline(n_expected[j], ls="--", c=colour)
    ax_r.plot(chunk_end, history[:, 1, j], c=colour)
    ax_r.axhline(r_expected[j], ls="--", c=colour)
ax_n.set(ylabel=r"$n_X$ (µm$^{-2}$)")
ax_n.legend(title="dashed: closed form", loc="center right")
ax_r.axvspan(T_UP + T_DOWN, T_UP + T_DOWN + T_SETTLE, color="0.9", label="balanced")
ax_r.set(xlabel="time (ps)", ylabel=r"$n_R$ (µm$^{-2}$)")
ax_r.legend(loc="center right")

# %%
# The stationary fluid: density and phase of the cavity field.

extent = (simu.X[0], simu.X[-1], simu.Y[0], simu.Y[-1])
fig, (ax_d, ax_p) = plt.subplots(2, 1, sharex=True, layout="constrained")
im = ax_d.imshow(np.abs(field[1]) ** 2, origin="lower", extent=extent)
fig.colorbar(im, ax=ax_d, label=r"$|\psi_C|^2$ (µm$^{-2}$)")
im = ax_p.imshow(np.angle(field[1]), origin="lower", extent=extent, cmap="twilight")
fig.colorbar(im, ax=ax_p, label="phase (rad)")
ax_d.set(ylabel="y (µm)")
ax_p.set(xlabel="x (µm)", ylabel="y (µm)")

# %%
# Flow velocity and sound speed along y = 0: they cross at the horizon. The
# measured ones are panel (b) below, solid and dot-dashed, for three downstream
# Mach numbers; (a) is the measured phase, (c) to (f) the excitation spectra.
#
# .. figure:: /img/papers/falque_2025_fig2.png
#    :alt: A measured phase map, the flow velocity and sound speed across the horizon, and four excitation spectra.
#    :width: 100%
#
#    Fig. 2 of Falque et al., `arXiv:2311.01392v2
#    <https://arxiv.org/abs/2311.01392v2>`_, `CC BY-NC-ND 4.0
#    <https://creativecommons.org/licenses/by-nc-nd/4.0/>`_.

inside = np.abs(simu.X - X_HORIZON) < PLOT_HALF_SPAN
fig, (ax, ax_density) = plt.subplots(2, 1, sharex=True, layout="constrained")
ax.plot(simu.X[inside], velocity[inside], label=r"$v = (\hbar/m^*)\,\partial_x\theta$")
ax.plot(simu.X[inside], speed[inside], label=r"$c_s = \sqrt{\hbar g n / m^*}$")
ax.plot(x_probes, sound_speed(n_expected), "kx", mec="k", label="closed form")
ax.axvline(x_h, ls=":", c="k", label=f"horizon, x = {x_h:.1f} µm")
ax.set(ylabel="speed (µm/ps)")
ax.legend()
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
for j, name in enumerate(("upstream", "downstream")):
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
plt.show()
