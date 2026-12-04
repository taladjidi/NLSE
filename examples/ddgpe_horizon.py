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

**The check** is the uniform steady state of the two equations ``DDGPE``
integrates: an exciton density :math:`n_X` at pump wavevector :math:`k` needs
:math:`|F|^2 = n_X\,|a\,g n_X + b|^2`, with :math:`a` and :math:`b` from the
exciton and cavity detunings, the Rabi coupling and the decay (``response``
below). Its largest root is printed against the simulated density 60 µm up and
down the flow, with the sound speed :math:`c_s = \sqrt{\hbar g n / m^*}` ([F]
Sec. I) it gives, and the run is held until neither moves.

The sample is [F]'s where it gives a number (linewidth, detuning, wavevectors,
photon fraction) and ``examples/ddgpe.py``'s elsewhere. The dark exciton
reservoir is left out, so the whole blueshift is the polaritons' own; the last
line printed shares it as [F] measured, which brings :math:`c_s` near their value.
"""

import matplotlib.pyplot as plt
import numpy as np
from NLSE import DDGPE, Splitting

# %%
# The sample and the pump. [F] is https://arxiv.org/abs/2311.01392v2; [G] is
# https://theses.hal.science/tel-05677012, whose units DDGPE takes (Table 2.1).

HBAR = 0.6582  # meV ps, https://physics.nist.gov/cgi-bin/cuu/Value?hbarev
RABI = 5.07 / HBAR  # rad/ps, Rabi splitting, [G] Table 3.1 (examples/ddgpe.py)
OMEGA_EXC = 1484.44 / HBAR  # rad/ps, exciton energy, [G] Table 3.1
K_Z = 27.0  # 1/um, cavity's longitudinal wavevector, [G] Eq. (1.10)-(1.11)
G = 0.01 / HBAR  # rad um^2/ps, exciton interaction, [G] Table 2.1
PHOTON_FRACTION = 0.51  # cavity share of the lower polariton, [F] App. B.2
GAMMA = 0.080 / HBAR  # 1/ps, polariton decay rate (80 ueV), [F] App. B.1
DETUNING = 0.2 / HBAR  # rad/ps, pump above the k = 0 lower polariton, [F] Sec. IV.1
K_UP = 0.11  # 1/um, pump wavevector upstream, [F] App. B.2
K_DOWN = 0.63  # 1/um, pump wavevector downstream, [F] App. B.2
HORIZON_WIDTH = 20.0  # um, w_H of the tanh profile, [F] Eq. (6) and Sec. IV.1
X_HORIZON = 0.0  # um, centre x_H of the tanh profile
PAPER_MASS = 7.0e-35  # kg, effective polariton mass, [F] Sec. III
PAPER_SOUND_SPEED = 0.40  # um/ps, upstream, [F] Sec. IV.1
RESERVOIR_SHARE = 1.84  # g_r n_r / g n, the dark reservoir's blueshift, [F] Sec. III
HBAR_SI = 1.054571817e-34  # J s, https://physics.nist.gov/cgi-bin/cuu/Value?hbar
M2_PER_UM2 = 1e-12
S_PER_PS = 1e-12

# Cavity energy giving PHOTON_FRACTION at k = 0: the Hopfield coefficient
# C^2 = (1 + d / sqrt(d^2 + RABI^2)) / 2, d = OMEGA_EXC - OMEGA_CAV, solved for d.
HOPFIELD_S = 2 * PHOTON_FRACTION - 1
OMEGA_CAV = OMEGA_EXC - RABI * HOPFIELD_S / np.sqrt(1 - HOPFIELD_S**2)  # rad/ps
EXCITON_FRACTION = 1 - PHOTON_FRACTION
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

# The pump's history: up past the bistability threshold, so the upstream fluid
# jumps to the upper branch, then down to its working point on that branch.
# ps, under the split-step accuracy limit the solver reports here, 1.27e-2 ps;
# halving it moved the densities below by 2e-4 (M3 Max, MLX).
DELTA_T = 0.01
CHUNK = 5.0  # ps between two looks at the field
T_UP = 100.0  # ps, rise to the peak
T_DOWN = 100.0  # ps, fall to the working intensity
T_HOLD = 200.0  # ps, held there
PEAK_OVER_JUMP = 1.4  # peak |F|^2 over the threshold of the jump up, upstream
WORKING_OVER_TURN = 2.3  # working |F|^2 over the upper branch turning point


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


def response(k, omega_pump):
    """Return (a, b) of the uniform steady state, F = (a G n_x + b) psi_x.

    From the solver's stationary equations at wavevector k (docs, "The DDGPE
    class"): psi_c = -(2 / RABI)(d_x + G n_x - i GAMMA / 2) psi_x and
    F = -(d_c - i GAMMA / 2) psi_c - (RABI / 2) psi_x.

    Args:
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        tuple: Two complex numbers, a, unitless, and b, in rad/ps.
    """
    d_x = OMEGA_EXC - omega_pump - 0.5j * GAMMA
    d_c = OMEGA_CAV * np.sqrt(1 + k**2 / K_Z**2) - omega_pump - 0.5j * GAMMA
    a = 2 / RABI * d_c
    return a, a * d_x - RABI / 2


def pump_intensity(n_x, k, omega_pump):
    """Return |F|^2 that holds an exciton density n_x uniformly at wavevector k.

    Args:
        n_x (float or np.ndarray): Exciton density in 1/um^2.
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float or np.ndarray: |F|^2 in 1/(um^2 ps^2).
    """
    a, b = response(k, omega_pump)
    return n_x * np.abs(a * G * n_x + b) ** 2


def turning_points(k, omega_pump):
    """Return the exciton densities where d|F|^2/dn_x = 0: the bistable loop's ends.

    Args:
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        np.ndarray: The two real densities in 1/um^2, ascending; empty if the
            response is not bistable at k.
    """
    a, b = response(k, omega_pump)
    roots = np.roots(
        [3 * abs(a * G) ** 2, 4 * G * np.real(a * np.conj(b)), abs(b) ** 2]
    )
    return np.sort(roots[np.isreal(roots)].real)


def upper_branch(intensity, k, omega_pump):
    """Return the largest uniform exciton density a pump |F|^2 holds at k.

    Args:
        intensity (float): |F|^2 in 1/(um^2 ps^2).
        k (float): Pump wavevector in 1/um.
        omega_pump (float): Pump frequency in rad/ps.

    Returns:
        float: Exciton density in 1/um^2.
    """
    a, b = response(k, omega_pump)
    cubic = [abs(a * G) ** 2, 2 * G * np.real(a * np.conj(b)), abs(b) ** 2, -intensity]
    roots = np.roots(cubic)
    return float(np.max(roots[np.isreal(roots)].real))


def sound_speed(n_x):
    """Return the lower polariton's sound speed, sqrt(hbar g n / m*) of [F] Sec. I.

    The polariton interaction energy is G X^2 n_x, X^2 the exciton fraction.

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


def evolve(simu, pump, amplitude, probes):
    """Run the pump's history chunk by chunk, sampling the exciton at the probes.

    Args:
        simu (DDGPE): The solver.
        pump (np.ndarray): Spatial pump profile, complex64.
        amplitude (np.ndarray): Temporal profile, one sample per step.
        probes (tuple): (row, columns) of the points to sample.

    Returns:
        tuple: The final field (2, NY, NX) and the exciton densities at the
            probes after each chunk, (chunks, probes).
    """
    field = np.zeros((2, NY, NX), dtype=np.complex64)
    no_probe = np.zeros_like(pump)
    steps = round(CHUNK / DELTA_T)
    samples = []
    for start in range(0, amplitude.size, steps):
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
        samples.append(np.abs(field[0][probes]) ** 2)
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
    gamma=GAMMA,
    power=0.0,
    window=WINDOW,
    g=G,
    omega=RABI,
    T=T_UP + T_DOWN + T_HOLD,
    omega_exc=OMEGA_EXC,
    omega_cav=OMEGA_CAV,
    detuning=DETUNING,
    k_z=K_Z,
    NX=NX,
    NY=NY,
)
omega_pump = simu.omega_pump
x_probes = np.array([X_HORIZON - X_PROBE, X_HORIZON + X_PROBE])
k_probes = pump_wavevector(x_probes)
n_jump, n_turn = turning_points(K_UP, omega_pump)
intensity = WORKING_OVER_TURN * pump_intensity(n_turn, K_UP, omega_pump)
peak = PEAK_OVER_JUMP * pump_intensity(n_jump, K_UP, omega_pump)
n_expected = np.array([upper_branch(intensity, k, omega_pump) for k in k_probes])
print(
    f"m* = {HBAR_SI * S_PER_PS / (HBAR_OVER_MASS * M2_PER_UM2):.2e} kg ([F]: {PAPER_MASS:.1e}),"
    f" delta(k) = {(omega_pump - lower_polariton(k_probes)) * HBAR * 1e3} ueV"
    f" up and down, bistable above {np.sqrt(3) / 2 * GAMMA * HBAR * 1e3:.0f} ueV"
)

# %%
# The run: up past the jump, down to the working point, then held.

times = (np.arange(round((T_UP + T_DOWN + T_HOLD) / DELTA_T)) + 0.5) * DELTA_T
amplitude = envelope(times, np.sqrt(peak / intensity))
row = NY // 2
columns = np.searchsorted(simu.X, x_probes)
field, history = evolve(
    simu, pump_profile(simu, np.sqrt(intensity)), amplitude, (row, columns)
)
change = np.abs(history[-1] / history[-2] - 1)
print(f"density change over the last {CHUNK:g} ps: {change} (up, down)")
n_x = np.abs(field[0, row]) ** 2
velocity = flow_velocity(field[1, row], simu.delta_X)
speed = sound_speed(n_x)
between = slice(columns[0], columns[1] + 1)
x_h = crossing(simu.X[between], velocity[between], speed[between])
print(
    f"exciton density, simulated {n_x[columns]} 1/um^2, closed form {n_expected}"
    f" (relative {n_x[columns] / n_expected - 1})"
)
print(
    f"sound speed {speed[columns]} um/ps, closed form {sound_speed(n_expected)};"
    f" Mach number {velocity[columns] / speed[columns]}; horizon at x = {x_h:.1f} um"
)
print(
    f"with [F]'s reservoir sharing the blueshift, c_s upstream would be"
    f" {speed[columns[0]] / np.sqrt(1 + RESERVOIR_SHARE):.2f} um/ps"
    f" ([F]: {PAPER_SOUND_SPEED})"
)

# %%
# Steadiness: the exciton density at the two probes over the run.

fig, (ax_pump, ax_n) = plt.subplots(2, 1, sharex=True, layout="constrained")
chunk_end = CHUNK * np.arange(1, history.shape[0] + 1)
ax_pump.plot(times, intensity * np.abs(amplitude) ** 2)
ax_pump.axhline(
    pump_intensity(n_turn, K_UP, omega_pump), ls=":", c="k", label="turning point"
)
ax_pump.set(ylabel=r"$|F|^2$ (µm$^{-2}$ ps$^{-2}$)")
ax_pump.legend()
for j, (name, colour) in enumerate((("upstream", "C0"), ("downstream", "C1"))):
    ax_n.plot(chunk_end, history[:, j], c=colour, label=name)
    ax_n.axhline(n_expected[j], ls="--", c=colour)
ax_n.set(xlabel="time (ps)", ylabel=r"$n_X$ (µm$^{-2}$)")
ax_n.legend(title="dashed: closed form", loc="center right")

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
# Flow velocity and sound speed along y = 0: they cross at the horizon.

inside = np.abs(simu.X - X_HORIZON) < PLOT_HALF_SPAN
fig, ax = plt.subplots(layout="constrained")
ax.plot(simu.X[inside], velocity[inside], label=r"$v = (\hbar/m^*)\,\partial_x\theta$")
ax.plot(simu.X[inside], speed[inside], label=r"$c_s = \sqrt{\hbar g n / m^*}$")
ax.plot(x_probes, sound_speed(n_expected), "kx", label="closed form")
ax.axvline(x_h, ls=":", c="k", label=f"horizon, x = {x_h:.1f} µm")
ax.set(xlabel="x (µm)", ylabel="speed (µm/ps)")
ax.legend()

# %%
# The bistability loops of the two regions, closed form, and where the run sits.

fig, ax = plt.subplots(layout="constrained")
densities = np.linspace(0, 1.3 * n_expected.max(), 400)
for j, (name, colour) in enumerate((("upstream", "C0"), ("downstream", "C1"))):
    loop = pump_intensity(densities, k_probes[j], omega_pump)
    ax.plot(
        loop, densities, c=colour, label=f"{name}, k = {k_probes[j]:.2f} µm$^{{-1}}$"
    )
    ax.plot(intensity, n_x[columns[j]], "o", c=colour)
ax.set(xlabel=r"$|F|^2$ (µm$^{-2}$ ps$^{-2}$)", ylabel=r"$n_X$ (µm$^{-2}$)")
ax.set_xlim(0, 1.2 * peak)
ax.legend(title="dots: simulation")
plt.show()
