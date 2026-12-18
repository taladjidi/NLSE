"""MLX kernel implementations using mx.compile for fused Metal kernels.

All kernel functions return the modified array (new allocation via donation).
Scalar arguments are converted to 0-dim mx.array so that mx.compile traces
them as proper inputs whose values can change between calls.
"""

import functools
import math
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..backends.backend import Splitting
from . import moments, templating
from .batching import (
    check_device_map,
    check_reservoir_operands,
    noise_pairs,
    uploaded_scales,
)
from .chi import check_chi_arguments, check_noise_arguments, chi_potential

# nlse_turn and nlse_rotate, the Metal kernels' rotation (native/metal's too).
ROTATION_HEADER = Path(__file__).parent / "mlx_source" / "rotation.metal"
# Threads per threadgroup of the rotation kernel: the lossy kernel's width.
ROTATION_THREADGROUP = (256, 1, 1)
# Distinct scalars kept converted, in entries. A run at one step size converts at
# most 10 (measured: CNLSE, RK4, Rabi coupling); the bound stops an adaptive step,
# a new value every step, from growing it for the life of the process.
_SCALAR_CACHE_SIZE = 128
# Scalars of the coupled medium: alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2.
COUPLED_MEDIUM_SCALARS = 8
# Potentials of a coupled step that has them: one per component.
COUPLED_POTENTIAL_COUNT = 2

# chi_medium's body: chi_medium.h's group under MLX's signature (A, table:
# complex64_t; potential: float or complex64_t; reals dz, offset, step; ints
# potential_kind, potential_size, size, points, table_batched, count). Each
# group writes its largest |A|^2 to peaks, which chi_medium folds.
CHI_BODY = """
    threadgroup float shared[CHI_GROUP];
    uint lid = thread_index_in_threadgroup;
    float largest = chi_group(
        (device const float2 *)A, (device float2 *)out,
        (device const float *)potential, (device const float2 *)table,
        (device const float2 *)below, reals[0], reals[1], reals[2], (int)ints[0],
        ints[1], ints[2], (int)ints[3], (int)ints[4], ints[5],
        (long)thread_position_in_grid.x, lid, threads_per_threadgroup.x, shared);
    if (lid == 0) {
        peaks[threadgroup_position_in_grid.x] = largest;
    }
"""
# chi_noise_scales' body: chi_medium.h's element under MLX's signature (A:
# complex64_t; table, below: float; reals offset, step; ints size, points,
# table_batched, count), one thread per element.
NOISE_SCALES_BODY = """
    long i = (long)thread_position_in_grid.x;
    if (i < ints[3]) {
        chi_noise_element((device const float2 *)A, (device float *)out,
                          table, below, reals[0], reals[1], ints[0],
                          (int)ints[1], (int)ints[2], i);
    }
"""
# Items of a chi_medium group: moments.GROUP, as _MOMENTS_THREADS.
_CHI_THREADS = moments.group_size(1024)


@functools.lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _scalar_array(fval: float) -> mx.array:
    """Return ``fval`` as a 0-dim float32 mx.array, one array per cached value.

    Args:
        fval (float): The scalar to convert.

    Returns:
        mx.array: The array holding ``fval``, the same object while it stays cached.
    """
    return mx.array(fval, dtype=mx.float32)


def _to_mx(val):
    """Convert a Python scalar to a 0-dim mx.array for compiled functions."""
    if isinstance(val, mx.array):
        return val
    if np.ndim(val):  # a batched host parameter, broadcast on the device
        return mx.array(np.asarray(val, dtype=np.float32))
    return _scalar_array(float(val))


# Largest |u| = |2*alpha*dz| the solved step below is used at. See
# _LOSS_SOLVED_LIMIT in kernels/cpu.py, the same number for the same reason.
_LOSS_SOLVED_LIMIT = 0.1


# ── Pure implementations (no side effects, return new arrays) ───────────────


# A field's turn by a phase array, one thread an element (nlse_rotate).
_ROTATE_BODY = """
    uint i = thread_position_in_grid.x;
    float2 r = nlse_rotate(float2(A[i].real, A[i].imag), phase[i]);
    out[i].real = r.x;
    out[i].imag = r.y;
"""


@functools.cache
def _rotate_kernel():
    """Return the Metal kernel that turns a field by a phase array."""
    return mx.fast.metal_kernel(
        name="nlse_rotate_field",
        input_names=["A", "phase"],
        output_names=["out"],
        source=_ROTATE_BODY,
        header=ROTATION_HEADER.read_text(),
    )


def _rotated(A, phase):
    """Return ``A exp(i phase)`` from one Metal kernel, as nlse_rotate does.

    It gives ``A`` plus its change; ``cos(phase) - 1 = -2 sin(phase / 2)^2``
    keeps its own relative error where the cosine, rounded near 1, has a bias,
    so ``|A|`` keeps its mean.

    Args:
        A (mx.array): The field.
        phase (mx.array): The phase, real, broadcast against ``A``.

    Returns:
        mx.array: The turned field.
    """
    shape = np.broadcast_shapes(A.shape, phase.shape)
    return _rotate_kernel()(
        inputs=[mx.broadcast_to(A, shape), mx.broadcast_to(phase, shape)],
        grid=(math.prod(shape), 1, 1),
        threadgroup=ROTATION_THREADGROUP,
        output_shapes=[shape],
        output_dtypes=[A.dtype],
    )[0]


def _stepped(A, dz, phase_rate, loss_rate=None, V=None):
    """Return ``A exp(dz (i (phase_rate + Re V) - loss_rate - Im V))``.

    The turn adds its change (``_rotated``) and the decay multiplies it.

    Args:
        A (mx.array): The field.
        dz (mx.array): Step length.
        phase_rate (mx.array): The phase a unit length, real.
        loss_rate (mx.array or None): The amplitude's decay rate, None for none.
        V (mx.array or None): Scaled potential, real or complex, if there is one.

    Returns:
        mx.array: The field after the step.
    """
    if V is not None and mx.issubdtype(V.dtype, mx.complexfloating):
        phase_rate = phase_rate + V.real
        loss_rate = V.imag if loss_rate is None else loss_rate + V.imag
    elif V is not None:
        phase_rate = phase_rate + V
    turned = _rotated(A, dz * phase_rate)
    return turned if loss_rate is None else mx.exp(-dz * loss_rate) * turned


def _nl_step(A, A_sq, dz, alpha, g, Isat, V=None):
    """Return the field after a real-space step.

    Every scalar real-space step in this file goes through here. With
    ``u = 2*alpha*dz`` and ``x = P*u`` the step rotates by ``g*|A|^2*P*dz``
    and multiplies the amplitude by ``sqrt(1 - x)``, ``P`` being the solved
    lossy step of ``loss_factor`` in native/cpu/kernels_math.h. ``sqrt(1 - x)``
    rounds with a bias near 1, so the rotated field ``r`` gets ``r * d`` added,
    ``d = -x / (1 + sqrt(1 - x))`` small: the one rounding near ``|A|`` is the
    final unbiased add.

    Branch-free *per element*, since ``alpha`` may carry a batch axis and
    a branch on a device value would mean a synchronization. A lossless
    step is unchanged but not free, because both arms of every
    ``mx.where`` are evaluated: a lossless run takes
    ``_nl_step_lossless`` instead (see ``_is_lossless``).

    Args:
        A (mx.array): The field entering the step.
        A_sq (mx.array): ``|A|^2`` entering the step.
        dz (mx.array): Step length.
        alpha (mx.array): Loss coefficient.
        g (mx.array): Interaction strength.
        Isat (mx.array): Saturation intensity.
        V (mx.array or None): Scaled potential, if there is one.

    Returns:
        mx.array: The field after the step.
    """
    sat = 1 / (1 + A_sq / Isat)
    u = 2 * alpha * dz
    P_solved = sat
    for _ in range(3):
        Pu = P_solved * u
        P_solved = sat * (1 - Pu * P_solved * (0.5 + Pu / 3 + Pu * Pu / 4))
    # Above _LOSS_SOLVED_LIMIT the iteration is out of its range and the step
    # is frozen instead. Chosen per element, since alpha may carry a batch axis.
    solved = mx.abs(u) <= _LOSS_SOLVED_LIMIT
    P = mx.where(solved, P_solved, sat)
    x = P_solved * u
    d = -x / (1 + mx.sqrt(mx.maximum(1 - x, 0)))
    r = _stepped(A, dz, g * A_sq * P, V=V)
    frozen_decay = mx.exp(-alpha * sat * dz)
    return mx.where(solved, r + r * d, frozen_decay * r)


def _nl_step_lossless(A, A_sq, dz, g, Isat, V=None):
    """Return the same step for ``alpha = 0``, without the loss arithmetic.

    A pure rotation preserves ``|A|^2``, so freezing it is exact and there is
    nothing to solve. This is what ``_nl_step`` reduces to at ``u = 0``,
    term by term: the iteration returns ``sat`` and the decay is exactly 1.

    Args:
        A (mx.array): The field entering the step.
        A_sq (mx.array): ``|A|^2`` entering the step.
        dz (mx.array): Step length.
        g (mx.array): Interaction strength.
        Isat (mx.array): Saturation intensity.
        V (mx.array or None): Scaled potential, if there is one.

    Returns:
        mx.array: The field after the step.
    """
    sat = 1 / (1 + A_sq / Isat)
    return _stepped(A, dz, g * A_sq * sat, V=V)


# The solved step as one Metal kernel: mx.compile does not fuse the iteration,
# so as MLX ops every pass goes to memory. At 512x512: 66.8 us as ops, 25.1 us
# here, 19.2 us for the frozen step (docs/optimization-log.md).
_LOSSY_BODY = """
    uint i = thread_position_in_grid.x;
    float ar = A[i].real;
    float ai = A[i].imag;
    float A_sq = ar * ar + ai * ai;
    float sat = 1.0f / (1.0f + A_sq / Isat);
    float u = 2.0f * alpha * dz;

    // The fixed point of loss_factor in native/cpu/kernels_math.h, three passes, in
    // Horner form. The caller has already checked |u| is inside its range.
    float P = sat;
    for (int k = 0; k < 3; ++k) {
        float Pu = P * u;
        P = sat * (1.0f - Pu * P * (0.5f + Pu * (1.0f / 3.0f + Pu * 0.25f)));
    }
    // sqrt(1 - x) rounds with a bias near 1: add d = sqrt(1 - x) - 1 to the
    // rotated field instead, d small and the one rounding near |A| the last add.
    float x = P * u;
    float d = -x / (1.0f + sqrt(fmax(1.0f - x, 0.0f)));
    float2 r = nlse_rotate(float2(ar, ai), dz * (g * A_sq * P%s));
    out[i].real = fma(r.x, d, r.x);
    out[i].imag = fma(r.y, d, r.y);
"""

_LOSSY_KERNELS: dict[bool, object] = {}


def _lossy_kernel(has_V):
    """Return the Metal kernel for the solved step, with or without ``V``.

    Args:
        has_V (bool): Whether a real potential is added to the phase.

    Returns:
        object: The compiled ``mx.fast.metal_kernel``.
    """
    if has_V not in _LOSSY_KERNELS:
        _LOSSY_KERNELS[has_V] = mx.fast.metal_kernel(
            name=f"nlse_lossy_{'V' if has_V else 'noV'}",
            input_names=["A", "dz", "alpha", "g", "Isat"] + (["V"] if has_V else []),
            output_names=["out"],
            source=_LOSSY_BODY % (" + V[i]" if has_V else ""),
            header=ROTATION_HEADER.read_text(),
        )
    return _LOSSY_KERNELS[has_V]


def _apply_lossy(A, dz, alpha, g, Isat, V=None):
    """Apply the solved real-space step to ``A`` in one kernel.

    Returns what ``_nl_step`` returns, computed without
    materializing any of the intermediates.

    Args:
        A (mx.array): The field, contiguous and complex64.
        dz (mx.array): Step length.
        alpha (mx.array): Loss coefficient.
        g (mx.array): Interaction strength.
        Isat (mx.array): Saturation intensity.
        V (mx.array or None): Real scaled potential, if there is one.

    Returns:
        mx.array: The propagated field.
    """
    inputs = [A, dz, alpha, g, Isat] + ([V] if V is not None else [])
    return _lossy_kernel(V is not None)(
        inputs=inputs,
        grid=(A.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[A.shape],
        output_dtypes=[A.dtype],
    )[0]


# The generator of native/cpu/noise.cpp: its functions, then one thread per
# pair of elements, Philox's four words making two normals.
NOISE_HEADER = Path(__file__).parent / "mlx_source" / "noise.metal"
# Threads per threadgroup of the noise kernel, one pair of elements each: the
# lossy kernel's width above, a multiple of Apple GPUs' 32-thread SIMD group.
NOISE_THREADGROUP = (256, 1, 1)
# The noise's scales last uploaded, by shape and dtype (batching.held_scales).
_NOISE_SCALES = {}
_NOISE_BODY = """
    ulong pair = thread_position_in_grid.x;
    ulong count = params[0];
    ulong size = params[1];
    ulong first = 2 * pair;
    if (first >= count) {
        return;  // the last threadgroup's spare threads
    }
    uint4 w = philox(pair, params[3], params[2]);
    float2 n = normal(w.x, w.y);
    float scale = scales[first / size];
    out[first] = complex64_t(A[first].real + scale * n.x, A[first].imag + scale * n.y);
    if (first + 1 < count) {
        n = normal(w.z, w.w);
        scale = scales[(first + 1) / size];
        out[first + 1] = complex64_t(
            A[first + 1].real + scale * n.x, A[first + 1].imag + scale * n.y
        );
    }
"""


def _upload_scales(values, device):
    """Put the noise's scales on the device: a new array, as MLX's are immutable.

    Args:
        values (np.ndarray): The scales.
        device (mx.array | None): The previous copy, which MLX cannot refill.

    Returns:
        mx.array: The device copy, flat: a 0-d input would reach the kernel as a
            scalar, not a buffer.
    """
    return mx.array(values.reshape(-1))


@functools.cache
def _noise_kernel():
    """Return the noise's Metal kernel, built on first use."""
    return mx.fast.metal_kernel(
        name="nlse_add_noise",
        input_names=["A", "scales", "params"],
        output_names=["out"],
        source=_NOISE_BODY,
        header=NOISE_HEADER.read_text(),
    )


def add_noise(
    A: mx.array, grid_rank: int, scales: np.ndarray, seed: int, draw: int
) -> None:
    """Add complex Gaussian noise to A, in place: Philox4x32-10 and Box-Muller.

    The bits of kernels.cpu.add_noise for the same seed and draw, drawn on
    the device.

    Args:
        A (mx.array): The field, complex64.
        grid_rank (int): Number of grid axes, the last ones of A.
        scales (np.ndarray or mx.array): Each quadrature's standard deviation:
            one per grid, of shape ``A.shape[:-grid_rank]``, or one per element,
            of A's shape. A float32 map already on the device is read as it
            is; a host map is uploaded each call.
        seed (int): The generator's key, in [0, 2**64).
        draw (int): The draw's index, in [0, 2**64): a new one per call.

    Raises:
        ValueError: If scales is neither one value per grid nor one per element.
        TypeError: If a device map is not float32.
    """
    if isinstance(scales, mx.array):
        # metal_kernel copies a strided input to row order: any layout reads.
        check_device_map(scales.shape, scales.dtype, True, A.shape, mx.float32)
        device, size = scales, 1
    else:
        device, size = uploaded_scales(
            scales, A.shape, grid_rank, np.float32, _NOISE_SCALES, _upload_scales
        )
    # One small array a call: the draw changes every call.
    params = mx.array(np.array([A.size, size, seed, draw], dtype=np.uint64))
    out = _noise_kernel()(
        inputs=[A, device, params],
        grid=(noise_pairs(A.size), 1, 1),
        threadgroup=NOISE_THREADGROUP,
        output_shapes=[A.shape],
        output_dtypes=[A.dtype],
    )[0]
    # A metal_kernel's output is a new array. Assigning the whole of A takes its
    # buffer, not a copy: 4 us at 2048^2 batch 4, against 3 ms for a copy.
    A[:] = out


def _host_scalar(value):
    """Return ``value`` as a float, or None if it is not a host number.

    A device scalar cannot be read without synchronizing, and a batched
    parameter is an array of its own; either way the decision this feeds
    cannot be made on the host.

    Args:
        value (Any): The scalar as the caller passed it.

    Returns:
        float or None: The value, or None if it has to stay on the device.
    """
    if isinstance(value, mx.array):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class LossMode(Enum):
    """Which of the three real-space graphs a call takes."""

    LOSSLESS = "lossless"
    SOLVED = "solved"
    GENERAL = "general"


def _loss_mode(alpha, dz, g, Isat, A=None, V=None):
    """Say which of the three real-space graphs this call should take.

    Only ``LossMode.SOLVED`` is restrictive: it is a Metal kernel, so every scalar
    has to be a real scalar and every array has to be indexable by one flat
    id. Everything it turns down falls back to the graph, which is correct
    for all of it -- just slower.

    Args:
        alpha (float or mx.array): Loss coefficient.
        dz (float or mx.array): Step length, which sets ``u`` with it.
        g (float or mx.array):
            Interaction strength; an array where ``n2`` carries a batch axis.
        Isat (float or mx.array): Saturation intensity, batched on the same terms.
        A (mx.array or None): The field, needed only to compare shapes with ``V``.
        V (mx.array or None): Scaled potential, if there is one.

    Returns:
        LossMode: ``LOSSLESS``, ``SOLVED`` or ``GENERAL``.
    """
    a, d = _host_scalar(alpha), _host_scalar(dz)
    if a is None or d is None:
        return LossMode.GENERAL
    if a == 0.0:
        return LossMode.LOSSLESS
    # A batched parameter reaches a kernel as a pointer, not a number, and
    # the Metal source multiplies by it. The graph broadcasts it instead.
    if _host_scalar(g) is None or _host_scalar(Isat) is None:
        return LossMode.GENERAL
    if V is not None:
        # The kernel writes a real phase, so an absorbing potential -- whose
        # imaginary part is a second decay channel -- goes back to the graph.
        if mx.issubdtype(V.dtype, mx.complexfloating):
            return LossMode.GENERAL
        # One flat id indexes both, so a potential shared across a batch
        # would be read past its end. That is the bug the broadcasting tests
        # exist for; the graph broadcasts it correctly.
        if A is not None and V.shape != A.shape:
            return LossMode.GENERAL
    # Outside the iteration's range the frozen step applies, and only the
    # graph has it. LOSS_PER_STEP_LIMIT keeps a propagation well inside.
    if abs(2 * a * d) <= _LOSS_SOLVED_LIMIT:
        return LossMode.SOLVED
    return LossMode.GENERAL


def _is_lossless(alpha):
    """Say whether ``alpha`` is a host zero, which needs no device read.

    A device scalar cannot be tested without synchronizing, so an
    ``mx.array`` is never taken as lossless -- it only means the general
    kernel runs, which is correct at any ``alpha``.

    Emitting only the arm a *lossy* host scalar takes was tried too, since
    ``u = 2*alpha*dz`` is known there as well. It saves two selects and an
    exponential and measured nothing (1.54x against 1.51x, on 5-7% noise):
    what the solved step costs MLX is the iteration, not the arm it drops.

    Args:
        alpha (float or mx.array): Loss coefficient as the caller passed it.

    Returns:
        bool: True when the lossless kernel may be used.
    """
    if isinstance(alpha, mx.array):
        return False
    try:
        return float(alpha) == 0.0
    except (TypeError, ValueError):  # batched: an array of its own
        return False


def _nl_prop_pure(A, A_sq, dz, alpha, V, g, Isat):
    return _nl_step(A, A_sq, dz, alpha, g, Isat, V)


def _nl_prop_lossless_pure(A, A_sq, dz, V, g, Isat):
    return _nl_step_lossless(A, A_sq, dz, g, Isat, V)


def _nl_prop_without_V_pure(A, A_sq, dz, alpha, g, Isat):
    return _nl_step(A, A_sq, dz, alpha, g, Isat)


def _nl_prop_without_V_lossless_pure(A, A_sq, dz, g, Isat):
    return _nl_step_lossless(A, A_sq, dz, g, Isat)


def _nl_prop_c_pure(A1, A_sq_1, A_sq_2, dz, alpha, V, g11, g12, Isat1, Isat2):
    sat = 1 / (1 + A_sq_1 / Isat1 + A_sq_2 / Isat2)
    phase_rate = g11 * A_sq_1 * sat + g12 * A_sq_2 * sat
    return _stepped(A1, dz, phase_rate, alpha * sat, V)


def _nl_prop_without_V_c_pure(A1, A_sq_1, A_sq_2, dz, alpha, g11, g12, Isat1, Isat2):
    sat = 1 / (1 + A_sq_1 / Isat1 + A_sq_2 / Isat2)
    phase_rate = g11 * A_sq_1 * sat + g12 * A_sq_2 * sat
    return _stepped(A1, dz, phase_rate, alpha * sat)


def _square_mod_pure(A, _A_sq):
    return (A * mx.conj(A)).real


def _square_mod_nl_prop_pure(A, dz, alpha, g, Isat):
    A_sq = (A * mx.conj(A)).real
    return _nl_step(A, A_sq, dz, alpha, g, Isat)


def _square_mod_nl_prop_lossless_pure(A, dz, g, Isat):
    A_sq = (A * mx.conj(A)).real
    return _nl_step_lossless(A, A_sq, dz, g, Isat)


def _square_mod_nl_prop_v_pure(A, V, dz, alpha, g, Isat):
    A_sq = (A * mx.conj(A)).real
    return _nl_step(A, A_sq, dz, alpha, g, Isat, V)


def _square_mod_nl_prop_v_lossless_pure(A, V, dz, g, Isat):
    A_sq = (A * mx.conj(A)).real
    return _nl_step_lossless(A, A_sq, dz, g, Isat, V)


def _rabi_turn(angle):
    """Return ``cos(angle) - 1`` and ``sin(angle)`` as device scalars.

    In float64 on the host, then cast: ``-2 sin(angle / 2)^2`` keeps its own
    relative error, which a float32 cosine near 1 does not (``_rotated``).
    On the host, as mx.cos here would evaluate on the GPU and drag a single
    float back, stalling the queue twice per call for 1.6x on the kernel.

    Args:
        angle (float or np.ndarray): The rotation's angle, one per member if batched.

    Returns:
        tuple[mx.array, mx.array]: ``cos(angle) - 1`` and ``sin(angle)``.
    """
    cosm1, sine = templating.rabi_rotation_terms(np.asarray(angle, dtype=np.float64))
    return _to_mx(cosm1), _to_mx(sine)


def _rabi_coupling_pure(A1, A2, cosm1_val, sin_val):
    new_A1 = A1 + (cosm1_val * A1 - 1j * sin_val * A2)
    new_A2 = A2 + (cosm1_val * A2 - 1j * sin_val * A1)
    return new_A1, new_A2


def _reservoir_step_pure(A1, A2, n, *coefficients):
    amplitude, decay, gain, phase_n, phase_i = coefficients
    I0 = A1.real * A1.real + A1.imag * A1.imag + A2.real * A2.real + A2.imag * A2.imag
    theta = phase_n * n + phase_i * I0
    return amplitude * _rotated(A1, theta), amplitude * A2, decay * n + gain * I0


# ── Compiled versions ───────────────────────────────────────────────────────

_c_nl_prop = mx.compile(_nl_prop_pure)
_c_nl_prop_lossless = mx.compile(_nl_prop_lossless_pure)
_c_nl_prop_without_V = mx.compile(_nl_prop_without_V_pure)
_c_nl_prop_without_V_lossless = mx.compile(_nl_prop_without_V_lossless_pure)
_c_nl_prop_c = mx.compile(_nl_prop_c_pure)
_c_nl_prop_without_V_c = mx.compile(_nl_prop_without_V_c_pure)
_c_square_mod = mx.compile(_square_mod_pure)
_c_square_mod_nl_prop = mx.compile(_square_mod_nl_prop_pure)
_c_square_mod_nl_prop_lossless = mx.compile(_square_mod_nl_prop_lossless_pure)
_c_square_mod_nl_prop_v = mx.compile(_square_mod_nl_prop_v_pure)
_c_square_mod_nl_prop_v_lossless = mx.compile(_square_mod_nl_prop_v_lossless_pure)
_c_rabi_coupling = mx.compile(_rabi_coupling_pure)
_c_reservoir_step = mx.compile(_reservoir_step_pure)


# ── Public API (same signatures as other backends, but return new arrays) ───


def nl_prop(
    A: mx.array,
    A_sq: mx.array,
    dz: float,
    alpha: float,
    V: mx.array,
    g: float,
    Isat: float,
) -> mx.array:
    """Apply real space terms with potential.

    Args:
        A (mx.array): The field to propagate
        A_sq (mx.array): The field modulus squared
        dz (float): Propagation step in m
        alpha (float): Losses
        V (mx.array): Potential
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The propagated field.
    """
    if _is_lossless(alpha):
        return _c_nl_prop_lossless(A, A_sq, _to_mx(dz), V, _to_mx(g), _to_mx(Isat))
    return _c_nl_prop(A, A_sq, _to_mx(dz), _to_mx(alpha), V, _to_mx(g), _to_mx(Isat))


def nl_prop_without_V(
    A: mx.array,
    A_sq: mx.array,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Apply real space terms without potential.

    Args:
        A (mx.array): The field to propagate
        A_sq (mx.array): The field modulus squared
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The propagated field.
    """
    if _is_lossless(alpha):
        return _c_nl_prop_without_V_lossless(
            A, A_sq, _to_mx(dz), _to_mx(g), _to_mx(Isat)
        )
    return _c_nl_prop_without_V(
        A, A_sq, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat)
    )


def nl_prop_c(
    A1: mx.array,
    A_sq_1: mx.array,
    A_sq_2: mx.array,
    dz: float,
    alpha: float,
    V: mx.array,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> mx.array:
    """Apply coupled real space terms with potential.

    Args:
        A1 (mx.array): The field to propagate (1st component)
        A_sq_1 (mx.array): The field modulus squared (1st component)
        A_sq_2 (mx.array): The field modulus squared (2nd component)
        dz (float): Propagation step in m
        alpha (float): Losses
        V (mx.array): Potential
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component.

    Returns:
        mx.array: The propagated field.
    """
    return _c_nl_prop_c(
        A1,
        A_sq_1,
        A_sq_2,
        _to_mx(dz),
        _to_mx(alpha),
        V,
        _to_mx(g11),
        _to_mx(g12),
        _to_mx(Isat1),
        _to_mx(Isat2),
    )


def nl_prop_without_V_c(
    A1: mx.array,
    A_sq_1: mx.array,
    A_sq_2: mx.array,
    dz: float,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> mx.array:
    """Apply coupled real space terms without potential.

    Args:
        A1 (mx.array): The field to propagate (1st component)
        A_sq_1 (mx.array): The field modulus squared (1st component)
        A_sq_2 (mx.array): The field modulus squared (2nd component)
        dz (float): Propagation step in m
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component.

    Returns:
        mx.array: The propagated field.
    """
    return _c_nl_prop_without_V_c(
        A1,
        A_sq_1,
        A_sq_2,
        _to_mx(dz),
        _to_mx(alpha),
        _to_mx(g11),
        _to_mx(g12),
        _to_mx(Isat1),
        _to_mx(Isat2),
    )


def square_mod(A: mx.array, A_sq: mx.array) -> mx.array:
    """Compute the square modulus of the field.

    Args:
        A (mx.array): The field
        A_sq (mx.array):
            The modulus squared of the field (unused, kept for API compatibility)

    Returns:
        mx.array: The modulus squared.
    """
    return _c_square_mod(A, A_sq)


# intensity_moments' body: shared_source/intensity_moments.h's group, under
# the signature MLX writes, which takes A as complex64_t and the scalars as
# params (size, weighted_first, weighted_second).
MOMENTS_BODY = """
    threadgroup float shared[MOMENTS][MOMENT_GROUP];
    uint member = threadgroup_position_in_grid.y;
    moments_group((device const float2 *)A, first, second, inverse[member], partials,
                  params[0], params[1], params[2], shared,
                  thread_index_in_threadgroup, threads_per_threadgroup.x,
                  threadgroup_position_in_grid.x, threadgroups_per_grid.x, member);
"""
# Items of a group: moments.GROUP, within the 1024 threads an Apple GPU's
# threadgroup holds (Metal feature set tables, "Maximum threads per
# threadgroup").
_MOMENTS_THREADS = moments.group_size(1024)
# Fewest elements MLX binds an input of as device memory: it declares a smaller
# one constant (max_constant_array_size in MLX's custom_kernel.cpp), which the
# kernel's device pointers cannot take.
_DEVICE_INPUT_SIZE = 8
# What an absent weight is passed as: a device buffer the kernel never reads.
_UNREAD = mx.zeros(_DEVICE_INPUT_SIZE, dtype=mx.float32)


def _device_input(x: mx.array) -> mx.array:
    """Return x, padded to ``_DEVICE_INPUT_SIZE`` elements if it is smaller.

    The kernel reads only x's own elements, so the padding is never read.

    Args:
        x (mx.array): An input of intensity_moments.

    Returns:
        mx.array: x, or a flat copy of it padded with zeros.
    """
    short = _DEVICE_INPUT_SIZE - x.size
    return x if short <= 0 else mx.pad(x.reshape(-1), (0, short))


@functools.lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _moments_scalars(inverse: tuple, params: tuple) -> tuple:
    """Return intensity_moments' saturations and params, one pair per cached value.

    Args:
        inverse (tuple): ``1 / isat`` of each member.
        params (tuple): Points per member, weighted_first, weighted_second.

    Returns:
        tuple: The float32 and int32 mx.arrays.
    """
    return mx.array(inverse, dtype=mx.float32), mx.array(params, dtype=mx.int32)


@functools.cache
def _moments_kernel():
    """Return the intensity_moments Metal kernel, built on first use."""
    return mx.fast.metal_kernel(
        name="nlse_intensity_moments",
        input_names=["A", "first", "second", "inverse", "params"],
        output_names=["partials"],
        source=MOMENTS_BODY,
        header=templating.moments_source(np.complex64, "Metal"),
    )


def intensity_moments(
    A: mx.array,
    members: int,
    first: mx.array | None = None,
    second: mx.array | None = None,
    isat=None,
) -> np.ndarray:
    """Return each member's moments of ``|A|^2`` (kernels/moments.py).

    The OpenCL and CUDA kernel's groups, ``moments.GROUPS`` per member; their
    partials are folded on the host in float64.

    Args:
        A (mx.array): The field, complex64.
        members (int): Equal contiguous blocks A is cut into.
        first (mx.array or None): Real weights of A's size and width.
        second (mx.array or None): Real weights of A's size and width.
        isat (Any): One saturation, or one per member; None for none.

    Returns:
        np.ndarray: ``(members, MOMENTS)`` float64.
    """
    size = moments.member_size(A, members)
    inverse, params = _moments_scalars(
        tuple(1 / moments.member_isat(isat, members)),
        (size, int(first is not None), int(second is not None)),
    )
    partials = _moments_kernel()(
        inputs=[
            _device_input(A),
            _UNREAD if first is None else _device_input(first),
            _UNREAD if second is None else _device_input(second),
            inverse,
            params,
        ],
        grid=(_MOMENTS_THREADS * moments.GROUPS, members, 1),
        threadgroup=(_MOMENTS_THREADS, 1, 1),
        output_shapes=[(members, moments.GROUPS, moments.MOMENTS)],
        output_dtypes=[mx.float32],
    )[0]
    return moments.fold_partials(np.array(partials))


@functools.cache
def _chi_kernel():
    """Return the chi_medium Metal kernel, built on first use."""
    return mx.fast.metal_kernel(
        name="nlse_chi_medium",
        input_names=["A", "potential", "table", "below", "reals", "ints"],
        output_names=["out", "peaks"],
        source=CHI_BODY,
        header=templating.chi_source(np.complex64, "Metal"),
    )


def chi_medium(
    A: mx.array,
    V: mx.array | None,
    dz: float,
    table: mx.array,
    below: mx.array,
    offset: float,
    step: float,
    peak: mx.array,
) -> mx.array:
    """Step A through a chi(I) medium over dz (shared_source/chi_medium.h).

    One launch over every member, each reading its own table when the table
    is batched; peak is raised in place, to the largest of the groups'.

    Args:
        A (mx.array): Field, ``(*batch, *grid)``, complex64.
        V (mx.array or None): Scaled potential, float32 or complex64, of A's
            shape or a trailing part of it.
        dz (float): Step in m, negative to step back.
        table (mx.array): k/2 chi at the nodes, complex64, ``(*batch, points)``
            or ``(points,)`` (kernels/chi.py).
        below (mx.array): ``k/2 (chi(0) - chi[0])``, one per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        peak (mx.array): One float32, raised to the largest ``|A|^2`` read.

    Returns:
        mx.array: A, stepped: a new array.
    """
    name = "chi_medium"
    check_chi_arguments(A, table, below, peak, name)
    kind, size = chi_potential(A, V, name)
    count = A.size
    if count == 0:
        return A
    else:
        groups = -(-count // _CHI_THREADS)
        reals = mx.array([dz, offset, step], dtype=mx.float32)
        ints = mx.array(
            [
                int(kind),
                size,
                count // below.size,
                table.shape[-1],
                int(table.ndim > 1),
                count,
            ],
            dtype=mx.int64,
        )
        out, peaks = _chi_kernel()(
            inputs=[
                _device_input(A),
                _device_input(table if V is None else V),
                _device_input(table),
                _device_input(below),
                _device_input(reals),
                _device_input(ints),
            ],
            grid=(groups * _CHI_THREADS, 1, 1),
            threadgroup=(_CHI_THREADS, 1, 1),
            output_shapes=[A.shape, (groups,)],
            output_dtypes=[A.dtype, mx.float32],
        )
        peak[:] = mx.maximum(peak, mx.max(peaks))
        # One run's steps would otherwise chain into one graph until it ends.
        mx.async_eval(peak)
        return out


@functools.cache
def _noise_scales_kernel():
    """Return the chi_noise_scales Metal kernel, built on first use."""
    return mx.fast.metal_kernel(
        name="nlse_chi_noise_scales",
        input_names=["A", "table", "below", "reals", "ints"],
        output_names=["out"],
        source=NOISE_SCALES_BODY,
        header=templating.chi_source(np.complex64, "Metal"),
    )


def chi_noise_scales(
    A: mx.array,
    table: mx.array,
    below: mx.array,
    offset: float,
    step: float,
    scales: mx.array,
) -> mx.array:
    """Write LossNoise's deviation at each element's ``|A|^2`` into scales.

    The root of ``table`` read by chi_medium's rules, one launch over every
    member (shared_source/chi_medium.h chi_noise_element).

    Args:
        A (mx.array): Field, ``(*batch, *grid)``, complex64.
        table (mx.array): sigma^2 times the variance per quadrature at the
            nodes, float32, ``(*batch, points)`` or ``(points,)``.
        below (mx.array): The zero-intensity value less ``table[..., 0]``, one
            per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        scales (mx.array): float32 map of A's shape, written.

    Returns:
        mx.array: scales, written.
    """
    check_noise_arguments(A, table, below, scales)
    count = A.size
    if count == 0:
        return scales
    else:
        reals = mx.array([offset, step], dtype=mx.float32)
        ints = mx.array(
            [count // below.size, table.shape[-1], int(table.ndim > 1), count],
            dtype=mx.int64,
        )
        out = _noise_scales_kernel()(
            inputs=[
                _device_input(A),
                _device_input(table),
                _device_input(below),
                _device_input(reals),
                _device_input(ints),
            ],
            grid=(-(-count // _CHI_THREADS) * _CHI_THREADS, 1, 1),
            threadgroup=(_CHI_THREADS, 1, 1),
            output_shapes=[A.shape],
            output_dtypes=[mx.float32],
        )[0]
        # As add_noise's A: the whole map takes out's buffer, not a copy.
        scales[:] = out
        return scales


def square_mod_nl_prop(
    A: mx.array,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Compute |A|^2 inline and apply nonlinear propagation without potential.

    Args:
        A (mx.array): The field to propagate
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The propagated field.
    """
    mode = _loss_mode(alpha, dz, g, Isat, A)
    match mode:
        case LossMode.LOSSLESS:
            return _c_square_mod_nl_prop_lossless(
                A, _to_mx(dz), _to_mx(g), _to_mx(Isat)
            )
        case LossMode.SOLVED:
            return _apply_lossy(A, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat))
        case LossMode.GENERAL:
            return _c_square_mod_nl_prop(
                A, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat)
            )


def square_mod_nl_prop_v(
    A: mx.array,
    V: mx.array,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Compute |A|^2 inline and apply nonlinear propagation with potential.

    Args:
        A (mx.array): The field to propagate
        V (mx.array): Potential
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The propagated field.
    """
    mode = _loss_mode(alpha, dz, g, Isat, A, V)
    match mode:
        case LossMode.LOSSLESS:
            return _c_square_mod_nl_prop_v_lossless(
                A, V, _to_mx(dz), _to_mx(g), _to_mx(Isat)
            )
        case LossMode.SOLVED:
            return _apply_lossy(
                A, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat), V
            )
        case LossMode.GENERAL:
            return _c_square_mod_nl_prop_v(
                A, V, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat)
            )


def rabi_coupling(
    A1: mx.array, A2: mx.array, dz: float, omega: float
) -> tuple[mx.array, mx.array]:
    """Apply Rabi coupling term.

    Implement the Rabi hopping term, exchanging density between components.

    Args:
        A1 (mx.array): First field / component
        A2 (mx.array): Second field / component
        dz (float): Solver step
        omega (float): Rabi coupling strength

    Returns:
        tuple[mx.array, mx.array]: The coupled fields (A1, A2).
    """
    return _c_rabi_coupling(A1, A2, *_rabi_turn(omega * dz))


def reservoir_step(
    A1: mx.array, A2: mx.array, n: mx.array, *coefficients: Any
) -> tuple[mx.array, mx.array, mx.array]:
    """Apply the DDGPE reservoir's exact sub-flow over a step.

    Args:
        A1 (mx.array): Exciton component
        A2 (mx.array): Cavity component
        n (mx.array): Reservoir density
        *coefficients (Any):
            amplitude, decay, gain, phase_n and phase_i, each a float or an
            array with one value per member.

    Returns:
        tuple[mx.array, mx.array, mx.array]: New A1, A2 and n: MLX writes
            nothing in place.
    """
    check_reservoir_operands(A1, A2, n, mx.float32)
    return _c_reservoir_step(A1, A2, n, *(_to_mx(v) for v in coefficients))


def rabi_slope(k1, k2, A1, A2, omega):
    """Add the Rabi coupling to the two components' RK4 slopes.

    ``k1 - 1j * omega * A2`` and ``k2 - 1j * omega * A1``: the slope of the
    rotation ``rabi_coupling`` applies over a step. A batched omega
    broadcasts against the components.

    Args:
        k1 (mx.array): Slope of the first component
        k2 (mx.array): Slope of the second component
        A1 (mx.array): First component the slopes were evaluated at
        A2 (mx.array): Second component the slopes were evaluated at
        omega (float or np.ndarray): Rabi coupling strength

    Returns:
        tuple[mx.array, mx.array]: The two slopes with the coupling added.
    """
    rate = -1j * omega
    return k1 + rate * A2, k2 + rate * A1


# ── Fused linear step (FFT + propagator + IFFT) ──────────────────────────────


def _make_linear_step(axes):
    def _linear_step_pure(A, propagator):
        A = mx.fft.fftn(A, axes=axes)
        A = A * propagator
        A = mx.fft.ifftn(A, axes=axes)
        return A

    return mx.compile(_linear_step_pure)


_LINEAR_STEP_CACHE: dict[tuple, object] = {}


def linear_step(
    A: mx.array, propagator: mx.array, plan: tuple, unnorm_ifft: bool = False
) -> mx.array:
    """Apply fused linear propagation step (FFT + propagator + IFFT).

    Args:
        A (mx.array): The field to propagate.
        propagator (mx.array): The propagator matrix.
        plan (tuple): FFT axes (MLX has no plan objects).
        unnorm_ifft (bool): Accepted for signature compatibility with the other fused
            backends and ignored: MLX always normalizes its inverse FFT.
            MLX does not declare supports_unnormalized_ifft, so the solvers
            only ever pass False.

    Returns:
        mx.array: The propagated field.
    """
    if plan not in _LINEAR_STEP_CACHE:
        _LINEAR_STEP_CACHE[plan] = _make_linear_step(plan)
    return _LINEAR_STEP_CACHE[plan](A, propagator)


def _linear_increment_pure(axes: tuple, A: mx.array, increment: mx.array) -> mx.array:
    """Return ``A + IFFT(increment FFT(A))`` over axes, MLX's inverse normalized."""
    return A + mx.fft.ifftn(mx.fft.fftn(A, axes=axes) * increment, axes=axes)


# One compiled graph per FFT axes, as _LINEAR_STEP_CACHE.
_LINEAR_INCREMENT_CACHE: dict[tuple, Callable] = {}


def linear_increment_step(
    A: mx.array, increment: mx.array, plan: tuple, unnorm_ifft: bool = False
) -> mx.array:
    """Return A plus IFFT(increment FFT(A)): complex64's linear step, P = 1 + increment.

    The ``linear_increment_step`` hook ``Backend`` documents.

    Args:
        A (mx.array): The complex64 field.
        increment (mx.array): ``P - 1``, broadcast against A.
        plan (tuple): FFT axes (MLX has no plan objects).
        unnorm_ifft (bool): Accepted for signature compatibility, as in
            :func:`linear_step`, and ignored.

    Returns:
        mx.array: The propagated field.
    """
    if plan not in _LINEAR_INCREMENT_CACHE:
        pure = functools.partial(_linear_increment_pure, plan)
        _LINEAR_INCREMENT_CACHE[plan] = mx.compile(pure)
    return _LINEAR_INCREMENT_CACHE[plan](A, increment)


# ── Fused split step (nl_length == 0 only) ───────────────────────────────────


def _propagate(A, propagator, axes):
    """Return ``A + IFFT((P - 1) FFT(A))``: complex64's linear step by increment.

    Args:
        A (mx.array): The complex64 field.
        propagator (mx.array or tuple):
            ``P - 1`` over the grid, or ``(rows, columns, offsets)``, whose
            ``(rows[:, None] + offsets) * columns`` it is. Decided while tracing.
        axes (tuple): Axes to transform over.

    Returns:
        mx.array: The propagated field.
    """
    spectrum = mx.fft.fftn(A, axes=axes)
    if isinstance(propagator, tuple):
        rows, columns, offsets = propagator
        spectrum = spectrum * (rows[:, None] + offsets) * columns
    else:
        spectrum = spectrum * propagator
    return A + mx.fft.ifftn(spectrum, axes=axes)


def _make_split_step(splitting, has_V, axes, mode=LossMode.GENERAL):
    # Chosen when the graph is compiled, as alpha and dz are host values: a
    # lossless run never traces the iteration (mx.where evaluates both arms), and
    # a solved one goes to the Metal kernel.
    match mode:
        case LossMode.SOLVED:

            def apply_nl(A, dz, alpha, g, Isat, V=None):
                return _apply_lossy(A, dz, alpha, g, Isat, V)
        case LossMode.LOSSLESS:

            def apply_nl(A, dz, alpha, g, Isat, V=None):
                A_sq = (A * mx.conj(A)).real
                return _nl_step_lossless(A, A_sq, dz, g, Isat, V)
        case LossMode.GENERAL:

            def apply_nl(A, dz, alpha, g, Isat, V=None):
                A_sq = (A * mx.conj(A)).real
                return _nl_step(A, A_sq, dz, alpha, g, Isat, V)

    if splitting is Splitting.LIE and not has_V:

        def _pure(A, propagator, dz, alpha, g, Isat):
            A = _propagate(A, propagator, axes)
            return apply_nl(A, dz, alpha, g, Isat)

    elif splitting is Splitting.LIE and has_V:

        def _pure(A, propagator, V_scaled, dz, alpha, g, Isat):
            A = _propagate(A, propagator, axes)
            return apply_nl(A, dz, alpha, g, Isat, V_scaled)

    elif splitting is Splitting.STRANG and not has_V:

        def _pure(A, propagator, dz_half, alpha, g, Isat):
            A = apply_nl(A, dz_half, alpha, g, Isat)
            A = _propagate(A, propagator, axes)
            return apply_nl(A, dz_half, alpha, g, Isat)

    else:  # strang, has_V

        def _pure(A, propagator, V_scaled, dz_half, alpha, g, Isat):
            A = apply_nl(A, dz_half, alpha, g, Isat, V_scaled)
            A = _propagate(A, propagator, axes)
            return apply_nl(A, dz_half, alpha, g, Isat, V_scaled)

    return mx.compile(_pure)


_SPLIT_STEP_CACHE: dict[tuple, object] = {}


def split_step_fused(
    A: mx.array,
    propagator: mx.array,
    V_scaled: mx.array | None,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
    splitting: Splitting,
    plan: tuple,
    unnorm_ifft: bool = False,
    factors: Callable | None = None,
) -> mx.array:
    """Execute fused split step for MLX (nl_length == 0 only).

    Args:
        A (mx.array): The field to propagate.
        propagator (mx.array): P - 1, the propagator less 1: the step adds IFFT((P - 1) FFT(A)).
        V_scaled (mx.array or None): Pre-scaled potential (V * k/2), or None.
        dz (float): Nonlinear step (whole for Lie, half for Strang).
        alpha (float): Loss coefficient (half of total).
        g (float): Nonlinear interaction strength.
        Isat (float): Saturation intensity (converted units).
        splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
        plan (tuple): FFT axes (MLX has no plan objects).
        unnorm_ifft (bool): Accepted for signature compatibility with the other fused
            backends and ignored: MLX always normalizes its inverse FFT.
        factors (callable or None):
            Returns ``(rows, columns, offsets)``, ``P - 1`` as
            ``(rows[:, None] + offsets) * columns`` over one grid, broadcast over a
            batch, or None. Read in its place, which spares the step the grid's 8
            bytes per element.

    Returns:
        mx.array: The propagated field.
    """
    axes = plan
    built = None if factors is None else factors()
    # Keyed on the mode as well, and last: each of the three compiles to its
    # own graph, and the step length decides it as much as alpha does.
    mode = _loss_mode(alpha, dz, g, Isat, A, V_scaled)
    key = (splitting, V_scaled is not None, axes, built is not None, mode)
    if key not in _SPLIT_STEP_CACHE:
        _SPLIT_STEP_CACHE[key] = _make_split_step(
            splitting, V_scaled is not None, axes, mode
        )
    fn = _SPLIT_STEP_CACHE[key]
    if built is not None:
        propagator = built
    if V_scaled is not None:
        return fn(
            A,
            propagator,
            V_scaled,
            _to_mx(dz),
            _to_mx(alpha),
            _to_mx(g),
            _to_mx(Isat),
        )
    return fn(A, propagator, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat))


# ── RK4 utility kernels (stage building and accumulation) ────────────────────


def _rk4_axpy_pure(out, A, c, k):
    return A + c * k


def _rk4_accumulate_pure(acc, w, k):
    return acc + w * k


_c_rk4_axpy = mx.compile(_rk4_axpy_pure)
_c_rk4_accumulate = mx.compile(_rk4_accumulate_pure)


def _hankel_rows(A: mx.array, matrix: mx.array) -> mx.array:
    """Return T applied to each row of A: one real product, ``(2 rows, N) @ T``.

    MLX's matrix product over the real and imaginary parts as rows: 5 to 15
    times radial_product.h's group at 16 to 64 rows; at one row within 5% of it
    at 2048 and 4096 nodes, 42% slower at 1024 (docs/optimization-log.md).

    Args:
        A (mx.array): Complex64 ``(..., N)``.
        matrix (mx.array): ``(N, N)`` float32, symmetric.

    Returns:
        mx.array: ``(..., N)`` complex64.
    """
    nodes = A.shape[-1]
    rows = A.size // nodes
    parts = mx.view(A, mx.float32).reshape(rows, nodes, 2).transpose(0, 2, 1)
    product = (parts.reshape(2 * rows, nodes) @ matrix).reshape(rows, 2, nodes)
    interleaved = mx.contiguous(product.transpose(0, 2, 1)).reshape(rows, 2 * nodes)
    return mx.view(interleaved, mx.complex64).reshape(A.shape)


def radial_multiply(
    A: mx.array,
    multiplier: mx.array,
    matrix: mx.array,
    scale: mx.array,
    increment: bool,
) -> mx.array:
    """Return NLSE_radial's spectral multiplier applied to A, row by row.

    ``[A +] (T (multiplier * (T (scale * A)))) / scale`` over A's last axis,
    as kernels/cpu.py's.

    Args:
        A (mx.array): Field (..., nodes), complex64.
        multiplier (mx.array): (nodes,) spectral multiplier, complex64.
        matrix (mx.array): (nodes, nodes) real symmetric Hankel matrix T.
        scale (mx.array): (nodes,) real scale s.
        increment (bool): Add the product to A rather than return it alone.

    Returns:
        mx.array: The result.
    """
    spectrum = _hankel_rows(A * scale, matrix) * multiplier
    product = _hankel_rows(spectrum, matrix) / scale
    return A + product if increment else product


def rk4_axpy(
    out: mx.array,
    A: mx.array,
    c: float,
    k: mx.array,
) -> mx.array:
    """Compute out = A + c * k element-wise for RK4 stage arguments.

    Args:
        out (mx.array): Output array (unused, kept for API compatibility)
        A (mx.array): Base field
        c (float): Scalar coefficient
        k (mx.array): RK4 slope array

    Returns:
        mx.array: The result A + c * k.
    """
    return _c_rk4_axpy(out, A, _to_mx(c), k)


def rk4_accumulate(
    acc: mx.array,
    w: float,
    k: mx.array,
) -> mx.array:
    """Compute acc + w * k element-wise for RK4 weighted accumulation.

    Args:
        acc (mx.array): Accumulator array
        w (float): Weight coefficient
        k (mx.array): RK4 slope array

    Returns:
        mx.array: The result acc + w * k.
    """
    return _c_rk4_accumulate(acc, _to_mx(w), k)


# ── RK4 nonlinear RHS kernels ────────────────────────────────────────────────


def _rk4_nl_rhs_pure(A_prop, A, A_sq, alpha, g, Isat):
    sat = 1 / (1 + A_sq / Isat)
    return A_prop + (1j * g * A_sq * sat - alpha * sat) * A


def _rk4_nl_rhs_v_pure(A_prop, A, A_sq, V, alpha, g, Isat):
    sat = 1 / (1 + A_sq / Isat)
    return A_prop + (1j * g * A_sq * sat - alpha * sat + 1j * V) * A


def _square_mod_rk4_nl_rhs_pure(A_prop, A, alpha, g, Isat):
    A_sq = (A * mx.conj(A)).real
    sat = 1 / (1 + A_sq / Isat)
    return A_prop + (1j * g * A_sq * sat - alpha * sat) * A


def _square_mod_rk4_nl_rhs_v_pure(A_prop, A, V, alpha, g, Isat):
    A_sq = (A * mx.conj(A)).real
    sat = 1 / (1 + A_sq / Isat)
    return A_prop + (1j * g * A_sq * sat - alpha * sat + 1j * V) * A


def _rk4_nl_rhs_c_pure(A_prop, A_orig, A_sq_1, A_sq_2, alpha, g11, g12, Isat1, Isat2):
    sat = 1 / (1 + A_sq_1 / Isat1 + A_sq_2 / Isat2)
    return A_prop + (1j * (g11 * A_sq_1 + g12 * A_sq_2) * sat - alpha * sat) * A_orig


def _rk4_nl_rhs_c_v_pure(
    A_prop, A_orig, A_sq_1, A_sq_2, V, alpha, g11, g12, Isat1, Isat2
):
    sat = 1 / (1 + A_sq_1 / Isat1 + A_sq_2 / Isat2)
    return (
        A_prop
        + (1j * (g11 * A_sq_1 + g12 * A_sq_2) * sat - alpha * sat + 1j * V) * A_orig
    )


_c_rk4_nl_rhs = mx.compile(_rk4_nl_rhs_pure)
_c_rk4_nl_rhs_v = mx.compile(_rk4_nl_rhs_v_pure)
_c_square_mod_rk4_nl_rhs = mx.compile(_square_mod_rk4_nl_rhs_pure)
_c_square_mod_rk4_nl_rhs_v = mx.compile(_square_mod_rk4_nl_rhs_v_pure)
_c_rk4_nl_rhs_c = mx.compile(_rk4_nl_rhs_c_pure)
_c_rk4_nl_rhs_c_v = mx.compile(_rk4_nl_rhs_c_v_pure)


def rk4_nl_rhs(
    A_prop: mx.array,
    A: mx.array,
    A_sq: mx.array,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Accumulate nonlinear RHS for RK4 (no potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A (mx.array): Original field
        A_sq (mx.array): Field modulus squared
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The updated field.
    """
    return _c_rk4_nl_rhs(A_prop, A, A_sq, _to_mx(alpha), _to_mx(g), _to_mx(Isat))


def rk4_nl_rhs_v(
    A_prop: mx.array,
    A: mx.array,
    A_sq: mx.array,
    V: mx.array,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Accumulate nonlinear RHS for RK4 (with potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A (mx.array): Original field
        A_sq (mx.array): Field modulus squared
        V (mx.array): Potential (pre-scaled)
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The updated field.
    """
    return _c_rk4_nl_rhs_v(A_prop, A, A_sq, V, _to_mx(alpha), _to_mx(g), _to_mx(Isat))


def square_mod_rk4_nl_rhs(
    A_prop: mx.array,
    A: mx.array,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Compute |A|^2 inline and accumulate nonlinear RHS for RK4 (no potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A (mx.array): Original field
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The updated field.
    """
    return _c_square_mod_rk4_nl_rhs(A_prop, A, _to_mx(alpha), _to_mx(g), _to_mx(Isat))


def square_mod_rk4_nl_rhs_v(
    A_prop: mx.array,
    A: mx.array,
    V: mx.array,
    alpha: float,
    g: float,
    Isat: float,
) -> mx.array:
    """Compute |A|^2 inline and accumulate nonlinear RHS for RK4 (with potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A (mx.array): Original field
        V (mx.array): Potential (pre-scaled)
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        mx.array: The updated field.
    """
    return _c_square_mod_rk4_nl_rhs_v(
        A_prop, A, V, _to_mx(alpha), _to_mx(g), _to_mx(Isat)
    )


def rk4_nl_rhs_c(
    A_prop: mx.array,
    A_orig: mx.array,
    A_sq_1: mx.array,
    A_sq_2: mx.array,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> mx.array:
    """Accumulate coupled nonlinear RHS for RK4 (no potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A_orig (mx.array): Original field (this component)
        A_sq_1 (mx.array): Modulus squared of first component
        A_sq_2 (mx.array): Modulus squared of second component
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component

    Returns:
        mx.array: The updated field.
    """
    return _c_rk4_nl_rhs_c(
        A_prop,
        A_orig,
        A_sq_1,
        A_sq_2,
        _to_mx(alpha),
        _to_mx(g11),
        _to_mx(g12),
        _to_mx(Isat1),
        _to_mx(Isat2),
    )


def rk4_nl_rhs_c_v(
    A_prop: mx.array,
    A_orig: mx.array,
    A_sq_1: mx.array,
    A_sq_2: mx.array,
    V: mx.array,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> mx.array:
    """Accumulate coupled nonlinear RHS for RK4 (with potential).

    Args:
        A_prop (mx.array): Linearly propagated field
        A_orig (mx.array): Original field (this component)
        A_sq_1 (mx.array): Modulus squared of first component
        A_sq_2 (mx.array): Modulus squared of second component
        V (mx.array): Potential (pre-scaled)
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component

    Returns:
        mx.array: The updated field.
    """
    return _c_rk4_nl_rhs_c_v(
        A_prop,
        A_orig,
        A_sq_1,
        A_sq_2,
        V,
        _to_mx(alpha),
        _to_mx(g11),
        _to_mx(g12),
        _to_mx(Isat1),
        _to_mx(Isat2),
    )


# ── Fused RK4 split step (nl_length == 0, uncoupled only) ────────────────────


def _make_split_step_rk4(has_V, axes):
    if not has_V:

        def _pure(A, propagator, dz, alpha, g, Isat):
            def rhs(A_in):
                A_prop = mx.fft.fftn(A_in, axes=axes)
                A_prop = A_prop * propagator
                A_prop = mx.fft.ifftn(A_prop, axes=axes)
                A_sq = (A_in * mx.conj(A_in)).real
                sat = 1 / (1 + A_sq / Isat)
                return A_prop + (1j * g * A_sq * sat - alpha * sat) * A_in

            k1 = rhs(A)
            k2 = rhs(A + dz / 2 * k1)
            k3 = rhs(A + dz / 2 * k2)
            k4 = rhs(A + dz * k3)
            return A + dz / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    else:

        def _pure(A, propagator, V_scaled, dz, alpha, g, Isat):
            def rhs(A_in):
                A_prop = mx.fft.fftn(A_in, axes=axes)
                A_prop = A_prop * propagator
                A_prop = mx.fft.ifftn(A_prop, axes=axes)
                A_sq = (A_in * mx.conj(A_in)).real
                sat = 1 / (1 + A_sq / Isat)
                return (
                    A_prop + (1j * g * A_sq * sat - alpha * sat + 1j * V_scaled) * A_in
                )

            k1 = rhs(A)
            k2 = rhs(A + dz / 2 * k1)
            k3 = rhs(A + dz / 2 * k2)
            k4 = rhs(A + dz * k3)
            return A + dz / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return mx.compile(_pure)


_SPLIT_STEP_RK4_CACHE: dict[tuple, object] = {}


def split_step_rk4_fused(
    A: mx.array,
    propagator: mx.array,
    V_scaled: mx.array | None,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
    plan: tuple,
) -> mx.array:
    """Execute a whole fused RK4 step for MLX (nl_length == 0 only).

    Args:
        A (mx.array): The field to propagate.
        propagator (mx.array):
            The RK4 propagator (dispersion operator, not exponentiated).
        V_scaled (mx.array or None): Pre-scaled potential (V * k/2), or None.
        dz (float): Propagation step.
        alpha (float): Loss coefficient (half of total).
        g (float): Nonlinear interaction strength.
        Isat (float): Saturation intensity (converted units).
        plan (tuple): FFT axes (MLX has no plan objects).

    Returns:
        mx.array: The propagated field.
    """
    axes = plan
    key = (V_scaled is not None, axes)
    if key not in _SPLIT_STEP_RK4_CACHE:
        _SPLIT_STEP_RK4_CACHE[key] = _make_split_step_rk4(V_scaled is not None, axes)
    fn = _SPLIT_STEP_RK4_CACHE[key]
    if V_scaled is not None:
        return fn(
            A,
            propagator,
            V_scaled,
            _to_mx(dz),
            _to_mx(alpha),
            _to_mx(g),
            _to_mx(Isat),
        )
    return fn(A, propagator, _to_mx(dz), _to_mx(alpha), _to_mx(g), _to_mx(Isat))


# ── Fused coupled split step (nl_length == 0) ─────────────────────────────


def _components(A, axes):
    """Return a coupled field's two components, from the axis ahead of the grid.

    Args:
        A (mx.array): Coupled field, (..., 2, *grid).
        axes (tuple of int): The grid's axes, negative.

    Returns:
        tuple: The first and the second component, each (..., *grid).
    """
    grid = (slice(None),) * len(axes)
    return A[(..., 0, *grid)], A[(..., 1, *grid)]


def _pair(A1, A2, axes):
    """Return two components stacked into a coupled field, (..., 2, *grid).

    Args:
        A1 (mx.array): The first component.
        A2 (mx.array): The second component.
        axes (tuple of int): The grid's axes, negative.

    Returns:
        mx.array: The coupled field.
    """
    return mx.stack([A1, A2], axis=-1 - len(axes))


def _coupled_nonlinear(A1, A2, dz, medium, potentials):
    """Apply the real-space terms to both components.

    Args:
        A1 (mx.array): First component.
        A2 (mx.array): Second component.
        dz (mx.array): Step of the nonlinear term.
        medium (tuple): alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2.
        potentials (tuple): The two scaled potentials, or empty.

    Returns:
        tuple: The two components after the step.
    """
    alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2 = medium
    sq1 = (A1 * mx.conj(A1)).real
    sq2 = (A2 * mx.conj(A2)).real
    sat = 1 / (1 + sq1 / Isat1 + sq2 / Isat2)
    V1, V2 = potentials if potentials else (None, None)
    return (
        _stepped(A1, dz, (g11 * sq1 + g12 * sq2) * sat, alpha1 * sat, V1),
        _stepped(A2, dz, (g22 * sq2 + g21 * sq1) * sat, alpha2 * sat, V2),
    )


def _coupled_linear(A, propagator, axes):
    """Apply the dispersion by increment: propagator is P - 1 (complex64).

    Args:
        A (mx.array): The coupled field.
        propagator (mx.array): P - 1 of each component.
        axes (tuple): FFT axes.

    Returns:
        mx.array: The field after the linear step.
    """
    return A + mx.fft.ifftn(mx.fft.fftn(A, axes=axes) * propagator, axes=axes)


def _coupled_step(splitting, potential_count, axes, A, propagator, *rest):
    """Run one coupled step: the body mx.compile traces, one graph per shape.

    A whole step (Lie: linear, nonlinear, then the Rabi rotation when its
    cosine less 1 and sine are passed) or a Strang pair of nonlinear halves around
    the linear step, whose rotation the caller applies outside the graph.
    mx.compile traces the arguments it is handed, so an absent potential or
    rotation is an absent argument, resolved while tracing.

    Args:
        splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
        potential_count (int): 2 with a potential, 0 without.
        axes (tuple): FFT axes.
        A (mx.array): The coupled field.
        propagator (mx.array): P - 1 of each component.
        *rest (mx.array): The potentials if any, dz (half of it for Strang),
            the eight medium scalars, then cos - 1 and sin of the Rabi rotation
            if the graph applies it.

    Returns:
        mx.array: The coupled field after the step.
    """
    potentials = rest[:potential_count]
    dz = rest[potential_count]
    medium_end = potential_count + 1 + COUPLED_MEDIUM_SCALARS
    medium = rest[potential_count + 1 : medium_end]
    rotation = rest[medium_end:]
    match splitting:
        case Splitting.LIE:
            A = _coupled_linear(A, propagator, axes)
            A1, A2 = _coupled_nonlinear(*_components(A, axes), dz, medium, potentials)
            if rotation:
                A1, A2 = _rabi_coupling_pure(A1, A2, *rotation)
        case Splitting.STRANG:
            A1, A2 = _coupled_nonlinear(*_components(A, axes), dz, medium, potentials)
            A = _coupled_linear(_pair(A1, A2, axes), propagator, axes)
            A1, A2 = _coupled_nonlinear(*_components(A, axes), dz, medium, potentials)
        case _:
            raise ValueError(f"No fused coupled step for {splitting}")
    return _pair(A1, A2, axes)


def _make_split_step_coupled(splitting, has_V, axes):
    """Compile the fused coupled step for one splitting, with or without a potential."""
    return mx.compile(
        functools.partial(
            _coupled_step, splitting, COUPLED_POTENTIAL_COUNT if has_V else 0, axes
        )
    )


_SPLIT_STEP_COUPLED_CACHE: dict[tuple, Callable] = {}


def split_step_coupled_fused(
    A: mx.array,
    propagator: mx.array,
    V1_scaled: mx.array | None,
    V2_scaled: mx.array | None,
    dz: float,
    alpha1: float,
    alpha2: float,
    g11: float,
    g12: float,
    g21: float,
    g22: float,
    Isat1: float,
    Isat2: float,
    splitting: Splitting,
    plan: tuple,
    omega: float | None = None,
    unnorm_ifft: bool = False,
) -> mx.array:
    """Execute fused coupled split step for MLX (nl_length == 0 only).

    Args:
        A (mx.array): The coupled field (2, ...) to propagate.
        propagator (mx.array): P - 1 of each component: the step adds IFFT((P - 1) FFT(A)).
        V1_scaled (mx.array or None):
            Pre-scaled potential for component 1 (V * k/2), or None.
        V2_scaled (mx.array or None):
            Pre-scaled potential for component 2 (V * k2/2), or None.
        dz (float): Nonlinear step (whole for Lie, half for Strang).
        alpha1 (float): Half-loss, component 1.
        alpha2 (float): Half-loss, component 2.
        g11 (float): Intra-component 1 interaction.
        g12 (float): Cross-component interaction in component 1's equation.
        g21 (float): Cross-component interaction in component 2's equation.
        g22 (float): Intra-component 2 interaction.
        Isat1 (float): Saturation, component 1.
        Isat2 (float): Saturation, component 2.
        splitting (Splitting): ``Splitting.LIE`` or ``Splitting.STRANG``.
        plan (tuple): FFT axes (MLX has no plan objects).
        omega (float or None):
            Rabi coupling (half). None to skip. Rotates over ``dz`` after the
            nonlinear step, and for Strang before the first one too, so the step
            is ``R N L N R``.
        unnorm_ifft (bool): Accepted for signature compatibility with the other fused
            backends and ignored: MLX always normalizes its inverse FFT.

    Returns:
        mx.array: The propagated field.
    """
    if splitting not in (Splitting.LIE, Splitting.STRANG):
        raise ValueError(f"No fused coupled step for {splitting}")
    axes = plan
    has_V = V1_scaled is not None
    has_omega = omega is not None and splitting is Splitting.LIE
    key = (splitting, has_V, axes)
    if key not in _SPLIT_STEP_COUPLED_CACHE:
        _SPLIT_STEP_COUPLED_CACHE[key] = _make_split_step_coupled(
            splitting, has_V, axes
        )
    fn = _SPLIT_STEP_COUPLED_CACHE[key]
    potentials = (V1_scaled, V2_scaled) if has_V else ()
    scalars = tuple(
        _to_mx(value)
        for value in (dz, alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2)
    )
    if omega is None:
        return fn(A, propagator, *potentials, *scalars)
    turn = _rabi_turn(omega * dz)
    if has_omega:
        return fn(A, propagator, *potentials, *scalars, *turn)
    # Strang: the compiled body carries no rotation, so it brackets it.
    A = _pair(*_c_rabi_coupling(*_components(A, axes), *turn), axes)
    A = fn(A, propagator, *potentials, *scalars)
    return _pair(*_c_rabi_coupling(*_components(A, axes), *turn), axes)


# ── Fused coupled RK4 RHS (nl_length == 0) ────────────────────────────────


def _make_rk4_rhs_coupled(has_V, axes):
    if not has_V:

        def _pure(
            A_in,
            propagator,
            alpha1,
            alpha2,
            g11,
            g12,
            g21,
            g22,
            Isat1,
            Isat2,
        ):
            k = mx.fft.fftn(A_in, axes=axes)
            k = k * propagator
            k = mx.fft.ifftn(k, axes=axes)
            a1, a2 = _components(A_in, axes)
            sq1 = (a1 * mx.conj(a1)).real
            sq2 = (a2 * mx.conj(a2)).real
            sat = 1 / (1 + sq1 / Isat1 + sq2 / Isat2)
            interact1 = 1j * (g11 * sq1 + g12 * sq2) * sat
            interact2 = 1j * (g22 * sq2 + g21 * sq1) * sat
            l1, l2 = _components(k, axes)
            k1 = l1 + (interact1 - alpha1 * sat) * a1
            k2 = l2 + (interact2 - alpha2 * sat) * a2
            return _pair(k1, k2, axes)

    else:

        def _pure(
            A_in,
            propagator,
            V1,
            V2,
            alpha1,
            alpha2,
            g11,
            g12,
            g21,
            g22,
            Isat1,
            Isat2,
        ):
            k = mx.fft.fftn(A_in, axes=axes)
            k = k * propagator
            k = mx.fft.ifftn(k, axes=axes)
            a1, a2 = _components(A_in, axes)
            sq1 = (a1 * mx.conj(a1)).real
            sq2 = (a2 * mx.conj(a2)).real
            sat = 1 / (1 + sq1 / Isat1 + sq2 / Isat2)
            interact1 = 1j * (g11 * sq1 + g12 * sq2) * sat
            interact2 = 1j * (g22 * sq2 + g21 * sq1) * sat
            l1, l2 = _components(k, axes)
            k1 = l1 + (interact1 - alpha1 * sat + 1j * V1) * a1
            k2 = l2 + (interact2 - alpha2 * sat + 1j * V2) * a2
            return _pair(k1, k2, axes)

    return mx.compile(_pure)


_RK4_RHS_COUPLED_CACHE: dict[tuple, object] = {}


def rk4_rhs_coupled_fused(
    A_in: mx.array,
    k: mx.array,
    V1_scaled: mx.array | None,
    V2_scaled: mx.array | None,
    propagator: mx.array,
    plan: tuple,
    alpha1: float,
    alpha2: float,
    g11: float,
    g12: float,
    g21: float,
    g22: float,
    Isat1: float,
    Isat2: float,
    unnorm_ifft: bool = False,
) -> mx.array:
    """Execute fused coupled RK4 RHS for MLX (nl_length == 0 only).

    Args:
        A_in (mx.array): Input field (2, ...), not modified.
        k (mx.array): Output buffer. Accepted for signature compatibility with the
            other fused backends and unused: MLX is functional, so the
            result is returned as a new array.
        V1_scaled (mx.array or None): Pre-scaled potential, component 1.
        V2_scaled (mx.array or None): Pre-scaled potential, component 2.
        propagator (mx.array): RK4 propagator (dispersion operator).
        plan (tuple): FFT axes (MLX has no plan objects).
        alpha1 (float): Half-loss, component 1.
        alpha2 (float): Half-loss, component 2.
        g11 (float): Intra-component 1 interaction.
        g12 (float): Cross-component interaction in component 1's equation.
        g21 (float): Cross-component interaction in component 2's equation.
        g22 (float): Intra-component 2 interaction.
        Isat1 (float): Saturation, component 1.
        Isat2 (float): Saturation, component 2.
        unnorm_ifft (bool): Accepted for signature compatibility and ignored: MLX always
            normalizes its inverse FFT.

    Returns:
        mx.array: The RHS result.
    """
    axes = plan
    has_V = V1_scaled is not None
    key = (has_V, axes)
    if key not in _RK4_RHS_COUPLED_CACHE:
        _RK4_RHS_COUPLED_CACHE[key] = _make_rk4_rhs_coupled(has_V, axes)
    fn = _RK4_RHS_COUPLED_CACHE[key]
    a1_mx = _to_mx(alpha1)
    a2_mx = _to_mx(alpha2)
    g11_mx = _to_mx(g11)
    g12_mx = _to_mx(g12)
    g21_mx = _to_mx(g21)
    g22_mx = _to_mx(g22)
    Isat1_mx = _to_mx(Isat1)
    Isat2_mx = _to_mx(Isat2)
    if has_V:
        return fn(
            A_in,
            propagator,
            V1_scaled,
            V2_scaled,
            a1_mx,
            a2_mx,
            g11_mx,
            g12_mx,
            g21_mx,
            g22_mx,
            Isat1_mx,
            Isat2_mx,
        )
    return fn(
        A_in,
        propagator,
        a1_mx,
        a2_mx,
        g11_mx,
        g12_mx,
        g21_mx,
        g22_mx,
        Isat1_mx,
        Isat2_mx,
    )
