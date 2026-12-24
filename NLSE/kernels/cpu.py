import ctypes
import functools
import json
import math
import os
import socket
import time
import weakref
from collections.abc import Callable
from typing import Any, TypeGuard

import numpy as np

from .. import _native
from ..backends import tuning_cache
from ..utils import (
    get_cache_dir,
    machine_identity,
    say,
    usable_cpus,
    write_json_atomically,
)
from . import moments, pair_peak as pair
from .batching import (
    RESERVOIR_PARAMS,
    check_reservoir_operands,
    grid_scales,
    scale_run,
)
from .chi import check_chi_arguments, check_noise_arguments
from .templating import rabi_slope as rabi_slope

_LIB = _native.load_library("cpu")
_LIB.nlse_cpu_span.restype = ctypes.c_size_t
_LIB.nlse_cpu_loss_solved_limit.restype = ctypes.c_double
_LIB.nlse_cpu_isa.restype = ctypes.c_char_p
_LIB.nlse_cpu_grain.argtypes = (ctypes.c_int,)
_LIB.nlse_cpu_grain.restype = ctypes.c_size_t
_LIB.nlse_cpu_set_grain.argtypes = (ctypes.c_int, ctypes.c_size_t)
_LIB.nlse_cpu_set_grain.restype = ctypes.c_int


# Largest |u| = |2*alpha*dz| the series in u are used at (LOSS_SOLVED_LIMIT in
# native/cpu/kernels.h): they hold only while a step takes out a small fraction
# of the intensity. Above it the kernels use the frozen step;
# LOSS_PER_STEP_LIMIT holds a propagation to a quarter of it.
_LOSS_SOLVED_LIMIT = float(_LIB.nlse_cpu_loss_solved_limit())

# Elements per task of the parallel native kernels (SPAN in native/cpu/kernels.h):
# the dispatch is lost against 4096 elements, and a 256x256 field still splits
# into 16 spans.
_SPAN = int(_LIB.nlse_cpu_span())

# The axes of a 2D transform, the only one the blocked step takes: one plane
# (native/cpu/blocked.cpp), the last two of a field; a batch or a coupled
# field is a stack of them.
BLOCKED_AXES = (-2, -1)


# ── Kernels in libnlse_cpu (native/cpu) ─────────────────────────────────────
# Each takes interleaved complex arrays at one width and runs on the library's
# own thread pool; ctypes releases the GIL for the call.


def _bind(name: str, *argtypes) -> Callable:
    """Return the library's function ``name``, typed for ctypes."""
    function = getattr(_LIB, name)
    function.argtypes = argtypes
    function.restype = ctypes.c_int
    return function


def _bind_widths(name: str, *argtypes) -> dict:
    """Return ``{field dtype: function}`` for the c64 and c128 forms of ``name``."""
    return {
        dtype: _bind(f"{name}_{suffix}", *argtypes)
        for dtype, suffix in _NATIVE_WIDTHS.items()
    }


_POINTER, _SIZE, _INT, _DOUBLE, _UINT64 = (
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_uint64,
)
_NATIVE_WIDTHS = {np.dtype(np.complex64): "c64", np.dtype(np.complex128): "c128"}
_STEP_SCALARS = (_DOUBLE,) * 4  # dz, alpha, g, Isat
_NATIVE_NL = _bind_widths(
    "nlse_cpu_square_mod_nl_prop", _POINTER, _SIZE, *_STEP_SCALARS
)
_NATIVE_NL_V = _bind_widths(
    "nlse_cpu_square_mod_nl_prop_v", _POINTER, _POINTER, _INT, _SIZE, *_STEP_SCALARS
)
_NATIVE_PROPAGATOR = _bind_widths(
    "nlse_cpu_apply_propagator", _POINTER, _POINTER, _SIZE
)
# grid, rows, columns, offsets, n_rows, n_columns
_NATIVE_INCREMENT_GRID = _bind(
    "nlse_cpu_increment_grid_c64", *(_POINTER,) * 4, _SIZE, _SIZE
)
# field, scratch, multiplier, count, period, forward and inverse plans
_NATIVE_INCREMENT = _bind(
    "nlse_cpu_linear_increment_c64", *(_POINTER,) * 3, _SIZE, _SIZE, *(_POINTER,) * 2
)
_NATIVE_NL_GIVEN = _bind_widths(
    "nlse_cpu_nl_prop", _POINTER, _POINTER, _POINTER, _INT, _SIZE, *_STEP_SCALARS
)
_COUPLED_SCALARS = (_DOUBLE,) * 7  # dz, alpha, g11, g12, Isat1, Isat2, alpha2
_NATIVE_NL_COUPLED = _bind_widths(
    "nlse_cpu_nl_prop_c",
    _POINTER,
    _POINTER,
    _POINTER,
    _POINTER,
    _INT,
    _SIZE,
    *_COUPLED_SCALARS,
)
# field, potential, complex, count, dz, table, points, offset, step, below
# (re, im), peak (nlse_cpu.h).
_NATIVE_CHI = _bind_widths(
    "nlse_cpu_chi_medium",
    _POINTER,
    _POINTER,
    _INT,
    _SIZE,
    _DOUBLE,
    _POINTER,
    _SIZE,
    *(_DOUBLE,) * 4,
    _POINTER,
)
_NATIVE_SQUARE_MOD = _bind_widths("nlse_cpu_square_mod", _POINTER, _POINTER, _SIZE)
_NATIVE_MOMENTS = _bind_widths(
    "nlse_cpu_intensity_moments", *(_POINTER,) * 4, _SIZE, _SIZE, _POINTER
)
# field, terms, sets, points, members, size, peaks
_NATIVE_PAIR_PEAK = _bind_widths(
    "nlse_cpu_pair_peak", *(_POINTER,) * 2, *(_SIZE,) * 4, _POINTER
)
_NATIVE_AXPY = _bind_widths(
    "nlse_cpu_rk4_axpy", _POINTER, _POINTER, _DOUBLE, _POINTER, _SIZE
)
_NATIVE_RHS = _bind_widths(
    "nlse_cpu_rk4_nl_rhs",
    _POINTER,
    _POINTER,
    _POINTER,
    _POINTER,
    _POINTER,
    _INT,
    _SIZE,
    *(_DOUBLE,) * 5,  # alpha, g11, g12, Isat1, Isat2
)
# A grid medium's step and slope (nlse_cpu.h): the field, k and field for the
# slope, sq1, sq2, potential, complex, count, dz for the step, then alpha, g11,
# g12, Isat1 and Isat2, and alpha2 for the step, one value per element each.
_NATIVE_GRID_NL = _bind_widths(
    "nlse_cpu_grid_nl_prop", *(_POINTER,) * 4, _INT, _SIZE, _DOUBLE, *(_POINTER,) * 6
)
_NATIVE_GRID_RHS = _bind_widths(
    "nlse_cpu_grid_rk4_nl_rhs", *(_POINTER,) * 5, _INT, _SIZE, *(_POINTER,) * 5
)
_NATIVE_RABI = _bind_widths(
    "nlse_cpu_rabi_coupling", _POINTER, _POINTER, _SIZE, _DOUBLE, _DOUBLE
)
# a1, a2, reservoir, count, amplitude, decay, gain, phase_n, phase_i (nlse_cpu.h).
_NATIVE_RESERVOIR = _bind_widths(
    "nlse_cpu_reservoir_step", *(_POINTER,) * 3, _SIZE, *(_DOUBLE,) * 5
)
# field, scales, count, points per grid, seed, draw (nlse_cpu.h).
_NATIVE_NOISE = _bind_widths(
    "nlse_cpu_add_noise", _POINTER, _POINTER, _SIZE, _SIZE, _UINT64, _UINT64
)
# field, scales, count, table, points, offset, step, below (nlse_cpu.h).
_NATIVE_NOISE_SCALES = _bind_widths(
    "nlse_cpu_chi_noise_scales",
    _POINTER,
    _POINTER,
    _SIZE,
    _POINTER,
    _SIZE,
    *(_DOUBLE,) * 3,
)
# field, rows, nodes, packed T, scale, multiplier, increment (nlse_cpu.h).
_NATIVE_RADIAL = _bind_widths(
    "nlse_cpu_radial_multiply", _POINTER, _SIZE, _SIZE, *(_POINTER,) * 3, _INT
)
# matrix, nodes, packed; keyed by the field's dtype, as the product.
_NATIVE_RADIAL_PACK = _bind_widths("nlse_cpu_radial_pack", _POINTER, _SIZE, _POINTER)
_LIB.nlse_cpu_radial_packed_size.argtypes = (_SIZE,)
_LIB.nlse_cpu_radial_packed_size.restype = ctypes.c_size_t
# T's packings, by id(T): each dropped when its T dies (_radial_packed).
_RADIAL_PACKED: dict = {}
# The FMA ceiling's probe (benchmarks/roofline.py) and the floats of its tasks.
_FMA_PROBE = _bind("nlse_cpu_fma_probe", _POINTER, _SIZE, _SIZE)
_LIB.nlse_cpu_fma_probe_floats.argtypes = ()
_LIB.nlse_cpu_fma_probe_floats.restype = ctypes.c_size_t
_FMA_PROBE_FLOATS = _LIB.nlse_cpu_fma_probe_floats()
# The statuses of native/cpu/include/nlse_cpu.h, as the library returns them.
CPU_OK = 0
CPU_NO_THREADS = -1  # the pool could not start: nothing ran
CPU_BAD_ARGUMENT = -2  # a null array or a bad size
CPU_TRANSFORM_FAILED = -3  # a transform of the blocked or increment step
CPU_NO_MEMORY = -4  # a buffer could not be allocated: nothing ran
CPU_HALF_RUN = -5  # a pass failed after others ran: the field is lost
_NATIVE_STATUS = {
    CPU_NO_THREADS: "its thread pool could not start",
    CPU_BAD_ARGUMENT: "a null array or a bad size",
    CPU_TRANSFORM_FAILED: "a transform failed",
    CPU_NO_MEMORY: "not enough memory",
    CPU_HALF_RUN: "a pass failed after others ran, the field is lost",
}
_THREADS_VARIABLE = "NLSE_CPU_THREADS"  # the pool's thread count (docs/environment.md)
_THREADS_MAX = 2**31 - 1  # the C int nlse_cpu_set_threads takes (nlse_cpu.h)

# The streaming kernels' best task size is the machine's: measured once per host
# and thread count, kept in the cache directory. Past 16 SPANs 1024x1024 has
# fewer tasks than an M3 Max has threads, up to 65% slower; below 1 a Zen 2
# gains 1.4% at most (commit 1b804a29's sweep, whose files were not kept).
_GRAIN_SPANS = (1, 4, 16)  # the candidates, in SPANs
_GRAIN_CELLS = 2048 * 2048  # elements timed: 32 MB a complex64 array, past the caches
_GRAIN_ROUNDS = 9  # interleaved; each candidate's fastest is kept
_GRAIN_CACHE = "cpu_kernels.json"
_GRAIN_LOCK = "cpu_kernels.lock"  # held while a process measures them
_GRAIN_LABEL = "CPU kernels"  # as tuning_cache.warn_unwritable names them
# The only grains a cache may hold: the ones _measure_grains picks from.
_GRAIN_CANDIDATES = frozenset(spans * _SPAN for spans in _GRAIN_SPANS)


def _run_propagator(A: np.ndarray, B: np.ndarray, R: np.ndarray) -> None:
    """Multiply A by B in place: apply_propagator, as the grain is timed."""
    kernel = _NATIVE_PROPAGATOR[A.dtype]
    _check(kernel(A.ctypes.data, B.ctypes.data, A.size), "apply_propagator")


def _run_square_mod(A: np.ndarray, B: np.ndarray, R: np.ndarray) -> None:
    """Write |A|^2 into R: square_mod, as the grain is timed."""
    kernel = _NATIVE_SQUARE_MOD[A.dtype]
    _check(kernel(A.ctypes.data, R.ctypes.data, A.size), "square_mod")


def _run_rabi(A: np.ndarray, B: np.ndarray, R: np.ndarray) -> None:
    """Turn A and B by no angle: rabi_coupling, as the grain is timed."""
    kernel = _NATIVE_RABI[A.dtype]
    _check(kernel(A.ctypes.data, B.ctypes.data, A.size, 0.0, 0.0), "rabi_coupling")


def _run_axpy(A: np.ndarray, B: np.ndarray, R: np.ndarray) -> None:
    """Add no B to A: rk4_axpy and rk4_accumulate, as the grain is timed."""
    kernel = _NATIVE_AXPY[A.dtype]
    _check(kernel(A.ctypes.data, A.ctypes.data, 0.0, B.ctypes.data, A.size), "rk4_axpy")


def _run_slope(A: np.ndarray, B: np.ndarray, R: np.ndarray) -> None:
    """Add B's zero slope at intensity R to A: rk4_nl_rhs, as the grain is timed."""
    kernel = _NATIVE_RHS[A.dtype]
    status = kernel(
        A.ctypes.data,
        B.ctypes.data,
        R.ctypes.data,
        None,
        None,
        0,
        A.size,
        0.0,
        0.0,
        0.0,
        np.inf,
        np.inf,
    )
    _check(status, "rk4_nl_rhs")


# name: (NLSE_CPU_GRAIN_* in native/cpu/include/nlse_cpu.h, a call on two
# complex64 arrays and a float32 one, all ones, that leaves them ones).
_GRAIN_KERNELS = {
    "propagator": (0, _run_propagator),
    "square_mod": (1, _run_square_mod),
    "rabi": (2, _run_rabi),
    "axpy": (3, _run_axpy),
    "slope": (4, _run_slope),
}


def dispatched_isa() -> str:
    """Return the instruction set the library dispatched on this machine."""
    return _LIB.nlse_cpu_isa().decode()


def _grain_key() -> str:
    """Return the cache entry the grains are kept under: host, ISA and threads."""
    system, machine = machine_identity()
    isa = dispatched_isa()
    return f"{system}/{machine}/{socket.gethostname()}/{isa}/{_LIB.nlse_cpu_threads()}"


def _time_grain(name: str, arrays: tuple, spans: int) -> float:
    """Return the seconds kernel ``name`` takes on ``arrays`` in tasks of ``spans``."""
    _set_grain(name, spans * _SPAN)
    start = time.perf_counter()
    _GRAIN_KERNELS[name][1](*arrays)
    return time.perf_counter() - start


def _measure_grains() -> dict:
    """Return each kernel's fastest of ``_GRAIN_SPANS`` here, in elements, by name."""
    A = np.ones(_GRAIN_CELLS, np.complex64)
    arrays = (A, np.ones_like(A), np.ones(A.size, np.float32))
    fastest = {
        (name, spans): np.inf for name in _GRAIN_KERNELS for spans in _GRAIN_SPANS
    }
    for r in range(_GRAIN_ROUNDS):
        for name in _GRAIN_KERNELS:
            for spans in _GRAIN_SPANS[:: 1 if r % 2 == 0 else -1]:
                seconds = _time_grain(name, arrays, spans)
                fastest[name, spans] = min(fastest[name, spans], seconds)
    return {
        name: min((fastest[name, spans], spans) for spans in _GRAIN_SPANS)[1] * _SPAN
        for name in _GRAIN_KERNELS
    }


def _read_grains(path) -> dict:
    """Return the cached grains by key: the tables a measurement could have kept.

    Empty if the file cannot be read. Any other entry is dropped, so that nothing
    json cannot write back reaches the file again.
    """
    try:
        with open(path) as f:
            entries = json.load(f)
    except (OSError, ValueError, RecursionError):
        return {}  # unreadable, not JSON, or nested past the recursion limit
    else:
        if not isinstance(entries, dict):
            return {}
        else:
            return {k: grains for k, grains in entries.items() if _measurable(grains)}


def _measurable(grains: object) -> TypeGuard[dict]:
    """Whether ``grains`` names every kernel, each a grain the measurement picks from."""
    return (
        isinstance(grains, dict)
        and grains.keys() == _GRAIN_KERNELS.keys()
        and all(
            type(grain) is int and grain in _GRAIN_CANDIDATES
            for grain in grains.values()
        )
    )


def _grains() -> dict:
    """Return this machine's grain of every streaming kernel, cached or measured.

    NLSE_FORCE_TUNING=1 measures them whatever the cache holds, and keeps them.
    """
    try:
        path = get_cache_dir() / _GRAIN_CACHE
    except OSError:
        return _measure_grains()  # no cache directory: keep nothing
    grains = _cached_grains(path)
    return _measure_and_keep_grains(path) if grains is None else grains


def _cached_grains(path) -> dict | None:
    """Return this key's grains in the cache at ``path``; None to measure them.

    None too under NLSE_FORCE_TUNING=1, which measures whatever the cache holds.
    """
    return (
        None if tuning_cache.forced_tuning() else _read_grains(path).get(_grain_key())
    )


def _measure_and_keep_grains(path) -> dict:
    """Return the grains the cache at ``path`` holds, else measure and add them.

    Read again under the lock: another process may have kept them since the
    miss. Empty, so the library's own, while another process holds the lock:
    two measuring at once would time each other.
    """
    lock = path.with_name(_GRAIN_LOCK)
    # Measured at import: an unwritable directory keeps nothing, unwarned.
    with tuning_cache.measuring(lock, _GRAIN_LABEL, warn=False) as held:
        if not held:
            say(
                "Another process is timing the CPU kernels: this one keeps their default."
            )
            return {}
        kept = _cached_grains(path)
        if kept is not None:
            return kept
        grains = _measure_grains()
        _keep_grains(path, grains)
    return grains


def _keep_grains(path, grains: dict) -> None:
    """Add this key's grains to the cache, read again under the lock to keep the rest."""
    try:
        write_json_atomically(path, {**_read_grains(path), _grain_key(): grains})
    except OSError:
        pass  # an unwritable cache: measured again by the next process


def _native_kernel(table: dict, name: str, A: np.ndarray) -> Callable:
    """Return the form of a kernel for A's width, A being written in place."""
    kernel = table.get(A.dtype)
    if kernel is None:
        raise TypeError(f"{name} takes a complex64 or complex128 field, not {A.dtype}")
    elif not (A.flags.c_contiguous and A.flags.writeable):
        _require_contiguous(name, (A,))
        raise ValueError(f"{name} writes into A, which is read-only")
    else:
        return kernel


def _check(status: int, name: str) -> None:
    """Raise if a native kernel did not run: MemoryError where one may do without it."""
    if status != 0:
        reason = _NATIVE_STATUS.get(status, "an unknown status")
        error = MemoryError if status == CPU_NO_MEMORY else RuntimeError
        raise error(f"{name}: libnlse_cpu returned {status}, {reason}")
    else:
        return


def _set_grain(name: str, elements: int) -> None:
    """Give kernel ``name`` tasks of ``elements``, or raise if it refuses."""
    if _LIB.nlse_cpu_set_grain(_GRAIN_KERNELS[name][0], elements) != 0:
        raise ValueError(f"libnlse_cpu refused a {name} grain of {elements}")
    else:
        return


def _pool_threads() -> int:
    """Return the pool's count: NLSE_CPU_THREADS, else the CPUs usable.

    The blocked step's shares and the threaded transforms run on it too
    (docs/environment.md). A count that is not an integer from 1 to
    _THREADS_MAX raises.
    """
    value = os.environ.get(_THREADS_VARIABLE)
    if value is None:
        return usable_cpus()
    else:
        try:
            count = int(value)
        except ValueError:
            count = 0  # not an integer: refused below with the rest
    if 1 <= count <= _THREADS_MAX:
        return count
    else:
        raise ValueError(
            f"{_THREADS_VARIABLE} must be an integer from 1 to {_THREADS_MAX}, "
            f"not {value!r}"
        )


_check(_LIB.nlse_cpu_set_threads(_pool_threads()), "set_threads")  # before the grains
for _name, _elements in _grains().items():
    _set_grain(_name, _elements)


def _read_only(array, A: np.ndarray, name: str, real: bool) -> np.ndarray:
    """Return ``array`` at A's width, contiguous, one value per element of A.

    The kernels read it with A's flat index. One of another size is broadcast
    to A's shape: a (1, NX) one would otherwise be read past its end.
    """
    width = A.real.dtype if real else A.dtype
    # shortcut: values of another size, width or layout are copied per call;
    # the solver's full-grid potential is A's already. Upgrade: a strided kernel.
    if np.size(array) != A.size:
        array = _broadcast_values(array, A, name)
    return np.ascontiguousarray(array, dtype=width)


def _broadcast_values(array, A: np.ndarray, name: str) -> np.ndarray:
    """Return ``array`` broadcast to A's shape, or raise if it does not broadcast."""
    try:
        return np.broadcast_to(array, A.shape)
    except ValueError:
        raise ValueError(
            f"{name}: {np.shape(array)} values do not broadcast against a field "
            f"of {A.shape}"
        ) from None


def _potential(V, A: np.ndarray, name: str) -> tuple[np.ndarray, int]:
    """Return V at A's width and 1 if it is complex (absorbing), else 0."""
    complex_potential = int(np.iscomplexobj(V))
    return _read_only(V, A, name, real=not complex_potential), complex_potential


def _square_mod_nl_prop(
    A: np.ndarray,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Compute |A|^2 inline and apply nonlinear propagation in a single pass.

    Args:
        A (np.ndarray): The field to propagate (modified in-place)
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A, stepped.
    """
    kernel = _native_kernel(_NATIVE_NL, "square_mod_nl_prop", A)
    _check(kernel(A.ctypes.data, A.size, dz, alpha, g, Isat), "square_mod_nl_prop")
    return A


def _square_mod_nl_prop_v(
    A: np.ndarray,
    V: np.ndarray,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Compute |A|^2 inline and apply nonlinear propagation with potential.

    Args:
        A (np.ndarray): The field to propagate (modified in-place)
        V (np.ndarray): Potential, real or complex, of A's shape
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A, stepped.
    """
    name = "square_mod_nl_prop_v"
    kernel = _native_kernel(_NATIVE_NL_V, name, A)
    V, complex_potential = _potential(V, A, name)
    status = kernel(
        A.ctypes.data, V.ctypes.data, complex_potential, A.size, dz, alpha, g, Isat
    )
    _check(status, name)
    return A


def chi_medium(
    A: np.ndarray,
    V: np.ndarray | None,
    dz: float,
    table: np.ndarray,
    below: np.ndarray,
    offset: float,
    step: float,
    peak: np.ndarray,
) -> np.ndarray:
    """Step A through a chi(I) medium over dz, in place (nlse_cpu_chi_medium_*).

    One call per simulation of a batched table, each on its own rows of A.

    Args:
        A (np.ndarray): Field, of shape ``(*batch, *grid)``, written in place.
        V (np.ndarray or None): Scaled potential, real or complex, broadcast to A.
        dz (float): Step in m, negative to step back.
        table (np.ndarray): k/2 chi at the nodes at A's width, of shape
            ``(*batch, points)``: ``batch`` is A's leading axes, or empty for
            one table.
        below (np.ndarray): ``k/2 (chi(0) - chi[0])``, one per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        peak (np.ndarray): One float32 (``chi_medium.PEAK_DTYPE``), raised to
            the largest ``|A|^2`` read.

    Returns:
        np.ndarray: A, stepped.
    """
    name = "chi_medium"
    kernel = _native_kernel(_NATIVE_CHI, name, A)
    check_chi_arguments(A, table, below, peak, name)
    rows = table.reshape(-1, table.shape[-1])
    fields = A.reshape(len(rows), -1)
    if V is None:
        complex_potential, potentials = 0, [None] * len(rows)
    else:
        V, complex_potential = _potential(V, A, name)
        potentials = [potential.ctypes.data for potential in V.reshape(len(rows), -1)]
    for field, potential, row, low in zip(fields, potentials, rows, below, strict=True):
        status = kernel(
            field.ctypes.data,
            potential,
            complex_potential,
            field.size,
            dz,
            row.ctypes.data,
            row.size,
            offset,
            step,
            low.real,
            low.imag,
            peak.ctypes.data,
        )
        _check(status, name)
    return A


def _nl_prop(
    A: np.ndarray,
    A_sq: np.ndarray,
    dz: float,
    alpha: float,
    V: np.ndarray | None,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Apply real space terms, |A|^2 given.

    Args:
        A (np.ndarray): The field to propagate (modified in-place)
        A_sq (np.ndarray):
            The field modulus squared, or the non-local response to it, one value
            per element of A
        dz (float): Propagation step in m
        alpha (float): Losses
        V (np.ndarray | None): Potential, real or complex, None for none
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A, stepped.
    """
    name = "nl_prop_without_V" if V is None else "nl_prop"
    kernel = _native_kernel(_NATIVE_NL_GIVEN, name, A)
    A_sq = _read_only(A_sq, A, name, real=True)
    V_data, complex_potential = None, 0
    if V is not None:
        V, complex_potential = _potential(V, A, name)
        V_data = V.ctypes.data
    status = kernel(
        A.ctypes.data,
        A_sq.ctypes.data,
        V_data,
        complex_potential,
        A.size,
        dz,
        alpha,
        g,
        Isat,
    )
    _check(status, name)
    return A


def _nl_prop_without_V(
    A: np.ndarray,
    A_sq: np.ndarray,
    dz: float,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Apply real space terms without potential, |A|^2 given.

    Args:
        A (np.ndarray): The field to propagate (modified in-place)
        A_sq (np.ndarray):
            The field modulus squared, or the non-local response to it, one value
            per element of A
        dz (float): Propagation step in m
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A, stepped.
    """
    return _nl_prop(A, A_sq, dz, alpha, None, g, Isat)


def _nl_prop_c(
    A1: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray,
    dz: float,
    alpha: float,
    V: np.ndarray | None,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
    alpha2: float,
) -> np.ndarray:
    """Apply coupled real space terms with potential.

    Args:
        A1 (np.ndarray): The field to propagate (1st component, modified in-place)
        A_sq_1 (np.ndarray):
            The field modulus squared (1st component), one value per element of A1
        A_sq_2 (np.ndarray):
            The field modulus squared (2nd component), one value per element of A1
        dz (float): Propagation step in m
        alpha (float): Losses
        V (np.ndarray | None): Potential, real or complex, None for none
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component
        alpha2 (float): Losses of the second component.

    Returns:
        np.ndarray: A1, stepped.
    """
    name = "nl_prop_without_V_c" if V is None else "nl_prop_c"
    kernel = _native_kernel(_NATIVE_NL_COUPLED, name, A1)
    A_sq_1 = _read_only(A_sq_1, A1, name, real=True)
    A_sq_2 = _read_only(A_sq_2, A1, name, real=True)
    V_data, complex_potential = None, 0
    if V is not None:
        V, complex_potential = _potential(V, A1, name)
        V_data = V.ctypes.data
    status = kernel(
        A1.ctypes.data,
        A_sq_1.ctypes.data,
        A_sq_2.ctypes.data,
        V_data,
        complex_potential,
        A1.size,
        dz,
        alpha,
        g11,
        g12,
        Isat1,
        Isat2,
        alpha2,
    )
    _check(status, name)
    return A1


def _nl_prop_without_V_c(
    A1: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray,
    dz: float,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
    alpha2: float,
) -> np.ndarray:
    """Apply coupled real space terms without potential.

    Args:
        A1 (np.ndarray): The field to propagate (1st component, modified in-place)
        A_sq_1 (np.ndarray):
            The field modulus squared (1st component), one value per element of A1
        A_sq_2 (np.ndarray):
            The field modulus squared (2nd component), one value per element of A1
        dz (float): Propagation step in m
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of first component
        Isat2 (float): Saturation parameter of second component
        alpha2 (float): Losses of the second component.

    Returns:
        np.ndarray: A1, stepped.
    """
    return _nl_prop_c(
        A1, A_sq_1, A_sq_2, dz, alpha, None, g11, g12, Isat1, Isat2, alpha2
    )


def _pointers(arrays: list) -> list:
    """Return each array's data pointer, None for None; the caller keeps them alive."""
    return [None if a is None else a.ctypes.data for a in arrays]


def _grid_step(
    name: str,
    A: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray | None,
    V: np.ndarray | None,
    dz: float,
    medium: tuple,
) -> np.ndarray:
    """Step A in place over a grid medium: every grid_nl_prop form.

    A_sq_2 is the other component's intensity, None for one; ``medium`` is
    (alpha, g11, g12, Isat1, Isat2, alpha2), g12, Isat2 and alpha2 None for one
    component.
    """
    kernel = _native_kernel(_NATIVE_GRID_NL, name, A)
    sq = [
        None if s is None else _read_only(s, A, name, real=True)
        for s in (A_sq_1, A_sq_2)
    ]
    V, complex_potential = (None, 0) if V is None else _potential(V, A, name)
    terms = [None if t is None else _read_only(t, A, name, real=True) for t in medium]
    status = kernel(
        A.ctypes.data,
        *_pointers(sq),
        None if V is None else V.ctypes.data,
        complex_potential,
        A.size,
        dz,
        *_pointers(terms),
    )
    _check(status, name)
    return A


def _grid_slope(
    name: str,
    A_prop: np.ndarray,
    A: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray | None,
    V: np.ndarray | None,
    medium: tuple,
) -> np.ndarray:
    """Add A's nonlinear slope to A_prop over a grid medium: every grid_rk4_nl_rhs.

    As ``_grid_step``, A_sq_1 required: the kernel reads no |A|^2 off A.
    """
    kernel = _native_kernel(_NATIVE_GRID_RHS, name, A_prop)
    A = _read_only(A, A_prop, name, real=False)
    sq = [
        None if s is None else _read_only(s, A_prop, name, real=True)
        for s in (A_sq_1, A_sq_2)
    ]
    V, complex_potential = (None, 0) if V is None else _potential(V, A_prop, name)
    terms = [
        None if t is None else _read_only(t, A_prop, name, real=True) for t in medium
    ]
    status = kernel(
        A_prop.ctypes.data,
        A.ctypes.data,
        *_pointers(sq),
        None if V is None else V.ctypes.data,
        complex_potential,
        A_prop.size,
        *_pointers(terms),
    )
    _check(status, name)
    return A_prop


def _grid_nl_prop(A, A_sq, dz, alpha, V, g, Isat):
    """``nl_prop`` with alpha, g and Isat grids of A's shape (or broadcasting)."""
    return _grid_step(
        "grid_nl_prop", A, A_sq, None, V, dz, (alpha, g, None, Isat, None, None)
    )


def _grid_nl_prop_without_V(A, A_sq, dz, alpha, g, Isat):
    """``nl_prop_without_V`` with alpha, g and Isat grids."""
    medium = (alpha, g, None, Isat, None, None)
    return _grid_step("grid_nl_prop_without_V", A, A_sq, None, None, dz, medium)


def _grid_nl_prop_c(A1, A_sq_1, A_sq_2, dz, alpha, V, g11, g12, Isat1, Isat2, alpha2):
    """``nl_prop_c`` with every medium term a grid."""
    medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
    return _grid_step("grid_nl_prop_c", A1, A_sq_1, A_sq_2, V, dz, medium)


def _grid_nl_prop_without_V_c(
    A1, A_sq_1, A_sq_2, dz, alpha, g11, g12, Isat1, Isat2, alpha2
):
    """``nl_prop_without_V_c`` with every medium term a grid."""
    medium = (alpha, g11, g12, Isat1, Isat2, alpha2)
    return _grid_step("grid_nl_prop_without_V_c", A1, A_sq_1, A_sq_2, None, dz, medium)


def _grid_rk4_nl_rhs(A_prop, A, A_sq, alpha, g, Isat):
    """``rk4_nl_rhs`` with alpha, g and Isat grids."""
    medium = (alpha, g, None, Isat, None)
    return _grid_slope("grid_rk4_nl_rhs", A_prop, A, A_sq, None, None, medium)


def _grid_rk4_nl_rhs_v(A_prop, A, A_sq, V, alpha, g, Isat):
    """``rk4_nl_rhs_v`` with alpha, g and Isat grids."""
    medium = (alpha, g, None, Isat, None)
    return _grid_slope("grid_rk4_nl_rhs_v", A_prop, A, A_sq, None, V, medium)


def _grid_rk4_nl_rhs_c(A_prop, A_orig, A_sq_1, A_sq_2, alpha, g11, g12, Isat1, Isat2):
    """``rk4_nl_rhs_c`` with every medium term a grid."""
    medium = (alpha, g11, g12, Isat1, Isat2)
    return _grid_slope(
        "grid_rk4_nl_rhs_c", A_prop, A_orig, A_sq_1, A_sq_2, None, medium
    )


def _grid_rk4_nl_rhs_c_v(
    A_prop, A_orig, A_sq_1, A_sq_2, V, alpha, g11, g12, Isat1, Isat2
):
    """``rk4_nl_rhs_c_v`` with every medium term a grid."""
    medium = (alpha, g11, g12, Isat1, Isat2)
    return _grid_slope("grid_rk4_nl_rhs_c_v", A_prop, A_orig, A_sq_1, A_sq_2, V, medium)


def square_mod(A: np.ndarray, A_sq: np.ndarray) -> np.ndarray:
    """Compute the square modulus of the field.

    Args:
        A (np.ndarray): The field, complex64 or complex128.
        A_sq (np.ndarray):
            The modulus squared of the field (output buffer): real at A's width,
            contiguous and writable, one value per element of A, any shape.

    Returns:
        np.ndarray: A_sq, written.
    """
    kernel = _NATIVE_SQUARE_MOD.get(A.dtype)
    if kernel is None:
        raise TypeError(
            f"square_mod takes a complex64 or complex128 field, not {A.dtype}"
        )
    elif A_sq.dtype != A.real.dtype:
        raise TypeError(
            f"square_mod writes {A.real.dtype} for a {A.dtype} field, not {A_sq.dtype}"
        )
    elif not (A_sq.size == A.size and A_sq.flags.c_contiguous and A_sq.flags.writeable):
        raise ValueError(
            f"square_mod writes A_sq, which must be contiguous, writable and of "
            f"A's {A.size} values, not {A_sq.size}"
        )
    else:
        A = np.ascontiguousarray(A)
        _check(kernel(A.ctypes.data, A_sq.ctypes.data, A.size), "square_mod")
        return A_sq


def intensity_moments(
    A: np.ndarray,
    members: int,
    first: np.ndarray | None = None,
    second: np.ndarray | None = None,
    isat=None,
) -> np.ndarray:
    """Return each member's moments of ``|A|^2`` (kernels/moments.py), natively.

    One pass over the field on the library's pool, summed in double in blocks
    of a fixed size: the same for a member alone and in a batch.

    Args:
        A (np.ndarray): The field, complex64 or complex128.
        members (int): Equal contiguous blocks A is cut into.
        first (np.ndarray or None): Real weights of A's size and width.
        second (np.ndarray or None): Real weights of A's size and width.
        isat (Any): One saturation, or one per member; None for none.

    Returns:
        np.ndarray: ``(members, MOMENTS)`` float64.
    """
    name = "intensity_moments"
    kernel = _NATIVE_MOMENTS.get(A.dtype)
    if kernel is None:
        raise TypeError(f"{name} takes a complex64 or complex128 field, not {A.dtype}")
    size = moments.member_size(A, members)
    A = np.ascontiguousarray(A)
    weights = [
        None if grid is None else _read_only(grid, A, name, real=True)
        for grid in (first, second)
    ]
    saturation = moments.member_isat(isat, members)
    out = np.empty((members, moments.MOMENTS))
    status = kernel(
        A.ctypes.data,
        *(None if grid is None else grid.ctypes.data for grid in weights),
        saturation.ctypes.data,
        members,
        size,
        out.ctypes.data,
    )
    _check(status, name)
    return out


def pair_peak(A: np.ndarray, terms: pair.PairTerms) -> np.ndarray:
    """Return each member's fastest interaction rate (kernels/pair_peak.py), natively.

    One pass over the field on the library's pool, in double at either width.

    Args:
        A (np.ndarray): The coupled field, complex64 or complex128.
        terms (pair.PairTerms): Its medium, float64.

    Returns:
        np.ndarray: ``(members,)`` float64.
    """
    name = "pair_peak"
    kernel = _NATIVE_PAIR_PEAK.get(A.dtype)
    if kernel is None:
        raise TypeError(f"{name} takes a complex64 or complex128 field, not {A.dtype}")
    elif terms.values.dtype != np.float64:
        raise TypeError(f"{name} takes float64 terms, not {terms.values.dtype}")
    else:
        size, members = pair.member_points(A, terms), len(terms.scale)
        A = np.ascontiguousarray(A)
        peaks = np.empty(members)
        status = kernel(
            A.ctypes.data,
            terms.values.ctypes.data,
            *terms.values.shape[:2],
            members,
            size,
            peaks.ctypes.data,
        )
        _check(status, name)
        return terms.scale * peaks


def _rabi_coupling(
    A1: np.ndarray, A2: np.ndarray, dz: float, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Rabi coupling term.

    Implement the Rabi hopping term, exchanging density between components:
    A1 = cos(omega dz) A1 - i sin(omega dz) A2, and A2 alike, in double
    arithmetic at either width (native/cpu/include/nlse_cpu.h).

    Args:
        A1 (np.ndarray): First field / component (modified in-place)
        A2 (np.ndarray):
            Second field / component, of A1's dtype and size (modified in-place)
        dz (float): Solver step
        omega (float): Rabi coupling strength

    Returns:
        tuple[np.ndarray, np.ndarray]: A1 and A2, coupled.
    """
    name = "rabi_coupling"
    kernel = _native_kernel(_NATIVE_RABI, name, A1)
    _native_kernel(_NATIVE_RABI, name, A2)
    if A2.dtype != A1.dtype or A2.size != A1.size:
        raise TypeError(
            f"{name} couples components of one dtype and size, not {A1.dtype} "
            f"{A1.shape} and {A2.dtype} {A2.shape}"
        )
    elif np.may_share_memory(A1, A2):
        raise ValueError(f"{name} writes A1 and A2, which overlap")
    else:
        _check(kernel(A1.ctypes.data, A2.ctypes.data, A1.size, dz, omega), name)
        return A1, A2


def _reservoir_step(
    A1: np.ndarray,
    A2: np.ndarray,
    n: np.ndarray,
    amplitude: float,
    decay: float,
    gain: float,
    phase_n: float,
    phase_i: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the DDGPE reservoir's exact sub-flow over a step, in place.

    From the old values, with I0 = |A1|^2 + |A2|^2: A1 = amplitude
    exp(i (phase_n n + phase_i I0)) A1, A2 = amplitude A2 and
    n = decay n + gain I0, in double arithmetic at either width
    (native/cpu/include/nlse_cpu.h).

    Args:
        A1 (np.ndarray): Exciton component (modified in-place)
        A2 (np.ndarray):
            Cavity component, of A1's dtype and size (modified in-place)
        n (np.ndarray):
            Reservoir density, of A1's size and real width (modified in-place)
        amplitude (float): Factor of both components' amplitudes
        decay (float): Factor of the old density in the new
        gain (float): Factor of the old intensity in the new density
        phase_n (float): Phase of A1 per unit of the old density
        phase_i (float): Phase of A1 per unit of the old intensity

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: A1, A2 and n, mapped.
    """
    name = "reservoir_step"
    kernel = _native_kernel(_NATIVE_RESERVOIR, name, A1)
    _native_kernel(_NATIVE_RESERVOIR, name, A2)
    _check_density(n, A1, name)
    if A2.dtype != A1.dtype or A2.size != A1.size:
        raise TypeError(
            f"{name} maps components of one dtype and size, not {A1.dtype} "
            f"{A1.shape} and {A2.dtype} {A2.shape}"
        )
    elif (
        np.may_share_memory(A1, A2)
        or np.may_share_memory(A1, n)
        or np.may_share_memory(A2, n)
    ):
        raise ValueError(f"{name} writes A1, A2 and n, two of which overlap")
    else:
        coefficients = (amplitude, decay, gain, phase_n, phase_i)
        pointers = (A1.ctypes.data, A2.ctypes.data, n.ctypes.data)
        _check(kernel(*pointers, A1.size, *coefficients), name)
        return A1, A2, n


def _check_density(n: np.ndarray, A1: np.ndarray, name: str) -> None:
    """Refuse a reservoir the kernel cannot write: one real per element of A1.

    Args:
        n (np.ndarray): The reservoir density.
        A1 (np.ndarray): The component n goes with.
        name (str): The kernel's name, for the message.

    Raises:
        TypeError: If n is not of A1's size and real width.
        ValueError: If n is not C-contiguous and writeable.
    """
    if n.dtype != A1.real.dtype or n.size != A1.size:
        raise TypeError(
            f"{name} takes n of {A1.real.dtype} and {A1.size} elements, not "
            f"{n.dtype} {n.shape}"
        )
    elif not (n.flags.c_contiguous and n.flags.writeable):
        _require_contiguous(name, (n,))
        raise ValueError(f"{name} writes into n, which is read-only")
    else:
        return


def add_noise(
    A: np.ndarray, grid_rank: int, scales: np.ndarray, seed: int, draw: int
) -> None:
    """Add complex Gaussian noise to A, in place: Philox4x32-10 and Box-Muller.

    The generator of native/cpu/noise.cpp, whose bits the OpenCL and CUDA
    kernels repeat for the same seed and draw.

    Args:
        A (np.ndarray): The field, complex64 or complex128, contiguous.
        grid_rank (int): Number of grid axes, the last ones of A.
        scales (np.ndarray): Each quadrature's standard deviation, rounded to
            A's width: one per grid, of shape ``A.shape[:-grid_rank]``, or one
            per element, of A's shape. A map at A's width is read in place.
        seed (int): The generator's key, in [0, 2**64).
        draw (int): The draw's index, in [0, 2**64): a new one per call.

    Raises:
        ValueError: If scales is neither one value per grid nor one per element.
    """
    kernel = _native_kernel(_NATIVE_NOISE, "add_noise", A)
    values = grid_scales(scales, A.shape, grid_rank, A.real.dtype)
    size = scale_run(values.shape, A.shape, grid_rank)
    _check(
        kernel(A.ctypes.data, values.ctypes.data, A.size, size, seed, draw),
        "add_noise",
    )


def chi_noise_scales(
    A: np.ndarray,
    table: np.ndarray,
    below: np.ndarray,
    offset: float,
    step: float,
    scales: np.ndarray,
) -> np.ndarray:
    """Write LossNoise's deviation at each element's ``|A|^2`` into scales.

    nlse_cpu_chi_noise_scales_*, one call per table of a batched one: the
    root of ``table`` read by chi_medium's rules (shared_source/chi_medium.h).

    Args:
        A (np.ndarray): Field, ``(*batch, *grid)``, read.
        table (np.ndarray): sigma^2 times the variance per quadrature at the
            nodes, real at A's width, ``(*batch, points)`` or ``(points,)``.
        below (np.ndarray): The zero-intensity value less ``table[..., 0]``,
            one per table, flat.
        offset (float): Node coordinate of ``|A|^2 = 1``.
        step (float): ln I between nodes.
        scales (np.ndarray): Map of A's shape at its real width, contiguous,
            written.

    Returns:
        np.ndarray: scales, written.
    """
    name = "chi_noise_scales"
    kernel = _native_kernel(_NATIVE_NOISE_SCALES, name, A)
    check_noise_arguments(A, table, below, scales)
    _require_contiguous(name, (scales,))
    rows = table.reshape(-1, table.shape[-1])
    fields = np.ascontiguousarray(A).reshape(len(rows), -1)
    maps = scales.reshape(len(rows), -1)
    for field, out, row, low in zip(fields, maps, rows, below, strict=True):
        status = kernel(
            field.ctypes.data,
            out.ctypes.data,
            field.size,
            np.ascontiguousarray(row).ctypes.data,
            row.size,
            offset,
            step,
            low,
        )
        _check(status, name)
    return scales


def _apply_propagator(A: np.ndarray, propagator: np.ndarray) -> np.ndarray:
    """Multiply A by propagator in-place, avoiding numpy temporaries.

    Args:
        A (np.ndarray): The field array (modified in-place)
        propagator (np.ndarray): The propagator array, one value per element of A

    Returns:
        np.ndarray: A, multiplied.
    """
    name = "apply_propagator"
    kernel = _native_kernel(_NATIVE_PROPAGATOR, name, A)
    propagator = _read_only(propagator, A, name, real=False)
    _check(kernel(A.ctypes.data, propagator.ctypes.data, A.size), name)
    return A


def _radial_packed(matrix: np.ndarray, nodes: int, field: np.dtype) -> np.ndarray:
    """Return T in the tiles the native product reads, packed once per array.

    Args:
        matrix (np.ndarray): T, nodes * nodes entries, C-contiguous at the
            field's real width.
        nodes (int): Nodes of the field's last axis.
        field (np.dtype): Complex dtype of the field.

    Returns:
        np.ndarray: The packing (nlse_cpu_radial_pack), kept while ``matrix`` lives.
    """
    key = id(matrix)
    if key not in _RADIAL_PACKED:
        packed = np.empty(_LIB.nlse_cpu_radial_packed_size(nodes), matrix.dtype)
        pack = _NATIVE_RADIAL_PACK[field]
        _check(pack(matrix.ctypes.data, nodes, packed.ctypes.data), "radial_pack")
        _RADIAL_PACKED[key] = packed
        weakref.finalize(matrix, _RADIAL_PACKED.pop, key, None).atexit = False
    return _RADIAL_PACKED[key]


def radial_multiply(
    A: np.ndarray,
    multiplier: np.ndarray,
    matrix: np.ndarray,
    scale: np.ndarray,
    increment: bool,
) -> np.ndarray:
    """Apply NLSE_radial's spectral multiplier to A in place, row by row.

    A <- [A +] (T (multiplier * (T (scale * A)))) / scale over A's last axis:
    the quasi-discrete Hankel transform, its multiplier and its inverse. T is
    packed into tiles on its first call and the packing kept while T lives:
    write a new array, not into this one, to change T.

    Args:
        A (np.ndarray): Field (..., nodes), modified in place.
        multiplier (np.ndarray): (nodes,) spectral multiplier, at A's width.
        matrix (np.ndarray): (nodes, nodes) real symmetric Hankel matrix T.
        scale (np.ndarray): (nodes,) real scale s.
        increment (bool): Add the product to A rather than replace A.

    Returns:
        np.ndarray: A, written.

    Raises:
        ValueError: If an operand's size is not the nodes'.
    """
    name = "radial_multiply"
    kernel = _native_kernel(_NATIVE_RADIAL, name, A)
    nodes = A.shape[-1]
    sizes = (np.size(multiplier), np.size(scale), np.size(matrix))
    if sizes != (nodes, nodes, nodes * nodes):
        raise ValueError(f"{name} takes operands of {nodes} nodes, A's last axis")
    else:
        multiplier = np.ascontiguousarray(multiplier, dtype=A.dtype)
        matrix = np.ascontiguousarray(matrix, dtype=A.real.dtype)
        scale = np.ascontiguousarray(scale, dtype=A.real.dtype)
    packed = _radial_packed(matrix, nodes, A.dtype)
    _check(
        kernel(
            A.ctypes.data,
            A.size // nodes,
            nodes,
            packed.ctypes.data,
            scale.ctypes.data,
            multiplier.ctypes.data,
            int(increment),
        ),
        name,
    )
    return A


def rk4_axpy(
    out: np.ndarray,
    A: np.ndarray,
    c: float,
    k: np.ndarray,
) -> np.ndarray:
    """Compute out = A + c * k element-wise for RK4 stage arguments.

    Args:
        out (np.ndarray): Output array (modified in-place); may be A or k
        A (np.ndarray): Base field, one value per element of out
        c (float): Scalar coefficient, rounded to out's width
        k (np.ndarray): RK4 slope array, one value per element of out

    Returns:
        np.ndarray: out, written.
    """
    name = "rk4_axpy"
    kernel = _native_kernel(_NATIVE_AXPY, name, out)
    A = _read_only(A, out, name, real=False)
    k = _read_only(k, out, name, real=False)
    _check(kernel(out.ctypes.data, A.ctypes.data, c, k.ctypes.data, out.size), name)
    return out


def rk4_accumulate(
    acc: np.ndarray,
    w: float,
    k: np.ndarray,
) -> np.ndarray:
    """Compute acc += w * k element-wise for RK4 weighted accumulation.

    Args:
        acc (np.ndarray): Accumulator array (modified in-place)
        w (float): Weight coefficient, rounded to acc's width
        k (np.ndarray): RK4 slope array, one value per element of acc

    Returns:
        np.ndarray: acc, accumulated.
    """
    name = "rk4_accumulate"
    kernel = _native_kernel(_NATIVE_AXPY, name, acc)
    k = _read_only(k, acc, name, real=False)
    _check(kernel(acc.ctypes.data, acc.ctypes.data, w, k.ctypes.data, acc.size), name)
    return acc


def _add_slope(
    name: str,
    A_prop: np.ndarray,
    A: np.ndarray,
    A_sq_1: np.ndarray | None,
    A_sq_2: np.ndarray | None,
    V: np.ndarray | None,
    scalars: tuple,
) -> np.ndarray:
    """Add A's nonlinear slope to A_prop, in place: every rk4_nl_rhs form.

    |A|^2 is read off A where A_sq_1 is None, else from A_sq_1; A_sq_2 is the
    other component's, None for one. ``scalars`` is (alpha, g11, g12, Isat1,
    Isat2), g12 and Isat2 unread without A_sq_2.
    """
    kernel = _native_kernel(_NATIVE_RHS, name, A_prop)
    A = _read_only(A, A_prop, name, real=False)
    sq = [
        None if s is None else _read_only(s, A_prop, name, real=True)
        for s in (A_sq_1, A_sq_2)
    ]
    if V is None:
        V_data, complex_potential = None, 0
    else:
        V, complex_potential = _potential(V, A_prop, name)
        V_data = V.ctypes.data
    status = kernel(
        A_prop.ctypes.data,
        A.ctypes.data,
        *_pointers(sq),
        V_data,
        complex_potential,
        A_prop.size,
        *scalars,
    )
    _check(status, name)
    return A_prop


def _rk4_nl_rhs(
    A_prop: np.ndarray,
    A: np.ndarray,
    A_sq: np.ndarray,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Add the RK4 nonlinear slope, |A|^2 given.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A (np.ndarray): Original field, one value per element of A_prop
        A_sq (np.ndarray):
            The field modulus squared, or the non-local response to it, one value
            per element of A_prop
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    return _add_slope(
        "rk4_nl_rhs", A_prop, A, A_sq, None, None, (alpha, g, 0.0, Isat, np.inf)
    )


def _rk4_nl_rhs_v(
    A_prop: np.ndarray,
    A: np.ndarray,
    A_sq: np.ndarray,
    V: np.ndarray,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Add the RK4 nonlinear slope with a potential, |A|^2 given.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A (np.ndarray): Original field, one value per element of A_prop
        A_sq (np.ndarray):
            The field modulus squared, or the non-local response to it, one value
            per element of A_prop
        V (np.ndarray): Potential (pre-scaled), real or complex
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    return _add_slope(
        "rk4_nl_rhs_v", A_prop, A, A_sq, None, V, (alpha, g, 0.0, Isat, np.inf)
    )


def _square_mod_rk4_nl_rhs(
    A_prop: np.ndarray,
    A: np.ndarray,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Add the RK4 nonlinear slope, |A|^2 read off A.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A (np.ndarray): Original field, one value per element of A_prop
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    return _add_slope(
        "square_mod_rk4_nl_rhs",
        A_prop,
        A,
        None,
        None,
        None,
        (alpha, g, 0.0, Isat, np.inf),
    )


def _square_mod_rk4_nl_rhs_v(
    A_prop: np.ndarray,
    A: np.ndarray,
    V: np.ndarray,
    alpha: float,
    g: float,
    Isat: float,
) -> np.ndarray:
    """Add the RK4 nonlinear slope with a potential, |A|^2 read off A.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A (np.ndarray): Original field, one value per element of A_prop
        V (np.ndarray): Potential (pre-scaled), real or complex
        alpha (float): Losses
        g (float): Interactions
        Isat (float): Saturation

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    return _add_slope(
        "square_mod_rk4_nl_rhs_v",
        A_prop,
        A,
        None,
        None,
        V,
        (alpha, g, 0.0, Isat, np.inf),
    )


def _rk4_nl_rhs_c(
    A_prop: np.ndarray,
    A_orig: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> np.ndarray:
    """Add the coupled RK4 nonlinear slope of one component.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A_orig (np.ndarray):
            Original field (this component), one value per element of A_prop
        A_sq_1 (np.ndarray):
            Modulus squared of this component, one value per element of A_prop
        A_sq_2 (np.ndarray):
            Modulus squared of the other component, one value per element of A_prop
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of this component
        Isat2 (float): Saturation parameter of the other component

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    scalars = (alpha, g11, g12, Isat1, Isat2)
    return _add_slope("rk4_nl_rhs_c", A_prop, A_orig, A_sq_1, A_sq_2, None, scalars)


def _rk4_nl_rhs_c_v(
    A_prop: np.ndarray,
    A_orig: np.ndarray,
    A_sq_1: np.ndarray,
    A_sq_2: np.ndarray,
    V: np.ndarray,
    alpha: float,
    g11: float,
    g12: float,
    Isat1: float,
    Isat2: float,
) -> np.ndarray:
    """Add the coupled RK4 nonlinear slope of one component, with a potential.

    Args:
        A_prop (np.ndarray): Linearly propagated field (modified in-place)
        A_orig (np.ndarray):
            Original field (this component), one value per element of A_prop
        A_sq_1 (np.ndarray):
            Modulus squared of this component, one value per element of A_prop
        A_sq_2 (np.ndarray):
            Modulus squared of the other component, one value per element of A_prop
        V (np.ndarray): Potential (pre-scaled), real or complex
        alpha (float): Losses
        g11 (float): Intra-component interactions
        g12 (float): Inter-component interactions
        Isat1 (float): Saturation parameter of this component
        Isat2 (float): Saturation parameter of the other component

    Returns:
        np.ndarray: A_prop, the slope added.
    """
    scalars = (alpha, g11, g12, Isat1, Isat2)
    return _add_slope("rk4_nl_rhs_c_v", A_prop, A_orig, A_sq_1, A_sq_2, V, scalars)


# ── Broadcasting over a batch of simulations ────────────────────────────────
# The kernels take one value per scalar parameter, so loop over the batch and
# call the kernel once per slice: a few extra dispatches per step. A batched
# field against a shared propagator reuses the propagator, not index past it.


def _collapse_singletons(args, scalar_positions):
    """Hand each one-value array parameter over as that value.

    One value applies to every point whatever its shape, so the kernel takes
    the field in one call. Left an array, ``np.array([0.1])`` sent a (256, 256)
    field through the loop one row at a time: 29 ms a call instead of 0.17.
    A kernel takes one value where a scalar goes, so nothing is lost.
    """
    return [
        a.reshape(-1)[0]
        if i in scalar_positions and isinstance(a, np.ndarray) and a.size == 1
        else a
        for i, a in enumerate(args)
    ]


def _batch_len(args, scalar_positions):
    """Return the length of the field's leading axis if a parameter is an array.

    Any array-valued parameter left by ``_collapse_singletons`` holds several
    values, so the loop is needed: ctypes refuses one at a scalar position.

    The length is the field's, not the parameter's: under numpy's rules a
    parameter may hold one value along an axis the field is batched over.
    """
    field = args[0]
    n = 0
    for i in scalar_positions:
        value = args[i]
        if isinstance(value, np.ndarray) and value.ndim > 0:
            n = field.shape[0]
            if value.ndim >= field.ndim and value.shape[0] not in (1, n):
                raise ValueError(
                    f"a parameter of shape {value.shape} does not broadcast "
                    f"against a field of shape {field.shape}"
                )
    return n


def _pick_scalar(value, b, batched_ndim):
    """Take simulation b's share of a possibly-broadcast parameter.

    Peels the leading axis of a parameter that reaches the field's. One value
    left is handed back as a scalar; what is still an array varies over a
    further batch axis.
    """
    if not isinstance(value, np.ndarray):
        return value
    if 0 < value.ndim >= batched_ndim:
        value = value[b if value.shape[0] > 1 else 0]
    return value.reshape(-1)[0] if value.size == 1 else value


def _shared_grid_batch_len(args, scalar_positions):
    """Return the batch size implied by the field alone, or 0.

    A batch does not need a batched parameter: running several initial
    conditions through identical physics leaves every parameter scalar and
    only the field carries the extra axis. The kernels index the field and
    any shared grid (a potential, a nonlinear profile) with the same flat
    index, so that case has to be looped over too.
    """
    field = args[0]
    if not isinstance(field, np.ndarray):
        return 0
    for i, value in enumerate(args):
        if i in scalar_positions or not isinstance(value, np.ndarray):
            continue
        if 0 < value.ndim < field.ndim:
            return field.shape[0]
    return 0


def _pick_field(value, b, field_shape):
    """Take simulation b's slice of a field, if the field is batched.

    Compares against the primary field's ndim rather than the leading
    dimension, so a shared grid is never sliced just because its first axis
    happens to equal the batch size. A leading axis of one broadcasts, as
    in numpy, so every simulation takes that one slice.

    Raises:
        ValueError: If the leading axis is neither one nor the batch size.
    """
    if isinstance(value, np.ndarray) and value.ndim == len(field_shape):
        lead = value.shape[0]
        if lead not in (1, field_shape[0]):
            raise ValueError(
                f"a field of shape {value.shape} does not broadcast against a "
                f"batch of shape {field_shape}: its leading axis {lead} is "
                f"neither 1 nor {field_shape[0]}"
            )
        return value[b if lead > 1 else 0]
    return value


def _require_contiguous(name, arrays):
    """Refuse an array these kernels would write to and then discard.

    The library writes by raw address as if the array were C-contiguous, so
    a strided view would have the wrong elements written, with no error. A
    batched coupled component, (B, NX) out of (B, 2, NX), is that shape.

    Only the arrays written through are checked. The read-only ones may
    be strided freely.

    Args:
        name (str): Kernel name, for the message.
        arrays (sequence): The arguments the kernel writes into.
    """
    for i, array in enumerate(arrays):
        if isinstance(array, np.ndarray) and not array.flags.c_contiguous:
            raise ValueError(
                f"{name} would write to a non-contiguous array (argument "
                f"{i}, shape {array.shape}, strides {array.strides}): the "
                f"library writes by raw address as if it were C-contiguous, so "
                f"the wrong elements would be written. Pass "
                f"np.ascontiguousarray(...) and write the result back."
            )


def _pick_member(args, b, scalar_positions):
    """Return the arguments of simulation b along the field's leading axis."""
    field_shape = args[0].shape
    return [
        _pick_scalar(a, b, len(field_shape))
        if i in scalar_positions
        else _pick_field(a, b, field_shape)
        for i, a in enumerate(args)
    ]


def _broadcast_batch(*scalar_positions, n_outputs=1):
    """Wrap a kernel so broadcast scalar parameters are looped over."""
    positions = frozenset(scalar_positions)

    def decorator(kernel):
        @functools.wraps(kernel)
        def wrapper(*args):
            _require_contiguous(kernel.__name__, args[:n_outputs])
            args = _collapse_singletons(args, positions)
            n = _batch_len(args, positions) or _shared_grid_batch_len(args, positions)
            if n == 0:
                return kernel(*args)
            # A member that is itself a batch (a second batch axis) goes
            # through the wrapper again; every member has the first one's shape.
            first = _pick_member(args, 0, positions)
            nested = _batch_len(first, positions) or _shared_grid_batch_len(
                first, positions
            )
            run = wrapper if nested else kernel
            for b in range(n):
                run(*_pick_member(args, b, positions))
            return args[0] if n_outputs == 1 else tuple(args[:n_outputs])

        return wrapper

    return decorator


def _over_trailing_axes(
    name: str, shape: tuple[int, ...], factor: np.ndarray
) -> np.ndarray:
    """Return factor over a field's trailing axes, as numpy broadcasts it.

    Its leading axes of length 1 are dropped, so one factor for a whole batch is
    not copied for each member.

    Args:
        name (str): The caller, named in the error.
        shape (tuple[int, ...]): The field's shape.
        factor (np.ndarray): What multiplies the field, element by element.

    Returns:
        np.ndarray: factor itself where it matches the trailing axes, else its
            broadcast to them.

    Raises:
        ValueError: If factor does not broadcast to the field.
    """
    if (
        0 < factor.ndim <= len(shape)
        and shape[len(shape) - factor.ndim :] == factor.shape
    ):
        return factor
    ones = next((i for i, n in enumerate(factor.shape) if n != 1), factor.ndim)
    # At least one axis: the kernels loop over members of an array, not a scalar.
    shared = np.atleast_1d(factor.reshape(factor.shape[ones:]))
    trailing = shape[max(len(shape) - shared.ndim, 0) :]
    try:
        return np.ascontiguousarray(np.broadcast_to(shared, trailing))
    except ValueError:
        raise ValueError(
            f"{name}: a {factor.shape} factor does not broadcast to a {shape} field"
        ) from None


def apply_propagator(A: np.ndarray, propagator: np.ndarray) -> np.ndarray:
    """Multiply A by the propagator in-place, broadcasting over a batch.

    Args:
        A (np.ndarray): The field array, modified in-place.
        propagator (np.ndarray):
            The propagator, matching A's trailing axes, or broadcasting to them.

    Returns:
        np.ndarray: The modified field array A.

    Raises:
        ValueError: If propagator does not broadcast to A or is not of its dtype.
    """
    # The kernel checks no shapes: a propagator of another shape or width reads
    # past the end and segfaults inside it, with nothing naming the argument.
    propagator = _over_trailing_axes("apply_propagator", A.shape, propagator)
    if A.dtype != propagator.dtype:
        raise ValueError(
            f"field is {A.dtype} and propagator is {propagator.dtype}; "
            f"the kernel reads both as the same width"
        )
    _require_contiguous("apply_propagator", (A,))
    # The batch count is spelled out: -1 cannot reshape an empty field.
    members = math.prod(A.shape[: A.ndim - propagator.ndim])
    for field in A.reshape(members, *propagator.shape):
        _apply_propagator(field, propagator)
    return A


def increment_grid(
    grids: np.ndarray,
    plane: int,
    rows: np.ndarray,
    columns: np.ndarray,
    offsets: np.ndarray,
) -> None:
    """Write ``(rows + offsets) * columns`` into one plane of the grids.

    Args:
        grids (np.ndarray): The complex64 planes, C-contiguous.
        plane (int): Which one is written.
        rows (np.ndarray): complex128, one value per point of the grid's first axis.
        columns (np.ndarray): complex128, over the grid's other axes.
        offsets (np.ndarray): As columns.
    """
    name = "increment_grid"
    grid = grids[plane]
    factors = (rows, columns, offsets)
    # The kernel checks no shapes, widths or strides: it reads past the end.
    if grid.shape != (rows.size, *columns.shape) or offsets.shape != columns.shape:
        raise ValueError(
            f"{name}: a {grid.shape} grid does not come from factors of shapes "
            f"{[factor.shape for factor in factors]}"
        )
    if grid.dtype != np.complex64 or any(f.dtype != np.complex128 for f in factors):
        raise ValueError(f"{name}: a complex64 grid from complex128 factors only")
    if not all(array.flags.c_contiguous for array in (grid, *factors)):
        raise ValueError(f"{name}: the grid and its factors have to be C-contiguous")
    _check(
        _NATIVE_INCREMENT_GRID(
            grid.ctypes.data,
            *(factor.ctypes.data for factor in factors),
            rows.size,
            columns.size,
        ),
        name,
    )


def _takes_blocked_step(A, shape, V_scaled, scalars) -> bool:
    """Whether the blocked step can take this call, all of it as given.

    One C-contiguous 2D field of the plan's grid, writable, with scalar
    constants, and no potential or one of the field's shape and width. A
    batch, or constants per member, is left to the step in two.

    Args:
        A (np.ndarray): Field.
        shape (tuple): The grid the plan, and so its step, was built for.
        V_scaled (np.ndarray or None): Pre-scaled potential.
        scalars (tuple): ``(alpha, g, Isat)``.

    Returns:
        bool: True if ``BlockedStep`` computes what was asked.
    """
    # The step's kernels skip bounds checks: a field of another grid than the
    # step's is declined here, and with it a field of other than two axes.
    return (
        A.shape == tuple(shape)
        and A.flags.c_contiguous
        and A.flags.writeable
        and all(np.ndim(value) == 0 for value in scalars)
        and (V_scaled is None or _takes_potential(V_scaled, A))
    )


def _takes_potential(V: np.ndarray, A: np.ndarray) -> bool:
    """Whether V is A's shape, contiguous, at the width the step reads it at."""
    width = A.dtype if np.iscomplexobj(V) else A.real.dtype
    return V.shape == A.shape and V.flags.c_contiguous and V.dtype == width


def _takes_factors(built: tuple, shape: tuple, dtype: np.dtype) -> bool:
    """Whether the factors are one per row and column, contiguous, at the width.

    complex64 steps by increment, so takes ``(rows, columns, offsets)``, the
    offsets one per column; complex128 takes ``(rows, columns)``.
    """
    shapes = (shape[:1], shape[1:], shape[1:])
    count = len(shapes) if dtype == np.complex64 else len(shapes) - 1
    return tuple(factor.shape for factor in built) == shapes[:count] and all(
        factor.dtype == dtype and factor.flags.c_contiguous for factor in built
    )


def linear_nonlinear_step(
    A: np.ndarray,
    propagator: np.ndarray,
    plan,
    V_scaled: np.ndarray | None,
    dz: float,
    alpha,
    g,
    Isat,
    factors: Callable | None = None,
) -> bool:
    """Take the linear step then the nonlinear step, in three blocked passes.

    The hook ``Backend.has_linear_nonlinear_step`` documents. Taken where the
    grid was measured to gain from it (``plan.blocked_step()``); declined,
    with A untouched, everywhere else.

    Args:
        A (np.ndarray): Field, modified in place when the step is taken.
        propagator (np.ndarray):
            The twin carrying 1/N. Unused: the step reads ``factors``.
        plan (CPUPlan): The plan the solver built for A.
        V_scaled (np.ndarray or None): Pre-scaled potential, or None.
        dz (float): Step of the nonlinear part.
        alpha (float): The solver's constants.
        g (float): The solver's constants.
        Isat (float): The solver's constants.
        factors (callable or None):
            Returns ``(rows, columns)`` of the propagator, the rows carrying 1/N,
            ``(rows, columns, offsets)`` of ``P - 1`` at complex64, or None.
            Called last: building them costs a pass over the dispersion.

    Returns:
        bool: True if the step was taken.
    """
    # One grid's step: a batch's plan returns its members' step, which is not A's.
    if factors is None or not _takes_blocked_step(
        A, plan.shape[-len(BLOCKED_AXES) :], V_scaled, (alpha, g, Isat)
    ):
        return False
    step = plan.blocked_step()
    if step is None or step.dtype != A.dtype:
        return False
    built = factors()
    # The kernels skip bounds checks here too: one factor per row and column.
    if built is None or not _takes_factors(built, A.shape, A.dtype):
        return False
    nonlinear = (float(dz), float(alpha), float(g), float(Isat))
    try:
        step(A, built, V_scaled, nonlinear)
    except MemoryError:  # for a SpectralStep's buffers: nothing ran
        return False
    return True


def blocked_linear_step(
    A: np.ndarray, propagator: np.ndarray, plan, factors: Callable
) -> bool:
    """Take the linear step alone, each 2D plane of A in three blocked passes.

    The hook ``Backend.has_blocked_linear_step`` documents. Each plane takes
    the factors of its plane of the propagator, over which A's leading axes
    broadcast (a coupled batch's members share its components). Taken where
    the plane's grid was measured to gain from blocking (``plan.blocked_step()``);
    declined, with A untouched, everywhere else.

    Args:
        A (np.ndarray): Field, ``(..., *propagator.shape)``, modified in place
            when the step is taken.
        propagator (np.ndarray): The twin carrying 1/N, ``(..., NY, NX)``. Only
            its shape is read: the step reads ``factors``.
        plan (CPUPlan): The plan the solver built for A.
        factors (callable): Returns per plane of the propagator, in the order of
            ``propagator.reshape(-1, NY, NX)``, the factors ``linear_nonlinear_step``
            takes, or None. Called last: building them costs a pass over the
            dispersion.

    Returns:
        bool: True if the step was taken.
    """
    if not _takes_planes(A, propagator.shape):
        return False
    step = plan.blocked_step()
    grid = A.shape[-len(BLOCKED_AXES) :]
    if step is None or step.dtype != A.dtype or step.shape != grid:
        return False
    built = factors()
    planes = math.prod(propagator.shape[: -len(BLOCKED_AXES)])
    # The kernels skip bounds checks here too: one factor per row and column.
    if built is None or len(built) != planes:
        return False
    elif not all(_takes_factors(plane, step.shape, A.dtype) for plane in built):
        return False
    else:
        for i, plane in enumerate(A.reshape(-1, *step.shape)):
            try:
                step.linear(plane, built[i % planes])
            except MemoryError:  # for a SpectralStep's buffers: this plane is whole
                if i > 0:
                    raise
                return False
        return True


def _takes_planes(A: np.ndarray, propagator: tuple) -> bool:
    """Whether A is writable C-contiguous planes the propagator's broadcast over.

    Args:
        A (np.ndarray): Field.
        propagator (tuple): Shape of the propagator, A's trailing shape.

    Returns:
        bool: True if A can be stepped plane by plane, in place.
    """
    leading = A.ndim - len(propagator)
    return (
        len(propagator) >= len(BLOCKED_AXES)
        and leading >= 0
        and A.shape[leading:] == propagator
        and A.flags.c_contiguous
        and A.flags.writeable
    )


def linear_increment_step(
    A: np.ndarray, increment: np.ndarray, plan, unnorm_ifft: bool = False
) -> np.ndarray:
    """Add IFFT(increment FFT(A)) to A: complex64's linear step, P = 1 + increment.

    The ``linear_increment_step`` hook ``Backend`` documents. A is copied first where
    FFTW cannot take it in place, and written back where it is writable, as
    ``CPUBackend.fft`` does.

    Args:
        A (np.ndarray): complex64 field, modified in place where writable.
        increment (np.ndarray): ``P - 1``, matching A's trailing axes, or
            broadcasting to them, complex64.
        plan (CPUPlan): The plan the solver built for A.
        unnorm_ifft (bool, optional): Whether increment carries the inverse
            transform's 1/N. Defaults to False: divided by N here.

    Returns:
        np.ndarray: A, or the stepped copy where A is read-only; an empty A as it
            is.

    Raises:
        ValueError: If A is not complex64, or increment not of its dtype, or it
            does not broadcast to A.
    """
    if A.dtype != np.complex64 or increment.dtype != A.dtype:
        raise ValueError(
            f"linear_increment_step takes complex64 A and increment, not "
            f"{A.dtype} and {increment.dtype}"
        )
    increment = _over_trailing_axes("linear_increment_step", A.shape, increment)
    if A.size == 0:
        return A  # FFTW plans no empty array; the product's scipy step returned it
    in_place = A.flags.c_contiguous and A.flags.writeable and A.flags.aligned
    field = A if in_place else np.array(A, order="C")
    if field.shape == plan.shape:
        native = plan
    else:
        native = plan.backend.build_fft(field.shape, plan.axes, field.dtype)[0]
    if unnorm_ifft:
        multiplier = np.ascontiguousarray(increment)
    else:
        multiplier = np.ascontiguousarray(increment * np.float32(1 / native.size))
    _increment_in_place(field, multiplier, native)
    if field is A or not A.flags.writeable:
        return field
    else:
        A[...] = field
        return A


def _increment_in_place(field: np.ndarray, multiplier: np.ndarray, plan) -> None:
    """Run the native increment step on a C-contiguous complex64 field, in place."""
    forward, inverse = plan.forward._handle, plan.inverse._handle
    with plan.increment_scratch() as scratch:
        status = _NATIVE_INCREMENT(
            field.ctypes.data,
            scratch.ctypes.data,
            multiplier.ctypes.data,
            field.size,
            multiplier.size,
            forward,
            inverse,
        )
    _check(status, "linear_increment_step")


nl_prop = _broadcast_batch(2, 3, 5, 6)(_nl_prop)
nl_prop_without_V = _broadcast_batch(2, 3, 4, 5)(_nl_prop_without_V)
nl_prop_c = _broadcast_batch(3, 4, 6, 7, 8, 9, 10)(_nl_prop_c)
nl_prop_without_V_c = _broadcast_batch(3, 4, 5, 6, 7, 8, 9)(_nl_prop_without_V_c)
square_mod_nl_prop = _broadcast_batch(1, 2, 3, 4)(_square_mod_nl_prop)
square_mod_nl_prop_v = _broadcast_batch(2, 3, 4, 5)(_square_mod_nl_prop_v)
rk4_nl_rhs = _broadcast_batch(3, 4, 5)(_rk4_nl_rhs)
rk4_nl_rhs_v = _broadcast_batch(4, 5, 6)(_rk4_nl_rhs_v)
square_mod_rk4_nl_rhs = _broadcast_batch(2, 3, 4)(_square_mod_rk4_nl_rhs)
square_mod_rk4_nl_rhs_v = _broadcast_batch(3, 4, 5)(_square_mod_rk4_nl_rhs_v)
rk4_nl_rhs_c = _broadcast_batch(4, 5, 6, 7, 8)(_rk4_nl_rhs_c)
rk4_nl_rhs_c_v = _broadcast_batch(5, 6, 7, 8, 9)(_rk4_nl_rhs_c_v)
# The grid twins take the medium as grids, sliced per member as V is.
grid_nl_prop = _broadcast_batch(2)(_grid_nl_prop)
grid_nl_prop_without_V = _broadcast_batch(2)(_grid_nl_prop_without_V)
grid_nl_prop_c = _broadcast_batch(3)(_grid_nl_prop_c)
grid_nl_prop_without_V_c = _broadcast_batch(3)(_grid_nl_prop_without_V_c)
grid_rk4_nl_rhs = _broadcast_batch()(_grid_rk4_nl_rhs)
grid_rk4_nl_rhs_v = _broadcast_batch()(_grid_rk4_nl_rhs_v)
grid_rk4_nl_rhs_c = _broadcast_batch()(_grid_rk4_nl_rhs_c)
grid_rk4_nl_rhs_c_v = _broadcast_batch()(_grid_rk4_nl_rhs_c_v)
rabi_coupling = _broadcast_batch(2, 3, n_outputs=2)(_rabi_coupling)
_batched_reservoir_step = _broadcast_batch(*RESERVOIR_PARAMS, n_outputs=3)(
    _reservoir_step
)


def reservoir_step(
    A1: np.ndarray, A2: np.ndarray, n: np.ndarray, *coefficients: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply _reservoir_step to each member of a batch, in place.

    Args:
        A1 (np.ndarray): Exciton component (modified in-place)
        A2 (np.ndarray): Cavity component, of A1's shape (modified in-place)
        n (np.ndarray): Reservoir density, of A1's shape (modified in-place)
        *coefficients (Any):
            amplitude, decay, gain, phase_n and phase_i, each a float or an
            array with one value per member.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: A1, A2 and n, mapped.

    """
    check_reservoir_operands(A1, A2, n, A1.real.dtype)
    return _batched_reservoir_step(A1, A2, n, *coefficients)
