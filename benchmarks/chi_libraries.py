#!/usr/bin/env python3
"""Compare libnlse_cpu builds on the chi(I) step, side by side in one process.

    python benchmarks/chi_libraries.py <base>/NLSE/_lib <tree>/NLSE/_lib
    python benchmarks/chi_libraries.py A/NLSE/_lib B/NLSE/_lib --check-only

Each directory's libnlse_cpu is loaded at once (its own pool) and called
through ctypes. First the bits: every library's step must match the first's
on every ISA they share, below, inside, above and on the table's nodes, at
zero, inf and NaN, both widths, with and without a potential. Then the time:
chi_step.py's field and table, the libraries taking turns of CALLS calls (the
fastest kept), in reverse order every other round; min and median over the
rounds. --isa times another ISA than the dispatched one.
"""

import argparse
import ctypes
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from chi_step import DZ, K_HALF, NORM, TABLE_DECADES, field, table

LIBRARY = {"darwin": "libnlse_cpu.dylib", "linux": "libnlse_cpu.so"}
ISAS = ("avx2", "sse41", "neon", "scalar")  # include/nlse_cpu.h's names
REAL = {np.complex64: np.float32, np.complex128: np.float64}
SUFFIX = {np.complex64: "c64", np.complex128: "c128"}
PEAK_DTYPE = np.float32  # NLSE/kernels/chi.py
# The bit check's field: elements per region, each decade range in W/m^2 (the
# table spans TABLE_DECADES), and the odd count that leaves tails everywhere.
CHECK_REGIONS = ((-9, -3), (-3, 8), (8, 12))
CHECK_PER_REGION = 20011
CHECK_DZ = (DZ, -DZ, 1e2 * DZ)  # m: a step, one back, and one far past the table
CHECK_SEED = 3  # the bit check's field: any fixed seed, the same in every library
POTENTIAL_SEED = 5  # its potentials': another fixed seed
# Peak |V| / (k/2) of the bit check's potentials: the scale of Re chi in
# chi_step.table (1e-6), as test_chi_kernel.CHI_PEAK.
POTENTIAL_CHI = 1e-6
FULL_TURN = 2 * np.pi  # rad: the phases are uniform over one turn
SIZES = (1024, 2048, 4096)  # points a side: the timed cells, 1024^2 to 4096^2
ROUNDS = 20
CALLS = 3  # per library and round; the fastest is kept


def load(directory):
    """Return the libnlse_cpu in directory, its chi kernels' arguments typed."""
    lib = ctypes.CDLL(str(Path(directory) / LIBRARY[sys.platform]))
    size, pointer = ctypes.c_size_t, ctypes.c_void_p
    for suffix in SUFFIX.values():
        kernel = getattr(lib, f"nlse_cpu_chi_medium_{suffix}")
        kernel.argtypes = (pointer, pointer, ctypes.c_int, size, ctypes.c_double)
        kernel.argtypes += (pointer, size) + (ctypes.c_double,) * 4 + (pointer,)
        kernel.restype = ctypes.c_int
    lib.nlse_cpu_isa.restype = ctypes.c_char_p
    lib.nlse_cpu_set_isa.argtypes = (ctypes.c_char_p,)
    return lib


def arguments(chi, dtype):
    """Return (values, points, offset, step, below_re, below_im) at a width."""
    values, below, offset, step = chi.kernel_arguments(K_HALF, NORM)
    values = np.ascontiguousarray(values, dtype)
    low = complex(below.reshape(-1)[0])
    return values, values.size, offset, step, low.real, low.imag


def step(lib, A, V, dz, args):
    """Step A in place through lib's chi kernel; return the peak it raised."""
    values, points, offset, step_, below_re, below_im = args
    peak = np.zeros(1, PEAK_DTYPE)
    kernel = getattr(lib, f"nlse_cpu_chi_medium_{SUFFIX[A.dtype.type]}")
    potential = None if V is None else V.ctypes.data
    complex_potential = int(V is not None and np.iscomplexobj(V))
    status = kernel(
        A.ctypes.data,
        potential,
        complex_potential,
        A.size,
        dz,
        values.ctypes.data,
        points,
        offset,
        step_,
        below_re,
        below_im,
        peak.ctypes.data,
    )
    if status != 0:
        raise RuntimeError(f"chi_medium returned {status}")
    else:
        return peak


def edge_field(chi, dtype):
    """Return a field over CHECK_REGIONS, on every node, with 0, inf and NaN."""
    rng = np.random.default_rng(CHECK_SEED)
    nodes = np.exp(chi.ln_intensity_min + chi.ln_step * np.arange(chi.chi.shape[-1]))
    parts = [10 ** rng.uniform(lo, hi, CHECK_PER_REGION) for lo, hi in CHECK_REGIONS]
    intensity = np.concatenate([*parts, nodes, [0.0, np.inf, np.nan]])
    phase = rng.uniform(0, FULL_TURN, intensity.size)
    return (np.sqrt(intensity / NORM) * np.exp(1j * phase)).astype(dtype)


def potentials(n, dtype):
    """Return no potential, a real one and a complex one, k/2-scaled."""
    rng = np.random.default_rng(POTENTIAL_SEED)
    scale = K_HALF * POTENTIAL_CHI
    real = (scale * rng.uniform(-1, 1, n)).astype(REAL[dtype])
    imag = scale * rng.uniform(0, 1, n)
    return {"none": None, "real": real, "complex": (real + 1j * imag).astype(dtype)}


def use_isa(lib, isa):
    """Switch lib's kernels to isa; raise if it cannot run it here."""
    if lib.nlse_cpu_set_isa(isa.encode()) != 0:
        raise RuntimeError(f"{isa} refused by {lib._name}")
    else:
        return None


def set_threads(lib, threads):
    """Size lib's pool; raise if it refuses the count."""
    if lib.nlse_cpu_set_threads(threads) != 0:
        raise RuntimeError(f"{threads} threads refused by {lib._name}")
    else:
        return None


def distinct(directories):
    """Return the directories, resolved; raise if two are one (a vacuous match)."""
    resolved = [Path(d).resolve() for d in directories]
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"a library directory is given twice: {directories}")
    else:
        return resolved


def shared_isas(libs):
    """Return the ISAs every library can run here."""
    return [
        isa
        for isa in ISAS
        if all(lib.nlse_cpu_set_isa(isa.encode()) == 0 for lib in libs)
    ]


def check(libs, chi):
    """Return the number of cases whose bits differ from the first library's."""
    defaults = [lib.nlse_cpu_isa() for lib in libs]
    differ = 0
    for dtype in SUFFIX:
        args = arguments(chi, dtype)
        A0 = edge_field(chi, dtype)
        for kind, V in potentials(A0.size, dtype).items():
            for dz in CHECK_DZ:
                for isa in shared_isas(libs):
                    outs = []
                    for lib in libs:
                        use_isa(lib, isa)
                        A = A0.copy()
                        outs.append((A, step(lib, A, V, dz, args)))
                    same = all(
                        np.array_equal(A.view(np.uint8), outs[0][0].view(np.uint8))
                        and np.array_equal(p.view(np.uint8), outs[0][1].view(np.uint8))
                        for A, p in outs[1:]
                    )
                    differ += not same
                    verdict = "same" if same else "DIFFER"
                    print(
                        f"bits {SUFFIX[dtype]:>4} {kind:<7} dz={dz:+.0e} {isa:<6} {verdict}"
                    )
    for lib, isa in zip(libs, defaults, strict=True):
        use_isa(lib, isa.decode())
    return differ


def timings(libs, chi, n, dtype, rounds):
    """Return each library's seconds per call over the rounds, interleaved."""
    args = arguments(chi, dtype)
    fields = [field(n).astype(dtype) for _ in libs]
    times = [[] for _ in libs]
    for r in range(rounds):
        order = list(range(len(libs)))
        order = order if r % 2 == 0 else order[::-1]
        for k in order:
            best = np.inf
            for _ in range(CALLS):
                start = time.perf_counter()
                step(libs[k], fields[k], None, DZ, args)
                best = min(best, time.perf_counter() - start)
            times[k].append(best)
    return times


def main(argv=None):
    """Check the bits, then print the timing table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", nargs="+", help="directories of libnlse_cpu")
    parser.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--threads", type=int, default=0, help="0: the pool's own")
    parser.add_argument("--isa", default="", help="timed ISA; empty: the library's own")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args(argv)
    from NLSE.solvers.chi_medium import DEFAULT_POINTS_PER_DECADE

    chi = table(DEFAULT_POINTS_PER_DECADE)
    libs = [load(d) for d in distinct(args.libraries)]
    for lib in libs:
        if args.threads:
            set_threads(lib, args.threads)
        else:
            pass  # the pool's own count
        if args.isa:
            use_isa(lib, args.isa)
        else:
            pass  # the library's own choice
    print(
        f"isa {libs[0].nlse_cpu_isa().decode()}, threads {libs[0].nlse_cpu_threads()}, "
        f"table {TABLE_DECADES} at {DEFAULT_POINTS_PER_DECADE}/decade"
    )
    differ = 0 if args.time_only else check(libs, chi)
    if args.check_only:
        return int(differ != 0)
    else:
        print(
            f"{'dtype':<6} {'size':>5} "
            + " ".join(f"{'min ms':>8} {'med ms':>8}" for _ in libs)
            + "  "
            + " ".join(f"{'x' + str(k):>6}" for k in range(1, len(libs)))
        )
    for dtype in SUFFIX:
        for n in args.sizes:
            times = timings(libs, chi, n, dtype, args.rounds)
            mins = [min(t) for t in times]
            cells = " ".join(
                f"{m * 1e3:8.3f} {statistics.median(t) * 1e3:8.3f}"
                for m, t in zip(mins, times)
            )
            ratios = " ".join(f"{mins[0] / m:6.3f}" for m in mins[1:])
            print(f"{SUFFIX[dtype]:<6} {n:>5} {cells}  {ratios}", flush=True)
    return int(differ != 0)


if __name__ == "__main__":
    raise SystemExit(main())
