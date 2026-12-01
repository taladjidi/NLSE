#!/usr/bin/env python3
"""Time one chi(I) step, ``kernels.chi_medium``, per backend and size.

    python benchmarks/chi_step.py
    python benchmarks/chi_step.py --sizes 1024 2048 --backends CPU MLX

A complex64 field log-uniform over the table's intensities, so the lookup
lands below, inside and above the nodes as a beam's does, through a table of
11 decades at the default density (chi_medium.DEFAULT_POINTS_PER_DECADE).
Each call is synchronized before the clock stops (profile_kernels.timed).
"""

import argparse
import operator
from functools import partial

import numpy as np
from profile_kernels import reset, timed

# Half the wavenumber in 1/m (780 nm) and I / |A|^2, c epsilon_0 / 2 in W/m^2.
K_HALF = np.pi / 780e-9
NORM = 1.3e-3
# The table's intensities, W/m^2: a vapour model's span.
TABLE_DECADES = (-3, 8)
# A saturable absorber's alpha in 1/m and Isat in W/m^2.
ALPHA = 100.0
ISAT = 2e4
DZ = 1e-4  # m


def table(points_per_decade):
    """Return a saturable-absorber ChiTable at that density."""
    from NLSE import ChiTable

    low, high = TABLE_DECADES
    intensity = np.logspace(low, high, (high - low) * points_per_decade + 1)
    chi_zero = 1j * ALPHA / (2 * K_HALF)
    chi = chi_zero / (1 + intensity / ISAT) + 1e-6 * intensity / (intensity + ISAT)
    return ChiTable.from_arrays(
        intensity, chi, chi_zero, points_per_decade=points_per_decade
    )


def field(n):
    """Return an n x n complex64 field, its intensity log-uniform over the table."""
    rng = np.random.default_rng(0)
    low, high = TABLE_DECADES
    intensity = 10 ** rng.uniform(low - 1, high + 1, (n, n))
    phase = rng.uniform(0, 2 * np.pi, (n, n))
    return (np.sqrt(intensity / NORM) * np.exp(1j * phase)).astype(np.complex64)


def arguments(backend, n, chi):
    """Return chi_medium's arguments on the device, the field first."""
    from NLSE.kernels.chi import PEAK_DTYPE

    values, below, offset, step = chi.kernel_arguments(K_HALF, NORM)
    return (
        backend.from_numpy(field(n)),
        None,
        DZ,
        backend.from_numpy(np.ascontiguousarray(values, np.complex64)),
        backend.from_numpy(np.ascontiguousarray(below.reshape(-1), np.complex64)),
        offset,
        step,
        backend.from_numpy(np.zeros(1, PEAK_DTYPE)),
    )


def profile(backend_name, n, chi):
    """Return the best and median seconds of one step on one backend."""
    from NLSE.backends import get_backend

    backend = get_backend(backend_name, grid_size=(n, n))
    args = arguments(backend, n, chi)
    reset(backend)
    step = partial(backend.kernels.chi_medium, *args)
    return timed(step, backend, partial(operator.getitem, args, 0))


def main(argv=None):
    """Parse arguments and print one line per backend and size."""
    from NLSE.backends import list_available_backends
    from NLSE.solvers.chi_medium import DEFAULT_POINTS_PER_DECADE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="*", type=int, default=[1024, 2048])
    parser.add_argument("--backends", nargs="*")
    args = parser.parse_args(argv)
    chi = table(DEFAULT_POINTS_PER_DECADE)
    print(
        f"{'backend':<8} {'size':>6} {'best ms':>9} {'median ms':>10} {'Gpixel/s':>9}"
    )
    for backend_name in args.backends or list_available_backends():
        for n in args.sizes:
            best, median = profile(backend_name, n, chi)
            rate = n * n / best / 1e9
            print(
                f"{backend_name:<8} {n:>6} {best * 1e3:>9.2f} {median * 1e3:>10.2f} "
                f"{rate:>9.2f}"
            )


if __name__ == "__main__":
    main()
