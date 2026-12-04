"""Tests that a 1D solver holds its line alone: no y axis, no meshgrid."""

import os
import subprocess
import sys

import pytest
from helpers import LINE_SOLVERS, make
from NLSE.solvers.nlse import LINE_ROWS

N = 64  # points of the line in the attribute check
# Points of the line whose construction is measured: 2^16, which took 1.5 GiB
# when a line built meshgrids of 1024 rows (24 bytes per point and row), so a
# regression fails here rather than ending in an OOM kill.
LARGE_N = 2**16
# Bytes a complex128 line holds per point, the widest field a run takes.
FIELD_POINT_BYTES = 16
# Peak RSS a line may add while it is built, in units of a complex128 line: 4,
# so 4 MiB (64 bytes per point) at LARGE_N, against 1.5 GiB for the meshgrids.
# Measured on an M3 Max (macOS, CPU): 1.02 to 1.75 MiB at 2^16 points (16 to
# 28 bytes per point, 6 runs of both solvers), 28.3 at 2^20, the float32 axis,
# the float64 wavenumbers and their float64 temporaries; 16 KiB at 16 points.
LINE_BUILD_FIELDS = 4
# ru_maxrss in bytes: getrusage(2) gives bytes on macOS, KiB on Linux.
RU_MAXRSS_BYTES = 1 if sys.platform == "darwin" else 1024
# Seconds the child may take: an import and the construction.
CHILD_TIMEOUT = 120
# Attributes of the 2D grid a line does not have.
PLANE_ATTRIBUTES = ("Y", "delta_Y", "Ky", "XX", "YY", "Kxx", "Kyy")
# A child building one line, in its own process so that its peak RSS is its own:
# argv is the class name and the number of points; prints the peak's growth in
# bytes.
BUILD_LINE = """
import resource, sys
import NLSE
cls, n, unit = getattr(NLSE, sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
coupled = {"n12": -1e-9} if cls is NLSE.CNLSE_1d else {}
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
simu = cls(alpha=0, power=1, window=1e-3, n2=-1e-9, V=None, L=1e-3, NX=n,
           backend="CPU", **coupled)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * unit)
"""


@pytest.mark.parametrize("cls", LINE_SOLVERS, ids=lambda cls: cls.__name__)
def test_a_line_holds_no_plane(cls):
    """A 1D solver has one row and its x axis alone, and its fields are (NX,)."""
    simu = make(cls, n=N)
    assert simu.NY == LINE_ROWS
    assert simu.X.shape == simu.Kx.shape == simu._grid_shape == (N,)
    assert [name for name in PLANE_ATTRIBUTES if hasattr(simu, name)] == []


@pytest.mark.untraced
@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize("cls", LINE_SOLVERS, ids=lambda cls: cls.__name__)
def test_a_large_line_is_built_in_line_memory(cls):
    """A line of 2^16 points adds under 4 complex128 lines to the peak RSS."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            BUILD_LINE,
            cls.__name__,
            str(LARGE_N),
            str(RU_MAXRSS_BYTES),
        ],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT,
        env={**os.environ, "NLSE_QUIET": "1"},
    )
    assert result.returncode == 0, result.stderr
    growth = int(result.stdout.splitlines()[-1])
    assert growth < LINE_BUILD_FIELDS * LARGE_N * FIELD_POINT_BYTES
