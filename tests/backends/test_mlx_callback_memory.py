"""A called-back MLX run does not chain its whole field graph unevaluated."""

import subprocess
import sys
from pathlib import Path

import pytest
from helpers import AVAILABLE_BACKENDS

pytestmark = pytest.mark.untraced

if "MLX" not in AVAILABLE_BACKENDS:
    pytest.skip("MLX is not installed", allow_module_level=True)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHILD_TIMEOUT_S = 600
# Peak RSS over the warm-up's (MiB), 256², 20000 Lie steps, a callback that does
# nothing, M3 Max: libnlse_metal 88 fixed / 811 unfixed; MLX graph 3 fixed / 108
# unfixed. The bounds sit between.
NATIVE_BOUND_MIB = 300
GRAPH_BOUND_MIB = 40
CHILD_SCRIPT = """
import resource
import sys

import numpy as np
from NLSE import NLSE, Splitting

if sys.argv[1] == "graph":
    from NLSE.kernels import metal_step

    metal_step.available = lambda: False


def callback(simu, A, z, i):
    pass


grid, steps = 256, 20000
simu = NLSE(
    alpha=0, power=1.0, window=6e-3, n2=-1e-9, V=None, L=1e-2,
    NX=grid, NY=grid, backend="MLX",
)
field = np.exp(-(simu.XX**2 + simu.YY**2) / (1e-3) ** 2).astype(np.complex64)
kwargs = dict(splitting=Splitting.LIE, callback=callback, normalize=False)
simu._backend.to_numpy(simu.out_field(field, 1e-2, delta_z=1e-2 / 200, **kwargs))
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
simu._backend.to_numpy(simu.out_field(field, 1e-2, delta_z=1e-2 / steps, **kwargs))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(peak - base)
"""


@pytest.mark.parametrize(
    ("path", "bound_mib"), [("native", NATIVE_BOUND_MIB), ("graph", GRAPH_BOUND_MIB)]
)
def test_a_called_back_run_peaks_under_its_bound(path, bound_mib):
    """The peak memory over the warm-up's stays under the bound, on each MLX path."""
    from NLSE.kernels import metal_step

    if path == "native" and not metal_step.available():
        pytest.skip("libnlse_metal is not available")
    result = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT, path],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    peak_mib = float(result.stdout.strip().splitlines()[-1])
    assert peak_mib < bound_mib, f"{path}: +{peak_mib:.0f} MiB over the warm-up"
