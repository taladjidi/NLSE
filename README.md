[![DOI](https://joss.theoj.org/papers/10.21105/joss.06607/status.svg)](https://doi.org/10.21105/joss.06607)

# NLSE

NLSE simulates nonlinear Schrödinger equations: the NLSE in 1D, 2D and 3D, the
Gross-Pitaevskii equation, two coupled fields and the driven-dissipative GPE of
exciton-polaritons. It solves them with a
[split-step spectral scheme](https://en.wikipedia.org/wiki/Split-step_method),
on the CPU, on NVIDIA GPUs (CuPy), on OpenCL devices or on Apple silicon (MLX).

## Installation

```bash
git clone https://github.com/taladjidi/NLSE.git
cd NLSE
pip install .
```

No wheels are published: the install compiles the package's native library,
which needs a C++20 compiler, a C compiler, `make` and the network. It runs on
Linux and on macOS with Apple silicon; Windows is not supported yet.
[Installation](docs/installation.md) has the requirements, the extras for each
GPU backend and the fixes for a CUDA install that fails.

## A first run

Propagate a Gaussian beam through 1 cm of a Kerr medium, every argument by
keyword and in SI units ([Conventions](docs/conventions.md)):

```python
import numpy as np
from NLSE import NLSE

N = 2048  # grid points per axis
simu = NLSE(
    alpha=20, power=1.05, window=8.92e-3, n2=-1.6e-9, V=None, L=10e-3, NX=N, NY=N
)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / 2.23e-3**2).astype(np.complex64)
E_out = simu.out_field(E_in, 10e-3, plot=True)
```

[How to run a first 2D simulation](docs/how-to/first-simulation.md) reads the
result and links on.

## Documentation

The documentation is published at **<https://taladjidi.github.io/NLSE/>**. It
is built from `docs/`, and the links below open those files, so they work in
this repository too.

- [Install](docs/installation.md): requirements, extras and troubleshooting.
- [First simulation](docs/how-to/first-simulation.md): one propagation, read
  back.
- [Tutorial](docs/nlse_tutorial.ipynb): one run from a solver to a turbulent
  field.
- [Gallery](https://taladjidi.github.io/NLSE/auto_examples/): working scripts
  with the figures they drew.
- [How-to guides](docs/how-to-guides.md): one task each.
- [Reference](docs/api/index.md): the API; beside it the
  [solvers](docs/solvers_overview.md), the [conventions](docs/conventions.md)
  and [Performance](docs/performance.md), the measured step times with the
  machine, commit and configuration of each.
- [Explanation](docs/physics_problem.md): the physics, then the
  [numerical methods](docs/numerical_methods.md) (with
  [which splitting to choose](docs/numerical_methods.md#choosing-a-splitting))
  and the [backends](docs/backends.md).

To read the docs as a site rather than as files, build them as
[Contributing](docs/contributing.md#building-the-documentation) shows. CI
builds them on every pull request and every push to `main`, and a push to
`main` publishes them.

## Contributing and issues

Contributions are welcome: [Contributing](docs/contributing.md) sets up the
environment, [runs the tests](docs/contributing.md#running-tests) and lists the
checks a pull request has to pass. If you encounter problems with this
software, open an issue on this repository, or email me
(tangui.aladjidi[at]lkb.upmc.fr).

NLSE is released under the [GNU General Public License v3](LICENSE).
