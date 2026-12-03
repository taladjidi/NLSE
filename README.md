[![DOI](https://joss.theoj.org/papers/10.21105/joss.06607/status.svg)](https://doi.org/10.21105/joss.06607)

# NLSE

A package to easily simulate all sorts of non linear Schrödinger equations. It uses a [split-step spectral scheme](https://en.wikipedia.org/wiki/Split-step_method) to solve the equations.

## Where to find things

The documentation is published at **<https://taladjidi.github.io/NLSE/>**. It
is built from `docs/`, and the links below open those files, so they work in
this repository too.
[Installation](docs/installation.md) covers the backends and their extras, and
[How to run a first simulation](docs/how-to/first-simulation.md) runs a first propagation.
[Solvers Overview](docs/solvers_overview.md) gives the equation each solver
integrates, [Numerical Methods](docs/numerical_methods.md) the splitting and the
step, and [Backends](docs/backends.md) which device runs it. The
[Examples Gallery](https://taladjidi.github.io/NLSE/auto_examples/) has working
scripts with the figures they drew.

To read the docs as a site rather than as files:

```bash
uv sync --group docs
uv run python -m sphinx -b html docs docs/_build/html -W --keep-going
uv run python -m http.server -d docs/_build/html      # then open http://localhost:8000
```

CI runs the same build on every pull request and every push to `main`, and a
push to `main` publishes it. The first build also runs the gallery of
`examples/`, which is slow:
[Contributing](docs/contributing.md#building-the-documentation) says what it
runs and what later builds skip.

## Installation

First clone the repository:

```bash
git clone https://github.com/taladjidi/NLSE.git
cd NLSE
```

Then install the package into a virtual environment. We recommend [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install .
```

Activate the environment before running Python: `source .venv/bin/activate`.

`pip install .` works just as well if you prefer it. Either compiles the
package's native library, so a C++20 compiler (GCC or Clang) is needed:
see [Installation](docs/installation.md).

Optional extras pull in the accelerated backends, and pint for units:

```bash
uv pip install ".[gpu]"      # CuPy built from source, for Nvidia GPUs
uv pip install ".[opencl]"   # PyOpenCL + pyvkfft, for OpenCL devices
uv pip install ".[mlx]"      # MLX, for Apple silicon
uv pip install ".[units]"    # pint, to give the arguments with their units
```

For CuPy, the prebuilt wheel for your CUDA version (`cupy-cuda13x` or
`cupy-cuda12x`) saves the build: see [Installation](docs/installation.md).

To work on the package itself, follow [Contributing](docs/contributing.md#development-setup).

## Basic usage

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

## Requirements

Python 3.10 or later, on Linux or macOS: CI tests Linux, the pre-push hook macOS.
No wheels are published, so every install builds the package from source,
which needs a C++20 compiler (GCC or Clang), a C compiler and `make` for FFTW,
CMake 3.21 or later (fetched when the machine has none) and the network: see
[Installation](docs/installation.md#requirements). The
dependencies are declared in [`pyproject.toml`](pyproject.toml): `numpy`,
`scipy` and `matplotlib`. The GPU libraries are optional
extras, so that installing on a machine without a GPU does not break.

### Troubleshooting a CUDA install

These are problems we have actually hit on a recent CUDA toolchain. They are
all in the surrounding libraries rather than in NLSE, so the symptoms can be
confusing.

**`pyvkfft` fails to build against CUDA 13.3 with a recent GCC.** `nvcc`
supports host compilers only up to GCC 15, so on a system defaulting to GCC 16
you have to point it at an older one:

```bash
NVCC_PREPEND_FLAGS='-ccbin /usr/bin/g++-15' uv pip install pyvkfft
```

CUDA 13.2 and later also fix a separate clash between glibc's `rsqrt` and
`noexcept` ([report](https://forums.developer.nvidia.com/t/cuda-headers-in-crt-math-functions-h-still-broken-in-debian-13-repo/362940)),
so older toolkits may need more work than this.

**`cp.all` or `cp.sum` over a whole array raises `incomplete type
"__nv_fp8_e8m0"`.** `cupy-cuda13x` is the right wheel for CUDA 13, but some
builds ship bundled CCCL headers that do not compile against 13.3. Updating
usually resolves it:

```bash
uv pip install -U cupy-cuda13x
```

NLSE sums whole arrays too, when it sizes the step, so `out_field` can hit it
as well.

**`import NLSE` succeeds but `NLSE.__file__` is `None`.** Versions before 4.0.0
wrote their cache inside the installed package. Uninstalling then left an empty
`site-packages/NLSE/` directory behind, which Python imports as an empty
namespace package. Delete it by hand:

```bash
rm -rf "$(python -c 'import site; print(site.getsitepackages()[0])')/NLSE"
```

The cache now lives outside the package, so this cannot recur.

## Tests

The tests run with [`pytest`](https://docs.pytest.org/) from the root of the
repository, on every backend installed, and the full suite takes a while.
[Contributing](docs/contributing.md#development-setup) sets up the environment
they need and [lists the commands](docs/contributing.md#running-tests).

## Performance

A split step at 2048² takes from 0.96 ms on CuPy to 13 ms on an 8-thread Ryzen 3 4100:
[Measured speed](docs/backends.md#measured-speed) has every backend, grid and
machine.

## Choosing a splitting

Lie or Strang for a `complex64` field, Yoshida for a `complex128` one:
[Choosing a splitting](docs/numerical_methods.md#choosing-a-splitting).

## Contributing and issues

Contributions are welcome: [Contributing](docs/contributing.md) sets up the
environment and lists the checks a pull request has to pass. If you encounter
problems with this software, open an issue on this repository, or email me
(tangui.aladjidi[at]lkb.upmc.fr).

NLSE is released under the [GNU General Public License v3](LICENSE).
