[![DOI](https://joss.theoj.org/papers/10.21105/joss.06607/status.svg)](https://doi.org/10.21105/joss.06607)

# NLSE

A package to easily simulate all sorts of non linear Schrödinger equations. It uses a [split-step spectral scheme](https://en.wikipedia.org/wiki/Split-step_method) to solve the equations.

## Where to find things

The documentation is published at **<https://taladjidi.github.io/NLSE/>**. It
is built from `docs/`, and the links below open those files, so they work in
this repository too.
[Installation](docs/installation.md) covers the backends and their extras, and
[How to run a first simulation](docs/quick_start.md) runs a first propagation.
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

After installing `NLSE`, you can simply import one of the solvers and instantiate your problem as follows:

```python
import numpy as np
from NLSE import NLSE, Splitting

N = 2048 # number of points in solver
n2 = -1.6e-9 # nonlinear index in m^2/W
waist = 2.23e-3 # initial beam waist in m
waist2 = 70e-6 # potential beam waist in m
window = 4*waist # total computational window size in m
power = 1.05 # input optical power in W
Isat = 10e4  # saturation intensity in W/m^2
L = 10e-3 # Length of the medium in m
alpha = 20 # linear losses coefficient in m^-1
backend = "auto" # or "CPU", "CUPY" (Nvidia), "CL" (OpenCL), "MLX" (Apple)

simu = NLSE(
    alpha=alpha,
    power=power,
    window=window,
    n2=n2,
    V=None,
    L=L,
    NX=N,
    NY=N,
    Isat=Isat,
    backend=backend,
)
# The field and the potential live on the solver's grid. The field must be
# complex: its width is what selects single or double precision.
E_0 = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(np.complex64)
simu.V = -1e-4 * np.exp(-(simu.XX**2 + simu.YY**2) / waist2**2)
E = simu.out_field(E_0, L, verbose=True, plot=True, splitting=Splitting.LIE)
```

Every argument is given by keyword. With the `units` extra, every argument
with a unit (those the solver's `UNITS` names) also takes a pint quantity;
`NX`, `NY`, `backend` and `DDGPE`'s `power` take plain values and raise
`TypeError` on a quantity. See [Units](docs/solvers_overview.md#units):

```python
import pint
from NLSE import NLSE

ureg = pint.UnitRegistry()
simu = NLSE(
    alpha=0.2 / ureg.cm,
    power=1.05 * ureg.W,
    window=8.92 * ureg.mm,
    n2=-1.6e-5 * ureg.cm**2 / ureg.W,
    V=None,
    L=1 * ureg.cm,
    NX=256,
    NY=256,
)
```

Left to choose the step, the solver takes the one that turns the phase by
0.1 rad per step, or a shorter one where a stability limit requires it: see
[Step Size](docs/numerical_methods.md#step-size).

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

One split step (complex64, no potential, Lie splitting) at 2048², the median
of 5 runs of [`benchmarks/roofline.py`](benchmarks/roofline.py):

| Backend | Machine | Step |
|---|---|---|
| CUPY | NVIDIA GeForce RTX 3050 | 1.598 ms |
| MLX | Apple M3 Max (40 GPU cores) | 1.821 ms |
| CL | NVIDIA GeForce RTX 3050 | 3.337 ms |
| CPU | Apple M3 Max (16 threads) | 5.774 ms |
| CPU | AMD Ryzen 3 4100 (8 threads) | 30.967 ms |

[Backends](docs/backends.md#measured-speed) has every grid, the machines,
the commits and the ceilings each step is measured against.

## Choosing a splitting

`out_field`'s `splitting` argument picks how the linear and real-space steps
are composed: `Splitting.LIE` (default) or `Splitting.STRANG` for a
`complex64` field, `Splitting.YOSHIDA` for a `complex128` one.
[Numerical Methods](docs/numerical_methods.md#choosing-a-splitting) compares
them.

## Contributing and issues

Contributions are welcome: [Contributing](docs/contributing.md) sets up the
environment and lists the checks a pull request has to pass. If you encounter
problems with this software, open an issue on this repository, or email me
(tangui.aladjidi[at]lkb.upmc.fr).

NLSE is released under the [GNU General Public License v3](LICENSE).
