# How to install NLSE

## Basic Install

No wheels are published: every install builds from source, on Linux or on
macOS with Apple silicon. Windows is not supported yet
([Requirements](#requirements)). Clone the repository and install with pip:

```bash
git clone https://github.com/taladjidi/NLSE.git
cd NLSE
pip install .
```

This compiles the package's native library (the C++ in `native/`), so it
needs a C++20 compiler, GCC or Clang: on macOS the Xcode Command Line Tools
(`xcode-select --install`). pip runs CMake and Ninja from the machine if they
are recent enough, and fetches them from PyPI if not.

With [uv](https://docs.astral.sh/uv/), `uv venv` then `uv pip install .` does
the same; activate the environment before running Python:
`source .venv/bin/activate`.

The library links [FFTW 3.3.11](https://www.fftw.org/), which the build
compiles from its release tarball with FFTW's own `configure`: that needs a C
compiler and `make` as well, and the network, to download
`https://www.fftw.org/fftw-3.3.11.tar.gz` (checked against its SHA-256). It
takes 1.5 to 3.5 minutes, once per machine and compiler: the built FFTW is kept
in `~/Library/Caches/NLSE/fftw` on macOS, `$XDG_CACHE_HOME/NLSE/fftw` or
`~/.cache/NLSE/fftw` on Linux, and every later build reuses it, in seconds.
Two environment variables change that:

- `NLSE_FFTW_URL`: where the tarball comes from, a URL or a local file, for a
  machine without the network: `NLSE_FFTW_URL=/path/to/fftw-3.3.11.tar.gz pip install .`
- `NLSE_FFTW_PREFIX`: the directory the built FFTW is kept in.

Both are CMake variables too, which pip passes through scikit-build-core:
`pip install . -C cmake.define.NLSE_FFTW_URL=/path/to/fftw-3.3.11.tar.gz`
(`uv build` takes the same `-C`; `SKBUILD_CMAKE_DEFINE="NLSE_FFTW_URL=..."` in
the environment does the same).

To work on the package itself, see [Contributing](contributing.md#development-setup).

On macOS the build downloads VkFFT 1.3.4 for the Metal step once per machine,
into `~/Library/Caches/NLSE/vkfft` (or `NLSE_VKFFT_DOWNLOAD_DIR`), and reuses it
after. Without network access, point `NLSE_VKFFT_URL` at a local copy of
its [release tarball](https://github.com/DTolm/VkFFT/archive/refs/tags/v1.3.4.tar.gz),
as a CMake define:

```bash
pip install . -C cmake.define.NLSE_VKFFT_URL=/path/to/v1.3.4.tar.gz
uv sync -C cmake.define.NLSE_VKFFT_URL=/path/to/v1.3.4.tar.gz
```

The environment works too, `NLSE_VKFFT_URL=/path/to/v1.3.4.tar.gz pip install .`,
but only for a build directory's first configure: CMake keeps what it found then.

## Optional extras

| Extra | Installs | For |
|---|---|---|
| `gpu` | `cupy` | the CUPY backend, on NVIDIA GPUs (see below) |
| `opencl` | `pyopencl`, `pyvkfft`, `mako` | the CL backend |
| `mlx` | `mlx` | the MLX backend, on Apple silicon |
| `units` | `pint` | constructor arguments given as quantities with units ([How to pass quantities with units](how-to/units.md)) |

Combine them in one install: `pip install ".[opencl,mlx,units]"`, or in the
development environment `uv sync --extra opencl --extra mlx --extra units`.

alkalichi, the vapour model `NonlocalChi` drives, is not on PyPI, so it is
no extra: `pip install git+https://github.com/taladjidi/alkalichi`, or in the
development environment the `alkalichi` group, `uv sync --group alkalichi`
(see [Requirements](#requirements) for its Python).

## Requirements

- **Python**: 3.10 or later for the package; 3.12 or later for the
  `alkalichi` group, as alkalichi requires (`requires-python = ">=3.12"`):
  below that the group installs nothing
- **Platforms**: Linux on x86-64 or arm64, and macOS on Apple silicon (the
  macOS build compiles the MLX extension, whose build requirements are
  pinned for arm64 only). Windows is not supported yet: the native library
  has no build for it. CI tests Linux, the pre-push hook macOS
- **To build from source**: a C++20 compiler (GCC or Clang), a C compiler and
  `make` (for FFTW), CMake 3.21 or later, which the build fetches when the
  machine has none, and the network or `NLSE_FFTW_URL` (above). On Apple
  silicon the build also fetches `mlx` 0.32.0 and `nanobind` 2.13.0 from
  PyPI (`build-system.requires`), whatever the extras
- **For alkalichi**, which builds its native library and its own FFTW 3.3.11
  as it installs: the same compilers and `make`, CMake 3.26 or later, and the
  network or `ALKALICHI_FFTW_URL`, a local copy of FFTW's tarball

Core dependencies (`numpy` 2 or later, `scipy`, `matplotlib`) are installed automatically.

## GPU Backends

Unless CuPy or MLX is installed, NLSE runs on the CPU backend (NumPy and the C++ kernels of `libnlse_cpu`, with FFTW for the transform), even with the `opencl` extra: OpenCL is never the default. For GPU acceleration, install one or more of the following:

### CUPY (NVIDIA CUDA)

For NVIDIA GPUs with CUDA support:

```bash
pip install cupy-cuda13x   # for CUDA 13.x
# or
pip install cupy-cuda12x   # for CUDA 12.x
```

The `gpu` extra installs the `cupy` package instead, which PyPI ships as source
only, so it compiles against the CUDA toolkit on the machine. The prebuilt
CuPy wheels above are faster to install.

See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for details.

### OpenCL (Cross-platform GPU)

For AMD, Intel, or NVIDIA GPUs via OpenCL:

```bash
pip install ".[opencl]"   # pyopencl, pyvkfft and mako
```

You also need an OpenCL runtime installed for your GPU. On macOS, OpenCL is available by default.

### MLX (Apple Silicon)

For Apple Silicon Macs:

```bash
pip install ".[mlx]"
```

MLX provides native GPU acceleration on Apple hardware.

## Troubleshooting

The first two are problems we have hit on a CUDA 13.3 toolchain, in the
libraries around NLSE rather than in it, so the symptoms can be confusing. The
third is left behind by NLSE before 4.0.0.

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

**`import NLSE` succeeds but `NLSE.__file__` is `None`.** Versions before 4.0.0
wrote their cache inside the installed package. Uninstalling then left an empty
`site-packages/NLSE/` directory behind, which Python imports as an empty
namespace package. Delete it by hand:

```bash
rm -rf "$(python -c 'import site; print(site.getsitepackages()[0])')/NLSE"
```

The cache now lives outside the package, so this cannot recur.

## Backend Selection

[How to choose or force a backend](how-to/choose-a-backend.md).
