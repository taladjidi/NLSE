# Installation

## Basic Install

No wheels are published: every install builds from source. Clone the
repository and install with pip:

```bash
git clone https://github.com/taladjidi/NLSE.git
cd NLSE
pip install .
```

This compiles the package's native library (the C++ in `native/`), so it
needs a C++20 compiler, GCC or Clang: on macOS the Xcode Command Line Tools
(`xcode-select --install`). pip runs CMake and Ninja from the machine if they
are recent enough, and fetches them from PyPI if not.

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
| `units` | `pint` | constructor arguments given as quantities with units ([Units](solvers_overview.md#units)) |

Combine them in one install: `pip install ".[opencl,mlx,units]"`, or in the
development environment `uv sync --extra opencl --extra mlx --extra units`.

alkalichi, the vapour model `NonlocalChi` drives, is not on PyPI, so it is
no extra: `pip install git+https://github.com/taladjidi/alkalichi`, or in the
development environment the `alkalichi` group, `uv sync --group alkalichi`
(see [Requirements](#requirements) for its Python).

## Requirements

- **Python**: 3.10 or later for the package; 3.11 or later for the
  `alkalichi` group, because its jax needs it
- **Platforms**: Linux, macOS
- **To build from source**: a C++20 compiler (GCC or Clang), a C compiler and
  `make` (for FFTW), CMake 3.21 or later, which the build fetches when the
  machine has none, and the network or `NLSE_FFTW_URL` (above)

Core dependencies (`numpy`, `scipy`, `matplotlib`) are installed automatically.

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
wheels above are faster to install.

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

## Backend Selection

NLSE picks its default backend when it is imported: CUPY if CuPy imports,
otherwise MLX if MLX imports, otherwise CPU. It checks only that the library
imports, not that it finds a device. Set `NLSE_BACKEND` to a backend name to
choose it for every solver built while it is set; it takes precedence over the
`backend=` argument. `NLSE_BACKEND=auto` is ignored, so each
solver keeps its own `backend=`:

```bash
export NLSE_BACKEND=CPU   # force CPU backend
```

A backend that is named but not installed is replaced by the fastest one that
is, with a warning. A name that is not a backend raises `ValueError`. See the
[Backends](backends.md) page for choosing one per solver and benchmarking them.
