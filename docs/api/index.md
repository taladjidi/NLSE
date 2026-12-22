# API reference

Everything below is importable from the top-level package, `from NLSE import ...`,
except the backends, which live in `NLSE.backends`.

## Solvers

```{eval-rst}
.. currentmodule:: NLSE

.. autosummary::
   :toctree: generated
   :nosignatures:

   NLSE
   NLSE_1d
   NLSE_radial
   NLSE_3d
   CNLSE
   CNLSE_1d
   GPE
   DDGPE
```

## Media

A medium given by its susceptibility against intensity, which `NLSE.chi` takes,
and alkalichi's nonlocal $\chi(x, y)$, which runs `out_field` slab by slab.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ChiTable
   NonlocalChi
```

## Schemes

The values `out_field`'s `splitting` and `method` take. Only a member selects a
scheme: a string, even a member's value such as `"strang"`, raises `TypeError`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   Splitting
   Method
```

## Callbacks

```{eval-rst}
.. autosummary::
   :toctree: generated

   sample
   norm
   adapt_delta_z
   adapt_delta_z_to_error
   LossNoise
```

## Vortices

NLSE has no vortex code: [PhaseUtils](https://taladjidi.github.io/PhaseUtils/) detects and sorts them
(`PhaseUtils.vortices`), on the arrays `simu.to_numpy` returns.

## Backends

```{eval-rst}
.. currentmodule:: NLSE.backends

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_backend
   list_available_backends
   backends_by_speed
   fastest_backend_supporting
   tune_cpu_step
   Backend
   CPUBackend
   DeviceError
```

Three more backend classes are importable from `NLSE.backends` only when their
library is installed, so they have no page here:

- `CUPYBackend`, with CuPy (the `gpu` extra or a `cupy-cuda*` wheel);
- `OpenCLBackend`, with PyOpenCL and pyvkfft (the `opencl` extra);
- `MLXBackend`, with MLX (the `mlx` extra).

### Available backends

| Backend | Name | Library | Hardware | FFT |
|---------|------|---------|----------|-----|
| CPU | `"CPU"` | NumPy + C++ (`libnlse_cpu`) | Any CPU | FFTW 3.3.11 (native) |
| CUPY | `"CUPY"` | CuPy | NVIDIA GPU (CUDA) | cuFFT |
| OpenCL | `"CL"` | PyOpenCL | Any GPU/CPU with OpenCL | VkFFT |
| MLX | `"MLX"` | Apple MLX | Apple Silicon | VkFFT in the native Metal step, MLX FFT elsewhere |

By default, NLSE picks its backend when it is imported: CUPY if CuPy imports,
otherwise MLX if `mlx.core` imports, otherwise CPU. Only the import is
checked, not that a device answers. A backend asked for by name that is not
installed is replaced by the fastest one that is, in the order CUPY, MLX, CL,
CPU (`backends_by_speed`), with a warning; a name that is not a backend raises
`ValueError`. `NLSE_BACKEND`
([Environment variables](../environment.md)) overrides every solver's choice.

### Backend capabilities

| Feature | CPU | CUPY | CL | MLX |
|---------|-----|------|----|-----|
| Single precision | Yes | Yes | Yes | Yes |
| Double precision | Yes | Yes | Device-dependent | No |
| Non-local interactions | Yes | Yes | Yes | Yes |
| Broadcasting | Yes | Yes | Yes | Yes |

CUPY, OpenCL and MLX step non-local and chi(I) runs in passes of their own
where the run qualifies ([Backends](../backends.md)); elsewhere the solver
drives each step from Python, on the same backend. For a `complex128` field on a backend without
double precision, see
[Batches and double precision](../backends.md#batches-and-double-precision).
