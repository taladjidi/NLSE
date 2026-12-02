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
   evaluate_delta_n
   adapt_delta_z
   adapt_delta_z_to_error
```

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
```

Three more backend classes are importable from `NLSE.backends` only when their
library is installed, so they have no page here:

- `CUPYBackend`, with CuPy (the `gpu` extra or a `cupy-cuda*` wheel);
- `OpenCLBackend`, with PyOpenCL and pyvkfft (the `opencl` extra);
- `MLXBackend`, with MLX (the `mlx` extra).
