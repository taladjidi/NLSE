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

A medium given by its susceptibility against intensity, which `NLSE.chi` takes.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ChiTable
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
   Backend
   CPUBackend
```
