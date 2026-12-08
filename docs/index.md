# NLSE

:::{note}
This site is built from `main`, which is NLSE 5.0.0 or later: the
[Changelog](changelog.md) has what changed since. Check the version you have
with `python -c "import NLSE; print(NLSE.__version__)"`. Upgrading from 4.1.0
or from 5.0.0 breaks existing scripts (from 5.0.0, a string `splitting` now
raises): see [How to upgrade](migration.md).
:::
**NLSE** is a Python package for solving the Nonlinear Schrödinger Equation and related equations using the Split-Step Fourier method. It is designed for simulating light propagation in nonlinear media and Bose-Einstein condensate dynamics.

## Key Features

- **Multi-backend**: CPU (compiled `libnlse_cpu`, FFTW), CUDA (CuPy), OpenCL (PyOpenCL), Apple Silicon (MLX)
- **Multiple solvers**: NLSE in 1D/2D/3D, Coupled NLSE, Gross-Pitaevskii, Driven-Dissipative GPE
- **Four integrators**: split-step Fourier with Lie, Strang or Yoshida splitting, and RK4
- **GPU-accelerated**: a GPU backend by default where one is installed (CuPy, then MLX), and a fallback
  to the fastest backend that can serve a run when the one asked for cannot
- **Extensible**: callbacks for runtime monitoring and adaptive step sizing
- **Checked against physics**: the solvers are tested against closed-form
  solutions — diffraction, Beer's law, a bright soliton — and not only
  against each other

## Where to start

- [**Install**](installation.md): build NLSE from a clone, with the extras for
  your GPU.
- [**First simulation**](how-to/first-simulation.md): propagate a Gaussian
  beam through a Kerr medium and read the field that comes out.
- [**Tutorial**](nlse_tutorial.ipynb): one run from a solver to a turbulent
  field, every step with its output.
- [**Gallery**](auto_examples/index): working scripts with the figures they
  drew.
- [**How-to guides**](how-to-guides.md): one task each, from choosing a
  backend to upgrading a script.
- [**Reference**](api/index): every class and function; the sidebar's
  Reference section also holds the solvers, the conventions, the callbacks,
  the environment variables, the measured performance and the changelog.
- [**Explanation**](physics_problem.md): the equations each solver integrates;
  the sidebar's Explanation section goes on to the numerical methods, the
  backends, the physical validation and the published results the gallery
  rebuilds.

```{toctree}
:hidden:
:caption: Guides

Tutorial <nlse_tutorial>
How-to guides <how-to-guides>
Example gallery <auto_examples/index>
```

```{toctree}
:hidden:
:caption: Reference

API <api/index>
Solvers <solvers_overview>
conventions
callbacks
Environment and caches <environment>
Performance <performance>
changelog
```

```{toctree}
:hidden:
:caption: Explanation

Physics <physics_problem>
Numerical methods <numerical_methods>
backends
physical_validation
Literature examples <literature-examples>
```

```{toctree}
:hidden:
:caption: Project

contributing
optimization-log
```
