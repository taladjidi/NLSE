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

- **Multi-backend**: CPU (NumPy, FFTW), CUDA (CuPy), OpenCL (PyOpenCL), Apple Silicon (MLX)
- **Multiple solvers**: NLSE in 1D/2D/3D, Coupled NLSE, Gross-Pitaevskii, Driven-Dissipative GPE
- **Four integrators**: split-step Fourier with Lie, Strang or Yoshida splitting, and RK4
- **GPU-accelerated**: a GPU backend by default where one is installed (CuPy, then MLX), and a fallback
  to the fastest backend that can serve a run when the one asked for cannot
- **Extensible**: callbacks for runtime monitoring and adaptive step sizing
- **Checked against physics**: the solvers are tested against closed-form
  solutions — diffraction, Beer's law, a bright soliton — and not only
  against each other. See [Physical Validation](physical_validation.md)

## Where to start

The documentation comes in four kinds:

- **Tutorial**: [NLSE for the gifted amateur](nlse_tutorial.ipynb), one run
  from a solver to a turbulent field, every step with its output. Start there,
  after [installing](installation.md).
- **How-to guides**: one task each, such as
  [running a first 2D simulation](how-to/first-simulation.md),
  [choosing a backend](how-to/choose-a-backend.md) or
  [upgrading](migration.md).
- **Reference**: the [API](api/index), the [solvers](solvers_overview.md),
  the [conventions](conventions.md), the [callbacks](callbacks.md), the
  [environment variables](environment.md) and the [changelog](changelog.md).
- **Explanation**: the [physics](physics_problem.md), the
  [numerical methods](numerical_methods.md), why the [backends](backends.md)
  are fast, how the solvers are [validated](physical_validation.md) and the
  [literature examples](literature-examples.md).

The [examples gallery](auto_examples/index) has working scripts with the
figures they drew.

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
