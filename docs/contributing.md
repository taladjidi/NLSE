# Contributing

Contributions are welcome! You can open a pull request or create an issue on the [GitHub repository](https://github.com/taladjidi/NLSE), or write to tangui.aladjidi[at]lkb.upmc.fr.

## Development Setup

Clone the repository and create the development environment with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/taladjidi/NLSE.git
cd NLSE
uv sync
```

This creates `.venv` on the Python named in `.python-version`, with the
package in editable mode and the `dev` dependency group (pytest, ruff, ty,
pre-commit, and the scikit-build-core, CMake and Ninja the packaging tests
build with), at the versions pinned in `uv.lock`. It also compiles the native
library and, the first time, FFTW, which need the compilers, `make` and the
network [Installation](installation.md#requirements) lists. Add
`--extra opencl`, `--extra mlx` or `--extra gpu` for a backend, and repeat
them on every later `uv sync`: it removes what it was not asked for. Every
command below, and every git hook, runs through `uv run`, which uses that
environment whatever else is on your PATH, so uv is required.

After changing dependencies in `pyproject.toml`, run `uv lock` and commit
`uv.lock` with it; CI and the hooks refuse a stale lock.

### The native library

The C++ in `native/` builds with CMake into `build/<wheel tag>/`, and the
library is installed with the package, where `NLSE._native.load_library`
finds it. After a change under `native/`, the next `uv run` rebuilds it: uv
sees the changed file (`cache-keys` under `[tool.uv]` in `pyproject.toml`)
and reinstalls the package, and CMake recompiles only what changed. To
rebuild without running anything, sync again with the extras you use:

```bash
uv sync --extra opencl --extra mlx
```

FFTW is built once per machine and key (its tarball's SHA-256, its configure
options, the C compiler and, on macOS, the target), at CMake's configure step,
into a directory of `NLSE_FFTW_PREFIX` (by default the user cache that
[Installation](installation.md#basic-install) names) named after the key, under
a file lock: the packaging tests' wheels, built in fresh directories, and CI,
which keeps the directory with `actions/cache`, reuse it rather than build it
again. Delete that directory to rebuild it. A build
directory remembers the `NLSE_FFTW_URL` and `NLSE_FFTW_PREFIX` it was
configured with; pass `-DNLSE_FFTW_PREFIX=...` (or
`-C cmake.define.NLSE_FFTW_PREFIX=...`) to change them there.

`uv run --no-sync` skips the rebuild. A library older than the Python that
calls it is refused when its ABI version differs, not otherwise.

To build the library on its own, with no Python packaging, run the dev
group's CMake and Ninja, which `uv run --no-sync` puts on the PATH (on macOS,
name the Python whose `mlx` and `nanobind` the MLX extension builds against):

```bash
uv run --no-sync cmake -S native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=.venv/bin/python
uv run --no-sync cmake --build build/native
uv run --no-sync cmake --install build/native --prefix .   # writes NLSE/_lib/
```

`NLSE_NATIVE_LIB_DIR`, when set, is the only directory the loader searches:
point it at a library of your own build to run the package against it. In the
environment `uv sync` makes, the loader looks in site-packages first, so a
library built this way is used only through that variable:

```bash
NLSE_NATIVE_LIB_DIR=$PWD/NLSE/_lib uv run --no-sync python script.py
```

The editable install is also found before `PYTHONPATH`, so
`PYTHONPATH=<other tree>` still imports this tree's NLSE. To run another tree,
build it on its own as above and use an environment without the package:

```bash
UV_PROJECT_ENVIRONMENT=<venv> uv sync --locked --no-install-project --extra opencl --extra mlx
PYTHONPATH=<tree> NLSE_NATIVE_LIB_DIR=<tree>/NLSE/_lib <venv>/bin/python script.py
```

## Running Tests

```bash
# Run all tests
uv run pytest tests/

# Run a specific test file
uv run pytest tests/solvers/test_nlse.py

# Run a single test
uv run pytest tests/solvers/test_nlse.py::test_name

# Verbose output with short tracebacks
uv run pytest tests/ -v --tb=short

# With coverage report
uv run pytest tests/ -v --cov=NLSE --cov-report=term
```

The `NonlocalChi` tests in `tests/physics/` skip unless the `alkalichi` group
is installed (`uv sync --extra opencl --extra mlx --group alkalichi`, on
Python 3.12 or later). CI runs the suite on Linux with Python 3.10 and 3.13,
each in three parallel jobs, and one short run per solver on 3.11 and 3.12; the
CL backend runs on PoCL, a CPU OpenCL device.

### The wheels

The Wheels workflow (`.github/workflows/wheels.yml`) builds six wheels with
cibuildwheel: one per Python from 3.10 to 3.14 for macOS arm64, which carries
the `_nlse_mlx` extension, and one `py3-none` wheel for Linux x86_64, which
serves every Python. It runs on every push to `main`, every release tag, a
pull request that changes the workflow and by hand (**Run workflow**), keeps
the wheels as artifacts of the run and publishes nothing. On each runner the
wheel for the workflow's Python, 3.13, is installed in a clean venv and tested
by `tests/test_packaging.py`, which inspects the sdist and that wheel in the
directory `NLSE_DIST_DIR` names instead of building its own; the other macOS
wheels are built, not tested. The same, locally:

```bash
rm -rf dist
uv build --sdist --out-dir dist
uvx --from cibuildwheel==4.3.5 cibuildwheel --only cp313-macosx_arm64 --output-dir dist dist/*.tar.gz
uv venv --python 3.13 /tmp/wheel-test && uv pip install --python /tmp/wheel-test/bin/python dist/*.whl pytest
NLSE_DIST_DIR=dist /tmp/wheel-test/bin/pytest tests/test_packaging.py
```

`--only` builds the one wheel the test installs: `cp313-macosx_arm64` on
macOS, `cp313-manylinux_x86_64` on Linux. Outside CI cibuildwheel installs no
Python itself, so the macOS wheel needs the python.org CPython 3.13 already
installed; the Linux one needs Docker or Podman. Keep the cibuildwheel version
equal to the one `wheels.yml` pins.

## Linting and Formatting

The project uses [ruff](https://docs.astral.sh/ruff/) for linting and formatting, and [ty](https://docs.astral.sh/ty/) for type checking:

```bash
# Lint
uv run ruff check NLSE/ tests/ examples/ benchmarks/ docs/

# Format check
uv run ruff format --check NLSE/ tests/ examples/ benchmarks/ docs/

# Auto-fix lint issues
uv run ruff check --fix NLSE/ tests/ examples/ benchmarks/ docs/

# Auto-format
uv run ruff format NLSE/ tests/ examples/ benchmarks/ docs/

# Type check
uv run ty check
```

All checks must pass before merging.

### Running them automatically

`pre-commit` wires them into git, so a mistake surfaces in the second before
the commit rather than in the minutes after the push:

```bash
uv run pre-commit install
```

That installs the commit and the push hooks. On **commit**, ruff and ty run,
0.2 s together on an M3 Max with warm caches (ruff 0.16.0, ty 0.0.112,
2026-12-08), and ruff fixes what it can; a changed `pyproject.toml`,
`uv.lock`, YAML file or notebook is checked too. None of them builds the
package, so a native library that does not compile does not stop a commit.
On **push** they run again, and so do the tests the change can reach, on a
fresh build:
[pytest-testmon](https://pypi.org/project/pytest-testmon/) records in
`.testmondata` (one per checkout, ignored by git) which lines each test
executed, and runs the tests whose lines changed since. It follows Python in the
pytest process only, so two more hooks cover the rest. A pushed change to any
other file the tests can depend on (a native or kernel source, `pyproject.toml`,
`uv.lock`, a data file outside `docs/`) runs the whole suite. The tests marked
`untraced`, which read the tree as text (docs, examples, packaging, kernel
sources) or run the package in a child Python, run on every push: give a new
test of either kind `pytest.mark.untraced`. A checkout with no record, or a
change to the installed packages, runs the whole suite too. A new worktree
starts with no record, so its first push runs the whole suite; seed it first:
sync with the main checkout's interpreter (`uv sync --locked … --python
<main checkout>/.venv/bin/python`, the record is keyed by Python version) and
copy its `.testmondata` over. One case escapes: a
test that only reads a module's constant, executing none of its lines, is not
selected when the constant changes; CI, which runs the whole suite on every push
to `main`, is the net. The push hooks need Python 3.11 or later,
pytest-testmon's floor. On work in progress, `git commit --no-verify` skips
the commit hooks and `git push --no-verify` the push hooks.

Every hook but the lock check runs its tool through `uv run --locked`: the
versions in `uv.lock`, from `.venv`, so another Python or an older install of
the package earlier on your PATH cannot stand in for them. Run them by hand
over the whole repository with:

```bash
uv run pre-commit run --all-files
uv run pre-commit run --all-files --hook-stage pre-push   # the whole test suite
```

ty checks `NLSE/` only, and fails only on diagnostics that are not already
recorded in `ty-baseline.json`. A recorded diagnostic is matched by file,
rule and columns, not by line number: moving it is fine, but renaming or
reformatting the line it is on reports it again. Then either fix it, or, once
you have checked it is the same diagnostic, run
`uv run ty check --update-baseline` and commit the file. Do the same after
fixing recorded ones, which shrinks it. Never update it to absorb a new
diagnostic: review reads the diff of `ty-baseline.json`, where a moved entry
changes only its columns and a new one adds an entry.

## Where the time goes

`out_field` runs the main loop. Where it can, a backend takes many steps in one
native call (`open_segment`); otherwise each step goes through the private
`_split_step`, which advances the field by one $\delta z$. Most of
`out_field` itself handles its arguments: scaling the field to its SI units,
sending the arrays to the device, and so on.

A step is Fourier transforms and elementwise multiplications, and both are
optimized:

- The transforms are planned once and the plans cached, by each backend's
  `_build_fft` method.
- The elementwise multiplications and exponentials are kernels, in
  `NLSE/kernels/`, by backend: `cpu*.py` bind the C++ kernels of
  `libnlse_cpu`, `cupy*.py` the CUDA C that CuPy compiles the first
  time it runs, `cl*.py` the OpenCL C, and `mlx_kernels.py` and
  `metal_step.py` the Metal ones. The CPU kernels are compiled when the
  package is built.

The kernels work *in place*, modifying the field array rather than returning
a copy, which saves memory and is in general faster.

Before optimizing anything, measure it: profile the run and find the function
that limits it, then work on that one.
[`scalene`](https://github.com/plasma-umass/scalene) gives an accurate,
low-overhead first overview, with a graphical output. On NVIDIA GPUs,
[`nsys`](https://developer.nvidia.com/nsight-systems) profiles the whole run
and [`ncu`](https://developer.nvidia.com/nsight-compute) one kernel, down to
the instructions it executes.

## Code Style

- **Formatter**: ruff (88-character line length)
- **Docstrings**: Google style (`Args:`, `Returns:`, `Raises:` sections), ruff's
  `google` convention plus `tests/test_docs.py` for numpy-style sections
- **Type checking**: ty, on `NLSE/`, against the baseline in `ty-baseline.json`
- **Examples**: they follow Nature's figure rules: each calls
  `matplotlib.style.use(_figures.STYLE)` after its imports
  (`examples/nature.mplstyle`: the group's colours and markers, Nature's type and
  strokes), takes its width from `_figures` (89, 120, 136 or 183 mm), letters its
  panels with `letter_panels`, and gives data curves no colour of its own. The
  gallery build checks each figure (`docs/figure_rules.py`, also by hand:
  `python docs/figure_rules.py examples/gpe.py OUTDIR`)
- **Plots**: code in NLSE/, examples/, benchmarks/, docs/ and the notebooks draws on the
  Figure and Axes it made, never through pyplot's current figure (`tests/test_docs.py`)

## Building the documentation

```bash
uv sync --group docs
uv run python -m sphinx -b html docs docs/_build/html -W --keep-going
uv run python -m http.server -d docs/_build/html      # then open http://localhost:8000
```

On Python 3.12 or later (`.python-version` names 3.13), the `docs` group also
builds alkalichi, which the vapour pages run (`examples/alkalichi_vapour.py`,
`examples/cosmological_particle_creation_vapour.py`,
`examples/vortex_shedding.py`, `examples/trapped_fluid.py`,
`examples/prethermal_fluid.py`, `examples/melting_lattice.py`): it needs what
[Installation](installation.md#requirements) lists for it. The animation of
`examples/vortex_precession_animation.py` is written through `ffmpeg`, which
must be on the PATH (`brew install ffmpeg`, `apt-get install ffmpeg`): without
it the build fails under `-W`. On a machine with neither Arial nor Helvetica, as
most Linux ones, it also needs Liberation Sans (`apt-get install
fonts-liberation`): a wider font runs out of the figures, and the build refuses
them. `docs/conf.py` sets `NLSE_DOCS_BUILD=1`, which `examples/benchmarks.py`
and `examples/vortex_precession_benchmark.py` read to run a short sweep; run
them outside Sphinx for the full one.

`-W` turns warnings into errors, which is what CI does: a broken
cross-reference or a page missing from a toctree fails the build rather than
shipping. A new how-to page goes in the hidden toctree of `docs/how-to-guides.md`, with a
caption line in the list above it, every other page in one of `docs/index.md`'s.
`--keep-going` reports them all before failing. The API pages are generated by
autosummary from the list in `docs/api/index.md`: add a new public class or
function there, with a Google docstring (ruff enforces the convention).

A code block of more than `FOLDED_CODE_LINES` lines (`docs/conf.py`) is folded
on the built page; what an example prints is not.

The drawings in [Performance Tips](backends.md#performance-tips) are TikZ
sources in `docs/img/performance/`, committed with the SVG each one makes,
since the build has no TeX. After editing one, or `performance.sty`, run
`uv run python docs/make_performance_figures.py`, which needs `lualatex` and
`pdftocairo` (poppler) on the PATH, the DejaVu Sans fonts (`DejaVuSans.ttf`,
`DejaVuSans-Bold.ttf` and `DejaVuSans-Oblique.ttf`, which TeX Live ships) and
the TikZ libraries `arrows.meta`, `calc`, `decorations.pathreplacing`,
`patterns` and `positioning`. Each SVG records the digest of its sources, so
`tests/test_docs.py` fails on a source edited without a rebuild.

A table of numbers over about 40 cells is drawn as a bar chart, the table kept
under it in a `<details>` element as the numbers' only source. Put
`<!-- chart: <name> -->` on the line before the table, add `<name>` to
`CHARTS` in `docs/make_table_charts.py` (the columns that name a group, the
columns each panel draws; its docstring lists the cells it reads), and add the
figure `img/charts/<name>.svg` above with an `:alt:` line. The SVGs are not
committed: before it reads a page, the build runs `docs/make_table_charts.py`
(a `builder-inited` hook in `docs/conf.py`), which draws into
`docs/img/charts/` each chart whose table, script or `docs/bar_charts.py`
changed, and stops the build on a marker with no chart or a cell it cannot
read. Drawing all 49 took 6.4 s on an M3 Max (Python 3.13, matplotlib 3.11.1);
a build that changed none draws nothing and reads no chart's page again.
`uv run python docs/make_table_charts.py` draws them alone. `tests/test_docs.py`
fails on a marker whose chart does not draw, on a chart with no figure or with
its table outside a `<details>`, and on a chart figure with no chart or no
`:alt:` line.

The gallery runs every script in `examples/` but its five helpers, `_figures.py`,
`_fluid_time.py`, `_held_fluid.py`, `_output.py` and `_twa.py`. The whole job takes 1 h 52 min on
a GitHub runner (the weekly run of 2026-12-07, at `01972ec3`); the examples
alone take 10 min 40 s on an M3 Max (the `gallery` branch built from `b18a4edb`). sphinx-gallery keeps what it ran
in `docs/auto_examples/` and runs a script again only when its source changes,
so a second build runs none, and neither does a change to `NLSE/` or to
`sphinx_gallery_conf` alone. That directory is not in `main`: it is built on a
developer's machine and pushed to the `gallery` branch, one commit that each
push replaces, which CI unpacks before its build. After changing an example, and
before pushing the change:

```bash
docs/push_gallery.sh
```

It builds the site with the environment as installed (`uv sync --group docs`
first, with the extras the machine uses) and pushes `docs/auto_examples/`.
The pages show what the machine that built them printed and timed, with the
paths in a warning cut to the repository. A push made without it still builds:
the runner runs the examples that changed, again on every push until the
branch is updated, and a repository with no `gallery` branch runs them all.

Only a script's own source makes it run again. After a change to `uv.lock`, to
`examples/_output.py`, `examples/_twa.py`, `examples/_fluid_time.py` or
`examples/_held_fluid.py`, run every
example (the command below) before the script: the pages otherwise keep what the
previous environment produced.

A change to `NLSE/` that breaks an example therefore passes CI, and the weekly
run is the first to fail on it. That run, and one started with **Run
workflow** on the Actions page, run every example against the current code and
fail if one raises. They also check the site's external links
(`sphinx -b linkcheck`), where a broken link warns and does not fail. To run
every example locally:

```bash
uv run python -m sphinx -b html docs docs/_build/html -W -D sphinx_gallery_conf.run_stale_examples=True
```

The page and the images of a deleted or renamed example are removed at the
next build (`drop_pages_of_deleted_examples` in `docs/conf.py`).
