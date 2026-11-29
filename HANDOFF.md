# Handoff

## State (2026-11-27)

A full audit of the repo was done at commit `fa7aa59` (v4.1.0 plus six
commits). Every finding that was to be fixed is fixed and merged into `main`
with `--no-ff`, one topical branch each. This file was shrunk on 2026-11-27
to what is still open: the record of the merged work (the ranked findings,
the measurements, the verification runs) is `git show 5dc5c6a:HANDOFF.md`,
and the figures that matter are in `docs/optimization-log.md` and
`CHANGELOG.md`.

Specs, patches, scripts and logs are outside the repo, in
`~/Documents/LKB/NLSE_tangui_fix_specs/`.

`CHANGELOG.md` has an `## Unreleased` section with every change, the breaking
ones first. The next release is a major one (5.0.0 is the suggestion); the
version is not bumped and nothing is published.

`main` is pushed after each reviewed merge (owner, 2026-11-27: "No push also
to main as we go along !"). The auto-mode classifier refused `git push origin
main` once: when it does, ask the owner to run `! git push origin main`, and
do not look for another way.

### Merged

`git log --merges --oneline fa7aa59..main` is the full list.

| Work | Merge |
|---|---|
| Audit fixes: p7 docs, packaging, CI; p6 closed-form tests and cache isolation; p5 kernel cleanup; p3 GPE units; p1b run state; p1a stepping loop; p4 non-local response; p2 coupled solvers | `ed00008`, `3f3b6dd`, `36d952d`, `7a5fd6a`, `bcda6d8`, `41f39a4`, `4eef782`, `36bf9e1` |
| Post-merge test fixes; RK4 step bounded by the grid's fastest linear rate | `b76f9e5`, `8bce83b` |
| CPU complex64 kernels in float32 | `71db255` |
| CuPy: nonlinear step in the inverse cuFFT store callback; separable propagator in the forward one; the 4096² column pass (closed, log only) | `5113580`, `ce290d8`, `6fbb522` |
| `roofline.py`: the CPU flops probe reads the FMA peak (it read half on arm64) | `fix/roofline-flops-probe` |
| uv, ruff and ty | `62bd2e8` |
| Batches over several parameter axes: CPU, OpenCL, CuPy without callbacks | `496cd96`, `f26b694`, `083a2d9` |
| Transform wording and the library re-measure | `c04afd7` |
| Tests that bite (mutation audit) | `9487346` |
| CPU blocked step; its scratch from a private mapping; its two tests that numba's threading layer decides | `7518025`, `4bb3432`, `e60e2a4` |
| Debloat: repo, tests, package, `pyproject.toml` | `5faeb6e`, `fd0e6af`, `f29b585`, `f8d224e` |
| Benchmark waits on what lazy transforms return (MLX was timed doing nothing) | `3dfc28f` |
| Docs: gallery cached in CI; page review along Diataxis | `18f4cc7`, `3bd8af5` |

Last full suites: Mac (CPU, OpenCL, MLX) 2565 passed, 187 skipped, 85
deselected at `feat/power-1d-per-length` (box, CuPy and OpenCL: 2680 passed, 68 skipped,
six times and once with `NLSE_FUSE_PROPAGATOR=0`, tree
`~/Documents/nlse_power1d_08c9f13` there); 2547 at
`perf/mlx-two-vectors` (box, CuPy and OpenCL, on its first
three commits: 2662 passed, 67 skipped, six times and once with
`NLSE_FUSE_PROPAGATOR=0`, tree `~/Documents/nlse_mlx2v_3b5114b` there); 2536
at `perf/cpu-pcore-threads` on `70f3c25`; 2526 at
`fix/closing-review` (its box runs are in its entry, under
"Resume here"); 2496 at `perf/gpu-p4` (2382 and 221 on `main` before it); box, combined environment
(CuPy and OpenCL), 2620 passed, 57 skipped, none failed, six times and once
with `NLSE_FUSE_PROPAGATOR=0`, at `01e15c8` (2026-11-28,
`~/Documents/nlse_p4r2_scripts/results/suite_01e15c8_*.txt` there; 2466 and
104 at `77edad9`). Each box run also reports 13 errors, all of
`tests/test_packaging.py`: `nlse_env_both` has no hatchling. The branch's
last commit (`bbead51`, one test and two sentences) ran there as
`tests/backends/test_fused_paths.py` only: 171 passed, 1 skipped. So
everything on `main` up to `402601a` has now run on CuPy, `NLSE_3d`'s Strang
merge included (timed there too: optimization log).

### Debloat audit (2026-11-29), not acted on

A read-only review, reported to the owner, nothing changed yet. Largest
items: HANDOFF.md itself (lines 247-2138 are a diary git keeps); CuPy's
`cp.fuse` twin `kernels/cupy.py` (needs a CUDA timing); `rk4_rhs_coupled_fused`
on CL and CuPy is unreachable; the cache/lock code of `cpu_tuning`,
`metal_tuning` and `benchmark` is three copies; the `kernels_cpu/gpu/cl`
aliases load pyopencl at `import NLSE` (90 ms); the switches
`NLSE_FUSE_PROPAGATOR`, `NLSE_CPU_BLOCKING`, `TUNE_ON_FIRST_RUN`. The 5.0.0
GitHub release is renamed "corrected physics, constructors by keyword".

### Resume here (written 2026-11-28)

**State on 2026-11-29, after the night session.** This block wins where the
text below differs. Nothing is in flight: the four packages are landed or
pushed, and `main` = `origin/main` = `5611c17` plus the commit holding
this text and one log entry. The
worktrees are under `NLSE_tangui_fix_specs/native_core/land/`, each with its
own `.venv` (`unset UV_PROJECT_ENVIRONMENT`, then `uv run --no-sync`; `uv
sync --locked --extra opencl --extra mlx` there rebuilds its library, which
`--no-sync` never does). On `main`, uv and the git hooks run with
`UV_PROJECT_ENVIRONMENT` on `native_core/gates_venv` (Metal ABI 4 since this
session). Pushes ran under the Mac timing lock, since the hook runs the
suite.

1. **Metal batches (S2b): merged and pushed.** `57c773b` merges
   `feat/metal-batches` (`0b7f528`, then `ff4c9b8`); docs in `13417d9`
   (CHANGELOG, two optimization-log entries). Decisions, mine:
   - T5 (the remainder as a second native program) is rejected by its own
     rule: 2.9% at 2048², nothing at 4096². It is kept on the local branch
     `perf/metal-remainder-native` (`80f2142`), and logged.
   - D4 is closed: a one-value array `n2` at 4096² over 15 rounds has a
     native slope of 4.94 (4.00-6.53) ms against MLX's 7.07 (6.19-9.18)
     (`native_core/metal_s2/results/s2b/m2_4096_r15.txt`).
   - Review without context on `d9beff2..`: one MAJOR, fixed in `ff4c9b8`.
     `nlse_metal_context_bytes` read the potential buffer while a step on
     another thread released it (member count changed): a use-after-free
     that killed Python. The context now reads an atomic byte count.
   MINOR, not fixed: a zero-size batch axis warns "libnlse_metal failed"
   before falling back (`mlx_backend.py`, return None when the batch is
   empty); `_fill` takes 6 arguments and `_native_params` returns a 5-tuple
   through 8 returns; a bare `2` twice in `mlx_backend.py`; no test of a
   field broadcast over a wider parameter batch, nor of `tuned_step`'s
   `(batch, ny, nx)` key; the batch tests compare with CPU complex128, not a
   closed form per member; zero whole steps plus a remainder is not offered
   natively; the tuner measures at batch 1. Not checked by the reviewer: a
   GRID propagator with a batch through Python, a `maxBufferLength`
   failure, the 2^32 index limit, non-square grids, Ctrl-C with batches.
   The reviewer's probes left tuning entries for 16, 17, 34, 170 and 256
   point grids in the Metal tuning cache.
   Open, not started: any array-valued parameter sends the step-size setup
   to `_energy_rates_on_host` (`NLSE/solvers/step_size.py`), about 400 ms a
   call at 4096² against 97 ms unbatched, 94.6 against 16.4 ms at 2048²
   (optimization log). Letting the device path reduce per member would
   remove it on every backend.
   `native_core/metal_s2/tree` is at `ab34c00`, before the batches: measure
   S2b from `land/metal_s2`. Reproducing the race put three macOS crash
   dialogs on the owner's screen: reproduce a native crash once, never in a
   loop.
2. **CPU kernels: pushed, not merged.** `feat/native-cpu-kernels` =
   `origin` = `16fea8d` since the FFT merge (item 4); the kernels alone
   end at `5ea8f21` (hook: ruff, ty and the suite passed). The review
   on `746d6f0..b9318f6` found two MAJOR, both fixed: `a470f1d` (another
   key's cached entry, nested too deep for json to write back, stopped the
   import: `_read_grains` now drops every entry a measurement could not
   have kept) and `5ea8f21` (the two new exports had kept ABI 3, so a stale
   build failed in `dlsym` instead of with the build hint: cpu ABI is 4).
   MINOR, not fixed: `_LOSS_SOLVED_LIMIT = 0.1` is still a literal in
   `kernels/cupy.py`, `kernels/mlx_kernels.py` and the CUDA, CL and Metal
   sources, and no test says `cpu._LOSS_*` come from the library; three
   comment figures the sweep files do not support (`cpu.py` "up to 65%
   slower" against +85% and +119%, and "1.4% at most", true only of the
   streaming kernels from 1024²; `kernels.h` "tie on a Zen 2" against +104%
   and +18% at 512²); the 16-`SPAN` candidate is 47% slower than 4 at 1024²
   on the Mac for the complex64 propagator, and the tuner times at 2048²;
   bare `"0"`/`"1"` and a fourth copy of the `NLSE_FORCE_TUNING` parsing in
   `cpu.py`; `CLAUDE.md` does not say the kernel grains follow
   `NLSE_FORCE_TUNING` and `NLSE_CACHE_DIR`. Never merged to `main` before
   numba is out of `pyproject.toml`.
3. **OpenCL typed kernels: merged and pushed.** `41fc586` merges
   `perf/cl-typed-kernels` (`1b2f473`, CI run 46202277042 passed on pocl);
   docs in `5611c17` (CHANGELOG, an entry closing "## OpenCL" in the
   optimization log with the ten forms on both machines, a forward pointer
   from "Deployed: the Rabi coupling inside the fused coupled kernels").
   Mac: no form slower than the branch point (1.00x to 9.2x), `bits 0.0`
   (`native_core/opencl/results/land_fix/`). Box, on the rule I restated
   (`bits 0.0`, and each form's median below 1.00 or inside the range of a
   same-code control, 0.999-1.001 in `land_box/aa.jsonl`): the three forms
   with `omega` are 1.07x to 1.24x faster, the others tie, the non-local
   form reads 0.980 at 1024². With ten simulations alive on the 8 GB card
   4096² is unreadable (single rounds from 0.697 to 1.353); with one alive
   (`scripts/trees_ab_one.py`, `land_box/trees_one.jsonl`) it reads
   0.995-1.001. Why ten alive scatter that much is not established.
   MINOR, not fixed: `rk4_axpy` (`kernels/cl.py`) casts its coefficient
   without `_cast_params`; the type parser misreads a comment inside a
   parameter list; a bare `2` in `templating.py`; `rabi_coupling`
   duplicates `rabi_rotate` in `kernels.cl`; `EXPECTED_ARG_DTYPES` omits
   `coupled_nl_prop_c`. Older than the branch, not fixed: `CNLSE` with a
   one-value array `omega` fails in RK4 on CL (`ndarray * Array`) and in
   the split step on MLX (`mlx_kernels.py`, `math.cos` of an array). Not
   timed: complex128 on OpenCL. The stale files in
   `native_core/opencl/results/land/` are the owner's to delete.
4. **CPU FFT: merged into `feat/native-cpu-kernels` and pushed, not on
   `main`.** v6 (`native_core/cpu_fft/patches/v6`, six commits
   `facdb8a`..`17a5053` on the local `feat/native-cpu-fft`) fixed the v5
   review's three MAJOR: each transform holds a second plan,
   `FFTW_MEASURE | FFTW_UNALIGNED`, from the same wisdom, the lazy ESTIMATE
   plan is gone, and `LOCK_STALE_AFTER` is 420 s. `abf8815` merges it into
   the kernels branch (cpu **ABI 5**, both sides having taken 4;
   `docs/backends.md` combined by hand). A review without context found no
   CRITICAL and two MAJOR, both in `docs/backends.md`, fixed in `6f01f53`;
   `16fea8d` sets the test stub's ABI to 4.
   Gate on the merged tree (`native_core/cpu_fft/scripts/step_gate.py`: the
   step with FFTW over the same step with scipy's transforms, one process,
   paired medians, limit 1.02), complex64 then complex128, each at 1024²,
   2048², 4096²: Mac 0.771, 0.870, 0.924 and 0.895, 0.781, 0.876; box
   0.822, 0.802, 0.846 and 0.837, 0.821, 0.867
   (`native_core/cpu_fft/results/merged/`). Suites: Mac 3469 passed, 218
   skipped; box 2787 passed, 130 skipped; the push hook passed.
   Decisions, mine: v6's second plan is made with the first one, not at the
   first misaligned call (that needs one more export). The cost is the
   first run from an empty cache, 1.0x to 1.8x longer by the architect's
   figures, which I did not re-measure (4096²: box 84.9 to 147.7 s
   complex64, 113.3 to 168.2 s complex128; Mac 35.7 to 65.4 s and 37.9 to
   38.1 s; `results/v6/first_run_mac_v6.txt`). A merge commit, not a
   rebase.
   Limits the architect reported: at odd sizes FFTW loses to scipy even
   aligned (Mac 2047² complex64 19.8 against 13.4 ms; box 1023² 8.8 against
   5.3 ms). numba is still read by `available_threads()`, `_host()` (in
   `_cache_key`), `cpu_tuning.py`, `benchmarks/roofline.py` and
   `benchmarks/cpu_blocked_step.py`: all of it goes with numba.
   MINOR, not fixed: the step entry's `_cache_key` has no pool size, FFTW
   version or kernel grain and still carries `scipy-x.y`, so a step tuned
   under `NLSE_CPU_THREADS=2` is reused on a pool of 16; `cpu.py`
   `_take_tuned_count` clears `_count_pending` even when the tuner
   deferred, holds `self._planning` while it reads the cache and clears
   plans, and `fft_threads()` reads the file again on a cache hit; wisdom
   files older than the second plan are measured again once
   (`CACHE_VERSION` not raised), and a cached step entry could name a row
   plan the new row wisdom lacks; the tuning and wisdom locks share
   `LOCK_STALE_AFTER` and have no heartbeat; a stale comment on the fork
   test (`tests/backends/test_cpu_fft.py:336`);
   `test_data_off_the_alignment_runs_on_a_plan_from_the_wisdom` leans on
   `ENTER_S = 0.05` and on `FFTW_ALIGNMENT = 16`; the `twin` label in
   `results/v6/misaligned_cost_mac.txt`. The branch's own `HANDOFF.md`
   says 300 s for the lock: this file is the one to read. Not checked by
   the reviewer: the CHANGELOG, the merge of `ci.yml`, `fftw.cmake`, the
   engineering rules in the new code.
   Next on this branch: numba out of `pyproject.toml`, then the merge to
   `main`.
5. **Before and after the rework, measured** (the owner asked): `main` at
   `5611c17` against `fa7aa59` (2026-08-06, the last commit before work
   resumed on 2026-11-26), `benchmarks/profile_backends.py --baseline
   fa7aa59 --rounds 4 --sizes 1024 2048 4096`, complex64, ms per step, run
   from an environment without the package (`e0d2e1c` documents why and
   lets a failing side say why). Files:
   `NLSE_tangui_fix_specs/native_core/vs_fa7aa59/{mac,box,scripts}/`.
   Ratios are now over before, at 1024², 2048², 4096².
   - M3 Max, `NLSE`: CPU split step 0.93x, 0.75x, 0.72x (the last two
     under 21-30% scatter); CPU RK4 0.96x, 1.00x, 0.99x; OpenCL split step
     0.21x, 0.62x, 0.91x; OpenCL RK4 0.22x, 0.63x, 0.81x; MLX split step
     0.43x, 0.34x, 0.73x; MLX RK4 0.95x, 0.99x, 1.00x.
   - M3 Max, `CNLSE`: OpenCL split step 0.21x, 0.64x, 0.89x; OpenCL RK4
     0.27x, 0.63x, 0.81x; MLX ties everywhere (0.99x-1.00x); CPU split
     step 0.92x, 0.91x, then see below; CPU RK4 1.00x, then see below.
   - RTX 3050, `NLSE`: CuPy split step 0.79x, 0.80x, 0.84x; OpenCL RK4
     0.87x, 0.90x, 0.92x; CuPy RK4 and the OpenCL split step tie.
     `CNLSE`: OpenCL RK4 0.87x, 0.90x, 0.92x; the rest ties (0.96x at
     4096² under 6-8% scatter). The tool's `CNLSE` has no `omega`, so the
     Rabi gains are not in these tables. CPU was not run on the box.
   - **The coupled CPU step: the tool read it slower, the code is not.**
     Twice, to 1%, the tool read 1.14x-1.17x slower at 2048² RK4 and at
     4096² (both methods), under 15-23% scatter. Per function only scipy's
     transform moves, between two speeds a process keeps: twelve fresh
     processes a tree at 2048² RK4 (`mac/cnlse_cpu_modes.txt`) give
     34.2-35.2 or 44.3-44.9 ms a step for its eight transforms on both
     trees (9 fast of 12 now; 7 before, and two more at 39.9 and 42.8),
     and medians of 30.2 against 30.4 ms for everything else. These are
     the two speeds of `fft2` the optimization log has under "The tuner",
     older than the rework; the cause is still not established (alone, the
     transform takes 3.95 ms on any array of that shape:
     `mac/fft_modes.txt`). Fresh processes at 4096² split step: 59.6-60.1
     before, 55.1-55.7 now. Not settled: whether `main` is in the slow
     state more often inside the tool's long process (never fast in the 8
     processes of its two runs; its child alone at 2048², 1 fast of 4 now
     and 2 of 4 before, `mac/cnlse_cpu_children.txt`). 4096² RK4 was not
     counted per process. The native CPU branch replaces numba and scipy's
     transform both: run the comparison again on it before reading more
     into this. Logged under "How to measure".
   On the box, `~/Documents/nlse_vs_pre` is a clone of `main` at `5611c17`
   with its library built, and `~/Documents/nlse_native_cpu_fft/` holds
   `tree_merged` and `build_merged`: scratch, the owner's to delete.

**Start here: the native core (fourth session of 2026-11-28).** The owner:
"make sure the native rewrite is first unless we have urgent items before.
Make sure to parallelize as much as possible." Nothing urgent stood before
it (the CI run on the release commit was the only pending item: see its
result under item 4 below).

Five packages are designed in parallel, one architect each, plain agents (no
workflow). What they share is
`NLSE_tangui_fix_specs/native_core/CONTRACT.md`: the owner's decisions, mine
for this round, who owns which files, the working rules. Each delivers
`spec.md`, `patches/` and `results/` in
`NLSE_tangui_fix_specs/native_core/<package>/`.

| Package | What | Branch when it lands |
|---|---|---|
| `foundation` | scikit-build-core and CMake replace hatchling; `native/`, `NLSE/_native.py` (ctypes loader), a stub `libnlse_cpu`; CI without Windows; the packaging test | `build/native-skeleton` |
| `cpu_kernels` | the numba kernels of `NLSE/kernels/cpu.py` in C++, the core's thread pool; numba deleted at parity | `feat/native-cpu-kernels` |
| `cpu_fft` | the CPU transforms in the core (FFTW 3.3.11 from source is the front-runner) | `feat/native-cpu-fft` |
| `metal` | the Apple GPU backend: three candidates measured quiet (all-Metal with VkFFT; MLX hosting a custom Metal kernel, the smaller option; MPSGraph's FFT), then stage 1 of the winner | `feat/metal-backend` |
| `cuda` | host against device time per step on the box: whether CUDA needs any native work | none unless the figures ask |

**State when this was last written.**

- `foundation` is merged (`build/native-skeleton`: three commits, then the
  changelog and this file). Spec review found the first series "fix first",
  one round fixed it, a fresh reviewer found nothing above MINOR. Gates at
  its tip: 3079 passed on the Mac, 2538 on the box. Pushed as `fe2340f`;
  the push hook's suite passed on the merge, and its CI run (46157641327),
  the first to build the library on GitHub runners, passed every job (Linux
  and macOS, Python 3.10 to 3.13, docs with the whole gallery).
- `metal`: **stage 1 merged opt-in, stage 2a merged as the default path**
  (below). Stage 1 (`69883dd`, branch `feat/metal-backend`, ten commits):
  the all-Metal step on VkFFT ran behind `NLSE_METAL_STEP=1` (2D,
  unbatched, complex64, lossless, Lie or merged Strang, no potential or a
  real one; the rest steps on MLX). After a blocked spec the architect built
  it itself; a fresh code review said "fix first" and one round fixed its
  eight findings: a native failure warns once and MLX steps the segment;
  VkFFT's six double releases on the Bluestein and Rader path are patched
  out (grids with a prime factor above 13 now match numpy to 4e-7); no
  exception crosses the C ABI; a lock per context; VkFFT downloaded once per
  machine (`~/Library/Caches/NLSE/vkfft`, cached in CI); a failed tuning is
  not cached; a subclass overriding any of `NATIVE_BYPASSED`
  (`NLSE/solvers/nlse.py`) stays on the existing path; tests for the build,
  the failure paths, a remainder step, a backward run, a second segment and
  a 50 rad phase. I read the round's whole diff. Gates at its tip on the
  Mac: lint, format, ty, 3154 passed with the variable unset. Figures, whole
  `out_field` calls of 100 steps, on against off: 1.54-1.72x at 1024²,
  2.12-2.33x at 2048², 1.29-1.49x at 4096² (another process was running
  when they started).
  **With the variable set, six tests fail**, as the spec says they must
  while MLX's graph is still there: the four
  `TestMLXLosslessStep::test_the_lossless_graph_answers_exactly_as_the_general_one`
  and `test_the_loop_body_becomes_a_lie_step[MLX]` read MLX internals the
  native segment replaces, and `test_a_real_potential_is_unaffected[MLX]`
  compares two FFT paths 6e-6 of the peak apart. Settle them when the native
  step becomes the only one for these runs.
  On CI: **GitHub's macOS runners do have a Metal device** (I had written
  the opposite), so `test_metal_step.py` runs there; CI installs no `mlx`
  extra, so the segment tests skip. The merge went red twice on the four
  macOS jobs. Run 46167328785: `test_metal_segment.py` imported
  `mlx_backend` under a skip mark, which does not stop a module's imports;
  it now skips at module level (`5f626c5`). Run 46169200279, hidden by the
  first: the sine and cosine at 50 rad are 6.3e-6 off on the runner's
  device against 1.7e-7 on the M3 Max, and the test allowed 2e-6, a figure
  measured on the Mac only; Metal specifies the fast sin and cos on
  [-pi, pi] alone, so the test now holds them to that range's bound
  (`NL_TOL`, `cbec968`; run 46170668464 green on all eight jobs). **Any
  Metal tolerance set from the M3 Max alone can fail there.** Not done: reducing the argument in the kernel, which would make
  the bound hold on any device (a cost per pixel to measure first).
  Reproduce a run without MLX by putting `None` at `sys.modules["mlx"]` and
  `["mlx.core"]` before `pytest.main`.
  Left as MINOR: Ctrl-C in the middle of a native run; the context
  `lru_cache` thrashing with three grids in turn; a nested `spy` in a test;
  `metal_tuning` calling `cpu_tuning`'s private lock helpers;
  `MAX_IN_FLIGHT = 64` not measured per machine; `run_segment`'s length.
  Open for the owner: under "only keep the fastest implementations", whether
  the variable goes and the native step becomes the only path for the runs
  it serves (asked, not answered); the backend's name once MLX goes; the
  `mlx` extra; `mx.array` input afterwards. MLX is deleted only when every
  form it runs today has a native kernel.
  **Stage S2a is merged** (2026-11-28, branch `feat/metal-step-forms`: the
  architect's nine commits on `cbec968`, a fix of mine, this file).
  `NLSE_METAL_STEP` is deleted (my decision from the owner's rule, open to
  a veto): the native step runs every unbatched 2D complex64 split step with
  scalar parameters and no callback (Lie, Strang, Yoshida; loss; no
  potential, a real or a complex one; a separable or full-grid propagator).
  As built: one nonlinear kernel with the potential as a Metal function
  constant, up to two nonlinear lengths per pass, ABI 2 with one run-program
  struct, `Segment.linear` (a tuple of `LinearStep`) in place of `factors`
  and `unnorm_ifft`, the tuner also measuring the queue depth (cache version
  "2"), the contexts kept within 1/8 of the device's recommended working
  set, a run cut into calls of about 0.1 s so that Ctrl-C is answered.
  Native against MLX, ms per step (M3 Max, 100-step `out_field` calls,
  median of 5, interleaved, load 6.2-6.4, `metal_s2/results/forms_after_*.txt`):
  Lie 0.195/0.345 at 1024², 0.851/1.848 at 2048², 6.23/8.00 at 4096²; Strang
  with a complex potential 0.226/0.553, 1.127/2.988, 7.23/13.34; Yoshida
  0.446/0.988, 2.195/5.455, 18.53/26.14. Every form's native median is under
  MLX's minimum at the three grids. Gates on the branch (Mac): lint, format,
  ty, 3224 passed, 217 skipped; with MLX hidden (`metal_s2/proto/no_mlx.py`, outside the
  repo) 2575 passed, 168 skipped; merged as `ef42229`, CI run 46179635560
  green on all eight jobs, GitHub's Metal device included. A fresh code review found no wrong result. Fixed from
  it (`9059c0d`): the library is asked for only once a run is eligible, so a
  missing one no longer warns on a batch or a 3D run; a bypassed step method
  set on an instance keeps the run on MLX. Not fixed: `tuned_step` holds one
  lock while it tunes (kept: a few seconds once per grid and device, and a
  measurement should not share the device with this process's other runs);
  tolerances in `test_metal_segment.py` carry no source (the file needs MLX,
  so CI does not run it); no end-to-end Ctrl-C test and none of an eviction
  during another thread's run.
  **Fixed since** (branch `fix/metal-error-string-max-applications`, two
  commits of the architect's, merged; Mac gates lint, format, ty, 3224 passed, 217 skipped; a fresh review:
  merge, no CRITICAL or MAJOR): `nlse_metal_potential` builds its error
  string inside a try, and `MAX_APPLICATIONS` is defined once, in
  `step.cpp`, and reaches the shader as a compile macro
  (`MTLCompileOptions.preprocessorMacros`). Left from that review: the
  encoder still names `dz[0]` and `dz[1]` (`encode_nonlinear`), so raising
  the constant would drop the third length silently, and nothing asserts
  `sizeof(NlParams)`; one `static_assert` each would close them.
  **Performance, closed:** the simplest form (Lie, no loss, no potential)
  is not slower than stage 1's build. The 0-2% first measured
  (`results/form1_vs_s1*.txt`, superseded) came from the comparison: stage 1
  writes tuning cache version 1 and stage 2a version 2 to the same
  `metal_tuning.json`, so alternating the builds re-tuned each every round.
  With one `NLSE_CACHE_DIR` per build, median ms per step over 9 alternating
  rounds, stage 1 / stage 2a: 0.1781 / 0.1782 (1024²), 0.7655 / 0.7650
  (2048²), 5.6087 / 5.6327 (4096², inside the 5.51-5.87 spread);
  `metal_s2/results/perf/`. The loss or the count as function constants, or
  both (12 pipelines for 3), are no faster, and 1.7% slower at 1024²: none
  kept. **Any A/B of two builds needs one cache directory per build.**
  **S2b: spec revised after one review round, in implementation** (worktree
  `land/metal_s2`, branch `feat/metal-batches`, on T1). Spec
  `metal_s2/spec_s2b.md` (204 lines) and one brief per task
  (`spec_s2b_t2a.md`, `_t2b.md`, `_t4.md`, `_t5.md`); baseline in
  `metal_s2/results/s2b/`, script `proto/s2b_baseline.py`, `S2B_NATIVE=1`
  for the native arm. The briefs name `metal_s2/tree/` (a clone at
  `ab34c00`, the same Metal code as `main`) and count from 3224: the work
  goes in the worktree instead, and every count is 3 higher (T1's test
  ids): T2a 3232, T2b 3238, T4 3246, T5 3247 passed, 217 skipped.
  **Done:** T1 (merged), T2a batched contexts and ABI 3 (`b3090f9`, 3232
  passed; I reworded three comments of the implementer's diff), T2b,
  per-member alpha, g and inv_isat in a members buffer, a potential per
  member, ABI 4 (`ac6c433`, 3238 passed before my three wording edits, the
  five Metal and MLX test files 178 passed after), the smoke of
  `proto/s2b_baseline.py 256`, and M1: the batch-1 setting is inside the best
  batched setting's min-max at 1024² (batch 1 and 8) and 4096² (batch 1 and
  2), so the tuning stays per grid (`results/s2b/m1_*.txt`; the Mac was
  loaded, load average 3 to 7). **With the implementer (2026-11-29):** T4
  (batches and array parameters natively; its per-member check is native
  error <= 2 x MLX's, the ratio not to be loosened; 3246 passed expected).
  **Then:** M2, T5 (the remainder in the segment), M3, a reviewer on
  `d9beff2..`, gates (rebuild `gates_venv` first: ABI 4), merge. A form flips only if the whole call
  and the per-step slope both beat MLX at the three grids; "faster" is
  S2b's median under S2a's minimum (the architect's definition). An
  implementer brief needs a `Files:` section with current line ranges (a
  hook refuses it otherwise) and the sentence that the brief's backticked
  text is the new text, not a quote of the file: the T2a implementer stopped
  on that. Not fixed, for the range's review: `_fill` in `mlx_backend.py`
  takes `segment` and `params` whole where it reads two fields of each.
  Measured against MLX at 1024² / 2048² / 4096², ms per member-step: batches
  (scalar or per-member n2, alpha, Isat, V; one or two batch axes) and a
  one-value `(1,1,1)` n2 are expected to flip (native 0.13 / 0.60 / 5.3,
  MLX's best 0.28-0.61 / 1.23-2.43 / 5.82-8.63), as is the remainder step
  folded into the segment (clear at 2048² and 4096², marginal at 1024²).
  Callbacks, adaptive steps, direct `split_step` and the Backend API do not
  flip (the copies in and out cost more than MLX's step) and stay on MLX
  until zero-copy buffers (S4). My rule for T5: it lands if faster at 2048²
  and 4096² and inside the other build's min-max at 1024², else reverted.
  **T1 on CUPY (box, `~/Documents/nlse_native_metal_t1/`, patch in the
  session's scratchpad `t1_box/t1.patch`):** the suite with the patch passes
  with the callbacks on and off (`NLSE_FUSE_PROPAGATOR` 1 and 0: 2978
  passed, 83 skipped each; the 20 errors are `tests/test_packaging.py`, the
  box env has no scikit-build-core). Base against T1 on the box (batch of
  4 over n2, complex64, 50 steps, 3 alternating rounds, ms per member-step,
  the upload and download included): Lie unchanged and bit-equal (CUPY
  3.73 / 48.4 at 1024² / 2048², CL 2.17 / 28.8, CPU 18.2 at 1024²); Strang
  CUPY 5.64 -> 3.80 and 78.8 -> 48.8, CL 2.33 -> 2.18 and 31.2 -> 28.8, CPU
  20.3 -> 18.2, its output 5e-6 to 3e-5 from the base's (round-off: merged
  against unmerged is 4e-6 in complex64 and 8e-15 in complex128, CPU 512²,
  `scratchpad/t1_c128.py`).
  **T1** (`perf/array-n2-fast-loop`): the one line in
  `_run_propagation`, `test_a_batch_over_n2_merges_its_half_steps` (fails
  without it; merged against unmerged 1e-6 to 2e-6 on CPU, CL, MLX), the
  changelog line. Every later count of the spec moves by the 3 new ids.
  **Merged to `main`** after the Mac gates (3227 passed, 217 skipped) and a
  review with nothing CRITICAL or MAJOR (merged against unmerged checked by
  the reviewer on CPU, CL, MLX at 64²: partial steps, backward, z > L, both
  widths, 1D, 3D, GPE; Lie, Yoshida and RK4 bit-equal). MINOR, not fixed:
  `N2_BATCH` has no source and `N2_BATCH_STEPS` no unit in
  `test_strang_merge.py`; the new test's weight is its `seen` count, its
  1e-3 tolerance being loose against the 1e-6 measured; a batch over n2 with
  `verbose=True` now moves the progress bar only at the end, as a scalar run
  always did (the fast loop never updates it). The first Mac suite run
  failed 9 Metal tests because `gates_venv` held an ABI-1 `libnlse_metal`:
  **`uv run --no-sync` never rebuilds it; after a change under `native/`
  run `uv sync --locked --extra opencl --extra mlx --reinstall-package
  NLSE` with `UV_PROJECT_ENVIRONMENT` on that venv first.**
  Batch 1 against batch 4 on the box (T1 tree, Lie, ms per member-step at
  50 / 150 steps, upload and download included): the same per member (CUPY
  3.73 / 2.99 at 1024² and 48.5 / 44.1 at 2048² for both; CL 2.21 / 1.46
  and 2.17 / 1.43 at 1024², 30.3 / 25.9 and 28.7 / 24.4 at 2048²; CPU 20.8
  / 19.9 and 18.2 / 17.4 at 1024²). **Those are per asked step, not per
  step run:** the solver caps `delta_z` at the dispersion bound
  (`_capped_delta_z`, `NLSE/solvers/step_size.py`), and with the probe's
  window and step 5 asked steps run 9 at 1024² and 36 at 2048² (counted with
  a callback on the Mac CPU). Per step run, unbatched, batch 1 and batch 4
  cost the same per member: CL 0.59 ms at 1024² and 3.3 ms at 2048² (the
  OpenCL spec's 0.602 and 3.348), CUPY about 0.38 and 1.56 ms
  (`metal_s2/proto/probe_slope.py`; the box was loaded, 4.2 to 8.0, so its
  CPU figures are rough). **A probe must count the steps it ran.**
  **Open, for the CUDA stage:** on CUPY an array n2 costs 3.8x a scalar one
  per member-step at both grids (2.63 against 0.69 and 42.2 against 11.3 ms
  per asked step); CL shows no gap. A specialized kernel is the candidate.
  Seen on the way, not fixed: MLX takes a `(3, 1, 1)` n2 with an unbatched
  `(64, 64)` field and returns a batch; CPU and CL raise "a parameter of
  shape (3, 1, 1) does not broadcast against a field of shape (64, 64)".
  Later stages, not started: 1D, 3D, RK4, non-local, coupled (S3); callbacks
  and the Backend API on shared buffers, MLX deleted (S4).
- `opencl`: **the revised spec is in; its two commits are on
  `perf/cl-typed-kernels` (`c3d569f`, `e2d8266` on `db1dfef`, worktree
  `land/opencl`, local only), under gates** (2026-11-29: the Mac suite, and
  on the box the suite and `trees_ab.py` against `main` at three grids,
  `~/Documents/nlse_native_opencl/results_land/`, script
  `scripts/box_land.sh`). Then: a reviewer without context, push the branch
  (CI's pocl is the test of the typing on a third driver), merge, the
  optimization-log entry (mine, spec §4 commit 3). The architect's revised
  figures, typing against `main`: the Mac 4.1-8.0x faster at 1024²,
  1.15-2.07x at 2048², 1.02-1.20x at 4096²; the box within spread. The Mac
  1024² Strang CNLSE form without `omega` is 1.4% slower on commit 2 than on
  commit 1 and about 4x faster than `main`: both land together (my
  decision). Still mine: no native OpenCL loop (at most 1.2% on the box and
  5% on the Mac at 1024², nothing from 2048²), an owner item.
  The first round, for the record (2026-11-28,
  `NLSE_tangui_fix_specs/native_core/opencl/`:
  `spec.md`, `results/typed_kernels.diff`, `results/rabi_fusion.diff`, both
  applying to `cbaf871`). The architect's decision: nothing to port. The
  host time of a CL step is pyopencl's untyped scalar arguments (130-150 µs
  a launch on Apple, 10-14 µs on NVIDIA, about 1.3 µs once typed with
  `Kernel.set_scalar_arg_dtypes`, Mac figure). Lie NLSE complex64, ms per
  step, today / typed / a C loop issuing the same launches: Mac 1024² 0.614
  / 0.173 / 0.164, Mac 2048² 1.012 / 1.024 / 1.000, box 1024² 0.602 / 0.602
  / 0.595, box 2048² 3.348 / 3.347 / 3.340. Plan: commit 1 types every
  kernel's scalar arguments; commit 2 fuses the Rabi rotation into
  `coupled_nl_prop_c` and deletes `rabi_coupling_interleaved` (with `omega`
  0.80-0.93 of today on the box, 0.83-0.91 on the Mac); an optimization-log
  entry (mine). The RK4 rhs kernels stay (batched and non-local RK4 use
  them). VkFFT `tune_config` is worth a tuner spec of its own (box
  `coalescedMemory=128` 1.70x at 4096², 1.2x at 2048², slower at 1024² and
  complex128; Mac 1.09-1.33x).
  **The spec review's findings, all confirmed by me:** (1) the C loop is
  1-3% faster at 2048² in every round, not "within spread"; typed is not
  measured at 4096²; the table is a step-loop harness, not `out_field`; only
  the Lie form has a C loop. (2) Types read with `clGetKernelArgInfo` fail
  on a conforming driver once pyopencl serves the program from its binary
  cache (everything but POCL and NVIDIA): the types must be parsed from the
  expanded source in `templating.py`, checked against `kernel.num_args`.
  (3) The timing acceptance compares a tree with itself. (4) The new test
  cannot catch a wrong type. **My decisions:** the two commits land in one
  merge whatever a native loop would add; no native CL loop is specified
  now, the honest figures go to the owner and to the end-of-project
  profile; every form is judged against `main`, so the Mac 1024² Strang
  CNLSE form without `omega` (1.014 against commit 1) needs its ratio
  against `main` before landing. Then: the revised spec and diffs, an
  implementer per commit, a reviewer, gates on both machines, merge.
- `cuda`: **nothing to port.** On the box (RTX 3050, CuPy 14.2.0,
  complex64) the graph path issues a step in 1.8-2.7 µs of host time against
  19 µs or more on the device (host/device at most 0.11 at 256², 0.005 from
  1024²), and a C loop replaying the same graph runs at 0.999-1.003x today's
  wall time (`NLSE_tangui_fix_specs/native_core/cuda/spec.md`, `results/`).
  Its one patch is merged (`perf/strang-merge-dtype`: the Strang-merge check
  reads the potential's dtype instead of copying it back, 14.3 ms per call
  at 4096²). What it found in Python, open, none of it native work:
  the potential's grids are rebuilt and uploaded on every `out_field` call
  (+86 ms at 4096²: cache by identity, which misses a `V` edited in place,
  or compute them on the device); `CNLSE` reduces its energy rates in numpy
  on the host (147 ms at 4096²); fusion loses at 256² (23.4 against 19.2 µs)
  and wins from 1024², the 512² crossover unmeasured, so a threshold would
  be the tuner's; non-local runs skip the graph and are 2.2x slower at 256²,
  and neither the code nor the log says why. Not measured there: complex128,
  Yoshida, batches, 1D and 3D.
- `cpu_fft`: **v4 and v5 applied in `land/cpu_fft` (tip `e02e8ee`, local
  only); v5 reviewed "fix first", back with the architect for one round
  (patches expected in `cpu_fft/patches/v6/`); they land once the
  `cpu_kernels` fix round is in.**
  **The v5 review (2026-11-29), MAJOR:** (1) confirmed by grep: v5 reads
  numba's thread count in the plan path (`CPUPlan._planned` ->
  `fft_threads()` -> `available_threads()` -> `numba.get_num_threads()`),
  against the owner's rule, and the cache key carries it; (2) confirmed by a
  run: a grid FFTW counts as misaligned keeps an ESTIMATE plan for good
  (`unaligned_plan` in `native/cpu/fft.cpp`; 2048² complex64 fft + ifft on
  the M3 Max: 5.0 ms aligned, 42.0 ms 8 B off, 5.2 ms 16 B off); on the box
  numpy 2.5.5 puts arrays at address % 64 = 16, so whether FFTW's AVX2
  alignment makes every user array misaligned there is asked of the
  architect, not known; (3) not checked by me: the unaligned-batch test
  cannot fail without its fix. Sent with them: the test
  `test_a_large_planning_is_announced` fails under `NLSE_QUIET=1` (suite at
  the tip: 1 failed, 3311 passed, 219 skipped with the variable; the file
  passes without), the unsourced "1.19-1.23x" in the `FFT_THREAD_SHARES`
  comment, the tuned count unused by the process that tunes. MINOR, listed
  to the architect as optional: `_fft_plans` duplicating `build_fft`,
  `unblocked[1][1][0].threads`, a duplicated test in `row_wisdom`,
  `unaligned_plan` dropping the allocation status, bare numbers in three
  tests, forced tuning re-measuring where the lock is busy,
  `keep_row_wisdom` without a lock, two thread caps re-tuning in turn. The
  reviewer's 800-transform fuzz against `scipy.fft` matched.
  FFTW 3.3.11 in `libnlse_cpu`; it lands after `cpu_kernels` on
  `feat/native-cpu-kernels` (FFTW's threads run on that package's pool).
  **v5 (2026-11-28, architect's report, not re-measured by me):**
  `cpu_fft/patches/v5/`, 9 patches on the architect's v4 tip `679c2ce`
  (my worktree's `29500e4`, same content), tip `1da8238`, ABI 4; results in
  `cpu_fft/results/v5`, `results/box/v5`. The tuner keeps a thread count
  per grid and width, timed on the unblocked step (paired median of 7
  rounds, count: gain over the pool's own count). Ryzen c64 6: 1.119x
  (1024²), 8 = pool (2048², 4096²); Ryzen c128 6: 1.042x, 6: 1.059x, 8 =
  pool; M3 c64 12: 1.321x, 12: 1.185x, 12: 1.023x; M3 c128 12: 1.078x, 16 =
  pool at 2048² (a near tie with 12, kept once each over two tunings) and
  4096². Gate, native / `dfff965` interleaved, all 12 configurations under
  1.02: M3 0.749 to 0.890, Ryzen 0.815 to 0.863. First run on an empty
  cache, v4 -> v5, s at 1024² / 2048² / 4096²: M3 c64 1.7 -> 3.0, 6.0 ->
  9.8, 21.7 -> 34.3; M3 c128 2.6 -> 4.0, 8.0 -> 11.4, 26.3 -> 36.9; Ryzen
  c64 5.0 -> 7.6, 14.2 -> 24.8, 54.4 -> 120.0; Ryzen c128 6.2 -> 8.1, 19.8
  -> 29.1, 79.6 -> 107.5 (not interleaved). **For the owner:** two minutes
  once per grid on the Ryzen at 4096²; the architect proposes, and did not
  implement, skipping the extra counts where the blocked step beats the
  pool's unblocked step by 1.3x (about 66 s saved there). I have not taken
  it: it is one more threshold. The four review findings and the small
  ones below are fixed with a test each (forced tuning keeps the row
  winner; the row file takes no lock and each 2D file its own; no
  exception crosses the C boundary, Linux-only test; no MEASURE on the
  execution path: the first call of a process went from 1.5-2.1 s to 3.4-6.9
  ms on the M3 and 4.2 s to 13-25 ms on the Ryzen, a cold plan from 2.0 to
  3.9 s and 4.05 to 8.5 s; `axes=()`; one `counted` helper; a truncated
  wisdom test). Left: the unbounded `_row_transform` cache, no layout check
  in `NativeTransform.__call__`, no download timeout in `fftw.cmake`, the
  `ci.yml` cache block written three times, `LOCK_STALE_AFTER` at 300 s is
  now 2.5 times the longest tuning (720 s would restore 6), the cache key
  still reads numba's `available_threads` (the tuner stage removes it).
  Architect's suites: Mac 3395 passed, 221 skipped; box 2758 passed, 125
  skipped (exit code hidden by a `tail`). The box's old `tree_v4` was an
  ABI-2 tree; the baselines come from a rebuilt `tree_v4tip`.
  **State (2026-11-28):** `cpu_fft/patches/v4/` (three commits on `dfff965`)
  is applied for review on branch `feat/native-cpu-fft`, worktree
  `NLSE_tangui_fix_specs/native_core/land/cpu_fft` (`291273b`, `6bc9303`,
  `29500e4`; local only, not pushed; my Mac gates there: lint, format, ty,
  3296 passed, 218 skipped). Steady step,
  FFTW / kernels tip, paired medians at 1024², 2048², 4096²: Ryzen c64
  0.852, 0.845, 0.849; c128 0.852, 0.865, 0.884; M3 Max c64 0.971, 0.859,
  0.887; c128 0.965, 0.798, 0.884 (`cpu_fft/results/v4/`,
  `results/box/v4/`). Row plans are the fastest of 5 staged single-row
  plans, kept in a row wisdom file; the buffered/unbuffered pair is
  deleted; ABI 4; FFTW builds once per key (118.5 s, then 0.73 s) into
  `~/Library/Caches/NLSE/fftw`, outside `NLSE_CACHE_DIR`. Architect's
  suites: Mac 3379 passed, 220 skipped; box 2729 passed, with 12
  `test_packaging` errors that pass (29/29) once `VIRTUAL_ENV` is set.
  **Decided by me: the 2D plan's thread count is a tuner value** (option
  A), not a fixed rule: 12 wins on the Mac at 1024² and at 2048² c128, 6 on
  the Ryzen at 1024², 8 above. v5 (`cpu_fft/patches/v5/`, on v4, v4's
  commits not rewritten) has the tuner time the candidate counts on the
  step, under the cap, and store the winner in the grid's entry; it
  reports the first-run tuning time per grid before and after, and
  proposes a cut if a 4096² first run on the Ryzen passes two minutes.
  **For the owner:** the first run on a new grid now plans with
  `FFTW_MEASURE`, up to about 35 s per thread count at 4096² on the Ryzen,
  cached afterwards; scipy planned in well under a second.
  **Review of v4** (a fresh reviewer, code only): no wrong numerics against
  `scipy.fft` over dtypes, axes, odd and prime sizes, misaligned, strided
  and read-only views; no build break. Sent to the architect in one round,
  to fix in v5 with a test each: (1) `NLSE_FORCE_TUNING=1` makes
  `cpu_wisdom._read` return None for the whole process, so the settled step
  measures a sixth, unranked row plan over the tuner's winner, and `planned`
  replaces the 2D file with one direction's wisdom; (2) one lock for every
  wisdom file, held through a whole MEASURE: `keep_row_wisdom` returns
  without writing when it is busy while the tuner stores the entry, so two
  runs started together on a cold cache can lose the row winner for good;
  (3) `native/cpu/fft.cpp` has no `try`/`catch` and allocates in its exports
  (`CONTRACT.md`: no exception crosses the boundary); (4) `unaligned_plan`
  runs MEASURE on the execution path, kept nowhere, for data off 16 bytes
  (FFTW 3.3.11's `ALGN`): narrow, it takes complex64 at an 8-byte offset (a
  view, or a batch of odd-sized grids), which I rated under the reviewer's
  MAJOR. Small ones sent too: `axes=()` raises where scipy returned the
  array, two nested `def counted` in `test_cpu_backend_fft.py`, the header's
  "an execution waits for no other", the unbounded `_row_transform` cache,
  `NativeTransform.__call__` checking no layout, no download timeout in
  `fftw.cmake`, the FFTW cache block written three times in `ci.yml`. Not
  checked by the reviewer: a read-only cache directory, a truncated wisdom
  file (a test asked for), a cold offline build, Linux and x86.
  **Next:** v4 + v5 land on `feat/native-cpu-kernels`
  after its stage 2-3 (final rebase, ABI stays 4), with my Mac and box
  gates and the `CLAUDE.md` CPU-transform bullet. Not done by the
  architect: Ryzen c128 thread runs at 2048² and 4096² (asked in v5), Mac
  batch RSS beyond 3 repetitions. History of the three earlier rounds:
  Done in the first round (Mac suite 3201 passed before its last edits; box
  suite not run): wisdom on disk (a second process plans in 0.03-0.6 s; the
  first-ever call still plans 1-12 s, 26 s with tuning at 4096²), the
  `scipy.fft` fallback for `clongdouble`, the fork order, ABI refusal,
  `FFTW-COPYING` in the wheel, `NLSE_FFTW_URL` through scikit-build-core, an
  `actions/cache` step in CI (FFTW cold build 97.7 s Mac, 211 s box; warm
  `uv sync` 1.9 s and 4.1 s against 0.88 s and 1.57 s on `main`).
  **Why it stopped:** slower than `cpu_kernels` on some grids. Steady step,
  ms, `main` / kernels / FFTW at the tuner's choice: 2048² c128 Mac 9.95 /
  10.10 / 10.67, box 45.3 / 45.3 / 49.8; 4096² c64 Mac 21.9 / 20.7 / 23.1;
  2048² c64 box 27.3 / 27.2 / 28.2; 1024² c64 unblocked box 8.8 / 7.3 / 8.9
  (Mac 1.73 / 1.37 / 1.33; 2048² c64 Mac 5.43 / 5.30 / 4.81). Cause, from
  `cpu_fft/results/v3/ab/mac_pass1.txt`: in the blocked step's threaded
  first pass FFTW's forward row plan takes twice scipy's rows (3.01 against
  1.45 ms at 2048² c128, 12 threads, 32 rows; 6.65 against 3.14 at 4096²
  c64), while at one thread it beats them (8.75 against 10.76) and its own
  inverse is fast; only the two configurations with 32 KiB rows in blocks
  of 32 are hit. `FFTW_MEASURE` cures the first, not the second.
  **Decided by me** (owner's one-implementation rule): the architect's
  recommendation, rows back on `scipy.fft`, is refused (two transform
  libraries, and a dead end once the blocked step is native), and so is a
  tuner that times row plans (its figures stay at 6.3-6.5 ms). The round
  measures a one-row plan looped by the library, in place and through a
  per-thread scratch, both machines; the buffered/unbuffered choice is
  deleted if one wins. It also measures the 2D plan's thread count (half the
  pool on the box at 1024², 12 against 16 on the Mac): if lower wins, the
  count is a tuner value under the cap. Acceptance: threaded forward rows at
  most 1.03x scipy's; steady step at most 1.02x `cpu_kernels` at 1024²,
  2048², 4096², both dtypes, both machines, interleaved in one process (its
  Mac logs ran at load 3.6-4.3). If no variant reaches scipy's rows it stops
  and reports; no scipy rows.
  **It stopped** (2026-11-28): on the Mac the scratch variant is within
  1.03x of scipy's rows at all four grids, and on the box 2048² c64 and both
  4096² pass or win (4096² c128: 19.8 against 25.5 ms); box 2048² c128 at 4
  threads does not: best is copy into scratch, in place, copy back, 6.44 and
  6.71 ms against scipy's 6.2 (1.03x forward, 1.07x inverse). There the pass
  is bound by memory traffic (FFTW wins at one thread, 17.07 against 19.17
  ms) and a `FFTW_MEASURE` plan reads 6.80 ms in one run and 7.92 in the
  next. Files: `cpu_fft/results/box/v3/rows/`, `cpu_fft/variant_rows/`,
  `cpu_fft/scripts/pass1_rows.py`.
  **Decided by me**: not accepted, not back to scipy. Every variant was
  timed at 16 rows per block, the tuner's choice for scipy's rows and the
  whole L2 of a Zen 2 core, so the round compares best block against best
  block (4 to 32 rows) and says what the tree's tuner picks; it measures
  the spread of 5 fresh plans under `FFTW_MEASURE` and `FFTW_PATIENT` and
  keeps the stable flag (or the fastest of k plans), row plans going through
  the wisdom file. **I dropped the 1.03x bound per pass: the steady step
  decides**, at most 1.02x the kernels tip (`dfff965`) at each of the 12
  configurations; one still over it goes to the owner. Then what it left:
  the thread-count runs, the buffered/unbuffered deletion, the rebase (ABI
  4, after the kernels' stage 2-3 takes 3), box 4096² and the suites with no
  preload, batch RSS, the FFTW build key, the text of `CLAUDE.md`'s CPU
  transform bullet. It delivers `cpu_fft/patches/v4/`.
- `cpu_kernels`: **stage 1 and its fix round are on the branch; stages 2
  and 3 are applied locally (`746d6f0`, not pushed) and in their review fix
  round with the architect.** The fused nonlinear step (with and
  without a potential) and the propagator product run in `libnlse_cpu` on
  the library's own pool, with scalar, NEON, SSE4.1 and AVX2+FMA builds
  chosen at run time. Branch **`feat/native-cpu-kernels`** (worktree
  `NLSE_tangui_fix_specs/native_core/land/cpu_kernels`, its own `.venv`):
  `f15f693`, `8eff50f`, my ABI bump to 2 (`311bd27`), the round's seven
  commits (`9981ca3` to `db50a90`), then `main` merged in (`dfff965`, the
  Metal step; both sides kept in `NLSE/utils.py` and `docs/backends.md`;
  Mac gates 3208 passed, 218 skipped; **pushed**; CI run 46170306241 green,
  which on a branch is lint, types, docs and Linux on Python 3.13 only, so
  macOS and the other Pythons first run when it reaches `main`; the box has
  not run this tip; `main`'s `cbec968` is not merged in yet).
  Stage 1 against numba, same process: nonlinear kernels 1.00-1.35x on the
  box and 1.13-4.17x on the Mac, the propagator 1.03-1.06x and 1.02-1.67x at
  1024² to 4096², a whole step 0.99-1.02x and 0.98-1.13x. gcc against clang
  on the box, same source, interleaved: equal within 5%, so gcc stays on
  Linux.
  **The fix round** (a fresh review had said "fix first"; no wrong result):
  the Linux pool sleeps on a futex, so the library needs no libstdc++ symbol
  above GLIBCXX_3.4.22 (gcc 16 had emitted `std::atomic::wait` as 3.4.35,
  which a conda Python could not load) and a test pins the manylinux_2_28
  ceiling; the pool's state is in static storage and no exception leaves it
  (a pool that cannot start returns a status); the grain is bounded and its
  status read; import survives a cache directory it cannot create; the pool
  takes `NLSE_CPU_THREADS` or `usable_cpus()` (now in `NLSE/utils.py`) and
  never reads numba; the loss bracket is two multiply-adds; the tests check
  each branch against the exact step in the physical variables. Gates at
  `db50a90`: Mac lint, format, ty, 3133 passed, 218 skipped; box **with no
  preload** 2593 passed, 119 skipped. I read the whole diff: nothing above
  MINOR. The architect's figures: the four blocked steps that were under
  `main` are at 1.12x and 1.00x (Mac c128 1024², 2048²) and 0.99x (box c64
  2048², c128 1024²), so two are still 1% under, for the blocked-step stage;
  41 interleaved rounds before and after the round show no shift.
  Left as MINOR: the `bad_alloc` branch of the pool's start has no test;
  `NLSE_CPU_THREADS` above a C int is truncated (asked of stages 2 and 3);
  no macOS deployment target in CMake; no test that the vector path, not the
  scalar tail, ran (asked too); long lines in `kernels_simd.h`.
  **Stages 2 and 3** (the remaining kernels, then `cpu.py` free of numba):
  the spec review said "fix first", and I decided the architect builds them
  itself, with the findings as requirements and no second spec round. Sent
  2026-11-28 on `dfff965`: an ABI bump commit (3); a native closed-form
  test, over every ISA and both dtypes, for each numba-IR row deleted; a
  measured grain for the streaming kernels; `_rabi_coupling`'s signature and
  `square_mod` on a real array kept; every broadcast form of `main` unchanged
  and no slower; each kernel at least as fast as its numba twin and CNLSE,
  DDGPE, RK4 and non-local steps no slower than `main`, both machines, both
  dtypes, 1024² to 4096²; the acceptance to name `test_opencl.py`,
  `tests/integration/test_nonlocality.py`, the CNLSE, DDGPE, Rabi,
  energy-rate and closed-form tests; the threading-layer guard,
  `tests/backends/test_openmp_coexistence.py`, the docs' threading-layer
  section and `benchmarks/roofline.py`'s numba read go with the last
  parallel numba kernel. It delivers `cpu_kernels/patches/stage23/` on
  `dfff965`. Then: apply on the branch, gates on both machines, a fresh code
  review, fixes. `cpu_fft` rebases after it and takes the next ABI number.
  For when the branch reaches `main`: the `NLSE_CPU_THREADS` row in
  `CLAUDE.md` and the changelog entries.
  **Delivered and applied (2026-11-28).** 13 commits (`7c3eebb` to
  `7df4300`, `cpu_kernels/patches/stage23/`, tree equal to the architect's)
  on `dfff965`, then `main` merged in: **`746d6f0`, local only** (conflicts
  in `NLSE/_native.py`, now `{"cpu": 3, "metal": 2}`, and the environment
  table of `docs/backends.md`). Every kernel of `kernels/cpu.py` runs in
  `libnlse_cpu` (one generic job per parallel kernel; a task size, the
  "grain", measured per machine for the five streaming kernels and cached in
  `cpu_kernels.json`); `cpu.py` no longer imports numba; the threading-layer
  guard and `test_openmp_coexistence.py` are gone. Gates at `746d6f0`: Mac
  lint, format, ty, 3357 passed, 217 skipped (extras installed); box 2674
  passed, 132 skipped, no failed gate. The architect's timings: each kernel
  at least as fast as numba at 2048² and 4096² on both machines (numba /
  native medians 1.00-2.02), whole steps mostly 1.00-1.27.
  **Not proven:** the box DDGPE complex128 4096² step (0.96 on a rerun whose
  numba rounds ran 16.1-24.5 s: the box swaps there); box nlse complex128
  2048² 0.96 and 1024² 0.98, code of stage 1 only, and **the box comparison
  against `dfff965` was not run** (the Mac one shows no change); box
  non-local complex64 1024² 0.89 with one slow round. No mutation check of
  the vector-body test; DDGPE 2048² takes about 13x its 1024² time in both
  arms, unexplained.
  **Code review: fix first, no blocker; sent back to the architect in one
  round** (patches expected in `cpu_kernels/patches/stage23_fix/` on
  `746d6f0`): (1) `_read_grains` catches `RecursionError` like the two other
  cache readers; (2) `NLSE_FORCE_TUNING=1` re-measures the grains, and the
  docs name `cpu_kernels.json`; (3) `_LOSS_PASSES` and `_LOSS_SOLVED_LIMIT`
  in `cpu.py` are read from the library as `_SPAN` is, not copied; (4) the
  grain candidates (1, 4, 16 spans) stop where the Mac's answer is: all five
  come out at 65536, the top one, in four fresh caches, so the range is
  extended until the best is interior or bounded by a stated reason; (5) the
  `nl_prop` family still cuts on the constant `SPAN`: measured on both
  machines, then a measured grain or the constant kept with its evidence.
  Checked by me and kept: the measurement at import (0.61 s cold against
  0.52 s warm on the Mac); no cap of the grain on small fields (at 256² one
  serial task is 2.5x faster than 16 for four kernels;
  `scratchpad/s23_review/grain_small.py` in the session's scratchpad, table
  in the message to the architect). MINOR, not fixed: `_read_only` copies a
  potential of another width per call (marked `shortcut:`); nothing guards
  that complex64 arithmetic stays single precision; SSE4.1 tolerances never
  ran. Then: `git am`, gates on both machines, a review of the fix range,
  push the branch (never `main`), give `cpu_fft` the new tip.
  **Still on numba after this stage:** `kernels/cpu_blocked.py`,
  `cpu_tuning.available_threads()` (`numba.get_num_threads()`, which starts
  numba's threading layer now that the guard is gone: checked in
  `numba/np/ufunc/parallel.py`) with its cache key and
  `test_cpu_blocked_step.py:545-555`, and `benchmarks/roofline.py`. All
  three go with the blocked step and its tuner, the next stage.
  My decisions on it are in `CONTRACT.md`, "Decisions on cpu_kernels stage
  1": a numba-IR test row goes with its kernel once a native test asserts
  the same property; a `(1, N)` or `(N, 1)` potential now broadcasts, a fix
  for the changelog.
  **The owner, 2026-11-28: "We want to drop numba with the CPU rewrite thus
  avoiding conflicts in the threading layer".** Stage 1 as delivered set
  the pool from `numba.get_num_threads()`; the fix round removed it. The
  pool takes `NLSE_CPU_THREADS` (my name, to veto) or the usable CPUs and
  never reads numba; nothing new may depend on numba. numba leaving `pyproject.toml` is
  the CPU rewrite's exit criterion: it still serves `kernels/cpu.py` (22
  decorated functions after stage 1; stages 2 and 3), `kernels/cpu_blocked.py`
  (3) and `backends/cpu_tuning.py`'s thread count (the blocked-step stage).
  The threading-layer guard, `tests/backends/test_openmp_coexistence.py` and
  the threading-layer section of `docs/backends.md` go with it.
  **The owner, same day: "Ok let's try minimising the different options, only
  keep the fastest implementations".** In `CONTRACT.md` ("One implementation,
  the fastest"): one implementation per operation, the slower twin deleted
  in the same commit, no switch, no fallback; two only where the tuner
  chooses per machine or one serves a case the other cannot. Mine, from it:
  **nothing slower than `main` is merged to `main`, so the CPU work stacks on
  `feat/native-cpu-kernels`** (stage 1, stages 2 and 3, `cpu_fft`, the
  blocked step and its tuner), reviewed, gated and pushed there, and merges
  once numba is out of `pyproject.toml` and no measured configuration is
  under `main`; `main` is merged into it after each other landing. Asked,
  not answered: whether the rule also removes `NLSE_CPU_BLOCKING`,
  `NLSE_FUSE_PROPAGATOR` and the scalar and SSE4.1 kernel builds
  (`NLSE_METAL_STEP` went with Metal stage 2a, my decision).

**The owner, while they ran: "Make sure that we keep full compatibility with
the existing API, notably in terms of broadcasting, even if it means writing
specialized kernels in the backend."** In `CONTRACT.md` as an owner decision
and sent to the three architects: every call that runs on 5.0.0 runs
unchanged (batched fields, array-valued parameters, potentials that
broadcast), a case the native path cannot serve gets its own kernel, and
each spec owes a table of the broadcast forms it replaces with what serves
each. My reading, to confirm: "existing" is what each backend runs today, so
the coupled solvers' refusal of batches on CL and MLX may stay.

**Two rules that came out of foundation's review** (both in `CONTRACT.md`):

- The editable install beats `PYTHONPATH` (scikit-build-core's finder is
  first on `sys.meta_path`). **The main tree's `.venv` is deliberately still
  the hatchling one**: the architects run their clones with its interpreter
  and `PYTHONPATH`, and a re-sync would make them measure `main` silently.
  Until they have delivered, run uv in this tree with
  `UV_PROJECT_ENVIRONMENT=~/Documents/LKB/NLSE_tangui_fix_specs/native_core/gates_venv`
  (git commit and push included: the hooks call uv). Then re-sync with `uv
  sync --extra opencl --extra mlx`; from then on a clone runs from a venv
  without NLSE (`docs/contributing.md`, "The native library").
- What a package needs changed in a file foundation owns (`LANGUAGES C`, a
  higher CMake minimum, `add_subdirectory(metal)`, an `ABI_VERSIONS` bump)
  goes in its own commit, not in its bootstrap, and is carried over when the
  bootstrap is dropped.

Left open by foundation's review, all MINOR: the `win32` branches that can
no longer run (`NLSE/utils.py:109`, `kernels/cpu_blocked.py:174,195`,
`backends/cpu_tuning.py:134`, `docs/backends.md:60`, two tests);
`tests/test_native.py`
has no two-directory search-order test and none for a library without the
version symbol; Release is set both in `native/CMakeLists.txt` and in
`pyproject.toml`.

Mine, for the owner to veto, added this session: `NLSE_NATIVE_LIB_DIR`, when
set, is the only directory searched (a wrong path fails instead of loading a
stale library); third-party sources (VkFFT, FFTW) are fetched at build time
by URL and SHA-256 with a local-path override, not committed, so a source
build needs network.

Mine, for the owner to veto (in `CONTRACT.md`): C++20 behind a C ABI loaded
with `ctypes`, one `py3-none-<plat>` wheel per platform; `native/<backend>/`
builds `libnlse_<backend>` into `NLSE/_lib/`; no OpenMP runtime in the
library (a pool the core owns); SIMD chosen at run time on x86-64; no
cibuildwheel or release workflow this round (wheel publishing is undecided);
the Windows CI jobs and classifier go with `foundation` (they were to stay
only while the package was pure Python); the work lands on `main` package by
package, so a source install of `main` needs a compiler and CMake from the
`foundation` merge on.

Order of landing: `foundation` and `metal` are on `main`. The CPU packages
stack on `feat/native-cpu-kernels` and reach `main` together, each through
spec review, a fresh reviewer and the box on that branch: `cpu_kernels`
stage 1, its stages 2 and 3, `cpu_fft`, then the blocked step
(`kernels/cpu_blocked.py`), its tuner (thread count under the cap included:
`CONTRACT.md`, "The cap and the tuner") and the whole step loop in the core.
Merge `main` into that branch first: `metal` touched
`NLSE/backends/cpu_tuning.py`, `NLSE/backends/backend.py` and
`NLSE/solvers/nlse.py`. OpenCL is ported last and is in no package.

The Mac is shared between the architects: timings, suites and long builds go
through `lockf -k NLSE_tangui_fix_specs/mac_timing.lock`.

The owner, once they had started: "Let's make sure you deep profile each
implementation along the way to make sure we squeeze the absolute best
performance from our hardware". I made that part of every stage and was
corrected: "deep profiling should not be the default, but at the end once
all is validated, the review should include it to check whether or not there
is room left." So a package is accepted on its gates and its interleaved
timings against `main`; **once an implementation is validated and merged,
its review includes a deep profile**, "Both CPU/GPU and memory" (the owner
again): host time, device time, and memory (bytes moved against the
bandwidth ceiling, allocations per step, peak host and device footprint),
per phase of the step, against the flops and bandwidth peaks, with counters,
`nsys`/`ncu`, `xctrace` and the hot loops' disassembly read (`CONTRACT.md`,
"Profiling"). What it finds is follow-up work. Owed at the end for: the CPU core (kernels, transforms,
then the step loop), the Apple GPU backend, CUDA if anything is built.

**The second session of 2026-11-28.** The owner asked for four
packages in parallel: the 5.0.0 release, a performance pass (CPU, then "Don't
forget GPU paths as well", then FFTW built from source), the constructor
interface, and the small open fixes. Their decisions:

- Constructors: keyword-only, `to_dict`/`from_dict`, pint quantities.
- Release: bump, tag, GitHub release. No upload to PyPI.
- Default step: a step the solver chose takes the dispersion cap silently; a
  `delta_z` the caller passed still warns.
- "Numpy has moved to 2.0 and it was breaking for a reason, let's bump":
  `numpy>=2` is a requirement of 5.0.0.
- `DDGPE` is in ps and µm, from K. Guerrero-Feuillet's thesis
  (`NLSE_tangui_fix_specs/ctor_kwargs/ddgpe_units.md` has the pages); the
  class cites it (`docs/ddgpe-thesis-reference`, merged).
- Native core, for the next major, in its own session: "let's switch all the
  performance critical code to C (or cpp whatever is fastest and most
  convenient)/ CUDA / Metal, and only keep python as the wrapper for
  physicists". Mine, not contradicted: C++ behind a plain C ABI loaded with
  `ctypes`; one backend at a time behind `Backend`, CPU first, then Metal in
  place of MLX, then CUDA; numba deleted at parity; 5.0.0 ships first on the
  current core. The box may build the x86-64 images. Facts gathered:
  `NLSE_tangui_fix_specs/native_core/research.md`. The owner's answers:
  - Windows: "Let's not target windows for now". No Windows wheel, no MSVC
    work. The Windows CI jobs stay while the package is pure Python.
  - CuPy: stays. "let's keep cupy for compatibility, because ppl would be
    confused in the target audience if we hand something back that does not
    behave like a numpy array" (after "If we can take something slimmer than
    CuPy I'm not against it", and on the condition "if we don't have any
    penalty"). So `out_field` and the callbacks keep handing back
    `cp.ndarray`, and no backend may hand back a type that cannot do
    `psi**2`: the Metal one returns numpy arrays. The CUDA hot code is
    already raw CUDA (`kernels/cupy_kernels.py`) with cuFFT's LTO callbacks
    (`cupy_backend.py:319-324`), so nothing is ported unless the penalty is
    measured: the CuPy step is at 85, 83 and 65% of the ceiling at 1024²,
    2048², 4096², which bounds any gain, and how much of that gap is the
    Python loop is not measured (host against device time per step,
    `Timing.device`). If it is large, a C++ loop on CuPy's device pointers,
    CuPy still the array type.
  - OpenCL: stays. The owner, 2026-11-28: "Let's keep opencl". It was meant
    for AMD and Intel GPUs and has never run on one (the log has NVIDIA's,
    Apple's and POCL). Mine, not confirmed: in the native major it is ported
    last onto the same C++ core through VkFFT's OpenCL backend (the Metal
    prototype uses VkFFT already), which drops pyopencl, pyvkfft
    (source-only on PyPI) and mako. VkFFT's last release is v1.3.4 of
    2024-02-06 and its issue 226 is open, so that means a vendored, patched
    copy. The `coalescedMemory` tuner below is no longer waiting on this.

State of the four, in the order they land:

1. *Small open fixes: merged* (`fix/still-open-v3`, six commits; patches and
   spec in `NLSE_tangui_fix_specs/still_open/v3/`). The default step takes
   the cap silently (`_capped_delta_z(..., warn=)`); setting `wl` sets `k`;
   `get_backend` and `get_fastest_backend` refuse a `grid_size` that is not
   two integers (`check_grid_size`); normalisation runs at the field's
   precision (NEP 50, hence `numpy>=2`); the GPE benchmark uses a
   condensate's interaction; a scalar zero `omega` skips the Rabi rotations.
   Three fresh reviews over two rounds, one MAJOR (the grid-size check ran
   on `"auto"` only), fixed in round three, whose interdiff I read. Mac: ruff, format, ty clean, 2677 passed, 217
   skipped. Box (CuPy + OpenCL): 2824 passed, 68 skipped, six runs and one
   with `NLSE_FUSE_PROPAGATOR=0`, the 13 `test_packaging.py` errors of that
   env apart. MINOR, not fixed: bare `2`s and an `if warn:` without `else`
   in `step_size.py`.
2. *Keyword-only constructors, units, dicts: merged*
   (`feat/keyword-constructors-v3`: the five patches of
   `NLSE_tangui_fix_specs/ctor_kwargs/v3/` and a changelog wording fix; 44
   files, new `NLSE/solvers/units.py`, the `units` extra, pint in the dev
   group). Two fresh reviews of v2 gave two MAJORs (the dict did not restore
   `k` to its last bit; a stale unit in `docs/numerical_methods.md`), both
   fixed in v3, whose library diff and docs I read. Mac, with `uv sync
   --extra opencl --extra mlx --extra units`: ruff, format, ty clean, 2964
   passed, 217 skipped; plain-number runs byte-identical to `3e98e28` on the
   seven solvers; a venv without pint passes (the architect's run). Box
   (CuPy + OpenCL, no pint there, so the unit tests skip): 2868 passed, 69
   skipped, six runs and one with `NLSE_FUSE_PROPAGATOR=0`, the 13
   `test_packaging.py` errors apart. Mine, for the owner
   to veto: `from_dict` raises `ValueError` when the dict's `wvl` (or
   `GPE`'s `m`) and `k` disagree; the smaller option is that `k` wins
   silently. MINOR, not fixed: arrays are shared between a solver and its
   dict; `NLSE_3d` returns a list `window` as a tuple; no batched round trip
   in the tests (one with a batched `n2` is bit-equal by hand); a batched
   `wvl` raises `TypeError` in the constructor, as it did before the series.
   Not run: the Sphinx build, the full suite on Python 3.10.
3. *The column pass's scratch pad as a tuner decision: merged*
   (`perf/cpu-tuned-scratch-pad`, v3 and a commit of mine correcting its
   figures). The tuner duels its best block with each
   scratch row 128 B longer (`PAD_BYTES`) against the same block unpadded,
   keeps the pad only where it wins by `MARGIN`, then duels that side against
   the unblocked step; `cpu_blocking.json` stores `pad_bytes` (version 3).
   Patches and results: `NLSE_tangui_fix_specs/cpu_tiled_gather/v3/`; they
   apply cleanly on `7465343` and touch no file of the small fixes. Mac, 15
   interleaved rounds, no other process above 12% of a core
   (`results/mac_pad_ab_v3_quiet.txt`), ms unblocked, blocked, blocked and
   padded: 1024² complex64 1.44, 1.96, 1.52 (stays unblocked); 2048² 6.24,
   6.12, 5.16 (blocked and padded, where `main` stays unblocked); 4096²
   26.59, 21.72, 18.95 (padded); 2048² complex128 10.58, 8.65, 8.00 (blocked,
   the pad's 8% is under the margin); 4096² complex128 46.03, 32.58, 32.87
   (unpadded). Ryzen: the pad is refused on every grid, all within 5%
   (`results/box_pad_ab_v3.txt`). Tuning 4096² complex128 takes 18.5 to
   19.0 s on the Mac (17.3 to 17.8 on `main`) and 47.7 to 47.9 s on the
   Ryzen (40.4 to 43.0). Bits: 288 cases, none differ, on both machines.
   Why the M3 gains is not verified. The tiled moves lost and are logged as
   rejected by the series' second commit. Box gates ran on v3 at `97ee1c7`
   (2781 passed, the 13 packaging errors apart), not again after the rebase:
   the small fixes touch none of its files. A fresh review of v3 gave no
   CRITICAL or MAJOR. Open, not fixed:
   - The two margins in a row drop a padded step that beats the unblocked
     one by more than 10% when it beats the unpadded one by less than 10%
     and the unpadded one beats the unblocked one by less than 10%. Under
     load 14-15 the Mac's tuner left 2048² and 4096² complex64 unblocked.
     The fix: duel unpadded against unblocked first, then the pad against
     whichever won (`_measure` and `_padded_if_faster` in
     `NLSE/backends/cpu_tuning.py`, with a test of that case).
   - `LOCK_STALE_AFTER` (300 s) is 6 times the longest tuning measured
     (48 s); a grid near 8192² complex128 could pass it.
   - MINOR: `NLSE/backends/cpu.py:203` is 89 characters;
     `benchmarks/cpu_blocked_step.py:153` labels a tuned grid without its
     pad; `cpu_blocked.py`'s module docstring does not name the pad; no test
     of an unblocked entry that carries a pad (`_usable` refuses it, checked
     by hand).
4. *Release 5.0.0: released* (`release/5.0.0`, merge `b4c4cc0`, tag
   `5.0.0` on it, [GitHub release](https://github.com/taladjidi/NLSE/releases/tag/5.0.0),
   third session of 2026-11-28; nothing on PyPI). In it: the bump
   (`pyproject.toml`, `NLSE/__init__.py`, `uv.lock`), the changelog heading
   `## 5.0.0 — 2026-11-28`, `docs/migration.md` for a 4.1.0 script (the 4.0.0
   guide kept under "Coming from 3.0.0"), the index note, `PREVIOUS_RELEASE`
   in `tests/test_doc_claims.py`.
   - Found on the way: the Sphinx build failed under `-W` on `main` since the
     constructors merge (a `docs/...` link in `CHANGELOG.md`, which
     `docs/changelog.md` includes from inside `docs/`). `:relative-docs:
     docs/` on the include fixes it (`79197ed`).
   - Fresh review: one MAJOR, checked against `git show
     4.1.0:NLSE/solvers/gpe.py` and fixed. The changelog and the page told
     every old `GPE` run to divide `V` and `g` by ħ; 4.1.0 already asked for
     Hz and Hz·m², so a script that passed rates keeps them and only one
     that passed energies divides. Its MINORs are fixed with it (`0fb01d7`):
     an RK4 step the solver chose is lowered without a warning; the calls
     that raise outside the stepping; `wl` sets `k`. That fix was read by me
     only.
   - Owner, 2026-11-28: `from_dict` keeps raising `ValueError` on a
     `wvl`/`k` disagreement.
   - Mac: ruff, format, ty clean; 3067 passed, 215 skipped; Sphinx `-W` with
     `-D plot_gallery=0` exits 0. CI run 46147779279 (`d229f76`, the
     constructors included) passed every test job, Python 3.10 too. Not run:
     the box (no library code changed), Sphinx with the gallery executed.
   - Tagged before CI finished, on the owner's word ("Let's not wait for CI,
     tag the release ... we can always fix it later"): run 46149803367 on
     `b4c4cc0` had 12 jobs green and 5 running (four test jobs and
     Documentation), none failed, when the push of this file cancelled it.
     The run on `f44dd28` (46150788448), the first to build the docs with
     the gallery since the constructors merge, passed every job, and so
     did the tag's own run (46150419691). The release notes are
     `NLSE_tangui_fix_specs/release_5.0.0/release_notes.md`.

Left behind: the padding architect's worktree
`/private/var/folders/s8/1kcsxfs556s4brcnjgnhqpx00000gn/T/main` (detached at
`7465343`, with files of its own, not removed); on the box the trees
`~/Documents/nlse_p4r2_still_open_v3` and `~/Documents/nlse_p4r2_ctor_v3`.
The Mac was loaded for most of the session by a reviewer's orphaned probe
(killed 13:10); it is quiet now, so the re-runs below can go ahead.

Measured this session and not yet in `docs/optimization-log.md` (its tables
and the README's "Performance" are to be rewritten once the Mac figures are
re-run quiet: every Mac figure below ran at load 3 to 15):

- *FFTW 3.3.11 from source* (`cpu_perf_pass/fftw_source/`): 1.6 to 2x scipy
  in cache; a C step on it is 1.77, 1.24 and 1.08x the package's at 1024²,
  2048² and 4096² on the Mac and 1.01 to 1.06x on the box, since the strided
  gather and scatter between the passes cost about 40% of a step (the box's
  C kernel did not vectorize under gcc). The package's blocked step with
  FFTW row transforms: 87.1 against 114.7 ms at 4096² on the box. PATIENT
  planning lost. FFTW is GPLv2+. Left to run: `box_suite.sh` there (PATIENT
  and complex128), with `flock` outside `timeout`.
- *GPU ceilings* (`gpu_perf_pass/`; ceiling = measured copy bandwidth, 207
  GB/s on the box): CuPy at 85, 83 and 65% at 1024², 2048², 4096²; OpenCL
  at 89, 63 and 45%; MLX at 76 to 78% at the large grids.
- *The box queue* (`gpu_perf_pass/results/box_queue_rest.log`): VkFFT's
  `coalescedMemory` at 64 or 128 B takes the OpenCL step from 18.60 to
  11.00 ms at 4096² and from 3.33 to 2.75 ms at 2048² (128 B), and loses at
  1024² (0.596 to 0.647 or 0.698 ms); `aimThreads` and `warpSize` change
  nothing. pyvkfft ships the tuner (`pyvkfft.tune.tune_vkfft`), so this is
  a per-machine, per-grid choice to cache like the CPU blocks: not built
  (OpenCL stays, so it is open work). In the nsys trace two kernels are
  all of a fused CuPy step: `regular_fft` and an `entrypoint_...` one that,
  from its name and launch count, is the transform carrying the callbacks. Fixed cost of an `out_field` call at
  4096²: CuPy 99 ms (187 with `V`, 354 for `CNLSE`), OpenCL 216 (316, 737).
  OpenCL RK4 holds the host 28.8 of its 82.7 ms per step at 4096² (5.3 of
  15.4 at 2048², 0.9 of 2.9 at 1024²): a call in it blocks, not looked for. The CuPy `CNLSE` slopes at
  4096² are unusable (negative minima).
- *An all-Metal step* (`native_core/metal_proto/`, VkFFT on Metal): 1.2 to
  2.4x the MLX step, mostly from the nonlinear kernel with `V` (0.89
  against 2.0 ms at 4096²); the transform wins only at 1024². It needs a
  four-site patch to VkFFT (double free, upstream issue 226). The smaller
  option, a custom MLX kernel (`mx.fast.metal_kernel`), is not tried. To
  re-run quiet (`bench.py`) before the native core's design relies on it.

Asked of the owner, not answered, none blocking: ħ is 0.654 meV·ps in
`examples/ddgpe.py` and the thesis, 0.6582 by CODATA; the example's energies
and `k_z = 27` are in neither thesis; RK4 keeps a zero Rabi term with
`omega=0`; `DDGPE`'s `power` is never read and `omega_pump` goes stale.

**Earlier that day: the owner's answers of 2026-11-28** (eight questions, asked that
morning). Two builds follow from them, each through the pipeline (architect,
spec review, fresh reviewer; the architects delivered verified patch series
in place of implementer briefs):

- *The 1D solvers take `power` in W/m: built and merged*
  (`feat/power-1d-per-length`, breaking, for 5.0.0; patches and spec in
  `NLSE_tangui_fix_specs/power_1d_patches/`). The cell is `delta_X` in
  `nlse_1d.py` and `cnlse_1d.py`; tests give 1D solvers `LINE_POWER`
  (375.7 W/m, the 2D test beam's peak intensity) through `helpers.make`, and
  `test_nonlocality.py` keeps its field as 64 W/m; a closed-form test
  (`I0 = sqrt(2/pi) P / w`, 18 cases, fails on the old cell and on one 1e-5
  off); docs and examples at 376 W/m; the changelog says how to convert an
  old `power` and `power2`. Fresh review: PASS, MINOR only. MINOR, not
  fixed: the 1D cell is written twice (`CNLSE_1d` does not inherit
  `NLSE_1d`); the benchmarks still give 1D solvers `power=1.05`
  (`benchmarks/profile_backends.py`, `trace_solvers.py`,
  `tests/benchmarks/test_benchmark_profile.py`), so `--baseline` against a
  revision before this one no longer runs the same 1D field; `power` values
  left where `normalize=False` ignores them (`test_broadcasting.py`,
  the soliton in `test_closed_forms.py`, `docs/make_validation_figure.py`,
  `test_double_precision.py:31`); the new test is absent from
  `docs/physical_validation.md`; it runs in float32 only, and a complex128
  CPU run misses the closed form by 7.5e-8 because `_norm_grid_factor` and
  `_norm_constant` are float32 (older than this); `LINE_POWER` is 375.7 in
  `tests/helpers.py` and 100.0 in `test_closed_forms.py`. Older than this
  and still open: no 1D test checks the nonlinear term against a closed
  form (`g` changed by 5% in the CPU kernels fails only the cross-backend
  comparison in `test_double_precision.py`).
- *The MLX propagator as two vectors: built and merged*
  (`perf/mlx-two-vectors`). `split_step_fused` takes `factors`, the solver's
  `_propagator_factors` (the CPU's and CUPY's route, now for the plain
  propagator as well as the 1/N twin), and multiplies by one vector per axis
  in every graph it compiles (Lie, Strang, Yoshida, with `V`, lossy, `GPE`,
  batches). Not in: `CNLSE`, `DDGPE`, RK4, 1D, 3D, the nonlocal linear step,
  OpenCL (its kernel accepts `factors` and ignores it). Interleaved, grid
  against vectors: 1.04-1.07x a Lie or Strang step at 1024², 2048² and
  4096², 1.00-1.01x on a batch of 4, and 128 MiB less held at 4096²
  (optimization log, MLX). Known and left: 256² loses (0.93x); the factors'
  first build costs 127 ms on the host at 4096²; the reviewer's memory check
  at 2048² saw two grids saved where the log says one at 4096².
  Fresh review: code sound, two test gaps, closed by the `test(mlx)` commit
  (a row factor 0.1% off now fails every case, 38 to 116 times past the
  bound; a propagator the solver did not build is checked to be applied).
  MINOR, not fixed: `factors` is dead on OpenCL (a capability flag would
  remove it); positional booleans (`unnorm_ifft`, `grid=False`); the first
  `_dispersion_axes` call's host transient (about 2 x 256 MiB at 4096², not
  measured); the log's figures come from scripts kept outside the repo
  (`NLSE_tangui_fix_specs/ab_two_vectors.py`, `memory_two_vectors.py`);
  `FUSED_TRANSFORM_AXES` now also says where the factors are offered; on the
  lossy and Strang test cases MLX compiles a second graph beside the
  expected one (there before, not looked into).

The other answers: `V = 2 dn` stays, nothing to change; the increment-form
linear step for complex64 is not built; 5.0.0 was held until the two builds
landed, which they have: **ask the owner again**; the thread counts are merged (item 3 below); numba's
threading limits were already in `docs/backends.md` ("Threads and processes on
CPU", `2b450b5`), so that question was stale, as was the entry under "Still
open"; `CLAUDE.md` is corrected, by me with the owner's leave (seven
statements; it is untracked, `.git/info/exclude`, so no commit shows it).

**The owner's remarks later on 2026-11-28.**

- *Ceilings.* The README's performance tables named the largest share of a
  row as the "closest ceiling". The owner: at 32% that is no limit, and only
  MLX at 1024² (99%) is at a ceiling. The column is gone
  (`docs/roofline-verdict`: the largest share is bold, the prose says what a
  share far from 100% means, `roofline.py` prints the column as `nearest`,
  the log follows). They reach 80-90% of the flops ceiling on other
  projects, so **a CPU performance pass is open** ("Packages not built").
- *Constructor interface.* The owner asked whether an `NLSEConfig` class
  parsed from JSON or TOML, and pint units, would beat the long constructor.
  Answered, nothing built, the owner has not chosen. My recommendation:
  keyword-only arguments (breaking, so with 5.0.0); each parameter declares
  its unit once and the constructor takes a float in SI or a pint quantity
  (pint an optional extra, checked and stripped before the kernels);
  `to_dict()` and `from_dict()` rather than a config class. Pint catches a
  wrong unit, not two swapped lengths: keywords do that. Not checked: how
  the `GPE` and `DDGPE` unit systems map; pint is not installed here.

`main` is pushed; its last changes are `feat/power-1d-per-length`,
`perf/mlx-two-vectors` and
`docs/roofline-verdict` (both above), before them `docs/owner-decisions` (this section
and two entries of the optimization log) and `perf/cpu-pcore-threads` (item 3
below), before them `fix/closing-review` (item 3
below), before it `docs/short-docstrings` (text only,
item 1 below) and `perf/gpu-p4` (the four GPU
patches, item 3 below; CI green on its merge `4a2ba41`, run 46115316410,
every job), before it `test/review-findings` (tests only) and
`chore/packaging-leftovers` (one `getattr` in `kernels/cpu.py`, and the
packaging test). Last full suite on the Mac at `perf/gpu-p4`: 2496
passed, 187 skipped, 85 deselected in 254 s; at
`chore/packaging-leftovers` 2382 and 221 in 188 s; at
`test/review-findings` 2381 in 177 s (202 s before it).
At `fix/open-items` it was 2364 (four tests
added; three
benchmarks fewer since `refactor/bench-tests-debloat`: the DDGPE one, which
was skipped on every backend). Against the 2355 of
`fix/arch-review`: ten tests added, and five cases fewer than a tree with a
local Sphinx build used to run (`tests/test_doc_claims.py` swept
`docs/_build` too, which no clean checkout has; it no longer does).
Orders from the owner for the night of
2026-11-27: "run independently tonight : debloating, docs, and review.
Iterate over this. Also when reviewing ignore the previous context to be
impartial. Look at all aspects of the code, notably complexity and code
architecture, testability etc ..." and "don't ask me questions. Make
decisions and worst case scenario we'll revert them tomorrow morning". So
reviewers get the code and no conclusions, and do not read this file; what
was decided alone is under "Decided alone" below.

1. **Review, then iterate** (debloat, docs, review). Done and merged: the
   solvers (two fix rounds), the backends, the docs pages (round 1), the
   kernels (rounds 1 and 2), the test suite's four MAJOR gaps, `examples/`
   and `benchmarks/` (round 1), the architecture review, the second docs
   round, the step count of the callback loop and the benchmark tools
   below. The examples' debloat candidates are dismissed (see that round's
   entry).
   - **Docstrings, debloat** (`docs/short-docstrings`, 2026-11-28).
     Eighteen narratives cut to the contract and one reason, 276 lines out
     and 142 in; the derivations they carried are in the changelog,
     `docs/numerical_methods.md` and the optimization log. Text only: the
     29 modules of `NLSE/` have the same AST with docstrings stripped, so
     the suite was not a variable and no step time moved. Four said
     something false and are corrected against the code:
     `_split_step_max_dz` (the dispersion bound is one of its three steps),
     `_capped_delta_z` (the limit binds on the default step too),
     `_loss_max_dz` (past `_LOSS_SOLVED_LIMIT` the kernels freeze the step;
     the field does not grow), `CPUBackend` (it has one fused entry point).
     A fresh reviewer read the commit (one MAJOR, the `_loss_max_dz`
     sentence, inherited from the old text; six MINORs, all fixed).
     `_loss_factor` now states the fixed point and the `log1p` series its
     bracket truncates, which nothing else in the repo did. Left as they
     are: the nine narratives of nine lines, `_energy_rates`,
     `CUPYBackend`.
   - **Docs, round 2** (fresh context, the pages and the public docstrings
     against the code; `docs/review-round-2`, 2026-11-28). Five MAJORs,
     each checked before it was fixed:
     - `V` was called a change of refractive index. The kernel takes
       `k0/2 V`, so a uniform index change `dn` is `V = 2 dn`
       (`tests/physics/test_closed_forms.py` builds `V = 2 phase / (k z)`).
       The pages and the `NLSE` docstring now say so. **For the owner:** if
       `V` was meant to be `dn`, the kernel is off by two and the fix is a
       breaking one; nothing in the code changed.
     - `docs/callbacks.md` promised "exactly 1000 steps" for
       `delta_z = L / 1000`. A step beyond the split-step limit is shortened
       and `sample` then raises `IndexError` (reproduced: 2048², `L / 20`).
       The page says so; `sample` itself is unchanged (MINOR: it could say
       which array is too short).
     - README, "27% of the MLX step and 18% of the CL step": the reviewer
       set the box's CL against the log's July figure for Apple's OpenCL,
       which is another machine. But the MLX share is 24, 26, 27, 32, 47%
       over the five runs: the README now gives the range.
     - `DDGPE.out_field` was documented as `NLSE`'s (no `method`, no
       `normalize`, a required `laser_excitation`, one tuple of
       `callback_args` per callback).
     - Six constructors offered `"GPU" or "CPU"` and all seven printed
       "Defaults to __BACKEND__"; `NLSE_1d` had no `window` or `NX` entry.
   - Docs round 2, the fixes' fresh review: one MAJOR, fixed (the README's
     MLX range took in the discarded first run: 24 to 47%, not 12 to 47%).
     Fixed with it: `V` in the other constructors' docstrings (`DDGPE`'s
     is a rate in rad/s), `CNLSE_1d`'s `power` and `n12`, the order of
     `DDGPE.out_field`'s entries. Its note that `delta_z = L / 10000` can
     take 10001 steps is a solver defect, reproduced and fixed on
     `fix/callback-step-count` (below). Left: `backend="auto"` times a 2D
     `(NX, 1024)` transform for `NLSE_1d` and ignores `NZ` for `NLSE_3d`;
     `NLSE_BACKEND` overrides an explicit `backend=` and no docstring says
     so; `docs/nlse_tutorial.ipynb` cells 3, 5 and 23 still hold the old
     equation, `"GPU" or "CPU"` and "exactly 1000 steps" (the owner's
     notebook).
   - Docs round 2, decided alone, not done:
     - `docs/migration.md` stops at 4.0.0. The section for the next major
       is written at the bump, from the changelog's breaking list
       (`tests/test_doc_claims.py` holds the page to one transition).
     - Debloat candidates left: the README's Performance tables repeat the
       log's (the owner asked for them there); its Installation and
       "Choosing a splitting" repeat two pages (it is the GitHub landing
       page); `docs/backends.md:80-94` (the `cpu_blocking.json` schema)
       could be a docstring; `docs/installation.md:73-88` repeats
       `backends.md`; `docs/literature-examples.md:22-40` is contributor
       guidance; the CUDA troubleshooting is in the README only.
     - MINOR, left: the broadcasting snippet at
       `docs/solvers_overview.md:258` builds a complex128 field, which
       MLX and CL move to CPU with two warnings; the callbacks snippets
       use `simu`, `E_in`, `NY`, `NX` they do not define;
       `backend="auto"` picked CL at 2048² on the Mac, on the transform
       alone (the page now says what it times).
   - **Step count in the callback loop** (`fix/callback-step-count`,
     2026-11-28; the docs reviewer's note, reproduced). The loop that
     serves a callback, a non-local medium or an array `n2` kept the
     position as a plain running sum. Past about 1e4 steps its round-off
     passed `STEP_ROUNDOFF` of a step and the run took one more step of
     about 1e-16 m: 10001 steps for `delta_z = L / 10000` at `L` = 1e-3,
     2e-3, 3e-3, 1.3e-2 and 0.11 m (five of thirty `(L, n)` pairs), so
     `sample` overran an array sized for the run. The sum is Neumaier's now
     (`_add_compensated` in `solvers/nlse.py`); the fast loop counts by
     division and was sound. Fresh review: MERGE. It counted 10000 steps
     with RK4, 20000 for twice `L` in both directions and 15000 backward
     where `main` took one more each time, and 0.2 µs a step for the call.
     Its MINOR on the changelog (the entry said runs without a callback
     were unaffected: the non-local and array-`n2` ones were) is fixed.
     Left, MINOR: the test is split-step inside `L` on CPU (no run past
     `L`, no RK4, no adaptive callback, no non-local run without a
     callback: the reviewer ran those by hand); the subclasses share the
     loop and were not run by hand.
   - **Benchmark tools** (fresh context, `trace_solvers.py`,
     `nsys_summary.py` and the benchmark tests, which round 1 had not
     opened; `fix/bench-tools`, 2026-11-28). Two CRITICALs and two MAJORs,
     each reproduced before it was fixed:
     - `trace_solvers.py` raised `TypeError` on every CPU case (its
       transform wrappers dropped `normalize`) and still exited 0. The
       wrappers forward their keywords; a failed case makes the exit 1.
     - `trace_solvers.py` and `propagator_fusion.py` asked 1e-4 m at every
       size, which the solver lowers: 1.79 times the steps asked at 1024²,
       7.18 at 2048², 28.7 at 4096² (`_current_delta_z` after three steps,
       NLSE and CNLSE), and every per-step figure too high by that. Both
       take `profile_backends.step_for` now and `check_step_kept` raises
       if the solver lowers it anyway. `propagator_fusion.py` was not in
       the review: found by me, the same defect. The log's fusion table
       is older than the limit (2026-07-31 against `d28d9aa`, 2026-08-04)
       and stands: the fixed tool reads 0.126, 0.557 and 2.242 ms unfused
       on the box against its 0.125, 0.556 and 2.269.
     - `nsys_summary.py` printed a kernel/API ratio of 0.00 and "the GPU
       is waiting" when the kernel table was missing.
     - `TestKernelsAcrossBackends` timed MLX building a lazy graph, and
       the copy back to the host on every backend: `_run_kernel` forces
       the result and the copy is outside the timing.
   - Benchmark tools, the fixes' fresh review: FIX-FIRST. One MAJOR
     confirmed and fixed: `--backends CUPY` on the Mac printed a CUPY row
     that was an MLX run (the solver falls back with a warning), exit 0;
     `build` raises now. One MAJOR refuted: the fusion table (above).
     Fixed with it: `--methods` takes only `split_step` and `RK4` (any
     other name ran split-step under its own label); the no-ratio wording;
     one `BACKEND` constant in `propagator_fusion.py`. That second fix
     was read by me, not by a third reviewer. On the box (CuPy and
     OpenCL): `tests/test_benchmarks.py` 46 passed; the tracer on CPU,
     CUPY and CL at 1024², exit 0; the fusion benchmark at 512² to 2048².
     Not run: `nsys_summary.py` on a real `nsys` capture, `--nvtx`,
     `--no-cuda-graph`. Left, all MINOR:
     - `check_step_kept` does not see a remainder step: for 512 < N < 724
       200 steps pass `L` and the run takes 201 (the reviewer's run at
       600). Exact at powers of two.
     - `profile_backends.build` falls back as silently as the tracer did
       (it also drives old revisions, which name their backend otherwise).
       `trace_solvers.build` and `input_field` duplicate its two.
     - `nsys_summary.py`: `parse` hard-codes `"Time (%)"` (another header
       gives no rows, silently); `"," in stdout` can take an error message
       for a table; `traced_run` looks for kernel names the fused CUPY
       paths never emit; `--from-csv` labels any CSV as kernel time; no
       test of `summarise_kernels` or `traced_run` (five of six mutants
       lived).
     - `trace_solvers.py`: kernel calls outside the steps are counted
       twice (the rows sum to about 101%); 1D cases are labelled `NxN`;
       untraced is the best of 3 runs, traced a single one; `_forceable`
       forces only `out[0]`; nested defs in `tracing`,
       `without_cuda_graph` and `TracingKernels.__getattr__`; `STEP_KEY`
       mid-file; no test of `--plain`, of the coupled and 1D paths, or of
       a real lowered step at 1024² (the tests patch `step_for`).
     - `tests/benchmarks/test_benchmark_profile.py`: lowercase constants
       without units.
   - **Benchmark tests and tracer, debloat** (`refactor/bench-tests-debloat`,
     2026-11-28; the candidates of the review above; two files, 63 lines in
     and 236 out). Gone: `skip_if_backend_unavailable` and its 16 calls (the
     tests are parametrized over the installed backends, it could not fire);
     the DDGPE benchmark (skipped unconditionally); `_field`'s own Gaussian.
     The six CPU kernel benchmarks are one parametrized `test_kernel`, which
     copies its arguments in `pedantic`'s `setup`, so the copies are no
     longer timed. The tracer's two nested loops are gone: `tracing` and
     `without_cuda_graph` patch `Backend.execute_loop` in. Fresh review:
     MERGE; its MINOR on a third copy of the loop is fixed (read by me
     only). Left, MINOR:
     - At 64² numba's parallel launch dominates a kernel call, so
       `test_kernel` cannot tell the kernels apart; its ids and numbers do
       not compare with the old ones (copies out, other seeds).
     - `tracing` keeps four nested closures (`timed_fft`, `timed_ifft`,
       `timed_step`, `timed_rk4`); bare `rounds=100`, `warmup_rounds=10` and
       `0.5` in the test file.
     - No test runs `without_cuda_graph` (`--plain 20 --no-cuda-graph` by
       hand: exit 0 on CPU, CL and MLX). Not run on CUPY, where the patch
       matters.
     - DDGPE has no benchmark now.
   - **Open items, a sweep of "Still open"** (`fix/open-items`, 2026-11-28).
     - `NLSE_3d` merges its Strang half steps. `_merges_strang_halves`
       declined for any solver with an `omega`, meant for a Rabi coupling;
       only `NLSE_3d` ever hit it (its frequency grid), the coupled solvers
       opt out by `_lie_step_is_strang_body`. The check is gone. A step
       takes 0.78 to 0.81 of its time on CPU, 0.91 to 0.96 on MLX, 0.57 to
       0.64 on OpenCL (128³ and 256²×64, complex64, M3 Max;
       `benchmarks/strang_merge_3d.py`, merged against unmerged in one
       process), results 3e-6 to 5e-6 of the peak apart. Changelog,
       optimization log and the methods page say it.
     - `LOSS_PER_STEP_LIMIT`: the comments said a step takes out 5% of the
       intensity and that the limit is half the kernels'. The code holds
       `2*alpha*dz` under 0.05 in the medium's `alpha`: 2.5% a step, a
       quarter of the kernels' limit (they take `alpha/2`). Behaviour kept,
       comments corrected in `step_size.py` and the three kernel sources.
       Whether the cap was meant twice as loose is the owner's call.
     - `test_the_cross_interaction_is_mutual` pins the sign of DDGPE's
       cross phase (`+g12 |psi_C|^2 t`, as `docs/solvers_overview.md`
       writes the equation); it took the magnitude.
     - Fresh review: MERGE, no CRITICAL or MAJOR. It mutated the merge
       three ways (the `omega` check back, a closing bracket that does
       nothing, a quarter opening step): the 3D test failed each time. It
       ran `NLSE_3d` merged against unmerged on CPU, CL and MLX past `L`,
       with a step that does not divide `z`, a batched `alpha`, a real
       potential and a negative step: 1e-6 to 4e-6 apart, 8e-5 to 2e-4
       with a real potential in complex64 and 8e-14 in complex128. Its
       MINORs are fixed (the kernels' comments, the 3D test on every
       backend and with loss, constants named, the benchmark's `measure`
       apart from its printing); that fix was read by me only. Left,
       MINOR: `D0` and `WINDOW_T` are in both the test and the benchmark.
     - Not run: CuPy; the 128³ and 256²×64 timings a second time.
   - **Packaging and CI** (fresh context, 2026-11-28: `pyproject.toml`, the
     workflow, the hooks, `tests/test_packaging.py`, the install pages).
     It built the sdist and the wheel from it (37 files, `NLSE/` and the
     four kernel sources only) and imported the wheel in an isolated
     environment. No CRITICAL, two MAJORs:
     - The workflow set no `permissions:` outside `deploy-docs`, so every
       other job ran with the repository's default token, which the
       benchmark action is handed. Fixed (`ci/token-permissions`):
       `contents: read` at the top. With it, the matrix step no longer
       pastes `github.ref` into its script. Not done: pinning the actions
       to commit SHAs (they are on tags: `@v5`, `@v10.4.0`, `@v1`), which
       wants dependabot for `github-actions` and so pull requests every
       week; the owner's call.
     - CuPy and MLX never run in CI: the test job installs `--extra opencl`
       only, and the tests loop over what is installed. Not fixed. The
       suites run by hand on the Mac (CPU, OpenCL, MLX) and the box
       (CuPy). Recommended: try `--extra mlx` on the macOS job on a branch
       (whether the hosted runner gives MLX a Metal device is not known).
     - Left, MINOR: every pull request commit runs twice (`push` and
       `pull_request`), and cancel-in-progress can cancel a `deploy-docs`
       on `main`; the 85 benchmark tests run only on `main`, after the
       merge; Python 3.14 is not in the matrix nor the classifiers, and
       3.10 is at its end of life; the gallery cache key hashes `uv.lock`
       and `_output.py`, so a change in `NLSE/` that breaks an example
       shows at the weekly run; `license = {text="GPLv3"}` is not an SPDX
       id; the classifiers say CUDA 11 where the docs cover 12 and 13; no
       lower bounds on numpy, scipy, numba, matplotlib, mlx;
       `kernels/cpu.py:14` reads numba's private `_is_initialized` at
       import (through `getattr` since `chore/packaging-leftovers`: a numba
       without it takes the workqueue pool); the version is in `pyproject.toml`, `NLSE/__init__.py` and
       a regex in `docs/conf.py`, held together by a test;
       `tests/test_packaging.py` keeps a setuptools-era hint
       (`STALE_BUILD_DIR`, `_cause_hint`), cites a wheel `exclude` list
       that does not exist, and does not assert that the wheel holds only
       `NLSE/` (all three fixed in `chore/packaging-leftovers`, whose new
       test fails with `tests` added to the wheel's packages);
       `ty-baseline.json` matches on file, rule and columns, so
       a new diagnostic at the same columns is absorbed; intersphinx
       fetches three inventories under `-W`; the README's relative
       `docs/...` links break on PyPI; `NLSE.egg-info/` and `.benchmarks/`
       sit untracked, and `.gitignore` keeps two setuptools lines.
     - Refuted: the pip fallbacks of `tests/test_packaging.py` are not
       dead, the box has no `uv` and takes them.
     - Not checked by it: a full docs build, Windows and Linux runners,
       the repository's Actions settings.
   - **Test suite** (fresh context, the whole of `tests/`, 2026-11-28;
     `test/review-findings`, tests only). Nine checks could not fail, each
     shown with a mutant before and after:
     - The trap run lasted a whole number of periods, where
       `exp(-i w t) = 1` whatever the sign or the multiple of `w`: 1.25
       periods now.
     - Beer's law ran at `alpha L = 0.01`, where half the loss passed its
       1%: `alpha L = 1` and 1e-4 now (a loss 5% off is at 5.1e-2).
     - A backend against the CPU, and Lie against RK4, compared point by
       point: a coupling 5% off passed the first (CNLSE, `rtol=1e-2`) and
       an `n2` 5% off the second (`rtol=5e-2`); on CNLSE the float32 noise
       of the wings hid a 20% error. The three CNLSE and CPU comparisons
       are over the peak amplitude now (backends 3.9e-6 apart at most, a
       coupling 5% off 6.0e-3, tolerance 1e-4); Lie against RK4 on NLSE
       keeps point by point at `rtol=5e-3` (the schemes use 0.16 of it).
     - The lossy saturable identity ran at 1e-5 m, where the solved and
       the frozen step are both inside float32 round-off: 1e-4 m now.
     - Two interaction rates were checked to `rel=0.5` (a rate a third off
       passed): 1e-6.
     - `test_nonlocality` (160 lines) built its GPE with the wrong
       arguments and asserted nothing a local run would fail; deleted. GPE
       is in the closed-form response test (12 cases fail with
       `nl_length=0` passed down), and `NLSE_1d` and GPE each have one
       short `out_field` run with a response (1.97 and 1.10 of the peak
       apart from the local run, norms equal to 1.3e-6).
     - Faster, same assertions: the Gouy phase on 64 points, the capped
       backward run over 145 steps, the Yoshida warning on a short run.
   - Test suite, the fixes' fresh review: MERGE, no CRITICAL or MAJOR; it
     re-measured every figure on CPU, CL and MLX and built its own mutants,
     all caught. Its MINORs: the wing-noise margin of the CNLSE comparison
     (fixed: over the peak, above), the non-local `out_field` runs (fixed,
     above), a comment figure (fixed), and `RATE_RTOL = 1e-6` defined in
     two test files (left). **The fix of those three was read by me only.**
     Not checked by anyone: the new tolerances on POCL and x86 before the
     push (the local POCL environment no longer links its kernels; CI's
     run after the push is the check), CUDA, complex128 on CL and MLX.
     `LOSSY_INTENSITY_RTOL` is the tightest: 3 times above MLX, 2.4 times
     below the frozen step.
   - Test suite, refuted or kept: the `[lie]` order case checks first
     order and is right; the `*_is_finite` and `test_out_field` smoke tests
     stay, named as what they are; `test_ddgpe.py:549` (margin 1.9) and
     `test_out_field_arguments.py:180` (2 x 2.5 s) left.
   - Test suite, left, all MINOR: `as_numpy` twice (`tests/helpers.py:14`,
     `tests/integration/test_broadcasting.py:64`); 13 copies of
     `make_solver`, 18 beam helpers, 14 `PRECISION_COMPLEX`; 23 files build
     their Gaussian by hand and 2.23e-3 appears 28 times; 38 nested defs
     (`physics/test_closed_forms.py:224,523`, `solvers/test_nlse_3d.py:98`,
     `solvers/test_double_precision.py:94`,
     `backends/test_cross_backend_correctness.py:639`); lowercase module
     constants and bare numbers; 48 skips in
     `tests/backends/test_fused_paths.py:116` and 18 in
     `tests/test_examples.py:59` always fire on the Mac;
     `test_fft_propagator_fusion.py` (497 lines) and the `cuda_*` files run
     only on CuPy; comments citing `e60e2a4` with "Old test name" dicts;
     three files named for benchmarks; five norm-conservation checks;
     `test_fft_propagator_fusion.py:84` sets `os.environ` directly. No
     order dependence found. Not checked by it: MLX timings beyond the top
     40, mutants for the adaptive step, the callbacks and the 1D and 3D
     split-step checks, the CuPy-only files, the benchmark-marker tests.
   - Yoshida at 6 to 10 times a Lie step on the 64x64 trap run is not a
     defect: the solver lowers Yoshida's step 1.7 times (its largest
     sub-step is held to the dispersion bound) and runs three sub-steps,
     5.1 `split_step` calls per step asked; a sub-step costs 1.3 (CPU) to
     2.0 (CL) Lie steps at 64x64, where the calls dominate. The log has
     Yoshida at real grid sizes.
   - Dead code: `vulture` at 60% on `NLSE/` and `benchmarks/` names seven
     things, none dead (numba overloads, public methods, an availability
     import).
   - **Architecture review** (fresh context, the whole package;
     `fix/arch-review`, 2026-11-28). Six MAJORs. Fixed:
     - `adapt_delta_z_to_error` had no floor on a `GPE` (`L = 0`): the
       default is now the same fraction of the run (`_run_distance`, set by
       `_loop_with_callbacks`). Three files, done inline.
     - `NLSE_BACKEND` and `NLSE_FORCE_BENCHMARK` were read once at import;
       `get_backend` reads them per call. `tests/conftest.py` drops both
       before collection: with `NLSE_BACKEND=CPU` exported the suite
       collected 71 tests fewer and ran every backend's tests on CPU. So
       `NLSE_BACKEND=CPU pytest` no longer pins the suite's backend.
     - `Backend.supports_coupled_batch` replaces
       `CNLSE._no_coupled_batch_backends`; `CNLSE._is_batched` is the base
       method again (`_component_axes`).
     - Debloat: `backends.clear_backend_cache` (no caller, breaking, in the
       changelog), ten packaging cases the exact-set test implies, a tuple
       entry `StepSize` built and skipped.
   - Decided alone, not changed:
     - `gpu = ["cupy"]` builds from source: `docs/installation.md` says so
       and names the `cupy-cuda12x/13x` wheels.
     - `_run_propagation` (11 parameters, `state = [A]`, the nested
       `_make_step`/`_step`): the zero-argument step is
       `Backend.execute_loop`'s contract on four backends (CUDA graph
       capture) and the list is there for MLX's functional kernels.
       Changing it is an interface change in the hot loop and needs a
       timing proof.
     - The `NLSE` class is 2784 lines and 85 methods, `out_field` 178 lines
       (C901 13). Seams the reviewer named, for a package of their own:
       building and caching the propagators (about `nlse.py:1300-1500` and
       `1862-2180`), the device-transfer state, `out_field`'s validation
       (`345-366`). Also over the limit: `benchmark_all_backends` (11),
       `mlx_kernels._make_split_step` (13), `_make_split_step_coupled` (16).
     - The wrapper code `kernels/cl.py` shares with `cupy_kernels.py`
       (`_expand_v_blocks`, `_KERNEL_NAMES`) stays: the duplication audit
       is closed. `get_optimal_backend` stays (public). The version stays
       a literal.
   - The fixes' own fresh review: all four claims hold, mutations bite
     (floor reverted, `_component_axes = 0` on `CNLSE`, the flag `True` on
     the base class); its one code-side MAJOR, the missing changelog entry
     for the floor, is fixed. Left, MINOR:
     - `_run_distance` keeps the last run's length, so the callback called
       by hand after a run on a `GPE` takes its floor from that run.
     - `_backend_builders()[name][1]` is written in two test files.
     - `tests/conftest.py` leaks `_variable` as a module global.
   - From the architecture review, MINOR, not fixed:
     - `cpu_tuning.py:803` reads `NLSE_CACHE_DIR` itself.
     - `any(getattr(p, "ndim", 0) > 0 ...)` is written in `nlse.py`,
       `cnlse.py` and `step_size.py`.
     - `X` and `Y` are float32 on a complex128 run.
     - `pyproject.toml`: the license is not an SPDX expression; `"C90"` is
       inside `"C"` in ruff's selection; `llvmlite` is imported
       (`cpu_tuning.py:32`) and not declared.
     - `ci.yml`: the macOS job installs `--extra opencl` only, so MLX never
       runs in CI; no top-level `permissions:` block.
     - `test_packaging.py` builds the sdist with build isolation (needs the
       network).
     - Not verified: `ddgpe.py` binds `_random` once in `__init__`, so it
       would stay numpy's after `simu.backend = "CUPY"`.
   - `CLAUDE.md` (corrected since, 2026-11-28): line 77 still named
     `_no_coupled_batch_backends in solvers/cnlse.py`, now
     `Backend.supports_coupled_batch`; `NLSE_FUSE_PROPAGATOR` is missing
     from its list of variables.
   - Not opened by either review: the CuPy paths (nothing here runs them),
     the insides of `mlx_kernels.py`, `cl.py`, `kernels.cl`, `cpu.py`,
     `cpu_blocked.py`.
2. **README headline performance** (docs): done, branch
   `docs/readme-performance`. The README has `## Performance` and the
   optimization log's Mac and box tables are these runs. Spec, revision 2:
   `docs/readme_perf.md` in the specs directory; the run files are beside it
   in `docs/readme_perf_runs/` (`box2_run{1..6}.txt` at `67d5b6e`,
   2026-11-27; `mac_run{1..6}.txt` at `9b685c3`, 2026-11-28; the first run
   of a set is discarded; `summarize_runs.py <prefix>` prints the medians).
   - Mac runs: on mains, no agent running; Firefox was using about 19% of a
     core when they started. The CPU path is mixed there (plain at 1024² and
     2048², blocked at 4096²), blocked at every size on the box.
   - Decided alone: the June 2024 figure moves into the new section,
     labelled (O1); Lie rows only, Strang measured as a check (O2); measured
     ceilings only, no rated figures (O3); a ceiling whose min and max print
     the same is written once; the box CPU row at 1024² reads "memory
     bandwidth / sin+cos+exp" (17% against 20%, exactly the 15% rule).
   - Fresh review: every number matched the runs; three MAJORs, all text,
     fixed (the log's July ceilings table and its sentences now carry these
     runs; the two "open" levers in "Lowering the floor" say they are built;
     the README no longer says moving fewer bytes is the only way at 1024²).
     The fixes were read by me, not by a second reviewer.
   - Left: Strang is 5% faster than Lie on MLX at 2048² (1.723 against
     1.821 ms, ranges apart), unexplained; the box CPU's sin+cos+exp probe
     reads 0.7–1.0 G/s where July's read 1.3, unexplained; CuPy's drop to
     59% of bandwidth at 4096², unexplained; the log's dispatch figures (CL
     0.44 ms, MLX 0.05 ms, CuPy 0.011 ms) and its "dual-channel DDR" clause
     are July's, not re-measured; double precision and RK4 were not re-run;
     the run files record no commit (the trees were clean at the named
     ones); the two machines ran tool commits 13 lines apart (a refusal of
     disturbed timings, no change to a measurement).
   - The tool's own changes (`13345a4`, `67d5b6e`, `9b685c3`) had no review
     on record, so a fresh one ran before the push. Byte counts, paths,
     waits and probes: nothing found (CuPy not run). One MAJOR, fixed
     (`fix/roofline-zero-ceiling`): a probe whose slope was not positive
     read 0 and the shares divided by it; `measure_ceilings` now gives no
     ceiling unless all three are positive. Left, all MINOR:
     - `tests/test_benchmarks.py` lets these mutants live: the slope divided
       by `2 * steps`, `max` for `min` in `fastest_run`, CUPY's
       `len(ours) == 2` as `>= 1`, the "left the path" check removed,
       `WARMUP_STEPS = 0`, `STEP_DZ = 1e-5`. No test reaches the CUPY branch
       of `step_path` or `main`; the real timing is only asserted finite.
     - On CUPY `_fused` holds the callbacks ever built, not the ones the
       timed step used: a step that declined them would still read
       "callbacks" (plausible, not run).
     - `main` exits 0 when every row failed.
     - `PROPAGATOR_FLOPS` and `NONLINEAR_FLOPS` (6 and 14) have no source
       but "as this tool has always charged them"; bare numbers in
       `step_cost`, `time_step` and `step_path`; `main` is 35 statements.
     - The 64x64 timing test raises "disturbed" on a loaded machine (25
       repeats on each backend did not).
3. **Afterwards, the owner's earlier order.** Done: the GPU P4 patches and
   the closing review pass (entries below); the increment-form linear step
   for complex64 as a recommendation ("Packages not built"). In progress,
   in order:
   - Thread counts per machine: merged (`perf/cpu-pcore-threads`, the
     owner's choice on 2026-11-28; entry below).
   - Fewer passes: the propagator as two vectors is measured on OpenCL
     (rejected) and built on MLX (merged, "Start here"); both entries are
     in the optimization log.
   - The Mac profiles: not started. The final report: a first one was
     given to the owner on the morning of 2026-11-28, before these.
   Version 5.0.0 is neither bumped nor published.
   - **Thread counts** (`perf/cpu-pcore-threads`, 2026-11-28; spec
     `NLSE_tangui_fix_specs/cpu_pcores_spec.md`). On macOS the tuner
     measures every block size on the fastest cores' count too
     (`_performance_threads`, `_thread_counts` in `cpu_tuning.py`; cache
     version 2, so every machine tunes again once). Measured twice by
     the architect and once by me (optimization log, CPU section): 1.05
     to 1.18 times a step at 2048² and 4096² complex128, inside the
     noise at complex64; my run had one core held by a system daemon.
     Box (Linux, 8 threads): `tests/backends` and
     `tests/test_doc_claims.py` 863 passed, the candidates are 8 and 4
     as before. Fresh review: pass. MINOR, not fixed:
     - `_fastest` has no margin for the count in use: noise can flip
       16 and 12 between tunings; 15 candidates instead of 10 (a forced
       tuning at 4096² complex128 takes 17-18 s, was 12-13 s).
     - Only macOS gains a candidate (Linux hybrids list their fast
       cores in `/sys/devices/cpu_core/cpus`, not read).
     - Two checkouts with different `CACHE_VERSION` on one
       `NLSE_CACHE_DIR` overwrite each other's file.
     - `sysctlbyname` is called without `argtypes` (x86-64 macOS not
       run); the `except (OSError, AttributeError)` branch is untested.
     - A third thread pool stays alive after a tuning (up to 36 idle
       threads).
     - Tests: the two sysctl tests pass trivially off macOS;
       `test_cpu_blocked_step.py` checks `_thread_counts` against
       itself in one place; the "run on" half of
       `test_the_fastest_cores_count_is_measured_and_run_on` passes
       without the feature; `REAL_POOL` is defined mid-file.
     - `THREAD_DIVISORS`' comment still says "all, and half" only.
   - **GPU P4** (`perf/gpu-p4`, 2026-11-28). Four commits, one per task of
     `NLSE_tangui_fix_specs/gpu_p4_r2_spec.md` (patches
     `gpu_p4_r2_T1..T4.patch`, rebased on `402601a` by an architect after a
     review of its first round, nine points, all answered):
     `3e43b01` T1, the Rabi coupling inside the fused coupled kernels;
     `8fbab85` T2, the energy rates reduced once per `out_field` call;
     `8c13643` T3, the propagator stays on the device until it is read
     (`propagator` is a property now); `01e15c8` T4, OpenCL runs each RK4
     stage in one kernel. `bbead51` is the review's test.
     - Gains, RTX 3050, complex64, 2048², measured by the architect at
       `295602f` (changelog and optimization log have every grid): T1, a
       `CNLSE` step with `omega` = 1e4 rad/m on CuPy, Strang 8.61 to 4.56
       ms, Lie 4.55 to 3.90, RK4 43.95 to 19.93, and OpenCL Strang 13.57 to
       8.19; T2, a 10-step RK4 call, `NLSE` 143.5 to 140.1 ms, `CNLSE`
       352.0 to 313.6; T3, a 10-step Lie call, `NLSE` 49.26 to 41.54,
       `CNLSE` 140.9 to 126.5; T4, an OpenCL RK4 step, `NLSE` 17.20 to
       15.42, `CNLSE` 32.70 to 29.34, `CNLSE` with `omega` 80.51 to 29.24.
     - Verified: the Mac gate and the box runs under "Last full suites";
       each task's acceptance counts on the Mac as the spec gives them; by
       me, `simu.propagator` read after a run is a host array on all six
       solvers, split step and RK4, on CPU, CL and MLX, and a second run
       works after the read.
     - Fresh review: MERGE, no CRITICAL or MAJOR. It read the Rabi order
       (Lie `L N R`, Strang `R N L N R`) in the CUDA source, on CL, MLX and
       the generic path, the RK4 slope, the rates-once flow with DDGPE's
       override, the propagator's life cycle; ran the CUDA kernels'
       arithmetic through a host C harness against NumPy; and ran a fused
       `CNLSE` with `omega` against the generic path (1.3e-6 of the peak on
       CL, 9.3e-7 on MLX). Of its 13 mutants 11 failed a test; `omega` out
       of `_fusable_params` failed none, and fails
       `test_a_batched_coupling_declines_the_fused_stage` since `bbead51`.
     - Left, MINOR: `omega` taken out of the split step's own fuse check
       (`cnlse.py`, the tuple passed to `_can_fuse_components`) still fails
       no test: CL and MLX refuse a batched coupled run before it, and no
       test runs a batched `omega` on CuPy. The rhs-level fused RK4 kernels
       (`rk4_rhs_fused`, `rk4_rhs_coupled_fused`) are superseded by the
       stage kernels on CL now, as they were on CuPy: only a test that
       switches the stage off reaches them (MLX still runs the coupled
       one). `_retrieve_arrays_from_gpu` names `propagator` inside its
       loop, and a solver pickled or copied between runs would carry the
       device array (nothing in the package pickles one; not tried). Bare
       `2` for the half coupling, as before the patch.
     - Not verified: the timings on the final stack (the refactor after
       `295602f` was timed against it on box CL at 2048², 1.001 to 1.006x,
       and matches it to the bit); MLX and complex128 timings; T2 and T3
       for a `CNLSE` at 4096²; T2 with the default step or Yoshida; T4 with
       `omega` at 4096²; CuPy Lie and OpenCL Strang at 4096² under T1 (too
       noisy to claim); T3's memory cost; the reviewer ran nothing on CuPy;
       complex128 on CL and MLX; POCL before the push (CI is the check).
     - The owner's to decide (spec, "Owner decisions"): T3 keeps RK4's
       linear operator on the device until the next run or read, one grid
       (two for a `CNLSE`), accepted here; the `CNLSE` energy rates still
       bring the field to the host, 173 ms a reduction at 4096² (follow-up:
       reduce on the device); OpenCL still rotates in a launch of its own
       (follow-up: fuse it into `coupled_nl_prop_c`); the `1.0` of the
       saturation formula stays a literal in the kernels; `.git/rr-cache`
       holds entries dated 2026-11-28 03:31 that no round claims.

   - **Closing review** (`fix/closing-review`, 2026-11-28). Two fresh
     reviewers read the whole tree, one the backends and kernels, one the
     solvers and callbacks. Fixed, a commit each:
     - `a5635a9`: a potential of both signs was rated by its mean over the
       beam, which can vanish; the step limits take `|Re V|` now, on the
       host path, the device path and `CNLSE`.
     - `a15bf11`: RK4's bound counted the interaction weighted by the field,
       against the linear radius 2.83. On the cubic term alone RK4 diverges
       from 1.547 rad a step at the peak, so a Gaussian beam was allowed a
       step about four times too long and came back NaN. It counts at its
       peak now, against `RK4_CUBIC_RADIUS` = 1.5.
     - `c43741d`: both adaptive callbacks stopped at the Lie and Strang
       limit whatever ran. They take `_max_dz_in_force`: RK4's bound, or
       the split-step limit, over `YOSHIDA_SPAN` under Yoshida. An RK4 run
       given `splitting="yoshida"` is no longer cut to the Yoshida limit.
     - `d6a517a`, `efe17de`: `callback=[]` raised `IndexError` and a tuple
       `ValueError`. Both are taken; an empty one runs the fast loop.
     - `1be7203`: `get_fastest_backend` believed a cache that had timed
       other backends than the ones installed.
     - `4a74dba`: the `hasattr(plan, "ifft_unnorm")` fall-throughs of
       `kernels/cl.py` and `cupy_kernels.py` are gone (both plans have it).
     - `c78ec04`: the 1D solvers' docstrings say what `power` means there
       (the owner's question, under "Decided alone").
     - Verified: the Mac gate (2526 passed, 187 skipped); the box suite at
       the tree of `05b80bc`, 2651 passed and 57 skipped with the 13
       packaging errors, then 2649 five times and once with
       `NLSE_FUSE_PROPAGATOR=0` (`tests/test_packaging.py` deselected), and
       2652 passed, 57 skipped at the branch head. Each fix reverted fails a test
       named for it (nine mutants, then three for the second round).
     - A third fresh reviewer read the branch: no CRITICAL, two MAJORs,
       fixed (`09c9ddb`: three docs pages still gave the old limits;
       `26ffcd1`: nothing ran a scheme through `out_field` at its limit,
       so recording `(method, "lie")` passed). It could not run CuPy.
     - Left, MINOR:
       - `adapt_delta_z_to_error` measures Strang's error whatever runs
         (its trial steps are Strang's); the page and the docstring say so.
       - The margin is thin: 1.5 against a threshold of 1.5461 (the
         reviewer's bisection), the callbacks cap at the bound itself and a
         fixed `delta_z` is not checked again as a beam focuses. A peak
         that grows by more than 3% after a step at the bound could
         diverge (plausible, not reproduced: Kerr, potential and loss runs
         are finite at the bound and diverge at 1.2 times it).
       - The choice between RK4 and split step is written twice
         (`_max_dz_in_force`, `_capped_delta_z`), and `out_field`'s Yoshida
         clip does nothing under RK4. `YOSHIDA_SPAN` lives in `nlse.py`, so
         `_max_dz_in_force` does too, not in `step_size.py`.
       - Under RK4 an `adapt_delta_z` update reduces the rates and copies
         the field to the host twice (once for the peak, once in the cap).
       - `test_rk4_takes_the_potential_at_its_grid_maximum` and
         `test_rk4_counts_the_interaction_and_the_loss` recompute the
         formula they test; the map test and the Kerr run are the checks.
       - `abs(potential)` is dead at two sites of `step_size.py`; `def
         mean` is nested in `cnlse.py` (untouched code); a bare `5` in
         `test_a_tuple_of_callbacks_is_called`.
       - `get_fastest_backend` wants the exact set of backends where
         `backends_by_speed` takes a half-filled cache: two environments
         with different backends on one cache directory measure in turn,
         and two machines with the same backends still share a record.
     - From the two closing reviews, not taken:
       - `execute_loop`'s capture has no `try/finally` (reproduced, nothing
         observable follows); `np.int32(N)` past 2^31 elements.
       - `_takes_blocked_step` checks no dtype: dismissed, the caller does.
       - `_require_backend` moves a solver for its life: by design.
       - Known already: the float32 normalisation constants, the 1D
         solvers' `(1024, NX)` grids, DDGPE's batch noise, `_make_step`'s
         nested closures, `_nonlocal_intensity` planning per step, the
         stale `_current_delta_z`, `_step_in_force` and `_run_distance`.
       - Debloat candidates, not started: a loop per simulation in place
         of CuPy's broadcast branches (needs a CUDA timing proof); the
         solvers' ones need a bit-equality proof each. Replacing the tuner
         by a fixed rule is dismissed (the owner's rule: measured per
         machine).

#### Night of 2026-11-27: landed, decided, left

- **Coupled Strang runs were wrong in 4.0.0 and 4.1.0** (`fix/cnlse-strang-merge`,
  found by the solver reviewer, reproduced on both tags): `CNLSE` and
  `CNLSE_1d` with `splitting="strang"` and no callback bracketed the run with
  the scalar `_nonlinear_step` (no `n12`, no `alpha2`). Fixed by opting the
  coupled solvers out of the merge (`_lie_step_is_strang_body = False`), the
  smallest correct fix. Reviewed (SHIP). Left:
  - A coupled `_nonlinear_step` would let lossless coupled runs merge again.
    The cost of not merging is not measured: one real-space pass per step.
  - `_merges_strang_halves` still declines on `omega`, which now only
    `NLSE_3d` trips, by a name clash (its `omega` is the frequency axis): it
    would merge correctly (3.5e-15 in complex128, the reviewer's run). No
    test covers that branch since the Rabi test went.
  - `docs/optimization-log.md:210-212` ("Already built") still reads as if
    the coupled solvers merged.
  - Not run: CuPy and OpenCL (the box was timing); DDGPE read only.
- **Solver review, round 1** (`fix/solver-review-round1`, eight findings of
  a fresh-context review, then two fix rounds, each on a fresh review).
  Landed: every
  loss read goes through `_loss_constants` / `_peak_loss_half` (step
  ceiling, RK4 bound, Yoshida warning); `adapt_delta_z` returns `None` at a
  zero rate, is capped by `_split_step_max_dz` and counts `g12`
  (`_max_interaction_rate`); RK4 gets neither splitting advice nor the
  Strang bracket (in 4.1.0 too; rel. diff 1.8 at `n2` = -1e-9 m²/W, 1 W on
  a 2 mm window, `L` = 5 cm, 64², default step, and 1.6e-6 at the test's
  parameters, hence its `array_equal`); GPE keeps the
  caller's `sat`; DDGPE's `gamma2` is `Parameter("alpha2")`, so the cavity
  loss ends at `T`; `_estimated_rates` deleted. `ty-baseline.json` 99 -> 87.
  Decided alone: the `gamma2`/`alpha2` alias (public, in the changelog).
  Left, all MINOR:
  - `out_field` still cuts an RK4 run's step by `YOSHIDA_SPAN` when given
    `splitting="yoshida"`, and `adapt_delta_z` caps an RK4 run by the
    split-step limit, not `_rk4_max_dz`.
  - `adapt_delta_z` on a batched `CNLSE` called outside a run takes the max
    over cross pairs of simulations (11599.7 where 5799.9 is due): the
    fallback constants have shape (B,1,1,1). Right in a run; safe side.
  - `adapt_delta_z` costs one transform a call now: 1.84 -> 5.91 ms (NLSE)
    and 3.86 -> 15.54 ms (CNLSE) at 1024², CPU, the reviewer's timing.
  - Past the medium the step in force differs from the medium's last by
    6e-8 relative (a float32 round trip somewhere in the restore), unexplained.
  - `_loss_max_dz` turns `alpha / 2` back into `alpha` through a bare 2.
  - No test of `adapt_delta_z` on DDGPE; `alpha2` is not in
    `CNLSE._gpu_param_attrs`, so a batched `alpha2` on a device is unverified.
  - The RK4-ignores-splitting test runs `NLSE` only; the second reviewer
    also ran `NLSE_1d` by hand, nobody ran `NLSE_3d` or `GPE`.
  - `method` is never validated: `"rk4"` runs split-step without a word.
  - Not run: CuPy and OpenCL for this series.
- **Backend review, round 1** (`fix/backend-review-round1`, seven findings
  B1-B7 of a fresh-context review; the architect's six verified patches,
  write-up in `~/Documents/LKB/NLSE_tangui_fix_specs/review_round1/backends.md`;
  second fresh review: SHIP). Landed: `NLSE_BACKEND` is read once, in
  `get_backend` (`_installed_backend` builds without override or fallback);
  the benchmark cache is `{"version": "4", "grids": {...}}`, one record per
  grid; `_check_precision_support` moves a complex128 run off a backend
  without float64; the tuning lock holds `host pid thread` and
  `_release_lock` removes only its own; `MLXBackend.ifft(normalize=False)`
  raises; `_collapse_singletons` hands a one-value array over as its value.
  Decided alone: B3 moves the run with a warning, as the batched coupled run
  already does, where the review suggested `ValueError`.
  Step time unchanged, scalar `alpha`, complex64, CPU, `NLSE_CPU_BLOCKING=0`,
  100 steps, three alternated processes: 415-416 against 415-417 ms at
  1024². At 256² compare in one environment: this worktree's interpreter
  (3.13.18) is 14% slower than the main tree's (3.13.13) on the same code.
  Left, all MINOR:
  - The two "moved to another backend" warnings point inside the library
    (`stacklevel=3`), not at the caller's `out_field` line.
  - The move is for the solver's life: a later complex64 run stays on CPU.
  - `save_benchmark_cache` reads, adds and writes without a lock: two
    processes benchmarking different grids at once can lose one record.
  - `_read_cache_file` says "predates a change to what it timed" for a file
    with no `version` at all; `_backend_builders` builds its dict per call.
  - `_collapse_singletons` runs per kernel call (2-4% at 64², the reviewer's
    timing; nothing at 1024²).
  - `test_a_one_value_array_runs_the_field_in_one_call` counts calls on a
    stand-in kernel, not the real ones.
  - Not checked: CuPy, an OpenCL device without fp64, Windows, a cache
    directory on a shared network home (the lock's host name).

- **Solver review, round 1: what was not taken.** Lines are the review's,
  stale since; find by name.
  - `_dispersion_max_dz` binds on a linear problem (`n2 = 0`, 64²: 0.1 m cut
    to 7.17e-4 m with a warning) though split-step is exact there (its M6).
  - `NLSE_3d`: the time axis is `linspace(..., endpoint=True)` on a periodic
    grid, so `delta_T` and the power are off by `NZ / (NZ - 1)`; `vg` is
    stored and never read.
  - `NLSE_1d` builds the 2D grids at the default `NY = 1024` (about 100 MB
    for `NX = 4096`) and benchmarks the backend at a 2D size.
  - A later callback's returned step silently overrides an earlier one.
    The step warning's `stacklevel=2` points into `nlse.py`.
  - `_norm_grid_factor` and `_norm_constant` are float32: a complex128 run's
    power carries 3e-8. `_nonlocal_intensity` allocates `A * conj(A)` a step.
  - `_can_rate_on_device` builds a tuple whose first entry it never reads;
    `adapt_delta_z_to_error` has a bare `1e5` and `order = 2`, and with
    `L = 0` (GPE) its floor is 0; a NaN error reaches `_check_step`.
  - `DDGPE._random` is chosen once by backend name and uses numpy's global
    state; `DDGPE.out_field` breaks `NLSE.out_field`'s positional order;
    `wvl=1e-30` (DDGPE) and `wvl=2*pi/m` (GPE) fake a wavelength.
  - `evaluate_delta_n` is optical only; `norm` is an unscaled sum; the
    callbacks reach about 12 private members; `_make_step` nests three
    closures (the no-nested-defs rule) and `_run_propagation` takes 12
    parameters.
  - Its five structural suggestions, none started: the nonlinear step owned
    by the class with the physics; one `_k_squared` hook for the override
    quartet (about 120 lines); a tuple for the 14 coupled constants; a
    `propagator_for(dz)` context for the three swap-and-restore copies;
    `nlse.py` (2800 lines) split into run state, caches and loops.
- **Docs review, round 1** (`docs/review-round1`, `966508a`). Fixed: the
  callback pages' sample counts (`n_steps // save_every`), MLX's place in
  the detection order, what `NLSE_QUIET` silences. Lint and format now cover
  `benchmarks/` and `docs/`; the formatter skips `*.md`. Left:
  - `docs/nlse_tutorial.ipynb` cell 23 sizes its samples `N_samples + 1`:
    the notebook stores its outputs, so it is the owner's to re-run.
  - `CLAUDE.md` (corrected since, 2026-11-28). Stale there: line 7 (CuPy transforms
    with cuFFT, not VkFFT), 34-35 (lint paths), 57 (Strang is "still 1
    pair/step" for the scalar solvers only; a complex128 field moves off
    MLX), 87 (`D101` is not ignored), and `CACHE_VERSION` is 4.
- **Test-suite review** (mutation, about 65 mutants). Its four MAJOR gaps
  are item 1 above. MINOR, not taken: `cpu_tuning._cache_key` on a
  non-square grid; `plot_field`'s Y extent and intensity panel (every test
  has a square window); the default cache directory per platform (every
  test sets `NLSE_CACHE_DIR`); the loss cap's lower bound; type-only or
  self-computed assertions (`test_auto_backend.py` near 142,
  `test_benchmark.py` near 125-160 and 449); helpers copied across about 70
  test files; `test_packaging.py` needs the network.
- **Kernel review, round 1** (fresh context, at `3a144d2`; fix on
  `fix/coupled-direct-potential-width`). Read: `kernels/cpu.py`, `cl.py`
  with `kernels.cl`, `mlx_kernels.py`, and how the solvers call them. **Not
  read**: `cpu_blocked.py`, `cupy.py`, `cupy_kernels.py`, `cuda_source/`,
  `templating.py`; no mutants run. That is the next round.
  - Nothing found in: the scalar kernels against a DOP853 reference
    (complex128 on CPU, within 2.5e-6, the three-pass tolerance); CPU, CL and
    MLX in complex64 against CPU complex128 (within 2e-5 over `alpha` in
    {0, ±0.8, 3}, `dz` in {±0.05, 0.4}, `Isat` in {inf, 2}, no, real and
    complex `V`); the coupled kernels across the three backends (1e-8); the
    Rabi sign; the wrapped exports' argument order; the dispatch.
  - Its one MAJOR is known and documented, and was not taken: the coupled
    real-space step freezes the loss, local error O(dz²) (5.9e-4, 1.5e-4,
    3.76e-5, 9.4e-6 at `dz` = 0.04 to 0.005, `alpha1` = 1, `Isat` = (2, 3),
    the same on the three backends). `docs/numerical_methods.md`,
    `docs/physical_validation.md` and the log's *Open* section say so, and
    the log says why the one-channel closed form does not carry over. It is
    a feature, and the first one worth the owner's time: DDGPE lives there.
  - Fixed: a coupled `split_step` called directly scaled `V` by a float32
    `k / 2` (2.75e-9 rad on 0.1 rad in complex128, now 2.8e-17); kernel
    comments where "single/double" meant Lie/Strang. Its review said ship;
    left: on MLX that fallback copies `V` to the host on every direct call
    (`np.iscomplexobj` on an MLX array), and it was not run on CuPy, with
    `CNLSE_1d` or with a batched `V`.
  - Checked, not a bug: a batched parameter on an unbatched field under RK4
    raises `ValueError` on CPU and on MLX alike (MLX's message, "Cannot
    broadcast array of shape (3,64,64) into shape (64,64)", is the poorer);
    a batched field on MLX agrees with CPU to 1.3e-6.
  - MINOR, left: the loss limit 0.1 and the three passes are written once
    per dialect (held together by a text test since round 2), and the CL
    and MLX complex64 lossy step is
    pinned only through the cross-backend comparison, which needs float64
    and is skipped here: a complex64 test against the ODE would close both.
    The CPU kernels with a potential have no lossless branch (the ones
    without have a rotation): a lossless step with `V` runs the three passes
    at `u = 0`. Exact, cost unmeasured.
- **Test-suite gaps** (`test/review-gaps`, the architect's five commits,
  write-up `review_round1/tests.md` in the specs directory; fresh review:
  SHIP, 37 mutants, 33 killed, and 12 of 13 survive the old tests). New
  tests: the frozen-loss step against its closed form on CPU, CL and MLX;
  the cadence of `adapt_delta_z_to_error`; the propagator cache key; the
  benchmark's choice of the fastest backend; the loss cap on the step. No
  library bug found. The commits carry `Co-Authored-By: Claude Opus 5.5`,
  the model that wrote them. Left, all MINOR:
  - `tests/solvers/test_nlse.py` near 90: the dtype case of the propagator
    key never asserts the dtype (a propagator always built at complex64
    passes).
  - `test_lossy_substep.py`: `CAPPED_STEP_FRACTION` is imported, so 0.09 for
    0.9 passes; the cap is not tried at its boundary (`> 2 * max_dz`
    passes) nor on a backward step (a lost `copysign` passes); one test's
    name says "frozen" though its lossless cases take the solved path.
  - Not covered: skipped cadence steps still appending to `delta_z`; the
    `scale == 0` branch of `adapt_delta_z_to_error`; the NX/NY terms of the
    cache key (the cache is per instance).
- **Kernel review, round 2** (fresh context, at `b6fa684`: `cpu_blocked.py`,
  `cupy.py`, `cupy_kernels.py`, `cuda_source/`, `templating.py`; tests on
  `test/kernel-review-2`). No arithmetic bug. 23 mutants on
  `cpu_blocked.py`, 18 killed; the five left: two equivalent `min()` clips,
  the tuning lock removed (its test is skipped on macOS,
  `test_cpu_blocked_step.py` near 879), an over-sized scratch, the copy-back
  branch no test reaches. Its two MAJORs, both answered with tests:
  - No test ran the CUDA source off a device. Now
    `tests/backends/test_cuda_source_on_host.py` builds the step and the
    store callbacks as C++ behind a shim and holds them to the CPU kernels
    (1.6 eps worst; Apple clang 21 and GCC 16.2.1 on the box). Skipped
    without `c++` and on Windows. It shares the CPU's algorithm, so a wrong
    shared formula passes; the shim's `float2`/`double2` are not aligned as
    nvcc's (8 and 16), and the out-of-line call is probably inlined.
  - The loss limit and pass count are written in five dialects.
    `test_each_dialect_carries_the_cpu_loss_model` reads the four copies as
    text against `cpu.py`. Decided alone: a drift test, not one templated
    source; the polynomial coefficients are not held, and `kernels.cl` is
    still never compiled without a device.
  Left, all MINOR: solver-level blocked parity runs only at a square 32
  (the reviewer's 37x53 sweep agreed to 3.5-6 eps); a negative `dz` in the
  blocked step is run only near -1e-9; `_takes_blocked_step` checks no
  dtype; `cpu_tuning.py` (911 lines) tunes with no potential, no loss and
  Kerr only; `_wait` and a partly failed submit, and `KeyboardInterrupt`,
  are untested; the CUDA kernels index with int32 (over 2^31 elements);
  `blocked_step()` costs about 1.8 us a call. Not checked by it: a real
  CuPy/cuFFT run, OpenCL and MLX execution, the tuning's quality.
- **Examples and benchmarks review, round 1**
  (`fix/examples-benchmarks-review`; second fresh review: one MAJOR, fixed).
  Landed:
  - `examples/ddgpe.py` ran with no pump and no loss since 2024 and plotted
    zeros. Decided alone: the pump (3) and decay (0.07 meV) it was written
    with are back; 53 s on CPU, the total still rising 3% over the last
    20 ps.
  - `benchmarks/profile_kernels.py` passed one cross constant to the coupled
    fused kernels, which take two (a `TypeError` on both rows).
  - `examples/vortex_precession_benchmark.py` and `vortex_precession.jl`
    leave the first run of a size out of the timings. The Julia line was
    parsed, not run (FourierGPE.jl at 8192² is hours).
  - New: `test_a_uniform_pump_reaches_the_linear_steady_state` pins the
    driven DDGPE (drive sign, `omega / 2`, `gamma / 2`, the detuning's sign)
    against the two-mode closed form; no such test existed. First order in
    the step: 8.0e-3 at 1600 steps, tolerance 1.5e-2, so a 1% error passes;
    Lie only, uniform, `g = 0`.
  Left, all MINOR:
  - `profile_backends.py` and `propagator_fusion.py` label a row by the
    backend asked for; `get_backend` falls back with a warning when it is
    not installed, so the row can be another backend's.
  - `work_precision.py`: the float32 floor, and a `ceil` near 218.
  - `examples/benchmarks.py` and `fig1_benchmarks.py`: `E_cpu` is unbound
    with no CPU row; the check runs only at `i == 0`; `N_AVG = 2`; the two
    files are near copies.
  - `examples/ddgpe.py`: `gamma` and `F_pump` are set inside `main`, and
    `F_pump = 3` has no source; `plot_field` labels its axes in mm, which
    this example's units are not.
  - `jones_roberts_solitons.py`: the docstring's numbers are not verified.
    `tests/test_examples.py` and `tests/test_benchmarks.py` parse, never
    run. Nested functions in examples nobody touched.
  - Debloat candidates, looked at and dismissed (decided alone):
    `fig1_benchmarks.py` into `benchmarks.py` (it is the paper's figure 1,
    backends by method, and its own gallery page; 125 lines);
    `vortex_precession_animation.py` into `vortex_precession_benchmark.py`
    (189 of their 257 lines differ: an animation and a timing, two gallery
    pages); `vortex_shedding.py` split (moves 810 lines, removes none, and a
    gallery example is one file).
  - Dismissed: a MAJOR on `rayleigh_taylor.py` (false, V is minus a
    potential energy there); `NOISE = 0.0` is deliberate.
  - Not opened then: `trace_solvers.py`, `nsys_summary.py`,
    `tests/benchmarks/test_benchmark_profile.py` (reviewed since: "Benchmark
    tools" above), the docs pages that quote the examples, any CuPy path.
- **Decided alone**, GPU P4 (2026-11-28): the architect's four patches
  were applied with `git apply` and committed with my messages, no
  implementer (the patches carried empty bodies and another model's
  attribution); one review round went back to the architect, and its second
  round was checked by me; T3's held grid is accepted; OpenCL keeps its
  separate Rabi launch; the superseded rhs-level kernels stay until a
  debloat with a timing proof; the review's test and the MLX wording were
  read by me only; the thread-count architect writes its patches itself
  (the tuner is judgment, not a brief for an implementer).
- **Decided alone**, closing review (2026-11-28): the 1D solvers keep
  their power convention, `delta_X**2` as the cell, so the beam is
  `delta_X` thick and its peak intensity at a given power doubles with
  `NX` (the owner's commit `e8893da`, 2024-03-29); documented, numerics
  untouched. For the owner: (a) the cell `delta_X`, power in W/m,
  breaking; (b) `delta_X * window`, breaking; (c) keep: the owner chose
  (a) on 2026-11-28 ("Start here"). The fixes were
  written by me on a worktree, eighteen files, with no architect or
  implementer, then read fresh; one commit message was corrected before
  the push (a tuple of callbacks raised, it was not ignored).
- **Decided alone**, docstrings (2026-11-28): written by me, no
  implementer (the new text is the whole job), and read by a fresh
  reviewer; the public `adapt_delta_z_to_error` shortened too, since
  `docs/callbacks.md` carries its explanation; no pytest on the branch
  beyond the pre-push run, the AST being equal.
- **Decided alone**, test suite (2026-11-28): the fixes were written by
  me on a worktree and read by a fresh reviewer, not sent through architect
  and implementer (nine files, tests only); `test_nonlocality` deleted, not
  repaired; the CPU comparisons and CNLSE's Lie against RK4 are over the
  peak, which no longer sees a relative error in the wings; no local Sphinx
  build (CI builds with `-W` and checks the links); `.gitignore` keeps its
  two setuptools lines.
- **Decided alone**, CI (2026-11-28): the workflow's token is read-only
  without the owner being asked; the actions stay on tags; no MLX job
  tried on the hosted runner.
- **Decided alone**, open items (2026-11-28): the loss cap keeps its
  value and the comments change, not the other way round; a timing script
  kept as `benchmarks/strang_merge_3d.py` with one test; "Still open" and
  the smaller audit findings pruned of what `main` has already fixed.
- **Decided alone**, benchmark tools and their debloat (2026-11-28): the
  fusion tool fixed on `fix/bench-tools` though outside that review; the
  tracer refuses a backend it did not get instead of relabelling the row;
  the DDGPE benchmark deleted, not repaired; the kernel benchmark's ids and
  what it times changed (old saved results do not compare).
- **Decided alone** (revert what does not suit): the DDGPE example's pump
  and decay; a drift test for the loss model rather than one source; fixes
  of three files or more made inline where each file's change was a line or
  two (no architect, no implementer), each branch then given to a fresh
  reviewer; coupled solvers opted out
  of the Strang merge rather than given their own half step; RK4 ignores
  `splitting`; `gamma2` is `alpha2`; a complex128 run leaves MLX with a
  warning; architects' verified patch series were applied directly, no
  implementer; reviewers ran as background agents, no workflow; `CLAUDE.md`
  and the tutorial notebook untouched; the 55 local branches merged into
  `main` are kept (`git branch --merged main`).

The final report has to say, beyond what "Review findings left as they are"
and "Still open" list:

- Not reviewed: the `pyproject.toml` cleanup (T6, B8), the docs review's fix
  round (no second reviewer), my own edits to architect assets and the
  re-cut of entry 6, the scratch fix written inline.
- Not run or not seen: the Windows mmap branch; the fork test outside CI on
  macOS; the deployed docs site by eye; CuPy and OpenCL claims of the docs
  pages (read, not run); the benchmark reviewer could not run CuPy or OpenCL;
  `examples/` edits covered by ruff and grep only; implementers ran ruff on
  their own files only.
- Inferred, not measured: the page-colouring mechanism behind the blocked
  step's scatter.
- Loose ends: an unreproduced one-off P4 failure; the zero-length-axis MINOR;
  four unsourced numbers in the guide pages; the docs equations are not
  pinned by a test; the pins brief counted 88 against 93; the CI watcher was
  restarted once; gallery cache entries accumulate, one per run, and a stale
  one is a trade-off the reviewer noted; the box's verification commits; the
  architect's 64² smoke run may have left an entry in the default NLSE cache;
  an architect deleted a scratch directory named `r2` by mistake (only its
  own transcript names it).
- Corrected on 2026-11-28 with the owner's leave: `CLAUDE.md` lines 86-87
  (stale ruff ignores), line 7 (CuPy uses cuFFT, not VkFFT), lines 34-35
  (ruff now also takes `benchmarks/ docs/`) and line 57 (Strang is one
  pair per step with or without the merge, and only the scalar solvers
  merge). Still the owner's: the debloat and docs decisions left open.

## Open work

### Packages not built

- Thread counts per machine: built for the blocked step only ("Resume
  here", item 3). Not built, the unblocked step's count and separate
  counts for kernels and transforms: on the M3 Max (12 P and 4 E cores) numba's `prange` kernels
  are 21-34% faster on 12 threads than on 16 at 1024², 2048² and 4096² in
  both dtypes, and the whole unblocked step on 12 against 16 threads is
  1.18 against 1.54 ms at 1024² complex64, 2.12 against 2.40 at complex128,
  5.85 against 5.58 at 2048² complex64, 27.8 against 26.0 at 4096²
  complex64, 43.3 against 45.9 at 4096² complex128 (lossless, best of the
  interleaved rounds). `fft2` alone prefers 12 at 1024² (0.404 against
  0.533 ms complex64) and 16 at 2048² and 4096² complex64 (9.6 against
  11.4 ms). So kernel threads and transform workers want separate counts,
  measured by the tuner and cached with the block. Through the solver
  the unblocked step gained 1.06x on 12 threads where a tight loop
  gained 1.37x, cause not established (optimization log).
- GPU P4 is merged ("Resume here", item 3). Its follow-ups, not built: the
  `CNLSE` energy rates reduced on the device (173 ms a reduction at 4096² on
  CuPy, once per call now); the Rabi rotation fused into OpenCL's
  `coupled_nl_prop_c` (one launch per Lie step, two per Strang step); the
  potential grids rebuilt on every call (17-25 ms with V, from the
  profile); VkFFT `tune_config` on OpenCL (-23% on a 2048² transform, not
  run in the solver); the rhs-level RK4 kernels the stage kernels supersede
  on CuPy and CL (delete, with a timing proof).
- **complex64 accuracy is set by the transforms**, not the kernels: a round
  trip loses 2.8 units of 2^-24 of power, every step. Writing the linear step
  as `A + ifft((P - 1) fft(A))` cuts the field error 40 to 390 times for 7 to
  26% of a CPU step (prototype, optimization log, *Open*). The owner has not
  decided. Recommendation (mine, 2026-11-28): not by default. The drift is
  2.75 units of 2^-24 of the power a step, 1.6e-7, so 0.16% after 1e4
  steps, and a run that cares has complex128, at 1.56 to 1.8 times the CPU
  step (the unblocked figures above) and twice the memory. Worth building
  only as an opt-in, for long complex64 runs on grids a GPU cannot hold in
  complex128, and after two measurements the prototype lacks: its cost on
  CuPy, and against the blocked CPU step (the 7 to 26% is unfused, on the
  Mac's CPU).
- Per-call costs from the CUDA-box profile, below: P4 removed the
  propagator download and the repeated `_energy_rates`; the potential
  grids are still rebuilt.
- The propagator as two vectors: built on MLX ("Start here"), measured and
  rejected on OpenCL (optimization log).
- The Mac profiles (CPU and MLX): see "Performance profiles".
- **A CPU performance pass** (owner, 2026-11-28; the bar is 80-90% of the
  FP32 flops ceiling). Phase 1 is measured: scripts and raw results in
  `NLSE_tangui_fix_specs/cpu_perf_pass/`, the Mac's taken under load 4-11
  and to re-run quiet.
  - The step reaches 11-13% of the FMA peak on the Mac and 5.5-6.3% on the
    box (C probe `fma_peak.c`: 1.31-1.36 TFLOP/s on 16 threads, 521 GFLOP/s
    on 8). The transforms are 65-80% of an unblocked step; in a blocked one
    the gather and scatter are 33-38% and the transforms 48-59%.
  - `roofline.py`'s flops probe read about half the peak on arm64 (a `mov`
    before every `fmla`) and 88% of it on the box (8 chains): fixed,
    `fix/roofline-flops-probe`. The box now reads within 5% of the C probe;
    the Mac is not confirmed on a quiet machine. **Every table quoting a CPU
    flops ceiling or a share of it is stale until re-measured quiet:**
    `README.md` "Performance" (lines 170-228), `docs/optimization-log.md`
    (84-89, 122-149, 308-344) and the 21-32% that this file's "Resume here"
    quotes. Command: `uv run python benchmarks/roofline.py --sizes 1024 2048
    4096 --backends CPU MLX --cases split_step:lie split_step:strang` (box:
    `--backends CPU CUPY CL`), median of 5.
  - Left in the tool: the step is charged one sin+cos+exp per point
    (`NONLINEAR_TRANSCENDENTALS`) where the lossless kernel computes a
    sincos only (box: the probe 1.32 G/s, a sincos alone 2.35, the kernel
    1.56); on 8 to 16 threads the Mac's probe read 0.90-0.94 TFLOP/s under
    load, short of 12 P cores at its one-thread 104-116 GFLOP/s, cause not
    isolated.
  - Started 2026-11-28, nothing merged: tiled gather and scatter in the
    blocked column pass (`cpu_tiled_gather/`); FFTW built from source, NEON
    on the Mac and AVX2 with FMA on the box, against `scipy.fft`
    (`cpu_perf_pass/fftw_source/`); the same pass on the GPU backends
    (`gpu_perf_pass/`). The box is shared between timing runs: each goes
    through `flock ~/Documents/nlse_timing.lock`.

### Left open by merged work

- **Debloat.** Specs in `debloat/` (`repo.md`, `package.md`, `tests.md`).
  The package reviewer's minor notes, not fixed: three shortened comments
  lost their reason (`kernels.cu:287` why `A_orig` may alias `out`;
  `ddgpe.py` near 296 why one profile at a time; `cpu.py` near 20 "not
  `fastmath=True`").
  - Left for the owner, not done: the tutorial notebook's 8 MB of outputs
    (re-render smaller), `paper/` and `img/output.png` (the JOSS record),
    `examples/juliaGPE_vs_NLSE.py` with `vortex_precession.jl`, merging
    `examples/benchmarks.py` and `fig1_benchmarks.py`, the `kernels_cpu/gpu/cl`
    aliases, the `splitting="RK4"` mapping, the `speedup` field of the
    benchmark cache, `tests/benchmarks/` with the CI benchmark job, and one
    module for the per-solver legacy tests. `examples/profile_cupy.py`
    (overlaps `benchmarks/trace_solvers.py`) is decided in the docs pass.
- **Docs gallery** (`18f4cc7`). The Documentation job keeps
  `docs/auto_examples` in the Actions cache and sphinx-gallery skips an
  example whose source is unchanged; a weekly `schedule` run and "Run
  workflow" execute them all. Accepted trade-off: a change to `NLSE/` that
  breaks an example passes CI until that run. Design and what to watch:
  `docs/gallery.md`, section 3. Not checked yet: the cache on GitHub
  itself. For the owner: the weekly run also runs the test matrix and the
  benchmark job; gate them on the event if unwanted.
- **Docs page review** (`3bd8af5`). Specs, with the decisions left to the
  owner: `docs/pages_entry.md` (decisions 1-7) and `docs/pages_guide.md`
  (D1-D5).
    Not pinned by a test: the equations themselves (LaTeX against the
    kernels), so a sign flipped on a page is caught by review only.
    Left as they are, for the owner: the README still carries the install
    steps and one example (entry decision 1) and its relative links do not
    resolve on PyPI; the changelog entry does not mention the CuPy wheel
    correction; `contributing.md` lists the dev group without pytest-cov
    and pytest-benchmark; no page gives the tests' layout any more;
    `literature-examples.md` keeps four numbers no script reproduces (Mach
    0.3 and 2.0 densities, 85 000 singularities, ~30x, 7%); `backends.md`
    says `NUMBA_THREADING_LAYER` picks the layer, which
    `NLSE/kernels/cpu.py:14-16` overrides when pyfftw is imported first;
    the DDGPE equation leaves out `g2`. The CuPy and OpenCL claims of the
    pages were checked by reading the code, not by a run.
- **CuPy two-axis batch without the callbacks** (`083a2d9`).
  - Reviewer MINORs left: a non-contiguous field would be reshaped to a copy
    and the multiply lost (no caller passes one; the old code was wrong there
    too); the branch does not check that the propagator is the field's
    trailing block; no two-axis case for RK4 or a coupled field in that file
    (`tests/integration/test_broadcasting.py` covers RK4 with the callbacks
    off only when run with `NLSE_FUSE_PROPAGATOR=0`); one launch per member.
  - After a change to the CuPy kernels, run the box suite once more with
    `NLSE_FUSE_PROPAGATOR=0`: the default never reaches the unfused kernels
    on a batch, and CI has no GPU.
- **CPU blocked step** (`7518025`, `4bb3432`). Spec:
  `cpu_blocked_step_spec.md`; logs and scripts: `cpu_blocked_step/ryzen/`.
  `MARGIN` and measuring on first use (`TUNE_ON_FIRST_RUN`: 0.4-0.9 s at
  1024², 12.1-12.5 s at 4096² complex128 inside the first `out_field`) are
  the owner's to confirm.
  At `MARGIN = 0.10` the 1.07x at 2048² complex128 on the Mac is not taken.
  The plain step's `fft2` at 1024² complex128 has two speeds in a long-lived
  process; why is not established. That the page order is the mechanism of
  the scratch fix is inferred (no counter read). Huge pages for the scratch
  were tried and rejected. The Windows branch of `_private_mapping` has run
  nowhere; a grid with a zero-length axis now raises from `mmap`.
  Rule from the owner (2026-11-27): hot working buffers come from "a fixed
  memory stack", a region the library maps and keeps, not from malloc. The
  factors and the solver's field were not moved there: no cell needs it
  (measured after another grid ran in the process). My reading, to confirm
  with the owner, is that the rule asks for it only where a measurement
  shows a cell moving.
  Left as they are (MINOR): a declined hook call costs 1.8-3.9 us a step;
  the cache key leaves out numba's threading layer; timestamps are naive
  local time; with an unwritable cache directory every process tunes; a
  process that misses the cache just as the lock holder finishes tunes a
  grid twice, and two threads of one process see each other as "another
  process"; an interrupt inside `_wait` releases the step's lock while
  shares still write; all candidates' scratch stays allocated while
  tuning; the autouse fixture runs every other test unblocked. Mutants the
  suite lets through: the row factor without its 1/N, the time not divided
  by `STEPS`, `DUEL_ROUNDS = 1`, `THREAD_DIVISORS`, the warm-up removed.
  Open cost: where the blocked step is taken (and on CUPY) the first step
  of a solver builds the factors, about 0.17 s and 530 MiB transient at
  4096², repaid in about 14 steps.
- **CPU float32 kernels** (`71db255`). Left as they are: the float32 angle
  reduction is exact only below 8192 rad and unbounded past about 3e7;
  `benchmarks/roofline.py` still measures the double `_sincos` and `_exp` as
  its transcendental ceiling, which is no longer what a complex64 run calls.
- **CuPy nonlinear callback** (`5113580`). Scripts: `cuda_fewer_passes/`,
  copies on the box in `~/Documents/nlse_scratch_scripts/`.
  - Reviewer, two rounds: no critical or major finding left. Minor, not
    fixed: no test runs the callback above 64² or at a non-power-of-two size
    (checked by hand at 13 sizes); `ifft_nonlinear_ready`'s refusals
    (non-contiguous field, `V` of another shape or width) have no test; the
    Strang half step handed to the callback is pinned only by the box's
    bitwise tests; `nonlinear_words` raises `OverflowError` on a finite
    complex64 scalar above the float32 maximum (direct kernel calls only);
    a nested `def refuse` in `tests/backends/test_fft_propagator_fusion.py`;
    bare `2` and `(1,)` in `nlse.py` and `cupy_backend.py` lines the change
    sits next to; `NLSE_FUSE_PROPAGATOR` now names two callbacks; a cuFFT
    without LTO callbacks pays three failed builds per plan.
- **CuPy separable propagator** (`ce290d8`). complex128 runs at 0.97 to
  0.99x: kept under the one-path decision, for the user to accept or not.
  - Reviewer: pass, minor findings only, not fixed. With
    `NLSE_FUSE_PROPAGATOR=0` the solver still builds the factors the plan
    then refuses (0.1 to 0.2 s and 0.5 GB of host memory at 4096², the
    reviewer's figures). The axes come from `_compute_propagator_rk4`, so a
    subclass overriding only `_dispersion_on_device` would get factors that
    do not describe its propagator (no such subclass exists).
    `_take_partial_step` swaps the linear state before its `try`, as before
    the change. `FUSED_TRANSFORM_AXES` is reused as an ndim.
    `_forget_device_state` does not clear `_propagator_fft` (only
    `_forget_run_state` does). The fallback `if` in `linear_nonlinear_step`
    has no `else`. Seven returns in `cupy_backend.py:126`; bare `1j` and `2`
    in the two test files. A 32-bit divide in the callback, which the
    reviewer suggested, was measured and changes nothing.
- **Serial numba kernels**, learned on the blocked-step prototype:
  - A serial numba loop keeps Python's division check and does not
    vectorize (15 against 2.5 ns a point on the box): the serial kernels
    need `error_model="numpy"`. Two dispatchers made from one Python function
    with `cache=True` share one cache entry on disk, whatever their options:
    the second loads the first's machine code (reproduced). Serial twins of
    the parallel kernels cannot be cached that way.
- **Tests that bite** (`9487346`). 5 mutants are left without a test
  (`tests_bite_spec.md` says why); `test_audit/crosscheck.py --survivors` is
  the regression check. A batch and its members run alone differ by 5e-4
  when the step is left to the solver (the batch takes the strictest
  member's step): a test comparing the two has to pass `delta_z`. Left by
  the reviewer, minor, not fixed:
  - `tests/solvers/test_plot_labels.py` draws a field of unit modulus, so
    `|A|` for `|A|**2` in the plotted intensity passes. Modulus 2 and
    `4 * W_PER_CM2` fix it. The `CNLSE` panels have no value check.
  - `test_a_capped_step_lands_inside_the_limit`
    (`tests/solvers/test_solver_state.py`) asserts `0 < capped < bound`
    only: `CAPPED_STEP_FRACTION = 0.3` passes. Compare with the constant.
  - `WAVENUMBER_CHANGE` is defined in `test_dispersion_built_once.py` and in
    `test_closed_forms.py`; `MIXED_N2` restates a literal of the same file.
  - `tests/solvers/test_cnlse.py` relies on `helpers.make(symmetric=False)`
    giving the second component other constants and does not assert it.
  - The docstring in `tests/test_doc_claims.py` says the orders and costs
    are measured; only `yoshida` is tied to the code.
  - Older than this work, seen while merging it: `tests/test_doc_claims.py`
    globs `docs/**/*.md`, so a local Sphinx build adds
    `docs/_build/html/_static/mathjax/VENDORED.md` and five cases (1611
    passed in this checkout, 1606 in a clean one); and
    `test_a_wrong_typed_field_is_no_cache` (`tests/backends/test_benchmark.py`)
    carries a timestamp taken at import in its test id.
- **Packaging and tooling** (`62bd2e8`). ty 0.0.112 checks `NLSE/` against
  `ty-baseline.json`; a change that moves a recorded diagnostic needs
  `uv run ty check --update-baseline`, after checking that the diagnostics
  are the recorded ones.
  - Not done, for the user to decide: the licence expression
    (`GPL-3.0-only` or `GPL-3.0-or-later`, with `license-files` and
    hatchling 1.27), dropping Python 3.10, ruff 0.17.6, ty on `tests/`
    (456 diagnostics), pinning the actions by hash and bumping their
    majors, an SBOM artifact and a commit-message hook.
  - Not checked: the CuPy and OpenCL extras were not synced from the lock
    on the box.
- Defects the audit found, the first two for the owner (a third,
  `_loss_max_dz` reading `alpha` only, was fixed on 2026-11-28):
  - `_loss_max_dz` (`NLSE/solvers/step_size.py`) divides by `2 * alpha` while
    the kernels receive `alpha / 2`: the kernel's `u` at the cap is 0.025,
    and the comments there and in `NLSE/kernels/cpu.py` say 0.05. Safe side.
    Change the code or the comments.
  - `DDGPE` flips the sign of `g` but not of `g12` nor `g2`
    (`NLSE/solvers/ddgpe.py`); `tests/solvers/test_parameter_names.py` pins
    the current sign.
  - `benchmarks/nsys_summary.py`: a "Total Time"-only table parses to an
    empty list, and `parse()` reads on into the next table.
  - The comments "Lossless, or too lossy to solve" in `NLSE/kernels/cpu.py`
    are wrong: a lossless step takes the solved loop.
- OpenCL batches, left by the reviewer of `fix/cl-multi-axis-batch`:
  - A potential that differs between simulations whose parameters differ is
    refused (`_launch_count`, `NLSE/kernels/cl.py`); it was silently wrong.
    Running it needs one sub-buffer of `V` per launch
    (`Buffer.get_sub_region`), not a kernel argument: the comment above
    `KERNEL_DECL` records that an `int` shift costs about 3x.
  - A parameter varying over the grid axes (`n2` of shape `(N, N)`) is not
    refused: it runs one launch per grid point, right but very slow. CPU
    raises a numba `TypingError` there.
  - `_launches` reads only `A.shape` and `A.size` (PYS003); nine callers.
  - No test on OpenCL for a batch over three axes, for 1D, or for `NLSE_3d`
    (the reviewer's 3D probe hung, cause not found).
- The probes behind the log's transform-library entry are not in the repo:
  `NLSE_tangui_fix_specs/cpu_fft/` (`vdsp_rows.py`, `vdsp_scale.py`,
  `results_*.txt`) and, on the box, `~/Documents/nlse_scratch_scripts/fft/fft_libs.py`
  with the venv `fftw_venv`. Move them to `benchmarks/` if the entry is
  challenged.
- Left by the reviewer of the batch fix, all minor, none fixed. They belong
  with the tests that bite:
  - `_pick_field` (`NLSE/kernels/cpu.py`) does not peel a leading axis of
    size 1: `V` of shape `(1, 4, N, N)` with `n2` of shape `(3, 1, 1, 1)` and
    a `(3, 4, N, N)` field raises `IndexError`. `value[b if value.shape[0] > 1
    else 0]` fixes it.
  - `_shared_grid_batch_len` does not see `V` of shape `(1, N, N)` under a
    `(3, N, N)` field with scalar parameters as shared: the kernel is called
    once and its flat index runs past `V`. Older than the fix; values not
    checked.
  - A batched `omega` of shape `(B, 1, 1, 1)` fails under RK4 in
    `_add_rabi_slope` (`NLSE/solvers/cnlse.py`). Older than the fix.
  - The error for a parameter that does not broadcast names the shape of the
    sliced member, not of the field the caller passed.
  - The two-axis test is 3 by 3: give `ALPHA_VALUES` a fourth value so a
    swapped axis cannot pass.
  - The `wrapper` inside `_broadcast_batch` now holds the loop and the
    recursion; a module-level `_run_batch(kernel, positions, n_outputs,
    args)` would leave the factory pure.
  - Not run by that review: OpenCL, CuPy, DDGPE, complex128, `GPE` with `V`,
    `NLSE_3d` over two axes, strang and yoshida against per-member runs.
- Scratch to delete. Box: `~/Documents/nlse_cuda_sp2c` (= `main` after the
  merge of 2b, less the docs), `nlse_cpu32`, `nlse_cuda_fp` (= 5113580, the
  tree the CPU prototypes import). Mac: `git worktree list` (this session's
  scratchpad, `~/Documents/LKB/NLSE_wt/`).

### Review findings left as they are (MINOR)

- `tests/backends/test_cpu_blocked_step.py`, the skip on `workqueue`: no
  comment says `run()` must come first so that numba has chosen its layer
  (the helper's docstring does), and its reason cites no page (numba's
  page does not state the limit; its abort message does). The fork test
  now runs in CI on macOS only.
- p1a: a callback's shape error surfaces after a step; bare numbers in
  `tests/solvers/test_backward_run.py:151,170` and
  `tests/solvers/test_out_field_arguments.py:40`; a CNLSE strang run with a
  cut step in complex64 is 1.4e-3 from the fine run.
- p1b: no test fails when `_forget_device_state` is dropped from
  `_require_backend`; `_forget_device_state` names the RK4 buffers by hand and
  misses `_rk4_A_sq_c`; `_propagator_rk4_cache_key()` omits the window;
  `ddgpe.py` binds `_random` at construction; `_energy_rates_on_device` moves
  `V` to the host on every call, also on a cache hit.
- p2: RK4 with a batched `omega` of shape `(B,)` or `(B, 1, 1, 1)` raises on
  CPU (`_add_rabi_slope` in `cnlse.py`); `_default_delta_z` leaves
  `_drive_step` set when called directly; no test for `omega` with a
  step-changing callback or a batched `omega`; `docs/solvers_overview.md:263`
  says a positive imaginary potential removes power, which is the NLSE
  convention and now the opposite of DDGPE's.
- p3: the default GPE step ignores the kinetic term; no test with `g < 0`,
  `V < 0` or complex128.
- p4: `nl_length=np.inf` is accepted and gives NaN; the smoothed intensity can
  dip to about -4e-7 of its maximum; comments at `nlse.py:855`,
  `cnlse.py:369`, `examples/nonlocality.py:5` and two test names in
  `tests/integration/test_broadcasting.py` still say "convolve"; no non-local
  test for GPE and DDGPE; `_multiply_in_fourier_space` takes a positional
  bool.
- p5: a batched `omega` on a CNLSE raises TypeError on CuPy.
- p6: the saturated Kerr index is written twice in `callbacks.py`;
  `evaluate_delta_n` is optical only (wrong for GPE and DDGPE, and it reads
  component 1 on a coupled solver); the cache's temporary file is named by PID
  alone; `invalidate_cache` raises if the cache path is a directory;
  `docs/backends.md:51` still gives the old cache path.
- p7: `examples/benchmarks.py:187`, the self-check cannot see a wrong
  diffraction sign; the CI link check only warns; `docs/literature-examples.md`
  still opens with "None should be written from scratch".
- RK4 (review of `36bf9e1..10bf834`): the bound takes the interaction rate
  the field weighs, not its peak, and the first component's loss only, not
  `alpha2`; an RK4 run left to choose its step warns that the step was
  lowered; `_capped_delta_z` computes `_energy_rates` twice per run;
  `CUT_RUNS` in `tests/solvers/test_ddgpe_drive.py:46` writes its integrals
  as numbers instead of deriving them from `CUT_DT`; `cnlse.py:143` nests a
  function (code this work did not touch).
- RK4 (re-review of `10bf834..4ac2bb2`, verdict pass): no test fails when
  the bound reads `|Re V|` for `|V|`, so the absorption of a complex
  potential is unpinned; with `alpha=0`, `alpha2=1e5` and a step of 1e-2 a
  CNLSE RK4 run reaches 2.4e5 (the `alpha2` gap above, run); for a Gaussian
  the weighted interaction rate is half the peak one; `0.1 * peak` is a
  bare number in `tests/solvers/test_solver_state.py`;
  `benchmarks/profile_backends.py --solver CNLSE_1d` raises TypeError
  because `build()` passes `NY` (older than this work).

### Design decisions

- GPE integrates `i hbar dt psi = -hbar^2/2m lap psi + V psi + g|psi|^2 psi`
  with `V` and `g|psi|^2` in rad/s. Breaking.
- A complex `delta_z` raises TypeError; imaginary time is not offered.
- The non-local response is `1/(1 + nl_length^2 (Kx^2 + Ky^2))`, exact on the
  periodic grid, on every backend. A sub-cell `nl_length` is kept; one longer
  than the window is not refused.
- The medium is the first `L` of travel, also on a backward run (no mirror).
  `z < 0` raises ValueError; a negative `delta_z` runs backward to the end,
  also when a callback hands back a step.
- Callbacks read `_current_delta_z` as the step just taken, also on a cut
  step. `_step_in_force` is the step the loop takes next, the one the
  propagator is built from and the one `adapt_delta_z_to_error` scales.
- DDGPE: noise std goes as `sqrt(|dt|)`. `F_pump_t[j]` is the drive during
  `[j dt, (j+1) dt)` with `dt` the step asked of `out_field`; a profile that is
  too short raises ValueError. The potential gets the documented sign
  (`POTENTIAL_SCALE = -1.0`). Breaking.
- NLSE_3d: the temporal dispersion gets the documented sign
  (`dz E = +i D0/2 Omega^2 E`). Breaking.
- The potential's grids on the device are dropped whenever `V` is rescaled
  (`_forget_potential_grids`), rather than keyed by the potential's content.
- RK4's bound counts dispersion and potential by their grid maximum, and the
  interaction and the loss by the field.
- Not done on purpose: skipping the energy-rate estimate when `delta_z` is
  given (the cap on a caller's step needs it).

### Still open, not fixed

- A run with a callback never merges its Strang half steps
  (`_loop_with_callbacks` does not ask): 20 nonlinear calls for 10 Strang
  steps against 12 without, counted on CPU at 64x64. The methods page says
  so. (An array `n2` did too until `perf/array-n2-fast-loop`.)
- The default step exceeds the split-step cap on a default 2D run:
  `_default_delta_z` aims at 0.1 rad of potential and interaction only,
  while the cap also takes the dispersion bound, so the quick start and
  the README example warn "delta_z=... exceeds split-step accuracy limit"
  and run at the cap (2.12e-4 m asked, 1.55e-5 m run, at 2048² on a
  window of four waists). A docstring in `step_size.py`
  (`_capped_delta_z`) says the default is well inside the limit. RK4's
  default was inside its limit on the same run (2.28e-5 m, no warning). The
  1D quick-start block takes 157,241 steps (54 s on CPU) without a warning.
  Found by the docs audit; for the owner.
- Found by the page review, not fixed: `docs/make_validation_figure.py`
  prints 12 step-cap warnings and 2 Strang-on-complex128 ones a run. (Its
  other findings are closed, checked on `main` 2026-11-28: the loss
  limit's comment and DDGPE's cross sign by `fix/open-items`; the error
  controller's floor, `_merged_strang_bracket`, the backend `"GPU"` and
  the doc-claims glob before it.)
- `evaluate_delta_n` convention: `k/2` or `k`.
- Setting `simu.wl` does not update `k`.
- `get_fastest_backend` crashes on a wrong-typed `grid_size`.
- `_normalization_factor` upcasts to float64.
- `tests/benchmarks/test_benchmark_profile.py` runs GPE with `g=n2`.
- `omega=0` (not None) still pays two identity rotations in strang.
- `DDGPE(omega=None)` raises TypeError in the constructor, so its
  `omega is None` branches never run.

### Smaller audit findings, left out of the report

Re-checked on `main` 2026-11-28. Closed since the audit: the real-valued
input (a `TypeError` now), the export of `adapt_delta_z_to_error`, the
example baseline's propagator, the Julia comparison's inputs
(`vortex_precession_benchmark.py` and `vortex_precession.jl` write them),
the extras in `docs/installation.md`, the Unreleased changelog section, the
3.13 classifier, `--use_fast_math`, the benchmark cache's atomic write.
Still there:

- `simu.V` becomes a float32 copy after a device run (not re-checked).
- README and `docs/numerical_methods.md` on yoshida with loss (not
  re-checked).
- 7.8 MB `docs/nlse_tutorial.ipynb` tracked (the owner's).

### Decisions of the audit

- Kernels: no wrong-result bug found. CPU, OpenCL and MLX agree to 2e-7
  (float32) over about 2000 cases; CUDA source was read, not run.
- The "empty parameter set" skips in `tests/integration/test_nonlocality.py`
  are benign here: no backend without convolution is installed.

## Performance work (2026-11-26 and 27)

Asked, in these words: "Really check at the lowermost level possible, so we
can see where memory bandwidth is spent. From this point on, we need to
transfer less data."; "Then we'll take the teachings of these optis for the
other platforms. Let's make sure we look at the CPU backend and make sure
everything emits vectorized instructions"; on the CPU FFT, "Revisit these
claims, probably there are newer libraries / updates ? Then also how about
writing our own implementation of threading for vDSP ?"; then "continue alone
through the night. Let's try to squeeze the most out of the hardware. At the
end, do make a thorough review pass, including arch, testing, and docs. Follow
the good practices in Downloads." (`~/Downloads/Good practices.md`: every
timing against the hardware peak, with its configuration; docs along Diátaxis;
facts sourced.)

Open in the task list of the closing review pass (asked on 2026-11-27):

- [ ] **Headline performance in the README** (asked on 2026-11-27: "add the
  headline perf numbers in the README of the repo, in % of max flops/s /
  memory bandwidth (highlighting whether we are compute / or bandwidth
  limited and why)"). Per backend and machine, at 1024², 2048² and 4096²,
  both dtypes: the step time, its share of the measured peak (memory
  bandwidth and flop/s), which of the two limits it, and why. The figures and
  their configurations are in `docs/optimization-log.md`; write this once the
  CPU blocked step has landed, so the CPU row is final.
- [ ] Review of the architecture, the tests and the docs (docs page by page
  against Diátaxis), fix what is critical or major, then push.

Decisions taken by the user:

- CuPy store callbacks: one path at every grid size and dtype ("No no, let's
  not split paths, let's keep the fastest one"). The prototype lost 20 to 26%
  at 1280, 1536, 2560, 3000 and 3072: "Document that gap for non power of 2
  sizes, 20-26% slower is bearable. The most used config is power of 2 !" The
  shipped callback has no such gap (it was the stack spill); what is left is
  256², 3 µs a step slower, which the one-path decision keeps.
- "Typical sizes are 1024, 2048 and 4096": a change is accepted or rejected
  on those three grids. Other sizes are side information. 4096² needs 12
  rounds or more on the RTX 3050 (8 rounds gave 0.88x and 0.99x for a 1.05x).

### Performance profiles (started 2026-11-26, not finished)

Asked, in these words: "I want deep profiles, make suggestions as to how to
improve perf"; "do profiles over several steps to get some statistics. Like 50
steps"; "we need the breakdown for each kernel within the step, both CPU / GPU
and memory".

What to deliver, per backend (CPU and MLX on the Mac, CuPy and OpenCL on the
CUDA box):

- One row per kernel the step calls: each transform, the propagator multiply,
  `square_mod`, each `nl_prop*`, `square_mod_nl_prop[_v]`, the non-local
  multiply and its transforms, `rabi_coupling`, the RK4 stages, normalisation,
  callbacks. The rows must add up to the untraced step, or the gap is named.
- Per row: host CPU time, device time, and memory. "Memory" was read as both
  traffic (against the `benchmarks/roofline.py` ceiling) and footprint
  (allocations per step, peak device and host memory); the user did not say
  which.
- 50 steps or more per cell, median and spread.
- Cells: every solver and method; at least NLSE and CNLSE, lie split step and
  RK4, at 512² and 2048², with and without `V`. Then the options (`alpha`,
  `nl_length`, `omega`, complex128, a batch), small grids, and the cost of a
  call as the intercept of time against step count.
- Then suggestions, ranked: what, `file:line`, measured share, expected gain,
  size, risk. Suggestions, not an implementation. Read
  `docs/optimization-log.md` first: nothing it lists as deployed or rejected
  comes back.

Tools, asked 2026-11-26 in these words: "for profiling use CUDA tools (ncu,
nsys etc ...), whatever metal alternative exists and on the CPU I want
extensive profiling, ideally not sampling, but whatever is the most accurate."

- CUDA (CuPy): `nsys` for the timeline and `ncu` per kernel, not wall-clock
  timers around a synchronize; timers only as a cross-check. Both are
  installed on the box (`/usr/local/cuda/bin`, nsys 2026.1.3). The repo
  already has `benchmarks/trace_solvers.py --nvtx` and
  `benchmarks/nsys_summary.py`.
- OpenCL on that box: not checked whether `nsys` or `ncu` see its kernels.
  If they do not, say so and use OpenCL's own event profiling.
- Metal (MLX): the Mac has `xctrace` 27.0 with the templates "Metal System
  Trace", "CPU Counters", "Allocations", "System Trace" and "Time Profiler",
  and `powermetrics`. None was tried on MLX here: find out which gives GPU
  time per kernel, and say what it cannot give.
- CPU: instrumented rather than sampled, and whichever is the more accurate.
  Installed: `xctrace` "CPU Counters", `dtrace` and `sample` on the Mac;
  `perf` on the box (`perf_event_paranoid` is 2), no `valgrind`. My reading,
  not the user's words: a counter around every kernel call, with hardware
  counters for cache misses and traffic, the cost of the instrumentation
  measured against the untraced step, and a sampler only to cross-check.
- Every table names its tool and its command line.

State:

- CUDA box (CuPy and OpenCL): done, except `ncu`. The report is
  `~/Documents/LKB/NLSE_tangui_fix_specs/perf_profile_cuda_box.md`: per-kernel
  tables from `nsys` (CuPy) and from OpenCL profiling events, fixed cost per
  call, the options that leave the fast path, four prototypes, twelve ranked
  candidates, the scripts. Its first section says what was re-run by hand:
  the three prototype figures reproduce; the step figures agree with
  `profile_backends.py`, but one cell moved 19% between rounds where the
  report says under 1%. Not shown to the user as suggestions yet.
- `ncu` is refused on the box (`ERR_NVGPUCTRPERM`,
  <https://developer.nvidia.com/ERR_NVGPUCTRPERM>): the counters are open to
  root only, and there is no password-less sudo. The user said the
  permission is to be given. The report lists the two ways; the script for
  the first is on the box, to be run as root. Then run `ncu` per kernel on
  the must-have cells. `nsys` and `ncu` do not see OpenCL kernels.
- Mac (CPU and MLX): not started. Run it with the machine idle (a push runs
  the suite).
- Nothing is in `docs/optimization-log.md` from the profiles yet, and no
  candidate is implemented.

Top of the ranking, CuPy at 2048², one-step call (measured, prototypes only).
`perf/gpu-p4` built the first two and the coupled `omega` cases of the
last; the rest is open:

- The propagator is downloaded after every call (`_gpu_array_attrs`,
  `NLSE/solvers/nlse.py:1668`): 40.6 -> 28.5 ms for NLSE split step without
  it. Who reads `simu.propagator` on the host afterwards is not traced.
- The coupled `_energy_rates` runs twice per RK4 call and downloads the field
  (`NLSE/solvers/cnlse.py:127`): 282 -> 211 ms with one run, CNLSE RK4 with V.
- The potential grids are rebuilt on every call: 17-25 ms with V.
- Per step, nothing to gain on the fused CuPy paths (four of five kernels at
  the bandwidth ceiling). The gains are where a run leaves them: CNLSE RK4
  with `omega` (2.23x), CNLSE strang with `omega` (2.2x), `nl_length`,
  callbacks, a batched RK4, DDGPE. On OpenCL: VkFFT's `tune_config` (-23% on a
  2048² transform, not run in the solver) and an unfused RK4 stage (19%).

Known before the profiles:

- The solver lowers a step past its limits, so a run can take more steps than
  it was asked for. Count the steps taken. `profile_backends.step_for` is now
  under both limits, and since 2026-11-28 `benchmarks/trace_solvers.py` and
  `benchmarks/propagator_fusion.py` take it and raise if the solver lowers
  the step (they asked 1e-4 m at every size: 1.79 steps per step asked at
  1024²).
- A call costs many steps. One `out_field` call of one step on CuPy at 2048²,
  solver already run: 37.7 ms for NLSE split step (a step is about 1.95 ms),
  54.4 ms for RK4 (9.9 ms a step), 109.8 and 181.3 ms for CNLSE. Table in the
  optimization log; the script and raw output are `fixed_cost.py` and
  `fixed_cost_cupy_raw.log` in `NLSE_tangui_fix_specs/`. Not broken down.
- From reading `NLSE/solvers/step_size.py`, not measured: one call computes
  `_energy_rates` up to four times (`_default_delta_z`, `_capped_delta_z`,
  `_rk4_max_dz`, Yoshida's extra `_split_step_max_dz`), each with a transform
  of a copy of the field, and `_energy_rates_on_device` copies `V` to the host
  every time.
- Open in the optimization log already: a plan callback in 1D, an
  `alpha == 0` branch in `_nl_prop`, the linear step as an increment.

## Environment

- The project `.venv` has CPU and MLX only. CuPy and OpenCL run on the CUDA
  box in one environment, `~/Documents/nlse_env_both`: a clone of the conda
  OpenCL environment plus the `cupy-cuda13x` wheel, with the conda
  `cuda-nvrtc` removed. That package (NVRTC 13.5, pulled in by `pyvkfft`)
  made cuFFT 12.3 of the system's CUDA 13.3 refuse the store callbacks with
  status 17, `CUFFT_MISSING_DEPENDENCY`, which CuPy reports as `KeyError: 17`.
  The two older environments still exist. OpenCL no longer runs on this Mac
  (see "Verification of the final tree").
- Sphinx comes with `uv sync --group docs` (repeat the `--extra` flags of the
  backends in use). `paper/` was not read.
- Running `docs/make_validation_figure.py` with any argument rewrites
  `docs/img/validation.png`.
