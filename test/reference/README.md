# Golden reference data

Files in `golden/` are produced by the R scripts in `R/` against R-INLA
26.11.21 with the fixes of the bugs that the package fixes (below) and are
committed, so the Julia test suite never needs R.

## Regenerating

The scripts need an R installation with R-INLA 26.11.21 (matching the
algorithms ported here), and the program and R package of R-INLA with the
fixes beside it (below), which they run by default. Point
`INLA_REFERENCE_SETUP` at an R script that puts R-INLA on `.libPaths()` and
sets `inla.call`, then run from the package root:

```sh
export INLA_REFERENCE_SETUP=/path/to/setup.R
Rscript test/reference/R/selftest.R
Rscript test/reference/R/gaussian_regression.R
```

The scripts that build the references (`build_inla/`, `build_fmesher/` and
the companion's `INLACompatGPL.jl/jll/build_local.sh`) keep them in one directory outside
the repository, which `INLA_REFERENCE_DIR` names: R-INLA's bundles in
`inla-bin/`, the builds in `build-inla/` and `build-gpl/`, and the setup
script `setup.R`. Each script's header lists its variables and defaults.

## Protocol

`golden_inla()` in `R/golden_io.R` fixes the settings that make R-INLA as
reproducible as it can be: `num.threads = "1:1"`,
`control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")`,
`control.inla = list(cmin = 0)` and `safe = FALSE`. `golden_io.R` also sets
`inla.setOption(smtp = "taucs")`, so that R's own calls of `inla.qinv`
(`inla.scale.model`, bym2's PC prior for φ) use TAUCS rather than R-INLA's
default solver, sTiles, whose evaluation licence has expired. Inputs written to
R-INLA's `Model.ini` (fixed hyperparameters, initial values, prior parameters)
should be exactly representable with 7 significant digits.

R-INLA is still not bitwise reproducible across runs, because it tunes
BLAS-1 cut-offs by timing in every process. Each model is therefore run twice
and the observed relative spread is stored as `output.rerun_noise`.
End-to-end tolerances must exceed it. Per-θ comparisons use the stored
configurations (`output.configs`) of the first run.

### Deterministic runs (macOS)

The tuning (`GMRFLib_ddot_tune`, `GMRFLib_dscale_tune`,
`GMRFLib_daxpy_tune` and the sort cut-offs, run unconditionally at start-up in
`inla.c`) is the only source of run-to-run differences under the protocol
above. `deterministic/` holds a constant clock that makes it take the same
branch in every run, so that reruns agree bit for bit. Build it once:

```sh
cc -O2 -dynamiclib -o test/reference/deterministic/libfakeclock.dylib test/reference/deterministic/fakeclock.c
```

`golden_inla()` (through `R/golden_io.R`) then runs R-INLA through
`deterministic/inla.run`, the inla binary of the reference setup with the
clock preloaded (`deterministic/use_deterministic.R`); another wrapper can
be named with `INLA_DETERMINISTIC_RUN`. Without the dylib it runs R-INLA
as before. The R vignettes run each build's program through a wrapper of
the same kind, named by `INLA_CALL` and `INLA_FORK_CALL` (see
`vignettes/STYLE.md`).

The cut-offs then take their defaults, which a timed run need not choose:
such a run is one of R-INLA's possible results, not a typical one. Where a
posterior is flat, R-INLA's runs differ by much more than `rerun_noise`
suggests (θ* of a Weibull frailty model by up to 5e-3 between timed runs,
and by 0.01 from the deterministic run).

`deterministic/tracehook.c` instruments the same binary for parity work: it
prints what R-INLA computes but does not report (the line search's values
and interpolation, the Newton iterations and the Hessian's stencil at full
precision) and can dump the inputs and outputs of its ArmPL kernels and
libamath's `exp` during one Newton iteration, which locates the first
operation whose bits differ from the port's. Its header gives the build
command, the environment variables and the addresses it assumes (those of
the reference build); insert it after the clock in a copy of `inla.run`.

### inlabru goldens

The inlabru goldens (`R/bru*.R`, `R/lgcp*.R`) pass the same protocol
through `bru()`'s options. inlabru computes in R: its linearisation, line
search and mappers use R's `^`, R's nmath and the C library's `exp` and
`log`. So R is part of the reference along with R-INLA:

* R 4.6.2 (CRAN, macOS arm64);
* inlabru 2.15.0.9007 and fmesher 0.8.0.9005 with the fixes of their forks
  (below), Matrix 1.7.6;
* INLA 26.11.21.

INLACompat reproduces these goldens bit for bit for this stack (see the
"Parity with inlabru" section of the inlabru guide), the LGCP and
aggregation goldens included, as it does vignettes 06, 07 and 19 against
their R companions' results with the fixed builds (`R/results_fixes.json`;
see vignettes/README.md). bru_copy is the exception (R-INLA puts
copies in the VB correction; build_inla/bru_stack_assessment.md, §4). Regenerate them only
with the same versions, which `output.bru.inlabru` records. The checkout
running R needs the constant clock (`deterministic/libfakeclock.dylib`), or
the runs are timed and not reproducible.

### PROJ (the CRS goldens)

`R/fm_crs.R` records fmesher's coordinate reference systems and
transformations with sf 1.1.0 on PROJ 9.5.1; the tests transform with
Proj.jl's PROJ (PROJ_jll), through the package's extension `INLAProjExt`.
Their numbers agree bit for bit across PROJ releases as long as PROJ's
operations and its EPSG database's datum transformations do, which a minor
release may change. So the test target pins PROJ_jll to the minor release
the goldens were last checked with (`Project.toml`: `PROJ_jll = "~902.900"`,
PROJ 9.9, in `[compat]` with PROJ_jll among `[extras]`); users of the
package are not pinned. To move the pin, change the compat entry, run
`test/spde/test_crs.jl` and, if a transformation's check fails,
regenerate the goldens with an sf built on the same PROJ release (or keep
the pin).

### R-INLA with Julia's Rmath (`INLA_REFERENCE_BINARY`)

The official inla binary links R's nmath statically, and its quantiles,
distribution functions and Bessel and Γ functions differ from Rmath_jll's
(which INLACompat calls through Rmath.jl) in the last bits for a few percent
of arguments. `build_inla/build.sh` builds R-INLA 26.11.21 from source as the
official binary was built (the same GCC 16.2.0, flags, libraries and link),
but with Rmath from Rmath_jll, and installs it beside the official bundle as
`inla-bin/Version_26.11.21-rmathjl`; `build_inla/NOTES.md` has the recipe
and its verification. The golden scripts use it with

```sh
INLA_REFERENCE_BINARY=rmathjl Rscript test/reference/R/<name>.R
```

(`fixes`, the default, is R-INLA with the fixes, below; `official` the setup
script's binary and R package; a path names another `inla.run`). Its
goldens record `"binary": "rmathjl"` under `reference`. It
computes exactly what the official binary computes except inside Rmath, so
goldens that do not reach Rmath are the same with either; the 16 that do
(listed in `build_inla/NOTES.md`) are generated with it, which takes Rmath's
last bits out of the tests that use them. `INLA_GOLDEN_DIR` writes the
golden files to another directory, and `build_inla/run_goldens.sh` and
`build_inla/compare_goldens.py` run scripts with either binary and compare
the results.

### R-INLA with the fixes (the reference)

The R-INLA bugs that the package fixes under both numerics (`docs/src/design.md`,
"Upstream bugs") are
fixed in the `fixes` branch of https://github.com/ecorecipes/r-inla, which
`build_inla/NOTES.md` ("R-INLA with the fixes") builds as the official
program is built, as `inla-bin/Version_26.11.21-fixes`, with its R package in
`Rlib-fixes` (`INLA_FIXES_RLIB`). That program is the goldens' reference:
`golden_io.R` runs it with its R package by default
(`INLA_REFERENCE_BINARY=fixes`; the goldens record `"binary": "fixes"` under
`reference`), and for the models those bugs do not touch it gives the
official program's results bit for bit. So the tests compare the package
with R-INLA as it is, without emulating R-INLA's bugs; `test/rinla_bugs.jl`
keeps only what a test still needs, each with its reason: the official macOS
program's reading of the default `cmin = -Inf`, for
`compat_control_inla_cmin_default`, the one golden of the official program
(which `compat_control_inla.R` writes only with
`INLA_REFERENCE_BINARY=official`, and the others only without), and R's own
`contr.poly`. Until commit 435a645 the goldens were the official program's,
with those bugs emulated in the tests; `build_inla/NOTES.md` lists the
goldens the fixes changed, by fix. `build_inla/run_goldens.sh fixes <dir>`
writes a full set into `<dir>`, and `build_inla/compare_goldens.py` compares
it with the committed one (after a new build of `fixes`, for instance).
Another build of the fixes, such as one being tested or instrumented, runs by
its own path with the same R package: `INLA_FIXES_CALL=<its inla.run>` with
`INLA_REFERENCE_BINARY=fixes`. Other work (the vignettes) runs
`Version_26.11.21-fixes` too, so such builds are not installed under that
name.

### fmesher and inlabru with the fixes (`FMESHER_REFERENCE`)

fmesher's and inlabru's bugs are fixed the same way (since 2 December
2026): the goldens come from the forks' fixed builds, and
`INLACompat` follows them. `build_fmesher/build.sh` installs fmesher from the
`reference` branch of https://github.com/ecorecipes/fmesher (its `fixes`
without the fixes of reports 006 and 016, which make the geometric
predicates exact and the Delaunay test scale-free: default meshes keep
fmesher's in-circle tolerance) and inlabru from the `fixes` branch of
https://github.com/ecorecipes/inlabru into `Rlib-fmesher-fixes` beside the
reference setup, with a `BUILDS.txt` naming the commits. `golden_io.R` loads
them by default (`FMESHER_REFERENCE=fixes`, recorded as `reference.fmesher`
in the goldens; `official` keeps the setup script's packages), over the
inla program's switch above. Two more builds of fmesher alone give the
goldens of the predicates' fixes, which their scripts select
(`FMESHER_FIXES_BUILD`): all of `fixes` for `exact_predicates = true`
(`fm_mesh_2d_exact_predicates`, `Rlib-fmesher-fixes-all`) and `reference`
with 006 for `ExactNumerics`' exact predicates (`fmesher_rcdt_exactinit`,
`Rlib-fmesher-exactinit`). Until the tag `official-fmesher-inlabru-final`
the goldens were the official packages', with fmesher's bugs reproduced
under `INLACompat`; `build_fmesher/NOTES.md` lists the goldens the fixes
changed, by fix.

### Checking regenerated goldens against the tests

`build_inla/probe_tests.jl` runs the test suite as `Pkg.test` does, or chosen
test files, and keeps every result: for each comparison the difference it
found and the tolerance it allowed, and for each test set the goldens it
loaded. Run in a copy of the package root whose `test/` holds regenerated
goldens, and once in the original, it shows what a regeneration does to the
tests; `build_inla/golden_refresh.py` compares the regenerated goldens with
the committed ones and tabulates the two runs by golden. The refresh of
2026-11-28 made every committed golden the deterministic output of its
script, except seven whose tests fail with the new version and
`ccd_designs`, which no script writes. `build_inla/golden_refresh.md`
records it.

### Tracing where the port and R-INLA part

`build_inla/diagnosis/build_trace.sh` builds R-INLA with trace hooks
(`inla-bin/Version_26.11.21-trace`). Its traced runs reproduce the
deterministic goldens bit for bit, and with `INLA_DIAG_TRACE=<file>` they
write every optimiser evaluation, Laplace approximation and Newton step.
`build_inla/diagnosis/porttrace.jl` writes the same lines from the port, and
`cmptrace.py` finds the first quantity that differs.
`build_inla/failures.md` uses them to diagnose the seven goldens the refresh
kept. `build_inla/diagnosis/bru_stack/capture.R` records every R-INLA run of
an inlabru fit (its stack, controls and results), and the scripts beside it
refit those runs in the port; `build_inla/bru_stack_assessment.md` uses them
to assess fitting inlabru models in inlabru's own representation.

## Platforms

The goldens are made on macOS arm64, the reference platform, where the port
reproduces the arithmetic of R-INLA's, fmesher's, R's and PROJ's builds bit
for bit, down to the C maths library they call
(`src/numerics/system_libm.jl`: Apple's libm on macOS, glibc's on Linux,
openlibm on Windows) and the fused multiply-adds of their arm64 builds.
Elsewhere the last bits differ: other libms round otherwise, PROJ is built
against them, and BLAS kernels and SIMD reductions differ on x86-64. So do,
now and then, the discrete outcomes that rest on those bits: which diagonal
splits a co-circular quadrilateral, where a mesh refinement stops, which of
two triangles holds a point on their common edge, and the path of a θ
optimiser over a flat posterior. The suite (`test/golden.jl`) therefore

* compares bit for bit on the reference platform only, `REFERENCE_PLATFORM`
  (`Sys.isapple() && Sys.ARCH === :aarch64`), where every exact check runs;
* elsewhere compares floating-point outputs within a tolerance suited to
  each quantity: `platform_equal(a, b; rtol, atol)` is `a == b` (or the
  given `exact` comparison) on the reference platform and `close_values`
  elsewhere (the same shape and non-finite entries, the finite ones within
  `atol + rtol` times the golden's largest entry), and `platform_tol(tol)`
  is zero on the reference platform and `tol` elsewhere;
* elsewhere widens by `platform_tol` the standalone run's tolerances,
  measured on the reference platform, where a flat posterior's θ̂ moves
  with the last bits (the joint models `cv_cs` and `multi`), to three times
  the largest gaps measured on GitHub's runners (`-f parity_log=true`,
  `.github/workflows/README.md`); a comparison beyond its tolerance reports
  its gap;
* elsewhere checks the discrete outputs that the last bits can change by
  their invariants: `platform_same_mesh` asks of a mesh that it be a valid
  triangulation (counter-clockwise triangles, each edge in two at most,
  every vertex used), (constrained) Delaunay to rounding, with the golden
  mesh's Euler characteristic, area and boundary length (relative 1e-9), as
  many vertices within 10%, and a smallest angle and longest edge within 1°
  and 5% of the golden's. Its vertices are not compared, as the point where
  a refinement splits an encroached segment, a power-of-two fraction of its
  length, can move along it with the last bits of that length.
  `close_segments` compares boundary and interior segments by their end
  points or, where they are split otherwise, each group's length and their
  number within 10%; a refinement that cannot finish is checked to stop;
* fixes in the code what is a portability bug rather than rounding (paths,
  separators, line endings, integer widths, locale, temporary files).

`INLA_TEST_REFERENCE_PLATFORM=false` runs the other platforms' comparisons
on the reference platform, which checks the invariants on every golden mesh.
CI runs the suite without the companion on Linux and Windows too
(`.github/workflows/README.md`).

## Format

JSON written with `jsonlite::toJSON(digits = I(17))`, which round-trips
doubles exactly (`selftest.json` checks this bit for bit). Non-finite values
are the strings `"NA"`, `"NaN"`, `"Inf"` and `"-Inf"`. Matrices are stored
column-major as `{nrow, ncol, data}`, and sparse matrices as 1-based triplets
`{nrow, ncol, i, j, x, upper}`, where `upper = true` marks R-INLA config
matrices that store only the upper triangle. `test/golden.jl` loads all of
these.
