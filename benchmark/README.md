# Benchmarks: IntegratedNestedLaplaceApproximation.jl and R-INLA

How long the Julia package takes to fit fifteen models, against R-INLA on
the same models, data and machine. Each model is written in R and in Julia
as the [vignettes](../vignettes) write it (`models.R` and `models.jl`, model
for model), and every fit is checked to be the same fit on both sides
([Agreement](#agreement)).

In short, on one Apple M1 Max shared with other work:

* **Warm fits of small and medium models (up to about 1,000 latent nodes):
  Julia.** `INLACompat()`, R-INLA's own algorithm, is faster than R-INLA on
  one thread on 11 of these 12 models, by 1.7 to 135 times, mostly because
  R-INLA spends about 0.8 s per fit writing its model to files, starting its
  program and reading the results back; on the twelfth, `parana`, it takes
  as long (R-INLA 0.91 times its time). The default numerics are 1.1 to 9
  times slower than `INLACompat()` on one thread (but on `glm_1e5`), as they
  summarise every marginal exactly (moments, mode, quantiles and divergence
  by adaptive quadrature), which threads speed up 1.6 to 4.3 times.
* **Large models: R-INLA**, by 2 to 9 times on one thread and 1.5 to 2.5
  times on all of them: the space–time SPDE model (7,392 observations) and a
  Poisson model with an iid effect per observation at n = 10⁴ and 10⁵. The
  profiles find where Julia's time goes ([below](#where-julias-time-goes)),
  including a quadratic loop in `INLACompat()`'s VB correction that a
  one-line change removes.
* **The first fit in a fresh session: R-INLA, always.** Julia's first fit
  compiles code: 7 to 40 s with the default numerics, 25 to 67 s with
  `INLACompat()`, against R-INLA's 2 to 9 s (glm_1e5 aside).

## The models

| model | data | likelihood | latent model | n |
|---|---|---|---|---:|
| `seeds` | `vignettes/12_glmm_binomial/seeds.csv` (R-INLA's `Seeds`) | binomial | iid plates | 21 |
| `epil` | `vignettes/04_posterior_marginals/epil.csv` (R-INLA's `Epil`) | Poisson | two iid effects, PC priors | 236 |
| `scotland` | `vignettes/23_quantile_regression/scotland*.csv` (R-INLA's `Scotland`, lip cancer) | Poisson | BYM2 | 56 |
| `germany` | `vignettes/44_disease_mapping/germany*.csv` (R-INLA's `Germany`) | Poisson | BYM2 (PC priors) + linear covariate | 544 |
| `germany_rw2` | the same | Poisson | BYM2 (PC priors) + scaled RW2 of the covariate | 544 |
| `rw2` | simulated (`generate_data.jl`) | Gaussian | RW2 | 1,000 |
| `ar1` | simulated | Gaussian | AR(1) | 1,000 |
| `spdetoy` | `vignettes/52_spde_intro/spdetoy.csv` (R-INLA's `SPDEtoy`) | Gaussian | SPDE (PC Matérn), 487 nodes | 200 |
| `parana` | `vignettes/55_geostat_rainfall/parana_rain.csv` (R-INLA's `PRprec`, January) | Gamma | SPDE (PC Matérn), 965 nodes + linear covariate | 616 |
| `spacetime` | `vignettes/57_spacetime_spde/spacetime.csv` (simulated at Paraná's gauges) | Gaussian | SPDE (187 nodes) × AR(1) over 12 days | 7,392 |
| `kidney_weibull` | `vignettes/38_frailty_recurrent/kidney.csv` (R-INLA's `Kidney`) | Weibull survival | iid frailty | 76 |
| `kidney_cox` | the same | Cox (Poisson expansion, 15 intervals) | iid frailty, RW1 baseline hazard | 76 |
| `glm_1e4` | simulated | Poisson | iid per observation | 10,000 |
| `glm_1e5` | simulated | Poisson | iid per observation | 100,000 |
| `lgcp` | `vignettes/72_lgcp_dual_mesh/points.csv` (simulated) | inlabru's `lgcp` | SPDE (PC Matérn), 496 nodes | 189 points |

The data are the vignettes' committed CSV files (R-INLA's datasets, under
its MIT licence, or simulated) and three simulated sets that
`generate_data.jl` writes with a fixed seed (StableRNGs). The SPDE models'
meshes are built once with fmesher as the vignettes build them (`meshes.R`),
and both sides fit on that mesh: R loads it, Julia imports its vertices and
triangles (`TriangleMesh(loc, tv)`). Both engines compute what `inla`
computes by default: the marginals of the fixed effects, the random effects
and the hyperparameters, the summaries of the linear predictor and the
fitted values, and the marginal likelihood; no DIC, WAIC or CPO. In the
tables, `latent` counts the random effects' nodes and the fixed effects
(R-INLA's latent field without the linear predictor; the same on both sides)
and `θ` the hyperparameters.

## Engines and settings

* **R-INLA 26.11.21**, its official build (the R package and its program,
  build tag `26.11.21+5972dd5`), with fmesher 0.8.0.9005 and inlabru
  2.15.0.9007, in two settings:
  * **(a)** the vignettes' parity settings, `inla.setOption(num.threads =
    "1:1", smtp = "taucs", internal.opt = FALSE)`;
  * **(b)** R-INLA's defaults (all its threads, `num.threads = "10:1"` on
    this machine, and `internal.opt = TRUE`) but `smtp = "taucs"`, since
    sTiles' evaluation licence has expired.
* **IntegratedNestedLaplaceApproximation.jl 0.2.0** (commit 2cdc052) with
  * its **default** numerics, `ExactNumerics()`, and
  * **`INLACompat()`**, R-INLA's algorithm and arithmetic, with the
    companion INLACompatGPL 0.1.0 loaded.

  The package runs threads in two places: the latent marginals at the
  integration design's points (a task per point) and the summary tables (a
  task per row); BLAS stays on one thread inside a fit. Each Julia
  configuration is timed on one thread (`julia -t 1`, beside R-INLA (a)) and
  on all of them (`julia -t auto`, 8 threads here, beside R-INLA (b)).

## Timing

* **Julia**: each model, numerics and thread count in a fresh process
  (`run_julia.jl`). `using IntegratedNestedLaplaceApproximation` (and `using
  INLACompatGPL`) is timed first; the data and the model's inputs (graphs,
  meshes, stacks) are then built untimed, and the first fit is timed. The
  **first fit** in the tables is their sum, a fresh session's time to its
  first result, the package's precompiled code included and its
  precompilation (once per installation) not. Then five fits are timed, each
  after a full garbage collection; the **warm** time is their median.
* **R**: each model and setting in a fresh R process (`run_r.R`):
  `library(INLA)` is timed, one fit warms up (with the load, the **first
  fit**), then five fits are timed with `system.time(inla(...))`, elapsed,
  their median the warm time. This includes R-INLA's writing of its input
  files, the launch of its program and the reading of its results, part of
  its real cost. R-INLA's own breakdown of each fit (`cpu.used`) is recorded
  too.
* `run_all.sh` runs a model's six configurations one after another, one
  process at a time, and records the 1-minute load average before and after
  each.

## The machine, and its load

An Apple M1 Max (8 performance and 2 efficiency cores, 64 GB), macOS 27.2.1,
Julia 1.12.7, R 4.6.2 (`results/machine.txt`). The machine was shared with
other work: its 1-minute load average ranged from 9 to 96 during the runs
(174 runs, 2026-12-07, 17:25 to 21:15), so every figure here is slower than
on an idle machine, and R-INLA's fits, which launch a process and write and
read files, spread more than Julia's (up to 8 times between the fastest and
the slowest of five in the first pass, against 1.5 at most for Julia's fits
but its fastest, of a few milliseconds, at 2.1). Every model was therefore
run twice, all six configurations together (once for `glm_1e5`, whose spread
was small), and the tables show each configuration's faster run; in the
second pass the load was 9 to 42 and R-INLA's spread 1.7 at most. All the
runs are in `results/timings.csv` (each run's five times in `times`), and
`results/summary.md` adds the spreads and the load averages.

## Results

Warm fits, median seconds, with Julia on one thread; the ratios are R-INLA
(a)'s time over Julia's (above 1, Julia is faster):

| model | n | latent | θ | R (a) | R (b) | Julia default | Julia INLACompat | Julia default, first fit | R (a) / Julia default | R (a) / Julia INLACompat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seeds | 21 | 25 | 1 | 0.862 | 0.854 | 0.043 | 0.006 | 8.30 | 20 | 135 |
| epil | 236 | 301 | 2 | 1.25 | 1.14 | 1.01 | 0.223 | 7.40 | 1.2 | 5.6 |
| scotland | 56 | 114 | 2 | 2.23 | 2.45 | 0.374 | 0.206 | 11.98 | 6.0 | 11 |
| germany | 544 | 1090 | 2 | 2.06 | 1.95 | 2.49 | 0.760 | 11.87 | 0.83 | 2.7 |
| germany_rw2 | 544 | 1174 | 3 | 2.24 | 2.08 | 1.86 | 1.29 | 12.91 | 1.2 | 1.7 |
| rw2 | 1000 | 1001 | 2 | 1.08 | 1.03 | 3.01 | 0.378 | 10.42 | 0.36 | 2.9 |
| ar1 | 1000 | 1001 | 3 | 0.939 | 0.902 | 1.88 | 0.322 | 10.38 | 0.50 | 2.9 |
| spdetoy | 200 | 488 | 3 | 1.29 | 1.46 | 1.28 | 0.593 | 8.94 | 1.0 | 2.2 |
| parana | 616 | 967 | 3 | 2.35 | 2.19 | 4.30 | 2.58 | 14.80 | 0.55 | 0.91 |
| spacetime | 7392 | 2247 | 4 | 6.52 | 3.41 | 23.94 | 21.15 | 39.60 | 0.27 | 0.31 |
| kidney_weibull | 76 | 44 | 2 | 1.02 | 1.00 | 0.287 | 0.046 | 9.77 | 3.6 | 22 |
| kidney_cox | 76 | 60 | 2 | 1.02 | 1.01 | 0.966 | 0.104 | 9.19 | 1.1 | 9.8 |
| glm_1e4 | 10000 | 10002 | 1 | 2.14 | 1.86 | 14.18 | 4.60 | 21.71 | 0.15 | 0.47 |
| glm_1e5 | 100000 | 100002 | 1 | 17.38 | 18.08 | 155 | 199 | 152 | 0.11 | 0.09 |
| lgcp | 189 | 497 | 2 | 1.91 | 1.82 | 2.60 | 1.01 | 15.91 | 0.73 | 1.9 |

All threads: R-INLA (b) and Julia with `-t auto`, warm fits, median seconds;
the ratios are R-INLA (b)'s time over Julia's, and Julia's speed-up over one
thread:

| model | R (b) | Julia default | Julia INLACompat | R (b) / Julia default | R (b) / Julia INLACompat | Julia default, 1 thread / all | Julia INLACompat, 1 thread / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| seeds | 0.854 | 0.027 | 0.007 | 32 | 116 | 1.6 | 0.87 |
| epil | 1.14 | 0.372 | 0.168 | 3.1 | 6.8 | 2.7 | 1.3 |
| scotland | 2.45 | 0.132 | 0.199 | 19 | 12 | 2.8 | 1.0 |
| germany | 1.95 | 0.791 | 0.699 | 2.5 | 2.8 | 3.2 | 1.1 |
| germany_rw2 | 2.08 | 0.697 | 1.48 | 3.0 | 1.4 | 2.7 | 0.87 |
| rw2 | 1.03 | 0.703 | 0.382 | 1.5 | 2.7 | 4.3 | 0.99 |
| ar1 | 0.902 | 0.507 | 0.340 | 1.8 | 2.7 | 3.7 | 0.95 |
| spdetoy | 1.46 | 0.503 | 0.661 | 2.9 | 2.2 | 2.6 | 0.90 |
| parana | 2.19 | 1.47 | 2.09 | 1.5 | 1.0 | 2.9 | 1.2 |
| spacetime | 3.41 | 7.95 | 17.71 | 0.43 | 0.19 | 3.0 | 1.2 |
| kidney_weibull | 1.00 | 0.141 | 0.039 | 7.1 | 26 | 2.0 | 1.2 |
| kidney_cox | 1.01 | 0.319 | 0.076 | 3.2 | 13 | 3.0 | 1.4 |
| glm_1e4 | 1.86 | 4.34 | 2.81 | 0.43 | 0.66 | 3.3 | 1.6 |
| glm_1e5 | 18.08 | 44.76 | 80.67 | 0.40 | 0.22 | 3.5 | 2.5 |
| lgcp | 1.82 | 1.11 | 0.919 | 1.6 | 2.0 | 2.3 | 1.1 |

The first fit in a fresh session (package load and first fit), seconds:

| model | R-INLA (a) | Julia default | Julia INLACompat | of which loading: R-INLA, Julia default, Julia INLACompat |
|---|---:|---:|---:|---|
| seeds | 1.95 | 8.30 | 26.87 | 0.798, 3.21, 3.48 |
| epil | 2.39 | 7.40 | 25.80 | 0.730, 3.08, 3.50 |
| scotland | 4.14 | 11.98 | 30.24 | 0.825, 6.18, 4.36 |
| germany | 3.28 | 11.87 | 30.32 | 0.838, 3.69, 5.08 |
| germany_rw2 | 3.66 | 12.91 | 31.49 | 0.890, 4.37, 4.88 |
| rw2 | 2.35 | 10.42 | 25.62 | 0.792, 4.83, 4.47 |
| ar1 | 2.25 | 10.38 | 24.98 | 0.913, 3.25, 3.55 |
| spdetoy | 2.23 | 8.94 | 25.66 | 0.770, 3.32, 3.55 |
| parana | 3.05 | 14.80 | 29.28 | 0.746, 3.51, 3.64 |
| spacetime | 8.57 | 39.60 | 67.19 | 1.52, 5.53, 7.32 |
| kidney_weibull | 2.04 | 9.77 | 25.79 | 0.779, 3.38, 3.25 |
| kidney_cox | 2.00 | 9.19 | 27.85 | 0.767, 3.47, 3.59 |
| glm_1e4 | 3.28 | 21.71 | 33.83 | 0.926, 4.47, 5.07 |
| glm_1e5 | 18.39 | 152 | 225 | 1.55, 6.37, 7.67 |
| lgcp | 3.09 | 15.91 | 37.57 | 0.753, 4.00, 5.34 |

R-INLA's breakdown of its warm fits (`cpu.used`, median seconds, setting
(a)): R's work before its program runs (`Pre`), the program (`Running`) and
R's reading of its results (`Post`):

| model | Pre (R) | Running (inla program) | Post (R) | elapsed |
|---|---:|---:|---:|---:|
| seeds | 0.443 | 0.310 | 0.033 | 0.862 |
| epil | 0.549 | 0.506 | 0.044 | 1.25 |
| scotland | 1.56 | 0.449 | 0.068 | 2.23 |
| germany | 1.23 | 0.707 | 0.035 | 2.06 |
| germany_rw2 | 1.20 | 0.907 | 0.045 | 2.24 |
| rw2 | 0.481 | 0.454 | 0.029 | 1.08 |
| ar1 | 0.482 | 0.373 | 0.034 | 0.939 |
| spdetoy | 0.620 | 0.548 | 0.033 | 1.29 |
| parana | 0.880 | 1.27 | 0.037 | 2.35 |
| spacetime | 0.715 | 5.63 | 0.071 | 6.52 |
| kidney_weibull | 0.514 | 0.375 | 0.046 | 1.02 |
| kidney_cox | 0.452 | 0.374 | 0.039 | 1.02 |
| glm_1e4 | 0.430 | 1.46 | 0.104 | 2.14 |
| glm_1e5 | 1.23 | 14.84 | 1.11 | 17.38 |
| lgcp | 0.657 | 0.855 | 0.075 | 1.91 |

## Agreement

Against R-INLA (a): the largest gap between the fixed effects' posterior
means, in R-INLA's posterior standard deviations, and the difference of the
log marginal likelihoods (the integration estimate), flagged beyond 0.05 sd
or 1:

| model | R (b) | Julia default | Julia INLACompat | flag |
|---|---|---|---|---|
| seeds | 0.000 sd, -0.000 | 0.000 sd, -0.310 | 0.000 sd, -0.000 |  |
| epil | 0.000 sd, -0.000 | 0.000 sd, +0.443 | 0.000 sd, +0.000 |  |
| scotland | 0.000 sd, +0.000 | 0.002 sd, -50.292 | 0.000 sd, -50.542 | mlik |
| germany | 0.000 sd, -0.001 | 0.012 sd, -498.647 | 0.012 sd, -498.984 | mlik |
| germany_rw2 | 0.000 sd, -0.000 | 0.002 sd, -497.793 | 0.000 sd, -498.984 | mlik |
| rw2 | 0.000 sd, -0.000 | 0.000 sd, +0.444 | 0.000 sd, -0.000 |  |
| ar1 | 0.000 sd, +0.000 | 0.000 sd, +1.296 | 0.000 sd, +0.000 | mlik |
| spdetoy | 0.001 sd, +0.002 | 0.000 sd, +1.304 | 0.000 sd, +0.000 | mlik |
| parana | 0.001 sd, -0.001 | 0.086 sd, +1.298 | 0.085 sd, -0.000 | fixed, mlik |
| spacetime | 0.000 sd, +0.004 | 0.000 sd, +2.219 | 0.000 sd, -0.000 | mlik |
| kidney_weibull | 0.001 sd, +0.002 | 0.001 sd, -2.863 | 0.000 sd, -3.390 | mlik |
| kidney_cox | 0.000 sd, -0.000 | 0.000 sd, +0.644 | 0.000 sd, +0.000 |  |
| glm_1e4 | 0.001 sd, -0.001 | 0.007 sd, -0.390 | 0.000 sd, -0.000 |  |
| glm_1e5 | 0.002 sd, -0.001 | 0.004 sd, -0.377 | 0.004 sd, +0.007 |  |
| lgcp | 0.000 sd, +0.000 | 0.001 sd, +0.451 | 0.000 sd, +0.000 |  |

Every fit agrees in its fixed effects within 0.012 posterior sds but
`parana`'s, and every flag has a known cause, documented in the vignettes
that fit these models with both R-INLA's official build and the forked build
that carries the fixes of the R-INLA bugs that the package fixes ([upstream
fixes](../docs/src/upstream_fixes.md)); `INLACompat()` reproduces the forked
build:

* `scotland`, `germany`, `germany_rw2`: R-INLA's normalising constant of the
  BYM2 model leaves out (n − 1) log(2π)/2 (R-INLA bug 036), 50.5 for
  Scotland's 56 districts and 499 for Germany's 544 (vignettes 23 and 44).
* `parana`, and `germany`'s 0.012 sd: R-INLA's VB correction of the means
  adds `FLT_EPSILON` to its matrix in the units of the nodes' variances, so
  it damps the correction of a coefficient whose covariate has a large scale
  (bug 122): the distance to the coast in kilometres is 0.085 sd off, where
  the forked build and both Julia numerics agree (vignettes 55 and 44).
* `kidney_weibull`: R-INLA's PC prior on the Weibull shape adds λ where its
  log density has log λ (bug 029): λ − log λ = 3.39 for λ = 5 (vignette 38).
* The default numerics' log marginal likelihoods differ from
  `INLACompat()`'s, and so from R-INLA's beyond those bugs, by −0.4 to +2.2:
  R-INLA's integration estimate carries offsets that depend on its design
  (+0.39 for one hyperparameter, for example), which `INLACompat()`
  reproduces and the default numerics, a quadrature exact for split-Gaussian
  posteriors, do not ([numerics](../docs/src/guide/numerics.md)).

Beyond those bugs, `glm_1e5` is the one model whose `INLACompat()` fit
differs from R-INLA's at the printed precision (0.004 sd, and 0.007 in the
log marginal likelihood). There both engines abandon the VB correction at
some of the design's points (R-INLA: "max_correction = 25.00 >= 25.00,
'vb.correction' is aborted"); this benchmark did not look further.

## Where each engine wins, and why

**Small and medium models: Julia.** R-INLA's fit has a fixed cost: its R
code writes the model to files and starts its program, which reads them, and
R reads the results back. For the smallest models that is about 0.8 s
(`seeds`: 0.44 s in R before the program and 0.31 s in the program, where
the same algorithm takes 6 ms in Julia), and with BYM2 R-INLA's R code also
tabulates the PC prior of φ from the graph (its eigenvalues, and the scaled
model's marginal variances through another run of its program, `inla.qinv`):
1.2 to 1.6 s before its program starts. Julia fits in its own process:
`INLACompat()`, the same algorithm, takes 6 ms for `seeds`, 46 ms for
`kidney_weibull` and 0.2 s for `epil` and `scotland`, and is faster than
R-INLA (a) on 11 of the 15 models, by 1.7 to 135 times, on one thread.

**`INLACompat()` against the default numerics.** The default numerics are
1.1 to 9 times slower than `INLACompat()` on one thread (`spacetime` 1.1,
`parana` 1.7, `seeds` 7, `kidney_cox` 9; `glm_1e5` aside, below). They
summarise each marginal exactly from its Gaussian mixture: its moments by
adaptive quadrature, its mode by maximisation, its quantiles by root finding
and the symmetric Kullback–Leibler divergence of the `kld` column by two
more quadratures, where R-INLA and `INLACompat()` read them off a spline of
the density on a fixed grid. The summaries take 70 to 79% of the default
numerics' time in every model profiled, half or more of that (51 to 72%) the
`kld` column. They are threaded, a task per row: on 8 threads the default
numerics run 1.6 to 4.3 times faster, and beat R-INLA (b) on 12 of the 15
models.

**Large models: R-INLA.** On `spacetime`, `glm_1e4` and `glm_1e5` R-INLA is
2 to 9 times faster than Julia's faster numerics on one thread, and 1.5 to
2.5 times on all. Its program is compiled C, TAUCS's supernodal Cholesky
factorisation on the ARM Performance Libraries' BLAS (and OpenMP threads in
(b)), and its per-fit overhead no longer matters. Julia's time goes to
different places in each numerics.

### Where Julia's time goes

Profiles of one warm fit on one thread (`profile.jl`; each sample assigned
to the stage of the fit it falls in; `results/profiles.md`):

| model, numerics | fit (s) | allocated | GC | θ posterior | VB correction | summaries | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| glm_1e5, default | 144 | 108 GiB | 13% | 7% | 11% | 74% | 8% |
| glm_1e5, INLACompat | 208 | 34 GiB | 6% | 12% | 83% | 2% | 4% |
| glm_1e4, default | 13.8 | 12 GiB | 13% | 6% | 13% | 75% | 6% |
| glm_1e4, INLACompat | 4.3 | 3.2 GiB | 16% | 36% | 43% | 8% | 13% |
| spacetime, default | 25.5 | 23 GiB | 13% | 8% | 0% | 79% | 13% |
| spacetime, INLACompat | 22.8 | 31 GiB | 28% | 77% | 0% | 0% | 23% |
| kidney_weibull, default | 0.28 | 0.3 GiB | 6% | 13% | 9% | 70% | 7% |

("other" includes the latent marginals outside the VB correction: 5% and 12%
in `spacetime`.)

* **`INLACompat()`'s VB correction is quadratic in the number of
  observations.** Its loop over the observations (`compat_vb_mean`,
  `src/inference/compat_latent.jl`) calls `observation_scales(model, full,
  b)` for every observation, and that scans the whole block (`any(>(0),
  block.lp_scale)`) each time: 80% of the `glm_1e5` fit is that scan
  (`iterate` and `getindex` of `array.jl`), which is why `INLACompat()` goes
  from 4.6 s at n = 10⁴ to 199 s at n = 10⁵. Computing the scales once per
  block, as the Newton iterations do, removes it, and should bring `glm_1e5`
  near 40 s.
* **The default numerics' summaries** are 70 to 79% of their time, as above;
  for `glm_1e5` that is some 3 × 10⁵ marginals to summarise (the latent
  field's, the linear predictor's and the fitted values') and 108 GiB of
  allocation. Of the fit, 5 to 12% recomputes Gauss–Hermite rules on every
  call (`golub_welsch_hermite`: a LAPACK eigenvalue problem, `dsterf`, and
  `orthonormal_hermite`), which a cache of the rule per number of points
  would save.
* **`INLACompat()`'s θ posterior in `spacetime`** (77%) is the port of
  TAUCS's supernodal Cholesky factorisation, one per Laplace approximation
  of R-INLA's optimiser path: it allocates each front afresh (28% of the
  time in garbage collection) and runs ports of the dense kernels of
  R-INLA's ARM Performance Libraries build, written to reproduce their
  rounding rather than for speed.

**The first fit: R-INLA.** Julia compiles what the package's precompiled
code does not cover on the first fit in a session: loading takes 3 to 8 s,
and compilation about 3 to 10 s more with the default numerics and 20 to 40
s with `INLACompat()`, whose code paths and the companion's the package's
precompilation workload hardly covers (`seeds`: 27 s to a fit that then
takes 6 ms). R-INLA loads in about a second and its first fit costs about
what the others do, so a session that fits one small model once is faster in
R; from the second fit on, Julia is ahead on the small and medium models.

**Threads.** R-INLA's own threads (b) leave the small models at their fixed
cost and halve `spacetime` (6.5 to 3.4 s), but not `glm_1e5`. Julia's
threads speed up the default numerics 1.6 to 4.3 times (their summaries and
latent marginals), `INLACompat()` little beyond the `glm` models (its time
is in the serial optimiser path and the factorisations), and on 8 threads
the default numerics overtake `INLACompat()` on six models (`scotland`,
`germany_rw2`, `spdetoy`, `parana`, `spacetime` and `glm_1e5`).

## Running the benchmark

```bash
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark benchmark/generate_data.jl
Rscript benchmark/meshes.R
benchmark/run_all.sh                       # or: benchmark/run_all.sh seeds epil
julia --project=benchmark benchmark/summarise.jl
julia --project=benchmark -t 1 benchmark/profile.jl default glm_1e5
```

R-INLA, fmesher and inlabru come from R's library path (`R_LIBS`), and
R-INLA's program from `INLA_CALL` if that is set. `BENCHMARK_REPS` sets the
number of timed fits (5), `BENCHMARK_RESULTS` the results' directory, and
`BENCHMARK_MAX_LOAD` makes each run wait (up to `BENCHMARK_MAX_WAIT`
seconds, 900) for the 1-minute load average to fall below it (40, then 30,
for these results). A model's block run again appends its rows, and
`summarise.jl` takes each configuration's fastest run. Each run's output
goes to `results/logs/` (not checked in).
