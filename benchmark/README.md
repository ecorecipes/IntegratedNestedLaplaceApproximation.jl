# Benchmarks: IntegratedNestedLaplaceApproximation.jl and R-INLA

How long the Julia package takes to fit fifteen models, against R-INLA on
the same models, data and machine. Each model is written in R and in Julia
as the [vignettes](../vignettes) write it (`models.R` and `models.jl`, model
for model), and every fit is checked to be the same fit on both sides
([Agreement](#agreement)).

In short, on one Apple M1 Max shared with other work:

* **Warm fits of small and medium models: Julia.** On one thread the
  default numerics are faster than R-INLA on 12 of the 15 models, by 1.5 to
  60 times (and as fast on `spacetime`), and `INLACompat()`, R-INLA's own
  algorithm, on 11, by 2.2 to 150 times (and as fast on `parana`), mostly
  because R-INLA spends 0.8 s or more per fit writing its model to files,
  starting its program and reading the results back.
* **Large models: R-INLA**, by 1.5 to 2.8 times on one thread: the Poisson
  models with an iid effect per observation at n = 10⁴ and 10⁵, and
  `INLACompat()` on the space–time SPDE model (7,392 observations), where the
  default numerics are as fast as R-INLA. On all threads the default
  numerics match R-INLA at n = 10⁴ and take 1.5 times its time at n = 10⁵.
* **The first fit in a fresh session: R-INLA, by less than before.** Julia's
  first fit takes 5 to 12 s with either numerics, 3 to 5 s of it loading the
  package, against R-INLA's 2 to 4 s (`spacetime` and `glm_1e5` aside).

The first run of this benchmark, on 2026-12-07 at the package's commit
2cdc052, found where Julia's time went ([below](#where-julias-time-goes)).
The fixes since (the changelog's performance entries) made the default
numerics' warm fits 2.7 to 6.2 times faster and `INLACompat()`'s up to 1.6
times (5.5 for `glm_1e5`), and the first fits 1.2 to 3.2 times faster with
the default numerics and 2.2 to 5.3 times with `INLACompat()` ([Since the
first run](#since-the-first-run)). This is the second run.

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
* **IntegratedNestedLaplaceApproximation.jl 0.2.0** after its performance
  fixes (commit e5f8172) with
  * its **default** numerics, `ExactNumerics()`, and
  * **`INLACompat()`**, R-INLA's algorithm and arithmetic, with the
    companion INLACompatGPL 0.1.0 loaded. It reproduces R-INLA built from
    its fork's fixes, which since R-INLA's fix 136 takes the likelihoods'
    curvatures with a step of 10⁻³ where the official build takes 10⁻⁴
    ([Agreement](#agreement)); the algorithm, and so the work, are the
    same.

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
other work: its 1-minute load average ranged from 9 to 52 during the runs
(180 runs, 2026-12-08, 03:45 to 05:10), so every figure here is slower than
on an idle machine, and R-INLA's fits, which launch a process and write and
read files, spread more than Julia's (up to 5 times between the fastest and
the slowest of five in the first pass, against 1.6 at most for Julia's).
Every model was therefore run twice, all six configurations together, and
the tables show each configuration's faster run (by its median; for the
first fit, its faster first fit); in the second pass R-INLA's spread was 2
at most. All the runs are in `results/timings.csv` (each run's five times in
`times`), and `results/summary.md` adds the spreads and the load averages.

## Results

Warm fits, median seconds, with Julia on one thread; the ratios are R-INLA
(a)'s time over Julia's (above 1, Julia is faster):

| model | n | latent | θ | R (a) | R (b) | Julia default | Julia INLACompat | Julia default, first fit | R (a) / Julia default | R (a) / Julia INLACompat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seeds | 21 | 25 | 1 | 0.931 | 0.888 | 0.016 | 0.006 | 6.52 | 60 | 150 |
| epil | 236 | 301 | 2 | 1.14 | 1.02 | 0.331 | 0.213 | 6.04 | 3.4 | 5.3 |
| scotland | 56 | 114 | 2 | 1.71 | 1.68 | 0.095 | 0.202 | 6.34 | 18 | 8.4 |
| germany | 544 | 1090 | 2 | 2.18 | 1.99 | 0.724 | 0.665 | 5.67 | 3.0 | 3.3 |
| germany_rw2 | 544 | 1174 | 3 | 2.36 | 2.06 | 0.649 | 1.07 | 6.71 | 3.6 | 2.2 |
| rw2 | 1000 | 1001 | 2 | 1.03 | 0.972 | 0.488 | 0.322 | 5.00 | 2.1 | 3.2 |
| ar1 | 1000 | 1001 | 3 | 0.937 | 0.906 | 0.324 | 0.261 | 5.10 | 2.9 | 3.6 |
| spdetoy | 200 | 488 | 3 | 1.34 | 1.20 | 0.317 | 0.490 | 6.61 | 4.2 | 2.7 |
| parana | 616 | 967 | 3 | 1.98 | 1.58 | 1.31 | 1.92 | 7.91 | 1.5 | 1.0 |
| spacetime | 7392 | 2247 | 4 | 5.78 | 2.75 | 5.50 | 16.31 | 17.02 | 1.1 | 0.35 |
| kidney_weibull | 76 | 44 | 2 | 0.935 | 0.899 | 0.105 | 0.043 | 6.73 | 8.9 | 22 |
| kidney_cox | 76 | 60 | 2 | 0.886 | 0.775 | 0.263 | 0.097 | 5.47 | 3.4 | 9.1 |
| glm_1e4 | 10000 | 10002 | 1 | 1.92 | 1.65 | 4.04 | 2.86 | 11.38 | 0.48 | 0.67 |
| glm_1e5 | 100000 | 100002 | 1 | 13.39 | 10.55 | 37.91 | 36.20 | 47.85 | 0.35 | 0.37 |
| lgcp | 189 | 497 | 2 | 1.91 | 1.66 | 0.835 | 0.793 | 12.24 | 2.3 | 2.4 |

All threads: R-INLA (b) and Julia with `-t auto`, warm fits, median seconds;
the ratios are R-INLA (b)'s time over Julia's, and Julia's speed-up over one
thread:

| model | R (b) | Julia default | Julia INLACompat | R (b) / Julia default | R (b) / Julia INLACompat | Julia default, 1 thread / all | Julia INLACompat, 1 thread / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| seeds | 0.888 | 0.012 | 0.006 | 76 | 142 | 1.3 | 1.00 |
| epil | 1.02 | 0.160 | 0.138 | 6.3 | 7.4 | 2.1 | 1.5 |
| scotland | 1.68 | 0.050 | 0.194 | 34 | 8.7 | 1.9 | 1.0 |
| germany | 1.99 | 0.362 | 0.599 | 5.5 | 3.3 | 2.0 | 1.1 |
| germany_rw2 | 2.06 | 0.421 | 1.05 | 4.9 | 2.0 | 1.5 | 1.0 |
| rw2 | 0.972 | 0.209 | 0.314 | 4.6 | 3.1 | 2.3 | 1.0 |
| ar1 | 0.906 | 0.153 | 0.252 | 5.9 | 3.6 | 2.1 | 1.0 |
| spdetoy | 1.20 | 0.209 | 0.518 | 5.8 | 2.3 | 1.5 | 0.95 |
| parana | 1.58 | 0.780 | 1.65 | 2.0 | 0.96 | 1.7 | 1.2 |
| spacetime | 2.75 | 2.72 | 14.26 | 1.0 | 0.19 | 2.0 | 1.1 |
| kidney_weibull | 0.899 | 0.057 | 0.036 | 16 | 25 | 1.8 | 1.2 |
| kidney_cox | 0.775 | 0.096 | 0.069 | 8.0 | 11 | 2.7 | 1.4 |
| glm_1e4 | 1.65 | 1.60 | 2.12 | 1.0 | 0.78 | 2.5 | 1.4 |
| glm_1e5 | 10.55 | 15.69 | 27.19 | 0.67 | 0.39 | 2.4 | 1.3 |
| lgcp | 1.66 | 0.476 | 0.697 | 3.5 | 2.4 | 1.8 | 1.1 |

The first fit in a fresh session (package load and first fit), seconds:

| model | R-INLA (a) | Julia default | Julia INLACompat | of which loading: R-INLA, Julia default, Julia INLACompat |
|---|---:|---:|---:|---|
| seeds | 1.82 | 6.52 | 6.80 | 0.753, 3.25, 3.44 |
| epil | 2.02 | 6.04 | 6.11 | 0.750, 3.51, 3.68 |
| scotland | 2.86 | 6.34 | 5.66 | 0.886, 4.64, 3.64 |
| germany | 3.12 | 5.67 | 6.20 | 0.733, 3.41, 3.63 |
| germany_rw2 | 3.62 | 6.71 | 6.95 | 0.888, 3.27, 3.72 |
| rw2 | 2.01 | 5.00 | 6.07 | 0.854, 3.31, 4.23 |
| ar1 | 2.13 | 5.10 | 4.95 | 0.898, 3.54, 3.48 |
| spdetoy | 2.20 | 6.61 | 6.25 | 0.709, 3.73, 3.78 |
| parana | 2.87 | 7.91 | 8.63 | 0.732, 3.16, 3.80 |
| spacetime | 6.66 | 17.02 | 26.39 | 0.714, 3.18, 3.50 |
| kidney_weibull | 2.05 | 6.73 | 6.39 | 0.873, 4.41, 3.93 |
| kidney_cox | 1.84 | 5.47 | 6.12 | 0.746, 2.97, 3.43 |
| glm_1e4 | 2.97 | 11.38 | 10.28 | 0.744, 4.77, 4.82 |
| glm_1e5 | 14.76 | 47.85 | 45.68 | 0.903, 4.92, 4.91 |
| lgcp | 4.15 | 12.24 | 11.28 | 1.51, 4.66, 3.71 |

R-INLA's breakdown of its warm fits (`cpu.used`, median seconds, setting
(a)): R's work before its program runs (`Pre`), the program (`Running`) and
R's reading of its results (`Post`):

| model | Pre (R) | Running (inla program) | Post (R) | elapsed |
|---|---:|---:|---:|---:|
| seeds | 0.500 | 0.331 | 0.025 | 0.931 |
| epil | 0.548 | 0.472 | 0.042 | 1.14 |
| scotland | 1.25 | 0.386 | 0.033 | 1.71 |
| germany | 1.37 | 0.702 | 0.036 | 2.18 |
| germany_rw2 | 1.31 | 0.925 | 0.041 | 2.36 |
| rw2 | 0.482 | 0.428 | 0.029 | 1.03 |
| ar1 | 0.441 | 0.408 | 0.033 | 0.937 |
| spdetoy | 0.672 | 0.548 | 0.031 | 1.34 |
| parana | 0.648 | 1.21 | 0.037 | 1.98 |
| spacetime | 0.632 | 5.00 | 0.058 | 5.78 |
| kidney_weibull | 0.502 | 0.312 | 0.033 | 0.935 |
| kidney_cox | 0.389 | 0.354 | 0.035 | 0.886 |
| glm_1e4 | 0.459 | 1.33 | 0.090 | 1.92 |
| glm_1e5 | 0.535 | 11.96 | 0.878 | 13.39 |
| lgcp | 0.680 | 0.837 | 0.076 | 1.91 |

### Since the first run

The first run (2026-12-07, commit 2cdc052; its timings and machine are in
`results/first_run/`) against this one, Julia on one thread, each
configuration's faster run of two. Warm fits, median seconds:

| model | default, old | default, new | INLACompat, old | INLACompat, new |
|---|---:|---:|---:|---:|
| seeds | 0.043 | 0.016 | 0.006 | 0.006 |
| epil | 1.01 | 0.331 | 0.223 | 0.213 |
| scotland | 0.374 | 0.095 | 0.206 | 0.202 |
| germany | 2.49 | 0.724 | 0.760 | 0.665 |
| germany_rw2 | 1.86 | 0.649 | 1.29 | 1.07 |
| rw2 | 3.01 | 0.488 | 0.378 | 0.322 |
| ar1 | 1.88 | 0.324 | 0.322 | 0.261 |
| spdetoy | 1.28 | 0.317 | 0.593 | 0.490 |
| parana | 4.30 | 1.31 | 2.58 | 1.92 |
| spacetime | 23.94 | 5.50 | 21.15 | 16.31 |
| kidney_weibull | 0.287 | 0.105 | 0.046 | 0.043 |
| kidney_cox | 0.966 | 0.263 | 0.104 | 0.097 |
| glm_1e4 | 14.18 | 4.04 | 4.60 | 2.86 |
| glm_1e5 | 155 | 37.91 | 199 | 36.20 |
| lgcp | 2.60 | 0.835 | 1.01 | 0.793 |

The first fit in a fresh session (package load and first fit), seconds, with
R-INLA (a)'s in this run:

| model | R-INLA (a) | default, old | default, new | INLACompat, old | INLACompat, new |
|---|---:|---:|---:|---:|---:|
| seeds | 1.82 | 8.30 | 6.52 | 26.87 | 6.80 |
| epil | 2.02 | 7.40 | 6.04 | 25.80 | 6.11 |
| scotland | 2.86 | 11.98 | 6.34 | 30.24 | 5.66 |
| germany | 3.12 | 11.87 | 5.67 | 30.32 | 6.20 |
| germany_rw2 | 3.62 | 12.91 | 6.71 | 31.49 | 6.95 |
| rw2 | 2.01 | 10.42 | 5.00 | 25.62 | 6.07 |
| ar1 | 2.13 | 10.38 | 5.10 | 24.98 | 4.95 |
| spdetoy | 2.20 | 8.94 | 6.61 | 25.66 | 6.25 |
| parana | 2.87 | 14.80 | 7.91 | 29.28 | 8.63 |
| spacetime | 6.66 | 39.60 | 17.02 | 57.17 | 26.39 |
| kidney_weibull | 2.05 | 9.77 | 6.73 | 25.79 | 6.39 |
| kidney_cox | 1.84 | 9.19 | 5.47 | 27.85 | 6.12 |
| glm_1e4 | 2.97 | 21.71 | 11.38 | 33.83 | 10.28 |
| glm_1e5 | 14.76 | 152 | 47.85 | 225 | 45.68 |
| lgcp | 4.15 | 15.91 | 12.24 | 37.57 | 11.28 |

The changes in between are the changelog's performance entries:
`INLACompat()`'s VB correction takes each block's observation scales once,
where it scanned the block for each observation (quadratic in the
observations: `glm_1e5` from 199 s to 36 s); Gauss–Hermite rules are kept
for each number of points; `INLACompat()`'s port of TAUCS reuses its frontal
matrices; the default numerics' summaries leave out the divergences that no
table shows, compute the others with one quadrature instead of two, and
search for a mixture's mode only between its components' means; and the
precompile workload now fits the common models under both numerics, with
the compiled code no longer invalidated by loading CSV. Both runs were on
the same shared machine, at different loads (9 to 96, and 9 to 52).

## Agreement

Against R-INLA (a): the largest gap between the fixed effects' posterior
means, in R-INLA's posterior standard deviations, and the difference of the
log marginal likelihoods (the integration estimate), flagged beyond 0.05 sd
or 1:

| model | R (b) | Julia default | Julia INLACompat | flag |
|---|---|---|---|---|
| seeds | 0.000 sd, -0.000 | 0.000 sd, -0.310 | 0.000 sd, +0.000 |  |
| epil | 0.000 sd, -0.000 | 0.000 sd, +0.443 | 0.000 sd, +0.000 |  |
| scotland | 0.000 sd, +0.000 | 0.002 sd, -50.292 | 0.000 sd, -50.542 | mlik |
| germany | 0.000 sd, -0.001 | 0.012 sd, -498.647 | 0.012 sd, -498.984 | mlik |
| germany_rw2 | 0.000 sd, -0.002 | 0.002 sd, -497.793 | 0.000 sd, -498.984 | mlik |
| rw2 | 0.000 sd, -0.000 | 0.000 sd, +0.444 | 0.000 sd, -0.000 |  |
| ar1 | 0.000 sd, +0.000 | 0.000 sd, +1.296 | 0.000 sd, +0.000 | mlik |
| spdetoy | 0.000 sd, +0.002 | 0.000 sd, +1.304 | 0.000 sd, +0.000 | mlik |
| parana | 0.001 sd, -0.001 | 0.086 sd, +1.298 | 0.085 sd, +0.000 | fixed, mlik |
| spacetime | 0.000 sd, +0.004 | 0.000 sd, +2.219 | 0.000 sd, -0.000 | mlik |
| kidney_weibull | 0.001 sd, -0.002 | 0.000 sd, -2.864 | 0.001 sd, -3.392 | mlik |
| kidney_cox | 0.000 sd, -0.000 | 0.000 sd, +0.644 | 0.000 sd, +0.000 |  |
| glm_1e4 | 0.001 sd, -0.001 | 0.007 sd, -0.390 | 0.000 sd, -0.000 |  |
| glm_1e5 | 0.002 sd, -0.001 | 0.004 sd, -0.377 | 0.004 sd, +0.007 |  |
| lgcp | 0.000 sd, +0.000 | 0.001 sd, +0.451 | 0.000 sd, +0.000 |  |

Every fit agrees in its fixed effects within 0.012 posterior sds but
`parana`'s, and every flag has a known cause, documented in the vignettes
that fit these models with both R-INLA's official build and the forked build
that carries the fixes of the R-INLA bugs that the package fixes ([upstream
fixes](../docs/src/upstream_fixes.md)); `INLACompat()` reproduces the forked
build. Since R-INLA's fix 136 that build takes the likelihoods' curvatures
from five-point differences with a step of 10⁻³, where the official build
here takes 10⁻⁴: that moves `INLACompat()`'s fits in about their sixth
digit, and in this table only `kidney_weibull`'s, by 0.001 sd and 0.002 in
its log marginal likelihood. The flags:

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
'vb.correction' is aborted"). R-INLA's fix 137 is expected to change that:
its VB correction takes Newton steps with a matrix it never updates, which
with a log link and a large variance of the predictor overshoot, so that
the correction is abandoned at some configurations. `INLACompat()` will
follow the fix, and `glm_1e5`'s fit and time with it.

## Where each engine wins, and why

**Small and medium models: Julia.** R-INLA's fit has a fixed cost: its R
code writes the model to files and starts its program, which reads them, and
R reads the results back. For the smallest models that is about 0.8 s
(`seeds`: 0.50 s in R before the program and 0.33 s in the program, where
the same algorithm takes 6 ms in Julia), and with BYM2 R-INLA's R code also
tabulates the PC prior of φ from the graph (its eigenvalues, and the scaled
model's marginal variances through another run of its program, `inla.qinv`):
1.2 to 1.4 s before its program starts. Julia fits in its own process:
`INLACompat()`, the same algorithm, takes 6 ms for `seeds`, 43 ms for
`kidney_weibull` and 0.2 s for `epil` and `scotland`, and on one thread is
faster than R-INLA (a) on 11 of the 15 models, by 2.2 to 150 times, and as
fast on `parana`. The default numerics are faster on 12, by 1.5 to 60
times, and as fast on `spacetime`.

**The two numerics.** On one thread the default numerics are now faster than
`INLACompat()` on five models (`scotland`, `germany_rw2`, `spdetoy`,
`parana` and `spacetime`, by 1.5 to 3 times) and slower on the other ten (by
1.05 to 2.7 times). They summarise each marginal exactly from its Gaussian
mixture: its moments by adaptive quadrature, its mode by maximisation, its
quantiles by root finding and the symmetric Kullback–Leibler divergence of
the `kld` column by one more quadrature, where R-INLA and `INLACompat()`
read them off a spline of the density on a fixed grid. The summaries now
take a quarter to a third of the default numerics' time in the models
profiled, where they took 70 to 79%. The package threads the summary tables
(a task per row) and the latent marginals at the integration design's
points (a task per point): on 8 threads the default numerics run 1.3 to 2.7
times faster, `INLACompat()` 1.0 to 1.5 times (its time is in its serial
optimiser path and factorisations), and the default numerics are faster
than `INLACompat()` on 11 of the 15 models and than R-INLA (b) on 12.

**Large models: R-INLA.** On `glm_1e4` and `glm_1e5` R-INLA (a) is 1.5 to
2.8 times faster than Julia on one thread, and on `spacetime` 2.8 times
faster than `INLACompat()` (the default numerics take its time). Its program
is compiled C, TAUCS's supernodal Cholesky factorisation on the ARM
Performance Libraries' BLAS (and OpenMP threads in (b)), and its per-fit
overhead no longer matters. On all threads the default numerics match R-INLA
(b) on `spacetime` and `glm_1e4`, and take 1.5 times its time on `glm_1e5`.

### Where Julia's time goes

Profiles of one warm fit on one thread (`profile.jl`; each sample assigned
to the stage of the fit it falls in; `results/profiles.md`):

| model, numerics | fit (s) | allocated | GC | θ posterior | VB correction | summaries | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| glm_1e5, default | 42.0 | 34 GiB | 24% | 17% | 38% | 30% | 15% |
| glm_1e5, INLACompat | 37.8 | 31 GiB | 29% | 52% | 16% | 12% | 20% |
| glm_1e4, default | 4.5 | 3.4 GiB | 26% | 19% | 33% | 29% | 19% |
| glm_1e4, INLACompat | 3.3 | 3.0 GiB | 33% | 48% | 13% | 21% | 19% |
| spacetime, default | 6.7 | 7.3 GiB | 30% | 30% | 0% | 35% | 35% |
| spacetime, INLACompat | 18.1 | 11 GiB | 19% | 71% | 0% | 0% | 29% |
| kidney_weibull, default | 0.11 | 0.1 GiB | 0% | 32% | 20% | 26% | 22% |

("other" includes the latent marginals outside the VB correction: 15% and
17% in `spacetime`.) The first run's profiles found three hotspots, now
fixed: `INLACompat()`'s VB correction scanned a whole block for each
observation (80% of `glm_1e5`'s fit), the default numerics recomputed
Gauss–Hermite rules on every call (5 to 12%) and spent half their summaries
on the `kld` column, and `INLACompat()`'s port of TAUCS allocated every
frontal matrix afresh. What remains:

* **`INLACompat()`'s factorisations.** In `spacetime` the port of TAUCS's
  supernodal Cholesky factorisation, one per Laplace approximation of
  R-INLA's optimiser path, takes 52% of the samples, most of it in the ports
  of the ARM Performance Libraries' dense kernels (`dsyrk` 26%, `dtrsm` and
  its update 15%). They are written to reproduce those kernels' rounding
  rather than for speed: they index their blocks element by element with
  bounds checks (`getindex` and `checkbounds`, most of them in these
  kernels, are half the samples). Kernels that keep their order of
  operations but not their overheads would cut `INLACompat()`'s time there.
  Since this run, they do: `spacetime` takes about 10 s under
  `INLACompat()` on one thread instead of 16.3 s, with the same results.
* **The VB correction of the means** (`glm_1e5`: 38% of the default
  numerics' time, 16% of `INLACompat()`'s): a Newton iteration over the
  latent field at each point of the design, whose cost grows with the
  observations. R-INLA abandons it at some points there, and its fix 137
  will change that ([Agreement](#agreement)).
* **Allocation**: garbage collection takes 19 to 33% of the large fits'
  time (31 to 34 GiB allocated for `glm_1e5`).
* **The default numerics' summaries** are a quarter to a third of their time:
  some 3 × 10⁵ marginals for `glm_1e5` (the latent field's, the linear
  predictor's and the fitted values'), each with its quadratures, mode and
  quantiles.

**The first fit: R-INLA.** Julia loads the package in 3 to 5 s, where R
loads R-INLA in about one, and compiles on its first fit what the package's
precompiled code does not cover. The precompile workload now fits the
common models under both numerics, so that compiling takes 1 to 3.5 s more
for most models, and 7 to 8 s for `lgcp` and `spacetime`, an inlabru point
process and a grouped SPDE model, which it does not fit: the first fit, load
included, takes 5 to 12 s with either numerics, against R-INLA's 2 to 4 s
(`spacetime` 17 s with the default numerics and 26 s with `INLACompat()`,
`glm_1e5` 46 to 48 s). A session that fits one small model once is still
faster in R; from the second fit on, Julia is ahead on the small and medium
models.

**Threads.** R-INLA's own threads (b) leave the small models at their fixed
cost and halve `spacetime` (5.8 to 2.8 s), and take `glm_1e5` from 13.4 to
10.6 s. Julia's threads speed up the default numerics 1.3 to 2.7 times
(their summaries and latent marginals), and `INLACompat()` 1.0 to 1.5
times.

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
`summarise.jl` takes each configuration's fastest run (and, for the first
fit, its fastest first fit). Each run's output goes to `results/logs/` (not
checked in).
