# Performance

How long the package takes to fit a model, against R-INLA: a benchmark of
fifteen models from the vignettes and from simulations, each written in R
and in Julia model for model and fitted with the same data (and the same
meshes) on both sides. The repository's
[`benchmark/`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/benchmark)
directory has the scripts, every run's timings, the fits' agreement,
profiles and a fuller account.

## In short

On one Apple M1 Max, shared with other work:

* **Small and medium models: the package.** On one thread the default
  numerics fit 12 of the 15 models 1.5 to 60 times faster than R-INLA, and
  `INLACompat()`, R-INLA's own algorithm, 11 of them 2.2 to 150 times
  faster. R-INLA spends 0.8 s or more on every fit writing its model to
  files, starting its program and reading the results back, where the
  package fits small models in milliseconds.
* **Large models: R-INLA**, 1.5 to 2.8 times faster on one thread: a
  Poisson model with an iid effect per observation at n = 10⁴ and 10⁵, and
  `INLACompat()` on a space–time SPDE model with 7,392 observations, where
  the default numerics are as fast as R-INLA. With all threads the default
  numerics are as fast as R-INLA at n = 10⁴ and take 1.5 times its time at
  n = 10⁵.
* **The first fit in a session: R-INLA.** Julia loads the package and
  compiles what its precompiled code does not cover: for 13 of the 15
  models the first fit takes 5 to 12 s, about 3 to 5 s of it loading,
  against R-INLA's 2 to 4 s. Later fits in the session take the warm times.

## The benchmark

| model | data | likelihood | latent model | n | latent nodes | θ |
|:--|:--|:--|:--|--:|--:|--:|
| `seeds` | R-INLA's `Seeds` | binomial | iid | 21 | 25 | 1 |
| `epil` | R-INLA's `Epil` | Poisson | two iid effects | 236 | 301 | 2 |
| `scotland` | R-INLA's `Scotland` | Poisson | BYM2 | 56 | 114 | 2 |
| `germany` | R-INLA's `Germany` | Poisson | BYM2 and a linear covariate | 544 | 1,090 | 2 |
| `germany_rw2` | the same | Poisson | BYM2 and an RW2 of the covariate | 544 | 1,174 | 3 |
| `rw2` | simulated | Gaussian | RW2 | 1,000 | 1,001 | 2 |
| `ar1` | simulated | Gaussian | AR(1) | 1,000 | 1,001 | 3 |
| `spdetoy` | R-INLA's `SPDEtoy` | Gaussian | SPDE (PC Matérn) | 200 | 488 | 3 |
| `parana` | R-INLA's `PRprec` | Gamma | SPDE and a linear covariate | 616 | 967 | 3 |
| `spacetime` | simulated | Gaussian | SPDE × AR(1), 12 times | 7,392 | 2,247 | 4 |
| `kidney_weibull` | R-INLA's `Kidney` | Weibull survival | iid frailty | 76 | 44 | 2 |
| `kidney_cox` | the same | Cox (Poisson expansion) | iid frailty, RW1 hazard | 76 | 60 | 2 |
| `glm_1e4` | simulated | Poisson | iid per observation | 10,000 | 10,002 | 1 |
| `glm_1e5` | simulated | Poisson | iid per observation | 100,000 | 100,002 | 1 |
| `lgcp` | simulated points | inlabru's `lgcp` | SPDE (PC Matérn) | 189 | 497 | 2 |

* **R-INLA 26.11.21**, its official build, in two settings: (a) the
  vignettes' parity settings, one thread with TAUCS and without the
  internal optimisation (`num.threads = "1:1"`, `smtp = "taucs"`,
  `internal.opt = FALSE`), and (b) its defaults, all its threads, but
  TAUCS.
* **The package** with the performance fixes that followed its version
  0.2.0, with its default numerics, `ExactNumerics()`, and with
  `INLACompat()` and INLACompatGPL, each on one thread (`julia -t 1`) and on
  all of them (`julia -t auto`, 8 threads).
* **Warm fits** are the median of five, each in a fresh process after a
  first fit; R-INLA's include writing its files, launching its program and
  reading its results, part of its cost. The **first fit** is a fresh
  session's package load and first fit: Julia's compilation is included,
  its precompilation, once per installation, is not.

## Warm fits

Median seconds:

| model | R-INLA (a), 1 thread | default, 1 thread | `INLACompat()`, 1 thread | R-INLA (b), all threads | default, 8 threads | `INLACompat()`, 8 threads |
|:--|--:|--:|--:|--:|--:|--:|
| `seeds` | 0.931 | 0.016 | 0.006 | 0.888 | 0.012 | 0.006 |
| `epil` | 1.14 | 0.331 | 0.213 | 1.02 | 0.160 | 0.138 |
| `scotland` | 1.71 | 0.095 | 0.202 | 1.68 | 0.050 | 0.194 |
| `germany` | 2.18 | 0.724 | 0.665 | 1.99 | 0.362 | 0.599 |
| `germany_rw2` | 2.36 | 0.649 | 1.07 | 2.06 | 0.421 | 1.05 |
| `rw2` | 1.03 | 0.488 | 0.322 | 0.972 | 0.209 | 0.314 |
| `ar1` | 0.937 | 0.324 | 0.261 | 0.906 | 0.153 | 0.252 |
| `spdetoy` | 1.34 | 0.317 | 0.490 | 1.20 | 0.209 | 0.518 |
| `parana` | 1.98 | 1.31 | 1.92 | 1.58 | 0.780 | 1.65 |
| `spacetime` | 5.78 | 5.50 | 16.31 | 2.75 | 2.72 | 14.26 |
| `kidney_weibull` | 0.935 | 0.105 | 0.043 | 0.899 | 0.057 | 0.036 |
| `kidney_cox` | 0.886 | 0.263 | 0.097 | 0.775 | 0.096 | 0.069 |
| `glm_1e4` | 1.92 | 4.04 | 2.86 | 1.65 | 1.60 | 2.12 |
| `glm_1e5` | 13.39 | 37.91 | 36.20 | 10.55 | 15.69 | 27.19 |
| `lgcp` | 1.91 | 0.835 | 0.793 | 1.66 | 0.476 | 0.697 |

Since this run, `INLACompat()`'s ports of R-INLA's dense kernels run down
their blocks' columns without bounds checks, with the same order of
operations and so the same results. Its `spacetime` fit takes about 10 s
on one thread instead of 16.3 s, and its other SPDE models 10 to 20% less;
the next full run of the benchmark will update the table.

The two numerics do different work. `INLACompat()` follows R-INLA's
algorithm and reads each marginal's summaries off a spline of its density
on a fixed grid, as R-INLA does. The default numerics summarise each
marginal exactly from its Gaussian mixture, by adaptive quadrature and root
finding, which takes a quarter to a third of their time. On one thread they
are faster than `INLACompat()` on five of the models and slower on ten. They
use threads better: the package computes the latent marginals at the
integration design's points and the summaries in parallel, and 8 threads
make the default numerics 1.3 to 2.7 times faster, and `INLACompat()`,
whose optimiser path and factorisations are sequential, 1.0 to 1.5 times.

## The first fit in a session

Seconds from a fresh session to the first result (package load and first
fit, one thread), with the package at version 0.2.0 and with the
performance fixes that followed it:

| model | R-INLA (a) | default, 0.2.0 | default, now | `INLACompat()`, 0.2.0 | `INLACompat()`, now |
|:--|--:|--:|--:|--:|--:|
| `seeds` | 1.82 | 8.30 | 6.52 | 26.87 | 6.80 |
| `epil` | 2.02 | 7.40 | 6.04 | 25.80 | 6.11 |
| `scotland` | 2.86 | 11.98 | 6.34 | 30.24 | 5.66 |
| `germany` | 3.12 | 11.87 | 5.67 | 30.32 | 6.20 |
| `germany_rw2` | 3.62 | 12.91 | 6.71 | 31.49 | 6.95 |
| `rw2` | 2.01 | 10.42 | 5.00 | 25.62 | 6.07 |
| `ar1` | 2.13 | 10.38 | 5.10 | 24.98 | 4.95 |
| `spdetoy` | 2.20 | 8.94 | 6.61 | 25.66 | 6.25 |
| `parana` | 2.87 | 14.80 | 7.91 | 29.28 | 8.63 |
| `spacetime` | 6.66 | 39.60 | 17.02 | 57.17 | 26.39 |
| `kidney_weibull` | 2.05 | 9.77 | 6.73 | 25.79 | 6.39 |
| `kidney_cox` | 1.84 | 9.19 | 5.47 | 27.85 | 6.12 |
| `glm_1e4` | 2.97 | 21.71 | 11.38 | 33.83 | 10.28 |
| `glm_1e5` | 14.76 | 152 | 47.85 | 225 | 45.68 |
| `lgcp` | 4.15 | 15.91 | 12.24 | 37.57 | 11.28 |

Loading the package takes 3 to 5 s of these, and loading R-INLA about 1 s.
The package's precompilation fits small versions of the common models
under both numerics (INLACompatGPL's extension runs them under
`INLACompat()`), so that a first fit compiles only what is specific to its
formula and data, 1 to 3.5 s for most models; models of kinds that it does
not fit, such as `spacetime`'s grouped SPDE model and `lgcp`'s point
process, compile for longer. PrecompileTools' preference
`precompile_workload = false` skips that work, for a quicker installation
and slower first fits (see the [home page](../index.md)).

## Caveats

* **One machine, shared.** An Apple M1 Max (8 performance and 2 efficiency
  cores, 64 GB) with macOS, Julia 1.12.7 and R 4.6.2. Other work ran beside
  the benchmark: the load average was 9 to 52, so every time here is slower
  than on an idle machine, and R-INLA's, which starts a program and writes
  and reads files, spread more. Each configuration ran twice, and the
  tables show the faster run. The 0.2.0 column of the first fits comes from
  an earlier run on the same machine, at loads of 9 to 96.
* **Other machines** will differ: the benchmark ran neither on Linux nor on
  x86, and R-INLA's other solvers (PARDISO, sTiles) were not used.
* **The same fit.** The benchmark checks that both engines fit the same
  model: the fixed effects' means agree within 0.012 posterior standard
  deviations, but `parana`'s, which R-INLA's VB correction damps (0.085),
  and the marginal likelihoods differ only where R-INLA has known bugs or
  its integration estimate's design-dependent offsets, which `INLACompat()`
  reproduces. `INLACompat()` follows R-INLA built with its fork's fixes,
  which since fix 136 takes the likelihoods' curvatures with a step of 10⁻³,
  where the official build takes 10⁻⁴: the fits move in about their sixth
  digit, and the work is the same ([Upstream bugs and
  fixes](../upstream_fixes.md)).
* **Large models are the package's weak point.** `INLACompat()`'s port of
  TAUCS's sparse Cholesky factorisation reproduces the rounding of R-INLA's
  dense kernels rather than their speed, and the variational-Bayes
  correction of the means and garbage collection take much of the largest
  models' time; the benchmark's profiles show where.

## Practical advice

* **Start Julia with threads** (`julia -t auto`), above all with the default
  numerics.
* **Fit in one session.** The first fit pays for loading and compiling;
  later fits of the model take the warm times, and other models compile
  only what is new to them.
* **For large models** (10⁴ observations or more) the default numerics with
  threads are the fastest of the package's options. `INLACompat()` is for
  R-INLA's results to the last digit ([Numerics and parity](@ref)).
