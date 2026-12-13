```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# IntegratedNestedLaplaceApproximation.jl

Bayesian inference for latent Gaussian models by integrated nested Laplace
approximation (INLA), in pure Julia.

The package ports the algorithms of [R-INLA](https://www.r-inla.org) and
[inlabru](https://inlabru-org.github.io/inlabru/), not their code. The aim is
a small, modular, readable implementation that reproduces R-INLA's results
to machine precision where feasible. It builds on standard packages:
* Distributions.jl and GLM.jl for families and links;
* CHOLMOD (SparseArrays) and SelectedInversion.jl for sparse algebra;
* ForwardDiff.jl and Optimization.jl for derivatives and optimisation;
* StatsModels.jl and DataFrames.jl for formulas and data.

## What it covers

* **R-INLA's compact mode.** Gaussian approximations per hyperparameter
  configuration with the variational-Bayes mean correction, R-INLA's θ
  optimiser and integration designs (grid, CCD, empirical Bayes), and
  marginal likelihoods.
* **Latent models:** iid, random walks (rw1, rw2), ar1, ar(p), seasonal,
  besag, bym, bym2, besagproper(2), generic0/1, z, copy, fixed effects, and
  SPDE (Matérn) fields on 1-D and 2-D meshes, with group and replicate
  expansions and linear constraints.
* **Likelihoods:**
  * Gaussian, Poisson, binomial, negative binomial, beta-binomial;
  * gamma, beta, Student t, log-normal, exponential;
  * Weibull and log-logistic, including censored survival responses;
  * zero-inflated and hurdle models;
  * R-INLA's `xpoisson`.

  Several likelihoods can be used in one model.
* **Model criteria and sampling:** DIC, WAIC, CPO and PIT, GCPO,
  residuals, linear combinations, and joint posterior and hyperparameter
  samples.
* **Excursion sets and contour maps:** joint excursion sets, contour
  credible regions and the uncertainty of contour maps, for Gaussian models
  and fits, on the nodes or on a continuous domain, as the R package
  excursions computes them ([Excursion sets and contour maps](@ref)).
* **inlabru:**
  * components with mappers;
  * non-linear predictors fitted by iterated INLA;
  * several observation models;
  * groups, replicates and copies;
  * Monte Carlo prediction;
  * log-Gaussian Cox processes with fmesher's integration rules.

## Installation

The package and its companion `INLACompatGPL`, which `INLACompat()` needs
for R-INLA's results ([Numerics and parity](@ref)), are registered in the
ecorecipes organisation's registry:

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("IntegratedNestedLaplaceApproximation")
Pkg.add("INLACompatGPL")   # optional (GPL-3.0-or-later)
```

Precompiling the package runs small fits of the common models (Gaussian,
Poisson, binomial, gamma and survival likelihoods with iid, random-walk,
AR(1), BYM2 and SPDE effects, and an inlabru model), and INLACompatGPL's
extension runs them under `INLACompat()` too, so that a session's first fit
takes seconds rather than half a minute; this adds about two minutes to the
package's precompilation, and one to the extension's. PrecompileTools'
preference `precompile_workload = false` skips them:

```julia
using Preferences, IntegratedNestedLaplaceApproximation
set_preferences!(IntegratedNestedLaplaceApproximation, "precompile_workload" => false; force = true)
```

## Quick start

```julia
using IntegratedNestedLaplaceApproximation, DataFrames

df = DataFrame(y = [3, 1, 4, 1, 5, 9, 2, 6], x = randn(8), g = [1, 2, 1, 2, 1, 2, 1, 2], t = 1:8)
result = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson())
result.summary_fixed        # mean, sd, quantiles, mode, kld
result.summary_hyperpar     # "Precision for g", "Precision for t"
result.summary_random["t"]
```

The same kind of model, written as inlabru's effects with a non-linear
predictor:

```julia
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()))
predict(fit, df, @inlaformula(~ exp(Intercept + exp(beta) * x + field)); n = 1000)
```

[Fitting models](@ref) describes formulas, both kinds of model and their
options, with a table of R-INLA's and inlabru's calls and their Julia
counterparts.

## Parity with R-INLA

Results are checked against golden files written by R-INLA 26.11.21 and
inlabru 2.15. The R scripts are in `test/reference/R`. Two numerics are
available ([Numerics and parity](@ref)):

* `ExactNumerics()` (the default): exact log-likelihoods, gradients and
  summaries;
* `INLACompat()`: R-INLA's own approximations, including its optimiser,
  finite differences and tabulated densities, reproducing bit for bit our
  patched R-INLA 26.11.21 fork (see `guide/upstream_fixes.md`; against
  the unpatched official binary, results differ where those fixes apply,
  e.g., BYM2 `mlik`); it needs the companion package INLACompatGPL (`using
  INLACompatGPL`), and without it refuses unless opted in to approximate
  MIT implementations (`INLACompat(fallbacks = true)`; see
  [Numerics and parity](@ref)).

[Performance](@ref) compares both numerics' speed with R-INLA's on fifteen
models.

## Licence

MIT, except the files derived from fmesher, which stay under fmesher's
Mozilla Public License 2.0, file by file. The package also ports code from
R-INLA (MIT), Arm Optimized Routines (MIT), LAPACK (modified BSD), METIS and
GKlib (Apache-2.0) and TAUCS; the notices are in the repository's `NOTICE`.
The sparse Cholesky factorisation of `INLACompat` is derived from TAUCS:
Copyright (c) 2001 by Sivan Toledo, Tel-Aviv University; used under the
TAUCS License (in [Licences](@ref)); available from
http://www.tau.ac.il/~stoledo/taucs/. Used by permission. The companion
INLACompatGPL is a separate package under GPL-3.0-or-later.
