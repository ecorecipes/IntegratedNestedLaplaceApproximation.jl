# IntegratedNestedLaplaceApproximation.jl

Bayesian inference for latent Gaussian models by integrated nested Laplace
approximation (INLA), written in pure Julia.

The package ports the algorithms of [R-INLA](https://www.r-inla.org) and
[inlabru](https://inlabru-org.github.io/inlabru/) rather than their code: the
aim is a small, modular, readable implementation that reproduces our patched
R-INLA 26.11.21 fork (see `docs/src/guide/upstream_fixes.md`) to machine precision where feasible.

**Status:** early development. The core of R-INLA's compact mode works:
the likelihoods listed below (also several in one model) with fixed effects
and the latent models iid, rw1, rw2, ar1, ar(p), seasonal, besag, bym, bym2,
besagproper(2), generic0/1, z, copy and SPDE (Matérn) fields on meshes, with
group and replicate expansions, and summaries that match R-INLA. Also ported:
ou, crw2, rw2d, rw2diid, generic3, iid1d–iid5d and iidkd (Wishart priors),
dmatern, scopy, copy's `same.as`, the exchangeablepos group model,
user-defined latent models as Julia callbacks (R-INLA's rgeneric/cgeneric),
and the pc.cor1, logtnormal, logflat, logiflat and laplace priors. So are
<!-- M18: remaining latent models. -->
fgn and fgn2, matern2d, slm, mec and meb, prw2, clinear, sigm, revsigm,
log1exp and logdist, and cyclic group random walks. Model
criteria (DIC, WAIC, CPO/PIT, GCPO), posterior sampling and R-INLA's marginal
utilities (`inla.pmarginal`, `inla.tmarginal`, …, to the last bits of R's) are
included, and so are the joint excursion sets, contour credible regions and
contour map measures of the R package excursions. So is inlabru's layer:
* components and mappers, with spatial covariates and marginal transforms;
* non-linear and aggregated predictors, fitted by iterated INLA;
* prediction;
* log-Gaussian Cox processes, with transect samplers for distance sampling.

## Installation

The package and its companion `INLACompatGPL` (see Numerics) are registered
in the ecorecipes organisation's registry,
[EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("IntegratedNestedLaplaceApproximation")
Pkg.add("INLACompatGPL")   # optional (GPL-3.0-or-later): INLACompat's parity with R-INLA
```

## Documentation

The manual (guides to fitting models, R-INLA's and inlabru's models,
spatial models and numerics, and the API reference) is at
https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/
(`stable/` for the latest version, `dev/` for `main`). It is built with
Documenter:

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=docs docs/make.jl     # writes docs/build/index.html
```

## Example

Runnable scripts on simulated data are in [`examples/`](examples/).


```julia
using IntegratedNestedLaplaceApproximation, DataFrames

df = DataFrame(y = [3, 1, 4, 1, 5, 9, 2, 6], x = randn(8), g = [1, 2, 1, 2, 1, 2, 1, 2], t = 1:8)
result = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson())
result.summary_fixed       # DataFrame: mean, sd, quantiles, mode, kld
result.summary_hyperpar    # "Precision for g", "Precision for t"
result.summary_random["t"]
```

`@inlaformula` quotes the formula; every option is a keyword of `inla`.
`f(column, Model(...))` terms are latent models; the rest of the formula is
handled by StatsModels. Missing responses become predictions. Areal models take
a graph (an adjacency matrix or neighbour lists), and `f()` accepts R-INLA's
`group`, `control_group`, `replicate` and `extraconstr`:

```julia
inla(@inlaformula(y ~ 1 + f(region, BYM2(graph)) + f(t, AR1(); replicate = region)), df; family = Poisson(), E = :E)
```

Model criteria are R-INLA's `control.compute` flags, and posterior samples
are drawn from the mixture of Gaussian approximations:

```julia
result = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Poisson(), dic = true, waic = true, cpo = true,
              gcpo = true)
result.dic.dic, result.waic.waic, result.cpo.pit, result.gcpo.gcpo
samples = posterior_sample(result, 1000)   # samples["t"], samples["Predictor"], samples.theta
hyperparameter_sample(result, 1000)        # DataFrame on the user scale
```

## Likelihoods

`family` is a Distributions.jl family, as a type or an instance, or a
`Likelihood` with options (`link`, `variant`, hyperparameter priors). The
parameterisations, default links, priors and hyperparameter names are
R-INLA's.

| R-INLA                                   | `family`                                              |
|:-----------------------------------------|:------------------------------------------------------|
| `gaussian`, `poisson`, `binomial`        | `Normal()`, `Poisson()`, `Binomial()`                 |
| `nbinomial` (variants 0-2)               | `NegativeBinomial()`, `Likelihood(NegativeBinomial; variant = 2)` |
| `betabinomial`, `beta`, `gamma`          | `BetaBinomial`, `Beta()`, `Gamma()`                   |
| `t`, `lognormal`, `exponential`          | `TDist`, `LogNormal()`, `Exponential()`               |
| `weibull`, `loglogistic` (variants 0, 1) | `Weibull()`, `LogLogistic`                            |
| `zeroinflated{poisson,binomial,nbinomial}1` | `ZeroInflated(Poisson())`, ...                     |
| `zeroinflated{poisson,binomial,nbinomial}0` | `Hurdle(Poisson())`, ...                           |
| `zeroinflated{poisson,binomial,nbinomial}2` | `MeanZeroInflated(Poisson())`, ...                 |
| `*surv` (`inla.surv` responses)          | any continuous family with a `SurvivalTime` response  |
| cure models (`inla.surv(..., cure = X)`) | `SurvivalTime(t, event; cure = x)`                    |
| `coxph`                                  | `CoxPH()` (R-INLA's Poisson expansion; `coxph`)       |
| `stdgaussian`                            | `Likelihood(Normal; precision = (value = 1, fixed = true))` |
| `sn`, `tweedie`, `gompertz`              | `SkewNormal`, `Tweedie`, `Gompertz`                   |
| `gp` (quantile parameterisation), `bgev` | `GeneralizedPareto`, `BlendedGEV`                     |
| `cenpoisson`, `cenpoisson2`              | `CensoredPoisson` with `aux = (low = ..., high = ...)` |
| `stochvol`, `stochvolt`, `stochvolnig`   | `StochVol(Normal)`, `StochVol(TDist)`, `StochVol(NormalInverseGaussian)` |
| `pom` (logit or probit)                  | `CumulativeOrdinal` (`Likelihood(CumulativeOrdinal; classes = K, cdf = :probit)`) |
| `beta` with `beta.censor.value`          | `Likelihood(Beta; censor = 0.05)`                     |

Links are GLM.jl's (`LogLink()`, `ProbitLink()`, ...) plus `NegLogLink()`,
`LogLogLink()` (R-INLA's `loglog`/`ccloglog`) and R-INLA's links with
hyperparameters, covariates or quantile levels: `LogOffsetLink()`
(`logoffset`, with `aux = (link_covariates = :z,)`), `LogitOffsetLink()`,
`RobitLink()`, `QuantileLink(α)` (Poisson, binomial, Weibull, gamma and
generalised Pareto) and `PopulationQuantileLink(α)` (binomial `pquantile`).

```julia
# Right-censored Weibull survival times (R-INLA's weibullsurv).
df.y = SurvivalTime.(df.time, df.status)
inla(@inlaformula(y ~ 1 + x), df; family = Weibull())

# A Cox model, and the median of a Weibull response modelled by the predictor.
inla(@inlaformula(y ~ 1 + x), df; family = CoxPH())
inla(@inlaformula(y ~ 1 + x), df; family = Likelihood(Weibull; link = QuantileLink(0.5), survival = true))

# Two likelihoods sharing a random effect; `k` says which family each row uses.
inla(@inlaformula(y ~ 0 + a + b + x + f(g, IID())), df; family = [Normal(), Poisson()], family_index = :k)
```

## Spatial models

SPDE models (R-INLA's `inla.spde2.pcmatern` and `inla.spde2.matern`, with
`0 < alpha <= 2`) live on a triangulation. Build one with `mesh_2d`, or
import one from fmesher as `TriangleMesh(mesh$loc, mesh$graph$tv)` (or use a
1-D `IntervalMesh`). The term is indexed by coordinate columns; rows with
missing responses predict the field at their locations.

```julia
mesh = mesh_2d(hcat(df.sx, df.sy); max_edge = (0.1, 0.3), offset = (0.1, 0.3))
spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
result = inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df)
result.summary_hyperpar    # "Range for field", "Stdev for field"
```

## inlabru models

The same `inla` fits [inlabru](https://inlabru-org.github.io/inlabru/)
models. Effects named by labels are mapped onto the data, and predictors
may be non-linear in them (fitted by iterated INLA). Several observation
models can share effects.

```julia
# A non-linear predictor, linearised around the posterior mode.
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()))

# Groups (here linked by an AR(1)), and a copy in a second observation model.
effects = @inlaformula(~ Intercept(1) + field(t, RW1(); group = g, control_group = GroupAR1()) +
                         field2(t; copy = "field") + b(1))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), df1),
           observation(@inlaformula(count ~ b + field2), df2; family = Poisson()))

# One likelihood of a sum of effects, as inlabru's bru(y ~ ...).
fit = inla(@inlaformula(y ~ x + field(t, RW1())), df; family = Poisson())

# Monte Carlo predictions from the joint posterior.
predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 1000)
```

Log-Gaussian Cox processes integrate the intensity with fmesher's rules
(`integration_points`: 1-D and 2-D meshes, polygons with holes, transect
lines, products of domains):

```julia
using IntegratedNestedLaplaceApproximation: Polygon, Polyline   # public, not exported

spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
fit = lgcp(@inlaformula(~ Intercept(1) + field((x, y), spde)), points;
           domain = (:x, :y) => mesh, samplers = Polygon(boundary))

# Distance sampling: detections along transects, half-normal detection.
obs = observation(@inlaformula(_ ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2)), detections; family = :cp,
                  domain = [(:x, :y) => mesh, :distance => IntervalMesh(0:0.1:1)],
                  samplers = [(:x, :y) => [Polyline(transect) for transect in transects]])
fit = inla(@inlaformula(~ Intercept(1) + lsig(1)), obs)
```

Rasters and polygon data are inputs of effects, evaluated at the data's
coordinates (inlabru's `eval_spatial`):

```julia
elevation = SpatialRaster(xcentres, ycentres, values; names = :elev)
effects = @inlaformula(~ Intercept(1) + elev(elevation))
```

The macros of earlier versions (`@inla`, `@bru`, `@bru_components`,
`@bru_obs`, `@bru_predict`, `@bru_generate`) are deprecated, no longer
exported, and will be removed before version 1.0. Functions renamed to
Julia's conventions keep their former names as deprecated aliases until then
(the API reference's "Renamed functions").

## Numerics

* `ExactNumerics()` (default): exact log-likelihoods and gradients, exact
  summaries of the posterior marginals.
* `INLACompat()`: reproduces, bit for bit, R-INLA 26.11.21 built from the fork carrying our upstream bug fixes (see `docs/src/guide/upstream_fixes.md`; against the unpatched official binary, results differ where those fixes apply, e.g., BYM2 `mlik`), including its θ optimiser,
  finite differences and tabulated marginals. It needs the companion package
  `INLACompatGPL` ([INLACompatGPL.jl](https://github.com/ecorecipes/INLACompatGPL.jl), GPL-3.0-or-later), which gives
  `INLACompat` R-INLA's GSL 2.8, the official binary's Rmath and R's and
  inlabru's code through the package extension `INLAGPLExt`:

  ```julia
  using IntegratedNestedLaplaceApproximation, INLACompatGPL
  fit = inla(formula, df; numerics = INLACompat())
  ```

  Without the companion, `INLACompat()` throws a `CompanionRequiredError`
  rather than give results that are not R-INLA's; `INLACompat(fallbacks =
  true)` runs with MIT implementations instead, agrees with R-INLA only
  approximately, and warns once. `ExactNumerics` never needs the companion.
  `Pkg.add("INLACompatGPL")` installs it (Installation).

## Licence

MIT (`LICENSE`), except the files derived from
[fmesher](https://github.com/inlabru-org/fmesher) that `NOTICE` lists (the
mesh generator, finite element matrices, bases, hulls, lattices, CRS tools
and fmesher's integration rules), which stay under fmesher's licence, the
Mozilla Public License 2.0 (`LICENSES/MPL-2.0.txt`), as each file's header
says. MPL-2.0 applies file by file: it covers those files and changes to
them, not code that uses them.

The package also ports code from R-INLA (MIT), Arm Optimized Routines (MIT),
LAPACK and the reference BLAS (modified BSD), METIS and GKlib (Apache-2.0)
and TAUCS, whose notices are in `NOTICE`. The sparse Cholesky factorisation
of `INLACompat` is derived from TAUCS: Copyright (c) 2001 by Sivan Toledo,
Tel-Aviv University; used under the TAUCS License (in `NOTICE`); available
from http://www.tau.ac.il/~stoledo/taucs/. Used by permission. The inlabru
layer is the package's own code, written to inlabru's behaviour.

The companion `INLACompatGPL` (see Numerics), which holds the code derived
from GSL, R and inlabru, is a separate package under GPL-3.0-or-later. This
package does not load it unless you do, and `ExactNumerics` never needs it.
