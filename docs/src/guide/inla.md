```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# R-INLA models

R-INLA's models are fitted by [`inla`](@ref) from a formula of
[`@inlaformula`](@ref), as R-INLA's `inla()` does (see [Fitting models](@ref)
for the rules of formulas):

```julia
using IntegratedNestedLaplaceApproximation, DataFrames

result = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :exposure)
```

The right-hand side mixes fixed effects, handled by StatsModels (`1 + x`,
factors, interactions and functions such as `log(x)`), with latent terms
`f(column, Model(...); options...)`. The other arguments of R-INLA's
`inla()` are keywords:

| Keyword | R-INLA |
|:--|:--|
| `family` | `family`, `control.family` (a Distributions.jl family or a [`Likelihood`](@ref)) |
| `E`, `Ntrials`, `scale`, `weights`, `offset` | the same arguments (column names such as `E = :E`, vectors, or functions of the data) |
| `family_index` | the column saying which family each row uses (several likelihoods), unless the response is a matrix with one column per family |
| `control_fixed` | `control.fixed`, e.g. `(prec_intercept = 0.001,)`, `(correlation_matrix = true,)` for the fixed effects' correlations, `(expand_factor_strategy = "inla",)` for one effect per level of a factor and none where it is missing (as in the effect blocks of a stack), `(remove_names = ["(Intercept)"],)` to leave effects out, or `(quantiles = [0.1, 0.9], cdf = [0])` for the fixed effects' own summary columns |
| `contrasts` | `contrasts`, by factor: a StatsModels coding, R's name of one (`"contr.sum"`, `"contr.poly"`, ...) or a matrix (see [`RContrasts`](@ref)); otherwise R's defaults, `contr.treatment`, and `contr.poly` for an ordered `CategoricalArray` (with CategoricalArrays loaded) |
| `design` | `control.inla$int.strategy`: `GridDesign()`, `CCDDesign()`, `EmpiricalBayes()`, or `UserDesign(int_design)` for `"user"` (`std = true` for `"user.std"`, `expert = true` for `"user.expert"`) |
| `quantiles`, `cdf`, `lincombs` | `quantiles`, `cdf`, `lincomb`: [`LinearCombinations`](@ref) (`inla.make.lincombs`), or a sparse `nlatent × k` matrix |
| `selection` | `selection`: effects' names and node indices, e.g. `["t" => [1, 2], "x" => 1]` (see [Joint marginals](@ref inla-joint-marginals)) |
| `lp_scale`, `control_lp_scale` | `lp.scale`, `control.lp.scale`: a scale number per observation (a column, `missing` or 0 for none), whose group's likelihood takes `offset + βₖ (A x)`; `control_lp_scale = (hyper = (theta1 = (prior = GaussianPrior(1, 1),),),)` sets β₁'s prior (see [`compile`](@ref)) |
| `dic`, `waic`, `cpo`, `po`, `gcpo`, `residuals` | `control.compute` flags |
| `numerics`, `cmin` | `ExactNumerics()` or `INLACompat()`; `control.inla$cmin` |
| `vb` | `control.inla$control.vb`: `false`, `:variance` (`strategy = "variance"`), or its options, e.g. `(strategy = :variance, iter_max = 10, f_enable_limit = (30, 25, 1024, 768))` (see [`VBOptions`](@ref IntegratedNestedLaplaceApproximation.VBOptions)) |
| `control_mode` | `control.mode`: `(theta = θ, x = x, restart = true, fixed = false)`, or `(result = fit, restart = false)` to continue from a fit |
| `control_inla` | `control.inla`'s other entries, with `_` for `.`: e.g. `(h = 0.002, tolerance = 0.001, optimise_strategy = "plain", stencil = 7, interpolator = "gaussian")` (see [`ControlINLA`](@ref IntegratedNestedLaplaceApproximation.ControlINLA)); [`refit`](@ref) is `inla.rerun` |
| `control_predictor` | `control.predictor = list(A = ..., link = ..., quantiles = ..., cdf = ...)`: `(A = A, link = 1, quantiles = [0.5], cdf = [0])`; or pass an [`INLAStack`](@ref) as `data`. The fitted values' cdf columns are at `g⁻¹(c)`, as in R-INLA |
| `control_expert` | `control.expert`'s `globalconstr`: `(globalconstr = (A = A, e = e),)`, constraints `A x = e` on the whole latent field (see [`global_constraints`](@ref IntegratedNestedLaplaceApproximation.global_constraints)); `disable.gaussian.check`: `(disable_gaussian_check = true,)`; and `jp` (`inla.jp.define(f)`): `(jp = f,)`, the joint log prior `f(θ)` of all the hyperparameters on the internal scale, in place of their own priors (see [`inla`](@ref)) |
| `control_update` | `control.update = list(result = fit)`: `(result = fit,)`, an earlier fit's posterior of the hyperparameters as their joint prior ([`ThetaUpdatePrior`](@ref)) |

Missing responses become predictions: their rows appear in
`summary_linear_predictor` and `summary_fitted_values`.

## Latent terms

| R-INLA `model` | Julia |
|:--|:--|
| `iid`, `rw1`, `rw2`, `ar1`, `ar` | `IID()`, `RW1()`, `RW2()`, `AR1()`, `AR(p)` |
| `seasonal` | `Seasonal(; period)` |
| `besag`, `besagproper`, `besagproper2` | `Besag(graph)`, `BesagProper(graph)`, `BesagProper2(graph)` |
| `bym`, `bym2` | `BYM(graph)`, `BYM2(graph)` |
| `generic0`, `generic1`, `z` | `Generic0(C)`, `Generic1(C)`, `ZModel(Z)` |
| `copy` (and `same.as`) | `Copy(:name; fixed = false)`, `Copy(:name; same_as = :other_copy)` |
| `scopy` | `SCopy(:name; covariate, nbeta = 11)` |
| `ou`, `crw2` | `OU()`, `CRW2()` |
| `rw2d`, `rw2diid` | `RW2D(nrow, ncol)`, `RW2DIID(nrow, ncol)` |
| `generic2`, `generic3` | `Generic2(C)`, `Generic3(C₁, C₂, …)` |
| `iid1d` … `iid5d`, `iidkd` | `IID1D(n)` … `IID5D(n)`, `IIDKD(order, n)` |
| `dmatern` | `DMatern(locations)` |
| `rgeneric`, `cgeneric` | `UserLatent(n, Q, initial; graph, log_prior, log_normalizing_constant, mean)` |
| `spde2` (`inla.spde2.pcmatern`, `inla.spde2.matern`) | [`spde2_pcmatern`](@ref), [`spde2_matern`](@ref); see [Spatial models](@ref guide-spatial-models) |
| `fgn`, `fgn2` | `FGN(; order = 4)`, `FGN2(; order = 4)` |
| `matern2d` | `Matern2D(nrow, ncol; nu = 1)` |
| `slm` | `SLM(X, W; Qbeta, rho_min, rho_max)` |
| `mec`, `meb` | `MEC(; scale)`, `MEB(; scale)` with `values = w` |
| `prw2` | `PRW2()` |
| `clinear`, `sigm`, `revsigm`, `log1exp`, `logdist` | `CLinear(; range)`, `Sigm()`, `RevSigm()`, `Log1Exp()`, `LogDist()` |

R-INLA's `2diid`, which its documentation calls obsolete, is not ported. It
is `iid2d` with a prior for each hyperparameter, `loggamma(1, 5e-5)` for
both log precisions and `normal(0, 0.15)` for the correlation's internal
value, and each unit's two nodes adjacent (`2j - 1` and `2j`): under
`ExactNumerics`, `IID2D(n; hyper = [LogGamma(1, 5e-5), LogGamma(1, 5e-5), GaussianPrior(0, 0.15)])`
fits the same model with unit `j`'s nodes at `j` and `n/2 + j`. Under
`INLACompat`, `iid2d` … `iid5d` and `iidkd` take only their Wishart priors,
as in R-INLA, which evaluates the first hyperparameter's prior at all of
them.

`control_group` takes `GroupExchangeable()`, `GroupExchangeablePos()`,
`GroupAR1()`, `GroupAR(p)`, `GroupRW1()`, `GroupRW2()`, `GroupBesag(graph)` or
`GroupIID()`. Cyclic group random walks are `GroupRW1(; cyclic = true, scale_model = false)`
(R-INLA's `control.group = list(model = "rw1", cyclic = TRUE, scale.model = FALSE)`).

A graph is an adjacency matrix, a vector of neighbour lists or the name of
an INLA graph file, which [`read_graph`](@ref), [`write_graph`](@ref),
[`debug_graph`](@ref) and [`geobugs2inla`](@ref) read, write and check as
R-INLA's `inla.read.graph`, `inla.write.graph`, `inla.debug.graph` and
`inla.geobugs2inla` do. Each model
takes its hyperparameters as keywords. These accept a prior, a
[`Hyperparameter`](@ref), or a named tuple with `prior`, `initial`, `fixed`
or `value` ([`override`](@ref)). A prior is one of R-INLA's, a density of
the internal value, or a Distributions.jl distribution of the value on its
own scale (a precision, a correlation), to which the package applies the
transform's Jacobian ([`UserScalePrior`](@ref)):

```julia
f(t, RW1(; precision = PCPrecision(1, 0.01), scale_model = true))
f(g, IID(; precision = (prior = LogGamma(1, 5e-5), initial = 4.0)))
f(t, AR1(; rho = (value = 0.9, fixed = true)))
f(t, AR1(; mean = (fixed = false,)))                  # the AR(1)'s mean free, as below
f(g, IID(; precision = Gamma(1, 1)))                  # a Gamma(1, 1) prior on the precision itself
f(t, AR(2; pacf = PCPacf(2, 1.0)))                    # a joint prior of the partial autocorrelations (pc.ar)
```

`AR1`'s third hyperparameter is R-INLA's `mean`, the level `μ` around
which the process varies (`xₜ - μ` an AR(1)), fixed at 0 by default. Freed
(R-INLA's `hyper = list(mean = list(fixed = FALSE))`), it is, for instance,
the level of the log volatility of a stochastic volatility model fitted
without an intercept, as Ravishanker, Raman and Soyer (2022, chapter 10) fit
it:

```julia
inla(@inlaformula(ret ~ 0 + f(time, AR1(; precision = LogGamma(1, 1e-4), mean = (fixed = false,)))), df;
     family = StochVol(Normal))
```

Its prior is R-INLA's, `GaussianPrior(0, 1)` on `μ` itself. Under
[`INLACompat`](@ref) such fits are R-INLA's bit for bit, as the goldens of
`test/reference/R/ar1_mean.R` check: the mean free in that model and, with
another prior and initial value, on replicated Poisson counts, and fixed at
another value.

A multivariate distribution of several hyperparameters on their own scale
is their joint prior ([`JointUserScalePrior`](@ref)), as for `AR`'s partial
autocorrelations: R-INLA's `pc.ar` ([`PCPacf`](@ref)) and `ref.ar`
([`RefPacf`](@ref)).

R-INLA's priors given as `expression:` or `table:` have no general
counterpart; the one most used, the improper uniform prior on a standard
deviation (`logdens = -log_precision/2`), is [`UniformSD`](@ref), and
[`TablePrior`](@ref) is R-INLA's `table:`.

`f()` also accepts R-INLA's `values`, `weights`, `constr`, `extraconstr`,
`diagonal`, `rankdef`, `vb_correct` (`vb.correct`: `false`, or the nodes
to correct) and `quantiles` (the term's summary quantiles). `group` (with
`control_group`, e.g.
`GroupAR1()`), `replicate` and `name` are accepted too. `A` gives the term's
matrix directly, one row per observation, as R-INLA's
`control.predictor = list(A = ...)` and `inla.stack` do:

```julia
A = basis(mesh, hcat(df.sx, df.sy))                    # or any observation matrix
inla(@inlaformula(y ~ 1 + f(field, spde; A = A)), df)
```

Groups and replicates:

```julia
inla(@inlaformula(y ~ 1 + f(region, BYM2(graph)) + f(t, AR1(); replicate = region)), df; family = Poisson(), E = :E)
inla(@inlaformula(y ~ 1 + f(t, RW1(); group = season, control_group = GroupExchangeable())), df)
```

A covariate with many distinct values is binned for a random walk by
[`bin_covariate`](@ref) (R-INLA's `inla.group`), also inside the formula, where
the term is named after the expression:

```julia
inla(@inlaformula(y ~ 1 + f(bin_covariate(x; n = 20), RW2(; scale_model = true))), df; family = Poisson())
```

A structure matrix of one's own is scaled to unit generalised variance by
[`scale_model`](@ref) (R-INLA's `inla.scale.model`), for `Generic0`, and
[`qinv`](@ref), [`qsolve`](@ref), [`qsample`](@ref) and [`qreordering`](@ref)
are R-INLA's tools for sparse precision matrices.

The parameter maps of the `AR(p)` model are [`ar_pacf2phi`](@ref),
[`ar_phi2pacf`](@ref), [`ar_phi2acf`](@ref) and [`ar_pacf2acf`](@ref)
(R-INLA's `inla.ar.*`), and [`fgn`](@ref) gives the mixture of AR(1)
processes by which [`FGN`](@ref) approximates fractional Gaussian noise
(`inla.fgn`).

[`knmodels`](@ref) (R-INLA's `inla.knmodels`) fits a model with each of
Knorr-Held's (2000) space-time interactions added, from the i.i.d. type 1
to type 4's `Rₜ ⊗ Rₛ` with its contrast (`"4c"`) and diagonal (`"4d"`)
versions, and [`knmodels_sample`](@ref) simulates them:

```julia
fits = knmodels(@inlaformula(y ~ f(time, RW1()) + f(area, Besag(W))), df; family = Poisson(), E = :E,
                control_st = (time = :time, space = :area, spacetime = :cell, graph = W, type = ["2", "4", "4c"]))
fits["4c"].summary_lincomb_derived                     # the interaction, centred
```

## Likelihoods

`family` takes a Distributions.jl family (`Poisson()`, `Binomial()`,
`NegativeBinomial()`, `Gamma()`, `Weibull()`, ...), with R-INLA's
parameterisations, default links, priors and hyperparameter names
([`rinla_family`](@ref) translates R-INLA's names; see
[Porting from R-INLA](@ref)). A [`Likelihood`](@ref) sets a link, a
variant or the priors:

```julia
family = Likelihood(Normal; precision = PCPrecision(1, 0.01))
family = Likelihood(NegativeBinomial; variant = 1)
family = Likelihood(Binomial; link = ProbitLink())
```

Survival responses are [`SurvivalTime`](@ref)s, with any continuous family:

```julia
df.y = SurvivalTime.(df.time, df.status)
inla(@inlaformula(y ~ 1 + x), df; family = Weibull())
inla(@inlaformula(SurvivalTime(time, status) ~ 1 + x), df; family = Weibull())     # the same
```

Zero-inflated and hurdle models wrap a count family: `ZeroInflated(Poisson())`
is R-INLA's type 1, `Hurdle(Poisson())` its type 0 and
`MeanZeroInflated(Poisson())` its type 2.

Other families include [`Gompertz`](@ref), [`CensoredPoisson`](@ref),
[`StochVol`](@ref), [`Tweedie`](@ref), `SkewNormal`, `GeneralizedPareto`,
[`BlendedGEV`](@ref) and [`CumulativeOrdinal`](@ref) (R-INLA's `pom`). Most of
R-INLA's other families are available too, as Distributions.jl families with
options (`Likelihood(Gamma; parameterisation = :mode)` is `mgamma`,
`Likelihood(LogLogistic; quantile = 0.5)` `qloglogistic`,
`truncated(Poisson(); lower = 1)` `nzpoisson`, `Logistic`, `Kumaraswamy` and
`PGeneralizedGaussian` R-INLA's `logistic`, `qkumar` and `exppower`) or as new
distributions such as [`GammaCount`](@ref), [`GeneralizedPoisson`](@ref),
[`Bell`](@ref), [`ClusteredBinomial`](@ref), [`OrderedBeta`](@ref) and
[`SimplexDistribution`](@ref); see the docstrings for R-INLA's names.

The families added last are [`ExtendedGeneralizedPareto`](@ref) (`egp`),
[`NoncentralChi`](@ref) (`fmri`, and `fmrisurv` with survival responses),
[`BinomialMixture`](@ref) (`binomialmix`), [`FancyLikelihood`](@ref) (`fl`),
`Likelihood(ZeroNInflated(Binomial()); type = 2)` (`zeroninflatedbinomial2`,
normalised), and the densities of the linear predictor [`IIDLogitBeta`](@ref),
[`IIDGamma`](@ref) (`iidgamma`, normalised) and [`LogGammaFrailty`](@ref),
which give an effect a non-Gaussian density through a second likelihood.

[`Mix`](@ref) is `control.mix`, a family mixed over a random effect of each
observation:

```julia
family = Mix(Poisson(), :loggamma)                           # control.mix = list(model = "loggamma")
family = Mix(Binomial(), :gaussian; integrator = :quadrature)
```

[`UserLikelihood`](@ref) is `cloglike`, a log-likelihood given by Julia
functions of the response, the linear predictor and the hyperparameters:

```julia
family = UserLikelihood((y, η, θ) -> (θ[1] - log(2π) - (y - η)^2 * exp(θ[1])) / 2, [4.0];
                        log_prior = θ -> θ[1] - exp(θ[1]))
```

A family R-INLA lacks is easier to define with [`Family`](@ref), from a
Distributions.jl distribution or a log-density, with a link, named
hyperparameters and auxiliary data (see [Adding a likelihood](@ref)):

```julia
using Distributions: InverseGaussian
family = Family("inverse Gaussian"; link = LogLink(),
                hyperparameters = (shape = (transform = LogTransform(), prior = LogGamma(1, 0.01)),),
                distribution = (μ, θ, aux) -> InverseGaussian(μ, θ.shape))
```

Family options and links with hyperparameters, covariates or quantile levels:

```julia
family = Likelihood(Beta; censor = 0.05)                     # beta.censor.value
family = Likelihood(Weibull; link = QuantileLink(0.5))       # η is the log median
family = Likelihood(XBinomial; link = PopulationQuantileLink(0.25))
family = Likelihood(Poisson; link = LogOffsetLink())         # E (z + exp(η))
inla(@inlaformula(y ~ 1 + x), df; family, E = :E, aux = (link_covariates = :z,))
```

[`link_invqpoisson`](@ref) (R-INLA's `inla.link.invqpoisson`) maps a
predictor under a Poisson's `QuantileLink(α)` to the Poisson mean.

Links for probabilities with a shape: [`SSLogitLink`](@ref) (sensitivity and
specificity), [`PowerLogitLink`](@ref), [`SkewNormalLink`](@ref),
[`GEVitLink`](@ref) and [`CGEVitLink`](@ref), whose intercept is a
probability that replaces the model's, and [`LogaLink`](@ref). The covariates
of a [`BlendedGEV`](@ref)'s spread and tail are auxiliary data:

```julia
inla(@inlaformula(y ~ 0 + x), df; family = Likelihood(Binomial; link = SkewNormalLink()), Ntrials = :n)
inla(@inlaformula(y ~ 1 + x), df; family = BlendedGEV, aux = (spread_x1 = :s, tail_x1 = :t))
```

Survival responses with cure covariates (`SurvivalTime(t, event; cure = [1, x])`)
add cure-fraction coefficients to the family, and `family = CoxPH()` fits a
Cox model by R-INLA's Poisson expansion ([`coxph`](@ref)). Several
likelihoods in one model take a vector of families and a `family_index`
column, or, as in R-INLA, a response matrix with one column per family and
`missing` elsewhere (in a `NamedTuple` of data or a stack):

```julia
inla(@inlaformula(y ~ 0 + a + b + f(g, IID())), df; family = [Normal(), Poisson()], family_index = :k)
data = (Y = [y₁ fill(missing, n₁); fill(missing, n₂) y₂], a = [ones(n₁); zeros(n₂)], b = [zeros(n₁); ones(n₂)])
inla(@inlaformula(Y ~ 0 + a + b), data; family = [Normal(), Poisson()])
```

Stacks of several likelihoods ([`INLAStack`](@ref)) give their responses
the same way, each block's in its family's column.

## Results

[`INLAResult`](@ref) holds R-INLA's summaries as `DataFrame`s:
* `summary_fixed`;
* `summary_random` (a `Dict` by term name);
* `summary_hyperpar` and `internal_summary_hyperpar`;
* `summary_linear_predictor` and `summary_fitted_values`;
* `summary_lincomb_derived`.

`mlik` holds the log marginal likelihood, both the `integration` and
`gaussian` estimates. [`predict`](@ref) and [`generate`](@ref) evaluate
expressions of the terms at new data (see [Fitting models](@ref)):

```julia
predict(result, newdata, @inlaformula(~ exp(Intercept + x + t)); n = 1000)
```

R-INLA's helpers of fits are functions of the result (see [Result
helpers](@ref)):

| R-INLA | Julia |
|:--|:--|
| `inla.priors.used` | [`priors_used`](@ref): the priors, as a table |
| `inla.merge` | [`MergedFits`](@ref): the mixture of fits, e.g. at fixed values of a hyperparameter |
| `inla.scopy.summary` | [`scopy_summary`](@ref): the posterior of an `SCopy` term's function |
| `inla.nmix.lambda.fitted` | [`nmix_lambda_fitted`](@ref): the fitted abundances of an `NMixture` family |
| `inla.iidkd.sample` | [`iidkd_sample`](@ref): draws of an `IIDKD` term's covariance matrix |
| `inla.agaussian` | [`agaussian`](@ref): the statistics of grouped Gaussian data that `AGaussian` takes |
| `control.compute = list(graph = TRUE, q = TRUE)` | [`latent_graph`](@ref): the graph of the latent field's precision |

R's INLABMA package, which combines fits conditional on some parameters
into the posterior of the whole model, has its counterparts too:
[`AveragedFits`](@ref) for its `INLABMA` (Bayesian model averaging over a
grid of a parameter) and [`MetropolisFits`](@ref) for its `INLAMH` (INLA
within Metropolis–Hastings); see [Model averaging and INLA within
MCMC](@ref).

## Marginals

The posterior marginals are Distributions.jl distributions, in the
properties `marginals_fixed`, `marginals_random`, `marginals_hyperpar`,
`internal_marginals_hyperpar`, `marginals_linear_predictor`,
`marginals_fitted_values` and `marginals_lincomb_derived`. The vectors are
evaluated when indexed:

```julia
m = r.marginals_fixed["x"]
pdf(m, 0.2), cdf(m, 0.0), quantile(m, 0.975), mean(m), mode(m)
hpd_interval(m, 0.95)                          # highest posterior density interval
expectation(exp, m)                            # E[exp(x)]
s = transform_marginal(x -> 1 / sqrt(x), r.marginals_hyperpar["Precision for t"])   # the standard deviation
summarise(s)
```

Under `ExactNumerics` these are [`PosteriorMarginal`](@ref)s, computed
exactly from the mixture of Gaussians (or, for hyperparameters, R-INLA's
spline density). Their `mean`, `std`, `mode` and quantiles equal the
summary tables. Under `INLACompat` they are R-INLA's tabulated marginals
([`TabulatedMarginal`](@ref)). Their methods are R-INLA's `inla.dmarginal`,
`inla.pmarginal`, `inla.qmarginal`, `inla.emarginal`, `inla.hpdmarginal`,
`inla.mmarginal`, `inla.zmarginal` and `inla.tmarginal`, reproduced bit for
bit (with R's `exp` and `log`, the C library's) but for `inla.tmarginal`'s
derivative, which is taken by automatic differentiation.
A table exported from R can be wrapped as `TabulatedMarginal(x, y)`.

## [Joint marginals](@id inla-joint-marginals)

`selection` asks for R-INLA's joint approximation of some latent nodes, the
fit's `selection`, a [`JointMarginal`](@ref): their means, covariance
matrix and skewnesses, with skew-normal margins. Under `INLACompat` it is
R-INLA's bit for bit.

```julia
r = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Poisson(), selection = ["t" => [1, 2], "x" => 1])
r.selection                                     # names, mean, covariance, skewness
s = rand(r.selection, 1000)                      # inla.rjmarginal
joint_marginal_eval(v -> v.t[1] - v.t[2], s)    # inla.rjmarginal.eval
transform_marginal([1.0 -1.0 0.0], r.selection) # inla.tjmarginal
joint_marginal_densities(r)                     # inla.1djmarginal
summarise(r.selection)                          # summary()
```

## [Model criteria](@id inla-model-criteria)

```julia
r = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Poisson(), dic = true, waic = true, cpo = true, gcpo = true)
r.dic.dic, r.dic.p_eff
r.waic.waic
r.cpo.cpo, r.cpo.pit, r.cpo.failure
r.gcpo.gcpo                       # leave-group-out CPO (control.gcpo via gcpo = GCPOOptions(...))
```

PIT values are `P(Yᵢ ≤ yᵢ | y₋ᵢ)`. Where R-INLA reports 0 because it has no
CDF for a family, here they are computed under both numerics: a censored
observation takes the midpoint of its range of PIT values (as R-INLA does
for censored counts), a cure model's CDF is `(1 - p) F` with `p` the cure
probability, and `rcpoisson` mixes its observed and censored cases by their
probabilities. Each family's docstring says what it does.

Where the CPO computed from the whole fit is unreliable (`r.cpo.failure > 0`),
[`refit_cpo`](@ref) (R-INLA's `inla.cpo`) refits the model without each such
observation, from the fit's mode, and takes its CPO and PIT from the refit's
predictive distribution; `force = true` refits every observation, `idx`
chosen ones:

```julia
r = refit_cpo(r)                   # or refit_cpo(r; idx = [5, 18])
```

R-INLA's own `inla.cpo` changes nothing in its default compact mode, whose
refits keep the observation.

The compact CPO divides the predictor's Gaussian marginal by the
likelihood, which fails where the likelihood falls off much faster than the
marginal's tails: the gamma-count counts of a model with strong
overdispersion, or counts each with its own random effect. Where it fails,
`ExactNumerics` takes the CPO and PIT of the Gaussian approximation without
the observation, as GCPO's singleton groups (`gcpo = GCPOOptions()`)
compute them, and keeps the failure flag, which `refit_cpo` acts on. For a
gamma-count regression of the satellites of 173 horseshoe crabs, whose
compact CPOs fail for 129 counts, the log score is then GCPO's, 382.04,
against 382.31 with refits of those counts (and 862.95 from the failed
densities). Under `INLACompat` the values are R-INLA's: its gamma-count
likelihood, whose probabilities are clamped at `2⁻²³`, gives compact CPOs
without failures, but biased (387.10).

R-INLA does not flag every compact CPO that fails. Its division by the
likelihood is regularised, so that the quotient cannot grow without bound
towards a tail. Where the likelihood falls off faster than the marginal, the
density is then a bump in the likelihood's tail: in a Poisson model with an
`iid` effect for each crab, 171 of the 173 CPOs fail, and those of the other
two, counts of 14 and 15, are 3.7 and 115 times below those of refits. Where
the predictor without the observation is much wider than with it, the
regularisation cuts the density's tails off instead, and the CPO comes out
too large: for Gaussian responses each with its own effect and noise of a
quarter of its standard deviation, by 39% (median). `ExactNumerics` checks
how much the regularisation shapes each density: where more than 1% of its
mass lies where the regularisation is active or rises into it, or where it
cuts off more than 2% of the Gaussian approximation's mass, the Gaussian
approximation's CPO and PIT are taken, with the failure flag, if they move
the observation's CPO by more than 5% (compact CPOs and refits often differ
by a few percent). Over 20 models, among them R-INLA's examples, this
flagged 309 more CPOs. Refits of 180 of them confirmed none of the compact
values to within 2% (one to within 5%), and the Gaussian approximation's
were never more than 1% further from the refits', and 0.4% from them at the
median. Under `INLACompat` the values and flags are R-INLA's.

[`conflict_pvalues`](@ref) (R-INLA's `inla.cut`) checks groups of observations for
conflict with the rest of the data by node splitting: for each value of a
data column, a p-value from refits without the group and of the group alone
(with the first refit's posterior of the hyperparameters as their prior):

```julia
p = conflict_pvalues(r, :region)  # one p-value per region; small ones flag conflict
```

## Posterior samples

```julia
s = posterior_sample(r, 1000)     # joint samples: s["t"], s["Predictor"], s.theta
hyperparameter_sample(r, 1000)    # DataFrame of hyperparameters on the user scale
```

## Excursion sets

Where the field exceeds a level jointly, rather than node by node, is an
excursion set, and the uncertainty of a contour map is measured likewise
(the R package excursions' `excursions.inla` and `contourmap.inla`):

```julia
ex = excursions(r, "t"; u = 0, method = :QC, alpha = 0.05)   # ex.E, ex.F
m = contour_map(r, "t"; n_levels = 3, measures = (:P2,))
```

[Excursion sets and contour maps](@ref) describes them.
