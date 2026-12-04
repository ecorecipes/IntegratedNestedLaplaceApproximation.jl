# Model averaging and INLA within MCMC

Some models are latent Gaussian models only once a few of their parameters
are fixed: the spatial autocorrelation of a proper CAR or of a spatial
econometrics model, missing values of a covariate, coefficients with priors
that INLA does not offer. Fitted conditional on those parameters `ρ`, each
fit gives the conditional posteriors `π(· | y, ρ)` and the conditional
marginal likelihood `π(y | ρ)`, from which two methods build the posterior
of the whole model. Both are in R's INLABMA package, which the package
replaces, written from the papers:

| INLABMA | Julia |
|:--|:--|
| `INLABMA(models, rho, logrhoprior)` | [`AveragedFits`](@ref)`(fits, values; prior)` |
| `INLAMH(d, fit.inla, b.init, rq, dq, prior, n.sim, n.burnin, n.thin)` | [`MetropolisFits`](@ref)`(fit, init; proposal, prior, n, burnin, thin)` |

Both results hold the conditional fits merged into the posterior of the
other parameters, a [`MergedFits`](@ref) (R-INLA's `inla.merge`), whose
summaries and marginals are properties of the result: `summary_fixed`,
`summary_hyperpar`, `summary_random`, ... (the mixtures' means and standard
deviations) and `marginals_fixed`, `marginals_hyperpar`, ...
(Distributions.jl `MixtureModel`s of the conditional marginals).

## Bayesian model averaging over a grid

Bivand, Gómez-Rubio and Rue (2014, 2015) fit the model at values `ρ₁, …, ρ_K`
of the parameter, equally spaced over its range. Its posterior at those
values is `π(ρₖ | y) ∝ π(y | ρₖ) π(ρₖ)`, and the posterior of anything else
is the average of the conditional posteriors with the weights
`wₖ = π(y | ρₖ) π(ρₖ) / Σⱼ π(y | ρⱼ) π(ρⱼ)`.

Gómez-Rubio (2020, section 11.4) fits a proper CAR model to the North
Carolina SIDS data this way: `u ~ N(0, (τ(I - ρW))⁻¹)`, with `W` the
adjacency matrix scaled by its largest eigenvalue, is a `Generic0` term
once `ρ` is fixed. R-INLA's normalising constant of `Generic0` leaves out
`½ log|C|`, which here depends on `ρ`, so the marginal likelihood is
corrected by the `mlik` keyword. With `df` holding the counts `SID74`, the
expected counts `EXP74` and the county index `idx`, and `W` the scaled
adjacency matrix:

```julia
using IntegratedNestedLaplaceApproximation, LinearAlgebra

fit(ρ) = inla(@inlaformula(SID74 ~ 1 + f(idx, Generic0(I - ρ * W))), df; family = Poisson(), E = :EXP74)
mlik(r, ρ) = r.mlik.integration + logdet(Symmetric(Matrix(I - ρ * W))) / 2
avg = AveragedFits(fit, range(0.5, 1; length = 100)[1:99]; mlik)

avg.parameter                  # the posterior of ρ, a GridMarginal
summarise(avg.parameter)       # its mean, sd and quantiles
avg.summary_fixed              # the averaged posterior of the intercept
avg.marginals_hyperpar["Precision for idx"]
avg.mlik                       # log π(y), ρ integrated out over the grid's range
```

The posterior of `ρ` is a [`GridMarginal`](@ref): the density through the
log posterior at the values, interpolated by a cubic spline and normalised,
with its `pdf`, `cdf`, `quantile`, moments and `rand`.
The `prior` is a distribution, a function giving the log density, a vector
of log densities at the values, or `nothing` for a flat prior. The fits
can also be given as a vector, e.g. computed in parallel.

## INLA within Metropolis–Hastings

Gómez-Rubio and Rue (2018) sample `ρ` by Metropolis–Hastings, with a fit at
each step: a proposal `ρ′ ~ q(· | ρ)` is accepted with probability

    min{1, π(y | ρ′) π(ρ′) q(ρ | ρ′) / (π(y | ρ) π(ρ) q(ρ′ | ρ))}.

The draws are from the posterior of `ρ`, and the posterior of anything else
is the average of the conditional posteriors of the draws. This suits
parameters without a bounded range or several of them (a vector `ρ`, with
a multivariate proposal), where a grid is impractical, such as the missing
values of a covariate. The proposal is a function giving the distribution
`q(· | ρ)`:

```julia
using Distributions: LogitNormal, Uniform
using LogExpFunctions: logit

chain = MetropolisFits(fit, 0.95; mlik, proposal = ρ -> LogitNormal(logit(ρ), 0.8), prior = Uniform(0, 1),
                       n = 500, burnin = 50)
mean(chain.samples), std(chain.samples)
mean(chain.accepted)            # the acceptance rate
chain.summary_fixed
```

A proposal outside the prior's support is rejected without a fit, and a fit
that throws is rejected too (up to `max_errors` of them, as INLAMH's
`n.errors`). The chain keeps the fit of each distinct draw;
`keep = :marginals` keeps only their summaries, marginals and marginal
likelihoods, which the averages need, and not what posterior sampling
needs.

## Comparison with R's INLABMA

`test/reference/R/inlabma_sids.R` runs INLABMA on the SIDS example above,
`test/frontend/test_model_averaging.jl` the package. Each fit conditional on
`ρ` is R-INLA's bit for bit under [`INLACompat`](@ref), and so the weights
and the averaged means are INLABMA's to 8 digits. Averaged over the book's
grid, 99 values of `ρ` in `[0.5, 1)` (at 1, `I - W` is singular):

| | INLABMA | `AveragedFits` |
|:--|--:|--:|
| `ρ`: mean, sd | 0.8800, 0.1033 | 0.8802, 0.1033 |
| `ρ`: 2.5%, 50%, 97.5% quantiles | 0.599, 0.912, 0.991 | 0.599, 0.912, 0.991 |
| intercept: mean | 0.031825 | 0.031825 |
| intercept: sd | 0.1016 | 0.1084 |
| precision of the CAR term: mean, sd | not averaged | 9.78, 3.72 |

INLA within Metropolis–Hastings, from `ρ = 0.95` with the book's
logit-normal proposal (sd 0.8 on the logit scale) and uniform prior, 500
draws after 50 (the means' Monte Carlo standard errors, by batch means, in
brackets):

| | INLAMH | `MetropolisFits` | `MetropolisFits`, 2000 draws |
|:--|--:|--:|--:|
| `ρ`: mean | 0.853 (0.027) | 0.874 (0.013) | 0.866 (0.011) |
| `ρ`: sd | 0.161 | 0.104 | 0.133 |
| acceptance rate | 0.79 | 0.81 | 0.78 |
| intercept: mean | 0.0304 | 0.0285 | 0.0297 |
| precision of the CAR term: mean | 9.70 | 9.67 | 9.70 |

The chains agree within their Monte Carlo errors, which the test checks.
They differ from the grid's average because the uniform prior gives `ρ` a
long, thin tail below 0.5, which the book's grid leaves out (the
conditional log marginal likelihood falls by only 2.7 from `ρ = 0.5` to
0.02, against 3.7 from its peak at 0.98 to 0.5); the chains visit it
rarely, so their standard deviations vary much from chain to chain.

The two packages differ by design in what they report beyond the means:

* INLABMA's summaries average each column of the conditional summaries,
  standard deviations and quantiles included, so that their standard
  deviations are too small (its own averaged marginals have the mixture's).
  The package's are the mixture's, whose variance adds the spread of the
  conditional means, as `MergedFits`' are (R-INLA's `inla.merge`).
* INLABMA does not average `summary.hyperpar`; the package does.
* INLABMA interpolates the density of `ρ` and the averaged marginals on
  grids of 100 points; the package's are a spline of the log density and
  the exact mixtures.
* INLABMA's `usenormal = TRUE` replaces the posterior of `ρ`, and with it
  the weights, by a normal distribution (here with mean 0.855 and sd
  0.084), which has no counterpart;
  `Normal(mean(avg.parameter), std(avg.parameter))` is a normal
  approximation of the posterior.
* `MetropolisFits` keeps each distinct fit of the chain, as INLAMH keeps
  its models: 408 fits of 1.2 MB each here. `keep = :marginals` keeps only
  their summaries, marginals and marginal likelihoods (0.8 MB each), and
  thinning keeps fewer.

The book's `control.inla = list(tolerance = 1e-20, h = 1e-4)` makes R-INLA
26.11.21's optimiser diverge or fail at most values of `ρ`, so the
comparison keeps R-INLA's defaults.

## References

* Bivand, R. S., Gómez-Rubio, V. and Rue, H. (2014). Approximate Bayesian
  inference for spatial econometrics models. *Spatial Statistics* 9,
  146–165.
* Bivand, R. S., Gómez-Rubio, V. and Rue, H. (2015). Spatial data analysis
  with R-INLA with some extensions. *Journal of Statistical Software*
  63(20), 1–31.
* Gómez-Rubio, V. and Rue, H. (2018). Markov chain Monte Carlo with the
  integrated nested Laplace approximation. *Statistics and Computing* 28,
  1033–1051.
* Gómez-Rubio, V. (2020). *Bayesian Inference with INLA*. Chapman &
  Hall/CRC.
