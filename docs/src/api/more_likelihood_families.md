```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# More likelihood families

R-INLA's binomial, count, unit-interval and real-line families that have no
Distributions.jl counterpart.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["likelihoods/binomial_families.jl", "likelihoods/poisson_families.jl", "likelihoods/unit_interval_families.jl", "likelihoods/real_line_families.jl"]
```

## Vector-valued responses

R-INLA's families whose responses are `inla.mdata` objects: the 0/1-inflated
counts with a second, "simple" linear predictor, the N-mixture models and
occupancy.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["likelihoods/mdata.jl", "likelihoods/inflated.jl", "likelihoods/nmixture.jl", "likelihoods/occupancy.jl"]
```

## Remaining families and likelihood mixing

R-INLA's extended generalised Pareto (`egp`), noncentral χ (`fmri`,
`fmrisurv`), binomial mixture (`binomialmix`) and `fl` families, its
densities of the linear predictor (`iidlogitbeta`, `iidgamma`,
`loggammafrailty`), used
as second likelihoods of joint models, and its `control.mix`, a likelihood
mixed over a random effect of each observation.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["likelihoods/extended_pareto.jl", "likelihoods/noncentral_chi.jl", "likelihoods/binomial_mixture.jl", "likelihoods/fancy_likelihood.jl", "likelihoods/predictor_densities.jl", "likelihoods/mix.jl"]
```

## Likelihoods given by functions

R-INLA's `cloglike` (a log-likelihood written in C, `inla.cloglike.define`)
as Julia functions.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["likelihoods/user_likelihood.jl"]
```
