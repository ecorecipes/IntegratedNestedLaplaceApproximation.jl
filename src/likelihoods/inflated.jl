# R-INLA's 0- and 1-inflated count families with two linear predictors:
# 0poisson, 1poisson, 0binomial, 0nbinomial and their swapped S versions.
# Docs: docs/src/guide/family_parity.md.

"""
    Inflated(base; swap = false)

R-INLA's inflated count families with two linear predictors, for
[`MData`](@ref) responses `MData(y, x)`: the count `y` takes the inflated
value `v` with probability `p`, and otherwise follows `base`:

| `base`                            | `v` | R-INLA families             |
|:----------------------------------|:---:|:----------------------------|
| `Poisson()`                       | 0   | `0poisson`, `0poissonS`     |
| `truncated(Poisson(); lower = 1)` | 1   | `1poisson`, `1poissonS`     |
| `Binomial()`                      | 0   | `0binomial`, `0binomialS`   |
| `NegativeBinomial()`              | 0   | `0nbinomial`, `0nbinomialS` |

The covariates `x` give a second, "simple" linear predictor `s = xᵀβ`
(R-INLA's `link.simple` model), whose coefficients `β₁, …, β_K` are
hyperparameters; `K ≤ 10` is the option `covariates`, which the front end
takes from the responses (an intercept is a constant covariate), also for a
likelihood made with priors for some of the coefficients
(`Likelihood(Inflated(Poisson()); beta2 = GaussianPrior(0, 0.1))`). With `h`
the link of the option `link_simple` and `g` the likelihood's link:

* `Inflated(base)` (`0poisson`, …): `p = h⁻¹(s)` (logit link by default) and
  the formula's predictor `η` gives the count: the Poisson mean `E g⁻¹(η)`
  (log link), the success probability `g⁻¹(η)` of `Ntrials` trials (logit
  link) or the negative binomial mean `E g⁻¹(η)` (log link);
* `Inflated(base; swap = true)` (`0poissonS`, …): the other way round,
  `p = g⁻¹(η)` (logit link by default) and the count from `s`: the mean
  `E h⁻¹(s)` (log link) or the success probability `h⁻¹(s)` (logit link).

`E` and `Ntrials` are auxiliary data: R-INLA's `inla.mdata(cbind(y, E), X)`
is `MData(y, x)` with `E` given as for the Poisson. The negative binomial's
size is `n = exp(θ₁)`, or `E exp(θ₁)` with `variant = 1`, before the
coefficients in `θ`. For instance, with a zero probability that follows `z`:

    df.Y = mdata(df.y, 1, df.z)
    inla(@inlaformula(Y ~ 1 + x), df; family = Inflated(Poisson()), E = :E)

The hyperparameters are R-INLA's: `beta1` with prior `N(-4, precision 10)`
and initial value -4, the other coefficients `N(0, precision 10)` and 0. They
carry R-INLA's names, e.g. "beta1 for 0poisson  observations" (two spaces
for the unswapped families) and, for the negative binomial, "size for
0nbinomial  observations" and "beta1", "beta2", … for the coefficients (as
R-INLA with fix 055 of the fork `ecorecipes/r-inla` names them; R-INLA's
own counts them from 0).

R-INLA itself gets the hyperparameters of `0nbinomial` and `0nbinomialS`
wrong, a bug fixed here: its R code gives the size no hyperparameter
(`models.R`), while its C code takes the size's prior, initial value and
fixed flag from those of `beta1`, and the prior and fixed flag of each
coefficient from those of the next (`inla-parse.c`). With R-INLA's defaults
the log size has the prior `N(-4, precision 10)`, a size near 0.02. Here the
size `size` has R-INLA's defaults for the negative binomial (prior
[`PCMGamma`](@ref)`(7)`, initial value `log 10`), and each coefficient its
own prior. R-INLA's PIT values for `1poisson` and `1poissonS` take the base
CDF as the Poisson CDF divided by `P(Y > 0)`, without removing `P(Y = 0)`, so
they can exceed 1 (another bug); here they are those of the model.
"""
struct Inflated{F, S} <: DiscreteUnivariateDistribution end

const INFLATED_BASES = (Poisson, ZeroTruncatedPoisson, Binomial, NegativeBinomial)

function Inflated(base::Distribution; swap::Bool = false)
    F = family_type(base)
    F in INFLATED_BASES ||
        throw(ArgumentError("Inflated takes Poisson(), truncated(Poisson(); lower = 1), Binomial() or " *
                            "NegativeBinomial(), not $base"))
    return Inflated{F, swap}()
end

family_type(::Inflated{F, S}) where {F, S} = Inflated{F, S}

inflated_value(::Type{ZeroTruncatedPoisson}) = 1
inflated_value(::Type) = 0
inflated_label(::Type{Poisson}) = "0poisson"
inflated_label(::Type{ZeroTruncatedPoisson}) = "1poisson"
inflated_label(::Type{Binomial}) = "0binomial"
inflated_label(::Type{NegativeBinomial}) = "0nbinomial"

# The family of base F (a Distributions.jl type), swapped if S: its number of
# covariates, the link of its simple predictor and its variant.
struct InflatedFamily{F, S, L <: Link} <: BuiltinFamily
    covariates::Int
    link_simple::L
    variant::Int
end

const InflatedLikelihood{F, S} = Likelihood{<:InflatedFamily{F, S}}

# The link of a count's simple predictor: log for means, logit for probabilities.
function builtin_family(I::Type{Inflated{F, S}}; covariates::Integer = 0,
                        link_simple = S && F !== Binomial ? LogLink() : LogitLink(), variant::Integer = 0,
                        kwargs...) where {F, S}
    # Coefficients given before the data: at least as many covariates (the
    # front end takes their number from the responses, likelihood_for_data).
    covariates == 0 && (covariates = maximum(coefficient_number, keys(kwargs); init = 0))
    check_covariates(I, covariates)
    link_simple isa Link || throw(ArgumentError("link_simple must be a GLM link, not $(link_simple)"))
    v = checked_variant(I, variant, F === NegativeBinomial ? (0:1) : (0:0))
    return (InflatedFamily{F, S, typeof(link_simple)}(covariates, link_simple, v), kwargs)
end

family_name(::InflatedFamily{F, S}) where {F, S} = inflated_label(F) * (S ? "S" : "")
aux_defaults(::InflatedFamily{F}) where {F} = F === Binomial ? (Ntrials = 1,) : (E = 1.0,)
default_link(::InflatedFamily{F, S}) where {F, S} = S || F === Binomial ? LogitLink() : LogLink()

# The number of covariates from the MData responses.
function family_for_data(f::InflatedFamily{F, S, L}, y, names) where {F, S, L}
    o = covariate_options(Inflated{F, S}, y)
    isempty(o) && return f
    return InflatedFamily{F, S, L}(check_covariates(Inflated{F, S}, o.covariates), f.link_simple, f.variant)
end

# k of a coefficient `betak`, 0 for other names.
coefficient_number(name::Symbol) = (m = match(r"^beta(\d+)$", String(name)); m === nothing ? 0 : parse(Int, m[1]))

# A likelihood made before the data, with the number of covariates of its
# responses and the hyperparameters it was given.
function likelihood_for_data(ℓ::InflatedLikelihood, y, names)
    f = family_for_data(ℓ.family, y, names)
    f.covariates == ℓ.family.covariates && return ℓ
    defaults, now = default_hyperparameters(ℓ.family), default_hyperparameters(f)
    given = [k => h for (k, h) in zip(keys(defaults), ℓ.hyperparameters) if h != with_prior_transform(defaults[k])]
    for (k, _) in given
        haskey(now, k) || throw(ArgumentError("the responses of $(family_name(f)) have $(f.covariates) covariates, " *
                                              "but `$k` is given"))
    end
    return Likelihood(f; link = ℓ.link, cure = ℓ.ncure, given...)
end

function default_hyperparameters(f::InflatedFamily{F, S}) where {F, S}
    # R-INLA's tags "... for 0poisson%1s observations" pad the empty suffix to a space.
    label = inflated_label(F) * (S ? "S" : " ")
    β = simple_coefficients(k -> "beta$k for $label observations", f.covariates;
                            first_mean = -4.0, first_initial = -4.0, first_precision = 10.0, precision = 10.0)
    F === NegativeBinomial || return β
    size = Hyperparameter("size_internal for $label observations", LogTransform(), PCMGamma(7.0), log(10);
                          user_name = "size for $label observations")
    return merge((size = size,), β)
end

ninflated_size(::InflatedLikelihood{F}) where {F} = F === NegativeBinomial ? 1 : 0
inflated_coefficients(ℓ::InflatedLikelihood, θ) = view(θ, ninflated_size(ℓ) .+ (1:ℓ.family.covariates))

# The parameter of the count from the formula's predictor or the simple one:
# the logit of the success probability for the binomial, else the rate.
formula_parameter(ℓ::InflatedLikelihood{Binomial}, η, θ, aux) = link_logit(ℓ, η, θ, aux)
formula_parameter(ℓ::InflatedLikelihood, η, θ, aux) = inverse_link(ℓ, η, θ, aux)
simple_parameter(ℓ::InflatedLikelihood{Binomial}, s) = logit_probability(ℓ.family.link_simple, s)
simple_parameter(ℓ::InflatedLikelihood, s) = linkinv(ℓ.family.link_simple, s)

# The count's distribution for its parameter (the zero-truncated Poisson as
# its untruncated Poisson).
count_distribution(::InflatedLikelihood{<:Union{Poisson, ZeroTruncatedPoisson}}, θ, aux, λ) = Poisson(aux.E * λ)
count_distribution(::InflatedLikelihood{Binomial}, θ, aux, logitπ) = BinomialLogit(Int(aux.Ntrials), logitπ)
function count_distribution(ℓ::InflatedLikelihood{NegativeBinomial}, θ, aux, λ)
    n = (ℓ.family.variant == 1 ? aux.E : one(aux.E)) * exp(θ[1])
    μ = aux.E * λ
    return NegativeBinomial(n, n / (n + μ))
end

"""
    inflated_parts(ℓ, y, η, θ, aux)

`((log p, log(1 - p)), d)` for an [`Inflated`](@ref) observation: the
inflation probability `p` and the count's distribution `d` (for the
zero-truncated Poisson, its untruncated Poisson).
"""
function inflated_parts(ℓ::InflatedLikelihood{F, S}, y::MData, η, θ, aux) where {F, S}
    s = simple_predictor(y, inflated_coefficients(ℓ, θ))
    if S
        p, q = link_probabilities(ℓ, η, θ, aux)
        return (log(p), log(q)), count_distribution(ℓ, θ, aux, simple_parameter(ℓ, s))
    end
    return log_probabilities(ℓ.family.link_simple, s), count_distribution(ℓ, θ, aux, formula_parameter(ℓ, η, θ, aux))
end

count_logpdf(::InflatedLikelihood{ZeroTruncatedPoisson}, d::Poisson, k) = logpdf(d, k) - log1mexp(-d.λ)
count_logpdf(::InflatedLikelihood, d, k) = logpdf(d, k)

function loglik(ℓ::InflatedLikelihood{F}, y::MData, η, θ, aux) where {F}
    F === Binomial && iszero(aux.Ntrials) && return zero(float(η))      # no trials: no information
    k = only(y.y)
    (logp, logq), d = inflated_parts(ℓ, y, η, θ, aux)
    ll = logq + count_logpdf(ℓ, d, k)
    return k == inflated_value(F) ? logaddexp(logp, ll) : ll
end

function likelihood_cdf(ℓ::InflatedLikelihood{F}, y::MData, η, θ, aux, ::Numerics) where {F}
    (logp, _), d = inflated_parts(ℓ, y, η, θ, aux)
    p = exp(logp)
    F === ZeroTruncatedPoisson && return cdf(OneInflated(truncated(d; lower = 1), p), only(y.y))
    return cdf(ZeroInflated(d, p), only(y.y))
end

function check_response(ℓ::InflatedLikelihood{F}, y::MData, θ, aux, i) where {F}
    label = family_name(ℓ.family)
    length(y.y) == 1 ||
        throw(ArgumentError("observation $i: $label takes one count per observation, not $(length(y.y)) " *
                            "(E and Ntrials are auxiliary data)"))
    length(y.x) == ℓ.family.covariates ||
        throw(DimensionMismatch("observation $i has $(length(y.x)) covariates, the $label likelihood " *
                                "$(ℓ.family.covariates)"))
    k = only(y.y)
    valid = isinteger(k) && k >= inflated_value(F) && (F !== Binomial || k <= aux.Ntrials)
    valid || throw(DomainError(k, "observation $i is not a count of the $label likelihood"))
    F === Binomial || aux.E > 0 || throw(DomainError(aux.E, "observation $i: E must be positive"))
    return nothing
end
check_response(ℓ::InflatedLikelihood, y, θ, aux, i) = mdata_required(ℓ, i)
