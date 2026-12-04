# The censored Poisson (R-INLA's `cenpoisson` and `cenpoisson2`), its zero-inflated
# versions and the censored negative binomial (`cennbinomial2`).
# Docs: docs/src/guide/family_parity.md.

"""
    CensoredPoisson(λ, low, high)

A Poisson count with mean `λ` that is only known to lie in `[low, high]`
when its value does: an observed `y` in the interval contributes
`P(low ≤ Y ≤ high)`, any other `y` the Poisson probability `P(Y = y)`.
`high < 0` means `high = ∞`, and `low < 0` means no censoring. This is a
likelihood for coarsened data rather than a normalised distribution.

As a family it is R-INLA's `cenpoisson` and `cenpoisson2`, with mean
`E·g⁻¹(η)` and the interval as auxiliary data `low` and `high` (per
observation, or scalars for `cenpoisson`'s single interval), e.g.
`aux = (low = 2, high = 4)`. Its CDF follows R-INLA: inside the interval,
`P(Y < low) + P(low ≤ Y ≤ high)/2`.

R-INLA computes `P(Y ≥ low)` (`high = ∞`) as `1 - P(Y < low)`
(inla-likelihood.c, `inla_poisson_interval`), which cancels in the upper tail:
below about 10⁻¹⁶ it is 0, the log-likelihood `-∞`, which GMRFLib's rescue
turns into 0, so that the observation counts as certain. Its zero-inflated
versions (`zeroinflatedcenpoisson0` and `1`) take `P(low ≤ Y ≤ high)` as
`P(Y ≤ high) - P(Y < low)`, which cancels likewise. These are bugs, which
both numerics fix: they compute the upper tails themselves, as
[`INLACompat`](@ref) does with GSL's `gsl_cdf_poisson_Q`.
"""
struct CensoredPoisson{T <: Real} <: DiscreteUnivariateDistribution
    λ::T
    low::Int
    high::Int
end
CensoredPoisson(λ::Real) = CensoredPoisson(λ, -1, -1)
CensoredPoisson() = CensoredPoisson(1.0)

Distributions.params(d::CensoredPoisson) = (d.λ, d.low, d.high)
Base.minimum(::CensoredPoisson) = 0
Base.maximum(::CensoredPoisson) = Inf
Distributions.insupport(::CensoredPoisson, y::Real) = isinteger(y) && y >= 0

censored_value(d::CensoredPoisson, y) = d.low >= 0 && y >= d.low && (d.high < 0 || y <= d.high)

"""
    poisson_log_interval_probability(λ, low, high)

`log P(low ≤ Y ≤ high)` for `Y ~ Poisson(λ)`, with `high < 0` meaning `∞`
(R-INLA's `inla_poisson_interval`), for any number type.
"""
function poisson_log_interval_probability(λ, low::Integer, high::Integer)
    low < 0 && return oftype(float(λ), -Inf)
    if high < 0
        low == 0 && return zero(float(λ))
        return first(log_incomplete_gamma(low, λ))              # P(Y ≥ low) = P(low, λ)
    end
    return logsumexp(k * log(λ) - λ - logfactorial(k) for k in low:high)
end

function Distributions.logpdf(d::CensoredPoisson, y::Real)
    insupport(d, y) || return oftype(float(d.λ), -Inf)
    censored_value(d, y) && return poisson_log_interval_probability(d.λ, d.low, d.high)
    return y * log(d.λ) - d.λ - logfactorial(Int(y))
end

function Distributions.cdf(d::CensoredPoisson, y::Real)
    y < 0 && return zero(float(d.λ))
    iszero(d.λ) && return one(float(d.λ))
    censored_value(d, y) || return cdf(Poisson(d.λ), y)
    below = d.low > 0 ? cdf(Poisson(d.λ), d.low - 1) : zero(float(d.λ))
    return below + exp(poisson_log_interval_probability(d.λ, d.low, d.high)) / 2
end

struct CensoredPoissonFamily <: BuiltinFamily end

builtin_family(::Type{CensoredPoisson}; kwargs...) = (CensoredPoissonFamily(), kwargs)
family_name(::CensoredPoissonFamily) = "cenpoisson"
aux_defaults(::CensoredPoissonFamily) = (E = 1.0, low = -1.0, high = -1.0)
default_link(::CensoredPoissonFamily) = LogLink()

function distribution(::CensoredPoissonFamily, μ, θ, aux)
    low, high = aux.low, aux.high
    (isinteger(low) && isinteger(high)) || throw(DomainError((low, high), "censoring bounds must be integers"))
    return CensoredPoisson(aux.E * μ, Int(low), Int(high))
end

# Zero-inflated censored Poisson (R-INLA's zeroinflatedcenpoisson0 and 1, one
# interval `cenpoisson.I` for all data): the interval must exclude zero, as
# R-INLA requires.
builtin_family(::Type{ZeroInflated{CensoredPoisson}}; kwargs...) = (ZeroInflatedFamily(CensoredPoissonFamily()), kwargs)
builtin_family(::Type{Hurdle{CensoredPoisson}}; kwargs...) = (HurdleFamily(CensoredPoissonFamily()), kwargs)

function censored_zero_check(aux)
    aux.low >= 1 || throw(DomainError(aux.low, "the censoring interval of a zero-inflated censored Poisson must start at 1 or above"))
    return nothing
end
distribution(ℓ::Likelihood{ZeroInflatedFamily{CensoredPoissonFamily}}, η, θ, aux) =
    (censored_zero_check(aux); ZeroInflated(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), logistic(θ[1])))
distribution(ℓ::Likelihood{HurdleFamily{CensoredPoissonFamily}}, η, θ, aux) =
    (censored_zero_check(aux); Hurdle(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), logistic(θ[1])))

"""
    CensoredNegativeBinomial(μ, size, low, high)

A negative-binomial count with mean `μ` and size `size` that is only known
to lie in `[low, high]` when its value does, like [`CensoredPoisson`](@ref):
an observed `y` in the interval contributes `P(low ≤ Y ≤ high)`, any other
`y` the probability `P(Y = y)`; `high < 0` means `∞` and `low < 0` no
censoring.

As a family it is R-INLA's `cennbinomial2`, with mean `E·g⁻¹(η)` (log link),
size `c exp(θ)` with `c = 1`, `E` or `scale` for variants 0, 1 and 2 (as for
`Likelihood(NegativeBinomial)`), and the intervals as auxiliary data `low`
and `high`. Its CDF follows [`CensoredPoisson`](@ref)'s. R-INLA's PIT values
ignore the censoring (the negative-binomial CDF at `y`, inla-likelihood.c,
`loglikelihood_cennbinomial2`), a bug; both numerics use the CDF above.
`P(Y ≥ low)` is the incomplete beta function's upper tail in both numerics
([`INLACompat`](@ref): GSL's `gsl_cdf_negative_binomial_Q`); R-INLA's
`1 - P(Y < low)` cancels and underflows to 0 far in the tail, a bug (see
[`CensoredPoisson`](@ref)).
"""
struct CensoredNegativeBinomial{T <: Real} <: DiscreteUnivariateDistribution
    μ::T
    size::T
    low::Int
    high::Int
end
CensoredNegativeBinomial(μ::Real, size::Real, low::Integer, high::Integer) =
    CensoredNegativeBinomial(promote(μ, size)..., Int(low), Int(high))

Distributions.params(d::CensoredNegativeBinomial) = (d.μ, d.size, d.low, d.high)
Base.minimum(::CensoredNegativeBinomial) = 0
Base.maximum(::CensoredNegativeBinomial) = Inf
Distributions.insupport(::CensoredNegativeBinomial, y::Real) = isinteger(y) && y >= 0

uncensored(d::CensoredNegativeBinomial) = NegativeBinomial(d.size, d.size / (d.size + d.μ))
censored_value(d::CensoredNegativeBinomial, y) = d.low >= 0 && y >= d.low && (d.high < 0 || y <= d.high)

# log P(low ≤ Y ≤ high), high < 0 meaning ∞: P(Y ≥ low) = 1 - I_p(size, low).
function negative_binomial_log_interval_probability(d::CensoredNegativeBinomial)
    nb = uncensored(d)
    if d.high < 0
        d.low == 0 && return zero(float(d.μ))
        return last(log_incomplete_beta(d.size, d.low, d.size / (d.size + d.μ)))
    end
    return logsumexp(logpdf(nb, k) for k in d.low:d.high)
end

function Distributions.logpdf(d::CensoredNegativeBinomial, y::Real)
    insupport(d, y) || return oftype(float(d.μ), -Inf)
    censored_value(d, y) && return negative_binomial_log_interval_probability(d)
    return logpdf(uncensored(d), y)
end

function Distributions.cdf(d::CensoredNegativeBinomial, y::Real)
    y < 0 && return zero(float(d.μ))
    nb = uncensored(d)
    censored_value(d, y) || return cdf(nb, y)
    below = d.low > 0 ? cdf(nb, d.low - 1) : zero(float(d.μ))
    return below + exp(negative_binomial_log_interval_probability(d)) / 2
end

struct CensoredNegativeBinomialFamily <: BuiltinFamily
    variant::Int
end

builtin_family(::Type{CensoredNegativeBinomial}; variant::Integer = 0, kwargs...) =
    (CensoredNegativeBinomialFamily(checked_variant(CensoredNegativeBinomial, variant, 0:2)), kwargs)
family_name(::CensoredNegativeBinomialFamily) = "cennbinomial2"
aux_defaults(::CensoredNegativeBinomialFamily) = (E = 1.0, scale = 1.0, low = -1.0, high = -1.0)
default_link(::CensoredNegativeBinomialFamily) = LogLink()
default_hyperparameters(::CensoredNegativeBinomialFamily) =
    (size = Hyperparameter("log size for the cennbinomial2 observations (1/overdispersion)", LogTransform(), PCMGamma(7.0),
                           log(10); user_name = "size for the cennbinomial2 observations (1/overdispersion)"),)

function distribution(f::CensoredNegativeBinomialFamily, μ, θ, aux)
    low, high = aux.low, aux.high
    (isinteger(low) && isinteger(high)) || throw(DomainError((low, high), "censoring bounds must be integers"))
    size = negative_binomial_size(f.variant, θ.size, aux)
    return CensoredNegativeBinomial(aux.E * μ, size, Int(low), Int(high))
end
