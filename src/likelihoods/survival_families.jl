# Time-to-event families: exponential, Weibull and log-logistic, for plain
# positive responses or censored ones (SurvivalTime). The predictor gives the
# rate λ = g⁻¹(η). `survival = true` names them as R-INLA's survival versions
# (`weibullsurv`, ...). Docs: docs/src/guide/family_parity.md.

# Exponential (R-INLA `exponential`, `exponentialsurv`): rate λ.
struct ExponentialFamily <: BuiltinFamily
    survival::Bool
end

builtin_family(::Type{Exponential}; survival::Bool = false, kwargs...) = (ExponentialFamily(survival), kwargs)
family_name(f::ExponentialFamily) = f.survival ? "exponentialsurv" : "exponential"
default_link(::ExponentialFamily) = LogLink()
distribution(::ExponentialFamily, μ, θ, aux) = Exponential(inv(μ); check_args = false)
cure_defaults(::ExponentialFamily) = ("Exp-Cure", -4.0, -1.0)

has_family_derivatives(::ExponentialFamily, ::LogLink) = true
family_derivatives(::ExponentialFamily, y, η, θ, aux) = (t = y * exp(η); (1 - t, -t))

"""
    INLAExponential(λ)

The exponential distribution with rate `λ` as R-INLA evaluates it, used under
[`INLACompat`](@ref) (`loglikelihood_exp`, inla-likelihood.c): the log
density `log λ - λy`, the CDF `-expm1(-λy)`, with libamath's `log` and
`expm1`, and the log survival function `-λy` ([`compat_logccdf`](@ref)).
"""
struct INLAExponential{T <: Real} <: ContinuousUnivariateDistribution
    λ::T
end

Distributions.logpdf(d::INLAExponential, y::Real) = y >= 0 ? fma(-d.λ, Float64(y), amath_log(d.λ)) : -Inf
Distributions.cdf(d::INLAExponential, y::Real) = y > 0 ? -amath_expm1(-(d.λ * y)) : 0.0
compat_logccdf(d::INLAExponential, y::Real) = -(d.λ * y)
Base.minimum(::INLAExponential) = 0.0
Base.maximum(::INLAExponential) = Inf
Distributions.insupport(::INLAExponential, y::Real) = y >= 0

inla_exponential_rate(ℓ::Likelihood{ExponentialFamily}, η, θ, aux) = rinla_inverse_link(ℓ, η, θ, aux)
inla_exponential_rate(::Likelihood{ExponentialFamily, LogLink}, η, θ, aux) = amath_exp(η)
distribution(ℓ::Likelihood{ExponentialFamily}, η, θ, aux, ::INLACompat) =
    INLAExponential(inla_exponential_rate(ℓ, η, θ, aux))
loglik(ℓ::Likelihood{ExponentialFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

# Weibull (R-INLA `weibull`, `weibullsurv`): shape α = exp(0.1θ) and
# cumulative hazard λy^α (variant 0) or (λy)^α (variant 1).
struct WeibullFamily <: BuiltinFamily
    variant::Int
    survival::Bool
end

builtin_family(::Type{Weibull}; variant::Integer = 0, survival::Bool = false, kwargs...) =
    (WeibullFamily(checked_variant(Weibull, variant, 0:1), survival), kwargs)
family_name(f::WeibullFamily) = f.survival ? "weibullsurv" : "weibull"
default_link(::WeibullFamily) = LogLink()
default_hyperparameters(f::WeibullFamily) =
    (alpha = Hyperparameter("alpha_intern for $(family_name(f))", ScaledLogTransform(0.1), PCAlphaW(5.0), -2.0;
                            user_name = "alpha parameter for $(family_name(f))"),)
cure_defaults(::WeibullFamily) = ("Weibull-Cure", -7.0, -4.0)
check_link(f::WeibullFamily, link::Link) = link isa QuantileLink ? nothing : default_check_link(f, link)

function distribution(f::WeibullFamily, λ, θ, aux)
    α = θ.alpha
    return Weibull(α, f.variant == 0 ? λ^(-1 / α) : inv(λ); check_args = false)
end

has_family_derivatives(::WeibullFamily, ::LogLink) = true
function family_derivatives(f::WeibullFamily, y, η, θ, aux)
    α = θ.alpha
    f.variant == 0 && (t = y^α * exp(η); return (1 - t, -t))
    t = (y * exp(η))^α
    return (α * (1 - t), -α^2 * t)
end

"""
    INLAWeibull(α, λ, variant)

The Weibull distribution with shape `α` and cumulative hazard `λy^α`
(variant 0) or `(λy)^α` (variant 1) as R-INLA evaluates it, used under
[`INLACompat`](@ref) (`loglikelihood_weibull`, inla-likelihood.c): the log
density `log λ + log α + (α - 1) log y - λy^α` or
`log (λy)^α + log α - log y - (λy)^α`, the CDF `-expm1(-H)` and the log
survival function `-H` ([`compat_logccdf`](@ref)), in the rounding of
R-INLA's clang build with libamath's `log`, `pow` and `expm1` (`amath_log`,
`amath_pow`, `amath_expm1`).
"""
struct INLAWeibull{T <: Real} <: ContinuousUnivariateDistribution
    α::T
    λ::T
    variant::Int
end

INLAWeibull(α::Real, λ::Real, variant::Integer) = INLAWeibull(promote(float(α), float(λ))..., Int(variant))

function Distributions.logpdf(d::INLAWeibull, y::Real)
    y > 0 || return -Inf
    α, λ, y = d.α, d.λ, Float64(y)
    ly, lα = amath_log(y), amath_log(α)
    d.variant == 0 && return fma(-λ, amath_pow(y, α), amath_log(λ) + fma(α - 1.0, ly, lα))
    ypow = amath_pow(λ * y, α)
    return (amath_log(ypow) + (lα - ly)) - ypow
end

function Distributions.cdf(d::INLAWeibull, y::Real)
    y > 0 || return 0.0
    y = Float64(y)
    H = d.variant == 0 ? d.λ * amath_pow(y, d.α) : amath_pow(d.λ * y, d.α)
    return -amath_expm1(-H)
end
function compat_logccdf(d::INLAWeibull, y::Real)
    y = Float64(y)
    return d.variant == 0 ? -(d.λ * amath_pow(y, d.α)) : -amath_pow(d.λ * y, d.α)
end

Base.minimum(::INLAWeibull) = 0.0
Base.maximum(::INLAWeibull) = Inf
Distributions.insupport(::INLAWeibull, y::Real) = y > 0

# The rate as R-INLA's link computes it from η, for the shape α: exp(η) for
# the log link (the quantile link is in parameterised_links.jl).
inla_weibull_rate(ℓ::Likelihood{WeibullFamily}, η, θ, aux, α) = inverse_link(ℓ, η, θ, aux)
inla_weibull_rate(::Likelihood{WeibullFamily, LogLink}, η, θ, aux, α) = amath_exp(η)

function distribution(ℓ::Likelihood{WeibullFamily}, η, θ, aux, ::INLACompat)
    α = amath_exp(0.1 * θ[1])
    return INLAWeibull(α, inla_weibull_rate(ℓ, η, θ, aux, α), ℓ.family.variant)
end

loglik(ℓ::Likelihood{WeibullFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

# Log-logistic (R-INLA `loglogistic`, `loglogisticsurv`): shape α = exp(θ)
# and CDF 1/(1 + λy^(-α)) (variant 0) or 1/(1 + (λy)^(-α)) (variant 1). With
# the option `quantile = q` it is R-INLA's `qloglogistic` (`qloglogisticsurv`):
# g⁻¹(η) is the q-quantile y_q, and the CDF 1/(1 + (1/q - 1)(y_q/y)^α) (the
# same in both variants).
struct LogLogisticFamily <: BuiltinFamily
    variant::Int
    quantile::Union{Nothing, Float64}
    survival::Bool
end

function builtin_family(::Type{LogLogistic}; variant::Integer = 0, quantile::Union{Nothing, Real} = nothing,
                        survival::Bool = false, kwargs...)
    quantile === nothing || 0 < quantile < 1 ||
        throw(ArgumentError("the quantile level must be in (0, 1), got $quantile"))
    return (LogLogisticFamily(checked_variant(LogLogistic, variant, 0:1), quantile, survival), kwargs)
end
family_name(f::LogLogisticFamily) = (f.quantile === nothing ? "" : "q") * (f.survival ? "loglogisticsurv" : "loglogistic")
default_link(::LogLogisticFamily) = LogLink()
default_hyperparameters(f::LogLogisticFamily) =
    (alpha = Hyperparameter("log alpha for $(family_name(f)) observations", LogTransform(), LogGamma(25.0, 25.0), 1.0;
                            user_name = "alpha for $(family_name(f)) observations"),)
cure_defaults(f::LogLogisticFamily) = (f.quantile === nothing ? "logLogistic-Cure" : "qlogLogistic-Cure", -5.0, -4.0)

function distribution(f::LogLogisticFamily, λ, θ, aux)
    α = θ.alpha
    q = f.quantile
    q === nothing || return LogLogistic(λ * (1 / q - 1)^(1 / α), α; check_args = false)
    return LogLogistic(f.variant == 0 ? λ^(1 / α) : inv(λ), α; check_args = false)
end

"""
    INLALogLogistic(λ, α, variant)

The log-logistic distribution as R-INLA evaluates it (`loglikelihood_loglogistic`
and `loglikelihood_qloglogistic`, inla-likelihood.c), used under
[`INLACompat`](@ref) for `loglogistic`, `qloglogistic` and their survival
versions: the CDF `1/(1 + λy^{-α})` (variant 0) or `1/(1 + (λy)^{-α})`
(variant 1), its log survival function `-log1p(1/w)` for the CDF `1/(1 + w)`
([`compat_logccdf`](@ref)) and its log density, with R-INLA's λ (the quantile versions'
from the quantile `y_q`: `(1/q - 1) y_qᵅ`, or `(1/(1/q - 1))^{1/α}/y_q`),
libamath's `exp`, `log`, `log1p` and `pow`, and its fused products.
"""
struct INLALogLogistic <: ContinuousUnivariateDistribution
    λ::Float64
    α::Float64
    variant::Int
end

function Distributions.logpdf(d::INLALogLogistic, y::Real)
    y > 0 || return -Inf
    λ, α, y = d.λ, d.α, Float64(y)
    ly, lα = amath_log(y), amath_log(α)
    if d.variant == 0
        return fma(-2.0, amath_log1p(λ * amath_pow(y, -α)), fma(-α - 1.0, ly, amath_log(λ)) + lα)
    end
    λy = λ * y
    return fma(-2.0, amath_log1p(amath_pow(λy, -α)), (fma(-α, amath_log(λy), lα) - ly))
end
function Distributions.cdf(d::INLALogLogistic, y::Real)
    y > 0 || return 0.0
    d.variant == 0 && return 1.0 / fma(d.λ, amath_pow(Float64(y), -d.α), 1.0)
    return 1.0 / (1.0 + amath_pow(d.λ * Float64(y), -d.α))
end
# log S = -log1p(1/w) for the CDF 1/(1 + w), exact in both tails
function compat_logccdf(d::INLALogLogistic, y::Real)
    d.variant == 0 && return -amath_log1p(1.0 / (d.λ * amath_pow(Float64(y), -d.α)))
    return -amath_log1p(1.0 / amath_pow(d.λ * Float64(y), -d.α))
end
Base.minimum(::INLALogLogistic) = 0.0
Base.maximum(::INLALogLogistic) = Inf
Distributions.insupport(::INLALogLogistic, y::Real) = y > 0

function distribution(ℓ::Likelihood{LogLogisticFamily, LogLink}, η::Float64, θ, aux, ::INLACompat)
    f = ℓ.family
    α = amath_exp(Float64(θ[1]))
    μ = amath_exp(η)
    f.quantile === nothing && return INLALogLogistic(μ, α, f.variant)
    qq = 1.0 / f.quantile - 1.0
    f.variant == 0 && return INLALogLogistic(qq * amath_pow(μ, α), α, 0)
    return INLALogLogistic(1.0 / μ * amath_pow(1.0 / qq, 1.0 / α), α, 1)
end
loglik(ℓ::Likelihood{LogLogisticFamily, LogLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)
