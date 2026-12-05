# The Gompertz distribution (R-INLA's `gompertz` and `gompertzsurv`).
# Docs: docs/src/guide/family_parity.md.

"""
    Gompertz(λ, α)

The Gompertz distribution on `y ≥ 0` with hazard `λ exp(α y)` (`λ > 0`,
`α > 0`): cumulative hazard `H(y) = λ (exp(α y) - 1)/α`, survival
`exp(-H(y))` and density `λ exp(α y - H(y))`. As a family it is R-INLA's
`gompertz` (and `gompertzsurv` with [`SurvivalTime`](@ref) responses): the
predictor gives `λ = exp(η)` (log link, or `NegLogLink`) and the shape is
`α = exp(0.1 θ)`.

With `check_args = false` any real `α` is allowed: for `α < 0` the
distribution is defective, `P(Y = ∞) = exp(λ/α)` (a cure fraction), and for
`α = 0` it is the exponential. `Likelihood(Gompertz; defective = true)` is
R-INLA's `dgompertzsurv`, with `α = θ` (prior `N(0, precision 10)`, initial
θ = -1).
"""
struct Gompertz{T <: Real} <: ContinuousUnivariateDistribution
    λ::T
    α::T
    Gompertz{T}(λ::T, α::T) where {T <: Real} = new{T}(λ, α)
end

function Gompertz(λ::Real, α::Real; check_args::Bool = true)
    check_args && (λ > 0 && α > 0 || throw(DomainError((λ, α), "Gompertz needs λ > 0 and α > 0")))
    T = promote_type(typeof(λ), typeof(α))
    return Gompertz{T}(T(λ), T(α))
end
Gompertz() = Gompertz(1.0, 1.0)

Distributions.params(d::Gompertz) = (d.λ, d.α)
Base.minimum(::Gompertz) = 0.0
Base.maximum(::Gompertz) = Inf
Distributions.insupport(::Gompertz, y::Real) = y >= 0

# λ (exp(αy) - 1)/α, also for α ≤ 0 (the defective Gompertz).
function gompertz_cumulative_hazard(d::Gompertz, y)
    b = d.α * y
    return d.λ * y * (iszero(b) ? one(b) : expm1(b) / b)
end

function Distributions.logpdf(d::Gompertz, y::Real)
    y >= 0 || return oftype(float(d.λ), -Inf)
    return log(d.λ) + d.α * y - gompertz_cumulative_hazard(d, y)
end
Distributions.pdf(d::Gompertz, y::Real) = exp(logpdf(d, y))
Distributions.logccdf(d::Gompertz, y::Real) = y <= 0 ? zero(float(d.λ)) : -gompertz_cumulative_hazard(d, y)
Distributions.ccdf(d::Gompertz, y::Real) = exp(logccdf(d, y))
Distributions.logcdf(d::Gompertz, y::Real) = log1mexp(logccdf(d, y))
Distributions.cdf(d::Gompertz, y::Real) = -expm1(logccdf(d, y))
Distributions.quantile(d::Gompertz, p::Real) = log1p(-d.α * log1p(-p) / d.λ) / d.α
Statistics.mean(d::Gompertz) = exp(d.λ / d.α) * expint(d.λ / d.α) / d.α
Base.rand(rng::AbstractRNG, d::Gompertz) = quantile(d, rand(rng))

struct GompertzFamily <: BuiltinFamily
    defective::Bool
    survival::Bool
end

builtin_family(::Type{Gompertz}; defective::Bool = false, survival::Bool = false, kwargs...) =
    (GompertzFamily(defective, survival), kwargs)
family_name(f::GompertzFamily) = f.defective ? "dgompertzsurv" : f.survival ? "gompertzsurv" : "gompertz"
default_link(::GompertzFamily) = LogLink()

function default_hyperparameters(f::GompertzFamily)
    f.defective &&
        return (alpha = Hyperparameter("alpha_intern for dGompertz-surv", IdentityTransform(), GaussianPrior(0.0, 10.0),
                                       -1.0; user_name = "alpha parameter for dGompertz-surv"),)
    label = f.survival ? "Gompertz-surv" : "Gompertz"
    return (alpha = Hyperparameter("alpha_intern for $label", ScaledLogTransform(0.1), GaussianPrior(0.0, 1.0),
                                   f.survival ? -10.0 : -1.0; user_name = "alpha parameter for $label"),)
end

cure_defaults(f::GompertzFamily) =
    f.defective ? throw(ArgumentError("R-INLA's dgompertzsurv has no cure model")) : ("Gompertz-Cure", -5.0, -4.0)

distribution(::GompertzFamily, λ, θ, aux) = Gompertz(λ, θ.alpha; check_args = false)

"""
    INLAGompertz(λ, α, defective)

The Gompertz distribution as R-INLA evaluates it (`loglikelihood_gompertz`
and `loglikelihood_dgompertz`, inla-likelihood.c), used under
[`INLACompat`](@ref) for `gompertz`, `gompertzsurv` and `dgompertzsurv`: the
log density `log λ + αy - λH`, the CDF `1 - exp(-λH)` and the log survival
function `-λH` ([`compat_logccdf`](@ref)), with
`H = (exp(αy) - 1)/α` (for the defective version `y(exp(αy) - 1)/(αy)`, or
its series to order 15 when `|αy| ≤ 0.1`), libamath's `exp`, `log` and
`expm1` and its fused products.
"""
struct INLAGompertz <: ContinuousUnivariateDistribution
    λ::Float64
    α::Float64
    defective::Bool
end

function inla_gompertz_hazard(d::INLAGompertz, y::Float64)
    α = d.α
    d.defective || return (amath_exp(α * y) - 1.0) / α
    b = y * α
    abs(b) > 0.1 && return (y * (amath_exp(b) - 1.0)) / b
    v = 1.0
    for order in 15:-1:2
        v = 1.0 + (v * b) / order
    end
    return y * v
end
function Distributions.logpdf(d::INLAGompertz, y::Real)
    y >= 0 || return -Inf
    y = Float64(y)
    t = amath_log(d.λ) + y * d.α
    d.defective && return fma(-d.λ, inla_gompertz_hazard(d, y), t)
    return t - (d.λ * (amath_exp(d.α * y) - 1.0)) / d.α
end
function Distributions.cdf(d::INLAGompertz, y::Real)
    y > 0 || return 0.0
    d.defective && return -amath_expm1(-d.λ * inla_gompertz_hazard(d, Float64(y)))
    return -amath_expm1((-d.λ * (amath_exp(d.α * Float64(y)) - 1.0)) / d.α)
end
function compat_logccdf(d::INLAGompertz, y::Real)
    d.defective && return -d.λ * inla_gompertz_hazard(d, Float64(y))
    return (-d.λ * (amath_exp(d.α * Float64(y)) - 1.0)) / d.α
end
Base.minimum(::INLAGompertz) = 0.0
Base.maximum(::INLAGompertz) = Inf
Distributions.insupport(::INLAGompertz, y::Real) = y >= 0

function distribution(ℓ::Likelihood{GompertzFamily, LogLink}, η::Float64, θ, aux, ::INLACompat)
    α = ℓ.family.defective ? Float64(θ[1]) : amath_exp(0.1 * Float64(θ[1]))
    return INLAGompertz(amath_exp(η), α, ℓ.family.defective)
end
loglik(ℓ::Likelihood{GompertzFamily, LogLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

has_family_derivatives(::GompertzFamily, ::LogLink) = true
function family_derivatives(::GompertzFamily, y, η, θ, aux)
    t = gompertz_cumulative_hazard(Gompertz(exp(η), θ.alpha; check_args = false), y)
    return (1 - t, -t)
end
