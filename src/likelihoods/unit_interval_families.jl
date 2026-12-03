# Families on the unit interval: R-INLA's simplex, qkumar and obeta.
# Docs: docs/src/guide/family_parity.md.

"""
    SimplexDistribution(μ, λ)

The simplex distribution of Barndorff-Nielsen and Jørgensen on `0 < y < 1`,
with mean `μ` and precision `λ`:

    f(y) = √(λ / (2π [y(1 - y)]³)) exp(-λ (y - μ)² / (2 y (1 - y) μ² (1 - μ)²)).

As a family it is R-INLA's `simplex`, with `μ = g⁻¹(η)` (logit link by
default) and `λ = scale·exp(θ)` (prior log-gamma(1, 5·10⁻⁵), initial θ = 4).
R-INLA computes no PIT values for it (reporting 0); here they are `P(Y ≤ y)`,
by quadrature of the density.
"""
struct SimplexDistribution{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    λ::T
end
SimplexDistribution(μ::Real, λ::Real) = SimplexDistribution(promote(μ, λ)...)

Distributions.params(d::SimplexDistribution) = (d.μ, d.λ)
Base.minimum(::SimplexDistribution) = 0.0
Base.maximum(::SimplexDistribution) = 1.0
Distributions.insupport(::SimplexDistribution, y::Real) = 0 < y < 1
Statistics.mean(d::SimplexDistribution) = d.μ

function Distributions.logpdf(d::SimplexDistribution, y::Real)
    insupport(d, y) || return oftype(float(d.μ), -Inf)
    v = y * (1 - y)
    w = d.μ * (1 - d.μ)
    return (log(d.λ) - log(2π) - 3 * log(v)) / 2 - d.λ * (y - d.μ)^2 / (2 * v * w^2)
end
Distributions.pdf(d::SimplexDistribution, y::Real) = exp(logpdf(d, y))
function Distributions.cdf(d::SimplexDistribution, y::Real)
    y <= 0 && return zero(float(d.μ))
    y >= 1 && return one(float(d.μ))
    f(t) = pdf(d, t)
    return min(one(float(d.μ)), first(y > d.μ ? quadgk(f, 0, d.μ, y; rtol = 1e-10) : quadgk(f, 0, y; rtol = 1e-10)))
end

struct SimplexFamily <: BuiltinFamily end

builtin_family(::Type{SimplexDistribution}; kwargs...) = (SimplexFamily(), kwargs)
family_name(::SimplexFamily) = "simplex"
aux_defaults(::SimplexFamily) = (scale = 1.0,)
default_link(::SimplexFamily) = LogitLink()
default_hyperparameters(::SimplexFamily) =
    (precision = Hyperparameter("Log precision for the Simplex observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "Precision for the Simplex observations"),)
distribution(::SimplexFamily, μ, θ, aux) = SimplexDistribution(μ, aux.scale * θ.precision)

# R-INLA's evaluation (loglikelihood_simplex), for INLACompat: log τ = θ + log(scale),
# τ = exp(θ) scale, ½ log τ - ½(log 2π + 3 log(y(1 - y))) - τ(y - μ)²/(2y(1 - y)(μ(1 - μ))²),
# with R-INLA's inverse link, libamath and its fused products.
function loglik(ℓ::Likelihood{SimplexFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    w = Float64(aux.scale)
    logτ, τ = Float64(θ[1]) + amath_log(w), amath_exp(Float64(θ[1])) * w
    μ, y = rinla_inverse_link(ℓ, η, θ, aux), Float64(y)
    yy, m, r = y * (1.0 - y), μ * (1.0 - μ), y - μ
    return (0.5 * logτ - 0.5 * fma(3.0, amath_log(yy), 1.8378770664093453)) - (τ * (r * r)) / ((2.0 * yy) * (m * m))
end

# Kumaraswamy (R-INLA `qkumar`): the option `quantile = q` (required, R-INLA's
# control.link quantile) makes κ = g⁻¹(η) the q-quantile (logit link by
# default), and the precision φ = exp(0.1θ) sets the shapes
# b = log(1 - q)/log(1 - exp(-φ)) and a = -φ/log κ, so that
# 1 - (1 - κᵃ)ᵇ = q. Distributions.jl's Kumaraswamy(a, b) has density
# a b yᵃ⁻¹ (1 - yᵃ)ᵇ⁻¹.
struct KumaraswamyFamily <: BuiltinFamily
    quantile::Float64
end

function builtin_family(::Type{Kumaraswamy}; quantile = nothing, kwargs...)
    (quantile !== nothing && 0 < quantile < 1) ||
        throw(ArgumentError("the Kumaraswamy family (R-INLA's qkumar) needs a quantile level `quantile` in (0, 1)"))
    return (KumaraswamyFamily(quantile), kwargs)
end
family_name(::KumaraswamyFamily) = "qkumar"
default_link(::KumaraswamyFamily) = LogitLink()
default_hyperparameters(::KumaraswamyFamily) =
    (precision = Hyperparameter("log precision for qkumar observations", ScaledLogTransform(0.1), LogGamma(1.0, 0.1), 1.0;
                                user_name = "precision for qkumar observations"),)

function distribution(f::KumaraswamyFamily, κ, θ, aux)
    φ = θ.precision
    b = log1p(-f.quantile) / log1mexp(-φ)
    return Kumaraswamy(-φ / log(κ), b; check_args = false)
end

# R-INLA's arithmetic (loglikelihood_qkumar), with libamath's pow: b from
# φ = exp(0.1θ), a = log1p(-(1 - q)^(1/b))/log κ (-φ/log κ up to rounding),
# log a + log b + (a - 1) log y + (b - 1) log1p(-yᵃ) (fused), and the CDF
# 1 - (1 - yᵃ)ᵇ.
function inla_qkumar_shapes(ℓ::Likelihood{KumaraswamyFamily}, η::Float64, θ, aux)
    q = ℓ.family.quantile
    φ = amath_exp(0.1 * θ[1])
    b = amath_log1p(-q) / amath_log1p(-amath_exp(-φ))
    a = amath_log1p(-amath_pow(1.0 - q, 1.0 / b)) / amath_log(rinla_inverse_link(ℓ, η, θ, aux))
    return a, b
end

function loglik(ℓ::Likelihood{KumaraswamyFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    a, b = inla_qkumar_shapes(ℓ, η, θ, aux)
    y = Float64(y)
    return fma(b - 1.0, amath_log1p(-amath_pow(y, a)), fma(amath_log(y), a - 1.0, amath_log(b) + amath_log(a)))
end

function likelihood_cdf(ℓ::Likelihood{KumaraswamyFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    a, b = inla_qkumar_shapes(ℓ, η, θ, aux)
    return 1.0 - amath_pow(1.0 - amath_pow(Float64(y), a), b)
end

"""
    OrderedBeta(μ, φ, p0, p1)

The ordered beta distribution of Kubinec on `0 ≤ y ≤ 1`: `y = 0` with
probability `p0`, `y = 1` with probability `p1`, and otherwise a draw from
`Beta(μφ, (1 - μ)φ)`. Its log-likelihood is `log p0`, `log p1` or
`log(1 - p0 - p1)` plus the beta log-density.

As a family it is R-INLA's `obeta`: `μ = g⁻¹(η)` (logit link by default),
`p0 = 1 - g⁻¹(η - k₁)` and `p1 = g⁻¹(η - k₂)` with cut-points
`k₁ = c - w` and `k₂ = c + w`, the precision `φ = scale·exp(θ₁)` (prior
log-gamma(1, 0.1), initial θ₁ = log 10), the location `c = θ₂` (prior
`N(0, precision 10)`) and the width `w = exp(θ₃)` (prior log-gamma(1, 1)).
Under [`INLACompat`](@ref) the log-likelihood is R-INLA's, which holds the
probability of the continuous part and the beta's shapes at `2⁻²³` or above.
"""
struct OrderedBeta{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    φ::T
    p0::T
    p1::T
end
OrderedBeta(μ::Real, φ::Real, p0::Real, p1::Real) = OrderedBeta(promote(μ, φ, p0, p1)...)

Distributions.params(d::OrderedBeta) = (d.μ, d.φ, d.p0, d.p1)
Base.minimum(::OrderedBeta) = 0.0
Base.maximum(::OrderedBeta) = 1.0
Distributions.insupport(::OrderedBeta, y::Real) = 0 <= y <= 1
ordered_beta_continuous(d::OrderedBeta) = Beta(d.μ * d.φ, (1 - d.μ) * d.φ)

function Distributions.logpdf(d::OrderedBeta, y::Real)
    insupport(d, y) || return oftype(float(d.μ), -Inf)
    y == 0 && return log(d.p0)
    y == 1 && return log(d.p1)
    return log1p(-(d.p0 + d.p1)) + logpdf(ordered_beta_continuous(d), y)
end
function Distributions.cdf(d::OrderedBeta, y::Real)
    y < 0 && return zero(d.μ)
    y >= 1 && return one(d.μ)
    return d.p0 + (1 - d.p0 - d.p1) * cdf(ordered_beta_continuous(d), y)
end
Statistics.mean(d::OrderedBeta) = d.p1 + (1 - d.p0 - d.p1) * d.μ

struct OrderedBetaFamily <: BuiltinFamily end

builtin_family(::Type{OrderedBeta}; kwargs...) = (OrderedBetaFamily(), kwargs)
family_name(::OrderedBetaFamily) = "obeta"
aux_defaults(::OrderedBetaFamily) = (scale = 1.0,)
default_link(::OrderedBetaFamily) = LogitLink()
default_hyperparameters(::OrderedBetaFamily) =
    (precision = Hyperparameter("intern precision-parameter for the obeta observations", LogTransform(), LogGamma(1.0, 0.1),
                                log(10); user_name = "precision parameter for the obeta observations"),
     location = Hyperparameter("offset location-parameter for the obeta observations", IdentityTransform(),
                               GaussianPrior(0.0, 10.0), 0.0; user_name = "offset location-parameter for the obeta observations"),
     width = Hyperparameter("intern offset width-parameter for the obeta observations", LogTransform(), LogGamma(1.0, 1.0),
                            0.0; user_name = "offset width-parameter for the obeta observations"))

# The cut-points shift η, so the family needs the link itself.
function distribution(ℓ::Likelihood{OrderedBetaFamily}, η, θ, aux)
    c, w = θ[2], exp(θ[3])
    _, p0 = link_probabilities(ℓ, η - (c - w), θ, aux)
    p1, _ = link_probabilities(ℓ, η - (c + w), θ, aux)
    return OrderedBeta(inverse_link(ℓ, η, θ, aux), aux.scale * exp(θ[1]), p0, p1)
end

# R-INLA's arithmetic (loglikelihood_obeta): the probability of the continuous
# part and the beta's shapes held at ε = 2⁻²³ or above, log B(a, b) R-INLA's vectorised one (inla_lbeta_m) or -log min(a, b)
# when that is at most ε, and the sum fused; its CDF takes Rmath's pbeta.
function loglik(ℓ::Likelihood{OrderedBetaFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y = Float64(y)
    c, w = Float64(θ[2]), amath_exp(Float64(θ[3]))
    y == 0.0 && return amath_log1p(-rinla_inverse_link(ℓ, η - (c - w), θ, aux))
    y == 1.0 && return amath_log1p(rinla_inverse_link(ℓ, η - (c + w), θ, aux) - 1.0)
    ε = Float64(eps(Float32))
    φ = amath_exp(Float64(θ[1])) * aux.scale
    μ = rinla_inverse_link(ℓ, η, θ, aux)
    low, high = rinla_inverse_link(ℓ, η - (c - w), θ, aux), rinla_inverse_link(ℓ, η - (c + w), θ, aux)
    a, b = c_fmax(ε, μ * φ), c_fmax(ε, φ - μ * φ)
    lbeta = c_fmin(a, b) <= ε ? -amath_log(c_fmin(a, b)) : inla_lbeta_m(a, b)
    return fma(b - 1.0, amath_log1p(-y), fma(a - 1.0, amath_log1p(y - 1.0), amath_log(c_fmax(ε, low - high)) - lbeta))
end

function likelihood_cdf(ℓ::Likelihood{OrderedBetaFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y = Float64(y)
    c, w = Float64(θ[2]), amath_exp(Float64(θ[3]))
    low = rinla_inverse_link(ℓ, η - (c - w), θ, aux)
    y == 0.0 && return 1.0 - low
    y == 1.0 && return 1.0
    high = rinla_inverse_link(ℓ, η - (c + w), θ, aux)
    φ = amath_exp(Float64(θ[1])) * aux.scale
    μ = rinla_inverse_link(ℓ, η, θ, aux)
    return fma(low - high, rmath_pbeta(y, μ * φ, φ - μ * φ), 1.0 - low)
end
