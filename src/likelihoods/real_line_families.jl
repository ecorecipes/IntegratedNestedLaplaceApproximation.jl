# Families on the real line: R-INLA's logistic, exppower, agaussian, ggaussian,
# ggaussianS, gaussianjw and logperiodogram.
# Docs: docs/src/guide/family_parity.md.

# Logistic (R-INLA `logistic`): Distributions.jl's Logistic(μ, 1/κ) with
# μ = g⁻¹(η) (identity link) and κ = scale·τ·π/√3, τ = exp(θ). R-INLA calls τ
# the precision, and its documentation gives the variance as 1/(scale·τ), but
# its density (and code) has standard deviation 1/(scale·τ).
struct LogisticFamily <: BuiltinFamily end

builtin_family(::Type{Logistic}; kwargs...) = (LogisticFamily(), kwargs)
family_name(::LogisticFamily) = "logistic"
aux_defaults(::LogisticFamily) = (scale = 1.0,)
default_hyperparameters(::LogisticFamily) =
    (precision = Hyperparameter("log precision for the logistic observations", LogTransform(), LogGamma(1.0, 5e-5), 1.0;
                                user_name = "precision for the logistic observations"),)
distribution(::LogisticFamily, μ, θ, aux) = Logistic(μ, sqrt(3) / (π * aux.scale * θ.precision))

# Distributions.jl's logpdf of the Logistic, u - 2 log(1 + eᵘ) - log s with
# u = -|z|, z = (y - μ)/s, whose values it gives, with the two signs of z as
# two analytic branches. Through `abs`, nested dual numbers can take the two
# signs at different levels at z = 0 (ForwardDiff's `signbit` of a dual number
# breaks a tie on its partials), and the curvature at a zero residual had the
# wrong sign: +1/(2s²) for -1/(2s²).
function loglik(ℓ::Likelihood{LogisticFamily}, y::Real, η, θ, aux)
    d = distribution(ℓ, η, θ, aux)
    z = (y - d.μ) / d.θ
    return (z >= 0 ? -z - 2 * log1pexp(-z) : z - 2 * log1pexp(z)) - log(d.θ)
end

# R-INLA's evaluation (loglikelihood_logistic), for INLACompat: κ = τ·scale·π/√3,
# log κ - κ(y - μ) - 2 log1p(exp(-κ(y - μ))) and the CDF 1/(1 + exp(-κ(y - μ))),
# with libamath's exp, log and log1p and its fused last product.
function inla_logistic_rate(ℓ::Likelihood{LogisticFamily}, θ, aux)
    return (amath_exp(Float64(θ[1])) * Float64(aux.scale)) * 1.8137993642342178
end
function loglik(ℓ::Likelihood{LogisticFamily, IdentityLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    κ = inla_logistic_rate(ℓ, θ, aux)
    t = (Float64(y) - η) * κ
    return fma(-2.0, amath_log1p(amath_exp(-t)), amath_log(κ) - t)
end
function likelihood_cdf(ℓ::Likelihood{LogisticFamily, IdentityLink}, y::Real, η, θ, aux, ::INLACompat)
    κ = inla_logistic_rate(ℓ, θ, aux)
    return 1.0 / (1.0 + amath_exp(-κ * (Float64(y) - Float64(η))))
end

# Exponential power (R-INLA `exppower`): Distributions.jl's
# PGeneralizedGaussian(μ, α, β) with μ = g⁻¹(η) (identity link), standard
# deviation σ = 1/√(scale·τ), τ = exp(θ₁), power β = 1 + exp(θ₂) and
# α = σ √(Γ(1/β)/Γ(3/β)).
struct ExpPowerFamily <: BuiltinFamily end

builtin_family(::Type{PGeneralizedGaussian}; kwargs...) = (ExpPowerFamily(), kwargs)
family_name(::ExpPowerFamily) = "exppower"
aux_defaults(::ExpPowerFamily) = (scale = 1.0,)
default_hyperparameters(::ExpPowerFamily) =
    (precision = Hyperparameter("Log precision for exponential power observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "Precision for exponential power observations"),
     power = Hyperparameter("Log power for exponential power observations", ShiftedLogTransform(1.0), GaussianPrior(0.0, 100.0),
                            0.0; user_name = "Power for exponential power observations"))

# α and β from the internal θ.
function exppower_scale_power(θ, aux)
    β = 1 + exp(θ[2])
    return exp((loggamma(1 / β) - loggamma(3 / β) - θ[1] - log(aux.scale)) / 2), β
end

function distribution(ℓ::Likelihood{ExpPowerFamily}, η, θ, aux)
    α, β = exppower_scale_power(θ, aux)
    return PGeneralizedGaussian(inverse_link(ℓ, η, θ, aux), α, β; check_args = false)
end

# Distributions.jl's logpdf, log(β/(2α)) - log Γ(1/β) - (|y - μ|/α)^β, whose
# values it gives, with |y - μ| in two analytic branches, as the logistic's:
# at the initial power β = 2 the curvature at a zero residual had the wrong
# sign. β is not promoted to the type of μ, so that the third derivative there
# is that of a constant power. (For β ≠ 2 the density is not smooth at a zero
# residual.)
function loglik(ℓ::Likelihood{ExpPowerFamily}, y::Real, η, θ, aux)
    α, β = exppower_scale_power(θ, aux)
    r = y - inverse_link(ℓ, η, θ, aux)
    return log(β / (2 * α)) - loggamma(1 / β) - ((r >= 0 ? r : -r) / α)^β
end

"""
    INLAExpPower(μ, α, β)

The exponential power distribution with location `μ`, scale `α` and power
`β` as R-INLA evaluates it (`loglikelihood_exppower`, inla-likelihood.c),
used under [`INLACompat`](@ref): the log-density
`log(β/(2α)) - log Γ(1/β) - (|y - μ|/α)^β`, with R-INLA's `log Γ`
([`inla_lgamma_fast`](@ref)) and libamath's exponential, logarithm and power,
and the distribution function `(1 + sign(y - μ) P(1/β, |y - μ|^β/α^β))/2`
(Rmath's `pgamma`) for its PIT values.
"""
struct INLAExpPower{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    ialpha::Float64
    β::Float64
    logZ::Float64
end

function INLAExpPower(μ::Real, θ, scale::Real)
    β = 1.0 + amath_exp(θ[2])
    σ = amath_exp(-0.5 * (θ[1] + amath_log(Float64(scale))))
    lg1 = inla_lgamma_fast(1.0 / β)
    α = σ * amath_exp(0.5 * (lg1 - inla_lgamma_fast(3.0 / β)))
    return INLAExpPower(μ, 1.0 / α, β, amath_log(β / (2.0 * α)) - lg1)
end

Distributions.logpdf(d::INLAExpPower, y::Real) = d.logZ - amath_pow(abs(y - d.μ) * d.ialpha, d.β)
function Distributions.cdf(d::INLAExpPower, y::Real)
    r = y - d.μ
    P = rmath_pgamma(amath_pow(abs(r), d.β), 1.0 / d.β, 1.0 / amath_pow(d.ialpha, d.β))
    return 0.5 * (r >= 0 ? 1.0 + P : 1.0 - P)
end
Base.minimum(::INLAExpPower) = -Inf
Base.maximum(::INLAExpPower) = Inf
Distributions.insupport(::INLAExpPower, y::Real) = isfinite(y)
Base.rand(rng::AbstractRNG, d::INLAExpPower) = rand(rng, PGeneralizedGaussian(d.μ, 1 / d.ialpha, d.β))

# The location as R-INLA computes it: its link's (see quantile_links.jl for
# the quantile link), the identity's η itself.
inla_exppower_location(ℓ::Likelihood{ExpPowerFamily}, η, θ, aux) = inverse_link(ℓ, η, θ, aux)

distribution(ℓ::Likelihood{ExpPowerFamily}, η, θ, aux, ::INLACompat) =
    INLAExpPower(inla_exppower_location(ℓ, η, θ, aux), θ, aux.scale)
loglik(ℓ::Likelihood{ExpPowerFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

"""
    AGaussian

R-INLA's `agaussian` family, aggregated Gaussian observations: replicates
`y₁, …, yₙ` of a Gaussian with mean `μ = g⁻¹(η)` (identity link) and
precisions `sᵢτ`, `τ = exp(θ)` (prior log-gamma(1, 5·10⁻⁵), initial θ = 4),
summarised by the response `ȳ = Σ sᵢyᵢ/m` and the auxiliary data
`v = Σ sᵢyᵢ²/m - ȳ²`, `ldet = ½ Σ log sᵢ`, `m = Σ sᵢ` and `n` (R-INLA's
`inla.agaussian`). The log-likelihood is that of the replicates,

    -(n/2) log 2π + (n/2) log τ + ldet - mτ((ȳ - μ)² + v)/2,

and the distribution of `ȳ` is `Normal(μ, 1/√(mτ))`. R-INLA's PIT values
use `(ȳ - μ) m τ` where `(ȳ - μ) √(mτ)` belongs (inla-likelihood.c,
`loglikelihood_agaussian`), a bug; both numerics use `(ȳ - μ) √(mτ)`, with
R-INLA's fast normal CDF under [`INLACompat`](@ref).
"""
abstract type AGaussian <: ContinuousUnivariateDistribution end

struct AGaussianFamily <: BuiltinFamily end

builtin_family(::Type{AGaussian}; kwargs...) = (AGaussianFamily(), kwargs)
family_name(::AGaussianFamily) = "agaussian"
aux_defaults(::AGaussianFamily) = (v = 0.0, ldet = 0.0, m = 1.0, n = 1.0)
gaussian_family(::AGaussianFamily) = true
default_hyperparameters(::AGaussianFamily) =
    (precision = Hyperparameter("Log precision for the AggGaussian observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "Precision for the AggGaussian observations"),)
distribution(::AGaussianFamily, μ, θ, aux) = Normal(μ, 1 / sqrt(aux.m * θ.precision))
loglik(ℓ::Likelihood{AGaussianFamily}, y::Real, η, θ, aux) =
    aux.n * LOG_NORMC_GAUSSIAN + aux.n / 2 * θ[1] + aux.ldet -
    aux.m * exp(θ[1]) * ((y - inverse_link(ℓ, η, θ, aux))^2 + aux.v) / 2
likelihood_cdf(ℓ::Likelihood{AGaussianFamily}, y::Real, η, θ, aux, ::INLACompat) =
    inla_cdf_normal_fast((y - inverse_link(ℓ, η, θ, aux)) * sqrt(aux.m * exp(θ[1])))
# R-INLA's evaluation (loglikelihood_agaussian), for INLACompat, with libamath
# and its fused products.
function loglik(ℓ::Likelihood{AGaussianFamily, IdentityLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    n, m, logτ = Float64(aux.n), Float64(aux.m), Float64(θ[1])
    r = Float64(y) - η
    return fma(-((0.5 * m) * amath_exp(logτ)), fma(r, r, Float64(aux.v)),
               fma(n, LOG_NORMC_GAUSSIAN, (n / 2.0) * logτ) + Float64(aux.ldet))
end

"""
    GGaussian

R-INLA's `ggaussian` family: a Gaussian with mean `g⁻¹(η)` (identity link)
and precision `scale·exp(β₁z₁ + ⋯ + β_K z_K)`, a second linear predictor of
covariates given as auxiliary data `z1`, …, `zK` or, as R-INLA's
`inla.mdata(y, scale, z₁, …, z_K)`, with `scale` in an [`MData`](@ref)
response `mdata(y, scale, z₁, …)`; `K` is the option `covariates`. The
coefficients `beta1`, …, `betaK` are hyperparameters: `β₁` with prior
`N(9.33, precision 0.61)` (close to the Gaussian's log-gamma prior on the
log precision when `z₁ = 1`) and initial value 4, the others `N(0, precision 10)`.
Under [`INLACompat`](@ref) its PIT values use R-INLA's fast normal CDF.
"""
abstract type GGaussian <: ContinuousUnivariateDistribution end

struct GGaussianFamily <: BuiltinFamily
    covariates::Int
end

function builtin_family(F::Type{GGaussian}; covariates::Integer = 1, kwargs...)
    1 <= covariates <= 10 || throw(ArgumentError("$F needs 1 to 10 covariates, got $covariates"))
    return (GGaussianFamily(covariates), kwargs)
end
family_name(::GGaussianFamily) = "ggaussian"
aux_defaults(f::GGaussianFamily) =
    merge((scale = 1.0,), NamedTuple{simple_covariates(f.covariates)}(ntuple(_ -> 0.0, f.covariates)))
gaussian_family(::GGaussianFamily) = true
function default_hyperparameters(f::GGaussianFamily)
    # R-INLA's tag "beta%1d for ggaussian%1s observations" pads the empty suffix to a space.
    hyper = ntuple(f.covariates) do k
        Hyperparameter("beta$k for ggaussian  observations", IdentityTransform(),
                       k == 1 ? GaussianPrior(9.33, 0.61) : GaussianPrior(0.0, 10.0), k == 1 ? 4.0 : 0.0)
    end
    return NamedTuple{ntuple(k -> Symbol("beta$k"), f.covariates)}(hyper)
end

function distribution(ℓ::Likelihood{GGaussianFamily}, η, θ, aux)
    logτ = log(aux.scale) + sum(θ[k] * getfield(aux, Symbol("z$k")) for k in 1:ℓ.family.covariates)
    return Normal(inverse_link(ℓ, η, θ, aux), exp(-logτ / 2))
end

# R-INLA's arithmetic (loglikelihood_ggaussian): the precision τ = scale·exp(s)
# of the simple predictor s = Σβₖzₖ (fused), and LOG_NORMC + ½ log τ - ½τ(μ - y)²
# (fused).
function inla_ggaussian_precision(ℓ::Likelihood{GGaussianFamily}, θ, aux)
    s = 0.0
    for k in 1:ℓ.family.covariates
        s = fma(Float64(θ[k]), Float64(getfield(aux, Symbol("z$k"))), s)
    end
    return amath_exp(s) * Float64(aux.scale)
end

function loglik(ℓ::Likelihood{GGaussianFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    τ = inla_ggaussian_precision(ℓ, θ, aux)
    r = rinla_inverse_link(ℓ, η, θ, aux) - Float64(y)
    return fma(τ * -0.5, r * r, fma(amath_log(τ), 0.5, LOG_NORMC_GAUSSIAN))
end

likelihood_cdf(ℓ::Likelihood{GGaussianFamily}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_cdf_normal_fast((Float64(y) - rinla_inverse_link(ℓ, η, θ, aux)) * sqrt(inla_ggaussian_precision(ℓ, θ, aux)))

"""
    GGaussianS

R-INLA's `ggaussianS` family: a Gaussian with precision `g⁻¹(η)` (log link)
and mean `z_offset + β₁z₁ + ⋯ + β_K z_K`, a second linear predictor of
covariates given as auxiliary data `z_offset`, `z1`, …, `zK` or, as R-INLA's
`inla.mdata(y, offset, z₁, …, z_K)`, in an [`MData`](@ref) response
`mdata(y, offset, z₁, …)`; `K` is the option `covariates`. The
coefficients `beta1`, …, `betaK` are hyperparameters (prior
`N(0, precision 0.001)`, initial 0). Under [`INLACompat`](@ref) its PIT
values use R-INLA's fast normal CDF.
"""
abstract type GGaussianS <: ContinuousUnivariateDistribution end

struct GGaussianSFamily <: BuiltinFamily
    covariates::Int
end

function builtin_family(F::Type{GGaussianS}; covariates::Integer = 1, kwargs...)
    1 <= covariates <= 10 || throw(ArgumentError("$F needs 1 to 10 covariates, got $covariates"))
    return (GGaussianSFamily(covariates), kwargs)
end
family_name(::GGaussianSFamily) = "ggaussianS"
aux_defaults(f::GGaussianSFamily) = simple_aux_defaults(f.covariates)
default_link(::GGaussianSFamily) = LogLink()
default_hyperparameters(f::GGaussianSFamily) =
    NamedTuple{ntuple(k -> Symbol("beta$k"), f.covariates)}(ntuple(k -> Hyperparameter("beta$k for ggaussianS observations",
                                                                                         IdentityTransform(),
                                                                                         GaussianPrior(0.0, 0.001), 0.0),
                                                                    f.covariates))

distribution(ℓ::Likelihood{GGaussianSFamily}, η, θ, aux) =
    Normal(simple_predictor(θ, aux, ℓ.family.covariates), 1 / sqrt(inverse_link(ℓ, η, θ, aux)))

# R-INLA's arithmetic (loglikelihood_ggaussianS): the mean
# m = z_offset + Σβₖzₖ (fused), and LOG_NORMC + ½ log τ - ½τ(y - m)² (fused)
# with τ = g⁻¹(η), log τ = η itself with the log link.
function inla_ggaussianS_mean(ℓ::Likelihood{GGaussianSFamily}, θ, aux)
    m = Float64(aux.z_offset)
    for k in 1:ℓ.family.covariates
        m = fma(Float64(θ[k]), Float64(getfield(aux, Symbol("z$k"))), m)
    end
    return m
end

function loglik(ℓ::Likelihood{GGaussianSFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    r = Float64(y) - inla_ggaussianS_mean(ℓ, θ, aux)
    ℓ.link isa LogLink && return fma(-(amath_exp(η) * 0.5), r * r, fma(η, 0.5, LOG_NORMC_GAUSSIAN))
    τ = rinla_inverse_link(ℓ, η, θ, aux)
    return fma(-(τ * 0.5), r * r, fma(amath_log(τ), 0.5, LOG_NORMC_GAUSSIAN))
end

likelihood_cdf(ℓ::Likelihood{GGaussianSFamily}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_cdf_normal_fast((Float64(y) - inla_ggaussianS_mean(ℓ, θ, aux)) * sqrt(rinla_inverse_link(ℓ, η, θ, aux)))

"""
    GaussianJW

R-INLA's `gaussianjw` family, for an estimated probability `y` and its
estimated variance `v` (auxiliary data, with `n` and `df`, R-INLA's
`inla.mdata(y, v, n, df)`): `y ~ N(p, V)` with `p = g⁻¹(η)` (logit link by
default) and `V = exp(β₁ + β₂ log(p(1 - p)) + β₃ log n)`, and independently
`df·v/V ~ χ²(df)`. The coefficients are hyperparameters with priors
`N(0, 100)`, `N(1, 100)` and `N(-1, 100)` (precisions) at their means
initially; `β = (0, 1, -1)` is the normal approximation of a binomial
proportion. R-INLA's log-likelihood omits the Jacobian `log(df/V)` of the
density of `v`, which depends on `η` and `β` (inla-likelihood.c,
`loglikelihood_gaussianjw`), a bug: both numerics include it. R-INLA computes
no PIT values (reporting 0); here they are those of `y`, `P(Y ≤ y)`.
"""
abstract type GaussianJW <: ContinuousUnivariateDistribution end

struct GaussianJWFamily <: BuiltinFamily end

builtin_family(::Type{GaussianJW}; kwargs...) = (GaussianJWFamily(), kwargs)
family_name(::GaussianJWFamily) = "gaussianjw"
aux_defaults(::GaussianJWFamily) = (v = 1.0, n = 1.0, df = 1.0)
default_link(::GaussianJWFamily) = LogitLink()
default_hyperparameters(::GaussianJWFamily) =
    NamedTuple{(:beta1, :beta2, :beta3)}(ntuple(k -> Hyperparameter("beta$(k - 1) for GaussianJW observations", IdentityTransform(),
                                                                     GaussianPrior((0.0, 1.0, -1.0)[k], 100.0),
                                                                     (0.0, 1.0, -1.0)[k]), 3))

function gaussianjw_variance(ℓ::Likelihood{GaussianJWFamily}, η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    return (p, exp(θ[1] + θ[2] * (log(p) + log(q)) + θ[3] * log(aux.n)))
end

function distribution(ℓ::Likelihood{GaussianJWFamily}, η, θ, aux)
    p, V = gaussianjw_variance(ℓ, η, θ, aux)
    return Normal(p, sqrt(V))
end

# The density of v: that of χ = df·v/V under χ²(df), times dχ/dv = df/V.
function loglik(ℓ::Likelihood{GaussianJWFamily}, y::Real, η, θ, aux)
    p, V = gaussianjw_variance(ℓ, η, θ, aux)
    h = aux.df / 2
    χ = aux.df * aux.v / V
    return logpdf(Normal(p, sqrt(V)), y) + (h - 1) * log(χ) - χ / 2 - h * log(2) - loggamma(h) + log(aux.df / V)
end

# R-INLA's arithmetic (loglikelihood_gaussianjw): its normalising constant
# with its log Γ (LGAMMAfn), V = exp(β₁ + β₂ log(p(1 - p)) + β₃ log n) and the
# sums fused as in its build, without the Jacobian; INLACompat adds the
# Jacobian log(df/V) = log(df τ) that R-INLA omits.
function inla_gaussianjw_loglik(ℓ::Likelihood{GaussianJWFamily}, y::Real, η::Float64, θ, aux)
    df, v = Float64(aux.df), Float64(aux.v)
    h = df * 0.5
    normc = fma(-h, 0.6931471805599453, LOG_NORMC_GAUSSIAN) - inla_lgamma_fast(h)
    p = rinla_inverse_link(ℓ, η, θ, aux)
    lv = fma(Float64(θ[3]), amath_log(Float64(aux.n)), fma(Float64(θ[2]), amath_log((1.0 - p) * p), Float64(θ[1])))
    τ = 1.0 / amath_exp(lv)
    r = p - Float64(y)
    χ = (v * df) * τ
    value = fma(fma(-τ, r * r, amath_log(τ)), 0.5, normc)
    return fma(h - 1.0, amath_log(χ), -(χ * 0.5)) + value, τ
end

function loglik(ℓ::Likelihood{GaussianJWFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    value, τ = inla_gaussianjw_loglik(ℓ, y, η, θ, aux)
    return value + amath_log(Float64(aux.df) * τ)
end

"""
    LogPeriodogram

R-INLA's `logperiodogram` family, for log-periodogram ordinates:
`y = g⁻¹(η) - log 2 + log χ²₂ = g⁻¹(η) + log E` with `E` a standard
exponential (identity link), the log-density `v - exp(v)` with
`v = y - g⁻¹(η)`; the distribution is `g⁻¹(η) - Gumbel()`. It has no
hyperparameters. R-INLA computes no PIT values for it (reporting 0); here
they are `P(Y ≤ y) = 1 - exp(-exp(v))`.
"""
abstract type LogPeriodogram <: ContinuousUnivariateDistribution end

struct LogPeriodogramFamily <: BuiltinFamily end

builtin_family(::Type{LogPeriodogram}; kwargs...) = (LogPeriodogramFamily(), kwargs)
family_name(::LogPeriodogramFamily) = "logperiodogram"
distribution(::LogPeriodogramFamily, μ, θ, aux) = μ + (-1) * Gumbel()
function loglik(ℓ::Likelihood{LogPeriodogramFamily}, y::Real, η, θ, aux)
    v = y - inverse_link(ℓ, η, θ, aux)
    return v - exp(v)
end
likelihood_cdf(ℓ::Likelihood{LogPeriodogramFamily}, y::Real, η, θ, aux, ::Numerics) =
    -expm1(-exp(y - inverse_link(ℓ, η, θ, aux)))
# R-INLA's evaluation (loglikelihood_logperiodogram), for INLACompat:
# v = y - η + log 2 and v - log 2 - exp(v)/2, with libamath and its fused product.
function loglik(ℓ::Likelihood{LogPeriodogramFamily, IdentityLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    v = (Float64(y) - η) + 0.6931471805599453
    return fma(-0.5, amath_exp(v), -0.6931471805599453 + v)
end
