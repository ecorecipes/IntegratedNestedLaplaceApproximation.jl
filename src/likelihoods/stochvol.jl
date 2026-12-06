# Stochastic volatility: the predictor models the variance of a zero-mean
# return (R-INLA's `stochvol`, `stochvolt`, `stochvolnig`, `stochvolsn` and
# `stochvolln`).
# Docs: docs/src/guide/family_parity.md.

"""
    StochVol(noise, variance = 1)

The distribution of `y = √variance · ε`, with `ε` distributed as `noise`
standardised to mean 0 and variance 1: a Student-t `TDist(ν)` is scaled by
`√((ν - 2)/ν)`; any other `noise` must already have unit variance (e.g.
`Normal()`, or a `NormalInverseGaussian` with `δα²/γ³ = 1`).

As families, with `variance = g⁻¹(η)` (log link):

* `StochVol(Normal())`: R-INLA's `stochvol`, `y ~ N(0, exp(η) + 1/τ)` with
  an offset precision `τ = exp(θ)` fixed at `exp(500)` by default;
* `StochVol(TDist(5))`: R-INLA's `stochvolt`, the unit-variance Student-t
  with `ν = 2 + exp(θ)` degrees of freedom (prior `pc.dof(15, 0.5)`);
* `StochVol(NormalInverseGaussian(0, 1, 0, 1))`: R-INLA's `stochvolnig`,
  the standardised normal inverse Gaussian with skewness `β = θ₁` and shape
  `ψ = 1 + exp(θ₂)`, that is `NIG(-β/γ, γ√(β² + ψ²), βγ, ψ/γ)` with
  `γ = √(1 + β²/ψ²)`.

* `StochVol(SkewNormal)`: R-INLA's `stochvolsn`, the skew-normal
  standardised to mean 0 and variance 1 with skewness
  `γ = 0.988 (2 logistic(θ₁) - 1)` (prior `pc.sn(10)`, as for
  `SkewNormal` responses), plus an offset variance `1/τ`, `τ = exp(θ₂)`
  fixed at `exp(500)` by default; R-INLA's fast `log Φ` and spline skewness
  map are used under [`INLACompat`](@ref).

The types `Normal`, `TDist`, `NormalInverseGaussian` and `SkewNormal` may be
given instead of instances.

The PIT values are R-INLA's, folded: `P(|Y| ≤ |y|)`. R-INLA computes none for
`stochvolsn` and `stochvolnig` (reporting 0); here they are folded likewise.

`Likelihood(StochVol(Normal); lognormal = true)` is R-INLA's `stochvolln`, the
log of a log-normal ratio with variance `v = g⁻¹(η)`: `y ~ N(c - v/2, v)`
with the mean offset `c = θ` (prior `N(0, precision 10)`).
"""
struct StochVol{D <: ContinuousUnivariateDistribution, T <: Real} <: ContinuousUnivariateDistribution
    noise::D
    variance::T
end
StochVol(noise::ContinuousUnivariateDistribution) = StochVol(noise, 1.0)
StochVol(::Type{Normal}) = StochVol(Normal())
StochVol(::Type{TDist}) = StochVol(TDist(5.0))
StochVol(::Type{NormalInverseGaussian}) = StochVol(NormalInverseGaussian(0.0, 1.0, 0.0, 1.0))
StochVol(::Type{SkewNormal}) = StochVol(SkewNormal(0.0, 1.0, 0.0))

family_type(d::StochVol) = StochVol{family_type(d.noise)}

# The noise's scale factor s with ε = s⁻¹·noise of unit variance.
noise_scale(::ContinuousUnivariateDistribution) = 1.0
noise_scale(d::TDist) = sqrt(d.ν / (d.ν - 2))

Distributions.params(d::StochVol) = (d.noise, d.variance)
Base.minimum(::StochVol) = -Inf
Base.maximum(::StochVol) = Inf
Distributions.insupport(::StochVol, y::Real) = isfinite(y)

# y = √v ε = (√v/s) noise.
noise_value(d::StochVol, y) = y * noise_scale(d.noise) / sqrt(d.variance)

Distributions.logpdf(d::StochVol, y::Real) =
    logpdf(d.noise, noise_value(d, y)) + log(noise_scale(d.noise)) - log(d.variance) / 2
Distributions.pdf(d::StochVol, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::StochVol, y::Real) = cdf(d.noise, noise_value(d, y))
Distributions.ccdf(d::StochVol, y::Real) = ccdf(d.noise, noise_value(d, y))
Statistics.mean(d::StochVol) = zero(float(d.variance))
Statistics.var(d::StochVol) = d.variance
Base.rand(rng::AbstractRNG, d::StochVol) = sqrt(d.variance) * rand(rng, d.noise) / noise_scale(d.noise)

# The families: stochvol (and stochvolln), stochvolsn, stochvolt and stochvolnig.
abstract type StochVolFamily <: BuiltinFamily end

struct StochVolNormalFamily <: StochVolFamily
    lognormal::Bool
end
struct StochVolSkewNormalFamily <: StochVolFamily end
struct StochVolTFamily <: StochVolFamily end
struct StochVolNIGFamily <: StochVolFamily end

builtin_family(::Type{StochVol{Normal}}; lognormal::Bool = false, kwargs...) = (StochVolNormalFamily(lognormal), kwargs)
builtin_family(::Type{StochVol{SkewNormal}}; kwargs...) = (StochVolSkewNormalFamily(), kwargs)
builtin_family(::Type{StochVol{TDist}}; kwargs...) = (StochVolTFamily(), kwargs)
builtin_family(::Type{StochVol{NormalInverseGaussian}}; kwargs...) = (StochVolNIGFamily(), kwargs)

family_name(f::StochVolNormalFamily) = f.lognormal ? "stochvolln" : "stochvol"
family_name(::StochVolSkewNormalFamily) = "stochvolsn"
family_name(::StochVolTFamily) = "stochvolt"
family_name(::StochVolNIGFamily) = "stochvolnig"
default_link(::StochVolFamily) = LogLink()

function default_hyperparameters(f::StochVolNormalFamily)
    f.lognormal &&
        return (offset = Hyperparameter("Mean offset for stochvolln", IdentityTransform(), GaussianPrior(0.0, 10.0), 0.0;
                                        user_name = "Mean offset for stochvolln"),)
    return (offset_precision = Hyperparameter("Log offset precision for stochvol", LogTransform(), LogGamma(1.0, 0.005),
                                              500.0; fixed = true, user_name = "Offset precision for stochvol"),)
end
default_hyperparameters(::StochVolSkewNormalFamily) =
    (skewness = Hyperparameter("Intern skewness for stochvol_sn observations", ScaledCorrelationTransform(SN_SKEW_MAX),
                               PCSkewNormal(10.0), 0.00123456789; user_name = "Skewness for stochvol_sn observations"),
     offset_precision = Hyperparameter("Log offset precision for stochvol_sn", LogTransform(), LogGamma(1.0, 0.005), 500.0;
                                       fixed = true, user_name = "Offset precision for stochvol_sn"))
default_hyperparameters(::StochVolTFamily) =
    (dof = Hyperparameter("dof_intern for stochvol student-t", ShiftedLogTransform(2.0), PCDof(15.0, 0.5), 4.0;
                          user_name = "degrees of freedom for stochvol student-t"),)
default_hyperparameters(::StochVolNIGFamily) =
    (skewness = Hyperparameter("skewness_param_intern for stochvol-nig", IdentityTransform(), GaussianPrior(0.0, 10.0),
                               0.0; user_name = "skewness parameter for stochvol-nig"),
     shape = Hyperparameter("shape_param_intern for stochvol-nig", ShiftedLogTransform(1.0), LogGamma(1.0, 0.5), 0.0;
                            user_name = "shape parameter for stochvol-nig"))

# An offset variance 1/τ, none for τ = ∞.
offset_variance(τ) = isfinite(τ) ? inv(τ) : zero(τ)

function distribution(f::StochVolNormalFamily, v, θ, aux)
    f.lognormal && return Normal(θ.offset - v / 2, sqrt(v))
    return StochVol(Normal(), v + offset_variance(θ.offset_precision))
end

function distribution(::StochVolSkewNormalFamily, v, θ, aux)
    a = skewnormal_shape(θ.skewness)
    _, ω, ξ = standard_skewnormal(a)
    return StochVol(SkewNormal(ξ, ω, a), v + offset_variance(θ.offset_precision))
end

# R-INLA's stochvol_sn log-likelihood (as for sn): the spline skewness map
# and the fast log Φ.
function loglik(ℓ::Likelihood{StochVolSkewNormalFamily}, y::Real, η, θ, aux, ::INLACompat)
    e = exp(θ[1])
    a = inla_skewnormal_shape(SN_SKEW_MAX * (2 * (e / (1 + e)) - 1))
    _, ω, ξ = standard_skewnormal(a)
    τ = exp(θ[2])
    v = inverse_link(ℓ, η, θ, aux) + (isfinite(τ) ? inv(τ) : zero(τ))
    s = sqrt(1 / v)
    z = (y * s - ξ) / ω
    return LOG_NORMC_GAUSSIAN + log(2) + log(s) - log(ω) - z^2 / 2 + inla_logcdf_normal_fast(a * z)
end

# As R-INLA's build computes it (loglikelihood_stochvol_sn), with the log link.
function loglik(ℓ::Likelihood{StochVolSkewNormalFamily, LogLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    α, ω, ξ = inla_sn_parameters(Float64(θ[1]))
    s = sqrt(1.0 / (amath_exp(η) + 1.0 / amath_exp(Float64(θ[2]))))
    z = fma(Float64(y), s, -ξ) / ω
    return fma(-(z * z), 0.5, (amath_log(s) - 0.2257913526447275) - amath_log(ω)) + inla_logcdf_normal_fast(α * z)
end

distribution(::StochVolTFamily, v, θ, aux) = StochVol(TDist(θ.dof), v)

function distribution(::StochVolNIGFamily, v, θ, aux)
    β, ψ = θ.skewness, θ.shape
    γ = sqrt(1 + β^2 / ψ^2)
    noise = NormalInverseGaussian(-β / γ, γ * sqrt(β^2 + ψ^2), β * γ, ψ / γ)
    return StochVol(noise, v)
end

# The normal inverse Gaussian's density in logs, also where its Bessel
# function underflows or is beyond the arguments Amos evaluates (a large
# return at a small variance, where Distributions' density is 0 or throws).
Distributions.logpdf(d::StochVol{<:NormalInverseGaussian}, y::Real) =
    nig_logpdf(d.noise, noise_value(d, y)) - log(d.variance) / 2

function nig_logpdf(d::NormalInverseGaussian, x)
    μ, α, β, δ = params(d)
    q = hypot(δ, x - μ)
    return log(α * δ / π) + δ * sqrt(α^2 - β^2) + β * (x - μ) + log_besselk1(α * q) - log(q)
end

# log K₁(x): from the scaled Bessel function, and for x ≥ 10⁴ from its
# asymptotic expansion, √(π/2x) e⁻ˣ (1 + 3/8x - 15/128x² + 105/1024x³ - 4725/32768x⁴),
# whose next term is below 10⁻²⁰ there.
function log_besselk1(x)
    primal(x) < 1e4 && return log(besselkx(1, x)) - x
    t = inv(x)
    return (log(π / 2) - log(x)) / 2 - x + log1p(t * (3 / 8 + t * (-15 / 128 + t * (105 / 1024 - t * 4725 / 32768))))
end

# R-INLA's stochvol_nig log-likelihood with the log link, as it is evaluated
# (loglikelihood_stochvol_nig): the variance v = eη by libamath, y/√v
# standardised, log K₁ by GSL (gsl_bessel_lnK1) and the fused multiply-adds
# of its build.
function loglik(ℓ::Likelihood{StochVolNIGFamily}, y::Real, η, θ, aux, ::INLACompat)
    (ℓ.link isa LogLink && η isa Float64) || return loglik(ℓ, y, η, θ, aux)
    β, ψ = Float64(θ[1]), amath_exp(Float64(θ[2])) + 1.0
    β², ψ² = β * β, ψ * ψ
    γ = sqrt(β² / ψ² + 1.0)
    a = fma(amath_log(β² + ψ²), 0.5, amath_log((γ * ψ) / Float64(π))) + ψ²
    v = amath_exp(η)
    t = fma(Float64(y) / sqrt(v), γ, β)
    r = fma(t, t, ψ²)
    w = fma(β, t, fma(-amath_log(r), 0.5, a))
    return fma(-amath_log(v), 0.5, gsl_bessel_lnK1(sqrt((β² + ψ²) * r)) + w)
end

# R-INLA's PIT values of the stochastic-volatility families are folded:
# P(|Y| ≤ |y|), with its fast normal CDF for stochvol under INLACompat.
function likelihood_cdf(ℓ::Likelihood{<:StochVolFamily}, y::Real, η, θ, aux, ::Numerics)
    d = distribution(ℓ, η, θ, aux)
    return 1 - 2 * ccdf(d, abs(y))
end
# The skewed noises: P(-|y| ≤ Y ≤ |y|), by the skew-normal CDF or quadrature.
function likelihood_cdf(ℓ::Likelihood{StochVolSkewNormalFamily}, y::Real, η, θ, aux, ::Numerics)
    d = distribution(ℓ, η, θ, aux)
    z = noise_value(d, abs(y))
    return clamp(skewnormal_cdf(d.noise, z) - skewnormal_cdf(d.noise, -z), 0, 1)
end
function likelihood_cdf(ℓ::Likelihood{StochVolNIGFamily}, y::Real, η, θ, aux, ::Numerics)
    d = distribution(ℓ, η, θ, aux)
    z = noise_value(d, abs(y))
    return min(1.0, first(quadgk(t -> exp(nig_logpdf(d.noise, t)), -z, z; rtol = 1e-10)))
end
function likelihood_cdf(ℓ::Likelihood{StochVolNormalFamily}, y::Real, η, θ, aux, numerics::Numerics)
    d = distribution(ℓ, η, θ, aux)
    Φ = numerics isa INLACompat ? inla_cdf_normal_fast : (z -> cdf(Normal(), z))
    d isa Normal && return 1 - 2 * (1 - Φ(abs((y - d.μ) / d.σ)))
    return 1 - 2 * (1 - Φ(abs(y) / sqrt(d.variance)))
end

# R-INLA's stochvol and stochvolln with the log link, as it evaluates them
# (loglikelihood_stochvol, loglikelihood_stochvolln), for INLACompat: the
# variance v = exp(η) (plus the offset variance 1/τ, none for τ = ∞) and mean
# 0 (c - v/2 for stochvolln), -½ log 2π - ½ log v - ½(y - m)²/v and the
# folded PIT 1 - 2(1 - Φ(|y - m|/√v)), with libamath, its fused products and
# its fast Φ.
function inla_stochvol_moments(ℓ::Likelihood{StochVolNormalFamily}, η::Float64, θ)
    v = amath_exp(η)
    ℓ.family.lognormal && return v, fma(-0.5, v, Float64(θ[1]))
    τ = amath_exp(Float64(θ[1]))
    return v + (isfinite(τ) ? 1.0 / τ : 0.0), 0.0
end
function loglik(ℓ::Likelihood{StochVolNormalFamily, LogLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    v, m = inla_stochvol_moments(ℓ, η, θ)
    r = Float64(y) - m
    return fma(-0.5, amath_log(v), LOG_NORMC_GAUSSIAN) - (0.5 * (r * r)) / v
end
function likelihood_cdf(ℓ::Likelihood{StochVolNormalFamily, LogLink}, y::Real, η, θ, aux, ::INLACompat)
    v, m = inla_stochvol_moments(ℓ, Float64(η), θ)
    z = ℓ.family.lognormal ? abs((Float64(y) - m) / sqrt(v)) : abs(Float64(y)) / sqrt(v)
    return 1.0 - 2.0 * (1.0 - inla_cdf_normal_fast(z))
end
