# Priors of link hyperparameters: R-INLA's pc.egptail (the tail of the gevit
# link) and linksnintercept (the intercept of the skew-normal link). Its
# logitbeta prior is `UserScalePrior(Beta(a, b), LogitTransform())`.
# Docs: docs/src/api/hyperparameters_and_priors.md, docs/src/guide/family_parity.md.

"""
    PCEgpTail(λ, low = -0.5, high = 0.5)

Approximate penalised-complexity prior for a tail `ξ ∈ (low, high)` whose
base model is `ξ = 0` (R-INLA's `pc.egptail`, the default prior of the
[`GEVitLink`](@ref) tail with `PCEgpTail(5, -0.5, 0.5)`). The distance is
`|ξ|` (from `KLD ≈ ξ²`), so `ξ` has the density `λ/2 exp(-λ|ξ|)` (or
`λ exp(-λ|ξ|)` when the interval is on one side of 0), truncated to the
interval. The internal scale is `ξ = low + (high - low) logistic(θ)`
([`RangeTransform`](@ref)`(low, high)`), which a hyperparameter with this
prior takes from it.
"""
struct PCEgpTail <: HyperPrior
    λ::Float64
    low::Float64
    high::Float64
    function PCEgpTail(λ::Real, low::Real = -0.5, high::Real = 0.5)
        low < high || throw(ArgumentError("the pc.egptail interval needs low < high"))
        return new(Float64(λ), Float64(low), Float64(high))
    end
end

function logdensity(p::PCEgpTail, θ)
    t = RangeTransform(p.low, p.high)
    ξ = to_user(t, θ)
    λ, lo, hi = p.λ, p.low, p.high
    # log P(low < ξ < high) under the untruncated density
    log_mass = if lo <= 0 <= hi
        log1p(-(exp(-λ * abs(lo)) + exp(-λ * abs(hi))) / 2)
    else
        d1, d2 = minmax(abs(lo), abs(hi))
        log(exp(-λ * d1) * -expm1(-λ * (d2 - d1)))
    end
    log_rate = lo <= 0 <= hi ? log(λ / 2) : log(λ)
    return log_rate - λ * abs(ξ) - log_mass + log_jacobian(t, θ)
end

prior_transform(p::PCEgpTail, ::HyperTransform) = RangeTransform(p.low, p.high)

# R-INLA's priorfunc_pc_egptail, for INLACompat: ξ and its derivative by its
# map_interval, the interval's probability as 1 - ½e^{-λ|high|} - ½e^{-λ|low|}
# (or the one-sided difference), and libamath's exp and log.
function logdensity(p::PCEgpTail, θ::Float64, ::INLACompat)
    t = RangeTransform(p.low, p.high)
    ξ, dξ = rinla_map(t, θ), rinla_map_derivative(t, θ)
    λ, lo, hi = p.λ, p.low, p.high
    if lo <= 0 && hi >= 0
        plo, phi, rate = 0.5 * amath_exp(-λ * abs(lo)), 1.0 - 0.5 * amath_exp(-λ * abs(hi)), λ / 2.0
    elseif lo >= 0
        plo, phi, rate = 1.0 - amath_exp(-λ * abs(lo)), 1.0 - amath_exp(-λ * abs(hi)), λ
    else
        plo, phi, rate = 1.0 - amath_exp(-λ * abs(-hi)), 1.0 - amath_exp(-λ * abs(-lo)), λ
    end
    return (fma(-λ, abs(ξ), -amath_log(phi - plo) + amath_log(rate)) + 0.0) + amath_log(abs(dξ))
end

# R-INLA's priorfunc_logitbeta, for INLACompat: log of GSL's Beta density at
# p = eᶿ/(1 + eᶿ), plus θ - 2 log(1 + eᶿ), with libamath's exp, log and log1p.
function logdensity(p::UserScalePrior{<:Beta, LogitTransform}, θ::Float64, ::INLACompat)
    e = amath_exp(θ)
    a, b = params(p.distribution)
    return fma(-2.0, amath_log1p(e), amath_log(gsl_ran_beta_pdf(e / (1.0 + e), Float64(a), Float64(b))) + θ)
end

"""
    LinkSNIntercept(mean = 0, precision = 0)

The prior of the intercept of the [`SkewNormalLink`](@ref) (R-INLA's
`linksnintercept`, its default with `(0, 0)`). The intercept is a quantile
level `q = logistic(θ)`, and the prior is the one `θ` inherits when the
probit intercept `μ = Φ⁻¹(q)` is normal with the given mean and precision
(precision 0: a flat density, 1, in `μ`):

    log π(θ) = log N(μ; mean, 1/precision) + log q + log(1 - q) - log φ(μ).

R-INLA differentiates `logit Φ(μ)` numerically (step 10⁻⁴) and clamps `θ`
to `[-25, 25]`; [`INLACompat`](@ref) reproduces that.
"""
struct LinkSNIntercept <: HyperPrior
    mean::Float64
    precision::Float64
end
LinkSNIntercept() = LinkSNIntercept(0.0, 0.0)

function logdensity(p::LinkSNIntercept, θ)
    # μ = Φ⁻¹(logistic(θ)) from the smaller tail, for accuracy at either end
    μ = θ < 0 ? quantile(Normal(), logistic(θ)) : -quantile(Normal(), logistic(-θ))
    normal = p.precision == 0 ? zero(μ) : logdensity(GaussianPrior(p.mean, p.precision), μ)
    return normal - log1pexp(-θ) - log1pexp(θ) - logpdf(Normal(), μ)
end

function logdensity(p::LinkSNIntercept, θ, numerics::INLACompat)
    h = 1.0e-4
    t = clamp(θ, -25.0, 25.0)
    μ = gsl_cdf_ugaussian_Pinv(1.0 / (1.0 + amath_exp(-t)))
    slope = (inla_logitcdf_normal(μ + h) - inla_logitcdf_normal(μ - h)) / (2h)
    normal = p.precision == 0 ? zero(μ) : logdensity(GaussianPrior(p.mean, p.precision), μ, numerics)
    return amath_log(abs(1.0 / slope)) + normal
end

# R-INLA's logit Φ(x) (inla_logitcdf_normal): from its Φ (gmrflib_cdfnorm)
# for |x| < 7, and the first terms of its asymptotic series beyond (x²/2 fused
# into log x, with libamath's log, which gives NaN for x < -7, as in R-INLA).
function inla_logitcdf_normal(x)
    if abs(x) < 7
        y = gmrflib_cdfnorm(x)
        return amath_log(y / (1.0 - y))
    end
    v = fma(x * x, 0.5, amath_log(x)) + 0.9189385332046728
    return x > 0 ? v : -v
end
