# The penalised-complexity priors as distributions of their hyperparameters
# on the user scale, as R-INLA's inla.pc.d*, p*, q* and r* functions give them
# (rinla/R/pc-*.R). Docs: docs/src/api/hyperparameters_and_priors.md.

const USER_SCALE_PRIORS = Union{PCPrecision, PCStdev, PCRange, PCCorrelation0, PCPositiveCorrelation, PCCorrelation1, PCDof,
                                PCAlphaW, PCGevTail, PCEgpTail, PCMGamma, PCGamma, PCGammaCount, PCSkewNormal, PCPRW2Range}

"""
    UserScale(prior)

The distribution, on its user scale, of a hyperparameter with the
penalised-complexity prior `prior`: a `ContinuousUnivariateDistribution`
with `pdf`, `logpdf`, `cdf`, `ccdf`, `logcdf`, `logccdf`, `quantile`,
`median` and `rand`, the functions R-INLA's `inla.pc.d*`, `inla.pc.p*`,
`inla.pc.q*` and `inla.pc.r*` give. A PC prior puts an exponential
distribution (possibly truncated) on the distance `d` from its base model,
split in halves between the two sides of the base model where there are
two; these are its exact density, distribution function and quantiles on
the scale of the hyperparameter (R-INLA interpolates some of them from
tables):

| prior | user-scale variable | R-INLA's functions |
|:--- |:--- |:--- |
| [`PCPrecision`](@ref)`(u, α)` | precision `τ > 0` | `inla.pc.[dpqr]prec` |
| [`PCStdev`](@ref)`(σ0, α)` | standard deviation `σ > 0` | |
| [`PCRange`](@ref)`(range0, α; dim)` | range `ρ > 0` | |
| [`PCCorrelation0`](@ref)`(u, α)` | correlation `ρ ∈ (-1, 1)` | `inla.pc.[dpqr]cor0` |
| [`PCPositiveCorrelation`](@ref)`(u, α)` | correlation `ρ ∈ (0, 1)` | |
| [`PCCorrelation1`](@ref)`(u, α)` | correlation `ρ ∈ (-1, 1)` | `inla.pc.[dpqr]cor1` |
| [`PCDof`](@ref)`(u, α)` | degrees of freedom `ν > 2` | `inla.pc.ddof` |
| [`PCAlphaW`](@ref)`(λ)` | Weibull shape `α > 0` | `inla.pc.[dpqr]alphaw` |
| [`PCGevTail`](@ref)`(λ, low, high)` | tail `ξ ∈ (low, high)` | `inla.pc.[dpqr]gevtail` (`low = 0`, `high = 1`) |
| [`PCEgpTail`](@ref)`(λ, low, high)` | tail `ξ ∈ (low, high)` | |
| [`PCMGamma`](@ref)`(λ)` | negative-binomial size `n > 0` | |
| [`PCGamma`](@ref)`(λ)` | overdispersion `a = 1/n > 0` | `inla.pc.[dpqr]gamma` |
| [`PCGammaCount`](@ref)`(λ)` | gamma-count shape `α > 0` | `inla.pc.[dpqr]gammacount` |
| [`PCSkewNormal`](@ref)`(λ)` | skewness `γ ∈ (-0.988, 0.988)` | `inla.pc.[dpqr]sn` |
| [`PCPRW2Range`](@ref) | PRW2 range `r > 0` | `inla.prw2.[dpqr]range` |

The densities are those of the user-scale value; a prior's
[`logdensity`](@ref) is that of the internal value `θ` and includes the
transform's Jacobian. [`PCPacf`](@ref) is the joint PC prior of an AR(p)
model's partial autocorrelations (R-INLA's `pc.ar`).

```julia
d = UserScale(PCPrecision(1, 0.01))   # P(σ > 1) = 0.01 for σ = τ^(-1/2)
quantile(d, 0.5)                      # the prior median of the precision
cdf(d, 1.0)                           # P(τ ≤ 1) = P(σ ≥ 1) = 0.01
rand(d, 5)
```
"""
struct UserScale{P <: HyperPrior} <: ContinuousUnivariateDistribution
    prior::P
    function UserScale(prior::P) where {P <: HyperPrior}
        prior isa USER_SCALE_PRIORS ||
            throw(ArgumentError("UserScale takes one of R-INLA's PC priors with a univariate user scale, not $P"))
        return new{P}(prior)
    end
end

Distributions.params(d::UserScale) = (d.prior,)
Distributions.pdf(d::UserScale, x::Real) = exp(logpdf(d, x))
Distributions.cdf(d::UserScale, x::Real) = exp(logcdf(d, x))
Distributions.logccdf(d::UserScale, x::Real) = log(ccdf(d, x))
Distributions.insupport(d::UserScale, x::Real) = minimum(d) < x < maximum(d)
# A draw rounded to the support's bound is moved to the nearest float inside.
function Base.rand(rng::AbstractRNG, d::UserScale)
    x = quantile(d, rand(rng))
    return x <= minimum(d) ? nextfloat(minimum(d)) : x >= maximum(d) ? prevfloat(maximum(d)) : x
end

# The exponential law of a distance d, truncated to [0, dmax]:
# P(D ≤ d) and the d with P(D ≤ d) = q.
exp_truncated_cdf(λ, d, dmax) = isinf(dmax) ? -expm1(-λ * d) : -expm1(-λ * d) / -expm1(-λ * dmax)
exp_truncated_quantile(λ, q, dmax) = isinf(dmax) ? -log1p(-q) / λ : -log1p(q * expm1(-λ * dmax)) / λ

# The x in [lo, hi] (finite) where the monotone f equals y, by bisection to
# the last bit.
function bisect_monotone(f, y, lo, hi; increasing::Bool)
    for _ in 1:2000
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && return mid
        (f(mid) < y) == increasing ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# The distance's two sides about a base model x₀ inside the support, as a
# two-sided PC prior: half of the (truncated) exponential law on each side.
function two_sided_logcdf(λ, d, dmax, upper::Bool)
    c = exp_truncated_cdf(λ, d, dmax)
    return upper ? log1p(c) - log(2.0) : log1p(-c) - log(2.0)
end
two_sided_ccdf(λ, d, dmax, upper::Bool) = upper ? (1 - exp_truncated_cdf(λ, d, dmax)) / 2 : (1 + exp_truncated_cdf(λ, d, dmax)) / 2
# The side and the distance of the q-quantile.
two_sided_distance(λ, q, dmax) = q >= 0.5 ? (true, exp_truncated_quantile(λ, 2q - 1, dmax)) :
                                            (false, exp_truncated_quantile(λ, 1 - 2q, dmax))

# ---------------------------------------------------------------------------
# Precision, standard deviation and range: closed forms.

Base.minimum(::UserScale{<:Union{PCPrecision, PCStdev, PCRange, PCDof, PCAlphaW, PCMGamma, PCGamma, PCGammaCount, PCPRW2Range}}) = 0.0
Base.maximum(::UserScale{<:Union{PCPrecision, PCStdev, PCRange, PCDof, PCAlphaW, PCMGamma, PCGamma, PCGammaCount, PCPRW2Range}}) = Inf

# σ = τ^(-1/2) ~ Exp(λ).
function Distributions.logpdf(d::UserScale{PCPrecision}, τ::Real)
    τ > 0 || return oftype(float(τ), -Inf)
    λ = d.prior.λ
    return log(λ / 2) - λ / sqrt(τ) - 3 * log(τ) / 2
end
Distributions.logcdf(d::UserScale{PCPrecision}, τ::Real) = τ > 0 ? -d.prior.λ / sqrt(τ) : oftype(float(τ), -Inf)
Distributions.ccdf(d::UserScale{PCPrecision}, τ::Real) = τ > 0 ? -expm1(-d.prior.λ / sqrt(τ)) : one(float(τ))
Distributions.quantile(d::UserScale{PCPrecision}, q::Real) = (d.prior.λ / -log(q))^2

# σ ~ Exp(λ).
Distributions.logpdf(d::UserScale{PCStdev}, σ::Real) = σ >= 0 ? log(d.prior.λ) - d.prior.λ * σ : oftype(float(σ), -Inf)
Distributions.logcdf(d::UserScale{PCStdev}, σ::Real) = σ > 0 ? log(-expm1(-d.prior.λ * σ)) : oftype(float(σ), -Inf)
Distributions.ccdf(d::UserScale{PCStdev}, σ::Real) = σ > 0 ? exp(-d.prior.λ * σ) : one(float(σ))
Distributions.quantile(d::UserScale{PCStdev}, q::Real) = -log1p(-q) / d.prior.λ

# ρ^(-dim/2) ~ Exp(λ).
function Distributions.logpdf(d::UserScale{PCRange}, ρ::Real)
    ρ > 0 || return oftype(float(ρ), -Inf)
    h, λ = d.prior.dim / 2, d.prior.λ
    return log(λ * h) - (h + 1) * log(ρ) - λ * ρ^(-h)
end
Distributions.logcdf(d::UserScale{PCRange}, ρ::Real) = ρ > 0 ? -d.prior.λ * ρ^(-d.prior.dim / 2) : oftype(float(ρ), -Inf)
Distributions.ccdf(d::UserScale{PCRange}, ρ::Real) = ρ > 0 ? -expm1(-d.prior.λ * ρ^(-d.prior.dim / 2)) : one(float(ρ))
Distributions.quantile(d::UserScale{PCRange}, q::Real) = (d.prior.λ / -log(q))^(2 / d.prior.dim)

# ---------------------------------------------------------------------------
# Correlations.

Base.minimum(::UserScale{<:Union{PCCorrelation0, PCCorrelation1}}) = -1.0
Base.maximum(::UserScale{<:Union{PCCorrelation0, PCCorrelation1, PCPositiveCorrelation}}) = 1.0
Base.minimum(::UserScale{PCPositiveCorrelation}) = 0.0

# μ(ρ) = √(-log(1 - ρ²)) and log(|ρ|/μ), finite at ρ = 0.
function correlation_distance(ρ)
    l = -log1p(-ρ^2)
    s = abs(ρ) < 1e-4 ? 1 + ρ^2 / 2 : l / ρ^2
    return sqrt(l), -log(s) / 2
end
correlation_from_distance(μ) = sqrt(-expm1(-μ^2))

# Two-sided about ρ = 0: λ/2 exp(-λμ) |ρ|/(μ(1 - ρ²)).
function Distributions.logpdf(d::UserScale{PCCorrelation0}, ρ::Real)
    -1 < ρ < 1 || return oftype(float(ρ), -Inf)
    μ, logratio = correlation_distance(ρ)
    return log(d.prior.λ / 2) - d.prior.λ * μ + logratio - log1p(-ρ^2)
end
function Distributions.logcdf(d::UserScale{PCCorrelation0}, ρ::Real)
    ρ <= -1 && return oftype(float(ρ), -Inf)
    ρ >= 1 && return zero(float(ρ))
    return two_sided_logcdf(d.prior.λ, first(correlation_distance(ρ)), Inf, ρ >= 0)
end
function Distributions.ccdf(d::UserScale{PCCorrelation0}, ρ::Real)
    ρ <= -1 && return one(float(ρ))
    ρ >= 1 && return zero(float(ρ))
    return two_sided_ccdf(d.prior.λ, first(correlation_distance(ρ)), Inf, ρ >= 0)
end
function Distributions.quantile(d::UserScale{PCCorrelation0}, q::Real)
    upper, μ = two_sided_distance(d.prior.λ, q, Inf)
    return (upper ? 1 : -1) * correlation_from_distance(μ)
end

# One-sided on (0, 1): λ exp(-λμ) ρ/(μ(1 - ρ²)).
function Distributions.logpdf(d::UserScale{PCPositiveCorrelation}, ρ::Real)
    0 < ρ < 1 || return oftype(float(ρ), -Inf)
    μ, logratio = correlation_distance(ρ)
    return log(d.prior.λ) - d.prior.λ * μ + logratio - log1p(-ρ^2)
end
Distributions.logcdf(d::UserScale{PCPositiveCorrelation}, ρ::Real) =
    ρ <= 0 ? oftype(float(ρ), -Inf) : ρ >= 1 ? zero(float(ρ)) : log(-expm1(-d.prior.λ * first(correlation_distance(ρ))))
Distributions.ccdf(d::UserScale{PCPositiveCorrelation}, ρ::Real) =
    ρ <= 0 ? one(float(ρ)) : ρ >= 1 ? zero(float(ρ)) : exp(-d.prior.λ * first(correlation_distance(ρ)))
Distributions.quantile(d::UserScale{PCPositiveCorrelation}, q::Real) = correlation_from_distance(-log1p(-q) / d.prior.λ)

# Base model ρ = 1: μ = √(1 - ρ) ∈ (0, √2) ~ Exp(λ) truncated, λ e^{-λμ}/((1 - e^{-√2λ}) 2μ).
function Distributions.logpdf(d::UserScale{PCCorrelation1}, ρ::Real)
    -1 < ρ < 1 || return oftype(float(ρ), -Inf)
    λ, μ = d.prior.λ, sqrt(1 - ρ)
    return log(λ) - λ * μ - log(-expm1(-sqrt(2) * λ)) - log(2μ)
end
function Distributions.logcdf(d::UserScale{PCCorrelation1}, ρ::Real)
    ρ <= -1 && return oftype(float(ρ), -Inf)
    ρ >= 1 && return zero(float(ρ))
    return log(1 - exp_truncated_cdf(d.prior.λ, sqrt(1 - ρ), sqrt(2.0)))
end
function Distributions.ccdf(d::UserScale{PCCorrelation1}, ρ::Real)
    ρ <= -1 && return one(float(ρ))
    ρ >= 1 && return zero(float(ρ))
    return exp_truncated_cdf(d.prior.λ, sqrt(1 - ρ), sqrt(2.0))
end
Distributions.quantile(d::UserScale{PCCorrelation1}, q::Real) = 1 - exp_truncated_quantile(d.prior.λ, 1 - q, sqrt(2.0))^2

# ---------------------------------------------------------------------------
# One-sided priors whose distance falls to 0 as the variable grows (the
# Student-t's degrees of freedom, the negative binomial's size): d ~ Exp(λ),
# P(X ≤ x) = exp(-λ d(x)).

# d(ν) = √(2 KLD(ν)) of the unit-variance Student-t, and log |d′(ν)|.
function dof_distance(ν)
    kld = student_kld(ν)
    d = sqrt(2 * kld)
    return d, log(abs(student_kld_derivative(ν))) - log(d)
end
# d(n) = √(2(log n - ψ(n))) of the Gamma(n, n) mixing, and log |d′(n)|.
function size_distance(n)
    d = sqrt(2 * log_minus_digamma(n))
    return d, log(trigamma_minus_inverse(n)) - log(d)
end
lower_end(::UserScale{PCDof}) = 2.0
lower_end(::UserScale{PCMGamma}) = 0.0
upper_distance(d::UserScale{PCDof}, x) = dof_distance(x)
upper_distance(d::UserScale{PCMGamma}, x) = size_distance(x)
Base.minimum(::UserScale{PCDof}) = 2.0

function Distributions.logpdf(d::UserScale{<:Union{PCDof, PCMGamma}}, x::Real)
    lower_end(d) < x < Inf || return oftype(float(x), -Inf)
    dist, logderiv = upper_distance(d, x)
    return log(d.prior.λ) - d.prior.λ * dist + logderiv
end
function Distributions.logcdf(d::UserScale{<:Union{PCDof, PCMGamma}}, x::Real)
    x > lower_end(d) || return oftype(float(x), -Inf)
    return isinf(x) ? zero(float(x)) : -d.prior.λ * first(upper_distance(d, x))
end
function Distributions.ccdf(d::UserScale{<:Union{PCDof, PCMGamma}}, x::Real)
    x > lower_end(d) || return one(float(x))
    return isinf(x) ? zero(float(x)) : -expm1(-d.prior.λ * first(upper_distance(d, x)))
end
# x = lower end + e^t, d decreasing in t: brackets for t on both sides.
function Distributions.quantile(d::UserScale{<:Union{PCDof, PCMGamma}}, q::Real)
    q <= 0 && return lower_end(d)
    q >= 1 && return Inf
    target = -log(q) / d.prior.λ
    f(t) = first(upper_distance(d, lower_end(d) + exp(t)))
    lo, hi = -1.0, 1.0
    while f(lo) < target
        lo *= 2
    end
    while f(hi) > target
        hi *= 2
    end
    return lower_end(d) + exp(bisect_monotone(f, target, lo, hi; increasing = false))
end

# The overdispersion a = 1/n of pc.gamma, with n the size of pc.mgamma.
function Distributions.logpdf(d::UserScale{PCGamma}, a::Real)
    a > 0 || return oftype(float(a), -Inf)
    return logpdf(UserScale(PCMGamma(d.prior.λ)), 1 / a) - 2 * log(a)
end
Distributions.logcdf(d::UserScale{PCGamma}, a::Real) = a > 0 ? log(ccdf(UserScale(PCMGamma(d.prior.λ)), 1 / a)) : oftype(float(a), -Inf)
Distributions.ccdf(d::UserScale{PCGamma}, a::Real) = a > 0 ? cdf(UserScale(PCMGamma(d.prior.λ)), 1 / a) : one(float(a))
Distributions.quantile(d::UserScale{PCGamma}, q::Real) = 1 / quantile(UserScale(PCMGamma(d.prior.λ)), 1 - q)

# ---------------------------------------------------------------------------
# Two-sided priors about a base model inside the support, with the distance's
# log-derivative: half the mass on each side.

# The Weibull shape about α = 1; below α = 1/50, where Γ(1 + 1/α) dominates
# the divergence by 60 orders of magnitude and overflows, in logarithms.
function alphaw_distance(α)
    w = 1 / α
    if w > 50
        lg = loggamma(1 + w)
        logd = (log(2.0) + lg) / 2
        return exp(logd), lg + log(digamma(1 + w)) + 2 * log(w) - logd
    end
    d, dd = weibull_distance(α)
    return d, log(dd)
end
# The gamma-count shape about α = 1 (limit |d′(1)| = π/√6).
function gammacount_distance(α)
    h = α - 1
    iszero(h) && return zero(float(α)), log(π / sqrt(6))
    d = sqrt(2 * gammacount_divergence(α))
    return d, log(abs(trigamma(α) * h / d))
end
two_sided_base(::UserScale{<:Union{PCAlphaW, PCGammaCount}}) = 1.0
two_sided_distance_of(::UserScale{PCAlphaW}, α) = alphaw_distance(α)
two_sided_distance_of(::UserScale{PCGammaCount}, α) = gammacount_distance(α)

function Distributions.logpdf(d::UserScale{<:Union{PCAlphaW, PCGammaCount}}, α::Real)
    0 < α < Inf || return oftype(float(α), -Inf)
    dist, logderiv = two_sided_distance_of(d, α)
    return log(d.prior.λ / 2) - d.prior.λ * dist + logderiv
end
function Distributions.logcdf(d::UserScale{<:Union{PCAlphaW, PCGammaCount}}, α::Real)
    α > 0 || return oftype(float(α), -Inf)
    isinf(α) && return zero(float(α))
    return two_sided_logcdf(d.prior.λ, first(two_sided_distance_of(d, α)), Inf, α >= two_sided_base(d))
end
function Distributions.ccdf(d::UserScale{<:Union{PCAlphaW, PCGammaCount}}, α::Real)
    α > 0 || return one(float(α))
    isinf(α) && return zero(float(α))
    return two_sided_ccdf(d.prior.λ, first(two_sided_distance_of(d, α)), Inf, α >= two_sided_base(d))
end
function Distributions.quantile(d::UserScale{<:Union{PCAlphaW, PCGammaCount}}, q::Real)
    q <= 0 && return 0.0
    q >= 1 && return Inf
    upper, target = two_sided_distance(d.prior.λ, q, Inf)
    iszero(target) && return two_sided_base(d)
    f(t) = first(two_sided_distance_of(d, exp(t)))
    t = upper ? 1.0 : -1.0
    while f(t) < target
        t *= 2
    end
    return exp(upper ? bisect_monotone(f, target, 0.0, t; increasing = true) :
                       bisect_monotone(f, target, t, 0.0; increasing = false))
end

# The skewness about γ = 0, d truncated to d(0.988).
skew_distance_max() = (isnan(SN_DISTANCE_MAX[]) && (SN_DISTANCE_MAX[] = skewnormal_distance(SN_SKEW_MAX)); SN_DISTANCE_MAX[])
Base.minimum(::UserScale{PCSkewNormal}) = -SN_SKEW_MAX
Base.maximum(::UserScale{PCSkewNormal}) = SN_SKEW_MAX
# d(|γ|), linear in γ below |γ| = 10⁻⁸, where the shape ∝ γ^(1/3), and with
# log |d′(|γ|)|.
const SKEW_LINEAR = 1e-8
skew_distance(γ) = abs(γ) >= SKEW_LINEAR ? skewnormal_distance(abs(γ)) : last(skewnormal_distance_derivative(SKEW_LINEAR)) * abs(γ)
function skew_distance_logderivative(γ)
    g = max(abs(γ), SKEW_LINEAR)
    d, d′ = skewnormal_distance_derivative(g)
    return (abs(γ) < g ? d′ * abs(γ) : d), log(abs(d′))
end

function Distributions.logpdf(d::UserScale{PCSkewNormal}, γ::Real)
    abs(γ) < SN_SKEW_MAX || return oftype(float(γ), -Inf)
    λ = d.prior.λ
    dist, logderiv = skew_distance_logderivative(γ)
    return log(λ / 2) - λ * dist - log(-expm1(-λ * skew_distance_max())) + logderiv
end
function Distributions.logcdf(d::UserScale{PCSkewNormal}, γ::Real)
    γ <= -SN_SKEW_MAX && return oftype(float(γ), -Inf)
    γ >= SN_SKEW_MAX && return zero(float(γ))
    return two_sided_logcdf(d.prior.λ, skew_distance(γ), skew_distance_max(), γ >= 0)
end
function Distributions.ccdf(d::UserScale{PCSkewNormal}, γ::Real)
    γ <= -SN_SKEW_MAX && return one(float(γ))
    γ >= SN_SKEW_MAX && return zero(float(γ))
    return two_sided_ccdf(d.prior.λ, skew_distance(γ), skew_distance_max(), γ >= 0)
end
# By Newton's steps on d(g) = target from the chord's g, as each takes a
# quadrature, bisecting the bracket when a step leaves it.
function Distributions.quantile(d::UserScale{PCSkewNormal}, q::Real)
    q <= 0 && return -SN_SKEW_MAX
    q >= 1 && return SN_SKEW_MAX
    upper, target = two_sided_distance(d.prior.λ, q, skew_distance_max())
    iszero(target) && return 0.0
    lo, hi = 0.0, SN_SKEW_MAX
    g = SN_SKEW_MAX * target / skew_distance_max()
    for _ in 1:200
        f, f′ = skewnormal_distance_derivative(g)
        f == target && break
        f < target ? (lo = g) : (hi = g)
        next = g + (target - f) / f′
        lo < next < hi || (next = (lo + hi) / 2)
        done = abs(next - g) <= 2 * eps(g)
        g = next
        done && break
    end
    return upper ? g : -g
end

# ---------------------------------------------------------------------------
# Tails.

Base.minimum(d::UserScale{<:Union{PCGevTail, PCEgpTail}}) = d.prior.low
Base.maximum(d::UserScale{<:Union{PCGevTail, PCEgpTail}}) = d.prior.high

# d(ξ) = ξ√(2/(1 - ξ)) ~ Exp(λ) truncated to (d(low), d(high)).
function gevtail_bounds(p::PCGevTail)
    elo, ehi = exp(-p.λ * gev_tail_distance(p.low)), exp(-p.λ * gev_tail_distance(p.high))
    return elo, elo - ehi
end
function Distributions.logpdf(d::UserScale{PCGevTail}, ξ::Real)
    p = d.prior
    p.low < ξ < p.high || return oftype(float(ξ), -Inf)
    d′ = (2 - ξ) * sqrt(2) / 2 / (1 - ξ)^1.5
    return log(p.λ) - p.λ * gev_tail_distance(ξ) + log(d′) - log(last(gevtail_bounds(p)))
end
function Distributions.logcdf(d::UserScale{PCGevTail}, ξ::Real)
    p = d.prior
    ξ <= p.low && return oftype(float(ξ), -Inf)
    ξ >= p.high && return zero(float(ξ))
    elo, mass = gevtail_bounds(p)
    return log(elo - exp(-p.λ * gev_tail_distance(ξ))) - log(mass)
end
function Distributions.ccdf(d::UserScale{PCGevTail}, ξ::Real)
    p = d.prior
    ξ <= p.low && return one(float(ξ))
    ξ >= p.high && return zero(float(ξ))
    elo, mass = gevtail_bounds(p)
    return (exp(-p.λ * gev_tail_distance(ξ)) - (elo - mass)) / mass
end
# ξ²/(1 - ξ) = d²/2: ξ = (√(d⁴ + 8d²) - d²)/4.
function Distributions.quantile(d::UserScale{PCGevTail}, q::Real)
    p = d.prior
    elo, mass = gevtail_bounds(p)
    dist = -log(elo - q * mass) / p.λ
    return clamp((sqrt(dist^4 + 8 * dist^2) - dist^2) / 4, p.low, p.high)
end

# A Laplace(0, 1/λ) law truncated to the interval (|ξ| the distance).
egptail_law(d::UserScale{PCEgpTail}) = truncated(Laplace(0.0, 1 / d.prior.λ), d.prior.low, d.prior.high)
Distributions.logpdf(d::UserScale{PCEgpTail}, ξ::Real) = insupport(d, ξ) ? logpdf(egptail_law(d), ξ) : oftype(float(ξ), -Inf)
Distributions.logcdf(d::UserScale{PCEgpTail}, ξ::Real) = logcdf(egptail_law(d), ξ)
Distributions.ccdf(d::UserScale{PCEgpTail}, ξ::Real) = ccdf(egptail_law(d), ξ)
Distributions.quantile(d::UserScale{PCEgpTail}, q::Real) = quantile(egptail_law(d), q)

# ---------------------------------------------------------------------------
# PRW2's range: R-INLA's P(r < s), with the density of log r less log r.

Distributions.logpdf(d::UserScale{PCPRW2Range}, r::Real) = r > 0 ? logdensity(d.prior, log(r)) - log(r) : oftype(float(r), -Inf)
Distributions.logcdf(d::UserScale{PCPRW2Range}, r::Real) = r > 0 ? log(prw2_range_cdf(r, d.prior.λ, d.prior.h)) : oftype(float(r), -Inf)
Distributions.ccdf(d::UserScale{PCPRW2Range}, r::Real) = r > 0 ? 1 - prw2_range_cdf(r, d.prior.λ, d.prior.h) : one(float(r))
function Distributions.quantile(d::UserScale{PCPRW2Range}, q::Real)
    q <= 0 && return 0.0
    q >= 1 && return Inf
    F(t) = prw2_range_cdf(exp(t), d.prior.λ, d.prior.h)
    lo, hi = log(d.prior.h) - 1.0, log(d.prior.h) + 1.0
    while F(lo) > q
        lo -= 2 * abs(lo) + 1
    end
    while F(hi) < q
        hi += 2 * abs(hi) + 1
    end
    return exp(bisect_monotone(F, q, lo, hi; increasing = true))
end

# ---------------------------------------------------------------------------
# The joint PC prior of an AR(p) model's partial autocorrelations.

"""
    PCPacf(order, λ)

R-INLA's joint penalised-complexity prior `pc.ar` of the partial
autocorrelations `ψ = (ψ₁, …, ψₚ) ∈ (-1, 1)ᵖ` of an AR(`order`) model, as a
`ContinuousMultivariateDistribution` (R-INLA's `inla.pc.ar.dpacf` and
`inla.pc.ar.rpacf`). With `γₖ = -log(1 - ψₖ²)` and `r = Σₖ γₖ/2`, the
distance from white noise (`ψ = 0`) is `√(2r)`, exponential with rate `λ`;
given `r` the point `γ/(2r)` is uniform on the simplex, and each `ψₖ` takes
either sign with probability ½, so

    log π(ψ) = log λ - λ√(2r) - log √(2r) - (p - 1) log r + log (p - 1)! - p log 2 + Σₖ log(|ψₖ|/(1 - ψₖ²)).

For `p = 1` it is [`PCCorrelation0`](@ref)'s law. [`AR`](@ref) takes
independent [`PCCorrelation0`](@ref) priors for its partial
autocorrelations by default, as R-INLA does, and `AR(p; pacf = PCPacf(p, λ))`
this joint prior (R-INLA's `pc.ar`, which its inla program evaluates with
the order unset; [`INLACompat`](@ref) computes it as R-INLA with fix 100 of
the fork `ecorecipes/r-inla` does).
"""
struct PCPacf <: ContinuousMultivariateDistribution
    order::Int
    λ::Float64
    function PCPacf(order::Integer, λ::Real)
        order >= 1 || throw(ArgumentError("PCPacf needs order ≥ 1"))
        λ > 0 || throw(ArgumentError("PCPacf needs λ > 0"))
        return new(Int(order), Float64(λ))
    end
end

Base.length(d::PCPacf) = d.order
Distributions.insupport(d::PCPacf, ψ::AbstractVector{<:Real}) = length(ψ) == d.order && all(x -> -1 < x < 1, ψ)

function Distributions._logpdf(d::PCPacf, ψ::AbstractVector{<:Real})
    all(x -> -1 < x < 1, ψ) || return oftype(float(first(ψ)), -Inf)
    d.order == 1 && return logpdf(UserScale(PCCorrelation0(NaN, NaN, d.λ)), only(ψ))
    return pc_pacf_logpdf(d.λ, ψ, abs.(ψ))
end

# The density with the magnitudes |ψₖ| of its Jacobian given, and the
# distance's r at least `rmin`.
function pc_pacf_logpdf(λ, ψ, absψ; rmin = 0.0)
    p = length(ψ)
    r = max(sum(x -> -log1p(-x^2), ψ) / 2, rmin)
    iszero(r) && return oftype(r, Inf)
    s = sqrt(2r)
    jacobian = sum(log(a) - log1p(-x^2) for (x, a) in zip(ψ, absψ))
    return log(λ) - λ * s - log(s) - (p - 1) * log(r) + logfactorial(p - 1) - p * log(2.0) + jacobian
end

# γ = 2r z/Σz for z ~ Exp(1)ᵖ (a uniform point of the simplex) and r = δ²/2,
# δ ~ Exp(λ); ψₖ = ±√(1 - e^{-γₖ}), each sign with probability ½, and below 1
# where it rounds to 1.
function Distributions._rand!(rng::AbstractRNG, d::PCPacf, ψ::AbstractVector{<:Real})
    z = randexp(rng, d.order)
    r = randexp(rng)^2 / (2 * d.λ^2)
    for k in eachindex(ψ, z)
        γ = 2 * r * z[k] / sum(z)
        ψ[k] = (rand(rng, Bool) ? 1 : -1) * min(sqrt(-expm1(-γ)), prevfloat(1.0))
    end
    return ψ
end
