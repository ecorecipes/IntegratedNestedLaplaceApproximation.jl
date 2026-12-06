# The Tweedie distribution with power 1 < p < 2 (R-INLA's `tweedie`): a
# compound Poisson–gamma distribution with an atom at zero.
# Docs: docs/src/guide/family_parity.md.

"""
    Tweedie(μ, φ, p)

The Tweedie distribution with mean `μ > 0`, dispersion `φ > 0` and power
`1 < p < 2`, so `Var(Y) = φμᵖ`: `Y` is a sum of `N ~ Poisson(λ)` gamma
variables with shape `(2 - p)/(p - 1)` and scale `φ(p - 1)μ^{p - 1}`,
`λ = μ^{2-p}/(φ(2 - p))`. It has an atom `P(Y = 0) = exp(-λ)`, which
`logpdf(d, 0)` returns, and a density on `y > 0` evaluated by Dunn and
Smyth's series, summed until its terms fall below `e⁻³⁷` of the largest.
[`INLACompat`](@ref) sums it between R-INLA's bounds
([`inla_tweedie_logpdf`](@ref)), corrected where R-INLA's drop the largest
terms.

As a family it is R-INLA's `tweedie`: `μ = exp(η)`, `p = 1 + logistic(θ₁)`
and `φ = exp(θ₂)/scale`.
"""
struct Tweedie{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    φ::T
    p::T
    Tweedie{T}(μ::T, φ::T, p::T) where {T <: Real} = new{T}(μ, φ, p)
end

function Tweedie(μ::Real, φ::Real, p::Real; check_args::Bool = true)
    check_args && (μ > 0 && φ > 0 && 1 < p < 2 || throw(DomainError((μ, φ, p), "Tweedie needs μ > 0, φ > 0 and 1 < p < 2")))
    T = promote_type(typeof(μ), typeof(φ), typeof(p))
    return Tweedie{T}(T(μ), T(φ), T(p))
end
Tweedie() = Tweedie(1.0, 1.0, 1.5)

Distributions.params(d::Tweedie) = (d.μ, d.φ, d.p)
Base.minimum(::Tweedie) = 0.0
Base.maximum(::Tweedie) = Inf
Distributions.insupport(::Tweedie, y::Real) = y >= 0
Statistics.mean(d::Tweedie) = d.μ
Statistics.var(d::Tweedie) = d.φ * d.μ^d.p

# The Poisson rate, gamma shape and gamma scale of the compound representation.
tweedie_poisson_gamma(d::Tweedie) =
    (d.μ^(2 - d.p) / (d.φ * (2 - d.p)), (2 - d.p) / (d.p - 1), d.φ * (d.p - 1) * d.μ^(d.p - 1))

const TWEEDIE_DROP = 37.0

"""
    tweedie_log_series(y, φ, p)

`log Σⱼ Wⱼ` of Dunn and Smyth's series for the Tweedie density at `y > 0`,
with `log Wⱼ = j log z - log j! - log Γ(-αj)`, `α = (p - 2)/(p - 1)` and
`log z = -α log y - log(φ)/(p - 1) + α log(p - 1) - log(2 - p)`: the terms
from the largest, near `j = max(10, y^{2-p}/(φ(2 - p)))` as in R-INLA,
outwards until they fall below `e⁻³⁷` of it.
"""
function tweedie_log_series(y, φ, p)
    p1, p2 = p - 1, 2 - p
    α = -p2 / p1
    logz = -α * log(y) - log(φ) / p1 + α * log(p1) - log(p2)
    logW(j) = j * logz - logfactorial(j) - loggamma(-α * j)
    # The terms are log-concave in j: climb to the largest.
    j = max(1, round(Int, max(10.0, primal(y)^primal(p2) / (primal(φ) * primal(p2)))))
    while j > 1 && primal(logW(j - 1)) > primal(logW(j))
        j -= 1
    end
    while primal(logW(j + 1)) > primal(logW(j))
        j += 1
    end
    wmax = logW(j)
    total = one(wmax)
    for step in (-1, 1)
        k = j + step
        while k >= 1
            w = logW(k) - wmax
            primal(w) < -TWEEDIE_DROP && break
            total += exp(w)
            k += step
        end
    end
    return wmax + log(total)
end

function Distributions.logpdf(d::Tweedie, y::Real)
    y >= 0 || return oftype(float(d.μ), -Inf)
    μ, φ, p = d.μ, d.φ, d.p
    p1, p2 = p - 1, 2 - p
    y == 0 && return -μ^p2 / (φ * p2)
    return -μ^p2 / (φ * p2) - y / (φ * p1 * μ^p1) - log(y) + tweedie_log_series(y, φ, p)
end
Distributions.pdf(d::Tweedie, y::Real) = exp(logpdf(d, y))

function Distributions.cdf(d::Tweedie, y::Real)
    y < 0 && return zero(float(d.μ))
    λ, shape, scale = tweedie_poisson_gamma(d)
    y == 0 && return exp(-λ)
    total = exp(-λ)
    N = Poisson(λ)
    n_hi = max(1, ceil(Int, λ + 40 * sqrt(λ) + 40))
    for n in 1:n_hi
        total += pdf(N, n) * cdf(Gamma(n * shape, scale), y)
    end
    return min(total, one(total))
end

function Base.rand(rng::AbstractRNG, d::Tweedie)
    λ, shape, scale = tweedie_poisson_gamma(d)
    n = rand(rng, Poisson(λ))
    return n == 0 ? zero(float(d.μ)) : rand(rng, Gamma(n * shape, scale))
end

struct TweedieFamily <: BuiltinFamily end

builtin_family(::Type{Tweedie}; kwargs...) = (TweedieFamily(), kwargs)
family_name(::TweedieFamily) = "tweedie"
aux_defaults(::TweedieFamily) = (scale = 1.0,)
default_link(::TweedieFamily) = LogLink()
default_hyperparameters(::TweedieFamily) =
    (p = Hyperparameter("p_intern parameter for Tweedie", RangeTransform(1.0, 2.0), GaussianPrior(0.0, 100.0), 0.0;
                        user_name = "p parameter for Tweedie"),
     dispersion = Hyperparameter("Log dispersion parameter for Tweedie", LogTransform(), LogGamma(100.0, 100.0), -4.0;
                                 user_name = "Dispersion parameter for Tweedie"))

# The power 1 + logistic(θ₁) from the internal θ.
distribution(ℓ::Likelihood{TweedieFamily}, η, θ, aux) =
    Tweedie(inverse_link(ℓ, η, θ, aux), exp(θ[2]) / aux.scale, 1 + logistic(θ[1]); check_args = false)

"""
    inla_tweedie_series(y, φ, p, jstar)

R-INLA's series for the Tweedie density at `y > 0` (`dtweedie2`,
inlaprog/src/tweedie2.c), in its build's arithmetic: `(log y, Σ, w)` with
`log Σⱼ Wⱼ = w + log Σ`, `log Wⱼ = j log z - log j! - log Γ(-αj)` (log j! the
running sum of log j it caches, as [`inla_lnfact`](@ref), log Γ by
`inla_lgamma_fast_m`), scaled by the largest, `w`, and summed by
`GMRFLib_dsum`. The sum runs between bounds found by stepping by 5, 7, 9,
… until the Stirling estimate `j(c - log(j)/(p - 1))` of `log Wⱼ` falls 30
below that of the largest term, `j* = y^{2-p}/(φ(2 - p))` (`jstar`):
upwards from `jₘ = max(10, j*)` and downwards from `j*`, as R-INLA with its
fork's fix 003 does
([`fix/003-tweedie-series-drops-largest-terms`](https://github.com/ecorecipes/r-inla/tree/fix/003-tweedie-series-drops-largest-terms)).
"""
function inla_tweedie_series(y::Float64, φ::Float64, p::Float64, jstar::Float64)
    p1, p2 = p - 1.0, 2.0 - p
    α, a1 = -p2 / p1, 1.0 / p1
    ly = amath_log(y)
    cc = fma(α, amath_log(p1), -amath_log(p2))
    jmax = c_fmax(10.0, amath_pow(y, p2) / (φ * p2))
    logz = fma(-α, ly, -(a1 * amath_log(φ))) + cc
    c = fma(α, amath_log(-α), logz + a1)
    level = a1 * jstar - 30.0
    below(j) = j * fma(-a1, amath_log(Float64(j)), c) < level
    upper, inc = unsafe_trunc(Int, jmax), 5
    while true
        upper += inc
        below(upper) && break
        inc += 2
    end
    lower, inc = unsafe_trunc(Int, jstar), 5
    while true
        lower -= inc
        (lower < 1 || below(lower)) && break
        inc += 2
    end
    lower = max(1, lower)
    terms = [fma(Float64(j), logz, -(inla_lnfact(j) + inla_lgamma_fast_m(-α * j))) for j in lower:upper]
    w = foldl(c_fmax, terms)
    return ly, gmrflib_dsum([amath_exp(t - w) for t in terms]), w
end

# R-INLA's Tweedie log-density at the means μ from the series
# (inla_llike_tweedie2_1): μ^{2-p}(-y/(φ(p - 1)μ) - 1/(φ(2 - p))) + (w - log y + log Σ),
# fused; at y = 0 the atom, -μ^{2-p}/(φ(2 - p)).
function inla_tweedie_logpdfs(y::Float64, μs, φ::Float64, p::Float64, series)
    p1, p2 = p - 1.0, 2.0 - p
    iszero(y) && return [-amath_pow(μ, p2) / (φ * p2) for μ in μs]
    ly, total, w = series
    c = (w - ly) + amath_log(total)
    a, b = -1.0 / (φ * p2), φ * p1
    return [fma(amath_pow(μ, p2), -y / (b * μ) + a, c) for μ in μs]
end

"""
    inla_tweedie_logpdf(y, μ, φ, p)

R-INLA's Tweedie log-density (`dtweedie2`), used under [`INLACompat`](@ref),
in its arithmetic: the series of [`inla_tweedie_series`](@ref) with its
terms down to 30 below the Stirling estimate of the largest, `j*/(p - 1)`.
R-INLA compares with `jₘ/(p - 1)` instead, and searches downwards from
`jₘ`, which are wrong when `jₘ` is clamped at 10: for small `y` (where
`j* < 10`) the search then stops at `j = 5` and drops the largest terms, so
that its log-density is too small, by up to tens of nats
(`inlaprog/src/tweedie2.c`, lines 139–165). As R-INLA with its fork's fix
003, the package compares with the largest term and searches downwards from
it.
"""
function inla_tweedie_logpdf(y::Real, μ::Real, φ::Real, p::Real)
    y, φ, p = Float64(y), Float64(φ), Float64(p)
    series = iszero(y) ? nothing : inla_tweedie_series(y, φ, p, amath_pow(y, 2.0 - p) / (φ * (2.0 - p)))
    return only(inla_tweedie_logpdfs(y, (Float64(μ),), φ, p, series))
end

"""
    inla_ptweedie(y, μ, φ, p)

R-INLA's Tweedie distribution function (`ptweedie2`,
inlaprog/src/tweedie2.c), for its PIT values under [`INLACompat`](@ref), in
its build's arithmetic: `Σₙ P(N = n) P(Gamma(nα, γ) ≤ y)` with
`N ~ Poisson(λ)`, from the first `n` whose Poisson probability is within
10⁻⁶ of the largest's (by bisection) until the probabilities summed reach
0.999. The gamma probabilities are GSL's ([`gsl_cdf_gamma_P`](@ref)), or
R-INLA's fast normal approximation from `n = round(1 + 16/α)` on; when the
stride `⌊0.707107√λ⌋` exceeds 1 their logarithms (Rmath's
[`rmath_pgamma`](@ref)) are interpolated linearly between every stride-th
`n`.
"""
function inla_ptweedie(y::Float64, μ::Float64, φ::Float64, p::Float64)
    λ = amath_pow(μ, 2.0 - p) / (φ * (2.0 - p))
    logλ = amath_log(λ)
    α = (2.0 - p) / (p - 1.0)
    γ = (φ * (p - 1.0)) * amath_pow(μ, p - 1.0)
    c1, c2 = α * γ, sqrt(α) * γ
    ngauss = unsafe_trunc(Int, round(1.0 + 1.0 / (α * 0.0625), RoundNearestTiesAway))
    stride = max(1, unsafe_trunc(Int, 0.707107 * sqrt(λ)))
    log_poisson(n) = fma(Float64(n), logλ, -λ) - inla_lnfact(n)
    z(n) = fma(-Float64(n), c1, y) / (sqrt(Float64(n)) * c2)
    gamma_cdf(n) = n < ngauss ? gsl_cdf_gamma_P(y, n * α, γ) : inla_cdf_normal_fast(z(n))
    log_gamma_cdf(n) = n < ngauss ? rmath_pgamma(y, n * α, γ; log = true) : inla_logcdf_normal_fast(z(n))
    n0 = 0
    lprob = log_poisson(n0)
    lprob_max = log_poisson(unsafe_trunc(Int, round(λ, RoundNearestTiesAway)))
    total = pacc = amath_exp(lprob)
    if lprob - lprob_max < -13.815510557964274                 # log 10⁻⁶
        low, high = 0, max(n0 + 1, unsafe_trunc(Int, fma(-4.0, sqrt(λ), λ)))
        while true
            mid = (low + high) ÷ 2
            log_poisson(mid) - lprob_max > -13.815510557964274 ? (high = mid) : (low = mid)
            high - low <= 1 && break
        end
        n0 = high
        lprob = log_poisson(n0)
        pacc = amath_exp(lprob)
        total = pacc * gamma_cdf(n0)
    end
    n0 += 1
    if stride == 1
        n = n0
        while pacc < 0.999
            lprob += logλ - amath_log(Float64(n))
            prob = amath_exp(lprob)
            pacc += prob
            total = fma(prob, gamma_cdf(n), total)
            n += 1
        end
        return total
    end
    left = log_gamma_cdf(n0)
    n = n0
    while pacc < 0.999
        right = log_gamma_cdf(n + stride)
        for k in (n == n0 ? 0 : 1):stride
            w = k / Float64(stride)
            est = fma(1.0 - w, left, w * right)
            lprob += logλ - amath_log(Float64(n + k))
            pacc += amath_exp(lprob)
            total += amath_exp(lprob + est)
        end
        left = right
        n += stride
    end
    return total
end

# R-INLA's power 1 + e/(1 + e), e = exp(θ₁) (map_interval on (1, 2)), and
# dispersion exp(θ₂)/scale, with libamath's exp.
function inla_tweedie_parameters(θ, aux)
    e = amath_exp(Float64(θ[1]))
    return 1.0 + e / (1.0 + e), amath_exp(Float64(θ[2])) / Float64(aux.scale)
end

function loglik_batch(ℓ::Likelihood{TweedieFamily, LogLink}, y::Real, offset::Real, xs, θ, aux, ::INLACompat)
    p, φ = inla_tweedie_parameters(θ, aux)
    y = Float64(y)
    series = iszero(y) ? nothing : inla_tweedie_series(y, φ, p, amath_pow(y, 2.0 - p) / (φ * (2.0 - p)))
    return inla_tweedie_logpdfs(y, [amath_exp(x + offset) for x in xs], φ, p, series)
end
loglik(ℓ::Likelihood{TweedieFamily, LogLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat) =
    only(loglik_batch(ℓ, y, 0.0, (η,), θ, aux, numerics))
function likelihood_cdf(ℓ::Likelihood{TweedieFamily, LogLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    p, φ = inla_tweedie_parameters(θ, aux)
    return inla_ptweedie(Float64(y), amath_exp(η), φ, p)
end
function loglik(ℓ::Likelihood{TweedieFamily}, y::Real, η, θ, aux, ::INLACompat)
    d = distribution(ℓ, η, θ, aux)
    return inla_tweedie_logpdf(y, d.μ, d.φ, d.p)
end
