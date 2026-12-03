# Poisson-type families: R-INLA's gpoisson, npoisson, nzpoisson, bell,
# poisson.special1, gammacount, gammacountmean, tpoisson and rcpoisson.
# Docs: docs/src/guide/family_parity.md.

"""
    GeneralizedPoisson(μ, φ, p)

The generalised Poisson distribution with mean `μ` and overdispersion `φ`:
with `a = μ + φ μᵖ⁻¹ y` and `b = 1 + φ μᵖ⁻¹`,

    P(Y = y) = μ aʸ⁻¹ b⁻ʸ exp(-a/b) / y!,

Consul's generalised Poisson with variance `μ (1 + φ μᵖ⁻¹)²`. As a family it
is R-INLA's `gpoisson`: `μ = E g⁻¹(η)` (log link), `φ = exp(θ₁)` (prior
log-gamma(1, 1), initial θ₁ = 0) and `p = θ₂`, fixed at 1 by default (prior
`N(1, precision 100)` when free). R-INLA's result swaps the names of `p`
("Parameter p for gpoisson" is the internal one), which are kept.
"""
struct GeneralizedPoisson{T <: Real} <: DiscreteUnivariateDistribution
    μ::T
    φ::T
    p::T
end
GeneralizedPoisson(μ::Real, φ::Real, p::Real) = GeneralizedPoisson(promote(μ, φ, p)...)
GeneralizedPoisson() = GeneralizedPoisson(1.0, 1.0, 1.0)

Distributions.params(d::GeneralizedPoisson) = (d.μ, d.φ, d.p)
Base.minimum(::GeneralizedPoisson) = 0
Base.maximum(::GeneralizedPoisson) = Inf
Distributions.insupport(::GeneralizedPoisson, y::Real) = isinteger(y) && y >= 0

function Distributions.logpdf(d::GeneralizedPoisson, y::Real)
    insupport(d, y) || return oftype(float(d.μ), -Inf)
    c = d.φ * d.μ^(d.p - 1)
    a, b = d.μ + c * y, 1 + c
    return log(d.μ) + (y - 1) * log(a) - y * log(b) - logfactorial(Int(y)) - a / b
end
Distributions.pdf(d::GeneralizedPoisson, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::GeneralizedPoisson, y::Real) = y < 0 ? zero(float(d.μ)) : sum(pdf(d, k) for k in 0:floor(Int, y))
Statistics.mean(d::GeneralizedPoisson) = d.μ
Statistics.var(d::GeneralizedPoisson) = d.μ * (1 + d.φ * d.μ^(d.p - 1))^2

struct GeneralizedPoissonFamily <: BuiltinFamily end

builtin_family(::Type{GeneralizedPoisson}; kwargs...) = (GeneralizedPoissonFamily(), kwargs)
family_name(::GeneralizedPoissonFamily) = "gpoisson"
aux_defaults(::GeneralizedPoissonFamily) = (E = 1.0,)
default_link(::GeneralizedPoissonFamily) = LogLink()
default_hyperparameters(::GeneralizedPoissonFamily) =
    (overdispersion = Hyperparameter("Log overdispersion for gpoisson", LogTransform(), LogGamma(1.0, 1.0), 0.0;
                                     user_name = "Overdispersion for gpoisson"),
     p = Hyperparameter("Parameter p for gpoisson", IdentityTransform(), GaussianPrior(1.0, 100.0), 1.0; fixed = true,
                        user_name = "Parameter p_intern for gpoisson"))

distribution(::GeneralizedPoissonFamily, μ, θ, aux) = GeneralizedPoisson(aux.E * μ, θ.overdispersion, θ.p)

# R-INLA's gpoisson with the log link (loglikelihood_gpoisson), for
# INLACompat: μ = E exp(η), a = μ + φμᵖ⁻¹y, b = 1 + φμᵖ⁻¹ and
# log μ + (y - 1) log a - y log b - log y! - a/b, with libamath, its
# log-factorials and fused products; its CDF sums the probabilities from 0.
function inla_gpoisson_logpmf(μ::Float64, φ::Float64, p::Float64, y::Float64, lfact::Float64)
    t = amath_pow(μ, p - 1.0)
    a = fma(φ * t, y, μ)
    b = fma(φ, t, 1.0)
    return (fma(-y, amath_log(b), fma(y - 1.0, amath_log(a), amath_log(μ))) - lfact) - a / b
end
inla_gpoisson_parameters(ℓ, η, θ, aux) = (Float64(aux.E) * amath_exp(η), amath_exp(Float64(θ[1])), Float64(θ[2]))
function loglik(ℓ::Likelihood{GeneralizedPoissonFamily, LogLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    μ, φ, p = inla_gpoisson_parameters(ℓ, η, θ, aux)
    return inla_gpoisson_logpmf(μ, φ, p, Float64(y), inla_lnfact(y))
end
function likelihood_cdf(ℓ::Likelihood{GeneralizedPoissonFamily, LogLink}, y::Real, η, θ, aux, ::INLACompat)
    μ, φ, p = inla_gpoisson_parameters(ℓ, Float64(η), θ, aux)
    F = 0.0
    for k in 0:unsafe_trunc(Int, Float64(y))
        F += amath_exp(inla_gpoisson_logpmf(μ, φ, p, Float64(k), inla_lnfact(k)))
    end
    return F
end

"""
    RoundedNormal(μ, σ)

The distribution of a `Normal(μ, σ)` variable rounded to the nearest
integer: `P(Y = y) = Φ((y + ½ - μ)/σ) - Φ((y - ½ - μ)/σ)`.

`Likelihood(Poisson; normal_approximation = true)` is R-INLA's `npoisson`,
the normal approximation `RoundedNormal(μ, √μ)` of a Poisson with mean
`μ = E g⁻¹(η)`. R-INLA approximates its probabilities by Simpson's rule,
`(φ(y - ½) + 4φ(y) + φ(y + ½))/6` with `φ` the `Normal(μ, √μ)` density,
which [`INLACompat`](@ref) reproduces (a relative error of order
`1/(2880 μ²)`).
"""
struct RoundedNormal{T <: Real} <: DiscreteUnivariateDistribution
    μ::T
    σ::T
end
RoundedNormal(μ::Real, σ::Real) = RoundedNormal(promote(μ, σ)...)

Distributions.params(d::RoundedNormal) = (d.μ, d.σ)
Base.minimum(::RoundedNormal) = -Inf
Base.maximum(::RoundedNormal) = Inf
Distributions.insupport(::RoundedNormal, y::Real) = isinteger(y)

Distributions.logpdf(d::RoundedNormal, y::Real) =
    insupport(d, y) ? log_probability_between(Normal(d.μ, d.σ), y - 0.5, y + 0.5) : oftype(float(d.μ), -Inf)
Distributions.pdf(d::RoundedNormal, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::RoundedNormal, y::Real) = cdf(Normal(d.μ, d.σ), floor(y) + 0.5)
Statistics.mean(d::RoundedNormal) = d.μ

# R-INLA's Poisson log-likelihood with the log link,
# `y η + y log E - log⌊y⌋! - E exp(η)` (`y log E` dropped at E = 0), as it is
# evaluated (loglikelihood_poisson, also xpoisson's): libamath's exp and log,
# its log-factorials of ⌊y⌋ and the fused multiply-adds of its build.
function inla_poisson_log_link_loglik(y::Real, η::Float64, E::Float64)
    normc = fma(Float64(y), E > 0 ? amath_log(E) : 0.0, -inla_lnfact(y))
    e = amath_exp(η)
    return y > 0 ? fma(-E, e, fma(Float64(y), η, normc)) : fma(-E, e, normc)
end

# R-INLA's Poisson log-likelihood in its arithmetic, and npoisson's
# Simpson-rule probabilities.
function loglik(ℓ::Likelihood{PoissonFamily}, y::Real, η, θ, aux, ::INLACompat)
    if !ℓ.family.normal_approximation
        η isa Float64 || return loglik(ℓ, y, η, θ, aux)
        E = Float64(aux.E)
        ℓ.link isa LogLink && return inla_poisson_log_link_loglik(y, η, E)
        # R-INLA's other links: y log λ + y log E - log y! - Eλ.
        normc = fma(Float64(y), E > 0 ? amath_log(E) : 0.0, -inla_lnfact(y))
        λ = rinla_inverse_link(ℓ, η, θ, aux)
        return fma(-E, λ, fma(Float64(y), amath_log(λ), normc))
    end
    if ℓ.link isa LogLink && η isa Float64
        μ = Float64(aux.E) * amath_exp(η)
        τ = 1.0 / μ
        r = Float64(y) - μ
        h = -0.5 * τ
        mid = (r * r) * h
        left, right = fma(h, (r - 0.5) * (r - 0.5), -mid), fma(h, (r + 0.5) * (r + 0.5), -mid)
        return ((fma(0.5, amath_log(τ), LOG_NORMC_GAUSSIAN) - 1.791759469228054957313) + mid) +
               amath_log((4.0 + amath_exp(left)) + amath_exp(right))
    end
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    τ = 1 / μ
    r = y - μ
    right, mid, left = -0.5 * τ * (r + 0.5)^2, -0.5 * τ * r^2, -0.5 * τ * (r - 0.5)^2
    return LOG_NORMC_GAUSSIAN + 0.5 * log(τ) - 1.791759469228054957313 + mid + log(4 + exp(left - mid) + exp(right - mid))
end

# R-INLA's Poisson distribution function (loglikelihood_poisson): GSL's for
# means up to 10⁴ (gsl_cdf_poisson_P), a normal approximation above, also for
# npoisson (loglikelihood_npoisson), with R-INLA's Φ (gmrflib_cdfnorm).
function likelihood_cdf(ℓ::Likelihood{PoissonFamily, LogLink}, y::Real, η, θ, aux, numerics::INLACompat)
    μ = aux.E * amath_exp(η)
    ℓ.family.normal_approximation && return gmrflib_cdfnorm((y + 0.5 - μ) / sqrt(μ))
    return inla_poisson_cdf(y, μ)
end

# At a zero mean the observation is 0 with probability 1, so the CDF is 1:
# R-INLA gives 1 for y = 0 and leaves y > 0 unset (an Assert that sets
# nothing), a bug fixed in both numerics.
function inla_poisson_cdf(y::Real, μ)
    iszero(μ) && return 1.0
    μ > 10000.0 && return gmrflib_cdfnorm((y + 0.5 - μ) / sqrt(μ))
    return gsl_cdf_poisson_P(unsafe_trunc(Int, y), μ)
end

# The zero-truncated Poisson (R-INLA's `nzpoisson`), as Distributions.jl's
# `truncated(Poisson(); lower = 1)`, with mean parameter E g⁻¹(η) (log link);
# its log-likelihood is written out so that it differentiates.
const ZeroTruncatedPoisson = Truncated{Poisson, Discrete}

function family_type(d::Truncated{<:Poisson})
    (minimum(d) == 1 && maximum(d) == Inf) ||
        throw(ArgumentError("a truncated Poisson family must be truncated(Poisson(); lower = 1), the zero-truncated Poisson"))
    return ZeroTruncatedPoisson
end
struct ZeroTruncatedPoissonFamily <: BuiltinFamily end

builtin_family(::Type{ZeroTruncatedPoisson}; kwargs...) = (ZeroTruncatedPoissonFamily(), kwargs)
family_name(::ZeroTruncatedPoissonFamily) = "nzpoisson"
aux_defaults(::ZeroTruncatedPoissonFamily) = (E = 1.0,)
default_link(::ZeroTruncatedPoissonFamily) = LogLink()
distribution(::ZeroTruncatedPoissonFamily, μ, θ, aux) = truncated(Poisson(aux.E * μ); lower = 1)

function loglik(ℓ::Likelihood{ZeroTruncatedPoissonFamily}, y::Real, η, θ, aux)
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    return logpdf(Poisson(μ), y) - log1mexp(-μ)
end

# R-INLA's PIT of nzpoisson, F(y)/P(Y > 0), keeps P(Y = 0) in the numerator
# and can exceed 1 (inla-likelihood.c, loglikelihood_nzpoisson), a bug: both
# numerics use the zero-truncated CDF, (F(y) - P(Y = 0))/P(Y > 0).

"""
    OneInflated(base, p = 0.5)

The one-inflated distribution `p δ₁ + (1 - p) base`: one with probability
`p`, otherwise a draw from the count distribution `base`. As a family,
`OneInflated(truncated(Poisson(); lower = 1))` is R-INLA's
`poisson.special1`, a zero-truncated Poisson with mean parameter
`E g⁻¹(η)` (log link) and an excess of ones, `p = logistic(θ)` (prior
`N(-1, precision 0.2)`, initial θ = -1).
"""
struct OneInflated{D <: DiscreteUnivariateDistribution, T <: Real} <: DiscreteUnivariateDistribution
    base::D
    p::T
end
OneInflated(base::DiscreteUnivariateDistribution) = OneInflated(base, 0.5)

Distributions.params(d::OneInflated) = (d.base, d.p)
Base.minimum(d::OneInflated) = min(1, minimum(d.base))
Base.maximum(d::OneInflated) = max(1, maximum(d.base))
Distributions.insupport(d::OneInflated, y::Real) = y == 1 || insupport(d.base, y)

function Distributions.logpdf(d::OneInflated, y::Real)
    ll = log1p(-d.p) + logpdf(d.base, y)
    return y == 1 ? logaddexp(log(d.p), ll) : ll
end
Distributions.pdf(d::OneInflated, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::OneInflated, y::Real) = (y >= 1 ? d.p : zero(d.p)) + (1 - d.p) * cdf(d.base, y)
Statistics.mean(d::OneInflated) = d.p + (1 - d.p) * mean(d.base)

family_type(d::OneInflated) = OneInflated{family_type(d.base)}

struct OneInflatedPoissonFamily <: BuiltinFamily end

builtin_family(::Type{OneInflated{ZeroTruncatedPoisson}}; kwargs...) = (OneInflatedPoissonFamily(), kwargs)
family_name(::OneInflatedPoissonFamily) = "poisson.special1"
aux_defaults(::OneInflatedPoissonFamily) = (E = 1.0,)
default_link(::OneInflatedPoissonFamily) = LogLink()
default_hyperparameters(::OneInflatedPoissonFamily) =
    (probability = Hyperparameter("intern one-probability parameter for poisson.special1", LogitTransform(),
                                  GaussianPrior(-1.0, 0.2), -1.0; user_name = "one-probability parameter for poisson.special1"),)

# p = logistic(θ) from the internal θ.
function distribution(ℓ::Likelihood{OneInflatedPoissonFamily}, η, θ, aux)
    base = truncated(Poisson(aux.E * inverse_link(ℓ, η, θ, aux)); lower = 1)
    return OneInflated(base, logistic(θ[1]))
end

function loglik(ℓ::Likelihood{OneInflatedPoissonFamily}, y::Real, η, θ, aux)
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    p = logistic(θ[1])
    ll = log1p(-p) + logpdf(Poisson(μ), y) - log1mexp(-μ)
    return y == 1 ? logaddexp(log(p), ll) : ll
end

"""
    lambert_w0(x)

The principal branch `W₀(x)` of the Lambert W function, `W eᵂ = x`, for
`x ≥ 0`: Halley's iterations, then Newton steps that carry ForwardDiff dual
numbers (see [`refine_root`](@ref)).
"""
function lambert_w0(x::Real)
    x0 = Float64(primal(x))
    x0 >= 0 || throw(DomainError(x0, "lambert_w0 is defined here for x ≥ 0"))
    w = x0 <= ℯ ? log1p(x0) * (1 - log1p(log1p(x0)) / (2 + log1p(x0))) : log(x0) - log(log(x0))
    for _ in 1:20
        e = exp(w)
        f = w * e - x0
        δ = f / (e * (w + 1) - (w + 2) * f / (2w + 2))
        w -= δ
        abs(δ) <= 4eps(max(abs(w), floatmin())) && break
    end
    return refine_root(w -> w * exp(w) - x, w -> (w + 1) * exp(w), w, typeof(float(x)))
end

# log(Bₙ/n!) for the Bell numbers Bₙ, from exact integers by the Bell
# triangle, in a table that grows on demand.
const BELL_LOG_RATIOS = Ref([0.0])
const BELL_LOCK = ReentrantLock()

function log_bell_ratio(n::Integer)
    n >= 0 || throw(DomainError(n, "Bell numbers need n ≥ 0"))
    table = BELL_LOG_RATIOS[]
    n < length(table) && return table[n + 1]
    lock(BELL_LOCK) do
        m = max(n, 2 * length(BELL_LOG_RATIOS[]))
        row = BigInt[1]
        ratios = [0.0]
        for k in 1:m                                   # row k of the triangle starts with B_k
            next = Vector{BigInt}(undef, k + 1)
            next[1] = row[end]
            for j in 1:k
                next[j + 1] = next[j] + row[j]
            end
            row = next
            push!(ratios, Float64(log(BigFloat(row[1])) - loggamma(BigFloat(k + 1))))
        end
        BELL_LOG_RATIOS[] = ratios
    end
    return BELL_LOG_RATIOS[][n + 1]
end

"""
    Bell(λ)

The Bell distribution, `P(Y = y) = λʸ exp(1 - eᵝ) Bʸ / y!` with `β = λ` and
`B_y` the Bell numbers, with mean `λ eᵝ`. As a family it is R-INLA's
`bell`: the mean is `E g⁻¹(η)` (log link), so `λ = W₀(E g⁻¹(η))` with `W₀`
the Lambert function ([`lambert_w0`](@ref)).
"""
struct Bell{T <: Real} <: DiscreteUnivariateDistribution
    λ::T
end
Bell() = Bell(1.0)

Distributions.params(d::Bell) = (d.λ,)
Base.minimum(::Bell) = 0
Base.maximum(::Bell) = Inf
Distributions.insupport(::Bell, y::Real) = isinteger(y) && y >= 0

function Distributions.logpdf(d::Bell, y::Real)
    insupport(d, y) || return oftype(float(d.λ), -Inf)
    return ylogp(y, log(d.λ)) - exp(d.λ) + 1 + log_bell_ratio(Int(y))
end
Distributions.pdf(d::Bell, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::Bell, y::Real) = y < 0 ? zero(float(d.λ)) : sum(pdf(d, k) for k in 0:floor(Int, y))
Statistics.mean(d::Bell) = d.λ * exp(d.λ)

struct BellFamily <: BuiltinFamily end

builtin_family(::Type{Bell}; kwargs...) = (BellFamily(), kwargs)
family_name(::BellFamily) = "bell"
aux_defaults(::BellFamily) = (E = 1.0,)
default_link(::BellFamily) = LogLink()
distribution(::BellFamily, μ, θ, aux) = Bell(lambert_w0(aux.E * μ))

"""
    GammaCount(α, β)

The number of events in unit time of a renewal process whose waiting times
are Gamma with shape `α` and rate `β`:

    P(Y = y) = P(yα, β) - P((y + 1)α, β),

`P` the regularised lower incomplete gamma function (`P(0, β) = 1`); `α = 1`
gives `Poisson(β)`.

As a family it is R-INLA's `gammacount`, with `β = α E g⁻¹(η)` (log link)
and `α = exp(θ)` (prior [`PCGammaCount`](@ref)`(3)`, initial θ = 0).
`Likelihood(GammaCount; mean = true)` is R-INLA's `gammacountmean`, the
count in an observation time `T` (auxiliary data `T`) with event rate
`λ = E g⁻¹(η)`: `GammaCount(α, T (α λ + 1/(2T)))`. Under
[`INLACompat`](@ref) the probabilities are clamped to
`[2⁻²³, 1 - 2⁻²³]` as in R-INLA. R-INLA's PIT values are `P(Y > y)`, a bug;
both numerics use `P(Y ≤ y)`.
"""
struct GammaCount{T <: Real} <: DiscreteUnivariateDistribution
    α::T
    β::T
end
GammaCount(α::Real, β::Real) = GammaCount(promote(α, β)...)
GammaCount() = GammaCount(1.0, 1.0)

Distributions.params(d::GammaCount) = (d.α, d.β)
Base.minimum(::GammaCount) = 0
Base.maximum(::GammaCount) = Inf
Distributions.insupport(::GammaCount, y::Real) = isinteger(y) && y >= 0

function Distributions.logpdf(d::GammaCount, y::Real)
    insupport(d, y) || return oftype(float(d.β), -Inf)
    logP2, logQ2 = log_incomplete_gamma((y + 1) * d.α, d.β)
    y == 0 && return logQ2
    logP1, logQ1 = log_incomplete_gamma(y * d.α, d.β)
    # P₁ - P₂ = Q₂ - Q₁, from the smaller of the two tails.
    primal(logP1) < -log(2) && return logP1 + log1mexp(logP2 - logP1)
    return logQ2 + log1mexp(logQ1 - logQ2)
end
Distributions.pdf(d::GammaCount, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::GammaCount, y::Real) = y < 0 ? zero(float(d.β)) : exp(last(log_incomplete_gamma((floor(y) + 1) * d.α, d.β)))

struct GammaCountFamily <: BuiltinFamily
    mean::Bool
end

builtin_family(::Type{GammaCount}; mean::Bool = false, kwargs...) = (GammaCountFamily(mean), kwargs)
family_name(f::GammaCountFamily) = f.mean ? "gammacountmean" : "gammacount"
aux_defaults(f::GammaCountFamily) = f.mean ? (E = 1.0, T = 1.0) : (E = 1.0,)
default_link(::GammaCountFamily) = LogLink()
function default_hyperparameters(f::GammaCountFamily)
    label = f.mean ? "Gammacountmean" : "Gammacount"
    return (alpha = Hyperparameter("Log-alpha parameter for $label observations", LogTransform(), PCGammaCount(3.0), 0.0;
                                   user_name = "Alpha parameter for $label observations"),)
end

function distribution(f::GammaCountFamily, μ, θ, aux)
    α = θ.alpha
    λ = aux.E * μ
    f.mean || return GammaCount(α, α * λ)
    return GammaCount(α, aux.T * (α * λ + 1 / (2 * aux.T)))
end

# R-INLA's arithmetic (loglikelihood_gammacount, _gammacountmean): with GSL's
# gamma distribution function G(a, x, s) = gsl_cdf_gamma_P(x, a, s),
# p = G(yα, β, 1) - G((y + 1)α, β, 1), β = α E g⁻¹(η), α = exp(θ); for
# gammacountmean, with β = αλ + 1/(2T) (fused) and the arguments scaled by
# s = clamp(α(y + ½)/β, 0.1, 10), p = G(yα, T/s, 1/(βs)) - G((y + 1)α, T/s,
# 1/(βs)), the first term 1 at y = 0. p is clamped to [2⁻²³, 1 - 2⁻²³] and
# log p = log1p(p - 1).
inla_gamma_P(x::Float64, a::Float64, scale::Float64) =
    x <= 0.0 ? 0.0 : iszero(a) ? 1.0 : gsl_cdf_gamma_P(x, a, scale)    # GSL's 1 - Q(0, x) = 1

function loglik(ℓ::Likelihood{GammaCountFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, α = Float64(y), amath_exp(θ[1])
    λ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    if ℓ.family.mean
        T = Float64(aux.T)
        β = fma(α, λ, 1.0 / (2.0 * T))
        s = c_truncate(α * (y + 0.5) / β, 0.1, 1.0 / 0.1)
        t, scale = T / s, 1.0 / (β * s)
        p = (iszero(y) ? 1.0 : inla_gamma_P(t, y * α, scale)) - inla_gamma_P(t, (y + 1.0) * α, scale)
    else
        β = α * λ
        p = inla_gamma_P(β, y * α, 1.0) - inla_gamma_P(β, (y + 1.0) * α, 1.0)
    end
    ε = Float64(eps(Float32))
    return amath_log1p(c_truncate(p, ε, 1.0 - ε) - 1.0)
end

"""
    PCGammaCount(λ)

R-INLA's penalised-complexity prior `pc.gammacount` for the shape
`α = exp(θ)` of a [`GammaCount`](@ref) likelihood, with base model `α = 1`
(the Poisson): the distance `d(α) = √(2(ψ(α)(α - 1) - log Γ(α)))`, with
half the mass on each side of `α = 1`,

    log π(θ) = log(λ/2) - λ d(α) + log |d′(α)| + θ,    d′(α) = ψ′(α)(α - 1)/d(α).

Near `α = 1` the distance is evaluated by its power series in `α - 1`, and
at `α = 1` the density is the limit `|d′(1)| = √(π²/6)`; R-INLA evaluates the
closed form, moving `θ = 0` to `θ = 2⁻²³`, which [`INLACompat`](@ref)
reproduces.
"""
struct PCGammaCount <: HyperPrior
    λ::Float64
end

# ψ(α)(α - 1) - log Γ(α) = Σₖ₌₂ (-1)ᵏ ζ(k) (k - 1)/k hᵏ for h = α - 1, |h| < 1.
function gammacount_divergence(α)
    h = α - 1
    abs(primal(h)) >= 0.25 && return digamma(α) * h - loggamma(α)
    s = zero(h)
    hk = -h
    for k in 2:60
        hk *= -h
        s += zeta(k) * (k - 1) / k * hk
    end
    return s
end

function logdensity(p::PCGammaCount, θ)
    α = exp(θ)
    h = α - 1
    if iszero(h)
        return log(p.λ / 2) + log(π / sqrt(6)) + θ
    end
    d = sqrt(2 * gammacount_divergence(α))
    return log(p.λ / 2) - p.λ * d + log(abs(trigamma(α) * h / d)) + θ
end

function logdensity(p::PCGammaCount, θ::Float64, ::INLACompat)
    # R-INLA's arithmetic (priorfunc_pc_gammacount): the C library's log Γ
    # (its build's gsl_sf_lngamma), GSL's ψ and ψ′.
    α = amath_exp(iszero(θ) ? Float64(eps(Float32)) : θ)
    h = α - 1.0
    d = sqrt(fma(gsl_sf_psi(α), h, -libm_lgamma(α))) * sqrt(2.0)
    t = amath_log(abs(gsl_sf_psi_1(α) * h / d))
    return ((fma(-d, p.λ, amath_log(p.λ)) + t) - log(2.0)) + amath_log(α)
end

# The second, "simple" linear predictor of some families: an offset z_offset
# plus β₁z₁ + ⋯ + β_K z_K, with K = the option `covariates`, the covariates
# and offset auxiliary data and β the family's first K hyperparameters.
simple_covariates(K::Integer) = ntuple(k -> Symbol("z$k"), K)
simple_aux_defaults(K::Integer) = NamedTuple{(simple_covariates(K)..., :z_offset)}(ntuple(_ -> 0.0, K + 1))
simple_predictor(θ, aux, K::Integer) = aux.z_offset + sum(θ[k] * getfield(aux, Symbol("z$k")) for k in 1:K; init = zero(eltype(θ)))
function check_covariates(F::Type, K::Integer)
    0 <= K <= 10 || throw(ArgumentError("$F allows 0 to 10 covariates, got $K"))
    return Int(K)
end
simple_hyperparameters(label, K) =
    NamedTuple{ntuple(k -> Symbol("beta$k"), K)}(ntuple(k -> Hyperparameter("beta$k for $label observations",
                                                                             IdentityTransform(), GaussianPrior(0.0, 100.0),
                                                                             0.0), K))

"""
    ThinnedPoisson

R-INLA's `tpoisson` family: a Poisson count with mean `p E g⁻¹(η)` (log
link), where `p = 1` for observations with `event = 1` and otherwise the
thinning probability `p = logistic(z_offset + β₁z₁ + ⋯ + β_K z_K)`. The
covariates `z₁, …, z_K`, the offset `z_offset`, `event` and `E` are
auxiliary data, `K` the option `covariates`, and the coefficients `beta1`,
…, `betaK` are hyperparameters (prior `N(0, precision 100)`, initial 0).

    family = Likelihood(ThinnedPoisson; covariates = 2)
    inla(@inlaformula(y ~ 1 + x), df; family, E = :E, aux = (event = :event, z_offset = :off, z1 = :one, z2 = :z))

As in R-INLA (`inla.mdata(y, E, event, offset, z₁, …, z_K)`), they can also
be given in an [`MData`](@ref) response, which sets `covariates`:

    df.Y = mdata(df.y, df.E, df.event, df.off, 1, df.z)
    inla(@inlaformula(Y ~ 1 + x), df; family = ThinnedPoisson)
"""
abstract type ThinnedPoisson <: DiscreteUnivariateDistribution end

struct ThinnedPoissonFamily <: BuiltinFamily
    covariates::Int
end

builtin_family(F::Type{ThinnedPoisson}; covariates::Integer = 0, kwargs...) =
    (ThinnedPoissonFamily(check_covariates(F, covariates)), kwargs)
family_name(::ThinnedPoissonFamily) = "tpoisson"
aux_defaults(f::ThinnedPoissonFamily) = merge((E = 1.0, event = 1.0), simple_aux_defaults(f.covariates))
default_link(::ThinnedPoissonFamily) = LogLink()
default_hyperparameters(f::ThinnedPoissonFamily) = simple_hyperparameters("tpoisson", f.covariates)

# The simple predictor from the internal θ vector (the coefficients' own scale).
function distribution(ℓ::Likelihood{ThinnedPoissonFamily}, η, θ, aux)
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    aux.event == 1 && return Poisson(μ)
    return Poisson(logistic(simple_predictor(θ, aux, ℓ.family.covariates)) * μ)
end

"""
    RandomlyCensoredPoisson(λ, p)

A Poisson count `Y` with mean `λ` that is observed with probability `p` and
otherwise censored at the observed value, known only to be at least `y`:
`P = p P(Y = y) + (1 - p) P(Y ≥ y)`. This is a likelihood for coarsened
data rather than a normalised distribution.

As a family it is R-INLA's `rcpoisson`, with `λ = E g⁻¹(η)` (log link) and
`p = 1` for `event = 1` (observed), `p = 0` for `event = 0` (censored) and
otherwise `p = logistic(z_offset + β₁z₁ + ⋯ + β_K z_K)`, with data
(auxiliary, or in an [`MData`](@ref) response) and hyperparameters as for
[`ThinnedPoisson`](@ref). R-INLA takes `p` as 0 or 1
when `log p` or `log(1 - p)` is below -7, as [`INLACompat`](@ref)
reproduces.

R-INLA computes no PIT values for it (reporting 0). Here, under both
numerics, the PIT of an observed count is `P(Y ≤ y)`, that of a censored one
the midpoint `1 - P(Y ≥ y)/2` of its range of PIT values (as for
[`CensoredPoisson`](@ref)), and for `0 < p < 1` their average weighted by the
probabilities `p P(Y = y)` and `(1 - p) P(Y ≥ y)` of the two cases.
"""
struct RandomlyCensoredPoisson{T <: Real, P <: Real} <: DiscreteUnivariateDistribution
    λ::T
    p::P
end

Distributions.params(d::RandomlyCensoredPoisson) = (d.λ, d.p)
Base.minimum(::RandomlyCensoredPoisson) = 0
Base.maximum(::RandomlyCensoredPoisson) = Inf
Distributions.insupport(::RandomlyCensoredPoisson, y::Real) = isinteger(y) && y >= 0

# log P(Y ≥ y) = log P(y, λ), the regularised lower incomplete gamma function.
poisson_log_survival(λ, y) = y == 0 ? zero(float(λ)) : first(log_incomplete_gamma(y, λ))

function Distributions.logpdf(d::RandomlyCensoredPoisson, y::Real)
    insupport(d, y) || return oftype(float(d.λ), -Inf)
    d.p == 1 && return logpdf(Poisson(d.λ), y)
    d.p == 0 && return poisson_log_survival(d.λ, y)
    return logaddexp(log(d.p) + logpdf(Poisson(d.λ), y), log1p(-d.p) + poisson_log_survival(d.λ, y))
end

struct RandomlyCensoredPoissonFamily <: BuiltinFamily
    covariates::Int
end

builtin_family(F::Type{RandomlyCensoredPoisson}; covariates::Integer = 0, kwargs...) =
    (RandomlyCensoredPoissonFamily(check_covariates(F, covariates)), kwargs)
family_name(::RandomlyCensoredPoissonFamily) = "rcpoisson"
aux_defaults(f::RandomlyCensoredPoissonFamily) = merge((E = 1.0, event = 1.0), simple_aux_defaults(f.covariates))
default_link(::RandomlyCensoredPoissonFamily) = LogLink()
default_hyperparameters(f::RandomlyCensoredPoissonFamily) = simple_hyperparameters("rcpoisson", f.covariates)

function censoring_probability(ℓ::Likelihood{RandomlyCensoredPoissonFamily}, θ, aux)
    aux.event == 1 && return one(eltype(θ))
    aux.event == 0 && return zero(eltype(θ))
    return logistic(simple_predictor(θ, aux, ℓ.family.covariates))
end

distribution(ℓ::Likelihood{RandomlyCensoredPoissonFamily}, η, θ, aux) =
    RandomlyCensoredPoisson(aux.E * inverse_link(ℓ, η, θ, aux), censoring_probability(ℓ, θ, aux))

function likelihood_cdf(ℓ::Likelihood{RandomlyCensoredPoissonFamily}, y::Real, η, θ, aux, ::Numerics)
    d = distribution(ℓ, η, θ, aux)
    observed = cdf(Poisson(d.λ), y)
    survival = exp(poisson_log_survival(d.λ, y))                    # P(Y ≥ y)
    censored = 1 - survival / 2
    d.p == 1 && return observed
    d.p == 0 && return censored
    a, b = d.p * pdf(Poisson(d.λ), y), (1 - d.p) * survival
    return (a * observed + b * censored) / (a + b)
end

# R-INLA's arithmetic (loglikelihood_rcpoisson): y log λ - λ - log y!,
# λ = E g⁻¹(η), for event 1; log P(Y ≥ y) (GSL's upper tail) for event 0;
# otherwise their mixture (GMRFLib_logsum) with p = 1/(1 + exp(-s)) for the
# simple predictor s = z_offset + Σβₖzₖ (fused), as 0 or 1 where log p or
# log(1 - p) is below -7. The event is rounded as C rounds; at y = 0 its
# build fuses E g⁻¹(η) into the sum.
function loglik(ℓ::Likelihood{RandomlyCensoredPoissonFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, E = Float64(y), Float64(aux.E)
    normc = inla_lnfact(y)
    g = rinla_inverse_link(ℓ, η, θ, aux)
    λ = E * g
    observed() = fma(y, amath_log(λ), -normc) - λ
    log_survival() = amath_log(gsl_cdf_poisson_Q(unsafe_trunc(Int, y - 1.0), λ))
    event = round(Int, Float64(aux.event), RoundNearestTiesAway)
    event == 1 && return observed()
    event == 0 && return iszero(y) ? 0.0 : log_survival()
    s = Float64(aux.z_offset)
    for k in 1:ℓ.family.covariates
        s = fma(θ[k], Float64(getfield(aux, Symbol("z$k"))), s)
    end
    logp = -amath_log1p(amath_exp(-s))
    log1mp = -s + logp
    logp < -7.0 && return iszero(y) ? 0.0 : log_survival()
    log1mp < -7.0 && return iszero(y) ? -fma(E, g, normc) : observed()
    iszero(y) && return inla_logsum(fma(-E, g, logp - normc), log1mp)
    return inla_logsum(fma(y, amath_log(λ), logp - normc) - λ, log1mp + log_survival())
end
