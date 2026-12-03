# Binomial-type families beyond R-INLA's binomial: its variant 1, and the
# `xbinomial`, `cbinomial`, `nbinomial2` and `zeroninflatedbinomial3`
# families. Docs: docs/src/guide/family_parity.md.

# log C(n, k) for integers 0 ≤ k ≤ n.
log_binomial_coefficient(n::Integer, k::Integer) = -log1p(n) - logbeta(n - k + 1, k + 1)

# y·log(p), zero when y = 0 whatever p.
ylogp(y, logp) = iszero(y) ? zero(logp) : y * logp

# Binomial variant 1 (R-INLA's `control.family = list(variant = 1)`): the
# number of trials n (Ntrials) it takes to get y successes, the last trial a
# success, C(n - 1, y - 1) pʸ (1 - p)ⁿ⁻ʸ = (y/n) × the binomial probability.
function loglik(ℓ::Likelihood{BinomialFamily}, y::Real, η, θ, aux)
    ll = logpdf(distribution(ℓ, η, θ, aux), y)
    return ℓ.family.variant == 1 ? ll + log(y / aux.Ntrials) : ll
end

# R-INLA's binomial with its logit link (loglikelihood_binomial, as compiled),
# for INLACompat: log C(n, y) from its table of log-factorials
# (my_gsl_sf_lnchoose_e; log C(n - 1, y - 1) for variant 1), and
# log1p(e^{±η}) by libamath, fused into it. A call with fewer than four
# points (VEC_LIM) takes log(1 - p) and log p as log1p(e^η) and log1p(1/e^η),
# the y term first; a call with more (loglik_batch: the 5-point stencil,
# quadrature nodes and density grids) takes log1p(e^{-η}) for the second, the
# n - y term first.
inla_binomial_normc(f::BinomialFamily, n, y) = f.variant == 0 ? inla_lnchoose(n, y) : inla_lnchoose(n - 1.0, y - 1.0)

function loglik(ℓ::Likelihood{BinomialFamily, LogitLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    (iszero(n) && iszero(y)) && return 0.0
    normc, ny = inla_binomial_normc(ℓ.family, n, y), n - y
    iszero(y) && return fma(-ny, amath_log1p(amath_exp(η)), normc)
    iszero(ny) && return fma(-y, amath_log1p(amath_exp(-η)), normc)
    e = amath_exp(η)
    return fma(-ny, amath_log1p(e), fma(-y, amath_log1p(1.0 / e), normc))
end

function loglik_batch(ℓ::Likelihood{BinomialFamily, LogitLink}, y::Real, offset::Real, xs, θ, aux,
                     numerics::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    (length(xs) >= 4 && !iszero(y) && n != y) || return [loglik(ℓ, y, offset + x, θ, aux, numerics) for x in xs]
    normc, ny = inla_binomial_normc(ℓ.family, n, y), n - y
    return [(η = x + offset; fma(-y, amath_log1p(amath_exp(-η)), fma(-ny, amath_log1p(amath_exp(η)), normc))) for x in xs]
end

# R-INLA's binomial with its probit link (loglikelihood_binomial, as
# compiled), for INLACompat: log Φ(η) and log Φ(-η) by GMRFLib_log_cdfnorm,
# fused into log C(n, y), the y term first.
function loglik(ℓ::Likelihood{BinomialFamily, ProbitLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    (iszero(n) && iszero(y)) && return 0.0
    normc, ny = inla_binomial_normc(ℓ.family, n, y), n - y
    iszero(y) && return fma(ny, gmrflib_log_cdfnorm(-η), normc)
    iszero(ny) && return fma(y, gmrflib_log_cdfnorm(η), normc)
    return fma(ny, gmrflib_log_cdfnorm(-η), fma(y, gmrflib_log_cdfnorm(η), normc))
end

# R-INLA's binomial with its cloglog and ccloglog links (loglikelihood_binomial),
# for INLACompat: log p and log(1 - p) by link_log_invcloglog2 (log1p(-exp(v))
# and v, v = -exp(η)) and link_log_invccloglog2 (v and log1p(-exp(v)),
# v = -exp(-η)), fused into log C(n, y), the y term first. R-INLA's loglog,
# the same link as its ccloglog (LogLogLink(; rinla_name = :loglog)), and its
# cauchit take its other links' arithmetic (inla_binomial_loglik), which
# differs in the last bits.
inla_binomial_log_probabilities(::CloglogLink, η) = (v = -amath_exp(η); (amath_log1p(-amath_exp(v)), v))
inla_binomial_log_probabilities(::LogLogLink, η) = (v = -amath_exp(-η); (v, amath_log1p(-amath_exp(v))))
function loglik(ℓ::Likelihood{BinomialFamily, <:Union{CloglogLink, LogLogLink}}, y::Real, η::Float64, θ, aux,
                numerics::INLACompat)
    ℓ.link isa LogLogLink && ℓ.link.rinla_name === :loglog &&
        return inla_binomial_loglik(ℓ.family, y, aux.Ntrials, rinla_inverse_link(ℓ, η, θ, aux))
    n, y = Float64(aux.Ntrials), Float64(y)
    (iszero(n) && iszero(y)) && return 0.0
    normc, ny = inla_binomial_normc(ℓ.family, n, y), n - y
    logp, log1mp = inla_binomial_log_probabilities(ℓ.link, η)
    iszero(y) && return fma(ny, log1mp, normc)
    iszero(ny) && return fma(y, logp, normc)
    return fma(ny, log1mp, fma(y, logp, normc))
end

loglik(ℓ::Likelihood{BinomialFamily, CauchitLink}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_binomial_loglik(ℓ.family, y, aux.Ntrials, rinla_inverse_link(ℓ, η, θ, aux))

# my_gsl_sf_lnchoose_e (inlaprog/src/my.c): log C(n, k) from R-INLA's table of
# log-factorials, (log n! - log m!) - log (n - m)! for m = min(k, n - k); -Inf
# outside 0 ≤ k ≤ n (where R-INLA aborts), as the exact log-likelihood.
function inla_lnchoose(n::Real, k::Real)
    n, k = unsafe_trunc(Int, n), unsafe_trunc(Int, k)
    0 <= k <= n || return -Inf
    (k == n || k == 0) && return 0.0
    2k > n && (k = n - k)
    return (inla_lnfact(n) - inla_lnfact(k)) - inla_lnfact(n - k)
end

# The PIT of variant 1 is P(N ≤ n) for the number of trials N, i.e. of the
# n - y failures before the y-th success. R-INLA uses the binomial CDF of y
# instead (inla-likelihood.c, loglikelihood_binomial), a bug fixed in both
# numerics.
function likelihood_cdf(ℓ::Likelihood{BinomialFamily}, y::Real, η, θ, aux, numerics::Numerics)
    ℓ.family.variant == 1 || return cdf(distribution(ℓ, η, θ, aux, numerics), y)
    return cdf(NegativeBinomial(y, inverse_link(ℓ, η, θ, aux)), aux.Ntrials - y)
end

"""
    XBinomial(n, p)

R-INLA's "expert" binomial (`xbinomial`): the binomial log-likelihood

    log C(⌊n⌋, ⌊y⌋) + y log p + (n - y) log(1 - p)

for real `0 ≤ y ≤ n` and real `n`, the binomial coefficient taken at the
integer parts. For non-integer `y` or `n` it is not a normalised
distribution; its CDF is that of `Binomial(⌊n⌋, p)` at `⌊y⌋`, as in R-INLA.

As a family, `Likelihood(XBinomial)` has `Ntrials` trials and success
probability `q g⁻¹(η)`, with the probability scale `0 < q ≤ 1` as the
auxiliary data `scale` (default 1); the fitted values are still `g⁻¹(η)`.
It takes the binomial's links (logit by default) and `variant = 1`, the
number of trials `n` needed for `y` successes, with coefficient
`C(⌊n⌋ - 1, ⌊y⌋ - 1)` and the CDF of the `n - y` failures. Under
[`INLACompat`](@ref) the probability is capped at `1 - 2⁻²³` as in R-INLA.
"""
struct XBinomial{T <: Real} <: ContinuousUnivariateDistribution
    n::Float64
    p::T
    q::T                                     # 1 - p, kept accurate near p = 1
    function XBinomial(n::Real, p::Real, q::Real)
        p, q = promote(p, q)
        return new{typeof(p)}(Float64(n), p, q)
    end
end
XBinomial(n::Real, p::Real) = XBinomial(n, p, 1 - p)
XBinomial() = XBinomial(1.0, 0.5)

Distributions.params(d::XBinomial) = (d.n, d.p)
Base.minimum(::XBinomial) = 0.0
Base.maximum(d::XBinomial) = d.n
Distributions.insupport(d::XBinomial, y::Real) = 0 <= y <= d.n

function Distributions.logpdf(d::XBinomial, y::Real)
    insupport(d, y) || return oftype(float(d.p), -Inf)
    return log_binomial_coefficient(floor(Int, d.n), floor(Int, y)) + ylogp(y, log(d.p)) + ylogp(d.n - y, log(d.q))
end
Distributions.cdf(d::XBinomial, y::Real) = cdf(Binomial(floor(Int, d.n), d.p), floor(y))
Statistics.mean(d::XBinomial) = d.n * d.p

struct XBinomialFamily <: BuiltinFamily
    variant::Int
end

builtin_family(::Type{XBinomial}; variant::Integer = 0, kwargs...) =
    (XBinomialFamily(checked_variant(XBinomial, variant, 0:1)), kwargs)
family_name(::XBinomialFamily) = "xbinomial"
aux_defaults(::XBinomialFamily) = (Ntrials = 1, scale = 1.0)
default_link(::XBinomialFamily) = LogitLink()

function distribution(ℓ::Likelihood{XBinomialFamily}, η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    s = aux.scale
    return XBinomial(aux.Ntrials, s * p, (1 - s) + s * q)
end

function distribution(ℓ::Likelihood{XBinomialFamily}, η, θ, aux, ::INLACompat)
    p = min(aux.scale * rinla_inverse_link(ℓ, η, θ, aux), 1 - Float64(eps(Float32)))
    return XBinomial(aux.Ntrials, p, 1 - p)
end

# log C(⌊n⌋ - 1, ⌊y⌋ - 1) = log C(⌊n⌋, ⌊y⌋) + log(⌊y⌋/⌊n⌋).
xbinomial_variant_term(ℓ, y, n) = ℓ.family.variant == 1 ? log(floor(y) / floor(n)) : 0.0

loglik(ℓ::Likelihood{XBinomialFamily}, y::Real, η, θ, aux) =
    logpdf(distribution(ℓ, η, θ, aux), y) + xbinomial_variant_term(ℓ, y, aux.Ntrials)

# R-INLA's arithmetic (loglikelihood_xbinomial): log C(n, y) of the integer
# parts from its log-factorials (log C(n - 1, y - 1) for variant 1), log p =
# log1p(p - 1) and log(1 - p) = log1p(-p) by libamath, fused into it.
function loglik(ℓ::Likelihood{XBinomialFamily}, y::Real, η, θ, aux, numerics::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    (iszero(y) && iszero(n)) && return 0.0
    p = distribution(ℓ, η, θ, aux, numerics).p
    normc = ℓ.family.variant == 0 ? inla_lnchoose(n, y) : inla_lnchoose(n - 1.0, y - 1.0)
    return fma(n - y, amath_log1p(-p), fma(y, amath_log1p(p - 1.0), normc))
end

function likelihood_cdf(ℓ::Likelihood{XBinomialFamily}, y::Real, η, θ, aux, numerics::Numerics)
    d = distribution(ℓ, η, θ, aux, numerics)
    ℓ.family.variant == 1 || return cdf(d, y)
    return cdf(NegativeBinomial(y, d.p), floor(d.n - y))
end

"""
    ClusteredBinomial(k, n, p)

The number of positive clusters among `k` clusters of `n` members each, a
cluster being positive when any of its members is, each with probability
`p` independently: `Binomial(k, 1 - (1 - p)ⁿ)`.

As a family it is R-INLA's `cbinomial` ("clustered binomial"), with
`p = g⁻¹(η)` (logit link by default) and the auxiliary data `Ntrials = k`
and `cluster_size = n` (R-INLA's two-column `Ntrials = cbind(k, n)`).
"""
struct ClusteredBinomial{T <: Real} <: DiscreteUnivariateDistribution
    k::Int
    n::Int
    p::T
    q::T                                     # 1 - p
end
ClusteredBinomial(k::Integer, n::Integer, p::Real) = ClusteredBinomial(Int(k), Int(n), promote(p, 1 - p)...)
ClusteredBinomial() = ClusteredBinomial(1, 1, 0.5)

Distributions.params(d::ClusteredBinomial) = (d.k, d.n, d.p)
Base.minimum(::ClusteredBinomial) = 0
Base.maximum(d::ClusteredBinomial) = d.k
Distributions.insupport(d::ClusteredBinomial, y::Real) = isinteger(y) && 0 <= y <= d.k

# log P(a cluster is negative) = n log(1 - p), and log P(positive).
cluster_log_probabilities(d::ClusteredBinomial) = (l = d.n * log(d.q); (log1mexp(l), l))
cluster_probability(d::ClusteredBinomial) = -expm1(d.n * log(d.q))

function Distributions.logpdf(d::ClusteredBinomial, y::Real)
    insupport(d, y) || return oftype(float(d.p), -Inf)
    logp, logq = cluster_log_probabilities(d)
    return log_binomial_coefficient(d.k, Int(y)) + ylogp(y, logp) + ylogp(d.k - y, logq)
end
Distributions.cdf(d::ClusteredBinomial, y::Real) = cdf(Binomial(d.k, cluster_probability(d)), y)
Statistics.mean(d::ClusteredBinomial) = d.k * cluster_probability(d)
Base.rand(rng::AbstractRNG, d::ClusteredBinomial) = rand(rng, Binomial(d.k, cluster_probability(d)))

struct ClusteredBinomialFamily <: BuiltinFamily end

builtin_family(::Type{ClusteredBinomial}; kwargs...) = (ClusteredBinomialFamily(), kwargs)
family_name(::ClusteredBinomialFamily) = "cbinomial"
aux_defaults(::ClusteredBinomialFamily) = (Ntrials = 1, cluster_size = 1)
default_link(::ClusteredBinomialFamily) = LogitLink()

function distribution(ℓ::Likelihood{ClusteredBinomialFamily}, η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    return ClusteredBinomial(Int(aux.Ntrials), Int(aux.cluster_size), p, q)
end

"""
    NegativeBinomial2

R-INLA's `nbinomial2` family: `y` failures before the `n`-th success, `n`
given as `Ntrials`, with success probability `p = g⁻¹(η)` (logit link by
default; R-INLA allows the binomial's probability links). The distribution
of `y` is Distributions.jl's `NegativeBinomial(n, p)`, with probability
`C(y + n - 1, y) pⁿ (1 - p)ʸ`. (R-INLA's `nbinomial`, with a mean and a
size, is `Likelihood(NegativeBinomial)`.)

    inla(@inlaformula(y ~ 1 + x), df; family = NegativeBinomial2, Ntrials = :n)
"""
abstract type NegativeBinomial2 <: DiscreteUnivariateDistribution end

struct NegativeBinomial2Family <: BuiltinFamily end

builtin_family(::Type{NegativeBinomial2}; kwargs...) = (NegativeBinomial2Family(), kwargs)
family_name(::NegativeBinomial2Family) = "nbinomial2"
aux_defaults(::NegativeBinomial2Family) = (Ntrials = 1,)
default_link(::NegativeBinomial2Family) = LogitLink()
distribution(::NegativeBinomial2Family, p, θ, aux) = NegativeBinomial(aux.Ntrials, p)

function loglik(ℓ::Likelihood{NegativeBinomial2Family}, y::Real, η, θ, aux)
    n = aux.Ntrials
    p, q = link_probabilities(ℓ, η, θ, aux)
    return log_binomial_coefficient(Int(y + n - 1), Int(y)) + n * log(p) + ylogp(y, log(q))
end

"""
    ZeroNInflated(base, p0, pN)

A count distribution `base` on `0, …, N` inflated at both ends:
`p0 δ₀ + pN δ_N + (1 - p0 - pN) base`.

As a family, `ZeroNInflated(Binomial())` is R-INLA's
`zeroninflatedbinomial3`: `base` is the binomial with `N = Ntrials` and
success probability `p = g⁻¹(η)`, and

    p0 = pᵃ / (1 + pᵃ + (1 - p)ᵇ),    pN = (1 - p)ᵇ / (1 + pᵃ + (1 - p)ᵇ),

with `a = exp(θ₁)` and `b = exp(θ₂)` (R-INLA's `alpha0` and `alphaN`,
log-gamma(1, 1) priors, initial values θ = 1). R-INLA computes no PIT values
for type 3 (reporting 0); here they are `P(Y ≤ y)` under both numerics.

`Likelihood(ZeroNInflated(Binomial()); type = 2)` is R-INLA's
`zeroninflatedbinomial2`. Two independent events, of probabilities
`p₁ = pᵅ¹` and `p₂ = (1 - p)ᵅ²`, decide the observation: with both it is
binomial, without the first it is 0 and without the second `N`. R-INLA's
probabilities leave out the case where both fail, so they sum to
`Z = p₁ + p₂ - p₁p₂` rather than one; the port conditions on that case not
occurring:

    p0 = (1 - p₁) p₂ / Z,    pN = p₁ (1 - p₂) / Z,

and the binomial has weight `p₁p₂/Z`. Here `α₁ = exp(θ₁)` and
`α₂ = exp(θ₂)` (R-INLA's `alpha1` and `alpha2`, normal priors with mean -1
and precision 0.2, initial values -1). R-INLA also takes `p` in `p₁` and `p₂`
as `logistic(η)` whatever the link; here it is the link's (the same for the
default logit link). R-INLA computes no PIT values for type 2; here they are
`P(Y ≤ y)`.
"""
struct ZeroNInflated{D <: DiscreteUnivariateDistribution, T <: Real} <: DiscreteUnivariateDistribution
    base::D
    p0::T
    pN::T
end
ZeroNInflated(base::DiscreteUnivariateDistribution) = ZeroNInflated(base, 0.25, 0.25)

Distributions.params(d::ZeroNInflated) = (d.base, d.p0, d.pN)
Base.minimum(d::ZeroNInflated) = min(0, minimum(d.base))
Base.maximum(d::ZeroNInflated) = maximum(d.base)
Distributions.insupport(d::ZeroNInflated, y::Real) = insupport(d.base, y)

function Distributions.logpdf(d::ZeroNInflated, y::Real)
    ll = log1p(-(d.p0 + d.pN)) + logpdf(d.base, y)
    y == 0 && return logaddexp(log(d.p0), ll)
    y == maximum(d.base) && return logaddexp(log(d.pN), ll)
    return ll
end
Distributions.pdf(d::ZeroNInflated, y::Real) = exp(logpdf(d, y))
function Distributions.cdf(d::ZeroNInflated, y::Real)
    y < 0 && return zero(d.p0)
    return d.p0 + (1 - d.p0 - d.pN) * cdf(d.base, y) + (y >= maximum(d.base) ? d.pN : zero(d.pN))
end
Statistics.mean(d::ZeroNInflated) = d.pN * maximum(d.base) + (1 - d.p0 - d.pN) * mean(d.base)

family_type(d::ZeroNInflated) = ZeroNInflated{family_type(d.base)}

struct ZeroNInflatedBinomialFamily <: BuiltinFamily
    type::Int
end

function builtin_family(::Type{ZeroNInflated{Binomial}}; type = 3, kwargs...)
    type in (2, 3) || throw(ArgumentError("ZeroNInflated(Binomial()) has R-INLA's types 2 and 3, not $type"))
    return (ZeroNInflatedBinomialFamily(Int(type)), kwargs)
end
family_name(f::ZeroNInflatedBinomialFamily) = "zeroninflatedbinomial$(f.type)"
aux_defaults(::ZeroNInflatedBinomialFamily) = (Ntrials = 1,)
default_link(::ZeroNInflatedBinomialFamily) = LogitLink()

function default_hyperparameters(f::ZeroNInflatedBinomialFamily)
    f.type == 3 &&
        return (alpha0 = Hyperparameter("intern alpha0 parameter for zero-n-inflated binomial_3", LogTransform(),
                                        LogGamma(1.0, 1.0), 1.0; user_name = "alpha0 parameter for zero-n-inflated binomial_3"),
                alphaN = Hyperparameter("intern alphaN parameter for zero-n-inflated binomial_3", LogTransform(),
                                        LogGamma(1.0, 1.0), 1.0; user_name = "alphaN parameter for zero-n-inflated binomial_3"))
    alpha(k) = Hyperparameter("intern alpha$k parameter for zero-n-inflated binomial_2", LogTransform(),
                              GaussianPrior(-1.0, 0.2), -1.0; user_name = "alpha$k parameter for zero-n-inflated binomial_2")
    return (alpha1 = alpha(1), alpha2 = alpha(2))
end

function distribution(ℓ::Likelihood{ZeroNInflatedBinomialFamily}, η, θ, aux)
    base = distribution(with_family(ℓ, BinomialFamily(0)), η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    if ℓ.family.type == 2
        p1, p2 = p^exp(θ[1]), q^exp(θ[2])
        Z = p1 + p2 - p1 * p2
        return ZeroNInflated(base, (1 - p1) * p2 / Z, p1 * (1 - p2) / Z)
    end
    a, b = p^exp(θ[1]), q^exp(θ[2])
    return ZeroNInflated(base, a / (1 + a + b), b / (1 + a + b))
end

# R-INLA's arithmetic for type 3 (loglikelihood_zero_n_inflated_binomial3):
# a = πᵅ⁰ and b = (1 - π)ᵅᴺ with libamath's pow, p₀ = a/(1 + a + b) and
# pN = b/(1 + a + b), log B = log1p(-(p₀ + pN)) + log C(n, y) + y log1p(π - 1)
# + (n - y) log1p(-π) (fused), and log(p₀ + B) at 0 and log(pN + B) at n
# (GMRFLib_logsum). For type 2 (loglikelihood_zero_n_inflated_binomial2), that
# of R-INLA with the fixes (fixes 005 and 006): p₁ = πᵅ¹ and p₂ = (1 - π)ᵅ²
# with π the link's probability, the binomial term in log1p(p₁ - 1) +
# log1p(p₂ - 1), GMRFLib_logsum at 0 and n, and log(1 - (1 - p₁)(1 - p₂))
# subtracted, which normalises it (R-INLA's own leaves that out, and takes π
# from e^η/(1 + e^η)).
function loglik(ℓ::Likelihood{ZeroNInflatedBinomialFamily}, y::Real, η::Float64, θ, aux, numerics::INLACompat)
    ℓ.family.type == 3 || return inla_znib2_loglik(ℓ, y, η, θ, aux)
    y, n = Float64(y), Float64(aux.Ntrials)
    π = rinla_inverse_link(ℓ, η, θ, aux)
    isinf(π) && return -INLA_REAL_BIG
    a, b = amath_pow(π, amath_exp(Float64(θ[1]))), amath_pow(1.0 - π, amath_exp(Float64(θ[2])))
    d = (1.0 + a) + b
    p0, pN = a / d, b / d
    logB = inla_binomial_term(amath_log1p(-(p0 + pN)) + inla_lnchoose(n, y), y, n, π)
    k = unsafe_trunc(Int, y)
    k == 0 && return inla_logsum(amath_log1p(p0 - 1.0), logB)
    k == unsafe_trunc(Int, n) && return inla_logsum(amath_log1p(pN - 1.0), logB)
    return logB
end

function inla_znib2_loglik(ℓ::Likelihood{ZeroNInflatedBinomialFamily}, y::Real, η::Float64, θ, aux)
    y, n = Float64(y), Float64(aux.Ntrials)
    p = rinla_inverse_link(ℓ, η, θ, aux)
    p1, p2 = amath_pow(p, amath_exp(Float64(θ[1]))), amath_pow(1.0 - p, amath_exp(Float64(θ[2])))
    (isinf(p1) || isinf(p2) || isinf(p)) && return -INLA_REAL_BIG
    c = inla_lnchoose(n, y)
    l1, l2 = amath_log1p(p1 - 1.0), amath_log1p(p2 - 1.0)
    both = inla_binomial_term((l1 + l2) + c, y, n, p)
    k = unsafe_trunc(Int, y)
    v = if k == 0
        iszero(1.0 - p1) ? inla_binomial_term(l2 + c, y, n, p) : inla_logsum(amath_log1p(-p1) + l2, both)
    elseif k == unsafe_trunc(Int, n)
        iszero(1.0 - p2) ? inla_binomial_term(l1 + c, y, n, p) : inla_logsum(amath_log1p(-p2) + l1, both)
    else
        both
    end
    return v - amath_log1p(-((1.0 - p1) * (1.0 - p2)))
end

