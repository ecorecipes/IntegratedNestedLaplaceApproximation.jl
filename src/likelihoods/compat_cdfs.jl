# R-INLA's distribution functions for the PIT values of its count, binomial,
# Student-t and beta families, under INLACompat (the m < 0 branches of the
# loglikelihood_* functions, inla-likelihood.c): GSL's distribution functions
# and Rmath's pbeta (see numerical_libraries), with the hyperparameters, the
# inverse link and the mixtures as R-INLA's build computes them (libamath's
# exp and pow, its fused multiply-adds), and the beta's censored
# observations. Under ExactNumerics the families' distributions give them.
# Docs: docs/src/guide/numerics.md.

"""
    rinla_inverse_link(ℓ, η, θ, aux)

The inverse link of the likelihood `ℓ` as R-INLA computes it
(`PREDICTOR_INVERSE_LINK`), for [`INLACompat`](@ref): `exp(η)`,
`1/(1 + exp(-η))`, `1 - exp(-exp(η))`, `exp(-exp(-η))` and `exp(-η)` with
libamath's exponentials for the log, logit, cloglog, loglog and neglog
links, `atan(η)/π + 1/2` with libamath's `atan` for the cauchit link, `1/η`
for the inverse link, `(1 + erf(η/√2))/2` with libamath's `erf`
for the probit link ([`gmrflib_cdfnorm`](@ref)),
R-INLA's own evaluation of its tabulated and parameterised links
([`inla_inverse_link`](@ref)), and the exact inverse otherwise.
"""
rinla_inverse_link(ℓ::Likelihood, η, θ, aux) = rinla_inverse_link(ℓ.link, η, link_theta(ℓ, θ), aux)
# The quantile links' maps depend on the family (parameterised_links.jl).
rinla_inverse_link(ℓ::Likelihood{<:AbstractFamily, <:Union{QuantileLink, PopulationQuantileLink}}, η, θ, aux) =
    inverse_link(ℓ, η, θ, aux)
rinla_inverse_link(link::Link, η, θ, aux) = inverse_link(link, η, θ, aux)
rinla_inverse_link(::LogLink, η, θ, aux) = amath_exp(η)
rinla_inverse_link(::LogitLink, η, θ, aux) = 1.0 / (1.0 + amath_exp(-η))
rinla_inverse_link(::CloglogLink, η, θ, aux) = -amath_expm1(-amath_exp(η))
rinla_inverse_link(::LogLogLink, η, θ, aux) = amath_exp(-amath_exp(-η))
rinla_inverse_link(::CauchitLink, η, θ, aux) = fma(amath_atan(η), 0.3183098861837907, 0.5)     # M_1_PI atan(η) + 1/2
rinla_inverse_link(::NegLogLink, η, θ, aux) = amath_exp(-η)
rinla_inverse_link(::GLM.InverseLink, η, θ, aux) = 1.0 / η
rinla_inverse_link(::ProbitLink, η, θ, aux) = gmrflib_cdfnorm(η)
rinla_inverse_link(::IdentityLink, η, θ, aux) = η
rinla_inverse_link(link::INLA_COMPAT_LINKS, η, θ, aux) = inla_inverse_link(link, η, θ, aux)
rinla_inverse_link(link::Union{LogOffsetLink, LogitOffsetLink}, η, θ, aux) = inla_inverse_link(link, η, θ, aux)

# R-INLA's map_probability_forward, 1/(1 + exp(-x)).
inla_probability_forward(x) = 1.0 / (1.0 + amath_exp(-x))

# The counts and trials of R-INLA's (unsigned int) casts.
count_argument(y) = unsafe_trunc(Int, Float64(y))

# GSL's xⁿ (gsl_sf_pow_int), by repeated squaring.
function gsl_pow_int(x::Float64, n::Int)
    if n < 0
        n = -n
        x = 1.0 / x
    end
    value = 1.0
    while true
        isodd(n) && (value *= x)
        n >>= 1
        x *= x
        n == 0 && return value
    end
end

# Binomial (loglikelihood_binomial): P(Y ≤ y) at p = min(1, g⁻¹(η)), 1 when
# n = y = 0; for variant 1 the number of trials' P(N ≤ n) (R-INLA's binomial
# CDF there is a bug, fixed in both numerics; see binomial_families.jl).
function likelihood_cdf(ℓ::Likelihood{BinomialFamily}, y::Real, η, θ, aux, ::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    p = rinla_inverse_link(ℓ, η, θ, aux)
    ℓ.family.variant == 1 && return gsl_cdf_negative_binomial_P(count_argument(n - y), p, y)
    (iszero(n) && iszero(y)) && return 1.0
    return gsl_cdf_binomial_P(count_argument(y), min(1.0, p), count_argument(n))
end

# xbinomial (loglikelihood_xbinomial): at the integer parts, with R-INLA's
# capped probability (its distribution under INLACompat); variant 1 the
# negative binomial of the n - y failures.
function likelihood_cdf(ℓ::Likelihood{XBinomialFamily}, y::Real, η, θ, aux, numerics::INLACompat)
    n, y = Float64(aux.Ntrials), Float64(y)
    (iszero(y) && iszero(n)) && return 1.0
    p = distribution(ℓ, η, θ, aux, numerics).p
    ℓ.family.variant == 0 && return gsl_cdf_binomial_P(count_argument(y), p, count_argument(n))
    return gsl_cdf_negative_binomial_P(count_argument(n - y), p, y)
end

# cbinomial (loglikelihood_cbinomial): Binomial(k, 1 - (1 - p)ⁿ).
function likelihood_cdf(ℓ::Likelihood{ClusteredBinomialFamily}, y::Real, η, θ, aux, ::INLACompat)
    p = 1.0 - gsl_pow_int(1.0 - rinla_inverse_link(ℓ, η, θ, aux), Int(aux.cluster_size))
    return gsl_cdf_binomial_P(count_argument(y), clamp(p, 0.0, 1.0), count_argument(aux.Ntrials))
end

# nbinomial (loglikelihood_negative_binomial): size (1, E or S)·exp(θ),
# p = size/(size + E g⁻¹(η)), fused.
function likelihood_cdf(ℓ::Likelihood{NegativeBinomialFamily}, y::Real, η, θ, aux, ::INLACompat)
    v = ℓ.family.variant
    size = (v == 0 ? 1.0 : v == 1 ? Float64(aux.E) : Float64(aux.scale)) * amath_exp(θ[1])
    p = size / fma(aux.E, rinla_inverse_link(ℓ, η, θ, aux), size)
    return gsl_cdf_negative_binomial_P(count_argument(y), p, size)
end

# nbinomial2 (loglikelihood_nbinomial2): p = g⁻¹(η) in [0, 1], Ntrials successes.
likelihood_cdf(ℓ::Likelihood{NegativeBinomial2Family}, y::Real, η, θ, aux, ::INLACompat) =
    gsl_cdf_negative_binomial_P(count_argument(y), clamp(rinla_inverse_link(ℓ, η, θ, aux), 0.0, 1.0),
                                Float64(aux.Ntrials))

# t and tstrata (loglikelihood_t, loglikelihood_tstrata): ν = 2 + exp(θ_ν),
# (y - g⁻¹(η))·√(ν/(ν - 2)·τ·w) with τ = exp(θ_τ) the precision (of the
# observation's stratum) and w its scale.
function likelihood_cdf(ℓ::Likelihood{StudentTFamily}, y::Real, η, θ, aux, ::INLACompat)
    log_dof, log_precision = ℓ.family.strata == 0 ? (θ[2], θ[1]) : (θ[1], θ[1 + Int(aux.strata)])
    ν = 2.0 + amath_exp(log_dof)
    factor = sqrt((ν / (ν - 2.0)) * (amath_exp(log_precision) * aux.scale))
    return gsl_cdf_tdist_P((y - rinla_inverse_link(ℓ, η, θ, aux)) * factor, ν)
end

# stochvol_t (loglikelihood_stochvol_t): the folded P(|Y| ≤ |y|).
function likelihood_cdf(ℓ::Likelihood{StochVolTFamily}, y::Real, η, θ, aux, ::INLACompat)
    ν = 2.0 + amath_exp(θ[1])
    sd = sqrt(ν / (ν - 2.0))
    return 1.0 - 2.0 * gsl_cdf_tdist_Q(abs(y) * sd / sqrt(rinla_inverse_link(ℓ, η, θ, aux)), ν)
end

# The zero-inflated families of types 1 and 0 (loglikelihood_zeroinflated_*):
# p + (1 - p) F(y), and p + (1 - p)(F(y) - p₀)/(1 - p₀) for y > 0, with
# p = 1/(1 + exp(-θ)), the counts' distribution function F and their
# probability of 0, p₀ (R-INLA's Poisson limit of the negative binomial when
# μ/size ≤ 10⁻⁴ included).
function likelihood_cdf(ℓ::Likelihood{<:ZeroModifiedFamily}, y::Real, η, θ, aux, numerics::INLACompat)
    base = ℓ.family.base
    base isa Union{PoissonFamily, BinomialFamily, NegativeBinomialFamily} ||
        return cdf(distribution(ℓ, η, θ, aux, numerics), y)
    p = inla_zero_probability(ℓ, θ, aux)
    F, p0 = inla_count_cdf(ℓ, base, η, θ, aux)
    k = count_argument(y)
    ℓ.family isa ZeroInflatedFamily && return fma(1.0 - p, F(k), p)
    k == 0 && return p
    return p + (1.0 - p) * (F(k) - p0) / (1.0 - p0)
end

# The zero probability and the negative binomial's size, from the internal θ
# (the strata versions of type 1 have ten of one or the other).
inla_zero_probability(ℓ, θ, aux) = inla_probability_forward(θ[nfamily_hyperparameters(ℓ)])
inla_zero_probability(ℓ::Likelihood{ZeroInflatedFamily{NegativeBinomialFamily}}, θ, aux) =
    last(inla_zinb_parameters(ℓ, θ, aux))
inla_nbinomial_size(ℓ, θ, aux) = amath_exp(θ[1])
inla_nbinomial_size(ℓ::Likelihood{ZeroInflatedFamily{NegativeBinomialFamily}}, θ, aux) =
    first(inla_zinb_parameters(ℓ, θ, aux))

function inla_zinb_parameters(ℓ::Likelihood{ZeroInflatedFamily{NegativeBinomialFamily}}, θ, aux)
    strata = ℓ.family.strata
    k = strata === :none ? 0 : Int(aux.strata)
    size = amath_exp(strata === :size ? θ[1 + k] : θ[1])
    p = inla_probability_forward(strata === :probability ? θ[1 + k] : strata === :size ? θ[1] : θ[2])
    return size, p
end

# The counts' distribution function k ↦ P(Y ≤ k) and probability of 0 in
# R-INLA's zero-inflated families, from η and the internal θ (the size first
# for the negative binomial): e^{-μ} for the Poisson, F(0) otherwise.
function inla_count_cdf(ℓ, ::PoissonFamily, η, θ, aux)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    return k -> gsl_cdf_poisson_P(k, μ), amath_exp(-μ)
end
function inla_count_cdf(ℓ, ::BinomialFamily, η, θ, aux)
    π, n = rinla_inverse_link(ℓ, η, θ, aux), count_argument(aux.Ntrials)
    return k -> gsl_cdf_binomial_P(k, π, n), gsl_cdf_binomial_P(0, π, n)
end
function inla_count_cdf(ℓ, ::NegativeBinomialFamily, η, θ, aux)
    size = inla_nbinomial_size(ℓ, θ, aux)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    μ / size > 1.0e-4 || return k -> gsl_cdf_poisson_P(k, μ), gsl_cdf_poisson_P(0, μ)
    p = size / (size + μ)
    return k -> gsl_cdf_negative_binomial_P(k, p, size), gsl_cdf_negative_binomial_P(0, p, size)
end

# The zero-inflated families of type 2 (loglikelihood_zeroinflated_*2):
# p + (1 - p) F(y) with p = 1 - (μ/(1 + μ))^α (Poisson, from E e^η whatever
# the link, and negative binomial; μ with E) or 1 - πᵅ (binomial, π the
# link's probability, as R-INLA with fix 005 computes it), α = exp(θ),
# libamath's pow.
function likelihood_cdf(ℓ::Likelihood{<:MeanZeroInflatedFamily{<:Union{PoissonFamily, BinomialFamily, NegativeBinomialFamily}}},
                        y::Real, η, θ, aux, ::INLACompat)
    base = ℓ.family.base
    α = amath_exp(θ[nfamily_hyperparameters(ℓ)])
    k = count_argument(y)
    if base isa BinomialFamily
        π = rinla_inverse_link(ℓ, η, θ, aux)
        pzero = 1.0 - amath_pow(π, α)
        return fma(1.0 - pzero, gsl_cdf_binomial_P(k, π, count_argument(aux.Ntrials)), pzero)
    end
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    pzero = base isa PoissonFamily ? inla_zip2_probability(η, aux.E, α) : 1.0 - amath_pow(μ / (1.0 + μ), α)
    F, _ = inla_count_cdf(ℓ, base, η, θ, aux)
    return fma(1.0 - pzero, F(k), pzero)
end

# nzpoisson: the zero-truncated Poisson's (P(y) - e^{-μ})/(1 - e^{-μ}).
# R-INLA's (loglikelihood_nzpoisson) leaves out the -e^{-μ}, a bug (as for
# 1poisson; test/rinla_bugs.jl), fixed in both numerics.
function likelihood_cdf(ℓ::Likelihood{ZeroTruncatedPoissonFamily}, y::Real, η, θ, aux, ::INLACompat)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    p0 = amath_exp(-μ)
    return (gsl_cdf_poisson_P(count_argument(y), μ) - p0) / (1.0 - p0)
end

# poisson.special1 (loglikelihood_poisson_special1): 0 below 1, and
# p + (1 - p)(P(y) - e^{-μ})/(1 - e^{-μ}) with p = 1/(1 + exp(-θ)).
function likelihood_cdf(ℓ::Likelihood{OneInflatedPoissonFamily}, y::Real, η, θ, aux, ::INLACompat)
    y < 1 && return 0.0
    p = inla_probability_forward(θ[1])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    p0 = amath_exp(-μ)
    return p + (1.0 - p) * (gsl_cdf_poisson_P(count_argument(y), μ) - p0) / (1.0 - p0)
end

# Beta (loglikelihood_beta, with its log-likelihood in compat_logliks.jl):
# φ = exp(θ)·w, a = μφ and b = φ - a; a censored observation's PIT value is
# the midpoint of its probability, from Rmath's pbeta.

function likelihood_cdf(ℓ::Likelihood{BetaFamily}, y::Real, η, θ, aux, ::INLACompat)
    a, b = inla_beta_shapes(ℓ, η, θ, aux)
    c = ℓ.family.censor
    if beta_censored(ℓ, y)
        y <= c && return rmath_pbeta(c, a, b) / 2.0
        return 1.0 - rmath_pbeta(1.0 - c, a, b; lower = false) / 2.0
    end
    return rmath_pbeta(Float64(y), a, b)
end

# bell (loglikelihood_bell): e^{1 - e^λ} Σ_{k ≤ y} λᵏ B_k/k!, R-INLA's sum.
function likelihood_cdf(ℓ::Likelihood{BellFamily}, y::Real, η, θ, aux, ::INLACompat)
    λ = inla_bell_lambda(ℓ, Float64(η), θ, aux)
    t1 = amath_exp(1.0 - amath_exp(λ))
    total = p = 1.0
    for k in 1:count_argument(y)
        p *= λ
        total = fma(p, amath_exp(inla_log_bell(k)), total)
    end
    return total * t1
end

# tpoisson (loglikelihood_tpoisson): GSL's Poisson CDF at the thinned mean.
likelihood_cdf(ℓ::Likelihood{ThinnedPoissonFamily}, y::Real, η, θ, aux, ::INLACompat) =
    gsl_cdf_poisson_P(count_argument(y), inla_thinned_mean(ℓ, η, θ, aux))

# cenpoisson and cenpoisson2: inside the interval, P(Y < low) + ½ P(low ≤ Y ≤ high)
# (GSL's upper tail for high = ∞, where R-INLA takes 1 - P(Y < low)); 1 at μ = 0,
# where R-INLA leaves y > 0 unset (see inla_poisson_cdf).
function likelihood_cdf(ℓ::Likelihood{CensoredPoissonFamily}, y::Real, η, θ, aux, ::INLACompat)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    k = count_argument(y)
    iszero(μ) && return 1.0
    low, high = Int(aux.low), Int(aux.high)
    (low < 0 || k < low || (high >= 0 && k > high)) && return gsl_cdf_poisson_P(k, μ)
    below = low > 0 ? gsl_cdf_poisson_P(low - 1, μ) : 0.0
    return fma(0.5, inla_poisson_interval(μ, low, high), below)
end

# The zero-inflated censored Poisson families: p + (1 - p)F(y) (type 1) and
# p + (1 - p)(F(y) - e^{-μ})/(1 - e^{-μ}) for y > 0 (type 0) outside the
# interval, and inside it their average over the interval's values weighted
# by the Poisson probabilities (GSL's). R-INLA's type 0 leaves out the
# -e^{-μ} (loglikelihood_zeroinflated_cenpoisson0), a bug (as for nzpoisson;
# test/rinla_bugs.jl), fixed in both numerics.
function likelihood_cdf(ℓ::Likelihood{<:ZeroModifiedFamily{CensoredPoissonFamily}}, y::Real, η, θ, aux,
                        numerics::INLACompat)
    aux.high < 0 && return cdf(distribution(ℓ, η, θ, aux, numerics), y)
    p = inla_probability_forward(θ[1])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    k = count_argument(y)
    hurdle = ℓ.family isa HurdleFamily
    hurdle && k == 0 && return p
    p0 = amath_exp(-μ)
    fac = hurdle ? (1.0 - p) / (1.0 - p0) : 1.0 - p
    G(j) = hurdle ? fma(fac, gsl_cdf_poisson_P(j, μ) - p0, p) : fma(fac, gsl_cdf_poisson_P(j, μ), p)
    inla_in_interval(k, aux) || return G(k)
    total = one = 0.0
    for j in Int(aux.low):Int(aux.high)
        prob = gsl_ran_poisson_pdf(j, μ)
        total = fma(prob, G(j), total)
        one += prob
    end
    return total / one
end

# The inflated families with MData responses: p + (1 - p)F(y) with GSL's
# Poisson, binomial and negative binomial F, the inflation probability p
# from the simple predictor (or, swapped, from η) as in compat_logliks.jl.
# R-INLA's 1poisson and 1poissonS divide F(y) by P(Y > 0) without removing
# P(Y = 0), a bug fixed in both numerics (test/rinla_bugs.jl); without
# trials, its 0binomial and 0binomialS leave the value unset, which is 1.
function likelihood_cdf(ℓ::InflatedLikelihood{F, S}, y::MData, η, θ, aux, ::INLACompat) where {F, S}
    k = count_argument(only(y.y))
    F === Binomial && iszero(aux.Ntrials) && return 1.0
    s = inla_simple_predictor(ℓ, y, θ)
    prob = S ? rinla_inverse_link(ℓ, η, θ, aux) : inla_simple_inverse_link(ℓ, s)
    parameter = S ? inla_simple_inverse_link(ℓ, s) : rinla_inverse_link(ℓ, η, θ, aux)
    F === Binomial && return fma(1.0 - prob, gsl_cdf_binomial_P(k, parameter, count_argument(aux.Ntrials)), prob)
    E = Float64(aux.E)
    if F === NegativeBinomial
        size = inla_inflated_size(ℓ, θ, aux)
        return fma(1.0 - prob, gsl_cdf_negative_binomial_P(k, size / fma(E, parameter, size), size), prob)
    end
    mean = E * parameter
    F === Poisson && return fma(1.0 - prob, gsl_cdf_poisson_P(k, mean), prob)
    e = amath_exp(-mean)
    S && return fma(1.0 - prob, (gsl_cdf_poisson_P(k, mean) - e) / (1.0 - e), prob)
    return prob + (1.0 - prob) * (gsl_cdf_poisson_P(k, mean) - e) / (1.0 - e)
end

# binomialmix: GSL's binomial CDF at the mixture's probability (its offset
# as in compat_logliks.jl); 1 without trials, where R-INLA leaves the value
# unset.
function likelihood_cdf_at(ℓ::BinomialMixtureLikelihood, y::MData, offset, x, θ, aux, ::INLACompat)
    n = count_argument(aux.Ntrials)
    n == 0 && return 1.0
    return gsl_cdf_binomial_P(count_argument(only(y.y)), inla_binomial_mixture_probability(ℓ, y, offset, x, θ, aux), n)
end
likelihood_cdf(ℓ::BinomialMixtureLikelihood, y::MData, η, θ, aux, numerics::INLACompat) =
    likelihood_cdf_at(ℓ, y, 0.0, η, θ, aux, numerics)
