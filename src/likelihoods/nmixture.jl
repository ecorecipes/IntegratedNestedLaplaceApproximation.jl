# R-INLA's N-mixture models nmix and nmixnb: repeated binomial counts of a
# site's latent Poisson or negative binomial abundance.
# Docs: docs/src/guide/family_parity.md.

"""
    NMixture(abundance)

R-INLA's N-mixture models, `nmix` (`NMixture(Poisson())`) and `nmixnb`
(`NMixture(NegativeBinomial())`), for repeated counts at a site. The
[`MData`](@ref) response `MData(y, x)` holds the counts `y₁, …, y_r` of the
site's visits (missing ones are ignored) and the covariates `x` of its
abundance. Given the abundance `N`, the counts are independent
`Binomial(N, p)`; `N` is `Poisson(λ)`, or negative binomial with mean `λ`
and overdispersion `φ` (size `1/φ`), so that

    P(y₁, …, y_r) = Σ_{N ≥ max yⱼ} P(N) ∏ⱼ C(N, yⱼ) pʸʲ (1 - p)ᴺ⁻ʸʲ.

The detection probability is `p = g⁻¹(η)` (logit link by default) and the
mean abundance `λ = exp(β₁x₁ + ⋯ + β_K x_K)`, with `K ≤ 15` the number of
covariates (the option `covariates`, which the front end takes from the
responses; an intercept is a constant covariate). The coefficients `beta1`,
…, `betaK` are hyperparameters, `β₁` with prior `N(0, precision 0.5)` and
initial value `log 10` and the others `N(0, precision 1)` and 0, followed for
`nmixnb` by `overdispersion`, `θ = log φ`, with prior [`PCGamma`](@ref)`(7)`
and initial value 0, all named as in R-INLA ("beta[1] for NMix
observations", …). For instance, with the counts of up to `r` visits in the
columns of an `n × r` matrix `counts` (missing where a site had fewer):

    df.Y = mdata(counts, 1, df.z)
    inla(@inlaformula(Y ~ 1 + x), df; family = NMixture(Poisson()))

The sum over `N` runs until the rest is below the double precision of the
sum. R-INLA stops at `N = max yⱼ + clamp(100t, 50, 500)` with
`t = λ(1 - p)ʳ`, or `λ√(1 + λφ)(1 - p)ʳ` for `nmixnb`, as reproduced under
[`INLACompat`](@ref); this loses mass when `λ(1 - p)ʳ` is in the hundreds.
R-INLA computes no PIT values for these families.
"""
struct NMixture{F} <: DiscreteUnivariateDistribution end

function NMixture(abundance::Distribution)
    F = family_type(abundance)
    F in (Poisson, NegativeBinomial) ||
        throw(ArgumentError("NMixture takes a Poisson() or NegativeBinomial() abundance, not $abundance"))
    return NMixture{F}()
end

family_type(::NMixture{F}) where {F} = NMixture{F}

# The family of abundance F (a Distributions.jl type) with its number of covariates.
struct NMixtureFamily{F} <: BuiltinFamily
    covariates::Int
    function NMixtureFamily{F}(covariates::Integer) where {F}
        1 <= covariates <= 15 || throw(ArgumentError("$(NMixture{F}) needs 1 to 15 covariates, got $covariates"))
        return new{F}(covariates)
    end
end

const NMixtureLikelihood{F} = Likelihood{NMixtureFamily{F}}

builtin_family(::Type{NMixture{F}}; covariates::Integer = 1, kwargs...) where {F} = (NMixtureFamily{F}(covariates), kwargs)
family_name(::NMixtureFamily{F}) where {F} = F === Poisson ? "nmix" : "nmixnb"
family_for_data(f::NMixtureFamily{F}, y, names) where {F} =
    (o = covariate_options(NMixture{F}, y); isempty(o) ? f : NMixtureFamily{F}(o.covariates))
default_link(::NMixtureFamily) = LogitLink()
has_family_cdf(::NMixtureFamily) = false

function default_hyperparameters(f::NMixtureFamily{F}) where {F}
    label = F === Poisson ? "NMix" : "NMixNB"
    β = simple_coefficients(k -> "beta[$k] for $label observations", f.covariates;
                            first_mean = 0.0, first_initial = log(10), first_precision = 0.5, precision = 1.0)
    F === Poisson && return β
    φ = Hyperparameter("log_overdispersion for NMixNB observations", LogTransform(), PCGamma(7.0), 0.0;
                       user_name = "overdispersion for NMixNB observations")
    return merge(β, (overdispersion = φ,))
end

"""
    PCGamma(λ)

R-INLA's penalised-complexity prior `pc.gamma` for the log overdispersion
`θ = log a` of a `Gamma(1/a, 1/a)` mixing distribution, with base model
`a = 0` and rate `λ`: the prior [`PCMGamma`](@ref)`(λ)` of the size `1/a`,
on `-θ`.
"""
struct PCGamma <: HyperPrior
    λ::Float64
end

logdensity(p::PCGamma, θ) = logdensity(PCMGamma(p.λ), -θ)
logdensity(p::PCGamma, θ::Float64, ::INLACompat) = inla_pc_gamma(p.λ, θ)

# Abundance size 1/φ of nmixnb, φ the overdispersion.
nmixture_size(ℓ::NMixtureLikelihood, θ) = exp(-θ[ℓ.family.covariates + 1])

# log P(N = n) of the abundance and the ratio P(N + 1)/P(N), with a bound on
# the ratios from N on.
function abundance(ℓ::NMixtureLikelihood{Poisson}, θ, logλ, n)
    λ = exp(logλ)
    ratio(N) = (ρ = λ / (N + 1); (ρ, ρ))
    return n * logλ - λ - logfactorial(n), ratio
end

function abundance(ℓ::NMixtureLikelihood{NegativeBinomial}, θ, logλ, n)
    s = nmixture_size(ℓ, θ)
    λ = exp(logλ)
    log_sλ = log(s + λ)
    c = λ / (s + λ)
    # (N + s)/(N + 1) grows towards 1 when s < 1.
    ratio(N) = (ρ = (N + s) / (N + 1) * c; (ρ, s < 1 ? c : ρ))
    return loggamma(n + s) - loggamma(s) - logfactorial(n) + s * (log(s) - log_sλ) + n * (logλ - log_sλ), ratio
end

log_binomial_coefficient(n, k) = -log1p(n) - logbeta(n - k + 1, k + 1)

"""
    log_ratio_series(ratio, n)

`log Σ_{N ≥ n} t_N/t_n` for positive terms with ratios
`t_{N+1}/t_N = first(ratio(N))`, where `last(ratio(N))` bounds the ratios
from `N` on. The sum stops once the rest is below double precision, which
the bound ensures; the terms are rescaled so that they cannot overflow.
Generic in the number type, so that it carries ForwardDiff dual numbers.
"""
function log_ratio_series(ratio, n::Integer; maxterms::Integer = 10_000_000)
    ρ, _ = ratio(n)
    total = term = one(ρ)
    logscale = zero(ρ)
    for N in n:(n + maxterms)
        ρ, bound = ratio(N)
        term *= ρ
        total += term
        b = primal(bound)
        b < 1 && primal(term) * b / (1 - b) <= eps(Float64) / 4 * primal(total) && break
        if primal(total) > 1e250
            logscale += log(total)
            term /= total
            total = one(total)
        end
    end
    return log(total) + logscale
end

function loglik(ℓ::NMixtureLikelihood, y::MData, η, θ, aux)
    counts = y.y[observed_responses(y)]
    n = Int(maximum(counts))
    logλ = simple_predictor(y, view(θ, 1:ℓ.family.covariates))
    p, q = link_probabilities(ℓ, η, θ, aux)
    logp, logq = log(p), log(q)
    lP, abundance_ratio = abundance(ℓ, θ, logλ, n)
    detections = sum(log_binomial_coefficient(n, c) + c * logp + (n - c) * logq for c in counts)
    qr = exp(length(counts) * logq)
    function ratio(N)
        ρ, bound = abundance_ratio(N)
        f = qr * prod((N + 1) / (N + 1 - c) for c in counts)
        return ρ * f, bound * f
    end
    return lP + detections + log_ratio_series(ratio, n)
end

# R-INLA's loglikelihood_nmix and loglikelihood_nmixnb in its arithmetic: the
# counts sorted (as R sorts them), log λ = Σ βₖxₖ fused, libamath's exp, log
# and log1p, GSL's integer power, R-INLA's log Γ, log-factorials and
# log-binomials (its build's gsl_sf_lnchoose_e), its truncation of the sum and
# the fused multiply-adds of its build.
function loglik(ℓ::NMixtureLikelihood{F}, y::MData, η::Float64, θ, aux, ::INLACompat) where {F}
    counts = sort(y.y[observed_responses(y)])
    n = Int(last(counts))
    logλ = 0.0
    for k in eachindex(y.x)
        logλ = fma(Float64(θ[k]), Float64(covariate_value(y.x[k])), logλ)
    end
    λ = amath_exp(logλ)
    p = clamp(rinla_inverse_link(ℓ, η, θ, aux), 0.0, 1.0)
    log_p, log_q = amath_log1p(p - 1.0), amath_log1p(-p)
    if F === Poisson
        ll = fma(Float64(n), logλ, -λ) - inla_lnfact(n)
    else
        size = 1.0 / amath_exp(Float64(θ[ℓ.family.covariates + 1]))
        q = size / (size + λ)
        lnorm = (inla_lgamma_fast(n + size) - inla_lgamma_fast(size)) - inla_lnfact(n)
        ll = fma(Float64(n), amath_log1p(-q), fma(size, amath_log(q), lnorm))
    end
    for c in counts
        ll += fma(n - c, log_q, fma(c, log_p, inla_lnchoose(n, c)))
    end
    qr = gsl_pow_int(1.0 - p, length(counts))
    t = F === Poisson ? λ * qr : λ * sqrt(1.0 + λ / size) * qr
    nmax = trunc(Int, max(n + 50.0, min(n + t / 0.01, n + 500.0)))
    tnb = F === Poisson ? t : (1.0 - q) * qr
    fac = 1.0
    for k in nmax:-1:(n + 1)
        kd = Float64(k)
        tmp = 1.0
        for c in counts
            tmp *= kd / (kd - c)
        end
        fac = F === Poisson ? 1.0 + fac * t * tmp / kd : 1.0 + fac * (kd + size - 1.0) * tnb * tmp / kd
    end
    return ll + amath_log(fac)
end

function check_response(ℓ::NMixtureLikelihood, y::MData, θ, aux, i)
    length(y.x) == ℓ.family.covariates ||
        throw(DimensionMismatch("observation $i has $(length(y.x)) covariates, the likelihood $(ℓ.family.covariates)"))
    counts = y.y[observed_responses(y)]
    isempty(counts) && throw(ArgumentError("observation $i has no counts"))
    all(c -> isinteger(c) && c >= 0, counts) || throw(DomainError(counts, "observation $i: counts must be integers ≥ 0"))
    return nothing
end
check_response(ℓ::NMixtureLikelihood, y, θ, aux, i) = mdata_required(ℓ, i)
