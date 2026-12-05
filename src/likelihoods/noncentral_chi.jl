# The noncentral chi distribution of magnitude data (R-INLA's `fmri` and
# `fmrisurv`). Docs: docs/src/guide/family_parity.md.

"""
    NoncentralChi(ν, λ, σ)

The distribution of `|X|` for a `ν`-variate normal `X` with independent
components of standard deviation `σ` and a mean of norm `λ`: `y/σ` is
noncentral χ with `ν` degrees of freedom and noncentrality `λ/σ`, so that
`(y/σ)²` is noncentral χ² with noncentrality `(λ/σ)²`. With `ν = 2` it is
the Rician distribution of magnitude MR images.

As a family it is R-INLA's `fmri`: the true signal is `λ = exp(η)` (log
link), `σ = 1/√τ` with the precision `τ = scale·exp(θ₁)` (log-gamma(10, 10)
prior, initial value 0; auxiliary data `scale`, default 1), and the degrees
of freedom `ν = θ₂` (initial value 4) must stay fixed, as in R-INLA: set
them with `Likelihood(NoncentralChi; dof = (initial = 2,))`. With
[`SurvivalTime`](@ref) responses it is R-INLA's `fmrisurv`.

The density is computed from the scaled Bessel function (L. Starke's form,
which R-INLA uses), and the distribution function from the Poisson mixture
of central χ² distributions. Under [`INLACompat`](@ref) they are R-INLA's:
for `√(τ²y²λ²) ≥ 8·10⁴` its log density is Fraser's approximation, and its
distribution function Rmath's `pnchisq`.
"""
struct NoncentralChi{T <: Real} <: ContinuousUnivariateDistribution
    ν::Float64
    λ::T
    σ::T
end
NoncentralChi(ν::Real, λ::Real, σ::Real) = NoncentralChi(Float64(ν), promote(λ, σ)...)

Distributions.params(d::NoncentralChi) = (d.ν, d.λ, d.σ)
Base.minimum(d::NoncentralChi) = zero(d.σ)
Base.maximum(d::NoncentralChi) = oftype(float(d.σ), Inf)
Distributions.insupport(::NoncentralChi, y::Real) = y > 0

"""
    noncentral_chisq_logpdf(ν, ncp, x)

`log` of the noncentral χ² density with `ν` degrees of freedom and
noncentrality `ncp` at `x > 0`, as `½e^{-(x+ncp)/2}(x/ncp)^{ν/4-1/2} I_{ν/2-1}(√(x ncp))`
with the exponentially scaled Bessel function (L. Starke's form in
R-INLA's `inla_dnchisq`).
"""
function noncentral_chisq_logpdf(ν, ncp, x)
    iszero(primal(ncp)) && return (ν / 2 - 1) * log(x) - x / 2 - ν / 2 * log(2.0) - loggamma(ν / 2)
    c = sqrt(x * ncp)
    return -log(2.0) - (x + ncp) / 2 + (ν / 4 - 0.5) * log(x / ncp) + c + log(besselix(ν / 2 - 1, c))
end

"""
    noncentral_chisq_log_probabilities(ν, ncp, x)

`(log F, log(1 - F))` of the noncentral χ² distribution with `ν` degrees
of freedom and noncentrality `ncp` at `x`, as the Poisson(`ncp/2`) mixture of
central χ² distributions with `ν + 2j` degrees of freedom, summed in log
space from the largest Poisson weight outwards. It takes any number type
(through [`log_incomplete_gamma`](@ref)).
"""
function noncentral_chisq_log_probabilities(ν, ncp, x)
    T = promote_type(typeof(ν), typeof(ncp), typeof(x))
    primal(x) <= 0 && return (T(-Inf), zero(T))
    μ = ncp / 2
    iszero(primal(μ)) && return T.(log_incomplete_gamma(ν / 2, x / 2))
    # Each term is at most its Poisson weight, and the weights fall away from
    # j0, so a direction is done once its weight is e⁻⁴⁰ below the largest
    # terms of both sums.
    j0 = floor(Int, primal(μ))
    terms_P, terms_Q = T[], T[]
    largest_P = largest_Q = -Inf
    for (start, step) in ((j0, -1), (j0 + 1, 1))
        j = start
        while j >= 0
            lw = j * log(μ) - μ - logfactorial(j)
            primal(lw) < min(largest_P, largest_Q) - 40 && break
            lP, lQ = log_incomplete_gamma(ν / 2 + j, x / 2)
            push!(terms_P, lw + lP)
            push!(terms_Q, lw + lQ)
            largest_P, largest_Q = max(largest_P, primal(lw + lP)), max(largest_Q, primal(lw + lQ))
            j += step
        end
    end
    return (logsumexp(terms_P), logsumexp(terms_Q))
end

function Distributions.logpdf(d::NoncentralChi, y::Real)
    y > 0 || return oftype(float(d.σ * y), -Inf)
    τ = 1 / d.σ^2
    return log(2 * τ * y) + noncentral_chisq_logpdf(d.ν, τ * d.λ^2, τ * y^2)
end
Distributions.pdf(d::NoncentralChi, y::Real) = exp(logpdf(d, y))

function noncentral_chi_log_probabilities(d::NoncentralChi, y)
    τ = 1 / d.σ^2
    return noncentral_chisq_log_probabilities(d.ν, τ * d.λ^2, τ * y^2)
end
Distributions.logcdf(d::NoncentralChi, y::Real) = first(noncentral_chi_log_probabilities(d, y))
Distributions.logccdf(d::NoncentralChi, y::Real) = last(noncentral_chi_log_probabilities(d, y))
Distributions.cdf(d::NoncentralChi, y::Real) = exp(logcdf(d, y))
Distributions.ccdf(d::NoncentralChi, y::Real) = exp(logccdf(d, y))
Base.rand(rng::AbstractRNG, d::NoncentralChi) =
    d.σ * sqrt(rand(rng, NoncentralChisq(d.ν, Float64((d.λ / d.σ)^2))))

struct NoncentralChiFamily <: BuiltinFamily
    survival::Bool
end

builtin_family(::Type{NoncentralChi}; survival::Bool = false, kwargs...) = (NoncentralChiFamily(survival), kwargs)
family_name(f::NoncentralChiFamily) = f.survival ? "fmrisurv" : "fmri"
default_link(::NoncentralChiFamily) = LogLink()
aux_defaults(::NoncentralChiFamily) = (scale = 1.0,)

function default_hyperparameters(f::NoncentralChiFamily)
    label = family_name(f)
    return (precision = Hyperparameter("Log precision for $label", LogTransform(), LogGamma(10.0, 10.0), 0.0;
                                       user_name = "Precision for $label"),
            dof = Hyperparameter("dof for $label", IdentityTransform(), GaussianPrior(0.0, 1.0), 4.0; fixed = true))
end

# The degrees of freedom must be fixed, which the family's methods do not see.
function distribution(ℓ::Likelihood{NoncentralChiFamily}, η, θ, aux)
    ℓ.hyperparameters[2].fixed ||
        throw(ArgumentError("the degrees of freedom of NoncentralChi must be fixed, as in R-INLA"))
    τ = aux.scale * exp(θ[1])
    return NoncentralChi(primal(θ[2]), inverse_link(ℓ, η, θ, aux), 1 / sqrt(τ))
end

"""
    INLANoncentralChi(ν, λ, τ)

[`NoncentralChi`](@ref) as R-INLA evaluates it, from the precision
`τ = 1/σ²` (`loglikelihood_fmri`): the log density
`log(2τy) + inla_dnchisq(τy², ν, τλ²)`, Rmath's `pnchisq` for the
distribution function, and its log upper tail for fmrisurv's censored and
truncated observations ([`compat_logccdf`](@ref)).
"""
struct INLANoncentralChi <: ContinuousUnivariateDistribution
    ν::Float64
    λ::Float64
    τ::Float64
end

Base.minimum(::INLANoncentralChi) = 0.0
Base.maximum(::INLANoncentralChi) = Inf
Distributions.insupport(::INLANoncentralChi, y::Real) = y > 0

"""
    inla_dnchisq(x, ν, ncp)

R-INLA's log density of the noncentral χ² (`inla_dnchisq`, by L. Starke):
Rmath's `dnchisq` for `ncp = 0`, the Bessel form of
[`noncentral_chisq_logpdf`](@ref) with Rmath's scaled `bessel_i`
([`rmath_bessel_i_scaled`](@ref)) while `√(x ncp) < 8·10⁴` (its range), and
Fraser's approximation beyond.
"""
function inla_dnchisq(x, ν, ncp)
    iszero(ncp) && return logpdf(NoncentralChisq(ν, 0.0), x)
    c = sqrt(x * ncp)
    # In R-INLA's arithmetic: libamath's log and log1p, its build's fused
    # products.
    c < 8.0e4 && return (fma(fma(ν, 0.25, -0.5), amath_log(x / ncp), fma(x + ncp, -0.5, -0.6931471805599453)) + c) +
                        amath_log(rmath_bessel_i_scaled(c, fma(ν, 0.5, -1.0)))
    c1, c2 = amath_log(x / ncp), sqrt(x) - sqrt(ncp)
    r = c2 - (((ν - 1.0) * 0.25) * c1) / c2
    head = fma(amath_log(25.132741228718345 * x), -0.5, -((r * r) * 0.5))      # 8π x
    return amath_log1p(-(((ν - 1.0) / (c2 + c2)) * (1.0 / sqrt(x) - (c1 * 0.5) / c2))) + head
end

function Distributions.logpdf(d::INLANoncentralChi, y::Real)
    y > 0 || return -Inf
    return amath_log((d.τ + d.τ) * y) + inla_dnchisq((y * y) * d.τ, d.ν, (d.λ * d.λ) * d.τ)
end
Distributions.cdf(d::INLANoncentralChi, y::Real) = y <= 0 ? 0.0 : rmath_pnchisq(d.τ * y^2, d.ν, d.τ * d.λ^2)
compat_logccdf(d::INLANoncentralChi, y::Real) = rmath_pnchisq(d.τ * Float64(y)^2, d.ν, d.τ * d.λ^2; lower = false, log = true)

function distribution(ℓ::Likelihood{NoncentralChiFamily}, η, θ, aux, ::INLACompat)
    η isa Float64 || return distribution(ℓ, η, θ, aux)
    return INLANoncentralChi(θ[2], rinla_inverse_link(ℓ, η, θ, aux), amath_exp(Float64(θ[1])) * aux.scale)
end

loglik(ℓ::Likelihood{NoncentralChiFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)
