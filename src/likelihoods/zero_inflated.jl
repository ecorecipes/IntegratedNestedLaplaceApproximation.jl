# Zero-inflated and hurdle count distributions (R-INLA's zero-inflated
# families of types 1 and 0) and their likelihoods.
# Docs: docs/src/guide/family_parity.md.

"""
    ZeroInflated(base, p = 0.5)

The zero-inflated distribution `p δ₀ + (1 - p) base`: zero with probability
`p`, otherwise a draw from the count distribution `base` (which may also be
zero). As a family, `ZeroInflated(Poisson())`, `ZeroInflated(Binomial())`,
`ZeroInflated(NegativeBinomial())`, `ZeroInflated{BetaBinomial}` (the type,
as Distributions.jl's `BetaBinomial` has no default instance) and
`ZeroInflated(CensoredPoisson())` are R-INLA's `zeroinflatedpoisson1`,
`zeroinflatedbinomial1`, `zeroinflatednbinomial1`,
`zeroinflatedbetabinomial1` and `zeroinflatedcenpoisson1`, with
`p = logistic(θ)` the last family hyperparameter (after the size or the
overdispersion). The censored Poisson takes its interval, which must start
at 1 or above, as the auxiliary data `low` and `high` (R-INLA's
`cenpoisson.I`).

`Likelihood(ZeroInflated(NegativeBinomial()); strata = :probability)` and
`strata = :size` are R-INLA's `zeroinflatednbinomial1strata2` and
`zeroinflatednbinomial1strata3`: each stratum (auxiliary data `strata`, 1 to
10) has its own zero probability, or its own size. As in R-INLA there are
ten of them, `probability1`, …, `probability10` (or `size1`, …, `size10`),
those of strata 3 to 10 fixed unless overridden. Under [`INLACompat`](@ref)
the zero-inflated negative binomials take R-INLA's Poisson limit when
`μ/size < 10⁻⁴`.
"""
struct ZeroInflated{D <: DiscreteUnivariateDistribution, T <: Real} <: DiscreteUnivariateDistribution
    base::D
    p::T
end
ZeroInflated(base::DiscreteUnivariateDistribution) = ZeroInflated(base, 0.5)

"""
    Hurdle(base, p = 0.5)

The hurdle distribution: zero with probability `p`, otherwise a draw from the
count distribution `base` conditioned to be positive. As a family,
`Hurdle(Poisson())`, `Hurdle(Binomial())`, `Hurdle(NegativeBinomial())`,
`Hurdle{BetaBinomial}` and `Hurdle(CensoredPoisson())` are R-INLA's
`zeroinflatedpoisson0`, `zeroinflatedbinomial0`, `zeroinflatednbinomial0`,
`zeroinflatedbetabinomial0` and `zeroinflatedcenpoisson0` (see
[`ZeroInflated`](@ref) for the hyperparameters and data).
"""
struct Hurdle{D <: DiscreteUnivariateDistribution, T <: Real} <: DiscreteUnivariateDistribution
    base::D
    p::T
end
Hurdle(base::DiscreteUnivariateDistribution) = Hurdle(base, 0.5)

const ZeroModified{D} = Union{ZeroInflated{D}, Hurdle{D}}

Distributions.params(d::ZeroModified) = (d.base, d.p)
Base.minimum(d::ZeroModified) = min(0, minimum(d.base))
Base.maximum(d::ZeroModified) = maximum(d.base)
Distributions.insupport(d::ZeroModified, y::Real) = y == 0 || insupport(d.base, y)

function Distributions.logpdf(d::ZeroInflated, y::Real)
    ℓ = log1p(-d.p) + logpdf(d.base, y)
    return y == 0 ? logaddexp(log(d.p), ℓ) : ℓ
end

# log P(base > 0), from P(0) to stay accurate when it is near 1.
log_positive(d::DiscreteUnivariateDistribution) = log1mexp(logpdf(d, 0))

function Distributions.logpdf(d::Hurdle, y::Real)
    y == 0 && return log(d.p) + zero(logpdf(d.base, 0))
    return log1p(-d.p) + logpdf(d.base, y) - log_positive(d.base)
end

Distributions.pdf(d::ZeroModified, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::ZeroInflated, y::Real) = y < 0 ? zero(d.p) : d.p + (1 - d.p) * cdf(d.base, y)
function Distributions.cdf(d::Hurdle, y::Real)
    y < 0 && return zero(d.p)
    p0 = pdf(d.base, 0)
    return d.p + (1 - d.p) * (cdf(d.base, y) - p0) / (1 - p0)
end

Statistics.mean(d::ZeroInflated) = (1 - d.p) * mean(d.base)
Statistics.mean(d::Hurdle) = (1 - d.p) * mean(d.base) / (1 - pdf(d.base, 0))

function Base.rand(rng::AbstractRNG, d::ZeroInflated)
    k = rand(rng, d.base)
    return rand(rng) < d.p ? zero(k) : k
end
function Base.rand(rng::AbstractRNG, d::Hurdle)
    rand(rng) < d.p && return zero(rand(rng, d.base))
    while true
        k = rand(rng, d.base)
        k > 0 && return k
    end
end

family_type(d::ZeroInflated) = ZeroInflated{family_type(d.base)}
family_type(d::Hurdle) = Hurdle{family_type(d.base)}

# The families: the base family's map from (η, θ, aux), and a zero
# probability p = logistic(θ) as the last hyperparameter.
struct ZeroInflatedFamily{B <: BuiltinFamily} <: BuiltinFamily
    base::B
    strata::Symbol              # of the negative binomial: :none, :probability or :size
end
ZeroInflatedFamily(base::BuiltinFamily) = ZeroInflatedFamily(base, :none)

struct HurdleFamily{B <: BuiltinFamily} <: BuiltinFamily
    base::B
end

const ZeroModifiedFamily{B} = Union{ZeroInflatedFamily{B}, HurdleFamily{B}}

# The base count family, R-INLA's with its defaults (and the censored Poisson,
# censored_poisson.jl).
zero_modified_base(F::Type) = first(builtin_family(F))
const ZeroModifiedBase = Union{Poisson, Binomial, NegativeBinomial, BetaBinomial}

builtin_family(::Type{ZeroInflated{F}}; kwargs...) where {F <: ZeroModifiedBase} =
    (ZeroInflatedFamily(zero_modified_base(F)), kwargs)
builtin_family(::Type{Hurdle{F}}; kwargs...) where {F <: ZeroModifiedBase} = (HurdleFamily(zero_modified_base(F)), kwargs)

zero_modified_type(::ZeroInflatedFamily) = 1
zero_modified_type(::HurdleFamily) = 0
family_name(f::ZeroModifiedFamily) = "zeroinflated$(family_name(f.base))$(zero_modified_type(f))"
aux_defaults(f::ZeroModifiedFamily) = aux_defaults(f.base)
default_link(f::ZeroModifiedFamily) = default_link(f.base)

default_hyperparameters(f::ZeroModifiedFamily) = zero_modified_hyperparameters(f)

function zero_modified_hyperparameters(f::ZeroModifiedFamily)
    label = "$(family_name(f.base))_$(zero_modified_type(f))"
    p = Hyperparameter("intern zero-probability parameter for zero-inflated $label", LogitTransform(),
                       GaussianPrior(-1.0, 0.2), -1.0; user_name = "zero-probability parameter for zero-inflated $label")
    if f.base isa NegativeBinomialFamily
        size = Hyperparameter("log size for $label zero-inflated observations", LogTransform(), PCMGamma(7.0), log(10);
                              user_name = "size for $label zero-inflated observations")
        return (size = size, probability = p)
    elseif f.base isa BetaBinomialFamily
        ρ = Hyperparameter("rho_intern for zero-inflated $label", LogitTransform(), GaussianPrior(0.0, 0.4), 0.0;
                           user_name = "rho for zero-inflated $label")
        return (overdispersion = ρ, probability = p)
    end
    return (probability = p,)
end

distribution(ℓ::Likelihood{<:ZeroInflatedFamily}, η, θ, aux) =
    ZeroInflated(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), logistic(θ[nfamily_hyperparameters(ℓ)]))
distribution(ℓ::Likelihood{<:HurdleFamily}, η, θ, aux) =
    Hurdle(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), logistic(θ[nfamily_hyperparameters(ℓ)]))

# Zero-inflated negative binomial with strata (R-INLA's
# zeroinflatednbinomial1strata2 and strata3): the option `strata` gives each
# stratum (auxiliary data `strata`, 1 to 10) its own zero probability
# (`:probability`) or size (`:size`). As in R-INLA there are ten of them,
# those of strata 3 to 10 fixed by default.
function builtin_family(::Type{ZeroInflated{NegativeBinomial}}; strata = :none, kwargs...)
    strata in (:none, :probability, :size) ||
        throw(ArgumentError("strata must be :none, :probability or :size, not $(repr(strata))"))
    return (ZeroInflatedFamily(zero_modified_base(NegativeBinomial), strata), kwargs)
end

function family_name(f::ZeroInflatedFamily{NegativeBinomialFamily})
    f.strata === :none && return "zeroinflatednbinomial1"
    return f.strata === :probability ? "zeroinflatednbinomial1strata2" : "zeroinflatednbinomial1strata3"
end
aux_defaults(f::ZeroInflatedFamily{NegativeBinomialFamily}) =
    f.strata === :none ? aux_defaults(f.base) : (E = 1.0, strata = 1.0)

function default_hyperparameters(f::ZeroInflatedFamily{NegativeBinomialFamily})
    f.strata === :none && return zero_modified_hyperparameters(f)
    probability(k, label) = Hyperparameter("intern zero-probability$k for zero-inflated $label", LogitTransform(),
                                           GaussianPrior(-1.0, 0.2), -1.0; fixed = k isa Integer && k > 2,
                                           user_name = "zero-probability$k for zero-inflated $label")
    size(k, label) = Hyperparameter("log$(k == "" ? " " : "_")size$k for zero-inflated $label", LogTransform(),
                                    PCMGamma(7.0), log(10); fixed = k isa Integer && k > 2,
                                    user_name = "size$k for zero-inflated $label")
    if f.strata === :probability
        label = "nbinomial_1_strata2"
        return (; size = size("", label), (Symbol("probability$k") => probability(k, label) for k in 1:10)...)
    end
    return (; probability = probability("", "nbinomial_1_strata3"),
            (Symbol("size$k") => size(k, "nbinomial_strata3") for k in 1:10)...)
end

function distribution(ℓ::Likelihood{ZeroInflatedFamily{NegativeBinomialFamily}}, η, θ, aux)
    strata = ℓ.family.strata
    strata === :none && return ZeroInflated(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), logistic(θ[2]))
    k = Int(aux.strata)
    1 <= k <= 10 || throw(DomainError(k, "strata must be 1 to 10"))
    n, p = strata === :probability ? (exp(θ[1]), logistic(θ[1 + k])) : (exp(θ[1 + k]), logistic(θ[1]))
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    return ZeroInflated(NegativeBinomial(n, n / (n + μ)), p)
end

# R-INLA's zero-inflated negative binomials of types 0 and 1 (and the strata
# versions) take the Poisson limit of the counts when μ/size < 10⁻⁴, an
# approximation (with a jump in η) reproduced under INLACompat.
const ZeroModifiedNegativeBinomial = ZeroModifiedFamily{NegativeBinomialFamily}

function distribution(ℓ::Likelihood{<:ZeroModifiedNegativeBinomial}, η, θ, aux, ::INLACompat)
    d = distribution(ℓ, η, θ, aux)
    n = d.base.r
    μ = aux.E * inverse_link(ℓ, η, θ, aux)
    μ / n > 1.0e-4 && return d
    return d isa Hurdle ? Hurdle(Poisson(μ), d.p) : ZeroInflated(Poisson(μ), d.p)
end
loglik(ℓ::Likelihood{<:ZeroModifiedNegativeBinomial}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

"""
    MeanZeroInflated(base, α)

The zero-inflated distribution `p δ₀ + (1 - p) base` whose excess-zero
probability falls with the mean of the count: `p = 1 - (μ/(1 + μ))^α` for a
Poisson or negative binomial `base` with mean `μ`, and `p = 1 - π^α` for a
binomial with success probability `π`. As a family,
`MeanZeroInflated(Poisson())`, `MeanZeroInflated(Binomial())` and
`MeanZeroInflated(NegativeBinomial())` are R-INLA's `zeroinflatedpoisson2`,
`zeroinflatedbinomial2` and `zeroinflatednbinomial2`, with `α = exp(θ)`.
`MeanZeroInflated{BetaBinomial}` is R-INLA's `zeroinflatedbetabinomial2`,
`p = 1 - π^α` for a beta-binomial with mean probability `π` and
`Beta(δπ, δ(1 - π))` success probabilities, with `θ₁ = log α` (prior
`N(log 2, 1)`) and `θ₂ = log δ` (prior `N(0, 1)`) in that order (R-INLA's
documentation gives the reverse order; its code and results use this one).

R-INLA computes the binomial and beta-binomial `π` in `p` as `logistic(η)`
whatever the link, a bug; here it is the link's probability (the same for
the default logit link). R-INLA computes no PIT values for
`zeroinflatedbetabinomial2` (reporting 0); here they are `P(Y ≤ y)`.
"""
struct MeanZeroInflated{D <: DiscreteUnivariateDistribution, T <: Real} <: DiscreteUnivariateDistribution
    base::D
    α::T
end
MeanZeroInflated(base::DiscreteUnivariateDistribution) = MeanZeroInflated(base, 1.0)

"""
    excess_zero_probability(d::MeanZeroInflated)

The probability `p` of an excess zero (see [`MeanZeroInflated`](@ref)).
"""
function excess_zero_probability(d::MeanZeroInflated)
    μ = mean(d.base)
    return -expm1(-d.α * log1p(1 / μ))
end
excess_zero_probability(d::MeanZeroInflated{<:BinomialLogit}) = -expm1(-d.α * log1pexp(-d.base.logitp))
excess_zero_probability(d::MeanZeroInflated{<:BetaBinomial}) = -expm1(d.α * log(d.base.α / (d.base.α + d.base.β)))

zero_inflated(d::MeanZeroInflated) = ZeroInflated(d.base, excess_zero_probability(d))

Distributions.params(d::MeanZeroInflated) = (d.base, d.α)
Base.minimum(d::MeanZeroInflated) = min(0, minimum(d.base))
Base.maximum(d::MeanZeroInflated) = maximum(d.base)
Distributions.insupport(d::MeanZeroInflated, y::Real) = y == 0 || insupport(d.base, y)
Distributions.logpdf(d::MeanZeroInflated, y::Real) = logpdf(zero_inflated(d), y)
Distributions.pdf(d::MeanZeroInflated, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::MeanZeroInflated, y::Real) = cdf(zero_inflated(d), y)
Statistics.mean(d::MeanZeroInflated) = mean(zero_inflated(d))
Base.rand(rng::AbstractRNG, d::MeanZeroInflated) = rand(rng, zero_inflated(d))

family_type(d::MeanZeroInflated) = MeanZeroInflated{family_type(d.base)}

struct MeanZeroInflatedFamily{B <: BuiltinFamily} <: BuiltinFamily
    base::B
end

builtin_family(::Type{MeanZeroInflated{F}}; kwargs...) where {F <: Union{Poisson, Binomial, NegativeBinomial, BetaBinomial}} =
    (MeanZeroInflatedFamily(zero_modified_base(F)), kwargs)
family_name(f::MeanZeroInflatedFamily) = "zeroinflated$(family_name(f.base))2"
aux_defaults(f::MeanZeroInflatedFamily) = aux_defaults(f.base)
default_link(f::MeanZeroInflatedFamily) = default_link(f.base)

default_hyperparameters(::MeanZeroInflatedFamily{PoissonFamily}) =
    (alpha = Hyperparameter("intern zero-probability parameter for zero-inflated poisson_2", LogTransform(),
                            GaussianPrior(log(2), 1.0), log(2); user_name = "zero-probability parameter for zero-inflated poisson_2"),)
default_hyperparameters(::MeanZeroInflatedFamily{BinomialFamily}) =
    (alpha = Hyperparameter("intern zero-probability parameter for zero-inflated binomial_2", LogTransform(),
                            GaussianPrior(-1.0, 0.2), -1.0; user_name = "zero-probability parameter for zero-inflated binomial_2"),)
default_hyperparameters(::MeanZeroInflatedFamily{NegativeBinomialFamily}) =
    (size = Hyperparameter("log size for nbinomial zero-inflated observations", LogTransform(), PCMGamma(7.0), log(10);
                           user_name = "size for nbinomial zero-inflated observations"),
     alpha = Hyperparameter("parameter alpha.intern for zero-inflated nbinomial2", LogTransform(), GaussianPrior(2.0, 1.0),
                            log(2); user_name = "parameter alpha for zero-inflated nbinomial2"))

default_hyperparameters(::MeanZeroInflatedFamily{BetaBinomialFamily}) =
    (alpha = Hyperparameter("intern zero-probability parameter for zero-inflated betabinomial_2", LogTransform(),
                            GaussianPrior(log(2), 1.0), log(2);
                            user_name = "zero-probability parameter for zero-inflated betabinomial_2"),
     overdispersion = Hyperparameter("intern overdispersion parameter for zero-inflated betabinomial_2", LogTransform(),
                                     GaussianPrior(0.0, 1.0), 0.0;
                                     user_name = "overdispersion parameter for zero-inflated betabinomial_2"))

distribution(ℓ::Likelihood{<:MeanZeroInflatedFamily}, η, θ, aux) =
    MeanZeroInflated(distribution(with_family(ℓ, ℓ.family.base), η, θ, aux), exp(θ[nfamily_hyperparameters(ℓ)]))

function distribution(ℓ::Likelihood{MeanZeroInflatedFamily{BetaBinomialFamily}}, η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    δ = exp(θ[2])
    return MeanZeroInflated(BetaBinomial(Int(aux.Ntrials), δ * p, δ * q), exp(θ[1]))
end

