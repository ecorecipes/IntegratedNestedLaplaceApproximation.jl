# The generalised Pareto in R-INLA's quantile parameterisation (`gp`).
# Docs: docs/src/guide/family_parity.md.

struct GeneralizedParetoFamily <: BuiltinFamily end

builtin_family(::Type{GeneralizedPareto}; kwargs...) = (GeneralizedParetoFamily(), kwargs)
family_name(::GeneralizedParetoFamily) = "gp"
default_link(::GeneralizedParetoFamily) = QuantileLink(0.5)
default_hyperparameters(::GeneralizedParetoFamily) =
    (tail = Hyperparameter("Intern tail parameter for the gp observations", RangeTransform(0.0, 0.5),
                           PCGevTail(7.0, 0.0, 0.5), -4.0; user_name = "Tail parameter for the gp observations"),)

inverse_link(ℓ::Likelihood{GeneralizedParetoFamily, QuantileLink}, η, θ, aux) = exp(η)

# The generalised Pareto families are parameterised by a quantile.
quantile_link_only(f::AbstractFamily, link::Link) =
    link isa QuantileLink ? nothing :
    throw(ArgumentError("the $(family_name(f)) family takes a QuantileLink, not $(nameof(typeof(link)))"))
check_link(f::GeneralizedParetoFamily, link::Link) = quantile_link_only(f, link)

"""
    distribution(ℓ::Likelihood{GeneralizedParetoFamily}, η, θ, aux)

The generalised Pareto family, R-INLA's `gp`, for `y ≥ 0`: the predictor
gives the `α`-quantile `q = exp(η)` ([`QuantileLink`](@ref)`(α)`, the only
link, with `α = 0.5` by default), so the distribution is Distributions.jl's
`GeneralizedPareto(0, σ, ξ)` with `σ = q ξ/((1 - α)^{-ξ} - 1)`. The tail
`ξ = 0.5 logistic(θ)` has R-INLA's prior [`PCGevTail`](@ref)`(7, 0, 0.5)`
(whose interval sets the range of `ξ`) and initial value `θ = -4`.
"""
function distribution(ℓ::Likelihood{GeneralizedParetoFamily}, η, θ, aux)
    ℓ.link isa QuantileLink || throw(ArgumentError("the generalised Pareto family takes a QuantileLink"))
    ξ = to_user(ℓ.hyperparameters[1].transform, θ[1])
    σ = inverse_link(ℓ, η, θ, aux) * ξ / expm1(-ξ * log1p(-ℓ.link.α))
    return GeneralizedPareto(zero(σ), σ, ξ)
end

"""
    DiscreteGeneralizedPareto(σ, ξ)

The discrete generalised Pareto distribution, the integer part of a
`GeneralizedPareto(0, σ, ξ)` variable (`ξ > 0`): `P(Y ≤ y) = 1 - (1 + ξ(y + 1)/σ)^{-1/ξ}`
for `y = 0, 1, 2, …`.

As a family it is R-INLA's `dgp`: the predictor gives the `α`-quantile
`q = exp(η)` of the continuous distribution ([`QuantileLink`](@ref)`(α)`,
the only link, with `α = 0.5` by default), so `σ = q ξ/((1 - α)^{-ξ} - 1)`.
The tail `ξ = 0.5 logistic(θ)` has the prior [`PCGevTail`](@ref)`(7, 0, 0.5)`
and initial value `θ = 2`. R-INLA's probabilities are
`P(Y ≤ y) - P(Y ≤ y - 1.01)` (inla-likelihood.c, `loglikelihood_dgp`), with
the continuous CDF, so that they overlap by 0.01 and sum to more than one, a
bug; both numerics use `P(Y ≤ y) - P(Y ≤ y - 1)`, with R-INLA's arithmetic
under [`INLACompat`](@ref).
"""
struct DiscreteGeneralizedPareto{T <: Real} <: DiscreteUnivariateDistribution
    σ::T
    ξ::T
end
DiscreteGeneralizedPareto(σ::Real, ξ::Real) = DiscreteGeneralizedPareto(promote(σ, ξ)...)

Distributions.params(d::DiscreteGeneralizedPareto) = (d.σ, d.ξ)
Base.minimum(::DiscreteGeneralizedPareto) = 0
Base.maximum(::DiscreteGeneralizedPareto) = Inf
Distributions.insupport(::DiscreteGeneralizedPareto, y::Real) = isinteger(y) && y >= 0

# log P(Z > t) for the continuous generalised Pareto Z.
dgp_logccdf(d::DiscreteGeneralizedPareto, t) = -log1p(d.ξ * t / d.σ) / d.ξ

function Distributions.logpdf(d::DiscreteGeneralizedPareto, y::Real)
    insupport(d, y) || return oftype(float(d.σ), -Inf)
    lower = dgp_logccdf(d, y)
    return lower + log1mexp(dgp_logccdf(d, y + 1) - lower)
end
Distributions.pdf(d::DiscreteGeneralizedPareto, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::DiscreteGeneralizedPareto, y::Real) =
    y < 0 ? zero(float(d.σ)) : -expm1(dgp_logccdf(d, floor(y) + 1))

struct DiscreteGeneralizedParetoFamily <: BuiltinFamily end

builtin_family(::Type{DiscreteGeneralizedPareto}; kwargs...) = (DiscreteGeneralizedParetoFamily(), kwargs)
family_name(::DiscreteGeneralizedParetoFamily) = "dgp"
default_link(::DiscreteGeneralizedParetoFamily) = QuantileLink(0.5)
default_hyperparameters(::DiscreteGeneralizedParetoFamily) =
    (tail = Hyperparameter("Intern tail parameter for the dgp observations", RangeTransform(0.0, 0.5),
                           PCGevTail(7.0, 0.0, 0.5), 2.0; user_name = "Tail parameter for the dgp observations"),)

inverse_link(ℓ::Likelihood{DiscreteGeneralizedParetoFamily, QuantileLink}, η, θ, aux) = exp(η)
check_link(f::DiscreteGeneralizedParetoFamily, link::Link) = quantile_link_only(f, link)

# The scale from the quantile of the link's level.
function distribution(ℓ::Likelihood{DiscreteGeneralizedParetoFamily}, η, θ, aux)
    ℓ.link isa QuantileLink || throw(ArgumentError("the discrete generalised Pareto family takes a QuantileLink"))
    ξ = to_user(ℓ.hyperparameters[1].transform, θ[1])
    σ = inverse_link(ℓ, η, θ, aux) * ξ / expm1(-ξ * log1p(-ℓ.link.α))
    return DiscreteGeneralizedPareto(σ, ξ)
end

# loglikelihood_gp and loglikelihood_dgp (inla-likelihood.c) as R-INLA's
# build computes them, for INLACompat: ξ by its map_interval,
# σ = q ξ/((1 - α)^{-ξ} - 1) with q = exp(η) (its log link), and libamath's
# exp, log, log1p and pow. gp's log-likelihood is -log σ - (1/ξ + 1)
# log1p(ξy/σ), fused, and its CDF 1 - (1 + ξy/σ)^{-1/ξ}; dgp's is
# log(F(y) - F(y - 1)) and its CDF F(y), F(t) = 1 - (1 + ξ(t + 1)/σ)^{-1/ξ}
# (the continuous CDF at t + 1). For other arguments, dgp's log-likelihood is
# log(F(y) - F(y - 1)) in Julia's arithmetic.
function loglik(ℓ::Likelihood{DiscreteGeneralizedParetoFamily}, y::Real, η, θ, aux, ::INLACompat)
    d = distribution(ℓ, η, θ, aux)
    F(t) = 1 - (1 + d.ξ * (t + 1) / d.σ)^(-1 / d.ξ)
    return log(F(y) - F(y - 1))
end

function inla_gp_scale(ℓ::Likelihood{<:Union{GeneralizedParetoFamily, DiscreteGeneralizedParetoFamily}}, η::Float64, θ)
    ξ = rinla_map(ℓ.hyperparameters[1].transform, Float64(θ[1]))
    return amath_exp(η) * (ξ / (amath_pow(1.0 - ℓ.link.α, -ξ) - 1.0)), ξ
end
function loglik(ℓ::Likelihood{GeneralizedParetoFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    σ, ξ = inla_gp_scale(ℓ, η, θ)
    return fma(-(1.0 / ξ + 1.0), amath_log1p(ξ * Float64(y) / σ), -amath_log(σ))
end
function likelihood_cdf(ℓ::Likelihood{GeneralizedParetoFamily}, y::Real, η, θ, aux, ::INLACompat)
    σ, ξ = inla_gp_scale(ℓ, Float64(η), θ)
    return 1.0 - amath_pow(1.0 + ξ * Float64(y) / σ, -1.0 / ξ)
end
inla_dgp_cdf(t::Float64, σ, ξ) = 1.0 - amath_pow(1.0 + (ξ * (t + 1.0)) / σ, -1.0 / ξ)
function loglik(ℓ::Likelihood{DiscreteGeneralizedParetoFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    σ, ξ = inla_gp_scale(ℓ, η, θ)
    return amath_log(inla_dgp_cdf(Float64(y), σ, ξ) - inla_dgp_cdf(y - 1.0, σ, ξ))
end
function likelihood_cdf(ℓ::Likelihood{DiscreteGeneralizedParetoFamily}, y::Real, η, θ, aux, ::INLACompat)
    σ, ξ = inla_gp_scale(ℓ, Float64(η), θ)
    return inla_dgp_cdf(Float64(y), σ, ξ)
end
# Their fitted values are the quantile q = exp(η), which R-INLA maps by its log link.
fitted_map(ℓ::Likelihood{<:Union{GeneralizedParetoFamily, DiscreteGeneralizedParetoFamily}, QuantileLink}, θ, aux,
           ::INLACompat) = InverseLink(LogLink())
