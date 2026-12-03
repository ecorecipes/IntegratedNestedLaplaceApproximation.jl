# R-INLA's `xpoisson` likelihood, used by inlabru's Poisson-process (`cp`)
# observations. Docs: docs/src/guide/bru.md.

"""
    XPoisson(logλ, E)

R-INLA's `xpoisson` ("Poisson, expert version") log-likelihood of a response
`y` with mean `E·λ`:

    y·log E + y·log λ - E·λ - log⌊y⌋!

It accepts any real `y ≥ 0`, without an integrality check. It also accepts
`E = 0`, where the `y·log E` term is dropped (R-INLA's `poisson`
convention), giving `y·log λ - log⌊y⌋!`. For non-integer `y` or `E = 0` this
is not a normalised distribution; its distribution function, for PIT values,
is the Poisson's with mean `E·λ`, `P(Y ≤ ⌊y⌋)`, as in R-INLA.

inlabru's Poisson-process observations ([`observation`](@ref)) use it: points have
response equal to their weight and exposure 0; integration points have
response 0 and exposure equal to their weight.
"""
struct XPoisson{T <: Real} <: ContinuousUnivariateDistribution
    logλ::T
    E::Float64
end

XPoisson() = XPoisson(0.0, 1.0)

Distributions.params(d::XPoisson) = (d.logλ, d.E)
Base.minimum(::XPoisson) = 0.0
Base.maximum(::XPoisson) = Inf
Distributions.insupport(::XPoisson, y::Real) = y >= 0

function Distributions.logpdf(d::XPoisson, y::Real)
    y >= 0 || return oftype(float(d.logλ), -Inf)
    normc = (d.E > 0 ? y * log(d.E) : 0.0) - logfactorial(floor(Int, y))
    return (y > 0 ? y * d.logλ + normc : normc) - d.E * exp(d.logλ)
end

Statistics.mean(d::XPoisson) = d.E * exp(d.logλ)
Distributions.cdf(d::XPoisson, y::Real) = cdf(Poisson(d.E * exp(d.logλ)), y)

struct XPoissonFamily <: BuiltinFamily end

builtin_family(::Type{XPoisson}; kwargs...) = (XPoissonFamily(), kwargs)
family_name(::XPoissonFamily) = "xpoisson"
aux_defaults(::XPoissonFamily) = (E = 1.0,)
default_link(::XPoissonFamily) = LogLink()

log_inverse_link(::LogLink, η) = η
log_inverse_link(link::Link, η) = log(linkinv(link, η))

# log λ from η itself with the log link.
distribution(ℓ::Likelihood{XPoissonFamily}, η, θ, aux) = XPoisson(log_inverse_link(ℓ, η, θ, aux), Float64(aux.E))
log_inverse_link(ℓ::AbstractLikelihood, η, θ, aux) =
    ℓ.link isa ParameterisedLink ? log(inverse_link(ℓ, η, θ, aux)) : log_inverse_link(ℓ.link, η)

has_family_derivatives(::XPoissonFamily, ::LogLink) = true
family_derivatives(::XPoissonFamily, y, η, θ, aux) = (μ = aux.E * exp(η); (y - μ, -μ))

# R-INLA evaluates xpoisson with its Poisson log-likelihood (inla-parse.c:
# loglikelihood_poisson for both), so under INLACompat, with the log link, its
# log-likelihood and distribution function are the Poisson's in R-INLA's
# arithmetic (inlabru's cp and LGCP fits). The quantile link's are in
# quantile_links.jl.
loglik(ℓ::Likelihood{XPoissonFamily, LogLink}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_poisson_log_link_loglik(y, η, Float64(aux.E))
likelihood_cdf(ℓ::Likelihood{XPoissonFamily, LogLink}, y::Real, η, θ, aux, ::INLACompat) =
    inla_poisson_cdf(y, aux.E * amath_exp(η))
