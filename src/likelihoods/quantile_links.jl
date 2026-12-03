# The quantile links of R-INLA's xpoisson, xbinomial and exppower families
# (link_qpoisson, link_qbinomial, link_pqbinomial and link_qexppower,
# inla-map-and-link.c), with R-INLA's arithmetic under INLACompat. Those of
# the Poisson, binomial, Weibull and gamma families are in
# parameterised_links.jl. Docs: docs/src/guide/family_parity.md.
#
# R-INLA's inla.models() also lists the quantile link for nbinomial,
# cennbinomial2, 0poisson, 0poissonS, 1poisson and 1poissonS, and the
# population quantile link for 0poissonS and 1poissonS, but its program has no
# map for them and aborts (the Assert of the QUANTILE and PQUANTILE switches
# in inla-parse.c); they take neither here.

# xpoisson: the Poisson's map, the rate the upper α-quantile of
# Gamma(exp(η) + 1, 1). Under INLACompat the log-likelihood of both is
# R-INLA's Poisson one for links other than log (loglikelihood_poisson):
# y log λ + y log E - log⌊y⌋! - E λ, with libamath's logarithm, its table of
# log-factorials and the fused multiply-adds of its build, and the rate from
# libamath's exponential, GSL's gamma quantile (gsl_cdf_gamma_Qinv) and,
# above shape 400, the normal approximation with GSL's normal quantile
# (gsl_cdf_ugaussian_Qinv(α) = -Φ⁻¹(α)); their distribution function is
# R-INLA's Poisson one too (inla_poisson_cdf).
check_link(f::XPoissonFamily, link::Link) = link isa QuantileLink ? nothing : default_check_link(f, link)

inverse_link(ℓ::Likelihood{XPoissonFamily, QuantileLink}, η, θ, aux) =
    gamma_quantile(exp(η) + 1, ℓ.link.α; upper = true)

function inla_quantile_poisson_rate_compat(η, α::Float64)
    k = amath_exp(η) + 1.0
    k > 400.0 && return (sqrt(k) + 0.5 * -gsl_cdf_ugaussian_Pinv(α))^2
    return gsl_cdf_gamma_Qinv(α, k)
end

function inla_quantile_poisson_loglik(ℓ, y::Real, η::Float64, aux)
    E, y = Float64(aux.E), Float64(y)
    normc = fma(y, E > 0 ? amath_log(E) : 0.0, -inla_lnfact(y))
    λ = inla_quantile_poisson_rate_compat(η, ℓ.link.α)
    return fma(-E, λ, fma(y, amath_log(λ), normc))
end
loglik(ℓ::Likelihood{XPoissonFamily, QuantileLink}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_quantile_poisson_loglik(ℓ, y, η, aux)
loglik(ℓ::Likelihood{PoissonFamily, QuantileLink}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_quantile_poisson_loglik(ℓ, y, η, aux)
distribution(ℓ::Likelihood{PoissonFamily, QuantileLink}, η, θ, aux, ::INLACompat) =
    Poisson(aux.E * inla_quantile_poisson_rate_compat(η, ℓ.link.α))
likelihood_cdf(ℓ::Likelihood{<:Union{PoissonFamily, XPoissonFamily}, QuantileLink}, y::Real, η, θ, aux, ::INLACompat) =
    inla_poisson_cdf(y, aux.E * inla_quantile_poisson_rate_compat(η, ℓ.link.α))

# The fitted values of the Poisson families with this link under INLACompat
# are R-INLA's rates too, normal approximation included (its fitted values
# apply its link), and their densities take the link's derivative by R-INLA's
# five-point difference (link_qpoisson's DINVLINK).
const PoissonQuantileINLALikelihood = Likelihood{<:Union{PoissonFamily, XPoissonFamily}, INLALink{QuantileLink}}
fitted_map(ℓ::Likelihood{<:Union{PoissonFamily, XPoissonFamily}, QuantileLink}, θ, aux, ::INLACompat) =
    LikelihoodInverseLink(inla_likelihood(ℓ), θ, aux)
inverse_link(ℓ::PoissonQuantileINLALikelihood, η, θ, aux) = inla_quantile_poisson_rate_compat(η, ℓ.link.link.α)
map_log_derivative(m::LikelihoodInverseLink{<:PoissonQuantileINLALikelihood}, η) =
    log(abs(ForwardDiff.derivative(e -> inverse_link(m.likelihood, e, m.θ, m.aux), η)))
rinla_map_derivative(m::LikelihoodInverseLink{<:PoissonQuantileINLALikelihood}, η) =
    inla_five_point_derivative(e -> inla_quantile_poisson_rate_compat(e, m.likelihood.link.link.α), η)

# xbinomial: the binomial's maps, the success probability (before the scale)
# the upper α-quantile of Beta(q + 1, 1 - q), q = logistic(η), or of
# Beta(n q + 1, n (1 - q)) for n trials. R-INLA computes q as 1/(1 + exp(-η))
# with libamath's exponential, and n q + 1 fused; it reads n as an integer,
# and takes the quantile from its Rmath (qbeta, rmath_qbeta here).
check_link(f::XBinomialFamily, link::Link) =
    link isa Union{QuantileLink, PopulationQuantileLink} ? nothing : default_check_link(f, link)

const XBinomialQuantileLikelihood = Likelihood{XBinomialFamily, <:Union{QuantileLink, PopulationQuantileLink}}

function link_probabilities(ℓ::XBinomialQuantileLikelihood, η, θ, aux)
    a, b = quantile_binomial_shapes(ℓ.link, η, aux)
    r = beta_quantile(b, a, ℓ.link.α)
    return (1 - r, r)
end
inverse_link(ℓ::XBinomialQuantileLikelihood, η, θ, aux) = first(link_probabilities(ℓ, η, θ, aux))

function inla_quantile_binomial_probability(link::QuantileLink, η::Float64, aux)
    q = 1.0 / (1.0 + amath_exp(-η))
    return rmath_qbeta(link.α, q + 1.0, 1.0 - q; lower = false)
end
function inla_quantile_binomial_probability(link::PopulationQuantileLink, η::Float64, aux)
    n = Float64(unsafe_trunc(Int, aux.Ntrials))
    q = 1.0 / (1.0 + amath_exp(-η))
    return rmath_qbeta(link.α, fma(n, q, 1.0), n * (1.0 - q); lower = false)
end

function distribution(ℓ::XBinomialQuantileLikelihood, η::Float64, θ, aux, ::INLACompat)
    p = min(aux.scale * inla_quantile_binomial_probability(ℓ.link, η, aux), 1 - Float64(eps(Float32)))
    return XBinomial(aux.Ntrials, p, 1 - p)
end

# The binomial with these links (loglikelihood_binomial's general branch):
# R-INLA's binomial log-likelihood at its quantile p, and its distribution
# function at min(1, p) (rinla_inverse_link). The fitted values of both
# families are R-INLA's p, and their densities take its derivative by
# R-INLA's five-point difference (the links' DINVLINK).
loglik(ℓ::BinomialQuantileLikelihood, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_binomial_loglik(ℓ.family, y, aux.Ntrials, inla_quantile_binomial_probability(ℓ.link, η, aux))
rinla_inverse_link(ℓ::BinomialQuantileLikelihood, η, θ, aux) = inla_quantile_binomial_probability(ℓ.link, η, aux)

const BinomialQuantileMap =
    LikelihoodInverseLink{<:Likelihood{<:Union{BinomialFamily, XBinomialFamily}, <:Union{QuantileLink, PopulationQuantileLink}}}
rinla_map(m::BinomialQuantileMap, η) = inla_quantile_binomial_probability(m.likelihood.link, η, m.aux)
rinla_map_derivative(m::BinomialQuantileMap, η) = inla_five_point_derivative(e -> rinla_map(m, e), η)

# exppower: η is the α-quantile, so the location is η less the α-quantile of
# the centred distribution, sign(α - ½) a G^(1/β) with G the |2α - 1|-quantile
# of Gamma(1/β, 1) and a its scale (link_qexppower). R-INLA computes a's
# log-gammas by my_gsl_sf_lngamma ([`inla_lngamma`](@ref)), G by its
# Rmath's qgamma (rmath_qgamma here) and the power by libamath's pow.
check_link(f::ExpPowerFamily, link::Link) = link isa QuantileLink ? nothing : default_check_link(f, link)

function inverse_link(ℓ::Likelihood{ExpPowerFamily, QuantileLink}, η, θ, aux)
    α = ℓ.link.α
    p = abs(2α - 1)
    iszero(p) && return η
    β = 1 + exp(θ[2])
    a = exp((loggamma(1 / β) - loggamma(3 / β) - θ[1] - log(aux.scale)) / 2)
    return η - sign(α - 0.5) * a * gamma_quantile(1 / β, p)^(1 / β)
end

# The shift sign(α - ½) a G^(1/β) as R-INLA computes it (its qval1).
function inla_exppower_shift(α::Float64, θ, aux)
    β = 1.0 + amath_exp(θ[2])
    σ = amath_exp(-0.5 * (θ[1] + amath_log(Float64(aux.scale))))
    a = σ * amath_exp(0.5 * (inla_lngamma(1.0 / β) - inla_lngamma(3.0 / β)))
    q = amath_pow(rmath_qgamma(abs(α - 0.5) * 2.0, 1.0 / β), 1.0 / β)
    return (α - 0.5 >= 0.0 ? 1.0 : -1.0) * a * q
end
inla_exppower_location(ℓ::Likelihood{ExpPowerFamily, QuantileLink}, η, θ, aux) = η - inla_exppower_shift(ℓ.link.α, θ, aux)

# Its fitted values under INLACompat are R-INLA's location, whose derivative
# R-INLA takes as 1 (link_qexppower's DINVLINK).
const ExpPowerQuantileINLALikelihood = Likelihood{ExpPowerFamily, INLALink{QuantileLink}}
fitted_map(ℓ::Likelihood{ExpPowerFamily, QuantileLink}, θ, aux, ::INLACompat) = LikelihoodInverseLink(inla_likelihood(ℓ), θ, aux)
inverse_link(ℓ::ExpPowerQuantileINLALikelihood, η, θ, aux) = η - inla_exppower_shift(ℓ.link.link.α, θ, aux)
map_log_derivative(::LikelihoodInverseLink{<:ExpPowerQuantileINLALikelihood}, η) = 0.0
rinla_map_derivative(::LikelihoodInverseLink{<:ExpPowerQuantileINLALikelihood}, η) = 1.0
