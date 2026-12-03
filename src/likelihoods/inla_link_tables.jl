# R-INLA's own evaluation of the probability links of probability_links.jl
# and of the robit link, for INLACompat: the spline tables of its sn,
# powerlogit and loga links (map_invsn_core, map_inv_powerlink_core and
# link_loga in inlaprog/src), the arithmetic and bounds of its sslogit, gevit
# and cgevit links (link_sslogit, link_gev_core), Rmath's Student-t for its
# robit link (map_invrobit), and the binomial log-likelihood it uses with
# them. Docs: docs/src/guide/family_parity.md.

"""
    INLALink(link)

The [`ProbabilityLink`](@ref) or [`RobitLink`](@ref) `link` as R-INLA
evaluates it, through [`inla_inverse_link`](@ref). Under [`INLACompat`](@ref) a likelihood with
such a link is evaluated with its link wrapped in an `INLALink`, and so are
its fitted values.
"""
struct INLALink{L <: Link} <: ParameterisedLink
    link::L
end

link_hyperparameters(l::INLALink) = link_hyperparameters(l.link)
link_hyperparameter_count(l::INLALink) = link_hyperparameter_count(l.link)
link_aux_defaults(l::INLALink) = link_aux_defaults(l.link)
increasing_link(l::INLALink) = increasing_link(l.link)
inverse_link(l::INLALink, η, θ, aux) = inla_inverse_link(l.link, η, θ, aux)
link_probabilities(l::INLALink, η, θ, aux) = (p = inla_inverse_link(l.link, η, θ, aux); (p, 1 - p))

const INLA_COMPAT_LINKS = Union{SSLogitLink, PowerLogitLink, SkewNormalLink, GEVitLink, CGEVitLink, LogaLink, RobitLink}
# The ported families R-INLA allows these links for (with others the links are
# evaluated exactly under INLACompat too).
const INLA_LINK_FAMILIES = Union{BinomialFamily, BetaBinomialFamily, BetaFamily, GaussianFamily,
                                 ZeroInflatedFamily{BinomialFamily}, HurdleFamily{BinomialFamily},
                                 MeanZeroInflatedFamily{BinomialFamily}}
const INLALinkLikelihood = Likelihood{<:INLA_LINK_FAMILIES, <:INLA_COMPAT_LINKS}

inla_likelihood(ℓ::Likelihood{F, L, N, T}) where {F, L, N, T} =
    Likelihood{F, INLALink{L}, N, T}(ℓ.family, INLALink(ℓ.link), ℓ.hyperparameters, ℓ.transforms, ℓ.ncure)

loglik(ℓ::INLALinkLikelihood, y::Real, η, θ, aux, ::INLACompat) = loglik(inla_likelihood(ℓ), y, η, θ, aux)
# betabinomialna's R-INLA arithmetic takes the link's inverse as R-INLA does.
loglik(ℓ::Likelihood{BetaBinomialFamily, <:INLA_COMPAT_LINKS}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    ℓ.family.normal_approximation ? inla_betabinomialna_loglik(ℓ, y, η, θ, aux) : loglik(inla_likelihood(ℓ), y, η, θ, aux)
# The Gaussian's own R-INLA arithmetic (families.jl) is that of its identity link.
loglik(ℓ::Likelihood{GaussianFamily, <:INLA_COMPAT_LINKS}, y::Real, η, θ, aux, ::INLACompat) =
    loglik(inla_likelihood(ℓ), y, η, θ, aux)
distribution(ℓ::INLALinkLikelihood, η, θ, aux, ::INLACompat) = distribution(inla_likelihood(ℓ), η, θ, aux)
fitted_map(ℓ::INLALinkLikelihood, θ, aux, ::INLACompat) = LikelihoodInverseLink(inla_likelihood(ℓ), θ, aux)

map_log_derivative(m::LikelihoodInverseLink{<:Likelihood{<:Any, <:INLALink}}, η) =
    inla_log_derivative(m.likelihood.link.link, η, link_theta(m.likelihood, m.θ), m.aux)
rinla_map_derivative(m::LikelihoodInverseLink{<:Likelihood{<:Any, <:INLALink}}, η) =
    inla_derivative(m.likelihood.link.link, η, link_theta(m.likelihood, m.θ), m.aux)
map_increasing(m::LikelihoodInverseLink{<:Likelihood{<:Any, INLALink{SSLogitLink}}}) =
    sum(link_theta(m.likelihood, m.θ)) > 0

loglik(ℓ::Likelihood{BinomialFamily, <:Union{INLA_COMPAT_LINKS, LogitOffsetLink}}, y::Real, η, θ, aux, ::INLACompat) =
    inla_binomial_loglik(ℓ.family, y, aux.Ntrials, inla_inverse_link(ℓ.link, η, link_theta(ℓ, θ), aux))

# R-INLA's binomial with a link other than its logit, probit, cloglog and
# ccloglog (loglikelihood_binomial), at the probability p: log C(n, y), or
# log C(n - 1, y - 1) for variant 1, from its table of log-factorials, and
# log p and log(1 - p) as libamath's log1p(p - 1) and log1p(-p), fused as its
# build does.
function inla_binomial_loglik(f::BinomialFamily, y::Real, n::Real, p)
    n, y = Float64(n), Float64(y)
    (iszero(n) && iszero(y)) && return 0.0
    normc = inla_binomial_normc(f, n, y)
    return fma(n - y, amath_log1p(-p), fma(y, amath_log1p(p - 1.0), normc))
end

"""
    inla_inverse_link(link, η, θ, aux)

The inverse of a [`ProbabilityLink`](@ref) as R-INLA computes it (for
[`INLACompat`](@ref)): through its spline tables for the sn, powerlogit and
loga links, and with its arithmetic for the others.
"""
function inla_inverse_link end

# R-INLA's map_probability, exp(x)/(1 + exp(x)), with libamath's exponential.
inla_probability(x) = (e = amath_exp(x); e / (1 + e))

function inla_inverse_link(::SSLogitLink, η, θ, aux)
    sens, spec = inla_probability(θ[1]), inla_probability(θ[2])
    return (sens + spec - 1.0) / (1.0 + amath_exp(-η)) + (1.0 - spec)
end

"""
    inla_derivative(link, η, θ, aux)
    inla_log_derivative(link, η, θ, aux)

`dp/dη` of R-INLA's inverse link (its `MAP_DFORWARD`), and `log |dp/dη|`,
for the densities and modes of fitted values under [`INLACompat`](@ref):
from the derivative of the table's spline at the clamped argument for the
tabulated links.
"""
function inla_derivative end

inla_log_derivative(link, η, θ, aux) = amath_log(abs(inla_derivative(link, η, θ, aux)))

function inla_derivative(::SSLogitLink, η, θ, aux)
    sens, spec = inla_probability(θ[1]), inla_probability(θ[2])
    e = amath_exp(-η)
    return (sens + spec - 1.0) * e / ((1.0 + e) * (1.0 + e))
end


# robit (map_invrobit): ν = 2 + exp(θ) (map_dof), s = √(ν/(ν - 2)), and
# p = pt(η/s, ν) from Rmath, with derivative dt(η/s, ν)/s.
function inla_robit_dof_scale(θ)
    ν = 2.0 + amath_exp(θ[1])
    return ν, sqrt(ν / (ν - 2.0))
end
inla_inverse_link(::RobitLink, η, θ, aux) = ((ν, s) = inla_robit_dof_scale(θ); rmath_pt(η / s, ν))
inla_derivative(::RobitLink, η, θ, aux) = ((ν, s) = inla_robit_dof_scale(θ); rmath_dt(η / s, ν) / s)

# A table of logit F on a grid x, and its natural cubic splines both ways.
struct INLALinkTable{S}
    cdf::S
    icdf::S
    xmin::Float64
    xmax::Float64
end

INLALinkTable(x::AbstractVector, ℓ::AbstractVector) =
    INLALinkTable(GMRFLibSpline(x, ℓ, INLACompat()), GMRFLibSpline(ℓ, x, INLACompat()), x[1], x[end])

const INLA_LINK_TABLES = Dict{Tuple{Bool, Symbol, Float64}, Any}()
const INLA_LINK_TABLES_LOCK = ReentrantLock()

# A table by kind and shape, built once (R-INLA rebuilds it when the shape
# changes) for each backend of the hooks it calls.
function inla_link_table(build, kind::Symbol, value::Float64)
    key = (gpl_cache_key(), kind, value)
    lock(INLA_LINK_TABLES_LOCK) do
        table = get(INLA_LINK_TABLES, key, nothing)
        table === nothing || return table
        length(INLA_LINK_TABLES) >= 1024 && empty!(INLA_LINK_TABLES)
        return INLA_LINK_TABLES[key] = build(value)
    end
end

# R-INLA's evaluation of a CDF table: the intercept from the inverse spline
# at θ₂ (none if θ₂ is not finite), the argument clamped to the table, and
# p = e^ℓ/(1 + e^ℓ) of the spline's value ℓ there (its iMAP), and log |dp/dη|
# from e^ℓ/(1 + e^ℓ)² times the spline's derivative (diMAP), with libamath's
# exponential and logarithm.
inla_table_argument(t::INLALinkTable, η, θ2) = clamp((isfinite(θ2) ? t.icdf(θ2) : 0.0) + η, t.xmin, t.xmax)

function inla_table_probability(t::INLALinkTable, x)
    e = amath_exp(t.cdf(x))
    return e / (1.0 + e)
end

function inla_table_derivative(t::INLALinkTable, x)
    e = amath_exp(t.cdf(x))
    return e / ((1.0 + e) * (1.0 + e)) * derivative(t.cdf, x)
end

inla_inverse_link(link::Union{PowerLogitLink, SkewNormalLink}, η, θ, aux) =
    (t = inla_cdf_table(link, θ); inla_table_probability(t, inla_table_argument(t, η, θ[2])))
inla_derivative(link::Union{PowerLogitLink, SkewNormalLink}, η, θ, aux) =
    (t = inla_cdf_table(link, θ); inla_table_derivative(t, inla_table_argument(t, η, θ[2])))

# powerlogit: F(x) = logistic(x)^β at x = F⁻¹(p) for p on a grid of 256
# midpoints and 10^-k, 1 - 10^-k (k = 3, ..., 10), sorted, with libamath's
# exp, log and log1p (Probit_Pinv and Probit_P of pc-powerlink.c).
function inla_powerlogit_grid(β::Float64)
    extra = [1.0e-3, 1 - 1.0e-3, 1.0e-4, 1 - 1.0e-4, 1.0e-5, 1 - 1.0e-5, 1.0e-6, 1 - 1.0e-6,
             1.0e-7, 1 - 1.0e-7, 1.0e-8, 1 - 1.0e-8, 1.0e-9, 1 - 1.0e-9, 1.0e-10, 1 - 1.0e-10]
    p = [[(i + 0.5) / 256 for i in 0:255]; extra]
    x = [-amath_log1p(amath_exp(-amath_log(pk) / β) - 2.0) for pk in p]
    F = [amath_exp(-β * amath_log1p(amath_exp(-xk))) for xk in x]
    order = sortperm(x)
    return x[order], F[order]
end

# The table with x standardised by the mean m and sd s, ties within √ε
# dropped from F, then from x. R-INLA computes m and s from the grid by the
# trapezoidal rule (see PowerLogitLink); R-INLA with the fixes (fix 050),
# whose arithmetic this is, and the package, the exact ones.
function inla_powerlogit_table(x::Vector{Float64}, F::Vector{Float64}, m::Float64, s::Float64)
    x = (x .- m) ./ s
    F, x = unique_additive(F, x, GSL_SQRT_DBL_EPSILON)
    x, F = unique_additive(x, F, GSL_SQRT_DBL_EPSILON)
    return INLALinkTable(x, [amath_log(Fk / (1.0 - Fk)) for Fk in F])
end

# m = ψ(β) - ψ(1) and s = √(ψ′(β) + π·π/6) by GSL's ψ and ψ′ (pc-powerlink.c
# with the fixes).
inla_powerlogit_table(β::Float64) =
    inla_powerlogit_table(inla_powerlogit_grid(β)..., gsl_sf_psi(β) - gsl_sf_psi(1.0),
                          sqrt(gsl_sf_psi_1(β) + 3.141592653589793 * 3.141592653589793 / 6.0))

inla_cdf_table(::PowerLogitLink, θ) = inla_link_table(inla_powerlogit_table, :powerlogit, amath_exp(Float64(θ[1])))

# sn: the standardised skew-normal density (Rmath's dnorm and pnorm) at
# x = -10, -10 + 0.02, ... ≤ 10 (accumulated), normalised to sum 1, summed by
# the trapezoidal rule from F₁ = f₁; logit F (libamath's log) where finite,
# ties within √ε ε^{1/4} dropped.
function inla_skewnormal_table(α::Float64)
    δ = α / sqrt(fma(α, α, 1.0))
    ω = 1.0 / sqrt(1.0 - 2.0 * δ^2 / π)
    ξ = -ω * δ * sqrt(2.0 / π)
    x, f = Float64[], Float64[]
    xx = -10.0
    while xx <= 10.0
        push!(x, xx)
        if α != 0.0
            z = (xx - ξ) / ω
            push!(f, 2.0 / ω * rmath_dnorm(z) * rmath_pnorm(α * z))
        else
            push!(f, rmath_dnorm(xx))
        end
        xx += 0.02
    end
    keep = isfinite.(f)
    x, f = x[keep], f[keep]
    total = 0.0
    for fk in f
        total += fk
    end
    f .*= 1.0 / total
    F = similar(f)
    F[1] = f[1]
    for i in 2:length(f)
        F[i] = F[i - 1] + (f[i] + f[i - 1]) / 2.0
    end
    ℓ = [amath_log(Fk / (1.0 - Fk)) for Fk in F]        # NaN where F > 1
    keep = isfinite.(ℓ)
    ℓ, x = unique_additive(ℓ[keep], x[keep], GSL_SQRT_DBL_EPSILON * GSL_ROOT4_DBL_EPSILON)
    return INLALinkTable(x, ℓ)
end

function inla_cdf_table(::SkewNormalLink, θ)
    e = amath_exp(θ[1])
    α = inla_skewnormal_shape(SN_SKEW_MAX * (2.0 * (e / (1.0 + e)) - 1.0))
    return inla_link_table(inla_skewnormal_table, :sn, α)
end

# loga: η(u) = log1p(p - 1) - a log1p(-p), p = exp(u)/(1 + exp(u)), for
# u = -25, ... (step 0.02 for |u| < 3, 0.1 beyond, accumulated) up to 50 or
# until p rounds to 1, with libamath's exponential and log1p.
function inla_loga_table(a::Float64)
    η, u = Float64[], Float64[]
    xx = -25.0
    while xx <= 50.0
        e = amath_exp(xx)
        p = e / (1.0 + e)
        p == 1.0 && break
        push!(u, xx)
        push!(η, fma(-a, amath_log1p(-p), amath_log1p(p - 1.0)))
        xx += abs(xx) < 3.0 ? 0.1 / 5.0 : 0.1
    end
    return INLALinkTable(η, u)
end

inla_cdf_table(link::LogaLink, θ) = inla_link_table(inla_loga_table, :loga, link.a)
inla_inverse_link(link::LogaLink, η, θ, aux) =
    (t = inla_cdf_table(link, θ); inla_table_probability(t, clamp(η, t.xmin, t.xmax)))
inla_derivative(link::LogaLink, η, θ, aux) =
    (t = inla_cdf_table(link, θ); inla_table_derivative(t, clamp(η, t.xmin, t.xmax)))

# gevit and cgevit (link_gev_core, link-gevit.c) in R-INLA's arithmetic:
# ξ = low + (high - low) e/(1 + e), e = exp(θ₁), kept at |ξ| ≥ 10⁻⁸; ℓᵢ = cᵢ^(-ξ)
# (libamath's pow) from its rounded c = (log 2, -log(3/4), log 4),
# ℓ₃ = ℓ₁ - ℓ₂, ℓ₄ = 1/ℓ₃; F⁻¹(q) = ((-log q)^(-ξ) - ℓ₀)ℓ₄, the intercept
# F⁻¹(p₀) (cgevit: F⁻¹(1 - p₀)) and the bounds F⁻¹(10⁻¹²), F⁻¹(1 - 10⁻¹²)
# (cgevit: F⁻¹(1 - (1 - 10⁻¹²)), F⁻¹(1 - 10⁻¹²)); log F(x) =
# -max(0, ℓ₀ + ℓ₃x)^(-1/ξ) (fused), and the derivative a difference of log F
# with step 0.5·10⁻⁴ times F, one-sided at the bounds.
const INLA_GEV_C = (0.69314718055994528623, 0.28768207245178090137, 1.38629436111989057245)
const INLA_GEV_DERIV_H = 0.5e-4

struct INLAGevLink
    ξ::Float64
    ℓ0::Float64
    ℓ3::Float64
    low::Float64
    high::Float64
    intercept::Float64
    complement::Bool
end

function INLAGevLink(link::Union{GEVitLink, CGEVitLink}, θ)
    t = link.shape.transform
    e = amath_exp(Float64(θ[1]))
    ξ = t.low + ((t.high - t.low) * e) / (1.0 + e)
    ξ = (ξ >= 0.0 ? 1.0 : -1.0) * max(1.0e-8, abs(ξ))
    ℓ0, ℓ1, ℓ2 = (amath_pow(c, -ξ) for c in INLA_GEV_C)
    ℓ3 = ℓ1 - ℓ2
    ℓ4 = 1.0 / ℓ3
    qfrechet(q) = (amath_pow(-amath_log(q), -ξ) - ℓ0) * ℓ4
    complement = link isa CGEVitLink
    low, high = complement ? (qfrechet(1.0 - (1.0 - 1.0e-12)), qfrechet(1.0 - 1.0e-12)) :
                (qfrechet(1.0e-12), qfrechet(1.0 - 1.0e-12))
    intercept = 0.0
    if isfinite(θ[2])
        p0 = inla_probability(Float64(θ[2]))
        intercept = qfrechet(complement ? 1.0 - p0 : p0)
    end
    return INLAGevLink(ξ, ℓ0, ℓ3, low, high, intercept, complement)
end

inla_gev_log_cdf(g::INLAGevLink, x) = -amath_pow(c_fmax(0.0, fma(x, g.ℓ3, g.ℓ0)), -1.0 / g.ξ)
inla_gev_log_probability(g::INLAGevLink, x) =
    g.complement ? amath_log1p(-amath_exp(inla_gev_log_cdf(g, x))) : inla_gev_log_cdf(g, x)
inla_gev_argument(g::INLAGevLink, η) = c_truncate(η + g.intercept, g.low, g.high)

inla_inverse_link(link::Union{GEVitLink, CGEVitLink}, η, θ, aux) =
    (g = INLAGevLink(link, θ); amath_exp(inla_gev_log_probability(g, inla_gev_argument(g, η))))

function inla_derivative(link::Union{GEVitLink, CGEVitLink}, η, θ, aux)
    g = INLAGevLink(link, θ)
    x, h = inla_gev_argument(g, η), INLA_GEV_DERIV_H
    L(t) = inla_gev_log_probability(g, t)
    at_high = g.complement ? x + h > g.high : x + h >= g.high
    at_low = g.complement ? x - h < g.low : x - h <= g.low
    slope = at_high ? (L(x) - L(x - h)) / h : at_low ? (L(x + h) - L(x)) / h : (L(x + h) - L(x - h)) / (2.0 * h)
    return amath_exp(L(x)) * slope
end
