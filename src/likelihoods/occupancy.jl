# R-INLA's occupancy family: repeated detections at a site that is occupied
# with a probability from the linear predictor.
# Docs: docs/src/guide/family_parity.md.

"""
    Occupancy

R-INLA's `occupancy` family, for the detections at a site over repeated
visits. The [`MData`](@ref) response `MData(y, x)` holds the detections
`y₁, …, y_m` (0 or 1; missing visits are ignored) and, visit by visit, the
`k` covariates of each visit (`x` has `k m` entries, those of visit `j` at
`(j - 1)k + 1:jk`; R-INLA's `inla.mdata(Y, X)` with `X` an `n × km`
matrix). The site is occupied with probability `φ = g⁻¹(η)` (logit link by
default, or cloglog), and a visit to an occupied site detects with
probability `pⱼ = h⁻¹(xⱼᵀβ)`, `h` the option `link_simple` (logit by
default, or cloglog), independently:

    f(y) = φ ∏ⱼ pⱼʸʲ (1 - pⱼ)¹⁻ʸʲ + (1 - φ) 1[all yⱼ = 0].

The coefficients `beta1`, …, `betak` (`k ≤ 10`, the option `covariates`,
which the front end takes from the responses; an intercept is a constant
covariate) are hyperparameters, `β₁` with prior `N(-2, precision 10)` and
initial value -2 and the others `N(0, precision 10)` and 0. R-INLA names
them "beta[0] for occupancy observations", "beta[1] …", counting from 0.
For instance, with the detections of up to `m` visits in an `n × m` matrix
`detections` and the covariates `(1, wⱼ)` of visit `j` in columns `2j - 1`
and `2j` of a matrix `X`:

    df.Y = mdata(detections, X)
    inla(@inlaformula(Y ~ 1 + x), df; family = Occupancy)

For a site without detections `log f = log(aφ + 1 - φ)`, `a = ∏(1 - pⱼ)`,
is convex in `η` beyond a point `η*` (`-½ log a` for the logit link), and
R-INLA replaces it from `0.9η*` on by a quadratic expansion (its
`internal-doc/occupancy`), which [`INLACompat`](@ref) reproduces in R-INLA's
arithmetic (see [`occupancy_tail`](@ref)). R-INLA computes no PIT values for
this family.
"""
abstract type Occupancy <: DiscreteUnivariateDistribution end

# The family with the number of covariates of each visit and the link of its
# detection probability.
struct OccupancyFamily{L <: Link} <: BuiltinFamily
    covariates::Int
    link_simple::L
    function OccupancyFamily(covariates::Integer, link_simple)
        1 <= covariates <= 10 || throw(ArgumentError("Occupancy needs 1 to 10 covariates, got $covariates"))
        link_simple isa Link || throw(ArgumentError("link_simple must be a GLM link, not $link_simple"))
        return new{typeof(link_simple)}(covariates, link_simple)
    end
end

builtin_family(::Type{Occupancy}; covariates::Integer = 1, link_simple = LogitLink(), kwargs...) =
    (OccupancyFamily(covariates, link_simple), kwargs)
family_name(::OccupancyFamily) = "occupancy"
function family_for_data(f::OccupancyFamily, y, names)
    o = covariate_options(Occupancy, y; count = v -> length(v.x) ÷ max(1, length(v.y)))
    return isempty(o) ? f : OccupancyFamily(o.covariates, f.link_simple)
end
default_link(::OccupancyFamily) = LogitLink()
default_hyperparameters(f::OccupancyFamily) =
    simple_coefficients(k -> "beta[$(k - 1)] for occupancy observations", f.covariates;
                        first_mean = -2.0, first_initial = -2.0, first_precision = 10.0, precision = 10.0)
has_family_cdf(::OccupancyFamily) = false

const OccupancyLikelihood = Likelihood{<:OccupancyFamily}

# log ∏ⱼ pⱼʸʲ (1 - pⱼ)¹⁻ʸʲ over the observed visits, and whether any detected.
function occupancy_detections(ℓ::OccupancyLikelihood, y::MData, θ)
    k = ℓ.family.covariates
    ll = zero(eltype(θ))
    detected = false
    for j in observed_responses(y)
        s = sum(θ[i] * covariate_value(y.x[(j - 1) * k + i]) for i in 1:k)
        logp, log1mp = log_probabilities(ℓ.family.link_simple, s)
        detected |= y.y[j] == 1
        ll += y.y[j] == 1 ? logp : log1mp
    end
    return ll, detected
end

# log f for a site without detections, a = exp(ll0).
function occupancy_undetected(ℓ::OccupancyLikelihood, ll0, η, θ, aux)
    φ, ψ = link_probabilities(ℓ, η, θ, aux)
    return logaddexp(ll0 + log(φ), log(ψ))
end

function loglik(ℓ::OccupancyLikelihood, y::MData, η, θ, aux)
    ll0, detected = occupancy_detections(ℓ, y, θ)
    detected && return ll0 + log(first(link_probabilities(ℓ, η, θ, aux)))
    return occupancy_undetected(ℓ, ll0, η, θ, aux)
end

"""
    occupancy_tail(ℓ, ll0, η, θ, aux)

R-INLA's log-likelihood of an [`Occupancy`](@ref) site without detections
(`inla-likelihood.c`, `loglikelihood_occupancy`), `a = exp(ll0)`. Where
`log f(η) = log(aφ + 1 - φ)` turns convex, at `η*` (`-½ log a` for the
logit link, `log(W₀((1 - a)/(a e)) + 1)` for cloglog), R-INLA keeps its
curvature negative: for `η > x₀ = 0.9η*` it takes the second-order Taylor
expansion of `log f` around `ξ = x₀ + (x₁ - x₀) z/(1 + z)`,
`z = (η - x₀)/(x₁ - x₀)`, `x₁ = 0.999η*`, a point that moves from `x₀`
towards `x₁` as `η` grows. R-INLA has no correction for other links.
[`INLACompat`](@ref) takes R-INLA's arithmetic and closed-form coefficients
for floating-point arguments, and this expansion by automatic differentiation
for others.
"""
function occupancy_tail(ℓ::OccupancyLikelihood, ll0, η, θ, aux)
    f(t) = occupancy_undetected(ℓ, ll0, t, θ, aux)
    ηc = occupancy_critical(ℓ.link, ll0)
    (ηc === nothing || η <= 0.9 * ηc) && return f(η)
    x0, x1 = 0.9 * ηc, 0.999 * ηc
    z = (η - x0) / (x1 - x0)
    ξ = x0 + (x1 - x0) * z / (1 + z)
    c0, c1, c2 = value_derivative_and_second_derivative(f, AutoForwardDiff(), ξ)
    return c0 + (η - ξ) * (c1 + c2 * (η - ξ) / 2)
end

occupancy_critical(::LogitLink, ll0) = -ll0 / 2
occupancy_critical(::CloglogLink, ll0) = (a = exp(ll0); log(lambert_w0((1 - a) / (a * ℯ)) + 1))
occupancy_critical(::Link, ll0) = nothing

function loglik(ℓ::OccupancyLikelihood, y::MData, η, θ, aux, ::INLACompat)
    isempty(observed_responses(y)) && return zero(η)
    ll0, detected = occupancy_detections(ℓ, y, θ)
    detected && return loglik(ℓ, y, η, θ, aux)
    return occupancy_tail(ℓ, ll0, η, θ, aux)
end

function check_response(ℓ::OccupancyLikelihood, y::MData, θ, aux, i)
    k = ℓ.family.covariates
    length(y.x) == k * length(y.y) ||
        throw(DimensionMismatch("observation $i has $(length(y.x)) covariates for $(length(y.y)) visits; " *
                                "the likelihood takes $k per visit"))
    all(v -> isnan(v) || v == 0 || v == 1, y.y) ||
        throw(DomainError(y.y, "observation $i: detections must be 0, 1 or missing"))
    return nothing
end
check_response(ℓ::OccupancyLikelihood, y, θ, aux, i) = mdata_required(ℓ, i)

# R-INLA's loglikelihood_occupancy as its build computes it, for INLACompat:
# log ∏ⱼ pⱼʸʲ (1 - pⱼ)¹⁻ʸʲ from GMRFLib's dot products xⱼᵀβ, and from four
# visits on with the logit link the vectorised sum of log1p(e^{±xⱼᵀβ}), whose
# compiled loop takes the first dot product in two lanes and the others as a
# fused sequence; the critical point by R-INLA's Lambert W; the tail
# correction for the whole batch of points once its largest predictor passes
# x₀, with R-INLA's closed-form Taylor coefficients; libamath's exp, log and
# log1p and GMRFLib_logsum throughout. R-INLA fails with other predictor
# links, for which this keeps the exact log-likelihood.
function inla_occupancy_detections(ℓ::OccupancyLikelihood, y::MData, θ)
    k = ℓ.family.covariates
    β = Float64[θ[i] for i in 1:k]
    obs = observed_responses(y)
    covariates(j) = Float64[covariate_value(y.x[(j - 1) * k + i]) for i in 1:k]
    if ℓ.family.link_simple isa LogitLink && length(obs) >= 4
        w = map(enumerate(obs)) do (n, j)
            xβ = n == 1 ? gmrflib_ddot(β, covariates(j)) : inla_sequential_ddot(β, covariates(j))
            return y.y[j] == 1 ? -xβ : xβ
        end
        return 0.0 - gmrflib_dsum([amath_log1p(amath_exp(v)) for v in w])
    end
    ll0 = 0.0
    for j in obs
        xβ = gmrflib_ddot(β, covariates(j))
        if ℓ.family.link_simple isa LogitLink
            ll0 += y.y[j] == 1 ? -amath_log1p(amath_exp(-xβ)) : -amath_log1p(amath_exp(xβ))
        else
            p = rinla_inverse_link(ℓ.family.link_simple, xβ, (), (;))
            ll0 += y.y[j] == 1 ? amath_log1p(p - 1.0) : amath_log1p(-p)
        end
    end
    return ll0
end

function inla_sequential_ddot(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    s = 0.0
    for i in eachindex(x, y)
        s = fma(x[i], y[i], s)
    end
    return s + 0.0
end

inla_occupancy_logsum(ll0, p) = inla_logsum(ll0 + amath_log1p(p - 1.0), amath_log1p(-p))
function inla_occupancy_cloglog_logsum(ll0, η)
    v = -amath_exp(η)
    return inla_logsum(ll0 + amath_log1p(-amath_exp(v)), v)
end

# The Taylor coefficients of log(aφ(ξ) + 1 - φ(ξ)) at ξ, R-INLA's formulas.
function inla_occupancy_taylor(::LogitLink, a, ξ)
    e = amath_exp(-ξ)
    t1, t2 = a + e, 1.0 + e
    c0 = amath_log(t1 / t2)
    c1 = ((a - 1.0) * e) / (t1 * t2)
    c2 = ((fma(e, e, -a) * (a - 1.0)) * e) / ((t1 * t2) * (t1 * t2))
    return c0, c1, c2
end
function inla_occupancy_taylor(::CloglogLink, a, ξ)
    t1 = amath_exp(ξ)
    t2 = amath_exp(-t1)
    c0 = amath_log(fma(1.0 - t2, a, t2))
    t3, t6 = amath_exp(ξ - t1), amath_exp(-t1)
    c1 = -(t3 * (a - 1.0)) / (fma(a, t6, -a) - t6)
    a2 = a * a
    t4, t8, t14, t19 = amath_exp(ξ - t1), amath_exp(fma(-t1, 2.0, ξ)), amath_exp(fma(ξ, 2.0, -t1)), amath_exp(-t1)
    d = fma(a, t19, -a) - t19
    s = fma(-t4, a2, a2 * t8)
    s = fma(-(a + a), t8, s)
    s = fma(t14, a2, s)
    s = fma(a, t4, s) + t8
    return c0, c1, fma(a, t14, -s) / (d * d)
end

function loglik_batch(ℓ::OccupancyLikelihood, y::MData, offset::Real, xs, θ, aux, numerics::INLACompat)
    ℓ.link isa Union{LogitLink, CloglogLink} || return [loglik(ℓ, y, offset + x, θ, aux) for x in xs]
    (eltype(xs) === Float64 && eltype(θ) === Float64 && offset isa Float64) ||
        return [loglik(ℓ, y, offset + x, θ, aux, numerics) for x in xs]
    obs = observed_responses(y)
    isempty(obs) && return zeros(length(xs))
    ll0 = inla_occupancy_detections(ℓ, y, θ)
    yzero = !any(j -> y.y[j] == 1, obs)
    logit = ℓ.link isa LogitLink
    a = amath_exp(ll0)
    xc = logit ? -0.5 * ll0 : amath_log(inla_lambert_w0((1.0 - a) / (a * amath_exp(1.0))) + 1.0)
    x0, x1 = 0.900 * xc, 0.999 * xc
    if maximum(xs) + offset <= x0
        yzero || return logit ? [ll0 - amath_log1p(amath_exp(-(x + offset))) for x in xs] :
                                [ll0 + amath_log1p(-amath_exp(-amath_exp(x + offset))) for x in xs]
        logit || return [inla_occupancy_cloglog_logsum(ll0, x + offset) for x in xs]
        return map(xs) do x
            e = amath_exp(x + offset)
            return ll0 + amath_log(1.0 / (1.0 + 1.0 / e) + 1.0 / ((1.0 + e) * a))
        end
    end
    yzero || return logit ? [ll0 + amath_log1p(rinla_inverse_link(ℓ.link, x + offset, (), (;)) - 1.0) for x in xs] :
                            [ll0 + amath_log1p(-amath_exp(-amath_exp(x + offset))) for x in xs]
    return map(xs) do x
        η = x + offset
        if η <= x0
            return logit ? inla_occupancy_logsum(ll0, rinla_inverse_link(ℓ.link, η, (), (;))) :
                   inla_occupancy_cloglog_logsum(ll0, η)
        end
        z = (η - x0) / (x1 - x0)
        ξ = x0 + ((x1 - x0) * z) / (1.0 + z)
        dx = η - ξ
        c0, c1, c2 = inla_occupancy_taylor(ℓ.link, a, ξ)
        return fma(fma(c2 * 0.5, dx, c1), dx, c0)
    end
end
loglik(ℓ::OccupancyLikelihood, y::MData, η::Float64, θ::AbstractVector{Float64}, aux, numerics::INLACompat) =
    only(loglik_batch(ℓ, y, 0.0, [η], θ, aux, numerics))
