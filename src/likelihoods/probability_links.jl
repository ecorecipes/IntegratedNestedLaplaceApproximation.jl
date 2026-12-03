# Links for probabilities with hyperparameters or a shape: R-INLA's sslogit,
# powerlogit, sn, gevit, cgevit and loga links. Each computes (log p, log(1 - p))
# exactly; under INLACompat R-INLA's own evaluation (its spline tables and
# arithmetic) is used instead (inla_link_tables.jl).
# Docs: docs/src/guide/family_parity.md.

"""
    ProbabilityLink

A [`ParameterisedLink`](@ref) for a probability `p` that computes
`(log p, log(1 - p))` directly ([`link_log_probabilities`](@ref)), so that both
stay accurate far into the tails.
"""
abstract type ProbabilityLink <: ParameterisedLink end

"""
    link_log_probabilities(link, η, θ, aux)

`(log p, log(1 - p))` for the probability `p` a [`ProbabilityLink`](@ref)
gives the linear predictor `η`, with the link's hyperparameters `θ`
(internal scale).
"""
function link_log_probabilities end

link_probabilities(link::ProbabilityLink, η, θ, aux) = map(exp, link_log_probabilities(link, η, θ, aux))
inverse_link(link::ProbabilityLink, η, θ, aux) = exp(first(link_log_probabilities(link, η, θ, aux)))
function link_logit(link::ProbabilityLink, η, θ, aux)
    logp, log1mp = link_log_probabilities(link, η, θ, aux)
    return logp - log1mp
end

# log |dp/dη| of a fitted value, as log p + log |d log p/dη| so that it stays
# finite where p underflows.
function map_log_derivative(m::LikelihoodInverseLink{<:Likelihood{<:Any, <:ProbabilityLink}}, η)
    θ = link_theta(m.likelihood, m.θ)
    logp(e) = first(link_log_probabilities(m.likelihood.link, e, θ, m.aux))
    return logp(η) + log(abs(ForwardDiff.derivative(logp, η)))
end

# An intercept given as a probability; `false`, or a non-finite initial value
# as in R-INLA (`initial = Inf`), removes it and fixes the hyperparameter.
function link_intercept(default::Hyperparameter, spec)
    h = spec === false ? override(default, (initial = Inf, fixed = true)) : override(default, spec)
    isfinite(h.initial) && return h
    return Hyperparameter(h.name, h.transform, h.prior, h.initial, true, h.user_name)
end

# R-INLA's logitbeta(a, b) prior: logit(p) for p ~ Beta(a, b).
logit_beta_prior(a, b) = UserScalePrior(Beta(Float64(a), Float64(b)), LogitTransform())

"""
    SSLogitLink(; sensitivity = nothing, specificity = nothing)

R-INLA's `sslogit` link, the logit link of an imperfect test: an event of
probability `π = logistic(η)` is detected with probability (sensitivity)
`s = logistic(θ₁)` and its absence with probability (specificity)
`t = logistic(θ₂)`, so that

    p = s π + (1 - t)(1 - π),    1 - p = (1 - s) π + t (1 - π).

Both hyperparameters have R-INLA's prior `logitbeta(10, 5)` (logit of a
Beta(10, 5) probability, here `UserScalePrior(Beta(10, 5), LogitTransform())`)
and initial value 1; `sensitivity` and `specificity` change them as
[`override`](@ref) does. The link decreases in `η` when `s + t < 1`. R-INLA
allows it for the binomial family (and marks it "disabled": it must be enabled
with `assign("enable.model.link.sslogit", TRUE, envir = inla.get.inlaEnv())`).
"""
struct SSLogitLink <: ProbabilityLink
    sensitivity::Hyperparameter
    specificity::Hyperparameter
end

function SSLogitLink(; sensitivity = nothing, specificity = nothing)
    prior = logit_beta_prior(10, 5)
    sens = Hyperparameter("Link sslogit sensitivity_intern", LogitTransform(), prior, 1.0;
                          user_name = "Link sslogit sensitivity")
    spec = Hyperparameter("Link sslogit specificity_intern", LogitTransform(), prior, 1.0;
                          user_name = "Link sslogit specificity")
    return SSLogitLink(override(sens, sensitivity), override(spec, specificity))
end

link_hyperparameters(l::SSLogitLink) = [l.sensitivity, l.specificity]
link_hyperparameter_count(::SSLogitLink) = 2

function link_log_probabilities(::SSLogitLink, η, θ, aux)
    logπ, log1mπ = -log1pexp(-η), -log1pexp(η)
    return (logaddexp(logπ - log1pexp(-θ[1]), log1mπ - log1pexp(θ[2])),
            logaddexp(logπ - log1pexp(θ[1]), log1mπ - log1pexp(-θ[2])))
end

# s + t > 1, i.e. θ₁ + θ₂ > 0: the link increases in η.
map_increasing(m::LikelihoodInverseLink{<:Likelihood{<:Any, SSLogitLink}}) = sum(link_theta(m.likelihood, m.θ)) > 0

"""
    CDFLink

A [`ProbabilityLink`](@ref) `p = F(η + c)` for a distribution function `F`
with a shape hyperparameter `θ₁`, standardised so that `η` is on a fixed
scale, and an intercept `c = F⁻¹(p₀)` given by its probability
`p₀ = logistic(θ₂)`, the value of `p` at `η = 0` (R-INLA's sn, powerlogit,
gevit and cgevit links). The intercept takes the place of the model's
intercept, which should then be left out of the formula. `intercept = false`
(R-INLA: initial value `Inf`) removes it, i.e. `c = 0`.
"""
abstract type CDFLink <: ProbabilityLink end

link_hyperparameters(l::CDFLink) = [l.shape, l.intercept]
link_hyperparameter_count(::CDFLink) = 2

"""
    PowerLogitLink(; power = nothing, intercept = nothing)

R-INLA's `powerlogit` link: `F(x) = logistic(x)^β` (`β = exp(θ₁)`, the CDF of
a type I generalised logistic distribution), standardised to mean 0 and
variance 1, with the intercept a probability (see [`CDFLink`](@ref)). With
`m = ψ(β) - ψ(1)` and `s² = ψ′(β) + π²/6` its mean and variance,

    p = logistic(x₀ + s η)^β,    x₀ = -log(p₀^(-1/β) - 1),

or `x₀ = m` without the intercept. R-INLA's priors are normal (mean 0,
precision 10) on `θ₁ = log β` (initial value 0.00123456789) and
`logitbeta(1, 1)` on `θ₂` (initial value 0); `power` and `intercept` change
them as [`override`](@ref) does (`intercept = false` removes it). R-INLA
interpolates a 272-point table of `F`, as [`INLACompat`](@ref) does. It
standardises the table with moments computed from it by the trapezoidal
rule, which misses the jump of `1[x > 0] - F` at 0, so that its estimate
of the sd is off by 0.2–0.3% for `β` in (0.2, 3) and by 43% at `β = 10`
(inlaprog/src/pc-powerlink.c, `map_inv_powerlink_core`), a bug: both
numerics standardise with the exact `m` and `s`. R-INLA allows the link for
the binomial family.
"""
struct PowerLogitLink <: CDFLink
    shape::Hyperparameter
    intercept::Hyperparameter
end

function PowerLogitLink(; power = nothing, intercept = nothing)
    β = Hyperparameter("Link power_logit power.intern", LogTransform(), GaussianPrior(0.0, 10.0), 0.00123456789;
                       user_name = "Link power_logit power")
    p0 = Hyperparameter("Link power_logit intercept_intern", LogitTransform(), logit_beta_prior(1, 1), 0.0;
                        user_name = "Link power_logit intercept")
    return PowerLogitLink(override(β, power), link_intercept(p0, intercept))
end

# The mean ψ(β) - ψ(1) and sd √(ψ′(β) + π²/6) of the distribution F = logistic^β.
powerlogit_moments(β) = (digamma(β) + MathConstants.eulergamma, sqrt(trigamma(β) + π^2 / 6))

function link_log_probabilities(::PowerLogitLink, η, θ, aux)
    β = exp(θ[1])
    m, s = powerlogit_moments(β)
    x0 = isfinite(θ[2]) ? -log(expm1(log1pexp(-θ[2]) / β)) : m
    logp = -β * log1pexp(-(x0 + s * η))
    return (logp, log1mexp(logp))
end

"""
    SkewNormalLink(; skewness = nothing, intercept = nothing)

R-INLA's `sn` link: `F` is the CDF of the skew-normal distribution with
skewness `γ = 0.988 (2 logistic(θ₁) - 1)`, standardised to mean 0 and
variance 1, with the intercept a probability (see [`CDFLink`](@ref)); with
skewness 0 it is the probit link (`c = Φ⁻¹(p₀)`). With shape `a`
([`skewnormal_shape`](@ref)), `δ = a/√(1 + a²)`, `ω = (1 - 2δ²/π)^{-1/2}` and
`ξ = -ωδ√(2/π)`,

    p = F₀((η + c - ξ)/ω; a),    F₀(z; a) = Φ(z) - 2T(z, a),

with `T` Owen's function; here the smaller tail of `F₀` is integrated
numerically, so that `p` and `1 - p` keep full relative accuracy. R-INLA's
priors are [`PCSkewNormal`](@ref)`(10)` on `θ₁` (initial value
0.00123456789) and [`LinkSNIntercept`](@ref)`(0, 0)` on `θ₂` (initial
value 0); `skewness` and `intercept` change them as [`override`](@ref) does
(`intercept = false` removes it). R-INLA interpolates a table of `F`
(the density on a grid of step 0.02 on [-10, 10], summed by the trapezoidal
rule, accurate to about 10⁻⁵), as [`INLACompat`](@ref) does. R-INLA allows
it for the binomial-type families.
"""
struct SkewNormalLink <: CDFLink
    shape::Hyperparameter
    intercept::Hyperparameter
end

function SkewNormalLink(; skewness = nothing, intercept = nothing)
    γ = Hyperparameter("Link sn skew", ScaledCorrelationTransform(SN_SKEW_MAX), PCSkewNormal(10.0), 0.00123456789;
                       user_name = "Link sn skew")
    p0 = Hyperparameter("Link sn intercept", LogitTransform(), LinkSNIntercept(0.0, 0.0), 0.0;
                        user_name = "Link sn intercept")
    return SkewNormalLink(override(γ, skewness), link_intercept(p0, intercept))
end

function link_log_probabilities(::SkewNormalLink, η, θ, aux)
    a = skewnormal_shape(to_user(RangeTransform(-SN_SKEW_MAX, SN_SKEW_MAX), θ[1]))
    _, ω, ξ = standard_skewnormal(a)
    z0 = isfinite(θ[2]) ? skewnormal_quantile(a, -log1pexp(-θ[2]), -log1pexp(θ[2])) : -ξ / ω
    return skewnormal_log_tails(η / ω + z0, a)
end

const LOG_TWO = log(2.0)

# log 2φ(z)Φ(az), the density of the skew-normal SN(0, 1, a).
skewnormal_logpdf0(z, a) = LOG_TWO + logpdf(Normal(), z) + logcdf(Normal(), a * z)

# Three-point Gauss–Legendre rule on [0, 1].
const GAUSS_LEGENDRE_3 = ((0.5 - sqrt(15.0) / 10, 5 / 18), (0.5, 8 / 18), (0.5 + sqrt(15.0) / 10, 5 / 18))

"""
    skewnormal_log_tails(z, a)

`(log P(Z ≤ z), log P(Z > z))` for `Z ~ SN(0, 1, a)`, with density
`2φ(z)Φ(az)`. The smaller tail is integrated by adaptive Gauss–Kronrod
quadrature (of the density relative to its value at `z`, so that it does not
underflow) and the other is its complement. For dual numbers the derivatives
come from the density and `∂F/∂a = -exp(-z²(1 + a²)/2)/(π(1 + a²))`, by
Taylor's theorem with the integral remainder, which three-point
Gauss–Legendre integrates exactly to fifth order.
"""
function skewnormal_log_tails(z::Float64, a::Float64)
    a < 0 && return reverse(skewnormal_log_tails(-z, -a))
    if z <= 0
        lp = skewnormal_tail(z, a, -1)
        return (lp, log1mexp(lp))
    end
    lq = skewnormal_tail(z, a, 1)
    lq < -LOG_TWO && return (log1mexp(lq), lq)
    return (skewnormal_tail(z, a, -1), lq)
end

function skewnormal_log_tails(z, a)
    z0, a0 = Float64(primal(z)), Float64(primal(a))
    lp0, lq0 = skewnormal_log_tails(z0, a0)
    Δz, Δa = z - z0, a - a0
    dp = dq = zero(Δz * Δa)
    for (s, w) in GAUSS_LEGENDRE_3
        zs, as = z0 + s * Δz, a0 + s * Δa
        lf = skewnormal_logpdf0(zs, as)
        lg = -zs^2 * (1 + as^2) / 2 - log(π * (1 + as^2))
        dp += w * (exp(lf - lp0) * Δz - exp(lg - lp0) * Δa)
        dq -= w * (exp(lf - lq0) * Δz - exp(lg - lq0) * Δa)
    end
    return (lp0 + log1p(dp), lq0 + log1p(dq))
end

# log of the lower (side = -1) or upper (side = 1) tail of SN(0, 1, a) at z,
# as ∫₀^S r(s) ds with r(s) the density at z + side·s relative to its value
# at z. log r is concave with curvature at most -1, so log r(s) ≤ -κs - s²/2
# for its slope -κ at 0, and S makes that -46. (A tolerance much below
# 10⁻¹² is beyond the quadrature's rounding and makes it subdivide without end.)
function skewnormal_tail(z::Float64, a::Float64, side::Int)
    l0 = skewnormal_logpdf0(z, a)
    κ = side * (z - a * exp(logpdf(Normal(), a * z) - logcdf(Normal(), a * z)))
    S = -κ + sqrt(κ^2 + 92)
    integral, _ = quadgk(s -> exp(skewnormal_logpdf0(z + side * s, a) - l0), 0.0, S; rtol = 1e-12, maxevals = 10^4)
    return l0 + log(integral)
end

# The standardised quantile z with log P(Z ≤ z) = lp and log P(Z > z) = lq.
const SN_QUANTILE_CACHE = Dict{NTuple{3, Float64}, Float64}()
const SN_QUANTILE_LOCK = ReentrantLock()

function skewnormal_quantile(a::Float64, lp::Float64, lq::Float64)
    key = (a, lp, lq)
    z = lock(SN_QUANTILE_LOCK) do
        get(SN_QUANTILE_CACHE, key, NaN)
    end
    isnan(z) || return z
    z = skewnormal_quantile_search(a, lp, lq)
    lock(SN_QUANTILE_LOCK) do
        length(SN_QUANTILE_CACHE) > 4096 && empty!(SN_QUANTILE_CACHE)
        SN_QUANTILE_CACHE[key] = z
    end
    return z
end

function skewnormal_quantile(a, lp, lq)
    z0 = skewnormal_quantile(Float64(primal(a)), Float64(primal(lp)), Float64(primal(lq)))
    lower = primal(lp) <= primal(lq)
    G(z) = lower ? first(skewnormal_log_tails(z, a)) - lp : lq - last(skewnormal_log_tails(z, a))
    dG(z) = (t = skewnormal_log_tails(z, a); exp(skewnormal_logpdf0(z, a) - (lower ? t[1] : t[2])))
    return refine_root(G, dG, z0, typeof(one(a) * one(lp) * one(lq)))
end

# Safeguarded Newton on the log of the smaller tail, which is concave in z
# (the skew-normal density is log-concave), started from the normal quantile.
function skewnormal_quantile_search(a::Float64, lp::Float64, lq::Float64)
    lower = lp <= lq
    function g(z)
        t = skewnormal_log_tails(z, a)
        logtail = lower ? t[1] : t[2]
        return (lower ? logtail - lp : lq - logtail, exp(skewnormal_logpdf0(z, a) - logtail))
    end
    lo, hi = -Inf, Inf
    z = lower ? invlogcdf(Normal(), lp) : invlogccdf(Normal(), lq)
    for _ in 1:200
        gz, dgz = g(z)
        gz == 0 && return z
        gz < 0 ? (lo = z) : (hi = z)
        znew = z - gz / dgz
        if !(isfinite(znew) && lo < znew < hi)
            znew = isfinite(lo) && isfinite(hi) ? (lo + hi) / 2 : z + (gz < 0 ? 1.0 : -1.0)
        end
        abs(znew - z) <= 4 * eps(max(1.0, abs(z))) && return znew
        z = znew
    end
    return z
end

"""
    GEVitLink(; tail = nothing, intercept = nothing)

R-INLA's `gevit` link: `F` is the generalised extreme value CDF with tail
`ξ`, standardised to median 0 and interquartile range 1,

    F(x) = exp(-t(x)),    t(x) = (ℓ₀ + ℓ₃x)^(-1/ξ),

with `ℓ₀ = (log 2)^(-ξ)` and `ℓ₃ = (log(4/3))^(-ξ) - (log 4)^(-ξ)` (the
Gumbel distribution at `ξ = 0`), and the intercept a probability (see
[`CDFLink`](@ref)): `p = F(η + c)`, `c = F⁻¹(p₀)`. As in R-INLA, `η + c` is
clamped to `[F⁻¹(10⁻¹²), F⁻¹(1 - 10⁻¹²)]`, which keeps `p` away from the
ends of a bounded support. `ξ = low + (high - low) logistic(θ₁)` on the
interval of its prior, R-INLA's [`PCEgpTail`](@ref)`(5, -0.5, 0.5)` (initial
value 0.1); `p₀ = logistic(θ₂)` has a normal prior (mean 0, precision 1;
initial value 0). `tail` and `intercept` change them as [`override`](@ref)
does (`intercept = false` removes it). R-INLA keeps `|ξ| ≥ 10⁻⁸` and
evaluates `t` directly, which loses about `log10(1/|ξ|)` digits near
`ξ = 0`; here `t` is computed stably for any `ξ`. R-INLA allows it for the
binomial family.
"""
struct GEVitLink <: CDFLink
    shape::Hyperparameter
    intercept::Hyperparameter
end

"""
    CGEVitLink(; tail = nothing, intercept = nothing)

R-INLA's `cgevit` link, the complement of [`GEVitLink`](@ref):
`p = 1 - F(η + c)` with `c = F⁻¹(1 - p₀)` (so that `p = p₀` at `η = 0`),
which decreases in `η`. Its tail has R-INLA's prior
[`PCGevTail`](@ref)`(7, 0, 0.5)` (initial value -3), so `ξ ∈ (0, 0.5)`; the
rest is as for `GEVitLink`. R-INLA's fitted values have their 0.025 and 0.975
quantiles the wrong way round: its link reports -1 for "increasing"
(link-gevit.c), which the output code takes as true (inla-output.c), so they
are not swapped for the decreasing link. Both numerics swap them.
"""
struct CGEVitLink <: CDFLink
    shape::Hyperparameter
    intercept::Hyperparameter
end

function GEVitLink(; tail = nothing, intercept = nothing)
    ξ = Hyperparameter("Link gev tail_intern", RangeTransform(-0.5, 0.5), PCEgpTail(5.0, -0.5, 0.5), 0.1;
                       user_name = "Link gev tail")
    p0 = Hyperparameter("gev p0_intern", LogitTransform(), GaussianPrior(0.0, 1.0), 0.0; user_name = "gev p0")
    return GEVitLink(with_prior_transform(override(ξ, tail)), link_intercept(p0, intercept))
end

function CGEVitLink(; tail = nothing, intercept = nothing)
    ξ = Hyperparameter("Link cgev tail_intern", RangeTransform(0.0, 0.5), PCGevTail(7.0, 0.0, 0.5), -3.0;
                       user_name = "Link cgev tail")
    p0 = Hyperparameter("cgev p0_intern", LogitTransform(), GaussianPrior(0.0, 1.0), 0.0; user_name = "cgev p0")
    return CGEVitLink(with_prior_transform(override(ξ, tail)), link_intercept(p0, intercept))
end

increasing_link(::CGEVitLink) = false

# log log(1/q) of the quantile levels q of F's lower, median and upper quartiles.
const GEV_LOG_LOG2 = log(log(2.0))
const GEV_D21 = log(-log(0.75)) - GEV_LOG_LOG2
const GEV_D32 = log(log(4.0)) - log(-log(0.75))
# w = log(-log q) at the clamping levels q = 10⁻¹² and 1 - 10⁻¹².
const GEV_W_LOW = log(-log(1.0e-12))
const GEV_W_HIGH = log(-log1p(-1.0e-12))

# expm1(x)/x and log1p(u)/u, with their series near 0.
exprel(x) = abs(primal(x)) < 1.0e-4 ? evalpoly(x, (1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720)) : expm1(x) / x
log1prel(u) = abs(primal(u)) < 1.0e-4 ? evalpoly(u, (1.0, -1 / 2, 1 / 3, -1 / 4, 1 / 5, -1 / 6)) : log1p(u) / u

# ℓ₃/(ξℓ₀), smooth through ξ = 0 (where it is log(log 4) - log(log(4/3))).
gev_slope(ξ) = GEV_D32 * exp(-ξ * GEV_D21) * exprel(-ξ * GEV_D32)

# (log F(x), log(1 - F(x))): log t = log log 2 - x k log1p(ξ k x)/(ξ k x), k = gev_slope(ξ).
function gev_log_tails(ξ, x)
    k = gev_slope(ξ)
    u = ξ * k * x
    if u <= -1                                         # beyond the end of the support
        return ξ > 0 ? (oftype(u, -Inf), zero(u)) : (zero(u), oftype(u, -Inf))
    end
    t = exp(GEV_LOG_LOG2 - k * x * log1prel(u))
    return (-t, log1mexp(-t))
end

# F⁻¹ at the level q with w = log(-log q).
gev_quantile(ξ, w) = (GEV_LOG_LOG2 - w) * exprel(ξ * (GEV_LOG_LOG2 - w)) / gev_slope(ξ)

# ξ and the argument η + c of F, clamped.
function gev_link_argument(link::Union{GEVitLink, CGEVitLink}, η, θ)
    ξ = to_user(link.shape.transform, θ[1])
    # w = log(-log q) for q = p₀ (gevit) or 1 - p₀ (cgevit), p₀ = logistic(θ₂)
    c = isfinite(θ[2]) ? gev_quantile(ξ, log(log1pexp(link isa CGEVitLink ? θ[2] : -θ[2]))) : zero(ξ)
    return ξ, clamp(η + c, gev_quantile(ξ, GEV_W_LOW), gev_quantile(ξ, GEV_W_HIGH))
end

function link_log_probabilities(link::Union{GEVitLink, CGEVitLink}, η, θ, aux)
    ξ, x = gev_link_argument(link, η, θ)
    logF, log1mF = gev_log_tails(ξ, x)
    return link isa CGEVitLink ? (log1mF, logF) : (logF, log1mF)
end

# log |dp/dη| of a fitted value: the log density of F at the clamped argument
# (as R-INLA, which does not set it to 0 beyond the bounds).
function gev_link_log_derivative(link::Union{GEVitLink, CGEVitLink}, η, θ)
    ξ, x = gev_link_argument(link, η, θ)
    logF(t) = first(gev_log_tails(ξ, t))
    return logF(x) + log(abs(ForwardDiff.derivative(logF, x)))
end

map_log_derivative(m::LikelihoodInverseLink{<:Likelihood{<:Any, <:Union{GEVitLink, CGEVitLink}}}, η) =
    gev_link_log_derivative(m.likelihood.link, η, link_theta(m.likelihood, m.θ))

"""
    LogaLink(a)

R-INLA's `loga` link (`control.link = list(model = "loga", a = a)`,
`0 < a ≤ 1`): `η = log(p/(1 - p)^a)`, the logit link for `a = 1` and close
to the log link for small `a`. With `u = logit(p)` this is
`η = u - (1 - a) log(1 + exp(u))`, which is solved for `u` by Newton's
method (derivatives by the implicit function theorem). R-INLA interpolates
a table of `η(u)` on `[-25, 50]` (step 0.02 for `|u| < 3`, 0.1 beyond),
as [`INLACompat`](@ref) does. R-INLA allows it for most families of
probabilities (binomial-type, beta, Gaussian, ...).
"""
struct LogaLink <: ProbabilityLink
    a::Float64
    function LogaLink(a::Real)
        0 < a <= 1 || throw(DomainError(a, "the loga link needs 0 < a ≤ 1"))
        return new(Float64(a))
    end
end

function link_log_probabilities(link::LogaLink, η, θ, aux)
    u = loga_logit(link.a, η)
    return (-log1pexp(-u), -log1pexp(u))
end

# u = logit(p) solving u - (1 - a) log1pexp(u) = η: concave and increasing in
# u, so Newton's method from u = η (left of the root) climbs monotonically.
function loga_logit(a::Float64, η::Float64)
    a == 1 && return η
    u = η
    for _ in 1:100
        step = (u - (1 - a) * log1pexp(u) - η) / (1 - (1 - a) * logistic(u))
        u -= step
        abs(step) <= 2 * eps(max(1.0, abs(u))) && break
    end
    return u
end

function loga_logit(a::Float64, η)
    G(u) = u - (1 - a) * log1pexp(u) - η
    dG(u) = 1 - (1 - a) * logistic(u)
    return refine_root(G, dG, loga_logit(a, Float64(primal(η))), typeof(η))
end
