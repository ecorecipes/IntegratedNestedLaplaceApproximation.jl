# Censored and truncated time-to-event responses (R-INLA's inla.surv and the
# generic *surv likelihood wrapper). Docs: docs/src/guide/family_parity.md.

"""
    SurvivalTime(time, event = 1; time2 = 0, truncation = 0, cure = Float64[])

A time-to-event response, as R-INLA's `inla.surv(time, event, time2,
truncation, cure)`. With `f`, `F` and `S = 1 - F` the density, distribution and
survival functions of the observation model, the likelihood contribution is:

| `event` | meaning                                              | contribution                  |
|:-------:|:-----------------------------------------------------|:------------------------------|
| 1       | failure at `time`                                    | `f(time)`                     |
| 0       | right-censored at `time`                             | `S(time)`                     |
| 2       | left-censored at `time`                              | `F(time)`                     |
| 3       | interval-censored in (`time`, `time2`]               | `F(time2) - F(time)`          |
| 4       | failure at `time`, known to be in (`truncation`, `time2`] | `f(time)/(F(time2) - F(truncation))` |

For events 0 to 3, left truncation at `truncation > 0` (entry into the study)
divides the contribution by `S(truncation)`.

Any continuous family takes these responses: `logpdf(d, y::SurvivalTime)` is
the contribution above, computed in log space from Distributions.jl's
`logpdf`, `logcdf` and `logccdf`. R-INLA works from the CDF clamped to
`[1.2e-10, 1 - 1.2e-10]`, whose differences lose their digits where `S` or
`F` is small, and are constant beyond the clamp; the package fixes this as
the fork does (R-INLA's
[`fix/126-survival-truncation-precision-loss`](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)):
under [`INLACompat`](@ref) the terms come, as in R-INLA with that fix, from
each family's log survival function, with the probability of an observed
interval given survival to its lower end bounded below at 1.2e-10, as
R-INLA bounds it.

`cure` holds covariates `z` of a cure fraction: the subject is cured (never
fails) with probability `p = logistic(zᵀβ)`, the coefficients `β` being
hyperparameters of the likelihood (`Likelihood(F; survival = true, cure = length(z))`,
which the front end sets up). As in R-INLA, a right-censored contribution
becomes `p + (1 - p) S` and every other contribution is multiplied by
`1 - p`, after any truncation (which therefore applies to the uncured only).

R-INLA computes no PIT values for survival responses (it reports 0). Here
they come from the CDF `G = (1 - p) F` of the time to the event: `G(time)`
for a failure, the midpoint of the range of `G` over the interval for a
censored response, and the conditional CDF for event 4 (see
[`likelihood_cdf`](@ref)).
"""
struct SurvivalTime
    time::Float64
    lower::Float64
    upper::Float64
    event::Int
    truncation::Float64
    cure::Vector{Float64}
end

function SurvivalTime(time::Real, event::Integer = 1; time2::Real = 0, truncation::Real = 0,
                      cure::AbstractVector{<:Real} = Float64[])
    event in 0:4 || throw(ArgumentError("event must be 0 (right-censored), 1 (failure), 2 (left-censored), " *
                                        "3 (interval-censored) or 4 (failure in an interval), got $event"))
    min(time, time2, truncation) >= 0 || throw(DomainError((time, time2, truncation), "times must be non-negative"))
    length(cure) <= 10 || throw(ArgumentError("R-INLA allows at most 10 cure covariates, got $(length(cure))"))
    t, lower, upper, trunc = 0.0, 0.0, 0.0, Float64(truncation)
    if event == 1
        t = time
        t >= trunc || throw(DomainError(time, "failure before the truncation time $truncation"))
    elseif event == 0
        lower = time
        lower >= trunc || throw(DomainError(time, "censoring before the truncation time $truncation"))
    elseif event == 2
        upper = time
        upper >= trunc || throw(DomainError(time, "censoring before the truncation time $truncation"))
    elseif event == 3
        lower, upper = time, time2
        trunc <= lower <= upper || throw(DomainError((time, time2), "need truncation ≤ time ≤ time2"))
    else
        t, lower, upper, trunc = time, truncation, time2, 0.0
        lower <= t <= upper || throw(DomainError((time, time2), "need truncation ≤ time ≤ time2"))
    end
    return SurvivalTime(t, lower, upper, event, trunc, Vector{Float64}(cure))
end

Base.:(==)(a::SurvivalTime, b::SurvivalTime) =
    all(getfield(a, k) == getfield(b, k) for k in fieldnames(SurvivalTime))
Base.hash(y::SurvivalTime, h::UInt) = hash((y.time, y.lower, y.upper, y.event, y.truncation, y.cure), h)

# Printed as in survival analysis: "2.5" failure, "2.5+" right- and "2.5-"
# left-censored, "(1.0, 2.5]" interval-censored, then any truncation time.
function Base.show(io::IO, y::SurvivalTime)
    e = y.event
    print(io, e == 1 ? "$(y.time)" : e == 0 ? "$(y.lower)+" : e == 2 ? "$(y.upper)-" :
              e == 3 ? "($(y.lower), $(y.upper)]" : "$(y.time) in ($(y.lower), $(y.upper)]")
    y.truncation > 0 && print(io, " | $(y.truncation)")
    isempty(y.cure) || print(io, " (cure covariates $(y.cure))")
end

"""
    ncure(y::SurvivalTime)

The number of cure covariates of a survival response.
"""
ncure(y::SurvivalTime) = length(y.cure)

# A survival response with cure covariates mixes the family's contribution
# with the cure probability p (loglikelihood_generic_surv in R-INLA).
loglik(ℓ::Likelihood, y::SurvivalTime, η, θ, aux) = survival_loglik(ℓ, y, η, θ, aux)
loglik(ℓ::Likelihood, y::SurvivalTime, η, θ, aux, numerics::Union{Nothing, Numerics}) =
    numerics isa INLACompat ? compat_survival_loglik(ℓ, y, η, θ, aux, numerics) : survival_loglik(ℓ, y, η, θ, aux)

function survival_loglik(ℓ, y::SurvivalTime, η, θ, aux)
    ll = logpdf(distribution(ℓ, η, θ, aux), y)
    isempty(y.cure) && return ll
    length(y.cure) == ncure(ℓ) ||
        throw(DimensionMismatch("the response has $(length(y.cure)) cure covariates, the likelihood $(ncure(ℓ)) coefficients"))
    s = dot(y.cure, cure_theta(ℓ, θ))
    log_p, log_1mp = -log1pexp(-s), -log1pexp(s)
    return y.event == 0 ? logaddexp(log_p, log_1mp + ll) : log_1mp + ll
end

# R-INLA's survival log-likelihood (loglikelihood_generic_surv), used under
# INLACompat, as its fork's fix 126 computes it
# (https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss):
# every censored and truncated term from the family's log survival function
# (compat_logccdf), bounded below at -floatmax(Float64) as the program bounds
# it (an infinite rate keeps the terms finite): an event log f(t) - log S(t0),
# a right-censored observation log S(t) - log S(t0), a left-censored one
# log(1 - S(t)/S(t0)), an interval log S(l) - log S(t0) + log(1 - S(u)/S(l)),
# and an event in a known interval log f(t) - log(S(l) - S(u)). log(1 - eᵈ)
# takes libamath's log(-expm1(d)) for d > -log 2, else log1p(-exp(d)), with
# the probability bounded below at ε = 0.001·FLT_EPSILON, as R-INLA bounds
# its intervals' probabilities. The cure probability is 1/(1 + exp(-Σ zₖβₖ)),
# clamped to [ε, 1 - ε]; R-INLA's log(x) is log1p(x - 1).
function compat_survival_loglik(ℓ, y::SurvivalTime, η, θ, aux, numerics::INLACompat)
    d = distribution(ℓ, η, θ, aux, numerics)
    ε = 0.001 * Float64(eps(Float32))
    logp(x) = amath_log1p(x - 1.0)
    logS(t) = c_fmax(compat_logccdf(d, t), -floatmax(Float64))
    log1mexp_ε(x) = x > -LOG_TWO ? amath_log(c_fmax(-amath_expm1(x), ε)) : amath_log1p(-amath_exp(x))
    lS_trunc = y.truncation > 0 ? logS(y.truncation) : 0.0
    lS_lower() = y.lower != 0 ? logS(y.lower) : 0.0
    lS_upper() = isinf(y.upper) ? -Inf : logS(y.upper)
    cured = !isempty(y.cure)
    if cured
        length(y.cure) == ncure(ℓ) ||
            throw(DimensionMismatch("the response has $(length(y.cure)) cure covariates, the likelihood $(ncure(ℓ)) coefficients"))
        β = cure_theta(ℓ, θ)
        s = 0.0
        for k in eachindex(y.cure)
            s = fma(y.cure[k], β[k], s)
        end
        p = clamp(1.0 / (1.0 + amath_exp(-s)), ε, 1 - ε)
    end
    e = y.event
    if e == 1
        lf = logpdf(d, y.time)
        y.truncation > 0 && (lf -= lS_trunc)
        return cured ? logp(1 - p) + lf : lf
    elseif e == 0
        lS = lS_lower() - lS_trunc
        cured || return lS
        A, B = logp(p), logp(1 - p) + lS
        return max(A, B) + amath_log1p(amath_exp(-abs(B - A)))
    elseif e == 2
        lprob = log1mexp_ε(lS_upper() - lS_trunc)
        return cured ? logp(1 - p) + lprob : lprob
    elseif e == 3
        lS_l = lS_lower()
        lprob = (lS_l - lS_trunc) + log1mexp_ε(lS_upper() - lS_l)
        return cured ? logp(1 - p) + lprob : lprob
    end
    lS_l = lS_lower()
    lprob = lS_l + log1mexp_ε(lS_upper() - lS_l)
    return (cured ? logp(1 - p) + logpdf(d, y.time) : logpdf(d, y.time)) - lprob
end

"""
    compat_logccdf(d, t)

`log S(t) = log P(X > t)` of a survival family's distribution as R-INLA's
fork computes it for its censored and truncated observations
(`logsurvival_<family>`, fix 126:
https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss),
under [`INLACompat`](@ref): minus the cumulative hazard for the exponential,
Weibull and Gompertz families, `-log1p(1/w)` for the log-logistic CDF
`1/(1 + w)`, and Rmath's log upper tails for the gamma families
(`pgamma`), fmri (`pnchisq`) and the log-normal (`pnorm`, fix 127:
https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf).
Other distributions take their `logccdf`.
"""
compat_logccdf(d::UnivariateDistribution, t) = survival_logccdf(d, t)

survival_cdf(d::UnivariateDistribution, x) = cdf(d, x)
survival_cdf(d::Gamma{<:ForwardDiff.Dual}, x) = exp(survival_logcdf(d, x))

"""
    likelihood_cdf(ℓ, y::SurvivalTime, η, θ, aux, numerics)

The PIT value of a survival response, from the CDF `G(t) = (1 - p) F(t)` of
the time to the event, with `F` that of the observation model (truncated as
for the log-likelihood, see [`SurvivalTime`](@ref)) and `p` the cure
probability (0 without a cure fraction): `G(t)` for a failure at `t`, and
for a censored response the midpoint of the range of `G` over its interval
(`(G(t) + 1)/2` when right-censored at `t`), as R-INLA's PIT values of
censored counts. A failure known to lie in an interval takes the PIT of its
conditional distribution there. R-INLA computes no PIT values for survival
responses (it reports 0).
"""
likelihood_cdf(ℓ::Likelihood, y::SurvivalTime, η, θ, aux, numerics::Numerics) =
    survival_pit(ℓ, y, η, θ, aux, numerics)

function survival_pit(ℓ, y::SurvivalTime, η, θ, aux, numerics::Numerics)
    d = distribution(ℓ, η, θ, aux, numerics)
    F(t) = t <= minimum(d) ? zero(float(η)) : isinf(t) ? one(float(η)) : survival_cdf(d, t)
    if y.event == 4
        Fl, Fu = F(y.lower), F(y.upper)
        return (F(y.time) - Fl) / (Fu - Fl)
    end
    Ft = y.truncation > 0 ? F(y.truncation) : zero(float(η))
    p = isempty(y.cure) ? zero(float(η)) : logistic(dot(y.cure, cure_theta(ℓ, θ)))
    G(t) = (1 - p) * (F(t) - Ft) / (1 - Ft)
    y.event == 1 && return G(y.time)
    y.event == 0 && return (G(y.lower) + 1) / 2
    y.event == 2 && return G(y.upper) / 2
    return (G(y.lower) + G(y.upper)) / 2
end

function Distributions.logpdf(d::ContinuousUnivariateDistribution, y::SurvivalTime)
    e = y.event
    if e == 1 || e == 4
        ll = logpdf(d, y.time)
        e == 4 && return ll - log_probability_between(d, y.lower, y.upper)
    elseif e == 0
        ll = y.lower <= minimum(d) ? zero(logpdf(d, y.lower)) : survival_logccdf(d, y.lower)
    elseif e == 2
        ll = log_probability_between(d, y.truncation, y.upper)
    else
        ll = log_probability_between(d, y.lower, y.upper)
    end
    return y.truncation > 0 ? ll - survival_logccdf(d, y.truncation) : ll
end

Distributions.insupport(d::ContinuousUnivariateDistribution, y::SurvivalTime) =
    y.event in (1, 4) ? insupport(d, y.time) : true

"""
    log_probability_between(d, a, b)

`log P(a < X ≤ b)` for `X ~ d`, from whichever tail keeps full precision.
A tail of probability 0 (`a` below the support of a distribution that does
not know its support) is dropped rather than subtracted, so that derivatives
stay finite.
"""
function log_probability_between(d::UnivariateDistribution, a::Real, b::Real)
    a <= minimum(d) && return isinf(b) ? zero(logpdf(d, b)) : survival_logcdf(d, b)
    isinf(b) && return survival_logccdf(d, a)
    lFb = survival_logcdf(d, b)
    if lFb < -log(2)
        lFa = survival_logcdf(d, a)
        return isinf(lFa) ? lFb : lFb + log1mexp(lFa - lFb)
    end
    lSa = survival_logccdf(d, a)
    lSb = survival_logccdf(d, b)
    return isinf(lSb) ? lSa : lSa + log1mexp(lSb - lSa)
end

# Distributions.jl's gamma CDF (Rmath, or SpecialFunctions' gamma_inc) does
# not take dual numbers, so automatic differentiation uses the generic
# incomplete gamma function below.
survival_logcdf(d::UnivariateDistribution, x) = logcdf(d, x)
survival_logccdf(d::UnivariateDistribution, x) = logccdf(d, x)
survival_logcdf(d::Gamma{<:ForwardDiff.Dual}, x) = first(log_incomplete_gamma(shape(d), x / scale(d)))
survival_logccdf(d::Gamma{<:ForwardDiff.Dual}, x) = last(log_incomplete_gamma(shape(d), x / scale(d)))

primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))
primal(x::Real) = x

"""
    log_incomplete_gamma(a, x)

`(log P(a, x), log Q(a, x))` for the regularised lower and upper incomplete
gamma functions `P = γ(a, x)/Γ(a)` and `Q = 1 - P`: the power series of `P`
for `x < a + 1`, otherwise the continued fraction of `Q` (modified Lentz).
Written for any number type, so that it differentiates by ForwardDiff in
both arguments. The iterations run a few terms past convergence of the value
so that derivatives converge too.
"""
function log_incomplete_gamma(a, x)
    T = promote_type(typeof(a), typeof(x))
    x <= 0 && return (T(-Inf), zero(T))
    prefactor = a * log(x) - x - loggamma(a)            # log(xᵃ e⁻ˣ / Γ(a))
    extra = 0
    if x < a + 1
        term = sum = one(T) / a
        for n in 1:10_000
            term *= x / (a + n)
            sum += term
            abs(primal(term)) < eps() * abs(primal(sum)) && (extra += 1) >= 4 && break
        end
        logP = prefactor + log(sum)
        return (logP, log1mexp(logP))
    end
    tiny = floatmin(Float64)
    b = x + 1 - a
    c = one(T) / tiny
    d = 1 / b
    h = d
    for i in 1:10_000
        an = -i * (i - a)
        b += 2
        d = an * d + b
        abs(primal(d)) < tiny && (d = tiny + zero(d))
        c = b + an / c
        abs(primal(c)) < tiny && (c = tiny + zero(c))
        d = 1 / d
        δ = d * c
        h *= δ
        abs(primal(δ) - 1) < eps() && (extra += 1) >= 4 && break
    end
    logQ = prefactor + log(h)
    return (log1mexp(logQ), logQ)
end
