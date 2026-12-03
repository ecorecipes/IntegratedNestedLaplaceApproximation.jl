# R-INLA's `fl` family: log-likelihood terms of a fixed form in the linear
# predictor, with coefficients given per observation. Docs:
# docs/src/guide/family_parity.md.

"""
    FancyLikelihood

R-INLA's `fl` ("fancy likelihood"), not a likelihood of data but terms of a
fixed form in the linear predictor `η` (identity link), to add terms that
rewriting a model leaves out:

    c₁ + c₂η - ½c₃(c₄ - η)² - c₅ exp(c₆ + c₇η) - c₈ log((exp(c₉η) - 1)/(sign(c₉) η)),

with coefficients `c₁, …, c₉` per observation, given as its [`MData`](@ref)
response (`mdata(C)` for a 9-column matrix `C`, R-INLA's `inla.mdata(C)`);
a response whose coefficients are all missing is a prediction. The family
has no hyperparameters. As in R-INLA, these observations are left out of
the model criteria (DIC, WAIC, CPO, PO), and their curvature is not clamped
by `cmin`. For instance, Poisson counts `y` with linear predictor `η`:

    df.C = mdata(hcat(-logfactorial.(y), y, 0, 0, 1, 0, 1, 0, 0))
    inla(@inlaformula(C ~ 1 + x), df; family = FancyLikelihood)

At `η = 0` the last term is its limit `log|c₉|`. R-INLA moves `η` to
`2⁻⁵²` there in the denominator only (`PUSH_AWAY`), so that the term is
infinite, a bug; [`INLACompat`](@ref) moves it in both.
"""
abstract type FancyLikelihood <: ContinuousUnivariateDistribution end

struct FancyLikelihoodFamily <: BuiltinFamily end

builtin_family(::Type{FancyLikelihood}; kwargs...) = (FancyLikelihoodFamily(), kwargs)
family_name(::FancyLikelihoodFamily) = "fl"
has_family_cdf(::FancyLikelihoodFamily) = false
in_criteria(::Likelihood{FancyLikelihoodFamily}) = false
# R-INLA expands these terms without clamping their curvature (cmin = NULL).
clamped_curvature(::FancyLikelihoodFamily) = false

# log((exp(u) - 1)/u), accurate at u = 0 and for large |u|.
function log_expm1_ratio(u)
    abs(u) < 1e-4 && return u * (1 / 2 + u / 24)
    return u > 0 ? u + log1mexp(-u) - log(u) : log(-expm1(u)) - log(-u)
end

function loglik(ℓ::Likelihood{FancyLikelihoodFamily}, y::MData, η, θ, aux)
    c = y.y
    η = inverse_link(ℓ, η, θ, aux)
    ll = c[1] + c[2] * η
    iszero(c[3]) || (ll -= c[3] * (c[4] - η)^2 / 2)
    iszero(c[5]) || (ll -= c[5] * exp(c[6] + c[7] * η))
    iszero(c[8]) || (ll -= c[8] * (log(abs(c[9])) + log_expm1_ratio(c[9] * η)))
    return ll
end

# R-INLA's PUSH_AWAY: |x| at least 2⁻⁵², with the sign of x (+ at 0).
push_away(x::Float64) = max(eps(Float64), abs(x)) * (x >= 0.0 ? 1.0 : -1.0)

# R-INLA's arithmetic (loglikelihood_fl): libamath's exp, expm1 and log and
# the fused multiply-adds of its build, with `u` for η in the numerator
# exp(c₉u) - 1 of the last term (its denominator pushes η away from 0).
function inla_fl_loglik(c, η::Float64, u::Float64)
    ll = fma(c[2], η, c[1])
    iszero(c[3]) || (ll = fma(-0.5 * c[3], (c[4] - η) * (c[4] - η), ll))
    iszero(c[5]) || (ll = fma(-c[5], amath_exp(fma(c[7], η, c[6])), ll))
    iszero(c[8]) || (ll = fma(-c[8], amath_log(amath_expm1(c[9] * u) / ((c[9] >= 0 ? 1.0 : -1.0) * push_away(η))), ll))
    return ll
end

# R-INLA pushes η away from 0 in the denominator only, so that the term is
# infinite at η = 0, a bug; here also in the numerator.
function loglik(ℓ::Likelihood{FancyLikelihoodFamily}, y::MData, η::Float64, θ, aux, ::INLACompat)
    η = rinla_inverse_link(ℓ, η, θ, aux)
    return inla_fl_loglik(y.y, η, push_away(η))
end

function check_response(ℓ::Likelihood{FancyLikelihoodFamily}, y::MData, θ, aux, i)
    (length(y.y) == 9 && isempty(y.x)) ||
        throw(DimensionMismatch("observation $i: a FancyLikelihood response holds the 9 coefficients c₁, …, c₉"))
    any(isnan, y.y) &&
        throw(ArgumentError("observation $i: give all 9 coefficients (0 for absent terms) or none (a prediction)"))
    return nothing
end
check_response(ℓ::Likelihood{FancyLikelihoodFamily}, y, θ, aux, i) = mdata_required(ℓ, i)
