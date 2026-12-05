# Continuous responses: gamma (and R-INLA's mgamma, gammasv and gammajw), beta,
# Student-t (and tstrata) and log-normal.
# Docs: docs/src/guide/family_parity.md.

# Gamma (R-INLA `gamma`, `gammasurv`): mean μ = g⁻¹(η) and shape a = scale·φ,
# φ = exp(θ), so that Var(y) = μ²/a. The option `parameterisation` gives
# R-INLA's other gamma families, with φ′ = scale·φ:
# * `:mode` (`mgamma`, `mgammasurv`): mode m = g⁻¹(η), shape 1 + δ and rate
#   δ/m with δ = (√(φ′(φ′ + 4)) + φ′)/2, so that Var(y) = m²/φ′;
# * `:rate` (`gammasv`): shape φ′μ and rate φ′, so that Var(y) = μ/φ′;
# * `:shape` (`gammajw`, `gammajwsurv`): Gamma(μ, 1), no hyperparameter.
struct GammaFamily <: BuiltinFamily
    parameterisation::Symbol
    survival::Bool
end

function builtin_family(::Type{Gamma}; parameterisation = :mean, survival::Bool = false, kwargs...)
    parameterisation in (:mean, :mode, :rate, :shape) ||
        throw(ArgumentError("the gamma parameterisation must be :mean, :mode, :rate or :shape, not $(repr(parameterisation))"))
    return (GammaFamily(parameterisation, survival), kwargs)
end

function family_name(f::GammaFamily)
    p = f.parameterisation
    name = p === :mean ? "gamma" : p === :mode ? "mgamma" : p === :rate ? "gammasv" : "gammajw"
    return f.survival && p !== :rate ? name * "surv" : name
end
aux_defaults(::GammaFamily) = (scale = 1.0,)
default_link(::GammaFamily) = LogLink()

function default_hyperparameters(f::GammaFamily)
    p = f.parameterisation
    p === :shape && return (;)
    label = p === :rate ? "the Gammasv observations" :
            p === :mode ? (f.survival ? "the mGamma surv" : "the mGamma observations") :
            f.survival ? "the Gamma surv" : "the Gamma observations"
    return (precision = Hyperparameter("Intern precision-parameter for $label", LogTransform(), LogGamma(1.0, 0.01),
                                       f.survival ? 0.0 : log(100); user_name = "Precision-parameter for $label"),)
end

function distribution(f::GammaFamily, μ, θ, aux)
    p = f.parameterisation
    p === :shape && return Gamma(μ, one(μ))
    φ = aux.scale * θ.precision
    p === :mean && return Gamma(φ, μ / φ)
    p === :rate && return Gamma(φ * μ, 1 / φ)
    δ = (sqrt(φ * (φ + 4)) + φ) / 2
    return Gamma(1 + δ, μ / δ)
end

has_family_derivatives(f::GammaFamily, ::LogLink) = f.parameterisation === :mean
# The quantile link is that of the mean parameterisation's shape.
check_link(f::GammaFamily, link::Link) =
    link isa QuantileLink && f.parameterisation === :mean ? nothing : default_check_link(f, link)
function family_derivatives(::GammaFamily, y, η, θ, aux)
    a = aux.scale * θ.precision
    t = a * y * exp(-η)
    return (t - a, -t)
end

# Cure fractions of the survival versions (R-INLA's "beta1 for <label>").
cure_defaults(f::GammaFamily) =
    (f.parameterisation === :mode ? "mGamma-Cure" : f.parameterisation === :shape ? "GammaJW-Cure" : "Gamma-Cure",
     -7.0, -4.0)

# Beta (R-INLA `beta`): mean μ = g⁻¹(η) and precision φ = scale·exp(θ), i.e.
# Beta(μφ, (1 - μ)φ). The option `censor = c` (R-INLA's beta.censor.value,
# 0 ≤ c < 1/2) censors responses within c of 0 or 1: y ≤ c contributes
# P(Y ≤ c) and y ≥ 1 - c contributes P(Y ≥ 1 - c).
struct BetaFamily <: BuiltinFamily
    censor::Float64
end

function builtin_family(::Type{Beta}; censor::Real = 0.0, kwargs...)
    0 <= censor < 0.5 || throw(ArgumentError("the beta censoring value must be in [0, 1/2), got $censor"))
    return (BetaFamily(censor), kwargs)
end
family_name(::BetaFamily) = "beta"
aux_defaults(::BetaFamily) = (scale = 1.0,)
default_link(::BetaFamily) = LogitLink()
default_hyperparameters(::BetaFamily) =
    (precision = Hyperparameter("intern precision-parameter for the beta observations", LogTransform(),
                                LogGamma(1.0, 0.1), log(10); user_name = "precision parameter for the beta observations"),)

# From the link's (p, 1 - p), accurate near 0 and 1.
function distribution(ℓ::Likelihood{BetaFamily}, η, θ, aux)
    φ = aux.scale * exp(θ[1])
    p, q = link_probabilities(ℓ, η, θ, aux)
    return Beta(p * φ, q * φ)
end

function loglik(ℓ::Likelihood{BetaFamily}, y::Real, η, θ, aux)
    d = distribution(ℓ, η, θ, aux)
    c = ℓ.family.censor
    (c > 0 && y <= c) && return first(log_incomplete_beta(d.α, d.β, c))
    (c > 0 && y >= 1 - c) && return last(log_incomplete_beta(d.α, d.β, 1 - c))
    return logpdf(d, y)
end

# R-INLA's PIT of a censored observation is the midpoint of its probability.
function likelihood_cdf(ℓ::Likelihood{BetaFamily}, y::Real, η, θ, aux, ::Numerics)
    d = distribution(ℓ, η, θ, aux)
    c = ℓ.family.censor
    (c > 0 && y <= c) && return cdf(d, c) / 2
    (c > 0 && y >= 1 - c) && return 1 - ccdf(d, 1 - c) / 2
    return cdf(d, y)
end

# Student-t (R-INLA `t`): y = g⁻¹(η) + ε/√(scale·τ) with ε a Student-t with
# ν = 2 + exp(θ₂) degrees of freedom scaled to unit variance, τ = exp(θ₁).
# With the option `strata = K` it is R-INLA's `tstrata`: ν = 2 + exp(θ₁) and
# a precision τₖ = exp(θ₁₊ₖ) for each stratum k = 1, …, K (auxiliary data
# `strata`). R-INLA's inla program, which evaluates the likelihood and the
# prior and reports the summaries, uses ν = 2 + exp(θ₁), as here; the
# `from.theta` of its models.R, 5 + exp(θ₁), contradicts it (and is used only
# by R's conversions of θ).
struct StudentTFamily <: BuiltinFamily
    strata::Int
end

function builtin_family(::Type{TDist}; strata::Integer = 0, kwargs...)
    0 <= strata <= 10 || throw(ArgumentError("tstrata allows 1 to 10 strata, got $strata"))
    return (StudentTFamily(strata), kwargs)
end
family_name(f::StudentTFamily) = f.strata == 0 ? "t" : "tstrata"
aux_defaults(f::StudentTFamily) = f.strata > 0 ? (scale = 1.0, strata = 1.0) : (scale = 1.0,)

function default_hyperparameters(f::StudentTFamily)
    f.strata == 0 &&
        return (precision = Hyperparameter("log precision for the student-t observations", LogTransform(),
                                           LogGamma(1.0, 5e-5), 0.0; user_name = "precision for the student-t observations"),
                dof = Hyperparameter("dof_intern for student-t", ShiftedLogTransform(2.0), PCDof(15.0, 0.5), 5.0;
                                     user_name = "degrees of freedom for student-t"))
    suffix(k) = k == 1 ? "" : "[$k]"
    dof = Hyperparameter("dof_intern for tstrata", ShiftedLogTransform(2.0), PCDof(15.0, 0.5), 4.0;
                         user_name = "degrees of freedom for tstrata")
    precisions = (Symbol("precision$k") => Hyperparameter("Log prec for tstrata strata$(suffix(k))", LogTransform(),
                                                          LogGamma(1.0, 5e-5), 2.0;
                                                          user_name = "Prec tstrata strata$(suffix(k))")
                  for k in 1:f.strata)
    return (; dof = dof, precisions...)
end

# The degrees of freedom ν and the factor s with (y - μ)·s ~ t_ν, from the
# user-scale θ: the precision of the observation's stratum is θ[1 + k].
function student_factor(f::StudentTFamily, θ, aux)
    f.strata == 0 && return (ν = θ.dof; (ν, sqrt(aux.scale * θ.precision * ν / (ν - 2))))
    k = Int(aux.strata)
    1 <= k <= f.strata || throw(DomainError(k, "the stratum of an observation must be 1 to $(f.strata)"))
    ν = θ.dof
    return (ν, sqrt(aux.scale * θ[1 + k] * ν / (ν - 2)))
end

function distribution(f::StudentTFamily, μ, θ, aux)
    ν, s = student_factor(f, θ, aux)
    return μ + TDist(ν) / s
end

has_family_derivatives(::StudentTFamily, ::IdentityLink) = true
function family_derivatives(f::StudentTFamily, y, η, θ, aux)
    ν, s = student_factor(f, θ, aux)
    z = (y - η) * s
    r = ν + z^2
    return ((ν + 1) * s * z / r, -(ν + 1) * s^2 * (ν - z^2) / r^2)
end

# Log-normal (R-INLA `lognormal`, `lognormalsurv`): log y ~ N(g⁻¹(η), 1/τ),
# τ = scale·exp(θ).
struct LogNormalFamily <: BuiltinFamily
    survival::Bool
end

builtin_family(::Type{LogNormal}; survival::Bool = false, kwargs...) = (LogNormalFamily(survival), kwargs)
family_name(f::LogNormalFamily) = f.survival ? "lognormalsurv" : "lognormal"
aux_defaults(::LogNormalFamily) = (scale = 1.0,)
default_hyperparameters(f::LogNormalFamily) =
    (precision = Hyperparameter("Log precision for the $(family_name(f)) observations", LogTransform(),
                                LogGamma(1.0, 5e-5), 0.0; user_name = "Precision for the $(family_name(f)) observations"),)
distribution(::LogNormalFamily, μ, θ, aux) = LogNormal(μ, inv(sqrt(aux.scale * θ.precision)))
cure_defaults(::LogNormalFamily) = ("logNormal-Cure", -7.0, -4.0)

"""
    INLALogNormal(μ, τ, logτ)

The log-normal distribution of `log y ~ N(μ, 1/τ)` as R-INLA evaluates it
(`loglikelihood_lognormal`, inla-likelihood.c), used under
[`INLACompat`](@ref): the log density `-½ log 2π + ½(log τ - τ(μ - log y)²) - log y`
with `log τ = θ + log(scale)` and `τ = exp(θ) scale` as R-INLA forms them,
libamath's `log` and its fused products; for PIT values its approximation
of Φ, `inla_cdf_normal_fast((log y - μ)√τ)` ([`inla_cdf_normal_fast`](@ref)),
and for censored and truncated observations (`lognormalsurv`) Rmath's
`log(1 - Φ)`, as R-INLA's fork computes them ([`compat_logccdf`](@ref)).
"""
struct INLALogNormal{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    τ::T
    logτ::T
end

INLALogNormal(μ::Real, τ::Real, logτ::Real) = INLALogNormal(promote(μ, τ, logτ)...)

function Distributions.logpdf(d::INLALogNormal{Float64}, x::Real)
    x > 0 || return -Inf
    ly = amath_log(Float64(x))
    r = d.μ - ly
    return fma(0.5, fma(-(r * r), d.τ, d.logτ), LOG_NORMC_GAUSSIAN) - ly
end
Distributions.logpdf(d::INLALogNormal, x::Real) = logpdf(LogNormal(d.μ, inv(sqrt(d.τ))), x)
Distributions.cdf(d::INLALogNormal, x::Real) = x <= 0 ? zero(d.μ) : inla_cdf_normal_fast((amath_log(x) - d.μ) * sqrt(d.τ))
compat_logccdf(d::INLALogNormal{Float64}, x::Real) = rmath_pnorm((amath_log(Float64(x)) - d.μ) * sqrt(d.τ); lower = false, log = true)
Base.minimum(::INLALogNormal) = 0.0
Base.maximum(::INLALogNormal) = Inf
Distributions.insupport(::INLALogNormal, x::Real) = x > 0

distribution(ℓ::Likelihood{LogNormalFamily}, η, θ, aux, ::INLACompat) =
    INLALogNormal(rinla_inverse_link(ℓ, η, θ, aux), amath_exp(θ[1]) * Float64(aux.scale),
                  θ[1] + amath_log(Float64(aux.scale)))
loglik(ℓ::Likelihood{LogNormalFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

"""
    INLAGamma(μ, φ)

The Gamma distribution with mean `μ` and shape `φ` as R-INLA evaluates it,
used under [`INLACompat`](@ref) (`loglikelihood_gamma`, inla-likelihood.c):
the log density `c - φ(log μ + y/μ)` with
`c = -log Γ(φ) + (φ - 1) log y + φ log φ`, in the rounding of R-INLA's clang
build (the products fused into the sums), with R-INLA's `log Γ`
([`inla_lgamma_fast`](@ref)) and libamath's `log`. Its CDF, which R-INLA
takes from GSL for PIT values, is GSL's ([`gsl_cdf_gamma_P`](@ref): with
INLACompatGPL loaded, else Distributions.jl's), and its log survival function
for censored and truncated observations Rmath's `pgamma(y, φ, μ/φ, 0, 1)`
([`rmath_pgamma`](@ref)), as R-INLA's fork computes it ([`compat_logccdf`](@ref)).
"""
struct INLAGamma{T <: Real} <: ContinuousUnivariateDistribution
    μ::T
    φ::T
end

INLAGamma(μ::Real, φ::Real) = INLAGamma(promote(float(μ), float(φ))...)

function Distributions.logpdf(d::INLAGamma, y::Real)
    y > 0 || return -Inf
    μ, φ, y = d.μ, d.φ, Float64(y)
    c = fma(φ, amath_log(φ), fma(φ - 1.0, amath_log(y), -inla_lgamma_fast(φ)))
    return fma(-(amath_log(μ) + y / μ), φ, c)
end

Distributions.cdf(d::INLAGamma, y::Real) = gsl_cdf_gamma_P(float(y), d.φ, d.μ / d.φ)
compat_logccdf(d::INLAGamma{Float64}, y::Real) = rmath_pgamma(Float64(y), d.φ, d.μ / d.φ; lower = false, log = true)
compat_logccdf(d::INLAGamma, y::Real) = last(log_incomplete_gamma(d.φ, y / (d.μ / d.φ)))
Base.minimum(::INLAGamma) = 0.0
Base.maximum(::INLAGamma) = Inf
Distributions.insupport(::INLAGamma, y::Real) = y > 0

# The mean as R-INLA's link computes it from η, for the shape φ: exp(η) for
# the log link (the quantile link is in parameterised_links.jl).
inla_gamma_mean(ℓ::Likelihood{GammaFamily}, η, θ, aux, φ) = inverse_link(ℓ, η, θ, aux)
inla_gamma_mean(::Likelihood{GammaFamily, LogLink}, η, θ, aux, φ) = amath_exp(η)

function distribution(ℓ::Likelihood{GammaFamily}, η, θ, aux, ::INLACompat)
    p = ℓ.family.parameterisation
    (p === :mean || η isa Float64) || return distribution(ℓ, η, θ, aux)
    p === :shape && return INLAShapeGamma(inla_gamma_mean(ℓ, η, θ, aux, 0.0))
    φ = amath_exp(θ[1]) * aux.scale
    μ = inla_gamma_mean(ℓ, η, θ, aux, φ)
    p === :mean && return INLAGamma(μ, φ)
    p === :rate && return INLARateGamma(μ, φ)
    return INLAModeGamma(μ, 0.5 * (sqrt(φ * (φ + 4.0)) + φ))
end

loglik(ℓ::Likelihood{GammaFamily}, y::Real, η, θ, aux, numerics::INLACompat) =
    logpdf(distribution(ℓ, η, θ, aux, numerics), y)

# R-INLA's mgamma, gammasv and gammajw as it evaluates them, for INLACompat
# (loglikelihood_mgamma, _gammasv and _gammajw): with its log Γ
# (inla_lgamma_fast), libamath's log and the fused multiply-adds of its
# build, GSL's gamma CDF, and for the survival versions' censored and
# truncated observations Rmath's log upper tail (compat_logccdf, as R-INLA's
# fork computes it). mgamma's mode m and shape 1 + δ give
# δ log y - log Γ(1 + δ) + (1 + δ) log(δ/m) - yδ/m; gammasv's shape a = φμ and
# rate φ give a log φ - log Γ(a) + (a - 1) log y - φy, and its CDF the scale
# 1/φ (R-INLA's φ, a bug fixed in both numerics); gammajw's shape μ gives
# (μ - 1) log y - log Γ(μ) - y.
struct INLAModeGamma <: ContinuousUnivariateDistribution
    mode::Float64
    δ::Float64
end

function Distributions.logpdf(d::INLAModeGamma, y::Real)
    y > 0 || return -Inf
    y, r = Float64(y), d.δ / d.mode
    return fma(-y, r, fma(d.δ + 1.0, amath_log(r), fma(d.δ, amath_log(y), -inla_lgamma_fast(d.δ + 1.0))))
end
Distributions.cdf(d::INLAModeGamma, y::Real) = gsl_cdf_gamma_P(Float64(y), d.δ + 1.0, 1.0 / (d.δ / d.mode))
compat_logccdf(d::INLAModeGamma, y::Real) = rmath_pgamma(Float64(y), d.δ + 1.0, 1.0 / (d.δ / d.mode); lower = false, log = true)

struct INLARateGamma <: ContinuousUnivariateDistribution
    μ::Float64
    φ::Float64
end

function Distributions.logpdf(d::INLARateGamma, y::Real)
    y > 0 || return -Inf
    y, a = Float64(y), d.φ * d.μ
    return fma(-y, d.φ, fma(a - 1.0, amath_log(y), fma(a, amath_log(d.φ), -inla_lgamma_fast(a))))
end
Distributions.cdf(d::INLARateGamma, y::Real) = gsl_cdf_gamma_P(Float64(y), d.φ * d.μ, 1.0 / d.φ)

struct INLAShapeGamma <: ContinuousUnivariateDistribution
    μ::Float64
end

Distributions.logpdf(d::INLAShapeGamma, y::Real) =
    y > 0 ? fma(d.μ - 1.0, amath_log(Float64(y)), -inla_lgamma_fast(d.μ)) - Float64(y) : -Inf
Distributions.cdf(d::INLAShapeGamma, y::Real) = gsl_cdf_gamma_P(Float64(y), d.μ, 1.0)
compat_logccdf(d::INLAShapeGamma, y::Real) = rmath_pgamma(Float64(y), d.μ, 1.0; lower = false, log = true)

const INLAOtherGamma = Union{INLAModeGamma, INLARateGamma, INLAShapeGamma}
Base.minimum(::INLAOtherGamma) = 0.0
Base.maximum(::INLAOtherGamma) = Inf
Distributions.insupport(::INLAOtherGamma, y::Real) = y > 0

has_family_derivatives(::LogNormalFamily, ::IdentityLink) = true
family_derivatives(::LogNormalFamily, y, η, θ, aux) = (τ = aux.scale * θ.precision; (τ * (log(y) - η), -τ))
