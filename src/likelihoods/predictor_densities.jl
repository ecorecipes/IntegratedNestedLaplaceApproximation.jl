# R-INLA's families that are densities of the linear predictor rather than
# likelihoods of the response (iidlogitbeta, iidgamma, loggammafrailty): with
# a second block of observations whose predictor is a latent effect, they give
# that effect a non-Gaussian density. Docs: docs/src/guide/family_parity.md.

"""
    IIDLogitBeta

R-INLA's `iidlogitbeta`. It ignores the response: it is the density of the
linear predictor `η = g(p)` when `p ~ Beta(a, b)`, for the link `g` (logit
by default),

    log π(η) = log B(a, b)⁻¹ + (a - 1) log p + (b - 1) log(1 - p) + log |dp/dη|,

with `a = exp(θ₁)` and `b = exp(θ₂)` (log-gamma(1, 1) priors, initial values
1), and the logit link (by default) or R-INLA's [`LogaLink`](@ref). Its
observations carry a dummy response (any number) and a predictor
such as an `f()` term shared with the observations of another family. For
instance binomial counts `y` of `N` trials with a logit-beta effect `u` (a
beta-binomial), whose Gaussian prior is nearly flat, by a response matrix
with one column per family:

    data = (Y = [y fill(missing, n); fill(missing, n) zeros(n)], u = [1:n; 1:n], N = [N; ones(n)])
    inla(@inlaformula(Y ~ 0 + f(u, IID(; precision = (initial = -10.0, fixed = true)))), data;
         family = [Binomial(), IIDLogitBeta], Ntrials = :N)

R-INLA computes no PIT values for this family.
"""
abstract type IIDLogitBeta <: ContinuousUnivariateDistribution end

"""
    LogGammaFrailty

R-INLA's `loggammafrailty`. It ignores the response: it is the density of
the linear predictor `η = log G` when `G ~ Gamma(a, a)` (mean 1),

    log π(η) = a log a - log Γ(a) + a(η - exp(η)),

with `a = exp(θ)` (log-gamma(1, 5·10⁻⁵) prior, initial value 4); no link.
Used as [`IIDLogitBeta`](@ref) is, it gives a Poisson observation the
log-gamma frailty of a negative binomial. R-INLA ignores any offset of these
observations; here it is part of `η`. R-INLA computes no PIT values for this
family.
"""
abstract type LogGammaFrailty <: ContinuousUnivariateDistribution end

"""
    IIDGamma

R-INLA's `iidgamma`. It ignores the response: it is the density of the
linear predictor `η` (identity link) when `η ~ Gamma(a, b s)`,

    log π(η) = a log(b s) - log Γ(a) + (a - 1) log η - b s η,

with shape `a = exp(θ₁)` and rate `b = exp(θ₂)` (log-gamma(100, 100) priors,
initial values 0), and `s` the auxiliary data `scale` (R-INLA's `scale`, 1
by default). R-INLA's normalising constant has the wrong sign,
`-a log(b s) - log Γ(a)` (`loglikelihood_iid_gamma`, inla-likelihood.c), a bug
fixed under both numerics; with it R-INLA cannot fit the family unless its
hyperparameters are fixed. Used as [`IIDLogitBeta`](@ref) is:

    data = (Y = [y fill(missing, n); fill(missing, n) zeros(n)], u = [1:n; 1:n], s = [ones(n); w])
    inla(@inlaformula(Y ~ 0 + f(u, IID(; precision = (initial = -10.0, fixed = true)))), data;
         family = [Poisson(), IIDGamma], scale = :s)

The linear predictor must start inside the support, `η > 0`, for instance
through an offset on these observations: the Newton iterations start at a
latent field of zeros. Outside it the log-density is -Inf under
[`ExactNumerics`](@ref); R-INLA's, which [`INLACompat`](@ref) keeps, is
finite, a quadratic penalty below `η = 2⁻²³` that stalls the iterations
there. R-INLA computes no PIT values for this family.
"""
abstract type IIDGamma <: ContinuousUnivariateDistribution end

struct IIDLogitBetaFamily <: BuiltinFamily end
struct LogGammaFrailtyFamily <: BuiltinFamily end
struct IIDGammaFamily <: BuiltinFamily end

const PredictorDensityFamily = Union{IIDLogitBetaFamily, LogGammaFrailtyFamily, IIDGammaFamily}

builtin_family(::Type{IIDLogitBeta}; kwargs...) = (IIDLogitBetaFamily(), kwargs)
builtin_family(::Type{LogGammaFrailty}; kwargs...) = (LogGammaFrailtyFamily(), kwargs)
builtin_family(::Type{IIDGamma}; kwargs...) = (IIDGammaFamily(), kwargs)
family_name(::IIDLogitBetaFamily) = "iidlogitbeta"
family_name(::LogGammaFrailtyFamily) = "loggammafrailty"
family_name(::IIDGammaFamily) = "iidgamma"
has_family_cdf(::PredictorDensityFamily) = false

function check_dummy_response(ℓ, y, i)
    y isa Real && isfinite(y) ||
        throw(ArgumentError("observation $i: $(likelihood_family_name(ℓ)) takes a dummy number as its response, not $y"))
    return nothing
end
check_response(ℓ::Likelihood{<:PredictorDensityFamily}, y, θ, aux, i) = check_dummy_response(ℓ, y, i)
check_response(ℓ::Likelihood{<:PredictorDensityFamily}, y::MData, θ, aux, i) = check_dummy_response(ℓ, y, i)

default_link(::IIDLogitBetaFamily) = LogitLink()
# Its density is in terms of a link's p and dp/dη: GLM.jl's links, and loga.
check_link(f::IIDLogitBetaFamily, link::Link) =
    link isa ParameterisedLink && !(link isa LogaLink) ? unsupported_link(f, link) : nothing
default_hyperparameters(::IIDLogitBetaFamily) =
    (a = Hyperparameter("Log a parameter for iid-beta", LogTransform(), LogGamma(1.0, 1.0), 1.0;
                        user_name = "a parameter for iid-beta"),
     b = Hyperparameter("Log b parameter for iid-beta", LogTransform(), LogGamma(1.0, 1.0), 1.0;
                        user_name = "b parameter for iid-beta"))

# log |d g⁻¹(η)/dη|, from the probabilities for the logit link. For loga,
# η = u - (1 - a) log(1 + eᵘ) with u = logit p, so that
# dp/dη = p(1 - p)/(1 - (1 - a) p).
link_log_jacobian(::LogitLink, η) = sum(log_probabilities(LogitLink(), η))
link_log_jacobian(link::Link, η) = log(abs(mueta(link, η)))
log_probabilities(link::LogaLink, η) = link_log_probabilities(link, η, (), (;))
function link_log_jacobian(link::LogaLink, η)
    logp, log1mp = log_probabilities(link, η)
    return logp + log1mp - log1p(-(1 - link.a) * exp(logp))
end

function loglik(ℓ::Likelihood{IIDLogitBetaFamily}, y::Real, η, θ, aux)
    a, b = exp(θ[1]), exp(θ[2])
    logp, log1mp = log_probabilities(ℓ.link, η)
    return loggamma(a + b) - (loggamma(a) + loggamma(b)) + (a - 1) * logp + (b - 1) * log1mp +
           link_log_jacobian(ℓ.link, η)
end

# R-INLA's arithmetic (loglikelihood_iid_logitbeta): its log Γ, libamath's
# exponential and logarithms, the fused multiply-adds of its build, and p and
# log |dp/dη| as its links compute them: 1/(1 + e^{-η}) and e^η/(1 + e^η)²
# for the logit (map_invlogit), from its table for loga (link_loga).
function loglik(ℓ::Likelihood{IIDLogitBetaFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    a, b = amath_exp(θ[1]), amath_exp(θ[2])
    cons = inla_lgamma_fast(a + b) - (inla_lgamma_fast(a) + inla_lgamma_fast(b))
    p, logjac = inla_logitbeta_map(ℓ.link, η)
    return fma(b - 1.0, amath_log1p(-p), fma(a - 1.0, amath_log(p), cons)) + logjac
end

function inla_logitbeta_map(::LogitLink, η::Float64)
    e = amath_exp(η)
    return (1.0 / (1.0 + amath_exp(-η)), amath_log(e / ((1.0 + e) * (1.0 + e))))
end
function inla_logitbeta_map(link::LogaLink, η::Float64)
    t = inla_cdf_table(link, ())
    x = clamp(η, t.xmin, t.xmax)
    e = amath_exp(t.cdf(x))
    return (e / (1.0 + e), amath_log(abs(e / ((1.0 + e) * (1.0 + e)) * derivative(t.cdf, x))))
end
# Other links, exactly.
inla_logitbeta_map(link::Link, η::Float64) = (exp(first(log_probabilities(link, η))), link_log_jacobian(link, η))
# Fitted values under INLACompat from R-INLA's table of the loga link too.
fitted_map(ℓ::Likelihood{IIDLogitBetaFamily, LogaLink}, θ, aux, ::INLACompat) =
    LikelihoodInverseLink(inla_likelihood(ℓ), θ, aux)

default_link(::IIDGammaFamily) = IdentityLink()
aux_defaults(::IIDGammaFamily) = (scale = 1.0,)
# R-INLA's density has no Jacobian: it is that of η only with the identity link.
check_link(f::IIDGammaFamily, link::Link) = link isa IdentityLink ? nothing : unsupported_link(f, link)
default_hyperparameters(::IIDGammaFamily) =
    (shape = Hyperparameter("Log shape parameter for iid-gamma", LogTransform(), LogGamma(100.0, 100.0), 0.0;
                            user_name = "Shape parameter for iid-gamma"),
     rate = Hyperparameter("Log rate parameter for iid-gamma", LogTransform(), LogGamma(100.0, 100.0), 0.0;
                           user_name = "Rate parameter for iid-gamma"))

function loglik(ℓ::Likelihood{IIDGammaFamily}, y::Real, η, θ, aux)
    a, logb = exp(θ[1]), θ[2] + log(aux.scale)
    η > 0 || return oftype(float(a * η), -Inf)
    return a * logb - loggamma(a) + (a - 1) * log(η) - exp(logb) * η
end

# R-INLA's arithmetic (loglikelihood_iid_gamma), with the sign of its
# normalising constant corrected: its log Γ, libamath's exponential and
# logarithm, the fused multiply-adds of its build, and below η = FLT_EPSILON
# its penalty (η - FLT_EPSILON)²/FLT_EPSILON from the density there.
function loglik(ℓ::Likelihood{IIDGammaFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    a, b = amath_exp(θ[1]), amath_exp(θ[2]) * aux.scale
    cons = fma(a, amath_log(b), -inla_lgamma_fast(a))
    ε = Float64(eps(Float32))
    η > ε && return fma(-b, η, fma(a - 1.0, amath_log(η), cons))
    return fma(-1.0 / ε, (ε - η) * (ε - η), fma(-b, ε, fma(a - 1.0, amath_log(ε), cons)))
end

default_hyperparameters(::LogGammaFrailtyFamily) =
    (precision = Hyperparameter("log precision for the gamma frailty", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "precision for the gamma frailty"),)

function loglik(ℓ::Likelihood{LogGammaFrailtyFamily}, y::Real, η, θ, aux)
    a = exp(θ[1])
    return -loggamma(a) + a * (θ[1] + η - exp(η))
end

# R-INLA's arithmetic (loglikelihood_loggamma_frailty): its log Γ, libamath's
# exponential and the fused multiply-add of its build.
function loglik(ℓ::Likelihood{LogGammaFrailtyFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    a = amath_exp(Float64(θ[1]))
    return fma(a, (Float64(θ[1]) + η) - amath_exp(η), -inla_lgamma_fast(a))
end
