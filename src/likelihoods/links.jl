# Links are GLM.jl's `Link` types (as in MixedModels.jl). These helpers add the
# numerically stable quantities binomial-type likelihoods need.

"""
    log_probabilities(link, η)

`(log p, log(1 - p))` for `p = linkinv(link, η)`, computed stably for the
logit, probit and complementary log-log links.
"""
log_probabilities(::LogitLink, η) = (-log1pexp(-η), -log1pexp(η))
log_probabilities(::ProbitLink, η) = (logcdf(Normal(), η), logcdf(Normal(), -η))
log_probabilities(::CloglogLink, η) = (log1mexp(-exp(η)), -exp(η))
function log_probabilities(link::Link, η)
    p = linkinv(link, η)
    return (log(p), log1p(-p))
end

"""
    probabilities(link, η)

`(p, 1 - p)` for `p = linkinv(link, η)`, each with full relative accuracy.
"""
probabilities(link::Link, η) = map(exp, log_probabilities(link, η))
probabilities(::LogitLink, η) = (logistic(η), logistic(-η))

"""
    logit_probability(link, η)

`logit(p) = log p - log(1 - p)` for `p = linkinv(link, η)`, computed stably.
"""
logit_probability(::LogitLink, η) = η
function logit_probability(link::Link, η)
    logp, log1mp = log_probabilities(link, η)
    return logp - log1mp
end

"""
    NegLogLink()

The link `η = -log μ`, i.e. `μ = exp(-η)` (R-INLA's `neglog`). With a
survival family it makes `η` the log of a time scale rather than of a rate.
"""
struct NegLogLink <: Link end
GLM.linkfun(::NegLogLink, μ::Real) = -log(μ)
GLM.linkinv(::NegLogLink, η::Real) = exp(-η)
GLM.mueta(::NegLogLink, η::Real) = -exp(-η)

"""
    LogLogLink(; rinla_name = :ccloglog)

The link `η = -log(-log p)`, i.e. `p = exp(-exp(-η))`. R-INLA has it under
two names, `ccloglog` and `loglog`, whose binomial log-likelihoods it
evaluates differently: from `log p` and `log(1 - p)` in its own arithmetic
for `ccloglog`, from `p` for `loglog`. `rinla_name` records which, for
[`INLACompat`](@ref); the link is otherwise the same.
"""
struct LogLogLink <: GLM.Link01
    rinla_name::Symbol
    function LogLogLink(rinla_name::Symbol)
        rinla_name in (:ccloglog, :loglog) ||
            throw(ArgumentError("R-INLA's names for this link are :ccloglog and :loglog, not :$rinla_name"))
        return new(rinla_name)
    end
end
LogLogLink(; rinla_name::Symbol = :ccloglog) = LogLogLink(rinla_name)
GLM.linkfun(::LogLogLink, p::Real) = -log(-log(p))
GLM.linkinv(::LogLogLink, η::Real) = exp(-exp(-η))
GLM.mueta(::LogLogLink, η::Real) = exp(-η - exp(-η))
log_probabilities(::LogLogLink, η) = (-exp(-η), log1mexp(-exp(-η)))

"""
    increasing_link(link)

Whether the inverse link is increasing in `η`. The inverse link `1/η`
decreases on either side of 0 (R-INLA takes `η > 0`).
"""
increasing_link(::Link) = true
increasing_link(::NegLogLink) = false
increasing_link(::GLM.InverseLink) = false

"""
    ParameterisedLink

A link whose inverse depends on more than `η`: hyperparameters (appended to
the likelihood's, see [`link_hyperparameters`](@ref)), per-observation
covariates (see [`link_aux_defaults`](@ref)) or the family itself. Families
evaluate it through [`inverse_link`](@ref) and [`link_probabilities`](@ref).
"""
abstract type ParameterisedLink <: Link end

"""
    link_hyperparameters(link)

The hyperparameters of a link, appended to those of its likelihood (none for
GLM.jl's links).
"""
link_hyperparameters(::Link) = Hyperparameter[]
link_hyperparameter_count(::Link) = 0

"""
    link_aux_defaults(link)

Per-observation data a link needs, with defaults, merged into the
likelihood's auxiliary data (none for GLM.jl's links).
"""
link_aux_defaults(::Link) = (;)
