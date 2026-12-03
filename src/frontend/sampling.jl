# Posterior sampling from a fitted model (see inference/sampling.jl).

"""
    posterior_sample([rng,] result::INLAResult, n; improved_mean = true)

`n` joint samples of the latent field, linear predictors and hyperparameters
(R-INLA's `inla.posterior.sample`) as [`PosteriorSamples`](@ref).
"""
posterior_sample(rng::AbstractRNG, r::INLAResult, n::Integer; kwargs...) =
    posterior_sample(rng, r.compiled.model, r.theta, r.latent, n; kwargs...)
posterior_sample(r::INLAResult, n::Integer; kwargs...) = posterior_sample(Random.default_rng(), r, n; kwargs...)

"""
    hyperparameter_sample([rng,] result::INLAResult, n; internal = false, improve_marginals = false)

`n` samples of the hyperparameters (R-INLA's `inla.hyperpar.sample`) as a
`DataFrame`, with columns named as in `summary_hyperpar` (or
`internal_summary_hyperpar` if `internal`).
"""
function hyperparameter_sample(rng::AbstractRNG, r::INLAResult, n::Integer; internal::Bool = false, kwargs...)
    θ = hyperparameter_sample(rng, r.theta, n; internal = internal, kwargs...)
    return DataFrame(θ, theta_names(r.compiled.model; user = !internal))
end
hyperparameter_sample(r::INLAResult, n::Integer; kwargs...) =
    hyperparameter_sample(Random.default_rng(), r, n; kwargs...)
