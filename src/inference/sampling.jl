# Posterior sampling: joint samples of (θ, x) from the mixture of Gaussian
# approximations over the integration design (R-INLA's inla.posterior.sample),
# and samples of θ from the skewed Gaussian approximation of π(θ | y)
# (inla.hyperpar.sample). Docs: docs/src/guide/inla.md.

"""
    PosteriorSamples

Joint posterior samples, one per column: the latent field `latent`
(`nlatent × n`), the linear predictors `predictor` (`A x + offset`), the
hyperparameters `theta` (internal scale), and the configuration each sample
came from. Also the log density of each latent draw under its Gaussian
approximation, and `log π̃(θₖ | y)` (internal scale, normalised by the
marginal likelihood).

Index by block name for the rows of one latent term, fixed effect or the
predictor: `s["t"]`, `s["(Intercept)"]`, `s["Predictor"]`.
"""
struct PosteriorSamples
    latent::Matrix{Float64}
    predictor::Matrix{Float64}
    theta::Matrix{Float64}
    configuration::Vector{Int}
    logdensity_latent::Vector{Float64}
    logdensity_theta::Vector{Float64}
    blocks::Vector{Pair{String, UnitRange{Int}}}
end

Base.length(s::PosteriorSamples) = size(s.latent, 2)

function Base.getindex(s::PosteriorSamples, name::AbstractString)
    name == "Predictor" && return s.predictor
    i = findfirst(b -> first(b) == name, s.blocks)
    i === nothing && throw(KeyError(name))
    return s.latent[last(s.blocks[i]), :]
end

# Latent blocks by name: the terms, then each fixed effect.
latent_blocks(model::LatentGaussianModel) =
    vcat([t.name => r for (t, r) in zip(model.terms, model.ranges)],
         [name => model.ranges[end][j:j] for (j, name) in enumerate(model.fixed.names)])

# Log density of a zero-mean draw ε of a conditioned Gaussian, restricted to
# the constraint set (as `logpdf(g, x)` with a mean satisfying the constraints).
function constrained_logdensity(g::ConditionedGaussian, ε::AbstractVector)
    n = length(ε)
    value = -n / 2 * log(2π) + logdet(g.chol) / 2 - dot(ε, g.Q * ε) / 2
    isempty(g.constraints) && return value
    logdet_CCt, logdet_S = logdet_constraint_terms(g)
    return value - logdet_CCt / 2 + nconstraints(g.constraints) / 2 * log(2π) + logdet_S / 2
end

"""
    posterior_sample([rng,] model, θposterior, latent, n; improved_mean = true)

Draw `n` joint posterior samples (R-INLA's `inla.posterior.sample`) as
[`PosteriorSamples`](@ref). A configuration θₖ is chosen with probability
∝ `π̃(θₖ | y) wₖ`, with integration weights `wₖ`; early-stopped
configurations are excluded. Then `x ~ N(μₖ, Q̃ₖ⁻¹)` under the model's
constraints, where `μₖ` is the VB-corrected mean (or the Laplace mode if
`improved_mean = false`), and `Q̃ₖ` the Gaussian approximation's precision,
with the VB correction of the variances if the fit made one (`vb =
:variance`; R-INLA subtracts that correction's last Newton step twice from
the precision it samples from). As in R-INLA, samples are ordered by
configuration.
"""
function posterior_sample(rng::AbstractRNG, model::LatentGaussianModel, tp::ThetaPosterior, lp::LatentPosterior,
                          n::Integer; improved_mean::Bool = true)
    return with_serial_numerics(tp.numerics) do
        L = [c.log_posterior + c.log_weight for c in tp.configurations]
        p = [c.early_stopped ? 0.0 : exp(l - maximum(L)) for (c, l) in zip(tp.configurations, L)]
        chosen = sort(rand(rng, Categorical(p ./ sum(p)), n))
        N, m = nlatent(model), length(tp.mode.θ)
        latent, theta = zeros(N, n), zeros(m, n)
        logdensity_latent, logdensity_theta = zeros(n), zeros(n)
        for (j, k) in enumerate(chosen)
            c = tp.configurations[k]
            g0 = laplace_gaussian(c.laplace)
            g = vb_variance_gaussian(g0, lp.configurations[k].vb_variance)
            μ = improved_mean ? lp.configurations[k].mean : g0.mean
            ε = transform_standard_normal(g, randn(rng, N)) .- g.mean
            latent[:, j] = μ .+ ε
            theta[:, j] = c.θ
            logdensity_latent[j] = constrained_logdensity(g, ε)
            logdensity_theta[j] = c.log_posterior - tp.log_marginal_likelihood.integration
        end
        predictor = model.A * latent .+ model.offset
        return PosteriorSamples(latent, predictor, theta, chosen, logdensity_latent, logdensity_theta,
                                latent_blocks(model))
    end
end

posterior_sample(model::LatentGaussianModel, tp::ThetaPosterior, lp::LatentPosterior, n::Integer; kwargs...) =
    posterior_sample(Random.default_rng(), model, tp, lp, n; kwargs...)

"""
    hyperparameter_sample([rng,] θposterior, n; internal = false, improve_marginals = false)

`n` draws of θ (an `n × m` matrix) from R-INLA's skewed Gaussian approximation
of `π(θ | y)` (`inla.hyperpar.sample`). Along eigenvector i of the covariance,
the draw is `|N(0, 1)|` scaled by `σᵢ⁺` or `-σᵢ⁻`, chosen with probabilities
∝ `(σᵢ⁺, σᵢ⁻)`. With `improve_marginals`, at least 300 draws are mapped,
through their empirical CDF, to the quantiles of the hyperparameter
marginals. Values are on the user scale unless `internal`.
"""
hyperparameter_sample(rng::AbstractRNG, tp::ThetaPosterior, n::Integer; kwargs...) =
    with_numerics(() -> theta_draws(rng, tp, n; kwargs...), tp.numerics)

function theta_draws(rng::AbstractRNG, tp::ThetaPosterior, n::Integer; internal::Bool = false,
                     improve_marginals::Bool = false)
    mode = tp.mode
    m = length(mode.θ)
    ns = improve_marginals ? max(n, 300) : n
    Z = zeros(m, ns)
    for i in 1:m, s in 1:ns
        plus = rand(rng) < mode.σplus[i] / (mode.σplus[i] + mode.σminus[i])
        Z[i, s] = (plus ? mode.σplus[i] : -mode.σminus[i]) * abs(randn(rng))
    end
    θ = permutedims(reduce(hcat, [theta_from_z(mode, Z[:, s]) for s in 1:ns]))
    if improve_marginals
        for i in 1:m
            sorted = sort(θ[:, i])
            d = tp.marginals[i]
            θ[:, i] = [std_to_user(d, std_quantile(d, ns / (ns + 1.0) * searchsortedlast(sorted, v) / ns)) for v in θ[:, i]]
        end
    end
    θ = θ[1:n, :]
    internal || foreach(i -> θ[:, i] .= to_user.(Ref(tp.transforms[i]), θ[:, i]), 1:m)
    return θ
end

hyperparameter_sample(tp::ThetaPosterior, n::Integer; kwargs...) =
    hyperparameter_sample(Random.default_rng(), tp, n; kwargs...)
