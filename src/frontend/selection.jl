# inla()'s `selection`: R-INLA turns a selection of latent nodes into linear
# combinations (inla.selection2lincombs, after the user's and the fixed
# effects'), fits, builds their joint approximation from the combinations'
# means and covariance and from the configurations' moments, and removes the
# combinations from the fit's (inla.R's post-processing of `selection`).

const SELECTION_TAG = ".selection."

selection_pairs(s::NamedTuple) = pairs(s)
selection_pairs(s::AbstractDict) = pairs(s)
selection_pairs(s::Pair) = (s,)
selection_pairs(s::AbstractVector{<:Pair}) = s

# The selected nodes, in order: their names "<effect>:<index>" and indices in
# the latent field. Effects are the model's terms and fixed effects (not its
# predictors, as in R-INLA's compact mode).
function selected_nodes(compiled::CompiledModel, selection)
    blocks = latent_blocks(compiled.model)
    names, nodes = String[], Int[]
    for (effect, indices) in selection_pairs(selection)
        name = String(effect)
        k = findfirst(b -> first(b) == name, blocks)
        k === nothing &&
            throw(ArgumentError("selection: no effect named \"$name\"; the effects are " * join(first.(blocks), ", ")))
        range = last(blocks[k])
        for i in indices
            i isa Integer && 1 <= i <= length(range) ||
                throw(ArgumentError("selection: \"$name\" has nodes 1 to $(length(range)), not $i"))
            push!(names, "$name:$i")
            push!(nodes, range[i])
        end
    end
    isempty(nodes) && throw(ArgumentError("selection selects no nodes"))
    allunique(nodes) || throw(ArgumentError("selection selects a node twice"))
    return (names = names, nodes = nodes)
end

# The linear combinations with one for each selected node after them.
function selection_lincombs(lincombs, compiled::CompiledModel, picked)
    L, names = lincomb_matrix(lincombs, compiled)
    k = length(picked.nodes)
    S = sparse(picked.nodes, 1:k, ones(k), nlatent(compiled.model), k)
    return NamedLincombs(hcat(SparseMatrixCSC{Float64, Int}(L), S), [names; SELECTION_TAG .* picked.names])
end

# Each configuration's variance of node j, as R-INLA stores it (the diagonal
# of its Qinv under INLACompat; the Gaussian approximation's otherwise).
configuration_variances(::INLACompat, c::ThetaConfiguration, ::LatentConfiguration, nodes) =
    (Σ = gmrflib_qinv(c.laplace.compat.problem); [Σ[j, j] for j in nodes])
configuration_variances(::Numerics, ::ThetaConfiguration, l::LatentConfiguration, nodes) = l.std_sd[nodes] .^ 2

# The joint marginal of the selection: the last linear combinations' means and
# covariance, and the moments of the nodes' mixtures over every stored
# configuration (those not stopped early), weighted by π̃(θₖ | y) wₖ, which
# R-INLA scales by the largest π̃(θₖ | y) (collect.results.R).
function selection_joint_marginal(r::INLAResult, combinations, picked)
    latent, tp = getfield(r, :latent), getfield(r, :theta)
    numerics = tp.numerics
    μ = getfield(r, :summary_lincomb_derived).mean[combinations]
    Σ = latent.lincomb_covariance[combinations, combinations]
    stored = findall(c -> !c.early_stopped, tp.configurations)
    top = maximum(tp.configurations[k].log_posterior for k in stored)
    p = [joint_exp(numerics, (tp.configurations[k].log_posterior + tp.configurations[k].log_weight) - top) for k in stored]
    p = p ./ joint_sum(numerics, p)
    m = [latent.configurations[k].mean[j] for j in picked.nodes, k in stored]
    v = reduce(hcat, [configuration_variances(numerics, tp.configurations[k], latent.configurations[k], picked.nodes)
                      for k in stored])
    return joint_marginal(picked.names, μ, Σ, mixture_moments(numerics, m, v, p), numerics)
end

# The fit without the selection's linear combinations, with its joint marginal.
function with_selection(r::INLAResult, picked)
    latent = getfield(r, :latent)
    n = length(latent.lincombs)
    keep, combinations = 1:(n - length(picked.nodes)), (n - length(picked.nodes) + 1):n
    joint = selection_joint_marginal(r, combinations, picked)
    trimmed = LatentPosterior(latent.configurations, latent.latent, latent.predictor, latent.predictor_moments,
                              latent.fitted_maps, latent.lincombs[keep], latent.lincomb_covariance[keep, keep],
                              latent.numerics)
    replaced = (latent = trimmed, summary_lincomb_derived = getfield(r, :summary_lincomb_derived)[keep, :],
                selection = joint)
    return INLAResult((haskey(replaced, f) ? replaced[f] : getfield(r, f) for f in fieldnames(INLAResult))...)
end

transform_joint(r::INLAResult, A::AbstractMatrix{<:Real}; kwargs...) =
    transform_joint(selection_of(r), A; kwargs...)
joint_marginal_densities(r::INLAResult) = joint_marginal_densities(selection_of(r))
joint_summary(r::INLAResult; kwargs...) = joint_summary(selection_of(r); kwargs...)
joint_sample(rng::AbstractRNG, r::INLAResult, n::Integer; kwargs...) =
    joint_sample(rng, selection_of(r), n; kwargs...)
joint_sample(r::INLAResult, n::Integer; kwargs...) = joint_sample(selection_of(r), n; kwargs...)

function selection_of(r::INLAResult)
    joint = getfield(r, :selection)
    joint === nothing && throw(ArgumentError("the fit has no joint marginal; fit it with inla(...; selection = ...)"))
    return joint
end
