# Excursion sets and contour maps of fitted models: the excursions package's
# excursions.inla and contourmap.inla, with the methods of Bolin and Lindgren
# (2015, Section 3.3) for the latent Gaussian structure: EB and QC on the
# Gaussian approximation at the configuration of highest posterior density,
# and NI, NIQC and iNIQC on the mixture over the fit's θ configurations.
# Docs: docs/src/guide/excursions.md.

# The vector y = A x + offset of a fit's latent term, fixed effect or linear
# predictor ("Predictor"): its rows of latent nodes (`latent`, nothing for
# the predictor) and the posterior marginal of entry i (`marginal(i)`).
function fit_vector(fit::INLAResult, name::AbstractString)
    model, lp, numerics = fit.compiled.model, fit.latent, fit.theta.numerics
    if name == "Predictor"
        return (A = model.A, offset = Vector{Float64}(model.offset), latent = nothing,
                marginal = i -> result_marginal(lp.predictor[i], nothing, numerics))
    end
    blocks = latent_blocks(model)
    k = findfirst(b -> first(b) == name, blocks)
    k === nothing && throw(ArgumentError("the fit has no latent term or fixed effect \"$name\" (nor is it " *
                                         "\"Predictor\"); it has $(join(repr.(first.(blocks)), ", "))"))
    nodes = collect(last(blocks[k]))
    A = sparse(1:length(nodes), nodes, 1.0, length(nodes), nlatent(model))
    return (A = A, offset = zeros(length(nodes)), latent = nodes,
            marginal = i -> result_marginal(lp.latent[nodes[i]], nothing, numerics))
end

# A Σ Aᵀ for the covariance Σ of g, with its constraints, by solves with its
# factor (in blocks of columns).
function projected_covariance(g::ConditionedGaussian, A::SparseMatrixCSC)
    m = size(A, 1)
    S = zeros(m, m)
    At = SparseMatrixCSC(permutedims(A))
    for columns in Iterators.partition(1:m, 256)
        Y = g.chol \ Matrix(At[:, columns])
        isempty(g.constraints) || (Y .-= g.W * (g.S \ (g.constraints.C * Y)))
        S[:, columns] = A * Y
    end
    return (S .+ S') ./ 2
end

# Configuration k's Gaussian approximation of the analysed entries `idx` of
# y: the mean (at the Laplace mode) and sds, and the builder of its
# SequentialGaussian for an order of the entries. Latent nodes of a model
# without linear constraints are integrated on the sparse precision; with
# constraints, or for the predictor, on y's covariance (with the
# constraints), which the solves give for the nodes integrated.
function configuration_gaussian(fit::INLAResult, k::Integer, v, idx::Vector{Int})
    model = fit.compiled.model
    r = fit.theta.configurations[k].laplace
    g = laplace_gaussian(r)
    A = v.A[idx, :]
    mean = A * r.mode .+ v.offset[idx]
    s = model.structure
    Σvalues = pattern_values(s, covariance_on_pattern(g))
    variance = v.latent === nothing ? predictor_variances(s, Σvalues)[idx] :
               Σvalues[s.diagonal_positions][v.latent[idx]]
    sequence = if v.latent !== nothing && isempty(g.constraints)
        order -> precision_sequence(r.mode, g.Q, v.latent[idx[order]])
    else
        order -> covariance_sequence(mean[order], projected_covariance(g, A[order, :]))
    end
    return (mean = mean, sd = sqrt.(max.(variance, 0.0)), sequence = sequence)
end

# Configuration k's own marginals of the entries idx, as the fit mixes them
# (the variational-Bayes corrected means and their sds), for iNIQC.
function configuration_marginals(fit::INLAResult, k::Integer, v, idx::Vector{Int})
    c = fit.latent.configurations[k]
    v.latent === nothing && return c.predictor_mean[idx] .+ v.offset[idx], c.predictor_sd[idx]
    return c.mean[v.latent[idx]], c.sd[v.latent[idx]]
end

const FIT_METHODS = (:EB, :QC, :NI, :NIQC, :iNIQC)

# The configurations a method integrates over and their weights: the one of
# highest posterior density for EB and QC (R-INLA's mode), the fit's mixture
# for the others (the latent nodes' weights, or the predictor's).
function method_configurations(fit::INLAResult, v, method::Symbol)
    tp = fit.theta
    if method in (:EB, :QC)
        keep = findall(c -> !c.early_stopped, tp.configurations)
        return [keep[argmax([tp.configurations[k].log_posterior for k in keep])]], [1.0]
    end
    w = v.latent === nothing ? tp.predictor_weights : tp.weights
    ks = findall(>(0), w)
    return ks, w[ks] ./ sum(w[ks])
end

"""
    excursions([rng,] fit::INLAResult, name; u, method, type = :above, alpha = 1, F_limit = alpha, nodes = nothing,
               u_link = false, max_size = nothing, n_iter = 10_000)
    excursions([rng,] fit::INLAResult, stack::INLAStack, tag; kwargs...)

Excursion sets, contour avoiding sets and contour credible regions of a
fitted model's latent term, fixed effect or linear predictor (`name`, or
`"Predictor"`), or of the predictor rows of a stack's `tag`: the
excursions package's `excursions.inla` (Bolin and Lindgren 2015, 2018). `u`,
`type`, `alpha`, `F_limit`, `nodes` (R's `ind`, the entries of the
component), `max_size` and `n_iter` are as for the Gaussian
[`excursions`](@ref); `u_link = true` gives `u` on the scale of the data, which
each predictor row's link maps to the linear predictor.

`method` handles the posterior's departure from a Gaussian, in increasing
order of accuracy and cost:
* `:EB` (empirical Bayes): the Gaussian approximation at the hyperparameter
  configuration of highest posterior density, `π_G(x | y, θ₀)`;
* `:QC` (quantile correction): the same, each node's level moved so that the
  Gaussian's marginal probabilities are the fit's posterior marginals';
* `:NI` (numerical integration): the mixture of the Gaussian approximations
  over the fit's θ configurations, with its integration weights;
* `:NIQC`: NI with each configuration's levels corrected to the posterior
  marginals;
* `:iNIQC`: NI with each configuration's levels corrected to its own
  marginals, the variational-Bayes corrected Gaussians that the fit mixes.

The Gaussian approximations are those of the fit's Laplace step (at the
mode of `x`), with the model's linear constraints. The nodes are ordered by
the fit's posterior marginals (EB: by the Gaussian's). Latent nodes of a
model without constraints are integrated on the sparse precision; otherwise
the covariance of the nodes integrated is computed, which for many nodes
(thousands) is slow; `F_limit < 1` and `nodes` keep them few.

Returns [`Excursions`](@ref): `mean` and `variance` are the posterior
marginals' (EB: the Gaussian's), and `rho`, `mean` and `variance` are `NaN`
outside `nodes`. R's `excursions.inla` ignores the linear constraints
(sum-to-zero constraints of intrinsic models give it excursion functions of
about one half); this method keeps them. R's EB also orders the nodes by
the posterior marginals, and its QC and NIQC move the levels by variances
that for predictor rows with covariates are not the Gaussian's
([Excursion sets and contour maps](@ref), "Differences from the R
package").
"""
function excursions(rng::AbstractRNG, fit::INLAResult, name::AbstractString; u::Real, method::Symbol,
                    type = :above, alpha::Real = 1.0, F_limit::Real = alpha, nodes = nothing, u_link::Bool = false,
                    max_size::Union{Nothing, Integer} = nothing, n_iter::Integer = 10_000)
    type = excursion_type(type)
    check_probabilities(alpha, F_limit)
    method in FIT_METHODS || throw(ArgumentError("method is one of $(join(FIT_METHODS, ", ")), not $(repr(method))"))
    v = fit_vector(fit, name)
    n = size(v.A, 1)
    idx = analysed_nodes(nodes, n)
    level = fill(Float64(u), n)
    if u_link
        v.latent === nothing || throw(ArgumentError("u_link applies to the linear predictor, \"Predictor\""))
        level = [map_inverse(fit.latent.fitted_maps[i], Float64(u)) for i in 1:n]
    end
    ℓ = level[idx]
    configurations, weights = method_configurations(fit, v, method)
    gaussians = [configuration_gaussian(fit, k, v, idx) for k in configurations]
    marginals = method === :EB ? nothing : [v.marginal(i) for i in idx]
    # The marginal probabilities of exceeding the levels: the posterior's, or
    # (EB) the Gaussian's.
    above = marginals === nothing ? ccdf.(STANDARD_NORMAL, (ℓ .- gaussians[1].mean) ./ gaussians[1].sd) :
            [1 - cdf(m, x) for (m, x) in zip(marginals, ℓ)]
    up = type === :above ? trues(length(idx)) : type === :below ? falses(length(idx)) : above .>= 0.5
    ρ = ifelse.(up, above, 1 .- above)
    components = map(zip(configurations, weights, gaussians)) do (k, w, gk)
        levels = if method in (:QC, :NIQC)
            gk.mean .+ gk.sd .* quantile.(STANDARD_NORMAL, 1 .- above)
        elseif method === :iNIQC
            μk, σk = configuration_marginals(fit, k, v, idx)
            gk.mean .+ gk.sd .* (ℓ .- μk) ./ σk
        else
            ℓ
        end
        # A point mass keeps its level.
        levels = ifelse.(gk.sd .> 0, levels, ℓ)
        (w, gk.sequence, ifelse.(up, levels, -Inf), ifelse.(up, Inf, levels))
    end
    F, F_error = excursion_function(rng, ρ, components; F_limit, n_iter, max_size)
    expand(x) = (y = fill(NaN, n); y[idx] = x; y)
    mean, variance = marginals === nothing ? (gaussians[1].mean, gaussians[1].sd .^ 2) :
                     (Statistics.mean.(marginals), var.(marginals))
    sides = falses(n)
    sides[idx] = up
    return excursion_result(type, u, alpha, F_limit, method, n_iter, idx, F, F_error, sides, expand(ρ), expand(mean),
                            expand(variance), level)
end

function excursions(rng::AbstractRNG, fit::INLAResult, stack::INLAStack, tag::AbstractString; nodes = nothing,
                    kwargs...)
    rows = stack_index(stack, tag).data
    return excursions(rng, fit, "Predictor"; nodes = nodes === nothing ? rows : rows[nodes], kwargs...)
end

excursions(fit::INLAResult, args...; kwargs...) = excursions(Random.default_rng(), fit, args...; kwargs...)

"""
    contour_map([rng,] fit::INLAResult, name; method = :QC, n_levels = nothing, levels = nothing, type = :standard,
                compute_F = true, measures = (), alpha = 1, F_limit = alpha, nodes = nothing, n_iter = 10_000)
    contour_map([rng,] fit::INLAResult, stack::INLAStack, tag; kwargs...)

The contour map of a fitted model's latent term, fixed effect or linear
predictor (`name`, or `"Predictor"`), or of the predictor rows of a stack's
`tag`, and its uncertainty: the excursions package's `contourmap.inla`
(Bolin and Lindgren 2017). The other arguments are as for the Gaussian
[`contour_map`](@ref). With `method = :QC`, the map is of the posterior
means, and the measures use the Gaussian approximation at the configuration
of highest posterior density with each limit moved so that its marginal
probabilities are the posterior marginals'; with `method = :EB`, the map
and the measures are that Gaussian's.
"""
function contour_map(rng::AbstractRNG, fit::INLAResult, name::AbstractString; method::Symbol = :QC,
                     n_levels::Union{Nothing, Integer} = nothing, levels = nothing, type::Symbol = :standard,
                     compute_F::Bool = true, measures = (), alpha::Real = 1.0, F_limit::Real = alpha, nodes = nothing,
                     n_iter::Integer = 10_000)
    (levels === nothing) == (n_levels === nothing) && throw(ArgumentError("give n_levels or levels"))
    method in (:EB, :QC) || throw(ArgumentError("method is :EB or :QC for a contour map, not $(repr(method))"))
    v = fit_vector(fit, name)
    n = size(v.A, 1)
    idx = analysed_nodes(nodes, n)
    configurations, _ = method_configurations(fit, v, method)
    g = configuration_gaussian(fit, only(configurations), v, idx)
    if method === :EB
        f = g.mean
        marginal_cdf = (j, x) -> cdf(STANDARD_NORMAL, (x - f[j]) / g.sd[j])
        correct = (j, x) -> x
    else
        marginals = [v.marginal(i) for i in idx]
        f = Statistics.mean.(marginals)
        marginal_cdf = (j, x) -> cdf(marginals[j], x)
        correct = (j, x) -> isfinite(x) ? g.mean[j] + g.sd[j] * quantile(STANDARD_NORMAL, cdf(marginals[j], x)) : x
    end
    return contour_map_result(rng, f, idx, n, levels, n_levels, type, method, compute_F, measures, alpha,
                              F_limit, n_iter, g.sequence, marginal_cdf, correct)
end

function contour_map(rng::AbstractRNG, fit::INLAResult, stack::INLAStack, tag::AbstractString; nodes = nothing,
                     kwargs...)
    rows = stack_index(stack, tag).data
    return contour_map(rng, fit, "Predictor"; nodes = nodes === nothing ? rows : rows[nodes], kwargs...)
end

contour_map(fit::INLAResult, args...; kwargs...) = contour_map(Random.default_rng(), fit, args...; kwargs...)
