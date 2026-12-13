# Group cross-validation (GCPO): π(yᵢ | y₋ᵢ), where a group Iᵢ ∋ i of
# observations is removed from the joint Gaussian approximation of their
# predictors. Docs: docs/src/guide/inla.md.

"""
    GCPOOptions(; num_level_sets = -1, size_max = 32, min_overlap = 0, strategy = :posterior,
                epsilon = 0.005, prior_diagonal = 1e-4, correct_hyperpar = true, remove_fixed = true,
                type_cv = :single, groups = nothing, selection = nothing, group_selection = nothing,
                friends = nothing, weights = nothing, keep = nothing, remove = nothing)

R-INLA's `control.gcpo`, with its defaults.

* `num_level_sets`: the group of observation i collects the observations
  whose predictors are most correlated with i's, adding whole level sets of
  |correlation| until their summed `weights` (default 1 each) exceed
  `num_level_sets`. A value ≤ 0 gives singleton groups, i.e. leave-one-out,
  or with `friends` each row's group is the row and its friends, as in
  R-INLA.
* `size_max`: the largest group size (≤ 0 for no limit).
* `min_overlap`: candidates must share at least this many latent nodes or
  graph neighbours with i, ignoring fixed effects and terms with ≤ 24 nodes.
* `strategy`: correlations from the Gaussian approximation at the θ-mode
  (`:posterior`) or from the latent prior (`:prior`). R-INLA's posterior
  strategy takes the approximation it computed last before the skewness
  corrections, at the last point of its Hessian's finite differences rather
  than at the mode (a bug of R-INLA: its correlations differ from the mode's
  by up to 10⁻², which changes some groups); both numerics take the mode.
  The prior strategy adds
  `prior_diagonal` and removes the nodes of the terms in `remove` (or of all
  terms not in `keep`) and, if `remove_fixed`, single-node blocks such as
  fixed effects. Terms are named as in the model.
* `epsilon`: correlations whose Fisher transforms differ by less than this are
  in the same level set.
* `correct_hyperpar`: reweight configurations by `1/GCPOₖ`, towards
  `π(θ | y₋ᵢ)`.
* `type_cv`: `:single` for the density of yᵢ, or `:joint` for that of the
  whole group.
* `groups`: user-given groups (vectors of rows), replacing the construction.
* `selection`: the rows to compute GCPO for (default: all observed rows).
* `group_selection`: the only rows allowed in groups.
* `friends`: for each row, rows to add to every group that contains it
  (with level sets), or its group with it (without); not with `groups`.
"""
Base.@kwdef struct GCPOOptions
    num_level_sets::Int = -1
    size_max::Int = 32
    min_overlap::Int = 0
    strategy::Symbol = :posterior
    epsilon::Float64 = 0.005
    prior_diagonal::Float64 = 1e-4
    correct_hyperpar::Bool = true
    remove_fixed::Bool = true
    type_cv::Symbol = :single
    groups::Union{Nothing, Vector{Vector{Int}}} = nothing
    selection::Union{Nothing, Vector{Int}} = nothing
    group_selection::Union{Nothing, Vector{Int}} = nothing
    friends::Union{Nothing, Vector{Vector{Int}}} = nothing
    weights::Union{Nothing, Vector{Float64}} = nothing
    keep::Union{Nothing, Vector{String}} = nothing
    remove::Union{Nothing, Vector{String}} = nothing
end

"""
    GCPOGroup(idx, corr)

The rows `idx` (sorted) of a group, and each one's correlation with the
group's own observation, as used to build it. User-given groups have `NaN`
correlations.
"""
struct GCPOGroup
    idx::Vector{Int}
    corr::Vector{Float64}
end

# Whether two |correlations| belong to the same level set (GMRFLib_equal_cor).
function equal_correlation(c1, c2, epsilon)
    abs(c1 - c2) > sqrt(epsilon) && return false
    limit = 1.0 - Float64(eps(Float32))
    fisher(c) = log((1.0 + c) / (1.0 - c))
    return abs(fisher(c_truncate(c1, -limit, limit)) - fisher(c_truncate(c2, -limit, limit))) < epsilon
end

# Latent nodes ignored when counting overlaps: fixed effects and the nodes of
# terms with at most 24 nodes.
function fixed_latent_nodes(model::LatentGaussianModel)
    fixed = falses(nlatent(model))
    fixed[model.ranges[end]] .= true
    for r in model.ranges[1:(end - 1)]
        length(r) <= 24 && (fixed[r] .= true)
    end
    return fixed
end

# The observed rows sharing at least `min_overlap` latent nodes with `node`'s
# non-fixed latent support and its neighbours in the latent prior graph.
function overlap_candidates(node, rows, At, graph, fixed, min_overlap)
    support = Set{Int}()
    for l in rowvals(At[:, node])
        fixed[l] && continue
        push!(support, l)
        for k in nzrange(graph, l)
            m = rowvals(graph)[k]
            fixed[m] || iszero(nonzeros(graph)[k]) || push!(support, m)
        end
    end
    isempty(support) && return rows
    return [r for r in rows if r == node || count(in(support), rowvals(At[:, r])) >= min_overlap]
end

# One group by level sets of |correlation| (the core of GMRFLib_gcpo_build).
function level_set_group(node, candidates, cor, W, legal, options)
    target = abs(options.num_level_sets)
    cor_abs = abs.(cor)
    idx, val = Int[], Float64[]
    done, magnify, attempts = false, 1.0, 0
    while !done
        (attempts += 1) < 1000 || error("GCPO group construction did not terminate")
        empty!(idx)
        empty!(val)
        size = min(length(candidates), floor(Int, magnify * (target + 4)))
        magnify = min(10.0, 1.5 * magnify)
        largest = top_indices(cor_abs, size)
        sumw = W[node]
        previous_abs = 1.0
        previous = candidates[largest[1]]
        push!(idx, previous)
        push!(val, previous_abs)
        for l in largest[2:end]
            done && break
            new = candidates[l]
            if legal(new)
                if !equal_correlation(cor_abs[l], previous_abs, options.epsilon)
                    if sumw >= target
                        done = true
                    else
                        sumw += W[new]
                        previous, previous_abs = new, cor_abs[l]
                        push!(idx, new)
                        push!(val, cor[l])
                    end
                else
                    cor_abs[l] = previous_abs
                    cor[l] = (cor[l] >= 0.0 ? 1.0 : -1.0) * previous_abs
                    push!(idx, new)
                    push!(val, cor[l])
                    if W[new] > W[previous]
                        sumw += W[new] - W[previous]
                        previous = new
                    end
                end
            end
            if !done && (sumw > target || (options.size_max > 0 && length(idx) >= options.size_max))
                done = true
            end
            length(idx) >= length(candidates) && (done = true)
        end
    end
    return idx, val
end

"""
    gcpo_groups(model, build, rows, options; prior_precision)

The GCPO groups of all predictor rows (empty for rows not selected) as
[`GCPOGroup`](@ref)s. `rows` are the observed rows. With level sets,
correlations come from the [`ConditionedGaussian`](@ref) `build` (the
approximation at the θ-mode); `prior_precision` is the latent prior
precision at the mode, for the overlap graph.
"""
function gcpo_groups(model::LatentGaussianModel, build::ConditionedGaussian, rows::Vector{Int}, options::GCPOOptions;
                     prior_precision::SparseMatrixCSC)
    n = npredictor(model)
    groups = [GCPOGroup(Int[], Float64[]) for _ in 1:n]
    options.groups !== nothing && options.friends !== nothing &&
        throw(ArgumentError("GCPO takes `groups` or `friends`, not both"))
    given = options.groups === nothing ? friend_groups(options) : options.groups
    if given !== nothing
        for (i, g) in enumerate(given)
            idx = sort(unique(g))
            isempty(idx) || i in idx || (idx = sort([idx; i]))
            groups[i] = GCPOGroup(idx, fill(NaN, length(idx)))
        end
        return groups
    end
    selection = options.selection === nothing ? rows : options.selection
    if options.num_level_sets <= 0
        for i in selection
            groups[i] = GCPOGroup([i], [1.0])
        end
        return groups
    end
    W = ones(n)
    options.weights === nothing || (W[eachindex(options.weights)] .= options.weights)
    legal = options.group_selection === nothing ? (_ -> true) : in(Set(options.group_selection))
    At = sparse(model.A')
    s = model.structure
    variances = predictor_variances(s, pattern_values(s, covariance_on_pattern(build)))
    # the smallest sd of the observations' rows (with a predictor matrix, the APredictor rows)
    nobs = model.n_apredictor > 0 ? model.n_apredictor : n
    min_sd = sqrt(minimum(view(variances, 1:nobs)))
    isd = 1.0 ./ sqrt.(variances)
    fixed = fixed_latent_nodes(model)
    for node in selection
        Sa = conditioned_solve(build, Vector(At[:, node]))
        tol = 1.0e-3 * min_sd / isd[node]
        Sa[abs.(Sa) .<= tol] .= 0.0
        candidates = options.min_overlap == 0 ? rows :
                     overlap_candidates(node, rows, At, prior_precision, fixed, options.min_overlap)
        cor = [c == node ? 1.0 : c_truncate(dot(At[:, c], Sa) * (isd[node] * isd[c]), -1.0, 1.0) for c in candidates]
        idx, val = length(candidates) == 1 ? ([node], [1.0]) : level_set_group(node, candidates, cor, W, legal, options)
        if options.friends !== nothing
            for i in copy(idx), friend in get(options.friends, i, Int[])
                (1 <= friend <= n && !(friend in idx)) || continue
                k = findfirst(==(friend), candidates)
                push!(idx, friend)
                push!(val, k === nothing ?
                           c_truncate(dot(At[:, friend], Sa) * (isd[node] * isd[friend]), -1.0, 1.0) : cor[k])
            end
        end
        if !(node in idx)
            push!(idx, node)
            push!(val, 1.0)
        end
        p = sortperm(idx)
        groups[node] = GCPOGroup(idx[p], val[p])
    end
    return groups
end

# Without level sets (num_level_sets ≤ 0) R-INLA turns friends into groups:
# each row's group is the row and its friends (rinla/R/sections.R).
friend_groups(options::GCPOOptions) =
    options.num_level_sets <= 0 && options.friends !== nothing ?
    [sort(unique([i; f])) for (i, f) in enumerate(options.friends)] : nothing

"""
    gcpo_build_gaussian(model, mode, options)

The Gaussian whose correlations define the groups: the approximation at the
θ-mode, `mode` (`:posterior`), or the latent prior at the mode with
`prior_diagonal` added and removed nodes pinned by a diagonal of `1/ε`
(`:prior`), under the latent constraints.
"""
function gcpo_build_gaussian(model::LatentGaussianModel, mode::LaplaceResult, options::GCPOOptions)
    options.strategy === :posterior && return laplace_gaussian(mode)
    options.strategy === :prior || throw(ArgumentError("GCPO strategy must be :posterior or :prior"))
    N = nlatent(model)
    keep = trues(N)
    blocks = [(t.name, r) for (t, r) in zip(model.terms, model.ranges)]
    append!(blocks, [(name, model.ranges[end][j:j]) for (j, name) in enumerate(model.fixed.names)])
    names = first.(blocks)
    for name in something(options.remove, String[])
        name in names || throw(ArgumentError("GCPO: no latent block named `$name`"))
    end
    for name in something(options.keep, String[])
        name in names || throw(ArgumentError("GCPO: no latent block named `$name`"))
    end
    for (name, r) in blocks
        options.remove !== nothing && name in options.remove && (keep[r] .= false)
        options.keep !== nothing && !(name in options.keep) && (keep[r] .= false)
        options.remove_fixed && length(r) == 1 && (keep[r] .= false)
    end
    Q = copy(mode.prior_precision)
    rows, values = rowvals(Q), nonzeros(Q)
    for j in 1:N, k in nzrange(Q, j)
        values[k] *= (keep[rows[k]] ? 1.0 : 0.0) * (keep[j] ? 1.0 : 0.0)
        rows[k] == j && (values[k] = (values[k] + (keep[j] ? 0.0 : 1.0 / eps())) + options.prior_diagonal)
    end
    return ConditionedGaussian(Q, zeros(N), model.constraints; δ = laplace_gaussian(mode).δ)
end

# The low-rank factor B with BBᵀ ≈ S, keeping eigenvalues ≥ tol·max
# (GMRFLib_gsl_low_rank).
function low_rank_factor(S::AbstractMatrix, tol::Real)
    F = eigen(Symmetric(S))
    λ, U = reverse(F.values), reverse(F.vectors; dims = 2)
    m = something(findfirst(<(tol * λ[1]), λ), length(λ) + 1) - 1
    return U[:, 1:m] .* sqrt.(λ[1:m])'
end

# The inverse of a diagonal precision, with eigenvalues floored at the smallest
# positive one (GMRFLib_gsl_ensure_spd_inverse).
function spd_inverse_diagonal(q::AbstractVector)
    smax = maximum(q)
    smax > 0 || return fill(Inf, length(q))
    smin = minimum(s for s in q if s > 0)
    floor = (smin / smax) * smax
    return [1.0 / c_fmax(floor, s) for s in q]
end

# SPD projection and inverse of the full cavity precision Qz = I - B'HB under
# ExactNumerics, flooring any non-positive eigenvalues at the smallest positive one.
function spd_matrix_and_inverse(Q::AbstractMatrix)
    F = eigen(Symmetric(Q))
    λ = F.values
    smax = maximum(λ)
    if smax <= 0
        n = length(λ)
        return Matrix(Diagonal(fill(eps(), n))), Matrix(Diagonal(fill(Inf, n)))
    end
    smin = minimum(v for v in λ if v > 0)
    λ_spd = [c_fmax(smin, v) for v in λ]
    U = F.vectors
    return Matrix(Symmetric(U * Diagonal(λ_spd) * U')), Matrix(Symmetric(U * Diagonal(1.0 ./ λ_spd) * U'))
end

# log N(x; μ, Q⁻¹) (GMRFLib_gsl_ldnorm).
function log_normal_density(x, μ, Q)
    r = x - μ
    return (-length(x) * 1.83787706640934548356065947281 + logdet(cholesky(Symmetric(Q))) - dot(r, Q * r)) * 0.5
end

"""
    gcpo_configuration(model, θ, predictor_mode, predictor_mean, predictor_variance, groups, covariance, options, numerics;
                       control = ControlINLA())

Per-θ GCPO (`GMRFLib_gcpo`) for every row with a group. Predictors at the
Laplace mode, their VB-corrected means and variances, and `covariance(i, j)`
(`i < j`, the covariance `aⱼᵀ Σ aᵢ` of two predictors, only called for groups
of two or more) describe the Gaussian approximation.

For a group I with covariance S ≈ BBᵀ, each likelihood is expanded at the
mode as `a + bη - ½cη²` (`c ≥ ε`). Removing them gives `z ~ N(μz, Qz⁻¹)`,
`Qz = diag(1 - (BᵀHB)ₗₗ)` with `H = diag(c)`, `μz = Qz⁻¹Bᵀ(Hm - b)`, and the
predictors `m + Bμz` with covariance `BQz⁻¹Bᵀ`; the VB shift is added back.
`:single` integrates `π(yᵢ | η)` against row i's marginal by Gauss–Hermite
quadrature under the likelihood-tilted Gaussian. `:joint` evaluates
`log π(y_I | y₋I)` by Laplace's method in `z`.

Returns per-row `value`, `pit`, `kld` (to the full-data marginal), `mean`, `sd`
and the log weight correction `κ = -log value` (0 without `correct_hyperpar`),
`NaN` for rows without a group. Under [`INLACompat`](@ref) the expansions,
the quadrature and the logarithms round as in R-INLA's build, the expansions
with the fit's finite differences (`control`'s `stencil` and `step_len`).
"""
function gcpo_configuration(model::LatentGaussianModel, θ, predictor_mode, predictor_mean, predictor_variance,
                            groups::Vector{GCPOGroup}, covariance, options::GCPOOptions, numerics::Numerics;
                            control::ControlINLA = ControlINLA())
    n = npredictor(model)
    compat = numerics isa INLACompat
    method = newton_derivative_method(model, numerics, control)
    a, b, c = zeros(n), zeros(n), zeros(n)
    terms = Vector{Union{Nothing, ObservationTerm}}(nothing, n)
    coefficients = compat ? inla_taylor_coefficients : taylor_coefficients
    expand(t, x) = coefficients(term_derivatives(t, x, method)..., x, t.weight; cmin = eps())
    log_ = compat ? amath_log : log
    foreach_observation(model, θ, numerics) do row, t
        terms[row] = t
        a[row], b[row], c[row] = expand(t, predictor_mode[row])
    end
    out = (value = fill(NaN, n), pit = fill(NaN, n), kld = fill(NaN, n), mean = fill(NaN, n), sd = fill(NaN, n),
           correction = zeros(n))
    variance = predictor_variance
    predictor_sd = sqrt.(variance)
    for node in 1:n
        I = groups[node].idx
        ng = length(I)
        ng == 0 && continue
        S = Matrix(Diagonal(variance[I]))
        for i in 1:ng, j in (i + 1):ng
            f = predictor_sd[I[i]] * predictor_sd[I[j]]
            S[i, j] = S[j, i] = c_truncate(covariance(I[i], I[j]) / f, -1.0, 1.0) * f
        end
        at = findfirst(==(node), I)
        m0 = predictor_mode[I]
        B = low_rank_factor(S, GSL_ROOT3_DBL_EPSILON)
        cc, bb = c[I], b[I]
        zb = B' * (cc .* m0 .- bb)
        if compat
            qq = [c_fmax(0.0, 1.0 - sum((B[i, l] * cc[i]) * B[i, l] for i in 1:ng)) for l in axes(B, 2)]
            ss = spd_inverse_diagonal(qq)
            zmean = ss .* zb
            μ = m0 .+ B * zmean
            m = μ[at] + (predictor_mean[node] - predictor_mode[node])
            s = sqrt(c_fmax(eps(), sum((B[at, l] * ss[l]) * B[at, l] for l in axes(B, 2))))
            QQ_joint = Diagonal(qq)
        else
            Qz_raw = Diagonal(ones(size(B, 2))) - B' * Diagonal(cc) * B
            Qz, Qz_inv = spd_matrix_and_inverse(Qz_raw)
            zmean = Qz_inv * zb
            μ = m0 .+ B * zmean
            m = μ[at] + (predictor_mean[node] - predictor_mode[node])
            b_at = @view B[at, :]
            s = sqrt(c_fmax(eps(), dot(b_at, Qz_inv * b_at)))
            QQ_joint = Qz
        end
        v = variance[node]
        out.mean[node], out.sd[node] = m, s
        out.kld[node] = 0.5 * (s^2 / v - 1.0 + (m - predictor_mean[node])^2 / v + log_(v / s^2))
        t = terms[node]
        t === nothing && continue
        if options.type_cv === :single
            z, w = ghq15(numerics)
            ll_prec, ll_mean = c[node], b[node] / c[node]
            lp_prec, lp_mean = 1.0 / s^2, m
            loc_prec = lp_prec + ll_prec
            loc_sd = 1.0 / sqrt(loc_prec)
            loc_mean = (compat ? fma(lp_prec, lp_mean, ll_mean * ll_prec) : lp_prec * lp_mean + ll_prec * ll_mean) /
                       loc_prec
            F(x) = observation_has_pit(t) ? observation_cdf(t, x, numerics) : NaN
            ll = compat ? loglik_values(t, [fma(loc_sd, zj, loc_mean) for zj in z]) : Float64[]
            val = pit = 0.0
            for j in eachindex(z)
                if compat
                    x = fma(loc_sd, z[j], loc_mean)
                    lw = fma(lp_prec * -0.5, (x - lp_mean) * (x - lp_mean), (z[j] * z[j]) * 0.5) + amath_log(w[j])
                    val += amath_exp(fma(t.weight, ll[j], lw))
                    pit = fma(t.weight * F(x), amath_exp(lw), pit)
                else
                    x = loc_mean + loc_sd * z[j]
                    lw = -0.5 * lp_prec * (x - lp_mean)^2 + 0.5 * z[j]^2 + log(w[j])
                    val += exp(t.weight * t(x) + lw)
                    pit += t.weight * F(x) * exp(lw)
                end
            end
            scale = sqrt(lp_prec / loc_prec)
            out.value[node], out.pit[node] = val * scale, pit * scale
            options.correct_hyperpar && (out.correction[node] = -log_(out.value[node]))
        elseif options.type_cv === :joint
            log_value = joint_group_density(I, m0, B, QQ_joint, zmean, a, b, c, terms, expand)
            out.value[node] = exp(log_value)
            options.correct_hyperpar && (out.correction[node] = -log_value)
        else
            throw(ArgumentError("GCPO type_cv must be :single or :joint"))
        end
    end
    return out
end

# log π(y_I | y₋I) for the joint GCPO: Newton iterations in z (at most 100,
# until the RMS change is below 1e-6), re-expanding each likelihood at
# x = Bz + m₀, then Laplace's approximation.
function joint_group_density(I, m0, B, QQ::AbstractMatrix, zmean, a, b, c, terms, expand)
    zstar = zeros(size(B, 2))
    x = copy(m0)
    bb, cc = b[I], c[I]
    lla = sum(a[I[i]] + x[i] * (bb[i] - 0.5 * x[i] * cc[i]) for i in eachindex(I))
    Qstar = Matrix(QQ)
    for iteration in 0:99
        previous = copy(zstar)
        if iteration > 0
            x = B * zstar .+ m0
            lla = 0.0
            for (i, row) in enumerate(I)
                ai, bb[i], cc[i] = terms[row] === nothing ? (0.0, 0.0, 0.0) : expand(terms[row], x[i])
                lla += ai + x[i] * (bb[i] - 0.5 * x[i] * cc[i])
            end
        end
        Qstar = B' * Diagonal(cc) * B + QQ
        rhs = B' * (bb .- cc .* m0) + QQ * zmean
        zstar = cholesky(Symmetric(Qstar)) \ rhs
        iteration > 0 && sqrt(sum(abs2, zstar .- previous) / length(zstar)) < 1.0e-6 && break
    end
    lla += log_normal_density(zstar, zmean, Matrix(QQ))
    return lla - log_normal_density(zstar, zstar, Qstar)
end

"""
    mix_gcpo(per_config, p, n, numerics = ExactNumerics(); κmax)

Mix per-θ GCPO results over the configurations with weights `p`, each
reweighted by `exp(κₖ - κmax)` (R-INLA), so that with the hyperparameter
correction GCPO is the harmonic mean `Σp / Σ(p/GCPOₖ)`. `κmax` is each row's
largest correction, by default over `per_config`. Under
[`INLACompat`](@ref) the sums are R-INLA's fused multiply-adds, with
libamath's `exp`.
"""
function mix_gcpo(per_config, p, n, numerics::Numerics = ExactNumerics();
                  κmax = [reduce(c_fmax, (r.correction[i] for r in per_config)) for i in 1:n])
    compat = numerics isa INLACompat
    out = (gcpo = fill(NaN, n), pit = fill(NaN, n), kld = fill(NaN, n), mean = fill(NaN, n), sd = fill(NaN, n))
    for i in 1:n
        isnan(per_config[1].mean[i]) && continue
        num = num_pit = one = kld = mean = second = 0.0
        for (k, r) in enumerate(per_config)
            if compat
                e = amath_exp(r.correction[i] - κmax[i])
                num = fma(r.value[i] * p[k], e, num)
                num_pit = fma(r.pit[i] * p[k], e, num_pit)
                one = fma(p[k], e, one)
                kld = fma(r.kld[i] * p[k], e, kld)
                mean = fma(r.mean[i] * p[k], e, mean)
                second = fma(fma(r.sd[i], r.sd[i], r.mean[i] * r.mean[i]) * p[k], e, second)
            else
                e = exp(r.correction[i] - κmax[i])
                num += r.value[i] * p[k] * e
                num_pit += r.pit[i] * p[k] * e
                one += p[k] * e
                kld += r.kld[i] * p[k] * e
                mean += r.mean[i] * p[k] * e
                second += (r.sd[i]^2 + r.mean[i]^2) * p[k] * e
            end
        end
        out.gcpo[i], out.pit[i], out.kld[i] = num / one, num_pit / one, kld / one
        out.mean[i] = mean / one
        variance = compat ? fma(-out.mean[i], out.mean[i], second / one) : second / one - out.mean[i]^2
        out.sd[i] = sqrt(c_fmax(0.0, variance))
    end
    return out
end

"""
    model_gcpo(model, θposterior, latent, options = GCPOOptions())

R-INLA's GCPO: groups built once (at the θ-mode), per-θ values from
[`gcpo_configuration`](@ref), mixed with the 0.999-pruned weights. Returns
`gcpo`, `pit`, `kld`, `mean`, `sd` (one entry per predictor row, `missing`
for rows without a group), the [`GCPOGroup`](@ref)s and `type_cv`.
R-INLA reports `kld`, `mean` and `sd` as 0 for rows without a group.
"""
function model_gcpo(model::LatentGaussianModel, tp::ThetaPosterior, lp::LatentPosterior,
                    options::GCPOOptions = GCPOOptions())
    return with_serial_numerics(tp.numerics) do
        numerics = tp.numerics
        rows = Int[]
        for block in model.observations, (i, row) in enumerate(block.rows)
            iszero(block.weights[i]) || push!(rows, row)
        end
        sort!(rows)
        centre = findfirst(c -> all(iszero, c.z), tp.configurations)
        mode = centre === nothing ?
               laplace(model, tp.mode.θ; numerics = numerics, tolerance = newton_tolerance(tp.control, numerics),
                       control = tp.control) : tp.configurations[centre].laplace
        groups = gcpo_groups(model, gcpo_build_gaussian(model, mode, options), rows, options;
                             prior_precision = mode.prior_precision)
        configs = findall(>(0), tp.weights)
        At = sparse(model.A')
        function per_configuration(k)
            conf = isassigned(lp.configurations, k) ? lp.configurations[k] :
                   latent_configuration(model, tp.configurations[k], Int[], spzeros(nlatent(model), 0);
                                        numerics = numerics)
            g = vb_variance_gaussian(laplace_gaussian(tp.configurations[k].laplace), conf.vb_variance)
            solves = Dict{Int, Vector{Float64}}()
            covariance(i, j) = dot(At[:, j], get!(() -> conditioned_solve(g, Vector(At[:, i])), solves, i))
            return gcpo_configuration(model, tp.configurations[k].θ, conf.predictor_mode, conf.predictor_mean,
                                      conf.predictor_variance, groups, covariance, options, numerics;
                                      control = tp.control)
        end
        n = npredictor(model)
        if numerics isa INLACompat
            # R-INLA scales the corrections by their largest value over every
            # configuration of the design, early-stopped ones included.
            every = map(per_configuration, eachindex(tp.configurations))
            κmax = [reduce(c_fmax, (r.correction[i] for r in every)) for i in 1:n]
            mixed = mix_gcpo(every[configs], tp.weights[configs], n, numerics; κmax = κmax)
        else
            mixed = mix_gcpo(map(per_configuration, configs), tp.weights[configs], n)
        end
        return (gcpo = with_missing(mixed.gcpo), pit = with_missing(mixed.pit), kld = with_missing(mixed.kld),
                mean = with_missing(mixed.mean), sd = with_missing(mixed.sd), groups = groups,
                type_cv = String(options.type_cv))
    end
end
