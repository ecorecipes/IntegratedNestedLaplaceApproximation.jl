# Contour maps and their quality measures (Bolin and Lindgren 2017): the
# contour map of a field's mean, its contour map function and the measures
# P0, P1 and P2 of how well it describes the field's distribution, for
# Gaussian models given by a mean and a sparse precision: the excursions
# package's `contourmap`. Fits: excursions/fits.jl. Docs:
# docs/src/guide/excursions.md.

"""
    ContourMap

The result of [`contour_map`](@ref): the contour map of the mean `mean` of
the nodes analysed (`nodes`) with contour levels `levels` (`u₁ < … < u_K`):

* `G`: the level set of each node, `k` where `u_k ≤ mean < u_{k+1}`
  (`0` below `u₁`, `K` above `u_K`), `-1` for the nodes not analysed;
* `level_values`: the value associated with each level set, `u_k^e`, the
  midpoint of its levels (for `k = 0` and `K` the levels are extended by
  the spacing of the outer ones, by the range of `mean` if `K = 1`); `map`
  is `level_values[G .+ 1]` (`NaN` for the nodes not analysed);
* `F`: the contour map function, the largest `1 - α` for which the node is
  in the joint contour avoiding set `C_{u,α}` (`NaN` where below
  `1 - F_limit`; `nothing` if not computed), with its Monte Carlo standard
  error `F_error` and the marginal probabilities `rho` of each node's level
  set; `M` the contour avoiding sets at `alpha`, the level set of the nodes
  in `C_{u,α}` and `-1` for the others;
* `measures`: the quality measures computed, as a named tuple: `P0`, the
  mean of `F`; `P1`, the probability that every crossing of a level `u_k`
  lies in the level sets on either side, `G_{k-1} ∪ G_k`; `P2`, that every
  crossing of `u_k^e` lies in `G_k`; `P1_error` and `P2_error`, their Monte
  Carlo standard errors; and `P0_bound`, `P1_bound` and `P2_bound`, the
  upper bounds from the marginal probabilities.
"""
struct ContourMap
    levels::Vector{Float64}
    level_values::Vector{Float64}
    G::Vector{Int}
    map::Vector{Float64}
    nodes::Vector{Int}
    mean::Vector{Float64}
    type::Symbol
    method::Symbol
    alpha::Float64
    F_limit::Float64
    n_iter::Int
    F::Union{Nothing, Vector{Float64}}
    F_error::Union{Nothing, Vector{Float64}}
    M::Union{Nothing, Vector{Int}}
    rho::Union{Nothing, Vector{Float64}}
    measures::NamedTuple
end

function Base.show(io::IO, ::MIME"text/plain", c::ContourMap)
    print(io, "ContourMap: ", length(c.levels), " levels (", c.type, ", method ", c.method, ") over ",
          length(c.nodes), " nodes")
    values = ("$k = $(round(v; sigdigits = 4))" for (k, v) in pairs(c.measures))
    isempty(c.measures) || print(io, "; ", join(values, ", "))
end

const CONTOUR_MEASURES = (:P0, :P1, :P2, :P0_bound, :P1_bound, :P2_bound)

"""
    contour_levels(f, n_levels, type)

`n_levels` contour levels for the values `f`: `:standard`, equally spaced
strictly between the smallest and the largest value, `(K + 1)` intervals;
`:equalarea`, the values below which `k/(K + 1)` of them lie (the sorted
values interpolated at position `n k/(K + 1)`), so that the level sets are
about equally large.
"""
function contour_levels(f::AbstractVector, n_levels::Integer, type::Symbol)
    n_levels >= 1 || throw(ArgumentError("n_levels must be positive"))
    K = n_levels
    if type === :standard
        lo, hi = extrema(f)
        return [lo + k * (hi - lo) / (K + 1) for k in 1:K]
    elseif type === :equalarea
        s, n = sort(f), length(f)
        function at(position)
            j = clamp(floor(Int, position), 1, n)
            return j == n ? s[n] : s[j] + (position - j) * (s[j + 1] - s[j])
        end
        return [at(n * k / (K + 1)) for k in 1:K]
    end
    throw(ArgumentError("type is :standard or :equalarea (give R's \"pretty\" levels with `levels`), " *
                        "not $(repr(type))"))
end

# The values u_k^e of the level sets G_0, …, G_K of the levels u for values
# f (Bolin and Lindgren 2017, Section 2.2): the midpoints of each set's
# levels, the outer levels extended by the spacing of the outer pair (by the
# range of f for a single level).
function level_set_values(u::AbstractVector, f::AbstractVector)
    K = length(u)
    lo, hi = K == 1 ? (u[1] - (maximum(f) - minimum(f)), u[1] + (maximum(f) - minimum(f))) :
             (2u[1] - u[2], 2u[K] - u[K - 1])
    v = [lo; u; hi]
    return [(v[k] + v[k + 1]) / 2 for k in 1:(K + 1)]
end

# The limits for node values in level set j of the contour map function (the
# set itself), and of the measures P1 (u_{j-1} to u_{j+2}) and P2 (u_{j-1}^e
# to u_{j+1}^e); levels and values outside the map are ∓∞.
function contour_limits(G::AbstractVector{<:Integer}, u::AbstractVector, ue::AbstractVector, kind::Symbol)
    K = length(u)
    level(k) = k < 1 ? -Inf : k > K ? Inf : u[k]
    value(k) = k < 0 ? -Inf : k > K ? Inf : ue[k + 1]
    kind === :F && return level.(G), level.(G .+ 1)
    kind === :P1 && return level.(G .- 1), level.(G .+ 2)
    return value.(G .- 1), value.(G .+ 1)
end

# A joint probability of all the nodes, integrated in increasing order of
# their marginal probabilities ρ, the least likely first.
function joint_probability(rng::AbstractRNG, sequence, a, b, ρ; n_iter::Integer)
    order = sortperm(ρ)
    P, E = nested_probabilities(rng, sequence(order), a[order], b[order]; n_iter)
    return isempty(P) ? (1.0, 0.0) : (P[end], E[end])
end

# The contour map, its function and measures: the values `f` of the analysed
# nodes `idx` (of n) whose map it is, their marginal distribution functions
# `marginal_cdf(j, x)`, the joint Gaussian's sequence builder, and a
# correction of each limit for it (QC; the identity for EB).
function contour_map_result(rng, f, idx, n, levels, n_levels, type, method, compute_F, measures, alpha, F_limit,
                            n_iter, sequence, marginal_cdf, correct)
    measures = collect(Symbol, measures)
    all(in(CONTOUR_MEASURES), measures) ||
        throw(ArgumentError("measures are among $(join(CONTOUR_MEASURES, ", ")), not $(join(measures, ", "))"))
    check_probabilities(alpha, F_limit)
    u = levels === nothing ? contour_levels(f, n_levels, type) : sort!(collect(Float64, levels))
    isempty(u) && throw(ArgumentError("a contour map needs at least one level"))
    type = levels === nothing ? type : :given
    ue = level_set_values(u, f)
    G = [count(<=(x), u) for x in f]
    m = length(f)
    probability(a, b) = [marginal_cdf(j, b[j]) - marginal_cdf(j, a[j]) for j in 1:m]
    values = Pair{Symbol, Float64}[]
    F = F_error = M = rho = nothing
    if compute_F || :P0 in measures || :P0_bound in measures
        a, b = contour_limits(G, u, ue, :F)
        ρ = probability(a, b)
        # P0 needs the whole function.
        limit = :P0 in measures ? 1.0 : F_limit
        Fm, Fe = compute_F || :P0 in measures ?
                 excursion_function(rng, ρ, [(1.0, sequence, correct.(1:m, a), correct.(1:m, b))]; F_limit = limit,
                                    n_iter) : (fill(NaN, m), fill(NaN, m))
        :P0 in measures && push!(values, :P0 => sum(Fm) / m)
        :P0_bound in measures && push!(values, :P0_bound => sum(ρ) / m)
        if compute_F
            F, F_error, rho, M = fill(NaN, n), fill(NaN, n), fill(NaN, n), fill(-1, n)
            F[idx], F_error[idx], rho[idx] = Fm, Fe, ρ
            M[idx] = [!isnan(Fm[j]) && Fm[j] >= 1 - alpha ? G[j] : -1 for j in 1:m]
        end
    end
    for P in (:P1, :P2)
        P in measures || Symbol(P, :_bound) in measures || continue
        a, b = contour_limits(G, u, ue, P)
        ρ = probability(a, b)
        if P in measures
            p, e = joint_probability(rng, sequence, correct.(1:m, a), correct.(1:m, b), ρ; n_iter)
            push!(values, P => p, Symbol(P, :_error) => e)
        end
        Symbol(P, :_bound) in measures && push!(values, Symbol(P, :_bound) => minimum(ρ))
    end
    order = [:P0, :P1, :P1_error, :P2, :P2_error, :P0_bound, :P1_bound, :P2_bound]
    sort!(values; by = v -> findfirst(==(first(v)), order))
    Gn, mapn, mean = fill(-1, n), fill(NaN, n), fill(NaN, n)
    Gn[idx], mapn[idx], mean[idx] = G, ue[G .+ 1], f
    return ContourMap(u, ue, Gn, mapn, idx, mean, type, method, alpha, F_limit, n_iter, F, F_error, M, rho,
                      NamedTuple(values))
end

"""
    contour_map([rng,] μ, Q; n_levels = nothing, levels = nothing, type = :standard, compute_F = true,
                measures = (), alpha = 1, F_limit = alpha, variances = nothing, nodes = nothing, n_iter = 10_000)

The contour map of the mean of the Gaussian `x ~ N(μ, Q⁻¹)` (`Q` sparse, its
upper triangle read) and its uncertainty (Bolin and Lindgren 2017): the
excursions package's `contourmap`. The levels are `levels`, or `n_levels`
of `type` `:standard` (equally spaced within the range of the mean) or
`:equalarea` (level sets of about equal size); see
[`contour_levels`](@ref).

With `compute_F`, the contour map function `F` (Monte Carlo, `n_iter`
samples; computed where at least `1 - F_limit`) and the contour avoiding
sets `M` at `alpha`. `measures` lists the quality measures to compute among
`:P0`, `:P1` and `:P2` and their bounds from the marginal probabilities,
`:P0_bound`, `:P1_bound` and `:P2_bound` (R's `"P0-bound"`, ...). `P2 ≥ 1 -
α` means that, with that probability, the field crosses each level set's
value `u_k^e` only within the set; choosing the largest number of levels
with `P2` above a credibility is the papers' recipe. `nodes` restricts the
map to some nodes (R's `ind`), and `variances` gives the marginal
variances if known.

Returns a [`ContourMap`](@ref). For a fitted model see
[`contour_map(fit, name)`](@ref contour_map(::AbstractRNG, ::INLAResult, ::AbstractString)),
and for the sets on a continuous domain [`continuous_sets`](@ref).
R's `type = "pretty"` (R's `pretty` levels) and its `"P0-optimal"`,
`"P1-optimal"` and `"P2-optimal"` types are not available; `levels` takes
any levels.
"""
function contour_map(rng::AbstractRNG, μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real};
                     n_levels::Union{Nothing, Integer} = nothing, levels = nothing, type::Symbol = :standard,
                     compute_F::Bool = true, measures = (), alpha::Real = 1.0, F_limit::Real = alpha,
                     variances = nothing, nodes = nothing, n_iter::Integer = 10_000)
    (levels === nothing) == (n_levels === nothing) && throw(ArgumentError("give n_levels or levels"))
    n = length(μ)
    LinearAlgebra.checksquare(Q) == n || throw(DimensionMismatch("Q is $(size(Q)), μ has length $n"))
    μ = Vector{Float64}(μ)
    Qs = SparseMatrixCSC{Float64, Int}(sparse(Q))
    idx = analysed_nodes(nodes, n)
    σ = sqrt.(variances === nothing ? gaussian_variances(Qs) : limit_vector(variances, n))[idx]
    f = μ[idx]
    marginal_cdf(j, x) = cdf(STANDARD_NORMAL, (x - f[j]) / σ[j])
    sequence(order) = precision_sequence(μ, Qs, idx[order])
    return contour_map_result(rng, f, idx, n, levels, n_levels, type, :EB, compute_F, measures, alpha, F_limit,
                              n_iter, sequence, marginal_cdf, (j, x) -> x)
end

contour_map(μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}; kwargs...) =
    contour_map(Random.default_rng(), μ, Q; kwargs...)
