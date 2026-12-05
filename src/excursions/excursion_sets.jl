# Excursion sets, contour avoiding sets and contour credible regions, with
# their excursion functions (Bolin and Lindgren 2015, Definitions 2.3-2.6),
# for Gaussian models given by a mean and a sparse precision: the excursions
# package's `excursions`. The sets come from the one-parameter family of the
# marginal probabilities (Definitions 3.3 and 3.6), whose nested joint
# probabilities one sequential integration gives (Algorithm 3.1). Fits:
# excursions/fits.jl. Docs: docs/src/guide/excursions.md.

"""
    Excursions

The result of [`excursions`](@ref), with one entry per node of the vector
analysed (`nodes` lists those analysed; the others have `F = NaN`, `E` false
and `M = -1`):

* `F`: the excursion function (`type = :above` or `:below`), the contour
  avoidance function (`:avoiding`) or the contour function (`:contour`),
  `NaN` where it was not computed (below `1 - F_limit`, or for the contour
  function above `F_limit`); `F_error` its Monte Carlo standard error;
* `E`: the excursion set, the contour avoiding set or the contour credible
  region at credibility `1 - alpha`;
* `M`: the contour avoiding sets: `1` where the field is jointly above `u`,
  `0` where it is jointly below, `-1` elsewhere;
* `G`: `1` where the mean is above `u`, `0` elsewhere;
* `rho`: the marginal probabilities that order the nodes, of being above `u`
  (`:above`), below it (`:below`), or on the side of the mean (`:avoiding`
  and `:contour`);
* `mean` and `variance`: the marginal means and variances of the model;
* `type`, `u`, `alpha`, `F_limit`, `method` and `n_iter`, as given.
"""
struct Excursions
    type::Symbol
    u::Float64
    alpha::Float64
    F_limit::Float64
    method::Symbol
    n_iter::Int
    nodes::Vector{Int}
    E::BitVector
    F::Vector{Float64}
    F_error::Vector{Float64}
    M::Vector{Int}
    G::Vector{Int}
    rho::Vector{Float64}
    mean::Vector{Float64}
    variance::Vector{Float64}
end

const EXCURSION_SET_NAMES = (above = "positive excursion set", below = "negative excursion set",
                             avoiding = "contour avoiding set", contour = "contour credible region")

function Base.show(io::IO, ::MIME"text/plain", e::Excursions)
    print(io, "Excursions: ", EXCURSION_SET_NAMES[e.type], " of level u = ", e.u, " (method ", e.method, "), ",
          count(e.E), " of ", length(e.nodes), " nodes at credibility ", 1 - e.alpha)
end

# R's types of region, by the package's names.
const EXCURSION_TYPES = (above = ">", below = "<", avoiding = "!=", contour = "=")

function excursion_type(type)
    type isa Symbol && haskey(EXCURSION_TYPES, type) && return type
    if type isa AbstractString
        i = findfirst(==(type), collect(EXCURSION_TYPES))
        i === nothing || return keys(EXCURSION_TYPES)[i]
    end
    throw(ArgumentError("type is :above, :below, :avoiding or :contour (R's \">\", \"<\", \"!=\" or \"=\"), " *
                        "not $(repr(type))"))
end

function check_probabilities(alpha, F_limit)
    0 <= alpha <= 1 || throw(ArgumentError("alpha must be in [0, 1]"))
    alpha <= F_limit <= 1 || throw(ArgumentError("F_limit must be in [alpha, 1]"))
end

# The analysed nodes of an n-vector: all, or the sorted distinct `nodes`.
function analysed_nodes(nodes, n::Integer)
    nodes === nothing && return collect(1:n)
    idx = sort!(unique(collect(Int, nodes)))
    isempty(idx) || (1 <= first(idx) && last(idx) <= n) || throw(ArgumentError("nodes must be in 1:$n"))
    return idx
end

"""
    excursion_function(rng, ρ, components; F_limit, n_iter, max_size = nothing) -> (F, F_error)

The excursion function of the one-parameter family that adds the nodes in
decreasing order of their marginal probabilities `ρ`, nodes of equal
probability together (Bolin and Lindgren 2015, Definition 3.3 and Algorithm
3.1): the node `i` added `k`-th has `F[i] = P(a[j] ≤ y[j] ≤ b[j] for the
first k nodes)`, which one sequential integration gives for every `k`. The
distribution of `y` is a mixture of Gaussians, `components` holding each
one's `(weight, sequence, a, b)`: its mixing weight, a function from an
order of the nodes to the component's [`SequentialGaussian`](@ref) in that
order, and the limits of the nodes. Only nodes with `ρ ≥ 1 - F_limit` can
have `F ≥ 1 - F_limit`; the others are `NaN`, as are values below
`1 - F_limit`. `max_size` caps the number of nodes added.
"""
function excursion_function(rng::AbstractRNG, ρ::AbstractVector, components; F_limit::Real, n_iter::Integer,
                            max_size::Union{Nothing, Integer} = nothing)
    m = length(ρ)
    candidates = filter(i -> ρ[i] >= 1 - F_limit, 1:m)
    candidates = candidates[sortperm(ρ[candidates]; rev = true)]
    max_size === nothing || length(candidates) <= max_size || resize!(candidates, max_size)
    c = length(candidates)
    P, V = zeros(c), zeros(c)
    # Stop at 1 - F_limit only when a single component gives the probabilities.
    lim = length(components) == 1 ? 1 - F_limit : 0.0
    for (w, sequence, a, b) in components
        p, e = nested_probabilities(rng, sequence(candidates), a[candidates], b[candidates]; n_iter, lim)
        P .+= w .* p
        V .+= (w .* e) .^ 2
    end
    # Nodes of equal probability join the family together.
    k = c
    while k >= 1
        j = k
        while j > 1 && ρ[candidates[j - 1]] == ρ[candidates[k]]
            j -= 1
        end
        P[j:k] .= P[k]
        V[j:k] .= V[k]
        k = j - 1
    end
    F, F_error = fill(NaN, m), fill(NaN, m)
    F[candidates], F_error[candidates] = P, sqrt.(V)
    for i in 1:m
        F[i] >= 1 - F_limit || (F[i] = F_error[i] = NaN)
    end
    return F, F_error
end

# The excursion result from the excursion (or contour avoidance) function F
# of the analysed nodes `idx` among n, each node's side (`up`, above u).
function excursion_result(type, u, alpha, F_limit, method, n_iter, idx, F, F_error, up, rho, mean, variance, level)
    n = length(rho)
    Fn, En = fill(NaN, n), fill(NaN, n)
    Fn[idx], En[idx] = F, F_error
    inside = [!isnan(Fn[i]) && Fn[i] >= 1 - alpha for i in 1:n]
    M = [inside[i] ? Int(up[i]) : -1 for i in 1:n]
    analysed = falses(n)
    analysed[idx] .= true
    # The contour credible region is the complement of the avoiding set, and
    # the contour function the complement of the avoidance function.
    E = type === :contour ? analysed .& .!inside : BitVector(inside)
    type === :contour && (Fn .= 1 .- Fn)
    G = Int.(mean .> level)
    return Excursions(type, u, alpha, F_limit, method, n_iter, idx, E, Fn, En, M, G, rho, mean, variance)
end

# The marginal variances of N(μ, Q⁻¹), from the selected inverse.
gaussian_variances(Q::SparseMatrixCSC{Float64, Int}) = Vector(diag(selected_inverse(SparseCholesky(Q))))

"""
    excursions([rng,] μ, Q; u, type = :above, alpha = 1, F_limit = alpha, method = :EB, rho = nothing,
               variances = nothing, nodes = nothing, max_size = nothing, n_iter = 10_000)

Excursion sets, contour avoiding sets and contour credible regions, and
their excursion functions, of the Gaussian `x ~ N(μ, Q⁻¹)` with the sparse
precision `Q` (its upper triangle is read): the excursions package's
`excursions` (Bolin and Lindgren 2015, 2018). The level is `u`, and `type`
says which sets (R's `type` in parentheses):

* `:above` (`">"`): the positive excursion set `E⁺`, the largest set where
  `x > u` jointly with probability at least `1 - alpha`;
* `:below` (`"<"`): the negative excursion set `E⁻`, where `x < u`;
* `:avoiding` (`"!="`): the contour avoiding set, the largest union of a set
  where `x > u` and one where `x < u`, jointly;
* `:contour` (`"="`): the contour credible region, its complement: the
  smallest set that contains all crossings of `u` with probability at least
  `1 - alpha`.

The sets are found in the family that adds the nodes in decreasing order of
their marginal probabilities (of exceeding `u`, of falling below it, or of
lying on the side of their mean), whose joint probabilities a sequential
importance sampler on the factor of `Q` gives in one pass, with `n_iter`
samples ([`gaussian_probability`](@ref)). Their excursion function `F` is
`1 - α` for the smallest `α` whose set includes the node; it is computed
only where it is at least `1 - F_limit` (`F_limit ≥ alpha`; with
`alpha = F_limit = 1`, the default, everywhere).

`method = :EB` takes the Gaussian as the model. `method = :QC`, the
quantile correction for a non-Gaussian posterior with these means and
precision, needs `rho`, the marginal probabilities under the posterior,
`P(x > u)` (`P(x < u)` for `:below`); each node's level is moved so that the
Gaussian has them. `variances` are the marginal variances, if known;
`nodes` restricts the sets to some nodes (R's `ind`, the others integrated
out), and `max_size` caps their size.

Returns [`Excursions`](@ref). For a fitted model see
[`excursions(fit, name)`](@ref excursions(::AbstractRNG, ::INLAResult, ::AbstractString)),
and for the sets on a continuous domain [`continuous_sets`](@ref).
R's results differ in a few details: for `"="` its `E` is the avoiding
set; it adds nodes of equal marginal probability one at a time; and with
`F.limit < 1` it computes `F` in another order among the nodes surely in
the set.
"""
function excursions(rng::AbstractRNG, μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}; u::Real,
                    type = :above, alpha::Real = 1.0, F_limit::Real = alpha, method::Symbol = :EB, rho = nothing,
                    variances = nothing, nodes = nothing, max_size::Union{Nothing, Integer} = nothing,
                    n_iter::Integer = 10_000)
    type = excursion_type(type)
    check_probabilities(alpha, F_limit)
    n = length(μ)
    LinearAlgebra.checksquare(Q) == n || throw(DimensionMismatch("Q is $(size(Q)), μ has length $n"))
    μ = Vector{Float64}(μ)
    Qs = SparseMatrixCSC{Float64, Int}(sparse(Q))
    σ² = variances === nothing ? gaussian_variances(Qs) : limit_vector(variances, n)
    σ = sqrt.(σ²)
    above = if method === :EB
        ccdf.(STANDARD_NORMAL, (u .- μ) ./ σ)
    elseif method === :QC
        rho === nothing && throw(ArgumentError("method = :QC needs the marginal probabilities `rho`"))
        ρ = limit_vector(rho, n)
        type === :below ? 1 .- ρ : ρ
    else
        throw(ArgumentError("method is :EB or :QC for a Gaussian model, not $(repr(method))"))
    end
    # Each node's level: u, or under QC the Gaussian's level with the given
    # probability of exceeding it.
    level = method === :QC ? μ .+ σ .* quantile.(STANDARD_NORMAL, 1 .- above) : fill(Float64(u), n)
    up = type === :above ? trues(n) : type === :below ? falses(n) : above .>= 0.5
    ρ = ifelse.(up, above, 1 .- above)
    a = ifelse.(up, level, -Inf)
    b = ifelse.(up, Inf, level)
    idx = analysed_nodes(nodes, n)
    sequence(order) = precision_sequence(μ, Qs, idx[order])
    F, F_error = excursion_function(rng, ρ[idx], [(1.0, sequence, a[idx], b[idx])]; F_limit, n_iter, max_size)
    return excursion_result(type, u, alpha, F_limit, method, n_iter, idx, F, F_error, up, ρ, μ, σ², fill(Float64(u), n))
end

excursions(μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}; kwargs...) =
    excursions(Random.default_rng(), μ, Q; kwargs...)
