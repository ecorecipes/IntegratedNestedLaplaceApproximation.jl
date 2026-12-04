# Sequential Gaussian integration (Bolin and Lindgren 2015, Section 3.1): the
# probabilities that a Gaussian vector lies in a box, for the nested sets of
# its nodes taken in a given order, by sequential importance sampling (the
# GHK simulator). A sparse precision is factorised with the integrated nodes
# last, so that its factor's trailing block gives each node's conditional
# given those integrated before it; a dense covariance is factorised in the
# integration order. Docs: docs/src/guide/excursions.md.

"""
    SequentialGaussian

A Gaussian vector `y` in integration order, as the sequential sampler reads
it: given the nodes before `t`, `y[t] - mean[t]` is `N(shift, sd[t]^2)` with
`shift = Σₛ B[s, t] v[s]` over `s < t`. `v[s]` is the centred value
`y[s] - mean[s]` for a precision's factor, the standardised draw of node `s`
for a covariance's factor (`standardised`).
"""
struct SequentialGaussian{M <: AbstractMatrix{Float64}}
    mean::Vector{Float64}
    sd::Vector{Float64}
    B::M
    standardised::Bool
end

Base.length(g::SequentialGaussian) = length(g.mean)

# A fill-reducing elimination order of the symmetric positive-definite `A`
# (CHOLMOD's choice).
fill_reducing_order(A::SparseMatrixCSC) = size(A, 1) == 0 ? Int[] : cholesky(Symmetric(A)).p

"""
    precision_sequence(μ, Q, order)

The nodes `order` of `x ~ N(μ, Q⁻¹)` in that integration order, the others
integrated out, as a [`SequentialGaussian`](@ref). `Q[p, p]` is factorised
with `p` the other nodes (in a fill-reducing order of their own) followed by
`reverse(order)`; with `Q[p, p] = LLᵀ`, each node given those after it in
`p` is `N(μ - L⁻¹ᵢᵢ Σⱼ Lⱼᵢ(xⱼ - μⱼ), L⁻²ᵢᵢ)` (Rue and Held 2005, Theorem
2.7), and the trailing block of `L` is the factor of the integrated nodes'
marginal precision.
"""
function precision_sequence(μ::AbstractVector, Q::SparseMatrixCSC, order::AbstractVector{<:Integer})
    n, m = size(Q, 1), length(order)
    rest = setdiff(1:n, order)
    p = vcat(rest[fill_reducing_order(Q[rest, rest])], reverse(order))
    F = cholesky(Symmetric(Q); perm = p)
    F.p == p || error("CHOLMOD did not keep the integration order")
    L = sparse(F.L)
    # The trailing block, reversed: upper triangular, column t holding the
    # nodes integrated before t.
    T = L[n:-1:(n - m + 1), n:-1:(n - m + 1)]
    d = Vector(diag(T))
    I, J, V = findnz(T)
    off = I .< J
    B = sparse(I[off], J[off], -V[off] ./ d[J[off]], m, m)
    return SequentialGaussian(Vector{Float64}(μ[order]), 1 ./ d, B, false)
end

"""
    covariance_sequence(μ, Σ)

The Gaussian `N(μ, Σ)` in its own order as a [`SequentialGaussian`](@ref),
from the lower Cholesky factor `C` of `Σ`: node `t` is
`μₜ + Σₛ Cₜₛ zₛ + Cₜₜ zₜ` over `s < t`, the `z` standard normal. A
semidefinite `Σ` (a node determined by the earlier ones, as under linear
constraints) gives zero columns of `C`, and such nodes are integrated as
point masses.
"""
function covariance_sequence(μ::AbstractVector, Σ::AbstractMatrix)
    C = semidefinite_cholesky(Σ)
    sd = diag(C)
    B = permutedims(C)
    foreach(t -> B[t, t] = 0.0, axes(B, 1))
    return SequentialGaussian(Vector{Float64}(μ), sd, B, true)
end

# The lower Cholesky factor of the symmetric positive-semidefinite `A`, a
# zero column where a pivot is not above rounding.
function semidefinite_cholesky(A::AbstractMatrix)
    m = LinearAlgebra.checksquare(A)
    L = zeros(m, m)
    tol = m * eps() * maximum(abs, diag(A); init = 0.0)
    c = zeros(m)
    for j in 1:m
        col = view(c, j:m)
        col .= view(A, j:m, j)
        j > 1 && mul!(col, view(L, j:m, 1:(j - 1)), view(L, j, 1:(j - 1)), -1.0, 1.0)
        c[j] > tol && (view(L, j:m, j) .= col ./ sqrt(c[j]))
    end
    return L
end

const STANDARD_NORMAL = Normal()

# A draw of the standard normal truncated to [α, β] by inversion of the
# uniform `u`, and the interval's probability; in the upper tail through the
# complementary distribution function, for accuracy.
function truncated_normal_draw(α::Float64, β::Float64, u::Float64)
    if α > 0
        qa, qb = ccdf(STANDARD_NORMAL, α), ccdf(STANDARD_NORMAL, β)
        p = qa - qb
        z = cquantile(STANDARD_NORMAL, qa - u * p)
    else
        pa, pb = cdf(STANDARD_NORMAL, α), cdf(STANDARD_NORMAL, β)
        p = pb - pa
        z = quantile(STANDARD_NORMAL, pa + u * p)
    end
    p > 0 || return 0.0, isfinite(α) ? α : isfinite(β) ? β : 0.0
    return p, clamp(z, max(α, -40.0), min(β, 40.0))
end

# shift += Σₛ B[s, t] V[:, s]
function add_shift!(shift::Vector{Float64}, B::SparseMatrixCSC{Float64}, V::Matrix{Float64}, t::Int)
    rows, vals = rowvals(B), nonzeros(B)
    @inbounds for k in nzrange(B, t)
        s, c = rows[k], vals[k]
        @simd for i in eachindex(shift)
            shift[i] = muladd(c, V[i, s], shift[i])
        end
    end
    return shift
end

function add_shift!(shift::Vector{Float64}, B::Matrix{Float64}, V::Matrix{Float64}, t::Int)
    t > 1 && mul!(shift, view(V, :, 1:(t - 1)), view(B, 1:(t - 1), t), 1.0, 1.0)
    return shift
end

# One batch of `n` importance samples through nodes 1:last: the sums of the
# weights and of their squares after each node. A batch whose weights are
# all zero contributes nothing further. With `lim > 0`, stops after the first
# node whose estimate is below `lim` by five standard errors, and returns it.
function integrate_batch!(s1::Vector{Float64}, s2::Vector{Float64}, g::SequentialGaussian, a::Vector{Float64},
                          b::Vector{Float64}, n::Int, rng::AbstractRNG, last::Int, lim::Float64)
    V = Matrix{Float64}(undef, n, last)
    w, shift = ones(n), zeros(n)
    for t in 1:last
        fill!(shift, 0.0)
        add_shift!(shift, g.B, V, t)
        lo, hi, σ = a[t] - g.mean[t], b[t] - g.mean[t], g.sd[t]
        @inbounds for i in 1:n
            if σ > 0
                p, z = truncated_normal_draw((lo - shift[i]) / σ, (hi - shift[i]) / σ, rand(rng))
                w[i] *= p
                V[i, t] = g.standardised ? z : muladd(σ, z, shift[i])
            else
                lo <= shift[i] <= hi || (w[i] = 0.0)
                V[i, t] = g.standardised ? 0.0 : shift[i]
            end
        end
        s1[t], s2[t] = sum(w), sum(abs2, w)
        if lim > 0
            P = s1[t] / n
            P + 5 * sqrt(max(s2[t] / n - P^2, 0.0) / n) < lim && return t
        end
        all(iszero, w) && break
    end
    return last
end

"""
    nested_probabilities(rng, g::SequentialGaussian, a, b; n_iter = 10_000, lim = 0.0) -> (P, error)

`P[t] = P(a[s] ≤ y[s] ≤ b[s], s ≤ t)` for every `t`, and its Monte Carlo
standard error, from `n_iter` importance samples of the sequential sampler
(Bolin and Lindgren 2015, Section 3.1.1): each node is drawn from its
conditional truncated to its limits, and a sample's weight is multiplied by
the truncated probability. The samples run in batches, on threads, each
with its own random number generator seeded from `rng`, so the result does
not depend on the number of threads. With `lim > 0`, the first batch stops
at the first node whose estimate is surely (by five standard errors) below
`lim`, and the later nodes are not integrated (`NaN`).
"""
function nested_probabilities(rng::AbstractRNG, g::SequentialGaussian, a::AbstractVector, b::AbstractVector;
                              n_iter::Integer = 10_000, lim::Real = 0.0)
    m = length(g)
    m == 0 && return Float64[], Float64[]
    n_iter >= 2 || throw(ArgumentError("n_iter must be at least 2"))
    a, b = Vector{Float64}(a), Vector{Float64}(b)
    # Samples per batch: at most 32 MB of draws.
    batch = clamp(fld(2^22, m), 64, Int(n_iter))
    counts = [min(batch, n_iter - k) for k in 0:batch:(n_iter - 1)]
    seeds = rand(rng, UInt64, length(counts))
    sums, squares = [zeros(m) for _ in counts], [zeros(m) for _ in counts]
    last = integrate_batch!(sums[1], squares[1], g, a, b, counts[1], Random.Xoshiro(seeds[1]), m, Float64(lim))
    Threads.@threads for k in 2:length(counts)
        integrate_batch!(sums[k], squares[k], g, a, b, counts[k], Random.Xoshiro(seeds[k]), last, 0.0)
    end
    P = sum(sums) ./ n_iter
    se = sqrt.(max.(sum(squares) ./ n_iter .- P .^ 2, 0.0) ./ (n_iter - 1))
    P[(last + 1):end] .= NaN
    se[(last + 1):end] .= NaN
    return P, se
end

"""
    gaussian_probability([rng,] μ, Q, a, b; order = :natural, n_iter = 10_000, lim = 0.0)

The probability that `x ~ N(μ, Q⁻¹)` lies in the box `a ≤ x ≤ b`, by the
sequential importance sampling of the excursions package's `gaussint`
(Bolin and Lindgren 2015), which works on the sparse precision `Q` (its
upper triangle is read). `a` and `b` are vectors or numbers; nodes with
infinite limits on both sides are integrated out exactly. The nested
probabilities come with it: the nodes are added in `order`, `:natural`
(increasing index), `:sparsity` (a fill-reducing order, for the box alone)
or a vector of nodes (any others integrated out).

Returns a named tuple: `probability` and its Monte Carlo standard `error`,
and for the `order` of the nodes integrated, `probabilities[k]`, the
probability for `order[1:k]`, and their `errors`. With `lim > 0` the
integration stops once the probability is surely below `lim`: the later
entries are `NaN` and `probability` is 0. The excursions package's
`gaussint` gives its `Pv[i]` for the nodes `i:n` (`order = n:-1:1`).
"""
function gaussian_probability(rng::AbstractRNG, μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}, a, b;
                              order = :natural, n_iter::Integer = 10_000, lim::Real = 0.0)
    n = length(μ)
    LinearAlgebra.checksquare(Q) == n || throw(DimensionMismatch("Q is $(size(Q)), μ has length $n"))
    a, b = limit_vector(a, n), limit_vector(b, n)
    Qs = SparseMatrixCSC{Float64, Int}(sparse(Q))
    bounded = findall(i -> isfinite(a[i]) || isfinite(b[i]), 1:n)
    nodes = if order === :natural
        bounded
    elseif order === :sparsity
        bounded[reverse(fill_reducing_order(Qs[bounded, bounded]))]
    else
        o = collect(Int, order)
        allunique(o) && all(i -> 1 <= i <= n, o) || throw(ArgumentError("order must list distinct nodes of 1:$n"))
        o
    end
    isempty(nodes) && return (probability = 1.0, error = 0.0, probabilities = Float64[], errors = Float64[],
                              order = nodes)
    P, E = nested_probabilities(rng, precision_sequence(μ, Qs, nodes), a[nodes], b[nodes]; n_iter, lim)
    done = !isnan(P[end])
    return (probability = done ? P[end] : 0.0, error = done ? E[end] : 0.0, probabilities = P, errors = E,
            order = nodes)
end

gaussian_probability(μ::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real}, a, b; kwargs...) =
    gaussian_probability(Random.default_rng(), μ, Q, a, b; kwargs...)

function limit_vector(x, n::Integer)
    x isa Real && return fill(Float64(x), n)
    length(x) == n || throw(DimensionMismatch("limits of length $(length(x)) for $n nodes"))
    return Vector{Float64}(x)
end
