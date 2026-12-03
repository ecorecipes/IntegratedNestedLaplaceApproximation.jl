# R-INLA's barrier model (inla.barrier.pcmatern, inla.barrier.fem,
# inla.barrier.q; Bakka et al., 2019, Spatial Statistics 29:1-20): a
# Matérn-like field on a mesh whose range shrinks to a fraction of itself in
# the barrier triangles, so that dependence does not cross the barrier.
# Under INLACompat, R's arithmetic: R's det (the exponential of the summed
# logs of the LU pivots), the arithmetic of LAPACK's dgetrf and dgesv and of
# the reference BLAS's dgemm and dgemv (BSD; see NOTICE) for the 2 × 2 steps,
# Matrix's summation of duplicate triplets and a column-wise (Gustavson)
# sparse product. Docs: docs/src/guide/spatial.md.

"""
    BarrierFEM

The finite element matrices of R-INLA's barrier model (`inla.barrier.fem`)
on a [`TriangleMesh`](@ref): the mass matrix `I` (`∫ψᵢψⱼ`), and for the
normal area (`k = 1`) and the barrier (`k = 2`) the stiffness matrices `D[k]`
(`∫∇ψᵢ⋅∇ψⱼ` over the area's triangles) and the lumped masses `C[k]` (a third
of the areas of each node's triangles in the area).
"""
struct BarrierFEM
    I::SparseMatrixCSC{Float64, Int}
    D::Vector{SparseMatrixCSC{Float64, Int}}
    C::Vector{Vector{Float64}}
end

"""
    barrier_fem(mesh, barrier_triangles; numerics = ExactNumerics())

R-INLA's `inla.barrier.fem`: the [`BarrierFEM`](@ref) of a mesh whose
triangles `barrier_triangles` (indices of the mesh's triangles) are the
barrier. Under [`INLACompat`](@ref) in R's arithmetic, as R-INLA's loops
compute them without INLAspacetime: each triangle's doubled area as R's
`det` gives it (the exponential of the summed logs of LAPACK's LU pivots),
its stiffness from R's `solve` of `TᵀT` and BLAS's products, and duplicate
entries summed in R-INLA's order.
"""
function barrier_fem(mesh::TriangleMesh, barrier::AbstractVector{<:Integer}; numerics::Numerics = ExactNumerics())
    t = ntriangles(mesh)
    barrier = unique(Int.(barrier))
    all(b -> 1 <= b <= t, barrier) || throw(ArgumentError("barrier triangles must lie in 1:$t"))
    areas = [setdiff(1:t, barrier), barrier]
    return numerics isa INLACompat ? rinla_barrier_fem(mesh, areas) : exact_barrier_fem(mesh, areas)
end

function exact_barrier_fem(mesh::TriangleMesh, areas)
    V, T, n = mesh.vertices, mesh.triangles, nvertices(mesh)
    I = (Int[], Int[], Float64[])
    D = [(Int[], Int[], Float64[]) for _ in areas]
    C = [zeros(n) for _ in areas]
    push3!((r, c, x), i, j, v) = (push!(r, i); push!(c, j); push!(x, v))
    for (k, area) in enumerate(areas), t in area
        p = T[t, :]
        # the edges opposite each vertex; ∇ψᵢ is the opposite edge turned a quarter, over twice the area
        e = [V[p[3], :] .- V[p[2], :], V[p[1], :] .- V[p[3], :], V[p[2], :] .- V[p[1], :]]
        twice = abs(e[3][1] * e[2][2] - e[3][2] * e[2][1])
        for i in 1:3, j in 1:3
            push3!(D[k], p[i], p[j], dot(e[i], e[j]) / (2twice))
        end
        C[k][p] .+= twice / 6
    end
    for t in axes(T, 1)
        p = T[t, :]
        twice = abs((V[p[2], 1] - V[p[1], 1]) * (V[p[3], 2] - V[p[1], 2]) -
                    (V[p[2], 2] - V[p[1], 2]) * (V[p[3], 1] - V[p[1], 1]))
        for i in 1:3, j in 1:3
            push3!(I, p[i], p[j], twice / (i == j ? 12 : 24))
        end
    end
    return BarrierFEM(sparse(I..., n, n), [sparse(d..., n, n) for d in D], C)
end

# R-INLA's loops (barrier.R's dt.fem.identity, dt.fem.laplace and
# dt.fem.white) in R's arithmetic: R's det(T) is the exponential of
# determinant()'s modulus, the summed logs of LAPACK's LU pivots; TᵀT and the
# vector products are reference BLAS's fused dgemm and dgemv; the triplets are
# summed in R-INLA's order (Matrix's conversion to compressed columns).
function rinla_barrier_fem(mesh::TriangleMesh, areas)
    V, T, n = mesh.vertices, mesh.triangles, nvertices(mesh)
    edges(t) = (p = T[t, :]; [V[p[2], 1]-V[p[1], 1] V[p[3], 1]-V[p[1], 1]; V[p[2], 2]-V[p[1], 2] V[p[3], 2]-V[p[1], 2]])
    function twice_area(Ts)
        lu = lapack_lu2x2(Ts)
        return abs(libm_exp((0.0 + libm_log(abs(lu.u11))) + libm_log(abs(lu.u22))))
    end
    rows, cols, vals = Int[], Int[], Float64[]
    for t in axes(T, 1)
        p, a = T[t, :], twice_area(edges(t))
        for i in 1:3
            push!(rows, p[i]); push!(cols, p[i]); push!(vals, a * 1 / 12)
        end
        for i in 1:2, j in (i + 1):3
            push!(rows, p[i], p[j]); push!(cols, p[j], p[i]); push!(vals, a * 1 / 24, a * 1 / 24)
        end
    end
    I = triplet_sum(rows, cols, vals, n)
    D = map(areas) do area
        len = length(area)
        r, c, x = zeros(Int, 9len), zeros(Int, 9len), zeros(9len)
        for (counter, t) in enumerate(area)
            Ts = edges(t)
            Tinv = lapack_solve2x2(blas_crossprod2x2(Ts))
            a = twice_area(Ts) * 0.5
            p = T[t, :]
            for k in 1:3, m in 1:3
                g = BARRIER_GRADIENTS
                row = [fma(Tinv[2, j], g[k, 2], Tinv[1, j] * g[k, 1]) for j in 1:2]
                slot = (3m + k - 4) * len + counter
                r[slot], c[slot], x[slot] = p[k], p[m], a * fma(g[m, 2], row[2], g[m, 1] * row[1])
            end
        end
        triplet_sum(r, c, x, n)
    end
    C = map(areas) do area
        w = zeros(n)
        for t in area
            a = twice_area(edges(t)) * 0.5
            for v in T[t, :]
                w[v] += a
            end
        end
        w ./ 3
    end
    return BarrierFEM(I, D, C)
end

# The gradients of the reference triangle's basis functions (barrier.R's Nphix).
const BARRIER_GRADIENTS = [-1.0 -1.0; 1.0 0.0; 0.0 1.0]

# Triplets with their duplicates summed in the order given (as Matrix's
# conversion of triplets sums them), an m × n matrix.
function triplet_sum(rows, cols, vals, m, n = m)
    order = sortperm(collect(zip(cols, rows)); alg = MergeSort)
    I, J, X = Int[], Int[], Float64[]
    for k in order
        if !isempty(I) && I[end] == rows[k] && J[end] == cols[k]
            X[end] += vals[k]
        else
            push!(I, rows[k]); push!(J, cols[k]); push!(X, vals[k])
        end
    end
    return sparse(I, J, X, m, n)
end

# LAPACK's LU of a 2 × 2 matrix (dgetrf): the pivot of larger magnitude,
# l = a₂₁ (1/a₁₁) and u₂₂ = a₂₂ - u₁₂ l fused.
function lapack_lu2x2(A)
    swap = abs(A[2, 1]) > abs(A[1, 1])
    p11, p12, q21, q22 = swap ? (A[2, 1], A[2, 2], A[1, 1], A[1, 2]) : (A[1, 1], A[1, 2], A[2, 1], A[2, 2])
    l21 = q21 * (1.0 / p11)
    return (swap = swap, u11 = p11, u12 = p12, l21 = l21, u22 = fma(-p12, l21, q22))
end

# R's solve(A) of a 2 × 2 matrix (dgesv): the LU factors, then the triangular
# solves of the identity, fused, skipping zeros as reference BLAS's dtrsm.
function lapack_solve2x2(A)
    lu = lapack_lu2x2(A)
    X = zeros(2, 2)
    for j in 1:2
        b1, b2 = xor(lu.swap, j == 2) ? (0.0, 1.0) : (1.0, 0.0)
        y2 = iszero(b1) ? b2 : fma(-b1, lu.l21, b2)
        x2 = iszero(y2) ? y2 : y2 / lu.u22
        x1 = iszero(x2) ? b1 : fma(-x2, lu.u12, b1)
        X[1, j], X[2, j] = iszero(x1) ? x1 : x1 / lu.u11, x2
    end
    return X
end

# TᵀT by reference BLAS's dgemm, its products fused into the sums.
blas_crossprod2x2(T) = [fma(T[2, j], T[2, i], T[1, j] * T[1, i]) for i in 1:2, j in 1:2]

"""
    barrier_q(fem, ranges; sigma = 1, numerics = ExactNumerics())

R-INLA's `inla.barrier.q`: the precision matrix of the barrier model with
range `ranges[1]` in the normal area and `ranges[2]` in the barrier, and
marginal standard deviation `sigma` (away from the barrier):

`Q = 2/(π σ²) Aᵀ C⁻¹ A`, `A = I + Σₖ rₖ²/8 Dₖ`, `C = Σₖ rₖ² Cₖ`.

Under [`INLACompat`](@ref) in R's arithmetic (Matrix's sums and products,
fused as R's build computes them).
"""
function barrier_q(fem::BarrierFEM, ranges::AbstractVector; sigma = 1.0, numerics::Numerics = ExactNumerics())
    length(ranges) == length(fem.D) || throw(DimensionMismatch("give a range for each of the $(length(fem.D)) areas"))
    numerics isa INLACompat && return rinla_barrier_q(fem, Float64.(ranges), Float64(sigma))
    A = fem.I + sum(r^2 / 8 .* D for (r, D) in zip(ranges, fem.D))
    c = sum(r^2 .* C for (r, C) in zip(ranges, fem.C))
    return (2 / (π * sigma^2)) .* (sparse(A') * Diagonal(1 ./ c) * A)
end

function rinla_barrier_q(fem::BarrierFEM, ranges::Vector{Float64}, σ::Float64)
    A = fem.I
    for (r, D) in zip(ranges, fem.D)
        A = sparse_add_scaled(A, r * r / 8.0, D)
    end
    c = (ranges[1] * ranges[1]) .* fem.C[1]
    for k in 2:length(ranges)
        c = c .+ (ranges[k] * ranges[k]) .* fem.C[k]
    end
    At = sparse(permutedims(A))
    rows = rowvals(At)
    w = nonzeros(At)
    AtC = SparseMatrixCSC(size(At)..., copy(At.colptr), copy(rows), [w[p] * (1.0 / c[k]) for k in axes(At, 2) for p in nzrange(At, k)])
    P = fused_product(AtC, A)
    nonzeros(P) .= ((nonzeros(P) .* (1 / (σ * σ))) ./ π) .* 2
    return P
end

# A + β B on the union of their patterns, keeping every entry, as Matrix adds:
# a + (β b), with β b rounded first.
function sparse_add_scaled(A::SparseMatrixCSC, β::Float64, B::SparseMatrixCSC)
    I, J, X = Int[], Int[], Float64[]
    for j in axes(A, 2)
        pa, pb = nzrange(A, j), nzrange(B, j)
        ia, ib = first(pa), first(pb)
        while ia <= last(pa) || ib <= last(pb)
            ra = ia <= last(pa) ? rowvals(A)[ia] : typemax(Int)
            rb = ib <= last(pb) ? rowvals(B)[ib] : typemax(Int)
            push!(J, j)
            if ra == rb
                push!(I, ra); push!(X, nonzeros(A)[ia] + β * nonzeros(B)[ib]); ia += 1; ib += 1
            elseif ra < rb
                push!(I, ra); push!(X, nonzeros(A)[ia]); ia += 1
            else
                push!(I, rb); push!(X, β * nonzeros(B)[ib]); ib += 1
            end
        end
    end
    return sparse(I, J, X, size(A)...)
end

# A B by columns (Gustavson's algorithm, as CHOLMOD's ssmult): column j of the
# product accumulates A[:, k] B[k, j] over B's column j in order, each product
# fused into its sum.
function fused_product(A::SparseMatrixCSC, B::SparseMatrixCSC)
    m = size(A, 1)
    w = zeros(m)
    seen = falses(m)
    I, J, X = Int[], Int[], Float64[]
    for j in axes(B, 2)
        touched = Int[]
        for p in nzrange(B, j)
            k, b = rowvals(B)[p], nonzeros(B)[p]
            for q in nzrange(A, k)
                i, a = rowvals(A)[q], nonzeros(A)[q]
                if seen[i]
                    w[i] = fma(a, b, w[i])
                else
                    seen[i] = true; w[i] = a * b; push!(touched, i)
                end
            end
        end
        for i in sort!(touched)
            push!(I, i); push!(J, j); push!(X, w[i]); seen[i] = false
        end
    end
    return sparse(I, J, X, m, size(B, 2))
end

"""
    BarrierModel

The model of [`barrier_pcmatern`](@ref): the mesh, the barrier triangles,
the priors and the range fraction, bound to a [`UserLatent`](@ref) model for
the fit's numerics.
"""
struct BarrierModel <: AbstractLatentModel
    mesh::TriangleMesh
    barrier::Vector{Int}
    prior_range::Tuple{Float64, Union{Missing, Float64}}
    prior_sigma::Tuple{Float64, Union{Missing, Float64}}
    range_fraction::Float64
    latent::UserLatent
end

"""
    barrier_pcmatern(mesh, barrier_triangles; prior_range, prior_sigma = (1, 0.5), range_fraction = 0.2)

R-INLA's `inla.barrier.pcmatern`: the barrier model (Bakka et al., 2019) on
a [`TriangleMesh`](@ref), for `f(s, model)` with `s` the mesh's nodes (or
through `A`). The field is Matérn-like (smoothness 1) with range `r` in the
normal area and `range_fraction · r` in the triangles `barrier_triangles`,
so that dependence fades across the barrier; its precision is
[`barrier_q`](@ref)`(fem, r .* (1, range_fraction); sigma = σ)` on the
mesh's [`barrier_fem`](@ref).

The hyperparameters are `θ₁ = log σ` and `θ₂ = log r` (named `Theta1` and
`Theta2`, as R-INLA's `rgeneric` model names them), with PC priors:
`prior_sigma = (σ₀, p)` for `P(σ > σ₀) = p` and `prior_range = (r₀, p)` for
`P(r < r₀) = p`; a probability of `missing` fixes the parameter at its value.
Both start at 0.

Under [`INLACompat`](@ref) the matrices are R-INLA's bit for bit (its
`rgeneric` model and FEM loops, as R-INLA computes them without the
INLAspacetime package), and the priors are computed in R's arithmetic;
the model's precision takes, as R-INLA's `rgeneric` interface does, the upper
triangle of `barrier_q`'s matrix, which rounds slightly asymmetrically.
"""
function barrier_pcmatern(mesh::TriangleMesh, barrier::AbstractVector{<:Integer}; prior_range, prior_sigma = (1.0, 0.5),
                          range_fraction::Real = 0.2)
    range_fraction > 1e-6 || throw(ArgumentError("range_fraction must be positive"))
    prior(p) = (Float64(p[1]), p[2] === missing || p[2] === nothing ? missing : Float64(p[2]))
    pr, ps = prior(prior_range), prior(prior_sigma)
    pr[1] > 0 && ps[1] > 0 || throw(ArgumentError("the prior's range and standard deviation must be positive"))
    b = unique(Int.(barrier))
    m = BarrierModel(mesh, b, pr, ps, Float64(range_fraction), barrier_latent(mesh, b, pr, ps, range_fraction,
                                                                              ExactNumerics()))
    return m
end

nlatent(m::BarrierModel) = nvertices(m.mesh)
nvalues(m::BarrierModel) = nvertices(m.mesh)
hyperparameters(m::BarrierModel) = hyperparameters(m.latent)
function bind_values(m::BarrierModel, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    numerics isa INLACompat || return m.latent
    return barrier_latent(m.mesh, m.barrier, m.prior_range, m.prior_sigma, m.range_fraction, numerics)
end

# The barrier model as R-INLA's rgeneric model defines it (barrier.R's
# barrier.rgeneric.model): θ the free ones of (log σ, log r), Q from the
# upper triangle of barrier_q, the graph of Q's nonzeros at R's two θ.
function barrier_latent(mesh, barrier, prior_range, prior_sigma, fraction, numerics::Numerics)
    fem = barrier_fem(mesh, barrier; numerics = numerics)
    compat = numerics isa INLACompat
    exp_, log_ = compat ? (libm_exp, libm_log) : (exp, log)
    free_σ, free_r = !ismissing(prior_sigma[2]), !ismissing(prior_range[2])
    function full(θ)
        logσ = free_σ ? θ[1] : log_(prior_sigma[1])
        logr = free_r ? θ[free_σ ? 2 : 1] : log_(prior_range[1])
        return logσ, logr
    end
    function Qθ(θ)
        logσ, logr = full(θ)
        r = exp_(logr)
        Q = barrier_q(fem, [r * 1.0, r * fraction]; sigma = exp_(logσ), numerics = numerics)
        U = triu(Q)
        return U + sparse(triu(U, 1)')
    end
    nonzero(Q) = (S = sparse(Q); dropzeros!(S); S .!= 0)
    graph = nonzero(Qθ_full(fem, 1 / 3.217233456, 2 / 3.217233456, fraction, numerics)) .|
            nonzero(Qθ_full(fem, 1 / 12.1543534, 4 / 12.1543534, fraction, numerics))
    function log_prior(θ)
        val = zero(eltype(θ))
        if free_σ
            λ0 = -log_(prior_sigma[2]) / prior_sigma[1]
            val = ((val + log_(λ0)) - λ0 * exp_(θ[1])) + θ[1]
        end
        if free_r
            λ1 = -log_(prior_range[2]) * prior_range[1]
            logr = θ[free_σ ? 2 : 1]
            val = ((val + log_(λ1)) - λ1 * exp_(-logr)) + -logr
        end
        return val
    end
    return UserLatent(nvertices(mesh), Qθ, zeros(free_σ + free_r); graph = graph, log_prior = log_prior)
end

# R's graph command: Q at log σ = s, log r = r (both free), whatever the model fixes.
function Qθ_full(fem, s, r, fraction, numerics)
    exp_ = numerics isa INLACompat ? libm_exp : exp
    ρ = exp_(r)
    return barrier_q(fem, [ρ * 1.0, ρ * fraction]; sigma = exp_(s), numerics = numerics)
end

"""
    barrier_polygon(mesh, barrier_triangles)

R-INLA's `inla.barrier.polygon`: the outline of the barrier, the union of
the triangles `barrier_triangles`, as closed rings of coordinates (`m × 2`
matrices whose last row repeats the first): the edges that belong to one
barrier triangle only, outer rings counter-clockwise and holes clockwise.
(R-INLA returns the union, made by `sf`, as an `sp` object.)
"""
function barrier_polygon(mesh::TriangleMesh, barrier::AbstractVector{<:Integer})
    T, V = mesh.triangles, mesh.vertices
    triangles = unique(Int.(barrier))
    all(b -> 1 <= b <= ntriangles(mesh), triangles) || throw(ArgumentError("barrier triangles must lie in 1:$(ntriangles(mesh))"))
    uses = Dict{Tuple{Int, Int}, Int}()
    for t in triangles, (a, b) in ((1, 2), (2, 3), (3, 1))
        key = minmax(T[t, a], T[t, b])
        uses[key] = get(uses, key, 0) + 1
    end
    # the boundary's edges, directed as their counter-clockwise triangles go round them
    out = Dict{Int, Vector{Int}}()
    for t in triangles, (a, b) in ((1, 2), (2, 3), (3, 1))
        u, v = T[t, a], T[t, b]
        uses[minmax(u, v)] == 1 && push!(get!(out, u, Int[]), v)
    end
    rings = Matrix{Float64}[]
    for start in sort!(collect(keys(out)))
        while !isempty(out[start])
            ring = [start]
            v = pop!(out[start])
            while v != start
                push!(ring, v)
                v = pop!(out[v])
            end
            push!(ring, start)
            push!(rings, V[ring, :])
        end
    end
    return rings
end
