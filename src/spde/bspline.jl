# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Quadratic B-spline bases of 1-D meshes (fmesher's fm_mesh_1d with
# degree = 2): values and derivatives at points, and their finite element
# matrices by Gauss-Legendre quadrature. Docs: docs/src/guide/inlabru_coverage.md.

"""
    BSplineTriplets

The entries of a 1-D basis matrix and of its first and second derivatives,
as `(row, column)` pairs with values `x`, `dx` and `d2x`, before entries of
the same pair are added.
"""
struct BSplineTriplets
    i::Vector{Int}
    j::Vector{Int}
    x::Vector{Float64}
    dx::Vector{Float64}
    d2x::Vector{Float64}
end

Base.getindex(t::BSplineTriplets, keep) = BSplineTriplets(t.i[keep], t.j[keep], t.x[keep], t.dx[keep], t.d2x[keep])
Base.vcat(a::BSplineTriplets, b::BSplineTriplets) =
    BSplineTriplets([a.i; b.i], [a.j; b.j], [a.x; b.x], [a.dx; b.dx], [a.d2x; b.d2x])

"""
    quadratic_bspline(mesh, points; numerics = ExactNumerics())

The quadratic B-splines of a degree-2 [`IntervalMesh`](@ref) at `points`,
as fmesher's `fm_basis` evaluates them (see [`BSplineTriplets`](@ref)): on
the knot interval `[kⱼ, kⱼ₊₁]` of length `h`, with `u` the position in it, the
three functions overlapping it are `(1 - u)² h/(kⱼ₊₁ - kⱼ₋₁)`,
`u² h/(kⱼ₊₂ - kⱼ)` and one minus their sum (the first and last interval
reflected at the ends). Beyond a non-cyclic interval the two end functions
continue linearly. Then the boundary conditions combine the end functions
(see [`IntervalMesh`](@ref)). Points that are `NaN` give no entries.

Both numerics follow fmesher with its fork's fixes 001 to 003 (official
fmesher takes the first derivative for the second at a clamped free end,
the wrong knot's support in a cyclic mesh's first derivative, and shifts
a cyclic mesh's rows past points that are `NaN`).
"""
function quadratic_bspline(mesh::IntervalMesh, points::AbstractVector{<:Real}; numerics::Numerics = ExactNumerics())
    mesh.degree == 2 || throw(ArgumentError("quadratic B-splines need a degree-2 mesh"))
    s = mesh.knots
    n = length(s)
    knots = s .- s[1]
    cyclic = iscyclic(mesh)
    L = cyclic ? mesh.interval[2] - mesh.interval[1] : knots[end]
    u = Float64.(points) .- s[1]
    rows = findall(!isnan, u)
    # The interval of each point (R's findInterval with all.inside) and its
    # barycentric coordinates there, on the knots (plus L when cyclic).
    k = cyclic ? [knots; L] : knots
    y = cyclic ? mod.(u[rows], L) : u[rows]
    idx = [clamp(searchsortedlast(k, x), 1, length(k) - 1) for x in y]
    b2 = [(x - k[j]) / (k[j + 1] - k[j]) for (x, j) in zip(y, idx)]
    b1 = 1 .- b2
    t = cyclic ? cyclic_bspline_triplets(knots, L, rows, idx, b1, b2) :
        open_bspline_triplets(knots, rows, idx, b1, b2, u)
    cyclic && return BSplineTriplets(t.i, mod.(t.j .- 2, nbasis(mesh)) .+ 1, t.x, t.dx, t.d2x)
    return bspline_boundaries(mesh, t)
end

# The three functions on the interval of each point, then the linear
# extensions beyond the ends.
function open_bspline_triplets(knots, rows, idx, b1, b2, u)
    n = length(knots)
    d = diff(knots)
    d2 = knots[3:n] .- knots[1:(n - 2)]
    d2 = [2 * d[1]; 2 * d[1]; d2; 2 * d[end]; 2 * d[end]]
    d = [d[1]; d[min(2, end)]; d; d[end]; d[end]]
    l, r, m = idx .+ 2, idx, idx .+ 1                   # function indices, before the boundary conditions
    h = d[idx .+ 2]
    xl = @. b2 * h / d2[l] * b2
    xr = @. b1 * h / d2[r + 1] * b1
    t = BSplineTriplets([rows; rows; rows], [l; r; m],
                        [xl; xr; @. 1 - (b1 * h / d2[r + 1] * b1 + b2 * h / d2[l] * b2)],
                        [@. 2 / d2[l] * b2; @. -(2 / d2[r + 1] * b1); @. 2 / d2[r + 1] * b1 - 2 / d2[l] * b2],
                        [@. 2 / d2[l] / h; @. 2 / d2[r + 1] / h; @. -(2 / d2[r + 1] / h) - 2 / d2[l] / h])
    inside = [0 <= u[i] <= knots[end] for i in rows]
    t = t[[inside; inside; inside]]
    left = findall(i -> u[rows[i]] < 0, eachindex(rows))
    right = findall(i -> u[rows[i]] > knots[end], eachindex(rows))
    nl, nr = length(left), length(right)
    t = vcat(t, BSplineTriplets([rows[left]; rows[left]], [fill(1, nl); fill(2, nl)],
                                [@. 0.5 + (b1[left] - 1); @. 0.5 - (b1[left] - 1)],
                                [fill(-1 / d[1], nl); fill(1 / d[1], nl)], zeros(2nl)))
    return vcat(t, BSplineTriplets([rows[right]; rows[right]], [fill(n + 1, nr); fill(n, nr)],
                                   [@. 0.5 + (b2[right] - 1); @. 0.5 - (b2[right] - 1)],
                                   [fill(1 / d[end], nr); fill(-1 / d[end], nr)], zeros(2nr)))
end

function cyclic_bspline_triplets(knots, L, rows, idx, b1, b2)
    n = length(knots)
    d = mod.(knots[[2:n; 1]] .- knots, L)
    d2 = mod.(knots[[3:n; 1; 2][1:n]] .- knots, L)
    d2[d2 .== 0] .= L
    d, d2 = d[[n; 1:(n - 1)]], d2[[n; 1:(n - 1)]]
    s1, s2 = idx, mod.(idx, n) .+ 1
    h = d[s2]
    xl = @. b2 * h / d2[s2] * b2
    xr = @. b1 * h / d2[s1] * b1
    return BSplineTriplets([rows; rows; rows], [s1 .+ 2; s1; s1 .+ 1],
                           [xl; xr; @. 1 - (b1 * h / d2[s1] * b1 + b2 * h / d2[s2] * b2)],
                           [@. 2 / d2[s2] * b2; @. -(2 / d2[s1] * b1); @. 2 / d2[s1] * b1 - 2 / d2[s2] * b2],
                           [@. 2 / d2[s2] / h; @. 2 / d2[s1] / h; @. -(2 / d2[s1] / h) - 2 / d2[s2] / h])
end

# fmesher's boundary conditions on the n + 1 functions of an open mesh:
# a Neumann end adds its two end functions, a Dirichlet end subtracts the
# outer one, a clamped free end replaces them by 2ψ₁ and ψ₂ - ψ₁.
function bspline_boundaries(mesh::IntervalMesh, t::BSplineTriplets)
    i, j, x, dx, d2x = copy(t.i), copy(t.j), copy(t.x), copy(t.dx), copy(t.d2x)
    m = nbasis(mesh)
    function clamp_end!(at, other)
        e = findall(==(at), j)
        append!(i, i[e]); append!(j, fill(other, length(e))); append!(x, -x[e]); append!(dx, -dx[e])
        append!(d2x, -d2x[e])
        x[e] .*= 2; dx[e] .*= 2; d2x[e] .*= 2
    end
    if mesh.boundary[1] in (:dirichlet, :neumann)
        outer = j .== 1
        j[.!outer] .-= 1
        if mesh.boundary[1] == :dirichlet
            x[outer] .= .-x[outer]; dx[outer] .= .-dx[outer]; d2x[outer] .= .-d2x[outer]
        end
    elseif mesh.free_clamped[1]
        clamp_end!(1, 2)
    end
    if mesh.boundary[2] == :dirichlet
        outer = j .> m
        j[outer] .-= 1
        x[outer] .= .-x[outer]; dx[outer] .= .-dx[outer]; d2x[outer] .= .-d2x[outer]
    elseif mesh.boundary[2] == :neumann
        j[j .> m] .= m
    elseif mesh.free_clamped[2]
        clamp_end!(m, m - 1)
    end
    return BSplineTriplets(i, j, x, dx, d2x)
end

# fmesher's sparseMatrix_nonzero: zero values dropped, then entries of the
# same (row, column) added.
function nonzero_sparse(i, j, x, nrow, ncol)
    keep = x .!= 0
    return sparse(i[keep], j[keep], x[keep], nrow, ncol)
end

# The projector of a degree-2 mesh and of the first and second derivatives
# of its basis functions (see basis_derivatives).
function quadratic_basis_derivatives(mesh::IntervalMesh, points::AbstractVector{<:Real}; weights = 1.0,
                                     numerics::Numerics = ExactNumerics())
    t = quadratic_bspline(mesh, points; numerics = numerics)
    w = weights isa Real ? fill(Float64(weights), length(points)) : Float64.(weights)
    k, m = length(points), nbasis(mesh)
    return (A = nonzero_sparse(t.i, t.j, w[t.i] .* t.x, k, m), dA = nonzero_sparse(t.i, t.j, w[t.i] .* t.dx, k, m),
            d2A = nonzero_sparse(t.i, t.j, w[t.i] .* t.d2x, k, m))
end

"""
    cholmod_crossprod(A, B)

`AᵀB` accumulated as CHOLMOD's sparse product (`cholmod_ssmult`, R's Matrix
`t(A) %*% B`) does: entry `(i, j)` adds `A[k, i] B[k, j]` over increasing
`k` with fused multiply-adds.
"""
function cholmod_crossprod(A::SparseMatrixCSC, B::SparseMatrixCSC)
    At = sparse(A')
    m, n = size(A, 2), size(B, 2)
    w = zeros(m)
    mark = zeros(Int, m)
    I, J, V = Int[], Int[], Float64[]
    for j in 1:n
        start = length(I) + 1
        for p in nzrange(B, j)
            k, b = rowvals(B)[p], nonzeros(B)[p]
            for q in nzrange(At, k)
                i = rowvals(At)[q]
                mark[i] == j || (mark[i] = j; w[i] = 0.0; push!(I, i); push!(J, j))
                w[i] = fma(nonzeros(At)[q], b, w[i])
            end
        end
        for r in start:length(I)
            push!(V, w[I[r]])
        end
    end
    return sparse(I, J, V, m, n)
end

# The finite element matrices of a degree-2 mesh (fm_fem.fm_mesh_1d): the
# basis and its derivatives at three Gauss-Legendre points per interval, with
# the square roots of the weights folded into the rows, then C = AᵀA,
# G₁ = A′ᵀA′, G₂ = A″ᵀA″ and the lumped C̃ = diag(row sums of C). On a cyclic
# mesh the last interval wraps round to the first knot one period later
# (fmesher's fork's fix 004; under INLACompat in its arithmetic).
function quadratic_fem_matrices(mesh::IntervalMesh; numerics::Numerics = ExactNumerics())
    b = quadrature_basis(mesh, numerics)
    c1 = cholmod_crossprod(b.A, b.A)
    c0 = zeros(size(c1, 1))
    for j in axes(c1, 2), p in nzrange(c1, j)
        c0[rowvals(c1)[p]] += nonzeros(c1)[p]
    end
    return FEMMatrices(Diagonal(c0), c1, cholmod_crossprod(b.dA, b.dA), cholmod_crossprod(b.d2A, b.d2A))
end

# The basis and its derivatives at three Gauss-Legendre points per knot
# interval, rows scaled by the square roots of the quadrature weights.
function quadrature_basis(mesh::IntervalMesh, numerics::Numerics)
    s = mesh.knots
    last_end = numerics isa INLACompat ? s[1] + (mesh.interval[2] - mesh.interval[1]) : cyclic_wrap_end(mesh)
    lower, upper = iscyclic(mesh) ? (s, [s[2:end]; last_end]) : (s[1:(end - 1)], s[2:end])
    mid, half = (lower .+ upper) ./ 2, (upper .- lower) ./ 2
    r = sqrt(3 / 5)
    points = [mid; mid .- half .* r; mid .+ half .* r]
    weights = sqrt.([half .* 8 ./ 9; half .* 5 ./ 9; half .* 5 ./ 9])
    return basis_derivatives(mesh, points; weights = weights, numerics = numerics)
end

# fm_fem's cross terms of a degree-2 mesh: ∫ψᵢψⱼ′, ∫ψᵢψⱼ″ and ∫ψᵢ′ψⱼ″.
function quadratic_cross_terms(mesh::IntervalMesh, numerics::Numerics)
    b = quadrature_basis(mesh, numerics)
    return (g01 = cholmod_crossprod(b.A, b.dA), g02 = cholmod_crossprod(b.A, b.d2A),
            g12 = cholmod_crossprod(b.dA, b.d2A))
end
