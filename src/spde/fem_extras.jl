# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's finite element matrices of any order, with the extras its C++
# computes: the boundary matrix `b1`, `k = g - b` and its powers, the vertex
# and triangle areas, and anisotropic stiffness matrices (fmesher_fem in
# src/Rcpp_interface.cc; Mesh::calcQblocks and Mesh::calcQblocksAni in
# src/mesh.cc), and the higher orders of 1-D meshes (fm_fem.fm_mesh_1d in
# R/fem.R), fmesher 0.8.0.9005 (MPL-2.0). Docs: docs/src/guide/inlabru_coverage.md.

"""
    fem_matrices(mesh, order; aniso = nothing, numerics = ExactNumerics())

All of fmesher's `fm_fem(mesh, order)`, as a named tuple: the matrices of
[`FEMMatrices`](@ref) (`c0`, `c1`, `g1`, `g2`) and `cc` (the mass matrix
R-INLA's models use: `c0`, or `c1` on a degree-2 [`IntervalMesh`](@ref)),
with `g3`, `g4`, … up to `order` for `order > 2`. As fmesher computes them:

* on a [`TriangleMesh`](@ref) or [`SphereMesh`](@ref), `gₖ = G C̃⁻¹ gₖ₋₁`
  (fmesher's C++, with its sparse products), and also `b1`, the boundary
  term `∫_∂Ω ψᵢ ∂ψⱼ/∂n` of the triangles with an edge on the boundary,
  `k1 = g1 - b1` and `kₖ = kₖ₋₁ C̃⁻¹ k1`, the vertices' areas `va` (the
  diagonal of `c0`) and the triangles' `ta`;
* on an [`IntervalMesh`](@ref), `gₖ = sym(g2ᵀ C̃⁻¹ gₖ₋₂)` with
  `sym(M) = (M + Mᵀ)/2` (fmesher's R, with R's sparse products), and on a
  degree-2 mesh also the cross terms `g01`, `g02` and `g12` (`∫ψᵢψⱼ′`,
  `∫ψᵢψⱼ″`, `∫ψᵢ′ψⱼ″`).

`aniso = (γ, v)` adds fmesher's anisotropic stiffness matrices `g1aniso`,
`g2aniso`, … up to `order` of a 2-D mesh, for the operator `∇⋅H∇` with
`H = γ²I + vvᵀ`: `γ` and the vectors `v` (an `n × 2` or `n × 3` matrix,
tangent to a sphere) are given per vertex and averaged over each triangle.
fmesher's documentation writes `H = γI + vvᵀ`, but its code squares `γ`.
"""
function fem_matrices(mesh::Union{TriangleMesh, SphereMesh}, order::Integer; aniso = nothing,
                      numerics::Numerics = ExactNumerics())
    order >= 1 || throw(ArgumentError("the order must be at least 1"))
    blocks = fem_blocks(mesh, numerics)
    d = 1 ./ blocks.c0
    g = powers(blocks.g1, blocks.g1 * Diagonal(d), order)
    k1 = blocks.g1 - blocks.b1
    k = powers(k1, Diagonal(d) * k1, order; right = true)
    c0 = Diagonal(blocks.c0)
    out = (; c0, c1 = blocks.c1, cc = c0, numbered(:g, g)..., b1 = blocks.b1, numbered(:k, k)..., va = blocks.c0,
           ta = blocks.ta)
    aniso === nothing && return out
    ga = anisotropic_stiffness(mesh, aniso..., numerics)
    return (; out..., numbered(:g, powers(ga, ga * Diagonal(d), order), "aniso")...)
end

function fem_matrices(mesh::IntervalMesh, order::Integer; numerics::Numerics = ExactNumerics())
    order >= 1 || throw(ArgumentError("the order must be at least 1"))
    fem = fem_matrices(mesh; numerics)
    cross = mesh.degree == 2 ? quadratic_cross_terms(mesh, numerics) : (;)
    g = SparseMatrixCSC{Float64, Int}[fem.g1, fem.g2]
    c0 = diag(fem.c0)
    tmp = sparse(fem.g2') * Diagonal(1 ./ c0)
    for k in 3:order
        M = sparse_product(tmp, g[k - 2])
        push!(g, (M + sparse(M')) / 2)
    end
    cc = mesh.degree == 2 ? fem.c1 : fem.c0
    return (; c0 = fem.c0, c1 = fem.c1, cc, numbered(:g, g[1:max(order, 2)])..., cross...)
end

# The names g1, g2, … (with a suffix) of a vector of matrices.
numbered(prefix::Symbol, matrices, suffix = "") =
    NamedTuple{Tuple(Symbol(prefix, k, suffix) for k in eachindex(matrices))}(Tuple(matrices))

# m₁ = M and mₖ = T mₖ₋₁ (or mₖ₋₁ T with `right`), with fmesher's sparse
# products, up to `order`.
function powers(M::SparseMatrixCSC, T::SparseMatrixCSC, order::Integer; right::Bool = false)
    out = [M]
    for _ in 2:order
        push!(out, right ? sparse_product(out[end], T) : sparse_product(T, out[end]))
    end
    return out
end

"""
    sparse_product(A, B)

`A B` as fmesher's C++ sparse matrices (and CHOLMOD, for R's Matrix)
multiply: entry `(i, j)` accumulates `A[i, k] B[k, j]` over increasing `k`
with fused multiply-adds, and is stored once touched, even if zero.
"""
function sparse_product(A::SparseMatrixCSC, B::SparseMatrixCSC)
    size(A, 2) == size(B, 1) || throw(DimensionMismatch("A has $(size(A, 2)) columns, B $(size(B, 1)) rows"))
    At, Bt = sparse(A'), sparse(B')
    n, m = size(A, 1), size(B, 2)
    acc, seen = zeros(m), zeros(Int, m)
    I, J, V = Int[], Int[], Float64[]
    for i in 1:n
        start = length(J) + 1
        for p in nzrange(At, i)
            k, a = rowvals(At)[p], nonzeros(At)[p]
            for q in nzrange(Bt, k)
                j = rowvals(Bt)[q]
                seen[j] == i || (seen[j] = i; push!(I, i); push!(J, j))
                acc[j] = fma(a, nonzeros(Bt)[q], acc[j])
            end
        end
        for r in start:length(J)
            push!(V, acc[J[r]])
            acc[J[r]] = 0.0
        end
    end
    return sparse(I, J, V, n, m)
end

# A triangle's vertices, edge vectors (eᵢ opposite vertex i), area (geodesic
# on a sphere) and the area `fa` of the flat triangle, as fmesher's C++
# computes them.
function triangle_geometry(mesh::TriangleMesh, t::Integer, ::Numerics)
    V, T = mesh.vertices, mesh.triangles
    v = (T[t, 1], T[t, 2], T[t, 3])
    s = (vertex(V, v[1])..., 0.0), (vertex(V, v[2])..., 0.0), (vertex(V, v[3])..., 0.0)
    e = (s[3] .- s[2], s[1] .- s[3], s[2] .- s[1])
    a = triangle_area(vertex(V, v[1]), vertex(V, v[2]), vertex(V, v[3]))
    return v, e, a, abs(cross2(e[1], e[2])) / 2
end

function triangle_geometry(mesh::SphereMesh, t::Integer, numerics::Numerics)
    V, T = mesh.vertices, mesh.triangles
    v = (T[t, 1], T[t, 2], T[t, 3])
    s = vertex3(V, v[1]), vertex3(V, v[2]), vertex3(V, v[3])
    e = (s[3] .- s[2], s[1] .- s[3], s[2] .- s[1])
    return v, e, sphere_triangle_area(s..., mesh.radius, numerics), norm3(cross3(e[1], e[2])) / 2
end

edge_dot(::TriangleMesh, a, b) = dot2(a, b)
edge_dot(::SphereMesh, a, b) = dot3(a, b)

# Whether the edge opposite each vertex of each triangle is on the boundary
# (has no other triangle).
function boundary_edges(T::AbstractMatrix{<:Integer})
    count = Dict{NTuple{2, Int}, Int}()
    edge(t, k) = minmax(T[t, mod1(k + 1, 3)], T[t, mod1(k + 2, 3)])
    for t in axes(T, 1), k in 1:3
        count[edge(t, k)] = get(count, edge(t, k), 0) + 1
    end
    return [count[edge(t, k)] == 1 for t in axes(T, 1), k in 1:3]
end

"""
    fem_blocks(mesh, numerics)

fmesher's `Mesh::calcQblocks`: the lumped masses `c0` (a vector), the mass
and stiffness matrices `c1` and `g1`, the boundary matrix `b1` (empty with
`boundary = false`) and the triangle areas `ta`, accumulated triangle by
triangle as fmesher does.
"""
function fem_blocks(mesh::Union{TriangleMesh, SphereMesh}, numerics::Numerics; boundary::Bool = true)
    n, T = nvertices(mesh), mesh.triangles
    c0, ta = zeros(n), zeros(size(T, 1))
    I, J, C, G = Int[], Int[], Float64[], Float64[]
    B = Dict{NTuple{2, Int}, Float64}()
    onboundary = boundary ? boundary_edges(T) : falses(size(T, 1), 3)
    for t in axes(T, 1)
        v, e, a, fa = triangle_geometry(mesh, t, numerics)
        ta[t] = a
        eij = [edge_dot(mesh, e[i], e[j]) for i in 1:3, j in 1:3]
        for i in 1:3
            c0[v[i]] += a / 3
            push!(I, v[i]); push!(J, v[i]); push!(C, a / 6); push!(G, eij[i, i] / (4 * fa))
            for j in (i + 1):3
                g = eij[i, j] / (4 * fa)
                append!(I, (v[i], v[j])); append!(J, (v[j], v[i]))
                append!(C, (a / 12, a / 12)); append!(G, (g, g))
            end
        end
        any(view(onboundary, t, :)) || continue
        w = -1 / (4 * fa)
        for i in 1:3, j in 1:3, k in 1:3
            onboundary[t, k] && i != k || continue
            B[(v[i], v[j])] = fma(eij[k, j], w, get(B, (v[i], v[j]), 0.0))
        end
    end
    keys_b = collect(keys(B))
    b1 = sparse(first.(keys_b), last.(keys_b), [B[key] for key in keys_b], n, n)
    return (; c0, c1 = sparse(I, J, C, n, n), g1 = sparse(I, J, G, n, n), b1, ta)
end

"""
    anisotropic_stiffness(mesh, γ, v, numerics)

fmesher's `Mesh::calcQblocksAni`: the stiffness matrix of `∇⋅H∇` with
`H = γ²I + vvᵀ`, `γ` and `v` averaged over each triangle's vertices. On a
sphere `v` is projected onto the triangle's plane, and `H` is
`nnᵀ + γ²(t₁t₁ᵀ + t₂t₂ᵀ) + vvᵀ` with `n` its normal and `t₁`, `t₂` an
orthonormal basis of the plane. Each pair of edges contributes
`eᵢᵀ adj(H) eⱼ/(4a)`, with `a` the flat area.
"""
function anisotropic_stiffness(mesh::Union{TriangleMesh, SphereMesh}, γ::AbstractVector{<:Real},
                               v::AbstractMatrix{<:Real}, numerics::Numerics)
    n = nvertices(mesh)
    length(γ) >= n || throw(DimensionMismatch("aniso's γ needs a value per vertex"))
    size(v, 1) >= n && size(v, 2) in (2, 3) || throw(DimensionMismatch("aniso's v needs a 2- or 3-vector per vertex"))
    vec3(i) = (Float64(v[i, 1]), Float64(v[i, 2]), size(v, 2) == 3 ? Float64(v[i, 3]) : 0.0)
    I, J, G = Int[], Int[], Float64[]
    for t in axes(mesh.triangles, 1)
        tv, e, _, fa = triangle_geometry(mesh, t, numerics)
        tγ = (Float64(γ[tv[1]]) + γ[tv[2]] + γ[tv[3]]) / 3.0
        u = (vec3(tv[1]) .+ vec3(tv[2]) .+ vec3(tv[3])) .* (1.0 / 3.0)
        aH = adjugate_tensor(mesh, e, tγ, u)
        eij = [(h = (dot3(aH[1], e[i]), dot3(aH[2], e[i]), dot3(aH[3], e[i])); dot3(h, e[j])) for i in 1:3, j in 1:3]
        for i in 1:3
            push!(I, tv[i]); push!(J, tv[i]); push!(G, eij[i, i] / (4 * fa))
            for j in (i + 1):3
                g = eij[i, j] / (4 * fa)
                append!(I, (tv[i], tv[j])); append!(J, (tv[j], tv[i])); append!(G, (g, g))
            end
        end
    end
    return sparse(I, J, G, n, n)
end

# adj(H) for a planar triangle: H = γ²I + uuᵀ in the plane.
function adjugate_tensor(::TriangleMesh, e, γ, u)
    γ2 = γ * γ
    return ((fma(u[2], u[2], γ2), -u[2] * u[1], 0.0), (-u[1] * u[2], fma(u[1], u[1], γ2), 0.0), (0.0, 0.0, 0.0))
end

# adj(H) on a sphere: H = Σₖ aₖaₖᵀ over the unit normal, the plane's
# orthonormal basis scaled by γ, and u projected onto the plane.
function adjugate_tensor(::SphereMesh, e, γ, u)
    normal = cross3(e[2], e[3]) .+ cross3(e[3], e[1]) .+ cross3(e[1], e[2])
    normal = normal .* (1.0 / norm3(normal))
    t1 = e[1] .* (1.0 / norm3(e[1]))
    t2 = cross3(normal, t1)
    t2 = t2 .* (1.0 / norm3(t2))
    a = (normal, t1 .* γ, t2 .* γ, map((ui, ni) -> fma(ni, -dot3(normal, u), ui), u, normal))
    H = ntuple(i -> ntuple(j -> foldl((h, ak) -> fma(ak[i], ak[j], h), a; init = 0.0), 3), 3)
    m(x, y, z, w) = fma(x, y, -(z * w))
    a11 = m(H[2][2], H[3][3], H[2][3], H[3][2])
    a12 = m(H[2][3], H[3][1], H[2][1], H[3][3])
    a13 = m(H[2][1], H[3][2], H[2][2], H[3][1])
    a22 = m(H[1][1], H[3][3], H[1][3], H[3][1])
    a23 = m(H[1][2], H[3][1], H[1][1], H[3][2])
    a33 = m(H[1][1], H[2][2], H[1][2], H[2][1])
    return ((a11, a12, a13), (a12, a22, a23), (a13, a23, a33))
end
