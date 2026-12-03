# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Finite element matrices of piecewise-linear bases (fmesher's fm_fem).
# Docs: docs/src/guide/spatial.md.

"""
    FEMMatrices

Finite element matrices of a mesh's piecewise-linear basis functions `ψᵢ`,
as fmesher's `fm_fem(mesh, order = 2)` computes them:

* `c0`: the lumped mass matrix `C̃ᵢᵢ = ∫ψᵢ` (diagonal; R-INLA's `M0` for
  the Matérn models, fmesher's `c0` and `cc`);
* `c1`: the mass matrix `Cᵢⱼ = ∫ψᵢψⱼ`;
* `g1`: the stiffness matrix `Gᵢⱼ = ∫∇ψᵢ⋅∇ψⱼ`;
* `g2 = G C̃⁻¹ G`, the precision structure of the Laplacian squared.

See [`fem_matrices`](@ref).
"""
struct FEMMatrices
    c0::Diagonal{Float64, Vector{Float64}}
    c1::SparseMatrixCSC{Float64, Int}
    g1::SparseMatrixCSC{Float64, Int}
    g2::SparseMatrixCSC{Float64, Int}
end

"""
    fem_matrices(mesh; numerics = ExactNumerics())

The [`FEMMatrices`](@ref) of `mesh`.

On a [`TriangleMesh`](@ref), each triangle with area `a` and edge vectors
`eᵢ` (opposite its vertex `i`) adds `a/3` to `C̃ᵢᵢ`, `a/6` to `Cᵢᵢ`, `a/12`
to `Cᵢⱼ` and `eᵢ⋅eⱼ/(4a)` to `Gᵢⱼ`. Contributions are accumulated triangle by
triangle, and `G C̃⁻¹ G` is formed row by row, as fmesher does (see
[`weighted_gram`](@ref)).

On an [`IntervalMesh`](@ref) the matrices are those of fmesher's
`fm_fem.fm_mesh_1d`. For degree 1, its boundary conditions follow fmesher:
a Dirichlet end has no basis function, and at a free end the stiffness
row of the end node is zero (so `G` is not symmetric there). For degree 2,
`c1`, `g1` and `g2` are the Gram matrices `∫ψᵢψⱼ`, `∫ψᵢ′ψⱼ′` and `∫ψᵢ″ψⱼ″` of
the quadratic B-splines (exact by three-point Gauss-Legendre quadrature on
each interval), and `c0` holds the row sums of `c1`; R-INLA's SPDE models use
`c1` (fmesher's `cc`) rather than `c0` on these meshes. They follow fmesher
with its fork's fixes 001 to 004 (see [`quadratic_bspline`](@ref)): on a
cyclic mesh the last knot interval wraps round to the first knot one period
later (official fmesher ends it at the end of the interval, which leaves out
the part before the first knot when the knots start after the interval
does).
"""
function fem_matrices end

function fem_matrices(mesh::TriangleMesh; numerics::Numerics = ExactNumerics())
    b = fem_blocks(mesh, numerics; boundary = false)
    return FEMMatrices(Diagonal(b.c0), b.c1, b.g1, weighted_gram(b.g1, 1 ./ b.c0))
end

"""
    weighted_gram(G, d)

`Gᵀ diag(d) G`, computed as fmesher (2-D) and the Matrix package (1-D) do:
row by row, entry `(i, j)` is `Σₖ (Gₖᵢ dₖ) Gₖⱼ` accumulated over increasing
`k` with fused multiply-adds. For a symmetric `G` the result is symmetric
only up to rounding, as fmesher's `g2` is.
"""
function weighted_gram(G::SparseMatrixCSC, d::AbstractVector)
    n = size(G, 2)
    Gt = sparse(G')
    acc = zeros(n)
    seen = zeros(Int, n)                  # seen[j] == i once row i has reached column j
    I, J, V = Int[], Int[], Float64[]
    for i in 1:n
        start = length(J) + 1
        for p in nzrange(G, i)
            k = rowvals(G)[p]
            w = nonzeros(G)[p] * d[k]
            for q in nzrange(Gt, k)
                j = rowvals(Gt)[q]
                seen[j] == i || (seen[j] = i; push!(I, i); push!(J, j))
                acc[j] = fma(w, nonzeros(Gt)[q], acc[j])
            end
        end
        for r in start:length(J)
            push!(V, acc[J[r]])
            acc[J[r]] = 0.0
        end
    end
    return sparse(I, J, V, n, n)
end

function fem_matrices(mesh::IntervalMesh; numerics::Numerics = ExactNumerics())
    mesh.degree == 2 && return quadratic_fem_matrices(mesh; numerics = numerics)
    s = mesh.knots
    n = length(s)
    if iscyclic(mesh)
        L = mesh.interval[2] - mesh.interval[1]
        ext = vcat(s[n] - L, s, s[1] + L)
        h = diff(ext)                                     # h[i] is the spacing left of knot i
        c0 = (ext[3:end] .- ext[1:(end - 2)]) ./ 2
        cl, cr = h[1:n] ./ 6, h[2:(n + 1)] ./ 6
        gl, gr = -1 ./ h[1:n], -1 ./ h[2:(n + 1)]
        c_diag, g_diag = (cl .+ cr) .* 2, .-gl .- gr
        left, right = vcat(n, 1:(n - 1)), vcat(2:n, 1)
        I = vcat(1:n, 1:n, 1:n)
        J = vcat(left, right, 1:n)
        c1 = sparse(I, J, vcat(cl, cr, c_diag), n, n)
        g1 = sparse(I, J, vcat(gl, gr, g_diag), n, n)
    else
        h = diff(s)
        c0 = vcat(h[1] / 2, (s[3:n] .- s[1:(n - 2)]) ./ 2, h[n - 1] / 2)
        cl = h ./ 6
        gl = -1 ./ h
        c_diag = (vcat(0.0, cl) .+ vcat(cl, 0.0)) .* 2
        g_diag = .-vcat(0.0, gl) .- vcat(gl, 0.0)
        # Off-diagonal entries (k + 1, k) and (k, k + 1), and the diagonal.
        lower = collect(zip(2:n, 1:(n - 1), gl, cl))
        upper = collect(zip(1:(n - 1), 2:n, gl, cl))
        diagonal = collect(zip(1:n, 1:n, g_diag, c_diag))
        mesh.boundary[1] == :free && (diagonal[1] = (1, 1, 0.0, c_diag[1]); upper[1] = (1, 2, 0.0, cl[1]))
        mesh.boundary[2] == :free && (diagonal[n] = (n, n, 0.0, c_diag[n]); lower[n - 1] = (n, n - 1, 0.0, cl[n - 1]))
        keep = collect(1:n)
        mesh.boundary[1] == :dirichlet && popfirst!(keep)
        mesh.boundary[2] == :dirichlet && pop!(keep)
        index = zeros(Int, n)
        index[keep] = 1:length(keep)
        entries = filter(e -> index[e[1]] > 0 && index[e[2]] > 0, vcat(lower, upper, diagonal))
        m = length(keep)
        I, J = [index[e[1]] for e in entries], [index[e[2]] for e in entries]
        g1 = sparse(I, J, [e[3] for e in entries], m, m)
        c1 = sparse(I, J, [e[4] for e in entries], m, m)
        c0 = c0[keep]
    end
    M = weighted_gram(g1, 1 ./ c0)
    return FEMMatrices(Diagonal(c0), c1, g1, (M + M') / 2)
end
