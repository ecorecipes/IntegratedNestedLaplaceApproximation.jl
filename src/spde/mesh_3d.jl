# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's 3-D meshes (fm_mesh_3d): tetrahedralisations from given vertices
# and tetrahedra, their neighbours, finite element matrices, point location,
# projectors and utilities. Follows fmesher 0.8.0.9005 (MPL-2.0): R/mesh_3d.R,
# R/fem.R (fm_fem.fm_mesh_3d, fm_sizes.fm_mesh_3d), R/bary.R and R/basis.R (the
# 3-D methods), R/components.R, R/mesh.R, and the C++ of src/mesh3.cc
# (orientation, neighbours, barycentric coordinates) and src/locator.cc
# (TetraLocator). Docs: docs/src/guide/inlabru_coverage.md.

"""
    TetrahedronMesh(vertices, tetrahedra)

A tetrahedralisation of a domain in space, fmesher's `fm_mesh_3d(loc, tv)`:
`vertices` is an `n × 3` matrix of coordinates and `tetrahedra` a `t × 4`
matrix of vertex indices. As fmesher does, each tetrahedron is oriented to
positive volume (fmesher swaps its first two vertices otherwise), and
vertices that belong to no tetrahedron are dropped, the others keeping their
order. A tetrahedron of zero volume is an error. fmesher builds no
tetrahedralisations of its own (`fm_delaunay_3d` is Qhull's, through the
geometry package); nor does the port.

Its basis functions are piecewise linear: the barycentric coordinates of
each tetrahedron. [`basis`](@ref) (points located as fmesher's `TetraLocator`
does under [`INLACompat`](@ref)), [`MeshEvaluator`](@ref), [`fem_matrices`](@ref),
[`mesh_sizes`](@ref), [`centroids`](@ref), [`bounding_box`](@ref),
[`diameter`](@ref), [`mesh_components`](@ref) and [`submesh`](@ref) take it,
and so do the SPDE models ([`spde2_matern`](@ref), [`spde2_pcmatern`](@ref)),
with `d = 3`, through R-INLA's interface: `f(field, spde)` with a projector
in `control_predictor`, or `f((x, y, z), spde)`.
"""
struct TetrahedronMesh <: AbstractMesh
    vertices::Matrix{Float64}
    tetrahedra::Matrix{Int}
    function TetrahedronMesh(vertices::AbstractMatrix{<:Real}, tetrahedra::AbstractMatrix{<:Integer})
        size(vertices, 2) == 3 || throw(DimensionMismatch("the vertices of a 3-D mesh must have 3 columns"))
        size(tetrahedra, 2) == 4 || throw(DimensionMismatch("tetrahedra must have 4 columns"))
        n = size(vertices, 1)
        all(v -> 1 <= v <= n, tetrahedra) || throw(ArgumentError("tetrahedron vertex indices must lie in 1:$n"))
        V = Matrix{Float64}(vertices)
        T = Matrix{Int}(tetrahedra)
        for t in axes(T, 1)
            v = tetrahedron_volume(V, T[t, 1], T[t, 2], T[t, 3], T[t, 4])
            v == 0 && throw(ArgumentError("tetrahedron $t is degenerate"))
            v < 0 && ((T[t, 1], T[t, 2]) = (T[t, 2], T[t, 1]))
        end
        used = falses(n)
        used[vec(T)] .= true
        if !all(used)
            index = cumsum(used)
            V, T = V[used, :], index[T]
        end
        return new(V, T)
    end
end

nvertices(m::TetrahedronMesh) = size(m.vertices, 1)
ntetrahedra(m::TetrahedronMesh) = size(m.tetrahedra, 1)
nbasis(m::TetrahedronMesh) = nvertices(m)
manifold_dim(::TetrahedronMesh) = 3
diameter(m::TetrahedronMesh) = diameter(m.vertices)

Base.show(io::IO, m::TetrahedronMesh) =
    print(io, "TetrahedronMesh($(nvertices(m)) vertices, $(ntetrahedra(m)) tetrahedra)")

# fmesher's Mesh3::tetraVolume: the signed volume of (s0, s1, s2, s3),
# (s0 - s3) ⋅ ((s1 - s3) × (s2 - s3))/6 with the reference build's fused
# products (see volume3), positive when the edges from s3 form a right-handed
# system.
tetra_volume(s0, s1, s2, s3) = volume3(s0 .- s3, s1 .- s3, s2 .- s3) / 6.0
tetrahedron_volume(V::AbstractMatrix, i, j, k, l) =
    tetra_volume(vertex3(V, i), vertex3(V, j), vertex3(V, k), vertex3(V, l))

# fmesher's Mesh3::barycentric: the volumes of the sub-tetrahedra opposite
# each vertex, scaled by the reciprocal of their sum.
function tetrahedron_barycentric(mesh::TetrahedronMesh, t::Integer, s)
    V, T = mesh.vertices, mesh.tetrahedra
    p0, p1, p2, p3 = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3]), vertex3(V, T[t, 4])
    b = (tetra_volume(p3, p2, p1, s), tetra_volume(p2, p3, p0, s), tetra_volume(p1, p0, p3, s),
         tetra_volume(p0, p1, p2, s))
    return b .* (1.0 / (((b[1] + b[2]) + b[3]) + b[4]))
end

# The faces of a tetrahedron opposite each of its vertices, as fmesher's
# local triangles (Mesh3::make_M_local), each counter-clockwise seen from
# outside the tetrahedron.
const TETRAHEDRON_FACES = ((4, 3, 2), (3, 4, 1), (2, 1, 4), (1, 2, 3))

"""
    tetrahedron_graph(mesh::TetrahedronMesh)

The neighbours of a [`TetrahedronMesh`](@ref)'s tetrahedra, as fmesher's
`fm_mesh_3d` stores them (`mesh\$graph`): `tt[t, k]`, the tetrahedron across
the face opposite vertex `k` of `t` (0 on the boundary; fmesher's `NA`);
`tti[t, k]`, the vertex of that tetrahedron opposite the shared face; and
`vv`, the vertices' adjacency matrix (1 for the vertices of a common
tetrahedron). The faces are matched as fmesher's `Mesh3::rebuildTT` matches
them, by vertices in opposite orientations.
"""
function tetrahedron_graph(mesh::TetrahedronMesh)
    T = mesh.tetrahedra
    nt = size(T, 1)
    face(t, k) = (f = TETRAHEDRON_FACES[k]; (T[t, f[1]], T[t, f[2]], T[t, f[3]]))
    reversed(f) = ((f[3], f[2], f[1]), (f[1], f[3], f[2]), (f[2], f[1], f[3]))
    tt = zeros(Int, nt, 4)
    stored = Dict{NTuple{3, Int}, Int}()
    function lookup(f)
        for r in reversed(f)
            haskey(stored, r) && return stored[r]
        end
        return 0
    end
    for t in 1:nt, k in 1:4                      # fmesher's two passes over the faces
        f = face(t, k)
        tt[t, k] = lookup(f)
        haskey(stored, f) || (stored[f] = t)
    end
    for t in 1:nt, k in 1:4
        tt[t, k] == 0 && (tt[t, k] = lookup(face(t, k)))
    end
    tti = zeros(Int, nt, 4)
    for t in 1:nt, k in 1:4
        u = tt[t, k]
        u == 0 && continue
        tti[t, k] = something(findfirst(==(t), view(tt, u, :)), 0)
    end
    I, J = Int[], Int[]
    for t in 1:nt, i in 1:4, j in 1:4
        i == j || (push!(I, T[t, i]); push!(J, T[t, j]))
    end
    vv = sparse(I, J, ones(length(I)), nvertices(mesh), nvertices(mesh), (a, b) -> a)
    return (; tt, tti, vv)
end

# ---------------------------------------------------------------------------
# Finite element matrices and sizes, as fmesher's R computes them.

# R's row_cross_product (each product and difference rounded) and rowSums
# (from zero, in order).
r_cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
r_rowsum3(a) = (a[1] + a[2]) + a[3]

# The edges of fmesher's fm_fem.fm_mesh_3d: v2 - v1, v3 - v2, v4 - v3, v1 - v4.
function tetrahedron_edges(mesh::TetrahedronMesh, t::Integer)
    V, T = mesh.vertices, mesh.tetrahedra
    v = (vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3]), vertex3(V, T[t, 4]))
    return (v[2] .- v[1], v[3] .- v[2], v[4] .- v[3], v[1] .- v[4])
end

# fmesher's volumes: abs(rowSums(row_cross_product(e1, e2) * e3))/6.
r_tetrahedron_volume(e) = abs(r_rowsum3(r_cross3(e[1], e[2]) .* e[3])) / 6

"""
    tetrahedron_fem(mesh)

The finite element matrices of fmesher's `fm_fem.fm_mesh_3d`, in R's
arithmetic: the tetrahedra's volumes `ta`; the lumped masses `va` (a quarter
of the volumes around each vertex, R's `sparseMatrix` summing them in
order); the stiffness matrix `g1`, `Bᵀ B/(36 v)` per tetrahedron with `B`
the face normals (`GG %*% t(GG)` by the reference BLAS's fused `dgemm`),
summed in order; `g2 = g1 diag(1/va) g1` (Matrix's products: the columns
scaled, then CHOLMOD's `ssmult`); and the consistent mass matrix `c1`
(`v/10` on the diagonal and `v/20` off it, which fmesher does not compute in
3-D).
"""
function tetrahedron_fem(mesh::TetrahedronMesh)
    T, n = mesh.tetrahedra, nvertices(mesh)
    nt = size(T, 1)
    ta = zeros(nt)
    gi, gj, gx = Int[], Int[], Float64[]
    ci, cj, cx = Int[], Int[], Float64[]
    for t in 1:nt
        e = tetrahedron_edges(mesh, t)
        ta[t] = r_tetrahedron_volume(e)
        G = (r_cross3(e[2], e[3]), .-r_cross3(e[3], e[4]), r_cross3(e[4], e[1]), .-r_cross3(e[1], e[2]))
        for j in 1:4, i in 1:4                   # as.vector of the 4 × 4 product, column by column
            m = fma(G[j][3], G[i][3], fma(G[j][2], G[i][2], G[j][1] * G[i][1]))
            push!(gi, T[t, j]); push!(gj, T[t, i]); push!(gx, m / ta[t] / 36)
            push!(ci, T[t, i]); push!(cj, T[t, j]); push!(cx, ta[t] / (i == j ? 10 : 20))
        end
    end
    rows = vec(T)
    c0 = triplet_sum(rows, rows, repeat(ta ./ 4, 4), n)
    va = [c0[i, i] for i in 1:n]
    g1 = triplet_sum(gi, gj, gx, n)
    scaled = copy(g1)
    d = 1 ./ va
    for j in axes(scaled, 2), p in nzrange(scaled, j)
        nonzeros(scaled)[p] *= d[j]
    end
    return (; va, ta, c1 = sparse(ci, cj, cx, n, n), g1, g2 = fused_product(scaled, g1))
end

"""
    fem_matrices(mesh::TetrahedronMesh; numerics = ExactNumerics())
    fem_matrices(mesh::TetrahedronMesh, order; numerics = ExactNumerics())

The finite element matrices of a [`TetrahedronMesh`](@ref), fmesher's
`fm_fem` (see [`tetrahedron_fem`](@ref)): `c0` (the lumped masses), `g1` and
`g2`, as fmesher's R computes them under either numerics, bit for bit, and
`c1`, the consistent mass matrix, which fmesher does not compute on 3-D
meshes. The second form is fmesher's list: `c0`, `c1`, `cc` (`c0`), `g1`,
`g2`, and the vertices' and tetrahedra's volumes `va` and `ta`; as fmesher,
it computes no `g3`, … and warns for `order > 2`.
"""
function fem_matrices(mesh::TetrahedronMesh; numerics::Numerics = ExactNumerics())
    f = tetrahedron_fem(mesh)
    return FEMMatrices(Diagonal(f.va), f.c1, f.g1, f.g2)
end

function fem_matrices(mesh::TetrahedronMesh, order::Integer; numerics::Numerics = ExactNumerics())
    order >= 1 || throw(ArgumentError("the order must be at least 1"))
    order > 2 && @warn "Only fem order <= 2 implemented for 3-D meshes (as in fmesher)"
    f = tetrahedron_fem(mesh)
    c0 = Diagonal(f.va)
    return (; c0, c1 = f.c1, cc = c0, g1 = f.g1, g2 = f.g2, va = f.va, ta = f.ta)
end

"""
    mesh_sizes(mesh::TetrahedronMesh; numerics = ExactNumerics())

The sizes of a [`TetrahedronMesh`](@ref)'s tetrahedra and vertices
(fmesher's `fm_sizes`), in R's arithmetic (its `^0.5` the C library's `pow`
under [`INLACompat`](@ref)): the tetrahedra's volumes (`cell`); the areas of
the faces opposite each vertex (`cell_face`, a row each); the lengths of the
edges from each vertex to the next, the fourth to the first (`cell_edge`);
and a quarter of the volumes around each vertex (`vertex`).
"""
function mesh_sizes(mesh::TetrahedronMesh; numerics::Numerics = ExactNumerics())
    nt = ntetrahedra(mesh)
    cell, cell_face, cell_edge = zeros(nt), zeros(nt, 4), zeros(nt, 4)
    for t in 1:nt
        e = tetrahedron_edges(mesh, t)
        cell[t] = r_tetrahedron_volume(e)
        normals = (r_cross3(e[2], e[3]), r_cross3(e[3], e[4]), r_cross3(e[4], e[1]), r_cross3(e[1], e[2]))
        for k in 1:4
            cell_face[t, k] = r_square_root(numerics, r_rowsum3(normals[k] .* normals[k])) / 2
            cell_edge[t, k] = r_square_root(numerics, r_rowsum3(e[k] .* e[k]))
        end
    end
    rows = vec(mesh.tetrahedra)
    c0 = triplet_sum(rows, rows, repeat(cell ./ 4, 4), nvertices(mesh))
    return (; cell, cell_face, cell_edge, vertex = [c0[i, i] for i in 1:nvertices(mesh)])
end

"""
    centroids(mesh::TetrahedronMesh; numerics = ExactNumerics())

The centroids of a [`TetrahedronMesh`](@ref)'s tetrahedra (fmesher's
`fm_centroids`), a row each, in R's arithmetic.
"""
function centroids(mesh::TetrahedronMesh; numerics::Numerics = ExactNumerics())
    V, T = mesh.vertices, mesh.tetrahedra
    return (V[T[:, 1], :] .+ V[T[:, 2], :] .+ V[T[:, 3], :] .+ V[T[:, 4], :]) ./ 4
end

bounding_box(m::TetrahedronMesh) = bounding_box(m.vertices)

"""
    mesh_components(mesh::TetrahedronMesh; numerics = ExactNumerics())

The connected parts of a [`TetrahedronMesh`](@ref) (fmesher's
`fm_components`): tetrahedra sharing a face are connected. A named tuple of
the `component` of each `vertex` and each `tetrahedron` (fmesher's `tetra`),
numbered from the part with the first tetrahedron, and `info`, a table of
the parts' numbers of vertices (`nV`) and tetrahedra (`nT`) and volumes (in
R's arithmetic). Parts that touch at a vertex or an edge only are separate;
their common vertices belong to the last, with a warning, as in fmesher.
"""
function mesh_components(mesh::TetrahedronMesh; numerics::Numerics = ExactNumerics())
    T = mesh.tetrahedra
    nt = size(T, 1)
    tt = tetrahedron_graph(mesh).tt
    vertex, tetrahedron = zeros(Int, nvertices(mesh)), zeros(Int, nt)
    component = 0
    while (start = findfirst(iszero, tetrahedron)) !== nothing
        component += 1
        tetrahedron[start] = component
        queue = [start]
        while !isempty(queue)
            t = pop!(queue)
            for u in view(tt, t, :)
                u > 0 && tetrahedron[u] == 0 && (tetrahedron[u] = component; push!(queue, u))
            end
        end
        corners = unique(vec(T[tetrahedron .== component, :]))
        shared = filter(v -> vertex[v] > 0, corners)
        isempty(shared) ||
            @warn "Corner- or edge-only connected tetrahedra detected (vertices $(join(sort(shared), ", ")));" *
                  " the vertices belong to the last component, as in fmesher."
        vertex[corners] .= component
    end
    ta = [r_tetrahedron_volume(tetrahedron_edges(mesh, t)) for t in 1:nt]
    info = DataFrame(component = 1:component, nV = [count(==(c), vertex) for c in 1:component],
                     nT = [count(==(c), tetrahedron) for c in 1:component],
                     volume = [r_sum(ta[tetrahedron .== c]) for c in 1:component])
    return (; vertex, tetrahedron, info)
end

"""
    submesh(mesh::TetrahedronMesh, tetrahedra)

The mesh of a subset of a [`TetrahedronMesh`](@ref)'s tetrahedra (fmesher's
`fm_subset`): their vertices, in their original order, and the tetrahedra
renumbered.
"""
function submesh(mesh::TetrahedronMesh, tetrahedra; numerics::Numerics = ExactNumerics())
    T = mesh.tetrahedra[tetrahedra, :]
    v = sort(unique(vec(T)))
    index = zeros(Int, nvertices(mesh))
    index[v] = eachindex(v)
    return TetrahedronMesh(mesh.vertices[v, :], index[T])
end

# ---------------------------------------------------------------------------
# Point location and projectors.

"""
    TetrahedronLocator(mesh)

fmesher's point locator for a [`TetrahedronMesh`](@ref) (`TetraLocator`,
src/locator.cc): the tetrahedra's bounding boxes in a segment tree over
their x-extents, with segment trees over the y-extents and interval trees
over the z-extents in its nodes. fmesher takes the first tetrahedron, in the
trees' order, whose barycentric coordinates for the point are all at least
`-10⁻¹⁴`; [`basis`](@ref) under [`INLACompat`](@ref) does too.
"""
struct TetrahedronLocator
    mesh::TetrahedronMesh
    tree::FmSegmentTree{FmSegmentTree{FmIntervalTree}}
    zlo::Vector{Float64}
    zhi::Vector{Float64}
end

function TetrahedronLocator(mesh::TetrahedronMesh)
    V, T = mesh.vertices, mesh.tetrahedra
    nt = size(T, 1)
    lo, hi = [zeros(nt) for _ in 1:3], [zeros(nt) for _ in 1:3]
    for t in 1:nt, d in 1:3                      # Mesh3::tetraBoundingBox's comparisons
        a, b, c, e = V[T[t, 1], d], V[T[t, 2], d], V[T[t, 3], d], V[T[t, 4], d]
        m = a < b ? a : b
        m = m < c ? m : c
        lo[d][t] = m < e ? m : e
        M = a > b ? a : b
        M = M > c ? M : c
        hi[d][t] = M > e ? M : e
    end
    ztree(s) = fm_interval_tree(s, lo[3], hi[3])
    ytree(s) = fm_segment_tree(s, lo[2], hi[2], ztree, FmIntervalTree)
    tree = fm_segment_tree(collect(1:nt), lo[1], hi[1], ytree, FmSegmentTree{FmIntervalTree})
    return TetrahedronLocator(mesh, tree, lo[3], hi[3])
end

# Calls f(t) for the candidate tetrahedra of point s, in fmesher's order,
# until it returns nonzero.
candidates(f, L::TetrahedronLocator, s) = fm_search(f, L.tree, s[1], s[2], s[3], L.zlo, L.zhi)

# fmesher's TetraLocator::locate: the first candidate whose barycentric
# coordinates are all ≥ -10⁻¹⁴, and the coordinates (0 if none).
function fm_locate(L::TetrahedronLocator, s)
    found = Ref((NaN, NaN, NaN, NaN))
    t = candidates(L, s) do t
        b = tetrahedron_barycentric(L.mesh, t, s)
        all(>=(-10.0 * MESH_EPSILON), b) || return 0
        found[] = b
        return t
    end
    return t, found[]
end

# The sign of the orientation determinant det(a - d, b - d, c - d), exactly:
# Shewchuk's floating-point filter, then rational arithmetic.
function orientation_sign(a::NTuple{3, Float64}, b::NTuple{3, Float64}, c::NTuple{3, Float64}, d::NTuple{3, Float64})
    adx, bdx, cdx = a[1] - d[1], b[1] - d[1], c[1] - d[1]
    ady, bdy, cdy = a[2] - d[2], b[2] - d[2], c[2] - d[2]
    adz, bdz, cdz = a[3] - d[3], b[3] - d[3], c[3] - d[3]
    bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
    cdxady, adxcdy = cdx * ady, adx * cdy
    adxbdy, bdxady = adx * bdy, bdx * ady
    det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady)
    permanent = (abs(bdxcdy) + abs(cdxbdy)) * abs(adz) + (abs(cdxady) + abs(adxcdy)) * abs(bdz) +
                (abs(adxbdy) + abs(bdxady)) * abs(cdz)
    bound = (7 + 56 * eps(0.5)) * eps(0.5) * permanent
    abs(det) > bound && return Int(sign(det))
    q = x -> Rational{BigInt}(x)
    A = ntuple(k -> q(a[k]) - q(d[k]), 3)
    B = ntuple(k -> q(b[k]) - q(d[k]), 3)
    C = ntuple(k -> q(c[k]) - q(d[k]), 3)
    return Int(sign(A[3] * (B[1] * C[2] - C[1] * B[2]) + B[3] * (C[1] * A[2] - A[1] * C[2]) +
                    C[3] * (A[1] * B[2] - B[1] * A[2])))
end

# The port's location (ExactNumerics): of the candidates whose barycentric
# coordinates are all ≥ -10⁻¹⁴, once those of the faces through the point (by
# exact orientation tests) are zero, the one in which the point is most
# interior, its coordinates clamped at zero and renormalised.
function locate_exact(L::TetrahedronLocator, s)
    V, T = L.mesh.vertices, L.mesh.tetrahedra
    best, bestb, bestmin = 0, (NaN, NaN, NaN, NaN), -Inf
    candidates(L, s) do t
        b = tetrahedron_barycentric(L.mesh, t, s)
        p = ntuple(k -> vertex3(V, T[t, k]), 4)
        b = ntuple(k -> (f = TETRAHEDRON_FACES[k];
                         orientation_sign(p[f[1]], p[f[2]], p[f[3]], s) == 0 ? 0.0 : b[k]), 4)
        m = minimum(b)
        if m >= -10.0 * MESH_EPSILON && m > bestmin
            best, bestb, bestmin = t, b, m
        end
        return 0
    end
    best == 0 && return 0, bestb
    w = max.(bestb, 0.0)
    return best, w ./ (((w[1] + w[2]) + w[3]) + w[4])
end

# The points of a 3-D mesh, a tuple each.
function space_points(points::AbstractMatrix)
    size(points, 2) == 3 || throw(DimensionMismatch("points in a 3-D mesh must have 3 columns"))
    return [(Float64(p[1]), Float64(p[2]), Float64(p[3])) for p in eachrow(points)]
end
space_points(points::AbstractVector) = [(Float64(p[1]), Float64(p[2]), Float64(p[3])) for p in points]

"""
    barycentric_coordinates(mesh::TetrahedronMesh, points; numerics = ExactNumerics())

The tetrahedron of a [`TetrahedronMesh`](@ref) that contains each point
(`points` a `k × 3` matrix or a vector of points) and the point's
barycentric coordinates in it, fmesher's `fm_bary`: a named tuple of
`index`, each point's tetrahedron (0 if it is in none or has a missing
coordinate), and `where`, a row of four coordinates per point (`NaN`
without a tetrahedron), in the order of the tetrahedron's vertices. Under
[`INLACompat`](@ref), fmesher's tetrahedron and coordinates bit for bit
([`TetrahedronLocator`](@ref)): for a point on a face, an edge or a vertex
they keep rounding residuals of order 10⁻¹⁷, of either sign, for the
vertices off it (fmesher does not clamp them in 3-D). Under
[`ExactNumerics`](@ref), the tetrahedron in which the point is most
interior, with exact zeros for the faces through the point (by exact
orientation tests; a point at a vertex has the single coordinate 1),
clamped at zero and renormalised. [`simplices`](@ref)`(::TetrahedronMesh,
bary)` gives the points' tetrahedra, and
[`barycentric_points`](@ref)`(::TetrahedronMesh, bary)` the points back.
"""
function barycentric_coordinates(mesh::TetrahedronMesh, points; numerics::Numerics = ExactNumerics())
    rows = space_points(points)
    L = TetrahedronLocator(mesh)
    index, where = zeros(Int, length(rows)), fill(NaN, length(rows), 4)
    for (r, s) in enumerate(rows)
        any(isnan, s) && continue
        t, b = numerics isa INLACompat ? fm_locate(L, s) : locate_exact(L, s)
        t == 0 && continue
        index[r] = t
        where[r, :] .= b
    end
    return (; index, where)
end

"""
    simplices(mesh::TetrahedronMesh)
    simplices(mesh::TetrahedronMesh, bary)

The tetrahedra of a [`TetrahedronMesh`](@ref), a row of four vertex numbers
each (fmesher's `fm_bary_simplex`); with barycentric coordinates
([`barycentric_coordinates`](@ref)`(::TetrahedronMesh, points)`), the rows
of the points' tetrahedra (zeros where a point has none).
"""
simplices(mesh::TetrahedronMesh) = mesh.tetrahedra
simplices(mesh::TetrahedronMesh, bary) = [i == 0 ? 0 : mesh.tetrahedra[i, c] for i in bary.index, c in 1:4]

"""
    barycentric_points(mesh::TetrahedronMesh, bary; numerics = ExactNumerics())

The points of barycentric coordinates in a [`TetrahedronMesh`](@ref)
(fmesher's `fm_bary_loc`): each the weighted sum of its tetrahedron's
vertices, in R's arithmetic, so that they are fmesher's bit for bit (`NaN`
for a point without a tetrahedron).
"""
function barycentric_points(mesh::TetrahedronMesh, bary; numerics::Numerics = ExactNumerics())
    V, S = mesh.vertices, simplices(mesh, bary)
    out = fill(NaN, length(bary.index), 3)
    for r in eachindex(bary.index)
        bary.index[r] == 0 && continue
        w = view(bary.where, r, :)
        for c in 1:3
            out[r, c] = ((V[S[r, 1], c] * w[1] + V[S[r, 2], c] * w[2]) + V[S[r, 3], c] * w[3]) + V[S[r, 4], c] * w[4]
        end
    end
    return out
end

"""
    basis(mesh::TetrahedronMesh, points; numerics = ExactNumerics())

The projector of a [`TetrahedronMesh`](@ref) at `points` (a `k × 3` matrix
or a vector of points), fmesher's `fm_basis`: row `i` holds the barycentric
coordinates of point `i` in its tetrahedron (see
[`barycentric_coordinates`](@ref)`(::TetrahedronMesh, points)`), a zero row
for a point outside the mesh. Exact zeros are not stored. Under
[`INLACompat`](@ref) it is fmesher's bit for bit, its small negative
coordinates (of order 10⁻¹⁷, for points on faces, edges or vertices) kept.
With `group`, `replicate`, `weights` or `block`, it is R-INLA's
`inla.spde.make.A`, as for the other meshes.
"""
function basis(mesh::TetrahedronMesh, points; numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(mesh, points; numerics, kwargs...)   # groups and replicates
    found = barycentric_coordinates(mesh, points; numerics)
    I, J, X = Int[], Int[], Float64[]
    for k in 1:4, r in eachindex(found.index)    # fmesher's triplets, by vertex then point
        t = found.index[r]
        (t == 0 || found.where[r, k] == 0) && continue
        push!(I, r); push!(J, mesh.tetrahedra[t, k]); push!(X, found.where[r, k])
    end
    return sparse(I, J, X, length(found.index), nbasis(mesh))
end
