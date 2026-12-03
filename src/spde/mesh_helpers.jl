# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# R-INLA's mesh helpers that fmesher does not provide: inla.mesh.query
# (rinla/R/mesh.R) and inla.mesh.assessment (rinla/R/meshassessment.R, with
# fmesher's fm_assess, R/mesh_assessment.R, fmesher 0.8.0.9005, MPL-2.0, as
# its method :fmesher); and the diameter of a point set (inla.diameter,
# fmesher's fm_diameter.matrix). Docs: docs/src/guide/spatial.md.

"""
    mesh_query(mesh; tt_neighbours = nothing, vt_neighbours = nothing)

R-INLA's `inla.mesh.query`: neighbourhoods of triangles in a planar mesh, as
a `NamedTuple` with a `BitVector` over the triangles for each query given.

* `tt_neighbours = (triangles, orders)`: the triangles `orders` steps away
  from `triangles` across their edges;
* `vt_neighbours = (vertices, orders)`: the triangles with a vertex `orders`
  steps away from `vertices` along the mesh's edges (or, for order 0, at
  them).

`orders` (default 1) is a number or a range. For a range `a:b`, as R-INLA
computes it, the query takes the nodes `a` steps away, then steps on to the
neighbours of the last step's that are not `a` or `a - 1` steps away, up to
`b`; `tt_neighbours` keeps the last step's triangles, `vt_neighbours` those
of every step.

```julia
mesh_query(mesh; tt_neighbours = ([5, 9], 1:2)).tt_neighbours  # a BitVector
```
"""
function mesh_query(mesh::TriangleMesh; tt_neighbours = nothing, vt_neighbours = nothing)
    queries = Pair{Symbol, BitVector}[]
    tt_neighbours === nothing || push!(queries, :tt_neighbours => tt_query(mesh, query_spec(tt_neighbours)...))
    vt_neighbours === nothing || push!(queries, :vt_neighbours => vt_query(mesh, query_spec(vt_neighbours)...))
    return (; queries...)
end

query_spec(start) = (Int[start...], [1])
query_spec(spec::Tuple) = (Int[spec[1]...], Int[(length(spec) < 2 ? 1 : spec[2])...])

# R-INLA's indicator arithmetic: a level's new nodes are those next to it
# (`next`), less the current and previous levels.
query_frontier(next::BitVector, current, previous) = next .& (current .+ previous .<= 0)

function tt_query(mesh::TriangleMesh, start::Vector{Int}, orders::Vector{Int})
    nT = size(mesh.triangles, 1)
    TT = triangle_adjacency(mesh)
    step(a) = BitVector([any(k -> TT[t, k] > 0 && a[TT[t, k]] > 0, 1:3) for t in 1:nT])
    answer = indicator_counts(start, nT)
    level0, level1 = zeros(nT), answer
    order = 0
    while order < minimum(orders)
        order += 1
        level0, level1 = level1, answer
        answer = query_frontier(step(answer), level1, level0)
    end
    while order < maximum(orders)
        order += 1
        answer = query_frontier(step(answer), level1, level0)
    end
    return BitVector(answer .> 0)
end

function vt_query(mesh::TriangleMesh, start::Vector{Int}, orders::Vector{Int})
    nV, nT = nvertices(mesh), size(mesh.triangles, 1)
    W = vertex_adjacency(mesh)
    touching(v) = BitVector([any(k -> v[mesh.triangles[t, k]] > 0, 1:3) for t in 1:nT])
    vv = indicator_counts(start, nV)
    vv0, vv1 = zeros(nV), vv
    vt = touching(vv)
    vt0, vt1 = falses(nT), vt
    order = 0
    while order < minimum(orders)
        order += 1
        vv0, vv1 = vv1, vv
        vv = query_frontier(W * vv .> 0, vv1, vv0)
        vt0, vt1 = vt1, vt
        vt = query_frontier(touching(vv), vt1, vt0)
    end
    while order < maximum(orders)
        order += 1
        vv = query_frontier(W * vv .> 0, vv1, vv0)
        vt = query_frontier(touching(vv), vt1, vt0) .| vt
    end
    return BitVector(vt)
end

# R's sparseMatrix of ones at the given indices (repeated ones summed).
indicator_counts(indices, n) = (c = zeros(n); foreach(i -> c[i] += 1, indices); c)

# The triangle across each edge of each triangle (fmesher's `graph$tt`), 0 on
# the boundary.
function triangle_adjacency(mesh::TriangleMesh)
    T = mesh.triangles
    edges = ((1, 2), (2, 3), (3, 1))
    owner = Dict((T[t, a], T[t, b]) => t for t in axes(T, 1) for (a, b) in edges)
    return [get(owner, (T[t, b], T[t, a]), 0) for t in axes(T, 1), (a, b) in edges]
end

# The mesh's vertex adjacency along its edges (fmesher's `graph$vv`).
function vertex_adjacency(mesh::TriangleMesh)
    T = mesh.triangles
    n = nvertices(mesh)
    return sparse(vec(T[:, [1, 2, 3, 2, 3, 1]]), vec(T[:, [2, 3, 1, 1, 2, 3]]), 1.0, n, n)
end

"""
    mesh_assessment(mesh, spatial_range; alpha = 2, dims = nothing, method = :rinla, numerics = ExactNumerics())

How well a planar mesh represents a Matérn field of range `spatial_range`
and unit standard deviation, with smoothness `alpha`, on a lattice of `dims`
points over the mesh ([`MeshEvaluator`](@ref)): R-INLA's
`inla.mesh.assessment` (`method = :rinla`, the default, as R-INLA has not
deprecated it; `dims` 500 × 500) or fmesher's `fm_assess` (`method =
:fmesher`; `dims` of about 10⁵ points, 317 × 317). A `DataFrame` with the
points `x` and `y`, the standard deviation `sd` of the model's field there
(one away from the boundary, for a good mesh), `sd_dev`, one plus its
deviation from the lattice-weighted mean of the nodes' standard deviations
nearby (large where the mesh is coarse for the range), `edge_len`, the mean
length of the mesh's edges at the nearest vertices (interpolated), and with
`:fmesher` `sd_bound`, the nodes' standard deviations interpolated. Points
outside the mesh are `NaN`.

R-INLA's field is the SPDE model of [`spde2_pcmatern`](@ref) with its
precision inverted as R-INLA's `inla.qinv` does it ([`qinv`](@ref));
fmesher's is [`matern_precision`](@ref)'s, inverted by fmesher's `fm_qinv`
(Takahashi's recursions on CHOLMOD's factorisation), for which the package
takes its own selected inversion. Under [`INLACompat`](@ref) R-INLA's
numbers are bit for bit, and fmesher's to rounding (its inverse's);
`ExactNumerics` also locates the lattice points on the mesh's boundary,
which the reference arithmetic can miss, so its `sd_dev` differs near them.
"""
function mesh_assessment(mesh::TriangleMesh, spatial_range::Real; alpha::Real = 2, dims = nothing,
                         method::Symbol = :rinla, numerics::Numerics = ExactNumerics())
    method in (:rinla, :fmesher) || throw(ArgumentError("method must be :rinla or :fmesher, not :$method"))
    # fm_assess's default: about 10⁵ points, rep(ceiling(1e5^(1/d)), d).
    dims = something(dims, method === :rinla ? (500, 500) : ntuple(_ -> ceil(Int, 1e5^(1 / 2)), 2))
    return with_numerics(numerics) do
        compat = numerics isa INLACompat
        rlog(x) = compat ? libm_log(x) : log(x)
        root(x) = compat ? libm_pow(x, 0.5) : sqrt(x)
        product(A, x) = sparse_dense_product(A, x, numerics)
        if method === :rinla
            spde = spde2_pcmatern(mesh; prior_range = (1.0, 0.5), prior_sigma = (1.0, 0.5), alpha, numerics)
            Q = spde_precision(spde, [rlog(Float64(spatial_range)), rlog(1.0)]; numerics)
            S = qinv(Q; numerics)                               # both triangles, as R's
        else
            Q = matern_precision(mesh, Int(alpha); range = spatial_range, sigma = 1, numerics)
            S = qinv(Q)                                         # fm_qinv: CHOLMOD's in fmesher
        end
        e = MeshEvaluator(mesh; dims, numerics)
        A, ok = e.A, e.ok
        # the field's standard deviations: rowSums(A * (A %*% S))
        AS = compat ? fused_product(A, S) : A * S
        P = A .* AS
        v = zeros(size(A, 1))
        for j in axes(P, 2), p in nzrange(P, j)
            v[rowvals(P)[p]] += nonzeros(P)[p]
        end
        sd = [ok[i] ? root(v[i]) : NaN for i in eachindex(v)]
        # their deviation from the nodes' lattice-weighted means
        inside = A[ok, :]
        weights = product(sparse(transpose(inside)), sd[ok]) ./ vec(column_sums(inside))
        sd_dev = [ok[i] ? 1 + (sd[i] - w) : NaN for (i, w) in enumerate(product(A, weights))]
        edge_len = product(A, mean_edge_lengths(mesh, compat))
        edge_len[.!ok] .= NaN
        loc = e.lattice.loc
        out = DataFrame(x = loc[:, 1], y = loc[:, 2], sd = sd, sd_dev = sd_dev)
        # fm_assess's sd.bound: fm_evaluate of the nodes' standard deviations.
        method === :fmesher && (out.sd_bound = vec(evaluate_field(e, root.(diag(S)))))
        out.edge_len = edge_len
        out
    end
end

# R's colSums of a sparse matrix: each column's entries in order.
column_sums(A::SparseMatrixCSC) = [foldl(+, view(nonzeros(A), nzrange(A, j)); init = 0.0) for j in axes(A, 2)]

# Each vertex's mean edge length (inla.mesh.assessment's mesh.edgelengths):
# the lengths, sqrt(Δx² + Δy²) by R's ^0.5, summed in triplet order.
function mean_edge_lengths(mesh::TriangleMesh, compat::Bool)
    V, T = mesh.vertices, mesh.triangles
    rows, lengths = Int[], Float64[]
    for (a, b) in ((1, 2), (2, 3), (3, 1))
        len = map(axes(T, 1)) do t
            dx, dy = V[T[t, b], 1] - V[T[t, a], 1], V[T[t, b], 2] - V[T[t, a], 2]
            compat ? libm_pow(dx * dx + dy * dy, 0.5) : hypot(dx, dy)
        end
        append!(rows, T[:, a], T[:, b])
        append!(lengths, len, len)
    end
    n = maximum(rows)
    total = triplet_sum(rows, ones(Int, length(rows)), lengths, n, 1)
    number = triplet_sum(rows, ones(Int, length(rows)), ones(length(rows)), n, 1)
    return Vector(total[:, 1]) ./ Vector(number[:, 1])
end

"""
    diameter(points::AbstractMatrix)

The diameter of a point set, one point per row, as fmesher's `fm_diameter`
(R-INLA's `inla.diameter`) takes it: the length of the points' range in one
dimension, else twice the largest distance from the centre of their bounding
box to a point (an upper bound on the diameter of their convex hull), as for
a mesh's vertices. Points on a sphere take the method of [`SphereMesh`](@ref).
"""
function diameter(points::AbstractMatrix{<:Real})
    size(points, 1) <= 1 && return 0.0
    lo, hi = vec(minimum(points; dims = 1)), vec(maximum(points; dims = 1))
    size(points, 2) == 1 && return Float64(hi[1] - lo[1])
    centre = (lo .+ hi) ./ 2
    return 2 * maximum(sqrt(sum(k -> (centre[k] - p[k])^2, eachindex(centre))) for p in eachrow(points))
end
