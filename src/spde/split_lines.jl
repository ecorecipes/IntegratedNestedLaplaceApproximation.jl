# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Splitting line segments at the edges of a triangle mesh, as fmesher's
# fm_split_lines does: its C++ split_line_segments_on_triangles
# (src/fmesher_helpers.cc) and Mesh::trace_path_new and
# find_path_direction_new (src/mesh.cc), fmesher 0.8.0.9005 (MPL-2.0), on
# the dart algebra of the port of fmesher's mesh generator (FmesherRCDT).
# Docs: docs/src/guide/bru.md.

const FmMeshC = FmesherRCDT.Mesh
const FmDartC = FmesherRCDT.Dart

# fmesher's mesh of given vertices and triangles (Rcpp_import_mesh), with its
# predicates under INLACompat and exact ones otherwise.
function fmesher_mesh(V::AbstractMatrix, T::AbstractMatrix{<:Integer}, numerics::Numerics)
    M = FmMeshC(numerics isa INLACompat)
    FmesherRCDT.S_append!(M, [(V[i, 1], V[i, 2], size(V, 2) >= 3 ? Float64(V[i, 3]) : 0.0) for i in axes(V, 1)])
    FmesherRCDT.auto_type!(M, 1e-7)
    FmesherRCDT.TV_append!(M, [(T[t, 1] - 1, T[t, 2] - 1, T[t, 3] - 1) for t in axes(T, 1)])
    return M
end

fm_left(M::FmMeshC, s0, s1, s) = FmesherRCDT.in_left_halfspace(M, s0, s1, s)
fm_left(M::FmMeshC, d::FmDartC, s) = FmesherRCDT.in_left_halfspace(M, d, s)
fm_from(M::FmMeshC, d::FmDartC) = FmesherRCDT.vertex(M, FmesherRCDT.dv(M, d))
fm_to(M::FmMeshC, d::FmDartC) = FmesherRCDT.vertex(M, FmesherRCDT.dvo(M, d))

# Mesh::find_path_direction_new(s0, s1, d0): the edge of d0's triangle
# through which the path from s0 to s1 leaves it (from a vertex, the edge
# opposite it), or a null dart if s1 is inside.
function path_direction_new(M::FmMeshC, s0, s1, d0::FmDartC)
    ε = FmesherRCDT.MESH_EPSILON
    d0.null && return FmesherRCDT.NULLDART
    d = FmDartC(d0.t, 1, 0)
    onleft = zeros(Bool, 3)
    for i in 1:3
        if FmesherRCDT.edge_length(M, fm_from(M, d), s0) < ε
            d = FmesherRCDT.find_path_direction(M, d, s1, -1)
            d.null && return d
            return fm_left(M, fm_from(M, d), fm_to(M, d), s1) < -ε ? d : FmesherRCDT.NULLDART
        end
        onleft[i] = fm_left(M, s0, s1, fm_from(M, d)) >= -ε
        d = FmesherRCDT.orbit2(d)
    end
    for i0 in 1:3
        if fm_left(M, fm_from(M, d), fm_to(M, d), s1) < -ε
            onleft[mod1(i0 + 1, 3)] || return FmesherRCDT.orbit2(d)
            onleft[i0] && return FmesherRCDT.orbit2rev(d)
            return d
        end
        d = FmesherRCDT.orbit2(d)
    end
    return FmesherRCDT.NULLDART
end

# Mesh::trace_path_new(s0, s1, d0, trace): the edges the path from s0 to s1
# crosses (pushed onto `trace`), and the dart of the triangle where it ends
# (null if it leaves the mesh, whose boundary edge then ends the trace).
function trace_path_new!(trace::Vector{FmDartC}, M::FmMeshC, s0, s1, d0::FmDartC)
    ε = FmesherRCDT.MESH_EPSILON
    d0.null && return FmesherRCDT.NULLDART
    dstart = FmDartC(d0.t, 1, d0.vi)
    d = path_direction_new(M, s0, s1, dstart)
    d.null && return dstart
    all(>=(-ε), FmesherRCDT.barycentric(M, d, s1)) && return dstart
    steps = 0
    while !FmesherRCDT.on_boundary(M, d)
        # A walk longer than the darts repeats one, and cycles for ever.
        (steps += 1) > 6 * FmesherRCDT.nT(M) &&
            throw(FmesherRCDT.RefinementError("splitting a line on the mesh's edges, the walk through the mesh " *
                                              "cycles (the mesh is inconsistent), and fmesher would walk for ever"))
        push!(trace, d)
        d = FmesherRCDT.orbit2rev(FmesherRCDT.orbit1(M, d))
        found = fm_left(M, d, s1) >= -ε
        other = fm_left(M, s0, s1, fm_from(M, d)) > 0.0
        d = FmesherRCDT.orbit2rev(d)
        (found && fm_left(M, d, s1) >= -ε) && return d
        other || (d = FmesherRCDT.orbit2(d))
    end
    push!(trace, d)
    return FmesherRCDT.NULLDART
end

# split_line_segments_on_triangles: for each of the `segments` (rows of
# `idx`, pairs of rows of P), from the triangle `start[a]` (0-based) of its
# start a, its start, the points where it crosses the mesh's edges and its
# end unless the path leaves the mesh; the pieces as pairs of those points,
# and each piece's segment and triangle (1-based).
function split_line_segments(M::FmMeshC, P::AbstractMatrix, idx::AbstractMatrix{<:Integer}, start, segments)
    ε = FmesherRCDT.MESH_EPSILON
    loc, pairs, origin, triangle = NTuple{3, Float64}[], NTuple{2, Int}[], Int[], Int[]
    trace = FmDartC[]
    for k in segments
        a, b = idx[k, 1], idx[k, 2]
        s0, s1 = (P[a, 1], P[a, 2], P[a, 3]), (P[b, 1], P[b, 2], P[b, 3])
        empty!(trace)
        last = trace_path_new!(trace, M, s0, s1, FmDartC(start[a]))
        push!(loc, s0)
        s_next = s0
        for d in trace
            s_curr = s_next
            b1, b2 = FmesherRCDT.barycentric(M, d, s_curr), FmesherRCDT.barycentric(M, d, s1)
            if (abs(fm_left(M, d, s_curr)) < ε && abs(fm_left(M, d, s1)) < ε) || (abs(b1[3]) < ε && abs(b2[3]) < ε)
                # Along the edge: its end, or s1 if that comes first.
                s_next = b2[1] <= ε ? fm_to(M, d) : b2[2] <= ε ? fm_from(M, d) : s1
            else
                s_next = first(FmesherRCDT.edge_intersection(M, s_curr, s1, fm_from(M, d), fm_to(M, d)))
            end
            push!(loc, s_next)
            push!(pairs, (length(loc) - 1, length(loc)))
            push!(origin, k)
            push!(triangle, d.t + 1)
        end
        if !last.null
            push!(loc, s1)
            push!(pairs, (length(loc) - 1, length(loc)))
            push!(origin, k)
            push!(triangle, last.t + 1)
        end
    end
    return [p[c] for p in loc, c in 1:3], pairs, origin, triangle
end

"""
    split_at_edges(mesh, segments; numerics = ExactNumerics())

Each segment `(s0, s1)` split where it crosses the edges of `mesh` (fmesher's
`fm_split_lines`): the pieces `(start, finish, origin, triangle)`, with
`origin` the index of the segment. Segments with an end outside the mesh are
dropped, as are pieces of zero length. A piece along an edge ends at the
edge's end or at `s1`, and a path that leaves the mesh is cut there. Under
[`INLACompat`](@ref) the pieces are fmesher's bit for bit (its point
location and predicates); otherwise the predicates are exact.
"""
function split_at_edges(mesh::TriangleMesh, segments::AbstractVector; numerics::Numerics = ExactNumerics())
    P = zeros(2 * length(segments), 3)
    for (k, (s0, s1)) in enumerate(segments)
        P[2k - 1, 1], P[2k - 1, 2] = s0[1], s0[2]
        P[2k, 1], P[2k, 2] = s1[1], s1[2]
    end
    idx = [2k - 2 + c for k in eachindex(segments), c in 1:2]
    triangle = point_triangles(mesh, P[:, 1:2], numerics)
    inside = [k for k in axes(idx, 1) if triangle[idx[k, 1]] != 0 && triangle[idx[k, 2]] != 0]
    M = fmesher_mesh(mesh.vertices, mesh.triangles, numerics)
    L, pairs, origin, in_triangle = split_line_segments(M, P, idx, triangle .- 1, inside)
    pieces = [(start = (L[i, 1], L[i, 2]), finish = (L[j, 1], L[j, 2]), origin = origin[p], triangle = in_triangle[p])
              for (p, (i, j)) in enumerate(pairs)]
    return filter(p -> (p.finish[1] - p.start[1])^2 + (p.finish[2] - p.start[2])^2 > 0, pieces)
end

"""
    split_at_edges(mesh::SphereMesh, segments; numerics = ExactNumerics())

The segments `(s0, s1)` (points in the mesh's coordinates, `(x, y, z)`)
split where their geodesics cross the edges of a sphere mesh, as for planar
meshes: the pieces `(start, finish, origin, triangle)`. The points where the
paths cross edges are on the unit sphere (fmesher's); a segment's ends are
as given. Under [`INLACompat`](@ref) the pieces are fmesher's bit for bit.
"""
function split_at_edges(mesh::SphereMesh, segments::AbstractVector; numerics::Numerics = ExactNumerics())
    P = zeros(2 * length(segments), 3)
    for (k, (s0, s1)) in enumerate(segments), c in 1:3
        P[2k - 1, c], P[2k, c] = s0[c], s1[c]
    end
    idx = [2k - 2 + c for k in eachindex(segments), c in 1:2]
    triangle = sphere_start_triangles(mesh, P, numerics)
    inside = [k for k in axes(idx, 1) if triangle[idx[k, 1]] != 0 && triangle[idx[k, 2]] != 0]
    M = fmesher_mesh(mesh.vertices, mesh.triangles, numerics)
    L, pairs, origin, in_triangle = split_line_segments(M, P, idx, triangle .- 1, inside)
    point(i) = (L[i, 1], L[i, 2], L[i, 3])
    pieces = [(start = point(i), finish = point(j), origin = origin[p], triangle = in_triangle[p])
              for (p, (i, j)) in enumerate(pairs)]
    # R's rowSums((ep - sp)^2) > 0.
    return filter(p -> (p.finish[1] - p.start[1])^2 + (p.finish[2] - p.start[2])^2 + (p.finish[3] - p.start[3])^2 > 0,
                  pieces)
end

# The triangles of fmesher's map_points_to_mesh on a sphere mesh (0 where a
# point is in none): its locator on the mesh and the points as given under
# INLACompat; otherwise on the unit sphere, exactly.
function sphere_start_triangles(mesh::SphereMesh, P::AbstractMatrix, numerics::Numerics)
    if numerics isa INLACompat
        locator = FmesherLocator(mesh)
        return [fm_locate(locator, vertex3(P, i)) for i in axes(P, 1)]
    end
    locator = SphereLocator(mesh, mesh.vertices ./ mesh.radius)
    return map(axes(P, 1)) do i
        s = vertex3(P, i)
        found = locate(locator, s ./ norm3(s))
        found === nothing ? 0 : first(found)
    end
end
