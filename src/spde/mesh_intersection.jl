# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# The intersection of a mesh and a polygon: fmesher's fm_mesh_intersection
# and join_segm (R/mesh.R), and fm_split_lines (R/split_lines.R) for
# segments, fmesher 0.8.0.9005 (MPL-2.0), over the ports of its line
# splitting (src/spde/split_lines.jl) and mesh generator (fm_rcdt_2d_inla,
# src/spde/mesh_generation.jl), on planar and sphere meshes.
# Docs: docs/src/guide/inlabru_coverage.md.

# Segments in a mesh's CRS, if both have one (fmesher's fm_transform with
# passthrough, which transforms them even into the same CRS).
into_mesh_crs(s::Segments, mesh, numerics::Numerics) =
    mesh.crs === nothing || s.crs === nothing || (s.crs == mesh.crs && !(numerics isa INLACompat)) ? s :
    transform_crs(s, mesh.crs; passthrough = true, numerics)

# A point's coordinates (of three), with -0.0 as 0.0: points coincide when
# these are equal. R tests whether the sum of the squared differences is
# zero, which also joins distinct points within about 1e-162 of each other
# (possible only within about 1e-146 of the origin).
point_key(L::AbstractMatrix, i) = (L[i, 1] + 0.0, L[i, 2] + 0.0, L[i, 3] + 0.0)

"""
    split_lines(mesh, segments; numerics = ExactNumerics())

[`Segments`](@ref) split where they cross the edges of a planar or sphere
mesh (fmesher's `fm_split_lines`), as fmesher lists the pieces: for each
segment with both ends in the mesh, its start, the points where it crosses
edges, and its end (unless it leaves the mesh), with the pieces of zero
length left out. On a sphere the segments are geodesics, and the points
where they cross edges are on the mesh's sphere (official fmesher puts them
on the unit sphere: fmesher fork fix 034). Returns the split segments, in
the segments' groups and the mesh's CRS, and the segment each piece comes
from (`origin`). Under [`INLACompat`](@ref) the pieces are those of fmesher
with the fork's fixes bit for bit; otherwise the geometric predicates are
exact.
"""
function split_lines(mesh::Union{TriangleMesh, SphereMesh}, segm::Segments; numerics::Numerics = ExactNumerics())
    segm = into_mesh_crs(segm, mesh, numerics)
    P = unify_coords(segm.loc)
    triangle = start_triangles(mesh, P, numerics)
    inside = [k for k in axes(segm.idx, 1) if triangle[segm.idx[k, 1]] != 0 && triangle[segm.idx[k, 2]] != 0]
    M = fmesher_mesh(mesh.vertices, mesh.triangles, numerics)
    L, pairs, origin, _ = split_line_segments(M, P, segm.idx, triangle .- 1, inside)
    keep = [point_key(L, i) != point_key(L, j) for (i, j) in pairs]
    group = segm.group === nothing ? nothing : segm.group[origin[keep]]
    split = Segments(L; idx = [p[c] for p in pairs[keep], c in 1:2], group, boundary = segm.boundary, crs = mesh.crs)
    return split, origin[keep]
end

"""
    join_points(segments...)

Segments joined into one set of interior segments with each point once
(fmesher's internal `join_segm`): a point equal to an earlier one is
replaced by it, and segments from a point to itself are dropped.
"""
function join_points(parts::Segments...)
    loc = reduce(vcat, [unify_coords(s.loc) for s in parts])
    offsets = cumsum([0; [size(s.loc, 1) for s in parts]])
    idx = reduce(vcat, [s.idx .+ offsets[k] for (k, s) in enumerate(parts)])
    first_seen = Dict{NTuple{3, Float64}, Int}()
    unique_rows = Int[]
    new_index = zeros(Int, size(loc, 1))
    for k in axes(loc, 1)
        any(isnan, view(loc, k, :)) && continue
        new_index[k] = get!(first_seen, point_key(loc, k)) do
            push!(unique_rows, k)
            length(unique_rows)
        end
    end
    pairs = new_index[idx]
    keep = [pairs[s, 1] != 0 && pairs[s, 2] != 0 && pairs[s, 1] != pairs[s, 2] for s in axes(pairs, 1)]
    return Segments(loc[unique_rows, :]; idx = pairs[keep, :], boundary = false)
end

# The triangles of the segments' points, where fmesher's line splitting
# starts.
start_triangles(mesh::TriangleMesh, P::AbstractMatrix, numerics::Numerics) = point_triangles(mesh, P[:, 1:2], numerics)
start_triangles(mesh::SphereMesh, P::AbstractMatrix, numerics::Numerics) = sphere_start_triangles(mesh, P, numerics)

"""
    mesh_intersection(mesh, polygon; numerics = ExactNumerics())

The mesh of the part of a planar or sphere mesh within a polygon (fmesher's
`fm_mesh_intersection`), or `nothing` if they do not overlap: its triangles
are those of a constrained triangulation of the mesh's edges and the
polygon's boundary, split where they cross, that lie in both. `polygon` is
a [`Polygon`](@ref) or boundary [`Segments`](@ref), transformed into the
mesh's CRS if both have one. On a [`SphereMesh`](@ref) the polygon's edges
are geodesics; segments without a CRS are in the mesh's coordinates (three
columns), and a `Polygon` without one (or two-column segments) is in
longitude and latitude on the mesh's sphere, as for
[`integration_points`](@ref). The result has fmesher's boundary segments,
and keeps the mesh's CRS (official fmesher drops it: fmesher fork fix 031).
The mesh is that of fmesher with the fork's fixes (its branch `reference`),
bit for bit under [`INLACompat`](@ref): it intersects at any scale of the
coordinates, with a tolerance for points on segments relative to them
(fix 038; official fmesher's is absolute, and with coordinates in the
thousands, such as metres in a projected CRS, it never finishes), and on
spheres of any radius, such as the CRS `:globe`'s in km (fixes 032 to 035;
official fmesher puts the points where the polygon crosses the mesh's edges
on the unit sphere, and fails).
"""
function mesh_intersection(mesh::Union{TriangleMesh, SphereMesh}, polygon::Union{Polygon, Segments};
                           numerics::Numerics = ExactNumerics())
    poly = boundary_on(mesh, polygon isa Segments ? polygon : Segments(polygon), numerics)
    return intersection_mesh(mesh, poly, numerics)
end

# fm_mesh_intersection's steps, with the polygon's boundary in the mesh's
# coordinates.
function intersection_mesh(mesh::Union{TriangleMesh, SphereMesh}, poly::Segments, numerics::Numerics)
    # Each triangle's edges in turn, as fmesher lists them.
    T = mesh.triangles
    edges = hcat(vec(permutedims(T)), vec(permutedims(T[:, [2, 3, 1]])))
    all_edges = Segments(vertices3(mesh); idx = edges, boundary = false)
    # The mesh's edges as constraints, with the polygon's points.
    cover = fm_rcdt_2d_inla(vcat(vertices3(mesh), unify_coords(poly.loc)); interior = all_edges, numerics)
    split, _ = split_lines(mesh_from(cover), poly; numerics)
    joint = fm_rcdt_2d_inla(zeros(0, 3); interior = join_points(split, all_edges), numerics)
    # The polygon, triangulated over the joint mesh's points, in case it is
    # a hole.
    inside = fm_rcdt_2d_inla(joint.loc; boundary = split, numerics)
    size(inside.tv, 1) == 0 && return nothing
    joint_mesh = mesh_from(joint)
    C = centroids(joint_mesh; numerics)
    ok = is_within(C, mesh; numerics) .& is_within(C, mesh_from(inside); numerics)
    any(ok) || return nothing
    return as_mesh_of(mesh, subset_triangulation(joint_mesh, findall(ok), mesh.crs, numerics))
end

# The polygon's boundary in the mesh's coordinates: transformed into its CRS
# if both have one (fmesher's fm_transform with passthrough). On a sphere,
# segments with a CRS need a mesh with one, and segments without one are in
# the mesh's coordinates, or in longitude and latitude if they have two
# columns.
boundary_on(mesh::TriangleMesh, s::Segments, numerics::Numerics) = into_mesh_crs(s, mesh, numerics)
function boundary_on(mesh::SphereMesh, s::Segments, numerics::Numerics)
    if s.crs !== nothing
        mesh.crs === nothing && throw(ArgumentError("a polygon with a CRS needs a sphere mesh with a CRS"))
        is_geocentric(mesh.crs) || throw(ArgumentError("the CRS of a sphere mesh must be geocentric"))
        return into_mesh_crs(s, mesh, numerics)
    end
    size(s.loc, 2) == 3 && return s
    check_longlat(s.loc, "polygon")
    loc = [lonlat_point(s.loc[i, 1], s.loc[i, 2])[c] * mesh.radius for i in axes(s.loc, 1), c in 1:3]
    return Segments(loc, s.idx, s.group, s.boundary, nothing)
end
