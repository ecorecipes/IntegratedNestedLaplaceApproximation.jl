# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Segments from and to polygons and lines (fmesher's fm_as_segm and fm_as_sfc
# for sf geometries, R/sf_mesh.R, fmesher 0.8.0.9005, MPL-2.0), with the
# package's Polygon and Polyline. Docs: docs/src/guide/inlabru_coverage.md.

# Twice the signed area enclosed by a closed ring of points.
ring_area2(R::AbstractMatrix) = sum(R[i, 1] * R[mod1(i + 1, end), 2] - R[mod1(i + 1, end), 1] * R[i, 2] for i in axes(R, 1); init = 0.0)

# A polygon's ring as an open ring, oriented counter-clockwise or not; a
# ring is turned as sf turns a closed ring, from its first point.
function oriented_ring(ring::AbstractMatrix, ccw::Bool)
    R = size(ring, 1) > 1 && ring[1, :] == ring[end, :] ? ring[1:(end - 1), :] : ring
    return (ring_area2(R) >= 0) == ccw ? R : R[vcat(1, size(R, 1):-1:2), :]
end

"""
    Segments(polygon::Polygon; group = 1)
    Segments(polygons::AbstractVector{Polygon})
    Segments(line::Polyline; group = 1)

The boundary segments of polygons (fmesher's `fm_as_segm` for polygons):
each ring closed, outer rings counter-clockwise and holes clockwise, the
segments of polygon `k` of a vector in group `k`. A ring is a hole if an odd
number of the polygon's other rings enclose it, as the even-odd rule reads
them: the rings after the first, inside it, or a multipolygon's polygons'
own holes. A [`Polyline`](@ref) gives interior segments along its parts.
The segments keep the polygons' or the line's CRS.
"""
function Segments(p::Polygon; group::Integer = 1)
    depth = ring_depths(p.rings)
    rings = [Segments(oriented_ring(r, iseven(depth[k])); group, boundary = true, crs = p.crs)
             for (k, r) in enumerate(p.rings)]
    return join_segments(rings)
end

# How many of a polygon's other rings enclose each of its rings (by a vertex
# of it on none of their edges): even for outer rings and odd for holes.
function ring_depths(rings::AbstractVector{<:AbstractMatrix})
    R = [Matrix{Float64}(r) for r in rings]
    return [count(j -> j != k && encloses(R[j], R[k]), eachindex(R)) for k in eachindex(R)]
end

function encloses(outer::Matrix{Float64}, ring::Matrix{Float64})
    for i in axes(ring, 1)
        location = ring_location(outer, (ring[i, 1], ring[i, 2]))
        location === :boundary || return location === :inside
    end
    return false
end

# A polygon's parts: each outer ring with the holes one level deeper that it
# encloses.
function polygon_parts(p::Polygon)
    depth = ring_depths(p.rings)
    R = [Matrix{Float64}(r) for r in p.rings]
    return [(p.rings[k], [p.rings[h] for h in eachindex(R) if depth[h] == depth[k] + 1 && encloses(R[k], R[h])])
            for k in eachindex(R) if iseven(depth[k])]
end

Segments(polygons::AbstractVector{Polygon}) =
    join_segments(Segments[Segments(p; group = k) for (k, p) in enumerate(polygons)])

Segments(line::Polyline; group::Integer = 1) =
    join_segments(Segments[Segments(part; group, boundary = false, crs = line.crs) for part in line.parts])

"""
    polygons(s::Segments)

The polygons that boundary segments enclose (fmesher's `fm_as_sfc`): each
closed ring of segments counter-clockwise is an outer ring, and each
clockwise ring a hole of the outer ring that contains it. The polygons keep
the segments' CRS.
"""
function polygons(s::Segments)
    rings = segment_rings(s)
    areas = [ring_area2(r) for r in rings]
    outer = [r for (r, a) in zip(rings, areas) if a > 0]
    holes = [r for (r, a) in zip(rings, areas) if a < 0]
    found = [Matrix{Float64}[] for _ in outer]
    for h in holes
        k = findfirst(r -> all(i -> ring_location(r, (h[i, 1], h[i, 2])) !== :outside, axes(h, 1)), outer)
        k === nothing || push!(found[k], h)
    end
    return [Polygon(r, hs...; crs = s.crs) for (r, hs) in zip(outer, found)]
end

# The chains of segments, each followed from its first unused segment to the
# segment that starts where it ends, as rings of points (2-D).
function segment_rings(s::Segments)
    next = Dict{Int, Vector{Int}}()
    for k in 1:nsegments(s)
        push!(get!(next, s.idx[k, 1], Int[]), k)
    end
    used = falses(nsegments(s))
    rings = Matrix{Float64}[]
    for k in 1:nsegments(s)
        used[k] && continue
        chain = [s.idx[k, 1]]
        while true
            used[k] = true
            v = s.idx[k, 2]
            v == chain[1] && break
            push!(chain, v)
            candidates = filter(j -> !used[j], get(next, v, Int[]))
            isempty(candidates) && break
            k = first(candidates)
        end
        push!(rings, s.loc[chain, 1:2])
    end
    return rings
end
