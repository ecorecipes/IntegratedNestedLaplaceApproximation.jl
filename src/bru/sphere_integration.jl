# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Integration points on sphere meshes: fmesher's fm_int on an fm_mesh_2d on
# the manifold "S2" (R/integration.R: fm_int_mesh_2d_core,
# fm_int_mesh_2d_polygon, fm_int_mesh_2d_lines and fm_vertex_projection),
# fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes; and which points a
# polygon sampler contains, as fmesher decides with sf's st_contains: in the
# plane, or with s2 for longitude and latitude.
# Docs: docs/src/guide/bru.md, docs/src/guide/inlabru_coverage.md.

integration_points(mesh::SphereMesh; kwargs...) = integration_points((:x, :y, :z) => mesh; kwargs...)

domain_names(::SphereMesh) = [:x, :y, :z]

function domain_points(mesh::SphereMesh, names, samplers, method, nsub, numerics)
    samplers === nothing && return polygon_points(mesh, nothing, names, method, something(nsub, 9), numerics)
    return feature_points(mesh, names, samplers, method, nsub, numerics)
end

# fm_int_mesh_2d_core on the sphere: the parts' centroids in each flat
# triangle (of the vertices as given) projected radially onto the sphere,
# and the geodesic areas of the triangles. fmesher scales the mesh to the
# unit sphere by R's sum(loc[1, ]^2)^0.5 for fm_fem's areas (whose radius is
# then the first vertex's length) and scales back.
function proto_points(mesh::SphereMesh, nsub::Integer, numerics::Numerics)
    grid = subdivision_grid(nsub)
    V, T = mesh.vertices, mesh.triangles
    radius = r_square_root(numerics, (V[1, 1] * V[1, 1] + V[1, 2] * V[1, 2]) + V[1, 3] * V[1, 3])
    U = V ./ radius
    R = norm3(vertex3(U, 1))
    n = length(grid)
    m = n * size(T, 1)
    triangle, bary = Vector{Int}(undef, m), Vector{NTuple{3, Float64}}(undef, m)
    loc, weight = Matrix{Float64}(undef, m, 3), Vector{Float64}(undef, m)
    k = 0
    for t in axes(T, 1)
        v = (T[t, 1], T[t, 2], T[t, 3])
        area = sphere_triangle_area(vertex3(U, v[1]), vertex3(U, v[2]), vertex3(U, v[3]), R, numerics)
        w = area * (radius * radius) / n
        for g in grid
            k += 1
            triangle[k], bary[k], weight[k] = t, g, w
            p = (barycentric_point(g, V, v, 1), barycentric_point(g, V, v, 2), barycentric_point(g, V, v, 3))
            # R's loc / rowSums(loc^2)^0.5 * radius.
            s = r_square_root(numerics, (p[1] * p[1] + p[2] * p[2]) + p[3] * p[3])
            for c in 1:3
                loc[k, c] = p[c] / s * radius
            end
        end
    end
    return (; triangle, bary, loc, weight)
end

"""
    line_points(mesh::SphereMesh, lines, names, method, numerics)

fmesher's `fm_int_mesh_2d_lines` on a sphere mesh. A line without a CRS is
in the mesh's coordinates (`n × 3`), or with two columns in longitude and
latitude on the mesh's sphere (as polygons are); a line with a CRS is
transformed into the mesh's, which must then be geocentric. The line's
segments are split where they cross the mesh's edges
([`split_at_edges`](@ref)), and each piece gives a point in the middle of
its arc on the mesh's sphere, weighted by the arc's length; `:stable` then
moves the weights to the mesh's vertices. [`INLACompat`](@ref) computes them
as fmesher does with its fork's fixes 008 and 037 (official fmesher's
weights are half the arcs' lengths for lines without a CRS, and kilometres
on the WGS 84 ellipsoid for lines with one, whatever the mesh's units).
"""
function line_points(mesh::SphereMesh, lines::AbstractVector, names, method, numerics::Numerics)
    radius = r_mean(r_row_norms(mesh.vertices, numerics))
    loc, weight, block = zeros(0, 3), Float64[], Int[]
    for (k, line) in enumerate(lines)
        segments = sphere_line_segments(mesh, line, numerics)
        pieces = split_at_edges(mesh, segments; numerics)
        isempty(pieces) && continue
        S = [p.start[c] for p in pieces, c in 1:3]
        E = [p.finish[c] for p in pieces, c in 1:3]
        if !(numerics isa INLACompat)
            P, Q = S ./ norm.(eachrow(S)), E ./ norm.(eachrow(E))
            M = P .+ Q
            M = M ./ norm.(eachrow(M)) .* radius
            w = [2 * radius * atan(norm(Q[i, :] .- P[i, :]), norm(Q[i, :] .+ P[i, :])) for i in axes(P, 1)]
        elseif line.crs === nothing
            M, w = fmesher_arc_points(S, E, radius, numerics)
        else
            M, w = fmesher_crs_arc_points(S, E, mesh.crs, radius, numerics)
        end
        loc = vcat(loc, M)
        append!(weight, w)
        append!(block, fill(k, length(w)))
    end
    method === :direct && return points_frame(names, Tuple(loc[:, c] for c in 1:3), weight, block)
    # fm_vertex_projection: fm_bary of the points, onto the mesh's sphere
    # when it has no CRS (fm_onto_mesh).
    rows = sphere_rows(mesh, loc, numerics; onto = mesh.crs === nothing)
    return row_projection(mesh.vertices, rows, weight, block, names)
end

# A line's segments (pairs of points) in the mesh's coordinates: transformed
# from the line's CRS by fmesher's fm_transform, and again from the mesh's CRS
# into it, as fm_split_lines transforms them (only under INLACompat, as the
# transformation is the identity).
function sphere_line_segments(mesh::SphereMesh, line::Polyline, numerics::Numerics)
    parts = map(line.parts) do part
        if line.crs === nothing
            size(part, 2) == 3 && return part
            size(part, 2) == 2 ||
                throw(DimensionMismatch("a line sampler on a sphere mesh needs 3 coordinates, or 2 with its CRS"))
            check_longlat(part, "line")
            return [lonlat_point(part[i, 1], part[i, 2])[c] * mesh.radius for i in axes(part, 1), c in 1:3]
        end
        mesh.crs === nothing && throw(ArgumentError("a line sampler with a CRS needs a domain with a CRS"))
        is_geocentric(mesh.crs) || throw(ArgumentError("the CRS of a sphere mesh must be geocentric"))
        # fm_unify_coords: a third coordinate of zero.
        P = size(part, 2) == 3 ? part : hcat(part, zeros(size(part, 1)))
        return transform_crs(P, mesh.crs; from = line.crs, numerics)
    end
    if numerics isa INLACompat && mesh.crs !== nothing
        parts = [transform_crs(P, mesh.crs; from = mesh.crs, numerics) for P in parts]
    end
    return [(vertex3(P, i), vertex3(P, i + 1)) for P in parts for i in 1:(size(P, 1) - 1)]
end

# fmesher's points and weights for lines without a CRS, in R's arithmetic:
# the pieces' ends on the unit sphere, the chord's midpoint projected onto
# the mesh's sphere, and twice the arcsine of half the chord times the
# radius, the arc's length.
function fmesher_arc_points(S, E, radius, numerics::INLACompat)
    P, Q = S ./ r_row_norms(S, numerics), E ./ r_row_norms(E, numerics)
    M = (P .+ Q) ./ 2
    chord = r_row_norms(Q .- P, numerics)
    w = [2 * libm_asin(min(1.0, max(-1.0, c / 2))) * radius for c in chord]
    return M .* (radius ./ r_row_norms(M, numerics)), w
end

# fmesher's points and weights for lines with a CRS: the chord's midpoint
# on the unit sphere transformed from the "sphere" CRS into the mesh's, and
# the arcs' lengths on the mesh's sphere, from the chords between the
# pieces' ends on the unit sphere.
function fmesher_crs_arc_points(S, E, crs, radius, numerics::INLACompat)
    M = S .+ E
    M = M ./ r_row_norms(M, numerics)
    points = transform_crs(M, crs; from = CRS(:sphere; numerics), numerics)
    P, Q = S ./ r_row_norms(S, numerics), E ./ r_row_norms(E, numerics)
    chord = r_row_norms(Q .- P, numerics)
    return points, [2 * libm_asin(min(1.0, c / 2)) * radius for c in chord]
end

# fm_vertex_projection from each point's row of (vertex, weight) pairs
# (sphere_rows): the weights split onto the vertices and summed by block and
# vertex in fmesher's order (all first vertices, then all second, ...).
function row_projection(V::AbstractMatrix, rows, weight, block, names)
    total = Dict{Tuple{Int, Int}, Float64}()
    for slot in 1:maximum(length, rows; init = 0), i in eachindex(rows)
        slot <= length(rows[i]) || continue
        v, b = rows[i][slot]
        key = (block[i], v)
        total[key] = get(total, key, 0.0) + weight[i] * b
    end
    keys = sort(collect(Base.keys(total)))
    node = last.(keys)
    return points_frame(names, Tuple(V[node, c] for c in axes(V, 2)), [total[k] for k in keys], first.(keys))
end

"""
    polygon_members(polygon, P, rows, crs, numerics, cache = [])

The `rows` of `P` (points of a domain whose coordinate reference system is
`crs`, a row each) that the polygon sampler `polygon` contains, as fmesher
decides with sf's `st_contains`: the points are transformed into the
polygon's CRS if it has another ([`transform_crs`](@ref)), and contained by the
even-odd rule in the plane, or by s2's rules if the CRS is geographic
([`SphericalPolygon`](@ref)). A polygon without a CRS is in the domain's
coordinates: in the plane, or in longitude and latitude on a sphere (`P`
with three columns; other coordinates are an error). `cache` keeps the
points transformed into each CRS.
"""
function polygon_members(polygon::Polygon, P::AbstractMatrix{Float64}, rows::AbstractVector{Int}, space_crs,
                         numerics::Numerics, cache = Pair{CRS, Matrix{Float64}}[])
    target = polygon.crs
    if target === nothing
        size(P, 2) == 2 && return filter(i -> (P[i, 1], P[i, 2]) in polygon, rows)
        check_longlat(polygon)
        shape = SphericalPolygon(polygon)
        return filter(i -> (p = (P[i, 1], P[i, 2], P[i, 3]); p ./ norm3(p)) in shape, rows)
    end
    space_crs === nothing && throw(ArgumentError("a polygon sampler with a CRS needs a domain with a CRS"))
    is_geocentric(target) &&
        throw(ArgumentError("a polygon sampler's CRS must be geographic or projected, not geocentric"))
    Q = transformed_points(P, rows, space_crs, target, numerics, cache)
    if is_longlat(target)
        shape = SphericalPolygon(polygon)
        return rows[[!isnan(Q[k, 1]) && lonlat_point(Q[k, 1], Q[k, 2]) in shape for k in axes(Q, 1)]]
    end
    return rows[[(Q[k, 1], Q[k, 2]) in polygon for k in axes(Q, 1)]]
end

# A polygon or line without a CRS on a sphere is in longitude and latitude:
# other coordinates (projected ones) would be misread.
check_longlat(polygon::Polygon) = foreach(ring -> check_longlat(ring, "polygon"), polygon.rings)
function check_longlat(points::AbstractMatrix, what::AbstractString)
    for i in axes(points, 1)
        -180 <= points[i, 1] <= 360 && -90 <= points[i, 2] <= 90 ||
            throw(ArgumentError("a $what without a CRS on a sphere mesh is in longitude and latitude (degrees), " *
                                "but its point ($(points[i, 1]), $(points[i, 2])) is not: give the $what its CRS"))
    end
end

# The rows of P transformed from `from` into `to`, once for each CRS.
function transformed_points(P, rows, from, to, numerics, cache)
    to == from && return P[rows, :]
    k = findfirst(c -> first(c) == to, cache)
    k === nothing || return last(cache[k])
    Q = transform_crs(P[rows, :], to; from, passthrough = true, numerics)
    push!(cache, to => Q)
    return Q
end

# Whether a CRS is in longitude and latitude (sf's st_is_longlat): a
# geographic CRS, or a geodetic one with an ellipsoidal coordinate system.
function is_longlat(c::CRS)
    tree = wkt_tree(c.wkt)
    tree.label == "BOUNDCRS" && (tree = wkt_item(wkt_item(tree, "SOURCECRS"), ("GEOGCRS", "GEODCRS", "PROJCRS")))
    tree === nothing && return false
    tree.label in ("GEOGCRS", "GEOGCS") && return true
    return tree.label == "GEODCRS" && first_param(wkt_item(tree, "CS")) == "ellipsoidal"
end

# A point on the unit sphere from its longitude and latitude in degrees, as
# s2 makes one (S2LatLng's ToPoint, the longitude wrapped into [-180, 180]
# by remainder(λ, 360) as s2geography's plate carrée projection does).
function lonlat_point(lon::Real, lat::Real)
    θ = (π / 180) * rem(Float64(lon), 360, RoundNearest)
    φ = (π / 180) * Float64(lat)
    c = cos(φ)
    return (cos(θ) * c, sin(θ) * c, sin(φ))
end

# The signed area (solid angle) of the geodesic triangle with corners the
# unit vectors a, b and c: positive if they are counter-clockwise seen from
# outside (van Oosterom and Strackee's formula).
solid_angle(a, b, c) = 2 * atan(volume3(a, b, c), 1 + dot3(a, b) + dot3(b, c) + dot3(c, a))

"""
    SphericalLoop(ring)

A ring of longitudes and latitudes (degrees, an `n × 2` matrix) as a loop
on the unit sphere, as s2 reads one for sf (`oriented = FALSE`): its
vertices are s2's points (see `lonlat_point`), joined by geodesics, and the
loop bounds the smaller of the two regions it separates (`area`, at most
`2π`), counter-clockwise seen from outside. A cap (centre and cosine of its
radius) around the vertices bounds that region when its radius is below
`π/2`.
"""
struct SphericalLoop
    vertices::Vector{NTuple{3, Float64}}
    area::Float64
    centre::NTuple{3, Float64}
    cosradius::Float64
end

function SphericalLoop(ring::AbstractMatrix{<:Real})
    v = NTuple{3, Float64}[]
    for i in axes(ring, 1)
        p = lonlat_point(ring[i, 1], ring[i, 2])
        (isempty(v) || p != v[end]) && push!(v, p)
    end
    length(v) > 1 && v[end] == v[1] && pop!(v)
    length(v) >= 3 || throw(ArgumentError("a polygon's ring needs three distinct vertices"))
    # The fan of triangles from the first vertex covers the region on the
    # loop's left, up to a multiple of the sphere's area.
    area = mod(sum(solid_angle(v[1], v[i], v[i + 1]) for i in 2:(length(v) - 1)), 4π)
    if area > 2π
        reverse!(v)
        area = 4π - area
    end
    s = (sum(p -> p[1], v), sum(p -> p[2], v), sum(p -> p[3], v))
    len = norm3(s)
    centre = len > 0 ? s ./ len : (0.0, 0.0, 1.0)
    cosradius = len > 0 ? minimum(p -> dot3(centre, p), v) : -Inf
    return SphericalLoop(v, area, centre, cosradius > 0 ? cosradius : -Inf)
end

# Whether the loop contains the unit vector p: the fan of triangles from -p
# over the loop's edges covers the loop's region, less the whole sphere if
# the region contains p, so its total area is either `area` or `area - 4π`.
# The two are 2π apart, so rounding only matters for points within rounding
# of the loop, which s2's exact predicates decide.
function Base.in(p::NTuple{3, Float64}, loop::SphericalLoop)
    dot3(loop.centre, p) < loop.cosradius - 1e-12 && return false
    o = .-p
    v = loop.vertices
    total = 0.0
    for i in eachindex(v)
        total += solid_angle(o, v[i], v[i == lastindex(v) ? firstindex(v) : i + 1])
    end
    return total < loop.area - 2π
end

"""
    SphericalPolygon(polygon)

A [`Polygon`](@ref) in longitude and latitude on the sphere, as s2 reads one
for sf: its rings as [`SphericalLoop`](@ref)s, each around the smaller
region it bounds, with a point in the polygon if it is in an odd number of
them (s2's nesting of holes in their outer rings).
"""
struct SphericalPolygon
    loops::Vector{SphericalLoop}
end

SphericalPolygon(p::Polygon) = SphericalPolygon([SphericalLoop(r) for r in p.rings])

Base.in(p::NTuple{3, Float64}, polygon::SphericalPolygon) = isodd(count(loop -> p in loop, polygon.loops))
