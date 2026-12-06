# Polygons, lines and point sets: the samplers of integration_points and the
# geometries of the package's spatial tools, with the even-odd test of where
# a point lies. The package's own code, kept apart from integration.jl, which
# is derived from fmesher (MPL-2.0; NOTICE). Docs: docs/src/guide/bru.md.

"""
    Polygon(outer, holes...; crs = nothing)

A polygon, used as an integration sampler: `n × 2` matrices of vertex
coordinates for the outer ring and any holes (rings may be open or closed),
or the rings of several polygons (a multipolygon's), a ring being a hole if
an odd number of the others enclose it. A point belongs to the polygon if it
lies strictly inside by the even-odd rule, as `sf::st_contains` decides;
points on the boundary do not belong. For valid polygons and multipolygons
this is sf's (OGC's) reading; in an invalid multipolygon whose polygons
overlap, the even-odd rule leaves the overlaps out. It implements
GeoInterface's polygon traits, and `Polygon(geometry)` converts any
GeoInterface polygon or multipolygon.

`crs` is the coordinate reference system of the coordinates ([`CRS`](@ref)),
as an `sf` polygon carries one; [`integration_points`](@ref) then transforms
its points into it. In longitude and latitude (a geographic `crs`, or on a
[`SphereMesh`](@ref) a polygon without one, whose coordinates must then be
longitudes in [-180, 360] and latitudes in [-90, 90]) the polygon is on the
sphere, as `sf` takes it with s2: its edges are geodesics, and it is the
smaller of the two regions each ring bounds.
"""
struct Polygon
    rings::Vector{Matrix{Float64}}
    crs::Union{Nothing, CRS}
    Polygon(rings::Vector{Matrix{Float64}}; crs::Union{Nothing, CRS} = nothing) = new(rings, crs)
end

Polygon(outer::AbstractMatrix{<:Real}, holes::AbstractMatrix{<:Real}...; crs::Union{Nothing, CRS} = nothing) =
    Polygon([Matrix{Float64}(r) for r in (outer, holes...)]; crs)
Polygon(rings::AbstractVector{<:AbstractMatrix{<:Real}}; crs::Union{Nothing, CRS} = nothing) =
    Polygon([Matrix{Float64}(r) for r in rings]; crs)

Base.in(point, polygon::Polygon) = polygon_location(point, polygon) === :inside
# A polygon is a region, not a collection: the points of `x` in it, where
# Base's method for `in(collection)` would collect the polygon into a set.
Base.findall(inside::Base.Fix2{typeof(in), Polygon}, x::AbstractArray) = findall(p -> inside(p), x)

"""
    Polyline(parts...; crs = nothing)

A line sampler, such as a transect (an `sf` LINESTRING, or a MULTILINESTRING
with several parts): `n × 2` matrices of the vertices of each part (`n × 3`
on a [`SphereMesh`](@ref)), in the coordinate reference system `crs`
([`CRS`](@ref)) if given.
Integration along it is by length (see [`integration_points`](@ref)).
"""
struct Polyline
    parts::Vector{Matrix{Float64}}
    crs::Union{Nothing, CRS}
    Polyline(parts::Vector{Matrix{Float64}}; crs::Union{Nothing, CRS} = nothing) = new(parts, crs)
end

Polyline(parts::AbstractMatrix{<:Real}...; crs::Union{Nothing, CRS} = nothing) =
    Polyline([Matrix{Float64}(p) for p in parts]; crs)
Polyline(parts::AbstractVector{<:AbstractMatrix{<:Real}}; crs::Union{Nothing, CRS} = nothing) =
    Polyline([Matrix{Float64}(p) for p in parts]; crs)

"""
    MultiPoint(coordinates; crs = nothing)

Points integrated together as one sampler (an `sf` MULTIPOINT): an `n × 2`
matrix of their coordinates (`n × 3` on a [`SphereMesh`](@ref)), in the
coordinate reference system `crs` ([`CRS`](@ref)) if given. A single point
sampler is an `(x, y)` (or `(x, y, z)`) tuple. See
[`integration_points`](@ref).
"""
struct MultiPoint
    coordinates::Matrix{Float64}
    crs::Union{Nothing, CRS}
    MultiPoint(coordinates::AbstractMatrix{<:Real}; crs::Union{Nothing, CRS} = nothing) =
        new(Matrix{Float64}(coordinates), crs)
end

"""
    polygon_location(point, polygon)

Where `point` lies relative to `polygon`: `:inside` (by the even-odd rule),
`:boundary` (on an edge or vertex of any ring) or `:outside`.
"""
function polygon_location(point, polygon::Polygon)
    x, y = point
    inside = false
    for ring in polygon.rings, i in axes(ring, 1)
        j = i == size(ring, 1) ? 1 : i + 1
        x1, y1, x2, y2 = ring[i, 1], ring[i, 2], ring[j, 1], ring[j, 2]
        side = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)      # > 0: left of the edge
        side == 0 && min(x1, x2) <= x <= max(x1, x2) && min(y1, y2) <= y <= max(y1, y2) && return :boundary
        (y1 > y) != (y2 > y) && (y2 > y1 ? side > 0 : side < 0) && (inside = !inside)
    end
    return inside ? :inside : :outside
end
