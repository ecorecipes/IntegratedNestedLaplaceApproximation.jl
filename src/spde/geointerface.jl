# GeoInterface for the package's geometries and coordinate reference systems:
# `crs` is GeoInterface's, a CRS is one of GeoFormatTypes' CRS
# formats, Polygon, Polyline and MultiPoint implement GeoInterface's traits,
# and any GeoInterface geometry (Shapefile's, GeoDataFrames', LibGEOS',
# GeometryBasics'...) converts into them, so that it serves as a boundary, a
# sampler or a domain wherever theirs do. The package's own code. Docs:
# docs/src/guide/spatial.md.

const GI = GeoInterface
const GFT = GeoFormatTypes

# --- CRSs as GeoFormatTypes values --------------------------------------------

GFT.val(c::CRS) = c.wkt
Base.show(io::IO, ::MIME"text/plain", c::CRS) = show(io, c)

# A CRS as GeoFormatTypes' WKT2, which has no oblique rotation.
function wkt2_format(c::CRS)
    c.oblique === nothing ||
        throw(ArgumentError("WKT has no oblique rotation: transform the points out of the CRS's rotation first"))
    return GFT.WellKnownText2(GFT.CRS(), c.wkt)
end
Base.convert(::Type{GFT.WellKnownText2}, c::CRS) = wkt2_format(c)
Base.convert(::Type{GFT.WellKnownText2{GFT.CRS}}, c::CRS) = wkt2_format(c)

"""
    CRS(format::GeoFormatTypes.GeoFormat)

The CRS of a GeoFormatTypes value, as GeoInterface geometries and Rasters.jl's
rasters give theirs (`crs(geometry)`): an EPSG code, WKT (WKT2 kept as given;
WKT1 and ESRI's), a PROJ string or PROJJSON text, read as PROJ reads them (with
Proj.jl loaded, but for WKT2). Under [`INLACompat`](@ref) too, they are read
without fmesher's detour through a PROJ string, as fmesher reads `sf`'s CRSs.
"""
function CRS(format::GFT.GeoFormat)
    if format isa GFT.EPSG
        codes = GFT.val(format)
        return length(codes) == 1 ? CRS(only(codes)) : CRS("EPSG:" * join(codes, "+"))
    end
    text = GFT.val(format)
    text isa AbstractString || throw(ArgumentError("a CRS needs the text of the $(nameof(typeof(format)))"))
    return CRS(String(text))
end

# The CRS (or nothing) of a GeoInterface geometry, feature or table.
as_crs(::Nothing) = nothing
as_crs(c::CRS) = c
as_crs(format::GFT.GeoFormat) = CRS(format)
geometry_crs(g) = as_crs(GI.crs(g))

# --- The package's geometries implement GeoInterface's traits ------------------

GI.isgeometry(::Type{<:Union{Polygon, Polyline, MultiPoint}}) = true
GI.geomtrait(::Polygon) = GI.PolygonTrait()
GI.geomtrait(l::Polyline) = length(l.parts) == 1 ? GI.LineStringTrait() : GI.MultiLineStringTrait()
GI.geomtrait(::MultiPoint) = GI.MultiPointTrait()
GI.crs(::GI.AbstractGeometryTrait, g::Union{Polygon, Polyline, MultiPoint}) = g.crs

GI.ncoord(::GI.AbstractGeometryTrait, p::Polygon) = size(first(p.rings), 2)
GI.ncoord(::GI.AbstractGeometryTrait, l::Polyline) = size(first(l.parts), 2)
GI.ncoord(::GI.AbstractGeometryTrait, m::MultiPoint) = size(m.coordinates, 2)

# A row of coordinates as a GeoInterface point (a tuple), and a matrix's rows.
row_point(M::AbstractMatrix, i::Integer) = size(M, 2) == 3 ? (M[i, 1], M[i, 2], M[i, 3]) : (M[i, 1], M[i, 2])
row_points(M::AbstractMatrix) = [row_point(M, i) for i in axes(M, 1)]
# A ring's points, closed, as GeoInterface's linear rings are.
function closed_points(M::AbstractMatrix)
    points = row_points(M)
    isempty(points) || first(points) == last(points) || push!(points, first(points))
    return points
end

GI.ngeom(::GI.PolygonTrait, p::Polygon) = length(p.rings)
GI.getgeom(::GI.PolygonTrait, p::Polygon, i::Integer) = GI.LinearRing(closed_points(p.rings[i]); crs = p.crs)
GI.ngeom(::GI.LineStringTrait, l::Polyline) = size(only(l.parts), 1)
GI.getgeom(::GI.LineStringTrait, l::Polyline, i::Integer) = row_point(only(l.parts), i)
GI.ngeom(::GI.MultiLineStringTrait, l::Polyline) = length(l.parts)
GI.getgeom(::GI.MultiLineStringTrait, l::Polyline, i::Integer) = GI.LineString(row_points(l.parts[i]); crs = l.crs)
GI.ngeom(::GI.MultiPointTrait, m::MultiPoint) = size(m.coordinates, 1)
GI.getgeom(::GI.MultiPointTrait, m::MultiPoint, i::Integer) = row_point(m.coordinates, i)

# --- Any GeoInterface geometry as the package's --------------------------------

# The points of a geometry (all of them, of all its parts), a row each.
function point_matrix(g)
    points = collect(GI.getpoint(g))
    d = isempty(points) ? 2 : GI.is3d(first(points)) ? 3 : 2
    M = Matrix{Float64}(undef, length(points), d)
    for (i, p) in enumerate(points)
        M[i, 1], M[i, 2] = GI.x(p), GI.y(p)
        d == 3 && (M[i, 3] = GI.z(p))
    end
    return M
end

polygon_rings(p) = [point_matrix(r) for r in GI.getring(p)]

"""
    native_geometry(g; crs = GeoInterface.crs(g))

A GeoInterface geometry as the package's: a polygon as a [`Polygon`](@ref),
and a multipolygon as one with all its polygons' rings (which the even-odd
rule reads as their union); a line string or linear ring as a [`Polyline`](@ref)
of one part, and a multi line string as one of its parts; a multipoint as a
[`MultiPoint`](@ref), and a point as an `(x, y)` or `(x, y, z)` tuple (a
one-point `MultiPoint` if it has a CRS). The result has the geometry's CRS,
or `crs`.
"""
native_geometry(g::Union{Polygon, Polyline, MultiPoint}; crs = g.crs) = crs == g.crs ? g : set_crs(g, crs)
native_geometry(g; crs = geometry_crs(g)) = native_geometry(GI.geomtrait(g), g, as_crs(crs))
native_geometry(::GI.AbstractPolygonTrait, g, crs) = Polygon(polygon_rings(g); crs)
native_geometry(::GI.AbstractMultiPolygonTrait, g, crs) =
    Polygon(reduce(vcat, (polygon_rings(p) for p in GI.getpolygon(g)); init = Matrix{Float64}[]); crs)
native_geometry(::GI.AbstractLineStringTrait, g, crs) = Polyline([point_matrix(g)]; crs)
native_geometry(::GI.AbstractMultiLineStringTrait, g, crs) = Polyline([point_matrix(l) for l in GI.getgeom(g)]; crs)
native_geometry(::GI.AbstractMultiPointTrait, g, crs) = MultiPoint(point_matrix(g); crs)
function native_geometry(::GI.AbstractPointTrait, g, crs)
    p = GI.is3d(g) ? (Float64(GI.x(g)), Float64(GI.y(g)), Float64(GI.z(g))) : (Float64(GI.x(g)), Float64(GI.y(g)))
    return crs === nothing ? p : MultiPoint(reshape(collect(p), 1, :); crs)
end
native_geometry(trait, g, crs) =
    throw(ArgumentError("$(typeof(g)) is not a GeoInterface polygon, line or point geometry"))

"""
    Polygon(geometry; crs = GeoInterface.crs(geometry))
    Polyline(geometry; crs = GeoInterface.crs(geometry))
    MultiPoint(geometry; crs = GeoInterface.crs(geometry))

The package's geometry of a GeoInterface geometry (Shapefile's, GeoDataFrames',
LibGEOS', GeometryBasics'...): a polygon's or multipolygon's rings (all of
them, read by the even-odd rule), a line string's, linear ring's or multi line
string's parts, and the points of points or a multipoint, in the geometry's
CRS (`GeoInterface.crs`, read with [`CRS`](@ref)) unless `crs` is given.
`GeoInterface.convert(Polygon, geometry)` does the same, and
`GeoInterface.convert(IntegratedNestedLaplaceApproximation, geometry)` picks
the type. Boundaries, samplers and domains take GeoInterface geometries
themselves, as they take these.
"""
Polygon(g; crs = geometry_crs(g)) = native_polygon(native_geometry(g; crs))
Polyline(g; crs = geometry_crs(g)) = native_polyline(native_geometry(g; crs))
MultiPoint(g; crs = geometry_crs(g)) = native_points(native_geometry(g; crs))
native_polygon(p::Polygon) = p
native_polygon(g) = throw(ArgumentError("a Polygon is made from a polygon or multipolygon, not $(typeof(g))"))
native_polyline(l::Polyline) = l
native_polyline(g) = throw(ArgumentError("a Polyline is made from line strings, not $(typeof(g))"))
native_points(m::MultiPoint) = m
native_points(p::Tuple) = MultiPoint(reshape(collect(Float64, p), 1, :))
native_points(g) = throw(ArgumentError("a MultiPoint is made from points, not $(typeof(g))"))

GI.convert(::Type{Polygon}, ::GI.AbstractTrait, g) = Polygon(g)
GI.convert(::Type{Polyline}, ::GI.AbstractTrait, g) = Polyline(g)
GI.convert(::Type{MultiPoint}, ::GI.AbstractTrait, g) = MultiPoint(g)
geointerface_geomtype(::Union{GI.AbstractPolygonTrait, GI.AbstractMultiPolygonTrait}) = Polygon
geointerface_geomtype(::Union{GI.AbstractLineStringTrait, GI.AbstractMultiLineStringTrait}) = Polyline
geointerface_geomtype(::Union{GI.AbstractPointTrait, GI.AbstractMultiPointTrait}) = MultiPoint

# The points of a geometry, or of a vector of geometries, as a matrix (a row
# each) and their CRS.
function geometry_points(x)
    GI.isgeometry(x) && return point_matrix(x), geometry_crs(x)
    x isa AbstractVector && all(GI.isgeometry, x) && !isempty(x) ||
        throw(ArgumentError("points are a matrix, a GeoInterface geometry or a vector of them, not $(typeof(x))"))
    return reduce(vcat, (point_matrix(g) for g in x)), common_crs(geometry_crs(g) for g in x)
end

# --- GeoInterface geometries as boundaries, samplers and domains ---------------

function Segments(g; group::Integer = 1)
    native = native_geometry(g)
    native isa Union{Polygon, Polyline} || throw(ArgumentError("segments are made from polygons or lines, not $(typeof(g))"))
    return Segments(native; group)
end
boundary_layers(g) = Union{Nothing, Segments}[boundary_segments(g)]
boundary_segments(g) = Segments(native_geometry(g))
interior_segments(g) = Segments(native_geometry(g))
mask_polygons(g) = [Polygon(g)]
bounding_box(g) = bounding_box(first(geometry_points(g)))

mesh_2d(points; points_crs = nothing, kwargs...) =
    ((P, c) = geometry_points(points); mesh_2d(P; points_crs = something(points_crs, c, Some(nothing)), kwargs...))
rcdt_2d(points; points_crs = nothing, kwargs...) =
    ((P, c) = geometry_points(points); rcdt_2d(P; points_crs = something(points_crs, c, Some(nothing)), kwargs...))
function nonconvex_hull(geometry; convex::Real = -0.15, concave::Real = convex, numerics::Numerics = ExactNumerics(),
                        kwargs...)
    shapes, vertices, c = hull_shapes(geometry, numerics)
    hull = shapes_hull(shapes, vertices, convex, concave, numerics; kwargs...)
    return hull isa AbstractVector ? [set_crs(p, c) for p in hull] : set_crs(hull, c)
end
function nonconvex_hulls(geometry; convex = -0.15, concave = convex, numerics::Numerics = ExactNumerics(), kwargs...)
    shapes, vertices, c = hull_shapes(geometry, numerics)
    return [set_crs(shapes_hull(shapes, vertices, cv, cc, numerics; kwargs...), c)
            for (cv, cc) in extension_radii(convex, concave, () -> hull_diameter(vertices, numerics))]
end

# A geometry or vector of geometries for a hull: its polygons as one Polygon,
# its lines as one Polyline and its points as one MultiPoint, with all their
# vertices and their CRS. fmesher adds points to the vertices of polygons and
# lines only when the geometries are all of one kind (one sf geometry type),
# which INLACompat follows.
function hull_shapes(x, numerics::Numerics)
    geometries = GI.isgeometry(x) ? [x] : x
    geometries isa AbstractVector && !isempty(geometries) && all(GI.isgeometry, geometries) ||
        throw(ArgumentError("a hull is of a matrix, a GeoInterface geometry or a vector of them, not $(typeof(x))"))
    vertices = reduce(vcat, [point_matrix(g)[:, 1:2] for g in geometries])
    c = common_crs(geometry_crs(g) for g in geometries)
    kinds = unique(typeof(GI.geomtrait(g)) for g in geometries)
    numerics isa INLACompat && length(kinds) > 1 && return [MultiPoint(vertices)], vertices, c
    natives = [native_geometry(g; crs = nothing) for g in geometries]
    shapes = Union{Polygon, Polyline, MultiPoint}[]
    polygons = [n.rings for n in natives if n isa Polygon]
    isempty(polygons) || push!(shapes, Polygon(reduce(vcat, polygons)))
    lines = [n.parts for n in natives if n isa Polyline]
    isempty(lines) || push!(shapes, Polyline(reduce(vcat, lines)))
    points = [native_points(n).coordinates[:, 1:2] for n in natives if !(n isa Union{Polygon, Polyline})]
    isempty(points) || push!(shapes, MultiPoint(reduce(vcat, points)))
    return shapes, vertices, c
end
hexagon_lattice(g; kwargs...) = hexagon_lattice(Polygon(g); kwargs...)

# A GeoInterface geometry transformed between CRSs (transform_crs): the
# package's geometry of it, a point as a one-point MultiPoint, from the
# geometry's CRS unless `from` is given.
function transform_crs(g, to::Union{Nothing, CRS}; from = geometry_crs(g), kwargs...)
    GI.isgeometry(g) || throw(MethodError(transform_crs, (g, to)))
    native = native_geometry(g; crs = from)
    native isa Tuple && (native = MultiPoint(reshape(collect(Float64, native), 1, :)))
    return transform_crs(native, to; kwargs...)
end
mesh_intersection(mesh::Union{TriangleMesh, SphereMesh}, g; numerics::Numerics = ExactNumerics()) =
    mesh_intersection(mesh, Polygon(g); numerics)
