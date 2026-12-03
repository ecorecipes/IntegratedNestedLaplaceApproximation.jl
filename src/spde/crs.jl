# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Coordinate reference systems (CRS) as fmesher's fm_crs objects: a WKT2 text
# and an optional oblique rotation, fmesher's predefined CRSs, and the bounds
# of a CRS's coordinates. Follows fmesher's R/crs.R (fm_crs, fm_wkt_predef,
# fm_crs_is_identical, fm_crs_oblique, fm_crs_bounds, fm_crs_detect_manifold,
# fm_detect_manifold), fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes. Reading EPSG codes and
# PROJ strings, and transforming between CRSs, needs PROJ: the extension
# INLAProjExt (ext/INLAProjExt.jl), loaded with Proj.jl. Docs:
# docs/src/guide/inlabru_coverage.md.

const DEGREE_UNIT = "ANGLEUNIT[\"degree\",0.0174532925199433,ID[\"EPSG\",9122]]"
const DEGREE_PARAM_UNIT = "ANGLEUNIT[\"degree\",0.0174532925199433]"
const METRE_UNIT = "LENGTHUNIT[\"metre\",1,ID[\"EPSG\",9001]]"
const KILOMETRE_UNIT = "LENGTHUNIT[\"kilometre\",1000,ID[\"EPSG\",9036]]"
unit_sphere_datum(radius) = "DATUM[\"unknown\",ELLIPSOID[\"unknown\",$radius,0,$METRE_UNIT]]"
const NORM_PRIMEM = "PRIMEM[\"Reference meridian\",0,$DEGREE_UNIT]"
const GLOBE_DATUM = "DATUM[\"Unknown based on Normal Sphere (r=6370997) ellipsoid\"," *
                    "ELLIPSOID[\"Normal Sphere (r=6370997)\",6370997,0,$METRE_UNIT]]"
const GLOBE_PRIMEM = "PRIMEM[\"Greenwich\",0,$DEGREE_PARAM_UNIT,ID[\"EPSG\",8901]]"
const LONGLAT_CS = "CS[ellipsoidal,2],AXIS[\"longitude\",east,ORDER[1],$DEGREE_UNIT]," *
                   "AXIS[\"latitude\",north,ORDER[2],$DEGREE_UNIT]"
projected_cs(unit) = "CS[Cartesian,2],AXIS[\"(E)\",east,ORDER[1],$unit],AXIS[\"(N)\",north,ORDER[2],$unit]"
geocentric_cs(unit) = "CS[Cartesian,3],AXIS[\"(X)\",geocentricX,ORDER[1],$unit]," *
                      "AXIS[\"(Y)\",geocentricY,ORDER[2],$unit],AXIS[\"(Z)\",geocentricZ,ORDER[3],$unit]"
map_parameter(name, value, unit, id) = "PARAMETER[\"$name\",$value,$unit,ID[\"EPSG\",$id]]"
function map_conversion(method, unit)
    method == "PROJ hammer" && return "CONVERSION[\"unknown\",METHOD[\"PROJ hammer\"]]"
    easting = map_parameter("False easting", 0, "LENGTHUNIT[\"$unit\",$(unit == "metre" ? 1 : 1000)]", 8806)
    northing = map_parameter("False northing", 0, "LENGTHUNIT[\"$unit\",$(unit == "metre" ? 1 : 1000)]", 8807)
    longitude = map_parameter("Longitude of natural origin", 0, DEGREE_PARAM_UNIT, 8802)
    method == "Mollweide" && return "CONVERSION[\"unknown\",METHOD[\"Mollweide\"],$longitude,$easting,$northing]"
    latitude = map_parameter("Latitude of 1st standard parallel", 0, DEGREE_PARAM_UNIT, 8823)
    return "CONVERSION[\"unknown\",METHOD[\"Lambert Cylindrical Equal Area (Spherical)\",ID[\"EPSG\",9834]]," *
           "$latitude,$longitude,$easting,$northing]"
end
norm_map(method, radius) = "PROJCRS[\"unknown\",BASEGEOGCRS[\"unknown\",$(unit_sphere_datum(radius)),$NORM_PRIMEM]," *
                           "$(map_conversion(method, "metre")),$(projected_cs(METRE_UNIT))]"
globe_map(method) = "PROJCRS[\"unknown\",BASEGEOGCRS[\"unknown\",$GLOBE_DATUM,$GLOBE_PRIMEM]," *
                    "$(map_conversion(method, "kilometre")),$(projected_cs(KILOMETRE_UNIT))]"

"""
The WKT texts of fmesher's predefined CRSs (`fm_wkt_predef`), by name: maps
of the unit sphere (`*_norm`; the Mollweide and Hammer maps on the sphere
of radius `√½`, of area `2π`) and of the globe of radius 6370997 m, in km
(`*_globe`), and geocentric coordinates on the unit sphere (`sphere`) and on
the globe (`globe`, in km).
"""
const PREDEFINED_CRS = Dict{Symbol, String}(
    :hammer_norm => norm_map("PROJ hammer", "0.707106781186548"),
    :lambert_norm => norm_map("Lambert", "1"),
    :longlat_norm => "GEOGCRS[\"unknown\",$(unit_sphere_datum("1")),$NORM_PRIMEM,$LONGLAT_CS]",
    :mollweide_norm => norm_map("Mollweide", "0.707106781186548"),
    :hammer_globe => globe_map("PROJ hammer"),
    :lambert_globe => globe_map("Lambert"),
    :longlat_globe => "GEOGCRS[\"unknown\",$GLOBE_DATUM,$GLOBE_PRIMEM,$LONGLAT_CS]",
    :mollweide_globe => globe_map("Mollweide"),
    :sphere => "GEODCRS[\"unknown\",$(unit_sphere_datum("1")),$NORM_PRIMEM,$(geocentric_cs(METRE_UNIT))]",
    :globe => "GEODCRS[\"unknown\",$GLOBE_DATUM,$GLOBE_PRIMEM,$(geocentric_cs(KILOMETRE_UNIT))]")

# PROJ, from the extension INLAProjExt: `proj_definition(text, compat)` is
# `(input, wkt)` for a text PROJ reads (under `compat` as fmesher's fm_crs
# reads it), `proj_points(from, to, X)` transforms points between two WKT
# texts as sf's sf_project(keep = TRUE) does, and `proj_text(wkt)` is a CRS's
# PROJ string.
const PROJ_LOADED = Ref(false)
function proj_definition end
function proj_points end
function proj_text end

require_proj(what) = PROJ_LOADED[] ||
    throw(ArgumentError("$what needs PROJ: load Proj.jl (`using Proj`), which loads the package's extension INLAProjExt"))

"""
    CRS(name::Symbol; oblique = nothing, units = nothing, numerics = ExactNumerics())
    CRS(text::AbstractString; oblique = nothing, units = nothing, numerics = ExactNumerics())
    CRS(code::Integer; oblique = nothing, units = nothing)
    CRS(crs::CRS; oblique = crs.oblique, units = nothing, numerics = ExactNumerics())

A coordinate reference system (fmesher's `fm_crs`): its WKT2 text (`wkt`),
what it was made from (`input`), and an optional oblique rotation
(`oblique`). It is made from

* the `name` of one of fmesher's predefined CRSs (`fm_wkt_predef`, see
  [`PREDEFINED_CRS`](@ref)): `:longlat_norm`, `:lambert_norm`,
  `:mollweide_norm`, `:hammer_norm` and `:sphere` (longitude and latitude,
  maps and geocentric coordinates of the unit sphere), and `:longlat_globe`,
  `:lambert_globe`, `:mollweide_globe`, `:hammer_globe` and `:globe` (those
  of a sphere of the Earth's radius, in km);
* a `text`: a predefined name, a WKT2 text, or, with Proj.jl loaded (`using
  Proj`), anything PROJ reads, such as `"EPSG:4326"` or a PROJ string
  (`"+proj=utm +zone=33 +datum=WGS84 +units=km"`);
* an EPSG `code` (with Proj.jl);
* a CRS, to change its oblique rotation or units.

`oblique` takes up to four angles in degrees (missing ones are zero), as
fmesher's: points are rotated on the sphere before they are projected (see
[`transform_crs`](@ref)). `units` sets the length unit (see
[`set_length_unit`](@ref)).

WKT2 texts and predefined CRSs are kept as given, and other texts written
in WKT2 as PROJ writes them (as sf's `st_crs()\$wkt`). Under
[`INLACompat`](@ref), with Proj.jl, every text is read as fmesher's `fm_crs`
reads a string: through its PROJ string (sf's `\$proj4string`) if that is
the same CRS (sf's `==`), as fmesher does with its fork's fix 022. (Official
fmesher always takes the PROJ string, which loses the datum of many CRSs:
the British National Grid's OSGB 1936, `"EPSG:27700"`, becomes the Airy
ellipsoid's, so that transformations to it are some 100 m off.) A `code`
is read without that detour, as fmesher reads numbers, and so is every text
under [`ExactNumerics`](@ref), the default. Make CRSs with the numerics of
the computation that uses them.

Two CRSs are equal (`==`, fmesher's `fm_crs_is_identical`) if their WKT texts
and oblique rotations are. Meshes, [`Segments`](@ref) and lattices carry a
CRS ([`crs`](@ref), [`set_crs`](@ref)), and [`transform_crs`](@ref) transforms
them between CRSs.
"""
struct CRS <: GeoFormatTypes.CoordinateReferenceSystemFormat
    input::String
    wkt::String
    oblique::Union{Nothing, NTuple{4, Float64}}
end

function CRS(name::Symbol; oblique = nothing, units = nothing, numerics::Numerics = ExactNumerics())
    text = get(PREDEFINED_CRS, name, nothing)
    text === nothing &&
        throw(ArgumentError("no predefined CRS :$name; the predefined CRSs are $(join(sort(collect(keys(PREDEFINED_CRS))), ", "))"))
    input, wkt = numerics isa INLACompat && PROJ_LOADED[] ? proj_definition(text, true) : (text, text)
    return finish_crs(input == text ? String(name) : input, wkt, oblique, units, numerics)
end

function CRS(text::AbstractString; oblique = nothing, units = nothing, numerics::Numerics = ExactNumerics())
    haskey(PREDEFINED_CRS, Symbol(text)) && return CRS(Symbol(text); oblique, units, numerics)
    isempty(strip(text)) && throw(ArgumentError("an empty CRS text; give `nothing` for no CRS"))
    compat = numerics isa INLACompat
    if is_wkt2_crs(text) && !(compat && PROJ_LOADED[])
        input, wkt = String(text), String(text)
    else
        require_proj("Reading the CRS $(repr(text))")
        input, wkt = proj_definition(String(text), compat)
    end
    return finish_crs(input, wkt, oblique, units, numerics)
end

function CRS(code::Integer; oblique = nothing, units = nothing)
    require_proj("Reading the EPSG code $code")
    input, wkt = proj_definition("EPSG:$code", false)
    return finish_crs(input, wkt, oblique, units, ExactNumerics())
end

CRS(crs::CRS; oblique = crs.oblique, units = nothing, numerics::Numerics = ExactNumerics()) =
    finish_crs(crs.input, crs.wkt, oblique, units, numerics)

function finish_crs(input, wkt, oblique, units, numerics)
    crs = CRS(input, wkt, oblique_angles(oblique))
    return units === nothing ? crs : set_length_unit(crs, units; numerics)
end

const WKT2_CRS_LABELS = ("GEOGCRS", "GEODCRS", "PROJCRS", "BOUNDCRS", "COMPOUNDCRS", "ENGCRS", "VERTCRS",
                         "GEOGRAPHICCRS", "GEODETICCRS", "PROJECTEDCRS")

# Whether a text is a WKT2 CRS, which the WKT tools read without PROJ.
function is_wkt2_crs(text::AbstractString)
    open = findfirst('[', text)
    return open !== nothing && strip(text[1:prevind(text, open)]) in WKT2_CRS_LABELS
end

# fmesher's oblique angles: up to 4 (more are dropped with a warning), the
# missing ones zero; none if all are missing.
oblique_angles(::Nothing) = nothing
oblique_angles(angles::NTuple{4, Float64}) = angles
function oblique_angles(angles)
    a = Float64.(collect(angles))
    all(isnan, a) && return nothing
    length(a) > 4 && (@warn "'oblique' has $(length(a)) > 4 angles; the first 4 are kept"; a = a[1:4])
    return NTuple{4, Float64}(vcat(a, zeros(4 - length(a))))
end

Base.:(==)(a::CRS, b::CRS) = a.wkt == b.wkt && a.oblique == b.oblique
Base.hash(c::CRS, h::UInt) = hash(c.oblique, hash(c.wkt, hash(:CRS, h)))

function Base.show(io::IO, c::CRS)
    if haskey(PREDEFINED_CRS, Symbol(c.input))
        print(io, "CRS(:", c.input)
    elseif is_wkt2_crs(c.input)
        tree = wkt_tree(c.input)
        print(io, "CRS(", tree.label, "[", something(first_param(tree), ""), ", …]")
    else
        print(io, "CRS(", repr(c.input))
    end
    c.oblique === nothing || print(io, "; oblique = ", c.oblique)
    print(io, ")")
end

without_oblique(c::CRS) = c.oblique === nothing ? c : CRS(c.input, c.wkt, nothing)

"""
    proj4string(crs)

The PROJ string of a CRS (fmesher's `fm_proj4string`; sf's
`\$proj4string`), as GDAL writes it, or `nothing` if PROJ has none for it.
Needs Proj.jl.
"""
function proj4string(c::CRS)
    require_proj("A PROJ string")
    return proj_text(c.wkt)
end

"""
    is_geocentric(crs)

Whether a CRS (or a WKT text) has geocentric coordinates (fmesher's
`fm_crs_is_geocent` and `fm_wkt_is_geocent`): a geodetic CRS with Cartesian
axes X, Y and Z.
"""
is_geocentric(c::CRS) = wkt_is_geocentric(c.wkt)
is_geocentric(text::AbstractString) = wkt_is_geocentric(text)
is_geocentric(::Nothing) = false

"""
    projection_type(crs)

The kind of map of a CRS (or a WKT text) fmesher knows the bounds of
(`fm_crs_projection_type`): `:longlat` (axes named longitude and latitude),
`:lambert`, `:mollweide`, `:hammer` or `:tmerc` by its conversion method,
otherwise `nothing`.
"""
projection_type(c::CRS) = wkt_projection_type(c.wkt)
projection_type(text::AbstractString) = wkt_projection_type(text)

"""
    ellipsoid_radius(crs)

The semi-major axis of a CRS's ellipsoid, in metres (fmesher's
`fm_ellipsoid_radius`); `crs` may be a WKT text.
"""
ellipsoid_radius(c::CRS) = wkt_ellipsoid_radius(c.wkt)
ellipsoid_radius(text::AbstractString) = wkt_ellipsoid_radius(text)

"""
    set_ellipsoid_radius(crs, radius; numerics = ExactNumerics())

The CRS (or WKT text) with the semi-major axis of its ellipsoid set to
`radius` (fmesher's `fm_crs_set_ellipsoid_radius`); the number is written as
R writes it (15 significant digits).
"""
set_ellipsoid_radius(c::CRS, radius::Real; numerics::Numerics = ExactNumerics()) =
    edited_crs(c, wkt_set_ellipsoid_radius(c.wkt, radius), numerics)
set_ellipsoid_radius(text::AbstractString, radius::Real) = wkt_set_ellipsoid_radius(text, radius)

"""
    length_unit(crs)

The names of the length units of a CRS (or a WKT text), but the ellipsoid's
(fmesher's `fm_length_unit`, which gives their parameters): `["metre"]`,
`["kilometre"]`, or none for longitude and latitude.
"""
length_unit(c::CRS) = wkt_length_units(c.wkt)
length_unit(text::AbstractString) = wkt_length_units(text)

"""
    set_length_unit(crs, unit; numerics = ExactNumerics())

The CRS (or WKT text) with its length units set to `unit`, `"m"` (`"metre"`,
`"meter"`) or `"km"` (`"kilometre"`, `"kilometer"`): every length unit but
the ellipsoid's, and the false easting and northing converted (fmesher's
`fm_crs_set_lengthunit`).
"""
set_length_unit(c::CRS, unit::AbstractString; numerics::Numerics = ExactNumerics()) =
    edited_crs(c, wkt_set_length_unit(c.wkt, unit), numerics)
set_length_unit(text::AbstractString, unit::AbstractString) = wkt_set_length_unit(text, unit)

# An edited WKT text made a CRS as fmesher makes it (fm_crs of the text).
edited_crs(c::CRS, text::String, numerics::Numerics) = CRS(text; oblique = c.oblique, numerics)

"""
    crs_bounds(crs; numerics = ExactNumerics())

The bounds of a CRS's coordinates (fmesher's `fm_crs_bounds`), as a
`NamedTuple`: `type` `:rectangle` (`xlim`, `ylim`) or `:ellipse` (also its
`axis` and `center`), and the boundary as a `polygon` (`k × 2`, closed): the
longitude and latitude in `[-180, 180] × [-90, 90]`, the Lambert map in a
rectangle and the Mollweide and Hammer maps in an ellipse (of 1000 points)
scaled by the ellipsoid's radius and the length unit, and anything else
unbounded. Under [`INLACompat`](@ref) the ellipse's points are R's.
"""
function crs_bounds(c::CRS; numerics::Numerics = ExactNumerics())
    tree = wkt_tree(c.wkt)
    type = wkt_projection_type(tree)
    (type === nothing || type === :tmerc) && return rectangle_bounds((-Inf, Inf), (-Inf, Inf))
    type === :longlat && return rectangle_bounds((-180.0, 180.0), (-90.0, 90.0))
    radius = wkt_ellipsoid_radius(tree)
    units = wkt_length_units(tree)
    unit = isempty(units) ? "" : units[1]
    kilometres = unit in ("km", "kilometre")
    kilometres || unit in ("m", "metre") || @warn "Unsure of what the CRS's units are; assuming metres."
    scale(a) = kilometres ? a ./ 1000 : a
    if type === :lambert
        a, b = scale((π * radius, sqrt(radius) * sqrt(radius)))
        return rectangle_bounds((-a, a), (-b, b))
    end
    a, b = scale((2 * radius / sqrt(0.5), radius / sqrt(0.5)))
    θ = numerics isa INLACompat ? r_seq(0.0, 2π, 1000) : collect(range(0.0, 2π; length = 1000))
    cosθ, sinθ = numerics isa INLACompat ? (libm_cos.(θ), libm_sin.(θ)) : (cos.(θ), sin.(θ))
    polygon = hcat(0.0 .+ a .* cosθ, 0.0 .+ b .* sinθ)
    return (type = :ellipse, axis = (a, b), center = (0.0, 0.0), xlim = (-a, a), ylim = (-b, b), polygon)
end

rectangle_bounds(xlim, ylim) =
    (type = :rectangle, xlim, ylim, polygon = [xlim[1] ylim[1]; xlim[2] ylim[1]; xlim[2] ylim[2]; xlim[1] ylim[2]; xlim[1] ylim[1]])

"""
    detect_manifold(x)

The manifold of points, a mesh or a CRS, as fmesher's `fm_detect_manifold`:
`:R1` for a vector or one column; for a matrix `:R2` with two columns or a
third that is zero (within `1e-10`), `:S2` for points on a sphere centred at
the origin (radii within a relative `1e-10` of their mean), else `:R3`
(`:Rd` with `d` columns); `:S2` for a geocentric CRS, otherwise `:R2`, and
`nothing` for no CRS.
"""
detect_manifold(::AbstractVector{<:Real}) = :R1
detect_manifold(c::CRS) = is_geocentric(c) ? :S2 : :R2
detect_manifold(::Nothing) = nothing
function detect_manifold(x::AbstractMatrix{<:Real})
    d = size(x, 2)
    d <= 1 && return :R1
    d == 2 && return :R2
    d == 3 || return Symbol("R", d)
    return points_manifold(Matrix{Float64}(x), :R3)
end

# fmesher's tests on 3-D points: the plane z = 0, a sphere, or `otherwise`.
function points_manifold(P::Matrix{Float64}, otherwise::Symbol)
    tol = 1e-10
    all(z -> abs(z) < tol, view(P, :, 3)) && return :R2
    radii = r_row_norms(P)
    radius = r_mean(radii)
    return all(r -> abs(r - radius) < radius * tol, radii) ? :S2 : otherwise
end
