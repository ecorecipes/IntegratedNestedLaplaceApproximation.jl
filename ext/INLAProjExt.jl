# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# PROJ for the package's coordinate reference systems (src/spde/crs.jl and
# reproject.jl): CRSs read from EPSG codes, PROJ strings and whatever else
# PROJ reads, and points transformed between CRSs, as fmesher has sf do them
# (R/crs.R: fm_crs, fm_proj4string, fm_transform_raw) — sf's st_crs (through
# GDAL's OGRSpatialReference: SetFromUserInput, exportToWkt with
# FORMAT=WKT2 and MULTILINE=YES, exportToProj4) and sf_project(keep = TRUE).
# Proj.jl and PROJ are MIT-licensed, and so is GDAL, whose steps these follow.
# Docs: docs/src/guide/inlabru_coverage.md.
module INLAProjExt

using Proj: Proj
using IntegratedNestedLaplaceApproximation: IntegratedNestedLaplaceApproximation as INLA

# A NULL-terminated list of options for PROJ's C API.
function with_options(f, options::Vector{String})
    pointers = Ptr{UInt8}[pointer(o) for o in options]
    push!(pointers, C_NULL)
    return GC.@preserve options pointers f(Ptr{Cstring}(pointer(pointers)))
end

# A CRS as GDAL reads user input: a PROJ string as a CRS (+type=crs).
function read_crs(text::String)
    definition = startswith(lstrip(text), '+') && !occursin("type=crs", text) ? text * " +type=crs" : text
    pj = Proj.proj_create(definition)
    pj == C_NULL && throw(ArgumentError("PROJ cannot read the CRS $(repr(text))"))
    if !Bool(Proj.proj_is_crs(pj))
        Proj.proj_destroy(pj)
        throw(ArgumentError("not a coordinate reference system: $(repr(text))"))
    end
    return pj
end

function with_crs(f, text::String)
    pj = read_crs(text)
    try
        return f(pj)
    finally
        Proj.proj_destroy(pj)
    end
end

# GDAL's exportToWkt(FORMAT=WKT2, MULTILINE=YES), sf's st_crs()$wkt.
wkt2(pj) = with_options(o -> Proj.proj_as_wkt(pj, Proj.PJ_WKT2_2019, o), ["OUTPUT_AXIS=YES", "MULTILINE=YES"])

# GDAL's exportToProj4, sf's $proj4string: PROJ's string, for a CRS with an
# EPSG-like identifier and no datum that PROJ strings name bound to WGS 84 if
# PROJ knows how (+towgs84), cut at +type=crs; `nothing` where PROJ has none
# (geocentric coordinates in km, for one).
function gdal_proj4(pj)
    type = Proj.proj_get_type(pj)
    type == Proj.PJ_TYPE_ENGINEERING_CRS && return nothing
    text = proj4_or_nothing(pj)
    text === nothing && return nothing
    no_datum = !occursin("+datum=", text)
    if no_datum || type == Proj.PJ_TYPE_COMPOUND_CRS
        bound = bound_to_wgs84(pj, type, no_datum)
        if bound != C_NULL
            text = proj4_or_nothing(bound)
            Proj.proj_destroy(bound)
            text === nothing && return nothing
        end
    end
    cut = findfirst(" +type=crs", text)
    return cut === nothing ? text : text[1:(first(cut) - 1)]
end

function proj4_or_nothing(pj)
    try
        return Proj.proj_as_proj_string(pj, Proj.PJ_PROJ_4, C_NULL)
    catch err
        err isa Proj.PROJError || rethrow()
        return nothing
    end
end

# GDAL's GDAL_proj_crs_create_bound_crs_to_WGS84, for CRSs with an identifier.
function bound_to_wgs84(pj, type, modify_horizontal::Bool)
    type == Proj.PJ_TYPE_BOUND_CRS && return C_NULL
    if type == Proj.PJ_TYPE_COMPOUND_CRS
        horizontal, vertical = Proj.proj_crs_get_sub_crs(pj, 0), Proj.proj_crs_get_sub_crs(pj, 1)
        result = C_NULL
        if horizontal != C_NULL && vertical != C_NULL && Proj.proj_get_type(horizontal) != Proj.PJ_TYPE_BOUND_CRS &&
           Proj.proj_get_id_auth_name(horizontal, 0) !== nothing
            h = modify_horizontal ? Proj.proj_crs_create_bound_crs_to_WGS84(horizontal, C_NULL) : Proj.proj_clone(horizontal)
            v = Proj.proj_crs_create_bound_crs_to_WGS84(vertical, C_NULL)
            h != C_NULL && v != C_NULL && (result = Proj.proj_create_compound_crs(Proj.proj_get_name(pj), h, v))
            h == C_NULL || Proj.proj_destroy(h)
            v == C_NULL || Proj.proj_destroy(v)
        end
        horizontal == C_NULL || Proj.proj_destroy(horizontal)
        vertical == C_NULL || Proj.proj_destroy(vertical)
        return result
    end
    Proj.proj_get_id_auth_name(pj, 0) === nothing && return C_NULL
    return Proj.proj_crs_create_bound_crs_to_WGS84(pj, C_NULL)
end

# A CRS's input and WKT: sf's st_crs(text), and under `compat` fmesher's
# fm_crs(text), which reads the CRS again from its PROJ string if that
# differs from the text and, with its fork's fix 022, keeps that only if it
# is the same CRS (sf's `==`).
function INLA.proj_definition(text::String, compat::Bool)
    return with_crs(text) do pj
        wkt = wkt2(pj)
        compat || return (text, wkt)
        proj4 = gdal_proj4(pj)
        (proj4 === nothing || proj4 == text) && return (text, wkt)
        wkt4 = with_crs(wkt2, proj4)
        return same_crs(wkt, wkt4) ? (proj4, wkt4) : (text, wkt)
    end
end

# sf's `==` of two CRSs from their WKT: GDAL's OGRSpatialReference::IsSame,
# PROJ's equivalence but for the axis order of geographic CRSs, a bound CRS
# compared by its source CRS when the other is not bound.
function same_crs(a::String, b::String)
    a == b && return true
    return with_crs(a) do pa
        with_crs(b) do pb
            bound(pj) = Proj.proj_get_type(pj) == Proj.PJ_TYPE_BOUND_CRS
            demote = bound(pa) != bound(pb)
            sa = demote && bound(pa) ? Proj.proj_get_source_crs(pa) : pa
            sb = demote && bound(pb) ? Proj.proj_get_source_crs(pb) : pb
            try
                return Bool(Proj.proj_is_equivalent_to(sa, sb, Proj.PJ_COMP_EQUIVALENT_EXCEPT_AXIS_ORDER_GEOGCRS))
            finally
                sa === pa || Proj.proj_destroy(sa)
                sb === pb || Proj.proj_destroy(sb)
            end
        end
    end
end

INLA.proj_text(wkt::String) = with_crs(gdal_proj4, wkt)

# sf's sf_project(from, to, pts, keep = TRUE): PROJ's transformation between
# the CRSs in longitude-latitude (x-y) order, point by point (a missing
# height zero, no time), and the points it cannot transform `NaN`. PROJ's
# log is silenced meanwhile, as Proj.jl raises every error PROJ logs, and a
# point PROJ cannot transform (a latitude out of a map's range) is no error.
function INLA.proj_points(from::String, to::String, X::Matrix{Float64})
    t = Proj.Transformation(from, to; always_xy = true)
    level = Proj.proj_log_level(Proj.PJ_LOG_TELL)
    Proj.proj_log_level(Proj.PJ_LOG_NONE)
    try
        return transform_points(t, X)
    finally
        Proj.proj_log_level(level)
    end
end

function transform_points(t::Proj.Transformation, X::Matrix{Float64})
    radians_in = Bool(Proj.proj_angular_input(t.pj, Proj.PJ_FWD))
    radians_out = Bool(Proj.proj_angular_output(t.pj, Proj.PJ_FWD))
    three = size(X, 2) == 3
    Y = similar(X)
    for i in axes(X, 1)
        x, y, z = X[i, 1], X[i, 2], three ? X[i, 3] : 0.0
        if radians_in
            x, y = Proj.proj_torad(x), Proj.proj_torad(y)
        end
        p = Proj.proj_trans(t.pj, Proj.PJ_FWD, Proj.Coord(x, y, z, Inf))
        px, py = radians_out ? (Proj.proj_todeg(p.x), Proj.proj_todeg(p.y)) : (p.x, p.y)
        if px == Inf || py == Inf
            Y[i, :] .= NaN
        else
            Y[i, 1], Y[i, 2] = px, py
            three && (Y[i, 3] = p.z)
        end
    end
    return Y
end

function __init__()
    INLA.PROJ_LOADED[] = true
    return nothing
end

end
