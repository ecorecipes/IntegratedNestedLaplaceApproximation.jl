# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Well-known text (WKT2) of coordinate reference systems: its item tree, and
# the queries and edits fmesher makes on it. Follows fmesher's WKT tools
# (R/crs.R: fm_wkt_as_wkt_tree, fm_wkt_tree_as_wkt, fm_wkt_tree_get_item,
# fm_wkt_tree_set_item, fm_wkt_is_geocent, fm_wkt_projection_type,
# fm_wkt_get/set_ellipsoid_radius, fm_wkt_get/set_lengthunit,
# fm_wkt_unit_params), fmesher 0.8.0.9005 (MPL-2.0). These need no PROJ.
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    WKTItem(label, params)

An item `LABEL[param, …]` of a WKT text: each parameter is a constant, kept
as its text (quotes included, as `"\\"metre\\""`), or a nested item.
[`wkt_tree`](@ref) parses a WKT text into its top item (fmesher's
`fm_wkt_as_wkt_tree`), [`wkt_text`](@ref) writes it back, and
[`wkt_item`](@ref) and [`set_wkt_item`](@ref) get and replace items.
"""
struct WKTItem
    label::String
    params::Vector{Union{String, WKTItem}}
end

Base.:(==)(a::WKTItem, b::WKTItem) = a.label == b.label && a.params == b.params
Base.hash(a::WKTItem, h::UInt) = hash(a.params, hash(a.label, hash(:WKTItem, h)))

"""
    wkt_tree(text)

The item tree of a WKT text (fmesher's `fm_wkt_as_wkt_tree`), parsed as
fmesher parses it: line breaks are dropped, an item's label is the text
before its `[`, a constant runs to the next `,` or `]`, and spaces before
nested items are skipped. See [`WKTItem`](@ref).
"""
function wkt_tree(text::AbstractString)
    s = replace(String(text), '\n' => "")
    item, _ = parse_wkt_item(s, firstindex(s))
    return item
end

isdelimiter(c) = c == ']' || c == ',' || c == '['

function parse_wkt_item(s::String, i::Int)
    open = findnext('[', s, i)
    open === nothing && throw(ArgumentError("not a WKT item: $(repr(s[i:end]))"))
    label = s[i:prevind(s, open)]
    params = Union{String, WKTItem}[]
    pos = nextind(s, open)
    while true
        m = findnext(isdelimiter, s, pos)
        m === nothing && break
        if s[m] == '['
            start = something(findnext(!=(' '), s, pos), m)
            item, pos = parse_wkt_item(s, start)
            push!(params, item)
        else
            push!(params, s[pos:prevind(s, m)])
            pos = m
        end
        m = findnext(c -> c == ']' || c == ',', s, pos)
        m === nothing && break
        pos = nextind(s, m)
        s[m] == ']' && break
    end
    return WKTItem(label, params), pos
end

"""
    wkt_text(tree; pretty = false)

The WKT text of an item tree (fmesher's `fm_wkt_tree_as_wkt`): on one line,
or with `pretty` each nested item on a line of its own, indented by four
spaces per level.
"""
wkt_text(tree::WKTItem; pretty::Bool = false) = sprint(io -> write_wkt(io, tree, 0, pretty))

function write_wkt(io::IO, item::WKTItem, level::Int, pretty::Bool)
    pretty && print(io, " "^(4level))
    print(io, item.label, "[")
    for (k, p) in enumerate(item.params)
        k > 1 && print(io, ",")
        if p isa WKTItem
            pretty && print(io, "\n")
            write_wkt(io, p, level + 1, pretty)
        else
            print(io, p)
        end
    end
    print(io, "]")
    return nothing
end

"""
    wkt_item(tree, labels; duplicate = 1)

The `duplicate`-th parameter of `tree` that is an item with one of the
`labels` (a string or a collection of them), or `nothing` (fmesher's
`fm_wkt_tree_get_item`).
"""
function wkt_item(tree::WKTItem, labels; duplicate::Integer = 1)
    names = labels isa AbstractString ? (labels,) : labels
    for p in tree.params
        p isa WKTItem && p.label in names || continue
        duplicate == 1 && return p
        duplicate -= 1
    end
    return nothing
end
wkt_item(::Nothing, labels; duplicate::Integer = 1) = nothing

"""
    set_wkt_item(tree, item)

`tree` with its first parameter item of the same label as `item` replaced
by `item`, or with `item` appended if it has none (fmesher's
`fm_wkt_tree_set_item`).
"""
function set_wkt_item(tree::WKTItem, item::WKTItem)
    params = copy(tree.params)
    k = findfirst(p -> p isa WKTItem && p.label == item.label, params)
    k === nothing ? push!(params, item) : (params[k] = item)
    return WKTItem(tree.label, params)
end

const GEO_CRS_LABELS = ("GEODCRS", "GEOGCRS", "BASEGEODCRS", "BASEGEOGCRS")

# The geographic or geodetic CRS of a CRS: itself, the base of a projected
# CRS, or that of the source of a bound CRS.
function geo_crs_item(tree::WKTItem)
    if tree.label == "BOUNDCRS"
        tree = wkt_item(wkt_item(tree, "SOURCECRS"), ("PROJCRS", GEO_CRS_LABELS...))
    end
    tree !== nothing && tree.label == "PROJCRS" && (tree = wkt_item(tree, GEO_CRS_LABELS))
    return tree !== nothing && tree.label in GEO_CRS_LABELS ? tree : nothing
end

first_param(::Nothing) = nothing
first_param(item::WKTItem) = isempty(item.params) ? nothing : item.params[1]

const GEOCENTRIC_AXES = (("\"(X)\"", "geocentricX"), ("\"(Y)\"", "geocentricY"), ("\"(Z)\"", "geocentricZ"))

wkt_is_geocentric(text::AbstractString) = !isempty(text) && wkt_is_geocentric(wkt_tree(text))
function wkt_is_geocentric(tree::WKTItem)
    geo = geo_crs_item(tree)
    geo === nothing && return false
    cs = wkt_item(geo, "CS")
    cs !== nothing && length(cs.params) >= 2 && cs.params[1] == "Cartesian" && cs.params[2] == "3" || return false
    for (k, (name, direction)) in enumerate(GEOCENTRIC_AXES)
        axis = wkt_item(geo, "AXIS"; duplicate = k)
        axis !== nothing && length(axis.params) >= 2 && axis.params[1] == name && axis.params[2] == direction ||
            return false
    end
    return true
end

const PROJECTION_METHODS = ("\"Lambert Cylindrical Equal Area (Spherical)\"" => :lambert, "\"Mollweide\"" => :mollweide,
                            "\"PROJ hammer\"" => :hammer, "\"tmerc\"" => :tmerc)

wkt_projection_type(text::AbstractString) = isempty(text) ? nothing : wkt_projection_type(wkt_tree(text))
function wkt_projection_type(tree::WKTItem)
    first_param(wkt_item(tree, "AXIS")) == "\"longitude\"" &&
        first_param(wkt_item(tree, "AXIS"; duplicate = 2)) == "\"latitude\"" && return :longlat
    method = first_param(wkt_item(wkt_item(tree, "CONVERSION"), "METHOD"))
    for (name, type) in PROJECTION_METHODS
        method == name && return type
    end
    return nothing
end

# The ELLIPSOID item of a geographic or geodetic CRS's datum (or datum
# ensemble).
function ellipsoid_item(geo::Union{Nothing, WKTItem})
    geo === nothing && throw(ArgumentError("no ellipsoid in the CRS: it has no geographic or geodetic CRS"))
    datum = wkt_item(geo, ("DATUM", "ENSEMBLE"))
    datum === nothing && throw(ArgumentError("no ellipsoid in the CRS: it has no datum or datum ensemble"))
    ellipsoid = wkt_item(datum, "ELLIPSOID")
    ellipsoid === nothing && throw(ArgumentError("no ellipsoid in the CRS's datum"))
    return datum, ellipsoid
end

wkt_ellipsoid_radius(text::AbstractString) = wkt_ellipsoid_radius(wkt_tree(text))
wkt_ellipsoid_radius(tree::WKTItem) = parse(Float64, ellipsoid_item(geo_crs_item(tree))[2].params[2])

# Whether the CRS's ellipsoid is a sphere (inverse flattening 0).
wkt_on_sphere(tree::WKTItem) = (p = ellipsoid_item(geo_crs_item(tree))[2].params; length(p) >= 3 && parse(Float64, p[3]) == 0)

wkt_set_ellipsoid_radius(text::AbstractString, radius::Real) = wkt_text(wkt_set_ellipsoid_radius(wkt_tree(text), radius))
function wkt_set_ellipsoid_radius(tree::WKTItem, radius::Real)
    if tree.label in GEO_CRS_LABELS
        datum, ellipsoid = ellipsoid_item(tree)
        params = copy(ellipsoid.params)
        params[2] = r_number_text(Float64(radius))
        return set_wkt_item(tree, set_wkt_item(datum, WKTItem(ellipsoid.label, params)))
    elseif tree.label in ("BOUNDCRS", "SOURCECRS", "PROJCRS")
        sub = wkt_item(tree, ("BOUNDCRS", "SOURCECRS", "PROJCRS", GEO_CRS_LABELS...))
        sub === nothing && throw(ArgumentError("no ellipsoid in the CRS"))
        return set_wkt_item(tree, wkt_set_ellipsoid_radius(sub, radius))
    end
    throw(ArgumentError("no ellipsoid in the CRS"))
end

# fmesher's fm_wkt_unit_params: the LENGTHUNIT parameters of the units it
# converts between, by name.
const METRE_PARAMS = Union{String, WKTItem}["\"metre\"", "1", WKTItem("ID", ["\"EPSG\"", "9001"])]
const KILOMETRE_PARAMS = Union{String, WKTItem}["\"kilometre\"", "1000", WKTItem("ID", ["\"EPSG\"", "9036"])]
const WKT_LENGTH_UNITS = Dict("metre" => METRE_PARAMS, "meter" => METRE_PARAMS, "m" => METRE_PARAMS,
                              "International metre" => METRE_PARAMS, "kilometre" => KILOMETRE_PARAMS,
                              "kilometer" => KILOMETRE_PARAMS, "km" => KILOMETRE_PARAMS)

wkt_length_units(text::AbstractString) = isempty(text) ? String[] : wkt_length_units(wkt_tree(text))
function wkt_length_units(tree::WKTItem)
    units = Vector{Vector{Union{String, WKTItem}}}()
    function collect_units(item)
        item.label == "LENGTHUNIT" && return push!(units, item.params)
        item.label == "ELLIPSOID" && return nothing
        foreach(p -> p isa WKTItem && collect_units(p), item.params)
        return nothing
    end
    collect_units(tree)
    return unique(replace(String(first(u)), "\"" => "") for u in unique(units) if !isempty(u))
end

wkt_set_length_unit(text::AbstractString, unit::AbstractString) = wkt_text(wkt_set_length_unit(wkt_tree(text), unit))
function wkt_set_length_unit(tree::WKTItem, unit::AbstractString)
    params = get(WKT_LENGTH_UNITS, unit, nothing)
    params === nothing &&
        throw(ArgumentError("length unit \"$unit\" is not among $(sort(collect(keys(WKT_LENGTH_UNITS))))"))
    return convert_length_unit(tree, params)
end

# Every LENGTHUNIT outside the ellipsoid replaced by `unit`, with the false
# easting and northing converted between metres and kilometres.
function convert_length_unit(item::WKTItem, unit)
    item.label == "LENGTHUNIT" && return WKTItem(item.label, copy(unit))
    item.label == "ELLIPSOID" && return item
    params = copy(item.params)
    if item.label == "PARAMETER" && length(params) >= 3 && params[1] in ("\"False easting\"", "\"False northing\"")
        from, to = first_param(params[3]), unit[1]
        if from != to
            if from == "\"metre\"" && to == "\"kilometre\""
                params[2] = r_number_text(parse(Float64, params[2]) / 1000)
            elseif from == "\"kilometre\"" && to == "\"metre\""
                params[2] = r_number_text(parse(Float64, params[2]) * 1000)
            else
                @warn "False easting/northing could not be properly converted."
            end
        end
    end
    for k in eachindex(params)
        params[k] isa WKTItem && (params[k] = convert_length_unit(params[k], unit))
    end
    return WKTItem(item.label, params)
end

"""
    r_number_text(x)

`x` as R's `as.character` writes a double: rounded to 15 significant
digits, in fixed notation unless the scientific one (`1e+05`) is narrower.
"""
function r_number_text(x::Float64)
    v = r_character_value(MITBackend(), x)
    isnan(v) && return "NaN"
    isinf(v) && return v > 0 ? "Inf" : "-Inf"
    iszero(v) && return "0"
    digits, point = shortest_decimal(abs(v))
    sign = v < 0 ? "-" : ""
    nsig, power = length(digits), point - 1
    fixed_width = (power >= 0 ? power + 1 : 1) + (nsig - power - 1 > 0 ? nsig - power : 0)
    sci_width = nsig + (nsig > 1) + (abs(power) >= 100 ? 5 : 4)
    if fixed_width <= sci_width
        power >= nsig - 1 && return sign * digits * "0"^(power - nsig + 1)
        power >= 0 && return sign * digits[1:(power + 1)] * "." * digits[(power + 2):end]
        return sign * "0." * "0"^(-power - 1) * digits
    end
    mantissa = nsig == 1 ? digits : digits[1:1] * "." * digits[2:end]
    return sign * mantissa * (power < 0 ? "e-" : "e+") * lpad(abs(power), 2, '0')
end

# The significant digits of x > 0 in Julia's shortest representation, and
# the position of the decimal point after its first `point` digits.
function shortest_decimal(x::Float64)
    m = match(r"^(\d+)(?:\.(\d+))?(?:e([-+]?\d+))?$", string(x))
    whole, fraction = m[1], something(m[2], "")
    point = length(whole) + (m[3] === nothing ? 0 : parse(Int, m[3]))
    digits = whole * fraction
    lead = something(findfirst(!=('0'), digits), length(digits)) - 1
    digits, point = digits[(lead + 1):end], point - lead
    return rstrip(digits, '0'), point
end
