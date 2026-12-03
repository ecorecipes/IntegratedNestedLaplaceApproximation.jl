# Spatial covariates: rasters and polygon data evaluated at the coordinates of
# the data (inlabru's eval_spatial and bru_fill_missing, with terra's and sf's
# point lookups). Docs: docs/src/guide/bru.md.

"""
    SpatialCovariate

A covariate defined on the plane, evaluated at points by
[`evaluate_spatial`](@ref): a [`SpatialRaster`](@ref) or a
[`PolygonCovariate`](@ref).

As a component input (e.g. `elev(raster; model = :linear)`), it is evaluated
at the coordinates of the data's rows (its `coordinates` columns), in the
layer named by the component's label if there is one, else the first layer.
Missing raster values are then filled from the nearest non-missing cell
([`fill_missing`](@ref)), with a warning, as inlabru does.
"""
abstract type SpatialCovariate end

"""
    SpatialRaster(values, extent; names = nothing, coordinates = (:x, :y))
    SpatialRaster(x, y, values; names = nothing, coordinates = (:x, :y))

A raster covariate (terra's `SpatRaster`). `values[i, j]`, or
`values[i, j, k]` for layer `k`, is the value in cell `i` along x and cell
`j` along y, both counted upwards, on the extent `(xmin, xmax, ymin, ymax)`.
The second form takes the equally spaced cell centres `x` and `y` instead.

* `missing` and `NaN` mark missing cells.
* Layers are named `names` (default `:layer1`, `:layer2`, …), and
  `raster[name]` selects one.
* `coordinates` names the data columns that [`evaluate_spatial`](@ref) reads.

A point takes the value of the cell containing it, as in terra's `extract`:
* a point on a boundary between cells belongs to the cell to its right, or
  the cell below;
* points on the raster's outer edges belong to the edge cells;
* points outside the extent are missing.
"""
struct SpatialRaster{T} <: SpatialCovariate
    values::Array{T, 3}
    extent::NTuple{4, Float64}
    names::Vector{Symbol}
    coordinates::NTuple{2, Symbol}
end

function SpatialRaster(values::AbstractArray, extent; names = nothing, coordinates = (:x, :y))
    ndims(values) in (2, 3) || throw(ArgumentError("raster values must be a matrix or a 3-dimensional array"))
    v = ndims(values) == 2 ? reshape(collect(values), size(values)..., 1) : collect(values)
    xmin, xmax, ymin, ymax = Float64.(Tuple(extent))
    (xmin < xmax && ymin < ymax) || throw(ArgumentError("the extent is (xmin, xmax, ymin, ymax), with xmin < xmax and ymin < ymax"))
    return SpatialRaster(v, (xmin, xmax, ymin, ymax), layer_names_or_default(names, size(v, 3)),
                         (Symbol(coordinates[1]), Symbol(coordinates[2])))
end

function SpatialRaster(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, values::AbstractArray; kwargs...)
    (size(values, 1), size(values, 2)) == (length(x), length(y)) ||
        throw(DimensionMismatch("raster values need one row per x cell centre and one column per y cell centre"))
    dx, dy = cell_spacing(x), cell_spacing(y)
    return SpatialRaster(values, (first(x) - dx / 2, last(x) + dx / 2, first(y) - dy / 2, last(y) + dy / 2); kwargs...)
end

function cell_spacing(x::AbstractVector{<:Real})
    length(x) >= 2 || throw(ArgumentError("cell centres need two or more values per axis; give the extent instead"))
    d = (last(x) - first(x)) / (length(x) - 1)
    (d > 0 && all(k -> isapprox(x[k + 1] - x[k], d; rtol = 1.0e-8), 1:(length(x) - 1))) ||
        throw(ArgumentError("cell centres must be increasing and equally spaced"))
    return d
end

function layer_names_or_default(names, k::Integer)
    layers = names === nothing ? [Symbol("layer$i") for i in 1:k] :
             names isa Union{Symbol, AbstractString} ? [Symbol(names)] : Symbol.(collect(names))
    length(layers) == k || throw(DimensionMismatch("$k layers need $k names"))
    allunique(layers) || throw(ArgumentError("layer names must be distinct"))
    return layers
end

"""
    PolygonCovariate(polygons, values; names = nothing, coordinates = (:x, :y))

A covariate that is constant on polygons (an `sf` data frame of polygon
features). At a point it takes the value of the first of the
[`Polygon`](@ref)s that contains it, boundary included (as
`sf::st_intersects` decides); elsewhere it is `missing`.

`values` has one row per polygon:
* a vector (one layer);
* a matrix (one layer per column);
* a table (one layer per column, named by the columns).
"""
struct PolygonCovariate <: SpatialCovariate
    polygons::Vector{Polygon}
    layers::Vector{AbstractVector}
    names::Vector{Symbol}
    coordinates::NTuple{2, Symbol}
end

function PolygonCovariate(polygons::AbstractVector, values; names = nothing, coordinates = (:x, :y))
    shapes = [p isa Polygon ? p : Polygon(p) for p in polygons]
    if values isa AbstractVector
        layers, given = AbstractVector[collect(values)], names
    elseif values isa AbstractMatrix
        layers, given = AbstractVector[collect(c) for c in eachcol(values)], names
    else
        table = Tables.columntable(values)
        layers = AbstractVector[collect(Tables.getcolumn(table, n)) for n in propertynames(table)]
        given = names === nothing ? propertynames(table) : names
    end
    all(l -> length(l) == length(shapes), layers) || throw(DimensionMismatch("polygon values need one row per polygon"))
    return PolygonCovariate(shapes, layers, layer_names_or_default(given, length(layers)),
                            (Symbol(coordinates[1]), Symbol(coordinates[2])))
end

layer_names(r::SpatialRaster) = r.names
layer_names(p::PolygonCovariate) = p.names

function layer_index(cov::SpatialCovariate, layer)
    names = layer_names(cov)
    if layer isa Integer
        1 <= layer <= length(names) || throw(ArgumentError("layer $layer is not in 1:$(length(names))"))
        return Int(layer)
    end
    k = findfirst(==(Symbol(layer)), names)
    k === nothing && throw(ArgumentError("there is no layer `$layer`; the layers are $(join(names, ", "))"))
    return k
end

Base.getindex(r::SpatialRaster, layer) =
    (k = layer_index(r, layer); SpatialRaster(r.values[:, :, k:k], r.extent, r.names[k:k], r.coordinates))
Base.getindex(p::PolygonCovariate, layer) =
    (k = layer_index(p, layer); PolygonCovariate(p.polygons, p.layers[k:k], p.names[k:k], p.coordinates))

function Base.show(io::IO, r::SpatialRaster)
    nx, ny, k = size(r.values)
    print(io, "SpatialRaster($nx × $ny cells on $(r.extent), layers: $(join(r.names, ", ")))")
end
Base.show(io::IO, p::PolygonCovariate) =
    print(io, "PolygonCovariate($(length(p.polygons)) polygons, layers: $(join(p.names, ", ")))")

"""
    raster_cell(raster, x, y)

The cell `(i, j)` of `raster` that contains the point `(x, y)`, or `nothing`
outside the extent, by terra's arithmetic (`cellFromXY`): from the top,
row `⌊(ymax - y)·nrow/(ymax - ymin)⌋`, and column
`⌊(x - xmin)·ncol/(xmax - xmin)⌋`, with points on the bottom and right
edges moved inside.
"""
function raster_cell(r::SpatialRaster, x::Real, y::Real)
    # Provenance: terra's SpatRaster::cellFromXY (GPL-3), as its documented
    # rule: one formula per axis, with the bottom row and right column taking
    # the points on those edges, in terra's order of operations (the
    # reciprocal cell size first) so that points on cell boundaries fall in the
    # same cells. De minimis (INLACompatGPL.jl/notes/BRU_AUDIT.md).
    (isnan(x) || isnan(y)) && return nothing
    xmin, xmax, ymin, ymax = r.extent
    nx, ny = size(r.values, 1), size(r.values, 2)
    row = y == ymin ? ny - 1.0 : floor((ymax - y) * (ny / (ymax - ymin)))
    col = x == xmax ? nx - 1.0 : floor((x - xmin) * (nx / (xmax - xmin)))
    (0 <= row < ny && 0 <= col < nx) || return nothing
    return (Int(col) + 1, ny - Int(row))
end

raster_value(v) = v isa AbstractFloat && isnan(v) ? missing : v

"""
    (raster::SpatialRaster)(x, y; layer = 1)

The raster's value at the point `(x, y)`, `missing` outside the extent or in
a missing cell.
"""
function (r::SpatialRaster)(x::Real, y::Real; layer = 1)
    cell = raster_cell(r, x, y)
    return cell === nothing ? missing : raster_value(r.values[cell..., layer_index(r, layer)])
end

# The value of layer `k` at the point `(x, y)`.
covariate_value(r::SpatialRaster, x, y, k::Int) =
    (cell = raster_cell(r, x, y); cell === nothing ? missing : raster_value(r.values[cell..., k]))

function covariate_value(p::PolygonCovariate, x, y, k::Int)
    (isnan(x) || isnan(y)) && return missing
    i = findfirst(poly -> polygon_location((x, y), poly) !== :outside, p.polygons)
    return i === nothing ? missing : p.layers[k][i]
end

# The coordinates of the points `where`: a table with the covariate's
# coordinate columns, an `n × 2` matrix, or a tuple of two vectors.
function spatial_coordinates(cov::SpatialCovariate, where)
    if where isa AbstractMatrix
        size(where, 2) == 2 || throw(DimensionMismatch("points are an n × 2 matrix of coordinates"))
        x, y = where[:, 1], where[:, 2]
    elseif where isa Tuple
        length(where) == 2 || throw(ArgumentError("points are a tuple of two coordinate vectors"))
        x, y = where
    else
        table = Tables.columntable(where)
        cx, cy = cov.coordinates
        (hasproperty(table, cx) && hasproperty(table, cy)) ||
            throw(ArgumentError("the data have no coordinate columns `$cx` and `$cy` for the spatial covariate; " *
                                "set its `coordinates`"))
        x, y = Tables.getcolumn(table, cx), Tables.getcolumn(table, cy)
    end
    length(x) == length(y) || throw(DimensionMismatch("the coordinate vectors differ in length"))
    return (Float64[coalesce(v, NaN) for v in x], Float64[coalesce(v, NaN) for v in y])
end

# Each point's layer (inlabru's extract_layer): `layer` (one, or one per
# point), else the `selector` column of `where`, else the first layer.
function point_layers(cov::SpatialCovariate, where, n::Integer, layer, selector)
    if layer !== nothing
        selector === nothing || @warn "`layer` and `selector` are both given; `selector` is not used"
        given = layer isa AbstractVector ? layer : fill(layer, n)
    elseif selector !== nothing
        given = Tables.getcolumn(Tables.columntable(where), Symbol(selector))
    else
        given = fill(1, n)
    end
    length(given) == 1 && n != 1 && (given = fill(only(given), n))
    length(given) == n || throw(DimensionMismatch("$(length(given)) layers for $n points"))
    return [layer_index(cov, l) for l in given]
end

"""
    evaluate_spatial(covariate, where; layer = nothing, selector = nothing)

The values of a [`SpatialCovariate`](@ref) at the points `where`
(inlabru's `eval_spatial`).

* `where` is a table with the covariate's coordinate columns, an `n × 2`
  matrix, or a tuple of coordinate vectors.
* `layer` (a name or index, or one per point) selects the layer. Otherwise
  `selector` names a column of `where` that does; by default the first
  layer is used.

Values outside the raster or the polygons, and in missing cells, are
`missing`.
"""
function evaluate_spatial(cov::SpatialCovariate, where; layer = nothing, selector = nothing)
    x, y = spatial_coordinates(cov, where)
    layers = point_layers(cov, where, length(x), layer, selector)
    return [covariate_value(cov, x[i], y[i], layers[i]) for i in eachindex(x)]
end

"""
    fill_missing(raster, where, values; layer = nothing, selector = nothing)

`values` at the points `where` (as for [`evaluate_spatial`](@ref)), with each
missing value replaced by the value of the nearest centre of a non-missing
cell of the point's layer (inlabru's `bru_fill_missing`). Ties go to the
first such cell in terra's order (by rows from the top, left to right).
"""
function fill_missing(r::SpatialRaster, where, values::AbstractVector; layer = nothing, selector = nothing)
    x, y = spatial_coordinates(r, where)
    length(values) == length(x) || throw(DimensionMismatch("one value per point"))
    layers = point_layers(r, where, length(x), layer, selector)
    filled = collect(values)
    for k in unique(layers)
        cx, cy, cv = nonmissing_cells(r, k)
        isempty(cv) && throw(ArgumentError("all values of layer `$(r.names[k])` are missing; unable to fill missing values"))
        for i in eachindex(filled)
            (layers[i] == k && isabsent(filled[i])) || continue
            filled[i] = cv[argmin((cx .- x[i]) .^ 2 .+ (cy .- y[i]) .^ 2)]
        end
    end
    return identity.(filled)
end

# The centres and values of layer `k`'s non-missing cells, in terra's order.
function nonmissing_cells(r::SpatialRaster, k::Int)
    xmin, xmax, ymin, ymax = r.extent
    nx, ny = size(r.values, 1), size(r.values, 2)
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    cx, cy, cv = Float64[], Float64[], Any[]
    for j in ny:-1:1, i in 1:nx
        v = raster_value(r.values[i, j, k])
        ismissing(v) && continue
        push!(cx, xmin + (i - 0.5) * dx)
        push!(cy, ymin + (j - 0.5) * dy)
        push!(cv, v)
    end
    return cx, cy, identity.(cv)
end

# A spatial covariate as an input on `data`: its values at the rows'
# coordinates, in `layer` (one, or one per row) or each row's layer named by
# the column `selector`, by default in the layer named `label` if there is
# one (else the first), with missing raster values filled from the nearest
# cell of the row's layer (inlabru's bru_input).
function spatial_input(cov::SpatialCovariate, data, label; layer = nothing, selector = nothing)
    if layer === nothing && selector === nothing
        layer = label !== nothing && Symbol(label) in layer_names(cov) ? Symbol(label) : 1
    end
    values = evaluate_spatial(cov, data; layer, selector)
    if cov isa SpatialRaster && any(isabsent, values)
        @warn "The spatial covariate input$(label === nothing ? "" : " of `$label`") is missing at some points, " *
              "which take the value of the nearest cell that is not missing; complete covariates avoid this imputation."
        values = fill_missing(cov, data, values; layer, selector)
    end
    return values
end
