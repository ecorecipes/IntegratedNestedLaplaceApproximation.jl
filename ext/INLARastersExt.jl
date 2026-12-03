# Rasters.jl's rasters for the package's spatial code: pixel grids as rasters
# (fmesher's fm_pixels(format = "terra")), and Rasters.jl rasters and stacks
# as SpatialRasters (terra's SpatRaster): integration domains and spatial
# covariates. Rasters.jl is MIT-licensed. Docs: docs/src/guide/inlabru_coverage.md.
module INLARastersExt

using Rasters: Rasters, Raster, X, Y, Band, AbstractRaster, AbstractRasterStack, dims, lookup, missingval
using IntegratedNestedLaplaceApproximation: IntegratedNestedLaplaceApproximation as INLA

const Lookups = Rasters.Lookups

# A lookup's cell edges (min, max) along increasing values: an interval
# lookup's bounds, or regularly spaced points' with half a step on each side.
function cell_extent(l)
    Lookups.sampling(l) isa Lookups.Intervals && return Lookups.bounds(l)
    v = collect(Float64, l)
    length(v) >= 2 || throw(ArgumentError("a raster of points needs two or more cells along each axis"))
    d = (v[end] - v[1]) / (length(v) - 1)
    all(k -> isapprox(v[k + 1] - v[k], d; rtol = 1.0e-8), 1:(length(v) - 1)) ||
        throw(ArgumentError("a raster's cells must be equally spaced"))
    return (v[1] - d / 2, v[end] + d / 2)
end

# The cells' values (along increasing x and y), with the raster's missing
# value as `missing`.
function cell_values(r::AbstractRaster)
    mv = missingval(r)
    return map(v -> v === missing || (mv !== nothing && isequal(v, mv)) ? missing : v, Array(r))
end

function INLA.SpatialRaster(r::AbstractRaster; names = nothing, coordinates = (:x, :y))
    others = Rasters.otherdims(r, (X, Y))
    (Rasters.hasdim(r, X) && Rasters.hasdim(r, Y) && length(others) <= 1) ||
        throw(ArgumentError("a raster needs X and Y dimensions, and at most one more (its layers)"))
    r = Rasters.reorder(permutedims(r, (X, Y, others...)), X => Lookups.ForwardOrdered(), Y => Lookups.ForwardOrdered())
    # A single layer keeps the raster's name; bands are layer1, layer2, ...
    layer = Rasters.name(r)
    default = isempty(others) && layer isa Symbol && layer != Symbol("") ? [layer] : nothing
    extent = (cell_extent(lookup(r, X))..., cell_extent(lookup(r, Y))...)
    return INLA.SpatialRaster(cell_values(r), extent; names = something(names, Some(default)), coordinates)
end

function INLA.SpatialRaster(s::AbstractRasterStack; names = collect(Symbol, keys(s)), coordinates = (:x, :y))
    layers = [INLA.SpatialRaster(s[k]) for k in keys(s)]
    values = cat((l.values for l in layers)...; dims = 3)
    return INLA.SpatialRaster(values, first(layers).extent; names, coordinates)
end

const AnyRaster = Union{AbstractRaster, AbstractRasterStack}

INLA.integration_points(r::AnyRaster; kwargs...) = INLA.integration_points(INLA.SpatialRaster(r); kwargs...)
INLA.domain_points(r::AnyRaster, names, samplers, method, nsub, numerics) =
    INLA.domain_points(INLA.SpatialRaster(r), names, samplers, method, nsub, numerics)
INLA.evaluate_spatial(r::AnyRaster, where; kwargs...) = INLA.evaluate_spatial(INLA.SpatialRaster(r), where; kwargs...)
INLA.fill_missing(r::AnyRaster, where, values::AbstractVector; kwargs...) =
    INLA.fill_missing(INLA.SpatialRaster(r), where, values; kwargs...)

# fm_pixels(format = "terra"): the pixels kept as `true` on the grid of their
# bounding box (as sp's SpatialPixels makes it), the others missing, rows of
# cells from the top as terra's.
function INLA.pixel_raster(lattice::INLA.Lattice2D, keep::AbstractVector{Bool}, crs)
    nx, ny = lattice.dims
    K = reshape(keep, nx, ny)
    any(K) || throw(ArgumentError("no pixels to make a raster of"))
    xs = findall(vec(any(K; dims = 2)))
    ys = findall(vec(any(K; dims = 1)))
    i, j = first(xs):last(xs), first(ys):last(ys)
    x, y = lattice.x[i], lattice.y[j]
    dx = length(x) > 1 ? (x[end] - x[1]) / (length(x) - 1) : (lattice.x[end] - lattice.x[1]) / max(1, nx - 1)
    dy = length(y) > 1 ? (y[end] - y[1]) / (length(y) - 1) : (lattice.y[end] - lattice.y[1]) / max(1, ny - 1)
    values = Union{Missing, Bool}[K[a, b] ? true : missing for a in i, b in reverse(j)]
    sampled(v, d, order) = Lookups.Sampled(v; order, span = Lookups.Regular(d), sampling = Lookups.Intervals(Lookups.Center()))
    axes = (X(sampled(x, dx, Lookups.ForwardOrdered())), Y(sampled(reverse(y), -dy, Lookups.ReverseOrdered())))
    geo = crs === nothing ? nothing : INLA.wkt2_format(crs)
    return Raster(values, axes; name = :mask, missingval = missing, crs = geo)
end

function __init__()
    INLA.RASTERS_LOADED[] = true
    return nothing
end

end
