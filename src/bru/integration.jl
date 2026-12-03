# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Integration points for Poisson-process likelihoods: points and weights
# approximating ∫ f(s) ds over a domain, as fmesher's fm_int computes them.
# Docs: docs/src/guide/bru.md.

"""
    integration_points(domain; samplers = nothing, method = :stable, nsub = nothing, nsub1 = nothing,
                       nsub2 = nothing, numerics = ExactNumerics())

Integration points and weights over `domain` (fmesher's `fm_int`), as a
`DataFrame` with the domain's coordinate columns, `weight` and `block` (the
sampler each point integrates). `domain` pairs column names with a domain:

* `:x => mesh` for an [`IntervalMesh`](@ref): Simpson's rule on the knots
  and sampler ends (`method = :stable`), or `nsub` (default 30) midpoints per
  knot interval (`:direct`). Samplers are an interval `(a, b)`, a vector of
  intervals or a `k × 2` matrix of them (one block each), or a vector of
  points (unit weights). On a cyclic mesh, `:direct` also covers the knot
  interval that wraps round from the last knot to the first (as fmesher
  does with its fork's fix 005).
* `(:x, :y) => mesh` for a [`TriangleMesh`](@ref), with samplers:
  * [`Polygon`](@ref)s (or vertex matrices): each triangle is split into
    `(nsub + 1)²` equal parts (default `nsub = 9`), and the centroids of the
    parts inside the polygon are kept. On the whole mesh this is the lumped
    mass `∫ψᵢ`.
  * [`Polyline`](@ref)s: each segment is split where it crosses the mesh's
    edges (fmesher's `fm_split_lines`). Each piece gives one point at its
    midpoint, weighted by its length. Segments with an end outside the mesh
    are dropped.
  * points, as `(x, y)` tuples or [`MultiPoint`](@ref)s: the points
    themselves, with unit weights, whatever the method and even outside the
    mesh.

  `:stable` moves the weights of polygons and lines to the triangles'
  vertices by barycentric weights, so the points are mesh vertices;
  `:direct` keeps them. Samplers are one feature, a vector of features (one
  block each), or a table with a `geometry` column of features and an
  optional `weight` column. The weights then multiply each block's
  integration weights, as when inlabru integrates over a list of domains
  (fmesher's `fm_int_multi_sampler`). As in fmesher, features of different
  geometry types (polygons, single- and multi-part lines, points,
  multipoints) are integrated one type at a time, in order of first
  appearance, and keep their block numbers.
* `(:x, :y, :z) => mesh` for a [`SphereMesh`](@ref): as for a
  `TriangleMesh`, with the parts' centroids projected onto the sphere and
  weighted by the geodesic areas (under [`INLACompat`](@ref) in fmesher's
  arithmetic, with the C library's `pow` and `atan2`), and points as
  `(x, y, z)` tuples or `n × 3` [`MultiPoint`](@ref)s. A
  [`Polygon`](@ref) without a CRS is in longitude and latitude on the
  mesh's sphere (the port's rule: fmesher needs `sf`'s CRSs), and
  coordinates outside their range (longitudes in [-180, 360], latitudes in
  [-90, 90]) are an error, so that projected ones are not misread.
  [`Polyline`](@ref)s are in the mesh's coordinates (`n × 3`; two columns
  are longitude and latitude on its sphere, by the same rule) or in their
  CRS, transformed into the mesh's (geocentric) CRS; each piece between the
  mesh's edges gives a point in the middle of its arc, weighted by the
  arc's length on the mesh's sphere (as fmesher does with its fork's fixes
  008 and 037).
* `(:x, :y) => lattice` for a [`Lattice2D`](@ref) and `(:x, :y) => raster`
  for a [`SpatialRaster`](@ref), with the same samplers (see below).
* `:g => values` for a discrete domain: unit weights on `values`, or on the
  sampler's values that are in the domain.

The subdivisions of `:direct` integration are fmesher's `nsub1` for 1-D
domains (default 30) and `nsub2` for 2-D ones (default 9), separately for
each domain of a product; `nsub`, if given, sets both.

Samplers with a coordinate reference system ([`CRS`](@ref)) other than the
domain's are handled as fmesher handles `sf` samplers (with Proj.jl loaded):
the integration points are transformed into a polygon's CRS to test which
it contains (with s2's spherical rules for a geographic CRS), lines are
transformed into the domain's CRS before they are split, and the points of
a `MultiPoint` are transformed into the domain's CRS (fmesher keeps them in
their own CRS, which its `sf` output carries). Lines and points on a domain
without a CRS are taken to be in its coordinates, while a polygon with a
CRS needs a domain with one (as for `sf`).

Lattices and rasters are integrated by the port's own rules: fmesher
0.8.0.9005 does not integrate over them (its `fm_int` methods for
`fm_lattice_2d` and terra's `SpatRaster` stop with "not yet implemented").

* a [`Lattice2D`](@ref) with axes `x` and `y` (not a curvilinear lattice,
  nor one in map units) is integrated by its bilinear basis functions:
  `:stable` puts a quarter of each cell's area on each of its corners (the
  trapezoidal rule in each direction, exact for bilinear functions), and
  `:direct` splits each cell into `(nsub + 1)²` equal rectangles (default
  `nsub = 9`) whose centres it keeps. A polygon keeps the centres inside it,
  and `:stable` moves their weights to the corners of their cells by the
  bilinear basis. Lines are split where they cross the lattice's grid lines
  and clipped at its edges (on meshes, fmesher drops a segment with an end
  outside); each piece gives a point at its midpoint weighted by its length,
  moved to its cell's corners by `:stable`.
* a [`SpatialRaster`](@ref) (named by its `coordinates` when alone) is
  integrated at its cells' centres, each weighted by the cell's area, in
  terra's cell order (rows from the top, each from the left); cells missing
  in any layer are left out (terra's `as.points`). A polygon keeps
  the cells whose centres it contains. Lines are split at the cells' edges,
  and `:stable` moves each piece's length to the centre of its cell.

Points are as for meshes, with unit weights.

A mesh alone is named `:x` (1-D), `(:x, :y)` (2-D) or `(:x, :y, :z)` (on
a sphere), and so is a lattice (`(:x, :y)`). A vector of pairs
integrates over the product of the domains. `samplers` is then a vector of
`names => sampler` pairs, and of tables whose columns sample several domains
at once (fmesher's `fm_int_multi_sampler`): each row is a block, sampling a
2-D domain by its `geometry` column and other domains by the columns named
after them. The rows' samplers are crossed block by block, a `weight` column
scales each block, and other columns are copied to the points of their
block. Domains without a sampler are integrated whole. Products and their
blocks follow fmesher's `fm_cprod`, whose rows are sorted by block, even for
a single domain.
"""
function integration_points(domain::Pair; samplers = nothing, method::Symbol = :stable, nsub = nothing,
                            nsub1 = nothing, nsub2 = nothing, numerics::Numerics = ExactNumerics())
    method in (:stable, :direct) || throw(ArgumentError("method must be :stable or :direct, not :$method"))
    return domain_points(last(domain), first(domain), samplers, method, subdivisions(last(domain), nsub, nsub1, nsub2),
                         numerics)
end

# A domain's subdivisions: `nsub`, else fmesher's `nsub1` for a 1-D domain and
# `nsub2` for others (`nothing`: the domain's default).
subdivisions(::IntervalMesh, nsub, nsub1, nsub2) = something(nsub, nsub1, Some(nothing))
subdivisions(domain, nsub, nsub1, nsub2) = something(nsub, nsub2, Some(nothing))

integration_points(mesh::IntervalMesh; kwargs...) = integration_points(:x => mesh; kwargs...)
integration_points(mesh::TriangleMesh; kwargs...) = integration_points((:x, :y) => mesh; kwargs...)

function integration_points(domains::Union{AbstractVector, Tuple}; samplers = nothing, method::Symbol = :stable,
                            nsub = nothing, nsub1 = nothing, nsub2 = nothing, numerics::Numerics = ExactNumerics())
    sub = (; nsub, nsub1, nsub2)
    domains = collect(Pair, domains)
    isempty(domains) && throw(ArgumentError("no domains to integrate over"))
    # As fm_int.list: a part per sampler, in the samplers' order, then the
    # domains without a sampler.
    parts, sampled = DataFrame[], Int[]
    for s in sampler_list(samplers)
        if s isa Pair
            k = findfirst(d -> first(d) == first(s), domains)
            k === nothing && throw(ArgumentError("sampler for $(first(s)) matches no domain"))
            push!(parts, integration_points(domains[k]; samplers = last(s), method, sub..., numerics))
            push!(sampled, k)
        else
            ks, ips = multi_sampler_points(domains, s, method, sub, numerics)
            push!(parts, ips)
            append!(sampled, ks)
        end
    end
    for k in setdiff(eachindex(domains), sampled)
        push!(parts, integration_points(domains[k]; method, sub..., numerics))
    end
    # fm_cprod of a single domain keeps its block numbers but sorts by them.
    return length(parts) > 1 ? foldr(product_points, parts) : sort_blocks(only(parts))
end

sampler_list(::Nothing) = Any[]
sampler_list(s::Pair) = Any[s]
sampler_list(s::Tuple) = collect(Any, s)
sampler_list(s::AbstractVector) = Tables.istable(s) ? Any[s] : collect(Any, s)
sampler_list(s) = Tables.istable(s) ? Any[s] : throw(ArgumentError("unsupported samplers $(typeof(s))"))

# The column of a multi-domain sampler table that samples a domain.
sampler_column(name::Symbol) = name
sampler_column(::Tuple) = :geometry

# fmesher's fm_int_multi_sampler (see integration_points). Returns the
# sampled domains and their integration points.
function multi_sampler_points(domains, table, method, sub::NamedTuple, numerics)
    columns = Tables.columntable(table)
    sampled = Int[]
    for name in propertynames(columns)
        k = findfirst(d -> sampler_column(first(d)) === name, domains)
        k === nothing || push!(sampled, k)
    end
    isempty(sampled) &&
        throw(ArgumentError("a table of samplers needs a column named after a domain (`geometry` for a 2-D mesh)"))
    parts = [integration_points(domains[k]; samplers = collect(getproperty(columns, sampler_column(first(domains[k])))),
                                method, sub..., numerics) for k in sampled]
    ips = sort_blocks(foldr(blockwise_product, parts))
    hasproperty(columns, :weight) && (ips.weight .*= Float64.(collect(columns.weight))[ips.block])
    reserved = union([sampler_column(first(d)) for d in domains], [:weight, :block], propertynames(ips))
    for name in setdiff(propertynames(columns), reserved)
        ips[!, name] = collect(getproperty(columns, name))[ips.block]
    end
    return sampled, ips
end

"""
    blockwise_product(a, b)

The points of two domains sampled by the same rows of a sampler table
(fmesher's `fm_cprod` with `.blockwise = TRUE`): the pairs of points in the
same block, `a` varying fastest, with weights multiplied.
"""
function blockwise_product(a::DataFrame, b::DataFrame)
    rows = Dict{Int, Vector{Int}}()
    for (i, k) in enumerate(a.block)
        push!(get!(rows, k, Int[]), i)
    end
    ia, ib = Int[], Int[]
    for (j, k) in enumerate(b.block), i in get(rows, k, Int[])
        push!(ia, i)
        push!(ib, j)
    end
    return joined_points(a, ia, b, ib, b.block[ib])
end

sort_blocks(ips::DataFrame) = ips[sortperm(ips.block; alg = Base.Sort.DEFAULT_STABLE), :]

"""
    product_points(a, b)

The integration points of a product domain from those of its factors (fmesher's
`fm_cprod`): every pair of points, `a` varying fastest, with weights
multiplied. Blocks are numbered by the sorted pairs `(b.block, a.block)`,
and rows are stably sorted by block.
"""
function product_points(a::DataFrame, b::DataFrame)
    na, nb = size(a, 1), size(b, 1)
    ia, ib = repeat(1:na, nb), repeat(1:nb, inner = na)
    keys = collect(zip(b.block[ib], a.block[ia]))
    code = Dict(k => i for (i, k) in enumerate(sort(unique(keys))))
    return sort_blocks(joined_points(a, ia, b, ib, [code[k] for k in keys]))
end

# Rows `ia` of `a` alongside rows `ib` of `b`, with weights multiplied.
function joined_points(a::DataFrame, ia, b::DataFrame, ib, block)
    out = DataFrame()
    for name in setdiff(propertynames(a), (:weight, :block))
        out[!, name] = a[ia, name]
    end
    for name in setdiff(propertynames(b), (:weight, :block))
        out[!, name] = b[ib, name]
    end
    out.weight = b.weight[ib] .* a.weight[ia]
    out.block = block
    return out
end

function points_frame(names, coordinates, weight, block)
    names = names isa Symbol ? (names,) : Tuple(names)
    length(names) == length(coordinates) ||
        throw(ArgumentError("the domain has $(length(coordinates)) coordinates but $(length(names)) names"))
    out = DataFrame([n => c for (n, c) in zip(names, coordinates)])
    out.weight = Vector{Float64}(weight)
    out.block = Vector{Int}(block)
    return out
end

# Discrete domains: unit weights on the values (fm_int.numeric/character/factor).
function domain_points(values::AbstractVector, names, samplers, method, nsub, numerics)
    samplers === nothing && return points_frame(names, (collect(values),), ones(length(values)), ones(Int, length(values)))
    kept = [(v, b) for (b, v) in enumerate(samplers) if v in values]
    return points_frame(names, (first.(kept),), ones(length(kept)), last.(kept))
end

# 1-D meshes (fm_int.fm_mesh_1d).
function domain_points(mesh::IntervalMesh, names, samplers, method, nsub, numerics)
    nsub = something(nsub, 30)
    x, w, b = Float64[], Float64[], Int[]
    if samplers isa AbstractVector{<:Real}
        append!(x, samplers); append!(w, ones(length(samplers))); append!(b, eachindex(samplers))
    else
        for (block, interval) in enumerate(sampler_intervals(samplers, mesh))
            locs, weights = interval_points(mesh, interval, method, nsub, numerics)
            append!(x, locs); append!(w, weights); append!(b, fill(block, length(locs)))
        end
    end
    return points_frame(names, (x,), w, b)
end

sampler_intervals(::Nothing, mesh::IntervalMesh) = [mesh.interval]
sampler_intervals(s::Tuple{Real, Real}, ::IntervalMesh) = [Float64.(s)]
sampler_intervals(s::AbstractVector{<:Tuple}, ::IntervalMesh) = [Float64.(t) for t in s]
function sampler_intervals(s::AbstractMatrix{<:Real}, ::IntervalMesh)
    size(s, 2) == 2 || throw(DimensionMismatch("interval samplers are a k × 2 matrix"))
    return [(Float64(s[i, 1]), Float64(s[i, 2])) for i in axes(s, 1)]
end

# Simpson's rule (:stable) or midpoints (:direct) on one sampler interval.
function interval_points(mesh::IntervalMesh, (a, b), method, nsub, numerics)
    lo, hi = mesh.interval
    cyclic = iscyclic(mesh)
    if cyclic
        L = hi - lo
        if b - a >= L
            a, b = lo, hi
        else
            a = lo + mod(a - lo, L)
            b = a + mod(b - a, L)
            if b == a
                a, b = lo, hi
            elseif b > hi
                b = lo + mod(b - lo, L)
            end
        end
    elseif b <= a
        return Float64[], Float64[]
    end
    wraps = cyclic && a > b
    inside(t) = wraps ? (t < min(a, b) || t > max(a, b)) : (min(a, b) <= t <= max(a, b))
    if method === :stable
        ends = cyclic ? clamp.(vcat(mesh.knots, a, b, lo, hi), lo, hi) : vcat(lo, hi, mesh.knots, a, b)
        t = sort(unique(ends))
        mid = (t[2:end] .+ t[1:(end - 1)]) ./ 2
        wmid = [inside(m) ? t[k + 1] - t[k] : 0.0 for (k, m) in enumerate(mid)]
        wtrap = vcat(wmid ./ 2, 0.0) .+ vcat(0.0, wmid ./ 2)
        locs, weights = vcat(t, mid), vcat(wtrap ./ 3, wmid .* 2 ./ 3)
    else
        # nsub midpoints per knot interval; on a cyclic mesh, the interval
        # wrapping round from the last knot to the first too, its points taken
        # back into the interval (fmesher's fork's fix 005, under INLACompat
        # in its arithmetic: every point through `lo + (t - lo) %% L`).
        compat = numerics isa INLACompat
        wrap_end = compat ? mesh.knots[1] + (hi - lo) : cyclic_wrap_end(mesh)
        knots = cyclic ? vcat(mesh.knots, wrap_end) : mesh.knots
        u = [(k - 0.5) / nsub for k in 1:nsub]
        locs = [knots[k] * (1 - v) + knots[k + 1] * v for k in 1:(length(knots) - 1) for v in u]
        weights = [(knots[k + 1] - knots[k]) / nsub for k in 1:(length(knots) - 1) for _ in u]
        if cyclic
            locs = compat ? [lo + mod(t - lo, hi - lo) for t in locs] : [t > hi ? t - (hi - lo) : t for t in locs]
        end
        keep = inside.(locs)
        locs, weights = locs[keep], weights[keep]
    end
    keep = weights .> 0
    return locs[keep], weights[keep]
end

# 2-D meshes (fm_int.fm_mesh_2d).
function domain_points(mesh::TriangleMesh, names, samplers, method, nsub, numerics)
    samplers === nothing && return polygon_points(mesh, nothing, names, method, something(nsub, 9), numerics)
    return feature_points(mesh, names, samplers, method, nsub, numerics)
end

# The points of 2-D samplers on a space (a mesh, lattice or raster), one
# geometry type at a time as fmesher takes an sf GEOMETRY column
# (fm_int_mesh_2d.sfc_GEOMETRY), each block's weights scaled by its
# sampler's weight.
function feature_points(space, names, samplers, method, nsub, numerics)
    features, scale = sampler_features(samplers)
    isempty(features) && throw(ArgumentError("no samplers"))
    types = geometry_type.(features)
    parts = map(unique(types)) do type
        members = findall(==(type), types)
        ips = type_points(type, space, features[members], names, method, nsub, numerics)
        ips.block = members[ips.block]
        ips
    end
    ips = reduce(vcat, parts)
    all(isone, scale) || (ips.weight .*= scale[ips.block])
    return ips
end

# The sf geometry type of a sampler feature.
geometry_type(::Polygon) = :polygon
geometry_type(l::Polyline) = length(l.parts) == 1 ? :linestring : :multilinestring
geometry_type(::Union{NTuple{2, Float64}, NTuple{3, Float64}}) = :point
geometry_type(::MultiPoint) = :multipoint

function type_points(type, space, features, names, method, nsub, numerics)
    type === :polygon && return polygon_points(space, features, names, method, something(nsub, 9), numerics)
    type in (:point, :multipoint) && return point_points(space, features, names, numerics)
    return line_points(space, features, names, method, numerics)
end

# Point samplers (fm_int_mesh_2d.sfc_POINT and sfc_MULTIPOINT): as they
# are, a MultiPoint transformed into the space's CRS.
function point_points(space, features, names, numerics::Numerics)
    d = names isa Symbol ? 1 : length(names)
    target = crs(space)
    coordinates = map(features) do f
        f isa MultiPoint || return reshape(collect(Float64, f), 1, :)
        transform = f.crs !== nothing && target !== nothing && f.crs != target
        return transform ? transform_crs(f.coordinates, target; from = f.crs, numerics) : f.coordinates
    end
    all(c -> size(c, 2) == d, coordinates) ||
        throw(DimensionMismatch("point samplers on this domain need $d coordinates"))
    block = reduce(vcat, [fill(k, size(c, 1)) for (k, c) in enumerate(coordinates)])
    return points_frame(names, Tuple(reduce(vcat, [c[:, j] for c in coordinates]) for j in 1:d), ones(length(block)),
                        block)
end

# Polygon samplers, or the whole mesh (fm_int_mesh_2d_polygon).
function polygon_points(mesh::Union{TriangleMesh, SphereMesh}, polygons, names, method, nsub, numerics::Numerics)
    proto = proto_points(mesh, nsub, numerics)
    kept = findall(>(0), proto.weight)
    cache = Pair{CRS, Matrix{Float64}}[]
    blocks = polygons === nothing ? [kept] :
             [polygon_members(p, proto.loc, kept, mesh.crs, numerics, cache) for p in polygons]
    method === :direct && return block_rows(names, proto.loc, proto.weight, blocks)
    return vertex_projection(mesh, proto, blocks, names)
end

# The points (rows of `loc`) of each block, block by block.
function block_rows(names, loc, weight, blocks)
    rows = reduce(vcat, blocks)
    block = reduce(vcat, [fill(g, length(r)) for (g, r) in enumerate(blocks)])
    return points_frame(names, Tuple(loc[rows, c] for c in axes(loc, 2)), weight[rows], block)
end

"""
    sampler_features(samplers)

The features of 2-D samplers ([`Polygon`](@ref)s, vertex matrices taken as
polygons, [`Polyline`](@ref)s, `(x, y)` or `(x, y, z)` points or
[`MultiPoint`](@ref)s, or any GeoInterface geometry as these) and their
weights: one feature (other than a point), a vector of them, a table with a
`geometry` column and an optional `weight` column (a GeoDataFrames table's
CRS for geometries without their own), or a GeoInterface feature collection
(its features' `weight` properties).
"""
sampler_features(::Nothing) = (Any[], Float64[])
sampler_features(p::Union{Polygon, Polyline, MultiPoint}) = (Any[p], [1.0])
sampler_features(m::AbstractMatrix{<:Real}) = (Any[Polygon(m)], [1.0])
sampler_features(v::AbstractVector) = (Any[sampler_feature(f) for f in v], ones(length(v)))
function sampler_features(samplers)
    GeoInterface.isgeometry(samplers) && return (Any[sampler_feature(samplers)], [1.0])
    if GeoInterface.isfeaturecollection(samplers)
        features = collect(GeoInterface.getfeature(samplers))
        collection_crs = geometry_crs(samplers)
        return Any[sampler_feature(f; crs = collection_crs) for f in features], map(feature_weight, features)
    end
    # A table before a feature: GeoInterface takes a named tuple with a
    # `geometry` field for a feature, and named tuples of columns are tables.
    if !Tables.istable(samplers)
        GeoInterface.isfeature(samplers) && return (Any[sampler_feature(samplers)], [feature_weight(samplers)])
        throw(ArgumentError("unsupported samplers $(typeof(samplers))"))
    end
    columns = Tables.columntable(samplers)
    hasproperty(columns, :geometry) || throw(ArgumentError("a table of samplers needs a `geometry` column"))
    table_crs = geometry_crs(samplers)
    features = Any[sampler_feature(f; crs = table_crs) for f in columns.geometry]
    weights = hasproperty(columns, :weight) ? Float64.(collect(columns.weight)) : ones(length(features))
    return features, weights
end

sampler_feature(f::Union{Polygon, Polyline, MultiPoint}; crs = nothing) = f
sampler_feature(m::AbstractMatrix{<:Real}; crs = nothing) = Polygon(m)
sampler_feature((x, y)::Tuple{Real, Real}; crs = nothing) = (Float64(x), Float64(y))
sampler_feature((x, y, z)::Tuple{Real, Real, Real}; crs = nothing) = (Float64(x), Float64(y), Float64(z))
# A GeoInterface geometry or feature, in its CRS, else in `crs` (its table's).
function sampler_feature(f; crs = nothing)
    GeoInterface.isfeature(f) && (f = GeoInterface.geometry(f))
    GeoInterface.isgeometry(f) || throw(ArgumentError("unsupported sampler $(typeof(f))"))
    return native_geometry(f; crs = something(geometry_crs(f), crs, Some(nothing)))
end

# A GeoInterface feature's `weight` property, or 1.
function feature_weight(f)
    properties = GeoInterface.properties(f)
    return properties !== nothing && hasproperty(properties, :weight) ? Float64(properties.weight) : 1.0
end

"""
    line_points(mesh, lines, names, method, numerics)

fmesher's `fm_int_mesh_2d_lines`. The segments of each line (transformed
into the mesh's CRS) are split at the mesh's edges
([`split_at_edges`](@ref)), and each piece gives a point at its midpoint,
with weight its length, in the line's block. `:stable` then moves the
weights to the mesh vertices. Under [`INLACompat`](@ref) the lengths are R's
`x^0.5`, the C library's `pow`.
"""
function line_points(mesh::TriangleMesh, lines::AbstractVector, names, method, numerics::Numerics)
    segments, origin = Tuple{NTuple{2, Float64}, NTuple{2, Float64}}[], Int[]
    for (k, line) in enumerate(lines), part in line_parts(line, mesh.crs, numerics), i in 1:(size(part, 1) - 1)
        push!(segments, ((part[i, 1], part[i, 2]), (part[i + 1, 1], part[i + 1, 2])))
        push!(origin, k)
    end
    pieces = split_at_edges(mesh, segments; numerics)
    locator = PointLocator(mesh)
    # As R computes them: (sp + ep)/2, and rowSums((ep - sp)^2)^0.5.
    x = [(p.start[1] + p.finish[1]) / 2 for p in pieces]
    y = [(p.start[2] + p.finish[2]) / 2 for p in pieces]
    length_of(p) = (dx = p.finish[1] - p.start[1]; dy = p.finish[2] - p.start[2]; r_square_root(numerics, dx * dx + dy * dy))
    block = [origin[p.origin] for p in pieces]
    w = [length_of(p) for p in pieces]
    method === :direct && return points_frame(names, (x, y), w, block)
    found = [locate(locator, (x[i], y[i])) for i in eachindex(x)]
    inside = findall(!isnothing, found)
    # fm_bary's coordinates: clamped at zero and renormalised.
    bary = [(b = max.(last(found[i]), 0.0); b ./ sum(b)) for i in inside]
    proto = (; triangle = [first(found[i]) for i in inside], bary, weight = w[inside])
    blocks = [findall(==(g), block[inside]) for g in eachindex(lines)]
    return vertex_projection(mesh, proto, blocks, names)
end

# A line's parts in the CRS `target` (fmesher's fm_transform of the line's
# segments); as they are if either has none.
line_parts(line::Polyline, target, numerics) =
    line.crs === nothing || target === nothing || line.crs == target ? line.parts :
    [transform_crs(part, target; from = line.crs, numerics) for part in line.parts]

"""
    subdivision_grid(nsub)

The barycentric coordinates of the centroids of the `(nsub + 1)²` equal
parts of a triangle, as fmesher's `fm_int_mesh_2d_core` builds them: R's
`seq(1/3, 1/3 + nsub, length.out = nsub + 1) / (nsub + 1)` in both
directions (the first fastest), the points above the diagonal reflected.
"""
function subdivision_grid(nsub::Integer)
    n = nsub + 1
    from, to = 1 / 3, 1 / 3 + nsub
    s = n == 1 ? [from] : vcat(from, [from + k * ((to - from) / nsub) for k in 1:(nsub - 1)], to)
    b = s ./ n
    grid = NTuple{3, Float64}[]
    for j in 1:n, i in 1:n
        c1, c2 = b[i], b[j]
        c1 + c2 > 1 && ((c1, c2) = (1 - c2, 1 - c1))
        push!(grid, (1 - (c1 + c2), c1, c2))
    end
    return grid
end

"""
    proto_points(mesh, nsub, numerics)

The centroids of the `(nsub + 1)²` equal parts of every triangle (fmesher's
`fm_int_mesh_2d_core`): triangle, barycentric coordinates, location `loc`
(a row per point) and weight (the triangle's area over the number of
parts). On a [`SphereMesh`](@ref) the centroids are projected onto the
sphere and the areas are geodesic.
"""
function proto_points(mesh::TriangleMesh, nsub::Integer, ::Numerics)
    grid = subdivision_grid(nsub)
    V, T = mesh.vertices, mesh.triangles
    m = length(grid) * size(T, 1)
    triangle, bary = Vector{Int}(undef, m), Vector{NTuple{3, Float64}}(undef, m)
    loc, weight = Matrix{Float64}(undef, m, 2), Vector{Float64}(undef, m)
    k = 0
    for t in axes(T, 1)
        v = (T[t, 1], T[t, 2], T[t, 3])
        w = signed_area(V, v...) / length(grid)
        for g in grid
            k += 1
            triangle[k], bary[k], weight[k] = t, g, w
            for c in 1:2
                loc[k, c] = barycentric_point(g, V, v, c)
            end
        end
    end
    return (; triangle, bary, loc, weight)
end

# Coordinate c of the point with barycentric coordinates g in the triangle
# with vertices v, as the reference BLAS matrix product computes it.
barycentric_point(g, V, v, c) = fma(g[3], V[v[3], c], fma(g[2], V[v[2], c], g[1] * V[v[1], c]))

# Each point's weight split onto its triangle's vertices by its barycentric
# coordinates and summed by block and vertex (fmesher's fm_vertex_projection).
vertex_projection(mesh::Union{TriangleMesh, SphereMesh}, proto, blocks, names) =
    node_projection(mesh.vertices, i -> view(mesh.triangles, proto.triangle[i], :), proto.bary, proto.weight, blocks,
                    names, 3)

# Each point's weight split onto the `nslots` nodes `corners(i)` (rows of
# `V`) by its weights `bary[i]`, summed by block and node in fmesher's order
# (all first nodes, then all second, ...), the nodes sorted by block and
# number.
function node_projection(V::AbstractMatrix, corners, bary, weight, blocks, names, nslots::Integer)
    total = Dict{Tuple{Int, Int}, Float64}()
    for slot in 1:nslots, (g, rows) in enumerate(blocks), i in rows
        key = (g, corners(i)[slot])
        total[key] = get(total, key, 0.0) + weight[i] * bary[i][slot]
    end
    keys = sort(collect(Base.keys(total)))
    node = last.(keys)
    return points_frame(names, Tuple(V[node, c] for c in axes(V, 2)), [total[k] for k in keys], first.(keys))
end
