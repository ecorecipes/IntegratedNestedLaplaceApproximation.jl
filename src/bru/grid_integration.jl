# Integration points on lattices and rasters (integration_points): the
# port's own rules, as fmesher 0.8.0.9005 does not integrate over these (its
# fm_int.fm_lattice_2d and fm_int.SpatRaster stop with "not yet
# implemented"). Docs: docs/src/guide/bru.md.

integration_points(l::Lattice2D; kwargs...) = integration_points((:x, :y) => l; kwargs...)
integration_points(r::SpatialRaster; kwargs...) = integration_points(r.coordinates => r; kwargs...)

domain_names(::Lattice2D) = [:x, :y]
domain_names(r::SpatialRaster) = collect(r.coordinates)

function domain_points(space::Union{Lattice2D, SpatialRaster}, names, samplers, method, nsub, numerics)
    samplers === nothing && return polygon_points(space, nothing, names, method, something(nsub, 9), numerics)
    return feature_points(space, names, samplers, method, nsub, numerics)
end

# The axes of a lattice, for integration.
function lattice_axes(l::Lattice2D)
    isempty(l.x) && throw(ArgumentError("integration over a lattice needs its axes x and y, not a curvilinear lattice"))
    l.units === :default || throw(ArgumentError("integration over a lattice in map units is not supported"))
    return l.x, l.y
end

# The trapezoidal rule's weights on the points of an axis.
function trapezoid_weights(x::AbstractVector{Float64})
    n = length(x)
    return [((k < n ? x[k + 1] : x[k]) - (k > 1 ? x[k - 1] : x[k])) / 2 for k in 1:n]
end

"""
    cell_points(x, y, nsub)

The centres of the `(nsub + 1)²` equal rectangles of each cell of the grid
with axes `x` and `y` (cells and rectangles in order along `x` first): their
locations `loc`, weights (the rectangles' areas), and for each the lattice
points at its cell's corners (`corners`, with the first axis varying
fastest) and its bilinear basis weights on them (`bary`).
"""
function cell_points(x::AbstractVector{Float64}, y::AbstractVector{Float64}, nsub::Integer)
    nsub >= 0 || throw(ArgumentError("nsub must be non-negative"))
    n = nsub + 1
    u = [(a - 0.5) / n for a in 1:n]
    nx, ny = length(x), length(y)
    m = n^2 * (nx - 1) * (ny - 1)
    loc, weight = Matrix{Float64}(undef, m, 2), Vector{Float64}(undef, m)
    corners, bary = Vector{NTuple{4, Int}}(undef, m), Vector{NTuple{4, Float64}}(undef, m)
    k = 0
    for j in 1:(ny - 1), i in 1:(nx - 1)
        w = (x[i + 1] - x[i]) * (y[j + 1] - y[j]) / n^2
        node = i + (j - 1) * nx
        c = (node, node + 1, node + nx, node + nx + 1)
        for v in u, s in u
            k += 1
            loc[k, 1] = (1 - s) * x[i] + s * x[i + 1]
            loc[k, 2] = (1 - v) * y[j] + v * y[j + 1]
            weight[k], corners[k], bary[k] = w, c, bilinear_weights(s, v)
        end
    end
    return (; loc, weight, corners, bary)
end

bilinear_weights(s, v) = ((1 - s) * (1 - v), s * (1 - v), (1 - s) * v, s * v)

# Polygon samplers on a lattice, or the whole lattice: the centres of the
# cells' parts inside each polygon, or (:stable) their weights moved to the
# corners of their cells by the bilinear basis. On the whole lattice, that is
# a quarter of each cell's area on each corner.
function polygon_points(l::Lattice2D, polygons, names, method, nsub, numerics::Numerics)
    x, y = lattice_axes(l)
    if polygons === nothing && method === :stable
        wx, wy = trapezoid_weights(x), trapezoid_weights(y)
        weight = [wx[i] * wy[j] for j in eachindex(y) for i in eachindex(x)]
        return points_frame(names, (l.loc[:, 1], l.loc[:, 2]), weight, ones(Int, length(weight)))
    end
    proto = cell_points(x, y, nsub)
    rows = collect(axes(proto.loc, 1))
    cache = Pair{CRS, Matrix{Float64}}[]
    blocks = polygons === nothing ? [rows] :
             [polygon_members(p, proto.loc, rows, l.crs, numerics, cache) for p in polygons]
    method === :direct && return block_rows(names, proto.loc, proto.weight, blocks)
    return node_projection(l.loc, i -> proto.corners[i], proto.bary, proto.weight, blocks, names, 4)
end

# Line samplers on a lattice: pieces between its grid lines, at their
# midpoints weighted by their lengths, or (:stable) moved to the corners of
# their cells by the bilinear basis.
function line_points(l::Lattice2D, lines::AbstractVector, names, method, numerics::Numerics)
    x, y = lattice_axes(l)
    pieces = grid_line_pieces(x, y, lines, l.crs, numerics)
    loc = [p.mid[c] for p in pieces, c in 1:2]
    weight = [p.length for p in pieces]
    blocks = [findall(p -> p.origin == g, pieces) for g in eachindex(lines)]
    method === :direct && return block_rows(names, loc, weight, blocks)
    nx = length(x)
    corners(k) = (node = pieces[k].cell[1] + (pieces[k].cell[2] - 1) * nx; (node, node + 1, node + nx, node + nx + 1))
    bary = map(pieces) do p
        i, j = p.cell
        bilinear_weights((p.mid[1] - x[i]) / (x[i + 1] - x[i]), (p.mid[2] - y[j]) / (y[j + 1] - y[j]))
    end
    return node_projection(l.loc, corners, bary, weight, blocks, names, 4)
end

"""
    grid_line_pieces(x, y, lines, crs, numerics)

The pieces of the segments of `lines` (transformed into the CRS `crs`)
between the grid lines with coordinates `x` and `y`, within the grid: for
each, its line (`origin`), midpoint, length, and the cell `(i, j)` that
contains it, between `x[i]` and `x[i + 1]` and `y[j]` and `y[j + 1]`.
"""
function grid_line_pieces(x, y, lines, target, numerics)
    pieces = NamedTuple{(:origin, :mid, :length, :cell), Tuple{Int, NTuple{2, Float64}, Float64, NTuple{2, Int}}}[]
    for (k, line) in enumerate(lines), part in line_parts(line, target, numerics), r in 1:(size(part, 1) - 1)
        a, b = (part[r, 1], part[r, 2]), (part[r + 1, 1], part[r + 1, 2])
        t = [0.0, 1.0]
        for (c, grid) in ((1, x), (2, y))
            d = b[c] - a[c]
            d == 0 && continue
            append!(t, filter(s -> 0 < s < 1, [(g - a[c]) / d for g in grid]))
        end
        sort!(unique!(t))
        at(s) = s == 1 ? b : (a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2]))
        for q in 1:(length(t) - 1)
            p0, p1 = at(t[q]), at(t[q + 1])
            mid = ((p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2)
            i, j = grid_cell(x, mid[1]), grid_cell(y, mid[2])
            (i === nothing || j === nothing) && continue
            push!(pieces, (origin = k, mid = mid, length = hypot(p1[1] - p0[1], p1[2] - p0[2]), cell = (i, j)))
        end
    end
    return pieces
end

# The interval of the sorted axis `x` containing `v` (the last one taking
# its upper end), or nothing outside the axis.
function grid_cell(x, v)
    (x[1] <= v <= x[end]) || return nothing
    return min(searchsortedlast(x, v), length(x) - 1)
end

# A raster's cells: their numbers of cells along x and y, the grid of their
# edges, and whether each is present (not missing in any layer, as terra's
# as.points keeps cells).
function raster_cells(r::SpatialRaster)
    nx, ny = size(r.values, 1), size(r.values, 2)
    xmin, xmax, ymin, ymax = r.extent
    edges = (collect(range(xmin, xmax; length = nx + 1)), collect(range(ymin, ymax; length = ny + 1)))
    present = [all(k -> !ismissing(raster_value(r.values[i, j, k])), axes(r.values, 3)) for i in 1:nx, j in 1:ny]
    return nx, ny, edges, present
end

# The centres of a raster's cells (as nonmissing_cells puts them) in terra's
# order (rows from the top, each from the left), as (i, j) indices.
function raster_centres(r::SpatialRaster)
    nx, ny, _, present = raster_cells(r)
    xmin, xmax, ymin, ymax = r.extent
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    cells = [(i, j) for j in ny:-1:1 for i in 1:nx if present[i, j]]
    loc = [c == 1 ? xmin + (cell[1] - 0.5) * dx : ymin + (cell[2] - 0.5) * dy for cell in cells, c in 1:2]
    return cells, loc, dx * dy
end

# Polygon samplers on a raster, or the whole raster: the centres of its
# cells (those inside each polygon), weighted by the cells' area.
function polygon_points(r::SpatialRaster, polygons, names, method, nsub, numerics::Numerics)
    _, loc, area = raster_centres(r)
    rows = collect(axes(loc, 1))
    cache = Pair{CRS, Matrix{Float64}}[]
    blocks = polygons === nothing ? [rows] : [polygon_members(p, loc, rows, nothing, numerics, cache) for p in polygons]
    return block_rows(names, loc, fill(area, length(rows)), blocks)
end

# Line samplers on a raster: pieces between the cells' edges in the cells
# present, at their midpoints weighted by their lengths, or (:stable) with
# each piece's length moved to the centre of its cell.
function line_points(r::SpatialRaster, lines::AbstractVector, names, method, numerics::Numerics)
    _, _, edges, present = raster_cells(r)
    pieces = filter(p -> present[p.cell...], grid_line_pieces(edges..., lines, nothing, numerics))
    blocks = [findall(p -> p.origin == g, pieces) for g in eachindex(lines)]
    weight = [p.length for p in pieces]
    if method === :direct
        return block_rows(names, [p.mid[c] for p in pieces, c in 1:2], weight, blocks)
    end
    cells, loc, _ = raster_centres(r)
    number = Dict(cell => k for (k, cell) in enumerate(cells))
    return node_projection(loc, k -> (number[pieces[k].cell],), fill((1.0,), length(pieces)), weight, blocks, names, 1)
end
