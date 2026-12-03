# inlabru's spatial cross-validation partitions: the cells of a grid over the
# samplers' non-convex hull in a chessboard pattern (cv_partition, terra's
# grid and its polygons), and hexagons grouped by column (cv_hex, sf's
# hexagonal grid), cut to the samplers. Docs: docs/src/guide/bru.md.

"""
    cv_partition(samplers; nrows = nothing, ncols = nothing, resolution = nothing, chess = true,
                 numerics = ExactNumerics(), kwargs...)

A grid partition of a region for spatial cross-validation (inlabru's
experimental `cv_partition`). The grid covers the bounding box of the
samplers' non-convex hull ([`nonconvex_hull`](@ref) with `numerics` and
`kwargs`, as `convex`, by default `-0.15`), with cells of about
`resolution` (one value or `(x, y)`: the box's width over it, rounded, gives
the columns, as terra lays the grid out), or else `nrows × ncols` cells,
each of `nrows` and `ncols` not given being 10, terra's default. This is
inlabru with the fix of its fork `ecorecipes/inlabru` (fix 019), which
passes terra only the grid arguments given: official inlabru fails unless
given `nrows` and `ncols` together, or `resolution` alone. Each cell is cut
to each sampler.

With `chess`, the cells are coloured as a chessboard, the top-left cell
white (terra's `init(grid, "chess")`), and the result is `(white, black)`:
two `DataFrame`s with the columns `chess` (1 for white, 0 for black) and
`geometry`, one row per cell and sampler that overlap, by sampler and then
by cell (each colour's cells by rows from the top, left to right), as
inlabru's. Without `chess` it is one `DataFrame` with the `geometry`, by
cell and then by sampler (in the order of GEOS's spatial index of the
samplers, as terra's `intersect` orders them). Each row can serve as a
block of samplers for a fold (see [`integration_points`](@ref)).

`samplers` are polygons: a [`Polygon`](@ref), a GeoInterface polygon or
multipolygon, a vector of them or a table with a `geometry` column. The cut
cells are [`Polygon`](@ref)s in the samplers' CRS, with the rings of sf's
(see [`grid_cells_cut`](@ref IntegratedNestedLaplaceApproximation.grid_cells_cut)).
Under [`INLACompat`](@ref) with INLACompatGPL loaded the grid is inlabru's
bit for bit, as the hull is fmesher's.
"""
function cv_partition(samplers; nrows = nothing, ncols = nothing, resolution = nothing, chess::Bool = true,
                      numerics::Numerics = ExactNumerics(), kwargs...)
    resolution === nothing || all(>(0), resolution) || throw(ArgumentError("the resolution must be positive"))
    polygons = sampler_polygons(samplers)
    xmin, xmax, ymin, ymax = hull_extent(polygons, numerics; kwargs...)
    if resolution === nothing
        # terra's default grid, 10 × 10, for the arguments not given.
        nr, nc = Int(something(nrows, 10)), Int(something(ncols, 10))
    else
        # terra ignores nrows and ncols given with a resolution.
        rx, ry = resolution isa Real ? (resolution, resolution) : resolution
        nc = max(1, round(Int, (xmax - xmin) / rx, RoundNearestTiesAway))
        nr = max(1, round(Int, (ymax - ymin) / ry, RoundNearestTiesAway))
    end
    (nr >= 1 && nc >= 1) || throw(ArgumentError("a grid has at least one row and one column"))
    cells, colours = partition_cells(xmin, xmax, ymin, ymax, nr, nc; chess)
    pieces = grid_cells_cut(cells, polygons; by_sampler = chess)
    chess || return DataFrame(geometry = [p for (_, _, p) in pieces])
    piece_colours = [colours[i] for (i, _, _) in pieces]
    table(value) = DataFrame(chess = fill(value, count(==(value), piece_colours)),
                             geometry = [p for ((_, _, p), v) in zip(pieces, piece_colours) if v == value])
    return (white = table(1), black = table(0))
end

"""
    partition_cells(xmin, xmax, ymin, ymax, nrows, ncols; chess)

The cells of [`cv_partition`](@ref)'s grid over a box, as `4 × 2` vertex
matrices, as terra makes their polygons. With `chess`: the black cells
(colour 0), then the white (1, the top-left cell's), each by rows from the
top, left to right, their corners by fused products from the box's
top-left corner and listed from a cell's top-left corner (down, right,
up), and their colours. Without: the cells by rows, each one's sides at
half a cell from its centre (neighbours' sides can differ by a unit in the
last place), listed from its bottom-left corner (up, right, down), and
`nothing`.
"""
function partition_cells(xmin::Float64, xmax::Float64, ymin::Float64, ymax::Float64, nr::Integer, nc::Integer;
                         chess::Bool)
    dx, dy = (xmax - xmin) / nc, (ymax - ymin) / nr
    cells = [(r, c) for r in 1:nr for c in 1:nc]
    if !chess
        boxes = map(cells) do (r, c)
            cx, cy = fma(c - 0.5, dx, xmin), fma(-(r - 0.5), dy, ymax)
            [cx - dx / 2 cy - dy / 2; cx - dx / 2 cy + dy / 2; cx + dx / 2 cy + dy / 2; cx + dx / 2 cy - dy / 2]
        end
        return boxes, nothing
    end
    xs, ys = [fma(k, dx, xmin) for k in 0:nc], [fma(j, -dy, ymax) for j in 0:nr]
    colour(r, c) = iseven(r + c) ? 1 : 0
    order = vcat([k for (k, (r, c)) in enumerate(cells) if colour(r, c) == 0],
                 [k for (k, (r, c)) in enumerate(cells) if colour(r, c) == 1])
    boxes = map(order) do k
        r, c = cells[k]
        [xs[c] ys[r]; xs[c] ys[r + 1]; xs[c + 1] ys[r + 1]; xs[c + 1] ys[r]]
    end
    return boxes, [colour(cells[k]...) for k in order]
end

"""
    cv_hex(samplers; cellsize = 0.5, n_group = 3, numerics = ExactNumerics(), kwargs...)

Hexagonal cells for spatial cross-validation (inlabru's experimental
`cv_hex`): sf's hexagonal grid (`st_make_grid(..., square = FALSE)`:
hexagons with a vertex up, `cellsize` across their parallel sides) over the
bounding box of the samplers' non-convex hull ([`nonconvex_hull`](@ref) with
`convex = -0.01`, `numerics` and `kwargs`), grouped by column, the groups
`1, …, n_group` in turn from the left, each hexagon cut to each sampler: a
`DataFrame` with the columns `group` and `geometry` ([`Polygon`](@ref)s),
one row per hexagon and sampler that overlap, by sampler and then by
hexagon (by columns from the left, upwards), as inlabru's. `samplers` are
as for [`cv_partition`](@ref), and under [`INLACompat`](@ref) with
INLACompatGPL loaded the hexagons are inlabru's bit for bit.
"""
function cv_hex(samplers; cellsize::Real = 0.5, n_group::Integer = 3, numerics::Numerics = ExactNumerics(), kwargs...)
    n_group >= 1 || throw(ArgumentError("n_group must be at least 1"))
    polygons = sampler_polygons(samplers)
    xmin, xmax, ymin, ymax = hull_extent(polygons, numerics; convex = -0.01, kwargs...)
    hexagons, columns = hexagon_grid(xmin, xmax, ymin, ymax, Float64(cellsize))
    groups = column_groups(columns, n_group)
    pieces = grid_cells_cut(hexagons, polygons; by_sampler = true)
    return DataFrame(group = [groups[i] for (i, _, _) in pieces], geometry = [p for (_, _, p) in pieces])
end

# The groups 1, …, n_group in turn of the columns (their x), from the left.
function column_groups(columns::AbstractVector{<:Real}, n_group::Integer)
    ranks = Dict(c => k for (k, c) in enumerate(sort(unique(columns))))
    return [mod(ranks[c] - 1, n_group) + 1 for c in columns]
end

# The samplers as polygons.
function sampler_polygons(samplers)
    features = first(sampler_features(samplers))
    isempty(features) && throw(ArgumentError("no samplers"))
    all(f -> f isa Polygon, features) || throw(ArgumentError("the samplers of a partition are polygons"))
    return Vector{Polygon}(features)
end

# The bounding box (xmin, xmax, ymin, ymax) of the polygons' non-convex hull.
function hull_extent(polygons::Vector{Polygon}, numerics::Numerics; kwargs...)
    hull = nonconvex_hull(length(polygons) == 1 ? only(polygons) : polygons; numerics, kwargs...)
    (xmin, xmax), (ymin, ymax) = extrema(view(hull.loc, :, 1)), extrema(view(hull.loc, :, 2))
    return xmin, xmax, ymin, ymax
end

"""
    hexagon_grid(xmin, xmax, ymin, ymax, cellsize)

sf's hexagonal grid over a box (`make_hex_grid` with a vertex up, as
`st_make_grid(..., square = FALSE)` makes it): the hexagons as `6 × 2`
vertex matrices, in sf's order and with its arithmetic, and the `x` of each
one's centre, which picks its column.
"""
function hexagon_grid(xmin::Float64, xmax::Float64, ymin::Float64, ymax::Float64, cellsize::Float64)
    # sf lays out flat-topped hexagons with the axes swapped: along u (= y)
    # steps of dx, rows v (= x) dy apart, every other one shifted by dx/2.
    dx = cellsize / sqrt(3)
    dy = sqrt(3) * dx / 2
    u0 = r_seq_by(ymin - dx, ymax + 2 * dx, dx)
    v0 = r_seq_by(xmin - 2 * dy, xmax + 2 * dy, dy)
    nu, nv = length(u0), length(v0)
    lattice(i, j) = (isodd(j) ? u0[i] : u0[i] + dx / 2, v0[j])          # (u, v) of point i of row j
    pattern = ((-2, 0), (-1, -1), (1, -1), (2, 0), (1, 1), (-1, 1))
    xi_max = 2 * nu
    hexagons, columns = Matrix{Float64}[], Float64[]
    for j in 2:(nv - 1), i in 1:nu
        xi = isodd(j) ? 2i - 1 : 2i
        (xi >= 3 && xi <= xi_max - 2 && xi % 3 == 0) || continue
        H = Matrix{Float64}(undef, 6, 2)
        for (k, (a, b)) in enumerate(pattern)
            u, v = lattice((xi + a - 1) ÷ 2 + 1, j + b)
            H[k, 1], H[k, 2] = v, u
        end
        push!(hexagons, H)
        push!(columns, v0[j])
    end
    return hexagons, columns
end

"""
    grid_cells_cut(cells, polygons; by_sampler)

The convex cells (`k × 2` vertex matrices, counter-clockwise or clockwise)
cut to each polygon: `(cell, polygon, piece)` for each pair that overlap,
by polygon and then by cell (`by_sampler`, sf's `st_intersection`) or by
cell and then by polygon in the order of GEOS's STR tree of them (terra's
`intersect`; see [`str_tree_order`](@ref IntegratedNestedLaplaceApproximation.str_tree_order)).
The parts of the polygon's rings inside a cell are linked along the cell's
sides (Weiler and Atherton's algorithm, as the cell is convex), with exact
orientation tests and the points where the rings cross the cell's sides
rounded from their exact values, as GEOS's overlay computes them (in
double-double arithmetic): a piece has the rings of GEOS's, bit for bit
but for their order, first points and orientation (outer rings
counter-clockwise, holes clockwise here). Where a ring has a vertex on a
cell's side or passes through its corner, each ring is cut on its own
instead (Sutherland and Hodgman's algorithm): the region is the same by the
even-odd rule, but a ring can run along a side and back where GEOS splits
it in two. Pieces without area (cells that only touch a polygon) are left
out, where GEOS gives points or lines.
"""
function grid_cells_cut(cells::AbstractVector{<:AbstractMatrix}, polygons::Vector{Polygon}; by_sampler::Bool)
    rings = [oriented_rings(p) for p in polygons]
    windows = [counterclockwise_window(C) for C in cells]
    boxes = [box_of(C) for C in cells]
    ring_boxes = [[box_of(r) for r in rs] for rs in rings]
    function piece(i, j)
        near = [r for (r, b) in zip(rings[j], ring_boxes[j]) if overlaps(boxes[i], b)]
        isempty(near) && return nothing
        cut = clip_polygon_convex(near, windows[i], boxes[i])
        (isempty(cut) || sum(ring_area2, cut) <= 0) && return nothing
        return Polygon(cut; crs = polygons[j].crs)
    end
    out = Tuple{Int, Int, Polygon}[]
    polygon_order = by_sampler ? collect(eachindex(polygons)) :
                    str_tree_order([box_of(reduce(vcat, p.rings)) for p in polygons])
    pairs = by_sampler ? ((i, j) for j in polygon_order for i in eachindex(cells)) :
            ((i, j) for i in eachindex(cells) for j in polygon_order)
    for (i, j) in pairs
        p = piece(i, j)
        p === nothing || push!(out, (i, j, p))
    end
    return out
end

"""
    str_tree_order(boxes; capacity = 10)

The order in which a query of GEOS's STR tree (`TemplateSTRtree`, as
`GEOSSTRtree_create(capacity)` builds it) visits items with these bounding
boxes (`(xmin, xmax, ymin, ymax)`): the tree's leaves in order, each level
packed from the one below in `⌈√⌈n/capacity⌉⌉` slices by the centres' `x`,
then in nodes of `capacity` by their `y` within each slice. GEOS sorts with
`std::sort`, which orders ties as it may; here they keep their order.
"""
function str_tree_order(boxes::AbstractVector; capacity::Integer = 10)
    isempty(boxes) && return Int[]
    nodes = [(box, [i]) for (i, box) in enumerate(boxes)]
    while length(nodes) > 1
        n = length(nodes)
        slices = ceil(Int, sqrt(ceil(n / capacity)))
        per_slice = ceil(Int, n / slices)
        sort!(nodes; by = node -> node[1][1] + node[1][2])
        parents = similar(nodes, 0)
        for s in 1:slices
            slice = sort(nodes[min(n + 1, (s - 1) * per_slice + 1):min(n, s * per_slice)];
                         by = node -> node[1][3] + node[1][4])
            for chunk in Iterators.partition(slice, capacity)
                bounds = (minimum(c[1][1] for c in chunk), maximum(c[1][2] for c in chunk),
                          minimum(c[1][3] for c in chunk), maximum(c[1][4] for c in chunk))
                push!(parents, (bounds, reduce(vcat, (c[2] for c in chunk))))
            end
        end
        nodes = parents
    end
    return only(nodes)[2]
end

# The bounding box (xmin, xmax, ymin, ymax) of a vertex matrix, and whether two overlap.
box_of(M::AbstractMatrix) = (extrema(view(M, :, 1))..., extrema(view(M, :, 2))...)
overlaps((ax0, ax1, ay0, ay1), (bx0, bx1, by0, by1)) = ax0 <= bx1 && bx0 <= ax1 && ay0 <= by1 && by0 <= ay1

# A polygon's rings with its outer rings counter-clockwise and its holes
# clockwise (by the even-odd rule: a ring inside an odd number of others is
# a hole), so that the region lies on the left of every ring.
function oriented_rings(p::Polygon)
    rings = [open_ring(r) for r in p.rings if size(open_ring(r), 1) >= 3]
    return map(eachindex(rings)) do k
        point = (rings[k][1, 1], rings[k][1, 2])
        depth = count(l -> l != k && polygon_location(point, Polygon([rings[l]])) === :inside, eachindex(rings))
        hole = isodd(depth)
        (ring_area2(rings[k]) > 0) == !hole ? rings[k] : rings[k][end:-1:1, :]
    end
end

# A ring without its closing point.
open_ring(r::AbstractMatrix) =
    size(r, 1) > 1 && r[1, 1] == r[end, 1] && r[1, 2] == r[end, 2] ? Matrix{Float64}(r[1:(end - 1), :]) : Matrix{Float64}(r)

counterclockwise_window(C::AbstractMatrix) = ring_area2(C) < 0 ? Matrix{Float64}(C[end:-1:1, :]) : Matrix{Float64}(C)

# The rings of a region (on their left: see oriented_rings) cut to the
# convex counter-clockwise window W: Weiler and Atherton's, or ring by ring
# in degenerate positions.
function clip_polygon_convex(rings::Vector{Matrix{Float64}}, W::Matrix{Float64}, box = box_of(W))
    cut = convex_overlay(rings, W, box)
    cut === nothing || return cut
    out = Matrix{Float64}[]
    for r in rings
        R = clip_ring_convex(r, W)
        size(R, 1) >= 3 && ring_area2(R) != 0 && push!(out, R)
    end
    return out
end

# Weiler and Atherton's intersection of the region with the convex
# counter-clockwise window W: the rings' parts inside W, each from where it
# enters W to where it leaves, linked along W's sides counter-clockwise
# (with W's corners on the way), the rings inside W as they are, and W
# itself if no ring crosses its sides and it lies in the region; `nothing`
# where a ring has a vertex on W's sides or passes through a corner of W.
function convex_overlay(rings::Vector{Matrix{Float64}}, W::Matrix{Float64}, box = box_of(W))
    k = size(W, 1)
    corners = [(W[e, 1], W[e, 2]) for e in 1:k]
    sides = [(corners[e], corners[e == k ? 1 : e + 1]) for e in 1:k]
    x0, x1, y0, y1 = box
    # 1 inside W, 0 on its sides, -1 outside.
    function location(v)
        x0 <= v[1] <= x1 && y0 <= v[2] <= y1 || return -1
        loc = 1
        for (a, b) in sides
            o = orientation(a, b, v)
            o < 0 && return -1
            o == 0 && (loc = 0)
        end
        return loc
    end
    # The crossings of the rings with W's sides: side, position along it,
    # point, whether the ring enters W there, and its part of a ring.
    side, position, entry, part = Int[], Rational{BigInt}[], Bool[], Int[]
    parts = Vector{NTuple{2, Float64}}[]
    inner = Matrix{Float64}[]
    for r in rings
        m = size(r, 1)
        pts = [(r[i, 1], r[i, 2]) for i in 1:m]
        locs = map(location, pts)
        any(iszero, locs) && return nothing
        events = Tuple{Int, NTuple{2, Float64}}[]          # (0, vertex) or (crossing, point)
        for i in 1:m
            p, q = pts[i], pts[i == m ? 1 : i + 1]
            locs[i] == 1 && push!(events, (0, p))
            overlaps((minmax(p[1], q[1])..., minmax(p[2], q[2])...), box) || continue
            for c in corners
                min(p[1], q[1]) <= c[1] <= max(p[1], q[1]) && min(p[2], q[2]) <= c[2] <= max(p[2], q[2]) &&
                    orientation(p, q, c) == 0 && return nothing
            end
            along = Tuple{Rational{BigInt}, Int}[]
            for (e, (a, b)) in enumerate(sides)
                op = orientation(a, b, p)
                op * orientation(a, b, q) < 0 && orientation(p, q, a) * orientation(p, q, b) < 0 || continue
                t, s, x = side_crossing(p, q, a, b)
                push!(side, e), push!(position, s), push!(entry, op < 0), push!(part, 0)
                push!(along, (t, length(side)))
                push!(events, (length(side), x))
            end
            # A segment crosses a convex window's sides at most twice: in order along it.
            if length(along) == 2 && along[2][1] < along[1][1]
                events[end - 1], events[end] = events[end], events[end - 1]
            end
        end
        first_entry = findfirst(ev -> ev[1] > 0 && entry[ev[1]], events)
        if first_entry === nothing
            any(ev -> ev[1] > 0, events) && return nothing
            locs[1] == 1 && push!(inner, r)
            continue
        end
        current = nothing
        for n in 0:(length(events) - 1)
            c, x = events[mod1(first_entry + n, length(events))]
            if c == 0 || !entry[c]
                current === nothing && return nothing
                push!(current, x)
                c == 0 || (part[c] = length(parts); current = nothing)
            else
                current === nothing || return nothing
                current = [x]
                push!(parts, current)
                part[c] = length(parts)
            end
        end
        current === nothing || return nothing
    end
    if isempty(side)
        inside_rings(corners[1], rings) && pushfirst!(inner, W)
        return inner
    end
    # Each part leaves W where the next crossing along W's sides
    # (counter-clockwise) enters it, at the next part.
    order = sortperm(collect(zip(side, position)))
    rank = invperm(order)
    next, gaps = zeros(Int, length(parts)), [NTuple{2, Float64}[] for _ in parts]
    for c in eachindex(side)
        entry[c] && continue
        d = order[rank[c] == length(order) ? 1 : rank[c] + 1]
        (entry[d] && (side[d], position[d]) != (side[c], position[c])) || return nothing
        next[part[c]] = part[d]
        side[d] == side[c] && position[d] > position[c] && continue
        e = side[c]
        while true
            e = e == k ? 1 : e + 1
            push!(gaps[part[c]], corners[e])
            e == side[d] && break
        end
    end
    out = Matrix{Float64}[]
    used = falses(length(parts))
    for f in eachindex(parts)
        used[f] && continue
        ring, g = NTuple{2, Float64}[], f
        while !used[g]
            used[g] = true
            append!(ring, parts[g], gaps[g])
            g = next[g]
        end
        g == f || return nothing
        R = ring_matrix(ring)
        size(R, 1) >= 3 && push!(out, R)
    end
    return append!(out, inner)
end

# Whether a point on none of the rings lies inside them by the even-odd
# rule, with exact orientations.
function inside_rings(v::NTuple{2, Float64}, rings)
    inside = false
    for r in rings, i in axes(r, 1)
        j = i == size(r, 1) ? 1 : i + 1
        a, b = (r[i, 1], r[i, 2]), (r[j, 1], r[j, 2])
        if (a[2] > v[2]) != (b[2] > v[2])
            o = orientation(a, b, v)
            (b[2] > a[2] ? o > 0 : o < 0) && (inside = !inside)
        end
    end
    return inside
end

# Points as a ring's vertex matrix, without consecutive repeats or a closing point.
function ring_matrix(pts::Vector{NTuple{2, Float64}})
    kept = NTuple{2, Float64}[]
    for p in pts
        (isempty(kept) || p != last(kept)) && push!(kept, p)
    end
    length(kept) > 1 && first(kept) == last(kept) && pop!(kept)
    return [p[c] for p in kept, c in 1:2]
end

# The ring clipped to the convex counter-clockwise window W (Sutherland and
# Hodgman): points on the window's sides count as inside.
function clip_ring_convex(ring::AbstractMatrix{Float64}, W::AbstractMatrix{Float64})
    pts = [(ring[i, 1], ring[i, 2]) for i in axes(ring, 1)]
    for e in axes(W, 1)
        isempty(pts) && break
        a = (W[e, 1], W[e, 2])
        b = (W[mod1(e + 1, size(W, 1)), 1], W[mod1(e + 1, size(W, 1)), 2])
        inside(p) = orientation(a, b, p) >= 0
        out = NTuple{2, Float64}[]
        for (k, q) in enumerate(pts)
            p = pts[k == 1 ? length(pts) : k - 1]
            if inside(q)
                inside(p) || push!(out, side_crossing(p, q, a, b)[3])
                push!(out, q)
            elseif inside(p)
                push!(out, side_crossing(p, q, a, b)[3])
            end
        end
        pts = out
    end
    return ring_matrix(pts)
end

# The sign of the orientation of (a, b, p), exactly: a floating-point filter
# (Shewchuk's error bound), else in rational arithmetic.
function orientation(a::NTuple{2, Float64}, b::NTuple{2, Float64}, p::NTuple{2, Float64})
    left, right = (b[1] - a[1]) * (p[2] - a[2]), (b[2] - a[2]) * (p[1] - a[1])
    det = left - right
    abs(det) > 3.3306690738754716e-16 * (abs(left) + abs(right)) && return Int(sign(det))
    q(x) = Rational{BigInt}(x)
    return Int(sign((q(b[1]) - q(a[1])) * (q(p[2]) - q(a[2])) - (q(b[2]) - q(a[2])) * (q(p[1]) - q(a[1]))))
end

# Where the segment p q crosses the line through a and b, exactly: its
# position along p q (0 at p, 1 at q) and along a b, and the point rounded
# to the nearest doubles.
function side_crossing(p::NTuple{2, Float64}, q::NTuple{2, Float64}, a::NTuple{2, Float64}, b::NTuple{2, Float64})
    r(x) = Rational{BigInt}(x)
    px, py, qx, qy, ax, ay, bx, by = r.((p[1], p[2], q[1], q[2], a[1], a[2], b[1], b[2]))
    dx, dy, ex, ey, wx, wy = qx - px, qy - py, bx - ax, by - ay, ax - px, ay - py
    den = dx * ey - dy * ex
    t, s = (wx * ey - wy * ex) / den, (wx * dy - wy * dx) / den
    return t, s, (nearest_float(px + t * dx), nearest_float(py + t * dy))
end

# The double nearest a rational (ties to even): MPFR's quotient of its exact
# numerator and denominator, rounded once to 53 bits.
function nearest_float(x::Rational{BigInt})
    n, d = numerator(x), denominator(x)
    iszero(n) && return 0.0
    exact(z) = BigFloat(z; precision = max(53, ndigits(z; base = 2)))
    return setprecision(BigFloat, 53) do
        Float64(exact(n) / exact(d))
    end
end
