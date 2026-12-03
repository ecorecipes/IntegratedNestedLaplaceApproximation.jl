# inlabru's plot sampling: a systematic sample of rectangular plots over a
# survey region (plotsample), and the counts of points in plots
# (point2count). Docs: docs/src/guide/bru.md.

"""
    plotsample([rng,] points, boundary; x_ppn = 0.25, y_ppn = 0.25, nx = 5, ny = 5, names = (:x, :y))

A plot sample (inlabru's `plotsample`): `nx × ny` rectangular plots on a
regular grid over the bounding box of the survey region `boundary` (a
[`Polygon`](@ref)), from a random start, covering the proportions `x_ppn`
and `y_ppn` of the box's width and height, as inlabru lays them out (one
more row and column of plots, so that the grid covers the box from any
start), each cut to the region. Returns `(plots, dets)`: the plots that
meet the region, as polygons, and the rows of the table `points` (columns
`names`) in them.
"""
function plotsample(rng::AbstractRNG, points, boundary::Polygon; x_ppn::Real = 0.25, y_ppn::Real = 0.25,
                    nx::Integer = 5, ny::Integer = 5, names = (:x, :y))
    0 < x_ppn < 1 || throw(ArgumentError("x_ppn must lie strictly between 0 and 1"))
    0 < y_ppn < 1 || throw(ArgumentError("y_ppn must lie strictly between 0 and 1"))
    coords = reduce(vcat, boundary.rings)
    (xmin, xmax), (ymin, ymax) = extrema(coords[:, 1]), extrema(coords[:, 2])
    width, height = (xmax - xmin) / round(nx / x_ppn), (ymax - ymin) / round(ny / y_ppn)
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    startx = xmin - 0.99999 * width + dx * rand(rng)
    starty = ymin - 0.99999 * height + dy * rand(rng)
    plots, boxes = Polygon[], NTuple{4, Float64}[]
    for y in starty .+ (0:ny) .* dy, x in startx .+ (0:nx) .* dx
        box = (x, x + width, y, y + height)
        rings = [r for r in (clip_ring(ring, box) for ring in boundary.rings) if size(r, 1) >= 3]
        isempty(rings) && continue
        push!(plots, Polygon(rings; crs = boundary.crs))
        push!(boxes, box)
    end
    table = Tables.columntable(points)
    px, py = Tables.getcolumn(table, first(names)), Tables.getcolumn(table, last(names))
    inside(x, y) = (x, y) in boundary && any(b -> b[1] < x < b[2] && b[3] < y < b[4], boxes)
    rows = [i for i in eachindex(px) if inside(px[i], py[i])]
    return (plots = plots, dets = DataFrame(table)[rows, :])
end

plotsample(points, boundary::Polygon; kwargs...) = plotsample(Random.default_rng(), points, boundary; kwargs...)

# A ring clipped to the rectangle `(x0, x1, y0, y1)` (Sutherland and Hodgman's
# algorithm: the rectangle is convex), as a matrix of its vertices.
function clip_ring(ring::AbstractMatrix{<:Real}, (x0, x1, y0, y1))
    pts = [(Float64(ring[i, 1]), Float64(ring[i, 2])) for i in axes(ring, 1)]
    length(pts) > 1 && pts[1] == pts[end] && pop!(pts)
    edges = ((p -> p[1] >= x0, (p, q) -> crossing_x(p, q, x0)), (p -> p[1] <= x1, (p, q) -> crossing_x(p, q, x1)),
             (p -> p[2] >= y0, (p, q) -> crossing_y(p, q, y0)), (p -> p[2] <= y1, (p, q) -> crossing_y(p, q, y1)))
    for (keep, cross) in edges
        isempty(pts) && break
        out = NTuple{2, Float64}[]
        for (k, q) in enumerate(pts)
            p = pts[k == 1 ? end : k - 1]
            if keep(q)
                keep(p) || push!(out, cross(p, q))
                push!(out, q)
            elseif keep(p)
                push!(out, cross(p, q))
            end
        end
        pts = out
    end
    return [p[c] for p in pts, c in 1:2]
end
crossing_x((px, py), (qx, qy), x) = (x, py + (qy - py) * (x - px) / (qx - px))
crossing_y((px, py), (qx, qy), y) = (px + (qx - px) * (y - py) / (qy - py), y)

"""
    point2count(plots, points; names = (:x, :y))

The number of points in each plot (inlabru's `point2count`): `plots` are
[`Polygon`](@ref)s (such as [`plotsample`](@ref)'s) and `points` a table
with the coordinate columns `names`. Returns a `DataFrame` with each plot's
count `n`, its `area` and the centre `x`, `y` of its outer ring's bounding
box, one row per plot.
"""
function point2count(plots::AbstractVector{Polygon}, points; names = (:x, :y))
    table = Tables.columntable(points)
    px, py = Tables.getcolumn(table, first(names)), Tables.getcolumn(table, last(names))
    n = [count(i -> (px[i], py[i]) in plot, eachindex(px)) for plot in plots]
    area = [(abs(ring_area2(first(p.rings))) - sum(r -> abs(ring_area2(r)), p.rings[2:end]; init = 0.0)) / 2
            for p in plots]
    centre(p, c) = (r = first(p.rings); (minimum(r[:, c]) + maximum(r[:, c])) / 2)
    return DataFrame(n = n, area = area, x = centre.(plots, 1), y = centre.(plots, 2))
end

point2count(plot::Polygon, points; kwargs...) = point2count([plot], points; kwargs...)
