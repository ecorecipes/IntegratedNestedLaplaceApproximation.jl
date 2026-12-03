# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Non-convex hulls of point sets, polygons and lines: fmesher's
# fm_nonconvex_hull with its default method "fm" (fm_nonconvex_hull_fm,
# fm_nonconvex_hull_fm_basic and fm_segm_contour_helper) and fm_extensions
# (R/nonconvex_hull.R, fmesher 0.8.0.9005, MPL-2.0, with its fork's fixes).
# Docs: docs/src/guide/inlabru_coverage.md.

# fm_diameter of a point set (fm_diameter.matrix): twice the largest distance
# from the centre of the bounding box, in R's arithmetic under INLACompat.
function hull_diameter(P::AbstractMatrix, numerics::Numerics)
    size(P, 1) <= 1 && return 0.0
    centre = [numerics isa INLACompat ? r_mean(collect(extrema(view(P, :, k)))) : sum(extrema(view(P, :, k))) / 2
              for k in 1:2]
    d = maximum(r_square_root(numerics, (centre[1] - P[i, 1]) * (centre[1] - P[i, 1]) +
                                        (centre[2] - P[i, 2]) * (centre[2] - P[i, 2])) for i in axes(P, 1))
    return 2 * d
end

"""
    nearest_distances(points, queries)

The distance from each query point to the nearest of `points` (both `k × 2`
matrices), as splancs' `nndistF` computes it for fmesher's hulls: the
square root of the smallest `dx² + dy²`, with the first product fused.
"""
function nearest_distances(P::AbstractMatrix, Q::AbstractMatrix)
    px, py = P[:, 1], P[:, 2]
    return map(axes(Q, 1)) do i
        qx, qy = Q[i, 1], Q[i, 2]
        best = Inf
        for j in eachindex(px)
            dx, dy = qx - px[j], qy - py[j]
            best = min(best, fma(dx, dx, dy * dy))
        end
        sqrt(best)
    end
end

# The gradient of the bilinear interpolant of z on the grid (x, y) at p.
function lattice_gradient(x, y, z, p)
    i = clamp(searchsortedlast(x, p[1]), 1, length(x) - 1)
    j = clamp(searchsortedlast(y, p[2]), 1, length(y) - 1)
    hx, hy = x[i + 1] - x[i], y[j + 1] - y[j]
    u, v = (p[1] - x[i]) / hx, (p[2] - y[j]) / hy
    dzdx = ((1 - v) * (z[i + 1, j] - z[i, j]) + v * (z[i + 1, j + 1] - z[i, j + 1])) / hx
    dzdy = ((1 - u) * (z[i, j + 1] - z[i, j]) + u * (z[i + 1, j + 1] - z[i + 1, j])) / hy
    return (dzdx, dzdy)
end

"""
    contour_segments(x, y, z, levels; groups = 1:length(levels), positive = true,
                     eps = nothing, eps_rel = nothing, numerics = ExactNumerics())

The contour lines of the grid function `z` (see [`contour_lines`](@ref)) as
interior [`Segments`](@ref) (fmesher's `fm_segm_contour_helper`): each line
turned to run counter-clockwise around the region above its level
(`positive`) or below it, simplified with [`simplify_curve`](@ref) (`eps`
defaults to an eighth of the smallest grid spacing), and closed lines
joined up. A line at `levels[k]` is in group `groups[k]`; as in fmesher, a
closed line has a label for all but one of its segments, so that the
labels of later segments shift (the last label is repeated at the end).
"""
function contour_segments(x::AbstractVector, y::AbstractVector, z::AbstractMatrix, levels; groups = nothing,
                          positive::Bool = true, eps = nothing, eps_rel = nothing, numerics::Numerics = ExactNumerics())
    levels = collect(Float64, levels)
    groups = something(groups, 1:length(levels))
    eps = something(eps, min(minimum(diff(x)), minimum(diff(y))) / 8)
    function group_of(level)
        length(groups) == 1 && return Int(only(groups))
        for k in eachindex(groups)
            levels[k] == level && return Int(groups[k])
        end
        return 0
    end
    loc, idx, grp = zeros(0, 2), zeros(Int, 0, 2), Int[]
    for line in contour_lines(x, y, z, levels, numerics)
        points = hcat(line.x, line.y)
        n = size(points, 1)
        # The orientation: the sum of the steps times the gradient turned
        # clockwise (fmesher takes the gradient on a triangulation of the grid).
        turned = [lattice_gradient(x, y, z, ((points[k, 1] + points[k + 1, 1]) / 2, (points[k, 2] + points[k + 1, 2]) / 2))
                  for k in 1:(n - 1)]
        s = 0.0
        for k in 1:(n - 1)
            s += (points[k + 1, 1] - points[k, 1]) * turned[k][2]
        end
        for k in 1:(n - 1)
            s += (points[k + 1, 2] - points[k, 2]) * -turned[k][1]
        end
        order = (s >= 0) == positive ? collect(1:n) : collect(n:-1:1)
        points = points[simplify_curve(points, order; eps, eps_rel, numerics), :]
        n = size(points, 1)
        if maximum(abs, points[1, :] .- points[n, :]) < 1e-12
            points = points[1:(n - 1), :]
            n -= 1
            pairs = hcat(1:n, vcat(2:n, 1))
        else
            pairs = hcat(1:(n - 1), 2:n)
        end
        pairs = pairs .+ size(loc, 1)
        loc, idx = vcat(loc, points), vcat(idx, pairs)
        append!(grp, fill(group_of(line.level), n - 1))
    end
    return Segments(loc; idx, group = isempty(idx) ? nothing : grp, boundary = false)
end

"""
    nonconvex_hull(points; convex = -0.15, concave = convex, resolution = 40,
                   eps = nothing, eps_rel = nothing, format = :segments, numerics = ExactNumerics())
    nonconvex_hull(geometry; kwargs...)

A non-convex hull of a point set (a `k × 2` matrix) or of GeoInterface
geometries (fmesher's `fm_nonconvex_hull` with its default method `"fm"`):
the points dilated by `convex + concave`, then eroded by `concave`, which is
dilation by `convex` followed by closing by `concave`, so that the hull's
concave corners have radius at least `concave`. Negative `convex` or
`concave` are multiples of the points' diameter.

Of polygons and lines (a geometry, such as a [`Polygon`](@ref) or
[`Polyline`](@ref), or a vector of them), the hull is, as fmesher's, that
of their vertices together with the points that divide their edges into
pieces of at most `convex / 2` and, in polygons, a hexagonal lattice of
edge `convex` ([`hexagon_lattice`](@ref)), so that it follows the edges and
fills the polygons. Negative radii are multiples of the vertices' diameter,
and the hull has the geometries' CRS. Under [`INLACompat`](@ref), as in
fmesher, geometries of different kinds (which sf collects as a
`GEOMETRY`) give only their vertices.

As in fmesher, the operations act on distances on a lattice of
`resolution` points in each direction (one value or two) over the points'
bounding box widened by `convex + concave`: the hull is a contour of the
distance from the points' dilation, simplified (see [`simplify_curve`](@ref),
with `eps` and `eps_rel`; `eps` defaults to an eighth of the lattice
spacing). Lattice spacings above `convex` or `concave` give a warning. With
`concave = 0`, the hull is a contour of the distance from the points at
`convex`.

The result is the hull's boundary as [`Segments`](@ref), counter-clockwise
around the hull (clockwise around holes), or with `format = :polygon` as a
vector of [`Polygon`](@ref)s. Under [`INLACompat`](@ref) it is fmesher's bit
for bit with INLACompatGPL loaded (R's `contourLines`), with its fork's fix
019 (official fmesher returns a hull with `concave = 0` as interior
segments, simplified without `eps_rel`); [`ExactNumerics`](@ref) takes the
package's marching squares for the contours (see [`contour_lines`](@ref)). These
resolve the saddle cells of the distance field as its bilinear interpolant
does, where R joins points by their position, so that parts of a hull that
nearly touch can be joined or kept apart differently: in one test, fmesher
joins two parts by a bridge one lattice cell wide that ExactNumerics does
not.
"""
function nonconvex_hull(points::AbstractMatrix{<:Real}; convex::Real = -0.15, concave::Real = convex, resolution = 40,
                        eps = nothing, eps_rel = nothing, format::Symbol = :segments,
                        numerics::Numerics = ExactNumerics())
    format in (:segments, :polygon) || throw(ArgumentError("format must be :segments or :polygon, not :$format"))
    size(points, 2) >= 2 || throw(DimensionMismatch("points must have 2 columns"))
    P = Matrix{Float64}(points[:, 1:2])
    size(P, 1) >= 1 || throw(ArgumentError("a hull needs points"))
    diam = convex < 0 || concave < 0 ? hull_diameter(P, numerics) : 0.0
    convex = convex < 0 ? diam * abs(convex) : Float64(convex)
    concave = concave < 0 ? diam * abs(concave) : Float64(concave)
    res = resolution isa Integer ? (Int(resolution), Int(resolution)) : (Int(resolution[1]), Int(resolution[2]))
    hull = concave == 0 ? dilation_hull(P, convex, res, eps, eps_rel, numerics) :
           closing_hull(P, convex, concave, res, eps, eps_rel, numerics)
    return format === :segments ? hull : polygons(Segments(hull; boundary = true))
end

# The lattice of fmesher's hulls: `res` values over each side of the
# bounding box widened by `ex`, and its points, x fastest.
function hull_lattice(P, ex, res, numerics)
    lo1, hi1 = extrema(view(P, :, 1))
    lo2, hi2 = extrema(view(P, :, 2))
    x = lattice_axis(lo1 - ex[1], hi1 + ex[1], res[1], numerics)
    y = lattice_axis(lo2 - ex[2], hi2 + ex[2], res[2], numerics)
    return x, y, hcat(repeat(x, length(y)), repeat(y; inner = length(x)))
end

function check_hull_resolution(P, radii, res)
    lo1, hi1 = extrema(view(P, :, 1))
    lo2, hi2 = extrema(view(P, :, 2))
    ex = sum(radii)
    spacing = ((hi1 - lo1) + 2ex) / (res[1] - 1), ((hi2 - lo2) + 2ex) / (res[2] - 1)
    if max(spacing...) > minimum(radii)
        needed = ceil.(Int, (((hi1 - lo1) + 2ex), ((hi2 - lo2) + 2ex)) ./ minimum(radii) .+ 1)
        @warn "Resolution $res too small for the hull's radii $radii; at least $needed is needed for accurate results."
    end
end

# fm_nonconvex_hull_fm: the distance from the points' dilation by
# convex + concave, then its contour at concave. The dilation's points are
# the lattice points outside it and its contour's points (fmesher's mesh of
# the lattice outside the dilation, but for the corners of that mesh's
# outer triangle, which are never nearest).
function closing_hull(P, convex, concave, res, eps, eps_rel, numerics)
    ex = convex + concave
    check_hull_resolution(P, (convex, concave), res)
    x, y, grid = hull_lattice(P, (ex, ex), res, numerics)
    z = reshape(nearest_distances(P, grid), res)
    dilation = contour_segments(x, y, z, ex; positive = true, eps = 0, numerics)
    outside = vcat(grid[vec(z) .>= ex, :], dilation.loc)
    z = reshape(nearest_distances(outside, grid), res)
    closing = contour_segments(x, y, z, concave; positive = true, eps, eps_rel, numerics)
    return Segments(closing; boundary = true)
end

# fm_nonconvex_hull_fm_basic: the contour of the distance from the points at
# convex, in coordinates scaled by convex.
function dilation_hull(P, convex, res, eps, eps_rel, numerics)
    convex > 0 || throw(ArgumentError("a hull needs a positive convex or concave radius"))
    check_hull_resolution(P, (convex,), res)
    x, y, grid = hull_lattice(P, (convex, convex), res, numerics)
    scale = 1 / convex
    z = reshape(nearest_distances(P .* scale, grid .* scale), res)
    hull = contour_segments(x, y, z, 1.0; positive = false, eps, eps_rel, numerics)
    return Segments(hull; boundary = true)
end

"""
    nonconvex_hulls(points; convex = -0.15, concave = convex, kwargs...)

Several non-convex hulls of the points or geometries (fmesher's
`fm_extensions`), one for each value of `convex` and `concave` (the shorter
repeated at its last value), as for [`nonconvex_hull`](@ref), whose keywords
it takes: for example the inner and outer boundaries of a mesh,
`mesh_2d(points; boundary = nonconvex_hulls(points; convex = (0.75, 2)), ...)`.
Negative values are multiples of the points' (or vertices') diameter.
"""
function nonconvex_hulls(points::AbstractMatrix{<:Real}; convex = -0.15, concave = convex,
                         numerics::Numerics = ExactNumerics(), kwargs...)
    P = Matrix{Float64}(points[:, 1:2])
    return [nonconvex_hull(P; convex = c, concave = k, numerics, kwargs...)
            for (c, k) in extension_radii(convex, concave, () -> hull_diameter(P, numerics))]
end

# fm_extensions' radii: negative ones as multiples of the diameter, the
# shorter list repeated at its last value.
function extension_radii(convex, concave, diameter)
    convex, concave = Float64[convex...], Float64[concave...]
    diam = any(<(0), convex) || any(<(0), concave) ? diameter() : 0.0
    n = max(length(convex), length(concave))
    widen(v) = (v = [r < 0 ? diam * abs(r) : r for r in v]; vcat(v, fill(v[end], n - length(v))))
    return zip(widen(convex), widen(concave))
end

# The hull of polygons, lines and points (fm_nonconvex_hull_fm of sf
# geometries): the hull of their vertices together with the points that
# divide their edges into pieces of at most convex / 2 and, in polygons, a
# hexagon lattice of edge convex, so that it follows the edges and fills the
# polygons. Negative radii are multiples of the vertices' diameter.
function shapes_hull(shapes, vertices, convex, concave, numerics; kwargs...)
    diam = convex < 0 || concave < 0 ? hull_diameter(vertices, numerics) : 0.0
    convex = convex < 0 ? diam * abs(convex) : Float64(convex)
    concave = concave < 0 ? diam * abs(concave) : Float64(concave)
    P = reduce(vcat, [shape_hull_points(s, convex, numerics) for s in shapes])
    return nonconvex_hull(P; convex, concave, numerics, kwargs...)
end

shape_hull_points(m::MultiPoint, convex, numerics) = m.coordinates[:, 1:2]
function shape_hull_points(shape::Union{Polygon, Polyline}, convex, numerics)
    convex > 0 || throw(ArgumentError("the hull of polygons or lines needs a positive convex radius"))
    vertices = reduce(vcat, shape isa Polygon ? shape.rings : shape.parts)[:, 1:2]
    interior = shape isa Polygon ? hexagon_lattice(shape; edge_len = convex) : zeros(0, 2)
    return vcat(vertices, interior, edge_points(Segments(shape), convex, numerics))
end

# The points dividing each segment into the fewest equal pieces of at most
# `convex / 2`, from its first end, in R's arithmetic under INLACompat.
function edge_points(s::Segments, convex, numerics)
    root(x) = numerics isa INLACompat ? libm_pow(x, 0.5) : sqrt(x)
    points = NTuple{2, Float64}[]
    for k in axes(s.idx, 1)
        a, b = s.idx[k, 1], s.idx[k, 2]
        dx, dy = s.loc[a, 1] - s.loc[b, 1], s.loc[a, 2] - s.loc[b, 2]
        n = max(1, ceil(Int, root(dx * dx + dy * dy) / (convex / 2)))
        for j in 1:n
            v = j / (n + 1)
            push!(points, (s.loc[a, 1] * (1 - v) + s.loc[b, 1] * v, s.loc[a, 2] * (1 - v) + s.loc[b, 2] * v))
        end
    end
    return [p[c] for p in points, c in 1:2]
end
