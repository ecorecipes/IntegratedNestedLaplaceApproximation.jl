# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's fm_delaunay_2d (R-INLA's inla.delaunay): a triangulation of points
# within their convex hull (grDevices' chull), by fm_rcdt_2d_inla without
# refinement. R's chull is GPL-licensed: under INLACompat the hook
# `chull_vertices` calls its port in INLACompatGPL; the package's own method
# is Andrew's monotone chain with exact predicates. The R function's
# reordering of the vertices, by their angle about their mean, is a formula.
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    delaunay_2d(points; boundary = nothing, crs = nothing, numerics = ExactNumerics(), kwargs...)

A Delaunay triangulation of `points` (`n × 2`) within their convex hull:
fmesher's `fm_delaunay_2d` (R-INLA's `inla.delaunay`), a
[`TriangleMesh`](@ref) whose vertices are the points (duplicates merged) and
whose boundary is their convex hull, as R's `chull` finds it, or `boundary`.
It is [`rcdt_2d`](@ref) without refinement (`extend = (n = 3,)`,
`refine = false`), to which `kwargs` go (`interior`, `cutoff`, ...). Under
[`INLACompat`](@ref) the mesh is fmesher's bit for bit, with R's hull from
INLACompatGPL; under `ExactNumerics` exact predicates decide which nearly
collinear points are on the hull.

```julia
mesh = delaunay_2d(rand(20, 2))
```
"""
function delaunay_2d(points::AbstractMatrix{<:Real}; boundary = nothing, crs::Union{Nothing, CRS} = nothing,
                     numerics::Numerics = ExactNumerics(), kwargs...)
    if boundary === nothing
        hull = chull(view(points, :, 1:2), numerics)
        boundary = Segments(points[reverse(hull), 1:2]; boundary = true)
    end
    return rcdt_2d(points; boundary, extend = (n = 3,), refine = false, crs, numerics, kwargs...)
end

"""
    chull(points, numerics = ExactNumerics())

R's `chull` (grDevices): the indices of the rows of `points` (`n × 2`) that
are vertices of their convex hull, clockwise, in R's order: by the angle
`atan2(y - ȳ, -(x - x̄))` about the vertices' mean. Collinear points are not
vertices. See [`chull_vertices`](@ref) for which points are.
"""
function chull(points::AbstractMatrix{<:Real}, numerics::Numerics = ExactNumerics())
    h = chull_vertices(points, numerics)
    length(h) < 2 && return h
    # R's colMeans of the vertices, summed in the C routine's order.
    centre(k) = foldl(+, (Float64(points[i, k]) for i in h); init = 0.0) / length(h)
    x̄, ȳ = centre(1), centre(2)
    angle(i) = numerics isa INLACompat ? libm_atan2(points[i, 2] - ȳ, -(points[i, 1] - x̄)) :
               atan(points[i, 2] - ȳ, -(points[i, 1] - x̄))
    return h[sortperm(map(angle, h))]
end

"""
    chull_vertices(points, numerics = ExactNumerics())

The vertices of the convex hull of the rows of `points` (`n × 2`), in the
order of R's C routine `chull` (before the R function reorders them):
clockwise, ending at the rightmost point (the highest of them). Collinear
points are not vertices, and of duplicated points the first is.

A hook: under [`INLACompat`](@ref) R's routine from INLACompatGPL (Eddy's
algorithm, ACM TOMS 523), whose line tests in floating point decide which
nearly collinear points are vertices, and which of duplicated vertices
found by its partitions it keeps (not always the first). The package's
method is Andrew's monotone chain with exact predicates.
"""
chull_vertices(points::AbstractMatrix{<:Real}, ::Numerics = ExactNumerics()) = chull_vertices(MITBackend(), points)
chull_vertices(points::AbstractMatrix{<:Real}, numerics::INLACompat) = chull_vertices(gpl_backend(numerics), points)

function chull_vertices(::MITBackend, points::AbstractMatrix{<:Real})
    point(i) = (Float64(points[i, 1]), Float64(points[i, 2]))
    # The points by x, then y, without later duplicates.
    sorted = Int[]
    for i in sort(axes(points, 1); by = i -> (point(i), i))
        isempty(sorted) || point(i) != point(sorted[end]) ? push!(sorted, i) : nothing
    end
    length(sorted) <= 1 && return sorted
    function chain(ids)
        hull = Int[]
        for i in ids
            while length(hull) >= 2 &&
                  FmesherRCDT.AdaptivePredicates.orient2(point(hull[end - 1]), point(hull[end]), point(i)) <= 0
                pop!(hull)
            end
            push!(hull, i)
        end
        return hull
    end
    lower, upper = chain(sorted), chain(reverse(sorted))
    ccw = vcat(lower[1:(end - 1)], upper[1:(end - 1)])     # counter-clockwise from the leftmost point
    k = findfirst(==(sorted[end]), ccw)
    return reverse(vcat(ccw[k:end], ccw[1:(k - 1)]))
end
