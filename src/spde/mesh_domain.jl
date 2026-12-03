# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# The domain of a mesh before its triangulation: the inputs of fmesher's
# fm_mesh_2d_inla (R/mesh_2d.R, fmesher 0.8.0.9005, MPL-2.0) from the
# package's boundary objects. Docs: docs/src/guide/inlabru_coverage.md.

"""
    MeshDomain(points, domain, boundary, interior, offset, n, crs, crs_given)

The domain of a [`mesh_2d`](@ref) before its triangulation, as fmesher's
`fm_mesh_2d_inla` takes it: the points to become vertices (`loc`, `k × 2`,
or `k × 3` on a sphere); further points that only widen the default inner
boundary (`loc.domain`); the layers' boundaries, each [`Segments`](@ref) or
`nothing` for fmesher's default (a polygon of `n` sides around the points at
distance `offset`); the interior constraint segments (or `nothing`); the
layers' `offset` and `n` (`nothing` for fmesher's defaults); the mesh's
coordinate reference system ([`CRS`](@ref) or `nothing`), in which the
points are (for a geocentric CRS, on the unit sphere, where fmesher
meshes); and whether that CRS was given (`crs_given`) or taken from the
boundary. The boundaries and interior segments keep their own CRS until the
triangulation transforms them. [`mesh_domain`](@ref) builds it and
[`triangulate_domain`](@ref) triangulates it.
"""
struct MeshDomain
    points::Matrix{Float64}
    domain::Matrix{Float64}
    boundary::Vector{Union{Nothing, Segments}}
    interior::Union{Nothing, Segments}
    offset::Union{Nothing, Vector{Float64}}
    n::Union{Nothing, Vector{Int}}
    crs::Union{Nothing, CRS}
    crs_given::Bool
end

"""
    mesh_domain(points; boundary = nothing, interior = nothing, domain = nothing, offset = nothing, n = nothing,
                crs = nothing, points_crs = nothing, numerics = ExactNumerics())

The [`MeshDomain`](@ref) of [`mesh_2d`](@ref), whose keywords it takes:
the points (transformed from `points_crs` into `crs`, as fmesher transforms
points that carry a CRS), the layers' boundaries as fmesher's segments, the
interior constraint segments, and the layers' extensions. Without `crs`, the
mesh's CRS is that of the boundaries, or else of the interior lines, if they
have one.
"""
function mesh_domain(points::AbstractMatrix{<:Real} = zeros(0, 2); boundary = nothing, interior = nothing,
                     domain = nothing, offset = nothing, n = nothing, crs::Union{Nothing, CRS} = nothing,
                     points_crs::Union{Nothing, CRS} = nothing, numerics::Numerics = ExactNumerics())
    size(points, 2) in (2, 3) || throw(DimensionMismatch("points must have 2 columns (3 on a sphere)"))
    dom, domain_crs = domain === nothing ? (zeros(0, size(points, 2)), nothing) : domain_points(domain)
    size(dom, 2) in (2, 3) || throw(DimensionMismatch("domain points must have 2 columns (3 on a sphere)"))
    layers = boundary_layers(boundary)
    length(layers) <= 2 || throw(ArgumentError("give one or two boundaries (an inner and an outer layer)"))
    lines = interior_segments(interior)
    # fm_mesh_2d_inla joins the interior lines (fm_segm_join, which labels
    # segments without a group 0) unless they are a matrix.
    (lines === nothing || interior isa AbstractMatrix) || (lines = join_segments(Segments[lines]))
    crs_given = crs !== nothing
    crs_given || (crs = inherited_crs([layers; lines]))
    as_vector(x, T) = x === nothing ? nothing : T[x...]
    # fm_unify_coords(loc, crs): points with a CRS (sf in R) are transformed,
    # for a geocentric crs onto the unit sphere, where fmesher meshes.
    work = crs_given ? working_crs(crs, numerics) : crs
    onto(P, from) = from === nothing ? Matrix{Float64}(P) : transform_crs(P, work; from, passthrough = true, numerics)
    return MeshDomain(onto(points, points_crs), onto(dom, something(domain_crs, points_crs, Some(nothing))), layers,
                      lines, as_vector(offset, Float64), as_vector(n, Int), crs, crs_given)
end

# The domain points (fmesher's loc.domain): a matrix, or GeoInterface
# geometries' points with their CRS.
domain_points(m::AbstractMatrix{<:Real}) = (Matrix{Float64}(m), nothing)
domain_points(g) = geometry_points(g)

# The CRS of the first of the inputs that has one, for a mesh without a crs.
function inherited_crs(inputs)
    for x in inputs
        x === nothing || x.crs === nothing || return x.crs
    end
    return nothing
end

# The layers' boundaries: one boundary, or a vector of up to two (fmesher's
# list), each as boundary segments.
boundary_layers(::Nothing) = Union{Nothing, Segments}[]
boundary_layers(b::Union{AbstractMatrix{<:Real}, Polygon, Segments}) = Union{Nothing, Segments}[boundary_segments(b)]
boundary_layers(b::AbstractVector) = Union{Nothing, Segments}[x === nothing ? nothing : boundary_segments(x) for x in b]

# A matrix is a polygon's vertices, taken counter-clockwise (fmesher's
# fm_segm(loc, is.bnd = TRUE) of the counter-clockwise ring).
boundary_segments(m::AbstractMatrix{<:Real}) = Segments(counterclockwise(m))
boundary_segments(p::Polygon) = Segments(p)
boundary_segments(s::Segments) = s

counterclockwise(m::AbstractMatrix) = ring_area2(m) < 0 ? m[end:-1:1, :] : m

# Interior constraint segments (fmesher's interior, joined when a list):
# Segments, a Polyline, a matrix of a line's points, or a vector of these.
interior_segments(::Nothing) = nothing
interior_segments(m::AbstractMatrix{<:Real}) = Segments(m; boundary = false)
interior_segments(l::Polyline) = Segments(l)
interior_segments(s::Segments) = s
interior_segments(v::AbstractVector) =
    isempty(v) ? nothing : join_segments(Segments[interior_segments(x) for x in v])
