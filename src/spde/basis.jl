# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Projector matrices: basis functions evaluated at points (fmesher's fm_basis,
# R-INLA's inla.spde.make.A). Docs: docs/src/guide/inlabru_coverage.md.

"""
    basis(mesh, points; numerics = ExactNumerics())

The projector matrix `A` (fmesher's `fm_basis`, R-INLA's
`inla.spde.make.A`): `A[i, j] = ψⱼ(sᵢ)`, so that `A x` interpolates a field
with mesh values `x` at the points `sᵢ`. Under [`INLACompat`](@ref) it is
fmesher's with its fork's fixes, which [`ExactNumerics`](@ref) also follows,
but for rounding residuals at the edges and vertices of triangle meshes.

* [`TriangleMesh`](@ref): `points` is a `k × 2` matrix (or a vector of
  coordinate pairs). Row `i` holds the barycentric coordinates of `sᵢ` in its
  triangle. Points outside the mesh, or with missing (`NaN`) coordinates,
  give zero rows. For a point on an edge or a vertex, fmesher's barycentric
  coordinates in the triangle it picks carry rounding residuals of order
  10⁻¹⁷ for the vertices that should have none (clamped to zero when
  negative). Under [`INLACompat`](@ref) the triangle is fmesher's
  ([`FmesherLocator`](@ref)), so the residuals and the pattern of `A` are
  fmesher's; R-INLA's stacks keep every column they touch. Under
  [`ExactNumerics`](@ref) the coordinates that are exactly zero (by an exact
  orientation test) are zero, so a point at a vertex has the single weight 1.
* [`IntervalMesh`](@ref): `points` is a vector. Points outside the interval
  are extrapolated as fmesher does: constant at a Neumann end, linearly at a
  free end; a Dirichlet end has no basis function, and a cyclic mesh wraps
  around. A degree-2 mesh evaluates its quadratic B-splines (see
  [`quadratic_bspline`](@ref)), continued linearly beyond the interval, and
  a degree-0 mesh the indicator of each point's nearest knot (the lower one
  at a midpoint; the end knots take the points beyond them).
* [`SphereMesh`](@ref): `points` is a `k × 3` matrix; see
  [`basis(::SphereMesh, ::Any)`](@ref).

Exact zeros are not stored.
"""
function basis end

"""
    PointLocator(mesh)

A uniform grid of buckets over the bounding box of a [`TriangleMesh`](@ref),
each listing the triangles whose bounding boxes overlap it, for locating the
triangle that contains a point.
"""
struct PointLocator
    mesh::TriangleMesh
    origin::NTuple{2, Float64}
    cellsize::NTuple{2, Float64}
    dims::NTuple{2, Int}
    buckets::Vector{Vector{Int}}
end

function PointLocator(mesh::TriangleMesh)
    V, T = mesh.vertices, mesh.triangles
    lo = (minimum(view(V, :, 1)), minimum(view(V, :, 2)))
    hi = (maximum(view(V, :, 1)), maximum(view(V, :, 2)))
    k = max(1, ceil(Int, sqrt(ntriangles(mesh))))       # about one triangle per bucket
    dims = (k, k)
    cellsize = ((hi[1] - lo[1]) / k, (hi[2] - lo[2]) / k)
    buckets = [Int[] for _ in 1:prod(dims)]
    loc = PointLocator(mesh, lo, cellsize, dims, buckets)
    for t in axes(T, 1)
        xs, ys = V[T[t, :], 1], V[T[t, :], 2]
        (i0, j0), (i1, j1) = cell(loc, minimum(xs), minimum(ys)), cell(loc, maximum(xs), maximum(ys))
        for i in i0:i1, j in j0:j1
            push!(buckets[i + (j - 1) * dims[1]], t)
        end
    end
    return loc
end

# Bucket of a point, clamped to the grid.
function cell(loc::PointLocator, x, y)
    i = loc.cellsize[1] > 0 ? floor(Int, (x - loc.origin[1]) / loc.cellsize[1]) + 1 : 1
    j = loc.cellsize[2] > 0 ? floor(Int, (y - loc.origin[2]) / loc.cellsize[2]) + 1 : 1
    return clamp(i, 1, loc.dims[1]), clamp(j, 1, loc.dims[2])
end

"""
    barycentric(mesh, t, s)

Barycentric coordinates of the point `s` in triangle `t`, as fmesher computes
them: the signed areas of the sub-triangles opposite each vertex, scaled by
the reciprocal of their sum.
"""
function barycentric(mesh::TriangleMesh, t::Integer, s)
    V, T = mesh.vertices, mesh.triangles
    s0, s1, s2 = vertex(V, T[t, 1]), vertex(V, T[t, 2]), vertex(V, T[t, 3])
    b = (triangle_area(s1, s2, s), triangle_area(s2, s0, s), triangle_area(s0, s1, s))
    return b .* (1 / sum(b))
end

# fmesher accepts a triangle if all barycentric coordinates are ≥ -10⁻¹⁴.
const BARYCENTRIC_TOLERANCE = 1e-14

"""
    locate(locator, s)

The triangle containing the point `s` and its barycentric coordinates, or
`nothing` if `s` is outside the mesh. A point on an edge or a vertex shared
by several triangles goes to the one in which it is most interior.
"""
function locate(loc::PointLocator, s)
    i, j = cell(loc, s[1], s[2])
    best, bestb, bestmin = 0, (0.0, 0.0, 0.0), -Inf
    for t in loc.buckets[i + (j - 1) * loc.dims[1]]
        b = barycentric(loc.mesh, t, s)
        m = minimum(b)
        if m >= -BARYCENTRIC_TOLERANCE && m > bestmin
            best, bestb, bestmin = t, b, m
        end
    end
    return best == 0 ? nothing : (best, bestb)
end

function point_rows(points::AbstractMatrix)
    size(points, 2) == 2 || throw(DimensionMismatch("points must have 2 columns"))
    return eachrow(points)
end
point_rows(points::AbstractVector) = points

# The sign of the orientation determinant of `(a, b, c)`, exactly: Shewchuk's
# floating-point filter, then rational arithmetic.
function orientation_sign(a, b, c)
    detleft = (a[1] - c[1]) * (b[2] - c[2])
    detright = (a[2] - c[2]) * (b[1] - c[1])
    det = detleft - detright
    abs(det) > (3 + 16 * eps(0.5)) * eps(0.5) * (abs(detleft) + abs(detright)) && return Int(sign(det))
    q = x -> Rational{BigInt}(x)
    return Int(sign((q(a[1]) - q(c[1])) * (q(b[2]) - q(c[2])) - (q(a[2]) - q(c[2])) * (q(b[1]) - q(c[1]))))
end

# Barycentric coordinates with exact zeros where the point lies on the line
# through the other two vertices.
function exact_barycentric(mesh::TriangleMesh, t::Integer, s, b)
    V, T = mesh.vertices, mesh.triangles
    p = (vertex(V, T[t, 1]), vertex(V, T[t, 2]), vertex(V, T[t, 3]))
    return ntuple(k -> orientation_sign(p[mod(k, 3) + 1], p[mod(k + 1, 3) + 1], s) == 0 ? 0.0 : b[k], 3)
end

function basis(mesh::TriangleMesh, points; numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(mesh, points; numerics, kwargs...)   # groups and replicates
    compat = numerics isa INLACompat
    loc = compat ? FmesherLocator(mesh) : PointLocator(mesh)
    I, J, X = Int[], Int[], Float64[]
    rows = point_rows(points)
    for (r, s) in enumerate(rows)
        any(isnan, s) && continue
        point = (Float64(s[1]), Float64(s[2]))
        if compat
            t = fm_locate(loc, point)
            t == 0 && continue
            b = barycentric(mesh, t, point)
        else
            found = locate(loc, point)
            found === nothing && continue
            t, b = found
            b = exact_barycentric(mesh, t, point, b)
        end
        w = max.(b, 0.0)
        w = w ./ sum(w)          # fmesher (R) clamps negative coordinates and renormalises
        for k in 1:3
            w[k] == 0 && continue
            push!(I, r); push!(J, mesh.triangles[t, k]); push!(X, w[k])
        end
    end
    return sparse(I, J, X, length(rows), nbasis(mesh))
end

function basis(mesh::IntervalMesh, points::AbstractVector{<:Real}; numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(mesh, points; numerics, kwargs...)   # groups and replicates
    mesh.degree == 2 && return basis_derivatives(mesh, points; numerics = numerics).A
    mesh.degree == 0 && return degree0_basis(mesh, points)
    s = mesh.knots
    n = length(s)
    k = s .- s[1]
    cyclic = iscyclic(mesh)
    cyclic && push!(k, mesh.interval[2] - mesh.interval[1])
    I, J, X = Int[], Int[], Float64[]
    for (r, x) in enumerate(points)
        isnan(x) && continue
        u = cyclic ? mod(x - s[1], k[end]) : x - s[1]
        i = clamp(searchsortedlast(k, u), 1, length(k) - 1)   # R's findInterval(all.inside = TRUE)
        λ = (u - k[i]) / (k[i + 1] - k[i])
        for (j, w) in ((i, 1 - λ), (i + 1, λ))
            if !cyclic
                # Neumann ends hold the end value constant outside the interval.
                if mesh.boundary[1] == :neumann
                    j == 1 && w > 1 && (w = 1.0)
                    j == 2 && w < 0 && (w = 0.0)
                end
                if mesh.boundary[2] == :neumann
                    j == n && w > 1 && (w = 1.0)
                    j == n - 1 && w < 0 && (w = 0.0)
                end
            end
            push!(I, r); push!(J, cyclic && j == n + 1 ? 1 : j); push!(X, w)
        end
    end
    # Drop Dirichlet ends and renumber.
    keep = [!(j == 1 && mesh.boundary[1] == :dirichlet) && !(j == n && mesh.boundary[2] == :dirichlet) for j in J]
    offset = mesh.boundary[1] == :dirichlet ? 1 : 0
    nz = keep .& (X .!= 0)
    return sparse(I[nz], J[nz] .- offset, X[nz], length(points), nbasis(mesh))
end
