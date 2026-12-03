# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Meshes on the sphere (fmesher's fm_mesh_2d with manifold "S2"): finite
# element matrices, projector matrices and globe meshes. Docs:
# docs/src/guide/spatial.md, docs/src/guide/inlabru_coverage.md.
#
# fmesher evaluates geodesic triangle areas with the C library's atan2, R
# normalises points with x^0.5 (the C library's pow) and the globe points
# come from the C library's sincos. Under INLACompat these are the system
# library's (system_libm.jl); otherwise Julia's atan, sqrt and sincos, which
# agree with them to the last bit or one unit in the last place.

# 3-D products as fmesher's reference build (clang, arm64) contracts them.
dot3(a, b) = fma(a[3], b[3], fma(a[2], b[2], a[1] * b[1]))
cross3(a, b) = (fma(a[2], b[3], -(a[3] * b[2])), fma(a[3], b[1], -(a[1] * b[3])), fma(a[1], b[2], -(a[2] * b[1])))
norm3(a) = sqrt(dot3(a, a))
volume3(s0, s1, s2) = (c = cross3(s1, s2); fma(c[3], s0[3], fma(c[1], s0[1], c[2] * s0[2])))     # s0 ⋅ (s1 × s2)

"""
    SphereMesh(vertices, triangles; crs = nothing, segments = nothing)

A triangulation of a sphere centred at the origin, as fmesher's `fm_mesh_2d`
on the manifold "S2": `vertices` is an `n × 3` matrix of points on the sphere
and `triangles` a `t × 3` matrix of vertex indices, so an fmesher mesh is
imported as `SphereMesh(mesh\$loc, mesh\$graph\$tv)`. Triangles are stored
counter-clockwise seen from outside, and the radius is the length of the
first vertex, as in fmesher. `crs` is the coordinate reference system of the
vertices ([`CRS`](@ref)), a geocentric one such as `CRS(:sphere)`, or
`nothing`. `segments` are the mesh's boundary and interior constraint
segments, as for [`TriangleMesh`](@ref). The basis functions are those of
fmesher with its fork's fix 012: on each geodesic triangle, the gnomonic
barycentric coordinates (see [`basis`](@ref)).
[`globe_mesh`](@ref) triangulates the sphere, and [`mesh_2d`](@ref) and
[`rcdt_2d`](@ref) mesh points on it.
"""
struct SphereMesh <: AbstractMesh
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    radius::Float64
    crs::Union{Nothing, CRS}
    segments::Union{Nothing, NamedTuple{(:boundary, :interior)}}
    function SphereMesh(vertices::AbstractMatrix{<:Real}, triangles::AbstractMatrix{<:Integer};
                        crs::Union{Nothing, CRS} = nothing,
                        segments::Union{Nothing, NamedTuple{(:boundary, :interior)}} = nothing)
        size(vertices, 2) == 3 || throw(DimensionMismatch("vertices on the sphere must have 3 columns"))
        size(triangles, 2) == 3 || throw(DimensionMismatch("triangles must have 3 columns"))
        n = size(vertices, 1)
        all(v -> 1 <= v <= n, triangles) || throw(ArgumentError("triangle vertex indices must lie in 1:$n"))
        length(unique(triangles)) == n || throw(ArgumentError("every vertex must belong to a triangle"))
        V = Matrix{Float64}(vertices)
        R = norm3(vertex3(V, 1))
        all(i -> abs(norm3(vertex3(V, i)) / R - 1) < 1e-7, 1:n) ||
            throw(ArgumentError("the vertices must lie on a sphere centred at the origin"))
        T = Matrix{Int}(triangles)
        for t in axes(T, 1)
            s0, s1, s2 = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3])
            v = volume3(s0, s1, s2)
            v == 0 && throw(ArgumentError("triangle $t is degenerate"))
            v < 0 && ((T[t, 2], T[t, 3]) = (T[t, 3], T[t, 2]))
        end
        return new(V, T, R, crs, segments)
    end
end

vertex3(V::AbstractMatrix, i::Integer) = (V[i, 1], V[i, 2], V[i, 3])

nvertices(m::SphereMesh) = size(m.vertices, 1)
ntriangles(m::SphereMesh) = size(m.triangles, 1)
nbasis(m::SphereMesh) = nvertices(m)
manifold_dim(::SphereMesh) = 2

Base.show(io::IO, m::SphereMesh) =
    print(io, "SphereMesh($(nvertices(m)) vertices, $(ntriangles(m)) triangles, radius $(m.radius))")

# R's rowSums(x^2)^0.5, with the C library's pow under INLACompat.
r_row_norms(P::AbstractMatrix, numerics::Numerics = ExactNumerics()) =
    [r_square_root(numerics, P[i, 1] * P[i, 1] + P[i, 2] * P[i, 2] + P[i, 3] * P[i, 3]) for i in axes(P, 1)]
r_square_root(::Numerics, x::Float64) = sqrt(x)
r_square_root(::INLACompat, x::Float64) = libm_pow(x, 0.5)

# fmesher's atan2: the C library's under INLACompat.
fmesher_atan2(::Numerics, y::Float64, x::Float64) = atan(y, x)
fmesher_atan2(::INLACompat, y::Float64, x::Float64) = libm_atan2(y, x)

"""
    diameter(mesh::SphereMesh)

fmesher's `fm_diameter` on the sphere: `πR` if the vertices' centroid is
(nearly) the centre, else twice the largest geodesic distance from the
direction of the centroid to a vertex, at most `πR`.
"""
function diameter(m::SphereMesh)
    nvertices(m) <= 1 && return 0.0
    R = r_mean(r_row_norms(m.vertices))
    x = m.vertices ./ R
    centre = [r_sum(view(x, :, k)) / size(x, 1) for k in 1:3]
    len = sqrt(centre[1]^2 + centre[2]^2 + centre[3]^2)
    len < 1e-6 * R && return π * R
    centre ./= len
    farthest = maximum(eachrow(x)) do v
        2 * asin(min(1.0, sqrt((centre[1] - v[1])^2 + (centre[2] - v[2])^2 + (centre[3] - v[3])^2) / 2))
    end
    return min(π, 2 * farthest) * R
end

"""
    sphere_triangle_area(s0, s1, s2, R, numerics = ExactNumerics())

The area of the geodesic triangle `(s0, s1, s2)` on the sphere of radius `R`
(counter-clockwise seen from outside), by van Oosterom and Strackee's
solid-angle formula, as fmesher computes it:
`2R² atan2(s₀⋅(s₁×s₂)/R, R² + s₀⋅s₁ + s₁⋅s₂ + s₂⋅s₀)`, plus `4πR²` if negative
(`R²` fused with the first product and `4πR²` with the area, as fmesher's
reference build contracts them), with the C library's `atan2` under
[`INLACompat`](@ref).
"""
function sphere_triangle_area(s0, s1, s2, R, numerics::Numerics = ExactNumerics())
    costh = (fma(R, R, dot3(s0, s1)) + dot3(s1, s2)) + dot3(s2, s0)
    sinth = volume3(s0, s1, s2) / R
    a = (2 * R * R) * fmesher_atan2(numerics, sinth, costh)
    return a < 0 ? fma(4π * R, R, a) : a
end

# The geodesic areas take the C library's atan2 under INLACompat, as fmesher's.
mesh_numerics_matter(::SphereMesh) = true

"""
    fem_matrices(mesh::SphereMesh; numerics = ExactNumerics())

fmesher's `fm_fem` on the sphere: as for planar meshes, but each triangle's
masses use its geodesic area ([`sphere_triangle_area`](@ref)), while its
stiffness `eᵢ⋅eⱼ/(4a)` uses the edge vectors and the area `a` of the flat
triangle.
"""
function fem_matrices(mesh::SphereMesh; numerics::Numerics = ExactNumerics())
    b = fem_blocks(mesh, numerics; boundary = false)
    return FEMMatrices(Diagonal(b.c0), b.c1, b.g1, weighted_gram(b.g1, 1 ./ b.c0))
end

"""
    SphereLocator(mesh, vertices)

Buckets of a uniform 3-D grid listing the geodesic triangles of a
[`SphereMesh`](@ref) (with vertices `vertices`) whose bounding boxes,
widened by the triangles' bulge off their flat chords, overlap them.
"""
struct SphereLocator
    mesh::SphereMesh
    vertices::Matrix{Float64}
    radius::Float64
    cellsize::Float64
    buckets::Dict{NTuple{3, Int}, Vector{Int}}
end

function SphereLocator(mesh::SphereMesh, V::AbstractMatrix{Float64})
    T = mesh.triangles
    R = norm3(vertex3(V, 1))
    k = max(1, ceil(Int, sqrt(ntriangles(mesh) / 2)))      # about one triangle per bucket on the surface
    loc = SphereLocator(mesh, V, R, 2.0001 * R / k, Dict{NTuple{3, Int}, Vector{Int}}())
    for t in axes(T, 1)
        s = (vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3]))
        normal = cross3(s[2] .- s[1], s[3] .- s[1])
        bulge = R - abs(dot3(normal, s[1])) / norm3(normal) + 1e-12 * R
        lo = sphere_cell(loc, ntuple(c -> minimum(p[c] for p in s) - bulge, 3))
        hi = sphere_cell(loc, ntuple(c -> maximum(p[c] for p in s) + bulge, 3))
        for i in lo[1]:hi[1], j in lo[2]:hi[2], l in lo[3]:hi[3]
            push!(get!(loc.buckets, (i, j, l), Int[]), t)
        end
    end
    return loc
end

sphere_cell(loc::SphereLocator, p) = ntuple(c -> floor(Int, (p[c] + 1.00005 * loc.radius) / loc.cellsize), 3)

"""
    sphere_barycentric(locator, t, s, numerics = ExactNumerics())

fmesher's barycentric coordinates of the point `s` (on the sphere) in
geodesic triangle `t`, with its fork's fix 012. In a triangle of at most a
hemisphere, they are the gnomonic coordinates: the planar barycentric
coordinates of the central projection of `s` onto the flat triangle, the
volumes `s ⋅ (sⱼ × sₖ)` of the sub-triangles opposite each vertex scaled by
the reciprocal of their sum. A point in the opposite hemisphere (a sum that
is not positive) gets `-1` for each. In a larger triangle they are the
areas of the geodesic sub-triangles (less `4πR²` where one wraps round),
scaled likewise. Official fmesher takes the geodesic areas in every
triangle; gnomonic coordinates, unlike those, agree on the edges that
triangles share, and normalising `Σᵢ wᵢ sᵢ` inverts them.
"""
sphere_barycentric(loc::SphereLocator, t::Integer, s) = sphere_barycentric(loc.vertices, loc.mesh.triangles, loc.radius, t, s)
sphere_barycentric(mesh::SphereMesh, t::Integer, s, numerics::Numerics = ExactNumerics()) =
    sphere_barycentric(mesh.vertices, mesh.triangles, mesh.radius, t, s, numerics)

function sphere_barycentric(V::AbstractMatrix, T::AbstractMatrix, R::Real, t::Integer, s,
                            numerics::Numerics = ExactNumerics())
    s0, s1, s2 = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3])
    R2 = R * R
    a = sphere_triangle_area(s0, s1, s2, R, numerics) / R2
    if a <= 2π
        b = (volume3(s1, s2, s), volume3(s2, s0, s), volume3(s0, s1, s))
        sum(b) <= 0.0 && return (-1.0, -1.0, -1.0)          # the opposite hemisphere
    else                                                  # a triangle larger than a hemisphere
        b = (sphere_triangle_area(s1, s2, s, R, numerics) / R2, sphere_triangle_area(s2, s0, s, R, numerics) / R2,
             sphere_triangle_area(s0, s1, s, R, numerics) / R2)
        b = map(x -> x > a ? x - 4π : x, b)
    end
    return b .* (1 / sum(b))
end

function locate(loc::SphereLocator, s)
    best, bestb, bestmin = 0, (0.0, 0.0, 0.0), -Inf
    T, V = loc.mesh.triangles, loc.vertices
    for t in get(loc.buckets, sphere_cell(loc, s), Int[])
        # A point behind a triangle's plane is not in it, though its geodesic
        # coordinates there can all be positive (on coarse meshes).
        s0, s1, s2 = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3])
        dot3(cross3(s1 .- s0, s2 .- s0), s) > 0 || continue
        b = sphere_barycentric(loc, t, s)
        m = minimum(b)
        if m >= -BARYCENTRIC_TOLERANCE && m > bestmin
            best, bestb, bestmin = t, b, m
        end
    end
    return best == 0 ? nothing : (best, bestb)
end

# fmesher's locator on the sphere (locator.cc, mesh.cc): bounding boxes
# joined with those of the vertices projected radially onto the tangent plane
# at the triangle's normalised centroid; half-spaces of the planes through the
# centre (-orient3d(s0, s1, 0, s)); and a candidate triangle accepted only if
# the point is not behind it.
fm_point(L::FmesherLocator{SphereMesh}, v::Integer) = vertex3(L.mesh.vertices, v)
in_left_halfspace(::FmesherLocator{SphereMesh}, s0, s1, s) = -fm_orient3d(s0, s1, (0.0, 0.0, 0.0), s)
fm_query(::FmesherLocator{SphereMesh}, s) = (Float64(s[1]), Float64(s[2]), Float64(s[3]))
fm_barycentric(L::FmesherLocator{SphereMesh}, t, s) = sphere_barycentric(L.mesh, t, s, INLACompat())

function fm_bounding_box(mesh::SphereMesh, t::Integer)
    V, T = mesh.vertices, mesh.triangles
    s = (vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3]))
    lo, hi = fm_box(s...)
    n = (s[1] .+ s[2]) .+ s[3]
    n = n .* (1.0 / norm3(n))
    lo2, hi2 = fm_box(map(p -> p .* (1.0 / dot3(p, n)), s)...)
    return (map((a, b) -> a < b ? a : b, lo, lo2), map((a, b) -> a > b ? a : b, hi, hi2))
end

function fm_in_front(L::FmesherLocator{SphereMesh}, t, s)
    T = L.mesh.triangles
    s0, s1, s2 = fm_point(L, T[t, 1]), fm_point(L, T[t, 2]), fm_point(L, T[t, 3])
    e0, e1, e2 = s2 .- s1, s0 .- s2, s1 .- s0
    n = (cross3(e1, e2) .+ cross3(e2, e0)) .+ cross3(e0, e1)
    return dot3(n, s) >= -MESH_EPSILON
end

function point_rows3(points::AbstractMatrix)
    size(points, 2) == 3 || throw(DimensionMismatch("points on the sphere must have 3 columns"))
    return Matrix{Float64}(points)
end
point_rows3(points::AbstractVector) = [Float64(p[c]) for p in points, c in 1:3]

"""
    basis(mesh::SphereMesh, points; numerics = ExactNumerics())

The projector matrix on the sphere (fmesher's `fm_basis`): `points` is a
`k × 3` matrix (or a vector of points), projected radially onto the sphere.
As fmesher does, the mesh is scaled to the unit sphere (by its mean radius)
and the points normalised to unit length; each row then holds the
barycentric coordinates ([`sphere_barycentric`](@ref)) of its point,
negative ones set to zero and the rest renormalised. Missing (`NaN`)
coordinates give zero rows. Under [`INLACompat`](@ref) the triangle of a
point on an edge or at a vertex is the one fmesher's locator picks
([`FmesherLocator`](@ref)), so the rounding residuals of its row are
fmesher's. [`ExactNumerics`](@ref) gives a point exactly on an edge (by an
exact test on the points as given) an exact zero for the third vertex, and
a point exactly at a vertex the vertex alone.

The coordinates are gnomonic, as in fmesher with its fork's fix 012, and so
continuous across edges. Official fmesher's are ratios of geodesic areas,
which are not: a point on an edge gets different weights from the two
triangles that share it, by up to 5.1e-3 on fmesher's `globe = 3` mesh.
"""
function basis(mesh::SphereMesh, points; numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(mesh, points; numerics, kwargs...)   # groups and replicates
    rows = sphere_rows(mesh, points, numerics)
    I, J, X = Int[], Int[], Float64[]
    for (r, weights) in enumerate(rows), (v, w) in weights
        w == 0 && continue
        push!(I, r); push!(J, v); push!(X, w)
    end
    return sparse(I, J, X, length(rows), nbasis(mesh))
end

# The points as fmesher's fm_bary locates them on a sphere mesh: as given,
# then (with `onto`, under INLACompat) on the mesh's sphere, then on the unit
# sphere, with a locator on the unit-sphere vertices (fmesher's under
# INLACompat).
function sphere_location(mesh::SphereMesh, points, numerics::Numerics; onto::Bool = true)
    given = point_rows3(points)
    radius = r_mean(r_row_norms(mesh.vertices, numerics))
    V = mesh.vertices .* (1 / radius)
    compat = numerics isa INLACompat
    P = compat && onto ? (given ./ r_row_norms(given, numerics)) .* radius : given
    P = P ./ r_row_norms(P, numerics)
    loc = compat ? FmesherLocator(SphereMesh(V, mesh.triangles)) : SphereLocator(mesh, V)
    return given, P, loc
end

# fmesher's fm_bary on a sphere mesh: for each point, its row of (vertex,
# weight) pairs, in its triangle's order (empty for a point in none). With
# `onto`, fm_onto_mesh first puts the points on the mesh's sphere, as
# fmesher does when the points or the mesh have no CRS.
function sphere_rows(mesh::SphereMesh, points, numerics::Numerics; onto::Bool = true)
    given, P, loc = sphere_location(mesh, points, numerics; onto)
    compat = numerics isa INLACompat
    return map(axes(P, 1)) do r
        s = vertex3(P, r)
        none = Tuple{Int, Float64}[]
        any(isnan, s) && return none
        if compat
            t = fm_locate(loc, s)
            return t == 0 ? none : sphere_row(sphere_barycentric(loc.mesh, t, s, numerics), mesh.triangles, t)
        end
        found = locate(loc, s)
        found === nothing && return none
        t, b = found
        return sphere_row(exact_sphere_zeros(loc, t, b, vertex3(given, r)), mesh.triangles, t)
    end
end

# A row of the projector: the barycentric coordinates of a point in triangle
# t, negative ones set to zero and the rest renormalised, as (vertex, weight).
function sphere_row(b, T, t)
    w = max.(b, 0.0)
    w = w ./ sum(w)
    return [(T[t, k], w[k]) for k in 1:3]
end

# A point's coordinates with exact zeros for the vertices off the edge it lies
# on, or but the vertex it is at (exact orientation tests on the point as
# given): ExactNumerics' rows.
function exact_sphere_zeros(loc::SphereLocator, t, b, given)
    T, V = loc.mesh.triangles, loc.mesh.vertices
    v = (T[t, 1], T[t, 2], T[t, 3])
    on = ntuple(k -> det3_sign(vertex3(V, v[mod1(k + 1, 3)]), vertex3(V, v[mod1(k + 2, 3)]), given) == 0, 3)
    return ntuple(k -> on[k] ? 0.0 : b[k], 3)
end

# The exact sign of det(a, b, c), whether c lies on the plane through the
# origin, a and b: a floating-point filter, then rational arithmetic.
function det3_sign(a, b, c)
    m = (b[2] * c[3] - b[3] * c[2], b[3] * c[1] - b[1] * c[3], b[1] * c[2] - b[2] * c[1])
    d = a[1] * m[1] + a[2] * m[2] + a[3] * m[3]
    bound = abs(a[1]) * (abs(b[2] * c[3]) + abs(b[3] * c[2])) + abs(a[2]) * (abs(b[3] * c[1]) + abs(b[1] * c[3])) +
            abs(a[3]) * (abs(b[1] * c[2]) + abs(b[2] * c[1]))
    abs(d) > 8 * eps() * bound && return Int(sign(d))
    A, B, C = Rational{BigInt}.(a), Rational{BigInt}.(b), Rational{BigInt}.(c)
    return Int(sign(A[1] * (B[2] * C[3] - B[3] * C[2]) + A[2] * (B[3] * C[1] - B[1] * C[3]) +
                    A[3] * (B[1] * C[2] - B[2] * C[1])))
end

"""
    globe_points(subsegments; radius = 1, numerics = ExactNumerics())

fmesher's `fmesher_globe_points`: `10 k² + 2` points on the sphere for `k`
subsegments, in rings of constant latitude from the north pole to the south
pole (the vertices of a subdivided icosahedron, projected radially), with
the C library's `sincos` under [`INLACompat`](@ref).
"""
function globe_points(k::Integer; radius::Real = 1.0, numerics::Numerics = ExactNumerics())
    k >= 1 || throw(ArgumentError("the number of subsegments must be positive"))
    R = Float64(radius)
    points = NTuple{3, Float64}[(0.0, 0.0, R)]
    # A ring of 5m points at a colatitude, the first at longitude 2π shift/(5m).
    function ring(colatitude, m, shift)
        sθ, cθ = fmesher_sincos(numerics, colatitude)
        for j in 0:(5m - 1)
            sφ, cφ = fmesher_sincos(numerics, (shift + j) / (5.0 * m) * 2.0 * π)
            push!(points, (cφ * sθ * R, sφ * sθ * R, cθ * R))
        end
    end
    for i in 1:k
        ring(i * π / (k * 3.0), i, 0.0)
    end
    for i in 1:(k - 1)
        ring((k + i) * π / (k * 3.0), k, 0.5 * (i % 2))
    end
    for i in k:-1:1
        ring(π - i * π / (k * 3.0), i, 0.5 * (i % 2))
    end
    push!(points, (0.0, 0.0, -R))
    return [p[c] for p in points, c in 1:3]
end

fmesher_sincos(::Numerics, x::Float64) = sincos(x)
fmesher_sincos(::INLACompat, x::Float64) = libm_sincos(x)

"""
    globe_mesh(subsegments; radius = 1, numerics = ExactNumerics())

A [`SphereMesh`](@ref) on the [`globe_points`](@ref), the triangulation of
fmesher's `fm_rcdt_2d_inla(globe = subsegments)`: the convex hull of the
points, whose faces are the Delaunay triangles on the sphere. The vertices
are fmesher's; its triangles too, but in another order and, where four
points are co-circular, possibly split along the other diagonal, so the
finite element matrices agree with fmesher's to rounding.
"""
globe_mesh(k::Integer; radius::Real = 1.0, numerics::Numerics = ExactNumerics()) =
    (V = globe_points(k; radius, numerics); SphereMesh(V, convex_hull_triangles(V)))

# The triangular faces of the convex hull of points in general position
# around the origin (each point a vertex), counter-clockwise from outside,
# by incremental insertion.
function convex_hull_triangles(V::AbstractMatrix{Float64})
    n = size(V, 1)
    n >= 4 || throw(ArgumentError("a hull needs at least four points"))
    p(i) = vertex3(V, i)
    orient(a, b, c, d) = volume3(p(a) .- p(d), p(b) .- p(d), p(c) .- p(d))     # > 0 if d is below abc
    # A first tetrahedron.
    a, b = 1, 2
    c = findfirst(i -> norm3(cross3(p(b) .- p(a), p(i) .- p(a))) > 1e-12, 3:n) + 2
    d = findfirst(i -> abs(orient(a, b, c, i)) > 1e-12, 1:n)
    orient(a, b, c, d) < 0 && ((b, c) = (c, b))
    faces = Set{NTuple{3, Int}}([(a, b, c), (a, d, b), (b, d, c), (c, d, a)])
    for i in 1:n
        i in (a, b, c, d) && continue
        visible = [f for f in faces if orient(f..., i) < -1e-14]
        isempty(visible) && continue
        edges = Dict{NTuple{2, Int}, Int}()
        for f in visible, (u, v) in ((f[1], f[2]), (f[2], f[3]), (f[3], f[1]))
            edges[(u, v)] = get(edges, (u, v), 0) + 1
        end
        setdiff!(faces, visible)
        for ((u, v), _) in edges
            haskey(edges, (v, u)) && continue               # interior to the visible region
            push!(faces, (u, v, i))
        end
    end
    return [f[k] for f in sort!(collect(faces)), k in 1:3]
end
