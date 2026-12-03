# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Transformations between coordinate reference systems: fmesher's
# fm_transform (R/crs.R: fm_transform.matrix, fm_transform_raw,
# fm_crs_bounds_check, fm_crs_transform_oblique, fm_rotmat3213 and
# fm_rotmat3123, and its methods for meshes, segments and lattices),
# fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes, with PROJ's
# transformations from the extension INLAProjExt.
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    crs(x)

The coordinate reference system ([`CRS`](@ref)) of a mesh,
[`Segments`](@ref), a [`Lattice2D`](@ref) or a sampler ([`Polygon`](@ref),
[`Polyline`](@ref) or [`MultiPoint`](@ref)) (of a [`TensorSpace`](@ref),
its first space's), or `nothing` (fmesher's `fm_crs`). It is GeoInterface's
`crs` (the same function, which Rasters.jl and other packages export): of
other GeoInterface geometries it gives their CRS as GeoFormatTypes values,
which [`CRS`](@ref) reads.
"""
crs(x::Union{TriangleMesh, SphereMesh, Segments, Lattice2D, Polygon, Polyline, MultiPoint}) = x.crs
crs(t::TensorSpace) = crs(first(t.spaces))

"""
    set_crs(x, crs)

`x`, a mesh, [`Segments`](@ref), a [`Lattice2D`](@ref) or a sampler
([`Polygon`](@ref), [`Polyline`](@ref) or [`MultiPoint`](@ref)), with its
coordinate reference system set to `crs` (a [`CRS`](@ref) or `nothing`)
and its coordinates unchanged (fmesher's `fm_crs<-`); [`transform_crs`](@ref)
transforms them.
"""
set_crs(m::TriangleMesh, c::Union{Nothing, CRS}) =
    TriangleMesh(m.vertices, m.triangles; crs = c,
                 segments = m.segments === nothing ? nothing : map(s -> set_crs(s, c), m.segments))
set_crs(m::SphereMesh, c::Union{Nothing, CRS}) =
    SphereMesh(m.vertices, m.triangles; crs = c,
               segments = m.segments === nothing ? nothing : map(s -> set_crs(s, c), m.segments))
set_crs(s::Segments, c::Union{Nothing, CRS}) = Segments(s.loc, s.idx, s.group, s.boundary, c)
set_crs(l::Lattice2D, c::Union{Nothing, CRS}) = Lattice2D(l.x, l.y, l.dims, l.loc, set_crs(l.boundary, c), l.units, c)
set_crs(p::Polygon, c::Union{Nothing, CRS}) = Polygon(p.rings; crs = c)
set_crs(p::Polyline, c::Union{Nothing, CRS}) = Polyline(p.parts; crs = c)
set_crs(p::MultiPoint, c::Union{Nothing, CRS}) = MultiPoint(p.coordinates; crs = c)

detect_manifold(::TriangleMesh) = :R2
detect_manifold(::SphereMesh) = :S2
detect_manifold(::IntervalMesh) = :R1

"""
    transform_crs(x, crs; from = crs(x), passthrough = false, numerics = ExactNumerics())

`x` transformed from the coordinate reference system `from` to `crs`
(fmesher's `fm_transform`): points (a `k × 2` or `k × 3` matrix), a
[`TriangleMesh`](@ref) or [`SphereMesh`](@ref), [`Segments`](@ref), a
[`Lattice2D`](@ref), or a [`Polygon`](@ref), [`Polyline`](@ref) or
[`MultiPoint`](@ref) (or any GeoInterface geometry, from its CRS, as the
package's `Polygon`, `Polyline` or `MultiPoint`; a point as a one-point
`MultiPoint`). Meshes, segments, lattices and samplers carry their
CRS ([`crs`](@ref)) and get `crs`; a mesh whose vertices land on a sphere
becomes a `SphereMesh`, and one in a plane a `TriangleMesh`. If `from` or
`crs` is `nothing`, `x` is returned as it is with `passthrough`, and
otherwise it is an error. Needs Proj.jl (`using Proj`).

As in fmesher:

* points outside the bounds of `from` ([`crs_bounds`](@ref)) are `NaN`, as
  are those PROJ cannot transform; longitudes beyond ±180° are wrapped
  first;
* geocentric coordinates have three columns and others two (a height is
  dropped);
* with an oblique rotation ([`CRS`](@ref)), and between a sphere and an
  ellipsoid or sphere of another radius, points pass through the unit
  sphere: to longitude and latitude on `from`'s ellipsoid, read as on the
  unit sphere and made geocentric, rotated out of `from`'s oblique
  orientation and into `crs`'s, and back to longitude and latitude, read as
  on `crs`'s ellipsoid. This maps a sphere of one radius onto another
  (`:sphere` onto `:globe`, `:longlat_norm` onto `:mollweide_globe`) by its
  angles.

Under [`INLACompat`](@ref) these are fmesher's steps, with its fork's fixes
023 and 024: PROJ's for each transformation, R's arithmetic for the
rotations and fmesher's polygons for the bounds (an ellipse of 1000
points); between ellipsoids of different radii, neither of them a sphere,
PROJ alone, with its datum transformation; and the vertices of polygons,
lines and multipoints as points. (Official fmesher takes the unit sphere
between any two ellipsoids of different radii, losing PROJ's datum
transformation, from WGS 84 to the British National Grid, `"EPSG:27700"`,
some 100 m; and transforms sf geometries other than points with sf's
`st_transform`, without the bounds, the oblique rotations, and the path
through the unit sphere.) [`ExactNumerics`](@ref) passes through the
geocentric step only to rotate, and tests the ellipse's bounds exactly.
"""
function transform_crs(x::AbstractMatrix{<:Real}, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = nothing,
                       passthrough::Bool = false, numerics::Numerics = ExactNumerics())
    X = Matrix{Float64}(x)
    if from === nothing || to === nothing
        passthrough && return X
        throw(ArgumentError(from === nothing ? "the points have no CRS: give it as `from`" : "no target CRS"))
    end
    size(X, 2) in (2, 3) || throw(DimensionMismatch("points need 2 or 3 coordinates"))
    require_proj("Transforming between CRSs")
    ok = is_geocentric(from) ? trues(size(X, 1)) : within_crs_bounds!(X, from, numerics)
    Y = transform_points(X[ok, :], from, to, numerics)
    all(ok) && return Y
    out = fill(NaN, size(X, 1), size(Y, 2))
    out[ok, :] .= Y
    return out
end

function transform_crs(m::Union{TriangleMesh, SphereMesh}, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = m.crs,
                       passthrough::Bool = false, numerics::Numerics = ExactNumerics())
    V = transform_crs(m.vertices, to; from, passthrough, numerics)
    manifold = size(V, 2) == 2 ? :R2 : mesh_manifold(V, to)
    segments = m.segments === nothing ? nothing :
               map(s -> transform_crs(s, to; from, passthrough, numerics), m.segments)
    manifold === :R2 && return TriangleMesh(V[:, 1:2], m.triangles; crs = to, segments)
    manifold === :S2 && return SphereMesh(V, m.triangles; crs = to, segments)
    throw(ArgumentError("the transformed vertices lie neither in a plane nor on a sphere"))
end

function transform_crs(s::Segments, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = s.crs,
                       passthrough::Bool = false, numerics::Numerics = ExactNumerics())
    loc = transform_crs(s.loc, to; from, passthrough, numerics)
    return Segments(loc; idx = s.idx, group = s.group, boundary = s.boundary, crs = to)
end

function transform_crs(l::Lattice2D, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = l.crs,
                       passthrough::Bool = false, numerics::Numerics = ExactNumerics())
    loc = transform_crs(l.loc, to; from, passthrough, numerics)
    boundary = transform_crs(l.boundary, to; from, passthrough, numerics)
    return Lattice2D(l.x, l.y, l.dims, loc, boundary, l.units, to)
end

transform_crs(p::Polygon, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = p.crs, kwargs...) =
    Polygon([transform_crs(r, to; from, kwargs...) for r in p.rings]; crs = to)
transform_crs(p::Polyline, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = p.crs, kwargs...) =
    Polyline([transform_crs(r, to; from, kwargs...) for r in p.parts]; crs = to)
transform_crs(p::MultiPoint, to::Union{Nothing, CRS}; from::Union{Nothing, CRS} = p.crs, kwargs...) =
    MultiPoint(transform_crs(p.coordinates, to; from, kwargs...); crs = to)


# fmesher's manifold of a mesh's vertices: a plane (z = 0, but on the sphere
# for a geocentric CRS), a sphere, or neither.
function mesh_manifold(V::Matrix{Float64}, c::Union{Nothing, CRS})
    all(z -> abs(z) < 1e-10, view(V, :, 3)) && return is_geocentric(c) ? :S2 : :R2
    return points_manifold(V, :M2)
end

# Whether points lie within a CRS's bounds (fmesher's fm_crs_bounds_check),
# longitudes first wrapped into [-180, 180].
function within_crs_bounds!(X::Matrix{Float64}, c::CRS, numerics::Numerics)
    bounds = crs_bounds(c; numerics)
    if projection_type(c) === :longlat
        for i in axes(X, 1)
            λ = X[i, 1]
            (λ < -180 || λ > 180) && (X[i, 1] = mod(λ + 180, 360) - 180)
        end
    end
    all(isfinite, bounds.xlim) && all(isfinite, bounds.ylim) || return trues(size(X, 1))
    if numerics isa INLACompat
        ring = vcat(bounds.polygon, bounds.polygon[1:1, :])
        return BitVector([ring_location(ring, (X[i, 1], X[i, 2])) !== :outside for i in axes(X, 1)])
    end
    (x0, x1), (y0, y1) = bounds.xlim, bounds.ylim
    bounds.type === :rectangle && return BitVector([x0 <= X[i, 1] <= x1 && y0 <= X[i, 2] <= y1 for i in axes(X, 1)])
    (a, b), (cx, cy) = bounds.axis, bounds.center
    return BitVector([((X[i, 1] - cx) / a)^2 + ((X[i, 2] - cy) / b)^2 <= 1 for i in axes(X, 1)])
end

function transform_points(X::Matrix{Float64}, from::CRS, to::CRS, numerics::Numerics)
    source, target = without_oblique(from), without_oblique(to)
    rotate = from.oblique !== nothing || to.oblique !== nothing
    r0, r1 = ellipsoid_radius(from), ellipsoid_radius(to)
    compat = numerics isa INLACompat
    # PROJ between ellipsoids alone (fmesher's fork's fix 023 under INLACompat).
    if !rotate && (r0 == r1 || !on_sphere(from) && !on_sphere(to))
        return proj_step(X, source, target)
    end
    if !compat && !rotate
        X = proj_step(X, source, longlat_on(r0, numerics))
        return proj_step(X, longlat_on(r1, numerics), target)
    end
    sphere, longlat = CRS(:sphere; numerics), CRS(:longlat_norm; numerics)
    current = source
    if source != sphere
        if r0 != 1
            X = proj_step(X, current, longlat_on(r0, numerics))
            current = longlat
        end
        X = proj_step(X, current, sphere)
        current = sphere
    end
    from.oblique === nothing || (X = oblique_rotation(X, from.oblique, false, numerics))
    to.oblique === nothing || (X = oblique_rotation(X, to.oblique, true, numerics))
    if r1 != 1
        X = proj_step(X, current, longlat)
        current = longlat_on(r1, numerics)
    end
    return proj_step(X, current, target)
end

on_sphere(c::CRS) = wkt_on_sphere(wkt_tree(c.wkt))

# fmesher's longlat_norm on a sphere of the radius.
longlat_on(radius::Float64, numerics::Numerics) = set_ellipsoid_radius(CRS(:longlat_norm; numerics), radius; numerics)

# One transformation by PROJ (fmesher's fm_transform_raw): a zero height
# added for geocentric coordinates, and the third coordinate dropped from
# others.
function proj_step(X::Matrix{Float64}, from::CRS, to::CRS)
    geocentric = is_geocentric(to)
    geocentric && size(X, 2) == 2 && (X = hcat(X, zeros(size(X, 1))))
    size(X, 1) == 0 && return zeros(0, geocentric ? 3 : 2)
    Y = proj_points(from.wkt, to.wkt, X)
    return !geocentric && size(Y, 2) == 3 ? Y[:, 1:2] : Y
end

# fmesher's oblique rotations of geocentric points: into the orientation
# (rotations by -o₁ about z, o₂ about y, -o₃ about x and -o₄ about z) or out
# of it, as R multiplies the matrices (its reference BLAS: each entry a
# sequence of fused multiply-adds).
function oblique_rotation(X::Matrix{Float64}, oblique::NTuple{4, Float64}, into::Bool, numerics::Numerics)
    signs = into ? (-1, 1, -1, -1) : (1, -1, 1, 1)
    a = map((s, o) -> s * o * π / 180, signs, oblique)
    R = into ? foldl(r_matprod, (rotation_z(a[1], numerics), rotation_y(a[2], numerics),
                                  rotation_x(a[3], numerics), rotation_z(a[4], numerics))) :
               foldl(r_matprod, (rotation_z(a[4], numerics), rotation_x(a[3], numerics),
                                  rotation_y(a[2], numerics), rotation_z(a[1], numerics)))
    return r_matprod(X, R)
end

rotation_cos_sin(θ, ::INLACompat) = (libm_cos(θ), libm_sin(θ))
rotation_cos_sin(θ, ::Numerics) = (cos(θ), sin(θ))
rotation_z(θ, numerics) = ((c, s) = rotation_cos_sin(θ, numerics); [c s 0; -s c 0; 0 0 1])
rotation_y(θ, numerics) = ((c, s) = rotation_cos_sin(θ, numerics); [c 0 -s; 0 1 0; s 0 c])
rotation_x(θ, numerics) = ((c, s) = rotation_cos_sin(θ, numerics); [1 0 0; 0 c s; 0 -s c])

function r_matprod(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    C = zeros(size(A, 1), size(B, 2))
    for j in axes(B, 2), l in axes(A, 2), i in axes(A, 1)
        C[i, j] = fma(B[l, j], A[i, l], C[i, j])
    end
    return C
end
