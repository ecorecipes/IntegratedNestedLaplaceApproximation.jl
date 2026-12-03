# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Raw bases of functions of a mesh's coordinates: fmesher's fm_raw_basis
# (R/basis.R, with internal_spline_mesh_1d) and its C++ spherical harmonics
# and spherical B-splines (spherical_harmonics, legendre_array,
# legendre_array_e and spherical_bsplines1 in src/basis.cc, built without
# GSL), fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes. Docs: docs/src/guide/inlabru_coverage.md.

const M_2_SQRT_PI = 3.5449077018110320546     # fmesher's 2√π
const FM_SQRT2 = 1.41421356237309504880

"""
    raw_basis(mesh; type = :bspline, n = 3, degree = 2, knots = :uniform_area,
              rotation_invariant = true, boundary = :free, free_clamped = true,
              numerics = ExactNumerics())

A basis of functions of the coordinates of a mesh's vertices (fmesher's
`fm_raw_basis`, R-INLA's `inla.mesh.basis`), one column per function, for
use as covariates (e.g. in non-stationary SPDE models):

* `type = :harmonics` on a [`SphereMesh`](@ref): the real spherical
  harmonics up to order `n`, orthonormal over the unit sphere scaled by
  `√(4π)`; with `rotation_invariant`, only the zonal ones (functions of the
  latitude, `n + 1` of them), else all `(n + 1)²`, in fmesher's order.
* `type = :bspline` on a `SphereMesh`: `n` B-splines of degree `degree` in
  `z = sin(latitude)`, with knots equally spaced in `z` (`knots =
  :uniform_area`) or in latitude (`:uniform_latitude`), at the vertices'
  `z` on the unit sphere, as in fmesher with its fork's fix 028 (official
  fmesher takes `z` as given, so that on a sphere of another radius than 1
  the B-splines are wrong).
* `type = :bspline` on an [`IntervalMesh`](@ref) or a [`TriangleMesh`](@ref):
  the B-splines of a 1-D mesh of `n` functions of degree `degree`, with
  `boundary` and `free_clamped` (see [`IntervalMesh`](@ref)), over the
  mesh's interval, or their products over the range of each coordinate
  (`n`, `degree`, `boundary` and `free_clamped` one value or a pair), as a
  sparse matrix.

Under `INLACompat` the C library's trigonometry is fmesher's.
"""
function raw_basis(mesh::AbstractMesh; type::Symbol = :bspline, n = 3, degree = 2, knots::Symbol = :uniform_area,
                   rotation_invariant::Bool = true, boundary = :free, free_clamped = true,
                   numerics::Numerics = ExactNumerics())
    type in (:bspline, :harmonics) || throw(ArgumentError("type must be :bspline or :harmonics, not :$type"))
    knots in (:uniform_area, :uniform_latitude) ||
        throw(ArgumentError("knots must be :uniform_area or :uniform_latitude, not :$knots"))
    if type === :harmonics
        mesh isa SphereMesh || throw(ArgumentError("spherical harmonics need a SphereMesh"))
        U = mesh.vertices ./ r_row_norms(mesh.vertices, numerics)
        return spherical_harmonics(U, Int(n), rotation_invariant, numerics)
    end
    if mesh isa SphereMesh
        rotation_invariant || @warn "Only rotation invariant B-splines are supported on the sphere, as in fmesher."
        z = mesh.vertices[:, 3] ./ r_row_norms(mesh.vertices, numerics)
        m = Int(n)
        return spherical_bsplines(z, m, max(0, min(m - 1, Int(degree))), knots === :uniform_latitude, numerics)
    end
    pair(x) = x isa Union{Tuple, AbstractVector} ? (x[1], x[end]) : (x, x)
    if mesh isa IntervalMesh
        spline = spline_mesh(mesh.interval, n, degree, boundary, free_clamped)
        return basis(spline, mesh.knots; numerics)
    end
    mesh isa TriangleMesh || throw(ArgumentError("B-spline bases need an IntervalMesh, a TriangleMesh or a SphereMesh"))
    ns, ds, bs, cs = pair(n), pair(degree), pair(boundary), pair(free_clamped)
    axis(k) = spline_mesh(extrema(view(mesh.vertices, :, k)), ns[k], ds[k], bs[k], cs[k])
    return row_kron(basis(axis(2), mesh.vertices[:, 2]; numerics), basis(axis(1), mesh.vertices[:, 1]; numerics))
end

# fmesher's internal_spline_mesh_1d: a 1-D mesh of `m` basis functions of
# the degree on the interval, its knots by R's seq.
function spline_mesh(interval, m::Integer, degree::Integer, boundary, free_clamped)
    boundary = Symbol(boundary)
    boundary in MESH_BOUNDARY_CONDITIONS || throw(ArgumentError("unknown boundary condition :$boundary"))
    0 <= degree <= 2 || throw(ArgumentError("B-spline bases have degree 0, 1 or 2"))
    few = ArgumentError("$m basis functions of degree $degree with $boundary ends make a single constant function " *
                        "(fmesher's degenerate case), which is not supported")
    if degree <= 1
        knots = Dict(:neumann => m, :dirichlet => m + 2, :free => m, :cyclic => m + 1)[boundary]
        knots < 2 && throw(few)
    else
        knots = Dict(:neumann => m + 1, :dirichlet => m + 1, :free => m - 1, :cyclic => m)[boundary]
        (boundary in (:free, :cyclic) && m <= 1) && throw(few)
        # Two free degree-2 functions are those of degree 1, as in fmesher.
        boundary === :free && m == 2 && ((knots, degree) = (2, 1))
    end
    lo, hi = Float64.(interval)
    return IntervalMesh(r_seq(lo, hi, knots); degree, boundary, free_clamped = Bool(free_clamped))
end

# fmesher's sin and cos: the C library's under INLACompat.
fmesher_sin(::INLACompat, x::Float64) = libm_sin(x)
fmesher_sin(::Numerics, x::Float64) = sin(x)
fmesher_cos(::INLACompat, x::Float64) = libm_cos(x)
fmesher_cos(::Numerics, x::Float64) = cos(x)

# The normalised associated Legendre functions P_n^m(z) (scaled as GSL's
# SPHARM normalisation) for n up to `order`, as fmesher's legendre_array (the
# zonal ones, m = 0) or legendre_array_e (all, with the Condon-Shortley
# phase): element n(n + 1)/2 + m + 1, or n + 1 when zonal.
function legendre_values(order::Int, z::Float64, zonal::Bool)
    index(n, m) = zonal ? n + 1 : (n * (n + 1)) ÷ 2 + m + 1
    P = zeros(zonal ? order + 1 : ((order + 2) * (order + 1)) ÷ 2)
    if order <= 0
        P[1] = 1.0 / M_2_SQRT_PI
        return P
    end
    P[1] = 1.0
    for m in 0:(zonal ? 0 : order)
        if m >= 1
            P[index(m, m)] = -1.0 * (2.0 * m - 1.0) * sqrt(fma(-z, z, 1.0)) * P[index(m - 1, m - 1)]
        end
        m < order || continue
        P[index(m + 1, m)] = (2.0 * m + 1.0) * z * P[index(m, m)]
        for k in (m + 2):order
            P[index(k, m)] = fma((2.0 * k - 1.0) * z, P[index(k - 1, m)], -((k + m - 1.0) * P[index(k - 2, m)])) / (k - m)
        end
    end
    for k in 0:order
        if zonal
            P[index(k, 0)] *= sqrt(2.0 * k + 1.0) / M_2_SQRT_PI
            continue
        end
        scaling = (2.0 * k + 1.0) / M_2_SQRT_PI / M_2_SQRT_PI
        for m in 0:k
            m > 0 && (scaling *= 1 / Float64(k + m) / Float64(k - m + 1))
            P[index(k, m)] *= sqrt(scaling)
        end
    end
    return P
end

# fmesher's spherical_harmonics at unit vectors (rows of U).
function spherical_harmonics(U::AbstractMatrix{Float64}, order::Int, zonal::Bool, numerics::Numerics)
    order >= 0 || throw(ArgumentError("the order of spherical harmonics must be non-negative"))
    nrow = size(U, 1)
    H = zeros(nrow, zonal ? order + 1 : (order + 1)^2)
    for i in 1:nrow
        P = legendre_values(order, U[i, 3], zonal)
        if zonal
            for k in 0:order
                H[i, k + 1] = M_2_SQRT_PI * P[k + 1]
            end
            continue
        end
        φ = fmesher_atan2(numerics, U[i, 2], U[i, 1])
        index(n, m) = (n * (n + 1)) ÷ 2 + m + 1
        for k in 0:order
            H[i, k * (k + 1) + 1] = M_2_SQRT_PI * P[index(k, 0)]
        end
        for m in 1:order
            s = M_2_SQRT_PI * FM_SQRT2 * fmesher_sin(numerics, -(m * φ))
            c = M_2_SQRT_PI * FM_SQRT2 * fmesher_cos(numerics, m * φ)
            for k in m:order
                H[i, k * (k + 1) - m + 1] = s * P[index(k, m)]
                H[i, k * (k + 1) + m + 1] = c * P[index(k, m)]
            end
        end
    end
    return H
end

# fmesher's spherical_bsplines1: `n` B-splines of the degree in z, by de
# Boor's algorithm on knots in [-1, 1] (equally spaced, or spaced as
# sin(latitude) with `uniform_latitude`).
function spherical_bsplines(z::AbstractVector{Float64}, n::Int, degree::Int, uniform_latitude::Bool, numerics::Numerics)
    n >= 1 || throw(ArgumentError("spherical B-splines need at least one function"))
    knots = fill(-1.0, n + degree + 1)
    for i in (degree + 1):(n - 1)
        knots[i + 1] = fma(Float64(i - degree) / Float64(n - degree), 2.0, -1.0)
        uniform_latitude && (knots[i + 1] = fmesher_sin(numerics, knots[i + 1] * π / 2.0))
    end
    knots[(n + 1):end] .= 1.0
    B = zeros(length(z), n)
    for (r, s) in enumerate(z)
        interval = degree
        while interval + 1 < n && s >= knots[interval + 2]
            interval += 1
        end
        control = [Float64.(1:n .== i + interval - degree + 1) for i in 0:degree]
        for k in 1:degree, i in degree:-1:k
            right = knots[i + interval - k + 2]
            s1 = (right - s) / (right - knots[i + interval - degree + 1])
            s2 = 1.0 - s1
            control[i + 1] = fma.(s1, control[i], s2 .* control[i + 1])
        end
        B[r, :] = control[degree + 1]
    end
    return B
end
