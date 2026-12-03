# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Lattices: regular grids of points over a planar or map domain, or in N
# dimensions, and fmesher's map projections of the sphere. Follows fmesher's
# fm_lattice_2d and fm_mesh_2d_map (R/lattice_2d.R) and fm_lattice_Nd
# (R/lattice_Nd.R), fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes.
# Docs: docs/src/guide/inlabru_coverage.md.

const MAP_PROJECTIONS = (:default, :longlat, :longsinlat, :mollweide)

check_projection(p::Symbol) =
    p in MAP_PROJECTIONS ? p : throw(ArgumentError("unknown projection :$p; use one of $MAP_PROJECTIONS"))

"""
    lattice_axis(lo, hi, n, numerics = ExactNumerics())

`n` equally spaced values from `lo` to `hi`: under [`INLACompat`](@ref) as
R's `seq(lo, hi, length.out = n)` computes them (fmesher's lattices), under
[`ExactNumerics`](@ref) correctly rounded (Julia's `range`).
"""
function lattice_axis(lo::Real, hi::Real, n::Integer, numerics::Numerics = ExactNumerics())
    n >= 0 || throw(ArgumentError("an axis needs a non-negative number of values"))
    lo, hi = Float64(lo), Float64(hi)
    isfinite(lo) && isfinite(hi) || throw(ArgumentError("axis limits must be finite"))
    numerics isa INLACompat && return r_seq(lo, hi, n)
    return n <= 1 ? fill(lo, n) : collect(range(lo, hi; length = n))
end

"""
    map_limits(projection, loc = nothing)

The extent of a map of the sphere (fmesher's `fm_mesh_2d_map_lim`), as
`(xlim, ylim)`: `(-180, 180) × (-90, 90)` degrees for `:longlat`,
`(-180, 180) × (-1, 1)` for `:longsinlat` (longitude and the sine of the
latitude) and `(-2, 2) × (-1, 1)` for `:mollweide`. For `:default` (no
projection) it is the range of the points `loc`, or the unit square.
"""
function map_limits(projection::Symbol, loc = nothing)
    check_projection(projection)
    projection === :longlat && return (xlim = (-180.0, 180.0), ylim = (-90.0, 90.0))
    projection === :longsinlat && return (xlim = (-180.0, 180.0), ylim = (-1.0, 1.0))
    projection === :mollweide && return (xlim = (-2.0, 2.0), ylim = (-1.0, 1.0))
    loc === nothing && return (xlim = (0.0, 1.0), ylim = (0.0, 1.0))
    finite(k) = filter(!isnan, view(loc, :, k))
    return (xlim = extrema(finite(1)), ylim = extrema(finite(2)))
end

# The trigonometry of the maps: the C library's, after R's conversion of
# degrees, under INLACompat; Julia's (in degrees where it is exact at
# multiples of 90°) otherwise.
map_sin(::Numerics, x::Float64) = sin(x)
map_sin(::INLACompat, x::Float64) = libm_sin(x)
map_cos(::Numerics, x::Float64) = cos(x)
map_cos(::INLACompat, x::Float64) = libm_cos(x)
map_atan2(::Numerics, y::Float64, x::Float64) = atan(y, x)
map_atan2(::INLACompat, y::Float64, x::Float64) = libm_atan2(y, x)
sincos_degrees(::Numerics, d::Float64) = sincosd(d)
sincos_degrees(n::INLACompat, d::Float64) = (r = d * π / 180; (map_sin(n, r), map_cos(n, r)))
atan_degrees(::Numerics, y::Float64, x::Float64) = atand(y, x)
atan_degrees(n::INLACompat, y::Float64, x::Float64) = map_atan2(n, y, x) * 180 / π
asin_degrees(::Numerics, z::Float64) = asind(z)
asin_degrees(::INLACompat, z::Float64) = libm_asin(z) * 180 / π

"""
    mesh_2d_map(loc, projection; inverse = true, numerics = ExactNumerics())

fmesher's `fm_mesh_2d_map`: maps of the unit sphere. With `inverse = true`,
the points of the map `loc` (a `k × 2` matrix) are mapped to the sphere
(a `k × 3` matrix); otherwise points on the unit sphere (`k × 3`) are mapped
to the map. The projections are `:default` (none: `loc` is returned),
`:longlat` (longitude and latitude in degrees), `:longsinlat` (longitude
and the sine of the latitude, an equal-area map) and `:mollweide`
(Mollweide's equal-area projection, scaled to `[-2, 2] × [-1, 1]`; points
outside its ellipse map to `NaN`). Under [`INLACompat`](@ref) the
arithmetic is R's, with the C library's trigonometric functions.
"""
function mesh_2d_map(loc::AbstractMatrix{<:Real}, projection::Symbol; inverse::Bool = true,
                     numerics::Numerics = ExactNumerics())
    check_projection(projection)
    projection === :default && return Matrix{Float64}(loc)
    need = inverse ? 2 : 3
    size(loc, 2) >= need || throw(DimensionMismatch("the points need at least $need coordinates"))
    rows = [ntuple(c -> Float64(loc[i, c]), need) for i in axes(loc, 1)]
    mapped = if projection === :mollweide
        inverse ? map(p -> mollweide_to_sphere(p, numerics), rows) : map(p -> sphere_to_mollweide(p, numerics), rows)
    elseif inverse
        map(rows) do (lon, v)
            sλ, cλ = sincos_degrees(numerics, lon)
            projection === :longlat || (cφ = sqrt(max(0.0, 1 - v * v)); return (cλ * cφ, sλ * cφ, v))
            sφ, cφ = sincos_degrees(numerics, v)
            return (cλ * cφ, sλ * cφ, sφ)
        end
    else
        map(rows) do (x, y, z)
            lon = atan_degrees(numerics, y, x)
            return projection === :longlat ? (lon, asin_degrees(numerics, max(-1.0, min(1.0, z)))) : (lon, z)
        end
    end
    return [p[c] for p in mapped, c in 1:(inverse ? 3 : 2)]
end

function mollweide_to_sphere((x, y), numerics)
    x * x + 4 * (y * y) <= 4 || return (NaN, NaN, NaN)
    cosθ = sqrt(max(0.0, 1 - y * y))
    θ = map_atan2(numerics, y, cosθ)
    sinφ = (2 * θ + map_sin(numerics, 2 * θ)) / π
    cosφ = sqrt(max(0.0, 1 - sinφ * sinφ))
    λ = cosθ == 0 ? π / 2 * sign(θ) : x * π / 2 / cosθ
    return (map_cos(numerics, λ) * cosφ, map_sin(numerics, λ) * cosφ, sinφ)
end

# Newton's method for the auxiliary angle θ: 2θ + sin 2θ = π sin φ, as
# fmesher iterates it (at most 20 steps, until a step is at most 1e-14).
function sphere_to_mollweide((x, y, z), numerics)
    λ = map_atan2(numerics, y, x)
    z = min(1.0, max(-1.0, z))
    sinθ = z
    cosθ = sqrt(max(0.0, 1 - sinθ * sinθ))
    iterate = cosθ > 0
    for _ in 1:20
        iterate || break
        δ = (map_atan2(numerics, sinθ, cosθ) + sinθ * cosθ - π / 2 * z) / (2 * cosθ)
        sinθ -= δ
        cosθ = sqrt(1 - sinθ * sinθ)
        iterate = abs(δ) > 1e-14
    end
    return (2 * λ / π * cosθ, sinθ)
end

"""
    Lattice2D(x, y; units = :default, crs = nothing, numerics = ExactNumerics())
    Lattice2D(X, Y, Z = nothing; units = :default, crs = nothing, numerics = ExactNumerics())
    Lattice2D(; dims = (2, 2), xlim, ylim, units = :default, crs = nothing, numerics = ExactNumerics())

A lattice of points (fmesher's `fm_lattice_2d`):

* the points `(xᵢ, yⱼ)` of two axes (sorted), with `x` varying fastest:
  point `i + (j - 1) nx` (R's `expand.grid` order);
* or the points of coordinate matrices `X`, `Y` (and `Z`) of equal size, a
  curvilinear grid, in column-major order (then `x` and `y` are empty);
* or `dims` equally spaced values (see [`lattice_axis`](@ref)) over
  `xlim` and `ylim`, by default the extent of the `units` (see
  [`map_limits`](@ref)) or the bounds of the `crs` (see
  [`crs_bounds`](@ref)).

`units` other than `:default` are map coordinates of the unit sphere
([`mesh_2d_map`](@ref)): the lattice's points `loc` are then on the
sphere (`n × 3`), for evaluating fields on a [`SphereMesh`](@ref). The
lattice's `boundary` holds the segments along its edges as fmesher builds
them: a closed [`Segments`](@ref) boundary, counter-clockwise from the first
point, in groups 1–4 (the bottom, right, top and left edges). As a function
space it has the bilinear basis functions of its points (see
[`basis(::Lattice2D, ::Any)`](@ref)). With a
coordinate reference system `crs` ([`CRS`](@ref); `units` must then be
`:default`), the points are in its coordinates, and [`transform_crs`](@ref)
transforms them (fmesher's `fm_lattice_2d` with `crs`).

An axis with repeated or missing (`NaN`) values is an error under
[`INLACompat`](@ref), as repeated values are in fmesher with its fork's fix
009 (official fmesher builds an invalid lattice: its `dims` count them, and
its points are recycled). [`ExactNumerics`](@ref) drops them.
"""
struct Lattice2D <: AbstractMesh
    x::Vector{Float64}
    y::Vector{Float64}
    dims::NTuple{2, Int}
    loc::Matrix{Float64}
    boundary::Segments
    units::Symbol
    crs::Union{Nothing, CRS}
end

function Lattice2D(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; units::Symbol = :default,
                   crs::Union{Nothing, CRS} = nothing, numerics::Numerics = ExactNumerics())
    ux, uy = lattice_values(x, numerics), lattice_values(y, numerics)
    dims = (length(ux), length(uy))
    plane = hcat(repeat(ux, dims[2]), repeat(uy; inner = dims[1]))
    return lattice_2d(ux, uy, dims, plane, units, crs, numerics)
end

function Lattice2D(X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, Z::Union{Nothing, AbstractMatrix{<:Real}} = nothing;
                   units::Symbol = :default, crs::Union{Nothing, CRS} = nothing, numerics::Numerics = ExactNumerics())
    size(X) == size(Y) && (Z === nothing || size(Z) == size(X)) ||
        throw(DimensionMismatch("the coordinate matrices must have equal sizes"))
    plane = Z === nothing ? hcat(vec(X), vec(Y)) : hcat(vec(X), vec(Y), vec(Z))
    return lattice_2d(Float64[], Float64[], size(X), Matrix{Float64}(plane), units, crs, numerics)
end

function Lattice2D(; dims = (2, 2), xlim = nothing, ylim = nothing, units::Symbol = :default,
                   crs::Union{Nothing, CRS} = nothing, numerics::Numerics = ExactNumerics())
    n = grid_dims(dims)
    limits = crs === nothing ? map_limits(units) : crs_bounds(crs; numerics)
    xlim, ylim = something(xlim, limits.xlim), something(ylim, limits.ylim)
    all(isfinite, (xlim..., ylim...)) ||
        throw(ArgumentError("the coordinates of the CRS are unbounded: give the lattice's xlim and ylim"))
    x = lattice_axis(xlim..., n[1], numerics)
    y = lattice_axis(ylim..., n[2], numerics)
    return Lattice2D(x, y; units, crs, numerics)
end

# An axis's values, sorted. Repeated values are an error under INLACompat, as
# in fmesher with its fork's fix 009, and so are missing ones (which fmesher
# counts in a lattice's dims but drops from its axes); ExactNumerics drops
# both.
function lattice_values(v::AbstractVector{<:Real}, numerics::Numerics)
    values = sort(unique(filter(!isnan, Float64.(v))))
    numerics isa INLACompat && length(values) < length(v) &&
        throw(ArgumentError("a lattice's axes must not contain duplicated or missing values"))
    return values
end

grid_dims(dims::Integer) = (Int(dims), Int(dims))
grid_dims(dims) = length(dims) == 2 ? (Int(dims[1]), Int(dims[2])) : throw(ArgumentError("dims needs two values"))

function lattice_2d(x, y, dims, plane, units, crs, numerics)
    check_projection(units)
    crs === nothing || units === :default || throw(ArgumentError("give a lattice either units or a crs"))
    d1, d2 = dims
    d1 >= 2 && d2 >= 2 || throw(ArgumentError("a lattice needs at least two points in each direction"))
    loc = crs === nothing ? mesh_2d_map(plane, units; numerics) : plane
    edge = vcat(1:(d1 - 1), d1 .* (1:(d2 - 1)), d1 * d2 .- (0:(d1 - 2)), d1 .* ((d2 - 1):-1:1) .+ 1)
    group = vcat(fill(1, d1 - 1), fill(2, d2 - 1), fill(3, d1 - 1), fill(4, d2 - 1))
    return Lattice2D(x, y, dims, loc, Segments(loc[edge, :]; group, boundary = true, crs), units, crs)
end

npoints(l::Lattice2D) = size(l.loc, 1)

Base.show(io::IO, l::Lattice2D) =
    print(io, "Lattice2D($(l.dims[1]) × $(l.dims[2]) points", l.units === :default ? "" : ", units :$(l.units)", ")")

"""
    LatticeND(axes...; numerics = ExactNumerics())
    LatticeND(; dims = (2, 2), limits = [(0, 1), …], numerics = ExactNumerics())

A lattice in `N` dimensions (fmesher's `fm_lattice_Nd`): all combinations
of the values of `N` axes (each sorted), with the first axis varying
fastest (R's `expand.grid` order), as the rows of `loc`. The second form
takes `dims[k]` equally spaced values (see [`lattice_axis`](@ref)) over
`limits[k]`, by default the unit hypercube; as a function space it has
the multilinear basis functions of its points. An axis with repeated or
missing (`NaN`) values is an error under [`INLACompat`](@ref), as in fmesher
with its fork's fix 009; [`ExactNumerics`](@ref) drops them.
"""
struct LatticeND <: AbstractMesh
    axes::Vector{Vector{Float64}}
    dims::Vector{Int}
    loc::Matrix{Float64}
end

function LatticeND(axes::AbstractVector{<:Real}...; numerics::Numerics = ExactNumerics())
    isempty(axes) && throw(ArgumentError("a lattice needs at least one axis"))
    values = [lattice_values(a, numerics) for a in axes]
    dims = length.(values)
    points = Iterators.product(values...)
    loc = [p[k] for p in vec(collect(points)), k in eachindex(values)]
    return LatticeND(values, dims, loc)
end

function LatticeND(; dims = (2, 2), limits = nothing, numerics::Numerics = ExactNumerics())
    limits = something(limits, fill((0.0, 1.0), length(dims)))
    length(limits) == length(dims) || throw(DimensionMismatch("give limits for each of the $(length(dims)) axes"))
    return LatticeND((lattice_axis(l..., n, numerics) for (l, n) in zip(limits, dims))...; numerics)
end

npoints(l::LatticeND) = size(l.loc, 1)
manifold_dim(l::LatticeND) = length(l.dims)

Base.show(io::IO, l::LatticeND) = print(io, "LatticeND($(join(l.dims, " × ")) points)")
