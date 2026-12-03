# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Meshes for SPDE models: planar triangulations and 1-D meshes.
# Docs: docs/src/guide/spatial.md, docs/src/guide/inlabru_coverage.md.

"""
    AbstractMesh

A mesh carrying a piecewise-linear function space, as fmesher's `fm_mesh_2d`,
`fm_mesh_1d` and `fm_mesh_3d` ([`TetrahedronMesh`](@ref)), and the other
function spaces of fmesher: the bilinear
bases of lattices ([`Lattice2D`](@ref), [`LatticeND`](@ref)) and tensor
products ([`TensorSpace`](@ref)). Methods: [`nbasis`](@ref),
[`manifold_dim`](@ref), [`diameter`](@ref), [`fem_matrices`](@ref) (not for
lattices) and [`basis`](@ref).
"""
abstract type AbstractMesh end

"""
    nbasis(mesh)

Number of basis functions (degrees of freedom) of the mesh: the latent
dimension of an SPDE model on it (fmesher's `fm_dof`).
"""
function nbasis end

"""
    manifold_dim(mesh)

Dimension of the domain (fmesher's `fm_manifold_dim`): 1 for
[`IntervalMesh`](@ref), 2 for [`TriangleMesh`](@ref) and
[`SphereMesh`](@ref), 3 for [`TetrahedronMesh`](@ref), and a lattice's or
tensor space's number of dimensions; of a manifold symbol (`:S2`), its
digits (see [`manifold`](@ref)).
"""
function manifold_dim end

"""
    diameter(mesh)

fmesher's `fm_diameter`: twice the largest distance from the centre of the
vertices' bounding box to a vertex (planar and 3-D meshes), or the length of
the interval (1-D).
R-INLA's `inla.spde2.matern` sets its default prior range to a fifth of it.
"""
function diameter end

"""
    TriangleMesh(vertices, triangles; crs = nothing, segments = nothing)

A triangulation of a planar domain: `vertices` is an `n × 2` matrix of
coordinates and `triangles` a `t × 3` matrix of vertex indices. An `n × 3`
matrix whose third column is zero is accepted too, so an fmesher mesh is
imported as `TriangleMesh(mesh\$loc, mesh\$graph\$tv)`. Triangles are stored
counter-clockwise (as fmesher stores them), and every vertex must belong to
a triangle. `crs` is the coordinate reference system of the vertices
([`CRS`](@ref)), or `nothing`. `segments` are the mesh's boundary and
interior constraint segments, as fmesher keeps them (`mesh\$segm`):
`(boundary = ..., interior = ...)`, both [`Segments`](@ref), or `nothing`.
Meshes from [`mesh_2d`](@ref) and [`rcdt_2d`](@ref) record them, and
[`refine_mesh`](@ref) uses them. See [`mesh_2d`](@ref) to build a mesh.
"""
struct TriangleMesh <: AbstractMesh
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    crs::Union{Nothing, CRS}
    segments::Union{Nothing, NamedTuple{(:boundary, :interior)}}
    function TriangleMesh(vertices::AbstractMatrix{<:Real}, triangles::AbstractMatrix{<:Integer};
                          crs::Union{Nothing, CRS} = nothing,
                          segments::Union{Nothing, NamedTuple{(:boundary, :interior)}} = nothing)
        size(vertices, 2) in (2, 3) || throw(DimensionMismatch("vertices must have 2 columns"))
        size(vertices, 2) == 3 && any(!iszero, view(vertices, :, 3)) &&
            throw(ArgumentError("a TriangleMesh is planar (the third coordinate must be zero); see SphereMesh"))
        size(triangles, 2) == 3 || throw(DimensionMismatch("triangles must have 3 columns"))
        n = size(vertices, 1)
        all(v -> 1 <= v <= n, triangles) || throw(ArgumentError("triangle vertex indices must lie in 1:$n"))
        length(unique(triangles)) == n || throw(ArgumentError("every vertex must belong to a triangle"))
        V = Matrix{Float64}(vertices[:, 1:2])
        T = Matrix{Int}(triangles)
        for t in axes(T, 1)
            a = signed_area(V, T[t, 1], T[t, 2], T[t, 3])
            a == 0 && throw(ArgumentError("triangle $t is degenerate"))
            a < 0 && ((T[t, 2], T[t, 3]) = (T[t, 3], T[t, 2]))
        end
        return new(V, T, crs, segments)
    end
end

nvertices(m::TriangleMesh) = size(m.vertices, 1)
ntriangles(m::TriangleMesh) = size(m.triangles, 1)
nbasis(m::TriangleMesh) = nvertices(m)
manifold_dim(::TriangleMesh) = 2

Base.show(io::IO, m::TriangleMesh) = print(io, "TriangleMesh($(nvertices(m)) vertices, $(ntriangles(m)) triangles)")

function diameter(m::TriangleMesh)
    nvertices(m) <= 1 && return 0.0
    centre = [sum(extrema(view(m.vertices, :, k))) / 2 for k in 1:2]
    return 2 * maximum(sqrt((centre[1] - x)^2 + (centre[2] - y)^2) for (x, y) in eachrow(m.vertices))
end

# fmesher's reference build (clang on arm64) fuses these products, which is
# also the more accurate evaluation; with it areas and FEM matrices agree with
# fmesher's bit for bit.
cross2(a, b) = fma(a[1], b[2], -(a[2] * b[1]))
dot2(a, b) = fma(a[2], b[2], a[1] * b[1])

"""
    triangle_area(s0, s1, s2)

Signed area of the triangle `(s0, s1, s2)`, positive when counter-clockwise,
as fmesher computes it for planar meshes: with the edges `e₀ = s₂ - s₁`,
`e₁ = s₀ - s₂`, `e₂ = s₁ - s₀` opposite each vertex,
`(e₁ × e₂ + e₂ × e₀ + e₀ × e₁)/6`.
"""
function triangle_area(s0, s1, s2)
    e0, e1, e2 = s2 .- s1, s0 .- s2, s1 .- s0
    return (cross2(e1, e2) + cross2(e2, e0) + cross2(e0, e1)) / 6
end

vertex(V::AbstractMatrix, i::Integer) = (V[i, 1], V[i, 2])
signed_area(V::AbstractMatrix, i, j, k) = triangle_area(vertex(V, i), vertex(V, j), vertex(V, k))

const MESH_BOUNDARY_CONDITIONS = (:neumann, :dirichlet, :free, :cyclic)

"""
    IntervalMesh(knots; interval = extrema(knots), boundary = :neumann, degree = 1, free_clamped = false)

A 1-D mesh of B-spline basis functions (fmesher's `fm_mesh_1d`) on
`interval`: piecewise constant (`degree = 0`), linear (`degree = 1`) or
quadratic (`degree = 2`).
`boundary` is one of `:neumann`, `:dirichlet`, `:free` and `:cyclic`, or a
pair for the two ends. As in fmesher, knots outside the interval are moved
to its ends and the ends become knots, or, on a cyclic interval, knots are
taken modulo its length.

With `degree = 1` the basis functions are the hat functions of the knots,
and a Dirichlet end has none; with `degree = 0` they are the indicators of
the points nearest each knot, with the finite element matrices of degree 1,
as in fmesher. With `degree = 2` they are the quadratic
B-splines of the knots (one per interval and one more, centred at the
intervals' midpoints), the two at a Neumann end added together and at a
Dirichlet end subtracted (so that the derivative, or the value, is zero
there), and at a free end kept, or with `free_clamped` (one value or a pair)
combined so that the end value is that of a single function; see
[`basis`](@ref).
"""
struct IntervalMesh <: AbstractMesh
    knots::Vector{Float64}
    interval::NTuple{2, Float64}
    boundary::NTuple{2, Symbol}
    degree::Int
    free_clamped::NTuple{2, Bool}
    function IntervalMesh(knots::AbstractVector{<:Real}; interval = extrema(knots), boundary = :neumann,
                          degree::Integer = 1, free_clamped = false)
        degree in (0, 1, 2) || throw(ArgumentError("1-D meshes have degree 0, 1 or 2"))
        clamped = free_clamped isa Bool ? (free_clamped, free_clamped) : Tuple{Bool, Bool}(free_clamped)
        bc = boundary isa Symbol ? (boundary, boundary) : Tuple{Symbol, Symbol}(boundary)
        all(in(MESH_BOUNDARY_CONDITIONS), bc) ||
            throw(ArgumentError("boundary conditions must be among $MESH_BOUNDARY_CONDITIONS"))
        (bc[1] == :cyclic) == (bc[2] == :cyclic) || throw(ArgumentError("a cyclic mesh is cyclic at both ends"))
        lo, hi = Float64.(interval)
        hi > lo || throw(ArgumentError("the interval must have positive length"))
        if bc[1] == :cyclic
            L = hi - lo
            first = minimum(knots)
            first < lo && (first = mod(first - lo, L) - L + lo)
            first > hi && (first = mod(first - lo, L) + lo)
            k = sort(unique(mod.(knots .- first, L))) .+ first
        else
            k = sort(unique(vcat(lo, hi, clamp.(knots, lo, hi))))
        end
        length(k) >= 2 || throw(ArgumentError("a mesh needs at least two knots"))
        mesh = new(Vector{Float64}(k), (lo, hi), bc, degree, clamped)
        nbasis(mesh) >= 1 || throw(ArgumentError("the mesh has no basis functions"))
        return mesh
    end
end

iscyclic(m::IntervalMesh) = m.boundary[1] == :cyclic

# Where the knot interval wrapping round from the last knot of a cyclic mesh
# ends: at the first knot, one period on.
cyclic_wrap_end(m::IntervalMesh) = m.knots[1] == m.interval[1] ? m.interval[2] : m.knots[1] + (m.interval[2] - m.interval[1])

# fmesher's number of basis functions: n knots (degrees 0 and 1) or n + 1 (degree 2),
# less one at each Dirichlet end, and for degree 2 at each Neumann end and on
# a cyclic interval.
function nbasis(m::IntervalMesh)
    n = length(m.knots)
    m.degree <= 1 && return n - count(==(:dirichlet), m.boundary)
    iscyclic(m) && return n
    return n + 1 - count(b -> b in (:neumann, :dirichlet), m.boundary)
end
manifold_dim(::IntervalMesh) = 1
diameter(m::IntervalMesh) = m.interval[2] - m.interval[1]

Base.show(io::IO, m::IntervalMesh) =
    print(io, "IntervalMesh($(length(m.knots)) knots on $(m.interval), boundary $(m.boundary)",
          m.degree == 1 ? "" : ", degree $(m.degree)", ")")
