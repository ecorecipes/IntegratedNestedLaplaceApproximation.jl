# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Bilinear and multilinear bases of lattices: fmesher's fm_basis on
# fm_lattice_2d and fm_lattice_Nd, through fm_bary and fm_bary_simplex
# (R/basis.R, R/bary.R), with fm_dof and fm_diameter, fmesher 0.8.0.9005
# (MPL-2.0) with its fork's fixes. Docs: docs/src/guide/inlabru_coverage.md.

nbasis(l::Lattice2D) = length(l.x) * length(l.y)
manifold_dim(::Lattice2D) = 2
nbasis(l::LatticeND) = prod(l.dims)
manifold_type(::Union{Lattice2D, LatticeND}) = :R

"""
    diameter(lattice::Lattice2D)

fmesher's `fm_diameter` of a planar lattice: twice the largest distance
from the centre of its points' bounding box to a point.
"""
function diameter(l::Lattice2D)
    l.units === :default || throw(ArgumentError("the diameter of a lattice with map units is not defined"))
    return hull_diameter(l.loc, ExactNumerics())
end

"""
    basis(lattice::Lattice2D, points; weights = nothing, numerics = ExactNumerics())
    basis(lattice::LatticeND, points; weights = nothing, numerics = ExactNumerics())

The bilinear (in `N` dimensions multilinear) basis functions of a lattice
at points (fmesher's `fm_basis` on `fm_lattice_2d` and `fm_lattice_Nd`):
one per lattice point, in the order of its `loc` (the first axis fastest),
each the product of the hat functions of its axes. `points` is a `k × N`
matrix (or a tuple of `N` coordinate vectors) along the lattice's axes: for
a [`Lattice2D`](@ref) with map `units`, its map coordinates. A point in a
cell has the weights `(1 - u)(1 - v)`, `u(1 - v)`, `uv` and `(1 - u)v` for
the cell's corners, with `u` and `v` its relative position in the cell
(products of `N` factors in `N` dimensions). Points outside the lattice, or
with missing (`NaN`) coordinates, give zero rows, and `weights` multiply
the rows. A curvilinear lattice has no basis.

Under [`INLACompat`](@ref) the values are fmesher's bit for bit, with its
fork's fix 011 (official fmesher fails for points outside a 2-D lattice, or
gives them wrong rows, and leaves points with missing coordinates out of
its rows, so that later rows belong to other points).
"""
function basis(l::Lattice2D, points; weights = nothing, numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(l, points; weights, numerics, kwargs...)   # groups and replicates
    isempty(l.x) && throw(ArgumentError("a curvilinear lattice has no bilinear basis"))
    return multilinear_basis([l.x, l.y], lattice_points(points, 2), weights)
end

basis(l::LatticeND, points; weights = nothing, numerics::Numerics = ExactNumerics(), kwargs...) =
    isempty(kwargs) ? multilinear_basis(l.axes, lattice_points(points, length(l.dims)), weights) :
    spde_basis(l, points; weights, numerics, kwargs...)

lattice_points(P::AbstractMatrix, d) =
    size(P, 2) == d ? Float64.(coalesce.(P, NaN)) : throw(DimensionMismatch("points on the lattice need $d coordinates"))
lattice_points(P::Tuple, d) = lattice_points(reduce(hcat, [Float64.(coalesce.(v, NaN)) for v in P]), d)
lattice_points(P::AbstractVector{<:Real}, d) = lattice_points(reshape(P, :, 1), d)

# The cell of `v` along an axis (R's findInterval with rightmost.closed: the
# last value belongs to the last cell), or 0 outside the axis.
function axis_cell(axis::Vector{Float64}, v::Float64)
    i = searchsortedlast(axis, v)
    i == length(axis) && v == axis[end] && (i -= 1)
    return 1 <= i < length(axis) ? i : 0
end

function multilinear_basis(values::Vector{Vector{Float64}}, P::Matrix{Float64}, weights)
    d = length(values)
    dims = length.(values)
    stride = cumprod(vcat(1, dims[1:(end - 1)]))
    I, J, X = Int[], Int[], Float64[]
    for r in axes(P, 1)
        p = view(P, r, :)
        any(isnan, p) && continue
        cells = [axis_cell(values[k], p[k]) for k in 1:d]
        any(iszero, cells) && continue
        t = [(p[k] - values[k][cells[k]]) / (values[k][cells[k] + 1] - values[k][cells[k]]) for k in 1:d]
        w = weights === nothing ? 1.0 : weights isa Real ? Float64(weights) : Float64(weights[r])
        # The cell's corners, the first axis fastest: weights in fmesher's
        # products, left to right.
        for corner in 0:(2^d - 1)
            value, node = 1.0, 1
            for k in 1:d
                bit = (corner >> (k - 1)) & 1
                value *= bit == 1 ? t[k] : 1 - t[k]
                node += (cells[k] - 1 + bit) * stride[k]
            end
            value = weights === nothing ? value : value * w
            iszero(value) && continue
            push!(I, r); push!(J, node); push!(X, value)
        end
    end
    return sparse(I, J, X, size(P, 1), prod(dims))
end
