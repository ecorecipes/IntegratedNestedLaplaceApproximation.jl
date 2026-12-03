# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# The manifolds of meshes, lattices and tensor spaces: fmesher's fm_manifold,
# fm_manifold_get, fm_manifold_type and fm_manifold_dim (R/manifold.R),
# fmesher 0.8.0.9005 (MPL-2.0). Docs: docs/src/guide/inlabru_coverage.md.

"""
    manifold(space)

The manifold of a mesh, lattice or tensor space (fmesher's `fm_manifold`,
`fm_manifold_get`), as a symbol of its type and dimension: `:R2` for a
[`TriangleMesh`](@ref), `:S2` for a [`SphereMesh`](@ref), `:R1` for an
[`IntervalMesh`](@ref) (`:S1` if cyclic), `:R2` for a [`Lattice2D`](@ref)
(`:S2` with a geocentric CRS), `:Rd` for a `d`-dimensional
[`LatticeND`](@ref), a [`TensorSpace`](@ref)'s (`:Rd` if its spaces are
Euclidean, `:Td` if they are circles and spheres, `:Md` otherwise), and that
of a [`SpaceCollection`](@ref)'s spaces (`nothing` if they differ, where
fmesher's `fm_collect` requires one).
A symbol is its own manifold. [`detect_manifold`](@ref) finds the manifold
of coordinates or a CRS.
"""
manifold(m::Symbol) = m
manifold(::TriangleMesh) = :R2
manifold(::SphereMesh) = :S2
manifold(m::IntervalMesh) = iscyclic(m) ? :S1 : :R1
manifold(l::Lattice2D) = is_geocentric(l.crs) ? :S2 : :R2
manifold(l::LatticeND) = Symbol("R", length(l.dims))
manifold(t::TensorSpace) = t.manifold
function manifold(c::SpaceCollection)
    kinds = unique(manifold.(c.spaces))
    return length(kinds) == 1 ? only(kinds) : nothing
end

"""
    manifold_type(space)

The type of a space's manifold (fmesher's `fm_manifold_type`): `:R`
(Euclidean), `:S` (a sphere or circle), `:T` (a torus), `:M` (another
manifold), the letters of [`manifold`](@ref)'s symbol; `nothing` without one.
"""
manifold_type(m::Symbol) = (letters = filter(in("MRSTG"), String(m)); isempty(letters) ? nothing : Symbol(letters))
manifold_type(l::Lattice2D) = manifold_type(manifold(l))
manifold_type(c::SpaceCollection) = (m = manifold(c); m === nothing ? nothing : manifold_type(m))

manifold_dim(m::Symbol) = (digits = filter(isdigit, String(m)); isempty(digits) ? nothing : parse(Int, digits))

"""
    is_manifold(space, types...)

Whether a space's [`manifold`](@ref) is one of `types` (fmesher's
`fm_manifold(x, type)`): a manifold (`:S2`), a type that it must have
(`:S`), a dimension (`2`), or a type and dimension together (`:R2`).
"""
function is_manifold(space, types...)
    m = manifold(space)
    m === nothing && return false
    return any(t -> manifold_matches(m, t), types)
end

manifold_matches(m::Symbol, d::Integer) = manifold_dim(m) == d
function manifold_matches(m::Symbol, t::Symbol)
    m == t && return true
    kind, d = manifold_type(t), manifold_dim(t)
    kind === nothing || kind == manifold_type(m) || return false
    return d === nothing || d == manifold_dim(m)
end
