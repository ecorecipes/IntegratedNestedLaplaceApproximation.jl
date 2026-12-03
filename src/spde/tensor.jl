# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Tensor product function spaces: fmesher's fm_tensor (R/tensor.R), with its
# fm_basis (R/basis.R, through fm_row_kron in R/utils.R), fm_fem
# (R/fem.R), fm_dof and fm_diameter methods, fmesher 0.8.0.9005 (MPL-2.0).
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    TensorSpace(spaces...)
    TensorSpace(; name = space, ...)

The tensor product of function spaces (fmesher's `fm_tensor`), such as a
mesh in space and a 1-D mesh in time: [`TriangleMesh`](@ref),
[`SphereMesh`](@ref), [`IntervalMesh`](@ref), lattices ([`Lattice2D`](@ref),
[`LatticeND`](@ref), which have no finite element matrices) or tensor
spaces, named (`TensorSpace(space = mesh, time = IntervalMesh(1:5))`) or
not. Its basis
functions are the products of theirs, the first space's index varying
fastest: function `j₁ + n₁(j₂ - 1) + n₁n₂(j₃ - 1) + …` is
`ψ_{j₁} ⊗ ψ_{j₂} ⊗ ψ_{j₃} ⋯` (R-INLA's order for groups and replicates).

[`basis`](@ref) takes one set of locations per space: a named tuple by the
spaces' names, or a tuple in their order (fmesher's `fm_basis` with a list),
and [`fem_matrices`](@ref) gives fmesher's Kronecker sums. Its manifold
(`manifold`, fmesher's) is `Rd` if every space is Euclidean, `Td` (a torus)
if every one is a sphere or a circle, and otherwise `Md`, with `d` the sum
of their dimensions. As a component's mapper ([`MeshMapper`](@ref)) it maps
space-time inputs, as inlabru's `bm_fmesher(fm_tensor(...))`.
"""
struct TensorSpace{S <: NamedTuple} <: AbstractMesh
    spaces::S
    manifold::Symbol
    function TensorSpace(spaces::NamedTuple)
        isempty(spaces) && throw(ArgumentError("a tensor space needs at least one space"))
        all(s -> s isa AbstractMesh, values(spaces)) || throw(ArgumentError("the spaces must be meshes or tensor spaces"))
        types = unique(manifold_type.(values(spaces)))
        d = sum(manifold_dim, values(spaces))
        type = length(types) == 1 ? Dict(:R => :R, :S => :T, :T => :T, :M => :M)[only(types)] : :M
        return new{typeof(spaces)}(spaces, Symbol(type, d))
    end
end

TensorSpace(spaces::AbstractMesh...) = TensorSpace(NamedTuple{ntuple(k -> Symbol(k), length(spaces))}(spaces))
TensorSpace(; spaces...) = TensorSpace((; spaces...))

# fmesher's manifold types: Euclidean (R), sphere or circle (S), torus (T),
# or other (M).
manifold_type(::TriangleMesh) = :R
manifold_type(::SphereMesh) = :S
manifold_type(m::IntervalMesh) = iscyclic(m) ? :S : :R
manifold_type(t::TensorSpace) = Symbol(first(String(t.manifold)))

nbasis(t::TensorSpace) = prod(nbasis, values(t.spaces))
manifold_dim(t::TensorSpace) = sum(manifold_dim, values(t.spaces))
detect_manifold(t::TensorSpace) = t.manifold

"""
    diameter(t::TensorSpace; multi = false)

The largest diameter of the spaces, or with `multi` each space's (fmesher's
`fm_diameter`).
"""
diameter(t::TensorSpace; multi::Bool = false) = (d = [diameter(s) for s in values(t.spaces)]; multi ? d : maximum(d))

function Base.show(io::IO, t::TensorSpace)
    print(io, "TensorSpace(")
    join(io, ("$(k) = $(s)" for (k, s) in pairs(t.spaces)), ", ")
    print(io, ")")
end

"""
    basis(t::TensorSpace, locations; weights = nothing, numerics = ExactNumerics())

The basis matrix of a tensor space at points given by `locations`, one set
per space (a named tuple by the spaces' names, or a tuple or vector in their
order), each as its space's [`basis`](@ref) takes them: row `i` is the
Kronecker product of the spaces' rows `i`, the first space's index fastest
(fmesher's `fm_basis` and `fm_row_kron`). A space with a single location
has it repeated. `weights` multiply the rows. A point with a missing
coordinate, or outside a space, has a zero row.
"""
function basis(t::TensorSpace, locations; weights = nothing, numerics::Numerics = ExactNumerics(), kwargs...)
    isempty(kwargs) || return spde_basis(t, locations; weights, numerics, kwargs...)   # groups and replicates
    parts = [sparse(basis(s, space_points(s, x); numerics)) for (s, x) in zip(values(t.spaces), tensor_locations(t, locations))]
    n = maximum(size(A, 1) for A in parts)
    parts = [size(A, 1) == 1 && n > 1 ? A[ones(Int, n), :] : A for A in parts]
    all(A -> size(A, 1) == n, parts) ||
        throw(DimensionMismatch("the spaces' locations have $(join([size(A, 1) for A in parts], ", ")) rows"))
    A = weights === nothing ? parts[1] : Diagonal(weights isa Real ? fill(Float64(weights), n) : Float64.(weights)) * parts[1]
    for B in parts[2:end]
        A = row_kron(B, A)
    end
    return A
end

# The locations of each space, in the spaces' order.
function tensor_locations(t::TensorSpace, locations::NamedTuple)
    Set(keys(locations)) == Set(keys(t.spaces)) ||
        throw(ArgumentError("the locations are named $(keys(locations)), the spaces $(keys(t.spaces))"))
    return [locations[k] for k in keys(t.spaces)]
end
function tensor_locations(t::TensorSpace, locations::Union{Tuple, AbstractVector})
    length(locations) == length(t.spaces) ||
        throw(DimensionMismatch("$(length(locations)) sets of locations for $(length(t.spaces)) spaces"))
    return collect(locations)
end

# A space's locations as its basis takes them, missing values as NaN.
space_points(::IntervalMesh, x) = [ismissing(v) || v === nothing ? NaN : Float64(v) for v in x]
space_points(::Union{TriangleMesh, SphereMesh}, x::AbstractMatrix) = Float64.(coalesce.(x, NaN))
space_points(::Union{TriangleMesh, SphereMesh}, x::Tuple) = reduce(hcat, [Float64.(coalesce.(v, NaN)) for v in x])
space_points(::AbstractMesh, x) = x

"""
    row_kron(B, A)

The row-wise Kronecker product of two matrices with the same number of
rows (fmesher's `fm_row_kron(B, A)`): row `i` holds `A[i, a] * B[i, b]` in
column `a + size(A, 2) (b - 1)`.
"""
function row_kron(B::SparseMatrixCSC, A::SparseMatrixCSC)
    size(A, 1) == size(B, 1) || throw(DimensionMismatch("row_kron needs matrices with as many rows"))
    I, J, V = Int[], Int[], Float64[]
    for ((i, ra), rb) in zip(enumerate(sparse_rows(A)), sparse_rows(B)), (a, x) in ra, (b, y) in rb
        push!(I, i); push!(J, a + size(A, 2) * (b - 1)); push!(V, x * y)
    end
    return sparse(I, J, V, size(A, 1), size(A, 2) * size(B, 2))
end

"""
    fem_matrices(t::TensorSpace; numerics = ExactNumerics())

The finite element matrices of a tensor space (fmesher's `fm_fem`), as a
named tuple of sparse matrices: the mass matrix `cc = C_d ⊗ ⋯ ⊗ C_1` of the
spaces' mass matrices (`c0`, or `c1` for degree-2 1-D meshes: fmesher's
`cc`), `g1 = ∑ᵢ C_d ⊗ ⋯ ⊗ G_{1,i} ⊗ ⋯ ⊗ C_1` and `g2`, which sums the
spaces' `G_{2,i}` likewise and `2 G_{1,j} ⊗ G_{1,i}` (with the other
spaces' `C`) for each pair `j < i`: the structure matrices of the Laplacian
of the product domain and its square. They are summed in fmesher's order,
and keep fmesher's stored entries, explicit zeros included (the spaces'
zero stiffness entries, such as those of right angles in planar meshes), as
R's sparse sums do.
"""
function fem_matrices(t::TensorSpace; numerics::Numerics = ExactNumerics())
    fems = [space_fem(s, numerics) for s in values(t.spaces)]
    cc_list = [f.cc for f in fems]
    kron_all(ms) = foldl((acc, m) -> kron(m, acc), ms[2:end]; init = ms[1])
    cc = kron_all(cc_list)
    g1, g2 = scale_entries(cc, 0.0), scale_entries(cc, 0.0)
    mats = copy(cc_list)
    for i in eachindex(fems)
        mats[i] = fems[i].g2
        g2 = stored_sum(g2, kron_all(mats))
        mats[i] = fems[i].g1
        g1 = stored_sum(g1, kron_all(mats))
        for j in 1:(i - 1)
            mats[j] = fems[j].g1
            g2 = stored_sum(g2, scale_entries(kron_all(mats), 2.0))
            mats[j] = cc_list[j]
        end
        mats[i] = cc_list[i]
    end
    return (cc = cc, g1 = g1, g2 = g2)
end


space_fem(t::TensorSpace, numerics) = fem_matrices(t; numerics)
function space_fem(m::AbstractMesh, numerics)
    f = fem_matrices(m; numerics)
    cc = m isa IntervalMesh && m.degree == 2 ? sparse(f.c1) : sparse(f.c0)
    return (cc = cc, g1 = sparse(f.g1), g2 = sparse(f.g2))
end
