# R-INLA's inla.spde.make.A, inla.spde.make.index and inla.spde.make.block.A
# as methods of `basis`: the projector from a mesh's nodes to
# points, by groups and replicates, weighted or summed by blocks; the index of
# its columns; and the block sums of any projector. Docs: docs/src/guide/spatial.md.

const SPDEMesh = Union{TriangleMesh, SphereMesh, IntervalMesh, TetrahedronMesh}

"""
    basis(mesh, points; group = nothing, replicate = nothing, ngroup = nothing, nrep = nothing,
          weights = nothing, block = nothing, n_block = nothing, block_rescale = :none,
          numerics = ExactNumerics())
    basis(mesh; group, replicate, ngroup, nrep, weights, block, n_block, block_rescale, numerics)

R-INLA's `inla.spde.make.A`: the projector `basis(mesh, points)` with the
row of point `i` moved to the columns of its group `gᵢ` and replicate `rᵢ`
(column `j + (gᵢ - 1) n + (rᵢ - 1) n ngroup` for node `j` of `n`) and scaled
by `weights`. `group`, `replicate` and `weights` are one value per point, or
one for all; `ngroup` and `nrep` default to the largest group and replicate
(R-INLA's `n_group` and `n_repl` are accepted too). Without `points` (R's
`loc = NULL`) the rows are the mesh's nodes. With `block` (one block per
point, `1, …, n_block`), the rows are summed by blocks, weighted by
`weights` and rescaled by `block_rescale` (`:none`, `:count`, `:weights` or
`:sum`), as R-INLA's `block`, `n.block` and `block.rescale` do (see
[`basis`](@ref)`(A::AbstractMatrix; block)`). The columns match
`basis(mesh, name)`, the index of the nodes by group and replicate.

```julia
A = basis(mesh, points; group = time, ngroup = 5)    # inla.spde.make.A(mesh, loc, group = time, n.group = 5)
idx = basis(mesh, :field; ngroup = 5)               # inla.spde.make.index("field", n.spde, n.group = 5)
```
"""
basis(mesh::AbstractMesh; kwargs...) = spde_basis(mesh, nothing; kwargs...)

function spde_basis(mesh::AbstractMesh, points; group = nothing, replicate = nothing, ngroup = nothing,
                    nrep = nothing, n_group = nothing, n_repl = nothing, weights = nothing, block = nothing,
                    n_block = nothing, block_rescale::Symbol = :none, numerics::Numerics = ExactNumerics())
    A = points === nothing ? sparse(Diagonal(ones(nbasis(mesh)))) : basis(mesh, points; numerics)
    k = size(A, 1)
    g, r, w = per_point(group, k, 1), per_point(replicate, k, 1), per_point(weights, k, 1.0)
    length(g) == k && length(r) == k && length(w) == k ||
        throw(DimensionMismatch("group, replicate and weights need one entry per point"))
    ng = something(either_keyword(ngroup, n_group, :ngroup, :n_group), max(1, maximum(g; init = 1)))
    nr = something(either_keyword(nrep, n_repl, :nrep, :n_repl), max(1, maximum(r; init = 1)))
    # With blocks, the weights are the blocks' (R-INLA leaves them to the block phase).
    row_weights = block === nothing ? w : ones(k)
    n = size(A, 2)
    I, J, V = findnz(A)
    G = sparse(I, J .+ (g[I] .- 1) .* n .+ (r[I] .- 1) .* (n * ng), V .* row_weights[I], k, n * ng * nr)
    block === nothing && return G
    return basis(G; block, n_block, weights = w, block_rescale)
end

per_point(x::Nothing, k, default) = fill(default, k)
per_point(x::Real, k, default) = fill(oftype(default, x), k)
per_point(x, k, default) = collect(typeof(default), x)

# A keyword in R-INLA's spelling or the package's: either, not both.
function either_keyword(new, old, new_name, old_name)
    new === nothing || old === nothing || throw(ArgumentError("give `$new_name` or `$old_name`, not both"))
    return something(new, old, Some(nothing))
end

"""
    basis(mesh, name; ngroup = 1, nrep = 1)

R-INLA's `inla.spde.make.index`: the index of the columns of
`basis(mesh, points; group, replicate, ngroup, nrep)`, the mesh's nodes by
group and replicate (node fastest, then group), as a `NamedTuple` with
columns `name`, `name_group` and `name_repl` (R's `name.group` and
`name.repl`), e.g. the effects of an [`INLAStack`](@ref) block for
`f(name, spde; group = name_group)`. `name` is a `Symbol` or, as in R-INLA,
a string. R-INLA's `n_group` and `n_repl` are accepted too.
"""
basis(mesh::TriangleMesh, name::Symbol; kwargs...) = basis_index(mesh, name; kwargs...)
basis(mesh::SphereMesh, name::Symbol; kwargs...) = basis_index(mesh, name; kwargs...)
basis(mesh::IntervalMesh, name::Symbol; kwargs...) = basis_index(mesh, name; kwargs...)
basis(mesh::TetrahedronMesh, name::Symbol; kwargs...) = basis_index(mesh, name; kwargs...)
basis(mesh::TriangleMesh, name::AbstractString; kwargs...) = basis(mesh, Symbol(name); kwargs...)
basis(mesh::SphereMesh, name::AbstractString; kwargs...) = basis(mesh, Symbol(name); kwargs...)
basis(mesh::IntervalMesh, name::AbstractString; kwargs...) = basis(mesh, Symbol(name); kwargs...)
basis(mesh::TetrahedronMesh, name::AbstractString; kwargs...) = basis(mesh, Symbol(name); kwargs...)

basis_index(mesh, name; ngroup = nothing, nrep = nothing, n_group = nothing, n_repl = nothing) =
    spde_index(name, nbasis(mesh); n_group = something(either_keyword(ngroup, n_group, :ngroup, :n_group), 1),
               n_repl = something(either_keyword(nrep, n_repl, :nrep, :n_repl), 1))

"""
    basis(A::AbstractMatrix; block, n_block = maximum(block), weights = nothing, block_rescale = :none)

R-INLA's `inla.spde.make.block.A`: the rows of the projector `A` (one per
observation, say) summed by `block` (each row's block, `1, …, n_block`),
each weighted by `weights` (default one). `block_rescale` divides each row's
weight by its block's `:count` (of rows of `A` that are not zero),
`:weights` (their weights' sum) or `:sum` (their rows' weighted sums), where
that is not zero, as integration over the block's points needs. Sums are
R's, in the order of `A`'s entries by columns.
"""
basis(A::AbstractMatrix; block, n_block = nothing, weights = nothing, block_rescale::Symbol = :none) =
    spde_block_A(A, block; n_block = something(n_block, maximum(block)), weights, rescale = block_rescale)
