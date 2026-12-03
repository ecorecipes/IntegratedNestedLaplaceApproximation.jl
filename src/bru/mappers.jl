# inlabru's mappers: how a component's input (evaluated on data) and its
# latent vector u give its effect, v = b(input) + J(input) u.
# Docs: docs/src/guide/bru.md.

"""
    AbstractMapper

Maps a component's input and latent vector `u` to its effect,
`v = mapper_offset(mapper, input) + jacobian(mapper, input) * u` (inlabru's
mappers). A mapper defines `latent_size(mapper)`, `mapper_values(mapper)`
(the locations of the latent nodes, R-INLA's `f(values = ...)`) and
`jacobian(mapper, input)` (sparse, one row per input row). It may also define
`mapper_offset(mapper, input)` (zero by default), and
`jacobian(mapper, input, numerics)` where the Jacobian depends on the
[`Numerics`](@ref) (fmesher's bases under [`INLACompat`](@ref)). Mappers
combine into sums, repeats, pipes, products and collections
([`SumMapper`](@ref), [`PipeMapper`](@ref), …), and
[`mapper_value`](@ref) and [`mapper_jacobian`](@ref) evaluate any mapper at
a latent state.
"""
abstract type AbstractMapper end

"""
    AbstractNonlinearMapper <: AbstractMapper

A mapper whose effect is not affine in its state (inlabru's mappers with
`is_linear = FALSE`, such as `bm_marginal`). It defines
`mapper_value(mapper, input, state)`, its effect, and
`mapper_jacobian(mapper, input, state)`, its Jacobian there (sparse or
`Diagonal`, one row per effect value), and may define the methods with a
fourth argument `numerics` for arithmetic that depends on the
[`Numerics`](@ref), such as R's functions under [`INLACompat`](@ref) for
parity with inlabru; as the first stage of a [`PipeMapper`](@ref) it also
defines `latent_size(mapper)`.

A component's mapper is affine, as inlabru's are; a non-linear mapper
transforms a component's effect as its `marginal` (inlabru's marginal
stage): the effect is then `mapper_value(mapper, nothing, z)` of the mapped
values `z = b + J u`, times the weights, and [`bru`](@ref) linearises the
predictors at each state with the mapper's Jacobian. Where a predictor is
differentiated by latent value (predictors that are not row-wise),
`mapper_value` must also take dual numbers (ForwardDiff).

```julia
using LinearAlgebra: Diagonal
import IntegratedNestedLaplaceApproximation: mapper_value, mapper_jacobian
struct Softplus <: IntegratedNestedLaplaceApproximation.AbstractNonlinearMapper end
mapper_value(::Softplus, input, state) = log1p.(exp.(state))
mapper_jacobian(::Softplus, input, state) = Diagonal(1 ./ (1 .+ exp.(-state)))
effects = @inlaformula(~ Intercept(1) + effect(x, IID(); marginal = Softplus()))
```
"""
abstract type AbstractNonlinearMapper <: AbstractMapper end

jacobian(m::AbstractMapper, input, ::Numerics) = jacobian(m, input)

input_rows(x::AbstractVector) = length(x)
input_rows(x::AbstractMatrix) = size(x, 1)
mapper_offset(::AbstractMapper, input) = zeros(input_rows(input))

# Inputs that contribute nothing (inlabru: NA gives a zero effect).
isabsent(x) = ismissing(x) || x === nothing || (x isa AbstractFloat && isnan(x))

"""
    LinearMapper()

`vᵢ = inputᵢ · u` for a scalar latent variable (inlabru's `bm_linear`): covariate
effects and intercepts.
"""
struct LinearMapper <: AbstractMapper end
latent_size(::LinearMapper) = 1
mapper_values(::LinearMapper) = [1.0]
jacobian(::LinearMapper, input) = sparse(reshape([isabsent(x) ? 0.0 : Float64(x) for x in input], :, 1))

"""
    IndexMapper(n)

`vᵢ = u[inputᵢ]` for integer inputs in `1:n` (inlabru's `bm_index`); other
inputs give zero.
"""
struct IndexMapper <: AbstractMapper
    n::Int
end
latent_size(m::IndexMapper) = m.n
mapper_values(m::IndexMapper) = collect(1:m.n)
function jacobian(m::IndexMapper, input)
    hits = [(i, Int(x)) for (i, x) in enumerate(input) if !isabsent(x) && isinteger(x) && 1 <= x <= m.n]
    return sparse(first.(hits), last.(hits), ones(length(hits)), length(input), m.n)
end

"""
    FactorMapper(levels; contrast = false)

One latent variable per level (inlabru's `bm_factor`): `vᵢ = u[k]` when
`inputᵢ` is level `k`. With `contrast`, the first level is the reference and
has no latent variable.
"""
struct FactorMapper <: AbstractMapper
    levels::Vector{Any}
    contrast::Bool
end
FactorMapper(levels::AbstractVector; contrast::Bool = false) = FactorMapper(collect(Any, levels), contrast)
latent_size(m::FactorMapper) = length(m.levels) - m.contrast
mapper_values(m::FactorMapper) = m.contrast ? m.levels[2:end] : m.levels
function jacobian(m::FactorMapper, input)
    index = Dict(level => k - m.contrast for (k, level) in enumerate(m.levels))
    hits = [(i, get(index, x, 0)) for (i, x) in enumerate(input) if !isabsent(x)]
    filter!(h -> last(h) >= 1, hits)
    return sparse(first.(hits), last.(hits), ones(length(hits)), length(input), latent_size(m))
end

"""
    ConstMapper()

`v = input` with no latent variables (inlabru's `bm_const`): offsets.
"""
struct ConstMapper <: AbstractMapper end
latent_size(::ConstMapper) = 0
mapper_values(::ConstMapper) = Float64[]
jacobian(::ConstMapper, input) = spzeros(input_rows(input), 0)
mapper_offset(::ConstMapper, input) = [isabsent(x) ? 0.0 : Float64(x) for x in input]

"""
    MatrixMapper(labels)

`v = input * u` for a matrix input with one column per label (inlabru's
`bm_matrix`, used by `:fixed` components).
"""
struct MatrixMapper <: AbstractMapper
    labels::Vector{String}
end
latent_size(m::MatrixMapper) = length(m.labels)
mapper_values(m::MatrixMapper) = m.labels
function jacobian(m::MatrixMapper, input::AbstractMatrix)
    size(input, 2) == length(m.labels) ||
        throw(DimensionMismatch("the input has $(size(input, 2)) columns, the mapper $(length(m.labels)) labels"))
    return sparse([isabsent(x) ? 0.0 : Float64(x) for x in input])
end

"""
    Mesh1DMapper(knots)

Piecewise-linear interpolation between sorted `knots`, constant beyond the end
knots (inlabru's mapper for a degree-1 `fm_mesh_1d` with Neumann boundaries).
This is the default mapper of numeric inputs to iid, random-walk and AR(1)
components, with knots at the distinct input values.
"""
struct Mesh1DMapper <: AbstractMapper
    knots::Vector{Float64}
    function Mesh1DMapper(knots::AbstractVector{<:Real})
        issorted(knots) && allunique(knots) || throw(ArgumentError("knots must be sorted and distinct"))
        return new(Vector{Float64}(knots))
    end
end
latent_size(m::Mesh1DMapper) = length(m.knots)
mapper_values(m::Mesh1DMapper) = m.knots
function jacobian(m::Mesh1DMapper, input)
    k, n = m.knots, length(m.knots)
    rows, cols, vals = Int[], Int[], Float64[]
    add!(i, j, w) = iszero(w) || (push!(rows, i); push!(cols, j); push!(vals, w))
    for (i, x) in enumerate(input)
        isabsent(x) && continue
        if x <= k[1]
            add!(i, 1, 1.0)
        elseif x >= k[n]
            add!(i, n, 1.0)
        else
            j = searchsortedlast(k, x)
            w = (x - k[j]) / (k[j + 1] - k[j])
            add!(i, j, 1.0 - w)
            add!(i, j + 1, w)
        end
    end
    return sparse(rows, cols, vals, length(input), n)
end

"""
    MeshMapper(mesh)

The mesh's basis functions at the input points (inlabru's `bm_fmesher`, see
[`basis`](@ref)): a `k × 2` matrix of planar points (or a tuple of two
coordinate vectors) for a [`TriangleMesh`](@ref), a `k × 3` matrix for a
[`SphereMesh`](@ref) or a [`TetrahedronMesh`](@ref), positions for an
[`IntervalMesh`](@ref), points along the axes of a [`Lattice2D`](@ref) or
[`LatticeND`](@ref), and for a [`TensorSpace`](@ref) a named tuple of these
by its spaces' names (e.g.
`field((space = (x, y), time = t); model, mapper = MeshMapper(tensor))`).
This is the default mapper of [`SPDE2`](@ref) and [`SPDE3`](@ref)
components.
"""
struct MeshMapper{M <: AbstractMesh} <: AbstractMapper
    mesh::M
end
latent_size(m::MeshMapper) = nbasis(m.mesh)
mapper_values(m::MeshMapper) = collect(1:nbasis(m.mesh))
jacobian(m::MeshMapper{<:TriangleMesh}, input::AbstractMatrix, numerics::Numerics = ExactNumerics()) =
    sparse(basis(m.mesh, Float64.(coalesce.(input, NaN)); numerics = numerics))
jacobian(m::MeshMapper{<:IntervalMesh}, input, numerics::Numerics = ExactNumerics()) =
    sparse(basis(m.mesh, [isabsent(x) ? NaN : Float64(x) for x in input]; numerics = numerics))
jacobian(m::MeshMapper{<:SphereMesh}, input::AbstractMatrix) = sparse(basis(m.mesh, Float64.(coalesce.(input, NaN))))
jacobian(m::MeshMapper{<:TetrahedronMesh}, input::AbstractMatrix, numerics::Numerics = ExactNumerics()) =
    sparse(basis(m.mesh, Float64.(coalesce.(input, NaN)); numerics = numerics))
jacobian(m::MeshMapper{<:Union{TensorSpace, Lattice2D, LatticeND}}, input, numerics::Numerics = ExactNumerics()) =
    basis(m.mesh, input; numerics)
# The inputs of a tensor space's spaces (one of them may be a single location).
input_rows(x::NamedTuple) = maximum(input_rows, values(x))

"""
    KroneckerMapper(main, group, replicate)

The mapper of a component with groups or replicates (inlabru's
`bm_kronecker`). Its latent vector holds the main mapper's nodes for every
group and replicate: main fastest, then group, then replicate, which is
R-INLA's order. The input is a named tuple `(main, group, replicate)`. An
observation's row of the Jacobian is the Kronecker product of its rows
under the three mappers.
"""
struct KroneckerMapper{M <: AbstractMapper, G <: AbstractMapper, R <: AbstractMapper} <: AbstractMapper
    main::M
    group::G
    replicate::R
end
latent_size(m::KroneckerMapper) = latent_size(m.main) * latent_size(m.group) * latent_size(m.replicate)
mapper_values(m::KroneckerMapper) = repeat(collect(mapper_values(m.main)), latent_size(m.group) * latent_size(m.replicate))
input_rows(x::NamedTuple{(:main, :group, :replicate)}) = input_rows(x.main)
mapper_offset(m::KroneckerMapper, input::NamedTuple) = mapper_offset(m.main, input.main)

function jacobian(m::KroneckerMapper, input::NamedTuple, numerics::Numerics = ExactNumerics())
    nm, ng = latent_size(m.main), latent_size(m.group)
    I, J, V = Int[], Int[], Float64[]
    parts = zip(sparse_rows(jacobian(m.main, input.main, numerics)), sparse_rows(jacobian(m.group, input.group, numerics)),
                sparse_rows(jacobian(m.replicate, input.replicate, numerics)))
    for (i, (main, group, rep)) in enumerate(parts), (j, a) in main, (g, b) in group, (r, c) in rep
        push!(I, i)
        push!(J, j + (g - 1) * nm + (r - 1) * nm * ng)
        push!(V, a * b * c)
    end
    return sparse(I, J, V, input_rows(input), latent_size(m))
end

"""
    HiddenNodesMapper(mapper, ids)

The mapper of a component whose latent model has hidden nodes: more latent
nodes than locations. These are R-INLA's augmented models (`aug.factor > 1`):
[`BYM`](@ref), [`BYM2`](@ref), [`RW2DIID`](@ref), [`Generic2`](@ref),
[`CRW2`](@ref), [`FGN`](@ref) and [`FGN2`](@ref), and also
[`IntSlope`](@ref). As in R-INLA's `f()`, the data see only the first nodes,
one per location; `mapper` maps the data to those locations, and the other
nodes have zero columns in the Jacobian. With groups and replicates, each
group and replicate holds a full block of nodes, with its own locations
first ([`KroneckerMapper`](@ref) of this mapper). The mapper's values are
`ids`, the IDs that R-INLA reports for every node ([`node_ids`](@ref)), and
its latent size is their number.

Components with such models get this mapper by themselves. The effect of
the component at data, in a predictor or in [`generate`](@ref), is its
value at the locations. Its latent vector, `<label>_latent`, and its
posterior summaries hold every node.
"""
struct HiddenNodesMapper{M <: AbstractMapper} <: AbstractMapper
    mapper::M
    ids::Vector{Any}
end
latent_size(m::HiddenNodesMapper) = length(m.ids)
mapper_values(m::HiddenNodesMapper) = m.ids
mapper_offset(m::HiddenNodesMapper, input) = mapper_offset(m.mapper, input)
function jacobian(m::HiddenNodesMapper, input, numerics::Numerics = ExactNumerics())
    I, J, V = findnz(sparse(jacobian(m.mapper, input, numerics)))
    return sparse(I, J, V, input_rows(input), latent_size(m))
end

"""
    visible_columns(mapper)

The columns of a mapper's Jacobian that data can reach: all of them, or, for
a model with hidden nodes ([`HiddenNodesMapper`](@ref)), those of its
locations in every group and replicate, main index fastest. inlabru's stack
holds one of R-INLA's `Predictor` rows for each of them.
"""
visible_columns(m::AbstractMapper) = 1:latent_size(m)
visible_columns(m::HiddenNodesMapper) = visible_columns(m.mapper)
# Whether a mapper hides latent values from the data by itself (a hidden
# CollectMapper, inlabru's bm_collect with `hidden = TRUE`).
hides_nodes(::AbstractMapper) = false
function visible_columns(m::KroneckerMapper)
    nm, ng, nr = latent_size(m.main), latent_size(m.group), latent_size(m.replicate)
    return [j + (g - 1) * nm + (r - 1) * nm * ng for r in 1:nr for g in 1:ng for j in visible_columns(m.main)]
end

# The (column, value) pairs of each row of a sparse matrix.
function sparse_rows(J::AbstractMatrix)
    At = sparse(J')
    return [[(rowvals(At)[k], nonzeros(At)[k]) for k in nzrange(At, i)] for i in 1:size(J, 1)]
end

# The mapper of group or replicate indices: integers 1, 2, … (up to `n`, or the
# largest given), or the sorted distinct values as factor levels.
function index_mapper(inputs, n)
    values = unique(x for input in inputs for x in input if !isabsent(x))
    if all(x -> x isa Real && isinteger(x) && x >= 1, values)
        return IndexMapper(something(n, isempty(values) ? 1 : Int(maximum(values))))
    end
    n === nothing || throw(ArgumentError("ngroup/nrep need integer indices 1, 2, …"))
    return FactorMapper(sort(values; by = string))
end

"""
    model_mapper(model)

The mapper a latent model brings with it (inlabru's `bru_get_mapper`), or
`nothing` for models mapped from their inputs' values.
"""
model_mapper(::AbstractLatentModel) = nothing
model_mapper(m::SPDE2) = MeshMapper(m.mesh)
model_mapper(m::SPDE3) = MeshMapper(m.mesh)
