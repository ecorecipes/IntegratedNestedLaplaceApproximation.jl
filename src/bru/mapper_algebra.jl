# inlabru's mapper algebra: sums, repeats, reparameterisations, pipes (with
# scaling and shifting stages), named tensor products and collections of
# mappers, the mapper of fmesher's collections of function spaces, and the
# evaluation of any mapper at a latent state, non-linear ones included
# (inlabru's `ibm_eval` and `ibm_jacobian`). Docs: docs/src/guide/bru.md.
#
# A component maps its latent vector through an affine mapper as `b + J u`
# (inlabru's core `bm_multi` mapper: the offset plus the Jacobian times the
# state), so the composites below give a component their Jacobian, computed
# as inlabru computes it (R's sparse products under INLACompat), and their
# offset. `mapper_value` evaluates a mapper part by part, as `ibm_eval` does.

"""
    is_linear_mapper(mapper)

Whether a mapper's effect is affine in the latent vector (inlabru's
`ibm_is_linear`): true but for non-linear mappers
([`AbstractNonlinearMapper`](@ref)) and the composites that hold one. A
component's mapper is affine, as inlabru's are; a non-linear mapper
transforms a component's effect as its `marginal`.
"""
is_linear_mapper(::AbstractMapper) = true
is_linear_mapper(::AbstractNonlinearMapper) = false

"""
    mapper_value(mapper, input, u, numerics = ExactNumerics())

A mapper's effect for `input` at the latent vector (or state) `u` (inlabru's
`ibm_eval`): `b + J u` for an affine mapper; a composite combines its parts'
effects as inlabru does (sums in order, pipes stage by stage); a non-linear
mapper ([`AbstractNonlinearMapper`](@ref)) defines its own.
"""
function mapper_value end

"""
    mapper_jacobian(mapper, input, u, numerics = ExactNumerics())

A mapper's Jacobian for `input` at the latent vector (or state) `u`
(inlabru's `ibm_jacobian` with a state), sparse: an affine mapper's
`jacobian(mapper, input, numerics)`; a composite's from its parts' (side by
side for sums, products for pipes, R's sparse products under
[`INLACompat`](@ref)); a non-linear mapper's own.
"""
function mapper_jacobian end

mapper_value(m::AbstractMapper, input, u) = mapper_value(m, input, u, ExactNumerics())
mapper_value(m::AbstractMapper, input, u, numerics::Numerics) =
    mapper_offset(m, input) .+ state_product(sparse(jacobian(m, input, numerics)), u, numerics)
mapper_jacobian(m::AbstractMapper, input, u) = mapper_jacobian(m, input, u, ExactNumerics())
mapper_jacobian(m::AbstractMapper, input, u, numerics::Numerics) = sparse(jacobian(m, input, numerics))

mapper_value(m::AbstractNonlinearMapper, input, u) =
    throw(ArgumentError("the non-linear mapper $(typeof(m)) defines no `mapper_value(mapper, input, state)`"))
mapper_value(m::AbstractNonlinearMapper, input, u, ::Numerics) = mapper_value(m, input, u)
mapper_jacobian(m::AbstractNonlinearMapper, input, u) =
    throw(ArgumentError("the non-linear mapper $(typeof(m)) defines no `mapper_jacobian(mapper, input, state)`"))
mapper_jacobian(m::AbstractNonlinearMapper, input, u, ::Numerics) = mapper_jacobian(m, input, u)

# A sparse matrix times a state: R's product under INLACompat (Matrix's, by
# CHOLMOD's cholmod_sdmult, sparse_dense_product), Julia's otherwise.
state_product(A::SparseMatrixCSC, u, numerics::INLACompat) = sparse_dense_product(A, u, numerics)
state_product(A::SparseMatrixCSC, u, ::Numerics) = A * u

# R's sparse product under INLACompat (Matrix's), Julia's otherwise.
sparse_product(A, B, ::INLACompat) =
    r_spmatmul(SparseMatrixCSC{Float64, Int}(sparse(A)), SparseMatrixCSC{Float64, Int}(sparse(B)))
sparse_product(A, B, ::Numerics) = sparse(A) * sparse(B)

# A composite's parts by name: a NamedTuple, or a Tuple or vector named 1, 2, ….
named_parts(parts::NamedTuple) = parts
named_parts(parts::Union{Tuple, AbstractVector}) = NamedTuple{Tuple(Symbol.(1:length(parts)))}(Tuple(parts))

# The inputs of a composite's parts: from a NamedTuple by name, or from a
# Tuple in order; a part without one has `nothing` (R's NULL input).
function part_inputs(names::Tuple, input)
    input isa NamedTuple && return Tuple(get(input, n, nothing) for n in names)
    input isa Tuple && return ntuple(k -> k <= length(input) ? input[k] : nothing, length(names))
    throw(ArgumentError("the input of a composite mapper is a named tuple with an input for each of its parts, " *
                        join(names, ", ")))
end
part_ranges(sizes) = [(sum(sizes[1:(k - 1)]; init = 0) + 1):sum(sizes[1:k]) for k in eachindex(sizes)]

# A composite's offset and Jacobian are its effect and Jacobian at a zero state
# (inlabru's at a NULL state).
composite_offset(m::AbstractMapper, input) = mapper_value(m, input, zeros(latent_size(m)))
composite_jacobian(m::AbstractMapper, input, numerics::Numerics) =
    mapper_jacobian(m, input, zeros(latent_size(m)), numerics)

# The number of rows of a mapper's effect for an input.
output_rows(::AbstractMapper, input) = input_rows(input)
output_rows(m::HiddenNodesMapper, input) = output_rows(m.mapper, input)
output_rows(m::KroneckerMapper, input::NamedTuple) = output_rows(m.main, input.main)

"""
    SumMapper(mappers; single_input = false)
    SumMapper(; name = mapper, ...)

The sum of the effects of several mappers, each of its own part of the
latent vector (inlabru's `bm_sum`): `mappers` is a `NamedTuple` (or a tuple
or vector, named `1`, `2`, …), and the input a `NamedTuple` with an input
for each (by name) or, with `single_input`, one input for all. The latent
vector holds the parts' in order (values `1, …, n`); the Jacobian is theirs
side by side, and the effect their sum, in order.
"""
struct SumMapper{T <: NamedTuple} <: AbstractMapper
    mappers::T
    single_input::Bool
end
SumMapper(mappers; single_input::Bool = false) = SumMapper(named_parts(mappers), single_input)
SumMapper(; mappers...) = SumMapper(NamedTuple(mappers))

sum_inputs(m::SumMapper, input) = m.single_input ? ntuple(_ -> input, length(m.mappers)) : part_inputs(keys(m.mappers), input)
latent_size(m::SumMapper) = sum(latent_size, values(m.mappers); init = 0)
mapper_values(m::SumMapper) = collect(1:latent_size(m))
function mapper_value(m::SumMapper, input, u, numerics::Numerics)
    ranges = part_ranges(map(latent_size, values(m.mappers)))
    return reduce(.+, [mapper_value(p, x, u[r], numerics) for (p, x, r) in zip(values(m.mappers), sum_inputs(m, input), ranges)])
end
function mapper_jacobian(m::SumMapper, input, u, numerics::Numerics)
    ranges = part_ranges(map(latent_size, values(m.mappers)))
    return reduce(hcat, [sparse(mapper_jacobian(p, x, u[r], numerics))
                         for (p, x, r) in zip(values(m.mappers), sum_inputs(m, input), ranges)])
end
output_rows(m::SumMapper, input) = output_rows(first(m.mappers), first(sum_inputs(m, input)))

"""
    RepeatMapper(mapper, n_rep; interleaved = false)

`n_rep` copies of a mapper's latent vector whose effects are summed
(inlabru's `bm_repeat`), all with the mapper's input: the latent vector
holds the copies one after the other or, `interleaved`, value by value
(`u₁[1], u₂[1], …, u₁[2], …`), and the Jacobian is the mapper's repeated.
With `n_rep` and `interleaved` vectors, contiguous repeats are joined and
summed with the interleaved ones ([`SumMapper`](@ref) with a single input),
as inlabru does; a single copy is the mapper itself.
"""
struct RepeatMapper{M <: AbstractMapper} <: AbstractMapper
    mapper::M
    n_rep::Int
    interleaved::Bool
end
function RepeatMapper(mapper::AbstractMapper, n_rep::Integer; interleaved::Bool = false)
    n_rep >= 1 || throw(ArgumentError("a mapper is repeated at least once"))
    return n_rep == 1 ? mapper : RepeatMapper(mapper, Int(n_rep), interleaved)
end
function RepeatMapper(mapper::AbstractMapper, n_rep::AbstractVector{<:Integer}; interleaved = false)
    flags = interleaved isa Bool ? fill(interleaved, length(n_rep)) : collect(Bool, interleaved)
    length(flags) == length(n_rep) || throw(DimensionMismatch("one `interleaved` flag per repeat count"))
    (length(n_rep) == 1 || !any(flags)) && return RepeatMapper(mapper, sum(n_rep); interleaved = first(flags))
    parts, contiguous = AbstractMapper[], 0
    for (n, f) in zip(n_rep, flags)
        if f
            contiguous > 0 && push!(parts, RepeatMapper(mapper, contiguous))
            contiguous = 0
            push!(parts, RepeatMapper(mapper, n; interleaved = true))
        else
            contiguous += n
        end
    end
    contiguous > 0 && push!(parts, RepeatMapper(mapper, contiguous))
    return length(parts) == 1 ? only(parts) : SumMapper(parts; single_input = true)
end

latent_size(m::RepeatMapper) = latent_size(m.mapper) * m.n_rep
mapper_values(m::RepeatMapper) = collect(1:latent_size(m))
# The latent positions of each copy.
function repeat_copies(m::RepeatMapper)
    n = latent_size(m.mapper)
    return [m.interleaved ? (r:m.n_rep:(m.n_rep * n)) : (((r - 1) * n + 1):(r * n)) for r in 1:m.n_rep]
end
mapper_value(m::RepeatMapper, input, u, numerics::Numerics) =
    reduce(.+, [mapper_value(m.mapper, input, u[c], numerics) for c in repeat_copies(m)])
function mapper_jacobian(m::RepeatMapper, input, u, numerics::Numerics)
    A = reduce(hcat, [sparse(mapper_jacobian(m.mapper, input, u[c], numerics)) for c in repeat_copies(m)])
    return m.interleaved ? A[:, invperm(reduce(vcat, collect.(repeat_copies(m))))] : A
end
output_rows(m::RepeatMapper, input) = output_rows(m.mapper, input)

"""
    ReparamMapper(mapper, B)

A mapper of the latent vector `w` through a change of basis, `u = B w`
(inlabru's `bm_reparam`): the effect is `mapper`'s at `B w`, the Jacobian
`J B` (R's sparse product under [`INLACompat`](@ref)), and the latent size
the number of columns of `B`. Its input is `mapper`'s.
"""
struct ReparamMapper{M <: AbstractMapper} <: AbstractMapper
    mapper::M
    B::SparseMatrixCSC{Float64, Int}
    function ReparamMapper(mapper::M, B::AbstractMatrix) where {M <: AbstractMapper}
        size(B, 1) == latent_size(mapper) ||
            throw(DimensionMismatch("the basis has $(size(B, 1)) rows for a mapper of $(latent_size(mapper)) latent values"))
        return new{M}(mapper, SparseMatrixCSC{Float64, Int}(sparse(B)))
    end
end
latent_size(m::ReparamMapper) = size(m.B, 2)
mapper_values(m::ReparamMapper) = collect(1:latent_size(m))
mapper_value(m::ReparamMapper, input, u, numerics::Numerics) =
    mapper_value(m.mapper, input, state_product(m.B, u, numerics), numerics)
mapper_jacobian(m::ReparamMapper, input, u, numerics::Numerics) =
    sparse_product(mapper_jacobian(m.mapper, input, state_product(m.B, u, numerics), numerics), m.B, numerics)
output_rows(m::ReparamMapper, input) = output_rows(m.mapper, input)

"""
    ScaleMapper()
    ScaleMapper(mapper)

A stage that multiplies its state by its input (inlabru's `bm_scale`; a
missing input is 0, no input leaves the state as it is), or, with `mapper`,
the [`PipeMapper`](@ref) of `mapper` and such a stage, whose input is
`(mapper = …, scale = …)`.
"""
struct ScaleMapper <: AbstractMapper end

"""
    ShiftMapper()
    ShiftMapper(mapper)

A stage that adds its input to its state (inlabru's `bm_shift`; a missing
input is 0, no input leaves the state as it is), or, with `mapper`, the
[`PipeMapper`](@ref) of `mapper` and such a stage, whose input is
`(mapper = …, shift = …)`.
"""
struct ShiftMapper <: AbstractMapper end

# A stage's input as numbers, missing values as zero.
stage_input(x) = [isabsent(v) ? 0.0 : Float64(v) for v in x]
mapper_value(::ScaleMapper, input, s, ::Numerics) = input === nothing ? s : s .* stage_input(input)
mapper_value(::ShiftMapper, input, s, ::Numerics) = input === nothing ? s : s .+ stage_input(input)
function mapper_jacobian(::ScaleMapper, input, s, ::Numerics)
    input === nothing && return sparse(1.0I, length(s), length(s))
    x = stage_input(input)
    return sparse(Diagonal(length(x) == 1 ? fill(only(x), length(s)) : x))
end
mapper_jacobian(::ShiftMapper, input, s, ::Numerics) = sparse(1.0I, length(s), length(s))

"""
    PipeMapper(mappers)
    PipeMapper(; name = mapper, ...)

Mappers in sequence (inlabru's `bm_pipe`): the first maps the latent
vector, and each next one takes the previous one's effect as its state,
e.g. a [`ScaleMapper`](@ref) or [`ShiftMapper`](@ref) stage, or a mapper
whose latent size is the length of the previous effect (a
[`MatrixMapper`](@ref) followed by an [`IndexMapper`](@ref) maps through a
matrix). `mappers` is a `NamedTuple` (or a tuple or vector, named `1`, `2`,
…), and the input a `NamedTuple` with an input for each stage, by name (a
stage without one has none). The Jacobian is the product of the stages'
(R's sparse products under [`INLACompat`](@ref)).
"""
struct PipeMapper{T <: NamedTuple} <: AbstractMapper
    mappers::T
end
PipeMapper(mappers::Union{Tuple, AbstractVector}) = PipeMapper(named_parts(mappers))
PipeMapper(; mappers...) = PipeMapper(NamedTuple(mappers))
ScaleMapper(mapper::AbstractMapper) = PipeMapper((mapper = mapper, scale = ScaleMapper()))
ShiftMapper(mapper::AbstractMapper) = PipeMapper((mapper = mapper, shift = ShiftMapper()))

latent_size(m::PipeMapper) = latent_size(first(m.mappers))
mapper_values(m::PipeMapper) = mapper_values(first(m.mappers))
function mapper_value(m::PipeMapper, input, u, numerics::Numerics)
    s = u
    for (p, x) in zip(values(m.mappers), part_inputs(keys(m.mappers), input))
        s = mapper_value(p, x, s, numerics)
    end
    return s
end
function mapper_jacobian(m::PipeMapper, input, u, numerics::Numerics)
    s, A = u, nothing
    for (p, x) in zip(values(m.mappers), part_inputs(keys(m.mappers), input))
        J = mapper_jacobian(p, x, s, numerics)
        A = A === nothing ? sparse(J) : sparse_product(J, A, numerics)
        s = mapper_value(p, x, s, numerics)
    end
    return A
end
output_rows(m::PipeMapper, input) = length(mapper_offset(m, input))

"""
    MultiMapper(mappers)
    MultiMapper(; name = mapper, ...)

The row-wise Kronecker product of affine mappers (inlabru's `bm_multi`), for
a latent field on a product of spaces: the input is a `NamedTuple` with an
input for each mapper, the latent vector holds `∏ nₖ` values with the first
mapper's index fastest, and each row of the Jacobian is the Kronecker product
of the mappers' rows (fmesher's `fm_row_kron`). The mappers' offsets add up.
"""
struct MultiMapper{T <: NamedTuple} <: AbstractMapper
    mappers::T
    function MultiMapper(mappers::T) where {T <: NamedTuple}
        all(is_linear_mapper, values(mappers)) || throw(ArgumentError("a MultiMapper takes affine mappers only"))
        return new{T}(mappers)
    end
end
MultiMapper(mappers::Union{Tuple, AbstractVector}) = MultiMapper(named_parts(mappers))
MultiMapper(; mappers...) = MultiMapper(NamedTuple(mappers))

latent_size(m::MultiMapper) = prod(latent_size, values(m.mappers); init = 1)
mapper_values(m::MultiMapper) = collect(1:latent_size(m))
mapper_offset(m::MultiMapper, input) =
    reduce(.+, [mapper_offset(p, x) for (p, x) in zip(values(m.mappers), part_inputs(keys(m.mappers), input))])
function jacobian(m::MultiMapper, input, numerics::Numerics = ExactNumerics())
    Js = [sparse(jacobian(p, x, numerics)) for (p, x) in zip(values(m.mappers), part_inputs(keys(m.mappers), input))]
    return foldl((A, B) -> row_kron(B, A), Js)
end
output_rows(m::MultiMapper, input) = output_rows(first(m.mappers), first(part_inputs(keys(m.mappers), input)))

"""
    CollectMapper(mappers; hidden = false)
    CollectMapper(; name = mapper, ...)
    CollectMapper(collection::SpaceCollection; hidden = false)

A collection of mappers of consecutive parts of the latent vector (inlabru's
`bm_collect`): the input is a `NamedTuple` with an input for each mapper,
the effects are theirs one after the other, and the Jacobian is block
diagonal. With `hidden`, as R-INLA's models with hidden nodes see their
data, the data see only the first mapper: the input is its input, and the
other mappers' latent values have zero columns. A component of such a model
(e.g. `BYM2` with `CollectMapper((u = IndexMapper(n), v = IndexMapper(n));
hidden = true)`, inlabru's own mapper for it) then reports every latent
value, as with its default mapper.

A [`SpaceCollection`](@ref) (fmesher's `fm_collect`) gives the collection
of its spaces' [`MeshMapper`](@ref)s, named as its spaces. `MeshMapper` of
the collection is instead one mapper that keeps the data's rows, each row
in the space its input names (`(loc = …, index = …)`).
"""
struct CollectMapper{T <: NamedTuple} <: AbstractMapper
    mappers::T
    hidden::Bool
end
CollectMapper(mappers; hidden::Bool = false) = CollectMapper(named_parts(mappers), hidden)
CollectMapper(; mappers...) = CollectMapper(NamedTuple(mappers))

latent_size(m::CollectMapper) = sum(latent_size, values(m.mappers); init = 0)
# The values R-INLA's model takes (inlabru's with `inla_f`): the first
# mapper's for a hidden collection.
mapper_values(m::CollectMapper) = m.hidden ? mapper_values(first(m.mappers)) : collect(1:latent_size(m))
collected_inputs(m::CollectMapper, input) = m.hidden ? (input,) : part_inputs(keys(m.mappers), input)
function mapper_value(m::CollectMapper, input, u, numerics::Numerics)
    ranges = part_ranges(map(latent_size, values(m.mappers)))
    return reduce(vcat, [mapper_value(p, x, u[r], numerics)
                         for (p, x, r) in zip(values(m.mappers), collected_inputs(m, input), ranges)])
end
function mapper_jacobian(m::CollectMapper, input, u, numerics::Numerics)
    ranges = part_ranges(map(latent_size, values(m.mappers)))
    blocks = [sparse(mapper_jacobian(p, x, u[r], numerics))
              for (p, x, r) in zip(values(m.mappers), collected_inputs(m, input), ranges)]
    m.hidden || return blockdiag(blocks...)
    A = only(blocks)
    return [A spzeros(size(A, 1), latent_size(m) - size(A, 2))]
end
output_rows(m::CollectMapper, input) =
    sum(output_rows(p, x) for (p, x) in zip(values(m.mappers), collected_inputs(m, input)))
hides_nodes(m::CollectMapper) = m.hidden
visible_columns(m::CollectMapper) = m.hidden ? (1:latent_size(first(m.mappers))) : (1:latent_size(m))

collection_names(c::SpaceCollection) = isempty(c.names) ? Tuple(Symbol.(1:length(c.spaces))) : Tuple(c.names)
CollectMapper(c::SpaceCollection; hidden::Bool = false) =
    CollectMapper(NamedTuple{collection_names(c)}(Tuple(MeshMapper(s) for s in c.spaces)), hidden)

# The composites' offsets and Jacobians, and their linearity.
for M in (:SumMapper, :RepeatMapper, :ReparamMapper, :PipeMapper, :CollectMapper)
    @eval mapper_offset(m::$M, input) = composite_offset(m, input)
    @eval jacobian(m::$M, input, numerics::Numerics = ExactNumerics()) = composite_jacobian(m, input, numerics)
end
is_linear_mapper(m::Union{SumMapper, PipeMapper, CollectMapper}) = all(is_linear_mapper, values(m.mappers))
is_linear_mapper(m::Union{RepeatMapper, ReparamMapper}) = is_linear_mapper(m.mapper)

# fmesher's collection of function spaces as one space (bm_fmesher of an
# fm_collect): each row in the space its index names, by number or name.
function jacobian(m::MeshMapper{<:SpaceCollection}, input::NamedTuple, numerics::Numerics = ExactNumerics())
    (haskey(input, :loc) && haskey(input, :index)) ||
        throw(ArgumentError("the input of a collection of spaces is `(loc = …, index = …)`"))
    index = [isabsent(i) ? 0 : i isa Real && isinteger(i) ? Int(i) : i for i in input.index]
    loc = input.loc isa AbstractMatrix ? Float64.(coalesce.(input.loc, NaN)) :
          [isabsent(x) ? NaN : Float64(x) for x in input.loc]
    return sparse(basis(m.mesh, loc; index, numerics))
end
