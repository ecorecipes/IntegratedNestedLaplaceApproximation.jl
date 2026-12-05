# R-INLA's inla.stack: observation matrices, responses and effects of several
# blocks (observations, predictions, ...) assembled into one predictor
# matrix and data list. Docs: docs/src/guide/spatial.md.

"""
    INLAStack

A data stack, R-INLA's `inla.stack` object: the predictor matrix `A`
(`M × N`), the data columns (`data`, length `M`: the response and other
observation-level data such as `E`), the effect columns (`effects`,
length `N`: covariates and `f()` indices, `missing` where a block has no
value) and, for each tag, the rows of the data and of the effects that its
blocks contributed. Build stacks with [`INLAStack`](@ref) and fit them with
`inla(@inlaformula(y ~ ...), stack; ...)`; see also
[`stack_data`](@ref), [`INLAStack`](@ref) and [`stack_index`](@ref).
"""
struct INLAStack
    A::SparseMatrixCSC{Float64, Int}
    data::NamedTuple
    effects::NamedTuple
    tags::Vector{String}
    data_index::Dict{String, Vector{Int}}
    effects_index::Dict{String, Vector{Union{Missing, Int}}}
end

function Base.show(io::IO, s::INLAStack)
    print(io, "INLAStack(data: (", join(keys(s.data), ", "), "), effects: (", join(keys(s.effects), ", "),
          "), A: ", size(s.A, 1), " × ", size(s.A, 2), ")")
end

# `INLAStack(; data, A, effects, tag, compress, remove_unused)` and `vcat(stacks...)`
# (src/frontend/api_names.jl), R-INLA's inla.stack and inla.stack.join.
function build_stack(; data, A, effects, tag::AbstractString = "", compress::Bool = true, remove_unused::Bool = true)
    As, Es = stack_blocks(A, effects)
    length(As) == length(Es) ||
        throw(DimensionMismatch("A has $(counted(length(As), "block")) but effects has $(length(Es)); give one " *
                                "A block per effect block, as vectors like R-INLA's lists"))
    blocks = map(enumerate(zip(As, Es))) do (k, (a, e))
        columns = recycle_columns(named_columns(e, "effect block $k"), stack_block_ncol(a), false,
                                  "effect block $k")
        nrow = isempty(columns) ? stack_block_ncol(a) : length(last(first(columns)))
        (A = stack_block_matrix(a, nrow, k), columns = columns, nrow = nrow)
    end
    M = size(first(blocks).A, 1)
    all(b -> size(b.A, 1) == M, blocks) ||
        throw(DimensionMismatch("the A blocks have different numbers of rows: $(join((size(b.A, 1) for b in blocks), ", "))"))
    data_columns = recycle_columns(named_columns(data, "data"), M, true, "data"; matrices = true)
    effects_columns = bind_columns([b.columns for b in blocks], [b.nrow for b in blocks])
    check_stack_names(data_columns, effects_columns)
    N = sum(b.nrow for b in blocks)
    tags = [String(tag)]
    s = INLAStack(reduce(hcat, (b.A for b in blocks)), stack_namedtuple(data_columns),
                  stack_namedtuple(effects_columns), tags,
                  Dict(tags[1] => collect(1:M)), Dict(tags[1] => collect(Union{Missing, Int}, 1:N)))
    return finish_stack(s, compress, remove_unused)
end

function build_stack(stacks::INLAStack...; compress::Bool = true, remove_unused::Bool = true)
    isempty(stacks) && throw(ArgumentError("give stacks to join, or data, A and effects"))
    nrows(nt) = isempty(nt) ? 0 : length(first(nt))
    data_rows = [size(s.A, 1) for s in stacks]
    effect_rows = [size(s.A, 2) for s in stacks]
    data = bind_columns([collect(pairs(s.data)) for s in stacks], data_rows)
    effects = bind_columns([collect(pairs(s.effects)) for s in stacks], effect_rows)
    check_stack_names(data, effects)
    tags = unique(reduce(vcat, (s.tags for s in stacks)))
    data_index = Dict(t => Int[] for t in tags)
    effects_index = Dict(t => Union{Missing, Int}[] for t in tags)
    data_offset = effect_offset = 0
    for s in stacks
        for t in s.tags
            append!(data_index[t], s.data_index[t] .+ data_offset)
            append!(effects_index[t], s.effects_index[t] .+ effect_offset)
        end
        data_offset += size(s.A, 1)
        effect_offset += size(s.A, 2)
    end
    A = blockdiag((s.A for s in stacks)...)
    s = INLAStack(A, stack_namedtuple(data), stack_namedtuple(effects), tags, data_index, effects_index)
    return finish_stack(s, compress, remove_unused)
end

# The blocks of A and of the effects. A vector of numbers is one column, or,
# with effects given as a vector of as many blocks, a number per block (R's
# `A = list(1)`); a single A block takes the only block of such a vector.
function stack_blocks(A, effects)
    A isa Union{Tuple, AbstractVector} && !(A isa AbstractVector{<:Real}) && return collect(Any, A), collect(Any, effects)
    is_block(e) = e isa Union{NamedTuple, Pair, AbstractDict} || Tables.istable(e)
    effects isa Union{Tuple, AbstractVector} && !isempty(effects) && all(is_block, effects) ||
        return Any[A], Any[effects]
    numbers = A isa AbstractVector{<:Real} && length(A) == length(effects)
    return (numbers ? collect(Any, A) : Any[A]), collect(Any, effects)
end

function finish_stack(s::INLAStack, compress::Bool, remove_unused::Bool)
    compress && return stack_compress(s; remove_unused = remove_unused)
    remove_unused && return stack_remove_unused(s)
    return s
end

# Named columns of a data or effect block, as name => vector-or-scalar pairs.
function named_columns(x, what)
    x isa Pair && return Pair{Symbol, Any}[Symbol(first(x)) => last(x)]
    x isa NamedTuple && return Pair{Symbol, Any}[k => v for (k, v) in pairs(x)]
    x isa AbstractDict && return Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(x)]
    Tables.istable(x) && return Pair{Symbol, Any}[k => v for (k, v) in pairs(Tables.columntable(x))]
    throw(ArgumentError("$what must have named columns (a NamedTuple, a dictionary or a table)"))
end

# R's parse.input.list: scalars are repeated to n (if n > 1, else to the
# length of the other columns); with `strict`, every column must have n rows.
# With `matrices`, a column may be a matrix of n rows.
function recycle_columns(columns, n::Integer, strict::Bool, what; matrices::Bool = false)
    vectors = [length(v) for (_, v) in columns if v isa AbstractVector]
    target = n > 1 || strict ? n : isempty(vectors) ? 1 : maximum(vectors)
    out = map(columns) do (name, v)
        if v isa AbstractMatrix
            matrices || throw(ArgumentError("$what: matrix-valued column $name is not supported"))
            size(v, 1) == target ||
                throw(DimensionMismatch("$what: matrix column $name has $(size(v, 1)) rows, expected $target"))
            return name => Matrix(v)
        end
        v isa AbstractVector || return name => fill(v, target)
        length(v) == target && return name => collect(v)
        length(v) == 1 && n <= 1 && !strict && return name => fill(only(v), target)
        throw(DimensionMismatch("$what: column $name has $(length(v)) rows, expected $target"))
    end
    names = first.(out)
    allunique(names) || throw(ArgumentError("$what: column names must be unique"))
    return out
end

stack_block_ncol(a::Number) = 1
stack_block_ncol(a::AbstractVector) = 1
stack_block_ncol(a::AbstractMatrix) = size(a, 2)

# One block of A as a sparse matrix: a vector is a column, a number (or a
# 1 × 1 matrix) with a longer effect block is a multiple of the identity.
function stack_block_matrix(a, nrow::Integer, k::Integer)
    a isa Number && return sparse(Float64(a) * I, nrow, nrow)
    a isa AbstractVector && (a = reshape(a, :, 1))
    if size(a, 2) == 1 && nrow > 1
        size(a, 1) == 1 ||
            throw(DimensionMismatch("A block $k has one column but its effect block has $nrow rows"))
        return sparse(Float64(a[1, 1]) * I, nrow, nrow)
    end
    size(a, 2) == nrow ||
        throw(DimensionMismatch("A block $k has $(size(a, 2)) columns but its effect block has $nrow rows"))
    return SparseMatrixCSC{Float64, Int}(sparse(a))
end

# dplyr::bind_rows: the union of the blocks' columns (in order of appearance),
# missing where a block lacks one. Matrix columns (R's multi-column data)
# must have the same number of columns wherever they occur.
function bind_columns(blocks, nrows)
    names = unique(reduce(vcat, ([first(p) for p in b] for b in blocks); init = Symbol[]))
    return map(names) do name
        present = [last(p) for b in blocks for p in b if first(p) == name]
        widths = unique(v isa AbstractMatrix ? size(v, 2) : 0 for v in present)
        length(widths) == 1 ||
            throw(DimensionMismatch("column $name has different numbers of columns in the stacks: $widths"))
        width = only(widths)
        parts = map(zip(blocks, nrows)) do (b, n)
            i = findfirst(p -> first(p) == name, b)
            i !== nothing && return last(b[i])
            width == 0 ? fill(missing, n) : fill(missing, n, width)
        end
        name => reduce(vcat, parts)
    end
end

function check_stack_names(data, effects)
    common = intersect(first.(data), first.(effects))
    isempty(common) || throw(ArgumentError("names of data and effects must differ; both have $(join(common, ", "))"))
end

stack_namedtuple(columns) = NamedTuple{Tuple(first.(columns))}(Tuple(last.(columns)))

"""
    stack_compress(stack; remove_unused = true)

R-INLA's `inla.stack.compress`: effect rows that equal an earlier row (in all
effect columns, `missing` equal to `missing`) are removed, and their columns
of `A` added to the column of the first such row. The remaining rows keep
their order, and the tags' effect rows are renumbered. Then, with
`remove_unused`, [`stack_remove_unused`](@ref).
"""
function stack_compress(s::INLAStack; remove_unused::Bool = true)
    N = size(s.A, 2)
    N < 2 && return s
    columns = values(s.effects)
    normalise(x) = x isa AbstractFloat && iszero(x) ? zero(x) : x            # -0.0 equals 0.0
    first_row = Dict{Any, Int}()
    target = collect(1:N)
    for r in 1:N
        target[r] = get!(first_row, Tuple(normalise(c[r]) for c in columns), r)
    end
    return remap_effects(s, target, remove_unused)
end

"""
    stack_remove_unused(stack)

R-INLA's `inla.stack.remove.unused`: effect rows whose column of `A` is zero
are removed; the tags' references to them become `missing`.
"""
function stack_remove_unused(s::INLAStack)
    N = size(s.A, 2)
    N < 2 && return s
    used = [any(!iszero, view(nonzeros(s.A), nzrange(s.A, j))) for j in 1:N]
    return remap_effects(s, [used[j] ? j : 0 for j in 1:N], false)
end

# Keep effect row j where target[j] == j, merge it into target[j] where that
# is another row, drop it where target[j] == 0.
function remap_effects(s::INLAStack, target::Vector{Int}, remove_unused::Bool)
    N = size(s.A, 2)
    kept = [target[j] == j for j in 1:N]
    position = cumsum(kept)
    new = [target[j] == 0 ? 0 : position[target[j]] for j in 1:N]
    I, J, V = findnz(s.A)
    keep = new[J] .> 0
    A = sparse(I[keep], new[J[keep]], V[keep], size(s.A, 1), count(kept))
    effects = map(c -> c[kept], s.effects)
    renumber(i) = ismissing(i) || new[i] == 0 ? missing : new[i]
    index = Dict(t => Union{Missing, Int}[renumber(i) for i in v] for (t, v) in s.effects_index)
    result = INLAStack(A, s.data, effects, s.tags, s.data_index, index)
    return remove_unused ? stack_remove_unused(result) : result
end

# The predictor matrix of a stack (R-INLA's inla.stack.A), `stack.A`.
stack_matrix(s::INLAStack) = s.A

"""
    stack_data(stack; extra...)

The data and effect columns of a stack, followed by any `extra` columns or
objects, as a `NamedTuple` (R-INLA's `inla.stack.data`). The data columns
have one entry per row of [`INLAStack`](@ref), the effects one per column.
"""
stack_data(s::INLAStack; extra...) = merge(s.data, s.effects, NamedTuple(extra))

"""
    stack_lhs(stack)

The data columns of a stack, one entry per row of [`INLAStack`](@ref), as a
`NamedTuple` (R-INLA's `inla.stack.LHS`). [`stack_data`](@ref) merges them
with the effect columns, [`stack_rhs`](@ref).
"""
stack_lhs(s::INLAStack) = s.data

"""
    stack_rhs(stack)

The effect columns of a stack, one entry per column of [`INLAStack`](@ref), as
a `NamedTuple` (R-INLA's `inla.stack.RHS`); see [`stack_lhs`](@ref).
"""
stack_rhs(s::INLAStack) = s.effects

"""
    stack_index(stack, tag = nothing)

The rows that the blocks tagged `tag` (a string, several strings, or
`nothing` for all tags) contribute, as R-INLA's `inla.stack.index`: `data`
indexes the observation rows (the `APredictor` rows of the linear predictor
and fitted values), `effects` the effect rows, offset by the number of
observation rows so that it indexes the `Predictor` rows of
`summary_linear_predictor`. Effect rows removed as unused are `missing`.
"""
function stack_index(s::INLAStack, tag = nothing)
    tags = tag === nothing ? s.tags : tag isa AbstractString ? [String(tag)] : collect(String, tag)
    for t in tags
        t in s.tags || throw(ArgumentError("the stack has no tag \"$t\""))
    end
    M = size(s.A, 1)
    data = reduce(vcat, (s.data_index[t] for t in tags); init = Int[])
    effects = reduce(vcat, (s.effects_index[t] for t in tags); init = Union{Missing, Int}[])
    return (data = data, effects = effects .+ M)
end

"""
    inla(formula, stack::INLAStack; control_predictor = (;), kwargs...)

Fit a model to the data of a stack: `inla(formula, stack_data(stack);
control_predictor = (A = stack.A,), kwargs...)`, as R-INLA's
`inla(formula, data = inla.stack.data(stack), control.predictor =
list(A = inla.stack.A(stack)))`. Other `control_predictor` options (`link`)
are kept.
"""
inla(formula::StatsModels.FormulaTerm, s::INLAStack; control_predictor::NamedTuple = (;), kwargs...) =
    inla(formula, stack_data(s); control_predictor = merge(control_predictor, (A = stack_matrix(s),)), kwargs...)
