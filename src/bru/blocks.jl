# fmesher's block helpers (fm_block, fm_block_eval, fm_block_logsumexp_eval,
# fm_block_weights, fm_block_log_weights): sums of weighted values by block,
# as aggregation in a predictor uses them. Own implementations from
# fmesher's documentation; under INLACompat with R's exp and log (the C
# library's) and block sums in row order, as R computes them.

# fmesher's fm_block_prep: the blocks of `n` values (all 1 by default, a single
# block repeated), clamped to 1:n_block, and the weights or log-weights.
function block_prep(block, weights, log_weights, n_block, n::Integer)
    b = block === nothing || (block isa AbstractVector && isempty(block)) ? ones(Int, n) :
        block isa Integer ? fill(Int(block), n) : collect(Int, block)
    length(b) == n || throw(DimensionMismatch("$(length(b)) blocks for $n values"))
    if !isempty(b) && minimum(b) < 1
        @warn "min(block) = $(minimum(b)) < 1; setting smaller blocks to 1"
        b = max.(b, 1)
    end
    nb = n_block === nothing ? maximum(b; init = 0) : Int(n_block)
    if !isempty(b) && maximum(b) > nb
        @warn "max(block) = $(maximum(b)) > n_block = $nb; setting larger blocks to n_block"
        b = min.(b, nb)
    end
    if weights !== nothing && log_weights !== nothing
        @warn "Both weights and log_weights given; using log_weights"
        weights = nothing
    end
    expand(w) = w === nothing ? nothing : w isa Real ? fill(Float64(w), n) : collect(Float64, w)
    return b, nb, expand(weights), expand(log_weights)
end

# The number of values the inputs describe.
block_count(values, block, weights, log_weights) =
    values !== nothing ? length(values) :
    maximum(x -> x === nothing ? 0 : x isa Real ? 1 : length(x), (block, weights, log_weights); init = 0)

block_exp(x, numerics::Numerics) = numerics isa INLACompat ? libm_exp(Float64(x)) : exp(x)
block_log(x, numerics::Numerics) = numerics isa INLACompat ? libm_log(Float64(x)) : log(x)

# Sums of `x` by block, in row order.
function block_sums(b::AbstractVector{Int}, x::AbstractVector, nb::Integer)
    s = zeros(nb)
    for (i, k) in enumerate(b)
        s[k] += x[i]
    end
    return s
end

# The largest of `v` in each block, NaN if any is, 0 for blocks without rows.
function block_maxima(b::AbstractVector{Int}, v::AbstractVector, nb::Integer)
    shift, seen = zeros(nb), falses(nb)
    for (i, k) in enumerate(b)
        if !seen[k]
            shift[k], seen[k] = v[i], true
        elseif isnan(v[i]) || v[i] > shift[k]
            isnan(shift[k]) || (shift[k] = v[i])
        end
    end
    return shift
end

function rescaled_log_weights(b, nb, lw, numerics)
    shift = block_maxima(b, lw, nb)
    s = block_sums(b, [block_exp(lw[i] - shift[b[i]], numerics) for i in eachindex(lw)], nb)
    total = [block_log(s[k], numerics) + shift[k] for k in 1:nb]
    return [lw[i] - total[b[i]] for i in eachindex(lw)]
end

"""
    block_log_weights(block; weights = nothing, log_weights = nothing, rescale = false, n_block = nothing,
                      numerics = ExactNumerics())

The log-weights of values in blocks (fmesher's `fm_block_log_weights`):
`log_weights`, else the log of `weights` (default 1); with `rescale`, less
each block's log-sum-exp, so that each block's weights sum to 1. `block`
gives each value's block (`1, …, n_block`; by default all 1).
"""
function block_log_weights(block = nothing; weights = nothing, log_weights = nothing, rescale::Bool = false,
                           n_block = nothing, numerics::Numerics = ExactNumerics())
    n = block_count(nothing, block, weights, log_weights)
    b, nb, w, lw = block_prep(block, weights, log_weights, n_block, n)
    lw = lw !== nothing ? lw : w === nothing ? zeros(n) : [block_log(x, numerics) for x in w]
    return rescale ? rescaled_log_weights(b, nb, lw, numerics) : lw
end

"""
    block_weights(block; weights = nothing, log_weights = nothing, rescale = false, n_block = nothing,
                  numerics = ExactNumerics())

The weights of values in blocks (fmesher's `fm_block_weights`): `weights`
(default 1), or the exponential of `log_weights`; with `rescale`, divided by
each block's sum (by way of the log-weights when they are given).
"""
function block_weights(block = nothing; weights = nothing, log_weights = nothing, rescale::Bool = false,
                       n_block = nothing, numerics::Numerics = ExactNumerics())
    n = block_count(nothing, block, weights, log_weights)
    b, nb, w, lw = block_prep(block, weights, log_weights, n_block, n)
    if lw !== nothing
        rescale && (lw = rescaled_log_weights(b, nb, lw, numerics))
        return [block_exp(x, numerics) for x in lw]
    end
    w = w === nothing ? ones(n) : w
    rescale || return w
    s = block_sums(b, w, nb)
    return [w[i] / s[b[i]] for i in eachindex(w)]
end

"""
    block_matrix(block; weights = nothing, log_weights = nothing, rescale = false, n_block = nothing,
                 numerics = ExactNumerics())

The sparse `n_block × n` matrix of the weights of values in blocks (fmesher's
`fm_block`), with row `block[i]` holding [`block_weights`](@ref)'s weight
`i` (zeros left out): its product with values is [`block_sum`](@ref).
"""
function block_matrix(block = nothing; weights = nothing, log_weights = nothing, rescale::Bool = false,
                      n_block = nothing, numerics::Numerics = ExactNumerics())
    n = block_count(nothing, block, weights, log_weights)
    b, nb, _, _ = block_prep(block, weights, log_weights, n_block, n)
    w = block_weights(b; weights, log_weights, rescale, n_block = nb, numerics)
    keep = findall(!iszero, w)
    return sparse(b[keep], keep, w[keep], nb, n)
end

"""
    block_sum(values, block; weights = nothing, log_weights = nothing, rescale = false, n_block = nothing,
              numerics = ExactNumerics())

The weighted sum of the values of each block (fmesher's `fm_block_eval`):
`Σᵢ wᵢ vᵢ` over the values in the block, with the weights of
[`block_weights`](@ref) (`rescale` makes it a weighted average); 0 for
blocks without values.
"""
function block_sum(values::AbstractVector{<:Real}, block = nothing; weights = nothing, log_weights = nothing,
                   rescale::Bool = false, n_block = nothing, numerics::Numerics = ExactNumerics())
    b, nb, _, _ = block_prep(block, weights, log_weights, n_block, length(values))
    w = block_weights(b; weights, log_weights, rescale, n_block = nb, numerics)
    return block_sums(b, [values[i] * w[i] for i in eachindex(values)], nb)
end

"""
    block_logsumexp(values, block; weights = nothing, log_weights = nothing, rescale = false,
                    n_block = nothing, log = true, numerics = ExactNumerics())

The log of the weighted sum of the exponentials of the values of each block
(fmesher's `fm_block_logsumexp_eval`), `log Σᵢ wᵢ exp(vᵢ)`, computed with
each block's largest term factored out; with `log = false`, the sum itself.
`rescale` makes it the log of a weighted average.
"""
function block_logsumexp(values::AbstractVector{<:Real}, block = nothing; weights = nothing,
                         log_weights = nothing, rescale::Bool = false, n_block = nothing, log::Bool = true,
                         numerics::Numerics = ExactNumerics())
    b, nb, _, _ = block_prep(block, weights, log_weights, n_block, length(values))
    lw = block_log_weights(b; weights, log_weights, rescale, n_block = nb, numerics)
    wv = [values[i] + lw[i] for i in eachindex(values)]
    shift = block_maxima(b, wv, nb)
    s = block_sums(b, [block_exp(wv[i] - shift[b[i]], numerics) for i in eachindex(wv)], nb)
    return log ? [block_log(s[k], numerics) + shift[k] for k in 1:nb] :
           [s[k] * block_exp(shift[k], numerics) for k in 1:nb]
end
