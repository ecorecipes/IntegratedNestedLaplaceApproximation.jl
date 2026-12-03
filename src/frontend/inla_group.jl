# R-INLA's inla.group, which bins a covariate so that a random walk on it has
# fewer nodes (`f(inla.group(x), model = "rw2")`), and inla.idx. The bins are
# R's: the breaks of cut() (seq.int's) or the type 7 quantiles, and the
# values R's medians, computed as R computes them.

"""
    bin_covariate(x; n = 25, method = :cut, idx_only = false)

R-INLA's `inla.group`: the covariate `x` binned into `n` groups, each value
replaced by the median of its group (or, with `idx_only`, by the group's
number). With `method = :cut` the groups are intervals of equal length (R's
`cut(x, n)`), with `:quantile` intervals between the quantiles at R's
`ppoints(n - 1)` (and 0 and 1), so of about equal counts. Missing values
(and `NaN`s) stay missing. The breaks and medians are R's, bit for bit
(`seq.int`, the type 7 quantiles and `median`), so the binned values, which
become the locations of a random walk, are R-INLA's.

In a formula, `f(bin_covariate(x; n = 20), RW2())` bins the data's column `x`
when the model is fitted (see [`@inlaformula`](@ref)); the term is named
after the expression, `"bin_covariate(x; n = 20)"`.

Two of R-INLA's quirks are corrected: with `n = 1` and `idx_only`, R-INLA
returns the median rather than the group number 1, and with
`method = :quantile` and a constant `x`, R's `cut` takes the single break
for a number of intervals (an error, or several groups); here every value is
in one group.

```julia
bin_covariate(1:10; n = 2)                  # [3.0, 3.0, 3.0, 3.0, 3.0, 8.0, 8.0, 8.0, 8.0, 8.0]
bin_covariate(x; n = 20, method = :quantile)
```
"""
function bin_covariate(x::AbstractVector; n::Integer = 25, method = :cut, idx_only::Bool = false)
    method = Symbol(method)
    method in (:cut, :quantile) || throw(ArgumentError("method must be :cut or :quantile, not $(repr(method))"))
    n >= 1 || throw(ArgumentError("the number of groups must be positive, not $n"))
    values = collect(x)
    present = [i for (i, v) in enumerate(values) if !(ismissing(v) || isnan(v))]
    out = Vector{any(ismissing, values) ? Union{Missing, Float64} : Float64}(undef, length(values))
    for (i, v) in enumerate(values)
        out[i] = ismissing(v) ? missing : Float64(v)
    end
    out[present] = group_values(Float64[values[i] for i in present], Int(n), method, idx_only)
    return out
end

function group_values(x::Vector{Float64}, n::Int, method::Symbol, idx_only::Bool)
    isempty(x) && return x
    breaks = n == 1 ? Float64[] : method === :cut ? r_cut_breaks(x, n) : unique(r_quantiles(x, [0.0; r_ppoints(n - 1); 1.0]))
    if length(breaks) < 2
        return idx_only ? ones(length(x)) : fill(r_median(x), length(x))
    end
    codes = r_bincode(x, breaks; include_lowest = method === :quantile)
    idx_only && return Float64.(codes)
    members = [Float64[] for _ in 1:(length(breaks) - 1)]
    for (v, k) in zip(x, codes)
        push!(members[k], v)
    end
    medians = [isempty(m) ? NaN : r_median(m) for m in members]
    return medians[codes]
end

# The breaks of R's cut(x, n): n + 1 equally spaced points (seq.int) over the
# range of x, the outer ones moved out by a thousandth of it.
function r_cut_breaks(x::Vector{Float64}, n::Int)
    lo, hi = extrema(x)
    dx = hi - lo
    if dx == 0
        dx = lo != 0 ? abs(lo) : 1.0
        return r_seq_int(lo - dx / 1000, hi + dx / 1000, n + 1)
    end
    breaks = r_seq_int(lo, hi, n + 1)
    breaks[1], breaks[end] = lo - dx / 1000, hi + dx / 1000
    return breaks
end

# R's ppoints(m): (i - a)/(m + 1 - 2a), a = 3/8 for m ≤ 10, else 1/2.
function r_ppoints(m::Int)
    a = m <= 10 ? 3 / 8 : 1 / 2
    return [(i - a) / ((m + 1.0) - 2a) for i in 1:m]
end

# R's quantile(x, probs) of type 7: x sorted, interpolated between the order
# statistics around 1 + (n - 1) p as R computes it.
function r_quantiles(x::Vector{Float64}, probs::Vector{Float64})
    s = sort(x)
    n = length(s)
    return map(probs) do p
        index = 1 + (n - 1) * p
        lo, hi = floor(Int, index), ceil(Int, index)
        q = s[lo]
        if index > lo && s[hi] != q
            h = index - lo
            q = (1 - h) * q + h * s[hi]
        end
        q
    end
end

# R's median: the middle order statistic, or R's mean of the middle two.
function r_median(x::AbstractVector{Float64})
    s = sort(x)
    half = (length(s) + 1) ÷ 2
    return isodd(length(s)) ? s[half] : r_mean(s[half:(half + 1)])
end

# R's .bincode for right-closed intervals (breaks[k], breaks[k + 1]], the
# first closed too with `include_lowest`: the number of the interval of each
# value (all values lie in one here).
function r_bincode(x::Vector{Float64}, breaks::Vector{Float64}; include_lowest::Bool)
    return map(x) do v
        k = searchsortedfirst(breaks, v) - 1
        k == 0 && include_lowest && v == breaks[1] && return 1
        1 <= k < length(breaks) || throw(ArgumentError("$v is outside the breaks"))
        k
    end
end

"""
    node_index(idx; n = maximum(idx), group = ones, ngroup = maximum(group), replicate = ones,
               nrep = maximum(replicate))

R-INLA's `inla.idx`: the index of node `idx` (of `n`) in group `group` (of
`ngroup`) and replicate `replicate` (of `nrep`) in the nodes of a grouped and
replicated model, `idx + (group - 1) n + (replicate - 1) n ngroup`, as the
nodes of an `f()` term with `group` and `replicate` are numbered.
"""
function node_index(idx::AbstractVector{<:Integer}; n::Integer = maximum(idx), group = ones(Int, length(idx)),
                    ngroup::Integer = maximum(group), replicate = ones(Int, length(idx)),
                    nrep::Integer = maximum(replicate))
    (n >= 1 && ngroup >= 1 && nrep >= 1) || throw(ArgumentError("n, ngroup and nrep must be positive"))
    all(i -> 1 <= i <= n, idx) || throw(ArgumentError("the indices must be in 1:$n"))
    all(g -> 1 <= g <= ngroup, group) || throw(ArgumentError("the groups must be in 1:$ngroup"))
    all(r -> 1 <= r <= nrep, replicate) || throw(ArgumentError("the replicates must be in 1:$nrep"))
    return idx .+ (group .- 1) .* n .+ (replicate .- 1) .* (n * ngroup)
end
