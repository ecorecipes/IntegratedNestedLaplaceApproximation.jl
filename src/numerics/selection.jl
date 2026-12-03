# The indices of the k largest values of a vector, largest first, equal values
# in the order of their indices (a stable selection; NaN ranks above every
# number): GCPO's groups (criteria/gcpo.jl), where R-INLA calls GSL's
# `gsl_sort_largest_index`, whose specification this is, so that the result
# is the same (INLACompatGPL.jl/notes/INVENTORY.md).

"""
    top_indices(x, k) -> Vector{Int}

The indices of the `k` largest elements of `x` (`k ≤ length(x)`), in
decreasing order of value, equal values in increasing order of index; NaN
counts as larger than any number.
"""
function top_indices(x::AbstractVector{<:Real}, k::Integer)
    0 <= k <= length(x) || throw(ArgumentError("k must be between 0 and length(x)"))
    above(a, b) = isnan(a) ? !isnan(b) : a > b         # a ranks before b
    return sortperm(x; lt = above)[1:k]                 # sortperm is stable: ties by index
end
