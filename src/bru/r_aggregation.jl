# Aggregation under INLACompat. inlabru aggregates in R (its bm_aggregate,
# bm_logsumexp, bm_logitaverage and bm_logitsum on fmesher's fm_block
# functions, R 4.6, fmesher 0.8.0.9005): with INLACompatGPL an INLACompat
# fit does too (the companion's Inlabru kernels, through these hooks and the
# extension INLAGPLExt); without it, it takes the package's aggregation
# (aggregate, aggregation_jacobian). Sparse products are R's Matrix's
# (CHOLMOD's order, r_spmatmul) under INLACompat either way. ExactNumerics
# never calls these. Docs: docs/src/guide/bru.md.

"""
    inlabru_aggregate(a::Aggregation, η)

[`aggregate`](@ref) for [`INLACompat`](@ref): with INLACompatGPL as inlabru
computes it in R (`ibm_eval` of its aggregation mappers: fmesher's block
functions in R's arithmetic, from the weights as given, `raw_weights`; for a
compressed Poisson process, `cp_points > 0`, inlabru's `bru_compress_cp`
predictor, each block's average of `ηᵢ wᵢ` over its points, then the
integration points' predictors); without it, [`aggregate`](@ref).
"""
inlabru_aggregate(a::Aggregation, η::AbstractVector) = inlabru_aggregate(gpl_backend(), a, η)
inlabru_aggregate(::MITBackend, a::Aggregation, η::AbstractVector) = aggregate(a, η)

"""
    inlabru_aggregation_jacobian(a::Aggregation, η)

[`aggregation_jacobian`](@ref) for [`INLACompat`](@ref): with
INLACompatGPL as inlabru computes it in R (`ibm_jacobian` of its
aggregation mappers), without it [`aggregation_jacobian`](@ref).
"""
inlabru_aggregation_jacobian(a::Aggregation, η::AbstractVector{<:Real}) =
    inlabru_aggregation_jacobian(gpl_backend(), a, η)
inlabru_aggregation_jacobian(::MITBackend, a::Aggregation, η::AbstractVector{<:Real}) = aggregation_jacobian(a, η)

"""
    r_spmatmul(A, B)

R's sparse product `A %*% B` (Matrix's, by CHOLMOD's `cholmod_ssmult`): each
entry of a column of the product accumulated over that column of `B` in row
order with fused multiply-adds, from zero. SparseArrays' product rounds each
term instead.
"""
function r_spmatmul(A::SparseMatrixCSC{Float64}, B::SparseMatrixCSC{Float64})
    m, n = size(A, 1), size(B, 2)
    Ar, Av, Br, Bv = rowvals(A), nonzeros(A), rowvals(B), nonzeros(B)
    w = zeros(m)
    flag = zeros(Int, m)
    I, J, V = Int[], Int[], Float64[]
    rows = Int[]
    for j in 1:n
        empty!(rows)
        for p in nzrange(B, j)
            k, bkj = Br[p], Bv[p]
            for q in nzrange(A, k)
                i = Ar[q]
                flag[i] == j || (flag[i] = j; push!(rows, i))
                w[i] = fma(Av[q], bkj, w[i])
            end
        end
        for i in rows
            push!(I, i)
            push!(J, j)
            push!(V, w[i])
            w[i] = 0.0
        end
    end
    return sparse(I, J, V, m, n)
end
