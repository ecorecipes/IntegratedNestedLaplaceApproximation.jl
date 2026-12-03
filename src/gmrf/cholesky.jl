"""
    SparseCholesky(Q::SparseMatrixCSC)

Cholesky factorisation `Q = PᵀLLᵀP` of a sparse symmetric positive-definite
matrix, computed by CHOLMOD. Only the upper triangle of `Q` is read.

The fill-reducing permutation `P` and the symbolic analysis are computed once.
[`refactorize!`](@ref) then recomputes the numeric factor for new values on the
same sparsity pattern, which is the common case when `Q` depends on
hyperparameters.
"""
struct SparseCholesky
    factor::SparseArrays.CHOLMOD.Factor{Float64, Int}
end

SparseCholesky(Q::SparseMatrixCSC{Float64, Int}) = SparseCholesky(cholesky(Symmetric(Q)))

"""
    refactorize!(chol::SparseCholesky, Q; check = true)

Recompute the numeric factor of `chol` for the matrix `Q`, which must have the
sparsity pattern the factor was analysed with. With `check = false` a matrix
that is not positive definite is reported by `issuccess(chol)` instead of an
exception.
"""
function refactorize!(chol::SparseCholesky, Q::SparseMatrixCSC{Float64, Int}; check::Bool = true)
    cholesky!(chol.factor, Symmetric(Q); check = check)
    return chol
end

LinearAlgebra.issuccess(chol::SparseCholesky) = issuccess(chol.factor)
LinearAlgebra.logdet(chol::SparseCholesky) = logdet(chol.factor)
Base.size(chol::SparseCholesky, args...) = size(chol.factor, args...)
Base.:\(chol::SparseCholesky, b::AbstractVecOrMat) = chol.factor \ b

"""
    cached_factor(Q; check = true)

The CHOLMOD factor of `Q` from a cache of symbolic analyses keyed by
sparsity pattern. The cached factor is refactorised in place, so the
fill-reducing ordering and symbolic factorisation, which depend only on the
pattern, are computed once per pattern. The numbers are those of a fresh
factorisation.

The result is overwritten by the next call with the same pattern. Use it
only transiently; [`SparseCholesky`](@ref) gives a factor to keep. Caches
are task-local, so concurrent tasks do not share factors.
"""
function cached_factor(Q::SparseMatrixCSC{Float64, Int}; check::Bool = true)
    F = cached_analysis(Q)
    F === nothing || return cholesky!(F, Symmetric(Q); check = check)
    F = cholesky(Symmetric(Q); check = check)
    cache_analysis!(Q, F)
    return F
end

"""
    SparseCholesky(Q, cached::Bool)

With `cached = true`, a factor to keep that starts from a copy of the cached
symbolic analysis of `Q`'s pattern ([`cached_factor`](@ref)) instead of a
new analysis.
"""
function SparseCholesky(Q::SparseMatrixCSC{Float64, Int}, cached::Bool)
    cached || return SparseCholesky(Q)
    F = cached_analysis(Q)
    F === nothing || return SparseCholesky(cholesky!(copy(F), Symmetric(Q)))
    F = cholesky(Symmetric(Q))
    cache_analysis!(Q, copy(F))
    return SparseCholesky(F)
end

# The task's cached factors by pattern: (colptr, rowval, factor) entries by hash.
factor_cache() =
    get!(() -> Dict{UInt, Vector{Any}}(), task_local_storage(), :inla_cholmod_factors)::Dict{UInt, Vector{Any}}

pattern_hash(Q::SparseMatrixCSC) = hash(Q.rowval, hash(Q.colptr, hash(size(Q))))

function cached_analysis(Q::SparseMatrixCSC{Float64, Int})
    for (colptr, rowval, F) in get(factor_cache(), pattern_hash(Q), ())
        colptr == Q.colptr && rowval == Q.rowval && return F
    end
    return nothing
end

function cache_analysis!(Q::SparseMatrixCSC{Float64, Int}, F)
    cache = factor_cache()
    length(cache) > 64 && empty!(cache)
    push!(get!(() -> Any[], cache, pattern_hash(Q)), (copy(Q.colptr), copy(Q.rowval), F))
    return F
end

"""
    covariance_transform(chol, z)

Return `PᵀL⁻ᵀz`. If `z` has identity covariance the result has covariance
`Q⁻¹`, which is how Gaussian Markov random fields are sampled.
"""
covariance_transform(chol::SparseCholesky, z::AbstractVecOrMat) = chol.factor.UP \ z

"""
    selected_inverse(chol)

Entries of `Q⁻¹` on the sparsity pattern of `L + Lᵀ` (which contains the
pattern of `Q`), as a `SparseMatrixCSC` storing both triangles in the original
ordering. Computed with the Takahashi recursions of SelectedInversion.jl.
"""
function selected_inverse(chol::SparseCholesky)
    Z = selinv(chol.factor; depermute = true).Z
    # Supernodal factors, which CHOLMOD chooses for larger fields (e.g. SPDE
    # meshes of a few hundred nodes), give a SupernodalMatrix.
    return Z isa SparseMatrixCSC ? Z : sparse(Z)
end
