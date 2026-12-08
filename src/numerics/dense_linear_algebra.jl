# Small dense linear algebra for R-INLA's θ stage (the optimiser's
# directions, the Hessian and the design) and its VB correction. Under
# INLACompat the algorithms R-INLA takes from GSL 2.8 (the Golub–Reinsch SVD,
# the symmetric QR eigensolver, Cholesky and LU), in its reference build's
# arithmetic, come from INLACompatGPL through the hooks below
# (INLACompatGPL.jl/src/ports/dense_linear_algebra.jl); ExactNumerics, and
# INLACompat without the companion, take LAPACK's through LinearAlgebra. The
# package keeps GSL's BLAS loops it needs elsewhere as natural loops with each
# product fused into the sum it feeds (the left one first) and the reference
# BLAS's scaled 2-norm. Docs: docs/src/guide/numerics.md.

# The 2-norm by the scaled sum of squares (the reference BLAS's dnrm2).
function scaled_norm2(x::AbstractVector{Float64})
    length(x) == 1 && return abs(x[1])
    scale, ssq = 0.0, 1.0
    for v in x
        v == 0 && continue
        a = abs(v)
        if scale < a
            t = scale / a
            ssq = fma(ssq * t, t, 1.0)
            scale = a
        else
            t = a / scale
            ssq = fma(t, t, ssq)
        end
    end
    return sqrt(ssq) * scale
end

# A Bᵀ and A B with each entry's products summed in order, fused.
function fused_gemm_nt(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    C = zeros(size(A, 1), size(B, 1))
    for i in axes(C, 1), j in axes(C, 2)
        t = 0.0
        for k in axes(A, 2)
            t = fma(A[i, k], B[j, k], t)
        end
        C[i, j] = fma(1.0, t, 0.0)
    end
    return C
end

function fused_gemm_nn(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    C = zeros(size(A, 1), size(B, 2))
    for k in axes(A, 2), i in axes(A, 1)
        t = A[i, k]
        t == 0 && continue
        for j in axes(B, 2)
            C[i, j] = fma(t, B[k, j], C[i, j])
        end
    end
    return C
end

# α A x: each row's products summed in order, then scaled.
function fused_gemv(α::Float64, A::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    y = zeros(size(A, 1))
    α == 0 && return y
    for i in axes(A, 1)
        t = 0.0
        for j in axes(A, 2)
            t = fma(x[j], A[i, j], t)
        end
        y[i] = fma(α, t, 0.0)
    end
    return y
end

"""
    golub_reinsch_svd(A, numerics = ExactNumerics()) -> (U, S, V)

The singular value decomposition `A = U Diagonal(S) Vᵀ` of an `M × N`
matrix, `M ≥ N`, with the singular values in decreasing order. Under
[`INLACompat`](@ref), GSL's `gsl_linalg_SV_decomp` (the Golub–Reinsch
algorithm, Golub & Van Loan, Algorithm 8.6.2) as R-INLA's reference build
computes it, from INLACompatGPL; otherwise, and without it, LAPACK's
(`LinearAlgebra.svd`).
"""
golub_reinsch_svd(A::AbstractMatrix{<:Real}, ::Numerics = ExactNumerics()) = golub_reinsch_svd(MITBackend(), A)
golub_reinsch_svd(A::AbstractMatrix{<:Real}, numerics::INLACompat) = golub_reinsch_svd(gpl_backend(numerics), A)
function golub_reinsch_svd(::MITBackend, A::AbstractMatrix{<:Real})
    size(A, 1) >= size(A, 2) || throw(ArgumentError("golub_reinsch_svd needs M ≥ N"))
    F = with_serial_blas(() -> svd(Matrix{Float64}(A)))
    return Matrix{Float64}(F.U), Vector{Float64}(F.S), Matrix{Float64}(F.V)
end

"""
    symmetric_eigen(A, numerics = ExactNumerics()) -> (λ, V)

Eigenvalues `λ` and eigenvectors (columns of `V`) of the symmetric matrix
`A`. Under [`ExactNumerics`](@ref), LAPACK's ([`lapack_symmetric_eigen`](@ref)),
with a convention that fixes the θ design whatever eigensolver computes
them: eigenvalues in increasing order, and each eigenvector's
largest-magnitude component positive (the first such component, on ties).
Under [`INLACompat`](@ref), the symmetric QR algorithm as GSL's
`gsl_eigen_symmv` computes it, which R-INLA calls on the Hessian of
`log π̃(θ | y)` (Golub & Van Loan, §8.3), from INLACompatGPL: Householder
reduction to tridiagonal form, then implicit QR steps with the Wilkinson
shift, bit for bit as R-INLA's reference build computes them. The
eigenvalues then come out unsorted, and the eigenvectors carry the
algorithm's signs; both fix the order and orientation of R-INLA's θ design.
Without INLACompatGPL, INLACompat takes LAPACK's too.
"""
symmetric_eigen(A::AbstractMatrix{<:Real}, ::Numerics = ExactNumerics()) = lapack_symmetric_eigen(A)
symmetric_eigen(A::AbstractMatrix{<:Real}, numerics::INLACompat) = symmetric_eigen(gpl_backend(numerics), A)
symmetric_eigen(::MITBackend, A::AbstractMatrix{<:Real}) = lapack_symmetric_eigen(A)

"""
    gsl_cholesky!(A) -> Bool

The lower Cholesky factor of the symmetric positive definite `A` (from its
lower triangle), in place, for [`INLACompat`](@ref): GSL's
`gsl_linalg_cholesky_decomp1` as R-INLA's build computes it (recursive
blocking down to 24 columns, then the gaxpy Cholesky), from INLACompatGPL,
or else LAPACK's. False if `A` is not positive definite.
"""
gsl_cholesky!(A::AbstractMatrix{Float64}) = gsl_cholesky!(gpl_backend(), A)
function gsl_cholesky!(::MITBackend, A::AbstractMatrix{Float64})
    F = with_serial_blas(() -> cholesky(Symmetric(Matrix{Float64}(A), :L); check = false))
    issuccess(F) || return false
    L = F.L
    for j in axes(A, 2), i in j:size(A, 1)
        A[i, j] = L[i, j]
    end
    return true
end

"""
    gsl_cholesky_solve!(x, L)

`L Lᵀ x = b` in place (`x` holds `b`) for the factor `L` of
[`gsl_cholesky!`](@ref), by its two triangular solves, for
[`INLACompat`](@ref): GSL's (gslcblas's dtrsv), from INLACompatGPL, or else
LinearAlgebra's.
"""
gsl_cholesky_solve!(x::AbstractVector{Float64}, L::AbstractMatrix{Float64}) = gsl_cholesky_solve!(gpl_backend(), x, L)
function gsl_cholesky_solve!(::MITBackend, x::AbstractVector{Float64}, L::AbstractMatrix{Float64})
    T = LowerTriangular(L)
    ldiv!(T, x)
    ldiv!(T', x)
    return x
end

"""
    gsl_lu_decomp!(A) -> (LU, p)
    gsl_lu_solve(LU, p, b)
    gsl_lu_invert(LU, p)

The LU decomposition with partial pivoting of `A` in place (`P A = L U`,
`(P b)ᵢ = b[p[i]]`), the solution of `A x = b` and `A⁻¹` from it, for
[`INLACompat`](@ref): GSL's `gsl_linalg_LU_decomp`, `_solve` and `_invert` as
R-INLA's build computes them, from INLACompatGPL, or else LAPACK's.
"""
gsl_lu_decomp!(A::AbstractMatrix{Float64}) = gsl_lu_decomp!(gpl_backend(), A)
function gsl_lu_decomp!(::MITBackend, A::AbstractMatrix{Float64})
    F = with_serial_blas(() -> lu(Matrix{Float64}(A), RowMaximum(); check = false))
    A .= F.factors
    return A, F.p
end

gsl_lu_solve(LU::AbstractMatrix{Float64}, p::AbstractVector{Int}, b::AbstractVector{Float64}) =
    gsl_lu_solve(gpl_backend(), LU, p, b)
function gsl_lu_solve(::MITBackend, LU::AbstractMatrix{Float64}, p::AbstractVector{Int}, b::AbstractVector{Float64})
    x = Vector{Float64}(b[p])
    ldiv!(UnitLowerTriangular(LU), x)
    ldiv!(UpperTriangular(LU), x)
    return x
end

gsl_lu_invert(LU::AbstractMatrix{Float64}, p::AbstractVector{Int}) = gsl_lu_invert(gpl_backend(), LU, p)
function gsl_lu_invert(::MITBackend, LU::AbstractMatrix{Float64}, p::AbstractVector{Int})
    T = Matrix(inv(UpperTriangular(LU))) * Matrix(inv(UnitLowerTriangular(LU)))
    inverse = similar(T)
    inverse[:, p] .= T
    return inverse
end

"""
    gmrflib_spd_inverse(A, tol, ::INLACompat; cholesky_first = true, try_first = nothing)

`A⁻¹` for the symmetric `A` as `GMRFLib_gsl_spd_inv` computes it: column by
column from GSL's Cholesky factor, or, if `A` is not positive definite or
`cholesky_first` is false (its `try_first` argument), from its eigenvalues
(GSL's, unsorted), those at most `tol` times the largest taken as zero; then
symmetrised, `(Aᵢⱼ + Aⱼᵢ)/2`. With `try_first`, a `Ref{Bool}`, the state
that R-INLA carries across a sequence of inversions: it starts true, and
once a Cholesky factorisation fails it is false, so that the later
inversions go straight to the eigenvalues.
"""
function gmrflib_spd_inverse(A::AbstractMatrix{Float64}, tol::Real, numerics::INLACompat; cholesky_first::Bool = true,
                             try_first::Union{Nothing, Base.RefValue{Bool}} = nothing)
    N = size(A, 1)
    L = Matrix{Float64}(A)
    if (try_first === nothing ? cholesky_first : try_first[]) && gsl_cholesky!(L)
        X = zeros(N, N)
        for i in 1:N
            x = zeros(N)
            x[i] = 1.0
            X[:, i] = gsl_cholesky_solve!(x, L)
        end
        return force_symmetric!(X)
    end
    try_first === nothing || (try_first[] = false)
    λ, U = symmetric_eigen(A, numerics)
    smin = tol * abs(maximum(λ))
    D = Matrix(Diagonal([s <= smin ? 0.0 : 1.0 / s for s in λ]))
    return force_symmetric!(fused_gemm_nn(U, fused_gemm_nt(D, U)))
end
