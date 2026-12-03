# Reference LAPACK's dgesv as R's own LAPACK computes it (R's solve(A, b)):
# dgetrf2's recursive LU with partial pivoting, then dgetrs, with reference
# BLAS's idamax, dscal, dlaswp, dtrsm and dgemm, each `c - a*b` and `c + a*b`
# fused as gfortran compiles them. LAPACK and the reference BLAS are BSD
# (NOTICE); this follows their loops.

"""
    lapack_dgesv(A, b)

The solution of `A x = b` as reference LAPACK's `dgesv` computes it, which
R's `solve(A, b)` calls, or `nothing` for an exactly singular `A` (where R
stops).
"""
function lapack_dgesv(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})
    n = LinearAlgebra.checksquare(A)
    length(b) == n || throw(DimensionMismatch("b must have length $n"))
    LU = Matrix{Float64}(A)
    pivots = zeros(Int, n)
    lapack_dgetrf2!(LU, 1:n, 1:n, pivots) || return nothing
    x = Vector{Float64}(b)
    for i in 1:n                                    # dlaswp
        p = pivots[i]
        p == i || ((x[i], x[p]) = (x[p], x[i]))
    end
    for k in 1:n                                    # dtrsm: unit lower triangle
        iszero(x[k]) && continue
        for i in (k + 1):n
            x[i] = fma(-x[k], LU[i, k], x[i])
        end
    end
    for k in n:-1:1                                 # dtrsm: upper triangle
        iszero(x[k]) && continue
        x[k] /= LU[k, k]
        for i in 1:(k - 1)
            x[i] = fma(-x[k], LU[i, k], x[i])
        end
    end
    return x
end

# dgetrf2 on the block A[rows, cols], its pivots (absolute row numbers) in
# pivots[cols[1] .+ (0:min(m, n) - 1)]; false if a pivot is exactly zero.
function lapack_dgetrf2!(A::Matrix{Float64}, rows::UnitRange{Int}, cols::UnitRange{Int}, pivots::Vector{Int})
    m, n = length(rows), length(cols)
    r1, c1 = first(rows), first(cols)
    if m == 1
        pivots[c1] = r1
        return !iszero(A[r1, c1])
    elseif n == 1
        i = r1 - 1 + argmax(abs.(view(A, rows, c1)))           # idamax: the first largest
        pivots[c1] = i
        iszero(A[i, c1]) && return false
        i == r1 || ((A[r1, c1], A[i, c1]) = (A[i, c1], A[r1, c1]))
        if abs(A[r1, c1]) >= floatmin(Float64)
            s = 1.0 / A[r1, c1]                                    # dscal
            for k in (r1 + 1):last(rows)
                A[k, c1] = s * A[k, c1]
            end
        else
            for k in (r1 + 1):last(rows)
                A[k, c1] /= A[r1, c1]
            end
        end
        return true
    end
    n1 = min(m, n) ÷ 2
    left, right = c1:(c1 + n1 - 1), (c1 + n1):last(cols)
    ok = lapack_dgetrf2!(A, rows, left, pivots)
    lapack_dlaswp!(A, right, left, pivots)
    for j in right, k in 0:(n1 - 1)                             # dtrsm: unit lower triangle
        iszero(A[r1 + k, j]) && continue
        for i in (k + 1):(n1 - 1)
            A[r1 + i, j] = fma(-A[r1 + k, j], A[r1 + i, c1 + k], A[r1 + i, j])
        end
    end
    lower = (r1 + n1):last(rows)
    for j in right, l in 0:(n1 - 1)                             # dgemm: A₂₂ - A₂₁ A₁₂
        t = -A[r1 + l, j]
        for i in lower
            A[i, j] = fma(t, A[i, c1 + l], A[i, j])
        end
    end
    ok &= lapack_dgetrf2!(A, lower, right, pivots)
    lapack_dlaswp!(A, left, right[1:min(length(right), length(lower))], pivots)
    return ok
end

# dlaswp: the row interchanges of the pivots of `steps` on the columns `cols`.
function lapack_dlaswp!(A::Matrix{Float64}, cols, steps, pivots::Vector{Int})
    for i in steps
        p = pivots[i]
        p == i && continue
        for j in cols
            A[i, j], A[p, j] = A[p, j], A[i, j]
        end
    end
    return A
end
