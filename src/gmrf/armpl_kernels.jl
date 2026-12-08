# The dense kernels of R-INLA's arm64 build (ArmPL 26.07) that TAUCS calls
# for each supernode: the Cholesky factor of the diagonal block (dpotrf), the
# triangular solve for the rows below it (dtrsm) and the update matrix
# (dsyrk), in ArmPL's order of floating-point operations.

# The kernels below follow ArmPL's choices of algorithm by size, inferred by
# comparing their results with ArmPL's on random inputs (scratch harnesses
# calling ArmPL in a process of its own): exact for Cholesky factors up to
# n = 300, triangular solves with up to 256 columns (except one row against
# more than 148 columns, and a few entries of solves with fewer than eight
# rows after a block of 64 or 128 columns), updates up to 200 × 64, and up to
# 32 constraints. Larger problems use the same algorithms, where ArmPL may
# choose others.
#
# TAUCS's kernels (dpotrf, dtrsm, dsyrk) run their loops down the columns,
# which Julia stores contiguously: a column's entries advance together, each
# through its own operations in the order described, with dot products
# accumulated in a vector of partial sums.

# LAPACK's unblocked dpotf2 as ArmPL runs it: the diagonal is a_jj minus a dot
# product (fused from zero), the column below it a_ij minus fused products in
# order, times 1/l_jj.
function armpl_dpotf2_lower!(A::AbstractMatrix{Float64})
    n = LinearAlgebra.checksquare(A)
    @inbounds for j in 1:n
        t = 0.0
        for k in 1:(j - 1)
            t = fma(A[j, k], A[j, k], t)
        end
        s = A[j, j] - t
        s > 0 || return false
        d = sqrt(s)
        A[j, j] = d
        r = 1 / d
        for k in 1:(j - 1)
            a = A[j, k]
            for i in (j + 1):n
                A[i, j] = fma(-A[i, k], a, A[i, j])
            end
        end
        for i in (j + 1):n
            A[i, j] *= r
        end
    end
    return true
end

# A[R, J] -= A[R, P] A[J, P]ᵀ for the rows R ⊇ J of the columns J: each entry a
# dot product fused from zero, then subtracted (one fused product for a
# single column), as ArmPL's dsyrk and dgemm compute these updates.
function armpl_update_minus!(A::AbstractMatrix{Float64}, rows::UnitRange{Int}, J::UnitRange{Int},
                             P::UnitRange{Int})
    checkbounds(A, rows, J)
    checkbounds(A, rows, P)
    if length(P) == 1
        p = first(P)
        @inbounds for j in J
            a = A[j, p]
            for i in max(j, first(rows)):last(rows)
                A[i, j] = fma(-A[i, p], a, A[i, j])
            end
        end
        return A
    end
    t = Vector{Float64}(undef, last(rows))
    @inbounds for j in J
        R = max(j, first(rows)):last(rows)
        for i in R
            t[i] = 0.0
        end
        for l in P
            a = A[j, l]
            for i in R
                t[i] = fma(A[i, l], a, t[i])
            end
        end
        for i in R
            A[i, j] -= t[i]
        end
    end
    return A
end

"""
    armpl_dpotrf_lower!(A) -> Bool

ArmPL's `dpotrf('L')`: the lower Cholesky factor of `A` in place, `false` if
`A` is not positive definite. Up to 15 columns it is LAPACK's unblocked
dpotf2. Beyond, LAPACK's left-looking blocked algorithm with `k = max(2,
⌈n/nb⌉)` blocks of `⌈n/k⌉` columns (the last smaller), `nb` 16 up to
n = 232 and 32 beyond: each block's columns are updated by the previous ones
(dot products subtracted), its diagonal block factorised by the same
algorithm, and the rows below solved by `armpl_dtrsm_right_lower_trans!`.
"""
function armpl_dpotrf_lower!(A::AbstractMatrix{Float64})
    n = size(A, 1)
    n <= 15 && return armpl_dpotf2_lower!(A)
    nblocks = max(2, cld(n, n <= 232 ? 16 : 32))
    b = cld(n, nblocks)
    for j0 in 1:b:n
        J = j0:min(j0 + b - 1, n)
        R = (last(J) + 1):n
        j0 > 1 && armpl_update_minus!(A, j0:n, J, 1:(j0 - 1))
        armpl_dpotrf_lower!(view(A, J, J)) || return false
        isempty(R) || armpl_dtrsm_right_lower_trans!(view(A, R, J), view(A, J, J))
    end
    return true
end

"""
    armpl_dtrsm_right_lower_trans!(B, L)

ArmPL's `dtrsm('R', 'L', 'C', 'N', alpha = 1)`: `B := B L⁻ᵀ` for the lower
triangular `L`. A single row, or up to four columns, by forward substitution
(fused products in order, times the reciprocal of the diagonal). Otherwise in
blocks of four columns, each solved so and the later columns less their dot
products with it, unless the problem is large (`m n² > 28³` with more than
32 columns): then recursively, the first `n₁` columns (the largest power of
two below `n`, then blocks of four from 32 columns down), the others less
their dot products with them (a last single column, block by block of four),
then those.
"""
function armpl_dtrsm_right_lower_trans!(B::AbstractMatrix{Float64}, L::AbstractMatrix{Float64})
    m, n = size(B)
    size(L) == (n, n) || throw(DimensionMismatch("L must be $n × $n for B's $n columns"))
    t = Vector{Float64}(undef, m)                   # the updates' partial sums
    n > 32 && m * n^2 > 28^3 && return armpl_dtrsm_recursive!(B, L, t)
    return armpl_dtrsm_blocks!(B, L, 1:n, t)
end

# Columns `J` of B L⁻ᵀ in blocks of four, given the earlier columns.
function armpl_dtrsm_blocks!(B::AbstractMatrix{Float64}, L::AbstractMatrix{Float64}, J::UnitRange{Int},
                             t::Vector{Float64})
    m = size(B, 1)
    step = m == 1 ? length(J) : 4
    for j0 in first(J):step:last(J)
        K = j0:min(j0 + step - 1, last(J))
        @inbounds for j in K
            r = 1 / L[j, j]
            for k in j0:(j - 1)
                a = L[j, k]
                for i in 1:m
                    B[i, j] = fma(-B[i, k], a, B[i, j])
                end
            end
            for i in 1:m
                B[i, j] *= r
            end
        end
        armpl_trsm_update!(B, L, (last(K) + 1):last(J), K, t)
    end
    return B
end

function armpl_dtrsm_recursive!(B::AbstractMatrix{Float64}, L::AbstractMatrix{Float64}, t::Vector{Float64})
    n = size(B, 2)
    n <= 32 && return armpl_dtrsm_blocks!(B, L, 1:n, t)
    n1 = prevpow(2, n - 1)
    J1, J2 = 1:n1, (n1 + 1):n
    armpl_dtrsm_recursive!(view(B, :, J1), view(L, J1, J1), t)
    if length(J2) == 1
        for k0 in 1:4:n1
            armpl_trsm_update!(B, L, J2, k0:min(k0 + 3, n1), t)
        end
    else
        armpl_trsm_update!(B, L, J2, J1, t)
    end
    armpl_dtrsm_recursive!(view(B, :, J2), view(L, J2, J2), t)
    return B
end

# B[:, l] -= B[:, K] L[l, K]ᵀ for the columns l, each a dot product fused from
# zero, with `t` (of B's rows) for the partial sums.
function armpl_trsm_update!(B::AbstractMatrix{Float64}, L::AbstractMatrix{Float64}, ls::UnitRange{Int},
                            K::UnitRange{Int}, t::Vector{Float64})
    m = size(B, 1)
    isempty(ls) && return B
    checkbounds(B, 1:m, ls)
    checkbounds(B, 1:m, K)
    checkbounds(L, ls, K)
    checkbounds(t, 1:m)
    @inbounds for l in ls
        for i in 1:m
            t[i] = 0.0
        end
        for k in K
            a = L[l, k]
            for i in 1:m
                t[i] = fma(B[i, k], a, t[i])
            end
        end
        for i in 1:m
            B[i, l] -= t[i]
        end
    end
    return B
end

# dsyrk('L', 'N', alpha = -1, beta = 1): C := C - A Aᵀ, lower triangle. A
# rank-one update is fused; otherwise each dot product is summed (fused,
# from zero) and then subtracted.
function armpl_dsyrk_lower_minus!(C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64})
    m, k = size(A)
    size(C) == (m, m) || throw(DimensionMismatch("C must be $m × $m for A's $m rows"))
    if k == 1
        @inbounds for j in 1:m
            a = A[j, 1]
            for i in j:m
                C[i, j] = fma(-A[i, 1], a, C[i, j])
            end
        end
        return C
    end
    t = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        for i in j:m
            t[i] = 0.0
        end
        for l in 1:k
            a = A[j, l]
            for i in j:m
                t[i] = fma(A[i, l], a, t[i])
            end
        end
        for i in j:m
            C[i, j] -= t[i]
        end
    end
    return C
end

"""
    armpl_dpotrs_lower!(B, L)

ArmPL's `dpotrs('L')`: `B := (L Lᵀ)⁻¹ B`, by its two triangular solves
(dtrsm, left side), column by column. One column is solved by forward and
back substitution, with fused products in order (in reverse order going
back). Otherwise the rows go in blocks of four, from the top going forward
and from the bottom going back, and the columns in panels of four: in a
full block a panel column multiplies by the reciprocal of the diagonal and
goes back in reverse order, while partial blocks and the other columns
divide and go in order. A block then updates the rows after it (before it,
going back) by dot products over its rows, fused from zero, except where
ArmPL's kernels change with the size: going forward, a single row after the
block with 17 to 30 columns takes the block's products into it in order;
going back, `m` rows of `r` columns subtract sums of rounded products if
`m r < 32`, or for a single row if `r` is 7 to 16 or from 31. Exact for up
to 32 equations and any number of columns; with more, ArmPL blocks further.
"""
function armpl_dpotrs_lower!(B::AbstractMatrix{Float64}, L::AbstractMatrix{Float64})
    n, r = size(B)
    if r == 1
        x = view(B, :, 1)
        for i in 1:n
            t = x[i]
            for k in 1:(i - 1)
                t = fma(-L[i, k], x[k], t)
            end
            x[i] = t / L[i, i]
        end
        for i in n:-1:1
            t = x[i]
            for k in n:-1:(i + 1)
                t = fma(-L[k, i], x[k], t)
            end
            x[i] = t / L[i, i]
        end
        return B
    end
    panels = 4 * (r ÷ 4)
    forward_blocks = [i:min(i + 3, n) for i in 1:4:n]
    backward_blocks = [max(i - 3, 1):i for i in n:-4:1]
    forward_direct = 17 <= r <= 30
    backward_rounded(m) = m == 1 ? (7 <= r <= 16 || r >= 31) : m * r < 32
    for c in 1:r
        x = view(B, :, c)
        panel = c <= panels
        for J in forward_blocks
            scaled = panel && length(J) == 4
            for i in J
                t = x[i]
                for k in first(J):(i - 1)
                    t = fma(-L[i, k], x[k], t)
                end
                x[i] = scaled ? t * (1.0 / L[i, i]) : t / L[i, i]
            end
            direct = forward_direct && last(J) == n - 1
            for i in (last(J) + 1):n
                if direct
                    t = x[i]
                    for k in J
                        t = fma(-L[i, k], x[k], t)
                    end
                    x[i] = t
                else
                    s = 0.0
                    for k in J
                        s = fma(L[i, k], x[k], s)
                    end
                    x[i] -= s
                end
            end
        end
        for J in backward_blocks
            scaled = panel && length(J) == 4
            for i in reverse(J)
                t = x[i]
                for k in (scaled ? (last(J):-1:(i + 1)) : ((i + 1):last(J)))
                    t = fma(-L[k, i], x[k], t)
                end
                x[i] = scaled ? t * (1.0 / L[i, i]) : t / L[i, i]
            end
            rounded = backward_rounded(first(J) - 1)
            for i in 1:(first(J) - 1)
                s = 0.0
                for k in J
                    s = rounded ? s + L[k, i] * x[k] : fma(L[k, i], x[k], s)
                end
                x[i] -= s
            end
        end
    end
    return B
end

"""
    armpl_dpbtrf_lower(A, kd)

ArmPL's `dpbtrf('L')` of the band of width `kd` of `A` (LAPACK's unblocked
dpbtf2 at these sizes): each column scaled by the reciprocal of its
diagonal's square root (dscal), and the rank-one update of the band after
it fused (dsyr). Returns the dense lower factor.
"""
function armpl_dpbtrf_lower(A::AbstractMatrix{Float64}, kd::Integer)
    n = size(A, 1)
    L = zeros(n, n)
    for j in 1:n, i in j:min(n, j + kd)
        L[i, j] = A[i, j]
    end
    for j in 1:n
        ajj = sqrt(L[j, j])
        L[j, j] = ajj
        kn = min(kd, n - j)
        r = 1.0 / ajj
        for i in 1:kn
            L[j + i, j] *= r
        end
        for c in 1:kn, i in c:kn
            L[j + i, j + c] = fma(L[j + i, j], -L[j + c, j], L[j + i, j + c])
        end
    end
    return L
end

"""
    armpl_dpbsolve!(L, kd, x)

`x := (L Lᵀ)⁻¹ x` by ArmPL's dtbsv('L', 'N') and dtbsv('L', 'T') with the
band factor `L` of width `kd`: going forward, each solved entry's products
fused into the entries after it; going back, a dot product over the band
fused from zero, subtracted, then divided.
"""
function armpl_dpbsolve!(L::AbstractMatrix{Float64}, kd::Integer, x::AbstractVector{Float64})
    n = length(x)
    for j in 1:n
        if x[j] != 0
            x[j] /= L[j, j]
            t = x[j]
            for i in (j + 1):min(n, j + kd)
                x[i] = fma(-t, L[i, j], x[i])
            end
        end
    end
    for j in n:-1:1
        s = 0.0
        for i in (j + 1):min(n, j + kd)
            s = fma(L[i, j], x[i], s)
        end
        x[j] = (x[j] - s) / L[j, j]
    end
    return x
end

# Whether ArmPL's dgemv('N') (and dgemm with one column) of an m × n matrix,
# n ≥ 2, fuses each column's products into y in order rather than
# subtracting each row's dot product: by size, m n in 50:81 or from 226.
armpl_gemv_fused(m::Integer, n::Integer) = (50 <= m * n <= 81) || m * n >= 226

# How ArmPL's dgemv('T', alpha = 1, beta = 0) of an m × n matrix takes each
# entry aᵀx (checked against ArmPL 26.07 for m ≤ 24, 2 ≤ n ≤ 80): `:lanes`
# at `armpl_gemv_fused`'s sizes; `:plain` for at most ARMPL_GEMV_T_PLAIN[m]
# columns (any number for m ≤ 3); otherwise `:blocks`.
const ARMPL_GEMV_T_PLAIN = (typemax(Int), typemax(Int), typemax(Int), 9, 7, 6, 4, 4, 4, 2, 2, 2, 2, 2)

function armpl_gemv_t_kind(m::Integer, n::Integer)
    armpl_gemv_fused(m, n) && return :lanes
    m >= 4 && n == 1 && error("ArmPL's dgemv('T') of one column is not reproduced yet")
    return n <= (m <= length(ARMPL_GEMV_T_PLAIN) ? ARMPL_GEMV_T_PLAIN[m] : 1) ? :plain : :blocks
end

# One entry aᵀx of ArmPL's dgemv('T', alpha = 1, beta = 0), `a` a column, by
# `kind` (armpl_gemv_t_kind): `:plain`, the products in order fused into the
# first (rounded) one; `:lanes`, the odd and the even rows in two such lanes,
# added; `:blocks`, the rows in blocks of four, each product rounded and
# added in order from zero, then the last m mod 4 rows fused.
function armpl_dgemv_t_entry(a::AbstractVector{Float64}, x::AbstractVector{Float64}, kind::Symbol)
    m = length(x)
    if kind === :lanes && m >= 2
        lane1, lane2 = a[1] * x[1], a[2] * x[2]
        for k in 3:m
            isodd(k) ? (lane1 = fma(a[k], x[k], lane1)) : (lane2 = fma(a[k], x[k], lane2))
        end
        return lane1 + lane2
    elseif kind === :blocks
        q = m - m % 4
        t = 0.0
        for k in 1:q
            t += a[k] * x[k]
        end
        for k in (q + 1):m
            t = fma(a[k], x[k], t)
        end
        return t
    end
    t = a[1] * x[1]
    for k in 2:m
        t = fma(a[k], x[k], t)
    end
    return t
end

# y := y - A t with ArmPL's dgemv('N', alpha = -1, beta = 1): one column fused
# from three rows on; several by armpl_gemv_fused.
function armpl_dgemv_minus!(y::AbstractVector{Float64}, A::AbstractMatrix{Float64}, t::AbstractVector{Float64})
    m, n = size(A)
    if n == 1
        for i in 1:m
            y[i] = m <= 2 ? y[i] - A[i, 1] * t[1] : fma(-t[1], A[i, 1], y[i])
        end
    elseif armpl_gemv_fused(m, n)
        for i in 1:m, j in 1:n
            y[i] = fma(-A[i, j], t[j], y[i])
        end
    else
        for i in 1:m
            s = 0.0
            for j in 1:n
                s = fma(A[i, j], t[j], s)
            end
            y[i] -= s
        end
    end
    return y
end

# dgemm('N', 'N', alpha = -1, beta = 1): C := C - A T for the few columns of
# A (the constraints). One column of C is dgemv's; otherwise each entry's
# products are summed (fused, from zero) and subtracted, except that one
# constraint is fused into large products (m p ≥ 2¹⁶).
function armpl_dgemm_minus!(C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64}, T::AbstractMatrix{Float64})
    m, n = size(C)
    k = size(A, 2)
    n == 1 && return (armpl_dgemv_minus!(view(C, :, 1), A, view(T, :, 1)); C)
    if k == 1 && m * n >= 2^16
        for j in 1:n, i in 1:m
            C[i, j] = fma(-A[i, 1], T[1, j], C[i, j])
        end
        return C
    end
    for j in 1:n, i in 1:m
        t = 0.0
        for l in 1:k
            t = fma(A[i, l], T[l, j], t)
        end
        C[i, j] -= t
    end
    return C
end

"""
    armpl_ddot(x, y; contiguous = true)

ArmPL's `ddot` (its `ddot_kernel`). With unit strides: fused partial sums in
the lanes of eight two-lane registers, filled in blocks of 32, 16, 8 and 4
terms (16, 8, 4 and 4 partial sums), the last terms added to the first,
then the registers added pairwise and the two lanes. Otherwise four scalar
partial sums over blocks of four, added in order, then the last terms.
"""
function armpl_ddot(x::AbstractVector{Float64}, y::AbstractVector{Float64}; contiguous::Bool = true)
    n = length(x)
    if !contiguous
        d1 = d2 = d3 = d4 = 0.0
        i = 1
        while n - i >= 3
            d1 = fma(x[i], y[i], d1)
            d2 = fma(x[i + 1], y[i + 1], d2)
            d3 = fma(x[i + 2], y[i + 2], d3)
            d4 = fma(x[i + 3], y[i + 3], d4)
            i += 4
        end
        s = n >= 4 ? ((d1 + d2) + d3) + d4 : 0.0
        for k in i:n
            s = fma(x[k], y[k], s)
        end
        return s
    end
    v = zeros(16)                     # lanes 2k + 1 and 2k + 2 of register v_k
    i = 1
    for (block, lanes) in ((32, 16), (16, 8), (8, 4), (4, 4))
        while n - i + 1 >= block
            for e in 0:(block - 1)
                l = e % lanes + 1
                v[l] = fma(x[i + e], y[i + e], v[l])
            end
            i += block
        end
    end
    for k in i:n
        v[1] = fma(x[k], y[k], v[1])
    end
    a = (v[1] + v[3]) + (v[5] + v[7]), (v[2] + v[4]) + (v[6] + v[8])
    b = (v[9] + v[11]) + (v[13] + v[15]), (v[10] + v[12]) + (v[14] + v[16])
    return (a[1] + b[1]) + (a[2] + b[2])
end

# ArmPL's sparse dot product (armpl_spdot_exec_d, spsv_dot_fp64_helper) of
# val with the gathered x: four fused partial sums over blocks of four, the
# last terms summed separately and added to (s₀ + s₂) + (s₁ + s₃).
function armpl_spdot(val::AbstractVector{Float64}, x::AbstractVector{Float64})
    n = length(val)
    a0 = a1 = a2 = a3 = 0.0
    nv = n & ~3
    for k in 1:4:nv
        a0 = fma(x[k], val[k], a0)
        a1 = fma(x[k + 1], val[k + 1], a1)
        a2 = fma(x[k + 2], val[k + 2], a2)
        a3 = fma(x[k + 3], val[k + 3], a3)
    end
    t = 0.0
    for k in (nv + 1):n
        t = fma(x[k], val[k], t)
    end
    return t + ((a0 + a2) + (a1 + a3))
end

# ArmPL's dnrm2 with unit stride (its l2_norm_neon_kernel) for entries in
# Blue's middle range: the squares of the first n mod 4 entries summed in
# order, then the rest in two fused partial sums (alternate entries), added
# to the first sum before the square root.
function armpl_dnrm2(x::AbstractVector{Float64})
    n = length(x)
    n == 0 && return 0.0
    n == 1 && return abs(x[1])
    all(v -> iszero(v) || 0x1p-511 <= abs(v) <= 0x1p487, x) ||
        error("ArmPL's dnrm2 of entries outside [2⁻⁵¹¹, 2⁴⁸⁷] is not reproduced yet")
    r = n % 4
    head = 0.0
    for k in 1:r
        head = fma(x[k], x[k], head)
    end
    l0 = l1 = 0.0
    for k in (r + 1):2:n
        l0 = fma(x[k], x[k], l0)
        l1 = fma(x[k + 1], x[k + 1], l1)
    end
    return sqrt(head + (l0 + l1))
end

# GMRFLib_dssqr: the squared norm, as ArmPL's dnrm2 squared.
gmrflib_dssqr(x::AbstractVector{Float64}) = (t = armpl_dnrm2(x); t * t)
