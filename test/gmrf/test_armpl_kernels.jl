using IntegratedNestedLaplaceApproximation: armpl_dpotrf_lower!, armpl_dtrsm_right_lower_trans!, armpl_dsyrk_lower_minus!

# TAUCS's dense kernels for a supernode (ArmPL's dpotrf, dtrsm and dsyrk, in
# src/gmrf/armpl_kernels.jl) as they were written before their loops ran down
# the columns: each entry's operations in ArmPL's order, entry by entry. The
# kernels must agree with them bit for bit, at the sizes where ArmPL's
# algorithms change.
function rowwise_dpotf2!(A)
    n = size(A, 1)
    for j in 1:n
        t = 0.0
        for k in 1:(j - 1)
            t = fma(A[j, k], A[j, k], t)
        end
        s = A[j, j] - t
        s > 0 || return false
        d = sqrt(s)
        A[j, j] = d
        r = 1 / d
        for i in (j + 1):n
            u = A[i, j]
            for k in 1:(j - 1)
                u = fma(-A[i, k], A[j, k], u)
            end
            A[i, j] = u * r
        end
    end
    return true
end

function rowwise_update_minus!(A, rows, J, P)
    for j in J, i in rows
        i >= j || continue
        if length(P) == 1
            p = first(P)
            A[i, j] = fma(-A[i, p], A[j, p], A[i, j])
        else
            t = 0.0
            for l in P
                t = fma(A[i, l], A[j, l], t)
            end
            A[i, j] -= t
        end
    end
    return A
end

function rowwise_dpotrf!(A)
    n = size(A, 1)
    n <= 15 && return rowwise_dpotf2!(A)
    b = cld(n, max(2, cld(n, n <= 232 ? 16 : 32)))
    for j0 in 1:b:n
        J = j0:min(j0 + b - 1, n)
        R = (last(J) + 1):n
        j0 > 1 && rowwise_update_minus!(A, j0:n, J, 1:(j0 - 1))
        rowwise_dpotrf!(view(A, J, J)) || return false
        isempty(R) || rowwise_dtrsm!(view(A, R, J), view(A, J, J))
    end
    return true
end

function rowwise_dtrsm!(B, L)
    m, n = size(B)
    n > 32 && m * n^2 > 28^3 && return rowwise_dtrsm_recursive!(B, L)
    return rowwise_dtrsm_blocks!(B, L, 1:n)
end

function rowwise_dtrsm_blocks!(B, L, J)
    m = size(B, 1)
    step = m == 1 ? length(J) : 4
    for j0 in first(J):step:last(J)
        K = j0:min(j0 + step - 1, last(J))
        for j in K
            r = 1 / L[j, j]
            for i in 1:m
                t = B[i, j]
                for k in j0:(j - 1)
                    t = fma(-B[i, k], L[j, k], t)
                end
                B[i, j] = t * r
            end
        end
        rowwise_trsm_update!(B, L, (last(K) + 1):last(J), K)
    end
    return B
end

function rowwise_dtrsm_recursive!(B, L)
    n = size(B, 2)
    n <= 32 && return rowwise_dtrsm_blocks!(B, L, 1:n)
    n1 = prevpow(2, n - 1)
    J1, J2 = 1:n1, (n1 + 1):n
    rowwise_dtrsm_recursive!(view(B, :, J1), view(L, J1, J1))
    if length(J2) == 1
        for k0 in 1:4:n1
            rowwise_trsm_update!(B, L, J2, k0:min(k0 + 3, n1))
        end
    else
        rowwise_trsm_update!(B, L, J2, J1)
    end
    rowwise_dtrsm_recursive!(view(B, :, J2), view(L, J2, J2))
    return B
end

function rowwise_trsm_update!(B, L, ls, K)
    for l in ls, i in axes(B, 1)
        t = 0.0
        for k in K
            t = fma(B[i, k], L[l, k], t)
        end
        B[i, l] -= t
    end
    return B
end

function rowwise_dsyrk!(C, A)
    m, k = size(A)
    if k == 1
        for j in 1:m, i in j:m
            C[i, j] = fma(-A[i, 1], A[j, 1], C[i, j])
        end
        return C
    end
    for j in 1:m, i in j:m
        t = 0.0
        for l in 1:k
            t = fma(A[i, l], A[j, l], t)
        end
        C[i, j] -= t
    end
    return C
end

@testset "TAUCS's dense kernels agree bit for bit with their entry-by-entry form" begin
    rng = Xoshiro(20261208)
    bits(A) = reinterpret(UInt64, vec(collect(A)))
    spd(n) = (M = randn(rng, n, n); M * M' + n * I)
    # dpotrf of a front's diagonal block: unblocked up to 15 columns, then in
    # blocks (of up to 16 columns to 232, and 32 beyond)
    @test all(1:300) do n
        F = zeros(n + 3, n + 3)
        F[1:n, 1:n] = spd(n)
        G = copy(F)
        rowwise_dpotrf!(view(F, 1:n, 1:n)) == armpl_dpotrf_lower!(view(G, 1:n, 1:n)) && bits(F) == bits(G)
    end
    # dtrsm of the rows below it (one row, blocks of four columns, and the
    # recursive solve beyond 32 columns), then dsyrk of the update matrix (a
    # rank-one update for one column)
    columns = vcat(1:80, [96, 127, 128, 129, 160, 200, 255, 256, 257])
    rows = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100, 237]
    @test all(Iterators.product(columns, rows)) do (k, m)
        F = zeros(k + m, k + m)
        F[1:k, 1:k] = spd(k)
        F[(k + 1):end, 1:k] = randn(rng, m, k)
        C = randn(rng, m, m)
        F[(k + 1):end, (k + 1):end] = C + C'
        rowwise_dpotrf!(view(F, 1:k, 1:k))
        G = copy(F)
        L, B, U = (1:k, 1:k), ((k + 1):(k + m), 1:k), ((k + 1):(k + m), (k + 1):(k + m))
        rowwise_dtrsm!(view(F, B...), view(F, L...))
        armpl_dtrsm_right_lower_trans!(view(G, B...), view(G, L...))
        solved = bits(F) == bits(G)
        rowwise_dsyrk!(view(F, U...), view(F, B...))
        armpl_dsyrk_lower_minus!(view(G, U...), view(G, B...))
        return solved && bits(F) == bits(G)
    end
    # a matrix that is not positive definite stops at the same column
    A = spd(40)
    A[25, 25] = -1.0
    F, G = copy(A), copy(A)
    @test !rowwise_dpotrf!(F) && !armpl_dpotrf_lower!(G) && bits(F) == bits(G)
end
