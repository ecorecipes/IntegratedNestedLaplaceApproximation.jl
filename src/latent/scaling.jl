"""
    constrained_variances(R, A, N)

Exact diagonal of the covariance of the intrinsic Gaussian with precision
structure `R` (positive semi-definite, null space spanned by the columns of
`N`) conditioned on `A x = 0`.

`k = size(N, 2)` nodes are pinned to zero, which gives a proper Gaussian with
precision `R_FF` on the free nodes. That Gaussian is then shifted along the
null space onto `{A x = 0}` with `T = I - N (A N)⁻¹ A`. Because the intrinsic
density is invariant along the null space, `T Σ_pin Tᵀ` is the required
covariance. The method needs only sparse factorisations.
"""
function constrained_variances(R::SparseMatrixCSC, A::AbstractMatrix, N::AbstractMatrix)
    return with_serial_blas() do
        n, k = size(N)
        size(A) == (k, n) || throw(DimensionMismatch("A must be $k × $n"))
        pins = sort(qr(Matrix(N'), ColumnNorm()).p[1:k])
        free = setdiff(1:n, pins)
        chol = SparseCholesky(R[free, free])
        d = zeros(n)
        d[free] = diag(selected_inverse(chol))
        Y = zeros(n, k)                       # Σ_pin Aᵀ
        Y[free, :] = chol \ Matrix(A[:, free]')
        G = N / (A * N)                       # N (A N)⁻¹
        H = A * Y                             # A Σ_pin Aᵀ
        return d .- 2 .* vec(sum(G .* Y; dims = 2)) .+ vec(sum((G * H) .* G; dims = 2))
    end
end

"""
    scaling_constant(variances, weights, total_weight)

The `scale.model` constant `c = exp(Σᵢ wᵢ log vᵢ / W)`. With `Q = τ c R` the
weighted geometric mean of the constrained marginal variances of `cR` is one,
so `τ` is a precision on a comparable scale across models.
"""
scaling_constant(variances, weights, total_weight) = exp(sum(weights .* log.(variances)) / total_weight)

"""
    perturbed_constrained_variances(R, A, N; γ, ε)

The diagonal of the covariance of the Gaussian with precision `γR + εI`
conditioned on `A x = 0`, to first order in `ε`: `Σ - εΣ²` with `Σ` the
exact constrained covariance of `γR` (see [`constrained_variances`](@ref)),
whose null space `N` the ridge `εI` regularises. This is what R-INLA's
regularised computation of `scale.model` constants approximates in floating
point; for second-order random walks R-INLA's own result carries rounding
noise of about 10⁻⁶ relative, while CHOLMOD's would carry 10⁻⁵–10⁻⁴.
"""
function perturbed_constrained_variances(R::SparseMatrixCSC, A::AbstractMatrix, N::AbstractMatrix; γ::Real, ε::Real)
    return with_serial_blas() do
        n, k = size(N)
        pins = sort(qr(Matrix(N'), ColumnNorm()).p[1:k])
        free = setdiff(1:n, pins)
        chol = SparseCholesky(R[free, free])
        G = N / (A * N)
        # Σ V = T Σ_pin Tᵀ V with T = I - G A, Σ_pin = R_FF⁻¹ on the free nodes.
        function apply(V)
            W = V .- A' * (G' * V)
            U = zeros(n, size(V, 2))
            U[free, :] = chol \ W[free, :]
            return U .- G * (A * U)
        end
        variance, squares = zeros(n), zeros(n)
        for block in Iterators.partition(1:n, 64)
            E = zeros(n, length(block))
            for (j, i) in enumerate(block)
                E[i, j] = 1.0
            end
            Y = apply(E)
            for (j, i) in enumerate(block)
                variance[i] = Y[i, j]
            end
            squares .+= vec(sum(abs2, Y; dims = 2))
        end
        return variance ./ γ .- ε .* squares ./ γ^2
    end
end
