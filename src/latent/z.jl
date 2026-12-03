"""
    ZModel(Z; C = I, precision = nothing, kappa = 1e8)

Random effects through a design matrix (R-INLA's `z`): for an `n × m`
matrix `Z`, `v = Z z + ε` with `z ~ N(0, (τC)⁻¹)` and `ε ~ N(0, I/κ)` for a
large fixed `κ`. The latent vector is `(v, z)` of length `n + m`, and the
term's index (values `1, …, n + m`) normally points at `v`:

    Q = κ [I  -Z; -Zᵀ  ZᵀZ] + τ [0  0; 0  C].

`constr = true` means `Σ z = 0`. The normalising constant is the exact
`-(n+m)/2 log(2π) + ½ (n log κ + m log τ + log|C|)`, which R-INLA computes
numerically. As in R-INLA, the stored entries of a sparse `Z` and `C`,
explicit zeros included, are edges of the model's graph.

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct ZModel <: AbstractLatentModel
    Z::SparseMatrixCSC{Float64, Int}
    C::SparseMatrixCSC{Float64, Int}
    kappa::Float64
    A::SparseMatrixCSC{Float64, Int}
    B::SparseMatrixCSC{Float64, Int}
    logdetC::Float64
    precision::Hyperparameter
end

function ZModel(Z::AbstractMatrix; C = nothing, precision = nothing, kappa::Real = 1e8)
    Zs = stored_entries(Z)
    n, m = size(Zs)
    Cs = C === nothing ? sparse(1.0I, m, m) : stored_symmetric_matrix(C)
    size(Cs) == (m, m) || throw(DimensionMismatch("C must be $m × $m"))
    A = scale_entries([sparse(1.0I, n, n) -Zs; -sparse(Zs') cholmod_crossprod(Zs)], Float64(kappa))
    # R-INLA's B (sections.R) also stores zeros at (n + 1, 1) and (1, n + 1).
    B = stored_sum([spzeros(n, n) spzeros(n, m); spzeros(m, n) Cs], sparse([n + 1, 1], [1, n + 1], [0.0, 0.0], n + m, n + m))
    return ZModel(Zs, Cs, Float64(kappa), A, B, logdet(cholesky(Symmetric(Matrix(Cs)))),
                  override(default_log_precision(), precision))
end

# ZᵀZ as R-INLA's R code computes it (`t(Z) %*% Z`, CHOLMOD's ssmult in the
# Matrix package): each column accumulated over the rows of Z in order, with
# fused multiply-adds.
function cholmod_crossprod(Z::SparseMatrixCSC{Float64, Int})
    Zt = sparse(Z')
    m = size(Z, 2)
    I, J, V = Int[], Int[], Float64[]
    W = zeros(m)
    mark = zeros(Int, m)
    for j in 1:m
        rows = Int[]
        for p in nzrange(Z, j)
            k, zkj = rowvals(Z)[p], nonzeros(Z)[p]
            for q in nzrange(Zt, k)
                i = rowvals(Zt)[q]
                mark[i] == j || (mark[i] = j; W[i] = 0.0; push!(rows, i))
                W[i] = fma(nonzeros(Zt)[q], zkj, W[i])
            end
        end
        for i in sort!(rows)
            push!(I, i); push!(J, j); push!(V, W[i])
        end
    end
    return sparse(I, J, V, m, m)
end

nlatent(m::ZModel) = sum(size(m.Z))
nvalues(m::ZModel) = nlatent(m)
hyperparameters(m::ZModel) = [m.precision]
precision(m::ZModel, θ) = stored_sum(m.A, scale_entries(m.B, exp(θ[1])))
# Qfunc_z (inla-Qfunc.c): Aᵢⱼ + τBᵢⱼ with the product fused, libamath's exp.
function precision(m::ZModel, θ::AbstractVector{Float64}, ::INLACompat)
    τ = amath_exp(θ[1])
    Q = stored_sum(m.A, m.B)
    rows = rowvals(Q)
    for j in axes(Q, 2), p in nzrange(Q, j)
        nonzeros(Q)[p] = fma(τ, m.B[rows[p], j], m.A[rows[p], j])
    end
    return Q
end
sum_to_zero_constraints(m::ZModel) =
    LinearConstraints(hcat(zeros(1, size(m.Z, 1)), ones(1, size(m.Z, 2))), [0.0])

function log_normalizing_constant(m::ZModel, θ, r)
    n, k = size(m.Z)
    return (n + k) * LOG_NORMC_GAUSSIAN + (n * log(m.kappa) + k * θ[1] + m.logdetC) / 2
end
bind_values(m::ZModel, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)
