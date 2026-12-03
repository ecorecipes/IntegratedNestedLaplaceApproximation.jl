# Models with a user-supplied structure matrix. Docs: docs/src/guide/inla.md.

"""
    Generic0(C; precision = nothing)

A Gaussian effect with precision `Q = τ C` for a user matrix `C` (R-INLA's
`generic0`, alias `generic`), symmetric and positive (semi-)definite. For a
singular `C` give the term's `rankdef` (and usually constraints). The
normalising constant does not include `log|C|`, as in R-INLA.

As in R-INLA, which reads `C` with its explicit zeros (`zeros.rm = FALSE`),
the model's graph has an edge for every stored entry of a sparse `C`, zeros
included (and the nonzeros of a dense one). Build `C` from sparse parts with
[`stored_sum`](@ref) to keep the zeros that R's sums keep, e.g.
`stored_sum(fem.cc, fem.g1)` for inlabru's `fem\$cc + fem\$g1`.

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct Generic0 <: AbstractLatentModel
    C::SparseMatrixCSC{Float64, Int}
    precision::Hyperparameter
end

Generic0(C::AbstractMatrix; precision = nothing) =
    Generic0(stored_symmetric_matrix(C), override(default_log_precision(), precision))

function symmetric_matrix(C::AbstractMatrix)
    S = sparse(Float64.(C))
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("the matrix must be square"))
    S == S' || throw(ArgumentError("the matrix must be symmetric"))
    return S
end

"""
    stored_sum(A, B, ...)

The sum of sparse matrices on the union of their stored entries, explicit
zeros kept, as R's Matrix package adds sparse matrices (Julia's `+` leaves
out the entries whose sum is zero). R-INLA makes every stored entry of a
matrix that defines a model, such as a [`Generic0`](@ref) model's `C`
(`Cmatrix`), an edge of the model's graph, and so does the package; to keep
R-INLA's graph, build such a matrix from sparse parts with `stored_sum`,
e.g. `stored_sum(fem.cc, fem.g1)` for inlabru's `fem\$cc + fem\$g1`. The
matrices are added left to right.
"""
stored_sum(A::AbstractSparseMatrix, Bs::AbstractSparseMatrix...) = foldl(stored_sum2, Bs; init = A)

function stored_sum2(A::AbstractSparseMatrix, B::AbstractSparseMatrix)
    size(A) == size(B) || throw(DimensionMismatch("the matrices have sizes $(size(A)) and $(size(B))"))
    IA, JA, VA = findnz(A)
    IB, JB, VB = findnz(B)
    return sparse(vcat(IA, IB), vcat(JA, JB), vcat(VA, VB), size(A)...)
end

# The entries R-INLA reads from a user's matrix (R's inla.as.sparse): the
# stored entries of a sparse matrix, explicit zeros included, or the
# nonzeros of a dense one.
stored_entries(C::AbstractSparseMatrix) = SparseMatrixCSC{Float64, Int}(C)
stored_entries(C::AbstractMatrix) = sparse(Float64.(C))

# A user's symmetric structure matrix as R-INLA reads it (a Cmatrix): its
# stored entries, which are edges of the model's (symmetric) graph, an entry
# stored on one side only being stored, as zero, on the other too.
function stored_symmetric_matrix(C::AbstractMatrix)
    S = stored_entries(C)
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("the matrix must be square"))
    S == S' || throw(ArgumentError("the matrix must be symmetric"))
    I, J, _ = findnz(S)
    return stored_sum(S, sparse(J, I, zeros(length(I)), size(S)...))
end

nlatent(m::Generic0) = size(m.C, 1)
nvalues(m::Generic0) = nlatent(m)
hyperparameters(m::Generic0) = [m.precision]
precision(m::Generic0, θ) = scale_entries(m.C, exp(θ[1]))
# GMRFLib's tabulated Qfunction: libamath's exp(θ) times Cᵢⱼ.
precision(m::Generic0, θ::AbstractVector{Float64}, ::INLACompat) = scale_entries(m.C, amath_exp(θ[1]))
log_normalizing_constant(m::Generic0, θ, r) = precision_constant(nlatent(m), r, θ[1])
bind_values(m::Generic0, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

"""
    Generic1(C; precision = nothing, beta = nothing, numerics = ExactNumerics())

R-INLA's `generic1`: `Q = τ (I - β/λₘₐₓ C)` for a symmetric matrix `C` with
largest eigenvalue `λₘₐₓ > 0` and `β ∈ (0, 1)`, so `Q` is positive definite.
The graph has an edge for every stored entry of `C`, as for
[`Generic0`](@ref).
The normalising constant includes `½ Σᵢ log(1 - β λᵢ/λₘₐₓ)` over the
eigenvalues `λᵢ` of `C`. Under [`INLACompat`](@ref) these are GSL's, as
R-INLA computes them ([`symmetric_eigen`](@ref)).

Hyperparameters: `log τ` (`LogGamma(1, 5e-5)`, initial 4) and `logit β`
(`GaussianPrior(0, 0.1)`, initial 2).
"""
struct Generic1 <: AbstractLatentModel
    C::SparseMatrixCSC{Float64, Int}
    eigenvalues::Vector{Float64}
    max_eigenvalue::Float64
    precision::Hyperparameter
    beta::Hyperparameter
end

function Generic1(C::AbstractMatrix; precision = nothing, beta = nothing, numerics::Numerics = ExactNumerics())
    S = stored_symmetric_matrix(C)
    λ = generic1_eigenvalues(S, numerics)
    λmax = max(0.0, maximum(λ))
    λmax > 0 || throw(ArgumentError("generic1 needs a matrix with a positive eigenvalue"))
    β = Hyperparameter("Beta_intern", LogitTransform(), GaussianPrior(0.0, 0.1), 2.0; user_name = "Beta")
    return Generic1(S, λ, λmax, override(default_log_precision(), precision), override(β, beta))
end

# R-INLA takes the eigenvalues from GSL's gsl_eigen_symm, in its order
# (symmetric_eigen, the same arithmetic as gsl_eigen_symmv's).
generic1_eigenvalues(S, ::Numerics) = eigvals(Symmetric(Matrix(S)))
generic1_eigenvalues(S, numerics::INLACompat) = first(symmetric_eigen(Matrix(S), numerics))

nlatent(m::Generic1) = size(m.C, 1)
nvalues(m::Generic1) = nlatent(m)
hyperparameters(m::Generic1) = [m.precision, m.beta]
precision(m::Generic1, θ) = generic1_precision(m.C, exp(θ[1]), to_user(LogitTransform(), θ[2]) / m.max_eigenvalue, false)
# Qfunc_generic1 (inla-Qfunc.c): β = 1/(1 + exp(-θ₂)) and
# τ(δᵢⱼ - (β/λₘₐₓ)Cᵢⱼ) with the product fused; libamath's exp.
precision(m::Generic1, θ::AbstractVector{Float64}, ::INLACompat) =
    generic1_precision(m.C, amath_exp(θ[1]), (1.0 / (1.0 + amath_exp(-θ[2]))) / m.max_eigenvalue, true)

# τ(δᵢⱼ - b Cᵢⱼ) on C's stored entries and the diagonal.
function generic1_precision(C::SparseMatrixCSC, τ, b, fused::Bool)
    P = stored_sum(C, sparse(1.0I, size(C)...))
    rows = rowvals(P)
    values = Vector{typeof(τ * b)}(undef, nnz(P))
    for j in axes(P, 2), p in nzrange(P, j)
        c, δ = C[rows[p], j], rows[p] == j ? 1.0 : 0.0
        values[p] = fused ? fma(-b, c, δ) * τ : τ * (δ - b * c)
    end
    return SparseMatrixCSC(size(P)..., P.colptr, P.rowval, values)
end
function log_normalizing_constant(m::Generic1, θ, r)
    β = to_user(LogitTransform(), θ[2])
    return precision_constant(nlatent(m), r, θ[1]) + sum(log1p.(-β .* m.eigenvalues ./ m.max_eigenvalue)) / 2
end
function bind_values(m::Generic1, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    λ = generic1_eigenvalues(m.C, numerics)
    return Generic1(m.C, λ, max(0.0, maximum(λ)), m.precision, m.beta)
end
