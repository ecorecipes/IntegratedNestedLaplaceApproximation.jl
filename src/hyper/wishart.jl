# Wishart priors of the multivariate iid models (R-INLA's wishart1d …
# wishart5d and wishartkd). Docs: docs/src/api/hyperparameters_and_priors.md.

"""
    wishart_logdensity(Q, r, R)

`log W_d(Q; r, R⁻¹)`, the Wishart density with `r > d - 1` degrees of freedom
and mean `r R⁻¹`, of a `d × d` precision matrix `Q` (R-INLA's Wishart priors
take `r ≥ d + 1`). It accepts dual numbers, for the priors of
[`UserLatent`](@ref) models:

    -½ tr(QR) + (r - d - 1)/2 log|Q| - (rd/2) log 2 + (r/2) log|R| - (d(d-1)/4) log π - Σᵢ log Γ((r + 1 - i)/2).
"""
function wishart_logdensity(Q::AbstractMatrix, r::Real, R::AbstractMatrix)
    d = size(Q, 1)
    logc = r * d / 2 * log(2) - r / 2 * logdet(cholesky(Symmetric(R))) + d * (d - 1) / 4 * log(π) +
           sum(loggamma((r + 1 - i) / 2) for i in 1:d)
    return -tr(Q * R) / 2 + (r - d - 1) / 2 * logdet(cholesky(Symmetric(Q))) - logc
end

"""
    WishartPrior(d; r = …, R = I)
    WishartPrior(r, R)

R-INLA's `wishart1d` … `wishart5d`, the joint prior of the hyperparameters of
[`IID1D`](@ref) … [`IID5D`](@ref): the `d × d` precision matrix `Q` of each
block has a Wishart distribution `W_d(r, R⁻¹)` (see
[`wishart_logdensity`](@ref)). The model's internal hyperparameters are the
log marginal precisions `log τ₁, …, log τ_d` and the correlations
`log((1 + ρₖₗ)/(1 - ρₖₗ))`, `k < l` (row by row), with
`Σ = Q⁻¹`, `Σₖₖ = 1/τₖ` and `Σₖₗ = ρₖₗ/√(τₖτₗ)`. The density of `θ` adds the
log-Jacobian of `θ ↦ Q`,

    (d + 1) log|Q| - (d + 3)/2 Σₖ log τₖ + Σₖ log τₖ + Σₖₗ log |dρₖₗ/dθ|,

computed exactly here (R-INLA uses central differences for the first two
terms). R-INLA's defaults are `r = 4, 7, 11, 16` for `d = 2, …, 5` with
`R = I`, and `r = 2`, `R = 1e-4` for `d = 1` (a `LogGamma(1, 5e-5)` prior).
If the correlations do not give a positive-definite `Σ` they are shrunk
(see [`wishart_covariance`](@ref)), as in R-INLA.
"""
struct WishartPrior <: JointPrior
    d::Int
    r::Float64
    R::Matrix{Float64}
    function WishartPrior(r::Real, R::AbstractMatrix)
        d = size(R, 1)
        size(R) == (d, d) && R == R' || throw(ArgumentError("R must be a symmetric matrix"))
        r >= d + 1 || throw(ArgumentError("a Wishart prior needs r ≥ d + 1"))
        return new(d, Float64(r), Matrix{Float64}(R))
    end
end

# A Wishart prior covers the precisions and correlations (R-INLA evaluates it
# when one of these is free).
joint_size(p::WishartPrior) = p.d * (p.d + 1) ÷ 2

function WishartPrior(d::Integer; r = (2.0, 4.0, 7.0, 11.0, 16.0)[d], R = d == 1 ? fill(1e-4, 1, 1) : Matrix(1.0I, d, d))
    1 <= d <= 5 || throw(ArgumentError("R-INLA's Wishart priors have dimension 1 to 5"))
    return WishartPrior(r, R)
end

"""
    wishart_covariance(θ, d)

The `d × d` covariance matrix `Σ` and the marginal precisions `τ` of the
internal hyperparameters `θ` of [`IID2D`](@ref) and its relatives (see
[`WishartPrior`](@ref)). If `Σ` is not positive definite, all correlations
are multiplied by 0.95 until it is (R-INLA's `inla_iid_wishart_adjust`).
"""
function wishart_covariance(θ::AbstractVector, d::Integer)
    τ = exp.(θ[1:d])
    ρ = [to_user(CorrelationTransform(), t) for t in θ[(d + 1):(d * (d + 1) ÷ 2)]]
    while true
        Σ = wishart_sigma(τ, ρ, d)
        isposdef(Symmetric(ForwardDiff.value.(Σ))) && return Σ, τ
        ρ = 0.95 .* ρ
    end
end

function wishart_sigma(τ, ρ, d)
    Σ = Matrix{promote_type(eltype(τ), eltype(ρ))}(undef, d, d)
    k = 0
    for i in 1:d
        Σ[i, i] = 1 / τ[i]
        for j in (i + 1):d
            k += 1
            Σ[i, j] = Σ[j, i] = ρ[k] / sqrt(τ[i] * τ[j])
        end
    end
    return Σ
end

function logdensity(p::WishartPrior, θ::AbstractVector)
    d = p.d
    Σ, τ = wishart_covariance(θ, d)
    Q = inv(cholesky(Symmetric(Σ)))
    logdetQ = logdet(cholesky(Symmetric(Q)))
    jacobian = sum(log_jacobian(CorrelationTransform(), t) for t in θ[(d + 1):(d * (d + 1) ÷ 2)]; init = zero(eltype(θ)))
    return wishart_logdensity(Q, p.r, p.R) + (d + 1) * logdetQ - (d + 1) / 2 * sum(θ[1:d]) + jacobian
end

"""
    WishartCholeskyPrior(d; r = 30, R = I)

R-INLA's `wishartkd`, the joint prior of the hyperparameters of
[`IIDKD`](@ref): the `d × d` precision `Q = LLᵀ` of each block is
`W_d(r, R⁻¹)`, with `L` lower triangular, `Lₖₖ = exp(θₖ)` (`k ≤ d`) and the
entries below the diagonal, column by column, the remaining `θ`. The density
of `θ` adds the exact log-Jacobian of `θ ↦ Q`,
`d log 2 + Σₖ (d - k + 2) θₖ` (R-INLA uses a finite-difference Jacobian).
"""
struct WishartCholeskyPrior <: JointPrior
    d::Int
    r::Float64
    R::Matrix{Float64}
end

joint_size(p::WishartCholeskyPrior) = p.d * (p.d + 1) ÷ 2

function WishartCholeskyPrior(d::Integer; r::Real = 30, R::AbstractMatrix = Matrix(1.0I, d, d))
    size(R) == (d, d) && R == R' || throw(ArgumentError("R must be a symmetric $d × $d matrix"))
    r >= d + 1 || throw(ArgumentError("a Wishart prior needs r ≥ d + 1"))
    return WishartCholeskyPrior(Int(d), Float64(r), Matrix{Float64}(R))
end

"""
    cholesky_precision(θ, d)

The `d × d` precision `Q = LLᵀ` of [`IIDKD`](@ref) and its factor `L` (see
[`WishartCholeskyPrior`](@ref)).
"""
function cholesky_precision(θ::AbstractVector, d::Integer)
    L = zeros(eltype(θ), d, d)
    k = 0
    for i in 1:d
        L[i, i] = exp(θ[i])
    end
    k = d
    for j in 1:d, i in (j + 1):d
        k += 1
        L[i, j] = θ[k]
    end
    return L * L', L
end

function logdensity(p::WishartCholeskyPrior, θ::AbstractVector)
    d = p.d
    Q, _ = cholesky_precision(θ, d)
    return wishart_logdensity(Q, p.r, p.R) + d * log(2) + sum((d - k + 2) * θ[k] for k in 1:d)
end

# R-INLA's arithmetic for the Wishart priors (inla-priors.c) and the block
# precisions of iid1d … iid5d and iidkd, under INLACompat: GSL's Cholesky
# factors, inverses and eigenvectors, libamath's exp, log and pow, and its
# finite-difference Jacobians.

# GMRFLib_gsl_spd_inverse: GSL's Cholesky factor, its solves for each unit
# vector, symmetrised (unchanged if not positive definite).
function gmrflib_gsl_spd_inverse(A::AbstractMatrix{Float64})
    N = size(A, 1)
    L = Matrix{Float64}(A)
    gsl_cholesky!(L) || return Matrix{Float64}(A)
    X = zeros(N, N)
    for i in 1:N
        x = zeros(N)
        x[i] = 1.0
        X[:, i] = gsl_cholesky_solve!(x, L)
    end
    return force_symmetric!(X)
end

# GMRFLib_gsl_spd_logdet: twice the sum of the logs of GSL's Cholesky diagonal.
function gmrflib_gsl_spd_logdet(A::AbstractMatrix{Float64})
    L = Matrix{Float64}(A)
    gsl_cholesky!(L)
    s = 0.0
    for i in axes(L, 1)
        s += amath_log(L[i, i])
    end
    return s * 2.0
end

# GMRFLib_Wishart_logdens: log W_p(Q; r, R⁻¹) at GMRFLib_gsl_ensure_spd's Q,
# fused as compiled, with GSL's log Γ.
function gmrflib_wishart_logdens(Q::AbstractMatrix{Float64}, r::Float64, R::AbstractMatrix{Float64})
    QQ = spd_matrix(Q; numerics = INLACompat())
    p = Float64(size(QQ, 1))
    C = fused_gemm_nn(QQ, R)
    trace = 0.0
    for i in axes(C, 1)
        trace += C[i, i]
    end
    logdens = fma((r - p - 1.0) * 0.5, gmrflib_gsl_spd_logdet(QQ), trace * -0.5)
    logc = fma(((p - 1.0) * p) * 0.25, log(π), fma((p * r) * 0.5, log(2.0), -((r * 0.5) * gmrflib_gsl_spd_logdet(R))))
    for i in 1:size(QQ, 1)
        logc += gsl_sf_lngamma(((r + 1.0) - i) * 0.5)
    end
    return logdens - logc
end

# The covariance of iid1d … iid5d's user-scale hyperparameters
# x = (τ₁, …, τ_d, ρ₁₂, ρ₁₃, …): Σₖₖ = 1/τₖ, Σₖₗ = ρₖₗ/√(τₖτₗ).
function rinla_wishart_covariance(d::Int, x::AbstractVector{Float64})
    S = zeros(d, d)
    k = 0
    for i in 1:d
        k += 1
        S[i, i] = 1.0 / x[k]
    end
    for i in 1:d, j in (i + 1):d
        k += 1
        S[i, j] = S[j, i] = x[k] / sqrt(x[i] * x[j])
    end
    return S
end

# inla_iid_wishart_adjust: the correlations shrunk by 0.95 until Σ has a
# Cholesky factor (ArmPL's).
function inla_iid_wishart_adjust!(d::Int, x::AbstractVector{Float64})
    while !armpl_dpotrf_lower!(rinla_wishart_covariance(d, x))
        for i in (d + 1):length(x)
            x[i] *= 0.95
        end
    end
    return x
end

# The precision Σ⁻¹ by GMRFLib_gsl_spd_inverse (COMPUTE_Q).
rinla_wishart_precision(d::Int, x::AbstractVector{Float64}) = gmrflib_gsl_spd_inverse(rinla_wishart_covariance(d, x))

# log|det J| from GSL's LU factorisation (gsl_linalg_LU_lndet).
function gsl_lu_lndet!(J::Matrix{Float64})
    LU, _ = gsl_lu_decomp!(J)
    s = 0.0
    for i in axes(LU, 1)
        s += amath_log(abs(LU[i, i]))
    end
    return s
end

"""
    rinla_wishart_logprior(d, x, r, R)

R-INLA's wishart2d … wishart5d (`priorfunc_wishart_generic`) at the
user-scale `x` (adjusted in place, as R-INLA does): the Wishart log density
of the precision, plus the log Jacobian of `x ↦ Q` by central differences
(step `10⁻⁶ |Σ|^{1/d}`, at most half the smallest precision) and GSL's LU.
"""
function rinla_wishart_logprior(d::Int, x::Vector{Float64}, r::Float64, R::AbstractMatrix{Float64})
    inla_iid_wishart_adjust!(d, x)
    Q = rinla_wishart_precision(d, x)
    value = gmrflib_wishart_logdens(Q, r, R)
    nx = length(x)
    f = 1.0e-6 * amath_pow(amath_exp(-gmrflib_gsl_spd_logdet(Q)), 1.0 / d)
    for i in 1:d
        f = c_fmin(f, 0.5 * x[i])
    end
    J = zeros(nx, nx)
    for ii in 1:nx
        save = x[ii]
        x[ii] += f
        Qp = rinla_wishart_precision(d, x)
        x[ii] = save
        x[ii] -= f
        Qm = rinla_wishart_precision(d, x)
        x[ii] = save
        k = 0
        for i in 1:d
            k += 1
            J[ii, k] = (Qp[i, i] - Qm[i, i]) / (2.0 * f)
        end
        for i in 1:d, j in (i + 1):d
            k += 1
            J[ii, k] = (Qp[i, j] - Qm[i, j]) / (2.0 * f)
        end
    end
    return value + gsl_lu_lndet!(J)
end

# inla_wishartk_build_Q: L with diagonal exp(θₖ) (libamath's) and the rest of
# θ below it column by column, Q = LLᵀ by GSL's dgemm.
function rinla_wishartk_precision(d::Int, θ::AbstractVector{Float64})
    L = zeros(d, d)
    for i in 1:d
        L[i, i] = amath_exp(θ[i])
    end
    k = d
    for j in 1:d, i in (j + 1):d
        k += 1
        L[i, j] = θ[k]
    end
    return fused_gemm_nt(L, L)
end

"""
    rinla_wishartk_logprior(d, θ, r, R)

R-INLA's wishartkd (`priorfunc_wishartk_generic`): the Wishart log density
of `Q = LLᵀ`, plus the log Jacobian of `θ ↦ Q` from a four-point stencil of
step `h² = 0.005²` and GSL's LU. Its stencil sums accumulate over the rows
of the Jacobian, which adds earlier rows to later ones and leaves the
determinant unchanged.
"""
function rinla_wishartk_logprior(d::Int, θ::AbstractVector{Float64}, r::Float64, R::AbstractMatrix{Float64})
    value = gmrflib_wishart_logdens(rinla_wishartk_precision(d, θ), r, R)
    nx = length(θ)
    h = 0.005
    weights = (1.0 / 12.0, -2.0 / 3.0, 2.0 / 3.0, -1.0 / 12.0)
    steps = (-2.0 * h, -h, h, 2.0 * h)
    x = Vector{Float64}(θ)
    QQ = zeros(d, d)
    J = zeros(nx, nx)
    for ii in 1:nx
        for (w, s) in zip(weights, steps)
            save = x[ii]
            x[ii] = fma(s, h, x[ii])
            Q = rinla_wishartk_precision(d, x)
            x[ii] = save
            for i in 1:d, j in 1:d
                QQ[i, j] = fma(Q[i, j], w, QQ[i, j])
            end
        end
        k = 0
        for i in 1:d
            k += 1
            J[ii, k] = QQ[i, i] / (h * h)
        end
        for j in 1:d, i in (j + 1):d
            k += 1
            J[ii, k] = QQ[i, j] / (h * h)
        end
    end
    return value + gsl_lu_lndet!(J)
end
