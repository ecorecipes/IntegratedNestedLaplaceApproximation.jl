"""
    ThetaMode(θ, log_posterior, scales, directions, σplus, σminus)

The mode `θ*` of `log π̃(θ | y)` with value `log_posterior`, and its Gaussian
approximation `N(θ*, Σ)`, `Σ = H⁻¹` for the negative Hessian
`H = V Λ Vᵀ`. The approximation defines standardised coordinates

    θ(z) = θ* + V Λ^(-1/2) z,

stored as `directions = V` and `scales = Λ^(-1/2)`. `σplus` and `σminus`
are the skewness scales along each direction, applied to positive and
negative `zₖ` respectively. It also keeps `√Λ` and `Σ` as computed from `H`,
and `Λ` as R-INLA uses it for the marginal likelihood (`eigenvalues`).
"""
struct ThetaMode
    θ::Vector{Float64}
    log_posterior::Float64
    scales::Vector{Float64}
    directions::Matrix{Float64}
    σplus::Vector{Float64}
    σminus::Vector{Float64}
    sqrt_eigenvalues::Vector{Float64}
    covariance::Matrix{Float64}
    eigenvalues::Vector{Float64}
end

ThetaMode(θ, log_posterior, scales, directions, σplus, σminus) =
    ThetaMode(θ, log_posterior, scales, directions, σplus, σminus, 1 ./ scales,
              directions * Diagonal(scales .^ 2) * directions', 1 ./ scales .^ 2)

"""
    ThetaMode(θ, log_posterior, H; σplus = ones, σminus = ones, numerics = ExactNumerics())

From the negative Hessian `H` of the log posterior at the mode, as R-INLA
takes it: its eigendecomposition ([`symmetric_eigen`](@ref)), which fixes
the order and orientation of the design, and `Σ = H⁻¹` with the eigenvalues
bounded below by the smallest positive one, which also replaces negative
ones (and `H` then its diagonal, or the identity if none is positive). The
marginal likelihood then uses the eigenvalues of that diagonal, as R-INLA
recomputes them. `numerics` chooses the eigensolver: GSL's under
[`INLACompat`](@ref) (see [`symmetric_eigen`](@ref)).
"""
function ThetaMode(θ::AbstractVector, log_posterior::Real, H::AbstractMatrix;
                   σplus = ones(length(θ)), σminus = ones(length(θ)), numerics::Numerics = ExactNumerics())
    H = force_symmetric!(Matrix{Float64}(H))
    λ, V = symmetric_eigen(H, numerics)
    λmlik = λ
    if any(<(0), λ)
        positive = filter(>(0), λ)
        smallest = isempty(positive) ? 1.0 : minimum(positive)
        nonpositive = all(<=(0), λ)
        λ = [l < 0 ? smallest : l for l in λ]
        λmlik = λ
        if nonpositive
            H = Matrix(1.0I, length(λ), length(λ))
        else
            H = Matrix(Diagonal(max.(eps(), diag(H))))
            λmlik, V = symmetric_eigen(H, numerics)
        end
    end
    sqrtλ = sqrt.(λ)
    return ThetaMode(Vector{Float64}(θ), log_posterior, 1 ./ sqrtλ, V, Vector{Float64}(σplus), Vector{Float64}(σminus),
                     sqrtλ, spd_matrix(H; inverse = true, numerics), λmlik)
end

# The same mode and approximation with skewness scales.
with_skewness(m::ThetaMode, σplus::AbstractVector, σminus::AbstractVector) =
    ThetaMode(m.θ, m.log_posterior, m.scales, m.directions, Vector{Float64}(σplus), Vector{Float64}(σminus),
              m.sqrt_eigenvalues, m.covariance, m.eigenvalues)

# A = (A + Aᵀ)/2, pair by pair of off-diagonal entries.
function force_symmetric!(A::AbstractMatrix)
    for i in axes(A, 1), j in 1:(i - 1)
        A[i, j] = A[j, i] = (A[i, j] + A[j, i]) / 2.0
    end
    return A
end

# A made symmetric positive definite as R-INLA does it (GMRFLib_gsl_ensure_spd):
# its eigenvalues bounded below by the smallest positive one, then U S Uᵀ, or
# U S⁻¹ Uᵀ with `inverse`, symmetrised, with GSL's eigensolver and its
# dgemm's order of products under INLACompat.
function spd_matrix(A::AbstractMatrix; inverse::Bool = false, numerics::Numerics = ExactNumerics())
    λ, U = symmetric_eigen(A, numerics)
    smax = max(maximum(λ), 0.0)
    smin = smax > 0 ? minimum(filter(>(0), λ)) / smax * smax : 0.0
    bounded(s) = smin > s ? smin : s
    D = Matrix(Diagonal([inverse ? 1.0 / bounded(s) : bounded(s) for s in λ]))
    return force_symmetric!(fused_gemm_nn(U, fused_gemm_nt(D, U)))
end

Base.length(m::ThetaMode) = length(m.θ)

# θ(z) and z(θ) as GMRFLib_ai_z2theta and _theta2z compute them, dividing and
# multiplying by √Λ.
function theta_from_z(m::ThetaMode, z::AbstractVector)
    u = z ./ m.sqrt_eigenvalues
    θ = similar(m.θ)
    for i in eachindex(θ)
        t = 0.0
        for j in eachindex(u)
            t = fma(m.directions[i, j], u[j], t)
        end
        θ[i] = m.θ[i] + t
    end
    return θ
end

function z_from_theta(m::ThetaMode, θ::AbstractVector)
    u = θ .- m.θ
    z = similar(m.θ)
    for i in eachindex(z)
        t = 0.0
        for j in eachindex(u)
            t = fma(m.directions[j, i], u[j], t)
        end
        z[i] = t * m.sqrt_eigenvalues[i]
    end
    return z
end

"""
    covariance(mode::ThetaMode)

`Σ`, the covariance of the Gaussian approximation of `θ`.
"""
covariance(m::ThetaMode) = m.covariance

skewness_scale(m::ThetaMode, k::Integer, z::Real) = z > 0 ? m.σplus[k] : m.σminus[k]
