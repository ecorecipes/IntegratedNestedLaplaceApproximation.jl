"""
    AR(order, n = 0; precision = nothing, pacf = nothing)

A stationary autoregressive process of order `p = order` (R-INLA's `ar`),
`1 ≤ p ≤ 10`, with marginal precision `κ` and partial autocorrelations
`ψ₁, …, ψₚ ∈ (-1, 1)`. The AR coefficients `φ` follow from `ψ` by the
Durbin-Levinson recursion, the autocorrelations `ρ₁, …, ρₚ` from the
Yule-Walker equations, and the innovation variance (for unit marginal
variance) is `σ² = 1 - Σₖ φₖρₖ`. Then

    Q = κ [Σₚ⁻¹ ⊕ 0 + σ⁻² Σₜ₌ₚ₊₁ⁿ ℓₜℓₜᵀ],   ℓₜ = eₜ - Σₖ φₖ eₜ₋ₖ,

with `Σₚ` the Toeplitz correlation matrix of `(x₁, …, xₚ)`.

Hyperparameters: `log κ` (`PCPrecision(3, 0.01)`, initial 4) and
`log((1 + ψₖ)/(1 - ψₖ))`, k = 1, …, p (initial 1 for `ψ₁` and 0 otherwise,
`PCCorrelation0(0.5, α)` with `α` = 0.5, 0.4, 0.3, 0.2 and then 0.1). `pacf`
overrides them with a vector of specifications (see [`override`](@ref)), or
gives the partial autocorrelations a joint prior: a multivariate
distribution of `ψ`, such as [`PCPacf`](@ref)`(p, λ)` (R-INLA's `pc.ar`) or
[`RefPacf`](@ref)`(p)` (`ref.ar`): alone, of all of them, or as a lag's
prior, of the lags from it on (see [`JointUserScalePrior`](@ref)).
"""
struct AR <: AbstractLatentModel
    order::Int
    n::Int
    precision::Hyperparameter
    pacf::Vector{Hyperparameter}
end

function default_pacf(k::Integer)
    α = (0.5, 0.4, 0.3, 0.2)
    prior = PCCorrelation0(0.5, k <= 4 ? α[k] : 0.1)
    return Hyperparameter("Intern PACF$k", PACFTransform(), prior, k == 1 ? 1.0 : 0.0; user_name = "PACF$k")
end

function AR(order::Integer, n::Integer = 0; precision = nothing, pacf = nothing)
    1 <= order <= 10 || throw(ArgumentError("the order of an AR model must be between 1 and 10"))
    specs = pacf === nothing ? fill(nothing, order) : pacf
    κ = Hyperparameter("Log precision", LogTransform(), PCPrecision(3.0, 0.01), 4.0; user_name = "Precision")
    return AR(order, n, override(κ, precision), pacf_hyperparameters(default_pacf.(1:order), specs))
end

bind(m::AR, n::Integer) = AR(m.order, n, m.precision, m.pacf)
bind_values(m::AR, values; numerics = ExactNumerics()) = bind(m, length(values))

nlatent(m::AR) = m.n
hyperparameters(m::AR) = [m.precision; m.pacf]

"""
    ar_coefficients(ψ)

AR coefficients from partial autocorrelations by the Durbin-Levinson
recursion ([`pacf_to_ar`](@ref)).
"""
ar_coefficients(ψ::AbstractVector) = pacf_to_ar(ψ)

"""
    ar_marginal(ψ)

The stationary start of an AR(p) process with unit marginal variance and
partial autocorrelations `ψ`: the precision `Σₚ⁻¹` of `(x₁, …, xₚ)` and the
innovation variance `σ²`, as R-INLA's `ar_marginal_distribution` computes
them (Yule-Walker equations for the autocorrelations).
"""
function ar_marginal(ψ::AbstractVector)
    p = length(ψ)
    φ = ar_coefficients(ψ)
    T = eltype(φ)
    # ρ_k = Σⱼ φⱼ ρ_{|k-j|}, k = 1..p, with ρ₀ = 1, as -ρ_k + Σ_{j≠k} φⱼ ρ_{|k-j|} = -φ_k.
    A = zeros(T, p, p)
    for i in 1:p, j in 1:p
        if i == j
            A[i, j] += -1
        else
            A[i, abs(i - j)] += φ[j]
        end
    end
    ρ = A \ (-φ)
    Σ = [i == j ? one(T) : ρ[abs(i - j)] for i in 1:p, j in 1:p]
    Qmarg = Matrix(Symmetric(inv(Σ), :L))     # exactly symmetric, from the lower triangle
    σ² = 1 - sum(φ .* ρ)
    return Qmarg, σ²
end

function precision(m::AR, θ)
    n, p = m.n, m.order
    n >= 2p || throw(ArgumentError("an AR($p) model needs at least $(2p) nodes"))
    κ = exp(θ[1])
    ψ = [to_user(CorrelationTransform(), θ[1 + k]) for k in 1:p]
    φ = ar_coefficients(ψ)
    Qmarg, σ² = ar_marginal(ψ)
    I, J = Int[], Int[]
    V = typeof(κ)[]
    for i in 1:p, j in 1:p
        push!(I, i); push!(J, j); push!(V, κ * Qmarg[i, j])
    end
    coefficients = vcat(-reverse(φ), one(eltype(φ)))   # ℓₜ on (t - p, …, t)
    for t in (p + 1):n, (a, i) in zip(coefficients, (t - p):t), (b, j) in zip(coefficients, (t - p):t)
        push!(I, i); push!(J, j); push!(V, κ * a * b / σ²)
    end
    return sparse(I, J, V, n, n)
end

# R-INLA's AR(p) arithmetic (ar.c) under INLACompat: the PACF map
# 2eᶿ/(1 + eᶿ) - 1 with libamath's exp, the Durbin-Levinson recursion with
# fused products (pacf_to_ar), and ar_marginal_distribution's Yule-Walker solve and
# inverse by GSL's LU factorisation.
inla_ar_pacf(θ::Real) = (e = amath_exp(Float64(θ)); 2.0 * (e / (1.0 + e)) - 1.0)

inla_pacf2phi(pacf::AbstractVector{Float64}) = pacf_to_ar(pacf; fused = true)

"""
    inla_ar_marginal(pacf) -> (Qₚ, σ²)

R-INLA's `ar_marginal_distribution`: the precision `Qₚ` of the first `p`
values of an AR process with unit marginal variance (exactly symmetric, from
the lower triangle of GSL's inverse of the Toeplitz correlation matrix) and
its innovation variance `σ² = 1 - Σ φₖρₖ`, with the autocorrelations `ρ` from
the Yule-Walker equations solved by GSL's LU factorisation
([`gsl_lu_decomp!`](@ref)).
"""
function inla_ar_marginal(pacf::AbstractVector{Float64})
    p = length(pacf)
    phi = inla_pacf2phi(pacf)
    A = zeros(p, p)
    b = zeros(p)
    for i in 1:p
        for j in 1:p
            i == j ? (A[i, j] = -1.0) : (A[i, abs(i - j)] = phi[j] + A[i, abs(i - j)])
        end
        b[i] = -phi[i]
    end
    LU, perm = gsl_lu_decomp!(A)
    ρ = gsl_lu_solve(LU, perm, b)
    Σ = [i == j ? 1.0 : ρ[abs(i - j)] for i in 1:p, j in 1:p]
    Σinv = gsl_lu_invert(gsl_lu_decomp!(Σ)...)
    Q = [Σinv[max(i, j), min(i, j)] for i in 1:p, j in 1:p]
    σ² = 1.0
    for i in 1:p
        σ² = fma(-phi[i], ρ[i], σ²)
    end
    return Q, σ²
end

# Qfunc_ar (ar.c): κ(Qₚ + H) among the first p nodes and κH elsewhere, from
# H = LᵀL/σ² for the (2p + 1)-node stencil of the innovation equations (the
# columns' GMRFLib_ddot, then scaled by 1/σ²): its middle row in the interior,
# its corners at the ends.
function precision(m::AR, θ::AbstractVector{Float64}, ::INLACompat)
    n, p = m.n, m.order
    n >= 2p || throw(ArgumentError("an AR($p) model needs at least $(2p) nodes"))
    pacf = [inla_ar_pacf(θ[1 + k]) for k in 1:p]
    Qp, σ² = inla_ar_marginal(pacf)
    phi = inla_pacf2phi(pacf)
    d = 2p + 1
    L = zeros(d, d)
    for r in (p + 1):d
        L[r, r] = 1.0
        for k in 1:p
            L[r, r - k] = -phi[k]
        end
    end
    H = [gmrflib_ddot(view(L, :, a), view(L, :, b)) for a in 1:d, b in 1:d]
    H .*= 1.0 / σ²
    κ = amath_exp(θ[1])
    I, J, V = Int[], Int[], Float64[]
    for i in 1:n, j in max(1, i - p):min(n, i + p)
        lo, hi = minmax(i, j) .- 1                  # R-INLA's node and nnode
        v = if hi < p
            κ * (Qp[lo + 1, hi + 1] + H[lo + 1, hi + 1])
        elseif hi >= n - p
            κ * (0.0 + H[d - n + lo + 1, d - n + hi + 1])
        else
            κ * (0.0 + H[p + 1, p + 1 + hi - lo])
        end
        push!(I, i); push!(J, j); push!(V, v)
    end
    return sparse(I, J, V, n, n)
end

"""
    log_normalizing_constant(m::AR, θ, r)

The exact log density at zero, `log N(0; 0, κΣₚ⁻¹) + (n - p - r)(log(1/√(2π)) + ½ log(κ/σ²))`,
as in R-INLA.
"""
function log_normalizing_constant(m::AR, θ, r)
    n, p = m.n, m.order
    κ = exp(θ[1])
    ψ = [to_user(CorrelationTransform(), θ[1 + k]) for k in 1:p]
    Qmarg, σ² = ar_marginal(ψ)
    return p * LOG_NORMC_GAUSSIAN + (p * θ[1] + logdet(Qmarg)) / 2 +
           (n - p - r) * (LOG_NORMC_GAUSSIAN + log(κ / σ²) / 2)
end
