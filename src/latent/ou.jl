# The Ornstein-Uhlenbeck process at irregular locations (R-INLA's `ou`).
# Docs: docs/src/guide/inla.md.

"""
    OU(positions = Float64[]; precision = nothing, phi = nothing)

The stationary Ornstein–Uhlenbeck process `dx = -φx dt + σ dW` observed at
strictly increasing `positions` `s₁ < … < sₙ` (R-INLA's `ou`), with marginal
precision `τ = 2φ/σ²`. With `δᵢ = sᵢ₊₁ - sᵢ`, `vᵢ = e^{-φδᵢ}` and
`wᵢ = 1/(1 - vᵢ²)`, `x₁ ~ N(0, 1/τ)` and `xᵢ₊₁ | xᵢ ~ N(vᵢxᵢ, 1/(τwᵢ))`, so
`Q` is tridiagonal with

    Q₁₁ = τ(1 + w₁v₁²),  Qᵢᵢ = τ(wᵢ₋₁ + wᵢvᵢ²),  Qₙₙ = τwₙ₋₁,  Qᵢ,ᵢ₊₁ = -τwᵢvᵢ.

The normalising constant is exact,
`(n - r)(log(1/√(2π)) + ½ log τ) + ½ Σᵢ log wᵢ` for rank deficiency `r`.
An empty `positions` gives an unbound model whose positions are the term's
values.

Hyperparameters: `log τ` (`LogGamma(1, 5e-5)`, initial 4) and `log φ`
(`GaussianPrior(0, 0.2)`, initial -1).
"""
struct OU <: AbstractLatentModel
    positions::Vector{Float64}
    precision::Hyperparameter
    phi::Hyperparameter
end

function OU(positions::AbstractVector = Float64[]; precision = nothing, phi = nothing)
    s = Vector{Float64}(positions)
    isempty(s) || (length(s) >= 2 && all(diff(s) .> 0)) ||
        throw(ArgumentError("ou positions must increase strictly (at least two)"))
    φ = Hyperparameter("Phi_intern", LogTransform(), GaussianPrior(0.0, 0.2), -1.0; user_name = "Phi")
    return OU(s, override(default_log_precision(), precision), override(φ, phi))
end

bind_values(m::OU, values; numerics = ExactNumerics()) = OU(Float64.(values); precision = m.precision, phi = m.phi)
bound_locations(m::OU) = isempty(m.positions) ? nothing : m.positions

nlatent(m::OU) = length(m.positions)
hyperparameters(m::OU) = [m.precision, m.phi]

# vᵢ and wᵢ = 1/(1 - vᵢ²) for each spacing.
function ou_weights(m::OU, φ)
    δ = diff(m.positions)
    return exp.(-φ .* δ), inv.(.-expm1.(-2φ .* δ))
end

function precision(m::OU, θ)
    τ, φ = exp(θ[1]), exp(θ[2])
    v, w = ou_weights(m, φ)
    d = τ .* ([w .* v .^ 2; 0] .+ [1; w])
    off = -τ .* w .* v
    return spdiagm(0 => d, 1 => off, -1 => off)
end

function log_normalizing_constant(m::OU, θ, r)
    φ = exp(θ[2])
    logw = -log1mexp.(-2φ .* diff(m.positions))
    return precision_constant(nlatent(m), r, θ[1]) + sum(logw) / 2
end

# Qfunc_ou: libamath's exp and expm1, wᵢ = -1/expm1(-2φδᵢ), and the diagonal's
# wᵢvᵢ² + wᵢ₋₁ fused, as R-INLA's binary computes them.
function precision(m::OU, θ::AbstractVector{Float64}, ::INLACompat)
    τ, φ = amath_exp(θ[1]), amath_exp(θ[2])
    s = m.positions
    n = length(s)
    c = φ * -2.0
    w = [-1.0 / amath_expm1((s[i + 1] - s[i]) * c) for i in 1:(n - 1)]
    v = [amath_exp(-(φ * (s[i + 1] - s[i]))) for i in 1:(n - 1)]
    d = [(i == 1 ? fma(w[1], v[1] * v[1], 1.0) : i == n ? w[n - 1] : fma(w[i], v[i] * v[i], w[i - 1])) * τ for i in 1:n]
    off = [-(τ * w[i]) * v[i] for i in 1:(n - 1)]
    return spdiagm(0 => d, 1 => off, -1 => off)
end

# extra() for ou: -Σ log1p(-e^{-2φδᵢ}) by libamath's exp and log1p, with
# (N - r) log(1/√(2π)) + (N - r)/2 log τ + ½ Σ fused as R-INLA's binary sums them.
function compat_add_constant(value, t::LatentTerm{OU, Nothing}, θ, symbolic)
    s = t.model.positions
    c = amath_exp(θ[2]) * -2.0
    nc = 0.0
    for i in 2:length(s)
        nc -= amath_log1p(-amath_exp((s[i] - s[i - 1]) * c))
    end
    n = Float64(nlatent(t.model) - t.rankdef)
    return fma(Float64(t.nrep), fma(nc, 0.5, fma(n, LOG_NORMC_GAUSSIAN, (n * 0.5) * θ[1])), value)
end

"""
    AR1C(Z; Qbeta, precision = nothing, rho = nothing)

R-INLA's `ar1c`, a stationary AR(1) process with covariates: for an
`n × m` matrix `Z` and `β ~ N(0, Q_β⁻¹)`,

    x₁ ~ N(0, 1/κ),   xₜ = φ xₜ₋₁ + Zₜ₋₁ᵀβ + εₜ,   εₜ ~ N(0, (1 - φ²)/κ),

with marginal precision `κ` (of the process without covariates) and lag-one
correlation `φ`. The latent vector is `(x, β)` of length `n + m`; the term's
values `1, …, n + m` index it, the data normally `x`. With `q = κ/(1 - φ²)`
and `Zₙ` unused (R-INLA sets the last row of `Z` to zero),

    Q = [q T   q B;  q Bᵀ   Q_β + q ZᵀZ],

where `T` is the AR(1) tridiagonal pattern and `Bₜ = φZₜ - Zₜ₋₁`. The
normalising constant is exact:
`(n + m - r) log(1/√(2π)) + (n - r)/2 log q + ½ log(1 - φ²) + ½ log|Q_β|`.

Hyperparameters: `log κ` (`PCPrecision(1, 0.01)`, initial 4) and
`log((1 + φ)/(1 - φ))` (`PCCorrelation0(0.5, 0.5)`, initial 2; see
[`PCCorrelation0`](@ref) for R-INLA's factor 2).
"""
struct AR1C <: AbstractLatentModel
    Z::Matrix{Float64}
    Qbeta::Matrix{Float64}
    logdet_Qbeta::Float64
    precision::Hyperparameter
    rho::Hyperparameter
end

function AR1C(Z::AbstractMatrix; Qbeta::AbstractMatrix, precision = nothing, rho = nothing)
    n, m = size(Z)
    size(Qbeta) == (m, m) || throw(DimensionMismatch("Qbeta must be $m × $m"))
    Zr = Matrix{Float64}(Z)
    Zr[n, :] .= 0                                          # as R-INLA
    Q = Matrix{Float64}(Qbeta)
    κ = Hyperparameter("Log precision", LogTransform(), PCPrecision(1.0, 0.01), 4.0; user_name = "Precision")
    φ = Hyperparameter("Rho_intern", CorrelationTransform(), PCCorrelation0(0.5, 0.5), 2.0; user_name = "Rho")
    return AR1C(Zr, Q, logdet(cholesky(Symmetric(Q))), override(κ, precision), override(φ, rho))
end

nlatent(m::AR1C) = sum(size(m.Z))
nvalues(m::AR1C) = nlatent(m)
hyperparameters(m::AR1C) = [m.precision, m.rho]
bind_values(m::AR1C, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

function precision(m::AR1C, θ)
    n, k = size(m.Z)
    φ = to_user(CorrelationTransform(), θ[2])
    q = exp(θ[1]) / (1 - φ^2)
    T = precision(AR1(n), θ)                                 # q-scaled tridiagonal block
    B = [i == 1 ? φ * m.Z[1, j] : i == n ? -m.Z[n - 1, j] : φ * m.Z[i, j] - m.Z[i - 1, j] for i in 1:n, j in 1:k]
    Qb = m.Qbeta .+ q .* (m.Z' * m.Z)
    rows = [findnz(T)[1]; repeat(1:n, k); repeat(n .+ (1:k); inner = n); repeat(n .+ (1:k), k)]
    cols = [findnz(T)[2]; repeat(n .+ (1:k); inner = n); repeat(1:n, k); repeat(n .+ (1:k); inner = k)]
    return sparse(rows, cols, [nonzeros(T); vec(q .* B); vec(q .* B); vec(Qb)], n + k, n + k)
end

function log_normalizing_constant(m::AR1C, θ, r)
    n, k = size(m.Z)
    φ = to_user(CorrelationTransform(), θ[2])
    log1mφ² = log1p(-φ^2)
    return (n + k - r) * LOG_NORMC_GAUSSIAN + (n - r) / 2 * (θ[1] - log1mφ²) + log1mφ² / 2 + m.logdet_Qbeta / 2
end

# Qfunc_ar1c as R-INLA's binary computes it: φ = 2/(1 + e^{-x}) - 1 and κ by
# libamath's exp, q = κ/(1 - φ²), the interaction q(φZₜ - Zₜ₋₁) fused and the
# β block Q_β + q ZᵀZ fused, ZᵀZ as R computes it.
function precision(m::AR1C, θ::AbstractVector{Float64}, ::INLACompat)
    n, k = size(m.Z)
    φ = 2.0 / (amath_exp(-θ[2]) + 1.0) - 1.0
    φ² = φ * φ
    q = amath_exp(θ[1]) / (1.0 - φ²)
    I, J, V = Int[], Int[], Float64[]
    entry!(i, j, v) = (push!(I, i, j); push!(J, j, i); push!(V, v, v))
    for t in 1:n
        push!(I, t); push!(J, t); push!(V, t == 1 || t == n ? q : q * (φ² + 1.0))
        t < n && entry!(t, t + 1, -(q * φ))
    end
    for c in 1:k, t in 1:n
        v = t == 1 ? (q * φ) * m.Z[1, c] : t == n ? -(q * m.Z[n - 1, c]) : q * fma(φ, m.Z[t, c], -m.Z[t - 1, c])
        entry!(t, n + c, v)
    end
    ZZ = r_crossprod(m.Z)
    for c in 1:k, b in 1:k
        push!(I, n + b); push!(J, n + c); push!(V, fma(q, ZZ[b, c], m.Qbeta[b, c]))
    end
    return sparse(I, J, V, n + k, n + k)
end

# R's t(Z) %*% Z (its reference BLAS's dgemm: each entry a sequence of fused
# products in order).
function r_crossprod(Z::AbstractMatrix{Float64})
    n, k = size(Z)
    C = zeros(k, k)
    for j in 1:k, l in 1:n, i in 1:k
        C[i, j] = fma(Z[l, j], Z[l, i], C[i, j])
    end
    return C
end

# extra() for ar1c: φ by map_phi, log(1 - φ²) by log1p, log|Q_β| from GSL's
# Cholesky factor, and the constant fused as R-INLA's binary sums it.
function compat_add_constant(value, t::LatentTerm{AR1C, Nothing}, θ, symbolic)
    m = t.model
    n, k = size(m.Z)
    e = amath_exp(θ[2])
    φ = 2.0 * (e / (1.0 + e)) - 1.0
    log1mφ² = amath_log1p(-(φ * φ))
    L = Matrix(m.Qbeta)
    gsl_cholesky!(L) || throw(PosDefException(1))
    logdet = 0.0
    for i in 1:k
        logdet += amath_log(L[i, i])
    end
    logdet *= 2.0
    N, r = Float64(n + k), Float64(t.rankdef)
    X = fma(0.5, log1mφ², fma(LOG_NORMC_GAUSSIAN, N - r, ((N - k) - r) / 2.0 * (θ[1] - log1mφ²)))
    return fma(Float64(t.nrep), fma(0.5, logdet, X), value)
end
