"""
    AR1(n = 0; cyclic = false, precision = nothing, rho = nothing)

Stationary first-order autoregressive process (R-INLA's `ar1`) with marginal
precision `κ` and lag-one correlation `ρ`:
`x₁ ~ N(0, 1/κ)`, `xₜ = ρxₜ₋₁ + εₜ`, `εₜ ~ N(0, (1 - ρ²)/κ)`. With
`q = κ/(1 - ρ²)`, `Q` is tridiagonal with `Q₁₁ = Qₙₙ = q`, `Qₜₜ = q(1 + ρ²)`
and `Qₜ,ₜ₊₁ = -qρ`. The cyclic version has `Qₜₜ = q(1 + ρ²)` everywhere and
wraps around.

Hyperparameters: log precision `log κ` (`LogGamma(1, 5e-5)`, initial 4) and
`log((1 + ρ)/(1 - ρ))` (`GaussianPrior(0, 0.15)`, initial 2). R-INLA's third,
fixed mean hyperparameter is not supported yet.
"""
struct AR1 <: AbstractLatentModel
    n::Int
    cyclic::Bool
    precision::Hyperparameter
    rho::Hyperparameter
end

default_ar1_rho() = Hyperparameter("Rho_intern", CorrelationTransform(), GaussianPrior(0.0, 0.15), 2.0; user_name = "Rho")

function AR1(n::Integer = 0; cyclic::Bool = false, precision = nothing, rho = nothing)
    return AR1(n, cyclic, override(default_log_precision(), precision), override(default_ar1_rho(), rho))
end

bind(m::AR1, n::Integer) = AR1(n, m.cyclic, m.precision, m.rho)

nlatent(m::AR1) = m.n
hyperparameters(m::AR1) = [m.precision, m.rho]

function precision(m::AR1, θ)
    n = m.n
    κ = exp(θ[1])
    ρ = to_user(CorrelationTransform(), θ[2])
    q = κ / (1 - ρ^2)
    return ar1_precision(n, m.cyclic, q, ρ, q * (1 + ρ^2))
end

# Qfunc_ar1: ρ = 2/(1 + exp(-θ₂)) - 1 and q = exp(θ₁)/(1 - ρ²), with
# libamath's exp and ρ² rounded once for both of its uses.
function precision(m::AR1, θ::AbstractVector{Float64}, ::INLACompat)
    ρ = 2.0 / (1.0 + amath_exp(-θ[2])) - 1.0
    ρ² = ρ * ρ
    q = amath_exp(θ[1]) / (1.0 - ρ²)
    return ar1_precision(m.n, m.cyclic, q, ρ, q * (ρ² + 1.0))
end

function ar1_precision(n, cyclic, q, ρ, interior)
    d = fill(interior, n)
    if !cyclic
        d[1] = d[n] = q
    end
    Q = spdiagm(0 => d, 1 => fill(-q * ρ, n - 1), -1 => fill(-q * ρ, n - 1))
    if cyclic
        Q[1, n] = Q[n, 1] = -q * ρ
    end
    return Q
end

function log_normalizing_constant(m::AR1, θ, r)
    N = m.n
    ρ = to_user(CorrelationTransform(), θ[2])
    log1mρ² = log(1 - ρ^2)
    constant = (N - r) * LOG_NORMC_GAUSSIAN + (N - r) / 2 * (θ[1] - log1mρ²)
    m.cyclic || return constant + log1mρ² / 2
    # The circulant's eigenvalues, as R-INLA's inla_ar1_cyclic_logdet writes them.
    logdet = sum(log1p(ρ^2 - ρ * (cos(2π * j / N) + cos(2π * (N - 1) * j / N))) for j in 0:(N - 1))
    return constant + logdet / 2
end
