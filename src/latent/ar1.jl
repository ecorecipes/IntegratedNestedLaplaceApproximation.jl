"""
    AR1(n = 0; cyclic = false, precision = nothing, rho = nothing, mean = nothing)

Stationary first-order autoregressive process (R-INLA's `ar1`) with marginal
precision `κ`, lag-one correlation `ρ` and mean `μ`:
`x₁ ~ N(μ, 1/κ)`, `xₜ - μ = ρ(xₜ₋₁ - μ) + εₜ`, `εₜ ~ N(0, (1 - ρ²)/κ)`. With
`q = κ/(1 - ρ²)`, `Q` is tridiagonal with `Q₁₁ = Qₙₙ = q`, `Qₜₜ = q(1 + ρ²)`
and `Qₜ,ₜ₊₁ = -qρ`. The cyclic version has `Qₜₜ = q(1 + ρ²)` everywhere and
wraps around.

Hyperparameters, in R-INLA's order: log precision `log κ` (`LogGamma(1, 5e-5)`,
initial 4), `log((1 + ρ)/(1 - ρ))` (`GaussianPrior(0, 0.15)`, initial 2) and
the mean `μ` itself (`"Mean"`, `GaussianPrior(0, 1)`, initial 0, fixed).
`mean = (fixed = false,)` frees the mean (R-INLA's
`hyper = list(mean = list(fixed = FALSE))`), as for the level of the log
volatility of a stochastic volatility model; `mean = (value = 1.5,)` fixes it
at another value. The mean enters the prior of `x` as R-INLA's `mfunc` does
([`prior_mean`](@ref)), not `Q` or the normalising constant.
"""
struct AR1 <: AbstractLatentModel
    n::Int
    cyclic::Bool
    precision::Hyperparameter
    rho::Hyperparameter
    mean::Hyperparameter
end

default_ar1_rho() = Hyperparameter("Rho_intern", CorrelationTransform(), GaussianPrior(0.0, 0.15), 2.0; user_name = "Rho")
default_ar1_mean() = Hyperparameter("Mean", IdentityTransform(), GaussianPrior(0.0, 1.0), 0.0; fixed = true)

function AR1(n::Integer = 0; cyclic::Bool = false, precision = nothing, rho = nothing, mean = nothing)
    return AR1(n, cyclic, override(default_log_precision(), precision), override(default_ar1_rho(), rho),
               override(default_ar1_mean(), mean))
end

bind(m::AR1, n::Integer) = AR1(n, m.cyclic, m.precision, m.rho, m.mean)

nlatent(m::AR1) = m.n
hyperparameters(m::AR1) = [m.precision, m.rho, m.mean]

# R-INLA gives every ar1 term its mfunc; a mean fixed at zero adds nothing.
has_prior_mean(m::AR1) = !(m.mean.fixed && iszero(m.mean.initial))
# mfunc_ar1: the internal value θ₃ at every node.
prior_mean(m::AR1, θ) = fill(θ[3], m.n)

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
