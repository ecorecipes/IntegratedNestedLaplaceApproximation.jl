"""
    HyperPrior

Prior of one hyperparameter. As in R-INLA, every prior is a density of the
*internal* value `θ`. A prior stated on the user scale includes the
log-Jacobian of the internal-to-user transform.
"""
abstract type HyperPrior end

"""
    logdensity(prior::HyperPrior, θ[, numerics])

Log prior density of the internal value `θ`. With [`INLACompat`](@ref),
R-INLA's rounded constants are reproduced where it uses them.
"""
logdensity(prior::HyperPrior, θ, ::Numerics) = logdensity(prior, θ)

"""
`log(1/√(2π))`, `LOG_NORMC_GAUSSIAN` in R-INLA.
"""
const LOG_NORMC_GAUSSIAN = -0.91893853320467274178032973640560

"""
The truncated value of `log(1/√(2π))` that R-INLA's `normal` and `logtnormal`
priors use.
"""
const INLA_TRUNCATED_LOG_NORMC = -0.9189385332

"""
    LogGamma(shape, rate)

A Gamma(`shape`, `rate`) prior on `exp(θ)` (R-INLA's `loggamma`), the default
for log-precisions with `shape = 1`, `rate = 5e-5`:

    log π(θ) = a log b - log Γ(a) + aθ - b exp(θ).
"""
struct LogGamma <: HyperPrior
    shape::Float64
    rate::Float64
end
logdensity(p::LogGamma, θ) = p.shape * log(p.rate) - loggamma(p.shape) + p.shape * θ - p.rate * exp(θ)

# priorfunc_loggamma (inla-priors.c): the Gamma(a, scale b = 1/rate) density
# of x = exp(θ) in its own arithmetic, with libamath's exp and log and the C
# library's lgamma (R-INLA's gsl_sf_lngamma), plus θ.
function logdensity(p::LogGamma, θ::Float64, ::INLACompat)
    a, b = p.shape, 1.0 / p.rate
    x = amath_exp(θ)
    value = a == 1 ? -x / b - amath_log(b) : fma(a - 1.0, amath_log(x / b), -(x / b)) - libm_lgamma(a) - amath_log(b)
    return value + θ
end

"""
    GaussianPrior(mean, precision)

A normal prior on `θ` itself (R-INLA's `normal`/`gaussian`). Precision 0
gives a flat prior.
"""
struct GaussianPrior <: HyperPrior
    mean::Float64
    precision::Float64
end
function logdensity(p::GaussianPrior, θ)
    p.precision == 0 && return zero(θ)
    return LOG_NORMC_GAUSSIAN + log(p.precision) / 2 - p.precision / 2 * (θ - p.mean)^2
end
function logdensity(p::GaussianPrior, θ, ::INLACompat)
    p.precision == 0 && return zero(θ)
    d = θ - p.mean
    # priorfunc_normal: libamath's log and -(τ/2)(θ - μ)² fused.
    return fma(-(p.precision * 0.5), d * d, fma(amath_log(p.precision), 0.5, INLA_TRUNCATED_LOG_NORMC))
end

"""
    FlatPrior()

An improper flat prior on `θ`.
"""
struct FlatPrior <: HyperPrior end
logdensity(::FlatPrior, θ) = zero(θ)

"""
    PCPrecision(u, α)

Penalised-complexity prior for a precision `τ = exp(θ)` (R-INLA's `pc.prec`),
defined by `P(σ > u) = α` for the standard deviation `σ = τ^(-1/2)`. With
`λ = -log(α)/u`:

    log π(θ) = log(λ/2) - λ exp(-θ/2) - θ/2.
"""
struct PCPrecision <: HyperPrior
    u::Float64
    α::Float64
    λ::Float64
end
PCPrecision(u::Real, α::Real) = PCPrecision(u, α, -log(α) / u)
logdensity(p::PCPrecision, θ) = log(p.λ / 2) - p.λ * exp(-θ / 2) - θ / 2

# priorfunc_pc_prec (inla-priors.c), with libamath's log and exp, fused as compiled.
function logdensity(p::PCPrecision, θ::Float64, ::INLACompat)
    λ = -amath_log(p.α) / p.u
    h = θ / 2.0
    return fma(-λ, amath_exp(-h), amath_log(λ / 2.0)) - h
end

"""
    PCCorrelation0(u, α)

Penalised-complexity prior for a correlation `ρ` with base model `ρ = 0`
(R-INLA's `pc.cor0`), for the internal scale of [`CorrelationTransform`](@ref).
It is defined by `P(|ρ| > u) = α`. With `μ(ρ) = √(-log(1 - ρ²))` and
`λ = -log(α)/μ(u)`, the density of `ρ` is `λ/2 exp(-λμ) |ρ| / (μ(1 - ρ²))`.

R-INLA's C implementation omits the factor ½, so its log-density is larger by
`log 2`. That is a bug, and it is not reproduced here.
"""
struct PCCorrelation0 <: HyperPrior
    u::Float64
    α::Float64
    λ::Float64
end
PCCorrelation0(u::Real, α::Real) = PCCorrelation0(u, α, -log(α) / sqrt(-log(1 - u^2)))
function logdensity(p::PCCorrelation0, θ)
    # In θ: π(θ) = λ/4 exp(-λμ) |ρ|/μ, using dρ/dθ = (1 - ρ²)/2 and ρ = tanh(θ/2).
    # With s = -log(1 - ρ²)/ρ² (→ 1 as ρ → 0), μ = |ρ|√s and |ρ|/μ = 1/√s, which
    # keeps automatic derivatives finite at the cusp ρ = 0.
    ρ = tanh(θ / 2)
    log1mρ² = abs(ρ) < 0.5 ? log1p(-ρ^2) : log(4) + θ - 2 * log1pexp(θ)
    s = abs(ρ) < 1e-4 ? 1 + ρ^2 / 2 : -log1mρ² / ρ^2
    return log(p.λ / 4) - p.λ * abs(ρ) * sqrt(s) - log(s) / 2
end

# priorfunc_pc_cor0 (inla-priors.c) in its compiled arithmetic, with
# libamath's exp, log and log1p, its FLT_EPSILON guards and the corrected
# factor ½ (R-INLA's official program omits it, fixed by fix/028-pc-cor0-missing-half,
# as in the goldens' reference build).
logdensity(p::PCCorrelation0, θ, ::INLACompat) = inla_pc_cor0(p, θ, amath_log(inla_pc_cor0_lambda(p)) - 0.6931471805599453)

# λ = -log α / √(-log(1 - u²)) for α ∈ (0, 1), otherwise u.
inla_pc_cor0_lambda(p::PCCorrelation0) =
    0 < p.α < 1 ? -amath_log(p.α) / sqrt(-amath_log1p(-(p.u * p.u))) : p.u

"""
    inla_pc_cor0(p::PCCorrelation0, θ, c)

R-INLA's pc.cor0 log density at `θ` with the constant `c` in place of its
`log λ`: with `ρ = 2/(e^{-θ} + 1) - 1`, `μ = √(-log(1 - ρ²))` and `ε = 2⁻²³`,
`((c - λμ) + log((|ρ| + ε)/(1 - ρ²))) - log(μ + ε) + log(2eᶿ/(eᶿ + 1)²)`,
`λμ` fused.
"""
function inla_pc_cor0(p::PCCorrelation0, θ::Real, c::Float64)
    λ = inla_pc_cor0_lambda(p)
    ρ = 2.0 / (amath_exp(-θ) + 1.0) - 1.0
    ρ2 = ρ * ρ
    μ = sqrt(-amath_log1p(-ρ2))
    ε = Float64(eps(Float32))
    e = amath_exp(θ)
    jacobian = amath_log((e + e) / ((e + 1.0) * (e + 1.0)))
    return ((fma(-λ, μ, c) + amath_log((abs(ρ) + ε) / (1.0 - ρ2))) - amath_log(μ + ε)) + jacobian
end

"""
    PCPositiveCorrelation(u, α)

Penalised-complexity prior for a positive correlation `ρ ∈ (0, 1)` with base
model `ρ = 0`, for the internal scale of [`LogitTransform`](@ref),
`θ = logit ρ`: the default of [`GroupExchangeablePos`](@ref). It is defined
by `P(ρ > u) = α`. With `μ(ρ) = √(-log(1 - ρ²))` and `λ = -log(α)/μ(u)`, the
density of `ρ` is `λ exp(-λμ) ρ / (μ(1 - ρ²))`, R-INLA's documented pc.cor0
density on `(0, 1)`.
"""
struct PCPositiveCorrelation <: HyperPrior
    u::Float64
    α::Float64
    λ::Float64
end
PCPositiveCorrelation(u::Real, α::Real) = PCPositiveCorrelation(u, α, -log(α) / sqrt(-log1p(-u^2)))
function logdensity(p::PCPositiveCorrelation, θ)
    # In θ: π(θ) = λ exp(-λμ) ρ²/(μ(1 + ρ)), using dρ/dθ = ρ(1 - ρ). With
    # s = -log(1 - ρ²)/ρ² (→ 1 as ρ → 0), μ = ρ√s and ρ²/μ = ρ/√s; near
    # ρ = 1, 1 - ρ² = (1 + ρ)/(1 + eᶿ).
    logρ = -log1pexp(-θ)
    ρ = exp(logρ)
    log1mρ² = ρ < 0.5 ? log1p(-ρ^2) : log1p(ρ) - log1pexp(θ)
    s = ρ < 1e-4 ? 1 + ρ^2 / 2 : -log1mρ² / ρ^2
    return log(p.λ) - p.λ * ρ * sqrt(s) + logρ - log(s) / 2 - log1p(ρ)
end

# priorfunc_pc_cor0pos of R-INLA with the fixes (fix 032), in its
# arithmetic: ρ = e/(1 + e) (map_probability), the pc.cor0 terms of
# priorfunc_pc_cor0 on (0, 1), and the Jacobian ρ(1 - ρ).
function logdensity(p::PCPositiveCorrelation, θ::Float64, ::INLACompat)
    e = amath_exp(θ)
    ρ = e / (1.0 + e)
    ρ2 = ρ * ρ
    μ = sqrt(-amath_log1p(-ρ2))
    λ = -amath_log(p.α) / sqrt(-amath_log1p(-(p.u * p.u)))
    ε = Float64(eps(Float32))
    ldens = (fma(-λ, μ, amath_log(λ)) + amath_log((ρ + ε) / (1.0 - ρ2))) - amath_log(μ + ε)
    return ldens + amath_log(ρ * (1.0 - ρ))
end

"""
    UserScalePrior(distribution, transform)

A prior given as a univariate distribution (from Distributions.jl) of the
user-scale value `to_user(transform, θ)`. Its internal-scale density includes
the log-Jacobian of the transform. A distribution given as the prior of any
hyperparameter (see [`override`](@ref) and [`Family`](@ref)) becomes one,
with that hyperparameter's transform: `IID(; precision = Gamma(1, 1))`.
"""
struct UserScalePrior{D <: UnivariateDistribution, T <: HyperTransform} <: HyperPrior
    distribution::D
    transform::T
end
function logdensity(p::UserScalePrior, θ)
    return logpdf(p.distribution, to_user(p.transform, θ)) + log_jacobian(p.transform, θ)
end
