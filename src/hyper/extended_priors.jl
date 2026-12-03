# Hyperpriors added in M14: pc.cor1, logtnormal, logflat, logiflat and
# laplace, and the joint priors of models whose hyperparameters share one
# prior. Docs: docs/src/api/hyperparameters_and_priors.md.

"""
    PCCorrelation1(u, α)

Penalised-complexity prior for a correlation `ρ` with base model `ρ = 1`
(R-INLA's `pc.cor1`), for the internal scale of
[`CorrelationTransform`](@ref), `θ = log((1 + ρ)/(1 - ρ))`. The distance from
the base model is `μ(ρ) = √(1 - ρ) ∈ (0, √2)`, with an exponential prior of
rate `λ` truncated to that interval, so

    log π(θ) = log λ - λμ - log(1 - e^{-√2 λ}) - log 2μ + log |dρ/dθ|.

`λ` is set by `P(ρ > u) = α`:
`(1 - e^{-λ√(1 - u)})/(1 - e^{-λ√2}) = α`, which has a solution only for
`√((1 - u)/2) < α < 1`. It is found once here, to machine precision;
R-INLA solves for it by a finite-difference Newton iteration at every
evaluation, which converges to the same value, and `INLACompat` does so as
R-INLA does.
"""
struct PCCorrelation1 <: HyperPrior
    u::Float64
    α::Float64
    λ::Float64
end

function PCCorrelation1(u::Real, α::Real)
    -1 < u < 1 || throw(ArgumentError("pc.cor1 needs -1 < u < 1"))
    sqrt((1 - u) / 2) < α < 1 || throw(ArgumentError("pc.cor1 needs √((1 - u)/2) < α < 1"))
    return PCCorrelation1(u, α, pc_cor1_rate(u, α))
end

# The root λ of F(λ) = (1 - e^{-aλ})/(1 - e^{-bλ}) - α, a = √(1 - u), b = √2.
# F increases from a/b (λ → 0) to 1, so Newton's method from a point where F
# is positive decreases monotonically to the root (F is concave there).
function pc_cor1_rate(u, α)
    a, b = sqrt(1 - u), sqrt(2.0)
    F(λ) = -expm1(-a * λ) / -expm1(-b * λ) - α
    dF(λ) = (a * exp(-a * λ) * -expm1(-b * λ) - b * exp(-b * λ) * -expm1(-a * λ)) / expm1(-b * λ)^2
    hi = 1.0
    while F(hi) <= 0
        hi *= 2
    end
    lo = hi / 2
    while F(lo) > 0 && lo > 1e-300
        lo /= 2
    end
    λ = hi
    for _ in 1:200
        f = F(λ)
        step = f / dF(λ)
        λnew = λ - step
        if !(lo < λnew < hi)               # safeguard: bisect
            f > 0 ? (hi = λ) : (lo = λ)
            λnew = (lo + hi) / 2
        end
        abs(λnew - λ) <= 4eps(λ) && return λnew
        λ = λnew
    end
    return λ
end

function logdensity(p::PCCorrelation1, θ)
    # 1 - ρ = 2/(1 + e^θ), without the cancellation of 1 - ρ for ρ near one.
    log1mρ = log(2) - log1pexp(θ)
    μ = exp(log1mρ / 2)
    return log(p.λ) - p.λ * μ - log1mexp(-sqrt(2) * p.λ) - log(2μ) + log_jacobian(CorrelationTransform(), θ)
end

# priorfunc_pc_cor1 as R-INLA's build evaluates it: λ from 1, divided or
# multiplied by 1.1 until F(λ) = expm1(-λ√(1 - u))/expm1(-λ√2) - α changes
# sign, then Newton's method with a central difference (h = ε^⅓) until a step
# is at most √ε, with libamath's expm1; its first test, at λ = 1, takes
# expm1(-√2) as the compiler folds it (correctly rounded).
function logdensity(p::PCCorrelation1, θ::Float64, ::INLACompat)
    a, α, s = sqrt(1.0 - p.u), p.α, sqrt(2.0)
    F(λ) = amath_expm1(-(λ * a)) / amath_expm1(-λ * s) - α
    λ = 1.0
    if amath_expm1(-a) / -0x1.83863410fd4dap-1 - α > 0.0
        while F(λ) > 0.0
            λ /= 1.1
        end
    else
        while F(λ) < 0.0 && λ >= GSL_SQRT_DBL_EPSILON
            λ *= 1.1
        end
    end
    h = 6.0554544523933429e-6                         # GSL_ROOT3_DBL_EPSILON
    λ0 = -1.0
    while abs(λ - λ0) > GSL_SQRT_DBL_EPSILON
        λ0 = λ
        λ = λ0 - F(λ0) / ((F(λ0 + h) - F(λ0 - h)) / (2.0 * h))
    end
    μ = sqrt(1.0 - (2.0 / (amath_exp(-θ) + 1.0) - 1.0))
    e = amath_exp(θ)
    log_jacobian = amath_log((e + e) / ((e + 1.0) * (e + 1.0)))
    return ((fma(-λ, μ, amath_log(λ)) - amath_log1p(-amath_exp(-λ * s))) - amath_log(μ + μ)) + log_jacobian
end

"""
    LogTNormal(mean, precision)

R-INLA's `logtnormal` (also `logtgaussian`): for a log precision
`θ = log τ`, the standard deviation `σ = e^{-θ/2}` has a normal prior with
the given mean and precision, truncated to `σ > 0` (a half-normal for
`mean = 0`):

    log π(θ) = log N(σ; mean, 1/precision) - log Φ(mean √precision) + log(σ/2).

Under [`INLACompat`](@ref) the normal density uses R-INLA's truncated
`log(1/√(2π))`.
"""
struct LogTNormal <: HyperPrior
    mean::Float64
    precision::Float64
    function LogTNormal(mean::Real, precision::Real)
        precision > 0 || throw(ArgumentError("logtnormal needs a positive precision"))
        return new(mean, precision)
    end
end

logtnormal_density(p::LogTNormal, θ, normc) =
    normc + log(p.precision) / 2 - p.precision / 2 * (exp(-θ / 2) - p.mean)^2 -
    logcdf(Normal(), p.mean * sqrt(p.precision)) - θ / 2 - log(2)
logdensity(p::LogTNormal, θ) = logtnormal_density(p, θ, LOG_NORMC_GAUSSIAN)
logdensity(p::LogTNormal, θ, ::INLACompat) = logtnormal_density(p, θ, INLA_TRUNCATED_LOG_NORMC)

"""
    LogFlat()

A flat prior on `exp(θ)` (R-INLA's `logflat`): for `θ = log τ` it is flat
on the precision `τ`, so `log π(θ) = θ` (improper).

R-INLA's C code returns `exp(θ)` as the log density instead of `θ`
(`priorfunc_logflat`, inlaprog/src/inla-priors.c), a bug that changes the
posterior; both numerics use the documented density.
"""
struct LogFlat <: HyperPrior end
logdensity(::LogFlat, θ) = θ

"""
    LogIFlat()

A flat prior on `exp(-θ)` (R-INLA's `logiflat`): for `θ = log τ` it is flat
on the variance `1/τ`, so `log π(θ) = -θ` (improper).

R-INLA's C code returns `exp(-θ)` as the log density (`priorfunc_logiflat`),
a bug; both numerics use the documented density, see [`LogFlat`](@ref).
"""
struct LogIFlat <: HyperPrior end
logdensity(::LogIFlat, θ) = -θ

"""
    UniformSD()

An improper uniform prior on the standard deviation `σ = τ^(-1/2)` of a
precision `τ`, for its internal value `θ = log τ`: `log π(θ) = -θ/2`, the
flat density of `σ` times `|dσ/dθ| = σ/2` without the constant `log 2`.

R-INLA has no such prior; papers that use it give it as the `expression:`
prior `logdens = -log_precision/2` (for example Urdangarin, Goicoa and
Ugarte, 2022, and Adin et al., 2023), whose density, constant included, this
is.
"""
struct UniformSD <: HyperPrior end
logdensity(::UniformSD, θ) = -θ / 2

"""
    LaplacePrior(mean, precision)

A Laplace (double-exponential) prior on `θ` with the given mean and
precision (R-INLA's `laplace`): with rate `λ = √(2 precision)`,

    log π(θ) = log(λ/2) - λ |θ - mean|.
"""
struct LaplacePrior <: HyperPrior
    mean::Float64
    precision::Float64
    function LaplacePrior(mean::Real, precision::Real)
        precision > 0 || throw(ArgumentError("the Laplace prior needs a positive precision"))
        return new(mean, precision)
    end
end
function logdensity(p::LaplacePrior, θ)
    λ = sqrt(2 * p.precision)
    return log(λ / 2) - λ * abs(θ - p.mean)
end

"""
    JointPrior

A prior of several hyperparameters of one model together, such as the
Wishart priors of [`IID2D`](@ref) and its relatives (R-INLA's multivariate
priors). It is the prior of one hyperparameter, usually the model's first,
and covers it and the `joint_size(p) - 1` after it (by default all of them),
which have [`NoPrior`](@ref). `logdensity(p, θ, numerics)` takes the internal
values of the model's hyperparameters from it on, fixed ones included (all
of them, and those of a group model after them, for the first). It is
evaluated whenever any of those it covers is free.
"""
abstract type JointPrior <: HyperPrior end

logdensity(p::JointPrior, θ::AbstractVector, ::Numerics) = logdensity(p, θ)
joint_size(::JointPrior) = typemax(Int)

"""
    NoPrior()

The prior of a hyperparameter covered by its model's [`JointPrior`](@ref)
(R-INLA's `none`): it contributes nothing.
"""
struct NoPrior <: HyperPrior end
logdensity(::NoPrior, θ) = zero(θ)
