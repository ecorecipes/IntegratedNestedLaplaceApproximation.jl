# Joint priors given as multivariate distributions of several hyperparameters
# on their user scale, such as the AR(p) model's priors of its partial
# autocorrelations: R-INLA's pc.ar (PCPacf) and ref.ar (RefPacf).
# Docs: docs/src/api/hyperparameters_and_priors.md.

"""
    JointUserScalePrior(distribution, transform)

A multivariate `distribution` of `n = length(distribution)` hyperparameters
on their user scale as their joint prior on the internal scale: a
[`JointPrior`](@ref) of the first of them that covers it and the `n - 1`
after it, with the Jacobians of their common `transform`,

    log π(θ₁, …, θₙ) = log p(t(θ₁), …, t(θₙ)) + Σₖ log |t′(θₖ)|.

[`AR`](@ref) takes one for its partial autocorrelations, given as
`pacf = PCPacf(p, λ)` (R-INLA's `pc.ar`) or `pacf = RefPacf(p)` (`ref.ar`).
"""
struct JointUserScalePrior{D <: ContinuousMultivariateDistribution, T <: HyperTransform} <: JointPrior
    distribution::D
    transform::T
end

joint_size(p::JointUserScalePrior) = length(p.distribution)

function logdensity(p::JointUserScalePrior, θ::AbstractVector)
    x = θ[1:length(p.distribution)]
    return joint_user_logpdf(p.distribution, [to_user(p.transform, t) for t in x]) +
           sum(t -> log_jacobian(p.transform, t), x)
end

joint_user_logpdf(d::ContinuousMultivariateDistribution, x) = logpdf(d, x)

# As R-INLA's priorfunc_pc_ar evaluates the PC prior of the partial
# autocorrelations: where ψₖ = 0 (the AR model's initial values), at which
# the density vanishes for p ≥ 2, |ψₖ| = FLT_EPSILON in its Jacobian, and
# DBL_EPSILON for the distance's r = 0 at ψ = 0.
function joint_user_logpdf(d::PCPacf, ψ::AbstractVector)
    d.order == 1 && return logpdf(d, ψ)
    all(x -> -1 < x < 1, ψ) || return oftype(float(first(ψ)), -Inf)
    nonzero = [iszero(primal(x)) ? oftype(float(x), eps(Float32)) : abs(x) for x in ψ]
    return pc_pacf_logpdf(d.λ, ψ, nonzero; rmin = eps(Float64))
end

"""
    RefPacf(order)

R-INLA's reference prior `ref.ar` of the partial autocorrelations
`ψ = (ψ₁, …, ψₚ) ∈ (-1, 1)ᵖ` of an AR(`order`) model, `order ≤ 3`, as a
`ContinuousMultivariateDistribution`: independent arcsine laws
`1/(π√(1 - ψₖ²))` for `ψ₁` and `ψ₂`, and for `ψ₃` the density
`exp(-πψ₃²)/(c √(1 - ψ₃²))` with `c = π e^{-π/2} I₀(π/2) ≈ 1.12247`. R-INLA
takes `c = 1.12`, so that its prior of AR(3) integrates to 1.0022; that is
corrected here, as by the fork `ecorecipes/r-inla`'s `fix/101-ref-ar3-constant`.

```julia
AR(3; pacf = RefPacf(3))   # f(x, model = "ar", order = 3, hyper = list(theta2 = list(prior = "ref.ar")))
```
"""
struct RefPacf <: ContinuousMultivariateDistribution
    order::Int
    function RefPacf(order::Integer)
        1 <= order <= 3 || throw(ArgumentError("R-INLA's reference prior ref.ar is defined for orders 1 to 3"))
        return new(Int(order))
    end
end

# log(π e^{-π/2} I₀(π/2)), ψ₃'s normalising constant.
const LOG_REF_PACF3 = 0.11553308043023357

Base.length(d::RefPacf) = d.order
Distributions.insupport(d::RefPacf, ψ::AbstractVector{<:Real}) = length(ψ) == d.order && all(x -> -1 < x < 1, ψ)

function Distributions._logpdf(d::RefPacf, ψ::AbstractVector{<:Real})
    all(x -> -1 < x < 1, ψ) || return oftype(float(first(ψ)), -Inf)
    value = -sum(x -> log1p(-x^2), ψ) / 2 - min(d.order, 2) * log(π)
    return d.order == 3 ? value - LOG_REF_PACF3 - π * ψ[3]^2 : value
end

# Arcsine laws by ψ = cos(πU); ψ₃ by rejection from the arcsine law with
# acceptance probability exp(-πψ²).
function Distributions._rand!(rng::AbstractRNG, d::RefPacf, ψ::AbstractVector{<:Real})
    for k in 1:min(d.order, 2)
        ψ[k] = cos(π * rand(rng))
    end
    if d.order == 3
        while true
            ψ[3] = cos(π * rand(rng))
            rand(rng) < exp(-π * ψ[3]^2) && break
        end
    end
    return ψ
end

# R-INLA's priorfunc_ref_ar: ψₖ and dψₖ/dθₖ by map_phi with libamath's exp,
# log(1 - ψₖ²) by log1p, its constants as the compiler folds them, and
# π ψ₃² fused; `log_c3` is ψ₃'s log normalising constant.
const LOG_PI = 1.1447298858494002
function inla_ref_ar(θ::AbstractVector{Float64}, order::Integer, log_c3::Float64)
    e = [amath_exp(θ[k]) for k in 1:order]
    ψ = [2.0 * (x / (1.0 + x)) - 1.0 for x in e]
    log_dψ = [amath_log(abs((2.0 * x) / ((1.0 + x) * (1.0 + x)))) for x in e]
    value = order == 1 ? -LOG_PI : order == 2 ? -2.0 * LOG_PI : -2.0 * LOG_PI - log_c3
    for x in ψ
        value -= 0.5 * amath_log1p(-(x * x))
    end
    order == 3 && (value = fma(-Float64(π), ψ[3] * ψ[3], value))
    for l in log_dψ
        value += l
    end
    return value
end

function logdensity(p::JointUserScalePrior{RefPacf, PACFTransform}, θ::AbstractVector, ::INLACompat)
    n = p.distribution.order
    x = θ[1:n]
    eltype(x) === Float64 || return logdensity(p, θ)
    return inla_ref_ar(x, n, LOG_REF_PACF3)
end

# R-INLA's priorfunc_pc_ar with its order set and evaluated as a joint prior,
# as R-INLA with fix 100 computes it: ψₖ and dψₖ/dθₖ by ar_map_pacf with
# libamath's exp, r = Σₖ γₖ/2 with γₖ = -log1p(-ψₖ²), the Jacobians
# log dψₖ/dθₖ + log|ψₖ/(1 - ψₖ²)| with |ψₖ| = FLT_EPSILON where ψₖ = 0, and
# inla_pc_simplex_d (r = DBL_EPSILON where r = 0), fused where its build
# fuses, with the constants its compiler folds.
function inla_pc_ar(θ::AbstractVector{Float64}, λ::Float64)
    p = length(θ)
    logjac, r = 0.0, 0.0
    for t in θ
        e = amath_exp(t)
        ψ = fma(e / (e + 1.0), 2.0, -1.0)
        r += 0.5 * -amath_log1p(-(ψ * ψ))
        l = amath_log((e + e) / ((e + 1.0) * (e + 1.0)))
        logjac += iszero(ψ) ? l - 15.942385152878742 : l + amath_log(abs(ψ / fma(-ψ, ψ, 1.0)))
    end
    value = if iszero(r)
        # √(2ε), log(1/√(2ε)) and log ε
        fma(-(p - 1.0), -36.04365338911715, fma(-λ, 2.1073424255447017e-8, amath_log(λ)) + 17.675253104278607)
    else
        s = sqrt(r + r)
        fma(-(p - 1.0), amath_log(r), amath_log(abs(1.0 / s)) + fma(-λ, s, amath_log(λ)))
    end
    value += gsl_lnfact(p - 1)
    for _ in 1:p
        value += amath_log(0.5)
    end
    return value + logjac
end

function logdensity(p::JointUserScalePrior{PCPacf, PACFTransform}, θ::AbstractVector, ::INLACompat)
    x = θ[1:p.distribution.order]
    eltype(x) === Float64 || return logdensity(p, θ)
    return inla_pc_ar(x, p.distribution.λ)
end

# The partial autocorrelations' hyperparameters of an AR(p) model from the
# user's specifications: one per lag, or a joint prior of all of them (a
# multivariate distribution on the user scale, or a JointPrior). A lag's
# specification may also give one, of the lags from it on; the
# hyperparameters a joint prior covers after its own take NoPrior.
function pacf_hyperparameters(defaults::AbstractVector{Hyperparameter}, specs)
    if specs isa Union{ContinuousMultivariateDistribution, JointPrior}
        n = specs isa JointPrior ? joint_size(specs) : length(specs)
        n == length(defaults) ||
            throw(DimensionMismatch("a joint prior of all $(length(defaults)) partial autocorrelations has length $n"))
        specs = [specs; fill(nothing, length(defaults) - 1)]
    end
    length(specs) == length(defaults) || throw(DimensionMismatch("give one PACF specification per lag"))
    hyper = [override(h, joint_pacf_spec(s, h.transform)) for (h, s) in zip(defaults, specs)]
    k = 1
    while k <= length(hyper)
        prior = hyper[k].prior
        n = prior isa JointPrior ? joint_size(prior) : 1
        n <= length(hyper) - k + 1 ||
            throw(DimensionMismatch("a joint prior of $n partial autocorrelations from lag $k, of $(length(hyper))"))
        for j in (k + 1):(k + n - 1)
            hyper[j] = override(hyper[j], NoPrior())
        end
        k += n
    end
    return hyper
end

joint_pacf_spec(s, transform) = s
joint_pacf_spec(d::ContinuousMultivariateDistribution, transform) = JointUserScalePrior(d, transform)
joint_pacf_spec(s::NamedTuple, transform) =
    haskey(s, :prior) ? merge(s, (prior = joint_pacf_spec(s.prior, transform),)) : s
