# Parametric effects of a covariate whose parameters are hyperparameters
# (R-INLA's `clinear`, `sigm`, `revsigm`, `log1exp` and `logdist`).
# Docs: docs/src/guide/inla.md.

"""
    ParametricEffect

R-INLA's parametric effects of a covariate `x` (the term's values): the
predictor holds `f(xᵢ; θ)` for a known function `f` whose parameters are
hyperparameters. As in R-INLA, each value `xᵢ` is a latent node

    νᵢ ~ N(f(xᵢ; θ), 1/κ)

with a large fixed precision `κ`, i.e. a diagonal precision `κI` with a prior
mean ([`prior_mean`](@ref)), and the normalising constant is
`n (log(1/√(2π)) + ½ log κ)` (R-INLA's, whatever the constraints). The models
are [`CLinear`](@ref), [`Sigm`](@ref), [`RevSigm`](@ref),
[`Log1Exp`](@ref) and [`LogDist`](@ref).
"""
abstract type ParametricEffect <: AbstractLatentModel end

nlatent(m::ParametricEffect) = length(m.x)
hyperparameters(m::ParametricEffect) = m.hyper
has_prior_mean(::ParametricEffect) = true
precision(m::ParametricEffect, θ) = spdiagm(0 => fill(m.kappa * one(eltype(θ)), nlatent(m)))
log_normalizing_constant(m::ParametricEffect, θ, r) = nlatent(m) * (LOG_NORMC_GAUSSIAN + log(m.kappa) / 2)
prior_mean(m::ParametricEffect, θ) = [effect(m, θ, x) for x in m.x]

# extra() evaluates the priors as it reads the hyperparameters, then adds
# Ntotal (log(1/√(2π)) + ½ log κ) with libamath's log and fused multiply-adds.
compat_priors_first(::ParametricEffect) = true
compat_add_constant(value, t::LatentTerm{<:ParametricEffect, Nothing}, θ, symbolic) =
    fma(Float64(t.nrep * nlatent(t.model)), fma(amath_log(t.model.kappa), 0.5, LOG_NORMC_GAUSSIAN), value)

function bind_values(m::M, values; numerics = ExactNumerics()) where {M <: ParametricEffect}
    x = Float64.(collect(values))
    check_covariate(m, x)
    return M(x, m.kappa, m.hyper)
end
check_covariate(::ParametricEffect, x) = nothing

function parametric_hypers(defaults, specs)
    length(specs) == length(defaults) || throw(DimensionMismatch("give $(length(defaults)) hyperparameter specifications"))
    return [override(h, s) for (h, s) in zip(defaults, specs)]
end

Base.show(io::IO, m::ParametricEffect) = print(io, "$(nameof(typeof(m)))($(nlatent(m)) values)")

"""
    CLinear(; range = (0, 0), kappa = exp(14), beta = nothing)

R-INLA's `clinear`, `f(x, model = "clinear", range = c(low, high))`: a linear
effect `βx` whose coefficient `β` (`"Beta_intern"`/`"Beta"`,
`GaussianPrior(1, 10)`, initial 1) is a hyperparameter, constrained to
`range` by a [`RangeTransform`](@ref) (`(0, 0)`, the default, leaves it
free). `kappa` is the precision of the tiny noise (R-INLA's default for this
model is the inla program's `exp(14)`, as R does not pass `f()`'s
`precision`). See [`ParametricEffect`](@ref).
"""
struct CLinear <: ParametricEffect
    x::Vector{Float64}
    kappa::Float64
    hyper::Vector{Hyperparameter}
end
CLinear(; range = (0.0, 0.0), kappa::Real = exp(14), beta = nothing) =
    CLinear(Float64[], Float64(kappa),
            [override(Hyperparameter("Beta_intern", RangeTransform(range...), GaussianPrior(1.0, 10.0), 1.0;
                                     user_name = "Beta"), beta)])
effect(m::CLinear, θ, x) = to_user(m.hyper[1].transform, θ[1]) * x
# mfunc_clinear: β by map_beta, with libamath's exp.
prior_mean(m::CLinear, θ, ::INLACompat) = (β = rinla_map(m.hyper[1].transform, θ[1]); [β * x for x in m.x])

"""
    Sigm(; kappa = 1e8, beta = nothing, halflife = nothing, shape = nothing)
    RevSigm(; kappa = 1e8, beta = nothing, halflife = nothing, shape = nothing)

R-INLA's sigmoidal effects of a covariate `x ≥ 0`, `f(x, model = "sigm")` and
`"revsigm"`: with `z = (x/a)^k`,

    sigm: β z/(1 + z),   revsigm: β/(1 + z),

for the scaling `β` (`"SIGM beta"`, `GaussianPrior(1, 10)`, initial 1), the
halflife `a` (`log a`, `"SIGM log_halflife"`/`"SIGM halflife"`, `LogGamma(3, 1)`,
initial 3) and the shape `k` (`log k`, `"SIGM log_shape"`/`"SIGM shape"`,
`LogGamma(10, 10)`, initial 0); `REVSIGM` in the names of `revsigm`. `kappa`
is `f()`'s `precision` (default `10⁸`). See [`ParametricEffect`](@ref).
"""
struct Sigm <: ParametricEffect
    x::Vector{Float64}
    kappa::Float64
    hyper::Vector{Hyperparameter}
end

"""
    RevSigm(; kappa = 1e8, beta = nothing, halflife = nothing, shape = nothing)

R-INLA's reverse sigmoidal effect `β/(1 + (x/a)^k)`; see [`Sigm`](@ref).
"""
struct RevSigm <: ParametricEffect
    x::Vector{Float64}
    kappa::Float64
    hyper::Vector{Hyperparameter}
end

function sigm_hypers(prefix, beta, halflife, shape)
    defaults = [Hyperparameter("$prefix beta", IdentityTransform(), GaussianPrior(1.0, 10.0), 1.0),
                Hyperparameter("$prefix log_halflife", LogTransform(), LogGamma(3.0, 1.0), 3.0;
                               user_name = "$prefix halflife"),
                Hyperparameter("$prefix log_shape", LogTransform(), LogGamma(10.0, 10.0), 0.0; user_name = "$prefix shape")]
    return parametric_hypers(defaults, (beta, halflife, shape))
end
Sigm(; kappa::Real = 1e8, beta = nothing, halflife = nothing, shape = nothing) =
    Sigm(Float64[], Float64(kappa), sigm_hypers("SIGM", beta, halflife, shape))
RevSigm(; kappa::Real = 1e8, beta = nothing, halflife = nothing, shape = nothing) =
    RevSigm(Float64[], Float64(kappa), sigm_hypers("REVSIGM", beta, halflife, shape))

check_covariate(::Union{Sigm, RevSigm}, x) =
    all(>=(0), x) || throw(ArgumentError("sigm and revsigm need a covariate x ≥ 0"))

# mfunc_sigm and mfunc_revsigm.
function effect(m::Sigm, θ, x)
    z = (x / exp(θ[2]))^exp(θ[3])
    return θ[1] * z / (1 + z)
end
effect(m::RevSigm, θ, x) = θ[1] * 1.0 / (1 + (x / exp(θ[2]))^exp(θ[3]))

# As compiled: libamath's exp and pow.
function prior_mean(m::Sigm, θ::AbstractVector{Float64}, ::INLACompat)
    halflife, shape = amath_exp(θ[2]), amath_exp(θ[3])
    return [(z = amath_pow(x / halflife, shape); (θ[1] * z) / (z + 1.0)) for x in m.x]
end
function prior_mean(m::RevSigm, θ::AbstractVector{Float64}, ::INLACompat)
    halflife, shape = amath_exp(θ[2]), amath_exp(θ[3])
    return [θ[1] / (amath_pow(x / halflife, shape) + 1.0) for x in m.x]
end

"""
    Log1Exp(; kappa = 1e8, beta = nothing, alpha = nothing, gamma = nothing)

R-INLA's `log1exp` effect of a covariate `x ≥ 0`, `β log(1 + exp(α - γx))`,
with `β` ("LOG1EXP beta", initial 1), `α` ("LOG1EXP alpha", initial 0) and
`γ` ("LOG1EXP gamma", initial 0), each with a `GaussianPrior(0, 1)`. `kappa`
is `f()`'s `precision` (default `10⁸`). See [`ParametricEffect`](@ref).
"""
struct Log1Exp <: ParametricEffect
    x::Vector{Float64}
    kappa::Float64
    hyper::Vector{Hyperparameter}
end
function Log1Exp(; kappa::Real = 1e8, beta = nothing, alpha = nothing, gamma = nothing)
    defaults = [Hyperparameter("LOG1EXP $name", IdentityTransform(), GaussianPrior(0.0, 1.0), initial)
                for (name, initial) in (("beta", 1.0), ("alpha", 0.0), ("gamma", 0.0))]
    return Log1Exp(Float64[], Float64(kappa), parametric_hypers(defaults, (beta, alpha, gamma)))
end
check_covariate(::Log1Exp, x) = all(>=(0), x) || throw(ArgumentError("log1exp needs a covariate x ≥ 0"))
effect(m::Log1Exp, θ, x) = θ[1] * log1p(exp(θ[2] - θ[3] * x))
# mfunc_log1exp as compiled: α - γx fused, libamath's exp and log1p.
prior_mean(m::Log1Exp, θ::AbstractVector{Float64}, ::INLACompat) =
    [amath_log1p(amath_exp(fma(-θ[3], x, θ[2]))) * θ[1] for x in m.x]

"""
    LogDist(; kappa = exp(14), beta = nothing, alpha1 = nothing, alpha2 = nothing)

R-INLA's `logdist` effect of a covariate `x > 0`,
`β (1 + exp(α₁ log x - α₂ x))`, with `β` ("LOGDIST beta", `GaussianPrior(0, 1)`,
initial 1) and `α₁, α₂ > 0` (`log αⱼ`, "LOGDIST alpha1.intern"/"LOGDIST
alpha1" and likewise for `α₂`, `LogGamma(0.1, 1)`, initial 0). `kappa`
defaults to the inla program's `exp(14)` (R does not pass `f()`'s
`precision` for this model). See [`ParametricEffect`](@ref).
"""
struct LogDist <: ParametricEffect
    x::Vector{Float64}
    kappa::Float64
    hyper::Vector{Hyperparameter}
end
function LogDist(; kappa::Real = exp(14), beta = nothing, alpha1 = nothing, alpha2 = nothing)
    defaults = [Hyperparameter("LOGDIST beta", IdentityTransform(), GaussianPrior(0.0, 1.0), 1.0);
                [Hyperparameter("LOGDIST $a.intern", LogTransform(), LogGamma(0.1, 1.0), 0.0; user_name = "LOGDIST $a")
                 for a in ("alpha1", "alpha2")]]
    return LogDist(Float64[], Float64(kappa), parametric_hypers(defaults, (beta, alpha1, alpha2)))
end
check_covariate(::LogDist, x) = all(>(0), x) || throw(ArgumentError("logdist needs a covariate x > 0"))
effect(m::LogDist, θ, x) = θ[1] * (1 + exp(exp(θ[2]) * log(x) - exp(θ[3]) * x))
# mfunc_logdist as compiled: libamath's exp and log, α₁ log x fused.
function prior_mean(m::LogDist, θ::AbstractVector{Float64}, ::INLACompat)
    α1, α2 = amath_exp(θ[2]), amath_exp(θ[3])
    return [(amath_exp(fma(amath_log(x), α1, -(α2 * x))) + 1.0) * θ[1] for x in m.x]
end
