# Measurement-error models for a covariate (R-INLA's `mec`, classical, and
# `meb`, Berkson). Docs: docs/src/guide/inla.md.

"""
    MEC(; scale = nothing, range = (0, 0), beta = nothing, prec_u = nothing, mean_x = nothing, prec_x = nothing)

R-INLA's classical measurement-error model, `f(w, model = "mec", scale = s,
values = w)`: the predictor holds `νᵢ = β xᵢ` for a covariate `x` that is
observed with error as `wᵢ = xᵢ + uᵢ`, `uᵢ ~ N(0, 1/(τ_u sᵢ))`, with
`x ~ N(μ_x, 1/τ_x)` a priori. The term's values are the distinct observed
`w` (in the order of `values` if given, as in R-INLA), with `scale` `s`
(default 1) in the same order. The latent `ν` is the conditional
distribution of `βx` given `w`:

    νᵢ ~ N(β mᵢ, β²/(τ_x + sᵢτ_u)),   mᵢ = (sᵢτ_u wᵢ + τ_x μ_x)/(sᵢτ_u + τ_x),

a diagonal precision with a prior mean ([`prior_mean`](@ref)), and the
normalising constant adds the likelihood of `w`,
`wᵢ ~ N(μ_x, 1/τ_x + 1/(sᵢτ_u))`, as R-INLA does:

    Σᵢ [2 log(1/√(2π)) + ½ log((τ_x + sᵢτ_u)/β²) + ½ log vᵢ - ½ vᵢ (wᵢ - μ_x)²],

`vᵢ = 1/(1/(sᵢτ_u) + 1/τ_x)`.

Hyperparameters, in R-INLA's order: `β` (`"MEC beta"`, `GaussianPrior(1, 0.001)`,
initial 1, through `range` as for [`Copy`](@ref)), `log τ_u` (`"MEC prec_u"`,
`LogGamma(1, 1e-4)`, fixed at `log 10⁴`), `μ_x` (`"MEC mean_x"`,
`GaussianPrior(0, 1e-4)`, fixed at 0) and `log τ_x` (`"MEC prec_x"`,
`LogGamma(1, 10⁴)`, fixed at `log 10⁻⁴`): by default a fixed effect `βw`.
R writes the initial values to the inla program with 7 significant digits
(`±9.21034`); [`INLACompat`](@ref) uses those for the default fixed values,
and R-INLA's arithmetic for the precision, the mean and the constants (the
prior mean's part added to `log π̃(θ | y)` apart from the others, see
[`compat_mean_constant`](@ref)), as for [`MEB`](@ref).
"""
struct MEC <: AbstractLatentModel
    w::Vector{Float64}
    scale::Union{Nothing, Vector{Float64}}
    beta::Hyperparameter
    prec_u::Hyperparameter
    mean_x::Hyperparameter
    prec_x::Hyperparameter
end

function MEC(; scale = nothing, range = (0.0, 0.0), beta = nothing, prec_u = nothing, mean_x = nothing,
             prec_x = nothing)
    defaults = (Hyperparameter("MEC beta", RangeTransform(range...), GaussianPrior(1.0, 0.001), 1.0),
                Hyperparameter("MEC prec_u_intern", LogTransform(), LogGamma(1.0, 1e-4), log(1 / 1e-4); fixed = true,
                               user_name = "MEC prec_u"),
                Hyperparameter("MEC mean_x", IdentityTransform(), GaussianPrior(0.0, 1e-4), 0.0; fixed = true),
                Hyperparameter("MEC prec_x_intern", LogTransform(), LogGamma(1.0, 1e4), log(1 / 1e4); fixed = true,
                               user_name = "MEC prec_x"))
    hypers = map(override, defaults, (beta, prec_u, mean_x, prec_x))
    return MEC(Float64[], scale === nothing ? nothing : Vector{Float64}(scale), hypers...)
end

"""
    MEB(; scale = nothing, range = (0, 0), beta = nothing, prec_u = nothing)

R-INLA's Berkson measurement-error model, `f(w, model = "meb", scale = s,
values = w)`: the predictor holds `νᵢ = β xᵢ` for a true covariate
`xᵢ = wᵢ + uᵢ` around the assigned values `w` (the term's values),
`uᵢ ~ N(0, 1/(τ_u sᵢ))`. So `νᵢ ~ N(βwᵢ, β²/(τ_u sᵢ))`: a diagonal
precision with a prior mean ([`prior_mean`](@ref)) and the exact
normalising constant `(n - r)(log(1/√(2π)) + ½(log τ_u + mean(log s) - log β²))`.

Hyperparameters: `β` (`"MEB beta"`, `GaussianPrior(1, 0.001)`, initial 1,
through `range`) and `log τ_u` (`"MEB prec_u"`, `LogGamma(1, 1e-4)`, initial
`log 1000`).
"""
struct MEB <: AbstractLatentModel
    w::Vector{Float64}
    scale::Union{Nothing, Vector{Float64}}
    beta::Hyperparameter
    prec_u::Hyperparameter
end

function MEB(; scale = nothing, range = (0.0, 0.0), beta = nothing, prec_u = nothing)
    b = Hyperparameter("MEB beta", RangeTransform(range...), GaussianPrior(1.0, 0.001), 1.0)
    τ = Hyperparameter("MEB prec_u_intern", LogTransform(), LogGamma(1.0, 1e-4), log(1000.0); user_name = "MEB prec_u")
    return MEB(Float64[], scale === nothing ? nothing : Vector{Float64}(scale), override(b, beta), override(τ, prec_u))
end

const MeasurementError = Union{MEC, MEB}

nlatent(m::MeasurementError) = length(m.w)
has_prior_mean(::MeasurementError) = true
measurement_scale(m::MeasurementError) = m.scale === nothing ? ones(length(m.w)) : m.scale

# R's cat() keeps 7 significant digits of the initial values it writes to the inla program.
r_written(x) = round(x; sigdigits = 7)

function bind_values(m::MEC, values; numerics = ExactNumerics())
    w = Float64.(collect(values))
    m.scale === nothing || length(m.scale) == length(w) ||
        throw(DimensionMismatch("mec has $(length(m.scale)) scales for $(length(w)) values"))
    hypers = (m.beta, m.prec_u, m.mean_x, m.prec_x)
    if numerics isa INLACompat
        hypers = map(h -> h.fixed ? Hyperparameter(h.name, h.transform, h.prior, r_written(h.initial), true, h.user_name) : h,
                     hypers)
    end
    return MEC(w, m.scale, hypers...)
end

function bind_values(m::MEB, values; numerics = ExactNumerics())
    w = Float64.(collect(values))
    m.scale === nothing || length(m.scale) == length(w) ||
        throw(DimensionMismatch("meb has $(length(m.scale)) scales for $(length(w)) values"))
    return MEB(w, m.scale, m.beta, m.prec_u)
end

hyperparameters(m::MEC) = [m.beta, m.prec_u, m.mean_x, m.prec_x]
hyperparameters(m::MEB) = [m.beta, m.prec_u]

# Qfunc_mec and mfunc_mec.
function mec_parameters(m::MEC, θ)
    return to_user(m.beta.transform, θ[1]), exp(θ[2]), θ[3], exp(θ[4])
end

function precision(m::MEC, θ)
    β, τu, _, τx = mec_parameters(m, θ)
    s = measurement_scale(m)
    return spdiagm(0 => [(τx + τu * s[i]) / β^2 for i in eachindex(m.w)])
end

function prior_mean(m::MEC, θ)
    β, τu, μx, τx = mec_parameters(m, θ)
    s = measurement_scale(m)
    return [β * ((τu * s[i] * m.w[i]) + (τx * μx)) / ((τu * s[i]) + τx) for i in eachindex(m.w)]
end

function log_normalizing_constant(m::MEC, θ, r)
    β, τu, μx, τx = mec_parameters(m, θ)
    s = measurement_scale(m)
    AA = sum(log((τu * s[i] + τx) / β^2) for i in eachindex(m.w))
    v = [1 / (1 / (s[i] * τu) + 1 / τx) for i in eachindex(m.w)]
    BB = sum(log, v)
    CC = sum((m.w[i] - μx)^2 * v[i] for i in eachindex(m.w))
    return 2 * LOG_NORMC_GAUSSIAN * (nlatent(m) - r) + (AA + BB) / 2 - CC / 2
end

function precision(m::MEB, θ)
    β, τ = to_user(m.beta.transform, θ[1]), exp(θ[2])
    s = measurement_scale(m)
    return spdiagm(0 => [τ * s[i] / β^2 for i in eachindex(m.w)])
end

prior_mean(m::MEB, θ) = to_user(m.beta.transform, θ[1]) .* m.w

function log_normalizing_constant(m::MEB, θ, r)
    β = to_user(m.beta.transform, θ[1])
    s = measurement_scale(m)
    N = nlatent(m)
    return LOG_NORMC_GAUSSIAN * (N - r) + (N - r) / 2 * (θ[2] + sum(log, s) / N - log(β^2))
end

# R-INLA's arithmetic of Qfunc_mec/meb, mfunc_mec and extra()'s constants:
# libamath's exp and log, map_beta, the loops' sums in order and the
# compiled code's fused multiply-adds. extra() evaluates the priors as it
# reads the hyperparameters, before the constant.
compat_priors_first(::MeasurementError) = true

function compat_map_beta(t::RangeTransform, θ)
    t.low == t.high && return θ
    isinf(t.high) && return t.low + amath_exp(θ)
    e = amath_exp(θ)
    return t.low + (t.high - t.low) * e / (1.0 + e)
end

function compat_mec_parameters(m::MEC, θ)
    return compat_map_beta(m.beta.transform, θ[1]), amath_exp(θ[2]), θ[3], amath_exp(θ[4])
end

function precision(m::MEC, θ::AbstractVector{Float64}, ::INLACompat)
    β, τu, _, τx = compat_mec_parameters(m, θ)
    s = measurement_scale(m)
    return spdiagm(0 => [fma(τu, s[i], τx) / (β * β) for i in eachindex(m.w)])
end

function prior_mean(m::MEC, θ::AbstractVector{Float64}, ::INLACompat)
    β, τu, μx, τx = compat_mec_parameters(m, θ)
    s = measurement_scale(m)
    return map(eachindex(m.w)) do i
        τs = τu * s[i]
        return fma(τs, m.w[i], τx * μx) * β / (τs + τx)
    end
end

function compat_add_constant(value, t::LatentTerm{MEC, Nothing}, θ, symbolic)
    m = t.model
    β, τu, μx, τx = compat_mec_parameters(m, θ)
    s = measurement_scale(m)
    AA = BB = CC = 0.0
    for i in eachindex(m.w)
        AA += amath_log(fma(τu, s[i], τx) / (β * β))
        v = 1.0 / (1.0 / (s[i] * τu) + 1.0 / τx)
        BB += amath_log(v)
        d = m.w[i] - μx
        CC = fma(v, d * d, CC)
    end
    N = Float64(nlatent(m) - t.rankdef)
    return fma(Float64(t.nrep), fma(-0.5, CC, fma(N, 2 * LOG_NORMC_GAUSSIAN, (BB + AA) * 0.5)), value)
end

function precision(m::MEB, θ::AbstractVector{Float64}, ::INLACompat)
    β, τ = compat_map_beta(m.beta.transform, θ[1]), amath_exp(θ[2])
    s = measurement_scale(m)
    return spdiagm(0 => [τ * s[i] / (β * β) for i in eachindex(m.w)])
end

prior_mean(m::MEB, θ::AbstractVector{Float64}, ::INLACompat) = compat_map_beta(m.beta.transform, θ[1]) .* m.w

function compat_add_constant(value, t::LatentTerm{MEB, Nothing}, θ, symbolic)
    m = t.model
    β = compat_map_beta(m.beta.transform, θ[1])
    correction = 0.0
    if m.scale !== nothing
        for s in m.scale
            correction += amath_log(s)
        end
        correction /= length(m.scale)
    end
    N = Float64(nlatent(m) - t.rankdef)
    inner = (N * 0.5) * ((correction + θ[2]) - amath_log(β * β))
    return fma(Float64(t.nrep), fma(N, LOG_NORMC_GAUSSIAN, inner), value)
end

Base.show(io::IO, m::MeasurementError) = print(io, "$(nameof(typeof(m)))($(length(m.w)) values)")
