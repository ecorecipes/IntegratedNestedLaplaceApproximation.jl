# The skew-normal likelihood (R-INLA's `sn`) and its penalised-complexity
# prior on the skewness (`pc.sn`). Docs: docs/src/guide/family_parity.md.

"""
    skewnormal_shape(γ)

The shape `a` of the skew-normal distribution with skewness `γ`
(`|γ| < 0.9953`), inverting `γ = (4 - π)/2 · u³/(1 - u²)^{3/2}`,
`u = δ√(2/π)`, `δ = a/√(1 + a²)`: with `r = (2|γ|/(4 - π))^{1/3}`,
`u = r/√(1 + r²)`.
"""
function skewnormal_shape(γ)
    r = cbrt(2 * abs(γ) / (4 - π))
    δ = r / sqrt(1 + r^2) * sqrt(π / 2)
    return sign(γ) * δ / sqrt(1 - δ^2)
end

# (δ, ω, ξ) of the skew-normal with shape a standardised to mean 0, variance 1.
function standard_skewnormal(a)
    δ = a / sqrt(1 + a^2)
    ω = 1 / sqrt(1 - 2 * δ^2 / π)
    return (δ, ω, -ω * δ * sqrt(2 / π))
end

# R-INLA's skewness-to-shape map: a natural cubic spline through 1024 points
# a ∈ [0, 25] (inla_pc_sn_core), odd-extended, with the fused multiply-add and
# libamath's pow of R-INLA's build.
const INLA_SN_SHAPE_SPLINE = PerBackend{Any}() do
    a = [25.0 / 1023.0 * i for i in 0:1023]
    δ = a ./ sqrt.(fma.(a, a, 1.0))
    skew = @. (4 - π) / 2 * (δ * sqrt(2 / π))^3 / amath_pow(1 - 2 * δ^2 / π, 1.5)
    return GMRFLibSpline(skew, a, INLACompat())
end
inla_skewnormal_shape(γ) = sign(γ) * (INLA_SN_SHAPE_SPLINE()::GMRFLibSpline)(abs(γ))

struct SkewNormalFamily <: BuiltinFamily end

builtin_family(::Type{SkewNormal}; kwargs...) = (SkewNormalFamily(), kwargs)
family_name(::SkewNormalFamily) = "sn"
aux_defaults(::SkewNormalFamily) = (scale = 1.0,)
default_hyperparameters(::SkewNormalFamily) =
    (precision = Hyperparameter("log precision for skew-normal observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "precision for skew-normal observations"),
     skewness = Hyperparameter("Intern skewness for skew-normal observations", ScaledCorrelationTransform(SN_SKEW_MAX),
                               PCSkewNormal(10.0), 0.00123456789; user_name = "Skewness for skew-normal observations"))

"""
    distribution(f::SkewNormalFamily, μ, θ, aux)

The skew-normal family, R-INLA's `sn`: `y = g⁻¹(η) + ε/√(scale·τ)` with `ε` skew-normal standardised to
mean 0 and variance 1 with skewness `γ`, `τ = exp(θ₁)` and
`γ = 0.988 (2 logistic(θ₂) - 1)`. The distribution is Distributions.jl's
`SkewNormal(μ + ξσ, ωσ, a)` with `σ = (scale·τ)^{-1/2}`, `a` the shape of
skewness `γ` ([`skewnormal_shape`](@ref)), `δ = a/√(1 + a²)`,
`ω = (1 - 2δ²/π)^{-1/2}` and `ξ = -ωδ√(2/π)`.

Under [`INLACompat`](@ref) the log-likelihood is R-INLA's, in its arithmetic:
its shape from a spline of the inverse map, and its fast approximation of
`log Φ` ([`inla_logcdf_normal_fast`](@ref)), which is wrong by up to ~10⁻³
(and by several units below `aη = -7`); its PIT values interpolate R-INLA's
table of the CDF, as the sn link does.
"""
function distribution(::SkewNormalFamily, μ, θ, aux)
    σ = inv(sqrt(aux.scale * θ.precision))
    a = skewnormal_shape(θ.skewness)
    _, ω, ξ = standard_skewnormal(a)
    return SkewNormal(μ + ξ * σ, ω * σ, a)
end

"""
    owens_t(h, a)

Owen's T function `T(h, a) = (2π)⁻¹ ∫₀ᵃ exp(-h²(1 + x²)/2)/(1 + x²) dx`, by
quadrature.
"""
owens_t(h, a) = first(quadgk(x -> exp(-h^2 * (1 + x^2) / 2) / (1 + x^2), zero(a), a; rtol = 1e-12)) / 2π

"""
    skewnormal_cdf(d::SkewNormal, y)

`P(Y ≤ y) = Φ(z) - 2T(z, a)` for `Y ~ SkewNormal(ξ, ω, a)` and
`z = (y - ξ)/ω`, with Owen's T function ([`owens_t`](@ref)). (Distributions.jl
has no `cdf` for `SkewNormal`; R-INLA interpolates a table of it.)
"""
function skewnormal_cdf(d::SkewNormal, y)
    z = (y - d.ξ) / d.ω
    return clamp(cdf(Normal(), z) - 2 * owens_t(z, d.α), 0, 1)
end

likelihood_cdf(ℓ::Likelihood{SkewNormalFamily}, y::Real, η, θ, aux, ::Numerics) =
    skewnormal_cdf(distribution(ℓ, η, θ, aux), y)

function loglik(ℓ::Likelihood{SkewNormalFamily}, y::Real, η, θ, aux, ::INLACompat)
    lprec = θ[1] + log(aux.scale)
    e = exp(θ[2])
    a = inla_skewnormal_shape(SN_SKEW_MAX * (2 * (e / (1 + e)) - 1))
    _, ω, ξ = standard_skewnormal(a)
    z = ((y - inverse_link(ℓ, η, θ, aux)) * exp(lprec / 2) - ξ) / ω
    return LOG_NORMC_GAUSSIAN + log(2) + lprec / 2 - log(ω) - z^2 / 2 + inla_logcdf_normal_fast(a * z)
end

# R-INLA's skew-normal parameters for the internal skewness θ (inla_get_sn_param,
# map_invsn_core): the shape α from its spline, δ, the scale ω and location ξ
# of the standardised skew-normal, in its build's arithmetic.
function inla_sn_parameters(θ::Float64)
    e = amath_exp(θ)
    α = inla_skewnormal_shape(SN_SKEW_MAX * (2.0 * (e / (1.0 + e)) - 1.0))
    δ = α / sqrt(fma(α, α, 1.0))
    ω = 1.0 / sqrt(1.0 - 2.0 * δ^2 / π)
    return α, ω, -ω * δ * sqrt(2.0 / π)
end

# R-INLA's sn with the identity link as its build computes it
# (loglikelihood_sn), for INLACompat: log τ = θ₁ + log(scale), z = ((y - μ)√τ - ξ)/ω
# and log 2 - ½ log 2π + ½ log τ - log ω - ½z² + log Φ(αz), with its fast log Φ;
# its CDF from its table of the skew-normal CDF (map_invsn_core).
function loglik(ℓ::Likelihood{SkewNormalFamily, IdentityLink}, y::Real, η::Float64, θ, aux, ::INLACompat)
    lprec = Float64(θ[1]) + amath_log(Float64(aux.scale))
    α, ω, ξ = inla_sn_parameters(Float64(θ[2]))
    z = fma(Float64(y) - η, amath_exp(lprec / 2.0), -ξ) / ω
    return fma(-(z * z), 0.5, (0.5 * lprec - 0.2257913526447275) - amath_log(ω)) + inla_logcdf_normal_fast(α * z)
end
function likelihood_cdf(ℓ::Likelihood{SkewNormalFamily, IdentityLink}, y::Real, η, θ, aux, ::INLACompat)
    lprec = Float64(θ[1]) + amath_log(Float64(aux.scale))
    α = first(inla_sn_parameters(Float64(θ[2])))
    t = inla_link_table(inla_skewnormal_table, :sn, α)
    return inla_table_probability(t, clamp((Float64(y) - Float64(η)) * amath_exp(lprec / 2.0), t.xmin, t.xmax))
end
