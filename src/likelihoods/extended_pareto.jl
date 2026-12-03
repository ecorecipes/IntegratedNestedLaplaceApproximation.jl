# The extended generalised Pareto distribution in R-INLA's quantile
# parameterisation (`egp`). Docs: docs/src/guide/family_parity.md.

"""
    ExtendedGeneralizedPareto(σ, ξ, κ)

The extended generalised Pareto distribution (Naveau et al., 2016, with
`G(u) = uᵏ`) of a positive `y`:

    F(y) = (1 - (1 + ξy/σ)^{-1/ξ})^κ,

with scale `σ > 0`, tail `ξ` (bounded support `y < -σ/ξ` for `ξ < 0`, and
`F(y) = (1 - e^{-y/σ})^κ` at `ξ = 0`) and shape `κ > 0`; `κ = 1` is the
generalised Pareto.

As a family it is R-INLA's `egp`: the predictor gives the `α`-quantile
`q = exp(η)` ([`QuantileLink`](@ref)`(α)`, the only link; R-INLA requires
`α`, the port defaults to 0.5 as for the `gp` family), so that

    σ = ξq / ((1 - α^{1/κ})^{-ξ} - 1).

The tail `ξ = -0.5 + logistic(θ₁)` has the prior
[`PCEgpTail`](@ref)`(5, -0.5, 0.5)` (whose interval sets the range of `ξ`)
and initial value `θ₁ = 0`; the shape `κ = exp(θ₂)` has a log-gamma(100, 100)
prior and initial value 0.

For `ξ < 0` the density vanishes for `η` at or below `η_c = log(-ya)`,
`a = (1 - α^{1/κ})^{-ξ} - 1`, where `y` reaches the upper end of the
support. There the log-likelihood continues as a steep quadratic, so that
Newton's iterations can return into the support. Under
[`INLACompat`](@ref) the log-likelihood is R-INLA's, in its arithmetic:
`|ξ| < 2⁻²³` is moved to `±2⁻²³`, and for `ξ < 0` and `η ≤ η_H = 0.9η_c`
(`η_c/0.9` for `η_c ≥ 0`) it is replaced by its second-order expansion
around a point that moves from `η_H` towards `η_L = 0.99η_c` (`η_c/0.99`) as
`η` falls, so that it stays finite and concave beyond the support.
"""
struct ExtendedGeneralizedPareto{T <: Real} <: ContinuousUnivariateDistribution
    σ::T
    ξ::T
    κ::T
end
ExtendedGeneralizedPareto(σ::Real, ξ::Real, κ::Real) = ExtendedGeneralizedPareto(promote(σ, ξ, κ)...)

Distributions.params(d::ExtendedGeneralizedPareto) = (d.σ, d.ξ, d.κ)
Base.minimum(d::ExtendedGeneralizedPareto) = zero(d.σ)
Base.maximum(d::ExtendedGeneralizedPareto) = d.ξ < 0 ? -d.σ / d.ξ : oftype(float(d.σ), Inf)
Distributions.insupport(d::ExtendedGeneralizedPareto, y::Real) = 0 < y < maximum(d)

# log1p(u)/u and u/expm1(u), accurate (and differentiable) near u = 0.
log1p_ratio(u) = abs(u) < 1e-4 ? 1 - u * (1 / 2 - u * (1 / 3 - u / 4)) : log1p(u) / u
expm1_ratio(u) = abs(u) < 1e-4 ? 1 - u * (1 / 2 - u * (1 / 12)) : u / expm1(u)

# t = log(1 + ξy/σ)/ξ, so that 1 - F^{1/κ} = e^{-t}.
egp_t(d::ExtendedGeneralizedPareto, y) = (y / d.σ) * log1p_ratio(d.ξ * y / d.σ)

function Distributions.logpdf(d::ExtendedGeneralizedPareto, y::Real)
    insupport(d, y) || return oftype(float(d.σ * y), -Inf)
    t = egp_t(d, y)
    return log(d.κ) + (d.κ - 1) * log1mexp(-t) - log(d.σ) - t - log1p(d.ξ * y / d.σ)
end
Distributions.pdf(d::ExtendedGeneralizedPareto, y::Real) = exp(logpdf(d, y))

function Distributions.logcdf(d::ExtendedGeneralizedPareto, y::Real)
    y <= 0 && return oftype(float(d.σ * y), -Inf)
    y >= maximum(d) && return zero(float(d.σ * y))
    return d.κ * log1mexp(-egp_t(d, y))
end
Distributions.cdf(d::ExtendedGeneralizedPareto, y::Real) = exp(logcdf(d, y))
Distributions.logccdf(d::ExtendedGeneralizedPareto, y::Real) = log1mexp(logcdf(d, y))
Distributions.ccdf(d::ExtendedGeneralizedPareto, y::Real) = -expm1(logcdf(d, y))

function Distributions.quantile(d::ExtendedGeneralizedPareto, u::Real)
    s = -log1p(-u^(1 / d.κ))                       # t at the quantile
    return d.σ * s / expm1_ratio(d.ξ * s)
end
Base.rand(rng::AbstractRNG, d::ExtendedGeneralizedPareto) = quantile(d, rand(rng))

struct ExtendedGeneralizedParetoFamily <: BuiltinFamily end

builtin_family(::Type{ExtendedGeneralizedPareto}; kwargs...) = (ExtendedGeneralizedParetoFamily(), kwargs)
family_name(::ExtendedGeneralizedParetoFamily) = "egp"
default_link(::ExtendedGeneralizedParetoFamily) = QuantileLink(0.5)
default_hyperparameters(::ExtendedGeneralizedParetoFamily) =
    (tail = Hyperparameter("Intern tail parameter for egp observations", RangeTransform(-0.5, 0.5),
                           PCEgpTail(5.0, -0.5, 0.5), 0.0; user_name = "Tail parameter for egp observations"),
     shape = Hyperparameter("Intern shape parameter for egp observations", LogTransform(), LogGamma(100.0, 100.0), 0.0;
                            user_name = "Shape parameter for egp observations"))

inverse_link(ℓ::Likelihood{ExtendedGeneralizedParetoFamily, QuantileLink}, η, θ, aux) = exp(η)
# Its fitted values are the quantile q = exp(η), which R-INLA maps by its log link.
fitted_map(ℓ::Likelihood{ExtendedGeneralizedParetoFamily, QuantileLink}, θ, aux, ::INLACompat) = InverseLink(LogLink())
check_link(f::ExtendedGeneralizedParetoFamily, link::Link) = quantile_link_only(f, link)

# (ξ, κ, log(1 - α^{1/κ})) of the likelihood.
function egp_parameters(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, θ)
    ℓ.link isa QuantileLink ||
        throw(ArgumentError("the extended generalised Pareto family takes a QuantileLink"))
    κ = exp(θ[2])
    return to_user(ℓ.hyperparameters[1].transform, θ[1]), κ, log1p(-ℓ.link.α^(1 / κ))
end

# The scale from the quantile of the link's level.
function distribution(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, η, θ, aux)
    ξ, κ, c = egp_parameters(ℓ, θ)
    # σ = q ξ/a with a = expm1(-ξc), → -q/c as ξ → 0.
    σ = -inverse_link(ℓ, η, θ, aux) / c * expm1_ratio(-ξ * c)
    return ExtendedGeneralizedPareto(σ, ξ, κ)
end

function loglik(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, y::Real, η, θ, aux)
    ξ, κ, c = egp_parameters(ℓ, θ)
    f(t) = logpdf(distribution(ℓ, t, θ, aux), y)
    primal(ξ) < 0 || return f(η)
    # The support is η > η_c; below η_c + δ the log-likelihood continues as
    # its second-order expansion at η_c + δ.
    ηc = log(-y * expm1(-ξ * c))
    x0 = ηc + 1.0e-6 * (1 + abs(primal(ηc)))
    primal(η) > primal(x0) && return f(η)
    c0, c1, c2 = value_derivative_and_second_derivative(f, AutoForwardDiff(), x0)
    return c0 + (η - x0) * (c1 + c2 * (η - x0) / 2)
end

# R-INLA's tail, shape and scale constant (loglikelihood_egp): ξ by its
# map_interval, κ = exp(θ₂), |ξ| < FLT_EPSILON moved to ±FLT_EPSILON, and
# a = (1 - α^{1/κ})^{-ξ} - 1, with libamath's exp and pow.
function inla_egp_parameters(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, θ)
    t = ℓ.hyperparameters[1].transform
    e = amath_exp(Float64(θ[1]))
    ξ = t.low + ((t.high - t.low) * e) / (1.0 + e)
    κ = amath_exp(Float64(θ[2]))
    ε = Float64(eps(Float32))
    abs(ξ) < ε && (ξ = (ξ >= 0 ? 1.0 : -1.0) * ε)
    a = amath_pow(1.0 - amath_pow(ℓ.link.α, 1.0 / κ), -ξ) - 1.0
    return ξ, κ, a
end

# log f in R-INLA's form, log κ + (κ - 1) log1p(-z^(-1/ξ)) - log σ
# + (-1/ξ - 1) log z (fused), from the scale σ and z = 1 + ξy/σ.
inla_egp_logpdf(κ, xii, σ, z) =
    fma(xii - 1.0, amath_log(z), fma(κ - 1.0, amath_log1p(-amath_pow(z, xii)), amath_log(κ)) - amath_log(σ))

# R-INLA's log-likelihood at the points offset + x of one call: for ξ > 0 with
# four points or more (VEC_LIM) σ = (ξ/a) exp(offset + x) and z unclamped
# (inla_llike_egp_1 and _2), with fewer σ = (ξ q)/a, q = exp(offset + x), and
# z ≥ DBL_EPSILON; for ξ < 0 and η ≤ η_H the second-order expansion around
# η_H + (η_L - η_H) z/(1 + z), z = (η_H - η)/(η_H - η_L), with R-INLA's
# closed-form coefficients (egp-c012.h).
function loglik_batch(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, y::Real, offset::Real, xs, θ, aux,
                      ::INLACompat)
    ξ, κ, a = inla_egp_parameters(ℓ, θ)
    y, ia, xii = Float64(y), 1.0 / a, -1.0 / ξ
    if ξ > 0.0
        if length(xs) >= 4
            c = ξ * ia
            return [(σ = c * amath_exp(offset + x); inla_egp_logpdf(κ, xii, σ, 1.0 + (ξ * y) / σ)) for x in xs]
        end
        return [(σ = (ξ * amath_exp(x + offset)) * ia; inla_egp_logpdf(κ, xii, σ, c_fmax(eps(Float64), 1.0 + (ξ * y) / σ)))
                for x in xs]
    end
    ηc = amath_log(-y * a)
    ηL, ηH = ηc < 0.0 ? (0.99 * ηc, 0.90 * ηc) : ((1.0 / 0.99) * ηc, (1.0 / 0.90) * ηc)
    return map(xs) do x
        η = x + offset
        if η > ηH
            σ = (ξ * amath_exp(η)) * ia
            return inla_egp_logpdf(κ, xii, σ, 1.0 + (ξ * y) / σ)
        end
        zz = (ηH - η) / (ηH - ηL)
        ηe = ηH + ((ηL - ηH) * zz) / (1.0 + zz)
        c0, c1, c2 = inla_egp_c012(ηe, κ, ξ, ℓ.link.α, y)
        z = η - ηe
        return fma(z, fma(0.5 * c2, z, c1), c0)
    end
end
loglik(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, y::Real, η::Float64, θ, aux, numerics::INLACompat) =
    only(loglik_batch(ℓ, y, 0.0, (η,), θ, aux, numerics))

function likelihood_cdf(ℓ::Likelihood{ExtendedGeneralizedParetoFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    ξ, κ, a = inla_egp_parameters(ℓ, θ)
    σ = (ξ * amath_exp(η)) * (1.0 / a)
    z = 1.0 + (ξ * Float64(y)) / σ
    z <= 0 && return 1.0                           # beyond the support (R-INLA: NaN)
    return amath_pow(1.0 - amath_pow(z, -1.0 / ξ), κ)
end

# The coefficients (c₀, c₁, c₂) of R-INLA's second-order expansion of the egp
# log-likelihood at η (egp-c012.h, Maple-generated), in its build's
# arithmetic: libamath's exp, log, log1p and pow, and GCC's fused
# multiply-adds (the first product of a sum or difference fused).
function inla_egp_c012(eta::Float64, kappa::Float64, xi::Float64, alpha::Float64, y::Float64)
    eeta = amath_exp(eta)
    t1 = amath_log(kappa)
    t3 = eeta
    t7 = amath_pow(alpha, (1.0 / kappa))
    t9 = amath_pow((1.0 - t7), (-xi))
    t10 = (t9 - 1.0)
    t12 = fma((y / t3), t10, 1.0)
    t13 = (1.0 / xi)
    t14 = amath_pow(t12, (-t13))
    t16 = amath_log1p((-t14))
    t21 = amath_log(((xi * t3) / t10))
    t23 = amath_log(t12)
    t25 = fma(t23, ((-t13) - 1.0), (fma((kappa - 1.0), t16, t1) - t21))
    c0 = t25
    t1 = (y * kappa)
    t3 = amath_pow(alpha, (1.0 / kappa))
    t4 = (1.0 - t3)
    t5 = amath_pow(t4, xi)
    t7 = (1.0 / eeta)
    t8 = eeta
    t9 = amath_pow(t4, (-xi))
    t13 = (1.0 / xi)
    t14 = amath_pow((t7 * (fma(y, t9, t8) - y)), t13)
    t16 = (t8 * t5)
    t20 = (t14 * y)
    t31 = ((((-fma(t20, t5, (fma(-((xi * t8)), t5, fma((xi * t14), t16, fma(-(t1), t5, t1))) - t20))) * t13) / (t14 - 1.0)) / fma(-(y), t5, (t16 + y)))
    c1 = t31
    t1 = (xi * xi)
    t3 = (1.0 / eeta)
    t4 = eeta
    t5 = (1.0 / kappa)
    t6 = amath_pow(alpha, t5)
    t7 = (1.0 - t6)
    t8 = amath_pow(t7, (-xi))
    t11 = (t3 * (fma(y, t8, t4) - y))
    t12 = (1.0 / xi)
    t13 = amath_pow(t11, t12)
    t14 = (t13 - 1.0)
    t15 = (t14 * t14)
    t19 = amath_pow(t7, xi)
    t20 = (t4 * t19)
    t22 = fma(-(y), t19, (t20 + y))
    t23 = (t22 * t22)
    t29 = amath_pow(alpha, (2.0 * t5))
    t32 = amath_pow(alpha, (3.0 * t5))
    t34 = amath_pow((fma(3.0, t29, fma(-(3.0), t6, 1.0)) - t32), xi)
    t35 = (t34 * xi)
    t37 = amath_exp((2.0 * eta))
    t38 = (kappa * t37)
    t42 = amath_pow((fma(-(2.0), t6, 1.0) + t29), xi)
    t43 = (t13 * t42)
    t44 = (xi * t37)
    t47 = amath_pow(t11, (3.0 * t12))
    t48 = (t47 * t42)
    t50 = (t1 * t37)
    t53 = amath_pow(t11, (2.0 * t12))
    t54 = (t53 * t34)
    t57 = (t53 * t42)
    t66 = (t13 * t34)
    t69 = (t47 * t34)
    t73 = (t42 * xi)
    t75 = (t53 * t19)
    t76 = (y * y)
    t77 = (t76 * kappa)
    t80 = (y * t4)
    t82 = (t1 * t19)
    t89 = fma((t20 * y), t13, fma(((3.0 * t77) * t13), t19, fma(-(t82), t80, fma(-(t75), t80, fma(-((3.0 * t75)), t77, fma(-(t73), t38, fma(-(t66), t44, fma(-(t69), t50, fma(-(t69), t44, fma(-((3.0 * t66)), t50, fma((3.0 * t43), t50, fma(-((3.0 * t57)), t50, fma((2.0 * t54), t44, fma(-((2.0 * t57)), t44, fma((3.0 * t54), t50, fma(t48, t50, fma(t48, t44, fma(t35, t38, (t43 * t44)))))))))))))))))))
    t102 = (t34 * t1)
    t104 = (t42 * t1)
    t108 = (xi * kappa)
    t109 = (t108 * t4)
    t123 = ((t13 * t4) * t19)
    t128 = (t53 * t76)
    t132 = fma(-(t104), t37, fma(t102, t37, fma(t76, t13, (fma(-((t75 * y)), t109, fma((((2.0 * y) * xi) * kappa), t123, fma(-(((4.0 * t43) * y)), t109, fma(((2.0 * t57) * y), t109, fma(-((t54 * y)), t109, fma(((2.0 * t66) * y), t109, fma((2.0 * t104), t80, fma(-(t102), t80, fma(-(t54), t80, fma(-(t54), t77, fma(-((3.0 * t43)), t77, fma(-((2.0 * t43)), t80, fma((3.0 * t57), t77, fma((2.0 * t57), t80, fma(t66, t80, (t66 * t77)))))))))))))))) - t128))))
    t149 = (t108 * t37)
    t156 = (t47 * t19)
    t158 = ((xi * t4) * y)
    t161 = ((t1 * t4) * y)
    t163 = (y * kappa)
    t164 = (t163 * t4)
    t171 = (t80 * t13)
    t173 = fma((xi * t19), t171, fma(-((3.0 * t75)), t161, fma(-((2.0 * t75)), t158, fma(t75, t164, fma(t156, t161, fma(t156, t158, fma(-(t57), t149, fma(-((2.0 * t66)), t149, fma((2.0 * t43), t149, fma(t54, t149, fma(-((t108 * t20)), y, fma(-(t66), t76, fma(t54, t76, fma(-((3.0 * t57)), t76, fma((3.0 * t43), t76, fma(-(t77), t13, fma(-(((3.0 * t19) * t76)), t13, fma(t128, kappa, ((3.0 * t75) * t76)))))))))))))))))))
    t207 = fma(-(t163), t123, fma((2.0 * t73), t164, fma(-(t35), t164, fma((3.0 * t66), t161, fma(-((6.0 * t43)), t161, fma(-((2.0 * t43)), t158, fma(-((2.0 * t48)), t161, fma(-((2.0 * t48)), t158, fma((2.0 * t43), t164, fma(-((2.0 * t57)), t164, fma((6.0 * t57), t161, fma((4.0 * t57), t158, fma(t54, t164, fma(-((3.0 * t54)), t161, fma(-((2.0 * t54)), t158, fma(t66, t158, fma(t69, t158, fma(t69, t161, fma((3.0 * t82), t171, -((t66 * t164)))))))))))))))))))))
    t212 = ((((((((-1.0) / t1) / t15) / t14) / t23) / t22) * y) * (((t89 + t132) + t173) + t207))
    c2 = t212

    return c0, c1, c2
end
