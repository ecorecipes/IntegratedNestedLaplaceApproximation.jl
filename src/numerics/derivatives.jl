"""
    DerivativeMethod

How derivatives of log-likelihoods with respect to the linear predictor are
computed. The three methods are interchangeable:

* [`AnalyticDerivatives`](@ref): hand-written formulas (derived with
  Symbolics.jl, see `dev/derivatives`), the fastest. Families without them
  fall back to automatic differentiation.
* [`AutomaticDerivatives`](@ref): any automatic-differentiation backend
  supported by DifferentiationInterface.jl.
* [`FiniteDifferenceDerivatives`](@ref): R-INLA's 5-point stencil.
"""
abstract type DerivativeMethod end

"""
    AnalyticDerivatives(; fallback = AutoForwardDiff())

Hand-written derivatives where a family provides them (see
[`analytic_derivatives`](@ref)), otherwise automatic differentiation with
the `fallback` backend.
"""
struct AnalyticDerivatives{B <: AbstractADType} <: DerivativeMethod
    fallback::B
end
AnalyticDerivatives(; fallback::AbstractADType = AutoForwardDiff()) = AnalyticDerivatives(fallback)

"""
    AutomaticDerivatives(backend = AutoForwardDiff())

Automatic differentiation through DifferentiationInterface.jl with `backend`.
"""
struct AutomaticDerivatives{B <: AbstractADType} <: DerivativeMethod
    backend::B
end
AutomaticDerivatives() = AutomaticDerivatives(AutoForwardDiff())

"""
    FiniteDifferenceDerivatives(step = INLA_DEFAULT_STEP)

R-INLA's 5-point finite differences with the given step (see
[`inla_stencil_derivatives`](@ref)), or its 7-point ones (`stencil`, as
`control.inla`'s `stencil = 7` sets them). Under [`INLACompat`](@ref) the
stencil evaluates R-INLA's approximate log-likelihoods where a family has
them (its `numerics` field; see [`loglik`](@ref)).
"""
struct FiniteDifferenceDerivatives{N} <: DerivativeMethod
    step::Float64
    numerics::N
    stencil::Int
end
FiniteDifferenceDerivatives(step::Real) = FiniteDifferenceDerivatives(Float64(step), nothing)
FiniteDifferenceDerivatives(step::Real, numerics) = FiniteDifferenceDerivatives(Float64(step), numerics, 5)

"""
    INLA_STEP_SCALE

`DBL_EPSILON / 2.220446049e-16`, the factor R-INLA applies to its default
finite-difference steps.
"""
const INLA_STEP_SCALE = eps(Float64) / 2.220446049e-16

"""
    INLA_DEFAULT_STEP

The default step of R-INLA's 5-point stencil, `INLA_STEP_SCALE * 1e-3`
(1.000000000112731e-3), with the fork's fix 136
(`fix/136-likelihood-derivative-step-rounding-noise`; the official program
takes `1e-4`, whose rounding is noise in the curvatures of overdispersed
counts in the thousands). Models whose likelihoods are all Gaussian with the
identity link use a step of 1 instead (exact for quadratics).
"""
const INLA_DEFAULT_STEP = INLA_STEP_SCALE * 1.0e-3

"""
    inla_stencil_derivatives(f, x0, h; batch = false, stencil = 5)

R-INLA's 5-point finite differences of `f` at `x0`
(`GMRFLib_2order_approx_core`), returning `(f(x0), f′, f″)`. The abscissae
are `(x0 - 2h) + j·h` for `j = 0, …, 4` (the centre is recomputed, not
copied), and the weights and accumulation order are R-INLA's, with the fused
multiply-adds of its compiled code. With `batch = true`, `f` takes the
vector of the five abscissae, as R-INLA's likelihoods do. With
`stencil = 7`, R-INLA's 7-point differences, on `(x0 - 3h) + j·h` for
`j = 0, …, 6`.
"""
function inla_stencil_derivatives(f, x0::Real, h::Real; batch::Bool = false, stencil::Integer = 5)
    stencil == 7 && return inla_seven_point_derivatives(f, x0, h, batch)
    x00 = x0 - 2 * h
    xs = [fma(j, h, x00) for j in 0.0:4.0]
    f₋₂, f₋₁, f₀, f₁, f₂ = batch ? f(xs) : map(f, xs)
    df = (2.0 / 3.0) * (f₁ - f₋₁)
    df = fma(-1.0 / 12.0, f₂ - f₋₂, df)
    ddf = f₀ * -2.5
    ddf = fma(4.0 / 3.0, f₁ + f₋₁, ddf)
    ddf = fma(-1.0 / 12.0, f₂ + f₋₂, ddf)
    istep = 1.0 / h
    return (f₀, df * istep, ddf * (istep * istep))
end

# The weights of R-INLA's 7-point stencil as its source writes them
# (blockupdate.c): f′ from the differences fⱼ - f₋ⱼ, f″ from f₀ and the
# sums fⱼ + f₋ⱼ, j = 1, 2, 3.
const STENCIL7_FIRST = (0.75, -0.15, 0.01666666666666667)
const STENCIL7_SECOND = (-2.722222222222222, 1.5, -0.15, 0.01111111111111111)

function inla_seven_point_derivatives(f, x0::Real, h::Real, batch::Bool)
    x00 = fma(-3.0, h, x0)
    xs = [fma(j, h, x00) for j in 0.0:6.0]
    fs = batch ? f(xs) : map(f, xs)
    f₀ = fs[4]
    df = 0.0
    ddf = f₀ * STENCIL7_SECOND[1]
    for j in 1:3
        df = fma(STENCIL7_FIRST[j], fs[4 + j] - fs[4 - j], df)
        ddf = fma(STENCIL7_SECOND[j + 1], fs[4 + j] + fs[4 - j], ddf)
    end
    istep = 1.0 / h
    return (f₀, df * istep, ddf * (istep * istep))
end

"""
    inla_three_point_derivatives(f, x0)

R-INLA's 3-point finite differences of `f` at `x0` with step `10⁻⁴`
(`GMRFLib_2order_approx_core` with `stencil = 3`, used for initial values),
returning `(f(x0), f′, f″)`.
"""
function inla_three_point_derivatives(f, x0::Real)
    h = 1.0e-4
    f₋₁, f₀, f₁ = f(x0 - h), f(x0), f(x0 + h)
    istep = 1.0 / h
    return (f₀, 0.5 * (f₁ - f₋₁) * istep, (f₋₁ - 2.0 * f₀ + f₁) * (istep * istep))
end

"""
    taylor_coefficients(f0, f′, f″, x0, d; cmin = -Inf)

Coefficients `(a, b, c)` of the expansion `d·f(x) ≈ a + b x - ½ c x²` around
`x0` (`GMRFLib_2order_approx`). The curvature is first clamped to
`f″ ≤ -cmin`. If `f″` is not finite the term is "rescued" as `a = b = 0`,
`c = d`, as in R-INLA. [`inla_taylor_coefficients`](@ref) rounds as R-INLA
does.
"""
function taylor_coefficients(f0::Real, df::Real, ddf::Real, x0::Real, d::Real; cmin::Real = -Inf)
    isfinite(ddf) || return (0.0, 0.0, Float64(d))
    ddf = min(-cmin, ddf)
    a = f0 + x0 * (-df + 0.5 * x0 * ddf)
    b = df + x0 * -ddf
    c = -ddf
    if d != 1
        a *= d
        b *= d
        c *= d
    end
    return (a, b, c)
end

"""
    inla_taylor_coefficients(f0, f′, f″, x0, d; cmin = -Inf)

[`taylor_coefficients`](@ref) with the fused multiply-adds of R-INLA's
compiled `GMRFLib_2order_approx`.
"""
function inla_taylor_coefficients(f0::Real, df::Real, ddf::Real, x0::Real, d::Real; cmin::Real = -Inf)
    isfinite(ddf) || return (0.0, 0.0, Float64(d))
    ddf = min(-cmin, ddf)
    a = fma(x0, fma(0.5 * x0, ddf, -df), f0)
    b = fma(x0, -ddf, df)
    c = -ddf
    if d != 1
        a *= d
        b *= d
        c *= d
    end
    return (a, b, c)
end

FiniteDifferenceDerivatives() = FiniteDifferenceDerivatives(INLA_DEFAULT_STEP)
FiniteDifferenceDerivatives(method::FiniteDifferenceDerivatives, step::Real) =
    FiniteDifferenceDerivatives(Float64(step), method.numerics, method.stencil)
