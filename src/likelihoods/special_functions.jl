# Special functions for generic number types, so that log-likelihoods built on
# them differentiate by ForwardDiff (Distributions.jl's beta, Student-t and
# gamma CDFs and quantiles are for Float64 only), and R-INLA's fast normal CDF
# and log Γ. Docs: docs/src/guide/numerics.md.

# log(1 - eˣ) for x ≤ 0: LogExpFunctions' log1mexp, whose values it gives,
# but differentiated through its two branches. Its derivative rule,
# -1/expm1(-x), overflows for x < -709.78, and a second derivative by nested
# dual numbers then divides infinities (NaN) where it should vanish, as in
# the far tails of interval-censored survival times or the cloglog link.
log1mexp(x::Real) = x < -LOG_TWO ? log1p(-exp(x)) : log(-expm1(x))

# The logistic function 1/(1 + e⁻ˣ): LogExpFunctions' logistic, whose values it
# gives, with the derivative of dual numbers in two analytic branches,
# e⁻ˣ/(1 + e⁻ˣ)² for x ≥ 0 and eˣ/(1 + eˣ)² otherwise, which are the same
# function. DiffRules' rule, e^-|x|/(1 + e^-|x|)², goes through `abs`, whose
# branch the levels of nested dual numbers can take differently at x = ±0
# (ForwardDiff's `signbit` of a dual number breaks a tie on its partials): the
# third derivative of the logit link then had the wrong sign at η = -0.
logistic(x::Real) = LogExpFunctions.logistic(x)
function logistic(d::ForwardDiff.Dual{T}) where {T}
    x = ForwardDiff.value(d)
    e = x >= 0 ? exp(-x) : exp(x)
    return ForwardDiff.Dual{T}(logistic(x), e / (1 + e)^2 * ForwardDiff.partials(d))
end

"""
    log_incomplete_beta(a, b, x)

`(log I, log(1 - I))` for the regularised incomplete beta function
`I = I_x(a, b)`: the continued fraction of `I_x(a, b)`
([`incomplete_beta_fraction`](@ref)) when `x < (a + 1)/(a + b + 2)`,
otherwise that of `I_{1-x}(b, a) = 1 - I`, so that the fraction converges
fast and the smaller tail keeps full precision.
Written for any number type, like [`log_incomplete_gamma`](@ref); the
iterations run a few terms past convergence so that derivatives converge too.
"""
function log_incomplete_beta(a, b, x)
    T = promote_type(typeof(a), typeof(b), typeof(x))
    x <= 0 && return (T(-Inf), zero(T))
    x >= 1 && return (zero(T), T(-Inf))
    lbeta = loggamma(a) + loggamma(b) - loggamma(a + b)
    if primal(x) < (primal(a) + 1) / (primal(a) + primal(b) + 2)
        logI = a * log(x) + b * log1p(-x) - lbeta - log(a) + log(incomplete_beta_fraction(a, b, x))
        return (logI, log1mexp(logI))
    end
    logJ = b * log1p(-x) + a * log(x) - lbeta - log(b) + log(incomplete_beta_fraction(b, a, 1 - x))
    return (log1mexp(logJ), logJ)
end

"""
    student_probabilities(ν, t)

`(P(T ≤ t), P(T > t))` for a Student-t `T` with `ν` degrees of freedom:
Distributions.jl's for plain numbers (R-INLA's robit link takes Rmath's
`pt`), otherwise the incomplete beta function,
`P(|T| > |t|) = I_{ν/(ν + t²)}(ν/2, 1/2)`.
"""
student_probabilities(ν::Float64, t::Float64) = (cdf(TDist(ν), t), ccdf(TDist(ν), t))
function student_probabilities(ν, t::Real)
    logtail, _ = log_incomplete_beta(ν / 2, one(ν) / 2, ν / (ν + t^2))
    half_tail = exp(logtail) / 2                     # P(T > |t|)
    return primal(t) > 0 ? (1 - half_tail, half_tail) : (half_tail, 1 - half_tail)
end
# In t the derivative is the density (the |t| form above has none at t = 0).
function student_probabilities(ν, t::ForwardDiff.Dual)
    t₀ = ForwardDiff.value(t)
    p, q = student_probabilities(ν, t₀)
    dp = student_pdf(ν, t₀) * (t - t₀)
    return (p + dp, q - dp)
end

student_pdf(ν, t) = exp(loggamma((ν + 1) / 2) - loggamma(ν / 2) - log(ν * π) / 2 - (ν + 1) / 2 * log1p(t^2 / ν))

"""
    refine_root(G, dG, x0, T)

The root of `G` near `x0`, a root computed in plain floating point, carried
to the number type `T` of `G`'s parameters by three Newton steps. When `T` is
a ForwardDiff dual type the steps give the derivatives of the root by the
implicit function theorem (each step doubles the number of correct orders).
"""
refine_root(G, dG, x0::Float64, ::Type{Float64}) = x0
function refine_root(G, dG, x0::Float64, ::Type{T}) where {T}
    x = T(x0)
    for _ in 1:3
        x -= G(x) / dG(x)
    end
    return x
end

"""
    gamma_quantile(a, p; upper = false)

The `p`-quantile of the Gamma(`a`, 1) distribution (the upper `p`-quantile
with `upper = true`), from Distributions.jl's quantile (SpecialFunctions'
inverse of the incomplete gamma function) and, for dual numbers, Newton
steps on the generic [`log_incomplete_gamma`](@ref). For `a ≥ 10⁶`, where
those steps lose the derivatives and the inverse fails beyond `10²⁹`, it is
the Cornish–Fisher expansion
`a + z√a + (z² - 1)/3 + (z³ - 7z)/(36√a) - (3z⁴ + 7z² - 16)/(810a)` in the
normal quantile `z`, whose relative error is `O(a^(-5/2))`.
"""
function gamma_quantile(a, p::Real; upper::Bool = false)
    a0 = primal(a)
    if a0 >= 1.0e6
        z = upper ? cquantile(Normal(), p) : quantile(Normal(), p)
        r = sqrt(a)
        return a + z * r + (z^2 - 1) / 3 + (z^3 - 7z) / (36r) - (3z^4 + 7z^2 - 16) / (810a)
    end
    x0 = upper ? cquantile(Gamma(a0), p) : quantile(Gamma(a0), p)
    logp = log(p)
    G(x) = (lP = log_incomplete_gamma(a, x); (upper ? lP[2] : lP[1]) - logp)
    # d/dx log P = f/P, d/dx log Q = -f/Q, f the density.
    function dG(x)
        logf = (a - 1) * log(x) - x - loggamma(a)
        lP = log_incomplete_gamma(a, x)
        return upper ? -exp(logf - lP[2]) : exp(logf - lP[1])
    end
    return refine_root(G, dG, x0, typeof(a * one(p)))
end

"""
    beta_quantile(a, b, p; upper = false)

The `p`-quantile of the Beta(`a`, `b`) distribution (upper with
`upper = true`), from Distributions.jl's quantile (SpecialFunctions' inverse
of the incomplete beta function) and, for dual numbers, Newton steps on
[`log_incomplete_beta`](@ref).
"""
function beta_quantile(a, b, p::Real; upper::Bool = false)
    x0 = upper ? cquantile(Beta(primal(a), primal(b)), p) : quantile(Beta(primal(a), primal(b)), p)
    logp = log(p)
    G(x) = (lI = log_incomplete_beta(a, b, x); (upper ? lI[2] : lI[1]) - logp)
    function dG(x)
        logf = (a - 1) * log(x) + (b - 1) * log1p(-x) - (loggamma(a) + loggamma(b) - loggamma(a + b))
        lI = log_incomplete_beta(a, b, x)
        return upper ? -exp(logf - lI[2]) : exp(logf - lI[1])
    end
    return refine_root(G, dG, x0, promote_type(typeof(a), typeof(b)))
end

"""
    inla_logcdf_normal_fast(x)

R-INLA's approximation of `log Φ(x)` (`inla_logcdf_normal_fast`): the log of
`½ + ½√(1 - exp(-√(π/8) x²))` (mirrored for `x < 0`) for `|x| < 7`, and
`-¼ exp(-√(π/8) x²)` above, `log ¼ - √(π/8) x²` below. Its error in `Φ` is
up to 2·10⁻³, and below `x = -7` it is wrong by several nats; R-INLA uses it
in the skew-normal log-likelihoods. At exactly `x = 7` R-INLA takes the
lower tail's formula (-32.09), a bug; here the upper tail's.
"""
function inla_logcdf_normal_fast(x)
    c = 0.6266570686577502
    if abs(x) < 7
        h = 0.5 * sqrt(-expm1(-c * x^2))
        return log(x > 0 ? 0.5 + h : 1 - (0.5 + h))
    end
    return x > 0 ? -0.25 * exp(-c * x^2) : -1.386294361119891 - c * x^2
end
# As R-INLA's build computes it: the log of its fast Φ (libamath), and the
# tails with its fused product.
function inla_logcdf_normal_fast(x::Float64)
    abs(x) < 7.0 && return amath_log(inla_cdf_normal_fast(x))
    x > 0.0 && return -0.25 * amath_exp((x * x) * -0.6266570686577502)
    return fma(-(x * x), 0.6266570686577502, -1.386294361119891)
end

"""
    inla_lgamma_fast(x)

R-INLA's `log Γ(x)` (`LGAMMAfn`, `inla_lgamma_fast` in
inlaprog/src/fast-math/special-functions.c), for [`INLACompat`](@ref):
Lanczos' approximation with `g = 5` and seven coefficients (Numerical
Recipes' `gammln`), accurate to about 10⁻¹² relative, in the arithmetic of
R-INLA's build, which compiles this file with reassociation: `t = x + 5.5`,
the series summed in two lanes (the terms in `x + 1, 3, 5` and in
`x + 2, 4, 6`) before the leading coefficient, and
`(x + ½) log t + (log(2.5066… s/x) - t)` fused, with libamath's logarithm;
the C library's `lgamma` for `x ≤ 0`.
"""
function inla_lgamma_fast(x::Float64)
    x <= 0.0 && return libm_lgamma(x)
    t = x + 5.5
    odd = 0.0012086509738661786 / (x + 5.0) + (76.18009172947146 / (x + 1.0) + 24.01409824083091 / (x + 3.0))
    even = -5.395239384953128e-6 / (x + 6.0) + (-86.50532032941676 / (x + 2.0) + -1.2317395724501554 / (x + 4.0))
    s = (odd + even) + 1.0000000001900148240
    return fma(x + 0.5, amath_log(t), amath_log(2.5066282746310005 * s / x) - t)
end

"""
    inla_lngamma(x)

R-INLA's `my_gsl_sf_lngamma(x)` (inlaprog/src/my.c), for
[`INLACompat`](@ref): `log (x - 1)!` from its table of log-factorials
([`inla_lnfact`](@ref)) when `x` is an integer, otherwise
[`inla_lgamma_fast`](@ref).
"""
inla_lngamma(x::Float64) = isinteger(x) && x >= 1 ? inla_lnfact(unsafe_trunc(Int, x) - 1) : inla_lgamma_fast(x)
