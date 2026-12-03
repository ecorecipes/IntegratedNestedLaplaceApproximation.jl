# The standard normal distribution function as R-INLA's reference build
# evaluates it, for INLACompat: Φ from libamath's erf (GMRFLib_cdfnorm),
# log Φ with R-INLA's asymptotic tails (GMRFLib_log_cdfnorm and
# inla_logcdf_normal), Φ through them (inla_cdf_normal), and GSL's normal
# density. The arithmetic is the build's (disassembled), with libamath's
# exp, log and pow and GSL's exp from the C library; dual numbers go through
# Julia's functions (amath.jl). Docs: docs/src/guide/numerics.md.

"""
    gmrflib_cdfnorm(x)

R-INLA's `Φ(x)` (`GMRFLib_cdfnorm`): `(1 + erf(x/√2))/2` with libamath's
erf ([`amath_erf`](@ref)).
"""
gmrflib_cdfnorm(x::Real) = (amath_erf(0.7071067811865476 * x) + 1.0) * 0.5

"""
    gmrflib_log_cdfnorm(z)

R-INLA's `log Φ(z)` (`GMRFLib_log_cdfnorm`), for the binomial's probit
link: `log Φ(z)` for `|z| < 8`, `-φ(z)/z` (with `φ(z) = e^{-z²/2}/√(2π)`)
for `8 ≤ z ≤ 37`, 0 beyond, and `-z²/2` for `z ≤ -8`.
"""
function gmrflib_log_cdfnorm(z::Real)
    abs(z) < 8.0 && return amath_log(gmrflib_cdfnorm(z))
    z > 0.0 || return (z * z) * -0.5
    z > 37.0 && return 0.0
    return ((-0.7978845608028654 / z) / amath_exp((z * z) * 0.5)) * 0.5
end

"""
    inla_logcdf_normal(x)

R-INLA's `log Φ(x)` (`inla_logcdf_normal`): `log Φ(x)` for `|x| ≤ 7`, and
beyond the first terms of the asymptotic expansions of `log Φ(x)` in
`1/x` and `e^{-x²/2}` (`x > 7`) or of `log Φ(-x)` for large `x` (`x < -7`).
"""
function inla_logcdf_normal(x::Real)
    abs(x) <= 7.0 && return amath_log(gmrflib_cdfnorm(x))
    if x > 7.0
        t4, t31 = 0.7978845608028654, 0.3183098861837907       # √2/√π and 1/π
        t8 = x * x
        t9, t13 = x * t8, t8 * t8
        t27 = amath_exp(t8)
        s = fma((-1.0 / x) * t4, 0.5, ((1.0 / t9) * t4) * 0.5)
        s = fma(-((1.5 / t13) / x), t4, s)
        s = fma((7.5 / t13) / t9, t4, s)
        u = fma((-1.0 / t8) * t31, 0.25, ((1.0 / t13) * t31) * 0.5)
        u = fma(-((1.75 / t13) / t8), t31, u)
        return fma(1.0 / sqrt(t27), s, u * (1.0 / t27))
    end
    xx = -x
    p4 = amath_pow(x, 4.0)                                   # (-x)⁴ and (-x)⁶ as x⁴ and x⁶
    lxx = amath_log(xx)
    s = fma(lxx + lxx, p4, fma(p4, 1.1447298858494002, fma(p4, 0.6931471805599453, amath_pow(x, 6.0)))) - 5.0
    return (-fma(xx + xx, xx, s) * amath_pow(x, -4.0)) * 0.5
end

"""
    inla_cdf_normal(x)

R-INLA's `Φ(x)` (`inla_cdf_normal`): [`gmrflib_cdfnorm`](@ref) for
`|x| < 7`, the exponential of [`inla_logcdf_normal`](@ref) beyond.
"""
inla_cdf_normal(x::Real) = abs(x) < 7.0 ? gmrflib_cdfnorm(x) : amath_exp(inla_logcdf_normal(x))

# GSL's standard normal density (gsl_ran_ugaussian_pdf), with the C
# library's exp: R-INLA's derivative of the probit link's inverse.
gsl_ugaussian_pdf(x::Float64) = libm_exp((x * x) * -0.5) * 0.3989422804014327
