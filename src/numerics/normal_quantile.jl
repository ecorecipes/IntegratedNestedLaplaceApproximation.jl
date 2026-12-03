# The standard normal quantile function by Wichura's algorithm AS 241
# (Wichura 1988, Applied Statistics 37, 477–484: PPND16, for about 16
# significant digits), written from the paper: rational functions of degree
# 7/7 in r = 0.180625 - q² for |q| ≤ 0.425, q = p - ½, and otherwise in
# s - 1.6 for s = √(-log min(p, 1 - p)) ≤ 5 and in s - 5 beyond, with the
# paper's coefficients. Each polynomial is evaluated by Horner's rule with
# fused multiply-adds, as R-INLA's build of GSL (which implements the same
# algorithm, `gsl_cdf_ugaussian_Pinv`) rounds it. It replaced the port of
# GSL's code (INLACompatGPL.jl/notes/INVENTORY.md), with which it agreed bit for bit, for
# ExactNumerics and as INLACompat's fallback without INLACompatGPL.

# Wichura's coefficients, in increasing powers: numerator, denominator.
const PPND16_CENTRAL = ((3.387132872796366608, 1.3314166789178437745e2, 1.9715909503065514427e3,
                         1.3731693765509461125e4, 4.5921953931549871457e4, 6.7265770927008700853e4,
                         3.3430575583588128105e4, 2.5090809287301226727e3),
                        (1.0, 4.2313330701600911252e1, 6.8718700749205790830e2, 5.3941960214247511077e3,
                         2.1213794301586595867e4, 3.9307895800092710610e4, 2.8729085735721942674e4,
                         5.2264952788528545610e3))
const PPND16_INTERMEDIATE = ((1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550,
                              3.64784832476320460504, 1.27045825245236838258, 2.41780725177450611770e-1,
                              2.27238449892691845833e-2, 7.74545014278341407640e-4),
                             (1.0, 2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1,
                              1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4,
                              1.05075007164441684324e-9))
const PPND16_TAIL = ((6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580,
                      2.96560571828504891230e-1, 2.65321895265761230930e-2, 1.24266094738807843860e-3,
                      2.71155556874348757815e-5, 2.01033439929228813265e-7),
                     (1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
                      7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7,
                      2.04426310338993978564e-15))

# Σ cᵢ xⁱ⁻¹ by Horner's rule, each step one fused multiply-add.
function fused_polynomial(c::NTuple{N, Float64}, x::Float64) where {N}
    s = c[N]
    for i in (N - 1):-1:1
        s = fma(s, x, c[i])
    end
    return s
end

rational_ppnd16((numerator, denominator), x::Float64) = fused_polynomial(numerator, x) / fused_polynomial(denominator, x)

"""
    normal_quantile(p)

`Φ⁻¹(p)`, the standard normal quantile, by Wichura's AS 241 (PPND16), with
`Φ⁻¹(0) = -Inf` and `Φ⁻¹(1) = Inf`; NaN outside [0, 1].
"""
function normal_quantile(p::Float64)
    0.0 <= p <= 1.0 || return NaN
    q = p - 0.5
    abs(q) <= 0.425 && return q * rational_ppnd16(PPND16_CENTRAL, fma(-q, q, 0.180625))
    tail = q < 0.0 ? p : 1.0 - p
    tail == 0.0 && return q < 0.0 ? -Inf : Inf
    s = sqrt(-log(tail))
    x = s <= 5.0 ? rational_ppnd16(PPND16_INTERMEDIATE, s - 1.6) : rational_ppnd16(PPND16_TAIL, s - 5.0)
    return q < 0.0 ? -x : x
end
