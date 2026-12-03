# R-INLA's loglikelihood_bgev in its GEV branch (y >= mix_b), as compiled in
# the reference build: libamath's pow, log and log1p, no fused operations.
# At the worst stencil of family_bgev (configuration 16, observation 20) it
# gives R-INLA's five log-likelihood values bit for bit (the LL lines of the
# instrumented build). `spread` and `xi` are R-INLA's (they appear in the LL
# lines); q_spread = 0.25 and q_mix = (0.1, 0.2) are control.bgev's defaults.
using IntegratedNestedLaplaceApproximation: amath_log, amath_pow, amath_log1p
function rinla_bgev_gev(y, location, spread, xi; q_location = 0.5, q_spread = 0.25)
    d = (amath_pow(-amath_log1p(-q_spread / 2), -xi) - amath_pow(-amath_log(q_spread / 2), -xi)) / xi
    sigma = spread / d
    mu = location - sigma * ((amath_pow(-amath_log(q_location), -xi) - 1) / xi)
    z = (y - mu) / sigma
    t1 = amath_pow(1 + xi * z, -1 / xi)
    return -t1 + amath_log(amath_pow(1 + xi * z, -1 / xi - 1)) - amath_log(sigma)
end
# The same with log1p(ξz) for 1 + ξz: no amplification of the rounding of
# 1 + ξz by the power -1/ξ - 1 (constant error, no jitter between abscissae).
function accurate_bgev_gev(y, location, spread, xi; q_location = 0.5, q_spread = 0.25)
    d = (amath_pow(-amath_log1p(-q_spread / 2), -xi) - amath_pow(-amath_log(q_spread / 2), -xi)) / xi
    sigma = spread / d
    mu = location - sigma * ((amath_pow(-amath_log(q_location), -xi) - 1) / xi)
    z = (y - mu) / sigma
    l = log1p(xi * z)
    return -exp(-l / xi) + (-1 / xi - 1) * l - amath_log(sigma)
end
