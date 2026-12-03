# R-INLA's arithmetic for zeroinflatedbetabinomial0
# (loglikelihood_zeroinflated_betabinomial0, its log B(a, b) by inla_lbeta_m,
# i.e. LGAMMAfn_m), redefining the package's INLACompat log-likelihood in
# this session only. It gives R-INLA's log-likelihood values bit for bit, and
# INLACompat's stencil derivatives then equal ll_info at every configuration
# of both the old and the new golden.
using IntegratedNestedLaplaceApproximation: amath_log1p, amath_exp, inla_lnfact, inla_lgamma_fast_m, inla_probability_forward,
    rinla_inverse_link, Likelihood, HurdleFamily, BetaBinomialFamily
const ZIBB_ORDER = Ref((1, 2))     # positions of (rho, pzero) in the family's θ
function rinla_zibb0(ℓ, y, η, θ, aux)
    n, yi = Int(aux.Ntrials), Int(y)
    rho = inla_probability_forward(Float64(θ[ZIBB_ORDER[][1]]))
    pzero = inla_probability_forward(Float64(θ[ZIBB_ORDER[][2]]))
    yi == 0 && return amath_log1p(pzero - 1.0)
    normc = (inla_lnfact(n) - inla_lnfact(yi)) - inla_lnfact(n - yi)
    normc_zero = (inla_lnfact(n) - inla_lnfact(0)) - inla_lnfact(n)
    p = rinla_inverse_link(ℓ, η, θ, aux)
    a = (p * (1.0 - rho)) / rho
    b = ((fma(p, rho, -p) - rho) + 1.0) / rho
    lb(u, v) = (inla_lgamma_fast_m(u) + inla_lgamma_fast_m(v)) - inla_lgamma_fast_m(u + v)
    l0, l1, l2 = lb(0 + a, n + b), lb(a, b), lb(yi + a, Float64(n - yi) + b)
    prob_zero = amath_exp((normc_zero + l0) - l1)
    return (((amath_log1p(-pzero) + normc) + l2) - l1) - amath_log1p(-prob_zero)
end
@eval IntegratedNestedLaplaceApproximation loglik(ℓ::Likelihood{HurdleFamily{BetaBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    Main.rinla_zibb0(ℓ, y, η, θ, aux)
