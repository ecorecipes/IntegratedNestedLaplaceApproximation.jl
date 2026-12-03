# Small R-INLA helpers of its R code: inla.link.invqpoisson
# (rinla/R/link-functions.R).

"""
    link_invqpoisson(η; quantile = 0.5, numerics = ExactNumerics())

R-INLA's `inla.link.invqpoisson`: the Poisson mean `λ` that a linear
predictor `η` stands for under the quantile link of level `quantile`: the
upper `quantile`-quantile of Gamma(`e^η + 1`, 1), by which
R-INLA inverts the Poisson's `quantile`-quantile (as the Poisson likelihoods
with a [`QuantileLink`](@ref) do). Under [`INLACompat`](@ref) R's
arithmetic, `qgamma(1 - quantile, exp(η) + 1)`: the C library's `exp` and
R's `qgamma`.
"""
function link_invqpoisson(η::Real; quantile::Real = 0.5, numerics::Numerics = ExactNumerics())
    0 < quantile < 1 || throw(ArgumentError("`quantile` must be in (0, 1)"))
    numerics isa INLACompat || return gamma_quantile(exp(η) + 1, quantile; upper = true)
    return with_numerics(numerics) do
        rmath_call(:qgamma, 1.0 - Float64(quantile), libm_exp(Float64(η)) + 1.0, 1.0, true, false)
    end
end
