# Tolerances of the family goldens without INLACompatGPL (the standalone run,
# INLA_TEST_GPL=false; `parity` in test/golden.jl). INLACompat then takes the
# package's MIT functions where R-INLA calls GSL and its Rmath (distribution
# functions and probabilities, quantiles, ψ, log K₁, Γ), which agree with
# R-INLA's to rounding, and its own θ optimiser, whose path to the mode
# differs from R-INLA's. Measured (2026-11-30) in fractions of |value| +
# posterior sd (as in summary_agrees), and absolutely for the marginal
# likelihoods, the fits' gaps are 1e-3 or less for most families, at most
# 6e-3 but for those below, whose posteriors are flatter (the largest gaps of
# the summaries and the marginal likelihoods in the comments): theirs are
# about three to five times those, the others' about ten times 6e-3.
const FAMILY_STANDALONE_FLAT = Dict(
    "tweedie" => 1.5,                  # 0.41, 0.21
    "sn" => 1.5,                       # 0.29, 0.41 (2026-12-07; its group effect's precision, 2e4 ± 9e3, is flat)
    "mix_mloggamma" => 1.0,            # 0.24, 0.15
    "egp" => 0.5,                      # 0.080, 0.12
    "weibullsurv_cure" => 0.5,         # 0.066, 0.049
    "iidlogitbeta_loga" => 0.3,        # 0.070
    "multiple_likelihoods" => 0.3,     # 0.062, 0.037
    "gamma_inverse" => 0.3,            # 0.060
    "stochvolln" => 0.3,               # 0.054
    "gaussianjw" => 0.2,               # 0.041, 0.019
    "0nbinomialS" => 0.1,              # 0.022, 0.010
    "bgev_covariates" => 0.1,          # 0.017, 0.018
    "stochvolnig" => 0.1,              # 0.010, 0.019
)
function family_standalone(name)
    t = get(FAMILY_STANDALONE_FLAT, name, 0.05)
    return (summary = t, hyper = t, mlik = t)
end
# The modes of the marginals (summary_agrees' `mode`): STANDALONE_FIT's, but
# stochvolnig's, whose hyperparameters' marginals are flat at the top (1.2
# measured).
family_standalone_mode(name) = name == "stochvolnig" ? 4.0 : STANDALONE_FIT.mode

# R-INLA's derivatives at its modes, five-point differences of log-likelihoods
# that differ in the last bits; and the criteria, from leave-one-out densities
# and distribution functions that do too.
const FAMILY_STANDALONE_DERIVATIVES = (gradient = 1e-9, hessian = 5e-4)
const FAMILY_STANDALONE_CRITERIA = (rtol = 1e-8, pit = 1e-10)
# The criteria of end-to-end fits (DIC and WAIC, CPO and PIT values,
# relative): at most 3.9e-3 measured.
const FAMILY_STANDALONE_FIT_CRITERIA = 0.05

# The derivatives at R-INLA's modes of the families in R-INLA's arithmetic:
# R-INLA's bit for bit with the companion.
function test_exact_derivatives(worst)
    t = parity((gradient = 0.0, hessian = 0.0), FAMILY_STANDALONE_DERIVATIVES)
    @test worst.gradient <= t.gradient
    @test worst.hessian <= t.hessian
end

# An INLACompat fit of a golden: R-INLA's bit for bit with the companion (see
# test_bit_for_bit), within the family's standalone tolerances without it.
function test_family_parity(r, o, name; correction = 0.0)
    IntegratedNestedLaplaceApproximation.GPL_LOADED[] && return test_bit_for_bit(r, o; correction)
    t = family_standalone(name)
    haskey(o, :summary_fixed) && @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = t.summary)
    for (term, df) in r.summary_random
        @test summary_agrees(df, o.summary_random[Symbol(term)]; tol = t.summary)
    end
    for part in (:summary_hyperpar, :internal_summary_hyperpar)
        haskey(o, part) && @test summary_agrees(getproperty(r, part), o[part]; tol = t.hyper)
    end
    for part in (:summary_linear_predictor, :summary_fitted_values)
        haskey(o, part) && @test summary_agrees(getproperty(r, part), o[part]; tol = t.summary)
    end
    @test close_within(collect(values(r.mlik)), gvec(o.mlik) .+ correction; atol = t.mlik, what = "mlik")
end
