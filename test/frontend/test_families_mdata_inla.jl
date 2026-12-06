@isdefined(mdata_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_mdata.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))
using IntegratedNestedLaplaceApproximation: LogPosterior, ThetaMode, theta_posterior, inla_result

# End-to-end INLACompat fits of the families with MData responses, against
# R-INLA (test/reference/R/likelihood_families_mdata.R). Tolerances are
# fractions of |value| + R-INLA's posterior sd (see summary_agrees).
#
# The fits of the families whose log-likelihoods and CDFs INLACompat computes
# in R-INLA's arithmetic (MDATA_COMPAT_ARITHMETIC, all of them) are R-INLA's
# bit for bit, criteria included. Among them, the swapped families
# start from R-INLA's initial value -4 of β₁, the intercept of the log mean
# (logit success probability for 0binomialS), where nothing bounds the
# formula's intercept: the zero probability of observations with y > 0 falls
# towards 0 and those with y = 0 do not care. The Laplace approximation there
# depends on where Newton's iterations stop and on the rescue of the infinite
# log-likelihoods met, which INLACompat follows; these families are also
# compared from R-INLA's mode.
const MDATA_COLD_START = ("0poissonS", "1poissonS", "0binomialS")
mdata_end_to_end_tolerances(name) =
    parity(name in MDATA_COMPAT_ARITHMETIC ? (summary = 0.0, hyper = 0.0, mlik = 0.0) : (summary = 1e-4, hyper = 1e-3, mlik = 1e-3),
           family_standalone(name))

function mdata_compare(r, o; summary, hyper, mlik)
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary)
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = summary)
    end
    @test r.summary_hyperpar.name == m17_user_names(o)
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper)
    @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper)
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary)
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = summary)
    reference = gvec(o.mlik)
    @test close_within(r.mlik.integration, reference[1]; atol = mlik, what = "mlik")
    @test close_within(r.mlik.gaussian, reference[2]; atol = mlik, what = "mlik")
end

@testset "MData families: inla end to end, INLACompat ($name)" for name in MDATA_FAMILY_GOLDENS
    g, formula, df, kwargs = mdata_family_spec(name)
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true)
    o = g.output
    mdata_compare(r, o; mdata_end_to_end_tolerances(name)...)
    # The criteria through the whole pipeline (see test_criteria_mdata.jl for
    # the comparisons at R-INLA's configurations).
    exact = name in MDATA_COMPAT_ARITHMETIC
    @test close_within(r.dic.dic, gscalar(o.dic.dic); rtol = parity(exact ? 0.0 : 1e-4, STANDALONE_STAGE.criteria),
                       what = "DIC")
    @test r.waic.waic ≈ gscalar(o.waic.waic) rtol = parity(exact ? 0.0 : 1e-4, 1e-4)
    # Without the companion, 1poissonS's CPO values are 1.1e-3 (relative) from
    # R-INLA's on x86-64 with AVX-512, where the optimiser stops elsewhere
    # (test/reference/README.md, "Platforms").
    @test collect(skipmissing(r.cpo.cpo)) ≈ gvec(o.cpo.cpo) rtol = parity(exact ? 0.0 : 1e-3, REFERENCE_PLATFORM ? 1e-3 : 5e-3)
end

@testset "MData families: inla from R-INLA's mode, INLACompat ($name)" for name in MDATA_COLD_START
    g, formula, df, kwargs = mdata_family_spec(name)
    o = g.output
    compiled = compile(formula, df; kwargs..., numerics = INLACompat())
    m = o.misc
    mode = ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode), sqrt.(gvec(m.cov_intern_eigenvalues)),
                     gmatrix(m.cov_intern_eigenvectors), gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
    r = inla_result(compiled, theta_posterior(LogPosterior(compiled.model; numerics = INLACompat(), cmin = 0), mode))
    mdata_compare(r, o; summary = 1e-5, hyper = 1e-5, mlik = 1e-5)
end
