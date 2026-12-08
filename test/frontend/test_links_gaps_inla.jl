@isdefined(links_gaps_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_links_gaps.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))
using IntegratedNestedLaplaceApproximation: LogPosterior, ThetaMode, theta_posterior, inla_result

# End-to-end fits of the quantile links of xpoisson, xbinomial and exppower,
# the loga link of iidlogitbeta and iidgamma, against deterministic R-INLA
# runs (test/reference/R/likelihood_links_gaps.R). Tolerances are fractions
# of |value| + R-INLA's posterior sd (see summary_agrees):
# * iidgamma and iidlogitbeta with loga are R-INLA's bit for bit (R's log Γ,
#   libamath, its loga table), criteria included. Near p = 1 the table has
#   runs of equal η, where p rounds to the same value, and its last point is
#   out of order: GMRFLib's spline sorts it by GSL's heapsort and keeps the
#   last point of each run in that order (GMRFLibSpline), which decides the
#   inverse link there. With a stable order instead, a point of one
#   leave-one-out grid got p = 1, a log-likelihood of +Inf (b < 1) and a
#   failed density, where R-INLA's has p < 1;
# * xpoisson's quantile link takes its gamma and normal quantiles from GSL,
#   as R-INLA does (from INLACompatGPL; see numerical_libraries), and the
#   densities of its fitted values R-INLA's five-point derivative of the
#   link: its fits are R-INLA's bit for bit;
# * xbinomial's and exppower's take R-INLA's Rmath's qbeta and qgamma (from
#   INLACompatGPL), so these are R-INLA's too: xbinomial's fits, whose fitted
#   values take R-INLA's map and its five-point derivative, and exppower's,
#   with its log-likelihood in R-INLA's arithmetic and its location as fitted
#   values, are R-INLA's bit for bit;
# * the precision of the iid effect of xbinomial_pquantile, and the
#   hyperparameters of exppower with α = 0.2, have flat posteriors, where the
#   two optimisers take the same path; they are also compared from R-INLA's
#   mode.
const LINKS_GAPS_TOLERANCES = Dict(        # mlik: relative
    "xpoisson_quantile" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "xpoisson_quantile_large" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "xbinomial_quantile" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "xbinomial_pquantile" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "exppower_quantile" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "exppower_quantile_low" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "iidlogitbeta_loga" => (summary = 0.0, hyper = 0.0, mlik = 0.0),
    "iidgamma" => (summary = 0.0, hyper = 0.0, mlik = 0.0))
const LINKS_GAPS_FLAT = ("xbinomial_pquantile", "exppower_quantile_low")
# Under ExactNumerics the quantile maps and log Γ are exact: a few percent of a posterior sd at most.
const LINKS_GAPS_EXACT_TOLERANCE = 0.02

function links_gaps_compare(r, o; summary, hyper, mlik, fitted_mode = summary)
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary)
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = summary)
    end
    @test r.summary_hyperpar.name == (haskey(o, :summary_hyperpar) ? String.(o.summary_hyperpar.rownames) : String[])
    if size(r.summary_hyperpar, 1) > 0
        @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper)
        @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper)
    end
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary)
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = summary,
                         columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = fitted_mode, columns = ("mode",))
    reference = gvec(o.mlik)
    @test r.mlik.integration ≈ reference[1] rtol = mlik
    @test r.mlik.gaussian ≈ reference[2] rtol = mlik
end

# DIC, WAIC, CPO and PIT (R-INLA computes no PIT values for the predictor
# densities).
function links_gaps_compare_criteria(r, o, name; tol)
    @test close_within([r.dic.dic, r.waic.waic], [gscalar(o.dic.dic), gscalar(o.waic.waic)]; rtol = tol, what = "DIC, WAIC")
    ok = gvec(o.cpo.failure) .== 0
    TEST_GPL && @test collect(r.cpo.failure) == gvec(o.cpo.failure)
    cpo = collect(r.cpo.cpo)[ok]
    # Without the companion, iidlogitbeta's are up to 1.6 (relative) from
    # R-INLA's: its posterior is flat, and its outliers' CPOs (about 1e-5)
    # move with the mode.
    @test close_within(cpo, gvec(o.cpo.cpo)[ok]; rtol = name == "iidlogitbeta_loga" ? parity(0.0, 5.0) : tol, what = "CPO")
    name in ("iidgamma", "iidlogitbeta_loga") ||
        @test close_within(collect(r.cpo.pit)[ok], gvec(o.cpo.pit)[ok]; rtol = tol, atol = tol, what = "PIT")
end

# Rmath's qbeta reports a quantile it cannot refine (xbinomial_quantile) with
# C's printf, as in R-INLA's log; this keeps it out of the test log.
function without_c_stdout(f)
    redirect_stdout(devnull) do
        value = f()
        Base.Libc.flush_cstdio()
        return value
    end
end

@testset "Links and iidgamma: inla end to end, INLACompat ($name)" for name in LINKS_GAPS_GOLDENS
    g, formula, df, kwargs = links_gaps_family_spec(name)
    o = g.output
    r = without_c_stdout() do
        inla(formula, df; kwargs..., links_gaps_inla_options(name)..., numerics = INLACompat(), cmin = 0,
             dic = true, waic = true, cpo = true)
    end
    tolerances = parity(LINKS_GAPS_TOLERANCES[name], family_standalone(name))
    links_gaps_compare(r, o; tolerances...)
    # The criteria bit for bit.
    links_gaps_compare_criteria(r, o, name; tol = parity(0.0, FAMILY_STANDALONE_FIT_CRITERIA))
    if name in LINKS_GAPS_FLAT
        # The optimisers take the same path: R-INLA's mode bit for bit
        # (without INLACompatGPL 0.014 posterior sds away and log π̃ 5.6e-5
        # below, for exppower's). R-INLA reports log π̃ at the mode through a
        # text file ("%.16f") that R's scan() reads back to an ulp or two
        # (R_strtod accumulates the digits in a double where long double is
        # double, as on arm64): the port's value, so printed and read by R,
        # is R's.
        @test parity_close(r.theta.mode.θ, gvec(o.mode.theta); tol = 0.05,
                           scale = gvec(o.internal_summary_hyperpar.data[:sd]), what = "θ mode")
        lp, lp_r = r.theta.mode.log_posterior, gscalar(o.misc.log_posterior_mode)
        @test lp > lp_r - parity(4 * eps(abs(lp_r)), 1e-3)
        TEST_GPL && @test abs(lp - lp_r) <= 4 * eps(abs(lp_r))
    end
end

# iidgamma's model with R-INLA's VB correction of the means, with iter_max 24,
# 25 and 26 (likelihood_links_gaps.R, R-INLA bug 139). With the fixes, its
# steps shrink steadily but stay above R-INLA's 0.01 sd (0.0149 to 0.0131 at
# the last), and R-INLA with the fixes drops the unconverged correction, with
# a warning, where R-INLA kept its last iterate
# (fix/139-vb-mean-correction-unconverged-kept): the fits are those without
# the correction. INLACompat's are R-INLA's bit for bit, with the warning.
@testset "iidgamma with R-INLA's VB correction, unconverged and dropped, INLACompat (iter_max $k)" for k in (24, 25, 26)
    g, formula, df, kwargs = links_gaps_family_spec("iidgamma")
    o = load_golden("family_iidgamma_vb").output[Symbol("iter$k")]
    @test only(gvec(o.vb_aborted)) == 1 && length(gvec(o.vb_steps)) == k && last(gvec(o.vb_steps)) > 0.01
    r = @test_logs (:warn, r"did not converge in \d+ steps") match_mode = :any begin
        inla(formula, df; kwargs..., vb = (enable = true, iter_max = k), numerics = INLACompat(), cmin = 0,
             dic = true, waic = true, cpo = true)
    end
    links_gaps_compare(r, o; parity(LINKS_GAPS_TOLERANCES["iidgamma"], family_standalone("iidgamma"))...)
    links_gaps_compare_criteria(r, o, "iidgamma"; tol = parity(0.0, FAMILY_STANDALONE_FIT_CRITERIA))
    # the fit without the correction
    @test r.summary_fixed.mean == inla(formula, df; kwargs..., vb = false, numerics = INLACompat(), cmin = 0).summary_fixed.mean
end

@testset "Links: inla from R-INLA's mode, INLACompat ($name)" for name in LINKS_GAPS_FLAT
    g, formula, df, kwargs = links_gaps_family_spec(name)
    o = g.output
    compiled = compile(formula, df; kwargs..., numerics = INLACompat())
    m = o.misc
    mode = ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode), sqrt.(gvec(m.cov_intern_eigenvalues)),
                     gmatrix(m.cov_intern_eigenvectors), gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
    r = inla_result(compiled, theta_posterior(LogPosterior(compiled.model; numerics = INLACompat(), cmin = 0), mode);
                    dic = true, waic = true, cpo = true)
    # The fitted values' modes are searches on their densities (R-INLA's, with
    # the fixes of hrue/r-inla#130 item 15, as mapped_mode's), which agree to
    # about 1e-9 here, so the modes only to about the square root of that
    # (6e-7 of |value| + sd for xbinomial_pquantile's).
    links_gaps_compare(r, o; summary = 5e-7, hyper = 2e-7, mlik = 1e-9, fitted_mode = 1e-5)
    links_gaps_compare_criteria(r, o, name; tol = 1e-7)
end

@testset "Links and iidgamma: inla end to end, ExactNumerics ($name)" for name in LINKS_GAPS_GOLDENS
    g, formula, df, kwargs = links_gaps_family_spec(name)
    r = inla(formula, df; kwargs..., links_gaps_inla_options(name)..., cmin = 0)
    @test summary_agrees(r.summary_fixed, g.output.summary_fixed; tol = LINKS_GAPS_EXACT_TOLERANCE,
                         columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
end
