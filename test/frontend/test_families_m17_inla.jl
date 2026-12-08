@isdefined(m17_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_m17.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))
using IntegratedNestedLaplaceApproximation: LogPosterior, ThetaMode, theta_posterior, inla_result

# The fits of the families whose log-likelihoods and priors INLACompat
# computes in R-INLA's arithmetic are R-INLA's bit for bit (M17_COMPAT_EXACT):
# all of them, among them binomial_variant1's, whose iid precision's posterior
# is flat, and cennbinomial2's, whose censored tail underflows to log 0 for
# one observation during the first, cold-started, Laplace approximation, where
# GMRFLib's rescue (and INLACompat's) leaves log π̃ 50 off, and
# stochvolln's, where the curvature of log π̃ at the mode, from finite
# differences of Laplace approximations each converged to R-INLA's tolerance,
# moves by ~1% with rounding, and the integration design with it (it is also
# compared at R-INLA's mode below, M17_FLAT).
const M17_COMPAT_EXACT = Tuple(M17_FAMILY_GOLDENS)
function m17_end_to_end_tolerances(name)
    tolerances = name in M17_COMPAT_EXACT ? (summary = 0.0, hyper = 0.0, mlik = 0.0) : (summary = 1e-4, hyper = 1e-3, mlik = 1e-3)
    return parity(tolerances, family_standalone(name))
end
const M17_FLAT = ("stochvolln",)

function m17_compare(r, o, name; summary, hyper, mlik)
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary)
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = summary)
    end
    @test r.summary_hyperpar.name == m17_user_names(o)
    if size(r.summary_hyperpar, 1) > 0
        @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper)
        @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper)
    end
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary)
    # gamma_inverse's fitted values are 1/η with η Gaussian, whose mean and sd
    # are not finite: their integrals' values depend on the tail near η = 0
    # (R-INLA's sd of the 24th moved from 4.2 to 100 with fix/137, which
    # moved η by 0.012 sd). Without the companion its quantiles and mode.
    columns = name == "gamma_inverse" && standalone_run() ? ("0.025quant", "0.5quant", "0.975quant", "mode") :
              ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode")
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = summary, columns)
    reference = gvec(o.mlik)
    @test close_within(r.mlik.integration, reference[1]; atol = mlik, what = "mlik")
    @test close_within(r.mlik.gaussian, reference[2]; atol = mlik, what = "mlik")
end

@testset "M17 inla end to end, INLACompat (family $name)" for name in M17_FAMILY_GOLDENS
    g, formula, df, kwargs = m17_family_spec(name)
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0)
    m17_compare(r, g.output, name; m17_end_to_end_tolerances(name)...)
end

@testset "M17 inla from R-INLA's mode, INLACompat (family $name)" for name in M17_FLAT
    g, formula, df, kwargs = m17_family_spec(name)
    o = g.output
    compiled = compile(formula, df; kwargs..., numerics = INLACompat())
    m = o.misc
    mode = ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode), sqrt.(gvec(m.cov_intern_eigenvalues)),
                     gmatrix(m.cov_intern_eigenvectors), gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
    r = inla_result(compiled, theta_posterior(LogPosterior(compiled.model; numerics = INLACompat(), cmin = 0), mode))
    m17_compare(r, o, name; summary = 1e-5, hyper = 1e-5, mlik = 1e-5)
end
