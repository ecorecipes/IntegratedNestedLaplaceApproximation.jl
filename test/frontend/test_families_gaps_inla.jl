@isdefined(gaps_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_gaps.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

# End-to-end INLACompat fits of R-INLA's remaining families and control.mix,
# against R-INLA (test/reference/R/likelihood_families_gaps.R). INLACompat
# computes their log-likelihoods and CDFs in R-INLA's arithmetic, and the fits
# are R-INLA's bit for bit with INLACompatGPL (fmri and fmrisurv with
# R-INLA's Rmath's bessel_i; the mixtures with its qgamma), and without it to
# the standalone tolerances (family_standalone.jl).

function gaps_compare(r, o; summary = 0.0, hyper = 0.0, mlik = 0.0)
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
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = summary)
    reference = gvec(o.mlik)
    @test close_within(r.mlik.integration, reference[1]; atol = mlik, what = "mlik")
    @test close_within(r.mlik.gaussian, reference[2]; atol = mlik, what = "mlik")
end

# The criteria. CPO and PIT are compared where R-INLA's leave-one-out
# densities did not fail (failure 0); for the negative tail of egp, at the
# configurations where an observation is far beyond the support its
# leave-one-out density is degenerate and R-INLA's clean-up misaligns it
# (see trim_leave_one_out). R-INLA computes no PIT values for survival
# responses, and fl's observations take no part in the criteria.
function gaps_compare_criteria(r, g, name; tol)
    o, d = g.output, g.inputs.data
    @test r.dic.dic ≈ gscalar(o.dic.dic) rtol = tol atol = tol
    @test r.waic.waic ≈ gscalar(o.waic.waic) rtol = tol atol = tol
    name == "fl" && return @test all(ismissing, r.cpo.cpo)
    ok = gvec(o.cpo.failure) .== 0
    @test collect(r.cpo.cpo)[ok] ≈ gvec(o.cpo.cpo)[ok] rtol = tol
    name == "fmrisurv" && return
    # R-INLA has no PIT values where the family has no distribution function
    # (zeroninflatedbinomial2, the second likelihood of iidlogitbeta and of
    # loggammafrailty), nor has INLACompat (fix/019-pit-zero-without-cdf).
    pit, gpit = collect(r.cpo.pit)[ok], gvec(o.cpo.pit)[ok]
    @test ismissing.(pit) == isnan.(gpit)
    set = .!isnan.(gpit)
    @test Float64.(pit[set]) ≈ gpit[set] rtol = tol atol = tol
end

@testset "Gap families: inla end to end, INLACompat ($name)" for name in GAPS_FAMILY_GOLDENS
    g, formula, df, kwargs = gaps_family_spec(name)
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true)
    tolerances = parity((summary = 0.0, hyper = 0.0, mlik = 0.0), family_standalone(name))
    gaps_compare(r, g.output; tolerances...)
    gaps_compare_criteria(r, g, name; tol = parity(0.0, 10 * tolerances.summary))
end

# Under ExactNumerics (with cmin = 0: the log-likelihoods of some censored
# fmri observations are convex in η): the models agree with R-INLA's to
# within the differences of the numerics (zeroninflatedbinomial2's to 0.05).
# R-INLA's integration mlik is biased (docs/src/design.md, "Two numerics"), its Gaussian one is not.
@testset "Gap families: inla end to end, ExactNumerics ($name)" for name in ("fmri", "binomialmix", "fl", "iidlogitbeta",
                                                                           "mix_gaussian", "zeroninflatedbinomial2")
    g, formula, df, kwargs = gaps_family_spec(name)
    r = inla(formula, df; kwargs..., cmin = 0)
    o = g.output
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = name == "zeroninflatedbinomial2" ? 0.05 : 0.01)
    name == "zeroninflatedbinomial2" || @test close_within(r.mlik.gaussian, gvec(o.mlik)[2]; atol = 1e-3, what = "mlik")
end
