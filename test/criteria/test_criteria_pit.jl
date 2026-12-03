# CPO and PIT values of the families whose distribution functions R-INLA
# takes from GSL or Rmath (test/reference/R/compat_pit.R), at R-INLA's stored
# configurations, under INLACompat: R-INLA's log-likelihoods, GSL's binomial,
# negative binomial, Poisson and Student-t distribution functions and
# probabilities and its Rmath's pbeta (from INLACompatGPL), with R-INLA's
# arithmetic for their parameters. Uses golden_criteria_inputs and agrees
# (test_criteria.jl).
@isdefined(pit_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_pit.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

# The log-likelihoods and distribution functions are R-INLA's bit for bit, and
# so are the CPO and PIT values, with R-INLA's weights
# (rinla_configuration_weights); without INLACompatGPL to rounding.

# R-INLA with the fixes has the CDFs of nzpoisson and zeroinflatedcenpoisson0
# (fix/011-pit-zero-truncated-poisson and fix/073-pit-zeroinflatedcenpoisson0),
# drops the points of a leave-one-out density where the log-likelihood is -∞
# (fix/074-loo-density-nan) and sets the PIT values of binomialmix's
# observations without trials (fix/075-zero-trial-cdf-unset), as the package
# does.

@testset "PIT values with R-INLA's distribution functions ($name)" for name in PIT_GOLDENS
    g, formula, df, kwargs = pit_family_spec(name)
    model = compile(formula, df; kwargs...).model
    o = g.output
    gi = golden_criteria_inputs(o, model)
    lpm = o.summary_linear_predictor.data
    moments = collect(zip(gvec(lpm[:mean]), gvec(lpm[:sd])))
    c = model_criteria(model, gi.θ, gi.mean, gi.sd, gi.w, gvec(o.mode.theta), moments, INLACompat(); cpo = true)
    @test agrees(c.cpo.cpo, o.cpo.cpo; rtol = parity(0.0, FAMILY_STANDALONE_CRITERIA.rtol))
    @test agrees(c.cpo.failure, o.cpo.failure; rtol = 0)
    @test agrees(c.cpo.pit, gvec(o.cpo.pit); rtol = 0, atol = parity(0.0, FAMILY_STANDALONE_CRITERIA.pit))
end
