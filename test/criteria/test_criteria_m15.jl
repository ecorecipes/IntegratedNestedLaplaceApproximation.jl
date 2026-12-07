# Model criteria of M15 families whose log-likelihood R-INLA approximates
# (test/reference/R/likelihood_criteria_m15.R): sn (a fast log Φ) and
# tweedie (a series that can drop its largest terms). Under INLACompat the
# criteria use R-INLA's log-likelihood. Uses golden_criteria_inputs, agrees,
# numeric and rname (test_criteria.jl) and m15_family_spec
# (likelihoods/family_goldens_m15.jl).
@isdefined(m15_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_m15.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

# Tolerances: INLACompat computes the log-likelihoods and CDFs in R-INLA's
# arithmetic (sn's table, tweedie's ptweedie2), and sn's criteria are
# R-INLA's bit for bit. R-INLA stores 28 of the 45 points of tweedie's grid,
# whose weights golden_criteria_inputs then rebuilds to rounding only, and
# the criteria agree to a few ulps (4e-13 relative for the local effective
# numbers of parameters, differences of nearly equal terms); end to end
# (below) they are R-INLA's bit for bit. Without INLACompatGPL (sn's table
# from Distributions.jl's normal distribution, tweedie's gamma distribution
# functions), to the families' standalone tolerances.
const M15_CRITERIA_TOLERANCES = Dict("sn" => (rtol = 0.0, pit = 0.0), "tweedie" => (rtol = 1e-12, pit = 1e-15))
m15_criteria_tolerances(name) = parity(M15_CRITERIA_TOLERANCES[name], FAMILY_STANDALONE_CRITERIA)

@testset "Criteria under INLACompat use R-INLA's log-likelihood ($name)" for name in ("sn", "tweedie")
    g, formula, df, kwargs = m15_family_spec(name; golden = "criteria_" * name)
    model = compile(formula, df; kwargs...).model
    o = g.output
    gi = golden_criteria_inputs(o, model)
    lpm = o.summary_linear_predictor.data
    moments = collect(zip(gvec(lpm[:mean]), gvec(lpm[:sd])))
    criteria(numerics) = model_criteria(model, gi.θ, gi.mean, gi.sd, gi.w, gvec(o.mode.theta), moments, numerics;
                                        dic = true, waic = true, cpo = true)
    tol = m15_criteria_tolerances(name)
    c = criteria(INLACompat())
    for (k, v) in pairs(c.dic)
        @test agrees(v, o.dic[rname(k)]; rtol = tol.rtol)
    end
    for (k, v) in pairs(c.waic)
        @test agrees(v, o.waic[rname(k)]; rtol = tol.rtol)
    end
    for k in (:cpo, :failure)
        @test agrees(c.cpo[k], o.cpo[k]; rtol = tol.rtol, atol = 1e-300)
    end
    @test agrees(c.po.po, o.po.po; rtol = tol.rtol)
    @test agrees(c.residuals, o.residuals.deviance_residuals; rtol = tol.rtol)
    @test agrees(c.cpo.pit, o.cpo.pit; rtol = 0, atol = tol.pit)
    # The exact skew-normal log-likelihood differs from R-INLA's by up to ~10⁻³.
    name == "sn" && @test differs(numeric(criteria(ExactNumerics()).cpo.cpo), gvec(o.cpo.cpo); rtol = 1e-4)
end

@testset "Criteria under INLACompat end to end ($name)" for name in ("sn", "tweedie")
    g, formula, df, kwargs = m15_family_spec(name; golden = "criteria_" * name)
    o = g.output
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true)
    tol = criteria_tolerance()
    @test close_within([r.dic.dic, r.waic.waic], [gscalar(o.dic.dic), gscalar(o.waic.waic)]; rtol = tol, what = "DIC, WAIC")
    @test close_within(collect(r.cpo.cpo), gvec(o.cpo.cpo); rtol = tol, atol = tol, what = "CPO")
    # PIT values absolutely: within 7.7e-3 of R-INLA's without the companion
    @test close_within(collect(r.cpo.pit), gvec(o.cpo.pit); atol = tol, what = "PIT")
end
