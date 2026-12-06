# Model criteria with survival responses (test/reference/R/criteria_survival.R).
# R-INLA's survival log-likelihoods have no CDF: it reports PIT values of 0
# (ours are those of the times to the events, see likelihood_cdf), and the
# residual signs come from the log-likelihood's slope. Its log-likelihood
# clamps the CDF away from 0 and 1, which keeps the leave-one-out densities
# finite in the tails (INLACompat); the exact log-likelihood underflows there,
# and changes which grid points fail. Uses golden_criteria_inputs, agrees and
# rname (test_criteria.jl).

@testset "Criteria with survival responses ($name)" for name in ("weibullsurv", "exponentialsurv")
    g = load_golden("criteria_" * name)
    d, o = g.inputs.data, g.output
    col(s) = gvec(d[s])
    df = DataFrame(x = col(:x))
    time2 = haskey(d, :time2) ? col(:time2) : zeros(size(df, 1))
    df.y = [SurvivalTime(t, Int(e); time2 = t2, truncation = tr)
            for (t, e, t2, tr) in zip(col(:time), col(:event), time2, col(:truncation))]
    random = RandomTerm[]
    if haskey(d, :g)
        df.g = Int.(col(:g))
        push!(random, RandomTerm(:g, IID()))
    end
    family = name == "weibullsurv" ? Weibull : Exponential
    model = compile(StatsModels.@formula(y ~ 1 + x), df; family, random).model
    gi = golden_criteria_inputs(o, model)
    lpm = o.summary_linear_predictor.data
    moments = collect(zip(gvec(lpm[:mean]), gvec(lpm[:sd])))
    θmode = haskey(o.mode, :theta) ? gvec(o.mode.theta) : Float64[]
    c = model_criteria(model, gi.θ, gi.mean, gi.sd, gi.w, θmode, moments, INLACompat();
                       dic = true, waic = true, cpo = true, po = true)
    # Bit for bit (R-INLA's survival log-likelihoods, its weights).
    for (k, v) in pairs(c.dic)
        @test agrees(v, o.dic[rname(k)]; rtol = platform_tol(1e-12), atol = platform_tol(1e-12))
    end
    for (k, v) in pairs(c.waic)
        @test agrees(v, o.waic[rname(k)]; rtol = platform_tol(1e-12), atol = platform_tol(1e-12))
    end
    @test agrees(c.cpo.failure, o.cpo.failure; rtol = 0)
    @test agrees(c.cpo.cpo, o.cpo.cpo; rtol = criteria_tolerance(), atol = criteria_tolerance(), what = "CPO")
    # No PIT values of survival responses (NA, fix/019-pit-zero-without-cdf), nor under INLACompat
    @test all(isnan, gvec(o.cpo.pit)) && all(ismissing, c.cpo.pit)
    @test agrees(c.po.po, o.po.po; rtol = 0)
    @test agrees(c.residuals, o.residuals.deviance_residuals; rtol = 0)
end

@testset "PIT values of survival responses (R-INLA has none)" begin
    pit(ℓ, y, η, θ) = IntegratedNestedLaplaceApproximation.likelihood_cdf(ℓ, y, η, θ, (;), ExactNumerics())
    ℓ = Likelihood(Weibull; survival = true)
    θ, η = [0.3], -0.4
    F(t) = cdf(IntegratedNestedLaplaceApproximation.distribution(ℓ, η, θ, (;)), t)
    @test pit(ℓ, SurvivalTime(1.3, 1), η, θ) ≈ F(1.3)
    @test pit(ℓ, SurvivalTime(1.3, 0), η, θ) ≈ (1 + F(1.3)) / 2                      # right-censored
    @test pit(ℓ, SurvivalTime(1.3, 2), η, θ) ≈ F(1.3) / 2                            # left-censored
    @test pit(ℓ, SurvivalTime(0.6, 3; time2 = 1.3), η, θ) ≈ (F(0.6) + F(1.3)) / 2    # interval-censored
    @test pit(ℓ, SurvivalTime(1.3, 1; truncation = 0.5), η, θ) ≈ (F(1.3) - F(0.5)) / (1 - F(0.5))
    @test pit(ℓ, SurvivalTime(1.3, 4; time2 = 2.0, truncation = 0.5), η, θ) ≈ (F(1.3) - F(0.5)) / (F(2.0) - F(0.5))
    # A cure fraction: the cured never fail.
    cured = Likelihood(Weibull; survival = true, cure = 1)
    β = [-0.8]
    p = 1 / (1 + exp(0.8 * 1.5))
    @test pit(cured, SurvivalTime(1.3, 1; cure = [1.5]), η, [θ; β]) ≈ (1 - p) * F(1.3)
    @test pit(cured, SurvivalTime(1.3, 0; cure = [1.5]), η, [θ; β]) ≈ (1 + (1 - p) * F(1.3)) / 2
end
