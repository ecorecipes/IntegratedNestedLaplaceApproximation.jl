using IntegratedNestedLaplaceApproximation: hyperparameters, likelihood_cdf, has_cdf, compile, theta_names, StatsModels,
    logdensity
using SpecialFunctions: erf

@isdefined(m17_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_m17.jl"))

# R-INLA's Gaussian cloglike demo (cgeneric/cloglike-demo-gaussian.c), for
# responses whose value is `value(y)`.
cloglike_gaussian(value = identity) =
    UserLikelihood((y, η, θ) -> -0.91893853320467274178 + 0.5 * (θ[1] - (value(y) - η)^2 * exp(θ[1])), [4.0];
                   log_prior = θ -> -exp(θ[1]) + θ[1],
                   cdf = (y, η, θ) -> 0.5 * (1 + erf(sqrt(0.5) * (value(y) - η) * sqrt(exp(θ[1])))))

@testset "UserLikelihood: R-INLA's cloglike" begin
    u = cloglike_gaussian()
    h = only(hyperparameters(u))
    @test (h.name, h.user_name, h.initial, h.fixed) == ("Theta1 for INLA.Data1", "Theta1 for INLA.Data1", 4.0, false)
    @test logdensity(h.prior, [0.7]) ≈ logdensity(LogGamma(1.0, 1.0), 0.7) rtol = 1e-14
    @test loglik(u, 1.3, 0.4, [log(2.0)], (;)) ≈ logpdf(Normal(0.4, sqrt(1 / 2)), 1.3) rtol = 1e-14
    @test has_cdf(u) && likelihood_cdf(u, 1.3, 0.4, [log(2.0)], (;), ExactNumerics()) ≈ cdf(Normal(0.4, sqrt(1 / 2)), 1.3)
    @test !has_cdf(UserLikelihood((y, η, θ) -> y * η - exp(η)))
    @test isempty(hyperparameters(UserLikelihood((y, η, θ) -> y * η - exp(η))))
    fixed = UserLikelihood((y, η, θ) -> 0.0, [1.0, 2.0]; hyper = [nothing, (fixed = true,)])
    @test [h.fixed for h in hyperparameters(fixed)] == [false, true]
    @test_throws DimensionMismatch UserLikelihood((y, η, θ) -> 0.0, [1.0]; hyper = [nothing, nothing])
end

# The golden (test/reference/R/cloglike.R): the demo with an iid group effect.
@testset "UserLikelihood golden: R-INLA's cloglike demo" begin
    g = load_golden("family_cloglike")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)))
    model = compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID())], family = cloglike_gaussian()).model
    @test theta_names(model) == m17_intern_names(g.output)
    @test theta_names(model; user = true) == m17_user_names(g.output)
    @test maximum(m17_log_posterior_errors(g, model)) < 1e-12
    worst = m17_derivative_errors(g, model, ExactNumerics())
    @test worst.gradient < 1e-9 && worst.hessian < 5e-4
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = cloglike_gaussian(), numerics = INLACompat(), cmin = 0,
             dic = true, waic = true, cpo = true)
    o = g.output
    @test r.summary_hyperpar.name == m17_user_names(o)
    for (ours, golden) in ((r.summary_fixed, o.summary_fixed), (r.summary_random["g"], o.summary_random[:g]),
                           (r.summary_hyperpar, o.summary_hyperpar), (r.summary_linear_predictor, o.summary_linear_predictor),
                           (r.summary_fitted_values, o.summary_fitted_values))
        @test summary_agrees(ours, golden; tol = parity(1e-5, STANDALONE_STAGE.summary))
    end
    st = STANDALONE_STAGE
    @test close_within(collect(values(r.mlik)), gvec(o.mlik); atol = parity(1e-5, st.mlik), what = "mlik")
    @test close_within([r.dic.dic, r.waic.waic], [gscalar(o.dic.dic), gscalar(o.waic.waic)];
                       rtol = parity(1e-5, st.criteria), what = "DIC, WAIC")
    @test close_within(collect(r.cpo.cpo), gvec(o.cpo.cpo); rtol = parity(1e-4, st.criteria), what = "CPO")
    @test close_within(collect(r.cpo.pit), gvec(o.cpo.pit); rtol = parity(1e-4, st.criteria), atol = parity(1e-6, st.criteria),
                       what = "PIT")
    # The response as R-INLA's cloglike takes it, inla.mdata(y).
    dfm = DataFrame(Y = mdata(df.y), x = df.x, g = df.g)
    rm = inla(@inlaformula(Y ~ 1 + x + f(g, IID())), dfm; family = cloglike_gaussian(y -> only(y.y)), numerics = INLACompat(),
              cmin = 0, cpo = true)
    @test rm.summary_fixed.mean ≈ r.summary_fixed.mean rtol = 1e-12
    @test rm.mlik.gaussian ≈ r.mlik.gaussian rtol = 1e-12
    @test collect(rm.cpo.pit) ≈ collect(r.cpo.pit) rtol = 1e-12
end
