# The modular family interface: Family(...) and the type-based
# interface, everything derived from them, and UserLikelihood as a family.

using IntegratedNestedLaplaceApproximation: Likelihood, FamilyDistribution, FamilyTheta, family_theta, bind_theta,
    hyperparameters, aux_defaults, theta_names, loglik_derivatives, expansion, likelihood_cdf, has_cdf,
    has_analytic_derivatives, check_response, fitted_map, map_value, distribution, logdensity, compile, ObservationBlock,
    family_name, default_hyperparameters, default_link, UserScalePrior, GeneralizedPoisson, StatsModels
using SpecialFunctions: logfactorial, loggamma
using LogExpFunctions: logsumexp

# The Conway-Maxwell-Poisson with mode-like parameter μ and dispersion ν,
# P(y) ∝ (μʸ/y!)^ν: a distribution Distributions.jl lacks.
function com_logpdf(y, μ, ν)
    logz = logsumexp(ν * (k * log(μ) - logfactorial(k)) for k in 0:100)
    return ν * (y * log(μ) - logfactorial(Int(y))) - logz
end
com_cdf(y, μ, ν) = y < 0 ? zero(float(μ)) : sum(exp(com_logpdf(k, μ, ν)) for k in 0:floor(Int, y))
com_family(; kwargs...) =
    Family("compoisson"; link = LogLink(),
           hyperparameters = (nu = (transform = LogTransform(), prior = GaussianPrior(0.0, 1.0)),),
           logpdf = (y, μ, θ, aux) -> com_logpdf(y, μ, θ.nu), cdf = (y, μ, θ, aux) -> com_cdf(y, μ, θ.nu),
           check = (y, aux) -> isinteger(y) && y >= 0, kwargs...)

poisson_family(; kwargs...) =
    Family("poisson"; link = LogLink(), aux = (E = 1.0,), distribution = (μ, θ, aux) -> Poisson(aux.E * μ), kwargs...)

@testset "Family: hyperparameters, names and errors" begin
    com = com_family()
    @test family_name(com) == "compoisson" && default_link(com) == LogLink()
    h = only(hyperparameters(Likelihood(com)))
    @test (h.name, h.user_name, h.transform, h.initial, h.fixed) ==
          ("log nu for the compoisson observations", "nu for the compoisson observations", LogTransform(), 0.0, false)
    # Names by R-INLA's convention for each transform, or as given.
    named(spec) = only(values(default_hyperparameters(Family("f"; link = LogLink(), hyperparameters = (p = spec,),
                                                                distribution = (μ, θ, aux) -> Poisson(μ)))))
    @test named((prior = GaussianPrior(0.0, 1.0),)).name == "p for the f observations"
    @test named((prior = GaussianPrior(0.0, 1.0), transform = LogitTransform())).name == "intern p for the f observations"
    @test named((prior = GaussianPrior(0.0, 1.0), name = "a", user_name = "b")).name == "a"
    @test named((prior = GaussianPrior(0.0, 1.0), transform = LogTransform(), value = 3.0)).initial == log(3.0)
    # A prior of the user-scale value gets the transform's Jacobian.
    p = named((prior = Gamma(2.0, 0.5), transform = LogTransform())).prior
    @test p isa UserScalePrior && logdensity(p, 0.3) ≈ logpdf(Gamma(2.0, 0.5), exp(0.3)) + 0.3
    @test_throws ArgumentError named((transform = LogTransform(),))
    @test_throws ArgumentError named((prior = FlatPrior(), initial = 1.0, value = 1.0))
    @test_throws ArgumentError named((prior = FlatPrior(), mean = 1.0))
    @test_throws ArgumentError Family("f"; link = LogLink())
    @test_throws ArgumentError Family("f"; link = LogLink(), logpdf = (y, μ, θ, aux) -> 0.0, compat = (loglik = identity,))
    @test_throws UndefKeywordError Family("f"; distribution = (μ, θ, aux) -> Poisson(μ))
    # Overrides as for the built-ins, and the cure coefficients.
    ℓ = Likelihood(com; nu = PCPrecision(1, 0.01))
    @test only(hyperparameters(ℓ)).prior == PCPrecision(1, 0.01)
    ℓ = Likelihood(com; nu = (value = 2.0, fixed = true), link = IdentityLink())
    @test only(hyperparameters(ℓ)).initial == log(2.0) && only(hyperparameters(ℓ)).fixed && ℓ.link == IdentityLink()
    @test only(hyperparameters(Likelihood(com; nu = Exponential(1.0)))).prior isa UserScalePrior
    @test_throws ArgumentError Likelihood(com; size = PCMGamma(5))
    cure = Likelihood(com; cure = 2)
    @test [h.name for h in hyperparameters(cure)][2:3] == ["beta1 for compoisson-Cure", "beta2 for compoisson-Cure"]
    @test sprint(show, com) == "Family(\"compoisson\"; link = LogLink(), hyperparameters = (:nu,))"
end

@testset "Family: log-likelihood, derivatives and CDF" begin
    rng = MersenneTwister(3)
    n = 50
    y = Float64.(rand(rng, 0:6, n))
    η = 0.3 .* randn(rng, n)
    E = 0.5 .+ rand(rng, n)
    pois = Likelihood(poisson_family())
    builtin = Likelihood(Poisson)
    @test aux_defaults(pois) == (E = 1.0,)
    # The built-in's, to rounding: it computes y log λ from η itself (R-INLA's
    # form), the family from the distribution Poisson(E λ).
    same(a, b; rtol = 1e-14) = all(map((u, v) -> isapprox(u, v; rtol), a, b))
    for method in (AnalyticDerivatives(), AutomaticDerivatives())
        # ForwardDiff on the family's log-density.
        @test same(loglik_derivatives(pois, y, η, Float64[], (E = E,), method),
                   loglik_derivatives(builtin, y, η, Float64[], (E = E,), AutomaticDerivatives()))
    end
    # Analytic derivatives, used with the family's own link only: the built-in's.
    analytic = Likelihood(poisson_family(; derivatives = (y, η, θ, aux) -> (μ = aux.E * exp(η); (y - μ, -μ))))
    @test has_analytic_derivatives(analytic)
    ours, theirs = (loglik_derivatives(ℓ, y, η, Float64[], (E = E,), AnalyticDerivatives()) for ℓ in (analytic, builtin))
    @test same(ours, theirs) && ours[2:3] == theirs[2:3]
    @test !has_analytic_derivatives(Likelihood(analytic.family; link = IdentityLink()))
    # The expansion equals the built-in's (finite differences of the
    # log-likelihood amplify its rounding), and allocates only its results.
    x0, offset, w = η, zeros(n), ones(n)
    for (method, rtol) in ((AnalyticDerivatives(), 1e-14), (IntegratedNestedLaplaceApproximation.FiniteDifferenceDerivatives(), 1e-5))
        @test same(expansion(analytic, y, x0, offset, Float64[], (E = E,), w, method; cmin = 0.0),
                   expansion(builtin, y, x0, offset, Float64[], (E = E,), w, method; cmin = 0.0); rtol)
    end
    expansion(pois, y, x0, offset, Float64[], (E = E,), w, AutomaticDerivatives(); cmin = 0.0)
    @test (@allocated expansion(pois, y, x0, offset, Float64[], (E = E,), w, AutomaticDerivatives(); cmin = 0.0)) <
          3 * sizeof(Float64) * n + 1024
    # The user scale of θ, once per θ.
    com = Likelihood(com_family())
    θb = bind_theta(com, [log(2.0)])
    @test θb isa FamilyTheta && θb[1] == log(2.0) && family_theta(com, θb) == (nu = exp(log(2.0)),)
    # A family given by its log-density: a distribution for every use.
    d = distribution(com, 0.4, [log(2.0)], (;))
    @test d isa FamilyDistribution && logpdf(d, 3) ≈ com_logpdf(3, exp(0.4), 2.0)
    @test sum(exp(logpdf(d, k)) for k in 0:100) ≈ 1 rtol = 1e-12
    @test has_cdf(com) && likelihood_cdf(com, 2.0, 0.4, [log(2.0)], (;), ExactNumerics()) ≈ com_cdf(2, exp(0.4), 2.0)
    @test ccdf(d, 2) ≈ 1 - cdf(d, 2)
    @test_throws ArgumentError rand(d)
    # With ν = 1 it is the Poisson.
    @test loglik(com, 3.0, 0.4, [0.0], (;)) ≈ logpdf(Poisson(exp(0.4)), 3) rtol = 1e-12
    @test !has_cdf(Likelihood(Family("f"; link = LogLink(), logpdf = (y, μ, θ, aux) -> -μ)))
    # Response checks.
    @test_throws DomainError check_response(com, 2.5, [0.0], (;), 1)
    @test_throws DomainError check_response(pois, -1.0, Float64[], (E = 1.0,), 1)
    @test check_response(com, 2.0, [0.0], (;), 1) === nothing
end

# A family of the type-based interface, as package code writes one: R-INLA's
# gpoisson (with p fixed at 1) in a few methods.
struct TestGPoisson <: AbstractFamily end
IntegratedNestedLaplaceApproximation.family_name(::TestGPoisson) = "gpoisson"
IntegratedNestedLaplaceApproximation.aux_defaults(::TestGPoisson) = (E = 1.0,)
IntegratedNestedLaplaceApproximation.default_link(::TestGPoisson) = LogLink()
IntegratedNestedLaplaceApproximation.default_hyperparameters(::TestGPoisson) =
    (phi = Hyperparameter("Log overdispersion for gpoisson", LogTransform(), LogGamma(1.0, 1.0), 0.0;
                          user_name = "Overdispersion for gpoisson"),)
IntegratedNestedLaplaceApproximation.distribution(::TestGPoisson, μ, θ, aux) = GeneralizedPoisson(aux.E * μ, θ.phi, 1.0)

# A Gaussian family, which takes R-INLA's Gaussian-data shortcut.
struct TestGaussian <: AbstractFamily end
IntegratedNestedLaplaceApproximation.family_name(::TestGaussian) = "gaussian"
IntegratedNestedLaplaceApproximation.default_hyperparameters(::TestGaussian) =
    (precision = Hyperparameter("Log precision for the Gaussian observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "Precision for the Gaussian observations"),)
IntegratedNestedLaplaceApproximation.distribution(::TestGaussian, μ, θ, aux) = Normal(μ, 1 / sqrt(θ.precision))
IntegratedNestedLaplaceApproximation.gaussian_family(::TestGaussian) = true

@testset "the type-based interface" begin
    ℓ = Likelihood(TestGPoisson())
    builtin = Likelihood(GeneralizedPoisson)
    @test [h.name for h in hyperparameters(ℓ)] == [hyperparameters(builtin)[1].name]
    for (y, η, φ) in ((0.0, 0.2, 0.5), (3.0, -0.4, 1.3))
        @test loglik(ℓ, y, η, [log(φ)], (E = 2.0,)) == loglik(builtin, y, η, [log(φ), 1.0], (E = 2.0,))
        @test likelihood_cdf(ℓ, y, η, [log(φ)], (E = 2.0,), ExactNumerics()) ==
              likelihood_cdf(builtin, y, η, [log(φ), 1.0], (E = 2.0,), ExactNumerics())
    end
    df = DataFrame(y = [0.0, 2, 1, 5, 3, 0, 4, 2], x = [0.1, 0.4, -0.3, 1.2, 0.5, -1.0, 0.9, 0.2])
    r = inla(@inlaformula(y ~ 1 + x), df; family = TestGPoisson())
    @test r.summary_hyperpar.name == ["Overdispersion for gpoisson"]
end

@testset "Family: survival responses from the CDF" begin
    # The exponential by its log-density and CDF, against the built-in's
    # censored, truncated and cure contributions.
    expo = Family("exponential"; link = LogLink(), logpdf = (y, λ, θ, aux) -> log(λ) - λ * y,
                  cdf = (y, λ, θ, aux) -> -expm1(-λ * y), ccdf = (y, λ, θ, aux) -> exp(-λ * y))
    ℓ = Likelihood(expo; cure = 1)
    builtin = Likelihood(Exponential; survival = true, cure = 1)
    for y in (SurvivalTime(1.2), SurvivalTime(0.7, 0), SurvivalTime(0.4, 2), SurvivalTime(0.3, 3; time2 = 0.9),
              SurvivalTime(0.8, 1; truncation = 0.2), SurvivalTime(1.1, 0; cure = [1.0]), SurvivalTime(0.5; cure = [1.0]))
        ncure = length(y.cure)
        f = Likelihood(expo; cure = ncure)
        b = Likelihood(Exponential; survival = true, cure = ncure)
        θ = ncure == 0 ? Float64[] : [-1.3]
        @test loglik(f, y, 0.3, θ, (;)) ≈ loglik(b, y, 0.3, θ, (;)) rtol = 1e-12
        @test loglik(f, y, 0.3, θ, (;), INLACompat()) ≈ loglik(b, y, 0.3, θ, (;), INLACompat()) rtol = 1e-12
        @test likelihood_cdf(f, y, 0.3, θ, (;), ExactNumerics()) ≈ likelihood_cdf(b, y, 0.3, θ, (;), ExactNumerics())
    end
    df = DataFrame(t = [SurvivalTime(1.2), SurvivalTime(0.7, 0), SurvivalTime(2.1), SurvivalTime(0.4, 2),
                        SurvivalTime(0.9), SurvivalTime(1.6, 0)], x = [0.1, -0.4, 0.8, 0.3, -0.2, 0.5])
    # Automatic derivatives, also where the CDF is 0 (left-censoring at 0).
    η = 0.1 .* (1:6)
    @test all(isapprox.(loglik_derivatives(Likelihood(expo), df.t, η, Float64[], (;), AutomaticDerivatives()),
                        loglik_derivatives(Likelihood(Exponential; survival = true), df.t, η, Float64[], (;),
                                           AutomaticDerivatives()); rtol = 1e-12))
    r = inla(@inlaformula(t ~ 1 + x), df; family = expo)
    rb = inla(@inlaformula(t ~ 1 + x), df; family = Exponential)
    @test isapprox(r.summary_fixed.mean, rb.summary_fixed.mean; rtol = 1e-8)
    @test r.mlik.integration ≈ rb.mlik.integration rtol = 1e-10
end

@testset "Family: fitted values, multi-family models and observation()" begin
    df = DataFrame(y = [1.0, 0.0, 3.0, 2.0, 4.0, 1.0], x = [0.1, -0.4, 0.8, 0.3, 0.9, -0.2], k = [1, 2, 1, 2, 1, 2])
    pois = poisson_family()
    # Fitted values from `fitted`: twice the mean, say.
    double = poisson_family(; fitted = (μ, θ, aux) -> 2μ)
    ℓ = Likelihood(double)
    @test map_value(fitted_map(ℓ, Float64[], (E = 1.0,)), 0.3) == 2 * exp(0.3)
    r1 = inla(@inlaformula(y ~ 1 + x), df; family = pois)
    r2 = inla(@inlaformula(y ~ 1 + x), df; family = double)
    @test r2.summary_fitted_values.mean ≈ 2 .* r1.summary_fitted_values.mean rtol = 1e-6
    @test r2.summary_fixed == r1.summary_fixed
    # A Family among several likelihoods, and in an observation model.
    m = compile(StatsModels.@formula(y ~ 1 + x), df; family = [Normal(), pois], family_index = :k).model
    @test m.observations[2].likelihood isa Likelihood && theta_names(m) == ["Log precision for the Gaussian observations"]
    effects = @inlaformula(~ Intercept(1) + beta(x))
    fit = inla(effects, observation(@inlaformula(y ~ Intercept + beta), df; family = pois))
    rb = inla(effects, observation(@inlaformula(y ~ Intercept + beta), df; family = Poisson()))
    @test fit.summary_fixed.mean ≈ rb.summary_fixed.mean rtol = 1e-10
end

@testset "Family: MData responses" begin
    # A binomial whose response holds the count and the number of trials.
    binom = Family("mbinomial"; link = LogitLink(), logpdf = (y, p, θ, aux) -> logpdf(Binomial(Int(y.y[2]), p), y.y[1]),
                   check = (y, aux) -> y isa MData)
    ℓ = Likelihood(binom)
    @test loglik(ℓ, MData([2.0, 5.0]), 0.3, Float64[], (;)) ≈ logpdf(Binomial(5, 1 / (1 + exp(-0.3))), 2)
    @test check_response(ℓ, MData([2.0, 5.0]), Float64[], (;), 1) === nothing
    df = DataFrame(y = mdata([2.0 5; 1 4; 4 6; 3 3; 0 2]), x = [0.1, -0.4, 0.8, 0.3, -0.2])
    r = inla(@inlaformula(y ~ 1 + x), df; family = binom)
    rb = inla(@inlaformula(r ~ 1 + x), DataFrame(r = [2.0, 1, 4, 3, 0], n = [5, 4, 6, 3, 2], x = df.x);
              family = Binomial(), Ntrials = :n)
    @test r.summary_fixed.mean ≈ rb.summary_fixed.mean rtol = 1e-6
end

@testset "UserLikelihood is a family" begin
    u = UserLikelihood((y, η, θ) -> y * η - exp(η) - logfactorial(Int(y)))
    @test u isa Likelihood && family_name(u.family) == "UserLikelihood"
    df = DataFrame(y = [1.0, 0.0, 3.0, 2.0, 4.0, 1.0], x = [0.1, -0.4, 0.8, 0.3, 0.9, -0.2])
    r = inla(@inlaformula(y ~ 1 + x), df; family = u)
    rb = inla(@inlaformula(y ~ 1 + x), df; family = Poisson())
    @test r.summary_fixed.mean ≈ rb.summary_fixed.mean rtol = 1e-8
end

@testset "posterior predictive draws" begin
    df = DataFrame(y = [1.0, 0.0, 3.0, 2.0, 4.0, 1.0], x = [0.1, -0.4, 0.8, 0.3, 0.9, -0.2], E = [1.0, 2, 1, 1, 2, 1])
    derivatives = (y, η, θ, aux) -> (μ = aux.E * exp(η); (y - μ, -μ))
    fit = inla(@inlaformula(y ~ 1 + x), df; family = poisson_family(; derivatives), E = :E)
    builtin = inla(@inlaformula(y ~ 1 + x), df; family = Poisson(), E = :E)
    Y = posterior_predictive(MersenneTwister(1), fit, 400)
    @test size(Y) == (6, 400) && all(isinteger, Y)
    @test Y == posterior_predictive(MersenneTwister(1), builtin, 400)
    @test vec(mean(Y; dims = 2)) ≈ df.E .* fit.summary_fitted_values.mean rtol = 0.25
end

@testset "the Gaussian-data shortcut, and Distribution priors" begin
    M = IntegratedNestedLaplaceApproximation
    @test M.gaussian_identity(Likelihood(Normal)) && !M.gaussian_identity(Likelihood(Poisson))
    @test M.gaussian_identity(Likelihood(TestGaussian())) && !M.gaussian_identity(Likelihood(TestGaussian(); link = LogLink()))
    @test !M.gaussian_identity(Likelihood(Family("f"; link = IdentityLink(), distribution = (μ, θ, aux) -> Normal(μ, 1.0))))
    # A Family declares it, which applies with the identity link only.
    gauss = Family("gaussian"; link = IdentityLink(), gaussian = true,
                   hyperparameters = (precision = (transform = LogTransform(), prior = LogGamma(1.0, 5e-5), initial = 4.0),),
                   distribution = (μ, θ, aux) -> Normal(μ, 1 / sqrt(θ.precision)))
    @test M.gaussian_identity(Likelihood(gauss)) && !M.gaussian_identity(Likelihood(gauss; link = LogLink()))
    df = DataFrame(y = [1.2, 0.3, 2.9, 2.1, 3.8, 0.7], x = [0.1, -0.4, 0.8, 0.3, 0.9, -0.2])
    @test M.gaussian_data(compile(StatsModels.@formula(y ~ 1 + x), df; family = TestGaussian()).model)
    r = inla(@inlaformula(y ~ 1 + x), df; family = TestGaussian())
    rb = inla(@inlaformula(y ~ 1 + x), df; family = Normal())
    @test r.summary_fixed.mean ≈ rb.summary_fixed.mean rtol = 1e-10
    @test M.gaussian_data(compile(StatsModels.@formula(y ~ 1 + x), df; family = gauss).model)
    @test inla(@inlaformula(y ~ 1 + x), df; family = gauss).summary_fixed.mean ≈ rb.summary_fixed.mean rtol = 1e-10
    # A distribution of a latent model's precision itself.
    term = IID(; precision = Gamma(1.0, 1.0))
    p = only(M.hyperparameters(term)).prior
    @test p isa UserScalePrior && logdensity(p, 0.4) ≈ logpdf(Gamma(1.0, 1.0), exp(0.4)) + 0.4
end
