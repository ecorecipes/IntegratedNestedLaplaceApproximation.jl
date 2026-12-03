using IntegratedNestedLaplaceApproximation: loglik, inverse_link, distribution, inla_lgamma_fast, inla_lngamma
using Distributions: cdf, ccdf, Gamma, logpdf
using QuadGK: quadgk
using ForwardDiff

# The quantile links of xpoisson, xbinomial and exppower, the loga link of
# iidlogitbeta, and iidgamma (src/likelihoods/quantile_links.jl,
# predictor_densities.jl); the fits against R-INLA are in
# test/frontend/test_links_gaps_inla.jl.

@testset "Links R-INLA lists but cannot fit stay refused" begin
    # inla.models() lists them; the inla program aborts (inla-parse.c's Assert).
    @test_throws ArgumentError Likelihood(NegativeBinomial; link = QuantileLink(0.5))
    @test_throws ArgumentError Likelihood(CensoredNegativeBinomial; link = QuantileLink(0.5))
    @test_throws ArgumentError Likelihood(Inflated(Poisson()); link = QuantileLink(0.5))
    @test_throws ArgumentError Likelihood(Inflated(Poisson(); swap = true); link = PopulationQuantileLink(0.5))
    @test_throws ArgumentError Likelihood(Inflated(truncated(Poisson(); lower = 1)); link = QuantileLink(0.5))
    # R-INLA has no quantile link for npoisson.
    @test_throws ArgumentError Likelihood(Poisson; normal_approximation = true, link = QuantileLink(0.5))
    # The links that R-INLA fits are taken.
    @test Likelihood(XPoisson; link = QuantileLink(0.5)).link == QuantileLink(0.5)
    @test Likelihood(XBinomial; link = PopulationQuantileLink(0.5)).link == PopulationQuantileLink(0.5)
    @test Likelihood(PGeneralizedGaussian; link = QuantileLink(0.3)).link == QuantileLink(0.3)
    @test Likelihood(IIDLogitBeta; link = LogaLink(0.5)).link == LogaLink(0.5)
    @test_throws ArgumentError Likelihood(IIDLogitBeta; link = SSLogitLink())
    @test_throws ArgumentError Likelihood(IIDGamma; link = LogLink())
end

@testset "Quantile links of xpoisson, xbinomial and exppower" begin
    # xpoisson: the rate is the upper α-quantile of Gamma(exp(η) + 1, 1).
    ℓ = Likelihood(XPoisson; link = QuantileLink(0.75))
    for η in (-1.0, 0.4, 3.0)
        @test ccdf(Gamma(exp(η) + 1), inverse_link(ℓ, η, Float64[], (E = 1.0,))) ≈ 0.75 rtol = 1e-12
    end
    # xbinomial: the binomial's maps, before the probability's scale.
    for link in (QuantileLink(0.9), PopulationQuantileLink(0.25))
        aux = (Ntrials = 7, scale = 0.8)
        x, b = Likelihood(XBinomial; link = link), Likelihood(Binomial; link = link)
        @test inverse_link(x, 0.3, Float64[], aux) == inverse_link(b, 0.3, Float64[], aux)
        @test distribution(x, 0.3, Float64[], aux).p ≈ 0.8 * inverse_link(b, 0.3, Float64[], aux) rtol = 1e-15
    end
    # exppower: η is the α-quantile of the observation, above and below the median.
    θ = [1.2, 0.3]
    for α in (0.2, 0.5, 0.75)
        ℓ = Likelihood(PGeneralizedGaussian; link = QuantileLink(α))
        @test cdf(distribution(ℓ, 0.7, θ, (scale = 1.5,)), 0.7) ≈ α rtol = 1e-12
    end
end

@testset "iidlogitbeta with the loga link" begin
    # The density of η integrates to one; log |dp/dη| is that of the link's inverse.
    ℓ = Likelihood(IIDLogitBeta; link = LogaLink(0.5))
    θ = [log(2.0), log(3.0)]
    @test quadgk(η -> exp(loglik(ℓ, 0.0, η, θ, (;))), -Inf, Inf)[1] ≈ 1 rtol = 1e-9
    p(η) = inverse_link(ℓ, η, θ, (;))
    for η in (-3.0, 0.2, 4.0)
        @test IntegratedNestedLaplaceApproximation.link_log_jacobian(ℓ.link, η) ≈ log(ForwardDiff.derivative(p, η)) rtol = 1e-12
    end
end

@testset "iidgamma" begin
    ℓ = Likelihood(IIDGamma)
    @test IntegratedNestedLaplaceApproximation.family_name(ℓ.family) == "iidgamma"
    @test [h.name for h in values(IntegratedNestedLaplaceApproximation.hyperparameters(ℓ))] ==
          ["Log shape parameter for iid-gamma", "Log rate parameter for iid-gamma"]
    θ, aux = [log(2.5), log(1.5)], (scale = 0.8,)
    # Normalised (R-INLA's constant has the wrong sign), Gamma(a, b s) in η.
    @test quadgk(η -> exp(loglik(ℓ, 0.0, η, θ, aux)), 0, Inf)[1] ≈ 1 rtol = 1e-10
    @test loglik(ℓ, 0.0, 0.9, θ, aux) ≈ logpdf(Gamma(2.5, 1 / (1.5 * 0.8)), 0.9) rtol = 1e-14
    @test loglik(ℓ, 0.0, -0.1, θ, aux) == -Inf
    # R-INLA's arithmetic, and its penalty below FLT_EPSILON.
    @test loglik(ℓ, 0.0, 0.9, θ, aux, INLACompat()) ≈ loglik(ℓ, 0.0, 0.9, θ, aux) rtol = 1e-12
    @test isfinite(loglik(ℓ, 0.0, -0.1, θ, aux, INLACompat()))
end

@testset "R-INLA's arithmetic of these families under INLACompat" begin
    # R-INLA's log Γ (Lanczos, g = 5) and my_gsl_sf_lngamma.
    for x in (0.3, 1.5, 4.0, 17.2, 250.0)
        @test inla_lgamma_fast(x) ≈ IntegratedNestedLaplaceApproximation.loggamma(x) rtol = 2e-12 atol = 1e-13
    end
    @test inla_lngamma(5.0) ≈ log(24) rtol = 1e-15
    # Close to the exact log-likelihoods.
    cases = [(Likelihood(XPoisson; link = QuantileLink(0.75)), 3.0, 0.8, Float64[], (E = 1.3,)),
             (Likelihood(Poisson; link = QuantileLink(0.75)), 3.0, 0.8, Float64[], (E = 1.3,)),
             (Likelihood(XBinomial; link = QuantileLink(0.9)), 4.0, 0.3, Float64[], (Ntrials = 9, scale = 0.9)),
             (Likelihood(XBinomial; link = PopulationQuantileLink(0.25)), 4.0, 0.3, Float64[], (Ntrials = 9, scale = 1.0)),
             (Likelihood(PGeneralizedGaussian; link = QuantileLink(0.2)), 1.1, 0.7, [1.2, 0.3], (scale = 1.5,)),
             (Likelihood(PGeneralizedGaussian), 1.1, 0.7, [1.2, 0.3], (scale = 1.5,)),
             (Likelihood(IIDLogitBeta; link = LogaLink(0.5)), 0.0, 0.4, [log(2.0), log(3.0)], (;)),
             (Likelihood(IIDLogitBeta), 0.0, 0.4, [log(2.0), log(3.0)], (;))]
    for (ℓ, y, η, θ, aux) in cases
        @test loglik(ℓ, y, η, θ, aux, INLACompat()) ≈ loglik(ℓ, y, η, θ, aux) rtol = 1e-9
    end
    # The Poisson's and xpoisson's quantile links share R-INLA's log-likelihood
    # and rate (above shape 400 its normal approximation), and its Poisson CDF.
    for (y, η) in ((3.0, 0.8), (700.0, 6.5))
        p, x = Likelihood(Poisson; link = QuantileLink(0.75)), Likelihood(XPoisson; link = QuantileLink(0.75))
        @test loglik(p, y, η, Float64[], (E = 1.3,), INLACompat()) == loglik(x, y, η, Float64[], (E = 1.3,), INLACompat())
        λ = 1.3 * IntegratedNestedLaplaceApproximation.inla_quantile_poisson_rate_compat(η, 0.75)
        @test IntegratedNestedLaplaceApproximation.likelihood_cdf(p, y, η, Float64[], (E = 1.3,), INLACompat()) ≈
              cdf(Poisson(λ), y) rtol = 1e-12
        @test IntegratedNestedLaplaceApproximation.likelihood_cdf(x, y, η, Float64[], (E = 1.3,), INLACompat()) ==
              IntegratedNestedLaplaceApproximation.likelihood_cdf(p, y, η, Float64[], (E = 1.3,), INLACompat())
    end
    # So does the log link; the CDF at real y is the Poisson's at ⌊y⌋.
    x, p = Likelihood(XPoisson), Likelihood(Poisson)
    for (y, E) in ((3.0, 2.0), (0.0, 0.7), (2.5, 1.5))
        @test IntegratedNestedLaplaceApproximation.likelihood_cdf(x, y, 0.3, Float64[], (E = E,), INLACompat()) ==
              IntegratedNestedLaplaceApproximation.likelihood_cdf(p, floor(y), 0.3, Float64[], (E = E,), INLACompat())
        @test IntegratedNestedLaplaceApproximation.likelihood_cdf(x, y, 0.3, Float64[], (E = E,), ExactNumerics()) ≈
              cdf(Poisson(E * exp(0.3)), floor(y)) rtol = 1e-14
    end
end
