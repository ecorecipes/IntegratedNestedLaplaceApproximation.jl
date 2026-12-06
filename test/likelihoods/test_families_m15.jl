using IntegratedNestedLaplaceApproximation: loglik_derivatives, log_incomplete_beta, student_probabilities,
    gamma_quantile, beta_quantile, skewnormal_shape, standard_skewnormal, skewnormal_distance, skewnormal_cdf,
    inla_tweedie_logpdf, inverse_link, link_probabilities, ncure, nfamily_hyperparameters, theta_names,
    inla_logcdf_normal_fast, excess_zero_probability, bgev_parameters, cutpoints, builtin_family, family_for_data,
    fitted_map, map_value, map_log_derivative, distribution, hyperparameters, likelihood_cdf
using Distributions: logpdf, logcdf, logccdf, cdf, ccdf, pdf, mean, var, quantile, cquantile, skewness,
    GeneralizedExtremeValue, params
using SpecialFunctions: loggamma, logfactorial
using LogExpFunctions: logistic, logit
using ForwardDiff
using QuadGK: quadgk

@isdefined(m15_family_spec) || include("family_goldens_m15.jl")
GeneralizedParetoLikelihood(α) = Likelihood(GeneralizedPareto; link = QuantileLink(α))

@testset "M15: generic special functions match Rmath and differentiate" begin
    for (a, b, x) in ((3.5, 0.5, 0.3), (3.5, 0.5, 0.95), (2.0, 5.0, 0.2), (0.6, 0.5, 0.99), (40.0, 3.0, 0.9))
        lI, lJ = log_incomplete_beta(a, b, x)
        @test exp(lI) ≈ cdf(Beta(a, b), x) rtol = 1e-13
        @test exp(lJ) ≈ ccdf(Beta(a, b), x) rtol = 1e-13
        @test ForwardDiff.derivative(t -> exp(log_incomplete_beta(a, b, t)[1]), x) ≈ pdf(Beta(a, b), x) rtol = 1e-12
    end
    # The Student-t CDF and its derivatives, including at t = 0.
    for t in (-3.0, 0.0, 0.2, 4.0)
        F(s) = student_probabilities(7.0, s)[1]
        @test ForwardDiff.derivative(F, t) ≈ pdf(TDist(7.0), t) rtol = 1e-13
        @test ForwardDiff.derivative(s -> ForwardDiff.derivative(F, s), t) ≈
              ForwardDiff.derivative(s -> pdf(TDist(7.0), s), t) atol = 1e-13
        @test F(ForwardDiff.Dual(t, 1.0)).value ≈ cdf(TDist(7.0), t) rtol = 1e-14
    end
    @test ForwardDiff.derivative(ν -> student_probabilities(ν, 0.7)[1], 5.0) ≈
          (cdf(TDist(5.0 + 1e-6), 0.7) - cdf(TDist(5.0 - 1e-6), 0.7)) / 2e-6 rtol = 1e-7
    # Quantiles with Newton-refined derivatives (implicit function theorem).
    @test gamma_quantile(3.2, 0.25; upper = true) ≈ cquantile(Gamma(3.2), 0.25) rtol = 1e-14
    @test ForwardDiff.derivative(a -> gamma_quantile(a, 0.3), 3.2) ≈
          (quantile(Gamma(3.2 + 1e-6), 0.3) - quantile(Gamma(3.2 - 1e-6), 0.3)) / 2e-6 rtol = 1e-7
    @test ForwardDiff.derivative(a -> ForwardDiff.derivative(b -> gamma_quantile(b, 0.3), a), 3.2) ≈
          (quantile(Gamma(3.2 + 1e-4), 0.3) - 2 * quantile(Gamma(3.2), 0.3) + quantile(Gamma(3.2 - 1e-4), 0.3)) / 1e-8 rtol = 1e-4
    @test ForwardDiff.derivative(a -> beta_quantile(a, 0.4, 0.8; upper = true), 1.3) ≈
          (cquantile(Beta(1.3 + 1e-6, 0.4), 0.8) - cquantile(Beta(1.3 - 1e-6, 0.4), 0.8)) / 2e-6 rtol = 1e-6
    # R-INLA's fast log Φ: its error, and its tails.
    @test abs(exp(inla_logcdf_normal_fast(1.2)) - cdf(Normal(), 1.2)) < 2e-3
    # At exactly 7 R-INLA takes the lower tail's formula (-32.09), a bug: the upper tail's here.
    @test inla_logcdf_normal_fast(7.0) ≈ -0.25 * exp(-0.6266570686577502 * 49)
    @test inla_logcdf_normal_fast(-7.0) ≈ -1.386294361119891 - 0.6266570686577502 * 49
end

@testset "M15: links with hyperparameters, covariates and quantile levels" begin
    ℓ = Likelihood(Poisson; link = LogOffsetLink())
    @test [h.fixed for h in hyperparameters(ℓ)] == [true]
    @test inverse_link(ℓ, 0.3, [log(1.5)], (E = 2.0, link_covariates = 0.7)) ≈ 1.5 * 0.7 + exp(0.3)
    @test loglik(ℓ, 2, 0.3, [0.0], (E = 2.0, link_covariates = 0.7)) ≈ logpdf(Poisson(2 * (0.7 + exp(0.3))), 2)
    @test_throws DomainError loglik(ℓ, 2, 0.3, [0.0], (E = 2.0, link_covariates = NaN))
    @test inverse_link(Likelihood(Poisson; link = LogOffsetLink(variant = 1)), 0.3, [0.0], (E = 1, link_covariates = 3)) ≈
          3 - exp(0.3)
    # θ: the family's hyperparameters, then the link's.
    nb = Likelihood(NegativeBinomial; link = LogOffsetLink(beta = (fixed = false,)))
    @test [h.name for h in hyperparameters(nb)] ==
          ["log size for the nbinomial observations (1/overdispersion)", "Link beta_intern for logoffset"]
    @test nfamily_hyperparameters(nb) == 1
    lo = Likelihood(Binomial; link = LogitOffsetLink())
    π0 = logistic(-1.0)
    @test link_probabilities(lo, 0.4, [-1.0], (Ntrials = 5,)) == (π0 + (1 - π0) * logistic(0.4), (1 - π0) * logistic(-0.4))
    robit = Likelihood(Binomial; link = RobitLink())
    s = sqrt(7 / 5)
    @test loglik(robit, 3, 0.4, [log(5)], (Ntrials = 5,)) ≈ logpdf(Binomial(5, cdf(TDist(7), 0.4 / s)), 3) rtol = 1e-13
    # Under INLACompat R-INLA's: Rmath's pt, and log C(n - 1, y - 1) for variant 1.
    p = IntegratedNestedLaplaceApproximation.rmath_pt(0.4 / s, 7.0)
    @test loglik(robit, 3, 0.4, [log(5)], (Ntrials = 5,), INLACompat()) ≈ log(10) + 3 * log(p) + 2 * log1p(-p) rtol = 1e-14
    robit1 = Likelihood(Binomial; link = RobitLink(), variant = 1)
    @test loglik(robit1, 3, 0.4, [log(5)], (Ntrials = 5,), INLACompat()) ≈ loglik(robit1, 3, 0.4, [log(5)], (Ntrials = 5,)) rtol = 1e-13
    # Quantile links put the α-quantile of the response at exp(η) (logistic(η)).
    @test quantile(distribution(Likelihood(Weibull; link = QuantileLink(0.3)), 0.4, [2.0], (;)), 0.3) ≈ exp(0.4)
    @test quantile(distribution(Likelihood(Weibull; link = QuantileLink(0.3), variant = 1), 0.4, [2.0], (;)), 0.3) ≈ exp(0.4)
    @test quantile(distribution(Likelihood(Gamma; link = QuantileLink(0.7)), 0.4, [1.0], (scale = 2.0,)), 0.7) ≈ exp(0.4)
    @test quantile(distribution(GeneralizedParetoLikelihood(0.8), 0.4, [-1.0], (;)), 0.8) ≈ exp(0.4)
    λ = inverse_link(Likelihood(Poisson; link = QuantileLink(0.75)), 0.4, Float64[], (E = 1,))
    @test ccdf(Gamma(exp(0.4) + 1), λ) ≈ 0.75
    qb = Likelihood(Binomial; link = QuantileLink(0.9))
    p, q = link_probabilities(qb, 0.4, Float64[], (Ntrials = 5,))
    @test p + q ≈ 1 && ccdf(Beta(logistic(0.4) + 1, logistic(-0.4)), p) ≈ 0.9
    @test_throws DomainError QuantileLink(1.0)
    # Links a family cannot take are refused when its likelihood is made.
    @test_throws ArgumentError Likelihood(NegativeBinomial; link = QuantileLink(0.5))
    @test_throws ArgumentError Likelihood(Gamma; parameterisation = :shape, link = QuantileLink(0.5))
    @test_throws ArgumentError Likelihood(Poisson; link = PopulationQuantileLink(0.5))
    @test_throws ArgumentError Likelihood(GeneralizedPareto; link = LogLink())
    @test_throws ArgumentError Likelihood(Beta; link = LogOffsetLink())
    @test_throws ArgumentError Likelihood(IIDLogitBeta; link = SSLogitLink())
    @test Likelihood(Binomial; link = PopulationQuantileLink(0.5)).link == PopulationQuantileLink(0.5)
    # Fitted values of a parameterised link: its inverse at θ and the observation's data.
    m = fitted_map(ℓ, [0.0], (E = 2.0, link_covariates = 0.7))
    @test map_value(m, 0.3) ≈ 0.7 + exp(0.3)
    @test map_log_derivative(m, 0.3) ≈ 0.3
end


@testset "M15: families follow R-INLA's parameterisations" begin
    # Each value is R-INLA's formula from inla-likelihood.c, written out.
    @test loglik(Likelihood(Normal; precision = (value = 1.0, fixed = true)), 1.3, 0.2, [0.0], (scale = 2.0,)) ≈
          -log(2π) / 2 + log(2) / 2 - 2 * (1.3 - 0.2)^2 / 2
    αg, μg, y = exp(0.1 * -1.0), exp(0.3), 1.7
    @test loglik(Likelihood(Gompertz), y, 0.3, [-1.0], (;)) ≈ log(μg) + αg * y - μg * (exp(αg * y) - 1) / αg rtol = 1e-14
    @test cdf(Gompertz(μg, αg), y) ≈ 1 - exp(-μg * (exp(αg * y) - 1) / αg)
    @test quadgk(t -> pdf(Gompertz(μg, αg), t), 0, Inf)[1] ≈ 1 rtol = 1e-10
    @test mean(Gompertz(μg, αg)) ≈ quadgk(t -> t * pdf(Gompertz(μg, αg), t), 0, Inf)[1] rtol = 1e-9
    # Censored Poisson: y in [low, high] contributes the interval's probability.
    cp = Likelihood(CensoredPoisson)
    μc = 1.5 * exp(0.3)
    @test loglik(cp, 3, 0.3, Float64[], (E = 1.5, low = 2, high = 4)) ≈ log(sum(pdf(Poisson(μc), k) for k in 2:4))
    @test loglik(cp, 5, 0.3, Float64[], (E = 1.5, low = 2, high = 4)) ≈ logpdf(Poisson(μc), 5)
    @test loglik(cp, 6, 0.3, Float64[], (E = 1.5, low = 2, high = -1)) ≈ log(ccdf(Poisson(μc), 1))
    @test loglik(cp, 3, 0.3, Float64[], (E = 1.5, low = -1, high = 4)) ≈ logpdf(Poisson(μc), 3)
    # Far in the upper tail 1 - P(Y < low) would cancel to 0 (the official
    # R-INLA's log-likelihood of -∞, fix/010-censored-tail-cancellation); both numerics take the tail
    # itself, as for the censored negative binomial, and its logarithm where
    # even that underflows.
    far(low) = (E = 1.0, scale = 1.0, low = Float64(low), high = -1.0)
    logtail(k) = Float64(log(sum(exp(-big(1.0)) / factorial(big(j)) for j in k:(k + 300))))
    cn = Likelihood(CensoredNegativeBinomial)
    for numerics in (ExactNumerics(), INLACompat())
        @test loglik(cp, 20, 0.0, Float64[], far(20), numerics) ≈ logccdf(Poisson(1.0), 19) rtol = 1e-12
        @test loglik(cp, 300, 0.0, Float64[], far(300), numerics) ≈ logtail(300) rtol = 1e-12
        @test loglik(cn, 50, 0.0, [log(2.0)], far(50), numerics) ≈ logccdf(NegativeBinomial(2.0, 2 / 3), 49) rtol = 1e-12
    end
    @test cdf(CensoredPoisson(μc, 2, 4), 3) ≈ cdf(Poisson(μc), 1) + sum(pdf(Poisson(μc), k) for k in 2:4) / 2
    # Type-2 zero inflation: p = 1 - (μ/(1 + μ))^α, 1 - π^α.
    α2, μ2 = exp(0.4), 1.5 * exp(0.3)
    p2 = 1 - (μ2 / (1 + μ2))^α2
    zip2 = Likelihood(MeanZeroInflated(Poisson()))
    @test loglik(zip2, 0, 0.3, [0.4], (E = 1.5,)) ≈ log(p2 + (1 - p2) * exp(-μ2)) rtol = 1e-14
    @test loglik(zip2, 2, 0.3, [0.4], (E = 1.5,)) ≈ log1p(-p2) + logpdf(Poisson(μ2), 2) rtol = 1e-14
    pb = 1 - logistic(0.3)^α2
    @test loglik(Likelihood(MeanZeroInflated(Binomial())), 0, 0.3, [0.4], (Ntrials = 6,)) ≈
          log(pb + (1 - pb) * pdf(Binomial(6, logistic(0.3)), 0)) rtol = 1e-14
    d = distribution(Likelihood(MeanZeroInflated(NegativeBinomial())), 0.3, [1.2, 0.4], (E = 1.5,))
    @test excess_zero_probability(d) ≈ p2 && sum(pdf(d, k) for k in 0:200) ≈ 1
    # Stochastic volatility: the noise has unit variance and the predictor its log.
    v = exp(0.3)
    @test loglik(Likelihood(StochVol(Normal)), 0.8, 0.3, [500.0], (;)) ≈ logpdf(Normal(0, sqrt(v + exp(-500))), 0.8)
    st = distribution(Likelihood(StochVol(TDist)), 0.3, [1.0], (;))
    ν = 2 + exp(1.0)
    @test var(st) ≈ v && logpdf(st, 0.8) ≈ logpdf(TDist(ν), 0.8 / sqrt(v * (ν - 2) / ν)) - log(v * (ν - 2) / ν) / 2
    nig = distribution(Likelihood(StochVol(NormalInverseGaussian)), 0.3, [0.4, 0.2], (;))
    @test quadgk(y -> y * pdf(nig, y), -Inf, Inf)[1] ≈ 0 atol = 1e-10
    @test quadgk(y -> y^2 * pdf(nig, y), -Inf, Inf)[1] ≈ v rtol = 1e-9
    @test logpdf(nig, 0.8) ≈ logpdf(nig.noise, 0.8 / sqrt(v)) - log(v) / 2 rtol = 1e-13
    # A large return at a small variance (η = -45): Distributions' Bessel
    # function underflows, then throws (Amos), where the log density is finite
    # and differentiable, here against its asymptotic form, the Bessel
    # function's leading term.
    ℓnig = Likelihood(StochVol(NormalInverseGaussian))
    lead(η) = (d = distribution(ℓnig, η, [0.4, 0.2], (;)); (μ, α, β, δ) = params(d.noise); x = 2.5 / sqrt(d.variance);
               q = hypot(δ, x - μ); log(α * δ / π) + δ * sqrt(α^2 - β^2) + β * (x - μ) + log(π / (2α * q)) / 2 - α * q -
               log(q) - η / 2)
    @test loglik(ℓnig, 2.5, -45.0, [0.4, 0.2], (;)) ≈ lead(-45.0) rtol = 1e-9
    d1 = ForwardDiff.derivative(η -> loglik(ℓnig, 2.5, η, [0.4, 0.2], (;)), -45.0)
    @test d1 ≈ ForwardDiff.derivative(lead, -45.0) rtol = 1e-6
    @test isfinite(loglik(ℓnig, 2.5, -10.0, [0.4, 0.2], (;)))          # K₁(850) underflows
    # Generalised Pareto: σ = q ξ/((1 - α)^(-ξ) - 1), q = exp(η).
    ξ = 0.5 * logistic(-1.0)
    σ = exp(0.4) * ξ / ((1 - 0.8)^(-ξ) - 1)
    @test loglik(GeneralizedParetoLikelihood(0.8), 1.3, 0.4, [-1.0], (;)) ≈ -log(σ) - (1 / ξ + 1) * log1p(ξ * 1.3 / σ)
    @test Likelihood(GeneralizedPareto).link == QuantileLink(0.5)
    # A pc.gevtail prior with another interval sets the transform.
    gp = Likelihood(GeneralizedPareto; tail = PCGevTail(7, 0.1, 0.3))
    @test to_user(hyperparameters(gp)[1].transform, 0.0) ≈ 0.2
    @test quadgk(θ -> exp(logdensity(PCGevTail(7, 0.1, 0.3), θ)), -40, 40)[1] ≈ 1 rtol = 1e-8
    # Skew-normal: standardised, with the skewness of the transformed θ₂.
    γ = 0.6
    a = skewnormal_shape(γ)
    _, ω, ξs = standard_skewnormal(a)
    sn = SkewNormal(ξs, ω, a)
    @test skewness(sn) ≈ γ
    @test mean(sn) ≈ 0 atol = 1e-14
    @test var(sn) ≈ 1
    for y in (-2.5, -0.3, 0.4, 2.0), d in (sn, SkewNormal(0.3, 2.0, -25.0))
        @test skewnormal_cdf(d, y) ≈ quadgk(x -> pdf(d, x), -Inf, y; rtol = 1e-13)[1] atol = 1e-12
    end
    @test quadgk(θ -> exp(logdensity(PCSkewNormal(10), θ)), -30, 0, 30; rtol = 1e-6)[1] ≈ 1 rtol = 1e-5
    # pc.sn's distance near γ = 0, where its divergence is of order a⁶ in the
    # shape: the Taylor series of R-INLA's inla.pc.sn.cache, exact there.
    sn_kld_taylor(a) = a^6 * evalpoly(a^2, (0.3960827996046746e-2, -0.4043436622715706e-2, 0.205737163227263e-2, 0.2400653839003813e-4))
    for γ in (1e-8, 1e-6, 1e-5)
        @test skewnormal_distance(γ) ≈ sqrt(2 * sn_kld_taylor(skewnormal_shape(γ))) rtol = 1e-11
    end
    # pc.sn: R-INLA's tabulated distance is close to the exact one, except at extreme skewness.
    @test logdensity(PCSkewNormal(10), 0.5, INLACompat()) ≈ logdensity(PCSkewNormal(10), 0.5) rtol = 1e-5
    # Tweedie: a normalised density with mean μ and variance φμᵖ.
    tw = Tweedie(1.2, 0.9, 1.4)
    @test pdf(tw, 0.0) + quadgk(y -> pdf(tw, y), 0, Inf; rtol = 1e-11)[1] ≈ 1 rtol = 1e-9
    @test quadgk(y -> y * pdf(tw, y), 0, Inf; rtol = 1e-11)[1] ≈ 1.2 rtol = 1e-9
    @test cdf(tw, 1.0) ≈ pdf(tw, 0.0) + quadgk(y -> pdf(tw, y), 0, 1; rtol = 1e-12)[1] rtol = 1e-9
    # The series' bounds keep its largest terms for small y (the official
    # R-INLA's dropped them, fix/003-tweedie-series-drops-largest-terms): it sums to the density's precision.
    @test logpdf(Tweedie(1.0, 0.96, 1.49), 0.015) > -1
    @test inla_tweedie_logpdf(0.015, 1.0, 0.96, 1.49) ≈ logpdf(Tweedie(1.0, 0.96, 1.49), 0.015) rtol = 1e-12
    # Where the largest term is j = 1 and j = 5 is already 30 below it, the lower bound is searched from the
    # largest term, not from max(10, j*) (R-INLA with the fix's first version: -33.77, where it is 0.486).
    @test inla_tweedie_logpdf(0.00023, 0.55, 1.88, 1.544) ≈ logpdf(Tweedie(0.55, 1.88, 1.544), 0.00023) rtol = 1e-12
    @test inla_tweedie_logpdf(1.5, 1.2, 0.9, 1.4) ≈ logpdf(Tweedie(1.2, 0.9, 1.4), 1.5) rtol = 1e-12
    # Censored beta: y within the censoring value of 0 or 1 contributes a tail probability.
    cb = Likelihood(Beta; censor = 0.05)
    db = distribution(cb, 0.2, [1.5], (scale = 1.0,))
    @test loglik(cb, 0.0, 0.2, [1.5], (scale = 1.0,)) ≈ logcdf(db, 0.05)
    @test loglik(cb, 0.97, 0.2, [1.5], (scale = 1.0,)) ≈ logccdf(db, 0.95)
    @test loglik(cb, 0.5, 0.2, [1.5], (scale = 1.0,)) ≈ logpdf(db, 0.5)
    # Under INLACompat from Rmath's pbeta, as R-INLA; its PIT values the
    # midpoints of the censored probabilities.
    for (y, ll) in ((0.0, logcdf(db, 0.05)), (0.97, logccdf(db, 0.95)), (0.5, logpdf(db, 0.5)))
        @test loglik(cb, y, 0.2, [1.5], (scale = 1.0,), INLACompat()) ≈ ll rtol = 1e-13
    end
    @test likelihood_cdf(cb, 0.0, 0.2, [1.5], (scale = 1.0,), INLACompat()) ≈ cdf(db, 0.05) / 2 rtol = 1e-13
    @test likelihood_cdf(cb, 1.0, 0.2, [1.5], (scale = 1.0,), INLACompat()) ≈ 1 - ccdf(db, 0.95) / 2 rtol = 1e-13
    @test_throws ArgumentError Likelihood(Beta; censor = 0.6)
    # Blended GEV: a density, and the GEV above the blending interval.
    bg = BlendedGEV(1.0, 0.8, 0.2)
    P = bgev_parameters(bg)
    @test quadgk(y -> pdf(bg, y), -Inf, P.a, P.b, Inf; rtol = 1e-11)[1] ≈ 1 rtol = 1e-9
    @test ForwardDiff.derivative(y -> cdf(bg, y), (P.a + P.b) / 2) ≈ pdf(bg, (P.a + P.b) / 2) rtol = 1e-12
    @test cdf(bg, 1.0) ≈ 0.5                       # the location is the median
    gev = GeneralizedExtremeValue(P.μ, P.σ, 0.2)
    @test logpdf(bg, P.b + 1) ≈ logpdf(gev, P.b + 1)
    @test quantile(gev, 1 - 0.25 / 2) - quantile(gev, 0.25 / 2) ≈ 0.8
end

@testset "M15: ordinal likelihood and its Dirichlet prior" begin
    θ = [-1.0, log(0.8), log(1.1)]
    α = cutpoints(θ)
    @test α ≈ [-1.0, -0.2, 0.9]
    ℓ = Likelihood(CumulativeOrdinal; classes = 4)
    @test theta_names(compile(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 0 + x),
                              (y = [1.0, 2, 3, 4], x = [0.1, 0.2, 0.3, 0.4]); family = CumulativeOrdinal).model) ==
          ["theta1 for POM", "theta2 for POM", "theta3 for POM"]
    @test [h.initial for h in hyperparameters(ℓ)] ≈ [logit(1 / 5), log(logit(2 / 5) - logit(1 / 5)), log(logit(3 / 5) - logit(2 / 5))]
    @test loglik(ℓ, 2, 0.3, θ, (;)) ≈ log(logistic(α[2] - 0.3) - logistic(α[1] - 0.3))
    @test loglik(ℓ, 4, 0.3, θ, (;)) ≈ log(1 - logistic(α[3] - 0.3))
    d = distribution(ℓ, 0.3, θ, (;))
    @test sum(pdf(d, k) for k in 1:4) ≈ 1
    pr = Likelihood(CumulativeOrdinal; classes = 4, cdf = :probit)
    @test loglik(pr, 2, 0.3, θ, (;)) ≈ log(cdf(Normal(), α[2] - 0.3) - cdf(Normal(), α[1] - 0.3))
    @test loglik(pr, 2, 0.3, θ, (;), INLACompat()) ≈ log(cdf(Normal(), α[2] - 0.3) - cdf(Normal(), α[1] - 0.3)) atol = 2e-2
    # The Dirichlet prior on (F(α₁), F(α₂) - F(α₁), ...) with its Jacobian: a density on θ.
    p = DirichletCutpoints(3.0, 3)
    @test quadgk(t1 -> quadgk(t2 -> exp(logdensity(p, [t1, t2])), -12, 6; rtol = 1e-9)[1], -12, 8; rtol = 1e-8)[1] ≈ 1 rtol = 1e-6
    @test family_for_data(first(builtin_family(CumulativeOrdinal)), [1.0, 3.0, 2.0], ()).classes == 3
    @test_throws ArgumentError Likelihood(CumulativeOrdinal)
    # A Dirichlet prior gives the number of classes.
    flat = Likelihood(CumulativeOrdinal(); theta1 = DirichletCutpoints(1, 5))
    @test flat.family.classes == 5 && length(hyperparameters(flat)) == 4 &&
          hyperparameters(flat)[1].prior == DirichletCutpoints(1, 5)
    # Under INLACompat, R-INLA's arithmetic, and its default initial values as
    # its C program computes them (R passes NA), unlike the user's, which pass
    # through Model.ini's 7 digits.
    @test loglik(ℓ, 2, 0.3, θ, (;), INLACompat()) ≈ loglik(ℓ, 2, 0.3, θ, (;)) rtol = 1e-14
    @test logdensity(DirichletCutpoints(3.0, 4), θ, INLACompat()) ≈ logdensity(DirichletCutpoints(3.0, 4), θ) rtol = 1e-14
    pom_ini(family) = [h.initial for h in IntegratedNestedLaplaceApproximation.model_ini(
        compile(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 0 + x),
                (y = [1.0, 2, 3, 4], x = [0.1, 0.2, 0.3, 0.4]); family).model, INLACompat()).hyper[1]]
    @test pom_ini(CumulativeOrdinal) == [-1.3862943611198906, -0.019356888580481988, -0.20957327515793495]
    @test pom_ini(Likelihood(CumulativeOrdinal; classes = 4, theta2 = (initial = 0.123456789,)))[2] == 0.1234568
end

@testset "M15: cure fractions of survival responses" begin
    ℓ = Likelihood(Weibull; survival = true, cure = 2)
    @test ncure(ℓ) == 2 && nfamily_hyperparameters(ℓ) == 1
    @test [h.name for h in hyperparameters(ℓ)] == ["alpha_intern for weibullsurv", "beta1 for Weibull-Cure", "beta2 for Weibull-Cure"]
    @test [h.initial for h in hyperparameters(ℓ)] == [-2.0, -7.0, 0.0]
    θ = [-2.0, -0.5, 0.8]
    z = [1.0, 0.4]
    pc = logistic(-0.5 + 0.8 * 0.4)
    d = distribution(ℓ, 0.3, θ, (;))
    @test loglik(ℓ, SurvivalTime(1.2, 1; cure = z), 0.3, θ, (;)) ≈ log1p(-pc) + logpdf(d, 1.2)
    @test loglik(ℓ, SurvivalTime(1.2, 0; cure = z), 0.3, θ, (;)) ≈ log(pc + (1 - pc) * ccdf(d, 1.2))
    @test loglik(ℓ, SurvivalTime(1.2, 2; cure = z), 0.3, θ, (;)) ≈ log((1 - pc) * cdf(d, 1.2))
    # Truncation conditions the uncured only, as in R-INLA.
    @test loglik(ℓ, SurvivalTime(1.2, 0; truncation = 0.5, cure = z), 0.3, θ, (;)) ≈
          log(pc + (1 - pc) * ccdf(d, 1.2) / ccdf(d, 0.5))
    # Where the rate overflows, as the search for the saturated log-likelihood
    # of DIC can take the predictor (vignette 39's E1684 model), a censored
    # time's likelihood is the cure probability and an event's is not finite
    # (the Weibull distribution's argument check threw a DomainError).
    @test loglik(ℓ, SurvivalTime(1.2, 0; cure = z), 800.0, θ, (;)) ≈ log(pc)
    @test !isfinite(loglik(ℓ, SurvivalTime(1.2, 1; cure = z), 800.0, θ, (;)))
    @test_throws ArgumentError Likelihood(TDist; survival = true, cure = 1)
    @test_throws DimensionMismatch loglik(ℓ, SurvivalTime(1.2, 0; cure = [1.0]), 0.3, θ, (;))
    # The front end counts the cure covariates.
    df = (y = [SurvivalTime(t, e; cure = [1.0, c]) for (t, e, c) in zip([0.5, 1.2, 2.0, 0.7], [1, 0, 1, 0], [0.1, -0.3, 0.5, 0.2])],
          x = [0.1, 0.4, -0.2, 0.3])
    m = compile(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df; family = Exponential).model
    @test theta_names(m) == ["beta1 for Exp-Cure", "beta2 for Exp-Cure"]
end

@testset "M15: the Cox model's Poisson expansion matches R-INLA's" begin
    g, df = m15_coxph_data()
    m = coxph_expansion(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df)
    e = g.inputs.expanded
    @test m.cutpoints == gvec(g.inputs.cutpoints)
    @test m.data[!, Symbol("y..coxph")] == gvec(e[Symbol("y..coxph")])
    @test m.data[!, Symbol("E..coxph")] ≈ gvec(e[Symbol("E..coxph")]) rtol = 1e-14
    @test m.data[!, Symbol("expand..coxph")] == gvec(e[Symbol("expand..coxph")])
    @test m.data[!, Symbol("baseline.hazard")] == gvec(e[Symbol("baseline.hazard")])
    # Truncation in the event's interval: exposure from the truncation time (R-INLA uses the interval start).
    t = (y = [SurvivalTime(0.75, 1; truncation = 0.6), SurvivalTime(0.9, 0; truncation = 0.2)], x = [0.0, 1.0])
    mt = coxph_expansion(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), t, CoxPH(cutpoints = [0, 0.5, 1]))
    @test mt.data[!, Symbol("E..coxph")] ≈ [0.15, 0.3, 0.4]
    @test mt.data[!, Symbol("y..coxph")] == [1, 0, 0]
    # R-INLA's formula: its response an expression of the data, its f() terms
    # before the baseline hazard's.
    d = g.inputs.data
    tbl = DataFrame(time = gvec(d.time), event = Int.(gvec(d.event)), x = gvec(d.x))
    tbl.g = mod1.(1:size(tbl, 1), 3)
    mi = coxph_expansion(@inlaformula(SurvivalTime(time, event) ~ 1 + x + f(g, IID())), tbl)
    @test string(mi.formula) == string(m.formula)
    @test mi.data[!, Symbol("E..coxph")] == m.data[!, Symbol("E..coxph")]
    @test mi.data[!, Symbol("y..coxph")] == m.data[!, Symbol("y..coxph")]
    @test mi.data.g == tbl.g[mi.subject]
    @test [t.column for t in mi.random] == [:g, Symbol("baseline.hazard")]
    @test_throws ArgumentError coxph_expansion(@inlaformula(SurvivalTime(time, event) ~ x + offset(x)), tbl)
end
