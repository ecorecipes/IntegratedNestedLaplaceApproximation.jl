using IntegratedNestedLaplaceApproximation: loglik_derivatives, hyperparameters, family, log_incomplete_gamma,
    PoissonFamily, ZeroInflatedFamily,
    student_kld, student_kld_derivative, weibull_distance, log_jacobian, log_probabilities, probabilities,
    inla_pc_dof_distance, distribution, inverse_link, observation_derivatives
using Distributions: logpdf, logcdf, logccdf, cdf, pdf, mean, insupport
using SpecialFunctions: loggamma, logbeta, digamma
using LogExpFunctions: logistic
using ForwardDiff
using QuadGK: quadgk

lfact(y) = loggamma(y + 1)

@testset "families follow R-INLA's parameterisations" begin
    # Each value is R-INLA's formula from inla-likelihood.c, written out.
    E, S = 1.7, 0.6
    for v in 0:2
        n = (v == 0 ? 1 : v == 1 ? E : S) * exp(1.2)
        μ = E * exp(0.4)
        @test loglik(Likelihood(NegativeBinomial; variant = v), 3, 0.4, [1.2], (E = E, scale = S)) ≈
              loggamma(3 + n) - loggamma(n) - lfact(3) + n * log(n / (n + μ)) + 3 * log(μ / (n + μ)) rtol = 1e-14
    end
    a, μ = 0.7 * exp(1.5), exp(0.2)
    @test loglik(Likelihood(Gamma), 1.3, 0.2, [1.5], (scale = 0.7,)) ≈
          -loggamma(a) + (a - 1) * log(1.3) + a * log(a) - a * (log(μ) + 1.3 / μ) rtol = 1e-14
    φ = 1.3 * exp(2.0)
    p = logistic(0.2)
    @test loglik(Likelihood(Beta), 0.3, 0.2, [2.0], (scale = 1.3,)) ≈
          -logbeta(p * φ, φ - p * φ) + (p * φ - 1) * log(0.3) + (φ - p * φ - 1) * log1p(-0.3) rtol = 1e-14
    ρ = logistic(-1.0)
    α, β = p * (1 - ρ) / ρ, (1 - p) * (1 - ρ) / ρ
    @test loglik(Likelihood(BetaBinomial), 3, 0.2, [-1.0], (Ntrials = 10,)) ≈
          lfact(10) - lfact(3) - lfact(7) + logbeta(3 + α, 7 + β) - logbeta(α, β) rtol = 1e-14
    ν = 2 + exp(1.2)
    f = sqrt(ν / (ν - 2) * exp(0.5) * 1.1)
    z = (1.7 - 0.3) * f
    @test loglik(Likelihood(TDist), 1.7, 0.3, [0.5, 1.2], (scale = 1.1,)) ≈
          loggamma((ν + 1) / 2) - loggamma(ν / 2) - log(π * ν) / 2 + log(f) - (ν + 1) / 2 * log1p(z^2 / ν) rtol = 1e-14
    τ = 1.4 * exp(0.5)
    @test loglik(Likelihood(LogNormal), 2.7, 0.3, [0.5], (scale = 1.4,)) ≈
          -log(2π) / 2 + log(τ) / 2 - τ * (0.3 - log(2.7))^2 / 2 - log(2.7) rtol = 1e-14
    @test loglik(Likelihood(Exponential), 2.7, 0.3, Float64[], (;)) ≈ 0.3 - exp(0.3) * 2.7 rtol = 1e-14
    αw, λ, y = exp(0.25), exp(0.3), 1.7
    @test loglik(Likelihood(Weibull), y, 0.3, [2.5], (;)) ≈ log(λ) + log(αw) + (αw - 1) * log(y) - λ * y^αw rtol = 1e-14
    @test loglik(Likelihood(Weibull; variant = 1), y, 0.3, [2.5], (;)) ≈
          αw * log(λ * y) + log(αw) - log(y) - (λ * y)^αw rtol = 1e-14
    αl = exp(0.8)
    @test loglik(Likelihood(LogLogistic), y, 0.3, [0.8], (;)) ≈
          log(λ) - (αl + 1) * log(y) + log(αl) - 2 * log1p(λ * y^(-αl)) rtol = 1e-14
    @test loglik(Likelihood(LogLogistic; variant = 1), y, 0.3, [0.8], (;)) ≈
          -αl * log(λ * y) + log(αl) - log(y) - 2 * log1p((λ * y)^(-αl)) rtol = 1e-14
    # Zero-inflated (type 1) and hurdle (type 0) Poisson, binomial, negative binomial.
    pz, μz = logistic(-0.8), 1.5 * exp(0.3)
    zip1, zip0 = Likelihood(ZeroInflated(Poisson())), Likelihood(Hurdle(Poisson()))
    @test loglik(zip1, 0, 0.3, [-0.8], (E = 1.5,)) ≈ log(pz + (1 - pz) * exp(-μz)) rtol = 1e-14
    @test loglik(zip1, 3, 0.3, [-0.8], (E = 1.5,)) ≈ log1p(-pz) + 3 * log(μz) - μz - lfact(3) rtol = 1e-14
    @test loglik(zip0, 0, 0.3, [-0.8], (E = 1.5,)) ≈ log(pz) rtol = 1e-14
    @test loglik(zip0, 3, 0.3, [-0.8], (E = 1.5,)) ≈ log1p(-pz) + 3 * log(μz) - μz - lfact(3) - log1p(-exp(-μz)) rtol = 1e-14
    πb = logistic(0.3)
    binomial(k) = lfact(7) - lfact(k) - lfact(7 - k) + k * log(πb) + (7 - k) * log1p(-πb)
    @test loglik(Likelihood(ZeroInflated(Binomial())), 0, 0.3, [-0.8], (Ntrials = 7,)) ≈
          log(pz + (1 - pz) * exp(binomial(0))) rtol = 1e-14
    @test loglik(Likelihood(Hurdle(Binomial())), 3, 0.3, [-0.8], (Ntrials = 7,)) ≈
          log1p(-pz) + binomial(3) - log1p(-(1 - πb)^7) rtol = 1e-13
    n = exp(1.1)
    nb(k) = loggamma(k + n) - loggamma(n) - lfact(k) + n * log(n / (n + μz)) + k * log(μz / (n + μz))
    @test loglik(Likelihood(ZeroInflated(NegativeBinomial())), 0, 0.3, [1.1, -0.8], (E = 1.5,)) ≈
          log(pz + (1 - pz) * exp(nb(0))) rtol = 1e-14
    @test loglik(Likelihood(Hurdle(NegativeBinomial())), 3, 0.3, [1.1, -0.8], (E = 1.5,)) ≈
          log1p(-pz) + nb(3) - log1p(-exp(nb(0))) rtol = 1e-14
end

@testset "R-INLA's defaults" begin
    h(F; kw...) = hyperparameters(Likelihood(F; kw...))
    @test Likelihood(NegativeBinomial).link == LogLink() && Likelihood(Gamma).link == LogLink()
    @test Likelihood(Beta).link == LogitLink() && Likelihood(TDist).link == IdentityLink()
    @test Likelihood(ZeroInflated(Binomial())).link == LogitLink()
    nb = only(h(NegativeBinomial))
    @test nb.prior == PCMGamma(7.0) && nb.initial == log(10) && nb.user_name == "size for the nbinomial observations (1/overdispersion)"
    t = h(TDist)
    @test [x.initial for x in t] == [0.0, 5.0] && t[2].prior == PCDof(15, 0.5) && to_user(t[2].transform, 0.0) == 3
    w = only(h(Weibull))
    @test w.initial == -2 && w.prior == PCAlphaW(5.0) && to_user(w.transform, 10.0) ≈ ℯ
    @test only(h(Gamma; survival = true)).initial == 0 && only(h(Gamma)).initial == log(100)
    @test only(h(Weibull; survival = true)).name == "alpha_intern for weibullsurv"
    @test [x.name for x in h(Hurdle(NegativeBinomial()))] ==
          ["log size for nbinomial_0 zero-inflated observations", "intern zero-probability parameter for zero-inflated nbinomial_0"]
    @test_throws ArgumentError Likelihood(Weibull; variant = 2)
    @test_throws ArgumentError Likelihood(Gamma; variant = 1)
end

@testset "analytic derivatives match AD" begin
    cases = [(Likelihood(NegativeBinomial; variant = 1), [0.0, 3.0, 11.0], [1.2], (E = [0.5, 1.0, 2.0], scale = [1.0, 1.0, 1.0])),
             (Likelihood(Gamma), [0.4, 1.3, 5.0], [1.5], (scale = [1.0, 0.5, 2.0],)),
             (Likelihood(TDist), [-3.0, 0.2, 4.0], [0.5, 1.0], (scale = [1.0, 2.0, 0.5],)),
             (Likelihood(LogNormal), [0.4, 1.3, 5.0], [0.3], (scale = [1.0, 0.5, 2.0],)),
             (Likelihood(Exponential), [0.4, 1.3, 5.0], Float64[], (;)),
             (Likelihood(Weibull), [0.4, 1.3, 5.0], [3.0], (;)),
             (Likelihood(Weibull; variant = 1), [0.4, 1.3, 5.0], [3.0], (;))]
    η = [-0.7, 0.2, 1.1]
    for (ℓ, y, θ, aux) in cases
        a = loglik_derivatives(ℓ, y, η, θ, aux, AnalyticDerivatives())
        b = loglik_derivatives(ℓ, y, η, θ, aux, AutomaticDerivatives())
        @test all(a[k] ≈ b[k] for k in 1:3)
    end
end

@testset "zero-inflated and hurdle distributions" begin
    for d in (ZeroInflated(Poisson(2.5), 0.3), Hurdle(Poisson(2.5), 0.3), ZeroInflated(NegativeBinomial(3, 0.4), 0.2),
              Hurdle(Binomial(8, 0.3), 0.4))
        @test sum(pdf(d, k) for k in 0:200) ≈ 1 rtol = 1e-12
        @test cdf(d, 4) ≈ sum(pdf(d, k) for k in 0:4) rtol = 1e-12
        @test mean(d) ≈ sum(k * pdf(d, k) for k in 0:200) rtol = 1e-12
        draws = rand(Xoshiro(3), d, 20_000)
        @test all(insupport.(Ref(d), draws))
        @test abs(Statistics.mean(draws) - mean(d)) < 0.05
    end
    @test pdf(Hurdle(Poisson(2.5), 0.3), 0) ≈ 0.3
    zi = Likelihood(ZeroInflated(Poisson()))
    @test family(zi) == ZeroInflatedFamily(PoissonFamily(false)) && zi.link == LogLink()
end

@testset "survival responses" begin
    d = Weibull(1.5, 2.0)
    F(t) = cdf(d, t)
    @test logpdf(d, SurvivalTime(1.3)) ≈ logpdf(d, 1.3)
    @test logpdf(d, SurvivalTime(1.3, 0)) ≈ log(1 - F(1.3))
    @test logpdf(d, SurvivalTime(1.3, 2)) ≈ log(F(1.3))
    @test logpdf(d, SurvivalTime(0.8, 3; time2 = 1.9)) ≈ log(F(1.9) - F(0.8))
    @test logpdf(d, SurvivalTime(1.3, 4; time2 = 1.9, truncation = 0.5)) ≈ logpdf(d, 1.3) - log(F(1.9) - F(0.5))
    # Left truncation conditions on survival to the entry time.
    @test logpdf(d, SurvivalTime(1.3; truncation = 0.4)) ≈ logpdf(d, 1.3) - log(1 - F(0.4))
    @test logpdf(d, SurvivalTime(1.3, 0; truncation = 0.4)) ≈ log((1 - F(1.3)) / (1 - F(0.4)))
    @test logpdf(d, SurvivalTime(1.3, 2; truncation = 0.4)) ≈ log((F(1.3) - F(0.4)) / (1 - F(0.4)))
    @test logpdf(d, SurvivalTime(0.8, 3; time2 = 1.9, truncation = 0.4)) ≈ log((F(1.9) - F(0.8)) / (1 - F(0.4)))
    # Far tails stay accurate (R-INLA clamps probabilities at 1.2e-10).
    @test logpdf(Exponential(1.0), SurvivalTime(50.0, 0)) ≈ -50
    @test logpdf(Exponential(1.0), SurvivalTime(49.0, 3; time2 = 50.0)) ≈ -49 + log1p(-exp(-1))
    @test_throws ArgumentError SurvivalTime(1.0, 5)
    @test_throws DomainError SurvivalTime(1.0; truncation = 2.0)
    @test_throws DomainError SurvivalTime(2.0, 3; time2 = 1.0)
    # The gamma CDF used for automatic differentiation.
    for (a, x) in ((0.5, 0.1), (3.0, 5.0), (30.0, 25.0), (0.3, 4.0))
        lp, lq = log_incomplete_gamma(a, x)
        @test lp ≈ logcdf(Gamma(a), x) rtol = 1e-12
        @test lq ≈ logccdf(Gamma(a), x) rtol = 1e-12
        h = 1e-5
        @test ForwardDiff.derivative(t -> last(log_incomplete_gamma(a, t)), x) ≈
              (logccdf(Gamma(a), x + h) - logccdf(Gamma(a), x - h)) / 2h rtol = 1e-7
        @test ForwardDiff.derivative(t -> last(log_incomplete_gamma(t, x)), a) ≈
              (logccdf(Gamma(a + h), x) - logccdf(Gamma(a - h), x)) / 2h rtol = 1e-6
    end
end

# log1mexp's own derivative rule overflows below -709.78, which made these
# automatic second derivatives NaN. Both log-likelihoods are -c·e^η plus terms
# that vanish (log S(a) = -e^η·aᵅ of the interval (a, b], and log(1 - p) =
# -e^η of the cloglog link), so f″ = f′.
@testset "automatic second derivatives far in the tails" begin
    for (ℓ, y, θ, aux) in ((Likelihood(Weibull; survival = true), [SurvivalTime(0.5, 3; time2 = 3.0)], [0.5], (;)),
                           (Likelihood(Binomial; link = CloglogLink()), [3.0], Float64[], (Ntrials = [4.0],)))
        f, df, ddf = loglik_derivatives(ℓ, y, [7.0], θ, aux, AutomaticDerivatives())
        @test only(ddf) ≈ only(df) rtol = 1e-12
    end
end

# Smooth log-densities written with `abs` (Distributions.jl's logistic, -|z|,
# and exponential power, |y - μ|, and DiffRules' rule for the logistic
# function, e^-|x|), differentiated by nested dual numbers at an exact zero,
# where ForwardDiff's levels took abs's two branches: the curvature at a zero
# residual had the wrong sign, the logistic's and the exponential power's at
# its initial power 2, and so had the logit link's third derivative at η = -0.
@testset "automatic derivatives at exact zeros" begin
    ℓ, θ, aux = Likelihood(Logistic), [0.3], (scale = 1.7,)
    s = sqrt(3) / (π * 1.7 * exp(0.3))
    for y in (0.0, 1.25), method in (AutomaticDerivatives(), AnalyticDerivatives())
        @test only(loglik_derivatives(ℓ, [y], [y], θ, aux, method)[3]) ≈ -1 / (2s^2)
    end
    @test observation_derivatives(ℓ, 1.25, 1.25, θ, aux, true).f2 ≈ -1 / (2s^2)
    ℓe, θe, auxe = Likelihood(PGeneralizedGaussian), [0.7, 0.0], (scale = 1.3,)
    @test only(loglik_derivatives(ℓe, [0.4], [0.4], θe, auxe, AutomaticDerivatives())[3]) ≈ -exp(0.7) * 1.3
    @test observation_derivatives(ℓe, 0.4, 0.4, θe, auxe, false).f3 == 0
    # The values are Distributions.jl's.
    for (y, η) in ((0.0, 0.0), (0.0, -0.0), (1.25, 0.4), (-0.3, 0.8))
        @test loglik(ℓ, y, η, θ, aux) === logpdf(distribution(ℓ, η, θ, aux), y)
        @test loglik(ℓe, y, η, θe, auxe) === logpdf(distribution(ℓe, η, θe, auxe), y)
    end
    D(f) = x -> ForwardDiff.derivative(f, x)
    σ‴ = D(D(D(e -> inverse_link(LogitLink(), e, nothing, nothing))))
    @test σ‴(-0.0) == σ‴(0.0) == -1 / 8
    beta_f3(η) = observation_derivatives(Likelihood(Beta), 0.3, η, [1.0], (scale = 1.0,), false).f3
    @test beta_f3(-0.0) == beta_f3(0.0)
end

@testset "likelihood priors" begin
    # Proper densities of the internal θ (the ranges hold all but ~1e-12 of
    # the mass; the Weibull prior has a cusp at α = 1).
    mass(p, points...) = first(quadgk(t -> exp(logdensity(p, t)), points...; rtol = 1e-11))
    @test mass(PCMGamma(7.0), -20, 0, 80) ≈ 1 rtol = 1e-8
    @test mass(PCDof(15, 0.5), -30, 0, 60) ≈ 1 rtol = 1e-8
    @test mass(PCAlphaW(5.0), -50, 0, 200) ≈ 1 rtol = 1e-8
    # P(ν < u) = α for the dof prior.
    @test mass(PCDof(15, 0.5), -30, log(15 - 2)) ≈ 0.5 rtol = 1e-8
    # The Student-t KLD: closed form and series against BigFloat, derivative by AD.
    bigkld(ν) = (b = big(ν); log(2 * big(π)) / 2 + big(1) / 2 - (b + 1) / 2 * (digamma((b + 1) / 2) - digamma(b / 2)) -
                 (loggamma(b / 2) + loggamma(big(0.5)) - loggamma((b + 1) / 2)) - log(b - 2) / 2)
    for ν in (2.5, 7.0, 19.0, 21.0, 150.0, 1e4)
        @test student_kld(ν) ≈ Float64(bigkld(ν)) rtol = 1e-11
        @test student_kld_derivative(ν) ≈ ForwardDiff.derivative(student_kld, ν) rtol = 1e-8
    end
    # The Weibull distance: series and closed form agree where they meet.
    for α in (1 / 1.1 - 1e-9, 1 / 1.1 + 1e-9, 1 / 0.9 - 1e-9, 1 / 0.9 + 1e-9)
        d, dd = weibull_distance(α)
        f = ForwardDiff.derivative(a -> first(weibull_distance(a)), α)
        @test abs(dd) ≈ abs(f) rtol = 1e-8
    end
    @test all(isfinite, weibull_distance(1.0)) && first(weibull_distance(1.0)) == 0
    # R-INLA's finite-difference version is close to the exact density.
    for θ in (-3.0, 2.0, 8.0)
        @test logdensity(PCAlphaW(5.0), θ, INLACompat()) ≈ logdensity(PCAlphaW(5.0), θ) atol = 1e-5
    end
    # R-INLA's pc.dof distance under INLACompat: its table below ν = 9, whose
    # divergences are too small near ν = 2, and its series above.
    @test inla_pc_dof_distance(3.0) < 0.99 * sqrt(2 * student_kld(3.0))
    @test inla_pc_dof_distance(12.0) ≈ sqrt(2 * student_kld(12.0)) rtol = 1e-9
    @test logdensity(PCDof(15, 0.5), log(20.0), INLACompat()) ≈ logdensity(PCDof(15, 0.5), log(20.0)) rtol = 1e-6
    # R-INLA's arithmetic for pc.mgamma, with its asymptotic tail above a
    # size of 10⁴, and pc.gamma, pc.mgamma at -θ. Its log n - ψ(n) and
    # log(ψ′(n) - 1/n) lose digits as the size n grows.
    for θ in (-3.0, 0.5, 2.3, 9.0, 9.5, 12.0)
        @test logdensity(PCMGamma(7.0), θ, INLACompat()) ≈ logdensity(PCMGamma(7.0), θ) atol = 1e-10
        @test logdensity(PCGamma(7.0), -θ, INLACompat()) == logdensity(PCMGamma(7.0), θ, INLACompat())
    end
end

@testset "transforms and links" begin
    for (t, θ) in ((LogitTransform(), 0.7), (ShiftedLogTransform(2.0), -0.4), (ScaledLogTransform(0.1), 3.0))
        @test to_internal(t, to_user(t, θ)) ≈ θ
        @test log_jacobian(t, θ) ≈ log(abs(ForwardDiff.derivative(s -> to_user(t, s), θ)))
    end
    for (link, η) in ((NegLogLink(), 0.7), (LogLogLink(), -0.3))
        @test linkfun(link, linkinv(link, η)) ≈ η
        @test IntegratedNestedLaplaceApproximation.mueta(link, η) ≈ ForwardDiff.derivative(e -> linkinv(link, e), η)
    end
    lp, l1mp = log_probabilities(LogLogLink(), 2.0)
    @test lp ≈ log(exp(-exp(-2.0))) && l1mp ≈ log1p(-exp(-exp(-2.0)))
    @test all(probabilities(ProbitLink(), 0.4) .≈ (cdf(Normal(), 0.4), cdf(Normal(), -0.4)))
end

@testset "support checks" begin
    @test_throws DomainError ObservationBlock(Likelihood(Beta), 1:2, [0.5, 1.5])
    @test_throws DomainError ObservationBlock(Likelihood(NegativeBinomial), 1:2, [1.0, -1.0])
    @test_throws DomainError ObservationBlock(Likelihood(BetaBinomial), 1:1, [6.0]; aux = (Ntrials = 5,))
    @test ObservationBlock(Likelihood(Weibull; survival = true), 1:2, [SurvivalTime(1.0), SurvivalTime(2.0, 0)]) isa
          ObservationBlock
end
