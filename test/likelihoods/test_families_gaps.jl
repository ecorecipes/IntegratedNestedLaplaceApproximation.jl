using IntegratedNestedLaplaceApproximation: hyperparameters, likelihood_cdf, loglik_derivatives, inla_stencil_derivatives,
    compile, theta_names, AutomaticDerivatives, StatsModels, distribution, inla_mix_rule, expansion, in_criteria,
    FiniteDifferenceDerivatives, inla_dnchisq, noncentral_chisq_logpdf, binomial_mixture_probability, has_cdf,
    to_user, RangeTransform
using Distributions: logpdf, pdf, cdf, ccdf, logccdf, quantile, NoncentralChisq, Rician
using LogExpFunctions: logistic
using QuadGK: quadgk
using DataFrames: DataFrame
using ForwardDiff

@isdefined(gaps_family_spec) || include("family_goldens_gaps.jl")
@isdefined(m17_derivative_errors) || include("family_goldens_m17.jl")
@isdefined(family_standalone) || include("family_standalone.jl")

# η-derivatives by automatic differentiation against 5-point finite
# differences, and the θ-gradient likewise (in the hyperparameters `free`).
function check_gap_derivatives(ℓ, y, η, θ, aux; rtol = 1e-6, free = eachindex(θ))
    f, f1, f2 = only.(loglik_derivatives(ℓ, [y], [η], θ, aux, AutomaticDerivatives()))
    _, g1, g2 = inla_stencil_derivatives(t -> loglik(ℓ, y, t, θ, aux), η, 1e-3)
    @test f ≈ loglik(ℓ, y, η, θ, aux)
    @test f1 ≈ g1 rtol = rtol atol = 1e-8
    @test f2 ≈ g2 rtol = rtol atol = 1e-7
    gradient = ForwardDiff.gradient(t -> loglik(ℓ, y, η, t, aux), θ)
    for k in free
        _, gk, _ = inla_stencil_derivatives(t -> loglik(ℓ, y, η, [j == k ? t : θ[j] for j in eachindex(θ)], aux), θ[k], 1e-3)
        @test gradient[k] ≈ gk rtol = rtol atol = 1e-8
    end
end

hyper_specs(ℓ) = [(h.name, h.user_name, h.prior, h.initial, h.fixed) for h in hyperparameters(ℓ)]

@testset "ExtendedGeneralizedPareto: R-INLA's egp" begin
    # A distribution: normalised, its CDF, quantiles and the ξ → 0 limit.
    for ξ in (0.3, -0.3, 0.0), κ in (0.7, 1.3)
        d = ExtendedGeneralizedPareto(1.7, ξ, κ)
        upper = ξ < 0 ? -1.7 / ξ : Inf
        @test quadgk(y -> pdf(d, y), 0, 1.0, upper; rtol = 1e-12)[1] ≈ 1 rtol = 1e-8
        @test cdf(d, 1.1) ≈ quadgk(y -> pdf(d, y), 0, 1.1; rtol = 1e-12)[1] rtol = 1e-8
        @test cdf(d, quantile(d, 0.37)) ≈ 0.37 rtol = 1e-13
        @test ccdf(d, 0.8) ≈ 1 - cdf(d, 0.8) rtol = 1e-13
    end
    @test logpdf(ExtendedGeneralizedPareto(1.7, 1e-9, 1.3), 2.0) ≈ logpdf(ExtendedGeneralizedPareto(1.7, 0.0, 1.3), 2.0) rtol = 1e-8
    @test logpdf(ExtendedGeneralizedPareto(1.0, -0.25, 1.2), 4.5) == -Inf          # beyond -σ/ξ = 4
    @test cdf(ExtendedGeneralizedPareto(1.0, -0.25, 1.2), 4.5) == 1
    # κ = 1 is the generalised Pareto.
    @test logpdf(ExtendedGeneralizedPareto(1.4, 0.2, 1.0), 2.3) ≈ logpdf(GeneralizedPareto(0.0, 1.4, 0.2), 2.3) rtol = 1e-14
    # The family: exp(η) is the α-quantile, with R-INLA's names, priors and initial values.
    ℓ = Likelihood(ExtendedGeneralizedPareto; link = QuantileLink(0.75))
    @test hyper_specs(ℓ) == [("Intern tail parameter for egp observations", "Tail parameter for egp observations",
                              PCEgpTail(5.0, -0.5, 0.5), 0.0, false),
                             ("Intern shape parameter for egp observations", "Shape parameter for egp observations",
                              LogGamma(100.0, 100.0), 0.0, false)]
    @test hyperparameters(ℓ)[1].transform == RangeTransform(-0.5, 0.5)
    θ = [-0.6, 0.2]                                       # ξ < 0
    @test quantile(distribution(ℓ, 0.4, θ, (;)), 0.75) ≈ exp(0.4) rtol = 1e-14
    @test quantile(distribution(ℓ, 0.4, [0.0, 0.2], (;)), 0.75) ≈ exp(0.4) rtol = 1e-14    # ξ = 0
    check_gap_derivatives(ℓ, 1.3, 0.4, [0.5, 0.2], (;))
    check_gap_derivatives(ℓ, 1.3, 0.4, θ, (;))
    # Beyond the support (η ≤ η_c) the log-likelihood continues as a concave quadratic.
    ξ = to_user(RangeTransform(-0.5, 0.5), θ[1])
    ηc = log(-1.3 * ((1 - 0.75^(1 / exp(θ[2])))^(-ξ) - 1))
    @test isfinite(loglik(ℓ, 1.3, ηc - 0.5, θ, (;)))
    @test loglik(ℓ, 1.3, ηc - 0.5, θ, (;)) < loglik(ℓ, 1.3, ηc + 0.1, θ, (;))
    @test loglik(ℓ, 1.3, ηc + 0.1, θ, (;)) == logpdf(distribution(ℓ, ηc + 0.1, θ, (;)), 1.3)
    # INLACompat: R-INLA moves ξ = 0 to 2⁻²³ (where its (1 - α^{1/κ})^{-ξ} - 1
    # cancels to ~1e-9), and for ξ < 0 replaces the log-likelihood near the
    # end of the support by a moving quadratic expansion.
    ξ₀ = 2.0^-23
    σ₀ = exp(0.4) * ξ₀ / expm1(-ξ₀ * log1p(-0.75^(1 / exp(0.2))))
    @test loglik(ℓ, 1.3, 0.4, [0.0, 0.2], (;), INLACompat()) ≈
          logpdf(ExtendedGeneralizedPareto(σ₀, ξ₀, exp(0.2)), 1.3) rtol = 1e-8
    @test loglik(ℓ, 1.3, 0.4, θ, (;), INLACompat()) ≈ loglik(ℓ, 1.3, 0.4, θ, (;)) rtol = 1e-12
    # Below η_H = 0.9η_c (η_c < 0 here) R-INLA's closed-form expansion around
    # a point moving from η_H towards η_L = 0.99η_c.
    f(t) = loglik(ℓ, 1.3, t, θ, (;))
    ηH, ηL = 0.9ηc, 0.99ηc
    @test loglik(ℓ, 1.3, ηH + 0.01, θ, (;), INLACompat()) ≈ f(ηH + 0.01) rtol = 1e-12
    for η in (ηH - 0.05, ηc - 0.5)
        z = (ηH - η) / (ηH - ηL)
        ηe = ηH + (ηL - ηH) * z / (1 + z)
        c1, c2 = ForwardDiff.derivative(f, ηe), ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), ηe)
        @test loglik(ℓ, 1.3, η, θ, (;), INLACompat()) ≈ f(ηe) + (η - ηe) * (c1 + c2 * (η - ηe) / 2) rtol = 1e-10
    end
    # R-INLA's CDF is NaN beyond the support; here it is 1.
    @test likelihood_cdf(ℓ, 1.3, ηc - 0.5, θ, (;), INLACompat()) == 1
end

@testset "NoncentralChi: R-INLA's fmri and fmrisurv" begin
    # The norm of a ν-variate normal: Rician for ν = 2; normalised; its CDF.
    d = NoncentralChi(2, 1.3, 0.6)
    @test logpdf(d, 1.7) ≈ logpdf(Rician(1.3, 0.6), 1.7) rtol = 1e-13
    for ν in (1, 2, 4, 7)
        d = NoncentralChi(ν, 1.3, 0.6)
        @test quadgk(y -> pdf(d, y), 0, Inf)[1] ≈ 1 rtol = 1e-10
        @test cdf(d, 1.5) ≈ quadgk(y -> pdf(d, y), 0, 1.5)[1] rtol = 1e-10
        @test cdf(d, 1.5) ≈ cdf(NoncentralChisq(ν, (1.3 / 0.6)^2), (1.5 / 0.6)^2) rtol = 1e-12
    end
    # The upper tail keeps its precision where 1 - F underflows.
    d = NoncentralChi(4, 1.3, 0.6)
    @test isfinite(logccdf(d, 12.0)) && logccdf(d, 12.0) < -150
    @test logccdf(d, 3.0) ≈ log(ccdf(NoncentralChisq(4, (1.3 / 0.6)^2), (3.0 / 0.6)^2)) rtol = 1e-12
    # The family: λ = exp(η), precision τ = scale·exp(θ₁), ν = θ₂ fixed.
    ℓ = Likelihood(NoncentralChi)
    @test hyper_specs(ℓ) == [("Log precision for fmri", "Precision for fmri", LogGamma(10.0, 10.0), 0.0, false),
                             ("dof for fmri", "dof for fmri", GaussianPrior(0.0, 1.0), 4.0, true)]
    @test hyper_specs(Likelihood(NoncentralChi; survival = true))[1][1:2] == ("Log precision for fmrisurv",
                                                                               "Precision for fmrisurv")
    aux = (scale = 1.5,)
    @test loglik(ℓ, 2.0, 0.7, [log(3.0), 4.0], aux) ≈
          log(2 * 4.5 * 2.0) + logpdf(NoncentralChisq(4, 4.5 * exp(1.4)), 4.5 * 4.0) rtol = 1e-12
    check_gap_derivatives(ℓ, 2.0, 0.7, [log(3.0), 4.0], aux; rtol = 1e-5, free = 1:1)
    @test_throws ArgumentError ObservationBlock(Likelihood(NoncentralChi; dof = (fixed = false,)), [1], [2.0])
    # Survival responses: right-censored contributions by the series, with derivatives.
    ℓs = Likelihood(NoncentralChi; survival = true)
    y = SurvivalTime(3.0, 0)
    @test loglik(ℓs, y, 0.7, [log(3.0), 4.0], (scale = 1.0,)) ≈ log(ccdf(NoncentralChisq(4, 3 * exp(1.4)), 27.0)) rtol = 1e-12
    _, g1, _ = only.(loglik_derivatives(ℓs, [y], [0.7], [log(3.0), 4.0], (scale = 1.0,), AutomaticDerivatives()))
    _, h1, _ = inla_stencil_derivatives(t -> loglik(ℓs, y, t, [log(3.0), 4.0], (scale = 1.0,)), 0.7, 1e-4)
    @test g1 ≈ h1 rtol = 1e-7
    # INLACompat: R-INLA's inla_dnchisq, Fraser's approximation from √(x ncp) = 8·10⁴.
    @test inla_dnchisq(400.0, 4.0, 300.0) == noncentral_chisq_logpdf(4.0, 300.0, 400.0)
    @test inla_dnchisq(8.1e4, 4.0, 8.0e4) ≈ noncentral_chisq_logpdf(4.0, 8.0e4, 8.1e4) rtol = 1e-6
    @test inla_dnchisq(8.1e4, 4.0, 8.0e4) != noncentral_chisq_logpdf(4.0, 8.0e4, 8.1e4)
    @test loglik(ℓ, 2.0, 0.7, [log(3.0), 4.0], aux, INLACompat()) ≈ loglik(ℓ, 2.0, 0.7, [log(3.0), 4.0], aux) rtol = 1e-13
end

@testset "BinomialMixture: R-INLA's binomialmix" begin
    ℓ = Likelihood(BinomialMixture; covariates = 1)
    @test hyper_specs(ℓ) == [("beta$k for binomialmix observations", "beta$k for binomialmix observations",
                              GaussianPrior(0.0, 100.0), 0.0, false) for k in 1:3]
    # p = w₁p₁ + w₂p₂ + w₃p₃, β₃ common to the three predictors.
    y = MData(3, [0.5, -0.2, 1.0, 0.3, 0.4, 0.1, 0.2])
    β = [0.2, -0.3, 0.4]
    p = 0.1 * logistic(0.2 * 0.5 + 0.4 * 1.0) + 0.2 * logistic(-0.3 * -0.2 + 0.4 * 0.3) + 0.7 * logistic(0.6 + 0.4 * 0.4)
    @test binomial_mixture_probability(ℓ, y, 0.6, β, (Ntrials = 7,)) ≈ p rtol = 1e-15
    @test loglik(ℓ, y, 0.6, β, (Ntrials = 7,)) ≈ logpdf(Binomial(7, p), 3) rtol = 1e-14
    @test likelihood_cdf(ℓ, y, 0.6, β, (Ntrials = 7,), ExactNumerics()) ≈ cdf(Binomial(7, p), 3) rtol = 1e-14
    @test loglik(ℓ, MData(0, y.x), 0.6, β, (Ntrials = 0,)) == 0                   # no trials: no information
    for numerics in (ExactNumerics(), INLACompat())                                # R-INLA's PIT is unset there
        @test likelihood_cdf(ℓ, MData(0, y.x), 0.6, β, (Ntrials = 0,), numerics) == 1
        @test loglik(ℓ, MData(0, y.x), 0.6, β, (Ntrials = 0.0,), numerics) == 0
    end
    check_gap_derivatives(ℓ, y, 0.6, β, (Ntrials = 7,))
    # Probit link, and no simple covariates (m = 0): p₁, p₂ from β₁ alone.
    ℓ0 = Likelihood(BinomialMixture; link = ProbitLink())
    y0 = MData(2, [0.5, -1.0, 0.3, 0.2, 0.3])
    p0 = 0.2 * cdf(Normal(), 0.25) + 0.3 * cdf(Normal(), -0.5) + 0.5 * cdf(Normal(), 0.1 + 0.15)
    @test loglik(ℓ0, y0, 0.1, [0.5], (Ntrials = 4,)) ≈ logpdf(Binomial(4, p0), 2) rtol = 1e-14
    # The number of covariates comes from the responses, and the data are checked.
    df = DataFrame(Y = mdata([2, 1, 3], [0.1 0.2 0.3 0.4 0.5; 0.2 0.1 0.0 -0.1 0.3; 1.0 0.0 0.5 0.2 0.1],
                             [0.1 0.2; 0.0 0.3; 0.2 0.2]), x = [0.5, -1.0, 0.2], n = [4, 5, 6])
    model = compile(StatsModels.@formula(Y ~ 1 + x), df; family = BinomialMixture, Ntrials = :n).model
    @test length(theta_names(model)) == 3
    block(y; n = [5]) = ObservationBlock(ℓ, [1], [y]; aux = (Ntrials = n,))
    @test_throws DimensionMismatch block(MData(3, [0.5, 0.2, 0.1]))
    @test_throws DomainError block(MData(3, [0.5, -0.2, 1.0, 0.3, 0.4, 0.6, 0.5]))       # w₁ + w₂ > 1
    @test_throws ArgumentError block(MData([3, 5], y.x))                                # Ntrials is auxiliary data
    @test_throws DomainError block(MData(6, y.x))
    @test_throws ArgumentError block(3.0)
end

# Under INLACompat binomialmix's log-likelihood is R-INLA's bit for bit, and
# so are its derivatives at R-INLA's modes (ll.info, 5-point finite differences).
@testset "BinomialMixture golden: derivatives at R-INLA's modes" begin
    g, formula, df, kwargs = gaps_family_spec("binomialmix")
    model = compile(formula, df; kwargs...).model
    @test m17_derivative_errors(g, model, INLACompat()) == (gradient = 0.0, hessian = 0.0)
end

@testset "ZeroNInflated type 2: R-INLA's zeroninflatedbinomial2" begin
    ℓ = Likelihood(ZeroNInflated(Binomial()); type = 2)
    @test hyper_specs(ℓ) == [("intern alpha$k parameter for zero-n-inflated binomial_2",
                              "alpha$k parameter for zero-n-inflated binomial_2", GaussianPrior(-1.0, 0.2), -1.0, false)
                             for k in 1:2]
    θ = [-0.7, 0.2]
    probabilities = [exp(loglik(ℓ, k, 0.3, θ, (Ntrials = 6,))) for k in 0:6]
    @test sum(probabilities) ≈ 1 rtol = 1e-14
    # R-INLA's probabilities, divided by the mass p₁ + p₂ - p₁p₂ they leave.
    π = logistic(0.3)
    p1, p2 = π^exp(θ[1]), (1 - π)^exp(θ[2])
    Z = p1 + p2 - p1 * p2
    @test probabilities[3] ≈ p1 * p2 * pdf(Binomial(6, π), 2) / Z rtol = 1e-14
    @test probabilities[1] ≈ ((1 - p1) * p2 + p1 * p2 * pdf(Binomial(6, π), 0)) / Z rtol = 1e-14
    @test probabilities[7] ≈ ((1 - p2) * p1 + p1 * p2 * pdf(Binomial(6, π), 6)) / Z rtol = 1e-14
    @test likelihood_cdf(ℓ, 2, 0.3, θ, (Ntrials = 6,), ExactNumerics()) ≈ sum(probabilities[1:3]) rtol = 1e-14
    check_gap_derivatives(ℓ, 0, 0.3, θ, (Ntrials = 6,))
    @test hyper_specs(Likelihood(ZeroNInflated(Binomial())))[1][1] == "intern alpha0 parameter for zero-n-inflated binomial_3"
    @test_throws ArgumentError Likelihood(ZeroNInflated(Binomial()); type = 1)
end

@testset "FancyLikelihood: R-INLA's fl" begin
    ℓ = Likelihood(FancyLikelihood)
    @test isempty(hyperparameters(ℓ)) && !in_criteria(ℓ) && !has_cdf(ℓ)
    # The Poisson in fl's terms.
    poisson = MData([-log(factorial(3)), 3, 0, 0, 1, 0, 1, 0, 0])
    @test loglik(ℓ, poisson, 0.4, Float64[], (;)) ≈ logpdf(Poisson(exp(0.4)), 3) rtol = 1e-14
    # All terms.
    c = [0.1, 0.2, 1.5, 0.3, 0.7, 0.1, 0.4, 0.8, -1.3]
    f(η) = c[1] + c[2] * η - c[3] / 2 * (c[4] - η)^2 - c[5] * exp(c[6] + c[7] * η) - c[8] * log((exp(c[9] * η) - 1) / (sign(c[9]) * η))
    for η in (0.4, -2.0, 30.0)
        @test loglik(ℓ, MData(c), η, Float64[], (;)) ≈ f(η) rtol = 1e-13
        @test loglik(ℓ, MData(c), η, Float64[], (;), INLACompat()) ≈ f(η) rtol = 1e-13
    end
    # At η = 0 the last term is its limit (R-INLA: infinite), under both numerics.
    @test loglik(ℓ, MData(c), 0.0, Float64[], (;)) ≈ f(1e-9) rtol = 1e-8
    @test loglik(ℓ, MData(c), 0.0, Float64[], (;), INLACompat()) ≈ f(1e-9) rtol = 1e-8
    check_gap_derivatives(ℓ, MData(c), 0.4, Float64[], (;))
    # The curvature is not clamped by cmin (R-INLA's fl), a convex term keeps c < 0.
    convex = MData([0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, _, cc = expansion(ℓ, [convex], [0.3], [0.0], Float64[], (;), [1.0], FiniteDifferenceDerivatives(); cmin = 0.0)
    @test only(cc) ≈ -2.0 rtol = 1e-6
    @test_throws DimensionMismatch ObservationBlock(ℓ, [1], [MData([1.0, 2.0])])
    @test_throws ArgumentError ObservationBlock(ℓ, [1], [MData([0.1, missing, 0, 0, 1, 0, 1, 0, 0])])
    @test_throws ArgumentError ObservationBlock(ℓ, [1], [2.0])
end

@testset "IIDLogitBeta and LogGammaFrailty: densities of the predictor" begin
    ℓ = Likelihood(IIDLogitBeta)
    @test hyper_specs(ℓ) == [("Log a parameter for iid-beta", "a parameter for iid-beta", LogGamma(1.0, 1.0), 1.0, false),
                             ("Log b parameter for iid-beta", "b parameter for iid-beta", LogGamma(1.0, 1.0), 1.0, false)]
    θ = [log(2.0), log(3.0)]
    @test quadgk(η -> exp(loglik(ℓ, 0.0, η, θ, (;))), -Inf, Inf)[1] ≈ 1 rtol = 1e-10
    @test loglik(ℓ, 0.0, 0.4, θ, (;)) ≈ logpdf(Beta(2, 3), logistic(0.4)) + log(logistic(0.4) * logistic(-0.4)) rtol = 1e-14
    @test loglik(ℓ, 5.0, 0.4, θ, (;)) == loglik(ℓ, 0.0, 0.4, θ, (;))             # the response is ignored
    check_gap_derivatives(ℓ, 0.0, 0.4, θ, (;))
    ℓ = Likelihood(LogGammaFrailty)
    @test hyper_specs(ℓ) == [("log precision for the gamma frailty", "precision for the gamma frailty",
                              LogGamma(1.0, 5e-5), 4.0, false)]
    @test quadgk(η -> exp(loglik(ℓ, 0.0, η, [log(2.5)], (;))), -Inf, Inf)[1] ≈ 1 rtol = 1e-10
    @test loglik(ℓ, 0.0, 0.3, [log(2.5)], (;)) ≈ logpdf(Gamma(2.5, 1 / 2.5), exp(0.3)) + 0.3 rtol = 1e-14
    check_gap_derivatives(ℓ, 0.0, 0.3, [log(2.5)], (;))
    @test !has_cdf(ℓ)
    @test_throws ArgumentError ObservationBlock(ℓ, [1], [NaN])
end

@testset "Mix: R-INLA's control.mix" begin
    # Names, priors and initial values; the mixture's precision comes last.
    @test hyper_specs(Mix(Poisson(), :gaussian)) == [("Log precision for the Gaussian mix", "Precision for the Gaussian mix",
                                                     PCPrecision(1.0, 0.01), 0.0, false)]
    @test hyper_specs(Mix(Poisson(), :loggamma)) == [("Log precision for the LogGamma mix", "Precision for the LogGamma mix",
                                                     PCMGamma(4.8), 4.0, false)]
    m = Mix(Normal(), :mloggamma; precision = (initial = 2.0,))
    @test [h.name for h in hyperparameters(m)] == ["Log precision for the Gaussian observations",
                                                   "Log precision for the mLogGamma mix"]
    @test hyperparameters(m)[2].initial == 2.0
    # A Poisson with a log-gamma frailty is a negative binomial, exactly; R-INLA's
    # Simpson rule over the 0.0005 to 0.9995 quantiles of log G is off by ~1e-3.
    m = Mix(Poisson(), :loggamma)
    for y in (0, 4, 11)
        exact = logpdf(NegativeBinomial(3.0, 3.0 / (3.0 + exp(0.8))), y)
        @test loglik(m, y, 0.8, [log(3.0)], (E = 1.0,)) ≈ exact rtol = 1e-10
        @test loglik(m, y, 0.8, [log(3.0)], (E = 1.0,), INLACompat()) ≈ exact rtol = 1e-2
        @test likelihood_cdf(m, y, 0.8, [log(3.0)], (E = 1.0,), ExactNumerics()) ≈
              cdf(NegativeBinomial(3.0, 3.0 / (3.0 + exp(0.8))), y) rtol = 1e-9
    end
    _, f1, f2 = only.(loglik_derivatives(m, [4], [0.8], [log(3.0)], (E = 1.0,), AutomaticDerivatives()))
    nb(t) = logpdf(NegativeBinomial(3.0, 3.0 / (3.0 + exp(t))), 4)
    @test f1 ≈ ForwardDiff.derivative(nb, 0.8) rtol = 1e-9
    @test f2 ≈ ForwardDiff.derivative(t -> ForwardDiff.derivative(nb, t), 0.8) rtol = 1e-8
    # At a small precision the integral reaches where E λ underflows, whose
    # derivatives are finite (y = 0 gave NaN, and a fit ended at a wrong mode).
    _, z1, z2 = only.(loglik_derivatives(m, [0], [0.5], [log(0.3)], (E = 1.0,), AutomaticDerivatives()))
    nb0(t) = logpdf(NegativeBinomial(0.3, 0.3 / (0.3 + exp(t))), 0)
    @test z1 ≈ ForwardDiff.derivative(nb0, 0.5) rtol = 1e-8
    @test z2 ≈ ForwardDiff.derivative(t -> ForwardDiff.derivative(nb0, t), 0.5) rtol = 1e-7
    # mloggamma divides the mean by G.
    @test loglik(Mix(Poisson(), :mloggamma), 4, 0.8, [log(3.0)], (E = 1.0,)) ≈
          log(quadgk(g -> pdf(Poisson(exp(0.8) / g), 4) * pdf(Gamma(3.0, 1 / 3.0), g), 0, Inf)[1]) rtol = 1e-10
    # R-INLA's rules: weights summing to one; Gauss–Hermite and Simpson agree closely.
    for model in (:gaussian, :loggamma, :mloggamma)
        u, w = inla_mix_rule(Mix(Poisson(), model), 2.5)
        @test sum(w) ≈ 1 rtol = 1e-12
    end
    q = Mix(Binomial(), :gaussian; integrator = :quadrature)
    s = Mix(Binomial(), :gaussian)
    exact = log(quadgk(u -> pdf(Binomial(5, logistic(0.3 + u)), 2) * pdf(Normal(0, sqrt(1 / 2)), u), -Inf, Inf)[1])
    @test loglik(q, 2, 0.3, [log(2.0)], (Ntrials = 5,)) ≈ exact rtol = 1e-10
    @test loglik(q, 2, 0.3, [log(2.0)], (Ntrials = 5,), INLACompat()) ≈ exact rtol = 1e-8
    @test loglik(s, 2, 0.3, [log(2.0)], (Ntrials = 5,), INLACompat()) ≈ exact rtol = 1e-6
    @test_throws ArgumentError Mix(Poisson(), :loggamma; integrator = :quadrature)
    @test_throws ArgumentError Mix(Poisson(), :student)
    @test_throws ArgumentError Mix(Poisson(), :gaussian; npoints = 3)
end

# Goldens (test/reference/R/likelihood_families_gaps.R). Tolerances, from the
# size of R-INLA's own approximations and noise:
# * loggammafrailty: R-INLA's a(log a + η - exp(η)) - log Γ(a) adds terms of
#   size a log a ≈ 10⁶ at the precisions the posterior reaches, so its slopes
#   carry ~1e-6 of rounding;
# * mix_mloggamma: Gaussian observations of precision up to e⁶ with a wide
#   log-gamma mixture, a sharp integrand for R-INLA's 51-point Simpson rule.
#   At the configurations of large precision R-INLA's Newton iterations stop
#   where the log posterior's slope in x is up to 7e-3, and there the log
#   posteriors differ by up to 5e-7 (relative).
gaps_log_posterior_tolerance(name) = name == "mix_mloggamma" ? 1e-6 : name == "loggammafrailty" ? 1e-10 : 1e-12
gaps_gradient_tolerance(name) = name == "loggammafrailty" ? 5e-6 : 1e-9
gaps_hessian_tolerance(name) = 5e-4
# Families whose log-likelihood R-INLA approximates (or evaluates with a bug):
# their derivatives are compared under INLACompat.
const GAPS_COMPAT_LIKELIHOODS = ("egp", "egp_negative", "zeroninflatedbinomial2", "loggammafrailty", "mix_loggamma",
                                 "mix_mloggamma", "mix_gaussian", "fmri", "fmrisurv", "fl")
# Those in R-INLA's arithmetic: their derivatives are R-INLA's bit for bit.
const GAPS_COMPAT_ARITHMETIC = ("egp", "egp_negative", "zeroninflatedbinomial2", "loggammafrailty", "mix_loggamma",
                                "mix_mloggamma", "mix_gaussian", "fmri", "fmrisurv", "fl")
# From x = 0 the Newton iterations of egp (with either tail; with a negative
# one since R-INLA's step of the finite differences is 10⁻³,
# fix/136-likelihood-derivative-step-rounding-noise), and of models whose
# log-likelihood is sharp, stop elsewhere than R-INLA's, which start from the
# mode at its previous θ; they start from R-INLA's mode at its θ mode.
const GAPS_WARM_LAPLACE = ("egp", "egp_negative", "fmri", "mix_mloggamma")

@testset "Gap family golden: model, names and log posterior ($name)" for name in GAPS_FAMILY_GOLDENS
    g, formula, df, kwargs = gaps_family_spec(name)
    model = compile(formula, df; kwargs...).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test theta_names(model) == m17_intern_names(g.output)
    @test theta_names(model; user = true) == m17_user_names(g.output)
    @test maximum(m17_log_posterior_errors(g, model)) < gaps_log_posterior_tolerance(name)
end

@testset "Gap family golden: derivatives at R-INLA's modes ($name)" for name in GAPS_FAMILY_GOLDENS
    g, formula, df, kwargs = gaps_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst = m17_derivative_errors(g, model, name in GAPS_COMPAT_LIKELIHOODS ? INLACompat() : ExactNumerics())
    if name in GAPS_COMPAT_ARITHMETIC
        test_exact_derivatives(worst)
    else
        @test worst.gradient < gaps_gradient_tolerance(name)
        @test worst.hessian < gaps_hessian_tolerance(name)
    end
end

@testset "Gap family golden: Laplace at R-INLA's configurations ($name)" for name in GAPS_FAMILY_GOLDENS
    g, formula, df, kwargs = gaps_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst = m17_laplace_errors(g, model; warm = name in GAPS_WARM_LAPLACE)
    @test worst.mode < (name == "mix_mloggamma" ? 3e-5 : 1e-5)
    @test worst.Q < (name == "mix_mloggamma" ? 3e-4 : 3e-5)
    @test worst.log_posterior < 5e-5
end
