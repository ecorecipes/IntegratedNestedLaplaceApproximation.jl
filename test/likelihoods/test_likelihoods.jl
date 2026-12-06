using IntegratedNestedLaplaceApproximation: BinomialLogit, log_probabilities, logit_probability, loglik_derivatives,
    expansion, inla_stencil_derivatives, taylor_coefficients, hyperparameters, family, GaussianFamily, PoissonFamily,
    check_response
using Distributions: logpdf, cdf, mean, var
using SpecialFunctions: erfc
using DataFrames: DataFrame

bigprobit(η) = erfc(-big(η) / sqrt(big(2))) / 2

@testset "link helpers" begin
    # References (log p, log(1 - p)) in BigFloat, computed in log space from the
    # complementary probability: even 256-bit BigFloat rounds p to 1 for the
    # probit and cloglog links at η = 30.
    Φc(η) = erfc(big(η) / sqrt(big(2))) / 2                      # 1 - Φ(η)
    logΦ(η) = η < 0 ? log(Φc(-η)) : log1p(-Φc(η))
    refs = Dict(LogitLink() => η -> (-log1p(exp(-big(η))), -log1p(exp(big(η)))),
                ProbitLink() => η -> (logΦ(η), logΦ(-η)),
                CloglogLink() => η -> (log1p(-exp(-exp(big(η)))), -exp(big(η))))
    for (link, ref) in refs, η in (-30.0, -2.0, 0.0, 1.5, 30.0)
        lp, l1mp = log_probabilities(link, η)
        rlp, rl1mp = ref(η)
        @test lp ≈ rlp rtol = 1e-12 atol = floatmin(Float64)   # underflow to -0.0 is correct
        @test l1mp ≈ rl1mp rtol = 1e-12
        @test logit_probability(link, η) ≈ rlp - rl1mp rtol = 1e-12
    end
end

@testset "BinomialLogit" begin
    for (n, k, lp) in ((5, 0, 0.3), (5, 5, -1.0), (10, 3, 0.8), (1, 1, 2.0))
        d = BinomialLogit(n, lp)
        @test logpdf(d, k) ≈ logpdf(Binomial(n, 1 / (1 + exp(-lp))), k) rtol = 1e-13
        @test cdf(d, k) ≈ cdf(Binomial(n, 1 / (1 + exp(-lp))), k) rtol = 1e-13
    end
    # Stable where p rounds to 1: Binomial(10, p) would give -Inf here.
    d = BinomialLogit(10, 40.0)
    exact = log(big(10)) + 9 * log(1 / (1 + exp(-big(40.0)))) + log(1 / (1 + exp(big(40.0))))
    @test logpdf(d, 9) ≈ exact rtol = 1e-14
    @test logpdf(d, 11) == -Inf && logpdf(d, 2.5) == -Inf
    @test mean(d) ≈ 10 / (1 + exp(-40.0)) && var(BinomialLogit(4, 0.0)) == 1.0
    @test rand(Xoshiro(1), BinomialLogit(3, 0.0)) in 0:3
end

@testset "Likelihood construction" begin
    @test family(Likelihood(Poisson)) == PoissonFamily(false) && Likelihood(Poisson).link == LogLink()
    @test family(Likelihood(Poisson())) == PoissonFamily(false) && Likelihood(Poisson()).link == LogLink()
    @test Likelihood(Binomial; link = ProbitLink()).link == ProbitLink()
    g = Likelihood(Normal; precision = PCPrecision(1.0, 0.01))
    @test only(hyperparameters(g)).prior isa PCPrecision
    @test family(g) == GaussianFamily()
    @test_throws ArgumentError Likelihood(Poisson; precision = PCPrecision(1.0, 0.01))
end

@testset "log-likelihoods follow R-INLA's parameterisations" begin
    @test loglik(Likelihood(Normal), 1.3, 0.2, [2.0], (scale = 1.5,)) ≈
          logpdf(Normal(0.2, 1 / sqrt(1.5 * exp(2.0))), 1.3) rtol = 1e-15
    @test loglik(Likelihood(Poisson), 7, 1.1, Float64[], (E = 2.5,)) ≈ logpdf(Poisson(2.5 * exp(1.1)), 7) rtol = 1e-14
    @test loglik(Likelihood(Binomial), 3, 0.8, Float64[], (Ntrials = 10,)) ≈
          logpdf(Binomial(10, 1 / (1 + exp(-0.8))), 3) rtol = 1e-14
    @test loglik(Likelihood(Binomial; link = ProbitLink()), 2, 0.3, Float64[], (Ntrials = 4,)) ≈
          logpdf(Binomial(4, Float64(bigprobit(0.3))), 2) rtol = 1e-13
end

@testset "Poisson counts at exposure 0, as R-INLA's poisson" begin
    # R-INLA drops y log E at E = 0, leaving y log λ - log y!.
    ℓ = Likelihood(Poisson)
    @test loglik(ℓ, 1, 0.7, Float64[], (E = 0.0,)) ≈ 0.7 rtol = 1e-14
    @test loglik(ℓ, 3, 0.7, Float64[], (E = 0.0,)) ≈ 2.1 - log(6) rtol = 1e-14
    @test check_response(ℓ, 2, Float64[], (E = 0.0,), 1) === nothing
    @test_throws DomainError check_response(ℓ, 1.5, Float64[], (E = 0.0,), 1)
    @test_throws DomainError check_response(ℓ, 1, Float64[], (E = -1.0,), 1)
    # A point at exposure 0 adds η to the log-likelihood: the posterior of one
    # count more at another observation.
    data = DataFrame(y = [2, 0, 3, 1, 4], E = [1.0, 2.0, 1.5, 1.0, 2.5])
    points = vcat(data, DataFrame(y = [1], E = [0.0]))
    more = DataFrame(y = data.y .+ [1, 0, 0, 0, 0], E = data.E)
    for numerics in (ExactNumerics(), INLACompat())
        a, b = (inla(@inlaformula(y ~ 1), df; family = Poisson(), E = :E, numerics) for df in (points, more))
        @test a.summary_fixed.mean ≈ b.summary_fixed.mean rtol = 1e-6
        @test a.summary_fixed.sd ≈ b.summary_fixed.sd rtol = 1e-6
    end
    # R-INLA's fit of such data (compat_poisson_zero_exposure), bit for bit.
    g = load_golden("compat_poisson_zero_exposure")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), E = gvec(d.E), g = Int.(gvec(d.g)))
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E, numerics = INLACompat(), cmin = 0,
             dic = true, waic = true, cpo = true)
    test_bit_for_bit(r, o)
    @test close_within([r.dic.dic, r.waic.waic], [gscalar(o.dic.dic), gscalar(o.waic.waic)];
                       rtol = parity(0.0, STANDALONE_STAGE.criteria), what = "DIC, WAIC")
    @test criteria_match(r.cpo.cpo, gvec(o.cpo.cpo); what = "CPO")
end

@testset "derivative methods ($(nameof(typeof(method))))" for (method, tol) in (
        (AnalyticDerivatives(), 1e-14), (AutomaticDerivatives(), 1e-13), (FiniteDifferenceDerivatives(), 1e-6))
    y, η, E = [4.0, 0.0, 9.0], [0.3, -1.0, 2.0], [1.5, 2.0, 0.5]
    _, d1, d2 = loglik_derivatives(Likelihood(Poisson), y, η, Float64[], (E = E,), method)
    μ = E .* exp.(η)
    @test d1 ≈ y .- μ rtol = tol
    @test d2 ≈ -μ rtol = tol
    n = [7, 3, 1]
    yb = [3.0, 0.0, 1.0]
    _, b1, b2 = loglik_derivatives(Likelihood(Binomial), yb, η, Float64[], (Ntrials = n,), method)
    p = 1 ./ (1 .+ exp.(-η))
    @test b1 ≈ yb .- n .* p rtol = tol
    @test b2 ≈ -n .* p .* (1 .- p) rtol = tol
    yg, ηg, scale = [1.3, -0.2], [0.2, 0.4], [1.0, 3.0]
    _, g1, g2 = loglik_derivatives(Likelihood(Normal), yg, ηg, [2.0], (scale = scale,), method)
    τ = scale .* exp(2.0)
    @test g1 ≈ τ .* (yg .- ηg) rtol = tol
    @test g2 ≈ -τ rtol = tol
end

@testset "analytic derivatives fall back to AD" begin
    ℓ = Likelihood(Binomial; link = ProbitLink())
    args = (ℓ, [2.0, 0.0], [0.3, -1.2], Float64[], (Ntrials = [4, 2],))
    @test all(loglik_derivatives(args..., AnalyticDerivatives()) .≈ loglik_derivatives(args..., AutomaticDerivatives()))
end

@testset "expansion coefficients" begin
    ℓ = Likelihood(Poisson)
    y, x0, offset, w, aux = [4.0, 1.0], [0.7, -0.2], [0.2, 0.0], [2.0, 1.0], (E = [1.5, 3.0],)
    a, b, c = expansion(ℓ, y, x0, offset, Float64[], aux, w, ExactNumerics())
    for i in 1:2
        f(x) = w[i] * loglik(ℓ, y[i], offset[i] + x, Float64[], (E = aux.E[i],))
        μ = aux.E[i] * exp(offset[i] + x0[i])
        @test a[i] + b[i] * x0[i] - c[i] * x0[i]^2 / 2 ≈ f(x0[i]) rtol = 1e-14
        @test b[i] - c[i] * x0[i] ≈ w[i] * (y[i] - μ) rtol = 1e-13
        @test c[i] ≈ w[i] * μ rtol = 1e-13
    end
    ac, bc, cc = expansion(ℓ, y, x0, offset, Float64[], aux, w, INLACompat())
    @test ac ≈ a rtol = 1e-7
    @test bc ≈ b rtol = 1e-7
    @test cc ≈ c rtol = 1e-6
    @test taylor_coefficients(0.0, 1.0, 2.0, 0.5, 1.0; cmin = 0.0)[3] == 0.0
    @test taylor_coefficients(1.0, 1.0, NaN, 0.5, 3.0) == (0.0, 0.0, 3.0)
    q(x) = 2.0 - 3.0 * x + 0.75 * x^2
    @test collect(inla_stencil_derivatives(q, 0.4, 1.0)) ≈ [q(0.4), -3.0 + 1.5 * 0.4, 1.5] rtol = 1e-14
end
