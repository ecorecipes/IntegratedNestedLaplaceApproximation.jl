using IntegratedNestedLaplaceApproximation: distribution, inverse_link, hyperparameters, lambert_w0, log_bell_ratio,
    logdensity
using Distributions: logpdf, pdf, cdf, mean
using LogExpFunctions: logistic
using QuadGK: quadgk
using ForwardDiff

@isdefined(m17_family_spec) || include("family_goldens_m17.jl")
@isdefined(family_standalone) || include("family_standalone.jl")

# Tolerances, from the sizes of R-INLA's own approximations and noise:
# * agaussian, ggaussian: Gaussian data, whose log posterior R-INLA rebuilds
#   with a finite-difference stencil (noise ~1e-7 absolute; see the
#   Gaussian-data tests of test_golden_likelihoods.jl);
# * Hessians: R-INLA's are 5-point finite differences (step 1e-3) of its
#   log-likelihoods, whose rounding (its fast lgamma's jitters by tens of
#   ulps, for example) they amplify; the families in R-INLA's arithmetic
#   (M17_COMPAT_ARITHMETIC) reproduce them bit for bit;
# * exppower: |y - μ|^β is not smooth at y = μ, where R-INLA's
#   finite-difference curvature (and hence the Laplace precision) moves
#   quickly with η;
# * the others: where the log-likelihood is not R-INLA's arithmetic, the log
#   posteriors agree to rounding, a unit in the last place, and to the bit
#   only by chance.
m17_log_posterior_tolerance(name) = name in ("agaussian", "ggaussian") ? 3e-8 : 1e-10
# Families whose log-likelihood R-INLA approximates (or, for exppower,
# differentiates inaccurately), and those whose log-likelihood INLACompat
# computes in R-INLA's arithmetic: their derivatives are compared under
# INLACompat, those of the latter bit for bit.
const M17_COMPAT_ARITHMETIC = ("xbinomial", "binomial_variant1", "cbinomial", "nbinomial2", "zeroinflatedcenpoisson0",
                               "zeroinflatedcenpoisson1",
                               "nzpoisson", "poisson_special1", "zeroinflatednbinomial1strata2",
                               "zeroinflatednbinomial1strata3", "tstrata", "cennbinomial2", "tpoisson",
                               "zeroinflatedbetabinomial0", "zeroinflatedbetabinomial1", "zeroinflatedbetabinomial2",
                               "bell", "dgp", "qloglogistic", "qloglogisticsurv", "logistic", "stochvolln", "npoisson",
                               "gpoisson", "gpoisson_p", "simplex", "betabinomialna", "logperiodogram", "dgompertzsurv",
                               "stochvolsn", "binomial_cloglog", "binomial_ccloglog", "nbinomial_variant1",
                               "exponentialsurv_neglog", "gammacount", "gammacountmean", "exppower", "gaussianjw",
                               "rcpoisson", "qkumar", "obeta", "ggaussianS", "zeroninflatedbinomial3", "mgamma",
                               "mgammasurv", "gammasv", "gammajw", "gammajwsurv", "binomial_loglog", "binomial_cauchit",
                               "gamma_inverse")
# ggaussian's derivatives are those of R-INLA's Gaussian-data shortcut, not
# its finite differences.
const M17_COMPAT_LIKELIHOODS = ("ggaussian", M17_COMPAT_ARITHMETIC...)

@testset "M17 family golden: model, names and log posterior ($name)" for name in M17_FAMILY_GOLDENS
    g, formula, df, kwargs = m17_family_spec(name)
    model = compile(formula, df; kwargs...).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test theta_names(model) == m17_intern_names(g.output)
    @test theta_names(model; user = true) == m17_user_names(g.output)
    errors = m17_log_posterior_errors(g, model)
    @test !isempty(errors)
    @test maximum(errors) < m17_log_posterior_tolerance(name)
end

@testset "M17 family golden: derivatives at R-INLA's modes ($name)" for name in M17_FAMILY_GOLDENS
    g, formula, df, kwargs = m17_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst = m17_derivative_errors(g, model, name in M17_COMPAT_LIKELIHOODS ? INLACompat() : ExactNumerics())
    if name in M17_COMPAT_ARITHMETIC
        test_exact_derivatives(worst)
    else
        @test worst.gradient < 1e-9
        @test worst.hessian < 5e-4
    end
end

@testset "M17 family golden: Laplace at R-INLA's configurations ($name)" for name in M17_FAMILY_GOLDENS
    g, formula, df, kwargs = m17_family_spec(name)
    model = compile(formula, df; kwargs...).model
    # From x = 0 the logistic model's Newton iterations need R-INLA's
    # trust-region restart, which stops at a damped point, and cennbinomial2's
    # meet its censored tail where it underflows; start from R-INLA's mode at
    # its θ mode instead, as its integration does.
    worst = m17_laplace_errors(g, model; warm = name in ("logistic", "cennbinomial2"))
    # R-INLA's Newton iterations stop at an RMS step of 2.5e-6.
    @test worst.mode < 1e-5
    @test worst.Q < (name == "exppower" ? 1e-4 : 3e-5)
    @test worst.log_posterior < 5e-5
end

@testset "M17: distributions" begin
    # Gamma-count with α = 1 is the Poisson; probabilities sum to one.
    @test [pdf(GammaCount(1.0, 2.5), y) for y in 0:6] ≈ [pdf(Poisson(2.5), y) for y in 0:6] rtol = 1e-13
    d = GammaCount(0.6, 3.0)
    @test sum(pdf(d, y) for y in 0:200) ≈ 1 rtol = 1e-12
    @test cdf(d, 4) ≈ sum(pdf(d, y) for y in 0:4) rtol = 1e-12
    @test sum(pdf(GeneralizedPoisson(2.0, 0.7, 1.4), y) for y in 0:500) ≈ 1 rtol = 1e-12
    # Bell: B₅ = 52, mean λ e^λ, W₀ the inverse of w eʷ.
    @test exp(log_bell_ratio(5)) * factorial(5) ≈ 52 rtol = 1e-14
    b = Bell(0.8)
    @test sum(pdf(b, y) for y in 0:100) ≈ 1 rtol = 1e-12
    @test sum(y * pdf(b, y) for y in 0:100) ≈ mean(b) rtol = 1e-12
    @test lambert_w0(3.7) * exp(lambert_w0(3.7)) ≈ 3.7 rtol = 1e-15
    @test ForwardDiff.derivative(lambert_w0, 3.7) ≈ lambert_w0(3.7) / (3.7 * (1 + lambert_w0(3.7))) rtol = 1e-14
    # INLACompat's R-INLA Lambert W (its spline and a Newton step, GSL's above
    # e²⁰) and log Bell numbers (tabulated to 512, then on demand).
    for x in (1e-6, 0.3, 3.7, 1e5, 1e9, 1e12)
        @test IntegratedNestedLaplaceApproximation.inla_lambert_w0(x) ≈ lambert_w0(x) rtol = 1e-13
    end
    for n in (0, 1, 7, 300, 512, 513, 700)
        @test IntegratedNestedLaplaceApproximation.inla_log_bell(n) ≈ log_bell_ratio(n) rtol = 1e-12 atol = 1e-12
    end
    # Clustered binomial with clusters of one is the binomial.
    @test [pdf(ClusteredBinomial(7, 1, 0.3), y) for y in 0:7] ≈ [pdf(Binomial(7, 0.3), y) for y in 0:7] rtol = 1e-13
    @test pdf(ClusteredBinomial(7, 3, 0.3), 2) ≈ pdf(Binomial(7, 1 - 0.7^3), 2) rtol = 1e-13
    # Zero- and N-inflation, one-inflation and rounding.
    z = ZeroNInflated(Binomial(6, 0.4), 0.1, 0.2)
    @test sum(pdf(z, y) for y in 0:6) ≈ 1 rtol = 1e-14
    @test pdf(z, 6) ≈ 0.2 + 0.7 * pdf(Binomial(6, 0.4), 6)
    o = OneInflated(truncated(Poisson(1.3); lower = 1), 0.3)
    @test sum(pdf(o, y) for y in 1:60) ≈ 1 rtol = 1e-14
    @test sum(pdf(RoundedNormal(3.2, 1.7), y) for y in -20:30) ≈ 1 rtol = 1e-14
    # xbinomial: the binomial coefficient of the integer parts, for real y and n.
    x = XBinomial(6.4, 0.3)
    @test logpdf(x, 2.5) ≈ log(binomial(6, 2)) + 2.5 * log(0.3) + 3.9 * log(0.7) rtol = 1e-14
    @test logpdf(XBinomial(6, 0.3), 2) ≈ logpdf(Binomial(6, 0.3), 2) rtol = 1e-14
end

@testset "M17: families" begin
    # Binomial variant 1: the n - y failures before the y-th success.
    ℓ = Likelihood(Binomial; variant = 1)
    p = logistic(0.4)
    @test loglik(ℓ, 3, 0.4, Float64[], (Ntrials = 8,)) ≈ logpdf(NegativeBinomial(3, p), 5) rtol = 1e-13
    @test loglik(Likelihood(XBinomial; variant = 1), 3, 0.4, Float64[], (Ntrials = 8, scale = 1.0)) ≈
          logpdf(NegativeBinomial(3, p), 5) rtol = 1e-13
    # nbinomial2: y failures before Ntrials successes.
    @test loglik(Likelihood(NegativeBinomial2), 4, 0.4, Float64[], (Ntrials = 3,)) ≈ logpdf(NegativeBinomial(3, p), 4)
    # npoisson: exact rounded-normal probabilities; R-INLA's Simpson rule under INLACompat.
    np = Likelihood(Poisson; normal_approximation = true)
    μ = 1.7 * exp(0.9)
    exact = log(cdf(Normal(μ, sqrt(μ)), 4.5) - cdf(Normal(μ, sqrt(μ)), 3.5))
    @test loglik(np, 4, 0.9, Float64[], (E = 1.7,)) ≈ exact rtol = 1e-13
    φ(y) = pdf(Normal(μ, sqrt(μ)), y)
    @test loglik(np, 4, 0.9, Float64[], (E = 1.7,), INLACompat()) ≈ log((φ(3.5) + 4φ(4) + φ(4.5)) / 6) rtol = 1e-13
    # Zero-inflated censored Poisson: the interval must exclude zero, as in R-INLA.
    zc = Likelihood(ZeroInflated(CensoredPoisson()))
    @test_throws DomainError loglik(zc, 1, 0.2, [-1.0], (E = 1.0, low = 0.0, high = 3.0))
    # Far in the upper tail, P(Y ≤ high) - P(Y < low) would cancel to 0 (the
    # official R-INLA's, fix/010-censored-tail-cancellation); both numerics take the interval's
    # probability itself.
    far = (E = 1.0, low = 30.0, high = 35.0)
    for numerics in (ExactNumerics(), INLACompat()), z in (zc, Likelihood(Hurdle(CensoredPoisson())))
        @test loglik(z, 32, 0.0, [-1.0], far, numerics) ≈ loglik(z, 32, 0.0, [-1.0], far) rtol = 1e-12
        @test isfinite(loglik(z, 32, 0.0, [-1.0], far, numerics))
    end
    # Strata: one zero probability or size per stratum; strata beyond the precisions fail.
    zs = Likelihood(ZeroInflated(NegativeBinomial()); strata = :probability)
    @test count(h -> !h.fixed, hyperparameters(zs)) == 3
    θ = [log(5.0), -2.0, 0.5, fill(-1.0, 8)...]
    @test distribution(zs, 0.3, θ, (E = 1.0, strata = 2.0)).p ≈ logistic(0.5)
    @test_throws ArgumentError Likelihood(ZeroInflated(NegativeBinomial()); strata = :mean)
    ts = Likelihood(TDist; strata = 2)
    @test_throws DomainError loglik(ts, 0.1, 0.0, [1.0, 0.0, 0.0], (scale = 1.0, strata = 3.0))
end

@testset "M17: pc.gammacount prior" begin
    p = PCGammaCount(3.0)
    @test quadgk(θ -> exp(logdensity(p, θ)), -8, 0, 4; rtol = 1e-10)[1] ≈ 1 rtol = 1e-7
    # Continuous at the base model θ = 0, where R-INLA moves θ to 2⁻²³.
    @test logdensity(p, 1e-9) ≈ logdensity(p, 0.0) rtol = 1e-8
    @test logdensity(p, 0.0, INLACompat()) ≈ logdensity(p, 0.0) rtol = 1e-6
    @test logdensity(p, 0.7, INLACompat()) ≈ logdensity(p, 0.7) rtol = 1e-13
end

# Log-likelihoods and PIT values that the official R-INLA got wrong, corrected
# under both numerics, as in R-INLA with the fixes (bug 001,
# fix/002-gaussianjw-missing-jacobian, fix/011-pit-zero-truncated-poisson and
# others).
@testset "Log-likelihoods and PIT values that R-INLA got wrong" begin
    pit(ℓ, y, η, θ, aux, numerics) = IntegratedNestedLaplaceApproximation.likelihood_cdf(ℓ, y, η, θ, aux, numerics)
    # dgp: probabilities F(y) - F(y - 1) that sum to one (R-INLA's overlap by 0.01).
    dgp = Likelihood(DiscreteGeneralizedPareto)
    θ = [0.4]
    total = sum(exp(loglik(dgp, y, 0.6, θ, (;), INLACompat())) for y in 0:2000)
    @test total ≈ cdf(distribution(dgp, 0.6, θ, (;)), 2000) rtol = 1e-12
    @test loglik(dgp, 3, 0.6, θ, (;), INLACompat()) ≈ loglik(dgp, 3, 0.6, θ, (;)) rtol = 1e-12
    # gaussianjw: the density of v includes its Jacobian log(df/V).
    jw = Likelihood(GaussianJW)
    aux = (v = 0.02, n = 30.0, df = 29.0)
    θ = [0.1, 0.9, -1.1]
    @test loglik(jw, 0.4, -0.3, θ, aux, INLACompat()) ≈ loglik(jw, 0.4, -0.3, θ, aux) rtol = 1e-11   # R-INLA's fast log Γ
    for numerics in (ExactNumerics(), INLACompat())
        # nzpoisson: the zero-truncated CDF (R-INLA's F(y)/P(Y > 0) exceeds 1).
        μ = 1.3
        P = Poisson(μ)
        nz = Likelihood(truncated(Poisson(); lower = 1))
        @test pit(nz, 2, log(μ), Float64[], (E = 1.0,), numerics) ≈ (cdf(P, 2) - pdf(P, 0)) / (1 - pdf(P, 0)) rtol = 1e-13
        @test pit(nz, 40, log(μ), Float64[], (E = 1.0,), numerics) ≈ 1
        # gamma-count: P(Y ≤ y) (R-INLA's P(Y > y)).
        gc = Likelihood(GammaCount)
        @test pit(gc, 2, 0.4, [0.3], (E = 1.0,), numerics) ≈
              sum(pdf(GammaCount(exp(0.3), exp(0.3) * exp(0.4)), k) for k in 0:2) rtol = 1e-12
        # binomial variant 1: P(N ≤ n) for the number of trials N (R-INLA's binomial CDF of y).
        p = logistic(0.2)
        @test pit(Likelihood(Binomial; variant = 1), 3, 0.2, Float64[], (Ntrials = 7,), numerics) ≈
              sum(pdf(NegativeBinomial(3, p), k) for k in 0:4) rtol = 1e-12
        # agaussian: Φ((ȳ - μ)√(mτ)) (R-INLA's (ȳ - μ)mτ), with R-INLA's fast Φ under INLACompat.
        Φ = numerics isa INLACompat ? IntegratedNestedLaplaceApproximation.inla_cdf_normal_fast : (z -> cdf(Normal(), z))
        @test pit(Likelihood(AGaussian), 1.2, 0.9, [log(2.0)], (v = 0.1, ldet = 0.0, m = 3.0, n = 3.0), numerics) ≈
              Φ(0.3 * sqrt(6)) rtol = 1e-12
        # cennbinomial2: a censored value at the midpoint of its interval's
        # probability, as for the censored Poisson (R-INLA ignores the censoring).
        cn = Likelihood(CensoredNegativeBinomial)
        caux = (E = 1.0, scale = 1.0, low = 2.0, high = 4.0)
        nb = NegativeBinomial(exp(1.5), exp(1.5) / (exp(1.5) + exp(0.7)))
        @test pit(cn, 3, 0.7, [1.5], caux, numerics) ≈ cdf(nb, 1) + (cdf(nb, 4) - cdf(nb, 1)) / 2 rtol = 1e-12
        # Families R-INLA has no PIT values for (it reports 0).
        @test pit(jw, 0.4, -0.3, θ, aux, numerics) ≈ cdf(distribution(jw, -0.3, θ, aux), 0.4) rtol = 1e-14
        @test pit(Likelihood(LogPeriodogram), 0.3, -0.2, Float64[], (;), numerics) ≈ 1 - exp(-exp(0.5)) rtol = 1e-14
        rc = Likelihood(RandomlyCensoredPoisson; covariates = 1)
        λ = exp(0.8)
        S = 1 - cdf(Poisson(λ), 2)                                                  # P(Y ≥ 3)
        rcaux(event) = (E = 1.0, event = event, z_offset = 0.0, z1 = 1.0)
        @test pit(rc, 3, 0.8, [0.0], rcaux(1.0), numerics) ≈ cdf(Poisson(λ), 3) rtol = 1e-13
        @test pit(rc, 3, 0.8, [0.0], rcaux(0.0), numerics) ≈ 1 - S / 2 rtol = 1e-13
        w = 0.5 * pdf(Poisson(λ), 3) / (0.5 * pdf(Poisson(λ), 3) + 0.5 * S)
        @test pit(rc, 3, 0.8, [0.0], rcaux(0.5), numerics) ≈ w * cdf(Poisson(λ), 3) + (1 - w) * (1 - S / 2) rtol = 1e-13
        sx = Likelihood(SimplexDistribution)
        d = distribution(sx, 0.2, [1.0], (scale = 1.0,))
        @test pit(sx, 0.4, 0.2, [1.0], (scale = 1.0,), numerics) ≈ quadgk(t -> pdf(d, t), 0, 0.4)[1] rtol = 1e-8
        sv = Likelihood(StochVol(SkewNormal))
        v = distribution(sv, 0.3, [0.5, 500.0], (;))
        @test pit(sv, -0.9, 0.3, [0.5, 500.0], (;), numerics) ≈ quadgk(t -> pdf(v, t), -0.9, 0.9)[1] rtol = 1e-8
        zb = Likelihood(MeanZeroInflated{BetaBinomial})
        @test pit(zb, 2, 0.1, [0.3, 0.4], (Ntrials = 6,), numerics) ≈
              sum(pdf(distribution(zb, 0.1, [0.3, 0.4], (Ntrials = 6,)), k) for k in 0:2) rtol = 1e-12
        # A zero mean: P(Y ≤ y) = 1 (R-INLA leaves y > 0 unset).
        for (ℓ, aux) in ((Likelihood(Poisson), (E = 0.0,)), (Likelihood(XPoisson), (E = 0.0,)),
                         (Likelihood(CensoredPoisson), (E = 0.0, low = 2.0, high = 5.0)))
            @test pit(ℓ, 0, 0.3, Float64[], aux, numerics) == pit(ℓ, 3, 0.3, Float64[], aux, numerics) == 1
        end
    end
end

# Approximations of R-INLA that INLACompat reproduces.
@testset "R-INLA's approximations: ggaussian PIT, obeta clamps, zero-inflated negative binomials" begin
    pit(ℓ, y, η, θ, aux, numerics) = IntegratedNestedLaplaceApproximation.likelihood_cdf(ℓ, y, η, θ, aux, numerics)
    fast = IntegratedNestedLaplaceApproximation.inla_cdf_normal_fast
    # ggaussian and ggaussianS: R-INLA's fast Φ in their PIT values.
    gg = Likelihood(GGaussian; covariates = 2)
    aux = (scale = 2.0, z1 = 1.0, z2 = 0.5)
    θ = [0.3, -0.4]
    z = (1.1 - 0.7) * sqrt(2.0 * exp(0.3 - 0.2))
    @test pit(gg, 1.1, 0.7, θ, aux, INLACompat()) ≈ fast(z) rtol = 1e-14
    @test pit(gg, 1.1, 0.7, θ, aux, ExactNumerics()) ≈ cdf(Normal(), z) rtol = 1e-14
    gs = Likelihood(GGaussianS; covariates = 1)
    saux = (z_offset = 0.2, z1 = 1.5)
    z = (1.1 - (0.2 + 0.4 * 1.5)) * sqrt(exp(0.7))
    @test pit(gs, 1.1, 0.7, [0.4], saux, INLACompat()) ≈ fast(z) rtol = 1e-14
    @test pit(gs, 1.1, 0.7, [0.4], saux, ExactNumerics()) ≈ cdf(Normal(), z) rtol = 1e-14
    # obeta: R-INLA's log-likelihood, with its clamps at FLT_EPSILON.
    ob = Likelihood(OrderedBeta)
    oaux = (scale = 1.0,)
    θ = [log(10.0), 0.1, log(0.6)]
    for y in (0.0, 0.3, 1.0)
        @test loglik(ob, y, 0.4, θ, oaux, INLACompat()) ≈ loglik(ob, y, 0.4, θ, oaux) rtol = 1e-12
    end
    ε = Float64(eps(Float32))
    tiny = [log(1e-9), 0.1, log(0.6)]                       # shapes μφ and (1 - μ)φ below ε
    μ = logistic(0.4)
    low, high = logistic(0.4 - (0.1 - 0.6)), logistic(0.4 - (0.1 + 0.6))
    @test loglik(ob, 0.3, 0.4, tiny, oaux, INLACompat()) ≈
          log(low - high) + log(ε) + (ε - 1) * log(0.3) + (ε - 1) * log(0.7) rtol = 1e-12
    # Zero-inflated negative binomials: the Poisson limit when μ/size < 1e-4.
    for family in (ZeroInflated(NegativeBinomial()), Hurdle(NegativeBinomial()))
        zl = Likelihood(family)
        for (size, y) in ((log(5.0), 3), (log(1e6), 3), (log(1e6), 0))
            θ = [size, -1.0]
            d = distribution(zl, 0.2, θ, (E = 1.0,))
            μ = exp(0.2)
            expected = μ / exp(size) > 1e-4 ? logpdf(d, y) :
                       logpdf(family isa Hurdle ? Hurdle(Poisson(μ), d.p) : ZeroInflated(Poisson(μ), d.p), y)
            @test loglik(zl, y, 0.2, θ, (E = 1.0,), INLACompat()) ≈ expected rtol = 1e-13
        end
    end
end
