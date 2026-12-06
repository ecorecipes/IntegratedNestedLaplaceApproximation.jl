using IntegratedNestedLaplaceApproximation: hyperparameters, likelihood_cdf, loglik_derivatives, inla_stencil_derivatives,
    response_value, compile, theta_names, logdensity, AutomaticDerivatives, StatsModels
using Distributions: logpdf, pdf, cdf
using LogExpFunctions: logistic
using QuadGK: quadgk
using DataFrames: DataFrame
using ForwardDiff

@isdefined(mdata_family_spec) || include("family_goldens_mdata.jl")
@isdefined(family_standalone) || include("family_standalone.jl")

# The η- and θ-derivatives of a log-likelihood by automatic differentiation
# against 5-point finite differences.
function check_mdata_derivatives(ℓ, y, η, θ, aux; rtol = 1e-6)
    f, f1, f2 = only.(loglik_derivatives(ℓ, [y], [η], θ, aux, AutomaticDerivatives()))
    _, g1, g2 = inla_stencil_derivatives(t -> loglik(ℓ, y, t, θ, aux), η, 1e-3)
    @test f ≈ loglik(ℓ, y, η, θ, aux)
    @test f1 ≈ g1 rtol = rtol atol = 1e-9
    @test f2 ≈ g2 rtol = rtol atol = 1e-8
    gradient = ForwardDiff.gradient(t -> loglik(ℓ, y, η, t, aux), θ)
    for k in eachindex(θ)
        _, gk, _ = inla_stencil_derivatives(t -> loglik(ℓ, y, η, [j == k ? t : θ[j] for j in eachindex(θ)], aux), θ[k], 1e-3)
        @test gradient[k] ≈ gk rtol = rtol atol = 1e-9
    end
end

@testset "MData responses" begin
    Y = mdata([1 missing 3; NaN NaN NaN], 1, [0.5, missing])
    @test Y[1] == MData([1, NaN, 3], [1, 0.5])
    @test isequal(Y[2].x, [1.0, NaN])
    @test IntegratedNestedLaplaceApproximation.simple_predictor(Y[2], [0.3, 0.7]) == 0.3   # missing covariates count as zero
    @test response_value(Y[1]) === Y[1]
    @test ismissing(response_value(Y[2]))               # no response: a prediction row
    @test mdata([2, 3], [1 2; 3 4]) == [MData(2, [1, 2]), MData(3, [3, 4])]
    @test_throws DimensionMismatch mdata([1, 2], [1, 2, 3])
    # Families without vector-valued responses reject them.
    @test_throws ArgumentError ObservationBlock(Likelihood(Poisson), [1], [MData(2, [1.0])])
end

@testset "MData responses in the front end" begin
    # Rows without responses are predictions, and the number of covariates
    # comes from the responses.
    df = DataFrame(Y = mdata([2, 0, missing, 5], 1, [0.1, -0.4, 0.3, 0.2]), x = [0.5, -1.0, 0.2, 0.7])
    model = compile(StatsModels.@formula(Y ~ 1 + x), df; family = Inflated(Poisson())).model
    @test only(model.observations).rows == [1, 2, 4]
    @test theta_names(model) == ["beta1 for 0poisson  observations", "beta2 for 0poisson  observations"]
    @test_throws ArgumentError compile(StatsModels.@formula(Y ~ 1 + x), df; family = Poisson())
    @test_throws ArgumentError compile(StatsModels.@formula(x ~ 1), df; family = Inflated(Poisson()))
    # mdata(...) as the left-hand side of a formula, over data columns; a
    # tuple of columns is a matrix of responses.
    columns = DataFrame(y = [2, 0, missing, 5], z = [0.1, -0.4, 0.3, 0.2], x = df.x)
    formula = @inlaformula(mdata(y, 1, z) ~ 1 + x)
    @test formula.response(columns) == df.Y
    m = IntegratedNestedLaplaceApproximation.rinla_model(formula, columns)
    @test only(compile(m.formula, m.data; family = Inflated(Poisson())).model.observations).rows == [1, 2, 4]
    wide = DataFrame(a = [1, 2], b = [missing, 3])
    @test @inlaformula(mdata((a, b), 1) ~ 1).response(wide) == mdata([1 missing; 2 3], 1)
    # A likelihood with priors for some coefficients takes the number of
    # covariates from the responses too, keeping its priors.
    vague = GaussianPrior(0, 0.1)
    @test length(hyperparameters(Likelihood(Inflated(Poisson()); beta2 = vague))) == 2
    compiled = compile(StatsModels.@formula(Y ~ 1 + x), df; family = Likelihood(Inflated(Poisson()); beta1 = vague))
    ℓ = only(compiled.model.observations).likelihood
    @test [h.prior for h in hyperparameters(ℓ)] == [vague, GaussianPrior(0.0, 10.0)]
    @test_throws ArgumentError compile(StatsModels.@formula(Y ~ 1 + x), df;
                                       family = Likelihood(Inflated(Poisson()); beta3 = vague))
end

@testset "Inflated: R-INLA's 0/1-inflated families" begin
    x, η = [1.0, 0.4], 0.6
    s = -0.5 + 0.8 * 0.4
    for (base, ks, aux) in ((Poisson(), 0:150, (E = 1.3,)), (truncated(Poisson(); lower = 1), 1:150, (E = 1.3,)),
                            (Binomial(), 0:7, (Ntrials = 7.0,)), (NegativeBinomial(), 0:3000, (E = 1.3,))), swap in (false, true)
        family = Inflated(base; swap = swap)
        variants = base isa NegativeBinomial ? (0, 1) : (0,)
        for variant in variants
            ℓ = Likelihood(family; covariates = 2, variant = variant)
            θ = base isa NegativeBinomial ? [log(2.0), -0.5, 0.8] : [-0.5, 0.8]
            p = [exp(loglik(ℓ, MData(k, x), η, θ, aux)) for k in ks]
            @test sum(p) ≈ 1 rtol = 1e-12
            for k in ks[1:5]
                @test likelihood_cdf(ℓ, MData(k, x), η, θ, aux, ExactNumerics()) ≈ sum(p[1:(k - first(ks) + 1)]) rtol = 1e-12
            end
            check_mdata_derivatives(ℓ, MData(first(ks), x), η, θ, aux)
            check_mdata_derivatives(ℓ, MData(first(ks) + 2, x), η, θ, aux)
        end
    end
    # The two predictors: p from the covariates and the mean from η, or swapped.
    μ(t) = 1.3 * exp(t)
    ℓ = Likelihood(Inflated(Poisson()); covariates = 2)
    @test loglik(ℓ, MData(0, x), η, [-0.5, 0.8], (E = 1.3,)) ≈ log(logistic(s) + (1 - logistic(s)) * exp(-μ(η)))
    ℓ = Likelihood(Inflated(Poisson(); swap = true); covariates = 2)
    @test ℓ.link == LogitLink() && ℓ.family.link_simple == LogLink()
    @test loglik(ℓ, MData(3, x), η, [-0.5, 0.8], (E = 1.3,)) ≈ log(1 - logistic(η)) + logpdf(Poisson(μ(s)), 3)
    ℓ = Likelihood(Inflated(truncated(Poisson(); lower = 1)); covariates = 2)
    @test loglik(ℓ, MData(1, x), η, [-0.5, 0.8], (E = 1.3,)) ≈
          log(logistic(s) + (1 - logistic(s)) * μ(η) * exp(-μ(η)) / (1 - exp(-μ(η))))
    # Binomial with a probit link for p.
    ℓ = Likelihood(Inflated(Binomial()); covariates = 2, link_simple = ProbitLink())
    pz = cdf(Normal(), s)
    @test loglik(ℓ, MData(0, x), η, [-0.5, 0.8], (Ntrials = 5.0,)) ≈ log(pz + (1 - pz) * (1 - logistic(η))^5)
    # Without trials: no information, and P(Y ≤ 0) = 1 (R-INLA leaves its PIT value unset).
    for swap in (false, true), numerics in (ExactNumerics(), INLACompat())
        ℓ = Likelihood(Inflated(Binomial(); swap = swap); covariates = 2)
        @test loglik(ℓ, MData(0, x), η, [-0.5, 0.8], (Ntrials = 0.0,), numerics) == 0
        @test likelihood_cdf(ℓ, MData(0, x), η, [-0.5, 0.8], (Ntrials = 0.0,), numerics) == 1
    end
    # The negative binomial's size, first in θ: size = exp(θ₁), or E exp(θ₁) for variant 1.
    ℓ = Likelihood(Inflated(NegativeBinomial()); covariates = 2, variant = 1)
    n = 1.3 * 2.0
    @test loglik(ℓ, MData(2, x), η, [log(2.0), -0.5, 0.8], (E = 1.3,)) ≈
          log(1 - logistic(s)) + logpdf(NegativeBinomial(n, n / (n + μ(η))), 2)
    @test [h.name for h in hyperparameters(ℓ)] ==
          ["size_internal for 0nbinomial  observations", "beta1 for 0nbinomial  observations",
           "beta2 for 0nbinomial  observations"]
    @test [(h.initial, h.prior) for h in hyperparameters(ℓ)] ==
          [(log(10), PCMGamma(7.0)), (-4.0, GaussianPrior(-4.0, 10.0)), (0.0, GaussianPrior(0.0, 10.0))]
    # R-INLA's PIT for 1poisson exceeds the CDF by (1 - p) e^{-μ}/(1 - e^{-μ}); here it is the CDF.
    ℓ = Likelihood(Inflated(truncated(Poisson(); lower = 1)); covariates = 2)
    @test likelihood_cdf(ℓ, MData(150, x), η, [-0.5, 0.8], (E = 1.3,), INLACompat()) ≈ 1
    @test_throws ArgumentError Inflated(Gamma())
    @test_throws ArgumentError Likelihood(Inflated(Poisson()); covariates = 11)
    block(ℓ, y; aux = (E = [1.0],)) = ObservationBlock(ℓ, [1], [y]; aux = aux)
    ℓ = Likelihood(Inflated(truncated(Poisson(); lower = 1)); covariates = 2)
    @test_throws ArgumentError block(ℓ, MData([2, 1.0], x))           # E is auxiliary data
    @test_throws DimensionMismatch block(ℓ, MData(2, [1.0]))
    @test_throws DomainError block(ℓ, MData(0, x))                     # 1poisson counts start at 1
    @test_throws ArgumentError block(ℓ, 2.0)
    @test_throws DomainError block(Likelihood(Inflated(Binomial()); covariates = 2), MData(4, x); aux = (Ntrials = [3],))
end

@testset "NMixture: R-INLA's nmix and nmixnb" begin
    x, η, θ = [1.0, 0.3], 0.2, [1.4, -0.5]
    λ, p = exp(1.4 - 0.5 * 0.3), logistic(0.2)
    poisson = Likelihood(NMixture(Poisson()); covariates = 2)
    nb = Likelihood(NMixture(NegativeBinomial()); covariates = 2)
    s = 1 / 0.4                                          # size = 1/overdispersion
    # One visit: a thinned Poisson or negative binomial.
    for k in 0:12
        @test loglik(poisson, MData(k, x), η, θ, (;)) ≈ logpdf(Poisson(λ * p), k) rtol = 1e-13
        @test loglik(nb, MData(k, x), η, [θ; log(0.4)], (;)) ≈ logpdf(NegativeBinomial(s, s / (s + λ * p)), k) rtol = 1e-13
    end
    # Two visits: the joint probabilities sum to one; missing visits are ignored.
    @test sum(exp(loglik(poisson, MData([a, b], x), η, θ, (;))) for a in 0:40, b in 0:40) ≈ 1 rtol = 1e-12
    @test sum(exp(loglik(nb, MData([a, b], x), η, [θ; log(0.4)], (;))) for a in 0:150, b in 0:150) ≈ 1 rtol = 1e-10
    @test loglik(poisson, MData([3, NaN, 1], x), η, θ, (;)) ≈ loglik(poisson, MData([1, 3], x), η, θ, (;))
    # R-INLA's truncation (INLACompat) agrees for moderate abundances...
    y = MData([3, 1, 4], x)
    @test loglik(poisson, y, η, θ, (;), INLACompat()) ≈ loglik(poisson, y, η, θ, (;)) rtol = 1e-13
    @test loglik(nb, y, η, [θ; log(0.4)], (;), INLACompat()) ≈ loglik(nb, y, η, [θ; log(0.4)], (;)) rtol = 1e-13
    # ... but stops 500 terms above the largest count, losing the bulk of a
    # large abundance; the exact sum still gives the thinned Poisson.
    big = [log(650.0), 0.0]
    exact = loglik(poisson, MData(30, x), -3.0, big, (;))
    @test exact ≈ logpdf(Poisson(650 * logistic(-3.0)), 30) rtol = 1e-12
    @test loglik(poisson, MData(30, x), -3.0, big, (;), INLACompat()) < exact - 1
    for (ℓ, t) in ((poisson, θ), (nb, [θ; log(0.4)]))
        check_mdata_derivatives(ℓ, y, η, t, (;))
        check_mdata_derivatives(ℓ, MData([0, 0], x), η, t, (;))
    end
    @test [h.name for h in hyperparameters(nb)] ==
          ["beta[1] for NMixNB observations", "beta[2] for NMixNB observations", "log_overdispersion for NMixNB observations"]
    @test [(h.initial, h.prior) for h in hyperparameters(nb)] ==
          [(log(10), GaussianPrior(0.0, 0.5)), (0.0, GaussianPrior(0.0, 1.0)), (0.0, PCGamma(7.0))]
    @test_throws ArgumentError NMixture(Binomial())
    @test_throws DomainError ObservationBlock(poisson, [1], [MData([2, -1], x)])
    @test_throws ArgumentError ObservationBlock(poisson, [1], [MData([NaN], x)])
end

@testset "PCGamma: R-INLA's pc.gamma prior" begin
    p = PCGamma(7.0)
    @test quadgk(t -> exp(logdensity(p, t)), -80, -5, 0, 20)[1] ≈ 1 rtol = 1e-8
    @test logdensity(p, 0.3) == logdensity(PCMGamma(7.0), -0.3)
end

@testset "Occupancy: R-INLA's occupancy family" begin
    θ, η = [-0.6, 0.7], 0.8
    x = [1, 0.2, 1, -0.3, 1, 0.5]
    ℓ = Likelihood(Occupancy; covariates = 2)
    # The probabilities of the 2³ detection histories sum to one.
    histories = Iterators.product(0:1, 0:1, 0:1)
    @test sum(exp(loglik(ℓ, MData(collect(h), x), η, θ, (;))) for h in histories) ≈ 1 rtol = 1e-14
    pj = logistic.([-0.6 + 0.7 * 0.2, -0.6 - 0.7 * 0.3, -0.6 + 0.7 * 0.5])
    φ = logistic(η)
    @test loglik(ℓ, MData([1, 0, 1], x), η, θ, (;)) ≈ log(φ * pj[1] * (1 - pj[2]) * pj[3])
    @test loglik(ℓ, MData([0, 0, 0], x), η, θ, (;)) ≈ log(φ * prod(1 .- pj) + 1 - φ)
    # Missing visits are ignored, with their covariates.
    @test loglik(ℓ, MData([1, NaN, 0], x), η, θ, (;)) ≈ loglik(ℓ, MData([1, 0], x[[1, 2, 5, 6]]), η, θ, (;))
    check_mdata_derivatives(ℓ, MData([0, 1, 0], x), η, θ, (;))
    check_mdata_derivatives(ℓ, MData([0, 0, NaN], x), η, θ, (;))
    # Without detections log f turns convex beyond η* = -½ log a; R-INLA's
    # tail correction (INLACompat, in R-INLA's arithmetic) keeps it concave
    # from 0.9η* on, joining the exact log-likelihood smoothly.
    y = MData([0, 0, 0], x)
    ηc = -sum(log1p.(-pj)) / 2
    exact(t) = loglik(ℓ, y, t, θ, (;))
    compat(t) = loglik(ℓ, y, t, θ, (;), INLACompat())
    @test compat(0.8 * ηc) ≈ exact(0.8 * ηc) rtol = 1e-14
    @test compat(0.9 * ηc + 1e-9) ≈ exact(0.9 * ηc + 1e-9) rtol = 1e-12
    @test inla_stencil_derivatives(compat, 0.9 * ηc, 1e-4)[2] ≈ inla_stencil_derivatives(exact, 0.9 * ηc, 1e-4)[2] rtol = 1e-4
    @test inla_stencil_derivatives(exact, 2ηc, 1e-3)[3] > 0
    @test all(inla_stencil_derivatives(compat, t, 1e-3)[3] < 0 for t in range(0.95ηc, 10ηc; length = 20))
    @test_throws DomainError ObservationBlock(ℓ, [1], [MData([0, 2, 1], x)])
    @test_throws DimensionMismatch ObservationBlock(ℓ, [1], [MData([0, 1], x)])
end

@testset "MData responses of tpoisson, rcpoisson, ggaussian and ggaussianS" begin
    # R-INLA's inla.mdata(y, E, event, offset, z₁, …) and inla.mdata(y, scale or offset, z₁, …):
    # the same log-likelihood as the auxiliary data.
    ℓ = Likelihood(ThinnedPoisson; covariates = 1)
    aux = (E = 2.0, event = 0.0, z_offset = 0.1, z1 = 0.5)
    defaults = (E = 1.0, event = 1.0, z_offset = 0.0, z1 = 0.0)
    for F in (ThinnedPoisson, RandomlyCensoredPoisson)
        ℓ = Likelihood(F; covariates = 1)
        @test loglik(ℓ, MData(3, [2.0, 0.0, 0.1, 0.5]), 0.4, [0.7], defaults) == loglik(ℓ, 3.0, 0.4, [0.7], aux)
        @test loglik(ℓ, MData(3, [2.0, 2.0, 0.1, 0.5]), 0.4, [0.7], defaults, INLACompat()) ==
              loglik(ℓ, 3.0, 0.4, [0.7], merge(aux, (event = 2.0,)), INLACompat())
    end
    ℓ = Likelihood(GGaussian; covariates = 2)
    @test loglik(ℓ, MData(1.3, [2.0, 1.0, missing]), 0.4, [0.7, 0.2], (scale = 1.0, z1 = 0.0, z2 = 0.0)) ==
          loglik(ℓ, 1.3, 0.4, [0.7, 0.2], (scale = 2.0, z1 = 1.0, z2 = 0.0))
    # The data come from the response or the auxiliary data, not both, and none may be missing.
    ℓ = Likelihood(ThinnedPoisson; covariates = 1)
    @test_throws ArgumentError ObservationBlock(ℓ, [1], [MData(3, [2.0, 1.0, 0.0, 0.5])]; aux = (E = [2.0],))
    @test_throws ArgumentError ObservationBlock(ℓ, [1], [MData(3, [missing, 1.0, 0.0, 0.5])])
    @test_throws DimensionMismatch ObservationBlock(ℓ, [1], [MData(3, [2.0, 1.0, 0.5])])
    @test_throws ArgumentError ObservationBlock(Likelihood(GGaussianS; covariates = 1), [1], [MData(1.0, [missing, 0.5])])
end

# M17's goldens of these families, with their data in MData responses.
@testset "MData responses reproduce the M17 goldens ($name)" for name in ("tpoisson", "rcpoisson", "ggaussian",
                                                                           "ggaussianS")
    g, formula, df, kwargs = m17_family_spec(name)
    d = g.inputs.data
    z = gvec(d.z)
    df.Y = name in ("tpoisson", "rcpoisson") ? mdata(gvec(d.y), gvec(d.E), gvec(d.event), gvec(d.off), 1, z) :
           mdata(gvec(d.y), gvec(name == "ggaussian" ? d.s : d.off), 1, z)
    # The number of covariates comes from the responses.
    family = name == "ggaussian" ? GGaussian : name == "ggaussianS" ? GGaussianS : kwargs.family
    model = compile(StatsModels.@formula(Y ~ 1 + x), df; random = kwargs.random, family = family).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test theta_names(model) == m17_intern_names(g.output)
    # Gaussian data: R-INLA rebuilds its log posterior with a finite-difference stencil (test_families_m17.jl).
    @test maximum(m17_log_posterior_errors(g, model)) < (name == "ggaussian" ? 3e-8 : 1e-10)
end

# Goldens (test/reference/R/likelihood_families_mdata.R). INLACompat computes
# these families' log-likelihoods in R-INLA's arithmetic
# (MDATA_COMPAT_ARITHMETIC: nmix's and nmixnb's truncated sums and
# occupancy's tail correction included), so that their derivatives are
# R-INLA's bit for bit; the others agree with R-INLA's to rounding.
const MDATA_COMPAT_LIKELIHOODS = MDATA_COMPAT_ARITHMETIC


@testset "MData family golden: model, names and log posterior ($name)" for name in MDATA_FAMILY_GOLDENS
    g, formula, df, kwargs = mdata_family_spec(name)
    model = compile(formula, df; kwargs...).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test theta_names(model) == m17_intern_names(g.output)
    @test theta_names(model; user = true) == m17_user_names(g.output)
    @test maximum(m17_log_posterior_errors(g, model)) < 1e-10
end

@testset "MData family golden: derivatives at R-INLA's modes ($name)" for name in MDATA_FAMILY_GOLDENS
    g, formula, df, kwargs = mdata_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst = m17_derivative_errors(g, model, name in MDATA_COMPAT_LIKELIHOODS ? INLACompat() : ExactNumerics())
    if name in MDATA_COMPAT_ARITHMETIC
        test_exact_derivatives(worst)
    else
        @test worst.gradient < 1e-9
        @test worst.hessian < 5e-4
    end
end

@testset "MData family golden: Laplace at R-INLA's configurations ($name)" for name in MDATA_FAMILY_GOLDENS
    g, formula, df, kwargs = mdata_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst = m17_laplace_errors(g, model)
    @test worst.mode < 1e-5
    @test worst.Q < 3e-5
    @test worst.log_posterior < 5e-5
end

# The occupancy goldens exercise R-INLA's tail correction: at its modal
# configuration it changes the log-likelihood of sites without detections,
# and the log posteriors above agree only with it.
@testset "MData family golden: occupancy's tail correction in effect ($name)" for name in ("occupancy",
                                                                                           "occupancy_cloglog")
    g, formula, df, kwargs = mdata_family_spec(name)
    model = compile(formula, df; kwargs...).model
    k = argmax([gscalar(c.log_posterior) for c in g.output.configs.config])
    config = g.output.configs.config[k]
    η = model.A * gvec(config.mean) .+ model.offset
    θ = IntegratedNestedLaplaceApproximation.component_theta(model, m17_theta(config))[1]
    b = only(model.observations)
    corrected = count(eachindex(b.y)) do i
        aux = IntegratedNestedLaplaceApproximation.observation_aux(b.aux, i)
        loglik(b.likelihood, b.y[i], η[b.rows[i]], θ, aux, INLACompat()) != loglik(b.likelihood, b.y[i], η[b.rows[i]], θ, aux)
    end
    @test corrected > 5
end
