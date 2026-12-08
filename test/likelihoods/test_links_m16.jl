using IntegratedNestedLaplaceApproximation: ConditionedGaussian, component_theta, observation_aux, log_hyperprior,
    log_latent_normalizing_constant, loglik_derivatives, laplace, theta_names, link_log_probabilities, inverse_link,
    skewnormal_log_tails, skewnormal_quantile, skewnormal_shape, standard_skewnormal, gev_quantile, gev_log_tails,
    hyperparameters, link_hyperparameters, fitted_map, map_increasing, aux_defaults, distribution
using Distributions: logpdf, cdf, quantile, GeneralizedExtremeValue
using SpecialFunctions: digamma, trigamma
using LogExpFunctions: logistic, logit
using ForwardDiff
using QuadGK: quadgk

@isdefined(m16_link_spec) || include("link_goldens_m16.jl")
@isdefined(family_standalone) || include("family_standalone.jl")
@isdefined(config_theta) || (config_theta(k) = haskey(k, :theta) ? gvec(k.theta) : Float64[])

@testset "M16: link maps match R-INLA's inla.link.sn, inla.link.gevit and inla.link.cgevit" begin
    g = load_golden("link_maps").output
    # The skew-normal CDF: each tail against R's integrate() (rel.tol 1e-13),
    # and sn::psn where it is accurate.
    c = g.sn_cdf
    worst_tail = worst_psn = 0.0
    for (z, a, psn, lower, upper) in zip(gvec(c.z), gvec(c.a), gvec(c.psn), gvec(c.lower), gvec(c.upper))
        lp, lq = skewnormal_log_tails(z, a)
        lower > 0 && (worst_tail = max(worst_tail, abs(exp(lp) / lower - 1)))
        worst_tail = max(worst_tail, abs(exp(lq) / upper - 1))
        min(psn, 1 - psn) > 1e-6 && (worst_psn = max(worst_psn, abs(exp(lp) - psn)))
    end
    @test worst_tail < 1e-13
    @test worst_psn < 1e-15
    # inla.link.sn with an intercept: R's qsn stops at a tolerance of 1e-8;
    # at 1e-12 its intercept agrees with ours.
    s = g.sn_link
    worst_p = worst_x = worst_c = 0.0
    for (x, p0, skew, inverse, p, link, intercept) in zip(gvec(s.x), gvec(s.p0), gvec(s.skew), gvec(s.inverse), gvec(s.p),
                                                          gvec(s.link), gvec(s.intercept))
        θ = [to_internal(RangeTransform(-0.988, 0.988), skew), logit(p0)]
        worst_p = max(worst_p, abs(inverse_link(SkewNormalLink(), x, θ, (;)) - inverse))
        a = skewnormal_shape(skew)
        _, ω, ξ = standard_skewnormal(a)
        c0 = ξ + ω * skewnormal_quantile(a, log(p0), log1p(-p0))
        worst_c = max(worst_c, abs(c0 - intercept))
        # R's link x (qsn(p) - qsn(p₀)) maps back to p
        worst_x = max(worst_x, abs(inverse_link(SkewNormalLink(), link, θ, (;)) - p))
    end
    @test worst_p < 1e-8
    @test worst_x < 2e-8
    @test worst_c < 1e-11
    # gevit and cgevit with p₀ = 1/2 (no shift): R's functions have no intercept.
    e = g.gev
    worst_gev = worst_quantile = 0.0
    for (x, ξ, gevit, cgevit, p, link) in zip(gvec(e.x), gvec(e.tail), gvec(e.gevit), gvec(e.cgevit), gvec(e.p), gvec(e.gevit_link))
        if 1e-12 < gevit < 1 - 1e-12
            pg = inverse_link(GEVitLink(), x, [to_internal(RangeTransform(-0.5, 0.5), ξ), 0.0], (;))
            worst_gev = max(worst_gev, abs(pg - gevit) / min(gevit, 1 - gevit))
            if ξ > 0
                pc = inverse_link(CGEVitLink(), x, [to_internal(RangeTransform(0.0, 0.5), ξ), 0.0], (;))
                worst_gev = max(worst_gev, abs(pc - cgevit) / min(cgevit, 1 - cgevit))
            end
        end
        worst_quantile = max(worst_quantile, abs(gev_quantile(ξ, log(-log(p))) - link))
    end
    @test worst_gev < 1e-13
    @test worst_quantile < 1e-14
end

# Moments of the distribution whose CDF is p(η) (the link without its intercept).
function link_moments(link, θ)
    density(η) = ForwardDiff.derivative(e -> inverse_link(link, e, θ, (;)), η)
    return [quadgk(η -> η^k * density(η), -40, 0, 40; rtol = 1e-10)[1] for k in 0:2]
end

@testset "M16: the links follow R-INLA's definitions" begin
    # sslogit: an imperfect test of an event of probability logistic(η).
    s, t, η = 0.85, 0.7, 0.4
    lp, lq = link_log_probabilities(SSLogitLink(), η, [logit(s), logit(t)], (;))
    @test exp(lp) ≈ s * logistic(η) + (1 - t) * logistic(-η)
    @test exp(lq) ≈ (1 - s) * logistic(η) + t * logistic(-η)
    ℓ = Likelihood(Binomial; link = SSLogitLink())
    @test !map_increasing(fitted_map(ℓ, [-1.0, 0.5], (Ntrials = 1,)))
    # powerlogit and sn are standardised: mean 0 and variance 1 without the
    # intercept, and p = p₀ at η = 0 with it.
    for (link, shape) in ((PowerLogitLink(), log(0.3)), (PowerLogitLink(), log(4.0)), (SkewNormalLink(), -2.5))
        @test link_moments(link, [shape, Inf]) ≈ [1, 0, 1] atol = 1e-8
        @test inverse_link(link, 0.0, [shape, logit(0.3)], (;)) ≈ 0.3
    end
    β, x0 = 2.5, -0.4
    @test inverse_link(PowerLogitLink(), 0.7, [log(β), logit(logistic(x0)^β)], (;)) ≈
          logistic(x0 + sqrt(trigamma(β) + π^2 / 6) * 0.7)^β
    @test inverse_link(PowerLogitLink(), 0.7, [log(β), Inf], (;)) ≈
          logistic(digamma(β) - digamma(1) + sqrt(trigamma(β) + π^2 / 6) * 0.7)^β
    # With skewness 0 the sn link is the probit link.
    @test inverse_link(SkewNormalLink(), 0.7, [0.0, logit(0.3)], (;)) ≈ cdf(Normal(), 0.7 + quantile(Normal(), 0.3))
    # gevit: the GEV with median 0 and interquartile range 1, the Gumbel at ξ = 0.
    for ξ in (-0.3, 0.0, 1e-9, 0.25)
        @test exp(first(gev_log_tails(ξ, 0.0))) ≈ 0.5
        @test gev_quantile(ξ, log(-log(0.75))) - gev_quantile(ξ, log(-log(0.25))) ≈ 1
    end
    d = log(log(4)) - log(-log(0.75))
    @test exp(first(gev_log_tails(1e-9, 0.8))) ≈ exp(-log(2) * exp(-0.8 * d)) rtol = 1e-8
    @test exp(first(gev_log_tails(0.0, 0.8))) ≈ exp(-log(2) * exp(-0.8 * d))
    gev = GeneralizedExtremeValue(0.0, 1.0, 0.25)
    m, iqr = quantile(gev, 0.5), quantile(gev, 0.75) - quantile(gev, 0.25)
    @test exp(first(gev_log_tails(0.25, 0.6))) ≈ cdf(gev, m + 0.6 * iqr)
    # the intercept, the clamping at probabilities 1e-12, and cgevit's complement
    θ = [to_internal(RangeTransform(0.0, 0.5), 0.25), logit(0.3)]
    @test inverse_link(GEVitLink(), 0.0, θ, (;)) ≈ 0.3
    @test inverse_link(GEVitLink(), -50.0, θ, (;)) ≈ 1e-12
    @test inverse_link(CGEVitLink(), 0.0, θ, (;)) ≈ 0.3
    @test inverse_link(CGEVitLink(), 0.7, θ, (;)) ≈
          1 - inverse_link(GEVitLink(), 0.7, [to_internal(RangeTransform(-0.5, 0.5), 0.25), logit(0.7)], (;))
    @test !map_increasing(fitted_map(Likelihood(Binomial; link = CGEVitLink()), θ, (Ntrials = 1,)))
    # loga: log(p/(1 - p)^a) = η, the logit link for a = 1.
    for a in (0.2, 0.5, 1.0), η in (-30.0, -2.0, 0.3, 40.0)
        lp, lq = link_log_probabilities(LogaLink(a), η, Float64[], (;))
        @test lp - a * lq ≈ η rtol = 1e-14
    end
    @test_throws DomainError LogaLink(1.5)
    # Removing the intercept fixes its hyperparameter (R-INLA: initial = Inf).
    h = hyperparameters(Likelihood(Binomial; link = PowerLogitLink(intercept = false)))
    @test [x.fixed for x in h] == [false, true] && isinf(h[2].initial)
    @test [x.fixed for x in link_hyperparameters(SkewNormalLink(intercept = (initial = Inf,)))] == [false, true]
    # A Gaussian with a tabulated link under INLACompat: R-INLA's evaluation of the link.
    g = Likelihood(Normal; link = SSLogitLink())
    θg = [4.0, 1.0, 1.0]
    @test loglik(g, 0.4, 0.3, θg, (scale = 1.0,), INLACompat()) ==
          loglik(IntegratedNestedLaplaceApproximation.inla_likelihood(g), 0.4, 0.3, θg, (scale = 1.0,))
    # R-INLA's sn table (Rmath's normal) and robit link (Rmath's Student-t),
    # and their derivatives, which the fitted values of INLACompat take.
    for θ in ([0.8, logit(0.3)], [-1.5, Inf]), η in (-2.0, 0.1, 1.7)
        @test INLA.inla_inverse_link(SkewNormalLink(), η, θ, (;)) ≈ inverse_link(SkewNormalLink(), η, θ, (;)) atol = 1e-5
        @test INLA.inla_derivative(SkewNormalLink(), η, θ, (;)) ≈
              ForwardDiff.derivative(e -> inverse_link(SkewNormalLink(), e, θ, (;)), η) rtol = 1e-3
    end
    ν, s = 2 + exp(0.3), sqrt((2 + exp(0.3)) / exp(0.3))
    @test INLA.inla_inverse_link(RobitLink(), 0.9, [0.3], (;)) == INLA.rmath_pt(0.9 / s, ν)
    robit = fitted_map(Likelihood(Binomial; link = RobitLink()), [0.3], (Ntrials = 4.0,), INLACompat())
    @test INLA.rinla_map(robit, 0.9) == INLA.rmath_pt(0.9 / s, ν)
    @test INLA.rinla_map_derivative(robit, 0.9) == INLA.rmath_dt(0.9 / s, ν) / s
end

@testset "M16: powerlogit's table is standardised exactly" begin
    # Under INLACompat the link interpolates R-INLA's table of F, standardised
    # with the exact mean and sd, as R-INLA with the fixes does (fix/050-powerlogit-not-standardised; the
    # official program's came from the trapezoidal rule).
    density(t, x) = INLA.inla_table_derivative(t, x)
    moments(t) = [quadgk(x -> x^k * density(t, x), t.xmin, 0, t.xmax; rtol = 1e-10)[1] for k in 0:2]
    for β in (0.3, 2.0, 10.0)
        @test moments(INLA.inla_cdf_table(PowerLogitLink(), [log(β), Inf])) ≈ [1, 0, 1] atol = 1e-5
        for θ in ([log(β), Inf], [log(β), logit(0.3)]), η in -4:0.5:4
            @test INLA.inla_inverse_link(PowerLogitLink(), η, θ, (;)) ≈ inverse_link(PowerLogitLink(), η, θ, (;)) atol = 1e-6
        end
    end
end

@testset "M16: link derivatives in η and θ (automatic, against finite differences)" begin
    h = 1e-5
    fd(f, x) = (f(x - 2h) - 8f(x - h) + 8f(x + h) - f(x + 2h)) / 12h
    for (link, θ) in ((SSLogitLink(), [0.8, 1.1]), (PowerLogitLink(), [log(0.4), -0.3]), (SkewNormalLink(), [0.9, 0.2]),
                      (SkewNormalLink(), [-1.3, Inf]), (GEVitLink(), [0.2, -0.5]), (GEVitLink(), [0.0, 0.4]),
                      (CGEVitLink(), [-1.0, 0.3]), (LogaLink(0.4), Float64[]))
        logp(η, t = θ) = first(link_log_probabilities(link, η, t, (;)))
        d1(η) = ForwardDiff.derivative(logp, η)
        d2(η) = ForwardDiff.derivative(d1, η)
        for η in (-1.3, 0.4)
            @test d1(η) ≈ fd(logp, η) rtol = 1e-8
            @test d2(η) ≈ fd(d1, η) rtol = 1e-7
            @test ForwardDiff.derivative(d2, η) ≈ fd(d2, η) rtol = 1e-6 atol = 1e-9
            for k in findall(isfinite, θ)
                e = (1:length(θ)) .== k
                @test ForwardDiff.gradient(t -> logp(η, t), θ)[k] ≈ fd(x -> logp(η, θ .+ (x - θ[k]) .* e), θ[k]) rtol = 1e-7 atol = 1e-12
            end
        end
    end
end

@testset "M16: priors of the link hyperparameters" begin
    # pc.egptail: a density of θ on intervals around 0 or on one side of it.
    for p in (PCEgpTail(5.0, -0.5, 0.5), PCEgpTail(3.0, 0.0, 0.5), PCEgpTail(3.0, -0.4, -0.1), PCEgpTail(2.0, 0.1, 0.6))
        @test quadgk(θ -> exp(logdensity(p, θ)), -60, 0, 60; rtol = 1e-10)[1] ≈ 1 rtol = 1e-8
    end
    @test hyperparameters(Likelihood(Binomial; link = GEVitLink(tail = PCEgpTail(5.0, -0.2, 0.3))))[1].transform ==
          RangeTransform(-0.2, 0.3)
    # linksnintercept: the prior of logit q implied by a normal Φ⁻¹(q)
    # (a density with a precision, flat in Φ⁻¹(q) without); R-INLA
    # differentiates numerically.
    p = LinkSNIntercept(0.3, 2.0)
    @test quadgk(θ -> exp(logdensity(p, θ)), -30, 0, 30; rtol = 1e-10)[1] ≈ 1 rtol = 1e-8
    for θ in (-4.0, 0.3, 2.0)
        μ = quantile(Normal(), logistic(θ))
        @test logdensity(LinkSNIntercept(), θ) ≈ -log(ForwardDiff.derivative(m -> logit(cdf(Normal(), m)), μ))
        @test logdensity(p, θ, INLACompat()) ≈ logdensity(p, θ) rtol = 1e-8
    end
end

@testset "M16: bgev with covariates of the spread and tail" begin
    ℓ = Likelihood(BlendedGEV; spread_covariates = 2, tail_covariates = 1)
    @test [h.name for h in hyperparameters(ℓ)][3:5] ==
          ["beta1 (spread) for BGEV observations", "beta2 (spread) for BGEV observations", "beta3 (tail) for BGEV observations"]
    @test keys(aux_defaults(ℓ)) == (:scale, :spread_x1, :spread_x2, :tail_x1)
    θ = [0.4, -1.5, 0.3, -0.2, 0.5]
    aux = (scale = 2.0, spread_x1 = 0.7, spread_x2 = -1.1, tail_x1 = 0.4)
    d = distribution(ℓ, 0.8, θ, aux)
    @test d.spread ≈ exp(0.4 + 0.3 * 0.7 + 0.2 * 1.1) / sqrt(2)
    @test d.ξ ≈ 0.5 * logistic(-1.5 + 0.5 * 0.4)
    @test d.location == 0.8
    @test_throws ArgumentError Likelihood(BlendedGEV; spread_covariates = 6, tail_covariates = 5)
    # The front end takes the numbers of covariates from the names in `aux`.
    _, formula, df, kwargs = m16_link_spec("bgev_covariates")
    m = compile(formula, df; kwargs...).model
    @test only(m.observations).likelihood.family.spread_covariates == 2
    @test only(m.observations).likelihood.family.tail_covariates == 1
end

# Tolerances, from the sizes of R-INLA's own approximations and noise:
# * sn, sslogit, powerlogit, gevit and cgevit: the links' derivatives are
#   R-INLA's bit for bit (sn's table from R-INLA's Rmath's pnorm and dnorm,
#   from INLACompatGPL; powerlogit's table with its exact standardisation,
#   as R-INLA with the fixes, fix/050-powerlogit-not-standardised);
# * bgev_covariates: finite-difference noise in R-INLA's derivatives (as M15's bgev).
const M16_EXACT_DERIVATIVES = ("sn", "sslogit", "powerlogit", "powerlogit_nointercept", "gevit", "cgevit")
m16_log_posterior_tolerance(name) = 1e-11
m16_gradient_tolerance(name) = name in M16_EXACT_DERIVATIVES ? 0.0 : 1e-9
m16_hessian_tolerance(name) = name in M16_EXACT_DERIVATIVES ? 0.0 : name == "bgev_covariates" ? 1e-2 : 5e-4
m16_laplace_tolerances(name) = name == "bgev_covariates" ? (Q = 3e-4, lp = 3e-4) : (Q = 1e-5, lp = 1e-5)

# R-INLA's log π(θ | y) at a stored configuration from its own mode and
# precision, with the log-likelihood as R-INLA evaluates it (INLACompat).
function m16_log_posterior_errors(g, model)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    return map(cf.config) do k
        θ = config_theta(k)
        x̂, Q, Qprior = gvec(k.mean), gsparse(k.Q), gsparse(k.Qprior)
        η = model.A * x̂ .+ model.offset
        full = component_theta(model, θ)
        loglikelihood = sum(block.weights[i] * loglik(block.likelihood, block.y[i], η[r], full[b],
                                                      observation_aux(block.aux, i), INLACompat())
                            for (b, block) in enumerate(model.observations) for (i, r) in enumerate(block.rows))
        value = log_hyperprior(model, θ, INLACompat()) + log_latent_normalizing_constant(model, θ) + loglikelihood -
                dot(x̂, Qprior * x̂) / 2 - logpdf(ConditionedGaussian(Q, Q * x̂, model.constraints; δ = 1.490116e-8), x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        abs(value - reference) / abs(reference)
    end
end

@testset "M16 link golden: model, names and log posterior ($name)" for name in M16_LINK_GOLDENS
    g, formula, df, kwargs = m16_link_spec(name)
    model = compile(formula, df; kwargs...).model
    o = g.output
    @test model.A == gsparse(o.configs.A; symmetric = false)
    @test theta_names(model) == String.(o.internal_summary_hyperpar.rownames)
    @test theta_names(model; user = true) == String.(o.summary_hyperpar.rownames)
    @test maximum(m16_log_posterior_errors(g, model)) < m16_log_posterior_tolerance(name)
end

@testset "M16 link golden: derivatives and Laplace at R-INLA's configurations ($name)" for name in M16_LINK_GOLDENS
    g, formula, df, kwargs = m16_link_spec(name)
    model = compile(formula, df; kwargs...).model
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    worst_gradient = worst_hessian = worst_mode = worst_Q = worst_lp = 0.0
    for k in cf.config
        θ = config_theta(k)
        info = gmatrix(k.ll_info)
        η = model.A * gvec(k.mean) .+ model.offset
        full = component_theta(model, θ)
        for (b, block) in enumerate(model.observations)
            r = block.rows
            _, g1, g2 = loglik_derivatives(block.likelihood, block.y, η[r], full[b], block.aux, INLACompat())
            worst_gradient = max(worst_gradient, maximum(abs.(g1 .- info[r, 1]) ./ max.(1, abs.(info[r, 1]))))
            worst_hessian = max(worst_hessian, maximum(abs.(g2 .- info[r, 2]) ./ max.(1e-3, abs.(info[r, 2]))))
        end
        l = laplace(model, θ; numerics = INLACompat(), cmin = 0)
        x̂, Q = gvec(k.mean), gsparse(k.Q)
        worst_mode = max(worst_mode, maximum(abs.(l.mode .- x̂)) / maximum(abs, x̂))
        worst_Q = max(worst_Q, maximum(abs.(Matrix(l.gaussian.Q) .- Matrix(Q))) / maximum(abs, Q))
        worst_lp = max(worst_lp, abs(l.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
    end
    # R-INLA's derivatives are 5-point finite differences (step 1e-3), as ours
    # under INLACompat; its Newton iterations stop at an RMS step of 2.5e-6.
    @test worst_gradient <= parity(m16_gradient_tolerance(name), FAMILY_STANDALONE_DERIVATIVES.gradient)
    @test worst_hessian <= parity(m16_hessian_tolerance(name), FAMILY_STANDALONE_DERIVATIVES.hessian)
    @test worst_mode < 1e-5
    tol = m16_laplace_tolerances(name)
    @test worst_Q < tol.Q
    @test worst_lp < tol.lp
end
