@isdefined(m15_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_m15.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))
using IntegratedNestedLaplaceApproximation: LogPosterior, ThetaMode, theta_posterior, inla_result

# Goldens whose posterior is flat along some θ, where R-INLA's optimiser and
# ours could stop at different points of the region where log π̃ is flat to
# its tolerance (with the official program's pc.alphaw, weibullsurv_cure's
# were 0.02 R-INLA posterior sds apart in θ). They are compared at R-INLA's
# mode below, here with looser tolerances (fractions of a posterior sd, as in
# summary_agrees), and with pc.alphaw (its constant in place, fix/029-pc-alphaw-lambda-not-log-lambda) bit
# for bit.
const M15_FLAT = ("weibull_quantile", "weibullsurv_cure")
# The fits of the families whose log-likelihoods, links and priors INLACompat
# computes in R-INLA's arithmetic are R-INLA's bit for bit, with GSL's
# functions, as R-INLA's (from INLACompatGPL) (M15_COMPAT_EXACT). Among them
# are pom's (its initial values computed as R-INLA's C program computes them,
# and its Dirichlet prior added where R-INLA's extra() adds it, before the
# group effect's constant and prior: pom_iid), zeroinflatednbinomial2's and
# stochvolnig's, whose posteriors are flat (with the package's port of log K₁,
# whose last bits differ from GSL's for 0.2% of arguments, stochvolnig's θ
# moves by up to 4e-3 and its marginal likelihoods by 5e-3), and the Poisson's
# quantile link's (GSL's gamma quantile, and R-INLA's five-point derivative of
# the link for the densities of the fitted values).
const M15_COMPAT_EXACT = ("stdgaussian", "poisson_quantile", "cenpoisson", "cenpoisson2", "zeroinflatedpoisson2",
                          "zeroinflatedbinomial2", "zeroinflatednbinomial2", "stochvolnig", "exponentialsurv_cure",
                          "coxph", "pom", "pom_iid", "bgev", "stochvolt", "beta_censor", "gp", "stochvol", "gompertz",
                          "gompertzsurv", "sn", "poisson_logoffset", "poisson_logoffset_beta", "binomial_logitoffset",
                          "tweedie", "tweedie_small")
# Four more are R-INLA's bit for bit with R-INLA's own Rmath (from
# INLACompatGPL):
# * the binomial's robit link (R-INLA's map_invrobit, Rmath's pt and dt);
# * the binomial's quantile and population quantile links (link_qbinomial and
#   link_pqbinomial, Rmath's qbeta);
# * the Gamma's quantile link (Rmath's qgamma, tabulated, also for the fitted
#   values).
function m15_end_to_end_tolerances(name)
    tolerances = if name in M15_COMPAT_EXACT ||
                    name in ("binomial_robit", "binomial_quantile", "binomial_pquantile", "gamma_quantile")
        (summary = 0.0, hyper = 0.0, mlik = 0.0)
    elseif name in M15_FLAT
        (summary = 0.0, hyper = 0.0, mlik = 0.0)
    else
        (summary = 1e-4, hyper = 1e-3, mlik = 1e-3)
    end
    return parity(tolerances, family_standalone(name))
end

function m15_compare(r, o, name; summary, hyper, mlik, fitted = summary, mode = family_standalone_mode(name))
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary, mode = max(summary, mode))
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = summary, mode = max(summary, mode))
    end
    @test r.summary_hyperpar.name == m15_user_names(o)
    if size(r.summary_hyperpar, 1) > 0
        @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper, mode = max(hyper, mode))
        @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper, mode = max(hyper, mode))
    end
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary, mode = max(summary, mode))
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = fitted, mode = max(fitted, mode))
    reference = gvec(o.mlik)
    @test close_within(r.mlik.integration, reference[1]; atol = mlik, what = "mlik")
    @test close_within(r.mlik.gaussian, reference[2]; atol = mlik, what = "mlik")
end

@testset "M15 inla end to end, INLACompat (family $name)" for name in M15_FAMILY_GOLDENS
    g, formula, df, kwargs = m15_family_spec(name)
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0)
    m15_compare(r, g.output, name; m15_end_to_end_tolerances(name)...)
end

# With pc.alphaw, the Weibull fits are R-INLA's bit for bit, the cure
# model's included.
@testset "M15 Weibull fits with pc.alphaw, bit for bit (family $name)" for name in
        ("weibull_quantile", "weibullsurv_cure")
    g, formula, df, kwargs = m15_family_spec(name)
    alpha = PCAlphaW(5.0)
    family = name == "weibull_quantile" ? Likelihood(Weibull; link = QuantileLink(0.5), alpha) :
        Likelihood(Weibull; survival = true, cure = 2, beta1 = GaussianPrior(0.0, 0.1), beta2 = GaussianPrior(0.0, 0.1), alpha)
    r = inla(formula, df; merge(kwargs, (family = family,))..., numerics = INLACompat(), cmin = 0)
    test_family_parity(r, g.output, name)
end

@testset "M15 inla from R-INLA's mode, INLACompat (family $name)" for name in M15_FLAT
    g, formula, df, kwargs = m15_family_spec(name)
    o = g.output
    compiled = compile(formula, df; kwargs..., numerics = INLACompat())
    m = o.misc
    mode = ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode),
                     sqrt.(gvec(m.cov_intern_eigenvalues)), gmatrix(m.cov_intern_eigenvectors),
                     gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
    r = inla_result(compiled, theta_posterior(LogPosterior(compiled.model; numerics = INLACompat(), cmin = 0), mode))
    m15_compare(r, o, name; summary = 1e-5, hyper = 1e-5, mlik = 1e-5)
end

@testset "M15 exact numerics end to end (family $name)" for name in
        ("gompertzsurv", "cenpoisson", "stochvol", "pom", "binomial_robit", "sn")
    g, formula, df, kwargs = m15_family_spec(name)
    o = g.output
    r = inla(formula, df; kwargs..., cmin = 0)
    # Exact likelihoods (sn: exact log Φ) and mixture summaries differ from
    # R-INLA's by a few percent of an sd at most; θ* agrees closely.
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = 3e-2,
                         columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
    d = r.theta.mode.θ .- gvec(o.mode.theta)
    @test sqrt(d' * (gmatrix(o.misc.cov_intern) \ d)) < 0.05
end

@testset "M15 front end: Cox model, auxiliary data and options" begin
    g, df = m15_coxph_data()
    o = g.output
    # The front end's Cox model is R-INLA's fit bit for bit (inla.coxph's
    # expansion, as coxph's golden), without the companion to these tolerances.
    r = inla(@inlaformula(y ~ 1 + x), df; family = CoxPH(), numerics = INLACompat(), cmin = 0)
    @test r.summary_fixed.name == ["(Intercept)", "x"]
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = parity(0.0, 1e-4))
    @test r.summary_random["baseline.hazard"].ID == gvec(o.summary_random[Symbol("baseline.hazard")].data[:ID])
    @test summary_agrees(r.summary_random["baseline.hazard"], o.summary_random[Symbol("baseline.hazard")];
                         tol = parity(0.0, STANDALONE_STAGE.summary))
    @test r.summary_hyperpar.name == ["Precision for baseline.hazard"]
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = parity(0.0, 1e-3))
    # Per-observation auxiliary data by column name in `aux` (cenpoisson2).
    g2, formula, d2, kwargs = m15_family_spec("cenpoisson2")
    r2 = inla(@inlaformula(y ~ 1 + x), d2; family = CensoredPoisson, E = :E, aux = (low = :low, high = :high),
              numerics = INLACompat(), cmin = 0)
    @test summary_agrees(r2.summary_fixed, g2.output.summary_fixed; tol = parity(0.0, family_standalone("cenpoisson2").summary))
    @test_throws ArgumentError compile(formula, d2; family = Poisson(), aux = (low = :low,))
    # Ordinal responses: the number of classes comes from the data.
    g3, formula3, d3, _ = m15_family_spec("pom")
    m = compile(formula3, d3; family = CumulativeOrdinal).model
    @test only(m.observations).likelihood.family.classes == 4
end

@testset "Cox model with strata: a baseline hazard per stratum" begin
    g = load_golden("coxph_strata")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = [SurvivalTime(t, Int(e)) for (t, e) in zip(gvec(d.time), gvec(d.event))], x = gvec(d.x),
                   s = Int.(gvec(d.s)))
    m = coxph_expansion(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df, CoxPH(strata = :s))
    e = g.inputs.expanded
    @test m.data[!, Symbol("E..coxph")] == gvec(e[Symbol("E..coxph")])
    @test m.data[!, Symbol("baseline.hazard.strata")] == Int.(gvec(e[:s]))
    r = inla(@inlaformula(y ~ 1 + x), df; family = CoxPH(strata = :s), numerics = INLACompat(), cmin = 0)
    # R-INLA's fit bit for bit (without the companion within 1e-4: 6.6e-6 measured)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = parity(0.0, 1e-4))
    @test summary_agrees(r.summary_random["baseline.hazard"], o.summary_random[Symbol("baseline.hazard")];
                         tol = parity(0.0, STANDALONE_STAGE.summary))
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = parity(0.0, 1e-4))
    @test close_within(collect(r.mlik), gvec(o.mlik); rtol = parity(0.0, STANDALONE_STAGE.criteria), what = "mlik")
end
