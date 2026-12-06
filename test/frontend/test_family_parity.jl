# R-INLA's families re-expressed with Family(...), with the built-ins' names,
# priors and initial values: their fits equal the built-ins' (bit for bit
# where the arithmetic is the same) and agree with R-INLA's goldens at the
# built-ins' tolerances (docs/src/design.md, "Likelihood families").

using IntegratedNestedLaplaceApproximation: compile, rinla_model, set_compat_reordering!, inla_result, theta_posterior,
    amath_exp, amath_log, amath_pow, amath_expm1, inla_lnfact, gsl_cdf_poisson_P, gmrflib_cdfnorm
using DataFrames: DataFrame, nrow

# After test_inla.jl and test_families_inla.jl, whose helpers (summary_agrees,
# summary_tolerance, mlik_tolerance) it uses.
@isdefined(family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

# The built-ins' analytic η-derivatives (count_families.jl, families.jl, ...),
# written for Family; without them the derivatives come from ForwardDiff.
poisson_derivatives(y, η, θ, aux) = (μ = aux.E * exp(η); (y - μ, -μ))
function nbinomial_derivatives(y, η, θ, aux)
    n, μ = θ.size, aux.E * exp(η)
    q = μ / (n + μ)
    return (y - (n + y) * q, -(n + y) * q * (n / (n + μ)))
end
gamma_derivatives(y, η, θ, aux) = (a = aux.scale * θ.precision; t = a * y * exp(-η); (t - a, -t))
student_factor(θ, aux) = sqrt(aux.scale * θ.precision * θ.dof / (θ.dof - 2))
function student_derivatives(y, η, θ, aux)
    ν, f = θ.dof, student_factor(θ, aux)
    z = (y - η) * f
    s = ν + z^2
    return ((ν + 1) * f * z / s, -(ν + 1) * f^2 * (ν - z^2) / s^2)
end

# R-INLA's hyperparameters of these families (as the built-ins give them).
const NB_SIZE = Hyperparameter("log size for the nbinomial observations (1/overdispersion)", LogTransform(), PCMGamma(7.0),
                               log(10); user_name = "size for the nbinomial observations (1/overdispersion)")
const GAMMA_PRECISION = Hyperparameter("Intern precision-parameter for the Gamma observations", LogTransform(),
                                       LogGamma(1.0, 0.01), log(100); user_name = "Precision-parameter for the Gamma observations")
const BETA_PRECISION = Hyperparameter("intern precision-parameter for the beta observations", LogTransform(),
                                      LogGamma(1.0, 0.1), log(10); user_name = "precision parameter for the beta observations")
const T_PRECISION = Hyperparameter("log precision for the student-t observations", LogTransform(), LogGamma(1.0, 5e-5), 0.0;
                                   user_name = "precision for the student-t observations")
const T_DOF = Hyperparameter("dof_intern for student-t", ShiftedLogTransform(2.0), PCDof(15.0, 0.5), 5.0;
                             user_name = "degrees of freedom for student-t")
const WEIBULL_ALPHA = Hyperparameter("alpha_intern for weibullsurv", ScaledLogTransform(0.1), PCAlphaW(5.0), -2.0;
                                     user_name = "alpha parameter for weibullsurv")
const ZIP_PROBABILITY = Hyperparameter("intern zero-probability parameter for zero-inflated poisson_1", LogitTransform(),
                                       GaussianPrior(-1.0, 0.2), -1.0;
                                       user_name = "zero-probability parameter for zero-inflated poisson_1")

# Each family with and without the built-in's analytic derivatives.
function parity_family(name; analytic::Bool = true)
    d(f) = analytic ? f : nothing
    name == "poisson" &&
        return Family("poisson"; link = LogLink(), aux = (E = 1.0,), distribution = (μ, θ, aux) -> Poisson(aux.E * μ),
                      derivatives = d(poisson_derivatives))
    name == "nbinomial" &&
        return Family("nbinomial"; link = LogLink(), aux = (E = 1.0,), hyperparameters = (size = NB_SIZE,),
                      distribution = (μ, θ, aux) -> NegativeBinomial(θ.size, θ.size / (θ.size + aux.E * μ)),
                      derivatives = d(nbinomial_derivatives))
    name == "gamma" &&
        return Family("gamma"; link = LogLink(), aux = (scale = 1.0,), hyperparameters = (precision = GAMMA_PRECISION,),
                      distribution = (μ, θ, aux) -> (φ = aux.scale * θ.precision; Gamma(φ, μ / φ)),
                      derivatives = d(gamma_derivatives))
    name == "beta" &&
        return Family("beta"; link = LogitLink(), aux = (scale = 1.0,), hyperparameters = (precision = BETA_PRECISION,),
                      distribution = (μ, θ, aux) -> (φ = aux.scale * θ.precision; Beta(μ * φ, (1 - μ) * φ)))
    name == "t" &&
        return Family("t"; link = IdentityLink(), aux = (scale = 1.0,),
                      hyperparameters = (precision = T_PRECISION, dof = T_DOF),
                      distribution = (μ, θ, aux) -> μ + TDist(θ.dof) / student_factor(θ, aux),
                      derivatives = d(student_derivatives))
    name == "weibullsurv" &&
        return Family("weibullsurv"; link = LogLink(), hyperparameters = (alpha = WEIBULL_ALPHA,),
                      distribution = (μ, θ, aux) -> Weibull(θ.alpha, μ^(-1 / θ.alpha)))
    name == "zeroinflatedpoisson1" &&
        return Family("zeroinflatedpoisson1"; link = LogLink(), aux = (E = 1.0,),
                      hyperparameters = (probability = ZIP_PROBABILITY,),
                      distribution = (μ, θ, aux) -> ZeroInflated(Poisson(aux.E * μ), θ.probability))
    throw(ArgumentError(name))
end

# The built-ins' analytic derivatives (none for beta, the zero-inflated
# Poisson and survival responses: ForwardDiff on both sides).
has_builtin_derivatives(name) = name in ("poisson", "nbinomial", "gamma", "t")

# R-INLA's Poisson as its C code computes it (loglikelihood_poisson): the
# opt-in to R-INLA's arithmetic under INLACompat.
function rinla_poisson_logpdf(y, η, θ, aux)
    E = Float64(aux.E)
    normc = fma(Float64(y), E > 0 ? amath_log(E) : 0.0, -inla_lnfact(y))
    e = amath_exp(η)
    return y > 0 ? fma(-E, e, fma(Float64(y), η, normc)) : fma(-E, e, normc)
end
function rinla_poisson_cdf(y, η, θ, aux)
    μ = aux.E * amath_exp(η)
    iszero(μ) && return iszero(y) ? 1.0 : NaN
    μ > 10000.0 && return gmrflib_cdfnorm((y + 0.5 - μ) / sqrt(μ))
    return gsl_cdf_poisson_P(unsafe_trunc(Int, y), μ)
end
rinla_poisson() = Family("poisson"; link = LogLink(), aux = (E = 1.0,), distribution = (μ, θ, aux) -> Poisson(aux.E * μ),
                         derivatives = poisson_derivatives,
                         compat = (logpdf = rinla_poisson_logpdf, cdf = rinla_poisson_cdf))

# R-INLA's weibullsurv as its C code computes it (loglikelihood_weibull,
# variant 0: α = exp(0.1θ), λ = exp(η), log λ + log α + (α - 1) log y - λy^α,
# the CDF 1 - exp(-λy^α) and, for the censored and truncated responses (here
# censored), the log survival function -λy^α of its fork's
# fix/126-survival-truncation-precision-loss), with pc.alphaw.
function rinla_weibull_parameters(η, θ)
    α = amath_exp(0.1 * θ[1])
    return α, amath_exp(η)
end
function rinla_weibull_logpdf(y, η, θ, aux)
    α, λ = rinla_weibull_parameters(η, θ)
    return fma(-λ, amath_pow(Float64(y), α), amath_log(λ) + fma(α - 1.0, amath_log(Float64(y)), amath_log(α)))
end
rinla_weibull_cdf(y, η, θ, aux) = ((α, λ) = rinla_weibull_parameters(η, θ); -amath_expm1(-(λ * amath_pow(Float64(y), α))))
rinla_weibull_logccdf(y, η, θ, aux) = ((α, λ) = rinla_weibull_parameters(η, θ); -(λ * amath_pow(Float64(y), α)))
const RINLA_WEIBULL_ALPHA = Hyperparameter("alpha_intern for weibullsurv", ScaledLogTransform(0.1),
                                           PCAlphaW(5.0), -2.0; user_name = "alpha parameter for weibullsurv")
rinla_weibull() = Family("weibullsurv"; link = LogLink(), hyperparameters = (alpha = RINLA_WEIBULL_ALPHA,),
                         distribution = (μ, θ, aux) -> Weibull(θ.alpha, μ^(-1 / θ.alpha)),
                         compat = (logpdf = rinla_weibull_logpdf, cdf = rinla_weibull_cdf, logccdf = rinla_weibull_logccdf))

# The golden models: formula, data and keywords.
function parity_spec(name)
    if name == "poisson"
        g = load_golden("poisson_iid_rw1")
        d = g.inputs.data
        df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
        return g, @inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df, (family = Poisson(), E = :E)
    end
    return family_spec(name)
end

const PARITY_NAMES = ["poisson", "nbinomial", "gamma", "beta", "t", "weibullsurv", "zeroinflatedpoisson1"]

summary_tables(r) = [r.summary_fixed, r.summary_hyperpar, r.internal_summary_hyperpar, r.summary_linear_predictor,
                     r.summary_fitted_values, (r.summary_random[k] for k in sort(collect(keys(r.summary_random))))...]

# The largest differences between two fits: of their summaries in units of
# the posterior sd (the means, sds and quantiles, and separately the modes),
# and of their marginal likelihoods and criteria.
function fit_differences(a, b)
    summary(columns) = maximum(maximum(abs(x[i, c] - y[i, c]) / y.sd[i] for c in columns, i in 1:nrow(y); init = 0.0)
                               for (x, y) in zip(summary_tables(a), summary_tables(b)))
    criteria = [a.mlik.integration - b.mlik.integration, a.mlik.gaussian - b.mlik.gaussian]
    if a.dic !== nothing
        push!(criteria, a.dic.dic - b.dic.dic, a.waic.waic - b.waic.waic)
        append!(criteria, skipmissing(a.cpo.cpo .- b.cpo.cpo), skipmissing(a.cpo.pit .- b.cpo.pit))
    end
    return (summaries = summary(("mean", "sd", "0.025quant", "0.5quant", "0.975quant")), modes = summary(("mode",)),
            criteria = maximum(abs, criteria))
end

# Fits that agree to machine precision: the marginal modes, found by a search
# that stops at about 1e-8, to that search's precision.
machine_precision(a, b) = (d = fit_differences(a, b); d.summaries < 1e-9 && d.modes < 1e-7 && d.criteria < 1e-9)

same_fit(a, b) = all(isequal(x, y) for (x, y) in zip(summary_tables(a), summary_tables(b))) && a.mlik == b.mlik &&
                 (a.dic === nothing || (a.dic.dic == b.dic.dic && a.waic.waic == b.waic.waic &&
                                        isequal(a.cpo.cpo, b.cpo.cpo) && isequal(a.cpo.pit, b.cpo.pit)))

@testset "Family parity, exact numerics ($name)" for name in PARITY_NAMES
    g, formula, df, kwargs = parity_spec(name)
    options = (kwargs..., cmin = 0, dic = true, waic = true, cpo = true)
    builtin = inla(formula, df; options...)
    fit = inla(formula, df; options..., family = parity_family(name))
    @test all(names(x) == names(y) && (!hasproperty(y, :name) || x.name == y.name)
              for (x, y) in zip(summary_tables(fit), summary_tables(builtin)))
    if name in ("beta", "zeroinflatedpoisson1", "poisson")
        # The built-in beta takes 1 - μ from the link (logistic(-η)), the
        # zero-inflated Poisson's p is logistic(θ) = eᶿ/(1 + eᶿ) where the
        # logit transform gives 1/(1 + e⁻ᶿ), and the built-in Poisson computes
        # y log λ from η itself: all differ in the last bit.
        @test machine_precision(fit, builtin)
    else
        @test same_fit(fit, builtin)
    end
    if has_builtin_derivatives(name)
        # ForwardDiff rather than the built-in's formulas: the last bits differ.
        plain = inla(formula, df; options..., family = parity_family(name; analytic = false))
        @test machine_precision(plain, builtin)
    end
end

@testset "Family parity, INLACompat ($name)" for name in PARITY_NAMES
    g, formula, df, kwargs = parity_spec(name)
    options = (kwargs..., cmin = 0, numerics = INLACompat())
    builtin = inla(formula, df; options...)
    fit = inla(formula, df; options..., family = parity_family(name))
    # The built-ins compute their log-likelihoods as R-INLA's C code does
    # (poisson_families.jl, compat_logliks.jl, INLAGamma and INLAWeibull), the
    # families with Distributions.jl: the last bits differ, and R-INLA's
    # finite differences (step 1e-4) and its optimiser amplify the
    # difference, up to 2e-3 sd for the zero-inflated Poisson, whose
    # posterior is flat where R-INLA's optimiser stops (test_families_inla.jl).
    # R-INLA's golden at the tolerances of fits not in R-INLA's arithmetic
    # (the built-ins' are R-INLA's bit for bit, test_families_inla.jl).
    o = g.output
    st = STANDALONE_STAGE
    tol = parity(name == "poisson" ? 5e-4 : name == "zeroinflatedpoisson1" ? 3e-3 : 1e-3, st.summary)
    @test fit.summary_hyperpar.name == builtin.summary_hyperpar.name
    @test summary_agrees(fit.summary_fixed, o.summary_fixed; tol = tol)
    for (term, s) in fit.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = tol)
    end
    if nrow(fit.summary_hyperpar) > 0
        @test summary_agrees(fit.summary_hyperpar, o.summary_hyperpar; tol = parity(1e-2, st.hyper))
        @test summary_agrees(fit.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = parity(1e-2, st.hyper))
    end
    @test summary_agrees(fit.summary_linear_predictor, o.summary_linear_predictor; tol = tol)
    @test summary_agrees(fit.summary_fitted_values, o.summary_fitted_values; tol = tol)
    mlik = gvec(o.mlik)
    mtol = parity(name in ("weibull", "zeroinflatedpoisson1") ? 5e-3 : 1e-3, st.mlik)
    @test close_within(fit.mlik.integration, mlik[1]; atol = mtol, what = "mlik")
    @test close_within(fit.mlik.gaussian, mlik[2]; atol = mtol, what = "mlik")
end

# A family opts in to R-INLA's arithmetic with `compat`: R-INLA's Poisson
# log-likelihood and CDF in terms of η, as in its C code. The fit then equals
# R-INLA's to the last bit, as the built-in Poisson's does
# (test_inla_optimizer.jl).
@testset "Family with R-INLA's arithmetic: bit for bit (taucs_poisson_iid_rw1)" begin
    g = load_golden("taucs_poisson_iid_rw1")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    parts = rinla_model(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = rinla_poisson(),
                       E = :E, numerics = INLACompat())
    set_compat_reordering!(compiled.model, Int.(g.output.remap))
    r = inla_result(compiled, theta_posterior(compiled.model; numerics = INLACompat(), design = GridDesign(), cmin = 0);
                    dic = true, waic = true, cpo = true)
    fit = g.output.fit
    st = STANDALONE_STAGE
    same(ours, golden) = all(Float64.(ours[!, c]) == gvec(golden.data[Symbol(c)]) for c in String.(golden.columns))
    close(ours, golden, tol = st.summary) = same_table(ours, golden; standalone = tol, what = "summary")
    @test close(r.summary_fixed, fit.summary_fixed)
    @test close(r.summary_random["g"], fit.summary_random.g) && close(r.summary_random["t"], fit.summary_random.t)
    @test close(r.summary_hyperpar, fit.summary_hyperpar, st.hyper) &&
          close(r.internal_summary_hyperpar, fit.internal_summary_hyperpar, st.hyper)
    @test close(r.summary_linear_predictor, fit.summary_linear_predictor)
    @test close(r.summary_fitted_values, fit.summary_fitted_values)
    @test parity_close(collect(values(r.mlik)), gvec(fit.mlik); tol = st.mlik, what = "mlik")
    c = load_golden("taucs_poisson_iid_rw1_criteria").output
    numbers(x) = Float64[ismissing(xi) ? NaN : xi for xi in vcat(x)]
    @test parity_close([numbers(r.dic.dic); numbers(r.waic.waic)], [gvec(c.dic.dic); gvec(c.waic.waic)];
                       tol = st.deviance, what = "DIC, WAIC")
    @test all(criteria_match(getproperty(r.cpo, k), gvec(c.cpo[k]); what = "CPO $k") for k in (:cpo, :pit, :failure))
    # Without `compat` the same Family uses Distributions.jl's Poisson, which
    # differs from R-INLA's arithmetic in the last bits.
    plain = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset,
                    family = parity_family("poisson"), E = :E, numerics = INLACompat())
    set_compat_reordering!(plain.model, Int.(g.output.remap))
    rp = inla_result(plain, theta_posterior(plain.model; numerics = INLACompat(), design = GridDesign(), cmin = 0))
    @test !same(rp.summary_fixed, fit.summary_fixed)
    @test summary_agrees(rp.summary_fixed, fit.summary_fixed; tol = parity(5e-4, st.summary))
end

# So for a survival family: R-INLA's weibullsurv, with its pc.alphaw, equals
# R-INLA's fit of censored times bit for bit, as the built-in does
# (test_families_inla.jl).
@testset "Family with R-INLA's arithmetic: bit for bit (weibullsurv)" begin
    g, formula, df, kwargs = family_spec("weibullsurv")
    @test any(y -> y.event == 0, df.y)
    r = inla(formula, df; merge(kwargs, (family = rinla_weibull(),))..., numerics = INLACompat(), cmin = 0)
    test_family_parity(r, g.output, "weibullsurv")
end
