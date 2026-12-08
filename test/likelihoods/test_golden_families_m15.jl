using IntegratedNestedLaplaceApproximation: ConditionedGaussian, component_theta, observation_aux, log_hyperprior,
    log_latent_normalizing_constant, loglik_derivatives, laplace, theta_names
using Distributions: logpdf

@isdefined(m15_family_spec) || include("family_goldens_m15.jl")
@isdefined(family_standalone) || include("family_standalone.jl")
@isdefined(config_theta) || (config_theta(k) = haskey(k, :theta) ? gvec(k.theta) : Float64[])

# Tolerances, from the sizes of R-INLA's own approximations and noise:
# * stdgaussian: R-INLA's 3-point stencil noise in the Gaussian constants (as in M3);
# * robit: R-INLA loses precision in log(1 - p) for p near 1 (LOG_1mp), which its
#   finite differences amplify;
# * zeroinflatednbinomial2: R-INLA's size·log1p(p - 1) for sizes near 10⁶, whose
#   rounding its finite-difference Hessians amplify (in the Laplace step);
# * weibullsurv_cure: finite-difference noise in R-INLA's derivatives (bgev's
#   and pom's are R-INLA's arithmetic, whose noise they then reproduce); its
#   log posterior without the companion: the pc.alphaw prior's one-sided
#   difference (step 10⁻⁶, R-INLA's) of a distance from Γ, whose MIT
#   function differs from Rmath's gammafn in the last bits (2.5e-10 measured).
m15_log_posterior_tolerance(name) =
    name == "stdgaussian" ? 1e-8 : name == "weibull_quantile" ? 1e-9 :
    name == "weibullsurv_cure" ? parity(1e-10, 2.5e-9) : 1e-10
# Families whose log-likelihood INLACompat computes in R-INLA's arithmetic
# (some of which R-INLA approximates or gets wrong): their derivatives are
# compared under INLACompat, bit for bit (the binomial's and gamma's quantile
# links with R-INLA's Rmath's qbeta and qgamma, from INLACompatGPL), and
# without INLACompatGPL to the standalone tolerances (family_standalone.jl).
const M15_COMPAT_ARITHMETIC = ("gamma_quantile", "binomial_quantile", "binomial_pquantile", "cenpoisson", "cenpoisson2",
                               "zeroinflatedpoisson2", "zeroinflatedbinomial2", "zeroinflatednbinomial2", "stochvolt",
                               "beta_censor", "pom", "pom_iid", "bgev", "gp", "stochvol", "gompertz", "gompertzsurv", "sn",
                               "poisson_logoffset", "poisson_logoffset_beta", "binomial_logitoffset", "tweedie",
                               "tweedie_small")
const M15_COMPAT_LIKELIHOODS = M15_COMPAT_ARITHMETIC
m15_gradient_tolerance(name) = name in M15_COMPAT_ARITHMETIC ? 0.0 :
    name == "binomial_robit" ? 2e-7 : name == "weibullsurv_cure" ? 5e-9 : 1e-9
m15_hessian_tolerance(name) = name in M15_COMPAT_ARITHMETIC ? 0.0 : 5e-4
m15_laplace_tolerances(name) = name in ("bgev", "zeroinflatednbinomial2") ? (Q = 2e-4, lp = 1e-4) : (Q = 3e-5, lp = 5e-5)

# R-INLA's log π(θ | y) at a stored configuration from its own mode and
# precision, with the log-likelihood as R-INLA evaluates it (INLACompat):
# log π(θ) + log π(y | x̂, θ) + log π(x̂ | θ) - log π_G(x̂ | θ, y).
function m15_log_posterior_errors(name, g, model)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    errors = Float64[]
    for k in cf.config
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
        push!(errors, abs(value - reference) / abs(reference))
    end
    return errors
end

@testset "M15 family golden: model, names and log posterior ($name)" for name in M15_FAMILY_GOLDENS
    g, formula, df, kwargs = m15_family_spec(name)
    model = compile(formula, df; kwargs...).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test theta_names(model) == m15_intern_names(g.output)
    @test theta_names(model; user = true) == m15_user_names(g.output)
    errors = m15_log_posterior_errors(name, g, model)
    @test !isempty(errors)
    @test maximum(errors) < m15_log_posterior_tolerance(name)
end

@testset "M15 family golden: derivatives at R-INLA's modes ($name)" for name in M15_FAMILY_GOLDENS
    g, formula, df, kwargs = m15_family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst_gradient = worst_hessian = 0.0
    for k in g.output.configs.config
        θ = config_theta(k)
        info = gmatrix(k.ll_info)
        η = model.A * gvec(k.mean) .+ model.offset
        full = component_theta(model, θ)
        numerics = name in M15_COMPAT_LIKELIHOODS ? INLACompat() : ExactNumerics()
        for (b, block) in enumerate(model.observations)
            _, g1, g2 = loglik_derivatives(block.likelihood, block.y, η[block.rows], full[b], block.aux, numerics)
            r = block.rows
            worst_gradient = max(worst_gradient, maximum(abs.(g1 .- info[r, 1]) ./ max.(1, abs.(info[r, 1]))))
            worst_hessian = max(worst_hessian, maximum(abs.(g2 .- info[r, 2]) ./ max.(1e-3, abs.(info[r, 2]))))
        end
    end
    # R-INLA's derivatives are 5-point finite differences (step 1e-3).
    @test worst_gradient <= parity(m15_gradient_tolerance(name), FAMILY_STANDALONE_DERIVATIVES.gradient)
    @test worst_hessian <= parity(m15_hessian_tolerance(name), FAMILY_STANDALONE_DERIVATIVES.hessian)
end

@testset "M15 family golden: Laplace at R-INLA's configurations ($name)" for name in M15_FAMILY_GOLDENS
    g, formula, df, kwargs = m15_family_spec(name)
    model = compile(formula, df; kwargs...).model
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    worst_mode = worst_Q = worst_lp = 0.0
    for k in cf.config
        θ = config_theta(k)
        r = laplace(model, θ; numerics = INLACompat(), cmin = 0)
        x̂, Q = gvec(k.mean), gsparse(k.Q)
        worst_mode = max(worst_mode, maximum(abs.(r.mode .- x̂)) / maximum(abs, x̂))
        worst_Q = max(worst_Q, maximum(abs.(Matrix(r.gaussian.Q) .- Matrix(Q))) / maximum(abs, Q))
        worst_lp = max(worst_lp, abs(r.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
    end
    # R-INLA's Newton iterations stop at an RMS step of 2.5e-6.
    tol = m15_laplace_tolerances(name)
    @test worst_mode < 1e-5
    @test worst_Q < tol.Q
    @test worst_lp < tol.lp
end
