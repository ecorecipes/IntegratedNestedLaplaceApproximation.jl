using IntegratedNestedLaplaceApproximation: ConditionedGaussian, component_theta, observation_aux, log_hyperprior,
    log_latent_normalizing_constant, loglik_derivatives, laplace, theta_names
using Distributions: logpdf

@isdefined(family_spec) || include("family_goldens.jl")
@isdefined(m17_derivative_errors) || include("family_goldens_m17.jl")
@isdefined(family_standalone) || include("family_standalone.jl")

# Configurations where R-INLA evaluates the same model as we do. A known R-INLA
# approximation elsewhere: its zero-inflated negative binomial switches to the
# Poisson pmf when μ/size < 1e-4 (sizes above ~e⁷ here).
function comparable(name, θ)
    name == "zeroinflatednbinomial0" && return θ[1] < 7
    return true
end

config_theta(k) = haskey(k, :theta) ? gvec(k.theta) : Float64[]

# Families whose log-likelihoods INLACompat computes in R-INLA's arithmetic.
const COMPAT_ARITHMETIC_FAMILIES = ("nbinomial", "nbinomial_variant2", "beta", "t", "zeroinflatedpoisson0",
                                    "zeroinflatedpoisson1", "zeroinflatedbinomial0", "zeroinflatedbinomial1",
                                    "zeroinflatednbinomial0", "zeroinflatednbinomial1", "lognormal", "loglogistic",
                                    "loglogistic_variant1", "loglogisticsurv", "betabinomial")

# R-INLA's log π(θ | y) at a stored configuration from its own mode and
# precision: log π(θ) + log π(y | x̂, θ) + log π(x̂ | θ) - log π_G(x̂ | θ, y),
# with the exact log-likelihood (at the comparable configurations) or that of
# `numerics` (at all of them).
function reconstruction_errors(name, g, model; numerics = nothing)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    errors = Float64[]
    for k in cf.config
        θ = config_theta(k)
        (numerics !== nothing || comparable(name, θ)) || continue
        x̂, Q, Qprior = gvec(k.mean), gsparse(k.Q), gsparse(k.Qprior)
        η = model.A * x̂ .+ model.offset
        full = component_theta(model, θ)
        ll(ℓ, y, η, θ, aux) = numerics === nothing ? loglik(ℓ, y, η, θ, aux) : loglik(ℓ, y, η, θ, aux, numerics)
        loglikelihood = sum(block.weights[i] * ll(block.likelihood, block.y[i], η[r], full[b], observation_aux(block.aux, i))
                            for (b, block) in enumerate(model.observations) for (i, r) in enumerate(block.rows))
        value = log_hyperprior(model, θ, INLACompat()) + log_latent_normalizing_constant(model, θ) + loglikelihood -
                dot(x̂, Qprior * x̂) / 2 - logpdf(ConditionedGaussian(Q, Q * x̂, model.constraints; δ = 1.490116e-8), x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        push!(errors, abs(value - reference) / abs(reference))
    end
    return errors
end

@testset "family golden: model, names and log posterior ($name)" for name in [FAMILY_GOLDENS; "multiple_likelihoods"]
    g, formula, df, kwargs = family_spec(name)
    model = compile(formula, df; kwargs...).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    expected = haskey(g.output, :internal_summary_hyperpar) ? String.(g.output.internal_summary_hyperpar.rownames) : String[]
    # R-INLA labels loglogisticsurv's shape as qloglogisticsurv's (a copy-paste
    # slip in inla-parse.c); we use the family's own name.
    name == "loglogisticsurv" && (expected = replace.(expected, "qloglogisticsurv" => "loglogisticsurv"))
    @test theta_names(model) == expected
    errors = reconstruction_errors(name, g, model)
    @test !isempty(errors)
    # R-INLA's censored log-normal uses an approximate normal CDF (error up to
    # 2e-3, inla_cdf_normal_fast).
    @test maximum(errors) < (name == "lognormalsurv" ? 2e-4 : 1e-10)
end

# Under INLACompat the zero-inflated negative binomials take R-INLA's Poisson
# limit, and the censored log-normal R-INLA's approximate normal CDF
# (inla_cdf_normal_fast), so that every configuration agrees; the censored
# log-normal's derivatives, in R-INLA's arithmetic, are R-INLA's bit for bit.
@testset "family golden: R-INLA's approximations under INLACompat ($name)" for name in
        ("zeroinflatednbinomial0", "zeroinflatednbinomial1", "lognormalsurv")
    g, formula, df, kwargs = family_spec(name)
    model = compile(formula, df; kwargs...).model
    errors = reconstruction_errors(name, g, model; numerics = INLACompat())
    @test length(errors) == length(g.output.configs.config)
    @test maximum(errors) < 1e-10
    name == "lognormalsurv" && test_exact_derivatives(m17_derivative_errors(g, model, INLACompat()))
end

@testset "family golden: derivatives at R-INLA's modes ($name)" for name in
        filter(!=("lognormalsurv"), [FAMILY_GOLDENS; "multiple_likelihoods"])
    g, formula, df, kwargs = family_spec(name)
    model = compile(formula, df; kwargs...).model
    worst_gradient = worst_hessian = 0.0
    for k in g.output.configs.config
        θ = config_theta(k)
        comparable(name, θ) || continue
        info = gmatrix(k.ll_info)
        η = model.A * gvec(k.mean) .+ model.offset
        full = component_theta(model, θ)
        for (b, block) in enumerate(model.observations)
            _, g1, g2 = loglik_derivatives(block.likelihood, block.y, η[block.rows], full[b], block.aux, ExactNumerics())
            r = block.rows
            worst_gradient = max(worst_gradient, maximum(abs.(g1 .- info[r, 1]) ./ max.(1, abs.(info[r, 1]))))
            worst_hessian = max(worst_hessian, maximum(abs.(g2 .- info[r, 2]) ./ max.(1e-3, abs.(info[r, 2]))))
        end
    end
    # R-INLA's derivatives are 5-point finite differences (step 1e-4).
    @test worst_gradient < 1e-9
    @test worst_hessian < 5e-4
    # Under INLACompat, those of the log-likelihoods computed in R-INLA's
    # arithmetic (compat_logliks.jl), at every configuration, bit for bit.
    name in COMPAT_ARITHMETIC_FAMILIES && test_exact_derivatives(m17_derivative_errors(g, model, INLACompat()))
end

@testset "family golden: Laplace at R-INLA's configurations ($name)" for name in
        [FAMILY_GOLDENS; "multiple_likelihoods"]
    g, formula, df, kwargs = family_spec(name)
    model = compile(formula, df; kwargs...).model
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    worst_mode = worst_Q = worst_lp = 0.0
    for k in cf.config
        θ = config_theta(k)
        comparable(name, θ) || continue
        r = laplace(model, θ; numerics = INLACompat(), cmin = 0)
        x̂, Q = gvec(k.mean), gsparse(k.Q)
        worst_mode = max(worst_mode, maximum(abs.(r.mode .- x̂)) / maximum(abs, x̂))
        worst_Q = max(worst_Q, maximum(abs.(Matrix(r.gaussian.Q) .- Matrix(Q))) / maximum(abs, Q))
        worst_lp = max(worst_lp, abs(r.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
    end
    # R-INLA's Newton iterations stop at an RMS step of 2.5e-6 and use the
    # precision of the previous iterate (class T2); non-log-concave
    # zero-inflated likelihoods converge more slowly.
    @test worst_mode < 5e-6
    @test worst_Q < 3e-5
    @test worst_lp < 5e-5
end

@testset "implicit θ-gradient with clamped curvatures (zero-inflated Poisson)" begin
    # At y = 0 the type-1 zero-inflated likelihood is convex in η; with cmin = 0
    # those curvatures are clamped out of the Gaussian approximation but not
    # out of the Hessian that moves the mode.
    g, formula, df, kwargs = family_spec("zeroinflatedpoisson1")
    model = compile(formula, df; kwargs...).model
    θ = gvec(g.output.mode.theta)
    f(t) = laplace(model, t; cmin = 0).log_posterior
    h = 1e-5
    @test only(IntegratedNestedLaplaceApproximation.laplace_gradient(model, θ, laplace(model, θ; cmin = 0); cmin = 0)) ≈
          (f(θ .+ h) - f(θ .- h)) / 2h rtol = 1e-5
end
