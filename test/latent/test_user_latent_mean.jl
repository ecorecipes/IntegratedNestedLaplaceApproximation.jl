using IntegratedNestedLaplaceApproximation: LatentTerm, precision, prior_linear_term, log_normalizing_constant, has_prior_mean,
    prior_mean, component_theta, log_hyperprior, log_latent_normalizing_constant, observation_aux, ConditionedGaussian,
    compile, StatsModels
using Distributions: MvNormal, logpdf, Gamma, Normal
using SparseArrays: spdiagm

# An AR(1) field around an unknown level θ₃ (test/reference/R/rgeneric_mean.R):
# R-INLA's inla.rgeneric.ar1.model parameterisation, Gamma(1, 1) on κ and
# N(0, 1) on θ₂ and θ₃.
function ar1_level(n; constant = true)
    # in the arithmetic of the golden's R functions (r_exp, r_log and r_dnorm_log, test/golden.jl)
    function Q(θ)
        κ, ρ = r_exp(θ[1]), 2 * r_exp(θ[2]) / (1 + r_exp(θ[2])) - 1
        q = κ / (1 - ρ^2)
        return spdiagm(0 => [q; fill(q * (1 + ρ^2), n - 2); q], 1 => fill(-q * ρ, n - 1), -1 => fill(-q * ρ, n - 1))
    end
    log_prior(θ) = logpdf(Gamma(1, 1), r_exp(θ[1])) + θ[1] + r_dnorm_log(θ[2]) + r_dnorm_log(θ[3])
    function log_constant(θ)
        κ, ρ = r_exp(θ[1]), 2 * r_exp(θ[2]) / (1 + r_exp(θ[2])) - 1
        return n * (-0.5 * r_log(2π) + 0.5 * r_log(κ / (1 - ρ^2))) + 0.5 * r_log(1 - ρ^2)
    end
    return UserLatent(n, Q, [1.0, 1.0, 0.0]; mean = θ -> fill(θ[3], n), log_prior = log_prior,
                      log_normalizing_constant = constant ? log_constant : nothing)
end

@testset "UserLatent with a mean (rgeneric's mu)" begin
    n = 6
    θ = [0.4, 0.7, 1.3]
    for constant in (true, false)
        t = LatentTerm("x", ar1_level(n; constant = constant))
        @test has_prior_mean(t.model)
        @test prior_mean(t.model, θ) == fill(1.3, n)
        # log π(x | θ) = c - ½xᵀQx + bᵀx is the density of N(μ, Q⁻¹).
        Q = precision(t, θ)
        b, μ = prior_linear_term(t, θ)
        x = [0.3, -0.2, 1.1, 0.8, 1.5, 2.0]
        @test log_normalizing_constant(t, θ) - dot(x, Q * x) / 2 + dot(b, x) ≈ logpdf(MvNormal(μ, Symmetric(inv(Matrix(Q)))), x) rtol = 1e-12
    end
    # A constant mean as a vector; it must have one entry per node.
    m = UserLatent(3, θ -> sparse(exp(θ[1]) * I, 3, 3), [0.0]; mean = [1.0, 2.0, 3.0])
    @test prior_mean(m, [0.5]) == [1.0, 2.0, 3.0]
    @test_throws DimensionMismatch UserLatent(3, θ -> sparse(exp(θ[1]) * I, 3, 3), [0.0]; mean = θ -> zeros(2))
    @test !has_prior_mean(UserLatent(3, θ -> sparse(exp(θ[1]) * I, 3, 3), [0.0]))
end

# R-INLA's log π(θ | y) at its stored configurations, from its mode and
# precision, with the prior's linear term bᵀx̂ of the mean.
function user_mean_log_posterior_errors(g, model)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    return map(cf.config) do k
        θ = gvec(k.theta)
        x̂, Q, Qprior = gvec(k.mean), gsparse(k.Q), gsparse(k.Qprior)
        η = model.A * x̂ .+ model.offset
        full = component_theta(model, θ)
        b = IntegratedNestedLaplaceApproximation.prior_linear_term(model, full)
        loglikelihood = sum(loglik(block.likelihood, block.y[i], η[r], full[c], observation_aux(block.aux, i), INLACompat())
                            for (c, block) in enumerate(model.observations) for (i, r) in enumerate(block.rows))
        value = log_hyperprior(model, θ, INLACompat()) + log_latent_normalizing_constant(model, θ) + loglikelihood -
                dot(x̂, Qprior * x̂) / 2 + dot(b, x̂) - logpdf(ConditionedGaussian(Q, Q * x̂, model.constraints; δ = 1.490116e-8), x̂)
        abs(value - (gscalar(k.log_posterior_orig) + maxlp)) / abs(gscalar(k.log_posterior_orig) + maxlp)
    end
end

@testset "UserLatent with a mean: R-INLA's rgeneric with mu ($name)" for name in ("latent_rgeneric_mean",
                                                                                 "latent_rgeneric_mean_numerical")
    g = load_golden(name)
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), z = gvec(d.z), idx = Int.(gvec(d.idx)))
    level = ar1_level(size(df, 1); constant = name == "latent_rgeneric_mean")
    formula = @inlaformula(y ~ 0 + z + f(idx, level))
    model = compile(StatsModels.@formula(y ~ 0 + z), df; random = [RandomTerm(:idx, level)], family = Poisson()).model
    @test model.A == gsparse(g.output.configs.A; symmetric = false)
    @test maximum(user_mean_log_posterior_errors(g, model)) < 1e-12
    r = inla(formula, df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    o = g.output
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    test_bit_for_bit(r, o)                      # R-INLA's fits bit for bit (deterministic goldens)
end
