using IntegratedNestedLaplaceApproximation: ConditionedGaussian, LinearConstraints,
    covariance_on_pattern, selected_inverse, LOG_NORMC_GAUSSIAN
using Distributions: Gamma, Poisson, logpdf

# R-INLA's kriging regulariser δ as written to Model.ini (7 significant digits).
const INLA_CONSTR_DELTA = 1.490116e-8

function golden_constraints(cf)
    n = gint(cf.n)
    haskey(cf, :constr) || return LinearConstraints(n)
    return LinearConstraints(gmatrix(cf.constr.A), gvec(cf.constr.e))
end

@testset "R-INLA Qinv equals the conditioned covariance (poisson_iid_rw1)" begin
    cf = load_golden("poisson_iid_rw1").output.configs
    constraints = golden_constraints(cf)
    worst = 0.0
    for k in cf.config
        Q = gsparse(k.Q)
        x̂ = gvec(k.mean)
        # b = Q x̂ makes the unconstrained mean x̂, which already satisfies Cx = e.
        g = ConditionedGaussian(Q, Q * x̂, constraints; δ = INLA_CONSTR_DELTA)
        Σ = covariance_on_pattern(g)
        Qinv = gsparse(k.Qinv)
        rows, cols, vals = findnz(Qinv)
        # Kriging cancels large unconstrained variances (~1/(20·1e-4) here, from
        # the rw1 ridge and the flat intercept), so errors scale with those.
        scale = maximum(abs, nonzeros(selected_inverse(g.chol)))
        worst = max(worst, maximum(abs.(vals .- Σ[CartesianIndex.(rows, cols)])) / scale)
    end
    @test worst < 1e-14
end

@testset "Laplace log-posterior reconstruction (poisson_iid_rw1)" begin
    # log π̃(θ|y) = E + J - G at the stored mode x̂ (Rue, Martino and Chopin,
    # 2009, doi:10.1111/j.1467-9868.2008.00700.x). Priors and normalising constants are
    # written out by hand here; later milestones compute them from the model.
    golden = load_golden("poisson_iid_rw1")
    cf = golden.output.configs
    data = golden.inputs.data
    y, E = gvec(data.y), gvec(data.E)
    A = gsparse(cf.A; symmetric = false)
    constraints = golden_constraints(cf)
    nc = 1
    loggamma_prior(θ) = logpdf(Gamma(1.0, 1 / 5e-5), exp(θ)) + θ
    maxlp = gscalar(cf.max_log_posterior)
    worst = 0.0
    for k in cf.config
        θg, θt = gvec(k.theta)
        Q, Qprior, x̂ = gsparse(k.Q), gsparse(k.Qprior), gvec(k.mean)
        Eθ = loggamma_prior(θg) + loggamma_prior(θt) +
             4 * LOG_NORMC_GAUSSIAN + 4 / 2 * θg +          # iid, N = 4, rank deficiency 0
             19 * LOG_NORMC_GAUSSIAN + 19 / 2 * θt +        # rw1, N = 20, rank deficiency 1
             LOG_NORMC_GAUSSIAN + log(0.001) / 2            # slope ~ N(0, 1/0.001); flat intercept adds 0
        η = A * x̂
        J = sum(logpdf(Poisson(E[i] * exp(η[i])), Int(y[i])) for i in eachindex(y)) -
            dot(x̂, Qprior * x̂) / 2
        g = ConditionedGaussian(Q, Q * x̂, constraints; δ = INLA_CONSTR_DELTA)
        G = logpdf(g, x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        worst = max(worst, abs(Eθ + J - G - reference) / abs(reference))
    end
    @test worst < 1e-12
end
