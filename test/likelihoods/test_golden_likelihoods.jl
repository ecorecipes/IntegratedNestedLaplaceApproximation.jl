using IntegratedNestedLaplaceApproximation: loglik_derivatives, inla_stencil_derivatives, logdensity,
    log_normalizing_constant, hyperparameters, ConditionedGaussian, LinearConstraints, FixedEffects,
    INLA_DEFAULT_STEP

@testset "ll.info derivatives (poisson_iid_rw1)" begin
    golden = load_golden("poisson_iid_rw1")
    cf = golden.output.configs
    y, E = gvec(golden.inputs.data.y), gvec(golden.inputs.data.E)
    A = gsparse(cf.A; symmetric = false)
    ℓ = Likelihood(Poisson)
    worst = Dict(:grad_exact => 0.0, :hess_exact => 0.0, :grad_compat => 0.0, :hess_compat => 0.0)
    for k in cf.config
        info = gmatrix(k.ll_info)
        η = A * gvec(k.mean)
        _, g, h = loglik_derivatives(ℓ, y, η, Float64[], (E = E,), ExactNumerics())
        for i in eachindex(y)
            f(x) = loglik(ℓ, y[i], x, Float64[], (E = E[i],))
            _, gc, hc = inla_stencil_derivatives(f, η[i], INLA_DEFAULT_STEP)
            scale = max(1, abs(info[i, 1]))
            worst[:grad_exact] = max(worst[:grad_exact], abs(g[i] - info[i, 1]) / scale)
            worst[:hess_exact] = max(worst[:hess_exact], abs(h[i] - info[i, 2]) / abs(info[i, 2]))
            worst[:grad_compat] = max(worst[:grad_compat], abs(gc - info[i, 1]) / scale)
            worst[:hess_compat] = max(worst[:hess_compat], abs(hc - info[i, 2]) / abs(info[i, 2]))
        end
    end
    # R-INLA's stored derivatives are finite differences (step 1e-3).
    @test worst[:grad_exact] < 1e-9
    @test worst[:hess_exact] < 1e-6
    @test worst[:grad_compat] < 1e-9
    @test worst[:hess_compat] < 1e-6
end

# Laplace reconstruction E + J - G at the stored mode, from model components.
function reconstruction_error(name, likelihood, terms_of, fixed_names; aux_of = g -> (;), absolute = false)
    golden = load_golden(name)
    cf = golden.output.configs
    y = gvec(golden.inputs.data.y)
    aux = aux_of(golden)
    A = gsparse(cf.A; symmetric = false)
    constraints = get(cf, :constr, nothing) === nothing ? LinearConstraints(gint(cf.n)) :
        LinearConstraints(gmatrix(cf.constr.A), gvec(cf.constr.e))
    terms = terms_of(golden)
    fixed = FixedEffects(fixed_names)
    nlik = length(hyperparameters(likelihood))
    maxlp = gscalar(cf.max_log_posterior)
    worst = 0.0
    for k in cf.config
        θ = gvec(k.theta)
        θlik = θ[1:nlik]
        Eθ = sum((logdensity(h.prior, v) for (h, v) in zip(hyperparameters(likelihood), θlik)); init = 0.0) +
             log_normalizing_constant(fixed)
        j = nlik + 1
        for t in terms
            # The term's free hyperparameters take R-INLA's θ, the fixed ones their values.
            hs = hyperparameters(t)
            free = findall(h -> !h.fixed, hs)
            θt = [h.initial for h in hs]
            θt[free] = θ[j:(j + length(free) - 1)]
            Eθ += sum(logdensity(hs[i].prior, θt[i]) for i in free) + log_normalizing_constant(t, θt)
            j += length(free)
        end
        Q, Qprior, x̂ = gsparse(k.Q), gsparse(k.Qprior), gvec(k.mean)
        η = A * x̂
        J = sum(loglik(likelihood, y[i], η[i], θlik, map(v -> v[i], aux)) for i in eachindex(y)) -
            dot(x̂, Qprior * x̂) / 2
        G = logpdf(ConditionedGaussian(Q, Q * x̂, constraints; δ = 1.490116e-8), x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        err = abs(Eθ + J - G - reference)
        worst = max(worst, absolute ? err : err / abs(reference))
    end
    return worst
end

@testset "log-posterior reconstruction (poisson_iid_rw1)" begin
    err = reconstruction_error("poisson_iid_rw1", Likelihood(Poisson),
        g -> (LatentTerm("g", IID(4)), LatentTerm("t", RW1(1:20))), ["(Intercept)", "x"];
        aux_of = g -> (E = gvec(g.inputs.data.E),))
    @test err < 1e-12
end

@testset "Gaussian-data log-posterior reconstruction ($name)" for (name, terms_of) in (
        ("gaussian_regression", g -> ()),
        ("latent_rw2_irregular", g -> (LatentTerm("s", RW2(sort(unique(gvec(g.inputs.data.s))))),)),
        ("latent_ar1", g -> (LatentTerm("t", AR1(30)),)))
    fixed_names = name == "gaussian_regression" ? ["(Intercept)", "x"] : ["(Intercept)"]
    # With only Gaussian data R-INLA recomputes the constant terms with a
    # 3-point stencil (step 1e-4), leaving rounding noise of about
    # 2e-8·η²·|f| per observation (docs/src/guide/numerics.md). Agreement is
    # therefore absolute, at the 1e-7 level (relative ~1e-9).
    err = reconstruction_error(name, Likelihood(Normal), terms_of, fixed_names;
                               aux_of = g -> (scale = ones(length(g.inputs.data.y)),), absolute = true)
    @test err < 1e-6
end
