using IntegratedNestedLaplaceApproximation: precision, log_normalizing_constant, logdensity,
    hyperparameters, LatentTerm, FixedEffects, ConditionedGaussian, LinearConstraints
using Distributions: Normal, Poisson, logpdf

# Latent index range of block `tag` (configs$contents counts the predictor first).
function latent_range(cf, tag)
    k = findfirst(==(tag), String.(cf.contents.tag))
    start = Int(cf.contents.start[k]) - gint(cf.mnpred)
    return start:(start + Int(cf.contents.length[k]) - 1)
end

relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs, b)

@testset "Qprior blocks (poisson_iid_rw1)" begin
    g = load_golden("poisson_iid_rw1")
    cf = g.output.configs
    iid = LatentTerm("g", IID(4))
    rw1 = LatentTerm("t", RW1(1:20))
    fixed = FixedEffects(["(Intercept)", "x"])
    worst = 0.0
    for k in cf.config
        θg, θt = gvec(k.theta)
        Qp = gsparse(k.Qprior)
        worst = max(worst, relerr(Matrix(precision(iid, [θg])), Matrix(Qp[latent_range(cf, "g"), latent_range(cf, "g")])))
        worst = max(worst, relerr(Matrix(precision(rw1, [θt])), Matrix(Qp[latent_range(cf, "t"), latent_range(cf, "t")])))
        fx = vcat(latent_range(cf, "(Intercept)"), latent_range(cf, "x"))
        @test Matrix(Qp[fx, fx]) == Matrix(precision(fixed))
    end
    @test worst < 4eps()
end

@testset "Qprior of irregular rw2 (latent_rw2_irregular)" begin
    g = load_golden("latent_rw2_irregular")
    cf = g.output.configs
    term = LatentTerm("s", RW2(sort(unique(gvec(g.inputs.data.s)))))
    worst = maximum(cf.config) do k
        θ = gvec(k.theta)[2]
        r = latent_range(cf, "s")
        relerr(Matrix(precision(term, [θ])), Matrix(gsparse(k.Qprior)[r, r]))
    end
    @test worst < 1e-14
end

@testset "Qprior of ar1 (latent_ar1)" begin
    g = load_golden("latent_ar1")
    cf = g.output.configs
    term = LatentTerm("t", AR1(30))
    worst = maximum(cf.config) do k
        θ = gvec(k.theta)[2:3]
        r = latent_range(cf, "t")
        relerr(Matrix(precision(term, θ)), Matrix(gsparse(k.Qprior)[r, r]))
    end
    @test worst < 1e-14
end

# R-INLA's scale.model constants carry rounding noise from factorising γR + √ε I
# (condition number ~1e12 for rw2): even a BigFloat evaluation of the same
# recipe differs from R-INLA by 8e-9 (rw1) and 1.6e-6 (irregular rw2). Both
# numerics are therefore compared at class T2.
@testset "scale.model constants (latent_rw_scaled, $(nameof(typeof(numerics))))" for (numerics, tol) in
        ((ExactNumerics(), 1e-5), (INLACompat(), 1e-5))
    g = load_golden("latent_rw_scaled")
    cf = g.output.configs
    t = LatentTerm("t", RW1(1:12; scale_model = true, numerics = numerics))
    s = LatentTerm("s", RW2(sort(unique(gvec(g.inputs.data.s))); scale_model = true, numerics = numerics))
    worst_t = worst_s = 0.0
    for k in cf.config
        θ = gvec(k.theta)
        Qp = gsparse(k.Qprior)
        rt, rs = latent_range(cf, "t"), latent_range(cf, "s")
        worst_t = max(worst_t, relerr(Matrix(precision(t, [θ[2]])), Matrix(Qp[rt, rt])))
        worst_s = max(worst_s, relerr(Matrix(precision(s, [θ[3]])), Matrix(Qp[rs, rs])))
    end
    @test worst_t < tol
    @test worst_s < tol
end

# Cyclic random walks (GMRFLib_rw_scale): the constant is the variance of the
# constrained circulant model, (1/n) Σₖ 1/λₖ. R-INLA computes it for γR + √ε I
# by GMRFLib's Q⁻¹, which INLACompat reproduces bit for bit; ExactNumerics
# takes the constrained variances of R and agrees to R-INLA's rounding noise.
@testset "scale.model constants of cyclic random walks ($(nameof(typeof(numerics))))" for numerics in
        (ExactNumerics(), INLACompat())
    g = load_golden("latent_rw_cyclic_scaled")
    cf = g.output.configs
    n = length(g.inputs.data.t)
    t = LatentTerm("t", RW1(1:n; cyclic = true, scale_model = true, numerics = numerics))
    u = LatentTerm("u", RW2(1:n; cyclic = true, scale_model = true, numerics = numerics))
    worst_t = worst_u = 0.0
    for k in cf.config
        θ = gvec(k.theta)
        Qp = gsparse(k.Qprior)
        rt, ru = latent_range(cf, "t"), latent_range(cf, "u")
        worst_t = max(worst_t, relerr(Matrix(precision(t, [θ[2]], numerics)), Matrix(Qp[rt, rt])))
        worst_u = max(worst_u, relerr(Matrix(precision(u, [θ[3]], numerics)), Matrix(Qp[ru, ru])))
    end
    tol_t, tol_u = numerics isa INLACompat ? (0.0, 0.0) : (2e-8, 5e-7)
    @test worst_t <= tol_t
    @test worst_u <= tol_u
    if numerics isa ExactNumerics
        for m in (t.model, u.model)
            λ(k) = (2 - 2cos(2π * k / n))^m.order
            @test m.scale_constant ≈ sum(1 / λ(k) for k in 1:(n - 1)) / n rtol = 1e-12
        end
    end
end

@testset "log-posterior reconstruction from model components (poisson_iid_rw1)" begin
    golden = load_golden("poisson_iid_rw1")
    cf = golden.output.configs
    data = golden.inputs.data
    y, E = gvec(data.y), gvec(data.E)
    A = gsparse(cf.A; symmetric = false)
    constraints = LinearConstraints(gmatrix(cf.constr.A), gvec(cf.constr.e))
    terms = (LatentTerm("g", IID(4)), LatentTerm("t", RW1(1:20)))
    fixed = FixedEffects(["(Intercept)", "x"])
    maxlp = gscalar(cf.max_log_posterior)
    worst = 0.0
    for k in cf.config
        θ = gvec(k.theta)
        Eθ = sum(logdensity(only(hyperparameters(t)).prior, θ[i]) +
                 log_normalizing_constant(t, [θ[i]]) for (i, t) in enumerate(terms)) +
             log_normalizing_constant(fixed)
        Q, Qprior, x̂ = gsparse(k.Q), gsparse(k.Qprior), gvec(k.mean)
        η = A * x̂
        J = sum(logpdf(Poisson(E[i] * exp(η[i])), Int(y[i])) for i in eachindex(y)) - dot(x̂, Qprior * x̂) / 2
        G = logpdf(ConditionedGaussian(Q, Q * x̂, constraints; δ = 1.490116e-8), x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        worst = max(worst, abs(Eθ + J - G - reference) / abs(reference))
    end
    @test worst < 1e-12
end
