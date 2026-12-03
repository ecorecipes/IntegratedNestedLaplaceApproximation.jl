using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock, laplace

include("golden_models.jl")

@testset "Laplace at R-INLA's configurations ($name, $(nameof(typeof(numerics))))" for name in
        ("poisson_iid_rw1", "gaussian_regression", "latent_rw2_irregular", "latent_ar1"),
        numerics in (ExactNumerics(), INLACompat())
    g, model = golden_model(name)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    worst_mode = worst_Q = worst_lp = 0.0
    for k in cf.config
        r = laplace(model, gvec(k.theta); numerics = numerics, cmin = 0)
        x̂ = gvec(k.mean)
        worst_mode = max(worst_mode, maximum(abs.(r.mode .- x̂)) / maximum(abs, x̂))
        Q = gsparse(k.Q)
        worst_Q = max(worst_Q, maximum(abs.(Matrix(r.gaussian.Q) .- Matrix(Q))) / maximum(abs, Q))
        worst_lp = max(worst_lp, abs(r.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
    end
    # Modes agree closely (Newton converges quadratically). R-INLA keeps the
    # precision of the previous Newton iterate (up to 2.5e-6 RMS away) with
    # finite-difference curvatures, so precisions agree to ~2e-7 and
    # log π̃(θ|y) to ~1e-5 absolute (class T2). Rebuilding from R-INLA's own
    # stored Q matches to 1e-13 (likelihood tests), so the gap is R-INLA's.
    @test worst_mode < 1e-7
    @test worst_Q < 1e-6
    @test worst_lp < 2e-5
end

# R-INLA's computations at one θ (the TAUCS engine in R-INLA's ordering, its
# initial values and the order of its log-density terms) reproduce every
# improvement of its optimiser's path bit for bit (deterministic R runs). Each
# evaluation starts Newton's method from the mode of the best point so far.
@testset "log π̃(θ | y) agrees with R-INLA bit for bit along its optimiser path" begin
    g, model = golden_model("taucs_poisson_iid_rw1")
    IntegratedNestedLaplaceApproximation.set_compat_reordering!(model, Int.(g.output.remap))
    trace = g.output.fit.misc.opt_trace
    θs, f = gmatrix(trace.theta), gvec(trace.f)
    x = IntegratedNestedLaplaceApproximation.initial_latent(model, initial_theta(model), INLACompat())
    exact = map(eachindex(f)) do k
        r = laplace(model, θs[k, :]; numerics = INLACompat(), cmin = 0, x0 = x, step_factor = k == 1 ? 0.1 : 1.0)
        x = r.mode
        -r.log_posterior === f[k]
    end
    @test all(exact)
end
