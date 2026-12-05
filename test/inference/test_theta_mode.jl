using IntegratedNestedLaplaceApproximation: find_theta_mode, negative_hessian, skewness_scales, covariance,
                                            log_posterior, LogPosterior, ThetaMode, symmetric_eigen

# Tests of the Optimization.jl path; R-INLA's own optimiser (the INLACompat
# default) is tested in test_inla_optimizer.jl.

# R-INLA's log π̃(θ | y) differs from ours by up to ε = 2e-5 per θ (Laplace golden
# tests), which moves a central-difference Hessian (step h = √0.005) by up to
# 4ε/h². Our stencil also runs along the coordinate axes rather than R-INLA's
# optimiser directions, an O(h²) difference (2.6e-3 for latent_ar1) within it.
const HESSIAN_NOISE = 4 * 2e-5 / 0.005
# R-INLA's optimiser stops once log π̃ improves by less than its tolerance (0.005),
# so its θ* can be up to √(2 × 0.005) posterior standard deviations from the mode.
const RINLA_TOLERANCE = 0.005

posterior_distance(θ, θr, Σr) = sqrt(dot(θ .- θr, Σr \ (θ .- θr)))

# Our skewness scales, reordered and sign-aligned to R-INLA's eigen-directions
# (a safeguard: both now come from GSL's algorithm, in the same order).
function aligned_scales(σplus, σminus, directions, Vr)
    σp, σm = similar(σplus), similar(σminus)
    for j in axes(Vr, 2)
        c = [dot(Vr[:, j], directions[:, k]) for k in axes(directions, 2)]
        k = argmax(abs.(c))
        σp[j], σm[j] = c[k] > 0 ? (σplus[k], σminus[k]) : (σminus[k], σplus[k])
    end
    return σp, σm
end

const THETA_MODELS = ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")

@testset "Hessian and skewness at R-INLA's θ* ($name)" for name in THETA_MODELS
    g, model = golden_model(name)
    o = g.output
    θr = gvec(o.mode.theta)
    lp = LogPosterior(model; cmin = 0)
    H = negative_hessian(lp, θr)
    @test maximum(abs.(H .- inv(gmatrix(o.misc.cov_intern)))) < HESSIAN_NOISE
    mode = ThetaMode(θr, log_posterior(lp, θr), H)
    # R-INLA's eigendecomposition of its Hessian, order and signs included.
    # (Ours differs by the noise above, which may reorder nearly diagonal
    # Hessians such as latent_ar1's.)
    Hr = inv(gmatrix(o.misc.cov_intern))
    λ, V = symmetric_eigen((Hr .+ Hr') ./ 2, INLACompat())
    if TEST_GPL
        @test 1 ./ λ ≈ gvec(o.misc.cov_intern_eigenvalues) rtol = 1e-12
        @test V ≈ gmatrix(o.misc.cov_intern_eigenvectors) atol = 1e-12
    else            # LAPACK's (the MIT fallback): its own order and signs
        @test sort(1 ./ λ) ≈ sort(gvec(o.misc.cov_intern_eigenvalues)) rtol = 1e-12
    end
    σp, σm = aligned_scales(skewness_scales(lp, mode)..., mode.directions, gmatrix(o.misc.cov_intern_eigenvectors))
    @test maximum(abs.(σp .- gvec(o.misc.stdev_corr_positive))) < 2e-3
    @test maximum(abs.(σm .- gvec(o.misc.stdev_corr_negative))) < 2e-3
end

# Started at R-INLA's θ*, the optimiser stays in R-INLA's basin and improves
# log π̃ by no more than R-INLA's tolerance.
@testset "θ mode from R-INLA's θ* ($name)" for name in THETA_MODELS
    g, model = golden_model(name)
    θr, Σr = gvec(g.output.mode.theta), gmatrix(g.output.misc.cov_intern)
    mode, _ = find_theta_mode(model; θ0 = θr, cmin = 0)
    gain = mode.log_posterior - laplace(model, θr; cmin = 0).log_posterior
    @test -1e-9 <= gain <= RINLA_TOLERANCE
    @test posterior_distance(mode.θ, θr, Σr) < sqrt(2RINLA_TOLERANCE)
end

# End to end from the default initial values. Only for unimodal posteriors: in
# latent_rw_scaled and latent_ar1 the default priors create modes in which
# effects are switched off, and which one a local optimiser reaches depends on
# its path (for latent_ar1, R-INLA's mode is 5.9 below the global one, and
# R-INLA's own optimiser reaches R-INLA's modes, test_inla_optimizer.jl).
@testset "θ mode end to end ($name)" for name in ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular")
    g, model = golden_model(name)
    o = g.output
    θr, Σr = gvec(o.mode.theta), gmatrix(o.misc.cov_intern)
    mode, _ = find_theta_mode(model; cmin = 0)
    @test posterior_distance(mode.θ, θr, Σr) < sqrt(2RINLA_TOLERANCE)
    @test maximum(abs.(mode.θ .- θr)) < 1e-3
    # Σ and σ± are evaluated at slightly different θ* (class T3).
    @test maximum(abs.(covariance(mode) .- Σr)) / maximum(abs, Σr) < 1e-2
    σp, σm = aligned_scales(mode.σplus, mode.σminus, mode.directions, gmatrix(o.misc.cov_intern_eigenvectors))
    @test maximum(abs.(σp .- gvec(o.misc.stdev_corr_positive))) < 0.02
    @test maximum(abs.(σm .- gvec(o.misc.stdev_corr_negative))) < 0.02
end

@testset "Implicit θ-gradient ($name)" for name in THETA_MODELS
    g, model = golden_model(name)
    lp = LogPosterior(model; cmin = 0)
    ℓ(t) = laplace(model, t; cmin = 0).log_posterior
    for θ in (gvec(g.output.mode.theta), initial_theta(model))
        G = IntegratedNestedLaplaceApproximation.gradient(ImplicitGradient(), lp, θ)
        # Fourth-order differences with a large step: ℓ carries ~1e-10 of
        # rounding noise in latent_rw_scaled (precision e^9.9 against a 1e-4 ridge).
        h = 1e-3
        Gfd = map(eachindex(θ)) do k
            e = zeros(length(θ))
            e[k] = h
            (-ℓ(θ .+ 2e) + 8ℓ(θ .+ e) - 8ℓ(θ .- e) + ℓ(θ .- 2e)) / 12h
        end
        @test maximum(abs.(G .- Gfd)) < 1e-6 * max(1, norm(Gfd))
    end
end

# Where the Laplace approximation fails, or its value is not finite (here the
# iid effect's precision e^θ overflows from θ = 709.8 and vanishes at very
# negative θ), nothing is silent. The skewness correction keeps the Hessian's
# symmetric scales with a warning under ExactNumerics (its scales were NaN),
# and stops, as R-INLA's program does, under INLACompat; the finite-difference
# Hessian at the mode names the point; the finite-difference gradient, which
# the optimiser takes as it explores, takes the one-sided difference where
# one neighbour fails, with a warning (it was NaN), and is NaN where both
# fail, so that the optimiser backs off; and the design's failed points are
# left out with a warning (their weights were NaN).
@testset "Failed Laplace approximations are not silent" begin
    INLA = IntegratedNestedLaplaceApproximation
    n = 8
    y = [1.0, 4.0, 0.0, 6.0, 2.0, 3.0, 5.0, 1.0]
    model = INLA.LatentGaussianModel([INLA.LatentTerm("u", IID(n))], INLA.FixedEffects(["(Intercept)"]),
                                     hcat(ones(n), Matrix(1.0I, n, n)), [INLA.ObservationBlock(Likelihood(Poisson), 1:n, y)])
    lp = LogPosterior(model)
    mode = ThetaMode([0.0], log_posterior(lp, [0.0]), [600.0], fill(1.0, 1, 1), [1.0], [1.0])   # points at θ = ±849
    @test (@test_logs (:warn, r"skewness correction") skewness_scales(lp, mode)) == ([1.0], [1.0])
    @test_throws r"skewness correction's point" skewness_scales(LogPosterior(model; numerics = INLACompat(fallbacks = true)),
                                                                mode)
    @test_throws r"finite-difference Hessian .* at θ = \[709.5\]" negative_hessian(lp, [709.5]; step = 1.0)
    one_sided = @test_logs (:warn, r"one-sided difference") INLA.gradient(INLA.FiniteDifferenceGradient(step = 1.0),
                                                                          lp, [709.5])
    @test one_sided ≈ [log_posterior(lp, [709.5]) - log_posterior(lp, [708.5])] rtol = 1e-10
    @test all(isnan, INLA.gradient(INLA.FiniteDifferenceGradient(), lp, [800.0]))
    design = UserDesign(reshape([0.0, 1.0, 800.0], 3, 1), ones(3))
    kept = @test_logs (:warn, r"1 of the 3 points of the integration design") INLA.explore_design(LogPosterior(model), mode,
                                                                                                   design)
    @test [c.θ for c in kept] == [[0.0], [1.0]]
end
