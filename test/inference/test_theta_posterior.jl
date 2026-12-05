using IntegratedNestedLaplaceApproximation: theta_posterior, tabulated_summary, exact_summary, inla_marginal_grid,
    spline_density, GaussianINLADensity, ThetaConfiguration, log_marginal_likelihood, ThetaMode, LogTransform,
    theta_from_z, std_logpdf
# Uses golden_model (golden_models.jl), injected_mode (test_designs.jl) and posterior_distance (test_theta_mode.jl).

# R-INLA's summary columns in order: mean, sd, quantiles, mode.
summary_vector(s) = [s.mean, s.sd, s.quantiles..., s.mode]
golden_summary(df, k) = [gvec(df.data[Symbol(c)])[k] for c in df.columns]

@testset "Hyperparameter marginals at R-INLA's mode ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name)
    o = g.output
    mode = injected_mode(o)
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    lp(mode.θ)
    tp = theta_posterior(lp, mode)
    # With two or more hyperparameters the marginals (CCD split-Gaussian)
    # depend only on the mode, Σ and σ±: machine precision. With one, they
    # interpolate log π̃ at the design points (R-INLA's values agree to ~1e-7).
    # The mode of a user-scale marginal is a search on its density (R-INLA's,
    # with the fixes of hrue/r-inla#130 item 15, as mapped_mode's), which
    # finds it only to about the square root of the densities' agreement:
    # 3e-11 to 3e-9 of the summary's scale here, so its own tolerance.
    tolerance = length(mode) == 1 ? 1e-6 : 1e-12
    mode_tolerance = length(mode) == 1 ? 1e-4 : 1e-7
    for k in eachindex(tp.marginals)
        internal = summary_vector(tabulated_summary(tp.marginals[k]))
        user = summary_vector(tabulated_summary(tp.marginals[k], tp.transforms[k]))
        golden = golden_summary(o.summary_hyperpar, k)
        scale = max(1, maximum(abs, user))
        @test maximum(abs.(internal .- golden_summary(o.internal_summary_hyperpar, k))) < tolerance * max(1, maximum(abs, internal))
        @test maximum(abs.(user[1:(end - 1)] .- golden[1:(end - 1)])) < tolerance * scale
        @test abs(user[end] - golden[end]) < mode_tolerance * scale
        grid = inla_marginal_grid(tp.marginals[k])
        marginal = collect(values(o.internal_marginals_hyperpar))[k]
        @test grid.x ≈ gvec(marginal.x) rtol = tolerance
        @test grid.density ≈ gvec(marginal.y) rtol = tolerance
    end
    mlik = gvec(o.mlik)
    @test tp.log_marginal_likelihood.gaussian ≈ mlik[2] rtol = 1e-14
    @test tp.log_marginal_likelihood.integration ≈ mlik[1] atol = 1e-6
end

@testset "Hyperparameter summaries end to end, INLACompat ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name; numerics = INLACompat())
    o = g.output
    tp = theta_posterior(model; numerics = INLACompat(), cmin = 0)
    # R-INLA's summaries bit for bit (deterministic goldens), without the
    # companion to 1e-2 (relative norms).
    for k in eachindex(tp.marginals)
        user = summary_vector(tabulated_summary(tp.marginals[k], tp.transforms[k]))
        @test isapprox(user, golden_summary(o.summary_hyperpar, k); rtol = parity(0.0, 1e-2)) skip = standalone_skip(name)
    end
end

@testset "Exact summaries" begin
    # A spline density through exactly Gaussian points is N(0, 1); on the log
    # scale its user-scale summaries are those of a log-normal.
    μ, σ = 0.3, 0.4
    t = collect(-15.0:0.5:15.0)
    d = spline_density(t, -t .^ 2 ./ 2, μ, σ, ExactNumerics())
    s = exact_summary(d, LogTransform())
    @test s.mean ≈ exp(μ + σ^2 / 2) rtol = 1e-10
    @test s.sd ≈ sqrt((exp(σ^2) - 1) * exp(2μ + σ^2)) rtol = 1e-9
    @test s.quantiles ≈ exp.(μ .+ σ .* quantile.(Normal(), [0.025, 0.5, 0.975])) rtol = 1e-10
    @test s.mode ≈ exp(μ - σ^2) rtol = 1e-8
    @test s.kld < 1e-12
    @test exact_summary(GaussianINLADensity(0.0, 1.0, μ, σ), LogTransform()).mean ≈ exp(μ + σ^2 / 2) rtol = 1e-10
    # R-INLA's tabulation of the same density is close but not exact.
    @test tabulated_summary(d, LogTransform()).mean ≈ exp(μ + σ^2 / 2) rtol = 1e-3
end

# The log densities of a grid's far configurations underflow and are floored
# at log ε, as R-INLA floors them. The spline then rises at its last knot, and
# R-INLA's linear extrapolation of it makes the density rise again beyond.
# With this grid (a Cox model's RW1 precision under its default gamma prior)
# the exact mean of the precision was 1.4e13; R-INLA's, from its tabulation
# within the knots, is 9811. Exact numerics bound the extrapolation so that
# the density decreases outwards.
@testset "Exact summaries beyond a grid's floored configurations" begin
    z = [-2.9267, -2.0905, -1.4633, -0.8362, -0.4181, 0.0, 0.7235, 1.4470, 2.5323, 3.6176, 5.0646]
    ℓ = [-11.56009, -4.87509, -2.09528, -0.58291, -0.12015, 0.0, -0.13094, -0.70466, -9.58591, log(eps()), log(eps())]
    d = spline_density(z, ℓ, 7.86, 1.8, ExactNumerics())
    @test issorted(std_logpdf(d, z[end] .+ (0:0.25:20)); rev = true)
    @test exact_summary(d, LogTransform()).mean ≈ tabulated_summary(d, LogTransform()).mean rtol = 0.02
end

@testset "Exact marginal likelihood is exact for split-Gaussian posteriors" begin
    g, model = golden_model("latent_ar1")
    r = laplace(model, initial_theta(model))
    mode = ThetaMode([0.0, 0.0, 0.0], -10.0, [0.5, 1.0, 2.0], Matrix(1.0I, 3, 3), [1.3, 0.8, 1.0], [0.7, 1.25, 1.0])
    θs, zs, logw = IntegratedNestedLaplaceApproximation.design_points(GridDesign(), mode)
    split(z) = sum(-0.5 * (z[i] / (z[i] > 0 ? mode.σplus[i] : mode.σminus[i]))^2 for i in 1:3)
    configurations = [ThetaConfiguration(θ, z, mode.log_posterior + split(z), w, false, r) for (θ, z, w) in zip(θs, zs, logw)]
    mlik = log_marginal_likelihood(mode, configurations, ExactNumerics())
    exact = mode.log_posterior + sum(log, mode.scales) + 3 / 2 * log(2π) +
            sum(log((mode.σplus[i] + mode.σminus[i]) / 2) for i in 1:3)
    @test mlik.integration ≈ exact rtol = 1e-13
end

# A design point on an axis stands for both of its sides. Its zᵢ is the
# design's exact zero, not the rounding residual of z(θ(z)) whose sign chose
# σᵢ⁺ or σᵢ⁻; so the estimate does not depend on the orientation of the
# eigenvectors (flipping one, with its σ± swapped, maps the design onto itself).
@testset "Exact marginal likelihood is invariant to the orientation of the design" begin
    g, model = golden_model("poisson_iid_rw1")
    mode = theta_posterior(model; cmin = 0).mode
    flipped = ThetaMode(mode.θ, mode.log_posterior, mode.scales, mode.directions * Diagonal([-1.0, 1.0]),
                        [mode.σminus[1], mode.σplus[2]], [mode.σplus[1], mode.σminus[2]])
    lp = IntegratedNestedLaplaceApproximation.LogPosterior(model; cmin = 0)
    mlik(m) = log_marginal_likelihood(m, IntegratedNestedLaplaceApproximation.explore_design(lp, m, GridDesign()),
                                      ExactNumerics()).integration
    @test mlik(mode) ≈ mlik(flipped) rtol = 1e-12
end

# On a real (unimodal) posterior the exact estimate agrees with brute-force
# integration of π̃(θ | y); R-INLA's "integration" value carries its design
# offset instead (+0.391 for one hyperparameter on the grid).
@testset "Exact marginal likelihood against brute-force integration" begin
    g, model = golden_model("gaussian_regression")
    tp = theta_posterior(model; cmin = 0)
    lp = IntegratedNestedLaplaceApproximation.LogPosterior(model; cmin = 0)
    h = 0.02
    values = [IntegratedNestedLaplaceApproximation.log_posterior(lp, theta_from_z(tp.mode, [z])) for z in -8:h:8]
    brute = IntegratedNestedLaplaceApproximation.logsumexp(values) + log(h) + only(log.(tp.mode.scales))
    @test tp.log_marginal_likelihood.integration ≈ brute atol = 2e-4
    @test brute - gvec(g.output.mlik)[1] ≈ -0.391 atol = 0.02
end

@testset "ExactNumerics restarts the mode search when a design point beats the mode" begin
    g, model = golden_model("poisson_iid_rw1")
    best(tp) = maximum(c -> c.log_posterior, tp.configurations)
    short = theta_posterior(model; numerics = ExactNumerics(), maxiters = 1, restarts = 0)
    @test best(short) > short.mode.log_posterior + 0.1                   # the search stopped short
    restarted = theta_posterior(model; numerics = ExactNumerics(), maxiters = 1)
    @test restarted.mode.log_posterior > short.mode.log_posterior + 0.4
    @test best(restarted) <= restarted.mode.log_posterior + 1e-3
end
