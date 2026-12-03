using IntegratedNestedLaplaceApproximation: theta_posterior, latent_posterior, tabulated_summary, ThetaMode
# Uses structured_model (latent/structured_golden_models.jl) and injected_mode,
# summary_row, golden_rows and SUMMARY_COLUMNS (inference tests).

# With R-INLA's θ*, Hessian and skewness scales injected, the latent and
# predictor marginals of the structured models agree with R-INLA's to the
# precision of its per-θ log π̃ (~1e-7). θ* is re-based on our log π̃, which
# differs from R-INLA's by the constant corrections of its bugs (bym2, ar).
@testset "Structured-model marginals at R-INLA's mode ($name)" for name in
        ("latent_bym2", "latent_besag_scaled", "latent_ar2", "latent_group_ar1", "latent_group_exchangeable",
         "latent_replicate", "latent_copy", "latent_z")
    g, model = structured_model(name; numerics = INLACompat())
    o = g.output
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    r = injected_mode(o)
    mode = ThetaMode(r.θ, lp(r.θ).log_posterior, r.scales, r.directions, r.σplus, r.σminus)
    latent = latent_posterior(model, theta_posterior(lp, mode))
    rows(marginals) = reduce(vcat, permutedims.([summary_row(tabulated_summary(d)) for d in marginals]))
    close(a, b) = all(abs.(a .- b) .<= 1e-6 .* (abs.(b) .+ b[:, 2]))        # relative to |value| + sd
    @test close(rows(latent.latent[model.ranges[end]]), golden_rows(o.summary_fixed, SUMMARY_COLUMNS))
    for (k, term) in enumerate(model.terms)
        @test close(rows(latent.latent[model.ranges[k]]), golden_rows(o.summary_random[Symbol(term.name)], SUMMARY_COLUMNS))
    end
    @test close(rows(latent.predictor), golden_rows(o.summary_linear_predictor, SUMMARY_COLUMNS))
end

# Exact numerics: the implicit θ-gradient (automatic derivatives through the
# models' precisions, normalising constants and priors) agrees with finite
# differences, and the default optimiser finds R-INLA's θ* (the exact φ prior
# of bym2 differs from R-INLA's table by up to 1e-3).
@testset "Exact numerics: θ-gradient and θ* ($name)" for name in STRUCTURED_GOLDENS
    g, model = structured_model(name)
    o = g.output
    θr, Σr = gvec(o.mode.theta), gmatrix(o.misc.cov_intern)
    # With κ = 1e8 (z, copy), log π̃ carries rounding noise beyond finite differences.
    if !(name in ("latent_z", "latent_copy"))
        r = laplace(model, θr)
        h = 1e-4
        step(k) = h .* (eachindex(θr) .== k)
        fd = [(laplace(model, θr .+ step(k)).log_posterior - laplace(model, θr .- step(k)).log_posterior) / 2h
              for k in eachindex(θr)]
        @test maximum(abs.(IntegratedNestedLaplaceApproximation.laplace_gradient(model, θr, r) .- fd)) < 1e-6
    end
    d = find_theta_mode(model)[1].θ .- θr
    @test sqrt(d' * (Σr \ d)) < 0.02
end
