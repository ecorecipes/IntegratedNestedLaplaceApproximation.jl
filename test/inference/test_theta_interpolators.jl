using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: theta_marginal, NumInt, inla_marginal_grid, tabulated_summary,
    exact_summary, cubature, with_numerics, MITBackend, gsl_sort_smallest_index, INTEGRATED_INTERPOLATORS,
    EXACT_HOOK_CALLS
# Uses summary_vector and golden_summary (test_theta_posterior.jl).

# control.inla's interpolators of the hyperparameters' marginals
# (test/reference/R/hyper_interpolators.R): Poisson models with one and two
# hyperparameters (the grid design; the integrals over the others in no and
# one dimension) and a Gaussian model with three (the CCD design; integrals in
# two dimensions), each interpolator with R-INLA's numint defaults and two
# with others. The interpolators do not change the fit, so each model is fitted
# once and its marginals computed again. With INLACompatGPL the marginals are
# R-INLA's bit for bit (its cubature, GSL's index of the smallest values and
# LU decomposition); without it, within the tolerances below, measured as
# their largest gaps (in the comments, relative to the peak density): the
# design's configurations differ there (LAPACK's eigenvectors), which moves
# the steps of the nearest configuration most.
const INTERPOLATOR_STANDALONE = Dict(:gaussian => 0.005,           # 5.2e-4
                                     :ccdintegrate => 0.01,        # 3.0e-3 (numint's other settings), 9.9e-4
                                     :nearest => 0.4,              # 0.13
                                     :linear => 0.2,               # 0.065
                                     :quadratic => 0.2,            # 0.055
                                     :weighted_distance => 0.05)   # 0.015

function interpolator_data()
    g = load_golden("hyper_interpolators")
    d = g.inputs.data
    return g, DataFrame(x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E), y = gvec(d.y),
                        z = gvec(d.z))
end

function interpolator_fits()
    g, df = interpolator_data()
    fit(formula; kwargs...) = inla(formula, df; numerics = INLACompat(), cmin = 0, kwargs...)
    fits = Dict("poisson1" => fit(@inlaformula(y ~ 1 + x + f(g, IID())); family = Poisson(), E = :E),
                "poisson" => fit(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15));
                                 family = Poisson(), E = :E),
                "gaussian" => fit(@inlaformula(z ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15));
                                  family = Normal()))
    return g, fits
end

@testset "R-INLA's interpolators of the hyperparameters' marginals ($model)" for model in
        ("poisson1", "poisson", "gaussian")
    g, fits = interpolator_fits()
    r, o = fits[model], g.output[Symbol(model)]
    test_bit_for_bit(r, o.auto; name = "interpolators_$model")
    n = g.inputs.numint
    numint = NumInt(maxfeval = Int(only(gvec(n.maxfeval))), relerr = only(gvec(n.relerr)),
                    abserr = only(gvec(n.abserr)))
    variants = [(name, Symbol(replace(name, "." => "_")), NumInt()) for name in String.(g.inputs.interpolators)]
    append!(variants, [("ccdintegrate_numint", :ccdintegrate, numint), ("linear_numint", :linear, numint)])
    for (name, interpolator, settings) in variants
        golden = o[Symbol(name)]
        m = length(r.theta.mode)
        # in three dimensions the slow interpolators for the middle hyperparameter only
        ks = m == 3 && interpolator in (:nearest, :linear, :quadratic) && settings == NumInt() ? [2] : 1:m
        for k in ks
            d = theta_marginal(k, r.theta.mode, r.theta.configurations, interpolator, INLACompat(); numint = settings)
            grid = inla_marginal_grid(d)
            tabulated = collect(values(golden.internal_marginals_hyperpar))[k]
            x, y = gvec(tabulated.x), gvec(tabulated.y)
            tol = INTERPOLATOR_STANDALONE[interpolator]
            if TEST_GPL
                @test grid.x == x && grid.density == y
                @test summary_vector(tabulated_summary(d)) == golden_summary(golden.internal_summary_hyperpar, k)
                @test summary_vector(tabulated_summary(d, r.theta.transforms[k])) ≈
                      golden_summary(golden.summary_hyperpar, k) rtol = 1e-12
            else
                @test parity_close(grid.x, x; tol, scale = maximum(x) - minimum(x), what = "$name marginal x") &&
                      parity_close(grid.density, y; tol, scale = maximum(y), what = "$name marginal density")
            end
        end
    end
end

@testset "control_inla's interpolator and numint options are R-INLA's" begin
    # through inla(): the interpolated marginals in the fit, and their summaries
    g, df = interpolator_data()
    o = g.output.poisson.linear_numint
    n = g.inputs.numint
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15)), df; family = Poisson(), E = :E,
             numerics = INLACompat(), cmin = 0,
             control_inla = (interpolator = "linear", numint_maxfeval = only(gvec(n.maxfeval)),
                             numint_relerr = only(gvec(n.relerr)), numint_abserr = only(gvec(n.abserr))))
    for (k, (name, golden)) in enumerate(pairs(o.internal_marginals_hyperpar))
        m = r.internal_marginals_hyperpar[String(name)]
        x, y = gvec(golden.x), gvec(golden.y)
        tol = INTERPOLATOR_STANDALONE[:linear]
        @test parity_close(m.x, x; tol, scale = maximum(x) - minimum(x), what = "linear marginal x") &&
              parity_close(m.density, y; tol, scale = maximum(y), what = "linear marginal density")
    end
    @test same_table(r.internal_summary_hyperpar, o.internal_summary_hyperpar; standalone = STANDALONE_FIT.hyper,
                     what = "internal_summary_hyperpar")
end

@testset "Interpolators of the hyperparameters' marginals, ExactNumerics" begin
    # The package's computation of R-INLA's interpolators (its cubature, without
    # R-INLA's arithmetic) at its own θ mode and design: the marginals' means
    # within 0.006 R-INLA's sds of R-INLA's, the sds within 0.6% (measured).
    g, df = interpolator_data()
    o = g.output.poisson
    hooks = EXACT_HOOK_CALLS[]
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15)), df; family = Poisson(), E = :E)
    for interpolator in INTEGRATED_INTERPOLATORS, k in 1:2
        s = with_numerics(ExactNumerics()) do
            exact_summary(theta_marginal(k, r.theta.mode, r.theta.configurations, interpolator, ExactNumerics()))
        end
        golden = o[Symbol(replace(String(interpolator), "_" => "."))].internal_summary_hyperpar
        sd = gvec(golden.data[:sd])[k]
        @test abs(s.mean - gvec(golden.data[:mean])[k]) < 0.06 * sd
        @test abs(s.sd / sd - 1) < 0.06
    end
    @test EXACT_HOOK_CALLS[] == hooks
end

@testset "The quadratic interpolator with the CCD design, ExactNumerics" begin
    # Three Weibull likelihoods (three hyperparameters, the CCD design), the
    # third with seven events. With the CCD design the quadratic
    # interpolator's marginals are nearly flat across the integration box (the
    # plane through the nearest configurations is clamped to their range of
    # log π̃, R-INLA's rule), and the summary of the second one never finished:
    # its distribution function missed the mass beyond the tabulated range.
    rng = Random.Xoshiro(5)
    df = reduce(vcat, map(1:3) do k
        x = randn(rng, 40)
        t = (-log.(rand(rng, 40)) ./ exp.(-1 .+ 0.3 .* x)) .^ (1 / (1.2, 2.0, 1.5)[k])
        censored = (3.0, 3.0, 0.5)[k]
        DataFrame(y = SurvivalTime.(min.(t, censored), Int.(t .< censored)), cause = k, x = x)
    end)
    r = inla(@inlaformula(y ~ 1 + x), df; family = fill(Weibull(), 3), family_index = :cause,
             control_inla = (interpolator = "quadratic",))
    @test length(r.theta.configurations) == 15
    for name in r.internal_summary_hyperpar.name
        m = r.internal_marginals_hyperpar[name]
        @test cdf(m, mean(m) + 10std(m)) ≈ 1 && cdf(m, 1e4) ≈ 1 && isapprox(cdf(m, -1e4), 0; atol = 1e-12)
    end
    @test all(isfinite, Matrix(r.summary_hyperpar[:, 2:end]))
end

@testset "The package's adaptive cubature" begin
    gauss(x) = exp(-0.5 * ((x[1] - 0.3)^2 / 0.5 + (x[2] + 0.2)^2 / 2 + (x[3] - 0.1)^2))
    exact = (2π)^1.5 * sqrt(0.5 * 2 * 1)
    value, error, status = cubature(gauss, fill(-9.0, 3), fill(9.0, 3); reltol = 1e-8)
    @test status == 0 && isapprox(value, exact; rtol = 1e-7) && error <= 1e-8 * value
    value, error, status = cubature(x -> exp(-x[1]^2 / 2), [-10.0], [10.0]; reltol = 1e-10)
    @test status == 0 && isapprox(value, sqrt(2π); rtol = 1e-10)
    @test cubature(x -> 2.5, Float64[], Float64[]) == (2.5, 0.0, 0)
    # a budget too small for the tolerance
    value, error, status = cubature(x -> exp(-50 * sum(abs2, x)), [-1.0, -1.0], [1.0, 1.0]; maxeval = 200,
                                    reltol = 1e-12)
    @test status == -1 && isapprox(value, π / 50; rtol = 0.1)
    # GSL's index of the smallest values, without INLACompatGPL: equal values in order
    @test gsl_sort_smallest_index(MITBackend(), [3.0, 1.0, 2.0, 1.0], 3) == [2, 4, 3]
end
