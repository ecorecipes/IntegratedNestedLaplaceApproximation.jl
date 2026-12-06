# Marginals as distributions: R-INLA's marginal utilities on tabulated
# marginals (test/reference/R/marginal_utilities.R), the marginals_* properties
# of results, and exact marginals. Uses golden_fit and golden_column from
# test_inla.jl.

using IntegratedNestedLaplaceApproximation: inla_marginal_grid, quadgk, GaussianINLADensity, RangeTransform,
    HurstTransform, to_user, to_internal, log_jacobian

# R computes these with the C library's exp and log, which the utilities call
# too: R's values are reproduced bit for bit. Without INLACompatGPL, R's
# splines and optimize() are FMM's SPLINE/SEVAL and netlib's fmin: the values
# agree to MARGINAL_UTILITIES_STANDALONE (relative, with that floor; 2e-9
# measured, for the modes and HPD intervals that optimize() finds).
const MARGINAL_UTILITIES_STANDALONE = 2e-8
@testset "R-INLA's marginal utilities, bit for bit" begin
    u(ours, theirs, what) = parity_match(ours, theirs; rtol = MARGINAL_UTILITIES_STANDALONE,
                                         atol = MARGINAL_UTILITIES_STANDALONE, what)
    for (case, o) in pairs(load_golden("marginal_utilities").output)
        m = TabulatedMarginal(gvec(o.x), gvec(o.y))
        @test u(m.smooth_x, gvec(o.smooth_x), "smarginal x") && u(m.smooth_density, gvec(o.smooth_y), "smarginal y")
        points = gvec(o.points)
        @test u(pdf.(m, points), gvec(o.density), "dmarginal")                       # inla.dmarginal
        @test u(logpdf.(m, points), gvec(o.log_density), "log dmarginal")
        @test u(cdf.(m, points), gvec(o.cdf), "pmarginal")                           # inla.pmarginal
        @test u(quantile.(m, gvec(o.probabilities)), gvec(o.quantile), "qmarginal")  # inla.qmarginal
        exp_transform = only(o.transform) == "exp(x)"
        f = exp_transform ? exp : (x -> 1 / sqrt(x))
        fR = exp_transform ? IntegratedNestedLaplaceApproximation.libm_exp : f           # R's exp
        @test u([expectation(identity, m), expectation(x -> x^2, m), expectation(fR, m)],
                [gscalar(o.e_x), gscalar(o.e_x2), gscalar(o.e_f)], "emarginal")          # inla.emarginal
        intervals = [hpd_interval(m, 0.5), hpd_interval(m, 0.95)]                                          # inla.hpdmarginal
        @test u(first.(intervals), gvec(o.hpd_low), "hpdmarginal") && u(last.(intervals), gvec(o.hpd_high), "hpdmarginal")
        @test u(mode(m), gscalar(o.mode), "mmarginal")                                   # inla.mmarginal
        s = summarise(m)                                                          # inla.zmarginal
        @test u([s.mean, s.sd], [gscalar(o.z_mean), gscalar(o.z_sd)], "zmarginal")
        @test u([s.quant0_025, s.quant0_25, s.quant0_5, s.quant0_75, s.quant0_975], gvec(o.z_quantiles), "zmarginal")
        @test mean(m) == s.mean && std(m) == s.sd
        # inla.tmarginal: f and its derivative are evaluated in Julia (R uses
        # its own exp and package Deriv), so to the last bit.
        t = transform_marginal(f, m)
        @test t.x ≈ gvec(o.transformed_x) rtol = 1e-15
        @test t.density ≈ gvec(o.transformed_y) rtol = 1e-15
    end
    m = TabulatedMarginal([0.0, 1.0, 2.0, 3.0], [0.1, 0.4, 0.4, 0.1])
    @test pdf(m, -1.0) == 0 && logpdf(m, 4.0) == -Inf && cdf(m, -1.0) == cdf(m, 0.0)
    @test minimum(m) == 0 && maximum(m) == 3 && insupport(m, 1.5)
    @test all(0 .<= rand(Random.Xoshiro(1), m, 100) .<= 3)
    @test_throws ArgumentError TabulatedMarginal([0.0, 1.0], [1.0, 0.0])
end

@testset "Marginals of results, INLACompat: R-INLA's tables" begin
    g, r = golden_fit("poisson_iid_rw1")
    o = g.output
    m = r.marginals_fixed["x"]
    @test m isa TabulatedMarginal && sort(collect(keys(r.marginals_fixed))) == ["(Intercept)", "x"]
    # R-INLA's tables bit for bit (a deterministic golden); without the
    # companion within STANDALONE_STAGE.marginal of their range and peak.
    st = STANDALONE_STAGE
    function table(m, golden)
        x, y = gvec(golden.x), gvec(golden.y)
        parity_close(m.x, x; tol = st.marginal, scale = maximum(x) - minimum(x), what = "marginal x") &&
            parity_close(m.density, y; tol = st.marginal, scale = maximum(y), what = "marginal density")
    end
    @test table(m, o.marginals_fixed[:x])
    @test length(r.marginals_random["t"]) == size(r.summary_random["t"], 1)
    @test table(r.marginals_random["t"][5], o.marginals_random[:t][Symbol("index.5")])
    @test table(r.marginals_hyperpar["Precision for t"], o.marginals_hyperpar[Symbol("Precision for t")])
    @test r.internal_marginals_hyperpar["Log precision for t"] isa TabulatedMarginal
    @test length(r.marginals_linear_predictor) == length(r.marginals_fitted_values) == size(r.summary_fitted_values, 1)
    @test all(>(0), r.marginals_fitted_values[1].x)              # through exp, the inverse link
    @test_throws BoundsError r.marginals_linear_predictor[0]
    @test :marginals_fixed in propertynames(r)
end

@testset "Marginals of results, ExactNumerics: exact distributions" begin
    g = load_golden("poisson_iid_rw1")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E)
    # Each marginal agrees with its summary row, which is computed the same way.
    for (k, name) in enumerate(r.summary_fixed.name)
        m = r.marginals_fixed[name]
        @test m isa PosteriorMarginal
        row = r.summary_fixed[k, :]
        @test mean(m) == row.mean && std(m) == row.sd && mode(m) == row.mode
        @test [quantile(m, p) for p in (0.025, 0.5, 0.975)] == [row["0.025quant"], row["0.5quant"], row["0.975quant"]]
        @test cdf(m, quantile(m, 0.3)) ≈ 0.3 rtol = 1e-10
        @test first(quadgk(x -> pdf(m, x), -Inf, Inf)) ≈ 1 rtol = 1e-8
        @test expectation(identity, m) ≈ mean(m) rtol = 1e-12
        lo, hi = hpd_interval(m, 0.95)
        @test cdf(m, hi) - cdf(m, lo) ≈ 0.95 rtol = 1e-8
        @test pdf(m, lo) ≈ pdf(m, hi) rtol = 1e-4           # equal densities at the ends
    end
    # Hyperparameters on the user scale: a spline density in θ through exp.
    h = r.marginals_hyperpar["Precision for t"]
    row = r.summary_hyperpar[2, :]
    @test mean(h) == row.mean && quantile(h, 0.5) == row["0.5quant"]
    θ = 2.0
    internal = r.internal_marginals_hyperpar["Log precision for t"]
    @test pdf(h, exp(θ)) ≈ pdf(internal, θ) / exp(θ) rtol = 1e-12
    @test minimum(h) == 0 && cdf(h, -1.0) == 0
    # Fitted values through the inverse link.
    fv = r.marginals_fitted_values[3]
    @test quantile(fv, 0.5) == r.summary_fitted_values[3, "0.5quant"]
    @test mean(fv) == r.summary_fitted_values[3, :mean]
    # transform_marginal is exact: exp of a mixture has the lognormal mixture mean.
    m = r.marginals_fixed["x"]
    t = transform_marginal(exp, m)
    k = m.kernel
    @test mean(t) ≈ sum(w * exp(μ + σ^2 / 2) for (μ, σ, w) in zip(k.means, k.sds, k.weights)) rtol = 1e-10
    @test quantile(t, 0.2) ≈ exp(quantile(m, 0.2)) rtol = 1e-14
    @test cdf(t, exp(0.4)) ≈ cdf(m, 0.4) rtol = 1e-10
    d = transform_marginal(x -> -x, m)                       # decreasing
    @test quantile(d, 0.9) ≈ -quantile(m, 0.1) rtol = 1e-12
    table = marginal_table(m)
    @test length(table.x) == 43 && issorted(table.x)
    @test rand(Random.Xoshiro(2), m) isa Float64
end

@testset "Marginals of results, ExactNumerics: transformed and bounded" begin
    # The salmonella counts of the BUGS "Salm" example (Breslow 1984), with
    # R-INLA's default gamma prior on the plates' precision: its marginal has
    # a long upper tail, where its spline's distribution function stops short
    # of 1 - 1e-15, from which σ's densities were bracketed (and threw).
    dose = repeat([0, 10, 33, 100, 333, 1000]; inner = 3)
    salm = DataFrame(y = [15, 21, 29, 16, 18, 21, 16, 26, 33, 27, 41, 60, 33, 38, 41, 20, 27, 42],
                     ldose = log.(dose .+ 10), dose1000 = dose ./ 1000, rand = 1:18)
    fit = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID())), salm; family = Poisson(),
               control_fixed = (prec_intercept = 1e-6, prec = 1e-6))
    τ = fit.marginals_hyperpar["Precision for rand"]
    internal = fit.internal_marginals_hyperpar["Log precision for rand"]
    σ = transform_marginal(t -> 1 / sqrt(t), τ)
    for s in (0.05, 0.2, 0.5)
        @test pdf(σ, s) ≈ pdf(internal, -2 * log(s)) * 2 / s rtol = 1e-8
    end
    @test pdf(σ, 0.0) == 0 && pdf(τ, 0.0) == 0                 # the ends of the support
    table = smoothed_density(σ)
    @test length(table.x) == 400 && issorted(table.x) && table.density == pdf.(σ, table.x)
    @test (first(table.x), last(table.x)) == (quantile(σ, 1e-5), quantile(σ, 1 - 1e-5))
    # Hyperparameters on bounded scales (a tail parameter, the Hurst
    # parameter): the ends of their support are to_user's limits at ±∞, which
    # were NaN and left every point outside it.
    for (t, ends, x) in ((RangeTransform(0, 0.5), (0.0, 0.5), 0.2), (HurstTransform(), (0.5, 1.0), 0.8))
        @test (to_user(t, -Inf), to_user(t, Inf)) == ends
        m = PosteriorMarginal(GaussianINLADensity(0.0, 1.0, 0.3, 0.4), t)
        @test (minimum(m), maximum(m)) == ends
        θ = to_internal(t, x)
        @test pdf(m, x) ≈ pdf(Normal(0.3, 0.4), θ) / exp(log_jacobian(t, θ)) rtol = 1e-12
        @test first(quadgk(y -> pdf(m, y), ends...)) ≈ 1 rtol = 1e-8
    end
end

# `cdf` adds P(X ≤ c) columns after the mode, on each table's scale (not to the
# hyperparameters), inverting the quantile columns' function: the probability
# at a reported quantile is its level.
@testset "cdf columns of the summaries ($(nameof(typeof(numerics))))" for numerics in (INLACompat(), ExactNumerics())
    g = load_golden("poisson_iid_rw1")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    fit(c) = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, numerics, cmin = 0,
                  cdf = c)
    r = fit((0, 0.5))
    @test names(r.summary_fixed)[(end - 3):end] == ["mode", "0cdf", "0.5cdf", "kld"]
    @test !any(endswith("cdf"), names(r.summary_hyperpar))
    @test all(iszero, r.summary_fitted_values[!, "0cdf"])                 # a mean through exp
    @test all(r.summary_linear_predictor[!, "0cdf"] .<= r.summary_linear_predictor[!, "0.5cdf"])
    if numerics isa ExactNumerics
        for (k, name) in enumerate(r.summary_fixed.name)
            @test r.summary_fixed[k, "0.5cdf"] == cdf(r.marginals_fixed[name], 0.5)
        end
    end
    qx, qμ, qt = r.summary_fixed[2, "0.975quant"], r.summary_fitted_values[3, "0.025quant"], r.summary_random["t"][5, "0.5quant"]
    r2 = fit((qx, qμ, qt))
    after_mode(table, i, k) = table[i, findfirst(==("mode"), names(table)) + k]
    @test after_mode(r2.summary_fixed, 2, 1) ≈ 0.975 rtol = 1e-10
    @test after_mode(r2.summary_fitted_values, 3, 2) ≈ 0.025 rtol = 1e-10
    @test after_mode(r2.summary_random["t"], 5, 3) ≈ 0.5 rtol = 1e-10
end
