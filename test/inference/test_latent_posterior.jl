using IntegratedNestedLaplaceApproximation: theta_posterior, latent_posterior, tabulated_summary, exact_summary,
    vb_mean_correction, vb_nodes, compat_vb_mean, GaussianMixtureMarginal, InverseLink, StatsModels, compile, laplace,
    constrained_combinations
using DataFrames: DataFrame
# Uses golden_model (golden_models.jl) and injected_mode (test_designs.jl).

summary_row(s) = [s.mean, s.sd, s.quantiles..., s.mode]
golden_rows(df, columns) = reduce(hcat, [gvec(df.data[Symbol(c)]) for c in columns])
const SUMMARY_COLUMNS = ["mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode"]

@testset "Latent and predictor marginals at R-INLA's mode ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name)
    o = g.output
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(o)
    lp(mode.θ)
    latent = latent_posterior(model, theta_posterior(lp, mode))
    rows(marginals, maps = nothing) = reduce(vcat, permutedims.([summary_row(tabulated_summary(d, maps === nothing ? nothing : maps[i]))
                                                                 for (i, d) in enumerate(marginals)]))
    # The mixtures depend on log π̃ at the design points through the weights,
    # and on the latent modes there, where R-INLA's inner Newton iterations
    # start from the modes its run left behind (optimiser, Hessian, skewness
    # scales): from its θ mode alone, ours agree with R-INLA's to ~1e-7. End
    # to end (test_inla.jl) the fits are R-INLA's bit for bit.
    close(a, b) = all(isapprox.(a, b; rtol = 1e-6, atol = 1e-8))
    @test close(rows(latent.latent[model.ranges[end]]), golden_rows(o.summary_fixed, SUMMARY_COLUMNS))
    for (k, term) in enumerate(model.terms)
        @test close(rows(latent.latent[model.ranges[k]]), golden_rows(o.summary_random[Symbol(term.name)], SUMMARY_COLUMNS))
    end
    @test close(rows(latent.predictor), golden_rows(o.summary_linear_predictor, SUMMARY_COLUMNS))
    @test close(rows(latent.predictor, latent.fitted_maps), golden_rows(o.summary_fitted_values, SUMMARY_COLUMNS))
    kld = [tabulated_summary(d).kld for d in latent.latent[model.ranges[end]]]
    @test all(isapprox.(kld, gvec(o.summary_fixed.data[:kld]); rtol = 1e-5, atol = 1e-10))
end

# The VB mean correction, Newton steps to its fixed point, at R-INLA's
# configurations: R-INLA's improved means stop short of it (at a step of 0.01
# sd) by up to 1e-4 sd, where the corrections are up to 0.5 sd; a tighter
# tolerance moves it by less than 1e-9 sd.
@testset "VB mean correction: its fixed point, and R-INLA's improved means" begin
    g, model = golden_model("poisson_iid_rw1")
    nodes = vb_nodes(model)
    @test nodes == collect(1:26)
    worst = converged = 0.0
    for k in g.output.configs.config
        θ = gvec(k.theta)
        r = laplace(model, θ; numerics = INLACompat(), cmin = 0)
        x = vb_mean_correction(model, θ, r, nodes)
        sd = sqrt.(diag(IntegratedNestedLaplaceApproximation.covariance_on_pattern(r.gaussian)))
        worst = max(worst, maximum(abs.(x .- gvec(k.improved_mean)) ./ sd))
        converged = max(converged, maximum(abs.(vb_mean_correction(model, θ, r, nodes; tolerance = 1e-12) .- x) ./ sd))
    end
    @test worst < 2e-4
    @test converged < 1e-9
end

# A coefficient of a covariate in large units (a distance in km, as in the
# SPDE book's rainfall model) has a variance below FLT_EPSILON, R-INLA's
# regularisation of the correction's matrix. The correction reaches its fixed
# point within its 25 iterations whatever the units, and (with flat priors)
# does not depend on them in sd units; with steps regularised in the nodes'
# units it stopped 2.4e-4 sd short in km.
@testset "VB mean correction: a node of tiny variance" begin
    d = collect(range(0.0, 700.0; length = 200))
    y = floor.(exp.(1.0 .- 0.0015 .* d) .* (1.0 .+ 0.8 .* sin.(1:200)) .+ 0.5)
    corrections = map((1.0, 1000.0)) do unit
        model = compile(StatsModels.@formula(y ~ 1 + d), DataFrame(y = y, d = d ./ unit); family = Poisson(),
                        control_fixed = (prec = 0.0,)).model
        r = laplace(model, Float64[])
        nodes = vb_nodes(model)
        sd = sqrt.(diag(IntegratedNestedLaplaceApproximation.covariance_on_pattern(r.gaussian)))
        x = vb_mean_correction(model, Float64[], r, nodes)
        fixed_point = vb_mean_correction(model, Float64[], r, nodes; iter_max = 1000, tolerance = 1e-12)
        @test maximum(abs.(x .- fixed_point) ./ sd) < 1e-9
        unit == 1.0 && @test sd[end]^2 < eps(Float32)
        (x .- r.mode) ./ sd
    end
    @test maximum(abs.(corrections[1] .- corrections[2])) < 1e-12
    @test maximum(abs, corrections[1]) > 1e-3
end

# Where the VB correction of the mean stops short of its fixed point or gives
# up, it says so (before, silently), once per fit for each reason, and keeps
# its values: the last step, or the Laplace mode.
@testset "VB mean correction: it warns where it stops short or gives up" begin
    INLA = IntegratedNestedLaplaceApproximation
    n = 8
    y = [1.0, 4.0, 0.0, 6.0, 2.0, 3.0, 5.0, 1.0]
    model = INLA.LatentGaussianModel([INLA.LatentTerm("u", IID(n))], INLA.FixedEffects(["(Intercept)"]),
                                     hcat(ones(n), Matrix(1.0I, n, n)), [INLA.ObservationBlock(Likelihood(Poisson), 1:n, y)])
    r = laplace(model, [0.0])
    short() = vb_mean_correction(model, [0.0], r, [1]; iter_max = 1)
    @test (@test_logs (:warn, r"did not converge in 1 steps") short()) != r.mode
    @test (@test_logs (:warn, r"abandoned.*moved a node by 1.0e-6") vb_mean_correction(model, [0.0], r, [1];
                                                                                        emergency = 1e-6)) == r.mode
    warnings(f) = count(l -> l.level == Base.CoreLogging.Warn, first(Test.collect_test_logs(f)))
    @test warnings(() -> INLA.with_fit_numerics(() -> (short(); short()), ExactNumerics())) == 1
end

# Corrected nodes that the constraints fix: here all 15 nodes of a random walk
# that sums to zero, in a type IV space-time model (as in the space-time
# interactions vignette, on a 6 × 6 lattice) with 49 constraints. The nodes'
# covariance columns cancel along their sum, but only up to rounding (about
# 1e-7 relative), and steps along it drifted by about 1e-7 sd, above the
# tolerance, until iter_max, or until three of them happened to grow and the
# whole correction was abandoned. The correction now reaches its fixed point.
@testset "VB mean correction: nodes that the constraints fix" begin
    rng = Random.Xoshiro(12)
    side, T = 6, 15
    S = side^2
    cells = LinearIndices((side, side))
    edges = [(cells[i, j], cells[i + di, j + dj]) for i in 1:side, j in 1:side, (di, dj) in ((1, 0), (0, 1))
             if i + di <= side && j + dj <= side]
    W = sparse(first.(edges), last.(edges), 1.0, S, S)
    W = W + W'
    Rs = spdiagm(vec(sum(W; dims = 2))) - W
    D = diff(Matrix(1.0I, T, T); dims = 1)
    Rt = sparse(D' * D)
    area, year = repeat(1:S, T), repeat(1:T; inner = S)
    E = 20 .+ 200 .* rand(rng, S * T)
    risk = exp.(-0.03 .+ 0.1 .* randn(rng, S)[area] .+ 0.02 .* cumsum(randn(rng, T))[year] .+ 0.03 .* randn(rng, S * T))
    df = DataFrame(y = [rand(rng, Poisson(e * θ)) for (e, θ) in zip(E, risk)], E = E, area = area, year = year,
                   cell = 1:(S * T))
    A = [kron(ones(1, T), Matrix(1.0I, S, S))[2:end, :]; kron(Matrix(1.0I, T, T), ones(1, S))[2:end, :]]
    formula = @inlaformula(y ~ 1 + f(area, Besag(W); name = "area") + f(year, RW1(); name = "year") +
                               f(cell, Generic0(kron(Rt, Rs)); name = "cell", rankdef = S + T - 1, constr = true,
                                 extraconstr = (A = A, e = zeros(size(A, 1)))))
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    model = compile(parts.formula, parts.data; random = parts.random, family = Poisson(), E = :E).model
    nodes = vb_nodes(model)
    @test model.ranges[2] ⊆ nodes
    for θ in ([3.37, 7.49, 9.53], [3.38, 7.49, 7.72], [3.08, 6.87, 10.62])
        r = laplace(model, θ)
        sd = sqrt.(diag(IntegratedNestedLaplaceApproximation.covariance_on_pattern(r.gaussian)))
        x = vb_mean_correction(model, θ, r, nodes)
        fixed_point = vb_mean_correction(model, θ, r, nodes; iter_max = 1000, tolerance = 1e-12)
        @test maximum(abs.(x .- fixed_point) ./ sd) < 1e-9
        @test maximum(abs.(x .- r.mode) ./ sd) > 0.05
    end
end

# The combinations are found among the constraints that reach the corrected
# nodes 1-5: their sum, and node 1 through three constraints linked by nodes 6
# and 7 off them; not node 2, whose constraint has node 50 to itself, nor the
# repeated sum. The last constraint does not reach them.
@testset "Combinations of corrected nodes that the constraints fix" begin
    C = zeros(7, 100)
    C[[1, 7], 1:5] .= 1
    C[2, [1, 6]] .= 1
    C[3, 6], C[3, 7], C[4, 7] = 1, -1, 1
    C[5, [2, 50]] .= 1
    C[6, 60:100] .= 1
    Z = constrained_combinations(LinearConstraints(C, zeros(7)), 1:5)
    expected = [ones(5) [1; zeros(4)]]
    @test size(Z, 2) == 2
    @test Z * (Z' * expected) ≈ expected
end

# R-INLA's correction (INLACompat) in the same model, as R-INLA with the fixes
# computes it, its steps in units of the nodes' sds
# (fix/122-vb-mean-correction-units): it does not depend on the units either
# (to 3e-10 sd). R-INLA's own, regularised in the units of the nodes'
# variances, corrects the coefficient by +0.0088 sd in km and by -0.0111 sd
# in thousands of km.
@testset "INLACompat's VB mean correction does not depend on the units" begin
    d = collect(range(0.0, 700.0; length = 200))
    y = floor.(exp.(1.0 .- 0.0015 .* d) .* (1.0 .+ 0.8 .* sin.(1:200)) .+ 0.5)
    corrections = map((1.0, 1000.0)) do unit
        model = compile(StatsModels.@formula(y ~ 1 + d), DataFrame(y = y, d = d ./ unit); family = Poisson(),
                        control_fixed = (prec = 0.0,)).model
        r = laplace(model, Float64[]; numerics = INLACompat(), cmin = 0)
        sd = sqrt.(diag(IntegratedNestedLaplaceApproximation.covariance_on_pattern(r.gaussian)))
        (compat_vb_mean(model, r, vb_nodes(model)) .- r.mode) ./ sd
    end
    @test maximum(abs.(corrections[1] .- corrections[2])) < 1e-8
    @test maximum(abs, corrections[2]) > 1e-3
end

# The VB correction of the variances (Newton steps with the exact Hessian until
# no sd changes by 1e-6) at R-INLA's configurations (compat_vb_variance_poisson,
# int.strategy "grid"): R-INLA stops after one step at most of them, up to
# 1e-4 short, where the correction is up to 0.5% of the sds. Five
# configurations cannot be corrected in either.
@testset "VB correction of the variances" begin
    M = IntegratedNestedLaplaceApproximation
    _, model = golden_model("poisson_iid_rw1")
    nodes = vb_nodes(model; limit = 25, limit_max = 768)
    n = M.nlatent(model)
    worst, uncorrected, corrected = 0.0, 0.0, 0
    for k in load_golden("compat_vb_variance_poisson").output.configs.config
        θ = gvec(k.theta)
        r = laplace(model, θ; numerics = INLACompat(), cmin = 0)
        v = M.vb_variance_correction(model, θ, r, vb_mean_correction(model, θ, r, vb_nodes(model)), nodes)
        v === nothing && continue
        corrected += 1
        sd = sqrt.(diag(gsparse(k.Qinv))[(end - n + 1):end])
        worst = max(worst, maximum(abs.(v.sd ./ sd .- 1)))
        uncorrected = max(uncorrected, maximum(abs.(sqrt.(M.marginal_variances(r.gaussian)) ./ sd .- 1)))
    end
    @test corrected == 30
    @test worst < 2e-4 && uncorrected > 5e-3
    # End to end at the mode (int.strategy "eb", where R-INLA's correction
    # converges), the terms' sds; without the correction they differ by 0.4%.
    e = load_golden("compat_vb_variance_poisson_eb")
    d = e.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    fit = inla(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID()), RandomTerm(:t, RW1())],
               family = Poisson(), E = :E, design = EmpiricalBayes(), vb = :variance)
    @test all(pairs(e.output.summary_random)) do (name, golden)
        maximum(abs.(fit.summary_random[String(name)].sd ./ gvec(golden.data[:sd]) .- 1)) < 1e-4
    end
end

@testset "Exact summaries of Gaussian mixtures" begin
    cdf, pdf = IntegratedNestedLaplaceApproximation.Distributions.cdf, IntegratedNestedLaplaceApproximation.Distributions.pdf
    d = GaussianMixtureMarginal([0.0, 1.5], [1.0, 0.5], [0.7, 0.3])
    s = exact_summary(d)
    @test s.mean ≈ 0.45
    @test s.sd ≈ sqrt(0.7 * 1 + 0.3 * 0.25 + 0.7 * 0.45^2 + 0.3 * 1.05^2)
    for (p, q) in zip((0.025, 0.5, 0.975), s.quantiles)
        @test 0.7 * cdf(Normal(0, 1), q) + 0.3 * cdf(Normal(1.5, 0.5), q) ≈ p rtol = 1e-12
    end
    pdf_slope(x) = -0.7 * x * pdf(Normal(0, 1), x) - 0.3 * (x - 1.5) / 0.25 * pdf(Normal(1.5, 0.5), x)
    @test abs(pdf_slope(s.mode)) < 1e-8
    # exp(X): mixture of log-normals.
    f = exact_summary(d, InverseLink(LogLink()))
    @test f.mean ≈ 0.7 * exp(0.5) + 0.3 * exp(1.5 + 0.125) rtol = 1e-12
    @test f.quantiles ≈ exp.(s.quantiles) rtol = 1e-12
end

@testset "Modes of mapped marginals" begin
    M = IntegratedNestedLaplaceApproximation
    # exp(N(m, s²)) is log-normal, with mode exp(m - s²).
    for (m, s) in ((0.0, 1.0), (0.3, 0.5), (-1.0, 2.0))
        d = M.GaussianINLADensity(0.0, 1.0, m, s)
        @test tabulated_summary(d, InverseLink(LogLink())).mode ≈ exp(m - s^2) rtol = 1e-7
        @test exact_summary(d, InverseLink(LogLink())).mode ≈ exp(m - s^2) rtol = 1e-7
    end
    # A log precision's spline density: the density of the precision is
    # largest at its mode.
    g, model = golden_model("poisson_iid_rw1")
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(g.output)
    lp(mode.θ)
    d = theta_posterior(lp, mode).marginals[1]
    @test d isa M.SplineINLADensity
    z = tabulated_summary(d, LogTransform()).mode
    ldz(z) = M.std_logpdf(d, M.user_to_std(d, log(z))) - log(z)
    @test ldz(z) > max(ldz(z * (1 + 1e-5)), ldz(z * (1 - 1e-5)))
end

@testset "Linear combinations" begin
    g = load_golden("lincombs")
    o = g.output
    _, model = golden_model("poisson_iid_rw1")
    # Latent order: g (1:4), t (5:24), (Intercept) 25, x 26.
    L = sparse([25, 5, 26, 2, 3, 9, 10, 25, 26], [1, 1, 2, 2, 2, 2, 2, 3, 3],
               [1.0, 1.0, 2.0, 1.0, -1.0, 0.5, 0.5, 1.0, -1.0], 26, 3)
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(o)
    lp(mode.θ)
    latent = latent_posterior(model, theta_posterior(lp, mode); lincombs = L)
    ours = reduce(vcat, permutedims.([summary_row(tabulated_summary(d)) for d in latent.lincombs]))
    @test all(isapprox.(ours, golden_rows(o.summary_lincomb_derived, SUMMARY_COLUMNS); rtol = 1e-6, atol = 1e-8))
    @test latent.lincomb_covariance ≈ gmatrix(o.lincomb_covariance) rtol = 1e-6
end

# End to end under INLACompat, R-INLA's fit bit for bit (a deterministic
# golden), with its linear combinations (GMRFLib_ai_compute_lincomb) and
# their covariance matrix.
@testset "Linear combinations: R-INLA's fit bit for bit" begin
    o = load_golden("lincombs").output
    d = load_golden("lincombs").inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    G = fill(NaN, 3, 4); G[2, 2:3] = [1.0, -1.0]
    T = fill(NaN, 3, 20); T[1, 1] = 1.0; T[2, 5:6] .= 0.5
    # one-column matrices, whose missing weights are dropped as R-INLA drops the
    # effects that lincombs.R's inla.make.lincomb calls leave out
    lc = LinearCombinations("(Intercept)" => [1.0; NaN; 1.0;;], "x" => [NaN; 2.0; -1.0;;], "g" => G, "t" => T)
    r = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, lincombs = lc,
             numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, o)
    @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived; standalone = STANDALONE_STAGE.summary)
    Σr = gmatrix(o.lincomb_covariance)
    @test parity_close(r.latent.lincomb_covariance, Σr; tol = STANDALONE_STAGE.covariance, scale = maximum(abs, Σr),
                       what = "lincomb covariance")
end

# Explicit zero weights (compat_lincomb_zero_weights.R): R-INLA keeps those of
# a vector and those stored in a sparse matrix, which can start a
# combination's forward solve earlier and so change the rounding of its
# variance; the same combinations without them ("dropped": one-column and
# dense matrices) give other last bits. Both are R-INLA's bit for bit.
@testset "Linear combinations with zero weights: R-INLA's fits bit for bit" begin
    g = load_golden("compat_lincomb_zero_weights")
    d, inputs = g.inputs.data, g.inputs
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    weights(s, n) = sparse(Int.(gvec(s.i)), Int.(gvec(s.j)), gvec(s.x), 4, n)
    T, G = weights(inputs.t, 20), weights(inputs.g, 4)
    intercept, x = gvec(inputs.intercept), gvec(inputs.x)
    fit(lc) = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(),
                   E = :E, lincombs = lc, numerics = INLACompat(), cmin = 0)
    zeros = fit(LinearCombinations("(Intercept)" => intercept, "x" => x, "t" => T, "g" => G))
    dropped = fit(LinearCombinations("(Intercept)" => reshape(intercept, :, 1), "x" => reshape(x, :, 1), "t" => Matrix(T),
                                     "g" => Matrix(G)))
    @test gscalar(g.output.identical) == 0                  # R-INLA's two fits differ
    st = STANDALONE_STAGE
    @test same_lincomb_table(zeros.summary_lincomb_derived, g.output.zeros.summary_lincomb_derived; standalone = st.summary)
    @test same_lincomb_table(dropped.summary_lincomb_derived, g.output.dropped.summary_lincomb_derived; standalone = st.summary)
end

# Combinations of the linear predictor's rows (compat_lincomb_predictor.R),
# which R-INLA expands into the latent nodes through the rows of A (and of
# pA·A for APredictor rows): the Predictor rows of poisson_iid_rw1's model,
# with the intercept, and spde_gaussian's model with control.predictor's A.
@testset "Linear combinations of the predictor: R-INLA's fits bit for bit ($name)" for name in
        ("compat_lincomb_predictor", "compat_lincomb_apredictor")
    g = load_golden(name)
    o = g.output
    r = if name == "compat_lincomb_predictor"
        d = g.inputs.data
        df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
        n = size(df, 1)
        W = fill(NaN, 3, n); W[1, 1:2] = [1.0, -1.0]; W[2, 3:4] .= 0.5; W[3, :] .= 1 / n
        lc = LinearCombinations("Predictor" => W, "(Intercept)" => [NaN, 1.0, NaN])
        inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, lincombs = lc,
             numerics = INLACompat(), cmin = 0)
    else
        A = gsparse(g.inputs.A; symmetric = false)
        m, k = size(A)
        mesh_inputs = load_golden("spde_gaussian").inputs
        mesh = TriangleMesh(gmatrix(mesh_inputs.loc), Int.(gmatrix(mesh_inputs.tv)))
        spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
        Wa = fill(NaN, 3, m); Wa[1, 1] = 1.0; Wa[2, [2, 5]] = [1.0, -1.0]
        Wp = fill(NaN, 3, k); Wp[2, 3] = 2.0; Wp[3, :] .= 1 / k
        lc = LinearCombinations("APredictor" => Wa, "Predictor" => Wp, "(Intercept)" => [NaN, NaN, -1.0])
        data = (y = [isnan(v) ? missing : v for v in gvec(g.inputs.y)], field = collect(1:k))
        inla(@inlaformula(y ~ 1 + f(field, spde)), data; control_predictor = (A = A,), lincombs = lc,
             numerics = INLACompat(), cmin = 0)
    end
    test_bit_for_bit(r, o)
    @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived; standalone = STANDALONE_STAGE.summary)
    Σr = gmatrix(o.lincomb_covariance)
    @test parity_close(r.latent.lincomb_covariance, Σr; tol = STANDALONE_STAGE.covariance, scale = maximum(abs, Σr),
                       what = "lincomb covariance")
end
