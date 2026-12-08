using IntegratedNestedLaplaceApproximation: INLAObjective, SmartDirections, inla_theta_mode!, hessian_attempt!,
                                            bisquare_regression, robust_line_minimum, parallel_sectioning, covariance,
                                            compile, StatsModels,
                                            MITBackend, GPLBackend, LineSearchConstants, LineValues, strong_wolfe_search,
                                            bfgs_start, bfgs_step!, line_value, line_slope
using DataFrames: DataFrame
# Uses golden_model (golden_models.jl).

# R-INLA's configurations among ours: with the companion R-INLA's θ points are
# ours bit for bit; without it, each is matched to our nearest.
function matching_configurations(kept, configs, sd)
    standalone_run() || return [findfirst(c -> c.θ == gvec(r.theta), kept) for r in configs]
    return [argmin([maximum(abs.(c.θ .- gvec(r.theta)) ./ sd) for c in kept]) for r in configs]
end

# Without the companion the θ design lies along LAPACK's eigenvectors around
# the package's mode, so its configurations are not R-INLA's: log π̃ is
# compared at R-INLA's configurations instead, evaluated afresh, against
# R-INLA's (its largest value plus each one's log.posterior.orig).
function standalone_configurations(model, configs, max_log_posterior; t = STANDALONE_STAGE)
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    gap = maximum((abs(lp(gvec(r.theta)).log_posterior - (max_log_posterior + gscalar(r.log_posterior_orig)))
                   for r in configs); init = 0.0)
    return within("log π̃ at R-INLA's configurations", gap, t.configurations)
end

@testset "Robust fit of R-INLA's line-search fallback" begin
    # Values with an outlier at α = 1 and slopes; GSL 2.8's gsl_multifit_robust
    # (bisquare) gives these coefficients (dev/inla_optimizer/check_robust_fit_against_gsl.jl).
    α, φ = [0.0, 0.25, 0.5, 1.0, 1.5], [1.0, 0.63, 0.425, 2.0, 1.225]
    αd, φd = [0.0, 0.5], [-1.8, -0.75]
    X = [ones(5) α α .^ 2; zeros(2) ones(2) 2αd]
    c, converged = bisquare_regression(X, [φ; φd], INLACompat())
    @test converged
    @test c ≈ [1.0414173754123353, -1.8644873407742557, 1.2903374787405701] rtol = 1e-13
    @test robust_line_minimum(α, φ, αd, φd, INLACompat()) ≈ -c[2] / 2c[3] rtol = 1e-12
    # A fit without curvature falls back to the best α tried.
    @test robust_line_minimum([0.0, 0.5, 1.0], [1.0, 0.5, 0.0], [0.0], [-1.0], INLACompat()) == 1.0
    # So does a concave fit, whose Newton step would go to its maximum, -0.1
    # (R-INLA's, fix/120-robust-line-minimum-concave): the values -0.2α - α² at the parallel
    # sectioning's steps, with the slope -0.2 at 0.
    a = [-0.15; 0.0; ((1:6) ./ 6) .^ 2]
    @test robust_line_minimum(a, -0.2 .* a .- a .^ 2, [0.0], [-0.2], INLACompat()) == 1.0
    @test robust_line_minimum(a, -0.2 .* a .- a .^ 2, [0.0], [-0.2], ExactNumerics()) == 1.0
    # The package's iteratively reweighted least squares (ExactNumerics, and
    # INLACompat without INLACompatGPL) converges to the same fit.
    cm, convergedm = bisquare_regression(MITBackend(), X, [φ; φd])
    @test convergedm
    @test cm ≈ [1.0414173754123353, -1.8644873407742557, 1.2903374787405701] rtol = 1e-7
    @test bisquare_regression(X, [φ; φd], ExactNumerics()) == (cm, convergedm)
end

# R-INLA's parallel sectioning (control.inla's parallel.linesearch): f at 8
# steps of the bracket [0, 1] from θ = 2.4 along -1, the first (-0.15, θ =
# 2.55) not finite; each value keeps its own step (R-INLA's do not,
# fix/121-parallel-linesearch-misaligned-steps), so the robust fit to (0.34 - α)² and its slope at 0 finds 0.34.
@testset "R-INLA's parallel sectioning" begin
    evaluate(θs) = [θ[1] > 2.5 ? Inf : (θ[1] - 2.06)^2 for θ in θs]
    α = parallel_sectioning(evaluate, 0.0, 1.0, [0.0], [-0.68], [2.4], [-1.0], INLACompat())
    @test α ≈ 0.34 rtol = 1e-10
end

# The package's iteration (ExactNumerics, and INLACompat without
# INLACompatGPL): the memoryless BFGS from Nocedal & Wright, with the strong
# Wolfe line search of their Algorithms 3.5 and 3.6.
@testset "Memoryless BFGS and strong Wolfe line search" begin
    rosenbrock(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    gradient(x) = [-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2), 200 * (x[2] - x[1]^2)]
    value_and_gradient(x) = (rosenbrock(x), gradient(x))
    c = LineSearchConstants()
    best(α, φ, αd, φd) = α[argmin(φ)]
    # A step satisfying the strong Wolfe conditions along steepest descent.
    x0 = [-1.2, 1.0]
    g0 = gradient(x0)
    p = -g0 ./ norm(g0)
    φ = LineValues(rosenbrock, gradient, value_and_gradient, x0, p, rosenbrock(x0), g0)
    α = strong_wolfe_search(φ, c, 1.0, best)
    @test line_value(φ, α) <= line_value(φ, 0.0) + c.ρ * α * line_slope(φ, 0.0)
    @test abs(line_slope(φ, α)) <= -c.σ * line_slope(φ, 0.0)
    # The minimum of Rosenbrock's function from its classical start.
    state, f, g = bfgs_start(MITBackend(), rosenbrock, gradient, value_and_gradient, x0, c, best)
    x = copy(x0)
    for _ in 1:1000
        status, f, g = bfgs_step!(MITBackend(), state, x, f)
        (status === :no_progress || norm(g) < 1e-8) && break
    end
    @test x ≈ [1.0, 1.0] atol = 1e-5
    # A quadratic in one step after the first: the update is exact.
    Q = [3.0 1.0; 1.0 2.0]
    quadratic(x) = dot(x, Q * x) / 2 - x[1]
    qgradient(x) = Q * x - [1.0, 0.0]
    state, f, g = bfgs_start(MITBackend(), quadratic, qgradient, x -> (quadratic(x), qgradient(x)), [1.0, 1.0], c, best)
    x = [1.0, 1.0]
    for _ in 1:50
        status, f, g = bfgs_step!(MITBackend(), state, x, f)
        (status === :no_progress || norm(g) < 1e-12) && break
    end
    @test x ≈ Q \ [1.0, 0.0] atol = 1e-8
end

# Started at R-INLA's θ*, R-INLA's optimiser with the package's iteration
# (under ExactNumerics) stays in R-INLA's basin and improves log π̃ by no more
# than R-INLA's tolerance. (From the initial values it can reach another
# mode: latent_rw_scaled's posterior has two, and R-INLA's GSL iteration
# reaches the higher one where the package's, as Optim's BFGS, stops at the
# other.)
@testset "R-INLA's optimiser with the package's iteration ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name)
    θr, Σr = gvec(g.output.mode.theta), gmatrix(g.output.misc.cov_intern)
    result = inla_theta_mode!(LogPosterior(model; numerics = ExactNumerics(), cmin = 0), θr, INLAOptimizer())
    gain = result.mode.log_posterior - laplace(model, θr; cmin = 0).log_posterior
    @test -1e-9 <= gain <= RINLA_TOLERANCE
    @test posterior_distance(result.mode.θ, θr, Σr) < sqrt(2RINLA_TOLERANCE)
    @test isposdef(Symmetric(result.mode.covariance))
end

# Under INLACompat, the hooks of R-INLA's iteration give the companion's
# ports of GSL's vector_bfgs2, its line search and its robust regression.
TEST_GPL && @testset "R-INLA's optimiser iteration (INLACompatGPL)" begin
    M = INLACompatGPL.GSLMultimin
    rosenbrock(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    gradient(x) = [-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2), 200 * (x[2] - x[1]^2)]
    value_and_gradient(x) = (rosenbrock(x), gradient(x))
    fallback(α, φ, αd, φd) = robust_line_minimum(α, φ, αd, φd, INLACompat())
    c = LineSearchConstants(; τ1 = 4.5, τ2 = 0.1)
    state, f, g = bfgs_start(GPLBackend(), rosenbrock, gradient, value_and_gradient, [-1.2, 1.0], c, fallback)
    port, fp, gp = M.MemorylessBFGS(rosenbrock, gradient, value_and_gradient, [-1.2, 1.0],
                                    INLACompatGPL.GSLLineSearch.LineSearchConstants(; τ1 = 4.5, τ2 = 0.1), fallback)
    x, xp = [-1.2, 1.0], [-1.2, 1.0]
    same = true
    for _ in 1:40
        status, f, g = bfgs_step!(GPLBackend(), state, x, f)
        statusp, fp, gp = M.bfgs_iterate!(port, xp, fp)
        same &= status === statusp && x == xp && f == fp
        status === :success || break
    end
    @test same
    X = [ones(5) [0.0, 0.25, 0.5, 1.0, 1.5] [0.0, 0.25, 0.5, 1.0, 1.5] .^ 2]
    y = [1.0, 0.63, 0.425, 2.0, 1.225]
    @test bisquare_regression(X, y, INLACompat()) == INLACompatGPL.GSLMultifit.robust_bisquare(X, y)
end

@testset "R-INLA's optimiser follows R-INLA's path ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name; numerics = INLACompat())
    o = g.output
    trace = o.misc.opt_trace
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    result = inla_theta_mode!(lp, initial_theta(model), INLAOptimizer())
    mode = result.mode
    # With R-INLA's ordering (the METIS port) and arithmetic, the whole θ
    # stage is R-INLA's to the last bit: every improvement of the best point,
    # including those of the design, which rounding can bring (latent_ar1),
    # the mode, the Hessian and the skewness scales.
    IntegratedNestedLaplaceApproximation.theta_posterior(lp, mode; design = GridDesign())
    if TEST_GPL         # R-INLA's optimiser's path (GSL's BFGS) and GSL's eigenvectors
        @test [t.evaluation for t in result.objective.trace] == Int.(gvec(trace.nfunc))
        @test [t.f for t in result.objective.trace] == gvec(trace.f)
        @test permutedims(reduce(hcat, [t.θ for t in result.objective.trace])) == gmatrix(trace.theta)
        @test mode.directions == gmatrix(o.misc.cov_intern_eigenvectors)
    end
    test_theta_mode(mode; θ = gvec(o.mode.theta), Σ = gmatrix(o.misc.cov_intern),
                    σ = (gvec(o.misc.stdev_corr_positive), gvec(o.misc.stdev_corr_negative)),
                    V = gmatrix(o.misc.cov_intern_eigenvectors), skip = standalone_skip(name))
    @test find_theta_mode(model; numerics = INLACompat(), cmin = 0)[1].θ == mode.θ
end

# The stencil along R-INLA's final directions reproduces R-INLA's Hessian at
# R-INLA's θ*; along the coordinate axes it differs at O(h²) (by 2.6e-3 for
# latent_ar1, test_theta_mode.jl).
@testset "Hessian along R-INLA's directions ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model(name)
    o = g.output
    θr, A = gvec(o.mode.theta), gmatrix(o.misc.opt_directions)
    objective = INLAObjective(LogPosterior(model; numerics = INLACompat(), cmin = 0))
    objective(θr)
    H = hessian_attempt!(objective, SmartDirections(A, A, pinv(Matrix(A'))), sqrt(0.005))
    Hr = inv(gmatrix(o.misc.cov_intern))
    @test maximum(abs.(H .- Hr)) / maximum(abs, Hr) < 2e-5
end

# R-INLA's first Laplace approximation starts from its initial values with
# Newton steps damped by 0.1, and every later one from a previous mode
# (docs/src/design.md, "Two numerics"); from a cold start the first evaluation of this model differs
# from R-INLA's by 1.2 and the optimiser takes another path. With them, and
# R-INLA's arithmetic of the scaled rw2 and seasonal models, the path is
# R-INLA's to the last bit.
@testset "R-INLA's initial values and warm starts (drivers)" begin
    g = load_golden("compat_drivers")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = [isnan(v) ? missing : v for v in gvec(d.y)], belt = gvec(d.belt), trend = Int.(gvec(d.trend)),
                   seasonal = Int.(gvec(d.seasonal)))
    pc = PCPrecision(1, 0.01)
    random = [RandomTerm(:trend, RW2(; scale_model = true, precision = pc)),
              RandomTerm(:seasonal, Seasonal(; period = 12, precision = pc))]
    model = compile(StatsModels.@formula(y ~ belt), df; random = random, family = Poisson(), numerics = INLACompat(),
                    control_predictor = (link = 1,)).model
    result = inla_theta_mode!(LogPosterior(model; numerics = INLACompat(), cmin = 0), initial_theta(model), INLAOptimizer())
    trace = o.misc.opt_trace
    if TEST_GPL         # R-INLA's optimiser's path (GSL's BFGS)
        @test [t.evaluation for t in result.objective.trace] == Int.(gvec(trace.nfunc))
        @test [t.f for t in result.objective.trace] == gvec(trace.f)
    end
    test_theta_mode(result.mode; θ = gvec(o.mode.theta), Σ = gmatrix(o.misc.cov_intern))
end

# The same model with the seasonal effect scaled (compat_seasonal_scaled.R).
# R-INLA computes the scaling constant by factorising the structure plus a
# ridge under the constraints, and keeps the rounding of the ridge's large
# variances that the constraints remove: 6e-7 relative to the exact constant
# here. With R-INLA's computation the fit is R-INLA's to the last bit.
@testset "A scaled seasonal effect: R-INLA's scaling constant (drivers)" begin
    g = load_golden("compat_seasonal_scaled")
    d = g.inputs.data
    df = DataFrame(y = [isnan(v) ? missing : v for v in gvec(d.y)], belt = gvec(d.belt), trend = Int.(gvec(d.trend)),
                   seasonal = Int.(gvec(d.seasonal)))
    pc = PCPrecision(1, 0.01)
    fit = inla(@inlaformula(y ~ belt + f(trend, RW2(; scale_model = true, precision = pc)) +
                            f(seasonal, Seasonal(; period = 12, scale_model = true, precision = pc))), df;
               family = Poisson(), numerics = INLACompat(), cmin = 0, control_predictor = (link = 1,))
    test_bit_for_bit(fit, g.output; name = "compat_seasonal_scaled")
end

# With R-INLA's ordering of the latent graph (the TAUCS engine), its whole θ
# stage is reproduced bit for bit (deterministic R runs): every improvement of
# the optimiser's path, the mode, the Hessian's eigenvectors and covariance,
# the skewness scales, and the design's configurations (θ, log π̃ with and
# without the integration weights, the latent mode, the VB-corrected mean,
# the marginal sds and the predictor's moments).
@testset "R-INLA's θ stage bit for bit (taucs_poisson_iid_rw1)" begin
    g, model = golden_model("taucs_poisson_iid_rw1")
    IntegratedNestedLaplaceApproximation.set_compat_reordering!(model, Int.(g.output.remap))
    fit = g.output.fit
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    result = inla_theta_mode!(lp, initial_theta(model), INLAOptimizer())
    trace = fit.misc.opt_trace
    mode = result.mode
    if TEST_GPL         # R-INLA's optimiser's path (GSL's BFGS), its basis and GSL's eigenvectors
        @test [t.evaluation for t in result.objective.trace] == Int.(gvec(trace.nfunc))
        @test [t.f for t in result.objective.trace] == gvec(trace.f)
        @test permutedims(reduce(hcat, [t.θ for t in result.objective.trace])) == gmatrix(trace.theta)
        @test mode.directions == gmatrix(fit.misc.cov_intern_eigenvectors)
        @test result.directions.basis == gmatrix(fit.misc.opt_directions)
    end
    Σ = gmatrix(fit.misc.cov_intern)
    sd = sqrt.(diag(Σ))
    test_theta_mode(mode; θ = gvec(fit.mode.theta), Σ,
                    σ = (gvec(fit.misc.stdev_corr_positive), gvec(fit.misc.stdev_corr_negative)),
                    V = gmatrix(fit.misc.cov_intern_eigenvectors))
    # R-INLA prints log π̃(θ*) with 16 decimals and parses it back up to an
    # ulp off; the trace holds it exactly. It is not always the trace's last
    # value: R-INLA evaluates the mode again after the optimiser's last
    # evaluation there, with Newton iterations started elsewhere, and a
    # value that comes out higher is traced but not taken.
    f = gvec(trace.f)
    k = findlast(v -> abs(v + gscalar(fit.mode.log_posterior_mode)) <= eps(v), f)
    @test k !== nothing &&
          parity_close(-mode.log_posterior, f[k]; tol = STANDALONE_STAGE.log_posterior, what = "log π̃(θ*)")
    tp = IntegratedNestedLaplaceApproximation.theta_posterior(lp, mode; design = GridDesign())
    kept = filter(c -> !c.early_stopped, tp.configurations)
    configs = fit.configs.config
    TEST_GPL && @test length(kept) == length(configs)       # the design's configurations: R-INLA's
    lmax = maximum(c.log_posterior for c in kept)
    st = STANDALONE_STAGE
    @test parity_close(lmax, gscalar(fit.configs.max_log_posterior); tol = st.log_posterior, what = "log π̃ max")
    matched = [kept[i] for i in matching_configurations(kept, configs, sd)]
    # Each configuration's θ, log π̃, latent mode, VB-corrected mean, marginal
    # sds and predictor moments.
    nodes = IntegratedNestedLaplaceApproximation.vb_nodes(model)
    none = spzeros(IntegratedNestedLaplaceApproximation.nlatent(model), 0)
    @test all(zip(matched, configs)) do (c, r)
        lc = IntegratedNestedLaplaceApproximation.latent_configuration(model, c, nodes, none)
        i, j, x = Int.(gvec(r.Qinv.i)), Int.(gvec(r.Qinv.j)), gvec(r.Qinv.x)
        variance = Dict(i[k] => x[k] for k in eachindex(i) if i[k] == j[k])
        sdr = [sqrt(variance[k]) for k in eachindex(lc.sd)]
        predictor = gvec(r.Predictor.data)
        np = length(lc.predictor_mean)
        psd = sqrt.(predictor[(np + 1):end])
        parity_close(c.θ, gvec(r.theta); tol = st.theta, scale = sd, what = "configuration θ") &&
            parity_close(c.log_posterior - lmax, gscalar(r.log_posterior_orig); tol = st.log_posterior,
                         what = "configuration log π̃") &&
            parity_close((c.log_posterior + c.log_weight) - lmax, gscalar(r.log_posterior); tol = st.log_posterior,
                         what = "configuration log π̃ + log w") &&
            parity_close(c.laplace.mode, gvec(r.mean); tol = st.latent, scale = sdr, what = "latent mode") &&
            parity_close(lc.mean, gvec(r.improved_mean); tol = st.latent, scale = sdr, what = "corrected mean") &&
            parity_close(lc.sd, sdr; tol = st.latent, scale = sdr, what = "latent sd") &&
            parity_close(lc.predictor_mean, predictor[1:np]; tol = st.latent, scale = psd, what = "predictor mean") &&
            parity_close(lc.predictor_sd, psd; tol = st.latent, scale = psd, what = "predictor sd")
    end
end

# The results of the same fit, to the last bit: every summary table and
# tabulated marginal of R-INLA's, and both log marginal likelihoods.
@testset "R-INLA's results bit for bit (taucs_poisson_iid_rw1)" begin
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("taucs_poisson_iid_rw1")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    parts = M.rinla_model(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Poisson(),
                       E = :E, numerics = INLACompat())
    M.set_compat_reordering!(compiled.model, Int.(g.output.remap))
    r = M.inla_result(compiled, M.theta_posterior(compiled.model; numerics = INLACompat(), design = GridDesign(), cmin = 0);
                      dic = true, waic = true, cpo = true, po = true, residuals = true, gcpo = true)
    fit = g.output.fit
    st = STANDALONE_STAGE
    same(ours, golden, tol = st.summary; what = "summary") = same_table(ours, golden; standalone = tol, what)
    @test same(r.summary_fixed, fit.summary_fixed)
    @test same(r.summary_random["g"], fit.summary_random.g) && same(r.summary_random["t"], fit.summary_random.t)
    @test same(r.summary_hyperpar, fit.summary_hyperpar, st.hyper; what = "hyperparameters") &&
          same(r.internal_summary_hyperpar, fit.internal_summary_hyperpar, st.hyper; what = "hyperparameters")
    @test same(r.summary_linear_predictor, fit.summary_linear_predictor)
    @test same(r.summary_fitted_values, fit.summary_fitted_values)
    @test parity_close(collect(values(r.mlik)), gvec(fit.mlik); tol = st.mlik, what = "mlik")
    # A tabulated marginal: without the companion, within `marginal` of its
    # range (x) and its peak (density).
    function table(m, golden)
        x, y = gvec(golden.x), gvec(golden.y)
        parity_close(m.x, x; tol = st.marginal, scale = maximum(x) - minimum(x), what = "marginal x") &&
            parity_close(m.density, y; tol = st.marginal, scale = maximum(y), what = "marginal density")
    end
    @test all(table(m, fit.marginals_fixed[Symbol(k)]) for (k, m) in r.marginals_fixed)
    @test all(table(m, getproperty(getproperty(fit.marginals_random, Symbol(term)), Symbol("index.$i")))
              for (term, ms) in r.marginals_random for (i, m) in enumerate(ms))
    @test all(table(m, fit.marginals_hyperpar[Symbol(k)]) for (k, m) in r.marginals_hyperpar)
    @test all(table(m, fit.internal_marginals_hyperpar[Symbol(k)]) for (k, m) in r.internal_marginals_hyperpar)
    # The criteria (the same fit with control.compute's criteria on).
    c = load_golden("taucs_poisson_iid_rw1_criteria").output
    numbers(x) = Float64[ismissing(xi) ? NaN : xi for xi in vcat(x)]
    deviance(ours, theirs, what) = parity_close(numbers(ours), theirs; tol = st.deviance, what)
    criteria(ours, theirs, what) = parity_match(numbers(ours), theirs; rtol = st.criteria, atol = st.criteria, what)
    @test all(deviance(getproperty(r.dic, k), gvec(c.dic[Symbol(replace(String(k), "_" => "."))]), "DIC $k")
              for k in (:dic, :p_eff, :mean_deviance, :deviance_mean, :dic_sat, :mean_deviance_sat, :deviance_mean_sat,
                        :local_dic, :local_dic_sat, :local_p_eff))
    @test all(deviance(getproperty(r.waic, k), gvec(c.waic[Symbol(replace(String(k), "_" => "."))]), "WAIC $k")
              for k in (:waic, :p_eff, :local_waic, :local_p_eff))
    @test all(criteria(getproperty(r.cpo, k), gvec(c.cpo[k]), "CPO $k") for k in (:cpo, :pit, :failure))
    @test criteria(r.po.po, gvec(c.po.po), "PO")
    @test deviance(r.residuals, gvec(c.residuals.deviance_residuals), "residuals")
    @test all(criteria(getproperty(r.gcpo, k), gvec(c.gcpo[k]), "GCPO $k") for k in (:gcpo, :pit, :kld, :mean, :sd))
end

# The checks of a fit against a deterministic R-INLA golden (`o`): the
# optimiser's path (with its stupid search), the mode and Hessian, the
# configurations, the summaries, both marginal likelihoods, DIC and WAIC, and
# optionally CPO and PIT values. `vb`
# is passed to inla_result unless `nothing`. In the standalone run, within the
# tolerances STANDALONE_STAGE, or those of the fit `name` in STANDALONE_FLAT
# and then of `standalone`; the fits in STANDALONE_SKIP are fitted but not
# compared.
function rinla_fit_bit_for_bit(compiled, o; cpo::Bool = false, pit::Bool = false, design = GridDesign(), vb = nothing,
                               standalone = (;), name = "")
    M = IntegratedNestedLaplaceApproximation
    st = merge(STANDALONE_STAGE, standalone_tolerances(name), standalone)
    skip = standalone_skip(name)
    model = compiled.model
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    result = inla_theta_mode!(lp, initial_theta(model), INLAOptimizer())
    mode = result.mode
    tp = M.theta_posterior(lp, mode; design = design)
    trace = o.misc.opt_trace
    if TEST_GPL         # R-INLA's optimiser's path (GSL's BFGS)
        @test [t.evaluation for t in result.objective.trace] == Int.(gvec(trace.nfunc))
        @test [t.f for t in result.objective.trace] == gvec(trace.f)
    end
    Σ = gmatrix(o.misc.cov_intern)
    sd = sqrt.(diag(Σ))
    configs = o.configs.config
    kept = filter(c -> !c.early_stopped, tp.configurations)
    lmax = maximum(c.log_posterior for c in kept)
    if !skip
        # R-INLA's mode$theta, the best θ evaluated
        @test parity_close(tp.best_θ, gvec(o.mode.theta); tol = st.theta, scale = sd, what = "best θ")
        test_theta_mode(mode; Σ, σ = (gvec(o.misc.stdev_corr_positive), gvec(o.misc.stdev_corr_negative)),
                        V = gmatrix(o.misc.cov_intern_eigenvectors), t = st)
        @test parity_close(lmax, gscalar(o.configs.max_log_posterior); tol = st.log_posterior, what = "log π̃ max")
    end
    if TEST_GPL         # R-INLA's design: its configurations, laid along GSL's eigenvectors from its mode
        @test length(kept) == length(configs)
        # R-INLA's log.posterior is log π̃ plus the log weight, but for a
        # "user.expert" design, whose weights it applies later.
        expert = design isa UserDesign && design.expert
        matched = matching_configurations(kept, configs, sd)
        @test all(zip(matched, configs)) do (i, r)
            c = kept[i]
            c.θ == gvec(r.theta) && c.log_posterior - lmax == gscalar(r.log_posterior_orig) &&
                (expert ? c.log_posterior : c.log_posterior + c.log_weight) - lmax == gscalar(r.log_posterior)
        end
    elseif !skip
        @test standalone_configurations(model, configs, gscalar(o.configs.max_log_posterior); t = st)
    end
    options = vb === nothing ? (;) : (; vb)
    r = M.inla_result(compiled, tp; dic = true, waic = true, cpo = cpo, options...)
    skip && (@test_skip "$name: $(STANDALONE_SKIP[name])"; return r)
    same(ours, golden, tol = st.summary; what = "summary") =
        same_table(ours, golden; standalone = tol, mode = get(st, :mode, STANDALONE_FIT.mode),
                   kld = get(st, :kld, STANDALONE_FIT.kld), what)
    haskey(o, :summary_fixed) && @test same(r.summary_fixed, o.summary_fixed)
    @test all(same(r.summary_random[String(k)], v) for (k, v) in pairs(o.summary_random))
    @test same(r.internal_summary_hyperpar, o.internal_summary_hyperpar, st.hyper; what = "hyperparameters")
    @test same(r.summary_hyperpar, o.summary_hyperpar, st.hyper; what = "hyperparameters")
    correction = M.compat_constant_correction(model, INLACompat())
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik) .+ correction; tol = st.mlik, what = "mlik")
    @test parity_close([r.dic.dic, r.dic.p_eff, r.dic.mean_deviance, r.dic.deviance_mean],
                       [gscalar(o.dic[Symbol("dic")]), gscalar(o.dic[Symbol("p.eff")]),
                        gscalar(o.dic[Symbol("mean.deviance")]), gscalar(o.dic[Symbol("deviance.mean")])];
                       tol = st.deviance, what = "DIC")
    @test parity_close([r.waic.waic, r.waic.p_eff], [gscalar(o.waic[:waic]), gscalar(o.waic[Symbol("p.eff")])];
                       tol = st.deviance, what = "WAIC")
    haskey(o, :summary_fitted_values) && @test same(r.summary_fitted_values, o.summary_fitted_values)
    criteria(ours, theirs, what) = parity_match(Float64.(ours), theirs; rtol = st.criteria, atol = st.criteria, what)
    cpo && @test criteria(r.cpo.cpo, gvec(o.cpo[:cpo]), "CPO") && criteria(r.cpo.failure, gvec(o.cpo[:failure]), "failure")
    pit && @test criteria(r.cpo.pit, gvec(o.cpo[:pit]), "PIT")
    return r
end

# With R-INLA's own orderings, BYM2 disease mapping and Poisson time series
# with rw2, ar1 and seasonal effects agree with R-INLA bit for bit (compat_parity,
# deterministic runs): the optimiser's path, the mode and Hessian, the
# configurations, the summaries (the hyperparameters' through R-INLA's map
# functions), both marginal likelihoods, DIC and WAIC. R-INLA omits a constant
# of BYM2's normalisation that the port adds to the marginal likelihoods.
@testset "R-INLA's fits bit for bit ($name)" for name in
        ("germany_bym2", "germany_bym2_rw2", "drivers_rw2", "drivers_ar1")
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_parity")
    o = getproperty(g.output, Symbol(name))
    pc = PCPrecision(1, 0.01)
    if startswith(name, "germany")
        d, e = g.inputs.germany, g.inputs.germany_edges
        df = DataFrame(region = Int.(gvec(d.region)), E = gvec(d.E), Y = gvec(d.Y), x = Int.(gvec(d.x)))
        i, j = Int.(gvec(e.i)), Int.(gvec(e.j))
        n = length(gvec(d.region))
        W = sparse([i; j], [j; i], 1.0, n, n)
        bym2 = BYM2(W; precision = pc, phi = PCBYM2Phi(0.5, 2 / 3))
        formula = name == "germany_bym2" ? @inlaformula(Y ~ 1 + f(region, bym2)) :
                  @inlaformula(Y ~ 1 + f(region, bym2) + f(x, RW2(; scale_model = true, precision = pc)))
        options = (E = :E,)
    else
        d = g.inputs.drivers
        df = DataFrame(y = [isnan(v) ? missing : v for v in gvec(d.y)], belt = gvec(d.belt),
                       trend = Int.(gvec(d.trend)), seasonal = Int.(gvec(d.seasonal)))
        season = Seasonal(; period = 12, precision = pc)
        rw2 = RW2(; scale_model = true, precision = pc)
        formula = name == "drivers_rw2" ? @inlaformula(y ~ belt + f(trend, rw2) + f(seasonal, season)) :
                  @inlaformula(y ~ belt + f(trend, AR1(; precision = pc)) + f(seasonal, season))
        options = (;)
    end
    parts = M.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Poisson(),
                       numerics = INLACompat(), options...)
    rinla_fit_bit_for_bit(compiled, o; name)
end

# Binomial data with the logit link (compat_parity_binomial, deterministic
# runs): R-INLA's likelihood takes another path for calls with four points or
# more (its stencils, quadratures and density grids), which the port follows,
# and the cyclic walks' scale constants are GMRFLib's.
@testset "R-INLA's binomial fits bit for bit ($name)" for name in ("tokyo_rw2", "tokyo_rw1")
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_parity_binomial")
    o = getproperty(g.output, Symbol(name))
    d = g.inputs.tokyo
    df = DataFrame(y = gvec(d.y), n = gvec(d.n), time = Int.(gvec(d.time)))
    pc = PCPrecision(1, 0.01)
    walk = name == "tokyo_rw2" ? RW2(; cyclic = true, scale_model = true, precision = pc) :
           RW1(; cyclic = true, scale_model = true, precision = pc)
    parts = M.rinla_model(@inlaformula(y ~ 0 + f(time, walk)), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Binomial(),
                       Ntrials = :n, numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, o)
end

# R-INLA's priors as its build evaluates them (compat_parity_priors,
# deterministic runs): pc.cor1, whose rate R-INLA solves for at every
# evaluation with libamath's expm1.
@testset "R-INLA's priors bit for bit (pc_cor1)" begin
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_parity_priors")
    o = g.output.pc_cor1
    d = g.inputs.pc_cor1
    df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)))
    parts = M.rinla_model(@inlaformula(y ~ 1 + f(t, AR1(; rho = PCCorrelation1(0.5, 0.7)))), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Poisson(),
                       numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, o)
end

# A `table:` prior as R-INLA reads it (compat_table_prior, deterministic
# runs): R writes the table as text with paste(), which keeps 15 significant
# digits, and INLACompat's TablePrior takes its points as R's as.numeric()
# reads them back (the golden's inputs hold them before the text).
@testset "R-INLA's table: prior bit for bit" begin
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_table_prior")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), g = Int.(gvec(d.g)))
    prior = TablePrior(gvec(g.inputs.theta), gvec(g.inputs.logdens))
    parts = M.rinla_model(@inlaformula(y ~ 1 + f(g, IID(; precision = prior))), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, g.output)
end

# Weibull likelihoods (compat_weibull, deterministic runs) with pc.alphaw
# (its constant in place, fix/029-pc-alphaw-lambda-not-log-lambda): R-INLA's log-likelihood and CDF
# (INLAWeibull), quantile link and censored and truncated contributions in
# libamath's arithmetic, R's gammafn in the prior, and CPO and PIT values.
# R-INLA reports no PIT values for survival responses (NA, fix/019-pit-zero-without-cdf), nor
# does INLACompat.
@testset "R-INLA's Weibull fits bit for bit ($name)" for name in
        ("weibull", "weibull_variant1", "weibull_quantile", "weibullsurv")
    g = load_golden("compat_" * name)
    d, o = g.inputs.data, g.output
    alpha = PCAlphaW(5.0)
    df = DataFrame(x = gvec(d.x))
    family = if name == "weibullsurv"
        df.y = [SurvivalTime(t, Int(e); truncation = tr) for (t, e, tr) in zip(gvec(d.time), gvec(d.event), gvec(d.truncation))]
        Likelihood(Weibull; survival = true, alpha = alpha)
    else
        df.y = gvec(d.y)
        name == "weibull" ? Likelihood(Weibull; alpha = alpha) :
        name == "weibull_variant1" ? Likelihood(Weibull; variant = 1, alpha = alpha) :
        Likelihood(Weibull; link = QuantileLink(0.5), alpha = alpha)
    end
    compiled = compile(StatsModels.@formula(y ~ 1 + x), df; family = family, numerics = INLACompat())
    r = rinla_fit_bit_for_bit(compiled, o; cpo = true)
    @test name == "weibullsurv" ? all(isnan, gvec(o.cpo[:pit])) && all(ismissing, r.cpo.pit) :
          criteria_match(r.cpo.pit, gvec(o.cpo[:pit]))
end

# Gamma likelihoods (compat_gamma, deterministic runs): R-INLA's log-likelihood
# (INLAGamma, with its log Γ), CPO values, and PIT values through GSL's gamma
# distribution function (the suite loads GSL.jl; Distributions.jl's differs by
# up to a few tens of ulps). With the quantile link R-INLA tabulates Rmath's
# qgamma; its golden comes from R-INLA built with Rmath_jll's Rmath
# (test/reference/build_inla), whose qgamma the port takes, and the fit is
# R-INLA's bit for bit, its fitted values mapped with that table.
@testset "R-INLA's Gamma fits ($name)" for name in ("gamma", "gamma_quantile")
    g = load_golden("compat_" * name)
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), y = gvec(d.y), s = gvec(d.s))
    family = name == "gamma" ? Gamma() : Likelihood(Gamma; link = QuantileLink(0.5))
    formula = StatsModels.@formula(y ~ 1 + x)
    compiled = compile(formula, df; family = family, scale = :s, numerics = INLACompat())
    r = rinla_fit_bit_for_bit(compiled, o; cpo = true)
    @test criteria_match(r.cpo.pit, gvec(o.cpo[:pit]))
end

# The standard Gaussian likelihood and Cox models (compat_cox, deterministic
# runs): stdgaussian with scale and an iid effect, and coxph through R-INLA's
# Poisson expansion (rw1 baseline hazards), with and without strata, PIT values
# included (through GSL's Poisson distribution function, which the suite
# loads; the package's port differs by an ulp for one of the strata model's).
@testset "R-INLA's stdgaussian and Cox fits bit for bit ($name)" for name in ("stdgaussian", "coxph", "coxph_strata")
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_" * name)
    d, o = g.inputs.data, g.output
    compiled = if name == "stdgaussian"
        df = DataFrame(x = gvec(d.x), y = gvec(d.y), s = gvec(d.s), g = Int.(gvec(d.g)))
        compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID())],
                family = Likelihood(Normal; precision = (value = 1.0, fixed = true)), scale = :s, numerics = INLACompat())
    else
        df = DataFrame(y = [SurvivalTime(t, Int(e)) for (t, e) in zip(gvec(d.time), gvec(d.event))], x = gvec(d.x))
        name == "coxph_strata" && (df.s = Int.(gvec(d.s)))
        m = M.coxph_expansion(StatsModels.@formula(y ~ 1 + x), df, name == "coxph" ? CoxPH() : CoxPH(strata = :s))
        compile(m.formula, m.data; random = m.random, family = Poisson(), E = Symbol("E..coxph"), numerics = INLACompat())
    end
    r = rinla_fit_bit_for_bit(compiled, o; cpo = true)
    @test criteria_match(r.cpo.pit, gvec(o.cpo[:pit]))
end

# R-INLA's normal distribution function, from libamath's erf (compat_normal_cdf,
# deterministic runs): the binomial's probit link (log Φ in the likelihood, Φ
# in the fitted values), the Gaussian's PIT values (R-INLA's fast Φ) and the
# normal approximation of the Poisson distribution function for means above
# 10⁴. The probit model's PIT values go through GSL's binomial distribution
# function, which Distributions.jl's matches to a few tens of ulps.
@testset "R-INLA's normal distribution function ($name)" for name in ("binomial_probit", "gaussian_pit", "poisson_large")
    g = load_golden("compat_" * name)
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), y = gvec(d.y), g = Int.(gvec(d.g)))
    ulps(a, b) = abs(reinterpret(Int64, a) - reinterpret(Int64, b))
    if name == "poisson_large"                                   # no hyperparameters
        r = inla(StatsModels.@formula(y ~ 1 + x), df; family = Poisson(), numerics = INLACompat(), cmin = 0,
                 dic = true, waic = true, cpo = true)
        st = STANDALONE_STAGE
        same(ours, golden) = same_table(ours, golden; standalone = st.summary, what = "summary")
        @test same(r.summary_fixed, o.summary_fixed) && same(r.summary_fitted_values, o.summary_fitted_values)
        @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
        @test parity_close([r.dic.dic, r.waic.waic], [gscalar(o.dic[:dic]), gscalar(o.waic[:waic])]; tol = st.deviance,
                           what = "DIC, WAIC")
        @test criteria_match(r.cpo.cpo, gvec(o.cpo[:cpo]); what = "CPO") && criteria_match(r.cpo.pit, gvec(o.cpo[:pit]))
    else
        random = [RandomTerm(:g, IID())]
        compiled = if name == "binomial_probit"
            df.Ntrials = gvec(d.Ntrials)
            compile(StatsModels.@formula(y ~ 1 + x), df; random, family = Likelihood(Binomial; link = ProbitLink()),
                    Ntrials = :Ntrials, numerics = INLACompat())
        else
            compile(StatsModels.@formula(y ~ 1 + x), df; random, family = Normal(), numerics = INLACompat())
        end
        r = rinla_fit_bit_for_bit(compiled, o; cpo = true)
        @test standalone_run() ? criteria_match(r.cpo.pit, gvec(o.cpo[:pit])) :
              maximum(ulps.(Float64.(r.cpo.pit), gvec(o.cpo[:pit]))) <= (name == "binomial_probit" ? 128 : 0)
    end
end

# User-supplied integration points (compat_user_designs.R): int.strategy =
# "user" (θ points, a far one early-stopped), "user.std" (standardised points
# scaled by the skewness corrections, none early-stopped) and "user.expert"
# (whole weights, whose CPO values are reweighted as the other designs',
# fix/082-user-expert-cpo), on poisson_iid_rw1's model, R-INLA's fits bit for bit.
@testset "R-INLA's user designs bit for bit ($name)" for name in ("user", "user_std", "user_expert")
    g = load_golden("compat_design_" * name)
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    compiled = compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID()), RandomTerm(:t, RW1())],
                       family = Poisson(), E = :E, numerics = INLACompat())
    design = UserDesign(gmatrix(g.inputs.design); std = name == "user_std", expert = name == "user_expert")
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, design, name)
end

# The VB correction of the variances (compat_vb_variance.R, control.vb's
# strategy "variance"): poisson_iid_rw1's model over the integration grid and
# at the mode (int.strategy "eb"), and the Tokyo rainfall (binomial, cyclic
# rw1), R-INLA's fits bit for bit; each configuration's precision as R-INLA
# stores it (vb_stored_precision), and the one posterior_sample uses, with the
# corrected variances. Five of the grid's configurations cannot be corrected (a
# precision that is not positive definite), in R-INLA as in the port; R-INLA
# then stores, and samples from, the uncorrected precision (fix/053-vb-variance-q-qinv-inconsistent).
# The precision of a configuration after the VB correction of the variances,
# Qᵢᵢ + cᵢτᵢ at the VB nodes, or `Q` if the correction was `abandoned`.
function vb_stored_precision(Q::AbstractMatrix, state; abandoned::Bool = false)
    abandoned && return Q
    Q = copy(Q)
    for (j, c, τ) in zip(state.nodes, state.scale, state.tau)
        Q[j, j] += c * τ
    end
    return Q
end

@testset "R-INLA's VB variance correction bit for bit ($name)" for name in ("poisson", "poisson_eb", "tokyo")
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_vb_variance_" * name)
    if name == "tokyo"
        d = g.inputs.tokyo
        df = DataFrame(y = gvec(d.y), n = gvec(d.n), time = Int.(gvec(d.time)))
        walk = RW1(; cyclic = true, scale_model = true, precision = PCPrecision(1, 0.01))
        parts = M.rinla_model(@inlaformula(y ~ 0 + f(time, walk)), df)
        compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Binomial(),
                           Ntrials = :n, numerics = INLACompat())
    else
        d = g.inputs.data
        df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
        compiled = compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID()), RandomTerm(:t, RW1())],
                           family = Poisson(), E = :E, numerics = INLACompat())
    end
    design = name == "poisson_eb" ? EmpiricalBayes() : GridDesign()
    r = rinla_fit_bit_for_bit(compiled, g.output; cpo = true, design, vb = :variance)
    # Each of R-INLA's configurations, at R-INLA's θ: with the companion only.
    if TEST_GPL
        configurations = r.theta.configurations
        nodes = M.vb_nodes(compiled.model; limit = 25, limit_max = 768, numerics = INLACompat())
        failed = 0
        for k in g.output.configs.config
            i = findfirst(c -> c.θ == gvec(k.theta), configurations)
            @test i !== nothing                    # R-INLA's θ, bit for bit (not without INLACompatGPL)
            i === nothing && continue
            laplace, latent = configurations[i].laplace, r.latent.configurations[i]
            state = latent.vb_variance
            abandoned = state === nothing
            if abandoned
                # the correction failed: R-INLA stores the precision where it stopped
                v = M.compat_vb_variance(compiled.model, laplace, latent.mean, nodes)
                failed += v.problem === nothing
                state = v.state
            else
                # posterior_sample's Gaussian has the corrected variances (R-INLA's would not)
                gaussian = M.vb_variance_gaussian(M.laplace_gaussian(laplace), state)
                @test sqrt.(M.marginal_variances(gaussian)) ≈ latent.sd rtol = 1e-10
            end
            @test vb_stored_precision(laplace.compat.Q, state; abandoned) == triu(gsparse(k.Q))   # TAUCS's upper triangle
        end
    end
end

# control.vb's options (compat_vb_options.R): the variance strategy with
# iter.max = 2, hessian.update = 1, a partial Hessian and node limits that
# spread 10 and 6 of the rw1's nodes ("a"); emergency = 0.05, which abandons
# most mean corrections, hessian.update = 3, a diagonal Hessian and node limits
# capped by their maxima ("b"). R-INLA's fits bit for bit.
@testset "R-INLA's VB options bit for bit ($case)" for case in ("a", "b")
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_vb_options")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    compiled = compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID()), RandomTerm(:t, RW1())],
                       family = Poisson(), E = :E, numerics = INLACompat())
    vb = case == "a" ? (strategy = :variance, iter_max = 2, hessian_update = 1, hessian_strategy = :partial,
                        f_enable_limit = (10, 6, 1024, 768)) :
         (strategy = :variance, emergency = 0.05, hessian_update = 3, hessian_strategy = :diagonal,
          f_enable_limit = (30, 25, 40, 30))
    rinla_fit_bit_for_bit(compiled, g.output[Symbol(case)]; cpo = true, vb)
end

# The VB correction of the means where its steps need its objective's Hessian
# (vb_mean_hessian.R, R-INLA bug 137): 300 Poisson counts with an iid effect
# of sd 2, at the mode and integrated. R-INLA with the fixes recomputes the
# correction's matrix from the expected curvatures
# (fix/137-vb-mean-correction-hessian-never-updated), and converges at every
# configuration, where R-INLA abandoned 3 of 10; R-INLA's fits bit for bit.
@testset "R-INLA's VB correction with its objective's Hessian bit for bit ($case)" for case in (:eb, :integrated)
    g = load_golden("vb_mean_hessian")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), E = gvec(d.E), i = Int.(gvec(d.i)))
    compiled = compile(StatsModels.@formula(y ~ 1), df; random = [RandomTerm(:i, IID())], family = Poisson(), E = :E,
                       numerics = INLACompat())
    o = g.output[case]
    aborted(c) = any(==(true), vcat(c.aborted))
    @test !aborted(o.vb_log.mode) && !any(aborted, o.vb_log.configs)
    rinla_fit_bit_for_bit(compiled, o; cpo = true, design = case === :eb ? EmpiricalBayes() : GridDesign(),
                          vb = (enable = true,))
end

# control.vb's options as R-INLA reads them: at least one iteration and one
# Hessian update, "default" for the full Hessian, |emergency| (not zero); and
# no corrections of Gaussian data under INLACompat, whatever `enable` says.
@testset "VB options as R-INLA reads them" begin
    M = IntegratedNestedLaplaceApproximation
    o = M.vb_options((iter_max = 0, hessian_update = 0, hessian_strategy = "default", emergency = -3))
    @test (o.iter_max, o.hessian_update, o.hessian_strategy, o.emergency) == (1, 1, :full, 3.0)
    @test_throws ArgumentError M.vb_options((emergency = 0,))
    @test_throws ArgumentError M.vb_options((strategy = :both,))
    df = DataFrame(y = randn(Xoshiro(1), 10), x = 1:10)
    gaussian = compile(StatsModels.@formula(y ~ 1 + x), df; family = Normal()).model
    @test !M.vb_enabled(M.vb_options(true), gaussian, INLACompat())
    @test M.vb_enabled(M.vb_options(true), gaussian, ExactNumerics())
    @test !M.vb_enabled(M.vb_options(nothing), gaussian, ExactNumerics())
end

# GCPO with the VB correction of the variances (compat_gcpo_vb_variance.R):
# R-INLA computes it from the corrected Gaussian approximations, expanding the
# likelihoods at the mode (fix/084-vb-variance-gcpo-at-vb-mean). GCPO with single-observation groups is
# R-INLA's bit for bit, and with R-INLA's level-set groups to rounding (their
# covariances are CHOLMOD's); CPO is R-INLA's bit for bit.
@testset "GCPO with R-INLA's VB variance correction" begin
    M = IntegratedNestedLaplaceApproximation
    g = load_golden("compat_gcpo_vb_variance")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    compiled = compile(StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:g, IID()), RandomTerm(:t, RW1())],
                       family = Poisson(), E = :E, numerics = INLACompat())
    model = compiled.model
    tp = M.theta_posterior(model; numerics = INLACompat(), design = GridDesign(), cmin = 0)
    r = M.inla_result(compiled, tp; vb = :variance, cpo = true)
    for case in (:single, :groups)
        o = g.output[case]
        @test criteria_match(r.cpo.cpo, gvec(o.cpo[:cpo]); what = "CPO")
        groups = [Int.(gvec(o.gcpo.groups[i].idx)) for i in eachindex(r.cpo.cpo)]
        gcpo = M.model_gcpo(model, tp, r.latent, case === :single ? GCPOOptions() :
                                                GCPOOptions(num_level_sets = 3, groups = groups))
        @test [x.idx for x in gcpo.groups] == groups
        for k in (:gcpo, :pit, :kld, :mean, :sd)
            ours, theirs = Float64.(getproperty(gcpo, k)), gvec(o.gcpo[k])
            if standalone_run()
                @test criteria_match(ours, theirs; what = "GCPO $k")
            else
                case === :single ? (@test ours == theirs) : (@test ours ≈ theirs rtol = 1e-12)
            end
        end
    end
end
