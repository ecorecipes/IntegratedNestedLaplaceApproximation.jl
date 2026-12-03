# R-INLA's control.mode (test/reference/R/control_mode.R) on poisson_iid_rw1's
# model and data: the mode search from a given θ (with or without the latent
# field), θ taken as the mode (restart = FALSE), a previous fit's mode, and
# the hyperparameters fixed. Each fit is R-INLA's (deterministic runs) to the
# last bit.
using IntegratedNestedLaplaceApproximation: theta_mode_at, summary_table, theta_names, ThetaPosterior
using DataFrames: DataFrame, nrow

function control_mode_fit(d; kwargs...)
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    return inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E,
                numerics = INLACompat(), cmin = 0, kwargs...)
end

same_numbers(ours, golden) = Float64[ismissing(v) ? NaN : v for v in vcat(ours)] == gvec(golden)
# Deviances (DIC, WAIC) as parity checks: absolute (STANDALONE_STAGE.deviance)
# without the companion.
close_numbers(ours, golden, what) =
    parity_close(Float64[ismissing(v) ? NaN : v for v in vcat(ours)], gvec(golden); tol = STANDALONE_STAGE.deviance, what)

@testset "control_mode is R-INLA's control.mode ($name)" for name in
        ("restart", "theta", "norestart", "fixed", "result", "norestart_nocriteria")
    g = load_golden("control_mode_" * name)
    i, o = g.inputs, g.output
    criteria = name == "norestart_nocriteria" ? (;) : (dic = true, waic = true, cpo = true)
    θ = gvec(i.theta)
    control = if get(i, :result, [false]) == [true]
        (result = control_mode_fit(i.data; criteria...), restart = false)
    elseif get(i, :x, nothing) === nothing
        (theta = θ, restart = only(i.restart), fixed = only(get(i, :fixed, [false])))
    else
        (theta = θ, x = gvec(i.x), restart = only(i.restart))
    end
    r = control_mode_fit(i.data; control_mode = control, criteria...)
    tp = r.theta
    # R-INLA's mode: the best θ evaluated (a design point without restart)
    # and the latent mode before the design.
    st = STANDALONE_STAGE
    sd = name == "fixed" ? 1.0 : sqrt.(diag(gmatrix(o.misc.cov_intern)))
    @test parity_close(tp.best_θ, gvec(o.mode.theta); tol = st.theta, scale = sd, what = "best θ")
    x = gvec(o.mode.x)
    @test parity_match(tp.latent_mode, x[(end - length(tp.latent_mode) + 1):end]; rtol = st.latent, atol = st.latent,
                       what = "latent mode")
    if name == "fixed"
        @test isempty(tp.mode.θ) && nrow(r.summary_hyperpar) == 0
    else
        test_theta_mode(tp.mode; Σ = gmatrix(o.misc.cov_intern),
                        σ = (gvec(o.misc.stdev_corr_positive), gvec(o.misc.stdev_corr_negative)),
                        V = gmatrix(o.misc.cov_intern_eigenvectors))
        # (the hyperparameter marginals at the design's centre also with the
        # DIC, as R-INLA with the fixes computes them, fix/042-hyperpar-marginals-depend-on-dic)
        hyperpar, internal = r.summary_hyperpar, r.internal_summary_hyperpar
        hyper(ours, golden) = same_table(ours, golden; standalone = st.hyper, what = "hyperparameters")
        @test hyper(hyperpar, o.summary_hyperpar) && hyper(internal, o.internal_summary_hyperpar)
    end
    same(ours, golden) = same_table(ours, golden; standalone = st.summary, what = "summary")
    @test same(r.summary_fixed, o.summary_fixed)
    @test same(r.summary_random["g"], o.summary_random.g) && same(r.summary_random["t"], o.summary_random.t)
    @test same(r.summary_linear_predictor, o.summary_linear_predictor)
    @test same(r.summary_fitted_values, o.summary_fitted_values)
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
    if !isempty(criteria)
        @test all(close_numbers(getproperty(r.dic, k), o.dic[Symbol(replace(String(k), "_" => "."))], "DIC $k")
                  for k in (:dic, :p_eff, :mean_deviance, :deviance_mean, :local_dic, :local_p_eff))
        @test all(close_numbers(getproperty(r.waic, k), o.waic[Symbol(replace(String(k), "_" => "."))], "WAIC $k")
                  for k in (:waic, :p_eff, :local_waic, :local_p_eff))
        @test criteria_match(r.cpo.cpo, gvec(o.cpo[:cpo]); what = "CPO") &&
              criteria_match(r.cpo.failure, gvec(o.cpo[:failure]); what = "failure")
        # PIT values go through GSL's Poisson distribution function, whose
        # exponentials are Apple's in R-INLA (an ulp off Julia's in about 1%).
        ulps(a, b) = abs(reinterpret(Int64, a) - reinterpret(Int64, b))
        @test standalone_run() ? criteria_match(r.cpo.pit, gvec(o.cpo[:pit])) :
              maximum(ulps.(Float64.(r.cpo.pit), gvec(o.cpo[:pit]))) <= (name == "fixed" ? 4 : 0)
    end
end

# Without restart, R-INLA evaluates θ, its Hessian's stencil there (without
# the stupid search) and the skewness points around the best point so far,
# then the design around the best point after those; every improvement on the
# way is in its trace, the design's included.
# (R-INLA's optimiser's path: GSL's BFGS, with the companion only.)
TEST_GPL && @testset "control_mode without restart follows R-INLA's evaluations" begin
    g = load_golden("control_mode_norestart")
    trace = g.output.misc.opt_trace
    model = control_mode_fit(g.inputs.data).compiled.model
    mode, lp = theta_mode_at(model, gvec(g.inputs.theta), INLACompat(); cmin = 0)
    IntegratedNestedLaplaceApproximation.theta_posterior(lp, mode; design = GridDesign())
    @test [t.evaluation for t in lp.trace] == Int.(gvec(trace.nfunc))
    @test [t.f for t in lp.trace] == gvec(trace.f)
    @test permutedims(reduce(hcat, [t.θ for t in lp.trace])) == gmatrix(trace.theta)
    @test lp.evaluations == gscalar(g.output.misc.nfunc)
end

@testset "control_mode's options" begin
    d = load_golden("control_mode_theta").inputs.data
    @test_throws ArgumentError control_mode_fit(d; control_mode = (theta = [1.0, 3.0], start = true))
    @test_throws ArgumentError control_mode_fit(d; control_mode = (restart = true,))
    @test_throws DimensionMismatch control_mode_fit(d; control_mode = (theta = [1.0],))
    @test_throws DimensionMismatch control_mode_fit(d; control_mode = (theta = [1.0, 3.0], x = zeros(3)))
    # R-INLA's mode$x (the linear predictor, then the latent field) and the
    # latent field alone give the same fit; non-finite values count as 0.
    r0 = control_mode_fit(d)
    x, θ = r0.theta.latent_mode, r0.theta.best_θ
    predictor = fill(NaN, IntegratedNestedLaplaceApproximation.npredictor(r0.compiled.model))
    @test control_mode_fit(d; control_mode = (theta = θ, x = [predictor; x])).theta.best_θ ==
          control_mode_fit(d; control_mode = (theta = θ, x = x)).theta.best_θ
    @test control_mode_fit(d; control_mode = (theta = [NaN, 3.0], restart = false)).theta.mode.θ ==
          control_mode_fit(d; control_mode = (theta = [0.0, 3.0], restart = false)).theta.mode.θ
end

# A model without hyperparameters (compat_control_mode_x.R): R-INLA reads
# control.mode's x only along with a θ, and computes no initial values when x
# is given, so its Newton iterations start from zeros (r-inla/079), as
# INLACompat's do (rinla_newton_start). The fits are R-INLA's bit for bit,
# with the Newton iterations of its log.
@testset "control_mode's x without hyperparameters" begin
    g = load_golden("compat_control_mode_x")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x))
    fit(control_mode) = inla(@inlaformula(y ~ 1 + x), df; family = Poisson(), numerics = INLACompat(), cmin = 0,
                             control_mode)
    for (case, r) in (("default", fit(nothing)), ("x", fit((x = gvec(g.inputs.x),))))
        o = g.output[Symbol(case)]
        @test only(r.theta.configurations).laplace.iterations == length(gvec(o.newton.iteration))
        test_bit_for_bit(r, o)
    end
end

# A model with hyperparameters (compat_control_mode_x_hyper.R): without a θ,
# R-INLA does not use x and computes no initial values, so its fit is that
# with compute.initial.values = FALSE; INLACompat says so and follows it bit
# for bit. ExactNumerics starts its first Newton iterations at x, at the
# initial θ, which changes only their path.
@testset "control_mode's x without θ, with hyperparameters" begin
    g = load_golden("compat_control_mode_x_hyper")
    x = gvec(g.inputs.x)
    r = @test_logs (:warn, r"not used") match_mode = :any control_mode_fit(g.inputs.data; control_mode = (x = x,))
    test_bit_for_bit(r, g.output)
    exact(; kwargs...) = control_mode_fit(g.inputs.data; numerics = ExactNumerics(), kwargs...)
    from_x = @test_logs min_level = Base.CoreLogging.Warn exact(control_mode = (x = x,))
    @test from_x.summary_hyperpar.mean ≈ exact().summary_hyperpar.mean rtol = 1e-6
    @test_throws ArgumentError control_mode_fit(g.inputs.data; control_mode = (x = x, restart = false))
end
