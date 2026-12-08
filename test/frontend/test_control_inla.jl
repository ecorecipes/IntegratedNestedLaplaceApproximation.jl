# R-INLA's control.inla (test/reference/R/compat_control_inla.R): the options
# of its optimiser (the parallel line search among them), Newton iterations,
# hyperparameter marginals, CPO and GMRFLib, and its diagonal, at values
# other than R-INLA's defaults, on poisson_iid_rw1's model and data,
# inla.rerun, and b.strategy on a Student-t model with outliers. Each fit is
# R-INLA's (deterministic runs) to the last bit.
using IntegratedNestedLaplaceApproximation: ControlINLA, GaussianINLADensity, theta_posterior
using DataFrames: DataFrame
using Distributions: TDist
@isdefined(rinla_cmin) || include(joinpath(@__DIR__, "..", "rinla_bugs.jl"))

# A golden's control.inla as control_inla: R's names with `_` for `.` (and
# its non-finite numbers, which the goldens write as strings).
control_value(v) = v isa AbstractString && v in ("Inf", "-Inf", "NaN") ? gnum(v) : v
golden_control(ci) =
    NamedTuple(Symbol(replace(String(k), "." => "_")) => control_value(only(v)) for (k, v) in pairs(ci))

function control_inla_fit(d; numerics = INLACompat(), kwargs...)
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    return inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, numerics,
                cmin = 0, dic = true, waic = true, cpo = true, kwargs...)
end

# Without the companion (the standalone run) within the tolerances of
# test_bit_for_bit and STANDALONE_STAGE, or those of the fit `name`
# (STANDALONE_FLAT, STANDALONE_SKIP); R-INLA's optimiser's basis is compared
# with the companion only.
function test_control_inla_fit(r, o; correction = 0.0, name = "")
    test_bit_for_bit(r, o; correction, name)
    tp = r.theta
    t = merge(STANDALONE_STAGE, standalone_tolerances(name))
    skip = standalone_skip(name)
    test_theta_mode(tp.mode; Σ = gmatrix(o.misc.cov_intern),
                    σ = (gvec(o.misc.stdev_corr_positive), gvec(o.misc.stdev_corr_negative)),
                    V = gmatrix(o.misc.cov_intern_eigenvectors), t, skip)
    directions = get(o, :opt_directions, get(o.misc, :opt_directions, nothing))
    TEST_GPL && @test directions === nothing ? tp.opt_directions === nothing : tp.opt_directions == gmatrix(directions)
    numbers(x) = Float64[ismissing(v) ? NaN : v for v in vcat(x)]
    golden(part, k) = gvec(o[part][Symbol(replace(String(k), "_" => "."))])
    for (part, keys) in ((:dic, (:dic, :p_eff, :mean_deviance, :deviance_mean, :local_dic, :local_p_eff)),
                         (:waic, (:waic, :p_eff, :local_waic, :local_p_eff)))
        ours = reduce(vcat, numbers(getproperty(getproperty(r, part), k)) for k in keys)
        @test parity_close(ours, reduce(vcat, golden(part, k) for k in keys); tol = t.deviance,
                           what = uppercase(String(part))) skip = skip
    end
    @test all(criteria_match(getproperty(r.cpo, k), golden(:cpo, k); what = "CPO $k", t)
              for k in (:cpo, :failure, :pit)) skip = skip
end

@testset "control_inla is R-INLA's control.inla ($name)" for name in
        ("plain", "smart", "hessian", "marginals", "newton", "stencil7", "expert", "diagonal", "parallel")
    g = load_golden("compat_control_inla_" * name)
    r = control_inla_fit(g.inputs.data; control_inla = golden_control(g.inputs.control_inla))
    test_control_inla_fit(r, g.output; name = "control_inla_" * name)
    name == "marginals" && @test all(d -> d isa GaussianINLADensity, r.theta.marginals)
end

# control.inla's diagonal with control.vb's variance strategy, whose
# corrected precisions keep the diagonal.
@testset "control_inla's diagonal with the VB correction of the variances" begin
    g = load_golden("compat_control_inla_diagonal_vb")
    ci = g.inputs.control_inla
    r = control_inla_fit(g.inputs.data; control_inla = (diagonal = only(ci.diagonal),),
                         vb = (strategy = Symbol(only(ci[Symbol("control.vb")].strategy)),))
    test_control_inla_fit(r, g.output; name = "control_inla_diagonal_vb")
end

@testset "refit is R-INLA's inla.rerun" begin
    g = load_golden("compat_control_inla_rerun")
    fit = control_inla_fit(g.inputs.data)
    # (R-INLA's mode and optimiser's basis, with the companion only)
    TEST_GPL && @test fit.theta.best_θ == gvec(g.inputs.mode_theta)
    TEST_GPL && @test fit.theta.opt_directions == gmatrix(g.inputs.opt_directions)
    test_control_inla_fit(refit(fit), g.output; name = "control_inla_rerun")
    # Under ExactNumerics R-INLA's tighter settings, which its optimiser does
    # not read, are not added, so the refit warns of the user's own only.
    exact = control_inla_fit(g.inputs.data; numerics = ExactNumerics())
    again = @test_logs refit(exact)
    @test again.theta.best_θ ≈ exact.theta.best_θ rtol = 1e-6
    own = @test_logs (:warn, r"control_inla: h only set R-INLA's algorithm") control_inla_fit(g.inputs.data;
                                                                                        numerics = ExactNumerics(),
                                                                                        control_inla = (h = 0.01,))
    @test_logs (:warn, r"control_inla: h only set R-INLA's algorithm") refit(own)
end

# Newton tolerances below the rounding floor (test/reference/R/compat_newton_floor.R): R-INLA with the fixes
# (fix/134) stops the iterations at the floor, where official R-INLA keeps its trust region's damped
# approximation. poisson_iid_rw1's model with tolerance_step 1e-14 and 1e-16, and refit (inla.rerun's 1e-10) of
# a linear trend and an rw2 on the same times, whose steps settle at about 1e-9: R-INLA's fits bit for bit, with
# no recovery.
@testset "Newton tolerances below the rounding floor" begin
    g = load_golden("compat_newton_floor")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
    for (ts, o) in zip(gvec(g.inputs.tolerance_step), (g.output.tolerance_1e14, g.output.tolerance_1e16))
        r = @test_logs inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E,
                            numerics = INLACompat(), cmin = 0, control_inla = (tolerance_step = ts,))
        test_bit_for_bit(r, o; name = "newton_floor_$(ts)")
    end
    trend = DataFrame(y = gvec(g.inputs.trend.y), z = gvec(g.inputs.trend.z), t = Int.(gvec(g.inputs.trend.t)))
    fit = inla(@inlaformula(y ~ 1 + z + f(t, RW2())), trend; family = Poisson(), numerics = INLACompat(), cmin = 0)
    TEST_GPL && @test fit.theta.best_θ == gvec(g.inputs.mode_theta)
    test_bit_for_bit(fit, g.output.fit; name = "newton_floor_fit")
    rerun = @test_logs refit(fit)
    test_bit_for_bit(rerun, g.output.rerun; name = "newton_floor_rerun")
end

# The Student-t model with outliers of compat_control_inla_bstrategy and _cmin_inf.
function student_t_fit(d; numerics = INLACompat(), kwargs...)
    df = DataFrame(y = gvec(d.y), x = gvec(d.x), t = Int.(gvec(d.t)))
    return inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = TDist, numerics, dic = true, waic = true,
                cpo = true, kwargs...)
end

@testset "control_inla's b_strategy is R-INLA's b.strategy" begin
    g = load_golden("compat_control_inla_bstrategy")
    test_control_inla_fit(student_t_fit(g.inputs.data; cmin = 0, control_inla = golden_control(g.inputs.control_inla)),
                          g.output; name = "control_inla_bstrategy")
end

# Where an expansion's curvature is not positive, R-INLA takes the finite
# differences again with larger steps, then clamps the curvature at ε.
@testset "cmin = Inf is R-INLA's adaptive finite differences" begin
    g = load_golden("compat_control_inla_cmin_inf")
    r = student_t_fit(g.inputs.data; control_inla = golden_control(g.inputs.control_inla))
    test_control_inla_fit(r, g.output; name = "control_inla_cmin_inf")
    @test_throws ArgumentError student_t_fit(g.inputs.data; numerics = ExactNumerics(), cmin = Inf)
end

# R-INLA's default cmin = -Inf, which the official macOS build reads as Inf
# (rinla_cmin). The package, R-INLA with the fixes and R-INLA on Linux expand
# at -Inf without the adaptive steps (fix/054-cmin-inf-platform-dependent),
# and R-INLA with the fixes bounds the curvature where a Newton step's
# precision is not positive definite (fix/125-unbounded-curvature-newton-abort;
# below). So this golden is, on purpose, the official program's (the only
# one; test/rinla_bugs.jl), and the θ stage takes that program's cmin and its
# step of the likelihoods' finite differences (rinla_control;
# fix/136-likelihood-derivative-step-rounding-noise). It is compared up to the
# θ mode: the optimiser's path to it, its basis and the Hessian, along which
# every Newton iteration expands at cmin. After the mode the fixes of the
# skewness correction (fix/123-skewness-correction-stale-start) and of the VB
# correction of the mean (fix/122-vb-mean-correction-units) change the
# package's arithmetic from the official program's. At one θ of the path the
# trust region ends early and the undamped iterations fail there, so the
# damped approximation is kept, as the official program keeps it, but with a
# warning (fix/125-unbounded-curvature-newton-abort).
@testset "cmin = -Inf: R-INLA's macOS build expands as at Inf (rinla_cmin)" begin
    g = load_golden("compat_control_inla_cmin_default")
    o = g.output
    d = g.inputs.data
    parts = IntegratedNestedLaplaceApproximation.rinla_model(@inlaformula(y ~ 1 + x + f(t, RW1())),
                                                              DataFrame(y = gvec(d.y), x = gvec(d.x), t = Int.(gvec(d.t)));
                                                              offset = nothing, control_predictor = (;))
    model = compile(parts.formula, parts.data; random = parts.random, family = TDist, offset = parts.offset,
                    numerics = INLACompat()).model
    stage() = theta_posterior(model; numerics = INLACompat(), cmin = rinla_cmin(-Inf), control = rinla_control())
    tp = TEST_GPL ? (@test_logs (:warn, r"converged only for a damped precision") match_mode = :any stage()) : stage()
    t = merge(STANDALONE_STAGE, standalone_tolerances("control_inla_cmin_default"))
    test_theta_mode(tp.mode; θ = gvec(o.mode.theta), Σ = gmatrix(o.misc.cov_intern),
                    V = gmatrix(o.misc.cov_intern_eigenvectors), t, skip = standalone_skip("control_inla_cmin_default"))
    TEST_GPL && @test tp.opt_directions == gmatrix(o.opt_directions)
end

# R-INLA with the fixes at cmin = -Inf: where the precision of a Newton step
# is not positive definite (the official program aborts), the step bounds
# the curvature at 0 and is halved until the log density rises
# (fix/125-unbounded-curvature-newton-abort): the Student-t model with
# outliers, and a regression whose first step from R-INLA's initial values
# is halved 11 times.
@testset "cmin = -Inf is R-INLA's with the fixes: bounded Newton steps" begin
    g = load_golden("compat_control_inla_cmin_nobound")
    r = student_t_fit(g.inputs.data; cmin = -Inf)
    test_control_inla_fit(r, g.output; name = "control_inla_cmin_nobound")
    @test r.theta.best_θ != gvec(load_golden("compat_control_inla_cmin_default").output.mode.theta)
    g = load_golden("compat_control_inla_cmin_nobound_lm")
    d = g.inputs.data
    r = inla(@inlaformula(y ~ 1 + x), DataFrame(y = gvec(d.y), x = gvec(d.x)); family = TDist,
             numerics = INLACompat(), cmin = -Inf, dic = true, waic = true, cpo = true)
    test_control_inla_fit(r, g.output; name = "control_inla_cmin_nobound_lm")
end

# compat_group_rw2diid's model without the stupid search: the stencil once,
# and the mode moved to its best point.
@testset "control_inla's stupid_search = false is R-INLA's" begin
    g = load_golden("compat_control_inla_nostupid")
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), g = Int.(gvec(d.g)), r = Int.(gvec(d.r)), node = Int.(gvec(d.node)))
    rw2diid = RW2DIID(gint(g.inputs.nrow), gint(g.inputs.ncol))
    r = inla(@inlaformula(y ~ 1 + f(node, rw2diid; group = g, replicate = r)), df;
             family = Poisson(), numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true,
             control_inla = golden_control(g.inputs.control_inla))
    test_control_inla_fit(r, g.output; name = "control_inla_nostupid",
                          correction = IntegratedNestedLaplaceApproximation.compat_constant_correction(r.compiled.model,
                                                                                                       INLACompat()))
end

@testset "control_inla's options and numerics" begin
    d = load_golden("compat_control_inla_plain").inputs.data
    @test_throws ArgumentError ControlINLA((tolerence = 0.001,), INLACompat())
    @test_throws ArgumentError ControlINLA((interpolator = "gridsum",), INLACompat())
    @test_throws ArgumentError ControlINLA((interpolator = "spline",), INLACompat())
    @test_throws ArgumentError ControlINLA((numint_maxfeval = -1,), INLACompat())
    c = ControlINLA((interpolator = "weighted.distance", numint_maxfeval = 500, numint_relerr = 0.00123456789),
                    INLACompat())
    @test (c.interpolator, c.numint_maxfeval, c.numint_relerr, c.numint_abserr) ==
          (:weighted_distance, 500, 0.001234568, 1e-6)
    @test_throws ArgumentError ControlINLA((int_strategy = "ccd",), INLACompat())
    # R writes the numbers with 7 significant digits.
    c = ControlINLA((h = 0.00123456789, tolerance = 0.00123456789, stencil = 9), INLACompat())
    @test (c.h, c.tolerance_g, c.tolerance_f, c.stencil) == (0.001234568, 0.001234568, 0.0004938272, 5)
    c = @test_logs (:warn, r"h only set R-INLA's algorithm") ControlINLA((h = 0.00123456789,), ExactNumerics())
    @test c.h == 0.00123456789
    @test_throws ArgumentError IntegratedNestedLaplaceApproximation.fit_control((cmin = 0.0,), 0.5, INLACompat())
    # diagonal is written with 7 digits and must not be negative; it applies
    # under ExactNumerics too, the parallel line search does not.
    @test_throws ArgumentError ControlINLA((diagonal = -1.0,), INLACompat())
    c = ControlINLA((diagonal = 0.123456789, parallel_linesearch = true), INLACompat())
    @test (c.diagonal, c.parallel_linesearch) == (0.1234568, true)
    c = @test_logs (:warn, r"parallel_linesearch only set R-INLA's algorithm") ControlINLA((parallel_linesearch = true,
                                                                                         diagonal = 0.5), ExactNumerics())
    @test c.diagonal == 0.5
    # Under ExactNumerics the options of R-INLA's algorithm do not apply; the
    # hyperparameters' marginals do.
    r = @test_logs (:warn, r"h, stencil only set R-INLA's algorithm") control_inla_fit(d; numerics = ExactNumerics(),
        control_inla = (h = 0.001, stencil = 7, interpolator = "gaussian"))
    @test all(d -> d isa GaussianINLADensity, r.theta.marginals)
end

# R-INLA's safe mode (test/reference/R/compat_safe.R): a zero-inflated Poisson whose zero probability depends on a
# covariate in tens, whose first fit has a Hessian that R-INLA made diagonal for its negative eigenvalues, and
# which R-INLA's default safe = TRUE runs again from its mode (inla.rerun). (Where R-INLA's optimiser ends, and so
# whether the Hessian there is made diagonal: GSL's BFGS, with the companion only.)
TEST_GPL && @testset "safe: R-INLA's rerun of a fit whose Hessian it made diagonal" begin
    off, on = load_golden("compat_safe_off"), load_golden("compat_safe_rerun")
    d = off.inputs.data
    df = DataFrame(Y = mdata(Int.(gvec(d.art)), 1, gvec(d.ment)), fem = gvec(d.fem), mar = gvec(d.mar),
                   kid5 = gvec(d.kid5), phd = gvec(d.phd), ment = gvec(d.ment))
    family = Likelihood(Inflated(Poisson()); covariates = 2, beta1 = GaussianPrior(0, 0.1), beta2 = GaussianPrior(0, 0.1))
    fit(safe) = inla(@inlaformula(Y ~ 1 + fem + mar + kid5 + phd + ment), df; family, numerics = INLACompat(), cmin = 0,
                     dic = true, waic = true, cpo = true, safe)
    first = fit(false)
    test_control_inla_fit(first, off.output; name = "safe_off")
    @test IntegratedNestedLaplaceApproximation.diagonal_hessian(first)
    rerun = fit(true)
    test_control_inla_fit(rerun, on.output; name = "safe_rerun")
    @test !IntegratedNestedLaplaceApproximation.diagonal_hessian(rerun)
end
