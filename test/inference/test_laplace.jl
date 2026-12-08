using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock, laplace, ntheta,
    initial_theta, theta_names, component_theta, logdensity, LOG_NORMC_GAUSSIAN, ControlINLA
using Distributions: MvNormal, logpdf

@testset "Laplace is exact for a Gaussian model with proper priors" begin
    rng = Xoshiro(7)
    n = 30
    X = hcat(ones(n), randn(rng, n), randn(rng, n))
    y = X * [0.5, 1.0, -0.7] .+ 0.4 .* randn(rng, n)
    fixed = FixedEffects(["a", "b", "c"]; precision = [0.5, 0.2, 0.3], mean = [0.1, 0.0, -0.2])
    model = LatentGaussianModel(LatentTerm[], fixed, X, [ObservationBlock(Likelihood(Normal), 1:n, y)])
    @test ntheta(model) == 1 && initial_theta(model) == [4.0]
    @test only(theta_names(model)) == "Log precision for the Gaussian observations"
    @test only(theta_names(model; user = true)) == "Precision for the Gaussian observations"
    for θ in ([0.0], [1.7], [-0.5])
        r = laplace(model, θ)
        τ = exp(θ[1])
        Σy = Symmetric(X * Diagonal(1 ./ fixed.precision) * X' + I / τ)
        exact = logdensity(LogGamma(1.0, 5e-5), θ[1]) + logpdf(MvNormal(X * fixed.mean, Σy), y)
        @test r.log_posterior ≈ exact rtol = 1e-12
        Qpost = Diagonal(fixed.precision) + τ * X' * X
        @test r.mode ≈ Qpost \ (fixed.precision .* fixed.mean .+ τ * X' * y) rtol = 1e-12
        @test r.iterations == 1
    end
    # control.inla's diagonal d: a factor exp(-d|x|²/2) of the joint density,
    # (2π/d)^{3/2} N(x; 0, I/d), its precision on the posterior's diagonal.
    d = 0.3
    for θ in ([0.0], [1.7])
        r = laplace(model, θ; control = ControlINLA(diagonal = d))
        τ = exp(θ[1])
        λ = fixed.precision .+ d
        m = fixed.precision .* fixed.mean ./ λ
        exact = logdensity(LogGamma(1.0, 5e-5), θ[1]) + 3 / 2 * log(2π / d) +
                logpdf(MvNormal(zeros(3), Diagonal(1 ./ fixed.precision .+ 1 / d)), fixed.mean) +
                logpdf(MvNormal(X * m, Symmetric(X * Diagonal(1 ./ λ) * X' + I / τ)), y)
        @test r.log_posterior ≈ exact rtol = 1e-12
        @test r.mode ≈ (Diagonal(λ) + τ * X' * X) \ (fixed.precision .* fixed.mean .+ τ * X' * y) rtol = 1e-12
    end
end

# R-INLA's expansion of Gaussian data about 0 loses the digits of log π̃ where
# the precision κ is large: its terms, about κ Σ y²/2 (1e15 here at e^25),
# cancel, and its constants come from three-point differences whose rounding
# it multiplies by η². R-INLA with the fixes, and INLACompat, take the log
# densities at the mode instead (fix/131-gaussian-data-large-precision-loses-digits).
# Data of about 30, iid effects of precision 1/4 observed with precision κ.
@testset "log π̃ of Gaussian data of a large precision is exact ($(nameof(typeof(numerics))))" for numerics in
        (INLACompat(), ExactNumerics())
    rng = Xoshiro(131)
    n = 40
    y = 30 .+ 2 .* randn(rng, n)
    model = LatentGaussianModel([LatentTerm("u", IID(n; precision = (initial = log(0.25), fixed = true)))],
                                FixedEffects(String[]), sparse(1.0I, n, n), [ObservationBlock(Likelihood(Normal), 1:n, y)])
    # log π(y | κ), y ~ N(0, (4 + 1/κ)I), in 256-bit arithmetic
    function exact(κ)
        setprecision(BigFloat, 256) do
            a = 4 + 1 / big(κ)
            Float64(-(n * log(2 * big(π) * a) + sum(abs2, big.(y)) / a) / 2)
        end
    end
    for θ in (10.0, 18.0, 25.0)
        r = laplace(model, [θ]; numerics)
        @test abs(r.log_posterior - (logdensity(LogGamma(1.0, 5e-5), θ) + exact(exp(θ)))) < 1e-8
    end
end

# The same in fits (gaussian_large_precision.R): iid effects and an intercept,
# observed with precision e^18, data of about 30 (the official program's log
# marginal likelihood is then off by about one per observation). With the iid
# precision fixed the marginal likelihood is exact, to the 7 digits that
# Model.ini holds of the hyperparameters, and ExactNumerics' to those given.
@testset "Gaussian data of a large precision: R-INLA's fits bit for bit ($name)" for name in ("fixed", "free")
    g = load_golden("gaussian_large_precision")
    i, o = g.inputs, g.output[Symbol(name)]
    y = gvec(i.y)
    iid = name == "fixed" ? IID(; precision = (initial = log(0.25), fixed = true)) : IID()
    family = Likelihood(Normal; precision = (initial = gscalar(i.log_prec), fixed = true))
    fit(numerics) = inla(@inlaformula(y ~ 1 + f(idx, iid)), DataFrame(y = y, idx = eachindex(y)); family, numerics,
                         cmin = 0, control_fixed = (prec_intercept = gscalar(i.prec_intercept),))
    r = fit(INLACompat())
    test_bit_for_bit(r, o; name = "gaussian_large_precision_" * name)
    if name == "fixed"
        @test abs(first(values(r.mlik)) - gscalar(o.exact_ini)) < 1e-6
        @test abs(first(values(fit(ExactNumerics()).mlik)) - gscalar(o.exact)) < 1e-6
    end
end

# R-INLA takes the likelihoods' curvatures from five-point differences, whose
# rounding of the negative binomial's terms (each about y|η|) made log π̃ of
# counts in the thousands vary between evaluations at the same θ with the
# official step of 1e-4; R-INLA with the fixes, and INLACompat, take 1e-3
# (fix/136-likelihood-derivative-step-rounding-noise; nbinomial_large_counts.R):
# at fixed θ from the mode and three starts 1e-9 to 3e-9 from it, and free.
@testset "Negative binomial counts in the thousands: R-INLA's fits bit for bit" begin
    g = load_golden("nbinomial_large_counts")
    i, o = g.inputs, g.output
    df = DataFrame(y = Int.(gvec(i.data[:y])), g = Int.(gvec(i.data[:g])))
    formula = @inlaformula(y ~ 1 + f(g, IID()))
    θ, x0 = gvec(i.theta), gvec(i.mode_x)
    at_theta(x) = inla(formula, df; family = NegativeBinomial(), numerics = INLACompat(), cmin = 0,
                       control_mode = x === nothing ? (theta = θ, fixed = true) : (theta = θ, x = x, fixed = true))
    test_bit_for_bit(at_theta(nothing), o.at_mode; name = "nbinomial_large_counts_at_mode")
    for (k, offset) in enumerate(gvec(i.offsets))
        r = at_theta(x0 .+ offset)
        start = o.starts[k]
        if standalone_run()
            @test within("mlik", maximum(abs.(collect(values(r.mlik)) .- gvec(start.mlik))), STANDALONE_FIT.mlik)
        else
            @test collect(values(r.mlik)) == gvec(start.mlik)
            @test same_table(r.summary_fixed, start.summary_fixed)
        end
    end
    free = inla(formula, df; family = NegativeBinomial(), numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(free, o.free; name = "nbinomial_large_counts_free")
    # ExactNumerics, with exact derivatives, agrees with that free fit: θ̂
    # 0.003 of its sds apart, the intercept's mean by 5e-5 sd and its sd by
    # 2e-4, the Gaussian approximation's log marginal likelihood by 3.4e-3
    # (R-INLA's integrated one is biased).
    exact = inla(formula, df; family = NegativeBinomial(), cmin = 0)
    d = exact.theta.mode.θ .- gvec(o.free.mode.theta)
    @test sqrt(d' * (gmatrix(o.free.misc.cov_intern) \ d)) < 0.02
    @test exact.mlik.gaussian ≈ gvec(o.free.mlik)[2] atol = 0.01
    sd = gvec(o.free.summary_fixed.data[:sd])
    @test all(abs.(exact.summary_fixed.mean .- gvec(o.free.summary_fixed.data[:mean])) .<= 1e-3 .* sd)
    @test all(abs.(exact.summary_fixed.sd .- sd) .<= 1e-3 .* sd)
end

@testset "Newton converges for Poisson data with a constrained rw1" begin
    rng = Xoshiro(3)
    n = 25
    t = 1:n
    yc = Float64.(rand(rng, 0:6, n))
    A = hcat(sparse(1.0I, n, n), ones(n))
    model = LatentGaussianModel([LatentTerm("t", RW1(t))], FixedEffects(["(Intercept)"]), A,
                                [ObservationBlock(Likelihood(Poisson), 1:n, yc)])
    r = laplace(model, [2.0])
    @test abs(sum(r.mode[1:n])) < 1e-9                        # sum-to-zero holds exactly
    # The gradient of the log posterior of x vanishes on the constraint set.
    η = A * r.mode
    grad = A' * (yc .- exp.(η)) .- r.prior_precision * r.mode
    P = I - ones(n + 1, 1) * [ones(1, n) 0] / n                 # projection along the constraint
    @test norm(grad[1:n] .- sum(grad[1:n]) / n) < 1e-7
    rc = laplace(model, [2.0]; numerics = INLACompat(), cmin = 0)
    @test rc.mode ≈ r.mode rtol = 1e-5
    @test rc.log_posterior ≈ r.log_posterior rtol = 1e-7
end

# Student-t errors are not log-concave: far from the data (the starting
# point 0, residuals of about 25) most curvatures are negative, and with
# cmin = -Inf the intercept's precision is too. The Newton steps then floor
# the curvature at zero and are halved until they go uphill (where the
# likelihood is convex, the floored step overshoots far), and the
# approximation is taken at the mode with the curvature. R-INLA's program
# aborts there; R-INLA with the fixes bounds the curvature so too
# (fix/125-unbounded-curvature-newton-abort), which INLACompat follows (bit for
# bit: test_control_inla.jl).
@testset "Newton reaches the mode of a Student-t regression with cmin = -Inf" begin
    rng = Xoshiro(12)
    n = 30
    x = randn(rng, n)
    y = 25 .+ 8 .* x .+ 3 .* randn(rng, n) ./ sqrt.(sum(abs2, randn(rng, n, 4); dims = 2) ./ 4)
    A = hcat(ones(n), x)
    model = LatentGaussianModel(LatentTerm[], FixedEffects(["(Intercept)", "x"]), A,
                                [ObservationBlock(Likelihood(TDist), 1:n, vec(y))])
    θ = initial_theta(model)
    r = laplace(model, θ; cmin = -Inf)
    @test r.mode[1] ≈ 25 atol = 3
    floored = laplace(model, θ; cmin = 0)
    @test r.mode ≈ floored.mode rtol = 1e-5                   # the same mode, ...
    @test r.log_posterior - floored.log_posterior > 1e-3      # ... one observation's curvature negative there
    rc = laplace(model, θ; numerics = INLACompat(), cmin = -Inf)
    @test rc.mode ≈ r.mode rtol = 1e-4
    @test rc.log_posterior ≈ r.log_posterior rtol = 1e-6
end

# R-INLA's program warns at each θ where it keeps a damped approximation
# (fix/125-unbounded-curvature-newton-abort); a fit, and one inside it, says so
# once, and a Laplace approximation outside a fit each time.
@testset "The damped approximation's warning, once per fit" begin
    INLA = IntegratedNestedLaplaceApproximation
    warnings(f) = count(l -> l.level == Base.CoreLogging.Warn, first(Test.collect_test_logs(f)))
    twice() = (INLA.warn_damped_newton([1.0]); INLA.warn_damped_newton([2.0]))
    @test warnings(() -> INLA.with_fit_numerics(twice, ExactNumerics())) == 1
    @test warnings(() -> INLA.with_fit_numerics(() -> (INLA.with_fit_numerics(twice, ExactNumerics()); twice()),
                                                ExactNumerics())) == 1
    @test warnings(twice) == 2
end

# From a start far from the data (residuals of about 50, where every
# Student-t observation is in its convex tail) Newton's method meets a
# singular or indefinite precision. ExactNumerics then takes damped steps
# centred on the current point, only uphill, until Newton's method converges:
# to the mode it reaches from near the data. (It took R-INLA's trust region
# before, whose damping pulls towards zero, and stopped near zero.)
@testset "ExactNumerics recovers Newton's method from a start far from the data" begin
    rng = Xoshiro(11)
    n = 30
    x = randn(rng, n)
    y = 50 .+ 2 .* x .+ 3 .* randn(rng, n) ./ sqrt.(sum(abs2, randn(rng, n, 4); dims = 2) ./ 4)
    model = LatentGaussianModel(LatentTerm[], FixedEffects(["(Intercept)", "x"]), hcat(ones(n), x),
                                [ObservationBlock(Likelihood(TDist), 1:n, vec(y))])
    for θ in ([0.0, 0.0], [0.0, 1.0], initial_theta(model)), cmin in (0.0, -Inf)
        far = laplace(model, θ; cmin)
        near = laplace(model, θ; cmin, x0 = [50.0, 2.0])
        @test far.mode ≈ near.mode rtol = 1e-6
        @test far.log_posterior ≈ near.log_posterior atol = 1e-6
    end
end

# ExactNumerics' Newton iterations stop at the rounding floor (rounding_floor)
# where their steps no longer shrink, below 10⁻⁷(1 + ‖x‖∞): relative, so that
# a large x stops at its noise too (before, it could not); and a linear
# convergence goes on until what remains of it is below the floor (before, it
# stopped at the first step below 10⁻⁷ that did not halve).
@testset "ExactNumerics' rounding floor" begin
    stops(err, previous, xmax) = IntegratedNestedLaplaceApproximation.rounding_floor(ExactNumerics(), err, previous, xmax)
    @test stops(6.8e-9, 5.5e-9, 3.0)                # noise
    @test stops(2e-6, 1.5e-6, 100.0)                # the noise of a large x
    @test !stops(9e-8, 1e-7, 0.0)                   # linear, by 0.9: 8e-7 still to go
    @test stops(9e-9, 1e-8, 0.0)                    # ... 8e-8 to go
    @test !stops(0.1, 0.05, 0.0) && !stops(5e-8, Inf, 0.0)
end

@testset "INLACompat evaluates as R-INLA's build does" begin
    INLA = IntegratedNestedLaplaceApproximation
    # libamath's exp, log and expm1 (Arm Optimized Routines), with which
    # R-INLA is linked: values at which they differ from Julia's by one ulp.
    for (x, y) in [(-27.9219, 7.476062195564385e-13), (-21.5649, 4.310056141670528e-10), (-1.96781, 0.13976260139893956),
                   (5.13519, 169.89659716170436), (-14.2372, 6.559377144466392e-7), (5.45083, 232.9514353811016)]
        @test INLA.amath_exp(x) === y && exp(x) !== y
    end
    for (x, y) in [(1.77069, 0.5713693011300413), (0.000184462, -8.59806707775641), (0.936148, -0.0659816953460209),
                   (0.523569, -0.6470864521994891), (4.6647e-6, -12.27548703441453), (18.4559, 2.915384102564619)]
        @test INLA.amath_log(x) === y
    end
    for (x, y) in [(0.15153, 0.1636132096823453), (-2.14938, -0.8834435996558007), (2.23983, 8.391734556849862),
                   (-1.89802, -0.8501349415332992), (3.0621, 20.372392092267077), (-2.39564, -0.9088856529237307)]
        @test INLA.amath_expm1(x) === y && expm1(x) !== y
    end
    @test INLA.amath_expm1(1e-17) === 1e-17 && INLA.amath_expm1(-709.0) === -1.0 && INLA.amath_expm1(710.0) === Inf
    @test INLA.amath_exp(0.0) === 1.0 && INLA.amath_exp(-Inf) === 0.0 && INLA.amath_exp(710.0) === Inf
    @test INLA.amath_log(1.0) === 0.0 && INLA.amath_log(0.0) === -Inf && isnan(INLA.amath_log(-1.0))
    # libamath's pow, where Julia's ^ differs by one ulp, and special values.
    for (x, y, z) in [(2.06133, -1.59051, 0.3164792361838329), (0.167538, -1.57457, 16.66049417824787),
                      (0.517289, -0.199559, 1.1405835604544745), (0.0268067, 0.0389342, 0.8685701748735168),
                      (0.828314, 0.146296, 0.972819474477915), (95.9988, 1.43174, 688.793821269081)]
        @test INLA.amath_pow(x, y) === z && x^y !== z
    end
    @test INLA.amath_pow(1.0, NaN) === 1.0 && INLA.amath_pow(NaN, 0.0) === 1.0 && INLA.amath_pow(0.0, -1.0) === Inf
    @test INLA.amath_pow(-2.0, 3.0) === -8.0 && isnan(INLA.amath_pow(-2.0, 0.5)) && INLA.amath_pow(1e300, 2.0) === Inf
    @test INLA.amath_pow(1e-300, 2.0) === 0.0 && INLA.amath_pow(2.0, 1e-70) === 1.0
    # libamath's erf, where SpecialFunctions' differs, and special values.
    for (x, y) in [(0.1, 0.11246291601828491), (-0.3, -0.3286267594591274), (2.6, 0.9997639655834707),
                   (-2.914523512778238, -0.9999624009043749), (-0.7408838878198648, -0.7052545102847704),
                   (0.9699552064039484, 0.8298505659840764)]
        @test INLA.amath_erf(x) === y && INLA.erf(x) !== y
    end
    @test INLA.amath_erf(0.0) === 0.0 && INLA.amath_erf(-0.0) === -0.0 && INLA.amath_erf(6.0) === 1.0
    @test INLA.amath_erf(-Inf) === -1.0 && isnan(INLA.amath_erf(NaN)) && INLA.amath_erf(1e-310) === fma(0x1.06eba8214db69p-3, 1e-310, 1e-310)
    @test maximum(x -> abs(INLA.amath_erf(x) - INLA.erf(x)) / eps(INLA.erf(x)), -6:0.001:6) <= 2.5
    # R-INLA's log y! for counts: the running sum of the logs.
    @test INLA.inla_lnfact(0) == 0.0 && INLA.inla_lnfact(1) == 0.0
    @test INLA.inla_lnfact(30) === foldl((s, k) -> s + INLA.amath_log(Float64(k)), 2:30; init = 0.0)
    @test INLA.inla_lnfact(30) ≈ sum(log, 2:30) rtol = 1e-14
    # GMRFLib_dsum: eight interleaved partial sums, the remainder first.
    x = [1.0e16, 1.0, 1.0, 1.0, -1.0e16, 1.0, 1.0, 1.0, 1.0, 1.0]
    @test INLA.gmrflib_dsum(x) === (x[9] + x[10]) + ((x[1] + x[2] + x[3] + x[4]) + (x[5] + x[6] + x[7] + x[8]))
    @test INLA.gmrflib_dsum(x) != foldl(+, x)
end

# Multithreaded OpenBLAS sums in an order that depends on its thread count,
# inside CHOLMOD's supernodal factorisation (here of a dense 200 × 200 block)
# among others: the package runs BLAS on one thread and restores the
# session's setting afterwards.
@testset "Fits do not depend on BLAS threads or on earlier fits" begin
    n = 200
    X = randn(Xoshiro(3), n, n)
    R = sparse(X' * X / n + I)
    y = Float64.(rand(Xoshiro(4), 0:4, n))
    model = LatentGaussianModel([LatentTerm("u", Generic0(R))], FixedEffects(["(Intercept)"]),
                                hcat(sparse(1.0I, n, n), ones(n)), [ObservationBlock(Likelihood(Poisson), 1:n, y)])
    fit(numerics) = theta_posterior(model; numerics = numerics, cmin = 0)
    threads = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        first = fit(INLACompat())
        BLAS.set_num_threads(4)
        fit(ExactNumerics())
        again = fit(INLACompat())
        @test BLAS.get_num_threads() == 4
        @test again.mode.θ == first.mode.θ && again.mode.log_posterior == first.mode.log_posterior
        @test [c.log_posterior for c in again.configurations] == [c.log_posterior for c in first.configurations]
    finally
        BLAS.set_num_threads(threads)
    end
end
