# R-INLA's libraries under INLACompat (src/numerics/numerical_libraries.jl,
# ext/INLAGPLExt/): with INLACompatGPL loaded, as in the default run of this
# suite, INLACompat's functions are its libraries' (GSL 2.8, R-INLA's Rmath,
# R's nmath), and the package's own functions agree with them as
# numerical_libraries documents. In the standalone run (INLA_TEST_GPL=false),
# opted in to them, the hooks take the package's functions; without the
# opt-in INLACompat refuses.
using ForwardDiff: ForwardDiff
using IntegratedNestedLaplaceApproximation: numerical_libraries, MITBackend, GPLBackend, gpl_backend, gsl_bessel_lnK1,
    gsl_cdf_poisson_P, gsl_cdf_gamma_P, gsl_cdf_gamma_Qinv, gsl_cdf_ugaussian_Pinv, gsl_lnfact, normal_quantile,
    rmath_qbeta, rmath_qgamma, rmath_pt, rmath_dt, rmath_pnorm, rmath_dnorm, rmath_pbeta, rmath_bessel_i_scaled,
    rmath_lgammafn, gsl_cdf_binomial_P, gsl_cdf_negative_binomial_P, gsl_cdf_tdist_P, gsl_cdf_tdist_Q,
    rmath_gammafn, rmath_bessel_k, rmath_call, rmath_pnchisq, r_splinefun,
    r_spline_coefficients, r_spline_eval, brent_minimize, r_character_value, r_gammafn

library_ulps(a, b) = a == b ? 0.0 : abs(a - b) / eps(max(abs(a), abs(b)))
log_uniform(rng, a, b, n) = exp.(log(a) .+ (log(b) - log(a)) .* rand(rng, n))

TEST_GPL && @testset "GSL and Rmath for INLACompat (INLACompatGPL)" begin
    @test numerical_libraries() == (gpl = true, rinla_rmath = INLACompatGPL.is_available())
    @test gpl_backend() === GPLBackend()
    rng = Random.Xoshiro(20261128)

    # stochvol_nig's log K₁: GSL's. INLACompatGPL's port of GSL's code (for
    # arguments outside GSL's domain) differs in the last bits, rarely; the
    # package's SpecialFunctions fallback by rounding.
    x = log_uniform(rng, 1e-4, 700.0, 5000)
    gsl = [INLACompatGPL.GSL.sf_bessel_lnKnu(1.0, t) for t in x]
    @test all(gsl_bessel_lnK1.(x) .=== gsl)
    port = INLACompatGPL.gsl_bessel_lnK1.(x)
    @test count(port .!= gsl) <= 0.01 * length(x)
    @test maximum(library_ulps.(port, gsl)) <= 16
    @test maximum(abs.([gsl_bessel_lnK1(MITBackend(), t) for t in x] .- gsl)) < 1e-12

    # The Poisson distribution function about its mean; in the tails, where
    # GSL reports underflows, the port's 0 and 1, as GSL computes them.
    μ = log_uniform(rng, 1e-3, 1e4, 5000)
    k = [max(0, round(Int, m + 4 * sqrt(m) * (2 * rand(rng) - 1))) for m in μ]
    gsl = [INLACompatGPL.GSL.cdf_poisson_P(k[i], μ[i]) for i in eachindex(μ)]
    @test all(gsl_cdf_poisson_P.(k, μ) .=== gsl)
    @test count(INLACompatGPL.gsl_cdf_poisson_P.(k, μ) .!= gsl) <= 0.01 * length(μ)
    @test all(isapprox.([gsl_cdf_poisson_P(MITBackend(), k[i], μ[i]) for i in eachindex(μ)], gsl; rtol = 1e-9))
    @test gsl_cdf_poisson_P(0, 2000.0) == INLACompatGPL.gsl_cdf_poisson_P(0, 2000.0) <= floatmin()
    @test gsl_cdf_poisson_P(400, 0.01) == 1.0

    # The binomial, negative binomial and Student-t distribution functions
    # (PIT values); where GSL's asymptotic forms would report an underflow,
    # the port's values.
    nb, pb = rand(rng, 1:60, 2000), rand(rng, 2000)
    kb = [rand(rng, 0:nb[i]) for i in 1:2000]
    @test all(gsl_cdf_binomial_P(kb[i], pb[i], nb[i]) === INLACompatGPL.GSL.cdf_binomial_P(kb[i], pb[i], nb[i]) for i in 1:2000)
    @test [gsl_cdf_binomial_P(MITBackend(), kb[i], pb[i], nb[i]) for i in 1:2000] ≈ gsl_cdf_binomial_P.(kb, pb, nb) rtol = 1e-12
    @test gsl_cdf_binomial_P(5, 0.999, 200_000) == gsl_cdf_binomial_P(MITBackend(), 5, 0.999, 200_000)
    @test isnan(gsl_cdf_binomial_P(3, 1.5, 10))
    sz = log_uniform(rng, 0.1, 100.0, 2000)
    @test all(gsl_cdf_negative_binomial_P(kb[i], pb[i], sz[i]) === INLACompatGPL.GSL.cdf_negative_binomial_P(kb[i], pb[i], sz[i])
              for i in 1:2000)
    @test [gsl_cdf_negative_binomial_P(MITBackend(), kb[i], pb[i], sz[i]) for i in 1:2000] ≈
          gsl_cdf_negative_binomial_P.(kb, pb, sz) rtol = 1e-12
    tt, νt = 4 .* randn(rng, 2000), log_uniform(rng, 2.01, 200.0, 2000)
    @test all(gsl_cdf_tdist_P(tt[i], νt[i]) === INLACompatGPL.GSL.cdf_tdist_P(tt[i], νt[i]) &&
              gsl_cdf_tdist_Q(tt[i], νt[i]) === INLACompatGPL.GSL.cdf_tdist_Q(tt[i], νt[i]) for i in 1:2000)
    @test [gsl_cdf_tdist_P(MITBackend(), tt[i], νt[i]) for i in 1:2000] ≈ gsl_cdf_tdist_P.(tt, νt) rtol = 1e-12

    # The gamma distribution function (the gamma likelihood's PIT values) and
    # quantile (the Poisson's quantile links), and log n!.
    a, Q = log_uniform(rng, 1.0, 401.0, 2000), rand(rng, 2000)
    @test all(gsl_cdf_gamma_Qinv(Q[i], a[i]) === INLACompatGPL.GSL.cdf_gamma_Qinv(Q[i], a[i], 1.0) for i in eachindex(a))
    @test gsl_cdf_gamma_Qinv(MITBackend(), 0.75, 30.0) ≈ gsl_cdf_gamma_Qinv(0.75, 30.0) rtol = 1e-13
    y = [a[i] * (0.5 + rand(rng)) for i in eachindex(a)]
    @test all(gsl_cdf_gamma_P(y[i], a[i], 2.0) === INLACompatGPL.GSL.cdf_gamma_P(y[i], a[i], 2.0) for i in eachindex(a))
    @test gsl_cdf_gamma_P(1e-3, 300.0, 1.0) == gsl_cdf_gamma_P(MITBackend(), 1e-3, 300.0, 1.0) <= floatmin()
    @test all(gsl_lnfact(n) === INLACompatGPL.GSL.sf_lnfact(n) for n in 0:3000)

    # The normal quantile: GSL's; Wichura's AS 241 written from the paper takes
    # Julia's log in the tails and differs there in the last bit, rarely.
    p = [rand(rng, 4000); log_uniform(rng, 1e-300, 0.5, 1000); 1 .- log_uniform(rng, 1e-16, 0.5, 1000)]
    @test all(gsl_cdf_ugaussian_Pinv(t) === INLACompatGPL.GSL.cdf_ugaussian_Pinv(t) for t in p)
    @test count(normal_quantile(t) !== INLACompatGPL.GSL.cdf_ugaussian_Pinv(t) for t in p) <= 0.001 * length(p)

    # R-INLA's Rmath (libinlacompatgpl): quantiles, distribution functions,
    # Bessel and gamma functions; R's nmath (Rmath_jll) for log Γ of R's own
    # constants and the mapper arithmetic.
    a, b, p = log_uniform(rng, 0.05, 50.0, 2000), log_uniform(rng, 0.05, 50.0, 2000), rand(rng, 2000)
    for lower in (true, false)
        @test all(rmath_qbeta(p[i], a[i], b[i]; lower) === INLACompatGPL.Rmath.qbeta(p[i], a[i], b[i], lower, false) for i in 1:2000)
        @test all(rmath_qgamma(p[i], a[i]; lower) === INLACompatGPL.Rmath.qgamma(p[i], a[i], 1.0, lower, false) for i in 1:2000)
    end
    # The Student-t of the robit link and the normal of the sn link's table.
    t, ν = 4 .* randn(rng, 2000), log_uniform(rng, 2.01, 200.0, 2000)
    @test all(rmath_pt(t[i], ν[i]) === INLACompatGPL.Rmath.pt(t[i], ν[i], true, false) for i in 1:2000)
    @test all(rmath_dt(t[i], ν[i]) === INLACompatGPL.Rmath.dt(t[i], ν[i], false) for i in 1:2000)
    @test all(rmath_pnorm(z) === INLACompatGPL.Rmath.pnorm(z, 0.0, 1.0, true, false) && rmath_dnorm(z) === INLACompatGPL.Rmath.dnorm(z, 0.0, 1.0, false)
              for z in t)
    @test [rmath_pt(MITBackend(), t[i], ν[i]) for i in 1:2000] ≈ rmath_pt.(t, ν) rtol = 1e-13
    @test [rmath_dt(MITBackend(), t[i], ν[i]) for i in 1:2000] ≈ rmath_dt.(t, ν) rtol = 1e-13
    @test rmath_pnorm(MITBackend(), -1.3) ≈ rmath_pnorm(-1.3) rtol = 1e-15
    @test rmath_dnorm(MITBackend(), -1.3) ≈ rmath_dnorm(-1.3) rtol = 1e-15
    x = rand(rng, 2000)
    for lower in (true, false), lg in (true, false)
        @test all(rmath_pbeta(x[i], a[i], b[i]; lower, log = lg) === INLACompatGPL.Rmath.pbeta(x[i], a[i], b[i], lower, lg) for i in 1:2000)
        @test [rmath_pbeta(MITBackend(), x[i], a[i], b[i], lower, lg) for i in 1:2000] ≈
              [rmath_pbeta(x[i], a[i], b[i]; lower, log = lg) for i in 1:2000] rtol = 1e-12
    end
    @test rmath_bessel_i_scaled(3.0, 0.5) === INLACompatGPL.Rmath.bessel_i(3.0, 0.5, 2.0)
    @test all(rmath_pnchisq(t[i]^2, ν[i], a[i]) === INLACompatGPL.Rmath.pnchisq(t[i]^2, ν[i], a[i], true, false) for i in 1:500)
    @test rmath_gammafn(3.7) === INLACompatGPL.Rmath.gammafn(3.7) && rmath_bessel_k(2.5, 1.5) === INLACompatGPL.Rmath.bessel_k(2.5, 1.5, 1.0)
    @test all(rmath_lgammafn(t) === INLACompatGPL.RSession.lgammafn(t) for t in a)
    @test rmath_call(:qexp, 0.3, 2.0, true, false) === INLACompatGPL.RSession.qexp(0.3, 2.0, true, false)
    # R's splines, optimize() and the digits of as.character()
    # (r_numerics.jl): INLACompatGPL's ports of R's code; the package's
    # implementations from the public-domain sources agree to rounding.
    xs = sort(log_uniform(rng, 0.1, 10.0, 30))
    u = vcat(xs, 0.05 .+ 10.0 .* rand(rng, 100))
    for (ys, method) in ((sin.(xs), :fmm), (cumsum(log_uniform(rng, 0.01, 1.0, 30)), :hyman))
        s = r_splinefun(xs, ys; method)
        b, c, d = method === :fmm ? INLACompatGPL.r_fmm_spline(xs, ys) : INLACompatGPL.r_hyman_spline(xs, ys)
        @test (s.b, s.c, s.d) == (b, c, d)
        @test s(u) == INLACompatGPL.r_spline_eval(xs, ys, b, c, d, u)
        mb, mc, md = r_spline_coefficients(MITBackend(), xs, ys, method)
        @test all(isapprox.(mb, b; rtol = 1e-12, atol = 1e-14)) && all(isapprox.(mc, c; rtol = 1e-10, atol = 1e-13))
        @test all(isapprox.(r_spline_eval(MITBackend(), xs, ys, mb, mc, md, u), s(u); rtol = 1e-12, atol = 1e-14))
    end
    f(t) = sin(3t) + t^2
    @test brent_minimize(f, -2, 2) === INLACompatGPL.r_brent_fmin(f, -2.0, 2.0, eps()^0.25)
    @test abs(brent_minimize(MITBackend(), f, -2.0, 2.0, 1e-8) - brent_minimize(f, -2, 2; tol = 1e-8)) < 1e-7
    v = randn(rng, 2000) .* 10.0 .^ rand(rng, -10:10, 2000)
    @test all(r_character_value.(v) .=== INLACompatGPL.r_character_value.(v))
    @test r_character_value(-14.9513951395139486) == -14.951395139514          # R's carry
    @test count(r_character_value(MITBackend(), t) != r_character_value(t) for t in v) <= 0.02 * length(v)
    @test r_gammafn(3.7) === INLACompatGPL.Rmath.gammafn(3.7)
    # Tables INLACompat builds from hooks are kept per backend: one built with
    # the MIT functions is not used once INLACompatGPL is loaded. (The opt-in
    # warns once per session; its warning is captured here, and the session's
    # state restored, so that this run's log stays free of it.)
    INLA = IntegratedNestedLaplaceApproximation
    INLA.GPL_LOADED[] = false
    warned = INLA.FALLBACK_WARNED[]
    INLA.FALLBACK_WARNED[] = false
    mit = try
        @test_logs (:warn, r"INLACompat without INLACompatGPL") INLA.with_numerics(
            () -> INLA.inla_quantile_gamma(2.5, 0.3712), INLACompat(fallbacks = true))
    finally
        INLA.GPL_LOADED[] = true
        INLA.FALLBACK_WARNED[] = warned
    end
    @test INLA.inla_quantile_gamma(2.5, 0.3712) ≈ mit rtol = 1e-12
    @test haskey(INLA.INLA_QGAMMA_SPLINES, (false, 0.3712)) && haskey(INLA.INLA_QGAMMA_SPLINES, (true, 0.3712))
    @test rmath_lgammafn(MITBackend(), 2.5) ≈ rmath_lgammafn(2.5) rtol = 1e-14
    @test rmath_bessel_i_scaled(3.0, 0.5) ≈ rmath_bessel_i_scaled(MITBackend(), 3.0, 0.5) rtol = 1e-13
    # Dual numbers (derivatives) take the package's functions.
    d = ForwardDiff.Dual(3.0, 1.0)
    @test rmath_qgamma(0.3, d) == IntegratedNestedLaplaceApproximation.gamma_quantile(d, 0.3)
    @test ForwardDiff.derivative(x -> rmath_pt(x, 7.0), 0.4) ≈ rmath_dt(0.4, 7.0) rtol = 1e-12
end

@testset "INLAResult records the libraries of INLACompat" begin
    data = (y = [1, 3, 0, 2, 5, 1], x = [0.1, 0.5, -0.3, 0.2, 0.9, -0.1])
    compat = inla(@inlaformula(y ~ 1 + x), data; family = Poisson(), numerics = INLACompat())
    @test numerical_libraries() == (gpl = TEST_GPL, rinla_rmath = TEST_GPL && INLACompatGPL.is_available())
    @test compat.libraries == (; numerical_libraries()..., fallbacks = !TEST_GPL)
    @test occursin(TEST_GPL ? "INLACompat with INLACompatGPL" : "INLACompat without INLACompatGPL",
                   sprint(show, MIME("text/plain"), compat))
    @test inla(@inlaformula(y ~ 1 + x), data; family = Poisson()).libraries === nothing
    @test sprint(show, INLACompat()) == "INLACompat()" && INLACompat() == INLACompat(fallbacks = false)
    if TEST_GPL
        # With the companion, the opt-in to the MIT functions changes nothing.
        opted = @test_logs inla(@inlaformula(y ~ 1 + x), data; family = Poisson(), numerics = INLACompat(fallbacks = true))
        @test opted.libraries == compat.libraries && opted.summary_fixed == compat.summary_fixed &&
              opted.mlik == compat.mlik
    end
end

!TEST_GPL && @testset Test.DefaultTestSet "INLACompat without INLACompatGPL" begin
    INLA = IntegratedNestedLaplaceApproximation
    @test gpl_backend() === MITBackend() && numerical_libraries() == (gpl = false, rinla_rmath = false)
    @test Base.get_extension(INLA, :INLAGPLExt) === nothing && !isdefined(Main, :INLACompatGPL)
    # the hooks take the package's functions
    @test gsl_cdf_ugaussian_Pinv(0.3) === normal_quantile(0.3)
    @test rmath_qgamma(0.3, 2.5) === rmath_qgamma(MITBackend(), 0.3, 2.5, 1.0, true)
    @test rmath_call(:qexp, 0.3, 2.0, true, false) ≈ quantile(Exponential(2.0), 0.3) rtol = 1e-15
    @test rmath_pnchisq(2.3, 3.0, 1.7) === INLA.cdf(INLA.NoncentralChisq(3.0, 1.7), 2.3)
    @test gsl_bessel_lnK1(2.5) ≈ log(INLA.besselk(1, 2.5)) rtol = 1e-14
    @test gsl_cdf_poisson_P(3, 2.0) ≈ INLA.cdf(INLA.Poisson(2.0), 3) rtol = 1e-15
    # R's splines, optimize() and as.character(): the package's own
    s = r_splinefun(0:5, (0:5) .^ 3)                                   # FMM's ends reproduce cubics
    @test s([0.5, 2.5, 6.0]) ≈ [0.125, 15.625, 216.0] rtol = 1e-12
    h = r_splinefun([0, 1, 2, 3, 4], [0, 0, 1, 1, 2]; method = :hyman)  # monotone
    @test all(diff(h(collect(range(0, 4; length = 401)))) .>= -1e-14)
    @test brent_minimize(t -> (t - 1 / 3)^2, 0, 2) ≈ 1 / 3 atol = 1e-8
    @test r_character_value(0.1 + 0.2) === 0.3
    @test r_gammafn(3.5) ≈ INLA.gamma(3.5) rtol = 1e-15
    # Without the session's opt-in (the suite's), INLACompat refuses: at a
    # fit's start, and wherever a computation would take an MIT function.
    data = (y = [1, 3, 0, 2, 5, 1], x = [0.1, 0.5, -0.3, 0.2, 0.9, -0.1])
    @test INLA.inlacompat_fallbacks!(false)
    try
        @test_throws INLA.CompanionRequiredError inla(@inlaformula(y ~ 1 + x), data; family = Poisson(),
                                                     numerics = INLACompat())
        @test_throws INLA.CompanionRequiredError brent_minimize(t -> (t - 1 / 3)^2, 0, 2)
        @test_throws INLA.CompanionRequiredError rmath_qgamma(0.3, 2.5)
        @test_throws INLA.CompanionRequiredError INLA.symmetric_eigen([2.0 1.0; 1.0 2.0], INLACompat())
        z = collect(-3:0.25:3)
        @test_throws INLA.CompanionRequiredError TabulatedMarginal(z, exp.(-z .^ 2 ./ 2))
        message = sprint(showerror, INLA.CompanionRequiredError())
        @test occursin("using INLACompatGPL", message) && occursin("INLACompat(fallbacks = true)", message)
        # fmesher's computations need none of R-INLA's GPL numerics.
        mesh = TriangleMesh([0.0 0; 1 0; 0 1; 1 1], [1 2 3; 2 4 3])
        @test fem_matrices(mesh; numerics = INLACompat()).c0 ≈ fem_matrices(mesh).c0
        # The opt-in: the MIT functions, and a warning, once per session.
        INLA.FALLBACK_WARNED[] = false
        calls = INLA.MIT_FALLBACK_CALLS[]
        fit = @test_logs (:warn, r"agree with R-INLA only approximately") inla(@inlaformula(y ~ 1 + x), data;
                                                                              family = Poisson(),
                                                                              numerics = INLACompat(fallbacks = true))
        @test fit.libraries == (gpl = false, rinla_rmath = false, fallbacks = true)
        @test INLA.MIT_FALLBACK_CALLS[] > calls
        again = @test_logs inla(@inlaformula(y ~ 1 + x), data; family = Poisson(), numerics = INLACompat(fallbacks = true))
        @test again.mlik == fit.mlik
        # A fit's marginals keep its MIT functions (R's splines, optimize()).
        m = fit.marginals_fixed["x"]
        @test isfinite(mode(m)) && hpd_interval(m, 0.95)[1] < quantile(m, 0.5) < hpd_interval(m, 0.95)[2]
        # The GMRF tools need the companion only under INLACompat: METIS's
        # orderings break their ties without glibc's quicksort otherwise.
        T = spdiagm(-1 => fill(-1.0, 5), 0 => fill(2.5, 6), 1 => fill(-1.0, 5))
        Q = kron(T, sparse(1.0I, 6, 6)) + kron(sparse(1.0I, 6, 6), T)
        b = collect(1.0:36.0)
        @test qsolve(Q, b) ≈ Q \ b rtol = 1e-12
        @test isperm(qreordering(Q).reordering)
        @test_throws INLA.CompanionRequiredError qsolve(Q, b; numerics = INLACompat())
        @test qsolve(Q, b; numerics = INLACompat(fallbacks = true)) ≈ Q \ b rtol = 1e-12
        # ExactNumerics needs no opt-in and reaches no hook, so it computes the
        # same with or without the companion.
        rng = Xoshiro(7)
        x = randn(rng, 40)
        df = (y = rand.(rng, Binomial.(8, 1 ./ (1 .+ exp.(-x)))), g = rand.(rng, Gamma.(2.0, exp.(x) ./ 2)),
              c = rand.(rng, Poisson.(exp.(x))), x = x, i = repeat(1:5, 8), N = fill(8, 40))
        calls, exact = INLA.MIT_FALLBACK_CALLS[], INLA.EXACT_HOOK_CALLS[]
        inla(@inlaformula(y ~ 1 + x + f(i, IID())), df; family = Likelihood(Binomial; link = RobitLink()), Ntrials = :N,
             cpo = true)
        inla(@inlaformula(g ~ 1 + x + f(i, IID())), df; family = Gamma(), dic = true, waic = true, cpo = true)
        inla(@inlaformula(c ~ 1 + x + f(i, IID())), df; family = Poisson(), cpo = true)
        @test INLA.MIT_FALLBACK_CALLS[] == calls && INLA.EXACT_HOOK_CALLS[] == exact
    finally
        INLA.inlacompat_fallbacks!(true)
    end
end
