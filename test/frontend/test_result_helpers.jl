# R-INLA's helpers of fits (test/reference/R/result_helpers.R): priors_used,
# MergedFits, scopy_summary, nmix_lambda_fitted, iidkd_sample and agaussian.
using DataFrames: DataFrame, nrow
using IntegratedNestedLaplaceApproximation: iidkd_matrix, gpl_backend, MITBackend, r_spline_coefficients,
    r_spline_eval

const RESULT_HELPERS = load_golden("result_helpers")

function helper_data()
    d = RESULT_HELPERS.inputs.data
    return DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), u = Int.(gvec(d.u)), z = gvec(d.z))
end
helper_column(v) = [isnan(x) ? missing : x for x in gvec(v)]

# R-INLA's name and parameters of the priors of these fits.
rinla_prior(p::LogGamma) = ("loggamma", [p.shape, p.rate])
rinla_prior(p::PCPrecision) = ("pc.prec", [p.u, p.α])
rinla_prior(p::GaussianPrior) = ("normal", [p.mean, p.precision])

@testset "result helpers: priors_used" begin
    o = RESULT_HELPERS.output.priors_used
    r = inla(@inlaformula(z ~ 1 + x + f(t, IID(; precision = PCPrecision(1, 0.01))) + f(u, RW1())), helper_data();
             numerics = INLACompat(), cmin = 0, control_fixed = (prec = 0.01, mean_intercept = 1, prec_intercept = 0.1))
    TEST_GPL && test_bit_for_bit(r, o.fit)
    p = priors_used(r)
    @test p.component == ["gaussian", "t", "u", "fixed", "fixed"]
    @test p.name[end - 1:end] == ["(Intercept)", "x"]
    # R-INLA's priors but the group hyperparameters of these ungrouped terms,
    # which inla.priors.used lists too: the likelihood's, the terms' and the
    # fixed effects'.
    label(e) = only(e.section) == "family" ? "gaussian" : only(e.section) == "fixed" ? "fixed" : only(e.component)
    rinla = [(label(e), only(e.section) == "fixed" ? only(e.name) : "θ") => (only(e.prior), gvec(e.param))
             for e in o.priors if only(e.kind) != "group"]
    @test length(rinla) == nrow(p)
    rinla = Dict(rinla)
    for i in 1:nrow(p)
        key = (p.component[i], p.component[i] == "fixed" ? p.name[i] : "θ")
        @test rinla_prior(p.prior[i]) == rinla[key]
    end
end

@testset "result helpers: MergedFits" begin
    o = RESULT_HELPERS.output.merge
    fit(prec) = inla(@inlaformula(z ~ 1 + x + f(t, IID())), helper_data(); numerics = INLACompat(),
                     cmin = 0, family = Likelihood(Normal; precision = (value = prec, fixed = true)),
                     cpo = true, po = true)
    ra, rb = fit(4.0), fit(9.0)
    if TEST_GPL
        test_bit_for_bit(ra, o.a)
        test_bit_for_bit(rb, o.b)
    end
    m = MergedFits(ra, rb; prob = gvec(o.prob))
    # Without INLACompatGPL the merged summaries are at most 7.4e-5 apart.
    close(a, b) = isapprox(Float64.(a), gvec(b); rtol = parity(0.0, 1e-3))
    for (ours, theirs) in ((m.summary_fixed, o.summary_fixed), (m.summary_random["t"], o.summary_random),
                           (m.summary_hyperpar, o.summary_hyperpar),
                           (m.internal_summary_hyperpar, o.internal_summary_hyperpar),
                           (m.summary_linear_predictor, o.summary_linear_predictor))
        @test close(ours.mean, theirs.data.mean) && close(ours.sd, theirs.data.sd)
    end
    @test close(m.cpo.cpo, o.cpo.cpo) && close(m.cpo.pit, o.cpo.pit) && m.cpo.failure == gvec(o.cpo.failure)
    @test close(m.po.po, o.po)
    # The marginals are the mixtures of the fits'.
    x = m.marginals_fixed["x"]
    @test mean(x) ≈ 0.3 * mean(ra.marginals_fixed["x"]) + 0.7 * mean(rb.marginals_fixed["x"]) rtol = 1e-12
    @test mean(x) ≈ m.summary_fixed.mean[2] rtol = 1e-3
    @test length(m.marginals_random["t"]) == 8
    # Shown by its number of fits, or by its mixtures' summaries.
    @test repr(m) == "MergedFits(2 fits)"
    shown = sprint(show, MIME"text/plain"(), m)
    @test startswith(shown, "MergedFits of 2 fits\nFixed effects (mixture means and sds):\n") &&
          occursin("\nHyperparameters (mixture means and sds):\n", shown) && occursin("Precision for t", shown)
end

@testset "result helpers: scopy_summary" begin
    o = RESULT_HELPERS.output.scopy
    d = o.data
    df = DataFrame(y = gvec(d.y), a = helper_column(d.a), b = helper_column(d.b))
    sc = SCopy("a"; covariate = gvec(o.z), nbeta = gint(o.nbeta), basis = gmatrix(o.W), spline = GaussianPrior(0.0, 10.0))
    r = inla(@inlaformula(y ~ 1 + f(a, IID()) + f(b, sc)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    # R-INLA's marginal likelihood lacks scopy's constant (see SCopy).
    correction = IntegratedNestedLaplaceApproximation.compat_constant_correction(r.compiled.model, INLACompat())
    TEST_GPL && test_bit_for_bit(r, o.fit; correction)
    for (s, golden) in ((scopy_summary(r, "b"), o.summary), (scopy_summary(r, "b"; by = 0.05, range = (0.2, 0.8)), o.summary_range))
        @test s.x == gvec(golden.data.x)
        # Without INLACompatGPL: 1.3e-3 in the means and 3.5e-3 in the sds.
        @test isapprox(s.mean, gvec(golden.data.mean); rtol = parity(0.0, 1e-2))
        @test isapprox(s.sd, gvec(golden.data.sd); rtol = parity(0.0, 3e-2))
    end
    @test_throws ArgumentError scopy_summary(r, "a")
end

# R's natural spline (r_spline_coefficients(..., :natural), which
# scopy_summary takes under INLACompat): R's coefficients and values bit for
# bit with INLACompatGPL, and the package's natural spline to rounding.
@testset "result helpers: R's natural spline" begin
    o = RESULT_HELPERS.output.natural
    x, y, u = gvec(o.x), gvec(o.y), gvec(o.u)
    rinla = (gvec(o.b), gvec(o.c), gvec(o.d))
    for (backend, tol) in ((gpl_backend(), parity(0.0, 1e-12)), (MITBackend(), 1e-12))
        coefficients = r_spline_coefficients(backend, x, y, :natural)
        @test all(isapprox.(coefficients, rinla; rtol = tol))
        @test isapprox(r_spline_eval(backend, x, y, coefficients..., u), gvec(o.v); rtol = tol)
    end
end

@testset "result helpers: nmix_lambda_fitted" begin
    o = RESULT_HELPERS.output.nmix
    Y = gmatrix(o.Y)
    df = DataFrame(YY = mdata(Y, 1, gvec(o.z)), x = gvec(o.x))
    r = inla(@inlaformula(YY ~ 1 + x), df; family = NMixture(Poisson()), numerics = INLACompat(), cmin = 0)
    TEST_GPL && test_bit_for_bit(r, o.fit)
    s = nmix_lambda_fitted(Random.Xoshiro(1), r, 10_000)
    g = o.summary.data
    # Monte Carlo summaries of 10⁴ draws each, R-INLA's rounded to 4 digits.
    @test s.index == Int.(gvec(g.index))
    @test s[!, "mean.lambda"] ≈ gvec(g[Symbol("mean.lambda")]) rtol = 0.02
    @test s[!, "sd.lambda"] ≈ gvec(g[Symbol("sd.lambda")]) rtol = 0.1
    @test s[!, "median.lambda"] ≈ gvec(g[Symbol("median.lambda")]) rtol = 0.03
    p = nmix_lambda_fitted(Random.Xoshiro(1), r, 100; return_posteriors = true, scale = :log)
    @test size(p.posteriors) == (60, 100) && p.summary[!, "mean.lambda"] ≈ vec(mean(p.posteriors; dims = 2))
end

@testset "result helpers: iidkd_sample" begin
    o = RESULT_HELPERS.output.iidkd
    θ = gmatrix(o.theta)
    for i in axes(θ, 1)
        @test iidkd_matrix(θ[i, :], 3; return_cov = true) ≈ gmatrix(o.cov[i]) rtol = 1e-10
        @test iidkd_matrix(θ[i, :], 3) ≈ gmatrix(o.cor[i]) rtol = 1e-10
    end
    df = DataFrame(idx = Int.(gvec(o.data.idx)), y = gvec(o.data.y))
    r = inla(@inlaformula(y ~ 1 + f(idx, IIDKD(3, 45))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    TEST_GPL && test_bit_for_bit(r, o.fit)
    S = iidkd_sample(Random.Xoshiro(3), r, "idx", 200; return_cov = true)
    @test length(S) == 200 && all(s -> issymmetric(s) && isposdef(s), S)
    C = iidkd_sample(Random.Xoshiro(3), r, "idx", 200)
    @test all(c -> all(abs.(c[i, j]) <= 1 for i in 1:3, j in 1:3 if i != j), C)
    @test [C[1][i, i] for i in 1:3] ≈ sqrt.([S[1][i, i] for i in 1:3]) rtol = 1e-12
end

@testset "result helpers: agaussian" begin
    o = RESULT_HELPERS.output.agaussian
    y, s = gmatrix(o.y), gmatrix(o.s)
    a = agaussian(y, s)
    @test platform_equal(a.v, gvec(o.v)) && platform_equal(a.ldet, gvec(o.ldet)) && platform_equal(a.m, gvec(o.m)) &&
          a.n == gvec(o.n) && platform_equal(a.y, gvec(o.ybar))
    first_row = agaussian(y[1, :])
    @test [first_row.v, first_row.ldet, first_row.m, first_row.n, first_row.y] == gvec(o.plain)
    @test agaussian([y[i, :] for i in axes(y, 1)], [s[i, :] for i in axes(s, 1)]) == a
end
