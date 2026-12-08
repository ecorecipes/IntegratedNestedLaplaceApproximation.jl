using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: loo_refit, loo_cpo

# refit_cpo (test/reference/R/inla_cpo.R): the refits without an observation
# are R-INLA's with its response NA, bit for bit, and their CPO and PIT those
# R computes from R-INLA's refits.

function inla_cpo_data()
    d = load_golden("inla_cpo").inputs.data
    return DataFrame(x = gvec(d.x), g = Int.(gvec(d.g)), E = gvec(d.E), y = gvec(d.y), z = gvec(d.z),
                     t = Int.(gvec(d.t)))
end

function inla_cpo_fit(name, df, numerics = INLACompat())
    name === :poisson &&
        return inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E, numerics, cmin = 0, cpo = true)
    return inla(@inlaformula(z ~ 1 + x + f(t, RW1())), df; family = Normal(), numerics, cmin = 0, cpo = true)
end

@testset "refit_cpo: refits without the observation" begin
    g = load_golden("inla_cpo")
    df = inla_cpo_data()
    for name in (:poisson, :gaussian)
        o = g.output[name]
        r = inla_cpo_fit(name, df)
        test_bit_for_bit(r, o.fit)
        @test criteria_match(r.cpo.cpo, gvec(o.fit.cpo.cpo); what = "CPO") &&
              criteria_match(r.cpo.failure, gvec(o.fit.cpo.failure); what = "failure")
        for rf in o.refits
            i = Int(only(rf.index))
            refit = loo_refit(r, i)
            test_bit_for_bit(refit, rf)
            # the refit's Gaussian predictor at the observation, per configuration
            # of R-INLA's design (R-INLA stores those not stopped early): with
            # the companion only (without it the design is laid along LAPACK's
            # eigenvectors)
            if TEST_GPL
                stored = findall(c -> !c.early_stopped, refit.theta.configurations)
                configs = refit.latent.configurations[stored]
                @test [c.predictor_mean[i] for c in configs] == gvec(rf.predictor.mean)
                @test [c.predictor_sd[i] for c in configs] == sqrt.(gvec(rf.predictor.variance))
                @test refit.theta.weights[stored] ≈ gvec(rf.predictor.weight) rtol = 1e-12
            end
            # the CPO and PIT, as integrate() computes them from R-INLA's refit
            # (the PIT with R-INLA's Gaussian distribution function, or the exact one)
            t = parity(1e-10, STANDALONE_STAGE.criteria)
            v = loo_cpo(r.compiled.model, refit, i)
            @test close_within(v.cpo, only(rf.cpo); rtol = t, what = "CPO")
            @test close_within(v.pit, only(rf.pit_rinla); rtol = t, what = "PIT")
            @test v.failure == 0
            v = loo_cpo(r.compiled.model, refit, i, ExactNumerics())
            @test close_within(v.cpo, only(rf.cpo); rtol = t, what = "CPO")
            @test close_within(v.pit, only(rf.pit); rtol = t, what = "PIT")
        end
    end
    # refit_cpo: the failures by default, others by index
    o = g.output.poisson
    r = inla_cpo_fit(:poisson, df)
    failures = findall(>(0), r.cpo.failure)
    @test failures == Int.(gvec(o.rinla_inla_cpo.index))
    refitted = Dict(Int(only(rf.index)) => rf for rf in o.refits)
    for (rows, kwargs) in ((failures, (;)), ([5], (idx = [5],)))
        c = refit_cpo(r; kwargs...).cpo
        others = setdiff(eachindex(c.cpo), rows)
        @test c.cpo[others] == r.cpo.cpo[others] && c.pit[others] == r.cpo.pit[others]
        t = parity(1e-10, STANDALONE_STAGE.criteria)
        @test close_within(c.cpo[rows], [only(refitted[i].cpo) for i in rows]; rtol = t, what = "CPO")
        @test close_within(c.pit[rows], [only(refitted[i].pit) for i in rows]; rtol = t, what = "PIT")
        @test all(iszero, c.failure[rows])
    end
    @test refit_cpo(r; force = true).cpo.cpo[5] == refit_cpo(r; idx = 5).cpo.cpo[5]
    # ExactNumerics, on its own refits: within its fits' difference from R-INLA's
    rx = inla_cpo_fit(:poisson, df, ExactNumerics())
    c = refit_cpo(rx; idx = [5, 18, 20]).cpo
    @test all(isapprox(c.cpo[i], only(refitted[i].cpo); rtol = 2e-3) for i in (5, 18, 20))
    @test all(isapprox(c.pit[i], only(refitted[i].pit); atol = 1e-4) for i in (5, 18, 20))
    # R-INLA's own inla.cpo, which refits without the observation in compact
    # mode as refit_cpo does (R-INLA with the fixes, fix/095-inla-cpo-compact-mode):
    # the same refits, bit for bit, and so the same values but at the refitted
    # observations, whose integrals R-INLA takes by GSL's adaptive quadrature
    # and the package by QuadGK's, both to 1e-10, which agree to 1 or 2 ulps.
    e = refit_cpo(r).cpo
    rows = Int.(gvec(o.rinla_inla_cpo.index))
    others = setdiff(eachindex(e.cpo), rows)
    rinla_cpo, rinla_pit = gvec(o.rinla_inla_cpo.cpo), gvec(o.rinla_inla_cpo.pit)
    @test criteria_match(e.cpo[others], rinla_cpo[others]; what = "CPO") &&
          criteria_match(e.pit[others], rinla_pit[others]; what = "PIT") &&
          criteria_match(e.failure, gvec(o.rinla_inla_cpo.failure); what = "failure")
    t = parity(1e-12, STANDALONE_STAGE.criteria)
    @test close_within(e.cpo[rows], rinla_cpo[rows]; rtol = t, what = "CPO") &&
          close_within(e.pit[rows], rinla_pit[rows]; rtol = t, what = "PIT")
    # the result shows neither its data nor its arguments
    @test length(sprint(show, r)) < 80
    # fits without CPO values are returned as they are
    plain = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E)
    @test refit_cpo(plain) === plain
    @test_throws ArgumentError refit_cpo(r; idx = [31])
end

# Compact CPOs that fail: counts whose likelihood falls off much faster than
# the predictors' Gaussian marginals, from strong overdispersion (gamma-count)
# or an effect for each count. ExactNumerics then takes the values of the
# Gaussian approximation without the observation, those of GCPO's singleton
# groups, and keeps the failure flags; the densities divided by the
# likelihood gave values far from them.
@testset "Failed compact CPOs: the Gaussian approximation's, flagged" begin
    df = DataFrame(y = repeat([0, 0, 1, 0, 3, 0, 7, 0, 0, 12], 6) .+ repeat([0, 1, 0, 2, 0, 0]; inner = 10),
                   x = repeat(0.1:0.1:1.0, 6), obs = 1:60)
    fit = inla(@inlaformula(y ~ 1 + x), df; family = GammaCount(), cpo = true, gcpo = GCPOOptions())
    cpo, gcpo = Float64.(fit.cpo.cpo), Float64.(fit.gcpo.gcpo)
    flagged = Float64.(fit.cpo.failure) .> 0
    @test 0 < count(flagged) < length(cpo)
    @test all(isfinite, cpo) && all(0 .< cpo .<= 1) && all(0 .<= Float64.(fit.cpo.pit) .<= 1)
    @test cpo[flagged] ≈ gcpo[flagged] rtol = 0.01
    @test cpo[.!flagged] ≈ gcpo[.!flagged] rtol = 0.01
    # Failing at every θ, GCPO's values exactly: the likelihoods are expanded
    # at the predictors' Laplace modes, not at their VB-corrected means.
    iid = inla(@inlaformula(y ~ 1 + x + f(obs, IID())), df; family = Poisson(), cpo = true, gcpo = GCPOOptions())
    failed = Float64.(iid.cpo.failure) .≈ 1
    @test count(failed) > 40
    @test Float64.(iid.cpo.cpo[failed]) ≈ Float64.(iid.gcpo.gcpo[failed]) rtol = 1e-10
end

# Compact CPOs that R-INLA leaves unflagged although the regularisation of the
# leave-one-out density shapes them. With an effect for each count, the
# densities of the largest counts are bumps in the likelihood's tail (as for
# the counts of 14 and 15 of the horseshoe crabs' satellites, whose data are
# GPL-licensed): CPOs about 1000 times too small. With Gaussian responses each
# with its own effect and little noise, the regularisation cuts the densities'
# tails off: CPOs too large. ExactNumerics flags them and takes the Gaussian
# approximation's values, GCPO's; with more noise, nothing changes.
@testset "Compact CPOs that the regularisation shapes: flagged, the Gaussian approximation's" begin
    df = DataFrame(y = repeat([0, 0, 1, 0, 3, 0, 7, 0, 0, 12], 6) .+ repeat([0, 1, 0, 2, 0, 0]; inner = 10),
                   x = repeat(0.1:0.1:1.0, 6), obs = 1:60)
    iid = inla(@inlaformula(y ~ 1 + x + f(obs, IID())), df; family = Poisson(), cpo = true, gcpo = GCPOOptions())
    largest = findall(>=(12), df.y)
    cpo, gcpo = Float64.(iid.cpo.cpo), Float64.(iid.gcpo.gcpo)
    @test all(>(0), iid.cpo.failure[largest])
    @test all(isfinite, cpo[largest])
    @test cpo[largest] ≈ gcpo[largest] rtol = 1e-10
    i = 1:40
    gauss = DataFrame(x = sin.(1.7 .* i), obs = i)
    gauss.y = 1 .+ 0.5 .* gauss.x .+ 1.2 .* sin.(2.3 .* i .+ 0.4) .+ 0.2 .* cos.(5.1 .* i)
    gaussian(precision) = inla(@inlaformula(y ~ 1 + x + f(obs, IID())), gauss; cpo = true, gcpo = GCPOOptions(),
                               family = Likelihood(Normal; precision = (initial = log(precision), fixed = true)))
    tight = gaussian(25.0)
    @test all(>(0), tight.cpo.failure)
    @test Float64.(tight.cpo.cpo) ≈ Float64.(tight.gcpo.gcpo) rtol = 1e-8
    loose = gaussian(2.0)
    @test all(iszero, loose.cpo.failure)
end

# R-INLA with the fixes flags those CPOs and keeps their values
# (fix/138-cpo-regularised-density-bump-unflagged), as INLACompat does, so
# that refit_cpo replaces them by refits: the reproducer of R-INLA bug 138
# (docs/src/upstream_fixes.md), 60 counts whose six largest R-INLA did not
# flag (it flagged the other 54), with their CPOs and refits as R-INLA gives
# them, to three digits.
@testset "Compact CPOs that the regularisation shapes: INLACompat flags them, as R-INLA with the fixes" begin
    df = DataFrame(y = repeat([0, 0, 1, 0, 3, 0, 7, 0, 0, 12], 6) .+ repeat([0, 1, 0, 2, 0, 0]; inner = 10),
                   x = repeat(0.1:0.1:1.0, 6), obs = 1:60)
    r = inla(@inlaformula(y ~ 1 + x + f(obs, IID())), df; family = Poisson(), numerics = INLACompat(), cpo = true)
    largest = findall(>=(12), df.y)
    @test all(>(0), r.cpo.failure)
    @test all(isapprox.(Float64.(r.cpo.cpo[largest]), [1.39e-5, 4.76e-5, 1.39e-5, 1.08e-4, 1.39e-5, 1.39e-5]; rtol = 5e-3))
    c = refit_cpo(r; idx = largest).cpo
    @test all(isapprox.(c.cpo[largest], [0.0184, 0.0157, 0.0184, 0.0134, 0.0184, 0.0184]; rtol = 5e-3))
    @test all(iszero, c.failure[largest])
end

# refit_cpo for the families that are densities of the predictor
# (loggammafrailty, iidlogitbeta): without the observation, the refit's
# predictor of the shared effect, whose prior is nearly flat, is far wider than
# that density (sd 48 against 0.08). Newton's first step from its mean
# overshot by thousands, and the integral, scaled at the mean, 1000 below the
# peak, overflowed (QuadGK's NaN). The safeguarded search finds the peak, and
# the integrals agree with the trapezoidal rule.
@isdefined(gaps_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_gaps.jl"))
@isdefined(links_gaps_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_links_gaps.jl"))
@testset "refit_cpo: predictor densities far narrower than the refit's predictor" begin
    for (name, rows) in (("loggammafrailty", [71, 81]), ("iidlogitbeta_loga", [82]))
        g, formula, df, kwargs = name == "loggammafrailty" ? gaps_family_spec(name) : links_gaps_family_spec(name)
        fit = inla(formula, df; kwargs..., links_gaps_inla_options(name)..., cmin = 0, cpo = true)
        c = refit_cpo(fit; idx = rows).cpo
        @test all(isfinite, c.cpo[rows]) && all(>(0), c.cpo[rows]) && all(iszero, c.failure[rows])
    end
    INLA = IntegratedNestedLaplaceApproximation
    for (ℓ, θ, m, s) in ((Likelihood(LogGammaFrailty), [4.994039267670311], -8.3875650059332, 48.43933598244672),
                         (Likelihood(IIDLogitBeta; link = LogaLink(0.5)), [-0.22384829714383309, 1.212754990783353],
                          140.34684102796405, 45.197886438436406))
        t = INLA.ObservationTerm(ℓ, 0.0, 0.0, θ, NamedTuple(), 1.0, ExactNumerics())
        v = INLA.predictive_cpo_pit(t, m, s, ExactNumerics())
        h = 1e-3
        logg = [t(x) - ((x - m) / s)^2 / 2 for x in -60:h:20]
        top = maximum(logg)
        @test v.failure == 0
        @test v.cpo ≈ exp(top) / (s * sqrt(2π)) * h * sum(exp.(logg .- top)) rtol = 1e-8
    end
end
