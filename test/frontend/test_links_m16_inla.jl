@isdefined(m16_link_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "link_goldens_m16.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

const M16_SUMMARY_COLUMNS = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant")

# Fitted values within ~10⁻⁸ of 0 or 1 have sds at the level of rounding in
# m₂ - m₁², in R-INLA as here: an absolute floor of 10⁻⁷ (none for exact fits
# and the rounding tolerance of cgevit's swapped quantiles).
# In the standalone run the largest gaps are logged, the modes' apart (as in
# summary_agrees).
function m16_fitted_agrees(ours, golden; tol, mode = max(tol, STANDALONE_FIT.mode))
    sd = gvec(golden.data[:sd])
    floor = tol < 1e-6 ? 0.0 : 1e-7
    differ(a, b, s) = (d = max(abs(a - b) - floor, 0.0); d == 0 ? 0.0 : (g = d / (abs(b) + s); isnan(g) ? Inf : g))
    gap(c) = maximum((differ(a, b, s) for (a, b, s) in zip(ours[!, c], gvec(golden.data[Symbol(c)]), sd)); init = 0.0)
    standalone_run() || return all(gap(c) <= tol for c in (M16_SUMMARY_COLUMNS..., "mode"))
    return within("summary", maximum(gap, M16_SUMMARY_COLUMNS), tol) & within("summary mode", gap("mode"), mode)
end

function m16_compare(r, o; summary, hyper, mlik, fitted = o.summary_fitted_values, fitted_tol = summary)
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary)
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = summary)
    end
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper)
    @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper)
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary)
    @test m16_fitted_agrees(r.summary_fitted_values, fitted; tol = fitted_tol)
    @test close_within(r.mlik.integration, gvec(o.mlik)[1]; atol = mlik, what = "mlik")
    @test close_within(r.mlik.gaussian, gvec(o.mlik)[2]; atol = mlik, what = "mlik")
end

# The links are R-INLA's fits bit for bit (deterministic runs): loga's table,
# with libamath, and its binomial's log C(n, y) from its log-factorials and
# libamath's log1p; sslogit's logitbeta priors with GSL's Beta density; sn's
# pc.sn prior from R-INLA's table (data/pc-sn-table.txt); powerlogit's table
# with its exact standardisation (fix/050-powerlogit-not-standardised); gevit's and cgevit's
# arithmetic. The quantiles of cgevit's fitted values, of a decreasing map,
# are the predictor's at 1 - p mapped, as in R-INLA with the fixes
# (fix/049-decreasing-link-quantiles). The beta likelihood's loga link and bgev with covariates are R-INLA's
# bit for bit too.
const M16_EXACT = ("loga", "sslogit", "sn", "powerlogit", "powerlogit_nointercept", "gevit", "cgevit", "beta_loga",
                   "bgev_covariates")
m16_tolerances(name) = parity(name in M16_EXACT ? (summary = 0.0, hyper = 0.0, mlik = 0.0) :
                              (summary = 1e-4, hyper = 1e-3, mlik = 1e-3), family_standalone(name))

@testset "M16 inla end to end, INLACompat (link $name)" for name in M16_LINK_GOLDENS
    g, formula, df, kwargs = m16_link_spec(name)
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0)
    # Fitted values under INLACompat come from R-INLA's link tables.
    o = g.output
    m16_compare(r, o; m16_tolerances(name)..., fitted = o.summary_fitted_values)
end

@testset "M16 exact numerics end to end (link $name)" for name in ("sslogit", "powerlogit", "sn", "gevit", "loga")
    g, formula, df, kwargs = m16_link_spec(name)
    o = g.output
    r = inla(formula, df; kwargs..., cmin = 0)
    # R-INLA's powerlogit and sn links interpolate tables (its powerlogit
    # standardisation is off by 0.2-0.3% in sd); the exact links and mixture
    # summaries move the posterior by a few percent of an sd at most.
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = 3e-2, columns = M16_SUMMARY_COLUMNS)
    d = r.theta.mode.θ .- gvec(o.mode.theta)
    @test sqrt(d' * (gmatrix(o.misc.cov_intern) \ d)) < 0.05
end

@testset "M16 front end: links and bgev covariates through formulas" begin
    g, _, df, _ = m16_link_spec("cgevit")
    r = inla(@inlaformula(y ~ 0 + x), df; family = Likelihood(Binomial; link = CGEVitLink()), Ntrials = :Ntrials, numerics = INLACompat(), cmin = 0)
    @test summary_agrees(r.summary_fixed, g.output.summary_fixed; tol = parity(0.0, 1e-4))
    @test r.summary_hyperpar.name == ["Link cgev tail", "cgev p0"]
    g2, _, df2, _ = m16_link_spec("bgev_covariates")
    r2 = inla(@inlaformula(y ~ 1 + x), df2; family = BlendedGEV, aux = (spread_x1 = :s1, spread_x2 = :s2, tail_x1 = :t1), numerics = INLACompat(), cmin = 0)
    @test summary_agrees(r2.summary_hyperpar, g2.output.summary_hyperpar; tol = parity(0.0, STANDALONE_STAGE.hyper))
    @test_throws ArgumentError compile(StatsModels.@formula(y ~ 1 + x), df2; family = Likelihood(BlendedGEV), aux = (spread_x1 = :s1,))
end
