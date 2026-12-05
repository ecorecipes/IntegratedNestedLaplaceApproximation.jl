# R-INLA's survival likelihoods in their tails (test/reference/R/compat_survival_tails.R). R-INLA computed the
# censored and truncated terms from differences of CDFs clamped to [ε, 1 - ε], which lose their digits where S or F
# is small; its fork's fix 126
# (https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss) takes them from each
# family's log survival function, and fix 127
# (https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf) lognormalsurv's from the
# exact normal distribution function. INLACompat follows both; ExactNumerics computes the terms exactly.

using DataFrames: DataFrame
using Distributions: logccdf

function tails_golden(name)
    g = load_golden("compat_survival_tails_" * name)
    d = g.inputs.data
    y = [SurvivalTime(t, Int(e); time2 = t2, truncation = tr)
         for (t, e, t2, tr) in zip(gvec(d.time), gvec(d.event), gvec(d.time2), gvec(d.truncation))]
    return g, DataFrame(y = y, x = gvec(d.x))
end

function late_entry_golden(unit)
    g = load_golden("compat_survival_late_entry_" * unit)
    d = g.inputs.data
    y = [SurvivalTime(t, Int(e); truncation = s) for (t, e, s) in zip(gvec(d.stop), gvec(d.event), gvec(d.start))]
    return g, DataFrame(y = y, x = gvec(d.x), id = Int.(gvec(d.id)))
end

const SURVIVAL_TAILS = ("loglogistic" => LogLogistic, "gamma" => Gamma, "lognormal" => LogNormal)
const LATE_ENTRY_FRAILTY = IID(; precision = PCPrecision(1, 0.01))

# Data from the model and late entries at S(t0) = 1e-9 (1e-6 to 6e-8 at the posterior mode), each followed by an
# event, a censoring, an interval, a left-censoring or an event in a known interval.
@testset "survival tails: late entries, INLACompat bit for bit (compat_survival_tails_$name)" for (name, F) in
        SURVIVAL_TAILS
    g, df = tails_golden(name)
    r = inla(@inlaformula(y ~ 1 + x), df; family = F, numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, g.output; name = "compat_survival_tails_" * name)
    e = inla(@inlaformula(y ~ 1 + x), df; family = F, cmin = 0)
    @test maximum(abs.(e.summary_fixed.mean .- r.summary_fixed.mean) ./ r.summary_fixed.sd) < 0.02
    @test maximum(abs.(e.summary_hyperpar.mean .- r.summary_hyperpar.mean) ./ r.summary_hyperpar.sd) < 0.02
end

# Recurrent events in calendar time, left-truncated at each interval's start, with a frailty: 127 of the 354
# intervals start with S(t0) below 1e-6 at the posterior mode, 87 below 1e-12.
@testset "survival tails: recurrent events in calendar time, INLACompat bit for bit ($unit)" for unit in
        ("days", "years")
    g, df = late_entry_golden(unit)
    r = inla(@inlaformula(y ~ 1 + x + f(id, LATE_ENTRY_FRAILTY)), df; family = Weibull, numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, g.output; name = "compat_survival_late_entry_" * unit)
end

# The same data in days and in years are the same model (up to the rounding of the times in years): the shape, the
# frailty's precision and the slope agree, and the marginal likelihoods differ by the Jacobian of the 314 events,
# 314 log 365.25. R-INLA's clamped arithmetic fitted other models in the two units (the fork's program before fix
# 126: a frailty precision of 49 in days and 51 in years, where it is 1.04).
@testset "survival tails: the same fit in days and in years ($(nameof(typeof(numerics))))" for numerics in
        (INLACompat(), ExactNumerics())
    fit(unit) = inla(@inlaformula(y ~ 1 + x + f(id, LATE_ENTRY_FRAILTY)), last(late_entry_golden(unit));
                     family = Weibull, numerics, cmin = 0)
    days, years = fit("days"), fit("years")
    @test days.summary_hyperpar.mean ≈ years.summary_hyperpar.mean rtol = 1e-3
    @test days.summary_hyperpar.sd ≈ years.summary_hyperpar.sd rtol = 1e-2
    @test days.summary_fixed.mean[2] ≈ years.summary_fixed.mean[2] rtol = 1e-3
    events = count(y -> y.event == 1, last(late_entry_golden("days")).y)
    @test events == 314
    @test years.mlik.integration - days.mlik.integration ≈ events * log(365.25) atol = 0.01
end

# The terms themselves, deep in the tails, where R-INLA's clamped differences of CDFs were noise or constant:
# INLACompat's (R-INLA's with the fixes) and ExactNumerics' agree to rounding.
@testset "survival tails: the terms deep in the tails" begin
    weibull = Likelihood(Weibull; survival = true)
    θ = [-2.0]                                       # the shape exp(-0.2)
    α = exp(-0.2)
    at(H, η) = (H / exp(η))^(1 / α)                  # the time of cumulative hazard H
    compat(ℓ, y, η, θ) = loglik(ℓ, y, η, θ, (scale = 1.0,), INLACompat())
    exact(ℓ, y, η, θ) = loglik(ℓ, y, η, θ, (scale = 1.0,))
    cases = [SurvivalTime(at(46.05, 0.4), 0),                                 # S(t) = 1e-20
             SurvivalTime(at(69.1, 0.4) * 1.01, 1; truncation = at(69.1, 0.4)), # an event after S(t0) = 1e-30
             SurvivalTime(at(69.1, 0.4) * 1.05, 0; truncation = at(69.1, 0.4)), # censored after S(t0) = 1e-30
             SurvivalTime(at(34.5, 0.4), 3; time2 = at(36.0, 0.4)),             # an interval at S = 1e-15
             SurvivalTime(at(2e-9, 0.4), 2),                                    # left-censored, F = 2e-9
             SurvivalTime(at(36.0, 0.4), 4; time2 = at(40.0, 0.4), truncation = at(34.5, 0.4))]
    for y in cases
        @test compat(weibull, y, 0.4, θ) ≈ exact(weibull, y, 0.4, θ) rtol = 1e-10
    end
    @test compat(weibull, cases[1], 0.4, θ) ≈ -46.05 rtol = 1e-12
    # A left-censoring with F below ε = 0.001 FLT_EPSILON keeps R-INLA's floor of an interval's probability.
    @test compat(weibull, SurvivalTime(at(1e-12, 0.4), 2), 0.4, θ) ≈ log(0.001 * eps(Float32)) rtol = 1e-14
    # An infinite rate leaves the censored terms finite: log S is bounded below at -floatmax.
    @test compat(weibull, SurvivalTime(2.0, 0), 800.0, θ) == -floatmax(Float64)
    @test compat(weibull, SurvivalTime(2.0, 0; truncation = 1.0), 800.0, θ) == 0.0
    # lognormalsurv's tails from the exact normal distribution function (fix 127; R-INLA's approximation of Φ gave
    # -17.05 at 5 sd), the gamma families' from Rmath's log upper tail.
    lognormal = Likelihood(LogNormal; survival = true)
    @test compat(lognormal, SurvivalTime(exp(5.0), 0), 0.0, [0.0]) ≈ logccdf(Normal(), 5.0) rtol = 1e-13
    for y in (SurvivalTime(exp(6.0), 0), SurvivalTime(exp(5.5), 1; truncation = exp(5.0)), SurvivalTime(exp(-5.0), 2))
        @test compat(lognormal, y, 0.0, [0.3]) ≈ exact(lognormal, y, 0.0, [0.3]) rtol = 1e-10
    end
    gamma = Likelihood(Gamma; survival = true)
    for y in (SurvivalTime(30.0, 0), SurvivalTime(31.0, 1; truncation = 30.0), SurvivalTime(0.01, 2),
              SurvivalTime(25.0, 3; time2 = 30.0))
        @test compat(gamma, y, 0.5, [1.2]) ≈ exact(gamma, y, 0.5, [1.2]) rtol = 1e-10
    end
end
