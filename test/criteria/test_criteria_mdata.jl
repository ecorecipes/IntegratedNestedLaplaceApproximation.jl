# Model criteria of the families with MData responses
# (test/reference/R/likelihood_families_mdata.R): DIC, WAIC, CPO/PIT and
# deviance residuals at R-INLA's stored configurations. Uses
# golden_criteria_inputs, agrees and rname (test_criteria.jl).
@isdefined(mdata_family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens_mdata.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))
using IntegratedNestedLaplaceApproximation: rinla_saturation_search, saturated_loglik, foreach_observation,
    ObservationTerm, aux_defaults

# R-INLA's search for the saturated log-likelihood (rinla_saturation_search)
# fails at some configurations of nmix and nmixnb, where the log-likelihood
# turns linear for large x, and of 0binomial, where it approaches its supremum
# 0 as x → -∞: its steps grow to thousands and it ends on the last finite
# value before the log-likelihood becomes NaN, far below the maximum (and
# R-INLA's dic.sat of the nmix golden is negative), at a value that changes
# with the last bits of the log-likelihood. The port maximises there instead.
# Its saturated deviances and residuals are compared with R-INLA's on the
# rows where R-INLA's search works, and its own values are checked to be
# maxima. R-INLA's failed rows are those where its search, run by the port at
# R-INLA's configurations, fails.
const SATURATED_DIC = (:dic_sat, :mean_deviance_sat, :deviance_mean_sat, :family_dic_sat, :local_dic_sat)

# The rows and terms where R-INLA's search fails at the configurations θs.
function failed_saturation(model, θs)
    failed = Tuple{Int, ObservationTerm}[]
    for θ in θs
        foreach_observation(model, θ, INLACompat()) do row, t
            rinla_saturation_search(t, INLACompat()).failed && push!(failed, (row, t))
        end
    end
    return failed
end

# Tolerances: the inflated, N-mixture and occupancy families' log-likelihoods
# (and CDFs) are R-INLA's bit for bit under INLACompat, and so are their
# criteria, with R-INLA's weights (rinla_configuration_weights,
# test_criteria.jl). Families computed otherwise, and all of them without
# INLACompatGPL, agree to rounding, amplified in the local deviances and in
# the saturated deviances (whose Newton search amplifies the last bits of the
# log-likelihood).
function mdata_criteria_tolerance(name, k)
    local_value = startswith(string(k), "local")
    t = (rtol = local_value ? 1e-8 : k in SATURATED_DIC ? 1e-9 : 1e-10, atol = local_value ? 1e-9 : 0.0)
    return name in MDATA_COMPAT_ARITHMETIC ? parity((rtol = 0.0, atol = 0.0), t) : t
end
mdata_criteria_rtol(name) = name in MDATA_COMPAT_ARITHMETIC ? parity(0.0, 1e-9) : 1e-9

@testset "Criteria of families with MData responses ($name)" for name in MDATA_FAMILY_GOLDENS
    g, formula, df, kwargs = mdata_family_spec(name)
    model = compile(formula, df; kwargs...).model
    o = g.output
    gi = golden_criteria_inputs(o, model)
    lpm = o.summary_linear_predictor.data
    moments = collect(zip(gvec(lpm[:mean]), gvec(lpm[:sd])))
    criteria(m) = model_criteria(m, gi.θ, gi.mean, gi.sd, gi.w, gvec(o.mode.theta), moments, INLACompat();
                                 dic = true, waic = true, cpo = true)
    c = criteria(model)
    θmode = gvec(o.mode.theta)
    failed = failed_saturation(model, [gi.θ; [θmode]])
    rows = sort(unique(first.(failed)))
    @test isempty(rows) == !(name in ("0binomial", "nmix", "nmixnb"))
    for (k, v) in pairs(c.dic)
        !isempty(rows) && k in SATURATED_DIC && continue
        @test agrees(v, o.dic[rname(k)]; mdata_criteria_tolerance(name, k)...)
    end
    for (k, v) in pairs(c.waic)
        @test agrees(v, o.waic[rname(k)]; mdata_criteria_tolerance(name, k)...)
    end
    rtol = mdata_criteria_rtol(name)
    for k in (:cpo, :failure)
        @test agrees(c.cpo[k], o.cpo[k]; rtol = rtol, atol = 1e-300)
    end
    @test agrees(c.po.po, o.po.po; rtol = rtol)
    residuals = gvec(o.residuals.deviance_residuals)
    residual_rtol = name in MDATA_COMPAT_ARITHMETIC ? parity(0.0, 1e-8) : 1e-8
    # The PIT values are the CDF's (for 1poisson, R-INLA's with the fixes,
    # fix/011-pit-zero-truncated-poisson); nmix, nmixnb and occupancy have no CDF, and no PIT values
    # (NA, fix/019-pit-zero-without-cdf).
    @test agrees(c.cpo.pit, o.cpo.pit; rtol = rtol, atol = 1e-300)
    isempty(rows) && @test agrees(c.residuals, residuals; rtol = residual_rtol)
    if !isempty(rows)
        ok = setdiff(1:npredictor(model), rows)
        R(k) = gvec(o.dic[rname(k)])
        @test length(rows) < length(ok)
        okt = name in MDATA_COMPAT_ARITHMETIC ? parity((rtol = 0.0, atol = 0.0), (rtol = 1e-8, atol = 1e-9)) :
              (rtol = 1e-8, atol = 1e-9)
        @test agrees(c.dic.local_dic_sat[ok], R(:local_dic_sat)[ok]; okt...)
        @test agrees(c.residuals[ok], residuals[ok]; rtol = okt.rtol)
        # R-INLA's family DIC with its failed rows replaced by ours.
        corrected = only(R(:family_dic_sat)) - sum(R(:local_dic_sat)[rows]) + sum(c.dic.local_dic_sat[rows])
        @test only(c.dic.family_dic_sat) ≈ corrected rtol = 1e-8
        # Where R-INLA's search fails, our saturated log-likelihoods are maxima.
        for (_, t) in failed
            grid = maximum(x -> isfinite(t(x)) ? t(x) : -Inf, -30:0.01:30)
            @test grid - 1e-9 <= saturated_loglik(t, INLACompat()) <= grid + 1e-4
        end
    end
end

@testset "Saturated log-likelihood: R-INLA's search and its safeguard" begin
    term(ℓ, y; θ = Float64[], aux = (;), numerics = nothing) =
        ObservationTerm(ℓ, y, 0.0, θ, merge(aux_defaults(ℓ), aux), 1.0, numerics)
    # A Poisson zero: R-INLA's search works, and its ridge stops at about
    # -7e-4 under INLACompat; other numerics maximise, to 0.
    t = term(Likelihood(Poisson), 0.0)
    @test !rinla_saturation_search(t, INLACompat()).failed
    @test saturated_loglik(t, INLACompat()) == rinla_saturation_search(t, INLACompat()).value
    @test -1e-11 < saturated_loglik(t, ExactNumerics()) <= 0
    # An nmix site whose search, from x = -0.19 at a log-likelihood of -3.81,
    # jumps to x = 8.4 (-19.2) and then to -2259, where p rounds to 0.
    ℓ = Likelihood(NMixture(Poisson()); covariates = 2)
    site(numerics) = term(ℓ, MData([NaN, 0, 0, 1], [1.0, -0.6286]); θ = [1.5911, 0.4298], numerics = numerics)
    search = rinla_saturation_search(site(INLACompat()), INLACompat())
    @test search.failed && search.value < -19
    for (numerics, t) in ((INLACompat(), site(INLACompat())), (ExactNumerics(), site(nothing)))
        @test saturated_loglik(t, numerics) ≈ maximum(t, -10:1e-4:10) atol = 1e-8
    end
end
