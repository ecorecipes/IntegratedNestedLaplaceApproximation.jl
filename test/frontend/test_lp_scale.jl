# inla()'s lp_scale and control_lp_scale: R-INLA's lp.scale, hyperparameters
# βₖ that scale the offset-free linear predictor of groups of observations in
# the likelihood (test/reference/R/lp_scale.R).
using DataFrames: DataFrame

const LP_SCALE = load_golden("lp_scale")

function lp_scale_data()
    d = LP_SCALE.inputs.data
    return DataFrame(x = gvec(d.x), E = gvec(d.E), o = gvec(d.o), t = Int.(gvec(d.t)),
                     g = [isnan(v) ? missing : Int(v) for v in gvec(d.g)], y = gvec(d.y), z = gvec(d.z), N = gvec(d.N),
                     k = gvec(d.k))
end

# The golden's fits (golden_inla: TAUCS, cmin = 0).
function lp_scale_fit(name; numerics = INLACompat())
    df = lp_scale_data()
    fit(formula; kwargs...) = inla(formula, df; numerics = numerics, cmin = 0, lp_scale = :g, kwargs...)
    name === :poisson && return fit(@inlaformula(y ~ 1 + x + f(t, IID())); family = Poisson(), E = :E, offset = :o,
                                    dic = true, cpo = true, waic = true)
    name === :control && return fit(@inlaformula(y ~ 1 + x); family = Poisson(), E = :E, offset = :o,
                                    control_lp_scale = (hyper = (theta1 = (prior = GaussianPrior(1, 1),),
                                                                 theta2 = (initial = 0.5, fixed = true)),))
    name === :gaussian && return fit(@inlaformula(z ~ 1 + x); family = Normal())
    return fit(@inlaformula(k ~ 1 + x); family = Binomial(), Ntrials = :N)
end

# Without INLACompatGPL the fits agree with R-INLA's to 1e-2 at most in the
# summaries (relative, by column), 8e-4 in θ̂ and 2e-4 in the marginal
# likelihoods; the standalone tolerances are 3 times those.
const LP_PARITY = parity(0.0, 3e-2)
lp_close(a, b; rtol = LP_PARITY) =
    iszero(rtol) ? length(a) == length(b) && all(x == y || isnan(x) && isnan(y) for (x, y) in zip(a, b)) :
    isapprox(a, b; rtol = rtol, nans = true)
lp_table(ours, golden) = all(lp_close(Float64.(ours[!, c]), gvec(golden.data[Symbol(c)])) for c in String.(golden.columns))
lp_scale_numbers(ours, golden) = lp_close(Float64[ismissing(v) ? NaN : v for v in vcat(ours)], gvec(golden))

@testset "lp_scale: R-INLA's lp.scale bit for bit ($name)" for name in (:poisson, :control, :gaussian, :binomial)
    o = LP_SCALE.output[name]
    r = lp_scale_fit(name)
    if TEST_GPL
        test_bit_for_bit(r, o)
    else
        for part in (:summary_fixed, :summary_hyperpar, :internal_summary_hyperpar, :summary_linear_predictor,
                     :summary_fitted_values)
            haskey(o, part) && @test lp_table(getproperty(r, part), o[part])
        end
        @test lp_close(r.theta.best_θ, gvec(o.mode.theta); rtol = parity(0.0, 3e-3))
        @test lp_close(collect(values(r.mlik)), gvec(o.mlik); rtol = parity(0.0, 1e-3))
    end
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    if name === :poisson
        @test lp_table(r.summary_random["t"], o.summary_random.t)
        @test all(lp_scale_numbers(getproperty(r.dic, k), o.dic[Symbol(replace(String(k), "_" => "."))])
                  for k in (:dic, :p_eff, :mean_deviance, :deviance_mean, :local_dic, :local_p_eff))
        @test all(lp_scale_numbers(getproperty(r.waic, k), o.waic[Symbol(replace(String(k), "_" => "."))])
                  for k in (:waic, :p_eff, :local_waic, :local_p_eff))
        @test lp_scale_numbers(r.cpo.cpo, o.cpo[:cpo]) && lp_scale_numbers(r.cpo.pit, o.cpo[:pit])
    end
end

@testset "lp_scale: the model" begin
    r = lp_scale_fit(:poisson; numerics = ExactNumerics())
    model = r.compiled.model
    # The scales come last among the hyperparameters, as in R-INLA.
    @test r.summary_hyperpar.name == ["Precision for t", "beta[1] for lp_scale", "beta[2] for lp_scale"]
    @test model.observations[1].lp_scale == [fill(1, 20); fill(2, 20); fill(0, 20)]
    # Close to INLACompat's (R-INLA's) fit
    c = lp_scale_fit(:poisson)
    @test r.summary_hyperpar.mean ≈ c.summary_hyperpar.mean rtol = 2e-2
    @test r.summary_fixed.mean ≈ c.summary_fixed.mean rtol = 2e-2
    # The likelihood takes offset + βₖ (Ax): at β = 1 the model is the unscaled one.
    df = lp_scale_data()
    fixed = inla(@inlaformula(y ~ 1 + x + f(t, IID())), df; family = Poisson(), E = :E, offset = :o, lp_scale = :g,
                 control_lp_scale = (hyper = (theta1 = (initial = 1.0, fixed = true), theta2 = (initial = 1.0, fixed = true)),))
    plain = inla(@inlaformula(y ~ 1 + x + f(t, IID())), df; family = Poisson(), E = :E, offset = :o)
    @test fixed.summary_fixed.mean ≈ plain.summary_fixed.mean rtol = 1e-10
    @test fixed.mlik.integration ≈ plain.mlik.integration rtol = 1e-10
    # The reported linear predictor and fitted values stay unscaled, as in R-INLA.
    @test r.summary_fitted_values[!, "0.5quant"] ≈ exp.(r.summary_linear_predictor[!, "0.5quant"]) rtol = 1e-10
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + x), df; family = Poisson(), E = :E, lp_scale = df.x)

    # ImplicitGradient must account for lp_scale (INLA-002): verify against central FD
    lp = IntegratedNestedLaplaceApproximation.LogPosterior(model; numerics = ExactNumerics(), cmin = 0)
    h = 1e-5
    for θ_test in ([1.0, 1.0, 1.0], [1.0, 0.7, 1.3], [0.5, 1.2, 0.6])
        g_imp = IntegratedNestedLaplaceApproximation.gradient(
            IntegratedNestedLaplaceApproximation.ImplicitGradient(), lp, θ_test
        )
        g_fd = [begin
            e = zeros(length(θ_test)); e[j] = h
            (IntegratedNestedLaplaceApproximation.log_posterior(lp, θ_test .+ e) -
             IntegratedNestedLaplaceApproximation.log_posterior(lp, θ_test .- e)) / (2h)
        end for j in eachindex(θ_test)]
        @test isapprox(g_imp, g_fd; rtol = 1e-4, atol = 1e-6)
    end
end
