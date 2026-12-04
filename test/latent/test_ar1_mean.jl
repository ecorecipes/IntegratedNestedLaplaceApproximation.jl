# R-INLA's ar1 with its third hyperparameter, the mean
# (test/reference/R/ar1_mean.R): free in a stochastic volatility model
# (Ravishanker, Raman and Soyer's simulated example) and on replicated Poisson
# counts with another prior and initial value, and fixed at 1.5 beside an
# intercept. INLACompat follows R-INLA bit for bit; ExactNumerics within
# AR1_MEAN_EXACT of R-INLA's posterior sds.
using DataFrames: DataFrame
using Distributions: MvNormal, logpdf
using IntegratedNestedLaplaceApproximation: LatentTerm, bind, has_prior_mean, hyperparameters, log_normalizing_constant,
    nhyper, precision, prior_linear_term, prior_mean, LatentGaussianModel, FixedEffects, ObservationBlock, bind_values,
    component_theta, initial_theta, compat_prior_mean
using SparseArrays: sparse

@testset "ar1 mean: the model" begin
    m = AR1(5)
    hs = hyperparameters(m)
    @test [h.name for h in hs] == ["Log precision", "Rho_intern", "Mean"]
    @test hs[3].fixed && hs[3].initial == 0 && hs[3].prior == GaussianPrior(0.0, 1.0)
    @test hs[3].transform == IdentityTransform()
    # A mean fixed at zero leaves the model as it was; free or fixed elsewhere,
    # x ~ N(μ1, Q⁻¹).
    @test !has_prior_mean(m)
    free = AR1(5; mean = (fixed = false,))
    @test has_prior_mean(free) && has_prior_mean(AR1(5; mean = (initial = 1.5,)))
    θ = [0.3, 1.2, -2.0]
    @test prior_mean(free, θ) == fill(-2.0, 5)
    @test precision(free, θ) == precision(m, θ[1:2])
    # Replicated: the linear term Qμ and the constant log N(0; μ, Q⁻¹) of both blocks.
    t = LatentTerm("t", free; nrep = 2)
    Q = Matrix(precision(t, θ))
    μ = fill(-2.0, 10)
    @test first(prior_linear_term(t, θ)) ≈ Q * μ rtol = 1e-14
    @test log_normalizing_constant(t, θ) ≈ logpdf(MvNormal(μ, Symmetric(inv(Q))), zeros(10)) rtol = 1e-12
    @test nhyper(bind(free, 7)) == 3 && !bind(free, 7).mean.fixed
end

# The prior mean that INLACompat's VB correction takes (GMRFLib_prior_mean_get)
# repeats a term's mean over its groups and replicates, as the linear term
# does: an ar1 with groups and replicates, and an mec with replicates.
@testset "ar1 mean: the VB correction's prior mean over groups and replicates" begin
    w = [0.2, 1.1, -0.4]
    terms = [LatentTerm("t", AR1(4; mean = (initial = 0.7,)); group = GroupAR1(2), nrep = 3),
             LatentTerm("w", bind_values(MEC(; mean_x = (initial = 0.5,)), w); nrep = 2)]
    n = 4 * 2 * 3 + 3 * 2
    model = LatentGaussianModel(terms, FixedEffects(["(Intercept)"]), sparse([ones(1, n) 1.0]),
                                [ObservationBlock(Likelihood(Poisson), [1], [2.0])])
    full = component_theta(model, initial_theta(model))
    μ = compat_prior_mean(model, full)
    @test μ[model.ranges[1]] == fill(0.7, 24)
    @test μ[model.ranges[2]] == repeat(prior_mean(terms[2].model, full[3], INLACompat()), 2)
    @test μ[model.ranges[2]] == last(prior_linear_term(terms[2], full[3], INLACompat()))
end

const AR1_MEAN_CASES = (
    (name = "ar1_mean_stochvol", family = StochVol(Normal),
     formula = @inlaformula(ret ~ 0 + f(time, AR1(; precision = LogGamma(1, 1e-4), mean = (fixed = false,)))),
     data = d -> DataFrame(time = Int.(gvec(d.time)), ret = gvec(d.ret))),
    (name = "ar1_mean_replicate", family = Poisson(),
     formula = @inlaformula(y ~ 0 + f(t, AR1(; mean = (fixed = false, initial = 0.5, prior = GaussianPrior(1, 0.5)));
                                      replicate = r)),
     data = d -> DataFrame(t = Int.(gvec(d.t)), r = Int.(gvec(d.r)), y = Int.(gvec(d.y)))),
    (name = "ar1_mean_fixed", family = Normal(),
     formula = @inlaformula(y ~ 1 + x + f(t, AR1(; mean = (initial = 1.5, fixed = true)))),
     data = d -> DataFrame(t = Int.(gvec(d.t)), x = gvec(d.x), y = gvec(d.y))))

# ExactNumerics against R-INLA, in its posterior sds: the largest gaps
# measured (2026-12-04) are 0.004 (stochvol), 0.002 (replicate) and 0.002
# (fixed) for the summaries and hyperparameters.
const AR1_MEAN_EXACT = 0.05

@testset "ar1 mean: $(case.name)" for case in AR1_MEAN_CASES
    g = load_golden(case.name)
    o = g.output
    df = case.data(g.inputs.data)
    r = inla(case.formula, df; family = case.family, numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, o)
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    e = inla(case.formula, df; family = case.family, cmin = 0)
    for part in (:summary_fixed, :summary_hyperpar, :summary_linear_predictor)
        haskey(o, part) || continue
        @test table_gaps(getproperty(e, part), o[part]).gap < AR1_MEAN_EXACT
    end
    for (term, df) in e.summary_random
        @test table_gaps(df, o.summary_random[Symbol(term)]).gap < AR1_MEAN_EXACT
    end
end
