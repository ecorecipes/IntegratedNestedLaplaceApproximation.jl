# Bayesian model averaging and INLA within Metropolis–Hastings (R's INLABMA):
# GridMarginal, AveragedFits and MetropolisFits checked exactly on
# constructed cases, Gaussian regressions whose observation precision is
# fixed, for which INLA's fits, marginal likelihoods and so the weights are
# exact; and against R's INLABMA on the proper CAR model of the SIDS data
# (test/reference/R/inlabma_sids.R).
using DataFrames: DataFrame
using Distributions: Dirac, LogitNormal, MixtureModel, MvNormal, Normal, Uniform, cdf, logpdf, mode, pdf, probs,
    quantile
using IntegratedNestedLaplaceApproximation: INLAResult, log_integral
using LinearAlgebra: Symmetric, Diagonal, I, cholesky, logdet
using LogExpFunctions: logit
using QuadGK: quadgk
using Random: Xoshiro

@testset "model averaging: GridMarginal" begin
    # A Gaussian log density on a grid: the spline reproduces it, so the
    # marginal is the Gaussian truncated 8 sds out.
    m, s, shift = 0.3, 0.7, 12.5
    x = range(m - 8s, m + 8s; length = 33)
    g = GridMarginal(x, [shift - (t - m)^2 / (2s^2) for t in x])
    exact = Normal(m, s)
    @test mean(g) ≈ m atol = 1e-12
    @test std(g) ≈ s rtol = 1e-12
    @test mode(g) ≈ m atol = 1e-12
    for t in (m - 2s, m - 0.3s, m + 1.1s, m + 3s)
        @test pdf(g, t) ≈ pdf(exact, t) rtol = 1e-12
        @test cdf(g, t) ≈ cdf(exact, t) atol = 1e-13
    end
    for p in (0.025, 0.25, 0.5, 0.9, 0.975)
        @test quantile(g, p) ≈ quantile(exact, p) atol = 1e-11
    end
    @test log_integral(g) ≈ shift + log(s * sqrt(2π)) rtol = 1e-13
    @test pdf(g, m + 9s) == 0 && cdf(g, m - 9s) == 0 && cdf(g, m + 9s) == 1
    @test quantile(g, 0) == minimum(x) && quantile(g, 1) == maximum(x)
    @test summarise(g).quant0_975 ≈ quantile(exact, 0.975) atol = 1e-11
    # Points with log density -Inf are left out; unsorted points are sorted.
    h = GridMarginal([1.0, 0.0, 2.0, 3.0, 1.5], [-0.5, 0.0, -Inf, -1.0, -0.6])
    @test h.x == [0.0, 1.0, 1.5, 3.0]
    @test_throws ArgumentError GridMarginal([0.0, 1.0], [0.0, -Inf])
    @test_throws ArgumentError GridMarginal([0.0, 1.0, 2.0], [0.0, NaN, 1.0])
end

# A Gaussian regression with its observation precision fixed at τ, and
# proper priors on both coefficients: given τ, INLA's posterior of β and its
# marginal likelihood are exact,
#     β | y, τ ~ N(A⁻¹τXᵀy, A⁻¹), A = P + τXᵀX,    y | τ ~ N(0, I/τ + XP⁻¹Xᵀ).
const MA_X = [round(-1 + 2 * (i - 1) / 19 + 0.1 * sin(7i); digits = 4) for i in 1:20]
const MA_Y = [round(1 + 0.5 * x + sin(3i); digits = 4) for (i, x) in enumerate(MA_X)]
const MA_DATA = DataFrame(x = MA_X, y = MA_Y)
const MA_P = Diagonal([0.001, 0.001])

ma_fit(b) = inla(@inlaformula(y ~ 1 + x), MA_DATA;
                 family = Likelihood(Normal; precision = (value = exp(b), fixed = true)),
                 control_fixed = (prec_intercept = 0.001,))

function ma_exact(b)
    τ, X = exp(b), [ones(20) MA_X]
    A = MA_P + τ * X' * X
    mean_β = A \ (τ * X' * MA_Y)
    mlik = logpdf(MvNormal(zeros(20), Symmetric(I / τ + X * inv(MA_P) * X')), MA_Y)
    return (mean = mean_β, sd = sqrt.(diag(inv(A))), mlik = mlik)
end

const MA_PRIOR = Normal(0.5, 1.0)

@testset "model averaging: AveragedFits on exact fits" begin
    values = collect(range(-1.0, 2.0; length = 25))
    fits = [ma_fit(b) for b in values]
    exact = ma_exact.(values)
    @test [r.mlik.integration for r in fits] ≈ [e.mlik for e in exact] rtol = 1e-12
    a = AveragedFits(fits, values; prior = MA_PRIOR)
    logpost = [e.mlik + logpdf(MA_PRIOR, b) for (e, b) in zip(exact, values)]
    w = exp.(logpost .- maximum(logpost))
    w ./= sum(w)
    @test a.weights ≈ w rtol = 1e-10
    @test a.logposterior ≈ logpost rtol = 1e-12
    # The averaged posterior of β: the mixture of the conditional Gaussians.
    μ = sum(w[k] * exact[k].mean for k in eachindex(w))
    m2 = sum(w[k] * (exact[k].sd .^ 2 .+ exact[k].mean .^ 2) for k in eachindex(w))
    @test a.summary_fixed.mean ≈ μ rtol = 1e-10
    @test a.summary_fixed.sd ≈ sqrt.(m2 .- μ .^ 2) rtol = 1e-9
    slope = a.marginals_fixed["x"]
    @test slope isa MixtureModel
    @test probs(slope) ≈ w rtol = 1e-10
    @test mean(slope) ≈ μ[2] rtol = 1e-10
    # The parameter's posterior from the spline through the log posterior,
    # and the marginal likelihood with it integrated out over the grid's range.
    @test a.parameter isa GridMarginal && a.parameter.x == values
    exact_logpost(b) = ma_exact(b).mlik + logpdf(MA_PRIOR, b)
    top = maximum(logpost)
    K = first(quadgk(b -> exp(exact_logpost(b) - top), first(values), last(values); rtol = 1e-12))
    @test a.mlik ≈ top + log(K) atol = 1e-4
    m1 = first(quadgk(b -> b * exp(exact_logpost(b) - top), first(values), last(values); rtol = 1e-12))
    @test mean(a.parameter) ≈ m1 / K atol = 1e-4
    # Priors as functions, vectors and constants agree; a fit function fits each value.
    lp = logpdf.(MA_PRIOR, values)
    @test AveragedFits(fits, values; prior = b -> logpdf(MA_PRIOR, b)).weights == a.weights
    @test AveragedFits(fits, values; prior = lp).weights == a.weights
    @test AveragedFits(fits, values; prior = 0.0).weights == AveragedFits(fits, values).weights
    @test AveragedFits(ma_fit, values[1:3]; prior = MA_PRIOR).logposterior == a.logposterior[1:3]
    # A value with log marginal likelihood -Inf gets weight 0 and is left out of the mixture.
    z = AveragedFits(fits[1:5], values[1:5]; mlik = (r, b) -> b == values[3] ? -Inf : r.mlik.integration)
    @test z.weights[3] == 0 && length(z.merged.fits) == 4 && z.parameter.x == values[[1, 2, 4, 5]]
    # One value of positive probability: its point mass.
    single = AveragedFits(fits[1:2], values[1:2]; mlik = (r, b) -> b == values[2] ? -Inf : r.mlik.integration)
    @test single.parameter == Dirac(values[1]) && single.weights == [1.0, 0.0] && isnan(single.mlik)
    @test_throws DimensionMismatch AveragedFits(fits, values[1:3])
    @test propertynames(a) ⊇ (:summary_fixed, :marginals_fixed, :weights, :parameter)
end

# The chain step by step, as MetropolisFits draws it: the proposal, then
# (inside the prior's support) the uniform deciding the move. The states
# after each step, and the proposals.
function ma_chain(rng, target, init, proposal, total)
    b, ℓ = init, target(init)
    states, proposals = Float64[], Float64[]
    for _ in 1:total
        q = proposal(b)
        b′ = rand(rng, q)
        push!(proposals, b′)
        ℓ′ = target(b′)
        if ℓ′ > -Inf && log(rand(rng)) < ℓ′ - ℓ + logpdf(proposal(b′), b) - logpdf(q, b′)
            b, ℓ = b′, ℓ′
        end
        push!(states, b)
    end
    return states, proposals
end

@testset "model averaging: MetropolisFits" begin
    cache = Dict{Float64, INLAResult}()
    fit(b) = get!(() -> ma_fit(b), cache, b)
    target(b) = (lp = logpdf(Uniform(-1, 2.5), b); lp == -Inf ? -Inf : fit(b).mlik.integration + lp)
    proposal(b) = Normal(b, 0.4)
    c = MetropolisFits(Xoshiro(7), fit, 0.5; proposal, prior = Uniform(-1, 2.5), n = 15, burnin = 6, thin = 2)
    states, _ = ma_chain(Xoshiro(7), target, 0.5, proposal, 36)
    @test c.samples == states[8:2:36]
    @test c.accepted == [states[1] != 0.5; states[2:end] .!= states[1:(end - 1)]]
    @test length(c.accepted) == 36 && length(c.fits) == 15 && c.errors == 0
    @test c.logposterior == target.(c.samples)
    # The posterior of β: the conditional fits averaged over the kept draws.
    @test c.summary_fixed.mean ≈ sum(fit(b).summary_fixed.mean for b in c.samples) / 15 rtol = 1e-13
    @test sum(probs(c.marginals_fixed["x"])) ≈ 1 && length(c.merged.fits) == length(unique(c.samples))
    # keep = :marginals: the same chain and averages from the fits reduced to
    # their summaries and marginals.
    light = MetropolisFits(Xoshiro(7), fit, 0.5; proposal, prior = Uniform(-1, 2.5), n = 15, burnin = 6, thin = 2,
                           keep = :marginals)
    @test light.samples == c.samples && light.accepted == c.accepted && light.logposterior == c.logposterior
    @test all(r -> isempty(r.theta.configurations) && isempty(r.latent.configurations), light.fits)
    for part in (:summary_fixed, :summary_hyperpar, :internal_summary_hyperpar, :summary_linear_predictor)
        @test getproperty(light, part) == getproperty(c, part)
    end
    @test [pdf(light.marginals_fixed["x"], t) for t in (0.3, 0.5, 0.7)] ==
          [pdf(c.marginals_fixed["x"], t) for t in (0.3, 0.5, 0.7)]
    @test [cdf(light.marginals_linear_predictor[3], t) for t in (0.5, 1.0)] ==
          [cdf(c.marginals_linear_predictor[3], t) for t in (0.5, 1.0)]
    @test Base.summarysize(light.fits) < Base.summarysize(c.fits)
    @test_throws ArgumentError MetropolisFits(fit, 0.5; proposal, keep = :all)
    # An asymmetric proposal: logit-normal steps for the parameter mapped to (0, 1).
    u(b) = (b + 1) / 3.5
    q(r) = LogitNormal(log(r / (1 - r)), 0.5)
    scaled = MetropolisFits(Xoshiro(3), r -> fit(3.5r - 1), u(0.5); proposal = q, prior = Uniform(0, 1), n = 10,
                            burnin = 0)
    @test scaled.samples == first(ma_chain(Xoshiro(3), r -> target(3.5r - 1), u(0.5), q, 10))
    # Proposals outside the prior's support are rejected without a fit;
    # fits that throw are rejected, up to max_errors of them.
    calls = Ref(0)
    counted(b) = (calls[] += 1; fit(b))
    wide = MetropolisFits(Xoshiro(1), counted, 0.5; proposal = b -> Normal(b, 3.0), prior = Uniform(0, 1), n = 20,
                          burnin = 0)
    _, proposals = ma_chain(Xoshiro(1), b -> 0 < b < 1 ? fit(b).mlik.integration : -Inf, 0.5, b -> Normal(b, 3.0), 20)
    @test calls[] == 1 + count(b -> 0 < b < 1, proposals) < 21
    failing(b) = b > 1.0 ? error("no fit") : fit(b)
    f = MetropolisFits(Xoshiro(2), failing, 0.5; proposal = b -> Normal(b, 1.0), n = 30, burnin = 0)
    @test f.errors > 0 && all(<=(1.0), f.samples)
    @test_throws ErrorException MetropolisFits(Xoshiro(2), failing, 0.5; proposal = b -> Normal(b, 1.0), n = 30,
                                               burnin = 0, max_errors = 0)
    @test_throws ArgumentError MetropolisFits(fit, 3.0; proposal, prior = Uniform(-1, 2.5))
end

# The shows: compact, or the mixtures' summaries of the fixed effects and of
# the hyperparameters.
@testset "model averaging: shows" begin
    data = DataFrame(y = MA_Y, x = MA_X, g = repeat(1:4, 5))
    fit(b) = inla(@inlaformula(y ~ 1 + x + f(g, IID())), data;
                  family = Likelihood(Normal; precision = (value = exp(b), fixed = true)))
    a = AveragedFits(fit, [0.0, 0.5, 1.0])
    c = MetropolisFits(Xoshiro(1), fit, 0.5; proposal = b -> Normal(b, 0.3), prior = Uniform(-1, 2), n = 3,
                       burnin = 0)
    @test repr(a) == "AveragedFits(3 values)" && repr(c) == "MetropolisFits(3 draws)"
    for (x, head) in ((a, "AveragedFits over 3 values"), (c, "MetropolisFits: 3 draws"))
        shown = sprint(show, MIME"text/plain"(), x)
        @test startswith(shown, head) && occursin("\nFixed effects (mixture means and sds):\n", shown) &&
              occursin("\nHyperparameters (mixture means and sds):\n", shown) && occursin("Precision for g", shown)
    end
end

@testset "model averaging: MetropolisFits against AveragedFits" begin
    # The chain's draws of log τ and its average of β against the averaged
    # posterior on a fine grid, within 4 Monte Carlo standard errors (by the
    # means of 10 batches of 40 draws).
    fit = let cache = Dict{Float64, INLAResult}()
        b -> get!(() -> ma_fit(b), cache, b)
    end
    values = collect(range(-1.0, 2.5; length = 36))
    a = AveragedFits(fit, values; prior = Uniform(-1, 2.5))
    c = MetropolisFits(Xoshiro(11), fit, 0.5; proposal = b -> Normal(b, 0.5), prior = Uniform(-1, 2.5), n = 400,
                       burnin = 50)
    se(v) = std([mean(v[i:(i + 39)]) for i in 1:40:400]) / sqrt(10)
    @test abs(mean(c.samples) - mean(a.parameter)) < 4 * se(c.samples)
    @test 0.2 < mean(c.accepted) < 0.9
    slopes = [fit(b).summary_fixed.mean[2] for b in c.samples]
    @test c.summary_fixed.mean[2] ≈ mean(slopes) rtol = 1e-13
    @test abs(c.summary_fixed.mean[2] - a.summary_fixed.mean[2]) < 4 * se(slopes)
end

# R's INLABMA on Gómez-Rubio's (2020, sections 11.4 to 11.6) proper CAR model
# of the North Carolina SIDS data (test/reference/R/inlabma_sids.R): given ρ,
# a Generic0 term with C = I - ρW, the log marginal likelihood corrected by
# log|C|/2. The conditional fits are R-INLA's bit for bit under INLACompat
# (R's and the package's log|C| differ in the last bits), so the weights and
# averaged means are INLABMA's to 8 digits; the posterior of ρ is INLABMA's
# to its interpolation; and INLABMA's sds average the conditional sds, where
# the package's are the mixture's. The chain of INLA within
# Metropolis–Hastings agrees with INLAMH's and with the average within Monte
# Carlo error.
const SIDS_BMA = load_golden("inlabma_sids_bma")
const SIDS_DATA = let d = SIDS_BMA.inputs.data
    DataFrame(SID74 = Int.(gvec(d.SID74)), EXP74 = gvec(d.EXP74), CARidx = Int.(gvec(d.CARidx)))
end
const SIDS_W = gsparse(SIDS_BMA.inputs.W)

sids_fit(ρ) = inla(@inlaformula(SID74 ~ 1 + f(CARidx, Generic0(I - ρ * SIDS_W))), SIDS_DATA; family = Poisson(),
                   E = :EXP74, numerics = INLACompat(), cmin = 0)
sids_logdet(ρ) = logdet(cholesky(Symmetric(Matrix(I - ρ * SIDS_W))))
sids_mlik(r, ρ) = r.mlik.integration + sids_logdet(ρ) / 2

@testset "model averaging: R's INLABMA on the SIDS data" begin
    o = SIDS_BMA.output
    ρ = gvec(SIDS_BMA.inputs.rho)
    fits = sids_fit.(ρ)
    # The conditional fits: R-INLA's, with R's log|C|/2 added to the marginal likelihoods.
    for (k, r) in enumerate(fits)
        f = o.fits[k]
        TEST_GPL && @test collect(values(r.mlik)) .+ gscalar(f.logdet) / 2 == gvec(f.mlik)
        TEST_GPL && @test r.theta.best_θ == gvec(f.theta)
        @test sids_logdet(ρ[k]) ≈ gscalar(f.logdet) rtol = 1e-13
    end
    # A fit reduced to its summaries and marginals: two thirds of the memory
    # (0.79 of 1.16 MB, 2026-12-04; the nodes' marginals take most of it).
    reduced = IntegratedNestedLaplaceApproximation.reduced_fit(fits[50])
    @test Base.summarysize(reduced) < 0.75 * Base.summarysize(fits[50])
    @test reduced.summary_random["CARidx"] == fits[50].summary_random["CARidx"]
    @test pdf(reduced.marginals_hyperpar["Precision for CARidx"], 9.0) ==
          pdf(fits[50].marginals_hyperpar["Precision for CARidx"], 9.0)
    for (part, use) in ((:bma, eachindex(ρ)), (:bma_subgrid, Int.(gvec(SIDS_BMA.inputs.subgrid))))
        a = AveragedFits(fits[use], ρ[use]; mlik = sids_mlik)
        b = o[part]
        # INLABMA's weights differ from the normalised exp(mlik) in the eighth
        # digit (3e-8 on the full grid, 2e-10 on every fourth value).
        R_mean, R_sd = only(gvec(b.summary_fixed.data[:mean])), only(gvec(b.summary_fixed.data[:sd]))
        @test only(a.summary_fixed.mean) ≈ R_mean rtol = parity(1e-7, 1e-3)
        @test sum(a.weights .* [only(r.summary_fixed.sd) for r in fits[use]]) ≈ R_sd rtol = parity(1e-7, 1e-3)
        @test only(a.summary_fixed.sd) > R_sd
        # ρ: within 0.01 of its posterior sd (the largest gap measured, 2026-12-04, 0.003).
        r = b.rho
        tol = parity(0.01, 0.1) * gscalar(r.sd)
        @test abs(mean(a.parameter) - gscalar(r.mean)) < tol
        @test abs(std(a.parameter) - gscalar(r.sd)) < tol
        q = [quantile(a.parameter, p) for p in (0.025, 0.25, 0.5, 0.75, 0.975)]
        @test maximum(abs.(q .- gvec(r.quantiles))) < tol
    end
end

const SIDS_MH = load_golden("inlabma_sids_mh")

# The Monte Carlo standard error of a chain's mean, by the means of 10 batches.
function batch_se(v)
    m = length(v) ÷ 10
    return std([mean(v[((i - 1) * m + 1):(i * m)]) for i in 1:10]) / sqrt(10)
end

@testset "model averaging: R's INLAMH on the SIDS data" begin
    o = SIDS_MH.output
    σ = gscalar(SIDS_MH.inputs.sigma)
    n = gint(SIDS_MH.inputs.n_sim)
    c = MetropolisFits(Xoshiro(20261204), sids_fit, gscalar(SIDS_MH.inputs.init); mlik = sids_mlik,
                       proposal = ρ -> LogitNormal(logit(ρ), σ), prior = Uniform(0, 1), n,
                       burnin = gint(SIDS_MH.inputs.n_burnin), keep = :marginals)
    ρR = gvec(o.rho)
    @test length(c.samples) == length(ρR) == n && length(c.accepted) == length(o.accepted)
    within_mc(a, b) = abs(mean(a) - mean(b)) < 4 * hypot(batch_se(a), batch_se(b))
    # ρ: the mean and variance of the two chains, the rate of moves, and the
    # mean of INLABMA's average over the grid.
    @test within_mc(c.samples, ρR)
    @test within_mc((c.samples .- mean(c.samples)) .^ 2, (ρR .- mean(ρR)) .^ 2)
    @test within_mc(c.accepted, gvec(o.accepted) .== 1)
    @test abs(mean(c.samples) - gscalar(SIDS_BMA.output.bma.rho.mean)) < 4 * batch_se(c.samples)
    # The intercept and the precision of the CAR term: the averages of their
    # conditional means over the chains.
    @test only(c.summary_fixed.mean) ≈ mean(only(r.summary_fixed.mean) for r in c.fits) rtol = 1e-12
    @test within_mc([only(r.summary_fixed.mean) for r in c.fits], gvec(o.fixed_mean))
    @test within_mc([only(r.summary_hyperpar.mean) for r in c.fits], gvec(o.hyper_mean))
end
