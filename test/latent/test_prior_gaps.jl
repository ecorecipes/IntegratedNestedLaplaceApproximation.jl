# R-INLA's remaining prior names in fits (test/reference/R/prior_gaps.R):
# ref.ar and pc.ar as the AR model's joint priors of its partial
# autocorrelations (RefPacf, PCPacf), jeffreystdf (JeffreysTDf), and
# pc.spde.GA (spde2_pcmatern's priors in 2-D).
using DataFrames: DataFrame
using QuadGK: quadgk
using IntegratedNestedLaplaceApproximation: PACFTransform, log_hyperprior, to_user, log_jacobian

const PRIOR_GAPS = load_golden("prior_gaps")

# Without INLACompatGPL the fits agree with R-INLA's to 1.6e-2 at most in
# the internal summaries and 1.1e-2 in θ̂ (the AR fits' nearly noiseless
# observations make them sensitive; their user-scale summaries differ more)
# and 1.3e-4 in the marginal likelihoods; the tolerances are 3 times those.
prior_close(a, b; rtol) = isapprox(a, b; rtol = rtol)
prior_table(ours, golden; rtol) =
    all(prior_close(Float64.(ours[!, c]), gvec(golden.data[Symbol(c)]); rtol) for c in String.(golden.columns))

function test_prior_fit(r, o)
    TEST_GPL && return test_bit_for_bit(r, o)
    @test prior_table(r.internal_summary_hyperpar, o.internal_summary_hyperpar; rtol = 5e-2)
    @test prior_close(r.theta.best_θ, gvec(o.mode.theta); rtol = 4e-2)
    @test prior_close(collect(values(r.mlik)), gvec(o.mlik); rtol = 5e-4)
end

ar_prior_data() = DataFrame(t = Int.(gvec(PRIOR_GAPS.inputs.ar.t)), y = gvec(PRIOR_GAPS.inputs.ar.y))
function ar_prior_fit(ar; numerics = INLACompat())
    return inla(@inlaformula(y ~ 1 + f(t, ar)), ar_prior_data(); numerics = numerics, cmin = 0)
end

# ref.ar normalised (for the third partial autocorrelation, fix/101-ref-ar3-constant).
@testset "AR's joint priors: R-INLA's ref.ar bit for bit (order $p)" for p in 1:3
    o = PRIOR_GAPS.output.ref_ar[Symbol("order$p")]
    r = ar_prior_fit(AR(p; pacf = RefPacf(p)))
    test_prior_fit(r, o)
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
end

# pc.ar with its order set (fix/100-pc-ar-order-unset): the joint prior of both partial
# autocorrelations.
@testset "AR's joint priors: R-INLA's pc.ar bit for bit" begin
    o = PRIOR_GAPS.output.pc_ar
    r = ar_prior_fit(AR(2; pacf = PCPacf(2, 1.0)))
    if standalone_skip("prior_gaps_pc_ar")
        @test_skip "pc.ar: $(STANDALONE_SKIP["prior_gaps_pc_ar"])"
    else
        test_prior_fit(r, o)
    end
end

@testset "AR's joint priors: the package's" begin
    # A joint prior covers the partial autocorrelations from its lag on.
    m = AR(3; pacf = PCPacf(3, 1.5))
    @test m.pacf[1].prior isa JointUserScalePrior && all(h -> h.prior isa NoPrior, m.pacf[2:3])
    m2 = AR(3; pacf = [(initial = 0.5,), (prior = RefPacf(2), initial = 0.2), nothing])
    @test m2.pacf[1].prior isa PCCorrelation0 && m2.pacf[2].prior isa JointUserScalePrior && m2.pacf[3].prior isa NoPrior
    @test m2.pacf[1].initial == 0.5 && m2.pacf[2].initial == 0.2
    @test_throws DimensionMismatch AR(3; pacf = [nothing, nothing, PCPacf(2, 1.0)])
    @test_throws DimensionMismatch AR(3; pacf = PCPacf(2, 1.0))
    @test AR(3; pacf = [PCPacf(2, 1.0), nothing, nothing]).pacf[3].prior isa PCCorrelation0
    # Its density: PCPacf's (inla.pc.ar.dpacf) of the user-scale values, with
    # the Jacobians, and R-INLA's guard where a partial autocorrelation is 0.
    prior = m.pacf[1].prior
    θ = [0.7, -0.4, 1.1]
    ψ = to_user.(Ref(PACFTransform()), θ)
    @test logdensity(prior, θ) ≈ logpdf(PCPacf(3, 1.5), ψ) + sum(log_jacobian.(Ref(PACFTransform()), θ)) rtol = 1e-14
    @test isfinite(logdensity(prior, [0.7, 0.0, 0.0])) && isfinite(logdensity(prior, zeros(3)))
    @test logdensity(prior, [0.7, 0.0, 0.0]) < logdensity(prior, [0.7, 1e-3, 1e-3])
    # The model's prior: the precision's and the joint one, once. With the
    # observations' precision fixed (as in R-INLA's AR demo), the AR term
    # explains the data, away from the density's zeros at ψₖ = 0.
    fit(numerics) = inla(@inlaformula(y ~ 1 + f(t, AR(2; pacf = PCPacf(2, 1.0)))), ar_prior_data();
                         family = Likelihood(Normal; precision = (value = 1e4, fixed = true)), numerics, cmin = 0)
    r = fit(ExactNumerics())
    model = r.compiled.model
    θ̂ = r.theta.mode.θ
    ar = IntegratedNestedLaplaceApproximation.component_theta(model, θ̂)[end]
    expected = logdensity(PCPrecision(3.0, 0.01), ar[1]) + logpdf(PCPacf(2, 1.0), to_user.(Ref(PACFTransform()), ar[2:3])) +
               sum(log_jacobian.(Ref(PACFTransform()), ar[2:3]))
    @test log_hyperprior(model, θ̂) ≈ expected rtol = 1e-12
    @test r.summary_hyperpar.mean[2] > 0.2 && r.summary_hyperpar.mean[3] < -0.1
    c = fit(INLACompat())
    @test c.summary_hyperpar.mean ≈ r.summary_hyperpar.mean rtol = 0.05
    # ref.ar: R-INLA's arithmetic under INLACompat, and normalised.
    ref = JointUserScalePrior(RefPacf(3), PACFTransform())
    @test logdensity(ref, θ, INLACompat()) ≈ logdensity(ref, θ) rtol = 1e-14
    # (ψ = cos t takes the arcsine singularities.)
    c3 = exp(IntegratedNestedLaplaceApproximation.LOG_REF_PACF3)
    @test quadgk(t -> exp(-π * cos(t)^2), 0, π; rtol = 1e-14)[1] ≈ c3 rtol = 1e-14
    @test quadgk(t -> exp(logpdf(RefPacf(1), [cos(t)])) * sin(t), 0, π; rtol = 1e-14)[1] ≈ 1 rtol = 1e-13
    X = rand(Random.Xoshiro(3), RefPacf(3), 100_000)
    ψ3² = quadgk(t -> cos(t)^2 * exp(-π * cos(t)^2), 0, π)[1] / c3
    @test mean(abs2, X[3, :]) ≈ ψ3² rtol = 0.02
    @test mean(abs2, X[1, :]) ≈ 0.5 rtol = 0.02
end

@testset "jeffreystdf: R-INLA's fit bit for bit, and the package's prior" begin
    o = PRIOR_GAPS.output.jeffreys
    d = DataFrame(x = gvec(PRIOR_GAPS.inputs.t.x), y = gvec(PRIOR_GAPS.inputs.t.y))
    r = inla(@inlaformula(y ~ 1 + x), d; family = Likelihood(TDist; dof = JeffreysTDf()),
             numerics = INLACompat(), cmin = 0)
    test_prior_fit(r, o)
    # Normalised on ν > 2 (θ = log(ν - 2)); R-INLA's arithmetic under INLACompat.
    p = JeffreysTDf()
    @test quadgk(θ -> exp(logdensity(p, θ)), -40, -5, 0, 5, 20, 60; rtol = 1e-12)[1] ≈ 1 rtol = 1e-10
    for θ in (-3.0, 0.0, 2.0, log(48.0), log(48.0 + 1e-9), 5.0)
        @test logdensity(p, θ, INLACompat()) ≈ logdensity(p, θ) rtol = 1e-10
    end
    @test logdensity(p, log(48.0) - 1e-12) ≈ logdensity(p, log(48.0) + 1e-12) rtol = 1e-10
end

# R-INLA's experimental pc.spde.GA (of the deprecated
# inla.spde2.matern(prior.pc.rho, prior.pc.sig)) is pc.matern for d = 2,
# with λ₁ and λ₂ computed by the inla program and its hyperparameters
# reported on the internal scale: spde2_pcmatern's fit agrees with it to the
# optimiser's tolerance.
@testset "pc.spde.GA: spde2_pcmatern's priors in 2-D" begin
    o = PRIOR_GAPS.output.ga
    d = PRIOR_GAPS.inputs.spde
    numerics = INLACompat()
    mesh = TriangleMesh(gmatrix(d.mesh_loc), Int.(gmatrix(d.mesh_tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01), numerics)
    coords = hcat(gvec(d.s1), gvec(d.s2))
    stack = INLAStack(; data = (y = gvec(d.y),), A = [basis(mesh, coords; numerics), 1],
                      effects = [(i = 1:nbasis(mesh),), (beta0 = ones(size(coords, 1)),)], tag = "est")
    r = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde)), stack; numerics, cmin = 0)
    @test r.theta.best_θ ≈ gvec(o.mode.theta) rtol = parity(1e-4, 1e-2)
    @test r.internal_summary_hyperpar.mean ≈ gvec(o.internal_summary_hyperpar.data.mean) rtol = parity(1e-4, 3e-3)
    @test r.summary_fixed.mean ≈ gvec(o.summary_fixed.data.mean) rtol = 1e-4
    @test collect(values(r.mlik)) ≈ gvec(o.mlik) rtol = parity(1e-6, 5e-5)
end
