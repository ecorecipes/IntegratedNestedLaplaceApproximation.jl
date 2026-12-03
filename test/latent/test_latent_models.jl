using IntegratedNestedLaplaceApproximation: precision, nlatent, hyperparameters, log_normalizing_constant,
    null_space, intrinsic_rank_deficiency, default_constr, constrained_variances, scaling_constant,
    rw_structure, LOG_NORMC_GAUSSIAN, logdensity, nconstraints, bind
using Distributions: Gamma, logpdf

# Trapezoidal integral of exp(f) on a grid, for checking that priors are normalised.
integrate_exp(f, a, b; n = 200_001) = (x = range(a, b; length = n); step(x) * (sum(exp.(f.(x))) - (exp(f(a)) + exp(f(b))) / 2))

@testset "priors" begin
    p = LogGamma(1.0, 5e-5)
    for θ in (-3.0, 0.0, 4.0, 9.0)
        @test logdensity(p, θ) ≈ logpdf(Gamma(1.0, 1 / 5e-5), exp(θ)) + θ rtol = 1e-14
    end
    q = LogGamma(2.5, 0.3)
    @test logdensity(q, 0.7) ≈ logpdf(Gamma(2.5, 1 / 0.3), exp(0.7)) + 0.7 rtol = 1e-14
    @test integrate_exp(θ -> logdensity(PCPrecision(1.0, 0.01), θ), -40, 60) ≈ 1 rtol = 1e-6
    # pc.cor0 has a heavy tail in θ (μ grows like √|θ|), hence the wide range.
    @test integrate_exp(θ -> logdensity(PCCorrelation0(0.5, 0.5), θ), -6000, 6000; n = 6_000_001) ≈ 1 rtol = 1e-6
    # Near ρ = 0 the PC prior has a cusp: log π(θ) ≈ log(λ/4) - λ|θ|/2.
    pc = PCCorrelation0(0.5, 0.5)
    @test logdensity(pc, 1e-9) ≈ log(pc.λ / 4) - pc.λ * 1e-9 / 2 rtol = 1e-14
    @test logdensity(pc, 0.0) == log(pc.λ / 4)
    # The PC prior of a positive correlation, θ = logit ρ: P(ρ > u) = α.
    pp = PCPositiveCorrelation(0.5, 0.5)
    @test integrate_exp(θ -> logdensity(pp, θ), -60, 6000; n = 6_000_001) ≈ 1 rtol = 1e-6
    @test integrate_exp(θ -> logdensity(pp, θ), 0, 6000; n = 6_000_001) ≈ 0.5 rtol = 1e-6
    @test logdensity(pp, -700.0) ≈ log(pp.λ) - 700 rtol = 1e-14            # π(θ) ≈ λ ρ as ρ → 0
    @test GroupExchangeablePos(3).rho.prior isa PCPositiveCorrelation
    @test integrate_exp(θ -> logdensity(GaussianPrior(0.3, 0.15), θ), -60, 60) ≈ 1 rtol = 1e-8
    @test logdensity(GaussianPrior(0.0, 0.0), 2.0) == 0
    @test logdensity(GaussianPrior(1.0, 2.0), 0.0, INLACompat()) - logdensity(GaussianPrior(1.0, 2.0), 0.0) ≈
          -0.9189385332 - LOG_NORMC_GAUSSIAN atol = 1e-15
    u = UserScalePrior(Gamma(1.0, 1 / 5e-5), LogTransform())
    @test logdensity(u, 3.0) ≈ logdensity(p, 3.0) rtol = 1e-14
    h = override(IID(3).precision, (value = 100.0, fixed = true))
    @test h.initial ≈ log(100) && h.fixed
    @test_throws ArgumentError override(h, (foo = 1,))
end

@testset "random-walk structures" begin
    R1 = rw_structure(1, 1.0:6.0)
    @test Matrix(R1) == [1 -1 0 0 0 0; -1 2 -1 0 0 0; 0 -1 2 -1 0 0; 0 0 -1 2 -1 0; 0 0 0 -1 2 -1; 0 0 0 0 -1 1]
    R2 = rw_structure(2, 1.0:6.0)
    @test Matrix(R2)[3, :] == [1, -4, 6, -4, 1, 0]
    @test Matrix(R2)[1, 1:3] == [1, -2, 1] && R2[2, 2] == 5
    s = [0.0, 0.3, 1.1, 1.5, 2.9, 3.0, 4.2]
    for m in (RW1(s), RW2(s))
        @test norm(m.structure * null_space(m)) < 1e-12
        @test intrinsic_rank_deficiency(m) == m.order && default_constr(m)
    end
    c = RW1(1:10; cyclic = true)
    @test Matrix(c.structure)[1, [1, 2, 10]] == [2, -1, -1] && intrinsic_rank_deficiency(c) == 1
    @test_throws ArgumentError RW1([1.0, 1.0, 2.0])
end

@testset "exact constrained variances" begin
    n = 9
    s = cumsum([0.0, 0.5, 1.2, 0.3, 0.9, 1.1, 0.4, 0.8, 0.6])
    R = rw_structure(2, s)
    A = vcat(rand(Xoshiro(1), 1, n) .+ 0.5, collect(1.0:n)')
    N = hcat(ones(n), s)
    P = nullspace(A)                                   # basis of {A x = 0}
    Σ = P * inv(P' * Matrix(R) * P) * P'
    @test constrained_variances(R, A, N) ≈ diag(Σ) rtol = 1e-10
end

@testset "scale.model constant (unit-spacing rw1, exact)" begin
    n = 8
    m = RW1(1:n; scale_model = true)
    P = nullspace(ones(1, n))
    Σ = P * inv(P' * Matrix(m.structure) * P) * P'
    @test m.scale_constant ≈ exp(mean(log.(diag(Σ)))) rtol = 1e-12
end

# R-INLA 26.11.21's constants for random walks on 1:n, read from the prior
# precision of a fit with the precision fixed at 1. R-INLA's computation, from
# γR + √ε I, is reproduced to first order in the ridge; for second-order walks
# R-INLA's own rounding noise (about 1e-6) remains.
@testset "scale.model constants as R-INLA computes them" begin
    for (order, n, c, rtol) in ((1, 204, 30.836114945195032, 1e-9), (1, 500, 75.579987082308207, 1e-9),
                                (2, 204, 14537.982544127435, 2e-6), (2, 1000, 1712177.5592067761, 2e-6))
        walk = order == 1 ? RW1(1:n; scale_model = true, numerics = INLACompat()) :
               RW2(1:n; scale_model = true, numerics = INLACompat())
        @test walk.scale_constant ≈ c rtol = rtol
    end
end

@testset "AR1" begin
    n, κ, ρ = 6, 2.5, 0.6
    m = AR1(n)
    θ = [log(κ), log((1 + ρ) / (1 - ρ))]
    Σ = [ρ^abs(i - j) / κ for i in 1:n, j in 1:n]
    @test Matrix(precision(m, θ)) ≈ inv(Σ) rtol = 1e-12
    @test log_normalizing_constant(m, θ, 0) ≈ -n / 2 * log(2π) + logdet(inv(Σ)) / 2 rtol = 1e-13
end

@testset "LatentTerm defaults" begin
    t = LatentTerm("t", RW1(1:5))
    @test nconstraints(t.constraints) == 1 && t.diagonal == 1e-4 && t.rankdef == 1
    i = LatentTerm("g", IID(4))
    @test nconstraints(i.constraints) == 0 && i.diagonal == 0 && i.rankdef == 0
    ic = LatentTerm("g", IID(4); constr = true)
    @test ic.rankdef == 1 && ic.diagonal == 1e-4
    @test LatentTerm("s", RW2(1:6); rankdef = 5).rankdef == 5
    @test nlatent(bind(IID(), 7)) == 7
end
