using IntegratedNestedLaplaceApproximation: SparseCholesky, refactorize!, selected_inverse,
    covariance_transform, LinearConstraints, sum_to_zero, nconstraints, ConditionedGaussian,
    marginal_variances, covariance_on_pattern, transform_standard_normal, logdet_constraint_terms
using Distributions: logpdf, MvNormal
using Random
using Statistics: mean

# A sparse SPD test matrix: rw1-like band plus a few random couplings.
function test_precision(n; seed = 1)
    rng = Xoshiro(seed)
    Q = spdiagm(0 => fill(2.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
    R = sprand(rng, n, n, 3 / n)
    return Q + R * R' + 0.5I
end

@testset "SparseCholesky" begin
    Q = test_precision(30)
    chol = SparseCholesky(Q)
    @test logdet(chol) ≈ logdet(Matrix(Q)) rtol = 1e-13
    b = collect(1.0:30.0)
    @test chol \ b ≈ Matrix(Q) \ b rtol = 1e-12

    Q2 = copy(Q)
    nonzeros(Q2) .*= 1.7
    refactorize!(chol, Q2)
    @test logdet(chol) ≈ logdet(Matrix(Q2)) rtol = 1e-13

    # covariance_transform is a square root of Q2⁻¹.
    T = covariance_transform(chol, Matrix{Float64}(I, 30, 30))
    @test T * T' ≈ inv(Matrix(Q2)) rtol = 1e-12

    # The selected inverse agrees with Q⁻¹ on its pattern, which covers Q.
    Σ = selected_inverse(chol)
    S = inv(Matrix(Q2))
    rows, cols, vals = findnz(Σ)
    @test maximum(abs.(vals .- S[CartesianIndex.(rows, cols)])) < 1e-14
    @test all(!iszero(Σ[i, j]) for (i, j) in zip(findnz(Q2)[1:2]...))

    notpd = copy(Q)
    notpd[1, 1] = -5.0
    refactorize!(chol, notpd; check = false)
    @test !issuccess(chol)
end

@testset "ConditionedGaussian against dense algebra (δ = $δ)" for δ in (0.0, 1e-6)
    n = 25
    Q = test_precision(n; seed = 2)
    rng = Xoshiro(3)
    b = randn(rng, n)
    C = vcat(ones(1, n), randn(rng, 2, n))
    e = [0.0, 0.5, -1.0]
    g = ConditionedGaussian(Q, b, LinearConstraints(C, e); δ = δ)

    Qd = Matrix(Q)
    μ = Qd \ b
    W = Qd \ C'
    S = C * W + δ * I
    x̂ = μ - W * (S \ (C * μ - e))
    Σ = inv(Qd) - W * (S \ W')
    @test mean(g) ≈ x̂ rtol = 1e-12
    @test marginal_variances(g) ≈ diag(Σ) rtol = 1e-12
    Σp = covariance_on_pattern(g)
    rows, cols, vals = findnz(Σp)
    @test maximum(abs.(vals .- Σ[CartesianIndex.(rows, cols)])) < 1e-13 * maximum(abs, Σ)

    # R-INLA's constrained log-density (GMRFLib_evaluate) at an arbitrary point.
    x = randn(rng, n)
    t = C * μ - e
    expected = logpdf(MvNormal(μ, Symmetric(inv(Qd))), x) - logdet(C * C') / 2 +
               3 / 2 * log(2π) + logdet(S) / 2 + dot(t, S \ t) / 2
    @test logpdf(g, x) ≈ expected rtol = 1e-12
    @test logdet_constraint_terms(g)[2] ≈ logdet(S) rtol = 1e-12

    # The sampler is an affine map. Like R-INLA's, it does not perturb the
    # constraint target, so its covariance is Σ - δ M Mᵀ (= Σ for δ = 0).
    z0 = transform_standard_normal(g, zeros(n))
    T = reduce(hcat, (transform_standard_normal(g, Float64.(1:n .== j)) - z0 for j in 1:n))
    M = W / S
    @test T * T' ≈ Σ - δ * M * M' rtol = 1e-10
    @test z0 ≈ x̂ rtol = 1e-12
    if δ == 0
        @test C * rand(rng, g) ≈ e atol = 1e-10
    end
end

@testset "ConditionedGaussian without constraints" begin
    n = 10
    Q = test_precision(n; seed = 4)
    b = collect(range(-1, 1; length = n))
    g = ConditionedGaussian(Q, b, LinearConstraints(n))
    @test nconstraints(g.constraints) == 0
    @test mean(g) ≈ Matrix(Q) \ b rtol = 1e-12
    x = ones(n)
    @test logpdf(g, x) ≈ logpdf(MvNormal(Matrix(Q) \ b, Symmetric(inv(Matrix(Q)))), x) rtol = 1e-12
    @test marginal_variances(g) ≈ diag(inv(Matrix(Q))) rtol = 1e-12
end

@testset "sum_to_zero" begin
    c = sum_to_zero(4)
    @test c.C == ones(1, 4) && c.e == [0.0]
end
