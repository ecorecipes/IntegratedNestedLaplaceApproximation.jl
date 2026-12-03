using IntegratedNestedLaplaceApproximation: posterior_sample, hyperparameter_sample, theta_from_z, std_quantile,
    std_to_user, covariance
# Uses golden_fit (frontend/test_inla.jl).

@testset "Joint posterior samples" begin
    g, r = golden_fit("poisson_iid_rw1")
    model = r.compiled.model
    n = 20_000
    s = posterior_sample(Random.Xoshiro(1), r, n)
    @test size(s.latent) == (26, n) && size(s.predictor) == (20, n) && size(s.theta) == (2, n) && length(s) == n
    @test issorted(s.configuration)
    @test s.predictor ≈ model.A * s.latent .+ model.offset
    @test all(k -> s.theta[:, findfirst(==(k), s.configuration)] == r.theta.configurations[k].θ, unique(s.configuration))
    # The rw1 sums to zero in every sample (up to R-INLA's kriging regularisation).
    @test maximum(abs, sum(s["t"]; dims = 1)) < 1e-6
    # Each configuration is drawn in proportion to π̃(θₖ | y) wₖ, except the
    # early-stopped ones.
    L = [c.log_posterior + c.log_weight for c in r.theta.configurations]
    p = [c.early_stopped ? 0.0 : exp(l - maximum(L)) for (c, l) in zip(r.theta.configurations, L)]
    p ./= sum(p)
    freq = [count(==(k), s.configuration) / n for k in eachindex(p)]
    @test all(abs.(freq .- p) .<= 5 .* sqrt.(p .* (1 .- p) ./ n) .+ 1e-12)
    # Sample moments agree with the exact mixture over the configurations (the
    # posterior marginals drop the configurations beyond 99.9% of the mass and
    # are tabulated, so their tails are lighter). The variance is checked
    # against its standard error from the mixture's fourth moment.
    ks = findall(>(0), p)
    function mixture_agrees(x, means, sds)
        μk, σk, w = reduce(hcat, means), reduce(hcat, sds), p[ks]
        μ = μk * w
        d = μk .- μ
        v = (σk .^ 2 .+ d .^ 2) * w
        m4 = (3 .* σk .^ 4 .+ 6 .* σk .^ 2 .* d .^ 2 .+ d .^ 4) * w
        return all(abs.(vec(mean(x; dims = 2)) .- μ) .<= 5 .* sqrt.(v ./ n)) &&
               all(abs.(vec(var(x; dims = 2)) .- v) .<= 5 .* sqrt.((m4 .- v .^ 2) ./ n))
    end
    confs = r.latent.configurations[ks]
    @test mixture_agrees(s.latent, [c.mean for c in confs], [c.sd for c in confs])
    @test mixture_agrees(s.predictor, [c.predictor_mean .+ model.offset for c in confs], [c.predictor_sd for c in confs])
    # Without the VB correction, the means are the Laplace modes.
    m = posterior_sample(Random.Xoshiro(2), r, n; improved_mean = false)
    @test mixture_agrees(m.latent, [c.laplace.gaussian.mean for c in r.theta.configurations[ks]], [c.sd for c in confs])
    @test posterior_sample(Random.Xoshiro(7), r, 3).latent == posterior_sample(Random.Xoshiro(7), r, 3).latent
    @test_throws KeyError s["nonexistent"]
end

@testset "Hyperparameter samples" begin
    g, r = golden_fit("poisson_iid_rw1")
    mode = r.theta.mode
    n = 40_000
    θ = Matrix(hyperparameter_sample(Random.Xoshiro(3), r, n; internal = true))
    # The split-normal moments along each eigenvector of the covariance.
    σp, σm = mode.σplus, mode.σminus
    Ez = sqrt(2 / π) .* (σp .^ 2 .- σm .^ 2) ./ (σp .+ σm)
    Ez2 = (σp .^ 3 .+ σm .^ 3) ./ (σp .+ σm)
    μ = mode.θ .+ mode.directions * (mode.scales .* Ez)
    Σ = mode.directions * Diagonal(mode.scales .^ 2 .* (Ez2 .- Ez .^ 2)) * mode.directions'
    @test all(abs.(vec(mean(θ; dims = 1)) .- μ) .<= 5 .* sqrt.(diag(Σ) ./ n))
    @test isapprox(cov(θ), Σ; rtol = 0.05)
    user = hyperparameter_sample(Random.Xoshiro(3), r, 10)
    @test names(user) == r.summary_hyperpar.name
    @test Matrix(user) ≈ exp.(Matrix(hyperparameter_sample(Random.Xoshiro(3), r, 10; internal = true)))
    # Improved marginals: the sample quantiles follow the marginals' quantiles.
    θi = Matrix(hyperparameter_sample(Random.Xoshiro(4), r, 2000; internal = true, improve_marginals = true))
    for i in 1:2
        d = r.theta.marginals[i]
        for q in (0.1, 0.5, 0.9)
            @test abs(quantile(θi[:, i], q) - std_to_user(d, std_quantile(d, q))) < 0.1 * sqrt(covariance(mode)[i, i])
        end
    end
end
