# M18: the remaining R-INLA latent models. Uses relerr (test_golden_latent.jl),
# gaussian_constant (test_structured_latent.jl) and LOG_NORMC_GAUSSIAN (gmrf tests).
using IntegratedNestedLaplaceApproximation: precision, nlatent, hyperparameters, log_normalizing_constant, logdensity,
    prior_precision_values, with_values, component_theta, log_hyperprior, log_latent_normalizing_constant, loglik,
    observation_aux, ConditionedGaussian, nconstraints, to_user, to_internal, node_ids, fgn_coefficients,
    HurstTransform, prior_mean, prior_linear_term, group_precision, group_rank_deficiency, group_log_determinant,
    laplace, laplace_gradient, prw2_range_cdf, pc_prw2_range, matern2d_stencil
using ForwardDiff
include("m18_golden_models.jl")

@testset "fgn: R-INLA's AR(1) mixtures and the PC prior for H" begin
    g = load_golden("latent_fgn_coefficients")
    H = gvec(g.inputs.H)
    for (K, table) in ((3, g.output.order3), (4, g.output.order4))
        R = gmatrix(table)                                         # H, φ₁…φ_K, w₁…w_K per row
        worst = maximum(eachindex(H)) do i
            φ, w = fgn_coefficients(to_internal(HurstTransform(), H[i]), K)
            maximum(abs.([φ; w] .- R[i, 2:end]) ./ abs.(R[i, 2:end]))
        end
        @test worst < 1e-14
    end
    # The approximation's covariance: Σₖ wₖ φₖ^|i-j| / τ, close to FGN's for H = 0.7.
    φ, w = fgn_coefficients(to_internal(HurstTransform(), 0.7), 4)
    acf(k) = ((k + 1)^1.4 - 2k^1.4 + abs(k - 1)^1.4) / 2
    @test maximum(abs(sum(w .* φ .^ k) - acf(k)) for k in 0:50) < 0.01
    @test sum(w) ≈ 1 rtol = 1e-15
    # PC prior: the density of θ for d ~ Exp(λ), with P(H > U) = α. On R-INLA's
    # table, θ ∈ [-10, 19], the mass is exp(-λ d(-10)) - exp(-λ d(19)).
    p = PCHurst(0.8, 0.2)
    mass(a, b) = (θ = range(a, b; length = 400_001); h = step(θ); f = exp.(logdensity.(Ref(p), θ));
                  h * (sum(f) - (f[1] + f[end]) / 2))
    d = p.distance
    @test exp(-p.λ * d(to_internal(HurstTransform(), 0.8))) ≈ 0.2 rtol = 1e-14
    @test mass(to_internal(HurstTransform(), 0.8), 19) ≈ 0.2 - exp(-p.λ * d(19.0)) rtol = 1e-7
    @test mass(-10, 19) ≈ exp(-p.λ * d(-10.0)) - exp(-p.λ * d(19.0)) rtol = 1e-7
    @test ForwardDiff.derivative(t -> logdensity(p, t), 0.3) ≈
          (logdensity(p, 0.3 + 1e-6) - logdensity(p, 0.3 - 1e-6)) / 2e-6 rtol = 1e-6
end

@testset "fgn and fgn2 precision matrices" begin
    n, θ = 6, [0.4, 1.1]
    τ = exp(θ[1])
    φ, w = fgn_coefficients(θ[2], 3)
    P(k) = Matrix(SymTridiagonal([1.0; fill(1 + φ[k]^2, n - 2); 1.0], fill(-φ[k], n - 1))) .* (τ / w[k] / (1 - φ[k]^2))
    # fgn: z | y ~ N(Σ yₖ, 1/(κτ)) with independent components yₖ.
    m = bind_values(FGN(; order = 3, kappa = 100.0), 1:n)
    κ = 100τ
    B = [I(n) -I(n) -I(n) -I(n)]
    Qz = κ * B' * B
    @test Matrix(precision(m, θ)) ≈ Qz + cat(zeros(n, n), P(1), P(2), P(3); dims = (1, 2)) rtol = 1e-13
    @test nlatent(m) == 4n && node_ids(m, 3:8) == [3:8; 9:26]
    # fgn2: (y₃ + y₂ + y₁, y₂ + y₁, y₁), slowest component last.
    m2 = bind_values(FGN2(; order = 3), 1:n)
    L = [I(n) -I(n) zeros(n, n); zeros(n, n) I(n) -I(n); zeros(n, n) zeros(n, n) I(n)]
    @test Matrix(precision(m2, θ)) ≈ L' * cat(P(3), P(2), P(1); dims = (1, 2)) * L rtol = 1e-13
    @test log_normalizing_constant(m2, θ, 0) ≈ gaussian_constant(precision(m2, θ)) rtol = 1e-12
    @test [h.name for h in hyperparameters(m2)] == ["Log precision", "H_intern"]
    @test_throws ArgumentError FGN(; order = 5)
end

@testset "matern2d: the truncated stencil of (aI - W)^(ν+1)" begin
    nrow, ncol = 5, 4
    for ν in 1:3
        m = Matern2D(nrow, ncol; nu = ν)
        θ = [0.3, log(2.5)]
        κ = sqrt(8ν) / 2.5
        a = 4 + κ^2
        # The operator on a lattice padded by ν + 1 cells, restricted to the original cells.
        p = ν + 1
        W = lattice_adjacency(nrow + 2p, ncol + 2p)
        P = Matrix(a * I - W)^(ν + 1)
        inner = [(i + p) + (j + p - 1) * (nrow + 2p) for j in 1:ncol for i in 1:nrow]
        scale = exp(0.3) * κ^(-2ν) / (4π * ν)
        @test Matrix(precision(m, θ)) ≈ scale .* P[inner, inner] rtol = 1e-13
        @test matern2d_stencil(ν, a, 0, 0) == P[inner[7], inner[7]]
    end
    m = Matern2D(nrow, ncol)
    @test log_normalizing_constant(m, [0.3, 0.9], 0) ≈ gaussian_constant(precision(m, [0.3, 0.9])) rtol = 1e-12
    @test [h.name for h in hyperparameters(m)] == ["Log precision", "Range_intern"]
    @test_throws ArgumentError Matern2D(4, 4; nu = 0)
end

@testset "slm: the joint precision of (x, β)" begin
    W = lattice_adjacency(4, 3) ./ 4
    X = [0.25 * (i % 5) - 0.5 for i in 1:12, _ in 1:2] .* [1.0 -1.0]
    X[:, 2] .+= 0.25 .* (1:12)
    Qβ = [0.5 0.1; 0.1 0.25]
    m = SLM(X, W; Qbeta = Qβ, rho_min = -0.5, rho_max = 1.0)
    θ = [0.7, -0.4]
    τ = exp(0.7)
    ρ = -0.5 + 1.5 / (1 + exp(0.4))
    L = I - ρ * Matrix(W)
    # x = L⁻¹(Xβ + ε): (Lx - Xβ) ~ N(0, I/τ) and β ~ N(0, Qβ⁻¹).
    B = [L -X]
    @test Matrix(precision(m, θ)) ≈ τ * B' * B + [zeros(12, 14); zeros(2, 12) Qβ] rtol = 1e-13
    @test log_normalizing_constant(m, θ, 0) ≈ gaussian_constant(precision(m, θ)) rtol = 1e-12
    @test nlatent(m) == 14
    @test to_user(hyperparameters(m)[2].transform, -0.4) ≈ (ρ + 0.5) / 1.5 rtol = 1e-14
end

@testset "mec and meb: measurement error with a prior mean" begin
    w, s = [-0.7, 0.2, 1.1, 1.9], [1.0, 0.5, 2.0, 1.5]
    m = bind_values(MEC(; scale = s, prec_u = (fixed = false,), mean_x = (fixed = false,), prec_x = (fixed = false,)), w)
    θ = [1.3, 0.4, 0.2, -0.3]
    β, τu, μx, τx = 1.3, exp(0.4), 0.2, exp(-0.3)
    # ν = βx with x | w ~ N(m, 1/(τx + sτu)), m the precision-weighted mean.
    v = τx .+ s .* τu
    @test Matrix(precision(m, θ)) ≈ Diagonal(v ./ β^2) rtol = 1e-14
    @test prior_mean(m, θ) ≈ β .* (s .* τu .* w .+ τx * μx) ./ v rtol = 1e-14
    # The term's constant: log N(0; μ, Q⁻¹) plus the likelihood of w.
    t = LatentTerm("w", m)
    marginal = sum(logpdf(Normal(μx, sqrt(1 / τx + 1 / (si * τu))), wi) for (wi, si) in zip(w, s))
    μ, Q = prior_mean(m, θ), Matrix(precision(m, θ))
    @test log_normalizing_constant(t, θ) ≈ gaussian_constant(Q) - dot(μ, Q * μ) / 2 + marginal rtol = 1e-13
    @test first(prior_linear_term(t, θ)) ≈ Q * μ rtol = 1e-14
    # Defaults: β free, the rest fixed; INLACompat uses R's 7-digit initial values.
    d = MEC()
    @test [h.fixed for h in hyperparameters(d)] == [false, true, true, true]
    @test [h.initial for h in hyperparameters(bind_values(d, w; numerics = INLACompat()))] == [1.0, 9.21034, 0.0, -9.21034]
    @test hyperparameters(bind_values(d, w))[2].initial == log(1e4)
    b = bind_values(MEB(; scale = s), w)
    @test Matrix(precision(b, [1.3, 0.4])) ≈ Diagonal(exp(0.4) .* s ./ 1.3^2) rtol = 1e-14
    @test prior_mean(b, [1.3, 0.4]) == 1.3 .* w
    @test log_normalizing_constant(b, [1.3, 0.4], 0) ≈ gaussian_constant(precision(b, [1.3, 0.4])) rtol = 1e-13
    @test_throws DimensionMismatch bind_values(MEB(; scale = s), w[1:3])
end

@testset "parametric effects of a covariate" begin
    x = [0.5, 1.0, 2.0, 4.0]
    θ = [1.2, log(1.5), log(2.0)]
    for (m, f) in ((CLinear(; range = (0, Inf)), x -> (exp(1.2)) * x),
                   (Sigm(), x -> 1.2 * (x / 1.5)^2 / (1 + (x / 1.5)^2)),
                   (RevSigm(), x -> 1.2 / (1 + (x / 1.5)^2)),
                   (Log1Exp(), x -> 1.2 * log(1 + exp(log(1.5) - log(2.0) * x))),
                   (LogDist(), x -> 1.2 * (1 + exp(1.5 * log(x) - 2.0 * x))))
        b = bind_values(m, x)
        θm = m isa CLinear ? θ[1:1] : m isa Log1Exp ? [1.2, log(1.5), log(2.0)] : θ
        @test prior_mean(b, θm) ≈ f.(x) rtol = 1e-14
        @test Matrix(precision(b, θm)) == b.kappa * I(4)
        @test log_normalizing_constant(b, θm, 0) ≈ 4 * (LOG_NORMC_GAUSSIAN + log(b.kappa) / 2) rtol = 1e-15
    end
    @test CLinear().kappa == exp(14) && Sigm().kappa == 1e8 && LogDist().kappa == exp(14)
    @test [h.name for h in hyperparameters(Sigm())] == ["SIGM beta", "SIGM log_halflife", "SIGM log_shape"]
    @test_throws ArgumentError bind_values(LogDist(), [0.0, 1.0])
end

@testset "prior means: Laplace mode and the implicit gradient" begin
    # meb with Poisson data: the exact gradient of log π̃(θ | y) includes ∂b_p.
    w = collect(range(-1, 1; length = 8))
    terms = [LatentTerm("w", bind_values(MEB(), w))]
    A = sparse([Matrix(1.0I, 8, 8) ones(8)])
    y = [2.0, 1, 3, 2, 4, 6, 5, 9]
    model = LatentGaussianModel(terms, FixedEffects(["(Intercept)"]), A, [ObservationBlock(Likelihood(Poisson), 1:8, y)])
    θ = [0.9, 1.1]
    r = laplace(model, θ)
    g = laplace_gradient(model, θ, r)
    fd = [(laplace(model, θ .+ h .* e).log_posterior - laplace(model, θ .- h .* e).log_posterior) / 2h
          for (e, h) in (([1.0, 0.0], 1e-5), ([0.0, 1.0], 1e-5))]
    @test g ≈ fd rtol = 1e-6
    # With Gaussian data the mode solves (Q + AᵀDA) x = Qμ + AᵀDy.
    gm = LatentGaussianModel(terms, FixedEffects(String[]), sparse(Matrix(1.0I, 8, 8)),
                             [ObservationBlock(Likelihood(Normal; precision = (initial = 0.5, fixed = true)), 1:8, y)])
    Q, μ = Matrix(precision(terms[1].model, θ)), prior_mean(terms[1].model, θ)
    @test laplace(gm, θ).mode ≈ (Q + exp(0.5) * I) \ (Q * μ + exp(0.5) * y) rtol = 1e-10
end

@testset "prw2: finite elements, end corrections and the range prior" begin
    s = [0.0, 0.7, 1.5, 2.1, 3.0, 3.8, 4.4, 5.5, 6.1, 7.0]
    m = PRW2(s)
    Q = Matrix(precision(m, [0.4, log(2.0)]))
    @test issymmetric(Q) && isposdef(Q) && all(Q[i, j] == 0 for i in 1:10, j in 1:10 if abs(i - j) > 2)
    # The end nodes' joint correlation is the Matérn (ν = 3/2) one, up to the
    # couplings between the two ends that R-INLA drops.
    κ = sqrt(12) / 2.0
    Σ = inv(Q) .* exp(0.4)
    matern(d) = (1 + κ * d) * exp(-κ * d)
    @test Σ[1, 1] ≈ 1 rtol = 0.02
    @test Σ[1, 2] ≈ matern(0.7) rtol = 0.02
    @test log_normalizing_constant(m, [0.4, 0.7], 0) ≈ gaussian_constant(precision(m, [0.4, 0.7])) rtol = 1e-12
    # The PC prior of the range: P(r < r0) = α, exactly or to R-INLA's 1e-5 (logit).
    p = pc_prw2_range(2.0, 0.3, 0.8)
    @test prw2_range_cdf(2.0, p.λ, 0.8) ≈ 0.3 rtol = 1e-14
    q = pc_prw2_range(2.0, 0.3, 0.8; numerics = INLACompat())
    c = prw2_range_cdf(2.0, q.λ, 0.8)
    @test abs(log(c / (1 - c)) - log(0.3 / 0.7)) < 1e-5 && q.λ != p.λ
    θr = range(-12, 12; length = 200_001)
    f = exp.(logdensity.(Ref(p), θr))
    @test step(θr) * (sum(f) - (f[1] + f[end]) / 2) ≈ 1 rtol = 1e-6
    @test logdensity(p, 0.3, INLACompat()) ≈ logdensity(p, 0.3) rtol = 1e-7
    @test hyperparameters(m)[2].prior isa IntegratedNestedLaplaceApproximation.PCPRW2Range
end

@testset "cyclic group random walks" begin
    for (order, stencil) in ((1, [2, -1]), (2, [6, -4, 1]))
        g = order == 1 ? GroupRW1(6; cyclic = true, scale_model = false) : GroupRW2(6; cyclic = true, scale_model = false)
        G = Matrix(group_precision(g, [0.5]))
        lag(i, j) = min(mod(i - j, 6), mod(j - i, 6)) + 1
        @test G ≈ exp(0.5) .* [lag(i, j) <= length(stencil) ? stencil[lag(i, j)] : 0 for i in 1:6, j in 1:6] rtol = 1e-15
        @test group_rank_deficiency(g) == 1 && rank(G) == 5
        @test group_log_determinant(g, [0.5]) == 5 / 2 * 0.5
        # R-INLA counts `order` (a bug, corrected under both numerics).
        compat = IntegratedNestedLaplaceApproximation.bind(g, 6; numerics = INLACompat())
        @test group_rank_deficiency(compat) == 1
    end
    @test_throws ArgumentError GroupRW1(5; cyclic = true)                   # scale_model = true
    # A besag group model on a graph with two components: R-INLA counts 1.
    g = load_golden("latent_group_besag")
    for numerics in (ExactNumerics(), INLACompat())
        besag = IntegratedNestedLaplaceApproximation.bind(GroupBesag(golden_group_graph(g)), gint(g.inputs.n); numerics)
        @test group_rank_deficiency(besag) == 2
    end
end

# R-INLA's Qprior at its stored configurations: to rounding, except prw2,
# whose end corrections solve with the interior block (condition number about
# (range/spacing)⁴), so that LAPACK's rounding and ours differ by up to 1e-10
# relative in those entries. The default mec matches R-INLA under INLACompat
# only: exact numerics use the exact log 10⁴, not R's 9.21034. The scaled
# besag group model carries R-INLA's noisy scale.model constant.
# Under INLACompat, R-INLA's bit for bit (but prw2, not yet in R-INLA's arithmetic).
@testset "Qprior at R-INLA's configurations ($name)" for name in M18_GOLDENS
    for numerics in (name == "latent_mec_default" ? (INLACompat(),) : (ExactNumerics(), INLACompat()))
        tolerance = name == "latent_prw2" ? 1e-12 : numerics isa INLACompat ? 0.0 :
                    name == "latent_group_besag" ? 5e-8 : 4e-15
        g, model = m18_model(name; numerics = numerics)
        cf = g.output.configs
        nobs = length(model.observations)
        worst = maximum(cf.config) do k
            full = component_theta(model, gvec(k.theta))
            values = prior_precision_values(model.structure, model.terms, model.ranges, model.fixed, full[(nobs + 1):end], numerics)
            relerr(Matrix(with_values(model.structure, values)), Matrix(gsparse(k.Qprior)))
        end
        @test worst <= tolerance
        nc = get(cf, :constr, nothing) === nothing ? 0 : gint(cf.constr.nc)
        @test nconstraints(model.constraints) == nc
    end
end

# log π(θ | y) from Julia's hyperpriors and normalising constants with R-INLA's
# mode and Gaussian approximation, under INLACompat: R-INLA's value up to
# rounding. The rounding grows with large fixed precisions: fgn couples its
# nodes with κ = 10⁸τ, so that both programs' factorisations and quadratic
# forms lose about 8 digits (offsets within ±2.5e-6 with no trend in θ), as do the
# parametric effects (κ = e¹⁴ or 10⁸) and the default mec (τ_u = 10⁴); and
# R-INLA's finite-difference stencil adds ~1e-7 for Gaussian data. The cyclic
# group models are off by a constant 1.5e-5: their 6 and 7 constraints meet
# singular directions of the prior, where the result depends on the details
# of the kriging regularisation (√ε moves it by 3e-6).
@testset "log posterior from model components ($name)" for name in M18_GOLDENS
    numerics = INLACompat()
    g, model = m18_model(name; numerics = numerics)
    cf = g.output.configs
    A = gsparse(cf.A; symmetric = false)
    constraints = get(cf, :constr, nothing) === nothing ? LinearConstraints(size(A, 2)) :
        LinearConstraints(gmatrix(cf.constr.A), gvec(cf.constr.e))
    b = only(model.observations)
    offsets = map(cf.config) do k
        θ = gvec(k.theta)
        full = component_theta(model, θ)
        Q, Qprior, x̂ = gsparse(k.Q), gsparse(k.Qprior), gvec(k.mean)
        η = A * x̂
        # the latent prior -½ x̂ᵀQx̂ + b_pᵀx̂ (b_p from the prior means), its constant below
        J = sum(loglik(b.likelihood, b.y[i], η[r], full[1], observation_aux(b.aux, i)) for (i, r) in enumerate(b.rows)) -
            dot(x̂, Qprior * x̂) / 2 + dot(prior_linear_term(model, full), x̂)
        G = logpdf(ConditionedGaussian(Q, Q * x̂, constraints; δ = 1.490116e-8), x̂)
        log_hyperprior(model, θ, numerics) + log_latent_normalizing_constant(model, θ) + J - G -
            (gscalar(k.log_posterior_orig) + gscalar(cf.max_log_posterior))
    end
    spread = get(Dict("latent_fgn" => 5e-6, "latent_slm" => 1e-8, "latent_mec_default" => 4e-6,
                      "latent_group_rw1_cyclic" => 3e-6, "latent_group_rw2_cyclic" => 3e-6), name,
                 name in ("latent_mec", "latent_meb", "latent_prw2", "latent_group_besag") || haskey(M18_PARAMETRIC, name) ?
                 1e-6 : 1e-9)
    offset = name in ("latent_group_rw1_cyclic", "latent_group_rw2_cyclic") ? 5e-5 : spread
    # Off the reference platform the configurations' last bits differ (latent_sigm's spread is 1.02e-6 on Windows).
    @test abs(mean(offsets)) < offset + platform_tol(offset)
    @test maximum(offsets) - minimum(offsets) < spread + platform_tol(spread)
end
