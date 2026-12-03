using IntegratedNestedLaplaceApproximation: precision, nlatent, hyperparameters, log_normalizing_constant, null_space,
    intrinsic_rank_deficiency, sum_to_zero_constraints, nconstraints, adjacency_matrix, connected_components,
    scaled_structure, replicate_constraints, group_precision, group_log_determinant, group_rank_deficiency, bind,
    r_splinefun, r_spline_derivative, derivative, logdensity, ar_marginal, prior_precision_values, with_values, component_theta,
    log_hyperprior, log_latent_normalizing_constant, loglik, observation_aux, ConditionedGaussian, to_user
include("structured_golden_models.jl")

# Dense log density at zero of N(0, Q⁻¹): what R-INLA's numerical constants compute.
gaussian_constant(Q) = -size(Q, 1) / 2 * log(2π) + logdet(Symmetric(Matrix(Q))) / 2

const TEST_GRAPH = [[2, 5], [1, 3, 6, 7], [2, 4, 7], [3, 8], [1, 6], [2, 5, 7], [2, 3, 6, 8], [4, 7],
                    [10], [9, 11], [10, 12], [11], Int[]]

@testset "graphs and the Besag model" begin
    W = adjacency_matrix(TEST_GRAPH)
    @test W == adjacency_matrix(Matrix(W) .* 3 + I)          # values and diagonal ignored
    @test connected_components(W) == [collect(1:8), collect(9:12), [13]]
    m = Besag(TEST_GRAPH)
    @test Matrix(precision(m, [log(2.0)])) == 2 .* (Diagonal(vec(sum(W; dims = 2))) - Matrix(W))
    @test intrinsic_rank_deficiency(m) == 3                    # two components and an isolated node
    @test norm(precision(m, [0.0]) * null_space(m)) == 0
    c = sum_to_zero_constraints(m)
    @test Matrix(c.C) == [ones(1, 8) zeros(1, 5); zeros(1, 8) ones(1, 4) 0]
    s = Besag(TEST_GRAPH; scale_model = true)
    @test intrinsic_rank_deficiency(s) == 2
    @test precision(s, [log(3.0)])[13, 13] ≈ 3                 # unit variance for the isolated node
    for nodes in (1:8, 9:12)                                     # unit generalised variance per component
        R = Matrix(scaled_structure(s))[nodes, nodes]
        @test exp(mean(log.(diag(pinv(R))))) ≈ 1 rtol = 1e-12
    end
    @test nconstraints(LatentTerm("s", Besag(adjacency_matrix(TEST_GRAPH[1:8]))).constraints) == 1
end

@testset "BYM and BYM2" begin
    τ, φ = 2.5, 0.3
    m = BYM2(TEST_GRAPH)
    Q = Matrix(precision(m, [log(τ), log(φ / (1 - φ))]))
    n = 13
    R = Matrix(scaled_structure(m.besag))
    # η = (√(1-φ) v + √φ u)/√τ: η | u ~ N(√(φ/τ) u, (1-φ)/τ I), u ~ N(0, R⁻).
    B = [I(n) -sqrt(φ / τ) * I(n)]
    @test Q ≈ τ / (1 - φ) * B' * B + [zeros(n, 2n); zeros(n, n) R] rtol = 1e-14
    @test intrinsic_rank_deficiency(m) == 2
    @test sum_to_zero_constraints(m).C[:, 1:n] == spzeros(2, n)
    b = BYM(TEST_GRAPH)
    Qb = Matrix(precision(b, [log(2.0), log(3.0)]))
    @test Qb[1:n, 1:n] == 2I && Qb[(n + 1):end, (n + 1):end] ≈ 2I + 3 * Matrix(scaled_structure(b.besag))
end

@testset "PC prior of the BYM2 mixing parameter" begin
    m = BYM2(TEST_GRAPH)
    p = m.phi.prior
    @test p isa PCBYM2Phi{Nothing}
    # d(φ) increases with θ and has an exponential prior: P(a < θ < b) = exp(-λd(a)) - exp(-λd(b)).
    θ = range(-40, 40; length = 400_001)
    density = exp.(logdensity.(Ref(p), θ))
    d(t) = IntegratedNestedLaplaceApproximation.pc_bym2_distance(p.γinv, t)[1]
    @test step(θ) * (sum(density) - (density[1] + density[end]) / 2) ≈ exp(-p.λ * d(-40)) - exp(-p.λ * d(40)) rtol = 1e-8
    @test exp(-p.λ * d(0.0)) ≈ 0.5 rtol = 1e-14                 # P(φ < 1/2) = α
    # PCBYM2Phi(u, α) is completed for the model's graph, in either numerics.
    for numerics in (ExactNumerics(), INLACompat())
        given = BYM2(TEST_GRAPH; phi = PCBYM2Phi(0.4, 2 / 3), numerics).phi.prior
        own = IntegratedNestedLaplaceApproximation.bym2_phi_prior(BYM2(TEST_GRAPH; numerics).besag, 0.4, 2 / 3, numerics)
        @test logdensity.(Ref(given), [-2.0, 0.5, 3.0]) == logdensity.(Ref(own), [-2.0, 0.5, 3.0])
    end
    @test_throws ArgumentError logdensity(PCBYM2Phi(0.5, 0.5), 0.0)
    # The table R-INLA's front end builds (inla.pc.bym.phi), reproduced under
    # INLACompat bit for bit: R's TAUCS path (inla.qinv and inla.qlogdet), and
    # R's exp and log, the C library's. Below logit φ = -10 the distances
    # d(φ) = √(aa - bb) are differences of nearly equal numbers, so that
    # R-INLA's sTiles solver gave a table 1e-2 away there. Either tabulates the
    # prior from 28 distances, 1e-3 off the exact prior normalised over the
    # table.
    g = load_golden("latent_bym2")
    table = BYM2(golden_graph(g); numerics = INLACompat()).phi.prior.table.compat
    # (without the companion within 5e-12: 2.7e-13 measured)
    @test parity_match(table.x, gvec(g.inputs.phi_prior_table.x); rtol = 5e-12, atol = 5e-12, what = "bym2 table") &&
          parity_match(table.y, gvec(g.inputs.phi_prior_table.y); rtol = 5e-12, atol = 5e-12, what = "bym2 table")
end

@testset "FMM spline and table prior" begin
    x = [0.0, 0.3, 1.1, 1.5, 2.9, 3.0, 4.2]
    cubic(t) = t^3 - 2t^2 + 0.5t - 1
    s = r_splinefun(x, cubic.(x))                               # FMM end conditions reproduce cubics
    @test s(2.0) ≈ cubic(2.0) atol = 1e-12
    @test r_spline_derivative(s)(0.7) ≈ 3 * 0.7^2 - 4 * 0.7 + 0.5 rtol = 1e-12
    t = TablePrior(x, cubic.(x))
    @test logdensity(t, 1.1) == cubic(1.1)
    @test logdensity(t, 5.2) - logdensity(t, 4.7) ≈ logdensity(t, 4.7) - logdensity(t, 4.2) rtol = 1e-10   # linear outside
end

@testset "generic, proper Besag and z models: exact normalising constants" begin
    C = sparse([2.0 -1 0; -1 2 -1; 0 -1 2])
    g0 = Generic0(C)
    @test precision(g0, [log(3.0)]) ≈ 3 .* C rtol = 1e-15
    g1 = Generic1(C)
    θ = [log(2.0), 0.4]
    @test log_normalizing_constant(g1, θ, 0) ≈ gaussian_constant(precision(g1, θ)) rtol = 1e-13
    for (m, θ) in ((BesagProper(TEST_GRAPH), [0.3, -0.5]), (BesagProper2(TEST_GRAPH), [0.3, 1.2]))
        @test log_normalizing_constant(m, θ, 0) ≈ gaussian_constant(precision(m, θ)) rtol = 1e-12
    end
    Z = [1.0 0.5; 0.2 1.0; 0.0 0.3]
    z = ZModel(Z; kappa = 10.0)
    @test log_normalizing_constant(z, [0.7], 0) ≈ gaussian_constant(precision(z, [0.7])) rtol = 1e-12
    @test sum_to_zero_constraints(z).C == sparse([0 0 0 1.0 1.0])
end

@testset "stored zeros of user matrices are graph edges (R-INLA's zeros.rm = FALSE)" begin
    entries(Q) = Set(zip(findnz(Q)[1], findnz(Q)[2]))
    # Explicit zeros at (2, 3) and (3, 2), and at (1, 3) on one side only.
    C = sparse([1, 2, 3, 1, 2, 2, 3, 1], [1, 2, 3, 2, 1, 3, 2, 3], [2.0, 2.0, 2.0, -1.0, -1.0, 0.0, 0.0, 0.0], 3, 3)
    edges = Set((i, j) for i in 1:3, j in 1:3)
    for Q in (precision(Generic0(C), [0.3]), precision(Generic0(C), [0.3], INLACompat()),
              precision(Generic1(C), [0.3, 0.2]), precision(Generic1(C), [0.3, 0.2], INLACompat()))
        @test entries(Q) == edges
    end
    @test precision(Generic0(C), [0.3]) == exp(0.3) .* C
    # A dense matrix gives its nonzeros, as R's inla.as.sparse.
    @test nnz(precision(Generic0(Matrix(C)), [0.3])) == 5
    # z: Z's stored entries, and the zeros R-INLA's B stores at (n + 1, 1) and
    # (1, n + 1), also where Z[1, 1] is not stored.
    for Z in (sparse([1, 2, 3, 2], [1, 2, 2, 1], [0.0, 1.0, 0.3, 0.2], 3, 2), [0.0 0.0; 0.2 1.0; 0.0 0.3])
        z = ZModel(Z; kappa = 10.0)
        for Q in (precision(z, [0.7]), precision(z, [0.7], INLACompat()))
            @test (1, 4) in entries(Q) && (4, 1) in entries(Q)
        end
    end
    # generic2 (C on the v block) and generic3.
    for Q in (precision(Generic2(C), [0.3, 0.2]), precision(Generic2(C), [0.3, 0.2], INLACompat()))
        @test entries(Q[4:6, 4:6]) == edges
    end
    g3 = Generic3(C, sparse(1.0I, 3, 3))
    @test entries(precision(g3, [0.3, 0.2, 0.0])) == entries(precision(g3, [0.3, 0.2, 0.0], INLACompat())) == edges
    # slm: W's stored zero at (1, 4), and the zero that t(X) %*% X stores
    # where X's orthogonal columns cancel, also for a dense X (R's Matrix).
    W = sparse([1, 2, 2, 3, 3, 4, 1], [2, 1, 3, 2, 4, 3, 4], [1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.0], 4, 4)
    X = [1.0 1.0; 1.0 -1.0; 0.5 1.0; 0.5 -1.0]
    slm = SLM(X, W; Qbeta = Diagonal([0.5, 0.25]), rho_min = -1, rho_max = 1)
    for Q in (precision(slm, [0.3, 0.2]), precision(slm, [0.3, 0.2], INLACompat()))
        @test issubset([(1, 4), (4, 1), (5, 6), (6, 5)], entries(Q))
    end
    @test (1, 4) ∉ entries(precision(SLM(X, Matrix(W); Qbeta = Diagonal([0.5, 0.25]), rho_min = -1, rho_max = 1),
                                     [0.3, 0.2]))
    # stored_sum keeps the zeros of sums and of its operands (R's Matrix).
    A, B = sparse([1.0 0; 0 2]), sparse([-1.0 0; 3 0])
    @test stored_sum(A, B) == A + B && nnz(stored_sum(A, B)) == 3 && nnz(A + B) == 2
    @test nnz(stored_sum(A, B, sparse([0.0 0; 0 0]))) == 3
end

@testset "seasonal model" begin
    m = Seasonal(10; period = 3)
    R = Matrix(precision(m, [0.0]))
    @test R[1, 1:4] == [1, 1, 1, 0] && R[5, 3:7] == [1, 2, 3, 2, 1]
    @test rank(R) == 10 - 2 && intrinsic_rank_deficiency(m) == 2
    @test norm(R * null_space(m)) == 0
    s = Seasonal(12; period = 4, scale_model = true)
    N = null_space(s)
    P = nullspace(N')                                           # the generalised variance of the scaled model is one
    @test exp(mean(log.(diag(P * inv(P' * Matrix(precision(s, [0.0])) * P) * P')))) ≈ 1 rtol = 1e-10
end

@testset "AR(p)" begin
    ψ = [0.5, -0.3, 0.2]
    θ = [log(2.0); log.((1 .+ ψ) ./ (1 .- ψ))]
    m = AR(3, 12)
    # Autocorrelations from the Yule-Walker recursion with the Durbin-Levinson coefficients.
    φ = IntegratedNestedLaplaceApproximation.ar_coefficients(ψ)
    Qmarg, σ² = ar_marginal(ψ)
    ρ = [1.0; inv(Qmarg)[2:end, 1]]
    for k in 4:12
        push!(ρ, sum(φ[j] * ρ[k - j] for j in 1:3))
    end
    Σ = [ρ[abs(i - j) + 1] / 2.0 for i in 1:12, j in 1:12]
    @test Matrix(precision(m, θ)) ≈ inv(Σ) rtol = 1e-10
    @test log_normalizing_constant(m, θ, 0) ≈ gaussian_constant(precision(m, θ)) rtol = 1e-12
    @test σ² ≈ 1 - sum(φ .* ρ[2:4]) rtol = 1e-14
    @test [h.name for h in hyperparameters(m)] == ["Log precision", "Intern PACF1", "Intern PACF2", "Intern PACF3"]
    c = AR1(9; cyclic = true)
    @test log_normalizing_constant(c, θ[1:2], 0) ≈ gaussian_constant(precision(c, θ[1:2])) rtol = 1e-13
    # Under INLACompat, R-INLA's ar_marginal_distribution with GSL's LU
    # factorisations: values from R-INLA's libgsl for an AR(5).
    Q5, σ5 = IntegratedNestedLaplaceApproximation.inla_ar_marginal([0x1.4p-1, -0x1.8p-2, 0x1p-2, -0x1p-3, 0x1p-4])
    @test σ5 === 0x1.ecf22ef000001p-2
    @test parity_match(Q5[:, 1], [0x1.08db48ebe51c4p+1, -0x1.04b7dbc835879p+1, 0x1.5f810607114f7p+0,
                                  -0x1.8713c9ac504a3p-1, 0x1.08db48ebe51abp-2]; rtol = 1e-13, what = "AR(5) Q")
    @test parity_match(Q5[:, 3], [0x1.5f810607114f7p+0, -0x1.a580be724d8a3p+1, 0x1.2af2c1ca5dcf2p+2,
                                  -0x1.a580be724d8a4p+1, 0x1.5f810607114f7p+0]; rtol = 1e-13, what = "AR(5) Q")
    @test Matrix(precision(m, θ, INLACompat())) ≈ Matrix(precision(m, θ)) rtol = 1e-13
end

@testset "group models" begin
    n = 4
    ρ = 0.35
    ex = bind(GroupExchangeable(), n)
    θ = [log((1 + (n - 1) * ρ) / (1 - ρ))]
    R = (1 - ρ) * I(n) + ρ * ones(n, n)
    @test Matrix(group_precision(ex, θ)) ≈ inv(R) rtol = 1e-13
    @test group_log_determinant(ex, θ) ≈ logdet(inv(R)) / 2 rtol = 1e-13
    for cyclic in (false, true)
        ar = GroupAR1(5; cyclic = cyclic)
        θa = [log((1 + ρ) / (1 - ρ))]
        G = Matrix(group_precision(ar, θa))
        corr = cyclic ? inv(G) : [ρ^abs(i - j) for i in 1:5, j in 1:5]
        cyclic || @test G ≈ inv(corr) rtol = 1e-13
        @test group_log_determinant(ar, θa) ≈ logdet(G) / 2 rtol = 1e-12
    end
    rw = GroupRW1(6)
    @test group_rank_deficiency(rw) == 1 && hyperparameters(rw)[1].fixed
    @test exp(mean(log.(diag(pinv(Matrix(group_precision(rw, [0.0]))))))) ≈ 1 rtol = 1e-10
    gar = GroupAR(2, 6)
    @test group_log_determinant(gar, [0.0, 0.5, -0.2]) ≈ logdet(Matrix(group_precision(gar, [0.0, 0.5, -0.2]))) / 2 rtol = 1e-12
    @test [h.name for h in hyperparameters(gar)] == ["Group Log precision", "Group Intern PACF1", "Group Intern PACF2"]
end

@testset "grouped and replicated terms" begin
    # A proper model: the term's constant is the exact log density at zero.
    t = LatentTerm("i", IID(3); group = GroupAR1(4), nrep = 2)
    θ = [0.4, 0.9]
    @test nlatent(t) == 24
    Q = precision(t, θ)
    G = group_precision(t.group, θ[2:2])
    @test Q == kron(sparse(1.0I, 2, 2), kron(G, precision(t.model, θ[1:1])))
    @test log_normalizing_constant(t, θ) ≈ gaussian_constant(Q) rtol = 1e-13
    # Constraints per group and replicate: each row repeated over blocks, as R-INLA orders them.
    c = replicate_constraints(LinearConstraints([1.0 1 0; 0 1 1], [0.0, 2.0]), 2)
    @test Matrix(c.C) == [1 1 0 0 0 0; 0 0 0 1 1 0; 0 1 1 0 0 0; 0 0 0 0 1 1] && c.e == [0, 0, 2, 2]
    rw = LatentTerm("t", RW1(1:5); group = bind(GroupExchangeable(), 3))
    @test nconstraints(rw.constraints) == 3 && rw.rankdef == 1
    # An intrinsic model: ½ log|G ⊗ Q|⁺ over the rank (N - r)(ngroup - r_g).
    t2 = LatentTerm("t", RW1(1:5); constr = false, diagonal = 0, group = GroupRW1(3))
    θ2 = [0.3, 0.0]
    λ = eigvals(Symmetric(Matrix(precision(t2, θ2))))
    positive = λ[λ .> 1e-10]
    @test length(positive) == 4 * 2
    # The constant omits the structure determinants: compare θ-differences.
    θ3 = [1.1, 0.0]
    λ3 = eigvals(Symmetric(Matrix(precision(t2, θ3))))
    @test log_normalizing_constant(t2, θ3) - log_normalizing_constant(t2, θ2) ≈
          (sum(log.(λ3[λ3 .> 1e-10])) - sum(log.(positive))) / 2 rtol = 1e-10
end

@testset "copy" begin
    c = bind(Copy("i"; fixed = false), 3)
    @test hyperparameters(c)[1].initial == 0.1 && !hyperparameters(c)[1].fixed
    @test only(hyperparameters(Copy("i"))).initial == 1.0 && only(hyperparameters(Copy("i"))).fixed
    Q = Matrix(precision(c, [0.7]))
    κ = 1e8
    @test Q ≈ κ * [0.49I(3) -0.7I(3); -0.7I(3) I(3)] rtol = 1e-15
    @test log_normalizing_constant(c, [0.7], 0) ≈ 3 * (LOG_NORMC_GAUSSIAN + log(κ) / 2)
    r = Copy("i"; range = (0, 2))
    @test to_user(hyperparameters(r)[1].transform, 0.0) == 1
end

# R-INLA's Qprior at its stored configurations. Scaled models carry R-INLA's
# noisy scale.model constants (class T2); everything else agrees to rounding.
@testset "Qprior at R-INLA's configurations ($name)" for name in STRUCTURED_GOLDENS
    scaled = name in ("latent_besag_scaled", "latent_bym2")
    for numerics in (ExactNumerics(), INLACompat())
        g, model = structured_model(name; numerics = numerics)
        cf = g.output.configs
        nobs = length(model.observations)
        worst = maximum(cf.config) do k
            full = component_theta(model, gvec(k.theta))
            values = prior_precision_values(model.structure, model.terms, model.ranges, model.fixed, full[(nobs + 1):end])
            relerr(Matrix(with_values(model.structure, values)), Matrix(gsparse(k.Qprior)))
        end
        @test worst < (scaled ? 5e-8 : 4e-15)
        nc = get(cf, :constr, nothing) === nothing ? 0 : gint(cf.constr.nc)
        @test nconstraints(model.constraints) == nc
    end
end

# log π(θ | y) from Julia's hyperpriors and normalising constants with R-INLA's
# mode and Gaussian approximation. The difference from R-INLA is 0 (R-INLA with
# the fixes has the bym and bym2 normalising constants and the factor ½ of
# pc.cor0 that the official program got wrong,
# fix/035-bym-generic2-normalising-constant,
# fix/036-bym2-rw2diid-normalising-constant and fix/028-pc-cor0-missing-half).
# Gaussian data carry R-INLA's stencil noise (1e-7; the offsets' spread is up
# to 5.05e-7, in latent_seasonal), and z and copy its κ = 1e8 conditioning.
@testset "log posterior from model components ($name)" for name in STRUCTURED_GOLDENS
    numerics = INLACompat()
    g, model = structured_model(name; numerics = numerics)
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
        J = sum(loglik(b.likelihood, b.y[i], η[r], full[1], observation_aux(b.aux, i)) for (i, r) in enumerate(b.rows)) -
            dot(x̂, Qprior * x̂) / 2
        G = logpdf(ConditionedGaussian(Q, Q * x̂, constraints; δ = 1.490116e-8), x̂)
        log_hyperprior(model, θ, numerics) + log_latent_normalizing_constant(model, θ) + J - G -
            (gscalar(k.log_posterior_orig) + gscalar(cf.max_log_posterior))
    end
    @test mean(offsets) ≈ 0.0 atol = 1e-6
    @test maximum(offsets) - minimum(offsets) < (name in ("latent_z", "latent_copy") ? 5e-6 : 1.5e-6)
end
