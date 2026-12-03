using IntegratedNestedLaplaceApproximation: GMRFLibConstraint

# R-INLA's sparse-matrix tools and inla.scale.model (test/reference/R/qtools.R,
# TAUCS, constant clock): under INLACompat R-INLA's results bit for bit, under
# ExactNumerics the exact quantities, checked against dense linear algebra.

qtools_golden() = load_golden("qtools")
golden_triplets(s) = gsparse(s; symmetric = false)

# Q⁻¹ conditioned on A x = e, densely.
function dense_conditioned_covariance(Q, A)
    Σ = inv(Matrix(Q))
    isempty(A) && return Σ
    W = Σ * A'
    return Σ - W * ((A * W) \ W')
end

@testset "qinv, qsolve, qsample and qreordering: R-INLA's bit for bit" begin
    g = qtools_golden()
    inp, o = g.inputs, g.output
    Q = golden_triplets(inp.Q)
    A, e = gmatrix(inp.A), gvec(inp.e)
    constr(k) = (A = A[1:k, :], e = e[1:k])
    compat = INLACompat()
    @test qinv(Q; numerics = compat) == golden_triplets(o.qinv.none)
    # inla.qinv orders by METIS whatever its reordering
    @test qinv(Q; reordering = :identity, numerics = compat) == golden_triplets(o.qinv.identity)
    @test all(qinv(Q; constr = constr(k), numerics = compat) == golden_triplets(o.qinv.constr[k]) for k in 1:3)
    B1, B3 = gmatrix(inp.B1), gmatrix(inp.B3)
    for r in ("auto", "metis", "identity", "reverseidentity"), m in ("solve", "forward", "backward")
        @test qsolve(Q, B1; reordering = r, method = m, numerics = compat) == gmatrix(o.qsolve[Symbol(r, "_", m, "_1")])
        @test qsolve(Q, B3; reordering = r, method = m, numerics = compat) == gmatrix(o.qsolve[Symbol(r, "_", m, "_3")])
    end
    @test qsolve(Q, vec(B1); numerics = compat) == vec(gmatrix(o.qsolve.auto_solve_1))
    for r in (:auto, :metis, :identity, :reverseidentity)
        ours, theirs = qreordering(Q; reordering = r), o.qreordering[r]
        @test ours.name == only(theirs.name) && ours.code == gint(theirs.code)
        @test ours.reordering == Int.(theirs.reordering) && ours.ireordering == Int.(theirs.ireordering)
    end
    # the result of qreordering names the reordering of qsolve
    @test qsolve(Q, B3; reordering = qreordering(Q; reordering = :identity), method = :forward, numerics = compat) ==
          gmatrix(o.qsolve.identity_forward_3)
    X, b, mu = gmatrix(inp.X), gvec(inp.b), gvec(inp.mu)
    same(s, golden) = s.sample == X && s.logdens == gvec(golden.logdens) && s.mean == gvec(golden.mean)
    @test same(qsample(Q; sample = X, numerics = compat), o.qsample.plain)
    @test same(qsample(Q; sample = X, b = b, numerics = compat), o.qsample.b)
    @test same(qsample(Q; sample = X, mu = mu, numerics = compat), o.qsample.mu)
    @test same(qsample(Q; sample = X, b = b, mu = mu, numerics = compat), o.qsample.b_mu)
    @test all(same(qsample(Q; sample = X, b = b, mu = mu, constr = constr(k), numerics = compat), o.qsample.constr[k])
              for k in 1:3)
end

@testset "qinv, qsolve and qsample under ExactNumerics" begin
    g = qtools_golden()
    inp = g.inputs
    Q = golden_triplets(inp.Q)
    n = size(Q, 1)
    A, e = gmatrix(inp.A), gvec(inp.e)
    pattern = Q .!= 0
    for k in 0:3
        Σ = dense_conditioned_covariance(Q, A[1:k, :])
        ours = qinv(Q; constr = k == 0 ? nothing : (A = A[1:k, :], e = e[1:k]))
        @test (ours .!= 0) == pattern
        @test Matrix(ours) ≈ Σ .* pattern rtol = 1e-12
    end
    @test qinv(Q; constr = LinearConstraints(A[1:1, :], e[1:1])) ≈ qinv(Q; constr = (A = A[1:1, :], e = e[1:1]))
    B = gmatrix(inp.B3)
    @test qsolve(Q, B) ≈ Matrix(Q) \ B rtol = 1e-12
    for r in (:metis, :identity, :reverseidentity), m in (:forward, :backward)
        # L is unique for a given ordering, so the solves agree with TAUCS's
        @test qsolve(Q, B; reordering = r, method = m) ≈ qsolve(Q, B; reordering = r, method = m, numerics = INLACompat()) rtol = 1e-12
    end
    p = qreordering(Q; reordering = :metis).ireordering
    L = cholesky(Matrix(Q)[p, p]).L
    @test qsolve(Q, B; method = :forward)[p, :] ≈ L \ B[p, :] rtol = 1e-12
    X, b, mu = gmatrix(inp.X), gvec(inp.b), gvec(inp.mu)
    for k in 0:3
        constr = k == 0 ? nothing : (A = A[1:k, :], e = e[1:k])
        exact = qsample(Q; sample = X, b = b, mu = mu, constr = constr)
        compat = qsample(Q; sample = X, b = b, mu = mu, constr = constr, numerics = INLACompat())
        @test exact.sample == X
        @test exact.mean ≈ compat.mean rtol = 1e-6
        @test exact.logdens ≈ compat.logdens rtol = 1e-8
    end
    # the constrained mean and the log-density of the exact formulas
    Qd = Matrix(Q)
    μ = mu + Qd \ b
    Ak, ek = A[1:2, :], e[1:2]
    Σ = inv(Qd)
    m = μ - Σ * Ak' * ((Ak * Σ * Ak') \ (Ak * μ - ek))
    s = qsample(Q; sample = X, b = b, mu = mu, constr = (A = Ak, e = ek))
    @test s.mean ≈ m rtol = 1e-12
    t = Ak * μ - ek
    density(x) = -n / 2 * log(2π) + logdet(Qd) / 2 - dot(x - μ, Qd * (x - μ)) / 2 - logdet(Ak * Ak') / 2 +
                 log(2π) + logdet(Ak * Σ * Ak') / 2 + dot(t, (Ak * Σ * Ak') \ t) / 2
    @test s.logdens ≈ density.(eachcol(X)) rtol = 1e-12
end

@testset "qsample draws" begin
    g = qtools_golden()
    inp = g.inputs
    Q = golden_triplets(inp.Q)
    A, e = gmatrix(inp.A), gvec(inp.e)
    Σ = dense_conditioned_covariance(Q, A[1:2, :])
    mu = gvec(inp.mu)
    N = 20000
    for numerics in (ExactNumerics(), INLACompat())
        s = qsample(N, Q; mu = mu, constr = (A = A[1:2, :], e = e[1:2]), logdens = true,
                    rng = Random.Xoshiro(20261130), numerics = numerics)
        @test size(s.sample) == (size(Q, 1), N)
        # INLACompat's kriging has GMRFLib's √ε on A Q⁻¹ Aᵀ
        @test maximum(abs, A[1:2, :] * s.sample .- e[1:2]) < (numerics isa INLACompat ? 1e-6 : 1e-10)
        # moments within five Monte Carlo standard errors
        sd = sqrt.(max.(diag(Σ), 0) ./ N)
        free = sd .> 1e-6
        @test maximum(abs.(vec(Statistics.mean(s.sample; dims = 2)) - s.mean)[free] ./ sd[free]) < 5
        se = sqrt.((diag(Σ) * diag(Σ)' .+ Σ .^ 2) ./ N)
        @test maximum(abs.(cov(s.sample; dims = 2) - Σ)[free, free] ./ se[free, free]) < 5
        # the log-density of a draw is that of the point
        @test s.logdens[1:5] ≈ qsample(Q; sample = s.sample[:, 1:5], mu = mu, constr = (A = A[1:2, :], e = e[1:2]),
                                       numerics = numerics).logdens rtol = 1e-10
    end
    s = qsample(3, Q; rng = Random.Xoshiro(1))
    @test s isa Matrix{Float64} && size(s) == (size(Q, 1), 3)
    @test qsample(Q; rng = Random.Xoshiro(1), numerics = INLACompat()) isa Matrix{Float64}
    @test_throws ArgumentError qsolve(Q, gmatrix(inp.B1); reordering = :amd)
    @test_throws ArgumentError qsolve(Q, gmatrix(inp.B1); method = :lower)
    @test_throws ArgumentError qreordering(Q; reordering = :nested)
end

@testset "scale_model: R-INLA's bit for bit, and exact" begin
    g = qtools_golden()
    inp, o = g.inputs, g.output.scale_model
    L, R2, P = golden_triplets(inp.laplacian), golden_triplets(inp.rw2), golden_triplets(inp.proper)
    m = size(R2, 1)
    cases = (laplacian = (L, (A = ones(1, 20), e = [0.0])), rw2 = (R2, (A = [ones(m)'; collect(1.0:m)'], e = [0.0, 0.0])),
             proper = (P, nothing), partial = (L, (A = [ones(20)'; Float64.(1:20 .<= 3)'], e = [0.0, 0.0])))
    for (name, (Q, constr)) in pairs(cases)
        s = scale_model_internal(Q; constr = constr, numerics = INLACompat())
        @test s.Q == golden_triplets(o[name].Q)
        @test s.var == gvec(o[name].var)
        @test scale_model(Q; constr = constr, numerics = INLACompat()) == s.Q
        # exact: per component, the conditioned covariance (dense), its geometric mean one;
        # R-INLA's √ε ridge moves the second-order random walk's by 7e-6
        exact = scale_model_internal(Q; constr = constr)
        @test exact.Q ≈ s.Q rtol = 1e-5
        @test exact.var ≈ s.var rtol = 1e-5
        for nodes in IntegratedNestedLaplaceApproximation.connected_components(
                IntegratedNestedLaplaceApproximation.adjacency_matrix(Q))
            length(nodes) == 1 && (@test exact.Q[only(nodes), only(nodes)] == 1.0; continue)
            Qc = Matrix(exact.Q[nodes, nodes])
            Ac = constr === nothing ? zeros(0, length(nodes)) : constr.A[:, nodes]
            Ac = Ac[[any(!iszero, r) for r in eachrow(Ac)], :]
            Z = isempty(Ac) ? Matrix(1.0I, length(nodes), length(nodes)) : nullspace(Ac)
            Σ = Z * ((Z' * Qc * Z) \ Z')
            @test diag(Σ) ≈ exact.var[nodes] rtol = 1e-10
            @test exp(Statistics.mean(log, diag(Σ))) ≈ 1 rtol = 1e-12
        end
    end
    # A singular component whose constraints do not span its null space
    W = sparse([1, 2, 2, 3], [2, 1, 3, 2], 1.0, 3, 3)
    R = spdiagm(0 => vec(sum(W; dims = 2))) - W
    @test_throws ArgumentError scale_model(R)
    @test_throws ArgumentError scale_model(R; constr = (A = [1.0 0 0], e = [0.0]))
end
