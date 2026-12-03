# M14: extended latent models and hyperpriors. Uses relerr
# (test_golden_latent.jl), gaussian_constant (test_structured_latent.jl) and
# LOG_NORMC_GAUSSIAN (gmrf tests).
using IntegratedNestedLaplaceApproximation: precision, nlatent, hyperparameters, log_normalizing_constant, null_space,
    intrinsic_rank_deficiency, logdensity, prior_precision_values, with_values, component_theta, log_hyperprior,
    log_latent_normalizing_constant, loglik, observation_aux, ConditionedGaussian, nconstraints, group_precision,
    group_log_determinant, to_user, wishart_covariance, cholesky_precision, matern_correlation, node_ids, bind,
    sum_to_zero_constraints
using ForwardDiff
include("extended_golden_models.jl")

# ∫ exp(logdensity) over θ by the trapezoidal rule on a fine grid.
prior_mass(p, θ) = (h = step(θ); w = exp.(logdensity.(Ref(p), θ)); h * (sum(w) - (w[1] + w[end]) / 2))

@testset "pc.cor1, logtnormal, logflat, logiflat and Laplace priors" begin
    θ = range(-40, 40; length = 400_001)
    p = PCCorrelation1(0.5, 0.7)
    @test prior_mass(p, θ) ≈ 1 rtol = 1e-8
    # P(ρ > u) = α, with ρ > 0.5 ⇔ θ > log 3.
    @test prior_mass(p, range(log(3), 40; length = 200_001)) ≈ 0.7 rtol = 1e-7
    @test_throws ArgumentError PCCorrelation1(0.5, 0.5)            # needs α > √((1 - u)/2)
    t = LogTNormal(0.5, 2)
    @test prior_mass(t, range(-30, 60; length = 400_001)) ≈ 1 rtol = 1e-8
    @test logdensity(t, 0.3, INLACompat()) - logdensity(t, 0.3) ≈ -0.9189385332 - LOG_NORMC_GAUSSIAN atol = 1e-15
    @test prior_mass(LaplacePrior(1, 0.5), θ) ≈ 1 rtol = 1e-8
    # The documented flat densities, and R-INLA's exp(±θ) under INLACompat.
    @test logdensity(LogFlat(), 1.5) == 1.5 && logdensity(LogIFlat(), 1.5) == -1.5
    # R-INLA's exp(±θ) is a bug, corrected under INLACompat too.
    @test logdensity(LogFlat(), 1.5, INLACompat()) == 1.5 && logdensity(LogIFlat(), 1.5, INLACompat()) == -1.5
end

@testset "Wishart priors" begin
    # The log-Jacobian of θ ↦ vech(Q) in the priors equals the automatic one.
    vech(Q) = [Q[i, j] for j in axes(Q, 2) for i in j:size(Q, 1)]
    for d in 2:4
        p = WishartPrior(d)
        θ = [0.3 .* (1:d); 0.25 .* (1:(d * (d - 1) ÷ 2)) .- 0.6]
        Qof(t) = inv(wishart_covariance(t, d)[1])
        J = ForwardDiff.jacobian(t -> vech(Qof(t)), θ)
        Q = Qof(θ)
        W = IntegratedNestedLaplaceApproximation.wishart_logdensity(Q, p.r, p.R)
        @test logdensity(p, θ) ≈ W + logabsdet(J)[1] rtol = 1e-12
        k = WishartCholeskyPrior(d)
        Jk = ForwardDiff.jacobian(t -> vech(first(cholesky_precision(t, d))), θ)
        Qk = first(cholesky_precision(θ, d))
        @test logdensity(k, θ) ≈ IntegratedNestedLaplaceApproximation.wishart_logdensity(Qk, 30, I(d)) +
                                 logabsdet(Jk)[1] rtol = 1e-12
    end
    # One dimension: R-INLA's wishart1d(2, 1e-4) is a LogGamma(1, 5e-5) prior.
    @test logdensity(WishartPrior(1), [0.7]) ≈ logdensity(LogGamma(1.0, 5e-5), 0.7) rtol = 1e-14
    # Correlations that do not give a positive-definite Σ are shrunk by 0.95 until they do.
    Σ, _ = wishart_covariance([0.0, 0.0, 0.0, 5.0, 5.0, -5.0], 3)
    @test isposdef(Symmetric(Σ)) && Σ[1, 2] < to_user(CorrelationTransform(), 5.0)
end

@testset "Ornstein-Uhlenbeck, ar1c and crw2" begin
    s = [0.0, 0.4, 1.1, 1.3, 2.5]
    θ = [log(2.0), log(0.7)]
    m = OU(s)
    Σ = [exp(-0.7 * abs(a - b)) / 2 for a in s, b in s]
    @test Matrix(precision(m, θ)) ≈ inv(Σ) rtol = 1e-12
    @test log_normalizing_constant(m, θ, 0) ≈ gaussian_constant(precision(m, θ)) rtol = 1e-13
    @test [h.name for h in hyperparameters(m)] == ["Log precision", "Phi_intern"]
    # ar1c: x₁ ~ N(0, 1/κ), xₜ = φxₜ₋₁ + Zₜ₋₁ᵀβ + εₜ, β ~ N(0, Q_β⁻¹).
    Z = [0.3 -1.0; 1.2 0.4; -0.5 0.8; 0.9 0.1; 0.2 -0.7]
    Qβ = [0.5 0.1; 0.1 0.8]
    κ, φ = 2.0, 0.6
    q = κ / (1 - φ^2)
    D = zeros(4, 7)                                            # the innovations ε₂…ε₅ as rows
    for t in 2:5
        D[t - 1, t] = 1
        D[t - 1, t - 1] = -φ
        D[t - 1, 6:7] = -Z[t - 1, :]
    end
    e1 = [1.0; zeros(6)]
    Qc = κ * e1 * e1' + q * D' * D + [zeros(5, 7); zeros(2, 5) Qβ]
    c = AR1C(Z; Qbeta = Qβ)
    θc = [log(κ), log((1 + φ) / (1 - φ))]
    @test Matrix(precision(c, θc)) ≈ Qc rtol = 1e-13
    @test log_normalizing_constant(c, θc, 0) ≈ gaussian_constant(precision(c, θc)) rtol = 1e-12
    c = CRW2(s)
    Q = Matrix(precision(c, [0.3]))
    @test nlatent(c) == 10 && norm(Q * null_space(c)) < 1e-12 && rank(Q) == 8
    @test intrinsic_rank_deficiency(c) == 2 && node_ids(c, s) == [s; -s]
    # The integrated Wiener process: conditionally on the first state, (x₂, v₂)
    # has covariance δ³/3, δ²/2, δ over the first interval (unit τ).
    δ = s[2] - s[1]
    Q1 = Matrix(precision(CRW2(s[1:3]), [0.0]))
    Qcond = Q1[[2, 3, 5, 6], [2, 3, 5, 6]]                    # x₂, x₃, v₂, v₃ given x₁, v₁
    @test inv(Qcond)[[1, 3], [1, 3]] ≈ [δ^3 / 3 δ^2 / 2; δ^2 / 2 δ] rtol = 1e-12
end

@testset "rw2d" begin
    m = RW2D(6, 5)
    R = Matrix(precision(m, [0.0]))
    node(i, j) = i + (j - 1) * 6                                # rows and columns from 1
    # R-INLA's stencil: interior, corner, edge and near-edge diagonals and couplings.
    @test R[node(3, 3), node(3, 3)] == 20 && R[node(3, 3), node(4, 3)] == -8 && R[node(3, 3), node(4, 4)] == 2 &&
          R[node(3, 3), node(5, 3)] == 1
    @test [R[node(1, 1), node(1, 1)], R[node(1, 2), node(1, 2)], R[node(1, 3), node(1, 3)], R[node(2, 2), node(2, 2)],
           R[node(2, 3), node(2, 3)]] == [4, 10, 11, 18, 19]
    @test R[node(1, 1), node(2, 1)] == -4 && R[node(1, 2), node(1, 3)] == -6 && R[node(2, 2), node(2, 3)] == -8
    @test norm(R * null_space(m)) < 1e-12 && rank(R) == 30 - 3
    s = RW2D(6, 5; scale_model = true)
    @test s.scale_constant ≈ exp(mean(log.(diag(pinv(R))))) rtol = 1e-10
    c = Matrix(precision(RW2D(6, 5; cyclic = true), [0.0]))
    @test all(diag(c) .== 20) && rank(c) == 29
    z = Matrix(precision(RW2D(6, 5; zero_boundary = true), [0.0]))
    @test all(diag(z) .== 20) && isposdef(Symmetric(z)) && intrinsic_rank_deficiency(RW2D(6, 5; zero_boundary = true)) == 0
    # rw2diid: η | u ~ N(√(φ/τ) u, (1 - φ)/τ I), u ~ N(0, R*⁻) with R* the scaled rw2d.
    d = RW2DIID(6, 5)
    τ, φ = 2.5, 0.3
    Q = Matrix(precision(d, [log(τ), log(φ / (1 - φ))]))
    B = [I(30) -sqrt(φ / τ) * I(30)]
    @test Q ≈ τ / (1 - φ) * B' * B + [zeros(30, 60); zeros(30, 30) Matrix(precision(s, [0.0]))] rtol = 1e-13
    @test intrinsic_rank_deficiency(d) == 3 && rank(Q) == 57
    # The exact PC prior: d(φ) increases with θ = logit φ and has an exponential prior.
    p = d.phi.prior
    dist(t) = IntegratedNestedLaplaceApproximation.pc_bym2_distance(p.γinv, t)[1]
    @test prior_mass(p, range(-40, 40; length = 400_001)) ≈ exp(-p.λ * dist(-40.0)) - exp(-p.λ * dist(40.0)) rtol = 1e-8
    @test exp(-p.λ * dist(0.0)) ≈ 0.5 rtol = 1e-14                 # P(φ < 1/2) = α
    # R-INLA's tabulated prior (inla.pc.rw2diid.phi), from the eigenvalues of a
    # torus: bit for bit with R's fft() (INLACompatGPL); from the cosines
    # without it, within 1e-8 (9.4e-10 measured).
    g = load_golden("latent_rw2diid")
    t = RW2DIID(6, 5; numerics = INLACompat()).phi.prior.table.compat
    @test parity_match(t.x, gvec(g.inputs.phi_prior_table.x); rtol = 1e-8, atol = 1e-8, what = "rw2diid table") &&
          parity_match(t.y, gvec(g.inputs.phi_prior_table.y); rtol = 1e-8, atol = 1e-8, what = "rw2diid table")
    e = IntegratedNestedLaplaceApproximation.rw2diid_eigenvalues(IntegratedNestedLaplaceApproximation.MITBackend(), 10, 8)
    @test sort(e) ≈ sort(IntegratedNestedLaplaceApproximation.rw2diid_eigenvalues(10, 8)) rtol = 1e-13
end

@testset "besag2, generic2, generic3, multivariate iid and dmatern" begin
    C1, C2 = generic3_matrices(6)
    g = Generic3(C1, C2)
    θ = [0.4, -0.3, 0.0]
    @test Matrix(precision(g, θ)) ≈ exp(0.4) .* C1 .+ exp(-0.3) .* C2 rtol = 1e-15
    @test log_normalizing_constant(g, θ, 0) ≈ gaussian_constant(precision(g, θ)) rtol = 1e-12
    @test [h.name for h in hyperparameters(g)] ==
          ["Log precision for Cmatrix[[1]]", "Log precision for Cmatrix[[2]]", "Log common precision"]
    # The numerical constant per group and replicate: the exact one of G ⊗ Q, replicated.
    t = LatentTerm("x", g; group = GroupAR1(3), nrep = 2)
    θt = [0.4, -0.3, 0.0, 0.8]
    @test log_normalizing_constant(t, θt) ≈ gaussian_constant(precision(t, θt)) rtol = 1e-12
    tc = LatentTerm("x", g; constr = true, group = GroupAR1(3), nrep = 2)
    @test IntegratedNestedLaplaceApproximation.block_constraints(tc).C == sparse(ones(1, 6))
    for (m, θ) in ((IID2D(8), [0.3, -0.2, 0.8]), (IID3D(9), [0.3, -0.2, 0.1, 0.8, -0.4, 0.2]),
                   (IIDKD(3, 9), [0.3, -0.2, 0.1, 0.8, -0.4, 0.2]))
        @test log_normalizing_constant(m, θ, 0) ≈ gaussian_constant(precision(m, θ)) rtol = 1e-12
    end
    Σ, τ = wishart_covariance([0.3, -0.2, 0.8], 2)
    @test Matrix(precision(IID2D(8), [0.3, -0.2, 0.8])) ≈ kron(inv(Σ), I(4)) rtol = 1e-14
    @test sum_to_zero_constraints(IID2D(8)).C == sparse([ones(1, 4) zeros(1, 4); zeros(1, 4) ones(1, 4)])
    # generic2: v ~ N(0, (τ_c C)⁻¹), u | v ~ N(v, I/τ_u) with τ_u = h²/(1 - h²) τ_c.
    C = generic2_matrix(5)
    θ2 = [0.4, 1.2]
    τc, h2 = exp(0.4), 1 / (1 + exp(-1.2))
    τu = h2 / (1 - h2) * τc
    B = [I(5) -I(5)]
    @test Matrix(precision(Generic2(C), θ2)) ≈ τu * B' * B + [zeros(5, 10); zeros(5, 5) τc * Matrix(C)] rtol = 1e-14
    @test log_normalizing_constant(Generic2(C), θ2, 0) ≈
          gaussian_constant(precision(Generic2(C), θ2)) - logdet(Matrix(C)) / 2 rtol = 1e-12
    p2 = hyperparameters(Generic2(C; h2 = (fixed = true,)))[1].prior
    @test logdensity(p2, θ2, ExactNumerics()) == logdensity(LogGamma(1.0, 5e-5), 0.4)     # R-INLA drops a fixed part
    @test logdensity(hyperparameters(Generic2(C))[1].prior, θ2, ExactNumerics()) ≈
          logdensity(LogGamma(1.0, 5e-5), 0.4) + logdensity(LogGamma(1.0, 0.001), 1.6)
    # besag2: x = (a z, z/a + ε) with z ~ Besag(τ), ε ~ N(0, I/κ), and R-INLA's ridge on the first half.
    b = Besag2(edge_graph(load_golden("latent_besag2")); kappa = 100.0)
    τ, a, κ = exp(0.3), exp(0.2), 100.0
    R = Matrix(precision(b.besag, [0.0]))
    @test Matrix(precision(b, [0.3, 0.2])) ≈ [τ * R / a^2 + (κ / a^4 + 1e-3) * I -κ / a^2 * I; -κ / a^2 * I κ * I] rtol = 1e-13
    @test LatentTerm("x", b).diagonal == 0 && LatentTerm("x", b).rankdef == 1
    @test nconstraints(LatentTerm("x", b).constraints) == 2
    loc = [0.1 0.2; 0.5 0.9; 0.3 0.4; 0.8 0.1; 0.6 0.6]
    d = DMatern(loc)
    θd = [0.5, log(0.4), log(0.5)]
    κ = sqrt(8 * 0.5) / 0.4
    E = [exp(-κ * norm(loc[i, :] - loc[j, :])) for i in 1:5, j in 1:5]       # ν = 1/2: exponential
    @test Matrix(precision(d, θd)) ≈ exp(0.5) .* inv(E) rtol = 1e-12
    @test log_normalizing_constant(d, θd, 0) ≈ gaussian_constant(precision(d, θd)) rtol = 1e-12
    # Dual numbers in ν get a finite derivative (a central difference).
    f(ν) = matern_correlation(0.3, 0.4, ν)
    @test ForwardDiff.derivative(f, 1.5) ≈ (f(1.5 + 1e-5) - f(1.5 - 1e-5)) / 2e-5 rtol = 1e-6
end

@testset "exchangeablepos groups, copies with same_as and user-defined models" begin
    n, ρ = 4, 0.6
    gp = GroupExchangeablePos(n)
    θ = [log(ρ / (1 - ρ))]
    R = (1 - ρ) * I(n) + ρ * ones(n, n)
    @test Matrix(group_precision(gp, θ)) ≈ inv(R) rtol = 1e-13
    @test group_log_determinant(gp, θ) ≈ logdet(inv(R)) / 2 rtol = 1e-13
    # same_as: the second copy has no hyperparameter of its own and takes the first's β.
    terms = [LatentTerm("i", IID(3)), LatentTerm("j", bind(Copy("i"; fixed = false, range = (0, 2)), 3)),
             LatentTerm("k", bind(Copy("i"; same_as = "j"), 3))]
    model = LatentGaussianModel(terms, FixedEffects(["(Intercept)"]), sparse([ones(1, 9) 1.0]),
                                [ObservationBlock(Likelihood(Normal), [1], [0.5])])
    @test ntheta(model) == 3
    full = component_theta(model, [0.1, 0.2, 0.7])
    @test full[end][1] == 0.7 && model.terms[3].model.beta.transform == model.terms[2].model.beta.transform
    @test_throws ArgumentError LatentGaussianModel([terms[1], terms[3], terms[2]], FixedEffects(["(Intercept)"]),
                                                   sparse([ones(1, 9) 1.0]), [ObservationBlock(Likelihood(Normal), [1], [0.5])])
    # A user-defined ar1 equals the built-in one, with the exact or the numerical constant.
    u = rgeneric_ar1(6)
    a = AR1(6)
    θa = [0.4, 1.1]
    @test Matrix(precision(u, θa)) ≈ Matrix(precision(a, θa)) rtol = 1e-14
    @test log_normalizing_constant(u, θa, 0) ≈ log_normalizing_constant(a, θa, 0) rtol = 1e-12
    @test log_normalizing_constant(rgeneric_ar1(6; constant = false), θa, 0) ≈ log_normalizing_constant(a, θa, 0) rtol = 1e-12
    @test [h.name for h in hyperparameters(u)] == ["Theta1", "Theta2"]
    @test logdensity(hyperparameters(u)[1].prior, θa) ≈ logpdf(Gamma(1, 1), exp(0.4)) + 0.4 + logpdf(Normal(), 1.1)
end

@testset "scopy" begin
    g = load_golden("latent_scopy")
    W = gmatrix(g.inputs.W)
    # R's inla.scopy.define, up to the signs of the eigenvectors.
    @test abs.(IntegratedNestedLaplaceApproximation.scopy_basis(5)) ≈ abs.(W) rtol = 1e-10
    z = gvec(g.inputs.z)
    s = SCopy("a"; covariate = z, nbeta = 5, basis = W)
    b = [1.0, 0.3, -0.5, 0.2, 0.1]
    # At the knots β is W b; between them, the natural spline through those values.
    atknots = SCopy("a"; covariate = s.knots, nbeta = 5, basis = W)
    @test IntegratedNestedLaplaceApproximation.scopy_beta(atknots, b) ≈ W * b rtol = 1e-12
    @test IntegratedNestedLaplaceApproximation.scopy_beta(s, b) ≈
          [IntegratedNestedLaplaceApproximation.evaluate(IntegratedNestedLaplaceApproximation.NaturalInterpolant(s.knots, W * b), t)
           for t in z] rtol = 1e-12
    lo, hi = extrema(z)
    two = SCopy("a"; covariate = z, nbeta = 2)
    @test IntegratedNestedLaplaceApproximation.scopy_beta(two, [1.0, 2.0]) ≈ 1 .+ 2 .* (z .- (lo + hi) / 2) ./ (hi - lo)
    @test [h.name for h in hyperparameters(two)] == ["Beta0 for {} (scopy mean)", "Beta1 for {} (scopy slope)"]
    @test_throws DimensionMismatch bind(s, 7)
end

# R-INLA's Qprior at its stored configurations: to rounding, except under
# ExactNumerics the scaled rw2d and rw2diid (R-INLA's scale.model constant is
# accurate to only ~1e-4: it factorises R + 1.8e-12 I and cancels variances
# of order 1e12 by kriging, which INLACompat reproduces), and dmatern (the
# Matérn correlations of these goldens' R-INLA, with its build's Bessel
# function, differ from the exact ones and from those INLACompat computes
# with Rmath_jll's by up to 1e-8 relative; its fits are compared with goldens
# of a build with Rmath_jll, compat_latent2.R). Under INLACompat the
# precision is assembled here as the package's model does, not as R-INLA's
# pre-opt Qfunction sums its terms (which the fits do, bit for bit): to an
# ulp.
@testset "Qprior at R-INLA's configurations ($name)" for name in (EXTENDED_PRIOR_GOLDENS..., EXTENDED_GOLDENS...)
    dmatern = name in ("latent_dmatern", "latent_dmatern_fixed")
    exact = name in ("latent_rw2d_scaled", "latent_rw2diid") ? 1e-4 : dmatern ? 2e-7 : 4e-15
    for numerics in (ExactNumerics(), INLACompat())
        tolerance = numerics isa INLACompat && !dmatern ? parity(2e-15, exact) : exact
        g, model = extended_model(name; numerics = numerics)
        cf = g.output.configs
        nobs = length(model.observations)
        worst = maximum(cf.config) do k
            full = component_theta(model, gvec(k.theta))
            values = prior_precision_values(model.structure, model.terms, model.ranges, model.fixed, full[(nobs + 1):end])
            relerr(Matrix(with_values(model.structure, values)), Matrix(gsparse(k.Qprior)))
        end
        @test worst < tolerance
        nc = get(cf, :constr, nothing) === nothing ? 0 : gint(cf.constr.nc)
        @test nconstraints(model.constraints) == nc
    end
end

# log π(θ | y) from Julia's hyperpriors and normalising constants with R-INLA's
# mode and Gaussian approximation, under INLACompat. The difference from
# R-INLA is zero up to rounding (1e-12 for Poisson data): R-INLA with the
# fixes has the ½ of pc.cor0 (fix/028-pc-cor0-missing-half), dmatern's total (034) and the
# constants of scopy, rw2diid and generic2 (037, 036 and 035) that the
# official program got wrong. The spread is larger for Gaussian data
# (R-INLA's stencil noise), iid2d/iid3d (R-INLA's finite-difference Wishart
# Jacobian), dmatern (R-INLA's correlations), the copies (κ = 1e8) and besag2
# (κ = e¹⁴).
@testset "log posterior from model components ($name)" for name in (EXTENDED_PRIOR_GOLDENS..., EXTENDED_GOLDENS...)
    numerics = INLACompat()
    g, model = extended_model(name; numerics = numerics)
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
    spread = name == "prior_logflat" ? 2e-6 : name in ("latent_iid2d", "latent_iid3d") ? 2e-7 :
        name in ("latent_dmatern", "latent_dmatern_fixed") ? 2e-6 :
        name in ("latent_copy_sameas", "latent_scopy", "latent_besag2") ? 1e-6 : 1e-10
    @test mean(offsets) ≈ 0.0 atol = max(spread, 1e-11)
    @test maximum(offsets) - minimum(offsets) < spread
end
