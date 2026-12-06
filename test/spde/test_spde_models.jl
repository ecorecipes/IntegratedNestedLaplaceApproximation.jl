using IntegratedNestedLaplaceApproximation: precision, log_normalizing_constant, logdensity, hyperparameters,
    numerical_log_normalizing_constant, LinearConstraints, LatentGaussianModel, ObservationBlock, laplace,
    laplace_gradient, LogPosterior, nbasis
using IntegratedNestedLaplaceApproximation: ForwardDiff, quadgk

# The golden SPDE models (test/reference/R/spde_models.R) built with the package API.
function spde_golden_model(name)
    g = load_golden(name)
    d = g.inputs.data
    mesh = name == "spde_1d" ? IntervalMesh(gvec(g.inputs.knots)) :
           TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    alpha = haskey(g.inputs, :alpha) ? gscalar(g.inputs.alpha) : 2.0
    spde = name == "spde_matern" ? spde2_matern(mesh) :
           spde2_pcmatern(mesh; prior_range = Tuple(gvec(g.inputs.prior_range)),
                          prior_sigma = Tuple(gvec(g.inputs.prior_sigma)), alpha)
    A = basis(mesh, name == "spde_1d" ? gvec(d.x) : hcat(gvec(d.sx), gvec(d.sy)))
    @test A == gsparse(g.inputs.A; symmetric = false)
    y = gvec(d.y)
    rows = findall(!isnan, y)
    obs = name == "spde_poisson" ?
          ObservationBlock(Likelihood(Poisson), rows, y[rows]; aux = (E = gvec(d.E)[rows],)) :
          ObservationBlock(Likelihood(Normal), rows, y[rows])
    term = LatentTerm("field", spde)
    model = LatentGaussianModel([term], FixedEffects(["(Intercept)"]), hcat(A, ones(size(A, 1))), [obs])
    return g, term, model
end

const SPDE_GOLDENS = ("spde_gaussian", "spde_poisson", "spde_matern", "spde_1d", "spde_fractional_gaussian")

# Latent indices of the field (configs$contents counts the predictors first).
function field_range(cf)
    k = findfirst(==("field"), String.(cf.contents.tag))
    start = Int(cf.contents.start[k]) - gint(cf.mnpred)
    return start:(start + Int(cf.contents.length[k]) - 1)
end

@testset "spde2 objects match R-INLA's" begin
    o = MESH_GOLDEN.output
    mesh = golden_mesh(o)
    pc = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    @test pc.B[1] == gmatrix(o.pcmatern.B0)
    @test pc.B[2] == gmatrix(o.pcmatern.B1)
    @test pc.B[3] == gmatrix(o.pcmatern.B2)
    range, sigma = hyperparameters(pc)
    λ1, λ2, dim = gvec(o.pcmatern.hyper.theta1.param)
    @test (range.prior.λ, sigma.prior.λ, range.prior.dim) == (λ1, λ2, dim)
    @test [range.initial, sigma.initial] == [gscalar(o.pcmatern.hyper.theta1.initial), gscalar(o.pcmatern.hyper.theta2.initial)]
    @test (range.name, range.user_name, sigma.name, sigma.user_name) == ("log(Range)", "Range", "log(Stdev)", "Stdev")
    m = spde2_matern(mesh)
    @test m.B[1] == gmatrix(o.matern.B0) && m.B[2] == gmatrix(o.matern.B1) && m.B[3] == gmatrix(o.matern.B2)
    μ = gvec(o.matern.theta_mu)
    @test [h.initial for h in hyperparameters(m)] ≈ μ rtol = 1e-15
    @test [h.prior.distribution.μ for h in hyperparameters(m)] ≈ μ rtol = 1e-15
    @test [h.prior.distribution.σ^-2 for h in hyperparameters(m)] ≈ diag(gmatrix(o.matern.theta_Q))
    # A fixed component, as prior.range = c(0.5, NA).
    fixed = spde2_pcmatern(mesh; prior_range = (0.5, missing), prior_sigma = (1.0, 0.5))
    @test hyperparameters(fixed)[1].fixed && hyperparameters(fixed)[1].initial == log(0.5)
end

@testset "fractional α: spde2 objects match R-INLA's" begin
    g = load_golden("spde_fractional_objects")
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    mesh1 = IntervalMesh(gvec(g.inputs.knots))
    @test IntegratedNestedLaplaceApproximation.fractional_coefficients(0.8, :null) == [1.0, 0.8]
    @test_throws ArgumentError spde2_matern(mesh; alpha = 2.5)
    @test_throws ArgumentError spde2_matern(mesh; alpha = 1.5, B_tau = repeat([0.0 1.0 0.0], nbasis(mesh), 1))
    models = (matern15 = spde2_matern(mesh; alpha = 1.5),
              matern15_null = spde2_matern(mesh; alpha = 1.5, fractional_method = :null),
              pcmatern15 = spde2_pcmatern(mesh; alpha = 1.5, prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5)),
              matern08_1d = spde2_matern(mesh1; alpha = 0.8),
              matern08_1d_null = spde2_matern(mesh1; alpha = 0.8, fractional_method = :null))
    for (name, m) in pairs(models)
        o = g.output[name]
        # The stored entries of M₀, M₁ and the upper triangle of M₂ (all that
        # R-INLA reads; fmesher's G₂ is not exactly symmetric), bit for bit.
        for (k, key) in ((1, :M0), (2, :M1), (4, :M2))
            R = gsparse(o[key]; symmetric = false)
            @test platform_equal(m.M[k][eachindex(m.upper)], [R[i, j] for (i, j) in m.upper])
        end
        @test all(m.B[k][1:1, :] == gmatrix(o[Symbol("B$(k - 1)")])[1:1, :] for k in 1:3)
    end
    # The default θ prior (R-INLA's 4π for 1-D meshes is a bug, not reproduced).
    @test [h.initial for h in hyperparameters(models.matern15)] ≈ gvec(g.output.matern15.theta_mu) rtol = 1e-15
end

# Q(θ) from R-INLA's configurations (class T1: within two ulps of the largest
# entry, 2.3e-16 relative at most; on the 1-D mesh bit for bit), on the
# reference platform (golden.jl; 3.4e-15 on Linux).
@testset "Qprior of the spde2 model at R-INLA's configurations ($name)" for name in SPDE_GOLDENS
    g, term, model = spde_golden_model(name)
    cf = g.output.configs
    r = field_range(cf)
    nlik = name == "spde_poisson" ? 0 : 1
    worst = 0.0
    for k in cf.config
        haskey(k, :Qprior) || continue
        θ = gvec(k.theta)[(nlik + 1):end]
        Qr = Matrix(gsparse(k.Qprior)[r, r])
        worst = max(worst, maximum(abs.(Matrix(precision(term, θ)) .- Qr)) / maximum(abs, Qr))
    end
    @test worst < (REFERENCE_PLATFORM ? 4.5e-16 : 1e-13)
end

# log π̃(θ | y) at R-INLA's configurations: hyperpriors (pc.matern or mvnorm),
# the numerical normalising constant, likelihood and Gaussian approximation.
# R-INLA's values carry its finite-difference noise (Gaussian data) and its
# Newton tolerance (Poisson data), class T2.
@testset "Laplace at R-INLA's configurations ($name, $(nameof(typeof(numerics))))" for name in SPDE_GOLDENS,
        numerics in (ExactNumerics(), INLACompat())
    g, _, model = spde_golden_model(name)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    worst_lp = worst_mode = 0.0
    for k in cf.config
        res = laplace(model, gvec(k.theta); numerics = numerics, cmin = 0)
        worst_lp = max(worst_lp, abs(res.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
        x̂ = gvec(k.mean)
        worst_mode = max(worst_mode, maximum(abs.(res.mode .- x̂)) / maximum(abs, x̂))
    end
    @test worst_mode < 1e-8
    @test worst_lp < (name == "spde_poisson" ? 3e-5 : 2e-6)
end

# At a long range and large σ the field's prior is ill-conditioned (condition
# number ~4e11): the latent mode is found, but rounding moves x by ~3e-8 along
# directions the data do not see, above the exact-mode step tolerance.
@testset "Newton iterations with an ill-conditioned SPDE prior (exact numerics)" begin
    _, _, model = spde_golden_model("spde_poisson")
    θ = [4.833985787381456, 2.508081800680995]
    r = laplace(model, θ; cmin = 0)
    @test r.iterations < 25
    @test laplace(model, θ; cmin = 0, numerics = INLACompat()).mode ≈ r.mode rtol = 1e-5
end

@testset "PC priors of the Matérn range and standard deviation" begin
    for (prior, tail) in ((PCRange(0.5, 0.1; dim = 2), θ -> θ < log(0.5)), (PCRange(2.0, 0.3; dim = 1), θ -> θ < log(2.0)),
                          (PCStdev(1.5, 0.05), θ -> θ > log(1.5)))
        density(θ) = exp(logdensity(prior, θ))
        @test quadgk(density, -Inf, Inf)[1] ≈ 1 rtol = 1e-10
        threshold = prior isa PCRange ? log(prior.range0) : log(prior.σ0)
        mass = prior isa PCRange ? quadgk(density, -Inf, threshold)[1] : quadgk(density, threshold, Inf)[1]
        @test mass ≈ prior.α rtol = 1e-10
    end
end

@testset "numerical normalising constant and its derivative" begin
    mesh = golden_mesh(MESH_GOLDEN.output)
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    θ = [-0.4, 0.3]
    Q = Matrix(precision(spde, θ))
    n = nbasis(mesh)
    @test log_normalizing_constant(spde, θ, 0) ≈ -n / 2 * log(2π) + logdet(Q) / 2 rtol = 1e-13
    # With R's constr = TRUE for SPDE models (integrate to zero) and a ridge.
    term = LatentTerm("field", spde; extraconstr = integrate_to_zero(spde))
    @test term.diagonal == 1e-4
    C = Matrix(term.constraints.C)
    Qd = Q + 1e-4 * I
    expected = -n / 2 * log(2π) + logdet(Qd) / 2 - logdet(C * C') / 2 + log(2π) / 2 + logdet(C * (Qd \ C')) / 2
    @test log_normalizing_constant(term, θ) ≈ expected rtol = 1e-12
    # ForwardDiff derivatives (from the selected inverse) against central differences.
    for t in (LatentTerm("field", spde), term)
        f(x) = log_normalizing_constant(t, x)
        h = 1e-5
        fd = [(f(θ .+ h .* e) - f(θ .- h .* e)) / 2h for e in ([1.0, 0.0], [0.0, 1.0])]
        @test ForwardDiff.gradient(f, θ) ≈ fd rtol = 1e-7
    end
end

@testset "selected inverse of a supernodal factor (a finer mesh)" begin
    mesh = mesh_2d([0.0 0.0; 1 0; 1 1; 0 1]; max_edge = (0.08, 0.3), offset = (0.1, 0.3))
    Q = precision(spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5)), [-0.5, 0.2])
    chol = IntegratedNestedLaplaceApproximation.SparseCholesky(Q)
    @test !(IntegratedNestedLaplaceApproximation.selinv(chol.factor; depermute = true).Z isa SparseMatrixCSC)
    Z = IntegratedNestedLaplaceApproximation.selected_inverse(chol)
    Σ = inv(Matrix(Q))
    rows, cols, values = findnz(Z)
    @test maximum(abs(values[k] - Σ[rows[k], cols[k]]) for k in eachindex(values)) < 1e-12 * maximum(abs, Σ)
    @test all(Z[i, j] != 0 for (i, j, _) in zip(findnz(Q)...))
end

@testset "implicit θ-gradient of log π̃ with an SPDE term" begin
    _, _, model = spde_golden_model("spde_gaussian")
    lp = LogPosterior(model; cmin = 0)
    θ = [2.8, 0.2, -0.8]
    r = laplace(model, θ; cmin = 0)
    grad = laplace_gradient(model, θ, r; cmin = 0)
    h = 1e-4
    fd = map(1:3) do k
        e = zeros(3); e[k] = h
        (laplace(model, θ .+ e; cmin = 0).log_posterior - laplace(model, θ .- e; cmin = 0).log_posterior) / 2h
    end
    @test grad ≈ fd rtol = 1e-6
end
