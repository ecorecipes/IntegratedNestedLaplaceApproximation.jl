using IntegratedNestedLaplaceApproximation: ccd_points, ccd_log_weights, design_points, design_table,
    prune_weights, ThetaMode, theta_from_z, z_from_theta, INLA_EARLY_STOP, laplace, symmetric_eigen, MITBackend,
    golub_reinsch_svd, gsl_cholesky!, gsl_cholesky_solve!, gsl_lu_decomp!, gsl_lu_solve, gsl_lu_invert, gsl_sort_index
using DataFrames: DataFrame

@testset "Symmetric eigendecomposition (GSL's order and signs)" begin
    # R-INLA's Hessian for lgcp_1d_spde (verbose log): GSL gives the smaller
    # eigenvalue first, with eigenvectors (0.774, 0.633) and (-0.633, 0.774)
    # (INLACompat's eigensolver; ExactNumerics takes LAPACK's with its own
    # convention, test/numerics/test_mit_replacements.jl).
    λ, V = symmetric_eigen([0.906 -0.631; -0.631 1.161], INLACompat())
    @test λ[1] < λ[2]
    @test V ≈ [0.774 -0.633; 0.633 0.774] atol = 2e-3
    rng = Random.Xoshiro(3)
    for n in 1:7
        B = randn(rng, n, n)
        A = B + B'
        λ, V = symmetric_eigen(A, INLACompat())
        @test V' * V ≈ I atol = 1e-13
        @test V * Diagonal(λ) * V' ≈ A atol = 1e-12
        @test sort(λ) ≈ eigvals(Symmetric(A)) atol = 1e-12
    end
    λ, V = symmetric_eigen([2.0 0 0; 0 1 0; 0 0 3], INLACompat())    # already diagonal: unsorted, identity
    # GSL's order with INLACompatGPL; LAPACK's (sorted) without it
    @test TEST_GPL ? λ == [2, 1, 3] && V == I : λ == [1, 2, 3] && abs.(V) == [0 1 0; 1 0 0; 0 0 1]
    λ, V = symmetric_eigen([2.0 0 0; 0 1 0; 0 0 3])                  # ExactNumerics: increasing
    @test λ == [1, 2, 3] && V == [0 1 0; 1 0 0; 0 0 1]
end

# GSL's dense linear algebra comes from INLACompatGPL's ports under INLACompat
# (the hooks of src/numerics/dense_linear_algebra.jl), whose MIT fallbacks,
# LAPACK's, agree to rounding (up to the eigenvectors' signs and order).
TEST_GPL && @testset "GSL's dense linear algebra (INLACompatGPL)" begin
    G = INLACompatGPL.GSLLinalg
    rng = Random.Xoshiro(17)
    for n in 1:7
        B = randn(rng, n + 2, n)
        A = B' * B + 0.1I
        λ, V = symmetric_eigen(A, INLACompat())
        @test (λ, V) == G.eigen_symmv(A)
        λm, Vm = symmetric_eigen(MITBackend(), A)
        @test sort(λ) ≈ λm rtol = 1e-12
        @test abs.(V[:, sortperm(λ)]' * Vm) ≈ I atol = 1e-8
        @test golub_reinsch_svd(B, INLACompat()) == G.SV_decomp(B)
        U, S, W = golub_reinsch_svd(MITBackend(), B)
        @test S ≈ G.SV_decomp(B)[2] rtol = 1e-12
        @test U * Diagonal(S) * W' ≈ B rtol = 1e-12
        L, Lm = copy(A), copy(A)
        @test gsl_cholesky!(L) == G.cholesky_decomp1!(copy(A)) == gsl_cholesky!(MITBackend(), Lm) == true
        @test LowerTriangular(L) ≈ LowerTriangular(Lm) rtol = 1e-12
        b = randn(rng, n)
        @test gsl_cholesky_solve!(copy(b), L) == G.cholesky_solve!(copy(b), L)
        @test gsl_cholesky_solve!(MITBackend(), copy(b), Lm) ≈ A \ b rtol = 1e-10
        C = randn(rng, n, n)
        LU, p = gsl_lu_decomp!(copy(C))
        @test (LU, p) == G.LU_decomp!(copy(C))
        LUm, pm = gsl_lu_decomp!(MITBackend(), copy(C))
        @test pm == p
        @test LUm ≈ LU rtol = 1e-12
        @test gsl_lu_solve(LU, p, b) == G.LU_solve(LU, p, b)
        @test gsl_lu_solve(MITBackend(), LUm, pm, b) ≈ C \ b rtol = 1e-8
        @test gsl_lu_invert(LU, p) == G.LU_invert(LU, p)
        @test gsl_lu_invert(MITBackend(), LUm, pm) ≈ inv(C) rtol = 1e-8
    end
    @test !gsl_cholesky!([1.0 2.0; 2.0 1.0]) && !gsl_cholesky!(MITBackend(), [1.0 2.0; 2.0 1.0])
end

# R-INLA prunes mixture weights in the order of GSL's heapsort index, which
# decides where equal weights go: INLACompatGPL's port, bit for bit GSL's;
# the MIT fallback (sortperm) puts them in index order.
TEST_GPL && @testset "GSL's heapsort index (INLACompatGPL)" begin
    sort_index = Base.Libc.Libdl.dlsym(INLACompatGPL.GSL_jll.libgsl_handle, :gsl_sort_index)
    rng = Random.Xoshiro(5)
    agree = true
    for _ in 1:200
        x = round.(rand(rng, rand(rng, 0:30)); digits = 1)          # with ties
        p = zeros(Csize_t, length(x))
        ccall(sort_index, Cvoid, (Ptr{Csize_t}, Ptr{Float64}, Csize_t, Csize_t), p, x, 1, length(x))
        q = gsl_sort_index(x)
        agree &= q == p .+ 1 && x[gsl_sort_index(MITBackend(), x)] == x[q]
    end
    @test agree
end

@testset "CCD designs reproduce R-INLA's table" begin
    g = load_golden("ccd_designs").output
    for m in 1:12
        block = g.blocks[Symbol(m)]
        table = reduce(vcat, permutedims.(collect.(block.rows)))
        X = ccd_points(m)
        @test size(X) == (gint(block.nrow), m)
        @test Int.(sign.(X)) == table
        @test all(r -> norm(r) ≈ 1 || norm(r) == 0, eachrow(X))
    end
    @test [size(ccd_points(m), 1) for m in 1:52] == Int.(g.nexp)
end

@testset "CCD weights" begin
    for m in 2:6
        X = ccd_points(m)
        f = 1.1 * sqrt(m)
        logw = ccd_log_weights(size(X, 1), m, f)
        S = sum(exp(logw[j]) * exp(-f^2 * norm(X[j, :])^2 / 2) for j in axes(X, 1))
        @test S / exp(logw[1]) ≈ 1.1^2 / (1.1^2 - 1) rtol = 1e-13
    end
end

# An explicit CCD (compat_ccd_mlik, R-INLA's int.strategy = "ccd"): R-INLA's
# integrated log marginal likelihood is then that of the Gaussian with the
# skewness corrections, the Gaussian estimate where they are scaled to
# σ⁺σ⁻ = 1; INLACompat is R-INLA's bit for bit, that included.
@testset "An explicit CCD's marginal likelihood, INLACompat" begin
    g = load_golden("compat_ccd_mlik")
    o = g.output
    df = DataFrame(y = gvec(g.inputs.data.y), time = Int.(gvec(g.inputs.data.time)))
    r = inla(@inlaformula(y ~ -1 + f(time, AR1())), df; design = CCDDesign(), numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, o; name = "compat_ccd_mlik")
    TEST_GPL && @test r.mlik.integration == r.mlik.gaussian
end

@testset "prune_weights" begin
    w = [0.5, 0.3, 0.15, 0.04, 0.01]
    @test prune_weights(w, 0.97) ≈ [0.5, 0.3, 0.15, 0.04, 0] ./ 0.99
    @test prune_weights(w, 0.999) ≈ w
    @test prune_weights([1.0, 0.0, 0.0], 0.999) == [1.0, 0.0, 0.0]
end

function injected_mode(o)
    m = o.misc
    return ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode), sqrt.(gvec(m.cov_intern_eigenvalues)),
                     gmatrix(m.cov_intern_eigenvectors), gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
end

@testset "design points and weights at R-INLA's mode ($name)" for name in
        ("gaussian_regression", "poisson_iid_rw1", "latent_rw_scaled", "latent_ar1")
    g, model = golden_model_for_design(name)
    o = g.output
    mode = injected_mode(o)
    θs, zs, logw = design_points(GridDesign(), mode)
    @test all(z_from_theta(mode, θ) ≈ z for (θ, z) in zip(θs, zs))
    matched = falses(length(θs))
    worst_θ = worst_w = 0.0
    for k in o.configs.config
        θk = gvec(k.theta)
        d, j = findmin([norm(θk .- θ) for θ in θs])
        matched[j] = true
        worst_θ = max(worst_θ, d / norm(θk))
        worst_w = max(worst_w, abs((gscalar(k.log_posterior) - gscalar(k.log_posterior_orig)) - logw[j]))
    end
    @test worst_θ < 1e-14
    @test worst_w < 1e-13
    # R-INLA stores exactly the configurations that were not early-stopped.
    stopped = [laplace(model, θ).log_posterior - mode.log_posterior < INLA_EARLY_STOP for θ in θs]
    @test matched == .!stopped
end

@testset "UserDesign: R-INLA's int.design" begin
    d = UserDesign([0.0 1.0; 2.0 3.0; 4.0 5.0], [1.0, 2.0, 1.0])
    @test d.weights == [0.25, 0.5, 0.25]                          # normalised, as GMRFLib_design_read
    @test UserDesign([0.0 1.0 1.0; 2.0 3.0 2.0; 4.0 5.0 1.0]).weights == d.weights     # weights in the last column
    @test_throws ArgumentError UserDesign([0.0 1.0], [-1.0])
    @test_throws ArgumentError UserDesign([0.0 1.0], [1.0]; std = true, expert = true)
    @test_throws DimensionMismatch UserDesign([0.0 1.0], [1.0, 2.0])
    # Under ExactNumerics a user design is a quadrature with the points' own
    # weights: the grid's points in θ with their volumes (the grid's weights
    # times the orthants' σ^±), or in standardised units with the grid's
    # weights, give the grid's marginal likelihood; an expert design's
    # weights stand for the posterior and give none.
    g = load_golden("poisson_iid_rw1")
    df = DataFrame(y = gvec(g.inputs.data.y), x = gvec(g.inputs.data.x), g = Int.(gvec(g.inputs.data.g)),
                   t = Int.(gvec(g.inputs.data.t)), E = gvec(g.inputs.data.E))
    fit(design) = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, design)
    grid = fit(GridDesign())
    mode = grid.theta.mode
    side(z, k) = z > 0 ? mode.σplus[k] : z < 0 ? mode.σminus[k] : (mode.σplus[k] + mode.σminus[k]) / 2
    θs, zs, logw = design_points(GridDesign(), mode)
    volumes = [exp(w) * prod(side(z[k], k) for k in eachindex(z)) for (z, w) in zip(zs, logw)]
    X, _, f = design_table(GridDesign(), 2)
    @test fit(UserDesign(permutedims(reduce(hcat, θs)), volumes)).mlik.integration ≈ grid.mlik.integration rtol = 1e-14
    @test fit(UserDesign(f .* X, exp.(logw); std = true)).mlik.integration ≈ grid.mlik.integration rtol = 1e-14
    @test isnan(fit(UserDesign(permutedims(reduce(hcat, θs)), volumes; expert = true)).mlik.integration)
end

# A "user.expert" design whose weights are a "user" design's posterior
# weights is the same posterior, with the same CPO values under both numerics
# (as in R-INLA with the fixes, fix/082-user-expert-cpo).
@testset "UserDesign: a user.expert design's CPO ($(nameof(typeof(numerics))))" for numerics in
        (ExactNumerics(), INLACompat())
    g = load_golden("poisson_iid_rw1")
    df = DataFrame(y = gvec(g.inputs.data.y), x = gvec(g.inputs.data.x), g = Int.(gvec(g.inputs.data.g)),
                   t = Int.(gvec(g.inputs.data.t)), E = gvec(g.inputs.data.E))
    fit(design) = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, design,
                       cpo = true, numerics)
    θ = fit(EmpiricalBayes()).theta.mode.θ
    points = permutedims(reduce(hcat, [θ .+ [a, b] for a in (-0.3, 0.0, 0.3) for b in (-0.3, 0.0, 0.3)]))
    user = fit(UserDesign(points, ones(9)))
    L = [c.log_posterior + c.log_weight for c in user.theta.configurations]
    expert = fit(UserDesign(points, exp.(L .- maximum(L)); expert = true))
    @test expert.theta.weights ≈ user.theta.weights rtol = 1e-12
    for v in (:cpo, :pit)
        @test all(isapprox.(collect(skipmissing(getproperty(expert.cpo, v))), collect(skipmissing(getproperty(user.cpo, v)));
                           rtol = 1e-12))
    end
end
