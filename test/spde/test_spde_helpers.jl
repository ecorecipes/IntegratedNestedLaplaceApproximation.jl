using IntegratedNestedLaplaceApproximation: SPDE2, SPDE3

# R-INLA's SPDE helpers (test/reference/R/model_helpers.R, spde_helpers.R):
# the θ-to-φ maps and precisions of an spde2 PC Matérn, a non-stationary
# Matérn and an spde3 model, inla.spde.make.block.A and
# inla.spde2.matern.sd.basis, R's numbers bit for bit under INLACompat.

helpers_csc(m) = SparseMatrixCSC(Int(only(m.nrow)), Int(only(m.ncol)), Int.(gvec(m.p)) .+ 1, Int.(gvec(m.i)),
                                       gvec(m.x))

function helpers_mesh(g)
    loc, tv = gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv))
    return TriangleMesh(loc[:, 1:2], tv)
end

# The model with R-INLA's matrices.
function helpers_spde(o, mesh)
    θ = gvec(o.theta)
    hyper = [Hyperparameter("Theta$k", IdentityTransform(), FlatPrior(), 0.0) for k in eachindex(θ)]
    transform = Symbol(only(o.transform))
    if haskey(o, :M3)
        M = (helpers_csc(o.M0), helpers_csc(o.M1), helpers_csc(o.M2), helpers_csc(o.M3))
        return SPDE3(mesh, M, Tuple(gmatrix(o[Symbol("B$k")]) for k in 0:3), hyper; transform)
    end
    M = (helpers_csc(o.M0), helpers_csc(o.M1), helpers_csc(o.M2))
    return SPDE2(mesh, M, Tuple(gmatrix(o[Symbol("B$k")]) for k in 0:2), hyper; transform)
end

@testset "SPDE θ-to-φ maps and precisions: R-INLA's bit for bit ($name)" for name in (:pcmatern, :nonstationary,
                                                                                      :spde3)
    g = load_golden("model_helpers")
    mesh = helpers_mesh(g)
    o = g.output[name]
    spde = helpers_spde(o, mesh)
    θ = gvec(o.theta)
    if spde isa SPDE2
        @test platform_equal(spde2_theta2phi0(spde, θ; numerics = INLACompat()), gvec(o.phi0))
        @test platform_equal(spde2_theta2phi1(spde, θ; numerics = INLACompat()), gvec(o.phi1))
        @test platform_equal(spde2_theta2phi2(spde, θ; numerics = INLACompat()), gvec(o.phi2))
        @test spde2_theta2phi0(spde, θ) ≈ gvec(o.phi0) rtol = 1e-14
    end
    R = helpers_csc(o.Q)
    Q = spde_precision(spde, θ; numerics = INLACompat())
    @test platform_equal(Q, R)
    # exactly: the model's own precision, symmetric, R-INLA's to rounding
    Qx = spde_precision(spde, θ)
    @test Qx == Qx'
    @test Qx ≈ R rtol = 1e-12
end

@testset "SPDE precisions of the package's models" begin
    g = load_golden("model_helpers")
    mesh = helpers_mesh(g)
    o = g.output.pcmatern
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (1.0, 0.5), numerics = INLACompat())
    # the PC Matérn model's B matrices take R's lgamma, the companion's
    TEST_GPL && @test spde_precision(spde, gvec(o.theta); numerics = INLACompat()) == helpers_csc(o.Q)
    @test spde_precision(spde, gvec(o.theta)) ≈ helpers_csc(o.Q) rtol = 1e-12
    @test_throws DimensionMismatch spde_precision(spde, [0.1])
    # draws have the model's covariance
    X = spde_sample(Random.MersenneTwister(1), spde, gvec(o.theta); n = 4000)
    v = diag(Matrix(qinv(spde_precision(spde, gvec(o.theta)))))
    @test size(X) == (size(helpers_csc(o.Q), 1), 4000)
    @test maximum(abs.(vec(var(X; dims = 2)) ./ v .- 1)) < 5 * sqrt(2 / 4000) * 3
end

@testset "basis(A; block): R-INLA's inla.spde.make.block.A bit for bit" begin
    g = load_golden("spde_helpers")
    A = helpers_csc(g.inputs.A)
    block, weights = Int.(gvec(g.inputs.block)), gvec(g.inputs.weights)
    for rescale in (:none, :count, :weights, :sum)
        B = basis(A; block, n_block = 5, weights, block_rescale = rescale)
        @test B == helpers_csc(g.output.block_A[rescale])
    end
    @test basis(A; block = block) == helpers_csc(g.output.block_A.unweighted)
    @test basis(A; block = 1) == sparse(sum(A; dims = 1))
    @test_throws ArgumentError basis(A; block, block_rescale = :mean)
    @test_throws DimensionMismatch basis(A; block = [1, 2])
end

@testset "spde2_matern_sd_basis: R-INLA's ($name)" for (name, method, local_offset) in
        (("sd_basis_1", 1, false), ("sd_basis_1_local", 1, true), ("sd_basis_0", 0, false),
         ("sd_basis_0_local", 0, true))
    g = load_golden("spde_helpers")
    mesh = helpers_mesh(g)
    B_sd, B_range = gmatrix(g.inputs.B_sd), gmatrix(g.inputs.B_range)
    o = g.output[Symbol(name)]
    b = spde2_matern_sd_basis(mesh, B_sd, B_range; method, local_offset_compensation = local_offset,
                              numerics = INLACompat())
    @test platform_equal(b.B_tau, gmatrix(o.B_tau))
    @test platform_equal(b.B_kappa, gmatrix(o.B_kappa))
    x = spde2_matern_sd_basis(mesh, B_sd, B_range; method, local_offset_compensation = local_offset)
    @test x.B_tau ≈ gmatrix(o.B_tau) rtol = 1e-6
    @test x.B_kappa ≈ gmatrix(o.B_kappa) rtol = 1e-14
end

# inla.matern.cov's oscillating models and its smoothness ν ≤ 0, and
# inla.matern.cov.s2 with θ and norm.corr (test/reference/R/matern_cov_oscillating.R):
# R's values bit for bit with the companion (R's `^`, gamma, besselK and
# besselJ, the C library's cos), within rounding otherwise.
@testset "matern_cov: R-INLA's oscillating models and ν ≤ 0" begin
    g = load_golden("matern_cov_oscillating")
    x = gvec(g.inputs.x)
    o = g.output
    for r in o.oscillating
        ν, κ, θ, d, norm = only(gvec(r.nu)), only(gvec(r.kappa)), only(gvec(r.theta)), Int(only(gvec(r.d))),
                           only(r.norm_corr)
        value = gvec(r.value)
        TEST_GPL && @test matern_cov(ν, κ, x; d, theta = θ, norm_corr = norm, numerics = INLACompat()) == value
        @test matern_cov(ν, κ, x; d, theta = θ, norm_corr = norm) ≈ value rtol = 1e-10
    end
    for r in o.limits
        ν, d, corr = only(gvec(r.nu)), Int(only(gvec(r.d))), only(r.corr)
        value = gvec(r.value)
        TEST_GPL && @test isequal(matern_cov(ν, 2.0, x; d, corr, numerics = INLACompat()), value)
        @test all(isapprox.(matern_cov(ν, 2.0, x; d, corr), value; rtol = 1e-12) .| (isinf.(value)))
    end
    for r in o.s2
        ν, θ, norm = only(gvec(r.nu)), only(gvec(r.theta)), only(r.norm_corr)
        value = gvec(r.value)
        y = x[x .<= π]
        TEST_GPL && @test matern_cov_s2(ν, 3.0, y; theta = θ, norm_corr = norm, numerics = INLACompat()) == value
        @test matern_cov_s2(ν, 3.0, y; theta = θ, norm_corr = norm) ≈ value rtol = 1e-12
    end
    # θ = 0 is the Matérn model, to the Riemann sum's accuracy
    @test matern_cov(1.5, 2.0, [0.5, 1.0]; theta = 0.0) ≈ matern_cov(1.5, 2.0, [0.5, 1.0]) rtol = 1e-3
end
