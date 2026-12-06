# fmesher's raw bases and Matérn tools (test/reference/R/fm_raw_basis.R):
# fm_raw_basis, fm_matern_precision (bit for bit under INLACompat),
# fm_covariance and fm_matern_sample (by moments).

const RAW_BASIS = load_golden("fm_raw_basis")

@testset "Raw bases (fm_raw_basis)" begin
    inp, o = RAW_BASIS.inputs, RAW_BASIS.output
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)))
    globe2 = SphereMesh(gmatrix(inp.globe_loc) .* 2, Int.(gmatrix(inp.globe_tv)))
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    mesh1 = IntervalMesh(gvec(inp.knots1); degree = 2)
    golden(r) = hasproperty(r, :i) ? gsparse(r; symmetric = false) : gmatrix(r)
    cases = [("harm_inv", globe, (type = :harmonics, n = 3)),
             ("harm", globe, (type = :harmonics, n = 3, rotation_invariant = false)),
             ("harm0", globe, (type = :harmonics, n = 0, rotation_invariant = false)),
             ("spline_area", globe, (n = 5, degree = 2)),
             ("spline_lat", globe, (n = 4, degree = 3, knots = :uniform_latitude)),
             ("spline_planar", mesh, (n = (3, 4), degree = 2)),
             ("spline_planar1", mesh, (n = 3, degree = 1, boundary = :neumann)),
             ("spline_1d", mesh1, (n = 4, degree = 2)),
             ("spline_1d_free", mesh1, (n = 3, degree = 2, boundary = :free, free_clamped = false))]
    for (name, m, kwargs) in cases
        reference = golden(o.raw[Symbol(name)])
        @testset "$name" begin
            @test platform_equal(raw_basis(m; kwargs..., numerics = INLACompat()), reference)
            @test raw_basis(m; kwargs...) ≈ reference rtol = 1e-13      # Julia's trigonometry
        end
    end
    # B-splines on a sphere of radius 2 are taken at z on the unit sphere
    # (fmesher's fork's fix 028).
    @test platform_equal(raw_basis(globe2; n = 3, degree = 2, numerics = INLACompat()), gmatrix(o.raw.spline_radius2))
    @test raw_basis(globe2; n = 3, degree = 2) ≈ raw_basis(globe; n = 3, degree = 2)
    # B-splines sum to one; the harmonics are orthonormal (scaled by 4π) over
    # the sphere, approximately with lumped masses.
    @test all(≈(1), sum(raw_basis(globe; n = 5); dims = 2))
    H = raw_basis(globe; type = :harmonics, n = 1, rotation_invariant = false)
    c0 = diag(fem_matrices(globe).c0)
    @test H' * (c0 .* H) ./ (4π) ≈ I(4) atol = 0.1
    @test_throws ArgumentError raw_basis(mesh; type = :harmonics)
end

@testset "Matérn precisions, samples and covariances" begin
    inp, o = RAW_BASIS.inputs, RAW_BASIS.output
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)))
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    mesh1 = IntervalMesh(gvec(inp.knots1); degree = 2)
    cases = [("planar2", mesh, 2, 0.4, 1.5), ("planar3", mesh, 3, 0.4, 1.5), ("sphere2", globe, 2, 0.7, 2),
             ("line2", mesh1, 2, 2, 0.5), ("line1", mesh1, 1, 2, 0.5)]
    for (name, m, alpha, range, sigma) in cases
        reference = gsparse(o.matern[Symbol(name)]; symmetric = false)
        @test platform_equal(matern_precision(m, alpha; range, sigma, numerics = INLACompat()), reference)
        @test matern_precision(m, alpha; range, sigma) ≈ reference rtol = 1e-14
    end
    @test_throws ArgumentError matern_precision(mesh, 1; range = 0.4)     # ν = 0
    # Covariances of A₁x and A₂x, and Q⁻¹ on Q's pattern.
    Q = matern_precision(mesh, 2; range = 0.4, sigma = 1.5)
    pts = gmatrix(inp.pts)
    @test qcovariance(Q, basis(mesh, pts), basis(mesh, pts[1:3, :])) ≈ gmatrix(o.cov.A1A2) rtol = 1e-12
    partial = qcovariance(Q; partial = true)
    @test partial ≈ gsparse(o.cov.partial; symmetric = false) rtol = 1e-12
    Σ = qcovariance(Q)
    @test Σ ≈ inv(Matrix(Q)) rtol = 1e-10
    # Samples: their variances are the diagonal of Q⁻¹; at points, the
    # projected weights.
    X = matern_sample(Xoshiro(1), mesh, 20000; range = 0.4, sigma = 1.5)
    @test maximum(abs.(vec(var(X; dims = 2)) ./ diag(Σ) .- 1)) < 0.06
    @test matern_sample(Xoshiro(2), mesh, 3; range = 0.4, sigma = 1.5, points = pts) ≈
          basis(mesh, pts) * matern_sample(Xoshiro(2), mesh, 3; range = 0.4, sigma = 1.5)
end
