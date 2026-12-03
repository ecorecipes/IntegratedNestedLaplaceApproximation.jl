# Degree-2 1-D meshes (test/reference/R/spde_degree2.R): fmesher's quadratic
# B-spline basis and finite element matrices, and an SPDE model on them.
# Uses golden_column from test_inla.jl.

using IntegratedNestedLaplaceApproximation: basis_derivatives, nbasis, precision

const DEGREE2_GOLDEN = load_golden("spde_mesh1d_degree2")

function degree2_mesh(m, loc)
    boundary = Tuple(Symbol.(m.boundary))
    boundary[1] == :cyclic && return IntervalMesh(loc; interval = Tuple(gvec(m.interval)), boundary, degree = 2)
    return IntervalMesh(loc; boundary, degree = 2, free_clamped = Bool(only(m.free_clamped)))
end

@testset "degree-2 basis and finite element matrices match fmesher ($(join(m.boundary, "/"))$(only(m.free_clamped) ? ", clamped" : ""))" for m in
        DEGREE2_GOLDEN.output.mesh1d
    g = DEGREE2_GOLDEN.inputs
    mesh = degree2_mesh(m, gvec(g.loc1))
    @test mesh.knots == gvec(m.loc)
    @test nbasis(mesh) == gint(m.m)
    points = gvec(g.points1)
    A = gsparse(m.A; symmetric = false)
    @test basis(mesh, points) == A                                  # bit for bit
    cyclic = m.boundary[1] == "cyclic"
    # fmesher's derivatives with its fork's fixes 001 and 002 (at clamped free
    # ends and on cyclic meshes), bit for bit in both numerics.
    for numerics in (INLACompat(), ExactNumerics())
        b = basis_derivatives(mesh, points; numerics)
        fem = fem_matrices(mesh; numerics)
        @test b.dA == gsparse(m.dA; symmetric = false)
        @test b.d2A == gsparse(m.d2A; symmetric = false)
        @test fem.c1 == gsparse(m.fem.c1; symmetric = false)
        @test fem.c0 == Diagonal(diag(gsparse(m.fem.c0; symmetric = false)))
        @test fem.g1 == gsparse(m.fem.g1; symmetric = false)
        @test fem.g2 == gsparse(m.fem.g2; symmetric = false)
    end
    # The exact matrices are Gram matrices of B-splines that, without a
    # Dirichlet end, sum to one (also where they continue beyond the ends):
    # then constants are in the null space of G₁ and the masses add up to the
    # length of the interval.
    fem = fem_matrices(mesh)
    if !any(==("dirichlet"), m.boundary)
        @test vec(sum(A; dims = 2)) ≈ ones(length(points))
        @test maximum(abs, fem.g1 * ones(nbasis(mesh))) < 1e-12
        @test sum(fem.c1) ≈ (cyclic ? 3.5 : 3.0) rtol = 1e-14
    end
end

@testset "fmesher's cyclic degree-2 meshes (test/reference/R/fmesher_bugs.R)" begin
    o = load_golden("fmesher_bugs").output.cyclic_degree2
    mesh = IntervalMesh(gvec(o.knots); interval = Tuple(gvec(o.interval)), boundary = :cyclic, degree = 2)
    @test mesh.knots == gvec(o.knots) && nbasis(mesh) == gint(o.m)
    # The knots start after the interval does. With fmesher's fork's fixes
    # 003 and 004, the last knot interval wraps round to the first knot one
    # period later, and the rows of the basis at points after a missing one
    # stay theirs: bit for bit under INLACompat.
    fem = fem_matrices(mesh; numerics = INLACompat())
    @test fem.c0 == Diagonal(diag(gsparse(o.fem.c0; symmetric = false)))
    for k in (:c1, :g1, :g2)
        @test getfield(fem, k) == gsparse(o.fem[k]; symmetric = false)
    end
    points = gvec(o.points)
    b = basis_derivatives(mesh, points; numerics = INLACompat())
    @test b.A == gsparse(o.A; symmetric = false) && b.dA == gsparse(o.dA; symmetric = false)
    @test b.d2A == gsparse(o.d2A; symmetric = false)
    @test basis(mesh, points; numerics = INLACompat()) == b.A
    # The masses cover the whole period, missing points give empty rows, and
    # the basis sums to one elsewhere; ExactNumerics gives the same to rounding.
    exact = fem_matrices(mesh)
    @test sum(exact.c0.diag) ≈ 3.5 rtol = 1e-14
    @test sum(fem.c0.diag) ≈ 3.5 rtol = 1e-14
    @test exact.g1 ≈ fem.g1 rtol = 1e-14
    @test maximum(abs, exact.g1 * ones(nbasis(mesh))) < 1e-12
    A = basis(mesh, points)
    @test vec(sum(A; dims = 2)) ≈ [isnan(x) ? 0.0 : 1.0 for x in points]
    @test A == b.A
end

@testset "SPDE models on degree-2 meshes follow the fit's numerics" begin
    # fmesher's last knot interval ends at -0.3 + 1.2, a rounding short of 0.9.
    mesh = IntervalMesh([-0.3, 0.0, 0.4, 0.6]; interval = (-0.3, 0.9), boundary = :cyclic, degree = 2)
    exact = spde2_pcmatern(mesh; prior_range = (1.0, 0.5), prior_sigma = (1.0, 0.5))
    compat = spde2_pcmatern(mesh; prior_range = (1.0, 0.5), prior_sigma = (1.0, 0.5), numerics = INLACompat())
    θ = [0.1, -0.2]
    @test precision(exact, θ) != precision(compat, θ)
    bound = IntegratedNestedLaplaceApproximation.bind_values(exact, 1:nbasis(mesh); numerics = INLACompat())
    @test precision(bound, θ) == precision(compat, θ)
    @test IntegratedNestedLaplaceApproximation.bind_values(exact, 1:nbasis(mesh)) === exact
    @test integrate_to_zero(compat).C == reshape(fem_matrices(mesh; numerics = INLACompat()).c0.diag, 1, :)
    # Meshes whose matrices do not depend on the numerics are kept as they are.
    plain = spde2_pcmatern(IntervalMesh(0:0.5:3; degree = 2); prior_range = (1.0, 0.5), prior_sigma = (1.0, 0.5))
    @test IntegratedNestedLaplaceApproximation.bind_values(plain, 1:nbasis(plain.mesh); numerics = INLACompat()) === plain
end

@testset "SPDE models on degree-2 meshes" begin
    o = DEGREE2_GOLDEN.output
    mesh = IntervalMesh(gvec(DEGREE2_GOLDEN.inputs.knots); degree = 2)
    @test nbasis(mesh) == gint(o.fine_m)
    pc = spde2_pcmatern(mesh; prior_range = (2.0, 0.5), prior_sigma = (1.0, 0.5))
    fem = fem_matrices(mesh)
    @test pc.B[1] == gmatrix(o.pcmatern.B0) && pc.B[2] == gmatrix(o.pcmatern.B1)
    # R-INLA's M₀ on these meshes is fmesher's cc, the full mass matrix.
    @test fem.c1 == gsparse(o.pcmatern.M0; symmetric = false)
    @test fem.g1 == gsparse(o.pcmatern.M1; symmetric = false)
    @test fem.g2 == gsparse(o.pcmatern.M2; symmetric = false)
    mat = spde2_matern(mesh)
    @test Matrix(integrate_to_zero(mat).C) == gmatrix(o.matern.constr_A)
    # R-INLA's default prior mean uses 4π for (4π)^(d/2) (see spde2_matern).
    @test [h.initial for h in mat.hyper][2] == gvec(o.matern.theta_mu)[2]

    g = load_golden("spde_degree2_gaussian")
    x = gvec(g.inputs.x)
    @test basis(mesh, x) == gsparse(g.inputs.A; symmetric = false)
    df = DataFrame(y = golden_column(g.inputs.y), x = x)
    # Through coordinates, compiled as R fits it (see compile), and as R
    # writes it, the response through control.predictor's A (field = 1:n):
    # R-INLA's fit bit for bit (deterministic golden).
    r = inla(@inlaformula(y ~ 1 + f(x, pc; name = "field")), df; numerics = INLACompat(), cmin = 0)
    out = g.output
    test_bit_for_bit(r, out)
    data = (y = golden_column(g.inputs.y), field = collect(1:nbasis(mesh)))
    r = inla(@inlaformula(y ~ 1 + f(field, pc)), data; control_predictor = (A = gsparse(g.inputs.A; symmetric = false),),
             numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, out)
end
