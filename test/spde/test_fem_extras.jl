# fmesher's finite element and basis extras (test/reference/R/fm_fem_extras.R):
# fm_fem of order 3 with the C++ extras and anisotropy on planar and sphere
# meshes, 1-D orders 4, 1-D degree-0 meshes, and the derivatives of bases.
# Bit for bit under INLACompat.

using IntegratedNestedLaplaceApproximation: basis_derivatives

const FEM_EXTRAS = load_golden("fm_fem_extras")

# Our matrices and vectors equal the golden's (by `==` on the reference
# platform, golden.jl; a ≈ comparison with `rtol`).
function same_fem(ours, golden; rtol = 0.0)
    all(pairs(golden)) do (name, value)
        name === :ok && return true
        x = getproperty(ours, name)
        r = hasproperty(value, :i) ? gsparse(value; symmetric = false) : gvec(value)
        x = x isa Diagonal ? (r isa AbstractVector ? diag(x) : sparse(x)) : x
        x isa AbstractMatrix && r isa AbstractVector && (x = diag(x))
        rtol == 0 ? platform_equal(x, r) : isapprox(x, r; rtol)
    end
end

@testset "fm_fem of any order, its extras and anisotropy" begin
    inp, o = FEM_EXTRAS.inputs, FEM_EXTRAS.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)))
    γ, v = gvec(inp.gamma), gmatrix(inp.vec)
    sγ, north = gvec(inp.s_gamma), gmatrix(inp.north)
    for numerics in (INLACompat(), ExactNumerics())
        @test same_fem(fem_matrices(mesh, 3; aniso = (γ, v), numerics), o.fem2)
        @test same_fem(fem_matrices(mesh, 2; aniso = (γ, v[:, 1:2]), numerics), o.aniso2)
    end
    @test same_fem(fem_matrices(globe, 3; aniso = (sγ, north), numerics = INLACompat()), o.fem_s2)
    # Julia's atan for the C library's atan2.
    @test same_fem(fem_matrices(globe, 3; aniso = (sγ, north)), o.fem_s2; rtol = 1e-14)
    # The order-2 matrices are those of FEMMatrices; an isotropic operator's
    # anisotropic stiffness is the stiffness.
    fem, all2 = fem_matrices(mesh), fem_matrices(mesh, 2; aniso = (ones(size(mesh.vertices, 1)), zeros(size(mesh.vertices, 1), 2)))
    @test fem.c0 == all2.c0 && fem.c1 == all2.c1 && fem.g1 == all2.g1 && fem.g2 == all2.g2
    @test all2.g1aniso == fem.g1 && all2.g2aniso == fem.g2
    @test sum(all2.ta) ≈ sum(all2.va) && all2.k1 == fem.g1 - all2.b1
    s2 = fem_matrices(globe, 1; aniso = (ones(size(globe.vertices, 1)), zeros(size(globe.vertices, 1), 3)))
    @test s2.g1aniso ≈ s2.g1 rtol = 1e-12
    @test nnz(s2.b1) == 0                       # a sphere has no boundary
    @test_throws ArgumentError fem_matrices(mesh, 0)

    knots = gvec(inp.knots)
    for numerics in (INLACompat(), ExactNumerics())
        @test same_fem(fem_matrices(IntervalMesh(knots), 4; numerics), o.order4.degree1)
        @test same_fem(fem_matrices(IntervalMesh(knots; degree = 2), 4; numerics), o.order4.degree2)
        @test same_fem(fem_matrices(IntervalMesh(knots; boundary = (:free, :dirichlet)), 4; numerics), o.order4.free)
    end
end

@testset "1-D meshes of degree 0" begin
    inp, o = FEM_EXTRAS.inputs, FEM_EXTRAS.output
    knots, x, inner = gvec(inp.knots), gvec(inp.x), gvec(inp.x_inner)
    meshes = (neumann = IntervalMesh(knots; degree = 0),
              dirichlet_free = IntervalMesh(knots; degree = 0, boundary = (:dirichlet, :free)),
              cyclic = IntervalMesh(knots; degree = 0, interval = (0, 5), boundary = :cyclic))
    for (name, mesh) in pairs(meshes)
        c = o.mesh1d[name]
        @testset "$name" begin
            @test same_fem(fem_matrices(mesh, 3), c.fem)
            @test basis(mesh, x) == gsparse(c.basis.A; symmetric = false)
            @test same_fem(basis_derivatives(mesh, inner; numerics = INLACompat()), c.deriv_inner)
            # Points nearest an end knot get zero rows (fmesher's fork's fix 027).
            @test same_fem(basis_derivatives(mesh, x; numerics = INLACompat()), c.deriv)
            @test basis_derivatives(mesh, x).dA == gsparse(c.deriv.dA; symmetric = false)
        end
    end
    @test nbasis(meshes.dirichlet_free) == 4
    # Degree 1: the hat functions' slopes; the projector is basis's.
    mesh = IntervalMesh(knots; boundary = (:neumann, :free))
    d = basis_derivatives(mesh, [-1.0, 0.5, 2.0, 5.0]; weights = 2.0)
    @test d.A == 2 .* basis(mesh, [-1.0, 0.5, 2.0, 5.0])
    @test Matrix(d.dA) ≈ [0 0 0 0 0; -2 2 0 0 0; 0 -4/3 4/3 0 0; 0 0 0 -4/3 4/3]
end

@testset "Derivatives of 2-D bases" begin
    inp, o = FEM_EXTRAS.inputs, FEM_EXTRAS.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)))
    for numerics in (INLACompat(), ExactNumerics())
        @test same_fem(basis_derivatives(mesh, gmatrix(inp.pts); weights = gvec(inp.w), numerics), o.deriv2)
    end
    @test same_fem(basis_derivatives(globe, gmatrix(inp.s_pts); numerics = INLACompat()), o.deriv_s2)
    # The gradients of a linear function are its slope.
    pts = [0.3 0.4; 0.5 0.5; 0.7 0.2]
    d = basis_derivatives(mesh, pts)
    f = 2 .* mesh.vertices[:, 1] .- 3 .* mesh.vertices[:, 2]
    @test d.dx * f ≈ fill(2.0, 3) && d.dy * f ≈ fill(-3.0, 3) && nnz(d.dz) == 0
end
