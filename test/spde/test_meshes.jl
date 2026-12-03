using IntegratedNestedLaplaceApproximation: nbasis, nvertices, diameter, signed_area, PointLocator, locate,
    FmesherLocator, fm_locate

# fmesher's 2-D mesh and its finite element and projector matrices
# (test/reference/R/spde_mesh.R).
const MESH_GOLDEN = load_golden("spde_mesh")
golden_mesh(g) = TriangleMesh(gmatrix(g.loc), Int.(gmatrix(g.tv)))
dense(s) = Matrix(gsparse(s; symmetric = false))

@testset "2-D finite element matrices match fmesher bit for bit" begin
    o = MESH_GOLDEN.output
    mesh = golden_mesh(o)
    @test nbasis(mesh) == 89
    @test diameter(mesh) == gscalar(o.diameter)
    fem = fem_matrices(mesh)
    @test Matrix(fem.c0) == dense(o.fem.c0)
    @test Matrix(fem.c1) == dense(o.fem.c1)
    @test Matrix(fem.g1) == dense(o.fem.g1)
    @test Matrix(fem.g2) == dense(o.fem.g2)           # including its slight asymmetry
    @test [signed_area(mesh.vertices, mesh.triangles[t, :]...) for t in axes(mesh.triangles, 1)] == gvec(o.ta)
    # Properties of the P1 basis: the lumped masses sum to the area, constants
    # are in the null space of G, and the lumped mass is the row sum of C.
    @test sum(fem.c0.diag) ≈ sum(gvec(o.ta))
    @test maximum(abs, fem.g1 * ones(89)) < 1e-12
    @test vec(sum(fem.c1; dims = 2)) ≈ fem.c0.diag
end

@testset "2-D projector matrix (fm_basis)" begin
    o = MESH_GOLDEN.output
    mesh = golden_mesh(o)
    points = gmatrix(MESH_GOLDEN.inputs.points)
    A = basis(mesh, points)
    Ar = dense(o.A)
    inside = .!isnan.(gvec(o.bary_index))
    @test (vec(sum(A; dims = 2)) .> 0) == inside
    @test all(sum(A[inside, :]; dims = 2) .≈ 1)
    # Points strictly inside a triangle agree bit for bit. The last three are
    # mesh vertices, where the weights of the other vertices are rounding
    # residuals of order 1e-18 whose pattern depends on the triangle chosen.
    @test Matrix(A[1:(end - 3), :]) == Ar[1:(end - 3), :]
    @test maximum(abs.(Matrix(A) .- Ar)) < 1e-17
    loc = PointLocator(mesh)
    index = gvec(o.bary_index)
    for i in findall(inside)[1:(end - 3)]
        @test first(locate(loc, (points[i, 1], points[i, 2]))) == index[i]
    end
    # fmesher's own triangles and residuals under INLACompat.
    @test basis(mesh, points; numerics = INLACompat()) == Ar
    # At the vertices the basis is the identity; missing coordinates give zero rows.
    @test basis(mesh, mesh.vertices) == sparse(1.0I, 89, 89)
    @test nnz(basis(mesh, [NaN 0.5; 0.5 NaN])) == 0
    @test nnz(basis(mesh, [NaN 0.5; 0.5 NaN]; numerics = INLACompat())) == 0
end

# fmesher's point location (test/reference/R/fmesher_locator.R): at vertices
# and on edges its barycentric coordinates carry rounding residuals, whose
# pattern depends on the triangle its search picks.
@testset "fmesher's point location ($name)" for name in ("fmesher_locator_points", "fmesher_locator_lattice")
    g = load_golden(name)
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    q = gmatrix(g.inputs.points)
    loc = FmesherLocator(mesh)
    @test [fm_locate(loc, (q[i, 1], q[i, 2])) for i in axes(q, 1)] == [isnan(k) ? 0 : Int(k) for k in gvec(g.output.index)]
    A = gsparse(g.output.A; symmetric = false)
    @test basis(mesh, q; numerics = INLACompat()) == A                  # bit for bit, pattern included
    E = basis(mesh, q)
    @test maximum(abs.(E .- A)) < 1e-14 && nnz(E) < nnz(A)
    n = nvertices(mesh)
    @test basis(mesh, mesh.vertices) == sparse(1.0I, n, n)
    @test nnz(basis(mesh, mesh.vertices; numerics = INLACompat())) > n
end

@testset "1-D meshes, finite element and projector matrices ($(join(m.boundary, "/")))" for m in MESH_GOLDEN.output.mesh1d
    g = MESH_GOLDEN.inputs
    mesh = IntervalMesh(gvec(g.loc1); interval = Tuple(gvec(m.interval)), boundary = Tuple(Symbol.(m.boundary)))
    @test mesh.knots == gvec(m.loc)
    @test nbasis(mesh) == gint(m.m)
    fem = fem_matrices(mesh)
    @test Matrix(fem.c0) == dense(m.fem.c0)
    @test Matrix(fem.c1) == dense(m.fem.c1)
    @test Matrix(fem.g1) == dense(m.fem.g1)
    @test Matrix(fem.g2) == dense(m.fem.g2)
    @test Matrix(basis(mesh, gvec(g.points1))) == dense(m.A)
end

@testset "mesh construction" begin
    V = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    mesh = TriangleMesh(V, [1 3 2; 1 3 4])            # clockwise triangles are reoriented
    @test all(signed_area(mesh.vertices, mesh.triangles[t, :]...) > 0 for t in 1:2)
    @test TriangleMesh(hcat(V, zeros(4)), [1 2 3; 1 3 4]).vertices == V
    @test_throws ArgumentError TriangleMesh(hcat(V, ones(4)), [1 2 3; 1 3 4])
    @test_throws ArgumentError TriangleMesh(V, [1 2 3; 1 2 3])       # vertex 4 unused
    @test_throws ArgumentError IntervalMesh([0.0, 1.0]; boundary = (:cyclic, :neumann))
    @test IntervalMesh([0.5, 0.2]; interval = (0, 1)).knots == [0.0, 0.2, 0.5, 1.0]
end
