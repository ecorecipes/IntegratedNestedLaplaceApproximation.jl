# Meshes on the sphere (test/reference/R/spde_sphere.R): fmesher's globe
# points, finite element and projector matrices, and an SPDE model on the
# sphere end to end. Uses golden_column from test_inla.jl.
#
# fmesher's matrices come from the C library's atan2, pow (R's x^0.5) and
# sincos: under INLACompat, which calls them, the points and matrices are
# fmesher's bit for bit; Julia's atan, sqrt and sincos match them to the last
# bit or one unit in the last place, so the points agree to 3 ulps and the
# matrices to 5e-16 relative.

using IntegratedNestedLaplaceApproximation: diameter, nbasis

const SPHERE_GOLDEN = load_golden("spde_sphere_mesh")
sphere_mesh(g) = SphereMesh(gmatrix(g.loc), Int.(gmatrix(g.tv)))
sparse_golden(s) = gsparse(s; symmetric = false)

@testset "globe points (fmesher_globe_points)" begin
    for k in 1:5
        @test maximum(abs, globe_points(k) .- gmatrix(SPHERE_GOLDEN.output.globe_points[k])) <= 2eps()
        @test platform_equal(globe_points(k; numerics = INLACompat()), gmatrix(SPHERE_GOLDEN.output.globe_points[k]))
    end
end

@testset "spherical finite element and projector matrices match fmesher ($name)" for name in (:globe, :refined)
    o = SPHERE_GOLDEN.output[name]
    mesh = sphere_mesh(o)
    @test mesh.triangles == Int.(gmatrix(o.tv))
    @test diameter(mesh) ≈ gscalar(o.diameter) rtol = 1e-15
    fem = fem_matrices(mesh)
    @test fem.c0.diag ≈ diag(sparse_golden(o.fem.c0)) rtol = 1e-15
    @test fem.c1 ≈ sparse_golden(o.fem.c1) rtol = 1e-15
    @test fem.g1 ≈ sparse_golden(o.fem.g1) rtol = 1e-15
    @test fem.g2 ≈ sparse_golden(o.fem.g2) rtol = 1e-15
    compat = fem_matrices(mesh; numerics = INLACompat())
    @test platform_equal(compat.c0.diag, diag(sparse_golden(o.fem.c0))) &&
          platform_equal(compat.c1, sparse_golden(o.fem.c1)) && platform_equal(compat.g1, sparse_golden(o.fem.g1)) &&
          platform_equal(compat.g2, sparse_golden(o.fem.g2))
    @test sum(fem.c0.diag) ≈ 4π                       # the geodesic areas cover the sphere
    # Data and prediction points, and three vertices of the globe mesh (the
    # refined mesh has the data points as vertices). Rows of points at a vertex
    # depend on the triangle chosen among those sharing it (fmesher walks to
    # one), and differ by rounding residuals.
    points = gmatrix(SPHERE_GOLDEN.inputs.points)
    A, Ar = basis(mesh, points), sparse_golden(o.A)
    at_vertex = [any(v -> maximum(abs, v .- p) < 1e-12, eachrow(mesh.vertices)) for p in eachrow(points)]
    @test count(.!at_vertex) >= 5
    @test maximum(abs, A[.!at_vertex, :] - Ar[.!at_vertex, :]) <= 1e-14
    @test maximum(abs, A - Ar) <= 1e-13
    @test platform_equal(basis(mesh, points; numerics = INLACompat()), Ar)           # fmesher's triangles
    for (kind, spde) in (("pcmatern", spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))),
                         ("matern", spde2_matern(mesh)))
        s = o[Symbol(kind)]
        @test spde.B[1] == gmatrix(s.B0) && spde.B[2] == gmatrix(s.B1)
        kind == "matern" && @test [h.initial for h in spde.hyper] == gvec(s.theta_mu)
    end
end

# fmesher's point location on the sphere (test/reference/R/fmesher_locator_sphere.R):
# queries at the vertices, on edges and at random points of two meshes. Given
# the unit-scaled mesh and points as R computes them, the locator picks
# fmesher's triangles, and the barycentric coordinates are fmesher's (with its
# fork's fix 012, gnomonic), bit for bit. End to end, with R's x^0.5 (the C
# library's pow) and fmesher's two normalisations of the points, so is the
# projector; ExactNumerics' agrees to rounding, also on edges, where its
# triangle can be the other one.
@testset "fmesher's point location on the sphere ($name)" for name in (:globe, :refined)
    g = load_golden("fmesher_locator_sphere")
    i, o = g.inputs[name], g.output[name]
    mesh = sphere_mesh(i)
    d = IntegratedNestedLaplaceApproximation
    unit = SphereMesh(gmatrix(o.unit_loc), mesh.triangles)
    loc = d.FmesherLocator(unit)
    P = gmatrix(o.unit_points)
    triangles = [d.fm_locate(loc, P[k, :]) for k in axes(P, 1)]
    @test triangles == Int.(gvec(o.raw_index))
    W = gmatrix(o.raw_where)
    @test maximum(k -> maximum(abs.(collect(d.sphere_barycentric(unit, triangles[k], Tuple(P[k, :]))) .- W[k, :])),
                  axes(P, 1)) <= 4eps()
    @test all(k -> collect(d.sphere_barycentric(unit, triangles[k], Tuple(P[k, :]), INLACompat())) == W[k, :], axes(P, 1))
    q = gmatrix(i.points)
    A = sparse_golden(o.A)
    @test platform_equal(basis(mesh, q; numerics = INLACompat()), A)
    @test maximum(abs.(basis(mesh, q) .- A)) < 1e-12
end

@testset "globe_mesh triangulates the globe points as fmesher does" begin
    o = SPHERE_GOLDEN.output.globe
    mesh, reference = globe_mesh(4), sphere_mesh(o)
    canonical(T) = Set(Tuple(circshift(T[t, :], 1 - argmin(T[t, :]))) for t in axes(T, 1))
    @test maximum(abs, mesh.vertices .- reference.vertices) <= 2eps()
    @test platform_equal(globe_mesh(4; numerics = INLACompat()).vertices, reference.vertices)
    @test canonical(mesh.triangles) == canonical(reference.triangles)
    # The same triangles in another order: the matrices agree to rounding.
    @test fem_matrices(mesh).c0.diag ≈ fem_matrices(reference).c0.diag rtol = 1e-14
    @test_throws ArgumentError SphereMesh([1.0 0 0; 0 2 0; 0 0 1], [1 2 3])
    @test_throws ArgumentError TriangleMesh([0.0 0 1; 1 0 1; 0 1 1], [1 2 3])
end

@testset "inla end to end with an SPDE field on the sphere, INLACompat" begin
    g = load_golden("spde_sphere_gaussian")
    o = g.output
    mesh = sphere_mesh(SPHERE_GOLDEN.output.globe)
    points = gmatrix(g.inputs.points)
    @test maximum(abs, basis(mesh, points) - sparse_golden(g.inputs.A)) <= 1e-14
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    df = DataFrame(y = golden_column(g.inputs.y), x = points[:, 1], y3 = points[:, 2], z = points[:, 3])
    r = inla(@inlaformula(y ~ 1 + f((x, y3, z), spde; name = "field")), df; numerics = INLACompat(), cmin = 0)
    # Compiled as R fits it (see compile): R-INLA's fit bit for bit.
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    test_bit_for_bit(r, o)
end

# As R fits it, the response through control.predictor's A (fmesher's
# projector, field = 1:n): R-INLA's fit bit for bit (deterministic golden).
@testset "an SPDE field on the sphere as R-INLA fits it" begin
    g = load_golden("spde_sphere_gaussian")
    mesh = sphere_mesh(SPHERE_GOLDEN.output.globe)
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    data = (y = golden_column(g.inputs.y), field = collect(1:nbasis(mesh)))
    r = inla(@inlaformula(y ~ 1 + f(field, spde)), data; control_predictor = (A = sparse_golden(g.inputs.A),),
             numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, g.output)
end

# The gnomonic barycentric coordinates (fmesher's fork's fix 012) agree
# between the two triangles of an edge, where official fmesher's geodesic ones
# differ. ExactNumerics gives a point exactly on an edge an exact zero for the
# third vertex, and a point exactly at a vertex that vertex alone; INLACompat
# keeps the row of fmesher's triangle.
@testset "points on edges and at vertices of a sphere mesh" begin
    # An octahedron with one vertex moved, so that the triangles on either
    # side of the edge from (0, 0, 1) to (1, 0, 0), in the plane y = 0, differ.
    w = [0.3, -1, 0.2] ./ hypot(0.3, 1, 0.2)
    V = [0 0 1; 0 0 -1; 1 0 0; -1 0 0; 0 1 0; w']
    T = [3 5 1; 5 4 1; 4 6 1; 6 3 1; 5 3 2; 4 5 2; 6 4 2; 3 6 2]
    mesh = SphereMesh(V, T)
    edge = (1, 3)
    sides = [t for t in axes(mesh.triangles, 1) if all(in(mesh.triangles[t, :]), edge)]
    points = reduce(vcat, [sin(a * π / 2) 0.0 cos(a * π / 2)] for a in (0.2, 0.5, 0.7))
    side_rows = map(sides) do t
        rows = map(eachrow(points)) do p
            b = collect(IntegratedNestedLaplaceApproximation.sphere_barycentric(mesh, t, Tuple(p)))
            b[findfirst(k -> mesh.triangles[t, k] ∉ edge, 1:3)] = 0
            row = zeros(nbasis(mesh))
            row[mesh.triangles[t, :]] = b ./ sum(b)
            row
        end
        reduce(hcat, rows)'
    end
    @test maximum(abs, side_rows[1] .- side_rows[2]) < 1e-14
    exact = Matrix(basis(mesh, points))
    @test maximum(abs, exact .- side_rows[1]) < 1e-14
    @test all(count(!iszero, exact; dims = 2) .== 2)
    compat = Matrix(basis(mesh, points; numerics = INLACompat()))
    @test maximum(abs, compat .- side_rows[1]) < 1e-12
    @test basis(mesh, V) == sparse(1:6, 1:6, ones(6))
    @test basis(mesh, 2 .* V) == sparse(1:6, 1:6, ones(6))         # radially, by exact tests on the points given
end
