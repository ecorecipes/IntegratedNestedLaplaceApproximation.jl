# fmesher's 3-D meshes (test/reference/R/fm_mesh_3d.R): fm_mesh_3d's
# orientation and neighbours, fm_fem, fm_sizes, point location (fm_bary,
# fm_bary_simplex, fm_bary_loc), the projector (fm_basis), fm_evaluate, the
# utilities and R-INLA's SPDE
# models with d = 3 on two meshes of Kuhn cubes, and a Gaussian field in a
# cube as R-INLA fits it. The meshes, the finite element matrices and the
# projectors are fmesher's arithmetic under either numerics (its R code and
# C++, with the reference build's fused products), so they are compared bit
# for bit in both runs; the SPDE models' constants take R's lgamma (the
# companion's Rmath) under INLACompat.

using IntegratedNestedLaplaceApproximation: tetrahedron_graph, barycentric_coordinates, barycentric_points, simplices,
    diameter, hyperparameters

const MESH3D_GOLDEN = load_golden("fm_mesh_3d")
mesh3d_golden(o) = TetrahedronMesh(gmatrix(o.given.loc), Int.(gmatrix(o.given.tv)))
# R's NA (a missing index) as 0.
mesh3d_index(v) = [isnan(x) ? 0 : Int(x) for x in gvec(v)]
mesh3d_column(v) = [isnan(x) ? missing : x for x in gvec(v)]

@testset "fmesher's 3-D meshes ($name)" for name in (:cube, :apart)
    o = MESH3D_GOLDEN.output[name]
    mesh = mesh3d_golden(o)
    @test mesh.vertices == gmatrix(o.loc)
    @test mesh.tetrahedra == Int.(gmatrix(o.tv))       # oriented to positive volume, as fmesher's C++
    @test (nbasis(mesh), IntegratedNestedLaplaceApproximation.manifold_dim(mesh)) == (gint(o.dof), gint(o.manifold_dim))
    graph = tetrahedron_graph(mesh)
    @test graph.tt == reshape(mesh3d_index(o.tt.data), size(graph.tt))
    @test graph.tti == reshape(mesh3d_index(o.tti.data), size(graph.tti))
    @test graph.vv == gsparse(o.vv; symmetric = false)

    # fm_fem (R's arithmetic, Matrix's sums and products), under either numerics.
    for numerics in (ExactNumerics(), INLACompat())
        fem = fem_matrices(mesh, 2; numerics)
        g = o.fem
        @test sparse(fem.c0) == gsparse(g.c0; symmetric = false) && sparse(fem.cc) == gsparse(g.cc; symmetric = false)
        @test fem.g1 == gsparse(g.g1; symmetric = false) && fem.g2 == gsparse(g.g2; symmetric = false)
        @test fem.va == gvec(g.va) && fem.ta == gvec(g.ta)
    end
    fem = fem_matrices(mesh)
    @test fem.c0 == Diagonal(gvec(o.fem.va)) && fem.g1 == gsparse(o.fem.g1; symmetric = false)
    # The consistent mass matrix (fmesher has none in 3-D): ∫ψᵢψⱼ, whose rows sum to the lumped masses.
    @test fem.c1 == fem.c1'
    @test vec(sum(fem.c1; dims = 2)) ≈ fem.c0.diag rtol = 1e-14
    @test sum(fem.c0.diag) ≈ sum(gvec(o.components.info.data[:volume])) rtol = 1e-14

    # fm_sizes: R's ^0.5 is the C library's pow under INLACompat.
    sizes = mesh_sizes(mesh; numerics = INLACompat())
    @test sizes.cell == gvec(o.sizes.cell) && sizes.vertex == gvec(o.sizes.vertex)
    @test platform_equal(sizes.cell_face, gmatrix(o.sizes.cell_face)) &&
          platform_equal(sizes.cell_edge, gmatrix(o.sizes.cell_edge))
    exact = mesh_sizes(mesh)
    @test exact.cell_face ≈ sizes.cell_face rtol = 1e-15
    @test exact.cell_edge ≈ sizes.cell_edge rtol = 1e-15

    # Point location, the projector and the evaluator: fmesher's tetrahedra and
    # barycentric coordinates (its rounding residuals at vertices, edges and
    # faces included) under INLACompat.
    points = gmatrix(o.points)
    bary = barycentric_coordinates(mesh, points; numerics = INLACompat())
    found = bary.index .> 0
    @test bary.index == mesh3d_index(o.bary_index)
    @test bary.where[found, :] == gmatrix(o.bary_where)[found, :] && all(isnan, bary.where[.!found, :])
    # Their tetrahedra and points (fm_bary_simplex, fm_bary_loc: R's arithmetic).
    @test simplices(mesh) == mesh.tetrahedra
    S = simplices(mesh, bary)
    @test S[found, :] == Int.(gmatrix(o.bary_simplex)[found, :]) && all(iszero, S[.!found, :])
    @test isequal(barycentric_points(mesh, bary), gmatrix(o.bary_loc))
    exact = barycentric_coordinates(mesh, points)
    back = exact.index .> 0
    @test maximum(abs, barycentric_points(mesh, exact)[back, :] .- points[back, :]) <= 1e-14
    A = basis(mesh, points; numerics = INLACompat())
    @test A == gsparse(o.A; symmetric = false)
    field = gvec(o.field)
    @test isequal(evaluate_field(MeshEvaluator(mesh; points, numerics = INLACompat()), field), gvec(o.evaluated))
    @test is_within(points, mesh; numerics = INLACompat()) == found

    # The utilities.
    @test bounding_box(mesh) == [Tuple(gvec(b)) for b in o.bbox]
    @test diameter(mesh) == gscalar(o.diameter)
    @test centroids(mesh) == gmatrix(o.centroids)
    parts = mesh_components(mesh)
    @test parts.vertex == Int.(gvec(o.components.vertex)) && parts.tetrahedron == Int.(gvec(o.components.tetra))
    info = o.components.info.data
    @test parts.info.nV == Int.(gvec(info[:nV])) && parts.info.nT == Int.(gvec(info[:nT]))
    @test parts.info.volume == gvec(info[:volume])

    # R-INLA's SPDE models with d = 3 (ν = 1/2): their matrices are fmesher's,
    # and their constants R's (its lgamma, the companion's Rmath, under
    # INLACompat; the MIT lgamma in the standalone run agrees to rounding).
    for (kind, spde) in (("pcmatern", spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5),
                                                     numerics = INLACompat())),
                         ("matern", spde2_matern(mesh; numerics = INLACompat())))
        s = o[Symbol(kind)]
        for k in 1:3
            @test maximum(abs, spde.B[k] .- gmatrix(s[Symbol("B$(k - 1)")])) <= parity(0.0, 1e-15)
        end
        for (k, key) in ((1, :M0), (2, :M1), (4, :M2))
            R = gsparse(s[key]; symmetric = false)
            @test all(spde.M[k][e] == R[i, j] for (e, (i, j)) in enumerate(spde.upper))
        end
        initial = [h.initial for h in hyperparameters(spde)]
        if kind == "pcmatern"
            range, sigma = hyperparameters(spde)
            @test (range.prior.λ, sigma.prior.λ, range.prior.dim) == Tuple(gvec(s.hyper.theta1.param))
            @test initial == [gscalar(s.hyper.theta1.initial), gscalar(s.hyper.theta2.initial)]
        else
            # The default prior of log τ with (4π)^(d/2), as R-INLA with fix 065.
            @test maximum(abs, initial .- gvec(s.theta_mu)) <= parity(0.0, 1e-15)
        end
    end
end

# ExactNumerics locates a point on a face, an edge or a vertex in the
# tetrahedron in which it is most interior, with exact zeros for the
# vertices off it; INLACompat keeps fmesher's tetrahedron and residuals.
@testset "points on faces, edges and vertices of a 3-D mesh" begin
    mesh = mesh3d_golden(MESH3D_GOLDEN.output.cube)
    n = nbasis(mesh)
    @test basis(mesh, mesh.vertices) == sparse(1:n, 1:n, ones(n))
    @test maximum(abs, basis(mesh, mesh.vertices; numerics = INLACompat()) - I) <= eps()
    # The first cube of the other mesh, six Kuhn tetrahedra x ≤ y ≤ z and the
    # other orders of the axes: points on the plane x = y, on the diagonal
    # x = y = z and on the face z = 0.
    apart = mesh3d_golden(MESH3D_GOLDEN.output.apart)
    for (points, k) in (([0.5 0.5 0.25; 0.25 0.25 0.75], 3), ([0.5 0.5 0.5; 0.25 0.25 0.25], 2), ([0.5 0.25 0.0], 3))
        A = basis(apart, points)
        @test all(==(k), count(!iszero, A; dims = 2)) && maximum(abs, sum(A; dims = 2) .- 1) <= 2eps()
        @test maximum(abs, A - basis(apart, points; numerics = INLACompat())) < 1e-15
    end
    bary = barycentric_coordinates(mesh, [0.5 0.5 0.5; NaN 0.5 0.5; 2.0 0.5 0.5])
    @test bary.index[1] > 0 && all(>=(0), bary.where[1, :])
    @test bary.index[2:3] == [0, 0] && all(isnan, bary.where[2:3, :])
    @test basis(mesh, [2.0 0.5 0.5; NaN 0.0 0.0]) == spzeros(2, n)
end

@testset "TetrahedronMesh: orientation, unused vertices, submeshes" begin
    V = [0.0 0 0; 1 0 0; 0 1 0; 0 0 1; 5 5 5; 1 1 1]
    mesh = TetrahedronMesh(V, [1 2 3 4; 3 2 4 6])
    @test mesh.vertices == V[[1, 2, 3, 4, 6], :]                      # the unused vertex dropped, as fmesher does
    @test mesh.tetrahedra == [2 1 3 4; 3 2 4 5]                       # the first reoriented, as fmesher does
    @test sprint(show, mesh) == "TetrahedronMesh(5 vertices, 2 tetrahedra)"
    graph = tetrahedron_graph(mesh)
    @test graph.tt == [0 2 0 0; 0 0 0 1] && graph.tti == [0 4 0 0; 0 0 0 2]
    sub = submesh(mesh, [2])
    @test sub.vertices == mesh.vertices[2:5, :] && sub.tetrahedra == [2 1 3 4]
    @test fem_matrices(sub).c0.diag ≈ fill(1 / 12, 4)
    @test_throws ArgumentError TetrahedronMesh(V, [1 2 3 1])
    @test_throws ArgumentError TetrahedronMesh(V, [1 2 3 7])
    @test_throws DimensionMismatch TetrahedronMesh(V[:, 1:2], [1 2 3 4])
    @test_throws DimensionMismatch basis(mesh, [0.1 0.1])
    @test (@test_logs (:warn, r"order <= 2") fem_matrices(mesh, 3)).g2 == fem_matrices(mesh).g2
end

# As R fits it, the response through control.predictor's A (fmesher's
# projector, field = 1:n), and with the field's coordinates in the formula:
# R-INLA's fit bit for bit (deterministic golden).
@testset "a Gaussian SPDE field in a cube as R-INLA fits it" begin
    g = load_golden("spde_3d_gaussian")
    mesh = mesh3d_golden(MESH3D_GOLDEN.output.cube)
    points = gmatrix(g.inputs.points)
    A = gsparse(g.inputs.A; symmetric = false)
    @test basis(mesh, points; numerics = INLACompat()) == A
    @test IntegratedNestedLaplaceApproximation.jacobian(MeshMapper(mesh), points, INLACompat()) == A   # bm_fmesher
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    data = (y = mesh3d_column(g.inputs.y), field = collect(1:nbasis(mesh)))
    r = inla(@inlaformula(y ~ 1 + f(field, spde)), data; control_predictor = (A = A,), numerics = INLACompat(),
             cmin = 0)
    test_bit_for_bit(r, g.output)
    df = (y = mesh3d_column(g.inputs.y), x = points[:, 1], y3 = points[:, 2], z = points[:, 3])
    r = inla(@inlaformula(y ~ 1 + f((x, y3, z), spde; name = "field")), df; numerics = INLACompat(), cmin = 0)
    @test r.summary_hyperpar.name == String.(g.output.summary_hyperpar.rownames)
    test_bit_for_bit(r, g.output)
end

# inlabru's materncov.bands on a 3-D mesh (manifold R3): with α = 2, ν = 1/2,
# whose Matérn correlation is exp(-κ r).
@testset "Matérn bands on a 3-D mesh" begin
    mesh = mesh3d_golden(MESH3D_GOLDEN.output.cube)
    r = [0.0, 0.1, 0.25, 0.5]
    band = matern_cov_bands(mesh, r, (log(0.5), 0.2))
    @test band.median ≈ exp.(-(sqrt(8 * 0.5) / 0.5) .* r) rtol = 1e-14
    @test all(band.lower .<= band.median .<= band.upper)
end
