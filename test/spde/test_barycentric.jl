# fmesher's barycentric coordinates (fm_bary, fm_bary_loc, fm_bary_simplex),
# manifolds (fm_manifold, fm_manifold_dim, fm_manifold_type) and fm_assess
# (test/reference/R/fm_bary.R), with its fork's fixes: bit for bit under
# INLACompat, but fm_assess's standard deviations, to rounding (fmesher's
# inverse is CHOLMOD's).

using IntegratedNestedLaplaceApproximation: simplices, manifold, is_manifold, manifold_type, manifold_dim

const FM_BARY = load_golden("fm_bary")

@testset "Barycentric coordinates (fm_bary)" begin
    inp, o = FM_BARY.inputs, FM_BARY.output
    index(c) = [x === nothing || x == "NA" ? 0 : Int(x) for x in c.index]
    same(b, c) = b.index == index(c) && platform_equal(b.where, gmatrix(c.where); exact = isequal)
    compat = INLACompat()
    # A planar mesh: points inside, outside, at vertices, on edges, missing.
    mesh = TriangleMesh(gmatrix(inp.mesh.loc)[:, 1:2], Int.(gmatrix(inp.mesh.tv)))
    pts = gmatrix(inp.planar_pts)
    b = barycentric_coordinates(mesh, pts; numerics = compat)
    @test same(b, o.planar)
    @test isequal(barycentric_points(mesh, b; numerics = compat), gmatrix(o.planar_loc)[:, 1:2])
    @test simplices(mesh, b) == replace(gmatrix(o.planar_simplex), NaN => 0) && simplices(mesh) == mesh.triangles
    exact = barycentric_coordinates(mesh, pts)
    inside = findall(>(0), exact.index)
    @test (exact.index .> 0) == (b.index .> 0)
    @test barycentric_points(mesh, exact)[inside, :] ≈ pts[inside, :] atol = 1e-12
    # at a vertex, exactly
    @test exact.where[21, :] == (mesh.triangles[exact.index[21], :] .== 1)
    # Sphere meshes, of radius 1 and 6371, and points off the sphere.
    sphere = SphereMesh(gmatrix(inp.sphere.loc), Int.(gmatrix(inp.sphere.tv)))
    bs = barycentric_coordinates(sphere, gmatrix(inp.sphere_pts); numerics = compat)
    @test same(bs, o.sphere) &&
          platform_equal(barycentric_points(sphere, bs; numerics = compat), gmatrix(o.sphere_loc); exact = isequal)
    globe = SphereMesh(gmatrix(inp.globe.loc), Int.(gmatrix(inp.globe.tv)))
    bg = barycentric_coordinates(globe, gmatrix(inp.globe_pts); numerics = compat)
    @test same(bg, o.globe) && isequal(barycentric_points(globe, bg; numerics = compat), gmatrix(o.globe_loc))
    eg = barycentric_coordinates(globe, gmatrix(inp.globe_pts))
    @test eg.index == bg.index
    @test eg.where ≈ bg.where atol = 1e-12
    # 1-D meshes: linear, nearest and restricted; a cyclic mesh wraps round.
    m1 = IntervalMesh([0.0, 1, 3, 6, 10])
    x1 = gvec(inp.x1)
    @test same(barycentric_coordinates(m1, x1), o.m1_linear)
    @test same(barycentric_coordinates(m1, x1; method = :nearest), o.m1_nearest)
    @test same(barycentric_coordinates(m1, x1; restricted = true), o.m1_restricted)
    b1 = barycentric_coordinates(m1, x1)
    @test barycentric_points(m1, b1) == gvec(o.m1_loc)
    @test simplices(m1, b1) == Int.(gmatrix(o.m1_simplex)) && simplices(m1) == Int.(gmatrix(o.m1_simplices))
    m1c = IntervalMesh([0.0, 1, 3, 6]; interval = (0, 8), boundary = :cyclic)
    x1c = gvec(inp.x1c)
    b1c = barycentric_coordinates(m1c, x1c)
    @test same(b1c, o.m1c_linear) && same(barycentric_coordinates(m1c, x1c; method = :nearest), o.m1c_nearest)
    @test simplices(m1c) == Int.(gmatrix(o.m1c_simplices))
    # The wrapping interval ends one period after the first knot (fix 039).
    @test barycentric_points(m1c, b1c; numerics = compat) == gvec(o.m1c_loc) == [7, 0, 0.5, 5, 7, 0, 1, 7.5]
    @test barycentric_points(m1c, b1c) == gvec(o.m1c_loc)
    # Lattices.
    lattice = Lattice2D([0.0, 1, 3], [0.0, 2, 3, 5])
    latticeN = LatticeND([0.0, 1, 3], [0.0, 2], [0.0, 1, 2])
    bl = barycentric_coordinates(lattice, gmatrix(inp.lat_pts); numerics = compat)
    @test same(bl, o.lattice) && barycentric_points(lattice, bl) == gmatrix(o.lattice_loc)
    @test simplices(lattice) == Int.(gmatrix(o.lattice_simplices))
    # Points outside a lattice or missing have no cell (fix 011).
    for numerics in (compat, ExactNumerics())
        outside = barycentric_coordinates(lattice, [4.0 1.0; NaN 1.0; 0.5 1.0]; numerics)
        @test outside.index == [0, 0, 1] && all(isnan, outside.where[1:2, :])
        missing_point = barycentric_coordinates(latticeN, [NaN 1.0 1.0; 0.5 1.0 0.5]; numerics)
        @test missing_point.index == [0, 1] && all(isnan, missing_point.where[1, :])
    end
    bN = barycentric_coordinates(latticeN, gmatrix(inp.latN_pts); numerics = compat)
    @test same(bN, o.latticeN) && isequal(barycentric_points(latticeN, bN), gmatrix(o.latticeN_loc))
    @test simplices(latticeN) == Int.(gmatrix(o.latticeN_simplices))
    # A collection of 1-D meshes, by number and by name.
    coll = SpaceCollection(a = m1, b = IntervalMesh([0.0, 2, 4]))
    bc = barycentric_coordinates(coll, gvec(inp.coll_x); index = Int.(gvec(inp.coll_index)), numerics = compat)
    @test same(bc, o.collect) && bc.space == gvec(o.collect.space)
    @test same(barycentric_coordinates(coll, [0.5, 2]; index = ["b", "a"]), o.collect_named)
    # Points of no space have no simplex (fix 040).
    for numerics in (compat, ExactNumerics())
        none = barycentric_coordinates(coll, [0.5, 2]; index = [1, 3], numerics)
        @test none.index == [1, 0] && none.space == [1, 0] && isnan(none.where[2, 1])
    end
end

@testset "Manifolds (fm_manifold)" begin
    inp, o = FM_BARY.inputs, FM_BARY.output
    mesh = TriangleMesh(gmatrix(inp.mesh.loc)[:, 1:2], Int.(gmatrix(inp.mesh.tv)))
    m1 = IntervalMesh([0.0, 1, 3, 6, 10])
    spaces = (mesh = mesh, sphere = SphereMesh(gmatrix(inp.sphere.loc), Int.(gmatrix(inp.sphere.tv))), m1 = m1,
              m1c = IntervalMesh([0.0, 1, 3, 6]; interval = (0, 8), boundary = :cyclic),
              lattice = Lattice2D([0.0, 1, 3], [0.0, 2, 3, 5]),
              latticeN = LatticeND([0.0, 1, 3], [0.0, 2], [0.0, 1, 2]), tensor = TensorSpace(space = mesh, time = m1),
              collect = SpaceCollection(a = m1, b = IntervalMesh([0.0, 2, 4])))
    for (name, space) in pairs(spaces)
        r = getproperty(o.manifold, name)
        @test manifold(space) == Symbol(only(r.manifold))
        @test manifold_dim(space) == only(r.dim) && manifold_type(space) == Symbol(only(r.type))
        @test is_manifold(space, :S) == only(r.is_S) && is_manifold(space, :R2) == only(r.is_R2)
        @test is_manifold(space, 2) == only(r.is_2) && is_manifold(space, :S1, :R2) == only(r.is_S1_or_R2)
    end
    @test manifold_dim(:S2) == 2 && manifold_type(:T3) == :T && manifold(SpaceCollection(m1, spaces.m1c)) === nothing
end

@testset "Mesh assessment (fm_assess)" begin
    inp, o = FM_BARY.inputs, FM_BARY.output
    mesh = TriangleMesh(gmatrix(inp.mesh.loc)[:, 1:2], Int.(gmatrix(inp.mesh.tv)))
    a = mesh_assessment(mesh, 3; dims = (40, 30), method = :fmesher, numerics = INLACompat())
    r = o.assess
    @test a.x == gvec(r.x) && a.y == gvec(r.y)
    @test isequal(isnan.(a.edge_len), isnan.(gvec(r.edge_len))) && isequal(a.edge_len, gvec(r.edge_len))
    for (ours, theirs) in ((a.sd, r.sd), (a.sd_dev, r.sd_dev), (a.sd_bound, r.sd_bound))
        g = gvec(theirs)
        @test isnan.(ours) == isnan.(g)
        @test ours[.!isnan.(g)] ≈ g[.!isnan.(g)] rtol = 1e-12
    end
    # fm_assess's default lattice, of 317 × 317 points.
    full = mesh_assessment(mesh, 3; method = :fmesher)
    @test nrow(full) == only(o.assess_default_n)
    @test sum(filter(!isnan, full.sd)) ≈ only(o.assess_default_sd_sum) rtol = 1e-10
    @test_throws ArgumentError mesh_assessment(mesh, 3; method = :sf)
end
