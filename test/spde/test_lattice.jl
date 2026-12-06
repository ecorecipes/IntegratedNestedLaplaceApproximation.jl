# fmesher's lattices, evaluators and pixel grids (test/reference/R/fm_lattice.R),
# and lattices' bases (fm_lattice_basis.R):
# under INLACompat, R's seq, the C library's trigonometry, fmesher's point
# location, R's sparse products and GEOS's covered-by test give fmesher's
# lattices, projectors, field values and pixels bit for bit; ExactNumerics
# agrees to rounding.

using IntegratedNestedLaplaceApproximation: lattice_axis, map_limits, polygon_covers, nsegments, jacobian

const LATTICE_GOLDEN = load_golden("fm_lattice")
const EVALUATOR_GOLDEN = load_golden("fm_evaluator")
const PIXELS_GOLDEN = load_golden("fm_pixels")

# Equal as R's numbers: NA and NaN alike, and zeros of either sign (the
# golden files drop the sign of zero); on the reference platform (elsewhere
# the C library's last bits differ, golden.jl).
lattice_r_equal(a, b) = size(a) == size(b) && all(((x, y),) -> x == y || (isnan(x) && isnan(y)), zip(a, b))
same_values(a, b) = platform_equal(a, b; exact = lattice_r_equal)
golden_ints(v) = Int[Int(x) for x in v]
# R's seq(from, to, length.out = n), the axes of the golden lattices.
r_seq_values(from, to, n) = lattice_axis(from, to, n, INLACompat())

function test_segments(s::Segments, g)
    @test same_values(s.loc, gmatrix(g.loc)[:, 1:size(s.loc, 2)])
    @test s.idx == Int.(gmatrix(g.idx))
    @test s.group == golden_ints(g.grp)
    @test s.boundary == only(g.is_bnd)
end

@testset "segments (fm_segm)" begin
    square = [0 0; 1 0; 1 1; 0 1]
    s = Segments(square)
    @test s.idx == [1 2; 2 3; 3 4; 4 1] && s.group === nothing && s.boundary
    line = Segments(square; boundary = false, group = [7, 8])
    @test line.idx == [1 2; 2 3; 3 4] && line.group == [7, 8, 8] && nsegments(line) == 3
    # Points with missing coordinates, and unused points, are dropped.
    s = Segments([0 0; NaN 1; 1 1; 2 2; 3 3]; idx = [1 2; 2 3; 3 1; 4 3])
    @test s.loc == [0 0; 1 1; 2 2] && s.idx == [2 1; 3 2]
end

@testset "lattices (fm_lattice_2d)" begin
    o = LATTICE_GOLDEN.output
    for numerics in (INLACompat(), ExactNumerics())
        l = Lattice2D(r_seq_values(0, 1, 17), r_seq_values(-1, 2, 10); numerics)
        @test l.x == gvec(o.axes.x) && l.y == gvec(o.axes.y) && l.dims == (17, 10)
        @test l.loc == gmatrix(o.axes.loc)
        test_segments(l.boundary, o.axes.segm)
    end
    # Map units: the points on the sphere from R's arithmetic and the C
    # library's cos and sin; mollweide's corners are outside its ellipse.
    for (name, g) in pairs(o.units)
        l = Lattice2D(; dims = (13, 7), units = name, numerics = INLACompat())
        @test l.x == gvec(g.x) && l.y == gvec(g.y)
        @test same_values(l.loc, gmatrix(g.loc))
        test_segments(l.boundary, g.segm)
        e = Lattice2D(; dims = (13, 7), units = name)
        @test isequal(isnan.(e.loc), isnan.(l.loc))
        @test maximum(abs, filter(!isnan, e.loc .- l.loc)) < 1e-15
        @test map_limits(name) == (xlim = (gvec(g.x)[1], gvec(g.x)[end]), ylim = (gvec(g.y)[1], gvec(g.y)[end]))
    end
    X, Y = gmatrix(LATTICE_GOLDEN.inputs.X), gmatrix(LATTICE_GOLDEN.inputs.Y)
    c = Lattice2D(X, Y)
    @test isempty(c.x) && c.dims == (4, 3) && c.loc == gmatrix(o.curvilinear.loc)
    test_segments(c.boundary, o.curvilinear.segm)
    @test_throws ArgumentError Lattice2D([1.0], [1.0, 2.0])
    # Repeated axis values: fmesher builds an invalid lattice.
    @test Lattice2D([0, 1, 1, 2], [0, 1]).dims == (3, 2)
    @test_throws ArgumentError Lattice2D([0, 1, 1, 2], [0, 1]; numerics = INLACompat())
    @test_throws ArgumentError Lattice2D([0, 1, NaN], [0, 1]; numerics = INLACompat())
end

@testset "map projections (fm_mesh_2d_map)" begin
    g = LATTICE_GOLDEN.inputs
    sphere = gmatrix(g.sphere)
    for (name, points) in ((:longlat, gmatrix(g.lonlat)), (:longsinlat, gmatrix(g.longsinlat)),
                           (:mollweide, gmatrix(g.mollweide)))
        o = LATTICE_GOLDEN.output.maps[name]
        @test same_values(mesh_2d_map(points, name; numerics = INLACompat()), gmatrix(o.inverse))
        @test same_values(mesh_2d_map(sphere, name; inverse = false, numerics = INLACompat()), gmatrix(o.forward))
        exact = mesh_2d_map(points, name)
        @test isequal(isnan.(exact), isnan.(gmatrix(o.inverse)))
        @test maximum(abs, filter(!isnan, exact .- gmatrix(o.inverse))) < 1e-15
        @test maximum(abs, mesh_2d_map(sphere, name; inverse = false) .- gmatrix(o.forward)) < 1e-12
        # Mapping to the sphere and back.
        inside = findall(!isnan, exact[:, 1])
        back = mesh_2d_map(exact[inside, :], name; inverse = false)
        name === :mollweide || @test maximum(abs, back[:, 2] .- points[inside, 2]) < 1e-12
    end
    @test mesh_2d_map(sphere, :default) == sphere
    @test mesh_2d_map([90.0 0.0], :longlat) == [0.0 1.0 0.0]                  # exact in degrees
end

@testset "lattices in N dimensions (fm_lattice_Nd)" begin
    o = LATTICE_GOLDEN.output.nd
    test_nd(l, g) = (@test l.loc == gmatrix(g.loc); @test l.dims == golden_ints(g.dims);
                     @test l.axes == [gvec(v) for v in g.values])
    # A duplicated axis value is fmesher's error (its fork's fix 009), and
    # INLACompat's; ExactNumerics drops the duplicate.
    @test only(o.list.error) == "The x elements must not contain duplicated values."
    @test_throws ArgumentError LatticeND([3, 1, 2], [0.5, 0], [1, 1, 2]; numerics = INLACompat())
    l = LatticeND([3, 1, 2], [0.5, 0], [1, 1, 2])
    @test l.axes == [[1.0, 2, 3], [0.0, 0.5], [1.0, 2]] && l.dims == [3, 2, 2] && size(l.loc) == (12, 3)
    for numerics in (INLACompat(), ExactNumerics())
        test_nd(LatticeND(; dims = (3, 4), numerics), o.unit)
    end
    test_nd(LatticeND(; dims = (4, 5), limits = [(-1, 2), (0, 0.3)], numerics = INLACompat()), o.bbox)
    @test maximum(abs, LatticeND(; dims = (4, 5), limits = [(-1, 2), (0, 0.3)]).loc .- gmatrix(o.bbox.loc)) <= eps()
end

function test_evaluator(e::MeshEvaluator, g, field)
    hasproperty(g, :x) && @test e.lattice === nothing ? e.points == gvec(g.x) : e.lattice.x == gvec(g.x)
    hasproperty(g, :y) && @test e.lattice.y == gvec(g.y)
    hasproperty(g, :loc) && @test same_values(e.lattice.loc, gmatrix(g.loc))
    hasproperty(g, :A) && @test platform_equal(e.A, gsparse(g.A; symmetric = false))
    @test findall(!, e.ok) == golden_ints(g.missed)
    @test same_values(vec(evaluate_field(e, field)), gvec(g.values))
end

@testset "lattice bases (fm_basis on lattices)" begin
    g = load_golden("fm_lattice_basis")
    i, o = g.inputs, g.output
    x, y, z = gvec(i.x), gvec(i.y), gvec(i.z)
    inside, outside, p3 = gmatrix(i.inside), gmatrix(i.outside), gmatrix(i.p3)
    lattice, nd2, nd3 = Lattice2D(x, y), LatticeND(x, y), LatticeND(x, y, z)
    tensor = TensorSpace(space = lattice, time = IntervalMesh([1, 2, 4]))
    golden_A(c) = gsparse(c.A; symmetric = false)
    cases = ((lattice, inside, gvec(i.weights), o.lattice_2d), (lattice, inside, nothing, o.lattice_2d_plain),
             (nd2, outside, nothing, o.lattice_nd2), (nd3, p3, nothing, o.lattice_nd3),
             (tensor, (space = inside, time = gvec(i.times)), nothing, o.tensor))
    # fmesher's bilinear and multilinear weights bit for bit, in both modes
    # (plain arithmetic); points outside an N-d lattice have zero rows.
    for numerics in (INLACompat(), ExactNumerics()), (space, points, weights, c) in cases
        @test nbasis(space) == gint(c.dof)
        @test basis(space, points; weights, numerics) == golden_A(c)
    end
    @test IntegratedNestedLaplaceApproximation.diameter(lattice) == gscalar(o.diameter)
    @test basis(lattice, (inside[:, 1], inside[:, 2])) == basis(lattice, inside)
    # Points outside a 2-D lattice or with missing coordinates: zero rows, as
    # in fmesher with its fork's fix 011.
    for numerics in (INLACompat(), ExactNumerics())
        A = basis(lattice, [0.5 0.0; 4.0 1.0; NaN 1.0; 3.0 2.0]; numerics)
        @test [nnz(A[r, :]) for r in 1:4] == [4, 0, 0, 1] && A[4, 12] == 1
        @test nnz(basis(nd2, [0.5 0.0; NaN 1.0]; numerics)[2, :]) == 0
    end
    @test_throws ArgumentError basis(Lattice2D([1.0 2.0; 1.0 2.0], [0.0 0.0; 1.0 1.0]), [1.5 0.5])
    # As a mapper and an evaluator.
    @test jacobian(MeshMapper(lattice), inside) == basis(lattice, inside)
    e = MeshEvaluator(nd2; points = outside)
    @test evaluate_field(e, nd2.loc[:, 1])[1:size(inside, 1)] ≈ inside[:, 1] && count(e.ok) == size(inside, 1)
end

@testset "evaluators (fm_evaluator, fm_evaluate)" begin
    gi, o = EVALUATOR_GOLDEN.inputs, EVALUATOR_GOLDEN.output
    planar = TriangleMesh(gmatrix(gi.planar.loc), Int.(gmatrix(gi.planar.tv)))
    field = gvec(gi.planar.field)
    compat = INLACompat()
    test_evaluator(MeshEvaluator(planar; dims = (33, 29), numerics = compat), o.planar, field)
    test_evaluator(MeshEvaluator(planar; xlim = (-1, 3), ylim = (0.5, 4), dims = (17, 15), numerics = compat),
                   o.planar_limits, field)
    e = MeshEvaluator(planar; points = gmatrix(gi.planar.points), numerics = compat)
    @test e.lattice === nothing && e.A == gsparse(o.planar_points.A; symmetric = false)
    @test findall(!, e.ok) == golden_ints(o.planar_points.missed)
    values = evaluate_field(planar, gmatrix(gi.planar.fields); points = gmatrix(gi.planar.points), numerics = compat)
    @test same_values(values, gmatrix(o.planar_points.values))
    # ExactNumerics locates the points on the mesh's boundary edges that
    # fmesher misses (49 of its 61), and agrees elsewhere to rounding.
    exact = MeshEvaluator(planar; dims = (33, 29))
    fmesher_ok = (1:(33 * 29)) .∉ Ref(golden_ints(o.planar.missed))
    @test maximum(abs, exact.lattice.x .- gvec(o.planar.x)) <= 4eps()
    @test all(exact.ok .>= fmesher_ok) && count(!, exact.ok) == 12
    values = evaluate_field(exact, field)
    @test size(values) == (33, 29)
    @test maximum(abs, filter(!isnan, vec(values)[fmesher_ok] .- gvec(o.planar.values)[fmesher_ok])) < 1e-14

    # Vignette 05's grid: the point (0.05, 0.95), on an edge, which official
    # fmesher misses, is found (fmesher's fork's fix 007).
    toy = TriangleMesh(gmatrix(gi.toy.loc), Int.(gmatrix(gi.toy.tv)))
    test_evaluator(MeshEvaluator(toy; xlim = (0, 1), ylim = (0, 1), dims = (101, 101), numerics = compat), o.toy,
                   gvec(gi.toy.field))
    @test all(MeshEvaluator(toy; xlim = (0, 1), ylim = (0, 1), dims = 101).ok)

    globe = SphereMesh(gmatrix(gi.globe.loc), Int.(gmatrix(gi.globe.tv)))
    for (name, g) in pairs(o.globe)
        test_evaluator(MeshEvaluator(globe; dims = (17, 9), projection = name, numerics = compat), g,
                       gvec(gi.globe.field))
        # ExactNumerics agrees to rounding, also for points on edges: the
        # gnomonic coordinates are continuous across them (fmesher's fork's
        # fix 012).
        values = vec(evaluate_field(MeshEvaluator(globe; dims = (17, 9), projection = name), gvec(gi.globe.field)))
        @test isnan.(values) == isnan.(gvec(g.values))
        @test maximum(abs, filter(!isnan, values .- gvec(g.values))) < 1e-13
    end
    @test_throws ArgumentError MeshEvaluator(globe; projection = :default)

    line = IntervalMesh(gvec(gi.line.loc); boundary = (:neumann, :free), degree = 2)
    for (g, kwargs) in ((o.line, (; dims = 23)), (o.line_limits, (; xlim = (-1, 4), dims = 11)))
        test_evaluator(MeshEvaluator(line; kwargs..., numerics = compat), g, gvec(gi.line.field))
        @test evaluate_field(line, gvec(gi.line.field); kwargs...) ≈ gvec(g.values) rtol = 1e-14
    end
    @test_throws DimensionMismatch evaluate_field(MeshEvaluator(line), ones(3))
end

@testset "is_within (fm_is_within)" begin
    mesh = TriangleMesh([0 0; 1 0; 0 1], [1 2 3])
    @test is_within([0.2 0.2; 1 1; NaN 0; 0.5 0.5], mesh) == [true, false, false, true]
    @test is_within([-1.0, NaN, 9.0], IntervalMesh(0:2)) == [true, false, true]
end

@testset "pixel grids (fm_pixels)" begin
    g, o = PIXELS_GOLDEN.inputs, PIXELS_GOLDEN.output
    mesh = TriangleMesh(gmatrix(g.loc), Int.(gmatrix(g.tv)))
    rings(r) = Polygon([gmatrix(x) for x in values(r)]...)
    boundary, square = rings(g.boundary), rings(g.square)
    coordinates(p) = hcat(p.x, p.y)
    golden(p) = gmatrix(p)[:, 1:2]
    cases = ((o.mesh, (; dims = (40, 30))), (o.none, (; dims = (12, 9), mask = false)),
             (o.boundary, (; dims = (25, 35), mask = boundary)),
             (o.boundary_full, (; dims = (25, 35), mask = boundary, minimal = false)),
             (o.square, (; dims = (31, 31), xlim = (-3, 3), ylim = (-3, 3), mask = square)))
    for (expected, kwargs) in cases
        @test coordinates(pixels(mesh; kwargs..., numerics = INLACompat())) == golden(expected)
        exact = coordinates(pixels(mesh; kwargs...))
        @test size(exact, 1) == size(golden(expected), 1) && maximum(abs, exact .- golden(expected)) < 1e-14
    end
    l = pixels(mesh; dims = (40, 30), format = :lattice, numerics = INLACompat())
    @test l.lattice.dims == (40, 30) && l.lattice.loc[l.mask, :] == golden(o.mesh)
    @test pixels(mesh; dims = (12, 9), mask = nothing) == pixels(mesh; dims = (12, 9), mask = false)
    @test_throws ArgumentError pixels(mesh; format = :sf)
    # Pixels on the boundary of a polygon, and of its hole, are covered.
    @test polygon_covers(square, (1.0, 0.0)) && polygon_covers(square, (-1.0, 0.0)) && polygon_covers(square, (0.0, 0.5))
    @test !polygon_covers(square, (-0.5, 0.0)) && !polygon_covers(square, (1.5, 0.0))
    @test polygon_covers(Polygon([0 0; 1 1; 0 1]), (0.5, 0.5))                 # on a diagonal edge, exactly
end
