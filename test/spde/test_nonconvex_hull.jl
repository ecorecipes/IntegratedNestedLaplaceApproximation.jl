# fmesher's domain boundaries (test/reference/R/fm_nonconvex_hull.R): R's
# contourLines, non-convex hulls, extensions and segment operations. With
# INLACompatGPL (R's contourLines) the hulls are fmesher's bit for bit under
# INLACompat; the package's own marching squares give the same hulls to the
# simplification's tolerance.

using GeoInterface: GeoInterface
using IntegratedNestedLaplaceApproximation: contour_lines, simplify_curve, simplify_segments, nsegments, ring_area2,
    segment_rings, polygon_covers

const CONTOUR_GOLDEN = load_golden("fm_contour")
const HULL_GOLDEN = load_golden("fm_hull")
const SEGM_GOLDEN = load_golden("fm_segm_ops")

golden_segments(g) = (loc = gmatrix(g.loc), idx = Int.(gmatrix(g.idx)), group = isempty(g.grp) ? nothing : Int.(gvec(g.grp)),
                      boundary = only(g.is_bnd))
same_segments(s, g) = s.loc == g.loc && s.idx == g.idx && s.group == g.group && s.boundary == g.boundary
enclosed_area(s) = sum(ring_area2(r) for r in segment_rings(Segments(s; boundary = true))) / 2
# The largest distance from a point of one set to the nearest of another.
farthest(A, B) = maximum(minimum(hypot(A[i, 1] - B[j, 1], A[i, 2] - B[j, 2]) for j in axes(B, 1)) for i in axes(A, 1))
# The largest distance from a vertex of one set of segments to the nearest segment of another.
function segment_distance(p, a, b)
    d = b .- a
    t = clamp(((p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / (d[1]^2 + d[2]^2), 0, 1)
    return hypot(p[1] - a[1] - t * d[1], p[2] - a[2] - t * d[2])
end
farthest_from_segments(s, g) = maximum(minimum(segment_distance(s.loc[i, :], g.loc[g.idx[k, 1], :], g.loc[g.idx[k, 2], :])
                                               for k in axes(g.idx, 1)) for i in axes(s.loc, 1))

const HULL_CASES = [(:clusters, :clusters, (; convex = 0.2)),
                    (:uniform, :uniform, (;)),
                    (:uniform_options, :uniform, (; convex = 0.1, concave = 0.4, resolution = (50, 30), eps_rel = 0.05)),
                    (:uniform_eps, :uniform, (; convex = 0.15, eps = 0.01)),
                    (:annulus, :annulus, (; convex = 0.15, concave = 0.2)),
                    (:basic, :clusters, (; convex = 0.2, concave = 0))]
const EXTENSION_CASES = [(:extensions, :clusters, (0.2, 0.5)), (:extensions_default, :uniform, (-0.05, -0.2))]
hull_points(name) = gmatrix(HULL_GOLDEN.inputs[name])

TEST_GPL && @testset "R's contourLines (INLACompatGPL)" begin
    for (name, c) in pairs(CONTOUR_GOLDEN.output)
        lines = contour_lines(gvec(c.x), gvec(c.y), gmatrix(c.z), gvec(c.levels), INLACompat())
        @test length(lines) == length(c.lines)
        @test all(l.level == only(g.level) && l.x == gvec(g.x) && l.y == gvec(g.y) for (l, g) in zip(lines, c.lines))
    end
end

# The same points to rounding, but where R moves values equal to the level
# (the saddle case's corners, by a thousandth of the range).
@testset "contour lines by marching squares" begin
    for (name, tolerance) in ((:smooth, 1e-15), (:distance, 1e-15), (:saddle, 0.01))
        c = CONTOUR_GOLDEN.output[name]
        lines = contour_lines(gvec(c.x), gvec(c.y), gmatrix(c.z), gvec(c.levels))
        @test length(lines) == length(c.lines)
        ours = reduce(vcat, [hcat(l.x, l.y) for l in lines])
        theirs = reduce(vcat, [hcat(gvec(g.x), gvec(g.y)) for g in c.lines])
        @test size(ours) == size(theirs) && farthest(ours, theirs) < tolerance && farthest(theirs, ours) < tolerance
    end
    # Cells with a missing corner are left out (R draws their finite part).
    c = CONTOUR_GOLDEN.output.missing
    lines = contour_lines(gvec(c.x), gvec(c.y), gmatrix(c.z), gvec(c.levels))
    @test length(lines) == length(c.lines) && all(l -> !any(isnan, l.x), lines)
    @test_throws ArgumentError contour_lines([0.0, 0.0, 1.0], [0.0, 1.0], zeros(3, 2), [0.5])
end

# One case's resolution is too small for its radii, and gives fmesher's warning.
TEST_GPL && @testset "non-convex hulls, bit for bit with fmesher ($name)" for (name, input, kwargs) in HULL_CASES
    hull = name === :uniform_options ?
           (@test_logs (:warn,) nonconvex_hull(hull_points(input); kwargs..., numerics = INLACompat())) :
           nonconvex_hull(hull_points(input); kwargs..., numerics = INLACompat())
    @test same_segments(hull, golden_segments(HULL_GOLDEN.output[name]))
end

TEST_GPL && @testset "extensions, bit for bit with fmesher ($name)" for (name, input, convex) in EXTENSION_CASES
    hulls = nonconvex_hulls(hull_points(input); convex, numerics = INLACompat())
    @test length(hulls) == 2 && all(same_segments(h, golden_segments(g)) for (h, g) in zip(hulls, HULL_GOLDEN.output[name]))
end

# ExactNumerics' hulls follow fmesher's to the simplification's tolerance,
# but for saddle cells of the distance field, where its contours join regions
# that R's keep apart, or the reverse (in the case :uniform_eps, two parts of
# the hull that R joins by a bridge one cell wide).
@testset "non-convex hulls by marching squares ($name)" for (name, input, kwargs) in HULL_CASES
    g = golden_segments(HULL_GOLDEN.output[name])
    hull = name === :uniform_options ? (@test_logs (:warn,) nonconvex_hull(hull_points(input); kwargs...)) :
           nonconvex_hull(hull_points(input); kwargs...)
    @test hull.boundary
    @test isapprox(enclosed_area(hull), enclosed_area(Segments(g.loc; idx = g.idx)); rtol = 0.03)
    points = hull_points(input)
    spacing = (maximum(points[:, 1]) - minimum(points[:, 1])) / 20
    @test farthest_from_segments(hull, g) < spacing && farthest_from_segments(g, hull) < spacing
    name in (:clusters, :annulus) && @test length(segment_rings(hull)) == length(segment_rings(Segments(g.loc; idx = g.idx)))
end

@testset "non-convex hulls" begin
    points = hull_points(:clusters)
    hull = nonconvex_hull(points; convex = 0.2)
    shapes = nonconvex_hull(points; convex = 0.2, format = :polygon)
    @test length(shapes) == 2 && nsegments(hull) == sum(size(p.rings[1], 1) for p in shapes)
    @test all(i -> any(p -> polygon_covers(p, (points[i, 1], points[i, 2])), shapes), axes(points, 1))
    # The annulus's hull has a hole.
    ring = nonconvex_hull(hull_points(:annulus); convex = 0.15, concave = 0.2, format = :polygon)
    @test length(ring) == 1 && length(only(ring).rings) == 2 && !polygon_covers(only(ring), (0.0, 0.0))
    @test_throws ArgumentError nonconvex_hull(points; convex = 0, concave = 0)
    @test_throws ArgumentError nonconvex_hull(points; format = :sf)
    @test length(nonconvex_hulls(points; convex = (0.2, 0.3, 0.4), concave = 0.1)) == 3
end

# Hulls of polygons and lines (test/reference/R/fm_hull_geometry.R): of their
# vertices with the points dividing their edges and, in polygons, a hexagon
# lattice; the package's geometries and GeoInterface's.
const GEOMETRY_HULL_GOLDEN = load_golden("fm_hull_geometry")
geometry_hull_input(name) = gmatrix(GEOMETRY_HULL_GOLDEN.inputs[name])
point_tuples(M) = [(M[i, 1], M[i, 2]) for i in axes(M, 1)]
const HULL_SHAPES = let GI = GeoInterface, wave = geometry_hull_input(:wave)
    (polygon = Polygon(geometry_hull_input(:outer), geometry_hull_input(:hole)),
     multipolygon = GI.MultiPolygon([GI.Polygon([GI.LinearRing(point_tuples(geometry_hull_input(:square)))]),
                                     GI.Polygon([GI.LinearRing(point_tuples(geometry_hull_input(:oblong)))])]),
     features = [Polygon(geometry_hull_input(:square)), Polygon(geometry_hull_input(:oblong))],
     line = Polyline(wave),
     multiline = GI.MultiLineString([GI.LineString(point_tuples(wave[1:15, :])),
                                     GI.LineString(point_tuples(geometry_hull_input(:arc)))]))
end
const GEOMETRY_HULL_CASES = [(:polygon, :polygon, (; convex = 0.5)), (:polygon_default, :polygon, (;)),
                             (:multipolygon, :multipolygon, (; convex = 0.3)), (:features, :features, (; convex = 0.3)),
                             (:line, :line, (; convex = 0.2)), (:multiline, :multiline, (; convex = 0.25, concave = 0.4)),
                             (:line_basic, :line, (; convex = 0.2, concave = 0))]

TEST_GPL && @testset "hulls of polygons and lines, bit for bit with fmesher ($name)" for (name, shape, kwargs) in
                                                                                         GEOMETRY_HULL_CASES
    hull = nonconvex_hull(HULL_SHAPES[shape]; kwargs..., numerics = INLACompat())
    @test same_segments(hull, golden_segments(GEOMETRY_HULL_GOLDEN.output[name]))
end

TEST_GPL && @testset "hulls of a polygon (fm_extensions), bit for bit with fmesher" begin
    hulls = nonconvex_hulls(HULL_SHAPES.polygon; convex = (-0.1, -0.25), numerics = INLACompat())
    @test length(hulls) == 2
    @test all(same_segments(h, golden_segments(g)) for (h, g) in zip(hulls, GEOMETRY_HULL_GOLDEN.output.extensions))
end

@testset "hulls of polygons and lines by marching squares ($name)" for (name, shape, kwargs) in GEOMETRY_HULL_CASES
    g = golden_segments(GEOMETRY_HULL_GOLDEN.output[name])
    hull = nonconvex_hull(HULL_SHAPES[shape]; kwargs...)
    @test hull.boundary
    @test isapprox(enclosed_area(hull), enclosed_area(Segments(g.loc; idx = g.idx)); rtol = 0.03)
    spacing = (maximum(g.loc[:, 1]) - minimum(g.loc[:, 1])) / 20
    @test farthest_from_segments(hull, g) < spacing && farthest_from_segments(g, hull) < spacing
end

@testset "hulls of polygons and lines" begin
    polygon, line = HULL_SHAPES.polygon, HULL_SHAPES.line
    # The hull fills the polygon, hole and all; its vertices' hull is in parts.
    hull = nonconvex_hull(polygon; convex = 0.5, format = :polygon)
    @test length(hull) == 1 && length(only(hull).rings) == 1
    @test length(nonconvex_hull(reduce(vcat, polygon.rings); convex = 0.5, format = :polygon)) > 1
    # The geometries' CRS, and fmesher's vertices alone for geometries of several kinds.
    @test crs(nonconvex_hull(set_crs(polygon, CRS(:longlat_norm)); convex = 0.5)) == CRS(:longlat_norm)
    mixed = nonconvex_hull([polygon, line]; convex = 0.5, numerics = INLACompat())
    @test mixed.loc == nonconvex_hull(vcat(polygon.rings..., line.parts...); convex = 0.5, numerics = INLACompat()).loc
    @test_throws ArgumentError nonconvex_hull(polygon; convex = 0, concave = 0.5)
end

@testset "curve simplification (fm_simplify_helper, fm_simplify)" begin
    o, g = SEGM_GOLDEN.output, SEGM_GOLDEN.inputs
    circle, wave = gmatrix(g.circle), gmatrix(g.wave)
    for numerics in (INLACompat(), ExactNumerics())
        @test simplify_curve(circle, 1:200; eps = 0.01, numerics) == Int.(gvec(o.helper))
        @test simplify_curve(wave, 1:200; eps_rel = 0.1, numerics) == Int.(gvec(o.helper_rel))
        @test same_segments(simplify_segments(Segments(circle; idx = 1:200); eps_rel = 0.1, numerics),
                            golden_segments(o.circle))
        @test same_segments(simplify_segments(Segments(wave; idx = 1:200, group = 3, boundary = false); eps = 0.05,
                                              numerics), golden_segments(o.wave))
    end
    @test simplify_curve(circle, 1:200) == collect(1:200)                         # no tolerance: unchanged
    path = Segments(circle; idx = 1:200)
    @test simplify_segments(path; eps = 0) === path
end

@testset "segment operations (fm_segm_join, fm_segm_split, fm_as_segm)" begin
    o = SEGM_GOLDEN.output
    a = Segments([0 0; 1 0; 1 1]; group = 2)
    b = Segments([2 0; 3 0; 3 1; 2 1])
    joined = join_segments(a, b)
    @test same_segments(joined, golden_segments(o.joined))
    @test same_segments(join_segments([a, b]; group = [5, 6]), golden_segments(o.joined_grp))
    # The parts of boundary segments are boundary segments (fmesher's fork's fix 020).
    @test all(same_segments(s, golden_segments(g)) for (s, g) in zip(split_segments(joined), o.split))
    @test length(split_segments(joined)) == length(o.split) && all(s -> s.boundary, split_segments(joined))
    polygon = Polygon([0 0; 4 0; 4 3; 0 3; 0 0], [1 1; 2 1; 2 2; 1 2; 1 1])
    @test same_segments(Segments(polygon), golden_segments(o.polygon))
    back = only(polygons(Segments(polygon)))
    @test polygon_covers(back, (0.5, 0.5)) && !polygon_covers(back, (1.5, 1.5))
    @test Segments(joined; boundary = false).boundary == false
    @test (@test_logs (:warn,) join_segments(a, Segments([0 0; 1 1]; boundary = false))).boundary == false
    line = Segments(Polyline([0 0; 1 0; 2 1]))
    @test !line.boundary && line.idx == [1 2; 2 3] && line.group == [1, 1]
end
