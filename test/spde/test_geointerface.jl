# GeoInterface: the package's Polygon, Polyline and MultiPoint
# implement its traits, `crs` is GeoInterface's, a CRS is a GeoFormatTypes
# CRS format, and GeoInterface geometries (here its own wrappers) serve as
# boundaries, samplers and domains as the package's geometries do.

using GeoInterface: GeoInterface
using GeoFormatTypes: GeoFormatTypes

@testset "GeoInterface geometries and CRSs" begin
    GI, GFT = GeoInterface, GeoFormatTypes
    longlat = CRS("EPSG:4326")
    # The package's geometries implement GeoInterface's traits.
    square = Polygon([0.0 0; 4 0; 4 4; 0 4], [1.0 1; 2 1; 2 2]; crs = longlat)
    @test GI.testgeometry(square) && GI.nring(square) == 2 && GI.npoint(GI.getexterior(square)) == 5
    @test GI.crs(square) == longlat && crs === GI.crs
    line, lines = Polyline([0.0 0; 1 1; 2 0]), Polyline([0.0 0; 1 1], [2.0 2; 3 3])
    @test GI.testgeometry(line) && GI.geomtrait(line) isa GI.LineStringTrait
    @test GI.testgeometry(lines) && GI.geomtrait(lines) isa GI.MultiLineStringTrait && GI.ngeom(lines) == 2
    points = MultiPoint([0.0 0 1; 1 1 1])
    @test GI.testgeometry(points) && GI.coordinates(points) == [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
    # CRSs are GeoFormatTypes' CRS formats, and read theirs.
    @test longlat isa GFT.CoordinateReferenceSystemFormat && GFT.val(longlat) == longlat.wkt
    @test convert(GFT.WellKnownText2, longlat) == GFT.WellKnownText2(GFT.CRS(), longlat.wkt)
    @test CRS(GFT.WellKnownText2(GFT.CRS(), longlat.wkt)) == longlat
    @test CRS(GFT.EPSG(4326)) == CRS(4326) && CRS(GFT.ProjString("+proj=longlat +datum=WGS84")) isa CRS
    @test_throws ArgumentError convert(GFT.WellKnownText2, CRS(:sphere; oblique = (10, 20)))
    @test sprint(show, MIME("text/plain"), CRS(:sphere)) == "CRS(:sphere)"

    # GeoInterface's geometries as the package's.
    ring(xy...) = GI.LinearRing([Float64.(p) for p in xy])
    outer, hole = ring((0, 0), (4, 0), (4, 4), (0, 4), (0, 0)), ring((1, 1), (2, 1), (2, 2), (1, 1))
    gpolygon = GI.Polygon([outer, hole])
    @test Polygon(gpolygon).rings == [[0.0 0; 4 0; 4 4; 0 4; 0 0], [1.0 1; 2 1; 2 2; 1 1]]
    @test Polygon(GI.Polygon([outer]; crs = GFT.EPSG(4326))).crs == CRS(4326)
    island = GI.Polygon([ring((5, 5), (6, 5), (6, 6), (5, 5))])
    gmulti = GI.MultiPolygon([gpolygon, island])
    both = Polygon(gmulti)
    @test length(both.rings) == 3 && (5.7, 5.2) in both && (0.5, 0.5) in both && !((1.6, 1.2) in both)
    @test Polyline(GI.LineString([(0.0, 0.0), (1.0, 1.0)])).parts == [[0.0 0; 1 1]]
    @test Polyline(GI.MultiLineString([GI.LineString([(0.0, 0.0), (1.0, 1.0)]),
                                       GI.LineString([(2.0, 2.0), (3.0, 3.0)])])).parts == [[0.0 0; 1 1], [2.0 2; 3 3]]
    @test MultiPoint(GI.MultiPoint([(0.0, 0.0), (1.0, 1.0)])).coordinates == [0.0 0; 1 1]
    @test GI.convert(Polygon, gpolygon).rings == Polygon(gpolygon).rings
    @test GI.convert(IntegratedNestedLaplaceApproximation, gmulti).rings == both.rings
    @test_throws ArgumentError Polygon(GI.LineString([(0.0, 0.0), (1.0, 1.0)]))
    # A multipolygon's boundary: its polygons' outer rings counter-clockwise
    # and holes clockwise (by the rings that enclose them), in one group.
    s = Segments(gmulti)
    @test s.boundary && all(==(1), s.group)
    @test Segments(both).loc == s.loc && Segments(both).idx == s.idx
    @test [IntegratedNestedLaplaceApproximation.ring_area2(r) > 0 for r in IntegratedNestedLaplaceApproximation.segment_rings(s)] ==
          [true, false, true]
    @test length(IntegratedNestedLaplaceApproximation.polygon_parts(both)) == 2

    # As a boundary, samplers and domains.
    mesh = mesh_2d(; boundary = gpolygon, max_edge = 1.0)
    native = Polygon(gpolygon)
    @test mesh.vertices == mesh_2d(; boundary = native, max_edge = 1.0).vertices
    @test mesh_2d(GI.MultiPoint([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]); max_edge = 0.5).vertices ==
          mesh_2d([0.0 0; 1 0; 0 1]; max_edge = 0.5).vertices
    @test integration_points(mesh; samplers = gpolygon) == integration_points(mesh; samplers = native)
    features = GI.FeatureCollection([GI.Feature(gpolygon; properties = (weight = 2.0,)),
                                     GI.Feature(GI.LineString([(0.5, 0.5), (3.5, 3.0)]); properties = (weight = 0.5,))])
    @test integration_points(mesh; samplers = features) ==
          integration_points(mesh; samplers = (geometry = [native, Polyline([0.5 0.5; 3.5 3.0])], weight = [2.0, 0.5]))
    @test integration_points(mesh; samplers = (geometry = [gpolygon], weight = [3.0])).weight ==
          3 .* integration_points(mesh; samplers = native).weight
    @test pixels(mesh; dims = (8, 8), mask = gpolygon) == pixels(mesh; dims = (8, 8), mask = native)
    @test pixels(mesh; dims = (8, 8), mask = Polygon(GI.MultiPolygon([GI.Polygon([hole])]))) ==
          pixels(mesh; dims = (8, 8), mask = Polygon([1.0 1; 2 1; 2 2]))
    corner = ring((2.5, 2.5), (3.5, 2.5), (3.5, 3.5), (2.5, 2.5))
    @test mesh_intersection(mesh, GI.Polygon([corner])).triangles ==
          mesh_intersection(mesh, Polygon([2.5 2.5; 3.5 2.5; 3.5 3.5])).triangles
    @test hexagon_lattice(gpolygon; edge_len = 0.5) == hexagon_lattice(native; edge_len = 0.5)
    @test mesh_contains(gpolygon, mesh) == mesh_contains(native, mesh)
    cloud = GI.MultiPoint([(0.0, 0.0), (3.0, 0.5), (2.0, 3.0), (0.5, 2.5)])
    @test nonconvex_hull(cloud).loc == nonconvex_hull([0.0 0; 3 0.5; 2 3; 0.5 2.5]).loc
    @test isequal(evaluate_spatial(PolygonCovariate([gpolygon], [7.0]), [0.5 0.5; 1.6 1.2]), [7.0, missing])
    @test bounding_box(cloud) == [(0.0, 3.0), (0.0, 3.0)]
    # As a mesh's domain points (fmesher's loc.domain), in their CRS.
    sites = [0.5 0.5; 1.0 1.0]
    @test mesh_2d(sites; domain = gpolygon, max_edge = 1.0).vertices ==
          mesh_2d(sites; domain = IntegratedNestedLaplaceApproximation.geometry_points(gpolygon)[1], max_edge = 1.0).vertices
    utm = CRS("EPSG:32632")
    lonlat = [8.0 50.0; 9.0 50.5; 8.5 51.0]
    xy = transform_crs(lonlat, utm; from = longlat)
    @test mesh_2d(xy; crs = utm, points_crs = utm, domain = GI.MultiPoint([(8.2, 50.1), (8.8, 50.9)]; crs = GFT.EPSG(4326)),
                  max_edge = 5e4).vertices ==
          mesh_2d(xy; crs = utm, points_crs = utm, domain = transform_crs([8.2 50.1; 8.8 50.9], utm; from = CRS(4326)),
                  max_edge = 5e4).vertices
    # transform_crs of GeoInterface geometries: the package's, from their CRS.
    gtriangle = GI.Polygon([GI.LinearRing([(8.0, 50.0), (9.0, 50.5), (8.5, 51.0), (8.0, 50.0)])]; crs = GFT.EPSG(4326))
    moved = transform_crs(gtriangle, utm)
    @test moved isa Polygon && moved.crs == utm && moved.rings == transform_crs(Polygon(gtriangle), utm).rings
    point = transform_crs(GI.Point((8.0, 50.0); crs = GFT.EPSG(4326)), utm)
    @test point isa MultiPoint && point.coordinates ≈ transform_crs([8.0 50.0], utm; from = CRS(4326))
    @test_throws ArgumentError transform_crs(GI.LineString([(0.0, 0.0), (1.0, 1.0)]), utm)
end

# Plots' recipes (INLARecipesBaseExt): a polygon's rings as one shape, a
# polyline's parts as one path, a multipoint's points as a scatter.
using RecipesBase: RecipesBase

@testset "Plots recipes for the geometries" begin
    recipes(x) = RecipesBase.apply_recipe(Dict{Symbol, Any}(), x)
    square = Polygon([0.0 0; 2 0; 2 2; 0 2], [0.5 0.5; 1 0.5; 1 1; 0.5 0.5])
    s = only(recipes(square))
    @test s.plotattributes[:seriestype] == :shape
    @test isequal(s.args, ([0, 2, 2, 0, 0, NaN, 0.5, 1, 1, 0.5], [0, 0, 2, 2, 0, NaN, 0.5, 0.5, 1, 0.5]))
    triangle = Polygon([3.0 0; 4 0; 4 1])
    @test [r.args for r in recipes([square, triangle])] == [(square,), (triangle,)]
    l = only(recipes(Polyline([0.0 0; 1 1], [2.0 0; 3 1])))
    @test l.plotattributes[:seriestype] == :path && isequal(l.args, ([0, 1, NaN, 2, 3], [0, 1, NaN, 0, 1]))
    m = only(recipes(MultiPoint([0.0 1; 2 3])))
    @test m.plotattributes[:seriestype] == :scatter && m.args == ([0.0, 2.0], [1.0, 3.0])
end
