# fmesher's coordinate reference systems (test/reference/R/fm_crs.R): the WKT
# tools, fm_crs, fm_crs_bounds and fm_transform, with PROJ through Proj.jl
# (R's sf has PROJ 9.5.1). Under INLACompat the transformations are
# fmesher's bit for bit.

using IntegratedNestedLaplaceApproximation: wkt_is_geocentric, r_number_text

const CRS_GOLDEN = load_golden("fm_crs")

golden_crs(s, numerics) = only(s.sf) ? CRS(only(s.spec)) :
                          CRS(only(s.spec); oblique = s.oblique === nothing ? nothing : gvec(s.oblique), numerics)
# Equal, NaN where R has NA (on the reference platform; elsewhere PROJ's and
# the C library's last bits differ, golden.jl).
same_points(A, B) = platform_equal(A, B; exact = (A, B) -> size(A) == size(B) && all(isequal.(A, B)))

@testset "WKT tools (fm_wkt_*)" begin
    for (name, w) in pairs(CRS_GOLDEN.output.wkt)
        text = only(w.text)
        tree = wkt_tree(text)
        @test wkt_text(tree) == only(w.flat)
        @test wkt_text(tree; pretty = true) == only(w.pretty)
        @test wkt_tree(wkt_text(tree)) == tree
        @test is_geocentric(text) == only(w.geocent)
        @test projection_type(text) == (only(w.type) == "" ? nothing : Symbol(only(w.type)))
        @test length_unit(text) == String.(w.units)
        radius = gscalar(w.radius)
        if isnan(radius)
            @test_throws ArgumentError ellipsoid_radius(text)
        else
            @test ellipsoid_radius(text) == radius
            @test set_ellipsoid_radius(text, 6371) == only(w.radius_6371)
            @test set_ellipsoid_radius(text, 1 / 3) == only(w.radius_third)
            @test set_ellipsoid_radius(text, 1e5) == only(w.radius_1e5)
        end
        @test set_length_unit(text, "km") == only(w.km)
        @test set_length_unit(text, "m") == only(w.m)
    end
    @test wkt_item(wkt_tree(PREDEFINED_CRS[:globe]), "AXIS"; duplicate = 3).params[1] == "\"(Z)\""
    @test set_wkt_item(WKTItem("A", ["1"]), WKTItem("B", ["2"])) == WKTItem("A", ["1", WKTItem("B", ["2"])])
    @test_throws ArgumentError set_length_unit(PREDEFINED_CRS[:globe], "furlong")
    @test [r_number_text(x) for x in (1.0, 6370997.0, 1e5, 1e4, 0.5, 1 / 3, 1.5e-7, -2.25, 123456789012.0, 1e100)] ==
          ["1", "6370997", "1e+05", "10000", "0.5", "0.333333333333333", "1.5e-07", "-2.25", "123456789012", "1e+100"]
end

@testset "CRS (fm_crs)" begin
    for c in CRS_GOLDEN.output.crs
        spec = only(c.spec)
        exact, compat = CRS(spec), CRS(spec; numerics = INLACompat())
        # fm_crs's input: the PROJ string it reads the CRS again from, if
        # that is the same CRS (fmesher's fork's fix 022).
        haskey(PREDEFINED_CRS, Symbol(spec)) || @test compat.input == only(c.input)
        # The WKT tools read PROJ's texts as they read sf's.
        for (ours, theirs) in ((exact.wkt, only(c.sf_wkt)), (compat.wkt, only(c.wkt)))
            @test is_geocentric(ours) == is_geocentric(theirs)
            @test projection_type(ours) == projection_type(theirs)
            @test ellipsoid_radius(ours) == ellipsoid_radius(theirs)
            @test length_unit(ours) == length_unit(theirs)
        end
    end
    @test CRS(:sphere) == CRS(PREDEFINED_CRS[:sphere]) != CRS(:globe)
    @test CRS(:sphere; oblique = (10, 20)) != CRS(:sphere)
    @test CRS(:sphere; oblique = (10, 20)).oblique == (10.0, 20.0, 0.0, 0.0)
    @test CRS(CRS(:sphere; oblique = (10, 20)); oblique = nothing) == CRS(:sphere)
    @test CRS(4326) != CRS("EPSG:4326"; numerics = INLACompat())
    @test proj4string(CRS(:longlat_norm)) == "+proj=longlat +R=1 +no_defs"
    @test length_unit(CRS("EPSG:32630"; units = "km")) == ["kilometre"]
    @test_throws ArgumentError CRS(:mercator)
    @test sprint(show, CRS(:globe)) == "CRS(:globe)"
end

@testset "CRS bounds (fm_crs_bounds)" begin
    for (name, b) in pairs(CRS_GOLDEN.output.bounds)
        ours = crs_bounds(CRS(String(name); numerics = INLACompat()); numerics = INLACompat())
        @test ours.type == Symbol(only(b.type))
        @test collect(ours.xlim) == gvec(b.xlim) && collect(ours.ylim) == gvec(b.ylim)
        @test platform_equal(ours.polygon, gmatrix(b.polygon))
        ours.type === :ellipse && @test collect(ours.axis) == gvec(b.axis) && collect(ours.center) == gvec(b.center)
    end
end

@testset "transformations (fm_transform)" begin
    for (name, c) in pairs(CRS_GOLDEN.output.transform)
        points, theirs = gmatrix(c.points), gmatrix(c.output)
        from, to = golden_crs(c.from, INLACompat()), golden_crs(c.to, INLACompat())
        @test same_points(transform_crs(points, to; from, numerics = INLACompat()), theirs)
        # ExactNumerics: the same, with these points (none between the
        # Mollweide map's ellipse and fmesher's polygon of it).
        exact = transform_crs(points, golden_crs(c.to, ExactNumerics()); from = golden_crs(c.from, ExactNumerics()))
        @test same_points(exact, theirs)
    end
    # With its fork's fixes 022 and 023, fmesher keeps the datum of
    # "EPSG:27700" (OSGB 1936) and PROJ's datum shift between the WGS 84 and
    # Airy ellipsoids: sf's transformation, which official fmesher misses by
    # some 100 m.
    britain = gmatrix(CRS_GOLDEN.output.transform.wgs84_bng.points)
    fmesher, sf = gmatrix(CRS_GOLDEN.output.transform.wgs84_bng.output), gmatrix(CRS_GOLDEN.output.bng_sf)
    @test same_points(fmesher, sf)
    @test platform_equal(transform_crs(britain, CRS("EPSG:27700"); from = CRS("EPSG:4326")), sf)
    @test platform_equal(transform_crs(britain, CRS(27700); from = CRS(4326)), sf)
    # Polygons' vertices are transformed as points (fmesher's fork's fix 024),
    # with oblique rotations and between the unit sphere and the globe.
    p = CRS_GOLDEN.output.polygons
    ring = Polygon(gmatrix(p.ring))
    compat(s; kwargs...) = CRS(s; numerics = INLACompat(), kwargs...)
    for (to, from, golden) in ((compat(:mollweide_globe), compat(:longlat_globe), p.mollweide),
                               (compat(:longlat_norm; oblique = (30, 0)), compat(:longlat_norm), p.oblique),
                               (compat("EPSG:32630"), compat("EPSG:4326"), p.utm))
        @test platform_equal(only(transform_crs(ring, to; from, numerics = INLACompat()).rings), gmatrix(golden))
    end
    @test !only(p.globe_fails)
    @test only(transform_crs(ring, compat(:mollweide_globe); from = compat(:longlat_norm), numerics = INLACompat()).rings) ==
          transform_crs(gmatrix(p.ring), compat(:mollweide_globe); from = compat(:longlat_norm), numerics = INLACompat())
    @test only(transform_crs(ring, CRS(:longlat_norm; oblique = (30, 0)); from = CRS(:longlat_norm)).rings) ==
          transform_crs(gmatrix(p.ring), CRS(:longlat_norm; oblique = (30, 0)); from = CRS(:longlat_norm))
    @test transform_crs(britain, nothing; from = CRS(:longlat_norm), passthrough = true) == britain
    @test_throws ArgumentError transform_crs(britain, CRS(:sphere))
end

@testset "meshes, segments and lattices (fm_transform)" begin
    m = CRS_GOLDEN.output.meshes
    compat(s) = CRS(s; numerics = INLACompat())
    globe = SphereMesh(gmatrix(m.globe.loc), Int.(gmatrix(m.globe.tv)); crs = compat(:sphere))
    km = transform_crs(globe, compat(:globe); numerics = INLACompat())
    @test km isa SphereMesh && platform_equal(km.vertices, gmatrix(m.globe.km)) && crs(km) == compat(:globe)
    planar = TriangleMesh(gmatrix(m.planar.loc), Int.(gmatrix(m.planar.tv)); crs = compat("EPSG:32630"))
    wgs84 = transform_crs(planar, compat("EPSG:4326"); numerics = INLACompat())
    @test wgs84 isa TriangleMesh && platform_equal(wgs84.vertices, gmatrix(m.planar.wgs84))
    segm = Segments(gmatrix(m.segm.loc); idx = Int.(gmatrix(m.segm.idx)), crs = compat("EPSG:4326"))
    utm = transform_crs(segm, compat("EPSG:32630"); numerics = INLACompat())
    @test platform_equal(utm.loc, gmatrix(m.segm.utm)) && utm.idx == segm.idx && crs(utm) == compat("EPSG:32630")
    # A lattice over the Mollweide map's bounds, its points onto the sphere.
    lattice = Lattice2D(; dims = (9, 7), crs = compat(:mollweide_globe), numerics = INLACompat())
    @test lattice.x == gvec(m.lattice.x) && lattice.y == gvec(m.lattice.y) && lattice.loc == gmatrix(m.lattice.loc)
    @test lattice.boundary.loc == gmatrix(m.lattice.segm)[:, 1:2]
    onto = transform_crs(lattice, compat(:sphere); numerics = INLACompat())
    @test same_points(onto.loc, gmatrix(m.lattice.sphere))
    e = MeshEvaluator(globe; lattice, numerics = INLACompat())
    @test platform_equal(e.A, gsparse(m.evaluator.A; symmetric = false)) && e.ok == Bool.(m.evaluator.ok)
    # A WGS 84 lattice for the UTM mesh, over the vertices' range in
    # longitude and latitude (fmesher's fork's fix 025).
    grid = MeshEvaluator(planar; crs = compat("EPSG:4326"), dims = (5, 4), numerics = INLACompat())
    @test platform_equal(grid.lattice.x, gvec(m.planar_lattice.x)) &&
          platform_equal(grid.lattice.y, gvec(m.planar_lattice.y)) && any(grid.ok)
    grid = MeshEvaluator(planar; crs = CRS("EPSG:4326"), dims = (5, 4))
    @test collect(extrema(grid.lattice.x)) == collect(extrema(transform_crs(planar, CRS("EPSG:4326")).vertices[:, 1]))
    @test count(grid.ok) > 0
    @test set_crs(globe, nothing).crs === nothing && crs(set_crs(segm, CRS(:longlat_norm))) == CRS(:longlat_norm)
end

@testset "manifolds (fm_detect_manifold)" begin
    for (name, c) in pairs(CRS_GOLDEN.output.manifold)
        @test detect_manifold(gmatrix(c.points)) == Symbol(only(c.manifold))
    end
    @test detect_manifold(CRS(:globe)) == :S2 && detect_manifold(CRS(:mollweide_norm)) == :R2
    @test detect_manifold(nothing) === nothing && detect_manifold([1.0, 2.0]) == :R1
end
