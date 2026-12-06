# Integration points on sphere meshes (fmesher's fm_int on S2, against
# test/reference/R/fm_int_sphere.R, bit for bit under INLACompat), samplers
# with coordinate reference systems, and integration on lattices and rasters
# (the port's own rules, against exact integrals).

using IntegratedNestedLaplaceApproximation: SphericalPolygon, lonlat_point

# A golden integration table: `d` coordinates x, y (and z), weight and block
# (fmesher's planar points have a third coordinate, zero).
function golden_frame(r, d)
    L = gmatrix(r.loc)
    all(iszero, L[:, (d + 1):end]) || error("nonzero coordinates beyond the first $d")
    df = DataFrame([name => L[:, k] for (k, name) in zip(1:d, (:x, :y, :z))])
    df.weight = gvec(r.weight)
    df.block = Int.(gvec(r.block))
    return df
end

@testset "Integration points: sphere meshes (fm_int)" begin
    g = load_golden("fm_int_sphere")
    inp, o = g.inputs, g.output
    compat = INLACompat()
    loc, tv = gmatrix(inp.loc), Int.(gmatrix(inp.tv))
    unit = SphereMesh(loc, tv; crs = CRS(:sphere; numerics = compat))
    small = SphereMesh(gmatrix(inp.small_loc), Int.(gmatrix(inp.small_tv)))
    globe = SphereMesh(loc .* 6370.997, tv; crs = CRS(:globe; numerics = compat))
    utm = TriangleMesh(gmatrix(inp.utm_loc), Int.(gmatrix(inp.utm_tv));
                       crs = CRS("+proj=utm +zone=32 +datum=WGS84 +units=km"; numerics = compat))
    longlat = CRS("EPSG:4326")
    ring = gmatrix(inp.ring)
    polar = Polygon(gmatrix(inp.polar_ring); crs = longlat)
    holes = Polygon(gmatrix(inp.outer), gmatrix(inp.hole); crs = longlat)
    mollweide = Polygon(gmatrix(inp.moll_ring); crs = CRS(:mollweide_norm; numerics = compat))
    utm_polygon = Polygon(gmatrix(inp.utm_ring); crs = longlat)
    direct2 = (method = :direct, nsub = 2)
    cases = [("unit_stable", unit, (;)), ("unit_direct_nsub2", unit, direct2), ("unit_stable_nsub2", unit, (nsub = 2,)),
             ("small_direct", small, (method = :direct,)), ("globe_stable", globe, (;)),
             ("globe_direct_nsub2", globe, direct2),
             ("polygon_stable", unit, (samplers = Polygon(ring; crs = longlat),)),
             ("polygon_direct", unit, (samplers = Polygon(ring; crs = longlat), method = :direct)),
             ("polar_stable", unit, (samplers = polar,)), ("polar_direct", unit, (samplers = polar, direct2...)),
             ("holes_stable", unit, (samplers = holes,)), ("holes_direct", unit, (samplers = holes, direct2...)),
             ("globe_polygon", globe, (samplers = Polygon(ring; crs = longlat),)),
             ("mollweide_stable", unit, (samplers = mollweide,)),
             ("mollweide_direct", unit, (samplers = mollweide, direct2...)),
             # A polygon without a CRS is in longitude and latitude on the
             # mesh's sphere, as fmesher's in "longlat_norm".
             ("norm_stable", unit, (samplers = Polygon(ring),)),
             ("norm_stable", unit, (samplers = Polygon(ring; crs = CRS(:longlat_norm; numerics = compat)),)),
             ("norm_direct", unit, (samplers = Polygon(ring), direct2...)),
             # A planar mesh in UTM coordinates, with a polygon in longitude
             # and latitude (s2's containment).
             ("utm_stable", utm, (samplers = utm_polygon,)), ("utm_direct", utm, (samplers = utm_polygon, direct2...)),
             ("points", unit, (samplers = [Tuple(loc[5i, :]) for i in 1:3],))]
    for (name, domain, kwargs) in cases
        reference = golden_frame(o[Symbol(name)], domain isa SphereMesh ? 3 : 2)
        @testset "$name" begin
            @test platform_equal(integration_points(domain; kwargs..., numerics = compat), reference)
            # The C library's pow and atan2 against Julia's sqrt and atan.
            exact = integration_points(domain; kwargs...)
            @test exact.block == reference.block
            @test all(c -> isapprox(exact[!, c], reference[!, c]; rtol = 1e-14), propertynames(reference))
        end
    end
    @test sum(integration_points(small).weight) ≈ 4π
    @test sum(integration_points(globe; method = :direct).weight) ≈ 4π * 6370.997^2

    # Points in a CRS are transformed into the mesh's; tables weight blocks.
    lonlat = [10.0 50.0; -60.0 -20.0]
    points = integration_points(unit; samplers = MultiPoint(lonlat; crs = longlat))
    @test Matrix(points[:, [:x, :y, :z]]) == transform_crs(lonlat, unit.crs; from = longlat)
    weighted = integration_points(unit; samplers = (geometry = [polar, holes], weight = [2.0, 0.5]))
    plain = integration_points(unit; samplers = [polar, holes])
    @test weighted.weight == plain.weight .* [2.0, 0.5][plain.block]

    # Line samplers are in test_sphere_lines.jl; projected coordinates are an error there too.
    @test_throws ArgumentError integration_points(unit; samplers = Polyline([0.0 0.0; 500.0 10.0]))
    @test_throws DimensionMismatch integration_points(unit; samplers = [(0.0, 1.0)])
    @test_throws ArgumentError integration_points(small; samplers = Polygon(ring; crs = longlat))
    @test_throws ArgumentError integration_points(unit; samplers = Polygon(ring; crs = CRS(:sphere)))
    # Without a CRS, coordinates beyond longitude and latitude's are an error.
    @test_throws ArgumentError integration_points(unit; samplers = Polygon(ring .* 1000))
    east = [(λ < 0 ? λ + 360 : λ) for λ in ring[:, 1]]          # longitudes in [0, 360)
    @test integration_points(unit; samplers = Polygon(hcat(east, ring[:, 2]))) ==
          integration_points(unit; samplers = Polygon(ring))
end

@testset "Polygons on the sphere (s2's rules)" begin
    inside(lon, lat, ring) = lonlat_point(lon, lat) in SphericalPolygon(Polygon(ring))
    square = [-10.0 -10.0; 10.0 -10.0; 10.0 10.0; -10.0 10.0]
    # Either orientation bounds the smaller region.
    @test inside(0, 0, square) && inside(0, 0, square[end:-1:1, :])
    @test !inside(180, 0, square) && !inside(0, 11, square)
    # Edges are geodesics: between longitudes 0 and 45 at latitude 60 the
    # edge reaches latitude 61.9.
    cap = hcat(-180.0:45.0:135.0, fill(60.0, 8))
    @test inside(0, 89, cap) && inside(22.5, 62.5, cap) && inside(0, 61, cap)
    @test !inside(22.5, 61, cap) && !inside(0, -89, cap)
    # Longitudes wrap; a ring with a hole contains what lies between them.
    @test inside(355, 0, square) && inside(-365, 5, square)
    ring_hole = Polygon(square, square ./ 2)
    @test lonlat_point(7, 7) in SphericalPolygon(ring_hole) && !(lonlat_point(1, 1) in SphericalPolygon(ring_hole))
end

@testset "Samplers with a CRS on planar meshes" begin
    g = load_golden("fm_int_sphere")
    utm_crs = CRS("+proj=utm +zone=32 +datum=WGS84 +units=km")
    mesh = TriangleMesh(gmatrix(g.inputs.utm_loc), Int.(gmatrix(g.inputs.utm_tv)); crs = utm_crs)
    longlat = CRS("EPSG:4326")
    line = [7.6 45.6; 9.4 46.9; 8.0 46.95]
    # Lines are transformed into the mesh's CRS before they are split.
    @test integration_points(mesh; samplers = Polyline(line; crs = longlat)) ==
          integration_points(mesh; samplers = Polyline(transform_crs(line, utm_crs; from = longlat)))
    # A polygon with a CRS needs a domain with one.
    plain = TriangleMesh(mesh.vertices, mesh.triangles)
    @test_throws ArgumentError integration_points(plain; samplers = Polygon(line; crs = longlat))
    # Samplers carry their CRS, and reproject from it.
    p = Polygon(line; crs = longlat)
    @test Polygon([[0 0; 1 0; 0 1]]; crs = longlat).rings == [[0.0 0.0; 1.0 0.0; 0.0 1.0]]
    @test only(Polyline([[0 0; 1 1]]).parts) == [0.0 0.0; 1.0 1.0]
    @test crs(p) == longlat && crs(set_crs(p, nothing)) === nothing
    q = transform_crs(p, utm_crs)
    @test crs(q) == utm_crs && only(q.rings) == transform_crs(line, utm_crs; from = longlat)
    @test crs(transform_crs(MultiPoint(line; crs = longlat), utm_crs)) == utm_crs
    # Segments keep a polygon's or line's CRS, and polygons a segments'.
    @test crs(Segments(p)) == longlat && crs(only(polygons(Segments(p)))) == longlat
    @test crs(Segments(Polyline(line; crs = longlat))) == longlat
end

@testset "Integration points: lattices" begin
    lattice = Lattice2D([0.0, 0.5, 1.5, 2.0], [0.0, 1.0, 3.0])
    f(x, y) = 1 + 2x - y + 3x * y                   # bilinear; ∫ over [0, 2] × [0, 3] is 36
    # :stable: a quarter of each cell's area on each corner.
    whole = integration_points(lattice)
    @test (whole.x, whole.y) == (lattice.loc[:, 1], lattice.loc[:, 2])
    @test whole.weight == [0.125, 0.375, 0.375, 0.125, 0.375, 1.125, 1.125, 0.375, 0.25, 0.75, 0.75, 0.25]
    @test sum(whole.weight .* f.(whole.x, whole.y)) ≈ 36
    direct = integration_points(lattice; method = :direct, nsub = 3)
    @test size(direct, 1) == 16 * 6 && all(==(1), direct.block)
    @test sum(direct.weight .* f.(direct.x, direct.y)) ≈ 36
    # A rectangle along the cells' parts: its area and integral exactly.
    rectangle = Polygon([0.0 0.0; 1.0 0.0; 1.0 2.0; 0.0 2.0])
    for method in (:stable, :direct)
        ips = integration_points(lattice; samplers = rectangle, method, nsub = 1)
        @test sum(ips.weight) ≈ 2
        @test sum(ips.weight .* f.(ips.x, ips.y)) ≈ 5
    end
    # Lines, within the lattice: from (0, 1) to (2, 2), where 1 + x - y
    # rises from 0 to 1.
    line = Polyline([-1.0 0.5; 3.0 2.5])
    for method in (:stable, :direct)
        ips = integration_points(lattice; samplers = line, method)
        @test sum(ips.weight) ≈ sqrt(5)
        @test sum(ips.weight .* (1 .+ ips.x .- ips.y)) ≈ sqrt(5) / 2
    end
    mixed = integration_points(lattice; samplers = Any[rectangle, (0.3, 0.4), line, MultiPoint([1.0 1.0; 1.5 2.0])])
    @test unique(mixed.block) == 1:4 && mixed.weight[mixed.block .== 4] == [1.0, 1.0]
    # Over a product, and as the domain of a Poisson-process model.
    @test size(integration_points([(:x, :y) => lattice, :t => IntervalMesh([0.0, 1.0, 2.0])]), 1) == 12 * 5
    obs = observation(nothing; family = :cp, data = DataFrame(x = [0.5, 1.0], y = [1.0, 2.0]), domain = lattice)
    @test sum(obs.E) ≈ 6
    @test_throws ArgumentError integration_points(Lattice2D([0.0 1.0; 0.0 1.0], [0.0 0.0; 1.0 1.0]))
end

@testset "Integration points: rasters" begin
    # 2 × 3 cells on [0, 2] × [0, 3], the top left one missing.
    raster = SpatialRaster([1.0 2.0 NaN; 4.0 5.0 6.0], (0.0, 2.0, 0.0, 3.0); coordinates = (:lon, :lat))
    ips = integration_points(raster)
    @test ips == DataFrame(lon = [1.5, 0.5, 1.5, 0.5, 1.5], lat = [2.5, 1.5, 1.5, 0.5, 0.5], weight = ones(5),
                           block = ones(Int, 5))
    @test integration_points(raster; method = :direct) == ips
    g(x, y) = 2 + x - 3y                            # its integral over the cells present is -4
    @test sum(ips.weight .* g.(ips.lon, ips.lat)) ≈ -4
    lower = integration_points(raster; samplers = Polygon([0.0 0.0; 2.0 0.0; 2.0 2.0; 0.0 2.0]))
    @test lower.lat == [1.5, 1.5, 0.5, 0.5] && sum(lower.weight) == 4
    # Lines are split at the cells' edges; :stable moves the pieces to
    # their cells' centres. The piece in the missing cell is left out.
    line = Polyline([0.0 0.5; 2.0 2.5])
    direct = integration_points(raster; samplers = line, method = :direct)
    @test direct.lon == [0.25, 0.75, 1.25, 1.75] && sum(direct.weight) ≈ 2 * sqrt(2)
    stable = integration_points(raster; samplers = line)
    @test (stable.lon, stable.lat) == ([1.5, 0.5, 1.5, 0.5], [2.5, 1.5, 1.5, 0.5])
    @test stable.weight ≈ fill(sqrt(2) / 2, 4)
    @test sum(integration_points(raster; samplers = Polyline([0.0 2.5; 2.0 2.5]), method = :direct).weight) ≈ 1
    obs = observation(nothing; family = :cp, data = DataFrame(lon = [0.5], lat = [0.5]), domain = raster)
    @test sum(obs.E) ≈ 5
end
