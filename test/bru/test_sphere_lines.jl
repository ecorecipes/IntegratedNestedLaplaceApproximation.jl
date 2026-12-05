# Line samplers on sphere meshes (test/reference/R/fm_int_sphere_lines.R):
# fmesher's points and weights bit for bit under INLACompat, with its fork's
# fixes 008 and 037 (the arcs' lengths on the mesh's sphere, for lines with
# or without a CRS), and ExactNumerics' to rounding.

using DataFrames: DataFrame, Not

const SPHERE_LINES = load_golden("fm_int_sphere_lines")

@testset "Line samplers on sphere meshes (fm_int)" begin
    inp, o = SPHERE_LINES.inputs, SPHERE_LINES.output
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)))
    radius2 = SphereMesh(gmatrix(inp.globe_loc) .* 2, Int.(gmatrix(inp.globe_tv)))
    sphere = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)); crs = CRS(:sphere; numerics = INLACompat()))
    line1, part1, part2, along = gmatrix(inp.line1), gmatrix(inp.part1), gmatrix(inp.part2), gmatrix(inp.along)
    lines = [Polyline(line1), Polyline(part1, part2), Polyline(along)]
    scaled = [Polyline([p .* 2 for p in l.parts]) for l in lines]
    lonlat = [Polyline([0.0 0; 40 30; 80 10]; crs = CRS("EPSG:4326")), Polyline([-120.0 -50; -60 -20]; crs = CRS("EPSG:4326"))]
    frame(r) = DataFrame(x = gmatrix(r.loc)[:, 1], y = gmatrix(r.loc)[:, 2], z = gmatrix(r.loc)[:, 3],
                         weight = gvec(r.weight), block = Int.(gvec(r.block)))
    for (name, mesh, samplers) in (("plain", globe, lines), ("radius", radius2, scaled), ("sphere", sphere, lines),
                                   ("lonlat", sphere, lonlat))
        @testset "$name" begin
            for method in (:stable, :direct)
                ips = integration_points(mesh; samplers, method, numerics = INLACompat())
                reference = frame(o[Symbol(name)][method])
                @test platform_equal(ips, reference)
                exact = integration_points(mesh; samplers, method)
                for b in unique(reference.block)
                    @test sum(exact.weight[exact.block .== b]) ≈ sum(reference.weight[reference.block .== b]) rtol = 1e-12
                end
            end
        end
    end
    # The arcs' lengths on the mesh's sphere, in the mesh's units for lines
    # with a CRS; the stable method keeps the total.
    arc(a, b) = 2 * atan(norm(b .- a), norm(b .+ a))
    total = sum(arc(l[i, :], l[i + 1, :]) for l in (line1, part1, part2, along) for i in 1:(size(l, 1) - 1))
    for method in (:stable, :direct)
        @test sum(integration_points(globe; samplers = lines, method).weight) ≈ total rtol = 1e-14
        @test sum(integration_points(radius2; samplers = scaled, method).weight) ≈ 2total rtol = 1e-14
        @test sum(integration_points(globe; samplers = lines, method, numerics = INLACompat()).weight) ≈ total rtol = 1e-14
    end
    exact = integration_points(sphere; samplers = lonlat)
    ll(lon, lat) = (cosd(lat) * cosd(lon), cosd(lat) * sind(lon), sind(lat))
    @test sum(exact.weight) ≈ arc(ll(0, 0), ll(40, 30)) + arc(ll(40, 30), ll(80, 10)) + arc(ll(-120, -50), ll(-60, -20)) rtol = 1e-12
    # Longitude and latitude without a CRS are read on the mesh's sphere.
    @test integration_points(radius2; samplers = Polyline([0.0 0; 40 30])).weight |> sum ≈ 2 * arc(ll(0, 0), ll(40, 30)) rtol = 1e-12
    @test_throws ArgumentError integration_points(globe; samplers = lonlat)
    @test_throws ArgumentError integration_points(globe; samplers = Polyline([0.0 0; 400 30]))
end
