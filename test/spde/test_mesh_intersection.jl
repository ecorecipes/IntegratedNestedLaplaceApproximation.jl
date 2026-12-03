# fmesher's fm_mesh_intersection of planar meshes and polygons, and
# fm_subdivide(delaunay = TRUE) (test/reference/R/fm_mesh_intersection.R),
# bit for bit; fm_split_lines on segments along mesh edges and through
# vertices.

const MESH_INTERSECTION = load_golden("fm_mesh_intersection")

@testset "Mesh intersections (fm_mesh_intersection)" begin
    inp, o = MESH_INTERSECTION.inputs, MESH_INTERSECTION.output
    as_mesh(c) = TriangleMesh(gmatrix(c.loc), Int.(gmatrix(c.tv)))
    as_segments(c) = Segments(gmatrix(c.loc); idx = Int.(gmatrix(c.idx)),
                              group = c.grp === nothing ? nothing : Int.(gvec(c.grp)))
    same(m, c) = m.vertices == gmatrix(c.loc)[:, 1:2] && m.triangles == Int.(gmatrix(c.tv))
    # fmesher's segments of the result: its boundary (group 0), from the
    # triangulation that ends fm_mesh_intersection (fm_subset's).
    function same_boundary(m, c)
        boundary = Segments(gmatrix(c.loc)[:, 1:2]; idx = Int.(gmatrix(c.bnd)), group = Int.(gvec(c.bnd_grp)))
        s = m.segments
        return s.boundary.loc == boundary.loc && s.boundary.idx == boundary.idx && s.boundary.group == boundary.group &&
               isempty(s.interior.idx) && isempty(gmatrix(c.int))
    end
    mesh = as_mesh(inp.mesh)
    for numerics in (INLACompat(), ExactNumerics())
        triangle = mesh_intersection(mesh, as_segments(inp.segm); numerics)
        @test same(triangle, o.triangle) && same_boundary(triangle, o.triangle)
        sub = subdivide_mesh(mesh, 2; numerics).mesh
        @test same(mesh_intersection(sub, as_segments(inp.segm2); numerics), o.two)
        # Along the mesh's edges: the subdivided mesh within its inner boundary.
        inner = mesh_intersection(sub, as_segments(inp.inner_bnd); numerics)
        @test same(inner, o.inner)
        # Two triangles and a hole.
        hole = mesh_intersection(inner, as_segments(inp.segm3); numerics)
        @test same(hole, o.hole) && same_boundary(hole, o.hole)
        polygon = Polygon(gmatrix(inp.outer), gmatrix(inp.hole))
        @test same(mesh_intersection(as_mesh(inp.mesh_sf), polygon; numerics), o.sf)
        @test mesh_intersection(mesh, as_segments(inp.far); numerics) === nothing
    end
    # fm_subdivide(delaunay = TRUE): the subdivided mesh made Delaunay by
    # fmesher's mesh generator.
    for numerics in (INLACompat(), ExactNumerics())
        s = subdivide_mesh(mesh, 2; delaunay = true, numerics)
        @test same(s.mesh, o.subdivide_delaunay) && same_boundary(s.mesh, o.subdivide_delaunay)
        @test s.mesh.triangles != subdivide_mesh(mesh, 2; numerics).mesh.triangles
        @test s.triangle == subdivide_mesh(mesh, 2; numerics).triangle
    end
    # The intersection keeps the mesh's CRS (official fmesher drops it: the
    # fmesher fork's fix 031).
    crs = CRS("EPSG:32633"; numerics = ExactNumerics())
    located = TriangleMesh(mesh.vertices, mesh.triangles; crs)
    @test mesh_intersection(located, as_segments(inp.segm)).crs == crs
end

# fm_mesh_intersection on sphere meshes (test/reference/R/fm_mesh_intersection_sphere.R),
# bit for bit; a sphere of another radius, where official fmesher fails.
const MESH_INTERSECTION_SPHERE = load_golden("fm_mesh_intersection_sphere")

@testset "Mesh intersections on the sphere (fm_mesh_intersection)" begin
    inp, o = MESH_INTERSECTION_SPHERE.inputs, MESH_INTERSECTION_SPHERE.output
    as_mesh(c) = SphereMesh(gmatrix(c.loc), Int.(gmatrix(c.tv)))
    as_segments(c) = Segments(gmatrix(c.loc); idx = Int.(gmatrix(c.idx)))
    same(m, c) = m.vertices == gmatrix(c.loc) && m.triangles == Int.(gmatrix(c.tv))
    function same_boundary(m, c)
        boundary = Segments(gmatrix(c.loc); idx = Int.(gmatrix(c.bnd)), group = Int.(gvec(c.bnd_grp)))
        s = m.segments
        return s.boundary.loc == boundary.loc && s.boundary.idx == boundary.idx && s.boundary.group == boundary.group &&
               isempty(s.interior.idx) && isempty(gmatrix(c.int))
    end
    mesh, cap, segm = as_mesh(inp.mesh), as_mesh(inp.cap), as_segments(inp.segm)
    for numerics in (INLACompat(), ExactNumerics())
        triangle = mesh_intersection(mesh, segm; numerics)
        @test same(triangle, o.triangle) && same_boundary(triangle, o.triangle)
        @test same(mesh_intersection(subdivide_mesh(mesh, 1; numerics).mesh, segm; numerics), o.finer)
        # A clockwise boundary is a hole: the rest of the sphere.
        @test same(mesh_intersection(mesh, as_segments(inp.segm_cw); numerics), o.hole)
        # A polygon with a hole, in longitude and latitude, on a mesh with a
        # CRS, which the intersection keeps (fmesher drops it).
        located = SphereMesh(mesh.vertices, mesh.triangles; crs = CRS(:sphere; numerics))
        polygon = Polygon(gmatrix(inp.outer), gmatrix(inp.hole); crs = CRS(:longlat_norm; numerics))
        holed = mesh_intersection(located, polygon; numerics)
        @test same(holed, o.sf) && holed.crs == located.crs
        @test same(mesh_intersection(cap, as_segments(inp.segm_cap); numerics), o.cap)
        @test mesh_intersection(cap, as_segments(inp.segm_far); numerics) === nothing
    end
    @test !only(o.sf.crs_null)   # fmesher keeps the CRS too, with the fork's fix 031
    # A Polygon without a CRS is in longitude and latitude on the mesh's sphere.
    lonlat = Polygon([-10.0 0; 30 5; 10 40])
    @test mesh_intersection(mesh, lonlat).triangles == Int.(gmatrix(o.triangle.tv))
    @test mesh_intersection(mesh, lonlat).vertices ≈ gmatrix(o.triangle.loc) atol = 1e-14
    @test_throws ArgumentError mesh_intersection(mesh, Polygon([-10.0 0; 300 95; 10 40]))
    @test_throws ArgumentError mesh_intersection(mesh, Polygon([-10.0 0; 30 5; 10 40]; crs = CRS(:longlat_norm)))
    # On a sphere of radius 6371 official fmesher fails, as its points where
    # the polygon crosses edges are on the unit sphere; with the fork's fixes
    # (034 and 038) it intersects on the mesh's sphere, and so do both modes:
    # the same region as on the unit sphere, scaled.
    @test !only(o.globe_error)
    R = 6371.0
    globe = SphereMesh(R .* mesh.vertices, mesh.triangles)
    scaled = Segments(R .* segm.loc; idx = segm.idx)
    for numerics in (INLACompat(), ExactNumerics())
        big, unit = mesh_intersection(globe, scaled; numerics), mesh_intersection(mesh, segm; numerics)
        @test nvertices(big) == nvertices(unit)
        @test mesh_area(big) ≈ R^2 * mesh_area(unit) rtol = 1e-10
    end
end

# fm_mesh_intersection with the fmesher fork's fixes (032 to 038; the
# reference build's golden, test/reference/R/fm_mesh_intersection_fixes.R):
# planar meshes at any scale of the coordinates, and spheres of other radii,
# where official fmesher never finishes or fails. INLACompat gives the
# reference build's meshes bit for bit, and ExactNumerics the same to
# rounding.
@testset "Mesh intersections at any scale (fm_mesh_intersection with the fork's fixes)" begin
    g = load_golden("fm_mesh_intersection_fixes")
    ring(n) = [1:n circshift(1:n, -1)]
    # The same vertices to rounding, and the same triangles, in any order and
    # from any corner.
    triangle_set(T) = Set(Tuple(circshift(T[t, :], 1 - argmin(T[t, :]))) for t in axes(T, 1))
    function same_mesh(m, c)
        V = gmatrix(c.loc)[:, 1:size(m.vertices, 2)]
        return triangle_set(m.triangles) == triangle_set(Int.(gmatrix(c.tv))) &&
               isapprox(m.vertices, V; rtol = 4eps(), atol = 4eps() * maximum(abs, V))
    end
    exact_mesh(m, c) = m.vertices == gmatrix(c.loc)[:, 1:size(m.vertices, 2)] && m.triangles == Int.(gmatrix(c.tv))
    base_tv = Int.(gmatrix(g.inputs.base_tv))
    for case in g.output.planar
        mesh = TriangleMesh(gmatrix(case.mesh_loc), base_tv)
        P = gmatrix(case.polygon)[:, 1:2]
        polygon = Segments(P; idx = ring(size(P, 1)), boundary = true)
        @test exact_mesh(mesh_intersection(mesh, polygon; numerics = INLACompat()), case.intersection)
        # ExactNumerics: its exact predicates may list the triangles in
        # another order (at the scale 1000).
        exact = mesh_intersection(mesh, polygon)
        @test same_mesh(exact, case.intersection)
        @test size(exact.triangles, 1) == 52
        areas = [abs(IntegratedNestedLaplaceApproximation.triangle_area(Tuple(exact.vertices[exact.triangles[t, k], :] for k in 1:3)...))
                 for t in axes(exact.triangles, 1)]
        @test sum(areas) / only(case.scale)^2 ≈ 41.58 rtol = 1e-10
        # No slivers (official fmesher leaves 4 at the unit scale: 56 triangles).
        @test minimum(areas) > 1e-6 * maximum(areas)
    end
    globe_tv = Int.(gmatrix(g.inputs.globe_tv))
    for case in g.output.sphere
        mesh = SphereMesh(gmatrix(case.mesh_loc), globe_tv)
        polygon = Segments(gmatrix(case.polygon); idx = ring(3), boundary = true)
        @test exact_mesh(mesh_intersection(mesh, polygon; numerics = INLACompat()), case.intersection)
        @test same_mesh(mesh_intersection(mesh, polygon), case.intersection)
    end
end
