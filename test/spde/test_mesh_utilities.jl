# fmesher's mesh utilities (test/reference/R/fm_mesh_utils.R): fm_subdivide,
# fm_subset, fm_components, fm_bbox, fm_centroids, fm_contains, fm_sizes and
# fm_hexagon_lattice bit for bit under INLACompat; fm_collect.

const MESH_UTILS = load_golden("fm_mesh_utils")

@testset "Mesh utilities (fmesher)" begin
    inp, o = MESH_UTILS.inputs, MESH_UTILS.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    globe = SphereMesh(gmatrix(inp.globe_loc), Int.(gmatrix(inp.globe_tv)); crs = CRS(:sphere; numerics = INLACompat()))
    ints(v) = Int.(gvec(v))
    for numerics in (INLACompat(), ExactNumerics())
        s = subdivide_mesh(mesh, 2; numerics)
        @test s.mesh.vertices == gmatrix(o.subdivide.loc)[:, 1:2] && s.mesh.triangles == Int.(gmatrix(o.subdivide.tv))
        @test s.triangle == ints(o.subdivide.bary_index) && s.bary == gmatrix(o.subdivide.bary_where)
        sub = submesh(mesh, [1, 3, 5, 6, 7, 8, 9, 10])
        @test sub.vertices == gmatrix(o.subset.loc)[:, 1:2] && sub.triangles == Int.(gmatrix(o.subset.tv))
        c = mesh_components(TriangleMesh(gmatrix(o.two.loc), Int.(gmatrix(o.two.tv))); numerics)
        @test c.vertex == ints(o.components.vertex) && c.triangle == ints(o.components.triangle)
        @test c.info.area == gvec(o.components.info.data.area) && c.info.nT == [76, 76]
        @test centroids(mesh; numerics) == gmatrix(o.centroids)[:, 1:2]
        square = Polygon(gmatrix(inp.square))
        @test mesh_contains(square, mesh; numerics) == [ints(v) for v in o.contains]
        @test mesh_contains([square], mesh; type = :vertex, numerics) == [ints(v) for v in o.contains_vertex]
        @test mesh_contains(Polygon(gmatrix(inp.ring); crs = CRS("EPSG:4326")), globe; numerics) == [ints(v) for v in o.contains_s2]
        for (sizes, r) in ((mesh_sizes(mesh; numerics), o.sizes), (mesh_sizes(mesh; method = :cpp, numerics), o.sizes_cpp))
            @test platform_equal(sizes.face, gvec(r.face)) && platform_equal(sizes.face_edge, gmatrix(r.face_edge)) &&
                  platform_equal(sizes.vertex, gvec(r.vertex))
        end
        hex = Polygon(gmatrix(inp.hex))
        @test hexagon_lattice(hex; edge_len = 0.3) == gmatrix(o.hexagon)
        @test hexagon_lattice(hex; edge_len = 0.25, align = :bbox) == gmatrix(o.hexagon_bbox)
    end
    # fmesher's segments of the subdivided and subset meshes: their boundary
    # (group 0), from its mesh generator, and no interior segments.
    function same_segments(m, loc, r)
        boundary = Segments(gmatrix(loc)[:, 1:2]; idx = Int.(gmatrix(r.bnd)), group = Int.(gvec(r.bnd_grp)))
        s = m.segments
        return s.boundary.loc == boundary.loc && s.boundary.idx == boundary.idx && s.boundary.group == boundary.group &&
               isempty(s.interior.idx) && isempty(gmatrix(r.int))
    end
    for numerics in (INLACompat(), ExactNumerics())
        @test same_segments(subdivide_mesh(mesh, 2; numerics).mesh, o.subdivide.loc, o.subdivide_segm)
        @test same_segments(submesh(mesh, [1, 3, 5, 6, 7, 8, 9, 10]; numerics), o.subset.loc, o.subset_segm)
    end
    # Aligned with the polygon's centroid, as sf's st_centroid (GEOS) gives it.
    hex = Polygon(gmatrix(inp.hex))
    @test IntegratedNestedLaplaceApproximation.polygon_centroid(hex) == Tuple(gvec(o.hex_centroid))
    @test hexagon_lattice(hex; edge_len = 0.2, align = :centroid) == gmatrix(o.hexagon_centroid)
    # A hull's boundary segments, as fmesher's fm_hexagon_lattice takes
    # fm_extensions' hulls: the region they enclose.
    hulls = nonconvex_hulls(gmatrix(inp.hex); convex = (1.0, 2.0))
    @test hexagon_lattice(hulls[2]; edge_len = 0.3) == hexagon_lattice(only(polygons(hulls[2])); edge_len = 0.3)
    @test size(hexagon_lattice(hulls[1]; edge_len = 0.3), 1) < size(hexagon_lattice(hulls[2]; edge_len = 0.3), 1)
    # The sphere: fmesher's C library atan2 and pow under INLACompat.
    s2 = subdivide_mesh(globe, 1; numerics = INLACompat())
    @test platform_equal(s2.mesh.vertices, gmatrix(o.subdivide_s2.loc)) &&
          s2.mesh.triangles == Int.(gmatrix(o.subdivide_s2.tv))
    @test subdivide_mesh(globe, 1).mesh.vertices ≈ gmatrix(o.subdivide_s2.loc) rtol = 1e-15
    @test centroids(globe; numerics = INLACompat()) == gmatrix(o.centroids_s2)
    for numerics in (INLACompat(), ExactNumerics())
        sizes, r = mesh_sizes(globe; numerics), o.sizes_s2
        rtol = numerics isa INLACompat ? platform_tol(1e-13) : 1e-15
        @test isapprox(sizes.face, gvec(r.face); rtol) && isapprox(sizes.face_edge, gmatrix(r.face_edge); rtol) &&
              isapprox(sizes.vertex, gvec(r.vertex); rtol)
    end
    @test bounding_box(mesh) == [Tuple(gvec(b)) for b in o.bbox] && bounding_box(globe) == [Tuple(gvec(b)) for b in o.bbox_s2]
    # Subdivision keeps the area; each new vertex is where its barycentric
    # coordinates in the original mesh put it.
    s = subdivide_mesh(mesh, 3)
    @test sum(mesh_sizes(s.mesh).face) ≈ sum(mesh_sizes(mesh).face)
    T = mesh.triangles
    @test all(v -> s.bary[v, :]' * mesh.vertices[T[s.triangle[v], :], :] ≈ s.mesh.vertices[v:v, :], axes(s.bary, 1))
    @test subdivide_mesh(mesh, 0).mesh === mesh
end

@testset "Collections of function spaces (fm_collect)" begin
    a = IntervalMesh([0.0, 1.0, 2.0])
    b = IntervalMesh([0.0, 0.5, 1.5, 3.0])
    c = SpaceCollection(left = a, right = b)
    @test nbasis(c) == 7
    x, index = [0.5, 1.0, 2.5, 0.2], [:left, :right, :right, :left]
    A = basis(c, x; index)
    @test A[[1, 4], 1:3] == basis(a, x[[1, 4]]) && A[[2, 3], 4:7] == basis(b, x[[2, 3]])
    @test iszero(A[[1, 4], 4:7]) && iszero(A[[2, 3], 1:3])
    @test iszero(basis(c, [1.0]; index = [3]))                       # no such space
    fem = fem_matrices(c)
    @test fem.g1 == blockdiag(fem_matrices(a).g1, fem_matrices(b).g1) && fem.cc == blockdiag(sparse(fem_matrices(a).c0), sparse(fem_matrices(b).c0))
    @test_throws ArgumentError SpaceCollection(a, TriangleMesh([0.0 0; 1 0; 0 1], [1 2 3]))
end
