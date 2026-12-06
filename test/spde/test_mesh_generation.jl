# mesh_2d and rcdt_2d: fmesher's fm_mesh_2d_inla and fm_rcdt_2d_inla
# (test/reference/R/fm_mesh_2d.R). Under INLACompat the meshes (vertices,
# triangles and segments) are fmesher's bit for bit: points, loc.domain,
# offsets, n, max.edge, min.angle, cutoff, max.n and max.n.strict, given and
# default boundaries in one or two layers, holes, several parts, interior
# lines, lattices and per-point limits, and the meshes of vignettes 05, 17
# and 18, from fmesher built with the fixes of the fork's branch `reference`.
# Under ExactNumerics they agree except where exact predicates or Julia's
# elementary functions decide otherwise. With exact_predicates = true they
# are those of fmesher built with all of the fork's fixes, including 006 and
# 016 (fm_mesh_2d_exact_predicates.json).

using IntegratedNestedLaplaceApproximation: FmesherRCDT, SphereMesh, inside_polygon, nvertices, ring_area2, segment_rings

const MESH2D_GOLDEN = load_golden("fm_mesh_2d")
# Under ExactNumerics: a 12-sided extension (Julia's sincos), a co-circular
# quadrilateral split along the other diagonal (vignette 05, a lattice), and
# the edge limits interpolated with Julia's exp and log.
const MESH2D_EXACT_DIFFERS = ("points_n", "vignette05_spdetoy", "rcdt_extend", "rcdt_lattice_points")

function edge_lengths_and_angles(mesh)
    V, T = mesh.vertices, mesh.triangles
    map(axes(T, 1)) do t
        p = [V[T[t, k], :] for k in 1:3]
        e = [p[mod1(k + 1, 3)] - p[k] for k in 1:3]
        angles = [acosd(clamp(-dot(e[k], e[mod1(k + 2, 3)]) / (norm(e[k]) * norm(e[mod1(k + 2, 3)])), -1, 1)) for k in 1:3]
        centroid = Tuple(sum(p) / 3)
        (longest = maximum(norm.(e)), smallest_angle = minimum(angles), centroid = centroid)
    end
end
mesh_area(mesh) = sum(fem_matrices(mesh).c0.diag)
# The convex hull of points (Andrew's monotone chain), counter-clockwise.
function hull_ring(P)
    pts = sort([(P[i, 1], P[i, 2]) for i in axes(P, 1)])
    cross(o, a, b) = (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1])
    function chain(ps)
        h = NTuple{2, Float64}[]
        for p in ps
            while length(h) >= 2 && cross(h[end - 1], h[end], p) <= 0
                pop!(h)
            end
            push!(h, p)
        end
        return h
    end
    lower, upper = chain(pts), chain(reverse(pts))
    return vcat(lower[1:(end - 1)], upper[1:(end - 1)])
end

golden_value(x) = x === nothing ? nothing : length(x) == 1 ? gnum(only(x)) : gvec(x)
function golden_segm(s)
    (s === nothing || !only(s.given)) && return nothing
    grp = get(s, :grp, nothing)
    return Segments(gmatrix(s.loc); idx = round.(Int, gmatrix(s.idx)), group = grp === nothing ? nothing : round.(Int, gvec(grp)),
                    boundary = only(s.is_bnd))
end
golden_points(i) = haskey(i, :loc) ? gmatrix(i.loc) : zeros(0, 2)

# A mesh's segments against fmesher's mesh$segm, whose indices point into the
# mesh's vertices (Segments keep the points they use): end points and groups,
# on the reference platform (elsewhere, golden.jl's close_segments).
function same_rcdt_segments(mesh, out)
    P = gmatrix(out.loc)
    return all(((:boundary, :bnd), (:interior, :int))) do (k, r)
        s, idx = mesh.segments[k], out[r].idx
        raw = idx === nothing || isempty(idx.data) ? zeros(Int, 0, 2) : round.(Int, gmatrix(idx))
        grp = round.(Int, gvec(something(out[r].grp, [])))
        d = size(s.loc, 2)
        REFERENCE_PLATFORM || return close_segments(s.loc[s.idx[:, 1], :], s.loc[s.idx[:, 2], :], s.group,
                                                    P[raw[:, 1], 1:d], P[raw[:, 2], 1:d], grp)
        size(s.idx) == size(raw) && all(s.loc[s.idx[i, j], :] == P[raw[i, j], :] for i in axes(raw, 1), j in 1:2) &&
            s.group == grp
    end
end
# A mesh against fmesher's (on the reference platform, its vertices and
# triangles; elsewhere, golden.jl's platform_same_mesh, with its segments).
function same_golden_mesh(mesh, out)
    idx(r) = !haskey(out, r) || out[r].idx === nothing || isempty(out[r].idx.data) ? zeros(Int, 0, 2) :
             round.(Int, gmatrix(out[r].idx))
    return platform_same_mesh(mesh, gmatrix(out.loc), round.(Int, gmatrix(out.tv));
                              segments = index_pairs(vcat(idx(:bnd), idx(:int))))
end

function golden_mesh_2d(i, numerics; exact_predicates = false)
    layers = [golden_segm(b) for b in i.boundary]
    n = golden_value(get(i, :n, nothing))
    return mesh_2d(golden_points(i); boundary = isempty(layers) ? nothing : layers, interior = golden_segm(get(i, :interior, nothing)),
                   domain = haskey(i, :loc_domain) ? gmatrix(i.loc_domain) : nothing, offset = golden_value(get(i, :offset, nothing)),
                   n = n === nothing ? nothing : round.(Int, n), max_edge = golden_value(get(i, :max_edge, nothing)),
                   min_angle = something(golden_value(get(i, :min_angle, nothing)), 21),
                   cutoff = something(golden_value(get(i, :cutoff, nothing)), 1e-12),
                   max_n = golden_value(get(i, :max_n, nothing)), max_n_strict = golden_value(get(i, :max_n_strict, nothing)),
                   exact_predicates, numerics)
end

function golden_rcdt_2d(i, numerics; exact_predicates = false)
    options(x) = (; (Symbol(replace(String(k), "." => "_")) => golden_value(v) for (k, v) in pairs(x))...)
    flag(x, default) = x === nothing ? default : x isa AbstractVector ? only(x) : options(x)
    lat = get(i, :lattice, nothing)
    return rcdt_2d(golden_points(i); boundary = golden_segm(get(i, :boundary, nothing)), interior = golden_segm(get(i, :interior, nothing)),
                   lattice = lat === nothing ? nothing : Lattice2D(gvec(lat.x), gvec(lat.y); numerics),
                   extend = flag(get(i, :extend, nothing), true), refine = flag(get(i, :refine, nothing), false),
                   cutoff = something(golden_value(get(i, :cutoff, nothing)), 1e-12),
                   quality = haskey(i, :quality) ? options(i.quality) : nothing, exact_predicates, numerics)
end

@testset "mesh_2d and rcdt_2d: fmesher's meshes" begin
    for (build, cases) in ((golden_mesh_2d, MESH2D_GOLDEN.output.mesh), (golden_rcdt_2d, MESH2D_GOLDEN.output.rcdt))
        for c in cases
            name = only(c.name)
            @testset "$name" begin
                mesh = build(c.inputs, INLACompat())
                @test same_golden_mesh(mesh, c.output)
                @test same_rcdt_segments(mesh, c.output)
                exact = build(c.inputs, ExactNumerics())
                if name in MESH2D_EXACT_DIFFERS
                    @test mesh_area(exact) ≈ mesh_area(mesh) rtol = 1e-12
                else
                    @test platform_same_mesh(exact, mesh)
                end
            end
        end
    end
end

# exact_predicates = true: fmesher built with all of the fork's fixes,
# including 006 and 016 (exact predicates, and the in-circle determinant's
# sign as the Delaunay test), bit for bit under INLACompat: the golden meshes,
# of which 18 differ from the reference build's, and points on a 1e-4 scale,
# where the reference build (and the default) cannot finish.
@testset "mesh_2d and rcdt_2d: exact_predicates" begin
    g = load_golden("fm_mesh_2d_exact_predicates")
    differ = Dict(only(c.name) => c.output for c in vcat(g.output.mesh, g.output.rcdt))
    @test length(differ) == 19
    for (build, cases, extra) in ((golden_mesh_2d, MESH2D_GOLDEN.output.mesh, g.output.mesh),
                                  (golden_rcdt_2d, MESH2D_GOLDEN.output.rcdt, g.output.rcdt))
        names = Set(only(c.name) for c in cases)
        for c in vcat(cases, filter(c -> !(only(c.name) in names), extra))
            name = only(c.name)
            @testset "$name" begin
                mesh, out = build(c.inputs, INLACompat(); exact_predicates = true), get(differ, name, c.output)
                @test same_golden_mesh(mesh, out) && same_rcdt_segments(mesh, out)
            end
        end
    end
    small = only(filter(c -> only(c.name) == "points_small_scale", g.output.mesh))
    P = gmatrix(small.inputs.loc)
    for numerics in (INLACompat(), ExactNumerics())
        err = try
            mesh_2d(P; max_edge = 0.15e-4, numerics)
        catch e
            e
        end
        @test err isa FmesherRCDT.RefinementError && occursin("exact_predicates = true", sprint(showerror, err))
    end
    # ExactNumerics: its extension polygon from Julia's sincos.
    exact = mesh_2d(P; max_edge = 0.15e-4, exact_predicates = true)
    @test nvertices(exact) == only(small.output.n)
    @test mesh_area(exact) ≈ mesh_area(golden_mesh_2d(small.inputs, INLACompat(); exact_predicates = true)) rtol = 1e-12
end

# Per-point limits after cutoff merges (the fmesher fork's fix 014): the
# second point, 1e-4 from the first, asks for edges of 0.02; merged into the
# first, its limit stays at (0, 0). Official fmesher gives it to the next
# vertex, (3, 0): 419 vertices, 5 within 0.3 of (0, 0) and 171 of (3, 0).
@testset "rcdt_2d: per-point limits after cutoff merges" begin
    loc = [0.0 0.0; 1e-4 0.0; 3.0 0.0; 0.0 3.0; 3.0 3.0]
    near(mesh, p) = count(i -> hypot(mesh.vertices[i, 1] - p[1], mesh.vertices[i, 2] - p[2]) < 0.3, axes(mesh.vertices, 1))
    build(numerics) = rcdt_2d(loc; cutoff = 1e-3, quality = (loc = [0.5, 0.02, 0.5, 0.5, 0.5],),
                              refine = (max_edge = 0.5,), extend = (offset = 0.5,), numerics)
    compat = build(INLACompat())
    @test (nvertices(compat), near(compat, (0, 0)), near(compat, (3, 0))) == (709, 204, 4)   # the reference build's
    exact = build(ExactNumerics())
    @test near(exact, (0, 0)) > 100 && near(exact, (3, 0)) < 10
end

# A number as rcdt_2d's boundary is fmesher's documented non-convex hull (on
# which fmesher itself fails, upstream report fmesher/026).
@testset "rcdt_2d: a number as the boundary" begin
    rng = Random.Xoshiro(20261201)
    points = rand(rng, 20, 2)
    for numerics in (TEST_GPL ? (INLACompat(), ExactNumerics()) : (ExactNumerics(),))
        mesh = rcdt_2d(points; boundary = 0.1, numerics)
        hull = rcdt_2d(points; boundary = nonconvex_hull(points; convex = 0.1, numerics), numerics)
        @test mesh.vertices == hull.vertices && mesh.triangles == hull.triangles
    end
end

# refine_mesh: fmesher's fm_refine (test/reference/R/fm_refine.R), of meshes
# built natively (which record their segments) or imported with their
# segments, and of a mesh imported from its vertices and triangles only.
@testset "refine_mesh: fmesher's fm_refine" begin
    g = load_golden("fm_refine")
    has_vertices(mesh, P) = issubset(Set(eachrow(P)), Set(eachrow(mesh.vertices)))
    segm(s) = Segments(gmatrix(s.loc); idx = round.(Int, gmatrix(s.idx)), boundary = only(s.is_bnd),
                       group = s.grp === nothing ? nothing : round.(Int, gvec(s.grp)))
    for c in g.output
        name = only(c.name)
        @testset "$name" begin
            i, m = c.inputs, c.inputs.mesh
            refine = haskey(i, :refine) ? (; (Symbol(replace(String(k), "." => "_")) => only(v) for (k, v) in pairs(i.refine))...) :
                     nothing
            refined(mesh; numerics = INLACompat()) = refine === nothing ? refine_mesh(mesh; numerics) : refine_mesh(mesh; refine, numerics)
            loc, tv = gmatrix(m.loc), round.(Int, gmatrix(m.tv))
            meshes = TriangleMesh[]
            if haskey(i, :build)
                b = i.build
                native = mesh_2d(gmatrix(b.loc); boundary = haskey(b, :boundary) ? segm(b.boundary) : nothing,
                                 interior = haskey(b, :interior) ? segm(b.interior) : nothing,
                                 max_edge = Tuple(gvec(b.max_edge)), numerics = INLACompat())
                @test same_golden_mesh(native, m)
                @test same_rcdt_segments(native, m)
                imported = TriangleMesh(loc, tv; segments = native.segments)
                push!(meshes, native, imported)
            else
                # Bounded by its triangles' boundary edges, as fmesher bounds it.
                imported = TriangleMesh(loc, tv)
                segments = IntegratedNestedLaplaceApproximation.triangle_segments(imported)
                @test same_rcdt_segments(TriangleMesh(loc, tv; segments), m)
                push!(meshes, imported)
            end
            for mesh in meshes
                r = refined(mesh)
                @test same_golden_mesh(r, c.output)
                @test same_rcdt_segments(r, c.output)
            end
            # ExactNumerics: the mesh's vertices and domain.
            r = refined(meshes[1]; numerics = ExactNumerics())
            @test has_vertices(r, loc)
            @test mesh_area(r) ≈ mesh_area(meshes[1]) rtol = 1e-12
        end
    end
    # A mesh in a CRS keeps it.
    utm = CRS("+proj=utm +zone=32 +datum=WGS84 +units=km +no_defs")
    mesh = mesh_2d(300 .+ 100 .* rand(Random.Xoshiro(1), 20, 2); max_edge = 40, crs = utm)
    @test refine_mesh(mesh; refine = (max_edge = 15,)).crs == utm
end

# On the sphere (test/reference/R/fm_mesh_2d_sphere.R): points on the unit
# sphere, boundaries and interior lines with points on it, globe points,
# geocentric CRSs ("sphere", and "globe" in kilometres, meshed on the unit
# sphere with lengths in radians) and fm_refine, bit for bit under INLACompat.
# Under ExactNumerics, Julia's elementary functions change the last bits of
# the coordinates and a few vertices, but not the domain.
sphere_segm(s) = (s === nothing || !only(s.given)) ? nothing :
    Segments(gmatrix(s.loc); idx = round.(Int, gmatrix(s.idx)), boundary = only(s.is_bnd),
             group = get(s, :grp, nothing) === nothing ? nothing : round.(Int, gvec(s.grp)))
sphere_crs(x, numerics) = x === nothing ? nothing :
    (s = only(x); s in ("sphere", "globe") ? CRS(Symbol(s); numerics) : CRS(s; numerics))

function golden_sphere_mesh(i, numerics)
    layers = [sphere_segm(b) for b in i.boundary]
    n = golden_value(get(i, :n, nothing))
    return mesh_2d(haskey(i, :loc) ? gmatrix(i.loc) : gmatrix(i.lonlat); boundary = isempty(layers) ? nothing : layers,
                   interior = sphere_segm(get(i, :interior, nothing)),
                   domain = haskey(i, :loc_domain) ? gmatrix(i.loc_domain) : nothing,
                   offset = golden_value(get(i, :offset, nothing)), n = n === nothing ? nothing : round.(Int, n),
                   max_edge = golden_value(get(i, :max_edge, nothing)),
                   min_angle = something(golden_value(get(i, :min_angle, nothing)), 21),
                   cutoff = something(golden_value(get(i, :cutoff, nothing)), 1e-12),
                   max_n = golden_value(get(i, :max_n, nothing)), max_n_strict = golden_value(get(i, :max_n_strict, nothing)),
                   crs = sphere_crs(get(i, :crs, nothing), numerics),
                   points_crs = sphere_crs(get(i, :points_crs, nothing), numerics), numerics)
end

function golden_sphere_rcdt(i, numerics)
    options(x) = (; (Symbol(replace(String(k), "." => "_")) => golden_value(v) for (k, v) in pairs(x))...)
    flag(x, default) = x === nothing ? default : x isa AbstractVector ? only(x) : options(x)
    return rcdt_2d(haskey(i, :loc) ? gmatrix(i.loc) : zeros(0, 3); boundary = sphere_segm(get(i, :boundary, nothing)),
                   interior = sphere_segm(get(i, :interior, nothing)),
                   globe = haskey(i, :globe) ? Int(only(i.globe)) : nothing, extend = flag(get(i, :extend, nothing), true),
                   refine = flag(get(i, :refine, nothing), false), crs = sphere_crs(get(i, :crs, nothing), numerics),
                   numerics)
end

@testset "mesh_2d, rcdt_2d and refine_mesh on the sphere" begin
    g = load_golden("fm_mesh_2d_sphere")
    same(mesh, out) = mesh isa SphereMesh && same_golden_mesh(mesh, out)
    built = Dict{String, Any}()
    for (build, cases) in ((golden_sphere_mesh, g.output.mesh), (golden_sphere_rcdt, g.output.rcdt))
        for c in cases
            name = only(c.name)
            @testset "$name" begin
                mesh = build(c.inputs, INLACompat())
                built[name] = mesh
                @test same(mesh, c.output) && same_rcdt_segments(mesh, c.output)
                @test mesh.crs == sphere_crs(get(c.inputs, :crs, nothing), INLACompat())
                exact = build(c.inputs, ExactNumerics())
                @test exact isa SphereMesh
                @test exact.radius ≈ mesh.radius rtol = 1e-12
                @test mesh_area(exact) ≈ mesh_area(mesh) rtol = 1e-12
                @test abs(nvertices(exact) - nvertices(mesh)) <= (REFERENCE_PLATFORM ? 3 : max(3, nvertices(mesh) ÷ 10))
            end
        end
    end
    c = only(g.output.refine)
    @test same(refine_mesh(built[only(c.inputs.mesh)]; refine = (max_edge = 0.08,), numerics = INLACompat()), c.output)
end

# Vignette 17's boundaries are fmesher's non-convex hulls, bit for bit with
# INLACompatGPL (R's contourLines), so its meshes are built natively too.
TEST_GPL && @testset "vignette 17's meshes from their hulls" begin
    hull(points; kwargs...) = nonconvex_hull(gmatrix(MESH2D_GOLDEN.inputs.hull_points[points]); numerics = INLACompat(), kwargs...)
    cases = Dict(only(c.name) => c.inputs for c in MESH2D_GOLDEN.output.mesh)
    same(s, g) = s.loc == g.loc[:, 1:size(s.loc, 2)] && s.idx == g.idx && s.group == g.group
    @test same(hull(:parana; convex = 0.3, concave = 0.3), golden_segm(cases["vignette17_rain"].boundary[1]))
    @test same(hull(:nwengland; convex = 0.03, concave = 0.1, resolution = 50), golden_segm(cases["vignette17_leuk"].boundary[1]))
    @test same(hull(:nwengland; convex = 0.25), golden_segm(cases["vignette17_leuk"].boundary[2]))
    @test same(hull(:parana; convex = -0.03, concave = -0.05, resolution = (100, 100)),
               golden_segm(cases["vignette17_spacetime"].boundary[1]))
end

# A mesh in a CRS (test/reference/R/fm_mesh_2d_crs.R): points and a boundary
# in longitude and latitude, meshed in UTM zone 32 (km), lengths in km.
@testset "mesh_2d with a CRS" begin
    g = load_golden("fm_mesh_2d_crs")
    i = g.inputs
    for numerics in (INLACompat(), ExactNumerics())
        ll, utm = CRS(only(i.loc_crs); numerics), CRS(only(i.crs); numerics)
        boundary = set_crs(golden_segm(i.boundary), ll)
        mesh = mesh_2d(gmatrix(i.loc); points_crs = ll, boundary, crs = utm, max_edge = Tuple(gvec(i.max_edge)),
                       cutoff = only(i.cutoff), numerics)
        @test mesh.crs == utm
        @test length_unit(mesh.crs) == length_unit(only(g.output.crs_wkt)) && "kilometre" in length_unit(mesh.crs)
        @test same_golden_mesh(mesh, g.output)
    end
    # Without points_crs the points are taken to be in the mesh's CRS.
    utm = CRS(only(i.crs))
    P = gmatrix(g.output.loc_utm)
    @test mesh_2d(P; max_edge = 30, crs = utm).vertices == mesh_2d(P; max_edge = 30).vertices
    # Without crs, the mesh takes its boundary's CRS: inputs in that CRS are
    # used as they are (fmesher transforms nothing without a crs), and those
    # in another CRS are transformed into it.
    B = Segments(gmatrix(g.output.boundary_utm))
    for numerics in (INLACompat(), ExactNumerics())
        m = mesh_2d(P; boundary = set_crs(B, utm), max_edge = 30, numerics)
        @test m.crs == utm
        @test m.vertices == mesh_2d(P; boundary = B, max_edge = 30, numerics).vertices
    end
    ll = CRS(only(i.loc_crs))
    line = [7.5 45.0; 7.8 45.3]
    m = mesh_2d(P; boundary = set_crs(B, utm), interior = Segments(line; boundary = false, crs = ll), max_edge = 30)
    @test m.crs == utm
    @test all(any(m.vertices[j, :] == p for j in axes(m.vertices, 1)) for p in eachrow(transform_crs(line, utm; from = ll)))
end

@testset "mesh_2d: refined constrained Delaunay meshes" begin
    rng = Random.Xoshiro(20261202)
    points = rand(rng, 30, 2)
    mesh = mesh_2d(points; max_edge = (0.15, 0.4), offset = (0.1, 0.3), min_angle = 21)
    @test mesh_2d(points; max_edge = (0.15, 0.4), offset = (0.1, 0.3)).vertices == mesh.vertices   # reproducible
    # The points are vertices; triangles have edges of at most max_edge and
    # angles of at least min_angle (fmesher's off-centre refinement).
    @test all(any(mesh.vertices[j, :] == points[i, :] for j in axes(mesh.vertices, 1)) for i in axes(points, 1))
    stats = edge_lengths_and_angles(mesh)
    @test all(s.longest <= 0.4 for s in stats)
    hull = hull_ring(points)
    @test all(s.longest <= 0.15 for s in stats if inside_polygon(s.centroid, hull))
    @test minimum(s.smallest_angle for s in stats) >= 21 - 1e-9
    A = basis(mesh, points)
    @test all(sum(A; dims = 2) .≈ 1)
    # A non-convex boundary, one layer: the mesh fills the polygon exactly.
    L = [0 0; 2 0; 2 1; 1 1; 1 2; 0 2]
    m2 = mesh_2d(; boundary = L, max_edge = 0.25)
    @test mesh_area(m2) ≈ 3
    @test all(s.longest <= 0.25 for s in edge_lengths_and_angles(m2))
    # Points closer than the cutoff are merged.
    close = vcat(points, points[1:4, :] .+ 1e-5)
    m3 = mesh_2d(close; max_edge = 0.3, cutoff = 1e-3)
    @test count(i -> any(m3.vertices[j, :] == close[i, :] for j in axes(m3.vertices, 1)), axes(close, 1)) == 30
    # As in fmesher, more than two layers' values are ignored, with a warning.
    @test_logs (:warn, r"num.layers=3") mesh_2d(points; max_edge = (0.1, 0.2, 0.3))
end

@testset "mesh_2d: boundaries with holes, several parts, two layers and interior lines" begin
    has_vertex(mesh, p) = any(mesh.vertices[j, 1] == p[1] && mesh.vertices[j, 2] == p[2] for j in axes(mesh.vertices, 1))
    square = [0 0; 4 0; 4 3; 0 3]
    hole = [1 1; 2 1; 2 2; 1 2]
    # One layer: a polygon's hole is a hole of the mesh, whether given as a
    # Polygon (any ring orientation) or as boundary segments.
    for b in (Polygon(square, hole), Polygon(square[end:-1:1, :], hole), Segments(Polygon(square, hole)))
        mesh = mesh_2d(; boundary = b, max_edge = 0.5)
        @test mesh_area(mesh) ≈ 11 && all(s.longest <= 0.5 for s in edge_lengths_and_angles(mesh))
    end
    # Two parts.
    parts = Segments([Polygon(square), Polygon(square .+ [6 0])])
    @test mesh_area(mesh_2d(; boundary = parts, max_edge = 0.6)) ≈ 24
    # Two layers: the inner boundary constrains the mesh, and its hole is
    # meshed as the outer layer is (as in fmesher).
    outer = [-2 -2; 6 -2; 6 5; -2 5]
    mesh = mesh_2d(; boundary = [Polygon(square, hole), outer], max_edge = (0.3, 1.0))
    @test mesh_area(mesh) ≈ 56
    stats = edge_lengths_and_angles(mesh)
    inner(p) = 0 < p[1] < 4 && 0 < p[2] < 3 && !(1 < p[1] < 2 && 1 < p[2] < 2)
    @test all(s.longest <= 0.3 for s in stats if inner(s.centroid))
    @test any(s.longest > 0.3 for s in stats if 1 < s.centroid[1] < 2 && 1 < s.centroid[2] < 2)
    @test all(has_vertex(mesh, p) for p in eachrow(vcat(square, hole)))
    # Hulls as boundaries, with a default outer extension or the second hull.
    rng = Random.Xoshiro(20261130)
    points = vcat(rand(rng, 20, 2), rand(rng, 10, 2) .* 0.5 .+ 2)
    hulls = nonconvex_hulls(points; convex = (0.2, 0.6))
    m1 = mesh_2d(points; boundary = hulls, max_edge = (0.15, 0.5))
    m2 = mesh_2d(points; boundary = hulls[1], max_edge = (0.15, 0.5), offset = (0.1, 0.4))
    @test mesh_area(m1) ≈ sum(ring_area2(r) for r in segment_rings(hulls[2])) / 2
    @test all(has_vertex(m, p) for m in (m1, m2) for p in eachrow(hulls[1].loc))
    @test all(has_vertex(m1, p) for p in eachrow(points))
    # Interior lines are followed by the triangles' edges; `domain` points
    # widen the inner domain.
    line = Polyline([0.2 0.5; 0.5 0.55; 0.8 0.5])
    m3 = mesh_2d(points; interior = line, max_edge = 0.2)
    @test all(has_vertex(m3, p) for p in eachrow(line.parts[1]))
    m4 = mesh_2d(points; domain = [-1 -1; 3 3], max_edge = 0.5)
    @test minimum(m4.vertices[:, 1]) < -1 && maximum(m4.vertices[:, 2]) > 3
    @test_throws ArgumentError mesh_2d(; boundary = [square, outer, outer], max_edge = 1)
end
