# fmesher's fm_delaunay_2d (R-INLA's inla.delaunay) and grDevices' chull
# (test/reference/R/delaunay.R): R's hulls and fmesher's meshes bit for bit
# under INLACompat.

using IntegratedNestedLaplaceApproximation: FmesherRCDT, chull, chull_vertices, nvertices

# The point sets whose hulls R's floating-point line tests decide otherwise
# than exact predicates (nearly collinear points): R's under INLACompat with
# INLACompatGPL only.
const CHULL_EXACT_DIFFERS = (:near_line_1, :near_line_3, :near_line_4)
# The hexagon's points are co-circular: exact predicates split it along other
# diagonals.
const DELAUNAY_EXACT_DIFFERS = (CHULL_EXACT_DIFFERS..., :hexagon)

# A mesh's boundary segments against fmesher's mesh$segm$bnd (indices into
# the mesh's vertices): end points and groups.
# On the reference platform; elsewhere the C library's last bits can change
# the triangles of co-circular points (golden.jl).
function delaunay_same_boundary(mesh, out)
    P, s = gmatrix(out.loc), mesh.segments.boundary
    idx, grp = round.(Int, gmatrix(out.bnd.idx)), round.(Int, gvec(out.bnd.grp))
    REFERENCE_PLATFORM ||
        return close_segments(s.loc[s.idx[:, 1], :], s.loc[s.idx[:, 2], :], s.group, P[idx[:, 1], 1:size(s.loc, 2)],
                              P[idx[:, 2], 1:size(s.loc, 2)], grp)
    return size(s.idx) == size(idx) && all(s.loc[s.idx[i, j], :] == P[idx[i, j], :] for i in axes(idx, 1), j in 1:2) &&
           s.group == grp
end
delaunay_same_mesh(mesh, out) = platform_same_mesh(mesh, gmatrix(out.loc), round.(Int, gmatrix(out.tv));
                                                   segments = index_pairs(round.(Int, gmatrix(out.bnd.idx))))

function delaunay_area(mesh)
    V, T = mesh.vertices, mesh.triangles
    return sum(abs((V[T[t, 2], 1] - V[T[t, 1], 1]) * (V[T[t, 3], 2] - V[T[t, 1], 2]) -
                   (V[T[t, 3], 1] - V[T[t, 1], 1]) * (V[T[t, 2], 2] - V[T[t, 1], 2])) / 2 for t in axes(T, 1))
end

# Whether the clockwise vertices h of P are a convex hull, by exact predicates:
# every turn strictly clockwise, and no point to the left of an edge.
function is_clockwise_hull(P, h)
    turn(a, b, c) = FmesherRCDT.AdaptivePredicates.orient2(Tuple(P[a, :]), Tuple(P[b, :]), Tuple(P[c, :]))
    k = length(h)
    return all(turn(h[i], h[mod1(i + 1, k)], h[mod1(i + 2, k)]) < 0 for i in 1:k) &&
           all(turn(h[i], h[mod1(i + 1, k)], j) <= 0 for i in 1:k, j in axes(P, 1))
end

@testset "chull: R's convex hulls ($name)" for (name, case) in pairs(load_golden("delaunay").output.chull)
    P, r = gmatrix(case.points), round.(Int, gvec(case.chull))
    if name in CHULL_EXACT_DIFFERS
        TEST_GPL && @test chull(P, INLACompat()) == r
        @test is_clockwise_hull(P, chull(P)) && !is_clockwise_hull(P, r)
    else
        @test chull(P, INLACompat()) == r
        @test chull(P) == r
    end
end

@testset "chull_vertices: the C routine's order" begin
    P = gmatrix(load_golden("delaunay").inputs.sets.random)
    h = chull_vertices(P)
    @test h[end] == argmax(P[:, 1]) && length(h) == length(unique(h))
    TEST_GPL && @test chull_vertices(P, INLACompat()) == h
    @test chull_vertices(zeros(0, 2)) == Int[]
end

@testset "delaunay_2d: fm_delaunay_2d ($name)" for (name, case) in pairs(load_golden("delaunay").output.meshes)
    P, out = gmatrix(case.points), case.mesh
    mesh = delaunay_2d(P; numerics = INLACompat())
    if name in CHULL_EXACT_DIFFERS && !TEST_GPL
        @test nvertices(mesh) == round(Int, only(out.n))
    else
        @test delaunay_same_mesh(mesh, out) && delaunay_same_boundary(mesh, out)
    end
    exact = delaunay_2d(P)
    @test nvertices(exact) == round(Int, only(out.n))
    if name in DELAUNAY_EXACT_DIFFERS
        @test delaunay_area(exact) ≈ delaunay_area(mesh) rtol = 1e-12
    else
        @test platform_same_mesh(exact, mesh)
    end
end

@testset "delaunay_2d: R-INLA's inla.delaunay" begin
    g = load_golden("delaunay")
    mesh = delaunay_2d(gmatrix(g.inputs.sets.random); numerics = INLACompat())
    @test delaunay_same_mesh(mesh, g.output.inla_delaunay) && delaunay_same_boundary(mesh, g.output.inla_delaunay)
end
