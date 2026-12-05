# fmesher's mesh generator (FmesherRCDT, a port of fmesher_rcdt) against
# fmesher:::fmesher_rcdt() (test/reference/R/fmesher_rcdt.R), as built from the
# fmesher fork's branch `reference` (its fixes but 006 and 016). Under
# INLACompat the vertices, triangles, neighbours, segments with their groups
# and the input points' vertices are that build's bit for bit. Under
# ExactNumerics they are those of that build with its predicates initialised
# (exactinit run, the fork's fix 006; fmesher_rcdt_exactinit.json), which
# differ where its floating-point predicates misjudge collinear points.
# exact_predicates = true takes the fork's fix 016 as well.

using IntegratedNestedLaplaceApproximation: FmesherRCDT

const RCDT_GOLDEN = load_golden("fmesher_rcdt")
const RCDT_EXACTINIT = load_golden("fmesher_rcdt_exactinit")

rcdt_ints(m) = m === nothing ? nothing : round.(Int, gmatrix(m))
rcdt_ivec(v) = v === nothing ? Int[] : Int[Int(x) for x in v]
rcdt_option(o, k, default) = haskey(o, k) ? only(o[k]) : default

function run_rcdt(inputs, compat::Bool; kwargs...)
    o = inputs.options
    return FmesherRCDT.fmesher_rcdt(gmatrix(inputs.loc); boundary = rcdt_ints(get(inputs, :boundary, nothing)),
                                    interior = rcdt_ints(get(inputs, :interior, nothing)),
                                    boundary_grp = haskey(inputs, :boundary_grp) ? rcdt_ivec(inputs.boundary_grp) : nothing,
                                    interior_grp = haskey(inputs, :interior_grp) ? rcdt_ivec(inputs.interior_grp) : nothing,
                                    cutoff = rcdt_option(o, :cutoff, 1e-12), cet_sides = rcdt_option(o, :cet_sides, 8),
                                    cet_margin = rcdt_option(o, :cet_margin, -0.1),
                                    rcdt_min_angle = rcdt_option(o, :rcdt_min_angle, 21),
                                    rcdt_max_edge = rcdt_option(o, :rcdt_max_edge, -1.0),
                                    quality = haskey(o, :quality) ? gvec(o.quality) : nothing,
                                    rcdt_max_n0 = rcdt_option(o, :rcdt_max_n0, -1),
                                    rcdt_max_n1 = rcdt_option(o, :rcdt_max_n1, -1), compat, kwargs...)
end

rcdt_pairs(m) = (x = rcdt_ints(m); x === nothing ? zeros(Int, 0, 2) : x)

# Equal as R's numbers (the golden files drop the sign of zero), on the
# reference platform; elsewhere `rcdt_like`.
function rcdt_agrees(r, out)
    REFERENCE_PLATFORM || return rcdt_like(r, out)
    s = gmatrix(out.s)
    return size(r.s) == size(s) && all(r.s .== s) && r.tv == rcdt_ints(out.tv) && r.tt == rcdt_ints(out.tt) &&
           r.tti == rcdt_ints(out.tti) && r.idx == rcdt_ivec(out.idx) &&
           r.segm_bnd_idx == rcdt_pairs(out.segm_bnd_idx) && r.segm_bnd_grp == rcdt_ivec(out.segm_bnd_grp) &&
           r.segm_int_idx == rcdt_pairs(out.segm_int_idx) && r.segm_int_grp == rcdt_ivec(out.segm_int_grp) &&
           r.manifold == only(out.manifold)
end

# On another platform, where the C library's last bits can change the mesh
# (golden.jl): with fmesher's triangles, its vertices to rounding and the
# same neighbours, input points' vertices and segments; with others, the
# invariants of fmesher's mesh (platform_same_mesh) and its segments'
# (close_segments). fmesher's indices start at 0.
function rcdt_like(r, out)
    s, tv = gmatrix(out.s), rcdt_ints(out.tv)
    ends(P, idx) = (P[idx[:, 1] .+ 1, :], P[idx[:, 2] .+ 1, :])
    bnd, int = rcdt_pairs(out.segm_bnd_idx), rcdt_pairs(out.segm_int_idx)
    segments =
        close_segments(ends(r.s, r.segm_bnd_idx)..., r.segm_bnd_grp, ends(s, bnd)..., rcdt_ivec(out.segm_bnd_grp)) &&
        close_segments(ends(r.s, r.segm_int_idx)..., r.segm_int_grp, ends(s, int)..., rcdt_ivec(out.segm_int_grp))
    r.manifold == only(out.manifold) && segments || return false
    r.tv == tv && return close_values(r.s, s) && r.tt == rcdt_ints(out.tt) && r.tti == rcdt_ints(out.tti) &&
                         r.idx == rcdt_ivec(out.idx)
    constrained = Set(minmax(i + 1, j + 1) for (i, j) in eachrow(vcat(r.segm_bnd_idx, r.segm_int_idx)))
    return like_invariants(mesh_invariants(r.s, r.tv .+ 1; segments = constrained, all_used = false),
                           mesh_invariants(s, tv .+ 1; delaunay = false, all_used = false))
end

@testset "fmesher_rcdt: fmesher's meshes" begin
    exactinit = Dict(only(c.name) => c.output for c in RCDT_EXACTINIT.output)
    @test collect(keys(exactinit)) == ["nonconvex"]
    for c in RCDT_GOLDEN.output
        name = only(c.name)
        @testset "$name" begin
            @test rcdt_agrees(run_rcdt(c.inputs, true), c.output)
            @test rcdt_agrees(run_rcdt(c.inputs, false), get(exactinit, name, c.output))
        end
    end
end

@testset "fmesher_rcdt: refinement that cannot finish" begin
    # Where fmesher loops for ever, the port stops. Coordinates on a scale of
    # 10⁻⁴: incircle determinants below fmesher's absolute tolerance 10⁻¹⁵
    # never trigger a swap, and a triangle too big for max_edge cannot be split.
    # With exact_predicates, the mesh of fmesher with the fork's fixes 006 and
    # 016 (upstream report fmesher/016: 120 vertices; 118 at unit scale).
    pts = [0.12 0.81; 0.94 0.33; 0.48 0.27; 0.66 0.92; 0.05 0.44; 0.71 0.58; 0.29 0.06; 0.88 0.71]
    for compat in (true, false)
        @test_throws FmesherRCDT.RefinementError FmesherRCDT.fmesher_rcdt(1e-4 .* pts; rcdt_max_edge = 1.5e-5, compat)
        for scale in (1, 1e-4)
            r = FmesherRCDT.fmesher_rcdt(scale .* pts; rcdt_max_edge = 0.15 * scale, compat, exact_predicates = true)
            @test size(r.s, 1) == (scale == 1 ? 118 : 120)
        end
    end
    # Points on a 1 km grid at UTM scale, a three-sided enclosure and a 25°
    # minimum angle: an encroached boundary segment becomes one unit in the
    # last place long, and official fmesher adds copies of its end point for
    # ever. Both modes refuse to split it, as the fork's fix 017 does: the
    # 125 vertices of its reference build, and with exact_predicates the 132
    # of its branch `fixes` (upstream report fmesher/017).
    x = [587, 517, 598, 566, 542, 519, 513, 506, 563, 577, 507, 573, 597, 524, 510, 542, 544, 561, 547, 526,
         544, 593, 586, 568, 527, 563, 575, 550, 550, 559, 565, 549, 542, 565, 600, 533, 581, 586, 599, 595,
         505, 509, 567, 556, 523, 566, 550, 547, 526, 595, 575, 550, 533, 534, 572, 553, 544, 527, 521, 541]
    y = [6051, 6076, 6050, 6031, 6081, 6085, 6046, 6084, 6089, 6013, 6021, 6091, 6033, 6091, 6017, 6056, 6094,
         6086, 6060, 6006, 6075, 6073, 6063, 6027, 6047, 6047, 6011, 6040, 6031, 6055, 6083, 6088, 6061, 6030,
         6034, 6039, 6064, 6050, 6051, 6082, 6060, 6014, 6055, 6063, 6084, 6085, 6036, 6083, 6067, 6085, 6020,
         6002, 6067, 6066, 6042, 6032, 6014, 6057, 6045, 6083]
    utm = 1000.0 .* hcat(x, y)
    enclosure(; kwargs...) = FmesherRCDT.fmesher_rcdt(utm; cutoff = 2000, cet_sides = 3, cet_margin = -0.05,
                                                      rcdt_min_angle = 25, rcdt_max_edge = 2e5, kwargs...)
    # Elsewhere than on the reference platform the C library's last bits
    # change the enclosure, and so where the refinement stops (188 vertices
    # under INLACompat on Linux): there it is checked to stop.
    r = enclosure(; compat = true)
    @test REFERENCE_PLATFORM ? (size(r.s, 1), size(r.tv, 1)) == (125, 175) : size(r.s, 1) > 60
    @test size(enclosure(; compat = false).s, 1) > 60
    for compat in (true, false)
        n = size(enclosure(; compat, exact_predicates = true).s, 1)
        @test REFERENCE_PLATFORM || !compat ? n == 132 : n > 60
    end
end

# On the sphere (test/reference/R/fmesher_rcdt_sphere.R): the reference
# build's meshes bit for bit under INLACompat, and under ExactNumerics with the
# C library's elementary functions (with Julia's, the last bits of some
# coordinates differ). They include a sphere of radius 6371, which official
# fmesher meshes whole around a cap of points (it assumes radius 1), and the
# cases on which official fmesher never finishes (`hang` in their names),
# which the fork's fixes 032 and 035 finish.
@testset "fmesher_rcdt on the sphere" begin
    for c in load_golden("fmesher_rcdt_sphere").output
        name = only(c.name)
        @testset "$name" begin
            @test !haskey(c, :hangs)
            @test rcdt_agrees(run_rcdt(c.inputs, true), c.output)
            @test rcdt_agrees(run_rcdt(c.inputs, false; system_libm = true), c.output)
        end
    end
end
