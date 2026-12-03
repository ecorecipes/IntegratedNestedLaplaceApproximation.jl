# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's triangle mesh: the TV/TT/TTi/VT graph, darts, geometry and the
# local edits (src/mesh.h, src/mesh.cc of fmesher 0.8.0.9005). Indices are
# 0-based as in fmesher. Floating-point expressions follow the reference
# build's evaluation (clang, arm64, -ffp-contract=on: a product added to or
# subtracted from something within one C++ statement is fused into one
# multiply-add), so that the vertices fmesher computes are reproduced bit for
# bit; the C library's trigonometric functions are those of `m_*` below.

const Point = NTuple{3, Float64}
const MESH_EPSILON = 1e-15

@enum MeshType::Int8 MANIFOLD = 0 PLANE = 1 SPHERE = 2

mutable struct Mesh
    type::MeshType
    sphere_radius::Float64
    use_VT::Bool
    compat::Bool                          # INLACompat: fmesher's floating-point predicates
    system_libm::Bool                     # the C library's trigonometry, exp and log
    exact_predicates::Bool                # exact predicates and in-circle sign test (fork fixes 006, 016)
    TV::Vector{Int}                       # triangle t's vertices at 3t+1:3t+3
    TT::Vector{Int}                       # TT[t][i]: the neighbour opposite vertex i, or -1
    TTi::Vector{Int}                      # TTi[t][i]: the index of t's opposite vertex in it
    VT::Vector{Vector{Tuple{Int, Int}}}   # VT[v]: (t, vi) with TV[t][vi] == v, by increasing t
    S::Vector{Point}
end

Mesh(compat::Bool, system_libm::Bool = compat, exact_predicates::Bool = false) =
    Mesh(PLANE, 1.0, true, compat, system_libm, exact_predicates, Int[], Int[], Int[], Vector{Tuple{Int, Int}}[],
         Point[])

# fmesher's floating-point predicates (it never runs exactinit): under
# INLACompat, unless exact_predicates.
@inline float_predicates(M::Mesh) = M.compat && !M.exact_predicates

@inline nT(M::Mesh) = length(M.TV) ÷ 3
@inline nV(M::Mesh) = length(M.S)
@inline tv(M::Mesh, t::Int, i::Int) = M.TV[3t + i + 1]
@inline tt(M::Mesh, t::Int, i::Int) = M.TT[3t + i + 1]
@inline tti(M::Mesh, t::Int, i::Int) = M.TTi[3t + i + 1]
@inline set_tv!(M::Mesh, t::Int, i::Int, v::Int) = (M.TV[3t + i + 1] = v)
@inline set_tt!(M::Mesh, t::Int, i::Int, v::Int) = (M.TT[3t + i + 1] = v)
@inline set_tti!(M::Mesh, t::Int, i::Int, v::Int) = (M.TTi[3t + i + 1] = v)
@inline vertex(M::Mesh, v::Int) = M.S[v + 1]

function set_triangle!(M::Mesh, t::Int, v, n, ni)
    for i in 0:2
        set_tv!(M, t, i, v[i + 1])
        set_tt!(M, t, i, n[i + 1])
        set_tti!(M, t, i, ni[i + 1])
    end
end

# Room for triangles up to t (fmesher's matrices grow on assignment).
function grow_triangles!(M::Mesh, n::Int)
    if 3n > length(M.TV)
        resize!(M.TV, 3n)
        resize!(M.TT, 3n)
        resize!(M.TTi, 3n)
    end
    return M
end

# The C library's functions under INLACompat (fmesher calls Apple's libm),
# Julia's under ExactNumerics.
m_sin(M::Mesh, x) = M.system_libm ? libm_sin(x) : sin(x)
m_sincos(M::Mesh, x) = M.system_libm ? libm_sincos(x) : sincos(x)
m_atan2(M::Mesh, y, x) = M.system_libm ? libm_atan2(y, x) : atan(y, x)
m_asin(M::Mesh, x) = M.system_libm ? libm_asin(x) : (abs(x) <= 1 ? asin(x) : NaN)
m_acos(M::Mesh, x) = M.system_libm ? libm_acos(x) : (abs(x) <= 1 ? acos(x) : NaN)
# The C library's sqrt (correctly rounded, as Julia's): NaN below zero.
c_sqrt(x::Float64) = Base.sqrt_llvm(x)
m_cos(M::Mesh, x) = M.system_libm ? libm_cos(x) : cos(x)
m_exp(M::Mesh, x) = M.system_libm ? libm_exp(x) : exp(x)
m_log(M::Mesh, x) = M.system_libm ? libm_log(x) : log(x)

# ---------------------------------------------------------------------------
# Vector arithmetic (vector.h), with the reference build's fused operations.

@inline vdiff(a::Point, b::Point) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])
@inline vsum(a::Point, b::Point) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline vscale(a::Point, s::Float64) = (a[1] * s, a[2] * s, a[3] * s)
# Vec::accum: c += a·s, fused.
@inline vaccum(c::Point, a::Point, s::Float64) = (fma(a[1], s, c[1]), fma(a[2], s, c[2]), fma(a[3], s, c[3]))
# Vec::scalar and Vec::length: res += a[i]·b[i] from 0, fused.
@inline vscalar(a::Point, b::Point) = fma(a[3], b[3], fma(a[2], b[2], fma(a[1], b[1], 0.0)))
@inline vlength(a::Point) = sqrt(vscalar(a, a))
@inline vcross(a::Point, b::Point) =
    (fma(a[2], b[3], -(a[3] * b[2])), fma(a[3], b[1], -(a[1] * b[3])), fma(a[1], b[2], -(a[2] * b[1])))
@inline vcross2(a::Point, b::Point) = fma(a[1], b[2], -(a[2] * b[1]))
# Vector3::volume: scalar(s0, cross(s1, s2)), written out and fused.
@inline vvolume(s0::Point, s1::Point, s2::Point) =
    fma(fma(s1[1], s2[2], -(s1[2] * s2[1])), s0[3],
        fma(fma(s1[2], s2[3], -(s1[3] * s2[2])), s0[1], fma(s1[3], s2[1], -(s1[1] * s2[3])) * s0[2]))

# ---------------------------------------------------------------------------
# The vertex-triangle map, the neighbours, and appending.

function add_VT!(M::Mesh, v::Int, t::Int, vi::Int)
    (M.use_VT && v < nV(M) && t < nT(M) && tv(M, t, vi) == v) || return M
    list = M.VT[v + 1]
    k = searchsortedfirst(list, (t, typemin(Int)))
    (k <= length(list) && list[k][1] == t) && return M    # std::map::emplace keeps the old entry
    insert!(list, k, (t, vi))
    return M
end

function remove_VT!(M::Mesh, v::Int, t::Int)
    (M.use_VT && v < nV(M) && t < nT(M)) || return M
    list = M.VT[v + 1]
    k = searchsortedfirst(list, (t, typemin(Int)))
    (k <= length(list) && list[k][1] == t) && deleteat!(list, k)
    return M
end

function add_VT_triangle!(M::Mesh, t::Int)
    if M.use_VT && 0 <= t < nT(M)
        for vi in 0:2
            add_VT!(M, tv(M, t, vi), t, vi)
        end
    end
    return M
end

function remove_VT_triangle!(M::Mesh, t::Int)
    if M.use_VT && 0 <= t < nT(M)
        for vi in 0:2
            remove_VT!(M, tv(M, t, vi), t)
        end
    end
    return M
end

function add_VT_triangles!(M::Mesh, t_start::Int = 0)
    if M.use_VT
        for t in t_start:(nT(M) - 1)
            add_VT_triangle!(M, t)
        end
    end
    return M
end

function reset_VT!(M::Mesh, v_start::Int = 0)
    if M.use_VT
        while length(M.VT) < nV(M)
            push!(M.VT, Tuple{Int, Int}[])
        end
        resize!(M.VT, nV(M))
        for v in v_start:(nV(M) - 1)
            empty!(M.VT[v + 1])
        end
    end
    return M
end

function rebuild_VT!(M::Mesh)
    empty!(M.VT)
    if M.use_VT
        for _ in 1:nV(M)
            push!(M.VT, Tuple{Int, Int}[])
        end
        add_VT_triangles!(M, 0)
    end
    return M
end

function use_VT!(M::Mesh, flag::Bool)
    if M.use_VT != flag
        M.use_VT = flag
        rebuild_VT!(M)
    end
    return M
end

function rebuild_TT!(M::Mesh)
    n = nT(M)
    resize!(M.TT, 3n)
    ET = Dict{Tuple{Int, Int}, Int}()
    for t in 0:(n - 1), vi in 0:2
        E0 = (tv(M, t, (vi + 1) % 3), tv(M, t, (vi + 2) % 3))
        E1 = (tv(M, t, (vi + 2) % 3), tv(M, t, (vi + 1) % 3))
        set_tt!(M, t, vi, get(ET, E1, -1))
        haskey(ET, E0) || (ET[E0] = t)
    end
    for t in 0:(n - 1), vi in 0:2
        tt(M, t, vi) >= 0 && continue
        E1 = (tv(M, t, (vi + 2) % 3), tv(M, t, (vi + 1) % 3))
        haskey(ET, E1) && set_tt!(M, t, vi, ET[E1])
    end
    return M
end

function rebuild_TTi!(M::Mesh)
    n = nT(M)
    resize!(M.TTi, 3n)
    for t in 0:(n - 1), vi in 0:2
        v = tv(M, t, vi)
        t2 = tt(M, t, (vi + 2) % 3)
        if t2 >= 0
            vi2 = 0
            while vi2 < 3 && tv(M, t2, vi2) != v
                vi2 += 1
            end
            vi2 < 3 && set_tti!(M, t, (vi + 2) % 3, (vi2 + 1) % 3)
        else
            set_tti!(M, t, (vi + 2) % 3, -1)
        end
    end
    return M
end

function S_append!(M::Mesh, s::Point)
    push!(M.S, s)
    M.use_VT && reset_VT!(M, nV(M) - 1)
    return M
end

function S_append!(M::Mesh, S::AbstractVector{Point})
    n0 = nV(M)
    append!(M.S, S)
    M.use_VT && reset_VT!(M, n0)
    return M
end

function TV_append!(M::Mesh, TV::AbstractVector{NTuple{3, Int}})
    t0 = nT(M)
    for t in TV
        push!(M.TV, t[1], t[2], t[3])
    end
    M.use_VT && add_VT_triangles!(M, t0)
    rebuild_TT!(M)
    rebuild_TTi!(M)
    return M
end

function remove_last_vertex!(M::Mesh)
    if nV(M) > 0
        pop!(M.S)
        M.use_VT && pop!(M.VT)
    end
    return M
end

# Mesh::determine_type and auto_type: a plane if every |z| < 1e-10, a sphere
# if every |s| is within the relative tolerance of |s₀|.
function auto_type!(M::Mesh, sphere_tolerance::Float64)
    if nV(M) == 0
        M.type = PLANE
        return M.type
    end
    isflat = abs(vertex(M, 0)[3]) < 1.0e-10
    radius = vlength(vertex(M, 0))
    issphere = radius > sphere_tolerance
    for i in 1:(nV(M) - 1)
        isflat = isflat && abs(vertex(M, i)[3]) < 1.0e-10
        if issphere
            issphere = abs(vlength(vertex(M, i)) / radius - 1.0) < sphere_tolerance
        end
    end
    M.type = isflat ? PLANE : issphere ? SPHERE : MANIFOLD
    M.type == SPHERE && (M.sphere_radius = vlength(vertex(M, 0)))
    return M.type
end

# ---------------------------------------------------------------------------
# Darts: a triangle, a direction (±1) and a starting vertex index. `null`
# stands for fmesher's Dart() without a mesh. Equality (`same`) and order
# (`dart_lt`, fmesher's operator<, which sorts by decreasing t, edir, vi)
# ignore it, as fmesher's do.

struct Dart
    t::Int
    edir::Int
    vi::Int
    null::Bool
end
Dart(t::Integer, edir::Integer = 1, vi::Integer = 0) = Dart(Int(t), Int(edir), Int(vi), false)
const NULLDART = Dart(0, 1, 0, true)

@inline same(a::Dart, b::Dart) = a.t == b.t && a.vi == b.vi && a.edir == b.edir
@inline dart_lt(a::Dart, b::Dart) =
    b.t < a.t || (b.t == a.t && (b.edir < a.edir || (b.edir == a.edir && b.vi < a.vi)))

@inline dv(M::Mesh, d::Dart) = d.null ? -1 : tv(M, d.t, d.vi)
@inline dvo(M::Mesh, d::Dart) = d.null ? -1 : tv(M, d.t, (d.vi + 3 + d.edir) % 3)
@inline dtadj(M::Mesh, d::Dart) = d.null ? -1 : tt(M, d.t, (d.vi + 3 - d.edir) % 3)
@inline on_boundary(M::Mesh, d::Dart) = tt(M, d.t, (d.vi + 3 - d.edir) % 3) < 0

@inline alpha0(d::Dart) = Dart(d.t, -d.edir, (d.vi + 3 + d.edir) % 3, d.null)
@inline alpha1(d::Dart) = Dart(d.t, -d.edir, d.vi, d.null)
@inline function alpha2(M::Mesh, d::Dart)
    vi = (d.vi + 3 - d.edir) % 3
    t = tt(M, d.t, vi)
    t < 0 && return d
    return Dart(t, -d.edir, (tti(M, d.t, vi) + (3 - d.edir)) % 3, d.null)
end
@inline function orbit0(M::Mesh, d::Dart)
    e = alpha2(M, alpha1(d))
    return e.t == d.t ? alpha1(e) : e
end
@inline function orbit1(M::Mesh, d::Dart)
    e = alpha2(M, d)
    return e.t != d.t ? alpha0(e) : e
end
@inline orbit2(d::Dart) = Dart(d.t, d.edir, (d.vi + 3 + d.edir) % 3, d.null)
@inline function orbit0rev(M::Mesh, d::Dart)
    e = alpha2(M, d)
    return e.t != d.t ? alpha1(e) : e
end
@inline orbit2rev(d::Dart) = Dart(d.t, d.edir, (d.vi + 3 - d.edir) % 3, d.null)

# ---------------------------------------------------------------------------
# Geometry.

function edge_length(M::Mesh, s0::Point, s1::Point)
    len = vlength(vdiff(s1, s0))
    if M.type == SPHERE
        len = 2.0 * M.sphere_radius * m_atan2(M, len, vlength(vsum(s1, s0)))
    end
    return len
end

function edge_length(M::Mesh, d::Dart)
    (d.t < 0 || d.t >= nT(M)) && return 0.0
    return edge_length(M, vertex(M, dv(M, d)), vertex(M, dvo(M, d)))
end

function triangle_area(M::Mesh, s0::Point, s1::Point, s2::Point)
    e0, e1, e2 = vdiff(s2, s1), vdiff(s0, s2), vdiff(s1, s0)
    if M.type == PLANE
        return (vcross2(e1, e2) + vcross2(e2, e0) + vcross2(e0, e1)) / 6.0
    elseif M.type == SPHERE
        R = M.sphere_radius
        costh = fma(R, R, vscalar(s0, s1)) + vscalar(s1, s2) + vscalar(s2, s0)
        sinth = vvolume(s0, s1, s2) / R
        area = (2.0 * R * R) * m_atan2(M, sinth, costh)
        area < 0 && (area = fma(4.0 * π * R, R, area))
        return area
    end
    n0 = vsum(vsum(vcross(e1, e2), vcross(e2, e0)), vcross(e0, e1))
    return vlength(n0) / 6.0
end

function triangle_vertices(M::Mesh, t::Int)
    d = Dart(t)
    v0 = dv(M, d)
    d = orbit2(d)
    v1 = dv(M, d)
    d = orbit2(d)
    return v0, v1, dv(M, d)
end

function triangle_area(M::Mesh, t::Int)
    (t < 0 || t >= nT(M)) && return 0.0
    v0, v1, v2 = triangle_vertices(M, t)
    return triangle_area(M, vertex(M, v0), vertex(M, v1), vertex(M, v2))
end

function triangle_circumcenter(M::Mesh, t::Int)
    (t < 0 || t >= nT(M)) && return (0.0, 0.0, 0.0)
    s0, s1, s2 = vertex(M, tv(M, t, 0)), vertex(M, tv(M, t, 1)), vertex(M, tv(M, t, 2))
    e0, e1, e2 = vdiff(s2, s1), vdiff(s0, s2), vdiff(s1, s0)
    if M.type == PLANE
        n0 = vsum(vsum(vcross(e1, e2), vcross(e2, e0)), vcross(e0, e1))
        scale = -4.5 / vscalar(n0, n0)
        c = vscale(s0, scale * vscalar(e0, e0) * vscalar(e1, e2))
        c = vaccum(c, s1, scale * vscalar(e1, e1) * vscalar(e2, e0))
        return vaccum(c, s2, scale * vscalar(e2, e2) * vscalar(e0, e1))
    elseif M.type == SPHERE
        c = vsum(vsum(vcross(e1, e2), vcross(e2, e0)), vcross(e0, e1))
        return vscale(c, M.sphere_radius / vlength(c))
    end
    throw(ArgumentError("circumcentres are only defined in the plane and on the sphere"))
end

function triangle_circumcircle_radius(M::Mesh, s0::Point, s1::Point, s2::Point)
    e0, e1, e2 = vdiff(s2, s1), vdiff(s0, s2), vdiff(s1, s0)
    n0 = vsum(vsum(vcross(e1, e2), vcross(e2, e0)), vcross(e0, e1))
    radius = (3.0 * vlength(e0) * vlength(e1) * vlength(e2)) / (2.0 * vlength(n0))
    if M.type == SPHERE
        radius = m_asin(M, radius / M.sphere_radius) * M.sphere_radius
    end
    return radius
end

function triangle_circumcircle_radius(M::Mesh, t::Int)
    (t < 0 || t >= nT(M)) && return -1.0
    return triangle_circumcircle_radius(M, vertex(M, tv(M, t, 0)), vertex(M, tv(M, t, 1)), vertex(M, tv(M, t, 2)))
end

# Mesh::edgeIntersection: the point c where the segment s10-s11 crosses the
# line through s00 and s01, and its fraction along s10-s11.
function edge_intersection(M::Mesh, s00::Point, s01::Point, s10::Point, s11::Point)
    e0, e1 = vdiff(s01, s00), vdiff(s11, s10)
    e00 = M.type == SPHERE ? vcross(s00, s01) : vcross((0.0, 0.0, 1.0), e0)
    e01 = vdiff(s00, s10)
    beta = vscalar(e00, e01) / vscalar(e00, e1)
    c = vaccum(s10, e1, beta)
    if M.type == SPHERE
        # On the mesh's sphere (official fmesher puts it on the unit sphere:
        # fork fix 034).
        c = vscale(c, M.sphere_radius / vlength(c))
        beta = vangle(M, s10, c) / vangle(M, s10, s11)
    end
    return c, beta
end

vangle(M::Mesh, a::Point, b::Point) = m_atan2(M, vlength(vcross(a, b)), vscalar(a, b))

# Edge lengths opposite each vertex of t.
function triangle_edge_lengths(M::Mesh, t::Int)
    d = Dart(t)
    l2 = edge_length(M, d)
    d = orbit2(d)
    l0 = edge_length(M, d)
    d = orbit2(d)
    l1 = edge_length(M, d)
    return (l0, l1, l2)
end

argmin3(len) = len[1] < len[2] ? (len[1] < len[3] ? 0 : 2) : (len[2] < len[3] ? 1 : 2)
argmax3(len) = len[1] > len[2] ? (len[1] > len[3] ? 0 : 2) : (len[2] > len[3] ? 1 : 2)

function triangle_longest_edge(M::Mesh, t::Int)
    (t < 0 || t >= nT(M)) && return 0.0
    len = triangle_edge_lengths(M, t)
    return len[argmax3(len) + 1]
end

# Mesh::edgeEncroached: positive when s is closer to the midpoint of d's
# edge than half its length.
function edge_encroached(M::Mesh, d::Dart, s::Point)
    (d.t < 0 || d.t >= nT(M)) && return -1.0
    s0, s1 = vertex(M, dv(M, d)), vertex(M, dvo(M, d))
    e = vdiff(s1, s0)
    mid = vscale(vsum(s0, s1), 0.5)
    return vlength(e) / 2.0 - vlength(vdiff(s, mid))
end

function in_left_halfspace(M::Mesh, s0::Point, s1::Point, s::Point)
    M.type == PLANE && return orient2d(float_predicates(M), s0, s1, s)
    M.type == SPHERE && return -orient3d(float_predicates(M), s0, s1, (0.0, 0.0, 0.0), s)
    throw(ArgumentError("orientation is only defined in the plane and on the sphere"))
end

in_left_halfspace(M::Mesh, d::Dart, s::Point) =
    d.null ? 0.0 : in_left_halfspace(M, vertex(M, dv(M, d)), vertex(M, dv(M, orbit2(d))), s)

function in_circumcircle(M::Mesh, d::Dart, s::Point)
    d.null && return 0.0
    v0 = dv(M, d)
    d = orbit2(d)
    v1 = dv(M, d)
    v2 = dv(M, orbit2(d))
    M.type == PLANE && return incircle(float_predicates(M), vertex(M, v0), vertex(M, v1), vertex(M, v2), s)
    M.type == SPHERE && return -orient3d(float_predicates(M), vertex(M, v0), vertex(M, v1), vertex(M, v2), s)
    return 0.0
end

# Dart::circumcircleOK. fmesher accepts an in-circle determinant up to
# MESH_EPSILON, an absolute tolerance on a quantity of the fourth degree in the
# coordinates (at a scale of 1e-4, every edge passes); with exact_predicates,
# its sign decides (fork fix 016).
function circumcircle_ok(M::Mesh, d::Dart)
    d.null && return true
    on_boundary(M, d) && return true
    tol = M.exact_predicates ? 0.0 : MESH_EPSILON
    v = dv(M, orbit2(orbit0rev(M, d)))
    in_circumcircle(M, d, vertex(M, v)) <= tol && return true
    # For symmetric robustness, check with the reverse dart as well.
    dh = orbit2rev(d)
    v = dv(M, dh)
    dh = orbit1(M, orbit2(dh))
    return in_circumcircle(M, dh, vertex(M, v)) <= tol
end

function is_swapable(M::Mesh, d::Dart)
    on_boundary(M, d) && return false
    dh = d
    s00 = vertex(M, dv(M, dh))
    dh = orbit2(dh)
    s01 = vertex(M, dv(M, dh))
    dh = orbit2(dh)
    s10 = vertex(M, dv(M, dh))
    dh = orbit2(orbit0rev(M, orbit2(dh)))
    s11 = vertex(M, dv(M, dh))
    return in_left_halfspace(M, s00, s01, s10) * in_left_halfspace(M, s00, s01, s11) < 0.0 &&
           in_left_halfspace(M, s10, s11, s00) * in_left_halfspace(M, s10, s11, s01) < 0.0
end

is_swapable_delaunay(M::Mesh, d::Dart) = !circumcircle_ok(M, d)

# Mesh::barycentric. On the sphere, a triangle of area at most 2π gives the
# gnomonic coordinates of s (the planar barycentric coordinates of its
# central projection onto the flat triangle, from volumes), which agree on
# shared edges, and -1 for a point in the opposite hemisphere; official
# fmesher takes ratios of spherical areas, which do not (fork fix 012).
# Larger triangles keep the area ratios.
function barycentric(M::Mesh, d::Dart, s::Point)
    v0 = dv(M, d)
    dh = orbit2(d)
    v1 = dv(M, dh)
    v2 = dv(M, orbit2(dh))
    S0, S1, S2 = vertex(M, v0), vertex(M, v1), vertex(M, v2)
    if M.type == SPHERE
        R2 = M.sphere_radius * M.sphere_radius
        a = triangle_area(M, d.t) / R2
        if a <= 2.0 * π
            b0, b1, b2 = vvolume(S1, S2, s), vvolume(S2, S0, s), vvolume(S0, S1, s)
            b0 + b1 + b2 <= 0.0 && return (-1.0, -1.0, -1.0)
        else
            b0, b1, b2 = triangle_area(M, S1, S2, s) / R2, triangle_area(M, S2, S0, s) / R2,
                         triangle_area(M, S0, S1, s) / R2
            b0 > a && (b0 = b0 - 4.0 * π)
            b1 > a && (b1 = b1 - 4.0 * π)
            b2 > a && (b2 = b2 - 4.0 * π)
        end
    else
        b0, b1, b2 = triangle_area(M, S1, S2, s), triangle_area(M, S2, S0, s), triangle_area(M, S0, S1, s)
    end
    r = 1.0 / (b0 + b1 + b2)
    return (b0 * r, b1 * r, b2 * r)
end

# ---------------------------------------------------------------------------
# Local edits (Mesh::swapEdge, splitEdge, splitTriangle, unlinkEdge,
# relocateTriangle, removeTriangle). fmesher always keeps TTi.

# Relink the neighbour across edge `i` of t to t.
function relink_neighbour!(M::Mesh, t::Int, i::Int, ni::Int)
    n = tt(M, t, i)
    n >= 0 && set_tti!(M, n, tti(M, t, i), ni)
    return nothing
end
function relink_neighbour_tt!(M::Mesh, t::Int, i::Int)
    n = tt(M, t, i)
    n >= 0 && set_tt!(M, n, tti(M, t, i), t)
    return nothing
end

function swap_edge!(M::Mesh, d::Dart)
    dh = d.edir < 0 ? alpha1(d) : d
    t0 = dh.t
    vi = dh.vi
    v_0, tt_0, tti_0 = tv(M, t0, vi), tt(M, t0, vi), tti(M, t0, vi)
    dh = orbit2(dh)
    vi = dh.vi
    v_1, tt_1, tti_1 = tv(M, t0, vi), tt(M, t0, vi), tti(M, t0, vi)
    dh = orbit2(dh)
    v_2 = tv(M, t0, dh.vi)
    dh = orbit0(M, orbit2rev(dh))
    t1 = dh.t
    t0 == t1 && return d        # a boundary edge
    if M.use_VT
        remove_VT_triangle!(M, t0)
        remove_VT_triangle!(M, t1)
    end
    vi = dh.vi
    tt_2, tti_2 = tt(M, t1, vi), tti(M, t1, vi)
    dh = orbit2(dh)
    vi = dh.vi
    tt_3, tti_3 = tt(M, t1, vi), tti(M, t1, vi)
    dh = orbit2(dh)
    v_3 = tv(M, t1, dh.vi)
    set_triangle!(M, t0, (v_0, v_3, v_2), (t1, tt_1, tt_2), (0, tti_1, tti_2))
    set_triangle!(M, t1, (v_1, v_2, v_3), (t0, tt_3, tt_0), (0, tti_3, tti_0))
    relink_neighbour!(M, t0, 1, 1)
    relink_neighbour!(M, t0, 2, 2)
    relink_neighbour!(M, t1, 1, 1)
    relink_neighbour!(M, t1, 2, 2)
    relink_neighbour_tt!(M, t0, 1)
    relink_neighbour_tt!(M, t0, 2)
    relink_neighbour_tt!(M, t1, 1)
    relink_neighbour_tt!(M, t1, 2)
    if M.use_VT
        add_VT_triangle!(M, t1)
        add_VT_triangle!(M, t0)
    end
    return Dart(t0, 1, 1)
end

function split_edge!(M::Mesh, d::Dart, v::Int)
    dh = d.edir < 0 ? alpha0(d) : d
    t0 = dh.t
    M.use_VT && remove_VT_triangle!(M, t0)
    vi = dh.vi
    v0, tt_1, tti_1 = tv(M, t0, vi), tt(M, t0, vi), tti(M, t0, vi)
    dh = orbit2(dh)
    vi = dh.vi
    v2, tt_0, tti_0 = tv(M, t0, vi), tt(M, t0, vi), tti(M, t0, vi)
    dh = orbit2(dh)
    v1 = tv(M, t0, dh.vi)
    dh = orbit2(dh)
    boundary = on_boundary(M, dh)
    if !boundary
        dh = orbit1(M, dh)
        t1 = dh.t
        M.use_VT && remove_VT_triangle!(M, t1)
        vi = dh.vi
        tt_3, tti_3 = tt(M, t1, vi), tti(M, t1, vi)
        dh = orbit2(dh)
        vi = dh.vi
        tt_2, tti_2 = tt(M, t1, vi), tti(M, t1, vi)
        dh = orbit2(dh)
        v3 = tv(M, t1, dh.vi)
        t2, t3 = nT(M), nT(M) + 1
        grow_triangles!(M, nT(M) + 2)
    else
        v3, tt_2, tt_3, tti_2, tti_3 = -1, -1, -1, -1, -1
        t1 = nT(M)
        t2 = t3 = -1
        grow_triangles!(M, nT(M) + 1)
    end
    set_triangle!(M, t0, (v, v1, v0), (tt_0, t3, t1), (tti_0, 2, 1))
    set_triangle!(M, t1, (v, v2, v1), (tt_1, t0, t2), (tti_1, 2, 1))
    if !boundary
        set_triangle!(M, t2, (v, v3, v2), (tt_2, t1, t3), (tti_2, 2, 1))
        set_triangle!(M, t3, (v, v0, v3), (tt_3, t2, t0), (tti_3, 2, 1))
    end
    relink_neighbour!(M, t0, 0, 0)
    relink_neighbour!(M, t1, 0, 0)
    relink_neighbour_tt!(M, t0, 0)
    relink_neighbour_tt!(M, t1, 0)
    if !boundary
        relink_neighbour!(M, t2, 0, 0)
        relink_neighbour!(M, t3, 0, 0)
        relink_neighbour_tt!(M, t2, 0)
        relink_neighbour_tt!(M, t3, 0)
    end
    if M.use_VT
        if !boundary
            add_VT_triangle!(M, t3)
            add_VT_triangle!(M, t2)
        end
        add_VT_triangle!(M, t1)
        add_VT_triangle!(M, t0)
    end
    return Dart(t1, 1, 0)
end

function split_triangle!(M::Mesh, d::Dart, v::Int)
    dh = d.edir < 0 ? alpha1(d) : d
    t = dh.t
    M.use_VT && remove_VT_triangle!(M, t)
    vi = dh.vi
    v0, tt_1, tti_1 = tv(M, t, vi), tt(M, t, vi), tti(M, t, vi)
    dh = orbit2(dh)
    vi = dh.vi
    v1, tt_2, tti_2 = tv(M, t, vi), tt(M, t, vi), tti(M, t, vi)
    dh = orbit2(dh)
    vi = dh.vi
    v2, tt_0, tti_0 = tv(M, t, vi), tt(M, t, vi), tti(M, t, vi)
    t0, t1, t2 = t, nT(M), nT(M) + 1
    grow_triangles!(M, nT(M) + 2)
    set_triangle!(M, t0, (v, v0, v1), (tt_0, t1, t2), (tti_0, 2, 1))
    set_triangle!(M, t1, (v, v1, v2), (tt_1, t2, t0), (tti_1, 2, 1))
    set_triangle!(M, t2, (v, v2, v0), (tt_2, t0, t1), (tti_2, 2, 1))
    relink_neighbour!(M, t0, 0, 0)
    relink_neighbour!(M, t1, 0, 0)
    relink_neighbour!(M, t2, 0, 0)
    relink_neighbour_tt!(M, t0, 0)
    relink_neighbour_tt!(M, t1, 0)
    relink_neighbour_tt!(M, t2, 0)
    if M.use_VT
        add_VT_triangle!(M, t2)
        add_VT_triangle!(M, t1)
        add_VT_triangle!(M, t0)
    end
    return Dart(t0, 1, 0)
end

function unlink_edge!(M::Mesh, d::Dart)
    if !on_boundary(M, d)
        dh = orbit2(orbit0rev(M, d))
        set_tt!(M, dh.t, dh.vi, -1)
        set_tti!(M, dh.t, dh.vi, -1)
    end
    dh = orbit2rev(d)
    set_tt!(M, dh.t, dh.vi, -1)
    set_tti!(M, dh.t, dh.vi, -1)
    return M
end

function unlink_triangle!(M::Mesh, t::Int)
    dh = Dart(t)
    unlink_edge!(M, dh)
    dh = orbit2(dh)
    unlink_edge!(M, dh)
    dh = orbit2(dh)
    unlink_edge!(M, dh)
    M.use_VT && remove_VT_triangle!(M, t)
    return M
end

function relocate_triangle!(M::Mesh, t_source::Int, t_target::Int)
    t_target == t_source && return M
    M.use_VT && remove_VT_triangle!(M, t_source)
    for i in 0:2
        set_tv!(M, t_target, i, tv(M, t_source, i))
        set_tt!(M, t_target, i, tt(M, t_source, i))
    end
    M.use_VT && add_VT_triangle!(M, t_target)
    for i in 0:2
        set_tti!(M, t_target, i, tti(M, t_source, i))
    end
    for vi in 0:2
        dh = Dart(t_target, 1, vi)
        if !on_boundary(M, dh)
            dh = orbit2(orbit0rev(M, dh))
            set_tt!(M, dh.t, dh.vi, t_target)
        end
    end
    return M
end

function remove_triangle!(M::Mesh, t::Int)
    (t < 0 || t >= nT(M)) && return -1
    unlink_triangle!(M, t)
    relocate_triangle!(M, nT(M) - 1, t)
    n = nT(M) - 1
    resize!(M.TV, 3n)
    resize!(M.TT, 3n)
    resize!(M.TTi, 3n)
    return n
end

# ---------------------------------------------------------------------------
# Walking through the mesh (Mesh::find_path_direction, trace_path,
# locate_point, locate_vertex).

function find_path_direction(M::Mesh, d0::Dart, s1::Point, v1::Int)
    d0.null && return NULLDART
    d = d0
    v0 = dv(M, d)
    dv(M, d) == v1 && return d
    d = orbit0rev(M, d)
    steps = 0
    while !same(d, d0) && !on_boundary(M, d)
        (steps += 1) > 6 * nT(M) && throw(cycling_orbit(M))
        d = orbit0rev(M, d)
    end
    d00 = d
    d = orbit2(d)
    dv(M, d) == v1 && return d
    s0 = vertex(M, v0)
    onleft0 = in_left_halfspace(M, s0, s1, vertex(M, dv(M, d))) >= -MESH_EPSILON
    onleft2 = in_left_halfspace(M, d, s1) >= -MESH_EPSILON
    d = orbit2(d)
    dv(M, d) == v1 && return d
    onleft1 = in_left_halfspace(M, s0, s1, vertex(M, dv(M, d))) >= -MESH_EPSILON
    steps = 0
    while !(!onleft0 && onleft1) && !on_boundary(M, d)
        (steps += 1) > 6 * nT(M) && throw(cycling_orbit(M))
        d = orbit0rev(M, d)
        if dv(M, d) == dvo(M, d00)
            return onleft2 ? d : NULLDART
        end
        onleft0 = onleft1
        onleft2 = onleft2 && in_left_halfspace(M, d, s1) >= -MESH_EPSILON
        d = orbit2(d)
        onleft1 = in_left_halfspace(M, s0, s1, vertex(M, dv(M, d))) >= -MESH_EPSILON
        dv(M, d) == v1 && return d
    end
    (!onleft0 && onleft1) && return orbit2rev(d)
    return NULLDART
end

function trace_path(M::Mesh, d0::Dart, s1::Point, v1::Int, trace::Union{Nothing, Vector{Dart}} = nothing)
    d0.null && throw(ArgumentError("trace_path needs a starting dart"))
    dh = Dart(d0.t, 1, d0.vi)
    v0 = dv(M, dh)
    v1 >= nV(M) && return (dh, NULLDART)
    d = find_path_direction(M, dh, s1, v1)
    d.null && return (dh, dh)
    dstart = d
    for _ in 1:3
        dv(M, dstart) == dv(M, d0) && break
        dstart = orbit2rev(dstart)
    end
    dv(M, dstart) == dv(M, d0) || throw(cycling_orbit(M))
    (dv(M, d) == v1 || in_left_halfspace(M, d, s1) >= -MESH_EPSILON) && return (dstart, d)
    s0 = vertex(M, v0)
    steps = 0
    while !on_boundary(M, d)
        # A walk that takes more steps than there are darts repeats one, and
        # then cycles for ever (fmesher hangs there).
        (steps += 1) > 6 * nT(M) &&
            throw(RefinementError("locating a point, the walk through the triangulation cycles (the " *
                                  "triangulation is inconsistent), and fmesher would walk for ever"))
        trace === nothing || push!(trace, d)
        d = orbit2rev(orbit1(M, d))
        dv(M, d) == v1 && return (dstart, d)
        found = in_left_halfspace(M, d, s1) >= -MESH_EPSILON
        other = in_left_halfspace(M, s0, s1, vertex(M, dv(M, d))) > 0.0
        d = orbit2rev(d)
        (found && in_left_halfspace(M, d, s1) >= -MESH_EPSILON) && return (dstart, d)
        other || (d = orbit2(d))
    end
    return (dstart, NULLDART)
end

# Turning round a vertex that never returns to its start (an inconsistent
# triangulation), where fmesher turns for ever.
cycling_orbit(M::Mesh) =
    RefinementError("walking round a vertex of the triangulation does not return to the start (the " *
                    "triangulation is inconsistent), and fmesher would walk for ever")

# The largest absolute coordinate of the vertices.
coordinate_size(M::Mesh) = maximum((maximum(abs, s) for s in M.S); init = 0.0)

function locate_point(M::Mesh, d0::Dart, s::Point, v::Int = -1)
    dh = d0.null ? Dart(0) : Dart(d0.t, 1, d0.vi)
    return trace_path(M, dh, s, v)[2]
end

function locate_vertex(M::Mesh, d0::Dart, v::Int)
    (v < 0 || v >= nV(M)) && return NULLDART
    if M.use_VT
        isempty(M.VT[v + 1]) && return NULLDART
        t, vi = M.VT[v + 1][1]
        return Dart(t, 1, vi)
    end
    dh = d0.null ? Dart(0) : Dart(d0.t, 1, d0.vi)
    dh = trace_path(M, dh, vertex(M, v), v)[2]
    return dv(M, dh) != v ? NULLDART : dh
end
