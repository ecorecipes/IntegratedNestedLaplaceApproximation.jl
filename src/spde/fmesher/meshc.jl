# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's constrained and refined Delaunay triangulation (src/meshc.h,
# src/meshc.cc of fmesher 0.8.0.9005): convex enclosures (CET), Delaunay
# insertion (DT), constraint segments (CDT), refinement by Steiner points
# (RCDT) and the removal of the exterior. The ordered containers keep fmesher's
# orders: std::map<Dart, ·> by fmesher's Dart::operator< (decreasing t, edir,
# vi), the quality sets by (value, dart), std::set<int> by increasing index.

const M_PI = Float64(π)

const STATE_NOT = 0
const STATE_CET = 1
const STATE_DT = 2
const STATE_CDT = 3
const STATE_RCDT = 4

struct DartOrdering <: Base.Order.Ordering end
Base.Order.lt(::DartOrdering, a::Dart, b::Dart) = dart_lt(a, b)

struct QualityOrdering <: Base.Order.Ordering end
Base.Order.lt(::QualityOrdering, a::Tuple{Float64, Dart}, b::Tuple{Float64, Dart}) =
    a[1] < b[1] || (a[1] == b[1] && dart_lt(a[2], b[2]))

const QualitySet = SortedSet{Tuple{Float64, Dart}, QualityOrdering}
quality_set() = QualitySet(QualityOrdering())

# A dart as a container key: without the null flag.
key(d::Dart) = Dart(d.t, d.edir, d.vi, false)

# The queues (MCQ): darts mapped to a quality, and the set of those with
# positive quality. As in fmesher, inserting a present dart keeps its stored
# quality but still adds the new (quality, dart) pair to the set.
abstract type MCQ end

# Skinny or big triangles (MCQtri), keyed by Dart(t).
mutable struct MCQTri <: MCQ
    big::Bool
    darts::Dict{Dart, Float64}
    quality::QualitySet
    quality_limit::Float64
    quality_limits::Union{Nothing, Vector{Float64}}
end
MCQTri(big::Bool, limit::Float64) = MCQTri(big, Dict{Dart, Float64}(), quality_set(), limit, nothing)

# Boundary or interior segments (MCQsegm), with group metadata.
mutable struct MCQSegm <: MCQ
    darts::SortedDict{Dart, Float64, DartOrdering}
    quality::QualitySet
    meta::Dict{Dart, Int}
end
MCQSegm() = MCQSegm(SortedDict{Dart, Float64, DartOrdering}(DartOrdering()), quality_set(), Dict{Dart, Int}())

# Swappable edges for the local optimisation procedure (MCQswapableD).
mutable struct MCQSwap <: MCQ
    darts::Dict{Dart, Float64}
    quality::QualitySet
end
MCQSwap() = MCQSwap(Dict{Dart, Float64}(), quality_set())

only_quality(::MCQTri) = true
only_quality(::MCQ) = false

mcq_found(q::MCQ, d::Dart) = haskey(q.darts, key(d))
function mcq_foundQ(q::MCQ, d::Dart)
    k = key(d)
    haskey(q.darts, k) || return false
    return (q.darts[k], k) in q.quality
end
mcq_top(q::MCQ) = isempty(q.quality) ? NULLDART : last(q.quality)[2]
mcq_clear!(q::MCQ) = (empty!(q.darts); empty!(q.quality); q)

function mcq_insert!(MC, q::MCQ, d::Dart)
    k = key(d)
    value = calcQ(MC, q, k)
    if value > 0.0
        haskey(q.darts, k) || (q.darts[k] = value)
        push!(q.quality, (value, k))
    elseif !only_quality(q)
        haskey(q.darts, k) || (q.darts[k] = value)
    end
    return nothing
end

function mcq_erase!(q::MCQ, d::Dart)
    k = key(d)
    if haskey(q.darts, k)
        value = q.darts[k]
        delete!(q.darts, k)
        delete!(q.quality, (value, k))
    end
    return nothing
end

# MCQ::eraseQ (fork fix 017): drop a dart from the quality set but keep it
# queued (a segment stays a constraint); a stale pair of the same dart at the
# top of the set would be picked again, so it goes too.
function mcq_eraseQ!(q::MCQ, d::Dart)
    k = key(d)
    haskey(q.darts, k) && delete!(q.quality, (q.darts[k], k))
    while !isempty(q.quality) && last(q.quality)[2] == k
        delete!(q.quality, last(q.quality))
    end
    return nothing
end

# MCQtri works on Dart(t).
tri_insert!(MC, q::MCQTri, d::Dart) = mcq_insert!(MC, q, Dart(d.t))
tri_erase!(q::MCQTri, d::Dart) = mcq_erase!(q, Dart(d.t))

function set_quality_limits!(q::MCQTri, limit::Float64, limits, nv::Int)
    q.quality_limit = limit
    if limits === nothing
        q.quality_limits = nothing
    else
        ql = Vector{Float64}(undef, nv)
        for v in 1:nv
            ql[v] = v <= length(limits) ? limits[v] : limit
        end
        q.quality_limits = ql
    end
    return q
end

function set_quality_limit!(q::MCQTri, v::Int, limit::Float64)
    ql = q.quality_limits
    length(ql) <= v && resize!(ql, v + 1)
    ql[v + 1] = limit
    return q
end

quality_limit(q::MCQTri, v::Int) = q.quality_limits === nothing ? q.quality_limit : q.quality_limits[v + 1]

function triangle_quality_limit(M::Mesh, q::MCQTri, t::Int)
    ql = q.quality_limits
    ql === nothing && return q.quality_limit
    lim = ql[tv(M, t, 0) + 1]
    lim > ql[tv(M, t, 1) + 1] && (lim = ql[tv(M, t, 1) + 1])
    lim > ql[tv(M, t, 2) + 1] && (lim = ql[tv(M, t, 2) + 1])
    return lim
end

# ---------------------------------------------------------------------------

mutable struct MeshC
    M::Mesh
    constr_boundary::Vector{NTuple{3, Int}}   # (v0, v1, group)
    constr_interior::Vector{NTuple{3, Int}}
    boundary::MCQSegm
    interior::MCQSegm
    skinny::MCQTri
    big::MCQTri
    max_n0::Int
    max_n1::Int
    state::Int
    is_pruned::Bool
    offcenter::Bool                            # Option_offcenter_steiner
    last_steiner::Tuple{Dart, Point}            # the last Steiner point inserted, and its triangle
    repeated_steiner::Int
    crossings::Int                              # crossing points added while inserting a constraint segment
    crossing_limit::Int                         # the constraint segments it could cross
end

MeshC(M::Mesh) = MeshC(M, NTuple{3, Int}[], NTuple{3, Int}[], MCQSegm(), MCQSegm(),
                       MCQTri(false, 1.42), MCQTri(true, 1.0), -1, -1,
                       nT(M) > 0 ? STATE_CET : STATE_NOT, false, false, (NULLDART, (NaN, NaN, NaN)), 0, 0, 0)

"""
    RefinementError(msg)

fmesher's mesh generator cannot finish: where fmesher would loop for ever
(refining, inserting constraint segments or walking through an inconsistent
triangulation), the port stops with this error, in either numerics mode.
The message names the case. With the fixes of the fmesher fork that the port
follows, the one known cause is planar coordinates on a small scale (around
1e-4 or less), where fmesher's Delaunay test accepts every edge, so that a
big triangle cannot be split: use `exact_predicates = true`, or rescale the
coordinates.
"""
struct RefinementError <: Exception
    msg::String
end
Base.showerror(io::IO, e::RefinementError) = print(io, "RefinementError: ", e.msg)

calcQ(MC::MeshC, q::MCQTri, d::Dart) =
    (q.big ? big_quality(MC, d.t) : skinny_quality(MC, d.t)) - triangle_quality_limit(MC.M, q, d.t)

function calcQ(MC::MeshC, ::MCQSegm, d::Dart)
    quality = encroached_quality(MC, d)
    dh = orbit1(MC.M, d)
    if d.t != dh.t
        quality1 = encroached_quality(MC, dh)
        quality1 > quality && (quality = quality1)
    end
    return quality - 10 * MESH_EPSILON
end

calcQ(MC::MeshC, ::MCQSwap, d::Dart) = is_swapable_delaunay(MC.M, d) ? 1.0 : -1.0

# MCQsegm.
function segm(MC::MeshC, q::MCQSegm, d::Dart)
    mcq_found(q, d) && return true
    dh = orbit1(MC.M, d)
    return dh.t != d.t && mcq_found(q, dh)
end

function segm_insert!(MC::MeshC, q::MCQSegm, d::Dart, meta::Int)
    mcq_insert!(MC, q, d)
    k = key(d)
    haskey(q.meta, k) || (q.meta[k] = meta)
    return nothing
end

function segm_erase!(q::MCQSegm, d::Dart)
    k = key(d)
    meta = 0
    if haskey(q.meta, k)
        meta = q.meta[k]
        delete!(q.meta, k)
    end
    mcq_erase!(q, k)
    return meta
end

function segm_update!(MC::MeshC, q::MCQSegm, d::Dart)
    mcq_found(q, d) && segm_insert!(MC, q, d, segm_erase!(q, d))
    dh = orbit1(MC.M, d)
    (dh.t != d.t && mcq_found(q, dh)) && segm_insert!(MC, q, dh, segm_erase!(q, dh))
    return nothing
end

segm_meta(q::MCQSegm, d::Dart) = isempty(q.darts) ? 0 : q.meta[key(d)]
segm_clear!(q::MCQSegm) = (empty!(q.meta); mcq_clear!(q))

# MCQswapable: darts are bidirectional.
function swap_found(MC::MeshC, q::MCQSwap, d::Dart)
    mcq_found(q, d) && return true
    dh = orbit1(MC.M, d)
    return dh.t != d.t && mcq_found(q, dh)
end
function swap_foundQ(MC::MeshC, q::MCQSwap, d::Dart)
    mcq_foundQ(q, d) && return true
    dh = orbit1(MC.M, d)
    return dh.t != d.t && mcq_foundQ(q, dh)
end
function swap_insert!(MC::MeshC, q::MCQSwap, d::Dart)
    swap_found(MC, q, d) && return nothing
    return mcq_insert!(MC, q, d)
end
function swap_erase!(MC::MeshC, q::MCQSwap, d::Dart)
    mcq_erase!(q, d)
    dh = orbit1(MC.M, d)
    dh.t != d.t && mcq_erase!(q, dh)
    return nothing
end
function swap_swapable(MC::MeshC, q::MCQSwap, d::Dart)
    swap_foundQ(MC, q, d) && return true
    dh = orbit1(MC.M, d)
    return dh.t != d.t && swap_foundQ(MC, q, dh)
end

# ---------------------------------------------------------------------------
# Qualities.

function encroached_quality(MC::MeshC, d::Dart)
    M = MC.M
    (d.t < 0 || d.t >= nT(M)) && return -1.0
    return edge_encroached(M, d, vertex(M, dv(M, orbit2rev(d))))
end

function skinny_quality(MC::MeshC, t::Int)
    M = MC.M
    (t < 0 || t >= nT(M)) && return 0.0
    len = triangle_edge_lengths(M, t)
    argmin = argmin3(len)
    if MC.state >= STATE_CDT
        dh = Dart(t, 1, (argmin + 2) % 3)
        ok = !segm(MC, MC.boundary, dh) && !segm(MC, MC.interior, dh)
        if !ok
            dh = orbit2(dh)
            ok = !segm(MC, MC.boundary, dh) && !segm(MC, MC.interior, dh)
        end
    else
        ok = !(tt(M, t, (argmin + 1) % 3) < 0 && tt(M, t, (argmin + 2) % 3) < 0)
    end
    return ok ? triangle_circumcircle_radius(M, t) / len[argmin + 1] : 0.0
end

big_quality(MC::MeshC, t::Int) = triangle_longest_edge(MC.M, t)

is_segment(MC::MeshC, d::Dart) =
    MC.state >= STATE_CDT && (segm(MC, MC.boundary, d) || segm(MC, MC.interior, d))

# ---------------------------------------------------------------------------
# Local edits that keep the segment and quality queues up to date.

function add_vertex!(MC::MeshC, s::Point)
    n0 = nV(MC.M)
    S_append!(MC.M, s)
    if MC.state >= STATE_RCDT && MC.big.quality_limits !== nothing
        set_quality_limit!(MC.big, n0, MC.big.quality_limit)
    end
    return nV(MC.M) - 1
end

# The segment flags and groups of an edge, removed from the queues.
function collect_segment!(MC::MeshC, d::Dart)
    b = mcq_found(MC.boundary, d)
    mb = b ? segm_erase!(MC.boundary, d) : 0
    i = mcq_found(MC.interior, d)
    mi = i ? segm_erase!(MC.interior, d) : 0
    return (b, mb, i, mi)
end

function restore_segment!(MC::MeshC, d::Dart, info)
    b, mb, i, mi = info
    segm_update!(MC, MC.boundary, d)
    b && segm_insert!(MC, MC.boundary, d, mb)
    segm_update!(MC, MC.interior, d)
    i && segm_insert!(MC, MC.interior, d, mi)
    return nothing
end

function quality_erase!(MC::MeshC, d::Dart)
    tri_erase!(MC.skinny, d)
    tri_erase!(MC.big, d)
end
function quality_insert!(MC::MeshC, d::Dart)
    tri_insert!(MC, MC.skinny, d)
    tri_insert!(MC, MC.big, d)
end

# MeshC::swapEdge(d, swapable).
function swap_edge!(MC::MeshC, d::Dart, swapable::MCQSwap)
    M = MC.M
    swap_swapable(MC, swapable, d) || return d
    dh = d
    swap_erase!(MC, swapable, dh)
    dh = orbit2rev(dh)
    (e1 = swap_found(MC, swapable, dh)) && swap_erase!(MC, swapable, dh)
    dh = orbit2rev(dh)
    (e2 = swap_found(MC, swapable, dh)) && swap_erase!(MC, swapable, dh)
    dh = orbit2rev(orbit0(M, dh))
    (e3 = swap_found(MC, swapable, dh)) && swap_erase!(MC, swapable, dh)
    dh = orbit2rev(dh)
    (e0 = swap_found(MC, swapable, dh)) && swap_erase!(MC, swapable, dh)
    dnew = swap_edge!(MC, d)
    same(dh, dnew) && return dnew
    dh = dnew
    swap_insert!(MC, swapable, dh)
    dh = orbit2(dh)
    e1 && swap_insert!(MC, swapable, dh)
    dh = orbit2(dh)
    e0 && swap_insert!(MC, swapable, dh)
    dh = orbit0rev(M, orbit2(dh))
    e3 && swap_insert!(MC, swapable, dh)
    dh = orbit2(dh)
    e2 && swap_insert!(MC, swapable, dh)
    return dnew
end

# MeshC::swapEdge(d).
function swap_edge!(MC::MeshC, d::Dart)
    M = MC.M
    MC.state < STATE_CDT && return swap_edge!(M, d)
    (segm(MC, MC.boundary, d) || segm(MC, MC.interior, d)) && return d
    dh = orbit2rev(d)
    s1 = collect_segment!(MC, dh)
    dh = orbit2rev(dh)
    s2 = collect_segment!(MC, dh)
    dh = orbit2rev(orbit0(M, dh))
    s3 = collect_segment!(MC, dh)
    dh = orbit2rev(dh)
    s0 = collect_segment!(MC, dh)
    if MC.state >= STATE_RCDT
        quality_erase!(MC, d)
        quality_erase!(MC, orbit1(M, d))
    end
    dnew = swap_edge!(M, d)
    dh = orbit2(dnew)
    restore_segment!(MC, dh, s1)
    dh = orbit2(dh)
    restore_segment!(MC, dh, s0)
    dh = orbit0rev(M, orbit2(dh))
    restore_segment!(MC, dh, s3)
    dh = orbit2(dh)
    restore_segment!(MC, dh, s2)
    if MC.state >= STATE_RCDT
        quality_insert!(MC, dnew)
        quality_insert!(MC, orbit1(M, dnew))
    end
    return dnew
end

function split_edge!(MC::MeshC, d::Dart, v::Int)
    M = MC.M
    MC.state < STATE_CDT && return split_edge!(M, d, v)
    info = fill((false, 0, false, 0), 6)
    dh = d
    for i in 1:3
        info[i] = collect_segment!(MC, dh)
        dh = orbit2(dh)
    end
    if !on_boundary(M, dh)
        dh = orbit1(M, dh)
        for i in 4:6
            info[i] = collect_segment!(MC, dh)
            dh = orbit2(dh)
        end
    end
    if MC.state >= STATE_RCDT
        quality_erase!(MC, d)
        on_boundary(M, d) || quality_erase!(MC, orbit1(M, d))
    end
    dnew = split_edge!(M, d, v)
    dh = dnew
    restore_segment!(MC, dh, info[1])
    dh = orbit2(dh)
    restore_segment!(MC, dh, info[2])
    dh = orbit0rev(M, orbit2(dh))
    restore_segment!(MC, dh, info[3])
    dh = orbit2(dh)
    restore_segment!(MC, dh, info[1])
    if !on_boundary(M, dh)
        dh = orbit1(M, dh)
        restore_segment!(MC, dh, info[4])
        dh = orbit2(dh)
        restore_segment!(MC, dh, info[5])
        dh = orbit0rev(M, orbit2(dh))
        restore_segment!(MC, dh, info[6])
        dh = orbit2(dh)
        restore_segment!(MC, dh, info[4])
    end
    if MC.state >= STATE_RCDT
        dh = dnew
        quality_insert!(MC, dh)
        dh = orbit0(M, dh)
        quality_insert!(MC, dh)
        if !on_boundary(M, dnew)
            dh = orbit0(M, dh)
            quality_insert!(MC, dh)
            dh = orbit0(M, dh)
            quality_insert!(MC, dh)
        end
    end
    return dnew
end

function split_triangle!(MC::MeshC, d::Dart, v::Int)
    M = MC.M
    MC.state < STATE_CDT && return split_triangle!(M, d, v)
    info = fill((false, 0, false, 0), 3)
    dh = d
    for i in 1:3
        info[i] = collect_segment!(MC, dh)
        dh = orbit2(dh)
    end
    MC.state >= STATE_RCDT && quality_erase!(MC, d)
    dnew = split_triangle!(M, d, v)
    dh = dnew
    for i in 1:3
        dh = orbit2(dh)
        restore_segment!(MC, dh, info[i])
        dh = orbit0(M, orbit2rev(dh))
    end
    if MC.state >= STATE_RCDT
        dh = dnew
        quality_insert!(MC, dh)
        dh = orbit0(M, dh)
        quality_insert!(MC, dh)
        dh = orbit0(M, dh)
        quality_insert!(MC, dh)
    end
    return dnew
end

function unlink_edge!(MC::MeshC, d::Dart)
    M = MC.M
    MC.state < STATE_CDT && return unlink_edge!(M, d)
    dh = d
    onb = on_boundary(M, d)
    if !onb
        dh = orbit1(M, dh)
        mcq_found(MC.interior, dh) && segm_erase!(MC.interior, dh)
    end
    mcq_found(MC.interior, d) && segm_erase!(MC.interior, d)
    unlink_edge!(M, d)
    onb || segm_insert!(MC, MC.boundary, dh, segm_erase!(MC.boundary, dh))
    segm_insert!(MC, MC.boundary, d, segm_erase!(MC.boundary, d))
    return nothing
end

function remove_triangle!(MC::MeshC, d::Dart)
    M = MC.M
    MC.state < STATE_CDT && return remove_triangle!(M, d.t)
    dh = d
    for _ in 1:3
        segm_erase!(MC.interior, dh)
        segm_erase!(MC.boundary, dh)
        if !on_boundary(M, dh)
            dh = orbit1(M, dh)
            segm_insert!(MC, MC.boundary, dh, segm_erase!(MC.interior, dh))
            dh = orbit1(M, dh)
        end
        dh = orbit2(dh)
    end
    t_removed = d.t
    t_relocated = remove_triangle!(M, t_removed)
    dh, dh_old = Dart(t_removed, 1, 0), Dart(t_relocated, 1, 0)
    for k in 1:3
        mcq_found(MC.boundary, dh_old) && segm_insert!(MC, MC.boundary, dh, segm_erase!(MC.boundary, dh_old))
        mcq_found(MC.interior, dh_old) && segm_insert!(MC, MC.interior, dh, segm_erase!(MC.interior, dh_old))
        dh, dh_old = orbit2(dh), orbit2(dh_old)
    end
    return t_relocated
end

# ---------------------------------------------------------------------------
# Delaunay insertion.

# Alg 4.3.
function rec_swap_delaunay!(MC::MeshC, d0::Dart)
    M = MC.M
    (d0.null || on_boundary(M, d0)) && return true
    is_segment(MC, d0) && return true
    circumcircle_ok(M, d0) && return true
    d1 = alpha1(d0)
    d1 = on_boundary(M, d1) ? NULLDART : alpha2(M, d1)
    d2 = alpha1(orbit2rev(d0))
    d2 = on_boundary(M, d2) ? NULLDART : alpha2(M, d2)
    swap_edge!(MC, d0)
    d1.null || rec_swap_delaunay!(MC, d1)
    d2.null || rec_swap_delaunay!(MC, d2)
    return true
end

opposite(M::Mesh, d::Dart) = on_boundary(M, d) ? NULLDART : orbit1(M, d)

# Alg 9.3.
function split_triangle_delaunay!(MC::MeshC, td::Dart, v::Int)
    M = MC.M
    td.null && return NULLDART
    d = td
    d0 = opposite(M, d)
    d = orbit2(d)
    d1 = opposite(M, d)
    d = orbit2(d)
    d2 = opposite(M, d)
    d = split_triangle!(MC, td, v)
    d0.null || rec_swap_delaunay!(MC, d0)
    d1.null || rec_swap_delaunay!(MC, d1)
    d2.null || rec_swap_delaunay!(MC, d2)
    return d
end

# Modified Alg 9.3.
function split_edge_delaunay!(MC::MeshC, ed::Dart, v::Int)
    M = MC.M
    ed.null && return NULLDART
    d = orbit2(ed)
    d0 = opposite(M, d)
    d = orbit2(d)
    d1 = opposite(M, d)
    d = ed
    if on_boundary(M, d)
        d2 = d3 = NULLDART
    else
        d = orbit0rev(M, d)
        d2 = opposite(M, d)
        d = orbit2(d)
        d3 = opposite(M, d)
    end
    d = split_edge!(MC, ed, v)
    d0.null || rec_swap_delaunay!(MC, d0)
    d1.null || rec_swap_delaunay!(MC, d1)
    d2.null || rec_swap_delaunay!(MC, d2)
    d3.null || rec_swap_delaunay!(MC, d3)
    return d
end

function bisect_edge_delaunay!(MC::MeshC, d::Dart)
    M = MC.M
    v0, v1, v2 = dv(M, d), dvo(M, d), -1
    segments = false
    boundary = on_boundary(M, d)
    constrained(x) = on_boundary(M, x) || (MC.state >= STATE_CDT && (segm(MC, MC.boundary, x) || segm(MC, MC.interior, x)))
    if boundary || (MC.state >= STATE_CDT && (segm(MC, MC.boundary, d) || segm(MC, MC.interior, d)))
        dh = orbit2(d)
        v2 = dvo(M, dh)
        if edge_encroached(M, d, vertex(M, v2)) > 0.0
            if constrained(dh)
                segments = true
                v0, v1 = dvo(M, d), dv(M, d)
            else
                dh = orbit2(dh)
                segments = constrained(dh)
            end
        end
        if !segments && !boundary
            dh = orbit0rev(M, d)
            v2 = dvo(M, dh)
            if edge_encroached(M, d, vertex(M, v2)) > 0.0
                dh = orbit2(dh)
                if constrained(dh)
                    segments = true
                    v0, v1 = dvo(M, d), dv(M, d)
                else
                    dh = orbit2rev(dh)
                    segments = constrained(dh)
                end
            end
        end
    end
    beta = 0.5
    if segments
        s0, s1, s2 = vertex(M, v0), vertex(M, v1), vertex(M, v2)
        l01 = edge_length(M, s0, s1)
        l02 = edge_length(M, s0, s2)
        beta = l02 / l01
        if beta > 1.0 / 3.0
            while beta > 2.0 / 3.0
                beta *= 0.5
            end
        elseif beta < 2.0 / 3.0
            while beta < 1.0 / 3.0
                beta *= 2.0
            end
        end
        if M.type == SPHERE
            # The angle of the arc (official fmesher takes its length, which
            # is right on the unit sphere only: fork fix 033).
            th = l01 / M.sphere_radius
            s = vscale(s0, m_sin(M, (1.0 - beta) * th) / th)
            s = vaccum(s, s1, m_sin(M, beta * th) / th)
            s = vscale(s, M.sphere_radius / vlength(s))
        else
            s = vaccum(vscale(s0, 1.0 - beta), s1, beta)
        end
    else
        s = vscale(vsum(vertex(M, v0), vertex(M, v1)), 0.5)
        M.type == SPHERE && (s = vscale(s, M.sphere_radius / vlength(s)))
    end
    # A segment too short to split in floating point is not split (official
    # fmesher adds copies of the end point for ever: fork fix 017).
    (s == vertex(M, v0) || s == vertex(M, v1)) && return NULLDART
    v = add_vertex!(MC, s)
    if MC.state >= STATE_RCDT && MC.big.quality_limits !== nothing
        q = m_exp(M, fma(m_log(M, quality_limit(MC.big, v0)), 1.0 - beta, m_log(M, quality_limit(MC.big, v1)) * beta))
        set_quality_limit!(MC.big, v, q)
    end
    return split_edge_delaunay!(MC, d, v)
end

function calc_steiner_point(MC::MeshC, d::Dart)
    M = MC.M
    c = triangle_circumcenter(M, d.t)
    if M.type != SPHERE && MC.offcenter
        beta = MC.state >= STATE_RCDT ? triangle_quality_limit(M, MC.skinny, d.t) : sqrt(2.0)
        len = triangle_edge_lengths(M, d.t)
        argmin = argmin3(len)
        s0 = vertex(M, tv(M, d.t, (argmin + 1) % 3))
        s1 = vertex(M, tv(M, d.t, (argmin + 2) % 3))
        radius = triangle_circumcircle_radius(M, s0, s1, c)
        if !(radius / len[argmin + 1] <= beta)
            s01 = vaccum(vscale(s0, 0.5), s1, 0.5)
            c = vdiff(c, s01)
            c = vscale(c, len[argmin + 1] * (beta + sqrt(fma(beta, beta, -0.25))) / vlength(c))
            c = vsum(c, s01)
        end
    end
    return c
end

# Alg 9.3, with the fork's fixes 013 (official fmesher checks the first
# barycentric coordinate three times instead of each once, so a point
# outside the located triangle across its other two edges is inserted
# anyway) and 035 (on the sphere, a point at a vertex of its triangle gets
# small nonzero barycentric coordinates, so official fmesher inserts copies
# of the vertex).
function insert_node!(MC::MeshC, v::Int, ed::Dart)
    M = MC.M
    if M.use_VT && !isempty(M.VT[v + 1])
        t, vi = M.VT[v + 1][1]
        return Dart(t, 1, vi)
    end
    ed0 = ed
    if M.type == SPHERE
        dist = edge_length(M, vertex(M, v), vertex(M, dv(M, ed0)))
        fma(M.sphere_radius, M_PI, -dist) < 1e-6 && (ed0 = orbit2(ed0))
    end
    td = locate_point(M, ed0, vertex(M, v), v)
    td.null && return NULLDART
    dv(M, td) == v && return td
    td = Dart(td.t)
    if M.type == SPHERE
        s = vertex(M, v)
        any(i -> vertex(M, tv(M, td.t, i)) == s, 0:2) && return NULLDART
    end
    bary = barycentric(M, td, vertex(M, v))
    limit = -1000 * MESH_EPSILON
    (bary[1] < limit || bary[2] < limit || bary[3] < limit) && return NULLDART
    pattern = (bary[1] > MESH_EPSILON) + 2 * (bary[2] > MESH_EPSILON) + 4 * (bary[3] > MESH_EPSILON)
    pattern == 6 && (td = orbit2(td))
    pattern == 5 && (td = orbit2rev(td))
    if MC.state >= STATE_RCDT && MC.big.quality_limits !== nothing
        l(i) = m_log(M, quality_limit(MC.big, tv(M, td.t, i)))
        q = m_exp(M, fma(l(2), bary[3], fma(l(0), bary[1], l(1) * bary[2])))
        set_quality_limit!(MC.big, v, q)
    end
    pattern == 7 && return split_triangle_delaunay!(MC, td, v)
    pattern in (6, 5, 3) && return split_edge_delaunay!(MC, td, v)
    return NULLDART
end

# ---------------------------------------------------------------------------
# Convex enclosures.

function CET!(MC::MeshC, sides::Int, margin::Float64)
    MC.state != STATE_NOT && return false
    MC.M.type == PLANE && return CET_plane!(MC, sides, margin)
    MC.M.type == SPHERE && return CET_sphere!(MC, sides, margin)
    throw(ArgumentError("fmesher builds triangulations only in the plane and on the sphere"))
end

# MeshC::CETplane: the polygon bounded by the `sides` supporting lines of the
# points with normals at angles 2πi/sides, moved out by the margin (a
# negative margin is relative to the largest width across opposite normals).
function CET_plane!(MC::MeshC, sides::Int, margin::Float64)
    M = MC.M
    MC.state != STATE_NOT && return false
    M.type != PLANE && return false
    n = nV(M)
    n < 1 && return false
    sides < 3 && (sides = 3)
    normal = Vector{Point}(undef, sides)
    for i in 0:(sides - 1)
        th = 2.0 * M_PI * Float64(i) / Float64(sides)
        sn, cs = m_sincos(M, th)
        normal[i + 1] = (-sn, cs, 0.0)
    end
    d = [vscalar(normal[i + 1], vertex(M, 0)) for i in 0:(sides - 1)]
    for v in 1:(n - 1), i in 1:sides
        dist = vscalar(normal[i], vertex(M, v))
        dist < d[i] && (d[i] = dist)
    end
    if margin < 0.0
        diameter = 0.0
        half = sides ÷ 2
        for i in 0:(half - 1)
            diam = -d[i + 1] - d[(i + half) % sides + 1]
            diam > diameter && (diameter = diam)
            if sides % 2 != 0
                diam = -d[i + 1] - d[(i + half + 1) % sides + 1]
                diam > diameter && (diameter = diam)
            end
        end
        margin = -diameter * margin
    end
    for i in 1:sides
        d[i] -= margin
    end
    S = Vector{Point}(undef, sides)
    for i in 0:(sides - 1)
        j = (i + 1) % sides
        n01 = vscalar(normal[i + 1], normal[j + 1])
        a0 = fma(-d[j + 1], n01, d[i + 1])
        a1 = fma(-d[i + 1], n01, d[j + 1])
        n01 = fma(-n01, n01, 1.0)
        S[j + 1] = vaccum(vscale(normal[i + 1], a0 / n01), normal[j + 1], a1 / n01)
    end
    TV = [(n, n + i + 1, n + (i + 2) % sides) for i in 0:(sides - 3)]
    S_append!(M, S)
    TV_append!(M, TV)
    MC.state = STATE_CET
    return true
end

# Vec::arbitrary_perpendicular (Stark 2009, without branches).
function arbitrary_perpendicular(v::Point)
    uyx = signbit(abs(v[1]) - abs(v[2]))
    uzx = signbit(abs(v[1]) - abs(v[3]))
    uzy = signbit(abs(v[2]) - abs(v[3]))
    xm = uyx & uzx
    ym = !xm & uzy
    zm = !(xm & ym)
    return (fma(Float64(zm), v[2], -(Float64(ym) * v[3])), fma(Float64(xm), v[3], -(Float64(zm) * v[1])),
            fma(Float64(ym), v[1], -(Float64(xm) * v[2])))
end

# MeshC::CETsphere: a cap covering the points, enclosed by `sides` great
# circles moved out by the margin (relative to the cap's diameter when
# negative), triangulated as a fan; or, when the cap would reach around the
# sphere, four triangles over three far-apart points and a fourth opposite
# them (one is added if none is). fmesher compares the cap with π/R rather
# than πR (right on the unit sphere only; ExactNumerics takes πR), and needs
# three points for the whole sphere.
function CET_sphere!(MC::MeshC, sides::Int, margin::Float64)
    M = MC.M
    MC.state != STATE_NOT && return false
    M.type != SPHERE && return false
    nv = nV(M)
    nv < 1 && return false
    sides < 3 && (sides = 3)
    # A covering circle, in normalised units: the cap {s : n0·s ≥ d0}.
    R = M.sphere_radius
    n0 = vscale(vertex(M, 0), 1.0 / R)
    d0 = 1.0
    for i in 1:(nv - 1)
        si = vscale(vertex(M, i), 1.0 / R)
        nc = vscalar(n0, si)
        n0s1 = vscale(vcross(n0, si), 1.0)
        ns = vlength(n0s1)
        if nc < d0
            if ns > 0.0
                b = c_sqrt(fma(-d0, d0, 1.0)) / ns
                s1prime = vaccum(vscale(n0, fma(nc, b, d0)), si, -b)
            else
                s1prime = vaccum(vscale(n0, d0), arbitrary_perpendicular(n0), c_sqrt(fma(-d0, d0, 1.0)))
            end
            sh = vdiff(si, s1prime)
            n0 = vcross(sh, n0s1)
            n0 = vscale(n0, 1.0 / vlength(n0))
            d0 = vscalar(n0, si)
            # For robustness, s1prime as well.
            b = vscalar(n0, s1prime)
            b < d0 && (d0 = b)
        end
    end
    diameter = 2.0 * m_acos(M, d0) * R
    margin < 0.0 && (margin = -diameter * margin)
    # The whole sphere: official fmesher compares the cap with π/R (fork fix
    # 032).
    if fma(2.0, margin, diameter) + margin >= M_PI * R
        nv < 3 && return false
        v0 = 0
        s0 = vertex(M, v0)
        R2 = R * R
        v1 = -1
        loss = 16.0 / 9.0 + 1.0
        for v in 0:(nv - 1)
            v == v0 && continue
            l = vscalar(s0, vertex(M, v)) / R2 + 1.0 / 3.0
            l *= l
            l < loss && ((loss, v1) = (l, v))
        end
        s1 = vertex(M, v1)
        v2 = -1
        loss = 16.0 / 9.0 + 16.0 / 9.0 + 1.0
        for v in 0:(nv - 1)
            (v == v0 || v == v1) && continue
            l0 = vscalar(s0, vertex(M, v)) / R2 + 1.0 / 3.0
            l1 = vscalar(s1, vertex(M, v)) / R2 + 1.0 / 3.0
            l = fma(l0, l0, l1 * l1)
            l < loss && ((loss, v2) = (l, v))
        end
        s2 = vertex(M, v2)
        if vvolume(s0, s1, s2) < 0.0
            v1, v2 = v2, v1
            s1, s2 = vertex(M, v1), vertex(M, v2)
        end
        s0xs1, s1xs2, s2xs0 = vcross(s0, s1), vcross(s1, s2), vcross(s2, s0)
        # A point in the opposite triangle.
        outside = (0.0, 0.0, 0.0)
        v3 = -1
        for v in 0:(nv - 1)
            (v == v0 || v == v1 || v == v2) && continue
            s = vertex(M, v)
            o = (vscalar(s1xs2, s), vscalar(s2xs0, s), vscalar(s0xs1, s))
            if o[1] < outside[1] && o[2] < outside[2] && o[3] < outside[3]
                outside = o
                v3 = v
            end
        end
        if v3 < 0
            s3 = vsum(vsum(s0, s1), s2)
            v3 = add_vertex!(MC, vscale(s3, -R / vlength(s3)))
        end
        TV_append!(M, [(v0, v1, v2), (v3, v2, v1), (v3, v0, v2), (v3, v1, v0)])
    else
        # A tight enclosure: normals of the bounding great circles.
        if n0[3] > 0.9 || n0[3] < -0.9
            n2 = vcross(n0, (0.0, 1.0, 0.0))
            n2 = vscale(n2, 1.0 / vlength(n2))
            n1 = vcross(n2, n0)
            n1 = vscale(n1, 1.0 / vlength(n1))
        else
            n1 = vcross((0.0, 0.0, 1.0), n0)
            n1 = vscale(n1, 1.0 / vlength(n1))
            n2 = vcross(n0, n1)
            n2 = vscale(n2, 1.0 / vlength(n2))
        end
        normal = Vector{Point}(undef, sides)
        for i in 0:(sides - 1)
            th = 2.0 * M_PI * Float64(i) / Float64(sides)
            sn, cs = m_sincos(M, th)
            normal[i + 1] = vaccum(vscale(n1, -sn), n2, cs)
        end
        for v in 0:(nv - 1), i in 1:sides
            if vscalar(normal[i], vertex(M, v)) < 0.0
                sh = vcross(n0, normal[i])
                normal[i] = vcross(sh, vertex(M, v))
                normal[i] = vscale(normal[i], 1.0 / vlength(normal[i]))
            end
        end
        # The margin.
        for i in 1:sides
            nc = vscalar(n0, normal[i])
            sh = vcross(n0, normal[i])
            ns = vlength(sh)
            sh = vscale(sh, 1.0 / ns)
            th = m_atan2(M, ns, nc)
            margini = margin / R * ns / d0
            if th - margini > 0.0
                ns, nc = m_sincos(M, th - margini)
            else
                nc, ns = 1.0, 0.0
            end
            n = vaccum(vscale(vcross(sh, n0), ns), n0, nc)
            normal[i] = vscale(n, 1.0 / vlength(n))
        end
        # The corners: intersections of consecutive great circles.
        S = Vector{Point}(undef, sides)
        for i in 0:(sides - 1)
            j = (i + 1) % sides
            nip = vcross(normal[i + 1], n0)
            nip = vscale(nip, 1.0 / vlength(nip))
            nipp = vcross(nip, normal[i + 1])
            nipp = vscale(nipp, 1.0 / vlength(nipp))
            nip_nj = vscalar(nip, normal[j + 1])
            nipp_nj = vscalar(nipp, normal[j + 1])
            bi = c_sqrt(fma(nip_nj, nip_nj, nipp_nj * nipp_nj))
            S[j + 1] = vaccum(vscale(nip, nipp_nj / bi * R), nipp, -nip_nj / bi * R)
        end
        S_append!(M, S)
        TV_append!(M, [(nv, nv + i + 1, nv + (i + 2) % sides) for i in 0:(sides - 3)])
    end
    MC.state = STATE_CET
    return true
end

# ---------------------------------------------------------------------------
# DT, CDT and RCDT.

function DT!(MC::MeshC, vertices)
    MC.is_pruned && return false
    MC.state < STATE_DT && (prepare_DT!(MC) || return false)
    dh = NULLDART
    for v in vertices
        dh.null && (dh = Dart(0))
        dh = insert_node!(MC, v, dh)
    end
    return true
end

function prepare_DT!(MC::MeshC)
    MC.state < STATE_CET && (CET!(MC, 4, -0.05) || return false)
    if MC.state < STATE_DT
        LOP!(MC, 0:(nT(MC.M) - 1)) && (MC.state = STATE_DT)
    end
    return MC.state >= STATE_DT
end

function prepare_CDT!(MC::MeshC)
    prepare_DT!(MC) || return false
    MC.state >= STATE_CDT && return true
    M = MC.M
    for t in 0:(nT(M) - 1), vi in 0:2
        tt(M, t, vi) < 0 && segm_insert!(MC, MC.boundary, Dart(t, 1, (vi + 1) % 3), 0)
    end
    MC.state = STATE_CDT
    return true
end

function prepare_RCDT!(MC::MeshC, skinny_limit::Float64, big_limit::Float64, big_limits, max_n0::Int, max_n1::Int)
    prepare_CDT!(MC) || return false
    M = MC.M
    mcq_clear!(MC.skinny)
    mcq_clear!(MC.big)
    set_quality_limits!(MC.skinny, skinny_limit, nothing, nV(M))
    set_quality_limits!(MC.big, big_limit, big_limits, nV(M))
    for t in 0:(nT(M) - 1)
        tri_insert!(MC, MC.skinny, Dart(t))
        tri_insert!(MC, MC.big, Dart(t))
    end
    MC.max_n0 = max_n0
    MC.max_n1 = max_n1
    MC.state = STATE_RCDT
    return true
end

function CDT_boundary!(MC::MeshC, constr)
    prepare_CDT!(MC) || return false
    MC.constr_boundary = collect(constr)
    return build_CDT!(MC)
end

function CDT_interior!(MC::MeshC, constr)
    prepare_CDT!(MC) || return false
    MC.constr_interior = collect(constr)
    return build_CDT!(MC)
end

function LOP!(MC::MeshC, swapable::MCQSwap)
    swaps, limit = 0, 1000 * (nT(MC.M) + 100)
    while !isempty(swapable.quality)
        # Edge swaps that do not end: inconsistent predicates make them cycle.
        (swaps += 1) > limit &&
            throw(RefinementError("swapping edges to make the triangulation Delaunay does not end, and fmesher " *
                                  "would swap for ever"))
        dh = first(swapable.quality)[2]
        dnew = swap_edge!(MC, dh, swapable)
        swap_found(MC, swapable, dnew) && swap_erase!(MC, swapable, dnew)
    end
    return true
end

# LOP over the interior edges between triangles of t_set (iterated in
# increasing order, as std::set<int>).
function LOP!(MC::MeshC, t_set)
    M = MC.M
    swapable = MCQSwap()
    for t in t_set
        dh = Dart(t)
        for _ in 0:2
            dh2 = orbit1(M, dh)
            if dh.t != dh2.t && dh2.t in t_set &&
               (MC.state < STATE_CDT || (!segm(MC, MC.boundary, dh) && !segm(MC, MC.interior, dh)))
                swap_insert!(MC, swapable, dh)
            end
            dh = orbit2(dh)
        end
    end
    return LOP!(MC, swapable)
end

# The edge bundle bookkeeping of CDTInsertSegment: a list of (vertex, count)
# walked forwards (dir = 1, boundary0) or backwards (dir = -1, the reverse
# iterators over boundary1), with fmesher's prev/next/prevnext moves, which
# skip entries with count 0. A move past either end of the list continues at
# its other end, as with the fork's fix 018. (Official fmesher steps through
# the end node of libc++'s circular std::list, which reads as an entry with
# count 0 and is skipped, to the same effect.)
mutable struct BoundaryWalk
    M::Mesh
    v::Vector{Int}
    c::Vector{Int}
    dir::Int
    prev::Int
    curr::Int
    next::Int
end

count_at(b::BoundaryWalk, i::Int) = b.c[i]
vertex_at(b::BoundaryWalk, i::Int) = b.v[i]
# fmesher cycles round its lists for ever when every entry has count 0, or
# when the vertex it looks for is not in the list.
cycling_walk(b::BoundaryWalk) =
    RefinementError("inserting a constraint segment, the walk along the edges it crosses goes round and round " *
                    "(the triangulation is inconsistent), and fmesher would walk for ever")
function step_until_nonzero(b::BoundaryWalk, i::Int, step::Int)
    n = length(b.c)
    i = mod1(i + step, n)
    steps = 1
    while count_at(b, i) == 0
        (steps += 1) > n && throw(cycling_walk(b))
        i = mod1(i + step, n)
    end
    return i
end
cycling_swaps(M::Mesh) =
    RefinementError("inserting a constraint segment, the edge swaps that make it an edge do not end (the " *
                    "triangulation is inconsistent), and fmesher would swap for ever")
# walk_next! until the current entry's vertex is v.
function walk_to!(b::BoundaryWalk, v::Int)
    steps = 0
    while vertex_at(b, b.curr) != v
        (steps += 1) > length(b.v) + 1 && throw(cycling_walk(b))
        walk_next!(b)
    end
    return b
end
function set_prev_next!(b::BoundaryWalk)
    b.next = step_until_nonzero(b, b.curr, b.dir)
    b.prev = step_until_nonzero(b, b.curr, -b.dir)
end
walk_next!(b::BoundaryWalk) = (b.curr = step_until_nonzero(b, b.curr, b.dir); set_prev_next!(b))
walk_prev!(b::BoundaryWalk) = (b.curr = step_until_nonzero(b, b.curr, -b.dir); set_prev_next!(b))
function walk_prevnext!(b::BoundaryWalk)
    b.curr = step_until_nonzero(b, b.curr, -b.dir)
    b.curr = step_until_nonzero(b, b.curr, b.dir)
    set_prev_next!(b)
end
walk_reset!(b::BoundaryWalk) = (b.curr = b.prev = b.next = (b.dir > 0 ? 1 : length(b.v)); walk_next!(b))

# Alg. 6.2+6.1: insert the segment from dp[1] to dp[2] by swapping the edges
# it crosses (`trace`).
function CDT_insert_segment!(MC::MeshC, dp::Tuple{Dart, Dart}, trace::Vector{Dart}, triangles::BitSet,
                             is_boundary::Bool, meta::Int)
    prepare_CDT!(MC) || return NULLDART
    M = MC.M
    d0, d1 = dp
    v0, v1 = dv(M, d0), dv(M, d1)
    queue = is_boundary ? MC.boundary : MC.interior
    if length(trace) <= 1
        ds = swap_edge!(MC, trace[1])
        dv(M, ds) == v1 && (ds = orbit1(M, ds))
        dv(M, ds) != v0 && (ds = NULLDART)
        ds.null || segm_insert!(MC, queue, ds, meta)
        return ds
    end
    b0v, b0c, b1v, b1c = Int[], Int[], Int[], Int[]
    dh = NULLDART
    for d in trace
        dh = d
        push!(triangles, dh.t)
        if v0 == dv(M, dh)
            b0c[end] += 1
        else
            v0 = dv(M, dh)
            push!(b0v, v0); push!(b0c, 1)
        end
        if v1 == dvo(M, dh)
            b1c[1] += 1
        else
            v1 = dvo(M, dh)
            pushfirst!(b1v, v1); pushfirst!(b1c, 1)
        end
    end
    dh = alpha2(M, dh)
    push!(triangles, dh.t)
    v0, v1 = dv(M, d0), dv(M, d1)
    pushfirst!(b0v, v0); pushfirst!(b0c, -1); push!(b0v, v1); push!(b0c, -1)
    push!(b1v, v0); push!(b1c, -1); pushfirst!(b1v, v1); pushfirst!(b1c, -1)
    B0 = BoundaryWalk(M, b0v, b0c, 1, 1, 1, 1)
    B1 = BoundaryWalk(M, b1v, b1c, -1, length(b1v), length(b1v), length(b1v))
    walk_reset!(B0)
    walk_reset!(B1)
    vd0 = orbit2(d0)
    walk_to!(B1, dvo(M, vd0))
    dh = vd0
    # Far more swaps than the k crossed edges need (at most about k²/2): a
    # cycle, in which fmesher swaps for ever.
    passes, limit = 0, 100 * (length(trace) + 2)^2 + 6 * nT(M)
    while true
        (passes += 1) > limit && throw(cycling_swaps(M))
        swapable = true
        v10 = dvo(M, vd0)
        while swapable
            dh = vd0
            swapable = is_swapable(M, dh)
            steps = 0
            while dvo(M, dh) != vertex_at(B0, B0.next) && !swapable
                # More steps around the vertex than there are darts: a cycle,
                # in which fmesher turns for ever.
                (steps += 1) > 6 * nT(M) &&
                    throw(RefinementError("inserting a constraint segment, the search for an edge to swap " *
                                          "cycles (the triangulation is inconsistent), and fmesher would " *
                                          "search for ever"))
                dh = orbit0rev(M, dh)
                swapable = is_swapable(M, dh)
            end
            swapable = swapable && dvo(M, dh) != vertex_at(B0, B0.next)
            if swapable
                (passes += 1) > limit && throw(cycling_swaps(M))
                vd0affected = same(dh, vd0)
                walk_to!(B1, dvo(M, dh))
                B0.c[B0.curr] -= 1
                B1.c[B1.curr] -= 1
                dh = swap_edge!(MC, dh)
                if dvo(M, dh) != v0
                    vertex_at(B0, B0.prev) == dvo(M, dh) && (B0.c[B0.prev] += 1)
                    vertex_at(B1, B1.prev) == dvo(M, dh) && (B1.c[B1.prev] += 1)
                end
                if dv(M, dh) != v1
                    vertex_at(B0, B0.next) == dv(M, dh) && (B0.c[B0.next] += 1)
                    vertex_at(B1, B1.next) == dv(M, dh) && (B1.c[B1.next] += 1)
                end
                dvo(M, dh) == v0 && (d0 = orbit2(dh))
                if dv(M, dh) == vertex_at(B0, B0.next)
                    if dvo(M, dh) == vertex_at(B0, B0.prev)
                        dvo(M, dh) == v0 && (d0 = orbit0(M, d0))
                        vertex_at(B0, B0.prev) != v0 && (B0.c[B0.prev] -= 1)
                        vertex_at(B0, B0.next) != v1 && (B0.c[B0.next] -= 1)
                    end
                elseif dv(M, dh) == vertex_at(B1, B1.next)
                    if dvo(M, dh) == vertex_at(B1, B1.prev)
                        vertex_at(B1, B1.prev) != v0 && (B1.c[B1.prev] -= 1)
                        vertex_at(B1, B1.next) != v1 && (B1.c[B1.next] -= 1)
                    end
                end
                dh = orbit2rev(dh)
                if vd0affected
                    vd0 = dh
                    v10 = dvo(M, vd0)
                end
                swapable = dvo(M, vd0) != vertex_at(B0, B0.next)
                if swapable && count_at(B0, B0.curr) >= 0
                    walk_prevnext!(B1)
                    steps = 0
                    while count_at(B1, B1.prev) >= 0 && vertex_at(B1, B1.curr) != v10
                        (steps += 1) > length(B1.v) + 1 && throw(cycling_walk(B1))
                        walk_prev!(B1)
                    end
                end
            end
        end
        dvo(M, d0) == v1 && break
        if count_at(B0, B0.curr) == 0
            walk_reset!(B0)
            walk_reset!(B1)
            vd0 = orbit2(d0)
            walk_to!(B1, dvo(M, vd0))
        else
            walk_next!(B0)
            dh = orbit2(dh)
            vd0 = dh
            walk_to!(B1, dvo(M, vd0))
        end
    end
    d0.null || segm_insert!(MC, queue, d0, meta)
    return d0
end

# The tolerance on in_left_halfspace for a vertex on the segment from s0 to
# s1 (fmesher fork fix 038): its distance from the segment's line (the great
# circle's plane on the sphere) within 1e-15 times the size of the
# coordinates. Official fmesher's absolute 1e-15 misses vertices on segments
# up to rounding once the coordinates are in the tens or more.
on_segment_tolerance(M::Mesh, s0::Point, s1::Point) =
    MESH_EPSILON * vlength(M.type == SPHERE ? vcross(s0, s1) : vdiff(s1, s0)) * max(vlength(s0), vlength(s1))

# Split a new segment at a vertex on it or at a crossing segment; returns the
# splitting vertex, or -1.
function CDT_split_segment!(MC::MeshC, dp::Tuple{Dart, Dart}, trace::Vector{Dart})
    M = MC.M
    v0, v1 = dv(M, dp[1]), dv(M, dp[2])
    s0, s1 = vertex(M, v0), vertex(M, v1)
    tolerance = on_segment_tolerance(M, s0, s1)
    for d in trace
        dh = d
        delta = in_left_halfspace(M, s0, s1, vertex(M, dv(M, dh)))
        split = (delta >= -tolerance) & (delta <= tolerance)
        if !split
            dh = orbit2(dh)
            dhv1 = dv(M, dh)
            delta = in_left_halfspace(M, s0, s1, vertex(M, dhv1))
            split = (delta >= -tolerance) & (delta <= tolerance)
            if !split
                dh = orbit2rev(dh)
                split = is_segment(MC, dh)
                if split
                    # A segment crosses each other constraint segment once: more
                    # crossings are points added again and again at the same
                    # place, for ever in fmesher (with official fmesher's
                    # absolute tolerance for vertices on segments: fork fix 038).
                    (MC.crossings += 1) > MC.crossing_limit &&
                        throw(RefinementError("inserting a constraint segment, the points where it crosses other " *
                                              "segments are added again and again at the same place, and fmesher " *
                                              "would add them for ever"))
                    c, beta = edge_intersection(M, s0, s1, vertex(M, dv(M, dh)), vertex(M, dhv1))
                    v = add_vertex!(MC, c)
                    if MC.state >= STATE_RCDT && MC.big.quality_limits !== nothing
                        q = m_exp(M, fma(m_log(M, quality_limit(MC.big, dv(M, dh))), 1.0 - beta,
                                         m_log(M, quality_limit(MC.big, dhv1)) * beta))
                        set_quality_limit!(MC.big, v, q)
                    end
                    dh = split_edge_delaunay!(MC, dh, v)
                end
            end
        end
        split && return dv(M, dh)
    end
    return -1
end

function CDT_insert_segment!(MC::MeshC, v0::Int, v1::Int, triangles::BitSet, is_boundary::Bool, meta::Int)
    prepare_CDT!(MC) || return NULLDART
    v0 == v1 && return NULLDART
    M = MC.M
    queue = is_boundary ? MC.boundary : MC.interior
    trace = Dart[]
    dh = locate_vertex(M, NULLDART, v0)
    dh.null && return NULLDART
    dhp = trace_path(M, dh, vertex(M, v1), v1, trace)
    dhp[2].null && return NULLDART
    dh0, dh1 = dhp
    if dh0.t == dh1.t       # already an edge
        dh0 = alpha0(dh0)
        if v1 == dv(M, dh0)
            dh0 = alpha0(dh0)
            segm_insert!(MC, queue, dh0, meta)
            return dh0
        end
        dh1 = orbit1(M, dh1)
        segm_insert!(MC, queue, dh1, meta)
        return dh1
    end
    v2 = CDT_split_segment!(MC, dhp, trace)
    if v2 >= 0
        CDT_insert_segment!(MC, v2, v1, triangles, is_boundary, meta)
        LOP!(MC, triangles)
        empty!(triangles)
        return CDT_insert_segment!(MC, v0, v2, triangles, is_boundary, meta)
    end
    return CDT_insert_segment!(MC, dhp, trace, triangles, is_boundary, meta)
end

function CDT_segment!(MC::MeshC, boundary::Bool, constraint::NTuple{3, Int})
    prepare_CDT!(MC) || return NULLDART
    M = MC.M
    v0, v1, meta = constraint
    if M.use_VT
        dh = Dart(0)
        if isempty(M.VT[v0 + 1])
            dh = insert_node!(MC, v0, dh)
            dh.null && return dh
        end
        if isempty(M.VT[v1 + 1])
            dh = insert_node!(MC, v1, dh)
            dh.null && return dh
        end
    end
    triangles = BitSet()
    # The segment can cross each constraint segment already inserted (or
    # still to come) once.
    MC.crossings = 0
    MC.crossing_limit = length(MC.boundary.darts) + length(MC.interior.darts) + length(MC.constr_boundary) +
                        length(MC.constr_interior) + 10
    ds = CDT_insert_segment!(MC, v0, v1, triangles, boundary, meta)
    ds.null && return ds
    LOP!(MC, triangles)
    return ds
end

function build_CDT!(MC::MeshC)
    prepare_CDT!(MC) || return false
    M = MC.M
    saved = M.use_VT
    use_VT!(M, true)
    MC.constr_boundary = [c for c in MC.constr_boundary if CDT_segment!(MC, true, c).null]
    MC.constr_interior = [c for c in MC.constr_interior if CDT_segment!(MC, false, c).null]
    use_VT!(M, saved)
    return isempty(MC.constr_boundary) && isempty(MC.constr_interior)
end

function build_RCDT_lookahead!(MC::MeshC, q::MCQSegm, c::Point)
    for d in collect(keys(q.darts))
        if edge_encroached(MC.M, d, c) > 0.0
            # A segment that cannot be split does not stop the insertion
            # (fork fix 017).
            bisect_edge_delaunay!(MC, d).null && continue
            return false
        end
    end
    return true
end

function build_RCDT!(MC::MeshC)
    MC.state < STATE_RCDT && return false
    M = MC.M
    while !(isempty(MC.boundary.quality) && isempty(MC.interior.quality) &&
            isempty(MC.skinny.quality) && isempty(MC.big.quality))
        # A segment that cannot be split is no longer treated as encroached
        # (fork fix 017).
        dh = mcq_top(MC.boundary)
        if !dh.null
            bisect_edge_delaunay!(MC, dh).null && mcq_eraseQ!(MC.boundary, dh)
            continue
        end
        dh = mcq_top(MC.interior)
        if !dh.null
            bisect_edge_delaunay!(MC, dh).null && mcq_eraseQ!(MC.interior, dh)
            continue
        end
        if MC.max_n0 >= 0 && MC.max_n0 <= nV(M)
            mcq_clear!(MC.skinny)
            mcq_clear!(MC.big)
            continue
        end
        dh = mcq_top(MC.skinny)
        if !dh.null
            c = calc_steiner_point(MC, dh)
            (!build_RCDT_lookahead!(MC, MC.boundary, c) || !build_RCDT_lookahead!(MC, MC.interior, c)) && continue
            if insert_node!(MC, add_vertex!(MC, c), dh).null
                remove_last_vertex!(M)
                mcq_clear!(MC.skinny)
            else
                repeated_steiner!(MC, dh, c, MC.max_n0 < 0)
            end
            continue
        end
        if MC.max_n1 >= 0 && MC.max_n1 <= nV(M)
            mcq_clear!(MC.big)
            continue
        end
        dh = mcq_top(MC.big)
        if !dh.null
            c = calc_steiner_point(MC, dh)
            (!build_RCDT_lookahead!(MC, MC.boundary, c) || !build_RCDT_lookahead!(MC, MC.interior, c)) && continue
            if insert_node!(MC, add_vertex!(MC, c), dh).null
                remove_last_vertex!(M)
                if M.exact_predicates
                    # Fork fix 016: drop the triangle from its own queue.
                    tri_erase!(MC.big, dh)
                    continue
                end
                tri_erase!(MC.skinny, dh)
                # fmesher drops the triangle from the skinny queue, not the big
                # one: with nothing else queued, the next pass repeats this one
                # for ever. (That alone is fixed by the fork's fix 016, which the
                # reference build leaves out with the rest of 016: without 016's
                # Delaunay test the refinement then grows without end instead.)
                if isempty(MC.boundary.quality) && isempty(MC.interior.quality) && isempty(MC.skinny.quality) &&
                   !(MC.max_n1 >= 0 && MC.max_n1 <= nV(M)) && same(mcq_top(MC.big), dh)
                    throw(big_triangle_error(M))
                end
            else
                repeated_steiner!(MC, dh, c, MC.max_n0 < 0 && MC.max_n1 < 0)
            end
            continue
        end
    end
    return true
end

# A big triangle whose refinement point cannot be inserted, which fmesher
# retries for ever.
function big_triangle_error(M::Mesh)
    size = coordinate_size(M)
    scale = M.type == PLANE && size <= 1e-2 ?
            " Here the coordinates are at most $(round(size; sigdigits = 3)) in size: on a scale around 1e-4 or " *
            "less, fmesher's Delaunay test (an absolute tolerance of 1e-15 on the in-circle determinant) " *
            "accepts every edge, so the triangulation is not refined as a Delaunay one." : ""
    return RefinementError("a triangle with edges longer than max_edge cannot be split, and fmesher would retry " *
                           "it for ever." * scale * " Use `exact_predicates = true` (exact predicates and a " *
                           "scale-free Delaunay test), or rescale the coordinates.")
end

# A triangle whose Steiner point is inserted without changing it is refined
# again with the same point: fmesher adds copies of it for ever, unless a
# vertex limit (`endless`: none applies) ends the loop.
function repeated_steiner!(MC::MeshC, d::Dart, c::Point, endless::Bool)
    last_d, last_c = MC.last_steiner
    MC.repeated_steiner = same(last_d, d) && last_c == c ? MC.repeated_steiner + 1 : 0
    MC.last_steiner = (d, c)
    (endless && MC.repeated_steiner > 1000) &&
        throw(RefinementError("a triangle's refinement point is inserted again and again without splitting " *
                              "it, and fmesher would add copies of the point for ever"))
    return nothing
end

function RCDT!(MC::MeshC, angle_limit::Float64, big_limit::Float64, big_limits, max_n0::Int, max_n1::Int)
    skinny_limit = 1.0 / m_sin(MC.M, M_PI / 180.0 * angle_limit) / 2.0
    prepare_RCDT!(MC, skinny_limit, big_limit, big_limits, max_n0, max_n1) || return false
    return build_RCDT!(MC)
end

# Flood-fill removal of the triangles outside the boundary segments.
function prune_exterior!(MC::MeshC)
    M = MC.M
    if MC.state < STATE_CDT
        prepare_CDT!(MC)
        MC.is_pruned = true
        return true
    end
    MC.is_pruned = true
    ext = BitSet()
    darts = MC.boundary.darts
    d0 = isempty(darts) ? NULLDART : first(darts)[1]
    while !d0.null
        if !on_boundary(M, d0)
            dh = orbit1(M, d0)
            mcq_found(MC.boundary, dh) || push!(ext, dh.t)
            unlink_edge!(MC, d0)
        end
        st = searchsortedafter(darts, d0)
        d0 = st == pastendsemitoken(darts) ? NULLDART : deref_key((darts, st))
    end
    saved = M.use_VT
    use_VT!(M, false)
    while !isempty(ext)
        t = first(ext)
        dh = Dart(t)
        on_boundary(M, dh) || push!(ext, dtadj(M, dh))
        dh = orbit2(dh)
        on_boundary(M, dh) || push!(ext, dtadj(M, dh))
        dh = orbit2(dh)
        on_boundary(M, dh) || push!(ext, dtadj(M, dh))
        t_relocated = remove_triangle!(MC, dh)
        if t_relocated in ext
            delete!(ext, t_relocated)
        else
            delete!(ext, t)
        end
    end
    use_VT!(M, true)
    v = nV(M) - 1
    while v >= 0 && isempty(M.VT[v + 1])
        remove_last_vertex!(M)
        v -= 1
    end
    use_VT!(M, saved)
    return true
end

function make_boundary_segments!(MC::MeshC)
    M = MC.M
    for t in 0:(nT(M) - 1)
        d = Dart(t)
        for _ in 1:3
            on_boundary(M, d) && segm_insert!(MC, MC.boundary, d, 0)
            d = orbit2(d)
        end
    end
end

# extract_segments: chains of segments, each started at the smallest
# remaining start vertex and continued while a segment starts where the last
# one ended (a std::multimap from start vertex to darts, in dart order).
function extract_segments(MC::MeshC, q::MCQSegm)
    M = MC.M
    bystart = Dict{Int, Vector{Dart}}()
    for d in keys(q.darts)
        push!(get!(Vector{Dart}, bystart, dv(M, d)), d)
    end
    starts = sort!(collect(keys(bystart)))
    head = Dict(v => 1 for v in starts)
    idx = NTuple{2, Int}[]
    grp = Int[]
    available(v) = haskey(head, v) && head[v] <= length(bystart[v])
    k = 1
    while true
        while k <= length(starts) && !available(starts[k])
            k += 1
        end
        k > length(starts) && break
        v = starts[k]
        while available(v)
            d = bystart[v][head[v]]
            head[v] += 1
            push!(idx, (dv(M, d), dvo(M, d)))
            push!(grp, segm_meta(q, d))
            v = dvo(M, d)
        end
    end
    return idx, grp
end
