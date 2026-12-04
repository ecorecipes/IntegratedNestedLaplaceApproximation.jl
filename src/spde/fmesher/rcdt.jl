# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher_rcdt, the C++ entry point of fmesher's 2-D mesh generator
# (src/Rcpp_interface.cc), and its helpers filter_locations, NNLocator,
# prepare_cdt_input and the index remapping (src/fmesher_helpers.cc,
# src/fmesher_helpers.h), of fmesher 0.8.0.9005.

struct CppLess <: Base.Order.Ordering end
Base.Order.lt(::CppLess, a::Float64, b::Float64) = a < b

# NNLocator: the included points by their first coordinate (a std::multimap,
# equal keys in insertion order).
struct NNLocator
    map::SortedMultiDict{Float64, Int, CppLess}
    S::Vector{Vector{Float64}}
end
NNLocator(S::Vector{Vector{Float64}}) = NNLocator(SortedMultiDict{Float64, Int, CppLess}(CppLess()), S)

function nn_distance2(L::NNLocator, point::Vector{Float64}, v::Int)
    s = L.S[v + 1]
    dist = 0.0
    for d in eachindex(point)
        diff = point[d] - s[d]
        dist = fma(diff, diff, dist)
    end
    return dist
end

# NNLocator::find_nn_bounded: the nearest included point (within the bound),
# searching forwards from the first key ≥ x and then backwards; the first
# found of equally near points wins. Returns -1 if there is none.
function find_nn_bounded(L::NNLocator, point::Vector{Float64}, have_bound::Bool, bound::Float64)
    m = L.map
    n = length(m)
    n == 0 && return -1
    if n == 1
        v = first(m)[2]
        (have_bound && nn_distance2(L, point, v) > bound) && return -1
        return v
    end
    pastend = pastendsemitoken(m)
    beginning = firstindex(m)
    start = searchsortedfirst(m, point[1])
    forward = start != pastend
    outside = false
    found = false
    shortest = -1.0
    found_v = -1
    iter = start
    while (forward && iter != pastend) || (!forward && iter != beginning)
        forward || (iter = regress((m, iter)))
        k, v = deref((m, iter))
        if found || have_bound
            dist = k - point[1]
            if (forward && dist > 0.0) || (!forward && dist < 0.0)
                dist = dist * dist
                if (found && dist >= shortest) || (have_bound && dist > bound)
                    outside = true
                end
            end
        end
        if !outside
            dist = nn_distance2(L, point, v)
            if (!found || dist < shortest) && (!have_bound || dist <= bound)
                found = true
                found_v = v
                shortest = dist
            end
        end
        forward && (iter = advance((m, iter)))
        if iter == pastend || (forward && outside)
            outside = false
            forward = false
            iter = start
        elseif !forward && outside
            break
        end
    end
    return found ? found_v : -1
end

# filter_locations: points within `cutoff` of an earlier included point are
# left out; the included points come first, in order, and each left-out
# point is mapped to its nearest included one. Returns the included rows,
# the new index of every input point (0-based) and the included points'
# input indices.
function filter_locations(S::Matrix{Float64}, cutoff::Float64)
    Nv = size(S, 1)
    rows = [S[i, :] for i in 1:Nv]
    L = NNLocator(rows)
    incl_next, excl_next = 0, Nv - 1
    remap = fill(-1, Nv)
    idx = zeros(Int, Nv)
    for v in 0:(Nv - 1)
        if find_nn_bounded(L, rows[v + 1], true, cutoff * cutoff) >= 0
            remap[excl_next + 1] = v
            idx[v + 1] = excl_next
            excl_next -= 1
        else
            push!(L.map, rows[v + 1][1] => v)
            remap[incl_next + 1] = v
            idx[v + 1] = incl_next
            incl_next += 1
        end
    end
    for v in (Nv - 1):-1:incl_next
        u = remap[v + 1]
        idx[u + 1] = idx[find_nn_bounded(L, rows[u + 1], false, 0.0) + 1]
    end
    kept = remap[1:incl_next]
    return S[kept .+ 1, :], idx, kept
end

# prepare_cdt_input: constraint segments from an m × 2 matrix of index pairs
# or an m × 1 chain of indices (negative indices break the chain), with
# group labels carried forward from the last given.
function prepare_cdt_input(segm0::AbstractMatrix{<:Integer}, grp::AbstractVector{<:Integer})
    out = NTuple{3, Int}[]
    g = 0
    if size(segm0, 2) == 1
        v1 = -1
        for i in 0:(size(segm0, 1) - 1)
            v0, v1 = v1, Int(segm0[i + 1, 1])
            i < length(grp) && (g = Int(grp[i + 1]))
            (v0 >= 0 && v1 >= 0) && push!(out, (v0, v1, g))
        end
    elseif size(segm0, 2) == 2
        for i in 0:(size(segm0, 1) - 1)
            v0, v1 = Int(segm0[i + 1, 1]), Int(segm0[i + 1, 2])
            i < length(grp) && (g = Int(grp[i + 1]))
            (v0 >= 0 && v1 >= 0) && push!(out, (v0, v1, g))
        end
    end
    return out
end

"""
    fmesher_rcdt(loc; tv, boundary, interior, boundary_grp, interior_grp,
                 cutoff = 1e-12, sphere_tolerance = 1e-7, cet_sides = 8,
                 cet_margin = -0.1, rcdt = true, rcdt_min_angle = 21,
                 rcdt_max_edge = -1, quality, rcdt_max_n0 = -1,
                 rcdt_max_n1 = -1, delaunay = true, compat = false,
                 exact_predicates = false)

fmesher's `fmesher_rcdt()`: a refined constrained Delaunay triangulation of
the points `loc` (rows), with 0-based indices as in fmesher's C++ interface.
`boundary` and `interior` are `m × 2` matrices of segments or `m × 1`
chains; `quality` holds per-point limits on edge lengths. Points on a sphere
centred at the origin are triangulated on it (manifold `"S2"`), others in the
plane (`z = 0`). Without `tv`, the triangulation starts from a convex
enclosure of `cet_sides` sides (CET; on the sphere, a cap bounded by great
circles, or the whole sphere), the constraint segments are inserted, then
the points, the triangles outside the boundary are removed and, if
`rcdt_max_edge > 0`, the triangulation is refined.

The triangulation is that of fmesher with the fixes of the fork
`ecorecipes/fmesher` (its branch `reference`):

* a vertex that `cutoff` merges points into keeps the smallest of their
  `quality` limits (fix 014; official fmesher gives the limits to the wrong
  vertices);
* each of a point's barycentric coordinates is checked before it is inserted
  (013);
* a segment too short to split stops being split (017);
* a vertex counts as on a constraint segment if its distance from the
  segment's line is within rounding of the coordinates (038; official
  fmesher's absolute tolerance misses such vertices with coordinates in the
  thousands, and adds crossing points at the same place for ever);
* on the sphere, the barycentric coordinates are gnomonic (012), three
  formulas that assume radius 1 are corrected (032 to 034), and a point is
  not inserted where a vertex already is (035).

`compat = true` reproduces that build bit for bit (its floating-point
predicates and the C library); otherwise the orientation predicates are
exact. Where fmesher would loop for ever, the port throws a
[`RefinementError`](@ref IntegratedNestedLaplaceApproximation.FmesherRCDT.RefinementError).
`exact_predicates = true` (in either mode) makes the predicates exact and
the Delaunay test the in-circle determinant's sign, without fmesher's
absolute tolerance, which at coordinate scales around 1e-4 accepts every
edge; triangulations then do not depend on the scale (the fork's fixes 006
and 016, which its branch `reference` leaves out).

Returns the vertices `s` (`n × 3`), triangles `tv`, neighbours `tt` and
`tti`, the boundary and interior segments with their groups, `idx` (each
input point's vertex, or -1) and the manifold.
"""
function fmesher_rcdt(loc::AbstractMatrix{<:Real}; tv = nothing, boundary = nothing, interior = nothing,
                      boundary_grp = nothing, interior_grp = nothing, cutoff::Real = 1e-12,
                      sphere_tolerance::Real = 1e-7, cet_sides::Integer = 8, cet_margin::Real = -0.1,
                      rcdt::Bool = true, rcdt_min_angle::Real = 21, rcdt_max_edge::Real = -1.0, quality = nothing,
                      rcdt_max_n0::Integer = -1, rcdt_max_n1::Integer = -1, delaunay::Bool = true,
                      compat::Bool = false, system_libm::Bool = compat, exact_predicates::Bool = false)
    S0 = Matrix{Float64}(loc)
    n0 = size(S0, 1)
    max_edge = Float64(rcdt_max_edge)
    q = fill(max_edge, n0)
    if quality !== nothing
        for r in 1:min(length(quality), n0)
            q[r] = Float64(quality[r])
        end
    end
    as_matrix(x) = x isa AbstractVector ? reshape(x, :, 1) : x
    bnd = boundary === nothing ? NTuple{3, Int}[] :
          prepare_cdt_input(as_matrix(boundary), boundary_grp === nothing ? [1] : boundary_grp)
    int = interior === nothing ? NTuple{3, Int}[] :
          prepare_cdt_input(as_matrix(interior), interior_grp === nothing ? [1] : interior_grp)
    S, idx, kept = filter_locations(S0, Float64(cutoff))
    # Each kept vertex takes the smallest limit of the points merged into it
    # (fork fix 014).
    merged = merged_limits(q, idx, length(kept))
    remap(c) = (idx[c[1] + 1], idx[c[2] + 1], c[3])
    bnd, int = map(remap, bnd), map(remap, int)
    M = Mesh(compat, system_libm, exact_predicates)
    (n0 > 0 && size(S0, 2) < 2) && throw(ArgumentError("fmesher_rcdt needs 2 or 3 coordinates"))
    S_append!(M, [(S[i, 1], S[i, 2], size(S, 2) >= 3 ? S[i, 3] : 0.0) for i in axes(S, 1)])
    auto_type!(M, Float64(sphere_tolerance))
    if tv !== nothing
        TV_append!(M, [(idx[tv[t, 1] + 1], idx[tv[t, 2] + 1], idx[tv[t, 3] + 1]) for t in axes(tv, 1)])
    end
    MC = MeshC(M)
    MC.offcenter = true
    if !delaunay || !(M.type == PLANE || M.type == SPHERE)
        delaunay && prune_exterior!(MC)
        invalidate_unused!(M, idx)
        make_boundary_segments!(MC)
    else
        if nT(M) == 0 && !CET!(MC, Int(cet_sides), Float64(cet_margin))
            return rcdt_output(MC, idx; segments = false)
        end
        isempty(bnd) || CDT_boundary!(MC, bnd)
        isempty(int) || CDT_interior!(MC, int)
        DT!(MC, 0:(size(S, 1) - 1))
        prune_exterior!(MC)
        invalidate_unused!(M, idx)
        if rcdt && max_edge > 0
            # fmesher passes the limits in input order, although the points
            # have been renumbered by filter_locations (and the limits of the
            # left-out points stay in place); ExactNumerics remaps them.
            RCDT!(MC, Float64(rcdt_min_angle), max_edge, merged, Int(rcdt_max_n0), Int(rcdt_max_n1))
        end
    end
    return rcdt_output(MC, idx)
end

# As fmesher_rcdt with the fork's fix 014: a vertex's limit is unset (-1)
# until a point merged into it gives one, and a smaller one replaces it.
function merged_limits(q::Vector{Float64}, idx::Vector{Int}, nkept::Int)
    limits = fill(-1.0, nkept)
    for v in eachindex(idx)
        w = idx[v] + 1
        (limits[w] < 0.0 || q[v] < limits[w]) && (limits[w] = q[v])
    end
    return limits
end

function invalidate_unused!(M::Mesh, idx::Vector{Int})
    for v in eachindex(idx)
        if idx[v] >= 0 && (idx[v] >= nV(M) || isempty(M.VT[idx[v] + 1]))
            idx[v] = -1
        end
    end
    return idx
end

function rcdt_output(MC::MeshC, idx::Vector{Int}; segments::Bool = true)
    M = MC.M
    use_VT!(M, true)
    s = [vertex(M, v)[k] for v in 0:(nV(M) - 1), k in 1:3]
    tvm = [tv(M, t, k) for t in 0:(nT(M) - 1), k in 0:2]
    ttm = [tt(M, t, k) for t in 0:(nT(M) - 1), k in 0:2]
    ttim = [tti(M, t, k) for t in 0:(nT(M) - 1), k in 0:2]
    bnd, bgrp = segments ? extract_segments(MC, MC.boundary) : (NTuple{2, Int}[], Int[])
    int, igrp = segments ? extract_segments(MC, MC.interior) : (NTuple{2, Int}[], Int[])
    pairs(x) = [p[k] for p in x, k in 1:2]
    manifold = M.type == PLANE ? "R2" : M.type == SPHERE ? "S2" : "M2"
    return (s = s, tv = tvm, tt = ttm, tti = ttim, segm_bnd_idx = pairs(bnd), segm_bnd_grp = bgrp,
            segm_int_idx = pairs(int), segm_int_grp = igrp, idx = idx, manifold = manifold)
end
