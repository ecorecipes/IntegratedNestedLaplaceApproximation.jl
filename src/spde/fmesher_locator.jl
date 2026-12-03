# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# fmesher's point location in planar and spherical triangle meshes
# (TriangleLocator, locator.cc; Mesh::locate_point, mesh.cc), for INLACompat
# projectors: candidate triangles come from a segment tree over the x-extents
# of the triangles' bounding boxes with interval trees over their y-extents
# (trees.h), and from each candidate fmesher walks towards the point. The first
# triangle whose barycentric coordinates are all ≥ -10⁻¹⁴ is the point's (on
# the sphere, of those on the point's side of the triangle's plane); if no
# walk ends in one, the first such candidate (the fork's fix 007). For a
# point on an edge or a vertex this choice decides which rounding residuals
# appear in its row of the projector. Docs: docs/src/guide/inlabru_coverage.md.

# fmesher's tolerance for orientation tests (mesh.h).
const MESH_EPSILON = 1e-15

# fmesher's orientation predicate: the sign of the determinant of
# (a - c, b - c), positive when (a, b, c) is counter-clockwise. fmesher uses
# Shewchuk's adaptive predicates but never initialises them (exactinit_t
# exactinit_init(); in predicates.cc declares a function), so the error bounds
# are zero and the result is always the plain floating-point determinant.
fm_orient2d(a, b, c) = (a[1] - c[1]) * (b[2] - c[2]) - (a[2] - c[2]) * (b[1] - c[1])

# Its 3-D predicate likewise: the determinant of (a - d, b - d, c - d), with
# the multiply-adds the reference build (clang, arm64) contracts.
function fm_orient3d(a, b, c, d)
    adx, bdx, cdx = a[1] - d[1], b[1] - d[1], c[1] - d[1]
    ady, bdy, cdy = a[2] - d[2], b[2] - d[2], c[2] - d[2]
    adz, bdz, cdz = a[3] - d[3], b[3] - d[3], c[3] - d[3]
    return fma(cdz, adx * bdy - bdx * ady, fma(adz, bdx * cdy - cdx * bdy, bdz * (cdx * ady - adx * cdy)))
end

# fmesher's interval tree over the y-extents of a set of bounding boxes: a
# balanced binary tree (heap layout, 0-based) of the sorted breakpoints; each
# box is stored at the highest node whose breakpoint it covers, listed by
# increasing lower end (L) and by decreasing upper end (R), ties in insertion
# order.
struct FmIntervalTree
    mid::Vector{Float64}
    L::Vector{Vector{Int}}
    R::Vector{Vector{Int}}
end

# std::set's sorted unique values (−0.0 and 0.0 are one value).
function fm_breakpoints(values)
    v = sort(values; lt = <)
    out = Float64[]
    for x in v
        (isempty(out) || out[end] != x) && push!(out, x)
    end
    return out
end

fm_isleaf(i, n) = 2i + 1 >= n

function fm_interval_tree(boxes::AbstractVector{Int}, lo::AbstractVector{Float64}, hi::AbstractVector{Float64})
    bp = fm_breakpoints(vcat(lo[boxes], hi[boxes]))
    n = length(bp)
    mid = zeros(n)
    k = Ref(1)
    function assign(i)
        i >= n && return
        if fm_isleaf(i, n)
            mid[i + 1] = bp[k[]]
            k[] < length(bp) && (k[] += 1)
        else
            assign(2i + 1)
            mid[i + 1] = bp[k[]]
            k[] < length(bp) && (k[] += 1)
            assign(2i + 2)
        end
    end
    assign(0)
    sets = [Int[] for _ in 1:n]
    for b in boxes
        i = 0
        while i < n
            if lo[b] <= mid[i + 1] && hi[b] >= mid[i + 1]
                push!(sets[i + 1], b)
                break
            elseif hi[b] < mid[i + 1]
                i = 2i + 1
            elseif lo[b] > mid[i + 1]
                i = 2i + 2
            else
                break
            end
        end
    end
    L = [sort(s; by = b -> lo[b], lt = <, alg = MergeSort) for s in sets]
    R = [sort(s; by = b -> hi[b], lt = >, alg = MergeSort) for s in sets]
    return FmIntervalTree(mid, L, R)
end

# The boxes containing y, in fmesher's search order: along the path from the
# root (left if y ≤ mid), the L prefix with lower end ≤ y or the R prefix with
# upper end ≥ y. Returns the first nonzero f(box), or 0.
function fm_search(f, tree::FmIntervalTree, y::Float64, lo, hi)
    i, n = 0, length(tree.mid)
    while i < n
        if y <= tree.mid[i + 1]
            for b in tree.L[i + 1]
                lo[b] <= y || break
                r = f(b)
                r == 0 || return r
            end
            i = 2i + 1
        else
            for b in tree.R[i + 1]
                hi[b] >= y || break
                r = f(b)
                r == 0 || return r
            end
            i = 2i + 2
        end
    end
    return 0
end

# fmesher's segment tree over the x-extents: 2k - 3 nodes for k breakpoints,
# each node an interval [left, right] split at mid; a box is stored at the
# highest nodes it covers (or at the leaves it overlaps), in a tree over the
# next coordinate's extents (`S`): an interval tree over the y-extents for
# triangles, and for tetrahedra a segment tree over the y-extents with
# interval trees over the z-extents (fmesher's SegmentTree<SegmentTree<
# IntervalTree>>), built from the boxes in the order they were stored.
struct FmSegmentTree{S}
    left::Vector{Float64}
    mid::Vector{Float64}
    right::Vector{Float64}
    sub::Vector{Union{Nothing, S}}
end

fm_segment_tree(xlo, xhi, ylo, yhi) =
    fm_segment_tree(collect(eachindex(xlo)), xlo, xhi, s -> fm_interval_tree(s, ylo, yhi), FmIntervalTree)

function fm_segment_tree(boxes::AbstractVector{Int}, xlo, xhi, subtree, S::Type)
    bp = fm_breakpoints(vcat(xlo[boxes], xhi[boxes]))
    nb = length(bp)
    n = nb == 0 ? 0 : nb == 1 ? 1 : 2nb - 3
    left, mid, right = zeros(n), zeros(n), zeros(n)
    k = Ref(1)
    function assign(i)
        i >= n && return
        left[i + 1] = bp[k[]]
        if fm_isleaf(i, n)
            k[] < nb && (k[] += 1)
            mid[i + 1] = bp[k[]]
        else
            assign(2i + 1)
            mid[i + 1] = bp[k[]]
            assign(2i + 2)
        end
        right[i + 1] = bp[k[]]
    end
    assign(0)
    stored = [Int[] for _ in 1:n]
    function distribute(i, b)
        i >= n && return false
        if xlo[b] <= left[i + 1] && xhi[b] >= right[i + 1]
            push!(stored[i + 1], b)
        elseif xlo[b] <= right[i + 1] && xhi[b] >= left[i + 1]
            l = distribute(2i + 1, b)
            r = distribute(2i + 2, b)
            (l || r) || push!(stored[i + 1], b)
        end
        return true
    end
    for b in boxes
        distribute(0, b)
    end
    sub = Union{Nothing, S}[isempty(s) ? nothing : subtree(s) for s in stored]
    return FmSegmentTree{S}(left, mid, right, sub)
end

# The boxes containing the point (x, rest...), in fmesher's search order: at
# each node on the path from the root (left if x ≤ mid), those of its tree
# over the next coordinates.
function fm_search(f, tree::FmSegmentTree, x::Float64, rest...)
    i, n = 0, length(tree.mid)
    while i < n
        sub = tree.sub[i + 1]
        if sub !== nothing
            r = fm_search(f, sub, rest...)
            r == 0 || return r
        end
        i = x <= tree.mid[i + 1] ? 2i + 1 : 2i + 2
    end
    return 0
end

"""
    FmesherLocator(mesh)

fmesher's point locator for a planar [`TriangleMesh`](@ref) or a
[`SphereMesh`](@ref): the triangle neighbours (`TT`, as fmesher's
`rebuildTT`) and the bounding-box search tree of `TriangleLocator`.
[`fm_locate`](@ref) finds points as fmesher does.
"""
struct FmesherLocator{M <: AbstractMesh}
    mesh::M
    TT::Matrix{Int}               # the triangle across the edge opposite each vertex, 0 on the boundary
    tree::FmSegmentTree{FmIntervalTree}
    ylo::Vector{Float64}
    yhi::Vector{Float64}
end

function FmesherLocator(mesh::AbstractMesh)
    T = mesh.triangles
    nt = size(T, 1)
    TT = zeros(Int, nt, 3)
    edges = Dict{NTuple{2, Int}, Int}()
    for t in 1:nt, k in 0:2                      # fmesher's two passes over the directed edges
        a, b = T[t, mod(k + 1, 3) + 1], T[t, mod(k + 2, 3) + 1]
        TT[t, k + 1] = get(edges, (b, a), 0)
        haskey(edges, (a, b)) || (edges[(a, b)] = t)
    end
    for t in 1:nt, k in 0:2
        TT[t, k + 1] == 0 || continue
        a, b = T[t, mod(k + 1, 3) + 1], T[t, mod(k + 2, 3) + 1]
        TT[t, k + 1] = get(edges, (b, a), 0)
    end
    boxes = [fm_bounding_box(mesh, t) for t in 1:nt]
    xlo, xhi = [b[1][1] for b in boxes], [b[2][1] for b in boxes]
    ylo, yhi = [b[1][2] for b in boxes], [b[2][2] for b in boxes]
    return FmesherLocator(mesh, TT, fm_segment_tree(xlo, xhi, ylo, yhi), ylo, yhi)
end

# Mesh::triangleBoundingBox: the extents of the vertices, compared in
# fmesher's order (on the sphere, see sphere.jl).
fm_min3(a, b, c) = a < b ? (a < c ? a : c) : (c < b ? c : b)
fm_max3(a, b, c) = a > b ? (a > c ? a : c) : (c > b ? c : b)
fm_box(s0, s1, s2) = (map(fm_min3, s0, s1, s2), map(fm_max3, s0, s1, s2))

function fm_bounding_box(mesh::TriangleMesh, t::Integer)
    V, T = mesh.vertices, mesh.triangles
    return fm_box(vertex(V, T[t, 1]), vertex(V, T[t, 2]), vertex(V, T[t, 3]))
end

# fmesher's darts: triangle t (0 for a null dart), vertex index vi ∈ 0:2 and
# direction ±1; the dart runs from vertex vi along the edge to vi + edir.
struct FmDart
    t::Int
    vi::Int
    edir::Int
end

dart_v(L::FmesherLocator, d::FmDart) = L.mesh.triangles[d.t, d.vi + 1]
dart_vo(L::FmesherLocator, d::FmDart) = L.mesh.triangles[d.t, mod(d.vi + 3 + d.edir, 3) + 1]
on_boundary(L::FmesherLocator, d::FmDart) = L.TT[d.t, mod(d.vi + 3 - d.edir, 3) + 1] == 0
alpha0(d::FmDart) = FmDart(d.t, mod(d.vi + 3 + d.edir, 3), -d.edir)
alpha1(d::FmDart) = FmDart(d.t, d.vi, -d.edir)
function alpha2(L::FmesherLocator, d::FmDart)
    v = dart_v(L, d)
    t = L.TT[d.t, mod(d.vi + 3 - d.edir, 3) + 1]
    t == 0 && return d
    vi = findfirst(==(v), view(L.mesh.triangles, t, :))
    vi === nothing && return d
    return FmDart(t, vi - 1, -d.edir)
end
orbit2(d::FmDart) = FmDart(d.t, mod(d.vi + 3 + d.edir, 3), d.edir)
orbit2rev(d::FmDart) = FmDart(d.t, mod(d.vi + 3 - d.edir, 3), d.edir)
orbit0rev(L::FmesherLocator, d::FmDart) = (d2 = alpha2(L, d); d2.t != d.t ? alpha1(d2) : d2)
orbit1(L::FmesherLocator, d::FmDart) = (d2 = alpha2(L, d); d2.t != d.t ? alpha0(d2) : d2)

# Mesh::inLeftHalfspace (on the sphere, see sphere.jl).
fm_point(L::FmesherLocator{TriangleMesh}, v::Integer) = vertex(L.mesh.vertices, v)
in_left_halfspace(::FmesherLocator{TriangleMesh}, s0, s1, s) = fm_orient2d(s0, s1, s)
dart_halfspace(L::FmesherLocator, d::FmDart, s) =
    in_left_halfspace(L, fm_point(L, dart_v(L, d)), fm_point(L, dart_v(L, orbit2(d))), s)
halfspace(L::FmesherLocator, s0, s1, v::Integer) = in_left_halfspace(L, s0, s1, fm_point(L, v))

# Mesh::find_path_direction: the edge, seen from the dart's vertex, through
# which the straight path to s leaves the triangles around that vertex (a null
# dart if s is in the starting triangle or not found).
function find_path_direction(L::FmesherLocator, d0::FmDart, s)
    v0 = dart_v(L, d0)
    s0 = fm_point(L, v0)
    d = orbit0rev(L, d0)
    while d != d0 && !on_boundary(L, d)
        d = orbit0rev(L, d)
    end
    d00 = d
    d = orbit2(d)
    onleft0 = halfspace(L, s0, s, dart_v(L, d)) >= -MESH_EPSILON
    onleft2 = dart_halfspace(L, d, s) >= -MESH_EPSILON
    d = orbit2(d)
    onleft1 = halfspace(L, s0, s, dart_v(L, d)) >= -MESH_EPSILON
    while !(!onleft0 && onleft1) && !on_boundary(L, d)
        d = orbit0rev(L, d)
        if dart_v(L, d) == dart_vo(L, d00)
            return onleft2 ? d : FmDart(0, 0, 1)
        end
        onleft0 = onleft1
        onleft2 = onleft2 && dart_halfspace(L, d, s) >= -MESH_EPSILON
        d = orbit2(d)
        onleft1 = halfspace(L, s0, s, dart_v(L, d)) >= -MESH_EPSILON
    end
    return !onleft0 && onleft1 ? orbit2rev(d) : FmDart(0, 0, 1)
end

# Mesh::locate_point (trace_path): walk from the triangle of d0 towards s; the
# dart of the triangle reached, or a null dart at the boundary.
function locate_point(L::FmesherLocator, d0::FmDart, s)
    dh = FmDart(d0.t, d0.vi, 1)
    s0 = fm_point(L, dart_v(L, dh))
    d = find_path_direction(L, dh, s)
    d.t == 0 && return dh                         # in the starting triangle, as fmesher assumes
    dart_halfspace(L, d, s) >= -MESH_EPSILON && return d
    while !on_boundary(L, d)
        d = orbit2rev(orbit1(L, d))
        found = dart_halfspace(L, d, s) >= -MESH_EPSILON
        other = halfspace(L, s0, s, dart_v(L, d)) > 0.0
        d = orbit2rev(d)
        found && dart_halfspace(L, d, s) >= -MESH_EPSILON && return d
        other || (d = orbit2(d))
    end
    return FmDart(0, 0, 1)
end

"""
    fm_locate(locator::FmesherLocator, s)

The triangle that fmesher's `TriangleLocator` assigns to the point `s` (0 if
none): for each candidate triangle from the bounding-box search, in
fmesher's order, walk towards `s` and accept the triangle reached if it
contains `s`: if the barycentric coordinates of `s` in it are all at least
`-10⁻¹⁴` (on the sphere, if `s` is also not behind the triangle: fmesher's
half-plane check). If no walk does, the first candidate that contains `s`,
as fmesher does with its fork's fix 007 (a point on an edge, where every
walk can end in the neighbouring triangle, is not missed).
"""
function fm_locate(L::FmesherLocator, s)
    point = fm_query(L, s)
    contains(t) = fm_in_front(L, t, point) && all(>=(-10.0 * MESH_EPSILON), fm_barycentric(L, t, point))
    found = fm_search(L.tree, point[1], point[2], L.ylo, L.yhi) do t
        d = locate_point(L, FmDart(t, 0, 1), point)
        return d.t != 0 && contains(d.t) ? d.t : 0
    end
    found == 0 || return found
    return fm_search(t -> contains(t) ? t : 0, L.tree, point[1], point[2], L.ylo, L.yhi)
end

fm_query(::FmesherLocator{TriangleMesh}, s) = (Float64(s[1]), Float64(s[2]))
fm_barycentric(L::FmesherLocator{TriangleMesh}, t, s) = barycentric(L.mesh, t, s)
fm_in_front(::FmesherLocator{TriangleMesh}, t, s) = true
