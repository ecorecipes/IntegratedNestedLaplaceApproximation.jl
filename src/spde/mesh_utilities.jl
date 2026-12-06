# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Mesh utilities: fmesher's fm_subdivide (with its C++ fmesher_subdivide,
# src/Rcpp_interface.cc), fm_subset, fm_components, fm_bbox, fm_centroids,
# fm_contains, fm_sizes (R's computation and the C++ fmesher_sizes_mesh2d),
# fm_hexagon_lattice and fm_collect (R/mesh.R, R/components.R, R/bbox.R,
# R/evaluator.R, R/fem.R, R/mesh_2d.R, R/collect.R, R/basis.R), fmesher
# 0.8.0.9005 (MPL-2.0). Docs: docs/src/guide/inlabru_coverage.md.

# fm_rcdt_2d_inla(loc, tv, delaunay): fmesher's mesh of given vertices and
# triangles, which its mesh generator keeps in their order (or makes a
# Delaunay triangulation), with the boundary segments it finds; then, as
# fmesher's remap_unused, without the vertices no triangle uses.
function fmesher_triangulation(loc::AbstractMatrix, tv::AbstractMatrix{<:Integer}, crs; delaunay::Bool = false,
                               numerics::Numerics = ExactNumerics())
    r = FmesherRCDT.fmesher_rcdt(unify_coords(loc); tv = tv .- 1, delaunay, compat = numerics isa INLACompat)
    used = falses(size(r.s, 1))
    used[vec(r.tv) .+ 1] .= true
    map_to = zeros(Int, length(used))
    map_to[used] .= 1:count(used)
    remap(i) = i < 0 ? 0 : map_to[i + 1]
    return FmMesh(r.s[used, :], remap.(r.tv), remap.(r.segm_bnd_idx), r.segm_bnd_grp, remap.(r.segm_int_idx),
                  r.segm_int_grp, remap.(r.idx), crs)
end

# The mesh, of the kind of `mesh`, of fmesher's triangulation, with its
# segments.
as_mesh_of(::TriangleMesh, m::FmMesh) = TriangleMesh(m)
as_mesh_of(::SphereMesh, m::FmMesh) = SphereMesh(m)

vertices3(mesh::TriangleMesh) = hcat(mesh.vertices, zeros(nvertices(mesh)))
vertices3(mesh::SphereMesh) = mesh.vertices

"""
    subdivide_mesh(mesh, n = 1; delaunay = false, numerics = ExactNumerics())

Each triangle of a mesh split into `(n + 1)²` equal triangles (fmesher's
`fm_subdivide`), as a named tuple: the new `mesh` (its first vertices the
original ones, then the points along the edges, shared between triangles,
then those inside), and for each of its vertices the `triangle` of the
original mesh it lies in and its barycentric coordinates there (`bary`, a
row each). On a sphere the new points are projected onto it (its mean
radius). `delaunay = true` then swaps edges until the triangulation is a
Delaunay triangulation, as fmesher's mesh generator does. A planar mesh
gets fmesher's boundary segments. With `n < 1` the mesh is returned as it
is.
"""
function subdivide_mesh(mesh::Union{TriangleMesh, SphereMesh}, n::Integer = 1; delaunay::Bool = false,
                        numerics::Numerics = ExactNumerics())
    V, T = vertices3(mesh), mesh.triangles
    nv = size(V, 1)
    if n < 1
        first_triangle = [findfirst(t -> v in view(T, t, :), axes(T, 1)) for v in 1:nv]
        bary = [Float64(T[first_triangle[v], c] == v) for v in 1:nv, c in 1:3]
        return (; mesh, triangle = first_triangle, bary)
    end
    points = [vertex3(V, v) for v in 1:nv]
    triangle, bary = zeros(Int, nv), [(0.0, 0.0, 0.0) for _ in 1:nv]
    origin = Dict{NTuple{3, Int}, Int}()       # (from, to, k) → the edge's k-th point from `from`
    new_triangles = NTuple{3, Int}[]
    s = n + 1
    for t in axes(T, 1)
        tv = (T[t, 1], T[t, 2], T[t, 3])
        grid = zeros(Int, s + 1, s + 1)                  # grid[i + 1, j + 1]: point (i, j) of the triangle
        grid[1, 1], grid[s + 1, 1], grid[1, s + 1] = tv
        for j in 1:3
            triangle[tv[j]] == 0 || continue
            triangle[tv[j]] = t
            bary[tv[j]] = ntuple(c -> Float64(c == j), 3)
        end
        for i in 1:3, k in 0:(n - 1)
            a, b = tv[i], tv[mod1(i + 1, 3)]
            p = get(origin, (b, a, n - 1 - k), 0)
            if p == 0
                push!(points, ntuple(c -> fma(V[a, c], Float64(n - k), V[b, c] * (k + 1)) / s, 3))
                push!(triangle, t)
                push!(bary, ntuple(c -> c == i ? (n - k) / s : c == mod1(i + 1, 3) ? (k + 1) / s : 0.0, 3))
                p = length(points)
            end
            get!(origin, (a, b, k), p)
            if i == 1
                grid[k + 2, 1] = p
            elseif i == 2
                grid[n - k + 1, k + 2] = p
            else
                grid[1, n - k + 1] = p
            end
        end
        for j in 1:(n - 1), i in 1:(n - j)
            k = s - i - j
            push!(points, ntuple(c -> fma(V[tv[3], c], Float64(j), fma(V[tv[1], c], Float64(k), V[tv[2], c] * i)) / s, 3))
            push!(triangle, t)
            push!(bary, (k / s, i / s, j / s))
            grid[i + 1, j + 1] = length(points)
        end
        for j in 0:n
            for i in 0:(n - j)
                push!(new_triangles, (grid[i + 1, j + 1], grid[i + 2, j + 1], grid[i + 1, j + 2]))
            end
            for i in 0:(n - j - 1)
                push!(new_triangles, (grid[i + 2, j + 2], grid[i + 1, j + 2], grid[i + 2, j + 1]))
            end
        end
    end
    loc = [p[c] for p in points, c in 1:3]
    if mesh isa SphereMesh
        # R's mean(rowSums(loc^2)^0.5), and each point scaled onto it.
        radius = r_mean(r_row_norms(V, numerics))
        loc = loc .* (radius ./ r_row_norms(loc, numerics))
    end
    tv = [t[c] for t in new_triangles, c in 1:3]
    bary = [b[c] for b in bary, c in 1:3]
    m = fmesher_triangulation(loc, tv, mesh.crs; delaunay, numerics)
    # fmesher takes the coordinates of the vertices of its input points.
    return (; mesh = as_mesh_of(mesh, m), triangle = triangle[m.idx_loc], bary = bary[m.idx_loc, :])
end

"""
    submesh(mesh, triangles; numerics = ExactNumerics())

The mesh of a subset of a mesh's triangles (fmesher's `fm_subset`): their
vertices, in their original order, and the triangles renumbered, with
fmesher's boundary segments.
"""
submesh(mesh::Union{TriangleMesh, SphereMesh}, triangles; numerics::Numerics = ExactNumerics()) =
    as_mesh_of(mesh, subset_triangulation(mesh, triangles, mesh.crs, numerics))

function subset_triangulation(mesh, triangles, crs, numerics::Numerics)
    T = mesh.triangles[triangles, :]
    v = sort(unique(vec(T)))
    index = zeros(Int, nvertices(mesh))
    index[v] = eachindex(v)
    return fmesher_triangulation(vertices3(mesh)[v, :], index[T], crs; numerics)
end

"""
    mesh_components(mesh; numerics = ExactNumerics())

The connected parts of a mesh (fmesher's `fm_components`): triangles sharing
an edge are connected. A named tuple of the `component` of each `vertex` and
each `triangle` (numbered from the part with the first triangle), and `info`,
a table of the parts' numbers of vertices (`nV`) and triangles (`nT`) and
areas. Parts that touch at a vertex only are separate; the vertex belongs to
the last, with a warning, as in fmesher.
"""
function mesh_components(mesh::Union{TriangleMesh, SphereMesh}; numerics::Numerics = ExactNumerics())
    T = mesh.triangles
    nt = size(T, 1)
    sharing = Dict{NTuple{2, Int}, Vector{Int}}()
    for t in 1:nt, k in 1:3
        push!(get!(sharing, minmax(T[t, mod1(k + 1, 3)], T[t, mod1(k + 2, 3)]), Int[]), t)
    end
    vertex, triangle = zeros(Int, nvertices(mesh)), zeros(Int, nt)
    component = 0
    while (start = findfirst(iszero, triangle)) !== nothing
        component += 1
        triangle[start] = component
        queue = [start]
        while !isempty(queue)
            t = pop!(queue)
            for k in 1:3, u in sharing[minmax(T[t, mod1(k + 1, 3)], T[t, mod1(k + 2, 3)])]
                triangle[u] == 0 && (triangle[u] = component; push!(queue, u))
            end
        end
        corners = unique(vec(T[triangle .== component, :]))
        shared = filter(v -> vertex[v] > 0, corners)
        isempty(shared) || @warn "Corner-only connected triangles detected (vertices $(join(sort(shared), ", "))); the vertices belong to the last component, as in fmesher."
        vertex[corners] .= component
    end
    ta = fem_blocks(mesh, numerics; boundary = false).ta
    info = DataFrame(component = 1:component, nV = [count(==(c), vertex) for c in 1:component],
                     nT = [count(==(c), triangle) for c in 1:component],
                     area = [r_sum(ta[triangle .== c]) for c in 1:component])
    return (; vertex, triangle, info)
end

"""
    bounding_box(x)

The ranges of the coordinates of a mesh, points (a matrix, a row each),
[`Segments`](@ref), a lattice or a [`Polygon`](@ref) (fmesher's `fm_bbox`),
as `(min, max)` pairs: one for an [`IntervalMesh`](@ref) (its interval),
two for a planar mesh, and three on a sphere, less any trailing coordinates
of zero range (unless all three are).
"""
bounding_box(x::AbstractMatrix{<:Real}) = [extrema(filter(!isnan, Float64.(c))) for c in eachcol(x)]
bounding_box(m::IntervalMesh) = [m.interval]
bounding_box(m::TriangleMesh) = bounding_box(m.vertices)
function bounding_box(m::SphereMesh)
    box = bounding_box(m.vertices)
    ranges = [b[2] - b[1] for b in box]
    all(<=(0), ranges) && return box
    return box[1:max(1, findlast(>(0), ranges))]
end
bounding_box(s::Segments) = bounding_box(s.loc)
bounding_box(l::Union{Lattice2D, LatticeND}) = bounding_box(l.loc)
bounding_box(p::Polygon) = bounding_box(reduce(vcat, p.rings))

"""
    centroids(mesh; numerics = ExactNumerics())

The centroids of a mesh's triangles (fmesher's `fm_centroids`), a row each;
on a sphere projected onto it (the first vertex's radius), in R's
arithmetic.
"""
function centroids(mesh::Union{TriangleMesh, SphereMesh}; numerics::Numerics = ExactNumerics())
    V, T = mesh.vertices, mesh.triangles
    C = (V[T[:, 1], :] .+ V[T[:, 2], :] .+ V[T[:, 3], :]) ./ 3
    mesh isa SphereMesh || return C
    radius = only(r_row_norms(V[1:1, :], numerics))
    return C ./ r_row_norms(C, numerics) .* radius
end

"""
    mesh_contains(polygons, mesh; type = :centroid, numerics = ExactNumerics())

For each [`Polygon`](@ref), the triangles of `mesh` whose centroids it
contains (`type = :centroid`), or the vertices (`:vertex`) (fmesher's
`fm_contains`), as [`integration_points`](@ref) decides for its integration
points: in the polygon's CRS if it has one, by s2's rules on the sphere.
"""
function mesh_contains(polygons, mesh::Union{TriangleMesh, SphereMesh}; type::Symbol = :centroid,
                       numerics::Numerics = ExactNumerics())
    type in (:centroid, :vertex) || throw(ArgumentError("type must be :centroid or :vertex, not :$type"))
    V, T = mesh.vertices, mesh.triangles
    P = type === :centroid ? (V[T[:, 1], :] .+ V[T[:, 2], :] .+ V[T[:, 3], :]) ./ 3 : Matrix{Float64}(V)
    space_crs = mesh.crs
    if mesh isa SphereMesh
        P = P ./ r_row_norms(P, numerics)
        space_crs = CRS(:sphere; numerics)
    end
    rows = collect(axes(P, 1))
    cache = Pair{CRS, Matrix{Float64}}[]
    shapes = polygons isa AbstractVector ? [Polygon(p) for p in polygons] : [Polygon(polygons)]
    return [polygon_members(p, P, rows, space_crs, numerics, cache) for p in shapes]
end

"""
    mesh_sizes(mesh; method = :r, numerics = ExactNumerics())

The sizes of a mesh's triangles and vertices (fmesher's `fm_sizes`): the
triangles' areas (`face`), the lengths of the edges opposite each vertex
(`face_edge`, a row each) and a third of the areas around each vertex
(`vertex`). On a planar mesh `method = :r` computes them as fmesher's R
does, and `:cpp` as its C++; on a sphere the areas are geodesic and the
edges arcs (its C++).
"""
function mesh_sizes(mesh::Union{TriangleMesh, SphereMesh}; method::Symbol = :r, numerics::Numerics = ExactNumerics())
    method in (:r, :cpp) || throw(ArgumentError("method must be :r or :cpp, not :$method"))
    V, T = vertices3(mesh), mesh.triangles
    nt = size(T, 1)
    face, face_edge, vertex = zeros(nt), zeros(nt, 3), zeros(nvertices(mesh))
    if mesh isa TriangleMesh && method === :r
        cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
        rowsum(a) = (a[1] + a[2]) + a[3]
        for t in 1:nt
            s = vertex3(V, T[t, 1]), vertex3(V, T[t, 2]), vertex3(V, T[t, 3])
            e = (s[3] .- s[2], s[1] .- s[3], s[2] .- s[1])
            c = cross(e[1], e[2]) .+ cross(e[2], e[3]) .+ cross(e[3], e[1])
            face[t] = r_square_root(numerics, rowsum(c .* c)) / 6
            for k in 1:3
                face_edge[t, k] = r_square_root(numerics, rowsum(e[k] .* e[k]))
            end
        end
        for k in 1:3, t in 1:nt                  # R sums the sparse matrix's entries slot by slot
            vertex[T[t, k]] += face[t] / 3
        end
        return (; face, face_edge, vertex)
    end
    radius = norm3(vertex3(V, 1))
    for t in 1:nt
        _, e, a, _ = triangle_geometry(mesh, t, numerics)
        face[t] = a
        for k in 1:3
            if mesh isa SphereMesh
                p, q = vertex3(V, T[t, mod1(k + 1, 3)]), vertex3(V, T[t, mod1(k + 2, 3)])
                face_edge[t, k] = 2.0 * radius * fmesher_atan2(numerics, norm3(q .- p), norm3(q .+ p))
            else
                face_edge[t, k] = norm3(e[k])
            end
        end
        for k in 1:3
            vertex[T[t, k]] += face[t] / 3.0
        end
    end
    return (; face, face_edge, vertex)
end

"""
    hexagon_lattice(polygon; edge_len = nothing, buffer = 0.49, align = :origin)

The points of a hexagonal lattice in a [`Polygon`](@ref) (fmesher's
`fm_hexagon_lattice`), or in the region that boundary [`Segments`](@ref)
enclose (a hull of [`nonconvex_hull`](@ref) or [`nonconvex_hulls`](@ref),
fmesher's `fm_extensions`), a row each: rows of points `edge_len` apart (by
default a 250th of the polygon's width), each row shifted by half a step
from the last and `√3/2 edge_len` above it, aligned with the origin
(`:origin`), the centre of the polygon's bounding box (`:bbox`), its
centroid (`:centroid`, as GEOS computes it) or a given point, and at least
`buffer √3/2 edge_len` inside the polygon (fmesher's `buffer_n`). fmesher
takes the inner buffer from GEOS, whose arcs are polygons; here the
distance is exact.
"""
function hexagon_lattice(polygon::Polygon; edge_len = nothing, buffer::Real = 0.49, align = :origin)
    (x0, x1), (y0, y1) = bounding_box(polygon)
    len = Float64(something(edge_len, (x1 - x0) / 250))
    origin = align === :origin ? (0.0, 0.0) : align === :bbox ? ((x0 + x1) / 2, (y0 + y1) / 2) :
             align === :centroid ? polygon_centroid(polygon) :
             align isa Union{Tuple, AbstractVector} ? (Float64(align[1]), Float64(align[2])) :
             throw(ArgumentError("align must be :origin, :bbox, :centroid or a point"))
    h = len * sqrt(3) / 2
    start = (floor((x0 - origin[1]) / len), floor((y0 - origin[2]) / (2 * h)) * 2)
    stop = (ceil((x1 - origin[1]) / len), ceil((y1 - origin[2]) / (2 * h)) * 2)
    n = Int.(stop .- start .+ 1)
    any(iszero, n) && return zeros(0, 2)
    x1s = origin[1] .+ r_seq(start[1] * len, stop[1] * len, n[1])
    x2s = origin[1] .+ r_seq((start[1] + 0.5) * len, (stop[1] - 0.5) * len, n[1] - 1)
    y1s = origin[2] .+ r_seq(start[2] * h, stop[2] * h, (n[2] + 1) ÷ 2)
    y2s = origin[2] .+ r_seq((start[2] + 1) * h, (stop[2] - 1) * h, (n[2] + 1) ÷ 2 - 1)
    P = vcat(hcat(repeat(x1s, length(y1s)), repeat(y1s; inner = length(x1s))),
             hcat(repeat(x2s, length(y2s)), repeat(y2s; inner = length(x2s))))
    d = buffer * h
    inside = [polygon_location((P[i, 1], P[i, 2]), polygon) !== :outside &&
              boundary_distance(polygon, (P[i, 1], P[i, 2])) >= d for i in axes(P, 1)]
    return P[inside, :]
end

hexagon_lattice(boundary::Segments; kwargs...) = hexagon_lattice(enclosed_polygon(boundary); kwargs...)

# The region boundary segments enclose, as one polygon (its parts' rings,
# which the even-odd rule reads as their union).
function enclosed_polygon(boundary::Segments)
    parts = polygons(boundary)
    isempty(parts) && throw(ArgumentError("the segments enclose no region"))
    return length(parts) == 1 ? only(parts) : Polygon(reduce(vcat, [p.rings for p in parts]); crs = boundary.crs)
end

# A polygon's centroid as GEOS's Centroid computes it (sf's st_centroid):
# triangles fanned from the outer ring's first point, holes subtracted.
function polygon_centroid(polygon::Polygon)
    base = (polygon.rings[1][1, 1], polygon.rings[1][1, 2])
    cx = cy = area = 0.0
    depth = ring_depths(polygon.rings)
    for (k, ring) in enumerate(polygon.rings)
        R = size(ring, 1) > 1 && ring[1, :] == ring[end, :] ? ring : vcat(ring, ring[1:1, :])
        sign = ((ring_area2(R) > 0) == iseven(depth[k])) ? -1.0 : 1.0  # GEOS: !isCCW for shells, isCCW for holes
        for i in 1:(size(R, 1) - 1)
            p1, p2 = (R[i, 1], R[i, 2]), (R[i + 1, 1], R[i + 1, 2])
            a2 = (p1[1] - base[1]) * (p2[2] - base[2]) - (p2[1] - base[1]) * (p1[2] - base[2])
            cx += sign * a2 * (base[1] + p1[1] + p2[1])
            cy += sign * a2 * (base[2] + p1[2] + p2[2])
            area += sign * a2
        end
    end
    return (cx / 3 / area, cy / 3 / area)
end

# The distance from a point to the nearest edge of a polygon's rings.
function boundary_distance(polygon::Polygon, (x, y))
    best = Inf
    for ring in polygon.rings, i in axes(ring, 1)
        j = i == size(ring, 1) ? 1 : i + 1
        ax, ay, bx, by = ring[i, 1], ring[i, 2], ring[j, 1], ring[j, 2]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        u = l2 == 0 ? 0.0 : clamp(((x - ax) * dx + (y - ay) * dy) / l2, 0.0, 1.0)
        best = min(best, hypot(x - (ax + u * dx), y - (ay + u * dy)))
    end
    return best
end

"""
    SpaceCollection(spaces...)
    SpaceCollection(; name = space, ...)

A collection of function spaces of the same kind, such as meshes of
separate regions (fmesher's `fm_collect`): its basis functions are those of
each space in turn, so that its projector is block diagonal, and its finite
element matrices are the spaces' as blocks ([`fem_matrices`](@ref)`(c,
order)`). [`basis`](@ref) takes points and, for each, the space it belongs
to (`index`, its number or name); points of no space give zero rows.
"""
struct SpaceCollection{T <: Tuple} <: AbstractMesh
    spaces::T
    names::Vector{Symbol}
    function SpaceCollection(spaces::Tuple, names::Vector{Symbol})
        isempty(spaces) && throw(ArgumentError("a collection needs a space"))
        length(unique(manifold_dim.(spaces))) == 1 || throw(ArgumentError("the spaces of a collection must be of one kind"))
        return new{typeof(spaces)}(spaces, names)
    end
end

SpaceCollection(spaces::AbstractMesh...) = SpaceCollection(spaces, Symbol[])
SpaceCollection(; spaces...) = SpaceCollection(Tuple(values(spaces)), collect(Symbol, keys(spaces)))

nbasis(c::SpaceCollection) = sum(nbasis, c.spaces)
manifold_dim(c::SpaceCollection) = manifold_dim(first(c.spaces))

# Each point's space in a collection, by its number or name (0 for no name).
collection_index(c::SpaceCollection, index) =
    [i isa Integer ? Int(i) : something(findfirst(==(Symbol(i)), c.names), 0) for i in index]

function basis(c::SpaceCollection, points; index, numerics::Numerics = ExactNumerics())
    space = collection_index(c, index)
    rows(P, r) = P isa AbstractMatrix ? P[r, :] : P[r]
    offset = cumsum([0; [nbasis(s) for s in c.spaces]])
    I, J, X = Int[], Int[], Float64[]
    for (k, s) in enumerate(c.spaces)
        r = findall(==(k), space)
        isempty(r) && continue
        A = basis(s, rows(points, r); numerics)
        i, j, x = findnz(A)
        append!(I, r[i]); append!(J, j .+ offset[k]); append!(X, x)
    end
    return sparse(I, J, X, length(space), nbasis(c))
end

function fem_matrices(c::SpaceCollection, order::Integer = 2; numerics::Numerics = ExactNumerics())
    fems = [fem_matrices(s, order; numerics) for s in c.spaces]
    block(name) = blockdiag((sparse(getproperty(f, name)) for f in fems)...)
    gs = (Symbol(:g, k) => block(Symbol(:g, k)) for k in 1:order)
    out = (; cc = block(:cc), c0 = block(:c0), c1 = block(:c1), gs...)
    all(f -> hasproperty(f, :va), fems) || return out
    return (; out..., va = reduce(vcat, [f.va for f in fems]), ta = reduce(vcat, [f.ta for f in fems]))
end
