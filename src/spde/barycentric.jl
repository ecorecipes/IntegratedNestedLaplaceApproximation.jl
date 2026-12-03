# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Barycentric coordinates of points in the simplices of meshes and lattices:
# fmesher's fm_bary, fm_bary_loc and fm_bary_simplex (R/bary.R) and its C++
# fmesher_bary, fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes, over the package's point
# location (fmesher's locator under INLACompat).
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    barycentric_coordinates(mesh, points; numerics = ExactNumerics())
    barycentric_coordinates(mesh::IntervalMesh, x; method = :linear, restricted = false, numerics)
    barycentric_coordinates(c::SpaceCollection, points; index, kwargs...)

The simplex of a mesh or lattice that contains each point, and the point's
barycentric coordinates in it (fmesher's `fm_bary`): a named tuple of
`index`, each point's simplex (0 if it is in none or has a missing
coordinate), and `where`, a row of coordinates per point (`NaN` without a
simplex), in the order of the simplex's vertices ([`simplices`](@ref)).
[`barycentric_points`](@ref) goes back to the points.

* [`TriangleMesh`](@ref) (`points` a `k × 2` matrix) and [`SphereMesh`](@ref)
  (`k × 3`, put onto the mesh's sphere first, as fmesher's `fm_onto_mesh`):
  the triangles, with coordinates clamped at zero and renormalised, as
  fmesher's are. Under [`INLACompat`](@ref) they are fmesher's bit for bit
  (its point location and arithmetic); under [`ExactNumerics`](@ref) a point
  exactly on an edge or at a vertex (by exact orientation tests) has exact
  zeros for the other vertices.
* [`IntervalMesh`](@ref) (`x` a vector): the knot intervals and the weights
  `(1 - u, u)` of their ends (`method = :linear`; with `restricted`, `u`
  clamped to `[0, 1]` off a cyclic mesh, else points beyond the ends
  extrapolate), or the nearest knot with weight 1 (`:nearest`). A cyclic
  mesh wraps round.
* [`Lattice2D`](@ref) (`k × 2`): the cells, numbered with `x` fastest, and
  the bilinear weights of their corners, counter-clockwise from the lower
  left.
* [`LatticeND`](@ref) (`k × d`): the cells and the multilinear weights of
  their corners, in binary order with the first axis fastest.
* [`SpaceCollection`](@ref) (`index`, each point's space by number or name,
  as for [`basis`](@ref)): the coordinates in each point's space, its
  spaces taking `kwargs`, and `space`, the space's number (fmesher's
  `collect.index`; 0 for none).

Points outside a lattice or with missing coordinates, and points of no
space in a collection, have no simplex, as in fmesher with its fork's fixes
011 and 040 (official fmesher fails for them, or misaligns its rows).
"""
function barycentric_coordinates(mesh::TriangleMesh, points; numerics::Numerics = ExactNumerics())
    rows = point_rows(points)
    index, where = zeros(Int, length(rows)), fill(NaN, length(rows), 3)
    compat = numerics isa INLACompat
    loc = compat ? FmesherLocator(mesh) : PointLocator(mesh)
    for (r, s) in enumerate(rows)
        any(isnan, s) && continue
        point = (Float64(s[1]), Float64(s[2]))
        if compat
            t = fm_locate(loc, point)
            t == 0 && continue
            b = barycentric(mesh, t, point)
        else
            found = locate(loc, point)
            found === nothing && continue
            t, b = found
            b = exact_barycentric(mesh, t, point, b)
        end
        index[r] = t
        where[r, :] .= clamped_weights(b)
    end
    return (; index, where)
end

function barycentric_coordinates(mesh::SphereMesh, points; numerics::Numerics = ExactNumerics())
    given, P, loc = sphere_location(mesh, points, numerics)
    index, where = zeros(Int, size(P, 1)), fill(NaN, size(P, 1), 3)
    compat = numerics isa INLACompat
    for r in axes(P, 1)
        s = vertex3(P, r)
        any(isnan, s) && continue
        if compat
            t = fm_locate(loc, s)
            t == 0 && continue
            b = sphere_barycentric(loc.mesh, t, s, numerics)
        else
            found = locate(loc, s)
            found === nothing && continue
            t, b = found
            b = exact_sphere_zeros(loc, t, b, vertex3(given, r))
        end
        index[r] = t
        where[r, :] .= clamped_weights(b)
    end
    return (; index, where)
end

function barycentric_coordinates(c::SpaceCollection, points; index, numerics::Numerics = ExactNumerics(), kwargs...)
    space = collection_index(c, index)
    none = findall(k -> !(1 <= k <= length(c.spaces)), space)
    rows(P, r) = P isa AbstractMatrix ? P[r, :] : P[r]
    parts = map(enumerate(c.spaces)) do (k, s)
        r = findall(==(k), space)
        return r, barycentric_coordinates(s, rows(points, r); numerics, kwargs...)
    end
    width = unique(size(b.where, 2) for (_, b) in parts)
    length(width) == 1 || throw(ArgumentError("the collection's spaces have simplices of different sizes"))
    out = (index = zeros(Int, length(space)), where = fill(NaN, length(space), only(width)), space = space)
    for (r, b) in parts
        out.index[r] = b.index
        out.where[r, :] = b.where
    end
    space[none] .= 0
    return out
end

# fm_bary's coordinates: negative ones set to zero, the rest renormalised.
clamped_weights(b) = (w = max.(b, 0.0); w ./ sum(w))

function barycentric_coordinates(mesh::IntervalMesh, x::AbstractVector{<:Real}; method::Symbol = :linear,
                                 restricted::Bool = false, numerics::Numerics = ExactNumerics())
    method in (:linear, :nearest) || throw(ArgumentError("method must be :linear or :nearest, not :$method"))
    knots, u, index = interval_positions(mesh, x)
    ok = index .> 0
    if method === :nearest
        n = length(mesh.knots)
        for i in findall(ok)
            index[i] += u[i] > 0.5
            iscyclic(mesh) && (index[i] = mod(index[i] - 1, n) + 1)
        end
        return (; index, where = [ok[i] ? 1.0 : NaN for i in eachindex(x), _ in 1:1])
    end
    restricted && !iscyclic(mesh) && (u = clamp.(u, 0.0, 1.0))
    return (; index, where = [ok[i] ? (c == 1 ? 1 - u[i] : u[i]) : NaN for i in eachindex(x), c in 1:2])
end

# Each point's knot interval and its position in it, as fm_bary.fm_mesh_1d
# takes them: knots and points from the first knot, a cyclic mesh's points
# within its period and its knots closed by the period, and the interval by
# R's findInterval(all.inside = TRUE).
function interval_positions(mesh::IntervalMesh, x::AbstractVector{<:Real})
    s = mesh.knots
    knots = s .- s[1]
    period = mesh.interval[2] - mesh.interval[1]
    iscyclic(mesh) && push!(knots, period)
    index, u = zeros(Int, length(x)), fill(NaN, length(x))
    for (r, v) in enumerate(x)
        isnan(v) && continue
        w = iscyclic(mesh) ? mod(v - s[1], period) : v - s[1]
        i = clamp(searchsortedlast(knots, w), 1, length(knots) - 1)
        index[r], u[r] = i, (w - knots[i]) / (knots[i + 1] - knots[i])
    end
    return knots, u, index
end

function barycentric_coordinates(l::Lattice2D, points; numerics::Numerics = ExactNumerics())
    P = lattice_points(points, 2)
    index, where = zeros(Int, size(P, 1)), fill(NaN, size(P, 1), 4)
    for r in axes(P, 1)
        cells, t = lattice_position([l.x, l.y], view(P, r, :))
        cells === nothing && continue
        a, b = t
        index[r] = cells[1] + (cells[2] - 1) * (length(l.x) - 1)
        where[r, :] .= ((1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b)
    end
    return (; index, where)
end

function barycentric_coordinates(l::LatticeND, points; numerics::Numerics = ExactNumerics())
    d = length(l.dims)
    P = lattice_points(points, d)
    index, where = zeros(Int, size(P, 1)), fill(NaN, size(P, 1), 2^d)
    for r in axes(P, 1)
        cells, t = lattice_position(l.axes, view(P, r, :))
        cells === nothing && continue
        index[r] = cells[1] + sum((cells[k] - 1) * prod(l.dims[1:(k - 1)] .- 1) for k in 2:d; init = 0)
        for corner in 0:(2^d - 1)
            value = 1.0
            for k in 1:d
                value *= (corner >> (k - 1)) & 1 == 1 ? t[k] : 1 - t[k]
            end
            where[r, corner + 1] = value
        end
    end
    return (; index, where)
end

# A point's cell along each axis and its position in it, as fmesher's R's
# findInterval(rightmost.closed = TRUE) and diff give them, or nothing for a
# point outside the lattice or with missing coordinates.
function lattice_position(axes_values::AbstractVector{Vector{Float64}}, p)
    any(isnan, p) && return nothing, nothing
    cells = [axis_cell(axes_values[k], Float64(p[k])) for k in eachindex(axes_values)]
    any(iszero, cells) && return nothing, nothing
    t = [(p[k] - axes_values[k][cells[k]]) / (axes_values[k][cells[k] + 1] - axes_values[k][cells[k]])
         for k in eachindex(axes_values)]
    return cells, t
end

"""
    simplices(mesh)
    simplices(mesh, bary)

The simplices of a mesh or lattice, a row of vertex (or node) numbers each
(fmesher's `fm_bary_simplex`): the triangles of a [`TriangleMesh`](@ref) or
[`SphereMesh`](@ref), the knot intervals of an [`IntervalMesh`](@ref) (a
cyclic one's last wrapping round to the first knot), and the cells of a
[`Lattice2D`](@ref) (corners counter-clockwise from the lower left) or
[`LatticeND`](@ref) (corners in binary order, the first axis fastest). With
barycentric coordinates ([`barycentric_coordinates`](@ref)), the rows of
their simplices (zeros where a point has none; a nearest-knot index alone).
"""
simplices(mesh::Union{TriangleMesh, SphereMesh}) = mesh.triangles
function simplices(mesh::IntervalMesh)
    n = length(mesh.knots)
    iscyclic(mesh) && return [c == 1 ? i : mod(i, n) + 1 for i in 1:n, c in 1:2]
    return [c == 1 ? i : i + 1 for i in 1:(n - 1), c in 1:2]
end
function simplices(l::Lattice2D)
    nx, ny = length(l.x), length(l.y)
    cells = [(i, j) for j in 1:(ny - 1) for i in 1:(nx - 1)]
    return [i + di + (j - 1 + dj) * nx for (i, j) in cells, (di, dj) in ((0, 0), (1, 0), (1, 1), (0, 1))]
end
function simplices(l::LatticeND)
    d = length(l.dims)
    stride = cumprod(vcat(1, l.dims[1:(end - 1)]))
    cells = vec(collect(Iterators.product((1:(n - 1) for n in l.dims)...)))
    return [1 + sum((cell[k] - 1 + ((corner >> (k - 1)) & 1)) * stride[k] for k in 1:d)
            for cell in cells, corner in 0:(2^d - 1)]
end

function simplices(mesh::Union{TriangleMesh, SphereMesh, IntervalMesh, Lattice2D, LatticeND}, bary)
    mesh isa IntervalMesh && size(bary.where, 2) == 1 && return reshape(copy(bary.index), :, 1)
    S = simplices(mesh)
    return [i == 0 ? 0 : S[i, c] for i in bary.index, c in axes(S, 2)]
end

"""
    barycentric_points(mesh, bary; numerics = ExactNumerics())

The points of barycentric coordinates ([`barycentric_coordinates`](@ref)) in
a mesh or lattice (fmesher's `fm_bary_loc`): each the weighted sum of its
simplex's vertices (`NaN` without a simplex), on a [`SphereMesh`](@ref)
projected onto its sphere, and of an [`IntervalMesh`](@ref) a vector. A
cyclic interval mesh's last interval wraps round to the first knot one
period later, as in fmesher with its fork's fix 039 (official fmesher ends
it at the first knot itself, so that its points come back elsewhere).
"""
function barycentric_points(mesh::Union{TriangleMesh, SphereMesh, Lattice2D, LatticeND}, bary;
                            numerics::Numerics = ExactNumerics())
    V = mesh isa Union{TriangleMesh, SphereMesh} ? mesh.vertices : mesh.loc
    S = simplices(mesh, bary)
    out = fill(NaN, length(bary.index), size(V, 2))
    for r in eachindex(bary.index), c in axes(V, 2)
        bary.index[r] == 0 && continue
        acc = V[S[r, 1], c] * bary.where[r, 1]
        for k in 2:size(S, 2)
            acc += V[S[r, k], c] * bary.where[r, k]
        end
        out[r, c] = acc
    end
    mesh isa SphereMesh || return out
    ok = bary.index .> 0
    radius = r_mean(r_row_norms(mesh.vertices, numerics))
    out[ok, :] .= out[ok, :] ./ r_row_norms(out[ok, :], numerics) .* radius
    return out
end

function barycentric_points(mesh::IntervalMesh, bary; numerics::Numerics = ExactNumerics())
    s = mesh.knots
    size(bary.where, 2) == 1 && return [i == 0 ? NaN : s[i] for i in bary.index]
    S = simplices(mesh, bary)
    wrap = cyclic_wrap_end(mesh)
    return map(eachindex(bary.index)) do r
        bary.index[r] == 0 && return NaN
        b = iscyclic(mesh) && S[r, 2] == 1 && S[r, 1] == length(s) ? wrap : s[S[r, 2]]
        return s[S[r, 1]] * bary.where[r, 1] + b * bary.where[r, 2]
    end
end
