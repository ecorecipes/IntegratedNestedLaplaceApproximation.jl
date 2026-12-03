# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Bases of 1-D meshes of degree 0 and the derivatives of degree-0 and -1
# bases (fmesher's fm_basis_mesh_1d, R/basis.R, with fm_bary.fm_mesh_1d's
# "nearest" method, R/bary.R), and the derivatives of the bases of 2-D meshes
# (fm_basis_mesh_2d), fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes.
# Docs: docs/src/guide/inlabru_coverage.md.

# The interval of the knots containing x (R's findInterval with all.inside,
# on the knots relative to the first, and on a cyclic mesh modulo its
# length), and x's relative position in it.
function knot_interval(mesh::IntervalMesh, x::Real)
    s = mesh.knots
    k = s .- s[1]
    cyclic = iscyclic(mesh)
    cyclic && push!(k, mesh.interval[2] - mesh.interval[1])
    u = cyclic ? mod(x - s[1], k[end]) : x - s[1]
    i = clamp(searchsortedlast(k, u), 1, length(k) - 1)
    return i, (u - k[i]) / (k[i + 1] - k[i])
end

# fm_bary(method = "nearest"): the nearest knot, the lower one at a midpoint.
function nearest_knot(mesh::IntervalMesh, x::Real)
    i, λ = knot_interval(mesh, x)
    j = i + (λ > 0.5)
    return iscyclic(mesh) ? mod1(j, length(mesh.knots)) : j
end

"""
    basis_derivatives(mesh::IntervalMesh, points; weights = 1, numerics = ExactNumerics())

The projector of a 1-D mesh and its derivatives at `points` (fmesher's
`fm_basis(mesh, points, derivatives = TRUE)`), rows scaled by `weights`, as
a named tuple:

* degree 2: `(A, dA, d2A)`, the quadratic B-splines' first and second
  derivatives (see [`quadratic_bspline`](@ref));
* degree 1: `(A, dA)`, the hat functions' slopes, zero beyond a Neumann end;
* degree 0: `(A, dA)`, fmesher's centred difference at the point's knot `j`, `∓1`
  over the distance between knots `j - 1` and `j + 1` (cyclically on a
  cyclic mesh); a point whose nearest knot is an end of a mesh that is not
  cyclic gets a zero row, as in fmesher with its fork's fix 027 (official
  fmesher gives it wrong rows, or fails).
"""
function basis_derivatives(mesh::IntervalMesh, points::AbstractVector{<:Real}; weights = 1.0,
                           numerics::Numerics = ExactNumerics())
    mesh.degree == 2 && return quadratic_basis_derivatives(mesh, points; weights, numerics)
    w = weights isa Real ? fill(Float64(weights), length(points)) : Float64.(weights)
    t = mesh.degree == 0 ? degree0_terms(mesh, points) : degree1_terms(mesh, points)
    k, m = length(points), nbasis(mesh)
    return (A = nonzero_sparse(t.i, t.j, w[t.i] .* t.x, k, m), dA = nonzero_sparse(t.id, t.jd, w[t.id] .* t.xd, k, m))
end

# A degree-0 mesh's basis: the indicator of the nearest knot.
function degree0_basis(mesh::IntervalMesh, points::AbstractVector{<:Real})
    t = degree0_terms(mesh, points; derivatives = false)
    return nonzero_sparse(t.i, t.j, t.x, length(points), nbasis(mesh))
end

# The entries (i, j, x) of a degree-0 basis and (id, jd, xd) of its
# derivative, before the Dirichlet ends drop their basis functions.
function degree0_terms(mesh::IntervalMesh, points; derivatives::Bool = true)
    s, n = mesh.knots, length(mesh.knots)
    cyclic = iscyclic(mesh)
    i = [r for r in eachindex(points) if !isnan(points[r])]
    j = [nearest_knot(mesh, points[r]) for r in i]
    x = ones(length(i))
    id, jd, xd = Int[], Int[], Float64[]
    if derivatives
        previous = cyclic ? mod1.(j .- 1, n) : j .- 1
        next = cyclic ? mod1.(j .+ 1, n) : j .+ 1
        inside = cyclic ? trues(length(j)) : (previous .>= 1) .& (next .<= n)
        L = mesh.interval[2] - mesh.interval[1]
        dist = [cyclic ? mod(s[next[r]] - s[previous[r]], L) : s[next[r]] - s[previous[r]] for r in findall(inside)]
        id = vcat(i[inside], i[inside])
        jd = vcat(previous[inside], next[inside])
        xd = vcat(-x[inside], x[inside]) ./ vcat(dist, dist)
    end
    return drop_dirichlet(mesh, (; i, j, x, id, jd, xd))
end

# The entries of a degree-1 basis and its derivative (fm_basis_mesh_1d).
function degree1_terms(mesh::IntervalMesh, points)
    s, n = mesh.knots, length(mesh.knots)
    cyclic = iscyclic(mesh)
    rows = [r for r in eachindex(points) if !isnan(points[r])]
    located = [knot_interval(mesh, points[r]) for r in rows]
    current = first.(located)
    next = [cyclic && c == n ? 1 : c + 1 for c in current]
    λ = last.(located)
    L = mesh.interval[2] - mesh.interval[1]
    dist = [cyclic ? (n > 1 ? mod(s[b] - s[a], L) : L) : s[b] - s[a] for (a, b) in zip(current, next)]
    i, j, x = vcat(rows, rows), vcat(current, next), vcat(1 .- λ, λ)
    xd = vcat(fill(-1.0, length(rows)), fill(1.0, length(rows))) ./ vcat(dist, dist)
    t = drop_dirichlet(mesh, (; i, j, x, id = copy(i), jd = copy(j), xd))
    i, j, x, xd = t.i, t.j, t.x, t.xd
    m = nbasis(mesh)
    # At a Neumann end the derivative is zero, and the value constant, beyond it.
    for (side, (outer, inner)) in ((1, (1, 2)), (2, (m, m - 1)))
        mesh.boundary[side] == :neumann || continue
        beyond = [(j[r] == outer && x[r] > 1) || (j[r] == inner && x[r] < 0) for r in eachindex(j)]
        xd[beyond] .= 0.0
        x[(j .== outer) .& (x .> 1)] .= 1.0
        x[(j .== inner) .& (x .< 0)] .= 0.0
    end
    return (; i, j, x, id = t.id, jd = t.jd, xd)
end

# Dirichlet ends have no basis function: their entries are dropped and the
# rest renumbered.
function drop_dirichlet(mesh::IntervalMesh, t)
    i, j, x, id, jd, xd = t
    if mesh.boundary[1] == :dirichlet
        keep, keepd = j .> 1, jd .> 1
        i, j, x = i[keep], j[keep] .- 1, x[keep]
        id, jd, xd = id[keepd], jd[keepd] .- 1, xd[keepd]
    end
    if mesh.boundary[2] == :dirichlet
        m = nbasis(mesh)
        keep, keepd = j .<= m, jd .<= m
        i, j, x = i[keep], j[keep], x[keep]
        id, jd, xd = id[keepd], jd[keepd], xd[keepd]
    end
    return (; i, j, x, id, jd, xd)
end

"""
    basis_derivatives(mesh::Union{TriangleMesh, SphereMesh}, points; weights = 1, numerics = ExactNumerics())

The projector of a 2-D mesh and the derivatives of its basis functions at
`points` (fmesher's `fm_basis(mesh, points, derivatives = TRUE)`), rows
scaled by `weights`, as a named tuple `(A, dx, dy, dz)`: on the triangle
containing each point, the gradients of the barycentric coordinates, in
R's arithmetic (`dz` is zero on a planar mesh). On a sphere these are the
gradients in the plane of the flat triangle. For a point on an edge, the
triangle is the one the projector's row comes from (fmesher's under
[`INLACompat`](@ref)).
"""
function basis_derivatives(mesh::Union{TriangleMesh, SphereMesh}, points; weights = 1.0,
                           numerics::Numerics = ExactNumerics())
    A = basis(mesh, points; numerics)
    k = size(A, 1)
    w = weights isa Real ? fill(Float64(weights), k) : Float64.(weights)
    V = mesh isa TriangleMesh ? hcat(mesh.vertices, zeros(nvertices(mesh))) : mesh.vertices
    I, J, D = Int[], Int[], NTuple{3, Float64}[]
    for (r, t) in enumerate(point_triangles(mesh, points, numerics))
        t == 0 && continue
        tv = (mesh.triangles[t, 1], mesh.triangles[t, 2], mesh.triangles[t, 3])
        for (v, g) in zip(tv, barycentric_gradients(vertex3(V, tv[1]), vertex3(V, tv[2]), vertex3(V, tv[3])))
            push!(I, r); push!(J, v); push!(D, g .* w[r])
        end
    end
    n = nvertices(mesh)
    d(c) = nonzero_sparse(I, J, [g[c] for g in D], k, n)
    return (A = Diagonal(w) * A, dx = d(1), dy = d(2), dz = d(3))
end

# The gradients of the barycentric coordinates of the vertices of the
# triangle (s1, s2, s3), as fmesher computes them in R: the component nᵢ of
# the next edge orthogonal to the edge opposite vertex i, over |nᵢ|².
function barycentric_gradients(s1, s2, s3)
    e = (s3 .- s2, s1 .- s3, s2 .- s1)
    row_sum(a, b) = (a[1] * b[1] + a[2] * b[2]) + a[3] * b[3]
    return ntuple(3) do i
        a, b = e[i], e[mod1(i + 1, 3)]
        r = row_sum(a, b) / row_sum(a, a)
        nrm = b .- a .* r
        nrm ./ row_sum(nrm, nrm)
    end
end

# The triangle containing each point (0 if none), as the projector locates
# them (see basis).
function point_triangles(mesh::TriangleMesh, points, numerics::Numerics)
    compat = numerics isa INLACompat
    loc = compat ? FmesherLocator(mesh) : PointLocator(mesh)
    return map(point_rows(points)) do s
        any(isnan, s) && return 0
        p = (Float64(s[1]), Float64(s[2]))
        compat && return fm_locate(loc, p)
        found = locate(loc, p)
        return found === nothing ? 0 : first(found)
    end
end

function point_triangles(mesh::SphereMesh, points, numerics::Numerics)
    given = point_rows3(points)
    radius = r_mean(r_row_norms(mesh.vertices, numerics))
    V = mesh.vertices .* (1 / radius)
    compat = numerics isa INLACompat
    P = compat ? (given ./ r_row_norms(given, numerics)) .* radius : given
    P = P ./ r_row_norms(P, numerics)
    loc = compat ? FmesherLocator(SphereMesh(V, mesh.triangles)) : SphereLocator(mesh, V)
    return map(axes(P, 1)) do r
        s = vertex3(P, r)
        any(isnan, s) && return 0
        compat && return fm_locate(loc, s)
        found = locate(loc, s)
        return found === nothing ? 0 : first(found)
    end
end
