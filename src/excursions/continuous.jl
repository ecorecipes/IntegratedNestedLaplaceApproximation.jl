# Excursion sets, contour credible regions and contour maps on a continuous
# domain (Bolin and Lindgren 2017, Section 3.2; Bolin and Lindgren 2018,
# Sections 2.2 and 3.3): a result's function at the vertices of a
# triangulation, interpolated within its triangles, and the sets where it is
# at least 1 - alpha: the excursions package's `continuous`. Docs:
# docs/src/guide/excursions.md.

"""
    ContinuousSets

The result of [`continuous_sets`](@ref):

* `M`: the sets on the continuous domain, each a `Polygon` (of one or
  more parts, with holes) by label, as the discrete results' `M` labels
  nodes: for a contour map, the parts of the level sets `G_k` in the contour
  avoiding set at credibility `1 - alpha` (labels `0` to `K`); for
  [`Excursions`](@ref), the positive (`1`) or negative (`0`) excursion set,
  or the contour avoiding sets above (`1`) and below (`0`) `u`; and, with
  `credible = true`, the rest of the domain (`-1`), the contour credible
  region (for an excursion set its complement). Only sets that are not
  empty are present;
* `geometry`: the triangulation, each triangle split into four
  `subdivisions` times (R's `F.geometry`);
* `F`: the interpolated function (excursion, contour avoidance, contour or
  contour map function) at the vertices of `geometry`, `NaN` outside the
  domain;
* `G`: the level set of the vertices of `geometry` (`1` everywhere for a
  positive excursion set, `0` for a negative one), `-1` between level sets
  and outside the domain;
* `P0`: for a contour map, the quality measure `P0`, the mean of the
  interpolated contour map function over the domain (`NaN` unless `F` was
  computed at every node); `nothing` for excursion sets;
* `alpha` and `interpolation`, as given.
"""
struct ContinuousSets
    M::Dict{Int, Polygon}
    geometry::TriangleMesh
    F::Vector{Float64}
    G::Vector{Int}
    P0::Union{Nothing, Float64}
    alpha::Float64
    interpolation::Symbol
end

function Base.show(io::IO, ::MIME"text/plain", c::ContinuousSets)
    labels = sort!(collect(keys(c.M)); by = k -> (k < 0, k))
    sets = ["$k (area $(round(polygon_area(c.M[k]); sigdigits = 4)))" for k in labels]
    print(io, "ContinuousSets: ", isempty(sets) ? "no sets" : "sets " * join(sets, ", "), " at credibility ",
          1 - c.alpha, " (", c.interpolation, " interpolation)")
    c.P0 === nothing || print(io, "; P0 = ", round(c.P0; sigdigits = 4))
end

# The area of a polygon whose rings are holes when an odd number of the
# others enclose them.
function polygon_area(p::Polygon)
    depth = ring_depths(p.rings)
    return sum((iseven(d) ? 1 : -1) * abs(ring_area2(r)) / 2 for (r, d) in zip(p.rings, depth); init = 0.0)
end

const INTERPOLATIONS = (:log, :linear, :step)

# The function that is interpolated, each entry's level set, and the analysed
# entries: a contour credible region is the complement of the avoiding sets,
# so it interpolates the avoidance function. Excursion sets have one level
# set; the others vanish where a contour separates level sets.
function continuous_source(e::Excursions)
    F = e.type === :contour ? 1 .- e.F : copy(e.F)
    G = e.type === :above ? fill(1, length(F)) : e.type === :below ? fill(0, length(F)) : copy(e.G)
    return (; F, G, nodes = e.nodes, F_limit = e.F_limit, complement = e.type === :contour)
end

function continuous_source(c::ContourMap)
    c.F === nothing && throw(ArgumentError("the contour map has no contour map function: compute it with compute_F"))
    return (; F = copy(c.F), G = copy(c.G), nodes = c.nodes, F_limit = c.F_limit, complement = false)
end

# A lattice's cells split along the diagonal from (i + 1, j) to (i, j + 1),
# its points the vertices in their order.
continuous_triangulation(m::TriangleMesh) = m
function continuous_triangulation(l::Lattice2D)
    d1, d2 = l.dims
    T = zeros(Int, 2 * (d1 - 1) * (d2 - 1), 3)
    t = 0
    for j in 1:(d2 - 1), i in 1:(d1 - 1)
        p = i + (j - 1) * d1
        T[t += 1, :] = [p, p + 1, p + d1]
        T[t += 1, :] = [p + 1, p + d1 + 1, p + d1]
    end
    return TriangleMesh(l.loc, T; crs = l.crs)
end

# The entry of the result at each vertex (0: none).
function vertex_entries(nodes, nv::Integer, n::Integer, analysed::AbstractVector{<:Integer})
    entries = if nodes !== nothing
        collect(Int, nodes)
    elseif n == nv
        collect(1:nv)
    elseif length(analysed) == nv
        collect(Int, analysed)
    else
        throw(DimensionMismatch("the geometry has $nv vertices and the result $n entries ($(length(analysed)) " *
                                "analysed): give the entry of each vertex, `nodes`"))
    end
    length(entries) == nv || throw(DimensionMismatch("nodes must give an entry for each of the $nv vertices"))
    all(k -> 0 <= k <= n, entries) || throw(ArgumentError("nodes must be entries of the result, 1:$n, or 0"))
    return entries
end

"""
    continuous_sets(result, geometry; alpha = result.alpha, interpolation = :log, subdivisions = 1,
                    credible = true, nodes = nothing)

The sets of an [`Excursions`](@ref) or [`ContourMap`](@ref) result on a
continuous domain: the excursions package's `continuous` (Bolin and
Lindgren 2017, Section 3.2). `geometry` is a planar
[`TriangleMesh`](@ref), or a [`Lattice2D`](@ref) whose cells are split into
two triangles (along the diagonal from the corner at `(x[i + 1], y[j])` to
the one at `(x[i], y[j + 1])`); its vertices are the result's nodes.

The result's function (the excursion, contour avoidance, contour or contour
map function) is interpolated within each triangle from its values at the
corners, with barycentric weights `w₁, w₂, w₃`:

* `:log` (the default): `exp(Σₖ wₖ log F(sₖ))`, on target or
  conservative for high credibilities;
* `:linear`: `Σₖ wₖ F(sₖ)`;
* `:step`: `minₖ F(sₖ)`, always conservative.

The sets at credibility `1 - alpha` are where the interpolated function is
at least `1 - alpha`; for `:log` and `:linear` their boundaries within a
triangle are straight. Contour avoidance and contour map functions vanish
where a contour of the mean passes between nodes of different level sets,
so triangles whose corners lie in different level sets are left out of the
sets (they belong to the credible region, as their edges between level sets
do), and so are, for `:log` and `:step`, triangles with a corner where
`F = 0` (they would add sets of no width).

Where a set's boundary crosses a triangle, `:log` and `:linear` need `F` at
its corners outside the set too: compute the result with `F_limit = 1` (or
well above `alpha`). Values of `F` that were not computed (below
`1 - F_limit`) count as 0, which makes the sets smaller (for `:log`, those of
`:step`); a warning says so when they touch the sets, or when `alpha` is
above the result's `F_limit`.

The interpolated function's values at the vertices of the triangulation
split `subdivisions` times (each triangle into four) give `F` on the
`geometry` of the result, for plots; the sets do not depend on it. For a
contour map, `P0` is the mean of the interpolated function over the domain,
integrated exactly for each interpolation (R integrates the log
interpolation approximately, more accurately with more subdivisions).

`nodes` gives the entry of the result at each vertex of the geometry (`0`
for none), by default the entry of the same number if the result has as
many entries as the geometry vertices, or else the nodes analysed (the
prediction rows of a stack's `tag`, for one at the vertices). The domain is
the triangles whose corners have analysed entries. `credible = false` leaves
out the credible region (`-1`).

Returns [`ContinuousSets`](@ref), whose sets are `Polygon`s (plotted by
Makie's `poly`) and whose `F` is on a [`TriangleMesh`](@ref)
(`mesh(c.geometry; color = c.F)`).
"""
function continuous_sets(result::Union{Excursions, ContourMap}, geometry::Union{TriangleMesh, Lattice2D};
                         alpha::Real = result.alpha, interpolation::Symbol = :log, subdivisions::Integer = 1,
                         credible::Bool = true, nodes = nothing)
    interpolation in INTERPOLATIONS ||
        throw(ArgumentError("interpolation is :log, :linear or :step, not $(repr(interpolation))"))
    0 <= alpha <= 1 || throw(ArgumentError("alpha must be in [0, 1]"))
    subdivisions >= 0 || throw(ArgumentError("subdivisions must be non-negative"))
    source = continuous_source(result)
    mesh = continuous_triangulation(geometry)
    V, T = mesh.vertices, mesh.triangles
    nv = size(V, 1)
    n = length(source.F)
    entries = vertex_entries(nodes, nv, n, source.nodes)
    analysed = falses(n)
    analysed[source.nodes] .= true
    present = [k > 0 && analysed[k] for k in entries]
    raw = [present[v] ? source.F[entries[v]] : NaN for v in 1:nv]
    uncomputed = [present[v] && isnan(raw[v]) for v in 1:nv]
    f = [present[v] ? (isnan(raw[v]) ? 0.0 : raw[v]) : NaN for v in 1:nv]
    g = [present[v] ? source.G[entries[v]] : -1 for v in 1:nv]
    domain = [all(k -> present[T[t, k]], 1:3) for t in axes(T, 1)]
    # Uncomputed values in triangles that the sets reach.
    touching = interpolation !== :step &&
               any(t -> domain[t] && any(k -> uncomputed[T[t, k]], 1:3) &&
                        any(k -> f[T[t, k]] >= 1 - alpha, 1:3), axes(T, 1))
    any(uncomputed) && (alpha > source.F_limit || touching) &&
        @warn "F was not computed where it is below 1 - F_limit = $(1 - source.F_limit) and counts as 0 there, " *
              "which makes the sets at 1 - alpha = $(1 - alpha) too small: compute it with F_limit = 1"
    sets = continuous_polygons(V, T, f, g, domain, Float64(alpha), interpolation, credible, mesh.crs)
    fine, F, G = interpolated_function(mesh, f, g, present, interpolation, subdivisions)
    source.complement && (F .= 1 .- F)
    P0 = result isa ContourMap ? (any(uncomputed) ? NaN : interpolated_mean(V, T, f, g, domain, interpolation)) :
         nothing
    return ContinuousSets(sets, fine, F, G, P0, Float64(alpha), interpolation)
end

# The sets where the function interpolated within each triangle of the
# domain is at least 1 - alpha, by level set, and with `credible` the rest of
# the domain (-1). Log and linear interpolations are linear in the
# barycentric coordinates of the log values or of the values, so each
# triangle's part is cut off by a straight line, through the points where the
# edges cross the threshold, which neighbouring triangles share. The sets are
# the unions of the parts: the boundary segments of the parts
# (counter-clockwise) that no neighbouring part of the same set runs the
# other way, chained into rings.
function continuous_polygons(V, T, f, g, domain, alpha, interpolation, credible, crs)
    points = [(V[v, 1], V[v, 2]) for v in axes(V, 1)]
    threshold = 1 - alpha
    transform = interpolation === :log ? log : identity
    inside(v) = f[v] >= threshold
    corners(t) = (T[t, 1], T[t, 2], T[t, 3])
    function status(t)
        domain[t] || return :none
        a, b, d = corners(t)
        g[a] == g[b] == g[d] || return :between
        lowest = min(f[a], f[b], f[d])
        interpolation === :linear || lowest > 0 || return :out
        interpolation === :step && return lowest >= threshold ? :in : :out
        k = count(inside, (a, b, d))
        return k == 3 ? :in : k == 0 ? :out : :cut
    end
    states = [status(t) for t in axes(T, 1)]
    edge(t, k) = (T[t, k], T[t, mod1(k + 1, 3)])
    # The crossing of each cut edge, from its lower-numbered end; an end
    # where it falls (to rounding), as that end.
    crossing = Dict{NTuple{2, Int}, Int}()
    for t in axes(T, 1), k in 1:3
        states[t] === :cut || continue
        a, b = edge(t, k)
        inside(a) == inside(b) && continue
        p, q = minmax(a, b)
        get!(crossing, (p, q)) do
            f[p] == threshold && return p
            f[q] == threshold && return q
            s = (transform(threshold) - transform(f[p])) / (transform(f[q]) - transform(f[p]))
            isnan(s) && return inside(p) ? p : q
            x = (V[p, 1] + s * (V[q, 1] - V[p, 1]), V[p, 2] + s * (V[q, 2] - V[p, 2]))
            (s <= 0 || x == points[p]) && return p
            (s >= 1 || x == points[q]) && return q
            push!(points, x)
            return length(points)
        end
    end
    segments = Dict{Int, Vector{NTuple{2, Int}}}()
    function add!(label, ring)
        r = [ring[i] for i in eachindex(ring) if ring[i] != ring[mod1(i + 1, length(ring))]]
        length(r) >= 3 || return
        list = get!(segments, label, NTuple{2, Int}[])
        foreach(i -> push!(list, (r[i], r[mod1(i + 1, length(r))])), eachindex(r))
    end
    # A whole triangle, with the crossings its neighbours put on its edges.
    function whole(t)
        r = Int[]
        for k in 1:3
            a, b = edge(t, k)
            push!(r, a)
            x = get(crossing, minmax(a, b), 0)
            x in (0, a, b) || push!(r, x)
        end
        return r
    end
    for t in axes(T, 1)
        s = states[t]
        label = g[T[t, 1]]
        if s === :between || s === :out
            credible && add!(-1, whole(t))
        elseif s === :in
            add!(label, whole(t))
        elseif s === :cut
            in_part, out_part = Int[], Int[]
            for k in 1:3
                a, b = edge(t, k)
                push!(inside(a) ? in_part : out_part, a)
                if inside(a) != inside(b)
                    x = crossing[minmax(a, b)]
                    push!(in_part, x)
                    push!(out_part, x)
                end
            end
            add!(label, in_part)
            credible && add!(-1, out_part)
        end
    end
    M = Dict{Int, Polygon}()
    for (label, list) in segments
        rings = boundary_rings(points, list)
        isempty(rings) || (M[label] = Polygon(rings; crs))
    end
    return M
end

# The rings of the boundary of a union of counter-clockwise polygons, given
# as their directed segments: those whose reverse no other polygon has,
# chained by the sharpest left turn where rings touch, so that each ring is
# simple (outer rings counter-clockwise, holes clockwise).
function boundary_rings(points, list)
    open = Dict{NTuple{2, Int}, Int}()
    for (a, b) in list
        r = get(open, (b, a), 0)
        r > 0 ? (open[(b, a)] = r - 1) : (open[(a, b)] = get(open, (a, b), 0) + 1)
    end
    edges = sort!([e for (e, k) in open for _ in 1:k])
    leaving = Dict{Int, Vector{Int}}()
    foreach(j -> push!(get!(leaving, edges[j][1], Int[]), j), eachindex(edges))
    used = falses(length(edges))
    angle(a, b) = atan(points[b][2] - points[a][2], points[b][1] - points[a][1])
    rings = Matrix{Float64}[]
    for first in eachindex(edges)
        used[first] && continue
        ring, j = Int[], first
        while true
            used[j] = true
            a, b = edges[j]
            push!(ring, a)
            b == edges[first][1] && break
            next = filter(k -> !used[k], get(leaving, b, Int[]))
            isempty(next) && break
            back = angle(b, a)
            turn(k) = (θ = mod(back - angle(b, edges[k][2]), 2π); θ == 0 ? 2π : θ)
            j = next[argmin(turn.(next))]
        end
        length(ring) >= 3 && push!(rings, [points[v][i] for v in ring, i in 1:2])
    end
    return rings
end

# The interpolated function at the vertices of the triangulation split
# `subdivisions` times: at a point of a triangle, from the corners whose
# barycentric coordinates are positive (on an edge, its ends), 0 between
# level sets, NaN outside the domain; with the level set of each vertex (-1
# between level sets and outside the domain).
function interpolated_function(mesh::TriangleMesh, f, g, present, interpolation, subdivisions)
    fine = subdivide_mesh(mesh, 2^subdivisions - 1)
    T = mesh.triangles
    m = nvertices(fine.mesh)
    F, G = fill(NaN, m), fill(-1, m)
    for v in 1:m
        t = fine.triangle[v]
        ks = [k for k in 1:3 if fine.bary[v, k] > 0]
        corners = T[t, ks]
        all(u -> present[u], corners) || continue
        if any(u -> g[u] != g[corners[1]], corners)
            F[v] = 0.0
            continue
        end
        G[v] = g[corners[1]]
        w, values = fine.bary[v, ks], f[corners]
        F[v] = length(ks) == 1 ? values[1] :
               interpolation === :linear ? sum(w .* values) :
               interpolation === :step ? minimum(values) : exp(sum(w .* log.(values)))
    end
    return fine.mesh, F, G
end

# The mean of the interpolated function over the domain: each triangle's
# mean (0 between level sets) weighted by its area.
function interpolated_mean(V, T, f, g, domain, interpolation)
    total = area = 0.0
    for t in axes(T, 1)
        domain[t] || continue
        a, b, d = T[t, 1], T[t, 2], T[t, 3]
        A = signed_area(V, a, b, d)
        area += A
        g[a] == g[b] == g[d] || continue
        total += A * (interpolation === :linear ? (f[a] + f[b] + f[d]) / 3 :
                      interpolation === :step ? min(f[a], f[b], f[d]) : mean_exp(log(f[a]), log(f[b]), log(f[d])))
    end
    return total / area
end

# The mean of exp over a triangle where the exponent is linear, taking the
# values g₁, g₂, g₃ at the corners: twice the second divided difference of
# exp at them (the Hermite–Genocchi formula), from the largest value down,
# with a Taylor series when they are close.
function mean_exp(g1::Real, g2::Real, g3::Real)
    z, y, x = sort([Float64(g1), Float64(g2), Float64(g3)])
    z == -Inf && return 0.0
    if x - z < 1e-3
        # 2 Σₘ hₘ(u, v)/(m + 2)!, hₘ the complete homogeneous polynomials.
        u, v = y - x, z - x
        return exp(x) * sum(2 * sum(u^i * v^(m - i) for i in 0:m) / factorial(m + 2) for m in 0:5)
    end
    difference(p, q) = p == q ? exp(p) : exp(max(p, q)) * -expm1(-abs(p - q)) / abs(p - q)
    return 2 * (difference(x, y) - difference(y, z)) / (x - z)
end
