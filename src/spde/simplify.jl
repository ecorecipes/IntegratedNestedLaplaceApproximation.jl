# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Simplification of polygonal curves: fmesher's fm_simplify and
# fm_simplify_helper (R/simplify.R, fmesher 0.8.0.9005, MPL-2.0), a variant of
# the Ramer–Douglas–Peucker algorithm. Docs: docs/src/guide/inlabru_coverage.md.

# The smaller of the tolerances given (R's min() of eps and eps_rel, either
# of which may be NULL), or nothing.
smallest_tolerance(eps, eps_rel) = (t = filter(!isnothing, (eps, eps_rel)); isempty(t) ? nothing : minimum(t))

# R's which.max: the first index of the largest value, ignoring NaN.
function first_max(v)
    best = 0
    for (i, x) in enumerate(v)
        isnan(x) && continue
        (best == 0 || x > v[best]) && (best = i)
    end
    return best
end

"""
    simplify_curve(loc, idx; eps = nothing, eps_rel = nothing, numerics = ExactNumerics())

The indices of a simplification of the polygonal curve through the points
`loc[idx, :]` (fmesher's `fm_simplify_helper`): a subset of `idx` with its
ends, found by recursive splitting, as in the Ramer–Douglas–Peucker
algorithm, but with an ellipse in place of a rectangle. A stretch from
`p` to `q` is kept straight if every point between lies within the ellipse
on the chord `pq` with half-axes `|pq|/2` along it and `ε` across it, where
`ε` is the smallest of `eps`, `eps_rel |pq|/2` and `|pq|/2`. Otherwise it
is split at the point farthest outside it (a closed stretch, at the point
farthest from its ends). Without tolerances, or with one of zero, the curve
is kept as it is. Under [`INLACompat`](@ref) the arithmetic is R's.
"""
function simplify_curve(loc::AbstractMatrix, idx::AbstractVector{<:Integer}; eps = nothing, eps_rel = nothing,
                        numerics::Numerics = ExactNumerics())
    n = length(idx)
    tol = smallest_tolerance(eps, eps_rel)
    (n <= 2 || tol === nothing || tol == 0) && return collect(Int, idx)
    p, q = view(loc, idx[1], :), view(loc, idx[n], :)
    chord = q .- p
    len = r_square_root(numerics, sum(chord[k] * chord[k] for k in eachindex(chord)))
    inner = idx[2:(n - 1)]
    if len <= 1e-12
        # A closed stretch: split at the point farthest from its ends.
        far = [(loc[i, 1] - p[1]) * (loc[i, 1] - p[1]) + (loc[i, 2] - p[2]) * (loc[i, 2] - p[2]) for i in inner]
        split = first_max(far) + 1
    else
        mid = ((q[1] + p[1]) / 2, (q[2] + p[2]) / 2)
        along = (chord[1] / len, chord[2] / len)
        across = (-along[2], along[1])
        half = len / 2
        ε = minimum(filter(!isnothing, (eps, eps_rel === nothing ? nothing : eps_rel * len / 2, half)))
        distance = map(inner) do i
            v = (loc[i, 1] - mid[1], loc[i, 2] - mid[2])
            d1 = abs(v[1] * along[1] + v[2] * along[2]) / half * ε
            d2 = abs(v[1] * across[1] + v[2] * across[2])
            r_square_root(numerics, d1 * d1 + d2 * d2)
        end
        split = first_max(distance) + 1
        distance[split - 1] < ε && return [idx[1], idx[n]]
    end
    head = simplify_curve(loc, idx[1:split]; eps, eps_rel, numerics)
    tail = simplify_curve(loc, idx[split:n]; eps, eps_rel, numerics)
    return vcat(head, tail[2:end])
end

"""
    simplify_segments(s::Segments; eps = nothing, eps_rel = nothing, numerics = ExactNumerics())

The segments `s` with each chain of joined segments simplified (fmesher's
`fm_simplify`; see [`simplify_curve`](@ref) for the tolerances). Chains are
followed from their first unused segment: boundary segments forwards, from
end to start, interior ones in either direction. Each chain keeps the group
of its first segment, and the chains are joined as with
[`join_segments`](@ref).
"""
function simplify_segments(s::Segments; eps = nothing, eps_rel = nothing, numerics::Numerics = ExactNumerics())
    tol = smallest_tolerance(eps, eps_rel)
    (nsegments(s) <= 1 || tol === nothing || tol == 0) && return s
    pending = collect(1:nsegments(s))
    chains = Segments[]
    while !isempty(pending)
        k = pending[1]
        vertices, first_segment = [s.idx[k, 1]], k
        v = s.idx[k, 2]
        while true
            closed = v in vertices
            push!(vertices, v)
            filter!(!=(k), pending)
            closed && break
            forward = [j for j in pending if s.idx[j, 1] == v]
            backward = s.boundary ? Int[] : [j for j in pending if s.idx[j, 2] == v]
            if !isempty(forward)
                k = forward[1]
                v = s.idx[k, 2]
            elseif !isempty(backward)
                k = backward[1]
                v = s.idx[k, 1]
            else
                break
            end
        end
        keep = simplify_curve(s.loc, vertices; eps, eps_rel, numerics)
        group = s.group === nothing ? nothing : s.group[first_segment]
        push!(chains, Segments(s.loc; idx = keep, group, boundary = s.boundary, s.crs))
    end
    return join_segments(chains)
end
